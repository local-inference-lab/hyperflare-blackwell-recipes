# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Single-GPU Qwen3.8 and Qwen3.5 dense text and image preparation without host-mapped storage."""

from __future__ import annotations

from dataclasses import dataclass, replace
import json
from pathlib import Path
from types import MappingProxyType
from typing import Any

from ignition.declaration import Checkpoint, RankCosts, RankUsage, Recipe, SamplingDefaults, SamplingRange
from ignition.errors import UsageError
from ignition.parameters import (
    MixedPrefillParameters,
    ParameterContext,
    ParameterScope,
    PromptLogprobsParameters,
    RecipeParameters,
    SpeculationParameters,
    VisionParameters,
    explicit_flags_from_args,
)
from ignition.preparation.bootstrap import common_preparation_kwargs

from hyperflare_recipes.parameters import (
    DraftQuantizationParameters,
    NativeDenseActivationsParameters,
    OnlineMXFP8Parameters,
    PackedPrefillParameters,
    mxfp8_packed_bytes,
)

# Image feature slot: 16,384 BF16 vectors at each language-model hidden width.
VISION_SLOT_BYTES = 16_384 * 5_120 * 2  # 167,772,160 (27B)
VISION_SLOT_BYTES_4B = 16_384 * 2_560 * 2  # 83,886,080 (4B)
VISION_SLOT_BYTES_9B = 16_384 * 4_096 * 2  # 134,217,728 (9B)
# Float32 patch upload and its interpolation, position, and counter metadata.
VISION_INPUT_BYTES = 101_711_900
# BF16 vision tower weights under `model.visual.*`.
VISION_TOWER_BYTES = 921_460_192
VISION_TOWER_BYTES_4B = 667_028_480
VISION_TOWER_BYTES_9B = 912_020_960
# Fixed persistent vision storage (weights and upload buffers); per-slot feature
# arenas scale with `vision_slot_bytes` via `RankCosts.with_image_slots`.
VISION_BYTES = VISION_TOWER_BYTES + VISION_INPUT_BYTES
VISION_BYTES_4B = VISION_TOWER_BYTES_4B + VISION_INPUT_BYTES
VISION_BYTES_9B = VISION_TOWER_BYTES_9B + VISION_INPUT_BYTES

_GRAPH_BYTES = 4 << 30
_DRAFT_BYTES_27B = 3_953_666_560
# Five DFlash2 layers each store key and value FP8 KV rings of [2048, 8, 128].
_DRAFT_CONTEXT_REGION_BYTES_27B = (2048 * 8 * 128,) * 10

_4B_RANKS = MappingProxyType({1: RankCosts(
    53_613_824, 2_097_152, _GRAPH_BYTES,
    vision_bytes=VISION_BYTES_4B, vision_slot_bytes=VISION_SLOT_BYTES_4B,
    image_state_row_bytes=53_614_080,
)})
_9B_RANKS = MappingProxyType({1: RankCosts(
    53_616_896, 2_097_152, _GRAPH_BYTES,
    vision_bytes=VISION_BYTES_9B, vision_slot_bytes=VISION_SLOT_BYTES_9B,
    image_state_row_bytes=53_617_152,
)})


def _speculation_supported(context: ParameterContext | None) -> bool:
    """Return whether the selected checkpoint has a compatible DFlash2 draft model."""
    return context is None or context.checkpoint is None or context.checkpoint.draft_bytes > 0


def _vision_supported(context: ParameterContext | None) -> bool:
    """Return whether the selected checkpoint declares resident vision storage."""
    if context is None or context.checkpoint is None or not context.checkpoint.ranks:
        return True
    return any(cost.vision_bytes > 0 for cost in context.checkpoint.ranks.values())


def _dflash2_compatible(config) -> bool:
    """True when text geometry matches the pinned Qwen3.8-27B DFlash2 draft profile."""
    return (
        config.hidden == 5120
        and config.vocabulary == 248320
        and len(config.layers) == 64
        and config.gdn_key_heads == 16
        and config.gdn_value_heads == 48
    )


def _inspect_replacement(metadata: Path, replacement: Checkpoint) -> Checkpoint | None:
    """Validate replacement metadata and derive geometry-specific RankCosts, vision, draft, and context."""
    from ignition.preparation.quantization import linear_format

    from .config import (
        ModelConfig,
        PAGE_TOKENS,
        kv_page_bytes,
        state_row_bytes,
        supports_vision_config,
        vision_tower_bytes,
    )

    raw = json.loads((metadata / "config.json").read_text())
    if not isinstance(raw.get("text_config"), dict):
        return None  # Minimal discovery fixtures defer full geometry validation to preparation.
    config = ModelConfig.from_dict(raw)
    vision = supports_vision_config(raw, config.text)
    tower_bytes = vision_tower_bytes(raw["vision_config"]) if vision else 0
    vision_kwargs: dict[str, int] = (
        {"vision_bytes": tower_bytes + VISION_INPUT_BYTES, "vision_slot_bytes": 16_384 * config.hidden * 2}
        if vision
        else {}
    )
    page = kv_page_bytes(config)
    plain_row = state_row_bytes(config, mtp=False, rotary_offset=False)
    plain_img_row = state_row_bytes(config, mtp=False, rotary_offset=True) if vision else None
    plain_cost = RankCosts(
        plain_row, page, _GRAPH_BYTES, image_state_row_bytes=plain_img_row, **vision_kwargs,
    )
    if _dflash2_compatible(config):
        draft_bytes = _DRAFT_BYTES_27B
        mtp_row = state_row_bytes(
            config, mtp=True, verification_width=16, rotary_offset=False,
            draft_region_bytes=_DRAFT_CONTEXT_REGION_BYTES_27B,
        )
        mtp_img_row = (
            state_row_bytes(
                config, mtp=True, verification_width=16, rotary_offset=True,
                draft_region_bytes=_DRAFT_CONTEXT_REGION_BYTES_27B,
            )
            if vision
            else None
        )
        mtp_cost = RankCosts(
            mtp_row, page, _GRAPH_BYTES, image_state_row_bytes=mtp_img_row, **vision_kwargs,
        )
        ranks = {1: mtp_cost}
        plain_ranks = {1: plain_cost}
    else:
        draft_bytes = 0
        ranks = {1: plain_cost}
        plain_ranks = {1: plain_cost}
    base_bytes = (
        replacement.stored_bytes - tower_bytes
        if vision and replacement.stored_bytes > tower_bytes
        else replacement.stored_bytes
    )
    device_bytes = base_bytes + draft_bytes
    has_nvfp4 = any(linear_format(config.quantization, name) == "nvfp4" for name in config.quantization)
    expansion_bytes = replacement.expansion_bytes if has_nvfp4 else 0
    effective_context = (min(config.text["max_position_embeddings"], RECIPE.context) // PAGE_TOKENS) * PAGE_TOKENS
    if effective_context < PAGE_TOKENS:
        raise UsageError(f"Qwen dense max_position_embeddings must be at least {PAGE_TOKENS}")
    context = None if effective_context == RECIPE.context else effective_context
    updated = replace(
        replacement,
        device_bytes=device_bytes,
        draft_bytes=draft_bytes,
        expansion_bytes=expansion_bytes,
        ranks=ranks,
        plain_ranks=plain_ranks,
        context=context,
    )
    return None if updated == replacement else updated


@dataclass(frozen=True)
class Qwen38DenseParameters(RecipeParameters):
    """Preparation parameters for Qwen3.8 and Qwen3.5 dense checkpoints."""

    native_dense_activations: NativeDenseActivationsParameters = NativeDenseActivationsParameters()
    online_mxfp8: OnlineMXFP8Parameters = OnlineMXFP8Parameters()
    draft_quantization: DraftQuantizationParameters = DraftQuantizationParameters(
        draft_head_choices=("mxfp8", "nvfp4"),
    )
    packed_prefill: PackedPrefillParameters = PackedPrefillParameters()

    def _for_context(self, context: ParameterContext | None) -> Qwen38DenseParameters:
        if self.vision is not None and not self.vision.language_model_only and not _vision_supported(context):
            return replace(
                self,
                vision=replace(self.vision, language_model_only=True, image_concurrency=None),
            )
        return self

    def resolve(self, args: Any, configuration: Any, alias: str,
                context: ParameterContext) -> Qwen38DenseParameters:
        resolved = super().resolve(args, configuration, alias, context)
        explicit = explicit_flags_from_args(args)
        if resolved.speculation is not None and not _speculation_supported(context):
            ctx = replace(context, root=self, defaults=self, explicit_flags=explicit)
            given = self.explicit_speculation_flags(args, ctx)
            if given:
                raise UsageError(
                    f"{alias}: DFlash2 speculation requires a Qwen3.8-27B compatible checkpoint; "
                    f"omit {', '.join(given)}"
                )
            resolved = resolved.without_speculation()
        if resolved.vision is not None and not _vision_supported(context):
            if resolved.vision.image_concurrency is not None or "--image-concurrency" in explicit:
                raise UsageError(
                    f"{alias}: vision tower is not supported for this checkpoint; "
                    "omit --image-concurrency or pass --language-model-only"
                )
            if not resolved.vision.language_model_only:
                resolved = replace(
                    resolved,
                    vision=replace(resolved.vision, language_model_only=True, image_concurrency=None),
                )
        return resolved

    def validate(self, context: ParameterContext) -> None:
        super().validate(context)
        if self.speculation is not None and not _speculation_supported(context):
            raise UsageError(f"{context.alias}: DFlash2 speculation requires a Qwen3.8-27B compatible checkpoint")
        if self.vision is not None and not self.vision.language_model_only and not _vision_supported(context):
            if self.vision.image_concurrency is not None or "--image-concurrency" in context.explicit_flags:
                raise UsageError(
                    f"{context.alias}: vision tower is not supported for this checkpoint; "
                    "omit --image-concurrency or pass --language-model-only"
                )
        if self.mixed_prefill is not None and self.mixed_prefill.enabled and self.speculation is not None:
            raise UsageError(
                "--mixed-prefill on qwen38_dense requires --no-speculation;"
                " DFlash2 requires separate prefill and verification graphs"
            )

    def validate_for_benchmark(self, settings: Any, context: ParameterContext) -> None:
        super().validate_for_benchmark(settings, context)
        if not settings.prefill and (self.speculation is None or self.speculation.draft_tokens < 1):
            raise UsageError(
                f"{context.alias}: ignition bench without --prefill requires speculative decoding; pass --prefill"
            )

    def adjust_weights_bytes(self, weights_bytes: int, context: ParameterContext) -> int:
        weights_bytes = super().adjust_weights_bytes(weights_bytes, context)
        head = self.draft_quantization.draft_head_quantization
        if head is None or self.speculation is None:
            return weights_bytes

        from .draft_config import PROFILE

        rows, cols = PROFILE["vocab_size"], PROFILE["hidden_size"]
        if head == "mxfp8":
            return weights_bytes + mxfp8_packed_bytes(rows, cols)
        # NVFP4 keeps packed values, one E4M3 scale per 16 values and one FP32 gain.
        return weights_bytes + rows * (cols // 2 + cols // 16) + 4

    def manifest_parameters(self, context: ParameterContext) -> list[tuple[str, ParameterScope, Any]]:
        return super(Qwen38DenseParameters, self._for_context(context)).manifest_parameters(context)

    def reproduction_args(self, context: ParameterContext) -> list[str]:
        return super(Qwen38DenseParameters, self._for_context(context)).reproduction_args(context)

    def to_dict(self, context: ParameterContext | None = None) -> dict[str, Any]:
        return super(Qwen38DenseParameters, self._for_context(context)).to_dict(context)

    def status_parts(self, context: ParameterContext) -> list[str]:
        return super(Qwen38DenseParameters, self._for_context(context)).status_parts(context)


def prepare(snapshot, plan, *, compile_forwards, kernel_cache, progress, retain_graphs=False,
            core_storage=None, ranks=None):
    from .bootstrap import PreparationConfig, prepare as prepare_model

    if plan.world_size != 1 or ranks is not None:
        raise ValueError("Qwen dense preparation supports one local GPU")
    speculation = plan.speculation
    draft_snapshot = None
    if speculation is not None:
        if plan.checkpoint.draft_bytes == 0:
            raise ValueError("DFlash2 speculation requires a Qwen3.8-27B compatible checkpoint")
        from huggingface_hub import snapshot_download
        from hyperflare_recipes.components.draft_snapshot import SINGLE_FILE_DRAFT_ALLOW_PATTERNS
        from .draft_config import REPOSITORY, REVISION

        draft_snapshot = Path(snapshot_download(
            REPOSITORY, revision=REVISION, cache_dir=plan.hub_cache,
            allow_patterns=SINGLE_FILE_DRAFT_ALLOW_PATTERNS,
        ))
    selection = plan.benchmark_selection
    kwargs = common_preparation_kwargs(
        plan, compile_forwards=compile_forwards, kernel_cache=kernel_cache, retain_graphs=retain_graphs,
    )
    if selection is not None:
        params = kwargs["parameters"]
        vision = (
            replace(params.vision, language_model_only=True, image_concurrency=None)
            if params.vision is not None
            else None
        )
        kwargs["parameters"] = replace(params, max_concurrency=selection.max_batch, vision=vision)
    config = PreparationConfig(
        **kwargs,
        benchmark_selection=selection,
        draft_snapshot=draft_snapshot,
        sampling_defaults=plan.recipe.sampling_defaults,
    )
    return prepare_model(snapshot, config, progress=progress, core_storage=core_storage)


def usage(prepared):
    return (RankUsage(prepared.memory_report["pages"], prepared.memory_report["free_device_bytes"]),)


RECIPE = Recipe(
    name="qwen38_dense",
    served_model_name="Qwen3.8-27B",
    prepare=prepare,
    usage=usage,
    inspect_replacement=_inspect_replacement,
    # Thinking defaults; bounds span thinking/instruct presets: https://huggingface.co/Qwen/Qwen3.8-27B#best-practices.
    sampling_defaults=SamplingDefaults(
        temperature=1., top_p=.95, top_k=20, min_p=0.,
        presence_penalty=0., repetition_penalty=1., frequency_penalty=0.,
        ranges={"temperature": SamplingRange(.7, 1.), "top_p": SamplingRange(.8, .95),
                "presence_penalty": SamplingRange(0., 2.)},
    ),
    checkpoints=(
        Checkpoint(
            alias="qwen3.8-27b", repository="nvidia/Qwen3.8-27B-NVFP4",
            revision="482ca0f3832238542f8f5295dde86b5f22711d80", architecture="Qwen3_5ForConditionalGeneration",
            stored_bytes=21_921_428_072, device_bytes=24_104_235_656, draft_bytes=_DRAFT_BYTES_27B,
            expansion_bytes=307_871_744,
        ),
        Checkpoint(
            alias="qwen3.8-27b-qad", repository="local-inference-lab/Qwen3.8-27B-NVFP4-QAD",
            revision="b9389787cbb5a09fbcf3517bdf673b5a56b16b02", architecture="Qwen3_5ForConditionalGeneration",
            stored_bytes=25_578_292_192, device_bytes=27_761_099_776, draft_bytes=_DRAFT_BYTES_27B,
            # Target expansion only. DFlash2 shares the BF16 head unless conversion is requested.
            expansion_bytes=307_871_744,
        ),
    ),
    context=262144,
    page_tokens=128,
    parameters=Qwen38DenseParameters(
        max_concurrency=32,
        max_concurrency_limit=64,
        prefill_chunk=4096,
        speculation=SpeculationParameters(
            draft_tokens=7,
            max_draft_tokens=15,
            token_capacity=128,
            packed_verification=True,
            graph_budget=64,
            method="dflash2",
            supported_methods=("dflash2",),
        ),
        vision=VisionParameters(separable_encoder=True),
        prompt_logprobs=PromptLogprobsParameters(),
        mixed_prefill=MixedPrefillParameters(),
    ),
    verification_rows=0,
    benchmark_world_sizes=(1,),
    speculation_study=True,
    benchmark_language_model_only=True,
    max_images=4,
    image_bytes=32 << 20,
    # Reserve continuation memory for the supported sixteen-token verification capacity.
    # A plan with image slots stores the three-axis rotary offset in a row 256 bytes larger.
    ranks=MappingProxyType({1: RankCosts(
        193_865_984, 4_194_304, _GRAPH_BYTES,
        vision_bytes=VISION_BYTES, vision_slot_bytes=VISION_SLOT_BYTES,
        image_state_row_bytes=193_866_240,
    )}),
    plain_ranks=MappingProxyType({1: RankCosts(
        158_148_864, 4_194_304, _GRAPH_BYTES,
        vision_bytes=VISION_BYTES, vision_slot_bytes=VISION_SLOT_BYTES,
        image_state_row_bytes=158_149_120,
    )}),
)

QWEN35_DENSE_RECIPE = Recipe(
    name="qwen35_dense",
    served_model_name="Qwen3.5",
    prepare=prepare,
    usage=usage,
    inspect_replacement=_inspect_replacement,
    # Thinking-general defaults; bounds span thinking and instruct presets:
    # https://huggingface.co/Qwen/Qwen3.5-4B#best-practices and
    # https://huggingface.co/Qwen/Qwen3.5-9B#best-practices.
    sampling_defaults=SamplingDefaults(
        temperature=1., top_p=.95, top_k=20, min_p=0.,
        presence_penalty=1.5, repetition_penalty=1., frequency_penalty=0.,
        ranges={
            "temperature": SamplingRange(.6, 1.),
            "top_p": SamplingRange(.8, 1.),
            "top_k": SamplingRange(20, 40),
            "presence_penalty": SamplingRange(0., 2.),
        },
    ),
    checkpoints=(
        Checkpoint(
            alias="qwen3.5-4b", repository="Qwen/Qwen3.5-4B",
            revision="851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a",
            architecture="Qwen3_5ForConditionalGeneration",
            stored_bytes=9_319_737_856, device_bytes=8_411_510_272,
            draft_bytes=0, expansion_bytes=0,
            ranks=_4B_RANKS, plain_ranks=_4B_RANKS,
            served_model_name="Qwen3.5-4B",
        ),
        Checkpoint(
            alias="qwen3.5-9b", repository="Qwen/Qwen3.5-9B",
            revision="c202236235762e1c871ad0ccb60c8ee5ba337b9a",
            architecture="Qwen3_5ForConditionalGeneration",
            stored_bytes=19_306_216_416, device_bytes=17_907_614_208,
            draft_bytes=0, expansion_bytes=0,
            ranks=_9B_RANKS, plain_ranks=_9B_RANKS,
            served_model_name="Qwen3.5-9B",
        ),
    ),
    context=262144,
    page_tokens=128,
    parameters=Qwen38DenseParameters(
        max_concurrency=32,
        max_concurrency_limit=64,
        prefill_chunk=4096,
        speculation=None,
        vision=VisionParameters(separable_encoder=True),
        prompt_logprobs=PromptLogprobsParameters(),
        mixed_prefill=MixedPrefillParameters(),
        draft_quantization=DraftQuantizationParameters(),
    ),
    verification_rows=0,
    benchmark_world_sizes=(1,),
    speculation_study=False,
    benchmark_language_model_only=True,
    max_images=4,
    image_bytes=32 << 20,
    ranks=_9B_RANKS,
    plain_ranks=_9B_RANKS,
)
