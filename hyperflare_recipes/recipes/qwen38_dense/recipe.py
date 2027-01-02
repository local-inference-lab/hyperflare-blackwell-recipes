# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Single-GPU Qwen3.8 and Qwen3.5 dense text and image preparation without host-mapped storage."""

from __future__ import annotations

from dataclasses import dataclass, fields, replace
import json
from pathlib import Path
from types import MappingProxyType
from typing import Any

from ignition.declaration import Checkpoint, RankCosts, RankUsage, Recipe, SamplingDefaults, SamplingRange, SpeculativeMethod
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
    param,
)
from ignition.preparation.bootstrap import common_preparation_kwargs

from hyperflare_recipes.parameters import (
    DraftQuantizationParameters,
    KvCacheDtypeParameters,
    NativeDenseActivationsParameters,
    OnlineMXFP8Parameters,
    PackedPrefillParameters,
    mxfp8_linear_bytes,
    mxfp8_packed_bytes,
)

from .draft_config import (
    DRAFT_BYTES_27B as _DRAFT_BYTES_27B,
    DRAFT_BYTES_9B as _DRAFT_BYTES_9B,
    GEOMETRY_27B as CANONICAL_27B_GEOMETRY,
    GEOMETRY_9B as CANONICAL_9B_GEOMETRY,
    MMFLASH_9B_PROFILE,
    PROFILE,
)
from . import solospec_config

_CHECKPOINT_SUPPORTS_ONLINE_QUANTIZED_BYTES = any(
    item.name == "online_quantized_device_bytes" for item in fields(Checkpoint)
)


def _online_mxfp8_kwargs(quantized_device_bytes: int) -> dict[str, Any]:
    if not _CHECKPOINT_SUPPORTS_ONLINE_QUANTIZED_BYTES:
        return {}
    return {"online_quantized_device_bytes": MappingProxyType({"all": quantized_device_bytes})}


def _online_mxfp8_device_bytes(config, base_device_bytes: int) -> int | None:
    """Resident language-model device bytes after online MXFP8 conversion of plain BF16 linears."""
    if config.quantization:
        return None
    hidden = config.hidden
    intermediate = config.text["intermediate_size"]
    attn_heads = config.text["num_attention_heads"]
    kv_heads = config.text["num_key_value_heads"]
    head_dim = config.text["head_dim"]
    k_heads = config.gdn_key_heads
    v_heads = config.gdn_value_heads

    full_shapes = (
        ((2 * attn_heads + 2 * kv_heads) * head_dim, hidden),
        (hidden, attn_heads * head_dim),
        (intermediate, hidden),
        (intermediate, hidden),
        (hidden, intermediate),
    )
    linear_shapes = (
        ((2 * k_heads + 2 * v_heads) * 128, hidden),
        (2 * v_heads, hidden),
        (hidden, v_heads * 128),
        (intermediate, hidden),
        (intermediate, hidden),
        (hidden, intermediate),
    )
    if any(rows <= 0 or cols <= 0 or cols % 32 != 0 for rows, cols in (*full_shapes, *linear_shapes)):
        return None
    full_layers = sum(1 for kind in config.layers if kind == "full_attention")
    linear_layers = sum(1 for kind in config.layers if kind == "linear_attention")
    bf16_linear = (
        full_layers * sum(rows * cols * 2 for rows, cols in full_shapes)
        + linear_layers * sum(rows * cols * 2 for rows, cols in linear_shapes)
    )
    mxfp8_linear = (
        full_layers * sum(mxfp8_linear_bytes(rows, cols) for rows, cols in full_shapes)
        + linear_layers * sum(mxfp8_linear_bytes(rows, cols) for rows, cols in linear_shapes)
    )
    saving = bf16_linear - mxfp8_linear
    if saving <= 0 or bf16_linear > base_device_bytes:
        return None
    return base_device_bytes - saving


# Sixteen full-attention layers, each with four 256-channel K/V heads.
FP8_PAGE_BYTES = 16 * 2 * 128 * 4 * 256
# Image feature slot: 16,384 BF16 vectors at each language-model hidden width.
VISION_SLOT_BYTES = 16_384 * 5_120 * 2  # 167,772,160 (27B)
VISION_SLOT_BYTES_2B = 16_384 * 2_048 * 2  # 67,108,864 (2B)
VISION_SLOT_BYTES_4B = 16_384 * 2_560 * 2  # 83,886,080 (4B)
VISION_SLOT_BYTES_9B = 16_384 * 4_096 * 2  # 134,217,728 (9B)
# Float32 patch upload and its interpolation, position, and counter metadata.
VISION_INPUT_BYTES = 101_711_900
# BF16 vision tower weights under `model.visual.*`.
VISION_TOWER_BYTES = 921_460_192
VISION_TOWER_BYTES_2B = 662_833_152
VISION_TOWER_BYTES_4B = 667_028_480
VISION_TOWER_BYTES_9B = 912_020_960
# Fixed persistent vision storage (weights and upload buffers); per-slot feature
# arenas scale with `vision_slot_bytes` via `RankCosts.with_image_slots`.
VISION_BYTES = VISION_TOWER_BYTES + VISION_INPUT_BYTES
VISION_BYTES_2B = VISION_TOWER_BYTES_2B + VISION_INPUT_BYTES
VISION_BYTES_4B = VISION_TOWER_BYTES_4B + VISION_INPUT_BYTES
VISION_BYTES_9B = VISION_TOWER_BYTES_9B + VISION_INPUT_BYTES

_GRAPH_BYTES = 4 << 30
# Five DFlash2 layers each store key and value FP8 KV rings of [2048, 8, 128].
_DRAFT_CONTEXT_REGION_BYTES_27B = (2048 * 8 * 128,) * 10
_PAGE_TOKENS = 128
# Five full-attention MMFlash draft layers each store paged FP8 KV of [128, 8, 128] per page.
_MMFLASH_KV_PLANES = MMFLASH_9B_PROFILE["num_hidden_layers"] * 2
_MMFLASH_PLANE_BYTES = (
    _PAGE_TOKENS * MMFLASH_9B_PROFILE["num_key_value_heads"] * MMFLASH_9B_PROFILE["head_dim"]
)
_MMFLASH_PAGE_BYTES = _MMFLASH_KV_PLANES * _MMFLASH_PLANE_BYTES
_MMFLASH_PARTIAL_REGION_BYTES = (_MMFLASH_PLANE_BYTES,) * _MMFLASH_KV_PLANES
_MMFLASH_DEFAULT_DRAFT_TOKENS = MMFLASH_9B_PROFILE["block_size"] - 1

_2B_RANKS = MappingProxyType({1: RankCosts(
    20_328_704, 786_432, _GRAPH_BYTES,
    vision_bytes=VISION_BYTES_2B, vision_slot_bytes=VISION_SLOT_BYTES_2B,
    image_state_row_bytes=20_328_960,
)})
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
_9B_MTP_RANKS = MappingProxyType({1: RankCosts(
    60_825_856, 2_097_152 + _MMFLASH_PAGE_BYTES, _GRAPH_BYTES,
    vision_bytes=VISION_BYTES_9B, vision_slot_bytes=VISION_SLOT_BYTES_9B,
    image_state_row_bytes=60_826_112,
)})


def _speculation_supported(context: ParameterContext | None) -> bool:
    """Return whether the selected checkpoint has a compatible DFlash or DFlash2 draft model."""
    return context is None or context.checkpoint is None or context.checkpoint.draft_bytes > 0


def _expected_speculation_method(context: ParameterContext | None) -> str | None:
    """Return the pinned speculation method for a checkpoint, or None when undetermined."""
    if context is None or context.checkpoint is None or context.checkpoint.draft_bytes <= 0:
        return None
    if context.checkpoint.draft_bytes == _DRAFT_BYTES_27B:
        return "dflash2"
    if context.checkpoint.draft_bytes == _DRAFT_BYTES_9B:
        return "dflash"
    return None


def _vision_supported(context: ParameterContext | None) -> bool:
    """Return whether the selected checkpoint declares resident vision storage."""
    if context is None or context.checkpoint is None or not context.checkpoint.ranks:
        return True
    return any(cost.vision_bytes > 0 for cost in context.checkpoint.ranks.values())


def _nvfp4_kv_supported(context: ParameterContext | None) -> bool:
    """Return whether the recipe and selected checkpoint match the 27B FP8 page budget for NVFP4 KV."""
    if context is None:
        return True
    if context.recipe is not None and getattr(context.recipe.parameters, "kv_cache_dtype", None) is None:
        return False
    ranks = None
    if context.checkpoint is not None and context.checkpoint.ranks:
        ranks = context.checkpoint.ranks
    elif context.recipe is not None and context.recipe.ranks:
        ranks = context.recipe.ranks
    if not ranks:
        return True
    rank1 = ranks.get(1)
    return rank1 is not None and rank1.page_bytes == FP8_PAGE_BYTES


def _dflash2_compatible(config) -> bool:
    """True when text geometry matches the pinned Qwen3.8-27B DFlash2 draft profile."""
    return (
        config.hidden == 5120
        and config.vocabulary == 248320
        and len(config.layers) == 64
        and config.gdn_key_heads == 16
        and config.gdn_value_heads == 48
    )


def _dflash_compatible(config) -> bool:
    """True when text geometry matches the pinned Qwen3.5-9B MMFlash DFlash draft profile."""
    return (
        config.vocabulary == 248320
        and _text_config_geometry(config.text) == CANONICAL_9B_GEOMETRY
    )


def _profile_value_matches(actual: Any, expected: Any) -> bool:
    if type(expected) in (int, bool):
        return type(actual) is type(expected) and actual == expected
    if type(expected) is float:
        return type(actual) in (int, float) and actual == expected
    if isinstance(expected, dict):
        return isinstance(actual, dict) and all(
            key in actual and _profile_value_matches(actual[key], entry)
            for key, entry in expected.items()
        )
    return actual == expected


def _validate_local_draft_checkpoint(path: Path, expected_method: str | None) -> None:
    """Validate local --draft-checkpoint config.json against the planned draft method and budget."""
    try:
        raw = json.loads((path / "config.json").read_text())
    except (OSError, json.JSONDecodeError) as exc:
        raise UsageError(f"--draft-checkpoint {path}: unreadable config.json ({exc})") from exc
    if not isinstance(raw, dict):
        raise UsageError(f"--draft-checkpoint {path}: config.json must be a JSON object")
    architectures = raw.get("architectures")
    if expected_method == "dflash":
        expected_arch = ["DFlashDraftModel"]
        required = MMFLASH_9B_PROFILE
        profile_label = "9B MMFlash profile"
    elif expected_method == "dflash2":
        expected_arch = ["DFlash2DraftModel"]
        required = {**PROFILE, "use_sliding_window": True}
        profile_label = "27B DFlash2 profile"
    else:
        raise UsageError(
            f"--draft-checkpoint {path}: unsupported speculative method {expected_method!r} for local draft validation"
        )
    if architectures != expected_arch:
        raise UsageError(
            f"--draft-checkpoint {path}: expected architectures {expected_arch!r} for --speculative-method {expected_method}"
        )
    for key, value in required.items():
        if key not in raw or not _profile_value_matches(raw[key], value):
            actual = raw.get(key)
            raise UsageError(
                f"--draft-checkpoint {path}: {key}={actual!r} disagrees with the budgeted {profile_label} ({value!r})"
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
    text = raw.get("text_config")
    if not isinstance(text, dict):
        return None  # Minimal discovery fixtures defer full geometry validation to preparation.
    max_pos = text.get("max_position_embeddings")
    if max_pos is not None and (type(max_pos) is not int or max_pos < PAGE_TOKENS):
        raise UsageError(
            f"Qwen dense checkpoint max_position_embeddings ({max_pos!r}) must be an integer >= {PAGE_TOKENS}"
        )
    raw_layers = text.get("layer_types")
    if isinstance(raw_layers, (list, tuple)) and any(
        kind not in ("linear_attention", "full_attention") for kind in raw_layers
    ):
        raise UsageError(f"unsupported Qwen dense layer_types in {metadata / 'config.json'}")
    if _text_config_geometry(text) == CANONICAL_27B_GEOMETRY and replacement in RECIPE.checkpoints:
        effective_context = (
            (min(max_pos, RECIPE.context) // PAGE_TOKENS) * PAGE_TOKENS
            if max_pos is not None
            else RECIPE.context
        )
        context = None if effective_context == RECIPE.context else effective_context
        return None if context == replacement.context else replace(replacement, context=context)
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
    graph_bytes = (1 << 30) if replacement.stored_bytes <= (4 << 30) else _GRAPH_BYTES
    plain_cost = RankCosts(
        plain_row, page, graph_bytes, image_state_row_bytes=plain_img_row, **vision_kwargs,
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
    elif _dflash_compatible(config):
        draft_bytes = _DRAFT_BYTES_9B
        mtp_page = kv_page_bytes(config, mtp=True, draft_page_bytes=_MMFLASH_PAGE_BYTES)
        mtp_row = state_row_bytes(
            config, mtp=True, verification_width=16, rotary_offset=False,
            draft_region_bytes=_MMFLASH_PARTIAL_REGION_BYTES,
        )
        mtp_img_row = (
            state_row_bytes(
                config, mtp=True, verification_width=16, rotary_offset=True,
                draft_region_bytes=_MMFLASH_PARTIAL_REGION_BYTES,
            )
            if vision
            else None
        )
        mtp_cost = RankCosts(
            mtp_row, mtp_page, _GRAPH_BYTES, image_state_row_bytes=mtp_img_row, **vision_kwargs,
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
    online_quant_kwargs: dict[str, Any] = {}
    if _CHECKPOINT_SUPPORTS_ONLINE_QUANTIZED_BYTES:
        quantized_base = _online_mxfp8_device_bytes(config, base_bytes)
        online_quant_kwargs["online_quantized_device_bytes"] = (
            MappingProxyType({"all": quantized_base + draft_bytes})
            if quantized_base is not None
            else {}
        )
    updated = replace(
        replacement,
        device_bytes=device_bytes,
        draft_bytes=draft_bytes,
        expansion_bytes=expansion_bytes,
        ranks=ranks,
        plain_ranks=plain_ranks,
        context=context,
        **online_quant_kwargs,
    )
    return None if updated == replacement else updated

# Qwen3.5-0.8B BF16 image feature slot: 16,384 BF16 vectors at width 1,024.
VISION_SLOT_BYTES_08B = 16_384 * 1_024 * 2  # 33,554,432
# BF16 vision tower weights under `model.visual.*` in Qwen/Qwen3.5-0.8B.
VISION_TOWER_BYTES_08B = 201_185_792
VISION_BYTES_08B = VISION_TOWER_BYTES_08B + VISION_INPUT_BYTES


@dataclass(frozen=True)
class _DenseKvCacheDtypeParameters(KvCacheDtypeParameters):
    """The dense 256-channel writer and both readers target SM120 and SM121."""

    dtype: str = param(
        "fp8", flag="--kv-cache-dtype", metavar="DTYPE", choices_attr="supported_dtypes",
        enabled_fn=lambda group, _: len(group.supported_dtypes) > 1,
        scope=ParameterScope.DEPLOYMENT, default_label="fp8",
        manifest_key="kv_cache_dtype", dict_key="kv_cache_dtype",
        help="target KV storage; nvfp4 requires SM120 or SM121 and reduces page bytes by 43.75%",
        status_label=lambda value: f"KV cache {value.upper()}" if value != "fp8" else None,
    )

    def manifest_parameters(self, context: ParameterContext):
        # FP8 is implicit in the dense recipe's preparation manifest.
        return [] if self.dtype == "fp8" else super().manifest_parameters(context)


@dataclass(frozen=True)
class Qwen38DenseParameters(RecipeParameters):
    """Preparation parameters for Qwen3.8 and Qwen3.5 dense checkpoints."""

    native_dense_activations: NativeDenseActivationsParameters = NativeDenseActivationsParameters()
    online_mxfp8: OnlineMXFP8Parameters = OnlineMXFP8Parameters(
        inherit_draft_body_methods=("dflash", "dflash2"),
    )
    draft_quantization: DraftQuantizationParameters = DraftQuantizationParameters(
        draft_head_choices=("mxfp8", "nvfp4"),
    )
    packed_prefill: PackedPrefillParameters = PackedPrefillParameters()
    kv_cache_dtype: KvCacheDtypeParameters | None = _DenseKvCacheDtypeParameters(
        nvfp4_global_page_bytes=((1, FP8_PAGE_BYTES),),
    )
    draft_checkpoint: str | None = param(
        None,
        flag="--draft-checkpoint",
        metavar="PATH",
        value_type=str,
        group="speculative decoding",
        scope=ParameterScope.DRAFT_WEIGHT,
        requires_speculation=True,
        help="local DFlash or DFlash2 draft checkpoint directory (overrides the pinned Hub draft)",
    )

    def _with_expected_speculation(self, context: ParameterContext | None) -> Qwen38DenseParameters:
        if (
            self.speculation is not None
            and _speculation_supported(context)
            and _expected_speculation_method(context) == "dflash"
            and self.speculation.method != "dflash"
        ):
            default_27b_draft_tokens = RECIPE.parameters.speculation.draft_tokens
            return replace(
                self,
                speculation=replace(
                    self.speculation,
                    method="dflash",
                    draft_tokens=(
                        _MMFLASH_DEFAULT_DRAFT_TOKENS
                        if self.speculation.draft_tokens == default_27b_draft_tokens
                        else self.speculation.draft_tokens
                    ),
                    supported_methods=("dflash",),
                ),
            )
        return self

    @property
    def solospec(self) -> bool:
        return self.speculation is not None and self.speculation.method == "solospec"

    def validate_solospec_parameters(self) -> None:
        if self.max_concurrency != 1 or (self.vision is not None and not self.vision.language_model_only):
            raise UsageError("SoloSpec requires --max-concurrency 1 --language-model-only")
        if self.online_mxfp8.enabled or self.draft_quantization.draft_head_quantization is not None:
            raise UsageError("SoloSpec shares the checkpoint-native target projections and vocabulary head")
        if not self.speculation.draft_tokens or self.speculation.draft_prefix_selection != "cpu":
            raise UsageError("SoloSpec requires positive draft depth and host-selected verification widths")

    def validate_solospec(self, checkpoint) -> None:
        if checkpoint is None:
            raise UsageError("SoloSpec requires the pinned qwen3.8-27b NVFP4 target revision")
        target = RECIPE.checkpoints[0]
        if (checkpoint.repository, checkpoint.revision) != (target.repository, target.revision):
            raise UsageError("SoloSpec requires the pinned qwen3.8-27b NVFP4 target revision")
        self.validate_solospec_parameters()

    def _for_context(self, context: ParameterContext | None) -> Qwen38DenseParameters:
        current = self
        if current.speculation is not None and not _speculation_supported(context):
            current = replace(current, speculation=None, draft_checkpoint=None)
        else:
            current = current._with_expected_speculation(context)
        if current.vision is not None and not current.vision.language_model_only and not _vision_supported(context):
            current = replace(
                current,
                vision=replace(current.vision, language_model_only=True, image_concurrency=None),
            )
        if current.kv_cache_dtype is not None and not _nvfp4_kv_supported(context):
            current = replace(current, kv_cache_dtype=None)
        return current

    def _normalize_context(
        self, context: ParameterContext | None,
    ) -> tuple[Qwen38DenseParameters, ParameterContext | None]:
        effective = self._for_context(context)
        if context is None:
            return effective, None
        defaults = (
            context.defaults._for_context(context)
            if isinstance(context.defaults, Qwen38DenseParameters)
            else context.defaults
        )
        root = (
            effective
            if context.root is None or context.root is self
            else (
                context.root._for_context(context)
                if isinstance(context.root, Qwen38DenseParameters)
                else context.root
            )
        )
        return effective, replace(context, root=root, defaults=defaults)

    def add_arguments(self, parser, context: ParameterContext, *, include_multi_host: bool = True) -> None:
        base = self._with_expected_speculation(context)
        ctx = replace(context, root=base, defaults=base) if base is not self else context
        super(Qwen38DenseParameters, base).add_arguments(parser, ctx, include_multi_host=include_multi_host)

    def resolve(self, args: Any, configuration: Any, alias: str,
                context: ParameterContext) -> Qwen38DenseParameters:
        base = self._with_expected_speculation(context)
        resolved = super(Qwen38DenseParameters, base).resolve(args, configuration, alias, context)
        explicit = explicit_flags_from_args(args)
        if resolved.kv_cache_dtype is not None and not _nvfp4_kv_supported(context):
            if resolved.kv_cache_dtype.dtype == "nvfp4":
                raise UsageError(
                    f"{alias}: --kv-cache-dtype nvfp4 requires a Qwen3.8-27B compatible checkpoint"
                )
            resolved = replace(resolved, kv_cache_dtype=None)
        if resolved.speculation is not None and not _speculation_supported(context):
            ctx = replace(context, root=self, defaults=self, explicit_flags=explicit)
            given = self.explicit_speculation_flags(args, ctx)
            if (
                given
                or resolved.speculation != self.speculation
                or resolved.draft_quantization.draft_head_quantization is not None
                or resolved.draft_checkpoint is not None
            ):
                raise UsageError(
                    f"{alias}: DFlash/DFlash2 speculation requires a Qwen3.8-27B or Qwen3.5-9B compatible checkpoint; "
                    f"omit {', '.join(given) if given else 'speculation flags'} or pass --no-mtp"
                )
            resolved = replace(resolved.without_speculation(), draft_checkpoint=None)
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
        if self.kv_cache_dtype is not None and self.kv_cache_dtype.dtype == "nvfp4":
            if not _nvfp4_kv_supported(context):
                raise UsageError(
                    f"{context.alias}: --kv-cache-dtype nvfp4 requires a Qwen3.8-27B compatible checkpoint"
                )
            if context.gpus and any(gpu.capability not in ((12, 0), (12, 1)) for gpu in context.gpus):
                raise UsageError("Qwen dense --kv-cache-dtype nvfp4 requires SM120 or SM121")
        if self.solospec:
            if self.kv_cache_dtype is not None and self.kv_cache_dtype.dtype == "nvfp4":
                raise UsageError("SoloSpec does not support --kv-cache-dtype nvfp4")
            self.validate_solospec(context.checkpoint)
        if self.speculation is not None and not _speculation_supported(context):
            raise UsageError(
                f"{context.alias}: DFlash/DFlash2 speculation requires a Qwen3.8-27B or Qwen3.5-9B compatible checkpoint;"
                " pass --no-mtp"
            )
        validation_context = (
            replace(context, defaults=context.defaults._for_context(context))
            if isinstance(context.defaults, Qwen38DenseParameters)
            else context
        )
        super().validate(validation_context)
        expected_method = _expected_speculation_method(context)
        if self.speculation is not None and not self.solospec:
            if (
                expected_method is not None
                and self.speculation.method is not None
                and self.speculation.method != expected_method
            ):
                raise UsageError(
                    f"--speculative-method {self.speculation.method}: {context.alias} requires"
                    f" --speculative-method {expected_method}"
                )
        if self.draft_checkpoint is not None:
            if self.speculation is None:
                raise UsageError("--draft-checkpoint requires speculation to be enabled")
            from hyperflare_recipes.components.draft_snapshot import has_draft_checkpoint_files

            draft_dir = Path(self.draft_checkpoint).expanduser()
            if not has_draft_checkpoint_files(draft_dir):
                raise UsageError(
                    f"--draft-checkpoint {self.draft_checkpoint}: requires config.json and model.safetensors"
                )
            _validate_local_draft_checkpoint(draft_dir, expected_method or self.speculation.method)
        if self.vision is not None and not self.vision.language_model_only and not _vision_supported(context):
            if self.vision.image_concurrency is not None or "--image-concurrency" in context.explicit_flags:
                raise UsageError(
                    f"{context.alias}: vision tower is not supported for this checkpoint; "
                    "omit --image-concurrency or pass --language-model-only"
                )
        if self.mixed_prefill is not None and self.mixed_prefill.enabled and self.speculation is not None:
            raise UsageError(
                "--mixed-prefill on qwen38_dense requires --no-speculation;"
                " DFlash/DFlash2 requires separate prefill and verification graphs"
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

        draft_bytes = 0 if context.checkpoint is None else context.checkpoint.draft_bytes
        profile = MMFLASH_9B_PROFILE if draft_bytes == _DRAFT_BYTES_9B else PROFILE
        rows, cols = profile["vocab_size"], profile["hidden_size"]
        if head == "mxfp8":
            return weights_bytes + mxfp8_packed_bytes(rows, cols)
        # NVFP4 keeps packed values, one E4M3 scale per 16 values and one FP32 gain.
        return weights_bytes + rows * (cols // 2 + cols // 16) + 4

    def manifest_parameters(self, context: ParameterContext) -> list[tuple[str, ParameterScope, Any]]:
        effective, normalized = self._normalize_context(context)
        entries = super(Qwen38DenseParameters, effective).manifest_parameters(normalized)
        if self.solospec:
            entries.append(("solospec.manifest_sha256", ParameterScope.DRAFT_WEIGHT, solospec_config.MANIFEST_SHA256))
        return entries

    def reproduction_args(self, context: ParameterContext) -> list[str]:
        effective, normalized = self._normalize_context(context)
        return super(Qwen38DenseParameters, effective).reproduction_args(normalized)

    def to_dict(self, context: ParameterContext | None = None) -> dict[str, Any]:
        effective, normalized = self._normalize_context(context)
        return super(Qwen38DenseParameters, effective).to_dict(normalized)

    def status_parts(self, context: ParameterContext) -> list[str]:
        effective, normalized = self._normalize_context(context)
        return super(Qwen38DenseParameters, effective).status_parts(normalized)


def prepare(snapshot, plan, *, compile_forwards, kernel_cache, progress, retain_graphs=False,
            core_storage=None, ranks=None):
    from .bootstrap import PreparationConfig, prepare as prepare_model

    if plan.world_size != 1 or ranks is not None:
        raise ValueError("Qwen dense preparation supports one local GPU")
    speculation = plan.speculation
    if speculation is not None and plan.checkpoint.draft_bytes == 0:
        raise UsageError(
            f"{plan.checkpoint.alias}: DFlash/DFlash2 speculation requires a Qwen3.8-27B or Qwen3.5-9B compatible checkpoint;"
            " pass --no-mtp"
        )
    draft_snapshot = None
    if speculation is not None:
        explicit_draft = getattr(plan.parameters, "draft_checkpoint", None)
        if plan.parameters.solospec:
            plan.parameters.validate_solospec(plan.checkpoint)
            if explicit_draft:
                draft_snapshot = Path(explicit_draft).expanduser().resolve()
            else:
                from huggingface_hub import snapshot_download

                draft_snapshot = Path(snapshot_download(
                    solospec_config.REPOSITORY,
                    revision=solospec_config.REVISION,
                    cache_dir=plan.hub_cache,
                    allow_patterns=["manifest.json", *solospec_config.FILES],
                ))
        elif explicit_draft:
            draft_snapshot = Path(explicit_draft).expanduser().resolve()
        else:
            from huggingface_hub import snapshot_download
            from hyperflare_recipes.components.draft_snapshot import SINGLE_FILE_DRAFT_ALLOW_PATTERNS
            from .draft_config import draft_source

            repository, revision = draft_source(
                _checkpoint_geometry(snapshot), draft_bytes=plan.checkpoint.draft_bytes
            )
            draft_snapshot = Path(snapshot_download(
                repository, revision=revision, cache_dir=plan.hub_cache,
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
    geometry = _checkpoint_geometry(snapshot)
    if plan.recipe is RECIPE and geometry == CANONICAL_08B_GEOMETRY:
        sampling_defaults = QWEN35_08B_RECIPE.sampling_defaults
    elif plan.recipe is RECIPE and geometry in (CANONICAL_2B_GEOMETRY, CANONICAL_4B_GEOMETRY, CANONICAL_9B_GEOMETRY):
        sampling_defaults = QWEN35_DENSE_RECIPE.sampling_defaults
    else:
        sampling_defaults = plan.recipe.sampling_defaults
    config = PreparationConfig(
        **kwargs,
        benchmark_selection=selection,
        draft_snapshot=draft_snapshot,
        sampling_defaults=sampling_defaults,
    )
    return prepare_model(snapshot, config, progress=progress, core_storage=core_storage)


def usage(prepared):
    return (RankUsage(prepared.memory_report["pages"], prepared.memory_report["free_device_bytes"]),)


CANONICAL_4B_GEOMETRY = (2560, 32, 4, 256, 16, 32)
CANONICAL_2B_GEOMETRY = (2048, 24, 2, 256, 16, 16)
CANONICAL_08B_GEOMETRY = (1024, 24, 2, 256, 16, 16)


def _text_config_geometry(text: dict[str, Any]) -> tuple[int, int, int, int, int, int] | None:
    hidden = text.get("hidden_size")
    layers = text.get("layer_types")
    kv_heads = text.get("num_key_value_heads")
    head_dim = text.get("head_dim")
    k_heads = text.get("linear_num_key_heads")
    v_heads = text.get("linear_num_value_heads")
    if (
        not isinstance(layers, (list, tuple))
        or any(type(v) is not int or v <= 0 for v in (hidden, kv_heads, head_dim, k_heads, v_heads))
    ):
        return None
    return (hidden, len(layers), kv_heads, head_dim, k_heads, v_heads)


def _checkpoint_geometry(metadata: Path) -> tuple[int, int, int, int, int, int] | None:
    config_path = metadata / "config.json"
    if not config_path.is_file():
        return None
    raw = json.loads(config_path.read_text())
    text = raw.get("text_config")
    if not isinstance(text, dict):
        return None
    return _text_config_geometry(text)


def _sampling_defaults_for_plan(snapshot: Path, plan) -> dict[str, Any]:
    geometry = _checkpoint_geometry(snapshot)
    if plan.recipe is RECIPE and geometry == CANONICAL_08B_GEOMETRY:
        return QWEN35_08B_RECIPE.sampling_defaults.as_dict()
    if plan.recipe is RECIPE and geometry in (CANONICAL_2B_GEOMETRY, CANONICAL_4B_GEOMETRY, CANONICAL_9B_GEOMETRY):
        return QWEN35_DENSE_RECIPE.sampling_defaults.as_dict()
    return plan.recipe.sampling_defaults.as_dict()


def _align256(n: int) -> int:
    return (n + 255) & ~255


def _plain_row_and_page_bytes(
    linear_layers: int,
    full_layers: int,
    hidden: int,
    kv_heads: int,
    head_dim: int,
    k_heads: int,
    v_heads: int,
) -> tuple[int, int, int]:
    """Match StateLayout 256-byte region alignment without importing torch at registry time."""
    conv_channels = (2 * k_heads + v_heads) * 128
    conv_bytes = _align256(conv_channels * 3 * 2)
    rec_bytes = _align256(v_heads * 128 * 128 * 4)
    page_field_bytes = _align256(128 * kv_heads * head_dim)
    plain_row = (
        linear_layers * (conv_bytes + rec_bytes)
        + full_layers * 2 * page_field_bytes
        + _align256(hidden * 2)
        + _align256(8)
    )
    return plain_row, plain_row + _align256(8), full_layers * 2 * 128 * kv_heads * head_dim


def _estimate_vision_tower_bytes(vision_config: dict | None, text_hidden: int) -> int:
    """Estimate BF16 vision tower weight bytes from vision_config without loading tensors."""
    if not isinstance(vision_config, dict):
        return 0
    vh = vision_config.get("hidden_size")
    vi = vision_config.get("intermediate_size")
    depth = vision_config.get("depth")
    out_h = vision_config.get("out_hidden_size", text_hidden)
    pos = vision_config.get("num_position_embeddings", 2304)
    in_ch = vision_config.get("in_channels", 3)
    temp_p = vision_config.get("temporal_patch_size", 2)
    patch_sz = vision_config.get("patch_size", 16)
    merge_sz = vision_config.get("spatial_merge_size", 2)
    if any(
        type(v) is not int or v <= 0
        for v in (vh, vi, depth, out_h, pos, in_ch, temp_p, patch_sz, merge_sz)
    ):
        return 0
    patch_in = in_ch * temp_p * patch_sz ** 2
    merge_dim = (merge_sz ** 2) * vh
    params = (
        vh * patch_in + vh  # patch_embed
        + pos * vh  # pos_embed
        + depth * (4 * vh * vh + 4 * vh + 2 * vh * vi + vi + vh + 4 * vh)  # blocks
        + merge_dim * merge_dim + merge_dim + merge_dim * out_h + out_h + 2 * vh  # merger
    )
    return params * 2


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
            supported_methods=("dflash2", "solospec"),
        ),
        vision=VisionParameters(separable_encoder=True),
        prompt_logprobs=PromptLogprobsParameters(),
        mixed_prefill=MixedPrefillParameters(),
    ),
    speculative_methods=MappingProxyType({
        "solospec": SpeculativeMethod(
            # One target continuation with fifteen extra BF16 convolution columns, no draft KV rings.
            ranks=MappingProxyType({1: RankCosts(158_148_864 + 48 * 10240 * 15 * 2, 4_194_304, 4 << 30)}),
            draft_bytes=solospec_config.WEIGHT_BYTES, label="SoloSpec", mixed_prefill=False,
        ),
    }),
    verification_rows=0,
    benchmark_world_sizes=(1,),
    speculation_study=True,
    benchmark_language_model_only=True,
    max_images=4,
    image_bytes=32 << 20,
    # Reserve continuation memory for the supported sixteen-token verification capacity.
    # A plan with image slots stores the three-axis rotary offset in a row 256 bytes larger.
    ranks=MappingProxyType({1: RankCosts(
        193_865_984, FP8_PAGE_BYTES, _GRAPH_BYTES,
        vision_bytes=VISION_BYTES, vision_slot_bytes=VISION_SLOT_BYTES,
        image_state_row_bytes=193_866_240,
    )}),
    plain_ranks=MappingProxyType({1: RankCosts(
        158_148_864, FP8_PAGE_BYTES, _GRAPH_BYTES,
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
    # https://huggingface.co/Qwen/Qwen3.5-2B#best-practices,
    # https://huggingface.co/Qwen/Qwen3.5-4B#best-practices, and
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
            **_online_mxfp8_kwargs(5_065_610_752),
            ranks=_4B_RANKS, plain_ranks=_4B_RANKS,
            served_model_name="Qwen3.5-4B",
        ),
        Checkpoint(
            alias="qwen3.5-2b", repository="Qwen/Qwen3.5-2B",
            revision="15852e8c16360a2fea060d615a32b45270f8a8fc",
            architecture="Qwen3_5ForConditionalGeneration",
            stored_bytes=4_548_144_832, device_bytes=3_763_655_360,
            draft_bytes=0, expansion_bytes=0,
            **_online_mxfp8_kwargs(2_476_843_712),
            ranks=_2B_RANKS, plain_ranks=_2B_RANKS,
            served_model_name="Qwen3.5-2B",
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
        kv_cache_dtype=None,
    ),
    verification_rows=0,
    benchmark_world_sizes=(1,),
    speculation_study=False,
    benchmark_language_model_only=True,
    max_images=4,
    image_bytes=32 << 20,
    ranks=_4B_RANKS,
    plain_ranks=_4B_RANKS,
)

QWEN35_9B_RECIPE = Recipe(
    name="qwen35_9b",
    served_model_name="Qwen3.5-9B",
    prepare=prepare,
    usage=usage,
    inspect_replacement=_inspect_replacement,
    sampling_defaults=QWEN35_DENSE_RECIPE.sampling_defaults,
    checkpoints=(
        Checkpoint(
            alias="qwen3.5-9b", repository="Qwen/Qwen3.5-9B",
            revision="c202236235762e1c871ad0ccb60c8ee5ba337b9a",
            architecture="Qwen3_5ForConditionalGeneration",
            stored_bytes=19_306_216_416, device_bytes=17_907_614_208 + _DRAFT_BYTES_9B,
            draft_bytes=_DRAFT_BYTES_9B, expansion_bytes=0,
            **_online_mxfp8_kwargs(11_421_712_896 + _DRAFT_BYTES_9B),
            ranks=_9B_MTP_RANKS, plain_ranks=_9B_RANKS,
            served_model_name="Qwen3.5-9B",
        ),
    ),
    context=262144,
    page_tokens=128,
    parameters=Qwen38DenseParameters(
        max_concurrency=32,
        max_concurrency_limit=64,
        prefill_chunk=4096,
        speculation=SpeculationParameters(
            draft_tokens=_MMFLASH_DEFAULT_DRAFT_TOKENS,
            max_draft_tokens=_MMFLASH_DEFAULT_DRAFT_TOKENS,
            token_capacity=128,
            packed_verification=True,
            graph_budget=64,
            method="dflash",
            supported_methods=("dflash",),
        ),
        vision=VisionParameters(separable_encoder=True),
        prompt_logprobs=PromptLogprobsParameters(),
        mixed_prefill=MixedPrefillParameters(),
        draft_quantization=DraftQuantizationParameters(
            draft_head_choices=("mxfp8", "nvfp4"),
        ),
        kv_cache_dtype=None,
    ),
    verification_rows=0,
    benchmark_world_sizes=(1,),
    speculation_study=True,
    benchmark_language_model_only=True,
    max_images=4,
    image_bytes=32 << 20,
    ranks=_9B_MTP_RANKS,
    plain_ranks=_9B_RANKS,
)

_QWEN35_08B_RANKS = MappingProxyType({1: RankCosts(
    20_326_656, 786_432, 1 << 30,
    vision_bytes=VISION_BYTES_08B, vision_slot_bytes=VISION_SLOT_BYTES_08B,
    image_state_row_bytes=20_326_912,
)})

QWEN35_08B_RECIPE = Recipe(
    name="qwen35_08b",
    served_model_name="Qwen3.5-0.8B",
    prepare=prepare,
    usage=usage,
    inspect_replacement=_inspect_replacement,
    # Non-thinking text defaults; bounds span thinking/non-thinking/VL presets:
    # https://huggingface.co/Qwen/Qwen3.5-0.8B.
    sampling_defaults=SamplingDefaults(
        temperature=1., top_p=1., top_k=20, min_p=0.,
        presence_penalty=0., repetition_penalty=1., frequency_penalty=0.,
        ranges={"temperature": SamplingRange(.6, 1.), "top_p": SamplingRange(.8, 1.),
                "presence_penalty": SamplingRange(0., 2.)},
    ),
    checkpoints=(
        Checkpoint(
            alias="qwen3.5-0.8b", repository="Qwen/Qwen3.5-0.8B",
            revision="2fc06364715b967f1860aea9cf38778875588b17",
            architecture="Qwen3_5ForConditionalGeneration",
            stored_bytes=1_746_942_600, device_bytes=1_504_791_232,
            **_online_mxfp8_kwargs(1_038_332_608),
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
        kv_cache_dtype=None,
    ),
    verification_rows=0,
    speculation_study=False,
    max_images=4,
    image_bytes=32 << 20,
    ranks=_QWEN35_08B_RANKS,
    plain_ranks=_QWEN35_08B_RANKS,
)
