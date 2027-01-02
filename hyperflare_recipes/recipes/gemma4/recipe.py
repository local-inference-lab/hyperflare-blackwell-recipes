# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Gemma 4 text preparation across dense, MoE, and Assistant MTP checkpoints."""

from dataclasses import dataclass, fields, replace
import json
from pathlib import Path
from typing import Any, ClassVar

from ignition.components.capacity import request_capacity
from ignition.declaration import (
    Checkpoint,
    RankCosts,
    RankUsage,
    Recipe,
    SamplingDefaults,
)
from ignition.parameters import (
    MixedPrefillParameters,
    ParameterContext,
    ParameterGroup,
    ParameterScope,
    PromptLogprobsParameters,
    RecipeParameters,
    SpeculationParameters,
    UsageError,
    VisionParameters,
    explicit_flags_from_args,
    param,
)
from ignition.preparation.bootstrap import common_preparation_kwargs

from hyperflare_recipes.parameters import (
    KvCacheDtypeParameters,
    NativeDenseActivationsParameters,
    PackedPrefillParameters,
)
from .config import (
    AUDIO_MAX_TOKENS,
    AUDIO_UPLOAD_BYTES,
    PAGE_TOKENS,
    VISION_CLIPPED_HIDDEN,
    VISION_CLIPPED_TOWER_BYTES,
    VISION_FEATURES,
    VISION_HIDDEN,
    VISION_MAX_IMAGES,
    VISION_UPLOAD_BYTES,
    audio_tower_bytes,
    vision_tower_bytes,
)


@dataclass(frozen=True)
class Gemma4Checkpoint(Checkpoint):
    """Gemma 4 checkpoint carrying the text hidden size when a supported audio tower is present."""

    audio_hidden: int | None = None


def _checkpoint_audio_hidden(checkpoint: Any) -> int | None:
    """Return text hidden size when ``checkpoint`` carries the parameterized E2B/E4B audio tower."""
    return getattr(checkpoint, "audio_hidden", None) if checkpoint is not None else None


def _audio_supported(context: ParameterContext | None) -> bool:
    """Return whether context's checkpoint carries the parameterized Gemma 4 audio encoder."""
    if context is None or context.checkpoint is None:
        return True
    return _checkpoint_audio_hidden(context.checkpoint) is not None


def _checkpoint_supports_vision(checkpoint: Any) -> bool:
    """Return whether a checkpoint's declared RankCosts include resident vision storage."""
    if not checkpoint.ranks:
        return True
    return any(cost.vision_bytes > 0 for cost in checkpoint.ranks.values())


def _vision_supported(context: ParameterContext | None) -> bool:
    """Return whether context's checkpoint supports resident vision storage."""
    return context is None or context.checkpoint is None or _checkpoint_supports_vision(context.checkpoint)


_GRAPH_BYTES = 4 << 30


def _vision_costs(
    text_hidden: int, *, vision_hidden: int = VISION_HIDDEN, tower_bytes: int | None = None
) -> dict[str, int]:
    """Return resident BF16 vision tower + upload and pooled feature slot byte costs."""
    weights = vision_tower_bytes(text_hidden, vision_hidden=vision_hidden, tower_bytes=tower_bytes)
    return {
        "vision_bytes": weights + VISION_UPLOAD_BYTES,
        "vision_slot_bytes": VISION_FEATURES * text_hidden * 2,
    }


def _ranks(
    tp1: tuple[int, int],
    tp2: tuple[int, int],
    tp4: tuple[int, int],
    *,
    text_hidden: int | None = None,
    vision_hidden: int = VISION_HIDDEN,
    tower_bytes: int | None = None,
):
    extra = {} if text_hidden is None else _vision_costs(
        text_hidden, vision_hidden=vision_hidden, tower_bytes=tower_bytes
    )
    return {
        1: RankCosts(*tp1, _GRAPH_BYTES, **extra),
        2: RankCosts(*tp2, _GRAPH_BYTES, **extra),
        4: RankCosts(*tp4, _GRAPH_BYTES, **extra),
    }


_E2B_RANKS = _ranks(
    (3_542_272, 393_216), (3_542_272, 393_216), (3_542_272, 393_216),
    text_hidden=1536, vision_hidden=VISION_CLIPPED_HIDDEN, tower_bytes=VISION_CLIPPED_TOWER_BYTES,
)
_E4B_RANKS = _ranks(
    (11_539_712, 1_048_576), (5_772_544, 524_288), (5_772_544, 524_288),
    text_hidden=2560, vision_hidden=VISION_CLIPPED_HIDDEN, tower_bytes=VISION_CLIPPED_TOWER_BYTES,
)
_12B_RANKS = _ranks((168_828_672, 1_048_576), (84_942_592, 1_048_576), (42_999_552, 1_048_576))
_26B_RANKS = _ranks((106_174_208, 1_310_720), (53_090_048, 655_360), (26_875_648, 655_360), text_hidden=2816)
_31B_RANKS = _ranks((424_684_288, 5_242_880), (212_347_648, 2_621_440), (106_179_328, 1_310_720), text_hidden=5376)
_DRAFT_BYTES_BY_HIDDEN = {
    1536: 157_559_816,
    2560: 159_132_680,
    3840: 845_713_928,
    2816: 839_422_472,
    5376: 939_037_192,
}


def _ranks_for_config(config, *, vision: bool) -> dict[int, RankCosts]:
    """Build per-rank state and KV page costs from a parsed Gemma 4 ModelConfig."""
    from hyperflare_recipes.components.parallel import TensorParallelShard
    from .pool import continuation_layout, page_bytes

    extra = {}
    if vision:
        from .vision import _require_vision_tower_spec

        spec = _require_vision_tower_spec(config.vision_config)
        extra = _vision_costs(config.hidden, vision_hidden=spec.hidden_size, tower_bytes=spec.tower_bytes)
    ranks: dict[int, RankCosts] = {}
    for world_size in (1, 2, 4):
        shard = TensorParallelShard(0, world_size)
        try:
            config.validate_shard(shard)
        except ValueError:
            continue
        ranks[world_size] = RankCosts(
            continuation_layout(config, shard).row_bytes,
            page_bytes(config, shard),
            _GRAPH_BYTES,
            **extra,
        )
    if not ranks:
        raise ValueError("Gemma 4 checkpoint does not support tensor-parallel world_size in (1, 2, 4)")
    return ranks


def _inspect_replacement(metadata: Path, replacement: Checkpoint) -> Checkpoint | None:
    """Reject unsupported modeling overrides and resolve RankCosts, vision/audio support, draft budget, and context."""
    from .audio import supports_audio_config
    from .config import ModelConfig, validate_modeling_overrides
    from .vision import supports_vision_config

    raw = json.loads((metadata / "config.json").read_text())
    validate_modeling_overrides(raw)
    if not isinstance(raw.get("text_config"), dict):
        return None  # Minimal discovery metadata defers full geometry validation to preparation.
    config = ModelConfig.from_dict(raw)
    vision = supports_vision_config(config)
    audio = supports_audio_config(config)
    ranks = _ranks_for_config(config, vision=vision)
    effective_context = (min(config.text["max_position_embeddings"], RECIPE.context) // PAGE_TOKENS) * PAGE_TOKENS
    if effective_context < PAGE_TOKENS:
        raise UsageError(f"Gemma 4 max_position_embeddings must be at least {PAGE_TOKENS}")
    context = None if effective_context == RECIPE.context else effective_context
    draft_bytes = _DRAFT_BYTES_BY_HIDDEN.get(config.hidden, replacement.draft_bytes)
    device_bytes = replacement.device_bytes
    # Only replicated tower weights, not runtime upload buffers, reside in the checkpoint.
    replicated_bytes = (ranks[1].vision_bytes - VISION_UPLOAD_BYTES if vision else 0) + (
        audio_tower_bytes(config.hidden) if audio else 0
    )
    if replicated_bytes and replacement.stored_bytes > replicated_bytes:
        device_bytes = (replacement.stored_bytes - replicated_bytes) + draft_bytes
    audio_hidden = config.hidden if audio else None
    if isinstance(replacement, Gemma4Checkpoint):
        updated = replace(
            replacement,
            device_bytes=device_bytes,
            ranks=ranks,
            plain_ranks=ranks,
            draft_bytes=draft_bytes,
            context=context,
            audio_hidden=audio_hidden,
        )
    else:
        base_kwargs = {f.name: getattr(replacement, f.name) for f in fields(Checkpoint)}
        base_kwargs.update(
            device_bytes=device_bytes,
            ranks=ranks,
            plain_ranks=ranks,
            draft_bytes=draft_bytes,
            context=context,
            audio_hidden=audio_hidden,
        )
        updated = Gemma4Checkpoint(**base_kwargs)
    return None if updated == replacement else updated

_FP8_TO_BF16_COSTS: dict[tuple[int, int], tuple[int, int]] = {
    (fp8[tp].state_row_bytes, fp8[tp].page_bytes): bf16_pair
    for fp8, bf16_by_tp in (
        (_E2B_RANKS, ((7_081_216, 786_432), (7_081_216, 786_432), (7_081_216, 786_432))),
        (_E4B_RANKS, ((23_074_048, 2_097_152), (11_539_712, 1_048_576), (11_539_712, 1_048_576))),
        (_12B_RANKS, ((337_649_408, 2_097_152), (169_877_248, 2_097_152), (85_991_168, 2_097_152))),
        (_26B_RANKS, ((212_342_528, 2_621_440), (106_174_208, 1_310_720), (53_745_408, 1_310_720))),
        (_31B_RANKS, ((849_357_568, 10_485_760), (424_684_288, 5_242_880), (212_347_648, 2_621_440))),
    )
    for tp, bf16_pair in zip((1, 2, 4), bf16_by_tp)
}


def _gemma4_bf16_rank_costs(costs: Any, context: ParameterContext) -> tuple[int, int]:
    """Resolve BF16 rank costs from declared mappings or conservatively double replacement FP8 costs."""
    mapped = _FP8_TO_BF16_COSTS.get((costs.state_row_bytes, costs.page_bytes))
    if mapped is not None:
        return mapped
    if (
        type(costs.state_row_bytes) is not int
        or type(costs.page_bytes) is not int
        or costs.state_row_bytes <= 0
        or costs.page_bytes <= 0
    ):
        raise UsageError(
            f"--kv-cache-dtype bf16 requires positive FP8 rank costs for {context.alias}"
            f" (state_row_bytes={costs.state_row_bytes}, page_bytes={costs.page_bytes})"
        )
    # Page bytes are pure KV; doubling row bytes is exact for KV and conservatively covers the fixed tail.
    return costs.state_row_bytes * 2, costs.page_bytes * 2


@dataclass(frozen=True)
class Gemma4AudioParameters(ParameterGroup):
    """Preparation control for the Gemma 4 E2B/E4B native audio encoder."""

    default_group: ClassVar[str | None] = "advanced options"

    enabled: bool = param(
        True,
        negated_flag="--no-audio",
        manifest_key="audio_encoder",
        dict_key="audio_encoder",
        scope=ParameterScope.COMBINE,
        default_label="enabled",
        help="omit the Gemma 4 E2B/E4B audio encoder and transcription endpoints",
        status_label=lambda v: "no audio" if not v else None,
    )

    def capacity_relief_options(self, context: ParameterContext) -> list[str]:
        if self.enabled and _audio_supported(context):
            return ["--no-audio"]
        return []

    def status_parts(self, context: ParameterContext) -> list[str]:
        if not _audio_supported(context):
            return []
        return super().status_parts(context)

    def reproduction_args(self, context: ParameterContext) -> list[str]:
        if not _audio_supported(context):
            return []
        return super().reproduction_args(context)

    def adjust_rank_costs(self, costs: Any, context: ParameterContext) -> Any:
        if not self.enabled:
            return costs
        hidden = _checkpoint_audio_hidden(context.checkpoint)
        if hidden is None:
            return costs
        max_concurrency = context.root.max_concurrency if context.root is not None else 4
        slots = request_capacity(max_concurrency)
        # RankCosts exposes only vision_bytes/vision_slot_bytes; fold resident
        # audio tower, upload buffer, and feature arena bytes into graph_bytes conservatively.
        extra = audio_tower_bytes(hidden) + AUDIO_UPLOAD_BYTES + slots * AUDIO_MAX_TOKENS * hidden * 2
        return replace(costs, graph_bytes=costs.graph_bytes + extra)


@dataclass(frozen=True)
class Gemma4Parameters(RecipeParameters):
    """Preparation parameters for Gemma 4 checkpoints."""

    native_dense_activations: NativeDenseActivationsParameters = NativeDenseActivationsParameters()
    packed_prefill: PackedPrefillParameters = PackedPrefillParameters()
    kv_cache_dtype: KvCacheDtypeParameters = KvCacheDtypeParameters(
        supported_dtypes=("fp8", "bf16", "nvfp4"),
        all_pages=True,
        bf16_rank_costs_fn=_gemma4_bf16_rank_costs,
    )
    audio: Gemma4AudioParameters = Gemma4AudioParameters()

    def _for_context(self, context: ParameterContext | None) -> "Gemma4Parameters":
        result = self
        if result.vision is not None and not result.vision.language_model_only and not _vision_supported(context):
            result = replace(
                result,
                vision=replace(result.vision, language_model_only=True, image_concurrency=None),
            )
        if result.audio.enabled and not _audio_supported(context):
            result = replace(result, audio=replace(result.audio, enabled=False))
        return result

    def resolve(self, args: Any, configuration: Any, alias: str, context: ParameterContext) -> "Gemma4Parameters":
        resolved = super().resolve(args, configuration, alias, context)
        explicit_flags = explicit_flags_from_args(args)
        if resolved.audio.enabled and not _audio_supported(context):
            resolved = replace(resolved, audio=replace(resolved.audio, enabled=False))
        if resolved.vision is not None and not _vision_supported(context):
            if resolved.vision.image_concurrency is not None or "--image-concurrency" in explicit_flags:
                raise UsageError(
                    f"{alias}: vision tower is not parameterized for this checkpoint; "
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
        if self.vision is not None and not self.vision.language_model_only and not _vision_supported(context):
            if self.vision.image_concurrency is not None or "--image-concurrency" in context.explicit_flags:
                raise UsageError(
                    f"{context.alias}: vision tower is not parameterized for this checkpoint; "
                    "omit --image-concurrency or pass --language-model-only"
                )

    def manifest_parameters(self, context: ParameterContext) -> list[tuple[str, ParameterScope, Any]]:
        return super(Gemma4Parameters, self._for_context(context)).manifest_parameters(context)

    def reproduction_args(self, context: ParameterContext) -> list[str]:
        return super(Gemma4Parameters, self._for_context(context)).reproduction_args(context)

    def to_dict(self, context: ParameterContext | None = None) -> dict[str, Any]:
        return super(Gemma4Parameters, self._for_context(context)).to_dict(context)

    def status_parts(self, context: ParameterContext) -> list[str]:
        return super(Gemma4Parameters, self._for_context(context)).status_parts(context)


def _assistant_for(snapshot, checkpoint):
    from .config import ASSISTANT_REPOSITORIES, ModelConfig

    if (Path(snapshot) / "config.json").is_file():
        return ASSISTANT_REPOSITORIES[ModelConfig.load(snapshot).hidden]
    key = f"{checkpoint.alias} {checkpoint.repository}".casefold()
    for tag, hidden in (("31b", 5376), ("12b", 3840), ("e4b", 2560), ("e2b", 1536)):
        if tag in key:
            return ASSISTANT_REPOSITORIES[hidden]
    return ASSISTANT_REPOSITORIES[2816]


def prepare(
    snapshot,
    plan,
    *,
    compile_forwards,
    kernel_cache,
    progress,
    retain_graphs=False,
    core_storage=None,
    ranks=None,
):
    from ignition.preparation.rank_group import prepare_group

    from .bootstrap import PreparationConfig, prepare as prepare_model, prepare_rank
    from .config import DRAFT_DIRECTORY

    draft_checkpoint = None
    draft_is_embedded = False
    draft_source = None
    if plan.speculation is not None:
        from hyperflare_recipes.components.draft_snapshot import (
            SINGLE_FILE_DRAFT_ALLOW_PATTERNS,
            has_draft_checkpoint_files,
        )

        draft_source = _assistant_for(snapshot, plan.checkpoint)
        local_draft = Path(snapshot) / DRAFT_DIRECTORY
        if has_draft_checkpoint_files(local_draft, allow_sharded=True):
            draft_checkpoint = str(local_draft)
            draft_is_embedded = True
        else:
            from huggingface_hub import snapshot_download

            draft_checkpoint = snapshot_download(
                draft_source[0],
                revision=draft_source[1],
                cache_dir=plan.hub_cache,
                allow_patterns=SINGLE_FILE_DRAFT_ALLOW_PATTERNS,
            )
    plan = replace(plan, parameters=plan.parameters._for_context(plan.parameter_context))
    config = PreparationConfig(
        **common_preparation_kwargs(
            plan,
            compile_forwards=compile_forwards,
            kernel_cache=kernel_cache,
            retain_graphs=retain_graphs,
        ),
        devices=tuple(range(plan.world_size)) if ranks is None else (0,) * plan.world_size,
        hosts=None if ranks is None else ranks.hosts,
        minimum_pages=plan.minimum_pages,
        hub_cache=plan.hub_cache,
        draft_checkpoint=draft_checkpoint,
        draft_is_embedded=draft_is_embedded,
        draft_source=draft_source,
    )
    if plan.world_size == 1:
        return prepare_model(snapshot, config, progress=progress, core_storage=core_storage)
    return prepare_group(
        snapshot,
        config,
        prepare_rank,
        progress=progress,
        core_storage=core_storage,
        ranks=ranks,
        checkpoint=plan.checkpoint,
    )


def usage(prepared):
    report = prepared.memory_report
    return tuple(RankUsage(rank["pages"], rank["free_device_bytes"]) for rank in report.get("ranks", (report,)))


RECIPE = Recipe(
    name="gemma4",
    served_model_name="Gemma-4",
    prepare=prepare,
    usage=usage,
    inspect_replacement=_inspect_replacement,
    max_images=VISION_MAX_IMAGES,
    image_bytes=32 << 20,
    # Gemma 4 model card sampling recommendations: https://huggingface.co/google/gemma-4-26B-A4B-it.
    sampling_defaults=SamplingDefaults(
        temperature=1.0,
        top_p=0.95,
        top_k=64,
        min_p=0.0,
        presence_penalty=0.0,
        repetition_penalty=1.0,
        frequency_penalty=0.0,
    ),
    checkpoints=(
        Gemma4Checkpoint(
            alias="gemma-4-e2b",
            repository="google/gemma-4-E2B-it",
            revision="3e22461f65e89153144f8adb70e3b8c2cc9845a7",
            architecture="Gemma4ForConditionalGeneration",
            stored_bytes=10_246_621_918,
            device_bytes=9_414_698_574,
            draft_bytes=_DRAFT_BYTES_BY_HIDDEN[1536],
            ranks=_E2B_RANKS,
            plain_ranks=_E2B_RANKS,
            audio_hidden=1536,
        ),
        Gemma4Checkpoint(
            alias="gemma-4-e4b",
            repository="google/gemma-4-E4B-it",
            revision="ee0ef6023621cff504d758262d4e04895a5af4a2",
            architecture="Gemma4ForConditionalGeneration",
            stored_bytes=15_992_595_884,
            device_bytes=15_085_159_516,
            draft_bytes=_DRAFT_BYTES_BY_HIDDEN[2560],
            ranks=_E4B_RANKS,
            plain_ranks=_E4B_RANKS,
            audio_hidden=2560,
        ),
        Gemma4Checkpoint(
            alias="gemma-4-12b",
            repository="google/gemma-4-12B-it",
            revision="707f0a3b8a3c7ad586ed01e27eafbad8a27dd0f7",
            architecture="Gemma4UnifiedForConditionalGeneration",
            stored_bytes=23_919_549_408,
            device_bytes=24_660_414_568,
            draft_bytes=_DRAFT_BYTES_BY_HIDDEN[3840],
            ranks=_12B_RANKS,
            plain_ranks=_12B_RANKS,
        ),
        Gemma4Checkpoint(
            alias="gemma-4-26b-a4b",
            repository="google/gemma-4-26B-A4B-it",
            revision="4d7ae4984b7db7de8f8457170b3f1a419ee76d52",
            architecture="Gemma4ForConditionalGeneration",
            stored_bytes=51_611_872_412,
            device_bytes=51_305_706_052,
            draft_bytes=_DRAFT_BYTES_BY_HIDDEN[2816],
            ranks=_26B_RANKS,
            plain_ranks=_26B_RANKS,
        ),
        Gemma4Checkpoint(
            alias="gemma-4-31b",
            repository="google/gemma-4-31B-it",
            revision="842da3794eaa0b77d5f08bae87a17459d91ff475",
            architecture="Gemma4ForConditionalGeneration",
            stored_bytes=62_546_177_752,
            device_bytes=62_333_727_872,
            draft_bytes=_DRAFT_BYTES_BY_HIDDEN[5376],
            ranks=_31B_RANKS,
            plain_ranks=_31B_RANKS,
        ),
        Gemma4Checkpoint(
            alias="gemma-4-e4b-nvfp4",
            repository="unsloth/gemma-4-E4B-it-NVFP4",
            revision="1c363766fcfe575ac17a6d544963201a0d9b24c3",
            architecture="Gemma4ForConditionalGeneration",
            stored_bytes=8_108_321_140,
            device_bytes=7_311_277_052,
            draft_bytes=_DRAFT_BYTES_BY_HIDDEN[2560],
            ranks=_E4B_RANKS,
            plain_ranks=_E4B_RANKS,
            audio_hidden=2560,
        ),
        Gemma4Checkpoint(
            alias="gemma-4-12b-nvfp4",
            repository="unsloth/gemma-4-12b-it-NVFP4",
            revision="b1f649734b34aa5575b03d186abd1b9be3d0d5c4",
            architecture="Gemma4UnifiedForConditionalGeneration",
            stored_bytes=9_304_786_336,
            device_bytes=10_116_093_864,
            draft_bytes=_DRAFT_BYTES_BY_HIDDEN[3840],
            ranks=_12B_RANKS,
            plain_ranks=_12B_RANKS,
        ),
        Gemma4Checkpoint(
            alias="gemma-4-26b-a4b-nvfp4",
            repository="nvidia/Gemma-4-26B-A4B-NVFP4",
            revision="a19cfe00be84568a6867111c9a68c9c44fdcffe6",
            architecture="Gemma4ForConditionalGeneration",
            stored_bytes=18_782_360_732,
            device_bytes=18_476_148_292,
            draft_bytes=_DRAFT_BYTES_BY_HIDDEN[2816],
            ranks=_26B_RANKS,
            plain_ranks=_26B_RANKS,
        ),
        Gemma4Checkpoint(
            alias="gemma-4-31b-nvfp4",
            repository="nvidia/Gemma-4-31B-IT-NVFP4",
            revision="4135a98a9b728a548947683219633b25682223ac",
            architecture="Gemma4ForConditionalGeneration",
            stored_bytes=32_633_255_032,
            device_bytes=32_420_805_152,
            draft_bytes=_DRAFT_BYTES_BY_HIDDEN[5376],
            ranks=_31B_RANKS,
            plain_ranks=_31B_RANKS,
        ),
    ),
    context=262144,
    page_tokens=128,
    verification_rows=0,
    parameters=Gemma4Parameters(
        max_concurrency=4,
        max_concurrency_limit=64,
        prefill_chunk=4096,
        speculation=SpeculationParameters(draft_tokens=5, max_draft_tokens=7),
        vision=VisionParameters(separable_encoder=True),
        prompt_logprobs=PromptLogprobsParameters(),
        mixed_prefill=MixedPrefillParameters(),
    ),
    ranks=_26B_RANKS,
    plain_ranks=_26B_RANKS,
)
