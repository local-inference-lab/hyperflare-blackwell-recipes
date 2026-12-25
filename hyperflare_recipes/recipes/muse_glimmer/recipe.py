# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Muse Glimmer 1.5 30B NVFP4 multimodal generation with DFlash2 on SM120 and SM121."""

from __future__ import annotations

from dataclasses import dataclass, replace
import json
from pathlib import Path
from types import MappingProxyType
from typing import Any

from ignition.declaration import Checkpoint, RankCosts, RankUsage, Recipe, SamplingDefaults
from ignition.errors import UsageError
from ignition.parameters import (
    ParameterContext,
    ParameterScope,
    RecipeParameters,
    SpeculationParameters,
    VisionParameters,
    param,
)
from ignition.preparation.bootstrap import common_preparation_kwargs

from hyperflare_recipes.parameters import KvCacheDtypeParameters, NativeDenseActivationsParameters
from .config import (
    ModelConfig,
    PAGE_TOKENS,
    VISION_FEATURES,
    VISION_MAX_IMAGES,
    VISION_WIDTH,
)

# The planner adds the BF16 embedding expansion to the packed text weights.
_TEXT_BYTES = 15_670_316_280
# Replicated 50-layer MXFP8/W4A16_NVFP4 vision tower plus BF16 adapter, projection, and upload inputs.
_VISION_BYTES = 1_731_113_616
_VISION_UPLOAD_BYTES = 78 << 20
_VISION_RANK_BYTES = _VISION_BYTES + _VISION_UPLOAD_BYTES
# W4A16 assistant and five independently calibrated context KV projections.
_DRAFT_BYTES = 1_870_207_632 + 5 * (2048 * 6656 * 9 // 16 + 4)
_EMBEDDING_EXPANSION = 202048 * 6656 * (32 - 9) // 16 - 4
# One image slot stores VISION_FEATURES x VISION_WIDTH BF16 embeddings in the VisionState arena.
_IMAGE_SLOT_BYTES = VISION_FEATURES * VISION_WIDTH * 2

# FP8 default costs (13 global KV layers x 128 tokens x local KV heads x 128 dim x 2 planes x 1 B).
_FP8_RANKS = MappingProxyType({
    1: RankCosts(60 << 20, 851_968, 4 << 30, vision_bytes=_VISION_RANK_BYTES, vision_slot_bytes=_IMAGE_SLOT_BYTES),
    2: RankCosts(30 << 20, 425_984, 5 << 30, vision_bytes=_VISION_RANK_BYTES, vision_slot_bytes=_IMAGE_SLOT_BYTES),
})
_FP8_PLAIN_RANKS = MappingProxyType({
    1: RankCosts(40 << 20, 851_968, 4 << 30, vision_bytes=_VISION_RANK_BYTES, vision_slot_bytes=_IMAGE_SLOT_BYTES),
    2: RankCosts(20 << 20, 425_984, 5 << 30, vision_bytes=_VISION_RANK_BYTES, vision_slot_bytes=_IMAGE_SLOT_BYTES),
})
_FP8_TEXT_ONLY_RANKS = MappingProxyType({
    world: replace(costs, vision_bytes=0, vision_slot_bytes=0)
    for world, costs in _FP8_RANKS.items()
})
_FP8_TEXT_ONLY_PLAIN_RANKS = MappingProxyType({
    world: replace(costs, vision_bytes=0, vision_slot_bytes=0)
    for world, costs in _FP8_PLAIN_RANKS.items()
})
_FP8_TO_BF16_COSTS = {
    (60 << 20, 851_968): (100 << 20, 1_703_936),
    (30 << 20, 425_984): (50 << 20, 851_968),
    (40 << 20, 851_968): (80 << 20, 1_703_936),
    (20 << 20, 425_984): (40 << 20, 851_968),
}


def _has_integrated_gpu(context: ParameterContext) -> bool:
    return any(
        bool(getattr(gpu, "integrated", False))
        for gpu in (getattr(context, "gpus", ()) or ())
    )


def _glimmer_bf16_rank_costs(costs: Any, context: ParameterContext) -> tuple[int, int]:
    """Map declared FP8 rank costs to BF16 target KV costs while keeping draft KV FP8."""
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
        )
    return costs.state_row_bytes * 2, costs.page_bytes * 2


@dataclass(frozen=True)
class MuseGlimmerParameters(RecipeParameters):
    kv_cache_dtype: KvCacheDtypeParameters = KvCacheDtypeParameters(
        dtype="fp8",
        supported_dtypes=("fp8", "bf16"),
        bf16_rank_costs_fn=_glimmer_bf16_rank_costs,
    )
    native_dense_activations: NativeDenseActivationsParameters = NativeDenseActivationsParameters()
    vision: VisionParameters = VisionParameters(separable_encoder=True)
    host_vision: bool = param(
        False,
        flag="--host-vision",
        group="advanced options",
        manifest_key="host_vision",
        dict_key="host_vision",
        scope=ParameterScope.DEPLOYMENT,
        default_label="GPU vision weights",
        help="keep the BF16 vision tower, adapter, and projection in mapped host memory"
             " (~3.6 GiB) and stage each layer into transient VRAM during execution to free"
             " VRAM for KV cache; the default keeps native quantized vision weights on the GPU",
        status_label=lambda v: "host-mapped vision" if v else None,
    )

    def _host_maps_vision(self) -> bool:
        return self.host_vision and self.vision is not None and not self.vision.language_model_only

    def validate(self, context: ParameterContext) -> None:
        super().validate(context)
        if self.host_vision and (self.vision is None or self.vision.language_model_only):
            raise UsageError("--host-vision requires the vision encoder and cannot be combined with --language-model-only")
        if self._host_maps_vision() and _has_integrated_gpu(context):
            raise UsageError(
                "--host-vision requires discrete GPU memory; unified-memory GPUs do not gain capacity "
                "when vision weights expand to host-mapped BF16"
            )

    def adjust_rank_costs(self, costs: Any, context: ParameterContext) -> Any:
        if self._host_maps_vision():
            if _has_integrated_gpu(context):
                raise UsageError(
                    "--host-vision requires discrete GPU memory; unified-memory GPUs do not gain capacity "
                    "when vision weights expand to host-mapped BF16"
                )
            if getattr(costs, "vision_bytes", 0) > 0:
                costs = replace(costs, vision_bytes=_VISION_UPLOAD_BYTES)
        return super().adjust_rank_costs(costs, context)


def inspect_replacement(metadata, replacement):
    raw = json.loads((metadata / "config.json").read_text())
    if not isinstance(raw.get("text_config"), dict):
        return None
    try:
        cfg = ModelConfig.from_dict(raw)
    except ValueError as exc:
        raise UsageError(str(exc)) from exc
    has_vision = cfg.vision is not None
    return replace(
        replacement,
        device_bytes=_TEXT_BYTES + _DRAFT_BYTES,
        draft_bytes=_DRAFT_BYTES,
        expansion_bytes=_EMBEDDING_EXPANSION,
        ranks=_FP8_RANKS if has_vision else _FP8_TEXT_ONLY_RANKS,
        plain_ranks=_FP8_PLAIN_RANKS if has_vision else _FP8_TEXT_ONLY_PLAIN_RANKS,
    )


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
    from .bootstrap import PreparationConfig, prepare as prepare_single, prepare_rank

    if ranks is None:
        if plan.world_size not in (1, 2):
            raise ValueError("Glimmer requires one or two GPUs on one host")
    elif plan.world_size != 2:
        raise ValueError("Glimmer requires two hosts with one GPU each")
    draft_snapshot = None
    draft_is_embedded = False
    if plan.speculation is not None:
        from hyperflare_recipes.components.draft_snapshot import (
            SINGLE_FILE_DRAFT_ALLOW_PATTERNS,
            has_draft_checkpoint_files,
        )
        from .draft_config import REPOSITORY, REVISION

        local_assistant = Path(snapshot) / "assistant"
        if has_draft_checkpoint_files(local_assistant, allow_sharded=True):
            draft_snapshot = local_assistant
            draft_is_embedded = True
        else:
            from huggingface_hub import snapshot_download

            draft_snapshot = Path(
                snapshot_download(
                    REPOSITORY,
                    revision=REVISION,
                    cache_dir=plan.hub_cache,
                    allow_patterns=SINGLE_FILE_DRAFT_ALLOW_PATTERNS,
                )
            )
    config = PreparationConfig(
        draft_snapshot=draft_snapshot,
        draft_is_embedded=draft_is_embedded,
        devices=tuple(range(plan.world_size)) if ranks is None else (0,) * plan.world_size,
        hosts=None if ranks is None else ranks.hosts,
        **common_preparation_kwargs(
            plan,
            compile_forwards=compile_forwards,
            kernel_cache=kernel_cache,
            retain_graphs=retain_graphs,
        ),
    )
    if plan.world_size == 1:
        return prepare_single(snapshot, config, progress=progress, core_storage=core_storage)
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
    name="muse_glimmer",
    served_model_name="Muse-Glimmer-1.5-30B-NVFP4",
    # https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4#best-practices
    sampling_defaults=SamplingDefaults(temperature=1.0, top_p=0.95, top_k=64),
    prepare=prepare,
    usage=usage,
    inspect_replacement=inspect_replacement,
    max_images=VISION_MAX_IMAGES,
    image_bytes=_IMAGE_SLOT_BYTES,
    checkpoints=(
        Checkpoint(
            alias="muse-glimmer-1.5-30b-nvfp4",
            repository="meta-models/Muse-Glimmer-1.5-30B-NVFP4",
            revision="10be8b0abc62ea899ac715f7d9ad29517b203604",
            architecture="MuseGlimmerForConditionalGeneration",
            stored_bytes=17_401_429_896,
            draft_bytes=_DRAFT_BYTES,
            device_bytes=_TEXT_BYTES + _DRAFT_BYTES,
            expansion_bytes=_EMBEDDING_EXPANSION,
        ),
    ),
    context=1_048_576,
    page_tokens=PAGE_TOKENS,
    verification_rows=0,
    parameters=MuseGlimmerParameters(
        max_concurrency=4,
        max_concurrency_limit=32,
        prefill_chunk=2048,
        speculation=SpeculationParameters(
            method="dflash2",
            supported_methods=("dflash2",),
            draft_tokens=7,
            max_draft_tokens=15,
            packed_verification=True,
            token_capacity=64,
            graph_budget=16,
        ),
    ),
    ranks=_FP8_RANKS,
    plain_ranks=_FP8_PLAIN_RANKS,
)
