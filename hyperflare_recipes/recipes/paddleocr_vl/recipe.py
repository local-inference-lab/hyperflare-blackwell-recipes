# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""PaddleOCR-VL single-GPU SM120 Flare recipe with optional DFlash2 speculation."""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from types import MappingProxyType
from typing import Any, ClassVar

from ignition.declaration import Checkpoint, RankCosts, RankUsage, Recipe, SamplingDefaults, SamplingRange
from ignition.errors import UsageError
from ignition.parameters import (
    ParameterContext,
    ParameterGroup,
    ParameterScope,
    RecipeParameters,
    VisionParameters,
    param,
)
from ignition.preparation.bootstrap import common_preparation_kwargs

from hyperflare_recipes.components.draft_snapshot import has_draft_checkpoint_files
from hyperflare_recipes.parameters import (
    DraftQuantizationParameters,
    NativeDenseActivationsParameters,
    OnlineMXFP8Parameters,
    PackedPrefillParameters,
    mxfp8_packed_bytes,
)

from .config import (
    FEATURES_PER_REQUEST,
    HIDDEN,
    PAGE_TOKENS,
    VISION_RAW_RGB_BYTES,
    VOCABULARY,
    matches_paddleocr_vl_config,
)
from .draft_config import DRAFT_SUBDIR

# Image feature slot: 2,560 BF16 vectors at hidden=1024 (5 MiB per slot).
VISION_SLOT_BYTES = FEATURES_PER_REQUEST * HIDDEN * 2  # 5,242,880
# GPU raw RGB8 staging (48 MiB) + batched metadata/cu_seqlens (~49 MiB).
VISION_INPUT_BYTES = VISION_RAW_RGB_BYTES + (1 << 20)
# 27-layer BF16 NaViT + mlp_AR projector (~900 MiB).
VISION_TOWER_BYTES = 920_000_000
VISION_BYTES = VISION_TOWER_BYTES + VISION_INPUT_BYTES

# Exact KV page & continuation row sizes (18 layers x 2 KVH x 128D x 128 tok x 2B = 2.25 MiB/page).
KV_PAGE_BYTES_BF16 = 2_359_296
STATE_ROW_BYTES_PLAIN_TEXT = 2_361_600
STATE_ROW_BYTES_PLAIN_IMAGE = 2_361_856
STATE_ROW_BYTES_MTP_TEXT = 4_458_752
STATE_ROW_BYTES_MTP_IMAGE = 4_459_008


@dataclass(frozen=True)
class PaddleOCRVLOptions(ParameterGroup):
    """Local DFlash2 drafter path and target-only export switch."""

    default_group: ClassVar[str | None] = "advanced options"

    draft_checkpoint: str | None = param(
        None,
        flag="--draft-checkpoint",
        metavar="PATH",
        value_type=str,
        manifest_key="draft_checkpoint",
        dict_key="draft_checkpoint",
        scope=ParameterScope.DRAFT_WEIGHT,
        help="local DFlash2 drafter checkpoint directory (defaults to <model>/dflash2)",
    )
    no_draft: bool = param(
        False,
        flag="--no-draft",
        manifest_key="no_draft",
        dict_key="no_draft",
        scope=ParameterScope.DEPLOYMENT,
        help="export target-only without a DFlash2 drafter (alias for --no-mtp)",
        status_label=lambda v: "no draft" if v else None,
    )

    def adjust_resolved(self, root: Any, context: ParameterContext) -> Any:
        del context
        if self.no_draft and root.speculation is not None:
            return replace(root, speculation=None)
        return root

    def validate(self, context: ParameterContext) -> None:
        super().validate(context)
        if self.no_draft and self.draft_checkpoint is not None:
            raise UsageError("--no-draft cannot be combined with --draft-checkpoint")
        if self.draft_checkpoint is not None and context.root.speculation is None:
            raise UsageError("--draft-checkpoint requires enabled DFlash2 speculation")


@dataclass(frozen=True)
class PaddleOCRVLParameters(RecipeParameters):
    """Preparation parameters for PaddleOCR-VL with optional DFlash2 speculation."""

    native_dense_activations: NativeDenseActivationsParameters = NativeDenseActivationsParameters()
    online_mxfp8: OnlineMXFP8Parameters = OnlineMXFP8Parameters(
        supported_scopes=(
            "bf16kv",
            "bf16kv-fp8vit",
            "bf16kv-bf16vit",
            "all",
            "all-head",
            "all-head-fp8vit",
            "all-head-bf16kv",
            "all-head-bf16kv-fp8vit",
            "llm-only",
            "vit-only",
        ),
        default_scope="bf16kv-bf16vit",
        inherit_dflash2_draft_body=False,
    )
    draft_quantization: DraftQuantizationParameters = DraftQuantizationParameters(
        draft_head_choices=("nvfp4", "mxfp8", "bf16"),
        draft_body_choices=("mxfp8", "bf16"),
    )
    packed_prefill: PackedPrefillParameters = PackedPrefillParameters(enabled=True)
    ocr_options: PaddleOCRVLOptions = PaddleOCRVLOptions()

    def validate(self, context: ParameterContext) -> None:
        if (
            self.speculation is not None
            and context.checkpoint is not None
            and context.checkpoint.draft_bytes <= 0
        ):
            raise UsageError(
                f"{context.alias}: DFlash2 speculation is not supported on {context.checkpoint.alias}"
            )
        super().validate(context)

    def adjust_weights_bytes(self, weights_bytes: int, context: ParameterContext) -> int:
        weights_bytes = super().adjust_weights_bytes(weights_bytes, context)
        if self.speculation is None or self.ocr_options.no_draft:
            return weights_bytes
        head = self.draft_quantization.draft_head_quantization or "nvfp4"
        if head == "bf16":
            return weights_bytes
        if head == "mxfp8":
            return weights_bytes + mxfp8_packed_bytes(VOCABULARY, HIDDEN)
        return weights_bytes + VOCABULARY * (HIDDEN // 2 + HIDDEN // 16) + 4


def draft_snapshot_path(snapshot: Path, explicit: str | None) -> Path:
    """Return the candidate local DFlash2 checkpoint path from --draft-checkpoint or <model>/dflash2."""
    return Path(explicit) if explicit is not None else Path(snapshot) / DRAFT_SUBDIR


def validate_local_draft_snapshot(candidate: Path) -> Path:
    """Verify a local DFlash2 checkpoint directory contains weights and return its resolved path."""
    candidate = Path(candidate)
    if has_draft_checkpoint_files(candidate, allow_sharded=True):
        return candidate.resolve()
    raise FileNotFoundError(
        f"DFlash2 drafter checkpoint not found at {candidate}; "
        "pass --draft-checkpoint <dir> or --no-draft / --no-mtp"
    )


def resolve_local_draft_snapshot(snapshot: Path, explicit: str | Path | None) -> Path:
    """Resolve and validate the local DFlash2 checkpoint directory."""
    return validate_local_draft_snapshot(
        draft_snapshot_path(snapshot, None if explicit is None else str(explicit))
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
    from .bootstrap import PreparationConfig, prepare as prepare_model

    if plan.world_size != 1 or ranks is not None:
        raise ValueError("PaddleOCR-VL preparation supports one local GPU (TP=1)")
    kwargs = common_preparation_kwargs(
        plan,
        compile_forwards=compile_forwards,
        kernel_cache=kernel_cache,
        retain_graphs=retain_graphs,
    )
    params: PaddleOCRVLParameters = kwargs["parameters"]
    use_draft = plan.speculation is not None and not params.ocr_options.no_draft
    draft_snapshot = (
        draft_snapshot_path(snapshot, params.ocr_options.draft_checkpoint) if use_draft else None
    )
    config = PreparationConfig(**kwargs, draft_snapshot=draft_snapshot)
    return prepare_model(snapshot, config, progress=progress, core_storage=core_storage)


def usage(prepared):
    return (RankUsage(prepared.memory_report["pages"], prepared.memory_report["free_device_bytes"]),)


_RECIPE_CONFIG_MATCHER = (
    {"matches_config": matches_paddleocr_vl_config}
    if "matches_config" in Recipe.__dataclass_fields__
    else {}
)

RECIPE = Recipe(
    name="paddleocr_vl",
    served_model_name="PaddleOCR-VL-1.8",
    # Model card (https://huggingface.co/PaddlePaddle/PaddleOCR-VL-1.8) runs greedy decoding.
    # Deterministic top_k=1 with the minimum positive temperature floor matches greedy decoding
    # while keeping top_k bounded to [1, 16] for sparse top-16 DFlash2 verification.
    sampling_defaults=SamplingDefaults(
        temperature=0.01,
        top_p=1.0,
        top_k=1,
        min_p=0.0,
        repetition_penalty=1.0,
        presence_penalty=0.0,
        frequency_penalty=0.0,
        ranges={
            "temperature": SamplingRange(0.01, 1.0),
            "top_p": SamplingRange(0.5, 1.0),
            "top_k": SamplingRange(1, 16),
            "presence_penalty": SamplingRange(0.0, 2.0),
            "repetition_penalty": SamplingRange(1.0, 1.3),
        },
    ),
    prepare=prepare,
    usage=usage,
    **_RECIPE_CONFIG_MATCHER,
    checkpoints=(
        Checkpoint(
            alias="paddleocr-vl",
            repository="PaddlePaddle/PaddleOCR-VL-1.8",
            revision="7ce6ff8e4aac449e61f6086641912161b09216ae",
            architecture="PaddleOCRVLForConditionalGeneration",
            stored_bytes=1_917_255_968,
            device_bytes=1_917_255_968,
            draft_bytes=0,
            expansion_bytes=1 << 30,
        ),
    ),
    context=8192,
    page_tokens=PAGE_TOKENS,
    parameters=PaddleOCRVLParameters(
        max_concurrency=64,
        max_concurrency_limit=64,
        prefill_chunk=8192,
        speculation=None,
        vision=VisionParameters(separable_encoder=True),
    ),
    verification_rows=0,
    benchmark_world_sizes=(1,),
    speculation_study=False,
    max_images=4,
    image_bytes=32 << 20,
    ranks=MappingProxyType({
        1: RankCosts(
            STATE_ROW_BYTES_PLAIN_TEXT,
            KV_PAGE_BYTES_BF16,
            2 << 30,
            vision_bytes=VISION_BYTES,
            vision_slot_bytes=VISION_SLOT_BYTES,
            image_state_row_bytes=STATE_ROW_BYTES_PLAIN_IMAGE,
        )
    }),
    plain_ranks=MappingProxyType({
        1: RankCosts(
            STATE_ROW_BYTES_PLAIN_TEXT,
            KV_PAGE_BYTES_BF16,
            2 << 30,
            vision_bytes=VISION_BYTES,
            vision_slot_bytes=VISION_SLOT_BYTES,
            image_state_row_bytes=STATE_ROW_BYTES_PLAIN_IMAGE,
        )
    }),
)
