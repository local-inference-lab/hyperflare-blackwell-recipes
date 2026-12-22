# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""OvisOCR3 / Qwen3.5-0.8B single-GPU Flare recipe declaration."""

from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType

from ignition.declaration import Checkpoint, RankCosts, RankUsage, Recipe, SamplingDefaults
from ignition.errors import UsageError
from ignition.parameters import ParameterContext, RecipeParameters, VisionParameters
from ignition.preparation.bootstrap import common_preparation_kwargs

from hyperflare_recipes.parameters import NativeDenseActivationsParameters, OnlineMXFP8Parameters

from .config import (
    FEATURES_PER_REQUEST,
    HIDDEN,
    PAGE_TOKENS,
    PATCH_CAPACITIES,
    VISION_PATCH_FEATURES,
)

# Image feature slot: 16,384 BF16 vectors at hidden=1024 -> 32 MiB/slot.
VISION_SLOT_BYTES = FEATURES_PER_REQUEST * HIDDEN * 2  # 33,554,432
# Patch upload buffer (32,768 * 1536 * 4) + bilinear interpolation & 2D position metadata (~194 MiB).
VISION_INPUT_BYTES = PATCH_CAPACITIES[-1] * VISION_PATCH_FEATURES * 4 + PATCH_CAPACITIES[-1] * 64 + 1024
# Exact 12-layer BF16 vision tower + patch_embed + pos_embed + 2x2 Spatial PatchMerger (100,592,896 params * 2 B).
VISION_TOWER_BYTES = 201_185_792
VISION_BYTES = VISION_TOWER_BYTES + VISION_INPUT_BYTES

# Exact continuation & KV page footprints (BF16 KV worst-case; FP8 KV is smaller):
# 18 GDN layers (6144x3 BF16 conv + 16x128x128 FP32 state) + 6 full KV pages + last_hidden + consumed_tokens.
STATE_ROW_BYTES_TEXT = 21_113_088
STATE_ROW_BYTES_IMAGE = 21_113_344  # +256 B aligned 3-axis rotary_offset
KV_PAGE_BYTES_BF16 = 1_572_864


@dataclass(frozen=True)
class OvisOCR3Parameters(RecipeParameters):
    """Preparation parameters for OvisOCR3 (Qwen3.5-0.8B architecture)."""

    native_dense_activations: NativeDenseActivationsParameters = NativeDenseActivationsParameters()
    online_mxfp8: OnlineMXFP8Parameters = OnlineMXFP8Parameters(
        supported_scopes=(
            "llm-bf16kv-bf16vit",
            "llm-bf16kv-mxfp8vit",
            "llm-bf16kv-fp8vit",
            "llm-fp8kv-bf16vit",
            "llm-fp8kv-mxfp8vit",
            "llm-fp8kv-fp8vit",
            "llm-head-bf16kv-bf16vit",
            "llm-head-bf16kv-mxfp8vit",
            "llm-head-bf16kv-fp8vit",
            "llm-head-fp8kv-bf16vit",
            "llm-head-fp8kv-mxfp8vit",
            "llm-head-fp8kv-fp8vit",
        ),
        default_scope="llm-bf16kv-bf16vit",
    )

    def validate(self, context: ParameterContext) -> None:
        if self.speculation is not None:
            raise UsageError(f"{context.alias}: speculative decoding is not supported")
        super().validate(context)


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
        raise ValueError("OvisOCR3 preparation supports one local GPU (TP=1)")
    kwargs = common_preparation_kwargs(
        plan,
        compile_forwards=compile_forwards,
        kernel_cache=kernel_cache,
        retain_graphs=retain_graphs,
    )
    config = PreparationConfig(**kwargs)
    return prepare_model(snapshot, config, progress=progress, core_storage=core_storage)


def usage(prepared):
    return (RankUsage(prepared.memory_report["pages"], prepared.memory_report["free_device_bytes"]),)


_OFFICIAL_REPO = "ATH-MaaS/OvisOCR3"
_OFFICIAL_REVISION = "5836ee09721235682afe7229595b688e7ba750bb"
_OFFICIAL_STORED_BYTES = 1_706_030_528
_OFFICIAL_DEVICE_BYTES = 1_504_786_048


RECIPE = Recipe(
    name="ovis_ocr3",
    served_model_name="OvisOCR3",
    # Official generation_config.json and README.md specify do_sample=False,
    # temperature=0.0; SamplingDefaults requires positive finite temperature
    # (top_k=1 enforces exact greedy selection): https://huggingface.co/ATH-MaaS/OvisOCR3.
    sampling_defaults=SamplingDefaults(
        temperature=0.01,
        top_p=1.0,
        top_k=1,
        min_p=0.0,
        repetition_penalty=1.0,
        presence_penalty=0.0,
        frequency_penalty=0.0,
    ),
    prepare=prepare,
    usage=usage,
    checkpoints=(
        Checkpoint(
            alias="ovis-ocr3",
            repository=_OFFICIAL_REPO,
            revision=_OFFICIAL_REVISION,
            architecture="Qwen3_5ForConditionalGeneration",
            stored_bytes=_OFFICIAL_STORED_BYTES,
            device_bytes=_OFFICIAL_DEVICE_BYTES,
            expansion_bytes=1 << 30,
        ),
    ),
    context=32768,
    page_tokens=PAGE_TOKENS,
    parameters=OvisOCR3Parameters(
        max_concurrency=64,
        max_concurrency_limit=64,
        prefill_chunk=4096,
        vision=VisionParameters(separable_encoder=True),
    ),
    verification_rows=0,
    max_images=8,
    image_bytes=32 << 20,
    ranks=MappingProxyType({
        1: RankCosts(
            STATE_ROW_BYTES_TEXT,
            KV_PAGE_BYTES_BF16,
            2 << 30,
            vision_bytes=VISION_BYTES,
            vision_slot_bytes=VISION_SLOT_BYTES,
            image_state_row_bytes=STATE_ROW_BYTES_IMAGE,
        )
    }),
    plain_ranks=MappingProxyType({
        1: RankCosts(
            STATE_ROW_BYTES_TEXT,
            KV_PAGE_BYTES_BF16,
            2 << 30,
            vision_bytes=VISION_BYTES,
            vision_slot_bytes=VISION_SLOT_BYTES,
            image_state_row_bytes=STATE_ROW_BYTES_IMAGE,
        )
    }),
)
