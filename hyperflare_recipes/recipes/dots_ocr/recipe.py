# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Dots.OCR (dots-studio/dots.mocr) single-GPU Flare recipe declaration."""

from __future__ import annotations

from dataclasses import dataclass, replace
from types import MappingProxyType

from ignition.declaration import Checkpoint, RankCosts, RankUsage, Recipe, SamplingDefaults
from ignition.errors import UsageError
from ignition.parameters import ParameterContext, RecipeParameters, VisionParameters
from ignition.preparation.bootstrap import common_preparation_kwargs

from hyperflare_recipes.parameters import NativeDenseActivationsParameters, OnlineMXFP8Parameters

# Image feature slot: 16,384 BF16 vectors at hidden=1536 -> 50.3 MiB/slot.
VISION_SLOT_BYTES = 16_384 * 1536 * 2
# Patch upload buffer (32,768 * 1176 * 4) + position/cu_seqlens metadata (~154 MiB).
VISION_INPUT_BYTES = 32_768 * 1176 * 4 + (1 << 20)
# 42-layer BF16 vision tower + patch_embed + merger (~2.52 GB).
VISION_TOWER_BYTES = 2_524_200_000
VISION_BYTES = VISION_TOWER_BYTES + VISION_INPUT_BYTES
# Unit-scale FP8 E4M3 KV halves each 128-token page and its continuation partial-page copy.
_FP8_KV_SCOPES = frozenset(("all", "all-head", "llm-only"))
_FP8_KV_PAGE_SAVINGS = 1_835_008


@dataclass(frozen=True)
class DotsOCRParameters(RecipeParameters):
    """Preparation parameters for dots-studio/dots.mocr."""

    native_dense_activations: NativeDenseActivationsParameters = NativeDenseActivationsParameters()
    online_mxfp8: OnlineMXFP8Parameters = OnlineMXFP8Parameters(
        supported_scopes=("all", "all-head", "bf16kv", "all-head-bf16kv", "bf16kv-fp8vit", "all-head-bf16kv-fp8vit", "llm-only"),
        default_scope="bf16kv-fp8vit",
    )

    def adjust_rank_costs(self, costs: RankCosts, context: ParameterContext) -> RankCosts:
        if (
            self.online_mxfp8.enabled
            and (self.online_mxfp8.scope or self.online_mxfp8.default_scope) in _FP8_KV_SCOPES
        ):
            costs = replace(
                costs,
                page_bytes=costs.page_bytes - _FP8_KV_PAGE_SAVINGS,
                state_row_bytes=costs.state_row_bytes - _FP8_KV_PAGE_SAVINGS,
            )
        return super().adjust_rank_costs(costs, context)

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
        raise ValueError("Dots.OCR preparation supports one local GPU (TP=1)")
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


RECIPE = Recipe(
    name="dots_ocr",
    served_model_name="dots.mocr",
    # The Hugging Face model card (https://huggingface.co/dots-studio/dots.mocr) omits
    # explicit sampling defaults and directs document parsing to upstream `dots_mocr/parser.py`
    # (https://github.com/rednote-hilab/dots.mocr/blob/master/dots_mocr/parser.py):
    # temperature=0.1, top_p=1.0; remaining sampling parameters keep neutral defaults.
    sampling_defaults=SamplingDefaults(
        temperature=0.1,
        top_p=1.0,
        top_k=-1,
        min_p=0.0,
        repetition_penalty=1.0,
        presence_penalty=0.0,
        frequency_penalty=0.0,
    ),
    prepare=prepare,
    usage=usage,
    checkpoints=(
        Checkpoint(
            alias="dots-ocr",
            repository="dots-studio/dots.mocr",
            revision="6f8b484f2b2ab8f8fb7817ca41b38958776ca9aa",
            architecture="DotsOCRForCausalLM",
            stored_bytes=6_078_358_528,
            device_bytes=6_078_358_528 - VISION_TOWER_BYTES,
            expansion_bytes=2 << 30,
        ),
    ),
    context=16384,
    page_tokens=128,
    parameters=DotsOCRParameters(
        max_concurrency=32,
        max_concurrency_limit=64,
        prefill_chunk=4096,
        vision=VisionParameters(separable_encoder=True),
    ),
    verification_rows=0,
    max_images=8,
    image_bytes=32 << 20,
    ranks=MappingProxyType({
        1: RankCosts(
            3_673_344,
            3_670_016,
            2 << 30,
            vision_bytes=VISION_BYTES,
            vision_slot_bytes=VISION_SLOT_BYTES,
        )
    }),
    plain_ranks=MappingProxyType({
        1: RankCosts(
            3_673_344,
            3_670_016,
            2 << 30,
            vision_bytes=VISION_BYTES,
            vision_slot_bytes=VISION_SLOT_BYTES,
        )
    }),
)
