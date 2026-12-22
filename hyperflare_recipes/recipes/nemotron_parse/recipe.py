# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Nemotron-3.5-Parse single-GPU SM120 Flare recipe declaration (with native 1-step MTP)."""

from __future__ import annotations

from dataclasses import dataclass, fields
from types import MappingProxyType

from ignition.declaration import Checkpoint, RankCosts, RankUsage, Recipe, SamplingDefaults
from ignition.parameters import RecipeParameters, SpeculationParameters, VisionParameters
from ignition.preparation.bootstrap import common_preparation_kwargs

from hyperflare_recipes.parameters import NativeDenseActivationsParameters, OnlineMXFP8Parameters

from .config import (
    FEATURES_PER_REQUEST,
    HIDDEN,
    MAX_CONTEXT,
    MAX_IMAGES,
    PAGE_TOKENS,
    PATCH_CAPACITIES,
    VISION_PATCH_FEATURES,
    matches_nemotron_parse_config,
)

# Image feature slot: 4,096 BF16 vectors at hidden=1024 -> 8 MiB/slot.
VISION_SLOT_BYTES = FEATURES_PER_REQUEST * HIDDEN * 2  # 8,388,608
# Patch upload buffer (13,312 * 768 * 4) + metadata (~41 MiB).
VISION_INPUT_BYTES = PATCH_CAPACITIES[-1] * VISION_PATCH_FEATURES * 4 + 4096
# 27-layer C-RADIOv4-SO400M BF16 tower (~825 MiB) + FP32 pos_embed_t (~75 MiB) + neck (~15 MiB).
VISION_TOWER_BYTES = 960_000_000
VISION_BYTES = VISION_TOWER_BYTES + VISION_INPUT_BYTES

# Exact continuation & KV page footprints (BF16 KV worst-case; FP8 KV is 2x smaller):
# 10 NoPE GQA layers (8 KVH * 64 D * 128 tok * 2 (K,V) * 2 B = 2,621,440 B/page) + last_hidden + consumed_tokens.
KV_PAGE_BYTES_BF16 = 2_621_440
STATE_ROW_BYTES = 2_623_744


@dataclass(frozen=True)
class NemotronParseParameters(RecipeParameters):
    """Preparation parameters for Nemotron-3.5-Parse (C-RADIOv4 + 10L NoPE GQA + 1-step MTP)."""

    native_dense_activations: NativeDenseActivationsParameters = NativeDenseActivationsParameters()
    online_mxfp8: OnlineMXFP8Parameters = OnlineMXFP8Parameters(
        supported_scopes=(
            "bf16kv",
            "llm-bf16kv-bf16vit",
            "llm-fp8kv-bf16vit",
            "all-head-bf16kv-bf16vit",
            "all-head-fp8kv-bf16vit",
            "all-head-bf16kv-fp8attn",
            "all-head-fp8kv-fp8attn",
            "all-head-bf16kv-fp8vit",
            "all-head-fp8kv-fp8vit",
            "llm-only",
        ),
        default_scope="all-head-fp8kv-fp8attn",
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
        raise ValueError("Nemotron-3.5-Parse preparation supports one local GPU (TP=1)")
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


_OFFICIAL_REPO = "nvidia/Nemotron-3.5-Parse"
_OFFICIAL_REVISION = "c06ae3d0360b0c7ad02dd2c8ca678eb8d379f423"
_OFFICIAL_STORED_BYTES = 2_523_266_640
_OFFICIAL_DEVICE_BYTES = 1_300_000_000
_RECIPE_SUPPORTS_MATCHES_CONFIG = any(f.name == "matches_config" for f in fields(Recipe))


def _checkpoint(alias: str) -> Checkpoint:
    return Checkpoint(
        alias=alias,
        repository=_OFFICIAL_REPO,
        revision=_OFFICIAL_REVISION,
        architecture="RadioMBartPrefixForCausalLM",
        stored_bytes=_OFFICIAL_STORED_BYTES,
        device_bytes=_OFFICIAL_DEVICE_BYTES,
        expansion_bytes=1 << 30,
    )


RECIPE = Recipe(
    name="nemotron_parse",
    served_model_name="Nemotron-3.5-Parse",
    # Official generation_config.json and README.md specify do_sample=False,
    # temperature=0.0, top_k=1, repetition_penalty=1.1; SamplingDefaults requires
    # positive finite temperature (top_k=1 enforces exact greedy selection):
    # https://huggingface.co/nvidia/Nemotron-3.5-Parse.
    sampling_defaults=SamplingDefaults(
        temperature=0.01,
        top_p=1.0,
        top_k=1,
        min_p=0.0,
        repetition_penalty=1.1,
        presence_penalty=0.0,
        frequency_penalty=0.0,
    ),
    prepare=prepare,
    usage=usage,
    **({"matches_config": matches_nemotron_parse_config} if _RECIPE_SUPPORTS_MATCHES_CONFIG else {}),
    checkpoints=(
        _checkpoint("nemotron-3.5-parse"),
        _checkpoint("nemotron-parse"),
    ),
    context=MAX_CONTEXT,
    page_tokens=PAGE_TOKENS,
    parameters=NemotronParseParameters(
        max_concurrency=64,
        max_concurrency_limit=64,
        prefill_chunk=4096,
        speculation=SpeculationParameters(
            draft_tokens=1,
            max_draft_tokens=1,
            token_capacity=128,
            packed_verification=False,
        ),
        vision=VisionParameters(separable_encoder=True),
    ),
    verification_rows=0,
    max_images=MAX_IMAGES,
    image_bytes=32 << 20,
    ranks=MappingProxyType({
        1: RankCosts(
            STATE_ROW_BYTES,
            KV_PAGE_BYTES_BF16,
            2 << 30,
            vision_bytes=VISION_BYTES,
            vision_slot_bytes=VISION_SLOT_BYTES,
            image_state_row_bytes=STATE_ROW_BYTES,
        )
    }),
    plain_ranks=MappingProxyType({
        1: RankCosts(
            STATE_ROW_BYTES,
            KV_PAGE_BYTES_BF16,
            2 << 30,
            vision_bytes=VISION_BYTES,
            vision_slot_bytes=VISION_SLOT_BYTES,
            image_state_row_bytes=STATE_ROW_BYTES,
        )
    }),
)
