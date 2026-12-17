# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Qwen3-TTS-12Hz-1.7B-Base native Hyperflare #1140 streaming TTS recipe registration."""

from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType

from ignition.declaration import Checkpoint, RankCosts, RankUsage, Recipe, SamplingDefaults
from ignition.parameters import RecipeParameters
from ignition.preparation.bootstrap import common_preparation_kwargs

from .config import PAGE_TOKENS


@dataclass(frozen=True)
class Qwen3TTSParameters(RecipeParameters):
    """Preparation parameters for Qwen3-TTS-12Hz-1.7B-Base checkpoints."""


def prepare(snapshot, plan, *, compile_forwards, kernel_cache, progress, retain_graphs=False,
            core_storage=None, ranks=None):
    from .bootstrap import PreparationConfig, prepare_model

    if plan.world_size != 1 or ranks is not None:
        raise ValueError("Qwen3-TTS preparation currently targets 1 GPU")
    config = PreparationConfig(
        **common_preparation_kwargs(plan, compile_forwards=compile_forwards,
                                    kernel_cache=kernel_cache, retain_graphs=retain_graphs),
        devices=(0,),
    )
    return prepare_model(snapshot, config, progress=progress, core_storage=core_storage)


def usage(prepared):
    report = prepared.memory_report
    return (RankUsage(report["pages"], report["free_device_bytes"]),)


RECIPE = Recipe(
    name="qwen3_tts",
    prepare=prepare,
    usage=usage,
    served_model_name="qwen3-tts-12hz-1.7b-base",
    sampling_defaults=SamplingDefaults(
        temperature=0.9, top_p=1.0, top_k=50, min_p=0.0,
        repetition_penalty=1.05, presence_penalty=0.0, frequency_penalty=0.0,
    ),
    checkpoints=(
        Checkpoint(
            alias="qwen3-tts-1.7b-base",
            repository="Qwen/Qwen3-TTS-12Hz-1.7B-Base",
            revision="main",
            architecture="Qwen3TTSForConditionalGeneration",
            served_model_name="qwen3-tts-12hz-1.7b-base",
            stored_bytes=2_900_000_000,
            device_bytes=3_800_000_000,
            ranks={1: RankCosts(1_048_576, PAGE_TOKENS * 16, 1 << 30)},
            plain_ranks={1: RankCosts(1_048_576, PAGE_TOKENS * 16, 1 << 30)},
        ),
    ),
    context=512,
    page_tokens=PAGE_TOKENS,
    verification_rows=0,
    max_images=0,
    image_bytes=0,
    parameters=Qwen3TTSParameters(
        max_concurrency=2,
        max_concurrency_limit=4,
        prefill_chunk=256,
    ),
    benchmark_world_sizes=(1,),
    ranks=MappingProxyType({1: RankCosts(1_048_576, PAGE_TOKENS * 16, 1 << 30)}),
    plain_ranks=MappingProxyType({1: RankCosts(1_048_576, PAGE_TOKENS * 16, 1 << 30)}),
)
