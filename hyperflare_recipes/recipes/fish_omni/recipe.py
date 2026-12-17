# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""FishOmni (fishaudio/realtime1-mini-thinker) recipe registration and TP2 defaults."""

from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType

from ignition.declaration import Checkpoint, RankCosts, RankUsage, Recipe, SamplingDefaults
from ignition.parameters import RecipeParameters
from ignition.preparation.bootstrap import common_preparation_kwargs

from .config import AUDIO_FEATURES_PER_REQUEST, AUDIO_MAX_CLIPS, PAGE_TOKENS


@dataclass(frozen=True)
class FishOmniParameters(RecipeParameters):
    """Preparation parameters for FishOmni (realtime1-mini-thinker) checkpoints."""

    audio_encoder_bf16: bool = True


def prepare(snapshot, plan, *, compile_forwards, kernel_cache, progress, retain_graphs=False,
            core_storage=None, ranks=None):
    from .bootstrap import PreparationConfig, prepare_model, prepare_rank

    if plan.world_size not in (1, 2):
        raise ValueError("FishOmni preparation requires 1 or 2 GPUs")
    if plan.world_size == 1 and ranks is not None:
        raise ValueError("single-rank FishOmni preparation does not use a multi-host rendezvous")
    config = PreparationConfig(
        **common_preparation_kwargs(plan, compile_forwards=compile_forwards,
                                    kernel_cache=kernel_cache, retain_graphs=retain_graphs),
        devices=tuple(range(plan.world_size)) if ranks is None else (0,) * plan.world_size,
        hosts=None if ranks is None else ranks.hosts,
    )
    if plan.world_size == 1:
        return prepare_model(snapshot, config, progress=progress, core_storage=core_storage)
    from ignition.preparation.rank_group import prepare_group

    return prepare_group(
        snapshot, config, prepare_rank, progress=progress, core_storage=core_storage,
        ranks=ranks, checkpoint=plan.checkpoint,
    )


def usage(prepared):
    report = prepared.memory_report
    return tuple(RankUsage(rank["pages"], rank["free_device_bytes"]) for rank in report.get("ranks", (report,)))


RECIPE = Recipe(
    name="fish_omni",
    prepare=prepare,
    usage=usage,
    served_model_name="realtime1-mini-thinker",
    sampling_defaults=SamplingDefaults(
        temperature=0.6, top_p=0.95, top_k=40, min_p=0.0,
        repetition_penalty=1.0, presence_penalty=0.0, frequency_penalty=0.0,
    ),
    checkpoints=(
        Checkpoint(
            alias="fish-realtime1-mini-thinker",
            repository="fishaudio/realtime1-mini-thinker",
            revision="main",
            architecture="FishOmniModel",
            served_model_name="realtime1-mini-thinker",
            stored_bytes=22_154_500_000,
            device_bytes=23_200_000_000,
            ranks={
                1: RankCosts(105_000_000, 655_360, 2 << 30),
                2: RankCosts(56_000_000, 327_680, 1_500_000_000),
            },
            plain_ranks={
                1: RankCosts(105_000_000, 655_360, 2 << 30),
                2: RankCosts(56_000_000, 327_680, 1_500_000_000),
            },
        ),
    ),
    context=65536,
    page_tokens=PAGE_TOKENS,
    verification_rows=0,
    max_images=0,
    image_bytes=0,
    parameters=FishOmniParameters(
        max_concurrency=4,
        max_concurrency_limit=8,
        prefill_chunk=2048,
    ),
    benchmark_world_sizes=(2,),
    ranks=MappingProxyType({
        1: RankCosts(105_000_000, 655_360, 2 << 30),
        2: RankCosts(56_000_000, 327_680, 1_500_000_000),
    }),
    plain_ranks=MappingProxyType({
        1: RankCosts(105_000_000, 655_360, 2 << 30),
        2: RankCosts(56_000_000, 327_680, 1_500_000_000),
    }),
)
