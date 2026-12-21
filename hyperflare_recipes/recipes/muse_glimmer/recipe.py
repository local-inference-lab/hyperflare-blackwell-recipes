# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Muse Glimmer 1.5 NVFP4 text generation on one or two hosts."""

from dataclasses import dataclass, replace
from pathlib import Path
from types import MappingProxyType

from ignition.declaration import Checkpoint, RankCosts, RankUsage, Recipe, SamplingDefaults
from ignition.parameters import RecipeParameters, SpeculationParameters
from ignition.preparation.bootstrap import common_preparation_kwargs

from hyperflare_recipes.parameters import NativeDenseActivationsParameters
from .config import ModelConfig, PAGE_TOKENS

# The planner adds the BF16 embedding expansion to the packed text weights.
_TEXT_BYTES = 15_670_316_280
# W4A16 assistant and five independently calibrated context KV projections.
_DRAFT_BYTES = 1_870_207_632 + 5 * (2048 * 6656 * 9 // 16 + 4)
_EMBEDDING_EXPANSION = 202048 * 6656 * (32 - 9) // 16 - 4


@dataclass(frozen=True)
class MuseGlimmerParameters(RecipeParameters):
    native_dense_activations: NativeDenseActivationsParameters = NativeDenseActivationsParameters()


def inspect_replacement(metadata, replacement):
    ModelConfig.load(metadata)
    return replace(replacement, device_bytes=_TEXT_BYTES + _DRAFT_BYTES,
                   draft_bytes=_DRAFT_BYTES, expansion_bytes=_EMBEDDING_EXPANSION)


def prepare(snapshot, plan, *, compile_forwards, kernel_cache, progress, retain_graphs=False,
            core_storage=None, ranks=None):
    from ignition.preparation.rank_group import prepare_group
    from .bootstrap import PreparationConfig, prepare as prepare_single, prepare_rank

    if plan.world_size != (1 if ranks is None else 2):
        raise ValueError("Glimmer requires one GPU per host on one or two hosts")
    draft_snapshot = None
    if plan.speculation is not None:
        from huggingface_hub import snapshot_download
        from hyperflare_recipes.components.draft_snapshot import SINGLE_FILE_DRAFT_ALLOW_PATTERNS
        from .draft_config import REPOSITORY, REVISION

        draft_snapshot = Path(snapshot_download(
            REPOSITORY, revision=REVISION, cache_dir=plan.hub_cache,
            allow_patterns=SINGLE_FILE_DRAFT_ALLOW_PATTERNS,
        ))
    config = PreparationConfig(
        draft_snapshot=draft_snapshot,
        devices=(0,) * plan.world_size,
        hosts=None if ranks is None else ranks.hosts,
        **common_preparation_kwargs(
            plan, compile_forwards=compile_forwards, kernel_cache=kernel_cache, retain_graphs=retain_graphs,
        ),
    )
    if ranks is None:
        return prepare_single(snapshot, config, progress=progress, core_storage=core_storage)
    return prepare_group(snapshot, config, prepare_rank, progress=progress, core_storage=core_storage,
                         ranks=ranks, checkpoint=plan.checkpoint)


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
    checkpoints=(Checkpoint(
        alias="muse-glimmer-1.5-30b-nvfp4",
        repository="meta-models/Muse-Glimmer-1.5-30B-NVFP4",
        revision="10be8b0abc62ea899ac715f7d9ad29517b203604",
        architecture="MuseGlimmerForConditionalGeneration",
        stored_bytes=17_401_429_896,
        draft_bytes=_DRAFT_BYTES,
        device_bytes=_TEXT_BYTES + _DRAFT_BYTES,
        expansion_bytes=_EMBEDDING_EXPANSION,
    ),),
    context=262_144,
    page_tokens=PAGE_TOKENS,
    verification_rows=0,
    parameters=MuseGlimmerParameters(
        max_concurrency=4, max_concurrency_limit=4, prefill_chunk=2048,
        speculation=SpeculationParameters(
            method="dflash2", supported_methods=("dflash2",),
            draft_tokens=15, max_draft_tokens=15, packed_verification=True,
            token_capacity=16, graph_budget=8,
        ),
    ),
    # Each TP2 rank holds one global KV head. Allow room for transport buffers
    # and the replicated DFlash2 selector and convolutions during preparation.
    ranks=MappingProxyType({
        1: RankCosts(100 << 20, 1_703_936, 4 << 30),
        2: RankCosts(50 << 20, 851_968, 5 << 30),
    }),
    plain_ranks=MappingProxyType({
        1: RankCosts(80 << 20, 1_703_936, 4 << 30),
        2: RankCosts(40 << 20, 851_968, 5 << 30),
    }),
)
