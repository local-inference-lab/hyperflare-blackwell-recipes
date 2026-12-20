# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Muse-Glimmer-1.5-30B EXL3 (3.0-6.0 bpw) and BF16 recipe declaration."""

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
    PromptLogprobsParameters,
    RecipeParameters,
    SpeculationParameters,
)
from ignition.preparation.bootstrap import common_preparation_kwargs

from hyperflare_recipes.parameters import (
    KvCacheDtypeParameters,
    NativeDenseActivationsParameters,
    OnlineMXFP8Parameters,
)
from .config import (
    ModelConfig,
    PAGE_TOKENS,
    estimate_bf16_text_bytes,
    estimate_exl3_text_bytes,
)

# Fixed per-rank graph/staging budget covering captured CUDA graphs, Trellis FP16 staging, and c_tmp.
_GRAPH_BYTES = 4 << 30
# QAT W4A16_NVFP4 DFlash-2 draft bytes (`meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant`).
_DRAFT_BYTES = 1_870_271_176

# Exact FP8 KV continuation row and paged global-layer bytes (39 SWA-2048 + 13 Global NoPE, 2 KV heads, d=128).
_PLAIN_RANKS = MappingProxyType(
    {
        1: RankCosts(41_943_040, 851_968, _GRAPH_BYTES),
        2: RankCosts(20_971_520, 425_984, _GRAPH_BYTES),
        4: RankCosts(20_971_520, 425_984, _GRAPH_BYTES),
    }
)
# With 5 DFlash-2 SWA-2048 FP8 draft rings (8 KV heads, d=128).
_DFLASH_RANKS = MappingProxyType(
    {
        1: RankCosts(62_914_560, 851_968, _GRAPH_BYTES),
        2: RankCosts(31_457_280, 425_984, _GRAPH_BYTES),
        4: RankCosts(26_214_400, 425_984, _GRAPH_BYTES),
    }
)


def _muse_glimmer_bf16_rank_costs(costs: Any, context: ParameterContext) -> tuple[int, int]:
    """Return exact BF16 KV state row and page bytes (2x FP8 for aligned Muse-Glimmer rows)."""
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


def _inspect_replacement(metadata: Path, replacement: Checkpoint) -> Checkpoint | None:
    """Validate local/hub Muse-Glimmer metadata and compute exact EXL3/BF16 text-only device bytes."""
    raw = json.loads((metadata / "config.json").read_text())
    if not isinstance(raw.get("text_config"), dict):
        return None
    try:
        config = ModelConfig.from_dict(raw)
    except ValueError as exc:
        raise UsageError(str(exc)) from exc

    device_bytes = (
        estimate_exl3_text_bytes(config, world_size=1)
        if config.is_exl3
        else estimate_bf16_text_bytes(config, world_size=1)
    )
    max_pos = int(config.text.get("max_position_embeddings", RECIPE.context))
    effective_context = (min(max_pos, RECIPE.context) // PAGE_TOKENS) * PAGE_TOKENS
    if effective_context < PAGE_TOKENS:
        raise UsageError(f"Muse-Glimmer max_position_embeddings must be at least {PAGE_TOKENS}")
    context = None if effective_context == RECIPE.context else effective_context
    updated = replace(
        replacement,
        device_bytes=device_bytes,
        ranks=_DFLASH_RANKS,
        plain_ranks=_PLAIN_RANKS,
        draft_bytes=_DRAFT_BYTES,
        context=context,
    )
    return None if updated == replacement else updated


@dataclass(frozen=True)
class MuseGlimmerParameters(RecipeParameters):
    """Preparation parameters for Muse-Glimmer-1.5-30B EXL3 and BF16 checkpoints."""

    native_dense_activations: NativeDenseActivationsParameters = NativeDenseActivationsParameters()
    online_mxfp8: OnlineMXFP8Parameters = OnlineMXFP8Parameters()
    kv_cache_dtype: KvCacheDtypeParameters = KvCacheDtypeParameters(
        supported_dtypes=("fp8", "bf16"),
        bf16_rank_costs_fn=_muse_glimmer_bf16_rank_costs,
    )


def _resolve_draft_snapshot(snapshot: Path, plan) -> Path:
    """Resolve a local `assistant/` draft directory if present, otherwise fetch QAT NVFP4 from Hugging Face."""
    local_candidate = snapshot / "assistant"
    if (local_candidate / "config.json").is_file():
        return local_candidate
    sibling_candidate = snapshot.parent / "Muse-Glimmer-1.5-30B-NVFP4-assistant"
    if (sibling_candidate / "config.json").is_file():
        return sibling_candidate
    from huggingface_hub import snapshot_download
    from hyperflare_recipes.components.draft_snapshot import SINGLE_FILE_DRAFT_ALLOW_PATTERNS
    from .draft_config import REPOSITORY, REVISION

    return Path(
        snapshot_download(
            REPOSITORY,
            revision=REVISION,
            cache_dir=plan.hub_cache,
            allow_patterns=SINGLE_FILE_DRAFT_ALLOW_PATTERNS,
        )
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

    if plan.world_size not in (1, 2, 4):
        raise ValueError(f"Muse-Glimmer preparation supports TP1, TP2, or TP4; got {plan.world_size}")
    if ranks is not None and plan.world_size == 1:
        raise ValueError("single-GPU Muse-Glimmer preparation does not accept cross-node ranks")
    draft_snapshot = None
    if plan.speculation is not None:
        draft_snapshot = _resolve_draft_snapshot(Path(snapshot), plan)
    config = PreparationConfig(
        **common_preparation_kwargs(
            plan,
            compile_forwards=compile_forwards,
            kernel_cache=kernel_cache,
            retain_graphs=retain_graphs,
        ),
        devices=tuple(range(plan.world_size)),
        draft_snapshot=draft_snapshot,
    )
    if plan.world_size == 1:
        return prepare_single(snapshot, config, progress=progress, core_storage=core_storage)
    return prepare_group(
        snapshot,
        config,
        prepare_rank,
        progress=progress,
        core_storage=core_storage,
        checkpoint=plan.checkpoint,
    )


def usage(prepared):
    return tuple(
        RankUsage(rank["pages"], rank["free_device_bytes"])
        for rank in prepared.memory_report.get("ranks", (prepared.memory_report,))
    )


# EXL3 text-only resident weights (estimate_exl3_text_bytes) and published HF safetensors totals (-vb 16 vision).
_EXL3_3BPW_TEXT_BYTES = 13_151_304_068
_EXL3_3BPW_STORED_BYTES = 16_995_326_415
_EXL3_3P5BPW_TEXT_BYTES = 14_724_036_996
_EXL3_3P5BPW_STORED_BYTES = 18_568_058_842
_EXL3_4BPW_TEXT_BYTES = 16_296_769_924
_EXL3_4BPW_STORED_BYTES = 20_140_791_866
_EXL3_5BPW_TEXT_BYTES = 19_442_235_780
_EXL3_5BPW_STORED_BYTES = 23_286_257_576
_EXL3_6BPW_TEXT_BYTES = 22_587_701_636
_EXL3_6BPW_STORED_BYTES = 26_431_723_386
# BF16 text-only resident weights (51.88 GiB including 64-row 128-aligned lm_head pad) + BF16 vision tower (3.58 GiB).
_BF16_TEXT_BYTES = 55_710_413_824
_BF16_STORED_BYTES = 59_553_253_376

RECIPE = Recipe(
    name="muse_glimmer",
    served_model_name="Muse-Glimmer-1.5-30B",
    # Verified from meta-models/Muse-Glimmer-1.5-30B model card (temperature=1.0, top_p=0.95, top_k=64).
    sampling_defaults=SamplingDefaults(temperature=1.0, top_p=0.95, top_k=64),
    prepare=prepare,
    usage=usage,
    inspect_replacement=_inspect_replacement,
    checkpoints=(
        Checkpoint(
            alias="muse-glimmer-1.5-30b-exl3",
            repository="aktor-lab/Muse-Glimmer-1.5-30B-EXL3-4.0bpw",
            revision="0212845141565f02b3e7f3a68ce8e451211fc76c",
            architecture="MuseGlimmerForConditionalGeneration",
            stored_bytes=_EXL3_4BPW_STORED_BYTES,
            device_bytes=_EXL3_4BPW_TEXT_BYTES,
            draft_bytes=_DRAFT_BYTES,
            expansion_bytes=512 << 20,
        ),
        Checkpoint(
            alias="muse-glimmer-1.5-30b-exl3-3.0bpw",
            repository="aktor-lab/Muse-Glimmer-1.5-30B-EXL3-3.0bpw",
            revision="1b5f2e4dc539c8ad134bae676a1ce62865306c2d",
            architecture="MuseGlimmerForConditionalGeneration",
            stored_bytes=_EXL3_3BPW_STORED_BYTES,
            device_bytes=_EXL3_3BPW_TEXT_BYTES,
            draft_bytes=_DRAFT_BYTES,
            expansion_bytes=512 << 20,
        ),
        Checkpoint(
            alias="muse-glimmer-1.5-30b-exl3-3.5bpw",
            repository="aktor-lab/Muse-Glimmer-1.5-30B-EXL3-3.5bpw",
            revision="5386e440923c9c3d707335696d579448647b585d",
            architecture="MuseGlimmerForConditionalGeneration",
            stored_bytes=_EXL3_3P5BPW_STORED_BYTES,
            device_bytes=_EXL3_3P5BPW_TEXT_BYTES,
            draft_bytes=_DRAFT_BYTES,
            expansion_bytes=512 << 20,
        ),
        Checkpoint(
            alias="muse-glimmer-1.5-30b-exl3-5.0bpw",
            repository="aktor-lab/Muse-Glimmer-1.5-30B-EXL3-5.0bpw",
            revision="a2dae4b83b2f2cd101771ef76295fce041f8ec3b",
            architecture="MuseGlimmerForConditionalGeneration",
            stored_bytes=_EXL3_5BPW_STORED_BYTES,
            device_bytes=_EXL3_5BPW_TEXT_BYTES,
            draft_bytes=_DRAFT_BYTES,
            expansion_bytes=512 << 20,
        ),
        Checkpoint(
            alias="muse-glimmer-1.5-30b-exl3-6.0bpw",
            repository="aktor-lab/Muse-Glimmer-1.5-30B-EXL3-6.0bpw",
            revision="d76a6c89461b4089ab61c61906ac763d570002a1",
            architecture="MuseGlimmerForConditionalGeneration",
            stored_bytes=_EXL3_6BPW_STORED_BYTES,
            device_bytes=_EXL3_6BPW_TEXT_BYTES,
            draft_bytes=_DRAFT_BYTES,
            expansion_bytes=512 << 20,
        ),
        Checkpoint(
            alias="muse-glimmer-1.5-30b",
            repository="meta-models/Muse-Glimmer-1.5-30B",
            revision="4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa",
            architecture="MuseGlimmerForConditionalGeneration",
            stored_bytes=_BF16_STORED_BYTES,
            device_bytes=_BF16_TEXT_BYTES,
            draft_bytes=_DRAFT_BYTES,
            expansion_bytes=512 << 20,
        ),
    ),
    context=262144,
    page_tokens=PAGE_TOKENS,
    verification_rows=0,
    parameters=MuseGlimmerParameters(
        max_concurrency=32,
        max_concurrency_limit=64,
        prefill_chunk=4096,
        speculation=SpeculationParameters(
            draft_tokens=15,
            max_draft_tokens=15,
            token_capacity=128,
            packed_verification=True,
            graph_budget=64,
            method="dflash2",
            supported_methods=("dflash2",),
        ),
        prompt_logprobs=PromptLogprobsParameters(),
    ),
    ranks=_DFLASH_RANKS,
    plain_ranks=_PLAIN_RANKS,
)
