# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Inkling-2-Small single-GPU GB300 SM103 + Grace Parallax recipe."""

from __future__ import annotations

from types import MappingProxyType

from ignition.declaration import Checkpoint, RankCosts, RankUsage, Recipe
from ignition.preparation.bootstrap import common_preparation_kwargs

from hyperflare_recipes.recipes.inkling2.frontend import SAMPLING_DEFAULTS

# Shared with .pool; declared here to keep recipe imports free of torch.
PAGE_TOKENS = 64

try:
    from ignition.parameters import SpeculationParameters, VisionParameters
    from hyperflare_recipes.parameters import DraftQuantizationParameters, OnlineMXFP8Parameters
    from hyperflare_recipes.recipes.inkling2.recipe import Inkling2Parameters

    _HAS_RECIPE_PARAMETERS = True
except ImportError:
    from ignition.declaration import Speculation

    _HAS_RECIPE_PARAMETERS = False

# 8 global target layers + 1 global draft layer x 64 tok x 8 kv_heads x 2 (K|V) x 128 x 1B (FP8 E4M3FN) = 1,179,648 B
_PAGE_BYTES_DRAFT = 9 * PAGE_TOKENS * 8 * 2 * 128
_PAGE_BYTES_PLAIN = 8 * PAGE_TOKENS * 8 * 2 * 128
_STATE_ROW_DRAFT = (40 * 1088 + 4 * 256) * 8 * 2 * 128 + 48 * 3 * (2 * 1024 + 2 * 4608) * 2 + _PAGE_BYTES_DRAFT + 4608 * 4 + 8
_STATE_ROW_PLAIN = 40 * 1088 * 8 * 2 * 128 + 48 * 3 * (2 * 1024 + 2 * 4608) * 2 + _PAGE_BYTES_PLAIN + 4608 * 2 + 8
_GRAPH_BYTES = 5 << 30


def prepare(
    snapshot,
    plan,
    *,
    compile_forwards: bool = False,
    kernel_cache,
    progress,
    retain_graphs: bool = False,
    core_storage=None,
    ranks=None,
):
    from .bootstrap import PreparationConfig, prepare_single_gpu

    if plan.world_size != 1 or ranks is not None:
        raise ValueError("Inkling-2 SM103 Parallax requires single-GPU (world_size=1) preparation")
    plan_gpus = getattr(plan, "gpus", None)
    devices = (int(plan_gpus[0].index),) if plan_gpus else (0,)
    spec = getattr(plan, "speculation", None)
    drafting = spec is not None
    vision_enabled = not bool(getattr(plan, "language_model_only", False))
    parameters = getattr(plan, "parameters", None)
    draft_quant = getattr(parameters, "draft_quantization", None)
    draft_head_quant = getattr(
        plan,
        "draft_head_quantization",
        getattr(draft_quant, "draft_head_quantization", "mxfp8"),
    )
    markov_head_quant = getattr(
        plan,
        "markov_head_quantization",
        getattr(draft_quant, "markov_head_quantization", "nvfp4"),
    )
    config = PreparationConfig(
        **common_preparation_kwargs(
            plan,
            compile_forwards=False,
            kernel_cache=kernel_cache,
            retain_graphs=retain_graphs,
        ),
        devices=devices,
        drafting=drafting,
        vision_enabled=vision_enabled,
        hbm_active_slots=getattr(plan, "hbm_active_slots", 232),
        spare_slots=getattr(plan, "spare_slots", 2),
        pre_expanded_hbm_scales=getattr(plan, "pre_expanded_hbm_scales", True),
        max_enqueues=getattr(plan, "max_enqueues", 2),
        prefill_stage_mode=getattr(plan, "prefill_stage_mode", "selective"),
        selective_stage_min_tokens=getattr(plan, "selective_stage_min_tokens", 128),
        autotune_moe=getattr(plan, "autotune_moe", True),
        draft_head_quantization=(draft_head_quant if drafting else None),
        markov_head_quantization=(markov_head_quant if drafting else None),
        speculative_widths=((getattr(spec, "widths", None) or (1, 2, 4, 8)) if drafting else (1,)),
        speculative_token_capacity=(getattr(spec, "token_capacity", 256) if drafting else None),
        speculative_graph_budget=getattr(spec, "graph_budget", 32),
        decoder_layers=getattr(plan, "decoder_layers", None),
        benchmark_selection=getattr(plan, "benchmark_selection", None),
    )
    return prepare_single_gpu(
        snapshot,
        config,
        progress=progress,
        core_storage=core_storage,
    )


def usage(prepared):
    report = prepared.memory_report
    return tuple(RankUsage(rank["pages"], rank["free_device_bytes"]) for rank in report.get("ranks", (report,)))


_SHARED = dict(
    name="inkling2_parallax",
    served_model_name="Inkling-2-Small-NVFP4-CSF",
    prepare=prepare,
    usage=usage,
    sampling_defaults=SAMPLING_DEFAULTS,
    checkpoints=(
        Checkpoint(
            alias="inkling-2-small-parallax",
            repository="/data/checkpoints/Inkling-2-Small-NVFP4-CSF",
            revision="local",
            architecture="Inkling2ForConditionalGeneration",
            stored_bytes=525_000_000_000,
            device_bytes=229_200_000_000,
            expansion_bytes=0,
            draft_bytes=2_684_203_392,
        ),
    ),
    context=1048576,
    page_tokens=PAGE_TOKENS,
    max_images=4,
    image_bytes=32 << 20,
    verification_rows=0,
    ranks=MappingProxyType({1: RankCosts(_STATE_ROW_DRAFT, _PAGE_BYTES_DRAFT, _GRAPH_BYTES)}),
    plain_ranks=MappingProxyType({1: RankCosts(_STATE_ROW_PLAIN, _PAGE_BYTES_PLAIN, _GRAPH_BYTES)}),
)

if _HAS_RECIPE_PARAMETERS:
    RECIPE = Recipe(
        **_SHARED,
        parameters=Inkling2Parameters(
            max_concurrency=32,
            max_concurrency_limit=32,
            prefill_chunk=8192,
            kv_cache_dtype=None,
            autotune_effort="off",
            compiled_forwards=False,
            speculation=SpeculationParameters(
                draft_tokens=7,
                max_draft_tokens=7,
                token_capacity=256,
                packed_verification=True,
                graph_budget=32,
            ),
            vision=VisionParameters(separable_encoder=True),
            online_mxfp8=OnlineMXFP8Parameters(
                supported_scopes=("all", "with-vocabulary-head"),
                default_scope="all",
                inherit_draft_body_methods=("dflash2",),
                inherit_draft_body_scopes=("all", "with-vocabulary-head"),
            ),
            draft_quantization=DraftQuantizationParameters(
                draft_head_quantization="mxfp8",
                markov_head_quantization="nvfp4",
                draft_head_choices=("nvfp4", "mxfp8"),
                markov_head_choices=("nvfp4", "mxfp8"),
            ),
        ),
    )
else:
    RECIPE = Recipe(
        **_SHARED,
        language_model_only=True,
        concurrency=32,
        max_concurrency=32,
        max_draft_tokens=7,
        prefill_chunk=8192,
        speculation=Speculation(draft_tokens=7, token_capacity=256),
    )
