# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Qwen plans must reserve target and draft embeddings before sizing KV pages."""

from dataclasses import replace
from math import prod

import pytest

from ignition import planning
from ignition.parameters import ParameterContext
from hyperflare_recipes.recipes.qwen38.checkpoint_schema import TEXT_PREFIX, expected_tensors
from hyperflare_recipes.recipes.qwen38.geometry import QWEN38_GEOMETRY, QWEN4_35B_GEOMETRY
from hyperflare_recipes.recipes.qwen38.recipe import QWEN4_35B_RECIPE, RECIPE


@pytest.mark.parametrize("recipe,geometry", [(RECIPE, QWEN38_GEOMETRY), (QWEN4_35B_RECIPE, QWEN4_35B_GEOMETRY)])
@pytest.mark.parametrize("world_size", [1, 2, 4])
@pytest.mark.parametrize("dflash_tokens", [None, 0, 5], ids=["mtp", "dflash2-zero", "dflash2"])
def test_minimum_kv_budget_preserves_replicated_embedding(recipe, geometry, world_size, dflash_tokens):
    checkpoint = recipe.checkpoints[0]
    dtype, shape = next(
        (dtype, shape) for name, dtype, shape in expected_tensors(geometry=geometry)
        if name == f"{TEXT_PREFIX}.embed_tokens.weight"
    )
    assert dtype == "BF16"
    embedding = prod(shape) * 2
    sharded = checkpoint.device_bytes + checkpoint.expansion_bytes - embedding
    params = recipe.parameters
    draft_embedding = 0
    if dflash_tokens is not None:
        spec = replace(recipe.speculation, method="dflash2", draft_tokens=dflash_tokens,
                       mtp_only=dflash_tokens > 0, packed_verification=dflash_tokens > 0, graph_budget=None)
        params = replace(params, speculation=spec)
        sharded += recipe.speculative_methods["dflash2"].draft_bytes - checkpoint.draft_bytes
        if world_size > 1:
            draft_embedding = embedding // world_size
    router_padding = geometry.num_hidden_layers * 15 * geometry.hidden_size * 2
    rank_weights = embedding + draft_embedding + router_padding + -(-sharded // world_size)

    def fit(free):
        gpus = tuple(planning.Gpu(i, "SM120", f"GPU-{i}", 96 << 30, free, (12, 0)) for i in range(world_size))
        return planning.fit(recipe, checkpoint, gpus, parameters=params, reserve_bytes=0)

    plan = fit(96 << 30)
    minimum = (rank_weights + plan.graph_bytes + plan.live_bytes + plan.headroom_bytes
               + plan.minimum_pages * plan.costs.page_bytes)
    assert not fit(minimum - 1).fits
    exact = fit(minimum)
    assert exact.fits and exact.pages == plan.minimum_pages
    assert exact.weights_bytes == rank_weights


def test_tether_embedding_budget_matches_parallel_draft_copy():
    checkpoint = QWEN4_35B_RECIPE.checkpoints[0]
    embedding = QWEN4_35B_GEOMETRY.vocab_size * QWEN4_35B_GEOMETRY.hidden_size * 2
    spec = replace(QWEN4_35B_RECIPE.speculation, method="tether", draft_tokens=0,
                   mtp_only=False, packed_verification=False, graph_budget=None)
    tether_params = replace(QWEN4_35B_RECIPE.parameters, speculation=spec)
    base_params = QWEN4_35B_RECIPE.parameters
    base_tp1 = base_params.adjust_weights_bytes(10 << 30, ParameterContext(recipe=QWEN4_35B_RECIPE, checkpoint=checkpoint, world_size=1))
    tether_tp1 = tether_params.adjust_weights_bytes(10 << 30, ParameterContext(recipe=QWEN4_35B_RECIPE, checkpoint=checkpoint, world_size=1))
    base_tp2 = base_params.adjust_weights_bytes(10 << 30, ParameterContext(recipe=QWEN4_35B_RECIPE, checkpoint=checkpoint, world_size=2))
    tether_tp2 = tether_params.adjust_weights_bytes(10 << 30, ParameterContext(recipe=QWEN4_35B_RECIPE, checkpoint=checkpoint, world_size=2))
    assert tether_tp1 == base_tp1
    assert tether_tp2 - base_tp2 == embedding // 2
