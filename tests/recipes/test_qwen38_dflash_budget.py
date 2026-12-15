# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Single-rank Qwen DFlash2 plans must reserve the BF16 draft before sizing KV pages."""

from dataclasses import replace

import pytest

from ignition import planning
from hyperflare_recipes.components.dflash2_geometry import DFlash2Config
from hyperflare_recipes.recipes.qwen38.draft_config import draft_spec
from hyperflare_recipes.recipes.qwen38.geometry import QWEN38_GEOMETRY, QWEN4_35B_GEOMETRY
from hyperflare_recipes.recipes.qwen38.recipe import QWEN4_35B_RECIPE, RECIPE


def _draft_bytes(config):
    h = config.text["hidden_size"]
    a = config.attention
    q = a.heads * a.key_dim
    kv = a.kv_heads * (a.key_dim + a.value_dim)
    # DraftWeights retains both the per-layer QKV and a stacked context KV projection.
    attention = h * (q + kv + q) + h * kv
    mlp = 3 * h * config.text["intermediate_size"]
    norms = 2 * h + 2 * a.key_dim
    convolutions = 2 * h * (2 * config.conv_kernel_size + config.conv_channels)
    selector = config.text["dflash_config"]["selector_rank"] * (h + 2 * config.text["vocab_size"])
    projection = h * h * len(config.target_layers)
    return 2 * (projection + 2 * h + selector + config.layers * (attention + mlp + norms + convolutions))


@pytest.mark.parametrize("recipe,geometry", [(RECIPE, QWEN38_GEOMETRY), (QWEN4_35B_RECIPE, QWEN4_35B_GEOMETRY)])
def test_dflash_context_projection_precedes_minimum_kv_pages(recipe, geometry):
    checkpoint = recipe.checkpoints[0]
    params = replace(recipe.parameters, speculation=replace(recipe.speculation, method="dflash2"))
    target = recipe.weights_bytes(checkpoint, 1, params.without_speculation())
    draft = _draft_bytes(DFlash2Config(draft_spec(geometry).expected))

    def fit(free):
        gpu = planning.Gpu(0, "SM120", "GPU-0", 96 << 30, free, (12, 0))
        return planning.fit(recipe, checkpoint, (gpu,), parameters=params, reserve_bytes=0)

    plan = fit(96 << 30)
    minimum = (target + draft + plan.graph_bytes + plan.live_bytes + plan.headroom_bytes
               + plan.minimum_pages * plan.costs.page_bytes)
    assert not fit(minimum - 1).fits
    exact = fit(minimum)
    assert exact.fits and exact.pages == plan.minimum_pages
    assert exact.weights_bytes == target + draft
