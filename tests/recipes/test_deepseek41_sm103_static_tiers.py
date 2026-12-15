# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Static MegaMoE tiers retain native MXFP4 scale planes on both sides of a copy."""

from math import prod

import pytest

from hyperflare_recipes.components.expert_placement import ExpertPlacement, PrefillExpertStaging
from hyperflare_recipes.components.megamoe_weights import mxfp4_weight_layouts
from hyperflare_recipes.recipes.deepseek41.config import ModelConfig, TEXT_GEOMETRY
from hyperflare_recipes.recipes.deepseek41.sm103 import SM103Config


@pytest.fixture
def static_tiers():
    model = ModelConfig(TEXT_GEOMETRY, {"quant_method": "mxfp4_csf"})
    placement = ExpertPlacement(384, tuple(range(160, 384)), tuple(range(256)))
    config = SM103Config(
        tuple((f"layers.{i}.ffn", placement) for i in range(model.layers)),
        inline_csf=True,
        prefill_staging=PrefillExpertStaging(),
    )
    return model, config


def _tier_bytes(rows):
    return sum(prod(shape) * dtype.itemsize for shape, dtype, _ in mxfp4_weight_layouts(rows, 5120, 2304))


def test_static_expert_copies_include_scales(static_tiers):
    model, config = static_tiers
    assert config.expert_bytes(model, dspark=False) == {
        "host": model.layers * _tier_bytes(224),
        "hbm": model.layers * _tier_bytes(256),
    }


def test_static_prefill_stages_all_four_planes(static_tiers):
    model, config = static_tiers
    assert config.staging_bytes(model) == 3 * _tier_bytes(224)
