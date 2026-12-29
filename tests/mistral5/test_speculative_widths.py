# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU contract tests for Mistral 5 adaptive speculative widths (W=3, W=5) aligned across plan and preparation."""

from __future__ import annotations

from dataclasses import replace
import pickle

import pytest

from hyperflare_recipes.parameters import TieredMoeOffloadParameters
from hyperflare_recipes.recipes import recipes, resolve
from hyperflare_recipes.recipes.mistral5.bootstrap import PreparationConfig, _absorb_capacities
from hyperflare_recipes.recipes.mistral5.recipe import (
    RECIPE,
    Mistral5Parameters,
    _Mistral5SpeculationParameters,
)
from ignition import planning
from ignition.cli import parse_args, preparation
from ignition.parameters import MixedPrefillParameters, SpeculationParameters, VisionParameters
from ignition.planning import Gpu


def _gpu(index: int = 0, gib: int = 256) -> Gpu:
    total = gib << 30
    return Gpu(
        index=index,
        name="NVIDIA GB10",
        uuid=f"GPU-00000000-0000-0000-0000-00000000000{index}",
        capability=(12, 1),
        total_bytes=total,
        free_bytes=total - (1 << 30),
        integrated=True,
    )


@pytest.mark.parametrize("offload", [False, True], ids=["resident", "tiered_offload"])
@pytest.mark.parametrize(
    "draft_tokens,expected_widths",
    [
        (0, (1,)),
        (1, (1, 2)),
        (2, (1, 2, 3)),
        (3, (1, 2, 3, 4)),
        (4, (1, 2, 3, 4, 5)),
        (5, (1, 2, 3, 4, 5, 6)),
        (7, (1, 2, 3, 4, 5, 8)),
    ],
)
def test_mistral5_speculation_parameters_widths_across_draft_depths_cpu(
    offload: bool,
    draft_tokens: int,
    expected_widths: tuple[int, ...],
) -> None:
    """Adaptive Mistral 5 speculation includes W=3 and W=5 consistently in parameters and PreparationConfig."""
    params = replace(
        RECIPE.parameters,
        speculation=replace(
            RECIPE.parameters.speculation,
            draft_tokens=draft_tokens,
            adaptive=True,
            mtp_only=draft_tokens > 0,
        ),
        tiered_moe_offload=replace(
            RECIPE.parameters.tiered_moe_offload,
            enabled=offload,
            offload_only=offload,
        ),
    )
    assert isinstance(params.speculation, _Mistral5SpeculationParameters)
    assert params.speculation.widths == expected_widths
    cfg = PreparationConfig(parameters=params, devices=(0,))
    assert cfg.speculative_widths == expected_widths
    assert cfg.speculative_widths == params.speculation.widths


def test_mistral5_parameters_coerces_plain_speculation_and_preserves_fixed_and_none_cpu() -> None:
    """Plain SpeculationParameters passed to Mistral5Parameters coerce cleanly; fixed/None stay untouched."""
    coerced = Mistral5Parameters(
        speculation=SpeculationParameters(draft_tokens=5, max_draft_tokens=7),
        vision=VisionParameters(),
    )
    assert isinstance(coerced.speculation, _Mistral5SpeculationParameters)
    assert coerced.speculation.widths == (1, 2, 3, 4, 5, 6)
    assert PreparationConfig(parameters=coerced, devices=(0,)).speculative_widths == (1, 2, 3, 4, 5, 6)

    # Pickle round-trip preserves the subclass for multi-rank worker handoff.
    roundtripped = pickle.loads(pickle.dumps(coerced))
    assert type(roundtripped.speculation) is _Mistral5SpeculationParameters
    assert roundtripped.speculation.widths == (1, 2, 3, 4, 5, 6)

    # Fixed-width (--no-mtp-adaptive-verification) keeps sparse geometric widths without adding 3 or 5.
    for draft_tokens, expected in ((3, (1, 2, 4)), (5, (1, 2, 4, 6)), (7, (1, 2, 4, 8))):
        fixed = replace(
            RECIPE.parameters,
            speculation=replace(RECIPE.parameters.speculation, draft_tokens=draft_tokens, adaptive=False),
        )
        assert fixed.speculation.widths == expected
        assert PreparationConfig(parameters=fixed, devices=(0,)).speculative_widths == expected

    # --no-mtp (speculation=None) keeps width (1,).
    no_mtp = replace(RECIPE.parameters, speculation=None)
    assert PreparationConfig(parameters=no_mtp, devices=(0,)).speculative_widths == (1,)


@pytest.mark.parametrize("alias", ["nemochonk-nano", "nemochonk-flash"])
@pytest.mark.parametrize("draft_tokens,expected_widths", [(3, (1, 2, 3, 4)), (5, (1, 2, 3, 4, 5, 6))])
def test_plan_memory_mixed_prefill_and_config_agree_on_widths_cpu(
    alias: str,
    draft_tokens: int,
    expected_widths: tuple[int, ...],
) -> None:
    """Plan, mixed_prefill shapes, and PreparationConfig all derive widths from plan.speculation.widths."""
    model = resolve(alias)
    args = parse_args(
        ["export", alias, "--mtp-draft-tokens", str(draft_tokens), "--mixed-prefill"],
        recipes=recipes(),
    )
    params = preparation.resolve_parameters(model, args)
    world = 4 if alias == "nemochonk-flash" else 1
    gpus = tuple(_gpu(i, gib=256) for i in range(world))
    plan = planning.plan(
        model.recipe,
        model.checkpoint,
        gpus,
        parameters=params,
    )
    assert plan.speculation is not None
    assert plan.speculation.widths == expected_widths
    assert plan.to_dict()["speculation"]["draft_tokens"] == draft_tokens

    cfg = PreparationConfig(parameters=plan.parameters, devices=tuple(range(world)))
    assert cfg.speculative_widths == plan.speculation.widths == expected_widths

    # Mixed-prefill catalog uses the exact same width set as plan.speculation.widths and PreparationConfig.
    assert plan.mixed_shapes == cfg.mixed_shapes
    mixed_mtp_widths = tuple(sorted({w for enabled, _, w, _ in plan.mixed_shapes if enabled}))
    assert mixed_mtp_widths == expected_widths
    assert 3 in mixed_mtp_widths
    if draft_tokens >= 5:
        assert 5 in mixed_mtp_widths


def test_speculative_shape_and_absorb_capacity_growth_is_bounded_cpu() -> None:
    """Quantify exact verify-shape and MTP absorb-capacity additions for W=3 and W=5."""
    params_d3 = replace(
        RECIPE.parameters,
        max_concurrency=32,
        speculation=replace(RECIPE.parameters.speculation, draft_tokens=3, token_capacity=64),
        tiered_moe_offload=TieredMoeOffloadParameters(enabled=False),
    )
    cfg_d3 = PreparationConfig(parameters=params_d3, devices=(0,))
    assert cfg_d3.speculative_widths == (1, 2, 3, 4)
    assert len(cfg_d3.speculative_shapes) == 26
    assert (1, 3) in cfg_d3.speculative_shapes
    assert (16, 3) in cfg_d3.speculative_shapes
    assert all(b * w <= 64 for b, w in cfg_d3.speculative_shapes if w > 1)
    assert {3, 18, 48}.issubset(set(_absorb_capacities(cfg_d3, cfg_d3.request_capacity)))

    params_d5 = replace(
        params_d3,
        speculation=replace(params_d3.speculation, draft_tokens=5, token_capacity=64),
    )
    cfg_d5 = PreparationConfig(parameters=params_d5, devices=(0,))
    assert cfg_d5.speculative_widths == (1, 2, 3, 4, 5, 6)
    assert len(cfg_d5.speculative_shapes) == 36
    assert (1, 5) in cfg_d5.speculative_shapes
    assert (12, 5) not in cfg_d5.speculative_shapes  # 12 not in BATCH_CAPACITIES
    assert (8, 5) in cfg_d5.speculative_shapes
    assert all(b * w <= 64 for b, w in cfg_d5.speculative_shapes if w > 1)
    assert {3, 5, 10, 18, 20, 30, 40}.issubset(set(_absorb_capacities(cfg_d5, cfg_d5.request_capacity)))

    # Mixed-prefill stays aligned with direct MixedPrefillParameters coercion too.
    params_mixed = replace(params_d3, mixed_prefill=MixedPrefillParameters(enabled=True))
    cfg_mixed = PreparationConfig(parameters=params_mixed, devices=(0,))
    assert {w for enabled, _, w, _ in cfg_mixed.mixed_shapes if enabled} == {1, 2, 3, 4}
