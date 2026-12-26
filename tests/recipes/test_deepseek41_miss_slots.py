# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""DeepSeek V4.1 TrellisMX bypass capacity and direct decode bounds."""

from dataclasses import replace

import pytest
from ignition.cli import parse_args, preparation
from ignition.parameters import ParameterContext, ParameterScope
from ignition.planning import UsageError

from hyperflare_recipes.components.tiered_moe.experts import _requires_tiling
from hyperflare_recipes.components.tiered_moe.runtime import TieredMoeAttachment
from hyperflare_recipes.recipes import recipes, resolve


def _export(*flags):
    alias = "deepseek-v4.1-flash-1214"
    model = resolve(alias)
    args = parse_args(["export", alias, "--enable-offload", "--offload-only", *flags], recipes=recipes())
    params = preparation.resolve_parameters(model, args)
    context = ParameterContext(
        recipe=model.recipe, checkpoint=model.checkpoint, command="export",
        world_size=1, root=params, defaults=model.recipe.parameters,
    )
    params.validate(context)
    return params, context


@pytest.mark.parametrize("slots,wave,last_direct", [
    (64, 32, 10), (72, 36, 12), (96, 48, 16), (128, 64, 21), (192, 96, 32),
])
def test_miss_slots(tmp_path, slots, wave, last_direct):
    params, ctx = _export("--offload-predictor", "none", "--offload-miss-slots", str(slots))
    assert ("offload_miss_slots", ParameterScope.DEPLOYMENT, slots) in params.manifest_parameters(ctx)
    assert ctx.defaults.from_manifest({"offload_miss_slots": slots}).offload_miss_slots == slots
    args = params.reproduction_args(ctx)
    assert args[args.index("--offload-miss-slots") + 1] == str(slots)
    config = TieredMoeAttachment.configure(
        params.tiered_moe_offload, model_tag="deepseek41", num_layers=40, num_experts=384,
        hidden_size=5120, intermediate_size=2304, top_k=6, kernel_cache=tmp_path,
        external_experts=True, **params.offload_staging(trellismx=True),
    ).config
    assert config.s_active_max == config.s_active_decode == config.s_active_prefill == slots
    assert config.prefill_wave_cap == wave
    predicted = replace(config, predictor_mode="direct")
    for rows in range(1, 65):
        assert _requires_tiling(config, rows, 6, variable_rate=True) == (rows > last_direct)
        assert _requires_tiling(predicted, rows, 6, variable_rate=True) == (rows > 8)
    assert _requires_tiling(config, 8192, 6, variable_rate=True)
    with pytest.raises(UsageError, match="TrellisMX"):
        params.offload_staging(trellismx=False)


def test_miss_slots_defaults_and_restrictions():
    base, ctx = _export()
    assert base.offload_staging(trellismx=False) == {"s_active_decode": 128, "s_active_prefill": 128}
    assert "--offload-miss-slots" not in base.reproduction_args(ctx)
    assert "offload_miss_slots" not in {k for k, _, _ in base.manifest_parameters(ctx)}
    for slots in (0, 63, 65, 129):
        with pytest.raises(UsageError, match="--offload-miss-slots"):
            replace(base, offload_miss_slots=slots).validate(ctx)
    params = replace(base, offload_miss_slots=64)
    assert params.filter_world_sizes((1, 2, 3), ctx) == (1,)
    with pytest.raises(UsageError, match="--offload-miss-slots"):
        params.validate(replace(ctx, world_size=2))
    with pytest.raises(UsageError, match="--offload-miss-slots"):
        params.validate(replace(ctx, lcm_shards=2))
    with pytest.raises(UsageError, match="--offload-miss-slots"):
        replace(params, tensor_parallel=2).validate(replace(ctx, world_size=None))
    with pytest.raises(UsageError, match="--offload-miss-slots"):
        replace(ctx.defaults, offload_miss_slots=64).validate(ctx)
    with pytest.raises(UsageError, match="--offload-only"):
        replace(params, tiered_moe_offload=replace(params.tiered_moe_offload, offload_only=False)).validate(ctx)
    with pytest.raises(TypeError, match="offload_miss_slots"):
        replace(params, offload_miss_slots=64.0)
