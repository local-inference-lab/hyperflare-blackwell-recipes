# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0
"""TrellisMX direct decode and predictor capacities."""

from dataclasses import replace

import pytest

from hyperflare_recipes.recipes.deepseek41.recipe import RECIPE
from ignition.parameters import ParameterContext, ParameterScope
from ignition.planning import UsageError


def _context(params):
    return ParameterContext(
        recipe=RECIPE, command="export", checkpoint=RECIPE.checkpoints[0],
        world_size=1, root=params, defaults=RECIPE.parameters,
    )


@pytest.mark.parametrize("mode", ["learned", "auto"])
def test_wide_decode_export(mode, tmp_path):
    defaults = RECIPE.parameters
    offload = replace(defaults.tiered_moe_offload, enabled=True, predictor_mode=mode)
    base = replace(defaults, tiered_moe_offload=offload)
    assert base.offload_decode_tokens(world_size=1, trellismx=True) == 8
    assert "--offload-wide-decode" not in base.reproduction_args(_context(base))
    params = replace(base, offload_wide_decode=True)
    context = _context(params)
    params.validate(context)
    assert params.offload_decode_tokens(world_size=1, trellismx=True) == 16
    assert params.reproduction_args(context).count("--offload-wide-decode") == 1
    assert ("offload_wide_decode", ParameterScope.DEPLOYMENT, True) in params.manifest_parameters(context)
    assert base.from_manifest({"offload_wide_decode": True}).offload_wide_decode

    entries = params.unified_export_entries(context, kernel_cache=tmp_path)
    resident, tiered = entries
    assert not resident.parameters.offload_wide_decode
    assert "--offload-wide-decode" in resident.strip_flags
    assert tiered.parameters.offload_wide_decode
    assert "--offload-wide-decode" not in tiered.strip_flags

    only = replace(params, tiered_moe_offload=replace(offload, offload_only=True))
    only.validate(_context(only))
    assert only.unified_export_entries(_context(only), kernel_cache=tmp_path) is None


def test_wide_decode_rejects_incompatible_deployments():
    defaults = RECIPE.parameters
    with pytest.raises(TypeError, match="offload_wide_decode"):
        replace(defaults, offload_wide_decode=1)
    params = replace(defaults, offload_wide_decode=True)
    with pytest.raises(UsageError, match="--offload-wide-decode"):
        params.validate(_context(params))
    for mode in ("none", "direct"):
        offload = replace(defaults.tiered_moe_offload, enabled=True, predictor_mode=mode)
        bad = replace(params, tiered_moe_offload=offload)
        with pytest.raises(UsageError, match="--offload-wide-decode"):
            bad.validate(_context(bad))
    learned = replace(params, tiered_moe_offload=replace(defaults.tiered_moe_offload, enabled=True))
    with pytest.raises(UsageError, match="--offload-wide-decode"):
        learned.validate(replace(_context(learned), world_size=2))
    with pytest.raises(UsageError, match="--offload-wide-decode"):
        learned.offload_decode_tokens(world_size=1, trellismx=False)


@pytest.mark.parametrize("mode,wide", [("none", False), ("learned", False), ("learned", True)])
def test_grouped_requests_are_independent_of_prediction(mode, wide, tmp_path):
    defaults = RECIPE.parameters
    flag = "--offload-grouped-demand"
    offload = replace(defaults.tiered_moe_offload, enabled=True, predictor_mode=mode)
    base = replace(defaults, tiered_moe_offload=offload, offload_wide_decode=wide)
    assert flag not in base.reproduction_args(_context(base))
    params = replace(base, offload_grouped_demand=True)
    context = _context(params)
    params.validate(context)
    assert params.offload_decode_tokens(world_size=1, trellismx=True) == (16 if wide else 8)
    assert params.reproduction_args(context).count(flag) == 1
    assert ("offload_grouped_demand", ParameterScope.DEPLOYMENT, True) in params.manifest_parameters(context)
    assert base.from_manifest({"offload_grouped_demand": True}).offload_grouped_demand
    resident, tiered = params.unified_export_entries(context, kernel_cache=tmp_path)
    assert not resident.parameters.offload_grouped_demand and flag in resident.strip_flags
    assert tiered.parameters.offload_grouped_demand and flag not in tiered.strip_flags
    with pytest.raises(UsageError, match=flag):
        params.offload_decode_tokens(world_size=1, trellismx=False)
    with pytest.raises(UsageError, match=flag):
        params.validate(replace(context, world_size=2))
    with pytest.raises(UsageError, match=flag):
        replace(defaults, offload_grouped_demand=True).validate(_context(defaults))
    with pytest.raises(TypeError, match="offload_grouped_demand"):
        replace(defaults, offload_grouped_demand=1)


def test_wide_prediction_requires_single_strict_wide_decode(tmp_path):
    defaults = RECIPE.parameters
    flag = "--offload-wide-prediction"
    offload = replace(defaults.tiered_moe_offload, enabled=True, predictor_mode="learned", prefetch_policy="single-strict")
    base = replace(defaults, tiered_moe_offload=offload, offload_wide_decode=True)
    assert flag not in base.reproduction_args(_context(base))
    params = replace(base, offload_wide_prediction=True)
    context = _context(params)
    params.validate(context)
    assert params.reproduction_args(context).count(flag) == 1
    assert ("offload_wide_prediction", ParameterScope.DEPLOYMENT, True) in params.manifest_parameters(context)
    assert base.from_manifest({"offload_wide_prediction": True}).offload_wide_prediction
    resident, tiered = params.unified_export_entries(context, kernel_cache=tmp_path)
    assert not resident.parameters.offload_wide_prediction and flag in resident.strip_flags
    assert tiered.parameters.offload_wide_prediction and flag not in tiered.strip_flags
    for bad in (
        replace(params, offload_wide_decode=False),
        replace(params, tiered_moe_offload=replace(offload, prefetch_policy="adaptive")),
    ):
        with pytest.raises(UsageError, match=flag):
            bad.validate(_context(bad))
    with pytest.raises(UsageError, match="single-GPU"):
        params.offload_decode_tokens(world_size=1, trellismx=False)
    with pytest.raises(TypeError, match="offload_wide_prediction"):
        replace(params, offload_wide_prediction=1)
