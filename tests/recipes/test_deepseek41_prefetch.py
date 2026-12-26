# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0
"""Calibration policy in unified exports."""

import argparse
from dataclasses import replace

import pytest

from hyperflare_recipes.recipes.deepseek41.recipe import RECIPE
from ignition.errors import UsageError
from ignition.parameters import ParameterContext, ParameterScope


def test_prefetch_policy(tmp_path):
    flag = "--offload-prefetch-policy"
    defaults = RECIPE.parameters
    context = ParameterContext(
        recipe=RECIPE, command="export", checkpoint=RECIPE.checkpoints[0],
        world_size=1, root=defaults, defaults=defaults,
    )
    group = defaults.tiered_moe_offload
    parser = argparse.ArgumentParser()
    group.add_arguments(parser, context)
    args = ["--enable-offload", flag, "single-strict"]
    policy = group.resolve(parser.parse_args(args), None, "", context)
    assert flag not in replace(group, enabled=True).reproduction_args(context)
    assert policy.reproduction_args(context) == args
    params = replace(defaults, tiered_moe_offload=policy)
    context = replace(context, root=params)
    params.validate(context)
    field = "offload_prefetch_policy"
    assert (field, ParameterScope.DEPLOYMENT, "single-strict") in params.manifest_parameters(context)
    assert group.from_manifest({field: "single-strict"}).prefetch_policy == "single-strict"
    assert group.from_manifest({}).prefetch_policy == "adaptive"
    resident, offload = params.unified_export_entries(context, kernel_cache=tmp_path)
    assert resident.parameters.tiered_moe_offload.prefetch_policy == "adaptive"
    assert flag in resident.strip_flags
    assert offload.parameters.tiered_moe_offload.prefetch_policy == "single-strict"
    assert flag not in offload.strip_flags
    with pytest.raises(ValueError):
        replace(group, prefetch_policy="all")
    with pytest.raises(UsageError, match=flag):
        replace(policy, enabled=False).validate(context)
    with pytest.raises(UsageError, match=flag):
        replace(policy, predictor_mode="direct").validate(context)
    with pytest.raises(UsageError, match=flag):
        policy.validate(replace(context, world_size=2))
