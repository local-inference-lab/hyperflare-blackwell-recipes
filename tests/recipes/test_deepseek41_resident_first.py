# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0
"""Resident projection and transfer wait options."""

from dataclasses import replace

import pytest

from hyperflare_recipes.recipes.deepseek41.recipe import RECIPE
from ignition.errors import UsageError
from ignition.parameters import ParameterContext, ParameterScope


def test_resident_first(tmp_path):
    defaults = RECIPE.parameters
    flag = "--offload-resident-first"
    context = ParameterContext(
        recipe=RECIPE, command="export", checkpoint=RECIPE.checkpoints[0],
        world_size=1, root=defaults, defaults=defaults,
    )
    assert flag not in defaults.reproduction_args(context)
    with pytest.raises(TypeError):
        replace(defaults.tiered_moe_offload, resident_first=1)
    group = replace(defaults.tiered_moe_offload, resident_first=True)
    with pytest.raises(UsageError, match=flag):
        group.validate(context)
    group = replace(group, enabled=True)
    params = replace(defaults, tiered_moe_offload=group)
    context = replace(context, root=params)
    with pytest.raises(UsageError, match=flag):
        group.validate(replace(context, world_size=2))
    params.validate(context)
    assert params.reproduction_args(context).count(flag) == 1
    field = "offload_resident_first"
    assert (field, ParameterScope.DEPLOYMENT, True) in params.manifest_parameters(context)
    assert defaults.from_manifest({field: True}).tiered_moe_offload.resident_first
    resident, offload = params.unified_export_entries(context, kernel_cache=tmp_path)
    assert not resident.parameters.tiered_moe_offload.resident_first
    assert flag in resident.strip_flags
    assert offload.parameters.tiered_moe_offload.resident_first
    assert flag not in offload.strip_flags


def test_concurrent_wait_requires_a_resident_pass(tmp_path):
    defaults = RECIPE.parameters
    flag = "--offload-concurrent-wait"
    context = ParameterContext(
        recipe=RECIPE, command="export", checkpoint=RECIPE.checkpoints[0],
        world_size=1, root=defaults, defaults=defaults,
    )
    assert flag not in defaults.reproduction_args(context)
    group = replace(defaults.tiered_moe_offload, enabled=True, concurrent_wait=True)
    with pytest.raises(UsageError, match=flag):
        group.validate(context)
    with pytest.raises(TypeError):
        replace(group, concurrent_wait=1)
    params = replace(defaults, tiered_moe_offload=replace(group, resident_first=True))
    context = replace(context, root=params)
    params.validate(context)
    assert params.reproduction_args(context).count(flag) == 1
    field = "offload_concurrent_wait"
    assert (field, ParameterScope.DEPLOYMENT, True) in params.manifest_parameters(context)
    assert defaults.from_manifest({field: True}).tiered_moe_offload.concurrent_wait
    resident, offload = params.unified_export_entries(context, kernel_cache=tmp_path)
    assert not resident.parameters.tiered_moe_offload.concurrent_wait and flag in resident.strip_flags
    assert offload.parameters.tiered_moe_offload.concurrent_wait and flag not in offload.strip_flags
