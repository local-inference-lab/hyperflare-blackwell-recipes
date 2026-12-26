# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace

import pytest

from hyperflare_recipes.components.tiered_moe import TieredMoeAttachment
from hyperflare_recipes.recipes.deepseek41.recipe import RECIPE
from ignition.errors import UsageError
from ignition.parameters import ParameterContext, ParameterScope


def test_trellis_projection_export(tmp_path):
    defaults = RECIPE.parameters
    flag = "--fuse-trellis-experts"
    context = ParameterContext(
        recipe=RECIPE, command="export", checkpoint=RECIPE.checkpoints[0],
        world_size=1, root=defaults, defaults=defaults,
    )
    group = defaults.tiered_moe_offload
    assert not group.fuse_trellis_experts
    assert flag not in defaults.reproduction_args(context)
    with pytest.raises(TypeError):
        replace(group, fuse_trellis_experts=1)
    with pytest.raises(UsageError, match=flag):
        replace(group, fuse_trellis_experts=True).validate(context)
    offload = replace(group, enabled=True)
    fused = replace(offload, fuse_trellis_experts=True)
    fields = TieredMoeAttachment.identity_fields_for
    assert fields(fused) == {**fields(offload), "tiered_moe_fuse_trellis_experts": "1"}
    with pytest.raises(UsageError, match=flag):
        fused.validate(replace(context, world_size=2))
    params = replace(defaults, tiered_moe_offload=fused)
    context = replace(context, root=params)
    params.validate(context)
    assert params.reproduction_args(context).count(flag) == 1
    field = "offload_fuse_trellis_experts"
    assert (field, ParameterScope.DEPLOYMENT, True) in params.manifest_parameters(context)
    assert defaults.from_manifest({field: True}).tiered_moe_offload.fuse_trellis_experts
    resident, active = params.unified_export_entries(context, kernel_cache=tmp_path)
    assert not resident.parameters.tiered_moe_offload.fuse_trellis_experts
    assert flag in resident.strip_flags
    assert active.parameters.tiered_moe_offload.fuse_trellis_experts
    assert flag not in active.strip_flags

    single_flag = "--single-pass-trellis-experts"
    assert not group.single_pass_trellis_experts and single_flag not in params.reproduction_args(context)
    with pytest.raises(TypeError):
        replace(fused, single_pass_trellis_experts=1)
    split = replace(offload, resident_first=True, concurrent_wait=True)
    for incompatible in (fused, split, replace(fused, resident_first=True)):
        with pytest.raises(UsageError, match=single_flag):
            replace(incompatible, single_pass_trellis_experts=True).validate(context)
    split = replace(split, fuse_trellis_experts=True)
    single = replace(split, single_pass_trellis_experts=True)
    assert fields(single) == {**fields(split), "tiered_moe_single_pass_trellis_experts": "1"}
    params = replace(defaults, tiered_moe_offload=single)
    context = replace(context, root=params)
    params.validate(context)
    assert params.reproduction_args(context).count(single_flag) == 1
    field = "offload_single_pass_trellis_experts"
    assert (field, ParameterScope.DEPLOYMENT, True) in params.manifest_parameters(context)
    assert defaults.from_manifest({field: True}).tiered_moe_offload.single_pass_trellis_experts
    resident, active = params.unified_export_entries(context, kernel_cache=tmp_path)
    assert not resident.parameters.tiered_moe_offload.single_pass_trellis_experts
    assert single_flag in resident.strip_flags
    assert active.parameters.tiered_moe_offload.single_pass_trellis_experts
    assert single_flag not in active.strip_flags
