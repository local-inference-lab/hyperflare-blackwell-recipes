# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0
"""Scheduling options for single-GPU expert offload."""

import argparse
from dataclasses import replace

import pytest

from hyperflare_recipes.recipes.deepseek41.recipe import RECIPE
from ignition.errors import UsageError
from ignition.parameters import ParameterContext, ParameterScope


@pytest.mark.parametrize("option", ["request_before_shared", "defer_predict_join"])
def test_offload_schedule(tmp_path, option):
    defaults = RECIPE.parameters
    field = "offload_" + option
    flag = "--" + field.replace("_", "-")
    context = ParameterContext(
        recipe=RECIPE, command="export", checkpoint=RECIPE.checkpoints[0],
        world_size=1, root=defaults, defaults=defaults,
    )
    assert flag not in defaults.reproduction_args(context)
    with pytest.raises(TypeError):
        replace(defaults.tiered_moe_offload, **{option: 1})
    group = replace(defaults.tiered_moe_offload, **{option: True})
    with pytest.raises(UsageError, match=flag):
        group.validate(context)
    parser = argparse.ArgumentParser()
    base = defaults.tiered_moe_offload
    base.add_arguments(parser, context)
    flags = ["--enable-offload", flag]
    if option == "defer_shared_launch":
        from hyperflare_recipes.components.tiered_moe import TieredMoeAttachment

        identity = TieredMoeAttachment.identity_fields_for
        early = replace(base, enabled=True, request_before_shared=True)
        assert identity(early) != identity(replace(early, defer_shared_launch=True))
        with pytest.raises(UsageError, match="requires --offload-request-before-shared"):
            replace(group, enabled=True).validate(context)
        flags.append("--offload-request-before-shared")
    group = base.resolve(parser.parse_args(flags), None, "", context)
    params = replace(defaults, tiered_moe_offload=group)
    context = replace(context, root=params)
    with pytest.raises(UsageError, match="--offload-request-before-shared" if option == "defer_shared_launch" else flag):
        group.validate(replace(context, world_size=2))
    if option == "defer_predict_join":
        for mode in ("none", "direct"):
            with pytest.raises(UsageError, match=flag):
                replace(group, predictor_mode=mode).validate(context)
    params.validate(context)
    assert params.reproduction_args(context).count(flag) == 1
    assert (field, ParameterScope.DEPLOYMENT, True) in params.manifest_parameters(context)
    assert getattr(defaults.from_manifest({field: True}).tiered_moe_offload, option)
    assert not getattr(defaults.from_manifest({}).tiered_moe_offload, option)
    resident, offload = params.unified_export_entries(context, kernel_cache=tmp_path)
    assert not getattr(resident.parameters.tiered_moe_offload, option)
    assert flag in resident.strip_flags
    assert getattr(offload.parameters.tiered_moe_offload, option)
    assert flag not in offload.strip_flags
