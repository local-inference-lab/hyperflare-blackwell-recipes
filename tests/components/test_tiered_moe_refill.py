# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0
"""Refill state transitions and export configuration."""

import argparse
from dataclasses import replace
from pathlib import Path
import subprocess

import numpy as np
import pytest

from hyperflare_recipes.components.tiered_moe.runtime import TieredMoeAttachment
from hyperflare_recipes.recipes.deepseek41.recipe import RECIPE
from ignition.errors import UsageError
from ignition.parameters import ParameterContext, ParameterScope


def test_refill_contract(tmp_path):
    defaults = RECIPE.parameters
    group = defaults.tiered_moe_offload
    ctx = ParameterContext(
        recipe=RECIPE, checkpoint=RECIPE.checkpoints[0], root=defaults,
        defaults=defaults, command="export", world_size=1,
    )
    parser = argparse.ArgumentParser()
    group.add_arguments(parser, ctx)
    flags = ["--enable-offload", "--offload-idle-refill", "--offload-refill-window-us", "800"]
    config = group.resolve(parser.parse_args(flags), None, "", ctx)
    params = replace(defaults, tiered_moe_offload=config)
    ctx = replace(ctx, root=params)
    params.validate(ctx)
    assert not group.idle_refill and config.reproduction_args(ctx) == flags
    assert ("offload_idle_refill", ParameterScope.DEPLOYMENT, True) in params.manifest_parameters(ctx)
    assert TieredMoeAttachment.identity_fields_for(config)["tiered_moe_refill_window_us"] == "800"
    assert group.from_manifest({"offload_idle_refill": True}).refill_window_us == 2800
    resident, offload = params.unified_export_entries(ctx, kernel_cache=tmp_path)
    assert not resident.parameters.tiered_moe_offload.idle_refill
    assert "--offload-refill-window-us" in resident.strip_flags
    assert offload.parameters.tiered_moe_offload.idle_refill
    saved = group.resolve(parser.parse_args([*flags, "--offload-saved-victims"]), None, "", ctx)
    with pytest.raises(UsageError, match="--offload-saved-victims"):
        saved.validate(ctx)
    assert TieredMoeAttachment.identity_fields_for(saved)["tiered_moe_saved_victims"] == "1"
    assert "tiered_moe_saved_victims" not in TieredMoeAttachment.identity_fields_for(config)
    with pytest.raises(UsageError):
        config.validate(replace(ctx, world_size=2))
    with pytest.raises(UsageError):
        replace(config, idle_refill=False).validate(ctx)
    with pytest.raises(UsageError):
        params.offload_staging(trellismx=False)


def test_refill_policy(tmp_path):
    exe = tmp_path / "refill"
    root = Path(__file__).parents[2]
    subprocess.run([
        "c++", "-std=c++20", "-O2", "-I", root / "hyperflare_recipes/components/tiered_moe_kernel/csrc",
        Path(__file__).with_suffix(".cpp"), "-o", exe,
    ], check=True)
    result = subprocess.check_output([exe], text=True)
    print(result)
    data = np.loadtxt(result.splitlines()[1:])
    ages, observed = data[:, 0] / 40, data[:, 1]
    reference = (1.75 * np.exp2(-ages / 1024) + 0.02) / (ages + 1)
    np.testing.assert_allclose(observed, reference, rtol=2e-7)
    print("max_abs_err", np.max(abs(observed - reference)),
          "rel_err", np.linalg.norm(observed - reference) / np.linalg.norm(reference),
          "cosine", observed @ reference / (np.linalg.norm(observed) * np.linalg.norm(reference)))
