# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Exercise both policy specializations without a device."""

import argparse
from dataclasses import replace
from pathlib import Path
import subprocess
from types import SimpleNamespace

import pytest
import torch
import torch.utils.cpp_extension as extension

from hyperflare_recipes.components import tiered_moe_kernel
from hyperflare_recipes.components.tiered_moe.runtime import TieredMoeAttachment
from hyperflare_recipes.recipes.deepseek41.recipe import RECIPE
from ignition.errors import UsageError
from ignition.parameters import ParameterContext


def test_latency_profile_contract():
    defaults = RECIPE.parameters
    group = defaults.tiered_moe_offload
    context = ParameterContext(
        recipe=RECIPE, checkpoint=RECIPE.checkpoints[0], root=defaults,
        defaults=defaults, command="export", world_size=1,
    )
    parser = argparse.ArgumentParser()
    group.add_arguments(parser, context)
    args = parser.parse_args([
        "--enable-offload", "--offload-only", "--offload-idle-refill",
        "--offload-cross-layer-slabs", "--offload-predictor", "router",
        "--offload-prefetch-policy", "single-strict", "--offload-early-router",
        "--offload-defer-predict-join", "--offload-decayed-eviction", "--offload-decayed-admission",
        "--offload-saved-victims", "--offload-resident-first", "--offload-concurrent-wait",
        "--fuse-trellis-experts", "--single-pass-trellis-experts", "--offload-latency-profile",
    ])
    profile = group.resolve(args, None, "", context)
    assert profile.latency_profile and not group.latency_profile
    profile.validate(context)
    assert profile.reproduction_args(context).count("--offload-latency-profile") == 1
    assert TieredMoeAttachment.identity_fields_for(profile)["tiered_moe_latency_profile"] == "1"
    assert group.from_manifest({"offload_latency_profile": True}).latency_profile
    ordinary = replace(profile, latency_profile=False)
    assert "tiered_moe_latency_profile" not in TieredMoeAttachment.identity_fields_for(ordinary)
    assert "--offload-latency-profile" not in ordinary.reproduction_args(context)
    ordinary.validate(replace(context, world_size=2))
    with pytest.raises(UsageError, match="--offload-latency-profile"):
        profile.validate(replace(context, world_size=2))
    with pytest.raises(UsageError, match="--offload-latency-profile"):
        profile.validate(replace(context, gpus=(SimpleNamespace(capability=(12, 1)),)))
    for key in ("single_pass_trellis_experts", "saved_victims"):
        with pytest.raises(UsageError, match="--offload-latency-profile"):
            replace(profile, **{key: False}).validate(context)


def test_latency_profile_cache(tmp_path, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda: (12, 0))
    monkeypatch.setattr(extension, "load", lambda **kw: kw)
    monkeypatch.setattr(tiered_moe_kernel, "_LOADED", {})
    plain = tiered_moe_kernel.initialize(tmp_path)
    first = tiered_moe_kernel.initialize(tmp_path, latency_profile=True)
    assert first["name"] != plain["name"]
    assert first["build_directory"] != plain["build_directory"]
    assert "-DFLARE_MOE_FIRST_DEMAND" in first["extra_cuda_cflags"]
    assert "-DFLARE_MOE_FIRST_DEMAND" not in plain["extra_cuda_cflags"]
    assert tiered_moe_kernel.initialize(str(tmp_path)) is plain
    assert tiered_moe_kernel.initialize(str(tmp_path), latency_profile=True) is first
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda: (12, 1))
    with pytest.raises(ValueError, match="SM120"):
        tiered_moe_kernel.initialize(tmp_path / "other", latency_profile=True)


@pytest.mark.parametrize("profile", [False, True])
def test_first_demand(tmp_path, profile):
    root = Path(__file__).parents[2]
    exe = tmp_path / "admission"
    flags = ["-DFLARE_MOE_FIRST_DEMAND"] if profile else []
    subprocess.run([
        "c++", "-std=c++20", "-O2", "-I", root / "hyperflare_recipes/components/tiered_moe_kernel/csrc",
        *flags, Path(__file__).with_suffix(".cpp"), "-o", exe,
    ], check=True)
    subprocess.run([exe], check=True)
