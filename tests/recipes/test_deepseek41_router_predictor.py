# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0
"""Target router prediction and deployment settings."""

import argparse
from dataclasses import replace
import math
from pathlib import Path
import subprocess

import numpy as np
import pytest
import torch

from hyperflare_recipes.components.tiered_moe.runtime import TieredMoeAttachment
from hyperflare_recipes.recipes.deepseek41.decoder import _router_residual
from hyperflare_recipes.recipes.deepseek41.recipe import RECIPE
from ignition.errors import UsageError
from ignition.parameters import ParameterContext, ParameterScope
from tests.recipes.deepseek41_export_helper import _export


def test_router_cli():
    params, context = _export("--offload-predictor", "router", "--offload-defer-predict-join")
    assert params.tiered_moe_offload.predictor_weights is None
    args = params.reproduction_args(context)
    assert args[args.index("--offload-predictor") + 1] == "router"
    assert "--offload-defer-predict-join" in args
    assert "--offload-router-threshold" not in args


def test_router_export(tmp_path):
    defaults = RECIPE.parameters
    group = defaults.tiered_moe_offload
    context = ParameterContext(
        recipe=RECIPE, command="export", checkpoint=RECIPE.checkpoints[0],
        world_size=1, root=defaults, defaults=defaults,
    )
    parser = argparse.ArgumentParser()
    group.add_arguments(parser, context)
    flags = [
        "--enable-offload", "--offload-predictor", "router",
        "--offload-defer-predict-join",
    ]
    resolved = group.resolve(parser.parse_args(flags), None, "", context)
    params = replace(defaults, tiered_moe_offload=resolved)
    context = replace(context, root=params)
    params.validate(context)
    assert resolved.reproduction_args(context) == flags
    assert TieredMoeAttachment.resolve_parameters(
        resolved, model_tag="deepseek41", world_size=1, hub_cache=tmp_path
    ).predictor_weights is None
    assert params.offload_decode_tokens(world_size=1, trellismx=True) == 16
    entries = params.manifest_parameters(context)
    assert ("offload_predictor", ParameterScope.DEPLOYMENT, "router") in entries
    restored = group.from_manifest({key: value for key, _, value in entries})
    assert restored.predictor_mode == "router"
    identity = TieredMoeAttachment.identity_fields_for(resolved, world_size=1)
    assert identity["tiered_moe_weights"] == ""
    assert identity["tiered_moe_offload"] == "router"
    assert identity["tiered_moe_router_threshold"] == "1.1"
    resident, offload = params.unified_export_entries(context, kernel_cache=tmp_path)
    assert resident.parameters.tiered_moe_offload.predictor_mode == "auto"
    assert "--offload-router-threshold" in resident.strip_flags
    with pytest.raises(UsageError, match="TrellisMX"):
        params.offload_decode_tokens(world_size=1, trellismx=False)
    with pytest.raises(UsageError, match="TP2 cross-layer slabs"):
        resolved.validate(replace(context, world_size=2))
    for updates in (dict(predictor_weights="external"), dict(predictor_mode="direct")):
        with pytest.raises(UsageError):
            replace(resolved, **updates).validate(context)


@pytest.mark.parametrize("defer", [False, True])
def test_residual_estimate(defer):
    gen = torch.Generator().manual_seed(391)
    output = torch.randn((16, 5120), generator=gen).bfloat16()
    residual = torch.randn((16, 4, 5120), generator=gen).bfloat16()
    norm = torch.randn(5120, generator=gen).bfloat16()
    comb = torch.randn((16, 4, 4), generator=gen).softmax(2)
    post = torch.rand((16, 4), generator=gen)
    mixed = torch.einsum("bij,bih->bjh", comb.double(), residual.double())
    mixed += output.double()[:, None] * post.double()[:, :, None]
    incoming = (output, residual, post, comb) if defer else (mixed.bfloat16(),)
    hidden = (mixed if defer else incoming[0].double()).mean(1)
    reference = torch.nn.functional.rms_norm(hidden, (5120,), norm.double(), eps=1e-6)
    actual = _router_residual(incoming, norm, 1e-6)
    torch.testing.assert_close(actual.float(), reference.float(), atol=1e-5, rtol=0.004)
    print("residual", defer, metrics(actual.float().numpy(), reference.numpy()))


def metrics(observed, reference):
    a, b = (x.astype(np.float64).ravel() for x in (observed, reference))
    return {
        "max_abs_err": float(np.max(np.abs(a - b))),
        "rel_err": float(np.linalg.norm(a - b) / np.linalg.norm(b)),
        "cosine": float((a @ b) / (np.linalg.norm(a) * np.linalg.norm(b))),
    }


def test_margin_union(tmp_path):
    binary = tmp_path / "router"
    root = Path(__file__).parents[2]
    source = Path(__file__).with_suffix(".cpp")
    subprocess.run([
        "c++", "-std=c++20", "-O2", "-I", root / "hyperflare_recipes/components/tiered_moe_kernel/csrc",
        source, "-o", binary,
    ], check=True)
    rng = np.random.default_rng(145)
    for kind, (slope, offset) in enumerate(((23.64, -0.82), (16.05, -0.83))):
        for rows in (1, 8, 9, 16):
            scores = rng.normal(0.7, 0.13, (rows, 384)).astype(np.float32).astype(np.float64)
            scores[0, :7] = [1.6, 1.58, 1.44, 1.4, 1.31, 1.3, 1.3]
            scores = scores.astype(np.float32).astype(np.float64)
            cut = np.sort(scores)[:, -7:-5].mean(axis=1)
            logits = slope * (scores - cut[:, None]) + offset
            probs = np.array([[1 / (1 + math.exp(-v)) for v in row] for row in logits])
            probs[probs < 0.12] = 0
            union = np.array([1 - math.prod(1 - p) for p in probs.T])
            assert union[0] > 0.85 and np.count_nonzero(union) < scores.shape[1]
            cap = [np.argmax(union)] if kind else []
            expected = np.r_[cut, np.stack((union, union >= 0.3), axis=1).ravel(), cap]
            for dtype in (np.float64, np.float32):
                data = subprocess.run(
                    [binary, str(kind), str(rows), str(np.dtype(dtype).itemsize)],
                    input=scores.astype(dtype).tobytes(), stdout=subprocess.PIPE, check=True,
                )
                result = np.frombuffer(data.stdout, dtype=dtype)
                np.testing.assert_array_equal(result[rows + 1:rows + 768:2], union >= 0.3)
                np.testing.assert_array_equal(result[rows + 768:], cap)
                np.testing.assert_allclose(result, expected, rtol=0, atol=0 if dtype == np.float64 else 2e-6)
                print("router", kind, rows, np.dtype(dtype), metrics(result[:rows], cut),
                      metrics(result[rows:rows + 768:2], union))
