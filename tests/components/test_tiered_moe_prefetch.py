# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0
"""Calibrated prefetch thresholds and cache identities."""

from dataclasses import replace
import math
from pathlib import Path
import shutil
import subprocess

import numpy as np
import pytest

from hyperflare_recipes.components.tiered_moe import TieredMoeAttachment
from hyperflare_recipes.components.tiered_moe.prefetch import calibration_mode
from hyperflare_recipes.recipes.deepseek41.recipe import RECIPE


def test_calibrated_prefetch_identity():
    base = replace(RECIPE.parameters.tiered_moe_offload, enabled=True)
    policy = replace(base, prefetch_policy="single-strict")
    identity = TieredMoeAttachment.identity_fields_for
    key = "tiered_moe_prefetch_policy"
    assert key not in identity(base)
    assert identity(policy) == {**identity(base), key: "single-strict"}
    for alpha in (0.0, -1.0, float("nan")):
        assert calibration_mode(alpha, policy.prefetch_policy) == 0
        assert calibration_mode(alpha, base.prefetch_policy) == 0
    assert calibration_mode(16.0, base.prefetch_policy) == 1
    assert calibration_mode(16.0, policy.prefetch_policy) == 2


def test_prefetch_limits(tmp_path):
    compiler = shutil.which("c++")
    if compiler is None:
        pytest.skip("requires a C++17 compiler")
    src = Path(__file__).with_suffix(".cpp")
    include = src.parents[2] / "hyperflare_recipes/components/tiered_moe_kernel/csrc"
    exe = tmp_path / "prefetch"
    subprocess.run([compiler, "-std=c++17", "-pipe", "-I", include, src, "-o", exe], check=True)
    output = subprocess.check_output([exe], text=True)
    results = np.loadtxt(output.splitlines(), dtype=np.float32)
    observed = results[:, 3:]
    decay = np.float32(math.exp2(-1 / 1024))
    counts = [np.float32(1)]
    for _ in range(3):
        counts.append(counts[-1] * decay + np.float32(1))
    reference = []
    for classes in (4, 8):
        for rows in range(1, 17):
            for rate in range(classes):
                remaining = np.prod([np.float32(1 if rate % 2 else 0.875)] * (rows - 1), dtype=np.float32)
                union = np.float32(1) - remaining * (np.float32(1) - np.float32(0.85))
                reference.append([union, *counts, 3])
    expected = np.asarray(reference, dtype=np.float32)
    a, b = observed.astype(np.float64).ravel(), expected.astype(np.float64).ravel()
    norm = np.linalg.norm
    p, q = np.exp(a) / np.exp(a).sum(), np.exp(b) / np.exp(b).sum()
    print(f"FP32 samples={len(a)} visit3={float(observed[0, 3])} visit4={float(observed[0, 4])}",
          f"bit_diffs={np.count_nonzero(observed.view('u4') != expected.view('u4'))}",
          f"max_abs_err={np.max(abs(a - b))} rel_err={norm(a - b) / norm(b)}",
          f"cosine={1 - 0.5 * norm(a / norm(a) - b / norm(b)) ** 2} KL={p @ np.log(p / q)}")
    np.testing.assert_array_equal(observed.view("u4"), expected.view("u4"))
