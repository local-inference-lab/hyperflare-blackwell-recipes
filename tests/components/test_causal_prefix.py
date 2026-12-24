# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exact scalar cases for budget, total ordering, and invalid cohorts."""

import random

import pytest

from tests.components.causal_prefix_oracle import allocate


def test_zero_confidence_spends_budget_and_physical_slots_break_ties():
    assert allocate([[0.] * 3] * 2, [9, 2], [True] * 2, [True] * 2, [4] * 2, 5, 10)[0] == [2, 3]
    assert allocate([[-0.], [0.]], [0, 1], [True] * 2, [True] * 2, [2] * 2, 3, 2)[0] == [1, 2]


def test_pending_only_limits_and_unused_budget():
    assert allocate([[1.] * 3] * 2, [0, 1], [True] * 2, [True] * 2, [1, 2], 8, 2)[0] == [1, 2]
    assert allocate([[float("nan")]], [-1], [False], [False], [-99], 0, 1) == ([0], [False])


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -float("inf"), -0.01, 1.01])
def test_invalid_confidence_beyond_admitted_cap_fails_whole_cohort(bad):
    assert allocate([[1., bad], [1., 1.]], [0, 1], [True] * 2, [True] * 2, [1, 3], 5, 2) == ([0, 0], [False, False])


@pytest.mark.parametrize("slots,valid,limits,budget", [([0, 0], [True, True], [2, 2], 4),
    ([0, 2], [True, True], [2, 2], 4), ([0, 1], [True, False], [2, 2], 4),
    ([0, 1], [True, True], [0, 2], 4), ([0, 1], [True, True], [2, 3], 4),
    ([0, 1], [True, True], [2, 2], 1)])
def test_invalid_identity_bounds_or_pending_budget_fails(slots, valid, limits, budget):
    assert allocate([[1.], [1.]], slots, [True] * 2, valid, limits, budget, 2) == ([0, 0], [False, False])


def test_slot_permutation_preserves_allocation_and_capacity():
    rng = random.Random(197)
    for _ in range(200):
        batch, depth = 8, 7
        confidence = [[rng.choice([0., -0., 1., .5, rng.random()]) for _ in range(depth)] for _ in range(batch)]
        slots = rng.sample(range(64), batch)
        submitted = [rng.choice([False, True]) for _ in range(batch)]
        limits = [rng.randint(1, depth + 1) for _ in range(batch)]
        budget = rng.randint(sum(submitted), batch * (depth + 1))
        lengths, valid = allocate(confidence, slots, submitted, [True] * batch, limits, budget, 64)
        permutation = rng.sample(range(batch), batch)
        moved = allocate([confidence[i] for i in permutation], [slots[i] for i in permutation],
                         [submitted[i] for i in permutation], [True] * batch,
                         [limits[i] for i in permutation], budget, 64)
        assert moved == ([lengths[i] for i in permutation], [valid[i] for i in permutation])
        assert sum(lengths) == min(budget, sum(limits[i] for i in range(batch) if submitted[i]))


def test_physical_budget_can_exceed_shallow_proposal_capacity():
    assert allocate([[1.]] * 32, list(range(32)), [True] * 32, [True] * 32,
                    [2] * 32, 128, 32) == ([2] * 32, [True] * 32)


def test_constructor_cuda_depth_bounds_accept_fake_cuda():
    import torch
    from torch._subclasses.fake_tensor import FakeTensorMode
    from hyperflare_recipes.components.causal_prefix import PreparedCausalPrefixAllocation

    def build(device, depth):
        confidence = torch.empty((2, depth), dtype=torch.float32, device=device)
        return PreparedCausalPrefixAllocation(confidence,
            torch.empty(2, dtype=torch.int64, device=device),
            torch.empty(2, dtype=torch.bool, device=device),
            torch.empty(2, dtype=torch.bool, device=device),
            torch.empty(2, dtype=torch.int32, device=device),
            torch.empty(2, dtype=torch.int32, device=device),
            torch.empty(2, dtype=torch.bool, device=device), token_capacity=16, request_capacity=2)

    with pytest.raises(ValueError, match="CUDA"):
        build("cpu", 1)
    with FakeTensorMode():
        build("cuda", 1)
        build("cuda", 32)
        for depth in (0, (1 << 31) - 1):
            with pytest.raises(ValueError, match="depth"):
                build("cuda", depth)


def test_constructor_cuda_capacity_bounds_accept_through_max_capacity():
    import torch
    from torch._subclasses.fake_tensor import FakeTensorMode
    from hyperflare_recipes.components.causal_prefix import (
        MAX_CAUSAL_PREFIX_CAPACITY,
        PreparedCausalPrefixAllocation,
    )

    assert MAX_CAUSAL_PREFIX_CAPACITY == 512

    def build(batch, request_capacity, *, token_capacity=None):
        confidence = torch.empty((batch, 7), dtype=torch.float32, device="cuda")
        return PreparedCausalPrefixAllocation(
            confidence,
            torch.empty(batch, dtype=torch.int64, device="cuda"),
            torch.empty(batch, dtype=torch.bool, device="cuda"),
            torch.empty(batch, dtype=torch.bool, device="cuda"),
            torch.empty(batch, dtype=torch.int32, device="cuda"),
            torch.empty(batch, dtype=torch.int32, device="cuda"),
            torch.empty(batch, dtype=torch.bool, device="cuda"),
            token_capacity=max(1, batch * 8) if token_capacity is None else token_capacity,
            request_capacity=request_capacity,
        )

    with FakeTensorMode():
        for batch, cap in ((1, 64), (64, 64), (1, 128), (64, 128), (96, 128), (128, 128), (256, 256), (512, 512)):
            op = build(batch, cap)
            assert op.args[9] == batch
            assert op.args[12] == cap
        for batch, cap in ((0, 128), (129, 128), (1, 513), (513, 513), (1, True)):
            with pytest.raises(ValueError, match="prefix allocation requires"):
                build(batch, cap)
        with pytest.raises(ValueError, match="prefix token capacity"):
            build(1, 64, token_capacity=True)


def test_allocate_kernel_matches_oracle_above_64_in_interpreter():
    import os
    from pathlib import Path
    import subprocess
    import sys

    script = """
import random
import torch
import triton
from hyperflare_recipes.components.causal_prefix import _allocate
from tests.components.causal_prefix_oracle import allocate

def check(conf_rows, slots, submitted, source_valid, limits, budget, capacity):
    batch = len(conf_rows)
    depth = len(conf_rows[0])
    conf = torch.tensor(conf_rows, dtype=torch.float32)
    slots_t = torch.tensor(slots, dtype=torch.int64)
    sub_t = torch.tensor(submitted, dtype=torch.bool)
    src_t = torch.tensor(source_valid, dtype=torch.bool)
    lim_t = torch.tensor(limits, dtype=torch.int32)
    out_len = torch.full((batch,), -7, dtype=torch.int32)
    out_val = torch.zeros((batch,), dtype=torch.bool)
    _allocate[(1,)](
        conf, slots_t, sub_t, src_t, lim_t, out_len, out_val,
        conf.stride(0), conf.stride(1), batch, depth, budget, capacity,
        triton.next_power_of_2(batch),
        num_warps=4,
        enable_fp_fusion=False,
    )
    exp_len, exp_val = allocate(conf_rows, slots, submitted, source_valid, limits, budget, capacity)
    assert out_len.tolist() == exp_len, f"lengths mismatch for B={batch}"
    assert out_val.tolist() == exp_val, f"valid mismatch for B={batch}"

rng = random.Random(20261211)
for batch, cap, budget in ((65, 128, 140), (96, 128, 192), (128, 128, 256), (128, 256, 300), (256, 256, 512), (512, 512, 1024)):
    depth = 7
    conf = [[rng.choice([0.0, -0.0, 0.25, 0.5, 1.0, rng.random()]) for _ in range(depth)] for _ in range(batch)]
    slots = rng.sample(range(cap), batch)
    submitted = [i % 7 != 0 for i in range(batch)]
    source_valid = [True] * batch
    limits = [rng.randint(1, depth + 1) for _ in range(batch)]
    # Ignored padding row with duplicate slot and NaN confidence.
    slots[0] = slots[-1]
    conf[0][0] = float("nan")
    submitted[0] = False
    source_valid[0] = False
    check(conf, slots, submitted, source_valid, limits, budget, cap)

# Cross-64 duplicate slot fails the entire cohort.
base_conf = [[0.5] * 3 for _ in range(128)]
base_slots = list(range(128))
base_sub = [True] * 128
base_src = [True] * 128
base_lim = [4] * 128
dup_slots = list(base_slots)
dup_slots[100] = dup_slots[3]
check(base_conf, dup_slots, base_sub, base_src, base_lim, 200, 128)

# Out-of-range slot, invalid source_valid at tail lane, NaN beyond limit, and pending overflow.
oob_slots = list(base_slots)
oob_slots[127] = 128
check(base_conf, oob_slots, base_sub, base_src, base_lim, 200, 128)
bad_src = list(base_src)
bad_src[127] = False
check(base_conf, base_slots, base_sub, bad_src, base_lim, 200, 128)
nan_conf = [list(r) for r in base_conf]
nan_conf[99][2] = float("nan")
tight_lim = list(base_lim)
tight_lim[99] = 1
check(nan_conf, base_slots, base_sub, base_src, tight_lim, 200, 128)
check(base_conf, base_slots, base_sub, base_src, base_lim, 127, 128)
"""
    repo_root = Path(__file__).resolve().parents[2]
    existing_pythonpath = os.environ.get("PYTHONPATH")
    pythonpath = (
        f"{repo_root}{os.pathsep}{existing_pythonpath}"
        if existing_pythonpath
        else str(repo_root)
    )
    env = {
        **os.environ,
        "PYTHONPATH": pythonpath,
        "TRITON_INTERPRET": "1",
        "CUDA_VISIBLE_DEVICES": "",
    }
    result = subprocess.run(
        [sys.executable, "-c", script],
        cwd=repo_root,
        env=env,
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert result.returncode == 0, f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}"
