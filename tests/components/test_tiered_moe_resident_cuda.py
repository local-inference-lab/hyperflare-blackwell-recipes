# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Ready and pending routes during directory startup."""

import os

import pytest
import torch

if os.environ.get("FLARE_RUN_CUDA_TESTS") != "1":
    pytest.skip("set FLARE_RUN_CUDA_TESTS=1 to run CUDA offload tests", allow_module_level=True)

from tests.components import test_tiered_moe_offload_cuda as harness

kernel_cache_dir = harness.kernel_cache_dir
kernel_mod = harness.kernel_mod


def test_no_speculative_binding(kernel_mod):
    """Dry runs, a pending cookie at index zero, a raw slot and an absent slot cannot bind."""
    device = torch.device("cuda:0")

    def i32(data):
        return torch.tensor(data, device=device, dtype=torch.int32)

    experts = 384
    ids = i32([[383, 3, 4, 383, -1, 5]])
    weights = torch.arange(1, 7, device=device, dtype=torch.float32).view_as(ids)
    rates = i32([0] * (2 * experts - 1) + [1])
    offsets = i32([0, 24576, 49152]).long()
    w13 = torch.full((2 * experts,), -1, device=device, dtype=torch.int64)
    w2 = torch.full((experts,), -1, device=device, dtype=torch.int64)
    for layers in (0, 2):
        a, b = torch.empty_like(ids), torch.empty_like(ids)
        x, y = torch.empty_like(weights), torch.empty_like(weights)
        kernel_mod.split_p8_routes(
            i32([layers]).long(), i32([4]), i32([5, 383, 3, 4, -1, -1]), i32([-1, 2, 0, 1, -1, -1]),
            i32([-1, -1, 0, -1, -1, -1]), i32([0, 1, 0]).byte(), offsets, rates, i32([12288, 24576]).long(),
            w13, w2, ids, weights, a, x, b, y, 1,
        )
        early = (ids == 383) & (layers > 0)
        assert torch.equal(a, ids.masked_fill(~early, -1))
        assert torch.equal(x, weights.masked_fill(~early, 0))
        assert torch.equal(b, ids.masked_fill(early, -1))
        assert torch.equal(y, weights.masked_fill(early | (ids < 0), 0))
        assert w13[:-2].eq(-1).all() and w2[:-1].eq(-1).all()
        if layers:
            assert w13[-2:].tolist() == [12288, 14336] and w2[-1].item() == 16384
        else:
            assert w13.eq(-1).all() and w2.eq(-1).all()
