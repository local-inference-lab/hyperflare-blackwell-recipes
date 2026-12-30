# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""PreparedBF16Experts single-token route-binning elision contracts and CPU interpreter checks."""

import os
from pathlib import Path
import subprocess
import sys

import pytest
import torch


def test_single_token_tile_experts_and_stage2_interpreter():
    subprocess.run(
        [sys.executable, str(Path(__file__).resolve())],
        check=True,
        env=dict(os.environ, TRITON_INTERPRET="1", CUDA_VISIBLE_DEVICES=""),
    )


def test_prepared_bf16_experts_single_token_wiring_and_guards(monkeypatch):
    from hyperflare_recipes.components import bf16_experts as mod

    class StubTritonOp:
        def __init__(self, kernel, args, grid, **options):
            self.kernel = kernel
            self.args = args
            self.grid = grid
            self.options = options
            self.compiled = None

    monkeypatch.setattr(
        mod,
        "prepare_triton",
        lambda kernel, args, grid, **kw: StubTritonOp(kernel, args, grid, **kw),
    )

    hidden, inter, count, top_k = 64, 64, 16, 4
    gate_up = torch.zeros((count, 2 * inter, hidden), dtype=torch.bfloat16)
    down = torch.zeros((count, hidden, inter), dtype=torch.bfloat16)

    # Single token with shared scratch uses 1 tile-expert kernel, leaves scratch.sorted_ids untouched,
    # and trims functional() local_layout to 3 scratch buffers (output, intermediate, tile_experts).
    scratch = mod.BF16ExpertScratch.allocate(4, top_k, count, inter)
    sentinel = torch.full_like(scratch.sorted_ids, 77)
    scratch.sorted_ids.copy_(sentinel)
    single_scratch = scratch.rows(1, top_k)

    op1 = mod.PreparedBF16Experts(
        torch.zeros((1, hidden), dtype=torch.bfloat16),
        gate_up,
        down,
        torch.zeros((1, top_k), dtype=torch.int32),
        torch.ones((1, top_k), dtype=torch.float32),
        torch.zeros((1, top_k, hidden), dtype=torch.bfloat16),
        torch.tensor([1], dtype=torch.int32),
        scratch=single_scratch,
    )
    assert op1.single_token is True
    assert len(op1.bins) == 1
    assert op1.bins[0].kernel is mod._single_token_tile_experts_kernel
    assert op1.bins[0].grid == (1, 1, 1)
    assert op1.bins[0].options == {"num_warps": 1}
    assert op1.sorted_ids is not None
    assert op1.sorted_ids.shape == (top_k * 16,)
    assert op1.sorted_ids[::16].tolist() == list(range(top_k))
    non_lane_zero = op1.sorted_ids.view(top_k, 16)[:, 1:]
    assert torch.all(non_lane_zero == -1)
    assert torch.equal(scratch.sorted_ids, sentinel)

    op1.functional()
    assert set(op1.local_layout) == {
        "source",
        "ids",
        "weights",
        "valid_tokens",
        "output",
        "intermediate",
        "tile_experts",
    }
    assert op1.first.args[2] is op1.sorted_ids
    assert op1.second.args[3] is op1.sorted_ids
    assert {name for _, name in op1.bins[0].local_slots} == {"ids", "valid_tokens", "tile_experts"}
    assert "tile_experts" in {name for _, name in op1.first.local_slots}
    assert "tile_experts" in {name for _, name in op1.second.local_slots}
    assert "sorted_ids" not in {name for _, name in op1.first.local_slots}

    with pytest.raises(ValueError, match="prepared for"):
        op1.run(
            torch.zeros((2, hidden), dtype=torch.bfloat16),
            torch.zeros((2, top_k), dtype=torch.int32),
            torch.ones((2, top_k), dtype=torch.float32),
            torch.tensor([2], dtype=torch.int32),
        )

    # Multi-token retains the 4 binning kernels and full scratch layout.
    op4 = mod.PreparedBF16Experts(
        torch.zeros((4, hidden), dtype=torch.bfloat16),
        gate_up,
        down,
        torch.zeros((4, top_k), dtype=torch.int32),
        torch.ones((4, top_k), dtype=torch.float32),
        torch.zeros((4, top_k, hidden), dtype=torch.bfloat16),
        torch.tensor([4], dtype=torch.int32),
    )
    assert op4.single_token is False
    assert len(op4.bins) == 4
    assert op4.sorted_ids is None
    op4.functional()
    assert set(op4.local_layout) == {
        "source",
        "ids",
        "weights",
        "valid_tokens",
        "output",
        "intermediate",
        "counts",
        "tile_experts",
        "sorted_ids",
        "ranks",
        "starts",
        "tile_counts",
    }

    # Degenerate top_k > num_experts falls back to the general binning path.
    small_gate_up = torch.zeros((2, 2 * inter, hidden), dtype=torch.bfloat16)
    small_down = torch.zeros((2, hidden, inter), dtype=torch.bfloat16)
    op_overflow = mod.PreparedBF16Experts(
        torch.zeros((1, hidden), dtype=torch.bfloat16),
        small_gate_up,
        small_down,
        torch.zeros((1, 4), dtype=torch.int32),
        torch.ones((1, 4), dtype=torch.float32),
        torch.zeros((1, 4, hidden), dtype=torch.bfloat16),
        torch.tensor([1], dtype=torch.int32),
    )
    assert op_overflow.single_token is False
    assert len(op_overflow.bins) == 4


if __name__ == "__main__":
    from hyperflare_recipes.components.bf16_experts import (
        _moe_bf16_stage2_kernel,
        _single_token_pairs,
        _single_token_tile_experts_kernel,
    )

    top_k, width, num_experts = 8, 16, 128
    pairs = _single_token_pairs(top_k, torch.device("cpu"))
    weights = torch.ones((1, top_k), dtype=torch.float32)
    intermediate = torch.eye(width, dtype=torch.float32)[:top_k].contiguous()
    down = torch.arange(1, num_experts + 1, dtype=torch.float32)[:, None, None] * torch.eye(width)

    cases = [
        # Normal distinct routes
        (1, [127, 2, 5, 90, 8, 0, 44, 13]),
        # Zero and negative valid_tokens mask every tile
        (0, [127, 2, 5, 90, 8, 0, 44, 13]),
        (-1, [127, 2, 5, 90, 8, 0, 44, 13]),
        # Out-of-range expert IDs (-1, num_experts, negative, large) stay zeroed
        (1, [12, -1, num_experts, 3, -5, 999, 0, num_experts - 1]),
        # Duplicate expert IDs write independent route rows without races
        (1, [5, 5, 19, 19, 0, 0, 77, 77]),
    ]
    for live, route_ids in cases:
        ids = torch.tensor([route_ids], dtype=torch.int32)
        valid_tokens = torch.tensor([live], dtype=torch.int32)
        tile_experts = torch.full((top_k,), -99, dtype=torch.int32)
        _single_token_tile_experts_kernel[(1,)](
            ids, valid_tokens, tile_experts, top_k, num_experts, 16
        )
        expected_tiles = [
            e if (live > 0 and 0 <= e < num_experts) else -1 for e in route_ids
        ]
        assert tile_experts.tolist() == expected_tiles

        routed_out = torch.zeros((1, top_k, width), dtype=torch.bfloat16)
        _moe_bf16_stage2_kernel[(top_k, 1)](
            intermediate,
            down,
            weights,
            pairs,
            tile_experts,
            routed_out,
            width,
            width,
            16,
            width,
            width,
            True,
        )
        expected = torch.zeros((top_k, width), dtype=torch.float32)
        for slot, expert in enumerate(expected_tiles):
            if expert >= 0:
                expected[slot] = intermediate[slot] * float(expert + 1)
        torch.testing.assert_close(routed_out[0], expected.bfloat16(), rtol=0, atol=0)
