# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Gemma 4 single-token route placement, PreparedMoE Triton wiring, and inactive expert outputs."""

import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest
import torch


def test_single_token_routes_preserve_weight_order_and_skip_inactive_tiles():
    subprocess.run(
        [sys.executable, str(Path(__file__).resolve())], check=True,
        env=dict(os.environ, TRITON_INTERPRET="1", CUDA_VISIBLE_DEVICES=""),
    )


def test_prepared_moe_functional_triton_slot_wiring_and_single_token_guard(monkeypatch):
    from hyperflare_recipes.recipes.gemma4 import moe as gemma4_moe
    from hyperflare_recipes.recipes.gemma4.weights import BF16ExpertsWeight

    class StubProjection:
        def __init__(self):
            self.functional_called = False

        def functional(self, *, session):
            self.functional_called = True
            return self

    class StubAllReduce:
        def __init__(self, *args, **kwargs):
            self.functional_called = False

        def functional(self, *, session):
            self.functional_called = True
            return self

    class StubTritonOp:
        def __init__(self, kernel, args, grid, **options):
            self.kernel = kernel
            self.args = args
            self.grid = grid
            self.options = options
            self.compiled = None

    monkeypatch.setattr(gemma4_moe, "prepare_projection", lambda *a, **kw: StubProjection())
    monkeypatch.setattr(gemma4_moe, "PreparedAllReduce", StubAllReduce)
    monkeypatch.setattr(gemma4_moe, "prepare_triton", lambda kernel, args, grid, **kw: StubTritonOp(kernel, args, grid, **kw))

    hidden, inter, num_experts, top_k = 64, 64, 8, 4
    config = SimpleNamespace(
        rms_norm_eps=1e-6,
        hidden=hidden,
        num_experts=num_experts,
        top_k_experts=top_k,
        moe_intermediate_range=lambda shard: (0, inter),
    )
    experts = BF16ExpertsWeight(
        gate_up_proj=torch.zeros((num_experts, 2 * inter, hidden), dtype=torch.bfloat16),
        down_proj=torch.zeros((num_experts, hidden, inter), dtype=torch.bfloat16),
    )
    weights = {
        "pre_feedforward_layernorm_2": torch.ones(hidden, dtype=torch.bfloat16),
        "post_feedforward_layernorm_2": torch.ones(hidden, dtype=torch.bfloat16),
        "router_scale": torch.ones(hidden, dtype=torch.bfloat16),
        "per_expert_scale": torch.ones(num_experts, dtype=torch.bfloat16),
        "router_proj": torch.zeros((num_experts, hidden), dtype=torch.bfloat16),
        "experts": experts,
    }

    # tokens == 1 skips all 4 binning kernels and shrinks layout to 2 scratch buffers.
    moe1 = gemma4_moe.PreparedMoE(
        weights, config, torch.zeros((1, hidden), dtype=torch.bfloat16),
        torch.tensor([1], dtype=torch.int32),
        session=None, name="layer0.moe1", workspace=None, examples={},
    )
    assert moe1.bins == ()
    assert moe1.sorted_pair_ids.shape == (top_k * gemma4_moe.BLOCK_M,)
    assert moe1.sorted_pair_ids[::gemma4_moe.BLOCK_M].tolist() == list(range(top_k))
    moe1.functional(session=None)
    assert set(moe1.layout) == {"intermediate", "routed_out"}
    assert moe1.sorted_pair_ids is not None
    assert moe1.tile_expert_ids is None
    assert "tile_expert_ids" in {name for _, name in moe1.stage1.scratch_slots}
    assert "tile_expert_ids" in {name for _, name in moe1.stage2.scratch_slots}
    assert "sorted_pair_ids" not in {name for _, name in moe1.stage1.scratch_slots}

    # tokens > 1 retains the 4 binning kernels and allocates 8 scratch buffers.
    moe4 = gemma4_moe.PreparedMoE(
        weights, config, torch.zeros((4, hidden), dtype=torch.bfloat16),
        torch.tensor([4], dtype=torch.int32),
        session=None, name="layer0.moe4", workspace=None, examples={},
    )
    assert len(moe4.bins) == 4
    moe4.functional(session=None)
    assert set(moe4.layout) == {
        "intermediate", "routed_out", "expert_counts", "expert_tile_starts",
        "expert_tile_counts", "pair_ranks", "sorted_pair_ids", "tile_expert_ids",
    }
    assert moe4.sorted_pair_ids is None
    assert "top_k_index" in {name for _, name in moe4.bins[1].scratch_slots}

    # _expert_scratch rejects a mismatched single_token vs batch size.
    with pytest.raises(ValueError, match="single_token"):
        gemma4_moe._expert_scratch(
            moe1.layout,
            torch.zeros((2, hidden), dtype=torch.bfloat16),
            torch.zeros((2, top_k), dtype=torch.int64),
            torch.ones((2, top_k), dtype=torch.float32),
            torch.tensor([2], dtype=torch.int32),
            single_token=True,
        )
    with pytest.raises(ValueError, match="single_token"):
        gemma4_moe._expert_scratch(
            moe4.layout,
            torch.zeros((1, hidden), dtype=torch.bfloat16),
            torch.zeros((1, top_k), dtype=torch.int64),
            torch.ones((1, top_k), dtype=torch.float32),
            torch.tensor([1], dtype=torch.int32),
            single_token=False,
        )


if __name__ == "__main__":
    from hyperflare_recipes.components.bf16_experts import _moe_bf16_stage2_kernel
    from hyperflare_recipes.recipes.gemma4.moe import BLOCK_M, _expert_scratch, _single_token_pairs

    top_k, width = 8, 16
    layout = {key: ((top_k, width), torch.bfloat16) for key in ("intermediate", "routed_out")}
    pairs = _single_token_pairs(top_k, "cpu")
    compiled = torch.compile(
        lambda l, x, i, w, c: _expert_scratch(l, x, i, w, c, single_token=True),
        backend="eager",
        fullgraph=True,
    )
    source = torch.arange(width, dtype=torch.bfloat16)[None]
    # Powers of two keep the weighted products exact under the interpreter's
    # truncating BF16 conversion as well as round-to-nearest on the device.
    weights = torch.exp2(-torch.arange(1, top_k + 1, dtype=torch.float32))[None]
    indices = torch.tensor([[127, 2, 5, 90, 8, 0, 44, 13]])
    # Triton's CPU interpreter runs tl.dot via NumPy, which treats bfloat16 payloads
    # as raw integers; float32 exact integers 0..128 isolate route mapping on CPU,
    # while test_gemma4_moe_cuda.py exercises real bfloat16 weights on SM120 CUDA.
    intermediate = torch.eye(width)[:top_k].contiguous()
    down = torch.arange(1, 129, dtype=torch.float32)[:, None, None] * torch.eye(width)
    for live in (1, 0, 1):
        count = torch.tensor([live], dtype=torch.int32)
        for bind in (lambda l, x, i, w, c: _expert_scratch(l, x, i, w, c, single_token=True), compiled):
            scratch = bind(layout, source, indices, weights, count)
            _moe_bf16_stage2_kernel[(top_k, 1)](
                intermediate, down, scratch["top_k_weights"], pairs,
                scratch["tile_expert_ids"], scratch["routed_out"],
                width, width, BLOCK_M, width, width,
            )
            expected = intermediate * ((indices[0] + 1) * weights[0] * live)[:, None]
            torch.testing.assert_close(scratch["routed_out"], expected.bfloat16(), rtol=0, atol=0)
        indices = indices.roll(1, dims=1)
