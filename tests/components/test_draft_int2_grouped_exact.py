# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Bitwise-exact equivalence tests for grouped two-bit routed draft kernels."""

import pytest
import torch

from hyperflare_recipes.components.draft_int2 import (
    Int2Experts,
    Int2Projection,
    PreparedInt2Experts,
    _routed_down_reduce,
    _routed_gate_up,
)


pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def _reference_call(x, experts, ids, weights, num_valid_tokens=None):
    count, hidden, packed = experts.down.values.shape
    intermediate = packed * 4
    ids_c, weights_c = ids.contiguous(), weights.contiguous()
    x_c = x.contiguous()
    gu, dn = experts.gate_up, experts.down
    mid = torch.empty((ids_c.numel(), intermediate), dtype=torch.float32, device=x_c.device)
    _routed_gate_up[(intermediate // 16, ids_c.numel())](
        x_c, gu.values, gu.groups, gu.steps, ids_c, num_valid_tokens, mid,
        count, ids_c.shape[1], intermediate, hidden, experts.limit, 16, 32, num_warps=4,
    )
    out = torch.empty((x_c.shape[0], hidden), dtype=torch.bfloat16, device=x_c.device)
    _routed_down_reduce[(hidden // 16, x_c.shape[0])](
        mid, dn.values, dn.groups, dn.steps, ids_c, weights_c, num_valid_tokens, out,
        count, ids_c.shape[1], hidden, intermediate, 16, 32, num_warps=4,
    )
    return out


def _make_experts(count, hidden, intermediate, seed=17):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    gu = Int2Projection(
        values=torch.randint(0, 256, (count, 2 * intermediate, hidden // 4), generator=gen, device="cuda", dtype=torch.uint8),
        groups=torch.randint(0, 256, (count, 2 * intermediate, hidden // 64), generator=gen, device="cuda", dtype=torch.uint8),
        steps=torch.randn((count, 2 * intermediate), generator=gen, device="cuda", dtype=torch.float32) * 0.05,
    )
    dn = Int2Projection(
        values=torch.randint(0, 256, (count, hidden, intermediate // 4), generator=gen, device="cuda", dtype=torch.uint8),
        groups=torch.randint(0, 256, (count, hidden, intermediate // 64), generator=gen, device="cuda", dtype=torch.uint8),
        steps=torch.randn((count, hidden), generator=gen, device="cuda", dtype=torch.float32) * 0.05,
    )
    return Int2Experts(gate_up=gu, down=dn, limit=7.0)


def _assert_bitwise_equal(actual: torch.Tensor, expected: torch.Tensor):
    assert actual.shape == expected.shape and actual.dtype == expected.dtype
    mismatches = int((actual.view(torch.uint16) != expected.view(torch.uint16)).sum().item())
    assert mismatches == 0, f"expected 0 bit mismatches, observed {mismatches}"


@pytest.mark.parametrize("intermediate", [2304, 1152])
@pytest.mark.parametrize("rows", [1, 4, 7, 14, 28, 56])
@pytest.mark.parametrize("weight_dtype", [torch.float32, torch.bfloat16])
def test_grouped_bitwise_exact_shapes_and_live_masks(intermediate, rows, weight_dtype):
    count, hidden, top_k = 16, 512, 3
    experts = _make_experts(count, hidden, intermediate, seed=100 + rows)
    gen = torch.Generator(device="cuda").manual_seed(200 + rows)
    x = torch.randn((rows, hidden), generator=gen, device="cuda", dtype=torch.bfloat16)
    ids = torch.randint(0, count, (rows, top_k), generator=gen, device="cuda", dtype=torch.int32)
    weights = torch.rand((rows, top_k), generator=gen, device="cuda", dtype=weight_dtype)
    prep = PreparedInt2Experts(x, experts, ids, weights, torch.empty_like(x))

    live_cases = [None, 0, 1, rows // 2, rows - 1, rows]
    for live_val in live_cases:
        live = None if live_val is None else torch.tensor(live_val, device="cuda", dtype=torch.int32)
        ref = _reference_call(x, experts, ids, weights, live)
        got = prep(x, ids, weights, num_valid_tokens=live)
        _assert_bitwise_equal(got, ref)


def test_grouped_bitwise_exact_edge_cases():
    count, hidden, intermediate, rows, top_k = 16, 512, 256, 12, 3
    experts = _make_experts(count, hidden, intermediate, seed=33)
    gen = torch.Generator(device="cuda").manual_seed(34)
    x = torch.randn((rows, hidden), generator=gen, device="cuda", dtype=torch.bfloat16)
    weights = torch.randn((rows, top_k), generator=gen, device="cuda", dtype=torch.float32)

    # Duplicate expert ids within a token, all-same expert across batch, and out-of-range ids.
    ids_cases = [
        torch.full((rows, top_k), 5, device="cuda", dtype=torch.int32),
        torch.tensor([[-1, 0, count], [count + 7, 1, 1], [1, 1, 1]] * 4, device="cuda", dtype=torch.int32),
        torch.full((rows, top_k), -1, device="cuda", dtype=torch.int32),
    ]
    prep = PreparedInt2Experts(x, experts, ids_cases[0], weights, torch.empty_like(x))
    for ids in ids_cases:
        _assert_bitwise_equal(prep(x, ids, weights), _reference_call(x, experts, ids, weights))

    # Zeros and signed zeros in activations, weights, steps, and group scales.
    neg_zero_x = torch.full_like(x, -0.0)
    neg_zero_w = torch.full_like(weights, -0.0)
    zero_experts = Int2Experts(
        gate_up=Int2Projection(experts.gate_up.values, torch.zeros_like(experts.gate_up.groups), torch.full_like(experts.gate_up.steps, -0.0)),
        down=Int2Projection(experts.down.values, torch.zeros_like(experts.down.groups), torch.full_like(experts.down.steps, -0.0)),
        limit=7.0,
    )
    ids = torch.randint(0, count, (rows, top_k), generator=gen, device="cuda", dtype=torch.int32)
    prep_z = PreparedInt2Experts(neg_zero_x, zero_experts, ids, neg_zero_w, torch.empty_like(x))
    _assert_bitwise_equal(prep_z(neg_zero_x, ids, neg_zero_w), _reference_call(neg_zero_x, zero_experts, ids, neg_zero_w))


def test_grouped_bitwise_exact_cuda_graph_capture_and_replay():
    count, hidden, intermediate, rows, top_k = 32, 512, 256, 28, 3
    experts = _make_experts(count, hidden, intermediate, seed=77)
    gen = torch.Generator(device="cuda").manual_seed(78)
    x = torch.randn((rows, hidden), generator=gen, device="cuda", dtype=torch.bfloat16)
    ids = torch.randint(0, count, (rows, top_k), generator=gen, device="cuda", dtype=torch.int32)
    weights = torch.rand((rows, top_k), generator=gen, device="cuda", dtype=torch.float32)
    live = torch.tensor(rows, device="cuda", dtype=torch.int32)
    prep = PreparedInt2Experts(x, experts, ids, weights, torch.empty_like(x))

    # Warm up Triton compilation outside graph capture.
    _ = prep(x, ids, weights, num_valid_tokens=live)
    torch.cuda.synchronize()

    out_buf = torch.empty_like(x)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out_buf.copy_(prep(x, ids, weights, num_valid_tokens=live))

    # Replay with completely different dynamic routes, activations, and live counts.
    for live_val, seed in ((rows, 81), (13, 82), (0, 83), (1, 84)):
        g2 = torch.Generator(device="cuda").manual_seed(seed)
        x.copy_(torch.randn((rows, hidden), generator=g2, device="cuda", dtype=torch.bfloat16))
        ids.copy_(torch.randint(-1, count + 2, (rows, top_k), generator=g2, device="cuda", dtype=torch.int32))
        weights.copy_(torch.rand((rows, top_k), generator=g2, device="cuda", dtype=torch.float32))
        live.fill_(live_val)
        graph.replay()
        torch.cuda.synchronize()
        _assert_bitwise_equal(out_buf, _reference_call(x, experts, ids, weights, live))


def test_fallback_above_512_routes():
    count, hidden, intermediate, rows, top_k = 16, 256, 256, 172, 3  # 516 routes > 512
    experts = _make_experts(count, hidden, intermediate, seed=91)
    gen = torch.Generator(device="cuda").manual_seed(92)
    x = torch.randn((rows, hidden), generator=gen, device="cuda", dtype=torch.bfloat16)
    ids = torch.randint(0, count, (rows, top_k), generator=gen, device="cuda", dtype=torch.int32)
    weights = torch.rand((rows, top_k), generator=gen, device="cuda", dtype=torch.float32)
    prep = PreparedInt2Experts(x, experts, ids, weights, torch.empty_like(x))
    _assert_bitwise_equal(prep(x, ids, weights), _reference_call(x, experts, ids, weights))
