# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CUDA PTX, parity, and zero-alloc CUDAGraph tests for gated_norm evict_first."""

import os

import pytest
import torch
import torch.nn.functional as F

from hyperflare_recipes.components.gated_norm import PreparedGatedRMSNorm

pytestmark = pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1",
    reason="requires an explicitly assigned CUDA device",
)


def test_gated_rms_norm_evict_first_ptx_parity_and_cudagraph():
    from hyperflare_recipes.recipes.mistral5.wide_residual import allocate_mxfp8_activation

    device = torch.device("cuda", 0)
    torch.manual_seed(674)
    rows, heads, dim = 64, 32, 128
    hidden = torch.randn((rows, heads, dim), dtype=torch.bfloat16, device=device)
    gate = torch.randn((rows, heads, dim), dtype=torch.bfloat16, device=device)
    weight = torch.randn((dim,), dtype=torch.bfloat16, device=device)
    live = torch.tensor([rows - 4], dtype=torch.int32, device=device)

    # 1. BF16 path
    out_bf16 = torch.full_like(hidden, float("nan"))
    op_bf16 = PreparedGatedRMSNorm(hidden, gate, weight, out_bf16, live, eps=1e-6, activation="silu")
    op_bf16()
    torch.cuda.synchronize(device)
    assert op_bf16.compiled.n_spills == 0
    assert any("evict_first" in line and "ld.global" in line for line in op_bf16.compiled.asm["ptx"].splitlines())

    # FP32 reference check (including inactive tail rows zeroed)
    h_f = hidden.float()
    normed = h_f * torch.rsqrt(h_f.pow(2).mean(dim=-1, keepdim=True) + 1e-6) * weight.float()
    ref = (normed * F.silu(gate.float())).to(torch.bfloat16)
    ref[rows - 4:] = 0
    torch.testing.assert_close(out_bf16, ref, atol=2e-2, rtol=2e-2)
    assert torch.all(out_bf16[rows - 4:] == 0)

    expected_bf16 = out_bf16.clone()
    out_bf16.fill_(float("nan"))
    graph = torch.cuda.CUDAGraph()
    try:
        with torch.cuda.graph(graph):
            op_bf16()
        out_bf16.fill_(float("nan"))
        alloc_before = torch.cuda.memory_stats(device)["allocation.all.allocated"]
        graph.replay()
        torch.cuda.synchronize(device)
        alloc_after = torch.cuda.memory_stats(device)["allocation.all.allocated"]
        assert alloc_after == alloc_before
        assert torch.equal(out_bf16, expected_bf16)
    finally:
        graph.reset()

    # 2. Fused MXFP8 path
    mx = allocate_mxfp8_activation(rows, heads * dim, device)
    out_mx_bf16 = torch.full_like(hidden, float("nan"))
    op_mx = PreparedGatedRMSNorm(
        hidden, gate, weight, out_mx_bf16, live, eps=1e-6, activation="silu",
        encoded=mx.as_mxfp8_rows(),
    )
    op_mx()
    torch.cuda.synchronize(device)
    assert op_mx.compiled.n_spills == 0
    assert any("evict_first" in line and "ld.global" in line for line in op_mx.compiled.asm["ptx"].splitlines())
    assert torch.equal(out_mx_bf16, expected_bf16)
