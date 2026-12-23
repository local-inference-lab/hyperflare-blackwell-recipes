# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CUDA PTX, parity, and zero-alloc CUDAGraph tests for ergo_qk_norm_rope evict_first."""

import os

import pytest
import torch
import triton

from hyperflare_recipes.components import ergo_qk_norm_rope as eq

pytestmark = pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1",
    reason="requires an explicitly assigned CUDA device",
)


def test_ergo_qk_norm_rope_scatter_evict_first_ptx_parity_and_cudagraph():
    device = torch.device("cuda", 0)
    torch.manual_seed(672)
    tokens, q_heads, kv_heads, head_dim, page_size = 64, 32, 4, 128, 64
    num_pages = 2
    qkv = torch.randn((tokens, (q_heads + 2 * kv_heads) * head_dim), dtype=torch.bfloat16, device=device)
    qw = torch.randn((head_dim,), dtype=torch.float32, device=device)
    kw = torch.randn((head_dim,), dtype=torch.float32, device=device)
    positions = torch.arange(tokens, dtype=torch.int64, device=device)
    cos_sin = eq.precompute_ergo_cos_sin(256, head_dim, device=device)
    slots = torch.arange(tokens, dtype=torch.int64, device=device)
    slots[-1] = -1

    q_out = torch.full((tokens, q_heads, head_dim), float("nan"), dtype=torch.bfloat16, device=device)
    k_cache = torch.full((num_pages, page_size, kv_heads, head_dim), float("nan"), dtype=torch.bfloat16, device=device)
    v_cache = torch.full_like(k_cache, float("nan"))

    block_t = 16 if tokens >= 64 else 4
    grid = (triton.cdiv(tokens, block_t), q_heads + 2 * kv_heads)
    compiled = eq._ergo_qk_norm_rope_scatter_kernel[grid](
        qkv, qkv.stride(0), positions, qw, kw, cos_sin, cos_sin.stride(0),
        q_out, q_out.stride(0),
        k_cache, k_cache.stride(0), k_cache.stride(1), k_cache.stride(2),
        v_cache, v_cache.stride(0), v_cache.stride(1), v_cache.stride(2),
        slots, num_pages * page_size, tokens,
        eps=1e-6, NUM_Q_HEADS=q_heads, NUM_KV_HEADS=kv_heads, HEAD_DIM=head_dim,
        APPLY_ROPE=True, USE_INV_FREQ=False, CACHE_PAGE_SIZE=page_size, BLOCK_T=block_t,
        num_warps=4, enable_fp_fusion=False,
    )
    torch.cuda.synchronize(device)
    assert compiled.n_spills == 0
    assert any("evict_first" in line and "ld.global" in line for line in compiled.asm["ptx"].splitlines())

    q_ref, k_ref, v_ref = eq.ergo_qk_norm_rope(
        qkv, q_weight=qw, k_weight=kw, num_q_heads=q_heads, num_kv_heads=kv_heads,
        eps=1e-6, positions=positions, cos_sin_cache=cos_sin,
    )
    assert torch.equal(q_out, q_ref)
    assert torch.equal(k_cache[0, : tokens - 1], k_ref[: tokens - 1])
    assert torch.equal(v_cache[0, : tokens - 1], v_ref[: tokens - 1])
    assert torch.isnan(k_cache[0, tokens - 1]).all() and torch.isnan(v_cache[0, tokens - 1]).all()

    expected_q, expected_k, expected_v = q_out.clone(), k_cache[0, : tokens - 1].clone(), v_cache[0, : tokens - 1].clone()
    q_out.fill_(float("nan"))
    k_cache.fill_(float("nan"))
    v_cache.fill_(float("nan"))

    graph = torch.cuda.CUDAGraph()
    try:
        with torch.cuda.graph(graph):
            eq.ergo_qk_norm_rope(
                qkv, q_weight=qw, k_weight=kw, num_q_heads=q_heads, num_kv_heads=kv_heads,
                eps=1e-6, positions=positions, cos_sin_cache=cos_sin,
                q_out=q_out, k_cache=k_cache, v_cache=v_cache, cache_slots=slots,
            )
        q_out.fill_(float("nan"))
        k_cache.fill_(float("nan"))
        v_cache.fill_(float("nan"))
        alloc_before = torch.cuda.memory_stats(device)["allocation.all.allocated"]
        graph.replay()
        torch.cuda.synchronize(device)
        alloc_after = torch.cuda.memory_stats(device)["allocation.all.allocated"]
        assert alloc_after == alloc_before
        assert torch.equal(q_out, expected_q)
        assert torch.equal(k_cache[0, : tokens - 1], expected_k)
        assert torch.equal(v_cache[0, : tokens - 1], expected_v)
    finally:
        graph.reset()
