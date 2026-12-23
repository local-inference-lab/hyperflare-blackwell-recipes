# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CUDA PTX, parity, and zero-alloc CUDAGraph tests for head_norm_rope evict_first."""

import os

import pytest
import torch

from hyperflare_recipes.components import head_norm_rope as hnr

pytestmark = pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1",
    reason="requires an explicitly assigned CUDA device",
)


def test_qk_head_norm_mrope_kv_write_evict_first_ptx_parity_and_cudagraph():
    device = torch.device("cuda", 0)
    torch.manual_seed(671)
    tokens, q_heads, kv_heads, head_dim, rot_dim, page_size = 64, 16, 2, 256, 64, 64
    num_pages = 2
    qkv = torch.randn((tokens, (q_heads * 2 + 2 * kv_heads) * head_dim), dtype=torch.bfloat16, device=device)
    qw = torch.randn((head_dim,), dtype=torch.bfloat16, device=device)
    kw = torch.randn((head_dim,), dtype=torch.bfloat16, device=device)
    positions = torch.arange(tokens, dtype=torch.int64, device=device).unsqueeze(1).expand(tokens, 3).contiguous()
    cos = torch.cos(torch.linspace(0.0, 1.0, 128 * (rot_dim // 2), device=device)).view(128, rot_dim // 2).to(torch.bfloat16)
    sin = torch.sin(torch.linspace(0.0, 1.0, 128 * (rot_dim // 2), device=device)).view(128, rot_dim // 2).to(torch.bfloat16)
    slots = torch.arange(tokens, dtype=torch.int64, device=device)
    slots[-1] = -1  # inactive slot must not write KV cache

    q_out = torch.full((tokens, q_heads, head_dim), float("nan"), dtype=torch.bfloat16, device=device)
    k_cache = torch.full((num_pages, page_size, kv_heads, head_dim), float("nan"), dtype=torch.bfloat16, device=device)
    v_cache = torch.full_like(k_cache, float("nan"))
    ks = torch.ones((1,), dtype=torch.float32, device=device)
    vs = torch.ones((1,), dtype=torch.float32, device=device)

    compiled = hnr._qk_head_norm_mrope_kv_write[(tokens * (q_heads + kv_heads),)](
        qkv, qw, kw, positions, cos, sin, slots,
        q_out, k_cache, v_cache, ks, vs,
        qkv.stride(0), positions.stride(0), cos.stride(0), sin.stride(0),
        k_cache.stride(0), k_cache.stride(1), k_cache.stride(2),
        v_cache.stride(0), v_cache.stride(1), v_cache.stride(2),
        num_pages * page_size, cos.shape[0],
        Q_HEADS=q_heads, KV_HEADS=kv_heads, HEAD_DIM=head_dim, ROTARY_DIM=rot_dim,
        MROPE_SECTION_0=11, MROPE_SECTION_1=11, PAGE_SIZE=page_size,
        EPS=1e-6, ZERO_CENTERED=True, KV_FP8=False, num_warps=4, enable_fp_fusion=False,
    )
    torch.cuda.synchronize(device)
    assert compiled.n_spills == 0
    assert any("evict_first" in line and "ld.global" in line for line in compiled.asm["ptx"].splitlines())

    # Compare against qk_head_norm_mrope reference and raw V slice.
    q_ref, k_ref = hnr.qk_head_norm_mrope(
        qkv, qw, kw, positions, cos, sin,
        q_heads=q_heads, kv_heads=kv_heads, eps=1e-6, head_dim=head_dim,
        rotary_dim=rot_dim, mrope_section=(11, 11, 10), zero_centered=True,
    )
    v_ref = qkv[:, (q_heads * 2 + kv_heads) * head_dim:].view(tokens, kv_heads, head_dim)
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
            hnr._qk_head_norm_mrope_kv_write[(tokens * (q_heads + kv_heads),)](
                qkv, qw, kw, positions, cos, sin, slots,
                q_out, k_cache, v_cache, ks, vs,
                qkv.stride(0), positions.stride(0), cos.stride(0), sin.stride(0),
                k_cache.stride(0), k_cache.stride(1), k_cache.stride(2),
                v_cache.stride(0), v_cache.stride(1), v_cache.stride(2),
                num_pages * page_size, cos.shape[0],
                Q_HEADS=q_heads, KV_HEADS=kv_heads, HEAD_DIM=head_dim, ROTARY_DIM=rot_dim,
                MROPE_SECTION_0=11, MROPE_SECTION_1=11, PAGE_SIZE=page_size,
                EPS=1e-6, ZERO_CENTERED=True, KV_FP8=False, num_warps=4, enable_fp_fusion=False,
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
