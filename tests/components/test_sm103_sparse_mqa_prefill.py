# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Correctness, MXFP8 quantization, and CUDA-graph tests for SM103 sparse MQA prefill."""

from __future__ import annotations

import math

import flashinfer
import pytest
import torch

from hyperflare_recipes.components.sm103_sparse_mqa_prefill import (
    FP8_MQA_ROW_BYTES,
    PreparedSm103SparseMqaPrefill,
    _swizzled_mxfp8_scale_shape,
)
from hyperflare_recipes.components.sparse_mqa_sm103 import PreparedFp8SparseMqa


def _require_sm103() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA device required")
    major, minor = torch.cuda.get_device_capability()
    if (major, minor) != (10, 3):
        pytest.skip(f"SM103 GPU required, found sm_{major}{minor}")


def _pack_fp8_ds_mla_kv(
    k: torch.Tensor,
    v: torch.Tensor,
    page_size: int = 64,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pack BF16 K/V ``[total_tokens, 256]`` into 528-byte paged ``fp8_ds_mla`` layout.

    Returns ``(kv_cache, k_dequant_fp32, v_dequant_fp32)``.
    """
    total_tokens, head_dim = k.shape
    assert head_dim == 256
    assert total_tokens % page_size == 0
    num_pages = total_tokens // page_size

    def _quant_half(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        xb = x.float().view(total_tokens, 2, 128)
        amax = xb.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12)
        scale = torch.pow(2.0, torch.ceil(torch.log2(amax / 448.0)))
        q = (xb / scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
        dq = (q.float() * scale).view(total_tokens, 256)
        return q, scale.squeeze(-1), dq

    kq, ks, k_dq = _quant_half(k)
    vq, vs, v_dq = _quant_half(v)

    kv_cache = torch.empty((num_pages, page_size, FP8_MQA_ROW_BYTES), device=k.device, dtype=torch.uint8)
    flat = kv_cache.view(total_tokens, FP8_MQA_ROW_BYTES)
    flat[:, 0:256] = kq.view(total_tokens, 256).view(torch.uint8)
    flat[:, 256:512] = vq.view(total_tokens, 256).view(torch.uint8)
    flat[:, 512:528] = torch.cat([ks, vs], dim=-1).contiguous().view(torch.uint8)
    return kv_cache, k_dq, v_dq


def _fp32_sparse_mqa_reference(
    query: torch.Tensor,
    k_dq: torch.Tensor,
    v_dq: torch.Tensor,
    selected: torch.Tensor,
    block_table: torch.Tensor,
    requests: torch.Tensor,
    positions: torch.Tensor,
    page_size: int = 64,
) -> torch.Tensor:
    """Exact FP32 reference over dequantized ``fp8_ds_mla`` K/V tokens."""
    rows, q_heads, head_dim = query.shape
    table_width = block_table.shape[1]
    scale = 1.0 / math.sqrt(head_dim)
    out = torch.zeros((rows, q_heads, head_dim), device=query.device, dtype=torch.float32)

    for r in range(rows):
        req = int(requests[r].item())
        if req < 0:
            continue
        q_pos = int(positions[r].item())
        idx = selected[r]
        in_range = (idx >= 0) & (idx <= q_pos)
        lp = torch.div(idx.clamp(min=0), page_size, rounding_mode="floor")
        in_table = lp < table_width
        safe_lp = lp.clamp(max=max(table_width - 1, 0))
        pages = block_table[req, safe_lp]
        valid = in_range & in_table & (pages >= 0)
        if not valid.any():
            continue
        offs = idx.clamp(min=0) - lp * page_size
        phys = (pages.clamp(min=0) * page_size + offs).long()
        kr = k_dq[phys]
        vr = v_dq[phys]
        scores = (query[r].float() @ kr.T) * scale
        scores = scores.masked_fill(~valid.unsqueeze(0), -float("inf"))
        probs = torch.softmax(scores, dim=-1)
        out[r] = probs @ vr
    return out


def _make_sparse_mqa_case(
    *,
    rows: int,
    q_heads: int,
    topk: int,
    pos_start: int,
    page_size: int = 64,
    q_scale: float = 1.0,
    outlier: bool = False,
    seed: int = 123,
    unsorted: bool = True,
    add_padding_rows: bool = False,
    add_invalid_tokens: bool = False,
):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    max_pos = pos_start + rows + 64
    num_pages = (max_pos + page_size - 1) // page_size + 4
    total_tokens = num_pages * page_size

    k = torch.randn((total_tokens, 256), generator=gen, device="cuda", dtype=torch.bfloat16) * 0.5
    v = torch.randn((total_tokens, 256), generator=gen, device="cuda", dtype=torch.bfloat16) * 0.5
    if outlier:
        k[:, :8] *= 15.0
        v[:, :8] *= 12.0
    kv_cache, k_dq, v_dq = _pack_fp8_ds_mla_kv(k, v, page_size=page_size)

    query = torch.randn((rows, q_heads, 256), generator=gen, device="cuda", dtype=torch.bfloat16) * q_scale
    positions = torch.arange(pos_start, pos_start + rows, device="cuda", dtype=torch.int32)
    requests = torch.zeros((rows,), device="cuda", dtype=torch.int32)
    # Permute pages in block_table to validate non-identity page mapping.
    perm = torch.randperm(num_pages, generator=gen, device="cuda", dtype=torch.int32)
    block_table = perm.unsqueeze(0).contiguous()

    if pos_start == 0:
        selected = torch.randint(0, max(max_pos, 1), (rows, topk), generator=gen, device="cuda", dtype=torch.int32)
        idx_grid = torch.arange(topk, device="cuda", dtype=torch.int32).unsqueeze(0)
        dense_mask = (positions < topk).unsqueeze(1)
        dense_sel = torch.where(idx_grid <= positions.unsqueeze(1), idx_grid, torch.full_like(idx_grid, -1))
        selected = torch.where(dense_mask, dense_sel, selected % (positions.unsqueeze(1) + 1))
    else:
        selected = torch.randint(0, pos_start, (rows, topk), generator=gen, device="cuda", dtype=torch.int32)
        if not unsorted:
            selected = torch.sort(selected, dim=-1).values

    if add_invalid_tokens:
        # Inject -1 padding, future causal positions (idx > pos), and an unmapped page.
        selected[:, 0::17] = -1
        selected[:, 3::29] = positions.unsqueeze(1) + 5
        if num_pages > 2:
            block_table[0, num_pages - 1] = -1
        if rows >= 4:
            # Make one active row have zero valid selected keys.
            selected[2, :] = -1

    if add_padding_rows and rows >= 6:
        requests[1] = -1
        requests[-1] = -1

    return query, kv_cache, selected, block_table, requests, positions, k_dq, v_dq


@pytest.mark.parametrize(
    "rows,q_heads,topk,pos_start,q_scale,outlier",
    [
        (256, 32, 2048, 4096, 1.0, False),
        (256, 32, 2048, 4096, 4.0, False),
        (256, 32, 2048, 4096, 1.0, True),
        (256, 32, 2048, 0, 1.0, False),
        (255, 16, 2048, 0, 1.0, False),
        (160, 24, 300, 512, 1.0, False),
        (140, 12, 100, 256, 1.0, False),
        (16, 32, 2048, 4096, 1.0, False),
        (4, 16, 2048, 0, 1.0, False),
        (1, 32, 512, 1024, 1.0, False),
    ],
)
def test_sm103_sparse_mqa_prefill_parity(
    rows: int,
    q_heads: int,
    topk: int,
    pos_start: int,
    q_scale: float,
    outlier: bool,
) -> None:
    _require_sm103()
    query, kv_cache, selected, block_table, requests, positions, k_dq, v_dq = _make_sparse_mqa_case(
        rows=rows,
        q_heads=q_heads,
        topk=topk,
        pos_start=pos_start,
        q_scale=q_scale,
        outlier=outlier,
    )

    out_sm103 = torch.empty_like(query)
    op = PreparedSm103SparseMqaPrefill(query, kv_cache, selected, block_table, requests, positions, out_sm103)
    if rows > 128:
        assert op.workspace_bytes == 0
    op()
    torch.cuda.synchronize()

    ref_fp32 = _fp32_sparse_mqa_reference(query, k_dq, v_dq, selected, block_table, requests, positions)
    diff_fp32 = (out_sm103.float() - ref_fp32).abs()
    cos_fp32 = torch.nn.functional.cosine_similarity(
        out_sm103.float().flatten(1), ref_fp32.flatten(1), dim=-1
    ).min().item()

    max_tol = 2.5e-2 if outlier else 1.0e-2
    assert diff_fp32.max().item() <= max_tol, f"max_abs={diff_fp32.max().item()}"
    assert diff_fp32.mean().item() <= 1.0e-3, f"mean_abs={diff_fp32.mean().item()}"
    assert cos_fp32 >= 0.9999, f"min_cos={cos_fp32}"

    if q_heads in (16, 32) and topk == 2048:
        out_triton = torch.empty_like(query)
        tri_op = PreparedFp8SparseMqa(query, kv_cache, selected, block_table, requests, positions, out_triton)
        tri_op()
        torch.cuda.synchronize()
        cos_tri = torch.nn.functional.cosine_similarity(
            out_sm103.float().flatten(1), out_triton.float().flatten(1), dim=-1
        ).min().item()
        assert cos_tri >= 0.9998, f"min_cos vs Triton={cos_tri}"


@pytest.mark.parametrize("rows,q_heads,page_size", [(160, 32, 64), (140, 16, 32), (16, 32, 64)])
def test_sm103_sparse_mqa_masking_padding_and_non64_pages(rows: int, q_heads: int, page_size: int) -> None:
    _require_sm103()
    query, kv_cache, selected, block_table, requests, positions, k_dq, v_dq = _make_sparse_mqa_case(
        rows=rows,
        q_heads=q_heads,
        topk=300,
        pos_start=512,
        page_size=page_size,
        add_padding_rows=True,
        add_invalid_tokens=True,
        seed=777,
    )

    out_sm103 = torch.full_like(query, float("nan"))
    op = PreparedSm103SparseMqaPrefill(query, kv_cache, selected, block_table, requests, positions, out_sm103)
    op()
    torch.cuda.synchronize()

    ref_fp32 = _fp32_sparse_mqa_reference(
        query, k_dq, v_dq, selected, block_table, requests, positions, page_size=page_size
    )
    assert torch.isfinite(out_sm103).all()
    # Padding requests and zero-valid-key rows must produce exact zeros.
    assert torch.equal(out_sm103[1], torch.zeros_like(out_sm103[1]))
    assert torch.equal(out_sm103[-1], torch.zeros_like(out_sm103[-1]))
    assert torch.equal(out_sm103[2], torch.zeros_like(out_sm103[2]))

    diff = (out_sm103.float() - ref_fp32).abs()
    assert diff.max().item() <= 1.0e-2
    assert diff.mean().item() <= 1.0e-3


@pytest.mark.parametrize(
    "rows,q_heads,pos_start",
    [
        (256, 16, 4096),
        (255, 16, 0),
        (160, 32, 1024),
        (16, 16, 4096),
    ],
)
def test_sm103_sparse_mqa_fused_mxfp8_exact_parity(rows: int, q_heads: int, pos_start: int) -> None:
    _require_sm103()
    query, kv_cache, selected, block_table, requests, positions, _, _ = _make_sparse_mqa_case(
        rows=rows,
        q_heads=q_heads,
        topk=2048,
        pos_start=pos_start,
        add_padding_rows=True,
        add_invalid_tokens=True,
        seed=99,
    )

    out_bf16 = torch.empty_like(query)
    pr, sc = _swizzled_mxfp8_scale_shape(rows, q_heads * 256)
    out_fp8 = torch.empty((rows, q_heads * 256), device="cuda", dtype=torch.float8_e4m3fn)
    out_sf = torch.full((pr, sc), 0x5A, device="cuda", dtype=torch.uint8)

    op = PreparedSm103SparseMqaPrefill(
        query,
        kv_cache,
        selected,
        block_table,
        requests,
        positions,
        out_bf16,
        out_fp8=out_fp8,
        out_sf=out_sf,
    )
    op()
    torch.cuda.synchronize()

    ref_fp8, ref_sf = flashinfer.mxfp8_quantize(out_bf16.view(rows, q_heads * 256), is_sf_swizzled_layout=True)
    assert torch.equal(out_fp8.view(torch.uint8), ref_fp8.view(torch.uint8))
    assert torch.equal(out_sf.view(-1), ref_sf.view(-1))


@pytest.mark.parametrize("quantize_out", [False, True])
def test_sm103_sparse_mqa_cuda_graph_capture_and_replay(quantize_out: bool) -> None:
    _require_sm103()
    rows, q_heads, topk = 255, 16, 2048
    query, kv_cache, selected, block_table, requests, positions, _, _ = _make_sparse_mqa_case(
        rows=rows, q_heads=q_heads, topk=topk, pos_start=2048, seed=11
    )
    out_graph = torch.empty_like(query)
    out_eager = torch.empty_like(query)
    out_fp8_g = out_sf_g = out_fp8_e = out_sf_e = None
    if quantize_out:
        pr, sc = _swizzled_mxfp8_scale_shape(rows, q_heads * 256)
        out_fp8_g = torch.empty((rows, q_heads * 256), device="cuda", dtype=torch.float8_e4m3fn)
        out_sf_g = torch.full((pr, sc), 33, device="cuda", dtype=torch.uint8)
        out_fp8_e = torch.empty_like(out_fp8_g)
        out_sf_e = torch.full_like(out_sf_g, 33)

    graph_op = PreparedSm103SparseMqaPrefill(
        query, kv_cache, selected, block_table, requests, positions, out_graph,
        out_fp8=out_fp8_g, out_sf=out_sf_g,
    )
    eager_op = PreparedSm103SparseMqaPrefill(
        query, kv_cache, selected, block_table, requests, positions, out_eager,
        out_fp8=out_fp8_e, out_sf=out_sf_e,
    )

    # Warmup outside capture.
    graph_op()
    torch.cuda.synchronize()
    mem_before = torch.cuda.memory_allocated()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        graph_op()
    torch.cuda.synchronize()
    assert torch.cuda.memory_allocated() == mem_before

    # Mutate dynamic inputs in-place and replay.
    query.mul_(0.75)
    positions.sub_(64)
    selected.copy_(torch.randint(0, 1024, selected.shape, device="cuda", dtype=torch.int32))
    requests[0] = -1

    graph.replay()
    eager_op()
    torch.cuda.synchronize()
    assert torch.cuda.memory_allocated() == mem_before

    assert torch.equal(out_graph, out_eager)
    if quantize_out:
        assert torch.equal(out_fp8_g.view(torch.uint8), out_fp8_e.view(torch.uint8))
        assert torch.equal(out_sf_g, out_sf_e)


def test_sm103_sparse_mqa_input_validation() -> None:
    _require_sm103()
    query, kv_cache, selected, block_table, requests, positions, _, _ = _make_sparse_mqa_case(
        rows=132, q_heads=16, topk=64, pos_start=128
    )
    out = torch.empty_like(query)
    out_fp8 = torch.empty((132, 16 * 256), device="cuda", dtype=torch.float8_e4m3fn)

    with pytest.raises(ValueError, match="both be provided"):
        PreparedSm103SparseMqaPrefill(query, kv_cache, selected, block_table, requests, positions, out, out_fp8=out_fp8)

    with pytest.raises(ValueError, match="Supported q_heads"):
        bad_q = torch.empty((132, 64, 256), device="cuda", dtype=torch.bfloat16)
        PreparedSm103SparseMqaPrefill(bad_q, kv_cache, selected, block_table, requests, positions, torch.empty_like(bad_q))
