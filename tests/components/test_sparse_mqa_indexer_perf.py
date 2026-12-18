# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CUDA correctness, MXFP8 fusion, and CUDA-graph tests for SM103 sparse MQA and DSA indexer."""

from __future__ import annotations

import math

import pytest
import torch

from hyperflare_recipes.components.sparse_mqa_sm103 import (
    FP8_MQA_ROW_BYTES,
    INDEX_RECORD_BYTES,
    PreparedFp8MqaAndIndexerPrep,
    PreparedFp8MqaKvWrite,
    PreparedFp8SparseMqa,
    Sm103NemochonkIndexer,
    _swizzled_mxfp8_scale_shape,
)


def _require_sm103() -> torch.device:
    if not torch.cuda.is_available():
        pytest.skip("CUDA device required")
    major, minor = torch.cuda.get_device_capability(0)
    if (major, minor) != (10, 3):
        pytest.skip(f"SM103 required, found SM{major}{minor}")
    return torch.device("cuda:0")


def _make_planar_index_cache(
    num_tokens: int, page_size: int, device: torch.device, *, zero: bool = False
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Create a planar 132 B/token index cache along with dequantized FP32 reference keys."""
    num_pages = (num_tokens + page_size - 1) // page_size
    kv_fused = torch.zeros(
        (num_pages, page_size * INDEX_RECORD_BYTES), dtype=torch.uint8, device=device
    )
    if zero:
        k_eff = torch.zeros((num_pages * page_size, 128), dtype=torch.float32, device=device)
        return kv_fused, k_eff, torch.arange(num_pages, dtype=torch.int32, device=device)

    total = num_pages * page_size
    k_fp8 = (
        torch.randn(total, 128, dtype=torch.float32, device=device)
        .clamp(-448.0, 448.0)
        .to(torch.float8_e4m3fn)
    )
    # Power-of-two per-token scales matching _indexer_qk_quant_write_kernel invariants.
    exps = torch.randint(-4, 2, (total,), device=device)
    k_scales = torch.pow(2.0, exps.float())
    kv_fused[:, : page_size * 128].copy_(k_fp8.view(torch.uint8).view(num_pages, page_size * 128))
    kv_fused[:, page_size * 128 :].copy_(
        k_scales.view(torch.uint8).view(num_pages, page_size * 4)
    )
    k_eff = k_fp8.float() * k_scales[:, None]
    return kv_fused, k_eff, torch.arange(num_pages, dtype=torch.int32, device=device)


def _dequant_mqa_kv(kv_cache: torch.Tensor, total_tokens: int) -> tuple[torch.Tensor, torch.Tensor]:
    rows_u8 = kv_cache.view(-1, FP8_MQA_ROW_BYTES)[:total_tokens]
    k_fp8 = rows_u8[:, :256].view(torch.float8_e4m3fn).float()
    v_fp8 = rows_u8[:, 256:512].view(torch.float8_e4m3fn).float()
    sc = rows_u8[:, 512:528].contiguous().view(torch.float32)
    k_dq = torch.cat([k_fp8[:, :128] * sc[:, 0:1], k_fp8[:, 128:] * sc[:, 1:2]], dim=-1)
    v_dq = torch.cat([v_fp8[:, :128] * sc[:, 2:3], v_fp8[:, 128:] * sc[:, 3:4]], dim=-1)
    return k_dq, v_dq


def _ref_layer_norm_bf16(
    x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor, eps: float
) -> torch.Tensor:
    xf = x.float()
    mean = xf.mean(dim=-1, keepdim=True)
    var = ((xf - mean) ** 2).mean(dim=-1, keepdim=True)
    return ((xf - mean) * torch.rsqrt(var + eps) * weight.float() + bias.float()).to(x.dtype)


@pytest.mark.parametrize("n_heads", [4, 8])
def test_prefill_indexer_exactness_and_dynamic_seq_len_cuda_graph(n_heads: int) -> None:
    """Verify prefill Sm103NemochonkIndexer across 2K, 8K, 64K, and >64K under one CUDA graph."""
    device = _require_sm103()
    torch.manual_seed(17 + n_heads)

    page_size = 64
    T = 8192
    # Allocate 131,072 cached keys (~17 MB) while declaring max_seq_len=1,048,576 to exercise
    # the full 64 MiB logits_scratch window + >64K long-context path inside one CUDA graph.
    alloc_keys = 131072
    max_seq_len = 1_048_576
    alloc_pages = alloc_keys // page_size
    table_pages = max_seq_len // page_size

    kv_fused, _, _ = _make_planar_index_cache(alloc_keys, page_size, device)
    bt = torch.arange(table_pages, dtype=torch.int32, device=device) % alloc_pages
    bt = bt.unsqueeze(0).contiguous()
    logits_scratch = torch.empty((16, max_seq_len), dtype=torch.float32, device=device)

    q = torch.randn(T, n_heads, 128, dtype=torch.bfloat16, device=device)
    w = torch.randn(T, n_heads, dtype=torch.bfloat16, device=device)
    k = torch.randn(T, 128, dtype=torch.bfloat16, device=device)
    # Keep slot_mapping masked so we compare against the untouched kv_fused reference keys.
    slots = torch.full((T,), -1, dtype=torch.int32, device=device)
    seq_lens = torch.tensor([8192], dtype=torch.int32, device=device)
    pos = torch.arange(T, dtype=torch.int32, device=device)
    req = torch.zeros(T, dtype=torch.int32, device=device)
    out_idx = torch.empty((T, 2048), dtype=torch.int32, device=device)

    idxer = Sm103NemochonkIndexer(
        q,
        w,
        k,
        kv_fused,
        slots,
        bt,
        seq_lens,
        out_idx,
        next_n=T,
        max_seq_len=max_seq_len,
        page_size=page_size,
        positions=pos,
        requests=req,
        logits_scratch=logits_scratch,
    )

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        idxer()

    pages_u8 = kv_fused.view(alloc_pages, page_size * INDEX_RECORD_BYTES)
    k_fp8_all = pages_u8[:, : page_size * 128].reshape(-1, 128).view(torch.float8_e4m3fn).float()
    k_sc_all = pages_u8[:, page_size * 128 :].contiguous().view(torch.float32).reshape(-1)
    k_eff = k_fp8_all * k_sc_all[:, None]

    for sl in (2048, 8192, 65536, 131072):
        seq_lens.fill_(sl)
        if sl == 2048:
            pos[:2048].copy_(torch.arange(2048, dtype=torch.int32, device=device))
            pos[2048:].fill_(-1)
            req[:2048].zero_()
            req[2048:].fill_(-1)
        else:
            pos.copy_(torch.arange(sl - T, sl, dtype=torch.int32, device=device))
            req.zero_()

        out_idx.fill_(-99)
        mem_before = torch.cuda.memory_allocated(device)
        graph.replay()
        torch.cuda.synchronize()
        assert torch.cuda.memory_allocated(device) == mem_before

        if sl == 2048:
            # All active rows satisfy pos < 2048 (identity prefix); padded rows are all -1.
            for r in (0, 1, 511, 2047):
                assert torch.equal(out_idx[r, : r + 1], torch.arange(r + 1, dtype=torch.int32, device=device))
                assert (out_idx[r, r + 1 :] == -1).all()
            assert (out_idx[2048:] == -1).all()
        else:
            sample_rows = (0, 2047, 2048, 4096, 8191) if sl == 8192 else (0, 1024, 4096, 8191)
            for r in sample_rows:
                vis = int(pos[r].item()) + 1
                if vis <= 2048:
                    assert torch.equal(out_idx[r, :vis], torch.arange(vis, dtype=torch.int32, device=device))
                    assert (out_idx[r, vis:] == -1).all()
                else:
                    qr = idxer.q_fp8[r, :n_heads].float()
                    wr = idxer.weights_fp32[r, :n_heads].float()
                    ref_logits = (wr[:, None] * torch.relu(qr @ k_eff[:vis].T)).sum(dim=0)
                    sel_r = out_idx[r]
                    assert (sel_r >= 0).all() and (sel_r < vis).all()
                    assert sel_r.unique().numel() == 2048
                    ref_sum = torch.topk(ref_logits, 2048).values.sum().item()
                    got_sum = ref_logits[sel_r.long()].sum().item()
                    assert abs(ref_sum - got_sum) < 2e-2, f"H={n_heads} sl={sl} row={r}: {ref_sum} vs {got_sum}"


@pytest.mark.parametrize("n_heads", [4, 8])
@pytest.mark.parametrize("next_n", [1, 4])
def test_decode_indexer_long_context_and_ties_cuda_graph(n_heads: int, next_n: int) -> None:
    """Verify decode Sm103NemochonkIndexer across 512..1M (random + all-zero ties + padded rows)."""
    device = _require_sm103()
    torch.manual_seed(31 + n_heads + next_n)

    page_size = 64
    max_seq_len = 1_048_576
    num_pages = max_seq_len // page_size
    kv_rand, k_eff_rand, bt_1d = _make_planar_index_cache(max_seq_len, page_size, device, zero=False)
    bt = bt_1d.unsqueeze(0).contiguous()
    logits_scratch = torch.empty((16, max_seq_len), dtype=torch.float32, device=device)

    q = torch.randn(next_n, n_heads, 128, dtype=torch.bfloat16, device=device)
    w = torch.randn(next_n, n_heads, dtype=torch.bfloat16, device=device)
    k = torch.randn(next_n, 128, dtype=torch.bfloat16, device=device)
    slots = torch.full((next_n,), -1, dtype=torch.int32, device=device)
    seq_lens = torch.tensor([4096], dtype=torch.int32, device=device)
    pos = torch.arange(4096 - next_n, 4096, dtype=torch.int32, device=device)
    req = torch.zeros(next_n, dtype=torch.int32, device=device)
    out_idx = torch.empty((next_n, 2048), dtype=torch.int32, device=device)

    idxer = Sm103NemochonkIndexer(
        q,
        w,
        k,
        kv_rand,
        slots,
        bt,
        seq_lens,
        out_idx,
        next_n=next_n,
        max_seq_len=max_seq_len,
        page_size=page_size,
        positions=pos,
        requests=req,
        logits_scratch=logits_scratch,
    )
    # Never select software-barrier "radix" (can deadlock under side-stream overlap).
    assert idxer._decode_topk_backend in ("sm103_cluster_radix", "radix_filter")
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        idxer()

    for sl in (512, 4096, 65536, 262144, 1_048_576):
        seq_lens.fill_(sl)
        pos.copy_(torch.arange(sl - next_n, sl, dtype=torch.int32, device=device))
        req.zero_()
        if next_n == 4 and sl == 65536:
            # Verify padded speculative row (request < 0) produces all -1.
            req[3] = -1
        out_idx.fill_(-99)
        mem_before = torch.cuda.memory_allocated(device)
        graph.replay()
        torch.cuda.synchronize()
        assert torch.cuda.memory_allocated(device) == mem_before

        for r in range(next_n):
            if req[r].item() < 0:
                assert (out_idx[r] == -1).all()
                continue
            vis = int(pos[r].item()) + 1
            if vis <= 2048:
                got_valid = out_idx[r, :vis].sort().values
                assert torch.equal(got_valid, torch.arange(vis, dtype=torch.int32, device=device))
                assert (out_idx[r, vis:] == -1).all()
            else:
                sel_r = out_idx[r]
                assert (sel_r >= 0).all() and (sel_r < vis).all()
                assert sel_r.unique().numel() == 2048
                # Exact top-k match against computed logits (and verify logits vs FP32 ref on subset)
                row_logits = idxer.logits[r, :vis]
                ref_sum = torch.topk(row_logits, 2048).values.sum().item()
                got_sum = row_logits[sel_r.long()].sum().item()
                assert abs(ref_sum - got_sum) < 1e-2
                if sl <= 65536:
                    qr = idxer.q_fp8[r, :n_heads].float()
                    wr = idxer.weights_fp32[r, :n_heads].float()
                    ref_l = (wr[:, None] * torch.relu(qr @ k_eff_rand[:vis].T)).sum(dim=0)
                    assert (row_logits - ref_l).abs().max().item() < 1e-3

    # Verify all-zero KV cache (exact 1M-way tie) returns 2048 unique valid indices with zero hang.
    kv_rand.zero_()
    seq_lens.fill_(1_048_576)
    pos.copy_(torch.arange(1_048_576 - next_n, 1_048_576, dtype=torch.int32, device=device))
    req.zero_()
    out_idx.fill_(-99)
    graph.replay()
    torch.cuda.synchronize()
    for r in range(next_n):
        assert (out_idx[r] >= 0).all() and (out_idx[r] < int(pos[r].item()) + 1).all()
        assert out_idx[r].unique().numel() == 2048


@pytest.mark.parametrize("q_heads", [16, 32])
@pytest.mark.parametrize("rows", [1, 4, 160, 8192])
def test_sparse_mqa_dense_prefix_sparse_and_fused_mxfp8(q_heads: int, rows: int) -> None:
    """Verify PreparedFp8SparseMqa BF16 output and fused Blackwell swizzled MXFP8 output."""
    import flashinfer

    device = _require_sm103()
    torch.manual_seed(43 + q_heads + rows)

    page_size = 64
    total_tokens = max(4096, rows)
    num_pages = total_tokens // page_size + 2
    kv_cache = torch.zeros((num_pages, page_size, FP8_MQA_ROW_BYTES), dtype=torch.uint8, device=device)
    k_in = torch.randn(total_tokens, 256, dtype=torch.bfloat16, device=device)
    v_in = torch.randn(total_tokens, 256, dtype=torch.bfloat16, device=device)
    PreparedFp8MqaKvWrite(k_in, v_in, kv_cache, torch.arange(total_tokens, dtype=torch.int32, device=device))()
    k_dq, v_dq = _dequant_mqa_kv(kv_cache, total_tokens)

    block_table = torch.arange(num_pages, dtype=torch.int32, device=device).unsqueeze(0).repeat(2, 1).contiguous()
    q = torch.randn(rows, q_heads, 256, dtype=torch.bfloat16, device=device)
    pos = torch.arange(rows, dtype=torch.int32, device=device) if rows > 128 else torch.full((rows,), total_tokens - 1, dtype=torch.int32, device=device)
    req = torch.zeros(rows, dtype=torch.int32, device=device)
    if rows >= 4:
        req[-1] = -1  # Padded inactive row

    sel = torch.randint(0, total_tokens, (rows, 2048), dtype=torch.int32, device=device)
    if rows > 128:
        # Exercise dense causal prefix fast-path on first min(rows, 2048) tokens (except padded tail)
        n_dense = min(rows - 1, 2048)
        ar = torch.arange(2048, dtype=torch.int32, device=device).unsqueeze(0)
        sel[:n_dense] = torch.where(ar <= pos[:n_dense, None], ar, -1)
    else:
        sel[:, -32:] = -1

    out = torch.empty_like(q)
    out_fp8 = torch.empty((rows, q_heads * 256), dtype=torch.float8_e4m3fn, device=device)
    sf_shape = _swizzled_mxfp8_scale_shape(rows, q_heads * 256)
    out_sf = torch.full(sf_shape, 0xAA, dtype=torch.uint8, device=device)

    attn = PreparedFp8SparseMqa(
        q,
        kv_cache,
        sel,
        block_table,
        req,
        pos,
        out,
        out_fp8=out_fp8,
        out_sf=out_sf,
    )
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        attn()
    out.zero_()
    out_fp8.zero_()
    out_sf.fill_(0x55)
    torch.cuda.synchronize()
    mem_before = torch.cuda.memory_allocated(device)
    graph.replay()
    torch.cuda.synchronize()
    assert torch.cuda.memory_allocated(device) == mem_before

    # Check BF16 accuracy against FP32 reference across dense prefix, sparse, and padded rows.
    check_rows = [0]
    if rows > 128:
        check_rows.extend([127, min(rows - 2, 2047)])
        if rows > 2048:
            check_rows.extend([2048, rows - 2])
    elif rows > 1:
        check_rows.append(rows - 2)
    min_cos = 0.9995 if rows <= 128 else 0.998
    for r in check_rows:
        idx = sel[r]
        valid_idx = idx[(idx >= 0) & (idx <= pos[r])].long()
        probs = torch.softmax((q[r].float() @ k_dq[valid_idx].T) / math.sqrt(256), dim=-1)
        ref = (probs @ v_dq[valid_idx]).to(torch.bfloat16)
        cos = torch.nn.functional.cosine_similarity(out[r].float().flatten(), ref.float().flatten(), dim=0).item()
        assert cos > min_cos, f"q_heads={q_heads} rows={rows} row={r}: cos={cos}"
    if rows >= 4:
        assert (out[-1] == 0).all()

    # Verify fused MXFP8 output matches flashinfer.mxfp8_quantize bit-for-bit (including swizzled padding rows).
    ref_fp8, ref_sf = flashinfer.mxfp8_quantize(out.view(rows, q_heads * 256), is_sf_swizzled_layout=True)
    assert torch.equal(out_fp8.view(torch.uint8), ref_fp8.view(torch.uint8))
    assert torch.equal(out_sf.view(-1), ref_sf.view(torch.uint8).view(-1))


@pytest.mark.parametrize("n_heads", [4, 8])
@pytest.mark.parametrize("rows", [4, 512])
def test_fused_mqa_and_indexer_prep_matches_three_kernel_baseline(n_heads: int, rows: int) -> None:
    """Verify PreparedFp8MqaAndIndexerPrep matches kv_write + k_ln + indexer prep bit-for-bit."""
    device = _require_sm103()
    torch.manual_seed(77 + n_heads + rows)

    page_size = 64
    num_pages = 32
    max_seq_len = num_pages * page_size
    eps = 1e-6

    mqa_k = torch.randn(rows, 256, dtype=torch.bfloat16, device=device)
    mqa_v = torch.randn(rows, 256, dtype=torch.bfloat16, device=device)
    idx_k_raw = torch.randn(rows, 128, dtype=torch.bfloat16, device=device)
    k_norm_w = torch.randn(128, dtype=torch.bfloat16, device=device)
    k_norm_b = torch.randn(128, dtype=torch.bfloat16, device=device)
    idx_q = torch.randn(rows, n_heads, 128, dtype=torch.bfloat16, device=device)
    idx_w = torch.randn(rows, n_heads, dtype=torch.bfloat16, device=device)

    slots = torch.arange(rows, dtype=torch.int32, device=device)
    slots[-1] = -1  # Masked slot must leave cache untouched
    pos = torch.arange(rows, dtype=torch.int32, device=device)
    req = torch.zeros(rows, dtype=torch.int32, device=device)
    req[-1] = -1  # Masked request must produce row_length == 0
    seq_lens = torch.tensor([rows], dtype=torch.int32, device=device)
    bt = torch.arange(num_pages, dtype=torch.int32, device=device).unsqueeze(0).contiguous()

    # Baseline 3-step outputs
    kv_ref = torch.zeros((num_pages, page_size, FP8_MQA_ROW_BYTES), dtype=torch.uint8, device=device)
    idx_kv_ref = torch.zeros((num_pages, page_size * INDEX_RECORD_BYTES), dtype=torch.uint8, device=device)
    PreparedFp8MqaKvWrite(mqa_k, mqa_v, kv_ref, slots)()
    idx_k_norm = _ref_layer_norm_bf16(idx_k_raw, k_norm_w, k_norm_b, eps)
    out_idx_ref = torch.empty((rows, 2048), dtype=torch.int32, device=device)
    ref_indexer = Sm103NemochonkIndexer(
        idx_q,
        idx_w,
        idx_k_norm,
        idx_kv_ref,
        slots,
        bt,
        seq_lens,
        out_idx_ref,
        next_n=rows,
        max_seq_len=max_seq_len,
        page_size=page_size,
        positions=pos,
        requests=req,
    )

    # Fused single-launch outputs (full mode + score_and_topk)
    kv_got = torch.zeros_like(kv_ref)
    idx_kv_got = torch.zeros_like(idx_kv_ref)
    n_heads_pad = ref_indexer.n_heads_pad
    q_fp8_got = torch.empty((rows, n_heads_pad, 128), dtype=torch.float8_e4m3fn, device=device)
    w_f32_got = torch.empty((rows, n_heads_pad), dtype=torch.float32, device=device)
    rl_got = torch.empty((rows,), dtype=torch.int32, device=device)
    out_idx_got = torch.empty((rows, 2048), dtype=torch.int32, device=device)

    prep = PreparedFp8MqaAndIndexerPrep(
        mqa_k,
        mqa_v,
        kv_got,
        idx_k_raw,
        k_norm_w,
        k_norm_b,
        idx_kv_got,
        slots,
        idx_q=idx_q,
        idx_w=idx_w,
        q_fp8_out=q_fp8_got,
        weights_fp32_out=w_f32_got,
        row_lengths_out=rl_got,
        positions=pos,
        requests=req,
        next_n=rows,
        max_seq_len=max_seq_len,
        page_size=page_size,
        k_norm_eps=eps,
    )
    # Capture full prep + score_and_topk in one CUDA graph
    got_indexer = Sm103NemochonkIndexer(
        idx_q,
        idx_w,
        idx_k_norm,
        idx_kv_got,
        slots,
        bt,
        seq_lens,
        out_idx_got,
        next_n=rows,
        max_seq_len=max_seq_len,
        page_size=page_size,
        positions=pos,
        requests=req,
        q_fp8_scratch=q_fp8_got,
        weights_fp32_scratch=w_f32_got,
        row_lengths_scratch=rl_got,
    )
    kv_got.zero_()
    idx_kv_got.zero_()
    q_fp8_got.zero_()
    w_f32_got.zero_()
    rl_got.zero_()
    out_idx_got.fill_(-99)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        prep(cache_only=False)
        got_indexer.score_and_topk()
    graph.replay()
    torch.cuda.synchronize()

    assert torch.equal(kv_got, kv_ref)
    assert torch.equal(q_fp8_got.view(torch.uint8), ref_indexer.q_fp8.view(torch.uint8))
    assert torch.equal(w_f32_got, ref_indexer.weights_fp32)
    assert torch.equal(rl_got, ref_indexer.row_lengths)
    assert rl_got[-1].item() == 0
    # Index K cache scales and FP8 codes match (allow <=1 ULP BF16 LN rounding edge on FP8 code).
    ref_k_u8 = idx_kv_ref[:, : page_size * 128].reshape(-1, 128).view(torch.float8_e4m3fn).float()
    got_k_u8 = idx_kv_got[:, : page_size * 128].reshape(-1, 128).view(torch.float8_e4m3fn).float()
    ref_k_sc = idx_kv_ref[:, page_size * 128 :].contiguous().view(torch.float32).reshape(-1)
    got_k_sc = idx_kv_got[:, page_size * 128 :].contiguous().view(torch.float32).reshape(-1)
    assert torch.allclose(got_k_u8 * got_k_sc[:, None], ref_k_u8 * ref_k_sc[:, None], atol=1e-2, rtol=1e-2)
    assert torch.equal(out_idx_got, out_idx_ref)

    # Verify cache_only=True writes KV + index K caches without touching q_fp8 / w_f32 / rl.
    kv_got.zero_()
    idx_kv_got.zero_()
    q_fp8_got.zero_()
    w_f32_got.fill_(-123.0)
    rl_got.fill_(-77)
    g_cache = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g_cache):
        prep(cache_only=True)
    g_cache.replay()
    torch.cuda.synchronize()
    assert torch.equal(kv_got, kv_ref)
    got_k_u8_c = idx_kv_got[:, : page_size * 128].reshape(-1, 128).view(torch.float8_e4m3fn).float()
    got_k_sc_c = idx_kv_got[:, page_size * 128 :].contiguous().view(torch.float32).reshape(-1)
    assert torch.allclose(got_k_u8_c * got_k_sc_c[:, None], ref_k_u8 * ref_k_sc[:, None], atol=1e-2, rtol=1e-2)
    assert (w_f32_got == -123.0).all()
    assert (rl_got == -77).all()


def test_dense_prefix_mqa_ignores_poisoned_unwritten_page_tail() -> None:
    """Dense causal prefix fast-path must never propagate NaN from unwritten KV page tail slots."""
    device = _require_sm103()
    torch.manual_seed(99)

    page_size = 64
    rows = 512
    live_tokens = 43  # Partial page (< 64) leaves slots 43..63 unwritten on page 0.
    q_heads = 16
    kv_cache = torch.full((4, page_size, FP8_MQA_ROW_BYTES), 0x7F, dtype=torch.uint8, device=device)

    q = torch.randn((rows, q_heads, 256), dtype=torch.bfloat16, device=device)
    k = torch.randn((rows, 256), dtype=torch.bfloat16, device=device)
    v = torch.randn((rows, 256), dtype=torch.bfloat16, device=device)
    slots = torch.full((rows,), -1, dtype=torch.int32, device=device)
    slots[:live_tokens] = torch.arange(live_tokens, dtype=torch.int32, device=device)
    PreparedFp8MqaKvWrite(k, v, kv_cache, slots)()

    sel = torch.full((rows, 2048), -1, dtype=torch.int32, device=device)
    for r in range(live_tokens):
        sel[r, : r + 1] = torch.arange(r + 1, dtype=torch.int32, device=device)
    bt = torch.arange(4, dtype=torch.int32, device=device).unsqueeze(0).contiguous()
    req = torch.full((rows,), -1, dtype=torch.int32, device=device)
    req[:live_tokens] = 0
    pos = torch.full((rows,), -1, dtype=torch.int32, device=device)
    pos[:live_tokens] = torch.arange(live_tokens, dtype=torch.int32, device=device)
    out = torch.empty((rows, q_heads, 256), dtype=torch.bfloat16, device=device)

    attn = PreparedFp8SparseMqa(q, kv_cache, sel, bt, req, pos, out)
    attn()
    torch.cuda.synchronize()
    assert torch.isfinite(out[:live_tokens]).all()
    assert (out[live_tokens:] == 0).all()
