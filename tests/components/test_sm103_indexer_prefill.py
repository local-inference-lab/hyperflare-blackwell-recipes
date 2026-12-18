# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Parity, boundary, adversarial, multi-window, and CUDA-Graph tests for Sm103PrefillIndexer."""

from __future__ import annotations

import pytest
import torch

from hyperflare_recipes.components.sm103_indexer_prefill import Sm103PrefillIndexer
from hyperflare_recipes.components.sparse_mqa_sm103 import (
    INDEX_RECORD_BYTES,
    Sm103NemochonkIndexer,
)

_SKIP_NO_SM100 = pytest.mark.skipif(
    (not torch.cuda.is_available()) or torch.cuda.get_device_capability()[0] < 10,
    reason="Requires Blackwell (SM100/SM103) CUDA GPU",
)


def _dequant_indexer_scores(
    q_fp8: torch.Tensor,
    w_fp32: torch.Tensor,
    kv_fused: torch.Tensor,
    bt_1d: torch.Tensor,
    row_idx: int,
    rlen: int,
    n_heads: int,
    page_size: int = 64,
) -> torch.Tensor:
    """Compute exact FP32 indexer logits for one query row from planar FP8 KV pages."""
    num_pages = (rlen + page_size - 1) // page_size
    pages = bt_1d[:num_pages].long()
    k_u8 = kv_fused[pages, : page_size * 128].view(num_pages * page_size, 128)[:rlen]
    k_fp32 = k_u8.view(torch.float8_e4m3fn).float()
    k_sc = kv_fused[pages, page_size * 128 :].view(torch.float32).reshape(num_pages * page_size)[:rlen]
    k_deq = k_fp32 * k_sc.unsqueeze(1)
    q_row = q_fp8[row_idx, :n_heads].float()
    w_row = w_fp32[row_idx, :n_heads].float()
    dots = torch.matmul(q_row, k_deq.T)
    return (torch.relu(dots) * w_row.unsqueeze(1)).sum(dim=0)


def _assert_exact_topk_row(
    indices: torch.Tensor,
    row_scores: torch.Tensor,
    rlen: int,
    *,
    topk: int = 2048,
    atol: float = 1e-3,
) -> None:
    """Assert exact top-K validity, uniqueness, canonical dense prefix, and score multiset parity."""
    assert indices.shape == (topk,)
    if rlen <= topk:
        expected = torch.cat(
            [
                torch.arange(rlen, dtype=torch.int32, device=indices.device),
                torch.full((topk - rlen,), -1, dtype=torch.int32, device=indices.device),
            ]
        )
        assert torch.equal(indices, expected), f"Dense/padding mismatch for rlen={rlen}"
        return

    assert int(indices.min().item()) >= 0
    assert int(indices.max().item()) < rlen
    assert indices.unique().numel() == topk, f"Duplicate indices in top-{topk} output"

    ref_vals = torch.topk(row_scores, topk).values
    got_vals = row_scores[indices.long()].sort(descending=True).values
    max_diff = float((got_vals - ref_vals).abs().max().item())
    assert max_diff <= atol, f"Score multiset mismatch: max_diff={max_diff} > {atol}"


def _make_kv_cache(max_pages: int, device: torch.device, seed: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    gen = torch.Generator(device=device).manual_seed(seed)
    kv_fused = torch.empty((max_pages, 64 * INDEX_RECORD_BYTES), dtype=torch.uint8, device=device)
    k_rand = (
        torch.randn((max_pages * 64, 128), generator=gen, dtype=torch.float32, device=device)
        .clamp(-448.0, 448.0)
        .to(torch.float8_e4m3fn)
    )
    kv_fused[:, : 64 * 128].copy_(k_rand.view(torch.uint8).view(max_pages, 64 * 128))
    kv_fused[:, 64 * 128 :].view(torch.float32).uniform_(0.01, 0.2, generator=gen)
    # Use a non-trivial page permutation so block_tables indirection is verified.
    perm = torch.randperm(max_pages, generator=gen, dtype=torch.int32, device=device)
    return kv_fused, perm.unsqueeze(0).contiguous()


@_SKIP_NO_SM100
@pytest.mark.parametrize("n_heads", [8, 4])
def test_prefill_indexer_exact_parity_across_lengths(n_heads: int) -> None:
    """Verify exact top-2048 parity against FP32 reference and Sm103NemochonkIndexer for H=8 and H=4."""
    device = torch.device("cuda")
    rows = 512
    max_seq_len = 131072
    max_pages = max_seq_len // 64
    kv_fused, bt_2d = _make_kv_cache(max_pages, device, seed=100 + n_heads)

    gen = torch.Generator(device=device).manual_seed(200 + n_heads)
    q_bf16 = torch.randn((rows, n_heads, 128), generator=gen, dtype=torch.bfloat16, device=device)
    # Mixed weights (some negative) exercise both positive-sum and non-positive-sum lanes.
    w_bf16 = torch.randn((rows, n_heads), generator=gen, dtype=torch.bfloat16, device=device) * 0.5 + 0.5
    k_bf16 = torch.randn((rows, 128), generator=gen, dtype=torch.bfloat16, device=device)

    positions = torch.arange(rows, dtype=torch.int32, device=device)
    requests = torch.zeros((rows,), dtype=torch.int32, device=device)
    slot_mapping = torch.full((rows,), -1, dtype=torch.int32, device=device)
    seq_lens = torch.tensor([rows], dtype=torch.int32, device=device)

    out_new = torch.empty((rows, 2048), dtype=torch.int32, device=device)
    out_ref = torch.empty((rows, 2048), dtype=torch.int32, device=device)
    logits_scratch = torch.empty((256 * 1024 * 1024 // 4,), dtype=torch.float32, device=device)

    prefill_idx = Sm103PrefillIndexer(
        q_bf16,
        w_bf16,
        k_bf16,
        kv_fused,
        slot_mapping,
        bt_2d,
        seq_lens,
        out_new,
        next_n=rows,
        max_seq_len=max_seq_len,
        page_size=64,
        positions=positions,
        requests=requests,
        logits_scratch=logits_scratch,
    )
    ref_idx = Sm103NemochonkIndexer(
        q_bf16,
        w_bf16,
        k_bf16,
        kv_fused,
        slot_mapping,
        bt_2d,
        seq_lens,
        out_ref,
        next_n=rows,
        max_seq_len=max_seq_len,
        page_size=64,
        positions=positions,
        requests=requests,
        logits_scratch=logits_scratch,
    )

    probe_rows = sorted({0, 1, 31, 32, rows // 2, rows - 2, rows - 1})
    for seq_len in (512, 2048, 2049, 4096, 8192, 10816, 21504, 43008, 86016, 129024):
        start_pos = max(0, seq_len - rows)
        positions.copy_(torch.arange(start_pos, start_pos + rows, dtype=torch.int32, device=device))
        seq_lens.fill_(seq_len)
        prefill_idx()
        ref_idx()
        torch.cuda.synchronize()

        for r in probe_rows:
            rlen = int(prefill_idx.row_lengths[r].item())
            assert rlen == int(ref_idx.row_lengths[r].item())
            if rlen <= 2048:
                _assert_exact_topk_row(out_new[r], torch.empty(0, device=device), rlen)
                assert torch.equal(out_new[r], out_ref[r])
            else:
                scores = _dequant_indexer_scores(
                    prefill_idx.q_fp8, prefill_idx.weights_fp32, kv_fused, bt_2d[0], r, rlen, n_heads
                )
                _assert_exact_topk_row(out_new[r], scores, rlen, atol=1e-2)
                got_kth = float(scores[out_new[r].long()].min().item())
                ref_kth = float(scores[out_ref[r].long()].min().item())
                assert abs(got_kth - ref_kth) <= 1e-2


@_SKIP_NO_SM100
def test_causal_boundary_and_padding_rows() -> None:
    """Verify causal straddling across pos=2047->2048, -1 padding rows, and unmapped negative pages."""
    device = torch.device("cuda")
    rows = 256
    n_heads = 8
    max_seq_len = 8192
    max_pages = max_seq_len // 64
    kv_fused, bt_2d = _make_kv_cache(max_pages, device, seed=303)
    # Mark tail pages beyond 4096 as unmapped (-1) to verify safe block-table clamping.
    bt_2d[:, 64:] = -1

    gen = torch.Generator(device=device).manual_seed(304)
    q_bf16 = torch.randn((rows, n_heads, 128), generator=gen, dtype=torch.bfloat16, device=device)
    w_bf16 = torch.randn((rows, n_heads), generator=gen, dtype=torch.bfloat16, device=device) * 0.5 + 0.5
    k_bf16 = torch.randn((rows, 128), generator=gen, dtype=torch.bfloat16, device=device)

    positions = torch.empty((rows,), dtype=torch.int32, device=device)
    requests = torch.zeros((rows,), dtype=torch.int32, device=device)
    # Rows 0..127 straddle pos=2000..2127 (crossing 2047 -> 2048 inside a single 32-row group).
    positions[:128] = torch.arange(2000, 2128, dtype=torch.int32, device=device)
    # Rows 128..199 sit right at the mapped page boundary (pos=4024..4095, rlen=4096).
    positions[128:200] = torch.arange(4024, 4096, dtype=torch.int32, device=device)
    # Rows 200..255 are padding (requests == -1), cutting across a 32-row group boundary.
    positions[200:] = 0
    requests[200:] = -1
    slot_mapping = torch.full((rows,), -1, dtype=torch.int32, device=device)
    seq_lens = torch.tensor([4096], dtype=torch.int32, device=device)

    out_new = torch.empty((rows, 2048), dtype=torch.int32, device=device)
    idx = Sm103PrefillIndexer(
        q_bf16,
        w_bf16,
        k_bf16,
        kv_fused,
        slot_mapping,
        bt_2d,
        seq_lens,
        out_new,
        next_n=rows,
        max_seq_len=max_seq_len,
        page_size=64,
        positions=positions,
        requests=requests,
    )
    torch.cuda.synchronize()

    # Dense rows (pos <= 2047 -> rlen <= 2048)
    for r in (0, 46, 47):
        rlen = int(idx.row_lengths[r].item())
        assert rlen <= 2048
        _assert_exact_topk_row(out_new[r], torch.empty(0, device=device), rlen)

    # First sparse rows right after boundary (pos=2048, 2049) and page-boundary row 199 (rlen=4096)
    for r in (48, 49, 127, 198, 199):
        rlen = int(idx.row_lengths[r].item())
        assert rlen > 2048
        scores = _dequant_indexer_scores(idx.q_fp8, idx.weights_fp32, kv_fused, bt_2d[0], r, rlen, n_heads)
        _assert_exact_topk_row(out_new[r], scores, rlen, atol=1e-2)

    # All padding rows must be -1
    assert torch.all(out_new[200:] == -1)


@_SKIP_NO_SM100
def test_adversarial_tie_and_fallback_distributions() -> None:
    """Verify exact top-2048 on all-zero logits, all-negative weights, and fallback-triggering rows."""
    device = torch.device("cuda")
    rows = 128
    n_heads = 4
    seq_len = 24576
    max_pages = seq_len // 64
    kv_fused, bt_2d = _make_kv_cache(max_pages, device, seed=404)

    gen = torch.Generator(device=device).manual_seed(405)
    q_bf16 = torch.randn((rows, n_heads, 128), generator=gen, dtype=torch.bfloat16, device=device)
    w_bf16 = torch.randn((rows, n_heads), generator=gen, dtype=torch.bfloat16, device=device) * 0.5 + 0.5
    k_bf16 = torch.randn((rows, 128), generator=gen, dtype=torch.bfloat16, device=device)

    # Row 0..31: all weights negative (mode 3 early-exit 0.0f tie mass)
    w_bf16[0:32] = -1.0
    # Row 32..63: sum(w) <= 0 with 1 positive head and 3 negative heads (mode 2 zero-pivot)
    w_bf16[32:64, 0] = 2.0
    w_bf16[32:64, 1:] = -0.8
    # Row 64..95: sum(w) <= 0 with 1 dominant positive head -> > 4096 positive logits (forces exact radix fallback)
    w_bf16[64:96, 0] = 10.0
    w_bf16[64:96, 1:] = -3.4
    # Row 96..127: all-zero Q (100% constant 0.0f logits)
    q_bf16[96:128] = 0.0

    positions = torch.full((rows,), seq_len - 1, dtype=torch.int32, device=device)
    requests = torch.zeros((rows,), dtype=torch.int32, device=device)
    slot_mapping = torch.full((rows,), -1, dtype=torch.int32, device=device)
    seq_lens = torch.tensor([seq_len], dtype=torch.int32, device=device)
    out_new = torch.empty((rows, 2048), dtype=torch.int32, device=device)

    idx = Sm103PrefillIndexer(
        q_bf16,
        w_bf16,
        k_bf16,
        kv_fused,
        slot_mapping,
        bt_2d,
        seq_lens,
        out_new,
        next_n=rows,
        max_seq_len=seq_len,
        page_size=64,
        positions=positions,
        requests=requests,
    )
    torch.cuda.synchronize()

    for r in (0, 15, 32, 47, 64, 79, 96, 127):
        scores = _dequant_indexer_scores(idx.q_fp8, idx.weights_fp32, kv_fused, bt_2d[0], r, seq_len, n_heads)
        _assert_exact_topk_row(out_new[r], scores, seq_len, atol=1e-2)


@_SKIP_NO_SM100
@pytest.mark.parametrize("rows", [37, 100])
def test_non_multiple_of_32_rows(rows: int) -> None:
    """Verify zero-padded tail handling when rows is not divisible by 32."""
    device = torch.device("cuda")
    n_heads = 4
    seq_len = 6144
    max_pages = seq_len // 64
    kv_fused, bt_2d = _make_kv_cache(max_pages, device, seed=505 + rows)

    gen = torch.Generator(device=device).manual_seed(506 + rows)
    q_bf16 = torch.randn((rows, n_heads, 128), generator=gen, dtype=torch.bfloat16, device=device)
    w_bf16 = torch.randn((rows, n_heads), generator=gen, dtype=torch.bfloat16, device=device) * 0.5 + 0.5
    k_bf16 = torch.randn((rows, 128), generator=gen, dtype=torch.bfloat16, device=device)
    positions = torch.arange(seq_len - rows, seq_len, dtype=torch.int32, device=device)
    requests = torch.zeros((rows,), dtype=torch.int32, device=device)
    slot_mapping = torch.full((rows,), -1, dtype=torch.int32, device=device)
    seq_lens = torch.tensor([seq_len], dtype=torch.int32, device=device)
    out_new = torch.empty((rows, 2048), dtype=torch.int32, device=device)

    idx = Sm103PrefillIndexer(
        q_bf16,
        w_bf16,
        k_bf16,
        kv_fused,
        slot_mapping,
        bt_2d,
        seq_lens,
        out_new,
        next_n=rows,
        max_seq_len=seq_len,
        page_size=64,
        positions=positions,
        requests=requests,
    )
    torch.cuda.synchronize()

    for r in (0, rows - 6, rows - 1):
        rlen = int(idx.row_lengths[r].item())
        scores = _dequant_indexer_scores(idx.q_fp8, idx.weights_fp32, kv_fused, bt_2d[0], r, rlen, n_heads)
        _assert_exact_topk_row(out_new[r], scores, rlen, atol=1e-2)


@_SKIP_NO_SM100
def test_multi_window_long_context_exact_merge() -> None:
    """Force an 8192-token window stride via small logits_scratch and verify exact 4-window merge."""
    device = torch.device("cuda")
    rows = 128
    n_heads = 8
    max_seq_len = 32768
    max_pages = max_seq_len // 64
    kv_fused, bt_2d = _make_kv_cache(max_pages, device, seed=606)

    gen = torch.Generator(device=device).manual_seed(607)
    q_bf16 = torch.randn((rows, n_heads, 128), generator=gen, dtype=torch.bfloat16, device=device)
    w_bf16 = torch.randn((rows, n_heads), generator=gen, dtype=torch.bfloat16, device=device) * 0.5 + 0.5
    k_bf16 = torch.randn((rows, 128), generator=gen, dtype=torch.bfloat16, device=device)

    # Small scratch (< 32 * 16512 floats) forces win_stride_toks == 8192 and num_windows == 4.
    small_scratch = torch.empty((32 * (8320 + 3 * 2048),), dtype=torch.float32, device=device)
    positions = torch.empty((rows,), dtype=torch.int32, device=device)
    # Mix rows across all 4 windows:
    # - 0..31: window 0 only (rlen ~ 5000)
    # - 32..63: window 0 + partial window 1 with < 2048 tokens (rlen ~ 9000)
    # - 64..95: windows 0..2 (rlen ~ 18000, window 3 inactive)
    # - 96..127: all 4 windows (rlen ~ 32768)
    positions[0:32] = torch.arange(4968, 5000, dtype=torch.int32, device=device)
    positions[32:64] = torch.arange(8968, 9000, dtype=torch.int32, device=device)
    positions[64:96] = torch.arange(17968, 18000, dtype=torch.int32, device=device)
    positions[96:128] = torch.arange(32736, 32768, dtype=torch.int32, device=device)
    requests = torch.zeros((rows,), dtype=torch.int32, device=device)
    slot_mapping = torch.full((rows,), -1, dtype=torch.int32, device=device)
    seq_lens = torch.tensor([max_seq_len], dtype=torch.int32, device=device)
    out_new = torch.empty((rows, 2048), dtype=torch.int32, device=device)

    idx = Sm103PrefillIndexer(
        q_bf16,
        w_bf16,
        k_bf16,
        kv_fused,
        slot_mapping,
        bt_2d,
        seq_lens,
        out_new,
        next_n=rows,
        max_seq_len=max_seq_len,
        page_size=64,
        positions=positions,
        requests=requests,
        logits_scratch=small_scratch,
    )
    torch.cuda.synchronize()
    assert idx.num_windows >= 4

    for r in (0, 31, 32, 63, 64, 95, 96, 127):
        rlen = int(idx.row_lengths[r].item())
        scores = _dequant_indexer_scores(idx.q_fp8, idx.weights_fp32, kv_fused, bt_2d[0], r, rlen, n_heads)
        _assert_exact_topk_row(out_new[r], scores, rlen, atol=1e-2)

    # Also verify GPU-gated fast path (has_long == 0) when all rows fit inside window 0.
    positions.copy_(torch.arange(5000 - rows, 5000, dtype=torch.int32, device=device))
    seq_lens.fill_(5000)
    idx()
    torch.cuda.synchronize()
    for r in (0, 64, 127):
        rlen = int(idx.row_lengths[r].item())
        scores = _dequant_indexer_scores(idx.q_fp8, idx.weights_fp32, kv_fused, bt_2d[0], r, rlen, n_heads)
        _assert_exact_topk_row(out_new[r], scores, rlen, atol=1e-2)


@_SKIP_NO_SM100
def test_shared_schedule_and_cuda_graph_multi_length_replay() -> None:
    """Verify two-layer shared_schedule reuse and zero-allocation CUDA Graph capture/replay across lengths."""
    device = torch.device("cuda")
    rows = 512
    n_heads = 8
    max_seq_len = 131072
    max_pages = max_seq_len // 64
    kv0, bt_2d = _make_kv_cache(max_pages, device, seed=707)
    kv1, _ = _make_kv_cache(max_pages, device, seed=708)

    gen = torch.Generator(device=device).manual_seed(709)
    q0 = torch.randn((rows, n_heads, 128), generator=gen, dtype=torch.bfloat16, device=device)
    w0 = torch.randn((rows, n_heads), generator=gen, dtype=torch.bfloat16, device=device) * 0.5 + 0.5
    k0 = torch.randn((rows, 128), generator=gen, dtype=torch.bfloat16, device=device)
    q1 = torch.randn((rows, n_heads, 128), generator=gen, dtype=torch.bfloat16, device=device)
    w1 = torch.randn((rows, n_heads), generator=gen, dtype=torch.bfloat16, device=device) * 0.5 + 0.5
    k1 = torch.randn((rows, 128), generator=gen, dtype=torch.bfloat16, device=device)

    positions = torch.arange(8192 - rows, 8192, dtype=torch.int32, device=device)
    requests = torch.zeros((rows,), dtype=torch.int32, device=device)
    slot_mapping = torch.full((rows,), -1, dtype=torch.int32, device=device)
    seq_lens = torch.tensor([8192], dtype=torch.int32, device=device)
    out0 = torch.empty((rows, 2048), dtype=torch.int32, device=device)
    out1 = torch.empty((rows, 2048), dtype=torch.int32, device=device)
    logits_scratch = torch.empty((512 * 1024 * 1024 // 4,), dtype=torch.float32, device=device)

    idx0 = Sm103PrefillIndexer(
        q0,
        w0,
        k0,
        kv0,
        slot_mapping,
        bt_2d,
        seq_lens,
        out0,
        next_n=rows,
        max_seq_len=max_seq_len,
        page_size=64,
        positions=positions,
        requests=requests,
        logits_scratch=logits_scratch,
        compute_shared_schedule=True,
    )
    idx1 = Sm103PrefillIndexer(
        q1,
        w1,
        k1,
        kv1,
        slot_mapping,
        bt_2d,
        seq_lens,
        out1,
        next_n=rows,
        max_seq_len=max_seq_len,
        page_size=64,
        positions=positions,
        requests=requests,
        logits_scratch=logits_scratch,
        topk_workspace=idx0.topk_workspace,
        shared_schedule=idx0.schedule,
        compute_shared_schedule=False,
    )
    assert idx1.schedule is idx0.schedule

    # Capture once at L=8192
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        idx0()
        idx1()

    # Replay across growing sequence lengths without re-capture
    for L in (10816, 43008, 129024):
        positions.copy_(torch.arange(L - rows, L, dtype=torch.int32, device=device))
        seq_lens.fill_(L)
        graph.replay()
        torch.cuda.synchronize()

        for idx_obj, kv_obj, out_t in ((idx0, kv0, out0), (idx1, kv1, out1)):
            for r in (0, rows // 2, rows - 1):
                rlen = int(idx_obj.row_lengths[r].item())
                assert rlen == L - rows + r + 1
                scores = _dequant_indexer_scores(
                    idx_obj.q_fp8, idx_obj.weights_fp32, kv_obj, bt_2d[0], r, rlen, n_heads
                )
                _assert_exact_topk_row(out_t[r], scores, rlen, atol=1e-2)
