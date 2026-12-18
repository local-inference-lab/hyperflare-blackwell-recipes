# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""SM103 FP8 Sparse MQA attention and FP8 DSA indexer for NemoChonk (Mistral 5).

NemoChonk's ``*`` attention layers use NoPE Multi-Query Attention (``n_kv_heads = 1``,
``head_dim = 256``, ``16`` query heads for Nano / ``32`` for Flash) with DeepSeek-style
Sparse Attention (``topk = 2048``) selected by a per-layer FP8 indexer
(``head_dim = 128``, ``4`` heads for Nano / ``8`` for Flash).

KV cache rows use Mistral's 528-byte ``fp8_ds_mla`` layout:
    ``[K e4m3 (256 B) | V e4m3 (256 B) | 4 x FP32 power-of-two scales (16 B)]``
with one upward power-of-two scale per 128 values.

Index cache pages use FlashInfer's planar 132-byte/token page layout for
``flashinfer.attn_scores.fp8_paged_mqa_logits``: within each ``page_size``-token page,
all ``page_size * 128`` FP8 key bytes come first, followed by ``page_size`` FP32
per-token scales.
"""

from __future__ import annotations

import math

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

from ignition.preparation.triton import launch_triton, warmup_triton

FP8_MQA_ROW_BYTES = 528
INDEX_RECORD_BYTES = 132
_HEAD_DIM = 256
_GROUP = 128
_INDEX_DIM = 128
_DECODE_BLOCK_N = 32
_PREFILL_BLOCK_N = 64
_SPLIT_ROWS = 128
_PREFILL_WIN_COLS = 262144
_LONG_CAND_CAP = 4096
_LONG_PROBE_PAGES = 64


def mqa_splits_for(rows: int) -> int:
    """Split-K programs per query row for decode-sized batches on SM103."""
    if not 0 < rows <= _SPLIT_ROWS:
        return 1
    return max(2, 256 // triton.next_power_of_2(max(rows, 4)))


def _mqa_block_n_for(rows: int) -> int:
    return _DECODE_BLOCK_N if 0 < rows <= _SPLIT_ROWS else _PREFILL_BLOCK_N


def _swizzled_mxfp8_scale_shape(rows: int, cols: int) -> tuple[int, int]:
    """Return padded ``[padded_rows, padded_scale_cols]`` for Blackwell 128x4 MMA scales."""
    if cols % 32 != 0:
        raise ValueError(f"MXFP8 block quantization requires cols divisible by 32, got {cols}")
    padded_rows = ((rows + 127) // 128) * 128
    scale_cols = ((cols // 32 + 3) // 4) * 4
    return padded_rows, scale_cols


# ---------------------------------------------------------------------------
# KV cache & fused MQA + indexer preparation kernels
# ---------------------------------------------------------------------------


@triton.jit
def _write_fp8_mqa_kv_kernel(
    key_ptr,
    value_ptr,
    key_stride,
    value_stride,
    cache_ptr,
    page_stride,
    slot_mapping_ptr,
    page_size,
    amax_floor,
    HEAD_DIM: tl.constexpr,
    GROUP: tl.constexpr,
    ROW_BYTES: tl.constexpr,
):
    token = tl.program_id(0).to(tl.int64)
    slot = tl.load(slot_mapping_ptr + token).to(tl.int64)
    if slot < 0:
        return
    row_ptr = cache_ptr + (slot // page_size) * page_stride + (slot % page_size) * ROW_BYTES
    scales_ptr = (row_ptr + 2 * HEAD_DIM).to(tl.pointer_type(tl.float32))
    cols = tl.arange(0, GROUP)
    for part in tl.static_range(2):
        src = (key_ptr + token * key_stride) if part == 0 else (value_ptr + token * value_stride)
        for group in tl.static_range(HEAD_DIM // GROUP):
            x = tl.load(src + group * GROUP + cols).to(tl.float32)
            amax = tl.maximum(tl.max(tl.abs(x), axis=0), amax_floor)
            scale = amax / 448.0
            scale = ((scale.to(tl.uint32, bitcast=True) + 0x7FFFFF) & 0x7F800000).to(
                tl.float32, bitcast=True
            )
            inv_scale = tl.where(scale == 0.0, 0.0, 1.0 / scale)
            quant = tl.maximum(tl.minimum(x * inv_scale, 448.0), -448.0).to(tl.float8e4nv)
            tl.store(
                row_ptr + part * HEAD_DIM + group * GROUP + cols,
                quant.to(tl.uint8, bitcast=True),
            )
            tl.store(scales_ptr + part * (HEAD_DIM // GROUP) + group, scale)


@triton.jit
def _fused_mqa_kv_and_indexer_prep_kernel(
    mqa_key_ptr,
    mqa_val_ptr,
    mqa_kv_cache_ptr,
    idx_q_ptr,
    idx_w_ptr,
    idx_k_raw_ptr,
    k_norm_w_ptr,
    k_norm_b_ptr,
    q_fp8_ptr,
    w_out_ptr,
    idx_kv_fused_ptr,
    slot_mapping_ptr,
    seq_lens_ptr,
    positions_ptr,
    requests_ptr,
    row_lengths_ptr,
    mqa_k_stride,
    mqa_v_stride,
    mqa_page_stride,
    idx_q_stride,
    idx_w_stride,
    idx_k_stride,
    idx_page_stride,
    max_seq_len,
    weights_scale,
    k_norm_eps,
    mqa_amax_floor,
    q_amax_floor,
    k_amax_floor,
    NEXT_N: tl.constexpr,
    N_HEADS: tl.constexpr,
    N_HEADS_PAD: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    MQA_HEAD_DIM: tl.constexpr,
    MQA_GROUP: tl.constexpr,
    MQA_ROW_BYTES: tl.constexpr,
    INDEX_DIM: tl.constexpr,
    USE_POSITIONS: tl.constexpr,
    CACHE_ONLY: tl.constexpr,
):
    """Fused MQA KV page write + indexer K LayerNorm/quant/page write + optional Q/W/row_lengths."""
    row = tl.program_id(0).to(tl.int64)
    role = tl.program_id(1).to(tl.int64)

    mqa_role: tl.constexpr = 0 if CACHE_ONLY else N_HEADS_PAD
    idx_k_role: tl.constexpr = 1 if CACHE_ONLY else (N_HEADS_PAD + 1)

    if role == mqa_role:
        slot = tl.load(slot_mapping_ptr + row).to(tl.int64)
        if slot < 0:
            return
        row_ptr = (
            mqa_kv_cache_ptr
            + (slot // PAGE_SIZE) * mqa_page_stride
            + (slot % PAGE_SIZE) * MQA_ROW_BYTES
        )
        scales_ptr = (row_ptr + 2 * MQA_HEAD_DIM).to(tl.pointer_type(tl.float32))
        cols = tl.arange(0, MQA_GROUP)
        for part in tl.static_range(2):
            src = (
                (mqa_key_ptr + row * mqa_k_stride)
                if part == 0
                else (mqa_val_ptr + row * mqa_v_stride)
            )
            for group in tl.static_range(MQA_HEAD_DIM // MQA_GROUP):
                x = tl.load(src + group * MQA_GROUP + cols).to(tl.float32)
                amax = tl.maximum(tl.max(tl.abs(x), axis=0), mqa_amax_floor)
                scale = amax / 448.0
                scale = ((scale.to(tl.uint32, bitcast=True) + 0x7FFFFF) & 0x7F800000).to(
                    tl.float32, bitcast=True
                )
                inv_scale = tl.where(scale == 0.0, 0.0, 1.0 / scale)
                quant = tl.maximum(tl.minimum(x * inv_scale, 448.0), -448.0).to(tl.float8e4nv)
                tl.store(
                    row_ptr + part * MQA_HEAD_DIM + group * MQA_GROUP + cols,
                    quant.to(tl.uint8, bitcast=True),
                )
                tl.store(scales_ptr + part * (MQA_HEAD_DIM // MQA_GROUP) + group, scale)
        return

    cols = tl.arange(0, INDEX_DIM)
    if role == idx_k_role:
        slot = tl.load(slot_mapping_ptr + row).to(tl.int64)
        if slot < 0:
            return
        x = tl.load(idx_k_raw_ptr + row * idx_k_stride + cols).to(tl.float32)
        ln_w = tl.load(k_norm_w_ptr + cols).to(tl.float32)
        ln_b = tl.load(k_norm_b_ptr + cols).to(tl.float32)
        mean = libdevice.div_rn(tl.sum(x, axis=0), tl.full([], INDEX_DIM, tl.float32))
        centered = x - mean
        var = libdevice.div_rn(
            tl.sum(centered * centered, axis=0), tl.full([], INDEX_DIM, tl.float32)
        )
        # Match standalone BF16 LayerNorm rounding before FP8 quantization.
        k = (
            (centered * libdevice.rsqrt(var + k_norm_eps) * ln_w + ln_b)
            .to(idx_k_raw_ptr.dtype.element_ty)
            .to(tl.float32)
        )
        amax = tl.maximum(tl.max(tl.abs(k), axis=0), k_amax_floor)
        scale = amax / 448.0
        scale = ((scale.to(tl.uint32, bitcast=True) + 0x7FFFFF) & 0x7F800000).to(
            tl.float32, bitcast=True
        )
        inv_scale = tl.where(scale == 0.0, 0.0, 1.0 / scale)
        k_fp8 = tl.maximum(tl.minimum(k * inv_scale, 448.0), -448.0).to(tl.float8e4nv)
        page = slot // PAGE_SIZE
        offset = slot % PAGE_SIZE
        page_base = idx_kv_fused_ptr + page * idx_page_stride
        tl.store(page_base + offset * INDEX_DIM + cols, k_fp8.to(tl.uint8, bitcast=True))
        scales_base = (page_base + PAGE_SIZE * INDEX_DIM).to(tl.pointer_type(tl.float32))
        tl.store(scales_base + offset, scale)
        return

    if not CACHE_ONLY:
        if role == 0:
            if USE_POSITIONS:
                req_id = tl.load(requests_ptr + row)
                pos = tl.load(positions_ptr + row)
                vis = tl.where(req_id >= 0, tl.minimum(pos + 1, max_seq_len), 0)
            else:
                req = row // NEXT_N
                slot_in_req = row % NEXT_N
                vis = tl.load(seq_lens_ptr + req) - (NEXT_N - 1 - slot_in_req)
            tl.store(row_lengths_ptr + row, tl.maximum(vis, 0))
        if role >= N_HEADS:
            tl.store(
                q_fp8_ptr + (row * N_HEADS_PAD + role) * INDEX_DIM + cols,
                tl.zeros((INDEX_DIM,), dtype=tl.float8e4nv),
            )
            tl.store(w_out_ptr + row * N_HEADS_PAD + role, 0.0)
            return
        q = tl.load(idx_q_ptr + row * idx_q_stride + role * INDEX_DIM + cols).to(tl.float32)
        amax = tl.maximum(tl.max(tl.abs(q), axis=0), q_amax_floor)
        scale = amax / 448.0
        scale = ((scale.to(tl.uint32, bitcast=True) + 0x7FFFFF) & 0x7F800000).to(
            tl.float32, bitcast=True
        )
        inv_scale = tl.where(scale == 0.0, 0.0, 1.0 / scale)
        q_fp8 = tl.maximum(tl.minimum(q * inv_scale, 448.0), -448.0).to(tl.float8e4nv)
        tl.store(q_fp8_ptr + (row * N_HEADS_PAD + role) * INDEX_DIM + cols, q_fp8)
        w = tl.load(idx_w_ptr + row * idx_w_stride + role).to(tl.float32)
        tl.store(w_out_ptr + row * N_HEADS_PAD + role, w * scale * weights_scale)


# ---------------------------------------------------------------------------
# Sparse & dense-prefix FP8 MQA attention kernels (with optional fused MXFP8 out)
# ---------------------------------------------------------------------------


@triton.jit
def _store_mxfp8_half_2d(
    y_fp32,  # [BM, 128] float32 (already BF16-rounded to fp32)
    row_idx,  # int64 scalar or [BM] int64
    head_idx,  # [BM] int64
    half_idx: tl.constexpr,  # 0 or 1
    out_fp8_ptr,
    out_sf_ptr,
    out_fp8_row_stride,
    m_mask,
    Q_HEADS: tl.constexpr,
    BM: tl.constexpr,
):
    """Quantize [BM, 128] FP32 into MXFP8 (4 groups of 32) and store with Blackwell 128x4 swizzle."""
    y_g = tl.reshape(y_fp32, (BM, 4, 32))
    bits = (tl.max(tl.abs(y_g), axis=2) * (1.0 / 448.0)).to(tl.int32, bitcast=True)
    exponent = (bits >> 23) & 0xFF
    mantissa = bits & 0x7FFFFF
    round_up = (mantissa != 0) & ((exponent != 0) | (mantissa > 0x400000))
    e8m0 = tl.minimum(exponent + round_up.to(tl.int32), 254)
    inv_scale = tl.where(e8m0 == 0, 0.0, ((254 - e8m0) << 23).to(tl.float32, bitcast=True))
    quant = tl.maximum(tl.minimum(y_g * inv_scale[:, :, None], 448.0), -448.0)
    quant_2d = tl.reshape(quant, (BM, 128)).to(tl.float8e4nv, fp_downcast_rounding="rtne")

    half_dims = tl.arange(0, 128)
    tl.store(
        out_fp8_ptr
        + row_idx[:, None] * out_fp8_row_stride
        + (head_idx[:, None] * 256 + half_idx * 128)
        + half_dims[None, :],
        quant_2d,
        mask=m_mask[:, None],
    )
    g_local = tl.arange(0, 4)
    groups = head_idx[:, None] * 8 + half_idx * 4 + g_local[None, :]
    width_groups: tl.constexpr = Q_HEADS * 8
    sf_offs = (
        (groups % 4)
        + (groups // 4) * 512
        + (row_idx[:, None] % 32) * 16
        + ((row_idx[:, None] % 128) // 32) * 4
        + (row_idx[:, None] // 128) * 128 * width_groups
    )
    tl.store(out_sf_ptr + sf_offs, e8m0.to(tl.uint8), mask=m_mask[:, None])


@triton.jit
def _fp8_dense_prefix_mqa_kernel(
    Query,
    KvCache,
    Selected,
    BlockTable,
    Requests,
    Positions,
    Output,
    OutFp8,
    OutSf,
    DenseDone,
    query_row_stride,
    kv_page_stride,
    selected_row_stride,
    table_row_stride,
    output_row_stride,
    out_fp8_row_stride,
    ROWS,
    SCALE_LOG2: tl.constexpr,
    WIDTH: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    TABLE_WIDTH: tl.constexpr,
    Q_HEADS: tl.constexpr,
    TOKENS_PER_CTA: tl.constexpr,
    ROW_BYTES: tl.constexpr,
    QUANTIZE_OUT: tl.constexpr,
):
    """Dense causal FP8 MQA fast-path for contiguous ``pos < WIDTH`` tiles.

    Groups ``TOKENS_PER_CTA`` queries into one ``M = 128`` tile so Blackwell 5th-gen
    ``tcgen05.mma`` executes over shared contiguous KV pages. Tiles whose rows are not
    all active dense causal prefixes of the same request mark ``DenseDone = 0`` and exit
    immediately for the sparse kernel to handle.
    """
    tile_id = tl.program_id(0).to(tl.int64)
    q_start = tile_id * TOKENS_PER_CTA
    tok_offs = tl.arange(0, TOKENS_PER_CTA)
    tok_rows = q_start + tok_offs

    # Check whether every token in this tile is an in-bounds, active, dense causal prefix
    # belonging to the same request.
    all_in_bounds = (q_start + TOKENS_PER_CTA) <= ROWS
    if not all_in_bounds:
        tl.store(DenseDone + tok_rows, tl.zeros((TOKENS_PER_CTA,), dtype=tl.int8), mask=tok_rows < ROWS)
        return

    reqs = tl.load(Requests + tok_rows)
    req0 = tl.load(Requests + q_start)
    same_req = (req0 >= 0) & (tl.min((reqs == req0).to(tl.int32), axis=0) == 1)
    t_pos = tl.load(Positions + tok_rows)
    min_pos = tl.min(t_pos, axis=0)
    max_pos = tl.max(t_pos, axis=0)
    dense_ok = same_req & (min_pos >= 0) & (max_pos < WIDTH)

    if dense_ok:
        # Verify Selected holds the dense identity [0..pos, -1..] on probe positions so
        # callers passing non-dense custom Selected with pos < WIDTH stay exact.
        sel_ptrs = Selected + tok_rows.to(tl.int64) * selected_row_stride
        s0 = tl.load(sel_ptrs + 0)
        s1 = tl.load(sel_ptrs + tl.minimum(t_pos, 1))
        sm = tl.load(sel_ptrs + (t_pos >> 1))
        sl = tl.load(sel_ptrs + t_pos)
        s_next = tl.load(
            sel_ptrs + tl.minimum(t_pos + 1, WIDTH - 1),
            mask=(t_pos + 1) < WIDTH,
            other=-1,
        )
        ok_vec = (
            (s0 == 0)
            & (s1 == tl.minimum(t_pos, 1))
            & (sm == (t_pos >> 1))
            & (sl == t_pos)
            & (((t_pos + 1) >= WIDTH) | (s_next == -1))
        )
        dense_ok = tl.min(ok_vec.to(tl.int32), axis=0) == 1

    if not dense_ok:
        tl.store(DenseDone + tok_rows, tl.zeros((TOKENS_PER_CTA,), dtype=tl.int8))
        return

    tl.store(DenseDone + tok_rows, tl.full((TOKENS_PER_CTA,), 1, dtype=tl.int8))

    BM: tl.constexpr = TOKENS_PER_CTA * Q_HEADS
    m_offs = tl.arange(0, BM)
    tok_in_tile = m_offs // Q_HEADS
    head_in_tok = m_offs % Q_HEADS
    q_rows = q_start + tok_in_tile
    half_dims = tl.arange(0, 128)
    k_offs = tl.arange(0, PAGE_SIZE)

    q_positions = tl.load(Positions + q_rows)
    q_base = Query + q_rows[:, None] * query_row_stride + head_in_tok[:, None] * 256
    q0_f = tl.load(q_base + half_dims[None, :]).to(tl.float32)
    q1_f = tl.load(q_base + 128 + half_dims[None, :]).to(tl.float32)
    sq0 = tl.maximum(tl.max(tl.abs(q0_f), axis=1), 1.0e-12) * (1.0 / 448.0)
    sq1 = tl.maximum(tl.max(tl.abs(q1_f), axis=1), 1.0e-12) * (1.0 / 448.0)
    q0_q = tl.maximum(tl.minimum(q0_f / sq0[:, None], 448.0), -448.0).to(tl.float8e4nv)
    q1_q = tl.maximum(tl.minimum(q1_f / sq1[:, None], 448.0), -448.0).to(tl.float8e4nv)
    sq0 = sq0 * SCALE_LOG2
    sq1 = sq1 * SCALE_LOG2

    maximum = tl.full((BM,), -1.0e20, tl.float32)
    normalizer = tl.zeros((BM,), tl.float32)
    acc0 = tl.zeros((BM, 128), tl.float32)
    acc1 = tl.zeros((BM, 128), tl.float32)

    bt_base = BlockTable + req0.to(tl.int64) * table_row_stride
    num_pages = tl.cdiv(max_pos + 1, PAGE_SIZE)
    for lp in range(0, num_pages):
        page = tl.load(bt_base + tl.minimum(lp, TABLE_WIDTH - 1), mask=lp < TABLE_WIDTH, other=-1).to(
            tl.int64
        )
        page_ok = (lp < TABLE_WIDTH) & (page >= 0)
        page = tl.maximum(page, 0)
        page_base = KvCache + page * kv_page_stride
        row_ptrs = page_base + k_offs.to(tl.int64) * ROW_BYTES
        k_pos = lp * PAGE_SIZE + k_offs
        k_in_range = page_ok & (k_pos <= max_pos)

        sc_base = (row_ptrs + 512).to(tl.pointer_type(tl.float32))
        sk0 = tl.load(sc_base + 0, mask=k_in_range, other=0.0)
        sk1 = tl.load(sc_base + 1, mask=k_in_range, other=0.0)
        sv0 = tl.load(sc_base + 2, mask=k_in_range, other=0.0)
        sv1 = tl.load(sc_base + 3, mask=k_in_range, other=0.0)

        k0_fp8 = tl.load(
            row_ptrs[:, None] + half_dims[None, :], mask=k_in_range[:, None], other=0
        ).to(tl.float8e4nv, bitcast=True)
        k1_fp8 = tl.load(
            row_ptrs[:, None] + 128 + half_dims[None, :], mask=k_in_range[:, None], other=0
        ).to(tl.float8e4nv, bitcast=True)

        scores = (
            tl.dot(q0_q, tl.trans(k0_fp8)) * (sq0[:, None] * sk0[None, :])
            + tl.dot(q1_q, tl.trans(k1_fp8)) * (sq1[:, None] * sk1[None, :])
        )
        valid = page_ok & (k_pos[None, :] <= q_positions[:, None])
        scores = tl.where(valid, scores, -1.0e20)

        following = tl.maximum(maximum, tl.max(scores, axis=1))
        alpha = tl.math.exp2(maximum - following)
        probs = tl.where(valid, tl.math.exp2(scores - following[:, None]), 0.0)

        v0_fp8 = tl.load(
            row_ptrs[:, None] + 256 + half_dims[None, :], mask=k_in_range[:, None], other=0
        ).to(tl.float8e4nv, bitcast=True)
        v1_fp8 = tl.load(
            row_ptrs[:, None] + 384 + half_dims[None, :], mask=k_in_range[:, None], other=0
        ).to(tl.float8e4nv, bitcast=True)

        p0_bf = (probs * sv0[None, :]).to(tl.bfloat16)
        p1_bf = (probs * sv1[None, :]).to(tl.bfloat16)
        acc0 = acc0 * alpha[:, None] + tl.dot(p0_bf, v0_fp8.to(tl.bfloat16))
        acc1 = acc1 * alpha[:, None] + tl.dot(p1_bf, v1_fp8.to(tl.bfloat16))
        normalizer = normalizer * alpha + tl.sum(probs, axis=1)
        maximum = following

    inv_norm = tl.where(normalizer > 0.0, 1.0 / tl.maximum(normalizer, 1.0e-20), 0.0)
    y0_bf = (acc0 * inv_norm[:, None]).to(Output.dtype.element_ty)
    y1_bf = (acc1 * inv_norm[:, None]).to(Output.dtype.element_ty)
    out_base = Output + q_rows[:, None] * output_row_stride + head_in_tok[:, None] * 256
    tl.store(out_base + half_dims[None, :], y0_bf)
    tl.store(out_base + 128 + half_dims[None, :], y1_bf)
    if QUANTIZE_OUT:
        m_true = tl.full((BM,), True, dtype=tl.int1)
        _store_mxfp8_half_2d(
            y0_bf.to(tl.float32),
            q_rows,
            head_in_tok.to(tl.int64),
            0,
            OutFp8,
            OutSf,
            out_fp8_row_stride,
            m_true,
            Q_HEADS,
            BM,
        )
        _store_mxfp8_half_2d(
            y1_bf.to(tl.float32),
            q_rows,
            head_in_tok.to(tl.int64),
            1,
            OutFp8,
            OutSf,
            out_fp8_row_stride,
            m_true,
            Q_HEADS,
            BM,
        )


@triton.jit
def _fp8_sparse_mqa_kernel(
    Query,
    KvCache,
    Selected,
    BlockTable,
    Requests,
    Positions,
    Output,
    OutFp8,
    OutSf,
    DenseDone,
    query_row_stride,
    kv_page_stride,
    selected_row_stride,
    table_row_stride,
    output_row_stride,
    out_fp8_row_stride,
    ROWS,
    SCALE_LOG2: tl.constexpr,
    WIDTH: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    TABLE_WIDTH: tl.constexpr,
    Q_HEADS: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    ROW_BYTES: tl.constexpr,
    USE_DENSE_DONE: tl.constexpr,
    QUANTIZE_OUT: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    heads = tl.arange(0, BLOCK_M)
    half_dims = tl.arange(0, 128)
    columns = tl.arange(0, BLOCK_N)
    h_mask = heads < Q_HEADS

    if QUANTIZE_OUT and row >= ROWS:
        # Deterministically zero-fill Blackwell 128x4 swizzled UE8M0 padding rows.
        width_groups: tl.constexpr = Q_HEADS * 8
        groups = tl.arange(0, width_groups)
        sf_offs = (
            (groups % 4)
            + (groups // 4) * 512
            + (row % 32) * 16
            + ((row % 128) // 32) * 4
            + (row // 128) * 128 * width_groups
        )
        tl.store(OutSf + sf_offs, tl.zeros((width_groups,), dtype=tl.uint8))
        return

    if USE_DENSE_DONE:
        if tl.load(DenseDone + row) != 0:
            return

    request = tl.load(Requests + row).to(tl.int64)
    query_position = tl.load(Positions + row)
    if request < 0:
        out_base = Output + row * output_row_stride + heads[:, None] * 256
        zeros = tl.zeros((BLOCK_M, 128), dtype=Output.dtype.element_ty)
        tl.store(out_base + half_dims[None, :], zeros, mask=h_mask[:, None])
        tl.store(out_base + 128 + half_dims[None, :], zeros, mask=h_mask[:, None])
        if QUANTIZE_OUT:
            row_vec = tl.full((BLOCK_M,), row, dtype=tl.int64)
            zeros_f = tl.zeros((BLOCK_M, 128), dtype=tl.float32)
            _store_mxfp8_half_2d(
                zeros_f, row_vec, heads.to(tl.int64), 0, OutFp8, OutSf, out_fp8_row_stride, h_mask, Q_HEADS, BLOCK_M
            )
            _store_mxfp8_half_2d(
                zeros_f, row_vec, heads.to(tl.int64), 1, OutFp8, OutSf, out_fp8_row_stride, h_mask, Q_HEADS, BLOCK_M
            )
        return

    q_base = Query + row * query_row_stride + heads[:, None] * 256
    q0_f = tl.load(q_base + half_dims[None, :], mask=h_mask[:, None], other=0.0).to(tl.float32)
    q1_f = tl.load(q_base + 128 + half_dims[None, :], mask=h_mask[:, None], other=0.0).to(tl.float32)
    # Normalize per-head Q into FP16 so arbitrary Q magnitudes never overflow/underflow FP16.
    sq0 = tl.maximum(tl.max(tl.abs(q0_f), axis=1), 1.0e-12) * (1.0 / 256.0)
    sq1 = tl.maximum(tl.max(tl.abs(q1_f), axis=1), 1.0e-12) * (1.0 / 256.0)
    q0_f16 = (q0_f / sq0[:, None]).to(tl.float16)
    q1_f16 = (q1_f / sq1[:, None]).to(tl.float16)
    sq0 = sq0 * SCALE_LOG2
    sq1 = sq1 * SCALE_LOG2

    maximum = tl.full((BLOCK_M,), -1.0e20, tl.float32)
    normalizer = tl.zeros((BLOCK_M,), tl.float32)
    acc0 = tl.zeros((BLOCK_M, 128), tl.float32)
    acc1 = tl.zeros((BLOCK_M, 128), tl.float32)

    sel_base = Selected + row * selected_row_stride
    bt_base = BlockTable + request * table_row_stride

    for tile in range(0, tl.cdiv(WIDTH, BLOCK_N)):
        col = tile * BLOCK_N + columns
        pos = tl.load(sel_base + col, mask=col < WIDTH, other=-1)
        if tl.max(pos, axis=0) >= 0:
            safe = tl.maximum(pos, 0)
            logical_page = safe // PAGE_SIZE
            valid = (pos >= 0) & (pos <= query_position) & (logical_page < TABLE_WIDTH)
            page = tl.load(
                bt_base + tl.minimum(logical_page, TABLE_WIDTH - 1),
                mask=valid,
                other=-1,
            ).to(tl.int64)
            valid &= page >= 0
            page = tl.maximum(page, 0)
            offset = (safe % PAGE_SIZE).to(tl.int64)
            row_ptrs = KvCache + page * kv_page_stride + offset * ROW_BYTES

            sc_base = (row_ptrs + 512).to(tl.pointer_type(tl.float32))
            sk0 = tl.load(sc_base + 0, mask=valid, other=0.0)
            sk1 = tl.load(sc_base + 1, mask=valid, other=0.0)
            sv0 = tl.load(sc_base + 2, mask=valid, other=0.0)
            sv1 = tl.load(sc_base + 3, mask=valid, other=0.0)

            # Coalesced [BLOCK_N, 128] FP8 loads -> 1-cycle FP8->FP16 convert -> register transpose.
            k0_f16 = (
                tl.load(row_ptrs[:, None] + half_dims[None, :], mask=valid[:, None], other=0)
                .to(tl.float8e4nv, bitcast=True)
                .to(tl.float16)
            )
            k1_f16 = (
                tl.load(row_ptrs[:, None] + 128 + half_dims[None, :], mask=valid[:, None], other=0)
                .to(tl.float8e4nv, bitcast=True)
                .to(tl.float16)
            )

            scores = (
                tl.dot(q0_f16, tl.trans(k0_f16)) * (sq0[:, None] * sk0[None, :])
                + tl.dot(q1_f16, tl.trans(k1_f16)) * (sq1[:, None] * sk1[None, :])
            )
            scores = tl.where(valid[None, :], scores, -1.0e20)

            following = tl.maximum(maximum, tl.max(scores, axis=1))
            alpha = tl.math.exp2(maximum - following)
            probs = tl.where(valid[None, :], tl.math.exp2(scores - following[:, None]), 0.0)

            v0_f16 = (
                tl.load(row_ptrs[:, None] + 256 + half_dims[None, :], mask=valid[:, None], other=0)
                .to(tl.float8e4nv, bitcast=True)
                .to(tl.float16)
            )
            v1_f16 = (
                tl.load(row_ptrs[:, None] + 384 + half_dims[None, :], mask=valid[:, None], other=0)
                .to(tl.float8e4nv, bitcast=True)
                .to(tl.float16)
            )

            # Dequantize V in FP16 and fuse PV accumulation into acc0/acc1 directly.
            p_f16 = probs.to(tl.float16)
            acc0 = tl.dot(p_f16, v0_f16 * sv0.to(tl.float16)[:, None], acc=acc0 * alpha[:, None])
            acc1 = tl.dot(p_f16, v1_f16 * sv1.to(tl.float16)[:, None], acc=acc1 * alpha[:, None])
            normalizer = normalizer * alpha + tl.sum(probs, axis=1)
            maximum = following

    inv_norm = tl.where(normalizer > 0.0, 1.0 / tl.maximum(normalizer, 1.0e-20), 0.0)
    y0_bf = (acc0 * inv_norm[:, None]).to(Output.dtype.element_ty)
    y1_bf = (acc1 * inv_norm[:, None]).to(Output.dtype.element_ty)
    out_base = Output + row * output_row_stride + heads[:, None] * 256
    tl.store(out_base + half_dims[None, :], y0_bf, mask=h_mask[:, None])
    tl.store(out_base + 128 + half_dims[None, :], y1_bf, mask=h_mask[:, None])
    if QUANTIZE_OUT:
        row_vec = tl.full((BLOCK_M,), row, dtype=tl.int64)
        _store_mxfp8_half_2d(
            y0_bf.to(tl.float32),
            row_vec,
            heads.to(tl.int64),
            0,
            OutFp8,
            OutSf,
            out_fp8_row_stride,
            h_mask,
            Q_HEADS,
            BLOCK_M,
        )
        _store_mxfp8_half_2d(
            y1_bf.to(tl.float32),
            row_vec,
            heads.to(tl.int64),
            1,
            OutFp8,
            OutSf,
            out_fp8_row_stride,
            h_mask,
            Q_HEADS,
            BLOCK_M,
        )


@triton.jit
def _fp8_sparse_mqa_split_kernel(
    Query,
    KvCache,
    Selected,
    BlockTable,
    Requests,
    Positions,
    PartialOut,
    PartialLse,
    query_row_stride,
    kv_page_stride,
    selected_row_stride,
    table_row_stride,
    SCALE_LOG2: tl.constexpr,
    WIDTH: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    TABLE_WIDTH: tl.constexpr,
    Q_HEADS: tl.constexpr,
    ROWS: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    SPLITS: tl.constexpr,
    ROW_BYTES: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    split = tl.program_id(1).to(tl.int64)
    request = tl.load(Requests + row).to(tl.int64)
    query_position = tl.load(Positions + row)
    heads = tl.arange(0, BLOCK_M)
    half_dims = tl.arange(0, 128)
    columns = tl.arange(0, BLOCK_N)
    h_mask = heads < Q_HEADS

    partial = split * ROWS + row
    p_base = PartialOut + (partial * Q_HEADS + heads[:, None]) * 256
    if request < 0:
        zeros = tl.zeros((BLOCK_M, 128), dtype=tl.float32)
        tl.store(p_base + half_dims[None, :], zeros, mask=h_mask[:, None])
        tl.store(p_base + 128 + half_dims[None, :], zeros, mask=h_mask[:, None])
        tl.store(PartialLse + partial * Q_HEADS + heads, tl.full((BLOCK_M,), -float("inf"), tl.float32), mask=h_mask)
        return

    q_base = Query + row * query_row_stride + heads[:, None] * 256
    q0 = tl.load(q_base + half_dims[None, :], mask=h_mask[:, None], other=0.0)
    q1 = tl.load(q_base + 128 + half_dims[None, :], mask=h_mask[:, None], other=0.0)

    maximum = tl.full((BLOCK_M,), -1.0e20, tl.float32)
    normalizer = tl.zeros((BLOCK_M,), tl.float32)
    acc0 = tl.zeros((BLOCK_M, 128), tl.float32)
    acc1 = tl.zeros((BLOCK_M, 128), tl.float32)

    sel_base = Selected + row * selected_row_stride
    bt_base = BlockTable + request * table_row_stride

    for tile in range(split, tl.cdiv(WIDTH, BLOCK_N), SPLITS):
        col = tile * BLOCK_N + columns
        pos = tl.load(sel_base + col, mask=col < WIDTH, other=-1)
        if tl.max(pos, axis=0) >= 0:
            safe = tl.maximum(pos, 0)
            logical_page = safe // PAGE_SIZE
            valid = (pos >= 0) & (pos <= query_position) & (logical_page < TABLE_WIDTH)
            page = tl.load(
                bt_base + tl.minimum(logical_page, TABLE_WIDTH - 1),
                mask=valid,
                other=-1,
            ).to(tl.int64)
            valid &= page >= 0
            page = tl.maximum(page, 0)
            offset = (safe % PAGE_SIZE).to(tl.int64)
            row_ptrs = KvCache + page * kv_page_stride + offset * ROW_BYTES

            sc_base = (row_ptrs + 512).to(tl.pointer_type(tl.float32))
            sk0 = tl.load(sc_base + 0, mask=valid, other=0.0).to(tl.bfloat16)
            sk1 = tl.load(sc_base + 1, mask=valid, other=0.0).to(tl.bfloat16)
            sv0 = tl.load(sc_base + 2, mask=valid, other=0.0).to(tl.bfloat16)
            sv1 = tl.load(sc_base + 3, mask=valid, other=0.0).to(tl.bfloat16)

            # Coalesced [BLOCK_N, 128] loads -> register transpose.
            k0_u8 = tl.load(row_ptrs[:, None] + half_dims[None, :], mask=valid[:, None], other=0)
            k1_u8 = tl.load(row_ptrs[:, None] + 128 + half_dims[None, :], mask=valid[:, None], other=0)
            k0 = k0_u8.to(tl.float8e4nv, bitcast=True).to(tl.bfloat16) * sk0[:, None]
            k1 = k1_u8.to(tl.float8e4nv, bitcast=True).to(tl.bfloat16) * sk1[:, None]

            scores = (tl.dot(q0, tl.trans(k0)) + tl.dot(q1, tl.trans(k1))) * SCALE_LOG2
            scores = tl.where(valid[None, :], scores, -1.0e20)

            following = tl.maximum(maximum, tl.max(scores, axis=1))
            alpha = tl.math.exp2(maximum - following)
            probs = tl.where(valid[None, :], tl.math.exp2(scores - following[:, None]), 0.0).to(
                tl.bfloat16
            )

            v0_u8 = tl.load(row_ptrs[:, None] + 256 + half_dims[None, :], mask=valid[:, None], other=0)
            v1_u8 = tl.load(row_ptrs[:, None] + 384 + half_dims[None, :], mask=valid[:, None], other=0)
            v0 = v0_u8.to(tl.float8e4nv, bitcast=True).to(tl.bfloat16) * sv0[:, None]
            v1 = v1_u8.to(tl.float8e4nv, bitcast=True).to(tl.bfloat16) * sv1[:, None]

            acc0 = acc0 * alpha[:, None] + tl.dot(probs, v0)
            acc1 = acc1 * alpha[:, None] + tl.dot(probs, v1)
            normalizer = normalizer * alpha + tl.sum(probs.to(tl.float32), axis=1)
            maximum = following

    attended = normalizer > 0.0
    lse = tl.where(
        attended, maximum + tl.math.log2(tl.maximum(normalizer, 1.0e-20)), -float("inf")
    )
    inv_norm = tl.where(attended, 1.0 / tl.maximum(normalizer, 1.0e-20), 0.0)
    tl.store(p_base + half_dims[None, :], acc0 * inv_norm[:, None], mask=h_mask[:, None])
    tl.store(p_base + 128 + half_dims[None, :], acc1 * inv_norm[:, None], mask=h_mask[:, None])
    tl.store(PartialLse + partial * Q_HEADS + heads, lse, mask=h_mask)


@triton.jit
def _merge_mqa_splits_kernel(
    PartialOut,
    PartialLse,
    Output,
    OutFp8,
    OutSf,
    output_row_stride,
    out_fp8_row_stride,
    Q_HEADS: tl.constexpr,
    ROWS: tl.constexpr,
    SPLITS: tl.constexpr,
    QUANTIZE_OUT: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    head = tl.program_id(1).to(tl.int64)

    if QUANTIZE_OUT and row >= ROWS:
        groups = head * 8 + tl.arange(0, 8)
        width_groups: tl.constexpr = Q_HEADS * 8
        sf_offs = (
            (groups % 4)
            + (groups // 4) * 512
            + (row % 32) * 16
            + ((row % 128) // 32) * 4
            + (row // 128) * 128 * width_groups
        )
        tl.store(OutSf + sf_offs, tl.zeros((8,), dtype=tl.uint8))
        return

    splits = tl.arange(0, SPLITS)
    dims = tl.arange(0, 256)
    partials = splits * ROWS + row
    lse = tl.load(PartialLse + partials * Q_HEADS + head)
    top = tl.max(lse, axis=0)
    weights = tl.where(top > -float("inf"), tl.math.exp2(lse - top), 0.0)
    denom = tl.sum(weights, axis=0)
    vals = tl.load(PartialOut + (partials[:, None] * Q_HEADS + head) * 256 + dims[None, :])
    merged = tl.sum(vals * weights[:, None], axis=0)
    merged = tl.where(denom > 0.0, merged / denom, 0.0)
    merged_bf = merged.to(Output.dtype.element_ty)
    tl.store(Output + row * output_row_stride + head * 256 + dims, merged_bf)

    if QUANTIZE_OUT:
        y = tl.reshape(merged_bf.to(tl.float32), (8, 32))
        bits = (tl.max(tl.abs(y), axis=1) * (1.0 / 448.0)).to(tl.int32, bitcast=True)
        exponent = (bits >> 23) & 0xFF
        mantissa = bits & 0x7FFFFF
        round_up = (mantissa != 0) & ((exponent != 0) | (mantissa > 0x400000))
        e8m0 = tl.minimum(exponent + round_up.to(tl.int32), 254)
        inv_scale = tl.where(e8m0 == 0, 0.0, ((254 - e8m0) << 23).to(tl.float32, bitcast=True))
        quant = tl.maximum(tl.minimum(y * inv_scale[:, None], 448.0), -448.0)
        tl.store(
            OutFp8 + row * out_fp8_row_stride + head * 256 + dims,
            tl.reshape(quant, (256,)).to(tl.float8e4nv, fp_downcast_rounding="rtne"),
        )
        groups = head * 8 + tl.arange(0, 8)
        width_groups: tl.constexpr = Q_HEADS * 8
        sf_offs = (
            (groups % 4)
            + (groups // 4) * 512
            + (row % 32) * 16
            + ((row % 128) // 32) * 4
            + (row // 128) * 128 * width_groups
        )
        tl.store(OutSf + sf_offs, e8m0.to(tl.uint8))


# ---------------------------------------------------------------------------
# DSA indexer prep, prefill tiled scoring, and long-context exact fallback
# ---------------------------------------------------------------------------


@triton.jit
def _indexer_qk_quant_write_kernel(
    q_ptr,
    w_ptr,
    k_ptr,
    q_fp8_ptr,
    w_out_ptr,
    kv_fused_ptr,
    slot_mapping_ptr,
    seq_lens_ptr,
    positions_ptr,
    requests_ptr,
    row_lengths_ptr,
    q_row_stride,
    w_row_stride,
    k_row_stride,
    page_stride,
    max_seq_len,
    weights_scale,
    q_amax_floor,
    k_amax_floor,
    NEXT_N: tl.constexpr,
    N_HEADS: tl.constexpr,
    N_HEADS_PAD: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    USE_POSITIONS: tl.constexpr,
):
    """Fused DSA indexer prep: Q quantize + weight scale + row_lengths + K planar page write."""
    row = tl.program_id(0).to(tl.int64)
    role = tl.program_id(1).to(tl.int64)
    cols = tl.arange(0, HEAD_DIM)

    # Last program along axis 1 quantizes K and writes the planar 132-byte index record.
    if role == N_HEADS_PAD:
        slot = tl.load(slot_mapping_ptr + row).to(tl.int64)
        if slot < 0:
            return
        k = tl.load(k_ptr + row * k_row_stride + cols).to(tl.float32)
        amax = tl.maximum(tl.max(tl.abs(k), axis=0), k_amax_floor)
        scale = amax / 448.0
        scale = ((scale.to(tl.uint32, bitcast=True) + 0x7FFFFF) & 0x7F800000).to(
            tl.float32, bitcast=True
        )
        inv_scale = tl.where(scale == 0.0, 0.0, 1.0 / scale)
        k_fp8 = tl.maximum(tl.minimum(k * inv_scale, 448.0), -448.0).to(tl.float8e4nv)
        page = slot // PAGE_SIZE
        offset = slot % PAGE_SIZE
        page_base = kv_fused_ptr + page * page_stride
        tl.store(page_base + offset * HEAD_DIM + cols, k_fp8.to(tl.uint8, bitcast=True))
        scales_base = (page_base + PAGE_SIZE * HEAD_DIM).to(tl.pointer_type(tl.float32))
        tl.store(scales_base + offset, scale)
        return

    if role == 0:
        if USE_POSITIONS:
            req_id = tl.load(requests_ptr + row)
            pos = tl.load(positions_ptr + row)
            vis = tl.where(req_id >= 0, tl.minimum(pos + 1, max_seq_len), 0)
        else:
            req = row // NEXT_N
            slot_in_req = row % NEXT_N
            vis = tl.load(seq_lens_ptr + req) - (NEXT_N - 1 - slot_in_req)
        tl.store(row_lengths_ptr + row, tl.maximum(vis, 0))
    if role >= N_HEADS:
        tl.store(
            q_fp8_ptr + (row * N_HEADS_PAD + role) * HEAD_DIM + cols,
            tl.zeros((HEAD_DIM,), dtype=tl.float8e4nv),
        )
        tl.store(w_out_ptr + row * N_HEADS_PAD + role, 0.0)
        return
    q = tl.load(q_ptr + row * q_row_stride + role * HEAD_DIM + cols).to(tl.float32)
    amax = tl.maximum(tl.max(tl.abs(q), axis=0), q_amax_floor)
    scale = amax / 448.0
    scale = ((scale.to(tl.uint32, bitcast=True) + 0x7FFFFF) & 0x7F800000).to(
        tl.float32, bitcast=True
    )
    inv_scale = tl.where(scale == 0.0, 0.0, 1.0 / scale)
    q_fp8 = tl.maximum(tl.minimum(q * inv_scale, 448.0), -448.0).to(tl.float8e4nv)
    tl.store(q_fp8_ptr + (row * N_HEADS_PAD + role) * HEAD_DIM + cols, q_fp8)
    w = tl.load(w_ptr + row * w_row_stride + role).to(tl.float32)
    tl.store(w_out_ptr + row * N_HEADS_PAD + role, w * scale * weights_scale)


@triton.jit
def _indexer_k_quant_write_planar_kernel(
    k_ptr,
    k_row_stride,
    kv_fused_ptr,
    page_stride,
    slot_mapping_ptr,
    amax_floor,
    PAGE_SIZE: tl.constexpr,
    HEAD_DIM: tl.constexpr,
):
    token = tl.program_id(0).to(tl.int64)
    slot = tl.load(slot_mapping_ptr + token).to(tl.int64)
    if slot < 0:
        return
    cols = tl.arange(0, HEAD_DIM)
    k = tl.load(k_ptr + token * k_row_stride + cols).to(tl.float32)
    amax = tl.maximum(tl.max(tl.abs(k), axis=0), amax_floor)
    scale = amax / 448.0
    scale = ((scale.to(tl.uint32, bitcast=True) + 0x7FFFFF) & 0x7F800000).to(
        tl.float32, bitcast=True
    )
    inv_scale = tl.where(scale == 0.0, 0.0, 1.0 / scale)
    k_fp8 = tl.maximum(tl.minimum(k * inv_scale, 448.0), -448.0).to(tl.float8e4nv)
    page = slot // PAGE_SIZE
    offset = slot % PAGE_SIZE
    page_base = kv_fused_ptr + page * page_stride
    tl.store(page_base + offset * HEAD_DIM + cols, k_fp8.to(tl.uint8, bitcast=True))
    scales_base = (page_base + PAGE_SIZE * HEAD_DIM).to(tl.pointer_type(tl.float32))
    tl.store(scales_base + offset, scale)


@triton.jit
def _prefill_classify_rows_kernel(
    RowLengths,
    WinRowLengths,
    HasLong,
    T,
    WIN_COLS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Partition prefill rows into <= WIN_COLS (fast window path) vs > WIN_COLS (long path)."""
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < T
    rl = tl.load(RowLengths + offs, mask=mask, other=0)
    is_long = mask & (rl > WIN_COLS)
    win_rl = tl.where(rl <= WIN_COLS, rl, 0)
    tl.store(WinRowLengths + offs, win_rl, mask=mask)
    if tl.max(is_long.to(tl.int32), axis=0) > 0:
        tl.atomic_max(HasLong, 1)


@triton.jit
def _prefill_idx_score_win_kernel(
    Q_fp8,
    W_fp32,
    KvFused,
    BlockTable,
    RowLengths,
    LogitsOut,
    kv_page_stride,
    q_chunk_start,
    q_chunk_rows,
    T,
    logits_row_stride,
    TABLE_WIDTH: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    N_HEADS: tl.constexpr,
    N_HEADS_PAD: tl.constexpr,
    TOPK: tl.constexpr,
    WIN_COLS: tl.constexpr,
    BLOCK_Q: tl.constexpr,
    SPLIT_K: tl.constexpr,
):
    """FP8 Tensor-Core tiled prefill indexer scoring into a bounded [CHUNK_Q, WIN_COLS] window.

    Skips tiles whose active rows all satisfy ``row_len <= TOPK`` (no scoring needed) or
    ``row_len > WIN_COLS`` (deferred to the long-context exact path).
    """
    q_tile = tl.program_id(0)
    split = tl.program_id(1)
    local_q = q_tile * BLOCK_Q
    q_start = q_chunk_start + local_q
    q_offs = tl.arange(0, BLOCK_Q)
    d_offs = tl.arange(0, 128)
    k_offs = tl.arange(0, PAGE_SIZE)

    q_rows = q_start + q_offs
    q_valid = (local_q + q_offs < q_chunk_rows) & (q_rows < T)
    row_lens = tl.load(RowLengths + q_rows, mask=q_valid, other=0)
    win_lens = tl.where(row_lens <= WIN_COLS, row_lens, 0)
    max_len = tl.max(win_lens, axis=0)
    if max_len <= TOPK:
        return

    total_pages = tl.cdiv(max_len, PAGE_SIZE)
    pps = tl.cdiv(total_pages, SPLIT_K)
    p_beg = split * pps
    p_end = tl.minimum(p_beg + pps, total_pages)
    if p_beg >= p_end:
        return

    local_rows = local_q + q_offs
    q_base = Q_fp8 + q_rows[:, None].to(tl.int64) * (N_HEADS_PAD * 128) + d_offs[None, :]
    w_base = W_fp32 + q_rows.to(tl.int64) * N_HEADS_PAD

    if N_HEADS == 4:
        q0 = tl.load(q_base + 0 * 128, mask=q_valid[:, None], other=0.0)
        q1 = tl.load(q_base + 1 * 128, mask=q_valid[:, None], other=0.0)
        q2 = tl.load(q_base + 2 * 128, mask=q_valid[:, None], other=0.0)
        q3 = tl.load(q_base + 3 * 128, mask=q_valid[:, None], other=0.0)
        w0 = tl.load(w_base + 0, mask=q_valid, other=0.0)[:, None]
        w1 = tl.load(w_base + 1, mask=q_valid, other=0.0)[:, None]
        w2 = tl.load(w_base + 2, mask=q_valid, other=0.0)[:, None]
        w3 = tl.load(w_base + 3, mask=q_valid, other=0.0)[:, None]
        for lp in range(p_beg, p_end):
            page = tl.maximum(tl.load(BlockTable + tl.minimum(lp, TABLE_WIDTH - 1)).to(tl.int64), 0)
            page_base = KvFused + page * kv_page_stride
            k_t = tl.trans(
                tl.load(
                    page_base + k_offs[:, None] * 128 + d_offs[None, :],
                    eviction_policy="evict_last",
                ).to(tl.float8e4nv, bitcast=True)
            )
            k_sc = tl.load((page_base + PAGE_SIZE * 128).to(tl.pointer_type(tl.float32)) + k_offs)
            scores = (
                tl.maximum(tl.dot(q0, k_t, out_dtype=tl.float32), 0.0) * w0
                + tl.maximum(tl.dot(q1, k_t, out_dtype=tl.float32), 0.0) * w1
                + tl.maximum(tl.dot(q2, k_t, out_dtype=tl.float32), 0.0) * w2
                + tl.maximum(tl.dot(q3, k_t, out_dtype=tl.float32), 0.0) * w3
            ) * k_sc[None, :]
            tl.store(
                LogitsOut
                + local_rows[:, None].to(tl.int64) * logits_row_stride
                + lp * PAGE_SIZE
                + k_offs[None, :],
                scores,
                mask=q_valid[:, None],
                eviction_policy="evict_first",
            )
    elif N_HEADS == 8:
        q0 = tl.load(q_base + 0 * 128, mask=q_valid[:, None], other=0.0)
        q1 = tl.load(q_base + 1 * 128, mask=q_valid[:, None], other=0.0)
        q2 = tl.load(q_base + 2 * 128, mask=q_valid[:, None], other=0.0)
        q3 = tl.load(q_base + 3 * 128, mask=q_valid[:, None], other=0.0)
        q4 = tl.load(q_base + 4 * 128, mask=q_valid[:, None], other=0.0)
        q5 = tl.load(q_base + 5 * 128, mask=q_valid[:, None], other=0.0)
        q6 = tl.load(q_base + 6 * 128, mask=q_valid[:, None], other=0.0)
        q7 = tl.load(q_base + 7 * 128, mask=q_valid[:, None], other=0.0)
        w0 = tl.load(w_base + 0, mask=q_valid, other=0.0)[:, None]
        w1 = tl.load(w_base + 1, mask=q_valid, other=0.0)[:, None]
        w2 = tl.load(w_base + 2, mask=q_valid, other=0.0)[:, None]
        w3 = tl.load(w_base + 3, mask=q_valid, other=0.0)[:, None]
        w4 = tl.load(w_base + 4, mask=q_valid, other=0.0)[:, None]
        w5 = tl.load(w_base + 5, mask=q_valid, other=0.0)[:, None]
        w6 = tl.load(w_base + 6, mask=q_valid, other=0.0)[:, None]
        w7 = tl.load(w_base + 7, mask=q_valid, other=0.0)[:, None]
        for lp in range(p_beg, p_end):
            page = tl.maximum(tl.load(BlockTable + tl.minimum(lp, TABLE_WIDTH - 1)).to(tl.int64), 0)
            page_base = KvFused + page * kv_page_stride
            k_t = tl.trans(
                tl.load(
                    page_base + k_offs[:, None] * 128 + d_offs[None, :],
                    eviction_policy="evict_last",
                ).to(tl.float8e4nv, bitcast=True)
            )
            k_sc = tl.load((page_base + PAGE_SIZE * 128).to(tl.pointer_type(tl.float32)) + k_offs)
            scores = (
                tl.maximum(tl.dot(q0, k_t, out_dtype=tl.float32), 0.0) * w0
                + tl.maximum(tl.dot(q1, k_t, out_dtype=tl.float32), 0.0) * w1
                + tl.maximum(tl.dot(q2, k_t, out_dtype=tl.float32), 0.0) * w2
                + tl.maximum(tl.dot(q3, k_t, out_dtype=tl.float32), 0.0) * w3
                + tl.maximum(tl.dot(q4, k_t, out_dtype=tl.float32), 0.0) * w4
                + tl.maximum(tl.dot(q5, k_t, out_dtype=tl.float32), 0.0) * w5
                + tl.maximum(tl.dot(q6, k_t, out_dtype=tl.float32), 0.0) * w6
                + tl.maximum(tl.dot(q7, k_t, out_dtype=tl.float32), 0.0) * w7
            ) * k_sc[None, :]
            tl.store(
                LogitsOut
                + local_rows[:, None].to(tl.int64) * logits_row_stride
                + lp * PAGE_SIZE
                + k_offs[None, :],
                scores,
                mask=q_valid[:, None],
                eviction_policy="evict_first",
            )
    else:
        for lp in range(p_beg, p_end):
            page = tl.maximum(tl.load(BlockTable + tl.minimum(lp, TABLE_WIDTH - 1)).to(tl.int64), 0)
            page_base = KvFused + page * kv_page_stride
            k_t = tl.trans(
                tl.load(
                    page_base + k_offs[:, None] * 128 + d_offs[None, :],
                    eviction_policy="evict_last",
                ).to(tl.float8e4nv, bitcast=True)
            )
            k_sc = tl.load((page_base + PAGE_SIZE * 128).to(tl.pointer_type(tl.float32)) + k_offs)
            scores = tl.zeros((BLOCK_Q, PAGE_SIZE), dtype=tl.float32)
            for h in tl.static_range(N_HEADS):
                q_h = tl.load(q_base + h * 128, mask=q_valid[:, None], other=0.0)
                w_h = tl.load(w_base + h, mask=q_valid, other=0.0)[:, None]
                scores += tl.maximum(tl.dot(q_h, k_t, out_dtype=tl.float32), 0.0) * w_h
            scores = scores * k_sc[None, :]
            tl.store(
                LogitsOut
                + local_rows[:, None].to(tl.int64) * logits_row_stride
                + lp * PAGE_SIZE
                + k_offs[None, :],
                scores,
                mask=q_valid[:, None],
                eviction_policy="evict_first",
            )


@triton.jit
def _prefill_long_probe_kernel(
    Q_fp8,
    W_fp32,
    KvFused,
    BlockTable,
    RowLengths,
    HasLong,
    ProbeBuf,
    kv_page_stride,
    T,
    TABLE_WIDTH: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    N_HEADS: tl.constexpr,
    N_HEADS_PAD: tl.constexpr,
    WIN_COLS: tl.constexpr,
    BLOCK_Q: tl.constexpr,
    SAMPLE_PAGES: tl.constexpr,
):
    """Strided probe for prefill rows exceeding WIN_COLS; returns immediately when HasLong == 0."""
    if tl.load(HasLong) == 0:
        return
    tile_id = tl.program_id(0)
    q_start = tile_id * BLOCK_Q
    q_offs = tl.arange(0, BLOCK_Q)
    d_offs = tl.arange(0, 128)
    k_offs = tl.arange(0, PAGE_SIZE)

    q_rows = q_start + q_offs
    q_valid = q_rows < T
    row_lens = tl.load(RowLengths + q_rows, mask=q_valid, other=0)
    max_len = tl.max(row_lens, axis=0)
    if max_len <= WIN_COLS:
        return

    q_base = Q_fp8 + q_rows[:, None].to(tl.int64) * (N_HEADS_PAD * 128) + d_offs[None, :]
    w_base = W_fp32 + q_rows.to(tl.int64) * N_HEADS_PAD
    total_pages = tl.cdiv(max_len, PAGE_SIZE)
    sample_n: tl.constexpr = SAMPLE_PAGES * PAGE_SIZE

    for sp in range(0, SAMPLE_PAGES):
        lp = (sp * total_pages) // SAMPLE_PAGES
        k_pos = lp * PAGE_SIZE + k_offs
        page = tl.maximum(tl.load(BlockTable + tl.minimum(lp, TABLE_WIDTH - 1)).to(tl.int64), 0)
        page_base = KvFused + page * kv_page_stride
        k_t = tl.trans(
            tl.load(page_base + k_offs[:, None] * 128 + d_offs[None, :]).to(
                tl.float8e4nv, bitcast=True
            )
        )
        k_sc = tl.load((page_base + PAGE_SIZE * 128).to(tl.pointer_type(tl.float32)) + k_offs)
        scores = tl.zeros((BLOCK_Q, PAGE_SIZE), dtype=tl.float32)
        for h in tl.static_range(N_HEADS):
            q_h = tl.load(q_base + h * 128, mask=q_valid[:, None], other=0.0)
            w_h = tl.load(w_base + h, mask=q_valid, other=0.0)[:, None]
            scores += tl.maximum(tl.dot(q_h, k_t, out_dtype=tl.float32), 0.0) * w_h
        scores = scores * k_sc[None, :]
        s_clean = tl.where(scores == 0.0, 0.0, scores)
        bits = s_clean.to(tl.uint32, bitcast=True)
        u = tl.where((bits & 0x80000000) != 0, ~bits, bits ^ 0x80000000)
        valid_k = k_pos[None, :] < row_lens[:, None]
        u = tl.where(valid_k, u, tl.full([], 0, dtype=tl.uint32))
        tl.store(
            ProbeBuf + q_rows[:, None].to(tl.int64) * sample_n + sp * PAGE_SIZE + k_offs[None, :],
            u,
            mask=q_valid[:, None],
        )


@triton.jit
def _prefill_long_select_tau_kernel(
    ProbeBuf,
    RowLengths,
    HasLong,
    RowTau,
    T,
    TOPK: tl.constexpr,
    WIN_COLS: tl.constexpr,
    SAMPLE_N: tl.constexpr,
):
    if tl.load(HasLong) == 0:
        return
    r = tl.program_id(0)
    if r >= T:
        return
    rl = tl.load(RowLengths + r)
    if rl <= WIN_COLS:
        return
    offs = tl.arange(0, SAMPLE_N)
    vals = tl.load(ProbeBuf + r.to(tl.int64) * SAMPLE_N + offs)
    sorted_vals = tl.sort(vals, descending=True)
    f = tl.minimum(0.95, (1.35 * TOPK + 384.0) / rl.to(tl.float32))
    rank = tl.minimum(SAMPLE_N - 1, tl.maximum(1, (f * SAMPLE_N).to(tl.int32)))
    tau = tl.sum(tl.where(offs == rank, sorted_vals, tl.full([], 0, dtype=tl.uint32)), axis=0)
    tl.store(RowTau + r, tau)


@triton.jit
def _prefill_long_filter_chunk_kernel(
    Q_fp8,
    W_fp32,
    KvFused,
    BlockTable,
    RowLengths,
    HasLong,
    RowTau,
    CandBuf,
    RowBufLen,
    RowGtCnt,
    kv_page_stride,
    q_chunk_start,
    q_chunk_rows,
    T,
    TABLE_WIDTH: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    N_HEADS: tl.constexpr,
    N_HEADS_PAD: tl.constexpr,
    TOPK: tl.constexpr,
    WIN_COLS: tl.constexpr,
    BLOCK_Q: tl.constexpr,
    SPLIT_K: tl.constexpr,
    CAND_CAP: tl.constexpr,
):
    if tl.load(HasLong) == 0:
        return
    q_tile = tl.program_id(0)
    split = tl.program_id(1)
    local_q = q_tile * BLOCK_Q
    q_start = q_chunk_start + local_q
    q_offs = tl.arange(0, BLOCK_Q)
    d_offs = tl.arange(0, 128)
    k_offs = tl.arange(0, PAGE_SIZE)

    q_rows = q_start + q_offs
    q_valid = (local_q + q_offs < q_chunk_rows) & (q_rows < T)
    row_lens = tl.load(RowLengths + q_rows, mask=q_valid, other=0)
    max_len = tl.max(row_lens, axis=0)
    if max_len <= WIN_COLS:
        return

    total_pages = tl.cdiv(max_len, PAGE_SIZE)
    pps = tl.cdiv(total_pages, SPLIT_K)
    p_beg = split * pps
    p_end = tl.minimum(p_beg + pps, total_pages)
    if p_beg >= p_end:
        return

    tau_u = tl.load(RowTau + q_rows, mask=q_valid, other=0)
    q_base = Q_fp8 + q_rows[:, None].to(tl.int64) * (N_HEADS_PAD * 128) + d_offs[None, :]
    w_base = W_fp32 + q_rows.to(tl.int64) * N_HEADS_PAD
    local_rows = local_q + q_offs
    gt_total = tl.zeros((BLOCK_Q,), dtype=tl.int32)

    if N_HEADS == 4:
        q0 = tl.load(q_base + 0 * 128, mask=q_valid[:, None], other=0.0)
        q1 = tl.load(q_base + 1 * 128, mask=q_valid[:, None], other=0.0)
        q2 = tl.load(q_base + 2 * 128, mask=q_valid[:, None], other=0.0)
        q3 = tl.load(q_base + 3 * 128, mask=q_valid[:, None], other=0.0)
        w0 = tl.load(w_base + 0, mask=q_valid, other=0.0)[:, None]
        w1 = tl.load(w_base + 1, mask=q_valid, other=0.0)[:, None]
        w2 = tl.load(w_base + 2, mask=q_valid, other=0.0)[:, None]
        w3 = tl.load(w_base + 3, mask=q_valid, other=0.0)[:, None]
        for lp in range(p_beg, p_end):
            k_pos = lp * PAGE_SIZE + k_offs
            page = tl.maximum(tl.load(BlockTable + tl.minimum(lp, TABLE_WIDTH - 1)).to(tl.int64), 0)
            page_base = KvFused + page * kv_page_stride
            k_t = tl.trans(
                tl.load(
                    page_base + k_offs[:, None] * 128 + d_offs[None, :],
                    eviction_policy="evict_last",
                ).to(tl.float8e4nv, bitcast=True)
            )
            k_sc = tl.load((page_base + PAGE_SIZE * 128).to(tl.pointer_type(tl.float32)) + k_offs)
            scores = (
                tl.maximum(tl.dot(q0, k_t, out_dtype=tl.float32), 0.0) * w0
                + tl.maximum(tl.dot(q1, k_t, out_dtype=tl.float32), 0.0) * w1
                + tl.maximum(tl.dot(q2, k_t, out_dtype=tl.float32), 0.0) * w2
                + tl.maximum(tl.dot(q3, k_t, out_dtype=tl.float32), 0.0) * w3
            ) * k_sc[None, :]
            s_clean = tl.where(scores == 0.0, 0.0, scores)
            bits = s_clean.to(tl.uint32, bitcast=True)
            u = tl.where((bits & 0x80000000) != 0, ~bits, bits ^ 0x80000000)

            valid_k = (k_pos[None, :] < row_lens[:, None]) & (row_lens[:, None] > WIN_COLS)
            gt_mask = valid_k & (u > tau_u[:, None])
            accept = valid_k & (u >= tau_u[:, None])
            gt_total += tl.sum(gt_mask.to(tl.int32), axis=1)
            acc_cnt = tl.sum(accept.to(tl.int32), axis=1)
            if tl.max(acc_cnt, axis=0) > 0:
                base_pos = tl.atomic_add(
                    RowBufLen + local_rows, acc_cnt, mask=q_valid & (acc_cnt > 0)
                )
                lpos = tl.cumsum(accept.to(tl.int32), axis=1) - 1
                wpos = base_pos[:, None] + lpos
                smask = accept & (wpos < CAND_CAP)
                packed = (u.to(tl.uint64) << 32) | k_pos[None, :].to(tl.uint64)
                tl.store(
                    CandBuf + local_rows[:, None].to(tl.int64) * CAND_CAP + wpos.to(tl.int64),
                    packed,
                    mask=smask,
                )
    elif N_HEADS == 8:
        q0 = tl.load(q_base + 0 * 128, mask=q_valid[:, None], other=0.0)
        q1 = tl.load(q_base + 1 * 128, mask=q_valid[:, None], other=0.0)
        q2 = tl.load(q_base + 2 * 128, mask=q_valid[:, None], other=0.0)
        q3 = tl.load(q_base + 3 * 128, mask=q_valid[:, None], other=0.0)
        q4 = tl.load(q_base + 4 * 128, mask=q_valid[:, None], other=0.0)
        q5 = tl.load(q_base + 5 * 128, mask=q_valid[:, None], other=0.0)
        q6 = tl.load(q_base + 6 * 128, mask=q_valid[:, None], other=0.0)
        q7 = tl.load(q_base + 7 * 128, mask=q_valid[:, None], other=0.0)
        w0 = tl.load(w_base + 0, mask=q_valid, other=0.0)[:, None]
        w1 = tl.load(w_base + 1, mask=q_valid, other=0.0)[:, None]
        w2 = tl.load(w_base + 2, mask=q_valid, other=0.0)[:, None]
        w3 = tl.load(w_base + 3, mask=q_valid, other=0.0)[:, None]
        w4 = tl.load(w_base + 4, mask=q_valid, other=0.0)[:, None]
        w5 = tl.load(w_base + 5, mask=q_valid, other=0.0)[:, None]
        w6 = tl.load(w_base + 6, mask=q_valid, other=0.0)[:, None]
        w7 = tl.load(w_base + 7, mask=q_valid, other=0.0)[:, None]
        for lp in range(p_beg, p_end):
            k_pos = lp * PAGE_SIZE + k_offs
            page = tl.maximum(tl.load(BlockTable + tl.minimum(lp, TABLE_WIDTH - 1)).to(tl.int64), 0)
            page_base = KvFused + page * kv_page_stride
            k_t = tl.trans(
                tl.load(
                    page_base + k_offs[:, None] * 128 + d_offs[None, :],
                    eviction_policy="evict_last",
                ).to(tl.float8e4nv, bitcast=True)
            )
            k_sc = tl.load((page_base + PAGE_SIZE * 128).to(tl.pointer_type(tl.float32)) + k_offs)
            scores = (
                tl.maximum(tl.dot(q0, k_t, out_dtype=tl.float32), 0.0) * w0
                + tl.maximum(tl.dot(q1, k_t, out_dtype=tl.float32), 0.0) * w1
                + tl.maximum(tl.dot(q2, k_t, out_dtype=tl.float32), 0.0) * w2
                + tl.maximum(tl.dot(q3, k_t, out_dtype=tl.float32), 0.0) * w3
                + tl.maximum(tl.dot(q4, k_t, out_dtype=tl.float32), 0.0) * w4
                + tl.maximum(tl.dot(q5, k_t, out_dtype=tl.float32), 0.0) * w5
                + tl.maximum(tl.dot(q6, k_t, out_dtype=tl.float32), 0.0) * w6
                + tl.maximum(tl.dot(q7, k_t, out_dtype=tl.float32), 0.0) * w7
            ) * k_sc[None, :]
            s_clean = tl.where(scores == 0.0, 0.0, scores)
            bits = s_clean.to(tl.uint32, bitcast=True)
            u = tl.where((bits & 0x80000000) != 0, ~bits, bits ^ 0x80000000)

            valid_k = (k_pos[None, :] < row_lens[:, None]) & (row_lens[:, None] > WIN_COLS)
            gt_mask = valid_k & (u > tau_u[:, None])
            accept = valid_k & (u >= tau_u[:, None])
            gt_total += tl.sum(gt_mask.to(tl.int32), axis=1)
            acc_cnt = tl.sum(accept.to(tl.int32), axis=1)
            if tl.max(acc_cnt, axis=0) > 0:
                base_pos = tl.atomic_add(
                    RowBufLen + local_rows, acc_cnt, mask=q_valid & (acc_cnt > 0)
                )
                lpos = tl.cumsum(accept.to(tl.int32), axis=1) - 1
                wpos = base_pos[:, None] + lpos
                smask = accept & (wpos < CAND_CAP)
                packed = (u.to(tl.uint64) << 32) | k_pos[None, :].to(tl.uint64)
                tl.store(
                    CandBuf + local_rows[:, None].to(tl.int64) * CAND_CAP + wpos.to(tl.int64),
                    packed,
                    mask=smask,
                )
    else:
        for lp in range(p_beg, p_end):
            k_pos = lp * PAGE_SIZE + k_offs
            page = tl.maximum(tl.load(BlockTable + tl.minimum(lp, TABLE_WIDTH - 1)).to(tl.int64), 0)
            page_base = KvFused + page * kv_page_stride
            k_t = tl.trans(
                tl.load(
                    page_base + k_offs[:, None] * 128 + d_offs[None, :],
                    eviction_policy="evict_last",
                ).to(tl.float8e4nv, bitcast=True)
            )
            k_sc = tl.load((page_base + PAGE_SIZE * 128).to(tl.pointer_type(tl.float32)) + k_offs)
            scores = tl.zeros((BLOCK_Q, PAGE_SIZE), dtype=tl.float32)
            for h in tl.static_range(N_HEADS):
                q_h = tl.load(q_base + h * 128, mask=q_valid[:, None], other=0.0)
                w_h = tl.load(w_base + h, mask=q_valid, other=0.0)[:, None]
                scores += tl.maximum(tl.dot(q_h, k_t, out_dtype=tl.float32), 0.0) * w_h
            scores = scores * k_sc[None, :]
            s_clean = tl.where(scores == 0.0, 0.0, scores)
            bits = s_clean.to(tl.uint32, bitcast=True)
            u = tl.where((bits & 0x80000000) != 0, ~bits, bits ^ 0x80000000)

            valid_k = (k_pos[None, :] < row_lens[:, None]) & (row_lens[:, None] > WIN_COLS)
            gt_mask = valid_k & (u > tau_u[:, None])
            accept = valid_k & (u >= tau_u[:, None])
            gt_total += tl.sum(gt_mask.to(tl.int32), axis=1)
            acc_cnt = tl.sum(accept.to(tl.int32), axis=1)
            if tl.max(acc_cnt, axis=0) > 0:
                base_pos = tl.atomic_add(
                    RowBufLen + local_rows, acc_cnt, mask=q_valid & (acc_cnt > 0)
                )
                lpos = tl.cumsum(accept.to(tl.int32), axis=1) - 1
                wpos = base_pos[:, None] + lpos
                smask = accept & (wpos < CAND_CAP)
                packed = (u.to(tl.uint64) << 32) | k_pos[None, :].to(tl.uint64)
                tl.store(
                    CandBuf + local_rows[:, None].to(tl.int64) * CAND_CAP + wpos.to(tl.int64),
                    packed,
                    mask=smask,
                )

    tl.atomic_add(RowGtCnt + local_rows, gt_total, mask=q_valid & (gt_total > 0))


@triton.jit
def _prefill_long_finalize_chunk_kernel(
    Q_fp8,
    W_fp32,
    KvFused,
    BlockTable,
    RowLengths,
    HasLong,
    CandBuf,
    RowBufLen,
    RowGtCnt,
    OutIdx,
    kv_page_stride,
    q_chunk_start,
    q_chunk_rows,
    T,
    TABLE_WIDTH: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    N_HEADS: tl.constexpr,
    N_HEADS_PAD: tl.constexpr,
    TOPK: tl.constexpr,
    WIN_COLS: tl.constexpr,
    CAND_CAP: tl.constexpr,
):
    """Finalize exact top-K for rows exceeding WIN_COLS (with single-row streaming fallback)."""
    if tl.load(HasLong) == 0:
        return
    local_r = tl.program_id(0)
    r = q_chunk_start + local_r
    if (local_r >= q_chunk_rows) | (r >= T):
        return
    rl = tl.load(RowLengths + r)
    if rl <= WIN_COLS:
        return

    gt_cnt = tl.load(RowGtCnt + local_r)
    buf_len = tl.load(RowBufLen + local_r)
    cand_offs = tl.arange(0, CAND_CAP)
    row_cand = CandBuf + local_r.to(tl.int64) * CAND_CAP

    if (buf_len <= CAND_CAP) & (buf_len >= TOPK):
        n_valid = tl.minimum(buf_len, CAND_CAP)
        vals = tl.load(row_cand + cand_offs, mask=cand_offs < n_valid, other=0)
        sorted_vals = tl.sort(vals, descending=True)
        out_idx = (sorted_vals & 0xFFFFFFFF).to(tl.int32)
        tl.store(OutIdx + r.to(tl.int64) * TOPK + cand_offs, out_idx, mask=cand_offs < TOPK)
        return

    # Exact streaming threshold-prune fallback for adversarial score distributions.
    d_offs = tl.arange(0, 128)
    k_offs = tl.arange(0, PAGE_SIZE)
    cur_len = 0
    tau_fb = tl.full([], 0, dtype=tl.uint32)
    has_tau_fb = 0
    min_u_fb = tl.full([], 0xFFFFFFFF, dtype=tl.uint32)
    total_pages = tl.cdiv(rl, PAGE_SIZE)
    PRUNE_AT: tl.constexpr = CAND_CAP - PAGE_SIZE

    for lp in range(0, total_pages):
        k_pos = lp * PAGE_SIZE + k_offs
        page = tl.maximum(tl.load(BlockTable + tl.minimum(lp, TABLE_WIDTH - 1)).to(tl.int64), 0)
        page_base = KvFused + page * kv_page_stride
        k_f = (
            tl.load(page_base + k_offs[:, None] * 128 + d_offs[None, :])
            .to(tl.float8e4nv, bitcast=True)
            .to(tl.float32)
        )
        k_sc = tl.load((page_base + PAGE_SIZE * 128).to(tl.pointer_type(tl.float32)) + k_offs)
        scores = tl.zeros((PAGE_SIZE,), dtype=tl.float32)
        for h in tl.static_range(N_HEADS):
            qh = tl.load(Q_fp8 + (r.to(tl.int64) * N_HEADS_PAD + h) * 128 + d_offs).to(tl.float32)
            wh = tl.load(W_fp32 + r.to(tl.int64) * N_HEADS_PAD + h)
            scores += tl.maximum(tl.sum(k_f * qh[None, :], axis=1), 0.0) * wh
        scores = scores * k_sc
        s_clean = tl.where(scores == 0.0, 0.0, scores)
        bits = s_clean.to(tl.uint32, bitcast=True)
        u = tl.where((bits & 0x80000000) != 0, ~bits, bits ^ 0x80000000)
        valid_k = k_pos < rl
        accept = valid_k & ((has_tau_fb == 0) | (u > tau_fb))
        cnt = tl.sum(accept.to(tl.int32), axis=0)
        if cnt > 0:
            lpos = tl.cumsum(accept.to(tl.int32), axis=0) - 1
            packed = (u.to(tl.uint64) << 32) | k_pos.to(tl.uint64)
            tl.store(row_cand + cur_len + lpos, packed, mask=accept)
            cur_len += cnt
        if has_tau_fb == 0:
            min_u_fb = tl.minimum(min_u_fb, tl.min(tl.where(valid_k, u, 0xFFFFFFFF), axis=0))
            if cur_len >= TOPK:
                tau_fb = min_u_fb
                has_tau_fb = 1
        if cur_len >= PRUNE_AT:
            vals_p = tl.load(row_cand + cand_offs, mask=cand_offs < cur_len, other=0)
            sorted_p = tl.sort(vals_p, descending=True)
            tl.store(row_cand + cand_offs, sorted_p, mask=cand_offs < TOPK)
            tau_fb = tl.sum(
                tl.where(
                    cand_offs == (TOPK - 1),
                    (sorted_p >> 32).to(tl.uint32),
                    tl.full([], 0, dtype=tl.uint32),
                ),
                axis=0,
            )
            cur_len = TOPK

    vals_f = tl.load(row_cand + cand_offs, mask=cand_offs < cur_len, other=0)
    sorted_f = tl.sort(vals_f, descending=True)
    out_idx_f = (sorted_f & 0xFFFFFFFF).to(tl.int32)
    tl.store(OutIdx + r.to(tl.int64) * TOPK + cand_offs, out_idx_f, mask=cand_offs < TOPK)


# ---------------------------------------------------------------------------
# Prepared host wrappers (zero allocations during __call__, CUDA-graph safe)
# ---------------------------------------------------------------------------


class PreparedFp8MqaKvWrite:
    """Prepared Triton writer for 528-byte ``fp8_ds_mla`` paged KV cache rows."""

    def __init__(
        self,
        key: torch.Tensor,
        value: torch.Tensor,
        kv_cache: torch.Tensor,
        slot_mapping: torch.Tensor,
        *,
        scale_floor: float = 0.0,
    ) -> None:
        if key.ndim != 2 or key.shape[1] != _HEAD_DIM or value.shape != key.shape:
            raise ValueError(f"Expected key and value [tokens, {_HEAD_DIM}]")
        if kv_cache.ndim != 3 or kv_cache.dtype != torch.uint8 or kv_cache.shape[2] != FP8_MQA_ROW_BYTES:
            raise ValueError(f"Expected uint8 kv_cache [pages, page_size, {FP8_MQA_ROW_BYTES}]")
        if slot_mapping.shape != (key.shape[0],) or slot_mapping.dtype != torch.int32:
            raise ValueError("Expected int32 slot_mapping [tokens]")

        self.grid = (key.shape[0], 1, 1)
        self.options = {"HEAD_DIM": _HEAD_DIM, "GROUP": _GROUP, "ROW_BYTES": FP8_MQA_ROW_BYTES}
        self._args = (
            key,
            value,
            key.stride(0),
            value.stride(0),
            kv_cache,
            kv_cache.stride(0),
            slot_mapping,
            kv_cache.shape[1],
            float(448.0 * scale_floor),
        )
        self.compiled = warmup_triton(
            _write_fp8_mqa_kv_kernel,
            self._args,
            self.grid,
            num_warps=1,
            **self.options,
        )

    def __call__(self) -> None:
        launch_triton(
            _write_fp8_mqa_kv_kernel,
            self.compiled,
            self._args,
            self.grid,
            num_warps=1,
            **self.options,
        )


class PreparedFp8MqaAndIndexerPrep:
    """Single-launch fused MQA KV page writer + indexer K LayerNorm/quant + indexer Q/W prep.

    Replaces the three-kernel sequence (``PreparedFp8MqaKvWrite``, ``PreparedLayerNorm`` on
    ``idx_k``, and ``_indexer_qk_quant_write_kernel``) without materializing ``idx_k_norm``
    in global memory. Supports both full preparation (``cache_only=False``) and cache-only
    writes (``cache_only=True``, for MTP prefill absorb) on the same prepared instance.
    """

    def __init__(
        self,
        mqa_k: torch.Tensor,
        mqa_v: torch.Tensor,
        mqa_kv_cache: torch.Tensor,
        idx_k_raw: torch.Tensor,
        k_norm_w: torch.Tensor,
        k_norm_b: torch.Tensor,
        idx_kv_fused: torch.Tensor,
        slot_mapping: torch.Tensor,
        *,
        idx_q: torch.Tensor | None = None,
        idx_w: torch.Tensor | None = None,
        q_fp8_out: torch.Tensor | None = None,
        weights_fp32_out: torch.Tensor | None = None,
        row_lengths_out: torch.Tensor | None = None,
        seq_lens: torch.Tensor | None = None,
        positions: torch.Tensor | None = None,
        requests: torch.Tensor | None = None,
        next_n: int = 1,
        max_seq_len: int = 1,
        page_size: int = 64,
        k_norm_eps: float = 1e-6,
        mqa_scale_floor: float = 0.0,
        q_amax_floor: float = 1e-10,
        k_amax_floor: float = 1e-10,
        cache_only: bool = False,
    ) -> None:
        rows = mqa_k.shape[0]
        if mqa_k.ndim != 2 or mqa_k.shape[1] != _HEAD_DIM or mqa_v.shape != mqa_k.shape:
            raise ValueError(f"Expected mqa_k and mqa_v [rows, {_HEAD_DIM}]")
        if (
            mqa_kv_cache.ndim != 3
            or mqa_kv_cache.dtype != torch.uint8
            or mqa_kv_cache.shape[1] != page_size
            or mqa_kv_cache.shape[2] != FP8_MQA_ROW_BYTES
        ):
            raise ValueError(
                f"Expected uint8 mqa_kv_cache [pages, {page_size}, {FP8_MQA_ROW_BYTES}]"
            )
        if idx_k_raw.shape != (rows, _INDEX_DIM):
            raise ValueError(f"Expected idx_k_raw [{rows}, {_INDEX_DIM}]")
        if k_norm_w.shape != (_INDEX_DIM,) or k_norm_b.shape != (_INDEX_DIM,):
            raise ValueError(f"Expected k_norm_w and k_norm_b [{_INDEX_DIM}]")
        if (
            idx_kv_fused.ndim != 2
            or idx_kv_fused.dtype != torch.uint8
            or idx_kv_fused.shape[1] != page_size * INDEX_RECORD_BYTES
        ):
            raise ValueError(
                f"Expected uint8 idx_kv_fused [pages, {page_size * INDEX_RECORD_BYTES}]"
            )
        if slot_mapping.shape != (rows,) or slot_mapping.dtype != torch.int32:
            raise ValueError(f"Expected int32 slot_mapping [{rows}]")

        self.default_cache_only = bool(cache_only)
        has_full = idx_q is not None and idx_w is not None and q_fp8_out is not None and weights_fp32_out is not None and row_lengths_out is not None
        if not cache_only and not has_full:
            raise ValueError(
                "cache_only=False requires idx_q, idx_w, q_fp8_out, weights_fp32_out, and row_lengths_out"
            )

        use_positions = positions is not None or requests is not None
        if use_positions and (positions is None or requests is None):
            raise ValueError("positions and requests must both be provided together")
        if has_full and not use_positions and seq_lens is None:
            raise ValueError("Either (positions, requests) or seq_lens is required when cache_only=False")

        n_heads = idx_q.shape[1] if idx_q is not None else 4
        n_heads_pad = q_fp8_out.shape[1] if q_fp8_out is not None else n_heads
        weights_scale = (_INDEX_DIM ** -0.5) * (n_heads ** -0.5)

        dummy_bf = idx_k_raw
        dummy_fp8 = q_fp8_out if q_fp8_out is not None else torch.empty((1,), dtype=torch.float8_e4m3fn, device=mqa_k.device)
        dummy_f32 = weights_fp32_out if weights_fp32_out is not None else torch.empty((1,), dtype=torch.float32, device=mqa_k.device)
        dummy_i32 = slot_mapping

        self._args = (
            mqa_k,
            mqa_v,
            mqa_kv_cache,
            idx_q if idx_q is not None else dummy_bf,
            idx_w if idx_w is not None else dummy_bf,
            idx_k_raw,
            k_norm_w,
            k_norm_b,
            q_fp8_out if q_fp8_out is not None else dummy_fp8,
            weights_fp32_out if weights_fp32_out is not None else dummy_f32,
            idx_kv_fused,
            slot_mapping,
            seq_lens if seq_lens is not None else dummy_i32,
            positions if positions is not None else dummy_i32,
            requests if requests is not None else dummy_i32,
            row_lengths_out if row_lengths_out is not None else dummy_i32,
            mqa_k.stride(0),
            mqa_v.stride(0),
            mqa_kv_cache.stride(0),
            idx_q.stride(0) if idx_q is not None else 0,
            idx_w.stride(0) if idx_w is not None else 0,
            idx_k_raw.stride(0),
            idx_kv_fused.stride(0),
            int(max_seq_len),
            float(weights_scale),
            float(k_norm_eps),
            float(448.0 * mqa_scale_floor),
            float(q_amax_floor),
            float(k_amax_floor),
        )
        base_opts = {
            "NEXT_N": int(next_n),
            "N_HEADS": int(n_heads),
            "N_HEADS_PAD": int(n_heads_pad),
            "PAGE_SIZE": int(page_size),
            "MQA_HEAD_DIM": _HEAD_DIM,
            "MQA_GROUP": _GROUP,
            "MQA_ROW_BYTES": FP8_MQA_ROW_BYTES,
            "INDEX_DIM": _INDEX_DIM,
            "USE_POSITIONS": bool(use_positions),
        }

        self._cache_grid = (rows, 2, 1)
        self._cache_opts = {**base_opts, "CACHE_ONLY": True}
        self._cache_compiled = warmup_triton(
            _fused_mqa_kv_and_indexer_prep_kernel,
            self._args,
            self._cache_grid,
            num_warps=2,
            **self._cache_opts,
        )

        self._has_full = has_full
        if has_full:
            self._full_grid = (rows, n_heads_pad + 2, 1)
            self._full_opts = {**base_opts, "CACHE_ONLY": False}
            self._full_compiled = warmup_triton(
                _fused_mqa_kv_and_indexer_prep_kernel,
                self._args,
                self._full_grid,
                num_warps=2,
                **self._full_opts,
            )
        else:
            self._full_grid = self._cache_grid
            self._full_opts = self._cache_opts
            self._full_compiled = self._cache_compiled

    def __call__(self, *, cache_only: bool | None = None) -> None:
        use_cache_only = self.default_cache_only if cache_only is None else bool(cache_only)
        if use_cache_only:
            launch_triton(
                _fused_mqa_kv_and_indexer_prep_kernel,
                self._cache_compiled,
                self._args,
                self._cache_grid,
                num_warps=2,
                **self._cache_opts,
            )
        else:
            if not self._has_full:
                raise RuntimeError("PreparedFp8MqaAndIndexerPrep was initialized without full Q/W outputs")
            launch_triton(
                _fused_mqa_kv_and_indexer_prep_kernel,
                self._full_compiled,
                self._args,
                self._full_grid,
                num_warps=2,
                **self._full_opts,
            )


class PreparedFp8SparseMqa:
    """Prepared SM103 FP8 Sparse MQA attention over 528-byte ``fp8_ds_mla`` pages.

    Attends BF16 queries ``[rows, q_heads, 256]`` over per-row selected positions
    ``[rows, topk]`` (``int32``, ``-1``-padded) with causal masking against
    ``positions`` and inactive-row masking when ``requests < 0``. Uses split-K for
    ``rows <= 128`` and a dense-causal prefix fast-path paired with a coalesced
    sparse kernel for prefill batches.

    When ``out_fp8`` and ``out_sf`` are provided, fuses Blackwell 128x4 swizzled
    MXFP8 quantization directly into the attention epilogue so ``attn.wo`` skips a
    standalone quantization pass.
    """

    def __init__(
        self,
        query: torch.Tensor,
        kv_cache: torch.Tensor,
        selected: torch.Tensor,
        block_table: torch.Tensor,
        requests: torch.Tensor,
        positions: torch.Tensor,
        output: torch.Tensor,
        *,
        partial: torch.Tensor | None = None,
        partial_lse: torch.Tensor | None = None,
        out_fp8: torch.Tensor | None = None,
        out_sf: torch.Tensor | None = None,
    ) -> None:
        rows, q_heads, dim = query.shape
        if dim != _HEAD_DIM or query.dtype != torch.bfloat16 or output.shape != query.shape:
            raise ValueError(f"Expected BF16 query and output [rows, q_heads, {_HEAD_DIM}]")
        if kv_cache.ndim != 3 or kv_cache.dtype != torch.uint8 or kv_cache.shape[2] != FP8_MQA_ROW_BYTES:
            raise ValueError(f"Expected uint8 kv_cache [pages, page_size, {FP8_MQA_ROW_BYTES}]")
        if selected.shape[0] != rows or selected.dtype != torch.int32 or block_table.dtype != torch.int32:
            raise ValueError("Expected int32 selected [rows, topk] and block_table [reqs, width]")
        if requests.shape != (rows,) or positions.shape != (rows,):
            raise ValueError("Expected requests and positions [rows]")

        quantize_out = out_fp8 is not None or out_sf is not None
        if quantize_out:
            if out_fp8 is None or out_sf is None:
                raise ValueError("out_fp8 and out_sf must both be provided when fusing MXFP8 quantization")
            expected_cols = q_heads * dim
            if out_fp8.dtype != torch.float8_e4m3fn or out_fp8.device != query.device:
                raise ValueError("out_fp8 must be a float8_e4m3fn tensor on query.device")
            if out_fp8.shape not in ((rows, expected_cols), (rows, q_heads, dim)) or not out_fp8.is_contiguous():
                raise ValueError(
                    f"out_fp8 must be contiguous [{rows}, {expected_cols}] or [{rows}, {q_heads}, {dim}]"
                )
            exp_sf_shape = _swizzled_mxfp8_scale_shape(rows, expected_cols)
            if out_sf.dtype != torch.uint8 or out_sf.device != query.device or out_sf.numel() < exp_sf_shape[0] * exp_sf_shape[1]:
                raise ValueError(f"out_sf must hold uint8 shape {exp_sf_shape} on query.device")
            out_fp8_flat = out_fp8.view(rows, expected_cols)
            out_fp8_stride = out_fp8_flat.stride(0)
            out_sf_flat = out_sf.view(-1)
            padded_rows = exp_sf_shape[0]
        else:
            out_fp8_flat = torch.empty((1,), dtype=torch.float8_e4m3fn, device=query.device)
            out_sf_flat = torch.empty((1,), dtype=torch.uint8, device=query.device)
            out_fp8_stride = 0
            padded_rows = rows

        page_size = kv_cache.shape[1]
        self.splits = mqa_splits_for(rows)
        self.quantize_out = quantize_out
        scale_log2 = (1.0 / math.sqrt(dim)) * 1.4426950408889634
        block_m = max(16, triton.next_power_of_2(q_heads))
        base_opts = {
            "SCALE_LOG2": scale_log2,
            "WIDTH": selected.shape[1],
            "PAGE_SIZE": page_size,
            "TABLE_WIDTH": block_table.shape[1],
            "Q_HEADS": q_heads,
            "BLOCK_M": block_m,
            "BLOCK_N": _mqa_block_n_for(rows),
            "ROW_BYTES": FP8_MQA_ROW_BYTES,
        }
        if self.splits > 1:
            if partial is None:
                partial = torch.empty((self.splits * rows, q_heads, dim), dtype=torch.float32, device=query.device)
            if partial_lse is None:
                partial_lse = torch.empty((self.splits * rows, q_heads), dtype=torch.float32, device=query.device)
            self.partial = partial
            self.partial_lse = partial_lse
            self.split_grid = (rows, self.splits, 1)
            self.split_opts = {**base_opts, "ROWS": rows, "SPLITS": self.splits}
            self.split_args = (
                query,
                kv_cache,
                selected,
                block_table,
                requests,
                positions,
                partial,
                partial_lse,
                query.stride(0),
                kv_cache.stride(0),
                selected.stride(0),
                block_table.stride(0),
            )
            self.split_compiled = warmup_triton(
                _fp8_sparse_mqa_split_kernel,
                self.split_args,
                self.split_grid,
                num_warps=4,
                num_stages=2,
                **self.split_opts,
            )
            self.merge_grid = (padded_rows, q_heads, 1)
            self.merge_opts = {
                "Q_HEADS": q_heads,
                "ROWS": rows,
                "SPLITS": self.splits,
                "QUANTIZE_OUT": quantize_out,
            }
            self.merge_args = (
                partial,
                partial_lse,
                output,
                out_fp8_flat,
                out_sf_flat,
                output.stride(0),
                out_fp8_stride,
            )
            self.merge_compiled = warmup_triton(
                _merge_mqa_splits_kernel,
                self.merge_args,
                self.merge_grid,
                num_warps=2,
                num_stages=1,
                **self.merge_opts,
            )
            self._use_dense_prefix = False
        else:
            # Dense causal prefix fast-path activates when q_heads divides 128 (Nano 16, Flash 32)
            # so TOKENS_PER_CTA * q_heads == 128 triggers Blackwell tcgen05.mma.
            self._use_dense_prefix = (128 % q_heads == 0) and (rows >= (128 // q_heads))
            if self._use_dense_prefix:
                tokens_per_cta = 128 // q_heads
                self._dense_done = torch.empty((rows,), dtype=torch.int8, device=query.device)
                self._dense_grid = (triton.cdiv(rows, tokens_per_cta), 1, 1)
                self._dense_opts = {
                    "SCALE_LOG2": scale_log2,
                    "WIDTH": selected.shape[1],
                    "PAGE_SIZE": page_size,
                    "TABLE_WIDTH": block_table.shape[1],
                    "Q_HEADS": q_heads,
                    "TOKENS_PER_CTA": tokens_per_cta,
                    "ROW_BYTES": FP8_MQA_ROW_BYTES,
                    "QUANTIZE_OUT": quantize_out,
                }
                self._dense_args = (
                    query,
                    kv_cache,
                    selected,
                    block_table,
                    requests,
                    positions,
                    output,
                    out_fp8_flat,
                    out_sf_flat,
                    self._dense_done,
                    query.stride(0),
                    kv_cache.stride(0),
                    selected.stride(0),
                    block_table.stride(0),
                    output.stride(0),
                    out_fp8_stride,
                    rows,
                )
                self._dense_compiled = warmup_triton(
                    _fp8_dense_prefix_mqa_kernel,
                    self._dense_args,
                    self._dense_grid,
                    num_warps=8,
                    num_stages=2,
                    **self._dense_opts,
                )
            else:
                self._dense_done = torch.empty((1,), dtype=torch.int8, device=query.device)

            self._sparse_num_warps = 2 if q_heads <= 16 else 4
            self.grid = (padded_rows, 1, 1)
            self.opts = {
                **base_opts,
                "USE_DENSE_DONE": self._use_dense_prefix,
                "QUANTIZE_OUT": quantize_out,
            }
            self.args = (
                query,
                kv_cache,
                selected,
                block_table,
                requests,
                positions,
                output,
                out_fp8_flat,
                out_sf_flat,
                self._dense_done,
                query.stride(0),
                kv_cache.stride(0),
                selected.stride(0),
                block_table.stride(0),
                output.stride(0),
                out_fp8_stride,
                rows,
            )
            self.compiled = warmup_triton(
                _fp8_sparse_mqa_kernel,
                self.args,
                self.grid,
                num_warps=self._sparse_num_warps,
                num_stages=2,
                **self.opts,
            )

    def __call__(self) -> None:
        if self.splits > 1:
            launch_triton(
                _fp8_sparse_mqa_split_kernel,
                self.split_compiled,
                self.split_args,
                self.split_grid,
                num_warps=4,
                num_stages=2,
                **self.split_opts,
            )
            launch_triton(
                _merge_mqa_splits_kernel,
                self.merge_compiled,
                self.merge_args,
                self.merge_grid,
                num_warps=2,
                num_stages=1,
                **self.merge_opts,
            )
        else:
            if self._use_dense_prefix:
                launch_triton(
                    _fp8_dense_prefix_mqa_kernel,
                    self._dense_compiled,
                    self._dense_args,
                    self._dense_grid,
                    num_warps=8,
                    num_stages=2,
                    **self._dense_opts,
                )
            launch_triton(
                _fp8_sparse_mqa_kernel,
                self.compiled,
                self.args,
                self.grid,
                num_warps=self._sparse_num_warps,
                num_stages=2,
                **self.opts,
            )


class Sm103NemochonkIndexer:
    """Prepared SM103 FP8 DSA indexer for decode and prefill batches.

    Handles both Nano (4 indexer heads) and Flash (8 heads) with zero steady-state
    GPU allocations and full CUDA-graph capturability:
    - Decode batches (``batch_size > 1`` or ``next_n <= 32``) use FlashInfer's SM103
      ``fp8_paged_mqa_logits`` paired with multi-CTA ``radix`` / ``radix_filter``
      top-K selection so long contexts (up to 1M) avoid ``gvr_2``'s tie-cliff.
    - Single-sequence prefill chunks (``batch_size == 1`` and ``next_n > 32``) bypass
      scoring on GPU for ``row_len <= topk``, score up to 64K keys per row with a
      tiled FP8 Tensor-Core Triton kernel over ``logits_scratch`` (256 rows/chunk at
      64 MiB instead of 16 rows/chunk), and handle rows exceeding 64K via an on-GPU
      probe-filter-exact fallback using the same 64 MiB workspace.
    """

    @staticmethod
    def tile_rows_for(
        batch_size: int,
        next_n: int,
        n_heads: int,
        max_seq_len: int,
        *,
        max_logits_bytes: int = 64 * 1024 * 1024,
    ) -> tuple[int, int]:
        """Return ``(tile_n, n_heads_pad)`` satisfying FlashInfer UMMA and logits workspace limits."""
        base_pad = ((n_heads + 3) // 4) * 4
        if batch_size == 1:
            max_by_umma = max(1, 256 // base_pad)
            max_by_mem = max(1, max_logits_bytes // max(1, max_seq_len * 4))
            cap = min(next_n, max_by_umma, max_by_mem)
            tile_n = cap
            while tile_n > 1 and (next_n % tile_n != 0) and tile_n > 16:
                tile_n -= 1
            if tile_n < 1:
                tile_n = 1
        else:
            tile_n = next_n

        n_heads_pad = base_pad
        while (n_heads_pad % 4 != 0) or ((tile_n * n_heads_pad) % 8 != 0):
            n_heads_pad += 4
        if batch_size == 1 and tile_n * n_heads_pad > 256:
            tile_n = max(1, 256 // n_heads_pad)
        tail = next_n % tile_n
        if tail > 0:
            while (
                (n_heads_pad % 4 != 0)
                or ((tail * n_heads_pad) % 8 != 0)
                or ((tile_n * n_heads_pad) % 8 != 0)
            ):
                n_heads_pad += 4
            if batch_size == 1 and tile_n * n_heads_pad > 256:
                tile_n = max(1, 256 // n_heads_pad)
        return tile_n, n_heads_pad

    @staticmethod
    def _pick_topk_backend(
        logits: torch.Tensor,
        row_lengths: torch.Tensor,
        topk: int,
        out_indices: torch.Tensor,
        workspace: dict[str, torch.Tensor],
        preferred: tuple[str, ...],
    ) -> str:
        import flashinfer

        for bk in preferred:
            try:
                flashinfer.top_k_varlen(
                    logits,
                    row_lengths,
                    topk,
                    out_indices=out_indices,
                    backend=bk,
                    workspace=workspace,
                )
                return bk
            except Exception:
                continue
        return "auto"

    def __init__(
        self,
        q_bf16: torch.Tensor,
        weights_bf16: torch.Tensor,
        k_bf16: torch.Tensor,
        kv_fused: torch.Tensor,
        slot_mapping: torch.Tensor,
        block_tables: torch.Tensor,
        seq_lens: torch.Tensor,
        output_indices: torch.Tensor,
        *,
        next_n: int,
        max_seq_len: int,
        page_size: int = 64,
        positions: torch.Tensor | None = None,
        requests: torch.Tensor | None = None,
        logits_scratch: torch.Tensor | None = None,
        topk_workspace: torch.Tensor | None = None,
        q_fp8_scratch: torch.Tensor | None = None,
        weights_fp32_scratch: torch.Tensor | None = None,
        row_lengths_scratch: torch.Tensor | None = None,
        shared_schedule: torch.Tensor | None = None,
        compute_shared_schedule: bool = True,
        max_logits_bytes: int = 64 * 1024 * 1024,
        q_amax_floor: float = 1e-10,
        k_amax_floor: float = 1e-10,
    ) -> None:
        from flashinfer.attn_scores import (
            compute_paged_mqa_logits_schedule,
            fp8_paged_mqa_logits,
        )
        from flashinfer.topk_varlen.kernels.gvr2_topk_host import workspace_bytes
        import flashinfer
        from ignition.preparation.persistent import persistent_zeros

        rows, n_heads, head_dim = q_bf16.shape
        if head_dim != _INDEX_DIM or rows % next_n != 0:
            raise ValueError(f"Expected q_bf16 [B*next_n, n_heads, {_INDEX_DIM}]")
        batch_size = rows // next_n
        if seq_lens.shape != (batch_size,) or seq_lens.dtype != torch.int32:
            raise ValueError(f"Expected int32 seq_lens [{batch_size}]")
        if block_tables.shape[0] != batch_size or block_tables.dtype != torch.int32:
            raise ValueError(f"Expected int32 block_tables [{batch_size}, width]")
        if kv_fused.ndim != 2 or kv_fused.dtype != torch.uint8 or kv_fused.shape[1] != page_size * INDEX_RECORD_BYTES:
            raise ValueError(f"Expected uint8 kv_fused [pages, {page_size * INDEX_RECORD_BYTES}]")
        use_positions = positions is not None or requests is not None
        if use_positions:
            if positions is None or requests is None:
                raise ValueError("positions and requests must both be provided when using exact row lengths")
            if positions.shape != (rows,) or requests.shape != (rows,):
                raise ValueError(f"Expected positions and requests [{rows}]")

        tile_n, n_heads_pad = self.tile_rows_for(
            batch_size, next_n, n_heads, max_seq_len, max_logits_bytes=max_logits_bytes
        )
        tile_rows = batch_size * tile_n

        device = q_bf16.device
        self.batch_size = batch_size
        self.next_n = next_n
        self.tile_n = tile_n
        self.rows = rows
        self.n_heads = n_heads
        self.n_heads_pad = n_heads_pad
        self.max_seq_len = max_seq_len
        self.page_size = page_size
        self.topk = output_indices.shape[1]
        self.kv_fused = kv_fused
        self.block_tables = block_tables
        self.seq_lens = seq_lens
        self.output_indices = output_indices
        self._fp8_paged_mqa_logits = fp8_paged_mqa_logits
        self._compute_schedule = compute_paged_mqa_logits_schedule
        self._top_k_varlen = flashinfer.top_k_varlen

        if q_fp8_scratch is not None:
            need = rows * n_heads_pad * head_dim
            if q_fp8_scratch.dtype != torch.float8_e4m3fn or q_fp8_scratch.device != device or q_fp8_scratch.numel() < need:
                raise ValueError(f"q_fp8_scratch must hold at least {need} float8_e4m3fn elements on {device}")
            self.q_fp8 = q_fp8_scratch.view(-1)[:need].view(rows, n_heads_pad, head_dim)
        else:
            self.q_fp8 = torch.empty((rows, n_heads_pad, head_dim), dtype=torch.float8_e4m3fn, device=device)
        if weights_fp32_scratch is not None:
            need_w = rows * n_heads_pad
            if (
                weights_fp32_scratch.dtype != torch.float32
                or weights_fp32_scratch.device != device
                or weights_fp32_scratch.numel() < need_w
            ):
                raise ValueError(
                    f"weights_fp32_scratch must hold at least {need_w} float32 elements on {device}"
                )
            self.weights_fp32 = weights_fp32_scratch.view(-1)[:need_w].view(rows, n_heads_pad)
        else:
            self.weights_fp32 = torch.empty((rows, n_heads_pad), dtype=torch.float32, device=device)
        if logits_scratch is not None:
            if (
                logits_scratch.dtype != torch.float32
                or logits_scratch.device != device
                or logits_scratch.numel() < tile_rows * max_seq_len
            ):
                raise ValueError(
                    f"logits_scratch must hold at least {tile_rows * max_seq_len} float32 elements on {device}"
                )
            self._logits_backing = logits_scratch.view(-1)
            self.logits = self._logits_backing[: tile_rows * max_seq_len].view(tile_rows, max_seq_len)
        else:
            self._logits_backing = torch.empty((tile_rows * max_seq_len,), dtype=torch.float32, device=device)
            self.logits = self._logits_backing.view(tile_rows, max_seq_len)
        if topk_workspace is None:
            self.topk_workspace = persistent_zeros((workspace_bytes(),), dtype=torch.uint8, device=device)
        else:
            self.topk_workspace = topk_workspace
        self._topk_ws_dict = {"gvr2_workspace": self.topk_workspace}
        if row_lengths_scratch is not None:
            if (
                row_lengths_scratch.dtype != torch.int32
                or row_lengths_scratch.device != device
                or row_lengths_scratch.numel() < rows
            ):
                raise ValueError(f"row_lengths_scratch must hold at least {rows} int32 elements on {device}")
            self.row_lengths = row_lengths_scratch.view(-1)[:rows]
        else:
            self.row_lengths = torch.empty((rows,), dtype=torch.int32, device=device)

        weights_scale = (head_dim ** -0.5) * (n_heads ** -0.5)
        self._qk_grid = (rows, n_heads_pad + 1, 1)
        self._qk_opts = {
            "NEXT_N": next_n,
            "N_HEADS": n_heads,
            "N_HEADS_PAD": n_heads_pad,
            "PAGE_SIZE": page_size,
            "HEAD_DIM": head_dim,
            "USE_POSITIONS": use_positions,
        }
        pos_arg = positions if use_positions else slot_mapping
        req_arg = requests if use_positions else slot_mapping
        self._qk_args = (
            q_bf16,
            weights_bf16,
            k_bf16,
            self.q_fp8,
            self.weights_fp32,
            kv_fused,
            slot_mapping,
            seq_lens,
            pos_arg,
            req_arg,
            self.row_lengths,
            q_bf16.stride(0),
            weights_bf16.stride(0),
            k_bf16.stride(0),
            kv_fused.stride(0),
            int(max_seq_len),
            float(weights_scale),
            float(q_amax_floor),
            float(k_amax_floor),
        )
        self._qk_compiled = warmup_triton(
            _indexer_qk_quant_write_kernel,
            self._qk_args,
            self._qk_grid,
            num_warps=2,
            **self._qk_opts,
        )

        self._shared_schedule = shared_schedule
        self._compute_shared_schedule = bool(compute_shared_schedule)
        self._use_cluster_radix = False
        self._launch_cluster_radix = None
        self._use_triton_prefill = (batch_size == 1) and (next_n > 32)
        if self._use_triton_prefill:
            self._init_triton_prefill(device)
        else:
            self._init_flashinfer_decode(device)

        self()

    def _init_flashinfer_decode(self, device: torch.device) -> None:
        if self._shared_schedule is not None:
            self.schedule = self._shared_schedule
            if self._compute_shared_schedule:
                self._compute_schedule(
                    self.seq_lens,
                    device=device,
                    next_n=self.tile_n,
                    variant="fp8",
                    use_gpu_kernel=True,
                    out=self.schedule,
                )
        else:
            self.schedule = self._compute_schedule(
                self.seq_lens, device=device, next_n=self.tile_n, variant="fp8", use_gpu_kernel=True
            )
        self._tail_n = self.next_n % self.tile_n
        self.tail_schedule = (
            self._compute_schedule(
                self.seq_lens,
                device=device,
                next_n=self._tail_n,
                variant="fp8",
                use_gpu_kernel=True,
            )
            if self._tail_n > 0
            else None
        )
        self._kv_view = self.kv_fused.view(self.kv_fused.shape[0], self.page_size, 1, INDEX_RECORD_BYTES)
        self.write_only()

        tile_rows = self.batch_size * self.tile_n
        major, _ = torch.cuda.get_device_capability(device)
        if major >= 10 and self.topk == 2048 and 1 <= tile_rows <= 16:
            try:
                from hyperflare_recipes.components.sm103_nemochonk_megakernels import (
                    launch_sm103_cluster_radix_topk_2048,
                    radix_topk_workspace_bytes,
                )

                if self.topk_workspace.nbytes >= radix_topk_workspace_bytes(tile_rows):
                    launch_sm103_cluster_radix_topk_2048(
                        self.logits,
                        self.row_lengths[:tile_rows],
                        self.output_indices[:tile_rows],
                        self.topk_workspace,
                    )
                    self._use_cluster_radix = True
                    self._launch_cluster_radix = launch_sm103_cluster_radix_topk_2048
                    self._decode_topk_backend = "sm103_cluster_radix"
                    return
            except Exception:
                self._use_cluster_radix = False
                self._launch_cluster_radix = None

        # Hardware-cluster radix_filter eliminates gvr_2's tie/zero cliff on long contexts
        # without radix's non-cooperative inter-CTA arrival spin-wait (which can deadlock
        # when side-stream routed MoE occupies SMs concurrently under stream_overlap).
        if self.tile_n == self.next_n:
            preferred = ("radix_filter", "gvr_2", "auto")
            self._decode_topk_backend = self._pick_topk_backend(
                self.logits,
                self.row_lengths,
                self.topk,
                self.output_indices,
                self._topk_ws_dict,
                preferred,
            )
        else:
            self._decode_topk_backend = "auto"

    def _init_triton_prefill(self, device: torch.device) -> None:
        aligned_max = ((self.max_seq_len + self.page_size - 1) // self.page_size) * self.page_size
        win_cols = min(_PREFILL_WIN_COLS, max(self.page_size, aligned_max))
        avail_floats = int(self._logits_backing.numel())
        if avail_floats < win_cols:
            win_cols = max(self.page_size, (avail_floats // self.page_size) * self.page_size)
        raw_chunk_q = min(self.rows, max(1, avail_floats // win_cols))
        # Prefer power-of-2 / 128-aligned chunk sizes so every chunk fills SM103 evenly.
        if raw_chunk_q >= 256:
            chunk_q = (raw_chunk_q // 128) * 128
        elif raw_chunk_q >= 64:
            chunk_q = (raw_chunk_q // 64) * 64
        else:
            chunk_q = raw_chunk_q

        self._prefill_win_cols = win_cols
        self._prefill_chunk_q = chunk_q
        self._prefill_logits_win = self._logits_backing[: chunk_q * win_cols].view(chunk_q, win_cols)
        self._win_row_lengths = torch.empty((self.rows,), dtype=torch.int32, device=device)
        self._has_long = torch.zeros((1,), dtype=torch.int32, device=device)
        self._bt_1d = self.block_tables[0]
        table_width = int(self.block_tables.shape[1])

        # Classify rows kernel (<= WIN_COLS vs > WIN_COLS)
        self._classify_block = 256
        self._classify_grid = (triton.cdiv(self.rows, self._classify_block), 1, 1)
        self._classify_opts = {"WIN_COLS": win_cols, "BLOCK": self._classify_block}
        self._classify_args = (self.row_lengths, self._win_row_lengths, self._has_long, self.rows)
        self._classify_compiled = warmup_triton(
            _prefill_classify_rows_kernel,
            self._classify_args,
            self._classify_grid,
            num_warps=4,
            **self._classify_opts,
        )

        # Windowed FP8 Tensor-Core scoring kernel (targets 152 CTAs = 1 full GB300 wave per chunk)
        block_q = 128 if chunk_q >= 128 else (64 if chunk_q >= 64 else max(16, triton.next_power_of_2(chunk_q)))
        q_tiles = triton.cdiv(chunk_q, block_q)
        sm_count = torch.cuda.get_device_properties(device).multi_processor_count
        split_k = max(1, sm_count // max(1, q_tiles))
        self._score_win_num_warps = 4
        self._score_win_grid = (q_tiles, split_k, 1)
        self._score_win_opts = {
            "TABLE_WIDTH": table_width,
            "PAGE_SIZE": self.page_size,
            "N_HEADS": self.n_heads,
            "N_HEADS_PAD": self.n_heads_pad,
            "TOPK": self.topk,
            "WIN_COLS": win_cols,
            "BLOCK_Q": block_q,
            "SPLIT_K": split_k,
        }
        # Prepare chunk argument tuples (zero allocations during __call__)
        self._win_chunks: list[tuple[int, int, tuple, torch.Tensor, torch.Tensor]] = []
        for c0 in range(0, self.rows, chunk_q):
            c_rows = min(chunk_q, self.rows - c0)
            logits_slice = self._prefill_logits_win[:c_rows]
            args = (
                self.q_fp8,
                self.weights_fp32,
                self.kv_fused,
                self._bt_1d,
                self.row_lengths,
                logits_slice,
                self.kv_fused.stride(0),
                c0,
                c_rows,
                self.rows,
                win_cols,
            )
            self._win_chunks.append(
                (c0, c_rows, args, self._win_row_lengths[c0 : c0 + c_rows], self.output_indices[c0 : c0 + c_rows])
            )
        self._score_win_compiled = warmup_triton(
            _prefill_idx_score_win_kernel,
            self._win_chunks[0][2],
            self._score_win_grid,
            num_warps=self._score_win_num_warps,
            num_stages=3,
            **self._score_win_opts,
        )

        # Pick fastest supported top_k_varlen backend for [chunk_q, win_cols]
        self.write_only()
        self._prefill_topk_backend = self._pick_topk_backend(
            self._prefill_logits_win[: self._win_chunks[0][1]],
            self._win_chunks[0][3],
            self.topk,
            self._win_chunks[0][4],
            self._topk_ws_dict,
            ("gvr_2", "radix_filter", "auto"),
        )
        # Warm up tail chunk shape if rows % chunk_q != 0
        if self._win_chunks[-1][1] != self._win_chunks[0][1]:
            self._prefill_tail_topk_backend = self._pick_topk_backend(
                self._prefill_logits_win[: self._win_chunks[-1][1]],
                self._win_chunks[-1][3],
                self.topk,
                self._win_chunks[-1][4],
                self._topk_ws_dict,
                ("gvr_2", "radix_filter", "auto"),
            )
        else:
            self._prefill_tail_topk_backend = self._prefill_topk_backend

        # Long-context exact path (active on GPU only when max(row_lengths) > win_cols)
        self._need_long_path = self.max_seq_len > win_cols
        if self._need_long_path:
            sample_n = _LONG_PROBE_PAGES * self.page_size
            cand_cap = max(_LONG_CAND_CAP, triton.next_power_of_2(self.topk * 2))
            avail_bytes = avail_floats * 4
            # Reuse _logits_backing for probe_buf [T, sample_n] u32 and cand_buf [long_chunk, cand_cap] u64
            probe_need = self.rows * sample_n
            if avail_floats >= probe_need:
                self._long_probe_buf = self._logits_backing.view(torch.uint32)[:probe_need].view(self.rows, sample_n)
            else:
                self._long_probe_buf = torch.empty((self.rows, sample_n), dtype=torch.uint32, device=device)

            long_chunk_q = min(self.rows, max(1, avail_bytes // (cand_cap * 8)))
            if long_chunk_q >= 256:
                long_chunk_q = (long_chunk_q // 64) * 64
            cand_bytes = long_chunk_q * cand_cap * 8
            if avail_bytes >= cand_bytes:
                self._long_cand_buf = (
                    self._logits_backing.view(torch.uint8)[:cand_bytes]
                    .view(torch.uint64)
                    .view(long_chunk_q, cand_cap)
                )
            else:
                self._long_cand_buf = torch.empty((long_chunk_q, cand_cap), dtype=torch.uint64, device=device)

            self._long_row_tau = torch.empty((self.rows,), dtype=torch.uint32, device=device)
            self._long_row_buf_len = torch.empty((long_chunk_q,), dtype=torch.int32, device=device)
            self._long_row_gt_cnt = torch.empty((long_chunk_q,), dtype=torch.int32, device=device)

            probe_bq = 32 if self.rows >= 32 else max(16, triton.next_power_of_2(self.rows))
            self._long_probe_grid = (triton.cdiv(self.rows, probe_bq), 1, 1)
            self._long_probe_opts = {
                "TABLE_WIDTH": table_width,
                "PAGE_SIZE": self.page_size,
                "N_HEADS": self.n_heads,
                "N_HEADS_PAD": self.n_heads_pad,
                "WIN_COLS": win_cols,
                "BLOCK_Q": probe_bq,
                "SAMPLE_PAGES": _LONG_PROBE_PAGES,
            }
            self._long_probe_args = (
                self.q_fp8,
                self.weights_fp32,
                self.kv_fused,
                self._bt_1d,
                self.row_lengths,
                self._has_long,
                self._long_probe_buf,
                self.kv_fused.stride(0),
                self.rows,
            )
            self._long_probe_compiled = warmup_triton(
                _prefill_long_probe_kernel,
                self._long_probe_args,
                self._long_probe_grid,
                num_warps=4,
                num_stages=2,
                **self._long_probe_opts,
            )

            self._long_tau_grid = (self.rows, 1, 1)
            self._long_tau_opts = {
                "TOPK": self.topk,
                "WIN_COLS": win_cols,
                "SAMPLE_N": sample_n,
            }
            self._long_tau_args = (
                self._long_probe_buf,
                self.row_lengths,
                self._has_long,
                self._long_row_tau,
                self.rows,
            )
            self._long_tau_compiled = warmup_triton(
                _prefill_long_select_tau_kernel,
                self._long_tau_args,
                self._long_tau_grid,
                num_warps=4,
                **self._long_tau_opts,
            )

            filt_bq = 64 if long_chunk_q >= 64 else (32 if long_chunk_q >= 32 else max(16, triton.next_power_of_2(long_chunk_q)))
            filt_q_tiles = triton.cdiv(long_chunk_q, filt_bq)
            filt_split_k = max(1, min(16, sm_count // max(1, filt_q_tiles)))
            self._long_filter_opts = {
                "TABLE_WIDTH": table_width,
                "PAGE_SIZE": self.page_size,
                "N_HEADS": self.n_heads,
                "N_HEADS_PAD": self.n_heads_pad,
                "TOPK": self.topk,
                "WIN_COLS": win_cols,
                "BLOCK_Q": filt_bq,
                "SPLIT_K": filt_split_k,
                "CAND_CAP": cand_cap,
            }
            self._long_fin_opts = {
                "TABLE_WIDTH": table_width,
                "PAGE_SIZE": self.page_size,
                "N_HEADS": self.n_heads,
                "N_HEADS_PAD": self.n_heads_pad,
                "TOPK": self.topk,
                "WIN_COLS": win_cols,
                "CAND_CAP": cand_cap,
            }
            self._long_chunks: list[tuple[tuple, tuple, tuple, tuple]] = []
            for c0 in range(0, self.rows, long_chunk_q):
                c_rows = min(long_chunk_q, self.rows - c0)
                f_grid = (triton.cdiv(c_rows, filt_bq), filt_split_k, 1)
                f_args = (
                    self.q_fp8,
                    self.weights_fp32,
                    self.kv_fused,
                    self._bt_1d,
                    self.row_lengths,
                    self._has_long,
                    self._long_row_tau,
                    self._long_cand_buf,
                    self._long_row_buf_len,
                    self._long_row_gt_cnt,
                    self.kv_fused.stride(0),
                    c0,
                    c_rows,
                    self.rows,
                )
                fin_grid = (c_rows, 1, 1)
                fin_args = (
                    self.q_fp8,
                    self.weights_fp32,
                    self.kv_fused,
                    self._bt_1d,
                    self.row_lengths,
                    self._has_long,
                    self._long_cand_buf,
                    self._long_row_buf_len,
                    self._long_row_gt_cnt,
                    self.output_indices,
                    self.kv_fused.stride(0),
                    c0,
                    c_rows,
                    self.rows,
                )
                self._long_chunks.append((f_grid, f_args, fin_grid, fin_args))

            self._long_filter_compiled = warmup_triton(
                _prefill_long_filter_chunk_kernel,
                self._long_chunks[0][1],
                self._long_chunks[0][0],
                num_warps=4,
                num_stages=2,
                **self._long_filter_opts,
            )
            self._long_fin_compiled = warmup_triton(
                _prefill_long_finalize_chunk_kernel,
                self._long_chunks[0][3],
                self._long_chunks[0][2],
                num_warps=4,
                **self._long_fin_opts,
            )

    def write_only(self) -> None:
        """Write quantized indexer keys to planar ``kv_fused`` pages without computing logits/top-k."""
        launch_triton(
            _indexer_qk_quant_write_kernel,
            self._qk_compiled,
            self._qk_args,
            self._qk_grid,
            num_warps=2,
            **self._qk_opts,
        )

    def score_and_topk(self) -> None:
        """Run indexer scoring and exact top-K assuming ``q_fp8``, ``weights_fp32``, ``kv_fused``, and ``row_lengths`` are prepared."""
        if self._use_triton_prefill:
            self._has_long.zero_()
            launch_triton(
                _prefill_classify_rows_kernel,
                self._classify_compiled,
                self._classify_args,
                self._classify_grid,
                num_warps=4,
                **self._classify_opts,
            )
            last_idx = len(self._win_chunks) - 1
            for i, (_c0, _c_rows, args, win_rl_slice, out_slice) in enumerate(self._win_chunks):
                launch_triton(
                    _prefill_idx_score_win_kernel,
                    self._score_win_compiled,
                    args,
                    self._score_win_grid,
                    num_warps=self._score_win_num_warps,
                    num_stages=3,
                    **self._score_win_opts,
                )
                bk = self._prefill_tail_topk_backend if i == last_idx else self._prefill_topk_backend
                self._top_k_varlen(
                    args[5],  # logits_slice
                    win_rl_slice,
                    self.topk,
                    out_indices=out_slice,
                    backend=bk,
                    workspace=self._topk_ws_dict,
                )
            if self._need_long_path:
                launch_triton(
                    _prefill_long_probe_kernel,
                    self._long_probe_compiled,
                    self._long_probe_args,
                    self._long_probe_grid,
                    num_warps=4,
                    num_stages=2,
                    **self._long_probe_opts,
                )
                launch_triton(
                    _prefill_long_select_tau_kernel,
                    self._long_tau_compiled,
                    self._long_tau_args,
                    self._long_tau_grid,
                    num_warps=4,
                    **self._long_tau_opts,
                )
                for f_grid, f_args, fin_grid, fin_args in self._long_chunks:
                    self._long_row_buf_len.zero_()
                    self._long_row_gt_cnt.zero_()
                    launch_triton(
                        _prefill_long_filter_chunk_kernel,
                        self._long_filter_compiled,
                        f_args,
                        f_grid,
                        num_warps=4,
                        num_stages=2,
                        **self._long_filter_opts,
                    )
                    launch_triton(
                        _prefill_long_finalize_chunk_kernel,
                        self._long_fin_compiled,
                        fin_args,
                        fin_grid,
                        num_warps=4,
                        **self._long_fin_opts,
                    )
            return

        # Decode / small-batch path using FlashInfer SM103 UMMA logits + hardware-cluster radix top-K.
        if self._compute_shared_schedule:
            self._compute_schedule(
                self.seq_lens,
                device=self.seq_lens.device,
                next_n=self.tile_n,
                variant="fp8",
                use_gpu_kernel=True,
                out=self.schedule,
            )
        if self.tile_n == self.next_n:
            self._fp8_paged_mqa_logits(
                self.q_fp8.view(self.batch_size, self.next_n, self.n_heads_pad, _INDEX_DIM),
                self._kv_view,
                self.weights_fp32,
                self.block_tables,
                self.seq_lens,
                self.max_seq_len,
                schedule_meta=self.schedule,
                out=self.logits,
            )
            if self._use_cluster_radix and self._launch_cluster_radix is not None:
                self._launch_cluster_radix(
                    self.logits,
                    self.row_lengths,
                    self.output_indices,
                    self.topk_workspace,
                )
            else:
                self._top_k_varlen(
                    self.logits,
                    self.row_lengths,
                    self.topk,
                    out_indices=self.output_indices,
                    backend=self._decode_topk_backend,
                    workspace=self._topk_ws_dict,
                )
            return

        full_end = (self.next_n // self.tile_n) * self.tile_n
        for start in range(0, full_end, self.tile_n):
            end = start + self.tile_n
            self._fp8_paged_mqa_logits(
                self.q_fp8[start:end].view(1, self.tile_n, self.n_heads_pad, _INDEX_DIM),
                self._kv_view,
                self.weights_fp32[start:end],
                self.block_tables,
                self.seq_lens,
                self.max_seq_len,
                schedule_meta=self.schedule,
                out=self.logits,
            )
            if self._use_cluster_radix and self._launch_cluster_radix is not None:
                self._launch_cluster_radix(
                    self.logits,
                    self.row_lengths[start:end],
                    self.output_indices[start:end],
                    self.topk_workspace,
                )
            else:
                self._top_k_varlen(
                    self.logits,
                    self.row_lengths[start:end],
                    self.topk,
                    out_indices=self.output_indices[start:end],
                    backend=self._decode_topk_backend,
                    workspace=self._topk_ws_dict,
                )
        if self._tail_n > 0:
            assert self.tail_schedule is not None
            self._compute_schedule(
                self.seq_lens,
                device=self.seq_lens.device,
                next_n=self._tail_n,
                variant="fp8",
                use_gpu_kernel=True,
                out=self.tail_schedule,
            )
            tail_logits = self.logits[: self._tail_n]
            self._fp8_paged_mqa_logits(
                self.q_fp8[full_end:].view(1, self._tail_n, self.n_heads_pad, _INDEX_DIM),
                self._kv_view,
                self.weights_fp32[full_end:],
                self.block_tables,
                self.seq_lens,
                self.max_seq_len,
                schedule_meta=self.tail_schedule,
                out=tail_logits,
            )
            if self._use_cluster_radix and self._launch_cluster_radix is not None:
                self._launch_cluster_radix(
                    tail_logits,
                    self.row_lengths[full_end:],
                    self.output_indices[full_end:],
                    self.topk_workspace,
                )
            else:
                self._top_k_varlen(
                    tail_logits,
                    self.row_lengths[full_end:],
                    self.topk,
                    out_indices=self.output_indices[full_end:],
                    backend=self._decode_topk_backend,
                    workspace=self._topk_ws_dict,
                )

    def __call__(self) -> None:
        self.write_only()
        self.score_and_topk()
