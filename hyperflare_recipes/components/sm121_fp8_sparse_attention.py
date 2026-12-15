# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""FP8 tensor-core sparse paged GQA over QSA-selected positions for SM121 prefill."""

from __future__ import annotations

import math

import torch
import triton
import triton.language as tl
from b12x.gemm.blockscaled import mxfp8_scale_offset as _scale_offset
from b12x.quantization import mxfp8

from hyperflare_recipes.components.dense_epilogues import allocate_mxfp8_activation_bases
from ignition.preparation.triton import launch_triton, warmup_triton

_FP8_SPARSE_CONFIG = triton.Config({}, num_warps=2, num_stages=2)
_BQ4_SORT_CONFIG = triton.Config({}, num_warps=8, num_stages=2)
_BQ4_DEDUP_CONFIG = triton.Config({}, num_warps=4, num_stages=2)
_BQ4_GQA_CONFIG = triton.Config({}, num_warps=4, num_stages=1)
BLOCK_N = 64
_BQ4_BLOCK_N = 128
_BQ4_GROUP_BUDGET = 512
# Each 4-query union block collects up to 4 * GROUP_BUDGET group keys; dedup looks ahead 3 slots.
_BQ4_BLOCK_K = 4 * _BQ4_GROUP_BUDGET


@triton.autotune(configs=[_FP8_SPARSE_CONFIG], key=[])
@triton.jit
def _fp8_sparse_paged_gqa(
    Query,
    KeyCache,
    ValueCache,
    KDescale,
    VDescale,
    Selected,
    BlockMode,
    BlockTable,
    Requests,
    Positions,
    Gate,
    Output,
    Values,
    ScaleRows,
    ScaleMma,
    query_row_stride,
    query_head_stride,
    key_page_stride,
    key_token_stride,
    key_head_stride,
    value_page_stride,
    value_token_stride,
    value_head_stride,
    selected_row_stride,
    table_row_stride,
    gate_row_stride,
    gate_head_stride,
    output_row_stride,
    output_head_stride,
    SM_SCALE_LOG2: tl.constexpr,
    GROUPS: tl.constexpr,
    Q_HEADS: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    PAGE_SHIFT: tl.constexpr,
    PAGE_MASK: tl.constexpr,
    TABLE_WIDTH: tl.constexpr,
    WIDTH: tl.constexpr,
    GROUP_BUDGET: tl.constexpr,
    WRITE_MXFP8: tl.constexpr,
    DIRECT_GROUPS: tl.constexpr,
    BOUNDARY_ONLY: tl.constexpr,
):
    """Per-row FP8 sparse paged GQA with fused gate, optional MXFP8 epilogue, and BQ=4 boundary mode."""
    row = tl.program_id(0).to(tl.int64)
    if BOUNDARY_ONLY:
        if tl.load(BlockMode + (row // 4)) != 2:
            return
    kv_h = tl.program_id(1).to(tl.int64)

    ms = tl.arange(0, BM)
    ds = tl.max_contiguous(tl.multiple_of(tl.arange(0, HEAD_DIM), HEAD_DIM), HEAD_DIM)
    hm = ms < GROUPS

    req_id = tl.load(Requests + row).to(tl.int64)
    if req_id < 0:
        out_bf16 = tl.zeros((BM, HEAD_DIM), dtype=tl.bfloat16)
    else:
        q_pos = tl.load(Positions + row)
        k_desc = tl.load(KDescale).to(tl.float32)
        v_desc = tl.load(VDescale).to(tl.float32)

        q_ptrs = Query + row * query_row_stride + (kv_h * GROUPS + ms)[:, None] * query_head_stride + ds[None, :]
        q_f32 = tl.load(q_ptrs, mask=hm[:, None], other=0.0).to(tl.float32)
        q_amax = tl.maximum(tl.max(tl.abs(q_f32), axis=1), 1e-12)
        q_scale = q_amax * (1.0 / 448.0)
        q_fp8 = (q_f32 / q_scale[:, None]).to(tl.float8e4nv)
        eff_scale_log2 = q_scale * (k_desc * SM_SCALE_LOG2)

        m_i = tl.full((BM,), -float("inf"), dtype=tl.float32)
        l_i = tl.zeros((BM,), dtype=tl.float32)
        acc = tl.zeros((BM, HEAD_DIM), dtype=tl.float32)

        bt_base = BlockTable + req_id * table_row_stride
        sel_base = Selected + row * selected_row_stride
        ns = tl.arange(0, BN)
        k_base = KeyCache + kv_h * key_head_stride
        v_base = ValueCache + kv_h * value_head_stride

        n_groups = (q_pos + 1) // 4
        tail_base = n_groups * 4
        use_selected = n_groups > GROUP_BUDGET
        group_tokens: tl.constexpr = GROUP_BUDGET * 4

        for start_n in range(0, WIDTH, BN):
            col = start_n + ns
            if DIRECT_GROUPS:
                is_tail = col >= group_tokens
                col_group = col // 4
                # Dense rows (n_groups <= GROUP_BUDGET) generate groups 0..n_groups-1 without reading Selected.
                sel_g = tl.load(sel_base + col_group, mask=use_selected & (col < group_tokens), other=-1)
                dense_g = tl.where(col_group < n_groups, col_group, -1)
                g = tl.where(use_selected, sel_g, dense_g)
                pos = tl.where(
                    is_tail,
                    tail_base.to(tl.int64) + (col - group_tokens),
                    tl.where((g >= 0) & (g < n_groups), g.to(tl.int64) * 4 + (col & 3), -1),
                )
                valid = (col < WIDTH) & tl.where(
                    is_tail,
                    (pos >= 0) & (pos <= q_pos.to(tl.int64)),
                    (pos >= 0) & (pos < tail_base.to(tl.int64)),
                )
            else:
                pos = tl.load(sel_base + col, mask=col < WIDTH, other=-1).to(tl.int64)
                valid = (pos >= 0) & (pos <= q_pos.to(tl.int64))
            if tl.max(valid.to(tl.int32), axis=0) > 0:
                safe_pos = tl.where(valid, pos, 0)
                page_idx = safe_pos >> PAGE_SHIFT
                valid = valid & (page_idx < TABLE_WIDTH)
                phys_page = tl.load(bt_base + tl.minimum(page_idx, TABLE_WIDTH - 1), mask=valid, other=-1).to(tl.int64)
                valid = valid & (phys_page >= 0)
                safe_page = tl.maximum(phys_page, 0)
                in_page = (safe_pos & PAGE_MASK).to(tl.int64)

                row_off_k = tl.multiple_of(safe_page * key_page_stride + in_page * key_token_stride, HEAD_DIM)
                k_fp8 = tl.load(k_base + row_off_k[:, None] + ds[None, :], mask=valid[:, None], other=0.0)
                qk = tl.dot(q_fp8, tl.trans(k_fp8), out_dtype=tl.float32) * eff_scale_log2[:, None]
                qk = tl.where(valid[None, :], qk, -float("inf"))

                row_off_v = tl.multiple_of(safe_page * value_page_stride + in_page * value_token_stride, HEAD_DIM)
                v_fp8 = tl.load(v_base + row_off_v[:, None] + ds[None, :], mask=valid[:, None], other=0.0)

                m_ij = tl.max(qk, axis=1)
                m_new = tl.maximum(m_i, m_ij)
                alpha = tl.where(m_new > -float("inf"), tl.exp2(m_i - m_new), 0.0)
                p = tl.where(valid[None, :], tl.exp2(qk - m_new[:, None]), 0.0)
                acc = acc * alpha[:, None]
                l_i = l_i * alpha + tl.sum(p, axis=1)
                m_i = m_new
                acc = tl.dot((p * 448.0).to(tl.float8e4nv), v_fp8, acc, out_dtype=tl.float32)

        inv_l = tl.where(l_i > 0.0, 1.0 / l_i, 0.0)
        out_bf16 = (acc * (inv_l * (v_desc * (1.0 / 448.0)))[:, None]).to(tl.bfloat16)
        g_ptrs = Gate + row * gate_row_stride + (kv_h * GROUPS + ms)[:, None] * gate_head_stride + ds[None, :]
        g_val = tl.load(g_ptrs, mask=hm[:, None], other=0.0).to(tl.float32)
        out_bf16 = (out_bf16.to(tl.float32) * tl.sigmoid(g_val)).to(tl.bfloat16)

    if WRITE_MXFP8:
        total_groups: tl.constexpr = Q_HEADS * HEAD_DIM // 32
        head_groups: tl.constexpr = HEAD_DIM // 32
        xf = tl.reshape(out_bf16.to(tl.float32), (BM, head_groups, 32))
        amax = tl.max(tl.abs(xf), axis=2)
        ratio = tl.where(amax > 0.0, amax * (1.0 / 448.0), 1.0)
        exp = tl.minimum(tl.maximum(tl.ceil(tl.log2(ratio)), -127.0), 127.0)
        sc = tl.exp2(exp)
        q_val = (xf / sc[:, :, None]).to(tl.float8e4nv)
        val_off = row * (Q_HEADS * HEAD_DIM) + (kv_h * GROUPS + ms)[:, None] * HEAD_DIM + ds[None, :]
        tl.store(Values + val_off, tl.reshape(q_val, (BM, HEAD_DIM)), mask=hm[:, None])
        grp = (kv_h * GROUPS + ms)[:, None] * head_groups + tl.arange(0, head_groups)[None, :]
        b = (exp + 127.0).to(tl.uint8)
        gmask = hm[:, None] & (grp < total_groups)
        tl.store(ScaleRows + row * total_groups + grp, b, mask=gmask)
        tl.store(ScaleMma + _scale_offset(row.to(tl.int32), grp, total_groups), b, mask=gmask)
    else:
        tl.store(
            Output + row * output_row_stride + (kv_h * GROUPS + ms)[:, None] * output_head_stride + ds[None, :],
            out_bf16,
            mask=hm[:, None],
        )


@triton.autotune(configs=[_BQ4_SORT_CONFIG], key=[])
@triton.jit
def _fp8_sparse_sort_bq4(
    Selected,
    Positions,
    Requests,
    TmpSorted,
    BlockMode,
    sel_rs,
    tmp_rs,
    GROUP_BUDGET: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """Classify each 4-query block and sort its union of selected compress-4 group IDs."""
    blk = tl.program_id(0).to(tl.int64)
    row0 = blk * 4
    r0 = tl.load(Requests + row0)
    r1 = tl.load(Requests + row0 + 1)
    r2 = tl.load(Requests + row0 + 2)
    r3 = tl.load(Requests + row0 + 3)
    p0 = tl.load(Positions + row0)
    p1 = tl.load(Positions + row0 + 1)
    p2 = tl.load(Positions + row0 + 2)
    p3 = tl.load(Positions + row0 + 3)
    same_contiguous = (
        (r0 >= 0)
        & (p0 >= 0)
        & (r0 == r1)
        & (r0 == r2)
        & (r0 == r3)
        & (p1 == p0 + 1)
        & (p2 == p0 + 2)
        & (p3 == p0 + 3)
    )
    if not same_contiguous:
        tl.store(BlockMode + blk, 2)
        return
    if ((p3 + 1) // 4) <= GROUP_BUDGET:
        tl.store(BlockMode + blk, 1)
        return
    # Mixed dense/sparse boundary block (e.g. p0=2048..p3=2051): route to Mode 2 so dense rows
    # attend to groups 0..GROUP_BUDGET-1 without reading uninitialized Selected workspace slots.
    if ((p0 + 1) // 4) <= GROUP_BUDGET:
        tl.store(BlockMode + blk, 2)
        return
    tl.store(BlockMode + blk, 0)

    idx = tl.arange(0, BLOCK_K)
    q_idx = idx // GROUP_BUDGET
    g_col = idx % GROUP_BUDGET
    pos_q = p0 + q_idx
    n_groups_q = (pos_q + 1) // 4
    gid_i = tl.load(
        Selected + (row0 + q_idx) * sel_rs + g_col,
        eviction_policy="evict_first",
    )
    valid = (gid_i >= 0) & (gid_i < n_groups_q)
    gid = gid_i.to(tl.uint32)
    key = tl.where(
        valid,
        (gid << 2) | q_idx.to(tl.uint32),
        tl.full((BLOCK_K,), 0xFFFFFFFF, dtype=tl.uint32),
    )
    s_key = tl.sort(key, dim=0, descending=False)
    tl.store(TmpSorted + blk * tmp_rs + idx, s_key.to(tl.int32, bitcast=True))


@triton.autotune(configs=[_BQ4_DEDUP_CONFIG], key=[])
@triton.jit
def _fp8_sparse_dedup_bq4(
    TmpSorted,
    BlockMode,
    Positions,
    UnionGroups,
    UnionMasks,
    UnionLens,
    tmp_rs,
    u_rs,
    GROUP_BUDGET: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """Deduplicate sorted BQ=4 group keys into compact (group_id, 4-bit query mask) lists."""
    blk = tl.program_id(0).to(tl.int64)
    mode = tl.load(BlockMode + blk)
    if mode == 2:
        tl.store(UnionLens + blk, 0)
        return
    if mode == 1:
        row0 = blk * 4
        p3 = tl.load(Positions + row0 + 3)
        n_g = (p3 + 1) // 4
        c = tl.arange(0, GROUP_BUDGET)
        m = c < n_g
        tl.store(UnionGroups + blk * u_rs + c, c.to(tl.int32), mask=m)
        tl.store(UnionMasks + blk * u_rs + c, tl.full((GROUP_BUDGET,), 15, dtype=tl.uint8), mask=m)
        tl.store(UnionLens + blk, n_g.to(tl.int32))
        return

    base = blk * tmp_rs
    idx = tl.arange(0, BLOCK_K)
    k0 = tl.load(TmpSorted + base + idx, eviction_policy="evict_first").to(tl.uint32, bitcast=True)
    km1 = tl.load(
        TmpSorted + base + idx - 1, mask=idx > 0, other=-1, eviction_policy="evict_first"
    ).to(tl.uint32, bitcast=True)
    kp1 = tl.load(
        TmpSorted + base + idx + 1, mask=idx < (BLOCK_K - 1), other=-1, eviction_policy="evict_first"
    ).to(tl.uint32, bitcast=True)
    kp2 = tl.load(
        TmpSorted + base + idx + 2, mask=idx < (BLOCK_K - 2), other=-1, eviction_policy="evict_first"
    ).to(tl.uint32, bitcast=True)
    kp3 = tl.load(
        TmpSorted + base + idx + 3, mask=idx < (BLOCK_K - 3), other=-1, eviction_policy="evict_first"
    ).to(tl.uint32, bitcast=True)

    valid0 = k0 != 0xFFFFFFFF
    g0 = k0 >> 2
    is_first = valid0 & ((idx == 0) | (g0 != (km1 >> 2)))

    mask4 = (1 << (k0 & 3)).to(tl.int32)
    mask4 = mask4 | tl.where((kp1 != 0xFFFFFFFF) & ((kp1 >> 2) == g0), (1 << (kp1 & 3)).to(tl.int32), 0)
    mask4 = mask4 | tl.where((kp2 != 0xFFFFFFFF) & ((kp2 >> 2) == g0), (1 << (kp2 & 3)).to(tl.int32), 0)
    mask4 = mask4 | tl.where((kp3 != 0xFFFFFFFF) & ((kp3 >> 2) == g0), (1 << (kp3 & 3)).to(tl.int32), 0)

    out_pos = tl.cumsum(is_first.to(tl.int32), axis=0) - 1
    ubase = blk * u_rs
    tl.store(UnionGroups + ubase + out_pos, g0.to(tl.int32), mask=is_first)
    tl.store(UnionMasks + ubase + out_pos, mask4.to(tl.uint8), mask=is_first)
    tl.store(UnionLens + blk, tl.sum(is_first.to(tl.int32), axis=0))


@triton.autotune(configs=[_BQ4_GQA_CONFIG], key=[])
@triton.jit
def _fp8_sparse_paged_gqa_bq4(
    Query,
    KeyCache,
    ValueCache,
    KDescale,
    VDescale,
    UnionGroups,
    UnionMasks,
    UnionLens,
    BlockMode,
    BlockTable,
    Requests,
    Positions,
    Gate,
    Output,
    Values,
    ScaleRows,
    ScaleMma,
    query_row_stride,
    query_head_stride,
    key_page_stride,
    key_token_stride,
    key_head_stride,
    value_page_stride,
    value_token_stride,
    value_head_stride,
    union_row_stride,
    table_row_stride,
    gate_row_stride,
    gate_head_stride,
    output_row_stride,
    output_head_stride,
    SM_SCALE_LOG2: tl.constexpr,
    GROUPS: tl.constexpr,
    Q_HEADS: tl.constexpr,
    BN: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    PAGE_SHIFT: tl.constexpr,
    PAGE_MASK: tl.constexpr,
    TABLE_WIDTH: tl.constexpr,
    WRITE_MXFP8: tl.constexpr,
):
    """Bit-exact BQ=4 union-masked FP8 sparse paged GQA with fused gate and optional MXFP8 epilogue."""
    blk = tl.program_id(0).to(tl.int64)
    kv_h = tl.program_id(1).to(tl.int64)
    if tl.load(BlockMode + blk) == 2:
        return

    row0 = blk * 4
    BM: tl.constexpr = 4 * GROUPS
    ms = tl.arange(0, BM)
    q_idx = ms // GROUPS
    h_idx = ms % GROUPS
    q_bit = (1 << q_idx).to(tl.int32)
    ds = tl.max_contiguous(tl.multiple_of(tl.arange(0, HEAD_DIM), HEAD_DIM), HEAD_DIM)

    req_id = tl.load(Requests + row0).to(tl.int64)
    q_pos_vec = tl.load(Positions + row0 + q_idx)
    tail_start_vec = ((q_pos_vec + 1) // 4) * 4
    k_desc = tl.load(KDescale).to(tl.float32)
    v_desc = tl.load(VDescale).to(tl.float32)

    q_ptrs = Query + (row0 + q_idx)[:, None] * query_row_stride + (kv_h * GROUPS + h_idx)[:, None] * query_head_stride + ds[None, :]
    q_f32 = tl.load(q_ptrs).to(tl.float32)
    q_amax = tl.maximum(tl.max(tl.abs(q_f32), axis=1), 1e-12)
    q_scale = q_amax * (1.0 / 448.0)
    q_fp8 = (q_f32 / q_scale[:, None]).to(tl.float8e4nv)
    eff_scale_log2 = q_scale * (k_desc * SM_SCALE_LOG2)

    m_i = tl.full((BM,), -float("inf"), dtype=tl.float32)
    l_i = tl.zeros((BM,), dtype=tl.float32)
    acc = tl.zeros((BM, HEAD_DIM), dtype=tl.float32)

    bt_base = BlockTable + req_id * table_row_stride
    ug_base = UnionGroups + blk * union_row_stride
    um_base = UnionMasks + blk * union_row_stride
    ulen = tl.load(UnionLens + blk)
    k_base = KeyCache + kv_h * key_head_stride
    v_base = ValueCache + kv_h * value_head_stride

    ns = tl.arange(0, BN)
    g_local = ns // 4
    t_local = ns % 4
    G_PER_BN: tl.constexpr = BN // 4
    n_iters = (ulen + G_PER_BN - 1) // G_PER_BN
    for it in range(0, n_iters):
        g_col = it * G_PER_BN + g_local
        g_in = g_col < ulen
        gid = tl.load(ug_base + g_col, mask=g_in, other=-1, eviction_policy="evict_first")
        gmask = tl.load(um_base + g_col, mask=g_in, other=0, eviction_policy="evict_first").to(tl.int32)
        pos = gid.to(tl.int64) * 4 + t_local
        valid_k = g_in & (gid >= 0) & (pos >= 0)
        safe_pos = tl.where(valid_k, pos, 0)
        page_idx = safe_pos >> PAGE_SHIFT
        valid_k = valid_k & (page_idx < TABLE_WIDTH)
        phys_page = tl.load(bt_base + tl.minimum(page_idx, TABLE_WIDTH - 1), mask=valid_k, other=-1).to(tl.int64)
        valid_k = valid_k & (phys_page >= 0)
        safe_page = tl.maximum(phys_page, 0)
        in_page = safe_pos & PAGE_MASK

        row_off_k = tl.multiple_of(safe_page * key_page_stride + in_page * key_token_stride, HEAD_DIM)
        k_fp8 = tl.load(k_base + row_off_k[:, None] + ds[None, :], mask=valid_k[:, None], other=0.0)
        qk = tl.dot(q_fp8, tl.trans(k_fp8), out_dtype=tl.float32) * eff_scale_log2[:, None]
        q_valid = (
            valid_k[None, :]
            & ((gmask[None, :] & q_bit[:, None]) != 0)
            & (pos[None, :] >= 0)
            & (pos[None, :] < tail_start_vec[:, None].to(tl.int64))
        )
        qk = tl.where(q_valid, qk, -float("inf"))

        row_off_v = tl.multiple_of(safe_page * value_page_stride + in_page * value_token_stride, HEAD_DIM)
        v_fp8 = tl.load(v_base + row_off_v[:, None] + ds[None, :], mask=valid_k[:, None], other=0.0)

        m_ij = tl.max(qk, axis=1)
        m_new = tl.maximum(m_i, m_ij)
        alpha = tl.where(m_new > -float("inf"), tl.exp2(m_i - m_new), 0.0)
        p = tl.where(q_valid, tl.exp2(qk - m_new[:, None]), 0.0)
        acc = acc * alpha[:, None]
        l_i = l_i * alpha + tl.sum(p, axis=1)
        m_i = m_new
        acc = tl.dot((p * 448.0).to(tl.float8e4nv), v_fp8, acc, out_dtype=tl.float32)

    # Exact partial-tail step covering [tail_start(p0), p0 + 3] (at most 7 tokens, padded to K=32 for FP8 dot).
    p0 = tl.load(Positions + row0)
    t0 = ((p0 + 1) // 4) * 4
    ts = tl.arange(0, 32)
    t_pos = t0 + ts
    t_valid_k = ts < 8
    t_page_idx = t_pos >> PAGE_SHIFT
    t_valid_k = t_valid_k & (t_page_idx < TABLE_WIDTH)
    t_phys = tl.load(bt_base + tl.minimum(t_page_idx, TABLE_WIDTH - 1), mask=t_valid_k, other=-1).to(tl.int64)
    t_valid_k = t_valid_k & (t_phys >= 0)
    t_sp = tl.maximum(t_phys, 0)
    t_ip = (t_pos & PAGE_MASK).to(tl.int64)
    k_t = tl.load(k_base + tl.multiple_of(t_sp * key_page_stride + t_ip * key_token_stride, HEAD_DIM)[:, None] + ds[None, :], mask=t_valid_k[:, None], other=0.0)
    v_t = tl.load(v_base + tl.multiple_of(t_sp * value_page_stride + t_ip * value_token_stride, HEAD_DIM)[:, None] + ds[None, :], mask=t_valid_k[:, None], other=0.0)
    qk_t = tl.dot(q_fp8, tl.trans(k_t), out_dtype=tl.float32) * eff_scale_log2[:, None]
    q_valid_t = t_valid_k[None, :] & (t_pos[None, :] >= tail_start_vec[:, None]) & (t_pos[None, :] <= q_pos_vec[:, None])
    qk_t = tl.where(q_valid_t, qk_t, -float("inf"))
    m_ij = tl.max(qk_t, axis=1)
    m_new = tl.maximum(m_i, m_ij)
    alpha = tl.where(m_new > -float("inf"), tl.exp2(m_i - m_new), 0.0)
    p_t = tl.where(q_valid_t, tl.exp2(qk_t - m_new[:, None]), 0.0)
    acc = acc * alpha[:, None]
    l_i = l_i * alpha + tl.sum(p_t, axis=1)
    acc = tl.dot((p_t * 448.0).to(tl.float8e4nv), v_t, acc, out_dtype=tl.float32)

    inv_l = tl.where(l_i > 0.0, 1.0 / l_i, 0.0)
    out_bf16 = (acc * (inv_l * (v_desc * (1.0 / 448.0)))[:, None]).to(tl.bfloat16)
    g_ptrs = Gate + (row0 + q_idx)[:, None] * gate_row_stride + (kv_h * GROUPS + h_idx)[:, None] * gate_head_stride + ds[None, :]
    g_val = tl.load(g_ptrs).to(tl.float32)
    out_bf16 = (out_bf16.to(tl.float32) * tl.sigmoid(g_val)).to(tl.bfloat16)

    if WRITE_MXFP8:
        total_groups: tl.constexpr = Q_HEADS * HEAD_DIM // 32
        head_groups: tl.constexpr = HEAD_DIM // 32
        xf = tl.reshape(out_bf16.to(tl.float32), (BM, head_groups, 32))
        amax = tl.max(tl.abs(xf), axis=2)
        ratio = tl.where(amax > 0.0, amax * (1.0 / 448.0), 1.0)
        exp = tl.minimum(tl.maximum(tl.ceil(tl.log2(ratio)), -127.0), 127.0)
        sc = tl.exp2(exp)
        q_val = (xf / sc[:, :, None]).to(tl.float8e4nv)
        rows_vec = row0 + q_idx
        val_off = rows_vec[:, None] * (Q_HEADS * HEAD_DIM) + (kv_h * GROUPS + h_idx)[:, None] * HEAD_DIM + ds[None, :]
        tl.store(Values + val_off, tl.reshape(q_val, (BM, HEAD_DIM)))
        grp = (kv_h * GROUPS + h_idx)[:, None] * head_groups + tl.arange(0, head_groups)[None, :]
        b = (exp + 127.0).to(tl.uint8)
        gmask_s = grp < total_groups
        tl.store(ScaleRows + rows_vec[:, None] * total_groups + grp, b, mask=gmask_s)
        tl.store(ScaleMma + _scale_offset(rows_vec[:, None].to(tl.int32), grp, total_groups), b, mask=gmask_s)
    else:
        tl.store(
            Output + (row0 + q_idx)[:, None] * output_row_stride + (kv_h * GROUPS + h_idx)[:, None] * output_head_stride + ds[None, :],
            out_bf16,
        )


def _output_epilogue_operands(output: torch.Tensor | None, encoded_bases):
    if encoded_bases is not None:
        return None, encoded_bases[0], encoded_bases[1], encoded_bases[2], 1, 1
    return output, None, None, None, output.stride(0), output.stride(1)


class PreparedFp8SparseAttention:
    """Prepared FP8 tensor-core sparse paged GQA with fused output gating for SM121 prefill."""

    fuses_gate = True

    def __init__(
        self,
        query: torch.Tensor,
        key_cache: torch.Tensor,
        value_cache: torch.Tensor,
        selected: torch.Tensor,
        block_table: torch.Tensor,
        requests: torch.Tensor,
        positions: torch.Tensor,
        output: torch.Tensor,
        *,
        gate: torch.Tensor,
        k_descale: torch.Tensor,
        v_descale: torch.Tensor,
        encoded=None,
    ):
        rows, q_heads, dim = query.shape
        _, page_size, kv_heads, k_dim = key_cache.shape
        if (
            query.dtype != torch.bfloat16
            or output.dtype != torch.bfloat16
            or gate.dtype != torch.bfloat16
            or key_cache.dtype != torch.float8_e4m3fn
            or value_cache.dtype != torch.float8_e4m3fn
            or dim != 256
            or k_dim != dim
            or value_cache.shape != key_cache.shape
            or output.shape != query.shape
            or gate.shape != query.shape
            or page_size <= 0
            or (page_size & (page_size - 1)) != 0
            or q_heads % kv_heads != 0
            or selected.ndim != 2
            or selected.shape[0] != rows
            or selected.dtype != torch.int32
            or block_table.ndim != 2
            or block_table.dtype != torch.int32
            or requests.shape != (rows,)
            or positions.shape != (rows,)
            or requests.dtype not in (torch.int32, torch.int64)
            or positions.dtype not in (torch.int32, torch.int64)
            or not requests.is_contiguous()
            or not positions.is_contiguous()
            or k_descale.numel() != 1
            or v_descale.numel() != 1
            or query.stride(2) != 1
            or gate.stride(2) != 1
            or output.stride(2) != 1
            or key_cache.stride(3) != 1
            or value_cache.stride(3) != 1
            or selected.stride(1) != 1
            or block_table.stride(1) != 1
        ):
            raise ValueError(
                "FP8 sparse attention requires BF16 [rows,heads,256] query/gate/output, paged FP8 KV, "
                "contiguous int32/int64 requests/positions, 2D int32 selected/block_table, and scalar k_descale/v_descale"
            )
        self.rows = rows
        self.query = query
        self.selected = selected
        self.block_table = block_table
        self.requests = requests
        self.positions = positions
        self.gate = gate
        self.output = output
        self.k_descale = k_descale
        self.v_descale = v_descale
        self.encoded = encoded
        self.outputs_mxfp8 = encoded is not None
        self.group = q_heads // kv_heads
        self.grid = (rows, kv_heads, 1)
        page_shift = int(round(math.log2(page_size)))
        self.direct_groups = selected.shape[1] == _BQ4_GROUP_BUDGET
        self.use_bq4 = (
            rows >= 2048
            and rows % 4 == 0
            and self.group == 8
            and self.direct_groups
            and page_size >= 4
        )
        if self.outputs_mxfp8:
            self.encoded_bases = (
                encoded.values,
                encoded.scale_rows.view(torch.uint8),
                mxfp8.dense_scale_storage(encoded.scale_mma),
            )
        else:
            self.encoded_bases = None

        common_gqa_options = {
            "SM_SCALE_LOG2": (1.0 / math.sqrt(dim)) * 1.4426950408889634,
            "GROUPS": self.group,
            "Q_HEADS": q_heads,
            "HEAD_DIM": dim,
            "PAGE_SHIFT": page_shift,
            "PAGE_MASK": page_size - 1,
            "TABLE_WIDTH": block_table.shape[1],
            "WRITE_MXFP8": self.outputs_mxfp8,
        }
        per_row_options = {
            **common_gqa_options,
            "BM": max(16, triton.next_power_of_2(self.group)),
            "BN": BLOCK_N,
            "WIDTH": 2051 if self.direct_groups else selected.shape[1],
            "GROUP_BUDGET": _BQ4_GROUP_BUDGET,
            "DIRECT_GROUPS": self.direct_groups,
            "BOUNDARY_ONLY": self.use_bq4,
        }
        warm_output = None if self.outputs_mxfp8 else output

        if self.use_bq4:
            self._bq4_blocks = rows // 4
            self._bq4_grid = (self._bq4_blocks, 1, 1)
            self._bq4_gqa_grid = (self._bq4_blocks, kv_heads, 1)
            self._bq4_sort_options = {
                "GROUP_BUDGET": _BQ4_GROUP_BUDGET,
                "BLOCK_K": _BQ4_BLOCK_K,
            }
            self._bq4_dedup_options = {
                "GROUP_BUDGET": _BQ4_GROUP_BUDGET,
                "BLOCK_K": _BQ4_BLOCK_K,
            }
            self._bq4_gqa_options = {
                **common_gqa_options,
                "BN": _BQ4_BLOCK_N,
            }
            self._bq4_boundary_options = per_row_options
            dev = query.device
            tmp_s = torch.empty((self._bq4_blocks, _BQ4_BLOCK_K), dtype=torch.int32, device=dev)
            bmode = torch.empty((self._bq4_blocks,), dtype=torch.int32, device=dev)
            ugrp = torch.empty((self._bq4_blocks, _BQ4_BLOCK_K), dtype=torch.int32, device=dev)
            umsk = torch.empty((self._bq4_blocks, _BQ4_BLOCK_K), dtype=torch.uint8, device=dev)
            ulen = torch.empty((self._bq4_blocks,), dtype=torch.int32, device=dev)
            self._bq4_sort_compiled = warmup_triton(
                _fp8_sparse_sort_bq4.fn,
                (selected, positions, requests, tmp_s, bmode, selected.stride(0), tmp_s.stride(0)),
                self._bq4_grid,
                num_warps=_BQ4_SORT_CONFIG.num_warps,
                num_stages=_BQ4_SORT_CONFIG.num_stages,
                **self._bq4_sort_options,
            )
            self._bq4_dedup_compiled = warmup_triton(
                _fp8_sparse_dedup_bq4.fn,
                (tmp_s, bmode, positions, ugrp, umsk, ulen, tmp_s.stride(0), ugrp.stride(0)),
                self._bq4_grid,
                num_warps=_BQ4_DEDUP_CONFIG.num_warps,
                num_stages=_BQ4_DEDUP_CONFIG.num_stages,
                **self._bq4_dedup_options,
            )
            self._bq4_gqa_compiled = warmup_triton(
                _fp8_sparse_paged_gqa_bq4.fn,
                self._bq4_gqa_args(
                    query, key_cache, value_cache, k_descale, v_descale,
                    ugrp, umsk, ulen, bmode, block_table, requests, positions, gate,
                    warm_output, self.encoded_bases,
                ),
                self._bq4_gqa_grid,
                num_warps=_BQ4_GQA_CONFIG.num_warps,
                num_stages=_BQ4_GQA_CONFIG.num_stages,
                **self._bq4_gqa_options,
            )
            self._bq4_boundary_compiled = warmup_triton(
                _fp8_sparse_paged_gqa.fn,
                self._per_row_args(
                    query, key_cache, value_cache, k_descale, v_descale,
                    selected, bmode, block_table, requests, positions, gate,
                    warm_output, self.encoded_bases,
                ),
                self.grid,
                num_warps=_FP8_SPARSE_CONFIG.num_warps,
                num_stages=_FP8_SPARSE_CONFIG.num_stages,
                **self._bq4_boundary_options,
            )
            self.options = None
            self.compiled = None
            return

        self.options = per_row_options
        self.compiled = warmup_triton(
            _fp8_sparse_paged_gqa.fn,
            self._per_row_args(
                query, key_cache, value_cache, k_descale, v_descale,
                selected, None, block_table, requests, positions, gate,
                warm_output, self.encoded_bases,
            ),
            self.grid,
            num_warps=_FP8_SPARSE_CONFIG.num_warps,
            num_stages=_FP8_SPARSE_CONFIG.num_stages,
            **self.options,
        )

    @staticmethod
    def _per_row_args(
        query: torch.Tensor,
        key_cache: torch.Tensor,
        value_cache: torch.Tensor,
        k_descale: torch.Tensor,
        v_descale: torch.Tensor,
        selected: torch.Tensor,
        block_mode: torch.Tensor | None,
        block_table: torch.Tensor,
        requests: torch.Tensor,
        positions: torch.Tensor,
        gate: torch.Tensor,
        output: torch.Tensor | None,
        encoded_bases,
    ):
        out_ptr, vals_b, sr_b, sm_b, out_rs, out_hs = _output_epilogue_operands(output, encoded_bases)
        return (
            query,
            key_cache,
            value_cache,
            k_descale,
            v_descale,
            selected,
            block_mode,
            block_table,
            requests,
            positions,
            gate,
            out_ptr,
            vals_b,
            sr_b,
            sm_b,
            query.stride(0),
            query.stride(1),
            key_cache.stride(0),
            key_cache.stride(1),
            key_cache.stride(2),
            value_cache.stride(0),
            value_cache.stride(1),
            value_cache.stride(2),
            selected.stride(0),
            block_table.stride(0),
            gate.stride(0),
            gate.stride(1),
            out_rs,
            out_hs,
        )

    @staticmethod
    def _bq4_gqa_args(
        query: torch.Tensor,
        key_cache: torch.Tensor,
        value_cache: torch.Tensor,
        k_descale: torch.Tensor,
        v_descale: torch.Tensor,
        union_groups: torch.Tensor,
        union_masks: torch.Tensor,
        union_lens: torch.Tensor,
        block_mode: torch.Tensor,
        block_table: torch.Tensor,
        requests: torch.Tensor,
        positions: torch.Tensor,
        gate: torch.Tensor,
        output: torch.Tensor | None,
        encoded_bases,
    ):
        out_ptr, vals_b, sr_b, sm_b, out_rs, out_hs = _output_epilogue_operands(output, encoded_bases)
        return (
            query,
            key_cache,
            value_cache,
            k_descale,
            v_descale,
            union_groups,
            union_masks,
            union_lens,
            block_mode,
            block_table,
            requests,
            positions,
            gate,
            out_ptr,
            vals_b,
            sr_b,
            sm_b,
            query.stride(0),
            query.stride(1),
            key_cache.stride(0),
            key_cache.stride(1),
            key_cache.stride(2),
            value_cache.stride(0),
            value_cache.stride(1),
            value_cache.stride(2),
            union_groups.stride(0),
            block_table.stride(0),
            gate.stride(0),
            gate.stride(1),
            out_rs,
            out_hs,
        )

    def functional(self, *, session):
        del session
        self.output_layout = (tuple(self.output.shape), tuple(self.output.stride()), self.output.dtype)
        self.encoding_layout = (
            tuple((tuple(base.shape), base.dtype) for base in self.encoded_bases)
            if self.encoded_bases is not None
            else ()
        )
        self.query = self.selected = self.block_table = None
        self.requests = self.positions = self.gate = self.output = None
        self.k_descale = self.v_descale = None
        self.encoded = self.encoded_bases = None
        return self

    def _run_bq4(
        self,
        query: torch.Tensor,
        key_cache: torch.Tensor,
        value_cache: torch.Tensor,
        selected: torch.Tensor,
        block_table: torch.Tensor,
        requests: torch.Tensor,
        positions: torch.Tensor,
        gate: torch.Tensor,
        k_descale: torch.Tensor,
        v_descale: torch.Tensor,
        output: torch.Tensor | None,
        encoded_bases,
    ):
        dev = query.device
        nb = self._bq4_blocks
        tmp_s = torch.empty((nb, _BQ4_BLOCK_K), dtype=torch.int32, device=dev)
        bmode = torch.empty((nb,), dtype=torch.int32, device=dev)
        ugrp = torch.empty((nb, _BQ4_BLOCK_K), dtype=torch.int32, device=dev)
        umsk = torch.empty((nb, _BQ4_BLOCK_K), dtype=torch.uint8, device=dev)
        ulen = torch.empty((nb,), dtype=torch.int32, device=dev)

        launch_triton(
            _fp8_sparse_sort_bq4,
            self._bq4_sort_compiled,
            (selected, positions, requests, tmp_s, bmode, selected.stride(0), tmp_s.stride(0)),
            self._bq4_grid,
            **self._bq4_sort_options,
        )
        launch_triton(
            _fp8_sparse_dedup_bq4,
            self._bq4_dedup_compiled,
            (tmp_s, bmode, positions, ugrp, umsk, ulen, tmp_s.stride(0), ugrp.stride(0)),
            self._bq4_grid,
            **self._bq4_dedup_options,
        )
        launch_triton(
            _fp8_sparse_paged_gqa_bq4,
            self._bq4_gqa_compiled,
            self._bq4_gqa_args(
                query, key_cache, value_cache, k_descale, v_descale,
                ugrp, umsk, ulen, bmode, block_table, requests, positions, gate,
                output, encoded_bases,
            ),
            self._bq4_gqa_grid,
            **self._bq4_gqa_options,
        )
        launch_triton(
            _fp8_sparse_paged_gqa,
            self._bq4_boundary_compiled,
            self._per_row_args(
                query, key_cache, value_cache, k_descale, v_descale,
                selected, bmode, block_table, requests, positions, gate,
                output, encoded_bases,
            ),
            self.grid,
            **self._bq4_boundary_options,
        )
        return encoded_bases if self.outputs_mxfp8 else output

    def __call__(
        self,
        key_cache: torch.Tensor,
        value_cache: torch.Tensor,
        *,
        query: torch.Tensor | None = None,
        selected: torch.Tensor | None = None,
        block_table: torch.Tensor | None = None,
        requests: torch.Tensor | None = None,
        positions: torch.Tensor | None = None,
        gate: torch.Tensor | None = None,
        k_descale: torch.Tensor | None = None,
        v_descale: torch.Tensor | None = None,
    ):
        if self.output is None:
            if self.outputs_mxfp8:
                output = None
                encoded_bases = allocate_mxfp8_activation_bases(self.encoding_layout, self.rows, query.device)
            else:
                shape, stride, dtype = self.output_layout
                output = torch.empty_strided(shape, stride, dtype=dtype, device=query.device)
                encoded_bases = None
        else:
            query, selected, block_table = self.query, self.selected, self.block_table
            requests, positions, gate = self.requests, self.positions, self.gate
            k_descale, v_descale = self.k_descale, self.v_descale
            output = None if self.outputs_mxfp8 else self.output
            encoded_bases = self.encoded_bases

        if self.use_bq4:
            return self._run_bq4(
                query, key_cache, value_cache, selected, block_table,
                requests, positions, gate, k_descale, v_descale, output, encoded_bases,
            )

        launch_triton(
            _fp8_sparse_paged_gqa,
            self.compiled,
            self._per_row_args(
                query, key_cache, value_cache, k_descale, v_descale,
                selected, None, block_table, requests, positions, gate,
                output, encoded_bases,
            ),
            self.grid,
            **self.options,
        )
        return encoded_bases if self.outputs_mxfp8 else output


__all__ = ["PreparedFp8SparseAttention"]
