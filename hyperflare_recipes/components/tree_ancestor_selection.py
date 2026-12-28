# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Reusable MXFP4 tree-ancestor scoring, top-K merge, and hierarchical newest-block pinning.

Assumptions and cache contract:
- Targets 32-head MXFP4 block-scaled sparse-indexer caches matching ``b12x.attention.dsa_indexer``
  (64 packed E2M1 bytes and 4 UE8M0 scale bytes per indexed token).
- Assumes 128-token logical KV pages (``DEFAULT_PAGE_TOKENS = 128``), giving 128 ratio-1
  records or 64 ratio-2 records per page.
- Query widths per verification step are bounded to ``1 <= max_query_tokens <= 64``; when a
  dedicated scratch page is configured, ``rows * max_query_tokens`` must fit inside one page
  (``128 // ratio`` records).
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import triton
import triton.language as tl

from .mxfp4_indexer import (
    PreparedMXFP4Indexer,
    _dispatch_select as _dispatch_mxfp4_select,
    _dsa_supports_persistent_merge_state,
    _quantize as _index_quantize,
)

DEFAULT_PAGE_TOKENS = 128


@dataclass(frozen=True)
class TreeGlobalKVGeometry:
    """Read-only per-ratio tree global-KV staging plan for one verification forward."""

    ratio: int
    logical_slots: torch.Tensor
    physical_slots: torch.Tensor
    pair_even_tok: torch.Tensor
    pair_use_pending: torch.Tensor
    comp_pos: torch.Tensor
    committed_lengths: torch.Tensor
    merged_index_lengths: torch.Tensor
    active_width: torch.Tensor
    anc_logical_slots: torch.Tensor
    anc_physical_slots: torch.Tensor
    anc_counts: torch.Tensor
    max_anc: int
    comp_angles: torch.Tensor | None = None
    uses_scratch_page: bool = False


@triton.jit
def _compute_tree_global_kv_plan_kernel(
    Positions,
    Starts,
    QueryStartLoc,
    PageTable,
    TreeParents,
    OutLogicalSlots,
    OutPhysicalSlots,
    OutPairEvenTok,
    OutPairUsePending,
    OutCompPos,
    OutCommittedLengths,
    OutMergedIndexLengths,
    OutAncLogicalSlots,
    OutAncPhysicalSlots,
    OutAncCounts,
    OutActiveWidth,
    PT_STRIDE: tl.constexpr,
    MAX_BLOCKS: tl.constexpr,
    RATIO: tl.constexpr,
    MAX_W: tl.constexpr,
    ANC_BLOCK: tl.constexpr,
    TOTAL_TOKENS: tl.constexpr,
    ROWS: tl.constexpr,
    SCRATCH_PAGE_ID: tl.constexpr,
    PAGE_TOKENS: tl.constexpr = 128,
    TAIL_TILE: tl.constexpr = 16,
):
    """Build read-only staging slots and precomputed root-to-leaf ancestor lists for tree global KV."""
    pid = tl.program_id(0).to(tl.int64)
    anc_cols = tl.arange(0, ANC_BLOCK)
    anc_mask = anc_cols < MAX_W

    if pid >= ROWS:
        tile_id = pid - ROWS
        tail_start = tl.load(QueryStartLoc + ROWS).to(tl.int64)
        tile_start = tile_id * TAIL_TILE
        if tile_start + TAIL_TILE <= tail_start:
            return
        tok_offs = tile_start + tl.arange(0, TAIL_TILE).to(tl.int64)
        is_tail = (tok_offs >= tail_start) & (tok_offs < TOTAL_TOKENS)
        tl.store(
            OutLogicalSlots + tok_offs,
            tl.full((TAIL_TILE,), -1, tl.int64),
            mask=is_tail,
        )
        tl.store(
            OutPhysicalSlots + tok_offs,
            tl.full((TAIL_TILE,), -1, tl.int64),
            mask=is_tail,
        )
        tl.store(
            OutPairEvenTok + tok_offs,
            tl.full((TAIL_TILE,), -1, tl.int32),
            mask=is_tail,
        )
        tl.store(
            OutPairUsePending + tok_offs,
            tl.zeros((TAIL_TILE,), tl.int32),
            mask=is_tail,
        )
        tl.store(
            OutCompPos + tok_offs,
            tl.zeros((TAIL_TILE,), tl.int64),
            mask=is_tail,
        )
        tl.store(
            OutCommittedLengths + tok_offs,
            tl.zeros((TAIL_TILE,), tl.int32),
            mask=is_tail,
        )
        tl.store(
            OutMergedIndexLengths + tok_offs,
            tl.zeros((TAIL_TILE,), tl.int32),
            mask=is_tail,
        )
        tl.store(
            OutAncCounts + tok_offs,
            tl.zeros((TAIL_TILE,), tl.int32),
            mask=is_tail,
        )
        anc_2d_mask = is_tail[:, None] & anc_mask[None, :]
        anc_2d_offs = tok_offs[:, None] * MAX_W + anc_cols[None, :].to(tl.int64)
        tl.store(
            OutAncLogicalSlots + anc_2d_offs,
            tl.full((TAIL_TILE, ANC_BLOCK), -1, tl.int32),
            mask=anc_2d_mask,
        )
        tl.store(
            OutAncPhysicalSlots + anc_2d_offs,
            tl.full((TAIL_TILE, ANC_BLOCK), -1, tl.int64),
            mask=anc_2d_mask,
        )
        return

    req = pid
    q_beg = tl.load(QueryStartLoc + req).to(tl.int64)
    q_end = tl.load(QueryStartLoc + req + 1).to(tl.int64)
    w_req = tl.maximum(q_end - q_beg, 0)
    req_max_committed = tl.full((), 0, tl.int32)

    if w_req > 0:
        start = tl.maximum(tl.load(Starts + req).to(tl.int64), 0)
        rec_per_page: tl.constexpr = PAGE_TOKENS // RATIO
        committed_len = start // RATIO
        p0 = start // PAGE_TOKENS
        p_last = tl.minimum((start + w_req - 1) // PAGE_TOKENS, MAX_BLOCKS - 1)

        if SCRATCH_PAGE_ID >= 0:
            stage_logical_page = tl.minimum(
                tl.full((), SCRATCH_PAGE_ID, tl.int64), MAX_BLOCKS - 1
            )
            stage_phys_page = tl.load(
                PageTable + req * PT_STRIDE + stage_logical_page
            ).to(tl.int64)
            stage_off_base = req * MAX_W
        else:
            p0_clamped = tl.minimum(p0, MAX_BLOCKS - 1)
            page_p0 = tl.load(PageTable + req * PT_STRIDE + p0_clamped).to(tl.int64)
            page_p_last = tl.load(PageTable + req * PT_STRIDE + p_last).to(tl.int64)
            use_next_page = (
                (p_last > p0) & (page_p_last >= 0) & (page_p_last != page_p0)
            )
            stage_logical_page = tl.where(use_next_page, p_last, p0_clamped)
            stage_phys_page = tl.where(use_next_page, page_p_last, page_p0)
            stage_off_base = tl.where(use_next_page, 0, (start % PAGE_TOKENS) // RATIO)

        emit_rank = tl.full((), 0, tl.int64)
        for u in range(MAX_W):
            if u < w_req:
                tok = q_beg + u
                pos = tl.load(Positions + tok).to(tl.int64)
                live = pos >= 0
                if RATIO == 2:
                    emits = live & ((pos & 1) == 1)
                    c_pos = tl.maximum(pos - 1, 0)
                else:
                    emits = live
                    c_pos = tl.maximum(pos, 0)

                in_bounds = (stage_off_base + emit_rank) < rec_per_page
                valid_emit = emits & in_bounds & (stage_phys_page >= 0)
                l_slot = tl.where(
                    valid_emit,
                    stage_logical_page * rec_per_page + stage_off_base + emit_rank,
                    -1,
                )
                p_slot = tl.where(
                    valid_emit,
                    stage_phys_page * rec_per_page + stage_off_base + emit_rank,
                    -1,
                )
                par = tl.load(TreeParents + tok).to(tl.int64)
                use_pend = valid_emit & (par < 0)
                even_tok = tl.where(valid_emit & (par >= 0), q_beg + par, -1)
                c_len_i32 = tl.where(live, committed_len, 0).to(tl.int32)
                req_max_committed = tl.maximum(req_max_committed, c_len_i32)

                tl.store(OutLogicalSlots + tok, l_slot)
                tl.store(OutPhysicalSlots + tok, p_slot)
                tl.store(OutPairEvenTok + tok, even_tok.to(tl.int32))
                tl.store(OutPairUsePending + tok, use_pend.to(tl.int32))
                tl.store(OutCompPos + tok, tl.where(valid_emit, c_pos, 0))
                tl.store(OutCommittedLengths + tok, c_len_i32)
                emit_rank += valid_emit.to(tl.int64)

        for u in range(MAX_W):
            if u < w_req:
                tok = q_beg + u
                pos = tl.load(Positions + tok).to(tl.int64)
                live = pos >= 0
                anc_l_rev = tl.full((ANC_BLOCK,), -1, tl.int32)
                anc_p_rev = tl.full((ANC_BLOCK,), -1, tl.int64)
                anc_emit = tl.full((), 0, tl.int64)
                if live:
                    cur = tl.full((), u, tl.int64)
                    for _ in tl.range(0, MAX_W, num_stages=1):
                        valid_cur = cur >= 0
                        safe_t = q_beg + tl.maximum(cur, 0)
                        c_l = tl.load(
                            OutLogicalSlots + safe_t, mask=valid_cur, other=-1
                        ).to(tl.int64)
                        c_p = tl.load(
                            OutPhysicalSlots + safe_t, mask=valid_cur, other=-1
                        ).to(tl.int64)
                        keep = valid_cur & (c_l >= 0)
                        anc_l_rev = tl.where(
                            (anc_cols == anc_emit) & keep, c_l.to(tl.int32), anc_l_rev
                        )
                        anc_p_rev = tl.where(
                            (anc_cols == anc_emit) & keep, c_p, anc_p_rev
                        )
                        anc_emit += keep.to(tl.int64)
                        nxt = tl.load(
                            TreeParents + safe_t, mask=valid_cur, other=-1
                        ).to(tl.int64)
                        cur = tl.where(valid_cur, nxt, -1)
                in_anc = anc_cols < anc_emit
                rev_idx = tl.where(in_anc, anc_emit.to(tl.int32) - 1 - anc_cols, 0)
                anc_l_fwd = tl.where(in_anc, tl.gather(anc_l_rev, rev_idx, 0), -1)
                anc_p_fwd = tl.where(in_anc, tl.gather(anc_p_rev, rev_idx, 0), -1)
                tl.store(
                    OutAncLogicalSlots + tok * MAX_W + anc_cols,
                    anc_l_fwd,
                    mask=anc_mask,
                )
                tl.store(
                    OutAncPhysicalSlots + tok * MAX_W + anc_cols,
                    anc_p_fwd,
                    mask=anc_mask,
                )
                tl.store(OutAncCounts + tok, anc_emit.to(tl.int32))
                merged_len = tl.where(
                    live, tl.minimum(committed_len + anc_emit, 512), 0
                )
                tl.store(OutMergedIndexLengths + tok, merged_len.to(tl.int32))

    if ROWS == 1:
        tl.store(OutActiveWidth, req_max_committed)


@triton.jit
def _gather_tree_ratio2_pairs_kernel(
    Values,
    Gates,
    PoolPendingValues,
    PoolPendingGates,
    Requests,
    StateRows,
    PhysicalSlots,
    PairEvenTok,
    PairUsePending,
    CompPos,
    OutPairValues,
    OutPairGates,
    OutPairSlots,
    OutPairStarts,
    VAL_STRIDE: tl.constexpr,
    GATE_STRIDE: tl.constexpr,
    PV_STRIDE: tl.constexpr,
    PG_STRIDE: tl.constexpr,
    OUT_V_STRIDE: tl.constexpr,
    OUT_G_STRIDE: tl.constexpr,
    DIM: tl.constexpr,
):
    """Pack ratio=2 (even, odd) tree node pairs into [2*T, 512] directly from pool pending state."""
    tok = tl.program_id(0).to(tl.int64)
    p_slot = tl.load(PhysicalSlots + tok).to(tl.int64)
    cols = tl.arange(0, DIM)
    dst_even = 2 * tok
    dst_odd = 2 * tok + 1
    if p_slot < 0:
        tl.store(OutPairSlots + dst_even, -1)
        tl.store(OutPairSlots + dst_odd, -1)
        tl.store(OutPairStarts + tok, 0)
        tl.store(OutPairValues + dst_even * OUT_V_STRIDE + cols, 0.0)
        tl.store(OutPairGates + dst_even * OUT_G_STRIDE + cols, 0.0)
        tl.store(OutPairValues + dst_odd * OUT_V_STRIDE + cols, 0.0)
        tl.store(OutPairGates + dst_odd * OUT_G_STRIDE + cols, 0.0)
        return

    req = tl.load(Requests + tok).to(tl.int64)
    use_pend = tl.load(PairUsePending + tok) != 0
    even_tok = tl.load(PairEvenTok + tok).to(tl.int64)
    c_pos = tl.load(CompPos + tok).to(tl.int64)

    if use_pend:
        srow = tl.maximum(tl.load(StateRows + req).to(tl.int64), 0)
        ev = tl.load(PoolPendingValues + srow * PV_STRIDE + cols)
        eg = tl.load(PoolPendingGates + srow * PG_STRIDE + cols)
    else:
        ev = tl.load(Values + even_tok * VAL_STRIDE + cols)
        eg = tl.load(Gates + even_tok * GATE_STRIDE + cols)
    ov = tl.load(Values + tok * VAL_STRIDE + cols)
    og = tl.load(Gates + tok * GATE_STRIDE + cols)

    tl.store(OutPairValues + dst_even * OUT_V_STRIDE + cols, ev)
    tl.store(OutPairGates + dst_even * OUT_G_STRIDE + cols, eg)
    tl.store(OutPairValues + dst_odd * OUT_V_STRIDE + cols, ov)
    tl.store(OutPairGates + dst_odd * OUT_G_STRIDE + cols, og)
    tl.store(OutPairSlots + dst_even, -1)
    tl.store(OutPairSlots + dst_odd, p_slot)
    tl.store(OutPairStarts + tok, c_pos)


@triton.jit
def _mxfp4_score_tile_ord(
    q_u8,
    qs_u8,
    k_u8,
    ks_u8,
    w_bf16,
    N_TILE: tl.constexpr,
):
    """Score ``N_TILE`` MXFP4 keys against 32 query heads and return ordered BF16 uint16 scores."""
    d = tl.dot_scaled(q_u8, qs_u8, "e2m1", tl.trans(k_u8), ks_u8, "e2m1")
    d_relu = tl.maximum(d, 0.0).to(tl.bfloat16)
    prod_f32 = (
        (d_relu.to(tl.float32) * w_bf16[:, None].to(tl.float32))
        .to(tl.bfloat16)
        .to(tl.float32)
    )

    p = tl.permute(tl.reshape(prod_f32, (4, 4, 2, N_TILE)), (3, 1, 0, 2))
    p_lo, p_hi = tl.split(p)
    p_lo_e, p_lo_o = tl.split(tl.reshape(p_lo, (N_TILE, 4, 2, 2)))
    p_hi_e, p_hi_o = tl.split(tl.reshape(p_hi, (N_TILE, 4, 2, 2)))
    h0_lo, h2_lo = tl.split(p_lo_e)
    h1_lo, h3_lo = tl.split(p_lo_o)
    h0_hi, h2_hi = tl.split(p_hi_e)
    h1_hi, h3_hi = tl.split(p_hi_o)
    tot_r = (
        ((((((0.0 + h0_lo) + h0_hi) + h1_lo) + h1_hi) + h2_lo) + h2_hi) + h3_lo
    ) + h3_hi
    te, to = tl.split(tl.reshape(tot_r, (N_TILE, 2, 2)))
    t0, t2 = tl.split(te)
    t1, t3 = tl.split(to)
    tot = (t0 + t1) + (t2 + t3)

    bf_bits = tot.to(tl.bfloat16).to(tl.uint16, bitcast=True).to(tl.uint32)
    neg = (bf_bits & 0x8000) != 0
    return tl.where(neg, (bf_bits ^ 0xFFFF) & 0xFFFF, bf_bits ^ 0x8000)


@triton.jit
def _score_tree_merge_candidates_kernel(
    SelectedIn,
    Positions,
    Requests,
    PageTable,
    CommittedLengths,
    AncPhysSlots,
    AncCounts,
    QMxfp4,
    QScales,
    IndexWeights,
    IndexCache,
    OutScoresOrd,
    num_pages,
    SEL_IN_STRIDE: tl.constexpr,
    PT_STRIDE: tl.constexpr,
    MAX_BLOCKS: tl.constexpr,
    ANC_P_STRIDE: tl.constexpr,
    QM_S0: tl.constexpr,
    QM_S1: tl.constexpr,
    QS_S0: tl.constexpr,
    QS_S1: tl.constexpr,
    IW_STRIDE: tl.constexpr,
    CACHE_STRIDE: tl.constexpr,
    OUT_SCORE_STRIDE: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    MAX_ANC: tl.constexpr,
):
    """Score committed top-512 and staged ancestor keys with hardware MXFP4 block-scaled MMA."""
    tok = tl.program_id(0).to(tl.int64)
    tile = tl.program_id(1).to(tl.int64)
    pos = tl.load(Positions + tok).to(tl.int64)
    anc_cnt = tl.load(AncCounts + tok).to(tl.int64)
    committed_len = tl.load(CommittedLengths + tok).to(tl.int64)
    if (pos < 0) | (anc_cnt <= 0) | (committed_len + anc_cnt <= 512):
        return
    if tile >= 16:
        if (tile - 16) * 32 >= anc_cnt:
            return

    k_offs = tl.arange(0, 32).to(tl.int64)
    if tile < 16:
        c_idx = tile * 32 + k_offs
        l_slot = tl.load(SelectedIn + tok * SEL_IN_STRIDE + c_idx).to(tl.int64)
        req = tl.load(Requests + tok).to(tl.int64)
        in_range = (c_idx < committed_len) & (l_slot >= 0) & (l_slot < committed_len)
        l_page = l_slot // PAGE_SIZE
        l_off = l_slot % PAGE_SIZE
        page_ok = in_range & (l_page < MAX_BLOCKS)
        phys_page = tl.load(
            PageTable + req * PT_STRIDE + tl.where(page_ok, l_page, 0),
            mask=page_ok,
            other=-1,
        ).to(tl.int64)
        key_valid = page_ok & (phys_page >= 0) & (phys_page < num_pages)
        p_slots = tl.where(key_valid, phys_page * PAGE_SIZE + l_off, 0)
    else:
        a_idx = (tile - 16) * 32 + k_offs
        in_anc = (a_idx < anc_cnt) & (a_idx < MAX_ANC)
        raw_p = tl.load(
            AncPhysSlots + tok * ANC_P_STRIDE + tl.where(in_anc, a_idx, 0),
            mask=in_anc,
            other=-1,
        ).to(tl.int64)
        phys_page = raw_p // PAGE_SIZE
        key_valid = in_anc & (raw_p >= 0) & (phys_page < num_pages)
        p_slots = tl.where(key_valid, raw_p, 0)

    phys_pages = p_slots // PAGE_SIZE
    slot_in_page = p_slots % PAGE_SIZE
    k_data_base = phys_pages * CACHE_STRIDE + slot_in_page * 64
    k_scale_base = phys_pages * CACHE_STRIDE + PAGE_SIZE * 64 + slot_in_page * 4

    h_offs = tl.arange(0, 32).to(tl.int64)
    b64_offs = tl.arange(0, 64).to(tl.int64)
    s4_offs = tl.arange(0, 4).to(tl.int64)

    q_u8 = tl.load(QMxfp4 + tok * QM_S0 + h_offs[:, None] * QM_S1 + b64_offs[None, :])
    qs_u8 = tl.load(QScales + tok * QS_S0 + h_offs[:, None] * QS_S1 + s4_offs[None, :])
    k_u8 = tl.load(
        IndexCache + k_data_base[:, None] + b64_offs[None, :],
        mask=key_valid[:, None],
        other=0,
    )
    ks_u8 = tl.load(
        IndexCache + k_scale_base[:, None] + s4_offs[None, :],
        mask=key_valid[:, None],
        other=127,
    )
    w_bf16 = tl.load(IndexWeights + tok * IW_STRIDE + h_offs).to(tl.bfloat16)

    ord_key = _mxfp4_score_tile_ord(q_u8, qs_u8, k_u8, ks_u8, w_bf16, 32)
    out_val = tl.where(key_valid, ord_key, 0).to(tl.uint16)
    tl.store(OutScoresOrd + tok * OUT_SCORE_STRIDE + tile * 32 + k_offs, out_val)


@triton.jit
def _merge_tree_ancestors_into_selected_kernel(
    SelectedIn,
    SelectedOut,
    Positions,
    CommittedLengths,
    AncLogicalSlots,
    AncCounts,
    ScoresOrd,
    SEL_IN_STRIDE: tl.constexpr,
    SEL_OUT_STRIDE: tl.constexpr,
    ANC_L_STRIDE: tl.constexpr,
    SCORE_STRIDE: tl.constexpr,
    MAX_ANC: tl.constexpr,
    HAS_SCORES: tl.constexpr,
    ANC_TILE: tl.constexpr = 16,
):
    """Merge branch-visible staged ancestor slots into top-512 ``selected[tok, :512]``."""
    tok = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, 512)
    base_sel = tl.load(SelectedIn + tok * SEL_IN_STRIDE + cols)
    pos = tl.load(Positions + tok).to(tl.int64)
    if pos < 0:
        tl.store(SelectedOut + tok * SEL_OUT_STRIDE + cols, -1)
        return

    committed_len = tl.load(CommittedLengths + tok).to(tl.int64)
    anc_cnt = tl.load(AncCounts + tok).to(tl.int64)
    if anc_cnt <= 0:
        tl.store(
            SelectedOut + tok * SEL_OUT_STRIDE + cols,
            tl.where(cols < committed_len, base_sel, -1),
        )
        return

    if committed_len + anc_cnt <= 512:
        out_sel = tl.where(cols < committed_len, base_sel, -1)
        in_anc_dst = (cols >= committed_len) & (cols < committed_len + anc_cnt)
        anc_idx = tl.where(in_anc_dst, cols - committed_len, 0)
        anc_slot = tl.load(
            AncLogicalSlots + tok * ANC_L_STRIDE + anc_idx, mask=in_anc_dst, other=-1
        )
        out_sel = tl.where(in_anc_dst, anc_slot, out_sel)
        tl.store(SelectedOut + tok * SEL_OUT_STRIDE + cols, out_sel)
        return

    if HAS_SCORES:
        c_ord = tl.load(ScoresOrd + tok * SCORE_STRIDE + cols).to(tl.int32)
        c_valid = (cols < committed_len) & (base_sel >= 0) & (c_ord > 0x007F)
        c_keys = tl.where(c_valid, (c_ord << 10) | (1023 - cols), 0)

        a_offs = tl.arange(0, ANC_TILE)
        in_anc = (a_offs < anc_cnt) & (a_offs < MAX_ANC)
        a_slots_vec = tl.load(
            AncLogicalSlots + tok * ANC_L_STRIDE + tl.where(in_anc, a_offs, 0),
            mask=in_anc,
            other=-1,
        ).to(tl.int32)
        a_ord_vec = tl.load(
            ScoresOrd + tok * SCORE_STRIDE + 512 + tl.where(in_anc, a_offs, 0),
            mask=in_anc,
            other=0,
        ).to(tl.int32)
        a_valid = in_anc & (a_slots_vec >= 0) & (a_ord_vec > 0x007F)
        a_keys_vec = tl.where(a_valid, (a_ord_vec << 10) | (1023 - (512 + a_offs)), 0)

        max_a_key = tl.max(a_keys_vec, axis=0)
        min_c_key = tl.min(c_keys, axis=0)
        if (max_a_key <= min_c_key) & (min_c_key >= 131072):
            tl.store(SelectedOut + tok * SEL_OUT_STRIDE + cols, base_sel)
            return

        c_keep = c_valid
        a_keep = tl.zeros((ANC_TILE,), dtype=tl.int1)
        for _ in tl.range(0, MAX_ANC, num_stages=1):
            if max_a_key > min_c_key:
                best_a = tl.argmax(a_keys_vec, axis=0)
                victim_c = tl.argmin(c_keys, axis=0)
                c_keep = tl.where(cols == victim_c, False, c_keep)
                c_keys = tl.where(cols == victim_c, 0x7FFFFFFF, c_keys)
                a_keep = tl.where(a_offs == best_a, True, a_keep)
                a_keys_vec = tl.where(a_offs == best_a, 0, a_keys_vec)
                max_a_key = tl.max(a_keys_vec, axis=0)
                min_c_key = tl.min(c_keys, axis=0)

        c_dst = tl.cumsum(c_keep.to(tl.int32), axis=0) - 1
        n_c = tl.sum(c_keep.to(tl.int32), axis=0)
        a_dst = n_c + tl.cumsum(a_keep.to(tl.int32), axis=0) - 1
        n_a = tl.sum(a_keep.to(tl.int32), axis=0)
        n_tot = n_c + n_a

        out_base = SelectedOut + tok * SEL_OUT_STRIDE
        tl.store(out_base + c_dst, base_sel, mask=c_keep)
        tl.store(out_base + a_dst, a_slots_vec, mask=a_keep)
        tl.store(out_base + cols, -1, mask=cols >= n_tot)
        return

    base_write = tl.minimum(committed_len, 512 - anc_cnt)
    out_sel = tl.where(cols < committed_len, base_sel, -1)
    in_anc_dst = (cols >= base_write) & (cols < base_write + anc_cnt)
    anc_idx = tl.where(in_anc_dst, cols - base_write, 0)
    anc_slot = tl.load(
        AncLogicalSlots + tok * ANC_L_STRIDE + anc_idx, mask=in_anc_dst, other=-1
    )
    out_sel = tl.where(in_anc_dst, anc_slot, out_sel)
    tl.store(SelectedOut + tok * SEL_OUT_STRIDE + cols, out_sel)


@triton.jit
def _fused_score_and_merge_tree_ancestors_kernel(
    SelectedIn,
    CommittedScores,
    SelectedOut,
    OutAncScoresOrd,
    Positions,
    CommittedLengths,
    AncLogicalSlots,
    AncPhysSlots,
    AncCounts,
    QMxfp4,
    QScales,
    IndexWeights,
    IndexCache,
    num_pages,
    SEL_IN_STRIDE: tl.constexpr,
    CSCORE_STRIDE: tl.constexpr,
    SEL_OUT_STRIDE: tl.constexpr,
    ANC_OUT_STRIDE: tl.constexpr,
    ANC_L_STRIDE: tl.constexpr,
    ANC_P_STRIDE: tl.constexpr,
    QM_S0: tl.constexpr,
    QM_S1: tl.constexpr,
    QS_S0: tl.constexpr,
    QS_S1: tl.constexpr,
    IW_STRIDE: tl.constexpr,
    CACHE_STRIDE: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    MAX_ANC: tl.constexpr,
    ANC_TILE: tl.constexpr,
    SAVE_ANC_SCORES: tl.constexpr,
):
    """Score staged tree ancestors and merge them into committed top-512 in a single CTA per token."""
    tok = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, 512)
    base_sel = tl.load(SelectedIn + tok * SEL_IN_STRIDE + cols)
    pos = tl.load(Positions + tok).to(tl.int64)
    if pos < 0:
        tl.store(SelectedOut + tok * SEL_OUT_STRIDE + cols, -1)
        return

    committed_len = tl.load(CommittedLengths + tok).to(tl.int64)
    anc_cnt = tl.load(AncCounts + tok).to(tl.int64)
    if anc_cnt <= 0:
        tl.store(
            SelectedOut + tok * SEL_OUT_STRIDE + cols,
            tl.where(cols < committed_len, base_sel, -1),
        )
        return

    if committed_len + anc_cnt <= 512:
        out_sel = tl.where(cols < committed_len, base_sel, -1)
        in_anc_dst = (cols >= committed_len) & (cols < committed_len + anc_cnt)
        anc_idx = tl.where(in_anc_dst, cols - committed_len, 0)
        anc_slot = tl.load(
            AncLogicalSlots + tok * ANC_L_STRIDE + anc_idx, mask=in_anc_dst, other=-1
        )
        out_sel = tl.where(in_anc_dst, anc_slot, out_sel)
        tl.store(SelectedOut + tok * SEL_OUT_STRIDE + cols, out_sel)
        return

    a_offs = tl.arange(0, ANC_TILE)
    a_offs_i64 = a_offs.to(tl.int64)
    in_anc = (a_offs_i64 < anc_cnt) & (a_offs_i64 < MAX_ANC)
    raw_p = tl.load(
        AncPhysSlots + tok * ANC_P_STRIDE + tl.where(in_anc, a_offs_i64, 0),
        mask=in_anc,
        other=-1,
    ).to(tl.int64)
    phys_page = raw_p // PAGE_SIZE
    key_valid = in_anc & (raw_p >= 0) & (phys_page < num_pages)
    p_slots = tl.where(key_valid, raw_p, 0)
    phys_pages = p_slots // PAGE_SIZE
    slot_in_page = p_slots % PAGE_SIZE
    k_data_base = phys_pages * CACHE_STRIDE + slot_in_page * 64
    k_scale_base = phys_pages * CACHE_STRIDE + PAGE_SIZE * 64 + slot_in_page * 4

    h_offs = tl.arange(0, 32).to(tl.int64)
    b64_offs = tl.arange(0, 64).to(tl.int64)
    s4_offs = tl.arange(0, 4).to(tl.int64)

    q_u8 = tl.load(QMxfp4 + tok * QM_S0 + h_offs[:, None] * QM_S1 + b64_offs[None, :])
    qs_u8 = tl.load(QScales + tok * QS_S0 + h_offs[:, None] * QS_S1 + s4_offs[None, :])
    k_u8 = tl.load(
        IndexCache + k_data_base[:, None] + b64_offs[None, :],
        mask=key_valid[:, None],
        other=0,
    )
    ks_u8 = tl.load(
        IndexCache + k_scale_base[:, None] + s4_offs[None, :],
        mask=key_valid[:, None],
        other=127,
    )
    w_bf16 = tl.load(IndexWeights + tok * IW_STRIDE + h_offs).to(tl.bfloat16)

    a_ord_raw = _mxfp4_score_tile_ord(q_u8, qs_u8, k_u8, ks_u8, w_bf16, ANC_TILE)
    a_ord_u32 = tl.where(key_valid, a_ord_raw, 0)
    if SAVE_ANC_SCORES:
        tl.store(
            OutAncScoresOrd + tok * ANC_OUT_STRIDE + a_offs_i64,
            a_ord_u32.to(tl.uint16),
            mask=a_offs_i64 < MAX_ANC,
        )

    c_scores_f32 = tl.load(CommittedScores + tok * CSCORE_STRIDE + cols)
    c_bf_bits = c_scores_f32.to(tl.bfloat16).to(tl.uint16, bitcast=True).to(tl.uint32)
    c_neg = (c_bf_bits & 0x8000) != 0
    c_ord = tl.where(c_neg, (c_bf_bits ^ 0xFFFF) & 0xFFFF, c_bf_bits ^ 0x8000).to(
        tl.int32
    )
    c_valid = (cols < committed_len) & (base_sel >= 0) & (c_ord > 0x007F)
    c_keys = tl.where(c_valid, (c_ord << 10) | (1023 - cols), 0)

    a_slots_vec = tl.load(
        AncLogicalSlots + tok * ANC_L_STRIDE + tl.where(in_anc, a_offs_i64, 0),
        mask=in_anc,
        other=-1,
    ).to(tl.int32)
    a_ord_vec = a_ord_u32.to(tl.int32)
    a_valid = key_valid & (a_slots_vec >= 0) & (a_ord_vec > 0x007F)
    a_keys_vec = tl.where(a_valid, (a_ord_vec << 10) | (1023 - (512 + a_offs)), 0)

    max_a_key = tl.max(a_keys_vec, axis=0)
    min_c_key = tl.min(c_keys, axis=0)
    if (max_a_key <= min_c_key) & (min_c_key >= 131072):
        tl.store(SelectedOut + tok * SEL_OUT_STRIDE + cols, base_sel)
        return

    c_keep = c_valid
    a_keep = tl.zeros((ANC_TILE,), dtype=tl.int1)
    for _ in tl.range(0, MAX_ANC, num_stages=1):
        if max_a_key > min_c_key:
            best_a = tl.argmax(a_keys_vec, axis=0)
            victim_c = tl.argmin(c_keys, axis=0)
            c_keep = tl.where(cols == victim_c, False, c_keep)
            c_keys = tl.where(cols == victim_c, 0x7FFFFFFF, c_keys)
            a_keep = tl.where(a_offs == best_a, True, a_keep)
            a_keys_vec = tl.where(a_offs == best_a, 0, a_keys_vec)
            max_a_key = tl.max(a_keys_vec, axis=0)
            min_c_key = tl.min(c_keys, axis=0)

    c_dst = tl.cumsum(c_keep.to(tl.int32), axis=0) - 1
    n_c = tl.sum(c_keep.to(tl.int32), axis=0)
    a_dst = n_c + tl.cumsum(a_keep.to(tl.int32), axis=0) - 1
    n_a = tl.sum(a_keep.to(tl.int32), axis=0)
    n_tot = n_c + n_a

    out_base = SelectedOut + tok * SEL_OUT_STRIDE
    tl.store(out_base + c_dst, base_sel, mask=c_keep)
    tl.store(out_base + a_dst, a_slots_vec, mask=a_keep)
    tl.store(out_base + cols, -1, mask=cols >= n_tot)


@triton.jit
def _pin_hierarchical_tree_newest_blocks_kernel(
    Candidates,
    CandidateCounts,
    BlockValsU16,
    BlockValsF32,
    AncScoresOrd,
    Positions,
    Requests,
    PageTable,
    CommittedLengths,
    AncCounts,
    QMxfp4,
    QScales,
    IndexWeights,
    IndexCache,
    num_pages,
    CAND_STRIDE: tl.constexpr,
    BV16_STRIDE: tl.constexpr,
    BV32_STRIDE: tl.constexpr,
    ANC_S_STRIDE: tl.constexpr,
    PT_STRIDE: tl.constexpr,
    MAX_BLOCKS: tl.constexpr,
    QM_S0: tl.constexpr,
    QM_S1: tl.constexpr,
    QS_S0: tl.constexpr,
    QS_S1: tl.constexpr,
    IW_STRIDE: tl.constexpr,
    CACHE_STRIDE: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    MAX_ANC: tl.constexpr,
    USE_U16_MAP: tl.constexpr,
):
    """Reconcile candidate-source top-2048 blocks with newest-block pinning when ancestors cross an 8-key boundary."""
    tok = tl.program_id(0).to(tl.int64)
    pos = tl.load(Positions + tok).to(tl.int64)
    if pos < 0:
        return
    c_len = tl.load(CommittedLengths + tok).to(tl.int64)
    anc_cnt = tl.load(AncCounts + tok).to(tl.int64)
    if (anc_cnt <= 0) | (c_len <= 0):
        return
    total_v = c_len + anc_cnt
    if total_v <= 16384:
        return
    b_c = (c_len - 1) // 8
    b_v = (total_v - 1) // 8
    if b_v <= b_c:
        return

    cand_cnt = tl.load(CandidateCounts + tok).to(tl.int32)
    n_sel = (cand_cnt + 7) // 8
    if n_sel <= 0:
        return

    k_offs = tl.arange(0, 16).to(tl.int64)
    bc_pos = b_c * 8 + k_offs
    bc_in = (k_offs < 8) & (bc_pos < c_len)
    req = tl.load(Requests + tok).to(tl.int64)
    l_page = bc_pos // PAGE_SIZE
    l_off = bc_pos % PAGE_SIZE
    page_ok = bc_in & (l_page < MAX_BLOCKS)
    phys_page = tl.load(
        PageTable + req * PT_STRIDE + tl.where(page_ok, l_page, 0),
        mask=page_ok,
        other=-1,
    ).to(tl.int64)
    key_valid = page_ok & (phys_page >= 0) & (phys_page < num_pages)
    p_page = tl.where(key_valid, phys_page, 0)
    k_data_base = p_page * CACHE_STRIDE + l_off * 64
    k_scale_base = p_page * CACHE_STRIDE + PAGE_SIZE * 64 + l_off * 4

    h_offs = tl.arange(0, 32).to(tl.int64)
    b64_offs = tl.arange(0, 64).to(tl.int64)
    s4_offs = tl.arange(0, 4).to(tl.int64)
    q_u8 = tl.load(QMxfp4 + tok * QM_S0 + h_offs[:, None] * QM_S1 + b64_offs[None, :])
    qs_u8 = tl.load(QScales + tok * QS_S0 + h_offs[:, None] * QS_S1 + s4_offs[None, :])
    k_u8 = tl.load(
        IndexCache + k_data_base[:, None] + b64_offs[None, :],
        mask=key_valid[:, None],
        other=0,
    )
    ks_u8 = tl.load(
        IndexCache + k_scale_base[:, None] + s4_offs[None, :],
        mask=key_valid[:, None],
        other=127,
    )
    w_bf16 = tl.load(IndexWeights + tok * IW_STRIDE + h_offs).to(tl.bfloat16)

    bc_ord_raw = _mxfp4_score_tile_ord(q_u8, qs_u8, k_u8, ks_u8, w_bf16, 16)
    bc_key_ord = tl.where(key_valid, bc_ord_raw, 0x007F).to(tl.int32)
    bc_true_ord = tl.max(bc_key_ord, axis=0)

    c_mod = c_len & 7
    rem_in_bc = tl.where(c_mod != 0, 8 - c_mod, 0)
    if rem_in_bc > 0:
        for k in tl.range(0, 7, num_stages=1):
            if (k < rem_in_bc) & (k < anc_cnt) & (k < MAX_ANC):
                a_o = tl.load(AncScoresOrd + tok * ANC_S_STRIDE + k).to(tl.int32)
                bc_true_ord = tl.maximum(bc_true_ord, a_o)

    j = tl.arange(0, 2048)
    j_valid = j < n_sel
    first_tok = tl.load(
        Candidates + tok * CAND_STRIDE + j.to(tl.int64) * 8,
        mask=j_valid,
        other=-1,
    ).to(tl.int64)
    blk_valid = j_valid & (first_tok >= 0)
    blk_id = tl.where(blk_valid, first_tok // 8, 0)

    if USE_U16_MAP:
        raw_bf = (
            tl.load(
                BlockValsU16 + tok * BV16_STRIDE + blk_id,
                mask=blk_valid,
                other=0xFF80,
            ).to(tl.uint32)
            & 0xFFFF
        )
    else:
        raw_f32 = tl.load(
            BlockValsF32 + tok * BV32_STRIDE + j.to(tl.int64),
            mask=blk_valid,
            other=float("-inf"),
        )
        f32_bits = raw_f32.to(tl.uint32, bitcast=True)
        is_nan = (f32_bits & 0x7FFFFFFF) > 0x7F800000
        rnd_bias = 0x7FFF + ((f32_bits >> 16) & 1)
        raw_bf = (
            tl.where(is_nan, (f32_bits >> 16) | 0x0040, (f32_bits + rnd_bias) >> 16)
            & 0xFFFF
        )

    neg = (raw_bf & 0x8000) != 0
    b_ord = tl.where(
        blk_valid, tl.where(neg, (raw_bf ^ 0xFFFF) & 0xFFFF, raw_bf ^ 0x8000), 0xFFFF
    ).to(tl.int32)
    is_bc_slot = blk_valid & (blk_id == b_c)
    b_ord = tl.where(is_bc_slot, bc_true_ord, b_ord)

    b_keys = tl.where(blk_valid, (b_ord << 12) | (4095 - j), 0x7FFFFFFF)

    free_slots = 2048 - n_sel
    dropped_mask = tl.zeros((2048,), dtype=tl.int1)
    n_dropped = tl.full((), 0, tl.int32)
    dropped_tokens = tl.full((), 0, tl.int32)
    last_blk_size = tl.where(c_mod != 0, c_mod.to(tl.int32), 8)

    if free_slots > 0:
        free_slots -= 1
    else:
        min_key = tl.min(b_keys, axis=0)
        victim_j = 4095 - (min_key & 4095)
        dropped_mask = dropped_mask | (j == victim_j)
        b_keys = tl.where(j == victim_j, 0x7FFFFFFF, b_keys)
        n_dropped += 1
        is_last = tl.max(((j == victim_j) & is_bc_slot).to(tl.int32), axis=0) != 0
        dropped_tokens += tl.where(is_last, last_blk_size, 8)

    n_mid = (b_v - b_c - 1).to(tl.int32)
    if n_mid > 0:
        MAX_MID: tl.constexpr = (MAX_ANC + 7) // 8
        for m in tl.range(0, MAX_MID, num_stages=1):
            if m < n_mid:
                b_mid = b_c + 1 + m
                mid_start_k = (b_mid * 8 - c_len).to(tl.int32)
                mid_ord = tl.full((), 0, tl.int32)
                for off in tl.static_range(8):
                    kk = mid_start_k + off
                    if (kk >= 0) & (kk < anc_cnt) & (kk < MAX_ANC):
                        a_o = tl.load(AncScoresOrd + tok * ANC_S_STRIDE + kk).to(
                            tl.int32
                        )
                        mid_ord = tl.maximum(mid_ord, a_o)
                if mid_ord > 0x007F:
                    if free_slots > 0:
                        free_slots -= 1
                    else:
                        min_key = tl.min(b_keys, axis=0)
                        min_ord = min_key >> 12
                        if mid_ord > min_ord:
                            victim_j = 4095 - (min_key & 4095)
                            dropped_mask = dropped_mask | (j == victim_j)
                            b_keys = tl.where(j == victim_j, 0x7FFFFFFF, b_keys)
                            n_dropped += 1
                            is_last = (
                                tl.max(
                                    ((j == victim_j) & is_bc_slot).to(tl.int32), axis=0
                                )
                                != 0
                            )
                            dropped_tokens += tl.where(is_last, last_blk_size, 8)

    if n_dropped <= 0:
        return

    keep = blk_valid & (~dropped_mask)
    dst_j = tl.cumsum(keep.to(tl.int32), axis=0) - 1
    need_write = keep & (dst_j != j)
    new_n_sel = n_sel - n_dropped
    new_cnt = cand_cnt - dropped_tokens

    base_ptr = Candidates + tok * CAND_STRIDE
    is_tail = (j >= new_n_sel) & (j < n_sel)
    for off in tl.static_range(8):
        tok_id = blk_id * 8 + off
        val = tl.where(tok_id < c_len, tok_id.to(tl.int32), -1)
        tl.store(base_ptr + dst_j.to(tl.int64) * 8 + off, val, mask=need_write)
        tl.store(base_ptr + j.to(tl.int64) * 8 + off, -1, mask=is_tail)

    tl.store(CandidateCounts + tok, new_cnt)


@torch.library.custom_op(
    "flare::pin_tree_candidates",
    mutates_args=("candidates", "candidate_counts"),
)
def _pin_tree_candidates(
    candidates: torch.Tensor,
    candidate_counts: torch.Tensor,
    scratch: torch.Tensor,
    anc_scores_ord: torch.Tensor,
    positions: torch.Tensor,
    requests: torch.Tensor,
    page_table: torch.Tensor,
    committed_lengths: torch.Tensor,
    anc_counts: torch.Tensor,
    q_mxfp4: torch.Tensor,
    q_scales: torch.Tensor,
    index_weights: torch.Tensor,
    index_k_cache: torch.Tensor,
    page_size: int,
    max_anc: int,
    plan_handle: int,
) -> None:
    from b12x.preparation.types import plan_from_handle, require_prepared

    state = require_prepared(
        plan_from_handle(plan_handle), "attention.dsa_indexer", scratch.device
    )
    layout = getattr(state, "layout", None)
    if layout is None or not getattr(state.caps, "candidate_topk_blocks", 0):
        return
    views = getattr(layout, "views", None)
    if views is None:
        raise RuntimeError(
            "b12x dsa_indexer prepared state layout is missing expected 'views' metadata"
        )
    storage = scratch.view(-1).view(torch.uint8)
    adjustment = (-storage.data_ptr()) % 256
    bv16 = None
    bv32 = None
    for name, shape, dtype, offset, size in views:
        if name == "block_values_u16":
            bv16 = (
                storage.narrow(0, offset + adjustment, size)
                .view(dtype)
                .view(shape)
                .view(torch.uint16)
            )
            break
        if name == "block_values":
            bv32 = storage.narrow(0, offset + adjustment, size).view(dtype).view(shape)
    if bv16 is None and bv32 is None:
        view_names = tuple(v[0] for v in views)
        raise RuntimeError(
            "b12x dsa_indexer scratch layout missing expected 'block_values_u16' or 'block_values' view; "
            f"available views: {view_names}"
        )
    use_u16 = bv16 is not None
    bv16_t = bv16 if use_u16 else anc_scores_ord
    bv32_t = bv32 if not use_u16 else index_weights.view(-1).unsqueeze(0)
    tokens = candidates.shape[0]
    _pin_hierarchical_tree_newest_blocks_kernel[(tokens,)](
        candidates,
        candidate_counts,
        bv16_t,
        bv32_t,
        anc_scores_ord,
        positions,
        requests,
        page_table,
        committed_lengths,
        anc_counts,
        q_mxfp4.view(torch.uint8),
        q_scales.view(torch.uint8),
        index_weights,
        index_k_cache.view(torch.uint8),
        int(index_k_cache.shape[0]),
        CAND_STRIDE=candidates.stride(0),
        BV16_STRIDE=bv16_t.stride(0),
        BV32_STRIDE=bv32_t.stride(0),
        ANC_S_STRIDE=anc_scores_ord.stride(0),
        PT_STRIDE=page_table.stride(0),
        MAX_BLOCKS=int(page_table.shape[1]),
        QM_S0=q_mxfp4.stride(0),
        QM_S1=q_mxfp4.stride(1),
        QS_S0=q_scales.stride(0),
        QS_S1=q_scales.stride(1),
        IW_STRIDE=index_weights.stride(0),
        CACHE_STRIDE=index_k_cache.stride(0),
        PAGE_SIZE=page_size,
        MAX_ANC=max_anc,
        USE_U16_MAP=use_u16,
        num_warps=8,
    )


@_pin_tree_candidates.register_fake
def _pin_tree_candidates_fake(
    candidates,
    candidate_counts,
    scratch,
    anc_scores_ord,
    positions,
    requests,
    page_table,
    committed_lengths,
    anc_counts,
    q_mxfp4,
    q_scales,
    index_weights,
    index_k_cache,
    page_size,
    max_anc,
    plan_handle,
):
    pass


def _run_selector_with_scores(
    selector: PreparedMXFP4Indexer,
    query: torch.Tensor,
    weights: torch.Tensor,
    pages: torch.Tensor,
    lengths: torch.Tensor,
    active: torch.Tensor,
    *,
    candidates: torch.Tensor | None = None,
    counts: torch.Tensor | None = None,
    quantized: tuple[torch.Tensor, torch.Tensor] | None = None,
    request_ids: torch.Tensor | None = None,
    query_start_loc: torch.Tensor | None = None,
    token_pages: torch.Tensor | None = None,
    cache: torch.Tensor | None = None,
):
    """Run ``selector`` via ``flare::mxfp4_index`` while capturing top-512 scores and scratch."""
    if request_ids is not None and query_start_loc is not None:
        raise ValueError("specify at most one of request_ids or query_start_loc")
    select_cache = getattr(selector, "select_cache", None)
    active_cache = (
        cache
        if cache is not None
        else (
            getattr(selector, "cache", None) if select_cache is None else select_cache
        )
    )
    raw_merge_state = getattr(selector, "merge_state", None)
    merge_state = raw_merge_state if _dsa_supports_persistent_merge_state() else None
    if selector.arguments is None:
        if getattr(selector, "_requires_explicit_cache", False) and cache is None:
            raise ValueError(
                "functional MXFP4 indexer prepared with distinct select_cache requires explicit cache= on call"
            )
        has_call_mapping = request_ids is not None or query_start_loc is not None
        has_prepared_mapping = getattr(
            selector, "has_request_mapping", getattr(selector, "has_request_ids", False)
        )
        if not has_prepared_mapping and has_call_mapping:
            raise ValueError("indexer request_ids must match the prepared contract")
        if selector.uses_multiquery:
            if not has_call_mapping:
                raise ValueError("indexer request_ids must match the prepared contract")
            active_pages, active_request_ids, active_qsl = (
                pages,
                request_ids,
                query_start_loc,
            )
        elif has_call_mapping:
            if token_pages is not None:
                active_pages, active_request_ids, active_qsl = token_pages, None, None
            elif pages.shape[0] == 1:
                active_pages, active_request_ids, active_qsl = pages, None, None
            else:
                raise ValueError(
                    "non-multiquery MXFP4 indexer requires caller-owned per-token pages "
                    "(pass token_pages or pages=token_page_table with request_ids=None)"
                )
        else:
            active_pages, active_request_ids, active_qsl = pages, None, None

        def allocate(name: str):
            layout = selector.layouts[name]
            if layout is None:
                return None
            return torch.empty_strided(
                layout[0], layout[1], dtype=layout[2], device=query.device
            )

        if quantized is None:
            packed, scales = allocate("q_mxfp4"), allocate("q_scales")
            _index_quantize(query, packed, scales, selector.plan.handle)
        else:
            packed, scales = quantized
        output = allocate("output_indices")
        output_scores = torch.empty(
            output.shape, dtype=torch.float32, device=query.device
        )
        candidates_out, counts_out = (
            allocate("candidate_output"),
            allocate("candidate_output_lengths"),
        )
        (scratch,) = (
            torch.empty(shape, dtype=dtype, device=query.device)
            for shape, dtype in selector.scratch_layout
        )
        _dispatch_mxfp4_select(
            packed,
            scales,
            weights,
            active_cache,
            active_pages,
            lengths,
            active,
            output,
            scratch,
            candidates,
            counts,
            candidates_out,
            counts_out,
            active_request_ids,
            selector.plan.handle,
            query_start_loc=active_qsl,
            merge_state=merge_state,
            output_scores=output_scores,
        )
        return (
            output,
            output_scores,
            scratch,
            (packed, scales),
            candidates_out,
            counts_out,
        )

    if quantized is None:
        _index_quantize(
            selector.query, selector.packed, selector.scales, selector.plan.handle
        )
        packed, scales = selector.packed, selector.scales
    else:
        packed, scales = quantized
    a = selector.arguments
    has_prepared_mapping = getattr(
        selector, "has_request_mapping", getattr(selector, "has_request_ids", False)
    )
    if has_prepared_mapping and not selector.uses_multiquery:
        eager_pages = (
            selector.token_pages
            if selector.token_pages is not None
            else a["page_table"]
        )
        eager_request_ids = None
        eager_qsl = None
    else:
        eager_pages = a["page_table"]
        eager_request_ids = a.get("request_ids")
        eager_qsl = a.get("query_start_loc")
    output_scores = torch.empty(
        selector.output.shape, dtype=torch.float32, device=selector.output.device
    )
    _dispatch_mxfp4_select(
        packed,
        scales,
        a["query_weights"],
        active_cache,
        eager_pages,
        a["cache_lengths"],
        a["active_width"],
        selector.output,
        selector.scratch,
        a["candidate_indices"],
        a["candidate_lengths"],
        a["candidate_output"],
        a["candidate_output_lengths"],
        eager_request_ids,
        selector.plan.handle,
        query_start_loc=eager_qsl,
        merge_state=merge_state,
        output_scores=output_scores,
    )
    return (
        selector.output,
        output_scores,
        selector.scratch,
        (packed, scales),
        a["candidate_output"],
        a["candidate_output_lengths"],
    )


def _build_tree_global_kv_geometry(
    metadata,
    *,
    ratio: int,
    tree_parents: torch.Tensor,
    scratch_page_id: int = -1,
) -> TreeGlobalKVGeometry:
    """Compute per-token read-only tree global-KV staging plan for one compression ratio.

    Assumes 128-token logical KV pages (``DEFAULT_PAGE_TOKENS``). Raises ``ValueError`` if
    ``max_query_tokens`` is outside ``[1, 64]``, ``ratio`` is not in ``(1, 2)``, or a dedicated
    scratch page cannot hold ``rows * max_query_tokens`` records (``128 // ratio`` max).
    """
    m = metadata
    tokens = int(m.positions.numel())
    rows = int(m.starts.numel())
    device = m.positions.device
    ratio_i = int(ratio)
    if ratio_i not in (1, 2):
        raise ValueError(
            f"build_tree_global_kv_geometry requires ratio in (1, 2), got {ratio!r}"
        )
    raw_max_w = int(getattr(m, "max_query_tokens", tokens))
    if raw_max_w < 1 or raw_max_w > 64:
        raise ValueError(
            f"build_tree_global_kv_geometry requires 1 <= max_query_tokens <= 64, got {raw_max_w}"
        )
    max_w = raw_max_w
    rec_per_page = DEFAULT_PAGE_TOKENS // ratio_i
    if int(scratch_page_id) >= 0 and rows * max_w > rec_per_page:
        raise ValueError(
            f"tree global-KV scratch page holds at most {rec_per_page} ratio-{ratio_i} records "
            f"(DEFAULT_PAGE_TOKENS={DEFAULT_PAGE_TOKENS}), but rows * max_query_tokens = "
            f"{rows} * {max_w} = {rows * max_w}"
        )
    anc_block = max(16, triton.next_power_of_2(max_w))

    if m.positions.is_cuda and tree_parents.is_cuda:
        logical_slots = torch.empty((tokens,), dtype=torch.int64, device=device)
        physical_slots = torch.empty((tokens,), dtype=torch.int64, device=device)
        pair_even_tok = torch.empty((tokens,), dtype=torch.int32, device=device)
        pair_use_pending = torch.empty((tokens,), dtype=torch.int32, device=device)
        comp_pos = torch.empty((tokens,), dtype=torch.int64, device=device)
        committed_lengths = torch.empty((tokens,), dtype=torch.int32, device=device)
        merged_index_lengths = torch.empty((tokens,), dtype=torch.int32, device=device)
        anc_logical_slots = torch.empty(
            (tokens, max_w), dtype=torch.int32, device=device
        )
        anc_physical_slots = torch.empty(
            (tokens, max_w), dtype=torch.int64, device=device
        )
        anc_counts = torch.empty((tokens,), dtype=torch.int32, device=device)
        active_width_out = torch.empty((1,), dtype=torch.int32, device=device)
        pt = m.page_table.contiguous()
        tail_tile = 16
        num_tail_tiles = triton.cdiv(tokens, tail_tile)
        torch.library.wrap_triton(_compute_tree_global_kv_plan_kernel)[
            (rows + num_tail_tiles,)
        ](
            m.positions.contiguous(),
            m.starts.contiguous(),
            m.query_start_loc.contiguous(),
            pt,
            tree_parents.contiguous(),
            logical_slots,
            physical_slots,
            pair_even_tok,
            pair_use_pending,
            comp_pos,
            committed_lengths,
            merged_index_lengths,
            anc_logical_slots,
            anc_physical_slots,
            anc_counts,
            active_width_out,
            PT_STRIDE=pt.stride(0),
            MAX_BLOCKS=int(pt.shape[1]),
            RATIO=int(ratio),
            MAX_W=max_w,
            ANC_BLOCK=anc_block,
            TOTAL_TOKENS=tokens,
            ROWS=rows,
            SCRATCH_PAGE_ID=int(scratch_page_id),
            PAGE_TOKENS=DEFAULT_PAGE_TOKENS,
            TAIL_TILE=tail_tile,
            num_warps=4,
        )
        active_width = (
            active_width_out if rows == 1 else committed_lengths.amax().view(1)
        )
    else:
        logical_slots = torch.full((tokens,), -1, dtype=torch.int64, device=device)
        physical_slots = torch.full((tokens,), -1, dtype=torch.int64, device=device)
        pair_even_tok = torch.full((tokens,), -1, dtype=torch.int32, device=device)
        pair_use_pending = torch.zeros((tokens,), dtype=torch.int32, device=device)
        comp_pos = torch.zeros((tokens,), dtype=torch.int64, device=device)
        committed_lengths = torch.zeros((tokens,), dtype=torch.int32, device=device)
        merged_index_lengths = torch.zeros((tokens,), dtype=torch.int32, device=device)
        anc_logical_slots = torch.full(
            (tokens, max_w), -1, dtype=torch.int32, device=device
        )
        anc_physical_slots = torch.full(
            (tokens, max_w), -1, dtype=torch.int64, device=device
        )
        anc_counts = torch.zeros((tokens,), dtype=torch.int32, device=device)
        pos_l = m.positions.detach().cpu().tolist()
        starts_l = m.starts.detach().cpu().tolist()
        qsl_l = m.query_start_loc.detach().cpu().tolist()
        pt_l = m.page_table.detach().cpu().tolist()
        par_l = tree_parents.detach().cpu().tolist()
        rec_per_page = DEFAULT_PAGE_TOKENS // ratio_i
        max_blocks = int(m.page_table.shape[1])
        for req in range(rows):
            q_beg, q_end = int(qsl_l[req]), int(qsl_l[req + 1])
            w_req = max(q_end - q_beg, 0)
            if w_req <= 0:
                continue
            start = max(int(starts_l[req]), 0)
            committed_len = start // ratio_i
            p0 = start // DEFAULT_PAGE_TOKENS
            p_last = min((start + w_req - 1) // DEFAULT_PAGE_TOKENS, max_blocks - 1)
            if scratch_page_id >= 0:
                st_l_page = min(scratch_page_id, max_blocks - 1)
                st_p_page = int(pt_l[req][st_l_page])
                st_off = req * max_w
            else:
                p0_c = min(p0, max_blocks - 1)
                page_p0 = int(pt_l[req][p0_c])
                page_p_last = int(pt_l[req][p_last])
                use_next = (
                    (p_last > p0) and (page_p_last >= 0) and (page_p_last != page_p0)
                )
                st_l_page = p_last if use_next else p0_c
                st_p_page = page_p_last if use_next else page_p0
                st_off = 0 if use_next else (start % DEFAULT_PAGE_TOKENS) // ratio_i
            emit_rank = 0
            for u in range(w_req):
                tok = q_beg + u
                pos = int(pos_l[tok])
                live = pos >= 0
                emits = live and (ratio == 1 or (pos & 1) == 1)
                valid_emit = (
                    emits and (st_off + emit_rank < rec_per_page) and st_p_page >= 0
                )
                if valid_emit:
                    logical_slots[tok] = st_l_page * rec_per_page + st_off + emit_rank
                    physical_slots[tok] = st_p_page * rec_per_page + st_off + emit_rank
                    par = int(par_l[tok])
                    pair_use_pending[tok] = 1 if par < 0 else 0
                    pair_even_tok[tok] = -1 if par < 0 else (q_beg + par)
                    comp_pos[tok] = max(pos - (1 if ratio == 2 else 0), 0)
                    emit_rank += 1
                committed_lengths[tok] = committed_len if live else 0
            for u in range(w_req):
                tok = q_beg + u
                if int(pos_l[tok]) < 0:
                    continue
                anc_l_list, anc_p_list = [], []
                cur = u
                while cur >= 0:
                    l_s = int(logical_slots[q_beg + cur].item())
                    if l_s >= 0:
                        anc_l_list.append(l_s)
                        anc_p_list.append(int(physical_slots[q_beg + cur].item()))
                    cur = int(par_l[q_beg + cur])
                anc_l_list.reverse()
                anc_p_list.reverse()
                anc_counts[tok] = len(anc_l_list)
                for k_i, (al, ap) in enumerate(
                    zip(anc_l_list, anc_p_list, strict=True)
                ):
                    anc_logical_slots[tok, k_i] = al
                    anc_physical_slots[tok, k_i] = ap
                merged_index_lengths[tok] = min(committed_len + len(anc_l_list), 512)
        active_width = committed_lengths.amax().view(1)

    return TreeGlobalKVGeometry(
        ratio=int(ratio),
        logical_slots=logical_slots,
        physical_slots=physical_slots,
        pair_even_tok=pair_even_tok,
        pair_use_pending=pair_use_pending,
        comp_pos=comp_pos,
        committed_lengths=committed_lengths,
        merged_index_lengths=merged_index_lengths,
        active_width=active_width,
        anc_logical_slots=anc_logical_slots,
        anc_physical_slots=anc_physical_slots,
        anc_counts=anc_counts,
        max_anc=max_w,
        uses_scratch_page=int(scratch_page_id) >= 0,
    )


def _merge_tree_ancestors_into_selected(
    selected: torch.Tensor,
    metadata,
    *,
    tree_parents: torch.Tensor,
    tree_plan: TreeGlobalKVGeometry,
    q_mxfp4: torch.Tensor | None = None,
    q_scales: torch.Tensor | None = None,
    index_weights: torch.Tensor | None = None,
    index_k_cache: torch.Tensor | None = None,
    committed_scores: torch.Tensor | None = None,
    anc_scores_ord_out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Merge branch-visible staged ancestor slots into top-512 selected [T, 512]."""
    del tree_parents
    m = metadata
    tokens = int(selected.shape[0])
    device = selected.device
    max_anc = int(tree_plan.max_anc)
    anc_tile = max(16, triton.next_power_of_2(max(max_anc, 1)))
    if selected.is_cuda:
        out = torch.empty_like(selected)
        sel_c = selected.contiguous()
        anc_l = tree_plan.anc_logical_slots.contiguous()
        anc_c = tree_plan.anc_counts.contiguous()
        clen = tree_plan.committed_lengths.contiguous()
        pos_c = m.positions.contiguous()
        has_scores = (
            q_mxfp4 is not None
            and q_scales is not None
            and index_weights is not None
            and index_k_cache is not None
        )
        if has_scores and committed_scores is not None:
            cs_c = committed_scores.contiguous()
            anc_p = tree_plan.anc_physical_slots.contiguous()
            iw = index_weights.contiguous()
            q_u8 = q_mxfp4.view(torch.uint8)
            qs_u8 = q_scales.view(torch.uint8)
            cache_u8 = index_k_cache.view(torch.uint8)
            save_anc = anc_scores_ord_out is not None
            anc_out = (
                anc_scores_ord_out
                if save_anc
                else torch.empty((1, 1), dtype=torch.uint16, device=device)
            )
            page_size = DEFAULT_PAGE_TOKENS // int(tree_plan.ratio)
            torch.library.wrap_triton(_fused_score_and_merge_tree_ancestors_kernel)[
                (tokens,)
            ](
                sel_c,
                cs_c,
                out,
                anc_out,
                pos_c,
                clen,
                anc_l,
                anc_p,
                anc_c,
                q_u8,
                qs_u8,
                iw,
                cache_u8,
                int(cache_u8.shape[0]),
                SEL_IN_STRIDE=sel_c.stride(0),
                CSCORE_STRIDE=cs_c.stride(0),
                SEL_OUT_STRIDE=out.stride(0),
                ANC_OUT_STRIDE=anc_out.stride(0),
                ANC_L_STRIDE=anc_l.stride(0),
                ANC_P_STRIDE=anc_p.stride(0),
                QM_S0=q_u8.stride(0),
                QM_S1=q_u8.stride(1),
                QS_S0=qs_u8.stride(0),
                QS_S1=qs_u8.stride(1),
                IW_STRIDE=iw.stride(0),
                CACHE_STRIDE=cache_u8.stride(0),
                PAGE_SIZE=page_size,
                MAX_ANC=max_anc,
                ANC_TILE=anc_tile,
                SAVE_ANC_SCORES=save_anc,
                num_warps=4,
            )
            return out
        if has_scores:
            num_tiles = 16 + triton.cdiv(max_anc, 32)
            scores_ord = torch.empty(
                (tokens, num_tiles * 32), dtype=torch.uint16, device=device
            )
            pt = m.page_table.contiguous()
            anc_p = tree_plan.anc_physical_slots.contiguous()
            iw = index_weights.contiguous()
            q_u8 = q_mxfp4.view(torch.uint8)
            qs_u8 = q_scales.view(torch.uint8)
            cache_u8 = index_k_cache.view(torch.uint8)
            page_size = DEFAULT_PAGE_TOKENS // int(tree_plan.ratio)
            torch.library.wrap_triton(_score_tree_merge_candidates_kernel)[
                (tokens, num_tiles)
            ](
                sel_c,
                pos_c,
                m.requests.contiguous(),
                pt,
                clen,
                anc_p,
                anc_c,
                q_u8,
                qs_u8,
                iw,
                cache_u8,
                scores_ord,
                int(cache_u8.shape[0]),
                SEL_IN_STRIDE=sel_c.stride(0),
                PT_STRIDE=pt.stride(0),
                MAX_BLOCKS=int(pt.shape[1]),
                ANC_P_STRIDE=anc_p.stride(0),
                QM_S0=q_u8.stride(0),
                QM_S1=q_u8.stride(1),
                QS_S0=qs_u8.stride(0),
                QS_S1=qs_u8.stride(1),
                IW_STRIDE=iw.stride(0),
                CACHE_STRIDE=cache_u8.stride(0),
                OUT_SCORE_STRIDE=scores_ord.stride(0),
                PAGE_SIZE=page_size,
                MAX_ANC=max_anc,
                num_warps=4,
            )
        else:
            scores_ord = torch.empty((tokens, 1), dtype=torch.uint16, device=device)
        torch.library.wrap_triton(_merge_tree_ancestors_into_selected_kernel)[
            (tokens,)
        ](
            sel_c,
            out,
            pos_c,
            clen,
            anc_l,
            anc_c,
            scores_ord,
            SEL_IN_STRIDE=sel_c.stride(0),
            SEL_OUT_STRIDE=out.stride(0),
            ANC_L_STRIDE=anc_l.stride(0),
            SCORE_STRIDE=scores_ord.stride(0),
            MAX_ANC=max_anc,
            HAS_SCORES=has_scores,
            ANC_TILE=anc_tile,
            num_warps=4,
        )
        return out
    out = selected.clone()
    pos_l = m.positions.detach().cpu().tolist()
    clen_l = tree_plan.committed_lengths.detach().cpu().tolist()
    anc_l_all = tree_plan.anc_logical_slots.detach().cpu().tolist()
    anc_c_all = tree_plan.anc_counts.detach().cpu().tolist()
    for tok in range(tokens):
        if int(pos_l[tok]) < 0:
            out[tok].fill_(-1)
            continue
        clen = int(clen_l[tok])
        if clen < 512:
            out[tok, clen:].fill_(-1)
        acnt = int(anc_c_all[tok])
        if acnt > 0:
            anc = [int(anc_l_all[tok][k]) for k in range(acnt)]
            base_w = min(clen, 512 - acnt)
            out[tok, base_w : base_w + acnt] = torch.tensor(
                anc, dtype=torch.int32, device=device
            )
    return out


build_tree_global_kv_geometry = _build_tree_global_kv_geometry
merge_tree_ancestors_into_selected = _merge_tree_ancestors_into_selected

__all__ = [
    "DEFAULT_PAGE_TOKENS",
    "TreeGlobalKVGeometry",
    "_build_tree_global_kv_geometry",
    "_compute_tree_global_kv_plan_kernel",
    "_fused_score_and_merge_tree_ancestors_kernel",
    "_gather_tree_ratio2_pairs_kernel",
    "_merge_tree_ancestors_into_selected",
    "_merge_tree_ancestors_into_selected_kernel",
    "_mxfp4_score_tile_ord",
    "_pin_hierarchical_tree_newest_blocks_kernel",
    "_pin_tree_candidates",
    "_run_selector_with_scores",
    "_score_tree_merge_candidates_kernel",
    "build_tree_global_kv_geometry",
    "merge_tree_ancestors_into_selected",
]
