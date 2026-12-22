# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Persistent sparse top-K global KV index state and rank-zero TP index broadcast."""

from __future__ import annotations

from dataclasses import dataclass
import math

import torch
import triton
import triton.language as tl

from ignition.preparation.persistent import persistent_copy
from ignition.preparation.tensor_metadata import record_numeric_tensor

from . import collectives


def _fixed_channel_fp32_words(runtime) -> int | None:
    """Return fixed FP32 column width for a PCIe ``DcpAllToAll`` channel, or ``None``."""
    if (
        runtime is None
        or collectives._roce(runtime)
        or collectives._sm_p2p_all_gather(runtime)
        or collectives._dma(runtime)
    ):
        return None
    if not (hasattr(runtime, "heads_per_rank") and hasattr(runtime, "query_head_dim")):
        return None
    heads_per_rank = int(runtime.heads_per_rank)
    query_head_dim = int(runtime.query_head_dim)
    bf16_cols = heads_per_rank * query_head_dim
    if heads_per_rank < 1 or query_head_dim < 1 or bf16_cols < 2 or (bf16_cols % 2) != 0:
        return None
    return bf16_cols // 2


def _sm_p2p_shard_capacity(runtime) -> int | None:
    """Return per-rank shard byte capacity for an open ``SmP2PAllGather`` runtime, or ``None``."""
    if not collectives._sm_p2p_all_gather(runtime):
        return None
    if getattr(runtime, "_closed", False):
        return None
    world = getattr(runtime, "world_size", None)
    if isinstance(world, bool) or not isinstance(world, int) or world < 2:
        return None
    shard_cap = getattr(runtime, "shard_capacity", None)
    if isinstance(shard_cap, int) and not isinstance(shard_cap, bool) and shard_cap > 0:
        return shard_cap
    max_bytes = getattr(runtime, "max_bytes", None)
    if isinstance(max_bytes, int) and not isinstance(max_bytes, bool) and max_bytes > 0:
        return max_bytes // world
    return None


@triton.jit
def _global_kv_index_commit_direct_kernel(
    Selected,
    QueryStartLoc,
    Counts,
    StateRows,
    AcceptedPath,
    MemCap,
    Indices,
    SEL_STRIDE,
    DST_STRIDE,
    PATH_STRIDE,
    TOTAL_ROWS,
    INDEX_CAP,
    PATH_WIDTH: tl.constexpr,
    TOPK: tl.constexpr,
    BK: tl.constexpr,
    HAS_PATH: tl.constexpr,
    MIN_ROW: tl.constexpr,
    HAS_MEM_CAP: tl.constexpr,
):
    """Persist each active request's terminal top-K indices directly into ``Indices``."""
    b = tl.program_id(0).to(tl.int64)
    cnt = tl.load(Counts + b).to(tl.int64)
    srow = tl.load(StateRows + b).to(tl.int64)
    eff_cap = tl.minimum(INDEX_CAP, tl.load(MemCap).to(tl.int64)) if HAS_MEM_CAP else INDEX_CAP
    if (cnt <= 0) | (srow < MIN_ROW) | (srow >= eff_cap):
        return
    q_beg = tl.load(QueryStartLoc + b).to(tl.int64)
    if HAS_PATH:
        term_pos = tl.minimum(tl.maximum(cnt - 1, 0), PATH_WIDTH - 1)
        local_term = tl.load(AcceptedPath + b * PATH_STRIDE + term_pos).to(tl.int64)
        term_flat = tl.minimum(tl.maximum(q_beg + local_term, 0), TOTAL_ROWS - 1)
    else:
        term_flat = tl.minimum(tl.maximum(q_beg + cnt - 1, 0), TOTAL_ROWS - 1)
    for k_off in tl.static_range(0, TOPK, BK):
        k = k_off + tl.arange(0, BK)
        km = k < TOPK
        vals = tl.load(Selected + term_flat * SEL_STRIDE + k, mask=km, other=-1)
        tl.store(Indices + srow * DST_STRIDE + k, vals, mask=km)


@triton.jit
def _global_kv_index_gather_term_kernel(
    Selected,
    QueryStartLoc,
    Counts,
    AcceptedPath,
    OutTermSel,
    SEL_STRIDE,
    PATH_STRIDE,
    TOTAL_ROWS,
    PATH_WIDTH: tl.constexpr,
    TOPK: tl.constexpr,
    BK: tl.constexpr,
    HAS_PATH: tl.constexpr,
):
    """Gather each request's terminal top-K indices into contiguous ``[B, TOPK]`` int32 storage."""
    b = tl.program_id(0).to(tl.int64)
    cnt = tl.load(Counts + b).to(tl.int64)
    q_beg = tl.load(QueryStartLoc + b).to(tl.int64)
    if HAS_PATH:
        term_pos = tl.minimum(tl.maximum(cnt - 1, 0), PATH_WIDTH - 1)
        local_term = tl.load(AcceptedPath + b * PATH_STRIDE + term_pos).to(tl.int64)
        term_flat = tl.minimum(tl.maximum(q_beg + local_term, 0), TOTAL_ROWS - 1)
    else:
        term_flat = tl.minimum(tl.maximum(q_beg + cnt - 1, 0), TOTAL_ROWS - 1)
    for k_off in tl.static_range(0, TOPK, BK):
        k = k_off + tl.arange(0, BK)
        km = k < TOPK
        vals = tl.load(Selected + term_flat * SEL_STRIDE + k, mask=km, other=-1)
        tl.store(OutTermSel + b * TOPK + k, vals, mask=km)


@triton.jit
def _global_kv_index_scatter_kernel(
    TermSel,
    Counts,
    StateRows,
    MemCap,
    Indices,
    SRC_STRIDE,
    DST_STRIDE,
    INDEX_CAP,
    TOPK: tl.constexpr,
    BK: tl.constexpr,
    MIN_ROW: tl.constexpr,
    HAS_MEM_CAP: tl.constexpr,
):
    """Scatter active rows from ``TermSel [B, TOPK]`` into ``Indices[StateRows[b]]``."""
    b = tl.program_id(0).to(tl.int64)
    cnt = tl.load(Counts + b).to(tl.int64)
    srow = tl.load(StateRows + b).to(tl.int64)
    eff_cap = tl.minimum(INDEX_CAP, tl.load(MemCap).to(tl.int64)) if HAS_MEM_CAP else INDEX_CAP
    if (cnt <= 0) | (srow < MIN_ROW) | (srow >= eff_cap):
        return
    for k_off in tl.static_range(0, TOPK, BK):
        k = k_off + tl.arange(0, BK)
        km = k < TOPK
        vals = tl.load(TermSel + b * SRC_STRIDE + k, mask=km, other=-1)
        tl.store(Indices + srow * DST_STRIDE + k, vals, mask=km)


@triton.jit
def _global_kv_index_scatter_from_gathered_kernel(
    ReceivedI32,
    Counts,
    StateRows,
    MemCap,
    Indices,
    RECV_ROW_STRIDE,
    DST_STRIDE,
    INDEX_CAP,
    ROW_WORDS: tl.constexpr,
    TOPK: tl.constexpr,
    BK: tl.constexpr,
    MIN_ROW: tl.constexpr,
    HAS_MEM_CAP: tl.constexpr,
):
    """Read rank zero's int32 columns from a gathered buffer and scatter active rows into ``Indices``."""
    b = tl.program_id(0).to(tl.int64)
    cnt = tl.load(Counts + b).to(tl.int64)
    srow = tl.load(StateRows + b).to(tl.int64)
    eff_cap = tl.minimum(INDEX_CAP, tl.load(MemCap).to(tl.int64)) if HAS_MEM_CAP else INDEX_CAP
    if (cnt <= 0) | (srow < MIN_ROW) | (srow >= eff_cap):
        return
    for k_off in tl.static_range(0, TOPK, BK):
        k = k_off + tl.arange(0, BK)
        km = k < TOPK
        flat = b * TOPK + k
        r_row = flat // ROW_WORDS
        r_col = flat - r_row * ROW_WORDS
        vals = tl.load(ReceivedI32 + r_row * RECV_ROW_STRIDE + r_col, mask=km, other=-1)
        tl.store(Indices + srow * DST_STRIDE + k, vals, mask=km)


@triton.jit
def _global_kv_index_invalidate_kernel(
    Counts,
    StateRows,
    MemCap,
    Indices,
    DST_STRIDE,
    INDEX_CAP,
    TOPK: tl.constexpr,
    BK: tl.constexpr,
    MIN_ROW: tl.constexpr,
    HAS_MEM_CAP: tl.constexpr,
):
    """Fill ``-1`` into active valid state rows while leaving inactive and out-of-bounds rows untouched."""
    b = tl.program_id(0).to(tl.int64)
    cnt = tl.load(Counts + b).to(tl.int64)
    srow = tl.load(StateRows + b).to(tl.int64)
    eff_cap = tl.minimum(INDEX_CAP, tl.load(MemCap).to(tl.int64)) if HAS_MEM_CAP else INDEX_CAP
    if (cnt <= 0) | (srow < MIN_ROW) | (srow >= eff_cap):
        return
    neg_one = tl.full([BK], -1, tl.int32)
    for k_off in tl.static_range(0, TOPK, BK):
        k = k_off + tl.arange(0, BK)
        tl.store(Indices + srow * DST_STRIDE + k, neg_one, mask=k < TOPK)


@triton.jit
def _global_kv_index_maintenance_kernel(
    Sources,
    Destinations,
    Operations,
    NumOps,
    Errors,
    MemCap,
    Indices,
    DST_STRIDE,
    INDEX_CAP,
    TOPK: tl.constexpr,
    BK: tl.constexpr,
    MIN_ROW: tl.constexpr,
    HAS_MEM_CAP: tl.constexpr,
    INIT_ONLY: tl.constexpr,
):
    """Apply ``StateCommands`` init (fill ``-1``) and optional snapshot/restore row copies."""
    row = tl.program_id(0).to(tl.int64)
    if row >= tl.load(NumOps).to(tl.int64):
        return
    if tl.load(Errors + row).to(tl.int64) != 0:
        return
    op = tl.load(Operations + row).to(tl.int64)
    dst = tl.load(Destinations + row).to(tl.int64)
    eff_cap = tl.minimum(INDEX_CAP, tl.load(MemCap).to(tl.int64)) if HAS_MEM_CAP else INDEX_CAP
    if (dst < MIN_ROW) | (dst >= eff_cap):
        return
    if op == 1:
        neg_one = tl.full([BK], -1, tl.int32)
        for k_off in tl.static_range(0, TOPK, BK):
            k = k_off + tl.arange(0, BK)
            tl.store(Indices + dst * DST_STRIDE + k, neg_one, mask=k < TOPK)
        return
    if not INIT_ONLY:
        if op == 0:
            src = tl.load(Sources + row).to(tl.int64)
            if (src < MIN_ROW) | (src >= eff_cap):
                return
            for k_off in tl.static_range(0, TOPK, BK):
                k = k_off + tl.arange(0, BK)
                km = k < TOPK
                vals = tl.load(Indices + src * DST_STRIDE + k, mask=km, other=-1)
                tl.store(Indices + dst * DST_STRIDE + k, vals, mask=km)


@triton.jit
def _global_kv_index_gather_widen_kernel(
    Selected,
    Scores,
    Starts,
    QueryStartLoc,
    Counts,
    StateRows,
    AcceptedPath,
    MemCap,
    OutIndices,
    SEL_STRIDE,
    SCORE_STRIDE,
    DST_STRIDE,
    PATH_STRIDE,
    TOTAL_ROWS,
    INDEX_CAP,
    PATH_WIDTH: tl.constexpr,
    TOPK: tl.constexpr,
    BK: tl.constexpr,
    WIDTH: tl.constexpr,
    HAS_PATH: tl.constexpr,
    DIRECT_COMMIT: tl.constexpr,
    MIN_ROW: tl.constexpr,
    HAS_MEM_CAP: tl.constexpr,
):
    """Single-CTA exact deduplicated right-widening of terminal top-K sparse indices.

    Right-widening of top-scoring sparse indexer peaks across speculative lookahead
    steps follows an idea suggested by Repne Scasb on Discord. Positions are sorted
    ascending and scores descending; because strictly increasing positions satisfy
    ``p[b] - p[a] >= b - a``, any peak whose widened interval ``[p, p + WIDTH - 1]``
    overlaps peak ``i`` lies within index offset ``|j - i| < WIDTH``.
    """
    b = tl.program_id(0).to(tl.int64)
    cnt = tl.load(Counts + b).to(tl.int64)
    cols = tl.arange(0, BK)
    km = cols < TOPK
    if DIRECT_COMMIT:
        srow = tl.load(StateRows + b).to(tl.int64)
        eff_cap = tl.minimum(INDEX_CAP, tl.load(MemCap).to(tl.int64)) if HAS_MEM_CAP else INDEX_CAP
        if (cnt <= 0) | (srow < MIN_ROW) | (srow >= eff_cap):
            return
        out_base = OutIndices + srow * DST_STRIDE
    else:
        out_base = OutIndices + b * DST_STRIDE
        if cnt <= 0:
            tl.store(out_base + cols, -1, mask=km)
            return

    q_beg = tl.load(QueryStartLoc + b).to(tl.int64)
    if HAS_PATH:
        term_pos = tl.minimum(tl.maximum(cnt - 1, 0), PATH_WIDTH - 1)
        local_term = tl.load(AcceptedPath + b * PATH_STRIDE + term_pos).to(tl.int64)
        term_flat = tl.minimum(tl.maximum(q_beg + local_term, 0), TOTAL_ROWS - 1)
    else:
        term_flat = tl.minimum(tl.maximum(q_beg + cnt - 1, 0), TOTAL_ROWS - 1)

    start_b = tl.load(Starts + b).to(tl.int64)
    lim = start_b + cnt
    p = tl.load(Selected + term_flat * SEL_STRIDE + cols, mask=km, other=-1)

    # Bypass widening when the indexer ran on <= TOPK tokens (short-context fast path).
    short_ctx = ((start_b <= TOPK) | (lim <= TOPK)) if HAS_PATH else (lim <= TOPK)
    if short_ctx or WIDTH <= 1:
        tl.store(out_base + cols, p, mask=km)
        return

    s = tl.load(Scores + term_flat * SCORE_STRIDE + cols, mask=km, other=-float("inf")).to(tl.float32)
    p64 = p.to(tl.int64)
    valid = km & (p64 >= 0) & (p64 < lim) & (s == s) & (s > -float("inf"))

    # Normalize -0.0 to +0.0 before bitcast so +/-0.0 share the same score ordering key.
    s_norm = s + 0.0
    bits = s_norm.to(tl.uint32, bitcast=True)
    s_ord = tl.where((bits & 0x80000000) != 0, ~bits, bits ^ 0x80000000)
    inv_s_ord = tl.where(valid, ~s_ord, tl.full([BK], 0xFFFFFFFF, dtype=tl.uint32))
    pos_val = tl.where(valid, p.to(tl.uint32), tl.full([BK], 0x7FFFFFFF, dtype=tl.uint32))

    # Sort ascending by position; lower 32 bits break duplicate-position ties by highest score.
    pos_key = (pos_val.to(tl.uint64) << 32) | inv_s_ord.to(tl.uint64)
    pos_sorted = tl.sort(pos_key, descending=False)
    p_pos = (pos_sorted >> 32).to(tl.int32)
    inv_s_pos = (pos_sorted & 0xFFFFFFFF).to(tl.uint32)
    v_pos = p_pos != 0x7FFFFFFF

    prev_idx = tl.maximum(cols - 1, 0)
    prev_p = tl.gather(p_pos, prev_idx, 0)
    is_dup = v_pos & (cols > 0) & (p_pos == prev_p)
    if tl.sum(is_dup.to(tl.int32), axis=0) > 0:
        pos_val2 = tl.where(v_pos & (~is_dup), p_pos.to(tl.uint32), tl.full([BK], 0x7FFFFFFF, dtype=tl.uint32))
        inv_s2 = tl.where(v_pos & (~is_dup), inv_s_pos, tl.full([BK], 0xFFFFFFFF, dtype=tl.uint32))
        pos_sorted = tl.sort((pos_val2.to(tl.uint64) << 32) | inv_s2.to(tl.uint64), descending=False)
        p_pos = (pos_sorted >> 32).to(tl.int32)
        inv_s_pos = (pos_sorted & 0xFFFFFFFF).to(tl.uint32)
        v_pos = p_pos != 0x7FFFFFFF

    # Exact descending score rank (tie-broken by smaller position) and inverse permutation.
    rank_key = (inv_s_pos.to(tl.uint64) << 10) | cols.to(tl.uint64)
    rank_sorted = tl.sort(rank_key, descending=False)
    pos_idx_by_rank = (rank_sorted & 0x3FF).to(tl.int32)
    inv_perm_sorted = tl.sort((pos_idx_by_rank.to(tl.uint32) << 10) | cols.to(tl.uint32), descending=False)
    rank_at_pos = (inv_perm_sorted & 0x3FF).to(tl.int32)

    full_mask: tl.constexpr = (1 << WIDTH) - 1
    rem = tl.minimum(tl.maximum(lim - p_pos.to(tl.int64), 0), WIDTH).to(tl.int32)
    mask_pos = tl.where(v_pos, (1 << rem) - 1, 0)

    for d in tl.static_range(-(WIDTH - 1), 0):
        j = cols + d
        in_b = j >= 0
        j_safe = tl.maximum(j, 0)
        pj = tl.gather(p_pos, j_safe, 0)
        vj = pj != 0x7FFFFFFF
        rj = tl.gather(rank_at_pos, j_safe, 0)
        cover = tl.minimum(tl.maximum(pj.to(tl.int64) + WIDTH - p_pos.to(tl.int64), 0), WIDTH).to(tl.int32)
        kill = (1 << cover) - 1
        mask_pos = tl.where(in_b & vj & (rj < rank_at_pos), mask_pos & (~kill), mask_pos)

    for d in tl.static_range(1, WIDTH):
        j = cols + d
        in_b = j < BK
        j_safe = tl.minimum(j, BK - 1)
        pj = tl.gather(p_pos, j_safe, 0)
        vj = pj != 0x7FFFFFFF
        rj = tl.gather(rank_at_pos, j_safe, 0)
        shift = tl.minimum(tl.maximum(pj.to(tl.int64) - p_pos.to(tl.int64), 0), WIDTH).to(tl.int32)
        kill = (full_mask << shift) & full_mask
        mask_pos = tl.where(in_b & vj & (rj < rank_at_pos), mask_pos & (~kill), mask_pos)

    p_by_rank = tl.gather(p_pos, pos_idx_by_rank, 0)
    mask_by_rank = tl.gather(mask_pos, pos_idx_by_rank, 0)
    cnt_mask = tl.zeros([BK], dtype=tl.int32)
    for off in tl.static_range(WIDTH):
        cnt_mask += (mask_by_rank >> off) & 1
    end_slot = tl.cumsum(cnt_mask, axis=0)
    start_slot = end_slot - cnt_mask
    total = tl.sum(cnt_mask, axis=0)

    cur_slot = start_slot
    for off in tl.static_range(WIDTH):
        bit = (mask_by_rank >> off) & 1
        tl.store(
            out_base + cur_slot.to(tl.int64),
            p_by_rank + off,
            mask=(bit != 0) & (cur_slot < TOPK),
        )
        cur_slot += bit

    tl.store(out_base + cols, -1, mask=km & (cols >= total))


@torch.library.custom_op("flare::global_kv_index_gather_widen", mutates_args=("out",))
def _global_kv_index_gather_widen_op(
    selected: torch.Tensor,
    scores: torch.Tensor,
    starts: torch.Tensor,
    query_start_loc: torch.Tensor,
    counts: torch.Tensor,
    state_rows: torch.Tensor,
    accepted_path: torch.Tensor,
    mem_cap: torch.Tensor,
    out: torch.Tensor,
    path_width: int,
    topk: int,
    widen_width: int,
    has_path: bool,
    direct_commit: bool,
    min_row: int,
    has_mem_cap: bool,
) -> None:
    if not 1 <= int(topk) <= 1024:
        raise ValueError(f"GlobalKVIndex gather-widen op supports topk in [1, 1024], got {topk}")
    if not 1 <= int(widen_width) <= 16:
        raise ValueError(f"GlobalKVIndex gather-widen op supports widen_width in [1, 16], got {widen_width}")
    batch = int(counts.numel())
    bk = max(16, triton.next_power_of_2(topk))
    warps = 4 if bk >= 256 else 1
    path_stride = accepted_path.stride(0) if has_path else 1
    with torch.cuda.device(out.device):
        _global_kv_index_gather_widen_kernel[(batch,)](
            selected,
            scores,
            starts,
            query_start_loc,
            counts,
            state_rows,
            accepted_path,
            mem_cap,
            out,
            selected.stride(0),
            scores.stride(0),
            out.stride(0),
            path_stride,
            int(selected.shape[0]),
            int(out.shape[0]),
            PATH_WIDTH=path_width,
            TOPK=topk,
            BK=bk,
            WIDTH=widen_width,
            HAS_PATH=has_path,
            DIRECT_COMMIT=direct_commit,
            MIN_ROW=min_row,
            HAS_MEM_CAP=has_mem_cap,
            num_warps=warps,
        )


@_global_kv_index_gather_widen_op.register_fake
def _global_kv_index_gather_widen_op_fake(
    selected: torch.Tensor,
    scores: torch.Tensor,
    starts: torch.Tensor,
    query_start_loc: torch.Tensor,
    counts: torch.Tensor,
    state_rows: torch.Tensor,
    accepted_path: torch.Tensor,
    mem_cap: torch.Tensor,
    out: torch.Tensor,
    path_width: int,
    topk: int,
    widen_width: int,
    has_path: bool,
    direct_commit: bool,
    min_row: int,
    has_mem_cap: bool,
) -> None:
    return None


def _widen_indices_cpu(
    term_sel: torch.Tensor,
    term_scores: torch.Tensor,
    starts: torch.Tensor,
    counts: torch.Tensor,
    *,
    width: int,
    has_path: bool,
) -> torch.Tensor:
    """CPU reference implementation of deduplicated right-widening matching the Triton kernel."""
    batch, topk = int(term_sel.shape[0]), int(term_sel.shape[1])
    out = torch.full((batch, topk), -1, dtype=torch.int32, device=term_sel.device)
    sel_cpu = term_sel.detach().to("cpu", dtype=torch.int32).tolist()
    sc_cpu = term_scores.detach().to("cpu", dtype=torch.float32).tolist()
    starts_cpu = starts.detach().to("cpu", dtype=torch.int64).tolist()
    cnt_cpu = counts.detach().to("cpu", dtype=torch.int64).tolist()
    for b in range(batch):
        cnt = int(cnt_cpu[b])
        if cnt <= 0:
            continue
        start_b = int(starts_cpu[b])
        lim = start_b + cnt
        short_ctx = (start_b <= topk or lim <= topk) if has_path else (lim <= topk)
        if short_ctx or width <= 1:
            out[b].copy_(term_sel[b])
            continue
        best_by_pos: dict[int, float] = {}
        for p_val, s_val in zip(sel_cpu[b], sc_cpu[b]):
            if 0 <= p_val < lim and s_val == s_val and s_val > float("-inf"):
                s_norm = 0.0 if s_val == 0.0 else float(s_val)
                prev = best_by_pos.get(p_val)
                if prev is None or s_norm > prev:
                    best_by_pos[p_val] = s_norm
        ordered_peaks = sorted(best_by_pos.items(), key=lambda item: (-item[1], item[0]))
        seen: set[int] = set()
        widened: list[int] = []
        for p_val, _ in ordered_peaks:
            for off in range(width):
                nxt = p_val + off
                if nxt >= lim:
                    break
                if nxt not in seen:
                    seen.add(nxt)
                    widened.append(nxt)
                    if len(widened) >= topk:
                        break
            if len(widened) >= topk:
                break
        if widened:
            out[b, : len(widened)] = torch.tensor(widened, dtype=torch.int32, device=term_sel.device)
    return out


class PreparedGlobalKVIndexBroadcast:
    """Rank-zero bit-exact broadcast of terminal sparse top-K indices across TP ranks.

    Supports fixed-channel PCIe ``DcpAllToAll`` (direct chunked gather without an intermediate
    rank-0 copy), ``PCIeSmP2PAllGather`` (3D ``[world, chunk_batch, topk]`` all-gather returning
    rank-0 slice ``received[0]``), and RoCE (``PreparedBroadcast``).
    """

    @staticmethod
    def fits(batch: int, topk: int, runtime, *, allow_chunked: bool = False) -> bool:
        """Return True when ``runtime`` can transport ``(batch, topk)`` int32 indices."""
        if runtime is None or int(batch) <= 0 or int(topk) <= 0:
            return False
        batch_i = int(batch)
        topk_i = int(topk)
        row_payload_bytes = topk_i * 4
        payload_bytes = batch_i * row_payload_bytes

        if collectives._roce(runtime):
            max_gather = getattr(runtime, "max_gather_bytes", getattr(runtime, "gather_bytes", None))
            if max_gather is None:
                return True
            limit = int(max_gather)
            return (row_payload_bytes <= limit) if allow_chunked else (payload_bytes <= limit)

        shard_cap = _sm_p2p_shard_capacity(runtime)
        if shard_cap is not None:
            if payload_bytes % 16 != 0:
                return False
            if allow_chunked:
                min_chunk_batch = 16 // math.gcd(16, row_payload_bytes)
                return batch_i % min_chunk_batch == 0 and (min_chunk_batch * row_payload_bytes) <= shard_cap
            return payload_bytes <= shard_cap

        channel_words = _fixed_channel_fp32_words(runtime)
        if channel_words is not None and hasattr(runtime, "world_size") and int(runtime.world_size) >= 2:
            row_bytes = channel_words * 4
            max_rows = int(getattr(runtime, "max_batch_size", 0))
            if row_bytes > 0 and max_rows > 0 and payload_bytes % row_bytes == 0:
                return True if allow_chunked else ((payload_bytes // row_bytes) <= max_rows)
            return False

        return False

    def __init__(
        self,
        batch: int,
        topk: int,
        device: torch.device | str,
        *,
        runtime,
        session,
        coordinator,
        name: str,
    ) -> None:
        self.batch = int(batch)
        self.topk = int(topk)
        self.single = runtime is None
        self._direct_gather = False
        self._sm_p2p = False
        self._gather = None
        self._sm_p2p_bounds: tuple[tuple[int, int], ...] = ()
        self._sm_p2p_parts: tuple = ()
        self._bcast_bounds: tuple[tuple[int, int], ...] = ()
        self._bcast_parts: tuple = ()
        self._gather_rows = 0
        self._gather_cols_bf16 = 0
        self._row_words = 0
        if self.single:
            return
        if self.batch <= 0 or self.topk <= 0:
            raise ValueError(f"GlobalKVIndex broadcast requires positive (batch, topk), got {(batch, topk)}")
        dev = torch.device(device)
        row_payload_bytes = self.topk * 4
        payload_bytes = self.batch * row_payload_bytes

        if collectives._sm_p2p_all_gather(runtime):
            shard_cap = _sm_p2p_shard_capacity(runtime)
            if shard_cap is None:
                raise ValueError("GlobalKVIndex SmP2PAllGather broadcast requires an open runtime with world_size >= 2")
            min_chunk_batch = 16 // math.gcd(16, row_payload_bytes)
            if payload_bytes % 16 != 0 or self.batch % min_chunk_batch != 0:
                raise ValueError(
                    f"GlobalKVIndex SmP2PAllGather broadcast requires 16-byte aligned payload, "
                    f"got ({self.batch}, {self.topk}) int32 ({payload_bytes} B)"
                )
            max_chunk_batch = (shard_cap // row_payload_bytes // min_chunk_batch) * min_chunk_batch
            if max_chunk_batch < min_chunk_batch:
                raise ValueError(
                    f"GlobalKVIndex SmP2PAllGather shard_capacity ({shard_cap} B) cannot hold minimum "
                    f"aligned chunk ({min_chunk_batch * row_payload_bytes} B)"
                )
            step = min(self.batch, max_chunk_batch)
            world = int(runtime.world_size)
            bounds = tuple((start, min(start + step, self.batch)) for start in range(0, self.batch, step))
            parts = []
            for idx, (begin, end) in enumerate(bounds):
                chunk_rows = end - begin
                send_ex = torch.zeros((chunk_rows, self.topk), dtype=torch.int32, device=dev)
                recv_ex = torch.zeros((world, chunk_rows, self.topk), dtype=torch.int32, device=dev)
                part_name = name if len(bounds) == 1 else f"{name}.{idx}"
                parts.append(
                    collectives.PreparedAllGather(
                        send_ex,
                        recv_ex,
                        runtime=runtime,
                        session=session,
                        coordinator=coordinator,
                        name=part_name,
                    ).functional(session=session)
                )
            self._sm_p2p = True
            self._sm_p2p_bounds = bounds
            self._sm_p2p_parts = tuple(parts)
            return

        if collectives._dma(runtime):
            raise ValueError("GlobalKVIndex broadcast does not support DmaAllReduce channels")

        channel_words = _fixed_channel_fp32_words(runtime)
        if (
            channel_words is not None
            and hasattr(runtime, "world_size")
            and int(runtime.world_size) >= 2
        ):
            cols_bf16 = channel_words * 2
            row_bytes = cols_bf16 * 2
            if row_bytes > 0 and payload_bytes % row_bytes == 0:
                rows = payload_bytes // row_bytes
                world = int(runtime.world_size)
                send_ex = torch.zeros((rows, cols_bf16), dtype=torch.bfloat16, device=dev)
                recv_ex = torch.zeros((rows, cols_bf16 * world), dtype=torch.bfloat16, device=dev)
                self._gather = collectives.PreparedChunkedAllGather(
                    send_ex,
                    recv_ex,
                    runtime=runtime,
                    session=session,
                    coordinator=coordinator,
                    name=name,
                ).functional(session=session)
                self._direct_gather = True
                self._gather_rows = rows
                self._gather_cols_bf16 = cols_bf16
                self._row_words = cols_bf16 // 2
                return

        if collectives._roce(runtime):
            max_gather = getattr(runtime, "max_gather_bytes", getattr(runtime, "gather_bytes", None))
            if max_gather is not None and payload_bytes > int(max_gather):
                step = int(max_gather) // row_payload_bytes
                if step < 1:
                    raise ValueError(
                        f"GlobalKVIndex RoCE max_gather_bytes ({int(max_gather)} B) is smaller than "
                        f"one row ({row_payload_bytes} B)"
                    )
            else:
                step = self.batch
            bounds = tuple((start, min(start + step, self.batch)) for start in range(0, self.batch, step))
            parts = []
            for idx, (begin, end) in enumerate(bounds):
                term_ex = torch.zeros((end - begin, self.topk), dtype=torch.int32, device=dev)
                part_name = name if len(bounds) == 1 else f"{name}.{idx}"
                parts.append(
                    collectives.PreparedBroadcast(
                        (term_ex,),
                        runtime=runtime,
                        session=session,
                        coordinator=coordinator,
                        name=part_name,
                    ).functional(session=session)
                )
            self._bcast_bounds = bounds
            self._bcast_parts = tuple(parts)
            return

        if not (
            hasattr(runtime, "heads_per_rank")
            and hasattr(runtime, "query_head_dim")
            and hasattr(runtime, "world_size")
            and int(runtime.world_size) >= 2
        ):
            raise ValueError(f"Unsupported runtime for GlobalKVIndex broadcast: {type(runtime).__name__}")

        term_ex = torch.zeros((self.batch, self.topk), dtype=torch.int32, device=dev)
        self._bcast_bounds = ((0, self.batch),)
        self._bcast_parts = (
            collectives.PreparedBroadcast(
                (term_ex,),
                runtime=runtime,
                session=session,
                coordinator=coordinator,
                name=name,
            ).functional(session=session),
        )

    def _validate_term_sel(self, term_sel: torch.Tensor) -> None:
        if term_sel.dtype != torch.int32 or tuple(term_sel.shape) != (self.batch, self.topk):
            raise ValueError(
                f"PreparedGlobalKVIndexBroadcast expected int32 tensor of shape {(self.batch, self.topk)}, "
                f"got {tuple(term_sel.shape)} {term_sel.dtype}"
            )

    def gather_raw(self, term_sel: torch.Tensor) -> torch.Tensor:
        """Return the raw ``[rows, cols_bf16 * world]`` BF16 all-gather buffer for direct rank-0 scatter."""
        if not self._direct_gather or self._gather is None:
            raise RuntimeError("gather_raw requires a direct-gather DcpAllToAll broadcast channel")
        self._validate_term_sel(term_sel)
        send = term_sel.contiguous().view(torch.bfloat16).view(self._gather_rows, self._gather_cols_bf16)
        return self._gather(send)

    def __call__(self, term_sel: torch.Tensor) -> torch.Tensor:
        """Return rank zero's ``[batch, topk]`` int32 terminal selection on every rank."""
        self._validate_term_sel(term_sel)
        if self.single:
            return term_sel
        if self._sm_p2p:
            src = term_sel.contiguous()
            if len(self._sm_p2p_parts) == 1:
                return self._sm_p2p_parts[0](src)[0]
            out = torch.empty((self.batch, self.topk), dtype=torch.int32, device=src.device)
            deps: tuple[torch.Tensor, ...] = ()
            for (begin, end), part in zip(self._sm_p2p_bounds, self._sm_p2p_parts, strict=True):
                gathered = part(src[begin:end], dependencies=deps)
                out[begin:end].copy_(gathered[0])
                deps = (out,)
            return out
        if self._direct_gather:
            received = self.gather_raw(term_sel)
            rank0_bf16 = received[:, : self._gather_cols_bf16].contiguous()
            return rank0_bf16.view(torch.int32).view(self.batch, self.topk)
        out = term_sel.contiguous().clone()
        for (begin, end), part in zip(self._bcast_bounds, self._bcast_parts, strict=True):
            part((out[begin:end],))
        return out


@dataclass(frozen=True)
class GlobalKVIndexState:
    """Per-state-row committed top-K sparse indices from the final target indexer layer."""

    indices: torch.Tensor  # [slots, topk] int32, -1 = invalid
    widen_width: int = 1
    world_size: int = 1
    memory_capacity: torch.Tensor | None = None
    allow_zero: bool = True

    @staticmethod
    def _validate_params(widen_width: int, world_size: int) -> tuple[int, int]:
        if isinstance(widen_width, bool) or not isinstance(widen_width, int) or not 1 <= widen_width <= 16:
            raise ValueError(f"GlobalKVIndexState widen_width must be an int in [1, 16], got {widen_width!r}")
        if isinstance(world_size, bool) or not isinstance(world_size, int) or world_size < 1:
            raise ValueError(f"GlobalKVIndexState world_size must be a positive int, got {world_size!r}")
        return widen_width, world_size

    @classmethod
    def allocate(
        cls,
        slots: int,
        device: torch.device | str,
        *,
        topk: int = 512,
        widen_width: int = 1,
        world_size: int = 1,
        allow_zero: bool = True,
    ) -> "GlobalKVIndexState":
        if isinstance(slots, bool) or not isinstance(slots, int) or slots <= 0:
            raise ValueError(f"GlobalKVIndexState slots must be a positive int, got {slots!r}")
        if isinstance(topk, bool) or not isinstance(topk, int) or topk <= 0:
            raise ValueError(f"GlobalKVIndexState topk must be a positive int, got {topk!r}")
        widen_width, world_size = cls._validate_params(widen_width, world_size)
        dev = torch.device(device)
        buf = persistent_copy(torch.full((slots, topk), -1, dtype=torch.int32, device=dev))
        record_numeric_tensor(buf)
        return cls(
            indices=buf,
            widen_width=widen_width,
            world_size=world_size,
            memory_capacity=None,
            allow_zero=bool(allow_zero),
        )

    @classmethod
    def from_buffer(
        cls,
        indices: torch.Tensor,
        *,
        widen_width: int = 1,
        world_size: int = 1,
        memory_capacity: torch.Tensor | None = None,
        allow_zero: bool = True,
    ) -> "GlobalKVIndexState":
        """Wrap caller-owned ``[slots, topk]`` int32 storage (such as a ``ContinuationPool`` region)."""
        if (
            not isinstance(indices, torch.Tensor)
            or indices.ndim != 2
            or indices.dtype != torch.int32
            or int(indices.shape[0]) <= 0
            or int(indices.shape[1]) <= 0
            or int(indices.stride(1)) != 1
        ):
            raise ValueError(
                "GlobalKVIndexState.from_buffer requires a 2D non-empty int32 tensor with unit inner stride"
            )
        widen_width, world_size = cls._validate_params(widen_width, world_size)
        if memory_capacity is not None:
            if (
                not isinstance(memory_capacity, torch.Tensor)
                or memory_capacity.numel() < 1
                or memory_capacity.device != indices.device
            ):
                raise ValueError(
                    "GlobalKVIndexState memory_capacity must be a non-empty tensor on the same device as indices"
                )
        return cls(
            indices=indices,
            widen_width=widen_width,
            world_size=world_size,
            memory_capacity=memory_capacity,
            allow_zero=bool(allow_zero),
        )

    def _effective_cpu_cap(self) -> int:
        cap = int(self.indices.shape[0])
        if self.memory_capacity is not None:
            return min(cap, max(0, int(self.memory_capacity.reshape(-1)[0].item())))
        return cap

    def reset(self) -> None:
        """Reset all physically backed state rows to ``-1`` without touching unbacked VMM pages."""
        backed = self._effective_cpu_cap()
        if backed > 0:
            self.indices[:backed].fill_(-1)

    def load(self, state_rows: torch.Tensor) -> torch.Tensor:
        """Gather ``[B, topk]`` int32 committed indices for ``state_rows`` without host sync."""
        cap = int(self.indices.shape[0])
        min_row = 0 if self.allow_zero else 1
        srows64 = state_rows.to(torch.int64)
        if self.memory_capacity is not None:
            eff_cap = self.memory_capacity.reshape(-1)[0].to(torch.int64).clamp(0, cap)
            valid = (srows64 >= min_row) & (srows64 < eff_cap)
        else:
            valid = (srows64 >= min_row) & (srows64 < cap)
        safe = torch.where(valid, srows64, torch.zeros_like(srows64))
        gathered = self.indices.index_select(0, safe)
        return torch.where(valid[:, None], gathered, torch.full_like(gathered, -1))

    def invalidate(self, counts: torch.Tensor, metadata) -> None:
        """Invalidate active requests' state rows to ``-1`` while leaving inactive and OOB rows untouched."""
        batch = int(counts.numel())
        if batch == 0:
            return
        topk = int(self.indices.shape[1])
        cap = int(self.indices.shape[0])
        min_row = 0 if self.allow_zero else 1
        has_mem_cap = self.memory_capacity is not None
        if self.indices.is_cuda and counts.is_cuda:
            bk = min(1024, max(16, triton.next_power_of_2(topk)))
            warps = 4 if bk >= 256 else 1
            cnt_c = counts.contiguous()
            srows_c = metadata.state_rows.contiguous()
            mem_cap = self.memory_capacity if has_mem_cap else cnt_c
            torch.library.wrap_triton(_global_kv_index_invalidate_kernel)[(batch,)](
                cnt_c,
                srows_c,
                mem_cap,
                self.indices,
                self.indices.stride(0),
                cap,
                TOPK=topk,
                BK=bk,
                MIN_ROW=min_row,
                HAS_MEM_CAP=has_mem_cap,
                num_warps=warps,
            )
            return
        counts64 = counts.to(torch.int64)
        srows = metadata.state_rows.to(torch.int64)
        eff_cap = self._effective_cpu_cap()
        active = (counts64 > 0) & (srows >= min_row) & (srows < eff_cap)
        if bool(active.any()):
            active_rows = srows[active]
            neg = torch.full((int(active_rows.numel()), topk), -1, dtype=torch.int32, device=self.indices.device)
            self.indices.index_copy_(0, active_rows, neg)

    def apply_maintenance(
        self,
        commands,
        *,
        init_only: bool = False,
        dependency: torch.Tensor | None = None,
    ) -> None:
        """Apply ``StateCommands`` init (``-1`` fill) and optional snapshot/restore row copies.

        When ``self.indices`` aliases a ``ContinuationPool`` backing tensor through a distinct
        pointer view (such as ``reserved_region``), pass ``dependency=pool.backing`` so Inductor
        strictly orders this pass after ``PreparedStateTransfer._copy_rows``.
        """
        rows = int(commands.destination_slots.numel())
        if rows == 0:
            return
        if (
            int(commands.source_slots.numel()) < rows
            or int(commands.operation.numel()) < rows
            or int(commands.errors.numel()) < rows
            or int(commands.num_ops.numel()) < 1
        ):
            raise ValueError(
                "GlobalKVIndexState.apply_maintenance requires source_slots, operation, and errors "
                f"with at least {rows} entries and non-empty num_ops"
            )
        topk = int(self.indices.shape[1])
        cap = int(self.indices.shape[0])
        min_row = 0 if self.allow_zero else 1
        has_mem_cap = self.memory_capacity is not None
        if self.indices.is_cuda:
            if (
                dependency is not None
                and dependency is not self.indices
                and dependency.untyped_storage()._cdata != self.indices.untyped_storage()._cdata
            ):
                collectives.order_barrier(self.indices, [dependency])
            bk = min(1024, max(16, triton.next_power_of_2(topk)))
            warps = 4 if bk >= 256 else 1
            src_c = commands.source_slots.contiguous()
            dst_c = commands.destination_slots.contiguous()
            op_c = commands.operation.contiguous()
            num_ops_c = commands.num_ops.contiguous()
            err_c = commands.errors.contiguous()
            mem_cap = self.memory_capacity if has_mem_cap else dst_c
            torch.library.wrap_triton(_global_kv_index_maintenance_kernel)[(rows,)](
                src_c,
                dst_c,
                op_c,
                num_ops_c,
                err_c,
                mem_cap,
                self.indices,
                self.indices.stride(0),
                cap,
                TOPK=topk,
                BK=bk,
                MIN_ROW=min_row,
                HAS_MEM_CAP=has_mem_cap,
                INIT_ONLY=bool(init_only),
                num_warps=warps,
            )
            return
        eff_cap = self._effective_cpu_cap()
        num_ops = min(rows, max(0, int(commands.num_ops.reshape(-1)[0].item())))
        src_l = commands.source_slots.detach().cpu().tolist()
        dst_l = commands.destination_slots.detach().cpu().tolist()
        op_l = commands.operation.detach().cpu().tolist()
        err_l = commands.errors.detach().cpu().tolist()
        for row in range(num_ops):
            if int(err_l[row]) != 0:
                continue
            dst = int(dst_l[row])
            if not (min_row <= dst < eff_cap):
                continue
            op = int(op_l[row])
            if op == 1:
                self.indices[dst].fill_(-1)
            elif not init_only and op == 0:
                src = int(src_l[row])
                if min_row <= src < eff_cap:
                    self.indices[dst].copy_(self.indices[src])

    def commit(
        self,
        selected: torch.Tensor,
        counts: torch.Tensor,
        metadata,
        *,
        scores: torch.Tensor | None = None,
        accepted_path: torch.Tensor | None = None,
        broadcast_indices_fn=None,
    ) -> None:
        """Persist each active request's terminal pre-merge top-K indices without host sync.

        When ``self.world_size > 1`` and no multi-rank ``broadcast_indices_fn`` is supplied,
        active state rows are invalidated to ``-1`` rather than persisting unbroadcast
        rank-local indices that would diverge across TP ranks.
        """
        batch = int(counts.numel())
        if batch == 0:
            return
        topk = int(self.indices.shape[1])
        if selected.ndim != 2 or int(selected.shape[1]) != topk:
            raise ValueError(
                f"GlobalKVIndexState.commit requires 2D selected with width {topk}, got {tuple(selected.shape)}"
            )
        total_rows = int(selected.shape[0])
        cap = int(self.indices.shape[0])
        min_row = 0 if self.allow_zero else 1
        has_mem_cap = self.memory_capacity is not None
        is_prepared_bcast = isinstance(broadcast_indices_fn, PreparedGlobalKVIndexBroadcast)
        use_broadcast = broadcast_indices_fn is not None and not (is_prepared_bcast and broadcast_indices_fn.single)
        if self.world_size > 1 and not use_broadcast:
            self.invalidate(counts, metadata)
            return
        if accepted_path is not None and (
            accepted_path.ndim != 2
            or int(accepted_path.shape[0]) < batch
            or int(accepted_path.shape[1]) <= 0
        ):
            raise ValueError(
                f"GlobalKVIndexState.commit requires 2D accepted_path with shape >= ({batch}, 1), "
                f"got {tuple(accepted_path.shape)}"
            )
        widen_width = int(self.widen_width)
        use_widen = widen_width > 1 and scores is not None
        if use_widen and (
            scores.ndim != 2
            or int(scores.shape[0]) != total_rows
            or int(scores.shape[1]) != topk
        ):
            raise ValueError(
                f"GlobalKVIndexState.commit requires scores of shape {(total_rows, topk)}, "
                f"got {tuple(scores.shape)}"
            )

        if selected.is_cuda and self.indices.is_cuda:
            if use_widen and topk > 1024:
                raise ValueError(
                    f"GlobalKVIndexState right-widening on CUDA supports topk <= 1024, got {topk}"
                )
            bk = min(1024, max(16, triton.next_power_of_2(topk)))
            warps = 4 if bk >= 256 else 1
            sel_c = selected if selected.stride(1) == 1 else selected.contiguous()
            qsl_c = metadata.query_start_loc.contiguous()
            cnt_c = counts.contiguous()
            srows_c = metadata.state_rows.contiguous()
            has_path = accepted_path is not None
            path_c = accepted_path.contiguous() if has_path else cnt_c
            path_stride = path_c.stride(0) if has_path else 1
            path_width = int(path_c.shape[1]) if has_path else 1
            mem_cap = self.memory_capacity if has_mem_cap else cnt_c

            if use_widen:
                scores_c = scores if scores.stride(1) == 1 else scores.contiguous()
                starts_c = metadata.starts.to(torch.int64).contiguous()
                if not use_broadcast:
                    _global_kv_index_gather_widen_op(
                        sel_c,
                        scores_c,
                        starts_c,
                        qsl_c,
                        cnt_c,
                        srows_c,
                        path_c,
                        mem_cap,
                        self.indices,
                        path_width,
                        topk,
                        widen_width,
                        has_path,
                        True,
                        min_row,
                        has_mem_cap,
                    )
                    return

                term_sel = torch.empty((batch, topk), dtype=torch.int32, device=selected.device)
                _global_kv_index_gather_widen_op(
                    sel_c,
                    scores_c,
                    starts_c,
                    qsl_c,
                    cnt_c,
                    srows_c,
                    path_c,
                    mem_cap,
                    term_sel,
                    path_width,
                    topk,
                    widen_width,
                    has_path,
                    False,
                    min_row,
                    has_mem_cap,
                )
            elif not use_broadcast:
                torch.library.wrap_triton(_global_kv_index_commit_direct_kernel)[(batch,)](
                    sel_c,
                    qsl_c,
                    cnt_c,
                    srows_c,
                    path_c,
                    mem_cap,
                    self.indices,
                    sel_c.stride(0),
                    self.indices.stride(0),
                    path_stride,
                    total_rows,
                    cap,
                    PATH_WIDTH=path_width,
                    TOPK=topk,
                    BK=bk,
                    HAS_PATH=has_path,
                    MIN_ROW=min_row,
                    HAS_MEM_CAP=has_mem_cap,
                    num_warps=warps,
                )
                return
            else:
                term_sel = torch.empty((batch, topk), dtype=torch.int32, device=selected.device)
                torch.library.wrap_triton(_global_kv_index_gather_term_kernel)[(batch,)](
                    sel_c,
                    qsl_c,
                    cnt_c,
                    path_c,
                    term_sel,
                    sel_c.stride(0),
                    path_stride,
                    total_rows,
                    PATH_WIDTH=path_width,
                    TOPK=topk,
                    BK=bk,
                    HAS_PATH=has_path,
                    num_warps=warps,
                )
            if is_prepared_bcast and broadcast_indices_fn._direct_gather:
                received_i32 = broadcast_indices_fn.gather_raw(term_sel).view(torch.int32)
                torch.library.wrap_triton(_global_kv_index_scatter_from_gathered_kernel)[(batch,)](
                    received_i32,
                    cnt_c,
                    srows_c,
                    mem_cap,
                    self.indices,
                    received_i32.stride(0),
                    self.indices.stride(0),
                    cap,
                    ROW_WORDS=broadcast_indices_fn._row_words,
                    TOPK=topk,
                    BK=bk,
                    MIN_ROW=min_row,
                    HAS_MEM_CAP=has_mem_cap,
                    num_warps=warps,
                )
                return
            synced = broadcast_indices_fn(term_sel)
            if synced is not None:
                term_sel = synced
            term_c = term_sel if term_sel.stride(1) == 1 else term_sel.contiguous()
            torch.library.wrap_triton(_global_kv_index_scatter_kernel)[(batch,)](
                term_c,
                cnt_c,
                srows_c,
                mem_cap,
                self.indices,
                term_c.stride(0),
                self.indices.stride(0),
                cap,
                TOPK=topk,
                BK=bk,
                MIN_ROW=min_row,
                HAS_MEM_CAP=has_mem_cap,
                num_warps=warps,
            )
            return

        qsl = metadata.query_start_loc[:-1].to(torch.int64)
        counts64 = counts.to(torch.int64)
        if accepted_path is not None:
            term_pos = (counts64 - 1).clamp(0, int(accepted_path.shape[1]) - 1)
            row_idx = torch.arange(batch, dtype=torch.int64, device=selected.device)
            local_term = accepted_path[row_idx, term_pos].to(torch.int64)
            term_flat = (qsl + local_term).clamp(0, total_rows - 1)
        else:
            term_flat = (qsl + counts64 - 1).clamp(0, total_rows - 1)
        term_sel = selected.index_select(0, term_flat)
        if use_widen:
            term_scores = scores.index_select(0, term_flat)
            term_sel = _widen_indices_cpu(
                term_sel,
                term_scores,
                metadata.starts,
                counts,
                width=widen_width,
                has_path=accepted_path is not None,
            )
        if use_broadcast:
            synced = broadcast_indices_fn(term_sel)
            if synced is not None:
                term_sel = synced
        srows = metadata.state_rows.to(torch.int64)
        eff_cap = self._effective_cpu_cap()
        active = (counts64 > 0) & (srows >= min_row) & (srows < eff_cap)
        if bool(active.any()):
            self.indices.index_copy_(0, srows[active], term_sel[active])


__all__ = [
    "GlobalKVIndexState",
    "PreparedGlobalKVIndexBroadcast",
]
