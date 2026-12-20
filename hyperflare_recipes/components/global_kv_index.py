# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Persistent sparse top-K global KV index state and rank-zero TP index broadcast."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import triton
import triton.language as tl

from ignition.preparation.persistent import persistent_copy
from ignition.preparation.tensor_metadata import record_numeric_tensor

from . import collectives
from .collectives import fixed_channel_fp32_words


@triton.jit
def _global_kv_index_commit_direct_kernel(
    Selected,
    QueryStartLoc,
    Counts,
    StateRows,
    AcceptedPath,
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
):
    """Persist each active request's terminal top-K indices directly into ``Indices``."""
    b = tl.program_id(0).to(tl.int64)
    cnt = tl.load(Counts + b).to(tl.int64)
    srow = tl.load(StateRows + b).to(tl.int64)
    if (cnt <= 0) | (srow < 0) | (srow >= INDEX_CAP):
        return
    q_beg = tl.load(QueryStartLoc + b).to(tl.int64)
    if HAS_PATH:
        term_pos = tl.minimum(tl.maximum(cnt - 1, 0), PATH_WIDTH - 1)
        local_term = tl.load(AcceptedPath + b * PATH_STRIDE + term_pos).to(tl.int64)
        term_flat = tl.minimum(tl.maximum(q_beg + local_term, 0), TOTAL_ROWS - 1)
    else:
        term_flat = tl.minimum(tl.maximum(q_beg + cnt - 1, 0), TOTAL_ROWS - 1)
    k = tl.arange(0, BK)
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
    k = tl.arange(0, BK)
    km = k < TOPK
    vals = tl.load(Selected + term_flat * SEL_STRIDE + k, mask=km, other=-1)
    tl.store(OutTermSel + b * TOPK + k, vals, mask=km)



@triton.jit
def _global_kv_index_scatter_kernel(
    TermSel,
    Counts,
    StateRows,
    Indices,
    SRC_STRIDE,
    DST_STRIDE,
    INDEX_CAP,
    TOPK: tl.constexpr,
    BK: tl.constexpr,
):
    """Scatter active rows from ``TermSel [B, TOPK]`` into ``Indices[StateRows[b]]``."""
    b = tl.program_id(0).to(tl.int64)
    cnt = tl.load(Counts + b).to(tl.int64)
    srow = tl.load(StateRows + b).to(tl.int64)
    if (cnt <= 0) | (srow < 0) | (srow >= INDEX_CAP):
        return
    k = tl.arange(0, BK)
    km = k < TOPK
    vals = tl.load(TermSel + b * SRC_STRIDE + k, mask=km, other=-1)
    tl.store(Indices + srow * DST_STRIDE + k, vals, mask=km)



@triton.jit
def _global_kv_index_scatter_from_gathered_kernel(
    ReceivedI32,
    Counts,
    StateRows,
    Indices,
    RECV_ROW_STRIDE,
    DST_STRIDE,
    INDEX_CAP,
    ROW_WORDS: tl.constexpr,
    TOPK: tl.constexpr,
    BK: tl.constexpr,
):
    """Read rank zero's int32 columns from a gathered buffer and scatter active rows into ``Indices``."""
    b = tl.program_id(0).to(tl.int64)
    cnt = tl.load(Counts + b).to(tl.int64)
    srow = tl.load(StateRows + b).to(tl.int64)
    if (cnt <= 0) | (srow < 0) | (srow >= INDEX_CAP):
        return
    k = tl.arange(0, BK)
    km = k < TOPK
    flat = b * TOPK + k
    r_row = flat // ROW_WORDS
    r_col = flat - r_row * ROW_WORDS
    vals = tl.load(ReceivedI32 + r_row * RECV_ROW_STRIDE + r_col, mask=km, other=-1)
    tl.store(Indices + srow * DST_STRIDE + k, vals, mask=km)


@triton.jit
def _global_kv_index_gather_widen_kernel(
    Selected,
    Scores,
    Starts,
    QueryStartLoc,
    Counts,
    StateRows,
    AcceptedPath,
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
        if (cnt <= 0) | (srow < 0) | (srow >= INDEX_CAP):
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

    s = tl.load(Scores + term_flat * SCORE_STRIDE + cols, mask=km, other=-float("inf"))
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
    out: torch.Tensor,
    path_width: int,
    topk: int,
    widen_width: int,
    has_path: bool,
    direct_commit: bool,
) -> None:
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
    out: torch.Tensor,
    path_width: int,
    topk: int,
    widen_width: int,
    has_path: bool,
    direct_commit: bool,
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
    """Rank-zero bit-exact broadcast of terminal sparse top-K indices across TP ranks."""

    @staticmethod
    def fits(batch: int, topk: int, runtime) -> bool:
        """Return True when ``runtime`` has sufficient capacity for ``(batch, topk)`` int32 indices."""
        if runtime is None or int(batch) <= 0 or int(topk) <= 0:
            return False
        payload_bytes = int(batch) * int(topk) * 4
        if collectives._roce(runtime):
            max_gather = getattr(runtime, "max_gather_bytes", getattr(runtime, "gather_bytes", None))
            return max_gather is None or payload_bytes <= int(max_gather)
        channel_words = fixed_channel_fp32_words(runtime)
        if channel_words is not None and hasattr(runtime, "world_size") and int(runtime.world_size) >= 2:
            row_bytes = channel_words * 4
            max_rows = int(getattr(runtime, "max_batch_size", 0))
            if row_bytes > 0 and payload_bytes % row_bytes == 0:
                return (payload_bytes // row_bytes) <= max_rows
            return False
        if (
            hasattr(runtime, "heads_per_rank")
            and hasattr(runtime, "query_head_dim")
            and hasattr(runtime, "world_size")
            and int(runtime.world_size) >= 2
        ):
            cols_bf16 = int(runtime.heads_per_rank) * int(runtime.query_head_dim)
            row_bytes = cols_bf16 * 2
            max_rows = int(getattr(runtime, "max_batch_size", 0))
            if row_bytes > 0 and cols_bf16 % 2 == 0 and payload_bytes % row_bytes == 0:
                return (payload_bytes // row_bytes) <= max_rows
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
        self._gather = None
        self._broadcast = None
        self._gather_rows = 0
        self._gather_cols_bf16 = 0
        self._row_words = 0
        if self.single:
            return
        if self.batch <= 0 or self.topk <= 0:
            raise ValueError(f"GlobalKVIndex broadcast requires positive (batch, topk), got {(batch, topk)}")
        dev = torch.device(device)
        payload_bytes = self.batch * self.topk * 4
        channel_words = fixed_channel_fp32_words(runtime)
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
        term_ex = torch.zeros((self.batch, self.topk), dtype=torch.int32, device=dev)
        self._broadcast = collectives.PreparedBroadcast(
            (term_ex,),
            runtime=runtime,
            session=session,
            coordinator=coordinator,
            name=name,
        ).functional(session=session)

    def gather_raw(self, term_sel: torch.Tensor) -> torch.Tensor:
        """Return the raw ``[rows, cols_bf16 * world]`` BF16 all-gather buffer for direct rank-0 scatter."""
        send = term_sel.contiguous().view(torch.bfloat16).view(self._gather_rows, self._gather_cols_bf16)
        return self._gather(send)

    def __call__(self, term_sel: torch.Tensor) -> torch.Tensor:
        """Return rank zero's ``[batch, topk]`` int32 terminal selection on every rank."""
        if self.single:
            return term_sel
        if self._direct_gather:
            received = self.gather_raw(term_sel)
            rank0_bf16 = received[:, : self._gather_cols_bf16].contiguous()
            return rank0_bf16.view(torch.int32).view(self.batch, self.topk)
        out = term_sel.contiguous().clone()
        self._broadcast((out,))
        return out



@dataclass(frozen=True)
class GlobalKVIndexState:
    """Per-state-row committed top-512 sparse indices from the final target indexer layer."""

    indices: torch.Tensor  # [slots, topk] int32, -1 = invalid
    widen_width: int = 1

    @classmethod
    def allocate(
        cls,
        slots: int,
        device: torch.device | str,
        *,
        topk: int = 512,
        widen_width: int = 1,
    ) -> "GlobalKVIndexState":
        if isinstance(widen_width, bool) or not isinstance(widen_width, int) or not 1 <= widen_width <= 16:
            raise ValueError(f"GlobalKVIndexState widen_width must be an int in [1, 16], got {widen_width!r}")
        dev = torch.device(device)
        buf = persistent_copy(torch.full((int(slots), int(topk)), -1, dtype=torch.int32, device=dev))
        record_numeric_tensor(buf)
        return cls(indices=buf, widen_width=widen_width)

    def reset(self) -> None:
        self.indices.fill_(-1)

    def load(self, state_rows: torch.Tensor) -> torch.Tensor:
        """Gather ``[B, topk]`` int32 committed indices for ``state_rows`` without host sync."""
        cap = int(self.indices.shape[0])
        safe = state_rows.to(torch.int64).clamp(0, cap - 1)
        valid = (state_rows >= 0) & (state_rows < cap)
        gathered = self.indices.index_select(0, safe)
        return torch.where(valid[:, None], gathered, torch.full_like(gathered, -1))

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
        """Persist each active request's terminal pre-merge top-K indices without host sync."""
        batch = int(counts.numel())
        if batch == 0:
            return
        total_rows = int(selected.shape[0])
        topk = int(self.indices.shape[1])
        cap = int(self.indices.shape[0])
        is_prepared_bcast = isinstance(broadcast_indices_fn, PreparedGlobalKVIndexBroadcast)
        use_broadcast = broadcast_indices_fn is not None and not (is_prepared_bcast and broadcast_indices_fn.single)
        widen_width = int(self.widen_width)
        use_widen = widen_width > 1 and scores is not None

        if selected.is_cuda and self.indices.is_cuda and topk <= 1024:
            bk = max(16, triton.next_power_of_2(topk))
            warps = 4 if bk >= 256 else 1
            sel_c = selected if selected.stride(1) == 1 else selected.contiguous()
            qsl_c = metadata.query_start_loc.contiguous()
            cnt_c = counts.contiguous()
            srows_c = metadata.state_rows.contiguous()
            has_path = accepted_path is not None
            path_c = accepted_path.contiguous() if has_path else cnt_c
            path_stride = path_c.stride(0) if has_path else 1
            path_width = int(path_c.shape[1]) if has_path else 1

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
                        self.indices,
                        path_width,
                        topk,
                        widen_width,
                        has_path,
                        True,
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
                    term_sel,
                    path_width,
                    topk,
                    widen_width,
                    has_path,
                    False,
                )
            elif not use_broadcast:
                torch.library.wrap_triton(_global_kv_index_commit_direct_kernel)[(batch,)](
                    sel_c,
                    qsl_c,
                    cnt_c,
                    srows_c,
                    path_c,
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
                    self.indices,
                    received_i32.stride(0),
                    self.indices.stride(0),
                    cap,
                    ROW_WORDS=broadcast_indices_fn._row_words,
                    TOPK=topk,
                    BK=bk,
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
                self.indices,
                term_c.stride(0),
                self.indices.stride(0),
                cap,
                TOPK=topk,
                BK=bk,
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
        safe = srows.clamp(0, cap - 1)
        active = (counts64 > 0) & (srows >= 0) & (srows < cap)
        existing = self.indices.index_select(0, safe)
        updated = torch.where(active[:, None], term_sel, existing)
        self.indices.index_copy_(0, safe, updated)


__all__ = [
    "GlobalKVIndexState",
    "PreparedGlobalKVIndexBroadcast",
]
