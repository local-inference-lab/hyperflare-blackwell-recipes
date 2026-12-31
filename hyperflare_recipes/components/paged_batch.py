# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Packed request metadata for windowed and compressed-history attention."""

from dataclasses import dataclass, field, replace
from typing import NamedTuple

import torch
import triton
import triton.language as tl

from ignition.components.sampling import ERROR, RUNNING
from ignition.components.state import gather_rows, scatter_rows
from ignition.preparation import compilation as _compilation  # noqa: F401 (registers flare::snapshot)
from hyperflare_recipes.components.steering import gather_token_steering_scale
from hyperflare_recipes.components.token_state import PreparedTokenState

PAGE_TOKENS = 128
ROTARY_OFFSET = "rotary_offset"


class EngramMetadata(NamedTuple):
    """Dynamo-traceable packed metadata subset consumed by early Engram table publication."""

    token_ids: torch.Tensor
    query_start_loc: torch.Tensor
    state_rows: torch.Tensor
    starts: torch.Tensor
    lengths: torch.Tensor
    live_counts: torch.Tensor


@triton.jit
def _paged_batch_update_status_kernel(
    Totals,
    Present,
    Status,
    ErrorCode,
    CAP: tl.constexpr,
    BLOCK_CAP: tl.constexpr,
    WORLD_SIZE: tl.constexpr,
    ERROR_CODE: tl.constexpr,
):
    """1-warp in-place status/error update (replaces 2 MEMCPY copy_() launches, 0 B stack)."""
    col = tl.arange(0, BLOCK_CAP)
    in_c = col < CAP
    pres = tl.load(Present + col, mask=in_c, other=0) != 0
    bad_tot = tl.load(Totals + col, mask=in_c, other=0.0).to(tl.float32)
    part = tl.load(Totals + CAP + col, mask=in_c, other=0.0).to(tl.float32)
    bad = in_c & pres & ((bad_tot > 0.0) | ((part > 0.0) & (part < WORLD_SIZE)))
    st = tl.load(Status + col, mask=in_c, other=0)
    ec = tl.load(ErrorCode + col, mask=in_c, other=0)
    tl.store(Status + col, tl.where(bad, ERROR_CODE, st), mask=in_c)
    tl.store(ErrorCode + col, tl.where(bad, 32, ec), mask=in_c)


@triton.jit
def _paged_batch_begin_decode_meta_kernel(
    Active,
    RowSlotIds,
    ReqStateRows,
    PendingTokens,
    Positions,
    LiveRows,
    SteeringScales,
    TokenIdsOut,
    SampleIndicesOut,
    QueryStartLocOut,
    StateRowsOut,
    LengthsOut,
    RequestsOut,
    PositionsOut,
    LiveCountsOut,
    SteeringOut,
    SafeSlotsOut,
    STATE_STRIDE,
    ROWS: tl.constexpr,
    TOKENS: tl.constexpr,
    CAP: tl.constexpr,
    BLOCK_R: tl.constexpr,
    BLOCK_T: tl.constexpr,
    HAS_STEERING: tl.constexpr,
):
    """1-warp fused decode Metadata construction for PreparedBatch.begin() (0 B stack)."""
    r = tl.arange(0, BLOCK_R)
    in_r = r < ROWS
    act = tl.load(Active + r, mask=in_r, other=0) != 0
    raw_slot = tl.load(RowSlotIds + r, mask=in_r, other=-1).to(tl.int64)
    safe = tl.minimum(tl.maximum(raw_slot, 0), CAP - 1)
    len_r = tl.where(in_r & act, 1, 0).to(tl.int32)
    end_r = tl.cumsum(len_r, axis=0)
    total_toks = tl.sum(len_r, axis=0)

    tl.store(LengthsOut + r, len_r, mask=in_r)
    tl.store(SafeSlotsOut + r, safe, mask=in_r)
    sr = tl.load(ReqStateRows + safe * STATE_STRIDE, mask=in_r, other=0).to(tl.int64)
    tl.store(StateRowsOut + r, tl.where(act, sr, 0), mask=in_r)
    tl.store(SampleIndicesOut + r, tl.maximum(end_r - 1, 0).to(tl.int64), mask=in_r)
    tl.store(QueryStartLocOut + r + 1, end_r, mask=in_r)
    tl.store(QueryStartLocOut, 0)
    live_n = tl.minimum(tl.maximum(tl.load(LiveRows).to(tl.int32), 0), ROWS)
    tl.store(LiveCountsOut, total_toks)
    tl.store(LiveCountsOut + 1, live_n)

    t = tl.arange(0, BLOCK_T)
    in_t = t < TOKENS
    req_t = tl.full((BLOCK_T,), ROWS - 1, tl.int64)
    beg_t = tl.full((BLOCK_T,), 0, tl.int32)
    cur_beg = tl.full((), 0, tl.int32)
    for r_i in range(ROWS):
        l_i = tl.where(tl.load(Active + r_i) != 0, 1, 0).to(tl.int32)
        cur_end = cur_beg + l_i
        hit = (t >= cur_beg) & (t < cur_end)
        req_t = tl.where(hit, r_i, req_t)
        beg_t = tl.where(hit, cur_beg, beg_t)
        cur_beg = cur_end
    live = in_t & (t < total_toks)
    col_t = (t - beg_t).to(tl.int64)
    pos_r = tl.load(Positions + req_t, mask=live, other=0).to(tl.int64)
    tok_pos = tl.where(live, pos_r + col_t, -1)
    pend_r = tl.load(PendingTokens + req_t, mask=live, other=0).to(tl.int64)
    tl.store(RequestsOut + t, req_t, mask=in_t)
    tl.store(PositionsOut + t, tok_pos, mask=in_t)
    tl.store(TokenIdsOut + t, tl.where(live, pend_r, 0), mask=in_t)
    if HAS_STEERING:
        sc = tl.load(SteeringScales + req_t, mask=in_t, other=0.0)
        tl.store(SteeringOut + t, tl.where(tok_pos >= 0, sc, 0.0), mask=in_t)


@triton.jit
def _metadata_pack_kernel(
    Starts,
    Lengths,
    StateRows,
    Tokens,
    LiveRows,
    RotaryOffset,
    SteeringScales,
    TokenIdsOut,
    SampleIndicesOut,
    QueryStartLocOut,
    StateRowsOut,
    StartsOut,
    LengthsOut,
    RequestsOut,
    PositionsOut,
    LiveCountsOut,
    RotaryOut,
    SteeringOut,
    ROWS: tl.constexpr,
    WIDTH: tl.constexpr,
    TOKENS: tl.constexpr,
    SAMPLE_COLS: tl.constexpr,
    BLOCK_R: tl.constexpr,
    BLOCK_T: tl.constexpr,
    HAS_ROTARY: tl.constexpr,
    HAS_STEERING: tl.constexpr,
):
    """1-warp fused Metadata.pack() for decode/verify (0 B SM120 stack, 0 MEMCPY)."""
    r = tl.arange(0, BLOCK_R)
    in_r = r < ROWS
    len_r = tl.load(Lengths + r, mask=in_r, other=0).to(tl.int32)
    start_r = tl.load(Starts + r, mask=in_r, other=0).to(tl.int64)
    sr_r = tl.load(StateRows + r, mask=in_r, other=0).to(tl.int64)
    end_r = tl.cumsum(len_r, axis=0)
    beg_r = end_r - len_r
    total_toks = tl.sum(len_r, axis=0)

    tl.store(StartsOut + r, start_r, mask=in_r)
    tl.store(LengthsOut + r, len_r, mask=in_r)
    tl.store(StateRowsOut + r, tl.where(len_r > 0, sr_r, 0), mask=in_r)
    tl.store(QueryStartLocOut + r + 1, end_r, mask=in_r)
    tl.store(QueryStartLocOut, 0)
    live_n = tl.minimum(tl.maximum(tl.load(LiveRows).to(tl.int32), 0), ROWS)
    tl.store(LiveCountsOut, total_toks)
    tl.store(LiveCountsOut + 1, live_n)
    for c in tl.static_range(SAMPLE_COLS):
        s_idx = tl.minimum(tl.maximum(beg_r + c, 0), TOKENS - 1).to(tl.int64)
        tl.store(SampleIndicesOut + r * SAMPLE_COLS + c, s_idx, mask=in_r)

    t = tl.arange(0, BLOCK_T)
    in_t = t < TOKENS
    req_t = tl.full((BLOCK_T,), ROWS - 1, tl.int64)
    beg_t = tl.full((BLOCK_T,), 0, tl.int32)
    cur_beg = tl.full((), 0, tl.int32)
    for r_i in range(ROWS):
        l_i = tl.load(Lengths + r_i).to(tl.int32)
        cur_end = cur_beg + l_i
        hit = (t >= cur_beg) & (t < cur_end)
        req_t = tl.where(hit, r_i, req_t)
        beg_t = tl.where(hit, cur_beg, beg_t)
        cur_beg = cur_end
    live = in_t & (t < total_toks)
    col_t = (t - beg_t).to(tl.int64)
    st_t = tl.load(Starts + req_t, mask=live, other=0).to(tl.int64)
    pos_t = tl.where(live, st_t + col_t, -1)
    tok_idx = tl.minimum(tl.maximum(req_t * WIDTH + col_t, 0), ROWS * WIDTH - 1)
    tok_t = tl.where(live, tl.load(Tokens + tok_idx, mask=live, other=0).to(tl.int64), 0)
    tl.store(RequestsOut + t, req_t, mask=in_t)
    tl.store(PositionsOut + t, pos_t, mask=in_t)
    tl.store(TokenIdsOut + t, tok_t, mask=in_t)
    if HAS_ROTARY:
        rot_t = tl.load(RotaryOffset + req_t, mask=live, other=0).to(tl.int64)
        tl.store(RotaryOut + t, tl.where(pos_t >= 0, pos_t + rot_t, -1), mask=in_t)
    if HAS_STEERING:
        sc = tl.load(SteeringScales + req_t, mask=in_t, other=0.0)
        tl.store(SteeringOut + t, tl.where(pos_t >= 0, sc, 0.0), mask=in_t)


@triton.jit
def _verify_metadata_pack_kernel(
    Starts,
    RowSlotIds,
    ProposalActive,
    ProposalValid,
    QueryLimits,
    ReqStateRows,
    Tokens,
    LiveRows,
    RotaryOffset,
    SteeringScales,
    SafeOut,
    TokenIdsOut,
    SampleIndicesOut,
    QueryStartLocOut,
    StateRowsOut,
    StartsOut,
    LengthsOut,
    RequestsOut,
    PositionsOut,
    LiveCountsOut,
    RotaryOut,
    SteeringOut,
    STATE_STRIDE,
    ROWS: tl.constexpr,
    CAPACITY: tl.constexpr,
    WIDTH: tl.constexpr,
    TOKENS: tl.constexpr,
    SAMPLE_COLS: tl.constexpr,
    BLOCK_R: tl.constexpr,
    BLOCK_T: tl.constexpr,
    HAS_PROPOSAL_VALID: tl.constexpr,
    HAS_ROTARY: tl.constexpr,
    HAS_STEERING: tl.constexpr,
):
    """1-warp fused verify-prologue + Metadata.pack() (eliminates separate verify prologue launch)."""
    r = tl.arange(0, BLOCK_R)
    in_r = r < ROWS
    slot = tl.load(RowSlotIds + r, mask=in_r, other=0).to(tl.int64)
    safe = tl.minimum(tl.maximum(slot, 0), CAPACITY - 1)
    act = tl.load(ProposalActive + r, mask=in_r, other=0) != 0
    if HAS_PROPOSAL_VALID:
        act = act & (tl.load(ProposalValid + r, mask=in_r, other=0) != 0)
    qlen_i64 = tl.load(QueryLimits + r, mask=in_r, other=0).to(tl.int64)
    valid_len = (qlen_i64 > 0) & (qlen_i64 <= WIDTH)
    act = act & valid_len
    len_r = tl.where(in_r & act, qlen_i64, 0).to(tl.int32)
    sr_r = tl.load(ReqStateRows + safe * STATE_STRIDE, mask=in_r, other=0).to(tl.int64)
    start_r = tl.load(Starts + r, mask=in_r, other=0).to(tl.int64)
    total_toks = tl.sum(len_r, axis=0)
    if TOKENS < ROWS * WIDTH:
        fits_cap = total_toks <= TOKENS
        len_r = tl.where(fits_cap, len_r, 0).to(tl.int32)
        total_toks = tl.where(fits_cap, total_toks, 0).to(tl.int32)
    end_r = tl.cumsum(len_r, axis=0)
    beg_r = end_r - len_r

    tl.store(SafeOut + r, safe, mask=in_r)
    tl.store(StartsOut + r, start_r, mask=in_r)
    tl.store(LengthsOut + r, len_r, mask=in_r)
    tl.store(StateRowsOut + r, tl.where(len_r > 0, sr_r, 0), mask=in_r)
    tl.store(QueryStartLocOut + r + 1, end_r, mask=in_r)
    tl.store(QueryStartLocOut, 0)
    live_n = tl.minimum(tl.maximum(tl.load(LiveRows).to(tl.int32), 0), ROWS)
    tl.store(LiveCountsOut, total_toks)
    tl.store(LiveCountsOut + 1, live_n)
    for c in tl.static_range(SAMPLE_COLS):
        s_idx = tl.minimum(tl.maximum(beg_r + c, 0), TOKENS - 1).to(tl.int64)
        tl.store(SampleIndicesOut + r * SAMPLE_COLS + c, s_idx, mask=in_r)

    t = tl.arange(0, BLOCK_T)
    in_t = t < TOKENS
    req_t = tl.full((BLOCK_T,), ROWS - 1, tl.int64)
    beg_t = tl.full((BLOCK_T,), 0, tl.int32)
    cur_beg = tl.full((), 0, tl.int32)
    for r_i in range(ROWS):
        l_i = tl.sum(tl.where(r == r_i, len_r, 0), axis=0)
        cur_end = cur_beg + l_i
        hit = (t >= cur_beg) & (t < cur_end)
        req_t = tl.where(hit, r_i, req_t)
        beg_t = tl.where(hit, cur_beg, beg_t)
        cur_beg = cur_end
    live = in_t & (t < total_toks)
    col_t = (t - beg_t).to(tl.int64)
    st_t = tl.load(Starts + req_t, mask=live, other=0).to(tl.int64)
    pos_t = tl.where(live, st_t + col_t, -1)
    tok_idx = tl.minimum(tl.maximum(req_t * WIDTH + col_t, 0), ROWS * WIDTH - 1)
    tok_t = tl.where(live, tl.load(Tokens + tok_idx, mask=live, other=0).to(tl.int64), 0)
    tl.store(RequestsOut + t, req_t, mask=in_t)
    tl.store(PositionsOut + t, pos_t, mask=in_t)
    tl.store(TokenIdsOut + t, tok_t, mask=in_t)
    if HAS_ROTARY:
        rot_t = tl.load(RotaryOffset + req_t, mask=live, other=0).to(tl.int64)
        tl.store(RotaryOut + t, tl.where(pos_t >= 0, pos_t + rot_t, -1), mask=in_t)
    if HAS_STEERING:
        sc = tl.load(SteeringScales + req_t, mask=in_t, other=0.0)
        tl.store(SteeringOut + t, tl.where(pos_t >= 0, sc, 0.0), mask=in_t)


@triton.jit
def _metadata_pack_pages_kernel(
    SrcPages,
    RowIndices,
    ActiveMask,
    Requests,
    PackedPagesOut,
    TokenPagesOut,
    SRC_STRIDE,
    BLOCKS: tl.constexpr,
    ROWS: tl.constexpr,
    HAS_ROW_INDICES: tl.constexpr,
    HAS_ACTIVE_MASK: tl.constexpr,
    WRITE_TOKEN_PAGES: tl.constexpr,
    BLOCK_B: tl.constexpr = 256,
):
    """Coalesced gather of page_table + token_page_table (replaces copy_ + indexing, 0 B stack)."""
    col = tl.program_id(0) * BLOCK_B + tl.arange(0, BLOCK_B)
    in_b = col < BLOCKS
    pid_r = tl.program_id(1)
    if pid_r < ROWS:
        src_r = tl.load(RowIndices + pid_r).to(tl.int64) if HAS_ROW_INDICES else pid_r.to(tl.int64)
        act = (tl.load(ActiveMask + pid_r) != 0) if HAS_ACTIVE_MASK else True
        vals = tl.load(SrcPages + src_r * SRC_STRIDE + col, mask=in_b & act, other=-1).to(tl.int32)
        tl.store(PackedPagesOut + pid_r * BLOCKS + col, vals, mask=in_b)
    elif WRITE_TOKEN_PAGES:
        tok = pid_r - ROWS
        req = tl.load(Requests + tok).to(tl.int64)
        src_r = tl.load(RowIndices + req).to(tl.int64) if HAS_ROW_INDICES else req
        act = (tl.load(ActiveMask + req) != 0) if HAS_ACTIVE_MASK else True
        vals = tl.load(SrcPages + src_r * SRC_STRIDE + col, mask=in_b & act, other=-1).to(tl.int32)
        tl.store(TokenPagesOut + tok * BLOCKS + col, vals, mask=in_b)


@triton.jit
def _pack_engram_metadata_kernel(
    RowSlotIds,
    ProposalActive,
    Admitted,
    QueryLengths,
    ReqStateRows,
    Starts,
    Candidates,
    LiveRows,
    TokenIdsOut,
    QueryStartLocOut,
    StateRowsOut,
    StartsOut,
    LengthsOut,
    LiveCountsOut,
    STATE_STRIDE,
    ROWS: tl.constexpr,
    CAND_WIDTH: tl.constexpr,
    TOKENS: tl.constexpr,
    CAPACITY: tl.constexpr,
    BLOCK_R: tl.constexpr,
    BLOCK_T: tl.constexpr,
):
    """1-warp lightweight Engram metadata pack for post-validation early L1 publish (0 B stack)."""
    r = tl.arange(0, BLOCK_R)
    in_r = r < ROWS
    slot = tl.load(RowSlotIds + r, mask=in_r, other=0).to(tl.int64)
    safe = tl.minimum(tl.maximum(slot, 0), CAPACITY - 1)
    act = (
        in_r
        & (tl.load(ProposalActive + r, mask=in_r, other=0) != 0)
        & (tl.load(Admitted + r, mask=in_r, other=0) != 0)
    )
    qlen = tl.load(QueryLengths + r, mask=in_r, other=0).to(tl.int32)
    len_r = tl.where(act, qlen, 0).to(tl.int32)
    start_r = tl.load(Starts + r, mask=in_r, other=0).to(tl.int64)
    sr_r = tl.load(ReqStateRows + safe * STATE_STRIDE, mask=in_r, other=0).to(tl.int64)
    end_r = tl.cumsum(len_r, axis=0)
    total_toks = tl.sum(len_r, axis=0)

    tl.store(StartsOut + r, start_r, mask=in_r)
    tl.store(LengthsOut + r, len_r, mask=in_r)
    tl.store(StateRowsOut + r, tl.where(len_r > 0, sr_r, 0), mask=in_r)
    tl.store(QueryStartLocOut + r + 1, end_r, mask=in_r)
    tl.store(QueryStartLocOut, 0)
    live_n = tl.minimum(tl.maximum(tl.load(LiveRows).to(tl.int32), 0), ROWS)
    tl.store(LiveCountsOut, total_toks)
    tl.store(LiveCountsOut + 1, live_n)

    t = tl.arange(0, BLOCK_T)
    in_t = t < TOKENS
    req_t = tl.full((BLOCK_T,), ROWS - 1, tl.int64)
    beg_t = tl.full((BLOCK_T,), 0, tl.int32)
    cur_beg = tl.full((), 0, tl.int32)
    for r_i in range(ROWS):
        act_i = (tl.load(ProposalActive + r_i) != 0) & (tl.load(Admitted + r_i) != 0)
        l_i = tl.where(act_i, tl.load(QueryLengths + r_i).to(tl.int32), 0)
        cur_end = cur_beg + l_i
        hit = (t >= cur_beg) & (t < cur_end)
        req_t = tl.where(hit, r_i, req_t)
        beg_t = tl.where(hit, cur_beg, beg_t)
        cur_beg = cur_end
    live = in_t & (t < total_toks)
    col_t = (t - beg_t).to(tl.int64)
    c_in = live & (col_t < CAND_WIDTH)
    tok_idx = tl.minimum(tl.maximum(req_t * CAND_WIDTH + col_t, 0), ROWS * CAND_WIDTH - 1)
    tok_t = tl.where(c_in, tl.load(Candidates + tok_idx, mask=c_in, other=0).to(tl.int64), 0)
    tl.store(TokenIdsOut + t, tok_t, mask=in_t)


def pack_engram_metadata(
    row_slot_ids,
    proposal_active,
    admitted,
    query_lengths,
    request_state_rows,
    starts,
    candidates,
    live_rows,
    *,
    token_capacity: int,
    capacity: int,
    fuse_decode_prologue: bool = False,
):
    """Build lightweight Engram metadata (token_ids, query_start_loc, state_rows, starts, lengths, live_counts)."""
    rows, cand_width = candidates.shape
    device = candidates.device
    if (
        fuse_decode_prologue
        and device.type == "cuda"
        and 0 < rows <= 64
        and 0 < token_capacity <= 96
        and row_slot_ids.is_contiguous()
        and proposal_active.is_contiguous()
        and admitted.is_contiguous()
        and query_lengths.is_contiguous()
        and starts.is_contiguous()
        and candidates.is_contiguous()
        and live_rows.is_contiguous()
    ):
        token_ids = torch.empty((token_capacity,), dtype=torch.int64, device=device)
        qsl = torch.empty((rows + 1,), dtype=torch.int32, device=device)
        state_rows = torch.empty((rows,), dtype=torch.int64, device=device)
        starts_out = torch.empty((rows,), dtype=torch.int64, device=device)
        lengths_out = torch.empty((rows,), dtype=torch.int32, device=device)
        live_counts = torch.empty((2,), dtype=torch.int32, device=device)
        torch.library.wrap_triton(_pack_engram_metadata_kernel)[(1,)](
            row_slot_ids,
            proposal_active,
            admitted,
            query_lengths,
            request_state_rows,
            starts,
            candidates,
            live_rows,
            token_ids,
            qsl,
            state_rows,
            starts_out,
            lengths_out,
            live_counts,
            request_state_rows.stride(0),
            ROWS=rows,
            CAND_WIDTH=cand_width,
            TOKENS=token_capacity,
            CAPACITY=capacity,
            BLOCK_R=max(16, triton.next_power_of_2(rows)),
            BLOCK_T=max(16, triton.next_power_of_2(token_capacity)),
            num_warps=1,
        )
        return EngramMetadata(
            token_ids=token_ids,
            query_start_loc=qsl,
            state_rows=state_rows,
            starts=starts_out,
            lengths=lengths_out,
            live_counts=live_counts,
        )
    safe = row_slot_ids.long().clamp(0, capacity - 1)
    lengths = torch.where(proposal_active & admitted, query_lengths, 0).to(torch.int32)
    ends = lengths.cumsum(0, dtype=torch.int32)
    begins = ends - lengths
    offsets = torch.arange(token_capacity, device=device)
    request = (offsets[:, None] >= ends[None, :]).sum(1).clamp(max=rows - 1)
    column = offsets - begins[request]
    live = offsets < ends[-1]
    c_in = live & (column < cand_width)
    indices = (request * cand_width + column).clamp(0, candidates.numel() - 1)
    token_ids = torch.where(c_in, candidates.reshape(-1)[indices], 0).to(torch.int64)
    qsl = torch.cat((torch.zeros(1, dtype=torch.int32, device=device), ends))
    state_rows = torch.where(lengths > 0, request_state_rows[safe, 0], 0).to(torch.int64)
    live_counts = torch.cat((ends[-1:], live_rows.clamp(0, rows).reshape(1).to(torch.int32)))
    return EngramMetadata(
        token_ids=token_ids,
        query_start_loc=qsl,
        state_rows=state_rows,
        starts=starts.to(torch.int64),
        lengths=lengths,
        live_counts=live_counts,
    )


def rotary_offset_region(pool):
    """Continuation region holding each row's rotary offset, or None for token indices."""
    declared = getattr(getattr(pool, "layout", None), "rotary_region", None)
    if declared is None:
        return None
    return getattr(pool, "reserved_region", pool.region)(declared)


def gather_rotary_offset(region, state_rows):
    """Read each request's rotary offset from its continuation row."""
    offset = region.new_empty((state_rows.numel(), 1))
    return gather_rows(region, state_rows, offset).view(-1)


def rotary_positions(metadata):
    """Per-token rotary positions in one column per declared axis, or token indices."""
    positions = getattr(metadata, "rotary_positions", None)
    return metadata.positions if positions is None else positions


def row_rotary_offsets(metadata):
    """Each row's rotary offset in the decode metadata of a `RotaryBatch`, or None."""
    positions = getattr(metadata, "rotary_positions", None)
    if positions is None:
        return None
    first = metadata.query_start_loc[:-1].long().clamp(max=metadata.positions.numel() - 1)
    return torch.where(metadata.lengths > 0, positions[first, 0] - metadata.starts, 0)


@dataclass(frozen=True)
class BatchInputs:
    request_state_rows: torch.Tensor
    row_slot_ids: torch.Tensor
    row_generations: torch.Tensor
    live_rows: torch.Tensor
    query_lengths: torch.Tensor
    token_ids: torch.Tensor
    page_tables: torch.Tensor
    sample_enabled: torch.Tensor
    prefill_row: torch.Tensor | None = field(default=None, kw_only=True)
    steering_scales: torch.Tensor | None = field(default=None, kw_only=True)

    @classmethod
    def allocate(cls, tokens, blocks, device, *, capacity, steering=False, mixed=False, persistent=False):
        # Recipes whose graph inputs survive the preparation transient pool into
        # capture and serving back their uploads with persistent storage.
        if persistent:
            from ignition.preparation.persistent import persistent_zeros

            def zeros(shape, dtype=torch.int32):
                return persistent_zeros(shape, dtype, device)
        else:
            def zeros(shape, dtype=torch.int32):
                return torch.zeros(shape, dtype=dtype, device=device)

        return cls(
            zeros((capacity, 8), torch.int64),
            zeros(capacity).fill_(-1),
            zeros(capacity, torch.int64),
            zeros(1),
            zeros(capacity),
            zeros(tokens, torch.int64),
            zeros((capacity, blocks)).fill_(-1),
            zeros(capacity),
            prefill_row=zeros(1).fill_(-1) if mixed else None,
            steering_scales=zeros(capacity, torch.float32) if steering else None,
        )

    def buffers(self):
        return {
            name: getattr(self, name)
            for name in self.__dataclass_fields__
            if getattr(self, name) is not None
        }


@dataclass(frozen=True)
class RotaryBatchInputs(BatchInputs):
    """Uploads of a three-axis frontend: per-axis prompt positions for each prefill token."""

    prefill_positions: torch.Tensor

    @classmethod
    def allocate(cls, tokens, blocks, device, *, capacity, steering=False, mixed=False, persistent=False):
        inputs = BatchInputs.allocate(
            tokens, blocks, device, capacity=capacity, steering=steering, mixed=mixed, persistent=persistent
        )
        if persistent:
            from ignition.preparation.persistent import persistent_zeros

            positions = persistent_zeros((tokens, 3), torch.int64, device)
        else:
            positions = torch.zeros((tokens, 3), dtype=torch.int64, device=device)
        return cls(**inputs.buffers(), prefill_positions=positions)

    def buffers(self):
        """Upload buffers in graph input order: prompt positions follow the token ids."""
        buffers = {}
        for name, value in super().buffers().items():
            if name != "prefill_positions":
                buffers[name] = value
            if name == "token_ids":
                buffers["prefill_positions"] = self.prefill_positions
        return buffers


@dataclass(frozen=True)
class Metadata:
    token_ids: torch.Tensor
    sample_indices: torch.Tensor
    query_start_loc: torch.Tensor
    state_rows: torch.Tensor
    starts: torch.Tensor
    lengths: torch.Tensor
    requests: torch.Tensor
    positions: torch.Tensor
    page_table: torch.Tensor
    token_page_table: torch.Tensor
    live_counts: torch.Tensor
    max_query_tokens: int
    rotary_positions: torch.Tensor | None = None
    steering_scale: torch.Tensor | None = field(default=None, kw_only=True)
    mixed_prompt_row: torch.Tensor | None = None
    mixed_decode_width: int | None = None

    @classmethod
    def allocate(
        cls,
        tokens,
        rows,
        blocks,
        device,
        *,
        samples=None,
        buffers=None,
        max_query_tokens=None,
        mixed_decode_width=None,
        steering=False,
    ):
        query_capacity = (tokens + rows - 1) // rows if max_query_tokens is None else max_query_tokens
        if type(query_capacity) is not int or query_capacity < 1:
            raise ValueError("per-request query capacity must be a positive integer")
        if mixed_decode_width is not None and (type(mixed_decode_width) is not int or mixed_decode_width < 1):
            raise ValueError("mixed decode width must be a positive integer")

        def zeros(shape, dtype=torch.int32):
            return torch.zeros(shape, dtype=dtype, device=device) if buffers is None else buffers.zeros(shape, dtype)

        pages = zeros((rows, blocks)).fill_(-1)
        per_token = pages.expand(tokens, -1) if rows == 1 else zeros((tokens, blocks)).fill_(-1)
        return cls(
            zeros(tokens, torch.int64),
            zeros(rows if samples is None else samples, torch.int64),
            zeros(rows + 1),
            zeros(rows, torch.int64),
            zeros(rows, torch.int64),
            zeros(rows),
            zeros(tokens, torch.int64),
            zeros(tokens, torch.int64).fill_(-1),
            pages,
            per_token,
            zeros(2),
            query_capacity,
            steering_scale=zeros((tokens, 1), torch.float32) if steering else None,
            mixed_prompt_row=zeros((), torch.int64) if mixed_decode_width is not None else None,
            mixed_decode_width=mixed_decode_width,
        )

    def set(self, starts, lengths, state_rows, pages, tokens, live_rows, *, steering_scales=None):
        rows, width = tokens.shape
        offsets = torch.arange(self.token_ids.numel(), device=tokens.device)
        ends = lengths.cumsum(0)
        begins = ends - lengths
        request = (offsets[:, None] >= ends[None, :]).sum(1).clamp(max=rows - 1)
        column = offsets - begins[request]
        live = offsets < ends[-1]
        self.query_start_loc[0].zero_()
        self.query_start_loc[1:].copy_(ends)
        self.lengths.copy_(lengths)
        self.starts.copy_(starts)
        self.state_rows.copy_(torch.where(lengths > 0, state_rows, 0))
        self.page_table.copy_(pages)
        if rows > 1:
            self.token_page_table.copy_(pages[request])
        self.live_counts[0:1].copy_(ends[-1:])
        self.live_counts[1:].copy_(live_rows.clamp(0, rows))
        self.requests.copy_(request)
        self.positions.copy_(torch.where(live, starts[request] + column, -1))
        indices = (request * width + column).clamp(0, tokens.numel() - 1)
        self.token_ids.copy_(torch.where(live, tokens.reshape(-1)[indices], 0))
        columns = torch.arange(self.sample_indices.numel() // rows, device=tokens.device)
        self.sample_indices.copy_(
            (begins[:, None] + columns).clamp(0, self.token_ids.numel() - 1).reshape(-1)
        )
        if self.steering_scale is not None:
            if steering_scales is None:
                raise ValueError("steering metadata requires submission-row steering scales")
            self.steering_scale.copy_(
                gather_token_steering_scale(steering_scales, request, self.positions >= 0)
            )

    @classmethod
    def pack(
        cls,
        starts,
        lengths,
        state_rows,
        pages,
        tokens,
        live_rows,
        *,
        token_capacity,
        sample_count=None,
        max_query_tokens=None,
        rotary_offset=None,
        steering_scales=None,
        page_row_indices=None,
        fuse_decode_prologue: bool = False,
    ):
        """Return packed metadata with forward-local destinations."""
        rows, width = tokens.shape
        if rows < 1 or width < 1 or type(token_capacity) is not int or token_capacity < 1:
            raise ValueError("packed metadata requires positive row, token, and input capacities")
        if rotary_offset is not None and tuple(rotary_offset.shape) != (rows,):
            raise ValueError("packed rotary offsets require one value per row")
        sample_count = rows if sample_count is None else sample_count
        if type(sample_count) is not int or sample_count < 0 or sample_count % rows:
            raise ValueError("packed sample capacity must contain an equal number of columns per row")
        query_capacity = (
            (token_capacity + rows - 1) // rows if max_query_tokens is None else max_query_tokens
        )
        if type(query_capacity) is not int or query_capacity < 1:
            raise ValueError("per-request query capacity must be a positive integer")
        if (
            page_row_indices is None
            and tokens.is_cuda
            and rows <= 64
            and starts.dtype == torch.int64
            and state_rows.dtype == torch.int64
            and pages.dtype == torch.int32
            and tokens.dtype == torch.int64
            and lengths.dtype in (torch.int32, torch.int64)
            and live_rows.dtype in (torch.int32, torch.int64)
            and (rotary_offset is None or rotary_offset.dtype == torch.int64)
        ):
            from hyperflare_recipes.components.sm103_inkling2_seams_kernel import loaded_if_ready

            seams = loaded_if_ready(tokens.device)
            if seams is not None:
                device = tokens.device
                blocks = int(pages.shape[1])
                out_token_ids = torch.empty((token_capacity,), dtype=torch.int64, device=device)
                out_sample_indices = torch.empty((sample_count,), dtype=torch.int64, device=device)
                out_query_start_loc = torch.empty((rows + 1,), dtype=torch.int32, device=device)
                out_state_rows = torch.empty((rows,), dtype=torch.int64, device=device)
                out_starts = torch.empty((rows,), dtype=torch.int64, device=device)
                out_lengths = torch.empty((rows,), dtype=torch.int32, device=device)
                out_requests = torch.empty((token_capacity,), dtype=torch.int64, device=device)
                out_positions = torch.empty((token_capacity,), dtype=torch.int64, device=device)
                out_page_table = torch.empty((rows, blocks), dtype=torch.int32, device=device)
                out_token_page_table = (
                    None if rows == 1 else torch.empty((token_capacity, blocks), dtype=torch.int32, device=device)
                )
                out_live_counts = torch.empty((2,), dtype=torch.int32, device=device)
                out_rotary_positions = (
                    None if rotary_offset is None else torch.empty((token_capacity, 1), dtype=torch.int64, device=device)
                )
                seams.launch_fused_metadata_pack_pdl(
                    starts.contiguous(),
                    lengths.contiguous(),
                    state_rows.contiguous(),
                    pages if pages.stride(1) == 1 else pages.contiguous(),
                    tokens.contiguous(),
                    live_rows.contiguous(),
                    None if rotary_offset is None else rotary_offset.contiguous(),
                    out_token_ids,
                    out_sample_indices,
                    out_query_start_loc,
                    out_state_rows,
                    out_starts,
                    out_lengths,
                    out_requests,
                    out_positions,
                    out_page_table,
                    out_token_page_table,
                    out_live_counts,
                    out_rotary_positions,
                )
                packed = cls(
                    out_token_ids,
                    out_sample_indices,
                    out_query_start_loc,
                    out_state_rows,
                    out_starts,
                    out_lengths,
                    out_requests,
                    out_positions,
                    out_page_table,
                    out_page_table.expand(token_capacity, -1) if rows == 1 else out_token_page_table,
                    out_live_counts,
                    query_capacity,
                    rotary_positions=out_rotary_positions,
                )
                return cls._with_steering_scale(packed, steering_scales)
        device = tokens.device
        sample_cols = sample_count // rows
        can_fuse = bool(
            fuse_decode_prologue
            and device.type == "cuda"
            and 0 < rows <= 64
            and 0 < token_capacity <= 96
            and 0 < sample_cols <= 16
            and starts.is_contiguous()
            and lengths.is_contiguous()
            and state_rows.is_contiguous()
            and tokens.is_contiguous()
            and live_rows.is_contiguous()
            and pages.stride(1) == 1
            and (page_row_indices is None or page_row_indices.is_contiguous())
            and (rotary_offset is None or rotary_offset.is_contiguous())
            and (
                steering_scales is None
                or (
                    steering_scales.ndim == 1
                    and steering_scales.dtype == torch.float32
                    and steering_scales.shape[0] >= rows
                    and steering_scales.is_contiguous()
                )
            )
        )
        if can_fuse:
            token_ids = torch.empty((token_capacity,), dtype=torch.int64, device=device)
            sample_indices = torch.empty((sample_count,), dtype=torch.int64, device=device)
            query_start_loc = torch.empty((rows + 1,), dtype=torch.int32, device=device)
            state_rows_out = torch.empty((rows,), dtype=torch.int64, device=device)
            starts_out = torch.empty((rows,), dtype=torch.int64, device=device)
            lengths_out = torch.empty((rows,), dtype=torch.int32, device=device)
            request = torch.empty((token_capacity,), dtype=torch.int64, device=device)
            token_positions = torch.empty((token_capacity,), dtype=torch.int64, device=device)
            live_counts = torch.empty((2,), dtype=torch.int32, device=device)
            rotary_out = (
                torch.empty((token_capacity, 1), dtype=torch.int64, device=device)
                if rotary_offset is not None
                else token_positions
            )
            steering_out = (
                torch.empty((token_capacity, 1), dtype=torch.float32, device=device)
                if steering_scales is not None
                else token_positions
            )
            torch.library.wrap_triton(_metadata_pack_kernel)[(1,)](
                starts,
                lengths,
                state_rows,
                tokens,
                live_rows,
                starts if rotary_offset is None else rotary_offset,
                starts if steering_scales is None else steering_scales,
                token_ids,
                sample_indices,
                query_start_loc,
                state_rows_out,
                starts_out,
                lengths_out,
                request,
                token_positions,
                live_counts,
                rotary_out,
                steering_out,
                ROWS=rows,
                WIDTH=width,
                TOKENS=token_capacity,
                SAMPLE_COLS=sample_cols,
                BLOCK_R=max(16, triton.next_power_of_2(rows)),
                BLOCK_T=max(16, triton.next_power_of_2(token_capacity)),
                HAS_ROTARY=rotary_offset is not None,
                HAS_STEERING=steering_scales is not None,
                num_warps=1,
            )
            packed_pages, token_pages = cls._pack_pages_fused(
                pages, page_row_indices, request, rows, token_capacity
            )
            return cls(
                token_ids,
                sample_indices,
                query_start_loc,
                state_rows_out,
                starts_out,
                lengths_out,
                request,
                token_positions,
                packed_pages,
                token_pages,
                live_counts,
                query_capacity,
                rotary_positions=rotary_out if rotary_offset is not None else None,
                steering_scale=steering_out if steering_scales is not None else None,
            )
        if page_row_indices is not None:
            pages = pages[page_row_indices]
        offsets = torch.arange(token_capacity, device=tokens.device)
        ends = lengths.cumsum(0)
        begins = ends - lengths
        request = (offsets[:, None] >= ends[None, :]).sum(1).clamp(max=rows - 1)
        column = offsets - begins[request]
        live = offsets < ends[-1]
        indices = (request * width + column).clamp(0, tokens.numel() - 1)
        columns = torch.arange(sample_count // rows, device=tokens.device)
        packed_pages = pages.to(dtype=torch.int32, copy=True)
        if rows == 1 and packed_pages.is_cuda:
            packed_pages = torch.ops.flare.snapshot(packed_pages)
        packed = cls(
            torch.where(live, tokens.reshape(-1)[indices], 0).to(torch.int64),
            (begins[:, None] + columns).clamp(0, token_capacity - 1).reshape(-1).to(torch.int64),
            torch.cat((torch.zeros(1, dtype=torch.int32, device=tokens.device), ends.to(torch.int32))),
            torch.where(lengths > 0, state_rows, 0).to(torch.int64),
            starts.to(dtype=torch.int64, copy=True),
            lengths.to(dtype=torch.int32, copy=True),
            request,
            torch.where(live, starts[request] + column, -1).to(torch.int64),
            packed_pages,
            packed_pages.expand(token_capacity, -1) if rows == 1 else packed_pages[request],
            torch.cat((ends[-1:].to(torch.int32), live_rows.clamp(0, rows).reshape(1).to(torch.int32))),
            query_capacity,
        )
        packed = cls._with_steering_scale(packed, steering_scales)
        if rotary_offset is None:
            return packed
        positions = packed.positions
        return replace(
            packed,
            rotary_positions=torch.where(positions >= 0, positions + rotary_offset[request], -1)[:, None],
        )

    @staticmethod
    def _pack_pages_fused(
        pages: torch.Tensor,
        page_row_indices: torch.Tensor | None,
        request: torch.Tensor,
        rows: int,
        token_capacity: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Gather per-row and per-token page tables for fused metadata packing."""
        device = pages.device
        blocks = pages.shape[1]
        packed_pages = torch.empty((rows, blocks), dtype=torch.int32, device=device)
        token_pages = (
            torch.empty((token_capacity, blocks), dtype=torch.int32, device=device) if rows > 1 else packed_pages
        )
        grid_rows = rows + (token_capacity if rows > 1 else 0)
        torch.library.wrap_triton(_metadata_pack_pages_kernel)[(triton.cdiv(blocks, 256), grid_rows)](
            pages,
            request if page_row_indices is None else page_row_indices,
            request,
            request,
            packed_pages,
            token_pages,
            pages.stride(0),
            BLOCKS=blocks,
            ROWS=rows,
            HAS_ROW_INDICES=page_row_indices is not None,
            HAS_ACTIVE_MASK=False,
            WRITE_TOKEN_PAGES=rows > 1,
            BLOCK_B=256,
            num_warps=4,
        )
        if rows == 1:
            packed_pages = torch.ops.flare.snapshot(packed_pages)
            token_pages = packed_pages.expand(token_capacity, -1)
        return packed_pages, token_pages

    @classmethod
    def pack_verify(
        cls,
        starts,
        row_slots,
        proposal_active,
        proposal_valid,
        query_limits,
        request_state_rows,
        capacity: int,
        pages,
        tokens,
        live_rows,
        *,
        token_capacity,
        sample_count=None,
        max_query_tokens=None,
        rotary_offset=None,
        steering_scales=None,
    ):
        """Fused verify-prologue and metadata packing in one single-warp Triton launch."""
        if tokens.ndim != 2:
            raise ValueError("packed tokens must be a 2D [rows, width] tensor")
        rows, width = tokens.shape
        if rows < 1 or width < 1 or type(token_capacity) is not int or token_capacity < 1:
            raise ValueError("packed metadata requires positive row, token, and input capacities")
        if type(capacity) is not int or capacity < 1:
            raise ValueError("packed verify request capacity must be a positive integer")
        if rotary_offset is not None and tuple(rotary_offset.shape) != (rows,):
            raise ValueError("packed rotary offsets require one value per row")
        sample_count = rows if sample_count is None else sample_count
        if type(sample_count) is not int or sample_count < 1 or sample_count % rows:
            raise ValueError("packed sample capacity must contain an equal positive number of columns per row")
        query_capacity = (
            (token_capacity + rows - 1) // rows if max_query_tokens is None else max_query_tokens
        )
        if type(query_capacity) is not int or query_capacity < 1:
            raise ValueError("per-request query capacity must be a positive integer")
        sample_cols = sample_count // rows
        if rows > 64 or token_capacity > 96 or sample_cols > 16:
            raise ValueError("Metadata.pack_verify supports rows <= 64, token_capacity <= 96, and sample_cols <= 16")
        if (
            starts.ndim != 1
            or starts.shape[0] < rows
            or row_slots.ndim != 1
            or row_slots.shape[0] < rows
            or proposal_active.ndim != 1
            or proposal_active.shape[0] < rows
            or query_limits.ndim != 1
            or query_limits.shape[0] < rows
            or (proposal_valid is not None and (proposal_valid.ndim != 1 or proposal_valid.shape[0] < rows))
            or live_rows.numel() < 1
        ):
            raise ValueError("packed verify row inputs must cover all rows")
        if pages.ndim != 2 or pages.shape[0] < capacity or pages.stride(1) != 1:
            raise ValueError("packed verify pages must be a 2D row-major tensor covering request capacity")
        if request_state_rows.ndim != 2 or request_state_rows.shape[0] < capacity or request_state_rows.shape[1] < 1:
            raise ValueError("packed verify request_state_rows must be a 2D tensor covering request capacity")
        if not (
            starts.is_contiguous()
            and row_slots.is_contiguous()
            and proposal_active.is_contiguous()
            and query_limits.is_contiguous()
            and tokens.is_contiguous()
            and live_rows.is_contiguous()
            and (proposal_valid is None or proposal_valid.is_contiguous())
            and (rotary_offset is None or rotary_offset.is_contiguous())
        ):
            raise ValueError("Metadata.pack_verify requires contiguous row and token inputs")
        if steering_scales is not None and (
            steering_scales.ndim != 1
            or steering_scales.dtype != torch.float32
            or steering_scales.shape[0] < rows
            or not steering_scales.is_contiguous()
        ):
            raise ValueError("steering_scales must be a contiguous 1D FP32 tensor covering all rows")
        device = tokens.device
        if device.type != "cuda":
            raise ValueError("Metadata.pack_verify requires CUDA tensors")
        required_tensors = (
            starts,
            row_slots,
            proposal_active,
            query_limits,
            request_state_rows,
            pages,
            live_rows,
        )
        optional_tensors = tuple(t for t in (proposal_valid, rotary_offset, steering_scales) if t is not None)
        if any(t.device != device for t in required_tensors + optional_tensors):
            raise ValueError("Metadata.pack_verify requires all tensor inputs on the same CUDA device")
        safe_out = torch.empty((rows,), dtype=torch.int64, device=device)
        token_ids = torch.empty((token_capacity,), dtype=torch.int64, device=device)
        sample_indices = torch.empty((sample_count,), dtype=torch.int64, device=device)
        query_start_loc = torch.empty((rows + 1,), dtype=torch.int32, device=device)
        state_rows_out = torch.empty((rows,), dtype=torch.int64, device=device)
        starts_out = torch.empty((rows,), dtype=torch.int64, device=device)
        lengths_out = torch.empty((rows,), dtype=torch.int32, device=device)
        request = torch.empty((token_capacity,), dtype=torch.int64, device=device)
        token_positions = torch.empty((token_capacity,), dtype=torch.int64, device=device)
        live_counts = torch.empty((2,), dtype=torch.int32, device=device)
        rotary_out = (
            torch.empty((token_capacity, 1), dtype=torch.int64, device=device)
            if rotary_offset is not None
            else token_positions
        )
        steering_out = (
            torch.empty((token_capacity, 1), dtype=torch.float32, device=device)
            if steering_scales is not None
            else token_positions
        )
        torch.library.wrap_triton(_verify_metadata_pack_kernel)[(1,)](
            starts,
            row_slots,
            proposal_active,
            proposal_active if proposal_valid is None else proposal_valid,
            query_limits,
            request_state_rows,
            tokens,
            live_rows,
            starts if rotary_offset is None else rotary_offset,
            starts if steering_scales is None else steering_scales,
            safe_out,
            token_ids,
            sample_indices,
            query_start_loc,
            state_rows_out,
            starts_out,
            lengths_out,
            request,
            token_positions,
            live_counts,
            rotary_out,
            steering_out,
            request_state_rows.stride(0),
            ROWS=rows,
            CAPACITY=capacity,
            WIDTH=width,
            TOKENS=token_capacity,
            SAMPLE_COLS=sample_cols,
            BLOCK_R=max(16, triton.next_power_of_2(rows)),
            BLOCK_T=max(16, triton.next_power_of_2(token_capacity)),
            HAS_PROPOSAL_VALID=proposal_valid is not None,
            HAS_ROTARY=rotary_offset is not None,
            HAS_STEERING=steering_scales is not None,
            num_warps=1,
        )
        packed_pages, token_pages = cls._pack_pages_fused(
            pages, safe_out, request, rows, token_capacity
        )
        return cls(
            token_ids,
            sample_indices,
            query_start_loc,
            state_rows_out,
            starts_out,
            lengths_out,
            request,
            token_positions,
            packed_pages,
            token_pages,
            live_counts,
            query_capacity,
            rotary_positions=rotary_out if rotary_offset is not None else None,
            steering_scale=steering_out if steering_scales is not None else None,
        )

    @staticmethod
    def _with_steering_scale(packed: "Metadata", steering_scales: torch.Tensor | None) -> "Metadata":
        if steering_scales is None:
            return packed
        return replace(
            packed,
            steering_scale=gather_token_steering_scale(steering_scales, packed.requests, packed.positions >= 0),
        )


class PreparedBatch:
    _has_steering: bool = False
    functional_validation: bool = False
    fuse_decode_prologue: bool = False

    def __init__(
        self,
        inputs,
        requests,
        metadata,
        *,
        mode,
        shard,
        pool,
        verification_width=1,
        target_token_capacity=None,
        validate_query_lengths=None,
        input_vocabulary=None,
        validate_prefill=None,
        page_tokens=PAGE_TOKENS,
        buffers=None,
        functional_validation: bool = False,
        fuse_decode_prologue: bool = False,
    ):
        self.inputs, self.requests, self.metadata, self.shard = inputs, requests, metadata, shard
        self.rows, self.tokens, self.mode = metadata.starts.numel(), metadata.token_ids.numel(), mode
        self.sample_count = metadata.sample_indices.numel()
        self.max_query_tokens = metadata.max_query_tokens
        self._has_steering = getattr(metadata, "steering_scale", None) is not None
        self.functional_validation = bool(functional_validation)
        self.fuse_decode_prologue = bool(fuse_decode_prologue)
        if mode not in ("prefill", "decode"):
            raise ValueError("Paged batch requires prefill or decode mode")
        if mode == "prefill" and self.rows != 1:
            if validate_prefill is not None:
                raise ValueError("Packed multi-request prefill does not support vision prefill validation")
            if self.sample_count != self.rows:
                raise ValueError("Packed multi-request prefill requires one sample index per request row")
        self.pool = pool
        self.page_tokens = page_tokens
        self.verification_width = verification_width
        if validate_query_lengths is None:
            self.validate_query_lengths = mode == "prefill" or verification_width > 1
        else:
            self.validate_query_lengths = bool(validate_query_lengths)
            if (mode == "prefill" or verification_width > 1) and not self.validate_query_lengths:
                raise ValueError("prefill and multi-token verification batches must validate query_lengths")
        self.target_token_capacity = (
            self.rows * self.verification_width
            if target_token_capacity is None
            else target_token_capacity
        )
        if not self.rows <= self.target_token_capacity <= self.rows * self.verification_width:
            raise ValueError("target token capacity must fit the request rows and verification width")
        self.input_vocabulary = requests.vocab_size if input_vocabulary is None else input_vocabulary
        self.validate_prefill = validate_prefill
        device, capacity = metadata.token_ids.device, requests.capacity

        def zeros(shape, dtype):
            return torch.zeros(shape, dtype=dtype, device=device) if buffers is None else buffers.zeros(shape, dtype)

        self.validation_input = zeros((1, max(8, 2 * capacity)), torch.bfloat16)
        self.validation_sum = zeros(self.validation_input.shape, torch.bfloat16)
        self.token_state = PreparedTokenState(
            requests,
            metadata.token_ids,
            metadata.query_start_loc,
            inputs.row_slot_ids[: self.rows],
            inputs.row_generations[: self.rows],
            inputs.live_rows,
            buffers=buffers,
        )
        self.token_state.prepare()
        self.token_state.functional()

    def functional(self, *, dynamic_inputs: bool = False):
        """Return validation and packed metadata as local forward values."""
        if self.metadata is not None:
            self.metadata = self.validation_input = self.validation_sum = None
        if dynamic_inputs:
            self.token_state.functional(dynamic_inputs=True)
            self.inputs = None
        return self

    def validate(self, inputs=None):
        b = self.inputs if inputs is None else inputs
        if b is None:
            raise ValueError("dynamic prepared batch requires runtime inputs")
        r = self.requests
        functional = bool(getattr(self, "functional_validation", False))
        device = r.generation.device

        def conj(value, term):
            return value & term if functional else value.__iand__(term)

        row_ids = torch.arange(self.rows, device=device)
        slot_ids = torch.arange(r.capacity, device=device)
        block_ids = torch.arange(b.page_tables.shape[1], device=device)
        slots = b.row_slot_ids[: self.rows].long()
        safe = slots.clamp(0, r.capacity - 1)
        submitted = row_ids < b.live_rows
        resident = submitted & (slots >= 0) & (slots < r.capacity)
        resident = conj(resident, b.row_generations[: self.rows] == r.generation[safe])
        duplicate = ((slots[:, None] == slots[None, :]) & resident[:, None] & resident[None, :]).sum(1) > 1
        lengths = (
            b.query_lengths[: self.rows]
            if self.validate_query_lengths
            else torch.ones_like(safe)
        )
        lengths_i64 = lengths.long()
        nonneg_lengths = lengths_i64.clamp_min(0)
        position = r.consumed_tokens[safe]
        end = position + lengths_i64
        capacity = (
            self.max_query_tokens
            if self.mode == "prefill" and self.rows > 1
            else (self.tokens if self.mode == "prefill" else self.verification_width)
        )
        live_rows_valid = (b.live_rows >= 0) & (b.live_rows <= self.rows)
        length_valid = (lengths_i64 > 0) & (lengths_i64 <= capacity)
        valid = ~duplicate & live_rows_valid & length_valid
        if self.mode == "decode":
            offered = torch.where(resident & (r.status[safe] == RUNNING) & length_valid, lengths_i64, 0)
            valid = conj(valid, offered.sum() <= self.target_token_capacity)
        elif self.rows > 1:
            source_lengths = torch.where(submitted, nonneg_lengths, 0)
            source_ends = source_lengths.cumsum(0)
            source_starts = source_ends - source_lengths
            framing_ok = (
                live_rows_valid
                & ~(submitted & (lengths_i64 < 0)).any()
                & (source_ends[-1] <= self.tokens)
            )
            valid = conj(valid, framing_ok)
        valid = conj(valid, (position >= 0) & (end <= b.page_tables.shape[1] * self.page_tokens))
        pages = b.page_tables[safe]
        valid = conj(
            valid,
            (
                ((pages >= 0) & (pages < self.pool.memory_capacity[1]))
                | (block_ids >= (end[:, None] + self.page_tokens - 1) // self.page_tokens)
            ).all(1),
        )
        state = b.request_state_rows[safe, 0]
        valid = conj(valid, (state > 0) & (state < self.pool.memory_capacity[0]))
        pending, tokens = r.pending_token[safe], b.token_ids[: self.tokens]
        if self.mode == "prefill":
            token_invalid = (tokens < 0) | (tokens >= self.input_vocabulary)
            if self.rows > 1:
                bad_prefix = torch.cat(
                    (torch.zeros(1, dtype=torch.int32, device=device), token_invalid.to(torch.int32).cumsum(0))
                )
                s_clamped = source_starts.clamp(0, self.tokens)
                e_clamped = source_ends.clamp(0, self.tokens)
                lane_invalid = bad_prefix[e_clamped] > bad_prefix[s_clamped]
                valid = conj(valid, (pending < 0) & ~lane_invalid)
            else:
                offsets = torch.arange(self.tokens, device=device)
                invalid = token_invalid & (offsets < nonneg_lengths[0])
                valid = conj(valid, (pending < 0) & ~invalid.any())
            if self.validate_prefill is not None:
                valid = conj(valid, self.validate_prefill(tokens, lengths))
        else:
            valid = conj(valid, (pending >= 0) & (pending < r.vocab_size))
        present = resident & (r.status[safe] == RUNNING)
        bad = present & ~valid
        bad_slots = ((slot_ids[:, None] == slots[None, :]) & bad[None, :]).any(1)
        present_slots = ((slot_ids[:, None] == slots[None, :]) & present[None, :]).any(1)
        if functional:
            padding = torch.zeros(max(8, 2 * r.capacity) - 2 * r.capacity, dtype=torch.bool, device=device)
            return torch.cat((bad_slots, present_slots, padding)).to(torch.bfloat16)[None], present_slots
        validation = torch.zeros((1, max(8, 2 * r.capacity)), dtype=torch.bfloat16, device=device)
        validation[0, : r.capacity].copy_(bad_slots)
        validation[0, r.capacity : 2 * r.capacity].copy_(present_slots)
        return validation, present_slots

    def _begin(self, totals, *, present, inputs=None):
        b = self.inputs if inputs is None else inputs
        if b is None:
            raise ValueError("dynamic prepared batch requires runtime inputs")
        r, t = self.requests, self.token_state
        device = r.generation.device
        fuse_pro = bool(getattr(self, "fuse_decode_prologue", False))
        can_fuse_status = bool(
            fuse_pro
            and device.type == "cuda"
            and 0 < r.capacity <= 64
            and totals.is_contiguous()
            and present.is_contiguous()
            and r.status.is_contiguous()
            and r.error_code.is_contiguous()
        )
        if can_fuse_status:
            torch.library.wrap_triton(_paged_batch_update_status_kernel)[(1,)](
                totals,
                present,
                r.status,
                r.error_code,
                CAP=r.capacity,
                BLOCK_CAP=max(16, triton.next_power_of_2(r.capacity)),
                WORLD_SIZE=self.shard.world_size,
                ERROR_CODE=ERROR,
                num_warps=1,
            )
        else:
            participants = totals[0, r.capacity : 2 * r.capacity]
            bad = present & (
                (totals[0, : r.capacity] > 0) | ((participants > 0) & (participants < self.shard.world_size))
            )
            r.status.copy_(torch.where(bad, ERROR, r.status))
            r.error_code.copy_(torch.where(bad, 32, r.error_code))
        if inputs is None:
            pending_tokens, positions, _, active = t.gather()
        else:
            pending_tokens, positions, _, active = t.gather(
                b.row_slot_ids[: self.rows],
                b.row_generations[: self.rows],
                b.live_rows,
            )
        steering_scales = getattr(b, "steering_scales", None)
        can_fuse_decode_meta = bool(
            fuse_pro
            and self.mode == "decode"
            and device.type == "cuda"
            and 0 < self.rows <= 64
            and 0 < self.tokens <= 96
            and active.is_contiguous()
            and b.row_slot_ids.is_contiguous()
            and pending_tokens.is_contiguous()
            and positions.is_contiguous()
            and b.live_rows.is_contiguous()
            and b.page_tables.stride(1) == 1
            and (
                not self._has_steering
                or (
                    steering_scales is not None
                    and steering_scales.ndim == 1
                    and steering_scales.shape[0] >= self.rows
                    and steering_scales.is_contiguous()
                )
            )
        )
        if can_fuse_decode_meta:
            blocks = b.page_tables.shape[1]
            token_ids = torch.empty((self.tokens,), dtype=torch.int64, device=device)
            sample_indices_rows = torch.empty((self.rows,), dtype=torch.int64, device=device)
            query_start_loc = torch.empty((self.rows + 1,), dtype=torch.int32, device=device)
            state_rows = torch.empty((self.rows,), dtype=torch.int64, device=device)
            lengths = torch.empty((self.rows,), dtype=torch.int32, device=device)
            request = torch.empty((self.tokens,), dtype=torch.int64, device=device)
            token_positions = torch.empty((self.tokens,), dtype=torch.int64, device=device)
            live_counts = torch.empty((2,), dtype=torch.int32, device=device)
            safe_slots = torch.empty((self.rows,), dtype=torch.int64, device=device)
            steering_out = (
                torch.empty((self.tokens, 1), dtype=torch.float32, device=device)
                if self._has_steering
                else token_positions
            )
            torch.library.wrap_triton(_paged_batch_begin_decode_meta_kernel)[(1,)](
                active,
                b.row_slot_ids,
                b.request_state_rows,
                pending_tokens,
                positions,
                b.live_rows,
                positions if not self._has_steering else steering_scales,
                token_ids,
                sample_indices_rows,
                query_start_loc,
                state_rows,
                lengths,
                request,
                token_positions,
                live_counts,
                steering_out,
                safe_slots,
                b.request_state_rows.stride(0),
                ROWS=self.rows,
                TOKENS=self.tokens,
                CAP=r.capacity,
                BLOCK_R=max(16, triton.next_power_of_2(self.rows)),
                BLOCK_T=max(16, triton.next_power_of_2(self.tokens)),
                HAS_STEERING=self._has_steering,
                num_warps=1,
            )
            pages = torch.empty((self.rows, blocks), dtype=torch.int32, device=device)
            token_pages = (
                torch.empty((self.tokens, blocks), dtype=torch.int32, device=device) if self.rows > 1 else pages
            )
            grid_rows = self.rows + (self.tokens if self.rows > 1 else 0)
            torch.library.wrap_triton(_metadata_pack_pages_kernel)[(triton.cdiv(blocks, 256), grid_rows)](
                b.page_tables,
                safe_slots,
                active,
                request,
                pages,
                token_pages,
                b.page_tables.stride(0),
                BLOCKS=blocks,
                ROWS=self.rows,
                HAS_ROW_INDICES=True,
                HAS_ACTIVE_MASK=True,
                WRITE_TOKEN_PAGES=self.rows > 1,
                BLOCK_B=256,
                num_warps=4,
            )
            if self.rows == 1:
                pages = torch.ops.flare.snapshot(pages)
                token_pages = pages.expand(self.tokens, -1)
            return Metadata(
                token_ids,
                sample_indices_rows.expand(self.sample_count),
                query_start_loc,
                state_rows,
                positions,
                lengths,
                request,
                token_positions,
                pages,
                token_pages,
                live_counts,
                self.max_query_tokens,
                steering_scale=steering_out if self._has_steering else None,
            ), None
        active = active.bool()
        slots = b.row_slot_ids[: self.rows].long().clamp(0, r.capacity - 1)
        raw_lengths = (
            b.query_lengths[: self.rows]
            if self.mode == "prefill"
            else torch.ones((self.rows,), dtype=torch.int32, device=device)
        )
        lengths = torch.where(active, raw_lengths, 0)
        ends = lengths.cumsum(0, dtype=torch.int32)
        starts = ends - lengths
        offsets = torch.arange(self.tokens, device=device)
        request = (offsets[:, None] >= ends[None, :]).sum(1).clamp(max=self.rows - 1)
        live = offsets < ends[-1]
        pages = torch.where(active[:, None], b.page_tables[slots], -1)
        if self.rows == 1 and pages.is_cuda:
            pages = torch.ops.flare.snapshot(pages)
        within = offsets - starts[request]
        source_offsets = None
        if self.mode == "prefill":
            if self.rows > 1:
                row_ids = torch.arange(self.rows, device=device)
                source_lengths = torch.where(row_ids < b.live_rows, raw_lengths.long().clamp_min(0), 0)
                source_starts = source_lengths.cumsum(0) - source_lengths
                source_offsets = (source_starts[request] + within).clamp(0, self.tokens - 1)
                tokens = b.token_ids[source_offsets]
            else:
                tokens = b.token_ids[: self.tokens]
        else:
            tokens = pending_tokens[request]
        token_positions = torch.where(live, positions[request] + within, -1)
        if self._has_steering:
            if steering_scales is None:
                raise ValueError("steering metadata requires submission-row steering scales")
            steering_scale = gather_token_steering_scale(steering_scales, request, token_positions >= 0)
        else:
            steering_scale = None
        metadata = Metadata(
            torch.where(live, tokens, 0),
            (ends - 1).clamp(0, self.tokens - 1).to(torch.int64).expand(self.sample_count),
            torch.cat((torch.zeros(1, dtype=torch.int32, device=ends.device), ends)),
            torch.where(active, b.request_state_rows[slots, 0], 0),
            positions,
            lengths,
            request,
            token_positions,
            pages,
            pages.expand(self.tokens, -1) if self.rows == 1 else pages[request],
            torch.cat((ends[-1:], b.live_rows.clamp(0, self.rows))),
            self.max_query_tokens,
            steering_scale=steering_scale,
        )
        return metadata, source_offsets

    def begin(self, totals, *, present, inputs=None):
        return self._begin(totals, present=present, inputs=inputs)[0]

    def finish(self, metadata, *, inputs=None):
        if inputs is None:
            self.token_state.consume(metadata.token_ids, metadata.query_start_loc)
        else:
            self.token_state.consume(
                metadata.token_ids,
                metadata.query_start_loc,
                row_slot_ids=inputs.row_slot_ids[: self.rows],
                row_generations=inputs.row_generations[: self.rows],
                live_rows=inputs.live_rows,
            )


class RotaryBatch(PreparedBatch):
    """Packed metadata for a pool whose layout declares a rotary offset region."""

    def __init__(self, inputs, requests, metadata, *, pool, **options):
        super().__init__(inputs, requests, metadata, pool=pool, **options)
        self.rotary_offset = rotary_offset_region(pool)
        if (
            self.rotary_offset is None
            or self.rotary_offset.shape[1:] != (1,)
            or self.rotary_offset.dtype != torch.int64
        ):
            raise ValueError("three-axis batches require one int64 rotary offset per continuation row")
        if self.mode == "prefill" and not isinstance(inputs, RotaryBatchInputs):
            raise ValueError("three-axis prefill requires uploaded prompt positions")

    def begin(self, totals, *, present, inputs=None):
        b = self.inputs if inputs is None else inputs
        if b is None:
            raise ValueError("dynamic rotary batch requires runtime inputs")
        metadata, source_offsets = self._begin(totals, present=present, inputs=inputs)
        if self.mode == "prefill":
            live = torch.arange(self.tokens, device=metadata.positions.device) < metadata.live_counts[0]
            uploaded = (
                b.prefill_positions[: self.tokens]
                if source_offsets is None
                else b.prefill_positions[source_offsets]
            )
            rope = torch.where(live[:, None], uploaded, -1)
        else:
            offset = gather_rotary_offset(self.rotary_offset, metadata.state_rows)
            logical = metadata.positions
            rope = torch.where(logical >= 0, logical + offset[metadata.requests], -1)[:, None]
        return replace(metadata, rotary_positions=rope)

    def finish(self, metadata, *, inputs=None):
        if self.mode == "prefill":
            self.commit_rotary(metadata)
        super().finish(metadata, inputs=inputs)

    def commit_rotary(self, metadata):
        """Continue each request's rotary positions past the prompt's largest axis."""
        if metadata.rotary_positions is None:
            raise ValueError("committing rotary offsets requires per-axis prompt positions")
        offsets = torch.arange(metadata.token_ids.numel(), device=metadata.starts.device)
        live = offsets < metadata.live_counts[0]
        if metadata.starts.numel() == 1:
            maximum = torch.where(live[:, None], metadata.rotary_positions, -1).max()
        else:
            row_max = torch.where(live[:, None], metadata.rotary_positions, -1).amax(dim=1)
            row_ids = torch.arange(metadata.starts.numel(), device=metadata.starts.device)
            maximum = torch.where(
                live[:, None] & (metadata.requests[:, None] == row_ids[None, :]),
                row_max[:, None],
                -1,
            ).amax(dim=0)
        previous = gather_rotary_offset(self.rotary_offset, metadata.state_rows)
        endpoint = metadata.starts + metadata.lengths
        delta = torch.maximum(metadata.starts + previous, maximum + 1) - endpoint
        scatter_rows(
            delta[:, None],
            metadata.state_rows,
            self.rotary_offset,
            metadata.lengths > 0,
            memory_capacity=self.pool.memory_capacity,
        )


def prepare_batch(inputs, requests, metadata, *, pool, **options):
    """The batch for ``pool``: a `RotaryBatch` when its layout declares a rotary offset region."""
    batch = RotaryBatch if rotary_offset_region(pool) is not None else PreparedBatch
    return batch(inputs, requests, metadata, pool=pool, **options)
