# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""NemoChonk prefill, decode, and single-layer MTP speculative execution graphs.

Maps Helios ``BatchInputs`` and ``PreparedBatch`` metadata onto NemoChonk's
caller-owned ``StepMetadata`` buffers, runs ``PreparedNemoChonkDecoder`` and
``PreparedNemoChonkMtp``, and commits accepted Gated DeltaProduct (GDP)
recurrent and convolution states after speculative verification.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from hyperflare_recipes.components.gdp_sm103 import PreparedGdpStateAdvance
from hyperflare_recipes.components.linear import UnquantizedProjection
from hyperflare_recipes.components.paged_batch import Metadata, PreparedBatch
from hyperflare_recipes.components.speculation import (
    DRAFT_RNG_DOMAIN,
    PreparedSpeculativeCommit,
    SpeculativeRngState,
)
from hyperflare_recipes.components.vocabulary_logprobs import PreparedVocabularyParallelLogprobs
from hyperflare_recipes.components.vocabulary_sampling import (
    NORM_STATS_WORDS,
    PreparedVocabularyBlockVerification,
    PreparedVocabularySoftmax,
)
from ignition.components.sampling import ERROR, RUNNING, PreparedSampling
from ignition.components.state import gather_rows, save_hidden
from ignition.preparation.triton import launch_triton, prepare_triton
from triton.language.extra.cuda import libdevice

try:
    from ignition.components.grammar_delivery import (
        publish_single_token_grammar_proposals as _publish_single_token_grammar_proposals,
    )
except ModuleNotFoundError:
    _publish_single_token_grammar_proposals = None

from .config import PAGE_TOKENS
from .decoder import DecoderScratch, PreparedNemoChonkDecoder, StepMetadata
from .linear_dispatch import PreparedMxfp8DraftHead, run_bf16_linear_into
from .mtp import MtpScratch, PreparedNemoChonkMtp
from .pool import ContinuationPool
from .weights import ModelWeights

_COMMIT_BLOCK_BYTES = 4096
_MAX_GRID_Y = 65_535
_PAGE_COPY_BLOCK = 256
_HIDDEN_PACK_BLOCK = 1024
_INVALID_INPUT_ERROR_CODE = 32


@triton.jit
def _nemochonk_round_begin_kernel(
    RowSlots,
    RowGenerations,
    QueryLengths,
    LiveRows,
    ReqGeneration,
    ReqStatus,
    ReqErrorCode,
    ConsumedTokens,
    PendingToken,
    ReqSeed,
    DraftOffset,
    DraftGeneration,
    PageTables,
    DraftTables,
    StateRows,
    MemCap,
    TargetBlockTable,
    DraftBlockTable,
    OutActive,
    OutBefore,
    OutPending,
    OutBaseOffset,
    OutSeed,
    OutGatherRow,
    CAPACITY: tl.constexpr,
    BATCH: tl.constexpr,
    WIDTH: tl.constexpr,
    BLOCKS: tl.constexpr,
    PAGE_TOKENS_C: tl.constexpr,
    VOCAB: tl.constexpr,
    RUNNING_CODE: tl.constexpr,
    ERROR_CODE: tl.constexpr,
    INVALID_ERR: tl.constexpr,
    RNG_DOMAIN: tl.constexpr,
    BLOCK_P: tl.constexpr,
    VERIFY_MULTI_STATE: tl.constexpr = True,
):
    """Validate one speculative round row, record input errors, and copy active page prefixes."""
    r = tl.program_id(0).to(tl.int64)
    live_rows = tl.load(LiveRows).to(tl.int64)
    live_valid = (live_rows >= 0) & (live_rows <= BATCH)

    slot = tl.load(RowSlots + r).to(tl.int64)
    safe = tl.minimum(tl.maximum(slot, 0), CAPACITY - 1)
    submitted = (r < live_rows) & (slot >= 0) & (slot < CAPACITY)
    req_gen = tl.load(ReqGeneration + safe).to(tl.int64)
    resident = submitted & (tl.load(RowGenerations + r).to(tl.int64) == req_gen)
    present = resident & (tl.load(ReqStatus + safe).to(tl.int32) == RUNNING_CODE)

    dup_count = tl.full([], 0, tl.int32)
    for r2 in tl.static_range(BATCH):
        slot2 = tl.load(RowSlots + r2).to(tl.int64)
        safe2 = tl.minimum(tl.maximum(slot2, 0), CAPACITY - 1)
        sub2 = (r2 < live_rows) & (slot2 >= 0) & (slot2 < CAPACITY)
        res2 = sub2 & (tl.load(RowGenerations + r2).to(tl.int64) == tl.load(ReqGeneration + safe2).to(tl.int64))
        dup_count += (res2 & (slot2 == slot)).to(tl.int32)
    dup_slot = dup_count > 1

    limit = tl.load(QueryLengths + r).to(tl.int64)
    consumed = tl.load(ConsumedTokens + safe).to(tl.int64)
    pending = tl.load(PendingToken + safe).to(tl.int64)
    end = consumed + limit
    max_tokens = BLOCKS * PAGE_TOKENS_C
    max_states = tl.load(MemCap + 0).to(tl.int64)
    max_pages = tl.load(MemCap + 1).to(tl.int64)

    valid = (
        (~dup_slot)
        & live_valid
        & (limit >= 1)
        & (limit <= WIDTH)
        & (consumed >= 1)
        & (end <= max_tokens)
        & (pending >= 0)
        & (pending < VOCAB)
    )

    req_pages = tl.where(
        (consumed >= 1) & (limit >= 1) & (end <= max_tokens),
        (end + PAGE_TOKENS_C - 1) // PAGE_TOKENS_C,
        0,
    )
    draft_end = tl.maximum(end - 1, 0)
    draft_req_pages = tl.where(
        (consumed >= 1) & (limit >= 1) & (end <= max_tokens),
        (draft_end + PAGE_TOKENS_C - 1) // PAGE_TOKENS_C,
        0,
    )
    copy_pages = tl.maximum(req_pages, draft_req_pages)

    page_bad = tl.full([], 0, tl.int32)
    if present & (copy_pages > 0):
        offs_base = tl.arange(0, BLOCK_P)
        for p_start in range(0, copy_pages, BLOCK_P):
            p = p_start + offs_base
            in_kv = p < req_pages
            in_dr = p < draft_req_pages
            kv_p = tl.load(PageTables + safe * BLOCKS + p, mask=in_kv, other=0)
            dr_p = tl.load(DraftTables + safe * BLOCKS + p, mask=in_dr, other=0)
            tl.store(TargetBlockTable + r * BLOCKS + p, kv_p, mask=in_kv)
            tl.store(DraftBlockTable + r * BLOCKS + p, dr_p, mask=in_dr)
            kv_bad = in_kv & ((kv_p < 0) | (kv_p >= max_pages))
            dr_bad = in_dr & ((dr_p < 0) | (dr_p >= max_pages))
            page_bad |= tl.max((kv_bad | dr_bad).to(tl.int32), 0)
    valid = valid & (page_bad == 0)

    if VERIFY_MULTI_STATE:
        for c in tl.static_range(WIDTH):
            sr = tl.load(StateRows + safe * 8 + c).to(tl.int64)
            in_lim = c < limit
            valid = valid & ((~in_lim) | ((sr > 0) & (sr < max_states)))
            if WIDTH > 1:
                if submitted & in_lim:
                    sr_dup = tl.full([], 0, tl.int32)
                    for r2 in tl.static_range(BATCH):
                        slot2 = tl.load(RowSlots + r2).to(tl.int64)
                        safe2 = tl.minimum(tl.maximum(slot2, 0), CAPACITY - 1)
                        sub2 = (r2 < live_rows) & (slot2 >= 0) & (slot2 < CAPACITY)
                        lim2 = tl.load(QueryLengths + r2).to(tl.int64)
                        for c2 in tl.static_range(WIDTH):
                            in2 = sub2 & (c2 < lim2)
                            sr2 = tl.load(StateRows + safe2 * 8 + c2).to(tl.int64)
                            sr_dup += (in2 & (sr2 == sr)).to(tl.int32)
                    valid = valid & (sr_dup <= 1)
    else:
        # Read-only GDP verify (verification_rows=0) only requires the live state row [safe, 0].
        sr0_chk = tl.load(StateRows + safe * 8 + 0).to(tl.int64)
        valid = valid & (sr0_chk > 0) & (sr0_chk < max_states)
        if submitted:
            sr_dup = tl.full([], 0, tl.int32)
            for r2 in tl.static_range(BATCH):
                slot2 = tl.load(RowSlots + r2).to(tl.int64)
                safe2 = tl.minimum(tl.maximum(slot2, 0), CAPACITY - 1)
                sub2 = (r2 < live_rows) & (slot2 >= 0) & (slot2 < CAPACITY)
                sr2 = tl.load(StateRows + safe2 * 8 + 0).to(tl.int64)
                sr_dup += (sub2 & (sr2 == sr0_chk)).to(tl.int32)
            valid = valid & (sr_dup <= 1)

    bad = present & (~valid)
    if bad:
        tl.store(ReqStatus + safe, ERROR_CODE)
        tl.store(ReqErrorCode + safe, INVALID_ERR)

    active = present & valid
    sr0 = tl.load(StateRows + safe * 8 + 0).to(tl.int64)
    draft_gen = tl.load(DraftGeneration + safe).to(tl.int64)
    base_off = tl.where(draft_gen == req_gen, tl.load(DraftOffset + safe).to(tl.int64), 0)
    seed_val = tl.load(ReqSeed + safe).to(tl.int64) ^ RNG_DOMAIN

    tl.store(OutActive + r, active)
    tl.store(OutBefore + r, consumed)
    tl.store(OutPending + r, pending)
    tl.store(OutBaseOffset + r, base_off)
    tl.store(OutSeed + r, seed_val)
    tl.store(OutGatherRow + r, tl.where(active, sr0, 0))


@triton.jit
def _prepare_draft_step_meta_kernel(
    Active,
    Limits,
    Before,
    Pending,
    Drafts,
    DraftBlockTable,
    OutPos,
    OutReq,
    OutPad,
    OutSeqLens,
    OutSlotMap,
    OutTokens,
    STEP_IDX: tl.constexpr,
    WIDTH_MINUS_1: tl.constexpr,
    BATCH: tl.constexpr,
    BLOCKS: tl.constexpr,
    PAGE_TOKENS_C: tl.constexpr,
    BLOCK_B: tl.constexpr,
):
    """Populate single-step MTP drafter metadata and token IDs in one launch."""
    r = tl.arange(0, BLOCK_B).to(tl.int64)
    in_b = r < BATCH
    act = tl.load(Active + r, mask=in_b, other=False)
    lim = tl.load(Limits + r, mask=in_b, other=0).to(tl.int64)
    bef = tl.load(Before + r, mask=in_b, other=0).to(tl.int64)
    proposing = act & (STEP_IDX < (lim - 1))

    pos = tl.where(proposing, bef - 1 + STEP_IDX, -1)
    req = tl.where(proposing, r, -1)
    seq_len = tl.where(proposing, bef + STEP_IDX, 0)

    safe_pos = tl.minimum(tl.maximum(pos, 0), BLOCKS * PAGE_TOKENS_C - 1)
    lpage = safe_pos // PAGE_TOKENS_C
    ppage = tl.load(DraftBlockTable + r * BLOCKS + lpage, mask=in_b & proposing, other=-1).to(tl.int64)
    slot_map = tl.where(proposing & (pos >= 0) & (ppage >= 0), ppage * PAGE_TOKENS_C + (safe_pos % PAGE_TOKENS_C), -1)

    if STEP_IDX == 0:
        tok = tl.load(Pending + r, mask=in_b, other=0).to(tl.int64)
    else:
        tok = tl.load(Drafts + r * WIDTH_MINUS_1 + (STEP_IDX - 1), mask=in_b, other=0).to(tl.int64)
    tok = tl.where(proposing, tok, 0)

    tl.store(OutPos + r, pos.to(tl.int32), mask=in_b)
    tl.store(OutReq + r, req.to(tl.int32), mask=in_b)
    tl.store(OutPad + r, ~proposing, mask=in_b)
    tl.store(OutSeqLens + r, seq_len.to(tl.int32), mask=in_b)
    tl.store(OutSlotMap + r, slot_map.to(tl.int32), mask=in_b)
    tl.store(OutTokens + r, tok, mask=in_b)


@triton.jit
def _update_draft_rng_kernel(
    Active,
    RowSlots,
    BaseOffset,
    ReqGeneration,
    DraftOffset,
    DraftGeneration,
    DELTA: tl.constexpr,
    CAPACITY: tl.constexpr,
    BATCH: tl.constexpr,
):
    """Advance per-slot draft RNG offset and generation for active rows."""
    r = tl.program_id(0).to(tl.int64)
    if r >= BATCH:
        return
    if not tl.load(Active + r):
        return
    slot = tl.load(RowSlots + r).to(tl.int64)
    if slot < 0 or slot >= CAPACITY:
        return
    base = tl.load(BaseOffset + r).to(tl.int64)
    gen = tl.load(ReqGeneration + slot).to(tl.int64)
    tl.store(DraftOffset + slot, base + DELTA)
    tl.store(DraftGeneration + slot, gen)


@triton.jit
def _prepare_target_step_meta_kernel(
    Active,
    RowSlots,
    Limits,
    Before,
    Pending,
    Drafts,
    StateRows,
    TargetBlockTable,
    OutCandidates,
    OutPos,
    OutReq,
    OutPad,
    OutSeqLens,
    OutSlotMap,
    OutGdpInit,
    OutGdpStepOrOut,
    OutTargetTokens,
    CAPACITY: tl.constexpr,
    BATCH: tl.constexpr,
    WIDTH: tl.constexpr,
    BLOCKS: tl.constexpr,
    PAGE_TOKENS_C: tl.constexpr,
    HAS_STEPS: tl.constexpr,
):
    """Populate rectangular [BATCH, WIDTH] target decoder metadata and candidates in one launch."""
    r = tl.program_id(0).to(tl.int64)
    if r >= BATCH:
        return
    act = tl.load(Active + r)
    slot = tl.load(RowSlots + r).to(tl.int64)
    safe = tl.minimum(tl.maximum(slot, 0), CAPACITY - 1)
    lim = tl.load(Limits + r).to(tl.int64)
    bef = tl.load(Before + r).to(tl.int64)

    seq_len = tl.where(act, bef + lim, 0)
    sr0 = tl.load(StateRows + safe * 8 + 0).to(tl.int64)
    init_idx = tl.where(act, sr0, -1).to(tl.int32)
    tl.store(OutSeqLens + r, seq_len.to(tl.int32))
    tl.store(OutGdpInit + r, init_idx)
    if not HAS_STEPS:
        tl.store(OutGdpStepOrOut + r, init_idx)

    for c in tl.static_range(WIDTH):
        flat = r * WIDTH + c
        row_act = act & (c < lim)
        if c == 0:
            cand = tl.load(Pending + r).to(tl.int64)
        else:
            cand = tl.load(Drafts + r * (WIDTH - 1) + (c - 1)).to(tl.int64)
        tl.store(OutCandidates + flat, cand)
        tl.store(OutTargetTokens + flat, tl.where(row_act, cand, 0))

        pos = tl.where(row_act, bef + c, -1)
        req = tl.where(row_act, r, -1)
        safe_pos = tl.minimum(tl.maximum(pos, 0), BLOCKS * PAGE_TOKENS_C - 1)
        lpage = safe_pos // PAGE_TOKENS_C
        ppage = tl.load(TargetBlockTable + r * BLOCKS + lpage).to(tl.int64)
        slot_map = tl.where(
            row_act & (pos >= 0) & (ppage >= 0),
            ppage * PAGE_TOKENS_C + (safe_pos % PAGE_TOKENS_C),
            -1,
        )
        tl.store(OutPos + flat, pos.to(tl.int32))
        tl.store(OutReq + flat, req.to(tl.int32))
        tl.store(OutPad + flat, ~row_act)
        tl.store(OutSlotMap + flat, slot_map.to(tl.int32))
        if HAS_STEPS:
            src = tl.load(StateRows + safe * 8 + c).to(tl.int64)
            tl.store(OutGdpStepOrOut + flat, tl.where(row_act, src, -1).to(tl.int32))


@triton.jit
def _prepare_absorb_meta_kernel(
    Active,
    Before,
    Counts,
    DraftBlockTable,
    OutPos,
    OutReq,
    OutPad,
    OutSeqLens,
    OutSlotMap,
    BATCH: tl.constexpr,
    WIDTH: tl.constexpr,
    BLOCKS: tl.constexpr,
    PAGE_TOKENS_C: tl.constexpr,
):
    """Populate MTP post-commit cache-absorption metadata in one launch."""
    r = tl.program_id(0).to(tl.int64)
    if r >= BATCH:
        return
    act = tl.load(Active + r)
    bef = tl.load(Before + r).to(tl.int64)
    cnt = tl.load(Counts + r).to(tl.int64)
    seq_len = tl.where(cnt > 0, bef - 1 + cnt, 0)
    tl.store(OutSeqLens + r, seq_len.to(tl.int32))

    for c in tl.static_range(WIDTH):
        flat = r * WIDTH + c
        abs_act = act & (c < cnt)
        pos = tl.where(abs_act, bef - 1 + c, -1)
        req = tl.where(abs_act, r, -1)
        safe_pos = tl.minimum(tl.maximum(pos, 0), BLOCKS * PAGE_TOKENS_C - 1)
        lpage = safe_pos // PAGE_TOKENS_C
        ppage = tl.load(DraftBlockTable + r * BLOCKS + lpage).to(tl.int64)
        slot_map = tl.where(
            abs_act & (pos >= 0) & (ppage >= 0),
            ppage * PAGE_TOKENS_C + (safe_pos % PAGE_TOKENS_C),
            -1,
        )
        tl.store(OutPos + flat, pos.to(tl.int32))
        tl.store(OutReq + flat, req.to(tl.int32))
        tl.store(OutPad + flat, ~abs_act)
        tl.store(OutSlotMap + flat, slot_map.to(tl.int32))


@triton.jit
def _pack_absorb_and_save_hidden_kernel(
    Active,
    RowSlots,
    Counts,
    StateRows,
    Previous,
    Hidden,
    LastHiddenPool,
    OutAbsHidden,
    last_hidden_row_stride,
    CAPACITY: tl.constexpr,
    BATCH: tl.constexpr,
    WIDTH: tl.constexpr,
    DIM: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """Save endpoint trunk hidden state into pool.last_hidden and pack absorb hidden inputs."""
    r = tl.program_id(0).to(tl.int64)
    d_block = tl.program_id(1).to(tl.int64)
    if r >= BATCH:
        return
    d = d_block * BLOCK_D + tl.arange(0, BLOCK_D)
    d_mask = d < DIM

    act = tl.load(Active + r)
    cnt = tl.load(Counts + r).to(tl.int64)
    slot = tl.load(RowSlots + r).to(tl.int64)
    safe = tl.minimum(tl.maximum(slot, 0), CAPACITY - 1)

    if cnt > 0:
        live_row = tl.load(StateRows + safe * 8 + 0).to(tl.int64)
        if live_row > 0:
            sel_col = tl.minimum(tl.maximum(cnt - 1, 0), WIDTH - 1)
            sel_val = tl.load(Hidden + (r * WIDTH + sel_col) * DIM + d, mask=d_mask, other=0)
            tl.store(LastHiddenPool + live_row * last_hidden_row_stride + d, sel_val, mask=d_mask)

    zeros = tl.zeros((BLOCK_D,), dtype=OutAbsHidden.dtype.element_ty)
    for c in tl.static_range(WIDTH):
        flat = r * WIDTH + c
        abs_act = act & (c < cnt)
        if abs_act:
            if c == 0:
                val = tl.load(Previous + r * DIM + d, mask=d_mask, other=0)
            else:
                val = tl.load(Hidden + (r * WIDTH + (c - 1)) * DIM + d, mask=d_mask, other=0)
            tl.store(OutAbsHidden + flat * DIM + d, val, mask=d_mask)
        else:
            tl.store(OutAbsHidden + flat * DIM + d, zeros, mask=d_mask)


def gdp_state_span_bytes(pool: ContinuationPool) -> int:
    """Return the contiguous byte extent ``[0, gdp_bytes)`` covering all GDP regions.

    ``continuation_layout`` places every ``layer{i}.recurrent`` and
    ``layer{i}.convolution`` region at the beginning of each continuation row,
    ahead of attention partial pages, draft trailing pages, ``last_hidden``,
    and ``consumed_tokens``.
    """
    gdp_regions = [
        region
        for region in pool.layout.regions
        if region.name.endswith((".recurrent", ".convolution"))
    ]
    if not gdp_regions:
        return 0
    gdp_end = max(region.offset + region.nbytes for region in gdp_regions)
    for region in pool.layout.regions:
        if not region.name.endswith((".recurrent", ".convolution")) and region.offset < gdp_end:
            raise ValueError(
                f"non-GDP continuation region {region.name!r} overlaps GDP span [0, {gdp_end})"
            )
    return gdp_end


@triton.jit
def _commit_gdp_state_rows_kernel(
    Backing,
    StateRows,
    Slots,
    Counts,
    ROW_BYTES: tl.constexpr,
    GDP_BYTES: tl.constexpr,
    CAPACITY: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Copy accepted GDP step state ``request_state_rows[slot, c - 1]`` into live row ``[slot, 0]``.

    Rows with ``count <= 1`` skip the copy because step 0 writes directly into
    the live continuation row during verification.
    """
    row = tl.program_id(0).to(tl.int64)
    count = tl.load(Counts + row).to(tl.int64)
    if count <= 1:
        return
    slot = tl.load(Slots + row).to(tl.int64)
    if slot < 0 or slot >= CAPACITY:
        return
    dst_row = tl.load(StateRows + slot * 8).to(tl.int64)
    src_row = tl.load(StateRows + slot * 8 + (count - 1)).to(tl.int64)
    if dst_row <= 0 or src_row <= 0 or dst_row == src_row:
        return
    step = tl.num_programs(1) * BLOCK
    for offset in range(tl.program_id(1) * BLOCK, GDP_BYTES, step):
        cols = offset + tl.arange(0, BLOCK)
        mask = cols < GDP_BYTES
        val = tl.load(Backing + src_row * ROW_BYTES + cols, mask=mask, other=0)
        tl.store(Backing + dst_row * ROW_BYTES + cols, val, mask=mask)


class PreparedGdpStateCommit:
    """Zero-allocation CUDA-graph commit of accepted GDP recurrent and conv1d states."""

    def __init__(self, pool: ContinuationPool, state_rows: torch.Tensor, batch: int) -> None:
        self.backing = pool.reserved_backing
        self.state_rows = state_rows
        self.row_bytes = pool.layout.row_bytes
        self.gdp_bytes = gdp_state_span_bytes(pool)
        self.capacity = state_rows.shape[0]
        self.batch = batch
        self._kernel = None
        if self.gdp_bytes > 0:
            device = self.backing.device
            dummy_slots = torch.zeros(batch, dtype=torch.int64, device=device)
            dummy_counts = torch.zeros(batch, dtype=torch.int32, device=device)
            tiles = triton.cdiv(self.gdp_bytes, _COMMIT_BLOCK_BYTES)
            self.grid = (batch, min(tiles, _MAX_GRID_Y), 1)
            self._compiled = prepare_triton(
                _commit_gdp_state_rows_kernel,
                (
                    self.backing,
                    self.state_rows,
                    dummy_slots,
                    dummy_counts,
                    self.row_bytes,
                    self.gdp_bytes,
                    self.capacity,
                    _COMMIT_BLOCK_BYTES,
                ),
                self.grid,
                num_warps=4,
            ).compiled

    def __call__(self, slots: torch.Tensor, counts: torch.Tensor) -> None:
        if self.gdp_bytes == 0:
            return
        launch_triton(
            _commit_gdp_state_rows_kernel,
            self._compiled,
            (
                self.backing,
                self.state_rows,
                slots,
                counts,
                self.row_bytes,
                self.gdp_bytes,
                self.capacity,
                _COMMIT_BLOCK_BYTES,
            ),
            self.grid,
            num_warps=4,
        )


def compute_slot_mapping(
    block_table: torch.Tensor,
    requests: torch.Tensor,
    positions: torch.Tensor,
    *,
    page_tokens: int = PAGE_TOKENS,
) -> torch.Tensor:
    """Compute physical KV/index slot indices ``page * page_tokens + offset`` (``-1`` for padding)."""
    blocks = block_table.shape[1]
    valid_req = (requests >= 0) & (requests < block_table.shape[0])
    valid_pos = (positions >= 0) & (positions < blocks * page_tokens)
    live = valid_req & valid_pos
    safe_req = requests.long().clamp(0, max(0, block_table.shape[0] - 1))
    safe_pos = positions.long().clamp(0, max(0, blocks * page_tokens - 1))
    logical_page = safe_pos // page_tokens
    phys_page = block_table[safe_req, logical_page].to(torch.int64)
    slot = phys_page * page_tokens + (safe_pos % page_tokens)
    return torch.where(live & (phys_page >= 0), slot, -1).to(torch.int32)


def allocate_step_metadata(
    rows: int,
    batch: int,
    blocks: int,
    device: torch.device,
    *,
    is_prefill: bool,
    steps_per_req: int = 1,
) -> StepMetadata:
    """Allocate caller-owned CUDA ``StepMetadata`` buffers for one prepared decoder graph."""
    if is_prefill:
        gdp_cu_seqlens = torch.zeros(batch + 1, dtype=torch.int32, device=device)
        gdp_has_initial_state = torch.zeros(batch, dtype=torch.bool, device=device)
        gdp_init_indices = torch.zeros(batch, dtype=torch.int32, device=device)
        gdp_out_indices = None
        gdp_step_indices = None
    else:
        gdp_cu_seqlens = None
        gdp_has_initial_state = None
        gdp_init_indices = torch.full((batch,), -1, dtype=torch.int32, device=device)
        if steps_per_req > 1:
            gdp_out_indices = None
            gdp_step_indices = torch.full(
                (batch, steps_per_req), -1, dtype=torch.int32, device=device
            )
        else:
            gdp_out_indices = torch.full((batch,), -1, dtype=torch.int32, device=device)
            gdp_step_indices = None
    return StepMetadata(
        slot_mapping=torch.full((rows,), -1, dtype=torch.int32, device=device),
        block_table=torch.full((batch, blocks), -1, dtype=torch.int32, device=device),
        requests=torch.full((rows,), -1, dtype=torch.int32, device=device),
        positions=torch.full((rows,), -1, dtype=torch.int32, device=device),
        seq_lens=torch.zeros(batch, dtype=torch.int32, device=device),
        gdp_init_indices=gdp_init_indices,
        gdp_out_indices=gdp_out_indices,
        gdp_step_indices=gdp_step_indices,
        gdp_cu_seqlens=gdp_cu_seqlens,
        gdp_has_initial_state=gdp_has_initial_state,
        is_padding=torch.ones(rows, dtype=torch.bool, device=device),
    )


def populate_step_metadata_from_batch(
    step: StepMetadata,
    batch_meta: Metadata,
    *,
    is_prefill: bool,
    page_tokens: int = PAGE_TOKENS,
) -> None:
    """Update bound ``StepMetadata`` buffers in-place from a ``PreparedBatch`` ``Metadata``."""
    step.block_table.copy_(batch_meta.page_table)
    pos_i32 = batch_meta.positions.to(torch.int32)
    live = batch_meta.positions >= 0
    req_i32 = torch.where(live, batch_meta.requests.to(torch.int32), -1)
    step.positions.copy_(pos_i32)
    step.requests.copy_(req_i32)
    step.is_padding.copy_(~live)
    step.slot_mapping.copy_(
        compute_slot_mapping(batch_meta.page_table, req_i32, pos_i32, page_tokens=page_tokens)
    )
    active_seq = batch_meta.lengths > 0
    seq_lens = torch.where(active_seq, batch_meta.starts + batch_meta.lengths, 0).to(torch.int32)
    step.seq_lens.copy_(seq_lens)
    state_i32 = batch_meta.state_rows.to(torch.int32)
    if is_prefill:
        # Prefill uses null row 0 for inactive chunks so cuDNN never indexes a negative slot,
        # while cu_seqlens=[0, 0] suppresses conv1d and recurrent state updates.
        step.gdp_init_indices.copy_(torch.where(active_seq, state_i32, 0))
        step.gdp_cu_seqlens.copy_(batch_meta.query_start_loc)
        step.gdp_has_initial_state.copy_(batch_meta.starts > 0)
    else:
        init_idx = torch.where(active_seq, state_i32, -1)
        step.gdp_init_indices.copy_(init_idx)
        if step.gdp_out_indices is not None:
            step.gdp_out_indices.copy_(init_idx)


@triton.jit
def _draft_step_finish_kernel(
    Sampled,
    PropValid,
    IsPadding,
    Drafts,
    Valid,
    STEP_IDX: tl.constexpr,
    WIDTH_MINUS_1: tl.constexpr,
    BATCH: tl.constexpr,
    BLOCK_B: tl.constexpr,
):
    """Store one draft step's sampled token and validity bit in 1 launch (replaces 4 PyTorch ops)."""
    r = tl.arange(0, BLOCK_B).to(tl.int64)
    in_b = r < BATCH
    tok = tl.load(Sampled + r, mask=in_b, other=0)
    pv = tl.load(PropValid + r, mask=in_b, other=False)
    pad = tl.load(IsPadding + r, mask=in_b, other=True)
    tl.store(Drafts + r * WIDTH_MINUS_1 + STEP_IDX, tok, mask=in_b)
    tl.store(Valid + r * WIDTH_MINUS_1 + STEP_IDX, pv & (~pad), mask=in_b)


@triton.jit
def _prepare_prefill_absorb_meta_kernel(
    Slot,
    Before,
    Length,
    DraftTables,
    OutBlockTable,
    OutPos,
    OutReq,
    OutPad,
    OutSeqLens,
    OutSlotMap,
    CAPACITY: tl.constexpr,
    REQ_CAP: tl.constexpr,
    BLOCKS: tl.constexpr,
    PAGE_TOKENS_C: tl.constexpr,
    BLOCK_P: tl.constexpr,
):
    """Populate MTP prefill absorb metadata and copy draft block table in 1 launch."""
    pid = tl.program_id(0).to(tl.int64)
    slot = tl.minimum(tl.maximum(tl.load(Slot).to(tl.int64), 0), REQ_CAP - 1)
    before = tl.load(Before).to(tl.int64)
    length = tl.load(Length).to(tl.int64)
    skip = tl.where(before == 0, 1, 0).to(tl.int64)
    draft_len = tl.maximum(length - skip, 0)
    start_pos = tl.maximum(before - 1, 0)

    if pid == 0:
        seq_len = tl.where(draft_len > 0, start_pos + draft_len, 0)
        tl.store(OutSeqLens, seq_len.to(tl.int32))
        req_pages = tl.where(
            draft_len > 0,
            (start_pos + draft_len + PAGE_TOKENS_C - 1) // PAGE_TOKENS_C,
            0,
        )
        offs = tl.arange(0, BLOCK_P)
        for p0 in range(0, req_pages, BLOCK_P):
            p = p0 + offs
            m = p < req_pages
            pg = tl.load(DraftTables + slot * BLOCKS + p, mask=m, other=-1)
            tl.store(OutBlockTable + p, pg, mask=m)
        return

    row_start = (pid - 1) * BLOCK_P
    rows = row_start + tl.arange(0, BLOCK_P)
    in_cap = rows < CAPACITY
    active = in_cap & (rows < draft_len)
    pos = tl.where(active, start_pos + rows, -1)
    req = tl.where(active, 0, -1)
    safe_pos = tl.minimum(tl.maximum(pos, 0), BLOCKS * PAGE_TOKENS_C - 1)
    lpage = safe_pos // PAGE_TOKENS_C
    ppage = tl.load(DraftTables + slot * BLOCKS + lpage, mask=active, other=-1).to(tl.int64)
    slot_map = tl.where(
        active & (pos >= 0) & (ppage >= 0),
        ppage * PAGE_TOKENS_C + (safe_pos % PAGE_TOKENS_C),
        -1,
    )
    tl.store(OutPos + rows, pos.to(tl.int32), mask=in_cap)
    tl.store(OutReq + rows, req.to(tl.int32), mask=in_cap)
    tl.store(OutPad + rows, ~active, mask=in_cap)
    tl.store(OutSlotMap + rows, slot_map.to(tl.int32), mask=in_cap)


@triton.jit
def _pack_prefill_absorb_norm_kernel(
    Before,
    Length,
    Previous,
    TrunkHidden,
    TrunkEmbeddings,
    NormE,
    NormH,
    OutEmb,
    OutHidden,
    trunk_hid_stride,
    trunk_emb_stride,
    out_emb_stride,
    out_hid_stride,
    eps,
    CAPACITY: tl.constexpr,
    DIM: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """Pack shifted ``(embedding_{p+1}, h_p)`` and apply ``norm_e``/``norm_h`` in 1 launch."""
    row = tl.program_id(0).to(tl.int64)
    role = tl.program_id(1)
    if row >= CAPACITY:
        return
    cols = tl.arange(0, BLOCK_D)
    mask = cols < DIM

    before = tl.load(Before).to(tl.int64)
    length = tl.load(Length).to(tl.int64)
    skip = tl.where(before == 0, 1, 0).to(tl.int64)
    draft_len = tl.maximum(length - skip, 0)

    if row < draft_len:
        src_idx = tl.minimum(row + skip, CAPACITY - 1)
        if role == 0:
            x = tl.load(TrunkEmbeddings + src_idx * trunk_emb_stride + cols, mask=mask, other=0.0).to(tl.float32)
            w = tl.load(NormE + cols, mask=mask, other=0.0)
        else:
            if (row == 0) & (before > 0):
                x = tl.load(Previous + cols, mask=mask, other=0.0).to(tl.float32)
            else:
                prev_idx = tl.maximum(src_idx - 1, 0)
                x = tl.load(TrunkHidden + prev_idx * trunk_hid_stride + cols, mask=mask, other=0.0).to(tl.float32)
            w = tl.load(NormH + cols, mask=mask, other=0.0)
        var = libdevice.div_rn(tl.sum(x * x, axis=0), tl.full([], DIM, tl.float32))
        val = (x * libdevice.rsqrt(var + eps) * w.to(tl.float32)).to(w.dtype)
    else:
        val = tl.zeros((BLOCK_D,), dtype=tl.bfloat16)

    if role == 0:
        tl.store(OutEmb + row * out_emb_stride + cols, val, mask=mask)
    else:
        tl.store(OutHidden + row * out_hid_stride + cols, val, mask=mask)


@triton.jit
def _pack_prefill_absorb_kernel(
    Before,
    Length,
    Previous,
    TrunkHidden,
    TrunkEmbeddings,
    OutEmb,
    OutHidden,
    trunk_hid_stride,
    trunk_emb_stride,
    out_emb_stride,
    out_hid_stride,
    CAPACITY: tl.constexpr,
    DIM: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """Pack shifted ``(embedding_{p+1}, h_p)`` pairs directly into ``MtpScratch.concat_eh``."""
    row = tl.program_id(0).to(tl.int64)
    col_block = tl.program_id(1).to(tl.int64)
    if row >= CAPACITY:
        return
    cols = col_block * BLOCK_D + tl.arange(0, BLOCK_D)
    mask = cols < DIM

    before = tl.load(Before).to(tl.int64)
    length = tl.load(Length).to(tl.int64)
    skip = tl.where(before == 0, 1, 0).to(tl.int64)
    draft_len = tl.maximum(length - skip, 0)

    if row < draft_len:
        src_idx = tl.minimum(row + skip, CAPACITY - 1)
        emb_val = tl.load(TrunkEmbeddings + src_idx * trunk_emb_stride + cols, mask=mask, other=0.0)
        if (row == 0) & (before > 0):
            hid_val = tl.load(Previous + cols, mask=mask, other=0.0)
        else:
            prev_idx = tl.maximum(src_idx - 1, 0)
            hid_val = tl.load(TrunkHidden + prev_idx * trunk_hid_stride + cols, mask=mask, other=0.0)
    else:
        emb_val = tl.zeros((BLOCK_D,), dtype=tl.bfloat16)
        hid_val = tl.zeros((BLOCK_D,), dtype=tl.bfloat16)

    tl.store(OutEmb + row * out_emb_stride + cols, emb_val, mask=mask)
    tl.store(OutHidden + row * out_hid_stride + cols, hid_val, mask=mask)


@triton.jit
def _inject_vision_embeddings_kernel(
    Embedding,
    Arena,
    TokenIndices,
    FeatureSlot,
    emb_row_stride,
    arena_slot_stride,
    arena_feat_stride,
    n_slots,
    n_feats,
    DIM: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """In-place zero-allocation injection of staged vision features into prefill embeddings."""
    row = tl.program_id(0).to(tl.int64)
    slot = tl.load(FeatureSlot).to(tl.int64)
    if (slot < 0) | (slot >= n_slots):
        return
    idx = tl.load(TokenIndices + row).to(tl.int64)
    if (idx < 0) | (idx >= n_feats):
        return
    src_base = Arena + slot * arena_slot_stride + idx * arena_feat_stride
    dst_base = Embedding + row * emb_row_stride
    offs_base = tl.arange(0, BLOCK_D)
    for base in range(0, DIM, BLOCK_D):
        offs = base + offs_base
        mask = offs < DIM
        vals = tl.load(src_base + offs, mask=mask)
        tl.store(dst_base + offs, vals, mask=mask)


def _lookup_embeddings(
    tok_embeddings: torch.Tensor,
    token_ids: torch.Tensor,
    *,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Gather token embeddings from GPU or Grace mapped-host ``tok_embeddings``."""
    safe_ids = token_ids.long().clamp(0, tok_embeddings.shape[0] - 1)
    if out is not None:
        torch.index_select(tok_embeddings, 0, safe_ids, out=out)
        return out
    return tok_embeddings.index_select(0, safe_ids)


class _PreparedMtpStepBuffers:
    """Caller-owned CUDA metadata buffers bound into one ``PreparedNemoChonkMtp`` instance."""

    def __init__(
        self,
        rows: int,
        batch: int,
        blocks: int,
        device: torch.device,
        *,
        block_table: torch.Tensor | None = None,
    ) -> None:
        self.slot_mapping = torch.full((rows,), -1, dtype=torch.int32, device=device)
        self.block_table = (
            block_table
            if block_table is not None
            else torch.full((batch, blocks), -1, dtype=torch.int32, device=device)
        )
        self.requests = torch.full((rows,), -1, dtype=torch.int32, device=device)
        self.positions = torch.full((rows,), -1, dtype=torch.int32, device=device)
        self.seq_lens = torch.zeros(batch, dtype=torch.int32, device=device)
        self.is_padding = torch.ones(rows, dtype=torch.bool, device=device)


class PreparedNemoChonkPrefillAbsorb:
    """Absorb prompt ``(token_{p+1}, h_p)`` pairs into NemoChonk's MTP draft KV and index caches."""

    def __init__(
        self,
        weights: ModelWeights,
        pool: ContinuationPool,
        decoder_scratch: DecoderScratch,
        mtp_scratch: MtpScratch,
        draft_tables: torch.Tensor,
        *,
        capacity: int,
        max_seq_len: int,
        use_inline_csf: bool = True,
        use_fused_finalize: bool = True,
    ) -> None:
        device = pool.backing.device
        blocks = draft_tables.shape[1]
        self.weights = weights
        self.draft_tables = draft_tables
        self.capacity = capacity
        self.meta = _PreparedMtpStepBuffers(capacity, 1, blocks, device)
        self.mtp = PreparedNemoChonkMtp(
            weights,
            pool,
            decoder_scratch,
            mtp_scratch,
            slot_mapping=self.meta.slot_mapping,
            block_table=self.meta.block_table,
            requests=self.meta.requests,
            positions=self.meta.positions,
            seq_lens=self.meta.seq_lens,
            is_padding=self.meta.is_padding,
            next_n=capacity,
            max_seq_len=max_seq_len,
            use_inline_csf=use_inline_csf,
            use_fused_finalize=use_fused_finalize,
            cache_only=True,
        )
        assert weights.mtp is not None
        dim = weights.config.dim
        self._dim = dim
        self._req_cap = int(draft_tables.shape[0])
        self._blocks = blocks
        self._meta_grid = (1 + triton.cdiv(capacity, _PAGE_COPY_BLOCK), 1, 1)
        dummy_i64 = torch.zeros(1, dtype=torch.int64, device=device)
        dummy_i32 = torch.zeros(1, dtype=torch.int32, device=device)
        dummy_prev = torch.zeros((1, dim), dtype=torch.bfloat16, device=device)
        self._meta_compiled = prepare_triton(
            _prepare_prefill_absorb_meta_kernel,
            (
                dummy_i64,
                dummy_i64,
                dummy_i32,
                draft_tables,
                self.meta.block_table,
                self.meta.positions,
                self.meta.requests,
                self.meta.is_padding,
                self.meta.seq_lens,
                self.meta.slot_mapping,
                capacity,
                self._req_cap,
                blocks,
                PAGE_TOKENS,
                _PAGE_COPY_BLOCK,
            ),
            self._meta_grid,
            num_warps=4,
        ).compiled
        block_d = triton.next_power_of_2(dim)
        self._pack_block_d = block_d
        self._pack_warps = 4 if block_d <= 4096 else 8
        self._pack_grid = (capacity, 2, 1)
        self._pack_compiled = prepare_triton(
            _pack_prefill_absorb_norm_kernel,
            (
                dummy_i64,
                dummy_i32,
                dummy_prev,
                decoder_scratch.final_hidden,
                decoder_scratch.final_hidden,
                weights.mtp.norm_e,
                weights.mtp.norm_h,
                self.mtp._e_slice,
                self.mtp._h_slice,
                decoder_scratch.final_hidden.stride(0),
                decoder_scratch.final_hidden.stride(0),
                self.mtp._e_slice.stride(0),
                self.mtp._h_slice.stride(0),
                float(weights.config.norm_eps),
                capacity,
                dim,
                block_d,
            ),
            self._pack_grid,
            num_warps=self._pack_warps,
        ).compiled

    def __call__(
        self,
        slot: torch.Tensor,
        before: torch.Tensor,
        previous: torch.Tensor,
        batch_meta: Metadata,
        trunk_hidden: torch.Tensor,
        trunk_embeddings: torch.Tensor | None = None,
    ) -> None:
        length_i32 = batch_meta.lengths[:1]
        launch_triton(
            _prepare_prefill_absorb_meta_kernel,
            self._meta_compiled,
            (
                slot,
                before,
                length_i32,
                self.draft_tables,
                self.meta.block_table,
                self.meta.positions,
                self.meta.requests,
                self.meta.is_padding,
                self.meta.seq_lens,
                self.meta.slot_mapping,
                self.capacity,
                self._req_cap,
                self._blocks,
                PAGE_TOKENS,
                _PAGE_COPY_BLOCK,
            ),
            self._meta_grid,
            num_warps=4,
        )
        if trunk_embeddings is not None:
            assert self.weights.mtp is not None
            launch_triton(
                _pack_prefill_absorb_norm_kernel,
                self._pack_compiled,
                (
                    before,
                    length_i32,
                    previous,
                    trunk_hidden,
                    trunk_embeddings,
                    self.weights.mtp.norm_e,
                    self.weights.mtp.norm_h,
                    self.mtp._e_slice,
                    self.mtp._h_slice,
                    trunk_hidden.stride(0),
                    trunk_embeddings.stride(0),
                    self.mtp._e_slice.stride(0),
                    self.mtp._h_slice.stride(0),
                    float(self.weights.config.norm_eps),
                    self.capacity,
                    self._dim,
                    self._pack_block_d,
                ),
                self._pack_grid,
                num_warps=self._pack_warps,
            )
            self.mtp(self.mtp._e_slice, self.mtp._h_slice, cache_only=True, pre_normalized_eh=True)
        else:
            device = slot.device
            length = length_i32.long()
            skip = (before[0] == 0).long()
            draft_length = (length[0] - skip).clamp_min(0)
            rows = torch.arange(self.capacity, device=device)
            active = rows < draft_length
            indices = (rows + skip).clamp_max(self.capacity - 1)
            hidden = trunk_hidden[(indices - 1).clamp_min(0)]
            hidden = torch.where(((rows == 0) & (before[0] > 0))[:, None], previous, hidden)
            hidden = hidden.masked_fill(~active[:, None], 0)
            token_ids = torch.where(active, batch_meta.token_ids[indices], 0)
            embeddings = _lookup_embeddings(self.weights.tok_embeddings, token_ids)
            self.mtp(embeddings, hidden, cache_only=True)


class PreparedNemoChonkGeneration:
    """Single-GPU NemoChonk prefill, terminal prefill, scored prefill, or decode forward."""

    def __init__(
        self,
        weights: ModelWeights,
        pool: ContinuationPool,
        decoder: PreparedNemoChonkDecoder,
        step_metadata: StepMetadata,
        batch: PreparedBatch,
        completion,
        frame: torch.Tensor,
        sequence: torch.Tensor,
        *,
        session,
        name: str,
        sample: bool = True,
        scoring=None,
        absorb: PreparedNemoChonkPrefillAbsorb | None = None,
        vision_state=None,
        embeddings_buf: torch.Tensor | None = None,
        sample_hidden_buf: torch.Tensor | None = None,
        sample_logits_buf: torch.Tensor | None = None,
    ) -> None:
        self.weights = weights
        self.pool = pool
        self.decoder = decoder
        self.step_metadata = step_metadata
        self.batch = batch
        self.sequence = sequence
        self._rows = batch.rows
        self.is_prefill = batch.mode == "prefill"
        self.sample = bool(sample)
        self.absorb = absorb
        self.vision_state = vision_state
        self._vision_inject_compiled = None
        self._vision_inject_grid = None
        self._vision_inject_block = 1024
        if vision_state is not None and self.is_prefill:
            emb_rows = int(decoder.scratch.streams_a.shape[0])
            dim = int(weights.config.dim)
            dummy_emb = (
                embeddings_buf
                if embeddings_buf is not None
                else torch.empty((emb_rows, dim), dtype=torch.bfloat16, device=pool.backing.device)
            )
            self._vision_inject_grid = (emb_rows, 1, 1)
            self._vision_inject_compiled = prepare_triton(
                _inject_vision_embeddings_kernel,
                (
                    dummy_emb,
                    vision_state.arena,
                    vision_state.prefill.vision_token_indices[:emb_rows],
                    vision_state.feature_slot,
                    dummy_emb.stride(0),
                    vision_state.arena.stride(0),
                    vision_state.arena.stride(1),
                    int(vision_state.arena.shape[0]),
                    int(vision_state.arena.shape[1]),
                    dim,
                    self._vision_inject_block,
                ),
                self._vision_inject_grid,
                num_warps=4,
            ).compiled

        device = pool.backing.device
        vocab = weights.config.vocab_size
        logits_dtype = torch.float32 if weights.config.unemb_logits_in_fp32 else torch.bfloat16

        self.scoring = None
        if scoring is not None:
            self.scoring = scoring.prepare(
                decoder.scratch.final_hidden,
                weights.output_weight,
                vocabulary=vocab,
                session=session,
                coordinator=None,
                name=f"{name}.scoring",
                logits_dtype=logits_dtype,
            )

        self._embeddings_buf = embeddings_buf
        self._previous_buf = (
            torch.empty((1, weights.config.dim), dtype=torch.bfloat16, device=device)
            if absorb is not None
            else None
        )
        self._sample_hidden_buf = (
            sample_hidden_buf
            if sample_hidden_buf is not None
            else torch.empty((batch.rows, weights.config.dim), dtype=torch.bfloat16, device=device)
        )
        self._sample_logits_buf = (
            sample_logits_buf
            if sample_logits_buf is not None
            else torch.empty((batch.rows, vocab), dtype=logits_dtype, device=device)
        )
        self.head = None
        if self.sample:
            self.head = UnquantizedProjection(
                self._sample_hidden_buf,
                weights.output_weight,
                self._sample_logits_buf,
                session=session,
                name=f"{name}.head",
            ).functional(session=session)

        b = batch.inputs
        sampling_kwargs: dict[str, object] = {"sample_enabled": b.sample_enabled[: batch.rows]}
        if _publish_single_token_grammar_proposals is not None:
            sampling_kwargs["grammar_delivery"] = None if self.sample else False
        self.completion = PreparedSampling(
            self._sample_logits_buf,
            batch.requests,
            b.row_slot_ids[: batch.rows],
            b.row_generations[: batch.rows],
            b.live_rows,
            completion,
            frame,
            sequence,
            **sampling_kwargs,
        )
        self.completion.prepare()
        self.completion.functional(session=session)
        self.batch.functional()

    def __call__(self) -> None:
        b = self.batch.inputs
        r = self.batch.requests
        before = previous = slot = None
        if self.absorb is not None:
            assert self._previous_buf is not None
            slot = b.row_slot_ids[:1].long().clamp(0, r.capacity - 1)
            before = r.consumed_tokens[slot].clone()
            previous = self._previous_buf
            gather_rows(self.pool.last_hidden, b.request_state_rows[slot, 0], previous)

        validation, present = self.batch.validate()
        if self.absorb is not None:
            assert slot is not None and before is not None
            lengths = b.query_lengths[:1].long().clamp_min(0)
            draft_end = (before + lengths - 1).clamp_min(0)
            blocks = self.absorb.draft_tables.shape[1]
            block_ids = torch.arange(blocks, device=slot.device)
            draft_pages = self.absorb.draft_tables[slot]
            required = block_ids < (draft_end[:, None] + PAGE_TOKENS - 1) // PAGE_TOKENS
            draft_bad = (
                required
                & ((draft_pages < 0) | (draft_pages >= self.pool.memory_capacity[1]))
            ).any(1)
            slot_ids = torch.arange(r.capacity, device=slot.device)
            bad_slot = (slot_ids == b.row_slot_ids[0].long()) & draft_bad[0]
            validation[0, : r.capacity].add_(bad_slot)
        metadata = self.batch.begin(validation, present=present)
        if self.sample and _publish_single_token_grammar_proposals is not None:
            _publish_single_token_grammar_proposals(
                r,
                b.row_slot_ids[: self._rows],
                b.row_generations[: self._rows],
                b.live_rows,
                self.sequence,
            )
        populate_step_metadata_from_batch(
            self.step_metadata,
            metadata,
            is_prefill=self.is_prefill,
            page_tokens=PAGE_TOKENS,
        )
        embeddings = _lookup_embeddings(
            self.weights.tok_embeddings, metadata.token_ids, out=self._embeddings_buf
        )
        if self.vision_state is not None and self.is_prefill:
            assert self._vision_inject_compiled is not None and self._vision_inject_grid is not None
            vs = self.vision_state
            emb_rows = int(embeddings.shape[0])
            launch_triton(
                _inject_vision_embeddings_kernel,
                self._vision_inject_compiled,
                (
                    embeddings,
                    vs.arena,
                    vs.prefill.vision_token_indices[:emb_rows],
                    vs.feature_slot,
                    embeddings.stride(0),
                    vs.arena.stride(0),
                    vs.arena.stride(1),
                    int(vs.arena.shape[0]),
                    int(vs.arena.shape[1]),
                    int(self.weights.config.dim),
                    self._vision_inject_block,
                ),
                self._vision_inject_grid,
                num_warps=4,
            )
        final_hidden = self.decoder.forward_embeddings(embeddings)

        if self.scoring is not None:
            self.scoring(final_hidden)

        torch.index_select(final_hidden, 0, metadata.sample_indices, out=self._sample_hidden_buf)
        sample_hidden = self._sample_hidden_buf
        # Always persist the endpoint trunk hidden state so chunked prefill retains
        # h_{consumed - 1} across non-terminal chunks for MTP absorption.
        save_hidden(
            sample_hidden,
            self.pool.last_hidden,
            metadata.state_rows,
            metadata.lengths > 0,
        )
        self.batch.finish(metadata)

        if self.sample:
            assert self.head is not None
            logits = self.head.run_into(
                sample_hidden, self._sample_logits_buf, workspace=self.decoder.scratch.gemm_workspace
            )
            self.completion.run(logits)
        else:
            self.completion.record_completion()

        if self.absorb is not None:
            assert slot is not None and before is not None and previous is not None
            self.absorb(slot, before, previous, metadata, final_hidden, trunk_embeddings=embeddings)


class SpeculativePreparation:
    """Shared state and scratch ownership across NemoChonk MTP speculative rounds."""

    def __init__(
        self,
        weights: ModelWeights,
        pool: ContinuationPool,
        requests,
        inputs,
        *,
        session,
        completion,
        frame: torch.Tensor,
        sequence: torch.Tensor,
        max_seq_len: int,
        stream_overlap: bool = True,
        side_stream: torch.cuda.Stream | None = None,
        use_inline_csf: bool = True,
        use_fused_finalize: bool = True,
        gemm_workspace: torch.Tensor | None = None,
        side_gemm_workspace: torch.Tensor | None = None,
        idx_logits: torch.Tensor | None = None,
        idx_topk_workspace: torch.Tensor | None = None,
        moe_scratch: object | None = None,
        scratch_arena=None,
    ) -> None:
        device = pool.backing.device
        self.weights = weights
        self.pool = pool
        self.requests = requests
        self.inputs = inputs
        self.session = session
        self.completion = completion
        self.frame = frame
        self.sequence = sequence
        self.max_seq_len = max_seq_len
        self.stream_overlap = stream_overlap
        self.side_stream = (
            (side_stream if side_stream is not None else torch.cuda.Stream(device=device))
            if stream_overlap
            else None
        )
        self.use_inline_csf = use_inline_csf
        self.use_fused_finalize = use_fused_finalize
        self._gemm_workspace = gemm_workspace
        self._side_gemm_workspace = side_gemm_workspace
        self._idx_logits = idx_logits
        self._idx_topk_workspace = idx_topk_workspace
        self._moe_scratch = moe_scratch
        self.scratch_arena = scratch_arena

        self.rng = SpeculativeRngState.allocate(device, capacity=requests.capacity)
        self.draft_tables = torch.full_like(inputs.page_tables, -1)
        self.draft_generation = torch.zeros_like(requests.generation)
        self.draft_offset = torch.zeros_like(requests.generation)

        self._decoder_scratches: dict[tuple[int, int], DecoderScratch] = {}
        self._mtp_scratches: dict[tuple[int, bool], MtpScratch] = {}
        self._decoders: list[PreparedNemoChonkDecoder] = []
        self._round_scratches: list[torch.Tensor] = []

    @staticmethod
    def sampling_workspace_bytes(
        shapes: tuple[tuple[int, int], ...],
        vocab: int,
        logits_dtype: torch.dtype,
    ) -> int:
        """Compute upper-bound aligned bytes needed for post-decoder logits and sampling scratch."""
        from .scratch import ByteArena

        peak = 0
        for batch, width in shapes:
            # Post-target branch: target_logits + target_probs (deferred-norm vocabulary softmax)
            a = ByteArena(backing=None)
            a.alloc((batch * width, vocab), logits_dtype)
            a.alloc((batch, width, vocab), torch.float32)
            peak = max(peak, a.high_water)
            # Draft proposal branch (mutually exclusive with post-target): draft_logits
            if width > 1:
                b_arena = ByteArena(backing=None)
                b_arena.alloc((batch, vocab), logits_dtype)
                peak = max(peak, b_arena.high_water)
        return peak

    def decoder_scratch(self, batch: int, steps: int) -> DecoderScratch:
        key = (batch, steps)
        scratch = self._decoder_scratches.get(key)
        if scratch is None:
            if self.scratch_arena is not None:
                scratch = self.scratch_arena.decode_scratch_for(
                    batch, steps, topk_workspace=self._idx_topk_workspace
                )
            else:
                scratch = DecoderScratch.allocate(
                    self.weights.config,
                    batch * steps,
                    self.pool.backing.device,
                    decode_batch=batch,
                    decode_steps=steps,
                    is_prefill=False,
                    gemm_workspace=self._gemm_workspace,
                    side_gemm_workspace=self._side_gemm_workspace,
                    idx_logits=self._idx_logits,
                    idx_topk_workspace=self._idx_topk_workspace,
                    moe_scratch=self._moe_scratch,
                )
            self._decoder_scratches[key] = scratch
        return scratch

    def mtp_scratch(self, rows: int, *, is_draft: bool = False) -> MtpScratch:
        key = (rows, is_draft)
        scratch = self._mtp_scratches.get(key)
        if scratch is None:
            if self.scratch_arena is not None:
                scratch = self.scratch_arena.decode_mtp_scratch_for(rows, is_draft=is_draft)
            else:
                scratch = MtpScratch.allocate(rows, self.weights.config.dim, self.pool.backing.device)
            self._mtp_scratches[key] = scratch
        return scratch

    @property
    def all_scratches(self) -> tuple[object, ...]:
        return (
            *self._decoder_scratches.values(),
            *self._mtp_scratches.values(),
            *self._round_scratches,
        )


class PreparedNemoChonkRound:
    """Single-GPU NemoChonk MTP speculative round: propose, verify, commit GDP, and absorb."""

    def __init__(self, owner: SpeculativePreparation, batch: int, width: int, name: str) -> None:
        self.owner = owner
        self.batch = batch
        self.width = width
        self.name = name

        o = owner
        cfg = o.weights.config
        device = o.pool.backing.device
        blocks = o.inputs.page_tables.shape[1]
        vocab = cfg.vocab_size
        logits_dtype = torch.float32 if cfg.unemb_logits_in_fp32 else torch.bfloat16

        self.target_meta = allocate_step_metadata(
            batch * width,
            batch,
            blocks,
            device,
            is_prefill=False,
            steps_per_req=width,
        )
        arena = o.scratch_arena
        self._target_emb = arena.spec_target_emb[: batch * width] if arena is not None else None
        self._draft_emb = arena.spec_draft_emb[:batch] if arena is not None else None
        target_scratch = o.decoder_scratch(batch, width)
        self._target_gemm_ws = target_scratch.gemm_workspace
        self.target_decoder = PreparedNemoChonkDecoder(
            o.weights,
            o.pool,
            target_scratch,
            self.target_meta,
            is_prefill=False,
            batch_size=batch,
            steps_per_req=width,
            max_seq_len=o.max_seq_len,
            stream_overlap=o.stream_overlap,
            side_stream=o.side_stream,
            use_inline_csf=o.use_inline_csf,
            use_fused_finalize=o.use_fused_finalize,
            entry_embeddings=self._target_emb,
        )
        o._decoders.append(self.target_decoder)

        self._use_mxfp8_draft_head = bool(width > 1 and o.weights.draft_head_mxfp8 is not None)
        draft_logits_dtype = torch.bfloat16 if self._use_mxfp8_draft_head else logits_dtype
        if arena is not None:
            post_target = arena.spec_post_arena()
            self._target_logits_buf = post_target.alloc((batch * width, vocab), logits_dtype)
            self._target_probs_buf = post_target.alloc((batch, width, vocab), torch.float32)
            if width > 1:
                post_prop = arena.spec_post_arena()
                self._draft_logits_buf = post_prop.alloc((batch, vocab), draft_logits_dtype)
                assert arena.spec_probabilities is not None
                self._probabilities = arena.spec_probabilities.reshape(-1)[
                    : batch * (width - 1) * vocab
                ].view(batch, width - 1, vocab)
            else:
                self._draft_logits_buf = None
                self._probabilities = torch.empty((batch, 0, vocab), dtype=torch.float32, device=device)
        else:
            self._target_logits_buf = torch.empty((batch * width, vocab), dtype=logits_dtype, device=device)
            self._target_probs_buf = torch.empty((batch, width, vocab), dtype=torch.float32, device=device)
            self._draft_logits_buf = (
                torch.empty((batch, vocab), dtype=draft_logits_dtype, device=device) if width > 1 else None
            )
            self._probabilities = torch.empty((batch, width - 1, vocab), dtype=torch.float32, device=device)

        self._use_fast_target_head = bool(
            logits_dtype == torch.bfloat16
            and o.weights.output_weight.dtype == torch.bfloat16
            and 1 <= batch * width <= 32
            and cfg.dim % 128 == 0
            and vocab % 4 == 0
        )
        if self._use_fast_target_head:
            self.target_head = None
        else:
            self.target_head = UnquantizedProjection(
                target_scratch.final_hidden,
                o.weights.output_weight,
                self._target_logits_buf,
                session=o.session,
                name=f"{name}.target_head",
            ).functional(session=o.session)

        self._uses_read_only_gdp = bool(width > 1 and self.target_decoder.uses_read_only_gdp_verify)
        self.gdp_advance: PreparedGdpStateAdvance | None = None
        self.gdp_commit: PreparedGdpStateCommit | None = None
        if width > 1:
            if self._uses_read_only_gdp:
                assert (
                    target_scratch.gdp_verify_raw_qkv is not None
                    and target_scratch.gdp_verify_decay is not None
                    and target_scratch.gdp_verify_beta is not None
                )
                gdp_blocks = [blk for blk in o.weights.blocks if blk.gdp is not None]
                self.gdp_advance = PreparedGdpStateAdvance(
                    conv_states=[o.pool.gdp_state(b.spec.checkpoint_index).convolution for b in gdp_blocks],
                    state_pools=[o.pool.gdp_state(b.spec.checkpoint_index).recurrent for b in gdp_blocks],
                    conv_weights=[b.gdp.conv_weight for b in gdp_blocks],
                    a_logs=[b.gdp.a_log for b in gdp_blocks],
                    dt_biases=[b.gdp.dt_bias for b in gdp_blocks],
                    verify_raw_qkv=target_scratch.gdp_verify_raw_qkv,
                    verify_decay=target_scratch.gdp_verify_decay,
                    verify_beta=target_scratch.gdp_verify_beta,
                    lower_bound=cfg.gdp_decay_lower_bound,
                )
            else:
                self.gdp_commit = PreparedGdpStateCommit(o.pool, o.inputs.request_state_rows, batch)

        # Share one draft block table across draft_mtp and absorb_mtp (both read-only).
        self._draft_block_table = torch.full((batch, blocks), -1, dtype=torch.int32, device=device)

        # Autoregressive single-step MTP drafter (used when width > 1)
        self.draft_meta: _PreparedMtpStepBuffers | None = None
        self.draft_mtp: PreparedNemoChonkMtp | None = None
        self.draft_head = None
        self.draft_head_mxfp8: PreparedMxfp8DraftHead | None = None
        if width > 1:
            self.draft_meta = _PreparedMtpStepBuffers(
                batch, batch, blocks, device, block_table=self._draft_block_table
            )
            draft_ds = o.decoder_scratch(batch, 1)
            draft_ms = o.mtp_scratch(batch, is_draft=True)
            self.draft_mtp = PreparedNemoChonkMtp(
                o.weights,
                o.pool,
                draft_ds,
                draft_ms,
                slot_mapping=self.draft_meta.slot_mapping,
                block_table=self.draft_meta.block_table,
                requests=self.draft_meta.requests,
                positions=self.draft_meta.positions,
                seq_lens=self.draft_meta.seq_lens,
                is_padding=self.draft_meta.is_padding,
                next_n=1,
                max_seq_len=o.max_seq_len,
                use_inline_csf=o.use_inline_csf,
                use_fused_finalize=o.use_fused_finalize,
                stream_overlap=o.stream_overlap,
                side_stream=self.target_decoder.side_stream,
                cache_only=False,
            )
            assert self._draft_logits_buf is not None
            if self._use_mxfp8_draft_head:
                assert o.weights.draft_head_mxfp8 is not None
                self.draft_head_mxfp8 = PreparedMxfp8DraftHead(
                    o.weights.draft_head_mxfp8,
                    batch,
                    cfg.dim,
                    device,
                    workspace=draft_ds.gemm_workspace,
                )
            else:
                self.draft_head = UnquantizedProjection(
                    draft_ms.h_out,
                    o.weights.output_weight,
                    self._draft_logits_buf,
                    session=o.session,
                    name=f"{name}.draft_head",
                ).functional(session=o.session)

        # Post-commit MTP cache absorption over true trunk hidden states (cache_only=True)
        self.absorb_meta = _PreparedMtpStepBuffers(
            batch * width, batch, blocks, device, block_table=self._draft_block_table
        )
        absorb_ds = o.decoder_scratch(batch, width)
        absorb_ms = o.mtp_scratch(batch * width, is_draft=False)
        self.absorb_mtp = PreparedNemoChonkMtp(
            o.weights,
            o.pool,
            absorb_ds,
            absorb_ms,
            slot_mapping=self.absorb_meta.slot_mapping,
            block_table=self.absorb_meta.block_table,
            requests=self.absorb_meta.requests,
            positions=self.absorb_meta.positions,
            seq_lens=self.absorb_meta.seq_lens,
            is_padding=self.absorb_meta.is_padding,
            next_n=width,
            max_seq_len=o.max_seq_len,
            use_inline_csf=o.use_inline_csf,
            use_fused_finalize=o.use_fused_finalize,
            cache_only=True,
        )

        # Fixed-shape round metadata scratch (overwritten on every call before read).
        self._active = torch.zeros(batch, dtype=torch.bool, device=device)
        self._before = torch.zeros(batch, dtype=torch.int64, device=device)
        self._pending = torch.zeros(batch, dtype=torch.int64, device=device)
        self._base_offset = torch.zeros(batch, dtype=torch.int64, device=device)
        self._seed = torch.zeros(batch, dtype=torch.int64, device=device)
        self._gather_rows = torch.zeros(batch, dtype=torch.int64, device=device)
        self._previous = (
            arena.spec_previous[:batch]
            if arena is not None
            else torch.zeros((batch, cfg.dim), dtype=torch.bfloat16, device=device)
        )
        self._drafts = torch.zeros((batch, width - 1), dtype=torch.int64, device=device)
        self._valid = torch.zeros((batch, width - 1), dtype=torch.bool, device=device)
        self._sampled = torch.zeros(batch, dtype=torch.int64, device=device)
        self._draft_tokens = torch.zeros(batch, dtype=torch.int64, device=device)
        self._candidates = torch.zeros((batch, width), dtype=torch.int64, device=device)
        self._target_tokens = torch.zeros(batch * width, dtype=torch.int64, device=device)
        self._abs_hidden = (
            arena.spec_abs_hidden[: batch * width]
            if arena is not None
            else torch.zeros((batch * width, cfg.dim), dtype=torch.bfloat16, device=device)
        )
        o._round_scratches.extend(
            (
                self._draft_block_table,
                self.target_meta.block_table,
                self._active,
                self._before,
                self._pending,
                self._base_offset,
                self._seed,
                self._gather_rows,
                self._drafts,
                self._valid,
                self._sampled,
                self._draft_tokens,
                self._candidates,
                self._target_tokens,
                *(
                    ()
                    if arena is not None
                    else (self._previous, self._abs_hidden)
                ),
            )
        )

        if o.inputs.request_state_rows.shape[1] != 8:
            raise ValueError(
                f"expected request_state_rows width 8, got {o.inputs.request_state_rows.shape[1]}"
            )
        if o.pool.last_hidden.stride(1) != 1:
            raise ValueError("pool.last_hidden rows must be contiguous")

        # Pre-compile fused round metadata Triton kernels.
        self._begin_grid = (batch, 1, 1)
        self._begin_args = (
            o.inputs.row_slot_ids[:batch],
            o.inputs.row_generations[:batch],
            o.inputs.query_lengths[:batch],
            o.inputs.live_rows,
            o.requests.generation,
            o.requests.status,
            o.requests.error_code,
            o.requests.consumed_tokens,
            o.requests.pending_token,
            o.requests.seed.view(torch.int64),
            o.draft_offset,
            o.draft_generation,
            o.inputs.page_tables,
            o.draft_tables,
            o.inputs.request_state_rows,
            o.pool.memory_capacity,
            self.target_meta.block_table,
            self._draft_block_table,
            self._active,
            self._before,
            self._pending,
            self._base_offset,
            self._seed,
            self._gather_rows,
            o.requests.capacity,
            batch,
            width,
            blocks,
            PAGE_TOKENS,
            vocab,
            RUNNING,
            ERROR,
            _INVALID_INPUT_ERROR_CODE,
            DRAFT_RNG_DOMAIN,
            _PAGE_COPY_BLOCK,
            not self._uses_read_only_gdp,
        )
        self._begin_compiled = prepare_triton(
            _nemochonk_round_begin_kernel, self._begin_args, self._begin_grid, num_warps=4
        ).compiled

        self._draft_step_kernels: list[tuple[object, tuple]] = []
        self._draft_finish_kernels: list[tuple[object, int, int]] = []
        self._rng_update_compiled = None
        self._rng_update_args: tuple = ()
        if width > 1:
            assert self.draft_meta is not None
            block_b = max(16, triton.next_power_of_2(batch))
            dummy_bool = torch.zeros(batch, dtype=torch.bool, device=device)
            for step_idx in range(width - 1):
                step_args = (
                    self._active,
                    o.inputs.query_lengths[:batch],
                    self._before,
                    self._pending,
                    self._drafts,
                    self._draft_block_table,
                    self.draft_meta.positions,
                    self.draft_meta.requests,
                    self.draft_meta.is_padding,
                    self.draft_meta.seq_lens,
                    self.draft_meta.slot_mapping,
                    self._draft_tokens,
                    step_idx,
                    width - 1,
                    batch,
                    blocks,
                    PAGE_TOKENS,
                    block_b,
                )
                compiled_step = prepare_triton(
                    _prepare_draft_step_meta_kernel, step_args, (1, 1, 1), num_warps=1
                ).compiled
                self._draft_step_kernels.append((compiled_step, step_args))
                fin_compiled = prepare_triton(
                    _draft_step_finish_kernel,
                    (
                        self._sampled,
                        dummy_bool,
                        self.draft_meta.is_padding,
                        self._drafts,
                        self._valid,
                        step_idx,
                        width - 1,
                        batch,
                        block_b,
                    ),
                    (1, 1, 1),
                    num_warps=1,
                ).compiled
                self._draft_finish_kernels.append((fin_compiled, step_idx, block_b))

            self._rng_update_args = (
                self._active,
                o.inputs.row_slot_ids[:batch],
                self._base_offset,
                o.requests.generation,
                o.draft_offset,
                o.draft_generation,
                4 * (width - 1),
                o.requests.capacity,
                batch,
            )
            self._rng_update_compiled = prepare_triton(
                _update_draft_rng_kernel, self._rng_update_args, (batch, 1, 1), num_warps=1
            ).compiled

        has_gdp_steps = self.target_meta.gdp_step_indices is not None
        gdp_step_or_out = (
            self.target_meta.gdp_step_indices
            if has_gdp_steps
            else self.target_meta.gdp_out_indices
        )
        assert gdp_step_or_out is not None
        self._target_meta_args = (
            self._active,
            o.inputs.row_slot_ids[:batch],
            o.inputs.query_lengths[:batch],
            self._before,
            self._pending,
            self._drafts,
            o.inputs.request_state_rows,
            self.target_meta.block_table,
            self._candidates,
            self.target_meta.positions,
            self.target_meta.requests,
            self.target_meta.is_padding,
            self.target_meta.seq_lens,
            self.target_meta.slot_mapping,
            self.target_meta.gdp_init_indices,
            gdp_step_or_out,
            self._target_tokens,
            o.requests.capacity,
            batch,
            width,
            blocks,
            PAGE_TOKENS,
            has_gdp_steps,
        )
        self._target_meta_compiled = prepare_triton(
            _prepare_target_step_meta_kernel, self._target_meta_args, (batch, 1, 1), num_warps=1
        ).compiled

        dummy_counts = torch.zeros(batch, dtype=torch.int32, device=device)
        self._absorb_meta_compiled = prepare_triton(
            _prepare_absorb_meta_kernel,
            (
                self._active,
                self._before,
                dummy_counts,
                self._draft_block_table,
                self.absorb_meta.positions,
                self.absorb_meta.requests,
                self.absorb_meta.is_padding,
                self.absorb_meta.seq_lens,
                self.absorb_meta.slot_mapping,
                batch,
                width,
                blocks,
                PAGE_TOKENS,
            ),
            (batch, 1, 1),
            num_warps=1,
        ).compiled

        self._pack_hidden_grid = (batch, triton.cdiv(cfg.dim, _HIDDEN_PACK_BLOCK), 1)
        self._pack_hidden_compiled = prepare_triton(
            _pack_absorb_and_save_hidden_kernel,
            (
                self._active,
                o.inputs.row_slot_ids[:batch],
                dummy_counts,
                o.inputs.request_state_rows,
                self._previous,
                target_scratch.final_hidden,
                o.pool.last_hidden,
                self._abs_hidden,
                o.pool.last_hidden.stride(0),
                o.requests.capacity,
                batch,
                width,
                cfg.dim,
                _HIDDEN_PACK_BLOCK,
            ),
            self._pack_hidden_grid,
            num_warps=4,
        ).compiled

        # Deferred-norm vocabulary sampling / block verification / gated logprobs.
        self._draft_norm_stats = torch.zeros(
            (batch, width - 1, NORM_STATS_WORDS), dtype=torch.float32, device=device
        )
        self._target_norm_stats = torch.zeros(
            (batch, width, NORM_STATS_WORDS), dtype=torch.float32, device=device
        )
        self._target_valid = torch.zeros((batch, width), dtype=torch.bool, device=device)
        o._round_scratches.extend(
            (
                self._draft_norm_stats,
                self._target_norm_stats,
                self._target_valid,
            )
        )
        row_args = (
            o.inputs.row_slot_ids[:batch],
            o.inputs.row_generations[:batch],
            o.inputs.live_rows,
        )
        limits = o.inputs.query_lengths[:batch]
        row_offsets_ex = (
            torch.arange(batch, dtype=torch.int32, device=device) * width
            if getattr(o.requests, "grammar_delivery", None) is not None
            else None
        )
        shared_vocab = dict(
            start=0,
            runtime=None,
            session=o.session,
            coordinator=None,
            token_limits=limits,
        )

        proposals: tuple[PreparedVocabularySoftmax, ...] = ()
        if width > 1:
            assert self._draft_logits_buf is not None
            proposal = PreparedVocabularySoftmax(
                self._draft_logits_buf.view(batch, 1, vocab).expand(batch, width - 1, vocab),
                self._probabilities,
                self._valid,
                o.requests,
                *row_args,
                self._drafts,
                seeds=self._seed,
                offsets=self._base_offset,
                tokens=self._drafts,
                norm_stats=self._draft_norm_stats,
                apply_filters=False,
                name=f"{name}.proposal",
                **shared_vocab,
            )
            proposal.prepare()
            proposals = (proposal,)

        target_dist = PreparedVocabularySoftmax(
            self._target_logits_buf.view(batch, width, vocab),
            self._target_probs_buf,
            self._target_valid,
            o.requests,
            *row_args,
            self._drafts,
            apply_filters=True,
            norm_stats=self._target_norm_stats,
            row_offsets=row_offsets_ex,
            name=f"{name}.target",
            **shared_vocab,
        )
        target_dist.prepare()

        verify = PreparedVocabularyBlockVerification(
            self._probabilities,
            self._drafts,
            self._target_probs_buf,
            o.requests,
            *row_args,
            rng=o.rng,
            draft_valid=self._valid,
            target_valid=self._target_valid,
            draft_norm_stats=self._draft_norm_stats,
            target_norm_stats=self._target_norm_stats,
            name=f"{name}.verify",
            **shared_vocab,
        )
        verify.prepare()

        logprobs = PreparedVocabularyParallelLogprobs(
            self._target_logits_buf.view(batch, width, vocab),
            o.completion,
            *row_args,
            o.frame,
            vocabulary=vocab,
            offset=0,
            runtime=None,
            session=o.session,
            coordinator=None,
            name=f"{name}.logprobs",
        )
        commit = PreparedSpeculativeCommit(
            o.requests,
            verify.output,
            self._candidates,
            *row_args,
            o.completion,
            o.frame,
            o.sequence,
            logprobs=logprobs,
            rng=o.rng,
            draft_context_lag=1,
            token_limits=limits,
        )
        commit.prepare()

        target_dist.functional(session=o.session)
        for proposal in proposals:
            proposal.functional(session=o.session)
        verify.functional(session=o.session)
        commit.functional(session=o.session)

        self.operations = (target_dist, proposals, verify, commit)

    def __call__(self) -> None:
        o, b, w = self.owner, self.batch, self.width
        target_dist, proposals, verify, commit = self.operations
        device = o.inputs.token_ids.device
        dim = o.weights.config.dim
        vocab = o.weights.config.vocab_size
        blocks = o.inputs.page_tables.shape[1]
        limits = o.inputs.query_lengths[:b]
        probabilities = self._probabilities

        # Single fused launch: validate inputs, mark invalid rows, copy active KV/draft page prefixes.
        launch_triton(
            _nemochonk_round_begin_kernel,
            self._begin_compiled,
            self._begin_args,
            self._begin_grid,
            num_warps=4,
        )
        gather_rows(o.pool.last_hidden, self._gather_rows, self._previous)

        if w > 1:
            assert self.draft_mtp is not None and (
                self.draft_head is not None or self.draft_head_mxfp8 is not None
            )
            assert self._draft_logits_buf is not None
            proposal = proposals[0]
            step_gates = proposal.prepare_proposal_step_gates(
                limits, valid=self._valid, tokens=self._drafts
            )
            draft_hidden = self._previous
            for i in range(w - 1):
                compiled_step, step_args = self._draft_step_kernels[i]
                launch_triton(
                    _prepare_draft_step_meta_kernel,
                    compiled_step,
                    step_args,
                    (1, 1, 1),
                    num_warps=1,
                )
                emb = _lookup_embeddings(
                    o.weights.tok_embeddings, self._draft_tokens, out=self._draft_emb
                )
                draft_hidden = self.draft_mtp(emb, draft_hidden, cache_only=False)
                if self.draft_head_mxfp8 is not None:
                    draft_logits = self.draft_head_mxfp8.run_into(
                        draft_hidden, self._draft_logits_buf
                    ).view(b, 1, vocab)
                else:
                    assert self.draft_head is not None
                    draft_logits = self.draft_head.run_into(
                        draft_hidden, self._draft_logits_buf
                    ).view(b, 1, vocab)
                proposal.run_step(
                    i,
                    draft_logits.expand(b, w - 1, vocab),
                    self._drafts,
                    seeds=self._seed,
                    offsets=self._base_offset,
                    tokens=self._drafts,
                    probabilities=probabilities,
                    valid=self._valid,
                    norm_stats=self._draft_norm_stats,
                    token_limits=limits,
                    step_gates=step_gates,
                )

            launch_triton(
                _update_draft_rng_kernel,
                self._rng_update_compiled,
                self._rng_update_args,
                (b, 1, 1),
                num_warps=1,
            )

        # Single fused launch: populate rectangular [b, w] target metadata, candidates, and tokens.
        launch_triton(
            _prepare_target_step_meta_kernel,
            self._target_meta_compiled,
            self._target_meta_args,
            (b, 1, 1),
            num_warps=1,
        )

        gd = getattr(target_dist, "grammar_delivery", None)
        cu_i32 = None
        if gd is not None:
            from ignition.components.grammar_delivery import publish_grammar_proposals

            row_counts = torch.where(self._active, limits, 0).to(torch.int32)
            ends = row_counts.cumsum(0, dtype=torch.int32)
            cu_i32 = torch.cat((torch.zeros(1, dtype=torch.int32, device=device), ends[:-1]))
            publish_grammar_proposals(
                o.inputs.row_slot_ids[:b],
                o.inputs.row_generations[:b],
                cu_i32,
                row_counts,
                o.inputs.live_rows,
                ends[-1:],
                self._drafts,
                o.requests.generation,
                o.requests.status,
                gd.last_commit_seq,
                gd.last_emitted_count,
                gd.last_emitted_tokens,
                gd.mailbox.device_view,
                o.sequence,
            )

        target_emb = _lookup_embeddings(
            o.weights.tok_embeddings, self._target_tokens, out=self._target_emb
        )
        hidden_flat = self.target_decoder.forward_embeddings(target_emb)
        if self._use_fast_target_head:
            run_bf16_linear_into(
                hidden_flat,
                o.weights.output_weight,
                self._target_logits_buf,
                workspace=self._target_gemm_ws,
            )
            logits = self._target_logits_buf.view(b, w, vocab)
        else:
            assert self.target_head is not None
            logits_flat = self.target_head.run_into(
                hidden_flat, self._target_logits_buf, workspace=self._target_gemm_ws
            )
            logits = logits_flat.view(b, w, vocab)

        target_probs, target_valid, _ = target_dist.run(
            logits,
            self._drafts,
            probabilities=self._target_probs_buf,
            valid=self._target_valid,
            norm_stats=self._target_norm_stats,
            token_limits=limits,
            **({"row_offsets": cu_i32} if gd is not None else {}),
        )
        acceptance = verify.run(
            probabilities,
            self._drafts,
            target_probs,
            draft_valid=self._valid,
            target_valid=target_valid,
            draft_norm_stats=self._draft_norm_stats,
            target_norm_stats=self._target_norm_stats,
            token_limits=limits,
        )
        committed = commit(logits, acceptance=acceptance, inputs=self._candidates)

        # Commit accepted GDP state, save endpoint trunk hidden state, and absorb MTP caches.
        # In read-only GDP verify mode, PreparedGdpStateAdvance updates live GDP state in-place
        # on the side stream concurrently with absorb_mtp (100% disjoint memory).
        counts = committed.emitted_count
        overlap_advance = (
            self.gdp_advance is not None
            and self.target_decoder.side_stream is not None
            and self.target_decoder.fork_event is not None
            and self.target_decoder.join_event is not None
        )
        main_stream = torch.cuda.current_stream()
        if self.gdp_advance is not None:
            if overlap_advance:
                assert (
                    self.target_decoder.side_stream is not None
                    and self.target_decoder.fork_event is not None
                    and self.target_decoder.join_event is not None
                )
                self.target_decoder.fork_event.record(main_stream)
                self.target_decoder.side_stream.wait_event(self.target_decoder.fork_event)
                with torch.cuda.stream(self.target_decoder.side_stream):
                    self.gdp_advance(
                        state_rows=self.target_meta.gdp_init_indices,
                        counts=counts,
                    )
                self.target_decoder.join_event.record(self.target_decoder.side_stream)
            else:
                self.gdp_advance(
                    state_rows=self.target_meta.gdp_init_indices,
                    counts=counts,
                )
        elif self.gdp_commit is not None:
            safe = o.inputs.row_slot_ids[:b].long().clamp(0, o.requests.capacity - 1)
            self.gdp_commit(safe, counts)

        launch_triton(
            _prepare_absorb_meta_kernel,
            self._absorb_meta_compiled,
            (
                self._active,
                self._before,
                counts,
                self._draft_block_table,
                self.absorb_meta.positions,
                self.absorb_meta.requests,
                self.absorb_meta.is_padding,
                self.absorb_meta.seq_lens,
                self.absorb_meta.slot_mapping,
                b,
                w,
                blocks,
                PAGE_TOKENS,
            ),
            (b, 1, 1),
            num_warps=1,
        )
        launch_triton(
            _pack_absorb_and_save_hidden_kernel,
            self._pack_hidden_compiled,
            (
                self._active,
                o.inputs.row_slot_ids[:b],
                counts,
                o.inputs.request_state_rows,
                self._previous,
                hidden_flat,
                o.pool.last_hidden,
                self._abs_hidden,
                o.pool.last_hidden.stride(0),
                o.requests.capacity,
                b,
                w,
                dim,
                _HIDDEN_PACK_BLOCK,
            ),
            self._pack_hidden_grid,
            num_warps=4,
        )
        # Reuse target_emb directly: abs_active is a subset of target row_active, and padded rows
        # have slot_mapping == -1 so absorb_mtp(cache_only=True) skips them without state writes.
        self.absorb_mtp(target_emb, self._abs_hidden, cache_only=True)
        if overlap_advance:
            assert self.target_decoder.join_event is not None
            main_stream.wait_event(self.target_decoder.join_event)
