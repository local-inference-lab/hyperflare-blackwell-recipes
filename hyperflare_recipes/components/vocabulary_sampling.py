# SPDX-FileCopyrightText: Copyright 2026 Fraser Price
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""FP32 distributions and speculative block correction on vocabulary shards.

The compact per-rank vocabulary summaries and speculative block-acceptance
equations are adapted from Fraser Price's Apache-2.0 vocabulary-parallel
speculative sampler (src/brrr/vp_sampling.py, revision e23ec13ccbe2;
see NOTICE).

Each rank retains its probabilities and exchanges compact reduction records.
Proposal scores occupy their probability destination until normalization; only
reduction records need separate scratch. Correction tiles evaluate all prepared
positions together, sharing the selected-token prefix calculation.
"""

import torch
import triton
import triton.language as tl

from ignition.preparation.scratch import bind_scratch
from ignition.preparation.triton import launch_triton, prepare_triton
from ignition.preparation.persistent import persistent_copy, persistent_zeros
from ignition.preparation.tensor_metadata import record_numeric_tensor
from hyperflare_recipes.components.collectives import PreparedAllGather
from .markov_sampling import (
    _row_live,
    _token_noise,
    _transition_bias,
    _transition_bias_fullrow,
    RowScaledFP8MarkovWeight,
)
from .speculation import SpeculativeAcceptance, TARGET_RNG_DOMAIN, _geometry, _metadata, _tensor
from .vocabulary_logprobs import _raw_global_lse, _raw_local_statistics, _raw_tile_statistics

SUMMARY_WORDS = 32
NORM_STATS_WORDS = 4
_WORDS = tl.constexpr(SUMMARY_WORDS)
_RAW_STAT_WORD = tl.constexpr(SUMMARY_WORDS - 2)
_TARGET_DOMAIN = tl.constexpr(TARGET_RNG_DOMAIN)

DEFAULT_VERIFY_SCORE_BLOCK = 2048
ALLOWED_VERIFY_SCORE_BLOCKS = (256, 512, 1024, 2048)
DEFAULT_VERIFY_CORRECTION_BLOCK = 512
ALLOWED_VERIFY_CORRECTION_BLOCKS = (256, 512, 1024, 2048)
DEFAULT_MARKOV_BATCHED_OPT = 3
ALLOWED_MARKOV_BATCHED_OPTS = (0, 1, 2, 3)


@triton.jit
def _gpu_release_fence(EMIT_GPU_FENCE: tl.constexpr = True):
    """All-lane GPU-scope acquire-release fence before a Thread-0 atomic arrival increment.

    Triton lowers scalar ``tl.atomic_add(..., sem="acq_rel", scope="gpu")`` onto Thread 0
    only; under SM120 PTX memory-ordering rules, a preceding ``bar.sync`` orders CTA threads
    locally but does not release Threads 1..N-1's ``Partials``/``RawStats`` stores to GPU
    scope unless every writing thread executes ``fence.acq_rel.gpu`` prior to the barrier.
    ``EMIT_GPU_FENCE`` defaults to ``True`` for all GPU execution and may be set to ``False``
    explicitly by CPU Triton-interpreter unit tests where inline PTX is unsupported.
    """
    if EMIT_GPU_FENCE:
        _ = tl.inline_asm_elementwise(
            "fence.acq_rel.gpu; mov.u32 $0, 0;",
            "=r",
            args=[],
            dtype=tl.int32,
            is_pure=False,
            pack=1,
        )


@triton.jit
def _gpu_acquire_fence(EMIT_GPU_FENCE: tl.constexpr = True):
    """All-lane GPU-scope acquire-release fence after broadcasting a Thread-0 atomic arrival count.

    Triton executes scalar ``tl.atomic_add(..., sem="acq_rel", scope="gpu")`` on Thread 0 only
    and broadcasts the return value via ``bar.sync``. On SM120, Threads 1..N-1 have not acquired
    at GPU scope, so weak ``ld.global.cg`` loads in ``_reduce_row_summary_cg`` can observe stale
    ``Partials``/``RawStats`` without an all-lane ``fence.acq_rel.gpu;`` + CTA barrier.
    """
    if EMIT_GPU_FENCE:
        _ = tl.inline_asm_elementwise(
            "fence.acq_rel.gpu; mov.u32 $0, 0;",
            "=r",
            args=[],
            dtype=tl.int32,
            is_pure=False,
            pack=1,
        )
    tl.debug_barrier()


@triton.jit
def _store_neutral_summary(Summary, row, BLOCKS: tl.constexpr, RAW_TILES: tl.constexpr):
    word = tl.arange(0, _WORDS)
    record = tl.where(
        word == 0,
        -float("inf"),
        tl.where(
            word == 1,
            0.0,
            tl.where(
                word == 2,
                -float("inf"),
                tl.where(word == 3, 0.0, tl.where(word == 4, float(BLOCKS), 0.0)),
            ),
        ),
    )
    if RAW_TILES:
        record = tl.where(
            word == _RAW_STAT_WORD,
            -float("inf"),
            tl.where(word == _RAW_STAT_WORD + 1, 0.0, record),
        )
    tl.store(Summary + row * _WORDS + word, record)


@triton.jit
def _reduce_row_summary_cg(
    Partials,
    Summary,
    RawStats,
    Requested,
    Slots,
    LiveRows,
    row,
    BLOCKS: tl.constexpr,
    PAD: tl.constexpr,
    WIDTH: tl.constexpr,
    CAPACITY: tl.constexpr,
    BATCH: tl.constexpr,
    RAW_TILES: tl.constexpr,
    RAW_PAD: tl.constexpr,
    HAS_CONFIDENCE: tl.constexpr = False,
):
    PARTIAL_WORDS: tl.constexpr = 6 if HAS_CONFIDENCE else 5
    tile = tl.arange(0, PAD)
    base = Partials + row * PARTIAL_WORDS * BLOCKS + tile
    maxima = tl.load(base, tile < BLOCKS, other=-float("inf"), cache_modifier=".cg")
    weights = tl.load(base + BLOCKS, tile < BLOCKS, other=0.0, cache_modifier=".cg")
    maximum = tl.max(maxima, 0)
    origin = tl.where(tl.abs(maximum) < float("inf"), maximum, 0.0)
    scale = tl.exp(maxima - origin)
    mass = tl.sum(weights * scale, 0)
    candidates = tl.load(base + 2 * BLOCKS, tile < BLOCKS, other=-float("inf"), cache_modifier=".cg")
    selected = tl.argmax(candidates, 0, tie_break_left=True)
    ids = tl.load(base + 3 * BLOCKS, tile < BLOCKS, other=0.0, cache_modifier=".cg")
    identifier = tl.sum(tl.where(tile == selected, ids, 0.0), 0)
    bad = tl.sum(tl.load(base + 4 * BLOCKS, tile < BLOCKS, other=0.0, cache_modifier=".cg"), 0)
    word = tl.arange(0, _WORDS)
    record = tl.where(
        word == 0,
        maximum,
        tl.where(
            word == 1,
            mass,
            tl.where(word == 2, tl.max(candidates, 0), tl.where(word == 3, identifier, tl.where(word == 4, bad, 0.0))),
        ),
    )
    if HAS_CONFIDENCE:
        weights2 = tl.load(base + 5 * BLOCKS, tile < BLOCKS, other=0.0, cache_modifier=".cg")
        mass2 = tl.sum(weights2 * scale * scale, 0)
        record = tl.where(word == 5, mass2, record)
    if RAW_TILES:
        raw_maximum, raw_mass = -float("inf"), 0.0
        if _raw_logprob_requested(Requested, Slots, LiveRows, row // WIDTH, CAPACITY, BATCH):
            rtiles = tl.arange(0, RAW_PAD)
            rbase = (row * RAW_TILES + rtiles) * 2
            rmaxima = tl.load(RawStats + rbase, rtiles < RAW_TILES, other=-float("inf"), cache_modifier=".cg")
            rmasses = tl.load(RawStats + rbase + 1, rtiles < RAW_TILES, other=0.0, cache_modifier=".cg")
            raw_maximum = tl.max(rmaxima, 0)
            raw_mass = tl.sum(rmasses * tl.exp(rmaxima - tl.where(raw_maximum == -float("inf"), 0.0, raw_maximum)), 0)
        record = tl.where(
            word == _RAW_STAT_WORD,
            raw_maximum,
            tl.where(word == _RAW_STAT_WORD + 1, raw_mass, record),
        )
    tl.store(Summary + row * _WORDS + word, record)


@triton.jit
def _reduce_rows_summary_cg_2d(
    Partials,
    Summary,
    Limits,
    r_base,
    BLOCKS: tl.constexpr,
    PAD: tl.constexpr,
    ROWS_PER_CTA: tl.constexpr,
    BATCH: tl.constexpr,
    STEP: tl.constexpr,
    HAS_LIMITS: tl.constexpr,
    HAS_CONFIDENCE: tl.constexpr = False,
):
    """2D vectorized multi-row summary reduction in chunks of 2 rows (0 B stack on SM120)."""
    PARTIAL_WORDS: tl.constexpr = 6 if HAS_CONFIDENCE else 5
    tile = tl.arange(0, PAD)
    word = tl.arange(0, _WORDS)
    t_ok = tile[None, :] < BLOCKS
    for c0 in tl.static_range(0, ROWS_PER_CTA, 2):
        c_idx = c0 + tl.arange(0, 2)
        row_id = tl.minimum(r_base + c_idx, BATCH - 1)
        sub_valid = (c_idx < ROWS_PER_CTA) & (r_base + c_idx < BATCH)
        if HAS_LIMITS:
            sub_limits = tl.load(Limits + row_id, sub_valid, other=0)
            sub_active = sub_valid & (STEP < sub_limits - 1)
        else:
            sub_active = sub_valid
        if tl.sum(sub_active.to(tl.int32), 0) != 0:
            m_2d = sub_active[:, None] & t_ok
            row_off = row_id * (PARTIAL_WORDS * BLOCKS)
            base_off = row_off[:, None] + tile[None, :]
            maxima = tl.load(Partials + base_off, m_2d, other=-float("inf"), cache_modifier=".cg")
            maximum = tl.max(maxima, axis=1)
            origin = tl.where(tl.abs(maximum) < float("inf"), maximum, 0.0)
            scale = tl.exp(maxima - origin[:, None])
            weights = tl.load(Partials + base_off + BLOCKS, m_2d, other=0.0, cache_modifier=".cg")
            mass = tl.sum(weights * scale, axis=1)
            candidates = tl.load(Partials + base_off + 2 * BLOCKS, m_2d, other=-float("inf"), cache_modifier=".cg")
            cand_max, selected = tl.max(
                candidates, axis=1, return_indices=True, return_indices_tie_break_left=True,
            )
            identifier = tl.load(
                Partials + row_off + 3 * BLOCKS + selected,
                sub_active & (selected < BLOCKS),
                other=0.0,
                cache_modifier=".cg",
            )
            bad = tl.sum(tl.load(Partials + base_off + 4 * BLOCKS, m_2d, other=0.0, cache_modifier=".cg"), axis=1)
            record = tl.where(
                word[None, :] == 0,
                maximum[:, None],
                tl.where(
                    word[None, :] == 1,
                    mass[:, None],
                    tl.where(
                        word[None, :] == 2,
                        cand_max[:, None],
                        tl.where(
                            word[None, :] == 3,
                            identifier[:, None],
                            tl.where(word[None, :] == 4, bad[:, None], 0.0),
                        ),
                    ),
                ),
            )
            if HAS_CONFIDENCE:
                weights2 = tl.load(Partials + base_off + 5 * BLOCKS, m_2d, other=0.0, cache_modifier=".cg")
                mass2 = tl.sum(weights2 * scale * scale, axis=1)
                record = tl.where(word[None, :] == 5, mass2[:, None], record)
            tl.store(
                Summary + row_id[:, None] * _WORDS + word[None, :],
                record,
                tl.broadcast_to(sub_active[:, None], (2, _WORDS)),
            )


def verification_summary_words(width: int) -> int:
    """Return FP32 summary words per rank required for block verification of ``width`` columns."""
    return max(SUMMARY_WORDS, 4 * triton.next_power_of_2(int(width)))


@triton.jit
def _prepare_proposal_step_gates(
    Limits,
    Valid,
    Tokens,
    Confidence,
    StepGates,
    Slots,
    Generations,
    LiveRows,
    Generation,
    Status,
    BATCH: tl.constexpr,
    WIDTH: tl.constexpr,
    ACTIVE_STEPS: tl.constexpr,
    BATCH_PAD: tl.constexpr,
    STEP_PAD: tl.constexpr,
    CAPACITY: tl.constexpr = 1,
    RUNNING: tl.constexpr = 1,
    HAS_CONFIDENCE: tl.constexpr = False,
    HAS_LIVENESS: tl.constexpr = False,
):
    """Compute per-step proposal execution gates and clear inactive slots.

    When ``HAS_LIVENESS`` is set, non-live rows (``row >= LiveRows``, invalid
    or duplicate slots, generation mismatch, or ``Status != RUNNING``) are
    masked to zero limits (zero drafts) even if stale nonzero values remain in
    ``Limits``. Callers must still zero inactive ``token_limits`` passed to
    downstream verification so skipped proposal buffers are never read.
    """
    row = tl.arange(0, BATCH_PAD)
    step = tl.arange(0, STEP_PAD)
    row_ok = row < BATCH
    if HAS_LIVENESS:
        live_rows = tl.load(LiveRows)
        slot = tl.load(Slots + row, row_ok, other=-1).to(tl.int64)
        safe = tl.minimum(tl.maximum(slot, 0), CAPACITY - 1)
        selected = (
            row_ok
            & (row < live_rows)
            & (live_rows >= 0)
            & (live_rows <= BATCH)
            & (slot >= 0)
            & (slot < CAPACITY)
        )
        selected = selected & (
            tl.load(Generation + safe, row_ok, other=-1) == tl.load(Generations + row, row_ok, other=-2)
        )
        sharing = tl.sum((selected[None, :] & (slot[:, None] == slot[None, :])).to(tl.int32), 1)
        row_live = selected & (sharing <= 1) & (tl.load(Status + safe, row_ok, other=-1) == RUNNING)
    else:
        row_live = row_ok
    limits = tl.where(row_live, tl.load(Limits + row, row_ok, other=0), 0)
    drafts = tl.minimum(tl.maximum(limits - 1, 0), ACTIVE_STEPS)
    max_drafts = tl.max(tl.where(row_ok, drafts, 0), 0)
    gate_val = tl.where(step < max_drafts, 1, 0).to(tl.int32)
    # 4-int32 (16-byte) stride keeps every per-step gate view 16-byte aligned.
    tl.store(StepGates + step * 4, gate_val, step < ACTIVE_STEPS)
    inactive = row_ok[:, None] & (step[None, :] < WIDTH) & (step[None, :] >= drafts[:, None])
    idx = row[:, None] * WIDTH + step[None, :]
    tl.store(Valid + idx, False, mask=inactive)
    tl.store(Tokens + idx, 0, mask=inactive)
    if HAS_CONFIDENCE:
        tl.store(Confidence + idx, 0.0, mask=inactive)


@triton.jit
def _score_tiles(
    VocabularyOffset,
    Logits,
    Probabilities,
    Partials,
    Embedding,
    Head,
    HeadScale,
    Pending,
    Drafts,
    Histogram,
    Slots,
    Generations,
    LiveRows,
    Generation,
    Status,
    Params,
    TopK,
    Grammar,
    GrammarEnabled,
    Seeds,
    Offsets,
    Limits,
    SampleIndices,
    SampleLimits,
    Gate,
    logit_row_stride,
    logit_step_stride,
    hist_stride,
    mask_stride,
    Requested=None,
    RawStats=None,
    Summary=None,
    ArrivalCounts=None,
    RowOffsets=None,
    RowMaskIndex=None,
    CompactMasks=None,
    async_mask_stride=1,
    LOCAL: tl.constexpr = 1,
    VOCAB: tl.constexpr = 1,
    WIDTH: tl.constexpr = 1,
    DRAFTS: tl.constexpr = 1,
    PREFIX: tl.constexpr = 0,
    BLOCKS: tl.constexpr = 1,
    CAPACITY: tl.constexpr = 1,
    BATCH: tl.constexpr = 1,
    RUNNING: tl.constexpr = 1,
    MARKOV: tl.constexpr = False,
    RANK: tl.constexpr = 64,
    FP8: tl.constexpr = False,
    SAMPLE: tl.constexpr = False,
    STEP: tl.constexpr = 0,
    BLOCK: tl.constexpr = 256,
    HAS_LIMITS: tl.constexpr = False,
    STAGED: tl.constexpr = False,
    PARAMETERS: tl.constexpr = 6,
    PRECOMPUTED_BIAS: tl.constexpr = False,
    HAS_INDICES: tl.constexpr = False,
    MARKOV_CHUNK: tl.constexpr = 64,
    HAS_GATE: tl.constexpr = False,
    HAS_RAW_LSE: tl.constexpr = False,
    FUSE_SUMMARY: tl.constexpr = False,
    SUMMARY_PAD: tl.constexpr = 1,
    RAW_TILES: tl.constexpr = 0,
    RAW_PAD: tl.constexpr = 0,
    HAS_CONFIDENCE: tl.constexpr = False,
    EMIT_GPU_FENCE: tl.constexpr = True,
    HAS_ASYNC_GRAMMAR: tl.constexpr = False,
    HAS_ROW_OFFSETS: tl.constexpr = False,
    MAX_PACKED_ROWS: tl.constexpr = 1,
):
    if HAS_GATE:
        if tl.load(Gate) == 0:
            return
    PARTIAL_WORDS: tl.constexpr = 6 if HAS_CONFIDENCE else 5
    tile, lane_row = tl.program_id(0), tl.program_id(1)
    position = STEP if SAMPLE else lane_row % WIDTH
    request_row = lane_row if SAMPLE else lane_row // WIDTH
    partial = Partials + lane_row * PARTIAL_WORDS * BLOCKS + tile
    if not SAMPLE:
        # Early exit on inactive padded request rows (request_row >= LiveRows)
        # before loading logits/histogram/penalties or writing Probabilities.
        live_rows = tl.load(LiveRows)
        if (request_row >= live_rows) | (live_rows <= 0) | (live_rows > BATCH):
            if FUSE_SUMMARY:
                if tile == 0:
                    _store_neutral_summary(Summary, lane_row, BLOCKS, RAW_TILES)
                return
            tl.store(partial, -float("inf"))
            tl.store(partial + BLOCKS, 0.0)
            tl.store(partial + 2 * BLOCKS, -float("inf"))
            tl.store(partial + 3 * BLOCKS, 0.0)
            tl.store(partial + 4 * BLOCKS, 1.0)
            if HAS_CONFIDENCE:
                tl.store(partial + 5 * BLOCKS, 0.0)
            return
    if HAS_INDICES:
        sample_limit = tl.load(SampleLimits + request_row)
        if position >= sample_limit:
            if FUSE_SUMMARY:
                if tile == 0:
                    _store_neutral_summary(Summary, lane_row, BLOCKS, RAW_TILES)
                return
            tl.store(partial, -float("inf"))
            tl.store(partial + BLOCKS, 0.0)
            tl.store(partial + 2 * BLOCKS, -float("inf"))
            tl.store(partial + 3 * BLOCKS, 0.0)
            tl.store(partial + 4 * BLOCKS, 1.0)
            if HAS_CONFIDENCE:
                tl.store(partial + 5 * BLOCKS, 0.0)
            if HAS_RAW_LSE:
                if _raw_logprob_requested(Requested, Slots, LiveRows, request_row, CAPACITY, BATCH):
                    raw_index = (lane_row * BLOCKS + tile) * 2
                    tl.store(RawStats + raw_index, -float("inf"))
                    tl.store(RawStats + raw_index + 1, 0.0)
            return
    if HAS_LIMITS:
        limit = tl.load(Limits + request_row)
        active = (position < limit - 1) if SAMPLE else (position < limit)
        if not active:
            if FUSE_SUMMARY:
                if tile == 0:
                    _store_neutral_summary(Summary, lane_row, BLOCKS, RAW_TILES)
                return
            tl.store(partial, -float("inf"))
            tl.store(partial + BLOCKS, 0.0)
            tl.store(partial + 2 * BLOCKS, -float("inf"))
            tl.store(partial + 3 * BLOCKS, 0.0)
            tl.store(partial + 4 * BLOCKS, 1.0)
            if HAS_CONFIDENCE:
                tl.store(partial + 5 * BLOCKS, 0.0)
            if HAS_RAW_LSE:
                if _raw_logprob_requested(Requested, Slots, LiveRows, request_row, CAPACITY, BATCH):
                    raw_index = (lane_row * BLOCKS + tile) * 2
                    tl.store(RawStats + raw_index, -float("inf"))
                    tl.store(RawStats + raw_index + 1, 0.0)
            return
    vocab_offset = tl.load(VocabularyOffset)
    local_id = tile * BLOCK + tl.arange(0, BLOCK)
    global_id = vocab_offset + local_id
    present = (local_id < LOCAL) & (global_id < VOCAB)
    phys = tl.load(SampleIndices + lane_row) if HAS_INDICES else (request_row * WIDTH + position)
    if HAS_INDICES:
        value = tl.load(Logits + phys * logit_row_stride + local_id, present, other=0).to(tl.float32)
    else:
        value = tl.load(
            Logits + request_row * logit_row_stride + position * logit_step_stride + local_id, present, other=0
        ).to(tl.float32)
    if HAS_RAW_LSE:
        if _raw_logprob_requested(Requested, Slots, LiveRows, request_row, CAPACITY, BATCH):
            raw_max, raw_mass = _raw_tile_statistics(tl.where(present, value, -float("inf")))
            raw_index = (lane_row * BLOCKS + tile) * 2
            tl.store(RawStats + raw_index, raw_max)
            tl.store(RawStats + raw_index + 1, raw_mass)
    if MARKOV:
        USE_FULLROW_MARKOV: tl.constexpr = (
            (BLOCK == 64 or BLOCK == 128 or BLOCK == 256)
            and (RANK == 64 or RANK == 128 or RANK == 256)
        )
        if PRECOMPUTED_BIAS:
            # Tensor-core tiled bias [BATCH, LOCAL] computed once per step over the FP8 Markov head.
            value += tl.load(Embedding + request_row * LOCAL + local_id, present, other=0.0)
        else:
            if STAGED:
                # ``Embedding`` is the [rows, RANK] copy _stage_markov_rows made of each request's
                # predecessor row for this step; same BF16 values, read from VRAM instead of once per tile from the table.
                markov_row = request_row
            else:
                predecessor = tl.load(Pending + request_row) if STEP == 0 else tl.load(Drafts + request_row * DRAFTS + STEP - 1)
                markov_row = tl.minimum(tl.maximum(predecessor, 0), VOCAB - 1)
            if USE_FULLROW_MARKOV:
                valid_local = tl.minimum(LOCAL, tl.maximum(VOCAB - vocab_offset, 0))
                value += _transition_bias_fullrow(
                    Embedding, Head, HeadScale, markov_row, tile, local_id, present,
                    valid_local, RANK, BLOCK, FP8,
                )
            else:
                value += _transition_bias(
                    Embedding, Head, HeadScale, markov_row, local_id, present, RANK, MARKOV_CHUNK, BLOCK, FP8
                )
    slot = tl.minimum(tl.maximum(tl.load(Slots + request_row).to(tl.int64), 0), CAPACITY - 1)
    temperature = tl.load(Params + slot * PARAMETERS)
    repeat = tl.load(Params + slot * PARAMETERS + 3)
    presence = tl.load(Params + slot * PARAMETERS + 4)
    frequency = tl.load(Params + slot * PARAMETERS + 5)
    if (repeat != 1) | (presence.to(tl.int32, bitcast=True) != 0) | (frequency.to(tl.int32, bitcast=True) != 0):
        count = tl.load(Histogram + slot * hist_stride + global_id, present, other=0)
        for preceding in tl.static_range(PREFIX):
            if preceding < position:
                count += (global_id == tl.load(Drafts + request_row * DRAFTS + preceding)).to(tl.int32)
        repeated = tl.where(value > 0, tl.div_rn(value, repeat), value * repeat)
        value = tl.where(count > 0, repeated, value)
        value -= (count > 0).to(tl.float32) * presence
        value -= count.to(tl.float32) * frequency
    value = tl.div_rn(value, tl.where(temperature > 0, temperature, 1.0))
    if HAS_ASYNC_GRAMMAR:
        packed_row = (
            tl.load(RowOffsets + request_row).to(tl.int64)
            if HAS_ROW_OFFSETS
            else (request_row.to(tl.int64) * WIDTH)
        ) + position.to(tl.int64)
        row_mask_idx = tl.load(
            RowMaskIndex + packed_row,
            (packed_row >= 0) & (packed_row < MAX_PACKED_ROWS),
            other=-1,
        ).to(tl.int64)
        if row_mask_idx >= 0:
            allowed = tl.load(
                CompactMasks + row_mask_idx * async_mask_stride + global_id // 32,
                present & (row_mask_idx < MAX_PACKED_ROWS), other=0,
            )
            present &= ((allowed >> (global_id % 32)) & 1) != 0
        elif tl.load(GrammarEnabled + slot) != 0:
            allowed = tl.load(Grammar + slot * mask_stride + global_id // 32, present, other=0)
            present &= ((allowed >> (global_id % 32)) & 1) != 0
    elif tl.load(GrammarEnabled + slot) != 0:
        allowed = tl.load(Grammar + slot * mask_stride + global_id // 32, present, other=0)
        present &= ((allowed >> (global_id % 32)) & 1) != 0
    value = tl.where(present, value, -float("inf"))
    invalid = tl.sum(((value != value) | (value == float("inf"))).to(tl.int32), 0) != 0
    if tile == 0:
        invalid |= ~_row_live(Slots, Generations, LiveRows, Generation, Status, request_row, CAPACITY, BATCH, RUNNING)
    if not SAMPLE and TopK is not None:
        top_k = tl.load(TopK + slot)
        invalid |= (top_k > 0) & (top_k < VOCAB)
        invalid |= (tl.load(Params + slot * PARAMETERS + 1) != 1) | (tl.load(Params + slot * PARAMETERS + 2) != 0)
    maximum = tl.max(value, 0)
    stable_max = tl.where(tl.abs(maximum) < float("inf"), maximum, 0.0)
    exp_val = tl.exp(value - stable_max)
    mass = tl.sum(exp_val, 0)
    if HAS_CONFIDENCE:
        mass2 = tl.sum(exp_val * exp_val, 0)
    choice = value
    if SAMPLE:
        if temperature > 0:
            choice += _token_noise(tl.load(Seeds + request_row), tl.load(Offsets + request_row) + 4 * STEP, global_id)
    winner = tl.argmax(choice, 0, tie_break_left=True)
    # Scores are consumed before this same region becomes retained probabilities.
    tl.store(Probabilities + phys * LOCAL + local_id, value, local_id < LOCAL)
    tl.store(partial, maximum)
    tl.store(partial + BLOCKS, mass)
    tl.store(partial + 2 * BLOCKS, tl.max(choice, 0))
    tl.store(partial + 3 * BLOCKS, (tl.load(VocabularyOffset) + tile * BLOCK + winner).to(tl.float32))
    tl.store(partial + 4 * BLOCKS, invalid.to(tl.float32))
    if HAS_CONFIDENCE:
        tl.store(partial + 5 * BLOCKS, mass2)
    if FUSE_SUMMARY:
        _gpu_release_fence(EMIT_GPU_FENCE)
        tl.debug_barrier()
        arrived = tl.atomic_add(ArrivalCounts + lane_row, 1, sem="acq_rel", scope="gpu")
        if arrived == BLOCKS - 1:
            tl.atomic_xchg(ArrivalCounts + lane_row, 0, sem="release", scope="gpu")
            _gpu_acquire_fence(EMIT_GPU_FENCE)
            _reduce_row_summary_cg(
                Partials,
                Summary,
                RawStats,
                Requested,
                Slots,
                LiveRows,
                lane_row,
                BLOCKS,
                SUMMARY_PAD,
                WIDTH,
                CAPACITY,
                BATCH,
                RAW_TILES,
                RAW_PAD,
                HAS_CONFIDENCE,
            )


@triton.jit
def _score_tiles_markov_batched(
    VocabularyOffset,
    Logits,
    Probabilities,
    Partials,
    Embedding,
    Head,
    HeadScale,
    Pending,
    Drafts,
    Histogram,
    Slots,
    Generations,
    LiveRows,
    Generation,
    Status,
    Params,
    TopK,
    Grammar,
    GrammarEnabled,
    Seeds,
    Offsets,
    Limits,
    Gate,
    Summary,
    ArrivalCounts,
    logit_row_stride,
    logit_step_stride,
    hist_stride,
    mask_stride,
    LOCAL: tl.constexpr,
    VOCAB: tl.constexpr,
    WIDTH: tl.constexpr,
    DRAFTS: tl.constexpr,
    PREFIX: tl.constexpr,
    BLOCKS: tl.constexpr,
    CAPACITY: tl.constexpr,
    BATCH: tl.constexpr,
    RUNNING: tl.constexpr,
    MARKOV: tl.constexpr,
    RANK: tl.constexpr,
    FP8: tl.constexpr,
    SAMPLE: tl.constexpr,
    STEP: tl.constexpr,
    BLOCK: tl.constexpr,
    ROWS_PER_CTA: tl.constexpr,
    HAS_LIMITS: tl.constexpr = False,
    STAGED: tl.constexpr = False,
    PARAMETERS: tl.constexpr = 6,
    HAS_GATE: tl.constexpr = False,
    FUSE_SUMMARY: tl.constexpr = False,
    SUMMARY_PAD: tl.constexpr = 1,
    OPT_BATCHED_SUMMARY: tl.constexpr = True,
    HAS_CONFIDENCE: tl.constexpr = False,
    EMIT_GPU_FENCE: tl.constexpr = True,
):
    """Multi-row 2D-vectorized Tensor-Core Markov proposal scorer sharing Head loads across ROWS_PER_CTA requests."""
    if HAS_GATE:
        if tl.load(Gate) == 0:
            return
    PARTIAL_WORDS: tl.constexpr = 6 if HAS_CONFIDENCE else 5
    tile = tl.program_id(0)
    r_base = tl.program_id(1) * ROWS_PER_CTA
    cols = tl.arange(0, 16)
    r_idx = tl.minimum(r_base + cols, BATCH - 1)
    r_valid = (cols < ROWS_PER_CTA) & (r_base + cols < BATCH)
    if HAS_LIMITS:
        row_limits = tl.load(Limits + r_idx, r_valid, other=0)
        row_active = r_valid & (STEP < row_limits - 1)
        any_active = tl.sum(row_active.to(tl.int32), 0) != 0
        if not any_active:
            if FUSE_SUMMARY:
                if tile == 0:
                    word = tl.arange(0, _WORDS)
                    neutral = tl.where(
                        word == 0,
                        -float("inf"),
                        tl.where(
                            word == 1,
                            0.0,
                            tl.where(
                                word == 2,
                                -float("inf"),
                                tl.where(word == 3, 0.0, tl.where(word == 4, float(BLOCKS), 0.0)),
                            ),
                        ),
                    )
                    tl.store(
                        Summary + r_idx[:, None] * _WORDS + word[None, :],
                        tl.broadcast_to(neutral[None, :], (16, _WORDS)),
                        tl.broadcast_to(r_valid[:, None], (16, _WORDS)),
                    )
            else:
                part_ptrs = Partials + r_idx * (PARTIAL_WORDS * BLOCKS) + tile
                tl.store(part_ptrs, tl.full((16,), -float("inf"), tl.float32), r_valid)
                tl.store(part_ptrs + BLOCKS, tl.zeros((16,), tl.float32), r_valid)
                tl.store(part_ptrs + 2 * BLOCKS, tl.full((16,), -float("inf"), tl.float32), r_valid)
                tl.store(part_ptrs + 3 * BLOCKS, tl.zeros((16,), tl.float32), r_valid)
                tl.store(part_ptrs + 4 * BLOCKS, tl.full((16,), 1.0, tl.float32), r_valid)
                if HAS_CONFIDENCE:
                    tl.store(part_ptrs + 5 * BLOCKS, tl.zeros((16,), tl.float32), r_valid)
            return
    else:
        row_active = r_valid

    raw_slots = tl.load(Slots + r_idx, r_valid, other=0)
    slots = tl.minimum(tl.maximum(raw_slots, 0), CAPACITY - 1)
    invalid_live = tl.zeros((16,), dtype=tl.int1)
    if BATCH >= 16:
        if tile == 0:
            live_rows = tl.load(LiveRows)
            live_ok = (live_rows >= 0) & (live_rows <= BATCH)
            my_sel = (
                r_valid
                & live_ok
                & (r_idx < live_rows)
                & (raw_slots >= 0)
                & (raw_slots < CAPACITY)
                & (tl.load(Generation + slots, r_valid, other=-1) == tl.load(Generations + r_idx, r_valid, other=-2))
            )
            sharing = tl.zeros((16,), dtype=tl.int32)
            for o_base in tl.static_range(0, BATCH, 16):
                o_idx = tl.minimum(o_base + cols, BATCH - 1)
                o_valid = (o_base + cols) < BATCH
                o_slot = tl.load(Slots + o_idx, o_valid, other=-1)
                o_safe = tl.minimum(tl.maximum(o_slot, 0), CAPACITY - 1)
                o_sel = (
                    o_valid
                    & live_ok
                    & (o_idx < live_rows)
                    & (o_slot >= 0)
                    & (o_slot < CAPACITY)
                    & (tl.load(Generation + o_safe, o_valid, other=-1) == tl.load(Generations + o_idx, o_valid, other=-2))
                )
                sharing += tl.sum((o_sel[:, None] & (o_slot[:, None] == raw_slots[None, :])).to(tl.int32), axis=0)
            row_live = my_sel & (sharing <= 1) & (tl.load(Status + slots, r_valid, other=-1) == RUNNING)
            invalid_live = ~row_live

    vocab_offset = tl.load(VocabularyOffset)
    local_id = tile * BLOCK + tl.arange(0, BLOCK)
    global_id = vocab_offset + local_id
    present_base = (local_id < LOCAL) & (global_id < VOCAB)

    if STAGED:
        embed_row_off = r_idx * RANK
    else:
        if STEP == 0:
            preds = tl.load(Pending + r_idx, r_valid, other=0)
        else:
            preds = tl.load(Drafts + r_idx * DRAFTS + STEP - 1, r_valid, other=0)
        embed_row_off = tl.minimum(tl.maximum(preds, 0), VOCAB - 1).to(tl.int64) * RANK

    acc = tl.zeros((BLOCK, 16), dtype=tl.float32)
    for start in range(0, RANK, 64):
        col_k = start + tl.arange(0, 64)
        w = tl.load(
            Head + local_id[:, None] * RANK + col_k[None, :],
            present_base[:, None],
            other=0.0,
            eviction_policy="evict_last",
        ).to(tl.bfloat16)
        e = tl.load(
            Embedding + embed_row_off[None, :] + col_k[:, None],
            r_valid[None, :],
            other=0.0,
        ).to(tl.bfloat16)
        acc = tl.dot(w, e, acc, out_dtype=tl.float32)

    if FP8:
        scale = tl.load(HeadScale + local_id, present_base, other=0.0).to(tl.float32)
        acc = acc * scale[:, None]

    logits_ptrs = (
        Logits
        + r_idx[None, :].to(tl.int64) * logit_row_stride
        + STEP * logit_step_stride
        + local_id[:, None]
    )
    value = tl.load(logits_ptrs, present_base[:, None] & row_active[None, :], other=0.0).to(tl.float32) + acc

    params_base = Params + slots * PARAMETERS
    temperature = tl.load(params_base, row_active, other=1.0)
    repeat = tl.load(params_base + 3, row_active, other=1.0)
    presence = tl.load(params_base + 4, row_active, other=0.0)
    frequency = tl.load(params_base + 5, row_active, other=0.0)
    has_penalty = row_active & (
        (repeat != 1.0)
        | (presence.to(tl.int32, bitcast=True) != 0)
        | (frequency.to(tl.int32, bitcast=True) != 0)
    )
    if tl.sum(has_penalty.to(tl.int32), 0) != 0:
        hist_ptrs = Histogram + slots[None, :].to(tl.int64) * hist_stride + global_id[:, None]
        count = tl.load(hist_ptrs, present_base[:, None] & has_penalty[None, :], other=0)
        for preceding in tl.static_range(PREFIX):
            if preceding < STEP:
                prev_tok = tl.load(Drafts + r_idx * DRAFTS + preceding, has_penalty, other=-1)
                count += (global_id[:, None] == prev_tok[None, :]).to(tl.int32)
        inv_repeat = tl.div_rn(1.0, repeat)
        repeated = tl.where(value > 0, value * inv_repeat[None, :], value * repeat[None, :])
        penalized = tl.where(count > 0, repeated, value)
        penalized -= (count > 0).to(tl.float32) * presence[None, :]
        penalized -= count.to(tl.float32) * frequency[None, :]
        value = tl.where(has_penalty[None, :], penalized, value)

    safe_temp = tl.where(temperature > 0, temperature, 1.0)
    inv_temp = tl.div_rn(1.0, safe_temp)
    value = value * inv_temp[None, :]

    present = tl.broadcast_to(present_base[:, None], (BLOCK, 16))
    gram_on = row_active & (tl.load(GrammarEnabled + slots, row_active, other=0) != 0)
    if tl.sum(gram_on.to(tl.int32), 0) != 0:
        gram_ptrs = Grammar + slots[None, :].to(tl.int64) * mask_stride + (global_id // 32)[:, None]
        allowed = tl.load(gram_ptrs, present_base[:, None] & gram_on[None, :], other=0)
        bit_ok = ((allowed >> (global_id % 32)[:, None]) & 1) != 0
        present = present & tl.where(gram_on[None, :], bit_ok, True)

    value = tl.where(present, value, -float("inf"))
    prob_ptrs = Probabilities + (r_idx[None, :].to(tl.int64) * WIDTH + STEP) * LOCAL + local_id[:, None]
    tl.store(prob_ptrs, value, (local_id[:, None] < LOCAL) & row_active[None, :], cache_modifier=".cs")

    invalid = tl.sum(((value != value) | (value == float("inf"))).to(tl.int32), axis=0) != 0
    if BATCH >= 16:
        invalid = invalid | invalid_live
    else:
        if tile == 0:
            live_rows = tl.load(LiveRows)
            live_ok = (live_rows >= 0) & (live_rows <= BATCH)
            my_sel = (
                r_valid
                & live_ok
                & (r_idx < live_rows)
                & (raw_slots >= 0)
                & (raw_slots < CAPACITY)
                & (tl.load(Generation + slots, r_valid, other=-1) == tl.load(Generations + r_idx, r_valid, other=-2))
            )
            sharing = tl.zeros((16,), dtype=tl.int32)
            for o_base in tl.static_range(0, BATCH, 16):
                o_idx = tl.minimum(o_base + cols, BATCH - 1)
                o_valid = (o_base + cols) < BATCH
                o_slot = tl.load(Slots + o_idx, o_valid, other=-1)
                o_safe = tl.minimum(tl.maximum(o_slot, 0), CAPACITY - 1)
                o_sel = (
                    o_valid
                    & live_ok
                    & (o_idx < live_rows)
                    & (o_slot >= 0)
                    & (o_slot < CAPACITY)
                    & (tl.load(Generation + o_safe, o_valid, other=-1) == tl.load(Generations + o_idx, o_valid, other=-2))
                )
                sharing += tl.sum((o_sel[:, None] & (o_slot[:, None] == raw_slots[None, :])).to(tl.int32), axis=0)
            row_live = my_sel & (sharing <= 1) & (tl.load(Status + slots, r_valid, other=-1) == RUNNING)
            invalid = invalid | (~row_live)
    if not SAMPLE:
        top_k = tl.load(TopK + slots, row_active, other=0)
        invalid = invalid | ((top_k > 0) & (top_k < VOCAB))
        invalid = invalid | (tl.load(params_base + 1, row_active, other=1.0) != 1) | (
            tl.load(params_base + 2, row_active, other=0.0) != 0
        )

    maximum = tl.max(value, axis=0)
    stable_max = tl.where(tl.abs(maximum) < float("inf"), maximum, 0.0)
    exp_val = tl.exp(value - stable_max[None, :])
    mass = tl.sum(exp_val, axis=0)
    if HAS_CONFIDENCE:
        mass2 = tl.sum(exp_val * exp_val, axis=0)
    if SAMPLE:
        stochastic = row_active & (temperature > 0)
        if tl.sum(stochastic.to(tl.int32), 0) != 0:
            seeds = tl.load(Seeds + r_idx, row_active, other=0)
            offsets = tl.load(Offsets + r_idx, row_active, other=0) + 4 * STEP
            noise = _token_noise(
                tl.broadcast_to(seeds[None, :], (BLOCK, 16)),
                tl.broadcast_to(offsets[None, :], (BLOCK, 16)),
                tl.broadcast_to(global_id[:, None], (BLOCK, 16)),
            )
            choice = tl.where(stochastic[None, :], value + noise, value)
        else:
            choice = value
    else:
        choice = value
    choice_max, winner = tl.max(choice, axis=0, return_indices=True, return_indices_tie_break_left=True)

    part_ptrs = Partials + r_idx * (PARTIAL_WORDS * BLOCKS) + tile
    out_max = tl.where(row_active, maximum, -float("inf"))
    out_mass = tl.where(row_active, mass, 0.0)
    out_cmax = tl.where(row_active, choice_max, -float("inf"))
    out_win = tl.where(row_active, (vocab_offset + tile * BLOCK + winner).to(tl.float32), 0.0)
    out_inv = tl.where(row_active, invalid.to(tl.float32), 1.0)
    part_mask = row_active if FUSE_SUMMARY else r_valid
    tl.store(part_ptrs, out_max, part_mask)
    tl.store(part_ptrs + BLOCKS, out_mass, part_mask)
    tl.store(part_ptrs + 2 * BLOCKS, out_cmax, part_mask)
    tl.store(part_ptrs + 3 * BLOCKS, out_win, part_mask)
    tl.store(part_ptrs + 4 * BLOCKS, out_inv, part_mask)
    if HAS_CONFIDENCE:
        out_mass2 = tl.where(row_active, mass2, 0.0)
        tl.store(part_ptrs + 5 * BLOCKS, out_mass2, part_mask)

    if FUSE_SUMMARY:
        if HAS_LIMITS and tile == 0:
            inactive_mask = r_valid & (~row_active)
            if tl.sum(inactive_mask.to(tl.int32), 0) != 0:
                word = tl.arange(0, _WORDS)
                neutral = tl.where(
                    word == 0,
                    -float("inf"),
                    tl.where(
                        word == 1,
                        0.0,
                        tl.where(
                            word == 2,
                            -float("inf"),
                            tl.where(word == 3, 0.0, tl.where(word == 4, float(BLOCKS), 0.0)),
                        ),
                    ),
                )
                tl.store(
                    Summary + r_idx[:, None] * _WORDS + word[None, :],
                    tl.broadcast_to(neutral[None, :], (16, _WORDS)),
                    tl.broadcast_to(inactive_mask[:, None], (16, _WORDS)),
                )
        _gpu_release_fence(EMIT_GPU_FENCE)
        tl.debug_barrier()
        if OPT_BATCHED_SUMMARY:
            group_id = tl.program_id(1)
            arrived = tl.atomic_add(ArrivalCounts + group_id, 1, sem="acq_rel", scope="gpu")
            if arrived == BLOCKS - 1:
                tl.atomic_xchg(ArrivalCounts + group_id, 0, sem="release", scope="gpu")
                _gpu_acquire_fence(EMIT_GPU_FENCE)
                _reduce_rows_summary_cg_2d(
                    Partials,
                    Summary,
                    Limits,
                    r_base,
                    BLOCKS,
                    SUMMARY_PAD,
                    ROWS_PER_CTA,
                    BATCH,
                    STEP,
                    HAS_LIMITS,
                    HAS_CONFIDENCE,
                )
        else:
            arrived = tl.atomic_add(ArrivalCounts + r_idx, 1, mask=row_active, sem="acq_rel", scope="gpu")
            done = row_active & (arrived == BLOCKS - 1)
            done_bits = tl.sum(tl.where(done, 1 << cols, 0), 0)
            if done_bits != 0:
                tl.atomic_xchg(ArrivalCounts + r_idx, 0, mask=done, sem="release", scope="gpu")
                _gpu_acquire_fence(EMIT_GPU_FENCE)
                for i in range(ROWS_PER_CTA):
                    if (done_bits & (1 << i)) != 0:
                        _reduce_row_summary_cg(
                            Partials,
                            Summary,
                            None,
                            None,
                            None,
                            None,
                            r_base + i,
                            BLOCKS,
                            SUMMARY_PAD,
                            WIDTH,
                            CAPACITY,
                            BATCH,
                            0,
                            0,
                            HAS_CONFIDENCE,
                        )


@triton.jit
def _score_tiles_markov_batched_t(
    VocabularyOffset,
    Logits,
    Probabilities,
    Partials,
    Embedding,
    Head,
    HeadScale,
    Pending,
    Drafts,
    Histogram,
    Slots,
    Generations,
    LiveRows,
    Generation,
    Status,
    Params,
    TopK,
    Grammar,
    GrammarEnabled,
    Seeds,
    Offsets,
    Limits,
    Gate,
    Summary,
    ArrivalCounts,
    logit_row_stride,
    logit_step_stride,
    hist_stride,
    mask_stride,
    LOCAL: tl.constexpr,
    VOCAB: tl.constexpr,
    WIDTH: tl.constexpr,
    DRAFTS: tl.constexpr,
    PREFIX: tl.constexpr,
    BLOCKS: tl.constexpr,
    CAPACITY: tl.constexpr,
    BATCH: tl.constexpr,
    RUNNING: tl.constexpr,
    MARKOV: tl.constexpr,
    RANK: tl.constexpr,
    FP8: tl.constexpr,
    SAMPLE: tl.constexpr,
    STEP: tl.constexpr,
    BLOCK: tl.constexpr,
    ROWS_PER_CTA: tl.constexpr,
    HAS_LIMITS: tl.constexpr = False,
    STAGED: tl.constexpr = False,
    PARAMETERS: tl.constexpr = 6,
    HAS_GATE: tl.constexpr = False,
    FUSE_SUMMARY: tl.constexpr = False,
    SUMMARY_PAD: tl.constexpr = 1,
    OPT_BATCHED_SUMMARY: tl.constexpr = True,
    HAS_CONFIDENCE: tl.constexpr = False,
    EMIT_GPU_FENCE: tl.constexpr = True,
):
    """Transposed ``(16, BLOCK=128)`` Tensor-Core Markov proposal scorer (OPT=3).

    Uses ``tl.dot(e, tl.trans(w))`` so ``Logits``, ``Probabilities``, ``Histogram``, and ``Grammar``
    accesses are 100% coalesced along the inner vocab dimension, ``axis=1`` reductions are warp-local
    (zero shared-memory reduction barriers), and hoisted ``tile==0`` liveness + int32 indexing keep
    stack usage strictly 0 B across all specializations.
    """
    if HAS_GATE:
        if tl.load(Gate) == 0:
            return
    PARTIAL_WORDS: tl.constexpr = 6 if HAS_CONFIDENCE else 5
    tile = tl.program_id(0)
    r_base = tl.program_id(1) * ROWS_PER_CTA
    rows = tl.arange(0, 16)
    r_idx = tl.minimum(r_base + rows, BATCH - 1)
    r_valid = (rows < ROWS_PER_CTA) & (r_base + rows < BATCH)
    if HAS_LIMITS:
        row_limits = tl.load(Limits + r_idx, r_valid, other=0)
        row_active = r_valid & (STEP < row_limits - 1)
        any_active = tl.sum(row_active.to(tl.int32), 0) != 0
        if not any_active:
            if FUSE_SUMMARY:
                if tile == 0:
                    word = tl.arange(0, _WORDS)
                    neutral = tl.where(
                        word == 0,
                        -float("inf"),
                        tl.where(
                            word == 1,
                            0.0,
                            tl.where(
                                word == 2,
                                -float("inf"),
                                tl.where(word == 3, 0.0, tl.where(word == 4, float(BLOCKS), 0.0)),
                            ),
                        ),
                    )
                    tl.store(
                        Summary + r_idx[:, None] * _WORDS + word[None, :],
                        tl.broadcast_to(neutral[None, :], (16, _WORDS)),
                        tl.broadcast_to(r_valid[:, None], (16, _WORDS)),
                    )
            else:
                part_ptrs = Partials + r_idx * (PARTIAL_WORDS * BLOCKS) + tile
                tl.store(part_ptrs, tl.full((16,), -float("inf"), tl.float32), r_valid)
                tl.store(part_ptrs + BLOCKS, tl.zeros((16,), tl.float32), r_valid)
                tl.store(part_ptrs + 2 * BLOCKS, tl.full((16,), -float("inf"), tl.float32), r_valid)
                tl.store(part_ptrs + 3 * BLOCKS, tl.zeros((16,), tl.float32), r_valid)
                tl.store(part_ptrs + 4 * BLOCKS, tl.full((16,), 1.0, tl.float32), r_valid)
                if HAS_CONFIDENCE:
                    tl.store(part_ptrs + 5 * BLOCKS, tl.zeros((16,), tl.float32), r_valid)
            return
    else:
        row_active = r_valid

    raw_slots = tl.load(Slots + r_idx, r_valid, other=0)
    slots = tl.minimum(tl.maximum(raw_slots, 0), CAPACITY - 1)
    invalid_live = tl.zeros((16,), dtype=tl.int1)
    if tile == 0:
        live_rows = tl.load(LiveRows)
        live_ok = (live_rows >= 0) & (live_rows <= BATCH)
        my_sel = (
            r_valid
            & live_ok
            & (r_idx < live_rows)
            & (raw_slots >= 0)
            & (raw_slots < CAPACITY)
            & (tl.load(Generation + slots, r_valid, other=-1) == tl.load(Generations + r_idx, r_valid, other=-2))
        )
        sharing = tl.zeros((16,), dtype=tl.int32)
        for o_base in tl.static_range(0, BATCH, 16):
            o_idx = tl.minimum(o_base + rows, BATCH - 1)
            o_valid = (o_base + rows) < BATCH
            o_slot = tl.load(Slots + o_idx, o_valid, other=-1)
            o_safe = tl.minimum(tl.maximum(o_slot, 0), CAPACITY - 1)
            o_sel = (
                o_valid
                & live_ok
                & (o_idx < live_rows)
                & (o_slot >= 0)
                & (o_slot < CAPACITY)
                & (tl.load(Generation + o_safe, o_valid, other=-1) == tl.load(Generations + o_idx, o_valid, other=-2))
            )
            sharing += tl.sum((o_sel[:, None] & (o_slot[:, None] == raw_slots[None, :])).to(tl.int32), axis=0)
        row_live = my_sel & (sharing <= 1) & (tl.load(Status + slots, r_valid, other=-1) == RUNNING)
        invalid_live = ~row_live

    vocab_offset = tl.load(VocabularyOffset)
    local_id = tile * BLOCK + tl.arange(0, BLOCK)
    global_id = vocab_offset + local_id
    present_base = (local_id < LOCAL) & (global_id < VOCAB)

    if STAGED:
        embed_row_off = r_idx * RANK
    else:
        if STEP == 0:
            preds = tl.load(Pending + r_idx, r_valid, other=0)
        else:
            preds = tl.load(Drafts + r_idx * DRAFTS + STEP - 1, r_valid, other=0)
        embed_row_off = tl.minimum(tl.maximum(preds, 0), VOCAB - 1).to(tl.int64) * RANK

    acc = tl.zeros((16, BLOCK), dtype=tl.float32)
    for start in range(0, RANK, 64):
        col_k = start + tl.arange(0, 64)
        e = tl.load(
            Embedding + embed_row_off[:, None] + col_k[None, :],
            r_valid[:, None],
            other=0.0,
        ).to(tl.bfloat16)
        w = tl.load(
            Head + local_id[:, None] * RANK + col_k[None, :],
            present_base[:, None],
            other=0.0,
            eviction_policy="evict_last",
        ).to(tl.bfloat16)
        acc = tl.dot(e, tl.trans(w), acc, out_dtype=tl.float32)

    if FP8:
        scale = tl.load(HeadScale + local_id, present_base, other=0.0).to(tl.float32)
        acc = acc * scale[None, :]

    logits_ptrs = (
        Logits
        + r_idx[:, None].to(tl.int64) * logit_row_stride
        + STEP * logit_step_stride
        + local_id[None, :]
    )
    value = tl.load(logits_ptrs, row_active[:, None] & present_base[None, :], other=0.0).to(tl.float32) + acc

    params_base = Params + slots * PARAMETERS
    temperature = tl.load(params_base, row_active, other=1.0)
    repeat = tl.load(params_base + 3, row_active, other=1.0)
    presence = tl.load(params_base + 4, row_active, other=0.0)
    frequency = tl.load(params_base + 5, row_active, other=0.0)
    has_penalty = row_active & (
        (repeat != 1.0)
        | (presence.to(tl.int32, bitcast=True) != 0)
        | (frequency.to(tl.int32, bitcast=True) != 0)
    )
    if tl.sum(has_penalty.to(tl.int32), 0) != 0:
        hist_ptrs = Histogram + slots[:, None].to(tl.int64) * hist_stride + global_id[None, :]
        count = tl.load(hist_ptrs, has_penalty[:, None] & present_base[None, :], other=0)
        for preceding in tl.static_range(PREFIX):
            if preceding < STEP:
                prev_tok = tl.load(Drafts + r_idx * DRAFTS + preceding, has_penalty, other=-1)
                count += (global_id[None, :] == prev_tok[:, None]).to(tl.int32)
        inv_repeat = tl.div_rn(1.0, repeat)
        repeated = tl.where(value > 0, value * inv_repeat[:, None], value * repeat[:, None])
        penalized = tl.where(count > 0, repeated, value)
        penalized -= (count > 0).to(tl.float32) * presence[:, None]
        penalized -= count.to(tl.float32) * frequency[:, None]
        value = tl.where(has_penalty[:, None], penalized, value)

    safe_temp = tl.where(temperature > 0, temperature, 1.0)
    inv_temp = tl.div_rn(1.0, safe_temp)
    value = value * inv_temp[:, None]

    present = tl.broadcast_to(present_base[None, :], (16, BLOCK))
    gram_on = row_active & (tl.load(GrammarEnabled + slots, row_active, other=0) != 0)
    if tl.sum(gram_on.to(tl.int32), 0) != 0:
        gram_ptrs = Grammar + slots[:, None].to(tl.int64) * mask_stride + (global_id // 32)[None, :]
        allowed = tl.load(gram_ptrs, gram_on[:, None] & present_base[None, :], other=0)
        bit_ok = ((allowed >> (global_id % 32)[None, :]) & 1) != 0
        present = present & tl.where(gram_on[:, None], bit_ok, True)

    value = tl.where(present, value, -float("inf"))
    prob_ptrs = Probabilities + (r_idx[:, None].to(tl.int64) * WIDTH + STEP) * LOCAL + local_id[None, :]
    tl.store(prob_ptrs, value, row_active[:, None] & (local_id[None, :] < LOCAL), cache_modifier=".cs")

    invalid = (tl.sum(((value != value) | (value == float("inf"))).to(tl.int32), axis=1) != 0) | invalid_live
    if not SAMPLE:
        top_k = tl.load(TopK + slots, row_active, other=0)
        invalid = invalid | ((top_k > 0) & (top_k < VOCAB))
        invalid = invalid | (tl.load(params_base + 1, row_active, other=1.0) != 1) | (
            tl.load(params_base + 2, row_active, other=0.0) != 0
        )

    maximum = tl.max(value, axis=1)
    stable_max = tl.where(tl.abs(maximum) < float("inf"), maximum, 0.0)
    exp_val = tl.exp(value - stable_max[:, None])
    mass = tl.sum(exp_val, axis=1)
    if HAS_CONFIDENCE:
        mass2 = tl.sum(exp_val * exp_val, axis=1)
    if SAMPLE:
        stochastic = row_active & (temperature > 0)
        if tl.sum(stochastic.to(tl.int32), 0) != 0:
            seeds = tl.load(Seeds + r_idx, row_active, other=0)
            offsets = tl.load(Offsets + r_idx, row_active, other=0) + 4 * STEP
            noise = _token_noise(
                tl.broadcast_to(seeds[:, None], (16, BLOCK)),
                tl.broadcast_to(offsets[:, None], (16, BLOCK)),
                tl.broadcast_to(global_id[None, :], (16, BLOCK)),
            )
            choice = tl.where(stochastic[:, None], value + noise, value)
        else:
            choice = value
    else:
        choice = value
    choice_max, winner = tl.max(choice, axis=1, return_indices=True, return_indices_tie_break_left=True)

    part_ptrs = Partials + r_idx * (PARTIAL_WORDS * BLOCKS) + tile
    out_max = tl.where(row_active, maximum, -float("inf"))
    out_mass = tl.where(row_active, mass, 0.0)
    out_cmax = tl.where(row_active, choice_max, -float("inf"))
    out_win = tl.where(row_active, (vocab_offset + tile * BLOCK + winner).to(tl.float32), 0.0)
    out_inv = tl.where(row_active, invalid.to(tl.float32), 1.0)
    part_mask = row_active if FUSE_SUMMARY else r_valid
    tl.store(part_ptrs, out_max, part_mask)
    tl.store(part_ptrs + BLOCKS, out_mass, part_mask)
    tl.store(part_ptrs + 2 * BLOCKS, out_cmax, part_mask)
    tl.store(part_ptrs + 3 * BLOCKS, out_win, part_mask)
    tl.store(part_ptrs + 4 * BLOCKS, out_inv, part_mask)
    if HAS_CONFIDENCE:
        out_mass2 = tl.where(row_active, mass2, 0.0)
        tl.store(part_ptrs + 5 * BLOCKS, out_mass2, part_mask)

    if FUSE_SUMMARY:
        if HAS_LIMITS and tile == 0:
            inactive_mask = r_valid & (~row_active)
            if tl.sum(inactive_mask.to(tl.int32), 0) != 0:
                word = tl.arange(0, _WORDS)
                neutral = tl.where(
                    word == 0,
                    -float("inf"),
                    tl.where(
                        word == 1,
                        0.0,
                        tl.where(
                            word == 2,
                            -float("inf"),
                            tl.where(word == 3, 0.0, tl.where(word == 4, float(BLOCKS), 0.0)),
                        ),
                    ),
                )
                tl.store(
                    Summary + r_idx[:, None] * _WORDS + word[None, :],
                    tl.broadcast_to(neutral[None, :], (16, _WORDS)),
                    tl.broadcast_to(inactive_mask[:, None], (16, _WORDS)),
                )
        _gpu_release_fence(EMIT_GPU_FENCE)
        tl.debug_barrier()
        if OPT_BATCHED_SUMMARY:
            group_id = tl.program_id(1)
            arrived = tl.atomic_add(ArrivalCounts + group_id, 1, sem="acq_rel", scope="gpu")
            if arrived == BLOCKS - 1:
                tl.atomic_xchg(ArrivalCounts + group_id, 0, sem="release", scope="gpu")
                _gpu_acquire_fence(EMIT_GPU_FENCE)
                _reduce_rows_summary_cg_2d(
                    Partials,
                    Summary,
                    Limits,
                    r_base,
                    BLOCKS,
                    SUMMARY_PAD,
                    ROWS_PER_CTA,
                    BATCH,
                    STEP,
                    HAS_LIMITS,
                    HAS_CONFIDENCE,
                )
        else:
            arrived = tl.atomic_add(ArrivalCounts + r_idx, 1, mask=row_active, sem="acq_rel", scope="gpu")
            done = row_active & (arrived == BLOCKS - 1)
            done_bits = tl.sum(tl.where(done, 1 << rows, 0), 0)
            if done_bits != 0:
                tl.atomic_xchg(ArrivalCounts + r_idx, 0, mask=done, sem="release", scope="gpu")
                _gpu_acquire_fence(EMIT_GPU_FENCE)
                for i in range(ROWS_PER_CTA):
                    if (done_bits & (1 << i)) != 0:
                        _reduce_row_summary_cg(
                            Partials,
                            Summary,
                            None,
                            None,
                            None,
                            None,
                            r_base + i,
                            BLOCKS,
                            SUMMARY_PAD,
                            WIDTH,
                            CAPACITY,
                            BATCH,
                            0,
                            0,
                            HAS_CONFIDENCE,
                        )


@triton.jit
def _stage_markov_rows(
    Embedding,
    Pending,
    Drafts,
    Staged,
    Gate,
    DRAFTS: tl.constexpr,
    VOCAB: tl.constexpr,
    RANK: tl.constexpr,
    RANK_PAD: tl.constexpr,
    STEP: tl.constexpr,
    HAS_GATE: tl.constexpr = False,
):
    """Copy each request's Markov predecessor row from the embedding table (often host-parked) into VRAM."""
    if HAS_GATE:
        if tl.load(Gate) == 0:
            return
    row = tl.program_id(0)
    predecessor = tl.load(Pending + row) if STEP == 0 else tl.load(Drafts + row * DRAFTS + STEP - 1)
    predecessor = tl.minimum(tl.maximum(predecessor, 0), VOCAB - 1).to(tl.int64)
    column = tl.arange(0, RANK_PAD)
    inside = column < RANK
    tl.store(Staged + row * RANK + column, tl.load(Embedding + predecessor * RANK + column, inside), inside)


@triton.jit
def _extract_and_stage_markov(
    Gathered,
    Valid,
    Tokens,
    Embedding,
    StagedNext,
    Limits,
    Slots,
    Generations,
    LiveRows,
    Generation,
    Status,
    Gate,
    VocabularyOffset,
    NormStats,
    Confidence=None,
    Params=None,
    VOCAB: tl.constexpr = 1,
    WIDTH: tl.constexpr = 1,
    STEP: tl.constexpr = 0,
    WORLD: tl.constexpr = 1,
    CAPACITY: tl.constexpr = 1,
    BATCH: tl.constexpr = 1,
    RUNNING: tl.constexpr = 1,
    RANK_PAD: tl.constexpr = 1,
    STAGE_NEXT: tl.constexpr = False,
    RANK: tl.constexpr = 1,
    EMBED_PAD: tl.constexpr = 1,
    HAS_LIMITS: tl.constexpr = False,
    HAS_GATE: tl.constexpr = False,
    LOCAL: tl.constexpr = 1,
    WRITE_NORM_STATS: tl.constexpr = False,
    HAS_CONFIDENCE: tl.constexpr = False,
    PARAMETERS: tl.constexpr = 6,
):
    """Extract the sampled draft token for ``STEP`` directly from the gathered summary, optionally
    copy its Markov embedding row into ``StagedNext`` and/or record compact per-step normalization
    statistics ``[max, total, local_mass, token]`` so downstream verification normalizes raw scores
    on-the-fly without a full-vocabulary DRAM read+write pass.
    """
    if HAS_GATE:
        if tl.load(Gate) == 0:
            return
    row = tl.program_id(0)
    rank = tl.arange(0, RANK_PAD)
    records = Gathered + (row * WORLD + rank) * _WORDS
    maxima = tl.load(records, rank < WORLD, other=-float("inf"))
    masses = tl.load(records + 1, rank < WORLD, other=0.0)
    maximum = tl.max(maxima, 0)
    origin = tl.where(tl.abs(maximum) < float("inf"), maximum, 0.0)
    scale = tl.exp(maxima - origin)
    total = tl.sum(masses * scale, 0)
    invalid = tl.sum(tl.load(records + 4, rank < WORLD, other=0.0), 0)
    row_live = _row_live(Slots, Generations, LiveRows, Generation, Status, row, CAPACITY, BATCH, RUNNING)
    valid = (
        (tl.abs(maximum) < float("inf"))
        & (total > 0)
        & (total < float("inf"))
        & (invalid == 0)
        & row_live
    )
    active_step = (STEP < tl.load(Limits + row) - 1) if HAS_LIMITS else True
    if HAS_LIMITS:
        valid = valid & active_step
    winners = tl.load(records + 2, rank < WORLD, other=-float("inf"))
    winning_rank = tl.argmax(winners, 0, tie_break_left=True)
    ids = tl.load(records + 3, rank < WORLD, other=0.0)
    token = tl.sum(tl.where(rank == winning_rank, ids, 0.0), 0).to(tl.int64)
    out_token = tl.where(valid, token, 0)
    tl.store(Valid + row * WIDTH + STEP, valid)
    tl.store(Tokens + row * WIDTH + STEP, out_token)
    if HAS_CONFIDENCE:
        masses2 = tl.load(records + 5, rank < WORLD, other=0.0)
        total2 = tl.sum(masses2 * scale * scale, 0)
        denom = tl.where(total > 0.0, total * total, 1.0)
        conf = tl.minimum(tl.maximum(total2 / denom, 0.0), 1.0)
        tl.store(Confidence + row * WIDTH + STEP, tl.where(valid, conf, 0.0))
    if WRITE_NORM_STATS:
        my_offset = tl.load(VocabularyOffset)
        my_rank = my_offset // LOCAL
        my_max = tl.sum(tl.where(rank == my_rank, maxima, 0.0), 0)
        my_mass = tl.sum(tl.where(rank == my_rank, masses, 0.0), 0)
        my_scaled = tl.where(my_mass > 0.0, my_mass * tl.exp(my_max - origin), 0.0)
        local_mass = my_scaled / total
        slot = tl.minimum(tl.maximum(tl.load(Slots + row).to(tl.int64), 0), CAPACITY - 1)
        temp = tl.load(Params + slot * PARAMETERS)
        in_shard = (token >= my_offset) & (token < my_offset + LOCAL) & (token < VOCAB)
        local_mass = tl.where(temp > 0, local_mass, in_shard.to(tl.float32))
        norm_mass = tl.where(valid, local_mass, tl.where(my_offset == 0, 1.0, 0.0))
        norm_mass = tl.where(active_step, norm_mass, 0.0)
        ns_base = (row * WIDTH + STEP) * 4
        tl.store(NormStats + ns_base, maximum)
        tl.store(NormStats + ns_base + 1, total)
        tl.store(NormStats + ns_base + 2, norm_mass)
        tl.store(NormStats + ns_base + 3, out_token.to(tl.float32))
    if STAGE_NEXT:
        predecessor = tl.minimum(tl.maximum(out_token, 0), VOCAB - 1).to(tl.int64)
        column = tl.arange(0, EMBED_PAD)
        inside = column < RANK
        tl.store(StagedNext + row * RANK + column, tl.load(Embedding + predecessor * RANK + column, inside), inside)


@triton.jit
def _markov_gemm_bias(
    Staged, Head, HeadScale, Out, Gate,
    LOCAL: tl.constexpr, RANK: tl.constexpr, BATCH: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
    HAS_GATE: tl.constexpr = False,
):
    """Compute Out[b, local] = (Head[local, rank].bf16 * scale) @ Staged[b, rank].T in one pass over Head.

    Used for multi-row (17 <= b <= 32) FP8 Markov sampling to avoid re-reading the Markov head once per request row.
    """
    if HAS_GATE:
        if tl.load(Gate) == 0:
            return
    pid_m = tl.program_id(0)
    m_off = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    m_mask = m_off < LOCAL
    n_off = tl.arange(0, BLOCK_N)
    n_mask = n_off < BATCH
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k0 in tl.static_range(0, RANK, BLOCK_K):
        k_off = k0 + tl.arange(0, BLOCK_K)
        h = tl.load(Head + m_off[:, None].to(tl.int64) * RANK + k_off[None, :], mask=m_mask[:, None], other=0.0).to(tl.bfloat16)
        e = tl.load(Staged + n_off[None, :].to(tl.int64) * RANK + k_off[:, None], mask=n_mask[None, :], other=0.0).to(tl.bfloat16)
        acc = tl.dot(h, e, acc, out_dtype=tl.float32)
    scale = tl.load(HeadScale + m_off, mask=m_mask, other=0.0).to(tl.float32)
    acc = acc * scale[:, None]
    tl.store(Out + n_off[None, :].to(tl.int64) * LOCAL + m_off[:, None], acc, mask=m_mask[:, None] & n_mask[None, :])


@triton.jit
def _refresh_copied_markov_rows(
    Embedding, Drafts, Copied, Staged,
    DRAFTS: tl.constexpr, VOCAB: tl.constexpr, BATCH: tl.constexpr,
    RANK: tl.constexpr, RANK_PAD: tl.constexpr,
):
    """Overwrite staged predecessor rows only where copied history proposals replaced learned drafts."""
    row, pos = tl.program_id(0), tl.program_id(1)
    if tl.load(Copied + row * DRAFTS + pos) != 0:
        predecessor = tl.minimum(tl.maximum(tl.load(Drafts + row * DRAFTS + pos), 0), VOCAB - 1).to(tl.int64)
        column = tl.arange(0, RANK_PAD)
        inside = column < RANK
        tl.store(
            Staged + ((pos + 1) * BATCH + row) * RANK + column,
            tl.load(Embedding + predecessor * RANK + column, inside),
            inside,
        )


@triton.jit
def _raw_logprob_requested(Requested, Slots, LiveRows, row, CAPACITY: tl.constexpr, BATCH: tl.constexpr):
    slot = tl.load(Slots + row)
    live = tl.load(LiveRows)
    present = (row < live) & (live <= BATCH) & (slot >= 0) & (slot < CAPACITY)
    return tl.load(Requested + slot, present, other=0) != 0


@triton.jit
def _softmax_records(
    Partials,
    Summary,
    RawStats,
    Requested,
    Slots,
    LiveRows,
    Gate,
    BLOCKS: tl.constexpr,
    PAD: tl.constexpr,
    WIDTH: tl.constexpr = 1,
    CAPACITY: tl.constexpr = 1,
    BATCH: tl.constexpr = 1,
    RAW_TILES: tl.constexpr = 0,
    RAW_PAD: tl.constexpr = 0,
    HAS_GATE: tl.constexpr = False,
    HAS_CONFIDENCE: tl.constexpr = False,
):
    if HAS_GATE:
        if tl.load(Gate) == 0:
            return
    PARTIAL_WORDS: tl.constexpr = 6 if HAS_CONFIDENCE else 5
    row = tl.program_id(0)
    tile = tl.arange(0, PAD)
    base = Partials + row * PARTIAL_WORDS * BLOCKS + tile
    maxima = tl.load(base, tile < BLOCKS, other=-float("inf"))
    weights = tl.load(base + BLOCKS, tile < BLOCKS, other=0.0)
    maximum = tl.max(maxima, 0)
    origin = tl.where(tl.abs(maximum) < float("inf"), maximum, 0.0)
    scale = tl.exp(maxima - origin)
    mass = tl.sum(weights * scale, 0)
    candidates = tl.load(base + 2 * BLOCKS, tile < BLOCKS, other=-float("inf"))
    selected = tl.argmax(candidates, 0, tie_break_left=True)
    ids = tl.load(base + 3 * BLOCKS, tile < BLOCKS, other=0.0)
    identifier = tl.sum(tl.where(tile == selected, ids, 0.0), 0)
    bad = tl.sum(tl.load(base + 4 * BLOCKS, tile < BLOCKS, other=0.0), 0)
    word = tl.arange(0, _WORDS)
    record = tl.where(
        word == 0,
        maximum,
        tl.where(
            word == 1,
            mass,
            tl.where(word == 2, tl.max(candidates, 0), tl.where(word == 3, identifier, tl.where(word == 4, bad, 0.0))),
        ),
    )
    if HAS_CONFIDENCE:
        weights2 = tl.load(base + 5 * BLOCKS, tile < BLOCKS, other=0.0)
        mass2 = tl.sum(weights2 * scale * scale, 0)
        record = tl.where(word == 5, mass2, record)
    if RAW_TILES:
        raw_maximum, raw_mass = -float("inf"), 0.0
        if _raw_logprob_requested(Requested, Slots, LiveRows, row // WIDTH, CAPACITY, BATCH):
            raw_maximum, raw_mass = _raw_local_statistics(RawStats, row, RAW_TILES, RAW_PAD)
        record = tl.where(
            word == _RAW_STAT_WORD,
            raw_maximum,
            tl.where(word == _RAW_STAT_WORD + 1, raw_mass, record),
        )
    tl.store(Summary + row * _WORDS + word, record)


@triton.jit
def _finish_distribution(
    VocabularyOffset,
    Probabilities,
    Gathered,
    Valid,
    Tokens,
    TileMass,
    Confidence,
    Limits,
    Slots,
    Generations,
    LiveRows,
    Generation,
    Status,
    Params,
    Requested,
    RawLse,
    SampleIndices,
    SampleLimits,
    Gate,
    LOCAL: tl.constexpr,
    VOCAB: tl.constexpr,
    WIDTH: tl.constexpr,
    STEP: tl.constexpr,
    WORLD: tl.constexpr,
    CAPACITY: tl.constexpr,
    BATCH: tl.constexpr,
    RUNNING: tl.constexpr,
    SAMPLE: tl.constexpr,
    BLOCK: tl.constexpr,
    BLOCKS: tl.constexpr,
    RANK_PAD: tl.constexpr,
    HAS_MASSES: tl.constexpr = False,
    HAS_LIMITS: tl.constexpr = False,
    HAS_CONFIDENCE: tl.constexpr = False,
    RAW_LOGPROBS: tl.constexpr = False,
    PARAMETERS: tl.constexpr = 6,
    HAS_INDICES: tl.constexpr = False,
    HAS_GATE: tl.constexpr = False,
):
    if HAS_GATE:
        if tl.load(Gate) == 0:
            return
    tile, distribution = tl.program_id(0), tl.program_id(1)
    row = distribution if SAMPLE else distribution // WIDTH
    position = STEP if SAMPLE else distribution % WIDTH
    if HAS_INDICES:
        sample_limit = tl.load(SampleLimits + row)
        if position >= sample_limit:
            if HAS_MASSES:
                tl.store(TileMass + (row * WIDTH + position) * BLOCKS + tile, 0.0)
            if tile == 0:
                tl.store(Valid + row * WIDTH + position, False)
                if HAS_CONFIDENCE:
                    tl.store(Confidence + row * WIDTH + position, 0.0)
            return
    if HAS_LIMITS:
        limit = tl.load(Limits + row)
        active = (position < limit - 1) if SAMPLE else (position < limit)
        if not active:
            if HAS_MASSES:
                tl.store(TileMass + (row * WIDTH + position) * BLOCKS + tile, 0.0)
            if tile == 0:
                tl.store(Valid + row * WIDTH + position, False)
                if SAMPLE:
                    tl.store(Tokens + row * WIDTH + position, 0)
                if HAS_CONFIDENCE:
                    tl.store(Confidence + row * WIDTH + position, 0.0)
            return
    rank = tl.arange(0, RANK_PAD)
    records = Gathered + (distribution * WORLD + rank) * _WORDS
    maxima = tl.load(records, rank < WORLD, other=-float("inf"))
    masses = tl.load(records + 1, rank < WORLD, other=0.0)
    maximum = tl.max(maxima, 0)
    origin = tl.where(tl.abs(maximum) < float("inf"), maximum, 0.0)
    scale = tl.exp(maxima - origin)
    total = tl.sum(masses * scale, 0)
    invalid = tl.sum(tl.load(records + 4, rank < WORLD, other=0.0), 0)
    row_live = _row_live(Slots, Generations, LiveRows, Generation, Status, row, CAPACITY, BATCH, RUNNING)
    valid = (
        (tl.abs(maximum) < float("inf"))
        & (total > 0)
        & (total < float("inf"))
        & (invalid == 0)
        & row_live
    )
    winners = tl.load(records + 2, rank < WORLD, other=-float("inf"))
    winning_rank = tl.argmax(winners, 0, tie_break_left=True)
    ids = tl.load(records + 3, rank < WORLD, other=0.0)
    token = tl.sum(tl.where(rank == winning_rank, ids, 0.0), 0).to(tl.int64)
    col = tile * BLOCK + tl.arange(0, BLOCK)
    token_id = tl.load(VocabularyOffset) + col
    prob_row = tl.load(SampleIndices + distribution) if HAS_INDICES else (row * WIDTH + position)
    destination = Probabilities + prob_row * LOCAL + col
    score = tl.load(destination, col < LOCAL, other=-float("inf"))
    probability = tl.exp(score - maximum) / total
    slot = tl.minimum(tl.maximum(tl.load(Slots + row).to(tl.int64), 0), CAPACITY - 1)
    probability = tl.where(tl.load(Params + slot * PARAMETERS) > 0, probability, (token_id == token).to(tl.float32))
    final_prob = tl.where(valid, probability, (token_id == 0).to(tl.float32))
    tl.store(destination, final_prob, col < LOCAL)
    if HAS_MASSES:
        masked_prob = tl.where(col < LOCAL, final_prob, 0.0)
        bad_prob = (
            tl.sum(
                ((masked_prob < 0) | (masked_prob != masked_prob) | (masked_prob == float("inf"))).to(tl.int32), 0
            )
            != 0
        )
        tl.store(
            TileMass + (row * WIDTH + position) * BLOCKS + tile,
            tl.where(bad_prob, float("nan"), tl.sum(masked_prob, 0)),
        )
    if tile == 0:
        tl.store(Valid + row * WIDTH + position, valid)
        if SAMPLE:
            tl.store(Tokens + row * WIDTH + position, tl.where(valid, token, 0))
        if HAS_CONFIDENCE:
            masses2 = tl.load(records + 5, rank < WORLD, other=0.0)
            total2 = tl.sum(masses2 * scale * scale, 0)
            denom = tl.where(total > 0.0, total * total, 1.0)
            conf = tl.minimum(tl.maximum(total2 / denom, 0.0), 1.0)
            tl.store(Confidence + row * WIDTH + position, tl.where(valid, conf, 0.0))
        if RAW_LOGPROBS:
            if row_live & _raw_logprob_requested(Requested, Slots, LiveRows, row, CAPACITY, BATCH):
                lse = _raw_global_lse(Gathered, distribution, WORLD, RANK_PAD, _WORDS, _RAW_STAT_WORD)
                tl.store(RawLse + distribution, lse)


@triton.jit(do_not_specialize=("step_offset",))
def _finish_distribution_batched(
    VocabularyOffset,
    Probabilities,
    Gathered,
    Valid,
    Tokens,
    TileMass,
    Confidence,
    Limits,
    Slots,
    Generations,
    LiveRows,
    Generation,
    Status,
    Params,
    StepGates,
    step_offset,
    LOCAL: tl.constexpr,
    WIDTH: tl.constexpr,
    WORLD: tl.constexpr,
    CAPACITY: tl.constexpr,
    BATCH: tl.constexpr,
    RUNNING: tl.constexpr,
    BLOCK: tl.constexpr,
    BLOCKS: tl.constexpr,
    RANK_PAD: tl.constexpr,
    HAS_MASSES: tl.constexpr = False,
    HAS_LIMITS: tl.constexpr = False,
    HAS_CONFIDENCE: tl.constexpr = False,
    PARAMETERS: tl.constexpr = 6,
    HAS_GATE: tl.constexpr = False,
):
    """Normalize sampled Markov steps in one launch from step-major ``Gathered[step, row]``."""
    tile, distribution = tl.program_id(0), tl.program_id(1)
    position = step_offset + distribution // BATCH
    if HAS_GATE:
        if tl.load(StepGates + position * 4) == 0:
            return
    row = distribution % BATCH
    if HAS_LIMITS:
        limit = tl.load(Limits + row)
        if position >= limit - 1:
            if HAS_MASSES:
                tl.store(TileMass + (row * WIDTH + position) * BLOCKS + tile, 0.0)
            if tile == 0:
                tl.store(Valid + row * WIDTH + position, False)
                tl.store(Tokens + row * WIDTH + position, 0)
                if HAS_CONFIDENCE:
                    tl.store(Confidence + row * WIDTH + position, 0.0)
            return
    rank = tl.arange(0, RANK_PAD)
    records = Gathered + ((position * BATCH + row) * WORLD + rank) * _WORDS
    maxima = tl.load(records, rank < WORLD, other=-float("inf"))
    masses = tl.load(records + 1, rank < WORLD, other=0.0)
    maximum = tl.max(maxima, 0)
    origin = tl.where(tl.abs(maximum) < float("inf"), maximum, 0.0)
    scale = tl.exp(maxima - origin)
    total = tl.sum(masses * scale, 0)
    invalid = tl.sum(tl.load(records + 4, rank < WORLD, other=0.0), 0)
    row_live = _row_live(Slots, Generations, LiveRows, Generation, Status, row, CAPACITY, BATCH, RUNNING)
    valid = (
        (tl.abs(maximum) < float("inf"))
        & (total > 0)
        & (total < float("inf"))
        & (invalid == 0)
        & row_live
    )
    winners = tl.load(records + 2, rank < WORLD, other=-float("inf"))
    winning_rank = tl.argmax(winners, 0, tie_break_left=True)
    ids = tl.load(records + 3, rank < WORLD, other=0.0)
    token = tl.sum(tl.where(rank == winning_rank, ids, 0.0), 0).to(tl.int64)
    col = tile * BLOCK + tl.arange(0, BLOCK)
    token_id = tl.load(VocabularyOffset) + col
    destination = Probabilities + (row * WIDTH + position) * LOCAL + col
    score = tl.load(destination, col < LOCAL, other=-float("inf"))
    probability = tl.exp(score - maximum) / total
    slot = tl.minimum(tl.maximum(tl.load(Slots + row).to(tl.int64), 0), CAPACITY - 1)
    probability = tl.where(tl.load(Params + slot * PARAMETERS) > 0, probability, (token_id == token).to(tl.float32))
    final_prob = tl.where(valid, probability, (token_id == 0).to(tl.float32))
    tl.store(destination, final_prob, col < LOCAL)
    if HAS_MASSES:
        masked_prob = tl.where(col < LOCAL, final_prob, 0.0)
        bad_prob = (
            tl.sum(
                ((masked_prob < 0) | (masked_prob != masked_prob) | (masked_prob == float("inf"))).to(tl.int32), 0
            )
            != 0
        )
        tl.store(
            TileMass + (row * WIDTH + position) * BLOCKS + tile,
            tl.where(bad_prob, float("nan"), tl.sum(masked_prob, 0)),
        )
    if tile == 0:
        tl.store(Valid + row * WIDTH + position, valid)
        tl.store(Tokens + row * WIDTH + position, tl.where(valid, token, 0))
        if HAS_CONFIDENCE:
            masses2 = tl.load(records + 5, rank < WORLD, other=0.0)
            total2 = tl.sum(masses2 * scale * scale, 0)
            denom = tl.where(total > 0.0, total * total, 1.0)
            conf = tl.minimum(tl.maximum(total2 / denom, 0.0), 1.0)
            tl.store(Confidence + row * WIDTH + position, tl.where(valid, conf, 0.0))


@triton.jit
def _finalize_distribution_stats(
    VocabularyOffset,
    Gathered,
    NormStats,
    Valid,
    Tokens,
    Confidence,
    Limits,
    Slots,
    Generations,
    LiveRows,
    Generation,
    Status,
    Params,
    Requested,
    RawLse,
    SampleLimits,
    Gate,
    LOCAL: tl.constexpr,
    VOCAB: tl.constexpr,
    WIDTH: tl.constexpr,
    STEP: tl.constexpr,
    WORLD: tl.constexpr,
    CAPACITY: tl.constexpr,
    BATCH: tl.constexpr,
    RUNNING: tl.constexpr,
    SAMPLE: tl.constexpr,
    RANK_PAD: tl.constexpr,
    HAS_LIMITS: tl.constexpr = False,
    HAS_CONFIDENCE: tl.constexpr = False,
    RAW_LOGPROBS: tl.constexpr = False,
    PARAMETERS: tl.constexpr = 6,
    HAS_INDICES: tl.constexpr = False,
    HAS_GATE: tl.constexpr = False,
):
    """Scalar ``(summary_rows, 1, 1)`` finalize kernel replacing full-vocab ``_finish_distribution``.

    Leaves raw FP32 scores untouched in ``Probabilities`` and records compact ``[max, total,
    local_mass, token]`` normalization stats for on-the-fly normalization in verification.
    """
    if HAS_GATE:
        if tl.load(Gate) == 0:
            return
    distribution = tl.program_id(0)
    row = distribution if SAMPLE else distribution // WIDTH
    position = STEP if SAMPLE else distribution % WIDTH
    ns_base = (row * WIDTH + position) * 4
    if HAS_INDICES:
        sample_limit = tl.load(SampleLimits + row)
        if position >= sample_limit:
            tl.store(Valid + row * WIDTH + position, False)
            if HAS_CONFIDENCE:
                tl.store(Confidence + row * WIDTH + position, 0.0)
            tl.store(NormStats + ns_base, 0.0)
            tl.store(NormStats + ns_base + 1, 1.0)
            tl.store(NormStats + ns_base + 2, 0.0)
            tl.store(NormStats + ns_base + 3, 0.0)
            return
    if HAS_LIMITS:
        limit = tl.load(Limits + row)
        active = (position < limit - 1) if SAMPLE else (position < limit)
        if not active:
            tl.store(Valid + row * WIDTH + position, False)
            if SAMPLE:
                tl.store(Tokens + row * WIDTH + position, 0)
            if HAS_CONFIDENCE:
                tl.store(Confidence + row * WIDTH + position, 0.0)
            tl.store(NormStats + ns_base, 0.0)
            tl.store(NormStats + ns_base + 1, 1.0)
            tl.store(NormStats + ns_base + 2, 0.0)
            tl.store(NormStats + ns_base + 3, 0.0)
            return
    rank = tl.arange(0, RANK_PAD)
    records = Gathered + (distribution * WORLD + rank) * _WORDS
    maxima = tl.load(records, rank < WORLD, other=-float("inf"))
    masses = tl.load(records + 1, rank < WORLD, other=0.0)
    maximum = tl.max(maxima, 0)
    origin = tl.where(tl.abs(maximum) < float("inf"), maximum, 0.0)
    scale = tl.exp(maxima - origin)
    total = tl.sum(masses * scale, 0)
    invalid = tl.sum(tl.load(records + 4, rank < WORLD, other=0.0), 0)
    row_live = _row_live(Slots, Generations, LiveRows, Generation, Status, row, CAPACITY, BATCH, RUNNING)
    valid = (
        (tl.abs(maximum) < float("inf"))
        & (total > 0)
        & (total < float("inf"))
        & (invalid == 0)
        & row_live
    )
    winners = tl.load(records + 2, rank < WORLD, other=-float("inf"))
    winning_rank = tl.argmax(winners, 0, tie_break_left=True)
    ids = tl.load(records + 3, rank < WORLD, other=0.0)
    token = tl.sum(tl.where(rank == winning_rank, ids, 0.0), 0).to(tl.int64)
    my_offset = tl.load(VocabularyOffset)
    my_rank = my_offset // LOCAL
    my_max = tl.sum(tl.where(rank == my_rank, maxima, 0.0), 0)
    my_mass = tl.sum(tl.where(rank == my_rank, masses, 0.0), 0)
    my_scaled = tl.where(my_mass > 0.0, my_mass * tl.exp(my_max - origin), 0.0)
    local_mass = my_scaled / total
    slot = tl.minimum(tl.maximum(tl.load(Slots + row).to(tl.int64), 0), CAPACITY - 1)
    temp = tl.load(Params + slot * PARAMETERS)
    in_shard = (token >= my_offset) & (token < my_offset + LOCAL) & (token < VOCAB)
    local_mass = tl.where(temp > 0, local_mass, in_shard.to(tl.float32))
    local_mass = tl.where(valid, local_mass, (my_offset == 0).to(tl.float32))
    tl.store(NormStats + ns_base, maximum)
    tl.store(NormStats + ns_base + 1, total)
    tl.store(NormStats + ns_base + 2, local_mass)
    tl.store(NormStats + ns_base + 3, token.to(tl.float32))
    tl.store(Valid + row * WIDTH + position, valid)
    if SAMPLE:
        tl.store(Tokens + row * WIDTH + position, tl.where(valid, token, 0))
    if HAS_CONFIDENCE:
        masses2 = tl.load(records + 5, rank < WORLD, other=0.0)
        total2 = tl.sum(masses2 * scale * scale, 0)
        denom = tl.where(total > 0.0, total * total, 1.0)
        conf = tl.minimum(tl.maximum(total2 / denom, 0.0), 1.0)
        tl.store(Confidence + row * WIDTH + position, tl.where(valid, conf, 0.0))
    if RAW_LOGPROBS:
        if row_live & _raw_logprob_requested(Requested, Slots, LiveRows, row, CAPACITY, BATCH):
            lse = _raw_global_lse(Gathered, distribution, WORLD, RANK_PAD, _WORDS, _RAW_STAT_WORD)
            tl.store(RawLse + distribution, lse)


@triton.jit
def _distribution_masses(
    P, Q, Partials, Limits, LOCAL: tl.constexpr, WIDTH: tl.constexpr,
    BLOCKS: tl.constexpr, BLOCK: tl.constexpr, HAS_LIMITS: tl.constexpr = False,
):
    tile, distribution = tl.program_id(0), tl.program_id(1)
    row, step = distribution // WIDTH, distribution % WIDTH
    col = tile * BLOCK + tl.arange(0, BLOCK)
    limit = tl.load(Limits + row) if HAS_LIMITS else WIDTH
    step_active = (step < limit) if HAS_LIMITS else True
    p = tl.load(P + distribution * LOCAL + col, (col < LOCAL) & step_active, other=0.0)
    q = tl.full((BLOCK,), 0.0, tl.float32)
    draft_active = (step < WIDTH - 1) & ((step < limit - 1) if HAS_LIMITS else True)
    if draft_active:
        q = tl.load(Q + (row * (WIDTH - 1) + step) * LOCAL + col, col < LOCAL, other=0.0)
    invalid = (
        tl.sum(((p < 0) | (q < 0) | (p != p) | (q != q) | (p == float("inf")) | (q == float("inf"))).to(tl.int32), 0)
        != 0
    )
    base = Partials + distribution * 3 * BLOCKS + tile
    tl.store(base, tl.where(invalid, float("nan"), tl.sum(p, 0)))
    tl.store(base + BLOCKS, tl.where(invalid, float("nan"), tl.sum(q, 0)))


@triton.jit
def _selected_records(
    VocabularyOffset,
    P,
    Q,
    Drafts,
    Partials,
    PMass,
    QMass,
    Summary,
    Limits,
    SampleIndices,
    SampleLimits,
    LOCAL: tl.constexpr,
    WIDTH: tl.constexpr,
    BLOCKS: tl.constexpr,
    PAD: tl.constexpr,
    WORDS: tl.constexpr,
    PRECOMPUTED_MASSES: tl.constexpr = False,
    HAS_LIMITS: tl.constexpr = False,
    HAS_INDICES: tl.constexpr = False,
    POINT_MASS_PROPOSAL: tl.constexpr = False,
):
    row = tl.program_id(0)
    word = tl.arange(0, WORDS)
    tl.store(Summary + row * WORDS + word, 0.0)
    tile = tl.arange(0, PAD)
    limit = tl.load(Limits + row) if HAS_LIMITS else WIDTH
    sample_limit = tl.load(SampleLimits + row) if HAS_INDICES else limit
    for step in tl.static_range(WIDTH):
        if ((not HAS_LIMITS) or (step < limit)) and ((not HAS_INDICES) or (step < sample_limit)):
            if PRECOMPUTED_MASSES:
                pmass = tl.sum(tl.load(PMass + (row * WIDTH + step) * BLOCKS + tile, tile < BLOCKS, other=0.0), 0)
            else:
                base = Partials + (row * WIDTH + step) * 3 * BLOCKS + tile
                pmass = tl.sum(tl.load(base, tile < BLOCKS, other=0.0), 0)
            tl.store(Summary + row * WORDS + 2 * (WORDS // 4) + step, pmass)
            if step < WIDTH - 1:
                if ((not HAS_LIMITS) or (step < limit - 1)) and ((not HAS_INDICES) or (step < sample_limit - 1)):
                    local_token = tl.load(Drafts + row * (WIDTH - 1) + step) - tl.load(VocabularyOffset)
                    present = (local_token >= 0) & (local_token < LOCAL)
                    if POINT_MASS_PROPOSAL:
                        qmass = tl.where(present, 1.0, 0.0)
                        q = tl.where(present, 1.0, 0.0)
                    else:
                        if PRECOMPUTED_MASSES:
                            qmass = tl.sum(
                                tl.load(QMass + (row * (WIDTH - 1) + step) * BLOCKS + tile, tile < BLOCKS, other=0.0), 0
                            )
                        else:
                            base = Partials + (row * WIDTH + step) * 3 * BLOCKS + tile
                            qmass = tl.sum(tl.load(base + BLOCKS, tile < BLOCKS, other=0.0), 0)
                        q = tl.load(Q + (row * (WIDTH - 1) + step) * LOCAL + local_token, present, other=0.0)
                    tl.store(Summary + row * WORDS + 3 * (WORDS // 4) + step, qmass)
                    p_row = tl.load(SampleIndices + row * WIDTH + step) if HAS_INDICES else (row * WIDTH + step)
                    p = tl.load(P + p_row * LOCAL + local_token, present, other=0.0)
                    tl.store(Summary + row * WORDS + step, p)
                    tl.store(Summary + row * WORDS + WORDS // 4 + step, q)


@triton.jit
def _selected_records_deferred(
    VocabularyOffset,
    P,
    Q,
    Drafts,
    TargetNormStats,
    DraftNormStats,
    TargetValid,
    DraftValid,
    Params,
    Slots,
    Summary,
    Limits,
    SampleIndices,
    SampleLimits,
    CAPACITY: tl.constexpr,
    LOCAL: tl.constexpr,
    WIDTH: tl.constexpr,
    WORDS: tl.constexpr,
    PARAMETERS: tl.constexpr = 6,
    HAS_LIMITS: tl.constexpr = False,
    HAS_INDICES: tl.constexpr = False,
    POINT_MASS_PROPOSAL: tl.constexpr = False,
):
    """Extract selected-token ``p``/``q`` and shard masses on-the-fly from raw scores + NormStats."""
    row = tl.program_id(0)
    word = tl.arange(0, WORDS)
    tl.store(Summary + row * WORDS + word, 0.0)
    limit = tl.load(Limits + row) if HAS_LIMITS else WIDTH
    sample_limit = tl.load(SampleLimits + row) if HAS_INDICES else limit
    slot = tl.minimum(tl.maximum(tl.load(Slots + row).to(tl.int64), 0), CAPACITY - 1)
    temp = tl.load(Params + slot * PARAMETERS)
    my_offset = tl.load(VocabularyOffset)
    for step in tl.static_range(WIDTH):
        if ((not HAS_LIMITS) or (step < limit)) and ((not HAS_INDICES) or (step < sample_limit)):
            p_ns = TargetNormStats + (row * WIDTH + step) * 4
            pmass = tl.load(p_ns + 2)
            tl.store(Summary + row * WORDS + 2 * (WORDS // 4) + step, pmass)
            if step < WIDTH - 1:
                if ((not HAS_LIMITS) or (step < limit - 1)) and ((not HAS_INDICES) or (step < sample_limit - 1)):
                    draft_token = tl.load(Drafts + row * (WIDTH - 1) + step)
                    local_token = draft_token - my_offset
                    present = (local_token >= 0) & (local_token < LOCAL)
                    if POINT_MASS_PROPOSAL:
                        qmass = tl.where(present, 1.0, 0.0)
                        q = tl.where(present, 1.0, 0.0)
                    else:
                        q_ns = DraftNormStats + (row * (WIDTH - 1) + step) * 4
                        qmass = tl.load(q_ns + 2)
                        q_max = tl.load(q_ns)
                        q_total = tl.load(q_ns + 1)
                        q_winner = tl.load(q_ns + 3).to(tl.int64)
                        q_valid = tl.load(DraftValid + row * (WIDTH - 1) + step)
                        q_score = tl.load(Q + (row * (WIDTH - 1) + step) * LOCAL + local_token, present, other=-float("inf"))
                        q_prob = tl.exp(q_score - q_max) / q_total
                        q_prob = tl.where(temp > 0, q_prob, (draft_token == q_winner).to(tl.float32))
                        q = tl.where(present, tl.where(q_valid, q_prob, (draft_token == 0).to(tl.float32)), 0.0)
                    tl.store(Summary + row * WORDS + 3 * (WORDS // 4) + step, qmass)
                    p_row = tl.load(SampleIndices + row * WIDTH + step) if HAS_INDICES else (row * WIDTH + step)
                    p_max = tl.load(p_ns)
                    p_total = tl.load(p_ns + 1)
                    p_winner = tl.load(p_ns + 3).to(tl.int64)
                    p_valid = tl.load(TargetValid + row * WIDTH + step)
                    p_score = tl.load(P + p_row * LOCAL + local_token, present, other=-float("inf"))
                    p_prob = tl.exp(p_score - p_max) / p_total
                    p_prob = tl.where(temp > 0, p_prob, (draft_token == p_winner).to(tl.float32))
                    p = tl.where(present, tl.where(p_valid, p_prob, (draft_token == 0).to(tl.float32)), 0.0)
                    tl.store(Summary + row * WORDS + step, p)
                    tl.store(Summary + row * WORDS + WORDS // 4 + step, q)


@triton.jit
def _store_neutral_correction_summary(Summary, distribution, WORDS: tl.constexpr):
    word = tl.arange(0, WORDS)
    record = tl.where(word == 1, -float("inf"), 0.0)
    tl.store(Summary + distribution * WORDS + word, record)


@triton.jit
def _reduce_correction_summary_cg(
    Partials,
    Summary,
    distribution,
    BLOCKS: tl.constexpr,
    PAD: tl.constexpr,
    WORDS: tl.constexpr,
):
    tile = tl.arange(0, PAD)
    base = Partials + distribution * 3 * BLOCKS + tile
    masses = tl.load(base, tile < BLOCKS, other=0.0, cache_modifier=".cg")
    scores = tl.load(base + BLOCKS, tile < BLOCKS, other=-float("inf"), cache_modifier=".cg")
    ids = tl.load(base + 2 * BLOCKS, tile < BLOCKS, other=0.0, cache_modifier=".cg")
    max_score, winner = tl.max(scores, 0, return_indices=True, return_indices_tie_break_left=True)
    token = tl.sum(tl.where(tile == winner, ids, 0.0), 0)
    word = tl.arange(0, WORDS)
    record = tl.where(
        word == 0,
        tl.sum(masses, 0),
        tl.where(word == 1, max_score, tl.where(word == 2, token, 0.0)),
    )
    tl.store(Summary + distribution * WORDS + word, record)


@triton.jit
def _correction_tiles_deferred(
    VocabularyOffset,
    P,
    Q,
    TargetNormStats,
    DraftNormStats,
    TargetValid,
    DraftValid,
    Params,
    Selected,
    Partials,
    Limits,
    Seeds,
    RngGeneration,
    RngOffset,
    Slots,
    Generations,
    SampleIndices,
    SampleLimits,
    LiveRows=None,
    Summary=None,
    ArrivalCounts=None,
    CAPACITY: tl.constexpr = 1,
    LOCAL: tl.constexpr = 1,
    VOCAB: tl.constexpr = 1,
    WIDTH: tl.constexpr = 1,
    POS_PAD: tl.constexpr = 1,
    WORLD: tl.constexpr = 1,
    RANK_PAD: tl.constexpr = 1,
    BLOCKS: tl.constexpr = 1,
    BLOCK: tl.constexpr = 256,
    HAS_LIMITS: tl.constexpr = False,
    WORDS: tl.constexpr = 32,
    PARAMETERS: tl.constexpr = 6,
    HAS_INDICES: tl.constexpr = False,
    POINT_MASS_PROPOSAL: tl.constexpr = False,
    BATCH: tl.constexpr = 0,
    HAS_LIVE_ROWS: tl.constexpr = False,
    FUSE_SUMMARY: tl.constexpr = False,
    SUMMARY_PAD: tl.constexpr = 1,
    EMIT_GPU_FENCE: tl.constexpr = True,
):
    """Speculative block correction normalizing raw FP32 P/Q scores on-the-fly in registers.

    Evaluates each position in the CTA's ``POS_PAD`` group in 1D ``(BLOCK,)`` register tiles so
    ``BLOCK`` up to 2048 compiles without spills, skips Philox/Gumbel noise on zero-correction
    tiles, uses an O(1) scalar indicator fast path when ``temperature <= 0``, and optionally fuses
    the tile reduction into ``Summary`` via a self-resetting GPU-scope atomic arrival counter.
    """
    tile, row = tl.program_id(0), tl.program_id(1)
    pos_group = tl.program_id(2)
    first_position = pos_group * POS_PAD
    if HAS_LIVE_ROWS:
        live_rows = tl.load(LiveRows)
        if (row >= live_rows) | (live_rows <= 0) | (live_rows > BATCH):
            if FUSE_SUMMARY:
                if tile == 0:
                    for p_idx in tl.static_range(POS_PAD):
                        pos = first_position + p_idx
                        if pos < WIDTH:
                            _store_neutral_correction_summary(Summary, row * WIDTH + pos, WORDS)
                return
            position = first_position + tl.arange(0, POS_PAD)
            base = Partials + (row * WIDTH + position) * 3 * BLOCKS + tile
            tl.store(base, tl.full((POS_PAD,), 0.0, tl.float32), position < WIDTH)
            tl.store(base + BLOCKS, tl.full((POS_PAD,), -float("inf"), tl.float32), position < WIDTH)
            tl.store(base + 2 * BLOCKS, tl.full((POS_PAD,), 0.0, tl.float32), position < WIDTH)
            return
    limit = tl.load(Limits + row) if HAS_LIMITS else WIDTH
    if HAS_LIMITS:
        if first_position >= limit:
            if FUSE_SUMMARY:
                if tile == 0:
                    for p_idx in tl.static_range(POS_PAD):
                        pos = first_position + p_idx
                        if pos < WIDTH:
                            _store_neutral_correction_summary(Summary, row * WIDTH + pos, WORDS)
                return
            position = first_position + tl.arange(0, POS_PAD)
            base = Partials + (row * WIDTH + position) * 3 * BLOCKS + tile
            tl.store(base, tl.full((POS_PAD,), 0.0, tl.float32), position < WIDTH)
            tl.store(base + BLOCKS, tl.full((POS_PAD,), -float("inf"), tl.float32), position < WIDTH)
            tl.store(base + 2 * BLOCKS, tl.full((POS_PAD,), 0.0, tl.float32), position < WIDTH)
            return
    rank = tl.arange(0, RANK_PAD)
    selected = Selected + (row * WORLD + rank) * WORDS
    log_prefix = tl.full((), 0.0, tl.float32)
    for step in tl.static_range(WIDTH - 1):
        if step < first_position:
            p_chosen = tl.sum(tl.load(selected + step, rank < WORLD, other=0.0), 0)
            q_chosen = tl.sum(tl.load(selected + WORDS // 4 + step, rank < WORLD, other=0.0), 0)
            log_prefix = tl.minimum(log_prefix + tl.log(p_chosen) - tl.log(q_chosen), 0.0)
    vocab_offset = tl.load(VocabularyOffset)
    local = tile * BLOCK + tl.arange(0, BLOCK)
    token = vocab_offset + local
    tile_inside = (local < LOCAL) & (token < VOCAB)
    slot = tl.minimum(tl.maximum(tl.load(Slots + row).to(tl.int64), 0), CAPACITY - 1)
    temp = tl.load(Params + slot * PARAMETERS)
    sample_limit = tl.load(SampleLimits + row) if HAS_INDICES else WIDTH
    default_winner = (vocab_offset + tile * BLOCK).to(tl.float32)
    for p_idx in tl.static_range(POS_PAD):
        pos = first_position + p_idx
        if pos < WIDTH:
            base = Partials + (row * WIDTH + pos) * 3 * BLOCKS + tile
            pos_active = (pos < limit) if HAS_LIMITS else True
            if not pos_active:
                if not FUSE_SUMMARY:
                    tl.store(base, 0.0)
                    tl.store(base + BLOCKS, -float("inf"))
                    tl.store(base + 2 * BLOCKS, 0.0)
            else:
                if p_idx > 0:
                    prev_step = pos - 1
                    p_chosen = tl.sum(tl.load(selected + prev_step, rank < WORLD, other=0.0), 0)
                    q_chosen = tl.sum(tl.load(selected + WORDS // 4 + prev_step, rank < WORLD, other=0.0), 0)
                    log_prefix = tl.minimum(log_prefix + tl.log(p_chosen) - tl.log(q_chosen), 0.0)
                cur_prefix = tl.exp(log_prefix)
                is_draft = pos < limit - 1
                has_p = (pos < sample_limit) if HAS_INDICES else True
                if (not has_p) | (is_draft & (cur_prefix == 0.0)):
                    tl.store(base, 0.0)
                    tl.store(base + BLOCKS, -float("inf"))
                    tl.store(base + 2 * BLOCKS, default_winner)
                else:
                    has_q = is_draft & (pos < WIDTH - 1) & ((pos < sample_limit - 1) if HAS_INDICES else True)
                    p_ns = TargetNormStats + (row * WIDTH + pos) * 4
                    if temp > 0:
                        p_row = (
                            tl.load(SampleIndices + row * WIDTH + pos).to(tl.int64)
                            if HAS_INDICES
                            else (row * WIDTH + pos).to(tl.int64)
                        )
                        p_score = tl.load(P + p_row * LOCAL + local, tile_inside, other=-float("inf"))
                        p_max = tl.load(p_ns)
                        p_total = tl.load(p_ns + 1)
                        p_valid = tl.load(TargetValid + row * WIDTH + pos)
                        p_prob = tl.exp(p_score - p_max) / p_total
                        p = tl.where(tile_inside, tl.where(p_valid, p_prob, (token == 0).to(tl.float32)), 0.0)
                        if has_q:
                            if POINT_MASS_PROPOSAL:
                                draft_tok = tl.load(Q + row * (WIDTH - 1) + pos)
                                q = tl.where(tile_inside & (token.to(tl.int64) == draft_tok), 1.0, 0.0)
                            else:
                                q_row = (row * (WIDTH - 1) + pos).to(tl.int64)
                                q_score = tl.load(Q + q_row * LOCAL + local, tile_inside, other=-float("inf"))
                                q_ns = DraftNormStats + (row * (WIDTH - 1) + pos) * 4
                                q_max = tl.load(q_ns)
                                q_total = tl.load(q_ns + 1)
                                q_valid = tl.load(DraftValid + row * (WIDTH - 1) + pos)
                                q_prob = tl.exp(q_score - q_max) / q_total
                                q = tl.where(tile_inside, tl.where(q_valid, q_prob, (token == 0).to(tl.float32)), 0.0)
                        else:
                            q = tl.zeros((BLOCK,), dtype=tl.float32)
                        correction = tl.maximum(cur_prefix * p - q, 0.0) if is_draft else p
                        corr_mass = tl.sum(correction, 0)
                        pos_mask = tile_inside & (correction > 0)
                        if tl.sum(pos_mask.to(tl.int32), 0) != 0:
                            seed = tl.load(Seeds + slot).to(tl.int64) ^ _TARGET_DOMAIN
                            offset = tl.where(
                                tl.load(RngGeneration + slot) == tl.load(Generations + row),
                                tl.load(RngOffset + slot),
                                0,
                            )
                            score = tl.log(correction) + _token_noise(seed, offset + pos, token)
                            score = tl.where(pos_mask & (score == score), score, -float("inf"))
                            max_score, selected_local = tl.max(
                                score, 0, return_indices=True, return_indices_tie_break_left=True
                            )
                            winner_token = (vocab_offset + tile * BLOCK + selected_local).to(tl.float32)
                        else:
                            max_score = tl.full((), -float("inf"), tl.float32)
                            winner_token = default_winner
                        tl.store(base, corr_mass)
                        tl.store(base + BLOCKS, max_score)
                        tl.store(base + 2 * BLOCKS, winner_token)
                    else:
                        # Greedy (temp <= 0): p and q are point-mass indicators at their NormStats
                        # winners (or token 0 when invalid). At most one token across the entire
                        # vocabulary has correction > 0, so deterministic log(correction) selects the
                        # same token and validity across tiles and TP ranks without P/Q loads or Philox.
                        p_winner = tl.load(p_ns + 3).to(tl.int64)
                        p_valid = tl.load(TargetValid + row * WIDTH + pos)
                        p_tok = tl.where(p_valid, p_winner, 0)
                        tile_start = (vocab_offset + tile * BLOCK).to(tl.int64)
                        tile_end = tl.minimum(
                            (vocab_offset + tl.minimum((tile + 1) * BLOCK, LOCAL)).to(tl.int64),
                            VOCAB,
                        )
                        p_in_tile = (p_tok >= tile_start) & (p_tok < tile_end)
                        if not p_in_tile:
                            tl.store(base, 0.0)
                            tl.store(base + BLOCKS, -float("inf"))
                            tl.store(base + 2 * BLOCKS, default_winner)
                        else:
                            q_matches_p = tl.full((), False, tl.int1)
                            if has_q:
                                if POINT_MASS_PROPOSAL:
                                    q_tok = tl.load(Q + row * (WIDTH - 1) + pos).to(tl.int64)
                                else:
                                    q_ns = DraftNormStats + (row * (WIDTH - 1) + pos) * 4
                                    q_winner = tl.load(q_ns + 3).to(tl.int64)
                                    q_valid = tl.load(DraftValid + row * (WIDTH - 1) + pos)
                                    q_tok = tl.where(q_valid, q_winner, 0)
                                q_matches_p = q_tok == p_tok
                            q_at_p = tl.where(q_matches_p, 1.0, 0.0)
                            corr_val = tl.maximum(cur_prefix - q_at_p, 0.0) if is_draft else tl.full((), 1.0, tl.float32)
                            has_corr = corr_val > 0.0
                            tl.store(base, corr_val)
                            tl.store(base + BLOCKS, tl.where(has_corr, tl.log(corr_val), -float("inf")))
                            tl.store(base + 2 * BLOCKS, tl.where(has_corr, p_tok.to(tl.float32), default_winner))
    if FUSE_SUMMARY:
        _gpu_release_fence(EMIT_GPU_FENCE)
        tl.debug_barrier()
        pos_groups: tl.constexpr = (WIDTH + POS_PAD - 1) // POS_PAD
        arrival_idx = row * pos_groups + pos_group
        arrived = tl.atomic_add(ArrivalCounts + arrival_idx, 1, sem="acq_rel", scope="gpu")
        if arrived == BLOCKS - 1:
            tl.atomic_xchg(ArrivalCounts + arrival_idx, 0, sem="release", scope="gpu")
            _gpu_acquire_fence(EMIT_GPU_FENCE)
            for p_idx in tl.static_range(POS_PAD):
                pos = first_position + p_idx
                if pos < WIDTH:
                    if HAS_LIMITS:
                        if pos < limit:
                            _reduce_correction_summary_cg(
                                Partials, Summary, row * WIDTH + pos, BLOCKS, SUMMARY_PAD, WORDS
                            )
                        else:
                            _store_neutral_correction_summary(Summary, row * WIDTH + pos, WORDS)
                    else:
                        _reduce_correction_summary_cg(
                            Partials, Summary, row * WIDTH + pos, BLOCKS, SUMMARY_PAD, WORDS
                        )


@triton.jit
def _correction_tiles(
    VocabularyOffset,
    P,
    Q,
    Selected,
    Partials,
    Limits,
    Seeds,
    RngGeneration,
    RngOffset,
    Slots,
    Generations,
    SampleIndices,
    SampleLimits,
    CAPACITY: tl.constexpr,
    LOCAL: tl.constexpr,
    VOCAB: tl.constexpr,
    WIDTH: tl.constexpr,
    POS_PAD: tl.constexpr,
    WORLD: tl.constexpr,
    RANK_PAD: tl.constexpr,
    BLOCKS: tl.constexpr,
    BLOCK: tl.constexpr,
    HAS_LIMITS: tl.constexpr,
    WORDS: tl.constexpr,
    HAS_INDICES: tl.constexpr = False,
    POINT_MASS_PROPOSAL: tl.constexpr = False,
):
    tile, row = tl.program_id(0), tl.program_id(1)
    first_position = tl.program_id(2) * POS_PAD
    position = first_position + tl.arange(0, POS_PAD)
    limit = tl.load(Limits + row) if HAS_LIMITS else WIDTH
    if HAS_LIMITS:
        if first_position >= limit:
            base = Partials + (row * WIDTH + position) * 3 * BLOCKS + tile
            tl.store(base, tl.full((POS_PAD,), 0.0, tl.float32), position < WIDTH)
            tl.store(base + BLOCKS, tl.full((POS_PAD,), -float("inf"), tl.float32), position < WIDTH)
            tl.store(base + 2 * BLOCKS, tl.full((POS_PAD,), 0.0, tl.float32), position < WIDTH)
            return
    rank = tl.arange(0, RANK_PAD)
    selected = Selected + (row * WORLD + rank) * WORDS
    log_prefix = tl.full((), 0.0, tl.float32)
    prefix = tl.full((POS_PAD,), 0.0, tl.float32)
    for step in tl.static_range(WIDTH):
        if (step >= first_position) & (step < first_position + POS_PAD):
            prefix = tl.where(position == step, tl.exp(log_prefix), prefix)
        if step < WIDTH - 1:
            if step < first_position + POS_PAD - 1:
                p_chosen = tl.sum(tl.load(selected + step, rank < WORLD, other=0.0), 0)
                q_chosen = tl.sum(tl.load(selected + WORDS // 4 + step, rank < WORLD, other=0.0), 0)
                log_prefix = tl.minimum(log_prefix + tl.log(p_chosen) - tl.log(q_chosen), 0.0)
    local = tile * BLOCK + tl.arange(0, BLOCK)
    token = tl.load(VocabularyOffset) + local
    active_pos = (position < limit) if HAS_LIMITS else (position < WIDTH)
    inside = active_pos[:, None] & (position[:, None] < WIDTH) & (local[None, :] < LOCAL) & (token[None, :] < VOCAB)
    if HAS_INDICES:
        sample_limit = tl.load(SampleLimits + row)
        p_pos = active_pos & (position < sample_limit) & (position < WIDTH)
        p_row = tl.load(SampleIndices + row * WIDTH + position, p_pos, other=0)
        p = tl.load(P + p_row[:, None] * LOCAL + local[None, :], inside & (position[:, None] < sample_limit), other=0.0)
        q_mask = (
            inside
            & (position[:, None] < limit - 1)
            & (position[:, None] < sample_limit - 1)
            & (position[:, None] < WIDTH - 1)
        )
    else:
        p = tl.load(P + (row * WIDTH + position[:, None]) * LOCAL + local[None, :], inside, other=0.0)
        q_mask = inside & (position[:, None] < limit - 1) & (position[:, None] < WIDTH - 1)
    if POINT_MASS_PROPOSAL:
        # Q carries Drafts [batch, WIDTH - 1] (int64) directly, eliminating the dense Q buffer.
        draft_tok = tl.load(
            Q + row * (WIDTH - 1) + position,
            (position < WIDTH - 1) & (position < limit - 1),
            other=-1,
        )
        q = tl.where(q_mask & (token[None, :].to(tl.int64) == draft_tok[:, None]), 1.0, 0.0)
    else:
        q = tl.load(
            Q + (row * (WIDTH - 1) + position[:, None]) * LOCAL + local[None, :],
            q_mask,
            other=0.0,
        )
    correction = tl.where(position[:, None] < limit - 1, tl.maximum(prefix[:, None] * p - q, 0.0), p)
    slot = tl.minimum(tl.maximum(tl.load(Slots + row).to(tl.int64), 0), CAPACITY - 1)
    seed = tl.load(Seeds + slot).to(tl.int64) ^ _TARGET_DOMAIN
    offset = tl.where(tl.load(RngGeneration + slot) == tl.load(Generations + row), tl.load(RngOffset + slot), 0)
    score = tl.log(correction) + _token_noise(seed, offset + position[:, None], token[None, :])
    score = tl.where(inside & (correction > 0) & (score == score), score, -float("inf"))
    selected_local = tl.argmax(score, 1, tie_break_left=True)
    base = Partials + (row * WIDTH + position) * 3 * BLOCKS + tile
    tl.store(base, tl.sum(correction, 1), position < WIDTH)
    tl.store(base + BLOCKS, tl.max(score, 1), position < WIDTH)
    tl.store(
        base + 2 * BLOCKS, (tl.load(VocabularyOffset) + tile * BLOCK + selected_local).to(tl.float32), position < WIDTH
    )


@triton.jit
def _correction_records(Partials, Summary, BLOCKS: tl.constexpr, PAD: tl.constexpr, WORDS: tl.constexpr):
    distribution = tl.program_id(0)
    tile = tl.arange(0, PAD)
    base = Partials + distribution * 3 * BLOCKS + tile
    masses = tl.load(base, tile < BLOCKS, other=0.0)
    scores = tl.load(base + BLOCKS, tile < BLOCKS, other=-float("inf"))
    ids = tl.load(base + 2 * BLOCKS, tile < BLOCKS, other=0.0)
    winner = tl.argmax(scores, 0, tie_break_left=True)
    token = tl.sum(tl.where(tile == winner, ids, 0.0), 0)
    word = tl.arange(0, WORDS)
    record = tl.where(
        word == 0, tl.sum(masses, 0), tl.where(word == 1, tl.max(scores, 0), tl.where(word == 2, token, 0.0))
    )
    tl.store(Summary + distribution * WORDS + word, record)


@triton.jit
def _complete_block(
    Selected,
    Residual,
    Drafts,
    DraftValid,
    TargetValid,
    Limits,
    Slots,
    Generations,
    LiveRows,
    Generation,
    Status,
    Seeds,
    RngGeneration,
    RngOffset,
    Tokens,
    Count,
    Accepted,
    Offered,
    Valid,
    Increment,
    Survival,
    WIDTH: tl.constexpr,
    WORLD: tl.constexpr,
    RANK_PAD: tl.constexpr,
    CAPACITY: tl.constexpr,
    BATCH: tl.constexpr,
    VOCAB: tl.constexpr,
    RUNNING: tl.constexpr,
    RESERVATION: tl.constexpr,
    HAS_LIMITS: tl.constexpr,
    WORDS: tl.constexpr,
    SURVIVAL: tl.constexpr,
    POSITIONS: tl.constexpr,
):
    row = tl.program_id(0)
    rank = tl.arange(0, RANK_PAD)
    records = Selected + (row * WORLD + rank) * WORDS
    limit = tl.load(Limits + row) if HAS_LIMITS else WIDTH
    valid = (
        (limit >= 1)
        & (limit <= WIDTH)
        & _row_live(Slots, Generations, LiveRows, Generation, Status, row, CAPACITY, BATCH, RUNNING)
    )
    slot = tl.minimum(tl.maximum(tl.load(Slots + row).to(tl.int64), 0), CAPACITY - 1)
    seed = tl.load(Seeds + slot).to(tl.int64) ^ _TARGET_DOMAIN
    offset = tl.where(tl.load(RngGeneration + slot) == tl.load(Generations + row), tl.load(RngOffset + slot), 0)
    log_prefix = tl.full((), 0.0, tl.float32)
    accepted = tl.full((), 0, tl.int32)
    step_ids = tl.arange(0, POSITIONS)
    probs = tl.full((POSITIONS,), 0.0, tl.float32)
    survivals = tl.full((POSITIONS,), -1.0, tl.float32)
    for step in tl.static_range(WIDTH):
        if step < limit:
            mass = tl.sum(tl.load(records + 2 * (WORDS // 4) + step, rank < WORLD, other=0.0), 0)
            valid &= (tl.abs(mass - 1) <= 1e-4) & tl.load(TargetValid + row * WIDTH + step)
            if step < WIDTH - 1:
                if step < limit - 1:
                    qmass = tl.sum(tl.load(records + 3 * (WORDS // 4) + step, rank < WORLD, other=0.0), 0)
                    token = tl.load(Drafts + row * (WIDTH - 1) + step)
                    q = tl.sum(tl.load(records + WORDS // 4 + step, rank < WORLD, other=0.0), 0)
                    p = tl.sum(tl.load(records + step, rank < WORLD, other=0.0), 0)
                    valid &= (
                        (tl.abs(qmass - 1) <= 1e-4)
                        & (q > 0)
                        & (token >= 0)
                        & (token < VOCAB)
                        & tl.load(DraftValid + row * (WIDTH - 1) + step)
                    )
                    log_prefix = tl.minimum(log_prefix + tl.log(p) - tl.log(q), 0.0)
                    prefix = tl.exp(log_prefix)
                    probability = prefix
                    if step < limit - 2:
                        next_record = Residual + ((row * WIDTH + step + 1) * WORLD + rank) * WORDS
                        mass = tl.sum(tl.load(next_record, rank < WORLD, other=0.0), 0)
                        denominator = mass + 1.0 - prefix
                        probability = tl.where(denominator > 0, mass / denominator, 1.0)
                    counter = (offset + step).to(tl.uint64)
                    bits, _, _, _ = tl.philox(seed, counter.to(tl.uint32), (counter >> 32).to(tl.uint32), 0, 0)
                    draw = (bits.to(tl.float32) + 0.5) * 2.3283064365386963e-10
                    accepted = tl.where(draw <= probability, step + 1, accepted)
                    clamped_prob = tl.where(
                        probability == probability, tl.minimum(tl.maximum(probability, 0.0), 1.0), 0.0
                    )
                    probs = tl.where(step_ids == step, clamped_prob, probs)
    # Block verification accepts prefix >= s + 1 iff at least one independent test
    # k in s..(limit - 2) satisfies draw_k <= h_k, giving conditional survival
    # P(accepted >= s + 1 | drafts) = 1 - prod_{k=s}^{limit - 2} (1 - h_k).
    # Evaluating backward via S_s = S_{s+1} + h_s * (1 - S_{s+1}) preserves FP32
    # monotonicity and avoids catastrophic cancellation near 0.
    suffix = tl.full((), 0.0, tl.float32)
    for back in tl.static_range(WIDTH - 1):
        step = WIDTH - 2 - back
        if step < limit - 1:
            h = tl.sum(tl.where(step_ids == step, probs, 0.0), 0)
            suffix = tl.minimum(suffix + h * (1.0 - suffix), 1.0)
            survivals = tl.where(step_ids == step, suffix, survivals)
    correction = Residual + ((row * WIDTH + accepted) * WORLD + rank) * WORDS
    winners = tl.load(correction + 1, rank < WORLD, other=-float("inf"))
    selected_rank = tl.argmax(winners, 0, tie_break_left=True)
    ids = tl.load(correction + 2, rank < WORLD, other=0.0)
    next_token = tl.sum(tl.where(rank == selected_rank, ids, 0.0), 0).to(tl.int64)
    valid &= tl.max(winners, 0) > -float("inf")
    draft = tl.load(Drafts + row * (WIDTH - 1) + step_ids, step_ids < WIDTH - 1, other=-1)
    output = tl.where(step_ids < accepted, draft, next_token)
    tl.store(Tokens + row * WIDTH + step_ids, tl.where(valid & (step_ids <= accepted), output, -1), step_ids < WIDTH)
    tl.store(Survival + row * SURVIVAL + step_ids, tl.where(valid, survivals, -1.0), step_ids < SURVIVAL)
    tl.store(Valid + row, valid)
    tl.store(Offered + row, tl.minimum(tl.maximum(limit - 1, 0), WIDTH - 1))
    tl.store(Accepted + row, tl.where(valid, accepted, 0))
    tl.store(Count + row, tl.where(valid, accepted + 1, 0))
    tl.store(Increment + row, tl.where(valid, RESERVATION, 0))


def sampling_policy_uses_filters(sampling) -> bool:
    """Return whether a declared sampling policy permits top-k, top-p, or min-p filtering."""
    if sampling is None:
        return False
    return (
        sampling.top_p != 1
        or sampling.top_k > 0
        or sampling.min_p != 0
        or bool({"top_p", "top_k", "min_p"} & set(sampling.ranges))
    )


class PreparedVocabularySoftmax:
    """Local FP32 distributions with global target cutoffs and full-softmax proposals.

    Targets apply top-k, then top-p including boundary ties, then min-p.
    Fixed unfiltered policies can omit the radix passes; unexpected filters then
    invalidate the row. Proposals retain the distribution used for the draw. Penalties,
    temperature and grammar use global token IDs and the committed histogram.
    """

    def __init__(
        self,
        logits,
        probabilities,
        valid,
        requests,
        slots,
        generations,
        live_rows,
        candidates,
        *,
        start,
        runtime,
        session,
        coordinator,
        name,
        workspace=None,
        apply_filters=False,
        embedding=None,
        head=None,
        pending=None,
        seeds=None,
        offsets=None,
        tokens=None,
        tile_masses=None,
        norm_stats=None,
        token_limits=None,
        confidence=None,
        stage_rows: bool = False,
        tile_rows: int | None = None,
        raw_lse=None,
        logprob_requested=None,
        sample_indices=None,
        sample_limits=None,
        active_steps=None,
        score_block: int = DEFAULT_VERIFY_SCORE_BLOCK,
        markov_batched_opt: int = DEFAULT_MARKOV_BATCHED_OPT,
        fused_summary: bool = False,
        row_offsets=None,
        grammar_delivery=None,
    ):
        sample = tokens is not None
        has_indices = sample_indices is not None
        if has_indices:
            if sample:
                raise ValueError("indexed compact vocabulary logits apply only to target softmax")
            if token_limits is None or sample_limits is None:
                raise ValueError("indexed compact vocabulary logits require token_limits and sample_limits")
            if (
                logits.ndim != 2
                or logits.dtype not in (torch.bfloat16, torch.float32)
                or logits.stride(-1) != 1
                or valid.ndim != 2
            ):
                raise ValueError("indexed vocabulary logits require 2D BF16/FP32 [tokens,local vocabulary] and 2D valid")
            b, w = valid.shape
            local = logits.shape[1]
            prob_shape = tuple(logits.shape)
        else:
            if logits.ndim != 3 or logits.dtype not in (torch.bfloat16, torch.float32) or logits.stride(-1) != 1:
                raise ValueError("vocabulary logits require BF16/FP32 [batch,width,local vocabulary]")
            b, w, local = logits.shape
            prob_shape = (b, w, local)
        _geometry(b, w + 1 if sample else w)
        world = 1 if runtime is None else runtime.world_size
        if (
            type(start) is not int
            or start < 0
            or start % local
            or start + local > local * world
            or not (local * (world - 1) < requests.vocab_size <= local * world)
            or requests.vocab_size > 2**24
        ):
            raise ValueError("vocabulary shards require equal contiguous partitions covering exactly the vocabulary")
        device = logits.device
        _metadata(requests, slots, generations, live_rows, b, device)
        _tensor(probabilities, prob_shape, torch.float32, device, "local probabilities")
        _tensor(valid, (b, w), torch.bool, device, "distribution validity")
        _tensor(candidates, (b, w if sample else w - 1), torch.int64, device, "candidate prefix IDs")
        if has_indices:
            _tensor(sample_indices, (b * w,), torch.int64, device, "sample indices")
            _tensor(sample_limits, (b,), torch.int32, device, "sample limits")
        if active_steps is not None:
            if not sample or type(active_steps) is not int or not 0 <= active_steps <= w:
                raise ValueError("active_steps must be an integer within 0..=width for proposal sampling")
        self.active_steps = w if (not sample or active_steps is None) else active_steps
        self.sample_indices, self.sample_limits, self.has_indices = sample_indices, sample_limits, has_indices
        if type(score_block) is not int or score_block not in ALLOWED_VERIFY_SCORE_BLOCKS:
            raise ValueError(f"score_block must be one of {ALLOWED_VERIFY_SCORE_BLOCKS}, got {score_block!r}")
        if type(markov_batched_opt) is not int or markov_batched_opt not in ALLOWED_MARKOV_BATCHED_OPTS:
            raise ValueError(
                f"markov_batched_opt must be one of {ALLOWED_MARKOV_BATCHED_OPTS}, got {markov_batched_opt!r}"
            )
        if type(fused_summary) is not bool:
            raise TypeError("fused_summary must be a boolean")
        blocks = triton.cdiv(local, 256)
        if tile_masses is not None and norm_stats is not None:
            raise ValueError("vocabulary distribution accepts either tile_masses or norm_stats, not both")
        if tile_masses is not None:
            _tensor(tile_masses, (b, w, blocks), torch.float32, device, "tile probability masses")
        if norm_stats is not None:
            _tensor(norm_stats, (b, w, NORM_STATS_WORDS), torch.float32, device, "deferred normalization stats")
        if token_limits is not None:
            _tensor(token_limits, (b,), torch.int32, device, "token limits")
        if confidence is not None:
            _tensor(confidence, (b, w), torch.float32, device, "distribution confidence")
        if (raw_lse is None) != (logprob_requested is None) or (sample and raw_lse is not None):
            raise ValueError("raw logprobs require a target distribution, raw LSE output and request flags")
        self.raw_lse, self.logprob_requested = raw_lse, logprob_requested
        self.has_raw_lse = raw_lse is not None
        if self.has_raw_lse:
            if not logits.is_contiguous():
                raise ValueError("raw logprobs require contiguous target logits")
            _tensor(raw_lse, (b, w), torch.float32, device, "raw logprob LSE")
            _tensor(logprob_requested, (requests.capacity,), torch.int32, device, "logprob_requested")
        self.markov = embedding is not None
        fp8 = isinstance(head, RowScaledFP8MarkovWeight)
        values = head.values if fp8 else head
        scale = head.scale if fp8 else None
        if sample:
            _tensor(tokens, (b, w), torch.int64, device, "proposal tokens")
            _tensor(seeds, (b,), torch.int64, device, "proposal seeds")
            _tensor(offsets, (b,), torch.int64, device, "proposal offsets")
            if self.markov:
                if (
                    embedding.dtype != torch.bfloat16
                    or embedding.ndim != 2
                    or embedding.shape[0] != requests.vocab_size
                    or not embedding.is_contiguous()
                    or values.shape != (local, embedding.shape[1])
                    or not values.is_contiguous()
                    or values.dtype != (torch.float8_e4m3fn if fp8 else torch.bfloat16)
                    or embedding.shape[1] % 64
                    or values.device != device
                    or embedding.device != device
                ):
                    raise ValueError(
                        "Markov proposals require replicated BF16 embeddings and a contiguous BF16/E4M3 head shard"
                    )
                _tensor(pending, (b,), torch.int64, device, "pending tokens")
                if fp8:
                    record_numeric_tensor(values)
                    record_numeric_tensor(scale)
        elif self.markov:
            raise ValueError("target softmax cannot attach proposal Markov weights")
        if type(stage_rows) is not bool:
            raise TypeError("stage_rows must be a boolean")
        if stage_rows and not (sample and self.markov):
            raise ValueError("stage_rows needs Markov proposals")
        self.stage_rows = stage_rows
        if tile_rows is not None and (type(tile_rows) is not int or tile_rows < 1):
            raise ValueError("tile_rows must be a positive integer or None")
        if tile_rows is not None and not (sample and self.markov):
            raise ValueError("tile_rows needs Markov proposals")
        self.tile_rows = tile_rows
        self.logits, self.probabilities, self.valid = logits, probabilities, valid
        self.tile_masses, self.has_masses = tile_masses, tile_masses is not None
        self.norm_stats, self.deferred_normalize = norm_stats, norm_stats is not None
        self.limits, self.has_token_limits = token_limits, token_limits is not None
        self.confidence, self.has_confidence = confidence, confidence is not None
        from hyperflare_recipes.components.grammar_delivery import resolve_grammar_delivery

        grammar_delivery = resolve_grammar_delivery(requests, grammar_delivery, enabled=not sample)
        if grammar_delivery is not None and grammar_delivery.mask_words < (requests.vocab_size + 31) // 32:
            raise ValueError("grammar_delivery.mask_words must cover vocabulary softmax vocabulary")
        if row_offsets is not None:
            _tensor(row_offsets, (b,), torch.int32, device, "row offsets")
        self.grammar_delivery = grammar_delivery
        self.row_offsets = row_offsets if grammar_delivery is not None else None
        self.has_row_offsets = self.row_offsets is not None
        self._grammar_wait = None
        if grammar_delivery is not None:
            from ignition.components.grammar_delivery import PreparedGrammarWait

            self._grammar_wait = PreparedGrammarWait(grammar_delivery)
        self.state, self.slots, self.generations, self.live_rows = requests, slots, generations, live_rows
        self.candidates, self.start, self.world, self.batch, self.width, self.local = (
            candidates,
            start,
            world,
            b,
            w,
            local,
        )
        # Rank-local vocabulary placement is a binding, so TP peers reuse the
        # same compiled computation while retaining their own global token IDs.
        self.vocabulary_offset = persistent_copy(torch.tensor([start], dtype=torch.int32, device=device))
        self.embedding, self.head, self.scale, self.pending = embedding, values, scale, pending
        self.seeds, self.offsets, self.tokens, self.sample = seeds, offsets, tokens, sample
        self.step_gated = bool(sample and self.has_token_limits and self.width > 1 and self.active_steps > 0)
        self.batched_finish = bool(sample and self.markov and self.active_steps > 1)
        self.use_tiled_markov = bool(
            self.batched_finish and self.markov and stage_rows and scale is not None
            and tile_rows is None and 17 <= b <= 32 and values.shape[1] % 64 == 0
        )
        self.markov_batched_opt = int(markov_batched_opt)
        self.use_batched_markov = bool(
            not self.use_tiled_markov
            and self.markov
            and self.sample
            and b >= 2
            and values.shape[1] >= 64
            and self.tile_rows != 1
        )
        # 1-wave C1 (B=1, non-batched non-tiled Markov) uses BLOCK=256 / CHUNK=32 / num_warps=8;
        # 2D batched Markov uses BLOCK=128 / num_warps=8; target verify defaults to score_block=2048.
        self._c1_markov = bool(self.markov and self.sample and not self.use_tiled_markov and not self.use_batched_markov)
        self.score_block = 256
        self.markov_chunk = 32 if self._c1_markov else 64
        self.score_num_warps = 8 if self._c1_markov else 4
        if not self.sample:
            self.score_block = int(score_block)
            self.score_num_warps = 8 if self.score_block >= 1024 else 4
        elif self.use_batched_markov:
            self.score_block = 128
            self.score_num_warps = 8
        score_blocks = triton.cdiv(local, self.score_block)
        self.raw_tiles = score_blocks if self.has_raw_lse else 0
        summary_rows = b if sample else b * w
        self.fused_summary = bool(fused_summary) and not (not sample and apply_filters)
        if self.use_batched_markov and self.markov_batched_opt == 2 and b >= 8:
            self.fused_summary = False
        self.arrival_counts = (
            persistent_zeros((summary_rows,), torch.int32, device) if self.fused_summary else None
        )
        gathered_shape = (
            (self.active_steps, b, world * SUMMARY_WORDS)
            if self.batched_finish
            else (summary_rows, world * SUMMARY_WORDS)
        )
        staged_shape = (
            ((self.active_steps, b, embedding.shape[1]) if self.batched_finish else (b, embedding.shape[1]))
            if stage_rows
            else None
        )
        partial_words = 6 if self.has_confidence else 5
        self.scratch = bind_scratch(
            dict(
                partials=((summary_rows, partial_words, score_blocks), torch.float32),
                summary=((summary_rows, SUMMARY_WORDS), torch.float32),
                gathered=(gathered_shape, torch.float32),
                **({"step_gates": ((self.active_steps, 4), torch.int32)} if self.step_gated else {}),
                **({"raw_stats": ((b, w, self.raw_tiles, 2), torch.float32)} if self.raw_tiles else {}),
                **({"staged": (staged_shape, torch.bfloat16)} if stage_rows else {}),
                **({"markov_bias": ((b, local), torch.float32)} if self.use_tiled_markov else {}),
            ),
            device=device,
            workspace=workspace,
        )
        self._gathered_views = (
            tuple(self.scratch["gathered"][i] for i in range(self.active_steps)) if self.batched_finish else ()
        )
        self._staged_views = (
            tuple(self.scratch["staged"][i] for i in range(self.active_steps))
            if (stage_rows and self.batched_finish)
            else ()
        )
        self._step_gate_views = (
            tuple(self.scratch["step_gates"][i, :1] for i in range(self.active_steps)) if self.step_gated else ()
        )
        gather_output = self._gathered_views[0] if self.batched_finish else self.scratch["gathered"]
        self.gather = PreparedAllGather(
            self.scratch["summary"],
            gather_output,
            runtime=runtime,
            session=session,
            coordinator=coordinator,
            name=name + ".statistics",
            has_gate=self.step_gated,
        )
        self.filter_gather = None
        if not sample and apply_filters:
            self.filter_gather = PreparedAllGather(
                self.scratch["summary"], self.scratch["gathered"], runtime=runtime,
                session=session, coordinator=coordinator, name=name + ".cutoffs", has_gate=True,
            )
        self.step_gate_kernel = None
        self.steps = None
        self.batched_normalize = None

    def prepare(self):
        from ignition.components.sampling import RUNNING

        b, w, local, s, state = self.batch, self.width, self.local, self.scratch, self.state
        blocks = triton.cdiv(local, 256)
        score_blocks = triton.cdiv(local, self.score_block)
        use_batched_markov = self.use_batched_markov
        rows_per_cta = min(b, self.tile_rows or 16, 16) if use_batched_markov else 1
        if self.step_gated:
            self.step_gate_kernel = prepare_triton(
                _prepare_proposal_step_gates,
                (
                    self.limits,
                    self.valid,
                    self.tokens,
                    self.confidence,
                    s["step_gates"],
                    self.slots,
                    self.generations,
                    self.live_rows,
                    state.generation,
                    state.status,
                ),
                (1, 1, 1),
                BATCH=b,
                WIDTH=w,
                ACTIVE_STEPS=self.active_steps,
                BATCH_PAD=triton.next_power_of_2(b),
                STEP_PAD=triton.next_power_of_2(w),
                CAPACITY=state.capacity,
                RUNNING=RUNNING,
                HAS_CONFIDENCE=self.has_confidence,
                HAS_LIVENESS=True,
                num_warps=4,
            )
        steps = []
        logit_step_stride = 0 if self.has_indices else self.logits.stride(1)
        for step in range(self.active_steps if self.sample else 1):
            summary_rows = b if self.sample else b * w
            step_gate_arg = self._step_gate_views[step] if self.step_gated else None
            staged_step = self._staged_views[step] if (self.stage_rows and self.batched_finish) else s.get("staged")
            score_embedding = (
                s["markov_bias"]
                if self.use_tiled_markov
                else staged_step
                if self.stage_rows
                else self.embedding
            )
            score_prefix_args = (
                self.vocabulary_offset,
                self.logits,
                self.probabilities,
                s["partials"],
                score_embedding,
                self.head,
                self.scale,
                self.pending,
                self.candidates,
                state.histogram,
                self.slots,
                self.generations,
                self.live_rows,
                state.generation,
                state.status,
                state.parameters,
                state.top_k if self.filter_gather is None else None,
                state.grammar_mask,
                state.grammar_enabled,
                self.seeds,
                self.offsets,
                self.limits,
            )
            score_stride_args = (
                self.logits.stride(0),
                logit_step_stride,
                state.histogram.stride(0),
                state.grammar_mask.stride(0),
            )
            score_kwargs = dict(
                LOCAL=local,
                VOCAB=state.vocab_size,
                WIDTH=w,
                DRAFTS=self.candidates.shape[1],
                PREFIX=step if self.sample else w - 1,
                BLOCKS=score_blocks,
                CAPACITY=state.capacity,
                BATCH=b,
                RUNNING=RUNNING,
                MARKOV=self.markov,
                RANK=64 if self.head is None else self.head.shape[1],
                FP8=self.scale is not None,
                SAMPLE=self.sample,
                STEP=step,
                BLOCK=self.score_block,
                HAS_LIMITS=self.has_token_limits,
                STAGED=self.stage_rows,
                PARAMETERS=state.parameters.shape[1],
                HAS_GATE=self.step_gated,
                HAS_CONFIDENCE=self.has_confidence,
                num_warps=self.score_num_warps,
                enable_fp_fusion=False,
            )
            pre_ops = []
            if self.stage_rows and (not self.batched_finish or step == 0):
                pre_ops.append(
                    prepare_triton(
                        _stage_markov_rows,
                        (self.embedding, self.pending, self.candidates, staged_step, step_gate_arg),
                        (b, 1, 1),
                        DRAFTS=self.candidates.shape[1],
                        VOCAB=state.vocab_size,
                        RANK=self.head.shape[1],
                        RANK_PAD=triton.next_power_of_2(self.head.shape[1]),
                        STEP=step,
                        HAS_GATE=self.step_gated,
                        num_warps=1,
                    )
                )
            if self.use_tiled_markov:
                pre_ops.append(
                    prepare_triton(
                        _markov_gemm_bias,
                        (staged_step, self.head, self.scale, s["markov_bias"], step_gate_arg),
                        (triton.cdiv(local, 256), 1, 1),
                        LOCAL=local,
                        RANK=self.head.shape[1],
                        BATCH=b,
                        BLOCK_M=256,
                        BLOCK_N=max(16, triton.next_power_of_2(b)),
                        BLOCK_K=64,
                        HAS_GATE=self.step_gated,
                        num_warps=4,
                    )
                )
            if use_batched_markov:
                batched_kernel = (
                    _score_tiles_markov_batched_t
                    if self.markov_batched_opt == 3
                    else _score_tiles_markov_batched
                )
                score = prepare_triton(
                    batched_kernel,
                    (*score_prefix_args, step_gate_arg, s["summary"], self.arrival_counts, *score_stride_args),
                    (score_blocks, triton.cdiv(b, rows_per_cta), 1),
                    ROWS_PER_CTA=rows_per_cta,
                    FUSE_SUMMARY=self.fused_summary,
                    SUMMARY_PAD=triton.next_power_of_2(score_blocks),
                    OPT_BATCHED_SUMMARY=(self.markov_batched_opt != 0),
                    **score_kwargs,
                )
            else:
                gd = self.grammar_delivery
                row_offsets_arg = self.row_offsets if self.has_row_offsets else self.slots
                rmi_arg = gd.row_mask_index if gd is not None else self.slots
                compact_arg = gd.masks if gd is not None else state.grammar_mask
                async_stride = gd.masks.stride(0) if gd is not None else 1
                score = prepare_triton(
                    _score_tiles,
                    (
                        *score_prefix_args,
                        self.sample_indices,
                        self.sample_limits,
                        step_gate_arg,
                        *score_stride_args,
                        self.logprob_requested if self.has_raw_lse else None,
                        s.get("raw_stats"),
                        s["summary"],
                        self.arrival_counts,
                        row_offsets_arg,
                        rmi_arg,
                        compact_arg,
                        async_stride,
                    ),
                    (score_blocks, summary_rows, 1),
                    PRECOMPUTED_BIAS=self.use_tiled_markov,
                    HAS_INDICES=self.has_indices,
                    MARKOV_CHUNK=self.markov_chunk,
                    HAS_RAW_LSE=self.has_raw_lse,
                    FUSE_SUMMARY=self.fused_summary,
                    SUMMARY_PAD=triton.next_power_of_2(score_blocks),
                    RAW_TILES=self.raw_tiles,
                    RAW_PAD=triton.next_power_of_2(self.raw_tiles) if self.raw_tiles else 0,
                    HAS_ASYNC_GRAMMAR=gd is not None,
                    HAS_ROW_OFFSETS=self.has_row_offsets,
                    MAX_PACKED_ROWS=gd.max_packed_rows if gd is not None else 1,
                    **score_kwargs,
                )
            summary = (
                None
                if self.fused_summary
                else prepare_triton(
                    _softmax_records,
                    (
                        s["partials"],
                        s["summary"],
                        s.get("raw_stats"),
                        self.logprob_requested,
                        self.slots if self.has_raw_lse else None,
                        self.live_rows if self.has_raw_lse else None,
                        step_gate_arg,
                    ),
                    (summary_rows, 1, 1),
                    BLOCKS=score_blocks,
                    PAD=triton.next_power_of_2(score_blocks),
                    WIDTH=w,
                    CAPACITY=state.capacity,
                    BATCH=b,
                    RAW_TILES=self.raw_tiles,
                    RAW_PAD=triton.next_power_of_2(self.raw_tiles) if self.raw_tiles else 0,
                    HAS_GATE=self.step_gated,
                    HAS_CONFIDENCE=self.has_confidence,
                    num_warps=4,
                )
            )
            if self.batched_finish:
                stage_next = bool(self.stage_rows and step + 1 < self.active_steps)
                if step + 1 < self.active_steps or self.deferred_normalize:
                    rank = 1 if not stage_next else self.head.shape[1]
                    write_conf = bool(self.has_confidence and self.deferred_normalize)
                    normalize = prepare_triton(
                        _extract_and_stage_markov,
                        (
                            self._gathered_views[step],
                            self.valid,
                            self.tokens,
                            self.embedding if stage_next else self.tokens,
                            self._staged_views[step + 1] if stage_next else self.tokens,
                            self.limits,
                            self.slots,
                            self.generations,
                            self.live_rows,
                            state.generation,
                            state.status,
                            step_gate_arg,
                            self.vocabulary_offset if self.deferred_normalize else None,
                            self.norm_stats if self.deferred_normalize else None,
                            self.confidence if write_conf else None,
                            state.parameters if self.deferred_normalize else None,
                        ),
                        (b, 1, 1),
                        VOCAB=state.vocab_size,
                        WIDTH=w,
                        STEP=step,
                        WORLD=self.world,
                        CAPACITY=state.capacity,
                        BATCH=b,
                        RUNNING=RUNNING,
                        RANK_PAD=triton.next_power_of_2(self.world),
                        STAGE_NEXT=stage_next,
                        RANK=rank,
                        EMBED_PAD=triton.next_power_of_2(rank),
                        HAS_LIMITS=self.has_token_limits,
                        HAS_GATE=self.step_gated,
                        LOCAL=local,
                        WRITE_NORM_STATS=self.deferred_normalize,
                        HAS_CONFIDENCE=write_conf,
                        PARAMETERS=state.parameters.shape[1],
                        num_warps=1,
                    )
                else:
                    normalize = None
            elif self.deferred_normalize:
                normalize = prepare_triton(
                    _finalize_distribution_stats,
                    (
                        self.vocabulary_offset,
                        s["gathered"],
                        self.norm_stats,
                        self.valid,
                        self.tokens,
                        self.confidence,
                        self.limits,
                        self.slots,
                        self.generations,
                        self.live_rows,
                        state.generation,
                        state.status,
                        state.parameters,
                        self.logprob_requested,
                        self.raw_lse,
                        self.sample_limits,
                        step_gate_arg,
                    ),
                    (summary_rows, 1, 1),
                    LOCAL=local,
                    VOCAB=state.vocab_size,
                    WIDTH=w,
                    STEP=step,
                    WORLD=self.world,
                    CAPACITY=state.capacity,
                    BATCH=b,
                    RUNNING=RUNNING,
                    SAMPLE=self.sample,
                    RANK_PAD=triton.next_power_of_2(self.world),
                    HAS_LIMITS=self.has_token_limits,
                    HAS_CONFIDENCE=self.has_confidence,
                    RAW_LOGPROBS=self.has_raw_lse,
                    PARAMETERS=state.parameters.shape[1],
                    HAS_INDICES=self.has_indices,
                    HAS_GATE=self.step_gated,
                    num_warps=1,
                    enable_fp_fusion=False,
                )
            else:
                normalize = prepare_triton(
                    _finish_distribution,
                    (
                        self.vocabulary_offset,
                        self.probabilities,
                        s["gathered"],
                        self.valid,
                        self.tokens,
                        self.tile_masses,
                        self.confidence,
                        self.limits,
                        self.slots,
                        self.generations,
                        self.live_rows,
                        state.generation,
                        state.status,
                        state.parameters,
                        self.logprob_requested,
                        self.raw_lse,
                        self.sample_indices,
                        self.sample_limits,
                        step_gate_arg,
                    ),
                    (blocks, summary_rows, 1),
                    LOCAL=local,
                    VOCAB=state.vocab_size,
                    WIDTH=w,
                    STEP=step,
                    WORLD=self.world,
                    CAPACITY=state.capacity,
                    BATCH=b,
                    RUNNING=RUNNING,
                    SAMPLE=self.sample,
                    BLOCK=256,
                    BLOCKS=blocks,
                    RANK_PAD=triton.next_power_of_2(self.world),
                    HAS_MASSES=self.has_masses,
                    HAS_LIMITS=self.has_token_limits,
                    HAS_CONFIDENCE=self.has_confidence,
                    RAW_LOGPROBS=self.has_raw_lse,
                    PARAMETERS=state.parameters.shape[1],
                    HAS_INDICES=self.has_indices,
                    HAS_GATE=self.step_gated,
                    num_warps=4,
                    enable_fp_fusion=False,
                )
            steps.append((score, summary, normalize, *pre_ops))
        if self.batched_finish and not self.deferred_normalize:
            self.batched_normalize = prepare_triton(
                _finish_distribution_batched,
                (
                    self.vocabulary_offset,
                    self.probabilities,
                    s["gathered"],
                    self.valid,
                    self.tokens,
                    self.tile_masses,
                    self.confidence,
                    self.limits,
                    self.slots,
                    self.generations,
                    self.live_rows,
                    state.generation,
                    state.status,
                    state.parameters,
                    s["step_gates"] if self.step_gated else None,
                    0,
                ),
                (blocks, self.active_steps * b, 1),
                LOCAL=local,
                WIDTH=w,
                WORLD=self.world,
                CAPACITY=state.capacity,
                BATCH=b,
                RUNNING=RUNNING,
                BLOCK=256,
                BLOCKS=blocks,
                RANK_PAD=triton.next_power_of_2(self.world),
                HAS_MASSES=self.has_masses,
                HAS_LIMITS=self.has_token_limits,
                HAS_CONFIDENCE=self.has_confidence,
                PARAMETERS=state.parameters.shape[1],
                HAS_GATE=self.step_gated,
                num_warps=4,
                enable_fp_fusion=False,
            )
        self.steps = tuple(steps)

    def functional(self, *, session):
        if self.steps is None:
            raise RuntimeError("vocabulary distributions require preparation before functional conversion")
        values = dict(
            self.scratch,
            logits=self.logits,
            probabilities=self.probabilities,
            valid=self.valid,
            candidates=self.candidates,
            pending=self.pending,
            seeds=self.seeds,
            offsets=self.offsets,
            tokens=self.tokens,
            tile_masses=self.tile_masses,
            norm_stats=self.norm_stats,
            limits=self.limits,
            confidence=self.confidence,
            raw_lse=self.raw_lse,
            sample_indices=self.sample_indices,
            sample_limits=self.sample_limits,
            row_offsets=self.row_offsets,
        )
        self.local_layout = {
            name: (tuple(value.shape), value.dtype) for name, value in values.items() if value is not None
        }
        names = {id(value): name for name, value in values.items() if value is not None}
        for i, view in enumerate(self._gathered_views):
            names[id(view)] = ("gathered", i)
        for i, view in enumerate(self._staged_views):
            names[id(view)] = ("staged", i)
        for i, view in enumerate(self._step_gate_views):
            names[id(view)] = f"step_gate_{i}"
        ops = [op for operations in self.steps for op in operations if op is not None]
        if self.step_gate_kernel is not None:
            ops.append(self.step_gate_kernel)
        if self.batched_normalize is not None:
            ops.append(self.batched_normalize)
        for operation in ops:
            operation.local_slots = tuple(
                (index, names[id(value)]) for index, value in enumerate(operation.args) if id(value) in names
            )
            operation.args = tuple(None if id(value) in names else value for value in operation.args)
        self.gather.functional(session=session)
        if self.filter_gather is not None:
            self.filter_gather.functional(session=session)
        self.logits = self.probabilities = self.valid = self.candidates = self.pending = None
        self.seeds = self.offsets = self.tokens = self.scratch = self.tile_masses = self.norm_stats = None
        self.limits = self.confidence = self.raw_lse = None
        self.sample_indices = self.sample_limits = self.row_offsets = None
        self._gathered_views = self._staged_views = self._step_gate_views = ()
        return self

    def _filtered_target(self, local):
        from .vocabulary_filter import filter_scores

        def launch(operation):
            if local is None:
                operation()
            else:
                args = list(operation.args)
                for index, name in operation.local_slots:
                    args[index] = local[name]
                launch_triton(operation.kernel, operation.compiled, tuple(args), operation.grid, **operation.options)

        score, summary, normalize = self.steps[0]
        scratch = self.scratch if local is None else local
        scores = self.probabilities if local is None else local["probabilities"]
        indices = self.sample_indices if local is None else local["sample_indices"]
        launch(score)
        launch(summary)
        records = self.gather(scratch["summary"], output=scratch["gathered"])
        active_gate = filter_scores(
            scores, indices, scratch["partials"], records, self.slots, self.state.parameters,
            self.state.top_k, self.filter_gather, width=self.width,
            vocabulary=self.state.vocab_size, world=self.world, block=self.score_block,
        )
        launch(summary)
        self.filter_gather(scratch["summary"], output=scratch["gathered"], gate=active_gate)
        launch(normalize)
        return scores

    def prepare_proposal_step_gates(self, token_limits, *, valid, tokens, confidence=None):
        """Compute per-step proposal execution gates and clear inactive slots once per round."""
        if not self.step_gated:
            return None
        if self.step_gate_kernel is None:
            raise RuntimeError("vocabulary distributions require preparation")
        if token_limits is None:
            raise ValueError("vocabulary distribution token limits must match the prepared mask contract")
        if self.has_confidence and confidence is None:
            raise ValueError("vocabulary distribution requires caller-owned confidence when prepared with confidence")
        if self.scratch is not None:
            self.step_gate_kernel()
            return self.scratch["step_gates"]
        shape, dtype = self.local_layout["step_gates"]
        step_gates = torch.empty(shape, dtype=dtype, device=token_limits.device)
        local = {
            "limits": token_limits,
            "valid": valid,
            "tokens": tokens,
            "confidence": confidence,
            "step_gates": step_gates,
        }
        self._launch_op(self.step_gate_kernel, local)
        return step_gates

    def _launch_op(self, operation, local, *, grid_override=None, arg_overrides=None):
        args = list(operation.args)
        for index, slot_ref in operation.local_slots:
            if isinstance(slot_ref, tuple):
                name, step_idx = slot_ref
                args[index] = local[name][step_idx]
            else:
                args[index] = local[slot_ref]
        if arg_overrides:
            for index, value in arg_overrides.items():
                args[index] = value
        grid = operation.grid if grid_override is None else grid_override
        launch_triton(operation.kernel, operation.compiled, tuple(args), grid, **operation.options)

    def run(
        self,
        logits,
        candidates,
        *,
        pending=None,
        seeds=None,
        offsets=None,
        probabilities=None,
        valid=None,
        tokens=None,
        tile_masses=None,
        norm_stats=None,
        token_limits=None,
        confidence=None,
        raw_lse=None,
        staged=None,
        sample_indices=None,
        sample_limits=None,
        step_gates=None,
        row_offsets=None,
    ):
        return self._run_steps(
            self.steps,
            logits,
            candidates,
            pending=pending,
            seeds=seeds,
            offsets=offsets,
            probabilities=probabilities,
            valid=valid,
            tokens=tokens,
            tile_masses=tile_masses,
            norm_stats=norm_stats,
            token_limits=token_limits,
            confidence=confidence,
            raw_lse=raw_lse,
            staged=staged,
            sample_indices=sample_indices,
            sample_limits=sample_limits,
            step_gates=step_gates,
            row_offsets=row_offsets,
            start_step=0,
            is_single_step=False,
        )

    def run_step(
        self,
        step,
        logits,
        candidates,
        *,
        pending=None,
        seeds=None,
        offsets=None,
        probabilities=None,
        valid=None,
        tokens=None,
        tile_masses=None,
        norm_stats=None,
        token_limits=None,
        confidence=None,
        raw_lse=None,
        staged=None,
        sample_indices=None,
        sample_limits=None,
        step_gates=None,
    ):
        """Draw one prepared position after its recurrent correction becomes available."""
        if not self.sample or not 0 <= step < self.active_steps:
            raise ValueError("a proposal step must select one prepared sampling position")
        if self.batched_finish and self.stage_rows and staged is None:
            raise ValueError("run_step with staged batched Markov proposals requires caller-owned staged buffer")
        return self._run_steps(
            self.steps[step : step + 1],
            logits,
            candidates,
            pending=pending,
            seeds=seeds,
            offsets=offsets,
            probabilities=probabilities,
            valid=valid,
            tokens=tokens,
            tile_masses=tile_masses,
            norm_stats=norm_stats,
            token_limits=token_limits,
            confidence=confidence,
            raw_lse=raw_lse,
            staged=staged,
            sample_indices=sample_indices,
            sample_limits=sample_limits,
            step_gates=step_gates,
            row_offsets=None,
            start_step=step,
            is_single_step=True,
        )

    def _run_steps(
        self,
        steps,
        logits,
        candidates,
        *,
        pending,
        seeds,
        offsets,
        probabilities,
        valid,
        tokens,
        tile_masses=None,
        norm_stats=None,
        token_limits=None,
        confidence=None,
        raw_lse=None,
        staged=None,
        sample_indices=None,
        sample_limits=None,
        step_gates=None,
        row_offsets=None,
        start_step=0,
        is_single_step=False,
    ):
        if (token_limits is not None) != self.has_token_limits:
            raise ValueError("vocabulary distribution token limits must match the prepared mask contract")
        if self.has_masses and tile_masses is None:
            raise ValueError("vocabulary distribution requires caller-owned tile_masses when prepared with masses")
        if self.deferred_normalize and norm_stats is None:
            raise ValueError("vocabulary distribution requires caller-owned norm_stats when prepared deferred")
        if self.has_confidence and confidence is None:
            raise ValueError("vocabulary distribution requires caller-owned confidence when prepared with confidence")
        if (sample_indices is not None) != self.has_indices or (sample_limits is not None) != self.has_indices:
            raise ValueError("vocabulary distribution sample indices must match the prepared compact contract")
        if self.has_indices:
            _tensor(sample_indices, (self.batch * self.width,), torch.int64, logits.device, "sample indices")
            _tensor(sample_limits, (self.batch,), torch.int32, logits.device, "sample limits")
        if (raw_lse is not None) != self.has_raw_lse:
            raise ValueError("raw LSE output must match the prepared vocabulary distribution")
        if raw_lse is not None:
            if not logits.is_contiguous():
                raise ValueError("raw logprobs require contiguous target logits")
            _tensor(raw_lse, (self.batch, self.width), torch.float32, logits.device, "raw logprob LSE")
        if (row_offsets is not None) != self.has_row_offsets:
            raise ValueError("vocabulary distribution row_offsets must match the prepared contract")
        if step_gates is not None and not self.step_gated:
            raise ValueError("proposal step gates require a step-gated proposal distribution")
        if self._grammar_wait is not None:
            self._grammar_wait(logits)
        skip = {
            "logits",
            "candidates",
            "pending",
            "seeds",
            "offsets",
            "limits",
            "tile_masses",
            "norm_stats",
            "confidence",
            "raw_lse",
            "sample_indices",
            "sample_limits",
            "row_offsets",
        }
        if step_gates is not None:
            skip.add("step_gates")
        if staged is not None:
            skip.add("staged")
        local = {
            name: torch.empty(shape, dtype=dtype, device=logits.device)
            for name, (shape, dtype) in self.local_layout.items()
            if name not in skip
        }
        local.update(
            logits=logits,
            candidates=candidates,
            pending=pending,
            seeds=seeds,
            offsets=offsets,
            limits=token_limits,
            raw_lse=raw_lse,
            sample_indices=sample_indices,
            sample_limits=sample_limits,
            row_offsets=row_offsets,
        )
        for name, value in (
            ("probabilities", probabilities),
            ("valid", valid),
            ("tokens", tokens),
            ("tile_masses", tile_masses),
            ("norm_stats", norm_stats),
            ("confidence", confidence),
            ("staged", staged),
        ):
            if value is not None:
                local[name] = value
        if self.filter_gather is not None:
            return self._filtered_target(local), local["valid"], None
        if self.step_gate_kernel is not None:
            if step_gates is not None:
                _tensor(
                    step_gates,
                    self.local_layout["step_gates"][0],
                    torch.int32,
                    logits.device,
                    "proposal step gates",
                )
                local["step_gates"] = step_gates
            else:
                self._launch_op(self.step_gate_kernel, local)
            gates_tensor = local["step_gates"]
            for offset in range(len(steps)):
                idx = start_step + offset
                local[f"step_gate_{idx}"] = gates_tensor[idx, :1]
        for offset, (score, summary, normalize, *pre_ops) in enumerate(steps):
            step_idx = start_step + offset
            step_gate = local[f"step_gate_{step_idx}"] if self.step_gated else None
            for operation in (*pre_ops, score, summary):
                if operation is not None:
                    self._launch_op(operation, local)
            if self.batched_finish:
                self.gather(local["summary"], output=local["gathered"][step_idx], gate=step_gate)
            else:
                local["gathered"] = self.gather(local["summary"], gate=step_gate)
            if normalize is not None and not (
                is_single_step and self.batched_finish and not self.deferred_normalize and not self.stage_rows
            ):
                self._launch_op(normalize, local)
        if self.batched_normalize is not None:
            if is_single_step:
                self._launch_op(
                    self.batched_normalize,
                    local,
                    grid_override=(self.batched_normalize.grid[0], self.batch, 1),
                    arg_overrides={len(self.batched_normalize.args) - 1: start_step},
                )
            else:
                self._launch_op(self.batched_normalize, local)
        return local["probabilities"], local["valid"], local.get("tokens")

    def __call__(self):
        if self.steps is None:
            raise RuntimeError("vocabulary distributions require preparation")
        if self._grammar_wait is not None:
            self._grammar_wait(self.logits)
        if self.filter_gather is not None:
            return self._filtered_target(None)
        if self.step_gate_kernel is not None:
            self.step_gate_kernel()
        for step_idx, (score, summary, normalize, *pre_ops) in enumerate(self.steps):
            step_gate = self._step_gate_views[step_idx] if self.step_gated else None
            for operation in pre_ops:
                operation()
            score()
            if summary is not None:
                summary()
            if self.batched_finish:
                self.gather(self.scratch["summary"], output=self._gathered_views[step_idx], gate=step_gate)
            else:
                self.gather(self.scratch["summary"], gate=step_gate)
            if normalize is not None:
                normalize()
        if self.batched_normalize is not None:
            self.batched_normalize()
        return self.probabilities


class PreparedVocabularyBlockVerification:
    """Speculative block acceptance with local FP32 proposal and target probabilities.

    For target probabilities p_i and the actual conditional proposals q_i, the
    block recurrence starts with r_0=1 and updates
    r_(i+1)=min(r_i*p_i(x_i)/q_i(x_i),1). Correction i has unnormalized mass
    d_i(x)=max(r_i*p_i(x)-q_i(x),0). The decision after draft i uses
    h_i=sum(d_(i+1))/(sum(d_(i+1))+1-r_(i+1)) when another draft follows,
    and h_i=r_(i+1) otherwise. The last successful decision selects the emitted
    prefix; its correction is sampled from d_i, or from p at the bonus position.
    The last successful decision determines the prefix; stopping at its first failed decision would
    implement a different algorithm. Log-domain recurrence preserves zero
    prefixes without overflow in a later p/q ratio.

    Normalized p and q remain on their vocabulary owner. Selected-token
    probabilities and residual winners cross ranks in fixed-size summaries.
    Scalar acceptance and token-wise residual draws use the request's target
    seed domain and complete 64-bit offsets; no batch coordinate enters RNG.
    The seeded trace differs from FlashInfer's serial-chain CDF sampling.
    """

    def __init__(
        self,
        draft_probs,
        drafts,
        target_probs,
        requests,
        slots,
        generations,
        live_rows,
        *,
        start,
        runtime,
        session,
        coordinator,
        name,
        rng,
        draft_valid,
        target_valid,
        token_limits=None,
        output=None,
        workspace=None,
        draft_tile_masses=None,
        target_tile_masses=None,
        draft_norm_stats=None,
        target_norm_stats=None,
        sample_indices=None,
        sample_limits=None,
        point_mass_proposal=False,
        correction_block: int = DEFAULT_VERIFY_CORRECTION_BLOCK,
        fused_summary: bool = False,
    ):
        self.point_mass_proposal = bool(point_mass_proposal)
        self.deferred_norm = target_norm_stats is not None
        if self.deferred_norm and (draft_tile_masses is not None or target_tile_masses is not None):
            raise ValueError("block verification accepts either tile_masses or norm_stats, not both")
        if not self.deferred_norm and draft_norm_stats is not None:
            raise ValueError("deferred block verification requires both target_norm_stats and draft_norm_stats")
        if type(correction_block) is not int or correction_block not in ALLOWED_VERIFY_CORRECTION_BLOCKS:
            raise ValueError(
                f"correction_block must be one of {ALLOWED_VERIFY_CORRECTION_BLOCKS}, got {correction_block!r}"
            )
        if type(fused_summary) is not bool:
            raise TypeError("fused_summary must be a boolean")
        has_indices = sample_indices is not None
        if has_indices:
            if target_probs.ndim != 2 or target_valid.ndim != 2:
                raise ValueError("indexed block verification requires 2D [tokens,local] target_probs and 2D target_valid")
            if token_limits is None or sample_limits is None:
                raise ValueError("indexed block verification requires token_limits and sample_limits")
            if not self.deferred_norm and (
                target_tile_masses is None or (not self.point_mass_proposal and draft_tile_masses is None)
            ):
                raise ValueError("indexed block verification requires precomputed tile masses or norm_stats")
            b, w = target_valid.shape
            local = target_probs.shape[1]
            target_prob_shape = tuple(target_probs.shape)
        else:
            b, w, local = target_probs.shape
            target_prob_shape = (b, w, local)
        _geometry(b, w)
        device = target_probs.device
        world = 1 if runtime is None else runtime.world_size
        if (
            type(start) is not int
            or start < 0
            or start % local
            or start + local > local * world
            or not local * (world - 1) < requests.vocab_size <= local * world
        ):
            raise ValueError("block verification requires equal contiguous vocabulary partitions")
        checks = [
            (target_probs, target_prob_shape, torch.float32, "target probabilities"),
            (drafts, (b, w - 1), torch.int64, "draft tokens"),
            (draft_valid, (b, w - 1), torch.bool, "draft validity"),
            (target_valid, (b, w), torch.bool, "target validity"),
            (rng.generation, (requests.capacity,), torch.int64, "RNG generation"),
            (rng.target_offset, (requests.capacity,), torch.int64, "RNG offset"),
        ]
        if not self.point_mass_proposal:
            checks.insert(0, (draft_probs, (b, w - 1, local), torch.float32, "proposal probabilities"))
        for value, shape, dtype, label in checks:
            _tensor(value, shape, dtype, device, label)
        _metadata(requests, slots, generations, live_rows, b, device)
        if token_limits is not None:
            _tensor(token_limits, (b,), torch.int32, device, "token limits")
        if has_indices:
            _tensor(sample_indices, (b * w,), torch.int64, device, "sample indices")
            _tensor(sample_limits, (b,), torch.int32, device, "sample limits")
        self.sample_indices, self.sample_limits, self.has_indices = sample_indices, sample_limits, has_indices
        blocks = triton.cdiv(local, 256)
        self.draft_norm_stats = draft_norm_stats
        self.target_norm_stats = target_norm_stats
        if self.deferred_norm:
            _tensor(target_norm_stats, (b, w, NORM_STATS_WORDS), torch.float32, device, "target norm stats")
            if not self.point_mass_proposal:
                if draft_norm_stats is None:
                    raise ValueError("deferred block verification requires draft_norm_stats")
                _tensor(draft_norm_stats, (b, w - 1, NORM_STATS_WORDS), torch.float32, device, "proposal norm stats")
            self.p, self.q, self.drafts = target_probs, (None if self.point_mass_proposal else draft_probs), drafts
            self.draft_tile_masses = self.target_tile_masses = None
            self.precomputed_masses = True
        elif self.point_mass_proposal:
            if target_tile_masses is None:
                raise ValueError("point-mass block verification requires precomputed target tile masses")
            _tensor(target_tile_masses, (b, w, blocks), torch.float32, device, "target tile masses")
            self.p, self.q, self.drafts = target_probs, None, drafts
            self.draft_tile_masses, self.target_tile_masses = None, target_tile_masses
            self.precomputed_masses = True
        else:
            if (draft_tile_masses is None) != (target_tile_masses is None):
                raise ValueError("precomputed tile masses require both draft and target tensors")
            if draft_tile_masses is not None:
                _tensor(draft_tile_masses, (b, w - 1, blocks), torch.float32, device, "proposal tile masses")
                _tensor(target_tile_masses, (b, w, blocks), torch.float32, device, "target tile masses")
            self.p, self.q, self.drafts = target_probs, draft_probs, drafts
            self.draft_tile_masses, self.target_tile_masses = draft_tile_masses, target_tile_masses
            self.precomputed_masses = draft_tile_masses is not None
        self.state, self.slots, self.generations, self.live_rows, self.rng = (
            requests,
            slots,
            generations,
            live_rows,
            rng,
        )
        self.draft_valid, self.target_valid, self.limits = draft_valid, target_valid, token_limits
        self.has_token_limits = token_limits is not None
        self.batch, self.width, self.local, self.start, self.world = b, w, local, start, world
        # Rank-local vocabulary placement is a binding, so TP peers reuse the
        # same compiled computation while retaining their own global token IDs.
        self.vocabulary_offset = persistent_copy(torch.tensor([start], dtype=torch.int32, device=device))
        self.output = SpeculativeAcceptance.allocate(b, w, device) if output is None else output
        self.output.validate(b, w, device)
        self.draw_reservation = 4 * ((w + 1 + 3) // 4)
        self.summary_words = verification_summary_words(w)
        self.corr_block = int(correction_block) if self.deferred_norm else 256
        self.corr_blocks = triton.cdiv(local, self.corr_block)
        self.corr_pos_pad = min(w, 2)
        self.corr_pos_groups = triton.cdiv(w, self.corr_pos_pad)
        self.fused_summary = bool(fused_summary) and self.deferred_norm
        self.arrival_counts = (
            persistent_zeros((b * self.corr_pos_groups,), torch.int32, device)
            if self.fused_summary
            else None
        )
        partials_blocks = self.corr_blocks if self.deferred_norm else blocks
        self.scratch = bind_scratch(
            dict(
                partials=((b, w, 3, partials_blocks), torch.float32),
                selected_summary=((b, self.summary_words), torch.float32),
                selected=((b, world * self.summary_words), torch.float32),
                residual_summary=((b * w, self.summary_words), torch.float32),
                residual=((b * w, world * self.summary_words), torch.float32),
            ),
            device=device,
            workspace=workspace,
        )
        self.selected_gather = PreparedAllGather(
            self.scratch["selected_summary"],
            self.scratch["selected"],
            runtime=runtime,
            session=session,
            coordinator=coordinator,
            name=name + ".selected",
        )
        self.residual_gather = PreparedAllGather(
            self.scratch["residual_summary"],
            self.scratch["residual"],
            runtime=runtime,
            session=session,
            coordinator=coordinator,
            name=name + ".residual",
        )
        self.kernels = None

    def prepare(self):
        from ignition.components.sampling import RUNNING

        b, w, local, state, s, out = self.batch, self.width, self.local, self.state, self.scratch, self.output
        blocks = triton.cdiv(local, 256)
        partials = (
            None
            if self.precomputed_masses
            else prepare_triton(
                _distribution_masses,
                (self.p, self.q, s["partials"], self.limits),
                (blocks, b * w, 1),
                LOCAL=local,
                WIDTH=w,
                BLOCKS=blocks,
                BLOCK=256,
                HAS_LIMITS=self.has_token_limits,
                num_warps=4,
            )
        )
        if self.deferred_norm:
            selected = prepare_triton(
                _selected_records_deferred,
                (
                    self.vocabulary_offset,
                    self.p,
                    self.p if self.point_mass_proposal else self.q,
                    self.drafts,
                    self.target_norm_stats,
                    self.target_norm_stats if self.point_mass_proposal else self.draft_norm_stats,
                    self.target_valid,
                    self.draft_valid,
                    state.parameters,
                    self.slots,
                    s["selected_summary"],
                    self.limits,
                    self.sample_indices,
                    self.sample_limits,
                ),
                (b, 1, 1),
                CAPACITY=state.capacity,
                LOCAL=local,
                WIDTH=w,
                WORDS=self.summary_words,
                PARAMETERS=state.parameters.shape[1],
                HAS_LIMITS=self.has_token_limits,
                HAS_INDICES=self.has_indices,
                POINT_MASS_PROPOSAL=self.point_mass_proposal,
                num_warps=1,
                enable_fp_fusion=False,
            )
        else:
            selected = prepare_triton(
                _selected_records,
                (
                    self.vocabulary_offset,
                    self.p,
                    self.p if self.point_mass_proposal else self.q,
                    self.drafts,
                    s["partials"],
                    self.target_tile_masses,
                    self.target_tile_masses if self.point_mass_proposal else self.draft_tile_masses,
                    s["selected_summary"],
                    self.limits,
                    self.sample_indices,
                    self.sample_limits,
                ),
                (b, 1, 1),
                LOCAL=local,
                WIDTH=w,
                BLOCKS=blocks,
                PAD=triton.next_power_of_2(blocks),
                WORDS=self.summary_words,
                PRECOMPUTED_MASSES=self.precomputed_masses,
                HAS_LIMITS=self.has_token_limits,
                HAS_INDICES=self.has_indices,
                POINT_MASS_PROPOSAL=self.point_mass_proposal,
                num_warps=4,
            )
        # Two positions share prefix work while retaining enough independent
        # vocabulary tiles to occupy the GPU for a single request.
        positions = min(w, 2)
        if self.deferred_norm:
            corr_blocks = self.corr_blocks
            corr_pos_pad = self.corr_pos_pad
            corr_warps = 8 if self.corr_block >= 1024 else 4
            residual = prepare_triton(
                _correction_tiles_deferred,
                (
                    self.vocabulary_offset,
                    self.p,
                    self.drafts if self.point_mass_proposal else self.q,
                    self.target_norm_stats,
                    self.target_norm_stats if self.point_mass_proposal else self.draft_norm_stats,
                    self.target_valid,
                    self.draft_valid,
                    state.parameters,
                    s["selected"],
                    s["partials"],
                    self.limits,
                    state.seed,
                    self.rng.generation,
                    self.rng.target_offset,
                    self.slots,
                    self.generations,
                    self.sample_indices,
                    self.sample_limits,
                    self.live_rows,
                    s["residual_summary"],
                    self.arrival_counts,
                ),
                (corr_blocks, b, self.corr_pos_groups),
                CAPACITY=state.capacity,
                LOCAL=local,
                VOCAB=state.vocab_size,
                WIDTH=w,
                POS_PAD=corr_pos_pad,
                WORLD=self.world,
                RANK_PAD=triton.next_power_of_2(self.world),
                BLOCKS=corr_blocks,
                BLOCK=self.corr_block,
                HAS_LIMITS=self.limits is not None,
                WORDS=self.summary_words,
                PARAMETERS=state.parameters.shape[1],
                HAS_INDICES=self.has_indices,
                POINT_MASS_PROPOSAL=self.point_mass_proposal,
                BATCH=b,
                HAS_LIVE_ROWS=True,
                FUSE_SUMMARY=self.fused_summary,
                SUMMARY_PAD=triton.next_power_of_2(corr_blocks),
                num_warps=corr_warps,
                enable_fp_fusion=False,
            )
        else:
            residual = prepare_triton(
                _correction_tiles,
                (
                    self.vocabulary_offset,
                    self.p,
                    self.drafts if self.point_mass_proposal else self.q,
                    s["selected"],
                    s["partials"],
                    self.limits,
                    state.seed,
                    self.rng.generation,
                    self.rng.target_offset,
                    self.slots,
                    self.generations,
                    self.sample_indices,
                    self.sample_limits,
                ),
                (blocks, b, triton.cdiv(w, positions)),
                CAPACITY=state.capacity,
                LOCAL=local,
                VOCAB=state.vocab_size,
                WIDTH=w,
                POS_PAD=positions,
                WORLD=self.world,
                RANK_PAD=triton.next_power_of_2(self.world),
                BLOCKS=blocks,
                BLOCK=256,
                HAS_LIMITS=self.limits is not None,
                WORDS=self.summary_words,
                HAS_INDICES=self.has_indices,
                POINT_MASS_PROPOSAL=self.point_mass_proposal,
                num_warps=4,
                enable_fp_fusion=False,
            )
        summary = (
            None
            if self.fused_summary
            else prepare_triton(
                _correction_records,
                (s["partials"], s["residual_summary"]),
                (b * w, 1, 1),
                BLOCKS=self.corr_blocks if self.deferred_norm else blocks,
                PAD=triton.next_power_of_2(self.corr_blocks if self.deferred_norm else blocks),
                WORDS=self.summary_words,
                num_warps=4,
            )
        )
        finish = prepare_triton(
            _complete_block,
            (
                s["selected"],
                s["residual"],
                self.drafts,
                self.draft_valid,
                self.target_valid,
                self.limits,
                self.slots,
                self.generations,
                self.live_rows,
                state.generation,
                state.status,
                state.seed,
                self.rng.generation,
                self.rng.target_offset,
                out.token_ids,
                out.proposed_count,
                out.accepted_drafts,
                out.offered_drafts,
                out.valid,
                out.rng_increment,
                out.survival,
            ),
            (b, 1, 1),
            WIDTH=w,
            WORLD=self.world,
            RANK_PAD=triton.next_power_of_2(self.world),
            CAPACITY=state.capacity,
            BATCH=b,
            VOCAB=state.vocab_size,
            RUNNING=RUNNING,
            RESERVATION=self.draw_reservation,
            HAS_LIMITS=self.limits is not None,
            WORDS=self.summary_words,
            SURVIVAL=out.survival.shape[1],
            POSITIONS=triton.next_power_of_2(max(w, out.survival.shape[1])),
            num_warps=4,
            enable_fp_fusion=False,
        )
        self.kernels = partials, selected, residual, summary, finish

    def functional(self, *, session):
        if self.kernels is None:
            raise RuntimeError("vocabulary verification requires preparation before functional conversion")
        values = dict(
            self.scratch,
            p=self.p,
            drafts=self.drafts,
            draft_valid=self.draft_valid,
            target_valid=self.target_valid,
        )
        if not self.point_mass_proposal:
            values["q"] = self.q
        if self.has_token_limits:
            values["limits"] = self.limits
        if self.deferred_norm:
            if not self.point_mass_proposal:
                values["draft_norm_stats"] = self.draft_norm_stats
            values["target_norm_stats"] = self.target_norm_stats
        elif self.precomputed_masses:
            if not self.point_mass_proposal:
                values["draft_tile_masses"] = self.draft_tile_masses
            values["target_tile_masses"] = self.target_tile_masses
        if self.has_indices:
            values["sample_indices"] = self.sample_indices
            values["sample_limits"] = self.sample_limits
        values.update({"output." + name: getattr(self.output, name) for name in self.output.__dataclass_fields__})
        self.local_layout = {name: (tuple(value.shape), value.dtype) for name, value in values.items()}
        names = {id(value): name for name, value in values.items()}
        for operation in self.kernels:
            if operation is None:
                continue
            operation.local_slots = tuple(
                (index, names[id(value)]) for index, value in enumerate(operation.args) if id(value) in names
            )
            operation.args = tuple(None if id(value) in names else value for value in operation.args)
        self.selected_gather.functional(session=session)
        self.residual_gather.functional(session=session)
        self.p = self.q = self.drafts = self.draft_valid = self.target_valid = self.output = self.scratch = self.limits = None
        self.draft_tile_masses = self.target_tile_masses = self.draft_norm_stats = self.target_norm_stats = None
        self.sample_indices = self.sample_limits = None
        return self

    def run(
        self,
        draft_probs,
        drafts,
        target_probs,
        draft_valid,
        target_valid,
        *,
        token_limits=None,
        draft_tile_masses=None,
        target_tile_masses=None,
        draft_norm_stats=None,
        target_norm_stats=None,
        sample_indices=None,
        sample_limits=None,
    ):
        if (token_limits is not None) != self.has_token_limits:
            raise ValueError("vocabulary verification token limits must match the prepared mask contract")
        if self.deferred_norm:
            if target_norm_stats is None or (not self.point_mass_proposal and draft_norm_stats is None):
                raise ValueError("deferred vocabulary verification requires norm_stats")
        elif self.point_mass_proposal:
            if target_tile_masses is None:
                raise ValueError("point-mass vocabulary verification requires target tile masses")
        elif (draft_tile_masses is not None) != self.precomputed_masses or (
            target_tile_masses is not None
        ) != self.precomputed_masses:
            raise ValueError("vocabulary verification tile masses must match the prepared contract")
        if (sample_indices is not None) != self.has_indices or (sample_limits is not None) != self.has_indices:
            raise ValueError("vocabulary verification sample indices must match the prepared compact contract")
        if token_limits is not None:
            _tensor(token_limits, (self.batch,), torch.int32, target_probs.device, "token limits")
        if self.has_indices:
            _tensor(sample_indices, (self.batch * self.width,), torch.int64, target_probs.device, "sample indices")
            _tensor(sample_limits, (self.batch,), torch.int32, target_probs.device, "sample limits")
        out = SpeculativeAcceptance.allocate_empty(self.batch, self.width, target_probs.device)
        local = {
            name: torch.empty(shape, dtype=dtype, device=target_probs.device)
            for name, (shape, dtype) in self.local_layout.items()
            if name
            not in (
                "p",
                "q",
                "drafts",
                "draft_valid",
                "target_valid",
                "limits",
                "draft_tile_masses",
                "target_tile_masses",
                "draft_norm_stats",
                "target_norm_stats",
                "sample_indices",
                "sample_limits",
            )
            and not name.startswith("output.")
        }
        local.update(
            p=target_probs,
            q=draft_probs,
            drafts=drafts,
            draft_valid=draft_valid,
            target_valid=target_valid,
            limits=token_limits,
            draft_tile_masses=draft_tile_masses,
            target_tile_masses=target_tile_masses,
            draft_norm_stats=draft_norm_stats,
            target_norm_stats=target_norm_stats,
            sample_indices=sample_indices,
            sample_limits=sample_limits,
        )
        local.update({"output." + name: getattr(out, name) for name in out.__dataclass_fields__})
        partials, selected, residual, summary, finish = self.kernels
        for operation in (partials, selected, residual, summary, finish):
            if operation is None:
                continue
            if operation is residual:
                local["selected"] = self.selected_gather(local["selected_summary"])
            if operation is finish:
                local["residual"] = self.residual_gather(local["residual_summary"])
            args = list(operation.args)
            for index, name in operation.local_slots:
                args[index] = local[name]
            launch_triton(operation.kernel, operation.compiled, tuple(args), operation.grid, **operation.options)
        return out

    def __call__(self):
        if self.kernels is None:
            raise RuntimeError("vocabulary block verification requires preparation")
        partials, selected, residual, summary, finish = self.kernels
        if partials is not None:
            partials()
        selected()
        self.selected_gather(self.scratch["selected_summary"])
        residual()
        if summary is not None:
            summary()
        self.residual_gather(self.scratch["residual_summary"])
        finish()
        return self.output
