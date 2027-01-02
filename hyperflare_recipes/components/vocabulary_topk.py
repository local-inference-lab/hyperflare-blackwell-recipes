# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Vocabulary-sharded top-k target distributions and sparse chain verification.

Target logits stay sharded across tensor-parallel ranks. Each rank scans its
local vocabulary shard in one streaming pass, extracts up to ``max_top_k``
candidates per position, gathers only those compact packets when
``world_size > 1``, and applies tie-preserving top-k, softmax, top-p, and
min-p filtering.

Chain verification evaluates draft acceptance, monotonic survival ratios, and
rejection residuals directly over the bounded sparse draft and target supports
without materializing dense full-vocabulary probability buffers.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from b12x.preparation import get_active_sm_count

from ignition.components.sampling import RUNNING
from ignition.preparation.persistent import persistent_copy
from ignition.preparation.scratch import bind_scratch
from ignition.preparation.triton import PreparedTriton, launch_triton, warmup_triton

from hyperflare_recipes.components.collectives import PreparedAllGather
from ._cuda_device import cuda_device_context, same_operand_device
from .shortlist_topk import (
    _MAX_STAGE2_CANDS,
    _U32_PAD_MAX,
    _bf16_u16_to_ord,
    _f32_u32_to_ord,
    _ord_u16_to_bf16_u16,
    _ord_u32_to_f32_u32,
    _stage2_launch_config,
)
from .speculation import (
    SpeculativeAcceptance,
    TARGET_RNG_DOMAIN,
    _geometry,
    _metadata,
    _tensor,
)

MAX_TOP_K = 64
DEFAULT_TOP_K = 32
_MAX_VOCAB = 1 << 24
_ID_MASK = tl.constexpr(0xFFFFFF)
_KEY_PAD_MAX = tl.constexpr(0x7FFFFFFFFFFFFFFF)
_TARGET_DOMAIN = tl.constexpr(TARGET_RNG_DOMAIN)
# Largest float32 strictly below 1.0 (1.0 - 2^-24).
_MAX_UNIFORM_F32 = tl.constexpr(0.9999999403953552)


def topk_packet_bf16_cols(max_top_k: int) -> int:
    """Return the 64-aligned BF16 column count carrying ``max_top_k`` FP32 score/ID pairs."""
    if type(max_top_k) is not int or not 1 <= max_top_k <= MAX_TOP_K:
        raise ValueError(f"max_top_k must be an integer in [1, {MAX_TOP_K}]")
    return ((max_top_k * 4 + 63) // 64) * 64


def bounded_vocabulary_top_k(sampling_defaults, *, capacity: int = DEFAULT_TOP_K) -> int | None:
    """Return the prepared top-k capacity when recipe sampling defaults bound top-k within capacity."""
    if type(capacity) is not int or not 1 <= capacity <= MAX_TOP_K:
        raise ValueError(f"capacity must be an integer in [1, {MAX_TOP_K}]")
    if sampling_defaults is None:
        return None
    ranges = getattr(sampling_defaults, "ranges", None) or {}
    bounds = ranges.get("top_k")
    if bounds is not None:
        low, high = bounds.min, bounds.max
    else:
        low = high = getattr(sampling_defaults, "top_k", -1)
    if low < 1 or high < 1 or high > capacity:
        return None
    return capacity


# Single-warp Stage 1 CTAs saturate ~16 CTAs/SM per resident wave. On GPUs or
# Green Context partitions below 160 active SMs, coalesce chunks down to a
# 10 CTAs/SM floor when the resulting grid fits inside one resident wave
# (<= 16 CTAs/SM), avoiding both ~40-CTA/SM serialization and partial-2nd-wave
# tails. Devices with >= 160 active SMs (SM103/SM120) retain the 1920-CTA floor.
_STAGE1_CTAS_PER_SM = 10
_STAGE1_WAVE_CTAS_PER_SM = 16
_STAGE1_MAX_TARGET_CTAS = 1920
_STAGE1_LARGE_SM_FLOOR = 160


def _resolve_stage1_active_sms(device: torch.device, session=None) -> int | None:
    if device.type == "cuda":
        with cuda_device_context(device):
            return int(get_active_sm_count(device))
    identity = getattr(session, "device_identity", None)
    sm_count = getattr(identity, "sm_count", None)
    if sm_count is not None and not isinstance(sm_count, bool) and int(sm_count) > 0:
        return int(sm_count)
    return None


def _plan_stage1(
    rows: int,
    local_vocab: int,
    top_k: int,
    *,
    active_sms: int | None = None,
) -> tuple[int, int, int, int]:
    """Choose Stage 1 tiling: ``(tile, tiles_per_chunk, num_chunks, num_warps)``."""
    if active_sms is not None and (
        isinstance(active_sms, bool) or not isinstance(active_sms, int) or active_sms <= 0
    ):
        raise ValueError(f"active_sms must be a positive integer, got {active_sms!r}")
    if local_vocab <= 512:
        return max(64, triton.next_power_of_2(local_vocab)), 1, 1, 1
    tile = 512
    tpc = 1
    while triton.cdiv(local_vocab, tile * tpc) * top_k > _MAX_STAGE2_CANDS:
        tpc *= 2
    while tpc < 64:
        next_chunks = triton.cdiv(local_vocab, tile * (tpc * 2))
        if next_chunks < 1 or rows * next_chunks < _STAGE1_MAX_TARGET_CTAS:
            break
        tpc *= 2
    if active_sms is not None and active_sms < _STAGE1_LARGE_SM_FLOOR:
        target_ctas = active_sms * _STAGE1_CTAS_PER_SM
        compact_tpc = tpc
        while compact_tpc < 64:
            next_chunks = triton.cdiv(local_vocab, tile * (compact_tpc * 2))
            if next_chunks < 1 or rows * next_chunks < target_ctas:
                break
            compact_tpc *= 2
        compact_chunks = triton.cdiv(local_vocab, tile * compact_tpc)
        if rows * compact_chunks <= active_sms * _STAGE1_WAVE_CTAS_PER_SM:
            tpc = compact_tpc
    return tile, tpc, triton.cdiv(local_vocab, tile * tpc), 1


@triton.jit
def _row_is_live(
    Slots,
    Generations,
    LiveRows,
    Generation,
    Status,
    row,
    CAPACITY: tl.constexpr,
    BATCH: tl.constexpr,
    BATCH_PAD: tl.constexpr,
    RUNNING_STATE: tl.constexpr,
):
    """Return ``(live, safe_slot)`` matching ``speculation._live`` without batch-unrolled loops."""
    live_rows = tl.load(LiveRows)
    slot = tl.load(Slots + row).to(tl.int64)
    safe = tl.minimum(tl.maximum(slot, 0), CAPACITY - 1)
    selected = (
        (row < live_rows)
        & (live_rows >= 0)
        & (live_rows <= BATCH)
        & (slot >= 0)
        & (slot < CAPACITY)
        & (tl.load(Generation + safe) == tl.load(Generations + row))
    )
    b_offs = tl.arange(0, BATCH_PAD)
    b_mask = b_offs < BATCH
    other_slots = tl.load(Slots + b_offs, mask=b_mask, other=-1).to(tl.int64)
    other_safe = tl.minimum(tl.maximum(other_slots, 0), CAPACITY - 1)
    other_gens = tl.load(Generations + b_offs, mask=b_mask, other=0)
    other_state_gens = tl.load(Generation + other_safe, mask=b_mask, other=-1)
    other_selected = (
        b_mask
        & (b_offs < live_rows)
        & (live_rows >= 0)
        & (live_rows <= BATCH)
        & (other_slots >= 0)
        & (other_slots < CAPACITY)
        & (other_state_gens == other_gens)
    )
    sharing = tl.sum((other_selected & (other_slots == slot)).to(tl.int32), axis=0)
    live = selected & (sharing <= 1) & (tl.load(Status + safe) == RUNNING_STATE)
    return live, safe


@triton.jit(do_not_specialize=["logit_stride", "candidate_stride"])
def _topk_target_stage1(
    Logits,
    VocabOffset,
    Histogram,
    Candidates,
    Slots,
    Params,
    GrammarMask,
    GrammarEnabled,
    RowOffsets,
    RowMaskIndex,
    CompactMasks,
    TokenLimits,
    SampleIndices,
    OutKeys,
    logit_stride,
    hist_stride,
    mask_row_stride,
    mask_col_stride,
    candidate_stride,
    CAPACITY: tl.constexpr,
    WIDTH: tl.constexpr,
    LOCAL_VOCAB: tl.constexpr,
    VOCAB_SIZE: tl.constexpr,
    PREFIX_OFFSET: tl.constexpr,
    MAX_PREFIX: tl.constexpr,
    HAS_3D_GRAMMAR: tl.constexpr,
    HAS_ASYNC_GRAMMAR: tl.constexpr,
    HAS_ROW_OFFSETS: tl.constexpr,
    MAX_PACKED_ROWS: tl.constexpr,
    ASYNC_MASK_WORDS: tl.constexpr,
    HAS_TOKEN_LIMITS: tl.constexpr,
    HAS_SAMPLE_INDICES: tl.constexpr,
    LOGIT_ROWS: tl.constexpr,
    PADDED: tl.constexpr,
    IS_BF16: tl.constexpr,
    K_MAX: tl.constexpr,
    K_PAD: tl.constexpr,
    TILE: tl.constexpr,
    TILES_PER_CHUNK: tl.constexpr,
    NUM_CHUNKS: tl.constexpr,
):
    """Score one chunk of a local vocabulary shard and emit packed top-K keys.

    Each valid entry packs ``(ord_u32(score) << 24) | (0xFFFFFF - global_id)``
    into a nonnegative signed ``int64`` key (``+-NaN > +inf > finite > -inf``,
    ``-0.0 == +0.0``, lower ``global_id`` breaks ties); unused lanes hold ``-1``.

    On neutral-penalty, unmasked BF16 rows with ``1e-30 <= temp_divisor <= 65536``,
    FP32 ``div_rn(bf16, temp_divisor)`` is strictly order-preserving on every finite
    BF16 value, so the scan tracks chunk-local ``uint32`` keys and applies
    ``div_rn`` only to the winning ``K_MAX`` candidates.
    """
    pid0 = tl.program_id(0)
    chunk = tl.program_id(1)
    row = pid0 // WIDTH
    col = pid0 % WIDTH
    k_offs = tl.arange(0, K_PAD)
    out_base = (pid0.to(tl.int64) * NUM_CHUNKS + chunk) * K_MAX

    if HAS_TOKEN_LIMITS:
        if col >= tl.load(TokenLimits + row):
            tl.store(OutKeys + out_base + k_offs, tl.full((K_PAD,), -1, dtype=tl.int64), mask=k_offs < K_MAX)
            return
    if HAS_SAMPLE_INDICES:
        raw_idx = tl.load(SampleIndices + pid0).to(tl.int64)
        if (raw_idx < 0) | (raw_idx >= LOGIT_ROWS):
            tl.store(OutKeys + out_base + k_offs, tl.full((K_PAD,), -1, dtype=tl.int64), mask=k_offs < K_MAX)
            return
        logit_row = raw_idx
    else:
        logit_row = pid0.to(tl.int64)

    vocab_off = tl.load(VocabOffset).to(tl.int32)
    safe = tl.minimum(tl.maximum(tl.load(Slots + row).to(tl.int64), 0), CAPACITY - 1)
    prefix = col + PREFIX_OFFSET

    temperature = tl.load(Params + safe * 6)
    repetition = tl.load(Params + safe * 6 + 3)
    presence = tl.load(Params + safe * 6 + 4)
    frequency = tl.load(Params + safe * 6 + 5)
    # Signed -0.0 presence/frequency penalties are non-neutral so signed-zero behavior stays exact.
    neutral = (
        (repetition == 1.0)
        & (presence.to(tl.int32, bitcast=True) == 0)
        & (frequency.to(tl.int32, bitcast=True) == 0)
    )
    temp_divisor = tl.where(temperature > 0.0, temperature, 1.0)
    if HAS_ASYNC_GRAMMAR:
        packed_row = (
            tl.load(RowOffsets + row).to(tl.int64) if HAS_ROW_OFFSETS else (row.to(tl.int64) * WIDTH)
        ) + col.to(tl.int64)
        row_mask_idx = tl.load(
            RowMaskIndex + packed_row,
            (packed_row >= 0) & (packed_row < MAX_PACKED_ROWS),
            other=-1,
        ).to(tl.int64)
        use_async_mask = row_mask_idx >= 0
    else:
        row_mask_idx = tl.full((), -1, dtype=tl.int64)
        use_async_mask = False
    sync_grammar = tl.load(GrammarEnabled + safe) != 0
    grammar_enabled = sync_grammar | use_async_mask

    offs = tl.arange(0, TILE)
    chunk_base = chunk * (TILES_PER_CHUNK * TILE)
    logit_base = logit_row * logit_stride

    if IS_BF16 and (TILES_PER_CHUNK * TILE <= 65536):
        fast_bf16 = neutral & (~grammar_enabled) & (temp_divisor >= 1e-30) & (temp_divisor <= 65536.0)
        if fast_bf16:
            top_u32 = tl.where(
                k_offs < K_MAX,
                tl.zeros((K_PAD,), dtype=tl.uint32),
                tl.full((K_PAD,), _U32_PAD_MAX, dtype=tl.uint32),
            )
            min_u32 = tl.full((), 0, dtype=tl.uint32)
            min_ord = tl.full((), 0, dtype=tl.uint32)
            for t in range(TILES_PER_CHUNK):
                in_chunk = t * TILE + offs
                cols = chunk_base + in_chunk
                gid = vocab_off + cols
                inside = ((cols < LOCAL_VOCAB) & (gid < VOCAB_SIZE)) if PADDED else (cols < LOCAL_VOCAB)
                raw_u16 = tl.load(
                    Logits + logit_base + cols, mask=inside, other=0, eviction_policy="evict_first",
                ).to(tl.uint16, bitcast=True)
                ord_u32 = tl.where(inside, _bf16_u16_to_ord(raw_u16).to(tl.uint32), 0)
                if t == 0:
                    packed = tl.where(inside, (ord_u32 << 16) | (0xFFFF ^ in_chunk.to(tl.uint32)), 0)
                    for k_idx in range(K_MAX):
                        best = tl.max(packed, axis=0)
                        packed = tl.where(packed == best, 0, packed)
                        top_u32 = tl.where(k_offs == k_idx, best, top_u32)
                    min_u32 = tl.min(top_u32, axis=0)
                    min_ord = min_u32 >> 16
                else:
                    # Strictly increasing chunk offsets mean ties at min_ord cannot beat min_u32.
                    if tl.max(ord_u32, axis=0) > min_ord:
                        packed = tl.where(ord_u32 > min_ord, (ord_u32 << 16) | (0xFFFF ^ in_chunk.to(tl.uint32)), 0)
                        best = tl.max(packed, axis=0)
                        while best > min_u32:
                            min_pos = tl.argmin(top_u32, axis=0)
                            top_u32 = tl.where(k_offs == min_pos, best, top_u32)
                            min_u32 = tl.min(top_u32, axis=0)
                            packed = tl.where(packed == best, 0, packed)
                            best = tl.max(packed, axis=0)
                        min_ord = min_u32 >> 16

            is_valid = (k_offs < K_MAX) & (top_u32 != 0)
            w_ord16 = ((top_u32 >> 16) & 0xFFFF).to(tl.uint16)
            w_gid = vocab_off + chunk_base + (0xFFFF ^ (top_u32 & 0xFFFF)).to(tl.int32)
            w_f32 = _ord_u16_to_bf16_u16(w_ord16).to(tl.bfloat16, bitcast=True).to(tl.float32)
            w_scaled = tl.math.div_rn(w_f32, temp_divisor)
            w_ord32 = _f32_u32_to_ord(w_scaled.to(tl.uint32, bitcast=True))
            final_keys = tl.where(is_valid, (w_ord32.to(tl.int64) << 24) | (_ID_MASK - w_gid).to(tl.int64), -1)
            tl.store(OutKeys + out_base + k_offs, final_keys, mask=k_offs < K_MAX)
            return

    # Lanes >= K_MAX hold INT64_MAX so tl.min/tl.argmin only inspect active slots 0..K_MAX-1.
    top_keys = tl.where(
        k_offs < K_MAX,
        tl.full((K_PAD,), -1, dtype=tl.int64),
        tl.full((K_PAD,), _KEY_PAD_MAX, dtype=tl.int64),
    )
    min_key = tl.full((), -1, dtype=tl.int64)

    for t in range(TILES_PER_CHUNK):
        cols = chunk_base + t * TILE + offs
        gid = vocab_off + cols
        inside = ((cols < LOCAL_VOCAB) & (gid < VOCAB_SIZE)) if PADDED else (cols < LOCAL_VOCAB)

        score = tl.load(
            Logits + logit_base + cols, mask=inside, other=0.0, eviction_policy="evict_first",
        ).to(tl.float32)
        if not neutral:
            count = tl.load(Histogram + safe * hist_stride + gid, mask=inside, other=0)
            for idx in tl.static_range(MAX_PREFIX):
                if idx < prefix:
                    cand = tl.load(Candidates + row * candidate_stride + idx)
                    count += ((gid == cand) & (cand >= 0) & (cand < VOCAB_SIZE)).to(tl.int32)
            adjusted = tl.where(score > 0.0, tl.math.div_rn(score, repetition), score * repetition)
            score = tl.where(count > 0, adjusted, score)
            score = score - (count > 0).to(tl.float32) * presence - count.to(tl.float32) * frequency
        score = tl.math.div_rn(score, temp_divisor)
        if grammar_enabled:
            if HAS_ASYNC_GRAMMAR and use_async_mask:
                word = tl.load(
                    CompactMasks + row_mask_idx * ASYNC_MASK_WORDS + gid // 32,
                    mask=inside & (row_mask_idx < MAX_PACKED_ROWS), other=0,
                )
            elif HAS_3D_GRAMMAR:
                word = tl.load(
                    GrammarMask + safe * mask_row_stride + prefix.to(tl.int64) * mask_col_stride + gid // 32,
                    mask=inside, other=0,
                )
            else:
                word = tl.load(GrammarMask + safe * mask_row_stride + gid // 32, mask=inside, other=0)
            score = tl.where(((word >> (gid % 32)) & 1) != 0, score, -float("inf"))

        ord_u32 = _f32_u32_to_ord(score.to(tl.uint32, bitcast=True))
        packed = tl.where(
            inside,
            (ord_u32.to(tl.int64) << 24) | (_ID_MASK - gid).to(tl.int64),
            tl.full((TILE,), -1, dtype=tl.int64),
        )
        if t == 0:
            for k_idx in range(K_MAX):
                best = tl.max(packed, axis=0)
                packed = tl.where(packed == best, -1, packed)
                top_keys = tl.where(k_offs == k_idx, best, top_keys)
            min_key = tl.min(top_keys, axis=0)
        else:
            best = tl.max(packed, axis=0)
            while best > min_key:
                min_pos = tl.argmin(top_keys, axis=0)
                top_keys = tl.where(k_offs == min_pos, best, top_keys)
                min_key = tl.min(top_keys, axis=0)
                packed = tl.where(packed == best, -1, packed)
                best = tl.max(packed, axis=0)

    tl.store(OutKeys + out_base + k_offs, top_keys, mask=k_offs < K_MAX)


@triton.jit
def _topk_target_stage2_pack(
    InKeys,
    OutPacket,
    TOTAL_CANDS: tl.constexpr,
    BLOCK_S2: tl.constexpr,
    K_MAX: tl.constexpr,
    K_PAD: tl.constexpr,
    WORDS_PER_RANK: tl.constexpr,
):
    """Merge Stage 1 chunk keys into a rank's sorted ``[scores(K_MAX), ids(K_MAX), zeros]`` packet."""
    pid0 = tl.program_id(0)
    offs = tl.arange(0, BLOCK_S2)
    keys = tl.load(InKeys + pid0.to(tl.int64) * TOTAL_CANDS + offs, mask=offs < TOTAL_CANDS, other=-1)
    top_keys = tl.topk(keys, K_PAD, descending=True)

    k_offs = tl.arange(0, K_PAD)
    k_mask = k_offs < K_MAX
    is_valid = top_keys >= 0
    win_ord = ((top_keys >> 24) & 0xFFFFFFFF).to(tl.uint32)
    win_gid = (_ID_MASK - (top_keys & _ID_MASK)).to(tl.int32)
    win_score = tl.where(is_valid, _ord_u32_to_f32_u32(win_ord).to(tl.float32, bitcast=True), -float("inf"))
    win_id = tl.where(is_valid, win_gid, -1)

    out_base = pid0.to(tl.int64) * WORDS_PER_RANK
    tl.store(OutPacket + out_base + k_offs, win_score.to(tl.int32, bitcast=True), mask=k_mask)
    tl.store(OutPacket + out_base + K_MAX + k_offs, win_id, mask=k_mask)
    if WORDS_PER_RANK > 2 * K_MAX:
        pad_idx = 2 * K_MAX + offs
        tl.store(OutPacket + out_base + pad_idx, tl.zeros((BLOCK_S2,), dtype=tl.int32), mask=pad_idx < WORDS_PER_RANK)


@triton.jit(do_not_specialize=["in_stride", "candidate_stride"])
def _topk_target_finish(
    InData,
    Candidates,
    Slots,
    Generations,
    LiveRows,
    Generation,
    Status,
    TopK,
    Params,
    GrammarEnabled,
    GrammarMaskCount,
    TokenLimits,
    OutIds,
    OutProbs,
    OutValid,
    in_stride,
    candidate_stride,
    GATHERED: tl.constexpr,
    TOTAL_CANDS: tl.constexpr,
    WORDS_PER_RANK: tl.constexpr,
    BLOCK_S2: tl.constexpr,
    CAPACITY: tl.constexpr,
    BATCH: tl.constexpr,
    BATCH_PAD: tl.constexpr,
    WIDTH: tl.constexpr,
    VOCAB_SIZE: tl.constexpr,
    PREFIX_OFFSET: tl.constexpr,
    MAX_PREFIX: tl.constexpr,
    HAS_3D_GRAMMAR: tl.constexpr,
    GRAMMAR_ROWS: tl.constexpr,
    HAS_TOKEN_LIMITS: tl.constexpr,
    K_MAX: tl.constexpr,
    K_PAD: tl.constexpr,
    RUNNING_STATE: tl.constexpr,
):
    """Merge Stage 1 or all-gathered candidates, validate policy, and emit sparse distributions."""
    pid0 = tl.program_id(0)
    idx = tl.arange(0, BLOCK_S2)
    in_range = idx < TOTAL_CANDS
    if GATHERED:
        rank_idx = idx // K_MAX
        slot_idx = idx % K_MAX
        rank_base = pid0.to(tl.int64) * in_stride + rank_idx * WORDS_PER_RANK
        val_u32 = tl.load(InData + rank_base + slot_idx, mask=in_range, other=0).to(tl.uint32, bitcast=True)
        gid = tl.load(InData + rank_base + K_MAX + slot_idx, mask=in_range, other=-1).to(tl.int32)
        entry_valid = in_range & (gid >= 0) & (gid < VOCAB_SIZE)
        ord_u32 = _f32_u32_to_ord(val_u32)
        keys = tl.where(
            entry_valid,
            (ord_u32.to(tl.int64) << 24) | (_ID_MASK - gid).to(tl.int64),
            tl.full((BLOCK_S2,), -1, dtype=tl.int64),
        )
    else:
        keys = tl.load(InData + pid0.to(tl.int64) * in_stride + idx, mask=in_range, other=-1)

    top_keys = tl.topk(keys, K_PAD, descending=True)

    row = pid0 // WIDTH
    col = pid0 % WIDTH
    prefix = col + PREFIX_OFFSET
    live, safe = _row_is_live(
        Slots, Generations, LiveRows, Generation, Status,
        row, CAPACITY, BATCH, BATCH_PAD, RUNNING_STATE,
    )

    prefix_valid = True
    for p_idx in tl.static_range(MAX_PREFIX):
        if p_idx < prefix:
            cand = tl.load(Candidates + row * candidate_stride + p_idx)
            prefix_valid &= (cand >= 0) & (cand < VOCAB_SIZE)

    limit_ok = (col < tl.load(TokenLimits + row)) if HAS_TOKEN_LIMITS else True
    gram_en = tl.load(GrammarEnabled + safe) != 0
    if HAS_3D_GRAMMAR:
        cnt = tl.load(GrammarMaskCount + safe)
        gram_ok = (~gram_en) | ((prefix < cnt) & (cnt <= GRAMMAR_ROWS))
    elif WIDTH > 1:
        gram_ok = (~gram_en) | (prefix == 0)
    else:
        gram_ok = True

    temperature = tl.load(Params + safe * 6)
    top_p = tl.load(Params + safe * 6 + 1)
    min_p = tl.load(Params + safe * 6 + 2)
    k_req = tl.load(TopK + safe)

    temp_valid = (temperature == temperature) & (temperature >= 0.0) & (temperature < float("inf"))
    is_greedy = temperature == 0.0
    policy_ok = is_greedy | ((k_req >= 1) & (k_req <= K_MAX))
    k_eff = tl.where(is_greedy, 1, tl.minimum(tl.maximum(k_req, 1), K_MAX))
    top_p_ok = (top_p == top_p) & (top_p >= 0.0) & (top_p < float("inf"))
    min_p_ok = (min_p == min_p) & (min_p >= 0.0) & (min_p <= 1.0)

    k_offs = tl.arange(0, K_PAD)
    s_present = (k_offs < K_MAX) & (top_keys >= 0)
    s_ord = ((top_keys >> 24) & 0xFFFFFFFF).to(tl.uint32)
    s_ids = tl.where(s_present, (_ID_MASK - (top_keys & _ID_MASK)).to(tl.int32), 0)
    s_scores = tl.where(s_present, _ord_u32_to_f32_u32(s_ord).to(tl.float32, bitcast=True), -float("inf"))

    # NaN > +inf > finite > -inf in packed key order, so rank 0 alone detects any NaN, +inf, or all--inf row.
    top1_present = tl.sum((s_present & (k_offs == 0)).to(tl.int32), axis=0) != 0
    top1_score = tl.sum(tl.where(k_offs == 0, s_scores, 0.0), axis=0)
    top1_is_nan = tl.sum(((k_offs == 0) & (s_scores != s_scores)).to(tl.int32), axis=0) != 0
    finite = top1_present & (~top1_is_nan) & (tl.abs(top1_score) < float("inf"))

    elem_finite = s_present & (s_scores == s_scores) & (tl.abs(s_scores) < float("inf"))
    at_k = s_present & (k_offs == k_eff - 1)
    has_at_k = tl.max(at_k.to(tl.int32), axis=0) != 0
    k_pivot = tl.where(has_at_k, tl.max(tl.where(at_k, s_scores, -float("inf")), axis=0), -float("inf"))
    active = elem_finite & tl.where(is_greedy, k_offs == 0, s_scores >= k_pivot)
    safe_max = tl.where(finite, top1_score, 0.0)
    safe_scores = tl.where(active, s_scores, safe_max)
    weights = tl.where(active, tl.exp(safe_scores - safe_max), 0.0)
    w_sum = tl.sum(weights, axis=0)
    probs = tl.math.div_rn(weights, tl.where(w_sum > 0.0, w_sum, 1.0))

    before = tl.cumsum(probs, axis=0) - probs
    p_cutoff = tl.min(tl.where(active & ((k_offs == 0) | (before < top_p)), probs, float("inf")), axis=0)
    kept = active & tl.where(top_p >= 1.0, True, probs >= p_cutoff)
    probs = tl.where(kept, probs, 0.0)
    p_sum = tl.sum(probs, axis=0)
    probs = tl.math.div_rn(probs, tl.where(p_sum > 0.0, p_sum, 1.0))

    if_min_p = tl.where(min_p > 0.0, probs >= tl.max(probs, axis=0) * min_p, True)
    kept = kept & (probs > 0.0) & if_min_p
    probs = tl.where(kept, probs, 0.0)
    mass = tl.sum(probs, axis=0)
    row_valid = (
        live & prefix_valid & limit_ok & gram_ok & finite & temp_valid & policy_ok & top_p_ok & min_p_ok
        & (mass > 0.0) & (mass == mass) & (mass < float("inf"))
    )
    probs = tl.math.div_rn(probs, tl.where(mass > 0.0, mass, 1.0))

    out_ids = tl.where(row_valid & kept, s_ids, 0).to(tl.int64)
    out_probs = tl.where(row_valid, tl.where(kept, probs, 0.0), tl.where(k_offs == 0, 1.0, 0.0))
    out_base = pid0.to(tl.int64) * K_MAX
    tl.store(OutIds + out_base + k_offs, out_ids, mask=k_offs < K_MAX)
    tl.store(OutProbs + out_base + k_offs, out_probs, mask=k_offs < K_MAX)
    tl.store(OutValid + pid0, row_valid)


@triton.jit
def _philox_uniform(seed, counter_i64):
    """Draw one FP32 uniform strictly inside ``(0, 1)`` using Philox4x32-10."""
    counter = counter_i64.to(tl.uint64)
    bits, _, _, _ = tl.philox(seed, counter.to(tl.uint32), (counter >> 32).to(tl.uint32), 0, 0)
    u = (bits.to(tl.float32) + 0.5) * 2.3283064365386963e-10
    return tl.minimum(u, _MAX_UNIFORM_F32)


@triton.jit
def _sparse_chain_verify_kernel(
    DraftSupportIds,
    DraftSupportProbs,
    Drafts,
    TargetIds,
    TargetProbs,
    DraftValid,
    TargetValid,
    TokenLimits,
    Slots,
    Generations,
    LiveRows,
    Generation,
    Status,
    Seeds,
    RngGeneration,
    RngOffset,
    OutTokens,
    OutCount,
    OutAccepted,
    OutOffered,
    OutValid,
    OutIncrement,
    OutSurvival,
    CAPACITY: tl.constexpr,
    BATCH: tl.constexpr,
    BATCH_PAD: tl.constexpr,
    WIDTH: tl.constexpr,
    WIDTH_PAD: tl.constexpr,
    SURV_WIDTH: tl.constexpr,
    SURV_PAD: tl.constexpr,
    VOCAB_SIZE: tl.constexpr,
    K_T: tl.constexpr,
    K_T_PAD: tl.constexpr,
    S_D: tl.constexpr,
    S_D_PAD: tl.constexpr,
    HAS_DRAFTS: tl.constexpr,
    HAS_TOKEN_LIMITS: tl.constexpr,
    RESERVATION: tl.constexpr,
    RUNNING_STATE: tl.constexpr,
):
    """Single-CTA per-request serial-chain verification over sparse draft and target supports."""
    row = tl.program_id(0)
    row_i64 = row.to(tl.int64)
    live, safe = _row_is_live(
        Slots, Generations, LiveRows, Generation, Status,
        row, CAPACITY, BATCH, BATCH_PAD, RUNNING_STATE,
    )
    limit = tl.load(TokenLimits + row) if HAS_TOKEN_LIMITS else WIDTH
    valid = live & (limit >= 1) & (limit <= WIDTH)
    safe_limit = tl.minimum(tl.maximum(limit, 0), WIDTH)
    offered = tl.minimum(tl.maximum(limit - 1, 0), WIDTH - 1)

    seed = tl.load(Seeds + safe).to(tl.int64) ^ _TARGET_DOMAIN
    offset = tl.where(
        tl.load(RngGeneration + safe) == tl.load(Generations + row),
        tl.load(RngOffset + safe),
        tl.full((), 0, dtype=tl.int64),
    )

    kt_offs = tl.arange(0, K_T_PAD)
    kt_mask = kt_offs < K_T
    sd_offs = tl.arange(0, S_D_PAD)
    sd_mask = sd_offs < S_D
    surv_offs = tl.arange(0, SURV_PAD)
    survivals = tl.full((SURV_PAD,), -1.0, dtype=tl.float32)

    prev_survival = tl.full((), 1.0, dtype=tl.float32)
    still_accepting = tl.full((), True, dtype=tl.int1)
    accepted = tl.full((), 0, dtype=tl.int32)

    for step in range(WIDTH):
        if step < safe_limit:
            t_base = (row_i64 * WIDTH + step) * K_T
            t_ids = tl.load(TargetIds + t_base + kt_offs, mask=kt_mask, other=0)
            t_probs = tl.load(TargetProbs + t_base + kt_offs, mask=kt_mask, other=0.0)
            t_fin = (t_probs == t_probs) & (t_probs >= 0.0) & (t_probs < float("inf"))
            t_id_ok = (t_probs == 0.0) | ((t_ids >= 0) & (t_ids < VOCAB_SIZE))
            t_entries_ok = tl.min(tl.where(kt_mask, (t_fin & t_id_ok).to(tl.int32), 1), axis=0) != 0
            t_mass = tl.sum(tl.where(kt_mask, t_probs, 0.0), axis=0)
            t_mass_ok = (t_mass == t_mass) & (tl.abs(t_mass - 1.0) <= 1e-4)
            t_step_ok = tl.load(TargetValid + row_i64 * WIDTH + step) != 0
            valid = valid & t_step_ok & t_entries_ok & t_mass_ok

            if HAS_DRAFTS:
                if step < safe_limit - 1:
                    d_step_idx = row_i64 * (WIDTH - 1) + step
                    x = tl.load(Drafts + d_step_idx)
                    d_step_ok = tl.load(DraftValid + d_step_idx) != 0
                    d_base = d_step_idx * S_D
                    d_ids = tl.load(DraftSupportIds + d_base + sd_offs, mask=sd_mask, other=0)
                    d_probs = tl.load(DraftSupportProbs + d_base + sd_offs, mask=sd_mask, other=0.0)
                    d_fin = (d_probs == d_probs) & (d_probs >= 0.0) & (d_probs < float("inf"))
                    d_id_ok = (d_probs == 0.0) | ((d_ids >= 0) & (d_ids < VOCAB_SIZE))
                    d_entries_ok = tl.min(tl.where(sd_mask, (d_fin & d_id_ok).to(tl.int32), 1), axis=0) != 0
                    d_mass = tl.sum(tl.where(sd_mask, d_probs, 0.0), axis=0)
                    d_mass_ok = (d_mass == d_mass) & (tl.abs(d_mass - 1.0) <= 1e-4)
                    valid = valid & d_step_ok & (x >= 0) & (x < VOCAB_SIZE) & d_entries_ok & d_mass_ok

                    # Sum over matching token IDs so zero-mass padding slots at id 0 never collide with token 0.
                    q_x = tl.sum(tl.where(sd_mask & (d_ids == x), d_probs, 0.0), axis=0)
                    p_x = tl.sum(tl.where(kt_mask & (t_ids == x), t_probs, 0.0), axis=0)
                    ratio = tl.where(
                        q_x > 0.0,
                        tl.minimum(tl.math.div_rn(p_x, q_x), 1.0),
                        tl.where(p_x > 0.0, 1.0, 0.0),
                    )
                    prev_survival = prev_survival * ratio
                    survivals = tl.where(surv_offs == step, prev_survival, survivals)

                    u_step = _philox_uniform(seed, offset + step)
                    step_accept = still_accepting & (p_x > 0.0) & ((p_x >= q_x) | (u_step * q_x <= p_x))
                    still_accepting = step_accept
                    accepted = tl.where(step_accept, accepted + 1, accepted)

    sample_step = tl.minimum(accepted, WIDTH - 1)
    t_base = (row_i64 * WIDTH + sample_step) * K_T
    t_ids = tl.load(TargetIds + t_base + kt_offs, mask=kt_mask, other=0)
    t_probs = tl.load(TargetProbs + t_base + kt_offs, mask=kt_mask, other=0.0)
    sample_probs = tl.where(kt_mask, t_probs, 0.0)
    sample_active = kt_mask & (t_probs > 0.0)

    if HAS_DRAFTS:
        if accepted < safe_limit - 1:
            d_base = (row_i64 * (WIDTH - 1) + sample_step) * S_D
            q_at_t = tl.zeros((K_T_PAD,), dtype=tl.float32)
            j_tile = tl.arange(0, 16)
            for j0 in range(0, S_D, 16):
                j_idx = j0 + j_tile
                j_valid = j_idx < S_D
                dj_ids = tl.load(DraftSupportIds + d_base + j_idx, mask=j_valid, other=-1)
                dj_probs = tl.load(DraftSupportProbs + d_base + j_idx, mask=j_valid, other=0.0)
                matches = (t_ids[:, None] == dj_ids[None, :]) & j_valid[None, :]
                q_at_t += tl.sum(tl.where(matches, dj_probs[None, :], 0.0), axis=1)
            res = tl.where(kt_mask & (t_probs > 0.0), tl.maximum(t_probs - q_at_t, 0.0), 0.0)
            res_mass = tl.sum(res, axis=0)
            has_res = (res_mass > 0.0) & (res_mass == res_mass) & (res_mass < float("inf"))
            norm_res = tl.math.div_rn(res, tl.where(has_res, res_mass, 1.0))
            sample_probs = tl.where(has_res, norm_res, sample_probs)
            sample_active = tl.where(has_res, kt_mask & (res > 0.0), sample_active)

    valid = valid & (tl.max(sample_active.to(tl.int32), axis=0) != 0)

    u_final = _philox_uniform(seed, offset + WIDTH)
    cdf = tl.cumsum(sample_probs, axis=0)
    hit = sample_active & (cdf > u_final)
    has_hit = tl.max(hit.to(tl.int32), axis=0) != 0
    first_hit = tl.min(tl.where(hit, kt_offs, K_T_PAD), axis=0)
    last_active = tl.max(tl.where(sample_active, kt_offs, 0), axis=0)
    chosen_idx = tl.where(has_hit, first_hit, last_active)
    next_token = tl.sum(tl.where(kt_offs == chosen_idx, t_ids, 0), axis=0)

    w_offs = tl.arange(0, WIDTH_PAD)
    w_mask = w_offs < WIDTH
    if HAS_DRAFTS:
        draft_row = tl.load(Drafts + row_i64 * (WIDTH - 1) + w_offs, mask=w_offs < (WIDTH - 1), other=-1)
        emitted_tokens = tl.where(w_offs < accepted, draft_row, next_token)
    else:
        emitted_tokens = tl.full((WIDTH_PAD,), 0, dtype=tl.int64) + next_token

    tl.store(OutTokens + row_i64 * WIDTH + w_offs, tl.where(valid & (w_offs <= accepted), emitted_tokens, -1), mask=w_mask)
    if HAS_DRAFTS:
        tl.store(
            OutSurvival + row_i64 * SURV_WIDTH + surv_offs,
            tl.where(valid, survivals, -1.0),
            mask=surv_offs < SURV_WIDTH,
        )
    tl.store(OutValid + row, valid)
    tl.store(OutOffered + row, offered)
    tl.store(OutAccepted + row, tl.where(valid, accepted, 0))
    tl.store(OutCount + row, tl.where(valid, accepted + 1, 0))
    tl.store(OutIncrement + row, tl.where(valid, RESERVATION, 0))


def _launch_op(op: PreparedTriton, args: tuple):
    # Skip reading op.compiled during compilation so AOT guard serialization never captures CompiledKernel.
    compiled = None if torch.compiler.is_compiling() else op.compiled
    launch_triton(op.kernel, compiled, args, op.grid, **op.options)


def _resolve_rows(owner, slots, generations, live_rows, label: str):
    resolved = []
    for name, val in (("slots", slots), ("generations", generations), ("live_rows", live_rows)):
        t = getattr(owner, name) if val is None else val
        if t is None:
            raise ValueError(f"{label} requires runtime {name} when prepared with dynamic_inputs=True")
        resolved.append(t)
    return tuple(resolved)


class PreparedVocabularyTopKDistributions:
    """Sharded single-pass top-k target distributions with on-device policy enforcement."""

    def __init__(
        self,
        logits: torch.Tensor,
        requests,
        slots: torch.Tensor,
        generations: torch.Tensor,
        live_rows: torch.Tensor,
        candidate_prefix_ids: torch.Tensor,
        *,
        start: int,
        runtime,
        session,
        coordinator,
        name: str,
        max_top_k: int = DEFAULT_TOP_K,
        prefix_offset: int = 0,
        grammar_masks: torch.Tensor | None = None,
        grammar_mask_count: torch.Tensor | None = None,
        token_limits: torch.Tensor | None = None,
        row_offsets: torch.Tensor | None = None,
        sample_indices: torch.Tensor | None = None,
        batch: int | None = None,
        width: int | None = None,
        grammar_delivery=None,
        workspace=None,
    ):
        if type(max_top_k) is not int or not 1 <= max_top_k <= MAX_TOP_K:
            raise ValueError(f"max_top_k must be an integer in [1, {MAX_TOP_K}]")
        if logits.dtype not in (torch.bfloat16, torch.float32) or not logits.is_contiguous():
            raise ValueError("vocabulary top-k logits require contiguous BF16 or FP32 storage")
        if sample_indices is not None:
            if logits.ndim != 2 or logits.shape[0] <= 0:
                raise ValueError("compact vocabulary top-k logits require non-empty 2D [T, local_V] storage")
            if batch is None or width is None:
                raise ValueError("compact vocabulary top-k requires explicit batch and width")
            _geometry(batch, width)
            local_vocab = logits.shape[1]
            _tensor(sample_indices, (batch * width,), torch.int64, logits.device, "sample_indices")
            logit_rows = logits.shape[0]
        elif logits.ndim == 3:
            batch, width, local_vocab = logits.shape
            logit_rows = batch * width
        elif logits.ndim == 2:
            batch = slots.shape[0]
            if batch <= 0 or logits.shape[0] % batch != 0:
                raise ValueError("2D vocabulary top-k logits must have rows divisible by batch size")
            width, local_vocab = logits.shape[0] // batch, logits.shape[1]
            logit_rows = batch * width
        else:
            raise ValueError("vocabulary top-k logits require [B, W, local_V] or [B*W, local_V] shape")

        _geometry(batch, width)
        device = logits.device
        world = 1 if runtime is None else runtime.world_size
        vocab = requests.vocab_size
        if (
            type(start) is not int or local_vocab <= 0 or start < 0
            or start % local_vocab != 0 or start + local_vocab > local_vocab * world
            or not (local_vocab * (world - 1) < vocab <= local_vocab * world)
            or vocab > _MAX_VOCAB or local_vocab * world > _MAX_VOCAB
        ):
            raise ValueError(
                "vocabulary top-k shards require equal contiguous partitions covering the vocabulary within 2^24 tokens"
            )
        _metadata(requests, slots, generations, live_rows, batch, device)
        if candidate_prefix_ids.ndim != 2 or candidate_prefix_ids.shape[0] != batch:
            raise ValueError("candidate_prefix_ids requires [B, K]")
        _tensor(candidate_prefix_ids, candidate_prefix_ids.shape, torch.int64, device, "candidate_prefix_ids")
        if type(prefix_offset) is not int or prefix_offset < 0 or width - 1 + prefix_offset > candidate_prefix_ids.shape[1]:
            raise ValueError("prefix_offset must keep every conditional prefix within candidate IDs")
        if token_limits is not None:
            _tensor(token_limits, (batch,), torch.int32, device, "token_limits")
        if (grammar_masks is None) != (grammar_mask_count is None):
            raise ValueError("conditional grammar masks and counts must be provided together")
        if grammar_masks is not None:
            if grammar_masks.ndim != 3 or not 1 <= grammar_masks.shape[1] < (1 << 31):
                raise ValueError("conditional grammar requires a positive Int32 mask-row capacity")
            _tensor(grammar_masks, (requests.capacity, grammar_masks.shape[1], (vocab + 31) // 32),
                    torch.int32, device, "grammar_masks")
            _tensor(grammar_mask_count, (requests.capacity,), torch.int32, device, "grammar_mask_count")
            if width + prefix_offset > grammar_masks.shape[1]:
                raise ValueError("conditional grammar prefix exceeds prepared mask rows")

        self.logits, self.state = logits, requests
        self.slots, self.generations, self.live_rows = slots, generations, live_rows
        self.candidates, self.prefix_offset = candidate_prefix_ids, prefix_offset
        self.grammar_masks, self.grammar_mask_count = grammar_masks, grammar_mask_count
        self.token_limits = token_limits
        self._has_token_limits = token_limits is not None
        self.sample_indices = sample_indices
        self._has_sample_indices = sample_indices is not None
        self._logit_rows = logit_rows
        self._has_3d_grammar = grammar_masks is not None
        from hyperflare_recipes.components.grammar_delivery import resolve_grammar_delivery

        grammar_delivery = resolve_grammar_delivery(requests, grammar_delivery)
        if grammar_delivery is not None and grammar_delivery.mask_words < (vocab + 31) // 32:
            raise ValueError("grammar_delivery.mask_words must cover vocabulary top-k vocabulary")
        if row_offsets is not None:
            _tensor(row_offsets, (batch,), torch.int32, device, "row_offsets")
        self.grammar_delivery = grammar_delivery
        self.row_offsets = row_offsets if grammar_delivery is not None else None
        self._has_row_offsets = self.row_offsets is not None
        self._grammar_wait = None
        if grammar_delivery is not None:
            from ignition.components.grammar_delivery import PreparedGrammarWait

            self._grammar_wait = PreparedGrammarWait(grammar_delivery)
        self.batch, self.width, self.local_vocab = batch, width, local_vocab
        self.vocab_size, self.world, self.max_top_k = vocab, world, max_top_k
        self.padded = (local_vocab * world) != vocab
        # Rank-local vocabulary offset is a persistent binding so TP peers share one compiled forward.
        self.vocabulary_offset = persistent_copy(torch.tensor([start], dtype=torch.int32, device=device))

        rows = batch * width
        active_sms = _resolve_stage1_active_sms(device, session)
        self._tile, self._tpc, self._num_chunks, self._stage1_warps = _plan_stage1(
            rows, local_vocab, max_top_k, active_sms=active_sms,
        )
        self._total_cands = self._num_chunks * max_top_k
        self._k_pad = max(2, triton.next_power_of_2(max_top_k))
        self._is_bf16 = logits.dtype == torch.bfloat16

        self.ids = torch.zeros((batch, width, max_top_k), dtype=torch.int64, device=device)
        self.probabilities = torch.zeros((batch, width, max_top_k), dtype=torch.float32, device=device)
        self.valid = torch.zeros((batch, width), dtype=torch.bool, device=device)
        scratch_spec = dict(stage1_keys=((rows, self._total_cands), torch.int64))
        if world > 1:
            self.topk_cols = topk_packet_bf16_cols(max_top_k)
            self.words_per_rank = self.topk_cols // 2
            scratch_spec["packet"] = ((rows, self.words_per_rank), torch.int32)
            scratch_spec["gathered"] = ((rows, world * self.words_per_rank), torch.int32)
        else:
            self.topk_cols = self.words_per_rank = 0
        scratch = bind_scratch(scratch_spec, device=device, workspace=workspace)
        self._stage1_keys = scratch["stage1_keys"]
        if world > 1:
            self._packet = scratch["packet"]
            self._gathered = scratch["gathered"]
            self.gather = PreparedAllGather(
                self._packet.view(torch.bfloat16),
                self._gathered.view(torch.bfloat16),
                runtime=runtime, session=session, coordinator=coordinator, name=name + ".gather",
            )
        else:
            self._packet = self._gathered = self.gather = None
        self.operations = ()
        self._functional = False

    def _kernel_specs(self):
        state, b, w = self.state, self.batch, self.width
        gmask = self.grammar_masks if self._has_3d_grammar else state.grammar_mask
        g_rows = gmask.shape[1] if self._has_3d_grammar else 0
        max_prefix = w - 1 + self.prefix_offset
        gd = self.grammar_delivery
        s1_opts = dict(
            CAPACITY=state.capacity, WIDTH=w, LOCAL_VOCAB=self.local_vocab, VOCAB_SIZE=self.vocab_size,
            PREFIX_OFFSET=self.prefix_offset, MAX_PREFIX=max_prefix,
            HAS_3D_GRAMMAR=self._has_3d_grammar,
            HAS_ASYNC_GRAMMAR=gd is not None,
            HAS_ROW_OFFSETS=self._has_row_offsets,
            MAX_PACKED_ROWS=gd.max_packed_rows if gd is not None else 1,
            ASYNC_MASK_WORDS=gd.masks.stride(0) if gd is not None else 1,
            HAS_TOKEN_LIMITS=self._has_token_limits,
            HAS_SAMPLE_INDICES=self._has_sample_indices,
            LOGIT_ROWS=self._logit_rows,
            PADDED=self.padded, IS_BF16=self._is_bf16, K_MAX=self.max_top_k, K_PAD=self._k_pad,
            TILE=self._tile, TILES_PER_CHUNK=self._tpc, NUM_CHUNKS=self._num_chunks,
            num_warps=self._stage1_warps, enable_fp_fusion=False,
        )
        gathered = self.world > 1
        finish_cands = self.world * self.max_top_k if gathered else self._total_cands
        block_f, warps_f = _stage2_launch_config(finish_cands, self._k_pad)
        finish_opts = dict(
            GATHERED=gathered, TOTAL_CANDS=finish_cands, WORDS_PER_RANK=self.words_per_rank,
            BLOCK_S2=block_f, CAPACITY=state.capacity, BATCH=b,
            BATCH_PAD=max(2, triton.next_power_of_2(b)), WIDTH=w, VOCAB_SIZE=self.vocab_size,
            PREFIX_OFFSET=self.prefix_offset, MAX_PREFIX=max_prefix,
            HAS_3D_GRAMMAR=self._has_3d_grammar, GRAMMAR_ROWS=g_rows,
            HAS_TOKEN_LIMITS=self._has_token_limits, K_MAX=self.max_top_k, K_PAD=self._k_pad,
            RUNNING_STATE=RUNNING, num_warps=warps_f, enable_fp_fusion=False,
        )
        pack_opts = None
        if gathered:
            block_p, warps_p = _stage2_launch_config(max(self._total_cands, self.words_per_rank), self._k_pad)
            pack_opts = dict(
                TOTAL_CANDS=self._total_cands, BLOCK_S2=block_p, K_MAX=self.max_top_k,
                K_PAD=self._k_pad, WORDS_PER_RANK=self.words_per_rank, num_warps=warps_p,
            )
        return s1_opts, pack_opts, finish_opts

    def _s1_args(self, logits, candidates, slots, limits, stage1_keys, row_offsets=None, sample_indices=None):
        state = self.state
        gmask = self.grammar_masks if self._has_3d_grammar else state.grammar_mask
        gd = self.grammar_delivery
        offsets = slots if (not self._has_row_offsets or row_offsets is None) else row_offsets
        rmi = gd.row_mask_index if gd is not None else slots
        compact = gd.masks if gd is not None else state.grammar_mask
        indices = slots if (not self._has_sample_indices or sample_indices is None) else sample_indices
        return (
            logits, self.vocabulary_offset, state.histogram, candidates, slots,
            state.parameters, gmask, state.grammar_enabled,
            offsets, rmi, compact,
            slots if limits is None else limits, indices, stage1_keys,
            logits.stride(-2), state.histogram.stride(0), gmask.stride(0),
            gmask.stride(1) if self._has_3d_grammar else 0, candidates.stride(0),
        )

    def _finish_args(self, in_data, candidates, slots, generations, live_rows, limits, ids, probabilities, valid):
        state = self.state
        gcount = self.grammar_mask_count if self._has_3d_grammar else slots
        return (
            in_data, candidates, slots, generations, live_rows,
            state.generation, state.status, state.top_k, state.parameters,
            state.grammar_enabled, gcount, slots if limits is None else limits,
            ids, probabilities, valid, in_data.stride(0), candidates.stride(0),
        )

    def _operand_tensors(
        self,
        logits,
        candidates,
        slots,
        generations,
        live_rows,
        limits,
        ids,
        probabilities,
        valid,
        row_offsets=None,
        sample_indices=None,
    ):
        state = self.state
        gd = self.grammar_delivery
        bound_scratch = () if self._functional else (self._stage1_keys, self._packet, self._gathered)
        gd_tensors = (gd.row_mask_index, gd.masks) if gd is not None else ()
        return (
            logits,
            candidates,
            slots,
            generations,
            live_rows,
            limits,
            ids,
            probabilities,
            valid,
            row_offsets,
            sample_indices,
            self.vocabulary_offset,
            state.histogram,
            state.parameters,
            state.grammar_mask,
            state.grammar_enabled,
            state.generation,
            state.status,
            state.top_k,
            self.grammar_masks,
            self.grammar_mask_count,
            *gd_tensors,
            *bound_scratch,
        )

    def prepare(self):
        if self.operations:
            return
        if self.logits.device.type != "cuda":
            raise ValueError("vocabulary top-k distributions require CUDA")
        target_device, first_tensor = same_operand_device(
            *self._operand_tensors(
                self.logits,
                self.candidates,
                self.slots,
                self.generations,
                self.live_rows,
                self.token_limits,
                self.ids,
                self.probabilities,
                self.valid,
                self.row_offsets,
                self.sample_indices,
            ),
            op_name="PreparedVocabularyTopKDistributions",
            require_cuda=True,
        )
        rows = self.batch * self.width
        s1_opts, pack_opts, finish_opts = self._kernel_specs()

        s1_args = self._s1_args(
            self.logits, self.candidates, self.slots, self.token_limits, self._stage1_keys,
            self.row_offsets, self.sample_indices,
        )
        s1_grid = (rows, self._num_chunks, 1)
        f_grid = (rows, 1, 1)
        in_data = self._gathered if self.world > 1 else self._stage1_keys
        f_args = self._finish_args(
            in_data, self.candidates, self.slots, self.generations, self.live_rows,
            self.token_limits, self.ids, self.probabilities, self.valid,
        )
        with cuda_device_context(target_device, tensor=first_tensor):
            op_s1 = PreparedTriton(
                _topk_target_stage1, warmup_triton(_topk_target_stage1, s1_args, s1_grid, **s1_opts), (), s1_grid, s1_opts,
            )
            op_f = PreparedTriton(
                _topk_target_finish, warmup_triton(_topk_target_finish, f_args, f_grid, **finish_opts), (), f_grid, finish_opts,
            )
            if self.world == 1:
                self.operations = (op_s1, op_f)
            else:
                op_p = PreparedTriton(
                    _topk_target_stage2_pack,
                    warmup_triton(_topk_target_stage2_pack, (self._stage1_keys, self._packet), f_grid, **pack_opts),
                    (), f_grid, pack_opts,
                )
                self.operations = (op_s1, op_p, op_f)

    def functional(self, *, session=None, dynamic_inputs=False):
        if self._functional:
            return self
        if not self.operations:
            raise RuntimeError("vocabulary top-k distributions require prepare() before functional conversion")
        if self.gather is not None:
            self.gather.functional(session=session)
        self.logits = self.candidates = self.ids = self.probabilities = self.valid = None
        self.row_offsets = self.sample_indices = None
        self._stage1_keys = self._packet = self._gathered = None
        if dynamic_inputs:
            self.slots = self.generations = self.live_rows = None
            if self._has_token_limits:
                self.token_limits = None
        self._functional = True
        return self

    def _execute(
        self, logits, candidates, slots, generations, live_rows, limits, ids, probabilities, valid,
        row_offsets=None, sample_indices=None,
    ):
        target_device, first_tensor = same_operand_device(
            *self._operand_tensors(
                logits,
                candidates,
                slots,
                generations,
                live_rows,
                limits,
                ids,
                probabilities,
                valid,
                row_offsets,
                sample_indices,
            ),
            op_name="PreparedVocabularyTopKDistributions",
            require_cuda=True,
        )
        device, rows = logits.device, self.batch * self.width
        with cuda_device_context(target_device, tensor=first_tensor):
            if self._grammar_wait is not None:
                self._grammar_wait(logits)
            stage1_keys = (
                torch.empty((rows, self._total_cands), dtype=torch.int64, device=device)
                if self._functional
                else self._stage1_keys
            )
            _launch_op(
                self.operations[0],
                self._s1_args(logits, candidates, slots, limits, stage1_keys, row_offsets, sample_indices),
            )
            if self.world == 1:
                in_data, op_f = stage1_keys, self.operations[1]
            else:
                op_p, op_f = self.operations[1], self.operations[2]
                packet = (
                    torch.empty((rows, self.words_per_rank), dtype=torch.int32, device=device)
                    if self._functional
                    else self._packet
                )
                _launch_op(op_p, (stage1_keys, packet))
                in_data = self.gather(packet.view(torch.bfloat16)).view(torch.int32)

            _launch_op(
                op_f,
                self._finish_args(in_data, candidates, slots, generations, live_rows, limits, ids, probabilities, valid),
            )
        return ids, probabilities, valid

    def run(
        self,
        logits: torch.Tensor,
        candidates: torch.Tensor,
        *,
        slots: torch.Tensor | None = None,
        generations: torch.Tensor | None = None,
        live_rows: torch.Tensor | None = None,
        token_limits: torch.Tensor | None = None,
        row_offsets: torch.Tensor | None = None,
        sample_indices: torch.Tensor | None = None,
        ids: torch.Tensor | None = None,
        probabilities: torch.Tensor | None = None,
        valid: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if not self.operations:
            raise RuntimeError("vocabulary top-k distributions require prepare() before execution")
        if not self._functional:
            raise RuntimeError("run() requires functional(); call the bound object directly otherwise")
        limits = self.token_limits if token_limits is None else token_limits
        if (limits is not None) != self._has_token_limits:
            raise ValueError("vocabulary top-k token_limits must match the prepared contract")
        if (row_offsets is not None) != self._has_row_offsets:
            raise ValueError("vocabulary top-k row_offsets must match the prepared contract")
        if (sample_indices is not None) != self._has_sample_indices:
            raise ValueError("vocabulary top-k sample_indices must match the prepared contract")
        if logits.ndim not in (2, 3) or not logits.is_contiguous():
            raise ValueError("vocabulary top-k run() requires contiguous 2D or 3D logits")
        if self._has_sample_indices:
            if logits.ndim != 2 or logits.shape[0] != self._logit_rows or logits.shape[1] != self.local_vocab:
                raise ValueError("compact vocabulary top-k run() requires [T, local_V] logits matching prepared capacity")
            _tensor(sample_indices, (self.batch * self.width,), torch.int64, logits.device, "sample_indices")
        slots, generations, live_rows = _resolve_rows(self, slots, generations, live_rows, "vocabulary top-k")
        device, b, w, k = logits.device, self.batch, self.width, self.max_top_k
        ids = torch.empty((b, w, k), dtype=torch.int64, device=device) if ids is None else ids
        probabilities = (
            torch.empty((b, w, k), dtype=torch.float32, device=device) if probabilities is None else probabilities
        )
        valid = torch.empty((b, w), dtype=torch.bool, device=device) if valid is None else valid
        return self._execute(
            logits, candidates, slots, generations, live_rows, limits, ids, probabilities, valid,
            row_offsets=row_offsets, sample_indices=sample_indices,
        )

    def __call__(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if not self.operations:
            raise RuntimeError("vocabulary top-k distributions require prepare() before execution")
        if self._functional:
            raise RuntimeError("functional vocabulary top-k distributions require run(logits, candidates, ...)")
        return self._execute(
            self.logits, self.candidates, self.slots, self.generations, self.live_rows,
            self.token_limits, self.ids, self.probabilities, self.valid,
            row_offsets=self.row_offsets, sample_indices=self.sample_indices,
        )


class PreparedSparseChainVerification:
    """Serial-chain speculative verification over bounded sparse draft and target supports.

    Emits the ``SpeculativeAcceptance`` ABI consumed by ``PreparedSpeculativeCommit``.
    Active positive-probability entries in ``target_ids`` must carry distinct token IDs
    per ``(row, step)``.
    """

    def __init__(
        self,
        draft_support_ids: torch.Tensor | None,
        draft_support_probs: torch.Tensor | None,
        drafts: torch.Tensor,
        target_ids: torch.Tensor,
        target_probs: torch.Tensor,
        requests,
        slots: torch.Tensor,
        generations: torch.Tensor,
        live_rows: torch.Tensor,
        *,
        rng,
        draft_valid: torch.Tensor | None = None,
        target_valid: torch.Tensor | None = None,
        token_limits: torch.Tensor | None = None,
        output: SpeculativeAcceptance | None = None,
        workspace=None,
    ):
        if target_ids.ndim != 3 or target_probs.ndim != 3:
            raise ValueError("sparse verification requires 3D [B, W, K] target_ids and target_probs")
        batch, width, k_t = target_ids.shape
        if not 1 <= k_t <= MAX_TOP_K:
            raise ValueError(f"target sparse support width must be in [1, {MAX_TOP_K}]")
        _geometry(batch, width)
        device = target_ids.device
        _tensor(target_ids, (batch, width, k_t), torch.int64, device, "target_ids")
        _tensor(target_probs, (batch, width, k_t), torch.float32, device, "target_probs")
        _tensor(drafts, (batch, width - 1), torch.int64, device, "drafts")
        _metadata(requests, slots, generations, live_rows, batch, device)
        for field_name in ("generation", "target_offset"):
            _tensor(getattr(rng, field_name), (requests.capacity,), torch.int64, device, f"rng.{field_name}")

        has_drafts = width > 1
        if has_drafts:
            if draft_support_ids is None or draft_support_probs is None:
                raise ValueError("sparse verification with width > 1 requires draft_support_ids and draft_support_probs")
            if draft_support_ids.ndim != 3 or draft_support_ids.shape[:2] != (batch, width - 1):
                raise ValueError("draft_support_ids requires [B, W-1, S_d]")
            s_d = draft_support_ids.shape[2]
            if not 1 <= s_d <= MAX_TOP_K:
                raise ValueError(f"draft sparse support width must be in [1, {MAX_TOP_K}]")
            _tensor(draft_support_ids, (batch, width - 1, s_d), torch.int64, device, "draft_support_ids")
            _tensor(draft_support_probs, (batch, width - 1, s_d), torch.float32, device, "draft_support_probs")
        else:
            s_d = 1
            for tensor, dtype, label in (
                (draft_support_ids, torch.int64, "draft_support_ids"),
                (draft_support_probs, torch.float32, "draft_support_probs"),
            ):
                if tensor is not None and (
                    tensor.ndim != 3 or tensor.shape[:2] != (batch, 0) or tensor.dtype != dtype
                    or tensor.device != device or not tensor.is_contiguous()
                ):
                    raise ValueError(f"width-1 {label} requires contiguous {dtype} [B, 0, S_d]")

        draft_valid = torch.ones((batch, width - 1), dtype=torch.bool, device=device) if draft_valid is None else draft_valid
        target_valid = torch.ones((batch, width), dtype=torch.bool, device=device) if target_valid is None else target_valid
        _tensor(draft_valid, (batch, width - 1), torch.bool, device, "draft_valid")
        _tensor(target_valid, (batch, width), torch.bool, device, "target_valid")
        if token_limits is not None:
            _tensor(token_limits, (batch,), torch.int32, device, "token_limits")

        self.draft_support_ids, self.draft_support_probs = draft_support_ids, draft_support_probs
        self.drafts, self.target_ids, self.target_probs = drafts, target_ids, target_probs
        self.draft_valid, self.target_valid, self.token_limits = draft_valid, target_valid, token_limits
        self._has_token_limits, self._has_drafts = token_limits is not None, has_drafts
        self.state, self.rng = requests, rng
        self.slots, self.generations, self.live_rows = slots, generations, live_rows
        self.batch, self.width, self.k_t, self.s_d = batch, width, k_t, s_d
        self.draw_reservation = 4 * ((width + 1 + 3) // 4)
        self.output = SpeculativeAcceptance.allocate(batch, width, device) if output is None else output
        self.output.validate(batch, width, device)
        scratch_spec = {} if has_drafts else dict(surv_dummy=((1,), torch.float32))
        scratch = bind_scratch(scratch_spec, device=device, workspace=workspace)
        self._surv_dummy = scratch.get("surv_dummy")
        self.kernel = None
        self._functional = False

    def _build_args(
        self, draft_support_ids, draft_support_probs, drafts, target_ids, target_probs,
        draft_valid, target_valid, limits, slots, generations, live_rows, out,
    ):
        state = self.state
        # When width == 1, OutSurvival is never stored; pass a disjoint float32 tensor so
        # Triton mutation analysis stays free of input/output aliasing.
        surv_arg = (
            out.survival
            if self._has_drafts
            else (torch.empty((1,), dtype=torch.float32, device=target_ids.device) if self._functional else self._surv_dummy)
        )
        return (
            draft_support_ids if self._has_drafts else target_ids,
            draft_support_probs if self._has_drafts else target_probs,
            drafts if self._has_drafts else target_ids,
            target_ids, target_probs,
            draft_valid if self._has_drafts else target_valid,
            target_valid,
            slots if limits is None else limits,
            slots, generations, live_rows,
            state.generation, state.status, state.seed,
            self.rng.generation, self.rng.target_offset,
            out.token_ids, out.proposed_count, out.accepted_drafts, out.offered_drafts,
            out.valid, out.rng_increment, surv_arg,
        )

    def _operand_tensors(
        self,
        draft_support_ids,
        draft_support_probs,
        drafts,
        target_ids,
        target_probs,
        draft_valid,
        target_valid,
        limits,
        slots,
        generations,
        live_rows,
        out,
    ):
        state = self.state
        return (
            draft_support_ids,
            draft_support_probs,
            drafts,
            target_ids,
            target_probs,
            draft_valid,
            target_valid,
            limits,
            slots,
            generations,
            live_rows,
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
            None if self._functional else self._surv_dummy,
        )

    def prepare(self):
        if self.kernel is not None:
            return
        if self.target_ids.device.type != "cuda":
            raise ValueError("sparse chain verification requires CUDA")
        target_device, first_tensor = same_operand_device(
            *self._operand_tensors(
                self.draft_support_ids,
                self.draft_support_probs,
                self.drafts,
                self.target_ids,
                self.target_probs,
                self.draft_valid,
                self.target_valid,
                self.token_limits,
                self.slots,
                self.generations,
                self.live_rows,
                self.output,
            ),
            op_name="PreparedSparseChainVerification",
            require_cuda=True,
        )
        b, w = self.batch, self.width
        surv_width = max(1, w - 1)
        opts = dict(
            CAPACITY=self.state.capacity, BATCH=b, BATCH_PAD=max(2, triton.next_power_of_2(b)),
            WIDTH=w, WIDTH_PAD=max(2, triton.next_power_of_2(w)),
            SURV_WIDTH=surv_width, SURV_PAD=max(2, triton.next_power_of_2(surv_width)),
            VOCAB_SIZE=self.state.vocab_size, K_T=self.k_t, K_T_PAD=max(2, triton.next_power_of_2(self.k_t)),
            S_D=self.s_d, S_D_PAD=max(2, triton.next_power_of_2(self.s_d)),
            HAS_DRAFTS=self._has_drafts, HAS_TOKEN_LIMITS=self._has_token_limits,
            RESERVATION=self.draw_reservation, RUNNING_STATE=RUNNING,
            num_warps=4, enable_fp_fusion=False,
        )
        grid = (b, 1, 1)
        args = self._build_args(
            self.draft_support_ids, self.draft_support_probs, self.drafts, self.target_ids, self.target_probs,
            self.draft_valid, self.target_valid, self.token_limits, self.slots, self.generations, self.live_rows,
            self.output,
        )
        with cuda_device_context(target_device, tensor=first_tensor):
            compiled = warmup_triton(_sparse_chain_verify_kernel, args, grid, **opts)
        self.kernel = PreparedTriton(_sparse_chain_verify_kernel, compiled, (), grid, opts)

    def functional(self, *, session=None, dynamic_inputs=False):
        del session
        if self._functional:
            return self
        if self.kernel is None:
            raise RuntimeError("sparse chain verification requires prepare() before functional conversion")
        self.draft_support_ids = self.draft_support_probs = self.drafts = None
        self.target_ids = self.target_probs = self.draft_valid = self.target_valid = self.output = None
        self._surv_dummy = None
        if dynamic_inputs:
            self.slots = self.generations = self.live_rows = None
            if self._has_token_limits:
                self.token_limits = None
        self._functional = True
        return self

    def _execute(
        self,
        draft_support_ids,
        draft_support_probs,
        drafts,
        target_ids,
        target_probs,
        draft_valid,
        target_valid,
        limits,
        slots,
        generations,
        live_rows,
        out,
    ) -> SpeculativeAcceptance:
        target_device, first_tensor = same_operand_device(
            *self._operand_tensors(
                draft_support_ids,
                draft_support_probs,
                drafts,
                target_ids,
                target_probs,
                draft_valid,
                target_valid,
                limits,
                slots,
                generations,
                live_rows,
                out,
            ),
            op_name="PreparedSparseChainVerification",
            require_cuda=True,
        )
        args = self._build_args(
            draft_support_ids, draft_support_probs, drafts, target_ids, target_probs,
            draft_valid, target_valid, limits, slots, generations, live_rows, out,
        )
        with cuda_device_context(target_device, tensor=first_tensor):
            _launch_op(self.kernel, args)
        return out

    def run(
        self,
        draft_support_ids: torch.Tensor | None,
        draft_support_probs: torch.Tensor | None,
        drafts: torch.Tensor,
        target_ids: torch.Tensor,
        target_probs: torch.Tensor,
        *,
        draft_valid: torch.Tensor | None = None,
        target_valid: torch.Tensor | None = None,
        token_limits: torch.Tensor | None = None,
        slots: torch.Tensor | None = None,
        generations: torch.Tensor | None = None,
        live_rows: torch.Tensor | None = None,
        output: SpeculativeAcceptance | None = None,
    ) -> SpeculativeAcceptance:
        if self.kernel is None:
            raise RuntimeError("sparse chain verification requires prepare() before execution")
        if not self._functional:
            raise RuntimeError("run() requires functional(); call the bound object directly otherwise")
        limits = self.token_limits if token_limits is None else token_limits
        if (limits is not None) != self._has_token_limits:
            raise ValueError("sparse verification token_limits must match the prepared contract")
        if self._has_drafts and (draft_support_ids is None or draft_support_probs is None):
            raise ValueError("sparse verification with width > 1 requires draft_support_ids and draft_support_probs")
        device = target_ids.device
        out = SpeculativeAcceptance.allocate(self.batch, self.width, device) if output is None else output
        if target_valid is None:
            target_valid = torch.ones((self.batch, self.width), dtype=torch.bool, device=device)
        if self._has_drafts and draft_valid is None:
            draft_valid = torch.ones((self.batch, self.width - 1), dtype=torch.bool, device=device)
        slots, generations, live_rows = _resolve_rows(self, slots, generations, live_rows, "sparse verification")
        return self._execute(
            draft_support_ids, draft_support_probs, drafts, target_ids, target_probs,
            draft_valid, target_valid, limits, slots, generations, live_rows, out,
        )

    def __call__(self) -> SpeculativeAcceptance:
        if self.kernel is None:
            raise RuntimeError("sparse chain verification requires prepare() before execution")
        if self._functional:
            raise RuntimeError("functional sparse chain verification requires run(...)")
        return self._execute(
            self.draft_support_ids, self.draft_support_probs, self.drafts, self.target_ids, self.target_probs,
            self.draft_valid, self.target_valid, self.token_limits, self.slots, self.generations, self.live_rows,
            self.output,
        )
