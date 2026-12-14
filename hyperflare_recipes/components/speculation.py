# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Captured chain acceptance and request-state commit.

Model verification produces one row for the pending input and each draft.
Commit emits a clipped prefix and consumes the equally long prefix of those
inputs. Model checkpoints and MTP history are selected by the caller using the
returned counts; these operations never reconstruct model state.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch.fx.experimental.proxy_tensor import get_proxy_mode
import triton
import triton.language as tl

from ignition.components import flashinfer_sampling as _flashinfer_sampling
from ignition.components.flashinfer_sampling import (
    filter_probabilities_out,
    probability_filter_workspace_size,
    verify_chain,
)

from ignition.components.capacity import BATCH_CAPACITIES
from ignition.components.completion import VECTOR_TOKENS_FIELD, validate_completion_buffers
from ignition.components.logprobs import PreparedLogprobs
from ignition.components.sampling import (
    DUPLICATE_SLOT,
    ERROR,
    FINISHED,
    INVALID_DISTRIBUTION,
    RUNNING,
)

from ignition.components.sampling import DeviceRequestState
from ignition.preparation.tensor_metadata import record_numeric_tensor
from ignition.preparation.scratch import bind_scratch

try:
    from torch._subclasses import fake_tensor as _fake_tensor_mod
except ImportError:  # pragma: no cover - defensive fallback across PyTorch versions
    _fake_tensor_mod = None


def _is_trace_or_fake_tensor(tensor: torch.Tensor) -> bool:
    """Return True for fake, functional, or proxy tensors without real storage addresses.

    Used only to skip the eager CPU ``data_ptr()`` aliasing check during tracing or
    symbolic dry runs; eager CPU execution enforces the aliasing check unconditionally.
    """
    if get_proxy_mode() is not None:
        return True
    is_functional = getattr(torch, "_is_functional_tensor", None)
    if callable(is_functional) and is_functional(tensor):
        return True
    if _fake_tensor_mod is not None:
        is_fake = getattr(_fake_tensor_mod, "is_fake", None)
        if callable(is_fake):
            return bool(is_fake(tensor))
        fake_cls = getattr(_fake_tensor_mod, "FakeTensor", None)
        if fake_cls is not None and isinstance(tensor, fake_cls):
            return True
    return False


INVALID_SPECULATION = 6
TARGET_RNG_DOMAIN = 0x4D54505F56455249
DRAFT_RNG_DOMAIN = 0x4D54505F44524146
# Vocabulary-wide checks reduce each row in slices first, so compiled forwards spread
# them over many programs instead of one serial program per row.
VOCABULARY_SLICES = 128
_SCORE_BLOCK = 4096
_LOGPROB_GATHER_BLOCK = 1024
MARKOV_SCALE_BLOCK = 128


_FLASHINFER_REUSE_OPS = (
    "top_k_mask_logits_out",
    "softmax_out",
    "top_p_renorm_probs_out",
)
_FLASHINFER_REUSE_WARNED = False


def _supports_flashinfer_reuse_out(device) -> bool:
    """Return True only when the loaded FlashInfer module exposes all three *_out ops."""
    global _FLASHINFER_REUSE_WARNED
    if torch.device(device).type != "cuda":
        return False
    try:
        from flashinfer import sampling as flashinfer_sampling

        flashinfer_sampling.get_sampling_module()
    except Exception as exc:
        if not _FLASHINFER_REUSE_WARNED:
            import warnings

            _FLASHINFER_REUSE_WARNED = True
            warnings.warn(
                f"FlashInfer *_out probability reuse unavailable ({exc}); falling back to filter_probabilities_out",
                RuntimeWarning,
                stacklevel=2,
            )
        return False
    ops = getattr(torch.ops, "flashinfer", None)
    return ops is not None and all(hasattr(ops, name) for name in _FLASHINFER_REUSE_OPS)


@torch.compiler.allow_in_graph
def _filter_probabilities_reuse_out(logits, top_k, top_p, row_states, softmax_workspace,
                                    output, top_p_workspace):
    """Consume prepared scores and reuse them for top-p output without allocating a softmax plane."""
    torch.ops.flashinfer.top_k_mask_logits_out(logits, logits, top_k, 0, row_states)
    torch.ops.flashinfer.softmax_out(
        softmax_workspace, logits, output, None, 1., _flashinfer_sampling.device_support_pdl(logits.device))
    torch.ops.flashinfer.top_p_renorm_probs_out(
        output, logits, top_p, 0., True, top_p_workspace)


@triton.jit
def _target_scores_kernel(
    Logits, Histogram, Candidates, Slots, Params, GrammarMask, GrammarEnabled,
    TokenLimits, SampleIndices,
    Scores, BlockMax, PackedGrammar,
    hist_stride, mask_row_stride, mask_col_stride, candidate_stride, packed_rows,
    packed_row_stride, packed_col_stride,
    CAPACITY: tl.constexpr, WIDTH: tl.constexpr, V: tl.constexpr,
    PREFIX_OFFSET: tl.constexpr, MAX_PREFIX: tl.constexpr,
    HAS_3D_GRAMMAR: tl.constexpr, HAS_PACKED_GRAMMAR: tl.constexpr,
    HAS_TOKEN_LIMITS: tl.constexpr, HAS_SAMPLE_INDICES: tl.constexpr, COL_OFFSET: tl.constexpr,
    BLOCK: tl.constexpr, BLOCKS: tl.constexpr,
):
    pid0 = tl.program_id(0)
    block = tl.program_id(1)
    row = pid0 // WIDTH
    col = pid0 % WIDTH
    if HAS_TOKEN_LIMITS:
        if col + COL_OFFSET >= tl.load(TokenLimits + row):
            tl.store(BlockMax + pid0 * BLOCKS + block, float("nan"))
            return
    prefix = col + PREFIX_OFFSET
    safe = tl.minimum(tl.maximum(tl.load(Slots + row).to(tl.int64), 0), CAPACITY - 1)
    token = block * BLOCK + tl.arange(0, BLOCK)
    inside = token < V
    if HAS_SAMPLE_INDICES:
        raw_row = tl.load(SampleIndices + pid0).to(tl.int64)
        if (raw_row < 0) | (raw_row >= packed_rows):
            tl.store(BlockMax + pid0 * BLOCKS + block, float("nan"))
            return
        logit_row = raw_row
    else:
        logit_row = pid0.to(tl.int64)
    score = tl.load(Logits + logit_row * V + token, mask=inside, other=0.).to(tl.float32)
    temperature = tl.load(Params + safe * 6)
    repetition = tl.load(Params + safe * 6 + 3)
    presence = tl.load(Params + safe * 6 + 4)
    frequency = tl.load(Params + safe * 6 + 5)
    neutral = (
        (repetition == 1.)
        & (presence.to(tl.int32, bitcast=True) == 0)
        & (frequency.to(tl.int32, bitcast=True) == 0)
    )
    if not neutral:
        count = tl.load(Histogram + safe * hist_stride + token, mask=inside, other=0)
        for idx in tl.static_range(MAX_PREFIX):
            if idx < prefix:
                cand = tl.load(Candidates + row * candidate_stride + idx)
                count += ((token == cand) & (cand >= 0) & (cand < V)).to(tl.int32)
        adjusted = tl.where(score > 0, tl.math.div_rn(score, repetition), score * repetition)
        score = tl.where(count > 0, adjusted, score)
        score = score - (count > 0).to(tl.float32) * presence - count.to(tl.float32) * frequency
    score = tl.math.div_rn(score, tl.where(temperature > 0, temperature, 1.))
    if HAS_PACKED_GRAMMAR:
        # Packed verification masks supply complete per-position allowances by submission row,
        # replacing the 2-D position-0 slot mask across all verification positions.
        word = tl.load(
            PackedGrammar + row.to(tl.int64) * packed_row_stride + prefix.to(tl.int64) * packed_col_stride
            + token // 32,
            mask=inside, other=0,
        )
        score = tl.where(((word >> (token % 32)) & 1) != 0, score, -float("inf"))
    elif tl.load(GrammarEnabled + safe) != 0:
        if HAS_3D_GRAMMAR:
            word = tl.load(
                GrammarMask + safe * mask_row_stride + prefix.to(tl.int64) * mask_col_stride + token // 32,
                mask=inside, other=0,
            )
        else:
            word = tl.load(GrammarMask + safe * mask_row_stride + token // 32, mask=inside, other=0)
        score = tl.where(((word >> (token % 32)) & 1) != 0, score, -float("inf"))
    tl.store(Scores + pid0.to(tl.int64) * V + token, score, mask=inside)
    has_nan = tl.max((inside & (score != score)).to(tl.int32), 0)
    maximum = tl.where(has_nan != 0, float("nan"), tl.max(tl.where(inside, score, -float("inf")), 0))
    tl.store(BlockMax + pid0 * BLOCKS + block, maximum)


@triton.jit
def _selected_row(Slots, Generations, Generation, live_rows, row, CAPACITY: tl.constexpr, BATCH: tl.constexpr):
    slot = tl.load(Slots + row).to(tl.int64)
    safe = tl.minimum(tl.maximum(slot, 0), CAPACITY - 1)
    selected = (row < live_rows) & (live_rows >= 0) & (live_rows <= BATCH) & (slot >= 0) & (slot < CAPACITY)
    return selected & (tl.load(Generation + safe) == tl.load(Generations + row)), slot, safe


@triton.jit
def _target_scores_finish(
    BlockMax, Candidates, Slots, Generations, LiveRows, Generation, Status, TopK,
    Params, GrammarEnabled, GrammarMaskCount, TokenLimits, Maximum, Valid, PackedTopK, PackedTopP,
    candidate_stride, CAPACITY: tl.constexpr, BATCH: tl.constexpr, WIDTH: tl.constexpr,
    V: tl.constexpr, PREFIX_OFFSET: tl.constexpr, MAX_PREFIX: tl.constexpr,
    HAS_3D_GRAMMAR: tl.constexpr, GRAMMAR_ROWS: tl.constexpr, HAS_PACKED_GRAMMAR: tl.constexpr,
    HAS_TOKEN_LIMITS: tl.constexpr,
    BLOCKS: tl.constexpr, BLOCK_COUNT: tl.constexpr, RUNNING_STATE: tl.constexpr,
    COL_OFFSET: tl.constexpr = 0, TOTAL_WIDTH: tl.constexpr = 0,
    row_offset=0, FULL_BATCH: tl.constexpr = 0,
):
    pid0 = tl.program_id(0)
    row = pid0 // WIDTH
    global_row = row + row_offset
    eff_full_batch: tl.constexpr = FULL_BATCH if FULL_BATCH > 0 else BATCH
    col = pid0 % WIDTH
    global_col = col + COL_OFFSET
    prefix = col + PREFIX_OFFSET
    block = tl.arange(0, BLOCK_COUNT)
    maxima = tl.load(BlockMax + pid0 * BLOCKS + block, mask=block < BLOCKS, other=-float("inf"))
    has_nan = tl.max(((block < BLOCKS) & (maxima != maxima)).to(tl.int32), 0)
    maximum = tl.where(has_nan != 0, float("nan"), tl.max(maxima, 0))
    live_rows = tl.load(LiveRows)
    selected, slot, safe = _selected_row(Slots, Generations, Generation, live_rows, global_row, CAPACITY, eff_full_batch)
    sharing = tl.full((), 0, tl.int32)
    tile = tl.arange(0, 64)
    for base in range(0, eff_full_batch, 64):
        other = base + tile
        in_b = other < eff_full_batch
        other_slot = tl.load(Slots + other, mask=in_b, other=-1).to(tl.int64)
        other_safe = tl.minimum(tl.maximum(other_slot, 0), CAPACITY - 1)
        other_sel = (
            in_b
            & (other < live_rows)
            & (live_rows >= 0)
            & (live_rows <= eff_full_batch)
            & (other_slot >= 0)
            & (other_slot < CAPACITY)
        )
        other_gen = tl.load(Generation + other_safe, mask=in_b, other=0)
        other_req_gen = tl.load(Generations + other, mask=in_b, other=1)
        sharing += tl.sum((other_sel & (other_gen == other_req_gen) & (other_slot == slot)).to(tl.int32), axis=0)
    live = selected & (sharing <= 1) & (tl.load(Status + safe) == RUNNING_STATE)
    prefix_valid = True
    for idx in tl.static_range(MAX_PREFIX):
        if idx < prefix:
            cand = tl.load(Candidates + row * candidate_stride + idx)
            prefix_valid &= (cand >= 0) & (cand < V)
    finite = (maximum == maximum) & (tl.abs(maximum) < float("inf"))
    valid = live & prefix_valid & finite
    if HAS_TOKEN_LIMITS:
        valid &= global_col < tl.load(TokenLimits + row)
    gram_en = tl.load(GrammarEnabled + safe) != 0
    eff_width = TOTAL_WIDTH if TOTAL_WIDTH > 0 else WIDTH
    if HAS_3D_GRAMMAR:
        cnt = tl.load(GrammarMaskCount + safe)
        valid &= (~gram_en) | ((prefix < cnt) & (cnt <= GRAMMAR_ROWS))
    elif not HAS_PACKED_GRAMMAR and eff_width > 1:
        # Without per-position grammar planes, only position 0 matches the single slot mask.
        valid &= (~gram_en) | (prefix == 0)
    tl.store(Maximum + pid0, maximum)
    tl.store(Valid + pid0, valid)
    top_k = tl.load(TopK + safe)
    tl.store(PackedTopK + pid0, tl.where(top_k > 0, top_k, V))
    tl.store(PackedTopP + pid0, tl.load(Params + safe * 6 + 1))


@triton.jit
def _target_scores_compact_kernel(
    Logits, Histogram, Candidates, Slots, Params, GrammarMask, GrammarEnabled,
    Scores, BlockMax, PackedGrammar, TokenRequests, QueryStartLoc, TokenLimits,
    hist_stride, mask_row_stride, mask_col_stride, candidate_stride, packed_row_stride, packed_col_stride,
    CAPACITY: tl.constexpr, BATCH: tl.constexpr, WIDTH: tl.constexpr, V: tl.constexpr,
    PREFIX_OFFSET: tl.constexpr, MAX_PREFIX: tl.constexpr,
    HAS_3D_GRAMMAR: tl.constexpr, HAS_PACKED_GRAMMAR: tl.constexpr, HAS_TOKEN_LIMITS: tl.constexpr,
    BLOCK: tl.constexpr, BLOCKS: tl.constexpr,
):
    t = tl.program_id(0).to(tl.int64)
    block = tl.program_id(1)
    total_packed = tl.load(QueryStartLoc + BATCH).to(tl.int64)
    req = tl.load(TokenRequests + t).to(tl.int64)
    req_safe = tl.minimum(tl.maximum(req, 0), BATCH - 1)
    col = t - tl.load(QueryStartLoc + req_safe).to(tl.int64)
    compact_live = (t < total_packed) & (req >= 0) & (req < BATCH) & (col >= 0) & (col < WIDTH)
    if HAS_TOKEN_LIMITS:
        compact_live = compact_live & (col < tl.load(TokenLimits + req_safe).to(tl.int64))
    if not compact_live:
        tl.store(BlockMax + t * BLOCKS + block, 0.)
        return
    prefix = col + PREFIX_OFFSET
    safe = tl.minimum(tl.maximum(tl.load(Slots + req_safe).to(tl.int64), 0), CAPACITY - 1)
    token = block * BLOCK + tl.arange(0, BLOCK)
    inside = token < V
    score = tl.load(Logits + t * V + token, mask=inside, other=0.).to(tl.float32)
    temperature = tl.load(Params + safe * 6)
    repetition = tl.load(Params + safe * 6 + 3)
    presence = tl.load(Params + safe * 6 + 4)
    frequency = tl.load(Params + safe * 6 + 5)
    neutral = (
        (repetition == 1.)
        & (presence.to(tl.int32, bitcast=True) == 0)
        & (frequency.to(tl.int32, bitcast=True) == 0)
    )
    if not neutral:
        count = tl.load(Histogram + safe * hist_stride + token, mask=inside, other=0)
        for idx in tl.static_range(MAX_PREFIX):
            if idx < prefix:
                cand = tl.load(Candidates + req_safe * candidate_stride + idx)
                count += ((token == cand) & (cand >= 0) & (cand < V)).to(tl.int32)
        adjusted = tl.where(score > 0, tl.math.div_rn(score, repetition), score * repetition)
        score = tl.where(count > 0, adjusted, score)
        score = score - (count > 0).to(tl.float32) * presence - count.to(tl.float32) * frequency
    score = tl.math.div_rn(score, tl.where(temperature > 0, temperature, 1.))
    if HAS_PACKED_GRAMMAR:
        word = tl.load(
            PackedGrammar + req_safe * packed_row_stride + prefix * packed_col_stride + token // 32,
            mask=inside, other=0,
        )
        score = tl.where(((word >> (token % 32)) & 1) != 0, score, -float("inf"))
    elif tl.load(GrammarEnabled + safe) != 0:
        if HAS_3D_GRAMMAR:
            word = tl.load(
                GrammarMask + safe * mask_row_stride + prefix * mask_col_stride + token // 32,
                mask=inside, other=0,
            )
        else:
            word = tl.load(GrammarMask + safe * mask_row_stride + token // 32, mask=inside, other=0)
        score = tl.where(((word >> (token % 32)) & 1) != 0, score, -float("inf"))
    tl.store(Scores + t * V + token, score, mask=inside)
    has_nan = tl.max((inside & (score != score)).to(tl.int32), 0)
    maximum = tl.where(has_nan != 0, float("nan"), tl.max(tl.where(inside, score, -float("inf")), 0))
    tl.store(BlockMax + t * BLOCKS + block, maximum)


@triton.jit
def _target_scores_compact_finish(
    BlockMax, Candidates, Slots, Generations, LiveRows, Generation, Status, TopK,
    Params, GrammarEnabled, GrammarMaskCount, TokenLimits, TokenRequests, QueryStartLoc,
    Maximum, CompactValid, PackedTopK, PackedTopP,
    candidate_stride, CAPACITY: tl.constexpr, BATCH: tl.constexpr, WIDTH: tl.constexpr,
    V: tl.constexpr, PREFIX_OFFSET: tl.constexpr, MAX_PREFIX: tl.constexpr,
    HAS_3D_GRAMMAR: tl.constexpr, GRAMMAR_ROWS: tl.constexpr, HAS_PACKED_GRAMMAR: tl.constexpr,
    HAS_TOKEN_LIMITS: tl.constexpr,
    BLOCKS: tl.constexpr, BLOCK_COUNT: tl.constexpr, RUNNING_STATE: tl.constexpr,
):
    t = tl.program_id(0).to(tl.int64)
    total_packed = tl.load(QueryStartLoc + BATCH).to(tl.int64)
    req = tl.load(TokenRequests + t).to(tl.int64)
    req_safe = tl.minimum(tl.maximum(req, 0), BATCH - 1)
    col = t - tl.load(QueryStartLoc + req_safe).to(tl.int64)
    compact_live = (t < total_packed) & (req >= 0) & (req < BATCH) & (col >= 0) & (col < WIDTH)
    if HAS_TOKEN_LIMITS:
        compact_live = compact_live & (col < tl.load(TokenLimits + req_safe).to(tl.int64))
    if not compact_live:
        tl.store(Maximum + t, 0.)
        tl.store(CompactValid + t, False)
        tl.store(PackedTopK + t, V)
        tl.store(PackedTopP + t, 1.0)
        return
    prefix = col + PREFIX_OFFSET
    block = tl.arange(0, BLOCK_COUNT)
    maxima = tl.load(BlockMax + t * BLOCKS + block, mask=block < BLOCKS, other=-float("inf"))
    has_nan = tl.max(((block < BLOCKS) & (maxima != maxima)).to(tl.int32), 0)
    maximum = tl.where(has_nan != 0, float("nan"), tl.max(maxima, 0))
    live_rows = tl.load(LiveRows)
    selected, slot, safe = _selected_row(Slots, Generations, Generation, live_rows, req_safe, CAPACITY, BATCH)
    sharing = tl.full((), 0, tl.int32)
    tile = tl.arange(0, 64)
    for base in range(0, BATCH, 64):
        other = base + tile
        in_b = other < BATCH
        other_slot = tl.load(Slots + other, mask=in_b, other=-1).to(tl.int64)
        other_safe = tl.minimum(tl.maximum(other_slot, 0), CAPACITY - 1)
        other_sel = (
            in_b
            & (other < live_rows)
            & (live_rows >= 0)
            & (live_rows <= BATCH)
            & (other_slot >= 0)
            & (other_slot < CAPACITY)
        )
        other_gen = tl.load(Generation + other_safe, mask=in_b, other=0)
        other_req_gen = tl.load(Generations + other, mask=in_b, other=1)
        sharing += tl.sum((other_sel & (other_gen == other_req_gen) & (other_slot == slot)).to(tl.int32), axis=0)
    live = selected & (sharing <= 1) & (tl.load(Status + safe) == RUNNING_STATE)
    prefix_valid = True
    for idx in tl.static_range(MAX_PREFIX):
        if idx < prefix:
            cand = tl.load(Candidates + req_safe * candidate_stride + idx)
            prefix_valid &= (cand >= 0) & (cand < V)
    finite = (maximum == maximum) & (tl.abs(maximum) < float("inf"))
    valid = live & prefix_valid & finite
    if HAS_TOKEN_LIMITS:
        valid &= col < tl.load(TokenLimits + req_safe).to(tl.int64)
    gram_en = tl.load(GrammarEnabled + safe) != 0
    if HAS_3D_GRAMMAR:
        cnt = tl.load(GrammarMaskCount + safe)
        valid &= (~gram_en) | ((prefix < cnt) & (cnt <= GRAMMAR_ROWS))
    elif not HAS_PACKED_GRAMMAR and WIDTH > 1:
        valid &= (~gram_en) | (prefix == 0)
    tl.store(Maximum + t, maximum)
    tl.store(CompactValid + t, valid)
    top_k = tl.load(TopK + safe)
    tl.store(PackedTopK + t, tl.where(top_k > 0, top_k, V))
    tl.store(PackedTopP + t, tl.load(Params + safe * 6 + 1))


@triton.jit
def _mask_invalid_scores(Scores, Valid, V: tl.constexpr, BLOCK: tl.constexpr):
    pid0 = tl.program_id(0)
    if tl.load(Valid + pid0) != 0:
        return
    block = tl.program_id(1)
    token = block * BLOCK + tl.arange(0, BLOCK)
    inside = token < V
    val = tl.where(token == 0, 0., -float("inf"))
    tl.store(Scores + pid0.to(tl.int64) * V + token, val, mask=inside)


@triton.jit
def _requested_logit_row_gather(
    Logits, SampleIndices, Requested, Slots, Live, Gathered,
    packed_rows,
    V: tl.constexpr, WIDTH: tl.constexpr, CAPACITY: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid0 = tl.program_id(0)
    block = tl.program_id(1)
    row = pid0 // WIDTH
    slot = tl.load(Slots + row).to(tl.int64)
    live = tl.load(Live)
    safe_slot = tl.minimum(tl.maximum(slot, 0), CAPACITY - 1)
    requested = (slot >= 0) & (slot < CAPACITY) & (row < live) & (tl.load(Requested + safe_slot) != 0)
    if not requested:
        return
    source = tl.load(SampleIndices + pid0).to(tl.int64)
    source = tl.minimum(tl.maximum(source, 0), packed_rows - 1)
    ids = block * BLOCK + tl.arange(0, BLOCK)
    inside = ids < V
    values = tl.load(Logits + source * V + ids, mask=inside)
    tl.store(Gathered + pid0.to(tl.int64) * V + ids, values, mask=inside)


@triton.jit
def _validate_probabilities_blocks(
    Probs, Limits, BlockValid, BlockMass, BlockScales,
    COLUMNS: tl.constexpr, V: tl.constexpr,
    LIMITED: tl.constexpr, LIMIT_OFFSET: tl.constexpr,
    BLOCK: tl.constexpr, BLOCKS: tl.constexpr,
    HAS_BLOCK_SCALES: tl.constexpr = False,
    SCALE_BLOCK: tl.constexpr = MARKOV_SCALE_BLOCK,
    SCALE_BLOCKS: tl.constexpr = 1,
):
    pid0 = tl.program_id(0)
    block = tl.program_id(1)
    row = pid0 // COLUMNS
    col = pid0 % COLUMNS
    if LIMITED:
        limit = tl.load(Limits + row)
        if col >= limit - LIMIT_OFFSET:
            tl.store(BlockValid + pid0 * BLOCKS + block, 1)
            tl.store(BlockMass + pid0 * BLOCKS + block,
                     tl.full((), 1.0, tl.float32) if block == 0 else tl.full((), 0.0, tl.float32))
            return
    token = block * BLOCK + tl.arange(0, BLOCK)
    inside = token < V
    val = tl.load(Probs + pid0.to(tl.int64) * V + token, mask=inside, other=0.0).to(tl.float32)
    if HAS_BLOCK_SCALES:
        scale_idx = token // SCALE_BLOCK
        scale = tl.load(
            BlockScales + pid0.to(tl.int64) * SCALE_BLOCKS + scale_idx,
            mask=inside & (scale_idx < SCALE_BLOCKS),
            other=0.0,
        ).to(tl.float32)
        raw_ok = (val == val) & (val < float("inf")) & (val >= 0.0)
        scale_ok = (scale == scale) & (scale < float("inf")) & (scale >= 0.0)
        val = val * scale
        finite_nonneg = raw_ok & scale_ok & (val == val) & (val < float("inf")) & (val >= 0.0)
    else:
        finite_nonneg = (val == val) & (val < float("inf")) & (val >= 0.0)
    ok = tl.min(tl.where(inside, finite_nonneg.to(tl.int32), 1), 0)
    mass = tl.sum(tl.where(inside, val, 0.0), 0)
    tl.store(BlockValid + pid0 * BLOCKS + block, ok)
    tl.store(BlockMass + pid0 * BLOCKS + block, mass)


@triton.jit
def _validate_probabilities_finish(
    BlockValid, BlockMass, Valid,
    COLUMNS: tl.constexpr, BLOCKS: tl.constexpr, BLOCK_COUNT: tl.constexpr,
):
    row = tl.program_id(0)
    part = tl.arange(0, BLOCK_COUNT)
    inside = part < BLOCKS
    row_ok = tl.load(Valid + row) != 0
    for col in tl.static_range(COLUMNS):
        base = (row * COLUMNS + col) * BLOCKS + part
        bvalid = tl.load(BlockValid + base, mask=inside, other=1)
        bmass = tl.load(BlockMass + base, mask=inside, other=0.0)
        entries_ok = tl.min(bvalid, 0) != 0
        mass = tl.sum(bmass, 0)
        mass_ok = (mass == mass) & (tl.abs(mass) < float("inf")) & (tl.abs(mass - 1.0) <= 1e-4)
        row_ok = row_ok & entries_ok & mass_ok
    tl.store(Valid + row, row_ok)


@triton.jit
def _mark_compact_target_used(
    SampleIndices, SampleLimits, TokenLimits, CompactUsed,
    BATCH: tl.constexpr, COMPACT_ROWS: tl.constexpr, WIDTH: tl.constexpr,
    LIMITED: tl.constexpr, BLOCK: tl.constexpr,
):
    pid = (tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)).to(tl.int64)
    inside = pid < BATCH * WIDTH
    row = pid // WIDTH
    col = pid % WIDTH
    row_safe = tl.minimum(row, BATCH - 1)
    used = inside & (col < tl.load(SampleLimits + row_safe, mask=inside, other=0).to(tl.int64))
    if LIMITED:
        used = used & (col < tl.load(TokenLimits + row_safe, mask=inside, other=0).to(tl.int64))
    idx = tl.load(SampleIndices + pid, mask=inside, other=-1).to(tl.int64)
    used = used & (idx >= 0) & (idx < COMPACT_ROWS)
    tl.store(CompactUsed + idx, tl.full((BLOCK,), 1, dtype=tl.int32), mask=used)


@triton.jit
def _validate_compact_target_blocks(
    Probs, CompactCounts, BlockValid, BlockMass,
    V: tl.constexpr, BLOCK: tl.constexpr, BLOCKS: tl.constexpr,
):
    t = tl.program_id(0).to(tl.int64)
    block = tl.program_id(1)
    if tl.load(CompactCounts + t) <= 0:
        tl.store(BlockValid + t * BLOCKS + block, 1)
        tl.store(BlockMass + t * BLOCKS + block,
                 tl.full((), 1.0, tl.float32) if block == 0 else tl.full((), 0.0, tl.float32))
        return
    token = block * BLOCK + tl.arange(0, BLOCK)
    inside = token < V
    val = tl.load(Probs + t * V + token, mask=inside, other=0.0)
    finite_nonneg = (val == val) & (val < float("inf")) & (val >= 0.0)
    ok = tl.min(tl.where(inside, finite_nonneg.to(tl.int32), 1), 0)
    mass = tl.sum(tl.where(inside, val, 0.0), 0)
    tl.store(BlockValid + t * BLOCKS + block, ok)
    tl.store(BlockMass + t * BLOCKS + block, mass)


@triton.jit
def _validate_compact_target_finish(
    BlockValid, BlockMass, SampleIndices, SampleLimits, TokenLimits, Valid,
    COMPACT_ROWS: tl.constexpr, WIDTH: tl.constexpr, LIMITED: tl.constexpr,
    BLOCKS: tl.constexpr, BLOCK_COUNT: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    part = tl.arange(0, BLOCK_COUNT)
    inside = part < BLOCKS
    row_ok = tl.load(Valid + row) != 0
    samp_lim = tl.load(SampleLimits + row).to(tl.int64)
    tok_lim = tl.load(TokenLimits + row).to(tl.int64) if LIMITED else WIDTH
    for col in tl.static_range(WIDTH):
        active_col = col < tok_lim
        idx = tl.load(SampleIndices + row * WIDTH + col).to(tl.int64)
        in_packed = (col < samp_lim) & (idx >= 0) & (idx < COMPACT_ROWS)
        safe_idx = tl.minimum(tl.maximum(idx, 0), COMPACT_ROWS - 1)
        base = safe_idx * BLOCKS + part
        mask = inside & active_col & in_packed
        bvalid = tl.load(BlockValid + base, mask=mask, other=1)
        bmass = tl.load(BlockMass + base, mask=mask, other=0.0)
        entries_ok = tl.min(bvalid, 0) != 0
        mass = tl.sum(bmass, 0)
        mass_ok = (mass == mass) & (tl.abs(mass) < float("inf")) & (tl.abs(mass - 1.0) <= 1e-4)
        row_ok = row_ok & ((~active_col) | (in_packed & entries_ok & mass_ok))
    tl.store(Valid + row, row_ok)


@triton.jit
def _expand_compact_probabilities(
    CompactProbs, Output, Valid, SampleIndices, SampleLimits, TokenLimits, Dummy,
    COMPACT_ROWS: tl.constexpr, WIDTH: tl.constexpr, VOCAB: tl.constexpr,
    LIMITED: tl.constexpr, HAS_DUMMY: tl.constexpr, BLOCK: tl.constexpr,
):
    pid0 = tl.program_id(0).to(tl.int64)
    block = tl.program_id(1)
    row = pid0 // WIDTH
    col = pid0 % WIDTH
    used = (tl.load(Valid + row) != 0) & (col < tl.load(SampleLimits + row).to(tl.int64))
    if LIMITED:
        used = used & (col < tl.load(TokenLimits + row).to(tl.int64))
    idx = tl.load(SampleIndices + pid0).to(tl.int64)
    used = used & (idx >= 0) & (idx < COMPACT_ROWS)
    token = block * BLOCK + tl.arange(0, BLOCK)
    inside = token < VOCAB
    if used:
        val = tl.load(CompactProbs + idx * VOCAB + token, mask=inside, other=0.0)
    elif HAS_DUMMY:
        val = tl.load(Dummy + token, mask=inside, other=0.0)
    else:
        val = (token == 0).to(tl.float32)
    tl.store(Output + pid0 * VOCAB + token, val, mask=inside)


_VERIFY_CHAIN_BLOCK = 4096


@triton.jit
def _philox4x32_10(c0, c1, c2, c3, k0, k1):
    m0 = tl.full((), 0xD2511F53, tl.uint32)
    m1 = tl.full((), 0xCD9E8D57, tl.uint32)
    w0 = tl.full((), 0x9E3779B9, tl.uint32)
    w1 = tl.full((), 0xBB67AE85, tl.uint32)
    for _ in tl.static_range(10):
        hi0 = tl.math.umulhi(m0, c0)
        lo0 = m0 * c0
        hi1 = tl.math.umulhi(m1, c2)
        lo1 = m1 * c2
        c0 = hi1 ^ c1 ^ k0
        c1 = lo1
        c2 = hi0 ^ c3 ^ k1
        c3 = lo0
        k0 = k0 + w0
        k1 = k1 + w1
    return c0, c1, c2, c3


@triton.jit
def _curand_philox_uniform_at(seed_u64, off_u64, draw_idx):
    """Return the draw_idx-th curand_uniform from curand_init(seed, 0, offset)."""
    total = off_u64 + draw_idx.to(tl.uint64)
    carry = (total < off_u64).to(tl.uint32)
    block = total >> tl.full((), 2, tl.uint64)
    c0 = block.to(tl.uint32)
    c1 = (block >> tl.full((), 32, tl.uint64)).to(tl.uint32) | (carry << tl.full((), 30, tl.uint32))
    zero = tl.full((), 0, tl.uint32)
    k0 = seed_u64.to(tl.uint32)
    k1 = (seed_u64 >> tl.full((), 32, tl.uint64)).to(tl.uint32)
    r0, r1, r2, r3 = _philox4x32_10(c0, c1, zero, zero, k0, k1)
    lane = (total & tl.full((), 3, tl.uint64)).to(tl.uint32)
    word = tl.where(lane == 0, r0, tl.where(lane == 1, r1, tl.where(lane == 2, r2, r3)))
    inv = tl.full((), 2.3283064365386963e-10, tl.float32)
    half_inv = tl.full((), 1.1641532182693481e-10, tl.float32)
    return tl.math.fma(word.to(tl.float32), inv, half_inv)


@triton.jit
def _verify_chain_prefix_kernel(
    DraftProbs, DraftBlockScales, TargetProbs, SafeIds, Valid, SampleIndices, SampleLimits, TokenLimits, Dummy,
    Seeds, Offsets, OutPos, OutU, OutIndAccepted, OutEmitted,
    OutTokens, OutAccepted, OutProposed, OutOffered, OutRngInc, OutSurvival,
    COMPACT_ROWS: tl.constexpr, WIDTH: tl.constexpr, VOCAB: tl.constexpr, DRAW_RES: tl.constexpr,
    COMPACT_TARGET: tl.constexpr, LIMITED: tl.constexpr, HAS_DUMMY: tl.constexpr,
    HAS_DRAFT_SCALES: tl.constexpr = False,
    DRAFT_SCALE_BLOCK: tl.constexpr = MARKOV_SCALE_BLOCK,
    DRAFT_SCALE_BLOCKS: tl.constexpr = 1,
):
    b = tl.program_id(0).to(tl.int64)
    num_spec: tl.constexpr = WIDTH - 1
    tok_lim = tl.load(TokenLimits + b).to(tl.int64) if LIMITED else tl.full((), WIDTH, tl.int64)
    if LIMITED:
        offered = tl.minimum(tl.maximum(tok_lim.to(tl.int32) - 1, 0), num_spec)
    else:
        offered = tl.full((), num_spec, tl.int32)
    tl.store(OutOffered + b, offered)
    row_valid = tl.load(Valid + b) != 0
    if not row_valid:
        if HAS_DUMMY:
            p0 = tl.load(Dummy)
            all_acc = tl.where(p0 > 0.0, tl.full((), num_spec, tl.int32), tl.full((), 0, tl.int32))
        else:
            all_acc = tl.full((), num_spec, tl.int32)
        tl.store(OutPos + b, tl.full((), -1, tl.int32))
        tl.store(OutU + b, tl.full((), 0.0, tl.float32))
        tl.store(OutIndAccepted + b, all_acc)
        tl.store(OutEmitted + b, all_acc)
        tl.store(OutAccepted + b, tl.full((), 0, tl.int32))
        tl.store(OutProposed + b, tl.full((), 0, tl.int32))
        tl.store(OutRngInc + b, tl.full((), 0, tl.int64))
        for i in tl.static_range(WIDTH):
            tl.store(OutTokens + b * WIDTH + i, tl.full((), -1, tl.int64))
        for i in tl.static_range(num_spec):
            tl.store(OutSurvival + b * num_spec + i, tl.full((), -1.0, tl.float32))
        return

    seed = tl.load(Seeds + b).to(tl.uint64)
    off = tl.load(Offsets + b).to(tl.uint64)
    samp_lim = tl.load(SampleLimits + b).to(tl.int64) if COMPACT_TARGET else tl.full((), WIDTH, tl.int64)
    pos = tl.full((), num_spec, tl.int32)
    rejected = tl.full((), 0, tl.int32)
    ind_acc = tl.full((), 0, tl.int32)
    draw = tl.full((), 0, tl.int32)
    surv = tl.full((), 1.0, tl.float32)

    for i in tl.static_range(num_spec):
        raw_did = tl.load(SafeIds + b * num_spec + i).to(tl.int64)
        did = tl.minimum(tl.maximum(raw_did, 0), VOCAB - 1)
        draft_used = (i < tok_lim - 1) if LIMITED else tl.full((), 1, tl.int1)
        if draft_used:
            p = tl.load(DraftProbs + (b * num_spec + i) * VOCAB + did).to(tl.float32)
            if HAS_DRAFT_SCALES:
                p = p * tl.load(
                    DraftBlockScales + (b * num_spec + i) * DRAFT_SCALE_BLOCKS + (did // DRAFT_SCALE_BLOCK)
                ).to(tl.float32)
        elif HAS_DUMMY:
            p = tl.load(Dummy + did)
        else:
            p = (did == 0).to(tl.float32)

        t_used = (i < samp_lim) if COMPACT_TARGET else tl.full((), 1, tl.int1)
        if LIMITED:
            t_used = t_used & (i < tok_lim)
        if COMPACT_TARGET:
            t_idx = tl.load(SampleIndices + b * WIDTH + i).to(tl.int64)
            t_used = t_used & (t_idx >= 0) & (t_idx < COMPACT_ROWS)
            safe_t_idx = tl.where(t_used, t_idx, 0)
        else:
            safe_t_idx = b * WIDTH + i
        if t_used:
            q = tl.load(TargetProbs + safe_t_idx * VOCAB + did)
        elif HAS_DUMMY:
            q = tl.load(Dummy + did)
        else:
            q = (did == 0).to(tl.float32)

        ratio = tl.where(p > 0.0, tl.minimum(tl.math.div_rn(q, p), 1.0), (q > 0.0).to(tl.float32))
        surv = surv * ratio
        tl.store(OutSurvival + b * num_spec + i, surv)

        u = _curand_philox_uniform_at(seed, off, draw)
        draw = draw + 1
        acc = ((p > 0.0) & (q >= p)) | (u * p < q)
        first_reject = (rejected == 0) & (~acc)
        keep_draft = (rejected == 0) & acc
        pos = tl.where(first_reject, tl.full((), i, tl.int32), pos)
        rejected = tl.where(first_reject, tl.full((), 1, tl.int32), rejected)
        # Match ChainSpeculativeSampling's second-loop draw discard at i == pos.
        draw = draw + first_reject.to(tl.int32)
        ind_acc = ind_acc + acc.to(tl.int32)
        tl.store(OutTokens + b * WIDTH + i, tl.where(keep_draft, did, tl.full((), -1, tl.int64)))

    tl.store(OutTokens + b * WIDTH + num_spec, tl.full((), -1, tl.int64))
    u_corr = _curand_philox_uniform_at(seed, off, draw)
    accepted = tl.minimum(pos, offered) if LIMITED else pos
    tl.store(OutPos + b, pos)
    tl.store(OutU + b, u_corr)
    tl.store(OutIndAccepted + b, ind_acc)
    tl.store(OutEmitted + b, pos)
    tl.store(OutAccepted + b, accepted)
    tl.store(OutProposed + b, accepted + 1)
    tl.store(OutRngInc + b, tl.full((), DRAW_RES, tl.int64))


@triton.jit
def _verify_chain_residual_sum_kernel(
    DraftProbs, DraftBlockScales, TargetProbs, SampleIndices, SampleLimits, TokenLimits, Dummy,
    Pos, TileSums, TileLast,
    COMPACT_ROWS: tl.constexpr, WIDTH: tl.constexpr, VOCAB: tl.constexpr,
    CHUNKS: tl.constexpr, BLOCK: tl.constexpr,
    COMPACT_TARGET: tl.constexpr, LIMITED: tl.constexpr, HAS_DUMMY: tl.constexpr,
    HAS_DRAFT_SCALES: tl.constexpr = False,
    DRAFT_SCALE_BLOCK: tl.constexpr = MARKOV_SCALE_BLOCK,
    DRAFT_SCALE_BLOCKS: tl.constexpr = 1,
):
    b = tl.program_id(0).to(tl.int64)
    c = tl.program_id(1).to(tl.int64)
    pos = tl.load(Pos + b).to(tl.int64)
    if pos < 0:
        return
    num_spec: tl.constexpr = WIDTH - 1
    tok = c * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
    inside = tok < VOCAB
    tok_lim = tl.load(TokenLimits + b).to(tl.int64) if LIMITED else tl.full((), WIDTH, tl.int64)
    samp_lim = tl.load(SampleLimits + b).to(tl.int64) if COMPACT_TARGET else tl.full((), WIDTH, tl.int64)
    t_used = (pos < samp_lim) if COMPACT_TARGET else tl.full((), 1, tl.int1)
    if LIMITED:
        t_used = t_used & (pos < tok_lim)
    if COMPACT_TARGET:
        t_idx = tl.load(SampleIndices + b * WIDTH + pos).to(tl.int64)
        t_used = t_used & (t_idx >= 0) & (t_idx < COMPACT_ROWS)
        safe_t_idx = tl.where(t_used, t_idx, 0)
    else:
        safe_t_idx = b * WIDTH + pos
    if t_used:
        q = tl.load(TargetProbs + safe_t_idx * VOCAB + tok, mask=inside, other=0.0)
    elif HAS_DUMMY:
        q = tl.load(Dummy + tok, mask=inside, other=0.0)
    else:
        q = (tok == 0).to(tl.float32)
    if pos < num_spec:
        d_used = (pos < tok_lim - 1) if LIMITED else tl.full((), 1, tl.int1)
        if d_used:
            p = tl.load(DraftProbs + (b * num_spec + pos) * VOCAB + tok, mask=inside, other=0.0).to(tl.float32)
            if HAS_DRAFT_SCALES:
                p = p * tl.load(
                    DraftBlockScales + (b * num_spec + pos) * DRAFT_SCALE_BLOCKS + (tok // DRAFT_SCALE_BLOCK),
                    mask=inside,
                    other=0.0,
                ).to(tl.float32)
        elif HAS_DUMMY:
            p = tl.load(Dummy + tok, mask=inside, other=0.0)
        else:
            p = (tok == 0).to(tl.float32)
        diff = tl.maximum(q - p, 0.0)
    else:
        diff = tl.maximum(q, 0.0)
    diff = tl.where(inside, diff, 0.0)
    tl.store(TileSums + b * CHUNKS + c, tl.sum(diff, axis=0))
    tl.store(TileLast + b * CHUNKS + c, tl.max(tl.where(diff > 0.0, tok.to(tl.int32), -1), axis=0))


@triton.jit
def _verify_chain_residual_sample_kernel(
    DraftProbs, DraftBlockScales, TargetProbs, SampleIndices, SampleLimits, TokenLimits, Dummy,
    Pos, UCorr, TileSums, TileLast, OutTokens,
    COMPACT_ROWS: tl.constexpr, WIDTH: tl.constexpr, VOCAB: tl.constexpr,
    CHUNKS: tl.constexpr, CHUNKS_PAD: tl.constexpr, BLOCK: tl.constexpr,
    COMPACT_TARGET: tl.constexpr, LIMITED: tl.constexpr, HAS_DUMMY: tl.constexpr,
    HAS_DRAFT_SCALES: tl.constexpr = False,
    DRAFT_SCALE_BLOCK: tl.constexpr = MARKOV_SCALE_BLOCK,
    DRAFT_SCALE_BLOCKS: tl.constexpr = 1,
):
    b = tl.program_id(0).to(tl.int64)
    pos = tl.load(Pos + b).to(tl.int64)
    if pos < 0:
        return
    num_spec: tl.constexpr = WIDTH - 1
    ci = tl.arange(0, CHUNKS_PAD)
    cm = ci < CHUNKS
    ts = tl.load(TileSums + b * CHUNKS + ci, mask=cm, other=0.0)
    tlast = tl.load(TileLast + b * CHUNKS + ci, mask=cm, other=-1)
    csum = tl.cumsum(ts, axis=0)
    total = tl.sum(ts, axis=0)
    u = tl.load(UCorr + b) * total
    gt = cm & (csum > u) & (ts > 0.0)
    chosen_c = tl.min(tl.where(gt, ci, CHUNKS), axis=0)
    if chosen_c >= CHUNKS:
        tl.store(OutTokens + b * WIDTH + pos, tl.max(tlast, axis=0).to(tl.int64))
        return
    prefix_before = tl.sum(tl.where(ci < chosen_c, ts, 0.0), axis=0)
    tok = chosen_c.to(tl.int64) * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
    inside = tok < VOCAB
    tok_lim = tl.load(TokenLimits + b).to(tl.int64) if LIMITED else tl.full((), WIDTH, tl.int64)
    samp_lim = tl.load(SampleLimits + b).to(tl.int64) if COMPACT_TARGET else tl.full((), WIDTH, tl.int64)
    t_used = (pos < samp_lim) if COMPACT_TARGET else tl.full((), 1, tl.int1)
    if LIMITED:
        t_used = t_used & (pos < tok_lim)
    if COMPACT_TARGET:
        t_idx = tl.load(SampleIndices + b * WIDTH + pos).to(tl.int64)
        t_used = t_used & (t_idx >= 0) & (t_idx < COMPACT_ROWS)
        safe_t_idx = tl.where(t_used, t_idx, 0)
    else:
        safe_t_idx = b * WIDTH + pos
    if t_used:
        q = tl.load(TargetProbs + safe_t_idx * VOCAB + tok, mask=inside, other=0.0)
    elif HAS_DUMMY:
        q = tl.load(Dummy + tok, mask=inside, other=0.0)
    else:
        q = (tok == 0).to(tl.float32)
    if pos < num_spec:
        d_used = (pos < tok_lim - 1) if LIMITED else tl.full((), 1, tl.int1)
        if d_used:
            p = tl.load(DraftProbs + (b * num_spec + pos) * VOCAB + tok, mask=inside, other=0.0).to(tl.float32)
            if HAS_DRAFT_SCALES:
                p = p * tl.load(
                    DraftBlockScales + (b * num_spec + pos) * DRAFT_SCALE_BLOCKS + (tok // DRAFT_SCALE_BLOCK),
                    mask=inside,
                    other=0.0,
                ).to(tl.float32)
        elif HAS_DUMMY:
            p = tl.load(Dummy + tok, mask=inside, other=0.0)
        else:
            p = (tok == 0).to(tl.float32)
        diff = tl.maximum(q - p, 0.0)
    else:
        diff = tl.maximum(q, 0.0)
    diff = tl.where(inside, diff, 0.0)
    local_csum = prefix_before + tl.cumsum(diff, axis=0)
    hit = inside & (diff > 0.0) & (local_csum > u)
    sampled = tl.min(tl.where(hit, tok.to(tl.int32), VOCAB), axis=0)
    if sampled >= VOCAB:
        chunk_last = tl.max(tl.where(inside & (diff > 0.0), tok.to(tl.int32), -1), axis=0)
        sampled = tl.where(chunk_last >= 0, chunk_last, tl.max(tlast, axis=0))
    tl.store(OutTokens + b * WIDTH + pos, sampled.to(tl.int64))


@triton.jit
def _fused_speculative_commit_kernel(
    RGeneration, RStatus, RError, RConsumed, RGenerated, RPending, RMaxNew,
    REosIds, REosCount, RRngCounter, RHistogram,
    History, RngGen, RngOff, TokenLimits, Records, Survival, Frame, Sequence, AccSurvival,
    Slots, Generations, LiveRows, Inputs,
    AccTokenIds, AccProposed, AccAccepted, AccOffered, AccValid, AccRngInc,
    OutEmittedIds, OutCommittedInputIds, OutEmittedCount, OutAcceptedCount,
    OutAcceptedDrafts, OutCommitColumn, OutConsumedBefore, OutGeneratedBefore, OutHistoryBefore,
    OutConsumedAfter, OutHistoryAfter,
    consumed_stride, counter_stride, hist_row_stride,
    BATCH: tl.constexpr, CAPACITY: tl.constexpr, WIDTH: tl.constexpr,
    TOKEN_CAPACITY: tl.constexpr, VERIFICATION_WIDTH: tl.constexpr,
    VOCAB_SIZE: tl.constexpr, EOS_WIDTH: tl.constexpr, DRAFT_CONTEXT_LAG: tl.constexpr,
    HAS_HISTORY: tl.constexpr, HAS_RNG: tl.constexpr, HAS_TOKEN_LIMITS: tl.constexpr,
    HAS_RECORDS: tl.constexpr, HAS_SURVIVAL: tl.constexpr, STAGE_POOL_STATE: tl.constexpr,
    BLOCK_B: tl.constexpr, BLOCK_C: tl.constexpr, BLOCK_W: tl.constexpr,
    RUNNING_STATE: tl.constexpr, FINISHED_STATE: tl.constexpr, ERROR_STATE: tl.constexpr,
    ERR_INVALID_DIST: tl.constexpr, ERR_DUP_SLOT: tl.constexpr, ERR_INVALID_SPEC: tl.constexpr,
):
    r = tl.arange(0, BLOCK_B).to(tl.int64)
    w = tl.arange(0, BLOCK_W).to(tl.int64)
    rm = r < BATCH
    wm = w < WIDTH
    rwm = rm[:, None] & wm[None, :]
    live_cnt = tl.load(LiveRows).to(tl.int64)
    slot = tl.load(Slots + r, mask=rm, other=-1).to(tl.int64)
    safe = tl.minimum(tl.maximum(slot, 0), CAPACITY - 1)
    gen_req = tl.load(Generations + r, mask=rm, other=0)
    r_gen = tl.load(RGeneration + safe, mask=rm, other=0)
    selected = (
        rm
        & (r < live_cnt)
        & (live_cnt >= 0)
        & (live_cnt <= BATCH)
        & (slot >= 0)
        & (slot < CAPACITY)
        & (r_gen == gen_req)
    )
    # Snapshot pre-commit request state for every row before any slot is mutated.
    consumed_before = tl.load(RConsumed + safe * consumed_stride, mask=rm, other=0)
    generated_before = tl.load(RGenerated + safe, mask=rm, other=0)
    tl.store(OutConsumedBefore + r, consumed_before, mask=rm)
    tl.store(OutGeneratedBefore + r, generated_before, mask=rm)
    zero_b = tl.zeros((BLOCK_B,), dtype=tl.int64)
    neg1_b = tl.full((BLOCK_B,), -1, dtype=tl.int64)
    if HAS_HISTORY:
        h0_before = tl.load(History + safe * hist_row_stride, mask=rm, other=0)
        h1_before = tl.load(History + safe * hist_row_stride + 1, mask=rm, other=0)
        tl.store(OutHistoryBefore + r * 2, h0_before, mask=rm)
        tl.store(OutHistoryBefore + r * 2 + 1, h1_before, mask=rm)
    else:
        tl.store(OutHistoryBefore + r * 2, zero_b, mask=rm)
        tl.store(OutHistoryBefore + r * 2 + 1, zero_b, mask=rm)

    matches = selected[:, None] & selected[None, :] & (slot[:, None] == slot[None, :])
    count = tl.sum(matches.to(tl.int32), axis=1)
    src_row = tl.max(tl.where(matches, r[None, :], 0), axis=1)
    leader = selected & (src_row == r)

    proposed = tl.load(AccProposed + src_row, mask=rm, other=0).to(tl.int64)
    accepted = tl.load(AccAccepted + src_row, mask=rm, other=0).to(tl.int64)
    offered = tl.load(AccOffered + src_row, mask=rm, other=0).to(tl.int64)
    dist_valid = tl.load(AccValid + src_row, mask=rm, other=0) != 0
    increment = tl.load(AccRngInc + src_row, mask=rm, other=0)
    status_before = tl.load(RStatus + safe, mask=rm, other=0)
    error_before = tl.load(RError + safe, mask=rm, other=0)
    pending_before = tl.load(RPending + safe, mask=rm, other=0)
    max_new = tl.load(RMaxNew + safe, mask=rm, other=0)
    counter_before = tl.load(RRngCounter + safe * counter_stride, mask=rm, other=0).to(tl.int64)
    if HAS_RNG:
        rng_off_before = tl.load(RngOff + safe, mask=rm, other=0)
        rng_gen_before = tl.load(RngGen + safe, mask=rm, other=0)

    ids = tl.load(AccTokenIds + src_row[:, None] * WIDTH + w[None, :], mask=rwm, other=0)
    inps = tl.load(Inputs + src_row[:, None] * WIDTH + w[None, :], mask=rwm, other=0)
    inp0 = tl.sum(tl.where(w[None, :] == 0, inps, 0), axis=1)

    remaining = tl.maximum(max_new - generated_before, 0)
    enabled = (count == 1) & (status_before == RUNNING_STATE) & (remaining > 0)
    in_prop = w[None, :] < proposed[:, None]
    tok_valid = ((ids >= 0) & (ids < VOCAB_SIZE)) | (~in_prop) | (~wm[None, :])
    inp_valid = ((inps >= 0) & (inps < VOCAB_SIZE)) | (~in_prop) | (~wm[None, :])
    tok_ok = tl.min(tok_valid.to(tl.int32), axis=1) != 0
    inp_ok = tl.min(inp_valid.to(tl.int32), axis=1) != 0
    inc_ok = (increment >= 0) if HAS_RNG else (increment == 0)
    framing_valid = (
        (offered >= 0)
        & (offered <= WIDTH - 1)
        & (pending_before >= 0)
        & (pending_before < VOCAB_SIZE)
        & (inp0 == pending_before)
        & tok_ok
        & inp_ok
        & inc_ok
    )
    if WIDTH > 1:
        next_in_bounds = w[None, :] < WIDTH - 1
        inps_next = tl.load(
            Inputs + src_row[:, None] * WIDTH + (w[None, :] + 1),
            mask=rm[:, None] & next_in_bounds,
            other=0,
        )
        chain_match = (ids == inps_next) | (~(w[None, :] < accepted[:, None])) | (~next_in_bounds)
        framing_valid = framing_valid & (tl.min(chain_match.to(tl.int32), axis=1) != 0)
    if HAS_TOKEN_LIMITS:
        limits = tl.load(TokenLimits + src_row, mask=rm, other=0).to(tl.int64)
        framing_valid = framing_valid & (limits >= 1) & (limits <= WIDTH)

    # Sentinel WIDTH + 1 distinguishes an EOS match at the final column from no EOS match.
    eos_match = tl.zeros((BLOCK_B, BLOCK_W), dtype=tl.int1)
    if EOS_WIDTH > 0:
        eos_cnt = tl.load(REosCount + safe, mask=rm, other=0)
        max_eos = tl.maximum(tl.minimum(tl.max(eos_cnt, axis=0), EOS_WIDTH), 0)
        for e in range(max_eos):
            ev = e < eos_cnt
            etok = tl.load(REosIds + safe * EOS_WIDTH + e, mask=rm & ev, other=0)
            eos_match = eos_match | (ev[:, None] & (ids == etok[:, None]))
    eos_pos = tl.min(tl.where(eos_match & in_prop & wm[None, :], w[None, :] + 1, WIDTH + 1), axis=1)

    shape_valid = (
        framing_valid
        & (proposed >= 1)
        & (proposed <= WIDTH)
        & (accepted == proposed - 1)
        & (offered >= accepted)
    )
    valid = dist_valid & shape_valid
    live = enabled & valid
    emitted = tl.minimum(tl.minimum(proposed, remaining), eos_pos)
    if HAS_TOKEN_LIMITS:
        emitted = tl.minimum(emitted, limits)
    emitted = tl.where(live, emitted, 0)
    emitted_drafts = tl.minimum(tl.maximum(accepted, 0), emitted)
    pend_idx = tl.minimum(tl.maximum(emitted - 1, 0), WIDTH - 1)
    pending = tl.sum(tl.where(w[None, :] == pend_idx[:, None], ids, 0), axis=1)
    consumed = consumed_before + emitted
    generated = generated_before + emitted
    terminal = (generated >= max_new) | (eos_pos <= emitted)
    failed = enabled & (~valid)
    duplicate = count > 1
    finished = (count == 1) & (status_before == RUNNING_STATE) & (terminal | (remaining == 0))
    status = tl.where(duplicate | failed, ERROR_STATE, tl.where(finished, FINISHED_STATE, status_before))
    zero_proposal = (proposed == 0) & (accepted == 0)
    spec_valid = tl.where(dist_valid, shape_valid, framing_valid & (shape_valid | zero_proposal))
    failed_error = tl.where(spec_valid, ERR_INVALID_DIST, ERR_INVALID_SPEC)
    error = tl.where(duplicate, ERR_DUP_SLOT, tl.where(failed, failed_error, error_before))
    pending_out = tl.where(emitted > 0, pending, pending_before)
    counter_new = counter_before + emitted
    if HAS_HISTORY:
        inp_m1 = tl.sum(tl.where(w[None, :] == pend_idx[:, None], inps, 0), axis=1)
        m2_idx = tl.minimum(tl.maximum(emitted - 2, 0), WIDTH - 1)
        inp_m2 = tl.sum(tl.where(w[None, :] == m2_idx[:, None], inps, 0), axis=1)
        h0_emitted = tl.where(emitted == 1, h1_before, inp_m2)
        h0_new = tl.where(emitted == 0, h0_before, h0_emitted)
        h1_new = tl.where(emitted == 0, h1_before, inp_m1)
    if HAS_RNG:
        rng_base = tl.where(rng_gen_before == r_gen, rng_off_before, 0)
        advance = (emitted > 0) & (increment > 0)
        rng_off_new = tl.where(advance, rng_base + increment, rng_off_before)
        rng_gen_new = tl.where(advance, r_gen, rng_gen_before)

    # Emit disjoint per-row outputs before the barrier so inputs and selection masks end their lifetimes early.
    in_emit = w[None, :] < emitted[:, None]
    take = selected[:, None] & in_emit
    emitted_i32 = tl.where(selected, emitted, 0).to(tl.int32)
    tl.store(OutEmittedIds + r[:, None] * WIDTH + w[None, :], tl.where(take, ids, -1), mask=rwm)
    tl.store(OutCommittedInputIds + r[:, None] * WIDTH + w[None, :], tl.where(take, inps, -1), mask=rwm)
    tl.store(OutEmittedCount + r, emitted_i32, mask=rm)
    tl.store(OutAcceptedCount + r, emitted_i32, mask=rm)
    tl.store(OutAcceptedDrafts + r, tl.where(selected, emitted_drafts, 0).to(tl.int32), mask=rm)
    tl.store(OutCommitColumn + r, tl.where(selected, emitted - 1, -1).to(tl.int32), mask=rm)

    # All warps must finish reading pre-commit request state before any leader updates a slot.
    tl.debug_barrier()

    if STAGE_POOL_STATE:
        tl.store(OutConsumedAfter + safe, consumed, mask=leader)
    else:
        tl.store(RConsumed + safe * consumed_stride, consumed, mask=leader)
    tl.store(RGenerated + safe, generated, mask=leader)
    tl.store(RPending + safe, pending_out, mask=leader)
    tl.store(RRngCounter + safe * counter_stride, counter_new.to(RRngCounter.dtype.element_ty), mask=leader)
    tl.store(RStatus + safe, status.to(tl.int32), mask=leader)
    tl.store(RError + safe, error.to(tl.int32), mask=leader)
    if HAS_HISTORY:
        if STAGE_POOL_STATE:
            tl.store(OutHistoryAfter + safe * 2, h0_new, mask=leader)
            tl.store(OutHistoryAfter + safe * 2 + 1, h1_new, mask=leader)
        else:
            tl.store(History + safe * hist_row_stride, h0_new, mask=leader)
            tl.store(History + safe * hist_row_stride + 1, h1_new, mask=leader)
    if HAS_RNG:
        tl.store(RngOff + safe, rng_off_new, mask=leader)
        tl.store(RngGen + safe, rng_gen_new, mask=leader)
    tok_clamped = tl.minimum(tl.maximum(ids, 0), VOCAB_SIZE - 1)
    tl.atomic_add(
        RHistogram + safe[:, None] * VOCAB_SIZE + tok_clamped,
        1,
        mask=leader[:, None] & in_emit & wm[None, :],
    )

    REC_FIELDS: tl.constexpr = 16 + TOKEN_CAPACITY
    SURV_COLS: tl.constexpr = TOKEN_CAPACITY - 1
    if HAS_RECORDS or HAS_SURVIVAL:
        frame = tl.load(Frame).to(tl.int64)
        rec_base = frame * CAPACITY * REC_FIELDS
        surv_base = frame * CAPACITY * SURV_COLS
    if HAS_RECORDS:
        rec_ptr = Records + rec_base + safe * REC_FIELDS
        ctx_lag = tl.maximum(consumed - DRAFT_CONTEXT_LAG, 0) if DRAFT_CONTEXT_LAG >= 0 else neg1_b
        tl.store(rec_ptr + 0, r_gen, mask=leader)
        tl.store(rec_ptr + 1, zero_b + tl.load(Sequence), mask=leader)
        tl.store(rec_ptr + 2, consumed, mask=leader)
        tl.store(rec_ptr + 3, generated, mask=leader)
        tl.store(rec_ptr + 4, tl.where(emitted > 0, pending, -1), mask=leader)
        tl.store(rec_ptr + 5, status.to(tl.int64), mask=leader)
        tl.store(rec_ptr + 6, error.to(tl.int64), mask=leader)
        tl.store(rec_ptr + 7, zero_b, mask=leader)
        tl.store(rec_ptr + 8, emitted, mask=leader)
        tl.store(rec_ptr + 9, tl.where(live, offered, 0), mask=leader)
        tl.store(rec_ptr + 10, emitted_drafts, mask=leader)
        tl.store(rec_ptr + 11, zero_b, mask=leader)
        tl.store(rec_ptr + 12, neg1_b, mask=leader)
        tl.store(rec_ptr + 13, ctx_lag, mask=leader)
        tl.store(rec_ptr + 14, zero_b, mask=leader)
        tl.store(rec_ptr + 15, zero_b + VERIFICATION_WIDTH, mask=leader)
        tl.store(
            Records + rec_base + safe[:, None] * REC_FIELDS + (16 + w[None, :]),
            tl.where(in_emit, ids, -1),
            mask=leader[:, None] & wm[None, :],
        )
        if TOKEN_CAPACITY > WIDTH:
            for c in range(WIDTH, TOKEN_CAPACITY):
                tl.store(rec_ptr + (16 + c), neg1_b, mask=leader)
    if HAS_SURVIVAL:
        logical = tl.minimum(offered, tl.maximum(remaining - 1, 0))
        if HAS_TOKEN_LIMITS:
            logical = tl.minimum(logical, tl.maximum(limits - 1, 0))
        extent = tl.minimum(logical, tl.where(emitted > emitted_drafts, logical, emitted_drafts))
        neg1_f = tl.full((), -1.0, dtype=tl.float32)
        if WIDTH > 1:
            swm = w[None, :] < WIDTH - 1
            obs = live[:, None] & (w[None, :] < extent[:, None]) & swm
            svals = tl.load(
                AccSurvival + src_row[:, None] * (WIDTH - 1) + w[None, :],
                mask=leader[:, None] & obs,
                other=-1.0,
            )
            tl.store(
                Survival + surv_base + safe[:, None] * SURV_COLS + w[None, :],
                tl.where(obs, svals, neg1_f),
                mask=leader[:, None] & swm,
            )
        if SURV_COLS > WIDTH - 1:
            neg1_fb = tl.full((BLOCK_B,), -1.0, dtype=tl.float32)
            for c in range(WIDTH - 1, SURV_COLS):
                tl.store(Survival + surv_base + safe * SURV_COLS + c, neg1_fb, mask=leader)
    if HAS_RECORDS or HAS_SURVIVAL or STAGE_POOL_STATE:
        s = tl.arange(0, BLOCK_C).to(tl.int64)
        slot_owned = tl.max((leader[None, :] & (safe[None, :] == s[:, None])).to(tl.int32), axis=1) != 0
        unowned = (s < CAPACITY) & (~slot_owned)
        if tl.max(unowned.to(tl.int32), axis=0) != 0:
            if STAGE_POOL_STATE:
                old_consumed = tl.load(RConsumed + s * consumed_stride, mask=unowned, other=0)
                tl.store(OutConsumedAfter + s, old_consumed, mask=unowned)
                if HAS_HISTORY:
                    old_h0 = tl.load(History + s * hist_row_stride, mask=unowned, other=0)
                    old_h1 = tl.load(History + s * hist_row_stride + 1, mask=unowned, other=0)
                    tl.store(OutHistoryAfter + s * 2, old_h0, mask=unowned)
                    tl.store(OutHistoryAfter + s * 2 + 1, old_h1, mask=unowned)
            if HAS_RECORDS:
                zero_c = tl.zeros((BLOCK_C,), dtype=tl.int64)
                neg1_c = tl.full((BLOCK_C,), -1, dtype=tl.int64)
                idle_ptr = Records + rec_base + s * REC_FIELDS
                for c in range(REC_FIELDS):
                    is_neg1 = (c == 4) | (c == 12) | (c >= 16)
                    if DRAFT_CONTEXT_LAG < 0:
                        is_neg1 = is_neg1 | (c == 13)
                    tl.store(idle_ptr + c, tl.where(is_neg1, neg1_c, zero_c), mask=unowned)
            if HAS_SURVIVAL:
                neg1_fc = tl.full((BLOCK_C,), -1.0, dtype=tl.float32)
                for c in range(SURV_COLS):
                    tl.store(Survival + surv_base + s * SURV_COLS + c, neg1_fc, mask=unowned)


def _sliced(values: torch.Tensor) -> torch.Tensor:
    slices = VOCABULARY_SLICES if values.shape[-1] % VOCABULARY_SLICES == 0 else 1
    return values.unflatten(-1, (slices, values.shape[-1] // slices))

def _compact_gather_operands_supported(logits, sample_indices, slots, requested) -> bool:
    """Stride-one operands for _requested_logit_row_gather.

    Compact target_logits and sample_indices are already validated contiguous by
    PreparedSpeculativeStateCommit.__call__, while slots and the per-slot requested
    flags are only read with stride one (the logprob reduction kernels make the same
    assumption), so any strided operand falls back to the dense torch gather.
    """
    return (logits.is_contiguous() and sample_indices.is_contiguous()
            and slots.is_contiguous() and requested.is_contiguous())

def _tensor(value, shape, dtype, device, name):
    if value.shape != torch.Size(shape) or value.dtype != dtype or value.device != device or not value.is_contiguous():
        raise ValueError(f"{name} requires contiguous {dtype} {tuple(shape)} on {device}")


def _geometry(batch, width):
    if type(batch) is not int or batch not in BATCH_CAPACITIES or type(width) is not int or not 1 <= width < 1 << 31:
        raise ValueError("speculation requires a supported batch capacity in BATCH_CAPACITIES and positive Int32 verification width")


def _metadata(state, slots, generations, live_rows, batch, device):
    if state.generation.device != device:
        raise ValueError("request state and speculative operands must share a device")
    _tensor(slots, (batch,), torch.int32, device, "slots")
    _tensor(generations, (batch,), torch.int64, device, "generations")
    _tensor(live_rows, (1,), torch.int32, device, "live_rows")


def _live(state, slots, generations, live_rows, rows):
    safe = slots.long().clamp(0, state.capacity - 1)
    selected = (rows < live_rows[0]) & (live_rows[0] >= 0) & (live_rows[0] <= slots.numel())
    selected &= (slots >= 0) & (slots < state.capacity) & (state.generation[safe] == generations)
    duplicates = ((slots[:, None] == slots[None, :]) & selected[None, :]).sum(-1) > 1
    return safe, selected & ~duplicates & (state.status[safe] == RUNNING)


def _idle_completion_record(fields, *, device, draft_context_lag):
    record = torch.zeros(fields, dtype=torch.int64, device=device)
    record[4:5].fill_(-1)
    record[12:13].fill_(-1)
    record[VECTOR_TOKENS_FIELD:].fill_(-1)
    if draft_context_lag is None:
        record[13:14].fill_(-1)
    return record


@dataclass
class SpeculativeAcceptance:
    token_ids: torch.Tensor
    proposed_count: torch.Tensor
    accepted_drafts: torch.Tensor
    offered_drafts: torch.Tensor
    valid: torch.Tensor
    rng_increment: torch.Tensor
    survival: torch.Tensor

    @classmethod
    def storage_layout(cls, batch, width):
        _geometry(batch, width)
        return dict(token_ids=((batch, width), torch.int64),
                    proposed_count=((batch,), torch.int32), accepted_drafts=((batch,), torch.int32),
                    offered_drafts=((batch,), torch.int32), valid=((batch,), torch.bool),
                    rng_increment=((batch,), torch.int64), survival=((batch, width - 1), torch.float32))

    @classmethod
    def broadcast_layout(cls, batch, width):
        return cls.storage_layout(batch, width)

    @classmethod
    def allocate(cls, batch, width, device):
        return cls(**{name: torch.full(shape, -1 if name in ("token_ids", "survival") else 0, dtype=dtype, device=device)
                      for name, (shape, dtype) in cls.storage_layout(batch, width).items()})

    def validate(self, batch, width, device):
        for name, (shape, dtype) in self.storage_layout(batch, width).items():
            _tensor(getattr(self, name), shape, dtype, device, name)


@dataclass
class SpeculativeRngState:
    """Physical-slot target-verification stream, independent of proposal draws."""

    generation: torch.Tensor
    target_offset: torch.Tensor

    @classmethod
    def allocate(cls, device, *, capacity=4):
        return cls(torch.zeros(capacity, dtype=torch.int64, device=device),
                   torch.zeros(capacity, dtype=torch.int64, device=device))


class PreparedSpeculativeDistributions:
    """Conditional request filtering using the ordinary FlashInfer policy.

    Row j includes candidate IDs before j+prefix_offset in its penalty counts.
    The committed histogram already contains the incoming pending token.
    Optional physical-slot grammar masks describe each conditional prefix.
    An optional submission-row packed grammar mask `[B, W, words]` unconditionally
    masks each verification position `j` for its drafted prefix, replacing the
    2-D per-slot `grammar_mask` across all positions.
    """

    _needs_vocab_ids = True

    @staticmethod
    def scratch_layout(batch, width, vocab, *, chunk_width=None, filter_batch=None, compact_rows=None,
                       chunk_batch=None, inplace_probabilities=False):
        if compact_rows is not None:
            if type(compact_rows) is not int or compact_rows < 1:
                raise ValueError("distribution compact_rows must be a positive integer")
            if chunk_width is not None or chunk_batch is not None:
                raise ValueError("distribution chunk_width/chunk_batch cannot be combined with compact_rows")
            fb = compact_rows if filter_batch is None else min(compact_rows, int(filter_batch))
            if fb < 1:
                raise ValueError("distribution filter_batch must be a positive integer")
            layout = dict(scores=((fb, vocab), torch.float32))
            if not inplace_probabilities:
                layout["probabilities"] = ((compact_rows, vocab), torch.float32)
            layout.update(
                maximum=((compact_rows,), torch.float32),
                compact_valid=((compact_rows,), torch.bool),
                valid=((batch, width), torch.bool),
                packed_top_k=((compact_rows,), torch.int32),
                packed_top_p=((compact_rows,), torch.float32),
                top_p_workspace=((probability_filter_workspace_size(fb, vocab),), torch.uint8),
            )
            return layout
        if inplace_probabilities:
            raise ValueError("inplace_probabilities requires compact_rows")
        if chunk_batch is not None:
            if chunk_width is not None:
                raise ValueError("distribution chunk_batch cannot be combined with chunk_width")
            cb = int(chunk_batch)
            if cb < 1 or cb > batch or batch % cb != 0:
                raise ValueError("distribution chunk_batch must be a positive divisor of batch")
            fb = cb if filter_batch is None else min(cb, int(filter_batch))
            if fb < 1:
                raise ValueError("distribution filter_batch must be a positive integer")
            return dict(scores=((fb, width, vocab), torch.float32),
                probabilities=((cb, width, vocab), torch.float32),
                maximum=((cb, width), torch.float32), valid=((cb, width), torch.bool),
                packed_top_k=((cb * width,), torch.int32), packed_top_p=((cb * width,), torch.float32),
                top_p_workspace=((probability_filter_workspace_size(fb * width, vocab),), torch.uint8))
        cw = width if chunk_width is None else min(width, int(chunk_width))
        if cw < 1:
            raise ValueError("distribution chunk_width must be a positive integer")
        fb = batch if filter_batch is None else min(batch, int(filter_batch))
        if fb < 1:
            raise ValueError("distribution filter_batch must be a positive integer")
        if fb < batch and cw < width:
            raise ValueError("distribution filter_batch and chunk_width cannot both slice below full geometry")
        return dict(scores=((fb, cw, vocab), torch.float32),
            probabilities=((batch, width, vocab), torch.float32),
            maximum=((batch, width), torch.float32), valid=((batch, width), torch.bool),
            packed_top_k=((batch * cw,), torch.int32), packed_top_p=((batch * cw,), torch.float32),
            top_p_workspace=((probability_filter_workspace_size(fb * cw, vocab),), torch.uint8))

    def __init__(self, logits, requests, slots, generations, live_rows, candidate_prefix_ids,
                 *, prefix_offset=0, grammar_masks=None, grammar_mask_count=None, packed_grammar_mask=None,
                 token_limits=None, workspace=None, chunk_width=None, filter_batch=None, sample_indices=None,
                 batch=None, width=None, compact_batch=None, compact_width=None, token_requests=None,
                 query_start_loc=None, sample_limits=None, chunk_batch=None, inplace_probabilities=False):
        compact_only = (compact_batch, compact_width, token_requests, query_start_loc, sample_limits)
        is_compact = any(arg is not None for arg in compact_only)
        device = logits.device
        if is_compact:
            if not all(arg is not None for arg in (*compact_only, sample_indices)):
                raise ValueError(
                    "compact conditional logits require compact_batch, compact_width, "
                    "token_requests, query_start_loc, sample_indices, and sample_limits together"
                )
            if chunk_width is not None or chunk_batch is not None:
                raise ValueError("distribution chunk_width/chunk_batch cannot be combined with compact conditional logits")
            if logits.ndim != 2 or logits.shape[0] < 1 or logits.dtype not in (torch.float32, torch.bfloat16) or not logits.is_contiguous() or logits.shape[1] != requests.vocab_size:
                raise ValueError("compact conditional logits require contiguous FP32/BF16 [T,vocabulary] with T >= 1")
            if inplace_probabilities and logits.dtype != torch.float32:
                raise ValueError("inplace compact probabilities require FP32 logits")
            compact_rows, vocab = int(logits.shape[0]), int(logits.shape[1])
            batch, width = compact_batch, compact_width
            _geometry(batch, width)
            _tensor(token_requests, (compact_rows,), torch.int64, device, "token_requests")
            _tensor(query_start_loc, (batch + 1,), torch.int32, device, "query_start_loc")
            _tensor(sample_indices, (batch * width,), torch.int64, device, "sample_indices")
            _tensor(sample_limits, (batch,), torch.int32, device, "sample_limits")
        elif sample_indices is not None:
            compact_rows = None
            if logits.ndim != 2 or logits.shape[0] < 1:
                raise ValueError("compact conditional logits require non-empty 2D [tokens,vocabulary]")
            if type(batch) is not int or type(width) is not int:
                raise ValueError("compact conditional logits require integer batch and width")
            vocab = logits.shape[1]
            _geometry(batch, width)
            if logits.dtype not in (torch.float32, torch.bfloat16) or not logits.is_contiguous() or vocab != requests.vocab_size:
                raise ValueError("conditional logits require contiguous FP32/BF16 [tokens,vocabulary]")
            _tensor(sample_indices, (batch * width,), torch.int64, device, "sample_indices")
        else:
            if inplace_probabilities:
                raise ValueError("inplace_probabilities requires compact conditional logits")
            compact_rows = None
            logit_batch, width, vocab = logits.shape
            batch = int(slots.shape[0]) if chunk_batch is not None else int(logit_batch)
            if chunk_batch is not None and int(chunk_batch) != int(logit_batch):
                raise ValueError("chunk_batch must match logits.shape[0]")
            _geometry(batch, width)
            if logits.dtype not in (torch.float32, torch.bfloat16) or not logits.is_contiguous() or vocab != requests.vocab_size:
                raise ValueError("conditional logits require contiguous FP32/BF16 [B,W,vocabulary]")
        self.batch, self.width = batch, width
        self.compact_rows = compact_rows
        self.compact_batch = batch
        self.compact_width = width
        self.chunk_batch = None if chunk_batch is None else int(chunk_batch)
        self.inplace_probabilities = bool(inplace_probabilities)
        self.full_batch = batch
        self.token_requests = token_requests
        self.query_start_loc = query_start_loc
        self.sample_indices = sample_indices
        self.sample_limits = sample_limits
        self._has_sample_indices = sample_indices is not None
        _metadata(requests, slots, generations, live_rows, batch, device)
        if candidate_prefix_ids.ndim != 2 or candidate_prefix_ids.shape[0] != batch:
            raise ValueError("candidate_prefix_ids requires [B,K]")
        _tensor(candidate_prefix_ids, candidate_prefix_ids.shape, torch.int64, device, "candidate_prefix_ids")
        if type(prefix_offset) is not int or prefix_offset < 0 or width - 1 + prefix_offset > candidate_prefix_ids.shape[1]:
            raise ValueError("prefix_offset must keep every conditional prefix within candidate IDs")
        self.logits, self.state, self.slots, self.generations, self.live_rows = logits, requests, slots, generations, live_rows
        self.candidates, self.prefix_offset = candidate_prefix_ids, prefix_offset
        if token_limits is not None:
            _tensor(token_limits, (batch,), torch.int32, device, "token_limits")
        self.token_limits = token_limits
        self._has_token_limits = token_limits is not None
        if (grammar_masks is None) != (grammar_mask_count is None):
            raise ValueError("conditional grammar masks and counts must be provided together")
        if grammar_masks is not None:
            if grammar_masks.ndim != 3 or not 1 <= grammar_masks.shape[1] < 1 << 31:
                raise ValueError("conditional grammar requires a positive Int32 mask-row capacity")
            _tensor(grammar_masks, (requests.capacity, grammar_masks.shape[1], (vocab + 31) // 32), torch.int32, device, "grammar_masks")
            _tensor(grammar_mask_count, (requests.capacity,), torch.int32, device, "grammar_mask_count")
            if width + prefix_offset > grammar_masks.shape[1]:
                raise ValueError("conditional grammar prefix exceeds prepared mask rows")
        self.grammar_masks, self.grammar_mask_count = grammar_masks, grammar_mask_count
        if packed_grammar_mask is not None:
            if grammar_masks is not None:
                raise ValueError("packed grammar masks cannot accompany per-slot conditional grammar masks")
            if packed_grammar_mask.ndim != 3 or packed_grammar_mask.shape[1] < width + prefix_offset:
                raise ValueError("packed grammar mask must cover every verification position")
            _tensor(
                packed_grammar_mask,
                (batch, packed_grammar_mask.shape[1], (vocab + 31) // 32),
                torch.int32,
                device,
                "packed grammar mask",
            )
        self.packed_grammar_mask = packed_grammar_mask
        self.rows = torch.arange(batch, device=device)
        self.columns = torch.arange(width, device=device)
        self.vocab_ids = requests.vocab_ids if (self._needs_vocab_ids and device.type != "cuda") else None
        for tensor in (self.rows, self.columns):
            record_numeric_tensor(tensor)
        if self.vocab_ids is not None:
            record_numeric_tensor(self.vocab_ids)
        self.chunk_width = width if chunk_width is None else min(width, int(chunk_width))
        if self.chunk_width < 1:
            raise ValueError("distribution chunk_width must be a positive integer")
        row_bound = compact_rows if is_compact else (self.chunk_batch if self.chunk_batch is not None else batch)
        self.filter_batch = row_bound if filter_batch is None else min(row_bound, int(filter_batch))
        if self.filter_batch < 1:
            raise ValueError("distribution filter_batch must be a positive integer")
        if not is_compact and self.chunk_batch is None and self.filter_batch < batch and self.chunk_width < width:
            raise ValueError("distribution filter_batch and chunk_width cannot both slice below full geometry")
        layout_kwargs = {}
        if chunk_width is not None:
            layout_kwargs["chunk_width"] = self.chunk_width
        if filter_batch is not None:
            layout_kwargs["filter_batch"] = self.filter_batch
        if is_compact:
            layout_kwargs["compact_rows"] = compact_rows
            if self.inplace_probabilities:
                layout_kwargs["inplace_probabilities"] = True
        if self.chunk_batch is not None:
            layout_kwargs["chunk_batch"] = self.chunk_batch
        self.layout = self.scratch_layout(batch, width, vocab, **layout_kwargs)
        for name, tensor in bind_scratch(self.layout,
                                        device=device, workspace=workspace).items():
            setattr(self, name, tensor)
        if self.inplace_probabilities:
            self.probabilities = logits
        from hyperflare_recipes.components.probability_normalization import PreparedProbabilityNormalization
        if is_compact:
            self.normalization = PreparedProbabilityNormalization(
                self.probabilities[:self.filter_batch].unsqueeze(1),
                self.compact_valid[:self.filter_batch].unsqueeze(1),
            )
        else:
            self.normalization = PreparedProbabilityNormalization(
                self.probabilities[:self.filter_batch, :self.chunk_width],
                self.valid[:self.filter_batch, :self.chunk_width],
            )
        self._prepared = False
        self._use_reuse_filter = False

    def prepare_scores(self):
        """Prepare scores directly into bound scratch; scores are defined only where valid is True."""
        if self.chunk_batch is not None:
            raise ValueError("prepare_scores() is not supported when chunk_batch is set; use run_chunk()")
        if self.chunk_width < self.width:
            raise ValueError("prepare_scores() is not supported when chunk_width < width; use run()")
        row_bound = self.compact_rows if self.compact_rows is not None else self.batch
        if self.filter_batch < row_bound:
            raise ValueError("prepare_scores() is not supported when filter_batch < row_bound; use run()")
        scratch = {name: getattr(self, name) for name in self.layout}
        if self.compact_rows is not None:
            scores_out = self.logits if self.inplace_probabilities else None
            return self._prepare_scores_compact(scratch, self.logits, scores_out=scores_out)
        return self._prepare_scores(scratch, self.logits)
    def _validate_runtime_inputs(self, logits, *, candidates, slots, generations, live_rows, token_limits,
                                 sample_indices, cur_width=None, col_offset=0, full_batch=None):
        state = self.state
        if (token_limits is not None) != self._has_token_limits:
            raise ValueError("distribution token limits must match the prepared contract")
        if (sample_indices is not None) != self._has_sample_indices:
            raise ValueError("distribution sample indices must match the prepared contract")
        expected_device = state.histogram.device
        batch = self.batch if self.chunk_batch is None else self.chunk_batch
        meta_batch = batch if full_batch is None else int(full_batch)
        width = self.width if cur_width is None else cur_width
        vocab = state.vocab_size
        eff_prefix_offset = self.prefix_offset + col_offset
        _metadata(state, slots, generations, live_rows, meta_batch, expected_device)
        if (
            candidates is None
            or candidates.ndim != 2
            or candidates.shape[0] != meta_batch
            or candidates.shape[1] < width - 1 + eff_prefix_offset
            or candidates.dtype != torch.int64
            or candidates.device != expected_device
            or (candidates.shape[1] > 1 and candidates.stride(1) != 1)
        ):
            raise ValueError("candidate_prefix_ids requires unit-column-stride int64 [B,K] covering prefix on request device")
        if sample_indices is not None:
            if (
                logits.ndim != 2
                or logits.shape[0] < 1
                or logits.shape[1] != vocab
                or logits.dtype not in (torch.float32, torch.bfloat16)
                or logits.device != expected_device
                or not logits.is_contiguous()
            ):
                raise ValueError("compact conditional logits require contiguous non-empty 2D [tokens,vocabulary] on request device")
            _tensor(sample_indices, (batch * width,), torch.int64, expected_device, "sample_indices")
            packed_rows = logits.shape[0]
        else:
            if (
                logits.ndim != 3
                or logits.shape != (batch, width, vocab)
                or logits.dtype not in (torch.float32, torch.bfloat16)
                or logits.device != expected_device
                or not logits.is_contiguous()
            ):
                raise ValueError("conditional logits require contiguous 3D [batch,width,vocabulary] on request device")
            packed_rows = batch * width
        if token_limits is not None:
            _tensor(token_limits, (meta_batch,), torch.int32, expected_device, "token_limits")
        return batch, width, vocab, packed_rows
    def _scatter_compact_valid(self, compact_valid, sample_indices, sample_limits, out_valid):
        columns = (
            self.columns
            if self.columns is not None
            else torch.arange(self.compact_width, device=compact_valid.device)
        )
        idx = sample_indices.view(self.compact_batch, self.compact_width)
        in_packed = (columns[None, :] < sample_limits[:, None]) & (idx >= 0) & (idx < self.compact_rows)
        out_valid.copy_(torch.where(in_packed, compact_valid[idx.clamp(0, self.compact_rows - 1)], False))

    def _resolve_compact_metadata(self, device, token_requests, query_start_loc, sample_indices, sample_limits):
        token_requests = self.token_requests if token_requests is None else token_requests
        query_start_loc = self.query_start_loc if query_start_loc is None else query_start_loc
        sample_indices = self.sample_indices if sample_indices is None else sample_indices
        sample_limits = self.sample_limits if sample_limits is None else sample_limits
        if any(arg is None for arg in (token_requests, query_start_loc, sample_indices, sample_limits)):
            raise ValueError("compact conditional logits require token_requests, query_start_loc, sample_indices, and sample_limits")
        _tensor(token_requests, (self.compact_rows,), torch.int64, device, "token_requests")
        _tensor(query_start_loc, (self.compact_batch + 1,), torch.int32, device, "query_start_loc")
        _tensor(sample_indices, (self.compact_batch * self.compact_width,), torch.int64, device, "sample_indices")
        _tensor(sample_limits, (self.compact_batch,), torch.int32, device, "sample_limits")
        return token_requests, query_start_loc, sample_indices, sample_limits

    def _prepare_scores_compact(self, scratch, logits, *, candidates=None, slots=None, generations=None,
                                live_rows=None, token_limits=None, token_requests=None, query_start_loc=None,
                                sample_indices=None, sample_limits=None, scores_out=None):
        state = self.state
        batch, width, compact_rows = self.compact_batch, self.compact_width, self.compact_rows
        if logits.ndim != 2 or tuple(logits.shape) != (compact_rows, state.vocab_size) or not logits.is_contiguous():
            raise ValueError(f"compact conditional logits require contiguous ({compact_rows}, {state.vocab_size})")
        candidates = self.candidates if candidates is None else candidates
        slots = self.slots if slots is None else slots
        generations = self.generations if generations is None else generations
        live_rows = self.live_rows if live_rows is None else live_rows
        token_limits = self.token_limits if token_limits is None else token_limits
        token_requests, query_start_loc, sample_indices, sample_limits = self._resolve_compact_metadata(
            logits.device, token_requests, query_start_loc, sample_indices, sample_limits
        )
        scores_dest = scratch["scores"] if scores_out is None else scores_out
        if (token_limits is not None) != self._has_token_limits:
            raise ValueError("distribution token limits must match the prepared contract")
        eff_prefix_offset = self.prefix_offset
        if logits.device.type == "cuda":
            vocab = state.vocab_size
            blocks = triton.cdiv(vocab, _SCORE_BLOCK)
            block_count = max(16, triton.next_power_of_2(blocks))
            max_prefix = width - 1 + eff_prefix_offset
            has_3d = self.grammar_masks is not None
            gmask = self.grammar_masks if has_3d else state.grammar_mask
            gcount = self.grammar_mask_count if has_3d else slots
            g_row_stride = gmask.stride(0)
            g_col_stride = gmask.stride(1) if has_3d else 0
            g_rows = gmask.shape[1] if has_3d else 0
            has_packed = self.packed_grammar_mask is not None
            packed = self.packed_grammar_mask if has_packed else slots
            packed_strides = (packed.stride(0), packed.stride(1)) if has_packed else (0, 0)
            limits_arg = slots if token_limits is None else token_limits
            block_max = torch.empty((compact_rows, blocks), dtype=torch.float32, device=logits.device)
            torch.library.wrap_triton(_target_scores_compact_kernel)[(compact_rows, blocks)](
                logits, state.histogram, candidates, slots, state.parameters,
                gmask, state.grammar_enabled, scores_dest, block_max, packed,
                token_requests, query_start_loc, limits_arg,
                state.histogram.stride(0), g_row_stride, g_col_stride, candidates.stride(0), *packed_strides,
                CAPACITY=state.capacity, BATCH=batch, WIDTH=width, V=vocab,
                PREFIX_OFFSET=eff_prefix_offset, MAX_PREFIX=max_prefix,
                HAS_3D_GRAMMAR=has_3d, HAS_PACKED_GRAMMAR=has_packed,
                HAS_TOKEN_LIMITS=token_limits is not None,
                BLOCK=_SCORE_BLOCK, BLOCKS=blocks, enable_fp_fusion=False,
            )
            torch.library.wrap_triton(_target_scores_compact_finish)[(compact_rows,)](
                block_max, candidates, slots, generations, live_rows,
                state.generation, state.status, state.top_k, state.parameters,
                state.grammar_enabled, gcount, limits_arg, token_requests, query_start_loc,
                scratch["maximum"], scratch["compact_valid"],
                scratch["packed_top_k"], scratch["packed_top_p"],
                candidates.stride(0), CAPACITY=state.capacity, BATCH=batch,
                WIDTH=width, V=vocab, PREFIX_OFFSET=eff_prefix_offset,
                MAX_PREFIX=max_prefix, HAS_3D_GRAMMAR=has_3d, GRAMMAR_ROWS=g_rows,
                HAS_PACKED_GRAMMAR=has_packed, HAS_TOKEN_LIMITS=token_limits is not None,
                BLOCKS=blocks, BLOCK_COUNT=block_count, RUNNING_STATE=RUNNING,
            )
            self._scatter_compact_valid(scratch["compact_valid"], sample_indices, sample_limits, scratch["valid"])
            safe = slots.long().clamp(0, state.capacity - 1)
            return safe, state.parameters[safe]
        rows = self.rows if self.rows is not None else torch.arange(batch, device=logits.device)
        safe, live = _live(state, slots, generations, live_rows, rows)
        t_idx = torch.arange(compact_rows, device=logits.device, dtype=torch.int64)
        total_packed = query_start_loc[batch].to(torch.int64)
        req_safe = token_requests.clamp(0, batch - 1)
        col = t_idx - query_start_loc[req_safe].to(torch.int64)
        compact_live = (t_idx < total_packed) & (token_requests >= 0) & (token_requests < batch) & (col >= 0) & (col < width)
        if token_limits is not None:
            compact_live = compact_live & (col < token_limits[req_safe].to(torch.int64))
        col_safe = col.clamp(0, width - 1)
        prefix = col_safe + eff_prefix_offset
        safe_t = safe[req_safe]
        counts = state.histogram[safe_t, :].clone()
        prefix_valid = torch.ones((compact_rows,), dtype=torch.bool, device=logits.device)
        for index in range(width - 1 + eff_prefix_offset):
            ids = candidates[req_safe, index]
            used = index < prefix
            valid_id = (ids >= 0) & (ids < state.vocab_size)
            prefix_valid &= valid_id | ~used
            matches = self.vocab_ids[None, :] == ids[:, None]
            counts = counts + (matches & valid_id[:, None] & used[:, None]).to(torch.int32)
        params = state.parameters[safe]
        params_t = params[req_safe]
        scores = logits.float()
        penalty = params_t[:, 3:4]
        adjusted = torch.where(scores > 0, scores / penalty, scores * penalty)
        scores = torch.where(counts > 0, adjusted, scores)
        scores = scores - (counts > 0) * params_t[:, 4:5] - counts * params_t[:, 5:6]
        temperature = params_t[:, :1]
        scores = scores / torch.where(temperature > 0, temperature, 1)
        if self.packed_grammar_mask is not None:
            planes = self.packed_grammar_mask[req_safe, prefix][:, self.vocab_ids // 32]
            allowed = ((planes >> (self.vocab_ids % 32)) & 1).bool()
        else:
            if self.grammar_masks is None:
                words = state.grammar_mask[safe_t][:, self.vocab_ids // 32]
            else:
                words = self.grammar_masks[safe_t, prefix][:, self.vocab_ids // 32]
            allowed = ((words >> (self.vocab_ids % 32)) & 1).bool() | ~state.grammar_enabled[safe_t, None].bool()
        masked_scores = torch.where(allowed, scores, -torch.inf)
        scores_dest.copy_(torch.where(compact_live[:, None], masked_scores, 0.))
        maximum = torch.where(compact_live, _sliced(scores_dest).amax(-1).amax(-1), 0.)
        scratch["maximum"].copy_(maximum)
        cvalid = compact_live & live[req_safe] & prefix_valid & torch.isfinite(maximum)
        if token_limits is not None:
            cvalid &= col_safe < token_limits[req_safe]
        if self.grammar_masks is not None:
            gcount = self.grammar_mask_count[safe_t]
            cvalid &= ~state.grammar_enabled[safe_t].bool() | ((prefix < gcount) & (gcount <= self.grammar_masks.shape[1]))
        elif width > 1 and self.packed_grammar_mask is None:
            cvalid &= ~state.grammar_enabled[safe_t].bool() | (prefix == 0)
        scratch["compact_valid"].copy_(cvalid)
        self._scatter_compact_valid(cvalid, sample_indices, sample_limits, scratch["valid"])
        top_k = torch.where(state.top_k[safe_t] > 0, state.top_k[safe_t], state.vocab_size)
        scratch["packed_top_k"].copy_(torch.where(compact_live, top_k, state.vocab_size))
        scratch["packed_top_p"].copy_(torch.where(compact_live, params_t[:, 1], 1.0))
        return safe, params

    def _prepare_scores(self, scratch, logits, *, candidates=None, slots=None, generations=None,
                        live_rows=None, token_limits=None, sample_indices=None, col_offset=0, total_width=None,
                        cur_width=None, _validated_packed_rows=None, scores_out=None,
                        row_offset=0, full_batch=None):
        state = self.state
        candidates = self.candidates if candidates is None else candidates
        slots = self.slots if slots is None else slots
        generations = self.generations if generations is None else generations
        live_rows = self.live_rows if live_rows is None else live_rows
        token_limits = self.token_limits if token_limits is None else token_limits
        sample_indices = self.sample_indices if sample_indices is None else sample_indices
        scores_dest = scratch["scores"] if scores_out is None else scores_out
        eff_prefix_offset = self.prefix_offset + col_offset
        if _validated_packed_rows is None:
            batch, width, vocab, packed_rows = self._validate_runtime_inputs(
                logits,
                candidates=candidates,
                slots=slots,
                generations=generations,
                live_rows=live_rows,
                token_limits=token_limits,
                sample_indices=sample_indices,
                cur_width=cur_width,
                col_offset=col_offset,
                full_batch=full_batch,
            )
        else:
            batch = self.batch if self.chunk_batch is None else self.chunk_batch
            width = self.width if cur_width is None else cur_width
            vocab = state.vocab_size
            packed_rows = _validated_packed_rows
        if logits.device.type == "cuda":
            eff_full_batch = batch if full_batch is None else int(full_batch)
            is_sliced = eff_full_batch != batch or row_offset != 0
            b_sl = slice(row_offset, row_offset + batch)
            slots_kernel = slots[b_sl] if is_sliced else slots
            cands_kernel = candidates[b_sl] if (is_sliced and candidates.shape[0] == eff_full_batch) else candidates
            limits_kernel = (
                slots_kernel if token_limits is None
                else (token_limits[b_sl] if (is_sliced and token_limits.shape[0] == eff_full_batch) else token_limits)
            )
            eff_total_width = width if total_width is None else total_width
            blocks = triton.cdiv(vocab, _SCORE_BLOCK)
            block_count = max(16, triton.next_power_of_2(blocks))
            max_prefix = width - 1 + eff_prefix_offset
            has_3d = self.grammar_masks is not None
            gmask = self.grammar_masks if has_3d else state.grammar_mask
            gcount = self.grammar_mask_count if has_3d else slots
            g_row_stride = gmask.stride(0)
            g_col_stride = gmask.stride(1) if has_3d else 0
            g_rows = gmask.shape[1] if has_3d else 0
            has_packed = self.packed_grammar_mask is not None
            packed = (
                self.packed_grammar_mask[b_sl]
                if (has_packed and is_sliced)
                else (self.packed_grammar_mask if has_packed else slots_kernel)
            )
            packed_strides = (packed.stride(0), packed.stride(1)) if has_packed else (0, 0)
            block_max = torch.empty((batch * width, blocks), dtype=torch.float32, device=logits.device)
            torch.library.wrap_triton(_target_scores_kernel)[(batch * width, blocks)](
                logits, state.histogram, cands_kernel, slots_kernel, state.parameters,
                gmask, state.grammar_enabled,
                limits_kernel,
                slots_kernel if sample_indices is None else sample_indices,
                scores_dest, block_max, packed,
                state.histogram.stride(0), g_row_stride, g_col_stride, cands_kernel.stride(0), packed_rows,
                *packed_strides,
                CAPACITY=state.capacity, WIDTH=width, V=vocab,
                PREFIX_OFFSET=eff_prefix_offset, MAX_PREFIX=max_prefix,
                HAS_3D_GRAMMAR=has_3d, HAS_PACKED_GRAMMAR=has_packed,
                HAS_TOKEN_LIMITS=token_limits is not None,
                HAS_SAMPLE_INDICES=sample_indices is not None, COL_OFFSET=col_offset,
                BLOCK=_SCORE_BLOCK, BLOCKS=blocks,
                enable_fp_fusion=False,
            )
            torch.library.wrap_triton(_target_scores_finish)[(batch * width,)](
                block_max, cands_kernel, slots, generations, live_rows,
                state.generation, state.status, state.top_k, state.parameters,
                state.grammar_enabled, gcount,
                limits_kernel,
                scratch["maximum"], scratch["valid"],
                scratch["packed_top_k"], scratch["packed_top_p"],
                cands_kernel.stride(0), CAPACITY=state.capacity, BATCH=batch,
                WIDTH=width, V=vocab, PREFIX_OFFSET=eff_prefix_offset,
                MAX_PREFIX=max_prefix, HAS_3D_GRAMMAR=has_3d, GRAMMAR_ROWS=g_rows,
                HAS_PACKED_GRAMMAR=has_packed, HAS_TOKEN_LIMITS=token_limits is not None,
                BLOCKS=blocks, BLOCK_COUNT=block_count, RUNNING_STATE=RUNNING,
                COL_OFFSET=col_offset, TOTAL_WIDTH=eff_total_width,
                row_offset=row_offset, FULL_BATCH=eff_full_batch if is_sliced else 0,
            )
            safe = slots_kernel.long().clamp(0, state.capacity - 1)
            return safe, state.parameters[safe]
        if row_offset != 0:
            raise ValueError("chunked row_offset != 0 requires CUDA")
        rows = self.rows if self.rows is not None else torch.arange(batch, device=logits.device)
        columns = torch.arange(col_offset, col_offset + width, device=logits.device)
        eff_total_width = width if total_width is None else total_width
        safe, live = _live(state, slots, generations, live_rows, rows)
        counts = state.histogram[safe, None, :]
        prefix = columns + self.prefix_offset
        prefix_valid = torch.ones_like(scratch["valid"])
        for index in range(width - 1 + eff_prefix_offset):
            ids = candidates[:, index]
            used = index < prefix
            valid = (ids >= 0) & (ids < state.vocab_size)
            prefix_valid &= valid[:, None] | ~used[None, :]
            matches = self.vocab_ids[None, None, :] == ids[:, None, None]
            additions = matches & valid[:, None, None] & used[None, :, None]
            counts = counts + additions.to(torch.int32)
        params = state.parameters[safe]
        if sample_indices is not None:
            raw_rows = sample_indices.long().view(batch, width)
            row_ok = (raw_rows >= 0) & (raw_rows < packed_rows)
            safe_rows = raw_rows.clamp(0, packed_rows - 1)
            scores = torch.where(row_ok[:, :, None], logits[safe_rows].float(), torch.nan)
        else:
            scores = logits.float()
        penalty = params[:, None, 3:4]
        adjusted = torch.where(scores > 0, scores / penalty, scores * penalty)
        scores = torch.where(counts > 0, adjusted, scores)
        scores = scores - (counts > 0) * params[:, None, 4:5] - counts * params[:, None, 5:6]
        temperature = params[:, None, :1]
        scores = scores / torch.where(temperature > 0, temperature, 1)
        if self.packed_grammar_mask is not None:
            planes = self.packed_grammar_mask[row_offset + rows][:, prefix][:, :, self.vocab_ids // 32]
            allowed = ((planes >> (self.vocab_ids % 32)) & 1).bool()
        else:
            if self.grammar_masks is None:
                words = state.grammar_mask[safe][:, None, self.vocab_ids // 32]
            else:
                words = self.grammar_masks[safe][:, prefix][:, :, self.vocab_ids // 32]
            allowed = ((words >> (self.vocab_ids % 32)) & 1).bool() | ~state.grammar_enabled[safe, None, None].bool()
        scores_dest.copy_(torch.where(allowed, scores, -torch.inf))
        scratch["maximum"].copy_(_sliced(scores_dest).amax(-1).amax(-1))
        scratch["valid"].copy_(live[:, None] & prefix_valid & torch.isfinite(scratch["maximum"]))
        if token_limits is not None:
            scratch["valid"].logical_and_(columns[None, :] < token_limits[:, None])
        if self.grammar_masks is not None:
            count = self.grammar_mask_count[safe, None]
            scratch["valid"].logical_and_(~state.grammar_enabled[safe, None].bool()
                                    | ((prefix[None, :] < count) & (count <= self.grammar_masks.shape[1])))
        elif eff_total_width > 1 and self.packed_grammar_mask is None:
            scratch["valid"].logical_and_(~state.grammar_enabled[safe, None].bool() | (prefix[None, :] == 0))
        scratch["packed_top_k"].copy_(torch.where(state.top_k[safe] > 0, state.top_k[safe], state.vocab_size)[:, None].expand_as(scratch["valid"]).reshape(-1))
        scratch["packed_top_p"].copy_(params[:, 1:2].expand_as(scratch["valid"]).reshape(-1))
        return safe, params

    def prepare(self):
        if self.logits.device.type != "cuda":
            raise ValueError("FlashInfer probability filtering requires CUDA")
        from flashinfer import sampling
        self._flashinfer = sampling
        self.library_scratch = (
            torch.zeros(1024 * 1024, dtype=torch.uint8, device=self.logits.device),
            torch.empty(1024 * 1024, dtype=torch.uint8, device=self.logits.device),
        )
        self._use_reuse_filter = _supports_flashinfer_reuse_out(self.logits.device)
        self._prepared = True
        self()

    def __call__(self):
        scratch = {name: getattr(self, name) for name in self.layout}
        if self.inplace_probabilities:
            return self.run(scratch, self.logits, probabilities_out=self.logits)
        if self.chunk_batch is not None:
            return self.run_chunk(scratch, self.logits, 0)
        return self.run(scratch, self.logits)

    def release_scratch(self):
        for name in self.layout:
            setattr(self, name, None)
        self.probabilities = None
        self.normalization.output = None
        self.normalization.valid = None
        self.library_scratch = None
        self.logits = None
        self.token_requests = None
        self.query_start_loc = None
        self.sample_indices = None
        self.sample_limits = None

    def functional(self, *, session=None, dynamic_inputs=False):
        self.release_scratch()
        if dynamic_inputs:
            self.slots = self.generations = self.live_rows = self.token_limits = None
        self.normalization.functional()
        self.candidates = self.token_requests = self.query_start_loc = self.sample_indices = self.sample_limits = self.rows = self.columns = None
        return self

    def run(self, scratch, logits, *, candidates=None, slots=None, generations=None, live_rows=None, token_limits=None,
            token_requests=None, query_start_loc=None, sample_indices=None, sample_limits=None,
            probabilities_out=None):
        use_reuse = self._use_reuse_filter
        filter_fn = _filter_probabilities_reuse_out if use_reuse else filter_probabilities_out
        return self._run(scratch, logits, filter_fn, reuses_scores=use_reuse,
            candidates=candidates, slots=slots, generations=generations, live_rows=live_rows,
            token_limits=token_limits, token_requests=token_requests, query_start_loc=query_start_loc,
            sample_indices=sample_indices, sample_limits=sample_limits, probabilities_out=probabilities_out)

    def run_chunk(self, scratch, chunk_logits, row_offset: int, *, candidates=None, slots=None,
                  generations=None, live_rows=None, token_limits=None):
        use_reuse = self._use_reuse_filter
        filter_fn = _filter_probabilities_reuse_out if use_reuse else filter_probabilities_out
        return self._run(scratch, chunk_logits, filter_fn, reuses_scores=use_reuse,
            candidates=candidates, slots=slots, generations=generations, live_rows=live_rows,
            token_limits=token_limits, row_offset=row_offset, full_batch=self.full_batch)

    def _run_compact(self, scratch, logits, filter_fn, *, reuses_scores=False, candidates=None, slots=None,
                     generations=None, live_rows=None, token_limits=None, token_requests=None,
                     query_start_loc=None, sample_indices=None, sample_limits=None, probabilities_out=None):
        compact_rows, vocab = self.compact_rows, self.state.vocab_size
        fb = scratch["scores"].shape[0]
        probabilities = scratch["probabilities"] if probabilities_out is None else probabilities_out
        compact_valid = scratch["compact_valid"]
        library_scratch = self.library_scratch
        if library_scratch is None:
            library_scratch = (torch.zeros(1024 * 1024, dtype=torch.uint8, device=logits.device),
                               torch.empty(1024 * 1024, dtype=torch.uint8, device=logits.device))
        token_requests, query_start_loc, sample_indices, sample_limits = self._resolve_compact_metadata(
            logits.device, token_requests, query_start_loc, sample_indices, sample_limits
        )
        in_place_scores = fb < compact_rows or probabilities_out is not None
        scores_dest = probabilities if in_place_scores else scratch["scores"]
        _, params = self._prepare_scores_compact(
            scratch, logits, candidates=candidates, slots=slots,
            generations=generations, live_rows=live_rows, token_limits=token_limits,
            token_requests=token_requests, query_start_loc=query_start_loc,
            sample_indices=sample_indices, sample_limits=sample_limits,
            scores_out=scores_dest,
        )
        if logits.device.type == "cuda":
            torch.library.wrap_triton(_mask_invalid_scores)[(compact_rows, triton.cdiv(vocab, _SCORE_BLOCK))](
                scores_dest, compact_valid, V=vocab, BLOCK=_SCORE_BLOCK,
            )
        else:
            dummy = torch.where(self.vocab_ids == 0, 0., -torch.inf)
            scores_dest.copy_(torch.where(compact_valid[:, None], scores_dest, dummy))
        compact_params = params[token_requests.clamp(0, self.compact_batch - 1)].contiguous()
        if in_place_scores:
            for r0 in range(0, compact_rows, fb):
                r1 = min(r0 + fb, compact_rows)
                cb = r1 - r0
                probs_r = probabilities[r0:r1]
                ws_r = scratch["scores"][:cb]
                valid_r = compact_valid[r0:r1]
                filtered = filter_fn(
                    probs_r, scratch["packed_top_k"][r0:r1], scratch["packed_top_p"][r0:r1],
                    *library_scratch, ws_r, scratch["top_p_workspace"],
                )
                probs_view = probs_r.unsqueeze(1)
                norm_in = (
                    probs_view if reuses_scores
                    else (ws_r.unsqueeze(1) if filtered is None else filtered.view(cb, 1, vocab))
                )
                self.normalization.run(norm_in, compact_params[r0:r1], probs_view, valid_r.unsqueeze(1))
        else:
            filtered = filter_fn(
                scores_dest, scratch["packed_top_k"], scratch["packed_top_p"],
                *library_scratch, probabilities, scratch["top_p_workspace"],
            )
            probs_view = probabilities.unsqueeze(1)
            norm_in = (
                scores_dest.unsqueeze(1) if reuses_scores
                else (probs_view if filtered is None else filtered.view(compact_rows, 1, vocab))
            )
            self.normalization.run(norm_in, compact_params, probs_view, compact_valid.unsqueeze(1))
        self._scatter_compact_valid(compact_valid, sample_indices, sample_limits, scratch["valid"])
        return probabilities

    def _run(self, scratch, logits, filter_fn, *, reuses_scores=False, candidates=None, slots=None,
             generations=None, live_rows=None, token_limits=None,
             token_requests=None, query_start_loc=None, sample_indices=None, sample_limits=None,
             probabilities_out=None, row_offset=0, full_batch=None):
        if not self._prepared:
            raise RuntimeError("probability filtering requires prepare() before capture")
        if self.compact_rows is not None:
            return self._run_compact(
                scratch, logits, filter_fn, reuses_scores=reuses_scores,
                candidates=candidates, slots=slots, generations=generations,
                live_rows=live_rows, token_limits=token_limits,
                token_requests=token_requests, query_start_loc=query_start_loc,
                sample_indices=sample_indices, sample_limits=sample_limits,
                probabilities_out=probabilities_out,
            )
        if any(x is not None for x in (token_requests, query_start_loc, sample_limits)):
            raise ValueError("compact metadata requires PreparedSpeculativeDistributions prepared with compact logits")
        eff_candidates = self.candidates if candidates is None else candidates
        eff_slots = self.slots if slots is None else slots
        eff_generations = self.generations if generations is None else generations
        eff_live_rows = self.live_rows if live_rows is None else live_rows
        eff_limits = self.token_limits if token_limits is None else token_limits
        eff_indices = self.sample_indices if sample_indices is None else sample_indices
        batch, width, vocab, packed_rows = self._validate_runtime_inputs(
            logits,
            candidates=eff_candidates,
            slots=eff_slots,
            generations=eff_generations,
            live_rows=eff_live_rows,
            token_limits=eff_limits,
            sample_indices=eff_indices,
            full_batch=full_batch,
        )
        fb = scratch["scores"].shape[0]
        cw = scratch["scores"].shape[1]
        probabilities = scratch["probabilities"]
        valid_full = scratch["valid"]
        max_full = scratch["maximum"]
        library_scratch = self.library_scratch
        if library_scratch is None:
            library_scratch = (torch.zeros(1024 * 1024, dtype=torch.uint8, device=logits.device),
                               torch.empty(1024 * 1024, dtype=torch.uint8, device=logits.device))
        if fb < batch:
            # Write full scores once into probabilities so _target_scores_kernel and
            # _target_scores_finish each remain single-launch, then filter and normalize
            # contiguous batch slices using the smaller (fb, width, vocab) workspace.
            _, params = self._prepare_scores(
                scratch, logits, candidates=eff_candidates, slots=eff_slots,
                generations=eff_generations, live_rows=eff_live_rows, token_limits=eff_limits,
                sample_indices=eff_indices, col_offset=0, total_width=width,
                _validated_packed_rows=packed_rows, scores_out=probabilities,
                row_offset=row_offset, full_batch=full_batch,
            )
            if logits.device.type == "cuda":
                torch.library.wrap_triton(_mask_invalid_scores)[(batch * width, triton.cdiv(vocab, _SCORE_BLOCK))](
                    probabilities, valid_full, V=vocab, BLOCK=_SCORE_BLOCK,
                )
            else:
                dummy = torch.where(self.vocab_ids == 0, 0., -torch.inf)
                probabilities.copy_(torch.where(valid_full[:, :, None], probabilities, dummy))
            for b0 in range(0, batch, fb):
                b1 = min(b0 + fb, batch)
                cb = b1 - b0
                probs_b = probabilities[b0:b1]
                ws_b = scratch["scores"][:cb]
                valid_b = valid_full[b0:b1]
                params_b = params[b0:b1]
                top_k_b = scratch["packed_top_k"][b0 * width:b1 * width]
                top_p_b = scratch["packed_top_p"][b0 * width:b1 * width]
                flat_p = probs_b.view(-1, vocab)
                flat_ws = ws_b.view(-1, vocab)
                filtered = filter_fn(
                    flat_p, top_k_b, top_p_b,
                    *library_scratch, flat_ws, scratch["top_p_workspace"],
                )
                normalized_input = (
                    probs_b if reuses_scores else (ws_b if filtered is None else filtered.view_as(probs_b))
                )
                self.normalization.run(normalized_input, params_b, probs_b, valid_b)
            return probabilities
        for c0 in range(0, width, cw):
            c1 = min(c0 + cw, width)
            cur_w = c1 - c0
            if cur_w == width:
                logits_c = logits
                idx_c = eff_indices
                scores_c = scratch["scores"]
                probs_c = probabilities
                valid_c = valid_full
                max_c = max_full
                top_k_c = scratch["packed_top_k"]
                top_p_c = scratch["packed_top_p"]
                copy_back = False
            elif batch == 1:
                logits_c = logits if eff_indices is not None else logits[:, c0:c1]
                idx_c = None if eff_indices is None else eff_indices[c0:c1]
                scores_c = scratch["scores"][:, :cur_w]
                probs_c = probabilities[:, c0:c1]
                valid_c = valid_full[:, c0:c1]
                max_c = max_full[:, c0:c1]
                top_k_c = scratch["packed_top_k"][:cur_w]
                top_p_c = scratch["packed_top_p"][:cur_w]
                copy_back = False
            else:
                logits_c = logits if eff_indices is not None else logits[:, c0:c1].contiguous()
                idx_c = (
                    None
                    if eff_indices is None
                    else eff_indices.view(batch, width)[:, c0:c1].reshape(-1).contiguous()
                )
                scores_c = scratch["scores"] if cur_w == cw else scratch["scores"][:, :cur_w].contiguous()
                probs_c = torch.empty((batch, cur_w, vocab), dtype=torch.float32, device=logits.device)
                valid_c = torch.empty((batch, cur_w), dtype=torch.bool, device=logits.device)
                max_c = torch.empty((batch, cur_w), dtype=torch.float32, device=logits.device)
                top_k_c = scratch["packed_top_k"][:batch * cur_w]
                top_p_c = scratch["packed_top_p"][:batch * cur_w]
                copy_back = True
            chunk_scratch = dict(
                scores=scores_c,
                maximum=max_c,
                valid=valid_c,
                packed_top_k=top_k_c,
                packed_top_p=top_p_c,
            )
            chunk_packed_rows = packed_rows if idx_c is not None else batch * cur_w
            _, params = self._prepare_scores(
                chunk_scratch, logits_c, candidates=eff_candidates, slots=eff_slots,
                generations=eff_generations, live_rows=eff_live_rows, token_limits=eff_limits,
                sample_indices=idx_c, col_offset=c0, total_width=width, cur_width=cur_w,
                _validated_packed_rows=chunk_packed_rows,
                row_offset=row_offset, full_batch=full_batch,
            )
            if logits.device.type == "cuda":
                torch.library.wrap_triton(_mask_invalid_scores)[(batch * cur_w, triton.cdiv(vocab, _SCORE_BLOCK))](
                    scores_c, valid_c, V=vocab, BLOCK=_SCORE_BLOCK,
                )
            else:
                dummy = torch.where(self.vocab_ids == 0, 0., -torch.inf)
                scores_c.copy_(torch.where(valid_c[:, :, None], scores_c, dummy))
            flat = scores_c.view(-1, vocab)
            filtered = filter_fn(flat, top_k_c, top_p_c,
                *library_scratch, probs_c.view_as(flat), scratch["top_p_workspace"])
            normalized_input = (
                scores_c if reuses_scores else (probs_c if filtered is None else filtered.view_as(probs_c))
            )
            self.normalization.run(normalized_input, params, probs_c, valid_c)
            if copy_back:
                probabilities[:, c0:c1].copy_(probs_c)
                valid_full[:, c0:c1].copy_(valid_c)
                max_full[:, c0:c1].copy_(max_c)
        return probabilities


class PreparedStochasticVerification:
    """Fixed-width one-row FlashInfer calls with device-owned RNG offsets.

    K+2 bounds scalar Philox draws, including the independent-acceptance metric.
    Reservations are rounded to four draws. The bound interface retains its
    acceptance buffers; functional execution returns invocation-local results.
    """

    @staticmethod
    def scratch_layout(batch, width, vocab, *, consume_inputs=False, inplace_mask=False, compact_target=False, direct_cuda=False, compact_rows=None):
        layout = dict(safe_ids=((batch, width - 1), torch.int32), seed_bits=((batch,), torch.int64),
            offset=((batch,), torch.int64), independent_accepted=((batch,), torch.int32),
            emitted_drafts=((batch,), torch.int32))
        if direct_cuda:
            chunks = triton.cdiv(vocab, _VERIFY_CHAIN_BLOCK)
            layout.update(
                pos_buf=((batch,), torch.int32),
                u_buf=((batch,), torch.float32),
                tile_sums=((batch, chunks), torch.float32),
                tile_last=((batch, chunks), torch.int32),
            )
            if compact_target and compact_rows is not None:
                layout["compact_used"] = ((int(compact_rows),), torch.int32)
            return layout
        if not (consume_inputs or inplace_mask):
            layout = dict(safe_draft_probs=((batch, width - 1, vocab), torch.float32),
                safe_target_probs=((batch, width, vocab), torch.float32), **layout)
        elif compact_target:
            layout = dict(safe_target_probs=((batch, width, vocab), torch.float32), **layout)
        return layout

    def __init__(self, draft_probs, draft_token_ids, target_probs, requests, slots, generations,
                 live_rows, *, rng, draft_valid=None, target_valid=None, output=None, token_limits=None,
                 workspace=None, dummy=None, consume_inputs=False, inplace_mask=False,
                 sample_indices=None, sample_limits=None, chunk_batch=None,
                 draft_block_scales=None, draft_scale_block=MARKOV_SCALE_BLOCK):
        """Prepare chain rejection verification over full or block-scaled draft probabilities.

        When ``draft_block_scales`` is provided, ``draft_probs`` holds BF16 block-normalized
        mantissas paired with FP32 per-block scales of width ``draft_scale_block``:
        - On CUDA, block-scaled verification requires direct ``PreparedStochasticVerification``
          (``type(self) is PreparedStochasticVerification``); subclasses fail closed because the
          FlashInfer fallback path expects dense FP32 draft probabilities.
        - On CPU, ``run()`` reconstructs FP32 draft probabilities in place across scale blocks
          and bypasses ``PreparedProbabilityMask`` (which only wraps dense FP32 buffers).
        """
        if (sample_indices is None) != (sample_limits is None):
            raise ValueError("compact target verification requires sample_indices and sample_limits together")
        self.compact_target = sample_indices is not None
        device = target_probs.device
        self.has_draft_block_scales = draft_block_scales is not None
        if self.has_draft_block_scales and (type(draft_scale_block) is not int or draft_scale_block < 1):
            raise ValueError("draft_scale_block must be a positive integer")
        self.draft_scale_block = int(draft_scale_block)
        self.draft_prob_dtype = torch.bfloat16 if self.has_draft_block_scales else torch.float32
        if chunk_batch is not None and self.compact_target:
            raise ValueError("chunk_batch verification cannot be combined with compact_target")
        if self.compact_target:
            if draft_probs.ndim != 3:
                raise ValueError("draft_probs requires contiguous [B,W-1,vocabulary] with compact target_probs")
            batch, draft_width, vocab = int(draft_probs.shape[0]), int(draft_probs.shape[1]), int(draft_probs.shape[2])
            width = draft_width + 1
            _geometry(batch, width)
            if target_probs.ndim != 2 or target_probs.shape[0] < 1 or target_probs.shape[1] != vocab:
                raise ValueError("compact target_probs requires contiguous FP32 [T,vocabulary] with T >= 1")
            compact_rows = int(target_probs.shape[0])
            _tensor(draft_probs, (batch, width - 1, vocab), self.draft_prob_dtype, device, "draft_probs")
            _tensor(draft_token_ids, (batch, width - 1), torch.int64, device, "draft_token_ids")
            _tensor(target_probs, (compact_rows, vocab), torch.float32, device, "target_probs")
            _tensor(sample_indices, (batch * width,), torch.int64, device, "sample_indices")
            _tensor(sample_limits, (batch,), torch.int32, device, "sample_limits")
            target_batch = batch
        elif chunk_batch is not None:
            compact_rows = None
            target_batch, width, vocab = target_probs.shape
            batch = int(slots.shape[0])
            if int(chunk_batch) != int(target_batch) or target_batch < 1 or batch % target_batch != 0:
                raise ValueError("chunk_batch must match target_probs.shape[0] and divide full batch")
            _geometry(batch, width)
            _tensor(draft_probs, (batch, width - 1, vocab), self.draft_prob_dtype, device, "draft_probs")
            _tensor(draft_token_ids, (batch, width - 1), torch.int64, device, "draft_token_ids")
            _tensor(target_probs, (target_batch, width, vocab), torch.float32, device, "target_probs")
        else:
            compact_rows = None
            batch, width, vocab = target_probs.shape
            target_batch = batch
            _geometry(batch, width)
            for value, shape, dtype, name in ((draft_probs, (batch, width - 1, vocab), self.draft_prob_dtype, "draft_probs"),
                    (draft_token_ids, (batch, width - 1), torch.int64, "draft_token_ids"),
                    (target_probs, (batch, width, vocab), torch.float32, "target_probs")):
                _tensor(value, shape, dtype, device, name)
        self.draft_scale_blocks = triton.cdiv(vocab, self.draft_scale_block)
        if self.has_draft_block_scales:
            _tensor(
                draft_block_scales,
                (batch, width - 1, self.draft_scale_blocks),
                torch.float32,
                device,
                "draft_block_scales",
            )
        self.draft_block_scales = draft_block_scales
        self.full_batch = batch
        self.chunk_batch = None if chunk_batch is None else int(target_batch)
        self.batch_size = target_batch
        self.verify_width = width
        self.vocab_size = vocab
        self.compact_rows = compact_rows
        self.sample_indices = sample_indices
        self.sample_limits = sample_limits
        _metadata(requests, slots, generations, live_rows, batch, device)
        if vocab != requests.vocab_size:
            raise ValueError("verification vocabulary must match request state")
        for name in ("generation", "target_offset"):
            _tensor(getattr(rng, name), (requests.capacity,), torch.int64, device, f"rng.{name}")
        self.draft_probs, self.drafts, self.target_probs = draft_probs, draft_token_ids, target_probs
        self.state, self.slots, self.generations, self.live_rows, self.rng = requests, slots, generations, live_rows, rng
        self.draft_valid = torch.ones((batch, width - 1), dtype=torch.bool, device=device) if draft_valid is None else draft_valid
        self.target_valid = torch.ones((target_batch, width), dtype=torch.bool, device=device) if target_valid is None else target_valid
        _tensor(self.draft_valid, (batch, width - 1), torch.bool, device, "draft_valid")
        _tensor(self.target_valid, (target_batch, width), torch.bool, device, "target_valid")
        self.output = SpeculativeAcceptance.allocate(batch, width, device) if output is None else output
        self.output.validate(batch, width, device)
        self.rows, self.columns = torch.arange(batch, device=device), torch.arange(width, device=device)
        self.inplace_mask = bool(consume_inputs or inplace_mask)
        self._direct_cuda = type(self) is PreparedStochasticVerification and device.type == "cuda"
        if self.chunk_batch is not None and not self._direct_cuda:
            raise ValueError("chunk_batch verification requires direct CUDA verification")
        if self.has_draft_block_scales and device.type == "cuda" and not self._direct_cuda:
            raise ValueError("block-scaled draft probabilities on CUDA require direct CUDA verification")
        self.dummy = (None if (self.inplace_mask or self._direct_cuda) and dummy is None
                      else ((torch.arange(vocab, device=device) == 0).float() if dummy is None else dummy))
        if self.dummy is not None:
            _tensor(self.dummy, (vocab,), torch.float32, device, "dummy probability distribution")
        self.layout = self.scratch_layout(
            target_batch, width, vocab, inplace_mask=self.inplace_mask,
            compact_target=self.compact_target, direct_cuda=self._direct_cuda,
            compact_rows=self.compact_rows,
        )
        for name, tensor in bind_scratch(self.layout,
                                        device=device, workspace=workspace).items():
            setattr(self, name, tensor)
        self.draw_reservation = 4 * ((width + 1 + 3) // 4)
        if token_limits is not None:
            _tensor(token_limits, (batch,), torch.int32, device, "token_limits")
        self.token_limits = token_limits
        self._has_token_limits = token_limits is not None
        self._prepared = False
        self.broadcast = None
        if self.inplace_mask or self._direct_cuda or (self.has_draft_block_scales and device.type != "cuda"):
            self.probability_masks = ()
        elif self.compact_target:
            from .probability_mask import PreparedProbabilityMask

            self.probability_masks = (
                PreparedProbabilityMask(self.draft_probs, self.safe_draft_probs, self.output.valid,
                    token_limits, self.dummy, limit_offset=1, outputs=(self.safe_draft_probs,)),
            )
        else:
            from .probability_mask import PreparedProbabilityMask

            outputs = (self.safe_draft_probs, self.safe_target_probs)
            self.probability_masks = (
                PreparedProbabilityMask(self.draft_probs, self.safe_draft_probs, self.output.valid,
                    token_limits, self.dummy, limit_offset=1, outputs=outputs),
                PreparedProbabilityMask(self.target_probs, self.safe_target_probs, self.output.valid,
                    token_limits, self.dummy, limit_offset=0, outputs=outputs),
            )

    def prepare_broadcast(self, **kwargs):
        from hyperflare_recipes.components.collectives import PreparedBroadcast

        if getattr(self, "chunk_batch", None) is not None and kwargs.get("runtime") is not None:
            raise ValueError("PreparedStochasticVerification.run_chunk does not support non-local result broadcast")
        self.broadcast = PreparedBroadcast(tuple(vars(self.output).values()), **kwargs)

    def prepare(self):
        if self.target_probs.device.type != "cuda":
            raise ValueError("FlashInfer chain verification requires CUDA")
        if not self._direct_cuda:
            from flashinfer import sampling
            self._flashinfer = sampling
        for mask in self.probability_masks:
            mask.prepare()
        self._prepared = True
        self()

    def _run_direct_cuda_verify(
        self, scratch, draft_source, target_source, ids, valid, safe, generations,
        token_limits, sample_indices, sample_limits, dummy, out, *, slots, draft_block_scales=None,
    ):
        batch, width, vocab = self.batch_size, self.verify_width, self.vocab_size
        device = target_source.device
        if width > 1:
            scratch["safe_ids"].copy_(torch.where(valid[:, None], ids, 0))
        scratch["seed_bits"].copy_(self.state.seed.view(torch.int64)[safe] ^ TARGET_RNG_DOMAIN)
        scratch["offset"].copy_(torch.where(self.rng.generation[safe] == generations, self.rng.target_offset[safe], 0))
        chunks = triton.cdiv(vocab, _VERIFY_CHAIN_BLOCK)
        chunks_pad = max(16, triton.next_power_of_2(chunks))
        pos_buf = scratch.get("pos_buf")
        if pos_buf is None:
            pos_buf = torch.empty((batch,), dtype=torch.int32, device=device)
        u_buf = scratch.get("u_buf")
        if u_buf is None:
            u_buf = torch.empty((batch,), dtype=torch.float32, device=device)
        tile_sums = scratch.get("tile_sums")
        if tile_sums is None:
            tile_sums = torch.empty((batch, chunks), dtype=torch.float32, device=device)
        tile_last = scratch.get("tile_last")
        if tile_last is None:
            tile_last = torch.empty((batch, chunks), dtype=torch.int32, device=device)
        draft_arg = target_source if width == 1 else draft_source
        has_draft_scales = self.has_draft_block_scales and width > 1
        draft_scales_arg = draft_block_scales if has_draft_scales else target_source
        ids_arg = slots if width == 1 else scratch["safe_ids"]
        surv_arg = target_source if width == 1 else out.survival
        compact = self.compact_target
        compact_rows = self.compact_rows if compact else 1
        si_arg = sample_indices if compact else scratch["seed_bits"]
        sl_arg = sample_limits if compact else slots
        limited = token_limits is not None
        tl_arg = token_limits if limited else slots
        has_dummy = dummy is not None
        dummy_arg = dummy if has_dummy else target_source
        torch.library.wrap_triton(_verify_chain_prefix_kernel)[(batch,)](
            draft_arg, draft_scales_arg, target_source, ids_arg, valid, si_arg, sl_arg, tl_arg, dummy_arg,
            scratch["seed_bits"], scratch["offset"], pos_buf, u_buf,
            scratch["independent_accepted"], scratch["emitted_drafts"],
            out.token_ids, out.accepted_drafts, out.proposed_count, out.offered_drafts,
            out.rng_increment, surv_arg,
            COMPACT_ROWS=compact_rows, WIDTH=width, VOCAB=vocab, DRAW_RES=self.draw_reservation,
            COMPACT_TARGET=compact, LIMITED=limited, HAS_DUMMY=has_dummy,
            HAS_DRAFT_SCALES=has_draft_scales,
            DRAFT_SCALE_BLOCK=self.draft_scale_block,
            DRAFT_SCALE_BLOCKS=self.draft_scale_blocks,
            enable_fp_fusion=False,
        )
        torch.library.wrap_triton(_verify_chain_residual_sum_kernel)[(batch, chunks)](
            draft_arg, draft_scales_arg, target_source, si_arg, sl_arg, tl_arg, dummy_arg,
            pos_buf, tile_sums, tile_last,
            COMPACT_ROWS=compact_rows, WIDTH=width, VOCAB=vocab,
            CHUNKS=chunks, BLOCK=_VERIFY_CHAIN_BLOCK,
            COMPACT_TARGET=compact, LIMITED=limited, HAS_DUMMY=has_dummy,
            HAS_DRAFT_SCALES=has_draft_scales,
            DRAFT_SCALE_BLOCK=self.draft_scale_block,
            DRAFT_SCALE_BLOCKS=self.draft_scale_blocks,
            enable_fp_fusion=False, num_warps=8,
        )
        torch.library.wrap_triton(_verify_chain_residual_sample_kernel)[(batch,)](
            draft_arg, draft_scales_arg, target_source, si_arg, sl_arg, tl_arg, dummy_arg,
            pos_buf, u_buf, tile_sums, tile_last, out.token_ids,
            COMPACT_ROWS=compact_rows, WIDTH=width, VOCAB=vocab,
            CHUNKS=chunks, CHUNKS_PAD=chunks_pad, BLOCK=_VERIFY_CHAIN_BLOCK,
            COMPACT_TARGET=compact, LIMITED=limited, HAS_DUMMY=has_dummy,
            HAS_DRAFT_SCALES=has_draft_scales,
            DRAFT_SCALE_BLOCK=self.draft_scale_block,
            DRAFT_SCALE_BLOCKS=self.draft_scale_blocks,
            enable_fp_fusion=False, num_warps=8,
        )

    def __call__(self):
        scratch = {name: getattr(self, name) for name in self.layout}
        if self.chunk_batch is not None:
            return self.run_chunk(
                scratch, self.draft_probs, self.target_probs, self.target_valid,
                row_offset=0, out=self.output, draft_block_scales=self.draft_block_scales,
            )
        return self.run(
            scratch, self.draft_probs, self.target_probs, self.target_valid,
            draft_block_scales=self.draft_block_scales,
        )

    def run_chunk(
        self,
        scratch,
        draft_probs,
        target_probs,
        target_valid,
        *,
        row_offset: int,
        out,
        drafts=None,
        draft_valid=None,
        slots=None,
        generations=None,
        live_rows=None,
        token_limits=None,
        dummy=None,
        draft_block_scales=None,
    ):
        if not self._prepared:
            raise RuntimeError("chain verification requires prepare() before capture")
        if self.broadcast is not None and not getattr(self.broadcast, "single", False):
            raise ValueError("PreparedStochasticVerification.run_chunk does not support non-local result broadcast")
        if self.chunk_batch is None or not self._direct_cuda:
            raise RuntimeError("run_chunk requires chunk_batch direct-CUDA verification")
        cb, width, vocab = self.batch_size, self.verify_width, self.vocab_size
        full_b = self.full_batch
        b0, b1 = int(row_offset), int(row_offset) + cb
        device = target_probs.device
        slots = self.slots if slots is None else slots
        generations = self.generations if generations is None else generations
        live_rows = self.live_rows if live_rows is None else live_rows
        token_limits = self.token_limits if token_limits is None else token_limits
        if (token_limits is not None) != self._has_token_limits:
            raise ValueError("verification token limits must match the prepared mask contract")
        draft_block_scales = self.draft_block_scales if draft_block_scales is None else draft_block_scales
        if (draft_block_scales is not None) != self.has_draft_block_scales:
            raise ValueError("draft_block_scales must match the prepared verification contract")
        _tensor(draft_probs, (full_b, width - 1, vocab), self.draft_prob_dtype, device, "draft_probs")
        if self.has_draft_block_scales:
            _tensor(
                draft_block_scales,
                (full_b, width - 1, self.draft_scale_blocks),
                torch.float32,
                device,
                "draft_block_scales",
            )
        drafts = self.drafts if drafts is None else drafts
        draft_valid = self.draft_valid if draft_valid is None else draft_valid
        full_rows = torch.arange(full_b, device=device) if getattr(self, "_functional", False) else self.rows
        columns = torch.arange(width, device=device) if getattr(self, "_functional", False) else self.columns
        full_safe, full_live = _live(self.state, slots, generations, live_rows, full_rows)
        safe = full_safe[b0:b1]
        live = full_live[b0:b1]
        gen_c = generations[b0:b1]
        dp_c = draft_probs[b0:b1]
        dbs_c = None if draft_block_scales is None else draft_block_scales[b0:b1]
        d_c = drafts[b0:b1]
        dv_c = draft_valid[b0:b1]
        lim_c = None if token_limits is None else token_limits[b0:b1]
        if lim_c is None:
            valid = live & dv_c.all(-1) & target_valid.all(-1)
            valid &= ((d_c >= 0) & (d_c < self.state.vocab_size)).all(-1)
            ids = d_c
        else:
            target_used = columns[None, :] < lim_c[:, None]
            draft_used = columns[None, :-1] < lim_c[:, None] - 1
            valid = live & (dv_c | ~draft_used).all(-1) & (target_valid | ~target_used).all(-1)
            valid &= (((d_c >= 0) & (d_c < self.state.vocab_size)) | ~draft_used).all(-1)
            valid &= (lim_c >= 1) & (lim_c <= width)
            ids = torch.where(draft_used, d_c, 0)
        blocks = triton.cdiv(vocab, _SCORE_BLOCK)
        block_count = max(16, triton.next_power_of_2(blocks))
        valid = valid.clone()
        limits_arg = valid if lim_c is None else lim_c
        limited = lim_c is not None
        for probabilities, cols, limit_offset, block_scales in (
            (dp_c, width - 1, 1, dbs_c),
            (target_probs, width, 0, None),
        ):
            if cols > 0:
                has_scales = block_scales is not None
                scales_arg = block_scales if has_scales else probabilities
                block_valid = torch.empty((cb * cols, blocks), dtype=torch.int32, device=device)
                block_mass = torch.empty((cb * cols, blocks), dtype=torch.float32, device=device)
                torch.library.wrap_triton(_validate_probabilities_blocks)[(cb * cols, blocks)](
                    probabilities, limits_arg, block_valid, block_mass, scales_arg,
                    COLUMNS=cols, V=vocab, LIMITED=limited, LIMIT_OFFSET=limit_offset,
                    BLOCK=_SCORE_BLOCK, BLOCKS=blocks,
                    HAS_BLOCK_SCALES=has_scales,
                    SCALE_BLOCK=self.draft_scale_block,
                    SCALE_BLOCKS=self.draft_scale_blocks,
                    enable_fp_fusion=False,
                )
                torch.library.wrap_triton(_validate_probabilities_finish)[(cb,)](
                    block_valid, block_mass, valid,
                    COLUMNS=cols, BLOCKS=blocks, BLOCK_COUNT=block_count,
                    enable_fp_fusion=False,
                )
        out_slice = SpeculativeAcceptance(
            token_ids=out.token_ids[b0:b1],
            proposed_count=out.proposed_count[b0:b1],
            accepted_drafts=out.accepted_drafts[b0:b1],
            offered_drafts=out.offered_drafts[b0:b1],
            valid=out.valid[b0:b1],
            rng_increment=out.rng_increment[b0:b1],
            survival=out.survival[b0:b1],
        )
        out_slice.valid.copy_(valid)
        dummy_arg = (None if getattr(self, "_functional", False) else self.dummy) if dummy is None else dummy
        self._run_direct_cuda_verify(
            scratch, dp_c, target_probs, ids, valid, safe, gen_c,
            lim_c, None, None, dummy_arg, out_slice, slots=slots[b0:b1], draft_block_scales=dbs_c,
        )
        return out_slice

    def release_scratch(self):
        for name in self.layout:
            setattr(self, name, None)
        self.draft_probs = None
        self.draft_block_scales = None
        self.target_probs = None
        self.target_valid = None
        self.sample_indices = None
        self.sample_limits = None
        for mask in self.probability_masks:
            mask.source = None
            mask.destination = None
            mask.snapshot = None
            if mask.kernel is not None:
                mask.kernel.args = ()

    def functional(self, *, session=None, dynamic_inputs=False):
        self.release_scratch()
        if dynamic_inputs:
            self.slots = self.generations = self.live_rows = self.token_limits = None
        self.output = self.drafts = self.draft_valid = None
        self.rows = self.columns = self.dummy = None
        for mask in self.probability_masks:
            mask.valid = mask.dummy = None
            if dynamic_inputs:
                mask.limits = None
        self._functional = True
        if self.broadcast is not None:
            self.broadcast.functional(session=session)
        return self

    def run(self, scratch, draft_probs, target_probs, target_valid, *, drafts=None, draft_valid=None, disjoint=False, consume_inputs=False, slots=None, generations=None, live_rows=None, token_limits=None, sample_indices=None, sample_limits=None, draft_block_scales=None):
        if not self._prepared:
            raise RuntimeError("chain verification requires prepare() before capture")
        functional = getattr(self, "_functional", False)
        batch, width, vocab = self.batch_size, self.verify_width, self.vocab_size
        device = target_probs.device
        if self.compact_target:
            sample_indices = self.sample_indices if sample_indices is None else sample_indices
            sample_limits = self.sample_limits if sample_limits is None else sample_limits
            if sample_indices is None or sample_limits is None:
                raise ValueError("compact target verification requires sample_indices and sample_limits")
            _tensor(target_probs, (self.compact_rows, vocab), torch.float32, device, "target_probs")
            _tensor(sample_indices, (batch * width,), torch.int64, device, "sample_indices")
            _tensor(sample_limits, (batch,), torch.int32, device, "sample_limits")
        elif sample_indices is not None or sample_limits is not None:
            raise ValueError("compact target metadata requires PreparedStochasticVerification prepared with compact target_probs")
        slots = self.slots if slots is None else slots
        generations = self.generations if generations is None else generations
        live_rows = self.live_rows if live_rows is None else live_rows
        token_limits = self.token_limits if token_limits is None else token_limits
        if (token_limits is not None) != self._has_token_limits:
            raise ValueError("verification token limits must match the prepared mask contract")
        draft_block_scales = self.draft_block_scales if draft_block_scales is None else draft_block_scales
        if (draft_block_scales is not None) != self.has_draft_block_scales:
            raise ValueError("draft_block_scales must match the prepared verification contract")
        out = SpeculativeAcceptance.allocate(batch, width, device) if functional else self.output
        drafts = self.drafts if drafts is None else drafts
        draft_valid = self.draft_valid if draft_valid is None else draft_valid
        if self._direct_cuda or self.has_draft_block_scales:
            _tensor(draft_probs, (batch, width - 1, vocab), self.draft_prob_dtype, device, "draft_probs")
            if self.has_draft_block_scales:
                _tensor(
                    draft_block_scales,
                    (batch, width - 1, self.draft_scale_blocks),
                    torch.float32,
                    device,
                    "draft_block_scales",
                )
            if not self.compact_target:
                _tensor(target_probs, (batch, width, vocab), torch.float32, device, "target_probs")
        rows = torch.arange(batch, device=device) if functional else self.rows
        columns = torch.arange(width, device=device) if functional else self.columns
        dummy = (None if functional and self._direct_cuda
                 else ((torch.arange(vocab, device=device) == 0).float() if functional else self.dummy))
        draft_source, target_source = draft_probs, target_probs
        safe, live = _live(self.state, slots, generations, live_rows, rows)
        if token_limits is None:
            valid = live & draft_valid.all(-1) & target_valid.all(-1)
            valid &= ((drafts >= 0) & (drafts < self.state.vocab_size)).all(-1)
            ids = drafts
        else:
            target_used = columns[None, :] < token_limits[:, None]
            draft_used = columns[None, :-1] < token_limits[:, None] - 1
            valid = live & (draft_valid | ~draft_used).all(-1) & (target_valid | ~target_used).all(-1)
            valid &= (((drafts >= 0) & (drafts < self.state.vocab_size)) | ~draft_used).all(-1)
            valid &= (token_limits >= 1) & (token_limits <= width)
            ids = torch.where(draft_used, drafts, 0)
        cpu_dummy = None
        if draft_source.device.type == "cuda":
            blocks = triton.cdiv(vocab, _SCORE_BLOCK)
            block_count = max(16, triton.next_power_of_2(blocks))
            valid = valid.clone()
            limits_arg = valid if token_limits is None else token_limits
            limited = token_limits is not None
            dense_operands = (
                ((draft_source, width - 1, 1, draft_block_scales),)
                if self.compact_target
                else (
                    (draft_source, width - 1, 1, draft_block_scales),
                    (target_source, width, 0, None),
                )
            )
            for probabilities, cols, limit_offset, block_scales in dense_operands:
                if cols > 0:
                    has_scales = block_scales is not None
                    scales_arg = block_scales if has_scales else probabilities
                    block_valid = torch.empty((batch * cols, blocks), dtype=torch.int32, device=probabilities.device)
                    block_mass = torch.empty((batch * cols, blocks), dtype=torch.float32, device=probabilities.device)
                    torch.library.wrap_triton(_validate_probabilities_blocks)[(batch * cols, blocks)](
                        probabilities, limits_arg, block_valid, block_mass, scales_arg,
                        COLUMNS=cols, V=vocab, LIMITED=limited, LIMIT_OFFSET=limit_offset,
                        BLOCK=_SCORE_BLOCK, BLOCKS=blocks,
                        HAS_BLOCK_SCALES=has_scales,
                        SCALE_BLOCK=self.draft_scale_block,
                        SCALE_BLOCKS=self.draft_scale_blocks,
                        enable_fp_fusion=False,
                    )
                    torch.library.wrap_triton(_validate_probabilities_finish)[(batch,)](
                        block_valid, block_mass, valid,
                        COLUMNS=cols, BLOCKS=blocks, BLOCK_COUNT=block_count,
                        enable_fp_fusion=False,
                    )
            if self.compact_target:
                compact_used = scratch.get("compact_used")
                if compact_used is None:
                    compact_used = torch.zeros((self.compact_rows,), dtype=torch.int32, device=device)
                else:
                    compact_used.zero_()
                mark_block = 128
                torch.library.wrap_triton(_mark_compact_target_used)[(triton.cdiv(batch * width, mark_block),)](
                    sample_indices, sample_limits, limits_arg, compact_used,
                    BATCH=batch, COMPACT_ROWS=self.compact_rows, WIDTH=width,
                    LIMITED=limited, BLOCK=mark_block,
                )
                block_valid = torch.empty((self.compact_rows, blocks), dtype=torch.int32, device=device)
                block_mass = torch.empty((self.compact_rows, blocks), dtype=torch.float32, device=device)
                torch.library.wrap_triton(_validate_compact_target_blocks)[(self.compact_rows, blocks)](
                    target_source, compact_used, block_valid, block_mass,
                    V=vocab, BLOCK=_SCORE_BLOCK, BLOCKS=blocks, enable_fp_fusion=False,
                )
                torch.library.wrap_triton(_validate_compact_target_finish)[(batch,)](
                    block_valid, block_mass, sample_indices, sample_limits, limits_arg, valid,
                    COMPACT_ROWS=self.compact_rows, WIDTH=width, LIMITED=limited,
                    BLOCKS=blocks, BLOCK_COUNT=block_count, enable_fp_fusion=False,
                )
        else:
            cpu_dummy = (torch.arange(vocab, device=device) == 0).float() if dummy is None else dummy
            if self.has_draft_block_scales:
                raw_ok = (torch.isfinite(draft_probs) & (draft_probs >= 0)).all(-1)
                scale_ok = (torch.isfinite(draft_block_scales) & (draft_block_scales >= 0)).all(-1)
                if token_limits is not None:
                    valid &= ((raw_ok & scale_ok) | ~draft_used).all(-1)
                else:
                    valid &= (raw_ok & scale_ok).all(-1)
                # Reconstruct FP32 draft probabilities in place across scale blocks without
                # materializing a second full [B, W-1, V] scale tensor via repeat_interleave.
                # Always allocate a fresh contiguous FP32 buffer so in-place `.mul_` cannot
                # alias caller storage even if `draft_probs` is already FP32 or non-contiguous.
                reconstructed = draft_probs.to(
                    dtype=torch.float32,
                    copy=True,
                    memory_format=torch.contiguous_format,
                )
                if not reconstructed.is_contiguous():
                    raise RuntimeError(
                        "block-scaled draft probability reconstruction must produce a contiguous tensor"
                    )
                # Skip data_ptr() for meta, fake, functional, and proxy-mode tensors
                # (including real tensors observed under an active proxy mode during
                # tracing; eager CPU execution without proxy mode always enforces
                # non-aliasing).
                if (
                    reconstructed.numel() > 0
                    and reconstructed.device.type != "meta"
                    and draft_probs.device.type != "meta"
                    and not _is_trace_or_fake_tensor(reconstructed)
                    and not _is_trace_or_fake_tensor(draft_probs)
                    and reconstructed.data_ptr() == draft_probs.data_ptr()
                ):
                    raise RuntimeError(
                        "block-scaled draft probability reconstruction aliased caller storage before in-place scaling"
                    )
                block = self.draft_scale_block
                full_blocks = vocab // block
                if full_blocks:
                    full_vocab = full_blocks * block
                    reconstructed[..., :full_vocab].view(batch, width - 1, full_blocks, block).mul_(
                        draft_block_scales[..., :full_blocks, None]
                    )
                if full_blocks * block < vocab:
                    reconstructed[..., full_blocks * block :].mul_(
                        draft_block_scales[..., full_blocks : full_blocks + 1]
                    )
                draft_probs = reconstructed
                draft_source = draft_probs
            if self.compact_target:
                active_target = (
                    target_used if token_limits is not None
                    else torch.ones((batch, width), dtype=torch.bool, device=device)
                )
                idx_2d = sample_indices.view(batch, width)
                in_packed = (columns[None, :] < sample_limits[:, None]) & (idx_2d >= 0) & (idx_2d < self.compact_rows)
                valid &= (~active_target | in_packed).all(-1)
                gathered_target = target_source[idx_2d.clamp(0, self.compact_rows - 1)]
                target_probs = torch.where((active_target & in_packed)[:, :, None], gathered_target, cpu_dummy)
                if token_limits is not None:
                    draft_probs = torch.where(draft_used[:, :, None], draft_probs, cpu_dummy)
            elif token_limits is not None:
                draft_probs = torch.where(draft_used[:, :, None], draft_probs, cpu_dummy)
                target_probs = torch.where(target_used[:, :, None], target_probs, cpu_dummy)
            for probabilities in (draft_probs, target_probs):
                slices = _sliced(probabilities)
                entries = (torch.isfinite(slices) & (slices >= 0)).all(-1).all(-1)
                mass = slices.sum(-1).sum(-1)
                valid &= (entries & torch.isfinite(mass) & ((mass - 1).abs() <= 1e-4)).all(-1)
        out.valid.copy_(valid)
        if self._direct_cuda:
            self._run_direct_cuda_verify(
                scratch, draft_source, target_source, ids, valid, safe, generations,
                token_limits, sample_indices, sample_limits, dummy, out,
                slots=slots, draft_block_scales=draft_block_scales,
            )
            if self.broadcast is not None:
                if functional:
                    self.broadcast(tuple(vars(out).values()))
                else:
                    self.broadcast()
            return out
        if self.has_draft_block_scales and draft_source.device.type != "cuda":
            safe_draft_probs = torch.where(out.valid[:, None, None], draft_probs, cpu_dummy)
            safe_target_probs = torch.where(out.valid[:, None, None], target_probs, cpu_dummy)
        else:
            in_place = (self.inplace_mask or (consume_inputs and (disjoint or functional))) and draft_source.device.type == "cuda"
            if in_place:
                from .probability_mask import _MASK_BLOCK, _mask_invalid_probabilities, _mask_probabilities_inplace
                mask_blocks = triton.cdiv(vocab, _MASK_BLOCK)
                limits_arg = out.valid if token_limits is None else token_limits
                limited = token_limits is not None
                if dummy is None:
                    if width > 1:
                        torch.library.wrap_triton(_mask_probabilities_inplace)[(batch * (width - 1), mask_blocks)](
                            draft_source, out.valid, limits_arg,
                            COLUMNS=width - 1, VOCAB=vocab, LIMITED=limited, LIMIT_OFFSET=1, BLOCK=_MASK_BLOCK,
                        )
                    if not self.compact_target:
                        torch.library.wrap_triton(_mask_probabilities_inplace)[(batch * width, mask_blocks)](
                            target_source, out.valid, limits_arg,
                            COLUMNS=width, VOCAB=vocab, LIMITED=limited, LIMIT_OFFSET=0, BLOCK=_MASK_BLOCK,
                        )
                else:
                    if width > 1:
                        torch.library.wrap_triton(_mask_invalid_probabilities)[(batch * (width - 1), mask_blocks)](
                            draft_source, out.valid, limits_arg, dummy,
                            COLUMNS=width - 1, VOCAB=vocab, LIMITED=limited, LIMIT_OFFSET=1, BLOCK=_MASK_BLOCK,
                        )
                    if not self.compact_target:
                        torch.library.wrap_triton(_mask_invalid_probabilities)[(batch * width, mask_blocks)](
                            target_source, out.valid, limits_arg, dummy,
                            COLUMNS=width, VOCAB=vocab, LIMITED=limited, LIMIT_OFFSET=0, BLOCK=_MASK_BLOCK,
                        )
                if self.compact_target:
                    safe_target_probs = scratch["safe_target_probs"]
                    dummy_arg = target_source if dummy is None else dummy
                    torch.library.wrap_triton(_expand_compact_probabilities)[(batch * width, mask_blocks)](
                        target_source, safe_target_probs, out.valid, sample_indices, sample_limits,
                        limits_arg, dummy_arg,
                        COMPACT_ROWS=self.compact_rows, WIDTH=width, VOCAB=vocab,
                        LIMITED=limited, HAS_DUMMY=dummy is not None, BLOCK=_MASK_BLOCK,
                    )
                    safe_draft_probs = draft_source
                else:
                    safe_draft_probs, safe_target_probs = draft_source, target_source
            elif self.compact_target:
                mask_draft_inplace_cpu = (
                    draft_source.device.type != "cuda"
                    and (self.inplace_mask or (consume_inputs and (disjoint or functional)))
                    and (self.inplace_mask or "safe_draft_probs" not in scratch)
                )
                if mask_draft_inplace_cpu:
                    if width > 1:
                        draft_source.copy_(torch.where(out.valid[:, None, None], draft_probs, cpu_dummy))
                    safe_draft_probs = draft_source
                elif "safe_draft_probs" in scratch:
                    if disjoint or functional:
                        self.probability_masks[0].run_disjoint(draft_source, scratch["safe_draft_probs"],
                            out.valid, token_limits, dummy)
                    else:
                        self.probability_masks[0].stage()
                        self.probability_masks[0]()
                    safe_draft_probs = scratch["safe_draft_probs"]
                else:
                    raise ValueError(
                        "compact target verification requires 'safe_draft_probs' in scratch unless masking draft probabilities in place"
                    )
                safe_target_probs = scratch["safe_target_probs"]
                if draft_source.device.type == "cuda":
                    from .probability_mask import _MASK_BLOCK
                    mask_blocks = triton.cdiv(vocab, _MASK_BLOCK)
                    limits_arg = out.valid if token_limits is None else token_limits
                    dummy_arg = target_source if dummy is None else dummy
                    torch.library.wrap_triton(_expand_compact_probabilities)[(batch * width, mask_blocks)](
                        target_source, safe_target_probs, out.valid, sample_indices, sample_limits,
                        limits_arg, dummy_arg,
                        COMPACT_ROWS=self.compact_rows, WIDTH=width, VOCAB=vocab,
                        LIMITED=token_limits is not None, HAS_DUMMY=dummy is not None, BLOCK=_MASK_BLOCK,
                    )
                else:
                    safe_target_probs.copy_(torch.where(out.valid[:, None, None], target_probs, cpu_dummy))
            elif disjoint or functional:
                self.probability_masks[0].run_disjoint(draft_source, scratch["safe_draft_probs"],
                    out.valid, token_limits, dummy)
                self.probability_masks[1].run_disjoint(target_source, scratch["safe_target_probs"],
                    out.valid, token_limits, dummy)
                safe_draft_probs, safe_target_probs = scratch["safe_draft_probs"], scratch["safe_target_probs"]
            else:
                if token_limits is not None:
                    for mask in self.probability_masks:
                        mask.stage()
                for mask in self.probability_masks:
                    if token_limits is None:
                        mask.stage()
                    mask()
                safe_draft_probs, safe_target_probs = scratch["safe_draft_probs"], scratch["safe_target_probs"]
        scratch["safe_ids"].copy_(torch.where(valid[:, None], ids, 0))
        scratch["seed_bits"].copy_(self.state.seed.view(torch.int64)[safe] ^ TARGET_RNG_DOMAIN)
        scratch["offset"].copy_(torch.where(self.rng.generation[safe] == generations, self.rng.target_offset[safe], 0))
        scratch["independent_accepted"].zero_()
        scratch["emitted_drafts"].zero_()
        tokens, _, _ = verify_chain(safe_draft_probs, scratch["safe_ids"], safe_target_probs,
            scratch["independent_accepted"], scratch["emitted_drafts"], seed=scratch["seed_bits"], offset=scratch["offset"])
        accepted = scratch["emitted_drafts"]
        if token_limits is None:
            out.offered_drafts.fill_(drafts.shape[1])
        else:
            # The fixed-width library may accept dummy columns beyond a short
            # tail. Only the real prefix belongs to the commit contract.
            out.offered_drafts.copy_((token_limits - 1).clamp(0, drafts.shape[1]))
            accepted = torch.minimum(accepted, out.offered_drafts)
        out.token_ids.copy_(tokens)
        out.accepted_drafts.copy_(torch.where(valid, accepted, 0))
        out.proposed_count.copy_(torch.where(valid, accepted + 1, 0))
        out.rng_increment.copy_(torch.where(valid, self.draw_reservation, 0))
        out.token_ids.masked_fill_(~valid[:, None], -1)
        if drafts.shape[1]:
            indices = scratch["safe_ids"].long().unsqueeze(-1)
            draft = safe_draft_probs.gather(-1, indices).squeeze(-1)
            target = safe_target_probs[:, :-1].gather(-1, indices).squeeze(-1)
            ratio = torch.where(draft > 0, (target / draft).clamp(max=1.), (target > 0).float())
            # Serial products preserve monotonicity despite FP32 rounding at unit ratios.
            prefixes = [ratio[:, 0]]
            for depth in range(1, drafts.shape[1]):
                prefixes.append(prefixes[-1] * ratio[:, depth])
            out.survival.fill_(-1.)
            out.survival[:, :drafts.shape[1]].copy_(torch.where(valid[:, None], torch.stack(prefixes, -1), -1.))
        if self.broadcast is not None:
            if functional:
                self.broadcast(tuple(vars(out).values()))
            else:
                self.broadcast()
        return out


@dataclass
class SpeculativeCommitOutput:
    emitted_ids: torch.Tensor
    committed_input_ids: torch.Tensor
    emitted_count: torch.Tensor
    accepted_count: torch.Tensor
    accepted_drafts: torch.Tensor
    commit_column: torch.Tensor
    consumed_before: torch.Tensor
    generated_before: torch.Tensor
    history_before: torch.Tensor


class PreparedSpeculativeStateCommit:
    """Commit a verified chain prefix, optionally publishing native completion vectors.

    A round emitting t tokens commits verification input t-1, leaving emitted
    token t-1 pending. Exact snapshot maintenance selects the committed state
    column after the request's model submissions have drained.
    """

    def __init__(self, requests: DeviceRequestState, acceptance: SpeculativeAcceptance,
                 input_ids, slots, generations, live_rows, completion, frame_index,
                 submission_sequence, *, logits=None, logprobs=None, rng=None, draft_context_lag=1, token_limits=None, buffers=None,
                 verification_width=None, compact_logits=False, external_logprobs: bool = False):
        records = None if completion is None else completion.records
        batch, width = input_ids.shape
        tokens = width if completion is None else completion.token_capacity
        if width > tokens:
            raise ValueError("native speculative width exceeds completion token capacity")
        reported_width = width if verification_width is None else verification_width
        if type(reported_width) is not int or not width <= reported_width <= tokens:
            raise ValueError("verification_width must be an integer between native speculative width and completion token capacity")
        self.token_capacity = tokens
        self.verification_width = reported_width
        record_fields = VECTOR_TOKENS_FIELD + tokens
        _geometry(batch, width)
        device = input_ids.device
        if draft_context_lag is not None and (type(draft_context_lag) is not int or draft_context_lag < 0):
            raise ValueError("draft_context_lag must be a nonnegative token count or None")
        self.draft_context_lag = draft_context_lag
        self.history = getattr(requests, "ple_history", None)
        self._pool_backed_state = (
            not requests.consumed_tokens.is_contiguous()
            or requests.consumed_tokens.storage_offset() != 0
            or (
                requests.consumed_tokens.untyped_storage().nbytes()
                != requests.consumed_tokens.numel() * requests.consumed_tokens.element_size()
            )
            or self.history is not None
        )
        if token_limits is not None:
            _tensor(token_limits, (batch,), torch.int32, device, "token_limits")
        self.token_limits = token_limits
        self._batch = batch
        self._width = width
        self._replicated_compact_logits = bool(compact_logits and completion is not None and logprobs is None and not external_logprobs)
        if completion is None:
            if logits is not None or logprobs is not None or external_logprobs:
                raise ValueError("private state commit does not publish logprobs")
        elif external_logprobs:
            if logits is not None or logprobs is not None:
                raise ValueError("external_logprobs cannot be combined with raw logits or a logprob reduction")
        elif logprobs is None:
            if logits is None or logits.dtype not in (torch.bfloat16, torch.float32):
                raise ValueError("target_logits requires BF16 or FP32 storage")
            if self._replicated_compact_logits:
                if (
                    logits.ndim != 2
                    or logits.shape[0] < 1
                    or logits.shape[1] != requests.vocab_size
                    or logits.device != device
                    or not logits.is_contiguous()
                ):
                    raise ValueError("compact target_logits requires contiguous non-empty 2D [tokens,vocabulary] on request device")
            else:
                _tensor(logits, (batch, width, requests.vocab_size), logits.dtype, device, "target_logits")
        elif logits is not None:
            raise ValueError("raw target logits and a prepared logprob reduction are mutually exclusive")
        elif not callable(logprobs) or not callable(getattr(logprobs, "prepare", None)):
            raise TypeError("the logprob reduction requires prepare() and captured execution")
        _tensor(input_ids, (batch, width), torch.int64, device, "input_ids")
        _metadata(requests, slots, generations, live_rows, batch, device)
        acceptance.validate(batch, width, device)
        if completion is not None:
            validate_completion_buffers(completion.buffers(), requests.capacity, tokens)
            _tensor(records, (2, requests.capacity, record_fields), torch.int64, device, "completion_records")
            _tensor(frame_index, (1,), torch.int32, device, "frame_index")
            _tensor(submission_sequence, (1,), torch.int64, device, "submission_sequence")
        if rng is not None:
            for name in ("generation", "target_offset"):
                _tensor(getattr(rng, name), (requests.capacity,), torch.int64, device, f"rng.{name}")
        self.requested = None if completion is None else completion.requested
        logprob_logits = (
            torch.empty((batch, width, requests.vocab_size), dtype=logits.dtype, device=device)
            if self._replicated_compact_logits
            else logits
        )
        self.logprobs = (
            None if (completion is None or external_logprobs)
            else (PreparedLogprobs(logprob_logits, completion, slots, generations, live_rows, frame_index)
                  if logprobs is None else logprobs)
        )
        self.state, self.acceptance, self.inputs, self.slots = requests, acceptance, input_ids, slots
        self.generations, self.live, self.records, self.frame, self.sequence = generations, live_rows, records, frame_index, submission_sequence
        self.rng = rng
        self.rows, self.columns = torch.arange(batch, device=device), torch.arange(width, device=device)
        self.eos_columns = torch.arange(requests.eos_token_ids.shape[1], device=device)
        self.history_columns = torch.arange(2, device=device)
        def zeros(shape, dtype=torch.int64):
            return torch.zeros(shape, dtype=dtype, device=device) if buffers is None else buffers.zeros(shape, dtype)
        self.emitted_ids = zeros(input_ids.shape).fill_(-1)
        self.committed_input_ids = zeros(input_ids.shape).fill_(-1)
        self.emitted_count = zeros((batch,), torch.int32)
        self.accepted_count = zeros((batch,), torch.int32)
        self.accepted_drafts = zeros((batch,), torch.int32)
        self.commit_column = zeros((batch,), torch.int32).fill_(-1)
        self.consumed_before = zeros((batch,))
        self.generated_before = zeros((batch,))
        self.history_before = zeros((batch, 2))
        # Pool-backed request state is staged here, so compiled commits write the pool without copying it.
        self.consumed_after = zeros((requests.capacity,))
        self.history_after = zeros((requests.capacity, 2))
        # One extra entry receives the rows that own no slot.
        self.owners = zeros((requests.capacity + 1,))
        self._records = zeros((requests.capacity, record_fields))
        self.survival = None if completion is None else completion.speculative_survival
        self._survival = zeros((requests.capacity, tokens - 1), torch.float32) if self.survival is not None else None
        self.survival_columns = torch.arange(tokens - 1, device=device)
        self.idle_record = _idle_completion_record(
            record_fields, device=device, draft_context_lag=draft_context_lag)

    def prepare(self):
        if self.logprobs is not None:
            self.logprobs.prepare()
            if self._replicated_compact_logits:
                self.logprobs.release_logits()

    _output_names = ("emitted_ids", "committed_input_ids", "emitted_count", "accepted_count",
                     "accepted_drafts", "commit_column", "consumed_before", "generated_before", "history_before")
    _temporary_names = ("owners", "consumed_after", "history_after", "_records", "_survival")

    def functional(self, *, session=None, dynamic_inputs=False):
        if getattr(self, "_functional", False):
            return self
        def layout(names):
            return {name: (tuple(tensor.shape), tensor.stride(), tensor.dtype)
                    for name in names if (tensor := getattr(self, name)) is not None}
        self._output_layout = layout(self._output_names)
        self._temporary_layout = layout(self._temporary_names)
        self._record_fields = self.idle_record.numel()
        for name in (*self._output_names, *self._temporary_names, "acceptance", "inputs",
                     "rows", "columns", "eos_columns", "history_columns", "survival_columns", "idle_record"):
            setattr(self, name, None)
        if dynamic_inputs:
            self.slots = self.generations = self.live = self.token_limits = None
        if self.logprobs is not None:
            self.logprobs.functional(session=session, dynamic_inputs=dynamic_inputs)
        self._functional = True
        return self

    def _publish_logprobs(self, logits, *, slots, generations, live_rows, sample_indices):
        if self._replicated_compact_logits:
            gathered = self._gather_compact_logprobs(logits, slots, live_rows, sample_indices)
            self.logprobs.run(gathered, slots=slots, generations=generations, live_rows=live_rows)
        elif logits is None:
            self.logprobs()
        elif sample_indices is not None:
            self.logprobs.run(logits, slots=slots, generations=generations, live_rows=live_rows,
                              sample_indices=sample_indices)
        else:
            self.logprobs.run(logits, slots=slots, generations=generations, live_rows=live_rows)

    def _gather_compact_logprobs(self, logits, slots, live_rows, sample_indices):
        """Materialize the dense [batch, width, vocab] reduction input from compact rows.

        Captured replays cannot branch on request state, so the CUDA gather itself skips
        rows whose slot did not request logprobs; the reduction kernels ignore those rows,
        so unrequested rows are never copied (the capture pool still allocates the dense
        [batch, width, vocab] buffer for PreparedLogprobs). Every operand the kernel reads with
        stride one is guarded here, and any strided or non-CUDA operand falls back to the
        dense torch gather, which accepts arbitrary strides.
        """
        if logits.device.type == "cuda" and _compact_gather_operands_supported(
                logits, sample_indices, slots, self.requested):
            vocab = logits.shape[1]
            gathered = torch.empty((self._batch, self._width, vocab),
                                   dtype=logits.dtype, device=logits.device)
            blocks = triton.cdiv(vocab, _LOGPROB_GATHER_BLOCK)
            torch.library.wrap_triton(_requested_logit_row_gather)[(self._batch * self._width, blocks)](
                logits, sample_indices, self.requested, slots, live_rows, gathered,
                logits.shape[0],
                V=vocab, WIDTH=self._width, CAPACITY=self.requested.numel(),
                BLOCK=_LOGPROB_GATHER_BLOCK,
            )
            return gathered
        safe_indices = sample_indices.clamp(0, logits.shape[0] - 1)
        return logits[safe_indices].view(self._batch, self._width, -1)

    def _logprobs_requested(self, slots, live_rows) -> bool:
        if self.requested is None:
            return False
        if torch.compiler.is_compiling() or get_proxy_mode() is not None:
            return True
        try:
            if torch.cuda.is_current_stream_capturing():
                return True
        except RuntimeError:
            pass
        n_live = min(int(live_rows[0].item()), int(slots.numel()))
        if n_live <= 0:
            return False
        active_slots = slots[:n_live]
        valid = (active_slots >= 0) & (active_slots < self.requested.numel())
        if not bool(valid.any().item()):
            return False
        return bool((self.requested[active_slots[valid].long()] != 0).any().item())

    def _run_logprobs(self, logits, slots, generations, live_rows, sample_indices):
        if self.records is not None and self.logprobs is not None and self._logprobs_requested(slots, live_rows):
            self._publish_logprobs(logits, slots=slots, generations=generations,
                                   live_rows=live_rows, sample_indices=sample_indices)

    def _can_fuse_triton(self, state, inputs, out) -> bool:
        batch, width = inputs.shape
        block_w = 1 if width == 1 else max(8, triton.next_power_of_2(width))
        return (
            inputs.is_cuda and batch <= 64 and state.capacity <= 64
            and triton.next_power_of_2(batch) * block_w <= 1024
            and state.consumed_tokens.ndim == 1 and state.consumed_tokens.shape == (state.capacity,)
            and state.consumed_tokens.dtype == torch.int64
            and state.rng_counter.ndim == 1 and state.rng_counter.numel() == state.capacity
            and state.rng_counter.dtype in (torch.uint64, torch.int64)
            and all(t.is_contiguous() for t in (
                state.generation, state.status, state.error_code, state.generated_tokens,
                state.pending_token, state.max_new_tokens, state.eos_count, state.eos_token_ids,
                state.histogram, out.emitted_ids, out.committed_input_ids, out.emitted_count,
                out.accepted_count, out.accepted_drafts, out.commit_column,
                out.consumed_before, out.generated_before, out.history_before,
            ))
            and (self.history is None or (
                self.history.shape == (state.capacity, 2)
                and self.history.dtype == torch.int64 and self.history.stride(1) == 1
            ))
            and (self.rng is None or (self.rng.generation.is_contiguous() and self.rng.target_offset.is_contiguous()))
            and (self.records is None or self.records.is_contiguous())
            and (self.survival is None or self.survival.is_contiguous())
        )

    def __call__(self, logits=None, *, acceptance=None, inputs=None,
                 slots=None, generations=None, live_rows=None, token_limits=None, sample_indices=None):
        functional = getattr(self, "_functional", False)
        state = self.state
        slots = self.slots if slots is None else slots
        generations = self.generations if generations is None else generations
        live_rows = self.live if live_rows is None else live_rows
        token_limits = self.token_limits if token_limits is None else token_limits
        acceptance = self.acceptance if acceptance is None else acceptance
        inputs = self.inputs if inputs is None else inputs
        if self._replicated_compact_logits and self.records is not None:
            if logits is None or sample_indices is None:
                raise ValueError("replicated compact commit requires runtime logits and sample_indices")
            expected_device = state.histogram.device
            if (
                logits.ndim != 2
                or logits.shape[0] < 1
                or logits.shape[1] != state.vocab_size
                or logits.dtype not in (torch.bfloat16, torch.float32)
                or logits.device != expected_device
                or not logits.is_contiguous()
            ):
                raise ValueError("compact target_logits requires contiguous non-empty 2D [tokens,vocabulary] on request device")
            _tensor(sample_indices, (self._batch * self._width,), torch.int64, expected_device, "sample_indices")
        if functional:
            output = {name: torch.empty_strided(shape, stride, dtype=dtype, device=inputs.device)
                      for name, (shape, stride, dtype) in self._output_layout.items()}
            out = SpeculativeCommitOutput(**output)
        else:
            out = self
        if (
            self.history is None
            and inputs.is_cuda
            and inputs.shape[0] <= 64
            and inputs.shape[1] == self.verification_width
            and inputs.shape[1] <= 16
            and state.capacity <= 64
            and state.rng_counter.numel() == state.capacity
            and self.verification_width == inputs.shape[1]
        ):
            from hyperflare_recipes.components.sm103_inkling2_seams_kernel import loaded_if_ready

            seams = loaded_if_ready(inputs.device)
            if seams is not None:
                counter = state.rng_counter.view(torch.int64)
                seams.launch_fused_speculative_commit_pdl(
                    state.generation,
                    state.status,
                    state.error_code,
                    state.consumed_tokens,
                    state.generated_tokens,
                    state.pending_token,
                    state.max_new_tokens,
                    state.eos_token_ids,
                    state.eos_count,
                    counter,
                    state.histogram,
                    None if self.rng is None else self.rng.generation,
                    None if self.rng is None else self.rng.target_offset,
                    slots.contiguous(),
                    generations.contiguous(),
                    live_rows.contiguous(),
                    inputs.contiguous(),
                    acceptance.token_ids.contiguous(),
                    acceptance.proposed_count.contiguous(),
                    acceptance.accepted_drafts.contiguous(),
                    acceptance.offered_drafts.contiguous(),
                    acceptance.valid.contiguous(),
                    acceptance.rng_increment.contiguous(),
                    None if self.survival is None else acceptance.survival.contiguous(),
                    None if token_limits is None else token_limits.contiguous(),
                    None,
                    self.records,
                    self.survival,
                    self.frame,
                    self.sequence,
                    out.emitted_ids,
                    out.committed_input_ids,
                    out.emitted_count,
                    out.accepted_count,
                    out.accepted_drafts,
                    out.commit_column,
                    out.consumed_before,
                    out.generated_before,
                    out.history_before,
                    int(state.vocab_size),
                    int(self.token_capacity),
                    -1 if self.draft_context_lag is None else int(self.draft_context_lag),
                )
                self._run_logprobs(logits, slots, generations, live_rows, sample_indices)
                return out
        if self._can_fuse_triton(state, inputs, out):
            batch, width = inputs.shape
            block_b = triton.next_power_of_2(batch)
            block_c = triton.next_power_of_2(state.capacity)
            block_w = 1 if width == 1 else max(8, triton.next_power_of_2(width))
            slots_c = slots.contiguous()
            generations_c = generations.contiguous()
            live_c = live_rows.contiguous()
            acc_surv_c = acceptance.survival.contiguous()
            has_history = self.history is not None
            has_rng = self.rng is not None
            has_limits = token_limits is not None
            has_records = self.records is not None
            has_survival = self.survival is not None
            # Under tracing or Inductor compilation, stage strided or aliased pool views through tiny
            # contiguous buffers so functionalization never clones the backing state pool.
            stage_pool = (
                (torch.compiler.is_compiling() or get_proxy_mode() is not None)
                and (self._pool_backed_state or not state.consumed_tokens.is_contiguous())
            )
            if stage_pool:
                consumed_stage = (
                    torch.empty((state.capacity,), dtype=torch.int64, device=inputs.device)
                    if functional else self.consumed_after
                )
                if has_history:
                    history_stage = (
                        torch.empty((state.capacity, 2), dtype=torch.int64, device=inputs.device)
                        if functional else self.history_after
                    )
                else:
                    history_stage = state.generation
            else:
                consumed_stage = state.generation
                history_stage = state.generation
            elements = block_b * block_w
            if max(block_b, block_c) <= 8 and elements <= 64:
                num_warps = 1
            elif elements <= 128:
                num_warps = 2
            elif elements <= 512:
                num_warps = 4
            else:
                num_warps = 8
            torch.library.wrap_triton(_fused_speculative_commit_kernel)[(1,)](
                state.generation, state.status, state.error_code, state.consumed_tokens,
                state.generated_tokens, state.pending_token, state.max_new_tokens,
                state.eos_token_ids, state.eos_count, state.rng_counter, state.histogram,
                self.history if has_history else state.generation,
                self.rng.generation if has_rng else state.generation,
                self.rng.target_offset if has_rng else state.generation,
                token_limits.contiguous() if has_limits else slots_c,
                self.records if has_records else state.generation,
                self.survival if has_survival else acc_surv_c,
                self.frame.contiguous() if (has_records or has_survival) else live_c,
                self.sequence.contiguous() if has_records else generations_c,
                acc_surv_c,
                slots_c, generations_c, live_c, inputs.contiguous(), acceptance.token_ids.contiguous(),
                acceptance.proposed_count.contiguous(), acceptance.accepted_drafts.contiguous(),
                acceptance.offered_drafts.contiguous(), acceptance.valid.contiguous(),
                acceptance.rng_increment.contiguous(),
                out.emitted_ids, out.committed_input_ids, out.emitted_count,
                out.accepted_count, out.accepted_drafts, out.commit_column,
                out.consumed_before, out.generated_before, out.history_before,
                consumed_stage, history_stage,
                state.consumed_tokens.stride(0), state.rng_counter.stride(0),
                self.history.stride(0) if has_history else 0,
                BATCH=batch, CAPACITY=state.capacity, WIDTH=width,
                TOKEN_CAPACITY=self.token_capacity, VERIFICATION_WIDTH=self.verification_width,
                VOCAB_SIZE=state.vocab_size, EOS_WIDTH=state.eos_token_ids.shape[1],
                DRAFT_CONTEXT_LAG=-1 if self.draft_context_lag is None else int(self.draft_context_lag),
                HAS_HISTORY=has_history, HAS_RNG=has_rng, HAS_TOKEN_LIMITS=has_limits,
                HAS_RECORDS=has_records, HAS_SURVIVAL=has_survival, STAGE_POOL_STATE=stage_pool,
                BLOCK_B=block_b, BLOCK_C=block_c, BLOCK_W=block_w,
                RUNNING_STATE=RUNNING, FINISHED_STATE=FINISHED, ERROR_STATE=ERROR,
                ERR_INVALID_DIST=INVALID_DISTRIBUTION, ERR_DUP_SLOT=DUPLICATE_SLOT,
                ERR_INVALID_SPEC=INVALID_SPECULATION,
                num_warps=num_warps, num_stages=1,
            )
            if stage_pool:
                state.consumed_tokens.copy_(consumed_stage)
                if has_history:
                    self.history.copy_(history_stage)
            self._run_logprobs(logits, slots, generations, live_rows, sample_indices)
            return out
        if functional:
            if self.history is None:
                out.history_before.zero_()
            scratch = {name: torch.empty_strided(shape, stride, dtype=dtype, device=inputs.device)
                       for name, (shape, stride, dtype) in self._temporary_layout.items()}
            rows = torch.arange(inputs.shape[0], device=inputs.device)
            columns = torch.arange(inputs.shape[1], device=inputs.device)
            eos_columns = torch.arange(state.eos_token_ids.shape[1], device=inputs.device)
            history_columns = torch.arange(2, device=inputs.device)
            survival_columns = torch.arange(self.token_capacity - 1, device=inputs.device)
            idle_record = _idle_completion_record(
                self._record_fields, device=inputs.device, draft_context_lag=self.draft_context_lag)
        else:
            scratch = {name: getattr(self, name) for name in self._temporary_names}
            rows, columns = self.rows, self.columns
            eos_columns, history_columns = self.eos_columns, self.history_columns
            survival_columns, idle_record = self.survival_columns, self.idle_record
        owners = scratch["owners"]
        consumed_after, history_after = scratch["consumed_after"], scratch["history_after"]
        record_output, survival_output = scratch.get("_records"), scratch.get("_survival")
        counter = state.rng_counter.view(torch.int64)
        width = columns.numel()
        safe = slots.long().clamp(0, state.capacity - 1)
        selected = ((rows < live_rows[0]) & (live_rows[0] >= 0) & (live_rows[0] <= rows.numel())
            & (slots >= 0) & (slots < state.capacity) & (state.generation[safe] == generations))
        out.consumed_before.copy_(state.consumed_tokens[safe])
        out.generated_before.copy_(state.generated_tokens[safe])
        if self.history is not None:
            out.history_before.copy_(self.history[safe])

        # Every row commits from its slot's last selected row, which alone writes the slot's state.
        # Rows are evaluated together from the state before the round; each slot then takes its
        # owner's values in one update, so no slot is written twice whatever the core capacity.
        matches = selected[:, None] & selected[None, :] & (slots[:, None] == slots[None, :])
        count = matches.sum(1)
        # Clamp amax into [0, B - 1] so compiled reductions on non-power-of-two
        # batch capacities (e.g. B=6) never produce out-of-range indices.
        row = torch.where(matches, rows[None, :], 0).amax(1).clamp(0, rows.numel() - 1)
        leader = selected & (row == rows)
        ids = acceptance.token_ids[row]
        inputs = inputs[row]
        proposed = acceptance.proposed_count[row].long()
        accepted = acceptance.accepted_drafts[row].long()
        offered = acceptance.offered_drafts[row].long()
        distribution_valid = acceptance.valid[row]
        increment = acceptance.rng_increment[row]
        status_before, error_before = state.status[safe], state.error_code[safe]
        generated_before, pending_before = state.generated_tokens[safe], state.pending_token[safe]
        max_new_tokens = state.max_new_tokens[safe]
        remaining = (max_new_tokens - generated_before).clamp_min(0)
        enabled = (count == 1) & (status_before == RUNNING) & (remaining > 0)
        proposal = columns[None, :] < proposed[:, None]
        framing_valid = ((offered >= 0) & (offered <= width - 1)
            & (pending_before >= 0) & (pending_before < state.vocab_size)
            & (inputs[:, 0] == pending_before))
        framing_valid &= (((ids >= 0) & (ids < state.vocab_size)) | ~proposal).all(-1)
        framing_valid &= (((inputs >= 0) & (inputs < state.vocab_size)) | ~proposal).all(-1)
        framing_valid &= ((ids[:, :-1] == inputs[:, 1:]) | ~(columns[None, :-1] < accepted[:, None])).all(-1)
        if self.rng is None:
            framing_valid &= increment == 0
        else:
            framing_valid &= increment >= 0
        if token_limits is not None:
            limits = token_limits[row]
            framing_valid &= (limits >= 1) & (limits <= width)
        shape_valid = (framing_valid & (proposed >= 1) & (proposed <= width)
            & (accepted == proposed - 1) & (offered >= accepted))
        valid = distribution_valid & shape_valid
        eos = ((ids[:, :, None] == state.eos_token_ids[safe][:, None, :])
            & (eos_columns[None, None, :] < state.eos_count[safe][:, None, None])).any(-1)
        eos_position = torch.where(eos & proposal, columns[None, :] + 1, width).amin(-1)
        emitted = torch.minimum(torch.minimum(proposed, remaining), eos_position)
        if token_limits is not None:
            emitted = torch.minimum(emitted, token_limits[row])
        emitted = torch.where(enabled & valid, emitted, 0)
        emitted_drafts = torch.minimum(accepted.clamp_min(0), emitted)
        take = columns[None, :] < emitted[:, None]
        pending = ids.gather(1, (emitted - 1).clamp(0, width - 1)[:, None])[:, 0]
        consumed = state.consumed_tokens[safe] + emitted
        generated = generated_before + emitted
        terminal = (generated >= max_new_tokens) | (eos & take).any(-1)
        failed = enabled & ~valid
        duplicate = count > 1
        status = torch.where(duplicate | failed, ERROR,
            torch.where((count == 1) & (status_before == RUNNING) & (terminal | (remaining == 0)), FINISHED, status_before))
        speculation_valid = torch.where(
            distribution_valid, shape_valid, framing_valid & (shape_valid | ((proposed == 0) & (accepted == 0)))
        )
        error = torch.where(duplicate, DUPLICATE_SLOT,
            torch.where(failed, torch.where(speculation_valid, INVALID_DISTRIBUTION, INVALID_SPECULATION), error_before))
        generation = state.generation[safe]
        counter = state.rng_counter.view(torch.int64)
        counters = counter[safe] + emitted.view(-1, *([1] * (counter.dim() - 1)))
        if self.history is not None:
            history = self.history[safe]
            tail = torch.cat((history, inputs), 1).gather(1, emitted[:, None] + history_columns[None, :])
            history = torch.where((emitted > 0)[:, None], tail, history)
        if self.rng is not None:
            offset = self.rng.target_offset[safe]
            base = torch.where(self.rng.generation[safe] == generation, offset, 0)
            advance = (emitted > 0) & (increment > 0)
            rng_offset = torch.where(advance, base + increment, offset)
            rng_generation = torch.where(advance, generation, self.rng.generation[safe])
        live = enabled & valid
        if self.records is not None:
            record = torch.cat((torch.stack((generation, self.sequence.expand_as(generation), consumed, generated,
                torch.where(emitted > 0, pending, -1), status.long(), error.long(), torch.zeros_like(emitted), emitted,
                torch.where(live, offered, 0), emitted_drafts, torch.zeros_like(emitted),
                torch.full_like(emitted, -1),
                ((consumed - self.draft_context_lag).clamp_min(0) if self.draft_context_lag is not None
                 else torch.full_like(emitted, -1)),
                torch.zeros_like(emitted), torch.full_like(emitted, self.verification_width)), 1),
                torch.where(take, ids, -1), torch.full((emitted.numel(), self.token_capacity - width), -1, dtype=torch.int64, device=ids.device)), 1)

        # Records and per-row outputs precede request-state mutation: compiled graphs must not
        # re-derive enabled/valid fields from the status and token counts this round rewrites.
        out.emitted_ids.copy_(torch.where(selected[:, None] & take, ids, -1))
        out.committed_input_ids.copy_(torch.where(selected[:, None] & take, inputs, -1))
        out.emitted_count.copy_(torch.where(selected, emitted, 0))
        out.accepted_count.copy_(torch.where(selected, emitted, 0))
        out.accepted_drafts.copy_(torch.where(selected, emitted_drafts, 0))
        out.commit_column.copy_(torch.where(selected, emitted - 1, -1))
        owners.fill_(-1)
        owners.scatter_(0, torch.where(leader, safe, state.capacity), rows)
        owner = owners[:state.capacity]
        owned, source = owner >= 0, owner.clamp_min(0)
        if survival_output is not None:
            logical = torch.minimum(offered, (remaining - 1).clamp_min(0))
            if token_limits is not None:
                logical = torch.minimum(logical, (token_limits[row] - 1).clamp_min(0))
            extent = torch.minimum(logical, torch.where(emitted > emitted_drafts, logical, emitted_drafts))
            observed = owned[:, None] & live[source, None] & (survival_columns < extent[source, None])
            values = torch.cat((acceptance.survival[row][source],
                torch.full((state.capacity, self.token_capacity - width), -1., device=ids.device)), 1)
            survival_output.copy_(torch.where(observed, values, -1.))
            self.survival.index_copy_(0, self.frame.long(), survival_output.unsqueeze(0))

        def updated(tensor, values):
            mask = owned.view(-1, *([1] * (tensor.dim() - 1)))
            return torch.where(mask, values[source].to(tensor.dtype), tensor)

        def commit(tensor, values):
            tensor.copy_(updated(tensor, values))

        # Consumed tokens and history may be views of the state pool: both are read before
        # either is written, so compiled commits never materialize an updated pool.
        consumed_after.copy_(updated(state.consumed_tokens, consumed))
        if self.history is not None:
            history_after.copy_(updated(self.history, history))
        if self.records is not None:
            record_output.copy_(torch.where(owned[:, None], record[source], idle_record))
        state.histogram.view(-1).scatter_add_(0, (safe[:, None] * state.vocab_size
            + ids.clamp(0, state.vocab_size - 1)).view(-1), (take & leader[:, None]).to(torch.int32).view(-1))
        commit(state.generated_tokens, generated)
        commit(state.pending_token, torch.where(emitted > 0, pending, pending_before))
        commit(counter, counters)
        commit(state.status, status)
        commit(state.error_code, error)
        if self.rng is not None:
            commit(self.rng.target_offset, rng_offset)
            commit(self.rng.generation, rng_generation)
        state.consumed_tokens.copy_(consumed_after)
        if self.history is not None:
            self.history.copy_(history_after)
        if self.records is not None:
            self.records.index_copy_(0, self.frame.long(), record_output.unsqueeze(0))
            self._run_logprobs(logits, slots, generations, live_rows, sample_indices)
        return out


class PreparedSpeculativeCommit(PreparedSpeculativeStateCommit):
    """Commit a verified prefix and publish the prepared completion token vector."""

    def __init__(self, requests, acceptance, input_ids, slots, generations, live_rows,
                 completion, frame_index, submission_sequence, **kwargs):
        if completion is None:
            raise ValueError("native speculative commit requires completion storage")
        super().__init__(requests, acceptance, input_ids, slots, generations, live_rows,
                         completion, frame_index, submission_sequence, **kwargs)
