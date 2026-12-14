# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
"""Prepared full-vocabulary DSpark proposals with FP32 transition scores.

The sequential vocabulary-block schedule is adapted from vLLM's DS41 fused
Markov sampler (vllm/models/deepseek_v41/amd/ops/fused_markov.py at df3bd094).
Score rounding, explicit proposal probabilities and RNG domains here implement
Flare's probability-based rejection contract.

Philox counter words are token ID, logical draw low32, logical draw high32,
and a proposal-Gumbel domain; the request seed is the key. No batch coordinate
enters the noise. Four logical offsets remain reserved per draft position,
independent of vocabulary size. The proposal distribution is full softmax; target filters
remain the responsibility of stochastic verification.
"""

from dataclasses import dataclass

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from ignition.preparation.persistent import persistent_empty
from ignition.preparation.scratch import bind_scratch
from ignition.preparation.tensor_metadata import record_numeric_tensor
from ignition.preparation.triton import launch_triton, prepare_triton
from ignition.preparation.tuning import register_finalizer
from .draft_sampling import _selected_row
from .speculation import MARKOV_SCALE_BLOCK, _geometry, _metadata, _tensor

# Counter word three separates token-wise noise from scalar proposal draws.
GUMBEL_COUNTER_DOMAIN = tl.constexpr(0x47554D42)


@dataclass(frozen=True)
class RowScaledFP8MarkovWeight:
    """E4M3 transition values with one FP32 reconstruction scale per vocabulary row."""

    values: torch.Tensor
    scale: torch.Tensor

    def __post_init__(self):
        values, scale = self.values, self.scale
        if (values.ndim != 2 or values.dtype != torch.float8_e4m3fn or not values.is_contiguous()
                or values.shape[0] < 1 or values.shape[1] < 64 or values.shape[1] % 64
                or scale.shape != (values.shape[0],) or scale.dtype != torch.float32
                or not scale.is_contiguous() or values.device != scale.device):
            raise ValueError("row-scaled FP8 Markov weights require contiguous E4M3 values and FP32 row scales")

    @property
    def out_features(self):
        return self.values.shape[0]

    @property
    def in_features(self):
        return self.values.shape[1]


@torch.no_grad()
def fp8_markov_head(weight: torch.Tensor, *, rows_per_chunk=4096) -> RowScaledFP8MarkovWeight:
    """Quantize each BF16 row to E4M3 using its amax divided by 448."""
    if (weight.ndim != 2 or weight.dtype != torch.bfloat16 or not weight.is_contiguous()
            or weight.shape[0] < 1 or weight.shape[1] < 64 or weight.shape[1] % 64
            or type(rows_per_chunk) is not int or rows_per_chunk < 1):
        raise ValueError("FP8 Markov conversion requires contiguous BF16 [vocabulary, rank] weights")
    if not bool(torch.isfinite(weight).all()):
        raise ValueError("FP8 Markov conversion requires finite checkpoint weights")
    values = persistent_empty(weight.shape, dtype=torch.float8_e4m3fn, device=weight.device)
    scales = persistent_empty((weight.shape[0],), dtype=torch.float32, device=weight.device)
    for start in range(0, weight.shape[0], rows_per_chunk):
        block = weight[start:start + rows_per_chunk].float()
        scale = block.abs().amax(dim=1).clamp_min(1e-12) / 448.0
        values[start:start + rows_per_chunk] = (block / scale[:, None]).to(torch.float8_e4m3fn)
        scales[start:start + rows_per_chunk] = scale
    return RowScaledFP8MarkovWeight(values, scales)


@triton.jit
def _proposal_random_bits(Seed, Offset, token):
    # A logical draw owns an entire token counter plane; neighboring positions
    # and rounds cannot reuse token noise by shifting a vocabulary-wide offset.
    draw = Offset.to(tl.uint64)
    bits, _, _, _ = tl.philox(
        Seed,
        token.to(tl.uint32),
        draw.to(tl.uint32),
        (draw >> 32).to(tl.uint32),
        tl.full((), GUMBEL_COUNTER_DOMAIN, tl.uint32),
    )
    return bits


@triton.jit
def _token_noise(Seed, Offset, token):
    bits = _proposal_random_bits(Seed, Offset, token)
    # The positive tail uses small u, avoiding cancellation in 1-u. Keep u below
    # one so a permitted token has finite noise even when every other token is masked.
    # The FP32 value immediately below one leaves every non-endpoint draw unchanged.
    u = ((bits >> 16).to(tl.float32) * 65536.0 + (bits & 65535).to(tl.float32) + 0.5) * 2.3283064365386963e-10
    u = tl.minimum(u, 0.9999999403953552)
    return -tl.log(-libdevice.log1p(-u))


@triton.jit
def _previous(Maximum, Arg, row, BLOCKS: tl.constexpr, PAD: tl.constexpr):
    index = tl.arange(0, PAD)
    maximum = tl.load(Maximum + row * BLOCKS + index, index < BLOCKS, other=-float("inf"))
    # Inactive rows can leave NaN in scratch["maxima"] when _markov_step_tiled_2d skips
    # row >= live_rows; sanitize NaN before argmax and guard the Arg load on BLOCKS < PAD.
    maximum = tl.where(maximum == maximum, maximum, -float("inf"))
    selected = tl.argmax(maximum, 0, tie_break_left=True)
    return tl.load(Arg + row * BLOCKS + selected, mask=selected < BLOCKS, other=0)


@triton.jit
def _row_live(
    Slots,
    Generations,
    LiveRows,
    Generation,
    Status,
    row,
    CAPACITY: tl.constexpr,
    BATCH: tl.constexpr,
    RUNNING: tl.constexpr,
):
    live_rows = tl.load(LiveRows)
    selected, slot, safe = _selected_row(Slots, Generations, Generation, live_rows, row, CAPACITY, BATCH)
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
        sharing += tl.sum((other_sel & (other_gen == other_req_gen) & (slot == other_slot)).to(tl.int32), axis=0)
    return selected & (sharing <= 1) & (tl.load(Status + safe) == RUNNING)


@triton.jit
def _transition_bias(Embed, Head, HeadScale, row, token, inside,
                     RANK: tl.constexpr, CHUNK: tl.constexpr, BLOCK: tl.constexpr,
                     FP8: tl.constexpr):
    bias = tl.full((BLOCK,), 0.0, tl.float32)
    for start in tl.static_range(0, RANK, CHUNK):
        column = start + tl.arange(0, CHUNK)
        weights = tl.load(Head + token[:, None].to(tl.int64) * RANK + column[None, :],
                          inside[:, None], other=0.0).to(tl.float32)
        embedding = tl.load(Embed + row.to(tl.int64) * RANK + column).to(tl.float32)
        bias += tl.sum(weights * embedding[None, :], 1)
    if FP8:
        bias *= tl.load(HeadScale + token, inside, other=0.0).to(tl.float32)
    return bias


@triton.jit
def _row_scaled_projection(Source, Head, HeadScale, Output, V: tl.constexpr,
                           RANK: tl.constexpr, BLOCK: tl.constexpr, CHUNK: tl.constexpr):
    block, row = tl.program_id(0), tl.program_id(1)
    token = block * BLOCK + tl.arange(0, BLOCK)
    inside = token < V
    bias = _transition_bias(Source, Head, HeadScale, row, token, inside,
                            RANK, CHUNK, BLOCK, True)
    tl.store(Output + row * V + token, bias, inside)


class PreparedRowScaledFP8MarkovProjection:
    """Write FP32 transition bias from BF16 embeddings and row-scaled E4M3 weights."""

    def __init__(self, source, weight: RowScaledFP8MarkovWeight, output, *, session, name):
        if (not isinstance(weight, RowScaledFP8MarkovWeight)
                or source.ndim != 2 or source.dtype != torch.bfloat16 or not source.is_contiguous()
                or source.shape[1] != weight.in_features or source.device != weight.values.device
                or output.shape != (source.shape[0], weight.out_features)
                or output.dtype != torch.float32 or not output.is_contiguous()
                or output.device != source.device):
            raise ValueError("row-scaled FP8 Markov projection requires BF16 rows and caller-owned FP32 logits")
        self.source, self.weight, self.output = source, weight, output
        self.kernel = None
        record_numeric_tensor(weight.values)
        record_numeric_tensor(weight.scale)
        register_finalizer(session, self.prepare)

    def prepare(self):
        weight = self.weight
        self.kernel = prepare_triton(_row_scaled_projection,
            (self.source, weight.values, weight.scale, self.output),
            (triton.cdiv(weight.out_features, 256), self.source.shape[0], 1),
            V=weight.out_features, RANK=weight.in_features, BLOCK=256, CHUNK=64,
            num_warps=4, enable_fp_fusion=False)

    def functional(self, *, session):
        self.output_layout = (tuple(self.output.shape), self.output.dtype)
        register_finalizer(session, self._release_examples)
        return self

    def _release_examples(self):
        self.kernel.args = (None, self.weight.values, self.weight.scale, None)
        self.source = self.output = None

    def __call__(self, source):
        if self.kernel is None:
            raise RuntimeError("row-scaled FP8 Markov projection requires preparation")
        shape, dtype = self.output_layout
        output = torch.empty(shape, dtype=dtype, device=source.device)
        operation = self.kernel
        launch_triton(operation.kernel, operation.compiled,
            (source, self.weight.values, self.weight.scale, output), operation.grid, **operation.options)
        return output


@triton.jit
def _resolve_previous(
    Pending,
    Tokens,
    LseMax,
    Bad,
    PreviousMax,
    PreviousArg,
    Slots,
    Generations,
    LiveRows,
    Generation,
    Status,
    block,
    row,
    V: tl.constexpr,
    DEPTH: tl.constexpr,
    STEP: tl.constexpr,
    BLOCKS: tl.constexpr,
    PAD: tl.constexpr,
    CAPACITY: tl.constexpr,
    BATCH: tl.constexpr,
    RUNNING: tl.constexpr,
):
    if STEP == 0:
        previous = tl.load(Pending + row)
    else:
        previous = _previous(PreviousMax, PreviousArg, row, BLOCKS, PAD)
        prior_block = tl.arange(0, PAD)
        previous_maxima = tl.load(
            LseMax + (row * DEPTH + STEP - 1) * BLOCKS + prior_block, prior_block < BLOCKS, other=-float("inf")
        )
        previous_bad = tl.load(Bad + (row * DEPTH + STEP - 1) * BLOCKS + prior_block, prior_block < BLOCKS, other=0)
        previous_maximum = tl.max(previous_maxima, 0)
        previous_valid = (
            _row_live(Slots, Generations, LiveRows, Generation, Status, row, CAPACITY, BATCH, RUNNING)
            & (tl.sum(previous_bad.to(tl.int32), 0) == 0)
            & (previous_maximum == previous_maximum)
            & (tl.abs(previous_maximum) < float("inf"))
        )
        previous = tl.where(previous_valid, previous, 0)
        if block == 0:
            tl.store(Tokens + row * DEPTH + STEP - 1, previous)
    return tl.minimum(tl.maximum(previous, 0), V - 1)


@triton.jit
def _finish_markov_row(
    row,
    previous,
    bias,
    Base,
    Tokens,
    Scores,
    LseMax,
    LseSum,
    Bad,
    Maximum,
    Arg,
    Seeds,
    Offsets,
    Histogram,
    Slots,
    Params,
    Grammar,
    GrammarEnabled,
    base_row_stride,
    base_step_stride,
    hist_stride,
    mask_stride,
    block,
    token,
    inside,
    V: tl.constexpr,
    DEPTH: tl.constexpr,
    STEP: tl.constexpr,
    BLOCKS: tl.constexpr,
    CAPACITY: tl.constexpr,
    BLOCK: tl.constexpr,
    BLOCK_SCALED: tl.constexpr = False,
):
    score = (
        tl.load(Base + row * base_row_stride + STEP * base_step_stride + token, inside, other=0.0).to(tl.float32) + bias
    )
    safe = tl.minimum(tl.maximum(tl.load(Slots + row).to(tl.int64), 0), CAPACITY - 1)
    temperature = tl.load(Params + safe * 6)
    repetition = tl.load(Params + safe * 6 + 3)
    presence = tl.load(Params + safe * 6 + 4)
    frequency = tl.load(Params + safe * 6 + 5)
    neutral = (
        (repetition == 1.0) & (presence.to(tl.int32, bitcast=True) == 0) & (frequency.to(tl.int32, bitcast=True) == 0)
    )
    if not neutral:
        count = tl.load(Histogram + safe * hist_stride + token, inside, other=0)
        for index in tl.static_range(STEP):
            if index == STEP - 1:
                candidate = previous
            else:
                candidate = tl.load(Tokens + row * DEPTH + index)
            count += (token == candidate).to(tl.int32)
        adjusted = tl.where(score > 0, tl.div_rn(score, repetition), score * repetition)
        score = tl.where(count > 0, adjusted, score)
        score = score - (count > 0).to(tl.float32) * presence - count.to(tl.float32) * frequency
    score = tl.div_rn(score, tl.where(temperature > 0, temperature, 1.0))
    if tl.load(GrammarEnabled + safe) != 0:
        word = tl.load(Grammar + safe * mask_stride + token // 32, inside, other=0)
        score = tl.where(((word >> (token % 32)) & 1) != 0, score, -float("inf"))
    score = tl.where(inside, score, -float("inf"))
    score_max = tl.max(score, 0)
    finite_max = (score_max == score_max) & (tl.abs(score_max) < float("inf"))
    safe_score_max = tl.where(finite_max, score_max, 0.0)
    exponential = tl.exp(score - safe_score_max)
    partial = (row * DEPTH + STEP) * BLOCKS + block
    tl.store(LseMax + partial, score_max)
    tl.store(Bad + partial, tl.sum((inside & ((score != score) | (score == float("inf")))).to(tl.int32), 0) != 0)
    if BLOCK_SCALED:
        exp_safe = tl.where(
            inside & finite_max & (exponential == exponential) & (exponential < float("inf")),
            exponential,
            0.0,
        )
        exp_bf16 = exp_safe.to(tl.bfloat16)
        exp_q = exp_bf16.to(tl.float32)
        tl.store(LseSum + partial, tl.sum(exp_q, 0))
        tl.store(Scores + (row * DEPTH + STEP) * V + token, exp_bf16, inside)
        sample_score = tl.where(exp_q > 0.0, safe_score_max + tl.log(exp_q), -float("inf"))
    else:
        tl.store(LseSum + partial, tl.sum(exponential, 0))
        tl.store(Scores + (row * DEPTH + STEP) * V + token, score, inside)
        sample_score = score
    draw = tl.load(Offsets + row) + 4 * STEP
    noised = sample_score + _token_noise(tl.load(Seeds + row), draw, token)
    noised = tl.where(inside & (noised == noised), noised, -float("inf"))
    index = tl.argmax(noised, 0, tie_break_left=True)
    tl.store(Maximum + row * BLOCKS + block, tl.max(noised, 0))
    tl.store(Arg + row * BLOCKS + block, block * BLOCK + index)


@triton.jit
def _resolve_prev_kernel(
    Pending,
    Tokens,
    LseMax,
    Bad,
    PreviousMax,
    PreviousArg,
    Slots,
    Generations,
    LiveRows,
    Generation,
    Status,
    V: tl.constexpr,
    DEPTH: tl.constexpr,
    STEP: tl.constexpr,
    BLOCKS: tl.constexpr,
    PAD: tl.constexpr,
    CAPACITY: tl.constexpr,
    BATCH: tl.constexpr,
    RUNNING: tl.constexpr,
):
    row = tl.program_id(0)
    previous = _previous(PreviousMax, PreviousArg, row, BLOCKS, PAD)
    prior_block = tl.arange(0, PAD)
    previous_maxima = tl.load(
        LseMax + (row * DEPTH + STEP - 1) * BLOCKS + prior_block, prior_block < BLOCKS, other=-float("inf")
    )
    previous_bad = tl.load(Bad + (row * DEPTH + STEP - 1) * BLOCKS + prior_block, prior_block < BLOCKS, other=0)
    previous_maximum = tl.max(previous_maxima, 0)
    previous_valid = (
        _row_live(Slots, Generations, LiveRows, Generation, Status, row, CAPACITY, BATCH, RUNNING)
        & (tl.sum(previous_bad.to(tl.int32), 0) == 0)
        & (previous_maximum == previous_maximum)
        & (tl.abs(previous_maximum) < float("inf"))
    )
    previous = tl.where(previous_valid, previous, 0)
    tl.store(Tokens + row * DEPTH + STEP - 1, previous)


@triton.jit
def _reduce_lse_kernel(
    LseMax,
    LseSum,
    Bad,
    Maximum,
    Arg,
    Tokens,
    Valid,
    OutMax,
    OutTotal,
    BlockScales,
    Slots,
    Generations,
    LiveRows,
    Generation,
    Status,
    DEPTH: tl.constexpr,
    ACTIVE_DEPTH: tl.constexpr,
    BLOCKS: tl.constexpr,
    PAD: tl.constexpr,
    CAPACITY: tl.constexpr,
    BATCH: tl.constexpr,
    RUNNING: tl.constexpr,
    WRITE_BLOCK_SCALES: tl.constexpr = False,
):
    row, step = tl.program_id(0), tl.program_id(1)
    partial = tl.arange(0, PAD)
    if ACTIVE_DEPTH < DEPTH:
        if step >= ACTIVE_DEPTH:
            tl.store(Tokens + row * DEPTH + step, 0)
            tl.store(Valid + row * DEPTH + step, False)
            if WRITE_BLOCK_SCALES:
                tl.store(
                    BlockScales + (row * DEPTH + step) * BLOCKS + partial,
                    tl.zeros((PAD,), dtype=tl.float32),
                    partial < BLOCKS,
                )
            return
    maxima = tl.load(LseMax + (row * DEPTH + step) * BLOCKS + partial, partial < BLOCKS, other=-float("inf"))
    sums = tl.load(LseSum + (row * DEPTH + step) * BLOCKS + partial, partial < BLOCKS, other=0.0)
    bad = tl.load(Bad + (row * DEPTH + step) * BLOCKS + partial, partial < BLOCKS, other=0)
    maximum = tl.max(maxima, 0)
    total = tl.sum(tl.where(partial < BLOCKS, sums * tl.exp(maxima - maximum), 0.0), 0)
    scores_valid = (
        _row_live(Slots, Generations, LiveRows, Generation, Status, row, CAPACITY, BATCH, RUNNING)
        & (tl.sum(bad.to(tl.int32), 0) == 0)
        & (maximum == maximum)
        & (tl.abs(maximum) < float("inf"))
    )
    valid = scores_valid & (total > 0.0) & (total < float("inf"))
    tl.store(OutMax + row * DEPTH + step, maximum)
    tl.store(OutTotal + row * DEPTH + step, total)
    tl.store(Valid + row * DEPTH + step, valid)
    if WRITE_BLOCK_SCALES:
        safe_max = tl.where(valid, maximum, 0.0)
        safe_total = tl.where(valid, total, 1.0)
        scale_diff = tl.where(valid & (partial < BLOCKS) & (maxima == maxima), maxima - safe_max, -float("inf"))
        scales = tl.where(valid & (partial < BLOCKS), tl.exp(scale_diff) / safe_total, 0.0)
        tl.store(BlockScales + (row * DEPTH + step) * BLOCKS + partial, scales, partial < BLOCKS)
    if step == ACTIVE_DEPTH - 1:
        token_valid = scores_valid if ACTIVE_DEPTH < DEPTH else valid
        tl.store(Tokens + row * DEPTH + step, tl.where(token_valid, _previous(Maximum, Arg, row, BLOCKS, PAD), 0))


@triton.jit
def _normalize_fast(
    Scores,
    OutMax,
    OutTotal,
    Valid,
    TileMass,
    V: tl.constexpr,
    DEPTH: tl.constexpr,
    ACTIVE_DEPTH: tl.constexpr,
    BLOCK: tl.constexpr,
    BLOCKS: tl.constexpr = 0,
    HAS_MASSES: tl.constexpr = False,
):
    block, row, step = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    token = block * BLOCK + tl.arange(0, BLOCK)
    inside = token < V
    if ACTIVE_DEPTH < DEPTH:
        if step >= ACTIVE_DEPTH:
            tl.store(Scores + (row * DEPTH + step) * V + token, (token == 0).to(tl.float32), inside)
            if HAS_MASSES:
                tl.store(TileMass + (row * DEPTH + step) * BLOCKS + block, (block == 0).to(tl.float32))
            return
    valid = tl.load(Valid + row * DEPTH + step)
    if not valid:
        tl.store(Scores + (row * DEPTH + step) * V + token, (token == 0).to(tl.float32), inside)
        if HAS_MASSES:
            tl.store(TileMass + (row * DEPTH + step) * BLOCKS + block, (block == 0).to(tl.float32))
        return
    maximum = tl.load(OutMax + row * DEPTH + step)
    total = tl.load(OutTotal + row * DEPTH + step)
    score = tl.load(Scores + (row * DEPTH + step) * V + token, inside, other=-float("inf"))
    final_q = tl.exp(score - maximum) / total
    tl.store(Scores + (row * DEPTH + step) * V + token, final_q, inside)
    if HAS_MASSES:
        masked_q = tl.where(inside, final_q, 0.0)
        bad_q = (
            tl.sum(((masked_q < 0) | (masked_q != masked_q) | (masked_q == float("inf"))).to(tl.int32), 0)
            != 0
        )
        tl.store(
            TileMass + (row * DEPTH + step) * BLOCKS + block,
            tl.where(bad_q, float("nan"), tl.sum(masked_q, 0)),
        )


@triton.jit
def _markov_step_batched(
    Base,
    Embed,
    Head,
    HeadScale,
    Pending,
    Tokens,
    Scores,
    LseMax,
    LseSum,
    Bad,
    PreviousMax,
    PreviousArg,
    Maximum,
    Arg,
    Seeds,
    Offsets,
    Histogram,
    Slots,
    Generations,
    LiveRows,
    Generation,
    Status,
    Params,
    Grammar,
    GrammarEnabled,
    base_row_stride,
    base_step_stride,
    hist_stride,
    mask_stride,
    V: tl.constexpr,
    RANK: tl.constexpr,
    DEPTH: tl.constexpr,
    STEP: tl.constexpr,
    BLOCKS: tl.constexpr,
    PAD: tl.constexpr,
    CAPACITY: tl.constexpr,
    BATCH: tl.constexpr,
    RUNNING: tl.constexpr,
    BLOCK: tl.constexpr,
    CHUNK: tl.constexpr,
    FP8: tl.constexpr,
    BLOCK_SCALED: tl.constexpr = False,
):
    block = tl.program_id(0)
    r0 = tl.program_id(1) * 2
    r1 = r0 + 1
    token = block * BLOCK + tl.arange(0, BLOCK)
    inside = token < V
    if STEP == 0:
        p0 = tl.minimum(tl.maximum(tl.load(Pending + r0), 0), V - 1)
        p1 = tl.minimum(tl.maximum(tl.load(Pending + r1), 0), V - 1)
    else:
        p0 = tl.minimum(tl.maximum(tl.load(Tokens + r0 * DEPTH + STEP - 1), 0), V - 1)
        p1 = tl.minimum(tl.maximum(tl.load(Tokens + r1 * DEPTH + STEP - 1), 0), V - 1)
    if RANK >= 64:
        acc = tl.zeros((BLOCK, 16), dtype=tl.float32)
        cols = tl.arange(0, 16)
        c0 = cols == 0
        c1 = cols == 1
        zeros_e = tl.full((CHUNK, 16), 0.0, tl.bfloat16)
        for start in tl.static_range(0, RANK, CHUNK):
            column = start + tl.arange(0, CHUNK)
            weights = tl.load(Head + token[:, None].to(tl.int64) * RANK + column[None, :],
                              inside[:, None], other=0.0).to(tl.bfloat16)
            e0 = tl.load(Embed + p0.to(tl.int64) * RANK + column).to(tl.bfloat16)
            e1 = tl.load(Embed + p1.to(tl.int64) * RANK + column).to(tl.bfloat16)
            e = tl.where(c0[None, :], e0[:, None], tl.where(c1[None, :], e1[:, None], zeros_e))
            acc = tl.dot(weights, e, acc, out_dtype=tl.float32)
        b0 = tl.sum(tl.where(c0[None, :], acc, 0.0), axis=1)
        b1 = tl.sum(tl.where(c1[None, :], acc, 0.0), axis=1)
    else:
        b0 = tl.full((BLOCK,), 0.0, tl.float32)
        b1 = tl.full((BLOCK,), 0.0, tl.float32)
        for start in tl.static_range(0, RANK, CHUNK):
            column = start + tl.arange(0, CHUNK)
            weights = tl.load(Head + token[:, None].to(tl.int64) * RANK + column[None, :],
                              inside[:, None], other=0.0).to(tl.float32)
            e0 = tl.load(Embed + p0.to(tl.int64) * RANK + column).to(tl.float32)
            e1 = tl.load(Embed + p1.to(tl.int64) * RANK + column).to(tl.float32)
            b0 += tl.sum(weights * e0[None, :], 1)
            b1 += tl.sum(weights * e1[None, :], 1)
    if FP8:
        scale = tl.load(HeadScale + token, inside, other=0.0).to(tl.float32)
        b0 *= scale
        b1 *= scale
    _finish_markov_row(
        r0, p0, b0, Base, Tokens, Scores, LseMax, LseSum, Bad, Maximum, Arg,
        Seeds, Offsets, Histogram, Slots, Params, Grammar, GrammarEnabled,
        base_row_stride, base_step_stride, hist_stride, mask_stride,
        block, token, inside, V, DEPTH, STEP, BLOCKS, CAPACITY, BLOCK, BLOCK_SCALED,
    )
    _finish_markov_row(
        r1, p1, b1, Base, Tokens, Scores, LseMax, LseSum, Bad, Maximum, Arg,
        Seeds, Offsets, Histogram, Slots, Params, Grammar, GrammarEnabled,
        base_row_stride, base_step_stride, hist_stride, mask_stride,
        block, token, inside, V, DEPTH, STEP, BLOCKS, CAPACITY, BLOCK, BLOCK_SCALED,
    )


@triton.jit
def _markov_step_batched4(
    Base,
    Embed,
    Head,
    HeadScale,
    Pending,
    Tokens,
    Scores,
    LseMax,
    LseSum,
    Bad,
    PreviousMax,
    PreviousArg,
    Maximum,
    Arg,
    Seeds,
    Offsets,
    Histogram,
    Slots,
    Generations,
    LiveRows,
    Generation,
    Status,
    Params,
    Grammar,
    GrammarEnabled,
    base_row_stride,
    base_step_stride,
    hist_stride,
    mask_stride,
    V: tl.constexpr,
    RANK: tl.constexpr,
    DEPTH: tl.constexpr,
    STEP: tl.constexpr,
    BLOCKS: tl.constexpr,
    PAD: tl.constexpr,
    CAPACITY: tl.constexpr,
    BATCH: tl.constexpr,
    RUNNING: tl.constexpr,
    BLOCK: tl.constexpr,
    CHUNK: tl.constexpr,
    FP8: tl.constexpr,
    BLOCK_SCALED: tl.constexpr = False,
):
    block = tl.program_id(0)
    token = block * BLOCK + tl.arange(0, BLOCK)
    inside = token < V
    if STEP == 0:
        p0 = tl.minimum(tl.maximum(tl.load(Pending + 0), 0), V - 1)
        p1 = tl.minimum(tl.maximum(tl.load(Pending + 1), 0), V - 1)
        p2 = tl.minimum(tl.maximum(tl.load(Pending + 2), 0), V - 1)
        p3 = tl.minimum(tl.maximum(tl.load(Pending + 3), 0), V - 1)
    else:
        p0 = tl.minimum(tl.maximum(tl.load(Tokens + 0 * DEPTH + STEP - 1), 0), V - 1)
        p1 = tl.minimum(tl.maximum(tl.load(Tokens + 1 * DEPTH + STEP - 1), 0), V - 1)
        p2 = tl.minimum(tl.maximum(tl.load(Tokens + 2 * DEPTH + STEP - 1), 0), V - 1)
        p3 = tl.minimum(tl.maximum(tl.load(Tokens + 3 * DEPTH + STEP - 1), 0), V - 1)
    if RANK >= 64:
        acc = tl.zeros((BLOCK, 16), dtype=tl.float32)
        cols = tl.arange(0, 16)
        c0 = cols == 0
        c1 = cols == 1
        c2 = cols == 2
        c3 = cols == 3
        zeros_e = tl.full((CHUNK, 16), 0.0, tl.bfloat16)
        for start in tl.static_range(0, RANK, CHUNK):
            column = start + tl.arange(0, CHUNK)
            weights = tl.load(Head + token[:, None].to(tl.int64) * RANK + column[None, :],
                              inside[:, None], other=0.0).to(tl.bfloat16)
            e0 = tl.load(Embed + p0.to(tl.int64) * RANK + column).to(tl.bfloat16)
            e1 = tl.load(Embed + p1.to(tl.int64) * RANK + column).to(tl.bfloat16)
            e2 = tl.load(Embed + p2.to(tl.int64) * RANK + column).to(tl.bfloat16)
            e3 = tl.load(Embed + p3.to(tl.int64) * RANK + column).to(tl.bfloat16)
            e = tl.where(
                c0[None, :], e0[:, None],
                tl.where(
                    c1[None, :], e1[:, None],
                    tl.where(
                        c2[None, :], e2[:, None],
                        tl.where(c3[None, :], e3[:, None], zeros_e),
                    ),
                ),
            )
            acc = tl.dot(weights, e, acc, out_dtype=tl.float32)
        b0 = tl.sum(tl.where(c0[None, :], acc, 0.0), axis=1)
        b1 = tl.sum(tl.where(c1[None, :], acc, 0.0), axis=1)
        b2 = tl.sum(tl.where(c2[None, :], acc, 0.0), axis=1)
        b3 = tl.sum(tl.where(c3[None, :], acc, 0.0), axis=1)
    else:
        b0 = tl.full((BLOCK,), 0.0, tl.float32)
        b1 = tl.full((BLOCK,), 0.0, tl.float32)
        b2 = tl.full((BLOCK,), 0.0, tl.float32)
        b3 = tl.full((BLOCK,), 0.0, tl.float32)
        for start in tl.static_range(0, RANK, CHUNK):
            column = start + tl.arange(0, CHUNK)
            weights = tl.load(Head + token[:, None].to(tl.int64) * RANK + column[None, :],
                              inside[:, None], other=0.0).to(tl.float32)
            e0 = tl.load(Embed + p0.to(tl.int64) * RANK + column).to(tl.float32)
            e1 = tl.load(Embed + p1.to(tl.int64) * RANK + column).to(tl.float32)
            e2 = tl.load(Embed + p2.to(tl.int64) * RANK + column).to(tl.float32)
            e3 = tl.load(Embed + p3.to(tl.int64) * RANK + column).to(tl.float32)
            b0 += tl.sum(weights * e0[None, :], 1)
            b1 += tl.sum(weights * e1[None, :], 1)
            b2 += tl.sum(weights * e2[None, :], 1)
            b3 += tl.sum(weights * e3[None, :], 1)
    if FP8:
        scale = tl.load(HeadScale + token, inside, other=0.0).to(tl.float32)
        b0 *= scale
        b1 *= scale
        b2 *= scale
        b3 *= scale
    _finish_markov_row(
        0, p0, b0, Base, Tokens, Scores, LseMax, LseSum, Bad, Maximum, Arg,
        Seeds, Offsets, Histogram, Slots, Params, Grammar, GrammarEnabled,
        base_row_stride, base_step_stride, hist_stride, mask_stride,
        block, token, inside, V, DEPTH, STEP, BLOCKS, CAPACITY, BLOCK, BLOCK_SCALED,
    )
    _finish_markov_row(
        1, p1, b1, Base, Tokens, Scores, LseMax, LseSum, Bad, Maximum, Arg,
        Seeds, Offsets, Histogram, Slots, Params, Grammar, GrammarEnabled,
        base_row_stride, base_step_stride, hist_stride, mask_stride,
        block, token, inside, V, DEPTH, STEP, BLOCKS, CAPACITY, BLOCK, BLOCK_SCALED,
    )
    _finish_markov_row(
        2, p2, b2, Base, Tokens, Scores, LseMax, LseSum, Bad, Maximum, Arg,
        Seeds, Offsets, Histogram, Slots, Params, Grammar, GrammarEnabled,
        base_row_stride, base_step_stride, hist_stride, mask_stride,
        block, token, inside, V, DEPTH, STEP, BLOCKS, CAPACITY, BLOCK, BLOCK_SCALED,
    )
    _finish_markov_row(
        3, p3, b3, Base, Tokens, Scores, LseMax, LseSum, Bad, Maximum, Arg,
        Seeds, Offsets, Histogram, Slots, Params, Grammar, GrammarEnabled,
        base_row_stride, base_step_stride, hist_stride, mask_stride,
        block, token, inside, V, DEPTH, STEP, BLOCKS, CAPACITY, BLOCK, BLOCK_SCALED,
    )


@triton.jit
def _markov_step_batched8(
    Base,
    Embed,
    Head,
    HeadScale,
    Pending,
    Tokens,
    Scores,
    LseMax,
    LseSum,
    Bad,
    PreviousMax,
    PreviousArg,
    Maximum,
    Arg,
    Seeds,
    Offsets,
    Histogram,
    Slots,
    Generations,
    LiveRows,
    Generation,
    Status,
    Params,
    Grammar,
    GrammarEnabled,
    base_row_stride,
    base_step_stride,
    hist_stride,
    mask_stride,
    V: tl.constexpr,
    RANK: tl.constexpr,
    DEPTH: tl.constexpr,
    STEP: tl.constexpr,
    BLOCKS: tl.constexpr,
    PAD: tl.constexpr,
    CAPACITY: tl.constexpr,
    BATCH: tl.constexpr,
    RUNNING: tl.constexpr,
    BLOCK: tl.constexpr,
    CHUNK: tl.constexpr,
    FP8: tl.constexpr,
    BLOCK_SCALED: tl.constexpr = False,
):
    block = tl.program_id(0)
    row_base = tl.program_id(1) * 8
    token = block * BLOCK + tl.arange(0, BLOCK)
    inside = token < V
    if STEP == 0:
        p0 = tl.minimum(tl.maximum(tl.load(Pending + row_base + 0), 0), V - 1)
        p1 = tl.minimum(tl.maximum(tl.load(Pending + row_base + 1), 0), V - 1)
        p2 = tl.minimum(tl.maximum(tl.load(Pending + row_base + 2), 0), V - 1)
        p3 = tl.minimum(tl.maximum(tl.load(Pending + row_base + 3), 0), V - 1)
        p4 = tl.minimum(tl.maximum(tl.load(Pending + row_base + 4), 0), V - 1)
        p5 = tl.minimum(tl.maximum(tl.load(Pending + row_base + 5), 0), V - 1)
        p6 = tl.minimum(tl.maximum(tl.load(Pending + row_base + 6), 0), V - 1)
        p7 = tl.minimum(tl.maximum(tl.load(Pending + row_base + 7), 0), V - 1)
    else:
        p0 = tl.minimum(tl.maximum(tl.load(Tokens + (row_base + 0) * DEPTH + STEP - 1), 0), V - 1)
        p1 = tl.minimum(tl.maximum(tl.load(Tokens + (row_base + 1) * DEPTH + STEP - 1), 0), V - 1)
        p2 = tl.minimum(tl.maximum(tl.load(Tokens + (row_base + 2) * DEPTH + STEP - 1), 0), V - 1)
        p3 = tl.minimum(tl.maximum(tl.load(Tokens + (row_base + 3) * DEPTH + STEP - 1), 0), V - 1)
        p4 = tl.minimum(tl.maximum(tl.load(Tokens + (row_base + 4) * DEPTH + STEP - 1), 0), V - 1)
        p5 = tl.minimum(tl.maximum(tl.load(Tokens + (row_base + 5) * DEPTH + STEP - 1), 0), V - 1)
        p6 = tl.minimum(tl.maximum(tl.load(Tokens + (row_base + 6) * DEPTH + STEP - 1), 0), V - 1)
        p7 = tl.minimum(tl.maximum(tl.load(Tokens + (row_base + 7) * DEPTH + STEP - 1), 0), V - 1)
    if RANK >= 64:
        acc = tl.zeros((BLOCK, 16), dtype=tl.float32)
        cols = tl.arange(0, 16)
        c0 = cols == 0
        c1 = cols == 1
        c2 = cols == 2
        c3 = cols == 3
        c4 = cols == 4
        c5 = cols == 5
        c6 = cols == 6
        c7 = cols == 7
        zeros_e = tl.full((CHUNK, 16), 0.0, tl.bfloat16)
        for start in tl.static_range(0, RANK, CHUNK):
            column = start + tl.arange(0, CHUNK)
            weights = tl.load(Head + token[:, None].to(tl.int64) * RANK + column[None, :],
                              inside[:, None], other=0.0).to(tl.bfloat16)
            e0 = tl.load(Embed + p0.to(tl.int64) * RANK + column).to(tl.bfloat16)
            e1 = tl.load(Embed + p1.to(tl.int64) * RANK + column).to(tl.bfloat16)
            e2 = tl.load(Embed + p2.to(tl.int64) * RANK + column).to(tl.bfloat16)
            e3 = tl.load(Embed + p3.to(tl.int64) * RANK + column).to(tl.bfloat16)
            e4 = tl.load(Embed + p4.to(tl.int64) * RANK + column).to(tl.bfloat16)
            e5 = tl.load(Embed + p5.to(tl.int64) * RANK + column).to(tl.bfloat16)
            e6 = tl.load(Embed + p6.to(tl.int64) * RANK + column).to(tl.bfloat16)
            e7 = tl.load(Embed + p7.to(tl.int64) * RANK + column).to(tl.bfloat16)
            e = tl.where(
                c0[None, :], e0[:, None],
                tl.where(
                    c1[None, :], e1[:, None],
                    tl.where(
                        c2[None, :], e2[:, None],
                        tl.where(
                            c3[None, :], e3[:, None],
                            tl.where(
                                c4[None, :], e4[:, None],
                                tl.where(
                                    c5[None, :], e5[:, None],
                                    tl.where(
                                        c6[None, :], e6[:, None],
                                        tl.where(c7[None, :], e7[:, None], zeros_e),
                                    ),
                                ),
                            ),
                        ),
                    ),
                ),
            )
            acc = tl.dot(weights, e, acc, out_dtype=tl.float32)
        if FP8:
            scale = tl.load(HeadScale + token, inside, other=0.0).to(tl.float32)
            acc *= scale[:, None]
        for r_idx in tl.static_range(8):
            pr = (
                p0 if r_idx == 0 else (
                p1 if r_idx == 1 else (
                p2 if r_idx == 2 else (
                p3 if r_idx == 3 else (
                p4 if r_idx == 4 else (
                p5 if r_idx == 5 else (
                p6 if r_idx == 6 else p7))))))
            )
            br = tl.sum(tl.where((cols == r_idx)[None, :], acc, 0.0), axis=1)
            _finish_markov_row(
                row_base + r_idx, pr, br, Base, Tokens, Scores, LseMax, LseSum, Bad, Maximum, Arg,
                Seeds, Offsets, Histogram, Slots, Params, Grammar, GrammarEnabled,
                base_row_stride, base_step_stride, hist_stride, mask_stride,
                block, token, inside, V, DEPTH, STEP, BLOCKS, CAPACITY, BLOCK, BLOCK_SCALED,
            )
    else:
        for r_idx in tl.static_range(8):
            pr = (
                p0 if r_idx == 0 else (
                p1 if r_idx == 1 else (
                p2 if r_idx == 2 else (
                p3 if r_idx == 3 else (
                p4 if r_idx == 4 else (
                p5 if r_idx == 5 else (
                p6 if r_idx == 6 else p7))))))
            )
            br = _transition_bias(Embed, Head, HeadScale, pr, token, inside, RANK, CHUNK, BLOCK, FP8)
            _finish_markov_row(
                row_base + r_idx, pr, br, Base, Tokens, Scores, LseMax, LseSum, Bad, Maximum, Arg,
                Seeds, Offsets, Histogram, Slots, Params, Grammar, GrammarEnabled,
                base_row_stride, base_step_stride, hist_stride, mask_stride,
                block, token, inside, V, DEPTH, STEP, BLOCKS, CAPACITY, BLOCK, BLOCK_SCALED,
            )


@triton.jit
def _markov_step_tiled_2d(
    Base,
    Embed,
    Head,
    HeadScale,
    Pending,
    Tokens,
    Scores,
    LseMax,
    LseSum,
    Bad,
    PreviousMax,
    PreviousArg,
    Maximum,
    Arg,
    Seeds,
    Offsets,
    Histogram,
    Slots,
    Generations,
    LiveRows,
    Generation,
    Status,
    Params,
    Grammar,
    GrammarEnabled,
    base_row_stride,
    base_step_stride,
    hist_stride,
    mask_stride,
    V: tl.constexpr,
    RANK: tl.constexpr,
    DEPTH: tl.constexpr,
    STEP: tl.constexpr,
    BLOCKS: tl.constexpr,
    PAD: tl.constexpr,
    CAPACITY: tl.constexpr,
    BATCH: tl.constexpr,
    RUNNING: tl.constexpr,
    BLOCK: tl.constexpr,
    CHUNK: tl.constexpr,
    FP8: tl.constexpr,
    ROW_TILE: tl.constexpr,
    BLOCK_SCALED: tl.constexpr = False,
):
    """Vectorized 2D Markov transition step with row-tile-first grid for L2 Head reuse.

    Invariant: rows at ``row >= live_rows`` are skipped and their scratch slots
    (``lse_max``, ``lse_sum``, ``bad``, ``maximum``, ``arg``) are left untouched;
    downstream ``_previous`` sanitizes ``NaN`` maxima and masks ``Arg`` loads by
    ``selected < BLOCKS``, ``_resolve_previous`` / ``_reduce_lse_kernel`` gate
    outputs on ``_row_live``, and ``_normalize_fast`` exits early on ``not valid``.
    """
    row_base = tl.program_id(0) * ROW_TILE
    block = tl.program_id(1)
    live_rows = tl.minimum(tl.maximum(tl.load(LiveRows), 0), BATCH)
    if row_base >= live_rows:
        return
    token = block * BLOCK + tl.arange(0, BLOCK)
    inside = token < V
    cols = tl.arange(0, ROW_TILE)
    rows = row_base + cols
    row_live = rows < live_rows
    if STEP == 0:
        p_vec = tl.minimum(tl.maximum(tl.load(Pending + rows, mask=row_live, other=0), 0), V - 1)
    else:
        p_vec = tl.minimum(tl.maximum(tl.load(Tokens + rows * DEPTH + STEP - 1, mask=row_live, other=0), 0), V - 1)
    acc = tl.zeros((BLOCK, ROW_TILE), dtype=tl.float32)
    for start in tl.static_range(0, RANK, CHUNK):
        column = start + tl.arange(0, CHUNK)
        weights = tl.load(
            Head + token[:, None].to(tl.int64) * RANK + column[None, :],
            inside[:, None],
            other=0.0,
            eviction_policy="evict_last",
        ).to(tl.bfloat16)
        e = tl.load(Embed + p_vec[None, :].to(tl.int64) * RANK + column[:, None]).to(tl.bfloat16)
        acc = tl.dot(weights, e, acc, out_dtype=tl.float32)
    if FP8:
        scale = tl.load(HeadScale + token, inside, other=0.0).to(tl.float32)
        acc *= scale[:, None]
    mask2d = inside[:, None] & row_live[None, :]
    rows_i64 = rows.to(tl.int64)
    step_off = tl.full((), STEP, tl.int64) * base_step_stride
    base_ptrs = Base + rows_i64[None, :] * base_row_stride + step_off + token[:, None]
    score = tl.load(base_ptrs, mask=mask2d, other=0.0, eviction_policy="evict_first").to(tl.float32) + acc
    safe = tl.where(
        row_live,
        tl.minimum(tl.maximum(tl.load(Slots + rows, mask=row_live, other=0).to(tl.int64), 0), CAPACITY - 1),
        0,
    )
    temperature = tl.load(Params + safe * 6)
    repetition = tl.load(Params + safe * 6 + 3)
    presence = tl.load(Params + safe * 6 + 4)
    frequency = tl.load(Params + safe * 6 + 5)
    neutral = (
        (repetition == 1.0)
        & (presence.to(tl.int32, bitcast=True) == 0)
        & (frequency.to(tl.int32, bitcast=True) == 0)
    )
    if tl.sum((row_live & (~neutral)).to(tl.int32), axis=0) != 0:
        count = tl.load(
            Histogram + safe[None, :] * hist_stride + token[:, None],
            mask=mask2d & (~neutral[None, :]),
            other=0,
        )
        for index in tl.static_range(STEP):
            if index == STEP - 1:
                candidate = p_vec
            else:
                candidate = tl.load(Tokens + rows * DEPTH + index, mask=row_live, other=0)
            count += (token[:, None] == candidate[None, :]).to(tl.int32)
        adjusted = tl.where(score > 0, tl.div_rn(score, repetition[None, :]), score * repetition[None, :])
        has_count = count > 0
        penalized = (
            tl.where(has_count, adjusted, score)
            - has_count.to(tl.float32) * presence[None, :]
            - count.to(tl.float32) * frequency[None, :]
        )
        score = tl.where(neutral[None, :], score, penalized)
    score = tl.div_rn(score, tl.where(temperature > 0, temperature, 1.0)[None, :])
    gram_en = row_live & (tl.load(GrammarEnabled + safe) != 0)
    if tl.sum(gram_en.to(tl.int32), axis=0) != 0:
        word = tl.load(
            Grammar + safe[None, :] * mask_stride + (token // 32)[:, None],
            mask=mask2d & gram_en[None, :],
            other=0,
        )
        allowed = ((word >> (token % 32)[:, None]) & 1) != 0
        score = tl.where((~gram_en[None, :]) | allowed, score, -float("inf"))
    score = tl.where(inside[:, None], score, -float("inf"))
    score_max = tl.max(score, axis=0)
    finite_max = (score_max == score_max) & (tl.abs(score_max) < float("inf"))
    safe_score_max = tl.where(finite_max, score_max, 0.0)
    exponential = tl.exp(score - safe_score_max[None, :])
    partial = (rows * DEPTH + STEP) * BLOCKS + block
    tl.store(LseMax + partial, score_max, mask=row_live)
    bad = tl.sum((inside[:, None] & ((score != score) | (score == float("inf")))).to(tl.int32), axis=0) != 0
    tl.store(Bad + partial, bad, mask=row_live)
    score_ptrs = Scores + (rows_i64[None, :] * DEPTH + STEP) * V + token[:, None]
    if BLOCK_SCALED:
        exp_safe = tl.where(
            inside[:, None] & finite_max[None, :] & (exponential == exponential) & (exponential < float("inf")),
            exponential,
            0.0,
        )
        exp_bf16 = exp_safe.to(tl.bfloat16)
        exp_q = exp_bf16.to(tl.float32)
        tl.store(LseSum + partial, tl.sum(exp_q, axis=0), mask=row_live)
        tl.store(score_ptrs, exp_bf16, mask=mask2d, eviction_policy="evict_first")
        sample_score = tl.where(exp_q > 0.0, safe_score_max[None, :] + tl.log(exp_q), -float("inf"))
    else:
        tl.store(LseSum + partial, tl.sum(exponential, axis=0), mask=row_live)
        tl.store(score_ptrs, score, mask=mask2d, eviction_policy="evict_first")
        sample_score = score
    draw = tl.load(Offsets + rows, mask=row_live, other=0) + 4 * STEP
    seeds = tl.load(Seeds + rows, mask=row_live, other=0)
    noised = sample_score + _token_noise(seeds[None, :], draw[None, :], token[:, None])
    noised = tl.where(inside[:, None] & (noised == noised), noised, -float("inf"))
    noised_max, noised_idx = tl.max(noised, axis=0, return_indices=True, return_indices_tie_break_left=True)
    tl.store(Maximum + rows * BLOCKS + block, noised_max, mask=row_live)
    tl.store(Arg + rows * BLOCKS + block, block * BLOCK + noised_idx, mask=row_live)


@triton.jit
def _markov_step(
    Base,
    Embed,
    Head,
    HeadScale,
    Pending,
    Tokens,
    Scores,
    LseMax,
    LseSum,
    Bad,
    PreviousMax,
    PreviousArg,
    Maximum,
    Arg,
    Seeds,
    Offsets,
    Histogram,
    Slots,
    Generations,
    LiveRows,
    Generation,
    Status,
    Params,
    Grammar,
    GrammarEnabled,
    base_row_stride,
    base_step_stride,
    hist_stride,
    mask_stride,
    V: tl.constexpr,
    RANK: tl.constexpr,
    DEPTH: tl.constexpr,
    STEP: tl.constexpr,
    BLOCKS: tl.constexpr,
    PAD: tl.constexpr,
    CAPACITY: tl.constexpr,
    BATCH: tl.constexpr,
    RUNNING: tl.constexpr,
    BLOCK: tl.constexpr,
    CHUNK: tl.constexpr,
    FP8: tl.constexpr,
    PRE_RESOLVED: tl.constexpr = False,
    BLOCK_SCALED: tl.constexpr = False,
):
    block, row = tl.program_id(0), tl.program_id(1)
    token = block * BLOCK + tl.arange(0, BLOCK)
    inside = token < V
    if STEP == 0:
        previous = tl.load(Pending + row)
    elif PRE_RESOLVED:
        previous = tl.load(Tokens + row * DEPTH + STEP - 1)
    else:
        previous = _previous(PreviousMax, PreviousArg, row, BLOCKS, PAD)
        prior_block = tl.arange(0, PAD)
        previous_maxima = tl.load(
            LseMax + (row * DEPTH + STEP - 1) * BLOCKS + prior_block, prior_block < BLOCKS, other=-float("inf")
        )
        previous_bad = tl.load(Bad + (row * DEPTH + STEP - 1) * BLOCKS + prior_block, prior_block < BLOCKS, other=0)
        previous_maximum = tl.max(previous_maxima, 0)
        previous_valid = (
            _row_live(Slots, Generations, LiveRows, Generation, Status, row, CAPACITY, BATCH, RUNNING)
            & (tl.sum(previous_bad.to(tl.int32), 0) == 0)
            & (previous_maximum == previous_maximum)
            & (tl.abs(previous_maximum) < float("inf"))
        )
        previous = tl.where(previous_valid, previous, 0)
        if block == 0:
            tl.store(Tokens + row * DEPTH + STEP - 1, previous)
    previous = tl.minimum(tl.maximum(previous, 0), V - 1)
    if RANK >= 64:
        acc = tl.zeros((BLOCK, 16), dtype=tl.float32)
        c0 = tl.arange(0, 16) == 0
        zeros_e = tl.full((CHUNK, 16), 0.0, tl.bfloat16)
        for start in tl.static_range(0, RANK, CHUNK):
            column = start + tl.arange(0, CHUNK)
            weights = tl.load(Head + token[:, None].to(tl.int64) * RANK + column[None, :],
                              inside[:, None], other=0.0).to(tl.bfloat16)
            emb = tl.load(Embed + previous.to(tl.int64) * RANK + column).to(tl.bfloat16)
            e = tl.where(c0[None, :], emb[:, None], zeros_e)
            acc = tl.dot(weights, e, acc, out_dtype=tl.float32)
        bias = tl.sum(tl.where(c0[None, :], acc, 0.0), axis=1)
        if FP8:
            bias *= tl.load(HeadScale + token, inside, other=0.0).to(tl.float32)
    else:
        bias = _transition_bias(Embed, Head, HeadScale, previous, token, inside,
                                RANK, CHUNK, BLOCK, FP8)
    score = (
        tl.load(Base + row * base_row_stride + STEP * base_step_stride + token, inside, other=0.0).to(tl.float32) + bias
    )
    safe = tl.minimum(tl.maximum(tl.load(Slots + row).to(tl.int64), 0), CAPACITY - 1)
    temperature = tl.load(Params + safe * 6)
    repetition = tl.load(Params + safe * 6 + 3)
    presence = tl.load(Params + safe * 6 + 4)
    frequency = tl.load(Params + safe * 6 + 5)
    neutral = (
        (repetition == 1.0) & (presence.to(tl.int32, bitcast=True) == 0) & (frequency.to(tl.int32, bitcast=True) == 0)
    )
    if not neutral:
        count = tl.load(Histogram + safe * hist_stride + token, inside, other=0)
        for index in tl.static_range(STEP):
            if index == STEP - 1:
                candidate = previous
            else:
                candidate = tl.load(Tokens + row * DEPTH + index)
            count += (token == candidate).to(tl.int32)
        adjusted = tl.where(score > 0, tl.div_rn(score, repetition), score * repetition)
        score = tl.where(count > 0, adjusted, score)
        score = score - (count > 0).to(tl.float32) * presence - count.to(tl.float32) * frequency
    score = tl.div_rn(score, tl.where(temperature > 0, temperature, 1.0))
    if tl.load(GrammarEnabled + safe) != 0:
        word = tl.load(Grammar + safe * mask_stride + token // 32, inside, other=0)
        score = tl.where(((word >> (token % 32)) & 1) != 0, score, -float("inf"))
    score = tl.where(inside, score, -float("inf"))
    score_max = tl.max(score, 0)
    finite_max = (score_max == score_max) & (tl.abs(score_max) < float("inf"))
    safe_score_max = tl.where(finite_max, score_max, 0.0)
    exponential = tl.exp(score - safe_score_max)
    partial = (row * DEPTH + STEP) * BLOCKS + block
    tl.store(LseMax + partial, score_max)
    tl.store(Bad + partial, tl.sum((inside & ((score != score) | (score == float("inf")))).to(tl.int32), 0) != 0)
    if BLOCK_SCALED:
        exp_safe = tl.where(
            inside & finite_max & (exponential == exponential) & (exponential < float("inf")),
            exponential,
            0.0,
        )
        exp_bf16 = exp_safe.to(tl.bfloat16)
        exp_q = exp_bf16.to(tl.float32)
        tl.store(LseSum + partial, tl.sum(exp_q, 0))
        tl.store(Scores + (row * DEPTH + STEP) * V + token, exp_bf16, inside)
        sample_score = tl.where(exp_q > 0.0, safe_score_max + tl.log(exp_q), -float("inf"))
    else:
        tl.store(LseSum + partial, tl.sum(exponential, 0))
        tl.store(Scores + (row * DEPTH + STEP) * V + token, score, inside)
        sample_score = score
    draw = tl.load(Offsets + row) + 4 * STEP
    noised = sample_score + _token_noise(tl.load(Seeds + row), draw, token)
    noised = tl.where(inside & (noised == noised), noised, -float("inf"))
    index = tl.argmax(noised, 0, tie_break_left=True)
    tl.store(Maximum + row * BLOCKS + block, tl.max(noised, 0))
    tl.store(Arg + row * BLOCKS + block, block * BLOCK + index)


@triton.jit
def _normalize(
    Scores,
    LseMax,
    LseSum,
    Bad,
    Maximum,
    Arg,
    Tokens,
    Valid,
    Slots,
    Generations,
    LiveRows,
    Generation,
    Status,
    V: tl.constexpr,
    DEPTH: tl.constexpr,
    ACTIVE_DEPTH: tl.constexpr,
    BLOCKS: tl.constexpr,
    PAD: tl.constexpr,
    CAPACITY: tl.constexpr,
    BATCH: tl.constexpr,
    RUNNING: tl.constexpr,
    BLOCK: tl.constexpr,
):
    block, row, step = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    token = block * BLOCK + tl.arange(0, BLOCK)
    if ACTIVE_DEPTH < DEPTH:
        if step >= ACTIVE_DEPTH:
            tl.store(Scores + (row * DEPTH + step) * V + token, (token == 0).to(tl.float32), token < V)
            if block == 0:
                tl.store(Tokens + row * DEPTH + step, 0)
                tl.store(Valid + row * DEPTH + step, False)
            return
    partial = tl.arange(0, PAD)
    maxima = tl.load(LseMax + (row * DEPTH + step) * BLOCKS + partial, partial < BLOCKS, other=-float("inf"))
    sums = tl.load(LseSum + (row * DEPTH + step) * BLOCKS + partial, partial < BLOCKS, other=0.0)
    bad = tl.load(Bad + (row * DEPTH + step) * BLOCKS + partial, partial < BLOCKS, other=0)
    maximum = tl.max(maxima, 0)
    total = tl.sum(tl.where(partial < BLOCKS, sums * tl.exp(maxima - maximum), 0.0), 0)
    scores_valid = (
        _row_live(Slots, Generations, LiveRows, Generation, Status, row, CAPACITY, BATCH, RUNNING)
        & (tl.sum(bad.to(tl.int32), 0) == 0)
        & (maximum == maximum)
        & (tl.abs(maximum) < float("inf"))
    )
    valid = scores_valid & (total > 0.0) & (total < float("inf"))
    score = tl.load(Scores + (row * DEPTH + step) * V + token, token < V, other=-float("inf"))
    q = tl.exp(score - maximum) / total
    tl.store(Scores + (row * DEPTH + step) * V + token, tl.where(valid, q, (token == 0).to(tl.float32)), token < V)
    if block == 0:
        tl.store(Valid + row * DEPTH + step, valid)
        if step == ACTIVE_DEPTH - 1:
            # At an interior step the full chain emits the token at the start of its successor.
            token_valid = scores_valid if ACTIVE_DEPTH < DEPTH else valid
            tl.store(Tokens + row * DEPTH + step, tl.where(token_valid, _previous(Maximum, Arg, row, BLOCKS, PAD), 0))


class PreparedMarkovProposals:
    """Generate a conditional proposal block and retain full FP32 rejection probabilities.

    Base logits retain BF16/FP32 storage. Transition arithmetic, logits addition
    and retained proposal probabilities are FP32 for BF16 or row-scaled E4M3
    weights. The proposal softmax intentionally omits target top-k/top-p/min-p
    filters; verification applies the actual target policy and its positive
    residual distribution.
    """

    @staticmethod
    def scratch_layout(batch, depth, vocab, *, block=None):
        if block is None:
            block = 128
        blocks = triton.cdiv(vocab, block)
        return dict(
            maxima=((2, batch, blocks), torch.float32),
            arguments=((2, batch, blocks), torch.int64),
            lse_max=((batch, depth, blocks), torch.float32),
            lse_sum=((batch, depth, blocks), torch.float32),
            bad=((batch, depth, blocks), torch.bool),
            out_max=((batch, depth), torch.float32),
            out_total=((batch, depth), torch.float32),
        )

    def __init__(
        self,
        base,
        embedding,
        head,
        pending,
        tokens,
        probabilities,
        valid,
        requests,
        slots,
        generations,
        live_rows,
        seeds,
        offsets,
        *,
        workspace=None,
        proposal_capacity=None,
        tile_masses=None,
        block_scales=None,
    ):
        if base.ndim != 3 or tokens.ndim != 2:
            raise ValueError("fused Markov logits require request, draft and vocabulary dimensions")
        batch, available, vocab = base.shape
        depth = tokens.shape[1]
        self.active_depth = depth if proposal_capacity is None else proposal_capacity
        if type(self.active_depth) is not int or not 0 <= self.active_depth <= available <= depth:
            raise ValueError("proposal capacity must fit the available logits and logical Markov block")
        _geometry(batch, depth + 1)
        fp8 = isinstance(head, RowScaledFP8MarkovWeight)
        values = head.values if fp8 else head
        scale = head.scale if fp8 else None
        if (
            base.dtype not in (torch.bfloat16, torch.float32)
            or base.stride(-1) != 1
            or not 1 <= depth < (1 << 31) - 1
            or not isinstance(values, torch.Tensor)
            or embedding.shape != values.shape
            or values.shape[0] != vocab
            or values.shape[1] % 64
            or values.dtype != (torch.float8_e4m3fn if fp8 else torch.bfloat16)
            or embedding.dtype != torch.bfloat16
            or not values.is_contiguous()
            or not embedding.is_contiguous()
            or values.device != base.device
            or embedding.device != base.device
            or base.stride(1) < vocab
            or base.stride(0) < available * base.stride(1)
        ):
            raise ValueError(
                "fused Markov proposals require strided BF16/FP32 logits and contiguous BF16 or row-scaled E4M3 tables"
            )
        if requests.vocab_size != vocab:
            raise ValueError("fused Markov vocabulary must match request state")
        _metadata(requests, slots, generations, live_rows, batch, base.device)
        self.block = MARKOV_SCALE_BLOCK
        scale_blocks = triton.cdiv(vocab, self.block)
        if block_scales is not None and tile_masses is not None:
            raise ValueError("block-scaled Markov proposals cannot be combined with tile_masses")
        self.block_scaled = block_scales is not None
        prob_dtype = torch.bfloat16 if self.block_scaled else torch.float32
        for tensor, shape, dtype, name in (
            (pending, (batch,), torch.int64, "pending"),
            (tokens, (batch, depth), torch.int64, "proposal tokens"),
            (probabilities, (batch, depth, vocab), prob_dtype, "proposal probabilities"),
            (valid, (batch, depth), torch.bool, "proposal validity"),
            (seeds, (batch,), torch.int64, "proposal seeds"),
            (offsets, (batch,), torch.int64, "proposal offsets"),
        ):
            _tensor(tensor, shape, dtype, base.device, name)
        if block_scales is not None:
            _tensor(block_scales, (batch, depth, scale_blocks), torch.float32, base.device, "proposal block scales")
        self.block_scales = block_scales
        self.base, self.embedding, self.head, self.pending = (base, embedding, head, pending)
        self.head_values, self.head_scale = values, scale
        if fp8:
            record_numeric_tensor(values)
            record_numeric_tensor(scale)
        self.tokens, self.probabilities, self.valid = tokens, probabilities, valid
        norm_blocks = triton.cdiv(vocab, 256)
        if tile_masses is not None:
            _tensor(tile_masses, (batch, depth, norm_blocks), torch.float32, base.device, "proposal tile masses")
        self.tile_masses, self.has_masses = tile_masses, tile_masses is not None
        self.state, self.slots, self.generations, self.live_rows = (requests, slots, generations, live_rows)
        self.seeds, self.offsets = seeds, offsets
        self.batch, self.depth, self.vocab = batch, depth, vocab
        self.scratch = bind_scratch(self.scratch_layout(batch, depth, vocab, block=self.block), device=base.device, workspace=workspace)
        self.kernels = None

    def prepare(self):
        from ignition.components.sampling import RUNNING

        b, d, v, block = self.batch, self.depth, self.vocab, self.block
        n = triton.cdiv(v, block)
        rank = self.head_values.shape[1]
        is_fp8 = self.head_scale is not None
        use_tiled_2d = b >= 16 and b % 16 == 0 and rank >= 64
        tiled_rows = 32 if (use_tiled_2d and b % 32 == 0 and (b >= 128 or (not is_fp8 and b >= 32))) else 16
        use_b8 = (not use_tiled_2d) and b >= 8 and b % 8 == 0
        chunk = 128 if (rank >= 128 and rank % 128 == 0) else 64
        step_warps = 2 if ((b == 4 or use_b8) and rank >= 256) else 4
        common = dict(
            V=v,
            RANK=rank,
            DEPTH=d,
            BLOCKS=n,
            PAD=triton.next_power_of_2(n),
            CAPACITY=self.state.capacity,
            BATCH=b,
            RUNNING=RUNNING,
            BLOCK=block,
            CHUNK=chunk,
            FP8=is_fp8,
            BLOCK_SCALED=self.block_scaled,
            num_warps=step_warps,
            enable_fp_fusion=False,
        )
        kernels = []
        s = self.scratch
        self.pre_resolve = b >= 1
        if use_tiled_2d:
            step_kernel = _markov_step_tiled_2d
            step_grid = (b // tiled_rows, n, 1)
        elif use_b8:
            step_kernel = _markov_step_batched8
            step_grid = (n, b // 8, 1)
        elif b == 4:
            step_kernel = _markov_step_batched4
            step_grid = (n, 1, 1)
        elif b % 2 == 0:
            step_kernel = _markov_step_batched
            step_grid = (n, b // 2, 1)
        else:
            step_kernel = _markov_step
            step_grid = (n, b, 1)
        resolve_ops = []
        step_ops = []
        for step in range(self.active_depth):
            before, after = (step - 1) % 2, step % 2
            if self.pre_resolve and step > 0:
                rop = prepare_triton(
                    _resolve_prev_kernel,
                    (
                        self.pending,
                        self.tokens,
                        s["lse_max"],
                        s["bad"],
                        s["maxima"][before],
                        s["arguments"][before],
                        self.slots,
                        self.generations,
                        self.live_rows,
                        self.state.generation,
                        self.state.status,
                    ),
                    (b, 1, 1),
                    V=v,
                    DEPTH=d,
                    STEP=step,
                    BLOCKS=n,
                    PAD=triton.next_power_of_2(n),
                    CAPACITY=self.state.capacity,
                    BATCH=b,
                    RUNNING=RUNNING,
                    num_warps=4,
                    enable_fp_fusion=False,
                )
                resolve_ops.append(rop)
                kernels.append(rop)
            else:
                resolve_ops.append(None)
            if step_kernel is _markov_step:
                step_extra = dict(PRE_RESOLVED=self.pre_resolve)
            elif step_kernel is _markov_step_tiled_2d:
                step_extra = dict(ROW_TILE=tiled_rows, num_stages=2)
            else:
                step_extra = {}
            sop = prepare_triton(
                step_kernel,
                (
                    self.base,
                    self.embedding,
                    self.head_values,
                    self.head_values if self.head_scale is None else self.head_scale,
                    self.pending,
                    self.tokens,
                    self.probabilities,
                    s["lse_max"],
                    s["lse_sum"],
                    s["bad"],
                    s["maxima"][before],
                    s["arguments"][before],
                    s["maxima"][after],
                    s["arguments"][after],
                    self.seeds,
                    self.offsets,
                    self.state.histogram,
                    self.slots,
                    self.generations,
                    self.live_rows,
                    self.state.generation,
                    self.state.status,
                    self.state.parameters,
                    self.state.grammar_mask,
                    self.state.grammar_enabled,
                    self.base.stride(0),
                    self.base.stride(1),
                    self.state.histogram.stride(0),
                    self.state.grammar_mask.stride(0),
                ),
                step_grid,
                STEP=step,
                **step_extra,
                **common,
            )
            step_ops.append(sop)
            kernels.append(sop)
        if self.pre_resolve:
            dummy_scales = (
                self.block_scales
                if self.block_scaled
                else torch.empty((1,), dtype=torch.float32, device=self.base.device)
            )
            self.reduce_lse_op = prepare_triton(
                _reduce_lse_kernel,
                (
                    s["lse_max"],
                    s["lse_sum"],
                    s["bad"],
                    s["maxima"][(self.active_depth - 1) % 2],
                    s["arguments"][(self.active_depth - 1) % 2],
                    self.tokens,
                    self.valid,
                    s["out_max"],
                    s["out_total"],
                    dummy_scales,
                    self.slots,
                    self.generations,
                    self.live_rows,
                    self.state.generation,
                    self.state.status,
                ),
                (b, d, 1),
                DEPTH=d,
                ACTIVE_DEPTH=self.active_depth,
                BLOCKS=n,
                PAD=triton.next_power_of_2(n),
                CAPACITY=self.state.capacity,
                BATCH=b,
                RUNNING=RUNNING,
                WRITE_BLOCK_SCALES=self.block_scaled,
                num_warps=4,
                enable_fp_fusion=False,
            )
            if self.block_scaled:
                self.norm_op = None
                assert self.norm_op is None
                kernels.append(self.reduce_lse_op)
            else:
                norm_blocks = triton.cdiv(v, 256)
                self.norm_op = prepare_triton(
                    _normalize_fast,
                    (
                        self.probabilities,
                        s["out_max"],
                        s["out_total"],
                        self.valid,
                        self.tile_masses,
                    ),
                    (norm_blocks, b, d),
                    V=v,
                    DEPTH=d,
                    ACTIVE_DEPTH=self.active_depth,
                    BLOCK=256,
                    BLOCKS=norm_blocks,
                    HAS_MASSES=self.has_masses,
                    num_warps=4,
                    enable_fp_fusion=False,
                )
                kernels.extend((self.reduce_lse_op, self.norm_op))
        else:
            self.reduce_lse_op = None
            self.norm_op = prepare_triton(
                _normalize,
                (
                    self.probabilities,
                    s["lse_max"],
                    s["lse_sum"],
                    s["bad"],
                    s["maxima"][(self.active_depth - 1) % 2],
                    s["arguments"][(self.active_depth - 1) % 2],
                    self.tokens,
                    self.valid,
                    self.slots,
                    self.generations,
                    self.live_rows,
                    self.state.generation,
                    self.state.status,
                ),
                (n, b, d),
                V=v,
                DEPTH=d,
                ACTIVE_DEPTH=self.active_depth,
                BLOCKS=n,
                PAD=triton.next_power_of_2(n),
                CAPACITY=self.state.capacity,
                BATCH=b,
                RUNNING=RUNNING,
                BLOCK=block,
                num_warps=4,
                enable_fp_fusion=False,
            )
            kernels.append(self.norm_op)
        self.resolve_ops = tuple(resolve_ops)
        self.step_ops = tuple(step_ops)
        self.kernels = tuple(kernels)
        self()

    def functional(self, *, session):
        if self.kernels is None:
            raise RuntimeError("fused Markov preparation must finish before functional conversion")
        self.local_layout = {name: (tuple(value.shape), value.dtype) for name, value in self.scratch.items()}
        # Kernel operand positions preserve the prepared tensor layouts and schedule.
        for rop in self.resolve_ops:
            if rop is not None:
                rop.args = tuple(None if index < 6 else value for index, value in enumerate(rop.args))
        for kernel in self.step_ops:
            kernel.args = tuple(None if index in (0, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15)
                                else value for index, value in enumerate(kernel.args))
        if self.reduce_lse_op is not None:
            self.reduce_lse_op.args = tuple(
                None if index < 10 else value for index, value in enumerate(self.reduce_lse_op.args)
            )
            if self.norm_op is not None:
                self.norm_op.args = (None, None, None, None, None)
        else:
            self.norm_op.args = tuple(None if index < 8 else value for index, value in enumerate(self.norm_op.args))
        self.base = self.pending = self.tokens = self.probabilities = self.valid = None
        self.seeds = self.offsets = self.tile_masses = self.block_scales = None
        self.scratch = None
        return self

    def run(self, base, pending, tokens, probabilities, valid, seeds, offsets, *, tile_masses=None, block_scales=None):
        if (tile_masses is not None) != self.has_masses:
            raise ValueError("proposal tile masses must match the prepared contract")
        if (block_scales is not None) != self.block_scaled:
            raise ValueError("proposal block scales must match the prepared contract")
        prob_dtype = torch.bfloat16 if self.block_scaled else torch.float32
        _tensor(probabilities, (self.batch, self.depth, self.vocab), prob_dtype, base.device, "proposal probabilities")
        if self.block_scaled:
            expected_scales = (self.batch, self.depth, triton.cdiv(self.vocab, self.block))
            _tensor(block_scales, expected_scales, torch.float32, base.device, "proposal block scales")
        scratch = {name: torch.empty(shape, dtype=dtype, device=base.device)
                   for name, (shape, dtype) in self.local_layout.items()}
        for step, (rop, operation) in enumerate(zip(self.resolve_ops, self.step_ops, strict=True)):
            before, after = (step - 1) % 2, step % 2
            if rop is not None:
                rargs = list(rop.args)
                rargs[:6] = (pending, tokens, scratch["lse_max"], scratch["bad"],
                             scratch["maxima"][before], scratch["arguments"][before])
                launch_triton(rop.kernel, rop.compiled, tuple(rargs), rop.grid, **rop.options)
            args = list(operation.args)
            args[0], args[4], args[5], args[6] = base, pending, tokens, probabilities
            args[7:16] = (scratch["lse_max"], scratch["lse_sum"], scratch["bad"],
                scratch["maxima"][before], scratch["arguments"][before],
                scratch["maxima"][after], scratch["arguments"][after], seeds, offsets)
            launch_triton(operation.kernel, operation.compiled, tuple(args), operation.grid, **operation.options)
        last = (self.active_depth - 1) % 2
        if self.reduce_lse_op is not None:
            rl = self.reduce_lse_op
            rl_args = list(rl.args)
            dummy_scales = (
                block_scales
                if self.block_scaled
                else torch.empty((1,), dtype=torch.float32, device=base.device)
            )
            rl_args[:10] = (scratch["lse_max"], scratch["lse_sum"], scratch["bad"],
                scratch["maxima"][last], scratch["arguments"][last], tokens, valid,
                scratch["out_max"], scratch["out_total"], dummy_scales)
            launch_triton(rl.kernel, rl.compiled, tuple(rl_args), rl.grid, **rl.options)
            if self.norm_op is not None:
                no = self.norm_op
                launch_triton(
                    no.kernel,
                    no.compiled,
                    (probabilities, scratch["out_max"], scratch["out_total"], valid, tile_masses),
                    no.grid,
                    **no.options,
                )
        else:
            operation = self.norm_op
            args = list(operation.args)
            args[:8] = (probabilities, scratch["lse_max"], scratch["lse_sum"], scratch["bad"],
                scratch["maxima"][last], scratch["arguments"][last], tokens, valid)
            launch_triton(operation.kernel, operation.compiled, tuple(args), operation.grid, **operation.options)
        return tokens, probabilities, valid

    def __call__(self):
        if self.kernels is None:
            raise RuntimeError("fused Markov proposals require preparation before capture")
        for kernel in self.kernels:
            kernel()


class PreparedDraftTokenBroadcast:
    """Broadcast proposal IDs and validity while preserving rank-local full q."""

    def __init__(self, tokens, valid, sampled, *, runtime, session, coordinator, name):
        from hyperflare_recipes.components.collectives import PreparedBroadcast

        self.broadcast = PreparedBroadcast((tokens, valid), runtime=runtime, session=session,
            coordinator=coordinator, name=name).functional(session=session)

    def finish(self, tokens, valid, active, limits):
        self.broadcast((tokens, valid))
        positions = torch.arange(tokens.shape[1], device=tokens.device)
        valid = valid & active[:, None] & (positions[None, :] < limits[:, None] - 1)
        return tokens, valid, tokens[:, -1]
