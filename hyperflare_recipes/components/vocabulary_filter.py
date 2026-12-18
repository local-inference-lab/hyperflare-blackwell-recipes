# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Exact score cutoffs on contiguous vocabulary shards.

Each radix pass asks for the global count or mass within the narrowed nibble
window at or above sixteen score keys, adding the exact cumulative total
strictly above that window. Eight passes resolve every FP32 bit, including ties
across ranks, while skipping FP64 exp() on blocks containing no in-window
tokens. The sixteen FP64 sums occupy one ordinary 32-word vocabulary exchange
record.
"""

import torch
import triton
import triton.language as tl
from torch.fx.experimental.proxy_tensor import get_proxy_mode

from .shortlist_topk import f32_u32_to_ord

_TALLY_BLOCK = 256


@triton.jit
def _begin(Records, Slots, Params, TopK, Search, Gates, WIDTH: tl.constexpr, VOCAB: tl.constexpr,
           CAPACITY: tl.constexpr, WORLD: tl.constexpr, RANK_PAD: tl.constexpr,
           ROWS: tl.constexpr, PAD: tl.constexpr):
    rows = tl.arange(0, PAD)
    ranks = tl.arange(0, RANK_PAD)
    mask = rows < ROWS
    slot = tl.load(Slots + rows // WIDTH, mask, other=0).to(tl.int64)
    slot = tl.minimum(tl.maximum(slot, 0), CAPACITY - 1)
    k = tl.load(TopK + slot, mask, other=0)
    p = tl.load(Params + slot * 6 + 1, mask, other=1.0)
    minimum = tl.load(Params + slot * 6 + 2, mask, other=0.0)
    temperature = tl.load(Params + slot * 6, mask, other=0.0)
    ptr = Records + (rows[:, None] * WORLD + ranks[None, :]) * 32
    present = mask[:, None] & (ranks[None, :] < WORLD)
    maximum = tl.max(tl.load(ptr, present, other=-float("inf")), 1)
    bad = tl.sum(tl.load(ptr + 4, present, other=0.0), 1) != 0.0
    ok = (p >= 0) & (p <= 1) & (minimum >= 0) & (minimum <= 1)
    live = mask & ok & ~bad & (tl.abs(maximum) < float("inf")) & (temperature > 0)
    want_k = live & (k > 0) & (k < VOCAB)
    want_p = live & (p > 0) & (p < 1)
    need_mask = (mask & ~ok) | want_k | want_p | (live & ((p == 0) | (minimum > 0)))
    tl.store(Gates, tl.max(want_k.to(tl.int32), 0))
    tl.store(Gates + 4, tl.max(want_p.to(tl.int32), 0))
    tl.store(Gates + 8, tl.max(need_mask.to(tl.int32), 0))
    # Store exact integer keys as doubles alongside the residual mass target
    # and the cumulative total strictly above the active radix window.
    row = Search + rows * 10
    tl.store(row, maximum, mask)
    tl.store(row + 1, tl.where(want_k, k, 0), mask)
    tl.store(row + 2, tl.where(want_p, p, 0.0), mask)
    tl.store(row + 3, tl.where(ok, live.to(tl.int32), -1), mask)
    tl.store(row + 4, 0, mask)    # inclusive top-k floor
    tl.store(row + 5, 0, mask)    # resolved high bits of the search key
    tl.store(row + 6, 28, mask)   # active nibble shift
    tl.store(row + 7, 0.0, mask)  # mass goal for top-p
    tl.store(row + 8, 0.0, mask)  # cumulative count/mass strictly above active window
    tl.store(row + 9, 0.0, mask)


@triton.jit
def _tally(Scores, Indices, Search, Partial, COUNT: tl.constexpr, HAS_INDICES: tl.constexpr,
           LOCAL: tl.constexpr, CHUNKS: tl.constexpr, BLOCK: tl.constexpr):
    chunk, row = tl.program_id(0), tl.program_id(1)
    state = Search + row * 10
    digit = tl.arange(0, 16)
    out = Partial + (row * 16 + digit) * CHUNKS + chunk
    if tl.load(state + (1 if COUNT else 2)) == 0:
        tl.store(out, 0.0)
        return
    physical = tl.load(Indices + row).to(tl.int64) if HAS_INDICES else row.to(tl.int64)
    origin = tl.load(state)
    floor = tl.load(state + 4).to(tl.uint32)
    prefix = tl.load(state + 5).to(tl.uint32)
    shift = tl.load(state + 6).to(tl.uint32)
    half_span = tl.full((), 1, tl.uint32) << shift
    window_max = prefix + half_span * 15 + (half_span - 1)
    threshold = prefix | (digit.to(tl.uint32) << shift)
    totals = tl.full((16,), 0.0, tl.float64)
    for start in range(chunk * BLOCK, LOCAL, CHUNKS * BLOCK):
        col = start + tl.arange(0, BLOCK)
        score = tl.load(Scores + physical * LOCAL + col, col < LOCAL, other=-float("inf"))
        key = f32_u32_to_ord(score.to(tl.uint32, bitcast=True)).to(tl.uint32)
        in_window = (score > -float("inf")) & (key >= floor) & (key >= prefix) & (key <= window_max)
        if tl.sum(in_window.to(tl.int32), 0) != 0:
            above = (key[None, :] >= threshold[:, None]) & in_window[None, :]
            if COUNT:
                totals += tl.sum(above.to(tl.int32), 1).to(tl.float64)
            else:
                weight = tl.exp(tl.where(in_window, score.to(tl.float64) - origin, 0.0))
                totals += tl.sum(tl.where(above, weight[None, :], 0.0), 1)
    tl.store(out, totals)


@triton.jit
def _packet(Partial, Packet, CHUNKS: tl.constexpr, PAD: tl.constexpr):
    row = tl.program_id(0)
    digit = tl.arange(0, 16)
    chunk = tl.arange(0, PAD)
    ptr = Partial + (row * 16 + digit[:, None]) * CHUNKS + chunk[None, :]
    tl.store(Packet + row * 16 + digit, tl.sum(tl.load(ptr, chunk[None, :] < CHUNKS, other=0.0), 1))


@triton.jit
def _advance(Packet, Search, COUNT: tl.constexpr, WORLD: tl.constexpr, RANK_PAD: tl.constexpr):
    row = tl.program_id(0)
    state = Search + row * 10
    request = tl.load(state + (1 if COUNT else 2))
    if request == 0:
        return
    rank = tl.arange(0, RANK_PAD)
    digit = tl.arange(0, 16)
    ptr = Packet + (row * WORLD + rank[:, None]) * 16 + digit[None, :]
    sums = tl.sum(tl.load(ptr, rank[:, None] < WORLD, other=0.0), 0)
    shift = tl.load(state + 6).to(tl.uint32)
    strictly_above = tl.where(shift == 28, 0.0, tl.load(state + 8))
    goal = request
    if not COUNT:
        # Digit zero in the first pass covers the entire top-k support.
        goal = tl.where(shift == 28, request * tl.max(sums, 0), tl.load(state + 7))
        tl.store(state + 7, goal)
    total_ge = strictly_above + sums
    digit_index = tl.max(tl.where(total_ge >= goal, digit, 0), 0)
    prefix = tl.load(state + 5).to(tl.uint32) | (digit_index.to(tl.uint32) << shift)
    next_above = strictly_above + tl.sum(tl.where(digit == (digit_index + 1), sums, 0.0), 0)
    if COUNT:
        if shift == 0:
            tl.store(state + 4, prefix)
            tl.store(state + 5, 0)
            tl.store(state + 6, 28)
            tl.store(state + 8, 0.0)
            return
    tl.store(state + 5, prefix)
    tl.store(state + 6, shift.to(tl.int32) - 4)
    tl.store(state + 8, next_above)


@triton.jit
def _mask(Scores, Indices, Search, Partials, Params, Slots, HAS_INDICES: tl.constexpr,
          WIDTH: tl.constexpr, CAPACITY: tl.constexpr, LOCAL: tl.constexpr,
          BLOCKS: tl.constexpr, BLOCK: tl.constexpr, PARTIAL_WORDS: tl.constexpr):
    tile, row = tl.program_id(0), tl.program_id(1)
    state = Search + row * 10
    live = tl.load(state + 3)
    base = Partials + row * PARTIAL_WORDS * BLOCKS + tile
    if live < 0:
        tl.store(base + 4 * BLOCKS, 1.0)
    if live <= 0:
        return
    slot = tl.minimum(tl.maximum(tl.load(Slots + row // WIDTH).to(tl.int64), 0), CAPACITY - 1)
    p = tl.load(Params + slot * 6 + 1)
    minimum = tl.load(Params + slot * 6 + 2)
    k_floor = tl.load(state + 4).to(tl.uint32)
    if (k_floor == 0) & (p == 1) & (minimum == 0):
        return
    cutoff = tl.maximum(k_floor, tl.load(state + 5).to(tl.uint32))
    physical = tl.load(Indices + row).to(tl.int64) if HAS_INDICES else row.to(tl.int64)
    col = tile * BLOCK + tl.arange(0, BLOCK)
    ptr = Scores + physical * LOCAL + col
    score = tl.load(ptr, col < LOCAL, other=-float("inf"))
    key = f32_u32_to_ord(score.to(tl.uint32, bitcast=True)).to(tl.uint32)
    maximum = tl.load(state)
    keep = key >= cutoff
    if p == 0:
        keep = score == maximum.to(tl.float32)
    if minimum > 0:
        min_thresh = maximum + tl.log(minimum.to(tl.float64))
        keep &= score.to(tl.float64) >= min_thresh
    score = tl.where(keep, score, -float("inf"))
    tl.store(ptr, score, col < LOCAL)
    # The winner cannot change. Empty tiles contribute zero at their original origin.
    origin = tl.load(base)
    weights = tl.exp(score - tl.where(origin > -float("inf"), origin, 0.0))
    tl.store(base + BLOCKS, tl.sum(weights, 0))
    if PARTIAL_WORDS > 5:
        tl.store(base + 5 * BLOCKS, tl.sum(weights * weights, 0))


@triton.jit
def _radix_search_local(Scores, Indices, Search, HAS_INDICES: tl.constexpr,
                        LOCAL: tl.constexpr, BLOCK: tl.constexpr):
    """Single-launch single-rank radix cutoff search replacing 48 multi-rank passes.

    Exits immediately when neither top-k nor top-p is active on a row (e.g., min-p only).
    """
    row = tl.program_id(0)
    state = Search + row * 10
    want_k = tl.load(state + 1)
    want_p = tl.load(state + 2)
    if (want_k == 0.0) & (want_p == 0.0):
        return
    physical = tl.load(Indices + row).to(tl.int64) if HAS_INDICES else row.to(tl.int64)
    origin = tl.load(state)
    digit = tl.arange(0, 16)
    offs = tl.arange(0, BLOCK)

    floor = tl.full((), 0, tl.uint32)
    if want_k != 0.0:
        prefix = tl.full((), 0, tl.uint32)
        strictly_above = tl.full((), 0.0, tl.float64)
        for pass_idx in range(8):
            shift = tl.full((), 28, tl.uint32) - tl.cast(pass_idx * 4, tl.uint32)
            half_span = tl.full((), 1, tl.uint32) << shift
            window_max = prefix + half_span * 15 + (half_span - 1)
            threshold = prefix | (digit.to(tl.uint32) << shift)
            totals = tl.full((16,), 0.0, tl.float64)
            for start in range(0, LOCAL, BLOCK):
                col = start + offs
                score = tl.load(Scores + physical * LOCAL + col, col < LOCAL, other=-float("inf"))
                key = f32_u32_to_ord(score.to(tl.uint32, bitcast=True)).to(tl.uint32)
                in_window = (score > -float("inf")) & (key >= prefix) & (key <= window_max)
                if tl.sum(in_window.to(tl.int32), 0) != 0:
                    above = (key[None, :] >= threshold[:, None]) & in_window[None, :]
                    totals += tl.sum(above.to(tl.int32), 1).to(tl.float64)
            total_ge = strictly_above + totals
            digit_index = tl.max(tl.where(total_ge >= want_k, digit, 0), 0)
            prefix = prefix | (digit_index.to(tl.uint32) << shift)
            strictly_above = strictly_above + tl.sum(tl.where(digit == (digit_index + 1), totals, 0.0), 0)
        floor = prefix
        tl.store(state + 4, floor.to(tl.float64))

    if want_p != 0.0:
        prefix = tl.full((), 0, tl.uint32)
        strictly_above = tl.full((), 0.0, tl.float64)
        goal = tl.full((), 0.0, tl.float64)
        for pass_idx in range(8):
            shift = tl.full((), 28, tl.uint32) - tl.cast(pass_idx * 4, tl.uint32)
            half_span = tl.full((), 1, tl.uint32) << shift
            window_max = prefix + half_span * 15 + (half_span - 1)
            threshold = prefix | (digit.to(tl.uint32) << shift)
            totals = tl.full((16,), 0.0, tl.float64)
            for start in range(0, LOCAL, BLOCK):
                col = start + offs
                score = tl.load(Scores + physical * LOCAL + col, col < LOCAL, other=-float("inf"))
                key = f32_u32_to_ord(score.to(tl.uint32, bitcast=True)).to(tl.uint32)
                in_window = (score > -float("inf")) & (key >= floor) & (key >= prefix) & (key <= window_max)
                if tl.sum(in_window.to(tl.int32), 0) != 0:
                    above = (key[None, :] >= threshold[:, None]) & in_window[None, :]
                    weight = tl.exp(tl.where(in_window, score.to(tl.float64) - origin, 0.0))
                    totals += tl.sum(tl.where(above, weight[None, :], 0.0), 1)
            if pass_idx == 0:
                goal = want_p * tl.max(totals, 0)
            total_ge = strictly_above + totals
            digit_index = tl.max(tl.where(total_ge >= goal, digit, 0), 0)
            prefix = prefix | (digit_index.to(tl.uint32) << shift)
            strictly_above = strictly_above + tl.sum(tl.where(digit == (digit_index + 1), totals, 0.0), 0)
        tl.store(state + 5, prefix.to(tl.float64))


def _launch(kernel, grid, *args, **options):
    if torch.compiler.is_compiling() or get_proxy_mode() is not None:
        kernel = torch.library.wrap_triton(kernel)
    kernel[grid](*args, **options, enable_fp_fusion=False)


def filter_scores(scores, indices, partials, records, slots, params, top_k, gather, *, width, vocabulary, world,
                  block: int = 256):
    """Mask local scores and refresh tile masses before the ordinary softmax reduction.

    Returns a one-element int32 device gate that is non-zero when at least one
    row requires post-filter summary reduction and all-gather (active top-k,
    top-p, min-p, or out-of-range filter invalidation).
    """
    rows, partial_words, blocks = partials.shape
    local = scores.shape[-1]
    if partial_words not in (5, 6):
        raise ValueError(f"partials must have 5 or 6 words, got {partial_words}")
    if type(block) is not int or block <= 0 or (block & (block - 1)) != 0 or blocks != triton.cdiv(local, block):
        raise ValueError(f"filter_scores block={block} does not match partials tiles={blocks} for local={local}")
    ranks = triton.next_power_of_2(world)
    capacity = params.shape[0]
    has_indices = indices is not None
    indices_arg = indices if has_indices else slots
    search = torch.empty((rows, 10), dtype=torch.float64, device=scores.device)
    gates = torch.empty((3, 4), dtype=torch.int32, device=scores.device)
    _launch(_begin, (1,), records, slots, params, top_k, search, gates, WIDTH=width, VOCAB=vocabulary,
            CAPACITY=capacity, WORLD=world, RANK_PAD=ranks, ROWS=rows, PAD=triton.next_power_of_2(rows))
    if world == 1:
        _launch(_radix_search_local, (rows,), scores, indices_arg, search,
                HAS_INDICES=has_indices, LOCAL=local, BLOCK=_TALLY_BLOCK, num_warps=4)
    else:
        chunks = min(triton.cdiv(local, _TALLY_BLOCK), 64)
        partial = torch.empty((rows, 16, chunks), dtype=torch.float64, device=scores.device)
        packet = torch.empty((rows, 16), dtype=torch.float64, device=scores.device)
        radix_gathered = torch.empty_like(records)
        for count in (True, False):
            gate = gates[0 if count else 1, :1]
            for _ in range(8):
                _launch(_tally, (chunks, rows), scores, indices_arg, search, partial, COUNT=count,
                        HAS_INDICES=has_indices, LOCAL=local, CHUNKS=chunks, BLOCK=_TALLY_BLOCK)
                _launch(_packet, (rows,), partial, packet, CHUNKS=chunks, PAD=triton.next_power_of_2(chunks))
                gathered = gather(packet.view(torch.float32), output=radix_gathered, gate=gate)
                _launch(_advance, (rows,), gathered.view(torch.float64), search, COUNT=count,
                        WORLD=world, RANK_PAD=ranks, num_warps=1)
    _launch(_mask, (blocks, rows), scores, indices_arg, search, partials, params, slots,
            HAS_INDICES=has_indices, WIDTH=width, CAPACITY=capacity, LOCAL=local,
            BLOCKS=blocks, BLOCK=block, PARTIAL_WORDS=partial_words)
    return gates[2, :1]
