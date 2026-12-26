# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

# Checked the CPU policy for measured single-rank replay.

"""Calibrate the cost of verification rows per packed graph and active count."""

import triton
import triton.language as tl


@triton.jit
def _now_ns():
    return tl.inline_asm_elementwise(
        asm="mov.u64 $0, %globaltimer;", constraints="=l,r",
        args=[tl.program_id(0)], dtype=tl.uint64, is_pure=False, pack=1,
    ).to(tl.int64)


@triton.jit
def _start_price_sample(Started):
    tl.store(Started, _now_ns())


@triton.jit
def _finish_price_sample(Started, State, Submitted, Limits, Lengths, Emitted,
                         B: tl.constexpr, P: tl.constexpr, BLOCK: tl.constexpr):
    elapsed = _now_ns() - tl.load(Started)
    _record_price_sample(elapsed, State, Submitted, Limits, Lengths, Emitted, B, P, BLOCK)


@triton.jit
def _record_price_sample(elapsed, State, Submitted, Limits, Lengths, Emitted,
                         B: tl.constexpr, P: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.arange(0, BLOCK)
    live = tl.load(Submitted + row, row < B, other=False) != 0
    count = tl.sum(live.to(tl.int32), 0)
    base = State + 4 * count
    samples = tl.load(base)
    if (samples >= 8) | (count == 0) | (elapsed <= 0):
        return
    limit = tl.load(Limits + row, live, other=0)
    length = tl.load(Lengths + row, live, other=0)
    emitted = tl.load(Emitted + row, live, other=0)
    possible = tl.minimum(tl.sum(limit, 0), P)
    pending_only = (samples % 4 == 1) | (samples % 4 == 2)
    expected = tl.where(pending_only, count, possible)
    bad = live & ((emitted <= 0) | (emitted > length) | (length > limit))
    if (possible > count) & (tl.sum(length, 0) == expected) & (tl.sum(bad.to(tl.int32), 0) == 0):
        # One serial replay stream per rank; the table belongs to this graph.
        arm = tl.where(pending_only, 2, 1)
        tl.store(base + arm, tl.load(base + arm) + elapsed)
        tl.store(base + 3, tl.load(base + 3) + expected - count)
        tl.store(base, samples + 1)


@triton.jit
def _row_price(State, count):
    # Read only completed rounds. ABBA twice cancels a linear time drift.
    base = State + 4 * count
    samples = tl.load(base)
    full = tl.load(base + 1)
    pending = tl.load(base + 2)
    extra = tl.load(base + 3)
    pending_only = (samples < 8) & ((samples % 4 == 1) | (samples % 4 == 2))
    priced = (samples == 8) & (full > pending)
    slope_ns = tl.maximum(full - pending, 1).to(tl.float64)
    cost = tl.maximum(count.to(tl.float64), pending.to(tl.float64) * extra.to(tl.float64) / (4. * slope_ns))
    return pending_only, priced, cost
