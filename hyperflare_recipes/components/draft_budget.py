# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

# Checked the CPU policy for measured single-rank replay.

"""Scalar reference for a causal allocation with an optional verification row price."""

import heapq
import math


def measured_cost_rows(count, samples, full_ns, pending_ns, extra_rows):
    """Return the fixed cost in row units, or None to use the full budget.

    The first eight useful executions of this graph with this many requests
    alternate full and pending-only rounds in two ABBA blocks. Match the mean
    time of each arm with a line through their mean row counts. A flat or
    negative slope gives no reason to withhold rows.
    """
    if samples != 8:
        raise ValueError("a completed fit requires eight samples")
    if full_ns <= pending_ns:
        return None
    return max(0.0, pending_ns * extra_rows / (4 * (full_ns - pending_ns)) - count)


def allocate_draft_budget(confidences, budget, *, fixed_cost_rows=None):
    """Allocate up to a draft budget across causal request prefixes.

    The caller chooses the budget independently of these sampled proposals.
    A request's next confidence enters the frontier only after its preceding
    position has been admitted. Ties prefer the earlier position, then request.
    """
    if type(budget) is not int or budget < 0:
        raise ValueError("draft budget must be a nonnegative integer")
    if fixed_cost_rows is not None and (not math.isfinite(fixed_cost_rows) or fixed_cost_rows < 0):
        raise ValueError("fixed step cost must be finite and nonnegative")
    rows = [tuple(row) for row in confidences]
    expected = len(rows)
    if any(not math.isfinite(p) or not 0 <= p <= 1 for row in rows for p in row):
        raise ValueError("confidence must be finite and in [0, 1]")
    frontier = [(-row[0], 0, slot) for slot, row in enumerate(rows) if row]
    heapq.heapify(frontier)
    counts = [0] * len(rows)
    for used in range(min(budget, sum(map(len, rows)))):
        probability, position, slot = heapq.heappop(frontier)
        if fixed_cost_rows is not None:
            # The heap contains the negative cumulative survival.
            if -probability * (fixed_cost_rows + len(rows) + used) < expected:
                break
            expected -= probability
        counts[slot] += 1
        if position + 1 < len(rows[slot]):
            heapq.heappush(frontier, (probability * rows[slot][position + 1], position + 1, slot))
    return tuple(counts)
