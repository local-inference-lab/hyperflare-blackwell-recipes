# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Compile an exact static placement for each possible TrellisMX device pool size."""

from __future__ import annotations

from itertools import accumulate
from math import gcd

import numpy as np
import torch


def prepare_residency(
    checkpoint: dict[str, torch.Tensor],
    expert_rates: list[torch.Tensor],
    rate_bytes: tuple[int, ...],
) -> torch.Tensor:
    """Consume the placement profile before validating the learned predictor."""
    rates = torch.stack(expert_rates)
    profile = checkpoint.pop("knapsack.fixed_residency")
    plan = compile_residency(profile.numpy(), rates.numpy(), rate_bytes)
    return torch.from_numpy(plan)


def _merge_rate(previous: list[int], cost: int, values: list[int]) -> tuple[list[int], list[int]]:
    """Maximize saved transfer bytes, breaking ties by occupied bytes."""
    prefix = list(accumulate(values, initial=0))
    result = [0] * len(previous)
    taken = [0] * len(previous)

    # Within a residue, candidate j contributes previous[j] + prefix[i-j].
    # A concave prefix makes the leftmost maximizing predecessor nondecreasing.
    def solve(start: int, stop: int, lo: int, hi: int) -> None:
        if start >= stop:
            return
        mid = (start + stop) // 2
        left = max(lo, mid - len(values))
        right = min(hi, mid)
        best = -1
        split = left
        for j in range(left, right + 1):
            score = prev[j] + prefix[mid - j]
            if score > best:
                best, split = score, j
        result[residue + mid * cost] = best
        taken[residue + mid * cost] = mid - split
        solve(start, mid, lo, split)
        solve(mid + 1, stop, split, hi)

    for residue in range(min(cost, len(previous))):
        prev = previous[residue::cost]
        solve(0, len(prev), 0, len(prev) - 1)
    return result, taken


def compile_residency(profile: np.ndarray, rates: np.ndarray, rate_bytes: tuple[int, ...]) -> np.ndarray:
    """Pack byte quantum, per-expert within-rate ranks, and capacity-indexed prefix lengths.

    The profile has three int64 fields per expert: expected extent bytes, observed
    demand count and a required-resident bit. Counts may represent batch unions.
    """
    if (
        profile.dtype != np.int64 or rates.ndim != 2 or profile.shape != (*rates.shape, 3)
        or rates.dtype.kind not in "iu" or not rates.size or rates.size > 2**31 - 1
    ):
        raise ValueError("expected an int64 [layers, experts, 3] placement profile and integer rates")
    if (
        not rate_bytes or len(rate_bytes) > 8 or any(b <= 0 or b % 4096 or b >= 2**31 for b in rate_bytes)
        or rates.min() < 0 or rates.max() >= len(rate_bytes)
    ):
        raise ValueError("invalid TrellisMX rate geometry")
    ids = rates.ravel()
    sizes, counts, required = profile.reshape(-1, 3).T
    if (
        not np.array_equal(sizes, np.asarray(rate_bytes)[ids]) or (counts < 0).any()
        or ((required != 0) & (required != 1)).any()
    ):
        raise ValueError("placement profile does not match the packed expert extents or has invalid counts or pins")

    unit = gcd(*rate_bytes)
    capacity = int(sizes.sum()) // unit
    if capacity > 1_000_000:
        raise ValueError("too many distinct TrellisMX byte budgets")
    reserved = int(sizes[required == 1].sum()) // unit
    ranks = np.empty(ids.size, dtype=np.int32)
    cuts = np.full((capacity + 1, len(rate_bytes)), -1, dtype=np.int32)
    best = [0] * (capacity - reserved + 1)
    budgets = np.arange(len(best))
    for r, size in enumerate(rate_bytes):
        cost = size // unit
        fixed = np.flatnonzero((ids == r) & (required == 1))
        optional = np.flatnonzero((ids == r) & (required == 0))
        optional = optional[np.argsort(-counts[optional], kind="stable")]
        ranks[np.concatenate((fixed, optional))] = np.arange(len(fixed) + len(optional))
        # Python integers keep the lexicographic score exact even for long traces.
        values = [cost * (int(n) * (capacity + 1) + 1) for n in counts[optional]]
        best, taken = _merge_rate(best, cost, values)
        take = np.asarray(taken)
        if r:
            cuts[reserved:, :r] = cuts[reserved + budgets - cost * take, :r]
        cuts[reserved:, r] = len(fixed) + take

    return np.concatenate((np.array([unit], dtype=np.int32), ranks, cuts.ravel()))
