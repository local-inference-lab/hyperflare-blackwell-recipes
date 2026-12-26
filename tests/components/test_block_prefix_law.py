# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0


"""Exact four-token law under a causal, variable-length block offer."""

from collections import defaultdict
from fractions import Fraction as F
from itertools import product
from math import prod


def distribution(prefix, *, draft=False):
    # Distinct conditional contexts include a zero target mass, exact
    # agreement, and both one- and two-token correction supports.
    index = (len(prefix) + sum(prefix)) % 4
    target = ((3, 2, 5), (0, 7, 3), (3, 3, 4), (4, 5, 1))
    proposal = ((6, 1, 3), (8, 1, 1), (3, 3, 4), (1, 1, 8))
    return tuple(F(n, 10) for n in (proposal if draft else target)[index])


def probability(tokens, *, draft=False, start=0):
    return prod(distribution(tokens[:i], draft=draft)[tokens[i]] for i in range(start, len(tokens)))


def verify(offers, *, scaled):
    """Enumerate the accepted prefix, then the correction or target bonus."""
    rho = F(1)
    choices = []
    for j, token in enumerate(offers):
        p = distribution(offers[:j])
        q = distribution(offers[:j], draft=True)
        residual = [max(0, rho * a - b) for a, b in zip(p, q)]
        total = sum(residual)
        hazard = total / (total + 1 - rho) if total or rho < 1 else F(1)
        if not scaled:  # Planted error: forget the prefix weight only in the correction draw.
            residual = [max(0, a - b) for a, b in zip(p, q)]
        choices.append((hazard, residual))
        rho = min(F(1), rho * p[token] / q[token])
    choices.append((rho, distribution(offers)))
    left = F(1)
    for j in reversed(range(len(choices))):
        hazard, masses = choices[j]
        selected = left * hazard
        left -= selected
        if selected:
            assert sum(masses) > 0
            for token, mass in enumerate(masses):
                if mass:
                    yield offers[:j] + (token,), selected * mass / sum(masses)
    assert left == 0


def causal_offer(draws):
    # The decision to include a guess can use only earlier draws.
    if draws[0] == 1:
        return 1
    return 2 if draws[1] == 2 else 3


def transcripts(offer, *, scaled=True):
    result = defaultdict(F)
    lengths = set()
    for draws in product(range(3), repeat=3):
        count = offer(draws)
        lengths.add(count)
        weight = probability(draws, draft=True)
        for emitted, chance in verify(draws[:count], scaled=scaled):
            for suffix in product(range(3), repeat=4 - len(emitted)):
                text = emitted + suffix
                result[text] += weight * chance * probability(text, start=len(emitted))
    assert sum(result.values()) == 1
    return result, lengths


def test_block_correction_recovers_the_conditional_target_after_causal_stopping():
    expected = {x: probability(x) for x in product(range(3), repeat=4) if probability(x)}
    for offer, lengths in ((lambda _: 0, {0}), (causal_offer, {1, 2, 3}), (lambda _: 3, {3})):
        observed, used = transcripts(offer)
        assert used == lengths
        assert {x: p for x, p in observed.items() if p} == expected
    wrong, _ = transcripts(causal_offer, scaled=False)
    support = set(wrong) | set(expected)
    assert sum(abs(wrong[x] - expected.get(x, 0)) for x in support) / 2 == F(3, 200)
