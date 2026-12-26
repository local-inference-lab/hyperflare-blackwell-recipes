# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

# Checked the CPU policy for measured single-rank replay.

"""Exact law of two competing requests with a variable number of offers.

"""

from collections import defaultdict
from fractions import Fraction as F
from itertools import product

import pytest

from hyperflare_recipes.components.draft_budget import allocate_draft_budget, measured_cost_rows


def test_equal_rate_spends_the_row_but_a_strict_loss_stops():
    # With two pending tokens and two fixed row equivalents the initial
    # rate is 1/2. The second frontier of request zero stays at that rate.
    scores = ((.5, 1.), (.5 - 2.**-25, 1.))
    assert allocate_draft_budget(scores, 4, fixed_cost_rows=2) == (2, 0)
    assert allocate_draft_budget(scores, 4, fixed_cost_rows=0) == (0, 0)
    assert allocate_draft_budget(scores, 4) == (2, 2)
    assert allocate_draft_budget((), 0, fixed_cost_rows=0) == ()
    assert allocate_draft_budget(((1.,), ()), 1, fixed_cost_rows=0) == (1, 0)
    for bad in (-1., float("inf"), float("nan")):
        with pytest.raises(ValueError):
            allocate_draft_budget(scores, 1, fixed_cost_rows=bad)
        with pytest.raises(ValueError):
            allocate_draft_budget(((.1, bad),), 1, fixed_cost_rows=0)


PAIRS = tuple(product((0, 1), repeat=2))
# Probability of one at the first position, then conditional on zero or one.
P = (F(1, 3), F(2, 5), F(3, 4))
Q = (F(1, 2), F(4, 5), F(1, 4))


def mass(p, token):
    return p if token else 1 - p


def trace(model, tokens):
    x, y = tokens
    return mass(model[0], x) * mass(model[x + 1], y)


def verify(tokens, offers, block):
    """Finish two tokens, drawing from the target after any short round."""
    if offers == 0:
        return {out: trace(P, out) for out in PAIRS}
    x, y = tokens
    first = min(F(1), mass(P[0], x) / mass(Q[0], x))
    p, q = P[x + 1], Q[x + 1]
    result = defaultdict(F)
    if offers == 2:
        if block:
            # Backward block acceptance: try both first, then one using
            # the positive residual mass at the second position.
            both = min(F(1), first * mass(p, y) / mass(q, y))
            residual = sum(max(0, first * mass(p, z) - mass(q, z)) for z in (0, 1))
            one = (1 - both) * residual / (residual + 1 - first)
        else:
            both = first * min(F(1), mass(p, y) / mass(q, y))
            one = first - both
        # A rejected binary proposal has only one possible correction.
        result[x, y] += both
        result[x, 1 - y] += one
        first = both + one
    for z in (0, 1):
        result[1 - x, z] += (1 - first) * mass(P[2 - x], z)
        if offers == 1:
            result[x, z] += first * mass(p, z)
    return result


def joint(policy, block):
    observed = defaultdict(F)
    for a, b in product(PAIRS, repeat=2):
        scores = ((.875, .875 if a[0] else .125), (.75, 1. if b[0] else .25))
        n, m = policy(scores)
        for (x, px), (y, py) in product(verify(a, n, block).items(), verify(b, m, block).items()):
            observed[x, y] += trace(Q, a) * trace(Q, b) * px * py
    return observed


@pytest.mark.parametrize("block", (False, True))
def test_competing_prefixes_preserve_joint_law(block):
    expected = {(a, b): trace(P, a) * trace(P, b) for a, b in product(PAIRS, repeat=2)}
    for budget, cost in product(range(5), (0., 1., 2., 12.)):
        def policy(scores):
            return allocate_draft_budget(scores, budget, fixed_cost_rows=cost)

        assert joint(policy, block) == expected

    # A price chosen after seeing both second scores leaks both first
    # proposals. Even correct request marginals would miss this dependence.
    def lookahead(scores):
        match = (scores[0][1] > .5) == (scores[1][1] > .5)
        return allocate_draft_budget(scores, 4, fixed_cost_rows=2. if match else 0.)

    biased = joint(lookahead, block)
    for lane, seq in product((0, 1), PAIRS):
        assert sum(p for out, p in biased.items() if out[lane] == seq) == trace(P, seq)
    assert sum(abs(biased[out] - p) for out, p in expected.items()) / 2 == F(1, 9)


def test_fit_charges_the_pending_rows_once():
    # Two requests, four equal-sized pairs. 20 time units fixed, 5 per row.
    # The full arm has 1, 2, 3 and 4 additional rows in the four pairs.
    cost = measured_cost_rows(2, 8, 170, 120, 10)
    assert cost == 4.
    assert allocate_draft_budget(((.4,), (.2,)), 2, fixed_cost_rows=cost) == (1, 0)
    assert measured_cost_rows(2, 8, 120, 120, 10) is None
    assert measured_cost_rows(2, 8, 119, 120, 10) is None
    assert measured_cost_rows(2, 8, 400, 120, 10) == 0.
    with pytest.raises(ValueError, match="eight samples"):
        measured_cost_rows(2, 7, 170, 120, 10)
