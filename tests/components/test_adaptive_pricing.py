# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Qualify the TP1 DSpark directory and the price/verification feedback loop."""

import hashlib
import os
import struct
import subprocess
import sys

import pytest
import torch

from hyperflare_recipes.components.draft_calibration import COEFFICIENTS
from hyperflare_recipes.components.draft_placement import pinned_draft_bias


def test_calibration_table():
    # Little-endian FP32 bytes of the fitted hidden, residual and linear terms.
    data = struct.pack("<5323f", *COEFFICIENTS)
    assert hashlib.sha256(data).hexdigest() == "e3017b7e09c88d316024b83021cb75bc8f799c5ff93860bf2ac4bd1ce9e53193"


@pytest.mark.parametrize("layer", range(3))
def test_pinned_draft_selection(layer):
    # Rotate across directory boundaries, including both 0 and 127.
    layers = [sorted((i + 103) % 128 for i in range(n)) for n in (100, 64, 36)]
    pins = tuple(d * 128 + e for d, ids in enumerate(layers) for e in ids)
    correction = torch.linspace(-1., 1., 128)
    before = correction.clone()
    bias = pinned_draft_bias(correction, layer, pins)
    allowed = torch.tensor(layers[layer])
    assert torch.where(torch.isfinite(bias))[0].tolist() == layers[layer]
    assert torch.equal(bias[allowed], before[allowed])
    assert torch.equal(correction, before)
    # Each row makes a different allowed expert win. Even large finite
    # scores from experts outside the profile must never displace a pick.
    scores = torch.full((len(allowed), 128), 1.e12)
    scores[:, allowed] = 1.
    scores[torch.arange(len(allowed)), allowed] = 8.
    picks = (scores + bias).topk(3).indices
    assert torch.equal(picks[:, 0], allowed)
    assert torch.isin(picks, allowed).all()
    with pytest.raises(ValueError, match="distinct"):
        pinned_draft_bias(correction, layer, tuple(e for e in pins if e != layer * 128))


def test_adaptive_loop():
    pytest.importorskip("triton")
    subprocess.run([sys.executable, "-m", __name__], env={**os.environ, "TRITON_INTERPRET": "1"}, check=True)


def calibration():
    from hyperflare_recipes.components.adaptive_pricing import _features, _learn, _moments
    from hyperflare_recipes.components.causal_prefix import _allocate

    history = torch.zeros(9, 9, dtype=torch.float64)
    prices = torch.zeros(4)
    slots = torch.tensor([2, 1, -1])
    live = slots >= 0
    limits = torch.tensor([3, 3, 0], dtype=torch.int32)
    lengths = torch.empty_like(limits)
    valid = torch.empty_like(live)
    expected = torch.empty(3, dtype=torch.float64)
    confidence = torch.tensor([[.9, .6], [.8, .7], [float("nan"), 0.]])
    costs = torch.tensor([[2., 1.], [1., 1.], [1., 1.]])
    candidates = torch.tensor([[1, 2, 3], [1, 3, 2], [-1, -1, -1]])

    def allocate(capacity):
        _allocate[(1,)](confidence, slots, live, live, limits, lengths, valid, None,
                        2, 1, 3, 2, capacity, 3, 4, None, history, costs, expected)

    def learn(start):
        _learn[(1,)](start, start + 30_000_000, history, prices, live, limits, lengths,
                     live.int(), candidates, expected, 3, 2, 4, 4, 16)

    allocate(3)
    assert lengths.tolist() == [1, 2, 0] and torch.equal(valid, live)
    assert expected.tolist() == pytest.approx([1., 1.8, 0.])
    learn(1_000_000)
    assert history[2, 7] == 1 and prices[3] > 0.
    assert prices[1] == 2 * prices[3] and prices[0] == prices[2] == 0.
    confidence.fill_(.01)
    for i in range(16):
        allocate(6)
        assert lengths.tolist() == [1, 1, 0]
        learn((i + 1) * 33_000_000)
        # The first round ends at 31 ms. The 33 ms start seeds a 2 ms
        # gap; each subsequent 3 ms gap retains 98% of the prior mean.
        assert history[0, 4].item() == pytest.approx(3. - .98 ** i, rel=1e-12)
    allocate(2)
    assert lengths.tolist() == [1, 1, 0]
    allocate(6)
    assert lengths.tolist() == [1, 2, 0]
    learn(17 * 33_000_000)
    assert history[2, 8] == 0
    for bad in (limits, costs, confidence):
        flat = bad.view(-1)
        saved = flat[0].item()
        flat[0] = 0 if bad is limits else float("nan")
        allocate(6)
        assert not valid.any() and not lengths.any() and not expected.any()
        flat[0] = saved

    # With a measured slope of 5, a token every eight cost units sets
    # the usual threshold to 0.5 and the lone request's lower price to 0.4.
    history.zero_()
    history[1:3, :7] = torch.tensor([1., 0., 0., 0., 0., 1., 8.])
    confidence.fill_(.45)
    costs.fill_(1.)
    for count in (1, 2):
        live[1] = count == 2
        for cheap in (False, True):
            _allocate[(1,)](confidence, slots, live, live, limits, lengths, valid, None,
                            2, 1, 3, 2, 3, 3, 4, None, history, costs, expected, cheap)
            assert lengths.tolist() == [1 + int(cheap and count == 1), int(count == 2), 0]
            assert torch.equal(valid, live)

    # The first draw may affect the second position, never the first.
    p = torch.tensor([[.2, .5, .2, .1], [.25, .25, .25, .25]])
    partial = torch.empty(2, 1, 3)
    raw = torch.full((2,), .7)
    hidden = torch.ones(2, 5120)
    weights = torch.tensor(COEFFICIENTS, dtype=torch.float32)
    prices.copy_(torch.tensor([.1, .4, .3, -.2]))
    stats = torch.tensor([[0., 1., 1., -1.], [0., 1., 1., -1.]])

    def features(scores, norm, ids):
        out, cost = torch.empty(2), torch.empty(2)
        _moments[(2, 1)](scores, norm, prices, partial, 4, 4)
        _features[(2,)](scores, norm, torch.tensor(ids), hidden, weights, partial, live,
                        raw, out, cost, 1, 2, 4, 1, 10240, 5120, 1, 1)
        return out, cost

    a, cost = features(p, None, [0, 0])
    b, other = features(p, None, [1, 1])
    assert a[0] == b[0] and a[1] != b[1] and torch.equal(cost, other)
    torch.testing.assert_close(cost, 1. + p @ prices)
    c, other = features(p.log(), stats, [0, 0])
    torch.testing.assert_close(c, a)
    torch.testing.assert_close(other, cost)
    stats[:, 3] = 1.
    _, greedy = features(p.log(), stats, [1, 1])
    torch.testing.assert_close(greedy, torch.full((2,), 1.4))


if __name__ == "__main__":
    calibration()
