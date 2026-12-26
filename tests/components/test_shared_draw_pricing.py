# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Exercise the shared-stream pricing fallback in the Triton CPU interpreter."""

from fractions import Fraction
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import patch


def _check_gate():
    import torch
    from hyperflare_recipes.components import adaptive_pricing as pricing
    from hyperflare_recipes.components.speculation import DRAFT_RNG_DOMAIN, TARGET_RNG_DOMAIN

    pair = TARGET_RNG_DOMAIN ^ DRAFT_RNG_DOMAIN
    modes = ("distinct", "equal", "cross", "padding", "bad", "negative", "high", "duplicate", "none")
    for b in range(2, 9):
        cap = torch.arange(1, b + 1, dtype=torch.int32)
        out = torch.full((b + 2,), 777, dtype=torch.int32)
        for dtype in (torch.int64, torch.uint64):
            for mode in modes:
                live = torch.ones(b, dtype=torch.bool)
                slots = torch.arange(b - 1, -1, -1, dtype=torch.int64)
                seeds = torch.arange(16, dtype=torch.int64) + 1
                if mode == "equal":
                    seeds[0] = seeds[b - 1]
                elif mode == "cross":
                    seeds[0] = seeds[b - 1] ^ pair
                elif mode == "high":
                    seeds[0] = seeds[b - 1] ^ (1 << 49)
                elif mode == "padding":
                    live[-1] = False
                    seeds[0] = seeds[b - 1]
                elif mode == "bad":
                    slots[-1] = 16
                elif mode == "negative":
                    slots[-1] = -1
                elif mode == "duplicate":
                    slots[-1] = slots[0]
                elif mode == "none":
                    live.zero_()
                seeds = seeds.bitwise_xor(-(1 << 63)).view(dtype)
                before = cap.clone()
                pricing.price_limits(slots, live, seeds, cap, out[1:-1])
                expected = cap.clone()
                if mode in ("equal", "cross", "bad", "negative", "duplicate"):
                    expected.neg_()
                if mode in ("bad", "negative", "padding"):
                    expected[-1] = 0
                if mode == "none":
                    expected.zero_()
                assert torch.equal(before, cap)
                assert out[0] == out[-1] == 777
                assert torch.equal(out[1:-1], expected), (b, dtype, mode, out, expected)


def _allocate_pair(bit, *, reprice, shared=True):
    import torch
    from hyperflare_recipes.components import adaptive_pricing as pricing
    from hyperflare_recipes.components.causal_prefix import _allocate

    # Two pending rows, room for two more. Only lane B's second confidence
    # or second Markov distribution depends on its first draw.
    slots = torch.tensor([0, 1])
    live = torch.tensor([True, True])
    keys = torch.tensor([0, 0 if shared else 1])
    cap = torch.tensor([4, 4], dtype=torch.int32)
    limits = torch.zeros_like(cap)
    scores = torch.full((2, 3, 2), .5)
    prices = torch.zeros(2)
    if reprice:
        scores[1, 1, :] = torch.tensor([.9, .1] if bit else [.1, .9])
        prices = torch.tensor([-.5, .5])
    raw = torch.tensor([[.7, .65, .4], [.9, .9 if bit or reprice else .3, .4]])
    history = torch.zeros(9, 9, dtype=torch.float64)
    proposal = SimpleNamespace(
        features={"head_hidden": torch.zeros(2, 3, 5120)}, norm_stats=None,
        drafts=torch.tensor([[bit, 0, 0], [bit, 0, 0]], dtype=torch.int64),
    )
    pricing.price_limits(slots, live, keys, cap, limits)
    assert limits.tolist() == ([-4, -4] if shared else [4, 4])
    adjusted, cost = pricing.price_features(
        (history, prices, torch.zeros(5323)), proposal, scores, raw, live, 0,
        realized=True, draw_limits=limits,
    )
    lengths = torch.zeros_like(cap)
    valid = torch.zeros_like(live)
    expected = torch.zeros(2, dtype=torch.float64)
    _allocate[(1,)](
        adjusted, slots, live, live, cap, lengths, valid, None, 3, 1,
        2, 3, 4, 2, 2, None, history, cost, expected,
    )
    assert valid.all()
    assert cap.tolist() == [4, 4]
    return lengths.tolist(), adjusted.tolist(), cost.tolist()


def _check_selection(*, unguarded):
    # Let p=q be fair for A's first output. With a paid draft A emits the
    # common draw. Otherwise it emits a fresh target draw. Enumerate both.
    for reprice in (False, True):
        pair = [_allocate_pair(x, reprice=reprice) for x in (0, 1)]
        lengths = [x[0] for x in pair]
        outcomes = [x if lengths[x][0] > 1 else y for x in (0, 1) for y in (0, 1)]
        probability = Fraction(outcomes.count(0), len(outcomes))
        print("Input", "distribution" if reprice else "confidence", "lengths", lengths, "P(A=0)", probability)
        if unguarded:
            assert lengths == [[2, 2], [1, 3]] and probability == Fraction(3, 4)
        else:
            assert pair[0] == pair[1]
            assert lengths == [[1, 3], [1, 3]] and probability == Fraction(1, 2)
    # On distinct streams a negative cap must never suppress actual prices.
    for bit in (0, 1):
        cost = _allocate_pair(bit, reprice=True, shared=False)[2]
        assert cost[0] == cost[1] == [.5 + bit, .5, .5]


def _check_verifier():
    import torch
    import triton
    from hyperflare_recipes.components import vocabulary_sampling as sampling

    @triton.jit
    def fixed_uniform(seed, lo, hi, c2, c3):
        return tl.full((), 0.5, tl.float32)

    # With p=q the paid draft always passes. A plain verifier then
    # samples 0 from the pending target, a priced verifier checks draw 1.
    selected = torch.zeros((4, 8))
    selected[:2, :2] = 0.5
    selected[2, :3] = 1
    selected[3, :2] = 1
    residual = torch.zeros_like(selected)
    residual[0, 1] = 1
    residual[1, :] = -float("inf")
    residual[1, 1] = 0
    live = torch.tensor([1], dtype=torch.int32)
    zero = torch.tensor([0], dtype=torch.int64)
    valid = torch.ones(3, dtype=torch.bool)
    ids = torch.tensor([0, 1], dtype=torch.int64)
    state = (zero, zero, live, zero, live, zero, zero, zero)
    modes = {}
    for cap in (None, -3, 3, -2, 2, -1, 1, 0, -4, 4):
        length = torch.tensor([2], dtype=torch.int32)
        budget = torch.tensor([cap], dtype=torch.int32) if cap is not None else None
        tokens = torch.full((3,), -2, dtype=torch.int64)
        proposed, accepted, offered = [torch.tensor([-1], dtype=torch.int32) for _ in range(3)]
        ok = torch.zeros(1, dtype=torch.bool)
        increment = torch.tensor([-1], dtype=torch.int64)
        survival = torch.full((2,), -2.)
        with patch.object(sampling, "_philox_uniform_f32", fixed_uniform):
            sampling._verify_stage3_complete_kernel[(1,)](
                selected, residual, ids, valid, valid, length, None, None, budget,
                *state, tokens, proposed, accepted, offered, ok, increment, survival,
                WIDTH=3, WORLD=1, RANK_PAD=1, CAPACITY=1, BATCH=1, VOCAB=2, WORDS=32,
                RESERVATION=4, SURVIVAL=2, HAS_LIMITS=True, HAS_INDICES=False,
                POS_PAD=4, PLANE=8, RUNNING_STATE=1,
            )
        modes[cap] = (ok.item(), tokens.tolist(), proposed.item(), accepted.item(), offered.item(),
                      increment.item(), survival.tolist())
    assert modes[None] == modes[-3] == modes[-2] == modes[2] == (True, [0, 0, -1], 2, 1, 1, 4, [1., -1.])
    assert modes[3] == (True, [0, 1, -1], 2, 1, 1, 4, [1., -1.])
    for cap in (-1, 1, 0, -4, 4):
        assert modes[cap] == (False, [-1, -1, -1], 0, 0, 0, 0, [-1., -1.])


def test_shared_draw_pricing():
    env = dict(os.environ, TRITON_INTERPRET="1", CUDA_VISIBLE_DEVICES="")
    subprocess.run([sys.executable, "-B", str(Path(__file__).resolve())], env=env, check=True)


if __name__ == "__main__":
    assert os.environ.get("TRITON_INTERPRET") == "1"
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == ""
    import torch
    import triton.language as tl

    root = Path(__file__).resolve().parents[2]
    if (root / "hyperflare_recipes").is_dir():
        sys.path.insert(0, str(root))
    assert not torch.cuda.is_initialized()
    with patch.object(torch.library, "wrap_triton", lambda kernel: kernel):
        _check_gate()
        _check_selection(unguarded="--unguarded" in sys.argv)
    _check_verifier()
    assert not torch.cuda.is_initialized()
