# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

# Checked the CPU policy for measured single-rank replay.

"""Verify shortened prefixes with production acceptance and RNG reservations.

"""

import os
from itertools import product

import pytest
import torch

from ignition.components.sampling import DeviceRequestState, RequestAdmission
from hyperflare_recipes.components.causal_prefix import PreparedCausalPrefixAllocation
from hyperflare_recipes.components.speculation import PreparedStochasticVerification, SpeculativeRngState
from hyperflare_recipes.components.vocabulary_sampling import PreparedVocabularyBlockVerification
from tests.components.test_causal_cost import P, PAIRS, joint, trace

pytestmark = pytest.mark.skipif(os.environ.get("FLARE_RUN_CUDA_TESTS") != "1",
                               reason="requires an explicitly assigned CUDA device")


def test_device_break_even_and_below():
    live = torch.ones(2, dtype=torch.bool, device="cuda")
    slots = torch.tensor([5, 2], device="cuda")
    limits = torch.full((2,), 3, dtype=torch.int32, device="cuda")
    lengths = torch.empty_like(limits)
    confidence = torch.tensor([[.5, 1.], [.5 - 2.**-25, 1.]], device="cuda")
    allocate = PreparedCausalPrefixAllocation(
        confidence, slots, live, live, limits, lengths, torch.empty_like(live),
        token_capacity=6, request_capacity=6, fixed_cost_rows=2.,
    ).functional()
    for score, want in ((.5, [3, 1]), (-0., [1, 1]), (0., [1, 1])):
        confidence[0, 0] = score
        assert allocate(confidence, slots, live, live, limits, lengths).all()
        assert lengths.tolist() == want


def test_device_admission_preserves_joint_law():
    confidence = torch.empty((2, 2), device="cuda")
    slots = torch.arange(2, device="cuda")
    live = torch.ones(2, dtype=torch.bool, device="cuda")
    limits = torch.full((2,), 3, dtype=torch.int32, device="cuda")
    lengths = torch.empty_like(limits)
    valid = torch.empty_like(live)
    allocate = PreparedCausalPrefixAllocation(
        confidence, slots, live, live, limits, lengths, valid,
        token_capacity=5, request_capacity=2, fixed_cost_rows=2.,
    ).functional()

    def policy(scores):
        confidence.copy_(torch.tensor(scores, device="cuda"))
        assert allocate(confidence, slots, live, live, limits, lengths).all()
        return tuple(n - 1 for n in lengths.tolist())

    expected = {(a, b): trace(P, a) * trace(P, b) for a, b in product(PAIRS, repeat=2)}
    for block in (False, True):
        assert joint(policy, block) == expected


@pytest.mark.parametrize("block", (False, True))
@torch.no_grad()
def test_short_offers_reserve_full_width_and_ignore_unoffered_values(block):
    device = torch.device("cuda:0")
    batch, width, vocab = 8, 4, 256
    state = DeviceRequestState.allocate(device, vocab_size=vocab, capacity=batch)
    for i in range(batch):
        state.admit(i, RequestAdmission(generation=7, seed=100 + i, max_new_tokens=20,
                                        eos_token_ids=()), [1, 2])
    slots = torch.arange(batch, device=device)
    generations = torch.full_like(slots, 7)
    count = torch.tensor([4], dtype=torch.int32, device=device)
    active = slots < count
    scores = torch.tensor([[1., 1., 0.], [1., 0., 0.], [0.] * 3, [1.] * 3]
                          + [[float("nan")] * 3] * 4, device=device)
    limits = torch.full((batch,), width, device=device, dtype=torch.int32)
    lengths = torch.empty_like(limits)
    allocate = PreparedCausalPrefixAllocation(
        scores, slots, active, active, limits, lengths, torch.empty_like(active),
        token_capacity=11, request_capacity=batch, fixed_cost_rows=2.,
    ).functional()
    assert torch.equal(allocate(scores, slots, active, active, limits, lengths), active)
    assert lengths.tolist() == [3, 2, 1, 4] + [0] * 4

    # Reject the second draft in row zero. Every other row gets a target
    # token after its offered prefix, including row two with no offers.
    q = torch.full((batch, width - 1, vocab), float("nan"), device=device)
    p = torch.full((batch, width, vocab), float("nan"), device=device)
    ids = torch.full((batch, width - 1), -1, device=device)
    for i, n in enumerate((3, 2, 1, 4)):
        q[i, :n - 1].zero_()[:, 3] = 1.
        ids[i, :n - 1] = 3
        p[i, :n].zero_()[:, 3] = 1.
        p[i, n - 1].zero_()[9] = 1.
    p[0, 1].zero_()[7] = 1.

    rng = SpeculativeRngState.allocate(device, capacity=batch)
    rng.generation.fill_(7)
    rng.target_offset.fill_(2**32 + 8)
    args = (q, ids, p, state, slots.int(), generations, count)
    options = dict(rng=rng, token_limits=lengths, draft_valid=ids >= 0, target_valid=p[:, :, 0].isfinite())
    if block:
        verify = PreparedVocabularyBlockVerification(
            *args, **options, start=0, runtime=None, session=None, coordinator=None, name="verify")
    else:
        verify = PreparedStochasticVerification(*args, **options)
    verify.prepare()
    verify()
    out = verify.output
    assert torch.equal(out.valid, active)
    assert out.offered_drafts.tolist() == [2, 1, 0, 3] + [0] * 4
    assert out.accepted_drafts.tolist() == [1, 1, 0, 3] + [0] * 4
    assert out.proposed_count.tolist() == [2, 2, 1, 4] + [0] * 4
    for row, tokens in enumerate(([3, 7], [3, 9], [9], [3, 3, 3, 9])):
        assert out.token_ids[row, :len(tokens)].tolist() == tokens
    assert out.rng_increment.tolist() == [4 if block else 8] * 4 + [0] * 4
    assert (out.token_ids[4:] == -1).all()
    if block:
        assert out.survival[1:, :3].tolist() == [[1, -1, -1], [-1] * 3, [1] * 3] + [[-1] * 3] * 4
    generations[1] -= 1
    verify()
    assert not out.valid[1] and out.rng_increment[1] == out.proposed_count[1] == 0


def test_graph_replay_measures_per_cohort_and_never_uses_its_own_time():
    from hyperflare_recipes.components.draft_row_pricing import _finish_price_sample, _start_price_sample

    slots = torch.tensor([1, 0], device="cuda")
    live = torch.ones_like(slots, dtype=torch.bool)
    limits = torch.full_like(slots, 3, dtype=torch.int32)
    lengths = torch.empty_like(limits)
    emitted = torch.ones_like(limits)
    state = torch.zeros((3, 4), dtype=torch.int64, device="cuda")
    started = torch.empty_like(slots[:1])
    confidence = torch.tensor([[.5, 1.], [.25, .5]], device="cuda")
    op = PreparedCausalPrefixAllocation(
        confidence, slots, live, live, limits, lengths, torch.empty_like(live),
        token_capacity=6, request_capacity=2, price_state=state,
    ).functional()

    def run():
        torch.library.wrap_triton(_start_price_sample)[(1,)](started, num_warps=1)
        op(confidence, slots, live, live, limits, lengths)
        torch.library.wrap_triton(_finish_price_sample)[(1,)](
            started, state, live, limits, lengths, emitted,
            B=2, P=6, BLOCK=16, num_warps=1,
        )

    graph = torch.cuda.CUDAGraph()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        run()
    torch.cuda.current_stream().wait_stream(stream)
    with torch.cuda.graph(graph, stream=stream):
        run()
    state.zero_()
    emitted[0] = 0
    graph.replay()
    assert not state.any()
    emitted.fill_(1)
    for n in (3, 1, 1, 3) * 2:
        graph.replay()
        assert lengths.tolist() == [n, n]
    assert state[2, 0] == 8 and state[2, 3] == 16
    assert (state[2, 1:3] > 0).all() and not state[:2].any()

    # Insert known accumulated times into the same captured graph. F=2,
    # then no measured benefit to shortening, then a zero fixed cost.
    for full, want in ((80, [3, 1]), (39, [3, 3]), (120, [1, 1])):
        state[2, 1] = full
        state[2, 2] = 40
        graph.replay()
        assert lengths.tolist() == want
        assert state[2].tolist() == [8, full, 40, 16]
    live[1] = False
    graph.replay()
    assert lengths.tolist() == [3, 0]
    assert state[1, 0] == 1 and state[1, 3] == 2
