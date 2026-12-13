# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Prepared round metadata must outlive both sequential sampling workspaces."""

from types import SimpleNamespace

import pytest
import torch

from hyperflare_recipes.components.packed_speculation import PreparedPackedSpeculativeRound


def operands(*, distribution_confidence=False, confidence_head=None, device="cpu"):
    b = 4
    owner = SimpleNamespace(inputs=SimpleNamespace(query_lengths=torch.zeros(b, dtype=torch.int32, device=device)),
        requests=SimpleNamespace(capacity=b), pool=SimpleNamespace(backing=torch.empty(0, device=device)),
        weights=SimpleNamespace(shard=SimpleNamespace(world_size=1), draft=SimpleNamespace(confidence_head=confidence_head)),
        collectives=dict(runtime=None, vocabulary_runtime=None, coordinator=None), session=None)
    source = SimpleNamespace(batch=b, width=3, owner=owner, active=torch.zeros(b, dtype=torch.bool, device=device),
        rows=torch.arange(b, device=device), distribution_confidence=distribution_confidence,
        validator=SimpleNamespace(validation_input=torch.zeros((1, 8), dtype=torch.bfloat16, device=device)))
    target = SimpleNamespace(batch=b, width=6, owner=owner, target_token_capacity=8)
    return source, target


@pytest.mark.parametrize("independent_descriptor", [False, True])
def test_prefix_limits_cannot_alias_mutable_query_lengths(independent_descriptor):
    source, target = operands()
    backing = torch.zeros(5, dtype=torch.int32)
    limits = backing[:4]
    queries = backing[1:]
    if independent_descriptor:
        queries = torch.empty(0, dtype=torch.int32).set_(backing.untyped_storage()[4:], 0, (4,), (1,))
        assert queries.untyped_storage()._cdata != limits.untyped_storage()._cdata
    source.owner.inputs.query_lengths = queries
    with pytest.raises(ValueError, match="must not overlap"):
        PreparedPackedSpeculativeRound(source, target, limits, torch.zeros((2, 4, 2)), name="round")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_distribution_confidence_skips_redundant_broadcast():
    from unittest.mock import patch

    source, target = operands(distribution_confidence=True, confidence_head=None, device="cuda")
    limits = torch.zeros(4, dtype=torch.int32, device="cuda")
    round_op = PreparedPackedSpeculativeRound(
        source, target, limits, torch.zeros((2, 4, 2), device="cuda"), name="round",
    )
    assert round_op.confidence_head is None
    assert round_op.broadcast is None

    source_head, target_head = operands(
        distribution_confidence=False,
        confidence_head=torch.zeros((1, 4), device="cuda"),
        device="cuda",
    )
    with patch("hyperflare_recipes.components.packed_speculation.PreparedDraftConfidence", return_value=object()):
        round_with_head = PreparedPackedSpeculativeRound(
            source_head, target_head, limits, torch.zeros((2, 4, 2), device="cuda"), name="round_head",
        )
    assert round_with_head.confidence_head is not None
    assert round_with_head.broadcast is not None


class _NoLogprobs:
    def prepare(self):
        pass

    def functional(self, *, session=None, dynamic_inputs=False):
        return self

    def __call__(self):
        pass

    def run(self, *args, **kwargs):
        pass


class _CpuCausalPrefixAllocator:
    def functional(self):
        return self

    def __call__(self, confidence, slots, submitted, source_valid, prefix_limits, query_lengths):
        admitted = submitted & source_valid
        query_lengths.copy_(torch.where(admitted, prefix_limits, 0))
        return admitted


def _make_dp_ep_commit_fixture(*, world_size=4, batch=1, width=8, vocab=32, live=1):
    from hyperflare_recipes.components.parallel_draft import DraftProposalState
    from hyperflare_recipes.components.speculation import (
        PreparedSpeculativeCommit,
        SpeculativeAcceptance,
        SpeculativeRngState,
    )
    from ignition.components.completion import CompletionOutputs
    from ignition.components.sampling import DeviceRequestState, RequestAdmission

    state = DeviceRequestState.allocate("cpu", vocab_size=vocab, capacity=batch)
    state.admit(
        0,
        RequestAdmission(generation=1, seed=42, max_new_tokens=32, temperature=1.0, top_k=0, top_p=1.0),
        list(range(27)),
        consumed_tokens=27,
    )
    state.generated_tokens[0] = 1
    state.pending_token[0] = 5
    state.histogram[0, 5] = 1
    state.rng_counter[0] = 1

    query_lengths = torch.zeros(batch, dtype=torch.int32)
    prefix_limits = torch.full((batch,), width, dtype=torch.int32)
    row_slot_ids = torch.tensor([0] if live > 0 else [-1], dtype=torch.int32)
    row_generations = torch.tensor([1] if live > 0 else [0], dtype=torch.int64)
    live_rows = torch.tensor([live], dtype=torch.int32)
    completion = CompletionOutputs.allocate((2, batch, 16 + width), device="cpu")
    frame = torch.tensor([0], dtype=torch.int32)
    sequence = torch.tensor([4], dtype=torch.int64)
    rng = SpeculativeRngState.allocate("cpu", capacity=batch)
    rng.generation[0] = 1
    rng.target_offset[0] = 0

    acceptance = SpeculativeAcceptance.allocate(batch, width, "cpu")
    inputs_tpl = torch.arange(5, 5 + width, dtype=torch.int64).unsqueeze(0)
    commit = PreparedSpeculativeCommit(
        state,
        acceptance,
        inputs_tpl,
        row_slot_ids,
        row_generations,
        live_rows,
        completion,
        frame,
        sequence,
        logprobs=_NoLogprobs(),
        rng=rng,
        token_limits=query_lengths,
    )
    commit.prepare()
    commit.functional()

    owner = SimpleNamespace(
        dp_ep=world_size > 1,
        inputs=SimpleNamespace(
            query_lengths=query_lengths,
            row_slot_ids=row_slot_ids,
            row_generations=row_generations,
            live_rows=live_rows,
        ),
        requests=state,
        pool=SimpleNamespace(backing=torch.empty(0)),
        weights=SimpleNamespace(
            shard=SimpleNamespace(rank=0, world_size=world_size),
            draft=SimpleNamespace(confidence_head=None),
        ),
        collectives={"runtime": None, "vocabulary_runtime": None, "coordinator": None},
        session=None,
        frame=frame,
    )

    def fake_propose(advance_rng=False, probabilities=None):
        return DraftProposalState(
            before=torch.tensor([27], dtype=torch.int64),
            active=torch.tensor([live > 0]),
            candidates=inputs_tpl.clone(),
            drafts=inputs_tpl[:, 1:].clone(),
            valid=torch.ones((batch, width - 1), dtype=torch.bool),
            base_offset=torch.zeros(batch, dtype=torch.int64),
            metadata=None,
            confidence=torch.full((batch, width - 1), 0.9, dtype=torch.float32),
        )

    def fake_verify(admitted, *, probabilities, proposal):
        acc = SpeculativeAcceptance.allocate(batch, width, "cpu")
        ql = owner.inputs.query_lengths[:batch]
        valid = admitted & (ql >= 1) & (ql <= width)
        acc.valid.copy_(valid)
        acc.offered_drafts.copy_((ql - 1).clamp(0, width - 1))
        acc.accepted_drafts.copy_(torch.where(valid, acc.offered_drafts, 0))
        acc.proposed_count.copy_(torch.where(valid, acc.accepted_drafts + 1, 0))
        acc.rng_increment.copy_(torch.where(valid, 12, 0))
        acc.token_ids.copy_(torch.where(valid[:, None], proposal.candidates + 1, -1))
        committed = commit(torch.zeros((batch, width, vocab)), acceptance=acc, inputs=proposal.candidates)
        return None, acc, committed

    source = SimpleNamespace(
        batch=batch,
        width=width,
        owner=owner,
        probability_shape=(batch, width - 1, vocab),
        distribution_confidence=True,
        propose=fake_propose,
        commit_draft_rng=lambda *, proposal: None,
    )
    target = SimpleNamespace(
        batch=batch,
        width=width,
        owner=owner,
        target_token_capacity=width,
        verify=fake_verify,
    )
    return owner, state, completion, prefix_limits, inputs_tpl, source, target


def test_dp_ep_packed_speculation_uses_rank_local_validation_world():
    from unittest.mock import patch

    from ignition.components.sampling import RUNNING

    owner, state, completion, prefix_limits, _inputs_tpl, source, target = _make_dp_ep_commit_fixture(
        world_size=4, batch=1, width=8, vocab=32, live=1
    )
    with patch(
        "hyperflare_recipes.components.packed_speculation.PreparedCausalPrefixAllocation",
        lambda *a, **kw: _CpuCausalPrefixAllocator(),
    ):
        packed = PreparedPackedSpeculativeRound(
            source, target, prefix_limits, torch.zeros((2, 1, 7)), name="packed-speculative1x8-drafts7-tokens8"
        )
        assert packed.validation.single
        assert packed.world == 1
        _, _, committed = packed()
        assert owner.inputs.query_lengths.tolist() == [8]
        assert committed.emitted_count.tolist() == [8]
        assert state.status[0].item() == RUNNING
        assert state.error_code[0].item() == 0
        assert completion.records[0, 0, 5:7].tolist() == [RUNNING, 0]

    # Zero-live DP-EP participant (live_rows = 0) stays idle with zero error.
    owner_idle, state_idle, _completion_idle, prefix_idle, _, source_idle, target_idle = _make_dp_ep_commit_fixture(
        world_size=4, batch=1, width=8, vocab=32, live=0
    )
    with patch(
        "hyperflare_recipes.components.packed_speculation.PreparedCausalPrefixAllocation",
        lambda *a, **kw: _CpuCausalPrefixAllocator(),
    ):
        packed_idle = PreparedPackedSpeculativeRound(
            source_idle, target_idle, prefix_idle, torch.zeros((2, 1, 7)), name="packed-idle"
        )
        assert packed_idle.world == 1
        _, _, committed_idle = packed_idle()
        assert owner_idle.inputs.query_lengths.tolist() == [0]
        assert committed_idle.emitted_count.tolist() == [0]
        assert state_idle.error_code[0].item() == 0


def test_tp_packed_speculation_retains_world_size_agreement_when_collective_present():
    from unittest.mock import patch

    class _FakeCollectiveAllReduce:
        def __init__(self, *args, **kwargs):
            self.single = False

        def functional(self, *, session):
            return self

        def __call__(self, source):
            # Simulate rank disagreement (only 3 of 4 ranks admitted).
            return source * 3

    owner, state, _, prefix_limits, _, source, target = _make_dp_ep_commit_fixture(
        world_size=4, batch=1, width=8, vocab=32, live=1
    )
    owner.dp_ep = False
    owner.collectives["runtime"] = object()
    with (
        patch(
            "hyperflare_recipes.components.packed_speculation.PreparedAllReduce",
            _FakeCollectiveAllReduce,
        ),
        patch(
            "hyperflare_recipes.components.packed_speculation.PreparedCausalPrefixAllocation",
            lambda *a, **kw: _CpuCausalPrefixAllocator(),
        ),
    ):
        packed = PreparedPackedSpeculativeRound(
            source, target, prefix_limits, torch.zeros((2, 1, 7)), name="tp4-packed"
        )
        assert packed.world == 4
        packed()
        assert owner.inputs.query_lengths.tolist() == [0]
        assert state.error_code[0].item() == 6
