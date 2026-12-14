# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Proposal composition keeps metadata and sampling intermediates local to each call."""

from types import SimpleNamespace

import pytest
import torch

from hyperflare_recipes.components.parallel_draft import PreparedParallelDraftRound
from hyperflare_recipes.components.speculation import DRAFT_RNG_DOMAIN


class Proposal:
    has_source_logits = True
    layout = {"probabilities": ((2, 1, 8), torch.float32), "valid": ((2, 1), torch.bool)}

    def __init__(self, token, prefix):
        self.token, self.prefix = token, prefix

    def run(self, scratch, logits, *, source_logits, shortlist_ids, candidates, seed, offset, sampled):
        assert source_logits.shape == (2, 8)
        assert shortlist_ids is None
        assert candidates[0, :len(self.prefix)].tolist() == self.prefix
        assert seed.tolist() == [103 ^ DRAFT_RNG_DOMAIN, 101 ^ DRAFT_RNG_DOMAIN]
        sampled.copy_(torch.tensor([self.token, 0]))
        scratch["valid"].fill_(True)
        scratch["probabilities"].zero_()
        scratch["probabilities"].scatter_(2, sampled[:, None, None], 1.)
        return scratch["probabilities"]


def test_proposal_metadata_and_rng_use_runtime_rows_without_retaining_destinations():
    requests = SimpleNamespace(capacity=3, vocab_size=8, histogram=torch.zeros(3, 8, dtype=torch.int32),
        consumed_tokens=torch.tensor([3, 7, 9]), pending_token=torch.tensor([1, 2, 3]),
        generation=torch.tensor([4, 5, 6]), seed=torch.tensor([101, 102, 103], dtype=torch.int64))
    inputs = SimpleNamespace(row_slot_ids=torch.tensor([2, 0], dtype=torch.int32),
        query_lengths=torch.tensor([3, 1], dtype=torch.int32), request_state_rows=torch.tensor([[1], [2], [3]]),
        page_tables=torch.tensor([[0], [1], [2]], dtype=torch.int32), live_rows=torch.tensor([2], dtype=torch.int32))
    owner = SimpleNamespace(requests=requests, inputs=inputs, block_size=3, logit_offset=1,
        weights=SimpleNamespace(config=SimpleNamespace(draft=SimpleNamespace(noise_token=7))),
        generation=torch.tensor([4, 5, 0]), offset=torch.tensor([40, 50, 60]))
    operation = object.__new__(PreparedParallelDraftRound)
    operation.owner, operation.batch, operation.width = owner, 2, 3
    operation.local_metadata, operation.generate_proposals = True, True
    operation.vocabulary_parallel = False
    operation.operations = None, (Proposal(6, []), Proposal(5, [6])), None, None
    operation.validator = SimpleNamespace(validate=lambda: (torch.zeros(1, 8), torch.tensor([True, False, True])),
        begin=lambda totals, present: SimpleNamespace(lengths=torch.tensor([1, 0])))
    operation.validation = lambda values: values
    observed_metadata = []

    def draft(metadata):
        observed_metadata.append(metadata)
        return torch.zeros(6, 8), None

    operation.draft = draft
    operation.shortlisted_selector = operation.selector = operation.markov = None
    operation.full_proposal = operation.proposal_block = None
    operation.sampling_scratch = {}
    for name in ("metadata", "draft_metadata", "draft_inputs", "markov_token", "before", "active", "candidates",
                 "drafts", "valid", "seed", "offset", "base_offset", "sampled", "logits", "probabilities"):
        setattr(operation, name, None)
    probabilities = torch.empty(2, 2, 8)
    first = operation.propose(probabilities=probabilities)
    assert first.candidates.tolist() == [[3, 6, 5], [1, 0, 0]]
    assert first.valid.tolist() == [[True, True], [False, False]]
    assert first.before.tolist() == [9, 3]
    assert first.base_offset.tolist() == [0, 40]
    assert first.metadata.state_rows.tolist() == [3, 0]
    assert first.metadata.lengths.tolist() == [3, 0]
    assert first.metadata.token_ids.tolist() == [3, 7, 7, 0, 0, 0]
    assert first.metadata.live_counts.tolist() == [3, 2]
    assert owner.offset.tolist() == [40, 50, 8]
    assert owner.generation.tolist() == [4, 5, 6]
    assert torch.equal(probabilities.sum(-1), torch.ones(2, 2))
    requests.pending_token[2] = 4
    requests.consumed_tokens[2] = 12
    second = operation.propose(advance_rng=False, probabilities=probabilities)
    assert second.candidates[0, 0] == 4 and second.before[0] == 12
    assert first.candidates[0, 0] == 3 and first.before[0] == 9
    assert second.base_offset.tolist() == [8, 40]
    assert second.metadata is not first.metadata
    for name in ("metadata", "draft_metadata", "draft_inputs", "before", "active", "candidates", "drafts",
                 "valid", "seed", "offset", "base_offset", "sampled", "markov_token", "probabilities"):
        assert getattr(operation, name) is None


def test_verification_passes_local_metadata_through_commit_and_preserves_inactive_hidden_rows():
    from hyperflare_recipes.components.parallel_draft import DraftProposalState

    proposal = DraftProposalState(torch.tensor([9, 3]), torch.tensor([True, False]),
        torch.tensor([[3, 6, 5], [1, 0, 0]]), torch.tensor([[6, 5], [0, 0]]),
        torch.tensor([[True, True], [False, False]]), torch.tensor([0, 40]), None)
    inputs = SimpleNamespace(row_slot_ids=torch.tensor([2, 0]), query_lengths=torch.tensor([3, 1]),
        request_state_rows=torch.tensor([[1], [2], [3]]), page_tables=torch.tensor([[0], [1], [2]]),
        live_rows=torch.tensor([2], dtype=torch.int32))
    hidden = torch.arange(12).view(6, 2).float()
    pool = SimpleNamespace(last_hidden=torch.full((4, 2), -3.))
    calls = []

    class Decoder:
        def __call__(self, metadata):
            calls.append(("decode", metadata))
            return hidden, torch.zeros(6, 8), torch.ones(4, 2), {"records": torch.ones(1)}

        def commit(self, counts, records, metadata):
            assert counts.tolist() == [2, 0] and records["records"].item() == 1
            calls.append(("commit", metadata))

    class Target:
        layout = {"probabilities": ((2, 3, 8), torch.float32), "valid": ((2, 3), torch.bool)}

        def run(self, scratch, logits, *, candidates):
            assert candidates is proposal.drafts and logits.shape == (2, 3, 8)
            scratch["probabilities"].fill_(.125)
            scratch["valid"].fill_(True)

    acceptance = SimpleNamespace(valid=torch.tensor([True, False]))

    class Verification:
        layout = {}

        def run(self, scratch, probabilities, target, valid, *, drafts, draft_valid, disjoint):
            assert drafts is proposal.drafts and draft_valid is proposal.valid and disjoint
            return acceptance

    committed = SimpleNamespace(emitted_count=torch.tensor([2, 0], dtype=torch.int32))

    def commit(logits, *, acceptance, inputs):
        assert inputs is proposal.candidates
        assert acceptance.valid.tolist() == [True, False]
        return committed

    operation = object.__new__(PreparedParallelDraftRound)
    operation.owner = SimpleNamespace(inputs=inputs, requests=SimpleNamespace(capacity=3),
        weights=SimpleNamespace(config=SimpleNamespace(text={"hidden_size": 2})), pool=pool)
    operation.batch, operation.width, operation.target_token_capacity = 2, 3, 4
    operation.rows = None
    operation.local_metadata, operation.vocabulary_parallel = True, False
    operation.sampling_scratch = {}
    operation.operations = Target(), (), Verification(), commit
    operation.decoder = Decoder()
    operation.context = lambda auxiliary, counts, metadata: calls.append(("context", metadata))
    operation.metadata = operation.active = operation.before = operation.candidates = None
    metadata, actual_acceptance, actual_commit = operation.verify(
        probabilities=torch.full((2, 2, 8), .125), proposal=proposal)
    assert actual_acceptance is acceptance and actual_commit is committed
    assert [kind for kind, _ in calls] == ["decode", "commit", "context"]
    assert all(value is metadata for _, value in calls)
    assert metadata.starts.tolist() == [9, 3] and metadata.lengths.tolist() == [3, 0]
    assert metadata.token_ids.tolist() == [3, 6, 5, 0]
    assert torch.equal(pool.last_hidden[3], hidden[1])
    assert torch.equal(pool.last_hidden[:3], torch.full((3, 2), -3.))
    assert operation.metadata is None and operation.candidates is None


def test_rotary_offsets_follow_the_layout_declaration():
    """A declared layout region selects offsets; every other pool keeps token positions."""
    import pytest
    from hyperflare_recipes.components.paged_batch import Metadata, rotary_offset_region
    from ignition.components.state import StateLayout

    region = torch.tensor([[0], [3], [7]], dtype=torch.int64)
    # A layout that stores a region without declaring rotary_region keeps indices.
    undeclared = StateLayout.from_specs((("rotary_offset", (1,), torch.int64),))
    flash = SimpleNamespace(layout=undeclared, region=lambda name: region)
    assert rotary_offset_region(flash) is None
    # Storage without a state layout holds no offsets.
    assert rotary_offset_region(SimpleNamespace(memory_capacity=torch.tensor([5, 16]))) is None
    declared = StateLayout.from_specs((("rotary_offset", (1,), torch.int64),),
        rotary_region="rotary_offset")
    assert rotary_offset_region(SimpleNamespace(layout=declared, region=lambda name: region)) is region
    with pytest.raises(ValueError, match="not in the layout"):
        StateLayout.from_specs((("consumed_tokens", (1,), torch.int64),), rotary_region="rotary_offset")
    without = Metadata.pack(torch.tensor([5], dtype=torch.int64), torch.tensor([3], dtype=torch.int32),
        torch.tensor([1], dtype=torch.int64), torch.zeros((1, 1), dtype=torch.int32),
        torch.zeros((1, 3), dtype=torch.int64), torch.ones(1, dtype=torch.int32), token_capacity=3)
    assert without.rotary_positions is None and without.positions.tolist() == [5, 6, 7]


def test_verification_rotates_target_rows_at_the_offsets_its_proposal_carries():
    """Proposals carry each row's rotary offset from the proposing round's batch to verification."""
    import pytest
    from hyperflare_recipes.components.parallel_draft import DraftProposalState

    proposal = DraftProposalState(torch.tensor([9, 3]), torch.tensor([True, False]),
        torch.tensor([[3, 6, 5], [1, 0, 0]]), torch.tensor([[6, 5], [0, 0]]),
        torch.tensor([[True, True], [False, False]]), torch.tensor([0, 40]), None,
        rotary_offsets=torch.tensor([7, 0]))
    inputs = SimpleNamespace(row_slot_ids=torch.tensor([2, 0]), query_lengths=torch.tensor([3, 1]),
        request_state_rows=torch.tensor([[1], [2], [3]]), page_tables=torch.tensor([[0], [1], [2]]),
        live_rows=torch.tensor([2], dtype=torch.int32))
    observed = []

    class Decoder:
        def __call__(self, metadata):
            observed.append(metadata)
            raise StopIteration

    operation = object.__new__(PreparedParallelDraftRound)
    operation.owner = SimpleNamespace(inputs=inputs, requests=SimpleNamespace(capacity=3))
    operation.batch, operation.width, operation.target_token_capacity = 2, 3, 4
    operation.operations = None, (), None, None
    operation.decoder = Decoder()
    with pytest.raises(StopIteration):
        operation.verify(probabilities=torch.full((2, 2, 8), .125), proposal=proposal)
    metadata, = observed
    assert metadata.positions.tolist() == [9, 10, 11, -1]
    assert metadata.rotary_positions[:, 0].tolist() == [16, 17, 18, -1]


def test_draft_round_builds_its_batch_from_the_layout_declaration(monkeypatch):
    import hyperflare_recipes.components.parallel_draft as module
    import hyperflare_recipes.components.paged_batch as batch_module
    from hyperflare_recipes.components.paged_batch import BatchInputs, PreparedBatch, RotaryBatch
    from ignition.components.sampling import DeviceRequestState
    from ignition.components.state import StateLayout

    monkeypatch.setattr(module, "PreparedAllReduce", lambda *args, **options: None)

    class TokenState:
        def __init__(self, *args, **options):
            pass

        def prepare(self):
            return self

        def functional(self):
            return self

    monkeypatch.setattr(batch_module, "PreparedTokenState", TokenState)

    def owner(layout):
        region = torch.zeros((2, 1), dtype=torch.int64)
        pool = SimpleNamespace(layout=layout, backing=torch.zeros(2, 1),
            memory_capacity=torch.tensor([5, 16]), region=lambda name: region)
        return SimpleNamespace(
            pool=pool, inputs=BatchInputs.allocate(4, 1, "cpu", capacity=2),
            requests=DeviceRequestState.allocate("cpu", vocab_size=8, capacity=2),
            weights=SimpleNamespace(shard=SimpleNamespace(world_size=1),
                config=SimpleNamespace(draft=SimpleNamespace(noise_token=0))),
            tables=None, scratch=None, draft_scratch=None,
            forwards=SimpleNamespace(markov=None), collectives={"runtime": None, "coordinator": None},
            session=None, page_tokens=64, block_size=4,
        )

    def build(layout):
        return module.PreparedParallelDraftRound(owner(layout), 2, 4, "round",
            generate_proposals=False, proposal_only=True)

    undeclared = build(StateLayout.from_specs((("rotary_offset", (1,), torch.int64),)))
    assert type(undeclared.validator) is PreparedBatch
    assert undeclared.metadata.rotary_positions is None
    declared = build(StateLayout.from_specs((("rotary_offset", (1,), torch.int64),),
        rotary_region="rotary_offset"))
    assert type(declared.validator) is RotaryBatch
    assert declared.metadata.rotary_positions is None


@pytest.mark.parametrize("batch,expected_kernel,expected_grid,expected_chunk,expected_warps", [
    (1, "_markov_step", (8, 1, 1), 128, 4),
    (2, "_markov_step_batched", (8, 1, 1), 128, 4),
    (4, "_markov_step_batched4", (8, 1, 1), 128, 2),
    (8, "_markov_step_batched8", (8, 1, 1), 128, 2),
    (16, "_markov_step_tiled_2d", (1, 8, 1), 128, 4),
    (32, "_markov_step_tiled_2d", (1, 8, 1), 128, 4),
])
def test_markov_proposals_selects_batched8_through_32_and_pre_resolves_batch_one(
        monkeypatch, batch, expected_kernel, expected_grid, expected_chunk, expected_warps):
    import hyperflare_recipes.components.markov_sampling as ms
    from ignition.components.sampling import DeviceRequestState

    recorded = []

    class FakePrepared:
        def __init__(self, kernel, args, grid, options):
            self.kernel, self.args, self.grid, self.options = kernel, args, grid, options
            self.compiled = None

        def __call__(self):
            pass

    def fake_prepare_triton(kernel, args, grid, **options):
        op = FakePrepared(kernel, args, grid, options)
        recorded.append(op)
        return op

    monkeypatch.setattr(ms, "prepare_triton", fake_prepare_triton)
    depth, vocab, rank = 7, 1024, 256
    state = DeviceRequestState.allocate("cpu", vocab_size=vocab, capacity=max(4, batch))
    op = ms.PreparedMarkovProposals(
        torch.zeros((batch, depth, vocab), dtype=torch.bfloat16),
        torch.zeros((vocab, rank), dtype=torch.bfloat16),
        torch.zeros((vocab, rank), dtype=torch.bfloat16),
        torch.zeros((batch,), dtype=torch.int64),
        torch.zeros((batch, depth), dtype=torch.int64),
        torch.zeros((batch, depth, vocab), dtype=torch.float32),
        torch.zeros((batch, depth), dtype=torch.bool),
        state,
        torch.arange(batch, dtype=torch.int32),
        torch.zeros((batch,), dtype=torch.int64),
        torch.tensor([batch], dtype=torch.int32),
        torch.zeros((batch,), dtype=torch.int64),
        torch.zeros((batch,), dtype=torch.int64),
    )
    op.prepare()
    assert op.pre_resolve is True
    assert len(op.step_ops) == depth
    assert op.resolve_ops[0] is None
    assert all(r is not None and r.grid == (batch, 1, 1) for r in op.resolve_ops[1:])
    assert op.reduce_lse_op is not None and op.reduce_lse_op.grid == (batch, depth, 1)
    assert op.norm_op.kernel.__name__ == "_normalize_fast"
    assert op.norm_op.grid == (vocab // 256, batch, depth)
    for sop in op.step_ops:
        assert sop.kernel.__name__ == expected_kernel
        assert sop.grid == expected_grid
        assert sop.options["CHUNK"] == expected_chunk
        assert sop.options["num_warps"] == expected_warps


@pytest.mark.parametrize("batch,expected_fused", [(1, True), (2, True), (4, True), (6, True), (8, True), (16, True), (32, True)])
def test_parallel_draft_round_enables_fused_markov_for_batches_16_and_32(monkeypatch, batch, expected_fused):
    import hyperflare_recipes.components.markov_sampling as ms
    import hyperflare_recipes.components.parallel_draft as pd
    from ignition.components.sampling import DeviceRequestState

    fused_calls = []

    class FakeMarkovProposals:
        def __init__(self, *args, **kwargs):
            fused_calls.append((args, kwargs))

        def prepare(self):
            pass

        def functional(self, **kwargs):
            return self

    class FakeTokenBroadcast:
        def __init__(self, *args, **kwargs):
            pass

    monkeypatch.setattr(ms, "PreparedMarkovProposals", FakeMarkovProposals)
    monkeypatch.setattr(ms, "PreparedDraftTokenBroadcast", FakeTokenBroadcast)
    monkeypatch.setattr(pd, "prepare_sampling_broadcasts", lambda *args, **kwargs: None)

    vocab, depth = 128, 7
    state = DeviceRequestState.allocate("cpu", vocab_size=vocab, capacity=max(4, batch))
    head = torch.zeros((vocab, 64), dtype=torch.bfloat16)
    owner = SimpleNamespace(
        requests=state,
        inputs=SimpleNamespace(
            row_slot_ids=torch.zeros(batch, dtype=torch.int32),
            row_generations=torch.zeros(batch, dtype=torch.int64),
            live_rows=torch.tensor([batch], dtype=torch.int32),
            query_lengths=torch.full((batch,), depth + 1, dtype=torch.int32),
        ),
        weights=SimpleNamespace(draft=SimpleNamespace(
            markov_head=head, markov_embedding=torch.zeros_like(head))),
        block_proposal_broadcast=True,
        markov_runtime=None,
        logit_offset=0,
        session=None,
        collectives={"vocabulary_runtime": None, "coordinator": None},
    )
    op = object.__new__(pd.PreparedParallelDraftRound)
    op.owner, op.batch, op.width = owner, batch, depth + 1
    op.vocabulary_parallel = False
    op.generate_proposals = True
    op.proposal_only = True
    op.target_token_capacity = batch * (depth + 1)
    op.name = f"proposal{batch}x{depth + 1}"
    op.operations = None
    op.selector = None
    op.shortlisted_selector = None
    op.markov = object()
    op.draft = SimpleNamespace(logit_shape=(batch * depth, vocab), logit_dtype=torch.bfloat16,
                               release_outputs=lambda: None)
    op.validator = SimpleNamespace(functional=lambda: None)
    op.validation = SimpleNamespace(functional=lambda **kw: None)
    op.context = None
    op.logits = torch.zeros((batch, 1, vocab), dtype=torch.float32)
    op.drafts = torch.zeros((batch, depth), dtype=torch.int64)
    op.probabilities = torch.zeros((batch, depth, vocab), dtype=torch.float32)
    op.valid = torch.zeros((batch, depth), dtype=torch.bool)
    op.markov_token = torch.zeros((batch,), dtype=torch.int64)
    op.seed = torch.zeros((batch,), dtype=torch.int64)
    op.offset = torch.zeros((batch,), dtype=torch.int64)
    op.base_offset = torch.zeros((batch,), dtype=torch.int64)
    op.sampled = torch.zeros((batch,), dtype=torch.int64)
    op.full_proposal = None
    op.proposal_block = None
    op.prepare()
    assert (op.full_proposal is not None) == expected_fused
    assert len(fused_calls) == (1 if expected_fused else 0)


def test_markov_previous_and_tiled_2d_inactive_rows_nan_safe_in_interpreter():
    import os
    import subprocess
    import sys

    script = """
import torch
import triton
import triton.language as tl
import hyperflare_recipes.components.markov_sampling as ms
from ignition.components.sampling import DeviceRequestState, RUNNING

# Triton's CPU interpreter does not lower CUDA libdevice.log1p; substitute an equivalent
# Triton expression in this CPU-only subprocess so _markov_step_tiled_2d executes end-to-end.
@triton.jit
def _interp_log1p(x):
    return tl.log(1.0 + x)

ms.libdevice.log1p = _interp_log1p

batch, vocab, depth, rank, live_count = 32, 1091, 2, 64, 7
blocks = triton.cdiv(vocab, 128)  # 9 < PAD=16
pad = triton.next_power_of_2(blocks)
assert blocks == 9 and pad == 16

state = DeviceRequestState.allocate("cpu", vocab_size=vocab, capacity=batch)
state.status.fill_(RUNNING)
state.generation.fill_(1)
state.parameters[:, 0] = 1.0
state.parameters[:, 3] = 1.0
slots = torch.arange(batch, dtype=torch.int32)
generations = torch.ones((batch,), dtype=torch.int64)
live_rows = torch.tensor([live_count], dtype=torch.int32)
seeds = torch.arange(batch, dtype=torch.int64)
offsets = torch.zeros((batch,), dtype=torch.int64)
pending = torch.zeros((batch,), dtype=torch.int64)
base = torch.randn((batch, depth, vocab), dtype=torch.bfloat16)
embed = torch.randn((vocab, rank), dtype=torch.bfloat16) * 0.05
head = torch.randn((vocab, rank), dtype=torch.bfloat16) * 0.05
head_scale = torch.ones((vocab,), dtype=torch.float32)

tokens = torch.full((batch, depth), -7, dtype=torch.int64)
scores = torch.full((batch, depth, vocab), float("nan"), dtype=torch.float32)
valid = torch.ones((batch, depth), dtype=torch.bool)
# Poison scratch maxima/arguments with NaN/-1 to verify row >= live_rows does not read Arg OOB.
lse_max = torch.full((batch, depth, blocks), float("nan"), dtype=torch.float32)
lse_sum = torch.full((batch, depth, blocks), float("nan"), dtype=torch.float32)
bad = torch.zeros((batch, depth, blocks), dtype=torch.bool)
maxima = torch.full((batch, blocks), float("nan"), dtype=torch.float32)
arg = torch.full((batch, blocks), -1, dtype=torch.int64)
out_max = torch.full((batch, depth), float("nan"), dtype=torch.float32)
out_total = torch.full((batch, depth), float("nan"), dtype=torch.float32)

# Run step 0 with ROW_TILE=16 (tile 0 has rows 0..15 with 7..15 inactive; tile 1 has row_base=16 >= live_count).
ms._markov_step_tiled_2d[(batch // 16, blocks, 1)](
    base, embed, head, head_scale, pending, tokens, scores, lse_max, lse_sum, bad,
    maxima, arg, maxima, arg, seeds, offsets, state.histogram, slots, generations, live_rows,
    state.generation, state.status, state.parameters, state.grammar_mask, state.grammar_enabled,
    base.stride(0), base.stride(1), state.histogram.stride(0), state.grammar_mask.stride(0),
    vocab, rank, depth, 0, blocks, pad, batch, batch, RUNNING, 128, 64, False, 16,
)
# _resolve_prev_kernel reads maxima/arg for every row including row=31 (last row, NaN maxima, BLOCKS < PAD).
ms._resolve_prev_kernel[(batch,)](
    pending, tokens, lse_max, bad, maxima, arg, slots, generations, live_rows,
    state.generation, state.status, vocab, depth, 1, blocks, pad, batch, batch, RUNNING,
)
assert (tokens[live_count:, 0] == 0).all()
assert (tokens[:live_count, 0] >= 0).all() and (tokens[:live_count, 0] < vocab).all()

# Run step 1 and _reduce_lse_kernel + _normalize_fast on NaN-poisoned inactive rows.
ms._markov_step_tiled_2d[(batch // 16, blocks, 1)](
    base, embed, head, head_scale, pending, tokens, scores, lse_max, lse_sum, bad,
    maxima, arg, maxima, arg, seeds, offsets, state.histogram, slots, generations, live_rows,
    state.generation, state.status, state.parameters, state.grammar_mask, state.grammar_enabled,
    base.stride(0), base.stride(1), state.histogram.stride(0), state.grammar_mask.stride(0),
    vocab, rank, depth, 1, blocks, pad, batch, batch, RUNNING, 128, 64, False, 16,
)
ms._reduce_lse_kernel[(batch, depth)](
    lse_max, lse_sum, bad, maxima, arg, tokens, valid, out_max, out_total, out_max,
    slots, generations, live_rows, state.generation, state.status,
    depth, depth, blocks, pad, batch, batch, RUNNING, False,
)
ms._normalize_fast[(blocks, batch, depth)](
    scores, out_max, out_total, valid, lse_sum, vocab, depth, depth, 128, blocks, False,
)
assert valid[:live_count].all()
assert not valid[live_count:].any()
assert (tokens[live_count:] == 0).all()
assert torch.allclose(scores[live_count:, :, 0], torch.ones((batch - live_count, depth)))
assert (scores[live_count:, :, 1:] == 0.0).all()
assert torch.allclose(scores[:live_count].sum(dim=-1), torch.ones((live_count, depth)), atol=1e-5)

# Also exercise BLOCK_SCALED=True end-to-end with NaN-poisoned inactive rows and BLOCKS < PAD.
scores_bf16 = torch.full((batch, depth, vocab), float("nan"), dtype=torch.bfloat16)
block_scales = torch.full((batch, depth, blocks), float("nan"), dtype=torch.float32)
tokens_bs = torch.full((batch, depth), -7, dtype=torch.int64)
valid_bs = torch.ones((batch, depth), dtype=torch.bool)
lse_max_bs = torch.full((batch, depth, blocks), float("nan"), dtype=torch.float32)
lse_sum_bs = torch.full((batch, depth, blocks), float("nan"), dtype=torch.float32)
bad_bs = torch.zeros((batch, depth, blocks), dtype=torch.bool)
maxima_bs = torch.full((batch, blocks), float("nan"), dtype=torch.float32)
arg_bs = torch.full((batch, blocks), -1, dtype=torch.int64)
ms._markov_step_tiled_2d[(batch // 16, blocks, 1)](
    base, embed, head, head_scale, pending, tokens_bs, scores_bf16, lse_max_bs, lse_sum_bs, bad_bs,
    maxima_bs, arg_bs, maxima_bs, arg_bs, seeds, offsets, state.histogram, slots, generations, live_rows,
    state.generation, state.status, state.parameters, state.grammar_mask, state.grammar_enabled,
    base.stride(0), base.stride(1), state.histogram.stride(0), state.grammar_mask.stride(0),
    vocab, rank, depth, 0, blocks, pad, batch, batch, RUNNING, 128, 64, False, 16, True,
)
ms._resolve_prev_kernel[(batch,)](
    pending, tokens_bs, lse_max_bs, bad_bs, maxima_bs, arg_bs, slots, generations, live_rows,
    state.generation, state.status, vocab, depth, 1, blocks, pad, batch, batch, RUNNING,
)
ms._markov_step_tiled_2d[(batch // 16, blocks, 1)](
    base, embed, head, head_scale, pending, tokens_bs, scores_bf16, lse_max_bs, lse_sum_bs, bad_bs,
    maxima_bs, arg_bs, maxima_bs, arg_bs, seeds, offsets, state.histogram, slots, generations, live_rows,
    state.generation, state.status, state.parameters, state.grammar_mask, state.grammar_enabled,
    base.stride(0), base.stride(1), state.histogram.stride(0), state.grammar_mask.stride(0),
    vocab, rank, depth, 1, blocks, pad, batch, batch, RUNNING, 128, 64, False, 16, True,
)
ms._reduce_lse_kernel[(batch, depth)](
    lse_max_bs, lse_sum_bs, bad_bs, maxima_bs, arg_bs, tokens_bs, valid_bs, out_max, out_total, block_scales,
    slots, generations, live_rows, state.generation, state.status,
    depth, depth, blocks, pad, batch, batch, RUNNING, True,
)
assert valid_bs[:live_count].all()
assert not valid_bs[live_count:].any()
assert (tokens_bs[live_count:] == 0).all()
assert torch.isfinite(block_scales[:live_count]).all()
assert (block_scales[live_count:] == 0.0).all()
"""
    env = {**os.environ, "TRITON_INTERPRET": "1", "CUDA_VISIBLE_DEVICES": ""}
    subprocess.run([sys.executable, "-c", script], env=env, check=True)
