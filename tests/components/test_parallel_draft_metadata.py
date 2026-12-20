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

        def run(self, scratch, logits, *, candidates, token_limits=None):
            assert candidates is proposal.drafts and logits.shape == (2, 3, 8)
            assert token_limits is not None and token_limits.tolist() == [3, 0]
            scratch["probabilities"].fill_(.125)
            scratch["valid"].fill_(True)

    acceptance = SimpleNamespace(valid=torch.tensor([True, False]))

    class Verification:
        layout = {}

        def run(self, scratch, probabilities, target, valid, *, drafts, draft_valid, disjoint, token_limits=None):
            assert drafts is proposal.drafts and draft_valid is proposal.valid and disjoint
            assert token_limits is not None and token_limits.tolist() == [3, 0]
            return acceptance

    committed = SimpleNamespace(emitted_count=torch.tensor([2, 0], dtype=torch.int32))

    def commit(logits, *, acceptance, inputs, token_limits=None):
        assert inputs is proposal.candidates
        assert acceptance.valid.tolist() == [True, False]
        assert token_limits is not None and token_limits.tolist() == [3, 0]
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
    from hyperflare_recipes.components.paged_batch import BatchInputs, Metadata, PreparedBatch, RotaryBatch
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
    (16, "_markov_step_batched8", (8, 2, 1), 128, 2),
    (32, "_markov_step_batched8", (8, 4, 1), 128, 2),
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


@pytest.mark.parametrize("batch,expected_fused", [(1, True), (2, True), (4, True), (8, True), (16, True), (32, True)])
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


@pytest.mark.parametrize(
    "full_proposal,expect_zeros",
    [
        (SimpleNamespace(active_steps=0), True),
        (SimpleNamespace(active_steps=2), False),
        (SimpleNamespace(), False),
    ],
)
def test_parallel_draft_propose_guards_empty_draft_allocation_on_active_steps(
    monkeypatch, full_proposal, expect_zeros
):
    from hyperflare_recipes.components import parallel_draft as pd

    b, w = 2, 4
    calls = []
    real_empty = torch.empty
    real_zeros = torch.zeros

    def track_empty(*args, **kwargs):
        shape = args[0] if args else kwargs.get("size")
        if isinstance(shape, (tuple, list)) and tuple(shape) == (b, w - 1):
            calls.append(("empty", kwargs.get("dtype")))
        return real_empty(*args, **kwargs)

    def track_zeros(*args, **kwargs):
        shape = args[0] if args else kwargs.get("size")
        if isinstance(shape, (tuple, list)) and tuple(shape) == (b, w - 1):
            calls.append(("zeros", kwargs.get("dtype")))
        return real_zeros(*args, **kwargs)

    monkeypatch.setattr(pd.torch, "empty", track_empty)
    monkeypatch.setattr(pd.torch, "zeros", track_zeros)
    monkeypatch.setattr(pd, "row_rotary_offsets", lambda _validated: None)

    class _StopAfterAlloc(RuntimeError):
        pass

    class _Requests:
        capacity = b
        histogram = torch.zeros((b, 8), dtype=torch.int32)
        pending_token = torch.zeros(b, dtype=torch.int64)
        generation = torch.ones(b, dtype=torch.int64)
        seed = torch.zeros(b, dtype=torch.int64)

        @property
        def consumed_tokens(self):
            raise _StopAfterAlloc()

    op = object.__new__(pd.PreparedParallelDraftRound)
    op.batch, op.width = b, w
    op.generate_proposals = True
    op.operations = (None, (), None, None)
    op.vocabulary_parallel = True
    op.fuse_decode_prologue = False
    op.proposal_block = None
    op.draft = None
    op.full_proposal = full_proposal
    op.validator = SimpleNamespace(
        validate=lambda: (None, None),
        begin=lambda _v, present=None: SimpleNamespace(lengths=torch.ones(b, dtype=torch.int32)),
    )
    op.validation = lambda _inp: None
    op.owner = SimpleNamespace(
        inputs=SimpleNamespace(
            row_slot_ids=torch.arange(b, dtype=torch.int32),
            query_lengths=torch.full((b,), w, dtype=torch.int32),
            request_state_rows=torch.zeros((b, 1), dtype=torch.int64),
        ),
        requests=_Requests(),
        generation=torch.ones(b, dtype=torch.int64),
        offset=torch.zeros(b, dtype=torch.int64),
        weights=SimpleNamespace(shard=SimpleNamespace(world_size=2)),
        block_size=1,
    )

    with pytest.raises(_StopAfterAlloc):
        op.propose(probabilities=torch.zeros((b, w - 1, 8), dtype=torch.float32))

    expected_alloc = "zeros" if expect_zeros else "empty"
    assert calls == [(expected_alloc, torch.int64), (expected_alloc, torch.bool)]


def test_width_one_speculative_round_rejects_invalid_length_before_packing_and_preserves_history(monkeypatch):
    """Width-1 speculative target rejects invalid lengths, packs valid neighbors, and preserves invalid history."""
    from hyperflare_recipes.components import paged_batch, token_state
    from hyperflare_recipes.components.paged_batch import BatchInputs, Metadata, PreparedBatch
    from hyperflare_recipes.components.parallel_draft import DraftProposalState
    from ignition.components.sampling import DeviceRequestState, ERROR, RUNNING

    class CpuTokenState:
        def __init__(self, state, tokens, cu, slots, epochs, live, *, buffers=None):
            self.state, self.slots, self.epochs, self.live = state, slots, epochs, live

        def prepare(self):
            return self

        def functional(self):
            return self

        def gather(self):
            rows = self.slots.numel()
            safe = self.slots.long().clamp(0, self.state.capacity - 1)
            valid = (torch.arange(rows) < self.live) & (self.slots >= 0) & (self.slots < self.state.capacity)
            valid &= (self.state.generation[safe] == self.epochs) & (self.state.status[safe] == RUNNING)
            pending = torch.where(valid, self.state.pending_token[safe], -1)
            positions = torch.where(valid, self.state.consumed_tokens[safe], 0)
            return pending, positions, None, valid.to(torch.int32)

    monkeypatch.setattr(paged_batch, "PreparedTokenState", CpuTokenState)
    monkeypatch.setattr(token_state, "PreparedTokenState", CpuTokenState)

    requests = DeviceRequestState.allocate("cpu", vocab_size=16, capacity=3)
    requests.generation.fill_(5)
    requests.status.fill_(RUNNING)
    requests.consumed_tokens.copy_(torch.tensor([11, 22, 33], dtype=torch.int64))
    requests.pending_token.copy_(torch.tensor([7, 8, 9], dtype=torch.int64))
    requests.seed.copy_(torch.tensor([101, 102, 103], dtype=torch.int64))

    inputs = BatchInputs.allocate(3, 2, "cpu", capacity=3)
    inputs.row_slot_ids.copy_(torch.tensor([2, 0, 1], dtype=torch.int32))
    inputs.row_generations.fill_(5)
    inputs.live_rows.fill_(3)
    inputs.request_state_rows[:, 0].copy_(torch.tensor([1, 2, 3], dtype=torch.int64))
    inputs.page_tables.copy_(torch.arange(6, dtype=torch.int32).reshape(3, 2))
    # Row 0 (slot 2, state 3) is oversized; row 1 (slot 0, state 1) is valid; row 2 (slot 1, state 2) is zero.
    inputs.query_lengths.copy_(torch.tensor([2, 1, 0], dtype=torch.int32))

    pool = SimpleNamespace(
        memory_capacity=torch.tensor([4, 8], dtype=torch.int64),
        last_hidden=torch.full((4, 2), -5.0),
    )
    validator = PreparedBatch(
        inputs,
        requests,
        Metadata.allocate(3, 3, 2, "cpu"),
        mode="decode",
        shard=SimpleNamespace(world_size=1),
        pool=pool,
        verification_width=1,
        target_token_capacity=3,
        validate_query_lengths=True,
    )
    owner = SimpleNamespace(
        requests=requests,
        inputs=inputs,
        pool=pool,
        weights=SimpleNamespace(
            shard=SimpleNamespace(world_size=1),
            config=SimpleNamespace(text={"hidden_size": 2}),
        ),
        generation=torch.zeros(3, dtype=torch.int64),
        offset=torch.zeros(3, dtype=torch.int64),
    )

    history = torch.arange(4 * 3 * 2, dtype=torch.bfloat16).reshape(4, 3, 2)
    initial_history = history.clone()
    observed = []

    class Decoder:
        def __call__(self, metadata):
            observed.append(metadata)
            capacity = metadata.token_ids.numel()
            assert int(metadata.query_start_loc[-1].item()) <= capacity
            for row in range(metadata.lengths.numel()):
                length = int(metadata.lengths[row].item())
                start = int(metadata.query_start_loc[row].item())
                end = int(metadata.query_start_loc[row + 1].item())
                assert end - start == length
                if length > 0:
                    assert length == 1 and 0 <= start < capacity
                    slot = int(metadata.state_rows[row].item())
                    assert slot > 0
                    history[slot].fill_(float(metadata.token_ids[start].item()))
            return torch.zeros((3, 2)), torch.zeros((3, 16)), None, ()

    observed_limits = []

    class Target:
        layout = {"probabilities": ((3, 1, 16), torch.float32), "valid": ((3, 1), torch.bool)}

        def run(self, scratch, logits, *, candidates, token_limits=None):
            observed_limits.append(("target", token_limits.tolist()))
            scratch["probabilities"].fill_(1.0 / 16)
            scratch["valid"].fill_(True)

    class Verification:
        layout = {}

        def run(self, scratch, probabilities, target, valid, *, drafts, draft_valid, disjoint, token_limits=None):
            observed_limits.append(("verify", token_limits.tolist()))
            return SimpleNamespace(valid=torch.tensor([True, True, True]))

    def commit(logits, *, acceptance, inputs, token_limits=None):
        observed_limits.append(("commit", token_limits.tolist(), acceptance.valid.tolist()))
        return SimpleNamespace(emitted_count=torch.where(acceptance.valid, 1, 0).to(torch.int32))

    operation = object.__new__(PreparedParallelDraftRound)
    operation.owner, operation.batch, operation.width = owner, 3, 1
    operation.target_token_capacity = 3
    operation.generate_proposals = True
    operation.vocabulary_parallel = False
    operation.sparse_verification = False
    operation.proposal_block = None
    operation.full_proposal = None
    operation.validator = validator
    operation.validation = lambda values: values
    operation.draft = None
    operation.decoder = Decoder()
    operation.context = lambda auxiliary, counts, metadata: None
    operation.operations = Target(), (), Verification(), commit

    probabilities = torch.empty((3, 0, 16), dtype=torch.float32)
    proposal = operation.propose(probabilities=probabilities)
    assert requests.status.tolist() == [RUNNING, ERROR, ERROR]
    assert requests.error_code.tolist() == [0, 32, 32]
    assert proposal.active.tolist() == [False, True, False]
    assert proposal.limits.tolist() == [0, 1, 0]

    # Mutating raw query_lengths after validation must not alter the packed target metadata.
    inputs.query_lengths.copy_(torch.tensor([5, 1, 5], dtype=torch.int32))
    metadata, _, _ = operation.verify(probabilities=probabilities, proposal=proposal)
    assert len(observed) == 1 and observed[0] is metadata
    assert metadata.lengths.tolist() == [0, 1, 0]
    assert metadata.query_start_loc.tolist() == [0, 0, 1, 1]
    assert metadata.state_rows.tolist() == [0, 1, 0]
    assert metadata.token_ids.tolist() == [7, 0, 0]
    assert metadata.positions.tolist() == [11, -1, -1]
    assert metadata.live_counts.tolist() == [1, 3]
    # Invalid rows (state rows 3 and 2) keep their history untouched; valid row (state row 1) updates.
    assert torch.equal(history[3], initial_history[3])
    assert torch.equal(history[2], initial_history[2])
    assert torch.equal(history[1], torch.full((3, 2), 7.0, dtype=torch.bfloat16))

    # Direct verify() without proposal.limits still bounds submitted lengths before packing.
    inputs.query_lengths.copy_(torch.tensor([2, 1, 1], dtype=torch.int32))
    direct_proposal = DraftProposalState(
        torch.tensor([33, 11, 22], dtype=torch.int64),
        torch.tensor([True, True, True]),
        torch.tensor([[9], [7], [8]], dtype=torch.int64),
        torch.zeros((3, 0), dtype=torch.int64),
        torch.zeros((3, 0), dtype=torch.bool),
        torch.zeros(3, dtype=torch.int64),
        None,
    )
    direct_meta, _, _ = operation.verify(probabilities=probabilities, proposal=direct_proposal)
    assert direct_meta.lengths.tolist() == [0, 1, 1]
    assert direct_meta.query_start_loc.tolist() == [0, 0, 1, 2]
    assert direct_meta.state_rows.tolist() == [0, 1, 2]
    assert observed_limits == [
        ("target", [0, 1, 0]),
        ("verify", [0, 1, 0]),
        ("commit", [0, 1, 0], [False, True, False]),
        ("target", [0, 1, 1]),
        ("verify", [0, 1, 1]),
        ("commit", [0, 1, 1], [False, True, True]),
    ]


def test_verify_propagates_limits_and_active_to_real_commit_on_capacity_overflow_and_mutated_lengths():
    """Capacity overflow or mutated query_lengths never commit padding tokens or write reserved slot 0."""
    from hyperflare_recipes.components.paged_batch import BatchInputs
    from hyperflare_recipes.components.parallel_draft import DraftProposalState
    from hyperflare_recipes.components.speculation import (
        INVALID_SPECULATION,
        PreparedSpeculativeCommit,
        SpeculativeAcceptance,
    )
    from ignition.components.completion import CompletionOutputs, VECTOR_TOKENS_FIELD
    from ignition.components.sampling import DeviceRequestState, ERROR, RUNNING, RequestAdmission

    class NoLogprobs:
        def prepare(self):
            pass

        def functional(self, *, session=None, dynamic_inputs=False):
            return self

        def __call__(self):
            pass

        def run(self, logits, *, slots=None, generations=None, live_rows=None):
            pass

    batch, width, vocab, capacity = 4, 4, 16, 6

    def build_round(initial_query_lengths):
        requests = DeviceRequestState.allocate("cpu", vocab_size=vocab, capacity=batch)
        for slot in range(batch):
            requests.admit(
                slot,
                RequestAdmission(
                    generation=10 + slot, seed=100 + slot, max_new_tokens=16, top_k=0, eos_token_ids=()
                ),
                [1] * (5 + slot),
                consumed_tokens=5 + slot,
            )
            requests.pending_token[slot] = 3 + slot
            requests.generated_tokens[slot] = 1
        inputs = BatchInputs.allocate(batch, 2, "cpu", capacity=batch)
        inputs.row_slot_ids.copy_(torch.tensor([0, 1, 2, 3], dtype=torch.int32))
        inputs.row_generations.copy_(torch.tensor([10, 11, 12, 13], dtype=torch.int64))
        inputs.live_rows.fill_(3)
        inputs.request_state_rows[:, 0].copy_(torch.tensor([1, 2, 3, 4], dtype=torch.int64))
        inputs.page_tables.copy_(torch.arange(8, dtype=torch.int32).reshape(batch, 2))
        inputs.query_lengths.copy_(torch.tensor(initial_query_lengths, dtype=torch.int32))

        completion = CompletionOutputs.allocate((2, batch, VECTOR_TOKENS_FIELD + width), device="cpu")
        frame = torch.zeros(1, dtype=torch.int32)
        sequence = torch.tensor([1], dtype=torch.int64)
        template_acceptance = SpeculativeAcceptance.allocate(batch, width, "cpu")
        template_candidates = torch.zeros((batch, width), dtype=torch.int64)
        commit_op = PreparedSpeculativeCommit(
            requests,
            template_acceptance,
            template_candidates,
            inputs.row_slot_ids[:batch],
            inputs.row_generations[:batch],
            inputs.live_rows,
            completion,
            frame,
            sequence,
            logprobs=NoLogprobs(),
            draft_context_lag=0,
            token_limits=inputs.query_lengths[:batch],
        )
        commit_op.prepare()
        commit_op.functional()

        pool = SimpleNamespace(last_hidden=torch.full((5, 2), -7.0))
        seen = {"target_limits": None, "verify_limits": None, "commit_counts": None}

        class Decoder:
            def __call__(self, metadata):
                hidden = torch.arange(batch * width * 2, dtype=torch.float32).reshape(batch * width, 2) + 1.0
                return hidden, torch.zeros((batch * width, vocab), dtype=torch.float32), None, ("rec",)

            def commit(self, counts, records, metadata):
                seen["commit_counts"] = counts.tolist()

        class Target:
            layout = {"probabilities": ((batch, width, vocab), torch.float32), "valid": ((batch, width), torch.bool)}

            def run(self, scratch, logits, *, candidates, token_limits=None):
                seen["target_limits"] = None if token_limits is None else (token_limits.dtype, token_limits.tolist())
                scratch["probabilities"].fill_(1.0 / vocab)
                scratch["valid"].fill_(True)

        class Verification:
            layout = {}

            def run(self, scratch, probabilities, target, valid, *, drafts, draft_valid, disjoint, token_limits=None):
                seen["verify_limits"] = None if token_limits is None else (token_limits.dtype, token_limits.tolist())
                acc = SpeculativeAcceptance.allocate(batch, width, "cpu")
                # Populate valid-looking speculative outputs for rows 1 and 2 to prove verify() masks and bounds commit.
                acc.token_ids.copy_(torch.tensor([
                    [6, 7, 8, 9],
                    [7, 8, 9, 10],
                    [8, 9, 10, 11],
                    [9, 10, 11, 12],
                ], dtype=torch.int64))
                acc.proposed_count.copy_(torch.tensor([3, 3, 3, 3], dtype=torch.int32))
                acc.accepted_drafts.copy_(torch.tensor([2, 2, 2, 2], dtype=torch.int32))
                acc.offered_drafts.copy_(torch.tensor([3, 3, 3, 3], dtype=torch.int32))
                acc.valid.copy_(torch.tensor([False, True, True, True]))
                return acc

        operation = object.__new__(PreparedParallelDraftRound)
        operation.owner = SimpleNamespace(
            inputs=inputs,
            requests=requests,
            weights=SimpleNamespace(config=SimpleNamespace(text={"hidden_size": 2})),
            pool=pool,
        )
        operation.batch, operation.width, operation.target_token_capacity = batch, width, capacity
        operation.vocabulary_parallel = False
        operation.sparse_verification = False
        operation.proposal_block = None
        operation.decoder = Decoder()
        operation.context = lambda auxiliary, counts, metadata: None
        operation.operations = Target(), (), Verification(), commit_op
        return operation, requests, inputs, pool, seen

    # 1) Capacity overflow (proposal.limits=[0, 4, 4, 0] sums to 8 > 6) while raw query_lengths=[-10, 4, 4, 1].
    op, requests, inputs, pool, seen = build_round([-10, 4, 4, 1])
    requests.status[0] = ERROR
    requests.error_code[0] = 32
    candidates = torch.tensor([
        [3, 6, 7, 8],
        [4, 7, 8, 9],
        [5, 8, 9, 10],
        [6, 9, 10, 11],
    ], dtype=torch.int64)
    proposal = DraftProposalState(
        before=requests.consumed_tokens.clone(),
        active=torch.tensor([False, True, True, False]),
        candidates=candidates,
        drafts=candidates[:, 1:],
        valid=torch.ones((batch, width - 1), dtype=torch.bool),
        base_offset=torch.zeros(batch, dtype=torch.int64),
        metadata=None,
        limits=torch.tensor([0, 4, 4, 0], dtype=torch.int32),
    )
    metadata, acceptance, committed = op.verify(
        probabilities=torch.full((batch, width - 1, vocab), 1.0 / vocab),
        proposal=proposal,
    )
    assert metadata.lengths.tolist() == [0, 0, 0, 0]
    assert metadata.state_rows.tolist() == [0, 0, 0, 0]
    assert seen["target_limits"] == (torch.int32, [0, 0, 0, 0])
    assert seen["verify_limits"] == (torch.int32, [0, 0, 0, 0])
    assert acceptance.valid.tolist() == [False, False, False, False]
    assert committed.emitted_count.tolist() == [0, 0, 0, 0]
    assert seen["commit_counts"] == [0, 0, 0, 0]
    assert requests.status.tolist() == [ERROR, ERROR, ERROR, RUNNING]
    assert requests.error_code.tolist() == [32, INVALID_SPECULATION, INVALID_SPECULATION, 0]
    assert requests.consumed_tokens.tolist() == [5, 6, 7, 8]
    assert requests.generated_tokens.tolist() == [1, 1, 1, 1]
    assert requests.pending_token.tolist() == [3, 4, 5, 6]
    assert torch.equal(pool.last_hidden, torch.full((5, 2), -7.0))

    # 2) Valid proposal.limits=[0, 2, 1, 0] with mutated raw query_lengths=[4, 4, 4, 4] caps commit to proposal.limits.
    op2, requests2, _, pool2, seen2 = build_round([4, 4, 4, 4])
    requests2.status[0] = ERROR
    requests2.error_code[0] = 32
    proposal2 = DraftProposalState(
        before=requests2.consumed_tokens.clone(),
        active=torch.tensor([False, True, True, False]),
        candidates=candidates,
        drafts=candidates[:, 1:],
        valid=torch.ones((batch, width - 1), dtype=torch.bool),
        base_offset=torch.zeros(batch, dtype=torch.int64),
        metadata=None,
        limits=torch.tensor([0, 2, 1, 0], dtype=torch.int32),
    )
    metadata2, acceptance2, committed2 = op2.verify(
        probabilities=torch.full((batch, width - 1, vocab), 1.0 / vocab),
        proposal=proposal2,
    )
    assert metadata2.lengths.tolist() == [0, 2, 1, 0]
    assert seen2["target_limits"] == (torch.int32, [0, 2, 1, 0])
    assert seen2["verify_limits"] == (torch.int32, [0, 2, 1, 0])
    assert acceptance2.valid.tolist() == [False, True, True, False]
    assert committed2.emitted_count.tolist() == [0, 2, 1, 0]
    assert seen2["commit_counts"] == [0, 2, 1, 0]
    assert requests2.status.tolist() == [ERROR, RUNNING, RUNNING, RUNNING]
    assert requests2.consumed_tokens.tolist() == [5, 8, 8, 8]
    assert requests2.generated_tokens.tolist() == [1, 3, 2, 1]
    assert requests2.pending_token.tolist() == [3, 8, 8, 6]
    assert torch.equal(pool2.last_hidden[0], torch.full((2,), -7.0))
    assert torch.equal(pool2.last_hidden[1], torch.full((2,), -7.0))
    assert torch.equal(pool2.last_hidden[4], torch.full((2,), -7.0))


@pytest.mark.parametrize(
    "batch,width,target_token_capacity,expect_fused",
    [
        (1, 1, 1, True),
        (1, 4, 4, True),
        (3, 1, 3, True),
        (3, 4, 6, True),
        (3, 4, 12, True),
        (1, 17, 17, False),
    ],
)
def test_propose_sm103_fused_setup_gating(
    monkeypatch, batch, width, target_token_capacity, expect_fused
):
    """SM103 fused propose setup runs for single-rank b <= 64, capacity <= 64, and w <= 16 across width-1 and packed capacities."""
    import hyperflare_recipes.components.sm103_inkling2_seams_kernel as seams_module
    from hyperflare_recipes.components import paged_batch, token_state
    from hyperflare_recipes.components.paged_batch import BatchInputs, Metadata, PreparedBatch
    from ignition.components.sampling import DeviceRequestState, RUNNING

    class CpuTokenState:
        def __init__(self, state, tokens, cu, slots, epochs, live, *, buffers=None):
            self.state, self.slots, self.epochs, self.live = state, slots, epochs, live

        def prepare(self):
            return self

        def functional(self):
            return self

        def gather(self):
            rows = self.slots.numel()
            safe = self.slots.long().clamp(0, self.state.capacity - 1)
            valid = (torch.arange(rows) < self.live) & (self.slots >= 0) & (self.slots < self.state.capacity)
            valid &= (self.state.generation[safe] == self.epochs) & (self.state.status[safe] == RUNNING)
            pending = torch.where(valid, self.state.pending_token[safe], -1)
            positions = torch.where(valid, self.state.consumed_tokens[safe], 0)
            return pending, positions, None, valid.to(torch.int32)

    monkeypatch.setattr(paged_batch, "PreparedTokenState", CpuTokenState)
    monkeypatch.setattr(token_state, "PreparedTokenState", CpuTokenState)

    fused_calls = []

    class FakeSeams:
        def launch_fused_decode_propose_setup_pdl(self, *args):
            fused_calls.append(args)
            active, before, limits, states, candidates, drafts, valid, base_offset, seed, sampled = args[15:25]
            active.fill_(True)
            before.zero_()
            limits.copy_(args[3])
            states.copy_(torch.arange(1, batch + 1, dtype=torch.int64))
            candidates.zero_()
            drafts.zero_()
            valid.zero_()
            base_offset.zero_()
            seed.zero_()
            sampled.zero_()

    monkeypatch.setattr(seams_module, "loaded_if_ready", lambda device: FakeSeams())

    requests = DeviceRequestState.allocate("cpu", vocab_size=16, capacity=batch)
    requests.status.fill_(RUNNING)
    requests.pending_token.copy_(torch.arange(3, 3 + batch, dtype=torch.int64))
    inputs = BatchInputs.allocate(batch, 2, "cpu", capacity=batch)
    inputs.row_slot_ids.copy_(torch.arange(batch, dtype=torch.int32))
    inputs.live_rows.fill_(batch)
    expected_lengths = torch.full((batch,), min(width, target_token_capacity // batch), dtype=torch.int32)
    inputs.query_lengths.copy_(expected_lengths)
    inputs.request_state_rows[:, 0].copy_(torch.arange(1, batch + 1, dtype=torch.int64))
    inputs.page_tables.copy_(torch.arange(batch * 2, dtype=torch.int32).reshape(batch, 2))

    pool = SimpleNamespace(
        page_tokens=128,
        pages=8,
        state_rows=batch + 2,
        memory_capacity=torch.tensor([batch + 2, 8], dtype=torch.int64),
        last_hidden=torch.full((batch + 2, 2), -5.0),
    )
    validator = PreparedBatch(
        inputs,
        requests,
        Metadata.allocate(target_token_capacity, batch, 2, "cpu"),
        mode="decode",
        shard=SimpleNamespace(world_size=1),
        pool=pool,
        verification_width=width,
        target_token_capacity=target_token_capacity,
        validate_query_lengths=True,
    )
    validator_calls = []
    real_validate = validator.validate

    def tracked_validate():
        validator_calls.append("validate")
        return real_validate()

    validator.validate = tracked_validate
    owner = SimpleNamespace(
        requests=requests,
        inputs=inputs,
        pool=pool,
        weights=SimpleNamespace(
            shard=SimpleNamespace(world_size=1),
            config=SimpleNamespace(draft=SimpleNamespace(noise_token=0)),
        ),
        generation=torch.zeros(batch, dtype=torch.int64),
        offset=torch.zeros(batch, dtype=torch.int64),
    )

    operation = object.__new__(PreparedParallelDraftRound)
    operation.owner, operation.batch, operation.width = owner, batch, width
    operation.target_token_capacity = target_token_capacity
    operation.generate_proposals = True
    operation.vocabulary_parallel = False
    operation.sparse_verification = False
    operation.proposal_block = None
    operation.full_proposal = None
    operation.operations = None, (), None, None
    operation.validator = validator
    operation.validation = lambda values: values
    operation.draft = None

    proposal = operation.propose(probabilities=torch.empty((batch, width - 1, 16), dtype=torch.float32))
    assert (len(fused_calls) == 1) is expect_fused
    assert (len(validator_calls) == 0) is expect_fused
    assert proposal.limits.tolist() == expected_lengths.tolist()
    if expect_fused:
        assert fused_calls[0][3].tolist() == expected_lengths.tolist()
        assert fused_calls[0][28] == target_token_capacity


@pytest.mark.parametrize(
    "batch,width,target_token_capacity,submitted_lengths,expected_active,expected_limits,expected_errors",
    [
        (3, 4, 12, [5, 4, 4], [False, True, True], [0, 4, 4], [32, 0, 0]),
        (3, 4, 6, [5, 3, 3], [False, True, True], [0, 3, 3], [32, 0, 0]),
        (3, 4, 6, [-1, 3, 3], [False, True, True], [0, 3, 3], [32, 0, 0]),
        (3, 1, 3, [2, 1, 0], [False, True, False], [0, 1, 0], [32, 0, 32]),
    ],
)
def test_propose_fallback_isolates_invalid_sibling_lengths(
    monkeypatch,
    batch,
    width,
    target_token_capacity,
    submitted_lengths,
    expected_active,
    expected_limits,
    expected_errors,
):
    """Fallback propose() validation marks individually length-invalid rows ERROR(32) without poisoning valid siblings."""
    import hyperflare_recipes.components.sm103_inkling2_seams_kernel as seams_module
    from hyperflare_recipes.components import paged_batch, token_state
    from hyperflare_recipes.components.paged_batch import BatchInputs, Metadata, PreparedBatch
    from ignition.components.sampling import DeviceRequestState, ERROR, RUNNING

    class CpuTokenState:
        def __init__(self, state, tokens, cu, slots, epochs, live, *, buffers=None):
            self.state, self.slots, self.epochs, self.live = state, slots, epochs, live

        def prepare(self):
            return self

        def functional(self):
            return self

        def gather(self):
            rows = self.slots.numel()
            safe = self.slots.long().clamp(0, self.state.capacity - 1)
            valid = (torch.arange(rows) < self.live) & (self.slots >= 0) & (self.slots < self.state.capacity)
            valid &= (self.state.generation[safe] == self.epochs) & (self.state.status[safe] == RUNNING)
            pending = torch.where(valid, self.state.pending_token[safe], -1)
            positions = torch.where(valid, self.state.consumed_tokens[safe], 0)
            return pending, positions, None, valid.to(torch.int32)

    monkeypatch.setattr(paged_batch, "PreparedTokenState", CpuTokenState)
    monkeypatch.setattr(token_state, "PreparedTokenState", CpuTokenState)
    monkeypatch.setattr(seams_module, "loaded_if_ready", lambda device: None)

    requests = DeviceRequestState.allocate("cpu", vocab_size=16, capacity=batch)
    requests.status.fill_(RUNNING)
    requests.pending_token.copy_(torch.arange(3, 3 + batch, dtype=torch.int64))
    inputs = BatchInputs.allocate(batch, 2, "cpu", capacity=batch)
    inputs.row_slot_ids.copy_(torch.arange(batch, dtype=torch.int32))
    inputs.live_rows.fill_(batch)
    inputs.query_lengths.copy_(torch.tensor(submitted_lengths, dtype=torch.int32))
    inputs.request_state_rows[:, 0].copy_(torch.arange(1, batch + 1, dtype=torch.int64))
    inputs.page_tables.copy_(torch.arange(batch * 2, dtype=torch.int32).reshape(batch, 2))

    pool = SimpleNamespace(
        page_tokens=128,
        pages=8,
        state_rows=batch + 2,
        memory_capacity=torch.tensor([batch + 2, 8], dtype=torch.int64),
        last_hidden=torch.full((batch + 2, 2), -5.0),
    )
    validator = PreparedBatch(
        inputs,
        requests,
        Metadata.allocate(target_token_capacity, batch, 2, "cpu"),
        mode="decode",
        shard=SimpleNamespace(world_size=1),
        pool=pool,
        verification_width=width,
        target_token_capacity=target_token_capacity,
        validate_query_lengths=True,
    )
    owner = SimpleNamespace(
        requests=requests,
        inputs=inputs,
        pool=pool,
        weights=SimpleNamespace(
            shard=SimpleNamespace(world_size=1),
            config=SimpleNamespace(draft=SimpleNamespace(noise_token=0)),
        ),
        generation=torch.zeros(batch, dtype=torch.int64),
        offset=torch.zeros(batch, dtype=torch.int64),
    )

    operation = object.__new__(PreparedParallelDraftRound)
    operation.owner, operation.batch, operation.width = owner, batch, width
    operation.target_token_capacity = target_token_capacity
    operation.generate_proposals = True
    operation.vocabulary_parallel = False
    operation.sparse_verification = False
    operation.proposal_block = None
    operation.full_proposal = None
    operation.operations = None, (), None, None
    operation.validator = validator
    operation.validation = lambda values: values
    operation.draft = None

    proposal = operation.propose(probabilities=torch.empty((batch, width - 1, 16), dtype=torch.float32))
    expected_status = [RUNNING if ok else ERROR for ok in expected_active]
    assert requests.status.tolist() == expected_status
    assert requests.error_code.tolist() == expected_errors
    assert proposal.active.tolist() == expected_active
    assert proposal.limits.tolist() == expected_limits


def test_verify_skips_redundant_capacity_sum_when_full_capacity(monkeypatch):
    """Full-capacity verify() skips the batch-wide limits.sum() reduction while still bounding per-row limits."""
    from hyperflare_recipes.components.paged_batch import BatchInputs
    from hyperflare_recipes.components.parallel_draft import DraftProposalState
    from ignition.components.sampling import DeviceRequestState, RUNNING

    batch, width, vocab = 3, 4, 16
    requests = DeviceRequestState.allocate("cpu", vocab_size=vocab, capacity=batch)
    requests.status.fill_(RUNNING)
    inputs = BatchInputs.allocate(batch, 2, "cpu", capacity=batch)
    inputs.row_slot_ids.copy_(torch.arange(batch, dtype=torch.int32))
    inputs.live_rows.fill_(batch)
    inputs.request_state_rows[:, 0].copy_(torch.arange(1, batch + 1, dtype=torch.int64))
    inputs.page_tables.copy_(torch.arange(batch * 2, dtype=torch.int32).reshape(batch, 2))
    pool = SimpleNamespace(
        page_tokens=128,
        pages=8,
        state_rows=batch + 2,
        last_hidden=torch.full((batch + 2, 2), -7.0),
    )

    class Decoder:
        def __call__(self, metadata):
            return (
                torch.zeros((batch * width, 2)),
                torch.zeros((batch * width, vocab)),
                None,
                (),
            )

        def commit(self, counts, records, metadata):
            pass

    class Target:
        layout = {"probabilities": ((batch, width, vocab), torch.float32), "valid": ((batch, width), torch.bool)}

        def run(self, scratch, logits, *, candidates, token_limits):
            scratch["probabilities"].fill_(1.0 / vocab)
            scratch["valid"].fill_(True)

    class Verification:
        layout = {}

        def run(self, scratch, draft_probs, target_probs, target_valid, *, disjoint, drafts, draft_valid, token_limits):
            return SimpleNamespace(
                valid=torch.ones(batch, dtype=torch.bool),
                offered_drafts=torch.full((batch,), width - 1, dtype=torch.int32),
            )

    def commit_op(logits, *, acceptance, inputs, token_limits):
        return SimpleNamespace(emitted_count=torch.ones(batch, dtype=torch.int32))

    operation = object.__new__(PreparedParallelDraftRound)
    operation.owner = SimpleNamespace(
        inputs=inputs,
        requests=requests,
        weights=SimpleNamespace(config=SimpleNamespace(text={"hidden_size": 2})),
        pool=pool,
    )
    operation.batch, operation.width, operation.target_token_capacity = batch, width, batch * width
    operation.vocabulary_parallel = False
    operation.sparse_verification = False
    operation.proposal_block = None
    operation.decoder = Decoder()
    operation.context = lambda auxiliary, counts, metadata: None
    operation.operations = Target(), (), Verification(), commit_op

    sum_calls = []
    orig_sum = torch.Tensor.sum

    def spy_sum(self, *args, **kwargs):
        if self.shape == (batch,) and self.dtype in (torch.int32, torch.int64):
            sum_calls.append(self.tolist())
        return orig_sum(self, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "sum", spy_sum)

    candidates = torch.ones((batch, width), dtype=torch.int64)
    proposal = DraftProposalState(
        before=torch.zeros(batch, dtype=torch.int64),
        active=torch.tensor([True, True, True]),
        candidates=candidates,
        drafts=candidates[:, 1:],
        valid=torch.ones((batch, width - 1), dtype=torch.bool),
        base_offset=torch.zeros(batch, dtype=torch.int64),
        metadata=None,
        limits=torch.tensor([5, 4, 2], dtype=torch.int32),
    )
    metadata, _, _ = operation.verify(
        probabilities=torch.full((batch, width - 1, vocab), 1.0 / vocab),
        proposal=proposal,
    )
    assert sum_calls == []
    assert metadata.lengths.tolist() == [0, 4, 2]
