# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CPU storage-disjointness contracts for wrap_triton launches in speculation and parallel_draft."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from ignition.components.sampling import DeviceRequestState, RequestAdmission
from hyperflare_recipes.components.parallel_draft import (
    DraftProposalState,
    PreparedParallelDraftRound,
    _draft_propose_prologue_kernel,
)
from hyperflare_recipes.components.speculation import (
    PreparedSpeculativeStateCommit,
    SpeculativeAcceptance,
    _fused_speculative_commit_kernel,
)
from hyperflare_recipes.components.vocabulary_logprobs import _verify_valid_and_logprobs_gate_kernel


class _GridCapture:
    def __init__(self, kernel, launches):
        self._kernel = kernel
        self._launches = launches

    def __getitem__(self, grid):
        def _launch(*args, **kwargs):
            self._launches.append((self._kernel, grid, args, kwargs))

        return _launch


def _storage_span(tensor: torch.Tensor) -> tuple[int, int]:
    storage = tensor.untyped_storage()
    start = storage.data_ptr() + tensor.storage_offset() * tensor.element_size()
    if tensor.numel() == 0:
        return start, start
    # Span across positive strides (all arguments passed to these kernels are contiguous/strided positive).
    span = sum((dim - 1) * stride for dim, stride in zip(tensor.shape, tensor.stride(), strict=True))
    end = start + (span + 1) * tensor.element_size()
    return start, end


def _assert_mutated_args_disjoint(kernel, args, mutated_names: frozenset[str]):
    arg_names = list(kernel.arg_names)
    assert mutated_names.issubset(arg_names), f"missing mutated names in {kernel.__name__}: {mutated_names - set(arg_names)}"
    tensor_args = [
        (arg_names[idx], val)
        for idx, val in enumerate(args)
        if idx < len(arg_names) and isinstance(val, torch.Tensor)
    ]
    spans = [(name, _storage_span(t)) for name, t in tensor_args]
    for i, (name_i, (s_i, e_i)) in enumerate(spans):
        if name_i not in mutated_names:
            continue
        for j, (name_j, (s_j, e_j)) in enumerate(spans):
            if i == j:
                continue
            overlaps = s_i < e_j and s_j < e_i
            assert not overlaps, (
                f"{kernel.__name__}: mutated operand {name_i!r} [{s_i:#x}, {e_i:#x}) "
                f"overlaps operand {name_j!r} [{s_j:#x}, {e_j:#x})"
            )


@pytest.mark.parametrize("stage_pool", [False, True])
def test_fused_speculative_commit_wrap_triton_has_no_aliased_mutated_operands(monkeypatch, stage_pool):
    launches = []
    monkeypatch.setattr(torch.library, "wrap_triton", lambda fn: _GridCapture(fn, launches))

    batch, capacity, width, vocab = 2, 4, 4, 32
    state = DeviceRequestState.allocate("cpu", vocab_size=vocab, capacity=capacity)
    for slot in range(capacity):
        state.admit(slot, RequestAdmission(10 + slot, 100 + slot, max_new_tokens=8), [1, 2], consumed_tokens=2)
    slots = torch.tensor([0, 1], dtype=torch.int32)
    generations = torch.tensor([10, 11], dtype=torch.int64)
    live_rows = torch.tensor([2], dtype=torch.int32)
    inputs = torch.zeros((batch, width), dtype=torch.int64)
    acceptance = SpeculativeAcceptance(
        token_ids=torch.zeros((batch, width), dtype=torch.int64),
        proposed_count=torch.ones((batch,), dtype=torch.int32),
        accepted_drafts=torch.zeros((batch,), dtype=torch.int32),
        offered_drafts=torch.zeros((batch,), dtype=torch.int32),
        valid=torch.ones((batch,), dtype=torch.bool),
        rng_increment=torch.zeros((batch,), dtype=torch.int64),
        survival=torch.zeros((batch, width - 1), dtype=torch.float32),
    )
    commit = PreparedSpeculativeStateCommit(
        state,
        acceptance,
        inputs,
        slots,
        generations,
        live_rows,
        completion=None,
        frame_index=None,
        submission_sequence=None,
        logprobs=None,
    )
    commit.functional()
    monkeypatch.setattr(commit, "_can_fuse_triton", lambda *a, **kw: True)
    if stage_pool:
        monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
        commit._pool_backed_state = True

    commit(
        slots=slots,
        generations=generations,
        live_rows=live_rows,
        inputs=inputs,
        acceptance=acceptance,
    )

    commit_launches = [entry for entry in launches if entry[0] is _fused_speculative_commit_kernel]
    assert len(commit_launches) == 1
    kernel, _grid, args, kwargs = commit_launches[0]
    assert kwargs["HAS_HISTORY"] is False
    assert kwargs["HAS_RNG"] is False
    assert kwargs["HAS_RECORDS"] is False
    assert kwargs["HAS_SURVIVAL"] is False
    assert kwargs["STAGE_POOL_STATE"] is stage_pool
    mutated = frozenset({
        "RStatus",
        "RError",
        "RConsumed",
        "RGenerated",
        "RPending",
        "RRngCounter",
        "RHistogram",
        "History",
        "RngGen",
        "RngOff",
        "Records",
        "Survival",
        "OutEmittedIds",
        "OutCommittedInputIds",
        "OutEmittedCount",
        "OutAcceptedCount",
        "OutAcceptedDrafts",
        "OutCommitColumn",
        "OutConsumedBefore",
        "OutGeneratedBefore",
        "OutHistoryBefore",
        "OutConsumedAfter",
        "OutHistoryAfter",
    })
    _assert_mutated_args_disjoint(kernel, args, mutated)


def test_parallel_draft_propose_prologue_wrap_triton_has_no_aliased_mutated_operands(monkeypatch):
    launches = []
    monkeypatch.setattr(torch.library, "wrap_triton", lambda fn: _GridCapture(fn, launches))

    fake_cuda = torch.device("cuda", 0)
    orig_empty = torch.empty
    orig_zeros = torch.zeros

    def _cpu_empty(*args, **kwargs):
        if kwargs.get("device") == fake_cuda:
            kwargs["device"] = "cpu"
        return orig_empty(*args, **kwargs)

    def _cpu_zeros(*args, **kwargs):
        if kwargs.get("device") == fake_cuda:
            kwargs["device"] = "cpu"
        return orig_zeros(*args, **kwargs)

    monkeypatch.setattr(torch, "empty", _cpu_empty)
    monkeypatch.setattr(torch, "zeros", _cpu_zeros)
    monkeypatch.setattr("hyperflare_recipes.components.sm103_inkling2_seams_kernel.loaded_if_ready", lambda _dev: None)

    requests = SimpleNamespace(
        capacity=3,
        vocab_size=8,
        histogram=SimpleNamespace(device=fake_cuda),
        consumed_tokens=torch.tensor([3, 7, 9], dtype=torch.int64),
        pending_token=torch.tensor([1, 2, 3], dtype=torch.int64),
        generation=torch.tensor([4, 5, 6], dtype=torch.int64),
        seed=torch.tensor([101, 102, 103], dtype=torch.int64),
    )
    inputs = SimpleNamespace(
        row_slot_ids=torch.tensor([2, 0], dtype=torch.int32),
        query_lengths=torch.tensor([3, 1], dtype=torch.int32),
        request_state_rows=torch.tensor([[1], [2], [3]], dtype=torch.int64),
        page_tables=torch.tensor([[0], [1], [2]], dtype=torch.int32),
        live_rows=torch.tensor([2], dtype=torch.int32),
    )
    owner = SimpleNamespace(
        requests=requests,
        inputs=inputs,
        block_size=3,
        logit_offset=1,
        weights=SimpleNamespace(config=SimpleNamespace(draft=SimpleNamespace(noise_token=7))),
        generation=torch.tensor([4, 5, 0], dtype=torch.int64),
        offset=torch.tensor([40, 50, 60], dtype=torch.int64),
    )
    operation = object.__new__(PreparedParallelDraftRound)
    operation.owner, operation.batch, operation.width = owner, 2, 3
    operation.local_metadata, operation.generate_proposals = True, True
    operation.fuse_decode_prologue = True
    operation.vocabulary_parallel = False
    operation.operations = None, (), None, None
    operation.validator = SimpleNamespace(
        validate=lambda: (torch.zeros(1, 8), torch.tensor([True, False, True])),
        begin=lambda totals, present: SimpleNamespace(lengths=torch.tensor([1, 0], dtype=torch.int32)),
    )
    operation.validation = lambda values: values
    operation.draft = None
    operation.shortlisted_selector = operation.selector = operation.markov = None
    operation.full_proposal = operation.proposal_block = None
    operation.sampling_scratch = {}
    for name in (
        "metadata", "draft_metadata", "draft_inputs", "markov_token", "before", "active",
        "candidates", "drafts", "valid", "seed", "offset", "base_offset", "sampled", "logits", "probabilities",
    ):
        setattr(operation, name, None)

    operation.propose(allowed=None, advance_rng=False, probabilities=torch.empty(2, 2, 8))

    prologue_launches = [entry for entry in launches if entry[0] is _draft_propose_prologue_kernel]
    assert len(prologue_launches) == 1
    kernel, _grid, args, kwargs = prologue_launches[0]
    assert kwargs["HAS_ALLOWED"] is False
    assert kwargs["HAS_DRAFT"] is False
    mutated = frozenset({
        "ActiveOut",
        "SafeOut",
        "BeforeOut",
        "LimitsOut",
        "StatesOut",
        "CandidatesOut",
        "BaseOffsetOut",
        "SeedOut",
        "DraftInputsOut",
        "DraftLengthsOut",
        "MarkovTokenOut",
    })
    _assert_mutated_args_disjoint(kernel, args, mutated)


def test_parallel_draft_verify_logprobs_gate_wrap_triton_has_no_aliased_mutated_operands(monkeypatch):
    launches = []
    monkeypatch.setattr(torch.library, "wrap_triton", lambda fn: _GridCapture(fn, launches))
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda _self: True))

    b, w, cap, vocab = 2, 3, 4, 8
    proposal = DraftProposalState(
        before=torch.tensor([3, 7], dtype=torch.int64),
        active=torch.tensor([True, False], dtype=torch.bool),
        candidates=torch.zeros((b, w), dtype=torch.int64),
        drafts=torch.zeros((b, w - 1), dtype=torch.int64),
        valid=torch.ones((b, w - 1), dtype=torch.bool),
        base_offset=torch.zeros((b,), dtype=torch.int64),
        metadata=None,
    )
    inputs = SimpleNamespace(
        row_slot_ids=torch.tensor([0, 1], dtype=torch.int32),
        row_generations=torch.tensor([1, 2], dtype=torch.int64),
        query_lengths=torch.tensor([w, w], dtype=torch.int32),
        request_state_rows=torch.arange(cap, dtype=torch.int64).view(cap, 1),
        page_tables=torch.zeros((cap, 2), dtype=torch.int32),
        live_rows=torch.tensor([2], dtype=torch.int32),
    )
    owner = SimpleNamespace(
        requests=SimpleNamespace(capacity=cap, vocab_size=vocab, generation=torch.arange(cap, dtype=torch.int64)),
        inputs=inputs,
        pool=SimpleNamespace(last_hidden=torch.zeros((cap, 4))),
        completion=SimpleNamespace(
            requested=torch.ones((cap,), dtype=torch.bool),
            records=torch.zeros((1, cap), dtype=torch.int64),
        ),
        weights=SimpleNamespace(config=SimpleNamespace(text={"hidden_size": 4})),
        generation=torch.zeros((cap,), dtype=torch.int64),
        offset=torch.zeros((cap,), dtype=torch.int64),
    )

    acceptance = SimpleNamespace(
        valid=torch.tensor([True, True], dtype=torch.bool),
        token_ids=torch.zeros((b, w), dtype=torch.int64),
        proposed_count=torch.ones((b,), dtype=torch.int32),
        accepted_drafts=torch.zeros((b,), dtype=torch.int32),
        offered_drafts=torch.zeros((b,), dtype=torch.int32),
        rng_increment=torch.zeros((b,), dtype=torch.int64),
        survival=torch.zeros((b, w - 1), dtype=torch.float32),
    )
    armed = []
    logprobs = SimpleNamespace(
        can_overlap=lambda: True,
        arm_overlap=lambda gate: armed.append(gate),
        join_overlap=lambda *a, **kw: None,
    )

    class _Commit:
        def __init__(self):
            self.logprobs = logprobs

        def __call__(self, logits, **kw):
            return SimpleNamespace(emitted_count=torch.ones((b,), dtype=torch.int32))

    class _Decoder:
        def __call__(self, metadata):
            return torch.zeros((b * w, 4)), torch.zeros((b * w, vocab)), torch.zeros((b, 4)), {}

        def commit(self, counts, records, metadata):
            pass

    target_op = SimpleNamespace(
        layout={"probabilities": ((b, w, vocab), torch.float32), "valid": ((b, w), torch.bool)},
        run=lambda scratch, logits, **kw: (scratch["probabilities"].zero_(), scratch["valid"].fill_(True))[0],
    )
    verify_op = SimpleNamespace(
        layout={},
        run=lambda scratch, *a, **kw: acceptance,
    )

    operation = object.__new__(PreparedParallelDraftRound)
    operation.owner, operation.batch, operation.width = owner, b, w
    operation.target_token_capacity = b * w
    operation.rows = None
    operation.local_metadata, operation.vocabulary_parallel = True, False
    operation.operations = (target_op, (), verify_op, _Commit())
    operation.decoder = _Decoder()
    operation.context = lambda *a, **kw: None
    operation.sampling_scratch = {}
    operation._logprob_runtime_disjoint = True
    for name in ("metadata", "target_metadata", "logits", "hidden", "probabilities", "committed"):
        setattr(operation, name, None)

    operation.verify(proposal_valid=None, probabilities=torch.zeros((b, w - 1, vocab)), proposal=proposal)

    gate_launches = [entry for entry in launches if entry[0] is _verify_valid_and_logprobs_gate_kernel]
    assert len(gate_launches) == 1
    assert len(armed) == 1
    kernel, _grid, args, kwargs = gate_launches[0]
    assert kwargs["HAS_PROPOSAL_VALID"] is True
    assert torch.equal(args[1], torch.tensor([w, 0], dtype=torch.int32))
    _assert_mutated_args_disjoint(kernel, args, frozenset({"AcceptanceValid", "Gate"}))
