# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CUDA torch.compile(fullgraph=True) and CUDAGraph parity tests for speculation/parallel_draft wrap_triton aliasing."""

from __future__ import annotations

import os
from types import SimpleNamespace

import pytest
import torch

from ignition.components.sampling import DeviceRequestState, RequestAdmission
from ignition.preparation.compilation import compile_forward
from hyperflare_recipes.components.parallel_draft import PreparedParallelDraftRound
from hyperflare_recipes.components.speculation import (
    PreparedSpeculativeStateCommit,
    SpeculativeAcceptance,
)

pytestmark = pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1" or not torch.cuda.is_available(),
    reason="requires an explicitly assigned CUDA device and FLARE_RUN_CUDA_TESTS=1",
)


@pytest.fixture(autouse=True)
def _force_triton_speculation_path(monkeypatch):
    # Ensure SM103 hosts exercise the Triton wrap_triton path rather than the SM103 seams extension.
    monkeypatch.setattr(
        "hyperflare_recipes.components.sm103_inkling2_seams_kernel.loaded_if_ready",
        lambda _dev: None,
    )


def _build_commit_state(device: torch.device, *, batch: int = 2, capacity: int = 4, width: int = 4, vocab: int = 32):
    state = DeviceRequestState.allocate(device, vocab_size=vocab, capacity=capacity)
    for slot in range(capacity):
        state.admit(slot, RequestAdmission(10 + slot, 100 + slot, max_new_tokens=16), [1, 2], consumed_tokens=2)
        state.consumed_tokens[slot] = 4 + slot
        state.generated_tokens[slot] = 1
        state.pending_token[slot] = 3 + slot
        state.rng_counter[slot] = 7 + slot
    slots = torch.tensor([0, 2], dtype=torch.int32, device=device)
    generations = torch.tensor([10, 12], dtype=torch.int64, device=device)
    live_rows = torch.tensor([2], dtype=torch.int32, device=device)
    inputs = torch.tensor([[3, 8, 9, 10], [5, 11, 12, 13]], dtype=torch.int64, device=device)
    acceptance = SpeculativeAcceptance(
        token_ids=torch.tensor([[8, 9, 14, 15], [11, 18, 19, 20]], dtype=torch.int64, device=device),
        proposed_count=torch.tensor([3, 2], dtype=torch.int32, device=device),
        accepted_drafts=torch.tensor([2, 1], dtype=torch.int32, device=device),
        offered_drafts=torch.tensor([3, 3], dtype=torch.int32, device=device),
        valid=torch.tensor([True, True], dtype=torch.bool, device=device),
        rng_increment=torch.tensor([0, 0], dtype=torch.int64, device=device),
        survival=torch.tensor([[1.0, 1.0, 0.0], [1.0, 0.0, 0.0]], dtype=torch.float32, device=device),
    )
    return state, slots, generations, live_rows, inputs, acceptance


@pytest.mark.parametrize("stage_pool", [False, True])
@torch.no_grad()
def test_fused_speculative_commit_disabled_optionals_compiled_and_cudagraph_parity_cuda(stage_pool):
    device = torch.device("cuda", 0)
    batch, capacity, width, vocab = 2, 4, 4, 32

    def make_runner():
        state, slots, generations, live_rows, inputs, acceptance = _build_commit_state(
            device, batch=batch, capacity=capacity, width=width, vocab=vocab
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
        if stage_pool:
            commit._pool_backed_state = True
        return state, commit, slots, generations, live_rows, inputs, acceptance

    # Eager reference (all optional mutated operands disabled: history=rng=records=survival=None).
    ref_state, ref_commit, ref_slots, ref_gens, ref_live, ref_in, ref_acc = make_runner()
    ref_out = ref_commit(
        slots=ref_slots, generations=ref_gens, live_rows=ref_live, inputs=ref_in, acceptance=ref_acc
    )
    torch.cuda.synchronize()
    assert ref_out.emitted_count.tolist() == [3, 2]

    # torch.compile(fullgraph=True) parity.
    c_state, c_commit, c_slots, c_gens, c_live, c_in, c_acc = make_runner()

    @torch.compile(fullgraph=True)
    def compiled_step(slots, gens, live, inps, tok, prop, acc_d, off_d, valid, rng_inc, surv):
        acc = SpeculativeAcceptance(tok, prop, acc_d, off_d, valid, rng_inc, surv)
        out = c_commit(slots=slots, generations=gens, live_rows=live, inputs=inps, acceptance=acc)
        return out.emitted_ids, out.emitted_count, out.consumed_before

    c_emitted, c_count, c_before = compiled_step(
        c_slots, c_gens, c_live, c_in,
        c_acc.token_ids, c_acc.proposed_count, c_acc.accepted_drafts,
        c_acc.offered_drafts, c_acc.valid, c_acc.rng_increment, c_acc.survival,
    )
    torch.cuda.synchronize()
    assert torch.equal(c_emitted, ref_out.emitted_ids)
    assert torch.equal(c_count, ref_out.emitted_count)
    assert torch.equal(c_before, ref_out.consumed_before)
    assert torch.equal(c_state.consumed_tokens, ref_state.consumed_tokens)
    assert torch.equal(c_state.generated_tokens, ref_state.generated_tokens)
    assert torch.equal(c_state.pending_token, ref_state.pending_token)
    assert torch.equal(c_state.status, ref_state.status)

    # compile_forward + CUDAGraph replay parity.
    g_state, g_commit, g_slots, g_gens, g_live, g_in, g_acc = make_runner()
    saved_consumed = g_state.consumed_tokens.clone()
    saved_generated = g_state.generated_tokens.clone()
    saved_pending = g_state.pending_token.clone()
    saved_status = g_state.status.clone()
    saved_error = g_state.error_code.clone()
    saved_rng = g_state.rng_counter.clone()
    out_emitted = torch.full_like(ref_out.emitted_ids, -99)
    out_count = torch.full_like(ref_out.emitted_count, -99)

    def reset_state():
        g_state.consumed_tokens.copy_(saved_consumed)
        g_state.generated_tokens.copy_(saved_generated)
        g_state.pending_token.copy_(saved_pending)
        g_state.status.copy_(saved_status)
        g_state.error_code.copy_(saved_error)
        g_state.rng_counter.copy_(saved_rng)
        out_emitted.fill_(-99)
        out_count.fill_(-99)

    def step():
        out = g_commit(
            slots=g_slots, generations=g_gens, live_rows=g_live, inputs=g_in, acceptance=g_acc
        )
        out_emitted.copy_(out.emitted_ids)
        out_count.copy_(out.emitted_count)
        return out_emitted

    compiled = compile_forward(step)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        compiled()
    stream.synchronize()
    reset_state()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        compiled()
    reset_state()
    graph.replay()
    torch.cuda.synchronize()
    try:
        assert torch.equal(out_emitted, ref_out.emitted_ids)
        assert torch.equal(out_count, ref_out.emitted_count)
        assert torch.equal(g_state.consumed_tokens, ref_state.consumed_tokens)
        assert torch.equal(g_state.pending_token, ref_state.pending_token)
    finally:
        graph.reset()


@torch.no_grad()
def test_parallel_draft_propose_prologue_disabled_optionals_compiled_and_cudagraph_parity_cuda():
    device = torch.device("cuda", 0)
    b, w, cap = 2, 3, 4

    def make_op():
        requests = SimpleNamespace(
            capacity=cap,
            vocab_size=8,
            histogram=torch.zeros(cap, 8, dtype=torch.int32, device=device),
            consumed_tokens=torch.tensor([3, 7, 9, 11], dtype=torch.int64, device=device),
            pending_token=torch.tensor([1, 2, 3, 4], dtype=torch.int64, device=device),
            generation=torch.tensor([4, 5, 6, 7], dtype=torch.int64, device=device),
            seed=torch.tensor([101, 102, 103, 104], dtype=torch.int64, device=device),
        )
        inputs = SimpleNamespace(
            row_slot_ids=torch.tensor([2, 0], dtype=torch.int32, device=device),
            query_lengths=torch.tensor([3, 1], dtype=torch.int32, device=device),
            request_state_rows=torch.tensor([[1], [2], [3], [4]], dtype=torch.int64, device=device),
            page_tables=torch.tensor([[0], [1], [2], [3]], dtype=torch.int32, device=device),
            live_rows=torch.tensor([2], dtype=torch.int32, device=device),
        )
        owner = SimpleNamespace(
            requests=requests,
            inputs=inputs,
            block_size=3,
            logit_offset=1,
            weights=SimpleNamespace(config=SimpleNamespace(draft=SimpleNamespace(noise_token=7))),
            generation=torch.tensor([4, 5, 0, 7], dtype=torch.int64, device=device),
            offset=torch.tensor([40, 50, 60, 70], dtype=torch.int64, device=device),
        )
        op = object.__new__(PreparedParallelDraftRound)
        op.owner, op.batch, op.width = owner, b, w
        op.local_metadata, op.generate_proposals = True, True
        op.fuse_decode_prologue = True
        op.vocabulary_parallel = False
        op.operations = None, (), None, None
        validated_stub = SimpleNamespace(lengths=torch.tensor([1, 0], dtype=torch.int32, device=device))
        validate_totals = torch.zeros(1, 8, device=device)
        validate_present = torch.tensor([True, False, True], device=device)
        op.validator = SimpleNamespace(
            validate=lambda: (validate_totals, validate_present),
            begin=lambda totals, present: validated_stub,
        )
        op.validation = lambda values: values
        op.draft = None
        op.shortlisted_selector = op.selector = op.markov = None
        op.full_proposal = op.proposal_block = None
        op.sampling_scratch = {}
        for name in (
            "metadata", "draft_metadata", "draft_inputs", "markov_token", "before", "active",
            "candidates", "drafts", "valid", "seed", "offset", "base_offset", "sampled", "logits", "probabilities",
        ):
            setattr(op, name, None)
        return op

    probs = torch.zeros((b, w - 1, 8), dtype=torch.float32, device=device)
    ref_op = make_op()
    ref_state = ref_op.propose(allowed=None, advance_rng=False, probabilities=probs)
    torch.cuda.synchronize()

    c_op = make_op()

    @torch.compile(fullgraph=True)
    def run_propose(p):
        st = c_op.propose(allowed=None, advance_rng=False, probabilities=p)
        return st.active, st.before, st.candidates, st.base_offset

    c_active, c_before, c_cands, c_off = run_propose(probs)
    torch.cuda.synchronize()
    assert torch.equal(c_active, ref_state.active)
    assert torch.equal(c_before, ref_state.before)
    assert torch.equal(c_cands, ref_state.candidates)
    assert torch.equal(c_off, ref_state.base_offset)

    g_op = make_op()
    out_active = torch.zeros_like(ref_state.active)
    out_cands = torch.full_like(ref_state.candidates, -99)

    def step():
        st = g_op.propose(allowed=None, advance_rng=False, probabilities=probs)
        out_active.copy_(st.active)
        out_cands.copy_(st.candidates)
        return out_cands

    compiled = compile_forward(step)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        compiled()
    stream.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        compiled()
    out_active.zero_()
    out_cands.fill_(-99)
    graph.replay()
    torch.cuda.synchronize()
    try:
        assert torch.equal(out_active, ref_state.active)
        assert torch.equal(out_cands, ref_state.candidates)
    finally:
        graph.reset()


@torch.no_grad()
def test_parallel_draft_verify_logprobs_gate_none_proposal_compiled_and_cudagraph_parity_cuda():
    from hyperflare_recipes.components.parallel_draft import DraftProposalState

    device = torch.device("cuda", 0)
    b, w, cap, vocab = 2, 3, 4, 8

    def make_op(acc_valid, gate_box):
        proposal = DraftProposalState(
            before=torch.tensor([3, 7], dtype=torch.int64, device=device),
            active=torch.tensor([True, True], dtype=torch.bool, device=device),
            candidates=torch.zeros((b, w), dtype=torch.int64, device=device),
            drafts=torch.zeros((b, w - 1), dtype=torch.int64, device=device),
            valid=torch.ones((b, w - 1), dtype=torch.bool, device=device),
            base_offset=torch.zeros((b,), dtype=torch.int64, device=device),
            metadata=None,
        )
        inputs = SimpleNamespace(
            row_slot_ids=torch.tensor([0, 2], dtype=torch.int32, device=device),
            row_generations=torch.tensor([1, 2], dtype=torch.int64, device=device),
            query_lengths=torch.tensor([w, w], dtype=torch.int32, device=device),
            request_state_rows=torch.arange(cap, dtype=torch.int64, device=device).view(cap, 1),
            page_tables=torch.zeros((cap, 2), dtype=torch.int32, device=device),
            live_rows=torch.tensor([2], dtype=torch.int32, device=device),
        )
        owner = SimpleNamespace(
            requests=SimpleNamespace(capacity=cap, vocab_size=vocab, generation=torch.arange(cap, dtype=torch.int64, device=device)),
            inputs=inputs,
            pool=SimpleNamespace(last_hidden=torch.zeros((cap, 4), device=device)),
            completion=SimpleNamespace(
                requested=torch.tensor([False, False, True, False], dtype=torch.bool, device=device),
                records=torch.zeros((1, cap), dtype=torch.int64, device=device),
            ),
            weights=SimpleNamespace(config=SimpleNamespace(text={"hidden_size": 4})),
            generation=torch.zeros((cap,), dtype=torch.int64, device=device),
            offset=torch.zeros((cap,), dtype=torch.int64, device=device),
        )
        acceptance = SimpleNamespace(
            valid=acc_valid,
            token_ids=torch.zeros((b, w), dtype=torch.int64, device=device),
            proposed_count=torch.ones((b,), dtype=torch.int32, device=device),
            accepted_drafts=torch.zeros((b,), dtype=torch.int32, device=device),
            offered_drafts=torch.zeros((b,), dtype=torch.int32, device=device),
            rng_increment=torch.zeros((b,), dtype=torch.int64, device=device),
            survival=torch.zeros((b, w - 1), dtype=torch.float32, device=device),
        )
        logprobs = SimpleNamespace(
            can_overlap=lambda: True,
            arm_overlap=lambda gate: gate_box.append(gate),
            join_overlap=lambda *a, **kw: None,
        )

        committed_stub = SimpleNamespace(emitted_count=torch.ones((b,), dtype=torch.int32, device=device))

        class _Commit:
            def __init__(self):
                self.logprobs = logprobs

            def __call__(self, logits, **kw):
                return committed_stub

        class _Decoder:
            def __call__(self, metadata):
                return (
                    torch.zeros((b * w, 4), device=device),
                    torch.zeros((b * w, vocab), device=device),
                    torch.zeros((b, 4), device=device),
                    {},
                )

            def commit(self, counts, records, metadata):
                pass

        target_op = SimpleNamespace(
            layout={"probabilities": ((b, w, vocab), torch.float32), "valid": ((b, w), torch.bool)},
            run=lambda scratch, logits, **kw: (scratch["probabilities"].zero_(), scratch["valid"].fill_(True))[0],
        )
        verify_op = SimpleNamespace(layout={}, run=lambda scratch, *a, **kw: acceptance)
        op = object.__new__(PreparedParallelDraftRound)
        op.owner, op.batch, op.width = owner, b, w
        op.target_token_capacity = b * w
        op.rows = None
        op.local_metadata, op.vocabulary_parallel = True, False
        op.operations = (target_op, (), verify_op, _Commit())
        op.decoder = _Decoder()
        op.context = lambda *a, **kw: None
        op.sampling_scratch = {}
        op._logprob_runtime_disjoint = True
        for name in ("metadata", "target_metadata", "logits", "hidden", "probabilities", "committed"):
            setattr(op, name, None)
        return op, proposal

    probs = torch.zeros((b, w - 1, vocab), device=device)
    ref_valid = torch.tensor([True, False], dtype=torch.bool, device=device)
    ref_gates = []
    ref_op, ref_prop = make_op(ref_valid, ref_gates)
    ref_op.verify(proposal_valid=None, probabilities=probs, proposal=ref_prop)
    torch.cuda.synchronize()
    assert ref_gates[-1].item() == 1

    c_valid = torch.tensor([True, False], dtype=torch.bool, device=device)
    c_gates = []
    c_op, c_prop = make_op(c_valid, c_gates)

    @torch.compile(fullgraph=True)
    def run_verify(p):
        c_op.verify(proposal_valid=None, probabilities=p, proposal=c_prop)
        return c_valid, c_gates[-1]

    out_valid, out_gate = run_verify(probs)
    torch.cuda.synchronize()
    assert torch.equal(out_valid, ref_valid)
    assert torch.equal(out_gate, ref_gates[-1])

    g_valid = torch.tensor([True, False], dtype=torch.bool, device=device)
    g_gates = []
    g_op, g_prop = make_op(g_valid, g_gates)
    out_g_valid = torch.zeros_like(ref_valid)
    out_g_gate = torch.full_like(ref_gates[-1], -1)

    def step():
        g_op.verify(proposal_valid=None, probabilities=probs, proposal=g_prop)
        out_g_valid.copy_(g_valid)
        out_g_gate.copy_(g_gates[-1])
        return out_g_gate

    compiled = compile_forward(step)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        compiled()
    stream.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        compiled()
    out_g_valid.zero_()
    out_g_gate.fill_(-1)
    graph.replay()
    torch.cuda.synchronize()
    try:
        assert torch.equal(out_g_valid, ref_valid)
        assert torch.equal(out_g_gate, ref_gates[-1])
    finally:
        graph.reset()
