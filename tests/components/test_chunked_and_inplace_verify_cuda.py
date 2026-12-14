# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""0-ULP GPU parity and CUDA-graph tests for batch-chunked dense and in-place compact verify."""

from __future__ import annotations

import gc
import os

import pytest
import torch

from hyperflare_recipes.components.paged_batch import Metadata
from hyperflare_recipes.components.speculation import (
    PreparedSpeculativeDistributions,
    PreparedSpeculativeStateCommit,
    PreparedStochasticVerification,
    SpeculativeAcceptance,
    SpeculativeRngState,
)
from hyperflare_recipes.components.vocabulary_logprobs import (
    PreparedStagedLogprobs,
    PreparedVocabularyParallelLogprobs,
)
from ignition.components.completion import CompletionOutputs, VECTOR_TOKENS_FIELD
from ignition.components.sampling import DeviceRequestState, RUNNING

pytestmark = pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1",
    reason="requires an explicitly assigned CUDA device",
)


def _configure_requests(
    req: DeviceRequestState,
    *,
    batch: int,
    vocab: int,
    with_penalties: bool = True,
    with_grammar: bool = False,
):
    req.status[:batch].fill_(RUNNING)
    req.generation[:batch].copy_(torch.arange(10, 10 + batch, dtype=torch.int64, device=req.status.device))
    req.consumed_tokens[:batch].fill_(24)
    req.seed[:batch].copy_(torch.arange(500, 500 + batch, dtype=torch.int64, device=req.status.device))
    req.max_new_tokens[:batch].fill_(64)
    req.generated_tokens[:batch].zero_()
    req.eos_count[:batch].fill_(1)
    req.eos_token_ids[:batch, 0] = 1
    req.parameters[:batch, 0] = 0.85  # temperature
    req.parameters[:batch, 1] = 0.92  # top_p
    req.parameters[:batch, 2] = 0.0   # min_p
    req.parameters[:batch, 3] = 1.08 if with_penalties else 1.0
    req.parameters[:batch, 4] = 0.15 if with_penalties else 0.0
    req.parameters[:batch, 5] = 0.05 if with_penalties else 0.0
    req.top_k[:batch].fill_(min(64, vocab))
    req.grammar_enabled[:batch].fill_(1 if with_grammar else 0)
    if with_penalties:
        req.histogram[:batch, 17] = 2
        req.histogram[:batch, 42] = 1
    if with_grammar:
        req.grammar_mask[:batch].fill_(0)
        # Allow tokens 0..255 so sampling/verification has valid support under mask.
        req.grammar_mask[:batch, :8].fill_(-1)
    # Trigger max_new_tokens boundary on one row and EOS boundary on another.
    if batch >= 4:
        req.max_new_tokens[2] = 2
        req.eos_token_ids[3, 0] = 11


@pytest.mark.parametrize("lp_mode", ["off", "top20", "token_ids"])
def test_dense_chunked_verify_matches_unchunked_0ulp_and_cuda_graph(lp_mode: str):
    """Dense batch-chunked verify + PreparedStagedLogprobs matches unchunked 0-ULP across chunks & CUDA graphs."""
    device = torch.device("cuda")
    batch, chunk_batch, width, vocab = 16, 4, 8, 2048
    slots_cap = 32
    gen = torch.Generator(device="cpu").manual_seed(2026)

    logits = (torch.randn((batch, width, vocab), generator=gen) * 1.5).to(device=device, dtype=torch.float32)
    # Encourage EOS on row 3, position 1 to test early EOS truncation across chunks.
    logits[3, 1, 11] = 12.0

    candidates = torch.randint(4, 200, (batch, width), generator=gen, dtype=torch.int64).to(device)
    candidates[3, 2] = 11
    drafts = candidates[:, 1:].contiguous()
    draft_logits = (torch.randn((batch, width - 1, vocab), generator=gen) * 1.5).to(device=device, dtype=torch.float32)
    draft_probs = torch.softmax(draft_logits, dim=-1).contiguous()
    draft_valid = torch.ones((batch, width - 1), dtype=torch.bool, device=device)

    # Include a cross-chunk duplicate slot (row 10 duplicates row 1 across chunk_batch=4 boundary)
    # plus a padded inactive trailing row (live_rows = batch - 1).
    slots = torch.arange(batch, dtype=torch.int32, device=device)
    slots[10] = slots[1]
    lengths = torch.tensor([8, 6, 8, 8, 5, 8, 3, 8, 8, 7, 8, 4, 8, 8, 6, 8], dtype=torch.int32, device=device)
    live_rows = torch.tensor([batch - 1], dtype=torch.int32, device=device)
    frame = torch.zeros((1,), dtype=torch.int32, device=device)
    sequence = torch.ones((1,), dtype=torch.int64, device=device)

    def make_state():
        req = DeviceRequestState.allocate(device, capacity=slots_cap, vocab_size=vocab)
        _configure_requests(req, batch=batch, vocab=vocab, with_penalties=True, with_grammar=True)
        rng = SpeculativeRngState.allocate(device, capacity=slots_cap)
        rng.generation[:batch].copy_(req.generation[:batch])
        rng.target_offset[:batch].fill_(16)
        comp = CompletionOutputs.allocate((2, slots_cap, VECTOR_TOKENS_FIELD + width), device=device)
        if lp_mode == "top20":
            comp.requested[:batch].fill_(1)
        elif lp_mode == "token_ids":
            comp.requested[:batch].fill_(1)
            comp.token_id_counts[:batch].fill_(3)
            comp.token_ids[:batch, 0] = 5
            comp.token_ids[:batch, 1] = 11
            comp.token_ids[:batch, 2] = vocab - 7
        gens = req.generation[slots.long()].clone()
        return req, rng, comp, gens

    # Reference unchunked path
    req_ref, rng_ref, comp_ref, gens_ref = make_state()
    ref_target = PreparedSpeculativeDistributions(
        logits.clone(), req_ref, slots, gens_ref, live_rows, drafts,
        token_limits=lengths, filter_batch=4,
    )
    ref_verify = PreparedStochasticVerification(
        draft_probs, drafts, ref_target.probabilities, req_ref, slots, gens_ref, live_rows,
        rng=rng_ref, draft_valid=draft_valid, target_valid=ref_target.valid,
        token_limits=lengths, consume_inputs=True,
    )
    ref_commit = PreparedSpeculativeStateCommit(
        req_ref, ref_verify.output, candidates, slots, gens_ref, live_rows,
        comp_ref, frame, sequence, logits=logits.clone(), rng=rng_ref,
        draft_context_lag=0, token_limits=lengths,
    )
    ref_target.prepare()
    ref_verify.prepare()
    ref_commit.prepare()
    ref_target.functional(session=None)
    ref_verify.functional(session=None)
    ref_commit.functional(session=None)

    def reset_state(req, rng, comp):
        _configure_requests(req, batch=batch, vocab=vocab, with_penalties=True, with_grammar=True)
        rng.generation[:batch].copy_(req.generation[:batch])
        rng.target_offset[:batch].fill_(16)
        comp.records.zero_()
        comp.logprobs.zero_()
        comp.requested.zero_()
        comp.token_id_counts.zero_()
        if lp_mode == "top20":
            comp.requested[:batch].fill_(1)
        elif lp_mode == "token_ids":
            comp.requested[:batch].fill_(1)
            comp.token_id_counts[:batch].fill_(3)
            comp.token_ids[:batch, 0] = 5
            comp.token_ids[:batch, 1] = 11
            comp.token_ids[:batch, 2] = vocab - 7

    # Reset reference state in place after prepare() warmup
    reset_state(req_ref, rng_ref, comp_ref)

    ref_t_scratch = {n: torch.empty(sh, dtype=dt, device=device) for n, (sh, dt) in ref_target.layout.items()}
    ref_v_scratch = {n: torch.empty(sh, dtype=dt, device=device) for n, (sh, dt) in ref_verify.layout.items()}
    ref_target.run(ref_t_scratch, logits, candidates=drafts, token_limits=lengths)
    ref_acc = ref_verify.run(
        ref_v_scratch, draft_probs, ref_t_scratch["probabilities"], ref_t_scratch["valid"],
        disjoint=True, drafts=drafts, draft_valid=draft_valid, consume_inputs=True, token_limits=lengths,
    )
    ref_committed = ref_commit(logits, acceptance=ref_acc, inputs=candidates, token_limits=lengths)

    # Chunked dense path + CUDA Graph capture & replay
    req_new, rng_new, comp_new, gens_new = make_state()
    chunk_ex = torch.empty((chunk_batch, width, vocab), dtype=torch.float32, device=device)
    new_target = PreparedSpeculativeDistributions(
        chunk_ex, req_new, slots, gens_new, live_rows, drafts,
        token_limits=lengths, filter_batch=2, chunk_batch=chunk_batch,
    )
    new_verify = PreparedStochasticVerification(
        draft_probs, drafts, new_target.probabilities, req_new, slots, gens_new, live_rows,
        rng=rng_new, draft_valid=draft_valid, target_valid=new_target.valid,
        token_limits=lengths, chunk_batch=chunk_batch,
    )
    staged_lp = PreparedStagedLogprobs(
        comp_new, slots, gens_new, live_rows, frame,
        batch=batch, width=width, vocabulary=vocab, chunk_batch=chunk_batch,
    )
    new_commit = PreparedSpeculativeStateCommit(
        req_new, new_verify.output, candidates, slots, gens_new, live_rows,
        comp_new, frame, sequence, rng=rng_new, draft_context_lag=0,
        token_limits=lengths, external_logprobs=True,
    )
    new_target.prepare()
    new_verify.prepare()
    new_commit.prepare()
    new_target.functional(session=None)
    new_verify.functional(session=None)
    new_commit.functional(session=None)
    staged_lp.functional(session=None)

    def reset_new():
        _configure_requests(req_new, batch=batch, vocab=vocab, with_penalties=True, with_grammar=True)
        rng_new.generation[:batch].copy_(req_new.generation[:batch])
        rng_new.target_offset[:batch].fill_(16)
        comp_new.records.zero_()
        comp_new.logprobs.zero_()
        comp_new.requested.zero_()
        comp_new.token_id_counts.zero_()
        if lp_mode == "top20":
            comp_new.requested[:batch].fill_(1)
        elif lp_mode == "token_ids":
            comp_new.requested[:batch].fill_(1)
            comp_new.token_id_counts[:batch].fill_(3)
            comp_new.token_ids[:batch, 0] = 5
            comp_new.token_ids[:batch, 1] = 11
            comp_new.token_ids[:batch, 2] = vocab - 7

    def run_chunked_step():
        chunk_logits = torch.empty((chunk_batch, width, vocab), dtype=torch.float32, device=device)
        t_scratch = {n: torch.empty(sh, dtype=dt, device=device) for n, (sh, dt) in new_target.layout.items()}
        v_scratch = {n: torch.empty(sh, dtype=dt, device=device) for n, (sh, dt) in new_verify.layout.items()}
        acc = SpeculativeAcceptance.allocate(batch, width, device)
        staged = staged_lp.allocate_staging(device)
        lp_scratch = staged_lp.allocate_chunk_scratch(device)
        for b0 in range(0, batch, chunk_batch):
            chunk_logits.copy_(logits[b0:b0 + chunk_batch])
            new_target.run_chunk(t_scratch, chunk_logits, b0, candidates=drafts, token_limits=lengths)
            acc_slice = new_verify.run_chunk(
                v_scratch, draft_probs, t_scratch["probabilities"], t_scratch["valid"],
                row_offset=b0, out=acc, drafts=drafts, draft_valid=draft_valid, token_limits=lengths,
            )
            staged_lp.stage_chunk(chunk_logits, acc_slice.token_ids, b0, staged, lp_scratch)
        committed = new_commit(None, acceptance=acc, inputs=candidates, token_limits=lengths)
        staged_lp.finalize(staged, gate=lp_scratch[3])
        return acc, committed

    # Warmup eagerly, then capture & replay in a CUDA graph.
    reset_new()
    run_chunked_step()
    torch.cuda.synchronize(device)

    reset_new()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        new_acc, new_committed = run_chunked_step()
    reset_new()
    graph.replay()
    torch.cuda.synchronize(device)

    assert torch.equal(new_acc.valid, ref_acc.valid)
    assert torch.equal(new_acc.accepted_drafts, ref_acc.accepted_drafts)
    assert torch.equal(new_acc.token_ids, ref_acc.token_ids)
    assert torch.equal(new_committed.emitted_count, ref_committed.emitted_count)
    assert torch.equal(new_committed.emitted_ids, ref_committed.emitted_ids)
    assert torch.equal(comp_new.records, comp_ref.records)
    assert torch.equal(comp_new.logprobs, comp_ref.logprobs)


@pytest.mark.parametrize("lp_mode", ["off", "top20", "token_ids"])
def test_compact_inplace_verify_matches_out_of_place_0ulp_and_reclaims_vram(lp_mode: str):
    """Compact in-place verify + PreparedStagedLogprobs matches out-of-place 0-ULP and uses less scratch."""
    device = torch.device("cuda")
    batch, width, tokens, vocab, hidden_dim = 16, 8, 96, 4096, 256
    slots_cap = 32
    gen = torch.Generator(device="cpu").manual_seed(4041)

    hidden = (torch.randn((tokens, hidden_dim), generator=gen) * 0.25).to(device=device, dtype=torch.bfloat16)
    head_weight = (torch.randn((vocab, hidden_dim), generator=gen) * 0.25).to(device=device, dtype=torch.bfloat16)
    logits_base = torch.matmul(hidden.float(), head_weight.float().T).contiguous()

    lengths_list = [6] * batch
    lengths = torch.tensor(lengths_list, dtype=torch.int32, device=device)
    starts = torch.full((batch,), 24, dtype=torch.int64, device=device)
    states = torch.arange(batch, dtype=torch.int64, device=device)
    pages = torch.zeros((batch, 2), dtype=torch.int32, device=device)
    candidates = torch.randint(4, vocab - 4, (batch, width), generator=gen, dtype=torch.int64).to(device)
    drafts = candidates[:, 1:].contiguous()
    live_rows = torch.tensor([batch], dtype=torch.int32, device=device)
    metadata = Metadata.pack(
        starts, lengths, states, pages, candidates, live_rows,
        token_capacity=tokens, sample_count=batch * width, max_query_tokens=width,
    )

    draft_logits = (torch.randn((batch, width - 1, vocab), generator=gen) * 1.2).to(device=device, dtype=torch.float32)
    draft_probs = torch.softmax(draft_logits, dim=-1).contiguous()
    draft_valid = torch.ones((batch, width - 1), dtype=torch.bool, device=device)
    slots = torch.arange(batch, dtype=torch.int32, device=device)
    frame = torch.zeros((1,), dtype=torch.int32, device=device)
    sequence = torch.ones((1,), dtype=torch.int64, device=device)

    def make_state():
        req = DeviceRequestState.allocate(device, capacity=slots_cap, vocab_size=vocab)
        _configure_requests(req, batch=batch, vocab=vocab, with_penalties=False, with_grammar=False)
        # Keep top_k=vocab so bonus tokens can occasionally fall outside top-20 (exercising fallback path).
        req.top_k[:batch].fill_(vocab)
        req.parameters[:batch, 0] = 1.15
        req.parameters[:batch, 1] = 1.0
        rng = SpeculativeRngState.allocate(device, capacity=slots_cap)
        rng.generation[:batch].copy_(req.generation[:batch])
        rng.target_offset[:batch].fill_(32)
        comp = CompletionOutputs.allocate((2, slots_cap, VECTOR_TOKENS_FIELD + width), device=device)
        if lp_mode == "top20":
            comp.requested[:batch].fill_(1)
        elif lp_mode == "token_ids":
            comp.requested[:batch].fill_(1)
            comp.token_id_counts[:batch].fill_(2)
            comp.token_ids[:batch, 0] = 13
            comp.token_ids[:batch, 1] = vocab - 19
        gens = req.generation[:batch].clone()
        return req, rng, comp, gens

    # Out-of-place compact baseline
    req_ref, rng_ref, comp_ref, gens_ref = make_state()
    ref_target = PreparedSpeculativeDistributions(
        logits_base.clone(), req_ref, slots, gens_ref, live_rows, drafts,
        token_limits=lengths, filter_batch=32,
        compact_batch=batch, compact_width=width,
        token_requests=metadata.requests, query_start_loc=metadata.query_start_loc,
        sample_indices=metadata.sample_indices, sample_limits=metadata.lengths,
    )
    ref_verify = PreparedStochasticVerification(
        draft_probs, drafts, ref_target.probabilities, req_ref, slots, gens_ref, live_rows,
        rng=rng_ref, draft_valid=draft_valid, target_valid=ref_target.valid,
        token_limits=lengths, consume_inputs=True,
        sample_indices=metadata.sample_indices, sample_limits=metadata.lengths,
    )
    ref_lp = PreparedVocabularyParallelLogprobs(
        logits_base.clone(), comp_ref, slots, gens_ref, live_rows, frame,
        vocabulary=vocab, offset=0, runtime=None, session=None,
        coordinator=None, name="ref.compact.lp",
        sample_indices=metadata.sample_indices, batch=batch, width=width,
    )
    ref_commit = PreparedSpeculativeStateCommit(
        req_ref, ref_verify.output, candidates, slots, gens_ref, live_rows,
        comp_ref, frame, sequence, logprobs=ref_lp, rng=rng_ref,
        draft_context_lag=0, token_limits=lengths,
    )
    ref_target.prepare()
    ref_verify.prepare()
    ref_commit.prepare()
    ref_target.functional(session=None)
    ref_verify.functional(session=None)
    ref_commit.functional(session=None)

    def reset_state(req, rng, comp):
        _configure_requests(req, batch=batch, vocab=vocab, with_penalties=False, with_grammar=False)
        req.top_k[:batch].fill_(vocab)
        req.parameters[:batch, 0] = 1.15
        req.parameters[:batch, 1] = 1.0
        rng.generation[:batch].copy_(req.generation[:batch])
        rng.target_offset[:batch].fill_(32)
        comp.records.zero_()
        comp.logprobs.zero_()
        comp.requested.zero_()
        comp.token_id_counts.zero_()
        if lp_mode == "top20":
            comp.requested[:batch].fill_(1)
        elif lp_mode == "token_ids":
            comp.requested[:batch].fill_(1)
            comp.token_id_counts[:batch].fill_(2)
            comp.token_ids[:batch, 0] = 13
            comp.token_ids[:batch, 1] = vocab - 19

    reset_state(req_ref, rng_ref, comp_ref)

    ref_t_scratch = {n: torch.empty(sh, dtype=dt, device=device) for n, (sh, dt) in ref_target.layout.items()}
    ref_v_scratch = {n: torch.empty(sh, dtype=dt, device=device) for n, (sh, dt) in ref_verify.layout.items()}
    ref_target.run(
        ref_t_scratch, logits_base, candidates=drafts,
        token_requests=metadata.requests, query_start_loc=metadata.query_start_loc,
        sample_indices=metadata.sample_indices, sample_limits=metadata.lengths,
        token_limits=lengths,
    )
    ref_acc = ref_verify.run(
        ref_v_scratch, draft_probs, ref_t_scratch["probabilities"], ref_t_scratch["valid"],
        disjoint=True, drafts=drafts, draft_valid=draft_valid,
        sample_indices=metadata.sample_indices, sample_limits=metadata.lengths,
        consume_inputs=True, token_limits=lengths,
    )
    ref_committed = ref_commit(
        logits_base, acceptance=ref_acc, inputs=candidates,
        sample_indices=metadata.sample_indices, token_limits=lengths,
    )
    ref_scratch_bytes = sum(t.nbytes for t in ref_t_scratch.values())

    # In-place compact path + CUDA Graph capture & replay
    req_new, rng_new, comp_new, gens_new = make_state()
    new_target = PreparedSpeculativeDistributions(
        logits_base.clone(), req_new, slots, gens_new, live_rows, drafts,
        token_limits=lengths, filter_batch=32,
        compact_batch=batch, compact_width=width,
        token_requests=metadata.requests, query_start_loc=metadata.query_start_loc,
        sample_indices=metadata.sample_indices, sample_limits=metadata.lengths,
        inplace_probabilities=True,
    )
    new_verify = PreparedStochasticVerification(
        draft_probs, drafts, logits_base.clone(), req_new, slots, gens_new, live_rows,
        rng=rng_new, draft_valid=draft_valid, target_valid=new_target.valid,
        token_limits=lengths, consume_inputs=True,
        sample_indices=metadata.sample_indices, sample_limits=metadata.lengths,
    )
    staged_lp = PreparedStagedLogprobs(
        comp_new, slots, gens_new, live_rows, frame,
        batch=batch, width=width, vocabulary=vocab,
        compact_rows=tokens, hidden_dim=hidden_dim,
    )
    new_commit = PreparedSpeculativeStateCommit(
        req_new, new_verify.output, candidates, slots, gens_new, live_rows,
        comp_new, frame, sequence, rng=rng_new, draft_context_lag=0,
        token_limits=lengths, external_logprobs=True,
    )
    new_target.prepare()
    new_verify.prepare()
    new_commit.prepare()
    new_target.functional(session=None)
    new_verify.functional(session=None)
    new_commit.functional(session=None)
    staged_lp.functional(session=None)

    new_scratch_bytes = sum(
        int(torch.Size(sh).numel()) * torch.empty((), dtype=dt).element_size()
        for sh, dt in new_target.layout.values()
    )
    # In-place compact must drop the full [tokens, vocab] FP32 probabilities allocation.
    assert ref_scratch_bytes - new_scratch_bytes == tokens * vocab * 4

    def reset_new():
        _configure_requests(req_new, batch=batch, vocab=vocab, with_penalties=False, with_grammar=False)
        req_new.top_k[:batch].fill_(vocab)
        req_new.parameters[:batch, 0] = 1.15
        req_new.parameters[:batch, 1] = 1.0
        rng_new.generation[:batch].copy_(req_new.generation[:batch])
        rng_new.target_offset[:batch].fill_(32)
        comp_new.records.zero_()
        comp_new.logprobs.zero_()
        comp_new.requested.zero_()
        comp_new.token_id_counts.zero_()
        if lp_mode == "top20":
            comp_new.requested[:batch].fill_(1)
        elif lp_mode == "token_ids":
            comp_new.requested[:batch].fill_(1)
            comp_new.token_id_counts[:batch].fill_(2)
            comp_new.token_ids[:batch, 0] = 13
            comp_new.token_ids[:batch, 1] = vocab - 19

    def run_inplace_step():
        logits_buf = logits_base.clone()
        staged, lse_out, draft_logits_out = staged_lp.allocate_staging(device)
        lp_scratch = staged_lp.allocate_chunk_scratch(device)
        staged_lp.stage_compact(
            logits_buf, drafts, metadata.sample_indices, staged, lse_out, draft_logits_out, lp_scratch,
        )
        t_scratch = {n: torch.empty(sh, dtype=dt, device=device) for n, (sh, dt) in new_target.layout.items()}
        v_scratch = {n: torch.empty(sh, dtype=dt, device=device) for n, (sh, dt) in new_verify.layout.items()}
        new_target.run(
            t_scratch, logits_buf, candidates=drafts,
            token_requests=metadata.requests, query_start_loc=metadata.query_start_loc,
            sample_indices=metadata.sample_indices, sample_limits=metadata.lengths,
            probabilities_out=logits_buf, token_limits=lengths,
        )
        acc = new_verify.run(
            v_scratch, draft_probs, logits_buf, t_scratch["valid"],
            disjoint=True, drafts=drafts, draft_valid=draft_valid,
            sample_indices=metadata.sample_indices, sample_limits=metadata.lengths,
            consume_inputs=True, token_limits=lengths,
        )
        committed = new_commit(None, acceptance=acc, inputs=candidates, token_limits=lengths)
        staged_lp.finalize(
            staged, gate=lp_scratch[3], lse_out=lse_out, drafts=drafts,
            draft_logits_out=draft_logits_out, hidden=hidden,
            head_weight=head_weight, sample_indices=metadata.sample_indices,
        )
        return acc, committed

    reset_new()
    run_inplace_step()
    torch.cuda.synchronize(device)

    reset_new()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        new_acc, new_committed = run_inplace_step()
    reset_new()
    graph.replay()
    torch.cuda.synchronize(device)

    assert torch.equal(new_acc.valid, ref_acc.valid)
    assert torch.equal(new_acc.accepted_drafts, ref_acc.accepted_drafts)
    assert torch.equal(new_acc.token_ids, ref_acc.token_ids)
    assert torch.equal(new_committed.emitted_count, ref_committed.emitted_count)
    assert torch.equal(new_committed.emitted_ids, ref_committed.emitted_ids)
    assert torch.equal(comp_new.records, comp_ref.records)
    assert torch.equal(comp_new.logprobs, comp_ref.logprobs)

    del graph
    gc.collect()
    torch.cuda.empty_cache()


def test_chunked_vocabulary_projection_matches_full_batch_0ulp():
    """PreparedVocabularyProjection in 512-row chunks is 0-ULP identical to full-batch 2048."""
    from b12x.preparation import PreparationSession
    from hyperflare_recipes.components.vocabulary import PreparedVocabularyProjection

    device = torch.device("cuda")
    total_rows, chunk_rows, hidden_dim, vocab = 2048, 512, 5120, 129280
    gen = torch.Generator(device="cpu").manual_seed(4100)
    hidden = (torch.randn((total_rows, hidden_dim), generator=gen) * 0.25).to(device=device, dtype=torch.bfloat16)
    weight = (torch.randn((vocab, hidden_dim), generator=gen) * 0.05).to(device=device, dtype=torch.bfloat16)

    session = PreparationSession(compile_workers=0, autotune=False)
    full_buf = torch.empty((total_rows, vocab), dtype=torch.float32, device=device)
    chunk_buf = torch.empty((chunk_rows, vocab), dtype=torch.float32, device=device)
    full_head = PreparedVocabularyProjection(
        hidden, weight, full_buf, full_buf,
        runtime=None, coordinator=None, session=session, name="full_head", gather=False,
    )
    chunk_head = PreparedVocabularyProjection(
        hidden[:chunk_rows], weight, chunk_buf, chunk_buf,
        runtime=None, coordinator=None, session=session, name="chunk_head", gather=False,
    )
    full_head.functional(session=session, dynamic_indices=False)
    chunk_head.functional(session=session, dynamic_indices=False)

    full_out = full_head(hidden)
    for r0 in range(0, total_rows, chunk_rows):
        got = chunk_head(hidden[r0 : r0 + chunk_rows])
        assert torch.equal(got, full_out[r0 : r0 + chunk_rows]), (
            f"chunk [{r0}:{r0 + chunk_rows}] diverged: max_diff={(got - full_out[r0 : r0 + chunk_rows]).abs().max().item()}"
        )

    del full_out, full_buf, chunk_buf, full_head, chunk_head, hidden, weight
    gc.collect()
    torch.cuda.empty_cache()


def test_inplace_compact_logprobs_chosen_fallback_h5120_precision():
    """verify in-place compact chosen-token fallback at real H=5120 (20 tiles of 256)."""
    from b12x.preparation import PreparationSession
    from hyperflare_recipes.components.vocabulary import PreparedVocabularyProjection

    device = torch.device("cuda")
    batch, width, tokens, hidden_dim, vocab = 8, 6, 40, 5120, 4096
    slots_cap = 16
    gen = torch.Generator(device="cpu").manual_seed(4200)

    hidden = (torch.randn((tokens, hidden_dim), generator=gen) * 0.25).to(device=device, dtype=torch.bfloat16)
    head_weight = (torch.randn((vocab, hidden_dim), generator=gen) * 0.05).to(device=device, dtype=torch.bfloat16)
    session = PreparationSession(compile_workers=0, autotune=False)
    logits_base = torch.empty((tokens, vocab), dtype=torch.float32, device=device)
    proj = PreparedVocabularyProjection(
        hidden, head_weight, logits_base, logits_base,
        runtime=None, coordinator=None, session=session, name="h5120_head", gather=False,
    )
    proj.functional(session=session, dynamic_indices=False)
    logits_base = proj(hidden)

    # Craft a low-probability bonus token outside top-20, drafts, and requested IDs so the
    # multi-tile (20x256) H=5120 fallback dot-product executes for every row's final token.
    lengths = torch.tensor([5] * batch, dtype=torch.int32, device=device)
    qstarts = torch.zeros((batch + 1,), dtype=torch.int32, device=device)
    qstarts[1:] = lengths.cumsum(0, dtype=torch.int32)
    sample_indices = torch.full((batch * width,), -1, dtype=torch.int64, device=device)
    for b in range(batch):
        b0 = int(qstarts[b].item())
        for c in range(5):
            sample_indices[b * width + c] = b0 + c

    # Pick a low-ranked token per row (rank ~500, guaranteed outside top-20 and drafts).
    drafts = torch.randint(0, 100, (batch, width - 1), generator=gen, dtype=torch.int64).to(device)
    sorted_ids = logits_base.argsort(dim=-1, descending=True)
    fallback_toks = torch.empty((batch,), dtype=torch.int64, device=device)
    for b in range(batch):
        row_idx = int(qstarts[b].item()) + 4
        cand = int(sorted_ids[row_idx, 500].item())
        while cand < 100 or cand in (13, vocab - 19):
            cand += 1
        fallback_toks[b] = cand

    comp = CompletionOutputs.allocate((2, slots_cap, VECTOR_TOKENS_FIELD + width), device=device)
    comp.requested[:batch].fill_(1)
    comp.token_id_counts[:batch].fill_(2)
    comp.token_ids[:batch, 0] = 13
    comp.token_ids[:batch, 1] = vocab - 19
    slots = torch.arange(batch, dtype=torch.int32, device=device)
    gens = torch.arange(10, 10 + batch, dtype=torch.int64, device=device)
    live_rows = torch.tensor([batch], dtype=torch.int32, device=device)
    frame = torch.zeros((1,), dtype=torch.int32, device=device)

    # Pre-populate completion record with emitted tokens ending in fallback_toks (col=4).
    from ignition.components.completion import EMITTED_COUNT_FIELD

    for b in range(batch):
        comp.records[0, b, 0] = gens[b]
        comp.records[0, b, EMITTED_COUNT_FIELD] = 5
        for c in range(4):
            comp.records[0, b, VECTOR_TOKENS_FIELD + c] = drafts[b, c]
        comp.records[0, b, VECTOR_TOKENS_FIELD + 4] = fallback_toks[b]

    staged_lp = PreparedStagedLogprobs(
        comp, slots, gens, live_rows, frame,
        batch=batch, width=width, vocabulary=vocab, compact_rows=tokens, hidden_dim=hidden_dim,
    )
    staged, lse_out, draft_logits_out = staged_lp.allocate_staging(device)
    lp_scratch = staged_lp.allocate_chunk_scratch(device)
    staged_lp.stage_compact(
        logits_base, drafts, sample_indices, staged, lse_out, draft_logits_out, lp_scratch,
    )
    staged_lp.finalize(
        staged, gate=lp_scratch[3], lse_out=lse_out, drafts=drafts,
        draft_logits_out=draft_logits_out, hidden=hidden, head_weight=head_weight,
        sample_indices=sample_indices,
    )
    torch.cuda.synchronize(device)

    # Compare the fallback chosen-token logprob against exact bf16_gemv.mm log_softmax at H=5120.
    ref_log_probs = torch.log_softmax(logits_base, dim=-1)
    max_diff = 0.0
    for b in range(batch):
        row_idx = int(qstarts[b].item()) + 4
        tok = int(fallback_toks[b].item())
        got_tok = int(comp.logprobs[0, b, 4, 0].item())
        got_lp = comp.logprobs[0, b, 4, 1].view(torch.float32).item()
        ref_lp = ref_log_probs[row_idx, tok].item()
        assert got_tok == tok
        max_diff = max(max_diff, abs(got_lp - ref_lp))
    # BF16 tensor-core GEMM vs tiled FP32 dot product matches closely at H=5120 (within BF16 rounding).
    assert max_diff < 5e-3, f"H=5120 chosen fallback max_diff={max_diff:.6e}"

    del hidden, head_weight, logits_base
    gc.collect()
    torch.cuda.empty_cache()


def test_inplace_compact_prepare_no_clone_spike_and_prepare_scores_cuda():
    """inplace_probabilities prepare() has zero full-plane clone spike and prepare_scores() works."""
    device = torch.device("cuda")
    batch, width, tokens, vocab = 16, 6, 96, 8192
    slots_cap = 32
    req = DeviceRequestState.allocate(device, capacity=slots_cap, vocab_size=vocab)
    _configure_requests(req, batch=batch, vocab=vocab, with_penalties=False, with_grammar=False)
    slots = torch.arange(batch, dtype=torch.int32, device=device)
    gens = req.generation[slots.long()].clone()
    live_rows = torch.tensor([batch], dtype=torch.int32, device=device)
    drafts = torch.randint(0, 100, (batch, width - 1), dtype=torch.int64, device=device)
    lengths = torch.full((batch,), width, dtype=torch.int32, device=device)
    qstarts = torch.zeros((batch + 1,), dtype=torch.int32, device=device)
    qstarts[1:] = lengths.cumsum(0, dtype=torch.int32)
    token_requests = torch.arange(batch, dtype=torch.int64, device=device).repeat_interleave(width)
    sample_indices = torch.arange(tokens, dtype=torch.int64, device=device)
    logits = torch.randn((tokens, vocab), dtype=torch.float32, device=device)

    op = PreparedSpeculativeDistributions(
        logits, req, slots, gens, live_rows, drafts,
        token_limits=lengths, filter_batch=tokens,
        compact_batch=batch, compact_width=width,
        token_requests=token_requests, query_start_loc=qstarts,
        sample_indices=sample_indices, sample_limits=lengths,
        inplace_probabilities=True,
    )
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    base_alloc = torch.cuda.memory_allocated(device)
    op.prepare()
    torch.cuda.synchronize(device)
    peak_delta = torch.cuda.max_memory_allocated(device) - base_alloc
    # Previously `self.logits.clone()` spiked by >= 1.0 * logits.nbytes; without clone,
    # peak overhead stays well below logits.nbytes (only library_scratch + block_max).
    assert peak_delta < logits.nbytes, (
        f"prepare() allocated {peak_delta} B >= logits.nbytes ({logits.nbytes} B)"
    )
    # Note 6: prepare_scores() must succeed cleanly on inplace_probabilities=True.
    safe, params = op.prepare_scores()
    assert safe.shape == (batch,) and params.shape == (batch, req.parameters.shape[1])

    del op, logits
    gc.collect()
    torch.cuda.empty_cache()


@pytest.mark.parametrize("vocab", [961, 992, 131072])
def test_staged_logprobs_cand_tiles_trailing_vocab_cuda(vocab: int):
    """PreparedStagedLogprobs must never truncate trailing [V - 32, V) tokens from top-k logprobs."""
    device = torch.device("cuda")
    comp = CompletionOutputs.allocate((2, 2, VECTOR_TOKENS_FIELD + 2), device=device)
    comp.requested[0] = 1
    slots = torch.tensor([0], dtype=torch.int32, device=device)
    epochs = torch.tensor([1], dtype=torch.int64, device=device)
    live = torch.tensor([1], dtype=torch.int32, device=device)
    frame = torch.zeros((1,), dtype=torch.int32, device=device)
    slp = PreparedStagedLogprobs(comp, slots, epochs, live, frame, batch=1, width=1, vocabulary=vocab)
    logits = torch.full((1, 1, vocab), -10.0, dtype=torch.float32, device=device)
    logits[0, 0, vocab - 1] = 25.0
    logits[0, 0, 5] = 10.0
    chosen = torch.tensor([[vocab - 1]], dtype=torch.int64, device=device)
    staged = slp.allocate_staging(device)
    scratch = slp.allocate_chunk_scratch(device)
    slp.stage_chunk(logits, chosen, 0, staged, scratch)
    assert int(staged[0, 0, 2].item()) == vocab - 1
    assert int(staged[0, 0, 4].item()) == 5
