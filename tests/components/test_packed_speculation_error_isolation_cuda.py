# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Regression tests for packed-speculation ERROR-slot isolation, zero-residual verification, and FP32 confidence clamping."""

from __future__ import annotations

import os

import pytest
import torch

from ignition.components.completion import CompletionOutputs, VECTOR_TOKENS_FIELD
from ignition.components.sampling import (
    DeviceRequestState,
    ERROR,
    FINISHED,
    INVALID_DISTRIBUTION,
    RequestAdmission,
    RUNNING,
)
from hyperflare_recipes.components.causal_prefix import PreparedCausalPrefixAllocation
from hyperflare_recipes.components.packed_speculation import (
    _packed_round_prologue_kernel,
)
from hyperflare_recipes.components.speculation import (
    INVALID_SPECULATION,
    PreparedSpeculativeStateCommit,
    SpeculativeAcceptance,
    SpeculativeRngState,
)
from hyperflare_recipes.components.vocabulary_sampling import (
    _complete_block,
    _extract_and_stage_markov,
    _finalize_distribution_stats,
    _finish_distribution,
    _verify_stage3_complete_kernel,
    verification_summary_words,
)

pytestmark = pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1" or not torch.cuda.is_available(),
    reason="requires an explicitly assigned CUDA device and FLARE_RUN_CUDA_TESTS=1",
)


def test_packed_round_prologue_excludes_error_status_from_cohort_allocation():
    """A same-generation ERROR (status==3) slot in pipelined Frame N+1 must not poison peer allocation."""
    dev = torch.device("cuda")
    B, CAP = 32, 32
    row_slots = torch.arange(B, dtype=torch.int32, device=dev)
    row_gens = torch.ones(B, dtype=torch.int64, device=dev)
    live_rows = torch.tensor([28], dtype=torch.int32, device=dev)
    req_gen = torch.ones(CAP, dtype=torch.int64, device=dev)
    req_status = torch.ones(CAP, dtype=torch.int32, device=dev)
    req_status[5] = ERROR      # status == 3 from Frame N (e.g. device error 1)
    req_status[11] = FINISHED  # status == 2 from Frame N
    prefix_lim = torch.full((B,), 8, dtype=torch.int32, device=dev)
    slots_out = torch.empty((B,), dtype=torch.int64, device=dev)
    submitted_out = torch.empty((B,), dtype=torch.bool, device=dev)
    q_lengths = torch.empty((B,), dtype=torch.int32, device=dev)

    _packed_round_prologue_kernel[(1,)](
        row_slots,
        row_gens,
        live_rows,
        req_gen,
        req_status,
        prefix_lim,
        slots_out,
        submitted_out,
        q_lengths,
        B=B,
        CAPACITY=CAP,
        BLOCK_B=32,
        num_warps=1,
    )

    assert not bool(submitted_out[5].item()), "status==3 (ERROR) slot must not be marked submitted"
    assert not bool(submitted_out[11].item()), "status==2 (FINISHED) slot must not be marked submitted"
    assert int(submitted_out[:28].sum().item()) == 26

    # Proposal only activates RUNNING (status==1) rows -> source_valid is False for slots 5 & 11.
    proposal_active = (torch.arange(B, device=dev) < 28) & (req_status[slots_out] == RUNNING)
    confidence = torch.full((B, 7), 0.9, dtype=torch.float32, device=dev)
    admitted_buf = torch.empty((B,), dtype=torch.bool, device=dev)
    alloc = PreparedCausalPrefixAllocation(
        confidence,
        slots_out,
        submitted_out,
        proposal_active,
        prefix_lim,
        q_lengths,
        admitted_buf,
        token_capacity=128,
        request_capacity=CAP,
    ).functional()
    admitted = alloc(confidence, slots_out, submitted_out, proposal_active, prefix_lim, q_lengths)

    assert int(admitted.sum().item()) == 26
    assert not bool(admitted[5].item())
    assert not bool(admitted[11].item())
    assert int(q_lengths[5].item()) == 0
    assert int(q_lengths[11].item()) == 0
    assert int((q_lengths[:28] > 0).sum().item()) == 26
    assert int(q_lengths[:28].sum().item()) == 128


def test_pipelined_frame_n_error1_does_not_cascade_error6_to_peers_in_frame_n1():
    """End-to-end 2-frame repro: Frame N ERR_INVALID_DIST on slot 5 leaves all 27 peers healthy in Frame N+1."""
    dev = torch.device("cuda")
    B, CAP, WIDTH, VOCAB = 32, 32, 8, 1000
    LIVE = 28
    FAIL_SLOT = 5

    requests_cpu = DeviceRequestState.allocate("cpu", vocab_size=VOCAB, capacity=CAP)
    for s in range(LIVE):
        requests_cpu.admit(
            s,
            RequestAdmission(
                generation=1,
                seed=100 + s,
                max_new_tokens=64,
                temperature=1.0,
                top_k=0,
                top_p=1.0,
                eos_token_ids=(),
            ),
            [1, 2, 3],
            consumed_tokens=2,
        )
        requests_cpu.pending_token[s] = 7
    requests = DeviceRequestState(
        **{f: (None if getattr(requests_cpu, f) is None else getattr(requests_cpu, f).to(dev).clone())
           for f in requests_cpu.__dataclass_fields__}
    )

    rng_state = SpeculativeRngState.allocate(dev, capacity=CAP)
    rng_state.generation.fill_(1)
    rng_state.target_offset.zero_()

    row_slots = torch.arange(B, dtype=torch.int32, device=dev)
    row_gens = torch.ones(B, dtype=torch.int64, device=dev)
    live_rows = torch.tensor([LIVE], dtype=torch.int32, device=dev)
    prefix_lim = torch.full((B,), WIDTH, dtype=torch.int32, device=dev)
    q_lengths = torch.full((B,), 4, dtype=torch.int32, device=dev)
    q_lengths[LIVE:].zero_()
    frame = torch.tensor([0], dtype=torch.int32, device=dev)
    seq = torch.tensor([1], dtype=torch.int64, device=dev)

    candidates = torch.full((B, WIDTH), 7, dtype=torch.int64, device=dev)
    acc = SpeculativeAcceptance.allocate(B, WIDTH, dev)
    acc.token_ids.fill_(7)
    acc.proposed_count.fill_(2)
    acc.accepted_drafts.fill_(1)
    acc.offered_drafts.fill_(3)
    acc.valid.fill_(True)
    acc.rng_increment.fill_(WIDTH)

    # Frame N: slot 5 fails verification with OutValid=False (zero proposal, valid framing -> error 1).
    acc.valid[FAIL_SLOT] = False
    acc.proposed_count[FAIL_SLOT] = 0
    acc.accepted_drafts[FAIL_SLOT] = 0
    acc.offered_drafts[FAIL_SLOT] = 0
    acc.rng_increment[FAIL_SLOT] = 0

    class _NoLogprobs:
        def prepare(self):
            pass
        def functional(self, *, session=None, dynamic_inputs=False):
            return self
        def __call__(self):
            pass
        def run(self, logits, *, slots=None, generations=None, live_rows=None, sample_indices=None):
            pass

    completion = CompletionOutputs.allocate((2, CAP, VECTOR_TOKENS_FIELD + WIDTH), device=dev)
    commit = PreparedSpeculativeStateCommit(
        requests,
        acc,
        candidates,
        row_slots,
        row_gens,
        live_rows,
        completion,
        frame,
        seq,
        logprobs=_NoLogprobs(),
        rng=rng_state,
        token_limits=q_lengths,
        verification_width=WIDTH,
    )
    commit()

    assert int(requests.status[FAIL_SLOT].item()) == ERROR
    assert int(requests.error_code[FAIL_SLOT].item()) == INVALID_DISTRIBUTION
    peer_mask = torch.arange(LIVE, device=dev) != FAIL_SLOT
    assert bool((requests.status[:LIVE][peer_mask] == RUNNING).all().item())
    assert bool((requests.error_code[:LIVE][peer_mask] == 0).all().item())

    # Frame N+1 (pipelined before host retires FAIL_SLOT): prologue -> prefix allocator -> commit.
    slots_out = torch.empty((B,), dtype=torch.int64, device=dev)
    submitted_out = torch.empty((B,), dtype=torch.bool, device=dev)
    _packed_round_prologue_kernel[(1,)](
        row_slots,
        row_gens,
        live_rows,
        requests.generation,
        requests.status,
        prefix_lim,
        slots_out,
        submitted_out,
        q_lengths,
        B=B,
        CAPACITY=CAP,
        BLOCK_B=32,
        num_warps=1,
    )
    proposal_active = (torch.arange(B, device=dev) < LIVE) & (requests.status[slots_out] == RUNNING)
    confidence = torch.full((B, WIDTH - 1), 0.9, dtype=torch.float32, device=dev)
    admitted_buf = torch.empty((B,), dtype=torch.bool, device=dev)
    alloc = PreparedCausalPrefixAllocation(
        confidence,
        slots_out,
        submitted_out,
        proposal_active,
        prefix_lim,
        q_lengths,
        admitted_buf,
        token_capacity=128,
        request_capacity=CAP,
    ).functional()
    admitted = alloc(confidence, slots_out, submitted_out, proposal_active, prefix_lim, q_lengths)
    q_lengths.copy_(torch.where(admitted & proposal_active, q_lengths, 0))

    assert int(admitted.sum().item()) == LIVE - 1
    assert int(q_lengths[FAIL_SLOT].item()) == 0
    assert bool((q_lengths[:LIVE][peer_mask] >= 1).all().item())

    frame.fill_(1)
    seq.fill_(2)
    acc.valid.fill_(True)
    acc.valid[FAIL_SLOT] = False
    acc.proposed_count.fill_(2)
    acc.proposed_count[FAIL_SLOT] = 0
    acc.accepted_drafts.fill_(1)
    acc.accepted_drafts[FAIL_SLOT] = 0
    acc.offered_drafts.copy_(torch.clamp(q_lengths - 1, min=0))
    acc.rng_increment.fill_(WIDTH)
    acc.rng_increment[FAIL_SLOT] = 0
    commit()

    # FAIL_SLOT keeps its original ERROR / INVALID_DISTRIBUTION; ZERO peers suffer INVALID_SPECULATION (error 6)!
    assert int(requests.status[FAIL_SLOT].item()) == ERROR
    assert int(requests.error_code[FAIL_SLOT].item()) == INVALID_DISTRIBUTION
    assert bool((requests.status[:LIVE][peer_mask] == RUNNING).all().item())
    assert bool((requests.error_code[:LIVE][peer_mask] == 0).all().item())
    assert not bool((requests.error_code[:LIVE] == INVALID_SPECULATION).any().item())
    assert bool((requests.generated_tokens[:LIVE][peer_mask] == 4).all().item())


def test_verify_stage3_and_complete_block_zero_residual_fp32_rounding():
    """Zero-residual positions with rho==1 and FP32 tolerance drift must never fail with OutValid=0."""
    dev = torch.device("cuda")
    WIDTH = 8
    WORDS = verification_summary_words(WIDTH)
    PLANE = WORDS // 4
    WORLD = 1
    B = 4096

    drafts = torch.full((B, WIDTH - 1), 7, dtype=torch.int64, device=dev)
    dvalid = torch.ones((B, WIDTH - 1), dtype=torch.bool, device=dev)
    tvalid = torch.ones((B, WIDTH), dtype=torch.bool, device=dev)
    slots = torch.arange(B, dtype=torch.int32, device=dev)
    gens = torch.ones(B, dtype=torch.int64, device=dev)
    live = torch.tensor([B], dtype=torch.int32, device=dev)
    stat = torch.ones(B, dtype=torch.int32, device=dev)
    seeds = torch.arange(1, B + 1, dtype=torch.int64, device=dev)
    rng_gen = torch.ones(B, dtype=torch.int64, device=dev)
    rng_off = torch.zeros(B, dtype=torch.int64, device=dev)
    out_toks = torch.empty((B, WIDTH), dtype=torch.int64, device=dev)
    out_prop = torch.empty((B,), dtype=torch.int32, device=dev)
    out_acc = torch.empty((B,), dtype=torch.int32, device=dev)
    out_off = torch.empty((B,), dtype=torch.int32, device=dev)
    out_val = torch.empty((B,), dtype=torch.bool, device=dev)
    out_inc = torch.empty((B,), dtype=torch.int32, device=dev)
    out_surv = torch.empty((B, 1), dtype=torch.float32, device=dev)
    dummy = torch.zeros((1,), dtype=torch.int32, device=dev)

    # Case A & A2: K=2, pos 0 has rho_1=1.0, pos 1 has m_1=0 & z_r[1]=-inf & p_1(d_1)=0.9992 < q_1(d_1)=1.0.
    sel_a = torch.zeros((B, WORLD, WORDS), dtype=torch.float32, device=dev)
    res_a = torch.zeros((B, WORLD, WORDS), dtype=torch.float32, device=dev)
    sel_a[:, 0, 0 * PLANE + 0] = 1.0
    sel_a[:, 0, 1 * PLANE + 0] = 1.0
    sel_a[:, 0, 2 * PLANE + 0] = 1.0
    sel_a[:, 0, 3 * PLANE + 0] = 1.0
    sel_a[:, 0, 0 * PLANE + 1] = 0.9992
    sel_a[:, 0, 1 * PLANE + 1] = 1.0
    sel_a[:, 0, 2 * PLANE + 1] = 0.9992
    sel_a[:, 0, 3 * PLANE + 1] = 1.0
    sel_a[:, 0, 2 * PLANE + 2] = 1.0
    res_a[:, 0, 1 * PLANE : 2 * PLANE] = -float("inf")
    res_a[:, 0, 0 * PLANE + 2] = 1.0
    res_a[:, 0, 1 * PLANE + 2] = 0.5
    res_a[:, 0, 2 * PLANE + 2] = torch.tensor(42, dtype=torch.int32, device=dev).view(torch.float32)
    tlim_a = torch.full((B,), 3, dtype=torch.int32, device=dev)

    res_a2 = res_a.clone()
    res_a2[:, 0, 0 * PLANE + 0] = 0.01
    res_a2[:, 0, 1 * PLANE + 0] = 0.25
    res_a2[:, 0, 2 * PLANE + 0] = torch.tensor(19, dtype=torch.int32, device=dev).view(torch.float32)

    # Case B: K=1, pos 0 has m_0=0, z_r[0]=-inf, p_0(d_0)=0.9992 < q_0(d_0)=1.0.
    sel_b = torch.zeros((B, WORLD, WORDS), dtype=torch.float32, device=dev)
    res_b = torch.zeros((B, WORLD, WORDS), dtype=torch.float32, device=dev)
    sel_b[:, 0, 0 * PLANE + 0] = 0.9992
    sel_b[:, 0, 1 * PLANE + 0] = 1.0
    sel_b[:, 0, 2 * PLANE + 0] = 0.9992
    sel_b[:, 0, 3 * PLANE + 0] = 1.0
    sel_b[:, 0, 2 * PLANE + 1] = 1.0
    res_b[:, 0, 1 * PLANE : 2 * PLANE] = -float("inf")
    res_b[:, 0, 0 * PLANE + 1] = 1.0
    res_b[:, 0, 1 * PLANE + 1] = 0.5
    res_b[:, 0, 2 * PLANE + 1] = torch.tensor(42, dtype=torch.int32, device=dev).view(torch.float32)
    tlim_b = torch.full((B,), 2, dtype=torch.int32, device=dev)

    for s_in, r_in, lim_in, exp_acc in (
        (sel_a, res_a, tlim_a, 2),
        (sel_a, res_a2, tlim_a, 2),
        (sel_b, res_b, tlim_b, 1),
    ):
        _verify_stage3_complete_kernel[(B,)](
            s_in, r_in, drafts, dvalid, tvalid, lim_in, dummy, dummy,
            slots, gens, live, gens, stat, seeds, rng_gen, rng_off,
            out_toks, out_prop, out_acc, out_off, out_val, out_inc, out_surv,
            VOCAB=1000, WIDTH=WIDTH, WORLD=WORLD, RANK_PAD=1, CAPACITY=B, BATCH=B,
            RUNNING_STATE=1, WORDS=WORDS, PLANE=PLANE, POS_PAD=8, RESERVATION=8,
            SURVIVAL=0, HAS_LIMITS=True, HAS_INDICES=False, PACKED_ROWS=0, num_warps=1,
        )
        assert bool(out_val.all().item()), "valid zero-residual distribution must not emit OutValid=0"
        assert bool((out_acc == exp_acc).all().item())

    # Forbidden draft token (p_0(d_0) == 0.0) must still be rejected deterministically (accepted == 0).
    sel_forb = sel_b.clone()
    sel_forb[:, 0, 0 * PLANE + 0] = 0.0
    sel_forb[:, 0, 2 * PLANE + 0] = 1.0
    res_forb = res_b.clone()
    res_forb[:, 0, 0 * PLANE + 0] = 1.0
    res_forb[:, 0, 1 * PLANE + 0] = 0.75
    res_forb[:, 0, 2 * PLANE + 0] = torch.tensor(99, dtype=torch.int32, device=dev).view(torch.float32)
    _verify_stage3_complete_kernel[(B,)](
        sel_forb, res_forb, drafts, dvalid, tvalid, tlim_b, dummy, dummy,
        slots, gens, live, gens, stat, seeds, rng_gen, rng_off,
        out_toks, out_prop, out_acc, out_off, out_val, out_inc, out_surv,
        VOCAB=1000, WIDTH=WIDTH, WORLD=WORLD, RANK_PAD=1, CAPACITY=B, BATCH=B,
        RUNNING_STATE=1, WORDS=WORDS, PLANE=PLANE, POS_PAD=8, RESERVATION=8,
        SURVIVAL=0, HAS_LIMITS=True, HAS_INDICES=False, PACKED_ROWS=0, num_warps=1,
    )
    assert bool(out_val.all().item())
    assert bool((out_acc == 0).all().item())
    assert bool((out_toks[:, 0] == 99).all().item())

    # Also test legacy _complete_block kernel on Case A & Case B.
    res_leg = torch.zeros((B, WIDTH, WORLD, WORDS), dtype=torch.float32, device=dev)
    res_leg[:, :, 0, 1] = -float("inf")
    res_leg[:, 2, 0, 0] = 1.0
    res_leg[:, 2, 0, 1] = 0.5
    res_leg[:, 2, 0, 2] = 42.0
    _complete_block[(B,)](
        sel_a, res_leg, drafts, dvalid, tvalid, tlim_a,
        slots, gens, live, gens, stat, seeds, rng_gen, rng_off,
        out_toks, out_prop, out_acc, out_off, out_val, out_inc, out_surv,
        VOCAB=1000, WIDTH=WIDTH, WORLD=WORLD, CAPACITY=B, BATCH=B, RUNNING=1,
        RANK_PAD=1, POSITIONS=8, WORDS=WORDS, RESERVATION=8,
        SURVIVAL=0, HAS_LIMITS=True, num_warps=1,
    )
    assert bool(out_val.all().item())
    assert bool((out_acc == 2).all().item())
    assert bool((out_toks[:, 2] == 42).all().item())

    res_leg_b = torch.zeros((B, WIDTH, WORLD, WORDS), dtype=torch.float32, device=dev)
    res_leg_b[:, :, 0, 1] = -float("inf")
    res_leg_b[:, 1, 0, 0] = 1.0
    res_leg_b[:, 1, 0, 1] = 0.5
    res_leg_b[:, 1, 0, 2] = 42.0
    _complete_block[(B,)](
        sel_b, res_leg_b, drafts, dvalid, tvalid, tlim_b,
        slots, gens, live, gens, stat, seeds, rng_gen, rng_off,
        out_toks, out_prop, out_acc, out_off, out_val, out_inc, out_surv,
        VOCAB=1000, WIDTH=WIDTH, WORLD=WORLD, CAPACITY=B, BATCH=B, RUNNING=1,
        RANK_PAD=1, POSITIONS=8, WORDS=WORDS, RESERVATION=8,
        SURVIVAL=0, HAS_LIMITS=True, num_warps=1,
    )
    assert bool(out_val.all().item())
    assert bool((out_acc == 1).all().item())
    assert bool((out_toks[:, 1] == 42).all().item())

    # Tiny non-empty residual at rho_1 == 1.0 (0 < m_1 <= 2^-24 and 0.625 * 2^-23):
    # (m_next + 1.0) - rho_next would cancel to 0.0 (or distort to 0.625), whereas
    # cancellation-free denom preserves exact h_0 == 1.0, OutValid == True, OutAccepted == 1.
    out_surv2 = torch.empty((B, 2), dtype=torch.float32, device=dev)
    for m_tiny in (2.0**-25, 0.625 * 2.0**-23):
        sel_tiny = torch.zeros((B, WORLD, WORDS), dtype=torch.float32, device=dev)
        res_tiny = torch.zeros((B, WORLD, WORDS), dtype=torch.float32, device=dev)
        sel_tiny[:, 0, 0 * PLANE + 0] = 0.5
        sel_tiny[:, 0, 1 * PLANE + 0] = 0.5
        sel_tiny[:, 0, 2 * PLANE + 0] = 1.0
        sel_tiny[:, 0, 3 * PLANE + 0] = 1.0
        sel_tiny[:, 0, 0 * PLANE + 1] = 0.0
        sel_tiny[:, 0, 1 * PLANE + 1] = m_tiny
        sel_tiny[:, 0, 2 * PLANE + 1] = 1.0
        sel_tiny[:, 0, 3 * PLANE + 1] = 1.0
        sel_tiny[:, 0, 2 * PLANE + 2] = 1.0
        res_tiny[:, 0, 1 * PLANE : 2 * PLANE] = -float("inf")
        res_tiny[:, 0, 0 * PLANE + 1] = m_tiny
        res_tiny[:, 0, 1 * PLANE + 1] = 0.5
        res_tiny[:, 0, 2 * PLANE + 1] = torch.tensor(37, dtype=torch.int32, device=dev).view(torch.float32)
        res_tiny[:, 0, 0 * PLANE + 2] = 1.0
        res_tiny[:, 0, 1 * PLANE + 2] = 0.5
        res_tiny[:, 0, 2 * PLANE + 2] = torch.tensor(42, dtype=torch.int32, device=dev).view(torch.float32)

        _verify_stage3_complete_kernel[(B,)](
            sel_tiny, res_tiny, drafts, dvalid, tvalid, tlim_a, dummy, dummy,
            slots, gens, live, gens, stat, seeds, rng_gen, rng_off,
            out_toks, out_prop, out_acc, out_off, out_val, out_inc, out_surv2,
            VOCAB=1000, WIDTH=WIDTH, WORLD=WORLD, RANK_PAD=1, CAPACITY=B, BATCH=B,
            RUNNING_STATE=1, WORDS=WORDS, PLANE=PLANE, POS_PAD=8, RESERVATION=8,
            SURVIVAL=2, HAS_LIMITS=True, HAS_INDICES=False, PACKED_ROWS=0, num_warps=1,
        )
        assert bool(out_val.all().item()), f"tiny residual m_1={m_tiny} must stay valid"
        assert bool((out_acc == 1).all().item()), f"tiny residual m_1={m_tiny} must accept 1 draft"
        assert bool((out_toks[:, 1] == 37).all().item())
        assert bool((out_surv2[:, 0] == 1.0).all().item()), f"tiny residual m_1={m_tiny} must keep exact survival 1.0"

        res_leg_tiny = torch.zeros((B, WIDTH, WORLD, WORDS), dtype=torch.float32, device=dev)
        res_leg_tiny[:, :, 0, 1] = -float("inf")
        res_leg_tiny[:, 1, 0, 0] = m_tiny
        res_leg_tiny[:, 1, 0, 1] = 0.5
        res_leg_tiny[:, 1, 0, 2] = 37.0
        res_leg_tiny[:, 2, 0, 0] = 1.0
        res_leg_tiny[:, 2, 0, 1] = 0.5
        res_leg_tiny[:, 2, 0, 2] = 42.0
        _complete_block[(B,)](
            sel_tiny, res_leg_tiny, drafts, dvalid, tvalid, tlim_a,
            slots, gens, live, gens, stat, seeds, rng_gen, rng_off,
            out_toks, out_prop, out_acc, out_off, out_val, out_inc, out_surv2,
            VOCAB=1000, WIDTH=WIDTH, WORLD=WORLD, CAPACITY=B, BATCH=B, RUNNING=1,
            RANK_PAD=1, POSITIONS=8, WORDS=WORDS, RESERVATION=8,
            SURVIVAL=2, HAS_LIMITS=True, num_warps=1,
        )
        assert bool(out_val.all().item()), f"legacy _complete_block tiny residual m_1={m_tiny} must stay valid"
        assert bool((out_acc == 1).all().item())
        assert bool((out_toks[:, 1] == 37).all().item())
        assert bool((out_surv2[:, 0] == 1.0).all().item())


def test_vocabulary_sampling_clamps_fp32_confidence_to_unit_interval():
    """2-stage FP32 rescaling of (sum, sum2) must never emit Confidence > 1.0."""
    dev = torch.device("cuda")
    M = 1024
    recs = torch.zeros((M, 2, 32), dtype=torch.float32, device=dev)
    recs[:, 0, 0] = -torch.linspace(0.01, 2.0, M, device=dev)
    recs[:, 0, 1] = 0.70710677
    recs[:, 0, 5] = 0.5
    recs[:, 1, 0] = 0.0

    off_t = torch.tensor([0], dtype=torch.int64, device=dev)
    norm_s = torch.empty((M, 4), dtype=torch.float32, device=dev)
    val = torch.empty((M,), dtype=torch.bool, device=dev)
    tok = torch.empty((M,), dtype=torch.int64, device=dev)
    conf = torch.empty((M,), dtype=torch.float32, device=dev)
    rlse = torch.empty((M,), dtype=torch.float32, device=dev)
    sl = torch.arange(M, dtype=torch.int32, device=dev)
    gn = torch.ones(M, dtype=torch.int64, device=dev)
    lv = torch.tensor([M], dtype=torch.int32, device=dev)
    st = torch.ones(M, dtype=torch.int32, device=dev)
    par = torch.zeros((M, 6), dtype=torch.float32, device=dev)
    par[:, 0] = 1.0
    par[:, 1] = 1.0
    tk = torch.zeros((M,), dtype=torch.int32, device=dev)
    tl_lim = torch.ones((M,), dtype=torch.int32, device=dev)
    sg = torch.ones((1,), dtype=torch.int32, device=dev)

    _finalize_distribution_stats[(M,)](
        off_t, recs, norm_s, val, tok, conf, rlse,
        sl, gn, lv, gn, st, par, tk, tl_lim, sg, tl_lim,
        LOCAL=256, VOCAB=512, WIDTH=1, STEP=0, WORLD=2, CAPACITY=M, BATCH=M,
        RUNNING=1, RANK_PAD=2, SAMPLE=True, HAS_LIMITS=False, HAS_CONFIDENCE=True,
        HAS_RAW_LSE=False, HAS_GATE=False, HAS_INDICES=False, PARAMETERS=6, REJECT_FILTERS=False,
        num_warps=1,
    )
    assert bool(val.all().item())
    assert bool(torch.isfinite(conf).all().item())
    assert float(conf.min().item()) >= 0.0
    assert float(conf.max().item()) <= 1.0

    # Also check _extract_and_stage_markov and _finish_distribution.
    conf2 = torch.empty((M,), dtype=torch.float32, device=dev)
    dummy_i64 = torch.zeros((M,), dtype=torch.int64, device=dev)
    dummy_emb = torch.zeros((512, 1), dtype=torch.bfloat16, device=dev)
    dummy_staged = torch.zeros((M, 1), dtype=torch.bfloat16, device=dev)
    _extract_and_stage_markov[(M,)](
        recs, val, tok, dummy_i64, dummy_i64, dummy_emb,
        sl, gn, lv, gn, st, dummy_staged, off_t, norm_s, conf2, par,
        tl_lim, sg, tk,
        VOCAB=512, WIDTH=1, STEP=0, WORLD=2, CAPACITY=M, BATCH=M, RUNNING=1,
        RANK_PAD=2, STAGE_NEXT=False, RANK=1, EMBED_PAD=1, LOCAL=256,
        WRITE_NORM_STATS=True, HAS_CONFIDENCE=True, HAS_LIMITS=False, HAS_GATE=False,
        PARAMETERS=6, REJECT_FILTERS=False, num_warps=1,
    )
    assert float(conf2.min().item()) >= 0.0 and float(conf2.max().item()) <= 1.0

    scores = torch.zeros((M, 256), dtype=torch.float32, device=dev)
    masses = torch.empty((M, 1), dtype=torch.float32, device=dev)
    conf3 = torch.empty((M,), dtype=torch.float32, device=dev)
    _finish_distribution[(1, M)](
        off_t, scores, recs, val, tok, masses, conf3, rlse,
        sl, gn, lv, gn, st, par, tk, tl_lim, sg, sl, tl_lim,
        LOCAL=256, VOCAB=512, WIDTH=1, STEP=0, WORLD=2, CAPACITY=M, BATCH=M,
        RUNNING=1, SAMPLE=True, BLOCK=256, BLOCKS=1, RANK_PAD=2,
        HAS_MASSES=True, HAS_CONFIDENCE=True, HAS_RAW_LSE=False, HAS_LIMITS=False,
        HAS_GATE=False, HAS_INDICES=False, PARAMETERS=6, REJECT_FILTERS=False, PACKED_ROWS=0,
        num_warps=4,
    )
    assert float(conf3.min().item()) >= 0.0 and float(conf3.max().item()) <= 1.0
