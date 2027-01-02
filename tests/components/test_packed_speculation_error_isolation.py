# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU regression tests for packed-speculation ERROR-slot isolation, zero-residual verification, and FP32 confidence clamping."""

from __future__ import annotations

from dataclasses import dataclass
import inspect
import os
from pathlib import Path
import re
import subprocess
import sys
from types import SimpleNamespace

import torch

from ignition.components.sampling import ERROR, FINISHED, RUNNING
from hyperflare_recipes.components.packed_speculation import (
    PreparedPackedSpeculativeRound,
    _packed_round_prologue_kernel,
)


def test_packed_speculation_prologues_exclude_error_status():
    """All packed-speculation prologue paths must exclude both FINISHED (2) and ERROR (3) slots."""
    from hyperflare_recipes.recipes.deepseek41 import reference_speculation, staged

    combined_mask = re.compile(r"\([^)]*==\s*2\)\s*\|\s*\([^)]*==\s*3\)")
    for obj, label in (
        (_packed_round_prologue_kernel.fn, "_packed_round_prologue_kernel"),
        (PreparedPackedSpeculativeRound.__call__, "PreparedPackedSpeculativeRound.__call__"),
        (staged._PackedProposalStage.__call__, "deepseek41.staged._PackedProposalStage.__call__"),
        (reference_speculation.ReferenceSpeculation._run, "deepseek41.reference_speculation.ReferenceSpeculation._run"),
    ):
        src = inspect.getsource(obj)
        assert combined_mask.search(src), (
            f"{label} must exclude both FINISHED (== 2) and ERROR (== 3) in the combined finished mask"
        )


def test_eager_packed_speculative_round_excludes_error_slot_on_cpu():
    """Running PreparedPackedSpeculativeRound on CPU with a same-gen ERROR (status==3) slot keeps all peers admitted."""
    from tests.components.causal_prefix_oracle import allocate as oracle_allocate
    B, CAP, DEPTH, CAP_TOKENS = 8, 8, 7, 32
    WIDTH = DEPTH + 1
    LIVE = 6
    ERROR_SLOT = 2
    FINISHED_SLOT = 4

    row_slots = torch.arange(B, dtype=torch.int32)
    row_gens = torch.ones(B, dtype=torch.int64)
    live_rows = torch.tensor([LIVE], dtype=torch.int32)
    prefix_limits = torch.full((B,), WIDTH, dtype=torch.int32)
    query_lengths = torch.zeros((B,), dtype=torch.int32)

    req_gen = torch.ones(CAP, dtype=torch.int64)
    req_status = torch.full((CAP,), RUNNING, dtype=torch.int32)
    req_status[ERROR_SLOT] = ERROR
    req_status[FINISHED_SLOT] = FINISHED

    @dataclass
    class _StubProposal:
        candidates: torch.Tensor
        confidence: torch.Tensor
        active: torch.Tensor
        before: torch.Tensor
        early_embed_prefetched: bool = False

    observed = {}

    class _StubSource:
        def __init__(self):
            self.batch = B
            self.width = WIDTH
            self.probability_shape = (B, DEPTH, 4)
            self.owner = SimpleNamespace(
                inputs=SimpleNamespace(
                    row_slot_ids=row_slots,
                    row_generations=row_gens,
                    live_rows=live_rows,
                    query_lengths=query_lengths,
                    request_state_rows=torch.arange(B, dtype=torch.int32),
                ),
                requests=SimpleNamespace(
                    capacity=CAP,
                    generation=req_gen,
                    status=req_status,
                ),
                frame=torch.tensor([0], dtype=torch.int32),
                session=None,
            )

        def propose(self, *, advance_rng=False, probabilities=None, defer_early_embed_prefetch=False):
            active = (torch.arange(B) < LIVE) & (req_status == RUNNING)
            return _StubProposal(
                candidates=torch.zeros((B, WIDTH), dtype=torch.int64),
                confidence=torch.full((B, DEPTH), 0.9, dtype=torch.float32),
                active=active,
                before=torch.zeros((B,), dtype=torch.int32),
                early_embed_prefetched=False,
            )

        def commit_draft_rng(self, *, proposal=None):
            pass

    class _StubTarget:
        width = WIDTH
        target_token_capacity = CAP_TOKENS
        supports_early_engram_publish = False

        def verify(self, admitted, *, probabilities=None, proposal=None, prepublished_raw_history=None):
            observed["admitted"] = admitted.clone()
            observed["q_lengths"] = query_lengths.clone()
            observed["proposal_active"] = proposal.active.clone()
            return "verified"

    def _cpu_oracle_allocator(confidence, slots, submitted, source_valid, limits, out_lengths):
        observed["submitted"] = submitted.clone()
        observed["source_valid"] = source_valid.clone()
        lengths, adm = oracle_allocate(
            confidence.tolist(),
            slots.tolist(),
            submitted.tolist(),
            source_valid.tolist(),
            limits.tolist(),
            CAP_TOKENS,
            CAP,
        )
        out_lengths.copy_(torch.tensor(lengths, dtype=torch.int32))
        return torch.tensor(adm, dtype=torch.bool)

    conf_out = torch.zeros((2, CAP, DEPTH), dtype=torch.float32)

    rnd = object.__new__(PreparedPackedSpeculativeRound)
    rnd.source = _StubSource()
    rnd.target = _StubTarget()
    rnd.prefix_limits = prefix_limits
    rnd.confidence_head = None
    rnd.confidence_output = conf_out
    rnd.allocator = _cpu_oracle_allocator
    rnd.broadcast = None
    rnd.validation = None
    rnd.fuse_decode_prologue = False
    rnd.fused_gather = False
    rnd.early_engram_publish = False
    rnd.on_tokens_ready = None

    # Confirm the oracle contract itself would fail-close the whole cohort if ERROR_SLOT stayed submitted.
    bad_submitted = [row < LIVE and row != FINISHED_SLOT for row in range(B)]
    bad_source_valid = [row < LIVE and row not in (ERROR_SLOT, FINISHED_SLOT) for row in range(B)]
    bad_lengths, bad_adm = oracle_allocate(
        [[0.9] * DEPTH for _ in range(B)], list(range(B)), bad_submitted, bad_source_valid, [WIDTH] * B, CAP_TOKENS, CAP
    )
    assert not any(bad_adm) and sum(bad_lengths) == 0

    # Exercise the patched eager path: ERROR_SLOT is excluded from submitted so all 4 running peers proceed.
    result = rnd()
    assert result == "verified"

    assert not bool(observed["submitted"][ERROR_SLOT].item())
    assert not bool(observed["submitted"][FINISHED_SLOT].item())
    admitted = observed["admitted"]
    q_len = observed["q_lengths"]
    assert not bool(admitted[ERROR_SLOT].item())
    assert not bool(admitted[FINISHED_SLOT].item())
    assert int(admitted[:LIVE].sum().item()) == 4
    assert int(q_len[ERROR_SLOT].item()) == 0
    assert int(q_len[FINISHED_SLOT].item()) == 0
    assert int((q_len[:LIVE] > 0).sum().item()) == 4
    assert int(q_len[:LIVE].sum().item()) == CAP_TOKENS
    assert float(conf_out[0, ERROR_SLOT].abs().max().item()) == 0.0
    assert float(conf_out[0, FINISHED_SLOT].abs().max().item()) == 0.0


def test_triton_kernels_error_isolation_verification_and_confidence_on_cpu_interpreter():
    """Run Triton kernels directly on CPU via TRITON_INTERPRET=1 for ERROR prologue, zero/tiny residual verify, and confidence clamping."""
    repo_root = str(Path(__file__).resolve().parents[2])
    env = dict(os.environ, TRITON_INTERPRET="1", CUDA_VISIBLE_DEVICES="")
    existing_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{repo_root}{os.pathsep}{existing_pp}" if existing_pp else repo_root
    result = subprocess.run(
        [sys.executable, str(Path(__file__).resolve()), "interpret"],
        env=env,
        text=True,
        capture_output=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def _run_cpu_interpreter_cases():
    from hyperflare_recipes.components import vocabulary_sampling as v
    from hyperflare_recipes.components.speculation import TARGET_RNG_DOMAIN

    # Triton's CPU interpreter cannot combine tensor wrappers with global constexpr wrappers.
    v._TARGET_DOMAIN = TARGET_RNG_DOMAIN

    # 1. _packed_round_prologue_kernel excludes both FINISHED (2) and ERROR (3).
    B, CAP = 16, 16
    row_slots = torch.arange(B, dtype=torch.int32)
    row_gens = torch.ones(B, dtype=torch.int64)
    live_rows = torch.tensor([10], dtype=torch.int32)
    req_gen = torch.ones(CAP, dtype=torch.int64)
    req_status = torch.full((CAP,), RUNNING, dtype=torch.int32)
    req_status[3] = ERROR
    req_status[7] = FINISHED
    prefix_lim = torch.full((B,), 8, dtype=torch.int32)
    slots_out = torch.empty((B,), dtype=torch.int64)
    submitted_out = torch.empty((B,), dtype=torch.bool)
    q_lengths = torch.empty((B,), dtype=torch.int32)
    _packed_round_prologue_kernel[(1,)](
        row_slots, row_gens, live_rows, req_gen, req_status, prefix_lim,
        slots_out, submitted_out, q_lengths,
        B=B, CAPACITY=CAP, BLOCK_B=16,
    )
    assert not bool(submitted_out[3].item())
    assert not bool(submitted_out[7].item())
    assert int(submitted_out[:10].sum().item()) == 8

    # 2. _verify_stage3_complete_kernel and _complete_block: zero-residual unit-rho AND tiny non-empty residuals.
    WIDTH = 8
    WORDS = v.verification_summary_words(WIDTH)
    PLANE = WORDS // 4
    WORLD = 1
    NB = 8
    drafts = torch.full((NB, WIDTH - 1), 7, dtype=torch.int64)
    dvalid = torch.ones((NB, WIDTH - 1), dtype=torch.bool)
    tvalid = torch.ones((NB, WIDTH), dtype=torch.bool)
    slots = torch.arange(NB, dtype=torch.int32)
    gens = torch.ones(NB, dtype=torch.int64)
    live = torch.tensor([NB], dtype=torch.int32)
    stat = torch.ones(NB, dtype=torch.int32)
    seeds = torch.arange(1, NB + 1, dtype=torch.int64)
    rng_gen = torch.ones(NB, dtype=torch.int64)
    rng_off = torch.zeros(NB, dtype=torch.int64)
    out_toks = torch.empty((NB, WIDTH), dtype=torch.int64)
    out_prop = torch.empty((NB,), dtype=torch.int32)
    out_acc = torch.empty((NB,), dtype=torch.int32)
    out_off = torch.empty((NB,), dtype=torch.int32)
    out_val = torch.empty((NB,), dtype=torch.bool)
    out_inc = torch.empty((NB,), dtype=torch.int32)
    out_surv2 = torch.empty((NB, 2), dtype=torch.float32)
    dummy = torch.zeros((1,), dtype=torch.int32)
    tlim_a = torch.full((NB,), 3, dtype=torch.int32)

    # Zero-residual Case A: rho_1=1.0, pos 1 has m_1=0, p_1(d_1)=0.9992 < q_1(d_1)=1.0.
    sel_a = torch.zeros((NB, WORLD, WORDS), dtype=torch.float32)
    res_a = torch.zeros((NB, WORLD, WORDS), dtype=torch.float32)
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
    res_a[:, 0, 2 * PLANE + 2] = torch.tensor(42, dtype=torch.int32).view(torch.float32)

    v._verify_stage3_complete_kernel[(NB,)](
        sel_a, res_a, drafts, dvalid, tvalid, tlim_a, dummy, dummy,
        slots, gens, live, gens, stat, seeds, rng_gen, rng_off,
        out_toks, out_prop, out_acc, out_off, out_val, out_inc, out_surv2,
        VOCAB=1000, WIDTH=WIDTH, WORLD=WORLD, RANK_PAD=1, CAPACITY=NB, BATCH=NB,
        RUNNING_STATE=1, WORDS=WORDS, PLANE=PLANE, POS_PAD=8, RESERVATION=8,
        SURVIVAL=2, HAS_LIMITS=True, HAS_INDICES=False, PACKED_ROWS=0,
    )
    assert bool(out_val.all().item())
    assert bool((out_acc == 2).all().item())

    # Tiny non-empty residual at rho_1 == 1.0 (m_1 = 2^-25 and 0.625 * 2^-23): cancellation-free denom keeps h_0 == 1.0.
    for m_tiny in (2.0**-25, 0.625 * 2.0**-23):
        sel_tiny = torch.zeros((NB, WORLD, WORDS), dtype=torch.float32)
        res_tiny = torch.zeros((NB, WORLD, WORDS), dtype=torch.float32)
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
        res_tiny[:, 0, 2 * PLANE + 1] = torch.tensor(37, dtype=torch.int32).view(torch.float32)
        res_tiny[:, 0, 0 * PLANE + 2] = 1.0
        res_tiny[:, 0, 1 * PLANE + 2] = 0.5
        res_tiny[:, 0, 2 * PLANE + 2] = torch.tensor(42, dtype=torch.int32).view(torch.float32)

        v._verify_stage3_complete_kernel[(NB,)](
            sel_tiny, res_tiny, drafts, dvalid, tvalid, tlim_a, dummy, dummy,
            slots, gens, live, gens, stat, seeds, rng_gen, rng_off,
            out_toks, out_prop, out_acc, out_off, out_val, out_inc, out_surv2,
            VOCAB=1000, WIDTH=WIDTH, WORLD=WORLD, RANK_PAD=1, CAPACITY=NB, BATCH=NB,
            RUNNING_STATE=1, WORDS=WORDS, PLANE=PLANE, POS_PAD=8, RESERVATION=8,
            SURVIVAL=2, HAS_LIMITS=True, HAS_INDICES=False, PACKED_ROWS=0,
        )
        assert bool(out_val.all().item())
        assert bool((out_acc == 1).all().item())
        assert bool((out_toks[:, 1] == 37).all().item())
        assert bool((out_surv2[:, 0] == 1.0).all().item())

        res_leg_tiny = torch.zeros((NB, WIDTH, WORLD, WORDS), dtype=torch.float32)
        res_leg_tiny[:, :, 0, 1] = -float("inf")
        res_leg_tiny[:, 1, 0, 0] = m_tiny
        res_leg_tiny[:, 1, 0, 1] = 0.5
        res_leg_tiny[:, 1, 0, 2] = 37.0
        res_leg_tiny[:, 2, 0, 0] = 1.0
        res_leg_tiny[:, 2, 0, 1] = 0.5
        res_leg_tiny[:, 2, 0, 2] = 42.0
        v._complete_block[(NB,)](
            sel_tiny, res_leg_tiny, drafts, dvalid, tvalid, tlim_a,
            slots, gens, live, gens, stat, seeds, rng_gen, rng_off,
            out_toks, out_prop, out_acc, out_off, out_val, out_inc, out_surv2,
            VOCAB=1000, WIDTH=WIDTH, WORLD=WORLD, CAPACITY=NB, BATCH=NB, RUNNING=1,
            RANK_PAD=1, POSITIONS=8, WORDS=WORDS, RESERVATION=8,
            SURVIVAL=2, HAS_LIMITS=True,
        )
        assert bool(out_val.all().item())
        assert bool((out_acc == 1).all().item())
        assert bool((out_toks[:, 1] == 37).all().item())
        assert bool((out_surv2[:, 0] == 1.0).all().item())

    # 3. _finalize_distribution_stats clamps 2-stage FP32 rescaling confidence to [0.0, 1.0].
    M = 64
    recs = torch.zeros((M, 2, 32), dtype=torch.float32)
    recs[:, 0, 0] = -torch.linspace(0.01, 2.0, M)
    recs[:, 0, 1] = 0.70710677
    recs[:, 0, 5] = 0.5
    recs[:, 1, 0] = 0.0
    off_t = torch.tensor([0], dtype=torch.int64)
    norm_s = torch.empty((M, 4), dtype=torch.float32)
    val = torch.empty((M,), dtype=torch.bool)
    tok = torch.empty((M,), dtype=torch.int64)
    conf = torch.empty((M,), dtype=torch.float32)
    rlse = torch.empty((M,), dtype=torch.float32)
    sl = torch.arange(M, dtype=torch.int32)
    gn = torch.ones(M, dtype=torch.int64)
    lv = torch.tensor([M], dtype=torch.int32)
    st = torch.ones(M, dtype=torch.int32)
    par = torch.zeros((M, 6), dtype=torch.float32)
    par[:, 0] = 1.0
    par[:, 1] = 1.0
    tk = torch.zeros((M,), dtype=torch.int32)
    tl_lim = torch.ones((M,), dtype=torch.int32)
    sg = torch.ones((1,), dtype=torch.int32)
    v._finalize_distribution_stats[(M,)](
        off_t, recs, norm_s, val, tok, conf, rlse,
        sl, gn, lv, gn, st, par, tk, tl_lim, sg, tl_lim,
        LOCAL=256, VOCAB=512, WIDTH=1, STEP=0, WORLD=2, CAPACITY=M, BATCH=M,
        RUNNING=1, RANK_PAD=2, SAMPLE=True, HAS_LIMITS=False, HAS_CONFIDENCE=True,
        HAS_RAW_LSE=False, HAS_GATE=False, HAS_INDICES=False, PARAMETERS=6, REJECT_FILTERS=False,
    )
    assert bool(val.all().item())
    assert bool(torch.isfinite(conf).all().item())
    assert float(conf.min().item()) >= 0.0 and float(conf.max().item()) <= 1.0


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "interpret":
        _run_cpu_interpreter_cases()
