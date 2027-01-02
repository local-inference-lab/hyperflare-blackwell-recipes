# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU regression tests for packed-speculation ERROR-slot isolation, zero-residual verification, and FP32 confidence clamping."""

from __future__ import annotations

from dataclasses import dataclass
import inspect
from types import SimpleNamespace

import torch

from ignition.components.sampling import ERROR, FINISHED, RUNNING
from hyperflare_recipes.components.packed_speculation import (
    PreparedPackedSpeculativeRound,
    _packed_round_prologue_kernel,
)
from hyperflare_recipes.components.vocabulary_sampling import (
    _complete_block,
    _extract_and_stage_markov,
    _finalize_distribution_stats,
    _finish_distribution,
    _finish_distribution_batched,
    _verify_stage3_complete_kernel,
    _write_tc_summary_or_tp1,
    _write_tp1_direct_scalar,
)
from tests.components.causal_prefix_oracle import allocate as oracle_allocate


def test_packed_speculation_prologues_exclude_error_status():
    """All packed-speculation prologue paths must exclude both FINISHED (2) and ERROR (3) slots."""
    from hyperflare_recipes.recipes.deepseek41 import reference_speculation, staged

    for obj, label in (
        (_packed_round_prologue_kernel.fn, "_packed_round_prologue_kernel"),
        (PreparedPackedSpeculativeRound.__call__, "PreparedPackedSpeculativeRound.__call__"),
        (staged._PackedProposalStage.__call__, "deepseek41.staged._PackedProposalStage.__call__"),
        (reference_speculation.ReferenceSpeculation._run, "deepseek41.reference_speculation.ReferenceSpeculation._run"),
    ):
        src = inspect.getsource(obj)
        assert "== 2" in src and "== 3" in src, (
            f"{label} must exclude both FINISHED (== 2) and ERROR (== 3) slots from submitted"
        )


def test_eager_packed_speculative_round_excludes_error_slot_on_cpu():
    """Running PreparedPackedSpeculativeRound on CPU with a same-gen ERROR (status==3) slot keeps all peers admitted."""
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


def test_block_verification_and_confidence_clamp_contracts():
    """Verify zero-residual unit-rho guards and [0, 1] confidence clamping across all sampling kernels."""
    for kernel in (_verify_stage3_complete_kernel, _complete_block):
        src = inspect.getsource(kernel.fn)
        assert "zero_res_unit_rho" in src, f"{kernel.fn.__name__} missing zero_res_unit_rho FP32 drift guard"
        assert "denom > 0.0), 1.0)" not in src, f"{kernel.fn.__name__} must not fall back to 1.0 on empty residual"

    for kernel in (
        _write_tp1_direct_scalar,
        _write_tc_summary_or_tp1,
        _finish_distribution,
        _finalize_distribution_stats,
        _extract_and_stage_markov,
        _finish_distribution_batched,
    ):
        src = inspect.getsource(kernel.fn)
        assert "tl.minimum(tl.maximum(tl.math.div_rn(" in src, (
            f"{kernel.fn.__name__} must clamp FP32 confidence to [0.0, 1.0]"
        )
