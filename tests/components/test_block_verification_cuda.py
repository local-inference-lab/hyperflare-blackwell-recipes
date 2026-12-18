# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CUDA parity, marginal convergence, and CUDAGraph replay tests for joint block verification."""

import os

import pytest
import torch

from hyperflare_recipes.components.block_verification import (
    compute_exact_block_budgets,
    verify_joint_block,
)
from hyperflare_recipes.components.speculation import (
    PreparedStochasticVerification,
    SpeculativeRngState,
)
from ignition.components.sampling import DeviceRequestState, RequestAdmission
from ignition.preparation.compilation import compile_forward

pytestmark = pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1",
    reason="requires FLARE_RUN_CUDA_TESTS=1 and an assigned GPU",
)


def _request_state(batch: int, vocab: int, device: torch.device) -> DeviceRequestState:
    state = DeviceRequestState.allocate(device, vocab_size=vocab, capacity=batch)
    for slot in range(batch):
        state.admit(
            slot,
            RequestAdmission(
                generation=slot + 1,
                seed=101 + slot * 37,
                max_new_tokens=128,
                temperature=1.0,
                top_k=0,
                top_p=1.0,
                eos_token_ids=(),
            ),
            [1, 2],
            consumed_tokens=2,
        )
    return state


def test_verify_joint_block_monte_carlo_marginal_parity_and_acceptance_gain():
    """Empirical trajectory distribution on GPU converges to target PMF while beating token-wise SD."""
    device = torch.device("cuda", 0)
    gen = torch.Generator(device="cpu").manual_seed(2026)
    v = 4
    k = 3
    p0 = torch.softmax(torch.randn((v,), generator=gen) * 1.4, dim=-1)
    q0 = torch.softmax(torch.randn((v,), generator=gen) * 1.1, dim=-1)
    p1 = torch.softmax(torch.randn((v, v), generator=gen) * 1.4, dim=-1)
    q1 = torch.softmax(torch.randn((v, v), generator=gen) * 1.1, dim=-1)
    p2 = torch.softmax(torch.randn((v, v, v), generator=gen) * 1.4, dim=-1)
    q2 = torch.softmax(torch.randn((v, v, v), generator=gen) * 1.1, dim=-1)
    p_bonus = torch.softmax(torch.randn((v,), generator=gen), dim=-1)

    p_true = p0[:, None, None] * p1[:, :, None] * p2

    # Simulate B=8 rows x 2048 rounds = 16,384 independent drafted paths on GPU.
    batch = 8
    rounds = 2048
    total = batch * rounds
    counts = torch.zeros((v, v, v), dtype=torch.float64)
    accepted_sum = 0.0

    indep_acc = torch.zeros((batch,), dtype=torch.int32, device=device)
    emitted = torch.zeros((batch,), dtype=torch.int32, device=device)
    seed = torch.arange(1, batch + 1, dtype=torch.int64, device=device) * 9973

    for r in range(rounds):
        x0 = torch.multinomial(q0.expand(batch, v), 1, generator=gen).squeeze(-1)
        x1 = torch.multinomial(q1[x0], 1, generator=gen).squeeze(-1)
        x2 = torch.multinomial(q2[x0, x1], 1, generator=gen).squeeze(-1)
        draft_ids = torch.stack((x0, x1, x2), dim=-1).to(device=device, dtype=torch.int32).contiguous()
        dp = torch.stack((q0.expand(batch, v), q1[x0], q2[x0, x1]), dim=1).to(device=device, dtype=torch.float32).contiguous()
        tp = torch.stack((p0.expand(batch, v), p1[x0], p2[x0, x1], p_bonus.expand(batch, v)), dim=1).to(
            device=device, dtype=torch.float32
        ).contiguous()
        offset = torch.full((batch,), r * 16, dtype=torch.int64, device=device)
        out_tokens = verify_joint_block(dp, draft_ids, tp, indep_acc, emitted, seed, offset).cpu()
        acc_cpu = emitted.cpu()
        accepted_sum += float(acc_cpu.sum().item())

        for b_idx in range(batch):
            l_acc = int(acc_cpu[b_idx].item())
            y0 = int(out_tokens[b_idx, 0].item())
            if l_acc >= 3:
                y1 = int(out_tokens[b_idx, 1].item())
                y2 = int(out_tokens[b_idx, 2].item())
            elif l_acc == 2:
                y1 = int(out_tokens[b_idx, 1].item())
                y2 = int(out_tokens[b_idx, 2].item())
            elif l_acc == 1:
                y1 = int(out_tokens[b_idx, 1].item())
                y2 = int(torch.multinomial(p2[y0, y1], 1, generator=gen).item())
            else:
                y1 = int(torch.multinomial(p1[y0], 1, generator=gen).item())
                y2 = int(torch.multinomial(p2[y0, y1], 1, generator=gen).item())
            counts[y0, y1, y2] += 1.0

    empirical_pmf = counts / float(total)
    tv = 0.5 * float((empirical_pmf - p_true.double()).abs().sum().item())
    e_token_sd = float(
        torch.minimum(p0, q0).sum()
        + (torch.minimum(p0, q0)[:, None] * torch.minimum(p1, q1)).sum()
        + (torch.minimum(p0, q0)[:, None, None] * torch.minimum(p1, q1)[:, :, None] * torch.minimum(p2, q2)).sum()
    )
    assert tv < 0.03, f"expected empirical 64-cell PMF TV < 0.03 at N={total}, got {tv}"
    assert (accepted_sum / float(total)) > e_token_sd


@pytest.mark.parametrize("vocab", [257, 4096])
@torch.no_grad()
def test_prepared_stochastic_verification_joint_block_compiled_cudagraph_replay(vocab):
    """Compiled and captured PreparedStochasticVerification replays with zero steady-state allocations."""
    device = torch.device("cuda", 0)
    batch = 4
    width = 5  # K = 4 draft tokens
    state = _request_state(batch=batch, vocab=vocab, device=device)
    rng = SpeculativeRngState.allocate(device, capacity=batch)
    rng.generation.copy_(state.generation)
    slots = torch.arange(batch, dtype=torch.int32, device=device)
    generations = state.generation.clone()
    # Mark final row inactive (live_rows = 3 < batch = 4) and apply token_limits on row 2.
    live_rows = torch.tensor([3], dtype=torch.int32, device=device)
    token_limits = torch.tensor([5, 5, 3, 5], dtype=torch.int32, device=device)

    gen = torch.Generator(device=device).manual_seed(77)
    draft_probs = torch.softmax(torch.randn((batch, width - 1, vocab), device=device, generator=gen), dim=-1)
    target_probs = torch.softmax(torch.randn((batch, width, vocab), device=device, generator=gen), dim=-1)
    draft_ids = torch.randint(0, vocab, (batch, width - 1), device=device, generator=gen, dtype=torch.int64)

    # Sanity-check budget computation on GPU tensors.
    c_buf, m_buf, alpha_buf = compute_exact_block_budgets(draft_probs, draft_ids, target_probs)
    assert c_buf.shape == (batch, width - 1)
    assert torch.all((c_buf >= 0.0) & (c_buf <= 1.0))
    assert torch.all((m_buf >= 0.0) & (m_buf <= 1.0 + 1e-5))
    assert torch.all((alpha_buf >= 0.0) & (alpha_buf <= 1.0))

    verifier = PreparedStochasticVerification(
        draft_probs.clone(),
        draft_ids,
        target_probs.clone(),
        state,
        slots,
        generations,
        live_rows,
        rng=rng,
        token_limits=token_limits,
        joint_block_verification=True,
        joint_block_max_batch=8,
    )
    verifier.prepare()
    bound_out = verifier()
    assert bound_out.valid.tolist() == [True, True, True, False]

    verifier.functional()
    scratch = {
        name: torch.empty(shape, device=device, dtype=dtype)
        for name, (shape, dtype) in PreparedStochasticVerification.scratch_layout(
            batch, width, vocab, consume_inputs=True
        ).items()
    }
    q_in = draft_probs.clone()
    p_in = target_probs.clone()
    q_valid = torch.ones((batch, width - 1), dtype=torch.bool, device=device)
    p_valid = torch.ones((batch, width), dtype=torch.bool, device=device)
    out_buf = {name: torch.empty_like(tensor) for name, tensor in vars(bound_out).items()}

    def forward():
        res = verifier.run(
            scratch,
            q_in,
            p_in,
            p_valid,
            drafts=draft_ids,
            draft_valid=q_valid,
            disjoint=True,
            consume_inputs=True,
        )
        for name, tensor in out_buf.items():
            tensor.copy_(getattr(res, name))

    torch._dynamo.reset()
    compiled = compile_forward(forward)
    q_in.copy_(draft_probs)
    p_in.copy_(target_probs)
    compiled()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    q_in.copy_(draft_probs)
    p_in.copy_(target_probs)
    with torch.cuda.graph(graph):
        compiled()

    q_in.copy_(draft_probs)
    p_in.copy_(target_probs)
    torch.cuda.synchronize()
    before = torch.cuda.memory_stats(device)
    for step in range(5):
        rng.target_offset.fill_(step * verifier.draw_reservation)
        q_in.copy_(draft_probs)
        p_in.copy_(target_probs)
        graph.replay()
    torch.cuda.synchronize()
    after = torch.cuda.memory_stats(device)
    assert before["allocation.all.allocated"] == after["allocation.all.allocated"]

    assert out_buf["valid"].tolist() == [True, True, True, False]
    # Inactive row 3 must emit 0 tokens and fill token_ids with -1.
    assert int(out_buf["accepted_drafts"][3].item()) == 0
    assert int(out_buf["proposed_count"][3].item()) == 0
    assert torch.all(out_buf["token_ids"][3] == -1)
    # Row 2 has token_limits=3 -> offered_drafts=2, accepted_drafts <= 2.
    assert int(out_buf["offered_drafts"][2].item()) == 2
    assert 0 <= int(out_buf["accepted_drafts"][2].item()) <= 2
    for row in range(3):
        prop = int(out_buf["proposed_count"][row].item())
        acc = int(out_buf["accepted_drafts"][row].item())
        assert prop == acc + 1
        if acc > 0:
            assert torch.equal(out_buf["token_ids"][row, :acc], draft_ids[row, :acc])
        assert 0 <= int(out_buf["token_ids"][row, acc].item()) < vocab
    graph.reset()
