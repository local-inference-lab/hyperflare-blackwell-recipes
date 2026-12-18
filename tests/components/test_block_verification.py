# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Analytical marginal-preservation and contract tests for joint block verification."""

import numpy as np
import pytest
import torch

from hyperflare_recipes.components.block_verification import (
    compute_exact_block_budgets,
    should_use_block_verification,
    verify_joint_block,
)
from hyperflare_recipes.components.speculation import (
    PreparedStochasticVerification,
    SpeculativeRngState,
)
from ignition.components.sampling import DeviceRequestState, RequestAdmission


def _request_state(batch: int = 2, vocab: int = 64) -> DeviceRequestState:
    state = DeviceRequestState.allocate("cpu", vocab_size=vocab, capacity=batch)
    for slot in range(batch):
        state.admit(
            slot,
            RequestAdmission(
                generation=slot + 1,
                seed=17 + slot,
                max_new_tokens=32,
                temperature=1.0,
                top_k=0,
                top_p=1.0,
                eos_token_ids=(),
            ),
            [1, 2],
            consumed_tokens=2,
        )
    return state


def test_regime_gate_defaults_and_custom_max_batch():
    assert should_use_block_verification(batch_size=1, draft_depth=5)
    assert should_use_block_verification(batch_size=8, draft_depth=2)
    assert not should_use_block_verification(batch_size=16, draft_depth=5)
    assert not should_use_block_verification(batch_size=1, draft_depth=1)
    assert not should_use_block_verification(batch_size=0, draft_depth=4)
    assert should_use_block_verification(batch_size=16, draft_depth=3, max_batch=16)

    with pytest.raises(ValueError, match="max_batch"):
        should_use_block_verification(batch_size=1, draft_depth=2, max_batch=0)
    with pytest.raises(ValueError, match="max_batch"):
        should_use_block_verification(batch_size=1, draft_depth=2, max_batch=True)


def test_exact_tv_zero_analytical_k3_markov_chain():
    """Exhaustively enumerate all V^3 trajectories to prove induced joint PMF matches target PMF."""
    rng = np.random.default_rng(123)
    v = 3
    p0 = rng.dirichlet(np.ones(v))
    q0 = rng.dirichlet(np.ones(v))
    p1 = rng.dirichlet(np.ones(v), size=v)
    q1 = rng.dirichlet(np.ones(v), size=v)
    p2 = rng.dirichlet(np.ones(v), size=(v, v))
    q2 = rng.dirichlet(np.ones(v), size=(v, v))
    p_true = p0[:, None, None] * p1[:, :, None] * p2

    p_ind = np.zeros((v, v, v))
    m0 = float(np.minimum(p0, q0).sum())
    res0 = np.maximum(0.0, p0 - q0) / max(1.0 - m0, 1e-30)

    e_bv = 0.0
    for x0 in range(v):
        for x1 in range(v):
            for x2 in range(v):
                tp = torch.from_numpy(np.array([[p0, p1[x0], p2[x0, x1], p0]], dtype=np.float64))
                dp = torch.from_numpy(np.array([[q0, q1[x0], q2[x0, x1]]], dtype=np.float64))
                ids = torch.tensor([[x0, x1, x2]], dtype=torch.int64)
                c, m, alpha = compute_exact_block_budgets(dp, ids, tp)
                c0, c1, c2 = float(c[0, 0]), float(c[0, 1]), float(c[0, 2])
                m1, m2 = float(m[0, 1]), float(m[0, 2])
                a1, a2 = float(alpha[0, 1]), float(alpha[0, 2])

                res1 = (
                    np.maximum(0.0, c0 * p1[x0] - q1[x0]) / max(c0 - m1, 1e-30)
                    if c0 > m1 + 1e-12
                    else np.zeros(v)
                )
                res2 = (
                    np.maximum(0.0, c1 * p2[x0, x1] - q2[x0, x1]) / max(c1 - m2, 1e-30)
                    if c1 > m2 + 1e-12
                    else np.zeros(v)
                )

                w = q0[x0] * q1[x0, x1] * q2[x0, x1, x2]
                p_acc3 = c2
                p_acc2 = (1.0 - c2) * a2
                p_acc1 = (1.0 - c2) * (1.0 - a2) * a1
                p_rej0 = (1.0 - c2) * (1.0 - a2) * (1.0 - a1)

                p_ind[x0, x1, x2] += w * p_acc3
                p_ind[x0, x1, :] += w * p_acc2 * res2
                p_ind[x0, :, :] += w * p_acc1 * (res1[:, None] * p2[x0])
                p_ind += w * p_rej0 * (res0[:, None, None] * p1[:, :, None] * p2)
                e_bv += w * (3.0 * p_acc3 + 2.0 * p_acc2 + 1.0 * p_acc1)

    tv = 0.5 * float(np.abs(p_ind - p_true).sum())
    e_token_sd = float(
        np.minimum(p0, q0).sum()
        + (np.minimum(p0, q0)[:, None] * np.minimum(p1, q1)).sum()
        + (np.minimum(p0, q0)[:, None, None] * np.minimum(p1, q1)[:, :, None] * np.minimum(p2, q2)).sum()
    )
    assert tv < 1e-6, f"expected TV===0 within FP32 precision, got {tv}"
    assert e_bv > e_token_sd, f"expected joint block verification ({e_bv}) > token-wise acceptance ({e_token_sd})"


def test_compute_exact_block_budgets_identical_and_invalid_shapes():
    probs = torch.tensor([[[0.2, 0.3, 0.5], [0.1, 0.7, 0.2]]], dtype=torch.float32)
    target = torch.tensor(
        [[[0.2, 0.3, 0.5], [0.1, 0.7, 0.2], [0.4, 0.4, 0.2]]],
        dtype=torch.float32,
    )
    ids = torch.tensor([[2, 1]], dtype=torch.int64)
    c, m, alpha = compute_exact_block_budgets(probs, ids, target)
    torch.testing.assert_close(c, torch.ones((1, 2)), rtol=0, atol=1e-6)
    torch.testing.assert_close(m[:, 1], torch.ones((1,)), rtol=0, atol=1e-6)
    torch.testing.assert_close(alpha[:, 1], torch.zeros((1,)), rtol=0, atol=1e-6)

    with pytest.raises(ValueError, match="target_probs"):
        compute_exact_block_budgets(probs, ids, probs)
    with pytest.raises(ValueError, match="CUDA"):
        verify_joint_block(
            probs,
            ids.int(),
            target,
            torch.zeros(1, dtype=torch.int32),
            torch.zeros(1, dtype=torch.int32),
            torch.zeros(1, dtype=torch.int64),
            torch.zeros(1, dtype=torch.int64),
        )


def test_prepared_stochastic_verification_opt_in_parameter_contract():
    batch, width, vocab = 2, 4, 64
    state = _request_state(batch=batch, vocab=vocab)
    rng = SpeculativeRngState.allocate("cpu", capacity=batch)
    slots = torch.arange(batch, dtype=torch.int32)
    generations = torch.arange(1, batch + 1, dtype=torch.int64)
    live_rows = torch.tensor([batch], dtype=torch.int32)
    draft_probs = torch.full((batch, width - 1, vocab), 1.0 / vocab, dtype=torch.float32)
    target_probs = torch.full((batch, width, vocab), 1.0 / vocab, dtype=torch.float32)
    draft_ids = torch.zeros((batch, width - 1), dtype=torch.int64)

    default_op = PreparedStochasticVerification(
        draft_probs, draft_ids, target_probs, state, slots, generations, live_rows, rng=rng
    )
    assert default_op.joint_block_verification is False
    assert default_op.joint_block_max_batch == 8

    opt_in_op = PreparedStochasticVerification(
        draft_probs,
        draft_ids,
        target_probs,
        state,
        slots,
        generations,
        live_rows,
        rng=rng,
        joint_block_verification=True,
        joint_block_max_batch=4,
    )
    assert opt_in_op.joint_block_verification is True
    assert opt_in_op.joint_block_max_batch == 4

    with pytest.raises(ValueError, match="joint_block_verification"):
        PreparedStochasticVerification(
            draft_probs,
            draft_ids,
            target_probs,
            state,
            slots,
            generations,
            live_rows,
            rng=rng,
            joint_block_verification=1,  # type: ignore[arg-type]
        )
    with pytest.raises(ValueError, match="joint_block_max_batch"):
        PreparedStochasticVerification(
            draft_probs,
            draft_ids,
            target_probs,
            state,
            slots,
            generations,
            live_rows,
            rng=rng,
            joint_block_verification=True,
            joint_block_max_batch=0,
        )
