# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU contract tests for PredictionCarryState and extract_topk_carry_from_logits."""

from __future__ import annotations

import pytest
import torch

from hyperflare_recipes.components.prediction_carry import (
    DEFAULT_CARRY_TOPK,
    DEFAULT_MASK_TOKEN_ID,
    DSPARK_NOISE_TOKEN_ID,
    PredictionCarryState,
    extract_topk_carry_from_logits,
)
from hyperflare_recipes.components.vp_tree_verifier import (
    DEFAULT_MASK_TOKEN_ID as VERIFIER_DEFAULT_MASK_TOKEN_ID,
)


def test_extract_topk_carry_excludes_mask_token_and_renormalizes():
    """extract_topk_carry_from_logits zeroes mask_id probability and renormalizes remaining mass."""
    logits = torch.full((1, 2, 16), -20.0, dtype=torch.float32)
    # Position 0: mask_id=5 has highest logit, tokens 1 and 2 split remaining mass equally.
    logits[0, 0, 5] = 10.0
    logits[0, 0, 1] = 2.0
    logits[0, 0, 2] = 2.0
    # Position 1: all logits on non-mask token 7.
    logits[0, 1, 7] = 5.0

    ids, probs = extract_topk_carry_from_logits(logits, topk=4, mask_id=5)
    assert tuple(ids.shape) == (1, 2, 4)
    assert tuple(probs.shape) == (1, 2, 4)
    mask_positions = ids[0, 0] == 5
    assert (probs[0, 0][mask_positions] == 0.0).all()
    torch.testing.assert_close(
        probs[0, 0].sum(), torch.tensor(1.0), rtol=1e-4, atol=1e-4
    )
    assert ids[0, 1, 0].item() == 7
    torch.testing.assert_close(probs[0, 1, 0], torch.tensor(1.0), rtol=1e-4, atol=1e-4)


def test_prediction_carry_state_update_rejected_branch_guard_and_blend_cpu():
    """PredictionCarryState shifts accepted continuations, rejects mismatched branches, and blends embeddings."""
    slots, max_block, topk, mask_id = 4, 4, DEFAULT_CARRY_TOPK, 99
    carry = PredictionCarryState.allocate(
        slots, max_block, "cpu", topk=topk, mask_id=mask_id
    )
    assert carry.nbytes < 50_000
    assert not carry.valid.any()

    # Batch 2, verify_w=3:
    # row 0 (slot 1): accepted path carries verify row 2 whose input token == bonus (42) -> valid!
    # row 1 (slot 2): verify row 2 had input token 77 != bonus (88) -> rejected branch must be invalidated!
    top_ids = torch.zeros((2, 3, topk), dtype=torch.int32)
    top_probs = torch.zeros((2, 3, topk), dtype=torch.float32)
    top_ids[0, 2, 0], top_ids[0, 2, 1] = 10, 11
    top_probs[0, 2, 0], top_probs[0, 2, 1] = 0.75, 0.25
    top_ids[1, 2, 0] = 12
    top_probs[1, 2, 0] = 1.0

    carry_src_rows = torch.tensor([[0, 2, -1, -1], [0, 2, -1, -1]], dtype=torch.int32)
    verify_tokens = torch.tensor([[1, 2, 42], [1, 2, 77]], dtype=torch.int64)
    bonus_tokens = torch.tensor([42, 88], dtype=torch.int64)
    row_slots = torch.tensor([1, 2], dtype=torch.int32)
    row_gens = torch.tensor([7, 7], dtype=torch.int32)
    active = torch.tensor([True, True])
    starts = torch.tensor([10, 20], dtype=torch.int64)
    accepted_counts = torch.tensor([2, 1], dtype=torch.int32)

    carry.update(
        top_ids,
        top_probs,
        bonus_tokens,
        row_slots,
        row_gens,
        active,
        starts=starts,
        accepted_counts=accepted_counts,
        carry_src_rows=carry_src_rows,
        verify_tokens=verify_tokens,
    )
    assert carry.valid[1].item() is True
    assert carry.expected_start[1].item() == 12
    assert carry.expected_start[2].item() == 21
    assert "prediction_carry_expected_start" in carry.buffers()
    assert carry.ids[1, 1, 0].item() == 10
    assert carry.ids[1, 1, 1].item() == 11
    # Row 1 mismatched branch token (77 != 88) must fall back to 100% mask_id (never token 12).
    assert carry.ids[2, 1, 0].item() == mask_id
    assert carry.probs[2, 1, 0].item() == 1.0
    assert carry.probs[2, 1, 1:].sum().item() == 0.0

    # Blend embeddings replaces mask position 1 for slot 1 with 0.75*E[10] + 0.25*E[11].
    emb_table = torch.arange(100 * 8, dtype=torch.float32).view(100, 8).bfloat16()
    draft_emb = torch.zeros((2 * max_block, 8), dtype=torch.bfloat16)
    next_starts = starts + accepted_counts.to(torch.int64)
    blended = carry.blend_embeddings(
        emb_table,
        row_slots,
        row_gens,
        bonus_tokens,
        active,
        starts=next_starts,
        block_size=max_block,
        out=draft_emb,
    )
    expected = (0.75 * emb_table[10].float() + 0.25 * emb_table[11].float()).bfloat16()
    torch.testing.assert_close(blended[1], expected, rtol=1e-2, atol=1e-1)

    # Intervening non-tree step advancing starts[0] with fixed (slot, generation) must reject stale carry.
    stale_start_emb = carry.blend_embeddings(
        emb_table,
        row_slots,
        row_gens,
        bonus_tokens,
        active,
        starts=next_starts + torch.tensor([1, 0], dtype=torch.int64),
        block_size=max_block,
    )
    torch.testing.assert_close(stale_start_emb[0], emb_table[42])
    torch.testing.assert_close(stale_start_emb[1], emb_table[mask_id])

    # Changing pending_tokens at identical (slot, generation, starts) must also reject stale carry.
    stale_tok_emb = carry.blend_embeddings(
        emb_table,
        row_slots,
        row_gens,
        torch.tensor([43, 88], dtype=torch.int64),
        active,
        starts=next_starts,
        block_size=max_block,
    )
    torch.testing.assert_close(stale_tok_emb[0], emb_table[43])
    torch.testing.assert_close(stale_tok_emb[1], emb_table[mask_id])

    # Tree mode requires accepted_counts.
    with pytest.raises(ValueError, match="accepted_counts is required"):
        carry.update(
            top_ids,
            top_probs,
            bonus_tokens,
            row_slots,
            row_gens,
            active,
            starts=starts,
            carry_src_rows=carry_src_rows,
            verify_tokens=verify_tokens,
        )

    # Invalidate and reset clear carry state including expected_start cleanly.
    carry.invalidate(row_slots, active)
    assert not carry.valid[1].item()
    assert carry.expected_start[1].item() == 0
    carry.reset()
    assert not carry.valid.any()
    assert (carry.expected_start == 0).all()


def test_prediction_carry_footprint_temperature_zero_and_linear_last_row():
    """Verify <50 KiB 64x16x8 budget, single-sourced mask ID, temperature<=0/tensor handling, and linear last-row carry."""
    assert (
        DEFAULT_MASK_TOKEN_ID == VERIFIER_DEFAULT_MASK_TOKEN_ID == DSPARK_NOISE_TOKEN_ID
    )
    full_carry = PredictionCarryState.allocate(64, 16, "cpu", topk=DEFAULT_CARRY_TOPK)
    assert full_carry.nbytes == 50_240
    assert full_carry.nbytes < 50 * 1024

    logits = torch.full((1, 2, 12), -20.0, dtype=torch.float32)
    logits[0, 0, 5] = 10.0  # mask token has highest logit
    logits[0, 0, 3] = 4.0  # highest non-mask token
    logits[0, 0, 2] = 1.0
    logits[0, 1, :] = -float("inf")  # all non-mask logits -inf -> zero probability mass
    logits[0, 1, 5] = 2.0

    ids_g, probs_g = extract_topk_carry_from_logits(
        logits, topk=4, temperature=0.0, mask_id=5
    )
    assert ids_g[0, 0, 0].item() == 3
    assert probs_g[0, 0].tolist() == [1.0, 0.0, 0.0, 0.0]
    assert (probs_g[0, 1] == 0.0).all()

    for bad_t in (-0.1, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="temperature must be finite and >= 0.0"):
            extract_topk_carry_from_logits(logits, topk=4, temperature=bad_t, mask_id=5)

    # Per-request [B] mixed temperatures (greedy 0.0 + 0.7 + 1.0) match scalar reference per row.
    torch.manual_seed(17)
    mixed_logits = torch.randn((3, 2, 12), dtype=torch.float32)
    mixed_logits[0, 0, 5] = 15.0  # mask token highest on greedy row 0
    mixed_logits[0, 0, 4] = 8.0
    mixed_logits[0, 1, :] = -float("inf")
    mixed_logits[0, 1, 5] = 3.0
    temps_vec = torch.tensor([0.0, 0.7, 1.0], dtype=torch.float32)
    ids_vec, probs_vec = extract_topk_carry_from_logits(
        mixed_logits, topk=4, temperature=temps_vec, mask_id=5
    )
    for b, t_val in enumerate((0.0, 0.7, 1.0)):
        ref_ids, ref_probs = extract_topk_carry_from_logits(
            mixed_logits[b : b + 1], topk=4, temperature=t_val, mask_id=5
        )
        assert torch.equal(ids_vec[b : b + 1], ref_ids)
        torch.testing.assert_close(
            probs_vec[b : b + 1], ref_probs, rtol=1e-5, atol=1e-5
        )

    # 0D tensor temperature also matches scalar temperature; invalid shape fails closed.
    ids_0d, probs_0d = extract_topk_carry_from_logits(
        logits, topk=4, temperature=torch.tensor(0.0), mask_id=5
    )
    assert torch.equal(ids_0d, ids_g) and torch.equal(probs_0d, probs_g)
    with pytest.raises(ValueError, match="tensor temperature must be 0D or 1D"):
        extract_topk_carry_from_logits(
            mixed_logits, topk=4, temperature=torch.ones((2,)), mask_id=5
        )

    # vp_tree_verifier.sample_and_match_tree_verify forwards scalar 0.0 and per-request [B] temperatures unchanged.
    from types import SimpleNamespace
    from hyperflare_recipes.components.vp_tree_verifier import (
        sample_and_match_tree_verify,
    )

    tree2 = SimpleNamespace(
        tokens=torch.tensor([[1, 2], [1, 2]], dtype=torch.int64),
        parents=torch.tensor([[-1, 0], [-1, 0]], dtype=torch.int32),
        depths=torch.tensor([[0, 1], [0, 1]], dtype=torch.int32),
        valid_nodes=torch.tensor([2, 2], dtype=torch.int32),
        budget=2,
    )
    v_logits = torch.full((2, 2, 12), -5.0, dtype=torch.float32)
    v_logits[:, :, 3] = 2.0
    v_logits[:, :, 4] = 1.0
    v_res = sample_and_match_tree_verify(
        tree2,
        target_logits=v_logits,
        seeds=torch.tensor([7, 8], dtype=torch.int64),
        root_positions=torch.tensor([0, 0], dtype=torch.int64),
        active=torch.tensor([True, True]),
        temperature=torch.tensor([0.0, 0.7], dtype=torch.float32),
        compute_carry_top8=True,
        carry_topk=4,
        mask_token_id=5,
    )
    assert v_res.carry_top8_ids is not None and v_res.carry_top8_probs is not None
    # Row 0 (T=0.0) must be greedy one-hot, not soft T=1.0.
    assert v_res.carry_top8_ids[0, 0, 0].item() == 3
    assert v_res.carry_top8_probs[0, 0].float().tolist() == [1.0, 0.0, 0.0, 0.0]
    # Row 1 (T=0.7) must match T=0.7 soft distribution (sharper than T=1.0).
    _, ref_p07 = extract_topk_carry_from_logits(
        v_logits[1:2], topk=4, temperature=0.7, mask_id=5
    )
    torch.testing.assert_close(
        v_res.carry_top8_probs[1:2].float(),
        ref_p07.to(torch.float16).float(),
        rtol=1e-3,
        atol=1e-3,
    )

    # Linear committed_count mode allows carrying the last verify row VERIFY_W - 1 when nc == VERIFY_W - 1.
    carry = PredictionCarryState.allocate(4, 4, "cpu", topk=4, mask_id=99)
    top_ids = torch.full((2, 4, 4), 99, dtype=torch.int32)
    top_probs = torch.zeros((2, 4, 4), dtype=torch.float32)
    top_ids[0, 3, 0], top_probs[0, 3, 0] = 17, 1.0
    top_ids[1, 3, 0], top_probs[1, 3, 0] = 18, 1.0
    lin_starts = torch.tensor([100, 200], dtype=torch.int64)
    carry.update(
        top_ids,
        top_probs,
        bonus_tokens=torch.tensor([55, 66], dtype=torch.int64),
        row_slot_ids=torch.tensor([0, 1], dtype=torch.int32),
        row_generations=torch.tensor([1, 1], dtype=torch.int64),
        active=torch.tensor([True, True]),
        starts=lin_starts,
        committed_count=torch.tensor([3, 3], dtype=torch.int32),
        verify_tokens=torch.tensor([[1, 2, 3, 55], [1, 2, 3, 77]], dtype=torch.int64),
    )
    assert carry.expected_start[0].item() == 103
    assert carry.expected_start[1].item() == 203
    assert carry.ids[0, 1, 0].item() == 17 and carry.probs[0, 1, 0].item() == 1.0
    assert carry.ids[1, 1, 0].item() == 99  # tok1=77 != bonus=66 rejected!

    # accumulate_fp32=False runs cleanly and zero-mass rows fall back to mask embedding.
    emb = torch.arange(100 * 8, dtype=torch.float32).view(100, 8).bfloat16()
    carry.probs[0, 2].zero_()
    out_bf16 = carry.blend_embeddings(
        emb,
        torch.tensor([0], dtype=torch.int32),
        torch.tensor([1], dtype=torch.int64),
        torch.tensor([55], dtype=torch.int64),
        torch.tensor([True]),
        starts=torch.tensor([103], dtype=torch.int64),
        block_size=4,
        accumulate_fp32=False,
    )
    torch.testing.assert_close(out_bf16[0], emb[55])
    torch.testing.assert_close(out_bf16[1], emb[17])
    torch.testing.assert_close(out_bf16[2], emb[99])


def test_extract_topk_carry_single_topk_and_edge_cases(monkeypatch):
    """extract_topk_carry_from_logits runs one full-vocab topk with zero [B, W, V] clone across all edge cases."""
    orig_topk = torch.topk
    topk_shapes: list[tuple[tuple[int, ...], int]] = []

    def _spy_topk(tensor, k, dim=-1, *args, **kwargs):
        topk_shapes.append((tuple(tensor.shape), int(k)))
        return orig_topk(tensor, k, dim=dim, *args, **kwargs)

    monkeypatch.setattr(torch, "topk", _spy_topk)

    # 1) Tensor temperature path executes exactly one full-vocab topk (k+1 when mask in vocab).
    torch.manual_seed(23)
    logits = torch.randn((3, 2, 16), dtype=torch.float32)
    logits[0, 0, 5] = 20.0  # mask_id is argmax -> (k+1)-th token must promote cleanly
    logits[0, 0, 1] = 10.0
    logits[0, 0, 2] = 9.0
    logits[0, 0, 3] = 8.0
    logits[0, 0, 4] = 7.0
    logits[0, 1, 5] = -50.0  # mask_id not in top (k+1)
    temps = torch.tensor([0.0, 0.7, 1.0], dtype=torch.float32)
    topk_shapes.clear()
    ids_t, probs_t = extract_topk_carry_from_logits(
        logits, topk=4, temperature=temps, mask_id=5
    )
    assert topk_shapes == [((3, 2, 16), 5)]
    assert ids_t[0, 0].tolist() == [1, 2, 3, 4]
    assert probs_t[0, 0].tolist() == [1.0, 0.0, 0.0, 0.0]
    assert 5 not in ids_t[0, 0].tolist()

    # 2) Scalar temperature == 0.0 also runs a single full-vocab topk without cloning logits.
    topk_shapes.clear()
    ids_s0, probs_s0 = extract_topk_carry_from_logits(
        logits[0:1], topk=4, temperature=0.0, mask_id=5
    )
    assert topk_shapes == [((1, 2, 16), 5)]
    assert torch.equal(ids_s0, ids_t[0:1])
    assert torch.equal(probs_s0, probs_t[0:1])

    # 3) vocab == topk with mask_id in vocab (including vocab == 1) and mask_id outside [0, vocab).
    small = torch.tensor([[[10.0, 4.0, 2.0, 1.0]]], dtype=torch.float32)
    ids_eq, probs_eq = extract_topk_carry_from_logits(
        small, topk=4, temperature=torch.tensor([0.0]), mask_id=0
    )
    assert ids_eq[0, 0].tolist() == [1, 2, 3, 0]
    assert probs_eq[0, 0].tolist() == [1.0, 0.0, 0.0, 0.0]

    only_mask = torch.tensor([[[5.0]]], dtype=torch.float32)
    ids_one, probs_one = extract_topk_carry_from_logits(
        only_mask, topk=1, temperature=torch.tensor([0.0]), mask_id=0
    )
    assert ids_one.tolist() == [[[0]]]
    assert probs_one.tolist() == [[[0.0]]]

    # mask_id outside [0, vocab): fetches exact k (not k+1).
    topk_shapes.clear()
    ids_oob, probs_oob = extract_topk_carry_from_logits(
        small, topk=3, temperature=torch.tensor([0.0]), mask_id=99
    )
    assert topk_shapes == [((1, 1, 4), 3)]
    assert ids_oob[0, 0].tolist() == [0, 1, 2]
    assert probs_oob[0, 0].tolist() == [1.0, 0.0, 0.0]

    # Tied logits preserve exact top-k ordering and one-hot greedy probability.
    tied = torch.tensor([[[5.0, 5.0, 5.0, 1.0, 1.0, 1.0]]], dtype=torch.float32)
    ids_tie, probs_tie = extract_topk_carry_from_logits(
        tied, topk=3, temperature=torch.tensor([0.0]), mask_id=0
    )
    assert 0 not in ids_tie[0, 0].tolist()
    assert ids_tie[0, 0, 0].item() in (1, 2)
    assert probs_tie[0, 0].tolist() == [1.0, 0.0, 0.0]
