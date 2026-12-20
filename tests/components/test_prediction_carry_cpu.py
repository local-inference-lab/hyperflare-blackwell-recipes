# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU contract tests for PredictionCarryState and extract_topk_carry_from_logits."""

from __future__ import annotations

import torch

from hyperflare_recipes.components.prediction_carry import (
    DEFAULT_CARRY_TOPK,
    PredictionCarryState,
    extract_topk_carry_from_logits,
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
    torch.testing.assert_close(probs[0, 0].sum(), torch.tensor(1.0), rtol=1e-4, atol=1e-4)
    assert ids[0, 1, 0].item() == 7
    torch.testing.assert_close(probs[0, 1, 0], torch.tensor(1.0), rtol=1e-4, atol=1e-4)


def test_prediction_carry_state_update_rejected_branch_guard_and_blend_cpu():
    """PredictionCarryState shifts accepted continuations, rejects mismatched branches, and blends embeddings."""
    slots, max_block, topk, mask_id = 4, 4, DEFAULT_CARRY_TOPK, 99
    carry = PredictionCarryState.allocate(slots, max_block, "cpu", topk=topk, mask_id=mask_id)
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

    carry.update(
        top_ids,
        top_probs,
        bonus_tokens,
        row_slots,
        row_gens,
        active,
        carry_src_rows=carry_src_rows,
        verify_tokens=verify_tokens,
    )
    assert carry.valid[1].item() is True
    assert carry.ids[1, 1, 0].item() == 10
    assert carry.ids[1, 1, 1].item() == 11
    # Row 1 mismatched branch token (77 != 88) must fall back to 100% mask_id (never token 12).
    assert carry.ids[2, 1, 0].item() == mask_id
    assert carry.probs[2, 1, 0].item() == 1.0
    assert carry.probs[2, 1, 1:].sum().item() == 0.0

    # Blend embeddings replaces mask position 1 for slot 1 with 0.75*E[10] + 0.25*E[11].
    emb_table = torch.arange(100 * 8, dtype=torch.float32).view(100, 8).bfloat16()
    draft_emb = torch.zeros((2 * max_block, 8), dtype=torch.bfloat16)
    blended = carry.blend_embeddings(
        emb_table,
        row_slots,
        row_gens,
        bonus_tokens,
        active,
        block_size=max_block,
        out=draft_emb,
    )
    expected = (0.75 * emb_table[10].float() + 0.25 * emb_table[11].float()).bfloat16()
    torch.testing.assert_close(blended[1], expected, rtol=1e-2, atol=1e-1)

    # Invalidate and reset clear carry state cleanly.
    carry.invalidate(row_slots, active)
    assert not carry.valid[1].item()
    carry.reset()
    assert not carry.valid.any()
