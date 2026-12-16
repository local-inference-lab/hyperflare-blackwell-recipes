# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CUDA parity tests for ragged LiteTree short convolution, tree builder, and greedy scoring."""

from __future__ import annotations

import os
import pytest
import torch
import torch.nn.functional as F

pytestmark = pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1" or not torch.cuda.is_available(),
    reason="CUDA tests require FLARE_RUN_CUDA_TESTS=1 and a CUDA device",
)


def _reference_tree_short_conv(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    conv_state: torch.Tensor,
    query_start_loc: torch.Tensor,
    state_slot_ids: torch.Tensor,
    state_is_fresh: torch.Tensor,
    packed_tree_parent: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    out = torch.zeros_like(x)
    new_state = conv_state.clone()
    batch = query_start_loc.numel() - 1
    columns = conv_state.shape[2]
    w = weight.float()
    b = bias.float()
    for row in range(batch):
        q0 = int(query_start_loc[row].item())
        q1 = int(query_start_loc[row + 1].item())
        length = q1 - q0
        if length <= 0:
            continue
        slot = int(state_slot_ids[row].item())
        if slot < 0:
            continue
        fresh = bool(state_is_fresh[row].item())
        if fresh:
            h0 = torch.zeros_like(b)
            h1 = torch.zeros_like(b)
            h2 = torch.zeros_like(b)
        else:
            h0 = conv_state[slot, :, 0].float()
            h1 = conv_state[slot, :, 1].float()
            h2 = conv_state[slot, :, 2].float()
        new_state[slot].zero_()
        new_state[slot, :, 0] = h1.to(torch.bfloat16)
        new_state[slot, :, 1] = h2.to(torch.bfloat16)
        for i in range(length):
            p_cur = q0 + i
            x0 = x[p_cur].float()
            p1 = int(packed_tree_parent[p_cur].item())
            if p1 < 0:
                t1, t2, t3 = h2, h1, h0
            else:
                t1 = x[q0 + p1].float()
                p2 = int(packed_tree_parent[q0 + p1].item())
                if p2 < 0:
                    t2, t3 = h2, h1
                else:
                    t2 = x[q0 + p2].float()
                    p3 = int(packed_tree_parent[q0 + p2].item())
                    t3 = h2 if p3 < 0 else x[q0 + p3].float()
            acc = b + w[:, 0] * t3 + w[:, 1] * t2 + w[:, 2] * t1 + w[:, 3] * x0
            out[p_cur] = F.silu(acc).to(torch.bfloat16)
            if 2 + i < columns:
                new_state[slot, :, 2 + i] = x0.to(torch.bfloat16)
    return out, new_state


def test_tree_short_conv_ragged_parity_with_branching_and_inactive_rows():
    from hyperflare_recipes.recipes.nemotron_h.litetree import run_tree_short_conv

    torch.manual_seed(7)
    device = torch.device("cuda")
    channels = 320
    columns = 10
    slots = 6
    total_rows = 24
    x = torch.randn((total_rows, channels), dtype=torch.bfloat16, device=device)
    weight = torch.randn((channels, 4), dtype=torch.bfloat16, device=device)
    bias = torch.randn((channels,), dtype=torch.bfloat16, device=device)
    conv_state = torch.randn((slots, channels, columns), dtype=torch.bfloat16, device=device)

    # Batch of 4: active branching tree (len 8), fresh linear chain (len 5),
    # inactive slot (-1, len 4), empty request (len 0), plus 7 trailing unused rows.
    query_start_loc = torch.tensor([0, 8, 13, 17, 17], dtype=torch.int32, device=device)
    state_slot_ids = torch.tensor([2, 4, -1, 0], dtype=torch.int32, device=device)
    state_is_fresh = torch.tensor([0, 1, 0, 0], dtype=torch.int32, device=device)
    packed_tree_parent = torch.full((total_rows,), -1, dtype=torch.int32, device=device)
    packed_tree_parent[0:8] = torch.tensor([-1, 0, 0, 1, 1, 2, 3, 5], dtype=torch.int32, device=device)
    packed_tree_parent[8:13] = torch.tensor([-1, 0, 1, 2, 3], dtype=torch.int32, device=device)
    packed_tree_parent[13:17] = torch.tensor([-1, 0, 1, 2], dtype=torch.int32, device=device)

    ref_out, ref_state = _reference_tree_short_conv(
        x, weight, bias, conv_state, query_start_loc, state_slot_ids, state_is_fresh, packed_tree_parent,
    )
    got_state = conv_state.clone()
    got_out = run_tree_short_conv(
        x, weight, bias, got_state, query_start_loc, state_slot_ids, state_is_fresh,
        packed_tree_parent, max_width=8,
    )
    torch.testing.assert_close(got_out, ref_out, atol=0.0, rtol=0.0)
    torch.testing.assert_close(got_state, ref_state, atol=0.0, rtol=0.0)


def test_litetree_async_grammar_latch_builds_linear_chain():
    from hyperflare_recipes.recipes.nemotron_h.litetree import build_litetree

    torch.manual_seed(11)
    device = torch.device("cuda")
    batch, depth, ns, k, num_nodes = 2, 7, 9, 8, 8
    # Give root two high-probability children at depth 0 so unconstrained build branches,
    # while async-grammar-latched row 1 must stay a linear chain (parent[i] == i - 1).
    scores = torch.full((batch, depth, ns, k), -10.0, dtype=torch.float32, device=device)
    scores[:, 0, ns - 1, 0] = -0.2
    scores[:, 0, ns - 1, 1] = -0.3
    scores[:, 1:, 0, 0] = -0.5

    ids20 = torch.arange(100, 100 + 20, dtype=torch.int32, device=device).view(1, 1, 20).expand(batch, depth, 20).contiguous()
    vals20 = torch.linspace(-0.2, -4.0, 20, dtype=torch.float32, device=device).view(1, 1, 20).expand(batch, depth, 20).contiguous()
    root = torch.tensor([50, 60], dtype=torch.int64, device=device)
    seed = torch.tensor([42, 42], dtype=torch.int64, device=device)
    base_offset = torch.zeros((batch,), dtype=torch.int64, device=device)
    parameters = torch.zeros((4, 6), dtype=torch.float32, device=device)
    parameters[:, 1] = 0.95
    parameters[:, 3] = 1.0
    grammar_enabled = torch.zeros((4,), dtype=torch.int32, device=device)
    req_gen = torch.tensor([5, 5, 0, 0], dtype=torch.int64, device=device)
    # Row 0 unlatched (0 != 6); row 1 latched for generation 5 (6 == 5 + 1).
    async_grammar_gen = torch.tensor([0, 6, 0, 0], dtype=torch.int64, device=device)
    safe_slots = torch.tensor([0, 1], dtype=torch.int32, device=device)
    active = torch.tensor([1, 1], dtype=torch.int32, device=device)
    limits = torch.tensor([num_nodes, num_nodes], dtype=torch.int32, device=device)

    _, parent, depths, _, max_depth = build_litetree(
        scores, ids20, vals20, root, seed, base_offset,
        parameters, grammar_enabled, async_grammar_gen, req_gen,
        safe_slots, active, limits, num_nodes=num_nodes,
    )
    # Unconstrained row 0 branches at root (two children with parent 0).
    assert int((parent[0] == 0).sum().item()) >= 2
    # Async-grammar-latched row 1 emits a strict linear chain.
    assert parent[1].tolist() == [-1, 0, 1, 2, 3, 4, 5, 6]
    assert depths[1].tolist() == [0, 1, 2, 3, 4, 5, 6, 7]
    assert int(max_depth[1].item()) == 7


def test_tree_target_scores_greedy_fastpath_and_async_mask_parity():
    import triton
    from hyperflare_recipes.recipes.nemotron_h.litetree import (
        _SCORE_BLOCK,
        _gumbel_argmax_finish_kernel,
        _gumbel_argmax_packed_part_kernel,
        _tree_target_scores_packed_kernel,
    )

    torch.manual_seed(17)
    device = torch.device("cuda")
    packed, vocab, w, capacity = 6, 8192, 8, 4
    blocks = triton.cdiv(vocab, _SCORE_BLOCK)
    b_pad = triton.next_power_of_2(blocks)

    logits = torch.randn((packed, vocab), dtype=torch.bfloat16, device=device)
    histogram = torch.zeros((capacity, vocab), dtype=torch.int32, device=device)
    tree_tokens = torch.zeros((2, w), dtype=torch.int64, device=device)
    packed_anc_mask = torch.ones((packed,), dtype=torch.int32, device=device)
    # Rows 0..3 active greedy (req 0, slot 0), row 4 active greedy with async mask, row 5 inactive (-1).
    packed_req = torch.tensor([0, 0, 0, 0, 1, -1], dtype=torch.int32, device=device)
    packed_node = torch.tensor([0, 1, 2, 3, 0, 0], dtype=torch.int32, device=device)
    packed_depth = torch.tensor([0, 1, 2, 3, 0, 0], dtype=torch.int32, device=device)
    slots = torch.tensor([0, 1], dtype=torch.int32, device=device)
    parameters = torch.zeros((capacity, 6), dtype=torch.float32, device=device)
    parameters[:, 1] = 0.95  # top_p
    parameters[:, 3] = 1.0   # repetition penalty
    grammar_mask = torch.zeros((capacity, vocab // 32), dtype=torch.int32, device=device)
    grammar_enabled = torch.zeros((capacity,), dtype=torch.int32, device=device)

    # Row 4 gets an async grammar mask allowing only tokens 37 and 1029.
    row_mask_index = torch.tensor([-1, -1, -1, -1, 0, -1], dtype=torch.int32, device=device)
    compact_masks = torch.zeros((2, vocab // 32), dtype=torch.int32, device=device)
    compact_masks[0, 37 // 32] |= 1 << (37 % 32)
    compact_masks[0, 1029 // 32] |= 1 << (1029 % 32)

    scores = torch.empty((packed, vocab), dtype=torch.float32, device=device)
    packed_top_k = torch.full((packed,), 50, dtype=torch.int32, device=device)
    packed_top_p = torch.full((packed,), 0.5, dtype=torch.float32, device=device)
    part_val = torch.empty((packed, blocks), dtype=torch.float32, device=device)
    part_id = torch.empty((packed, blocks), dtype=torch.int32, device=device)

    _tree_target_scores_packed_kernel[(packed, blocks)](
        logits, histogram, tree_tokens, packed_anc_mask, packed_req, packed_node,
        slots, parameters, grammar_mask, grammar_enabled,
        row_mask_index, compact_masks,
        scores, packed_top_k, packed_top_p, part_val, part_id,
        histogram.stride(0), grammar_mask.stride(0),
        CAPACITY=capacity, W=w, V=vocab,
        HAS_ASYNC_GRAMMAR=True, MAX_PACKED_ROWS=packed,
        ASYNC_MASK_WORDS=compact_masks.stride(0), MAX_MASK_ROWS=compact_masks.shape[0],
        BLOCK=_SCORE_BLOCK, BLOCKS=blocks, num_warps=8,
    )
    # Greedy rows must set packed_top_k=V, packed_top_p=1.0, and skip gumbel overwrite.
    assert packed_top_k.tolist() == [vocab] * packed
    assert packed_top_p.tolist() == [1.0] * packed

    filtered_poison = torch.full((packed, vocab), float("nan"), dtype=torch.float32, device=device)
    seed = torch.tensor([42, 42], dtype=torch.int64, device=device)
    base_offset = torch.zeros((2,), dtype=torch.int64, device=device)
    _gumbel_argmax_packed_part_kernel[(packed, blocks)](
        filtered_poison, packed_req, packed_depth,
        seed, base_offset, parameters, slots,
        part_val, part_id,
        CAPACITY=capacity, V=vocab, BLOCK=_SCORE_BLOCK, BLOCKS=blocks, num_warps=8,
    )
    draws = torch.empty((packed,), dtype=torch.int64, device=device)
    valid = torch.empty((packed,), dtype=torch.bool, device=device)
    _gumbel_argmax_finish_kernel[(packed,)](
        part_val, part_id, draws, valid,
        BLOCKS=blocks, B_PAD=b_pad, V=vocab, num_warps=4,
    )

    for p in range(4):
        assert bool(valid[p].item())
        assert int(draws[p].item()) == int(logits[p].float().argmax().item())
    expected_masked = 37 if logits[4, 37].float() >= logits[4, 1029].float() else 1029
    assert bool(valid[4].item())
    assert int(draws[4].item()) == expected_masked
    assert not bool(valid[5].item())


def test_empty_grammar_mask_and_full_packed_batch_inactive_row_safety():
    import triton
    from hyperflare_recipes.recipes.nemotron_h.litetree import (
        _SCORE_BLOCK,
        _gumbel_argmax_finish_kernel,
        _tree_target_scores_packed_kernel,
        _tree_walk_accept_op,
    )

    device = torch.device("cuda")
    packed, vocab, w, capacity = 8, 4096, 8, 4
    blocks = triton.cdiv(vocab, _SCORE_BLOCK)
    b_pad = triton.next_power_of_2(blocks)

    # Row 0 gets an all-zero async grammar mask so every logit becomes -inf.
    logits = torch.zeros((packed, vocab), dtype=torch.bfloat16, device=device)
    histogram = torch.zeros((capacity, vocab), dtype=torch.int32, device=device)
    tree_tokens = torch.zeros((2, w), dtype=torch.int64, device=device)
    packed_anc_mask = torch.ones((packed,), dtype=torch.int32, device=device)
    packed_req = torch.zeros((packed,), dtype=torch.int32, device=device)
    packed_node = torch.arange(packed, dtype=torch.int32, device=device)
    slots = torch.tensor([0, 1], dtype=torch.int32, device=device)
    parameters = torch.zeros((capacity, 6), dtype=torch.float32, device=device)
    parameters[:, 1] = 0.95
    parameters[:, 3] = 1.0
    grammar_mask = torch.zeros((capacity, vocab // 32), dtype=torch.int32, device=device)
    grammar_enabled = torch.zeros((capacity,), dtype=torch.int32, device=device)
    row_mask_index = torch.zeros((packed,), dtype=torch.int32, device=device)
    compact_masks = torch.zeros((1, vocab // 32), dtype=torch.int32, device=device)

    scores = torch.empty((packed, vocab), dtype=torch.float32, device=device)
    packed_top_k = torch.full((packed,), vocab, dtype=torch.int32, device=device)
    packed_top_p = torch.ones((packed,), dtype=torch.float32, device=device)
    part_val = torch.empty((packed, blocks), dtype=torch.float32, device=device)
    part_id = torch.empty((packed, blocks), dtype=torch.int32, device=device)

    _tree_target_scores_packed_kernel[(packed, blocks)](
        logits, histogram, tree_tokens, packed_anc_mask, packed_req, packed_node,
        slots, parameters, grammar_mask, grammar_enabled,
        row_mask_index, compact_masks,
        scores, packed_top_k, packed_top_p, part_val, part_id,
        histogram.stride(0), grammar_mask.stride(0),
        CAPACITY=capacity, W=w, V=vocab,
        HAS_ASYNC_GRAMMAR=True, MAX_PACKED_ROWS=packed,
        ASYNC_MASK_WORDS=compact_masks.stride(0), MAX_MASK_ROWS=1,
        BLOCK=_SCORE_BLOCK, BLOCKS=blocks, num_warps=8,
    )
    draws = torch.empty((packed,), dtype=torch.int64, device=device)
    valid = torch.empty((packed,), dtype=torch.bool, device=device)
    _gumbel_argmax_finish_kernel[(packed,)](
        part_val, part_id, draws, valid,
        BLOCKS=blocks, B_PAD=b_pad, V=vocab, num_warps=4,
    )
    # Empty grammar mask must report invalid instead of silently accepting token 0.
    assert not bool(valid.any().item())

    # Full packed batch: row 0 consumes all 8 packed rows, row 1 is inactive with q0 == packed.
    tree_parent = torch.tensor([[-1, 0, 1, 2, 3, 4, 5, 6], [-1, 0, 1, 2, 3, 4, 5, 6]], dtype=torch.int32, device=device)
    tree_depth = torch.arange(w, dtype=torch.int32, device=device).view(1, w).expand(2, w).contiguous()
    tree_anc_mask = torch.tensor([[(1 << (i + 1)) - 1 for i in range(w)]] * 2, dtype=torch.int32, device=device)
    max_depth = torch.tensor([7, 0], dtype=torch.int32, device=device)
    qsl = torch.tensor([0, 8, 8], dtype=torch.int32, device=device)
    lengths = torch.tensor([8, 0], dtype=torch.int32, device=device)
    active = torch.tensor([True, False], dtype=torch.bool, device=device)
    safe_slots = torch.tensor([0, 1], dtype=torch.int64, device=device)
    req_gen = torch.tensor([1, 1, 0, 0], dtype=torch.int64, device=device)
    async_gen = torch.zeros((capacity,), dtype=torch.int64, device=device)

    tree_path = torch.empty((2, w), dtype=torch.int32, device=device)
    path_inputs = torch.empty((2, w), dtype=torch.int64, device=device)
    path_sample_idx = torch.empty((2 * w,), dtype=torch.int64, device=device)
    acc_tokens = torch.empty((2, w), dtype=torch.int64, device=device)
    acc_proposed = torch.empty((2,), dtype=torch.int32, device=device)
    acc_accepted = torch.empty((2,), dtype=torch.int32, device=device)
    acc_offered = torch.empty((2,), dtype=torch.int32, device=device)
    bonus = torch.empty((2,), dtype=torch.int64, device=device)
    acc_valid = torch.empty((2,), dtype=torch.bool, device=device)
    acc_rng_inc = torch.empty((2,), dtype=torch.int64, device=device)
    acc_surv = torch.empty((2, w - 1), dtype=torch.float32, device=device)

    _tree_walk_accept_op(
        tree_tokens, tree_parent, tree_depth, tree_anc_mask, max_depth,
        qsl, lengths, draws, valid, active,
        row_mask_index, safe_slots, req_gen, async_gen,
        tree_path, path_inputs, path_sample_idx, acc_tokens,
        acc_proposed, acc_accepted, acc_offered, bonus, acc_valid, acc_rng_inc, acc_surv,
        w, True, packed,
    )
    torch.cuda.synchronize(device)
    assert acc_valid.tolist() == [False, False]
    assert acc_accepted.tolist() == [0, 0]
    assert path_sample_idx[w:].tolist() == [-1] * w


def test_markov_prefix_reuse_clears_all_chunks_and_isolates_generations():
    from hyperflare_recipes.recipes.nemotron_h.litetree import LiteTreeMarkovState

    device = torch.device("cuda")
    vocab = 4096
    state = LiteTreeMarkovState(capacity=2, vocab_size=vocab, device=device)

    # Populate slot 0 under generation 1 using high-chunk token IDs (>= 512).
    req_gen = torch.tensor([1, 0], dtype=torch.int64, device=device)
    tokens_g1 = torch.tensor([1024, 2048, 3072], dtype=torch.int64, device=device)
    starts = torch.tensor([0], dtype=torch.int64, device=device)
    lengths = torch.tensor([3], dtype=torch.int32, device=device)
    qsl = torch.tensor([0, 3], dtype=torch.int32, device=device)
    row_slots = torch.tensor([0], dtype=torch.int32, device=device)
    pending = torch.tensor([3500, 0], dtype=torch.int64, device=device)
    state.absorb_prefill(tokens_g1, starts, lengths, qsl, row_slots, req_gen, pending, sample=True)

    ids20 = torch.full((1, 7, 20), 2048, dtype=torch.int32, device=device)
    root = torch.tensor([1024], dtype=torch.int64, device=device)
    feat_g1 = state.compute_features(ids20, root, row_slots, req_gen)
    assert float(feat_g1[0, 0, 20, 0].item()) > 0.0

    # Advancing req_gen without re-absorbing must immediately isolate stale Markov state.
    req_gen_g2 = torch.tensor([2, 0], dtype=torch.int64, device=device)
    feat_stale = state.compute_features(ids20, root, row_slots, req_gen_g2)
    assert float(feat_stale.abs().max().item()) == 0.0

    # Prefix-reused prefill (start != 0) under generation 2 must clear ALL chunks (including 1024).
    tokens_g2 = torch.tensor([10, 20], dtype=torch.int64, device=device)
    state.absorb_prefill(
        tokens_g2,
        torch.tensor([128], dtype=torch.int64, device=device),
        torch.tensor([2], dtype=torch.int32, device=device),
        torch.tensor([0, 2], dtype=torch.int32, device=device),
        row_slots, req_gen_g2,
        torch.tensor([30, 0], dtype=torch.int64, device=device),
        sample=True,
    )
    feat_after_reuse = state.compute_features(ids20, root, row_slots, req_gen_g2)
    assert float(feat_after_reuse.abs().max().item()) == 0.0


def test_prepared_litetree_head_packed_projection_parity():
    import math
    from hyperflare_recipes.recipes.nemotron_h.litetree import (
        LITETREE_CANDIDATES,
        LITETREE_DEPTH,
        LITETREE_NONE_FLOOR,
        PreparedLiteTreeHead,
        _rank_one_hot,
        _rms,
    )

    device = torch.device("cuda")
    torch.manual_seed(17)
    b, d, k = 2, LITETREE_DEPTH, LITETREE_CANDIDATES
    ns = max(9, k + 1)
    hidden, r, hm_dim, mlp_h = 256, 32, 16, 48
    vocab = 128
    ctx_dim = 2 * k + 1 + d
    feat_dim = ctx_dim + ns + 1 + (k + 1) + hm_dim

    weights = {
        "Wh.weight": torch.randn((r, hidden), dtype=torch.float32, device=device) * 0.05,
        "Wu.weight": torch.randn((r, hidden), dtype=torch.float32, device=device) * 0.05,
        "Wv.weight": torch.randn((r, hidden), dtype=torch.float32, device=device) * 0.05,
        "w.weight": torch.randn((1, hidden), dtype=torch.float32, device=device) * 0.05,
        "Wm.weight": torch.randn((hm_dim, r), dtype=torch.float32, device=device) * 0.05,
        "M.weight": torch.randn((r, r), dtype=torch.float32, device=device) * 0.05,
        "q.weight": torch.randn((1, 2 * (k + 1)), dtype=torch.float32, device=device) * 0.05,
        "mlp.0.weight": torch.randn((mlp_h, feat_dim), dtype=torch.float32, device=device) * 0.05,
        "mlp.0.bias": torch.randn((mlp_h,), dtype=torch.float32, device=device) * 0.05,
        "mlp.2.weight": torch.randn((k + 2, mlp_h), dtype=torch.float32, device=device) * 0.05,
        "mlp.2.bias": torch.randn((k + 2,), dtype=torch.float32, device=device) * 0.05,
        "mk_in.weight": torch.randn((mlp_h, k), dtype=torch.float32, device=device) * 0.05,
        "alpha": torch.randn((d,), dtype=torch.float32, device=device) * 0.05,
        "log_a": torch.randn((d,), dtype=torch.float32, device=device) * 0.05,
        "T": torch.randn((d, ns, k), dtype=torch.float32, device=device) * 0.05,
        "eq": torch.randn((d,), dtype=torch.float32, device=device) * 0.05,
        "g": torch.randn((d, r), dtype=torch.float32, device=device) * 0.05,
        "gh": torch.randn((d, r), dtype=torch.float32, device=device) * 0.05,
        "bn": torch.randn((d,), dtype=torch.float32, device=device) * 0.05,
    }
    embedding = torch.randn((vocab, hidden), dtype=torch.bfloat16, device=device) * 0.1
    from b12x.preparation import PreparationSession

    session = PreparationSession()
    head = PreparedLiteTreeHead(weights, embedding, batch=b, depth=d, top_k=k, session=session)
    head.functional(session=session)

    ids = torch.randint(0, vocab, (b, d, k), dtype=torch.int64, device=device)
    raw_logits = torch.randn((b, d, k), dtype=torch.float32, device=device)
    lp = F.log_softmax(raw_logits, dim=-1) - 0.1
    root = torch.randint(0, vocab, (b,), dtype=torch.int64, device=device)
    h_in = torch.randn((b, d, hidden), dtype=torch.bfloat16, device=device)
    mk_feat = torch.rand((b, d, ns, k), dtype=torch.float32, device=device)

    actual = head(ids, lp, root, h_in, mk_feat)

    # Unfused reference using separate Wu, Wv, w linear projections in BF16.
    emb_c = _rms(embedding[ids]).to(torch.bfloat16)
    emb_r = _rms(embedding[root]).to(torch.bfloat16)
    h_b = _rms(h_in).to(torch.bfloat16)
    mass = torch.logsumexp(lp, -1)
    none0 = torch.log(torch.clamp(-torch.expm1(torch.clamp(mass, max=0.0)), min=LITETREE_NONE_FLOOR))
    lp_prev = torch.cat((torch.zeros_like(lp[:, :1]), lp[:, :-1]), dim=1)
    ctx = torch.cat((lp, lp_prev, none0[..., None], torch.eye(d, device=device)[None].expand(b, d, d)), dim=-1)
    pad = torch.full((b, 1, k), -1, dtype=ids.dtype, device=device)
    cf = torch.cat((_rank_one_hot(ids, torch.cat((ids[:, 1:], pad), 1), k),
                    _rank_one_hot(ids, torch.cat((pad, ids[:, :-1]), 1), k)), dim=-1)
    hp = F.layer_norm(F.linear(h_b, weights["Wh.weight"].to(torch.bfloat16)).float(), (r,))
    hm = F.linear(hp, weights["Wm.weight"])
    root_col = root[:, None, None].expand(b, d, 1)
    ptok = torch.cat((root[:, None, None].expand(b, 1, ns), torch.cat((ids[:, :-1], root_col[:, 1:]), -1)), dim=1)
    plp = torch.cat((torch.zeros((b, 1, ns), device=device),
                     torch.cat((lp[:, :-1], torch.zeros((b, d - 1, 1), device=device)), -1)), dim=1)
    feats = torch.cat((
        ctx[:, :, None, :].expand(b, d, ns, ctx.shape[-1]),
        torch.eye(ns, device=device)[None, None].expand(b, d, ns, ns),
        plp[..., None],
        _rank_one_hot(ptok, ids, k),
        hm[:, :, None, :].expand(b, d, ns, hm.shape[-1]),
    ), dim=-1)
    h1 = F.silu(F.linear(feats, weights["mlp.0.weight"], weights["mlp.0.bias"]) + F.linear(mk_feat, weights["mk_in.weight"]))
    o = F.linear(h1, weights["mlp.2.weight"], weights["mlp.2.bias"])
    temp = torch.exp(weights["log_a"][None, :, None] + o[..., k + 1])
    uc = F.layer_norm(F.linear(emb_c, weights["Wu.weight"].to(torch.bfloat16)).float(), (r,))
    ur = F.layer_norm(F.linear(emb_r, weights["Wu.weight"].to(torch.bfloat16)).float(), (r,))
    v = F.linear(emb_c, weights["Wv.weight"].to(torch.bfloat16)).float()
    w_term = F.linear(emb_c, weights["w.weight"].to(torch.bfloat16)).float()[..., 0]
    z = (temp[..., None] * lp[:, :, None, :] + o[..., :k] + weights["alpha"][None, :, None, None] * mk_feat
         + weights["T"][None] + w_term[:, :, None, :]
         + F.linear(cf, weights["q.weight"])[..., 0][:, :, None, :]
         + weights["eq"][None, :, None, None] * (ptok[..., None] == ids[:, :, None, :]).float())
    U = torch.cat((ur[:, None, None, :].expand(b, 1, ns, r),
                   torch.cat((uc[:, :-1], ur[:, None, None, :].expand(b, d - 1, 1, r)), dim=2)), dim=1)
    Q = U * (weights["g"][None, :, None, :] + F.linear(hp, weights["M.weight"])[:, :, None, :]) + (weights["gh"][None] * hp)[:, :, None, :]
    z = z + torch.einsum("bjsr,bjcr->bjsc", Q, v) / math.sqrt(r)
    zn = none0[:, :, None] + weights["bn"][None, :, None] + o[..., k]
    expected = F.log_softmax(torch.cat((z, zn[..., None]), dim=-1), dim=-1)[..., :k]

    torch.testing.assert_close(actual, expected, atol=2e-3, rtol=2e-3)



