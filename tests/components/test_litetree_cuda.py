# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""SM120 CUDA parity tests for LiteTree scorer, tree builder, broadcast, carry, and path-indexed ring commit."""

from __future__ import annotations

import os

from types import SimpleNamespace

import pytest
import torch

from hyperflare_recipes.components.dspark import _build_tree_context_slots
from hyperflare_recipes.components.litetree import (
    DraftTreeBatch,
    PreparedLiteTreeScorer,
    PreparedPipelinedShortlistLiteTree,
    build_best_first_trees_batched,
    hedge_scores_batched,
    run_shortlists_and_score_pipelined,
)
from hyperflare_recipes.components.litetree_weights import (
    LiteTreeConfig,
    LiteTreeWeights,
    litetree_expected_head_shapes,
)
from hyperflare_recipes.components.paged_batch import Metadata
from hyperflare_recipes.components.prediction_carry import (
    DEFAULT_CARRY_TOPK,
    PredictionCarryState,
    extract_topk_carry_from_logits,
)
from hyperflare_recipes.components.tree_broadcast import (
    PreparedTreeBroadcast,
    pack_tree_round_prologue,
    pack_tree_verify_metadata,
)
from hyperflare_recipes.components.vp_markov_shortlists import (
    PreparedVPMarkovShortlists,
)
from hyperflare_recipes.components.window_indices import PreparedWindowIndices

pytestmark = pytest.mark.skipif(
    not (os.environ.get("FLARE_RUN_CUDA_TESTS") == "1" and torch.cuda.is_available()),
    reason="requires CUDA GPU and FLARE_RUN_CUDA_TESTS=1",
)


def test_litetree_cuda_matches_cpu_reference():
    """CUDA LiteTree scorer, Gumbel Hedge, and best-first tree builder match CPU reference."""
    device = torch.device("cuda:0")
    torch.manual_seed(31)
    cfg = LiteTreeConfig(
        top_k=8,
        embed_dim=64,
        hidden_dim=64,
        depth=4,
        rank=32,
        mlp_dim=64,
        hidden_features=8,
    )
    shapes = litetree_expected_head_shapes(cfg)
    raw = {
        k: (torch.randn(shape, dtype=torch.float32) * 0.05)
        for k, shape in shapes.items()
    }

    w_cpu = LiteTreeWeights.from_tensors(cfg, raw, "cpu")
    w_cuda = LiteTreeWeights.from_tensors(cfg, raw, device)
    embed = (torch.randn((128, cfg.embed_dim), dtype=torch.float32) * 0.1).bfloat16()
    scorer_cpu = PreparedLiteTreeScorer(w_cpu, embed)
    scorer_cuda = PreparedLiteTreeScorer(w_cuda, embed.to(device))

    roots = torch.tensor([3, 19], dtype=torch.int64)
    hidden = (
        torch.randn((2, cfg.depth, cfg.hidden_dim), dtype=torch.float32) * 0.1
    ).bfloat16()
    cand_lp = torch.log_softmax(
        torch.randn((2, cfg.depth, cfg.top_k), dtype=torch.float32), dim=-1
    )
    cand_ids = torch.randint(0, 128, (2, cfg.depth, cfg.top_k), dtype=torch.int64)

    s_cpu, n_cpu = scorer_cpu.score(roots, hidden, cand_lp, cand_ids)
    s_gpu, n_gpu = scorer_cuda.score(
        roots.to(device), hidden.to(device), cand_lp.to(device), cand_ids.to(device)
    )
    torch.testing.assert_close(s_gpu.cpu(), s_cpu, rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(n_gpu.cpu(), n_cpu, rtol=1e-2, atol=1e-2)

    seeds = torch.tensor([7, 13], dtype=torch.int64)
    pos = torch.tensor([5, 9], dtype=torch.int64)
    h_c = hedge_scores_batched(s_cpu, cand_ids, cand_lp, seeds, pos)
    h_g = hedge_scores_batched(
        s_gpu, cand_ids.to(device), cand_lp.to(device), seeds.to(device), pos.to(device)
    )
    t_cpu = build_best_first_trees_batched(h_c, cand_ids, roots, pos, max_budget=6)
    t_gpu = build_best_first_trees_batched(
        h_g, cand_ids.to(device), roots.to(device), pos.to(device), max_budget=6
    )
    assert torch.equal(t_gpu.tokens.cpu(), t_cpu.tokens)
    assert torch.equal(t_gpu.parents.cpu(), t_cpu.parents)


def test_tree_window_indices_and_prediction_carry_cuda_parity():
    """CUDA _build_tree_window_indices_kernel and PredictionCarryState match CPU reference."""
    device = torch.device("cuda:0")
    meta_cpu = Metadata(
        token_ids=torch.tensor([1, 2, 3, 4], dtype=torch.int64),
        positions=torch.tensor([10, 11, 11, 12], dtype=torch.int64),
        requests=torch.tensor([0, 0, 0, 0], dtype=torch.int32),
        query_start_loc=torch.tensor([0, 4], dtype=torch.int32),
        starts=torch.tensor([10], dtype=torch.int64),
        lengths=torch.tensor([4], dtype=torch.int32),
        state_rows=torch.tensor([0], dtype=torch.int64),
        page_table=torch.zeros((1, 1), dtype=torch.int32),
        token_page_table=torch.zeros((4, 1), dtype=torch.int32),
        live_counts=torch.tensor([4, 1], dtype=torch.int32),
        sample_indices=torch.arange(4, dtype=torch.int64),
        max_query_tokens=4,
    )
    meta_gpu = Metadata(
        **{
            k: (v.to(device) if isinstance(v, torch.Tensor) else v)
            for k, v in meta_cpu.__dict__.items()
        }
    )
    parents = torch.tensor([-1, 0, 0, 2], dtype=torch.int32)
    w_cpu = PreparedWindowIndices(
        meta_cpu, mode="verify", tokens=4, page_size=132, width=132
    ).functional()
    w_gpu = PreparedWindowIndices(
        meta_gpu, mode="verify", tokens=4, page_size=132, width=132
    ).functional()
    out_c = w_cpu(meta_cpu, tree_parents=parents)
    out_g = w_gpu(meta_gpu, tree_parents=parents.to(device))
    assert torch.equal(out_g.window_slots.cpu(), out_c.window_slots)
    assert torch.equal(out_g.window_lengths.cpu(), out_c.window_lengths)
    assert torch.equal(out_g.window_indices.cpu(), out_c.window_indices)

    # Also verify compact_slots=True on multi-request batch with inactive row.
    meta2_cpu = Metadata(
        token_ids=torch.tensor([1, 2, 3, 4, 5, 6, 7, 0], dtype=torch.int64),
        positions=torch.tensor([10, 11, 11, 12, 20, 21, 22, -1], dtype=torch.int64),
        requests=torch.tensor([0, 0, 0, 0, 1, 1, 1, 1], dtype=torch.int32),
        query_start_loc=torch.tensor([0, 4, 8], dtype=torch.int32),
        starts=torch.tensor([10, 20], dtype=torch.int64),
        lengths=torch.tensor([4, 3], dtype=torch.int32),
        state_rows=torch.tensor([1, 2], dtype=torch.int64),
        page_table=torch.zeros((2, 1), dtype=torch.int32),
        token_page_table=torch.zeros((8, 1), dtype=torch.int32),
        live_counts=torch.tensor([7, 2], dtype=torch.int32),
        sample_indices=torch.arange(8, dtype=torch.int64),
        max_query_tokens=4,
    )
    meta2_gpu = Metadata(
        **{
            k: (v.to(device) if isinstance(v, torch.Tensor) else v)
            for k, v in meta2_cpu.__dict__.items()
        }
    )
    parents2 = torch.tensor([-1, 0, 0, 2, -1, 0, 1, -1], dtype=torch.int32)
    wc_cpu = PreparedWindowIndices(
        meta2_cpu, mode="verify", tokens=8, page_size=132, width=132, compact_slots=True
    ).functional()
    wc_gpu = PreparedWindowIndices(
        meta2_gpu, mode="verify", tokens=8, page_size=132, width=132, compact_slots=True
    ).functional()
    oc_c = wc_cpu(meta2_cpu, tree_parents=parents2)
    oc_g = wc_gpu(meta2_gpu, tree_parents=parents2.to(device))
    assert oc_g.window_slots.cpu().tolist() == [0, 1, 2, 3, 4, 5, 6, -1]
    assert torch.equal(oc_g.window_slots.cpu(), oc_c.window_slots)
    assert torch.equal(oc_g.window_lengths.cpu(), oc_c.window_lengths)
    assert torch.equal(oc_g.window_indices.cpu(), oc_c.window_indices)

    # Full PredictionCarryState CUDA vs CPU parity (footprint, update, rejected guard, blend, invalidate).
    full_carry = PredictionCarryState.allocate(64, 16, device, topk=DEFAULT_CARRY_TOPK)
    assert full_carry.nbytes < 50 * 1024

    carry_cpu = PredictionCarryState.allocate(4, 4, "cpu", topk=4, mask_id=99)
    carry_gpu = PredictionCarryState.allocate(4, 4, device, topk=4, mask_id=99)
    logits_cpu = torch.randn((2, 4, 128), dtype=torch.float32)
    logits_cpu[0, 2, 99] = 10.0
    ids_c, probs_c = extract_topk_carry_from_logits(
        logits_cpu, topk=4, temperature=0.8, mask_id=99
    )
    ids_g, probs_g = extract_topk_carry_from_logits(
        logits_cpu.to(device), topk=4, temperature=0.8, mask_id=99
    )
    assert torch.equal(ids_g.cpu(), ids_c)
    torch.testing.assert_close(probs_g.cpu(), probs_c, rtol=1e-4, atol=1e-4)

    ids_g0, probs_g0 = extract_topk_carry_from_logits(
        logits_cpu.to(device), topk=4, temperature=0.0, mask_id=99
    )
    ids_c0, probs_c0 = extract_topk_carry_from_logits(
        logits_cpu, topk=4, temperature=0.0, mask_id=99
    )
    assert torch.equal(ids_g0.cpu(), ids_c0)
    assert torch.equal(probs_g0.cpu(), probs_c0)

    # Tensor temperature single-topk path matches CPU and compiles cleanly with fullgraph=True.
    temps_cpu = torch.tensor([0.0, 0.7], dtype=torch.float32)
    ids_ct, probs_ct = extract_topk_carry_from_logits(
        logits_cpu, topk=4, temperature=temps_cpu, mask_id=99
    )
    compiled_extract = torch.compile(
        lambda lg, tm: extract_topk_carry_from_logits(
            lg, topk=4, temperature=tm, mask_id=99
        ),
        fullgraph=True,
    )
    ids_gt, probs_gt = compiled_extract(logits_cpu.to(device), temps_cpu.to(device))
    assert torch.equal(ids_gt.cpu(), ids_ct)
    torch.testing.assert_close(probs_gt.cpu(), probs_ct, rtol=1e-4, atol=1e-4)

    # CUDA tree window indices fail closed on visible, replay_start, and page_size outside (128, 192].
    with pytest.raises(ValueError, match="visible or replay_start"):
        w_gpu(
            meta_gpu,
            visible=(torch.zeros(4, device=device), torch.zeros(4, device=device)),
            tree_parents=parents.to(device),
        )
    with pytest.raises(ValueError, match="visible or replay_start"):
        w_gpu(
            meta_gpu,
            replay_start=torch.zeros(1, dtype=torch.int64, device=device),
            tree_parents=parents.to(device),
        )
    for bad_page_size in (128, 193):
        bad_w = PreparedWindowIndices(
            meta_gpu, mode="verify", tokens=4, page_size=bad_page_size, width=128
        ).functional()
        with pytest.raises(ValueError, match="128 < page_size <= 192"):
            bad_w(meta_gpu, tree_parents=parents.to(device))
    assert torch.equal(probs_g0.cpu(), probs_c0)

    # Per-request mixed [B] tensor temperatures (0.0 + 0.7) CUDA vs CPU parity.
    temps_mix = torch.tensor([0.0, 0.7], dtype=torch.float32)
    ids_cm, probs_cm = extract_topk_carry_from_logits(
        logits_cpu, topk=4, temperature=temps_mix, mask_id=99
    )
    ids_gm, probs_gm = extract_topk_carry_from_logits(
        logits_cpu.to(device), topk=4, temperature=temps_mix.to(device), mask_id=99
    )
    assert torch.equal(ids_gm.cpu(), ids_cm)
    torch.testing.assert_close(probs_gm.cpu(), probs_cm, rtol=1e-4, atol=1e-4)

    carry_src_rows = torch.tensor([[0, 2, 3, -1], [0, 2, -1, -1]], dtype=torch.int32)
    verify_tokens = torch.tensor([[1, 2, 42, 43], [1, 2, 77, 78]], dtype=torch.int64)
    bonus = torch.tensor([42, 88], dtype=torch.int64)
    slots = torch.tensor([1, 2], dtype=torch.int32)
    gens = torch.tensor([5, 5], dtype=torch.int64)
    active = torch.tensor([True, True])
    starts_c = torch.tensor([10, 20], dtype=torch.int64)
    acc_c = torch.tensor([2, 1], dtype=torch.int32)
    carry_cpu.update(
        ids_c,
        probs_c,
        bonus,
        slots,
        gens,
        active,
        starts=starts_c,
        accepted_counts=acc_c,
        carry_src_rows=carry_src_rows,
        verify_tokens=verify_tokens,
    )
    carry_gpu.update(
        ids_g,
        probs_g,
        bonus.to(device),
        slots.to(device),
        gens.to(device),
        active.to(device),
        starts=starts_c.to(device),
        accepted_counts=acc_c.to(device),
        carry_src_rows=carry_src_rows.to(device),
        verify_tokens=verify_tokens.to(device),
    )
    assert torch.equal(carry_gpu.ids.cpu(), carry_cpu.ids)
    torch.testing.assert_close(
        carry_gpu.probs.cpu(), carry_cpu.probs, rtol=1e-3, atol=1e-3
    )
    assert torch.equal(carry_gpu.valid.cpu(), carry_cpu.valid)
    assert torch.equal(carry_gpu.expected_start.cpu(), carry_cpu.expected_start)

    emb_cpu = torch.randn((128, 32), dtype=torch.bfloat16)
    next_starts = starts_c + acc_c.to(torch.int64)
    for acc_fp32 in (True, False):
        b_c = carry_cpu.blend_embeddings(
            emb_cpu,
            slots,
            gens,
            bonus,
            active,
            starts=next_starts,
            block_size=4,
            accumulate_fp32=acc_fp32,
        )
        b_g = carry_gpu.blend_embeddings(
            emb_cpu.to(device),
            slots.to(device),
            gens.to(device),
            bonus.to(device),
            active.to(device),
            starts=next_starts.to(device),
            block_size=4,
            accumulate_fp32=acc_fp32,
        )
        torch.testing.assert_close(b_g.cpu(), b_c, rtol=1e-2, atol=2e-2)

    # Stale start and stale pending token reject carry identically on CUDA and CPU.
    stale_s_g = carry_gpu.blend_embeddings(
        emb_cpu.to(device),
        slots.to(device),
        gens.to(device),
        bonus.to(device),
        active.to(device),
        starts=(next_starts + 1).to(device),
        block_size=4,
    )
    torch.testing.assert_close(stale_s_g[1].cpu(), emb_cpu[99])
    stale_p_g = carry_gpu.blend_embeddings(
        emb_cpu.to(device),
        slots.to(device),
        gens.to(device),
        (bonus + 1).to(device),
        active.to(device),
        starts=next_starts.to(device),
        block_size=4,
    )
    torch.testing.assert_close(stale_p_g[1].cpu(), emb_cpu[99])

    carry_gpu.invalidate(slots.to(device), torch.tensor([True, False], device=device))
    assert not carry_gpu.valid[1].item()
    assert carry_gpu.expected_start[1].item() == 0
    assert carry_gpu.valid[2].item()
    carry_gpu.reset()
    assert not carry_gpu.valid.any()
    assert (carry_gpu.expected_start == 0).all()


@pytest.mark.parametrize("has_markov", [False, True])
@pytest.mark.parametrize("fuse_hedge", [False, True])
def test_litetree_pipelined_scorer_cuda_parity_and_fullgraph_compile(
    has_markov: bool, fuse_hedge: bool
):
    """Pipelined VP shortlist + LiteTree scoring matches eager parity and compiles with fullgraph=True."""
    device = torch.device("cuda:0")
    torch.manual_seed(73 + int(has_markov) * 10 + int(fuse_hedge))
    vocab, batch, depth, k = 128, 2, 4, 8
    cfg = LiteTreeConfig(
        top_k=k,
        embed_dim=64,
        hidden_dim=64,
        depth=depth,
        rank=32,
        mlp_dim=64,
        hidden_features=8,
    )
    shapes = litetree_expected_head_shapes(cfg)
    raw = {
        name: (torch.randn(shape, dtype=torch.float32) * 0.05)
        for name, shape in shapes.items()
    }

    mk_tensors = None
    if has_markov:
        mk_tensors = {
            "markov_embed.weight": (
                torch.randn((vocab, 16), dtype=torch.float32) * 0.1
            ).bfloat16(),
            "markov_head.weight": (
                torch.randn((vocab, 16), dtype=torch.float32) * 0.1
            ).bfloat16(),
            "markov_gate_logits": torch.linspace(-0.2, 0.3, depth, dtype=torch.float32),
        }
    w_gpu = LiteTreeWeights.from_tensors(cfg, raw, device, markov_tensors=mk_tensors)
    embed = (
        (torch.randn((vocab, cfg.embed_dim), dtype=torch.float32) * 0.1)
        .bfloat16()
        .to(device)
    )
    scorer = PreparedLiteTreeScorer(w_gpu, embed)

    # Use a distinct Markov rank on vp_shortlist when has_markov=True to verify start_prepare_root safety.
    vp_mk_emb = (
        (torch.randn((vocab, 24), dtype=torch.float32) * 0.1).bfloat16().to(device)
        if has_markov
        else None
    )
    vp_mk_head = (
        (torch.randn((vocab, 24), dtype=torch.float32) * 0.1).bfloat16().to(device)
        if has_markov
        else None
    )
    vp = PreparedVPMarkovShortlists(
        batch=batch,
        depth=depth,
        top_k=k,
        local_vocab=vocab,
        vocab_size=vocab,
        start=0,
        world_size=1,
        device=device,
        markov_embed=vp_mk_emb,
        markov_head=vp_mk_head,
    )

    aux_stream = torch.cuda.Stream(device=device)
    pipelined = PreparedPipelinedShortlistLiteTree(
        vp, scorer, auxiliary_stream=aux_stream
    )
    logits = torch.randn((batch, depth, vocab), dtype=torch.float32, device=device)
    roots = torch.tensor([5, 17], dtype=torch.int64, device=device)
    hidden = (
        torch.randn((batch, depth, cfg.hidden_dim), dtype=torch.float32, device=device)
        * 0.1
    ).bfloat16()
    seeds = torch.tensor([111, 222], dtype=torch.int64, device=device)
    rpos = torch.tensor([8, 15], dtype=torch.int64, device=device)
    hedge_w = 0.5 if fuse_hedge else 0.0

    # Eager non-pipelined reference.
    lp_ref, ids_ref = vp(logits, roots)
    if fuse_hedge:
        sc_ref, none_ref, hed_ref = scorer.score_with_hedge(
            roots,
            hidden,
            lp_ref,
            ids_ref,
            seeds=seeds,
            root_positions=rpos,
            hedge_w=hedge_w,
        )
    else:
        sc_ref, none_ref = scorer.score(roots, hidden, lp_ref, ids_ref)
        hed_ref = None

    # Eager pipelined execution matches reference.
    lp_p, ids_p, sc_p, none_p, hed_p = run_shortlists_and_score_pipelined(
        vp,
        scorer,
        logits,
        roots,
        hidden,
        auxiliary_stream=aux_stream,
        seeds=seeds if fuse_hedge else None,
        root_positions=rpos if fuse_hedge else None,
        hedge_w=hedge_w,
    )
    assert torch.equal(ids_p, ids_ref)
    torch.testing.assert_close(lp_p, lp_ref, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(sc_p, sc_ref, rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(none_p, none_ref, rtol=1e-2, atol=1e-2)
    if fuse_hedge:
        assert hed_p is not None and hed_ref is not None
        torch.testing.assert_close(hed_p, hed_ref, rtol=1e-2, atol=1e-2)
    else:
        assert hed_p is None

    # torch.compile(fullgraph=True) exercises functionalization across fork_root, fork_hidden, depth_step, join_stream.
    aux_handle = int(aux_stream.cuda_stream)

    def _compiled_fn(lgt, rts, hid):
        r_st, mk_d0, r_pend = scorer.start_prepare_root(
            rts, auxiliary_stream_handle=aux_handle, vp_shortlist=vp
        )
        h_st, h_pend = scorer.start_prepare_hidden(
            hid, auxiliary_stream_handle=aux_handle
        )
        PreparedLiteTreeScorer.join_auxiliary(
            [r_pend, h_pend],
            [lgt],
            auxiliary_stream_handle=aux_handle,
        )
        return pipelined(
            lgt,
            rts,
            hid,
            seeds=seeds if fuse_hedge else None,
            root_positions=rpos if fuse_hedge else None,
            hedge_w=hedge_w,
            root_state=r_st,
            hidden_state=h_st,
            precomputed_markov_d0=mk_d0,
        )

    compiled = torch.compile(_compiled_fn, fullgraph=True)
    lp_c, ids_c, sc_c, none_c, hed_c = compiled(logits, roots, hidden)
    torch.cuda.synchronize()
    assert torch.equal(ids_c, ids_ref)
    torch.testing.assert_close(sc_c, sc_ref, rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(none_c, none_ref, rtol=1e-2, atol=1e-2)
    if fuse_hedge:
        assert hed_c is not None and hed_ref is not None
        torch.testing.assert_close(hed_c, hed_ref, rtol=1e-2, atol=1e-2)


def test_litetree_max_odd_nodes_wide_confidence_cuda_cpu_parity():
    """CUDA _lattice_tree_lazy_batched_kernel matches CPU bit-for-bit under max_odd_nodes + confidence_width > max_budget."""
    device = torch.device("cuda:0")
    scores_cpu = torch.tensor(
        [
            [[[-0.1, -0.2, -0.3, -0.4]] * 5],
            [[[-0.1, -0.2, -0.3, -0.4]] * 5],
        ],
        dtype=torch.float32,
    )
    ids_cpu = torch.tensor([[[10, 11, 12, 13]], [[20, 21, 22, 23]]], dtype=torch.int64)
    roots_cpu = torch.tensor([1, 2], dtype=torch.int64)
    rpos_cpu = torch.tensor([10, 10], dtype=torch.int64)
    max_odd_cpu = torch.tensor([1, 0], dtype=torch.int32)

    t_cpu = build_best_first_trees_batched(
        scores_cpu,
        ids_cpu,
        roots_cpu,
        rpos_cpu,
        max_budget=6,
        confidence_width=12,
        max_odd_nodes=max_odd_cpu,
    )
    t_gpu = build_best_first_trees_batched(
        scores_cpu.to(device),
        ids_cpu.to(device),
        roots_cpu.to(device),
        rpos_cpu.to(device),
        max_budget=6,
        confidence_width=12,
        max_odd_nodes=max_odd_cpu.to(device),
    )
    assert torch.equal(t_gpu.lengths.cpu(), t_cpu.lengths)
    assert torch.equal(t_gpu.tokens.cpu(), t_cpu.tokens)
    assert torch.equal(t_gpu.parents.cpu(), t_cpu.parents)
    assert torch.equal(t_gpu.depths.cpu(), t_cpu.depths)
    assert torch.equal(t_gpu.positions.cpu(), t_cpu.positions)
    assert t_gpu.confidence_depths is not None and t_cpu.confidence_depths is not None
    assert torch.equal(t_gpu.confidence_depths.cpu(), t_cpu.confidence_depths)


def test_tree_broadcast_strided_prologue_and_dspark_tree_slots_cuda_parity():
    """CUDA PreparedTreeBroadcast, pack_tree_round_prologue (strided inputs), and _build_tree_context_slots match CPU."""
    device = torch.device("cuda:0")
    batch, width, cap, out_d = 2, 4, 4, 3
    tree_cpu = DraftTreeBatch(
        tokens=torch.tensor([[10, 20, 30, 40], [11, 21, 31, 41]], dtype=torch.int64),
        parents=torch.tensor([[-1, 0, 0, 2], [-1, 0, 1, 2]], dtype=torch.int32),
        depths=torch.tensor([[0, 1, 1, 2], [0, 1, 2, 3]], dtype=torch.int32),
        positions=torch.tensor([[5, 6, 6, 7], [12, 13, 14, -1]], dtype=torch.int64),
        lengths=torch.tensor([4, 3], dtype=torch.int32),
        reach_probs=torch.tensor(
            [[1.0, 0.5, 0.4, 0.2], [1.0, 0.6, 0.3, 0.1]], dtype=torch.float32
        ),
        selected_budget=torch.tensor([4, 3], dtype=torch.int32),
        confidence_reach_probs=torch.tensor(
            [[1.0, 0.5, 0.4, 0.2], [1.0, 0.6, 0.3, 0.1]], dtype=torch.float32
        ),
        confidence_depths=torch.tensor([[0, 1, 1, 2], [0, 1, 2, 3]], dtype=torch.int32),
    )
    tree_gpu = DraftTreeBatch(
        **{
            k: (v.to(device) if isinstance(v, torch.Tensor) else v)
            for k, v in tree_cpu.__dict__.items()
        }
    )

    def _sim_gather_bm(pkt: torch.Tensor) -> torch.Tensor:
        poison = torch.full_like(pkt, -999.0)
        return torch.cat([pkt, poison, poison, poison], dim=-1)

    b_cpu = PreparedTreeBroadcast(
        batch=batch,
        width=width,
        world_size=4,
        device="cpu",
        gather_fn=_sim_gather_bm,
        packet_row_words=16,
    )
    b_gpu = PreparedTreeBroadcast(
        batch=batch,
        width=width,
        world_size=4,
        device=device,
        gather_fn=_sim_gather_bm,
        packet_row_words=16,
    )
    starts = torch.tensor([5, 12], dtype=torch.int64)
    state_rows = torch.tensor([1, 2], dtype=torch.int64)
    active = torch.tensor([True, False])
    page_table = torch.zeros((batch, 2), dtype=torch.int32)
    qsl = torch.arange(0, batch * width + 1, width, dtype=torch.int32)
    live_counts = torch.tensor([batch * width, batch], dtype=torch.int32)
    sample_indices = torch.arange(batch * width, dtype=torch.int64)
    requests = torch.arange(batch, dtype=torch.int32).repeat_interleave(width)
    conf_c = torch.full((2, cap, out_d), -1.0, dtype=torch.float32)
    conf_g = conf_c.to(device)
    frame = torch.tensor([1], dtype=torch.int64)

    ot_c, om_c, op_c = b_cpu.broadcast_and_prepare_verify(
        tree_cpu,
        starts=starts,
        state_rows=state_rows,
        page_table=page_table,
        active=active,
        qsl=qsl,
        live_counts=live_counts,
        sample_indices=sample_indices,
        requests=requests,
        confidence_output=conf_c,
        confidence_frame=frame,
    )
    ot_g, om_g, op_g = b_gpu.broadcast_and_prepare_verify(
        tree_gpu,
        starts=starts.to(device),
        state_rows=state_rows.to(device),
        page_table=page_table.to(device),
        active=active.to(device),
        qsl=qsl.to(device),
        live_counts=live_counts.to(device),
        sample_indices=sample_indices.to(device),
        requests=requests.to(device),
        confidence_output=conf_g,
        confidence_frame=frame.to(device),
    )
    assert torch.equal(ot_g.tokens.cpu(), ot_c.tokens)
    assert torch.equal(om_g.positions.cpu(), om_c.positions)
    assert torch.equal(op_g.cpu(), op_c)
    torch.testing.assert_close(conf_g.cpu(), conf_c, rtol=1e-5, atol=1e-5)

    pm_g, pp_g = pack_tree_verify_metadata(
        tree_gpu,
        starts=starts.to(device),
        state_rows=state_rows.to(device),
        page_table=page_table.to(device),
        active=active.to(device),
    )
    assert torch.equal(pm_g.positions.cpu(), om_c.positions)
    assert torch.equal(pp_g.cpu(), op_c)

    # Strided pack_tree_round_prologue CUDA vs CPU parity (non-contiguous state_pool, state_rows, page_tables, params).
    p_cap, p_batch, p_w, p_blk, p_vocab, p_mb = 6, 3, 8, 4, 1024, 4
    st_pool = torch.full((p_cap, 256), -111, dtype=torch.int64)
    st_pool[:, 17] = torch.tensor([100, 126, 250, 300, 400, 500], dtype=torch.int64)
    sr_pool = torch.full((p_cap, 12), -222, dtype=torch.int64)
    sr_pool[:, 5] = torch.tensor([10, 11, 12, 13, 14, 15], dtype=torch.int64)
    pt_back = torch.full((p_cap, 10), -55, dtype=torch.int32)
    for r in range(p_cap):
        pt_back[r, :p_mb] = torch.tensor(
            [r * 10 + j for j in range(p_mb)], dtype=torch.int32
        )
    prm_back = torch.full((p_cap, 5), -9.0, dtype=torch.float32)
    prm_back[:, 2] = torch.tensor([0.5, 0.7, 0.9, 1.1, 1.3, 1.5], dtype=torch.float32)

    kw_cpu = dict(
        row_slots=torch.tensor([4, 1, 3], dtype=torch.int32),
        row_gens=torch.tensor([7, 8, 9], dtype=torch.int64),
        live_rows=torch.tensor([2], dtype=torch.int32),
        req_gen=torch.tensor([0, 8, 0, 9, 7, 0], dtype=torch.int64),
        req_status=torch.tensor([0, 1, 0, 1, 1, 0], dtype=torch.int32),
        req_consumed=st_pool[:, 17],
        req_state_rows=sr_pool[:, 5],
        req_pending=torch.tensor([0, 42, 0, 99, 77, 0], dtype=torch.int64),
        req_page_tables=pt_back[:, :p_mb],
        req_seed_i64=torch.tensor([1, 2, 3, 4, -(1 << 63) + 55, 6], dtype=torch.int64),
        req_params=prm_back[:, 2],
        req_max_new=torch.tensor([10, 10, 10, 10, 10, 10], dtype=torch.int64),
        req_gen_toks=torch.tensor([0, 7, 0, 0, 2, 0], dtype=torch.int64),
        host_limits=torch.tensor([8, 6, 8], dtype=torch.int32),
        batch=p_batch,
        width=p_w,
        block_len=p_blk,
        capacity=p_cap,
        vocab=p_vocab,
        max_blocks=p_mb,
        noise_token_id=999,
        scratch_page_nonneg=False,
    )
    st_pool_g = st_pool.to(device)
    sr_pool_g = sr_pool.to(device)
    pt_back_g = pt_back.to(device)
    prm_back_g = prm_back.to(device)
    kw_gpu = {
        k: (v.to(device) if isinstance(v, torch.Tensor) else v)
        for k, v in kw_cpu.items()
    }
    kw_gpu["req_consumed"] = st_pool_g[:, 17]
    kw_gpu["req_state_rows"] = sr_pool_g[:, 5]
    kw_gpu["req_page_tables"] = pt_back_g[:, :p_mb]
    kw_gpu["req_params"] = prm_back_g[:, 2]

    res_c = pack_tree_round_prologue(**kw_cpu)
    res_g = pack_tree_round_prologue(**kw_gpu)
    for tc, tg in zip(res_c, res_g, strict=True):
        assert torch.equal(tg.cpu(), tc)
    # Inactive row 2 masks OutTemps to 1.0 and OutTokenLimits to 0 on both CPU and CUDA.
    torch.testing.assert_close(
        res_g[5].cpu(), torch.tensor([1.3, 0.7, 1.0], dtype=torch.float32)
    )
    assert res_g[6].cpu().tolist() == [8, 3, 0]

    # dspark _build_tree_context_slots CUDA vs CPU parity (negative sentinel + OOB + counts > path_width).
    ds_meta_cpu = SimpleNamespace(
        positions=torch.tensor([10, 11, 12, 13, 20, 21, 22, 23], dtype=torch.int64),
        query_start_loc=torch.tensor([0, 4, 8], dtype=torch.int32),
        starts=torch.tensor([10, 20], dtype=torch.int64),
        state_rows=torch.tensor([1, 2], dtype=torch.int64),
    )
    ds_meta_gpu = SimpleNamespace(
        **{k: v.to(device) for k, v in ds_meta_cpu.__dict__.items()}
    )
    ds_counts = torch.tensor([6, 4], dtype=torch.int32)
    ds_path = torch.tensor([[0, 2, -1, 1], [0, -1, 5, 2]], dtype=torch.int32)
    s_c = _build_tree_context_slots(ds_meta_cpu, ds_counts, ds_path)
    s_g = _build_tree_context_slots(
        ds_meta_gpu, ds_counts.to(device), ds_path.to(device)
    )
    assert torch.equal(s_g.cpu(), s_c)

    # Full-graph torch.compile functionalization with optional reach_probs/confidence_reach_probs/req_params=None.
    tree_none_g = DraftTreeBatch(
        tokens=tree_gpu.tokens,
        parents=tree_gpu.parents,
        depths=tree_gpu.depths,
        positions=tree_gpu.positions,
        lengths=tree_gpu.lengths,
        reach_probs=None,
        selected_budget=None,
        confidence_reach_probs=None,
        confidence_depths=None,
    )

    @torch.compile(fullgraph=True)
    def _compiled_bcast_none(s):
        return b_gpu(tree_none_g, starts=s).tokens

    @torch.compile(fullgraph=True)
    def _compiled_fused_none(s, sr, pt, act):
        return b_gpu.broadcast_and_prepare_verify(
            tree_none_g,
            starts=s,
            state_rows=sr,
            page_table=pt,
            active=act,
            qsl=qsl.to(device),
            live_counts=live_counts.to(device),
            sample_indices=sample_indices.to(device),
            requests=requests.to(device),
        )[1].positions

    kw_gpu_no_params = {**kw_gpu, "req_params": None}
    kw_cpu_no_params = {**kw_cpu, "req_params": None}

    @torch.compile(fullgraph=True)
    def _compiled_prologue_none():
        return pack_tree_round_prologue(**kw_gpu_no_params)

    assert torch.equal(_compiled_bcast_none(starts.to(device)).cpu(), tree_cpu.tokens)
    fused_pos = _compiled_fused_none(
        starts.to(device),
        state_rows.to(device),
        page_table.to(device),
        active.to(device),
    )
    assert torch.equal(fused_pos.cpu(), om_c.positions)
    res_c_np = pack_tree_round_prologue(**kw_cpu_no_params)
    res_g_np = _compiled_prologue_none()
    for tc, tg in zip(res_c_np, res_g_np, strict=True):
        assert torch.equal(tg.cpu(), tc)


def test_litetree_pipelined_non_contiguous_hidden_and_intervening_work_cuda():
    """Eager and torch.compile(fullgraph=True) LiteTree auxiliary overlap keeps non-contiguous hidden temporaries live."""
    device = torch.device("cuda:0")
    batch, depth, top_k, vocab, h_dim, rank, mlp_dim = 2, 4, 8, 256, 256, 32, 64
    torch.manual_seed(703)
    cfg = LiteTreeConfig(
        top_k=top_k,
        embed_dim=h_dim,
        hidden_dim=h_dim,
        depth=depth,
        rank=rank,
        mlp_dim=mlp_dim,
        hidden_features=16,
    )
    shapes = litetree_expected_head_shapes(cfg)
    tensors = {
        k: (torch.randn(shape, dtype=torch.float32, device=device) * 0.05)
        for k, shape in shapes.items()
    }
    weights = LiteTreeWeights.from_tensors(cfg, tensors, device)
    embed = torch.randn((vocab, h_dim), dtype=torch.bfloat16, device=device) * 0.1
    mk_embed = torch.randn((vocab, 32), dtype=torch.bfloat16, device=device) * 0.1
    mk_head = torch.randn((vocab, 32), dtype=torch.bfloat16, device=device) * 0.1
    mk_gate = torch.randn((depth,), dtype=torch.float32, device=device) * 0.3

    scorer = PreparedLiteTreeScorer(
        weights,
        embed,
        markov_embed=mk_embed,
        markov_head=mk_head,
        markov_gate_logits=mk_gate,
        bf16_projections=True,
    )
    vp = PreparedVPMarkovShortlists(
        batch=batch,
        depth=depth,
        top_k=top_k,
        vocab_size=vocab,
        local_vocab=vocab,
        start=0,
        world_size=1,
        device=device,
        markov_embed=mk_embed,
        markov_head=mk_head,
        parent_mix_k=1,
    )
    aux_stream = torch.cuda.Stream(device=device)
    aux_handle = int(aux_stream.cuda_stream)
    pipelined = PreparedPipelinedShortlistLiteTree(
        vp, scorer, auxiliary_stream=aux_stream
    )

    x_wide = (
        torch.randn((batch, depth + 4, h_dim), dtype=torch.bfloat16, device=device)
        * 0.25
    )
    hidden_nc = x_wide[:, :depth, :]
    assert not hidden_nc.is_contiguous()
    logits = torch.randn((batch, depth, vocab), dtype=torch.float32, device=device)
    roots = torch.tensor([5, 19], dtype=torch.int64, device=device)
    temps = torch.tensor([0.85, 1.15], dtype=torch.float32, device=device)
    seeds = torch.tensor([111, 222], dtype=torch.int64, device=device)
    rpos = torch.tensor([31, 47], dtype=torch.int64, device=device)
    proj_w = torch.randn((h_dim, h_dim), dtype=torch.bfloat16, device=device) * 0.05

    lp_ref, ids_ref = vp(logits, roots, temperatures=temps)
    sc_ref, none_ref, hed_ref = scorer.score_with_hedge(
        roots,
        hidden_nc.contiguous(),
        lp_ref,
        ids_ref,
        seeds=seeds,
        root_positions=rpos,
        hedge_w=0.5,
        temperatures=temps,
    )

    # 1. Eager non-contiguous hidden with hidden_state=None, root_state=None.
    lp_e, ids_e, sc_e, none_e, hed_e = pipelined(
        logits,
        roots,
        hidden_nc,
        temperatures=temps,
        seeds=seeds,
        root_positions=rpos,
        hedge_w=0.5,
    )
    torch.cuda.synchronize()
    assert torch.equal(ids_e, ids_ref)
    torch.testing.assert_close(lp_e, lp_ref, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(sc_e, sc_ref, rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(none_e, none_ref, rtol=1e-2, atol=1e-2)
    assert hed_e is not None and hed_ref is not None
    torch.testing.assert_close(hed_e, hed_ref, rtol=1e-2, atol=1e-2)

    # 2. Compiled fullgraph non-contiguous hidden_state=None with intervening allocator pressure.
    @torch.compile(fullgraph=True)
    def _compiled_inline(lgt, rts, xw, t_in, s_in, rp_in):
        hid_slice = xw[:, :depth, :]
        # Intervening main-stream allocation/compute before pipelined call.
        scratch_tmp = torch.matmul(xw.reshape(-1, h_dim), proj_w)
        lgt_adj = (
            lgt
            + scratch_tmp[: batch * depth, :vocab].float().view(batch, depth, vocab)
            * 0.0
        )
        return pipelined(
            lgt_adj,
            rts,
            hid_slice,
            temperatures=t_in,
            seeds=s_in,
            root_positions=rp_in,
            hedge_w=0.5,
        )

    lp_c1, ids_c1, sc_c1, none_c1, hed_c1 = _compiled_inline(
        logits, roots, x_wide, temps, seeds, rpos
    )
    torch.cuda.synchronize()
    assert torch.equal(ids_c1, ids_ref)
    torch.testing.assert_close(sc_c1, sc_ref, rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(none_c1, none_ref, rtol=1e-2, atol=1e-2)
    assert hed_c1 is not None
    torch.testing.assert_close(hed_c1, hed_ref, rtol=1e-2, atol=1e-2)

    # 3. Compiled fullgraph explicit fork -> heavy intervening main-stream work -> join -> pipelined(precomputed).
    @torch.compile(fullgraph=True)
    def _compiled_fork_join(lgt, rts, xw, t_in, s_in, rp_in):
        head_hidden = xw[:, :depth, :].contiguous()
        r_st, mk_d0, r_pend = scorer.start_prepare_root(
            rts, auxiliary_stream_handle=aux_handle, vp_shortlist=vp, anchors=(xw,)
        )
        h_st, h_pend = scorer.start_prepare_hidden(
            head_hidden, auxiliary_stream_handle=aux_handle, anchors=(xw,)
        )
        # Main-stream allocations & matmuls while aux stream reads head_hidden and roots64.
        churn = torch.matmul(xw.reshape(-1, h_dim), proj_w)
        churn = torch.matmul(churn, proj_w)
        lgt_main = (
            lgt + churn[: batch * depth, :vocab].float().view(batch, depth, vocab) * 0.0
        )
        PreparedLiteTreeScorer.join_auxiliary(
            [r_pend, h_pend],
            [lgt_main],
            auxiliary_stream_handle=aux_handle,
        )
        return pipelined(
            lgt_main,
            rts,
            head_hidden,
            temperatures=t_in,
            seeds=s_in,
            root_positions=rp_in,
            hedge_w=0.5,
            root_state=r_st,
            hidden_state=h_st,
            precomputed_markov_d0=mk_d0,
        )

    lp_c2, ids_c2, sc_c2, none_c2, hed_c2 = _compiled_fork_join(
        logits, roots, x_wide, temps, seeds, rpos
    )
    torch.cuda.synchronize()
    assert torch.equal(ids_c2, ids_ref)
    torch.testing.assert_close(sc_c2, sc_ref, rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(none_c2, none_ref, rtol=1e-2, atol=1e-2)
    assert hed_c2 is not None
    torch.testing.assert_close(hed_c2, hed_ref, rtol=1e-2, atol=1e-2)


def test_litetree_scorer_cuda_fails_closed_on_mismatched_states():
    """CUDA LiteTree scorer and pipelined scoring fail closed on depth, batch, shape, and contiguity mismatches."""
    from hyperflare_recipes.components.litetree import (
        LiteTreeHiddenState,
        LiteTreeRootState,
    )

    device = torch.device("cuda:0")
    torch.manual_seed(709)
    vocab, batch, full_d, sub_d, k = 128, 2, 4, 2, 8
    cfg = LiteTreeConfig(
        top_k=k,
        embed_dim=64,
        hidden_dim=64,
        depth=full_d,
        rank=32,
        mlp_dim=64,
        hidden_features=8,
    )
    shapes = litetree_expected_head_shapes(cfg)
    raw = {
        name: (torch.randn(shape, dtype=torch.float32) * 0.05)
        for name, shape in shapes.items()
    }
    w_cpu = LiteTreeWeights.from_tensors(cfg, raw, "cpu")
    w_gpu = LiteTreeWeights.from_tensors(cfg, raw, device)
    embed_cpu = (
        torch.randn((vocab, cfg.embed_dim), dtype=torch.float32) * 0.1
    ).bfloat16()
    scorer_cpu = PreparedLiteTreeScorer(w_cpu, embed_cpu)
    scorer_gpu = PreparedLiteTreeScorer(w_gpu, embed_cpu.to(device))

    vp = PreparedVPMarkovShortlists(
        batch=batch,
        depth=full_d,
        top_k=k,
        local_vocab=vocab,
        vocab_size=vocab,
        start=0,
        world_size=1,
        device=device,
    )
    aux_stream = torch.cuda.Stream(device=device)
    aux_handle = int(aux_stream.cuda_stream)

    roots_cpu = torch.tensor([3, 19], dtype=torch.int64)
    roots = roots_cpu.to(device)
    hid_sub_cpu = (
        torch.randn((batch, sub_d, cfg.hidden_dim), dtype=torch.float32) * 0.1
    ).bfloat16()
    hid_sub = hid_sub_cpu.to(device)
    hid_short = torch.randn(
        (batch, 1, cfg.hidden_dim), dtype=torch.bfloat16, device=device
    )
    hid_full = torch.randn(
        (batch, full_d, cfg.hidden_dim), dtype=torch.bfloat16, device=device
    )
    logits_sub = torch.randn((batch, sub_d, vocab), dtype=torch.float32, device=device)
    lp_sub, ids_sub = vp(logits_sub, roots)
    seeds = torch.tensor([11, 22], dtype=torch.int64, device=device)
    rpos = torch.tensor([5, 9], dtype=torch.int64, device=device)

    # Valid reduced-depth sub_d < full_d matches CPU reference on CUDA eager and compiled paths.
    r_ok = scorer_gpu.prepare_root(roots)
    h_ok = scorer_gpu.prepare_hidden(hid_sub)
    s_cpu, n_cpu = scorer_cpu.score(roots_cpu, hid_sub_cpu, lp_sub.cpu(), ids_sub.cpu())
    s_gpu, n_gpu = scorer_gpu.score(
        roots, hid_sub, lp_sub, ids_sub, root_state=r_ok, hidden_state=h_ok
    )
    torch.testing.assert_close(s_gpu.cpu(), s_cpu, rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(n_gpu.cpu(), n_cpu, rtol=1e-2, atol=1e-2)

    @torch.compile(fullgraph=True)
    def _compiled_sub_depth(rts, hid, lp_in, ids_in):
        r_st = scorer_gpu.prepare_root(rts)
        h_st = scorer_gpu.prepare_hidden(hid)
        return scorer_gpu.score(
            rts, hid, lp_in, ids_in, root_state=r_st, hidden_state=h_st
        )

    s_comp, n_comp = _compiled_sub_depth(roots, hid_sub, lp_sub, ids_sub)
    torch.testing.assert_close(s_comp.cpu(), s_cpu, rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(n_comp.cpu(), n_cpu, rtol=1e-2, atol=1e-2)

    # Invalid prepare_hidden / start_prepare_hidden inputs fail closed on CUDA.
    with pytest.raises(ValueError, match="hidden depth in"):
        scorer_gpu.prepare_hidden(
            torch.empty(
                (batch, full_d + 1, cfg.hidden_dim), dtype=torch.bfloat16, device=device
            )
        )
    with pytest.raises(ValueError, match="hidden dim =="):
        scorer_gpu.start_prepare_hidden(
            torch.empty(
                (batch, sub_d, cfg.hidden_dim + 8), dtype=torch.bfloat16, device=device
            ),
            auxiliary_stream_handle=aux_handle,
        )

    # Mismatched depth, batch, non-contiguous slices, and log_p shape fail closed without OOB GPU reads.
    h_short = scorer_gpu.prepare_hidden(hid_short)  # depth=1 < sub_d=2
    h_full = scorer_gpu.prepare_hidden(hid_full)  # depth=4 > sub_d=2 at batch=2
    h_nc = LiteTreeHiddenState(
        depth=sub_d,
        g_mix=h_full.g_mix[:, :sub_d, :],
        gh_hp=h_ok.gh_hp,
        mlp_h_term=h_ok.mlp_h_term,
    )
    assert not h_nc.g_mix.is_contiguous()
    r_bad_batch = scorer_gpu.prepare_root(
        torch.tensor([1, 2, 3], dtype=torch.int64, device=device)
    )
    r_nc = LiteTreeRootState(
        roots=torch.arange(batch * 2, dtype=torch.int64, device=device)[::2],
        u_root=r_ok.u_root,
    )
    assert not r_nc.roots.is_contiguous()

    with pytest.raises(ValueError, match="log_p shape"):
        scorer_gpu.score(roots, hid_sub, lp_sub[:, :1, :], ids_sub)
    with pytest.raises(ValueError, match="log_p shape"):
        scorer_gpu.score_with_hedge(
            roots,
            hid_sub,
            lp_sub[:, :1, :],
            ids_sub,
            seeds=seeds,
            root_positions=rpos,
            hedge_w=0.5,
        )

    for hid_in, r_st, h_st, pattern in (
        (hid_short, None, None, "hidden depth =="),
        (hid_full, None, None, "hidden depth =="),
        (hid_sub, r_ok, h_short, "LiteTreeHiddenState.depth"),
        (hid_sub, r_ok, h_full, "LiteTreeHiddenState.depth"),
        (hid_sub, r_ok, h_nc, "must be contiguous"),
        (hid_sub, r_bad_batch, h_ok, "roots shape"),
        (hid_sub, r_nc, h_ok, "must be contiguous"),
    ):
        with pytest.raises(ValueError, match=pattern):
            scorer_gpu.score(
                roots, hid_in, lp_sub, ids_sub, root_state=r_st, hidden_state=h_st
            )
        with pytest.raises(ValueError, match=pattern):
            scorer_gpu.score_with_hedge(
                roots,
                hid_in,
                lp_sub,
                ids_sub,
                seeds=seeds,
                root_positions=rpos,
                hedge_w=0.5,
                root_state=r_st,
                hidden_state=h_st,
            )
        with pytest.raises(ValueError, match=pattern):
            run_shortlists_and_score_pipelined(
                vp,
                scorer_gpu,
                logits_sub,
                roots,
                hid_in,
                auxiliary_stream=aux_stream,
                seeds=seeds,
                root_positions=rpos,
                hedge_w=0.5,
                root_state=r_st,
                hidden_state=h_st,
            )
    torch.cuda.synchronize()
