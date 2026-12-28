# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU contract and reference parity tests for LiteTree weights, scorer, tree builder, and window indices."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from ignition.preparation import rebuild_manifest
from hyperflare_recipes.components.litetree import (
    DraftTreeBatch,
    PreparedLiteTreeScorer,
    build_best_first_trees_batched,
    compute_tree_depth_survival_confidence,
    hedge_scores_batched,
    select_cost_optimal_tree_budget,
    truncate_draft_trees_batched,
)
from hyperflare_recipes.components.litetree_weights import (
    LiteTreeConfig,
    LiteTreeWeights,
    MarkovFusionSidecar,
    litetree_expected_head_shapes,
)
from hyperflare_recipes.components.paged_batch import Metadata
from hyperflare_recipes.components.window_indices import PreparedWindowIndices


def _make_tiny_litetree(
    *,
    top_k: int = 4,
    depth: int = 3,
    embed_dim: int = 16,
    hidden_dim: int = 16,
    rank: int = 8,
):
    torch.manual_seed(13)
    cfg = LiteTreeConfig(
        top_k=top_k,
        embed_dim=embed_dim,
        hidden_dim=hidden_dim,
        depth=depth,
        rank=rank,
        mlp_dim=16,
        hidden_features=4,
    )
    shapes = litetree_expected_head_shapes(cfg)
    tensors = {
        k: (torch.randn(shape, dtype=torch.float32) * 0.05)
        for k, shape in shapes.items()
    }
    weights = LiteTreeWeights.from_tensors(cfg, tensors, "cpu")
    return cfg, weights


def test_litetree_config_weights_and_manifest_registration():
    """LiteTreeWeights validates shapes, registers with rebuild_manifest, and enforces config bounds."""
    cfg, w = _make_tiny_litetree()
    assert w.config == cfg
    for cls in (LiteTreeWeights, MarkovFusionSidecar):
        key = f"{cls.__module__}.{cls.__qualname__}"
        assert key in rebuild_manifest.CONTAINER_FIELDS

    with pytest.raises(ValueError, match="missing required keys"):
        LiteTreeConfig.from_dict({"K": 8})
    with pytest.raises(ValueError, match="LiteTree K must be in"):
        LiteTreeConfig.from_dict(
            {"K": 1, "d_embed": 16, "d_h": 16, "depth": 3, "hid": 16, "m_h": 4, "r": 8}
        )


def test_litetree_scorer_zero_mean_markov_fusion_hedge_tree_builder_and_confidence():
    """PreparedLiteTreeScorer, Gumbel Hedge, best-first tree builder, and survival confidence run cleanly on CPU."""
    cfg, weights = _make_tiny_litetree(
        top_k=4, depth=3, embed_dim=16, hidden_dim=16, rank=8
    )
    vocab = 32
    torch.manual_seed(19)
    embed = torch.randn((vocab, cfg.embed_dim), dtype=torch.bfloat16) * 0.1
    mk_embed = torch.randn((vocab, 8), dtype=torch.bfloat16) * 0.1
    mk_head = torch.randn((vocab, 8), dtype=torch.bfloat16) * 0.1
    gate_logits = torch.zeros((cfg.depth,), dtype=torch.float32)
    scorer = PreparedLiteTreeScorer(
        weights,
        embed,
        markov_embed=mk_embed,
        markov_head=mk_head,
        markov_gate_logits=gate_logits,
    )

    batch = 2
    roots = torch.tensor([1, 2], dtype=torch.int64)
    hidden = torch.randn((batch, cfg.depth, cfg.hidden_dim), dtype=torch.bfloat16) * 0.1
    cand_lp = torch.log_softmax(
        torch.randn((batch, cfg.depth, cfg.top_k), dtype=torch.float32), dim=-1
    )
    cand_ids = torch.tensor(
        [
            [[3, 4, 5, 6], [7, 8, 9, 10], [11, 12, 13, 14]],
            [[4, 5, 6, 7], [8, 9, 10, 11], [12, 13, 14, 15]],
        ],
        dtype=torch.int64,
    )

    scores, none_lp = scorer.score(roots, hidden, cand_lp, cand_ids)
    assert tuple(scores.shape) == (batch, cfg.depth, cfg.top_k + 1, cfg.top_k)
    assert tuple(none_lp.shape) == (batch, cfg.depth, cfg.top_k + 1)
    assert torch.isfinite(scores).all()
    assert torch.isfinite(none_lp).all()
    # Normalized probabilities across K candidates + NONE bucket sum to 1.0 for every parent state.
    total_mass = scores.exp().sum(dim=-1) + none_lp.exp()
    torch.testing.assert_close(
        total_mass, torch.ones_like(total_mass), rtol=1e-4, atol=1e-4
    )

    # Hedging produces finite scores and best-first builder produces valid rooted trees.
    seeds = torch.tensor([101, 202], dtype=torch.int64)
    root_pos = torch.tensor([10, 20], dtype=torch.int64)
    hedged = hedge_scores_batched(scores, cand_ids, cand_lp, seeds, root_pos)
    assert hedged.shape == scores.shape and torch.isfinite(hedged).all()
    tree = build_best_first_trees_batched(
        hedged, cand_ids, roots, root_pos, max_budget=6
    )
    assert isinstance(tree, DraftTreeBatch)
    assert tuple(tree.tokens.shape) == (batch, 6)
    assert (tree.parents[:, 0] == -1).all()
    assert (tree.depths[:, 0] == 0).all()
    assert (tree.lengths >= 1).all() and (tree.lengths <= 6).all()

    # Truncation and cost-optimal budget selection respect requested widths.
    trunc = truncate_draft_trees_batched(tree, torch.tensor([4, 3], dtype=torch.int32))
    assert trunc.lengths.tolist() == [4, 3]
    opt_bud, _, _ = select_cost_optimal_tree_budget(
        tree.reach_probs, candidate_widths=(4, 6), cost_ms=(5.0, 7.0)
    )
    assert all(b in (4, 6) for b in opt_bud.tolist())

    # Depth survival confidence stays in [0, 1] and zeroes inactive rows.
    conf = compute_tree_depth_survival_confidence(
        tree.reach_probs,
        tree.depths,
        active=torch.tensor([True, False]),
        max_drafts=5,
    )
    assert tuple(conf.shape) == (batch, 5)
    assert (conf[0] >= 0.0).all() and (conf[0] <= 1.0).all()
    assert (conf[1] == 0.0).all()


def test_prepared_window_indices_tree_parents_isolates_sibling_branches():
    """PreparedWindowIndices with tree_parents exposes ancestors only and keeps sibling branches isolated."""
    # Single request with 4 tree nodes: root 0 (pos=10) -> child 1 (pos=11, parent=0),
    # sibling child 2 (pos=11, parent=0), grandchild 3 (pos=12, parent=2).
    meta = Metadata(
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
    tree_parents = torch.tensor([-1, 0, 0, 2], dtype=torch.int32)
    win = PreparedWindowIndices(
        meta, mode="verify", tokens=4, page_size=132, width=132
    ).functional()
    out = win(meta, tree_parents=tree_parents)

    assert out.window_slots.tolist() == [128, 129, 130, 131]
    assert out.window_lengths.tolist() == [11, 12, 12, 13]
    # Node 3 (grandchild of 0 via 2) sees prefix [0..9] + staged [128 (node 0), 130 (node 2), 131 (node 3)] (NOT 129).
    row3 = out.window_indices[3, :13].tolist()
    assert row3[:10] == list(range(10))
    assert row3[10:] == [128, 130, 131]
    assert 129 not in row3


def test_prepared_window_indices_compact_slots_with_tree_parents():
    """PreparedWindowIndices(compact_slots=True) emits compact staging slots while preserving virtual SWA indices."""
    meta = Metadata(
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
    tree_parents = torch.tensor([-1, 0, 0, 2, -1, 0, 1, -1], dtype=torch.int32)
    win = PreparedWindowIndices(
        meta, mode="verify", tokens=8, page_size=132, width=132, compact_slots=True
    ).functional()
    out = win(meta, tree_parents=tree_parents)

    # Compact write slots stay within [0, batch * (page_size - 128)) = [0, 8); inactive slot is -1.
    assert out.window_slots.tolist() == [0, 1, 2, 3, 4, 5, 6, -1]
    assert out.window_lengths.tolist() == [11, 12, 12, 13, 21, 22, 23, 0]
    # Virtual SWA indices still use req * page_size + 128 + anc_node and keep sibling branches isolated.
    row3 = out.window_indices[3, :13].tolist()
    assert row3[:10] == list(range(10))
    assert row3[10:] == [128, 130, 131]
    row6 = out.window_indices[6, :23].tolist()
    assert row6[:20] == [132 + p for p in range(20)]
    assert row6[20:] == [132 + 128 + 0, 132 + 128 + 1, 132 + 128 + 2]
    assert (out.window_indices[7] == -1).all()


def test_litetree_weights_sidecar_precision_contract_no_silent_downcast():
    """MarkovFusionSidecar validates dtypes explicitly and preserves FP32 and BF16 without silent downcast."""
    cfg, _ = _make_tiny_litetree(top_k=4, depth=3, embed_dim=16, hidden_dim=16, rank=8)
    shapes = litetree_expected_head_shapes(cfg)
    head_tensors = {
        k: torch.zeros(shape, dtype=torch.float32) for k, shape in shapes.items()
    }

    for dtype in (torch.bfloat16, torch.float32):
        mk = {
            "markov_embed.weight": torch.randn((32, 8), dtype=dtype),
            "markov_head.weight": torch.randn((32, 8), dtype=dtype),
            "markov_gate_logits": torch.zeros((cfg.depth,), dtype=torch.float32),
        }
        loaded = LiteTreeWeights.from_tensors(
            cfg, head_tensors, "cpu", markov_tensors=mk
        )
        assert loaded.markov_fusion is not None
        assert loaded.markov_fusion.markov_embed.dtype == dtype
        assert loaded.markov_fusion.markov_head.dtype == dtype
        assert loaded.markov_fusion.gate_logits.dtype == torch.float32

    with pytest.raises(ValueError, match="matching checkpoint dtype"):
        LiteTreeWeights.from_tensors(
            cfg,
            head_tensors,
            "cpu",
            markov_tensors={
                "markov_embed.weight": torch.zeros((32, 8), dtype=torch.bfloat16),
                "markov_head.weight": torch.zeros((32, 8), dtype=torch.float32),
                "markov_gate_logits": torch.zeros((cfg.depth,), dtype=torch.float32),
            },
        )
    with pytest.raises(ValueError, match="matching checkpoint dtype"):
        LiteTreeWeights.from_tensors(
            cfg,
            head_tensors,
            "cpu",
            markov_tensors={
                "markov_embed.weight": torch.zeros((32, 8), dtype=torch.float16),
                "markov_head.weight": torch.zeros((32, 8), dtype=torch.float16),
                "markov_gate_logits": torch.zeros((cfg.depth,), dtype=torch.float32),
            },
        )
    with pytest.raises(ValueError, match="markov_gate_logits requires FP32"):
        LiteTreeWeights.from_tensors(
            cfg,
            head_tensors,
            "cpu",
            markov_tensors={
                "markov_embed.weight": torch.zeros((32, 8), dtype=torch.bfloat16),
                "markov_head.weight": torch.zeros((32, 8), dtype=torch.bfloat16),
                "markov_gate_logits": torch.zeros((cfg.depth,), dtype=torch.bfloat16),
            },
        )


def test_build_best_first_trees_max_odd_nodes_wide_confidence_no_holes():
    """Stalling on max_odd_nodes with confidence_width > max_budget produces contiguous trees with zero holes."""
    # Single depth (rows=1): all children of even root_pos=10 are odd (pos=11).
    scores = torch.tensor(
        [
            [[[-0.1, -0.2, -0.3, -0.4]] * 5],
            [[[-0.1, -0.2, -0.3, -0.4]] * 5],
        ],
        dtype=torch.float32,
    )
    ids = torch.tensor([[[10, 11, 12, 13]], [[20, 21, 22, 23]]], dtype=torch.int64)
    roots = torch.tensor([1, 2], dtype=torch.int64)
    root_pos = torch.tensor([10, 10], dtype=torch.int64)
    max_odd = torch.tensor([1, 0], dtype=torch.int32)

    tree = build_best_first_trees_batched(
        scores,
        ids,
        roots,
        root_pos,
        max_budget=6,
        confidence_width=12,
        max_odd_nodes=max_odd,
    )
    assert tree.lengths.tolist() == [2, 1]
    assert tree.parents[0].tolist() == [-1, 0, -1, -1, -1, -1]
    assert tree.depths[0].tolist() == [0, 1, -1, -1, -1, -1]
    assert tree.positions[0].tolist() == [10, 11, -1, -1, -1, -1]
    assert tree.parents[1].tolist() == [-1, -1, -1, -1, -1, -1]
    assert tree.depths[1].tolist() == [0, -1, -1, -1, -1, -1]
    # Confidence outputs stop cleanly at stall without resuming at node >= max_budget.
    assert tree.confidence_depths is not None
    assert tree.confidence_depths[0].tolist() == [0, 1] + [-1] * 10
    assert tree.confidence_depths[1].tolist() == [0] + [-1] * 11


def test_litetree_root_state_pipelined_cpu_and_fake_mode_disjointness():
    """LiteTreeRootState stores (roots, u_root), pipelined CPU scoring matches direct scoring, and custom ops reject aliasing."""
    from dataclasses import fields

    from torch._subclasses.fake_tensor import FakeTensorMode

    from hyperflare_recipes.components.litetree import (
        LiteTreeRootState,
        PreparedPipelinedShortlistLiteTree,
        _litetree_fork_hidden,
        _litetree_fork_root,
        _litetree_join_stream,
        _litetree_pipelined_depth_step,
        run_shortlists_and_score_pipelined,
    )
    from hyperflare_recipes.components.vp_markov_shortlists import (
        build_markov_coupled_shortlists,
        make_markov_logits_fn,
    )

    assert tuple(f.name for f in fields(LiteTreeRootState)) == ("roots", "u_root")

    cfg, weights = _make_tiny_litetree(
        top_k=4, depth=3, embed_dim=16, hidden_dim=16, rank=8
    )
    vocab = 32
    torch.manual_seed(41)
    embed = torch.randn((vocab, cfg.embed_dim), dtype=torch.bfloat16) * 0.1
    mk_embed = torch.randn((vocab, 8), dtype=torch.bfloat16) * 0.1
    mk_head = torch.randn((vocab, 8), dtype=torch.bfloat16) * 0.1
    scorer = PreparedLiteTreeScorer(
        weights, embed, markov_embed=mk_embed, markov_head=mk_head
    )
    roots = torch.tensor([1, 2], dtype=torch.int64)
    r_state = scorer.prepare_root(roots)
    assert tuple(r_state.u_root.shape) == (2, 1, cfg.rank)

    mk_fn = make_markov_logits_fn(mk_embed, mk_head)

    class _CpuShortlists:
        batch = 2
        depth = cfg.depth
        top_k = cfg.top_k
        local_vocab = vocab

        def __call__(
            self, base_logits, rts, *, temperatures=None, precomputed_markov_d0=None
        ):
            del precomputed_markov_d0
            return build_markov_coupled_shortlists(
                base_logits,
                rts,
                top_k=self.top_k,
                markov_root_fn=mk_fn,
                temperatures=temperatures,
            )

    vp = _CpuShortlists()
    logits = torch.randn((2, cfg.depth, vocab), dtype=torch.float32)
    hidden = torch.randn((2, cfg.depth, cfg.hidden_dim), dtype=torch.bfloat16) * 0.1
    seeds = torch.tensor([11, 22], dtype=torch.int64)
    root_pos = torch.tensor([5, 8], dtype=torch.int64)

    runner = PreparedPipelinedShortlistLiteTree(vp, scorer)
    lp_p, ids_p, sc_p, none_p, hed_p = runner(
        logits, roots, hidden, seeds=seeds, root_positions=root_pos, hedge_w=0.5
    )
    lp_ref, ids_ref = vp(logits, roots)
    sc_ref, none_ref, hed_ref = scorer.score_with_hedge(
        roots,
        hidden,
        lp_ref,
        ids_ref,
        seeds=seeds,
        root_positions=root_pos,
        hedge_w=0.5,
    )
    assert torch.equal(ids_p, ids_ref)
    torch.testing.assert_close(lp_p, lp_ref)
    torch.testing.assert_close(sc_p, sc_ref)
    torch.testing.assert_close(none_p, none_ref)
    assert hed_p is not None and hed_ref is not None
    torch.testing.assert_close(hed_p, hed_ref)

    _, _, sc_no_h, _, hed_none = run_shortlists_and_score_pipelined(
        vp, scorer, logits, roots, hidden, hedge_w=0.0
    )
    assert hed_none is None
    torch.testing.assert_close(sc_no_h, sc_ref)

    # FakeTensorMode exercises every custom op's register_fake disjointness check on CPU without a GPU.
    with FakeTensorMode():

        def _t(n=4):
            return torch.empty((n,), dtype=torch.float32)

        # Disjoint fork_root / fork_hidden / join_stream succeed.
        in_r = [_t() for _ in range(7)]
        out_r = [_t() for _ in range(4)]
        _litetree_fork_root(*in_r, *out_r, False, False, False, 0)
        with pytest.raises(ValueError, match="may not alias"):
            _litetree_fork_root(
                *in_r, out_r[0], out_r[1], out_r[1], out_r[3], False, False, False, 0
            )

        in_h = [_t() for _ in range(8)]
        out_h = [_t() for _ in range(7)]
        _litetree_fork_hidden(*in_h, *out_h, False, 0)
        with pytest.raises(ValueError, match="may not alias"):
            _litetree_fork_hidden(
                *in_h,
                out_h[0],
                out_h[1],
                out_h[2],
                out_h[3],
                out_h[4],
                out_h[5],
                in_h[0],
                False,
                0,
            )

        in_step = [_t() for _ in range(32)]
        out_step = [_t() for _ in range(12)]
        _litetree_pipelined_depth_step(
            0,
            -1,
            True,
            1,
            *in_step,
            *out_step,
            False,
            False,
            False,
            False,
            1.0,
            0.25,
            False,
            0.0,
            0.95,
            False,
            1.0,
            0,
        )
        # Aliasing markov_bias_buf (out_step[6]) to bilinear_buf (out_step[5]) fails fast.
        bad_mk = list(out_step)
        bad_mk[6] = bad_mk[5]
        with pytest.raises(ValueError, match="may not alias"):
            _litetree_pipelined_depth_step(
                0,
                -1,
                True,
                1,
                *in_step,
                *bad_mk,
                False,
                False,
                False,
                False,
                1.0,
                0.25,
                False,
                0.0,
                0.95,
                False,
                1.0,
                0,
            )
        # Aliasing out_hedged (out_step[11]) to out_scores (out_step[9]) fails fast.
        bad_hed = list(out_step)
        bad_hed[11] = bad_hed[9]
        with pytest.raises(ValueError, match="may not alias"):
            _litetree_pipelined_depth_step(
                0,
                -1,
                True,
                1,
                *in_step,
                *bad_hed,
                False,
                False,
                False,
                False,
                1.0,
                0.25,
                False,
                0.0,
                0.95,
                False,
                1.0,
                0,
            )
        # Join stream succeeds with disjoint outputs/dependencies and fails on overlap or empty outputs.
        j_out = [_t(), _t()]
        j_dep = [_t(), _t()]
        _litetree_join_stream(j_out, j_dep, 0)
        with pytest.raises(ValueError, match="may not alias"):
            _litetree_join_stream(j_out, [j_dep[0], j_out[0]], 0)
        with pytest.raises(ValueError, match="at least one output"):
            _litetree_join_stream([], j_dep, 0)


def test_litetree_and_tree_ancestor_capacity_cost_and_selector_contracts(monkeypatch):
    """Capacity bounds, explicit cost_ms, selector.select_cache reuse, and dspark tree-slot guards fail closed."""
    from hyperflare_recipes.components import mxfp4_indexer
    from hyperflare_recipes.components import tree_ancestor_selection as tas
    from hyperflare_recipes.components.dspark import (
        PreparedContext,
        _build_tree_context_slots,
    )

    # 1. build_best_first_trees_batched rejects K > 64, rows > 64, and omitted cost_ms.
    with pytest.raises(ValueError, match="1 <= K <= 64"):
        build_best_first_trees_batched(
            torch.zeros((1, 2, 66, 65)),
            torch.zeros((1, 2, 65), dtype=torch.int64),
            torch.zeros((1,), dtype=torch.int64),
            torch.zeros((1,), dtype=torch.int64),
        )
    with pytest.raises(ValueError, match="1 <= rows"):
        build_best_first_trees_batched(
            torch.zeros((1, 65, 5, 4)),
            torch.zeros((1, 65, 4), dtype=torch.int64),
            torch.zeros((1,), dtype=torch.int64),
            torch.zeros((1,), dtype=torch.int64),
        )
    with pytest.raises(ValueError, match="cost_ms must be provided explicitly"):
        build_best_first_trees_batched(
            torch.zeros((1, 2, 5, 4)),
            torch.zeros((1, 2, 4), dtype=torch.int64),
            torch.zeros((1,), dtype=torch.int64),
            torch.zeros((1,), dtype=torch.int64),
            candidate_widths=(4, 6),
        )
    with pytest.raises(TypeError):
        select_cost_optimal_tree_budget(torch.ones((1, 6)))  # type: ignore[call-arg]

    # 2. build_tree_global_kv_geometry enforces max_query_tokens <= 64 and scratch page record capacity.
    meta_ok = SimpleNamespace(
        positions=torch.tensor([10, 11, 11, 12], dtype=torch.int64),
        requests=torch.tensor([0, 0, 0, 0], dtype=torch.int32),
        starts=torch.tensor([10], dtype=torch.int64),
        query_start_loc=torch.tensor([0, 4], dtype=torch.int32),
        state_rows=torch.tensor([1], dtype=torch.int64),
        page_table=torch.tensor([[0, 1]], dtype=torch.int32),
        max_query_tokens=4,
    )
    parents = torch.tensor([-1, 0, 0, 2], dtype=torch.int32)
    geom = tas.build_tree_global_kv_geometry(
        meta_ok, ratio=2, tree_parents=parents, scratch_page_id=1
    )
    assert geom.physical_slots[1].item() >= 0 and geom.physical_slots[2].item() >= 0
    assert geom.physical_slots[1].item() != geom.physical_slots[2].item()

    meta_wide = SimpleNamespace(**{**meta_ok.__dict__, "max_query_tokens": 65})
    with pytest.raises(ValueError, match="1 <= max_query_tokens <= 64"):
        tas.build_tree_global_kv_geometry(meta_wide, ratio=2, tree_parents=parents)

    meta_overflow = SimpleNamespace(
        positions=torch.zeros((80,), dtype=torch.int64),
        requests=torch.zeros((80,), dtype=torch.int32),
        starts=torch.zeros((2,), dtype=torch.int64),
        query_start_loc=torch.tensor([0, 40, 80], dtype=torch.int32),
        state_rows=torch.tensor([1, 2], dtype=torch.int64),
        page_table=torch.tensor([[0, 1], [0, 1]], dtype=torch.int32),
        max_query_tokens=40,
    )
    with pytest.raises(ValueError, match="scratch page holds at most 64"):
        tas.build_tree_global_kv_geometry(
            meta_overflow,
            ratio=2,
            tree_parents=torch.full((80,), -1, dtype=torch.int32),
            scratch_page_id=1,
        )

    # 3. _run_selector_with_scores delegates to mxfp4_indexer._dispatch_select with select_cache and merge_state gating.
    calls = []

    def _fake_dispatch(*core_args, **kw):
        calls.append((core_args, kw))

    monkeypatch.setattr(tas, "_dispatch_mxfp4_select", _fake_dispatch)
    monkeypatch.setattr(tas, "_dsa_supports_persistent_merge_state", lambda: False)
    cache_write = torch.zeros((2, 8), dtype=torch.uint8)
    cache_select = torch.ones((2, 8), dtype=torch.uint8)
    merge_buf = torch.zeros((4,), dtype=torch.int32)
    fake_selector = SimpleNamespace(
        arguments=None,
        cache=cache_write,
        select_cache=cache_select,
        merge_state=merge_buf,
        has_request_ids=False,
        has_request_mapping=False,
        uses_multiquery=False,
        plan=SimpleNamespace(handle=7),
        layouts={
            "q_mxfp4": ((2, 32, 64), (32 * 64, 64, 1), torch.uint8),
            "q_scales": ((2, 32, 4), (32 * 4, 4, 1), torch.uint8),
            "output_indices": ((2, 512), (512, 1), torch.int32),
            "candidate_output": None,
            "candidate_output_lengths": None,
        },
        scratch_layout=(((64,), torch.uint8),),
    )
    tas._run_selector_with_scores(
        fake_selector,
        torch.zeros((2, 32, 128), dtype=torch.bfloat16),
        torch.zeros((2, 32), dtype=torch.bfloat16),
        torch.zeros((2, 2), dtype=torch.int32),
        torch.zeros((2,), dtype=torch.int32),
        torch.zeros((1,), dtype=torch.int32),
        quantized=(
            torch.zeros((2, 32, 64), dtype=torch.uint8),
            torch.zeros((2, 32, 4), dtype=torch.uint8),
        ),
    )
    assert len(calls) == 1
    assert calls[0][0][3] is cache_select
    assert calls[0][1]["merge_state"] is None
    assert calls[0][1]["output_scores"].shape == (2, 512)

    monkeypatch.setattr(tas, "_dsa_supports_persistent_merge_state", lambda: True)
    tas._run_selector_with_scores(
        fake_selector,
        torch.zeros((2, 32, 128), dtype=torch.bfloat16),
        torch.zeros((2, 32), dtype=torch.bfloat16),
        torch.zeros((2, 2), dtype=torch.int32),
        torch.zeros((2,), dtype=torch.int32),
        torch.zeros((1,), dtype=torch.int32),
        quantized=(
            torch.zeros((2, 32, 64), dtype=torch.uint8),
            torch.zeros((2, 32, 4), dtype=torch.uint8),
        ),
    )
    assert calls[1][1]["merge_state"] is merge_buf
    assert mxfp4_indexer._dispatch_select is not None

    # 4. dspark _build_tree_context_slots prevents cross-request corruption on -1 / OOB and rejects compact=True.
    ds_meta = SimpleNamespace(
        positions=torch.tensor([10, 11, 12, 13, 20, 21, 22, 23], dtype=torch.int64),
        query_start_loc=torch.tensor([0, 4, 8], dtype=torch.int32),
        starts=torch.tensor([10, 20], dtype=torch.int64),
        state_rows=torch.tensor([1, 2], dtype=torch.int64),
    )
    # Req 0 has count=6 > path_width=4; Req 1 has -1 sentinel (must NOT hit slot 3!) and local_node=5 (>= q_end).
    counts = torch.tensor([6, 4], dtype=torch.int32)
    accepted_path = torch.tensor([[0, 2, -1, 1], [0, -1, 5, 2]], dtype=torch.int32)
    ctx_slots = _build_tree_context_slots(ds_meta, counts, accepted_path)
    assert ctx_slots[0].item() == 1 * 128 + 10
    assert ctx_slots[2].item() == 1 * 128 + 11
    assert ctx_slots[1].item() == 1 * 128 + 13
    assert ctx_slots[3].item() == -1  # Protected from request 1's -1 sentinel!
    assert ctx_slots[4].item() == 2 * 128 + 20
    assert ctx_slots[6].item() == 2 * 128 + 23
    assert ctx_slots[5].item() == -1 and ctx_slots[7].item() == -1

    compact_ctx = object.__new__(PreparedContext)
    compact_ctx.compact = True
    with pytest.raises(ValueError, match="incompatible with compact=True"):
        compact_ctx(torch.zeros((1, 8)), counts, ds_meta, accepted_path=accepted_path)


def test_pin_tree_candidates_and_parallel_tail_plan_contracts_cpu(monkeypatch):
    """Verify flare::pin_tree_candidates FakeTensor/layout dispatch, parallel tail plan grid, and litetree scale_arg disjointness."""
    import b12x.preparation.types as b12x_types
    from torch._subclasses.fake_tensor import FakeTensorMode
    from torch.fx.experimental.proxy_tensor import make_fx

    from hyperflare_recipes.components import litetree as lt_mod
    from hyperflare_recipes.components import tree_ancestor_selection as tas
    from hyperflare_recipes.components import vp_markov_shortlists as vp_mk

    # 1. flare::pin_tree_candidates FakeTensor tracing + layout view dispatch for both block_values_u16 and block_values.
    with FakeTensorMode():
        dev = torch.device("cuda:0")
        cands_f = torch.empty((2, 16), dtype=torch.int32, device=dev)
        ccnts_f = torch.empty((2,), dtype=torch.int32, device=dev)
        scratch_f = torch.empty((4096,), dtype=torch.uint8, device=dev)
        anc_s_f = torch.empty((2, 4), dtype=torch.uint16, device=dev)
        pos_f = torch.empty((2,), dtype=torch.int64, device=dev)
        req_f = torch.empty((2,), dtype=torch.int32, device=dev)
        pt_f = torch.empty((1, 4), dtype=torch.int32, device=dev)
        clen_f = torch.empty((2,), dtype=torch.int32, device=dev)
        acnt_f = torch.empty((2,), dtype=torch.int32, device=dev)
        qm_f = torch.empty((2, 32, 64), dtype=torch.uint8, device=dev)
        qs_f = torch.empty((2, 32, 4), dtype=torch.uint8, device=dev)
        iw_f = torch.empty((2, 32), dtype=torch.bfloat16, device=dev)
        ic_f = torch.empty((2, 64 * 68), dtype=torch.uint8, device=dev)

        gm_pin = make_fx(
            lambda c, cc: torch.ops.flare.pin_tree_candidates(
                c,
                cc,
                scratch_f,
                anc_s_f,
                pos_f,
                req_f,
                pt_f,
                clen_f,
                acnt_f,
                qm_f,
                qs_f,
                iw_f,
                ic_f,
                64,
                4,
                123,
            ),
            tracing_mode="fake",
        )(cands_f, ccnts_f)
        assert any(
            n.target is torch.ops.flare.pin_tree_candidates.default
            for n in gm_pin.graph.nodes
        )

    launched: list[tuple[tuple, tuple, dict]] = []

    class _FakeKernel:
        def __getitem__(self, grid):
            def _run(*args, **kwargs):
                launched.append((grid, args, kwargs))

            return _run

    monkeypatch.setattr(
        tas, "_pin_hierarchical_tree_newest_blocks_kernel", _FakeKernel()
    )
    monkeypatch.setattr(b12x_types, "plan_from_handle", lambda h: ("plan", h))

    state_holder: dict[str, object] = {}
    monkeypatch.setattr(
        b12x_types,
        "require_prepared",
        lambda plan, op, dev: state_holder["state"],
    )

    cands = torch.zeros((2, 16), dtype=torch.int32)
    ccnts = torch.zeros((2,), dtype=torch.int32)
    # Use a 1-byte shifted view so (-storage.data_ptr()) % 256 exercises non-trivial alignment math.
    raw_scratch = torch.zeros((4096,), dtype=torch.uint8)
    scratch = raw_scratch[1:3585]
    anc_s = torch.zeros((2, 4), dtype=torch.uint16)
    pos = torch.zeros((2,), dtype=torch.int64)
    req = torch.zeros((2,), dtype=torch.int32)
    pt = torch.zeros((1, 4), dtype=torch.int32)
    clen = torch.zeros((2,), dtype=torch.int32)
    acnt = torch.zeros((2,), dtype=torch.int32)
    qm = torch.zeros((2, 32, 64), dtype=torch.uint8)
    qs = torch.zeros((2, 32, 4), dtype=torch.uint8)
    iw = torch.zeros((2, 32), dtype=torch.bfloat16)
    ic = torch.zeros((2, 64 * 68), dtype=torch.uint8)
    call_args = (
        cands,
        ccnts,
        scratch,
        anc_s,
        pos,
        req,
        pt,
        clen,
        acnt,
        qm,
        qs,
        iw,
        ic,
        64,
        4,
        77,
    )

    # layout=None or candidate_topk_blocks=0 -> early return without kernel launch.
    state_holder["state"] = SimpleNamespace(
        layout=None, caps=SimpleNamespace(candidate_topk_blocks=2048)
    )
    tas._pin_tree_candidates(*call_args)
    assert launched == []

    state_holder["state"] = SimpleNamespace(
        layout=SimpleNamespace(views=()),
        caps=SimpleNamespace(candidate_topk_blocks=0),
    )
    tas._pin_tree_candidates(*call_args)
    assert launched == []

    # layout.views is None -> RuntimeError.
    state_holder["state"] = SimpleNamespace(
        layout=SimpleNamespace(views=None),
        caps=SimpleNamespace(candidate_topk_blocks=2048),
    )
    with pytest.raises(RuntimeError, match="missing expected 'views' metadata"):
        tas._pin_tree_candidates(*call_args)

    # Missing both block_values_u16 and block_values -> RuntimeError listing available views.
    state_holder["state"] = SimpleNamespace(
        layout=SimpleNamespace(views=(("other_buf", (2, 8), torch.int32, 0, 64),)),
        caps=SimpleNamespace(candidate_topk_blocks=2048),
    )
    with pytest.raises(RuntimeError, match="available views: \\('other_buf',\\)"):
        tas._pin_tree_candidates(*call_args)

    # block_values_u16 view -> launches with USE_U16_MAP=True and exact shape/stride.
    state_holder["state"] = SimpleNamespace(
        layout=SimpleNamespace(
            views=(("block_values_u16", (2, 8), torch.bfloat16, 0, 2 * 8 * 2),)
        ),
        caps=SimpleNamespace(candidate_topk_blocks=2048),
    )
    tas._pin_tree_candidates(*call_args)
    assert len(launched) == 1
    assert launched[0][0] == (2,)
    assert launched[0][2]["USE_U16_MAP"] is True
    assert launched[0][1][2].dtype == torch.uint16
    assert tuple(launched[0][1][2].shape) == (2, 8)
    assert launched[0][2]["BV16_STRIDE"] == 8

    # block_values view (without block_values_u16) -> launches with USE_U16_MAP=False.
    launched.clear()
    state_holder["state"] = SimpleNamespace(
        layout=SimpleNamespace(
            views=(("block_values", (2, 8), torch.float32, 0, 2 * 8 * 4),)
        ),
        caps=SimpleNamespace(candidate_topk_blocks=2048),
    )
    tas._pin_tree_candidates(*call_args)
    assert len(launched) == 1
    assert launched[0][2]["USE_U16_MAP"] is False
    assert launched[0][1][3].dtype == torch.float32
    assert tuple(launched[0][1][3].shape) == (2, 8)
    assert launched[0][2]["BV32_STRIDE"] == 8

    # 2. _compute_tree_global_kv_plan_kernel uses parallel tail-clearing grid (rows + cdiv(tokens, 16),) under FakeTensorMode.
    plan_launches: list[tuple[tuple, dict]] = []
    orig_wrap = torch.library.wrap_triton

    def _rec_wrap(kernel):
        wrapped = orig_wrap(kernel)

        class _Proxy:
            def __getitem__(self, grid):
                inner = wrapped[grid]

                def _call(*args, **kwargs):
                    plan_launches.append((kernel, grid, args, kwargs))
                    return inner(*args, **kwargs)

                return _call

        return _Proxy()

    monkeypatch.setattr(torch.library, "wrap_triton", _rec_wrap)
    with FakeTensorMode():
        dev = torch.device("cuda:0")
        rows_t, total_tokens = 2, 40
        meta_tail = SimpleNamespace(
            positions=torch.empty((total_tokens,), dtype=torch.int64, device=dev),
            requests=torch.empty((total_tokens,), dtype=torch.int32, device=dev),
            starts=torch.empty((rows_t,), dtype=torch.int64, device=dev),
            query_start_loc=torch.empty((rows_t + 1,), dtype=torch.int32, device=dev),
            state_rows=torch.empty((rows_t,), dtype=torch.int64, device=dev),
            page_table=torch.empty((rows_t, 4), dtype=torch.int32, device=dev),
            max_query_tokens=4,
        )
        tp_tail = torch.empty((total_tokens,), dtype=torch.int32, device=dev)
        tas.build_tree_global_kv_geometry(
            meta_tail, ratio=2, tree_parents=tp_tail, scratch_page_id=1
        )
        plan_calls = [
            c for c in plan_launches if c[0] is tas._compute_tree_global_kv_plan_kernel
        ]
        assert len(plan_calls) == 1
        assert plan_calls[0][1] == (rows_t + (total_tokens + 15) // 16,)
        assert plan_calls[0][3]["TAIL_TILE"] == 16

        # 3. _litetree_run_prepare_root_into passes non-mutated markov_embed (never mk_d0_out) as scale_arg when mk_fp8=False.
        plan_launches.clear()
        b_lt, v_lt, h_lt, r_lt, mk_r, mk_v = 2, 32, 64, 16, 16, 32
        mk_emb = torch.empty((v_lt, mk_r), dtype=torch.bfloat16, device=dev)
        mk_head = torch.empty((mk_v, mk_r), dtype=torch.bfloat16, device=dev)
        mk_d0_out = torch.empty((b_lt, mk_v), dtype=torch.float32, device=dev)
        lt_mod._litetree_run_prepare_root_into(
            torch.empty((b_lt,), dtype=torch.int64, device=dev),
            torch.empty((v_lt, h_lt), dtype=torch.bfloat16, device=dev),
            torch.empty((r_lt, h_lt), dtype=torch.bfloat16, device=dev),
            torch.empty((h_lt,), dtype=torch.float32, device=dev),
            torch.empty((b_lt, h_lt), dtype=torch.bfloat16, device=dev),
            torch.empty((b_lt, r_lt), dtype=torch.bfloat16, device=dev),
            torch.empty((b_lt, r_lt), dtype=torch.float32, device=dev),
            bf16_projections=True,
            markov_embed=mk_emb,
            mk_head_vals=mk_head,
            mk_head_scale=None,
            mk_d0_out=mk_d0_out,
            mk_fp8=False,
            direct=False,
        )
        mk_calls = [
            c for c in plan_launches if c[0] is vp_mk._vp_markov_precompute_d0_kernel
        ]
        assert len(mk_calls) == 1
        # args = (roots64, markov_embed, vals_arg, scale_arg, mk_d0_out)
        from torch.multiprocessing.reductions import StorageWeakRef

        scale_arg, out_arg = mk_calls[0][2][3], mk_calls[0][2][4]
        assert StorageWeakRef(scale_arg.untyped_storage()) != StorageWeakRef(
            out_arg.untyped_storage()
        )
        assert StorageWeakRef(scale_arg.untyped_storage()) == StorageWeakRef(
            mk_emb.untyped_storage()
        )


def test_litetree_aux_join_pins_async_read_inputs_in_fx_graph():
    """FX graphs from LiteTree fork/join and pipelined scoring keep every async-read temporary live through litetree_join_stream."""
    from torch._subclasses.fake_tensor import FakeTensorMode
    from torch.fx.experimental.proxy_tensor import make_fx

    from hyperflare_recipes.components.litetree import (
        LiteTreeAuxPending,
        LiteTreeHiddenState,
        LiteTreeRootState,
        run_shortlists_and_score_pipelined,
    )

    cfg, weights_cpu = _make_tiny_litetree(
        top_k=4, depth=3, embed_dim=16, hidden_dim=16, rank=8
    )
    vocab, batch, d = 32, 2, cfg.depth

    def _find_nodes(gm, target_name: str):
        return [
            n
            for n in gm.graph.nodes
            if n.op == "call_function" and target_name in str(n.target)
        ]

    with FakeTensorMode():
        dev = torch.device("cuda:0")
        w_dev = LiteTreeWeights(
            config=cfg,
            head={
                k: torch.empty(v.shape, dtype=v.dtype, device=dev)
                for k, v in weights_cpu.head.items()
            },
        )
        embed = torch.empty((vocab, cfg.embed_dim), dtype=torch.bfloat16, device=dev)
        mk_embed = torch.empty((vocab, 8), dtype=torch.bfloat16, device=dev)
        mk_head = torch.empty((vocab, 8), dtype=torch.bfloat16, device=dev)
        mk_gate = torch.empty((d,), dtype=torch.float32, device=dev)
        scorer = PreparedLiteTreeScorer(
            w_dev,
            embed,
            markov_embed=mk_embed,
            markov_head=mk_head,
            markov_gate_logits=mk_gate,
            bf16_projections=True,
        )

        class _FakeShortlist:
            def __init__(self):
                self.batch = batch
                self.depth = d
                self.top_k = cfg.top_k
                self.local_vocab = vocab
                self.has_markov = True
                self.fp8 = False
                self.markov_embed = mk_embed
                self.markov_values = mk_head
                self.markov_scale = None

            def _allocate_state(self, depth: int, device: torch.device):
                return {
                    "out_lp": torch.empty(
                        (self.batch, depth, self.top_k),
                        dtype=torch.float32,
                        device=device,
                    ),
                    "out_ids": torch.empty(
                        (self.batch, depth, self.top_k),
                        dtype=torch.int64,
                        device=device,
                    ),
                }

            def _run_depth(
                self,
                depth_idx,
                total_depth,
                base_logits_shard,
                roots64,
                *,
                state,
                has_temps,
                temps_t,
                fixed_temp,
                precomputed_markov_d0,
            ):
                del (
                    total_depth,
                    roots64,
                    has_temps,
                    temps_t,
                    fixed_temp,
                    precomputed_markov_d0,
                )
                state["out_lp"][:, depth_idx, :].copy_(
                    base_logits_shard[:, depth_idx, : self.top_k].float()
                )
                state["out_ids"][:, depth_idx, :].fill_(depth_idx)

        fake_vp = _FakeShortlist()
        x_wide = torch.empty(
            (batch, d + 2, cfg.hidden_dim), dtype=torch.bfloat16, device=dev
        )
        roots = torch.empty((batch,), dtype=torch.int32, device=dev)
        logits = torch.empty((batch, d, vocab), dtype=torch.float32, device=dev)
        temps = torch.empty((batch,), dtype=torch.float32, device=dev)
        seeds = torch.empty((batch,), dtype=torch.int32, device=dev)
        rpos = torch.empty((batch,), dtype=torch.int32, device=dev)

        # 1. Explicit start_prepare_root + start_prepare_hidden + intervening main-stream op + join_auxiliary.
        def _fork_join_fn(xw, rts, lgt):
            head_hidden = xw[:, :d, :].contiguous()
            r_st, mk_d0, r_pend = scorer.start_prepare_root(
                rts,
                auxiliary_stream_handle=99,
                vp_shortlist=fake_vp,
                anchors=(xw,),
            )
            h_st, h_pend = scorer.start_prepare_hidden(
                head_hidden,
                auxiliary_stream_handle=99,
                anchors=(xw,),
            )
            assert isinstance(r_pend, LiteTreeAuxPending)
            assert isinstance(h_pend, LiteTreeAuxPending)
            main_logits = lgt * 2.0 + 1.0
            PreparedLiteTreeScorer.join_auxiliary(
                [r_pend, h_pend],
                [main_logits],
                auxiliary_stream_handle=99,
            )
            return main_logits, r_st.u_root, h_st.g_mix, mk_d0

        gm1 = make_fx(_fork_join_fn)(x_wide, roots, logits)
        fork_r = _find_nodes(gm1, "litetree_fork_root")
        fork_h = _find_nodes(gm1, "litetree_fork_hidden")
        joins1 = _find_nodes(gm1, "litetree_join_stream")
        assert len(fork_r) == 1 and len(fork_h) == 1 and len(joins1) == 1
        roots64_node = fork_r[0].args[0]
        head_hidden_node = fork_h[0].args[0]
        assert head_hidden_node.op != "placeholder"
        join1_outputs = list(joins1[0].args[0])
        join1_deps = list(joins1[0].args[1])
        assert head_hidden_node in join1_deps
        assert roots64_node in join1_deps
        assert head_hidden_node not in join1_outputs
        assert roots64_node not in join1_outputs

        # 2. run_shortlists_and_score_pipelined with hidden_state=None, root_state=None on non-contiguous hidden.
        def _pipelined_inline_fn(lgt, rts, xw, t_in, s_in, rp_in):
            hidden_nc = xw[:, :d, :]
            return run_shortlists_and_score_pipelined(
                fake_vp,
                scorer,
                lgt,
                rts,
                hidden_nc,
                auxiliary_stream_handle=99,
                temperatures=t_in,
                seeds=s_in,
                root_positions=rp_in,
                hedge_w=0.5,
            )

        gm2 = make_fx(_pipelined_inline_fn)(logits, roots, x_wide, temps, seeds, rpos)
        fork_h2 = _find_nodes(gm2, "litetree_fork_hidden")
        steps2 = _find_nodes(gm2, "litetree_pipelined_depth_step")
        joins2 = _find_nodes(gm2, "litetree_join_stream")
        assert len(fork_h2) == 1 and len(steps2) == d and len(joins2) == 1
        hidden_c_node = fork_h2[0].args[0]
        assert hidden_c_node.op != "placeholder"
        join2_outputs = list(joins2[0].args[0])
        join2_deps = list(joins2[0].args[1])
        assert hidden_c_node in join2_deps
        assert hidden_c_node not in join2_outputs
        final_step2 = steps2[-1]
        for idx in (4, 5, 6, 7, 8, 9, 10, 33, 34, 35):
            assert final_step2.args[idx] in join2_deps
            assert final_step2.args[idx] not in join2_outputs

        # 3. run_shortlists_and_score_pipelined with precomputed root_state and hidden_state.
        r_pre = LiteTreeRootState(
            roots=torch.empty((batch,), dtype=torch.int64, device=dev),
            u_root=torch.empty((batch, 1, cfg.rank), dtype=torch.float32, device=dev),
        )
        h_pre = LiteTreeHiddenState(
            depth=d,
            g_mix=torch.empty((batch, d, cfg.rank), dtype=torch.float32, device=dev),
            gh_hp=torch.empty((batch, d, cfg.rank), dtype=torch.float32, device=dev),
            mlp_h_term=torch.empty(
                (batch, d, cfg.mlp_dim), dtype=torch.float32, device=dev
            ),
        )

        def _pipelined_precomp_fn(
            lgt, rts, xw, t_in, s_in, rp_in, r_roots, r_u, h_gm, h_gh, h_mlp
        ):
            return run_shortlists_and_score_pipelined(
                fake_vp,
                scorer,
                lgt,
                rts,
                xw[:, :d, :],
                auxiliary_stream_handle=99,
                temperatures=t_in,
                seeds=s_in,
                root_positions=rp_in,
                hedge_w=0.5,
                root_state=LiteTreeRootState(roots=r_roots, u_root=r_u),
                hidden_state=LiteTreeHiddenState(
                    depth=d, g_mix=h_gm, gh_hp=h_gh, mlp_h_term=h_mlp
                ),
            )

        gm3 = make_fx(_pipelined_precomp_fn)(
            logits,
            roots,
            x_wide,
            temps,
            seeds,
            rpos,
            r_pre.roots,
            r_pre.u_root,
            h_pre.g_mix,
            h_pre.gh_hp,
            h_pre.mlp_h_term,
        )
        steps3 = _find_nodes(gm3, "litetree_pipelined_depth_step")
        joins3 = _find_nodes(gm3, "litetree_join_stream")
        assert len(steps3) == d and len(joins3) == 1
        join3_outputs = list(joins3[0].args[0])
        join3_deps = list(joins3[0].args[1])
        final_step3 = steps3[-1]
        for idx in (4, 5, 6, 7, 8, 9, 10, 33, 34, 35):
            assert final_step3.args[idx] in join3_deps
            assert final_step3.args[idx] not in join3_outputs


def test_litetree_scorer_state_and_input_admission_contracts():
    """PreparedLiteTreeScorer and run_shortlists_and_score_pipelined reject mismatched depth, batch, shape, and non-contiguous states."""
    from torch._subclasses.fake_tensor import FakeTensorMode

    from hyperflare_recipes.components.litetree import (
        LiteTreeHiddenState,
        LiteTreeRootState,
        run_shortlists_and_score_pipelined,
    )
    from hyperflare_recipes.components.vp_markov_shortlists import (
        build_markov_coupled_shortlists,
        make_markov_logits_fn,
    )

    cfg, weights = _make_tiny_litetree(
        top_k=4, depth=4, embed_dim=16, hidden_dim=16, rank=8
    )
    vocab, batch, sub_d = 32, 2, 2
    torch.manual_seed(61)
    embed = torch.randn((vocab, cfg.embed_dim), dtype=torch.bfloat16) * 0.1
    mk_embed = torch.randn((vocab, 8), dtype=torch.bfloat16) * 0.1
    mk_head = torch.randn((vocab, 8), dtype=torch.bfloat16) * 0.1
    scorer = PreparedLiteTreeScorer(
        weights, embed, markov_embed=mk_embed, markov_head=mk_head
    )
    mk_fn = make_markov_logits_fn(mk_embed, mk_head)

    class _CpuShortlists:
        def __init__(self, b: int, d: int):
            self.batch = b
            self.depth = d
            self.top_k = cfg.top_k
            self.local_vocab = vocab

        def __call__(
            self, base_logits, rts, *, temperatures=None, precomputed_markov_d0=None
        ):
            del precomputed_markov_d0
            return build_markov_coupled_shortlists(
                base_logits,
                rts,
                top_k=self.top_k,
                markov_root_fn=mk_fn,
                temperatures=temperatures,
            )

    vp = _CpuShortlists(batch, cfg.depth)
    roots = torch.tensor([1, 2], dtype=torch.int64)
    hidden_sub = torch.randn((batch, sub_d, cfg.hidden_dim), dtype=torch.bfloat16) * 0.1
    hidden_short = torch.randn((batch, 1, cfg.hidden_dim), dtype=torch.bfloat16) * 0.1
    hidden_long = (
        torch.randn((batch, cfg.depth, cfg.hidden_dim), dtype=torch.bfloat16) * 0.1
    )
    logits_sub = torch.randn((batch, sub_d, vocab), dtype=torch.float32)
    lp_sub, ids_sub = vp(logits_sub, roots)
    seeds = torch.tensor([11, 22], dtype=torch.int64)
    rpos = torch.tensor([5, 8], dtype=torch.int64)

    # Valid reduced-depth scoring succeeds with matching contiguous states.
    r_ok = scorer.prepare_root(roots)
    h_ok = scorer.prepare_hidden(hidden_sub)
    sc_ok, none_ok = scorer.score(
        roots, hidden_sub, lp_sub, ids_sub, root_state=r_ok, hidden_state=h_ok
    )
    assert tuple(sc_ok.shape) == (batch, sub_d, cfg.top_k + 1, cfg.top_k)
    assert tuple(none_ok.shape) == (batch, sub_d, cfg.top_k + 1)
    _, _, sc_pipe, _, _ = run_shortlists_and_score_pipelined(
        vp,
        scorer,
        logits_sub,
        roots,
        hidden_sub,
        seeds=seeds,
        root_positions=rpos,
        hedge_w=0.5,
        root_state=r_ok,
        hidden_state=h_ok,
    )
    torch.testing.assert_close(sc_pipe, sc_ok)

    # 1. prepare_hidden / prepare_root reject invalid ndim, depth, and feature dimensions.
    with pytest.raises(ValueError, match="hidden must have shape"):
        scorer.prepare_hidden(
            torch.zeros((batch, cfg.hidden_dim), dtype=torch.bfloat16)
        )
    with pytest.raises(ValueError, match="hidden depth in"):
        scorer.prepare_hidden(
            torch.zeros((batch, 0, cfg.hidden_dim), dtype=torch.bfloat16)
        )
    with pytest.raises(ValueError, match="hidden depth in"):
        scorer.prepare_hidden(
            torch.zeros((batch, cfg.depth + 1, cfg.hidden_dim), dtype=torch.bfloat16)
        )
    with pytest.raises(ValueError, match="hidden dim =="):
        scorer.prepare_hidden(
            torch.zeros((batch, sub_d, cfg.hidden_dim + 2), dtype=torch.bfloat16)
        )
    with pytest.raises(ValueError, match="roots must be a non-empty 1D tensor"):
        scorer.prepare_root(torch.zeros((batch, 1), dtype=torch.int64))
    with pytest.raises(ValueError, match="roots must be a non-empty 1D tensor"):
        scorer.prepare_root(torch.zeros((0,), dtype=torch.int64))

    # 2. score and score_with_hedge reject mismatched log_p vs ids shapes and invalid ids geometry.
    lp_wrong = lp_sub[:, :1, :]
    with pytest.raises(ValueError, match="log_p shape"):
        scorer.score(roots, hidden_sub, lp_wrong, ids_sub)
    with pytest.raises(ValueError, match="log_p shape"):
        scorer.score_with_hedge(
            roots, hidden_sub, lp_wrong, ids_sub, seeds=seeds, root_positions=rpos
        )
    with pytest.raises(ValueError, match="ids must have shape"):
        scorer.score(roots, hidden_sub, lp_sub[:, 0, :], ids_sub[:, 0, :])
    with pytest.raises(ValueError, match="Expected roots shape"):
        scorer.score(
            torch.tensor([1, 2, 3], dtype=torch.int64), hidden_sub, lp_sub, ids_sub
        )
    with pytest.raises(ValueError, match="Expected roots shape"):
        run_shortlists_and_score_pipelined(
            vp,
            scorer,
            logits_sub,
            torch.tensor([1, 2, 3], dtype=torch.int64),
            hidden_sub,
        )

    # Build invalid root_state / hidden_state variants at batch=2, shortlist depth=2.
    h_short = scorer.prepare_hidden(hidden_short)  # depth=1 < 2
    h_long = scorer.prepare_hidden(hidden_long)  # depth=4 > 2
    h_wrong_batch = scorer.prepare_hidden(
        torch.randn((batch + 1, sub_d, cfg.hidden_dim), dtype=torch.bfloat16) * 0.1
    )
    h_bad_gmix_shape = LiteTreeHiddenState(
        depth=sub_d,
        g_mix=h_long.g_mix,
        gh_hp=h_ok.gh_hp,
        mlp_h_term=h_ok.mlp_h_term,
    )
    h_bad_mlp_shape = LiteTreeHiddenState(
        depth=sub_d,
        g_mix=h_ok.g_mix,
        gh_hp=h_ok.gh_hp,
        mlp_h_term=torch.zeros((batch, sub_d, cfg.mlp_dim + 1), dtype=torch.float32),
    )
    r_wrong_batch = scorer.prepare_root(torch.tensor([1, 2, 3], dtype=torch.int64))
    r_bad_u_shape = LiteTreeRootState(
        roots=r_ok.roots,
        u_root=torch.zeros((batch, 2, cfg.rank), dtype=torch.float32),
    )
    # Non-contiguous slices with matching (batch=2, depth=2, ...) shapes.
    g_mix_nc = h_long.g_mix[:, :sub_d, :]
    gh_hp_nc = h_long.gh_hp[:, :sub_d, :]
    mlp_nc = h_long.mlp_h_term[:, :sub_d, :]
    assert not g_mix_nc.is_contiguous()
    assert not gh_hp_nc.is_contiguous()
    assert not mlp_nc.is_contiguous()
    h_nc_gmix = LiteTreeHiddenState(
        depth=sub_d, g_mix=g_mix_nc, gh_hp=h_ok.gh_hp, mlp_h_term=h_ok.mlp_h_term
    )
    h_nc_ghhp = LiteTreeHiddenState(
        depth=sub_d, g_mix=h_ok.g_mix, gh_hp=gh_hp_nc, mlp_h_term=h_ok.mlp_h_term
    )
    h_nc_mlp = LiteTreeHiddenState(
        depth=sub_d, g_mix=h_ok.g_mix, gh_hp=h_ok.gh_hp, mlp_h_term=mlp_nc
    )
    r_nc_roots = LiteTreeRootState(
        roots=torch.arange(batch * 2, dtype=torch.int64)[::2], u_root=r_ok.u_root
    )
    r_nc_u = LiteTreeRootState(
        roots=r_ok.roots,
        u_root=torch.randn((batch * 2, 1, cfg.rank), dtype=torch.float32)[::2],
    )
    assert not r_nc_roots.roots.is_contiguous()
    assert not r_nc_u.u_root.is_contiguous()

    bad_cases = [
        ("hidden depth < shortlist", hidden_short, None, None, "hidden depth =="),
        ("hidden depth > shortlist", hidden_long, None, None, "hidden depth =="),
        (
            "hidden batch mismatch",
            torch.zeros((batch + 1, sub_d, cfg.hidden_dim), dtype=torch.bfloat16),
            None,
            None,
            "hidden batch ==",
        ),
        (
            "h_state.depth < depth",
            hidden_sub,
            r_ok,
            h_short,
            "LiteTreeHiddenState.depth",
        ),
        (
            "h_state.depth > depth",
            hidden_sub,
            r_ok,
            h_long,
            "LiteTreeHiddenState.depth",
        ),
        ("h_state batch mismatch", hidden_sub, r_ok, h_wrong_batch, "g_mix shape"),
        (
            "h_state g_mix shape mismatch",
            hidden_sub,
            r_ok,
            h_bad_gmix_shape,
            "g_mix shape",
        ),
        (
            "h_state mlp shape mismatch",
            hidden_sub,
            r_ok,
            h_bad_mlp_shape,
            "mlp_h_term shape",
        ),
        ("r_state batch mismatch", hidden_sub, r_wrong_batch, h_ok, "roots shape"),
        (
            "r_state u_root shape mismatch",
            hidden_sub,
            r_bad_u_shape,
            h_ok,
            "u_root shape",
        ),
        (
            "h_state non-contiguous g_mix",
            hidden_sub,
            r_ok,
            h_nc_gmix,
            "must be contiguous",
        ),
        (
            "h_state non-contiguous gh_hp",
            hidden_sub,
            r_ok,
            h_nc_ghhp,
            "must be contiguous",
        ),
        (
            "h_state non-contiguous mlp",
            hidden_sub,
            r_ok,
            h_nc_mlp,
            "must be contiguous",
        ),
        (
            "r_state non-contiguous roots",
            hidden_sub,
            r_nc_roots,
            h_ok,
            "must be contiguous",
        ),
        (
            "r_state non-contiguous u_root",
            hidden_sub,
            r_nc_u,
            h_ok,
            "must be contiguous",
        ),
    ]
    for label, hid_in, r_st, h_st, pattern in bad_cases:
        with pytest.raises(ValueError, match=pattern):
            scorer.score(
                roots, hid_in, lp_sub, ids_sub, root_state=r_st, hidden_state=h_st
            )
        with pytest.raises(ValueError, match=pattern):
            scorer.score_with_hedge(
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
                scorer,
                logits_sub,
                roots,
                hid_in,
                seeds=seeds,
                root_positions=rpos,
                hedge_w=0.5,
                root_state=r_st,
                hidden_state=h_st,
            )

    # 3. FakeTensor CUDA paths (start_prepare_hidden, start_prepare_root, pipelined CUDA branch) fail closed too.
    with FakeTensorMode():
        dev = torch.device("cuda:0")
        w_dev = LiteTreeWeights(
            config=cfg,
            head={
                k: torch.empty(v.shape, dtype=v.dtype, device=dev)
                for k, v in weights.head.items()
            },
        )
        scorer_f = PreparedLiteTreeScorer(
            w_dev,
            torch.empty((vocab, cfg.embed_dim), dtype=torch.bfloat16, device=dev),
            bf16_projections=True,
        )
        with pytest.raises(ValueError, match="hidden depth in"):
            scorer_f.start_prepare_hidden(
                torch.empty(
                    (batch, cfg.depth + 1, cfg.hidden_dim),
                    dtype=torch.bfloat16,
                    device=dev,
                ),
                auxiliary_stream_handle=99,
            )
        with pytest.raises(ValueError, match="hidden dim =="):
            scorer_f.start_prepare_hidden(
                torch.empty(
                    (batch, sub_d, cfg.hidden_dim + 4), dtype=torch.bfloat16, device=dev
                ),
                auxiliary_stream_handle=99,
            )
        with pytest.raises(ValueError, match="roots must be a non-empty 1D tensor"):
            scorer_f.start_prepare_root(
                torch.empty((batch, 2), dtype=torch.int64, device=dev),
                auxiliary_stream_handle=99,
            )

        fake_vp_cuda = SimpleNamespace(
            batch=batch,
            depth=cfg.depth,
            top_k=cfg.top_k,
            local_vocab=vocab,
        )
        logits_f = torch.empty((batch, sub_d, vocab), dtype=torch.float32, device=dev)
        roots_f = torch.empty((batch,), dtype=torch.int64, device=dev)
        hid_long_f = torch.empty(
            (batch, cfg.depth, cfg.hidden_dim), dtype=torch.bfloat16, device=dev
        )
        h_long_f = LiteTreeHiddenState(
            depth=cfg.depth,
            g_mix=torch.empty(
                (batch, cfg.depth, cfg.rank), dtype=torch.float32, device=dev
            ),
            gh_hp=torch.empty(
                (batch, cfg.depth, cfg.rank), dtype=torch.float32, device=dev
            ),
            mlp_h_term=torch.empty(
                (batch, cfg.depth, cfg.mlp_dim), dtype=torch.float32, device=dev
            ),
        )
        with pytest.raises(ValueError, match="hidden depth =="):
            run_shortlists_and_score_pipelined(
                fake_vp_cuda,
                scorer_f,
                logits_f,
                roots_f,
                hid_long_f,
                auxiliary_stream_handle=99,
            )
        with pytest.raises(ValueError, match="LiteTreeHiddenState.depth"):
            run_shortlists_and_score_pipelined(
                fake_vp_cuda,
                scorer_f,
                logits_f,
                roots_f,
                hid_long_f[:, :sub_d, :],
                auxiliary_stream_handle=99,
                hidden_state=h_long_f,
            )
        with pytest.raises(ValueError, match="must be contiguous"):
            run_shortlists_and_score_pipelined(
                fake_vp_cuda,
                scorer_f,
                logits_f,
                roots_f,
                hid_long_f[:, :sub_d, :],
                auxiliary_stream_handle=99,
                hidden_state=LiteTreeHiddenState(
                    depth=sub_d,
                    g_mix=h_long_f.g_mix[:, :sub_d, :],
                    gh_hp=h_long_f.gh_hp[:, :sub_d, :].contiguous(),
                    mlp_h_term=h_long_f.mlp_h_term[:, :sub_d, :].contiguous(),
                ),
            )
