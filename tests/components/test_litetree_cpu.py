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


def _make_tiny_litetree(*, top_k: int = 4, depth: int = 3, embed_dim: int = 16, hidden_dim: int = 16, rank: int = 8):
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
    tensors = {k: (torch.randn(shape, dtype=torch.float32) * 0.05) for k, shape in shapes.items()}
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
    cfg, weights = _make_tiny_litetree(top_k=4, depth=3, embed_dim=16, hidden_dim=16, rank=8)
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
    cand_lp = torch.log_softmax(torch.randn((batch, cfg.depth, cfg.top_k), dtype=torch.float32), dim=-1)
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
    torch.testing.assert_close(total_mass, torch.ones_like(total_mass), rtol=1e-4, atol=1e-4)

    # Hedging produces finite scores and best-first builder produces valid rooted trees.
    seeds = torch.tensor([101, 202], dtype=torch.int64)
    root_pos = torch.tensor([10, 20], dtype=torch.int64)
    hedged = hedge_scores_batched(scores, cand_ids, cand_lp, seeds, root_pos)
    assert hedged.shape == scores.shape and torch.isfinite(hedged).all()
    tree = build_best_first_trees_batched(hedged, cand_ids, roots, root_pos, max_budget=6)
    assert isinstance(tree, DraftTreeBatch)
    assert tuple(tree.tokens.shape) == (batch, 6)
    assert (tree.parents[:, 0] == -1).all()
    assert (tree.depths[:, 0] == 0).all()
    assert (tree.lengths >= 1).all() and (tree.lengths <= 6).all()

    # Truncation and cost-optimal budget selection respect requested widths.
    trunc = truncate_draft_trees_batched(tree, torch.tensor([4, 3], dtype=torch.int32))
    assert trunc.lengths.tolist() == [4, 3]
    opt_bud, _, _ = select_cost_optimal_tree_budget(tree.reach_probs, candidate_widths=(4, 6), cost_ms=(5.0, 7.0))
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
    win = PreparedWindowIndices(meta, mode="verify", tokens=4, page_size=132, width=132).functional()
    out = win(meta, tree_parents=tree_parents)

    assert out.window_slots.tolist() == [128, 129, 130, 131]
    assert out.window_lengths.tolist() == [11, 12, 12, 13]
    # Node 3 (grandchild of 0 via 2) sees prefix [0..9] + staged [128 (node 0), 130 (node 2), 131 (node 3)] (NOT 129).
    row3 = out.window_indices[3, :13].tolist()
    assert row3[:10] == list(range(10))
    assert row3[10:] == [128, 130, 131]
    assert 129 not in row3
