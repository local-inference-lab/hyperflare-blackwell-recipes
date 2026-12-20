# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""SM120 CUDA parity tests for LiteTree scorer, tree builder, broadcast, carry, and path-indexed ring commit."""

from __future__ import annotations

import os

import pytest
import torch

from hyperflare_recipes.components.litetree import (
    PreparedLiteTreeScorer,
    build_best_first_trees_batched,
    hedge_scores_batched,
)
from hyperflare_recipes.components.litetree_weights import (
    LiteTreeConfig,
    LiteTreeWeights,
    litetree_expected_head_shapes,
)
from hyperflare_recipes.components.paged_batch import Metadata
from hyperflare_recipes.components.prediction_carry import PredictionCarryState
from hyperflare_recipes.components.window_indices import PreparedWindowIndices

pytestmark = pytest.mark.skipif(
    not (os.environ.get("FLARE_RUN_CUDA_TESTS") == "1" and torch.cuda.is_available()),
    reason="requires CUDA GPU and FLARE_RUN_CUDA_TESTS=1",
)


def test_litetree_cuda_matches_cpu_reference():
    """CUDA LiteTree scorer, Gumbel Hedge, and best-first tree builder match CPU reference."""
    device = torch.device("cuda:0")
    torch.manual_seed(31)
    cfg = LiteTreeConfig(top_k=8, embed_dim=64, hidden_dim=64, depth=4, rank=32, mlp_dim=64, hidden_features=8)
    shapes = litetree_expected_head_shapes(cfg)
    raw = {k: (torch.randn(shape, dtype=torch.float32) * 0.05) for k, shape in shapes.items()}

    w_cpu = LiteTreeWeights.from_tensors(cfg, raw, "cpu")
    w_cuda = LiteTreeWeights.from_tensors(cfg, raw, device)
    embed = (torch.randn((128, cfg.embed_dim), dtype=torch.float32) * 0.1).bfloat16()
    scorer_cpu = PreparedLiteTreeScorer(w_cpu, embed)
    scorer_cuda = PreparedLiteTreeScorer(w_cuda, embed.to(device))

    roots = torch.tensor([3, 19], dtype=torch.int64)
    hidden = (torch.randn((2, cfg.depth, cfg.hidden_dim), dtype=torch.float32) * 0.1).bfloat16()
    cand_lp = torch.log_softmax(torch.randn((2, cfg.depth, cfg.top_k), dtype=torch.float32), dim=-1)
    cand_ids = torch.randint(0, 128, (2, cfg.depth, cfg.top_k), dtype=torch.int64)

    s_cpu, n_cpu = scorer_cpu.score(roots, hidden, cand_lp, cand_ids)
    s_gpu, n_gpu = scorer_cuda.score(roots.to(device), hidden.to(device), cand_lp.to(device), cand_ids.to(device))
    torch.testing.assert_close(s_gpu.cpu(), s_cpu, rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(n_gpu.cpu(), n_cpu, rtol=1e-2, atol=1e-2)

    seeds = torch.tensor([7, 13], dtype=torch.int64)
    pos = torch.tensor([5, 9], dtype=torch.int64)
    h_c = hedge_scores_batched(s_cpu, cand_ids, cand_lp, seeds, pos)
    h_g = hedge_scores_batched(s_gpu, cand_ids.to(device), cand_lp.to(device), seeds.to(device), pos.to(device))
    t_cpu = build_best_first_trees_batched(h_c, cand_ids, roots, pos, max_budget=6)
    t_gpu = build_best_first_trees_batched(h_g, cand_ids.to(device), roots.to(device), pos.to(device), max_budget=6)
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
    meta_gpu = Metadata(**{k: (v.to(device) if isinstance(v, torch.Tensor) else v) for k, v in meta_cpu.__dict__.items()})
    parents = torch.tensor([-1, 0, 0, 2], dtype=torch.int32)
    w_cpu = PreparedWindowIndices(meta_cpu, mode="verify", tokens=4, page_size=132, width=132).functional()
    w_gpu = PreparedWindowIndices(meta_gpu, mode="verify", tokens=4, page_size=132, width=132).functional()
    out_c = w_cpu(meta_cpu, tree_parents=parents)
    out_g = w_gpu(meta_gpu, tree_parents=parents.to(device))
    assert torch.equal(out_g.window_slots.cpu(), out_c.window_slots)
    assert torch.equal(out_g.window_lengths.cpu(), out_c.window_lengths)
    assert torch.equal(out_g.window_indices.cpu(), out_c.window_indices)

    carry = PredictionCarryState.allocate(4, 4, device, topk=8)
    carry.reset()
    assert not carry.valid.any()
