# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""SM120 CUDA parity and CUDA-graph tests for PreparedVPTreeVerifier."""

from __future__ import annotations

import os
from types import SimpleNamespace

import pytest
import torch

from hyperflare_recipes.components.vp_tree_verifier import (
    PreparedVPTreeVerifier,
    sample_and_match_tree_verify,
)

pytestmark = pytest.mark.skipif(
    not (os.environ.get("FLARE_RUN_CUDA_TESTS") == "1" and torch.cuda.is_available()),
    reason="requires CUDA GPU and FLARE_RUN_CUDA_TESTS=1",
)


@pytest.mark.parametrize("batch", [1, 4, 8, 16])
@pytest.mark.parametrize("temperature", [0.0, 1.0, 0.7])
def test_vp_tree_verifier_tp4_parity_and_raw_lse(batch: int, temperature: float):
    """2-kernel PreparedVPTreeVerifier matches single-rank reference across TP4 shards."""
    torch.manual_seed(42 + batch)
    device = torch.device("cuda:0")
    nodes, world, local_vocab = 8, 4, 2048
    vocab = world * local_vocab

    tokens = torch.randint(0, vocab, (batch, nodes), dtype=torch.int64, device=device)
    parents = torch.tensor([[-1, 0, 0, 1, 1, 2, 2, 3]], dtype=torch.int32, device=device).expand(batch, -1).contiguous()
    depths = torch.tensor([[0, 1, 1, 2, 2, 2, 2, 3]], dtype=torch.int32, device=device).expand(batch, -1).contiguous()
    valid_nodes = torch.full((batch,), nodes, dtype=torch.int32, device=device)
    tree = SimpleNamespace(tokens=tokens, parents=parents, depths=depths, valid_nodes=valid_nodes, budget=nodes)

    full_logits = torch.randn((batch, nodes, vocab), dtype=torch.float32, device=device)
    seeds = torch.arange(100, 100 + batch, dtype=torch.int64, device=device)
    root_pos = torch.full((batch,), 37, dtype=torch.int64, device=device)
    active = torch.ones((batch,), dtype=torch.bool, device=device)

    ref = sample_and_match_tree_verify(
        tree,
        seeds=seeds,
        root_positions=root_pos,
        active=active,
        target_logits=full_logits,
        temperature=temperature,
        compute_carry_top8=False,
    )
    expected_raw_lse = torch.logsumexp(full_logits.float(), dim=-1)

    shards = [full_logits[:, :, r * local_vocab : (r + 1) * local_vocab].contiguous() for r in range(world)]
    gathered_holder: dict[str, list[torch.Tensor]] = {"pkts": []}

    verifiers = [
        PreparedVPTreeVerifier(
            batch=batch,
            nodes=nodes,
            local_vocab=local_vocab,
            vocab_size=vocab,
            start=r * local_vocab,
            world_size=world,
            device=device,
            apply_filters=False,
            gather_fn=lambda pkt: torch.cat(gathered_holder["pkts"], dim=-1),
        )
        for r in range(world)
    ]

    # Pre-populate rank packets via single-rank score + simulated AllGather on rank 0.
    rank_pkts = []
    for r, vf in enumerate(verifiers):
        # Capture local summary packets by intercepting gather_fn on each rank.
        captured = []

        def _cap(pkt, out=captured):
            out.append(pkt.clone())
            return pkt.repeat(1, world)

        vf._gather_fn = _cap
        vf(tree, shards[r], seeds=seeds, root_positions=root_pos, active=active, temperature=temperature)
        rank_pkts.append(captured[0])

    gathered_holder["pkts"] = rank_pkts
    verifiers[0]._gather_fn = lambda _pkt: torch.cat(gathered_holder["pkts"], dim=-1)
    got = verifiers[0](tree, shards[0], seeds=seeds, root_positions=root_pos, active=active, temperature=temperature)

    assert torch.equal(got.path_len, ref.path_len)
    assert torch.equal(got.path_nodes, ref.path_nodes)
    assert torch.equal(got.emitted_tokens, ref.emitted_tokens)
    assert torch.equal(got.bonus_tokens, ref.bonus_tokens)
    assert got.raw_lse is not None
    torch.testing.assert_close(got.raw_lse, expected_raw_lse, rtol=1e-5, atol=2e-5)
