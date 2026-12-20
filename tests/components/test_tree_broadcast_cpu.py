# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU contract tests for hybrid tree+chain width planning, PreparedTreeBroadcast, and metadata packing."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from hyperflare_recipes.components import collectives
from hyperflare_recipes.components.litetree import DraftTreeBatch
from hyperflare_recipes.components.tree_broadcast import (
    PreparedTreeBroadcast,
    pack_tree_verify_metadata,
    resolve_hybrid_tree_widths,
    tree_broadcast_words_per_row,
)


def test_resolve_hybrid_tree_widths_bridge_rungs():
    """Hybrid width planner includes B=1 P=4,5 bridge rungs via explicit parameter control."""
    # B=1 default includes tree widths (8, 6) and chains (5, 4, 3, 2).
    assert resolve_hybrid_tree_widths(1, max_width=8) == ((8, 6), (5, 4, 3, 2))
    # Explicit bridge_chain_widths=() disables B=1 bridge rungs cleanly.
    assert resolve_hybrid_tree_widths(1, max_width=8, bridge_chain_widths=()) == ((8, 6), (3, 2))
    # B=2 omits bridge rungs and keeps trees (8, 6) + narrow chains (3, 2).
    assert resolve_hybrid_tree_widths(2, max_width=8) == ((8, 6), (3, 2))
    # B >= 4 uses linear chains only (returns empty hybrid widths).
    assert resolve_hybrid_tree_widths(4, max_width=8) == ((), ())
    assert resolve_hybrid_tree_widths(16, max_width=8) == ((), ())


def test_prepared_tree_broadcast_channel_width_and_striped_verify_pack(monkeypatch):
    """PreparedTreeBroadcast adapts to fixed PCIe vs SmP2P/RoCE and unpacks striped rank-0 packets accurately."""
    monkeypatch.setattr(collectives, "_roce", lambda rt: getattr(rt, "kind", None) == "roce")
    monkeypatch.setattr(collectives, "_sm_p2p_all_gather", lambda rt: getattr(rt, "kind", None) == "sm_p2p")
    monkeypatch.setattr(collectives, "_dma", lambda rt: False)

    # Verify channel geometry on fixed PCIe vs SmP2PAllGather/RoCE using a stubbed PreparedAllGather.
    from hyperflare_recipes.components import tree_broadcast as tb_mod

    seen = []

    class _FakeAG:
        def __init__(self, pkt_ex, out_ex, **kw):
            seen.append((tuple(pkt_ex.shape), tuple(out_ex.shape)))

        def functional(self, **kw):
            return self

    monkeypatch.setattr(tb_mod, "PreparedAllGather", _FakeAG)

    dcp_rt = SimpleNamespace(heads_per_rank=2, query_head_dim=16, max_batch_size=32)  # 16 FP32 words/row
    b_dcp = PreparedTreeBroadcast(batch=2, width=8, world_size=4, device="cpu", runtime=dcp_rt)
    assert b_dcp._packet_row_words == 16
    assert b_dcp._gather_rows > 1

    sm_rt = SimpleNamespace(heads_per_rank=2, query_head_dim=16, max_batch_size=32, kind="sm_p2p")
    b_sm = PreparedTreeBroadcast(batch=2, width=8, world_size=4, device="cpu", runtime=sm_rt)
    assert b_sm._gather_rows == 1
    assert b_sm._packet_row_words >= b_sm.total_words

    # End-to-end CPU striped rank-0 broadcast + verify Metadata packing + confidence table update.
    batch, width, cap, out_d = 2, 4, 4, 3
    tree = DraftTreeBatch(
        tokens=torch.tensor([[10, 20, 30, 40], [11, 21, 31, 41]], dtype=torch.int64),
        parents=torch.tensor([[-1, 0, 0, 2], [-1, 0, 1, 2]], dtype=torch.int32),
        depths=torch.tensor([[0, 1, 1, 2], [0, 1, 2, 3]], dtype=torch.int32),
        positions=torch.tensor([[5, 6, 6, 7], [12, 13, 14, -1]], dtype=torch.int64),
        lengths=torch.tensor([4, 3], dtype=torch.int32),
        reach_probs=torch.tensor([[1.0, 0.5, 0.4, 0.2], [1.0, 0.6, 0.3, 0.1]], dtype=torch.float32),
        selected_budget=torch.tensor([4, 3], dtype=torch.int32),
        confidence_reach_probs=torch.tensor([[1.0, 0.5, 0.4, 0.2], [1.0, 0.6, 0.3, 0.1]], dtype=torch.float32),
        confidence_depths=torch.tensor([[0, 1, 1, 2], [0, 1, 2, 3]], dtype=torch.int32),
    )

    def _sim_gather(pkt: torch.Tensor) -> torch.Tensor:
        # Rank 0 supplies `pkt`; ranks 1..3 supply poison to confirm rank-0 authority.
        poison = torch.full_like(pkt, -999.0)
        return torch.cat([pkt, poison, poison, poison], dim=-1)

    bcast = PreparedTreeBroadcast(
        batch=batch,
        width=width,
        world_size=4,
        device="cpu",
        gather_fn=_sim_gather,
        packet_row_words=16,
    )
    assert tree_broadcast_words_per_row(width, width) == bcast.row_stride

    starts = torch.tensor([5, 12], dtype=torch.int64)
    state_rows = torch.tensor([1, 2], dtype=torch.int64)
    active = torch.tensor([True, False])
    page_table = torch.zeros((batch, 2), dtype=torch.int32)
    qsl = torch.arange(0, batch * width + 1, width, dtype=torch.int32)
    live_counts = torch.tensor([batch * width, batch], dtype=torch.int32)
    sample_indices = torch.arange(batch * width, dtype=torch.int64)
    requests = torch.arange(batch, dtype=torch.int32).repeat_interleave(width)
    conf_out = torch.full((2, cap, out_d), -1.0, dtype=torch.float32)
    frame = torch.tensor([1], dtype=torch.int64)

    out_tree, meta, tree_parents = bcast.broadcast_and_prepare_verify(
        tree,
        starts=starts,
        state_rows=state_rows,
        page_table=page_table,
        active=active,
        qsl=qsl,
        live_counts=live_counts,
        sample_indices=sample_indices,
        requests=requests,
        confidence_output=conf_out,
        confidence_frame=frame,
    )
    assert torch.equal(out_tree.tokens, tree.tokens)
    assert torch.equal(out_tree.parents, tree.parents)
    assert torch.equal(out_tree.depths, tree.depths)
    assert torch.equal(out_tree.lengths, tree.lengths)
    assert torch.equal(tree_parents[:width], tree.parents[0])
    assert tree_parents[width:].tolist() == [-1, -1, -1, -1]  # inactive row parents masked to -1
    assert meta.positions[:width].tolist() == [5, 6, 6, 7]
    assert meta.positions[width:].tolist() == [-1, -1, -1, -1]  # inactive row masked to -1
    # Confidence table frame 1 updated: row 0 active, rows 1..3 zeroed cleanly.
    assert (conf_out[1, 0] >= 0.0).all()
    assert (conf_out[1, 1:] == 0.0).all()

    # Standalone pack_tree_verify_metadata agrees with broadcast_and_prepare_verify.
    meta_ref, parents_ref = pack_tree_verify_metadata(
        tree,
        starts=starts,
        state_rows=state_rows,
        page_table=page_table,
        active=active,
    )
    assert torch.equal(meta.positions, meta_ref.positions)
    assert torch.equal(tree_parents, parents_ref)
