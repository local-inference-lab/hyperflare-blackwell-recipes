# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""SM120 CUDA tests for tree global-KV geometry and MXFP4 tree ancestor selection."""

from __future__ import annotations

import os
from types import SimpleNamespace

import pytest
import torch

from hyperflare_recipes.components.tree_ancestor_selection import (
    TreeGlobalKVGeometry,
    build_tree_global_kv_geometry,
)

pytestmark = pytest.mark.skipif(
    not (os.environ.get("FLARE_RUN_CUDA_TESTS") == "1" and torch.cuda.is_available()),
    reason="requires CUDA GPU and FLARE_RUN_CUDA_TESTS=1",
)


@pytest.mark.parametrize("ratio", [1, 2])
def test_build_tree_global_kv_geometry_cuda(ratio: int):
    """build_tree_global_kv_geometry computes collision-free staging slots and ancestor masks."""
    device = torch.device("cuda:0")
    meta = SimpleNamespace(
        positions=torch.tensor([10, 11, 11, 12], dtype=torch.int64, device=device),
        requests=torch.tensor([0, 0, 0, 0], dtype=torch.int32, device=device),
        starts=torch.tensor([10], dtype=torch.int64, device=device),
        query_start_loc=torch.tensor([0, 4], dtype=torch.int32, device=device),
        state_rows=torch.tensor([0], dtype=torch.int64, device=device),
        page_table=torch.tensor([[0, 1]], dtype=torch.int32, device=device),
        max_query_tokens=4,
    )
    tree_parents = torch.tensor([-1, 0, 0, 2], dtype=torch.int32, device=device)
    geom = build_tree_global_kv_geometry(meta, ratio=ratio, tree_parents=tree_parents, scratch_page_id=1)
    assert isinstance(geom, TreeGlobalKVGeometry)
    assert geom.ratio == ratio
    assert geom.uses_scratch_page is True
    assert geom.physical_slots.shape == (4,)
    assert geom.logical_slots.shape == (4,)
    assert geom.anc_logical_slots.shape == (4, 4)
    assert geom.anc_physical_slots.shape == (4, 4)

    # Verify CUDA Triton geometry matches CPU reference bit-for-bit.
    meta_cpu = SimpleNamespace(
        positions=meta.positions.cpu(),
        requests=meta.requests.cpu(),
        starts=meta.starts.cpu(),
        query_start_loc=meta.query_start_loc.cpu(),
        state_rows=meta.state_rows.cpu(),
        page_table=meta.page_table.cpu(),
        max_query_tokens=4,
    )
    geom_cpu = build_tree_global_kv_geometry(meta_cpu, ratio=ratio, tree_parents=tree_parents.cpu(), scratch_page_id=1)
    assert torch.equal(geom.physical_slots.cpu(), geom_cpu.physical_slots)
    assert torch.equal(geom.logical_slots.cpu(), geom_cpu.logical_slots)
    assert torch.equal(geom.anc_logical_slots.cpu(), geom_cpu.anc_logical_slots)
    assert torch.equal(geom.anc_physical_slots.cpu(), geom_cpu.anc_physical_slots)
    assert torch.equal(geom.anc_counts.cpu(), geom_cpu.anc_counts)
    assert torch.equal(geom.merged_index_lengths.cpu(), geom_cpu.merged_index_lengths)
    # Sibling nodes 1 and 2 both emit at pos=11 and must receive distinct staging slots.
    p_slots = geom.physical_slots.cpu().tolist()
    assert p_slots[1] >= 0 and p_slots[2] >= 0 and p_slots[1] != p_slots[2]
