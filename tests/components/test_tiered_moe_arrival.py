# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path
import shutil
import subprocess
from types import SimpleNamespace

import pytest
import torch

from hyperflare_recipes.components.tiered_moe import arrival


def test_completion_groups_and_storage(tmp_path):
    compiler = shutil.which("c++")
    if compiler is None:
        pytest.skip("requires a C++17 compiler")
    src = Path(__file__).with_suffix(".cpp")
    include = src.parents[2] / "hyperflare_recipes/components/tiered_moe_kernel/csrc"
    exe = tmp_path / "arrival"
    subprocess.run([compiler, "-std=c++17", "-pipe", "-I", include, src, "-o", exe], check=True)
    subprocess.run([exe], check=True)


def test_snapshot_lifetime():
    """Export must retain two disjoint snapshots until their respective projections."""
    class Snapshots(torch.nn.Module):
        def __init__(self):
            super().__init__()
            tensors = [torch.tensor([i]) for i in range(15)]
            self.rt = SimpleNamespace(
                config=SimpleNamespace(num_experts=384), cache_dir="",
                dir_meta=tensors[0], control_tensor=tensors[1], device_completions=tensors[2],
                active_count=tensors[3], _active_reads=tensors[4:9], vram_slot_needs_unpack=tensors[9],
                vram_slot_byte_off=tensors[10], expert_rate_all=tensors[11], rate_bytes=tensors[12],
                trellis_pool_bytes=tensors[13], feat_scratch=tensors[14],
            )

        def forward(self, ids, weights):
            return tuple(arrival.prepare_arrivals(self.rt, layer, ids, weights) for layer in (3, 4))

    ids = torch.tensor([[7, 7]], dtype=torch.int32)
    weights = torch.tensor([[0.25, 0.75]])
    graph = torch.export.export(Snapshots(), (ids, weights), strict=True).graph
    snapshots = [op for op in graph.nodes if op.target == torch.ops.flare.tiered_moe_arrivals.default]
    assert [op.args[-2] for op in snapshots] == [3, 4]
    buffers = [node for op in snapshots for node in op.args[-5:-2]]
    assert len(set(buffers)) == 6
    for index, tensor in enumerate(buffers):
        value = tensor.meta["val"]
        assert value.shape == ((384, 2), (384,), (384, 8))[index % 3]
        assert value.dtype == torch.int64
