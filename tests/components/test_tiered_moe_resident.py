# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Route masks and projection addresses for ready and pending experts."""

from pathlib import Path
import shutil
import subprocess
import tempfile

import pytest
import torch
from torch.fx.experimental.proxy_tensor import make_fx

from ignition.preparation.compilation import _lower_storage
from hyperflare_recipes.components.tiered_moe import ops


def test_resident_split_storage_outputs():
    def split(ids, weights):
        def table(n, dtype=torch.int32):
            return torch.empty(n, dtype=dtype)

        gate_up, down = table(384, torch.int64), table(384, torch.int64)
        outputs = tuple(torch.empty_like(x) for x in (ids, weights, ids, weights))
        ops._op_split_p8(
            table(1024, torch.int64), table(1), [table(96) for _ in range(3)],
            table(96, torch.uint8), table(96, torch.int64), table(15360), table(4, torch.int64),
            gate_up, down, ids, weights, *outputs, 39, "",
        )
        return gate_up, down, *outputs

    graph = make_fx(split, tracing_mode="fake")(torch.empty((16, 6), dtype=torch.int32), torch.empty(16, 6))
    calls = _lower_storage(graph)
    graph.graph.lint()
    assert len(calls) == 1
    call = next(node for node in graph.graph.nodes if node.target is torch.ops.flare.storage_call.default)
    outputs = next(node for node in graph.graph.nodes if node.op == "output")
    assert tuple(call.args[1]) == outputs.args[0]
    assert len(set(call.args[1])) == 6
    for op in vars(ops).values():
        if isinstance(op, torch.library.CustomOpDef):
            schema = op._opoverload._schema
            assert not (schema.is_mutable and schema.returns), schema.name


def test_resident_partition():
    compiler = shutil.which("c++")
    if compiler is None:
        pytest.skip("requires a C++17 compiler")
    src = Path(__file__).with_suffix(".cpp")
    include = src.parents[2] / "hyperflare_recipes/components/tiered_moe_kernel/csrc"
    with tempfile.TemporaryDirectory() as work:
        exe = Path(work) / "resident"
        subprocess.run([compiler, "-std=c++17", "-pipe", "-I", include, src, "-o", exe], check=True)
        subprocess.run([exe], check=True)
