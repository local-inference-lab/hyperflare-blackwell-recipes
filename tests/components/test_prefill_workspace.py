# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path
import shutil
import subprocess
from types import SimpleNamespace

import pytest

from hyperflare_recipes.components.tiered_moe import prefill_workspace as workspace
from hyperflare_recipes.components.tiered_moe.packer import TrellisSlabLayout


def test_workspace_ranges_and_pending_bindings(tmp_path):
    cxx = shutil.which("c++")
    if not cxx:
        pytest.skip("a C++ compiler is required")
    source = Path(__file__).with_name("prefill_workspace.cpp")
    include = source.parents[2] / "hyperflare_recipes/components/tiered_moe_kernel/csrc"
    program = tmp_path / "prefill"
    subprocess.run([cxx, "-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror", "-I", include, source, "-o", program],
                   check=True)
    subprocess.run([program], check=True)


@pytest.mark.parametrize("rank_bytes", (12 << 20, 6 << 20))
def test_workspace_protects_minimum_pool_and_staging(rank_bytes):
    config = SimpleNamespace(s_active_max=96, top_k=6)
    layout = TrellisSlabLayout(rate_bytes=(rank_bytes,), max_slab_bytes=rank_bytes,
                               total_model_bytes=rank_bytes * 40 * 384, rate_set=(3,))
    unit = 2 << 20
    lower, upper = workspace.pool_bounds(config, layout, unit, 500, layout.pool_bytes // unit)
    assert lower * unit >= workspace.END + (config.s_active_max + 1) * rank_bytes
    assert upper * unit < layout.total_model_bytes
    assert (upper + 1) * unit >= layout.total_model_bytes
    with pytest.raises(ValueError, match="staging slots"):
        workspace.pool_bounds(config, layout, unit, 500, lower - 1)


def test_workspace_selects_from_signatures_after_compilation():
    def signature(kind, rows, packed=0):
        return SimpleNamespace(kind=kind, token_capacity=rows, packed_token_capacity=packed, prefill_capacity=0)
    signatures = {
        "vision": signature("prefill", 8192),
        "terminal-no-mtp": signature("terminal_prefill", 2, 2048),
        "prefill": signature("vision", 8192),
        "decode": signature("decode", 32),
        "small": signature("terminal_prefill", 512),
        "packed": signature("mixed", 16, 2048),
    }
    plans = {key: SimpleNamespace(capture_allocation_sizes=(1234,)) for key in signatures}
    assert workspace.select(signatures, plans, signatures) == {"vision", "terminal-no-mtp"}
    plans["vision"].capture_allocation_sizes = (workspace.CAPACITY + 1,)
    with pytest.raises(ValueError, match="workspace plan"):
        workspace.select(signatures, plans, signatures)
    with pytest.raises(ValueError, match="workspace plan"):
        workspace.select(signatures, {}, signatures)


def _compiled(*calls):
    targets = (SimpleNamespace(_schema=SimpleNamespace(name=name)) for name in calls)
    return SimpleNamespace(backend=SimpleNamespace(invocations=[SimpleNamespace(target=t) for t in targets]))


@pytest.mark.parametrize("name", ("demand", "idle_refill", "predict", "new_transfer"))
def test_workspace_checks_all_stages_before_capture(name):
    valid = _compiled(workspace._PLAN, workspace._WAVE)
    workspace.verify_tiled_calls(valid)
    stages = [SimpleNamespace(template_key=i) for i in (0, 1)]
    compiled = SimpleNamespace(stages=stages, templates={0: valid, 1: _compiled("flare::tiered_moe_" + name)})
    with pytest.raises(ValueError, match="unsafe transfer"):
        workspace.verify_tiled_calls(compiled)
    with pytest.raises(ValueError, match="inspectable"):
        workspace.verify_tiled_calls(SimpleNamespace())
    with pytest.raises(ValueError, match="requires tiled"):
        workspace.verify_tiled_calls(_compiled(workspace._WAVE))


@pytest.mark.parametrize("failure", ("drain", "release", "forward", "size", None))
def test_workspace_failure_never_leaves_an_active_allocator(failure):
    calls = []

    def record(name):
        calls.append(name)
        if name == failure:
            raise RuntimeError("capture failed")
        if name == "end":
            return 0 if failure == "size" else 8 << 20

    lease = workspace.PrefillWorkspace.__new__(workspace.PrefillWorkspace)
    lease.module = SimpleNamespace(
        begin_workspace=lambda *args: record("begin"),
        stream_drain=lambda: record("drain"),
        stream_release_prefix=lambda: record("release"),
        end_workspace=lambda: record("end"),
    )
    lease.storage = object()
    lease.drain = lease.release = ()
    lease.failed = False
    lease.used = 0
    forward = _compiled(workspace._PLAN, workspace._WAVE)
    if failure is None:
        with lease.capture(forward):
            record("forward")
        assert calls == ["begin", "drain", "release", "forward", "end"]
        assert lease.used == 8 << 20 and not lease.failed
        return
    with pytest.raises(RuntimeError, match="capture"):
        with lease.capture(forward):
            record("forward")
    assert calls[-1] == "end" and calls.count("end") == 1
    with pytest.raises(RuntimeError, match="cannot reuse"):
        with lease.capture(forward):
            pytest.fail("a failed allocator was reused")


def test_workspace_rejects_only_overlapping_graph_copies(monkeypatch):
    import sys

    start = 0x100000000
    lease = workspace.PrefillWorkspace.__new__(workspace.PrefillWorkspace)
    lease.storage = SimpleNamespace(data_ptr=lambda: start, numel=lambda: 4096)
    copy = SimpleNamespace(srcDevice=start - 64, srcXInBytes=0, dstDevice=start + 4096, dstXInBytes=0,
                           WidthInBytes=64, Height=1, Depth=1)
    driver = SimpleNamespace(
        CUgraph=lambda graph: graph,
        CUresult=SimpleNamespace(CUDA_SUCCESS=0),
        CUgraphNodeType=SimpleNamespace(CU_GRAPH_NODE_TYPE_MEMCPY=1),
        cuGraphGetNodes=lambda graph, count=0: (0, [0, 1] if count else None, 2),
        cuGraphNodeGetType=lambda node: (0, node),
        cuGraphMemcpyNodeGetParams=lambda node: (0, copy),
    )
    monkeypatch.setitem(sys.modules, "cuda.bindings", SimpleNamespace(driver=driver))
    graph = SimpleNamespace(raw_cuda_graph=lambda: 41)
    lease.verify_graph(graph)
    copy.srcXInBytes = 1
    with pytest.raises(ValueError, match="dynamic workspace"):
        lease.verify_graph(graph)
    copy.srcXInBytes = 0
    copy.dstDevice -= 1
    with pytest.raises(ValueError, match="dynamic workspace"):
        lease.verify_graph(graph)
    copy.dstDevice += 1
    copy.Height = 2
    with pytest.raises(ValueError, match="multidimensional"):
        lease.verify_graph(graph)
    driver.cuGraphGetNodes = lambda *args: (1,)
    with pytest.raises(RuntimeError, match="inspect prefill graph"):
        lease.verify_graph(graph)
