# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""SM >= 9.0 CUDA graph capture test for pdl_compile_options through capture_forwards."""

from __future__ import annotations

import ctypes
import os
from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch

from hyperflare_recipes.components.pdl_compile import pdl_compile_options

pytestmark = pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1"
    or not torch.cuda.is_available()
    or torch.cuda.get_device_capability(0)[0] < 9,
    reason="requires FLARE_RUN_CUDA_TESTS=1 on a CC >= 9.0 CUDA device",
)

PROGRAMMATIC_EDGE = bytes((1, 0, 1, 0, 0, 0, 0, 0))


def _graph_edges(raw_graph: int) -> list[tuple[int, int, bytes]]:
    cuda = ctypes.CDLL("libcuda.so.1")
    count = ctypes.c_size_t()
    status = cuda.cuGraphGetEdges_v2(ctypes.c_void_p(raw_graph), None, None, None, ctypes.byref(count))
    assert status == 0, f"cuGraphGetEdges_v2(count) failed with status {status}"
    sources = (ctypes.c_void_p * count.value)()
    destinations = (ctypes.c_void_p * count.value)()
    data = (ctypes.c_ubyte * 8 * count.value)()
    if count.value:
        status = cuda.cuGraphGetEdges_v2(
            ctypes.c_void_p(raw_graph), sources, destinations, data, ctypes.byref(count)
        )
        assert status == 0, f"cuGraphGetEdges_v2(fill) failed with status {status}"
    return [(sources[i], destinations[i], bytes(data[i])) for i in range(count.value)]


class _DecodeStep:
    def __init__(self, x, w, out):
        self.x = x
        self.w = w
        self.out = out

    def __call__(self):
        # Two-stage reduction + elementwise chain forces multiple Inductor Triton kernels
        # with a data dependency on the same stream.
        mean = self.x.float().mean(dim=-1, keepdim=True)
        normed = (self.x.float() - mean) * self.w.float()
        activated = torch.nn.functional.silu(normed)
        second = activated.sum(dim=-1, keepdim=True)
        self.out.copy_((activated / (second.abs() + 1.0)).to(self.out.dtype))


def test_capture_forwards_with_pdl_compile_options_emits_programmatic_edges_and_matches_baseline(tmp_path):
    from ignition.preparation.capture import capture_forwards, reset_captured_graphs
    from ignition.preparation.execution import GraphSignature

    device = torch.device("cuda", 0)
    torch.manual_seed(0)
    src = torch.randn((32, 256), dtype=torch.bfloat16, device=device)
    scale = torch.randn((256,), dtype=torch.bfloat16, device=device)
    out_base = torch.empty((32, 256), dtype=torch.bfloat16, device=device)
    out_pdl = torch.empty((32, 256), dtype=torch.bfloat16, device=device)

    session = SimpleNamespace(
        namespace=SimpleNamespace(to_dict=lambda: {"test": "pdl_compile_cuda"}),
        autotune=False,
        capture=nullcontext,
        headroom_bytes=0,
        requested_compile_workers=1,
    )
    signatures = {"decode1": GraphSignature("decode", 1, 32)}

    stream_base = torch.cuda.Stream(device=device)
    pool_base = torch.cuda.graph_pool_handle()
    stream_pdl = torch.cuda.Stream(device=device)
    pool_pdl = torch.cuda.graph_pool_handle()
    graphs_base = None
    graphs_pdl = None

    try:
        graphs_base, _ = capture_forwards(
            {"decode1": _DecodeStep(src, scale, out_base)},
            signatures,
            session=session,
            device=device,
            stream=stream_base,
            pool=pool_base,
            compile_decoder=True,
            cache_root=tmp_path / "cache",
            retain_graphs=True,
            compile_options=None,
        )
        graphs_pdl, _ = capture_forwards(
            {"decode1": _DecodeStep(src, scale, out_pdl)},
            signatures,
            session=session,
            device=device,
            stream=stream_pdl,
            pool=pool_pdl,
            compile_decoder=True,
            cache_root=tmp_path / "cache",
            retain_graphs=True,
            compile_options=pdl_compile_options(device),
        )

        base_edges = _graph_edges(graphs_base["decode1"].raw_cuda_graph())
        pdl_edges = _graph_edges(graphs_pdl["decode1"].raw_cuda_graph())

        base_prog = [e for e in base_edges if e[2] == PROGRAMMATIC_EDGE]
        pdl_prog = [e for e in pdl_edges if e[2] == PROGRAMMATIC_EDGE]
        assert len(base_prog) == 0, f"expected zero programmatic edges without PDL, got {base_prog}"
        assert len(pdl_prog) > 0, f"expected programmatic edges with pdl_compile_options, got {pdl_edges}"

        out_base.zero_()
        out_pdl.zero_()
        with torch.cuda.stream(stream_base):
            graphs_base["decode1"].replay()
        stream_base.synchronize()
        with torch.cuda.stream(stream_pdl):
            graphs_pdl["decode1"].replay()
        stream_pdl.synchronize()

        assert torch.equal(out_base, out_pdl), (
            f"PDL replay differed from baseline: max abs {(out_base.float() - out_pdl.float()).abs().max().item()}"
        )
    finally:
        if graphs_base:
            reset_captured_graphs(graphs_base)
        if graphs_pdl:
            reset_captured_graphs(graphs_pdl)
