# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CUDA parity, spill, PTX, and CUDAGraph tests for kimi3.pointwise._situ."""

import os

import pytest
import torch
import triton

from hyperflare_recipes.recipes.kimi3.model import situ as reference_situ
from hyperflare_recipes.recipes.kimi3.pointwise import _situ, situ

if os.environ.get("FLARE_RUN_CUDA_TESTS") != "1" or not torch.cuda.is_available():
    pytest.skip("set FLARE_RUN_CUDA_TESTS=1 on a CUDA host to run GPU tests", allow_module_level=True)


@pytest.mark.parametrize(("rows", "width"), [(1, 4096), (17, 1536), (64, 9216), (128, 4096)])
def test_situ_cuda_parity_and_ptx(rows, width):
    device = torch.device("cuda")
    torch.manual_seed(0)
    gate_up = torch.randn((rows, 2 * width), dtype=torch.bfloat16, device=device) * 3.0
    out = torch.full((rows, width), float("nan"), dtype=torch.bfloat16, device=device)

    situ(gate_up, out)
    torch.cuda.synchronize()

    ref = reference_situ(gate_up)
    torch.testing.assert_close(out, ref, atol=2e-3, rtol=1e-2)
    assert torch.isfinite(out).all()

    block = min(1024, triton.next_power_of_2(width))
    compiled = _situ[(rows, triton.cdiv(width, block))](
        gate_up, out, gate_up.stride(0), out.stride(0), width, block
    )
    torch.cuda.synchronize()
    assert compiled.n_spills == 0
    ptx = compiled.asm["ptx"]
    assert any("ld.global" in line and "evict_first" in line for line in ptx.splitlines())
    assert not any("st.global" in line and "evict_first" in line for line in ptx.splitlines())


def test_situ_cudagraph_replay():
    device = torch.device("cuda")
    torch.manual_seed(3)
    rows, width = 64, 4096
    gate_up = torch.randn((rows, 2 * width), dtype=torch.bfloat16, device=device) * 2.0
    eager = torch.empty((rows, width), dtype=torch.bfloat16, device=device)
    out = torch.full((rows, width), float("nan"), dtype=torch.bfloat16, device=device)

    situ(gate_up, eager)
    situ(gate_up, out)
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        situ(gate_up, out)
    torch.cuda.synchronize()

    out.fill_(float("nan"))
    graph.replay()
    torch.cuda.synchronize()

    assert torch.equal(out, eager)
