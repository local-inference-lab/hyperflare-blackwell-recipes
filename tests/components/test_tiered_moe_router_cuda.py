# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0
"""Calibrated projection, transfer selection and deferred join in one captured graph."""

import os

import pytest
import torch

if os.environ.get("FLARE_RUN_CUDA_TESTS") != "1":
    pytest.skip("set FLARE_RUN_CUDA_TESTS=1 to run CUDA offload tests", allow_module_level=True)

from hyperflare_recipes.components.tiered_moe.ops import _op_fork_direct_prefetch, _op_join_predict
from tests.components.test_tiered_moe_prefetch_cuda import _directory, harness

kernel_cache_dir = harness.kernel_cache_dir
kernel_mod = harness.kernel_mod


@pytest.mark.parametrize("kind,live", [(0, 1), (0, 16), (1, 1), (1, 9), (1, 16)])
def test_router_capture(kernel_cache_dir, kernel_mod, kind, live):
    with _directory(kernel_mod, layer_count=1, ram_per_layer=16) as (device, state, commands):
        gen = torch.Generator().manual_seed(172)
        x = torch.randn(16, 64, generator=gen).bfloat16()
        gate = (torch.randn(16, 64, generator=gen) * 0.005).bfloat16()
        bias = torch.linspace(-0.9, -0.5, 16)
        bias[0], bias[7], bias[8], bias[9] = 0.25, 0.45, 0.21, 0.05
        raw = x.double() @ gate.double().T
        scores = torch.nn.functional.softplus(raw[:live]).sqrt() + bias.double()
        cut = scores.topk(7).values[:, 5:7].mean(dim=1, keepdim=True)
        slope, offset = (23.64, -0.82) if kind == 0 else (16.05, -0.83)
        p = torch.sigmoid(slope * (scores - cut) + offset)
        union = 1 - (1 - p.masked_fill(p < 0.12, 0)).prod(0)
        source = (raw.float() if kind == 0 else x).to(device)
        gate, bias = gate.to(device), bias.to(device)
        scratch = torch.empty(17 * 16, device=device)
        count = torch.zeros(1, dtype=torch.int32, device=device)
        token = torch.empty(1, dtype=torch.bfloat16, device=device)
        saved_count = torch.empty_like(count)
        branch = torch.cuda.Stream()
        reads = [*state[:2], *state[3:]]

        def predict():
            _op_fork_direct_prefetch(
                state[2], reads, token, [scratch, gate, bias, saved_count], source, count, source,
                gate, bias, None, None, 0, 0, 0, 0, 1, 2, 48, branch.cuda_stream, str(kernel_cache_dir),
                router_kind=kind, router_top_k=6,
            )
            if kind:
                _op_join_predict(state[2], token, source, gate, bias, None, source, branch.cuda_stream)

        predict()
        stream = torch.cuda.current_stream()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream, capture_error_mode="thread_local"):
            predict()
        graph.replay()
        count.fill_(live)
        scratch.fill_(float("nan"))
        graph.replay()
        stream.synchronize()
        torch.testing.assert_close(scratch[-16:].double().cpu(), union, atol=3e-6, rtol=1e-5)
        if kind:
            assert union[7] >= 0.85 and union[7] == union[4:].max()
        assert state[15][state[3][0]].item() >= state[2][7].item() + 1
    assert commands == ([(harness.OPCODE_HOST_TO_DEV, 7)] if kind else [])
