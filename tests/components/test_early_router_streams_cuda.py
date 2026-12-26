# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Forecast mixes and idle refills on the prediction stream match the main stream bit for bit."""

import os

import pytest
import torch

if os.environ.get("FLARE_RUN_CUDA_TESTS") != "1":
    pytest.skip("set FLARE_RUN_CUDA_TESTS=1 to run CUDA offload tests", allow_module_level=True)

from hyperflare_recipes.components.tiered_moe.ops import _op_fork_router_mix, _op_idle_refill, _op_router_mix
from tests.components.test_cross_layer_rate_slabs_cuda import Directory, harness

kernel_cache_dir = harness.kernel_cache_dir
kernel_mod = harness.kernel_mod


@pytest.mark.parametrize("rows", [1, 4, 16])
def test_mix_after_coefficients(kernel_cache_dir, kernel_mod, rows):
    main, coefficients, prediction = (torch.cuda.Stream() for _ in range(3))
    main.wait_stream(torch.cuda.current_stream())
    cache, layers, width = str(kernel_cache_dir), 2, 5120
    generator = torch.Generator("cuda").manual_seed(rows)
    with torch.cuda.stream(main):
        residual = torch.randn((rows, 4, width), device="cuda", generator=generator).bfloat16()
        sources = [torch.rand(shape, device="cuda", generator=generator)
                   for shape in ((rows, 4, 4), (rows, 4, 4), (rows, 4))]
        ffn, attention, pre = (torch.full_like(source, float("nan")) for source in sources)
        ballast = torch.randn((4096, 4096), device="cuda", generator=generator)
        product = torch.empty_like(ballast)
        live = torch.tensor([rows], dtype=torch.int32, device="cuda")
        histories = [torch.zeros((layers, 20), device="cuda") for _ in range(2)]
        outputs = [[residual.new_empty((rows, width)) for _ in range(2)] for _ in range(2)]

        def mixes(run, history, results):
            # Layer 0's attention mix writes the history that the other mix reads.
            run(residual, None, attention, pre, live, history, results[0], 0)
            run(residual, ffn, attention, pre, live, history, results[1], 0)

        def forked(*inputs):
            _op_fork_router_mix(*inputs, coefficients.cuda_stream, prediction.cuda_stream, cache)

        def step():
            coefficients.wait_stream(main)
            with torch.cuda.stream(coefficients):
                # Without the stream wait, the mixes would read NaN while the products run.
                for _ in range(4):
                    torch.mm(ballast, ballast, out=product)
                for target, source in zip((ffn, attention, pre), sources, strict=True):
                    target.copy_(source)
            mixes(forked, histories[0], outputs[0])
            main.wait_stream(prediction)

        step()
        graph = torch.cuda.CUDAGraph()
        for target in (ffn, attention, pre):
            target.fill_(float("nan"))
        with torch.cuda.graph(graph, stream=main):
            step()
        for _ in range(3):
            for source in sources:
                source.uniform_(generator=generator)
            for target in (ffn, attention, pre):
                target.fill_(float("nan"))
            histories[0].zero_()
            histories[1].zero_()
            graph.replay()
            mixes(lambda *inputs: _op_router_mix(*inputs, cache), histories[1], outputs[1])
            assert torch.equal(histories[0], histories[1]) and histories[1].any()
            for got, expected in zip(*outputs, strict=True):
                assert expected.isfinite().all() and torch.equal(got, expected)


@pytest.mark.parametrize("rows", [1, 4, 16])
def test_concurrent_idle_refill(kernel_cache_dir, kernel_mod, rows):
    classes = 4
    sizes = tuple(4096 * (rate + 1) for rate in range(classes))
    rates = torch.arange(64).repeat(8, 1) % classes
    issued = []
    for concurrent in (False, True):
        d = Directory(kernel_mod, rates, 8 * max(sizes) + 8 * sum(sizes), 8, shared=True, draft=False,
                      sizes=sizes, decayed=True, reuse=False, refill=True)
        with d.live() as stream:
            d.visit(6, list(range(32, 32 + classes)))
            d.visit(7, list(range(32, 40)))
            before = len(d.worker.commands_seen)
            state = [*d.state, *d.canon, d.expected]
            branch = torch.cuda.Stream()
            for _ in range(2):
                _op_idle_refill(
                    d.meta, [*state[:2], *state[3:]], d.active, d.refill, d.pool, d.vo, d.ro, d.rates, d.sizes,
                    7, d.experts, rows, 1, 0, str(kernel_cache_dir), d.slabs,
                    branch.cuda_stream if concurrent else 0,
                )
                stream.wait_stream(branch)
                stream.synchronize()
                # A pending copy counts against the byte budget, so settle it to compare the choices.
                d.worker.wait_idle()
            issued.append(sorted((op, idx, n) for op, idx, _, _, n in d.worker.commands_seen[before:]))
            requests = [idx for op, idx, _ in issued[-1] if op == harness.OPCODE_HOST_TO_DEV]
            d.visit(6, [idx % 64 for idx in requests])
            for idx in requests:
                start = d.vo[d.state[3][idx].item()].item()
                disk = d.worker.disk_extents[idx]
                assert torch.equal(d.pool[start:start + len(disk)].cpu(), disk)
            d.check()
    assert issued[0] and issued[0] == issued[1]
