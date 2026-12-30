# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Prepared grouped attention projection with compiled, allocation-stable replay."""

import os

import pytest
import torch
from b12x.gemm import wo_projection
from b12x.gemm._shared.wo_mxfp8 import dequantize_mxfp8_rows_torch
from b12x.preparation import PreparationSession

from hyperflare_recipes.components.attention_output import PreparedGroupedOutputProjection
from ignition.preparation.compilation import compile_forward

pytestmark = pytest.mark.skipif(os.environ.get("FLARE_RUN_CUDA_TESTS") != "1",
                              reason="requires an explicitly assigned CUDA device")


def _expected_grouped_output(source, packed, plan):
    a_deq = dequantize_mxfp8_rows_torch(packed.wo_a.values, packed.wo_a.scale_rows)
    b_deq = dequantize_mxfp8_rows_torch(packed.wo_b.values, packed.wo_b.scale_rows)
    selection = getattr(plan, "selection", None)
    backend = None if selection is None else getattr(selection.config, "backend", None)
    if backend == "a16_tc_gemv":
        # A16 TC-GEMV keeps BF16 activations across WO-A and WO-B (default on SM121 small-M).
        intermediate = torch.einsum("tgd,rdg->tgr", source.float(), a_deq.float()).bfloat16()
        return (intermediate.reshape(source.shape[0], -1).float() @ b_deq.T.float()).bfloat16()
    x = wo_projection.quantize_input(source, plan=plan)
    x_deq = dequantize_mxfp8_rows_torch(x.values, x.scale_rows)
    intermediate = torch.einsum("tdg,rdg->trg", x_deq, a_deq).bfloat16()
    quantized = wo_projection.quantize_input_b(intermediate, plan=plan)
    values = dequantize_mxfp8_rows_torch(quantized.values, quantized.scale_rows)
    return (values @ b_deq.T).bfloat16()


@pytest.mark.parametrize("functional", [False, True])
@pytest.mark.parametrize("tokens", [1, 4, 17, 4096])
@pytest.mark.parametrize("groups", [2, 3])
@torch.no_grad()
def test_grouped_output_compiled_replay(tokens, groups, functional):
    device = torch.device("cuda:0")
    generator = torch.Generator(device=device).manual_seed(4123)
    width, rank, hidden = 4096, 1024, 5120
    def weight(shape):
        values = (torch.randn(shape, device=device, generator=generator) * 16).to(torch.float8_e4m3fn)
        scales = torch.full((shape[0] // 32, shape[1] // 32), 117, dtype=torch.uint8, device=device)
        return values, scales.view(torch.float8_e8m0fnu)
    a, sa = weight((groups * rank, width))
    b, sb = weight((hidden, groups * rank))
    packed = wo_projection.pack_weights(a, sa, b, sb, groups=groups, group_width=width,
                                       rank=rank, hidden=hidden, block_size=(32, 32))
    source = torch.randn((tokens, groups, width), dtype=torch.bfloat16, device=device, generator=generator) * .125
    output = torch.empty((tokens, hidden), dtype=source.dtype, device=device)
    with PreparationSession(device=device, autotune=False, compile_workers=2) as session:
        operation = PreparedGroupedOutputProjection(source, packed, output,
            session=session, name="wo", workspace=None)
        if functional:
            operation.functional(session=session)
        forward = compile_forward(lambda: output.copy_(operation(source)))
        forward()
        graph = torch.cuda.CUDAGraph()
        with session.capture(), torch.cuda.graph(graph):
            forward()
        torch.cuda.synchronize()
        for gain in (1, -.5, 2):
            source.mul_(gain)
            if not functional:
                operation.scratch.fill_(255)
            output.fill_(float("nan"))
            allocated = torch.cuda.memory_allocated()
            graph.replay()
            torch.cuda.synchronize()
            assert torch.cuda.memory_allocated() == allocated
            expected = _expected_grouped_output(source, packed, operation.plan)
            error = (output.float() - expected.float()).square().mean().sqrt()
            assert error < expected.float().square().mean().sqrt() * .003
            torch.testing.assert_close(output, expected, rtol=.02, atol=.003)
            del expected, error
        graph.reset()
