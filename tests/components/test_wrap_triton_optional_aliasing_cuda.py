# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CUDA torch.compile(fullgraph=True) and CUDAGraph parity tests for optional disabled wrap_triton operands."""

from __future__ import annotations

import os

import pytest
import torch

from ignition.preparation.compilation import compile_forward
from hyperflare_recipes.components import ergo_residual_norm as ergo_rn
from hyperflare_recipes.components import hyperconnection_combine as hc_comb
from hyperflare_recipes.components import tether as tether_mod
from hyperflare_recipes.recipes.kimi3 import residual as kimi_res

pytestmark = pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1" or not torch.cuda.is_available(),
    reason="requires an explicitly assigned CUDA device and FLARE_RUN_CUDA_TESTS=1",
)


@torch.no_grad()
def test_kimi3_residual_mix_none_delta_and_mixture_compiled_and_cudagraph_cuda():
    device = torch.device("cuda", 0)
    torch.manual_seed(101)
    rows, hidden = 8, 512
    prefix = torch.randn((rows, hidden), dtype=torch.bfloat16, device=device)
    blocks = torch.randn((rows, 4, hidden), dtype=torch.bfloat16, device=device)
    score = torch.randn((hidden,), dtype=torch.float32, device=device)
    norm = torch.randn((hidden,), dtype=torch.bfloat16, device=device)

    out_eager = torch.full((rows, hidden), float("nan"), dtype=torch.bfloat16, device=device)
    kimi_res.ResidualStream(prefix.clone(), blocks.clone(), out_eager).mix(
        None, kimi_res.KEEP, sources=2, write=-1, score=score, norm=norm, eps=1e-5, output_eps=1e-5
    )
    torch.cuda.synchronize()

    out_compiled = torch.full((rows, hidden), float("nan"), dtype=torch.bfloat16, device=device)
    stream_c = kimi_res.ResidualStream(prefix.clone(), blocks.clone(), out_compiled)

    @torch.compile(fullgraph=True)
    def run_mix(sc, nw):
        return stream_c.mix(None, kimi_res.KEEP, sources=2, write=-1, score=sc, norm=nw, eps=1e-5, output_eps=1e-5)

    res_c = run_mix(score, norm)
    torch.cuda.synchronize()
    assert torch.equal(res_c, out_eager)

    out_graph = torch.full((rows, hidden), float("nan"), dtype=torch.bfloat16, device=device)
    stream_g = kimi_res.ResidualStream(prefix.clone(), blocks.clone(), out_graph)

    def step():
        return stream_g.mix(None, kimi_res.KEEP, sources=2, write=-1, score=score, norm=norm, eps=1e-5, output_eps=1e-5)

    compiled = compile_forward(step)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        compiled()
    stream.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        compiled()
    out_graph.fill_(float("nan"))
    graph.replay()
    torch.cuda.synchronize()
    try:
        assert torch.equal(out_graph, out_eager)
    finally:
        graph.reset()


@torch.no_grad()
def test_ergo_residual_norm_mxfp8_none_shared_sf_compiled_and_cudagraph_cuda():
    device = torch.device("cuda", 0)
    torch.manual_seed(202)
    rows, hidden = 8, 512
    branch = torch.randn((rows, hidden), dtype=torch.bfloat16, device=device)
    residual = torch.randn((rows, hidden), dtype=torch.float32, device=device)
    post_w = torch.randn((hidden,), dtype=torch.float32, device=device)
    next_w = torch.randn((hidden,), dtype=torch.float32, device=device)
    branch_coef = torch.randn((hidden,), dtype=torch.float32, device=device)
    residual_coef = torch.randn((hidden,), dtype=torch.float32, device=device)

    fp8_eager = torch.zeros((rows, hidden), dtype=torch.float8_e4m3fn, device=device)
    sf_eager = torch.full((rows, hidden // 128), -1, dtype=torch.int32, device=device)
    res_eager, nxt_eager = ergo_rn.ergo_residual_norm(
        branch,
        residual,
        post_weight=post_w,
        branch_coef=branch_coef,
        residual_coef=residual_coef,
        next_weight=next_w,
        x_fp8=fp8_eager,
        x_sf=sf_eager,
        shared_sf=None,
    )
    torch.cuda.synchronize()

    fp8_c = torch.zeros((rows, hidden), dtype=torch.float8_e4m3fn, device=device)
    sf_c = torch.full((rows, hidden // 128), -1, dtype=torch.int32, device=device)

    @torch.compile(fullgraph=True)
    def run_rn(b, r, pw, bc, rc, nw, xf, xs):
        return ergo_rn.ergo_residual_norm(
            b, r, post_weight=pw, branch_coef=bc, residual_coef=rc, next_weight=nw,
            x_fp8=xf, x_sf=xs, shared_sf=None,
        )

    res_c, nxt_c = run_rn(branch, residual, post_w, branch_coef, residual_coef, next_w, fp8_c, sf_c)
    torch.cuda.synchronize()
    assert torch.equal(res_c, res_eager)
    assert torch.equal(nxt_c, nxt_eager)
    assert torch.equal(fp8_c.view(torch.uint8), fp8_eager.view(torch.uint8))
    assert torch.equal(sf_c, sf_eager)

    fp8_g = torch.zeros((rows, hidden), dtype=torch.float8_e4m3fn, device=device)
    sf_g = torch.full((rows, hidden // 128), -1, dtype=torch.int32, device=device)
    res_g = torch.full_like(res_eager, float("nan"))
    nxt_g = torch.full_like(nxt_eager, float("nan"))

    def step():
        ergo_rn.ergo_residual_norm(
            branch,
            residual,
            post_weight=post_w,
            branch_coef=branch_coef,
            residual_coef=residual_coef,
            next_weight=next_w,
            residual_out=res_g,
            next_input=nxt_g,
            x_fp8=fp8_g,
            x_sf=sf_g,
            shared_sf=None,
        )
        return res_g

    compiled = compile_forward(step)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        compiled()
    stream.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        compiled()
    res_g.fill_(float("nan"))
    nxt_g.fill_(float("nan"))
    fp8_g.zero_()
    sf_g.fill_(-1)
    graph.replay()
    torch.cuda.synchronize()
    try:
        assert torch.equal(res_g, res_eager)
        assert torch.equal(nxt_g, nxt_eager)
        assert torch.equal(fp8_g.view(torch.uint8), fp8_eager.view(torch.uint8))
        assert torch.equal(sf_g, sf_eager)
    finally:
        graph.reset()


@pytest.mark.parametrize("with_norm", [False, True])
@torch.no_grad()
def test_hyperconnection_tiled_combine_down_none_next_inj_compiled_and_cudagraph_cuda(with_norm):
    device = torch.device("cuda", 0)
    torch.manual_seed(303)
    tokens, hidden, lowrank = 64, 512, 64
    state = torch.randn((tokens, 4 * hidden), dtype=torch.bfloat16, device=device)
    block_out = torch.randn((tokens, hidden), dtype=torch.bfloat16, device=device)
    inj = torch.randn((tokens, 4), dtype=torch.bfloat16, device=device)
    gain = torch.randn((4 * hidden,), dtype=torch.float32, device=device)
    down_w = torch.randn((lowrank, 4 * hidden), dtype=torch.bfloat16, device=device) * 0.02

    combined = torch.empty_like(state)
    normalized = torch.empty_like(state)
    bottleneck = torch.empty((tokens, lowrank), dtype=torch.bfloat16, device=device)

    if with_norm:
        spec = hc_comb.warmup_tiled_combine_down(
            state,
            block_out,
            inj,
            gain,
            down_w,
            combined,
            normalized,
            bottleneck,
            eps=1e-6,
            has_next_injection=False,
            fuse_mlp=False,
        )
        launcher = hc_comb.launch_tiled_combine_down
    else:
        spec = hc_comb.warmup_tiled_combine_down_no_norm(
            state,
            block_out,
            inj,
            gain,
            down_w,
            combined,
            bottleneck,
            eps=1e-6,
            has_next_injection=False,
            fuse_mlp=False,
        )
        launcher = hc_comb.launch_tiled_combine_down_no_norm

    e_comb, e_aux, e_bn, e_next = launcher(state, block_out, inj, gain, down_w, spec=spec)
    torch.cuda.synchronize()
    assert e_next is None

    @torch.compile(fullgraph=True)
    def run_launch(s, b, i, g, dw):
        c, aux, bn, _ = launcher(s, b, i, g, dw, spec=spec)
        return c, aux, bn

    c_comb, c_aux, c_bn = run_launch(state, block_out, inj, gain, down_w)
    torch.cuda.synchronize()
    assert torch.equal(c_comb, e_comb)
    assert torch.equal(c_aux, e_aux)
    assert torch.equal(c_bn, e_bn)

    g_comb = torch.full_like(e_comb, float("nan"))
    g_bn = torch.full_like(e_bn, float("nan"))

    def step():
        c, _aux, bn, _ = launcher(state, block_out, inj, gain, down_w, spec=spec)
        g_comb.copy_(c)
        g_bn.copy_(bn)
        return g_bn

    compiled = compile_forward(step)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        compiled()
    stream.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        compiled()
    g_comb.fill_(float("nan"))
    g_bn.fill_(float("nan"))
    graph.replay()
    torch.cuda.synchronize()
    try:
        assert torch.equal(g_comb, e_comb)
        assert torch.equal(g_bn, e_bn)
    finally:
        graph.reset()


@torch.no_grad()
def test_tether_dyn_conv_k2_prepare_emit_prev_false_compiled_and_cudagraph_cuda():
    device = torch.device("cuda", 0)
    torch.manual_seed(404)
    b, k_blk, d, gs = 2, 4, 64, 16
    rows = b * k_blk
    groups = d // gs
    normed = torch.randn((rows, d), dtype=torch.bfloat16, device=device)
    dyn = torch.randn((rows, 4 * groups), dtype=torch.bfloat16, device=device)
    base = torch.randn((2, 2, d), dtype=torch.bfloat16, device=device)

    def run_prepare(n, dy, ba):
        out = torch.empty_like(n)
        prev_dummy = torch.empty((1,), dtype=out.dtype, device=out.device)
        torch.library.wrap_triton(tether_mod._tether_dyn_conv_k2_prepare_kernel)[(rows,)](
            n, dy, ba, out, prev_dummy, k_blk, d, groups, gs, False, num_warps=4
        )
        return out

    ref_out = run_prepare(normed, dyn, base)
    torch.cuda.synchronize()

    compiled_fn = torch.compile(run_prepare, fullgraph=True)
    c_out = compiled_fn(normed, dyn, base)
    torch.cuda.synchronize()
    assert torch.equal(c_out, ref_out)

    g_out = torch.full_like(ref_out, float("nan"))

    def step():
        g_out.copy_(run_prepare(normed, dyn, base))
        return g_out

    compiled = compile_forward(step)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        compiled()
    stream.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        compiled()
    g_out.fill_(float("nan"))
    graph.replay()
    torch.cuda.synchronize()
    try:
        assert torch.equal(g_out, ref_out)
    finally:
        graph.reset()
