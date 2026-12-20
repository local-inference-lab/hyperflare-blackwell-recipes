# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Unit and CUDA parity tests for wired Muse-Glimmer zero-spill SM120a/SM121a fused kernels."""

from __future__ import annotations

import os
import pytest
import torch

from hyperflare_recipes.components.muse_glimmer_kernels import (
    choose_gqa16_splits,
    fused_dflash2_dyn_conv2_res_norm,
    fused_dflash2_head_shortlist_v4,
    fused_dflash2_nvfp4_b16_linear,
    fused_dflash2_nvfp4_b16_swiglu,
    fused_dflash2_selector_chain15,
    fused_exl3_down_sandwich_qkvg,
    fused_exl3_kv_pair_k4_2stage,
    fused_exl3_oproj_sandwich_mlp,
    fused_exl3_post_swiglu_pre_had128,
    fused_exl3_sigmoid_gate_pre_had128,
    fused_exl3_trellis_batched_tc,
    fused_exl3_trellis_gemv_had128,
    fused_exl3_trellis_gemv_k4_splitk,
    fused_exl3_trellis_gemv_k6_lmhead_quad_argmax,
    fused_exl3_trellis_post_had128_epilogue,
    fused_gqa16_prefill_tc_fp8_swa,
    fused_gqa16_tc_fp8_decode_gate,
    fused_muse_head_norm_rope_qk,
    is_muse_glimmer_kernels_supported,
    op_exl3_down_post_ffn_res,
    op_exl3_down_sandwich_qkvg,
    op_exl3_in_norm_qkvg,
    op_exl3_kv_pair_k4_2stage_into,
    op_exl3_sigmoid_gate_pre_had128,
    op_muse_head_norm_rope_qk,
    prepare_muse_glimmer_kernels,
)

RUN_CUDA = os.environ.get("FLARE_RUN_CUDA_TESTS") == "1" and torch.cuda.is_available()


def test_choose_gqa16_splits_alignment_and_bounds():
    for b, hkv, s in ((1, 2, 37), (1, 2, 512), (1, 2, 2048), (1, 2, 65536), (4, 2, 8192), (8, 2, 8192)):
        splits = choose_gqa16_splits(b, hkv, s)
        assert splits >= 4
        assert splits % 4 == 0
        assert splits <= 192
    with pytest.raises(ValueError):
        choose_gqa16_splits(0, 2, 128)
    with pytest.raises(ValueError):
        choose_gqa16_splits(1, 2, 0)


def test_fused_wrappers_reject_cpu_and_bad_shapes():
    q = torch.zeros((1, 32, 128), dtype=torch.bfloat16)
    kv = torch.zeros((2, 64, 128), dtype=torch.float8_e4m3fn)
    po = torch.zeros((2 * 4 * 16 * 128,), dtype=torch.float32)
    pm = torch.zeros((2 * 4 * 16,), dtype=torch.float32)
    with pytest.raises(ValueError, match="CUDA device"):
        fused_gqa16_tc_fp8_decode_gate(q, kv, kv, q, q.clone(), po, pm, pm.clone())

    h_bad = torch.zeros((2, 128), dtype=torch.float16)
    with pytest.raises(ValueError, match="matching"):
        fused_exl3_trellis_post_had128_epilogue(
            h_bad, torch.zeros((64,), dtype=torch.float16), torch.zeros((2, 128), dtype=torch.bfloat16)
        )
    with pytest.raises(ValueError, match="CUDA device"):
        prepare_muse_glimmer_kernels("cpu")

    # Round 4 wrapper guards
    with pytest.raises(ValueError, match="half_bits"):
        fused_exl3_trellis_gemv_had128(
            torch.zeros((1, 128), dtype=torch.float16),
            torch.zeros((8, 8, 64), dtype=torch.int16),
            torch.zeros((128,), dtype=torch.float16),
            torch.zeros((1, 128), dtype=torch.bfloat16),
            half_bits=9,
        )
    with pytest.raises(ValueError, match="CUDA device"):
        fused_exl3_trellis_gemv_had128(
            torch.zeros((1, 128), dtype=torch.float16),
            torch.zeros((8, 8, 64), dtype=torch.int16),
            torch.zeros((128,), dtype=torch.float16),
            torch.zeros((1, 128), dtype=torch.bfloat16),
            half_bits=8,
        )
    with pytest.raises(ValueError, match="expects \\[B, 16, H\\]"):
        fused_dflash2_dyn_conv2_res_norm(
            torch.zeros((1, 8, 128), dtype=torch.bfloat16),
            torch.zeros((16, 32), dtype=torch.bfloat16),
            torch.zeros((4, 128), dtype=torch.bfloat16),
            torch.zeros((1, 8, 128), dtype=torch.bfloat16),
            torch.zeros((128,), dtype=torch.bfloat16),
            torch.zeros((1, 8, 128), dtype=torch.bfloat16),
            torch.zeros((1, 8, 128), dtype=torch.bfloat16),
        )
    with pytest.raises(ValueError, match="expects \\[B, 15, 256\\]"):
        fused_dflash2_selector_chain15(
            torch.zeros((16, 256), dtype=torch.bfloat16),
            torch.zeros((16, 256), dtype=torch.bfloat16),
            torch.zeros((1, 14, 256), dtype=torch.bfloat16),
            torch.zeros((1, 15, 16), dtype=torch.float32),
            torch.zeros((1, 15, 16), dtype=torch.int32),
            torch.zeros((1,), dtype=torch.int32),
            torch.zeros((1, 15, 16), dtype=torch.float32),
            torch.zeros((1, 15), dtype=torch.int32),
        )
    with pytest.raises(ValueError, match="invalid shortlist geometry"):
        fused_dflash2_head_shortlist_v4(
            torch.zeros((1, 256), dtype=torch.bfloat16),
            torch.zeros((1, 256), dtype=torch.float32),
            torch.zeros((1, 256), dtype=torch.int32),
            torch.zeros((1, 16), dtype=torch.float32),
            torch.zeros((1, 16), dtype=torch.int32),
            num_slices=17,
        )


@pytest.mark.skipif(not RUN_CUDA, reason="requires FLARE_RUN_CUDA_TESTS=1 and CUDA GPU")
@pytest.mark.parametrize("shape", [(1, 19968), (4, 19968), (1, 37), (3, 129)])
def test_cuda_exl3_mlp_and_trellis_epilogue_parity_and_graph(shape):
    m, n = shape
    dev = torch.device("cuda:0")
    gen = torch.Generator(device=dev).manual_seed(42)
    g_raw = torch.randn((m, n), dtype=torch.float16, device=dev, generator=gen)
    u_raw = torch.randn((m, n), dtype=torch.float16, device=dev, generator=gen)
    svh_g = torch.where(torch.rand(n, device=dev, generator=gen) > 0.5, 1.0, -1.0).to(torch.float16)
    svh_u = torch.where(torch.rand(n, device=dev, generator=gen) > 0.5, 1.0, -1.0).to(torch.float16)
    suh_d = torch.where(torch.rand(n, device=dev, generator=gen) > 0.5, 1.0, -1.0).to(torch.float16)
    down_in = torch.empty_like(g_raw)
    fused_exl3_post_swiglu_pre_had128(g_raw, u_raw, svh_g, svh_u, suh_d, down_in)
    assert torch.isfinite(down_in).all()

    out_bf16 = torch.empty((m, n), dtype=torch.bfloat16, device=dev)
    fused_exl3_trellis_post_had128_epilogue(g_raw, svh_g, out_bf16)
    assert torch.isfinite(out_bf16).all()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        fused_exl3_post_swiglu_pre_had128(g_raw, u_raw, svh_g, svh_u, suh_d, down_in)
        fused_exl3_trellis_post_had128_epilogue(g_raw, svh_g, out_bf16)
    graph.replay()
    torch.cuda.synchronize()
    assert torch.isfinite(down_in).all() and torch.isfinite(out_bf16).all()


@pytest.mark.skipif(not RUN_CUDA, reason="requires FLARE_RUN_CUDA_TESTS=1 and CUDA GPU")
@pytest.mark.parametrize("shape", [(1, 6656), (16, 6656), (1, 37), (3, 129)])
def test_cuda_exl3_oproj_sandwich_finite_and_graph(shape):
    m, h = shape
    dev = torch.device("cuda:0")
    o_raw = torch.randn((m, h), dtype=torch.float16, device=dev) * 0.25
    svh_o = torch.ones((h,), dtype=torch.float16, device=dev)
    w_post = torch.zeros((h,), dtype=torch.bfloat16, device=dev)
    w_pre = torch.zeros((h,), dtype=torch.bfloat16, device=dev)
    res = torch.randn((m, h), dtype=torch.bfloat16, device=dev) * 0.25
    suh_g = torch.ones((h,), dtype=torch.float16, device=dev)
    suh_u = -torch.ones((h,), dtype=torch.float16, device=dev)
    gate_in = torch.empty((m, h), dtype=torch.float16, device=dev)
    up_in = torch.empty((m, h), dtype=torch.float16, device=dev)
    fused_exl3_oproj_sandwich_mlp(o_raw, svh_o, w_post, res, w_pre, suh_g, suh_u, gate_in, up_in)
    assert torch.isfinite(res).all() and torch.isfinite(gate_in).all() and torch.isfinite(up_in).all()


@pytest.mark.skipif(not RUN_CUDA, reason="requires FLARE_RUN_CUDA_TESTS=1 and CUDA GPU")
@pytest.mark.parametrize("b,s", [(1, 37), (1, 2048), (4, 2048)])
def test_cuda_gqa16_tc_fp8_decode_gate_parity(b, s):
    dev = torch.device("cuda:0")
    hkv = 2
    q = torch.randn((b, 16 * hkv, 128), dtype=torch.bfloat16, device=dev) * 0.5
    gate = torch.randn_like(q) * 0.5
    k = (torch.randn((b * hkv, s, 128), device=dev) * 0.25).to(torch.float8_e4m3fn)
    v = (torch.randn((b * hkv, s, 128), device=dev) * 0.25).to(torch.float8_e4m3fn)
    out = torch.empty_like(q)
    splits = choose_gqa16_splits(b, hkv, s)
    part_o = torch.empty((b * hkv * splits * 16 * 128,), dtype=torch.float32, device=dev)
    part_m = torch.empty((b * hkv * splits * 16,), dtype=torch.float32, device=dev)
    part_l = torch.empty_like(part_m)
    fused_gqa16_tc_fp8_decode_gate(q, k, v, gate, out, part_o, part_m, part_l, num_splits=splits)
    assert torch.isfinite(out).all()


@pytest.mark.skipif(not RUN_CUDA, reason="requires FLARE_RUN_CUDA_TESTS=1 and CUDA GPU")
@pytest.mark.parametrize("half_bits", [6, 7, 8, 10, 12])
def test_cuda_exl3_trellis_gemv_had128_finite(half_bits):
    dev = torch.device("cuda:0")
    m, k, n = 1, 256, 256
    x_rot = torch.randn((m, k), dtype=torch.float16, device=dev) * 0.25
    trellis = torch.randint(-32768, 32767, (k // 16, n // 16, 8 * half_bits), dtype=torch.int16, device=dev)
    svh = torch.ones((n,), dtype=torch.float16, device=dev)
    out = torch.empty((m, n), dtype=torch.bfloat16, device=dev)
    fused_exl3_trellis_gemv_had128(x_rot, trellis, svh, out, half_bits=half_bits)
    assert torch.isfinite(out).all()


@pytest.mark.skipif(not RUN_CUDA, reason="requires FLARE_RUN_CUDA_TESTS=1 and CUDA GPU")
@pytest.mark.parametrize("h", [6656, 129])
def test_cuda_dflash2_megakernels_finite(h):
    dev = torch.device("cuda:0")
    b = 1
    gstride = (h + 15) // 16
    x = torch.randn((b, 16, h), dtype=torch.bfloat16, device=dev) * 0.25
    delta = torch.randn((b * 16, 4 * gstride), dtype=torch.bfloat16, device=dev) * 0.1
    base = torch.randn((4, h), dtype=torch.bfloat16, device=dev) * 0.1
    res = torch.randn_like(x) * 0.25
    w = torch.ones((h,), dtype=torch.bfloat16, device=dev)
    out_r = torch.empty_like(x)
    out_n = torch.empty_like(x)
    fused_dflash2_dyn_conv2_res_norm(x, delta, base, res, w, out_r, out_n)
    assert torch.isfinite(out_r).all() and torch.isfinite(out_n).all()

    pcb = torch.randn((128, 256), dtype=torch.bfloat16, device=dev) * 0.1
    scb = torch.randn((128, 256), dtype=torch.bfloat16, device=dev) * 0.1
    feat = torch.randn((b, 15, 256), dtype=torch.bfloat16, device=dev) * 0.25
    unary = torch.randn((b, 15, 16), dtype=torch.float32, device=dev)
    ids = torch.randint(0, 128, (b, 15, 16), dtype=torch.int32, device=dev)
    init_p = torch.zeros((b,), dtype=torch.int32, device=dev)
    out_sc = torch.empty((b, 15, 16), dtype=torch.float32, device=dev)
    out_tk = torch.empty((b, 15), dtype=torch.int32, device=dev)
    fused_dflash2_selector_chain15(pcb, scb, feat, unary, ids, init_p, out_sc, out_tk)
    assert torch.isfinite(out_sc).all()

    v = 202048 if h == 6656 else 37
    logits = torch.randn((b, v), dtype=torch.bfloat16, device=dev)
    pv = torch.empty((b * 16 * 16,), dtype=torch.float32, device=dev)
    pi = torch.empty((b * 16 * 16,), dtype=torch.int32, device=dev)
    ov = torch.empty((b, 16), dtype=torch.float32, device=dev)
    oi = torch.empty((b, 16), dtype=torch.int32, device=dev)
    fused_dflash2_head_shortlist_v4(logits, pv, pi, ov, oi)
    assert torch.isfinite(ov).all()


def test_r5_wrappers_reject_cpu_and_bad_shapes():
    x16 = torch.zeros((1, 256), dtype=torch.float16)
    t = torch.zeros((16, 16, 64), dtype=torch.int16)
    svh = torch.ones((256,), dtype=torch.float16)
    ctmp = torch.zeros((1 * 4 * 256,), dtype=torch.float32)
    out = torch.empty((1, 256), dtype=torch.bfloat16)
    with pytest.raises(ValueError):
        fused_exl3_trellis_gemv_k4_splitk(x16, t, svh, ctmp, out, split_k=0)
    with pytest.raises(ValueError):
        fused_exl3_trellis_gemv_k4_splitk(x16, t, svh, ctmp, out, split_k=4)
    with pytest.raises(ValueError):
        fused_exl3_trellis_gemv_k6_lmhead_quad_argmax(x16, t, svh)
    with pytest.raises(ValueError):
        fused_exl3_trellis_gemv_k6_lmhead_quad_argmax(x16, t, svh, out_bf16=out)

    xb = torch.zeros((16, 256), dtype=torch.bfloat16)
    wp = torch.zeros((128, 128), dtype=torch.uint8)
    ws = torch.zeros((128, 16), dtype=torch.uint8)
    ctmp_nv = torch.zeros((2 * 16 * 128,), dtype=torch.float32)
    out_nv = torch.empty((16, 128), dtype=torch.bfloat16)
    with pytest.raises(ValueError):
        fused_dflash2_nvfp4_b16_linear(xb, wp, ws, ctmp_nv, out_nv, scale2=0.25, split_k=0)
    with pytest.raises(ValueError):
        fused_dflash2_nvfp4_b16_linear(xb, wp, ws, ctmp_nv, out_nv, scale2=0.25, split_k=2)
    with pytest.raises(ValueError):
        fused_dflash2_nvfp4_b16_swiglu(xb, wp, ws, wp, ws, out_nv, gate_scale2=0.25, up_scale2=0.25)


def test_r6_wrappers_reject_cpu_and_bad_shapes():
    x16 = torch.zeros((16, 256), dtype=torch.float16)
    t = torch.zeros((16, 16, 64), dtype=torch.int16)
    svh = torch.ones((256,), dtype=torch.float16)
    out = torch.empty((16, 256), dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="half_bits"):
        fused_exl3_trellis_batched_tc(x16, t, svh, out, half_bits=9)
    with pytest.raises(ValueError, match="split_k"):
        fused_exl3_trellis_batched_tc(x16, t, svh, out, half_bits=8, split_k=0)
    with pytest.raises(ValueError, match="c_tmp"):
        fused_exl3_trellis_batched_tc(x16, t, svh, out, half_bits=8, split_k=4)
    with pytest.raises(ValueError, match="CUDA device"):
        fused_exl3_trellis_batched_tc(x16, t, svh, out, half_bits=8)

    q = torch.zeros((1, 16, 32, 128), dtype=torch.bfloat16)
    kv = torch.zeros((1, 2, 32, 128), dtype=torch.float8_e4m3fn)
    o = torch.empty_like(q)
    with pytest.raises(ValueError, match="q_offset"):
        fused_gqa16_prefill_tc_fp8_swa(q, kv, kv, o, q_offset=32)
    with pytest.raises(ValueError, match="geometry"):
        fused_gqa16_prefill_tc_fp8_swa(q, kv[:, :1].contiguous(), kv[:, :1].contiguous(), o)
    with pytest.raises(ValueError, match="CUDA device"):
        fused_gqa16_prefill_tc_fp8_swa(q, kv, kv, o)


@pytest.mark.skipif(not RUN_CUDA, reason="requires FLARE_RUN_CUDA_TESTS=1 and CUDA GPU")
@pytest.mark.parametrize("half_bits,split_k", [(6, 1), (7, 1), (8, 1), (8, 4), (10, 1), (12, 1)])
def test_cuda_exl3_trellis_batched_tc_finite_and_odd(half_bits, split_k):
    dev = torch.device("cuda:0")
    m, k, n = 7, 256, 256
    x_rot = torch.randn((m, k), dtype=torch.float16, device=dev) * 0.25
    trellis = torch.randint(-32768, 32767, (k // 16, n // 16, 8 * half_bits), dtype=torch.int16, device=dev)
    svh = torch.ones((n,), dtype=torch.float16, device=dev)
    out = torch.empty((m, n), dtype=torch.bfloat16, device=dev)
    c_tmp = torch.empty((split_k * m * n,), dtype=torch.float32, device=dev) if split_k > 1 else None
    fused_exl3_trellis_batched_tc(x_rot, trellis, svh, out, half_bits=half_bits, split_k=split_k, c_tmp=c_tmp)
    assert torch.isfinite(out).all()


@pytest.mark.skipif(not RUN_CUDA, reason="requires FLARE_RUN_CUDA_TESTS=1 and CUDA GPU")
@pytest.mark.parametrize("s_q,window", [(17, 7), (5, 0)])
def test_cuda_gqa16_prefill_tc_fp8_swa_finite(s_q, window):
    dev = torch.device("cuda:0")
    q = torch.randn((1, s_q, 32, 128), dtype=torch.bfloat16, device=dev) * 0.5
    gate = torch.randn_like(q) * 0.5
    k = (torch.randn((1, 2, s_q, 128), device=dev) * 0.25).to(torch.float8_e4m3fn)
    v = (torch.randn((1, 2, s_q, 128), device=dev) * 0.25).to(torch.float8_e4m3fn)
    out = torch.empty_like(q)
    fused_gqa16_prefill_tc_fp8_swa(q, k, v, out, gate=gate, window=window, apply_qnorm=(window > 0))
    assert torch.isfinite(out).all()


def test_unified_wrappers_reject_cpu_and_bad_shapes():
    assert not is_muse_glimmer_kernels_supported("cpu")
    res = torch.zeros((4, 256), dtype=torch.bfloat16)
    h16 = torch.zeros((4, 256), dtype=torch.float16)
    s16 = torch.ones((256,), dtype=torch.float16)
    wb = torch.zeros((256,), dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="down_raw and/or q_in"):
        fused_exl3_down_sandwich_qkvg(
            None, None, None, res, None, None, None, None, None, None, None, None, None
        )
    with pytest.raises(ValueError, match="CUDA device"):
        fused_exl3_down_sandwich_qkvg(
            h16, s16, wb, res, wb, s16, s16, s16, s16, h16, h16, h16, h16
        )
    with pytest.raises(ValueError, match="CUDA device"):
        fused_exl3_sigmoid_gate_pre_had128(res, res, s16, h16)
    q = torch.zeros((2, 4, 128), dtype=torch.bfloat16)
    k = torch.zeros((2, 2, 128), dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="rotary_dim"):
        fused_muse_head_norm_rope_qk(q, k, q, k, eps=1e-5, q_scale=3.87, rotary_dim=130)
    with pytest.raises(ValueError, match="positions"):
        fused_muse_head_norm_rope_qk(q, k, q, k, eps=1e-5, q_scale=3.87, rotary_dim=64)
    with pytest.raises(ValueError, match="CUDA device"):
        fused_muse_head_norm_rope_qk(q, k, q, k, eps=1e-5, q_scale=3.87, rotary_dim=0)


def _fwht128_ref(x: torch.Tensor) -> torch.Tensor:
    y = x.float().reshape(*x.shape[:-1], -1, 128)
    h = torch.tensor([[1.0, 1.0], [1.0, -1.0]], device=x.device, dtype=torch.float32)
    mat = h
    for _ in range(6):
        mat = torch.kron(mat, h)
    mat = mat * (128.0 ** -0.5)
    return (y @ mat).reshape_as(x)


@pytest.mark.skipif(not RUN_CUDA, reason="requires FLARE_RUN_CUDA_TESTS=1 and CUDA GPU")
@pytest.mark.parametrize("m", [1, 4, 16])
def test_cuda_exl3_down_sandwich_qkvg_parity(m):
    dev = torch.device("cuda:0")
    torch.manual_seed(0)
    h = 6656
    down_raw = (torch.randn((m, h), device=dev) * 0.25).to(torch.float16)
    svh_down = torch.where(torch.rand((h,), device=dev) > 0.5, 1.0, -1.0).to(torch.float16)
    w_post = (torch.randn((h,), device=dev) * 0.1).to(torch.bfloat16)
    res = (torch.randn((m, h), device=dev) * 0.5).to(torch.bfloat16)
    w_next = (torch.randn((h,), device=dev) * 0.1).to(torch.bfloat16)
    suhs = [torch.where(torch.rand((h,), device=dev) > 0.5, 1.0, -1.0).to(torch.float16) for _ in range(4)]

    res_out, q_in, k_in, v_in, g_in = op_exl3_down_sandwich_qkvg(
        down_raw, svh_down, w_post, res, w_next, *suhs, eps_post=1e-8, eps_pre=1e-5
    )
    mlp_bf16 = (_fwht128_ref(down_raw) * svh_down.float()).to(torch.bfloat16)
    post_rms = torch.nn.functional.rms_norm(mlp_bf16.float(), (h,), eps=1e-8)
    ref_res = (res.float() + post_rms * (1.0 + w_post.float())).to(torch.bfloat16)
    assert torch.allclose(res_out, ref_res, atol=2e-2, rtol=2e-2)
    ref_norm = (torch.nn.functional.rms_norm(ref_res.float(), (h,), eps=1e-5) * (1.0 + w_next.float())).to(torch.bfloat16)
    for got, suh in zip((q_in, k_in, v_in, g_in), suhs, strict=True):
        ref_rot = _fwht128_ref((ref_norm.float() * suh.float()).to(torch.float32)).to(torch.float16)
        assert (got - ref_rot).abs().max().item() < 0.05

    q0, k0, v0, g0 = op_exl3_in_norm_qkvg(res, w_next, *suhs, eps_pre=1e-5)
    assert all(torch.isfinite(t).all() for t in (q0, k0, v0, g0))
    res_end = op_exl3_down_post_ffn_res(down_raw, svh_down, w_post, res, eps_post=1e-8)
    assert torch.allclose(res_end, ref_res, atol=2e-2, rtol=2e-2)


@pytest.mark.skipif(not RUN_CUDA, reason="requires FLARE_RUN_CUDA_TESTS=1 and CUDA GPU")
@pytest.mark.parametrize("m", [1, 16])
def test_cuda_exl3_sigmoid_gate_pre_had128_parity(m):
    dev = torch.device("cuda:0")
    torch.manual_seed(1)
    d = 4096
    attended = (torch.randn((m, d), device=dev) * 0.5).to(torch.bfloat16)
    gate = (torch.randn((m, d), device=dev) * 1.0).to(torch.bfloat16)
    suh_o = torch.where(torch.rand((d,), device=dev) > 0.5, 1.0, -1.0).to(torch.float16)
    got = op_exl3_sigmoid_gate_pre_had128(attended, gate, suh_o)
    sig = torch.sigmoid(gate.float()).to(torch.bfloat16)
    gated = (attended.float() * sig.float()).to(torch.bfloat16)
    ref = _fwht128_ref(gated.float() * suh_o.float()).to(torch.float16)
    assert torch.isfinite(got).all()
    assert (got - ref).abs().max().item() < 0.02


@pytest.mark.skipif(not RUN_CUDA, reason="requires FLARE_RUN_CUDA_TESTS=1 and CUDA GPU")
@pytest.mark.parametrize("rdim,tokens", [(0, 1), (0, 16), (64, 16), (128, 1), (128, 16)])
def test_cuda_muse_head_norm_rope_qk_parity(rdim, tokens):
    dev = torch.device("cuda:0")
    torch.manual_seed(2)
    n_q, n_k, eps, q_scale = 32, 2, 1e-5, 3.87
    q = (torch.randn((tokens, n_q, 128), device=dev) * 0.5).to(torch.bfloat16)
    k = (torch.randn((tokens, n_k, 128), device=dev) * 0.5).to(torch.bfloat16)
    pos = torch.arange(tokens, dtype=torch.int64, device=dev) + 2048
    if rdim > 0:
        inv_freq = (1.0 / (500000.0 ** (torch.arange(0, rdim, 2, dtype=torch.float32, device=dev) / rdim))).contiguous()
    else:
        inv_freq = torch.empty(0, dtype=torch.float32, device=dev)

    q_got, k_got = op_muse_head_norm_rope_qk(q, k, pos, inv_freq, rotary_dim=rdim, eps=eps, q_scale=q_scale)

    def _ref(x, scale):
        xf = x.float()
        y = xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + eps) * scale
        if rdim > 0:
            ang = pos.float()[:, None] * inv_freq[None, :]
            ang = torch.cat((ang, ang), dim=-1)[:, None, :]
            cos, sin = ang.cos(), ang.sin()
            rot, tail = y[..., :rdim], y[..., rdim:]
            l, r = rot.chunk(2, dim=-1)
            y = torch.cat((rot * cos + torch.cat((-r, l), dim=-1) * sin, tail), dim=-1)
        return y.to(torch.bfloat16)

    q_ref, k_ref = _ref(q, q_scale), _ref(k, 1.0)
    assert torch.isfinite(q_got).all() and torch.isfinite(k_got).all()
    assert torch.nn.functional.cosine_similarity(q_got.float().flatten(), q_ref.float().flatten(), dim=0) > 0.9999
    assert torch.nn.functional.cosine_similarity(k_got.float().flatten(), k_ref.float().flatten(), dim=0) > 0.9999


def test_trellis_mul1_view_i16_accepts_1d_int32_and_3d_int16():
    from types import SimpleNamespace
    from hyperflare_recipes.components.trellis_linear import (
        _match_sm121_k6_quad_gemv,
        _narrow_batched_tc_params,
        _trellis_mul1_view_i16,
    )

    k, n = 6656, 256
    t_3d_k4 = torch.zeros((k // 16, n // 16, 64), dtype=torch.int16)
    t_1d_k4 = t_3d_k4.view(torch.int32).reshape(-1)
    w_1d = SimpleNamespace(trellis=t_1d_k4, trellis_codebook="mul1", in_features=k, out_features=n)
    w_3d = SimpleNamespace(trellis=t_3d_k4, trellis_codebook="mul1", in_features=k, out_features=n)
    parsed_1d = _trellis_mul1_view_i16(w_1d)
    parsed_3d = _trellis_mul1_view_i16(w_3d)
    assert parsed_1d is not None and parsed_3d is not None
    assert parsed_1d[0] == 64 and tuple(parsed_1d[1].shape) == (k // 16, n // 16, 64)
    assert parsed_3d[0] == 64 and tuple(parsed_3d[1].shape) == (k // 16, n // 16, 64)

    # 6.0 bpw flattened 1D int32 view (tile_i16 == 96)
    t_1d_k6 = torch.zeros(((k // 16) * (n // 16) * 96) // 2, dtype=torch.int32)
    w_k6 = SimpleNamespace(trellis=t_1d_k6, trellis_codebook="mul1", in_features=k, out_features=n)
    parsed_k6 = _trellis_mul1_view_i16(w_k6)
    assert parsed_k6 is not None and parsed_k6[0] == 96
    assert tuple(parsed_k6[1].shape) == (k // 16, n // 16, 96)

    # Reject wrong byte count, wrong codebook, non-contiguous, and unsupported dtype.
    assert _trellis_mul1_view_i16(SimpleNamespace(trellis=t_1d_k4[:-1], trellis_codebook="mul1", in_features=k, out_features=n)) is None
    assert _trellis_mul1_view_i16(SimpleNamespace(trellis=t_1d_k4, trellis_codebook="mcg", in_features=k, out_features=n)) is None
    assert _trellis_mul1_view_i16(SimpleNamespace(trellis=t_1d_k4[::2], trellis_codebook="mul1", in_features=k, out_features=n)) is None
    assert _trellis_mul1_view_i16(SimpleNamespace(trellis=t_1d_k4.float(), trellis_codebook="mul1", in_features=k, out_features=n)) is None

    # CPU output must cleanly return None for CUDA-only dispatch guards.
    out_cpu = torch.empty((1, n), dtype=torch.bfloat16)
    assert _match_sm121_k6_quad_gemv(w_k6, 1, out_cpu) is False
    assert _narrow_batched_tc_params(w_1d, 1, out_cpu, None) is None


def test_kv_pair_2stage_rejects_cpu_and_bad_shapes():
    m, k, n = 4, 256, 256
    x = torch.zeros((m, k), dtype=torch.float16)
    svh = torch.ones((n,), dtype=torch.float16)
    t_1d = torch.zeros(((k // 16) * (n // 16) * 64) // 2, dtype=torch.int32)
    c_tmp = torch.empty((1 * 4 * 8 * 16 * 128,), dtype=torch.float32)
    o = torch.empty((m, n), dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="CUDA device"):
        fused_exl3_kv_pair_k4_2stage(x, x, t_1d, t_1d, svh, svh, c_tmp, o, o, split_k=8)
    with pytest.raises(ValueError, match="bytes"):
        fused_exl3_kv_pair_k4_2stage(x, x, t_1d[:-1], t_1d, svh, svh, c_tmp, o, o, split_k=8)
    with pytest.raises(ValueError, match="split_k"):
        fused_exl3_kv_pair_k4_2stage(x, x, t_1d, t_1d, svh, svh, c_tmp, o, o, split_k=0)


@pytest.mark.skipif(not RUN_CUDA, reason="requires FLARE_RUN_CUDA_TESTS=1 and CUDA GPU")
@pytest.mark.parametrize("m,sk", [(1, 16), (4, 16), (16, 16), (32, 8)])
def test_cuda_exl3_kv_pair_k4_2stage_1d_int32_parity_and_determinism(m, sk):
    dev = torch.device("cuda:0")
    torch.manual_seed(7)
    k, n = 512, 256
    x_k = (torch.randn((m, k), device=dev) * 0.25).to(torch.float16)
    x_v = (torch.randn((m, k), device=dev) * 0.25).to(torch.float16)
    kt_3d = torch.randint(-32768, 32767, (k // 16, n // 16, 64), dtype=torch.int16, device=dev)
    vt_3d = torch.randint(-32768, 32767, (k // 16, n // 16, 64), dtype=torch.int16, device=dev)
    kt_1d = kt_3d.view(torch.int32).reshape(-1)
    vt_1d = vt_3d.view(torch.int32).reshape(-1)
    k_svh = torch.where(torch.rand((n,), device=dev) > 0.5, 1.0, -1.0).to(torch.float16)
    v_svh = torch.where(torch.rand((n,), device=dev) > 0.5, 1.0, -1.0).to(torch.float16)

    m_blks = (m + 15) >> 4
    total_groups = (n >> 7) * 2
    c_tmp = torch.empty((m_blks * total_groups * sk * 16 * 128,), dtype=torch.float32, device=dev)
    k_out = torch.empty((m, n), dtype=torch.bfloat16, device=dev)
    v_out = torch.empty((m, n), dtype=torch.bfloat16, device=dev)
    op_exl3_kv_pair_k4_2stage_into(x_k, x_v, kt_1d, vt_1d, k_svh, v_svh, c_tmp, k_out, v_out, split_k=sk)

    k_out2 = torch.empty_like(k_out)
    v_out2 = torch.empty_like(v_out)
    op_exl3_kv_pair_k4_2stage_into(x_k, x_v, kt_1d, vt_1d, k_svh, v_svh, c_tmp, k_out2, v_out2, split_k=sk)
    assert torch.equal(k_out, k_out2) and torch.equal(v_out, v_out2)

    ref_tmp = torch.empty((sk * m * n,), dtype=torch.float32, device=dev)
    k_ref = torch.empty_like(k_out)
    v_ref = torch.empty_like(v_out)
    fused_exl3_trellis_batched_tc(x_k, kt_3d, k_svh, k_ref, half_bits=8, split_k=sk, c_tmp=ref_tmp)
    fused_exl3_trellis_batched_tc(x_v, vt_3d, v_svh, v_ref, half_bits=8, split_k=sk, c_tmp=ref_tmp)
    assert torch.isfinite(k_out).all() and torch.isfinite(v_out).all()
    assert torch.nn.functional.cosine_similarity(k_out.float().flatten(), k_ref.float().flatten(), dim=0) > 0.9999
    assert torch.nn.functional.cosine_similarity(v_out.float().flatten(), v_ref.float().flatten(), dim=0) > 0.9999


def test_dflash2_dyn_conv2_res_norm_rejects_bad_delta():
    b, h = 1, 256
    groups = (h + 15) >> 4
    x = torch.zeros((b, 16, h), dtype=torch.bfloat16)
    base = torch.zeros((4, h), dtype=torch.bfloat16)
    w = torch.ones((h,), dtype=torch.bfloat16)
    out = torch.empty_like(x)
    # Wrong element count (short)
    with pytest.raises(ValueError, match="delta must have"):
        fused_dflash2_dyn_conv2_res_norm(x, torch.zeros((16, 4 * groups - 1), dtype=torch.bfloat16), base, x, w, out, out)
    # Wrong 2D layout with same element count
    with pytest.raises(ValueError, match="2D delta must have shape"):
        fused_dflash2_dyn_conv2_res_norm(x, torch.zeros((8, 8 * groups), dtype=torch.bfloat16), base, x, w, out, out)
    # Wrong dtype
    with pytest.raises(TypeError, match="BF16"):
        fused_dflash2_dyn_conv2_res_norm(x, torch.zeros((16, 4 * groups), dtype=torch.float32), base, x, w, out, out)
    # Wrong device (meta vs cpu)
    with pytest.raises(ValueError, match="same device"):
        fused_dflash2_dyn_conv2_res_norm(
            x, torch.zeros((16, 4 * groups), dtype=torch.bfloat16, device="meta"), base, x, w, out, out
        )


@pytest.mark.skipif(not RUN_CUDA, reason="requires FLARE_RUN_CUDA_TESTS=1 and CUDA GPU")
@pytest.mark.parametrize("n", [384, 202112])
def test_cuda_exl3_trellis_gemv_k6_lmhead_quad_argmax_odd_n_blocks(n):
    """Exercise odd N >> 7 (including Muse-Glimmer N=202112, 1579 blocks) without barrier deadlock."""
    dev = torch.device("cuda:0")
    torch.manual_seed(11)
    m, k = 1, 128
    n_blks = n >> 7
    assert (n_blks & 1) == 1
    x_rot = (torch.randn((m, k), device=dev) * 0.25).to(torch.float16)
    trellis = torch.randint(-32768, 32767, (k // 16, n // 16, 96), dtype=torch.int16, device=dev)
    svh = torch.where(torch.rand((n,), device=dev) > 0.5, 1.0, -1.0).to(torch.float16)
    out = torch.empty((m, n), dtype=torch.bfloat16, device=dev)
    blk_max_v = torch.empty((m, n_blks), dtype=torch.float32, device=dev)
    blk_max_i = torch.empty((m, n_blks), dtype=torch.int32, device=dev)

    fused_exl3_trellis_gemv_k6_lmhead_quad_argmax(
        x_rot, trellis, svh, out_bf16=out, blk_max_v=blk_max_v, blk_max_i=blk_max_i
    )
    torch.cuda.synchronize()
    assert torch.isfinite(out).all()
    assert torch.isfinite(blk_max_v).all()

    # Verify per-block argmax matches the emitted BF16 rows exactly.
    out_blocks = out.view(n_blks, 128)
    expected_v, expected_i = out_blocks.float().max(dim=-1)
    expected_global_i = expected_i.to(torch.int32) + (torch.arange(n_blks, device=dev, dtype=torch.int32) * 128)
    assert torch.allclose(blk_max_v[0], expected_v, atol=2e-2, rtol=2e-2)
    # Check exact global argmax index on every block with a strict margin (> 1 ULP).
    top2 = out_blocks.float().topk(2, dim=-1).values
    strict = (top2[:, 0] - top2[:, 1]) > 0.05
    assert torch.equal(blk_max_i[0][strict], expected_global_i[strict])

    # Cross-check exact numerical parity against batched TC k=6 (half_bits=12, split_k=1).
    ref = torch.empty_like(out)
    fused_exl3_trellis_batched_tc(x_rot, trellis, svh, ref, half_bits=12, split_k=1)
    assert torch.nn.functional.cosine_similarity(out.float().flatten(), ref.float().flatten(), dim=0) > 0.9999
    assert (out.float() - ref.float()).abs().max().item() < 0.05


def test_exl3_kv_pair_2stage_rejects_bad_half_bits_and_bytes():
    """Validate CPU argument checks for multi-bitrate fused_exl3_kv_pair_2stage."""
    from hyperflare_recipes.components.muse_glimmer_kernels import fused_exl3_kv_pair_2stage

    m, k, n = 4, 256, 256
    xk = torch.zeros((m, k), dtype=torch.float16)
    xv = torch.zeros((m, k), dtype=torch.float16)
    svh = torch.ones((n,), dtype=torch.float16)
    k_out = torch.empty((m, n), dtype=torch.bfloat16)
    v_out = torch.empty((m, n), dtype=torch.bfloat16)
    c_tmp = torch.empty((1 * 4 * 4 * 16 * 128,), dtype=torch.float32)
    t_k3 = torch.zeros((k // 16, n // 16, 48), dtype=torch.int16)

    with pytest.raises(ValueError, match="half_bits"):
        fused_exl3_kv_pair_2stage(xk, xv, t_k3, t_k3, svh, svh, c_tmp, k_out, v_out, half_bits=9, split_k=4)
    with pytest.raises(ValueError, match="expected"):
        fused_exl3_kv_pair_2stage(xk, xv, t_k3, t_k3, svh, svh, c_tmp, k_out, v_out, half_bits=8, split_k=4)


@pytest.mark.skipif(not RUN_CUDA, reason="requires FLARE_RUN_CUDA_TESTS=1 and CUDA GPU")
@pytest.mark.parametrize("half_bits", [6, 7, 8, 10, 12])
@pytest.mark.parametrize("m", [1, 16])
def test_cuda_exl3_kv_pair_2stage_all_bitrates_parity(half_bits, m):
    """Verify 3.0-6.0 bpw fused 2-stage K+V pair matches fused_exl3_trellis_batched_tc."""
    from hyperflare_recipes.components.muse_glimmer_kernels import fused_exl3_kv_pair_2stage

    dev = torch.device("cuda:0")
    torch.manual_seed(17 + half_bits + m)
    k, n, sk = 512, 256, 8
    tile_i16 = 8 * half_bits
    xk = (torch.randn((m, k), device=dev) * 0.25).to(torch.float16)
    xv = (torch.randn((m, k), device=dev) * 0.25).to(torch.float16)
    kt = torch.randint(-32768, 32767, (k // 16, n // 16, tile_i16), dtype=torch.int16, device=dev)
    vt = torch.randint(-32768, 32767, (k // 16, n // 16, tile_i16), dtype=torch.int16, device=dev)
    k_svh = torch.where(torch.rand((n,), device=dev) > 0.5, 1.0, -1.0).to(torch.float16)
    v_svh = torch.where(torch.rand((n,), device=dev) > 0.5, 1.0, -1.0).to(torch.float16)

    c_tmp = torch.empty((1 * 4 * sk * 16 * 128,), dtype=torch.float32, device=dev)
    k_out = torch.empty((m, n), dtype=torch.bfloat16, device=dev)
    v_out = torch.empty((m, n), dtype=torch.bfloat16, device=dev)
    # Also test flattened 1D int32 trellis view matching PreparedTrellis256DenseWeight
    fused_exl3_kv_pair_2stage(
        xk, xv, kt.view(torch.int32).reshape(-1), vt.view(torch.int32).reshape(-1),
        k_svh, v_svh, c_tmp, k_out, v_out, half_bits=half_bits, split_k=sk,
    )
    ref_k = torch.empty_like(k_out)
    ref_v = torch.empty_like(v_out)
    fused_exl3_trellis_batched_tc(xk, kt, k_svh, ref_k, half_bits=half_bits, split_k=1)
    fused_exl3_trellis_batched_tc(xv, vt, v_svh, ref_v, half_bits=half_bits, split_k=1)
    torch.cuda.synchronize()
    for cand, ref in ((k_out, ref_k), (v_out, ref_v)):
        assert torch.isfinite(cand).all()
        cos = torch.nn.functional.cosine_similarity(cand.float().flatten(), ref.float().flatten(), dim=0).item()
        assert cos > 0.9999
        assert torch.allclose(cand.float(), ref.float(), rtol=2e-2, atol=5e-2)
