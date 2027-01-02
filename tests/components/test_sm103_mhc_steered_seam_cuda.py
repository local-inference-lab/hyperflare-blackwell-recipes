# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""SM103 CUDA parity and torch.compile tests for fused steered shifted-mHC seams."""

from __future__ import annotations

import os
from types import SimpleNamespace

import pytest
import torch

from b12x.preparation.types import _Prepared
from hyperflare_recipes.components.sm103 import is_sm103
from hyperflare_recipes.components.sm103_mhc_overlap import (
    MHCSeamQuery,
    PreparedMHCSeam,
    _f8_128x4_scale_int32_numel,
    _get_mhc_aux_scratch,
    _mhc_aux_join,
    _mhc_seam_and_aux,
    _mhc_seam_steered_and_aux,
    mhc_seam_plan,
)
from hyperflare_recipes.components.sm103_swizzle_kernel import prepare as prepare_swizzle
from hyperflare_recipes.components.steering import project_subspace_steering

pytestmark = pytest.mark.skipif(
    not (
        os.environ.get("FLARE_RUN_CUDA_TESTS") == "1"
        and torch.cuda.is_available()
        and is_sm103(torch.device("cuda:0"))
    ),
    reason="requires FLARE_RUN_CUDA_TESTS=1 on SM103 GPU",
)

HIDDEN = 5120


def _make_orthonormal(rank: int, device: torch.device) -> torch.Tensor:
    q, _ = torch.linalg.qr(torch.randn((HIDDEN, rank), dtype=torch.float32, device=device))
    return q.t().contiguous()


def _dequant_mode1(yf: torch.Tensor, sf: torch.Tensor) -> torch.Tensor:
    rows = yf.shape[0]
    exp_u8 = sf.view(torch.uint8).view(rows, HIDDEN // 32).to(torch.int32)
    scale = (exp_u8 << 23).view(torch.float32)
    return (yf.float().view(rows, HIDDEN // 32, 32) * scale.unsqueeze(-1)).view(rows, HIDDEN)


def _dequant_mode0(yf: torch.Tensor, sf: torch.Tensor) -> torch.Tensor:
    rows = yf.shape[0]
    k_tiles = HIDDEN // 128
    m_idx = torch.arange(rows, device=yf.device)
    kt = torch.arange(k_tiles, device=yf.device)
    off = (
        ((m_idx // 128)[:, None] * k_tiles + kt[None, :]) * 128
        + (m_idx % 32)[:, None] * 4
        + ((m_idx % 128) // 32)[:, None]
    )
    return _dequant_mode1(yf, sf[off])


@pytest.mark.parametrize("rows", [1, 8, 64, 128])
@pytest.mark.parametrize("mode,shared_block_m", [(0, 0), (1, 0), (1, 64)])
@pytest.mark.parametrize("rank", [1, 2, 3])
@pytest.mark.parametrize("scale_kind", ["zero", "one", "mixed"])
@pytest.mark.parametrize("strength_kind", ["vec", "scalar"])
@pytest.mark.parametrize("oblique", [False, True])
def test_sm103_mhc_seam_steered_pdl_parity(
    rows: int,
    mode: int,
    shared_block_m: int,
    rank: int,
    scale_kind: str,
    strength_kind: str,
    oblique: bool,
):
    device = torch.device("cuda:0")
    lib = prepare_swizzle()
    torch.manual_seed(1000 + rows * 17 + mode * 5 + rank)

    x = torch.randn((rows, HIDDEN), dtype=torch.bfloat16, device=device) * 0.5
    res = torch.randn((rows, 4, HIDDEN), dtype=torch.bfloat16, device=device) * 0.5
    prev_pre = torch.rand((rows, 4), dtype=torch.float32, device=device)
    post_mix = torch.rand((rows, 4), dtype=torch.float32, device=device)
    comb = torch.rand((rows, 4, 4), dtype=torch.float32, device=device) * 0.25
    w_norm = (torch.randn((HIDDEN,), dtype=torch.bfloat16, device=device) * 0.1 + 1.0).contiguous()

    basis = _make_orthonormal(rank, device)
    read_basis = _make_orthonormal(rank, device) if oblique else basis
    if strength_kind == "vec":
        st_tensor = torch.linspace(0.6, 1.4, rank, dtype=torch.float32, device=device)
        st_scalar = 0.0
        st_ref: float | torch.Tensor = st_tensor
    else:
        st_tensor = None
        st_scalar = 1.25
        st_ref = 1.25

    if scale_kind == "zero":
        token_scale = torch.zeros((rows, 1), dtype=torch.float32, device=device)
    elif scale_kind == "one":
        token_scale = torch.ones((rows, 1), dtype=torch.float32, device=device)
    else:
        token_scale = torch.tensor([(i % 3) * 0.5 for i in range(rows)], dtype=torch.float32, device=device).unsqueeze(1)

    x_ref = project_subspace_steering(
        x, basis, st_ref, token_scale,
        read_input=x if oblique else None,
        read_basis=read_basis if oblique else None,
        inplace=False,
    )
    yb_ref = torch.zeros((rows, HIDDEN), dtype=torch.bfloat16, device=device)
    yf_ref = torch.zeros((rows, HIDDEN), dtype=torch.float8_e4m3fn, device=device)
    if mode == 0:
        sf_ref = torch.zeros((_f8_128x4_scale_int32_numel(rows, HIDDEN),), dtype=torch.int32, device=device)
        sh_ref = None
    else:
        sf_ref = torch.zeros((rows, HIDDEN // 128), dtype=torch.int32, device=device)
        if shared_block_m > 0:
            aligned_sbm = ((shared_block_m + 127) // 128) * 128
            blocks = (rows + shared_block_m - 1) // shared_block_m
            sh_ref = torch.zeros((blocks * aligned_sbm, HIDDEN // 128), dtype=torch.int32, device=device)
        else:
            sh_ref = None

    lib.launch_mhc_seam_1pass_pdl(
        x_ref, res, prev_pre, post_mix, comb, w_norm,
        yb_ref, yf_ref, sf_ref, sh_ref,
        1e-6, 1.0, 1.0, mode, shared_block_m,
    )

    x_fused = torch.zeros_like(x)
    yb_fused = torch.zeros_like(yb_ref)
    yf_fused = torch.zeros_like(yf_ref)
    sf_fused = torch.zeros_like(sf_ref)
    sh_fused = torch.zeros_like(sh_ref) if sh_ref is not None else None
    lib.launch_mhc_seam_steered_pdl(
        x, res, prev_pre, post_mix, comb, w_norm,
        basis, read_basis, st_tensor, st_scalar, token_scale,
        x_fused, yb_fused, yf_fused, sf_fused, sh_fused,
        1e-6, 1.0, 1.0, mode, shared_block_m,
    )
    torch.cuda.synchronize()

    if scale_kind == "zero":
        assert torch.equal(x_fused.view(torch.uint16), x.view(torch.uint16))
        assert torch.equal(yb_fused.view(torch.uint16), yb_ref.view(torch.uint16))
        assert torch.equal(yf_fused.view(torch.uint8), yf_ref.view(torch.uint8))
        assert torch.equal(sf_fused, sf_ref)
        if sh_ref is not None:
            assert torch.equal(sh_fused, sh_ref)
    else:
        assert (x_fused.float() - x_ref.float()).abs().max().item() <= 0.02
        assert (yb_fused.float() - yb_ref.float()).abs().max().item() <= 0.05
        dq_ref = _dequant_mode0(yf_ref, sf_ref) if mode == 0 else _dequant_mode1(yf_ref, sf_ref)
        dq_fused = _dequant_mode0(yf_fused, sf_fused) if mode == 0 else _dequant_mode1(yf_fused, sf_fused)
        assert (dq_fused - dq_ref).abs().max().item() <= 0.25


def test_sm103_mhc_seam_steered_aux_compile_and_graph_replay():
    device = torch.device("cuda:0")
    torch.manual_seed(7)
    rows = 8

    aux_stream = torch.cuda.Stream(device=device, priority=-1)
    aux_handle = aux_stream.cuda_stream
    _get_mhc_aux_scratch(device, aux_handle)

    query = MHCSeamQuery(rows, HIDDEN, mode=0, shared_block_m=0)
    plan = mhc_seam_plan(query, device)
    object.__setattr__(
        plan,
        "_prepared",
        _Prepared(
            selection=None,
            state=PreparedMHCSeam(query, 16, device),
            device=SimpleNamespace(ordinal=0),
            programs=(),
            retained=(),
            owners=(),
            closers=(),
        ),
    )

    x = torch.randn((rows, HIDDEN), dtype=torch.bfloat16, device=device) * 0.5
    res = torch.randn((rows, 4, HIDDEN), dtype=torch.bfloat16, device=device) * 0.5
    prev_pre = torch.rand((rows, 4, 1), dtype=torch.float32, device=device)
    post_mix = torch.rand((rows, 4, 1), dtype=torch.float32, device=device)
    comb = torch.rand((rows, 4, 4), dtype=torch.float32, device=device) * 0.25
    fn = torch.randn((24, 4 * HIDDEN), dtype=torch.float32, device=device) * 0.02
    mix_scales = torch.tensor([0.1, 0.1, 0.1], dtype=torch.float32, device=device)
    mix_bases = torch.zeros((24,), dtype=torch.float32, device=device)
    w_norm = (torch.randn((HIDDEN,), dtype=torch.bfloat16, device=device) * 0.1 + 1.0).contiguous()
    basis = _make_orthonormal(3, device)
    read_basis = _make_orthonormal(3, device)
    strength = torch.tensor([1.4, 1.0, 0.8], dtype=torch.float32, device=device)
    token_scale = torch.tensor(
        [[0.0], [1.0], [0.5], [1.0], [0.0], [0.25], [1.0], [0.75]],
        dtype=torch.float32,
        device=device,
    )

    def run_unfused(x_in: torch.Tensor, ts: torch.Tensor):
        x_st = project_subspace_steering(x_in, basis, strength, ts, read_input=x_in, read_basis=read_basis, inplace=False)
        yb = torch.empty((rows, HIDDEN), dtype=torch.bfloat16, device=device)
        yf = torch.empty((rows, HIDDEN), dtype=torch.float8_e4m3fn, device=device)
        ysf = torch.empty((_f8_128x4_scale_int32_numel(rows, HIDDEN),), dtype=torch.int32, device=device)
        nres = torch.empty_like(res)
        nprev = torch.empty_like(prev_pre)
        npost = torch.empty_like(post_mix)
        ncomb = torch.empty_like(comb)
        ydum = torch.empty_like(yb)
        _mhc_seam_and_aux(
            x_st, res, prev_pre, post_mix, comb,
            fn, mix_scales, mix_bases, 4, 1e-6, 1e-6, 2.0, 1e-6, 5,
            w_norm, 1e-6, 1.0,
            yb, yf, ysf, None,
            nres, nprev, npost, ncomb, ydum,
            aux_handle, plan.handle,
        )
        _mhc_aux_join(yb, x_st, res, prev_pre, post_mix, comb, nres, nprev, npost, ncomb, ydum, aux_handle)
        return yb, yf, ysf, nres, nprev, npost, ncomb

    def run_fused(x_in: torch.Tensor, ts: torch.Tensor):
        x_st = torch.empty((rows, HIDDEN), dtype=torch.bfloat16, device=device)
        yb = torch.empty((rows, HIDDEN), dtype=torch.bfloat16, device=device)
        yf = torch.empty((rows, HIDDEN), dtype=torch.float8_e4m3fn, device=device)
        ysf = torch.empty((_f8_128x4_scale_int32_numel(rows, HIDDEN),), dtype=torch.int32, device=device)
        nres = torch.empty_like(res)
        nprev = torch.empty_like(prev_pre)
        npost = torch.empty_like(post_mix)
        ncomb = torch.empty_like(comb)
        ydum = torch.empty_like(yb)
        _mhc_seam_steered_and_aux(
            x_in, res, prev_pre, post_mix, comb,
            fn, mix_scales, mix_bases, 4, 1e-6, 1e-6, 2.0, 1e-6, 5,
            w_norm, 1e-6, 1.0,
            basis, read_basis, strength, 0.0, ts,
            x_st, yb, yf, ysf, None,
            nres, nprev, npost, ncomb, ydum,
            aux_handle, plan.handle,
        )
        _mhc_aux_join(yb, x_st, res, prev_pre, post_mix, comb, nres, nprev, npost, ncomb, ydum, aux_handle)
        return yb, yf, ysf, nres, nprev, npost, ncomb

    compiled_fused = torch.compile(run_fused, fullgraph=True)
    ref_out = run_unfused(x, token_scale)
    fused_out = compiled_fused(x, token_scale)
    torch.cuda.synchronize()

    for r, f in zip(ref_out, fused_out):
        if r.dtype == torch.int32:
            assert torch.equal(r, f)
        else:
            assert (r.float() - f.float()).abs().max().item() <= 0.05

    # Exact bit parity on both inactive rows (0 and 4) across main and aux outputs.
    for inactive_row in (0, 4):
        assert torch.equal(ref_out[0][inactive_row].view(torch.uint16), fused_out[0][inactive_row].view(torch.uint16))
        assert torch.equal(ref_out[3][inactive_row].view(torch.uint16), fused_out[3][inactive_row].view(torch.uint16))
        assert torch.equal(ref_out[4][inactive_row], fused_out[4][inactive_row])
        assert torch.equal(ref_out[5][inactive_row], fused_out[5][inactive_row])
        assert torch.equal(ref_out[6][inactive_row], fused_out[6][inactive_row])

    # CUDA graph capture and dynamic token_scale mutation replay.
    lib = prepare_swizzle()
    ts_buf = torch.ones((rows, 1), dtype=torch.float32, device=device)
    xs = torch.empty_like(x)
    yb = torch.empty_like(x)
    yf = torch.empty((rows, HIDDEN), dtype=torch.float8_e4m3fn, device=device)
    ysf = torch.empty((_f8_128x4_scale_int32_numel(rows, HIDDEN),), dtype=torch.int32, device=device)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        lib.launch_mhc_seam_steered_pdl(
            x, res, prev_pre, post_mix, comb, w_norm,
            basis, read_basis, strength, 0.0, ts_buf,
            xs, yb, yf, ysf, None, 1e-6, 1.0, 1.0, 0, 0,
        )
    for val in (0.0, 1.0, 0.5):
        ts_buf.fill_(val)
        graph.replay()
        torch.cuda.synchronize()
        x_ref = project_subspace_steering(x, basis, strength, ts_buf, read_input=x, read_basis=read_basis, inplace=False)
        if val == 0.0:
            assert torch.equal(xs.view(torch.uint16), x.view(torch.uint16))
        else:
            assert (xs.float() - x_ref.float()).abs().max().item() <= 0.02

    # All-zero vector strength preserves signed zero bits on active-scale rows.
    zero_vec = torch.zeros((3,), dtype=torch.float32, device=device)
    x_neg0 = torch.full((rows, HIDDEN), -0.0, dtype=torch.bfloat16, device=device)
    xs_neg0 = torch.empty_like(x_neg0)
    ts_one = torch.ones((rows, 1), dtype=torch.float32, device=device)
    lib.launch_mhc_seam_steered_pdl(
        x_neg0, res, prev_pre, post_mix, comb, w_norm,
        basis, read_basis, zero_vec, 0.0, ts_one,
        xs_neg0, yb, yf, ysf, None, 1e-6, 1.0, 1.0, 0, 0,
    )
    torch.cuda.synchronize()
    assert torch.equal(xs_neg0.view(torch.uint16), x_neg0.view(torch.uint16))

    # Undersized y_shared_sf row count fails closed.
    sf_m1 = torch.empty((rows, HIDDEN // 128), dtype=torch.int32, device=device)
    small_shared_sf = torch.empty((64, HIDDEN // 128), dtype=torch.int32, device=device)
    with pytest.raises(RuntimeError, match="y_shared_sf"):
        lib.launch_mhc_seam_steered_pdl(
            x, res, prev_pre, post_mix, comb, w_norm,
            basis, read_basis, strength, 0.0, ts_one,
            xs, yb, yf, sf_m1, small_shared_sf, 1e-6, 1.0, 1.0, 1, 64,
        )
