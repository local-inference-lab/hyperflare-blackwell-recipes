# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Offline SM120 PTX and CUDA parity/CUDAGraph tests for Ergo residual norm streaming loads."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import pytest
import torch
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource, compile as triton_compile

from hyperflare_recipes.components import ergo_residual_norm as ergo_rn
from hyperflare_recipes.recipes.ergo import residual as ergo_res

_CUDA_SKIP = pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1" or not torch.cuda.is_available(),
    reason="requires FLARE_RUN_CUDA_TESTS=1 and a CUDA GPU",
)


def _reference_rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.float()
    rstd = torch.rsqrt((xf * xf).mean(dim=-1, keepdim=True) + eps)
    return xf * rstd * weight.float()


def _reference_mxfp8(next_bf16: torch.Tensor, shared_block_m: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    rows, hidden = next_bf16.shape
    num_k_blocks = hidden // 128
    grouped = next_bf16.float().view(rows, num_k_blocks, 4, 32)
    amax = grouped.abs().amax(dim=-1).clamp_min(1.0e-4)
    scale = amax / 448.0
    scale_bits = scale.view(torch.int32).to(torch.int64) & 0xFFFFFFFF
    scale_exp = ((scale_bits >> 23) & 0xFF) + ((scale_bits & 0x7FFFFF) != 0).to(torch.int64)
    scale_exp = scale_exp.clamp(1, 254)
    quant_scale = (scale_exp << 23).to(torch.int32).view(torch.float32)
    fp8 = (grouped * (1.0 / quant_scale).unsqueeze(-1)).reshape(rows, hidden).to(torch.float8_e4m3fn)
    shifts = torch.arange(4, device=next_bf16.device, dtype=torch.int64) * 8
    packed_sf = (scale_exp << shifts).sum(dim=-1).to(torch.int32)

    aligned_block_m = ((shared_block_m + 127) // 128) * 128
    num_m_blocks = (rows + shared_block_m - 1) // shared_block_m
    shared_sf = torch.zeros((num_m_blocks * aligned_block_m, num_k_blocks), dtype=torch.int32, device=next_bf16.device)
    for r in range(rows):
        m_block_id = r // shared_block_m
        m_in_block = r % shared_block_m
        transposed_m = (m_in_block // 128) * 128 + (m_in_block % 32) * 4 + (m_in_block % 128) // 32
        shared_sf[m_block_id * aligned_block_m + transposed_m] = packed_sf[r]
    return fp8, packed_sf, shared_sf


def _ptx_counts(ptx: str) -> dict[str, int]:
    lines = ptx.splitlines()
    ld_ef = sum(1 for ln in lines if "ld.global" in ln and "evict_first" in ln)
    ld_cached = sum(1 for ln in lines if "ld.global" in ln and "evict_first" not in ln)
    st_ef = sum(1 for ln in lines if "st.global" in ln and "evict_first" in ln)
    ld_vec = sum(1 for ln in lines if "ld.global" in ln and (".v4.b32" in ln or ".v8.b32" in ln))
    st_vec = sum(1 for ln in lines if "st.global" in ln and (".v4.b32" in ln or ".v8.b32" in ln))
    return {
        "ld_ef": ld_ef,
        "ld_cached": ld_cached,
        "st_ef": st_ef,
        "ld_vec": ld_vec,
        "st_vec": st_vec,
    }


def _sm120_compile_specs() -> list[tuple[str, object, dict[str, str], dict[str, object]]]:
    rn_sig = {
        "branch_ptr": "*bf16",
        "shared_ptr": "*bf16",
        "shared_scale_ptr": "*fp32",
        "post_weight_ptr": "*fp32",
        "branch_coef_ptr": "*fp32",
        "residual_coef_ptr": "*fp32",
        "residual_ptr": "*fp32",
        "next_weight_ptr": "*fp32",
        "residual_out_ptr": "*fp32",
        "next_input_ptr": "*bf16",
        "branch_stride": "i64",
        "shared_stride": "i64",
        "residual_stride": "i64",
        "residual_out_stride": "i64",
        "next_input_stride": "i64",
    }
    init_sig = {
        "source_ptr": "*fp32",
        "weight_ptr": "*fp32",
        "output_ptr": "*bf16",
    }
    boundary_sig = {
        "branch_ptr": "*bf16",
        "shared_ptr": "*bf16",
        "shared_scale_ptr": "*fp32",
        "post_weight_ptr": "*fp32",
        "branch_coef_ptr": "*fp32",
        "residual_coef_ptr": "*fp32",
        "residual_ptr": "*fp32",
        "next_weight_ptr": "*fp32",
        "residual_out_ptr": "*fp32",
        "next_input_ptr": "*bf16",
    }
    return [
        (
            "ergo_residual_norm_no_shared",
            ergo_rn._ergo_residual_norm_kernel,
            rn_sig,
            {"hidden_size": 8192, "eps": 1e-12, "HAS_SHARED": False, "BLOCK": 8192},
        ),
        (
            "ergo_residual_norm_shared",
            ergo_rn._ergo_residual_norm_kernel,
            rn_sig,
            {"hidden_size": 8192, "eps": 1e-12, "HAS_SHARED": True, "BLOCK": 8192},
        ),
        (
            "ergo_initial_rms_norm",
            ergo_res._initial_rms_norm_kernel,
            init_sig,
            {"HIDDEN": 8192, "EPS": 1e-12, "BLOCK": 8192},
        ),
        (
            "ergo_residual_boundary_no_shared",
            ergo_res._residual_boundary_kernel,
            boundary_sig,
            {"HIDDEN": 8192, "EPS": 1e-12, "HAS_SHARED": False, "BLOCK": 8192},
        ),
        (
            "ergo_residual_boundary_shared",
            ergo_res._residual_boundary_kernel,
            boundary_sig,
            {"HIDDEN": 8192, "EPS": 1e-12, "HAS_SHARED": True, "BLOCK": 8192},
        ),
    ]


def _div16_attrs(sig: dict[str, str]) -> dict[tuple[int], list[list[object]]]:
    return {
        (i,): [["tt.divisibility", 16]]
        for i, (k, v) in enumerate(sig.items())
        if v.startswith("*") or k.endswith("stride") or k.endswith("stride_m")
    }


def test_ergo_residual_kernels_sm120_ptx_evict_first_dead_inputs_only():
    if os.environ.get("TRITON_INTERPRET") == "1":
        pytest.skip("SM120 PTX compilation check requires Triton JIT compiler")

    target = GPUTarget("cuda", 120, 32)
    counts_by_name: dict[str, dict[str, int]] = {}
    for label, fn, sig, consts in _sm120_compile_specs():
        compiled = triton_compile(
            ASTSource(fn=fn, signature=sig, constexprs=consts, attrs=_div16_attrs(sig)),
            target=target,
            options={"num_warps": 16, "enable_fp_fusion": False},
        )
        counts = _ptx_counts(compiled.asm["ptx"])
        counts_by_name[label] = counts
        assert counts["ld_ef"] >= 1, f"{label} missing evict_first global loads: {counts}"
        assert counts["ld_cached"] >= 1, f"{label} lost cached 1D weight/coeff loads: {counts}"
        assert counts["st_ef"] == 0, f"{label} must keep live outputs cached (st_ef=0): {counts}"
        assert counts["ld_vec"] >= 1 and counts["st_vec"] >= 1, f"{label} lost vectorized loads/stores: {counts}"

    assert (
        counts_by_name["ergo_residual_norm_shared"]["ld_ef"]
        == 2 * counts_by_name["ergo_residual_norm_no_shared"]["ld_ef"]
    )
    assert (
        counts_by_name["ergo_residual_boundary_shared"]["ld_ef"]
        == 2 * counts_by_name["ergo_residual_boundary_no_shared"]["ld_ef"]
    )


@_CUDA_SKIP
@pytest.mark.parametrize("has_shared", [False, True])
@pytest.mark.parametrize("in_place", [False, True])
def test_ergo_residual_norm_bf16_cuda_parity_and_cudagraph(has_shared: bool, in_place: bool):
    rows, hidden, eps = 37, 1024, 1e-12
    torch.manual_seed(100 + int(has_shared) * 10 + int(in_place))
    branch = torch.randn((rows, hidden), dtype=torch.bfloat16, device="cuda")
    residual_init = torch.randn((rows, hidden), dtype=torch.float32, device="cuda")
    post_w = 1.0 + 0.1 * torch.randn((hidden,), dtype=torch.float32, device="cuda")
    next_w = 1.0 + 0.1 * torch.randn((hidden,), dtype=torch.float32, device="cuda")
    b_coef, r_coef = ergo_rn.precompute_residual_coefficients(
        torch.randn((hidden,), dtype=torch.float32, device="cuda") * 2.0
    )
    shared = torch.randn((rows, hidden), dtype=torch.bfloat16, device="cuda") if has_shared else None
    shared_w = (1.0 + 0.1 * torch.randn((hidden,), dtype=torch.float32, device="cuda")) if has_shared else None

    eff_branch = branch
    if has_shared:
        shared_normed = _reference_rms_norm(shared, shared_w, eps).to(torch.bfloat16)
        eff_branch = (branch.float() + shared_normed.float()).to(torch.bfloat16)
    exp_res = b_coef * _reference_rms_norm(eff_branch, post_w, eps) + r_coef * residual_init
    exp_next = _reference_rms_norm(exp_res, next_w, eps).to(torch.bfloat16)

    residual_buf = residual_init.clone()
    res_out = residual_buf if in_place else torch.full_like(residual_init, float("nan"))
    next_out = torch.full_like(branch, float("nan"))

    got_res, got_next = ergo_rn.ergo_residual_norm(
        branch,
        residual_buf,
        post_weight=post_w,
        branch_coef=b_coef,
        residual_coef=r_coef,
        next_weight=next_w,
        eps=eps,
        shared=shared,
        shared_scale=shared_w,
        residual_out=res_out,
        next_input=next_out,
    )
    assert got_res.data_ptr() == res_out.data_ptr()
    assert got_next.data_ptr() == next_out.data_ptr()
    torch.testing.assert_close(got_res, exp_res, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(got_next, exp_next, rtol=1e-2, atol=1e-2)

    # CUDAGraph capture + poisoned-output replay on a dedicated capture stream.
    cap_stream = torch.cuda.Stream()
    torch.cuda.synchronize()
    with torch.cuda.stream(cap_stream):
        residual_buf.copy_(residual_init)
        ergo_rn.ergo_residual_norm(
            branch,
            residual_buf,
            post_weight=post_w,
            branch_coef=b_coef,
            residual_coef=r_coef,
            next_weight=next_w,
            eps=eps,
            shared=shared,
            shared_scale=shared_w,
            residual_out=res_out,
            next_input=next_out,
        )
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=cap_stream):
            ergo_rn.ergo_residual_norm(
                branch,
                residual_buf,
                post_weight=post_w,
                branch_coef=b_coef,
                residual_coef=r_coef,
                next_weight=next_w,
                eps=eps,
                shared=shared,
                shared_scale=shared_w,
                residual_out=res_out,
                next_input=next_out,
            )
    cap_stream.synchronize()

    residual_buf.copy_(residual_init)
    if not in_place:
        res_out.fill_(float("nan"))
    next_out.fill_(float("nan"))
    g.replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(res_out, exp_res, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(next_out, exp_next, rtol=1e-2, atol=1e-2)


@_CUDA_SKIP
@pytest.mark.parametrize("has_shared", [False, True])
@pytest.mark.parametrize("write_shared_sf", [False, True])
def test_ergo_residual_norm_mxfp8_cuda_parity_and_cudagraph(has_shared: bool, write_shared_sf: bool):
    rows, hidden, eps, shared_block_m = 29, 1024, 1e-12, 16
    torch.manual_seed(200 + int(has_shared) * 10 + int(write_shared_sf))
    branch = torch.randn((rows, hidden), dtype=torch.bfloat16, device="cuda")
    residual_init = torch.randn((rows, hidden), dtype=torch.float32, device="cuda")
    post_w = 1.0 + 0.1 * torch.randn((hidden,), dtype=torch.float32, device="cuda")
    next_w = 1.0 + 0.1 * torch.randn((hidden,), dtype=torch.float32, device="cuda")
    b_coef, r_coef = ergo_rn.precompute_residual_coefficients(
        torch.randn((hidden,), dtype=torch.float32, device="cuda") * 2.0
    )
    shared = torch.randn((rows, hidden), dtype=torch.bfloat16, device="cuda") if has_shared else None
    shared_w = (1.0 + 0.1 * torch.randn((hidden,), dtype=torch.float32, device="cuda")) if has_shared else None

    eff_branch = branch
    if has_shared:
        shared_normed = _reference_rms_norm(shared, shared_w, eps).to(torch.bfloat16)
        eff_branch = (branch.float() + shared_normed.float()).to(torch.bfloat16)
    exp_res = b_coef * _reference_rms_norm(eff_branch, post_w, eps) + r_coef * residual_init
    exp_next = _reference_rms_norm(exp_res, next_w, eps).to(torch.bfloat16)

    residual_buf = residual_init.clone()
    next_out = torch.full_like(branch, float("nan"))
    x_fp8 = torch.empty((rows, hidden), dtype=torch.float8_e4m3fn, device="cuda")
    x_sf = torch.full((rows, hidden // 128), -1, dtype=torch.int32, device="cuda")
    aligned_block_m = ((shared_block_m + 127) // 128) * 128
    num_m_blocks = (rows + shared_block_m - 1) // shared_block_m
    shared_sf = (
        torch.zeros((num_m_blocks * aligned_block_m, hidden // 128), dtype=torch.int32, device="cuda")
        if write_shared_sf
        else None
    )

    cap_stream = torch.cuda.Stream()
    torch.cuda.synchronize()
    with torch.cuda.stream(cap_stream):
        residual_buf.copy_(residual_init)
        ergo_rn.ergo_residual_norm(
            branch,
            residual_buf,
            post_weight=post_w,
            branch_coef=b_coef,
            residual_coef=r_coef,
            next_weight=next_w,
            eps=eps,
            shared=shared,
            shared_scale=shared_w,
            residual_out=residual_buf,
            next_input=next_out,
            x_fp8=x_fp8,
            x_sf=x_sf,
            shared_sf=shared_sf,
            shared_block_m=shared_block_m,
        )
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=cap_stream):
            ergo_rn.ergo_residual_norm(
                branch,
                residual_buf,
                post_weight=post_w,
                branch_coef=b_coef,
                residual_coef=r_coef,
                next_weight=next_w,
                eps=eps,
                shared=shared,
                shared_scale=shared_w,
                residual_out=residual_buf,
                next_input=next_out,
                x_fp8=x_fp8,
                x_sf=x_sf,
                shared_sf=shared_sf,
                shared_block_m=shared_block_m,
            )
    cap_stream.synchronize()

    residual_buf.copy_(residual_init)
    next_out.fill_(float("nan"))
    x_fp8.zero_()
    x_sf.fill_(-1)
    if shared_sf is not None:
        shared_sf.zero_()
    g.replay()
    torch.cuda.synchronize()

    torch.testing.assert_close(residual_buf, exp_res, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(next_out, exp_next, rtol=1e-2, atol=1e-2)
    exp_fp8, exp_sf, exp_shared_sf = _reference_mxfp8(next_out, shared_block_m)
    assert torch.equal(x_fp8.view(torch.uint8), exp_fp8.view(torch.uint8))
    assert torch.equal(x_sf, exp_sf)
    if shared_sf is not None:
        assert torch.equal(shared_sf, exp_shared_sf)


@_CUDA_SKIP
@pytest.mark.parametrize("has_shared", [False, True])
def test_ergo_prepared_residual_kernels_cuda_parity_and_cudagraph(has_shared: bool):
    rows, hidden, eps = 31, 1024, 1e-12
    torch.manual_seed(300 + int(has_shared))
    source = torch.randn((rows, hidden), dtype=torch.float32, device="cuda")
    w0 = 1.0 + 0.1 * torch.randn((hidden,), dtype=torch.float32, device="cuda")
    init_norm = ergo_res.PreparedInitialRMSNorm(source, w0, eps=eps)
    exp_init = _reference_rms_norm(source, w0, eps).to(torch.bfloat16)

    branch = torch.randn((rows, hidden), dtype=torch.bfloat16, device="cuda")
    residual = torch.randn((rows, hidden), dtype=torch.float32, device="cuda")
    post_w = 1.0 + 0.1 * torch.randn((hidden,), dtype=torch.float32, device="cuda")
    next_w = 1.0 + 0.1 * torch.randn((hidden,), dtype=torch.float32, device="cuda")
    b_coef, r_coef = ergo_res.residual_coefficients(
        torch.randn((hidden,), dtype=torch.float32, device="cuda") * 2.0
    )
    shared = torch.randn((rows, hidden), dtype=torch.bfloat16, device="cuda") if has_shared else None
    shared_w = (1.0 + 0.1 * torch.randn((hidden,), dtype=torch.float32, device="cuda")) if has_shared else None
    boundary = ergo_res.PreparedResidualBoundary(
        branch,
        residual,
        post_weight=post_w,
        branch_coef=b_coef,
        residual_coef=r_coef,
        next_weight=next_w,
        eps=eps,
        shared_scale=shared_w,
    )

    eff_branch = branch
    if has_shared:
        shared_normed = _reference_rms_norm(shared, shared_w, eps).to(torch.bfloat16)
        eff_branch = (branch.float() + shared_normed.float()).to(torch.bfloat16)
    exp_res = b_coef * _reference_rms_norm(eff_branch, post_w, eps) + r_coef * residual
    exp_next = _reference_rms_norm(exp_res, next_w, eps).to(torch.bfloat16)

    cap_stream = torch.cuda.Stream()
    torch.cuda.synchronize()
    with torch.cuda.stream(cap_stream):
        _ = init_norm(source)
        _ = boundary(branch, residual, shared=shared)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=cap_stream):
            got_init = init_norm(source)
            got_res, got_next = boundary(branch, residual, shared=shared)
    cap_stream.synchronize()

    got_init.fill_(float("nan"))
    got_res.fill_(float("nan"))
    got_next.fill_(float("nan"))
    g.replay()
    torch.cuda.synchronize()

    torch.testing.assert_close(got_init, exp_init, rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(got_res, exp_res, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(got_next, exp_next, rtol=1e-2, atol=1e-2)


@_CUDA_SKIP
def test_ergo_residual_kernels_sass_evict_first_and_zero_spill():
    cuobjdump = shutil.which("cuobjdump")
    if cuobjdump is None:
        pytest.skip("cuobjdump not found in PATH")

    major, minor = torch.cuda.get_device_capability()
    target = GPUTarget("cuda", major * 10 + minor, 32)
    op_re = re.compile(r"\*/\s*(?:@!?P\d+\s+)?([A-Z0-9_.]+)")

    with tempfile.TemporaryDirectory() as tmpdir:
        for label, fn, sig, consts in _sm120_compile_specs():
            compiled = triton_compile(
                ASTSource(fn=fn, signature=sig, constexprs=consts, attrs=_div16_attrs(sig)),
                target=target,
                options={"num_warps": 16, "enable_fp_fusion": False},
            )
            cubin_path = Path(tmpdir) / f"{label}.cubin"
            cubin_path.write_bytes(compiled.asm["cubin"])
            res = subprocess.run(
                [cuobjdump, "--dump-resource-usage", "--dump-sass", str(cubin_path)],
                check=True,
                capture_output=True,
                text=True,
            ).stdout
            stack_match = re.search(r"STACK:(\d+)", res)
            assert stack_match is not None and int(stack_match.group(1)) == 0, f"{label} spilled stack: {res[:400]}"
            ops = [m.group(1) for m in op_re.finditer(res)]
            ldg_ef = sum(1 for op in ops if op.startswith("LDG") and ".EF" in op)
            stg_ef = sum(1 for op in ops if op.startswith("STG") and ".EF" in op)
            assert ldg_ef > 0, f"{label} missing LDG.*.EF in SASS"
            assert stg_ef == 0, f"{label} emitted STG.*.EF ({stg_ef}) on live outputs"
