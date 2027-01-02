# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Offline SM120 PTX contract tests for GLM-5.4 loop_gate streaming input loads."""

from __future__ import annotations

import os

import pytest
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource, compile as triton_compile

from hyperflare_recipes.components import loop_gate as lg


def test_loop_gate_kernels_sm120_ptx_emit_evict_first_on_streaming_loads():
    if os.environ.get("TRITON_INTERPRET") == "1":
        pytest.skip("SM120 PTX compilation check requires Triton JIT compiler")

    target = GPUTarget("cuda", 120, 32)
    compile_opts = {
        "enable_fp_fusion": False,
        "num_warps": lg._LAUNCH_OPTIONS["num_warps"],
        "num_ctas": lg._LAUNCH_OPTIONS["num_ctas"],
        "num_stages": lg._LAUNCH_OPTIONS["num_stages"],
    }

    beta_compiled = triton_compile(
        ASTSource(
            fn=lg._loop_gate_beta_kernel,
            signature={
                "cycle_input_ptr": "*bf16",
                "weight_ptr": "*bf16",
                "bias_ptr": "*bf16",
                "out_beta_ptr": "*fp32",
                "stride_in_row": "i64",
                "stride_out_row": "i64",
                "hidden_size": "i32",
                "eps": "fp32",
            },
            constexprs={"BLOCK_D": lg._BLOCK_D},
        ),
        target=target,
        options=compile_opts,
    )
    beta_lines = beta_compiled.asm["ptx"].splitlines()
    assert any("evict_first" in line and "ld.global" in line for line in beta_lines)
    assert not any("evict_first" in line and "st.global" in line for line in beta_lines)

    damp_compiled = triton_compile(
        ASTSource(
            fn=lg._loop_damp_residual_kernel,
            signature={
                "cycle_input_ptr": "*bf16",
                "cycle_output_ptr": "*bf16",
                "beta_ptr": "*fp32",
                "out_ptr": "*bf16",
                "stride_in_row": "i64",
                "stride_out_in_row": "i64",
                "stride_beta_row": "i64",
                "stride_dst_row": "i64",
                "hidden_size": "i32",
            },
            constexprs={"BLOCK_D": lg._BLOCK_D},
        ),
        target=target,
        options=compile_opts,
    )
    damp_lines = damp_compiled.asm["ptx"].splitlines()
    assert any("evict_first" in line and "ld.global" in line for line in damp_lines)
    assert not any("evict_first" in line and "st.global" in line for line in damp_lines)


def test_loop_gate_kernels_sm120_specialization_and_zero_spills():
    if os.environ.get("TRITON_INTERPRET") == "1":
        pytest.skip("SM120 PTX compilation check requires Triton JIT compiler")

    import inspect
    import pathlib
    import shutil
    import subprocess
    import tempfile

    import triton

    beta_ptr_params = {
        name
        for name in inspect.signature(lg._loop_gate_beta_kernel.fn).parameters
        if name.endswith("_ptr")
    }
    res_ptr_params = {
        name
        for name in inspect.signature(lg._loop_damp_residual_kernel.fn).parameters
        if name.endswith("_ptr")
    }
    assert beta_ptr_params == {"cycle_input_ptr", "weight_ptr", "bias_ptr", "out_beta_ptr"}
    assert res_ptr_params == {"cycle_input_ptr", "cycle_output_ptr", "beta_ptr", "out_ptr"}
    assert set(lg._loop_gate_beta_kernel.do_not_specialize) >= {
        "stride_in_row",
        "stride_out_row",
        "hidden_size",
        "eps",
    }
    assert set(lg._loop_gate_beta_kernel.do_not_specialize_on_alignment) >= beta_ptr_params
    assert set(lg._loop_damp_residual_kernel.do_not_specialize) >= {
        "stride_in_row",
        "stride_out_in_row",
        "stride_beta_row",
        "stride_dst_row",
        "hidden_size",
    }
    assert set(lg._loop_damp_residual_kernel.do_not_specialize_on_alignment) >= res_ptr_params

    target = GPUTarget("cuda", 120, 32)
    compile_opts = {
        "enable_fp_fusion": False,
        "num_warps": lg._LAUNCH_OPTIONS["num_warps"],
        "num_ctas": lg._LAUNCH_OPTIONS["num_ctas"],
        "num_stages": lg._LAUNCH_OPTIONS["num_stages"],
    }
    ptxas = shutil.which("ptxas-blackwell")
    if ptxas is None:
        candidate = (
            pathlib.Path(triton.__file__).resolve().parent
            / "backends"
            / "nvidia"
            / "bin"
            / "ptxas-blackwell"
        )
        if candidate.is_file():
            ptxas = str(candidate)
    assert ptxas is not None, "ptxas-blackwell binary not found"

    for beta_ty in ("*fp32", "*bf16"):
        for stride_ty in ("i32", "i64"):
            specs = [
                (
                    lg._loop_gate_beta_kernel,
                    {
                        "cycle_input_ptr": "*bf16",
                        "weight_ptr": "*bf16",
                        "bias_ptr": "*bf16",
                        "out_beta_ptr": beta_ty,
                        "stride_in_row": stride_ty,
                        "stride_out_row": stride_ty,
                        "hidden_size": "i32",
                        "eps": "fp32",
                    },
                ),
                (
                    lg._loop_damp_residual_kernel,
                    {
                        "cycle_input_ptr": "*bf16",
                        "cycle_output_ptr": "*bf16",
                        "beta_ptr": beta_ty,
                        "out_ptr": "*bf16",
                        "stride_in_row": stride_ty,
                        "stride_out_in_row": stride_ty,
                        "stride_beta_row": stride_ty,
                        "stride_dst_row": stride_ty,
                        "hidden_size": "i32",
                    },
                ),
            ]
            for fn, sig in specs:
                compiled = triton_compile(
                    ASTSource(fn=fn, signature=sig, constexprs={"BLOCK_D": lg._BLOCK_D}),
                    target=target,
                    options=compile_opts,
                )
                with tempfile.TemporaryDirectory() as td:
                    ptx_path = pathlib.Path(td) / "kernel.ptx"
                    cubin_path = pathlib.Path(td) / "kernel.cubin"
                    ptx_path.write_text(compiled.asm["ptx"])
                    proc = subprocess.run(
                        [
                            ptxas,
                            "--gpu-name=sm_120a",
                            "--warn-on-spills",
                            "--warning-as-error",
                            str(ptx_path),
                            "-o",
                            str(cubin_path),
                        ],
                        capture_output=True,
                        text=True,
                        check=False,
                    )
                    assert proc.returncode == 0, f"{fn.__name__} ptxas failed: {proc.stderr}"


def test_loop_gate_eps_hygiene_overlap_device_and_fake_contracts_cpu(monkeypatch):
    import contextlib

    import torch
    from torch._subclasses.fake_tensor import FakeTensorMode

    # 1. FP32 eps validation covers bools, huge ints, FP32 underflow/overflow, NaN/Inf, and non-positives.
    for bad_eps in (True, False, "1e-6", 0.0, -1e-6, float("nan"), float("inf"), 10**400, 1e-50, 1e39):
        with pytest.raises(ValueError, match="eps"):
            lg._validate_eps(bad_eps)  # type: ignore[arg-type]
    assert lg._validate_eps(None) == lg.DEFAULT_LOOP_GATE_EPS
    assert lg._validate_eps(1e-6) == 1e-6

    # 2. Exact stride-aware byte-interval overlap and singleton-stride identical view semantics.
    buf = torch.empty((4, 512), dtype=torch.bfloat16)
    left = buf[:, :256]
    right = buf[:, 256:]
    overlap_one = buf[:, :257]
    assert not lg._spans_overlap(left, right)
    assert lg._spans_overlap(overlap_one, right)
    assert lg._spans_overlap(buf.view(torch.float32)[:, :1], buf[:, :2])
    assert not lg._spans_overlap(buf.view(torch.float32)[:, 128:129], buf[:, :256])

    # Unequal row strides: stride=1024 vs stride=1536 (both overlapping at row 0 and disjoint at shifted offset).
    even_rows = buf[0::2, :128]
    odd_rows = buf[1::2, :128]
    assert not lg._spans_overlap(even_rows, odd_rows)
    buf_wide = torch.empty((6, 512), dtype=torch.bfloat16)
    s2 = buf_wide[0::2, :128]  # stride = 1024 elements
    s3_overlap = buf_wide[0::3, :128]  # stride = 1536 elements, shares row 0
    s3_disjoint = buf_wide[1::3, 256:384]  # stride = 1536 elements, cols 256..384 never hit cols 0..128
    assert s2.stride(0) != s3_overlap.stride(0)
    assert lg._spans_overlap(s2, s3_overlap)
    assert not lg._spans_overlap(s2, s3_disjoint)

    # Contiguous transposed singleton-column [T, 1] with stride=(1, T) is accepted cleanly.
    beta_t_storage = torch.empty((1, 4), dtype=torch.float32)
    beta_t = beta_t_storage.T
    assert beta_t.shape == (4, 1) and beta_t.stride() == (1, 4) and beta_t.is_contiguous()
    assert lg._spans_overlap(beta_t, beta_t_storage)
    assert not lg._spans_overlap(beta_t, buf[:, :2])

    # Identical view ignores singleton-dimension strides.
    single = torch.empty((1, 16), dtype=torch.bfloat16)
    single_alias = single.as_strided((1, 16), (999, 1))
    assert lg._identical_view(single, single_alias)

    # 3. Non-tensor and lazy-view hygiene checks before any allocation.
    w_cpu = torch.zeros((1, 16), dtype=torch.bfloat16)
    b_cpu = torch.zeros((1,), dtype=torch.bfloat16)
    with pytest.raises(TypeError, match="torch.Tensor"):
        lg.compute_loop_gate_beta([[1.0] * 16], w_cpu, b_cpu)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="warmup"):
        lg.PreparedLoopDampGate(w_cpu, b_cpu, warmup=1)  # type: ignore[arg-type]

    # 4. FakeTensorMode validation across public wrappers, PreparedLoopDampGate, and all 4 custom ops.
    with FakeTensorMode() as mode_a:
        x = torch.empty((4, 256), dtype=torch.bfloat16, device="cuda:0")
        y = torch.empty((4, 256), dtype=torch.bfloat16, device="cuda:0")
        w = torch.empty((1, 256), dtype=torch.bfloat16, device="cuda:0")
        b = torch.empty((1,), dtype=torch.bfloat16, device="cuda:0")
        beta = torch.empty((4, 1), dtype=torch.float32, device="cuda:0")
        out = torch.empty((4, 256), dtype=torch.bfloat16, device="cuda:0")

        # Valid fake custom-op calls pass register_fake metadata validation cleanly.
        torch.ops.flare.loop_gate_beta.default(x, w, b, beta, lg.DEFAULT_LOOP_GATE_EPS)
        torch.ops.flare.loop_damp_residual.default(x, y, beta, out)
        torch.ops.flare.loop_damp_residual_inplace.default(x, y, beta)
        torch.ops.flare.loop_damp_residual_inplace_input.default(x, y, beta)

        # Direct custom ops reject invalid eps, wrong shapes, lazy neg views, and self-overlapping destinations.
        with pytest.raises(ValueError, match="eps"):
            torch.ops.flare.loop_gate_beta.default(x, w, b, beta, 0.0)
        with pytest.raises(ValueError, match="weight"):
            torch.ops.flare.loop_gate_beta.default(x, w[:, :128].contiguous(), b, beta, 1e-6)
        neg_x = torch._neg_view(x)
        assert neg_x.is_neg()
        with pytest.raises(ValueError, match="negated or conjugated"):
            lg.compute_loop_gate_beta(neg_x, w, b, beta)
        with pytest.raises(ValueError, match="negated or conjugated"):
            torch.ops.flare.loop_gate_beta.default(neg_x, w, b, beta, 1e-6)
        with pytest.raises(ValueError, match="self-overlap"):
            torch.ops.flare.loop_damp_residual.default(x, y, beta, out[:1].expand(4, 256))
        with pytest.raises(ValueError, match="self-overlap"):
            torch.ops.flare.loop_damp_residual.default(
                x, y, beta, out.as_strided((4, 256), (128, 1))
            )
        with pytest.raises(ValueError, match="self-overlap"):
            torch.ops.flare.loop_damp_residual_inplace.default(x, y[:1].expand(4, 256), beta)
        with pytest.raises(ValueError, match="self-overlap"):
            torch.ops.flare.loop_damp_residual_inplace_input.default(x[:1].expand(4, 256), y, beta)

        # Grid limits enforced on huge FakeTensor dimensions without allocating GPU memory.
        huge_hidden = lg._MAX_HIDDEN_SIZE + 1
        x_huge_h = torch.empty((1, huge_hidden), dtype=torch.bfloat16, device="cuda:0")
        w_huge_h = torch.empty((1, huge_hidden), dtype=torch.bfloat16, device="cuda:0")
        beta_1 = torch.empty((1, 1), dtype=torch.float32, device="cuda:0")
        with pytest.raises(ValueError, match="hidden_size"):
            torch.ops.flare.loop_gate_beta.default(x_huge_h, w_huge_h, b, beta_1, 1e-6)

        huge_tokens = lg._MAX_TOKENS + 1
        x_huge_t = torch.empty((huge_tokens, 16), dtype=torch.bfloat16, device="cuda:0")
        w_16 = torch.empty((1, 16), dtype=torch.bfloat16, device="cuda:0")
        beta_huge_t = torch.empty((huge_tokens, 1), dtype=torch.float32, device="cuda:0")
        with pytest.raises(ValueError, match="tokens"):
            torch.ops.flare.loop_gate_beta.default(x_huge_t, w_16, b, beta_huge_t, 1e-6)

        # PreparedLoopDampGate enforces prepared device, hidden_size, beta_dtype, inplace bool, and non-self-overlap.
        with pytest.raises(ValueError, match="self-overlap"):
            lg.PreparedLoopDampGate(w, b, out=out[:1].expand(4, 256), warmup=False)

        gate = lg.PreparedLoopDampGate(w, b, beta_dtype=torch.float32, out_beta=beta, out=out, warmup=False)
        with pytest.raises(ValueError, match="2D BF16"):
            gate.compute_beta(torch.empty((256,), dtype=torch.bfloat16, device="cuda:0"))
        with pytest.raises(ValueError, match="beta_dtype"):
            gate.compute_beta(x, out_beta=torch.empty((4, 1), dtype=torch.bfloat16, device="cuda:0"))
        with pytest.raises(TypeError, match="inplace"):
            gate.apply_residual(x, y, beta, inplace=1)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="distinct out tensor"):
            gate.apply_residual(x, y, beta, out=out, inplace=True)
        with pytest.raises(ValueError, match="beta_dtype"):
            gate.apply_residual(x, y, torch.empty((4, 1), dtype=torch.bfloat16, device="cuda:0"))
        with pytest.raises(ValueError, match="hidden_size"):
            x128 = torch.empty((4, 128), dtype=torch.bfloat16, device="cuda:0")
            y128 = torch.empty((4, 128), dtype=torch.bfloat16, device="cuda:0")
            gate.apply_residual(x128, y128, beta)

        # Foreign device rejected cleanly.
        x_d1 = torch.empty((4, 256), dtype=torch.bfloat16, device="cuda:1")
        y_d1 = torch.empty((4, 256), dtype=torch.bfloat16, device="cuda:1")
        beta_d1 = torch.empty((4, 1), dtype=torch.float32, device="cuda:1")
        with pytest.raises(ValueError, match="prepared device"):
            gate.apply_residual(x_d1, y_d1, beta_d1)

    with FakeTensorMode() as mode_b:
        assert mode_b is not mode_a
        w_other_mode = torch.empty((1, 256), dtype=torch.bfloat16, device="cuda:0")
    with pytest.raises(ValueError, match="FakeTensorMode"):
        lg.compute_loop_gate_beta(x, w_other_mode, b, beta)
    # Distinct escaped FakeTensor modes with out_beta=None / out=None must reject before CUDA allocation.
    with pytest.raises(ValueError, match="FakeTensorMode"):
        lg.compute_loop_gate_beta(x, w_other_mode, b)
    with pytest.raises(ValueError, match="FakeTensorMode"):
        lg.compute_loop_gate_beta(x, w, b)
    with pytest.raises(ValueError, match="FakeTensorMode"):
        lg.apply_loop_damp_residual(x, y, beta)

    # Default FakeTensorMode(allow_non_fake_inputs=False) rejects mixing concrete and FakeTensor operands,
    # whereas an active FakeTensorMode(allow_non_fake_inputs=True) permits one fake mode alongside concrete
    # tensors while rejecting escaped FakeTensors outside their owning mode and two distinct FakeTensorModes.
    concrete_t = torch.zeros((1, 256), dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="FakeTensorMode"):
        lg._check_fake_modes("loop gate", x, concrete_t)
    with FakeTensorMode(allow_non_fake_inputs=True) as allow_mode_a:
        x_allow_a = torch.empty((4, 256), dtype=torch.bfloat16, device="cuda:0")
        lg._check_fake_modes("loop gate", x_allow_a, concrete_t)
    # After exiting allow_mode_a, mixing escaped FakeTensor with a concrete tensor must be rejected.
    with pytest.raises(ValueError, match="FakeTensorMode"):
        lg._check_fake_modes("loop gate", x_allow_a, concrete_t)
    with FakeTensorMode(allow_non_fake_inputs=True) as allow_mode_b:
        assert allow_mode_b is not allow_mode_a
        x_allow_b = torch.empty((4, 256), dtype=torch.bfloat16, device="cuda:0")
        with pytest.raises(ValueError, match="FakeTensorMode"):
            lg._check_fake_modes("loop gate", x_allow_a, x_allow_b)
        with pytest.raises(ValueError, match="FakeTensorMode"):
            lg._check_fake_modes("loop gate", x_allow_a, x_allow_b, concrete_t)
        with pytest.raises(ValueError, match="FakeTensorMode"):
            lg._check_fake_modes("loop gate", x_allow_a, concrete_t)

    # 5. Multi-GPU _launch_device_context scopes cuda:1 when available.
    seen_devices: list[torch.device] = []

    @contextlib.contextmanager
    def _fake_cuda_device(dev):
        seen_devices.append(torch.device(dev))
        yield

    monkeypatch.setattr(lg, "_cuda_is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    monkeypatch.setattr(torch.cuda, "device", _fake_cuda_device)
    with lg._launch_device_context(torch.device("cuda", 1)):
        pass
    assert seen_devices == [torch.device("cuda", 1)]

    # 6. Public wrappers execute full operand, eps, and aliasing validation once per call via the real custom-op boundary.
    counts = {"beta_in": 0, "eps": 0, "res_in": 0, "res_alias": 0}
    orig_beta_in = lg._validate_gate_beta_inputs
    orig_eps = lg._validate_eps
    orig_res_in = lg._validate_damp_residual_inputs
    orig_res_alias = lg._validate_damp_residual_aliasing

    def _count_beta_in(*args, **kwargs):
        counts["beta_in"] += 1
        return orig_beta_in(*args, **kwargs)

    def _count_eps(*args, **kwargs):
        counts["eps"] += 1
        return orig_eps(*args, **kwargs)

    def _count_res_in(*args, **kwargs):
        counts["res_in"] += 1
        return orig_res_in(*args, **kwargs)

    def _count_res_alias(*args, **kwargs):
        counts["res_alias"] += 1
        return orig_res_alias(*args, **kwargs)

    monkeypatch.setattr(lg, "_validate_gate_beta_inputs", _count_beta_in)
    monkeypatch.setattr(lg, "_validate_eps", _count_eps)
    monkeypatch.setattr(lg, "_validate_damp_residual_inputs", _count_res_in)
    monkeypatch.setattr(lg, "_validate_damp_residual_aliasing", _count_res_alias)

    with FakeTensorMode():
        fx = torch.empty((4, 256), dtype=torch.bfloat16, device="cuda:0")
        fy = torch.empty((4, 256), dtype=torch.bfloat16, device="cuda:0")
        fw = torch.empty((1, 256), dtype=torch.bfloat16, device="cuda:0")
        fb = torch.empty((1,), dtype=torch.bfloat16, device="cuda:0")
        fbeta = torch.empty((4, 1), dtype=torch.float32, device="cuda:0")
        fout = torch.empty((4, 256), dtype=torch.bfloat16, device="cuda:0")
        fgate = lg.PreparedLoopDampGate(fw, fb, beta_dtype=torch.float32, warmup=False)

        counts = {k: 0 for k in counts}
        fgate.compute_beta(fx)
        assert counts["beta_in"] == 1 and counts["eps"] == 1

        counts = {k: 0 for k in counts}
        fgate.compute_beta(fx, out_beta=fbeta)
        assert counts["beta_in"] == 1 and counts["eps"] == 1

        counts = {k: 0 for k in counts}
        lg.compute_loop_gate_beta(fx, fw, fb)
        assert counts["beta_in"] == 1 and counts["eps"] == 1

        counts = {k: 0 for k in counts}
        lg.compute_loop_gate_beta(fx, fw, fb, eps=1e-6)
        assert counts["beta_in"] == 1 and counts["eps"] == 1

        counts = {k: 0 for k in counts}
        lg.compute_loop_gate_beta(fx, fw, fb, fbeta, eps=1e-6)
        assert counts["beta_in"] == 1 and counts["eps"] == 1

        counts = {k: 0 for k in counts}
        fgate.apply_residual(fx, fy, fbeta)
        assert counts["res_in"] == 1 and counts["res_alias"] == 1

        counts = {k: 0 for k in counts}
        fgate.apply_residual(fx, fy, fbeta, out=fout)
        assert counts["res_in"] == 1 and counts["res_alias"] == 1

        counts = {k: 0 for k in counts}
        lg.apply_loop_damp_residual(fx, fy, fbeta, out=fout)
        assert counts["res_in"] == 1 and counts["res_alias"] == 1

        # Mismatched shapes, lazy neg views, and invalid eps must reject before torch.empty allocates.
        huge_x = torch.empty((1, 256), dtype=torch.bfloat16, device="cuda:0").expand(1 << 24, 256)
        small_y = torch.empty((1, 256), dtype=torch.bfloat16, device="cuda:0")
        small_beta = torch.empty((1, 1), dtype=torch.float32, device="cuda:0")
        huge_beta = torch.empty((1, 1), dtype=torch.float32, device="cuda:0").expand(1 << 24, 1)
        neg_huge_y = torch._neg_view(huge_x)
        neg_w = torch._neg_view(fw)
        orig_empty = torch.empty
        alloc_calls: list[tuple] = []

        def _forbid_empty(*args, **kwargs):
            alloc_calls.append(args)
            return orig_empty(*args, **kwargs)

        monkeypatch.setattr(torch, "empty", _forbid_empty)
        with pytest.raises(ValueError, match="cycle_output"):
            lg.apply_loop_damp_residual(huge_x, small_y, small_beta)
        with pytest.raises(ValueError, match="cycle_output"):
            fgate.apply_residual(huge_x, small_y, small_beta)
        with pytest.raises(ValueError, match="negated or conjugated"):
            lg.apply_loop_damp_residual(huge_x, neg_huge_y, huge_beta)
        with pytest.raises(ValueError, match="negated or conjugated"):
            fgate.apply_residual(huge_x, neg_huge_y, huge_beta)
        with pytest.raises(ValueError, match="negated or conjugated"):
            lg.compute_loop_gate_beta(huge_x, neg_w, fb)
        for bad_eps in (0.0, float("nan"), float("inf"), 1e-50, 1e39):
            with pytest.raises(ValueError, match="eps"):
                lg.compute_loop_gate_beta(huge_x, fw, fb, eps=bad_eps)
        orig_gate_eps = fgate.eps
        orig_gate_beta_dtype = fgate.beta_dtype
        try:
            fgate.eps = 0.0
            with pytest.raises(ValueError, match="eps"):
                fgate.compute_beta(huge_x)
            fgate.eps = orig_gate_eps
            fgate.beta_dtype = torch.float64
            with pytest.raises(ValueError, match="beta_dtype"):
                fgate.compute_beta(huge_x)
        finally:
            fgate.eps = orig_gate_eps
            fgate.beta_dtype = orig_gate_beta_dtype
        assert alloc_calls == []


def test_loop_gate_aligned_kernels_sm120_ptx_v4_zero_spills_and_dispatch_predicate_cpu():
    import pathlib
    import shutil
    import subprocess
    import tempfile

    import torch
    import triton

    # Alignment dispatch predicate must accept 16B-aligned / 16-elem-strided tensors and reject odd offsets/strides/hidden.
    x_ok = torch.empty((4, 256), dtype=torch.bfloat16)
    y_ok = torch.empty((4, 256), dtype=torch.bfloat16)
    o_ok = torch.empty((4, 256), dtype=torch.bfloat16)
    w_ok = torch.empty((256,), dtype=torch.bfloat16)
    if x_ok.data_ptr() % 16 == 0 and y_ok.data_ptr() % 16 == 0 and o_ok.data_ptr() % 16 == 0 and w_ok.data_ptr() % 16 == 0:
        assert lg._use_aligned_beta(x_ok, w_ok, 256)
        assert lg._use_aligned_residual(x_ok, y_ok, o_ok, 256)

    # Odd hidden size -> fallback
    assert not lg._use_aligned_beta(torch.empty((4, 257), dtype=torch.bfloat16), torch.empty((257,), dtype=torch.bfloat16), 257)
    assert not lg._use_aligned_residual(
        torch.empty((4, 257), dtype=torch.bfloat16),
        torch.empty((4, 257), dtype=torch.bfloat16),
        torch.empty((4, 257), dtype=torch.bfloat16),
        257,
    )
    # 2-byte offset pointer -> fallback
    backing = torch.empty((4, 272), dtype=torch.bfloat16)
    x_unaligned = backing[:, 1:257]
    assert x_unaligned.data_ptr() % 16 != 0
    assert not lg._use_aligned_beta(x_unaligned, w_ok, 256)
    assert not lg._use_aligned_residual(x_unaligned, y_ok, o_ok, 256)
    # Non-16-element row stride -> fallback
    padded = torch.empty((4, 260), dtype=torch.bfloat16)
    x_bad_stride = padded[:, :256]
    assert x_bad_stride.stride(0) % 16 != 0
    assert not lg._use_aligned_beta(x_bad_stride, w_ok, 256)
    assert not lg._use_aligned_residual(x_ok, x_bad_stride, o_ok, 256)
    assert not lg._use_aligned_residual(x_ok, y_ok, x_bad_stride, 256)
    # Unaligned weight pointer -> fallback
    w_unaligned = backing[0, 1:257]
    assert not lg._use_aligned_beta(x_ok, w_unaligned, 256)

    if os.environ.get("TRITON_INTERPRET") == "1":
        pytest.skip("SM120 PTX compilation check requires Triton JIT compiler")

    target = GPUTarget("cuda", 120, 32)
    compile_opts = {
        "enable_fp_fusion": False,
        "num_warps": lg._LAUNCH_OPTIONS["num_warps"],
        "num_ctas": lg._LAUNCH_OPTIONS["num_ctas"],
        "num_stages": lg._LAUNCH_OPTIONS["num_stages"],
    }
    ptxas = shutil.which("ptxas-blackwell")
    if ptxas is None:
        candidate = (
            pathlib.Path(triton.__file__).resolve().parent
            / "backends"
            / "nvidia"
            / "bin"
            / "ptxas-blackwell"
        )
        if candidate.is_file():
            ptxas = str(candidate)
    assert ptxas is not None, "ptxas-blackwell binary not found"

    beta_attrs = {
        (0,): [["tt.divisibility", 16]],
        (1,): [["tt.divisibility", 16]],
        (4,): [["tt.divisibility", 16]],
        (6,): [["tt.divisibility", 16]],
    }
    damp_attrs = {
        (0,): [["tt.divisibility", 16]],
        (1,): [["tt.divisibility", 16]],
        (3,): [["tt.divisibility", 16]],
        (4,): [["tt.divisibility", 16]],
        (5,): [["tt.divisibility", 16]],
        (7,): [["tt.divisibility", 16]],
        (8,): [["tt.divisibility", 16]],
    }
    for beta_ty in ("*fp32", "*bf16"):
        specs = [
            (
                "beta",
                lg._loop_gate_beta_aligned_kernel,
                {
                    "cycle_input_ptr": "*bf16",
                    "weight_ptr": "*bf16",
                    "bias_ptr": "*bf16",
                    "out_beta_ptr": beta_ty,
                    "stride_in_row": "i32",
                    "stride_out_row": "i32",
                    "hidden_size": "i32",
                    "eps": "fp32",
                },
                beta_attrs,
            ),
            (
                "damp",
                lg._loop_damp_residual_aligned_kernel,
                {
                    "cycle_input_ptr": "*bf16",
                    "cycle_output_ptr": "*bf16",
                    "beta_ptr": beta_ty,
                    "out_ptr": "*bf16",
                    "stride_in_row": "i32",
                    "stride_out_in_row": "i32",
                    "stride_beta_row": "i32",
                    "stride_dst_row": "i32",
                    "hidden_size": "i32",
                },
                damp_attrs,
            ),
        ]
        for kind, fn, sig, attrs in specs:
            compiled = triton_compile(
                ASTSource(fn=fn, signature=sig, constexprs={"BLOCK_D": lg._BLOCK_D}, attrs=attrs),
                target=target,
                options=compile_opts,
            )
            ptx = compiled.asm["ptx"]
            lines = ptx.splitlines()
            assert any(
                "ld.global" in line and "v4." in line and ("evict_first" in line or "L2::cache_hint" in line)
                for line in lines
            ), f"{kind} ({beta_ty}): expected 128-bit streaming evict_first load"
            assert not any("evict_first" in line and "st.global" in line for line in lines)
            if kind == "damp":
                assert any("st.global" in line and "v4." in line for line in lines), (
                    f"damp ({beta_ty}): expected 128-bit write-back store"
                )
            with tempfile.TemporaryDirectory() as td:
                ptx_path = pathlib.Path(td) / "kernel.ptx"
                cubin_path = pathlib.Path(td) / "kernel.cubin"
                ptx_path.write_text(ptx)
                proc = subprocess.run(
                    [
                        ptxas,
                        "--gpu-name=sm_120a",
                        "--warn-on-spills",
                        "--warning-as-error",
                        str(ptx_path),
                        "-o",
                        str(cubin_path),
                    ],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                assert proc.returncode == 0, f"{fn.__name__} ptxas failed: {proc.stderr}"
