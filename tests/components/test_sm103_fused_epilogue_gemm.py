# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for SM103 epilogue-fused warp split-K BF16 GEMM kernels."""

from __future__ import annotations

import pytest
import torch

from hyperflare_recipes.components.sm103_fused_epilogue_gemm import (
    EPILOGUE_WORK_FLOATS,
    can_use_fused_clamped_relu2_gemm,
    can_use_fused_wide_res_gemm,
    run_bf16_gemm_clamped_relu2_into,
    run_bf16_gemm_wide_res_into,
    select_sm103_tactic,
)


def _require_sm100_cuda() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA device required")
    major, _ = torch.cuda.get_device_capability()
    if major < 10:
        pytest.skip(f"SM100/SM103 GPU required, found SM{major}x")


def _reference_gemm_bf16(
    x: torch.Tensor,
    weight: torch.Tensor,
    out: torch.Tensor,
    workspace: torch.Tensor,
) -> None:
    from flashinfer.gemm import mm_bf16

    if weight.shape[1] <= 16384:
        mm_bf16(
            x,
            weight.T,
            out=out,
            out_dtype=torch.bfloat16,
            backend="cute-dsl",
            workspace_buffer=workspace,
            pdl=True,
        )
    else:
        torch.matmul(x, weight.T, out=out)


def test_shape_and_parameter_guards() -> None:
    _require_sm100_cuda()

    # Valid Nano and Flash decode shapes (including K > 16384 for Flash dense.w2).
    assert can_use_fused_clamped_relu2_gemm(1, 4608, 3072)
    assert can_use_fused_clamped_relu2_gemm(8, 7168, 5632)
    assert can_use_fused_clamped_relu2_gemm(4, 22528, 5632)
    assert can_use_fused_wide_res_gemm(1, 3072, 1536)
    assert can_use_fused_wide_res_gemm(4, 5632, 7168)
    assert can_use_fused_wide_res_gemm(8, 5632, 22528)

    # Out-of-range M, non-positive extents, or unsupported divisibility.
    for fn in (can_use_fused_clamped_relu2_gemm, can_use_fused_wide_res_gemm):
        assert not fn(0, 3072, 1536)
        assert not fn(9, 3072, 1536)
        assert not fn(4, 0, 1536)
        assert not fn(4, 3072, 0)
        assert not fn(4, 3070, 1536)
        assert not fn(4, 3072, 1500)

    # Multi-wave residency selector chooses 16-row tiles with <= 6 stages for 352/448-CTA Flash grids.
    t_flash_w2 = select_sm103_tactic(4, 5632, 7168, extra_smem=256)
    assert t_flash_w2.output_tile == 16
    assert t_flash_w2.token_tile == 8
    assert t_flash_w2.stages <= 6

    # Runtime argument validation.
    x = torch.randn(4, 1536, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(3072, 1536, device="cuda", dtype=torch.bfloat16)
    out = torch.empty(4, 3072, device="cuda", dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="clamp_scale"):
        run_bf16_gemm_clamped_relu2_into(x, w, out, clamp_scale=0.0)
    with pytest.raises(ValueError, match="incompatible shapes"):
        run_bf16_gemm_clamped_relu2_into(x, w, torch.empty(4, 1024, device="cuda", dtype=torch.bfloat16), clamp_scale=16.0)

    s_in = torch.randn(4, 3 * 3072, device="cuda", dtype=torch.bfloat16)
    s_out = torch.empty_like(s_in)
    logit = torch.zeros(3, device="cuda", dtype=torch.bfloat16)
    nw = torch.ones(3072, device="cuda", dtype=torch.bfloat16)
    mix1 = torch.empty(4, 3072, device="cuda", dtype=torch.bfloat16)
    small_work = torch.zeros(EPILOGUE_WORK_FLOATS - 1, device="cuda", dtype=torch.float32)
    with pytest.raises(ValueError, match="work_f32"):
        run_bf16_gemm_wide_res_into(x, w, s_in, s_out, logit, logit, logit, nw, out, mix1, small_work)


@pytest.mark.parametrize(
    ("n", "k"),
    [
        (4608, 3072),
        (7168, 5632),
        (22528, 5632),
    ],
)
@pytest.mark.parametrize("m", [1, 2, 4, 6, 8])
def test_clamped_relu2_parity(n: int, k: int, m: int) -> None:
    _require_sm100_cuda()
    from flashinfer.gemm import gemm_base
    from hyperflare_recipes.components.wide_residual import PreparedClampedReLU2

    torch.manual_seed(100 + m)
    ws = torch.empty(gemm_base.DEFAULT_WORKSPACE_SIZE, device="cuda", dtype=torch.uint8)
    x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(n, k, device="cuda", dtype=torch.bfloat16) * (1.0 / (k**0.5))

    ref_mid = torch.empty(m, n, device="cuda", dtype=torch.bfloat16)
    ref_out = torch.empty(m, n, device="cuda", dtype=torch.bfloat16)
    _reference_gemm_bf16(x, w, ref_mid, ws)
    PreparedClampedReLU2(ref_mid, clamp_scale=16.0, out=ref_out)()

    fused_out = torch.empty(m, n, device="cuda", dtype=torch.bfloat16)
    run_bf16_gemm_clamped_relu2_into(x, w, fused_out, clamp_scale=16.0, pdl=True)
    torch.cuda.synchronize()

    torch.testing.assert_close(fused_out, ref_out, rtol=2e-2, atol=2e-2)


@pytest.mark.parametrize(
    ("dim", "k"),
    [
        (3072, 1536),
        (5632, 7168),
        (5632, 22528),
    ],
)
@pytest.mark.parametrize(
    ("variant", "has_extra", "has_read2", "has_ln1", "ln1_has_bias"),
    [
        ("read1_only", False, False, False, False),
        ("extra_read1", True, False, False, False),
        ("extra_read1_read2", True, True, False, False),
        ("read1_ln1_nobias", False, False, True, False),
        ("read1_ln1_bias", False, False, True, True),
        ("extra_read1_read2_ln1_bias", True, True, True, True),
    ],
)
@pytest.mark.parametrize("m", [1, 4, 8])
def test_wide_residual_parity(
    dim: int,
    k: int,
    variant: str,
    has_extra: bool,
    has_read2: bool,
    has_ln1: bool,
    ln1_has_bias: bool,
    m: int,
) -> None:
    _require_sm100_cuda()
    from flashinfer.gemm import gemm_base
    from hyperflare_recipes.components.wide_residual import PreparedWideResidualStep

    # Cover K > 16384 on M=1 and M=8 to keep test runtime concise while covering full range.
    if k > 16384 and m == 4:
        return

    torch.manual_seed(200 + m)
    ws = torch.empty(gemm_base.DEFAULT_WORKSPACE_SIZE, device="cuda", dtype=torch.uint8)
    x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(dim, k, device="cuda", dtype=torch.bfloat16) * (1.0 / (k**0.5))
    s_in = torch.randn(m, 3 * dim, device="cuda", dtype=torch.bfloat16)
    extra = torch.randn(m, dim, device="cuda", dtype=torch.bfloat16) if has_extra else None
    wl = torch.randn(3, device="cuda", dtype=torch.bfloat16)
    rl = torch.randn(3, device="cuda", dtype=torch.bfloat16)
    r1 = torch.randn(3, device="cuda", dtype=torch.bfloat16)
    w1 = torch.randn(dim, device="cuda", dtype=torch.bfloat16) * 0.2 + 1.0
    r2 = torch.randn(3, device="cuda", dtype=torch.bfloat16) if has_read2 else None
    w2 = (torch.randn(dim, device="cuda", dtype=torch.bfloat16) * 0.2 + 1.0) if has_read2 else None
    lw = (torch.randn(dim, device="cuda", dtype=torch.bfloat16) * 0.2 + 1.0) if has_ln1 else None
    lb = (torch.randn(dim, device="cuda", dtype=torch.bfloat16) * 0.1) if ln1_has_bias else None

    ref_upd = torch.empty(m, dim, device="cuda", dtype=torch.bfloat16)
    ref_sout = torch.empty_like(s_in)
    ref_o1 = torch.empty(m, dim, device="cuda", dtype=torch.bfloat16)
    ref_o2 = torch.empty(m, dim, device="cuda", dtype=torch.bfloat16) if has_read2 else None
    ref_lo = torch.empty(m, dim, device="cuda", dtype=torch.bfloat16) if has_ln1 else None
    _reference_gemm_bf16(x, w, ref_upd, ws)
    PreparedWideResidualStep(
        s_in,
        num_streams=3,
        hidden_size=dim,
        max_forget=0.1,
        new_streams=ref_sout,
        update=ref_upd,
        extra_update=extra,
        write_logit=wl,
        retention_logit=rl,
        read_logit1=r1,
        weight1=w1,
        out1=ref_o1,
        eps1=1e-5,
        read_logit2=r2,
        weight2=w2,
        out2=ref_o2,
        eps2=1e-5,
        ln1_weight=lw,
        ln1_bias=lb,
        ln1_out=ref_lo,
        ln1_eps=1e-6,
    )()

    f_sout = torch.empty_like(s_in)
    f_o1 = torch.empty(m, dim, device="cuda", dtype=torch.bfloat16)
    f_o2 = torch.empty(m, dim, device="cuda", dtype=torch.bfloat16) if has_read2 else None
    f_lo = torch.empty(m, dim, device="cuda", dtype=torch.bfloat16) if has_ln1 else None
    mix1 = torch.empty(m, dim, device="cuda", dtype=torch.bfloat16)
    mix2 = torch.empty(m, dim, device="cuda", dtype=torch.bfloat16) if has_read2 else None
    work = torch.zeros(EPILOGUE_WORK_FLOATS, device="cuda", dtype=torch.float32)

    run_bf16_gemm_wide_res_into(
        x,
        w,
        s_in,
        f_sout,
        wl,
        rl,
        r1,
        w1,
        f_o1,
        mix1,
        work,
        extra_update=extra,
        read_logit2=r2,
        weight2=w2,
        out2=f_o2,
        mix2_buf=mix2,
        ln1_weight=lw,
        ln1_bias=lb,
        ln1_out=f_lo,
        max_forget=0.1,
        eps1=1e-5,
        eps2=1e-5,
        ln1_eps=1e-6,
        pdl=True,
    )
    torch.cuda.synchronize()

    tol = 4e-2 if k > 16384 else 2e-2
    torch.testing.assert_close(f_sout, ref_sout, rtol=tol, atol=tol)
    torch.testing.assert_close(f_o1, ref_o1, rtol=tol, atol=tol)
    if has_read2:
        assert f_o2 is not None and ref_o2 is not None
        torch.testing.assert_close(f_o2, ref_o2, rtol=tol, atol=tol)
    if has_ln1:
        assert f_lo is not None and ref_lo is not None
        torch.testing.assert_close(f_lo, ref_lo, rtol=tol, atol=tol)


def test_cuda_graph_multi_replay_and_zero_alloc() -> None:
    _require_sm100_cuda()
    from flashinfer.gemm import gemm_base
    from hyperflare_recipes.components.wide_residual import PreparedClampedReLU2, PreparedWideResidualStep

    torch.manual_seed(303)
    dim, inter, m = 5632, 7168, 4
    ws = torch.empty(gemm_base.DEFAULT_WORKSPACE_SIZE, device="cuda", dtype=torch.uint8)

    x_in = torch.randn(m, dim, device="cuda", dtype=torch.bfloat16)
    w_up = torch.randn(inter, dim, device="cuda", dtype=torch.bfloat16) * (1.0 / (dim**0.5))
    w_dn = torch.randn(dim, inter, device="cuda", dtype=torch.bfloat16) * (1.0 / (inter**0.5))
    s_in = torch.randn(m, 3 * dim, device="cuda", dtype=torch.bfloat16)
    extra = torch.randn(m, dim, device="cuda", dtype=torch.bfloat16)
    wl = torch.randn(3, device="cuda", dtype=torch.bfloat16)
    rl = torch.randn(3, device="cuda", dtype=torch.bfloat16)
    r1 = torch.randn(3, device="cuda", dtype=torch.bfloat16)
    w1 = torch.randn(dim, device="cuda", dtype=torch.bfloat16) * 0.2 + 1.0
    r2 = torch.randn(3, device="cuda", dtype=torch.bfloat16)
    w2 = torch.randn(dim, device="cuda", dtype=torch.bfloat16) * 0.2 + 1.0
    lw = torch.randn(dim, device="cuda", dtype=torch.bfloat16) * 0.2 + 1.0
    lb = torch.randn(dim, device="cuda", dtype=torch.bfloat16) * 0.1

    f_mid = torch.empty(m, inter, device="cuda", dtype=torch.bfloat16)
    f_sout = torch.empty_like(s_in)
    f_o1 = torch.empty(m, dim, device="cuda", dtype=torch.bfloat16)
    f_o2 = torch.empty(m, dim, device="cuda", dtype=torch.bfloat16)
    f_lo = torch.empty(m, dim, device="cuda", dtype=torch.bfloat16)
    mix1 = torch.empty(m, dim, device="cuda", dtype=torch.bfloat16)
    mix2 = torch.empty(m, dim, device="cuda", dtype=torch.bfloat16)
    work = torch.zeros(EPILOGUE_WORK_FLOATS, device="cuda", dtype=torch.float32)

    # Warmup compilations outside capture.
    run_bf16_gemm_clamped_relu2_into(x_in, w_up, f_mid, clamp_scale=16.0, pdl=True)
    run_bf16_gemm_wide_res_into(
        f_mid,
        w_dn,
        s_in,
        f_sout,
        wl,
        rl,
        r1,
        w1,
        f_o1,
        mix1,
        work,
        extra_update=extra,
        read_logit2=r2,
        weight2=w2,
        out2=f_o2,
        mix2_buf=mix2,
        ln1_weight=lw,
        ln1_bias=lb,
        ln1_out=f_lo,
        pdl=True,
    )
    torch.cuda.synchronize()
    work.zero_()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run_bf16_gemm_clamped_relu2_into(x_in, w_up, f_mid, clamp_scale=16.0, pdl=True)
        run_bf16_gemm_wide_res_into(
            f_mid,
            w_dn,
            s_in,
            f_sout,
            wl,
            rl,
            r1,
            w1,
            f_o1,
            mix1,
            work,
            extra_update=extra,
            read_logit2=r2,
            weight2=w2,
            out2=f_o2,
            mix2_buf=mix2,
            ln1_weight=lw,
            ln1_bias=lb,
            ln1_out=f_lo,
            pdl=True,
        )
    torch.cuda.synchronize()

    ref_mid_raw = torch.empty(m, inter, device="cuda", dtype=torch.bfloat16)
    ref_mid = torch.empty(m, inter, device="cuda", dtype=torch.bfloat16)
    ref_upd = torch.empty(m, dim, device="cuda", dtype=torch.bfloat16)
    ref_sout = torch.empty_like(s_in)
    ref_o1 = torch.empty(m, dim, device="cuda", dtype=torch.bfloat16)
    ref_o2 = torch.empty(m, dim, device="cuda", dtype=torch.bfloat16)
    ref_lo = torch.empty(m, dim, device="cuda", dtype=torch.bfloat16)
    ref_act = PreparedClampedReLU2(ref_mid_raw, clamp_scale=16.0, out=ref_mid)
    ref_step = PreparedWideResidualStep(
        s_in,
        num_streams=3,
        hidden_size=dim,
        max_forget=0.1,
        new_streams=ref_sout,
        update=ref_upd,
        extra_update=extra,
        write_logit=wl,
        retention_logit=rl,
        read_logit1=r1,
        weight1=w1,
        out1=ref_o1,
        eps1=1e-5,
        read_logit2=r2,
        weight2=w2,
        out2=ref_o2,
        eps2=1e-5,
        ln1_weight=lw,
        ln1_bias=lb,
        ln1_out=ref_lo,
        ln1_eps=1e-6,
    )

    for replay_idx in range(8):
        x_in.normal_()
        s_in.normal_()
        extra.normal_()
        torch.cuda.synchronize()
        alloc_before = torch.cuda.memory_allocated()
        graph.replay()
        torch.cuda.synchronize()
        assert torch.cuda.memory_allocated() == alloc_before

        # Verify 2-slot alternating reduction state advances cleanly on every replay.
        expected_next_slot = (replay_idx + 1) & 1
        assert int(work.view(torch.int32)[0].item()) == expected_next_slot

        _reference_gemm_bf16(x_in, w_up, ref_mid_raw, ws)
        ref_act()
        _reference_gemm_bf16(ref_mid, w_dn, ref_upd, ws)
        ref_step()
        torch.cuda.synchronize()

        torch.testing.assert_close(f_sout, ref_sout, rtol=2e-2, atol=2e-2)
        torch.testing.assert_close(f_o1, ref_o1, rtol=2e-2, atol=2e-2)
        torch.testing.assert_close(f_o2, ref_o2, rtol=2e-2, atol=2e-2)
        torch.testing.assert_close(f_lo, ref_lo, rtol=2e-2, atol=2e-2)


def test_concurrent_side_stream_lock_free_stress() -> None:
    """Verify lock-free last-CTA WideResidual GEMM never deadlocks under concurrent side-stream load."""
    _require_sm100_cuda()
    from flashinfer.gemm import gemm_base
    from hyperflare_recipes.components.wide_residual import PreparedWideResidualStep

    torch.manual_seed(404)
    dim, k, m = 5632, 2560, 4
    ws = torch.empty(gemm_base.DEFAULT_WORKSPACE_SIZE, device="cuda", dtype=torch.uint8)
    x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(dim, k, device="cuda", dtype=torch.bfloat16) * (1.0 / (k**0.5))
    s_in = torch.randn(m, 3 * dim, device="cuda", dtype=torch.bfloat16)
    wl = torch.randn(3, device="cuda", dtype=torch.bfloat16)
    rl = torch.randn(3, device="cuda", dtype=torch.bfloat16)
    r1 = torch.randn(3, device="cuda", dtype=torch.bfloat16)
    w1 = torch.randn(dim, device="cuda", dtype=torch.bfloat16) * 0.2 + 1.0

    # Side-stream GEMM workload competing for SM residency concurrently with main-stream WideRes GEMM.
    side_a = torch.randn(64, 4096, device="cuda", dtype=torch.bfloat16)
    side_b = torch.randn(4096, 4096, device="cuda", dtype=torch.bfloat16) * 0.02
    side_c = torch.empty(64, 4096, device="cuda", dtype=torch.bfloat16)

    f_sout = torch.empty_like(s_in)
    f_o1 = torch.empty(m, dim, device="cuda", dtype=torch.bfloat16)
    mix1 = torch.empty(m, dim, device="cuda", dtype=torch.bfloat16)
    work = torch.zeros(EPILOGUE_WORK_FLOATS, device="cuda", dtype=torch.float32)

    side_stream = torch.cuda.Stream()
    fork_ev = torch.cuda.Event()
    join_ev = torch.cuda.Event()

    # Warmup outside graph capture.
    run_bf16_gemm_wide_res_into(x, w, s_in, f_sout, wl, rl, r1, w1, f_o1, mix1, work, pdl=True)
    with torch.cuda.stream(side_stream):
        torch.matmul(side_a, side_b, out=side_c)
    torch.cuda.synchronize()
    work.zero_()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        main_stream = torch.cuda.current_stream()
        for _ in range(4):
            fork_ev.record(main_stream)
            side_stream.wait_event(fork_ev)
            with torch.cuda.stream(side_stream):
                torch.matmul(side_a, side_b, out=side_c)
            join_ev.record(side_stream)
            run_bf16_gemm_wide_res_into(x, w, s_in, f_sout, wl, rl, r1, w1, f_o1, mix1, work, pdl=True)
            main_stream.wait_event(join_ev)

    for _ in range(6):
        graph.replay()
    torch.cuda.synchronize()

    # Verify final output still matches unfused reference after concurrent side-stream stress.
    ref_upd = torch.empty(m, dim, device="cuda", dtype=torch.bfloat16)
    ref_sout = torch.empty_like(s_in)
    ref_o1 = torch.empty(m, dim, device="cuda", dtype=torch.bfloat16)
    _reference_gemm_bf16(x, w, ref_upd, ws)
    PreparedWideResidualStep(
        s_in,
        num_streams=3,
        hidden_size=dim,
        max_forget=0.1,
        new_streams=ref_sout,
        update=ref_upd,
        write_logit=wl,
        retention_logit=rl,
        read_logit1=r1,
        weight1=w1,
        out1=ref_o1,
        eps1=1e-5,
    )()
    torch.cuda.synchronize()

    torch.testing.assert_close(f_sout, ref_sout, rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(f_o1, ref_o1, rtol=2e-2, atol=2e-2)
