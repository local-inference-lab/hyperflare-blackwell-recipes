# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CUDA parity and selection tests for the SM120 prefill hyperconnection gate."""

from __future__ import annotations

import os

import pytest
import torch


def _requires_cuda() -> None:
    if os.getenv("FLARE_RUN_CUDA_TESTS") != "1":
        pytest.skip("requires FLARE_RUN_CUDA_TESTS=1")
    if not torch.cuda.is_available():
        pytest.skip("requires a CUDA device")


def _reference_gate(bottleneck: torch.Tensor, weight: torch.Tensor, normalized: torch.Tensor) -> torch.Tensor:
    from b12x.norm.hyperconnection import reference

    logits = torch.nn.functional.linear(bottleneck, weight)
    return reference.gate_mean(normalized, logits, streams=4)


def _make_hc_module(device: torch.device, *, has_injection: bool, seed: int) -> torch.nn.Module:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    module = torch.nn.Module()
    module.hc_count = 4
    module.hidden_size = 2560
    module.hc_norm = torch.nn.Module()
    module.hc_norm.weight = torch.nn.Parameter((torch.randn(10240, generator=gen) * 0.05).to(device), requires_grad=False)
    module.hc_norm.eps = 1e-6
    module.input_mix_weight_down = torch.nn.Module()
    module.input_mix_weight_down.weight = torch.nn.Parameter(
        (torch.randn(320, 10240, generator=gen) * 0.01).bfloat16().to(device), requires_grad=False
    )
    module.input_mix_weight_up = torch.nn.Module()
    module.input_mix_weight_up.weight = torch.nn.Parameter(
        (torch.randn(10240, 320, generator=gen) * 0.05).bfloat16().to(device), requires_grad=False
    )
    if has_injection:
        module.block_inject_weight = torch.nn.Module()
        module.block_inject_weight.weight = torch.nn.Parameter(
            (torch.randn(4, 10240, generator=gen) * 0.01).bfloat16().to(device), requires_grad=False
        )
    else:
        module.block_inject_weight = None
    return module


def test_sm12x_hyperconnection_gate_guard(monkeypatch):
    """SM120 enables all multiple-of-32 ranks; SM121 scopes Triton gate through rank=320."""
    from hyperflare_recipes.components.hyperconnection_gate import (
        _is_sm120,
        _is_sm121,
        supports_triton_gate,
    )

    device = torch.device("cuda:0")
    for cap, expected_120, expected_121 in (((10, 3), False, False), ((12, 1), False, True), ((12, 0), True, False)):
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _dev, c=cap: c)
        assert _is_sm120(device) is expected_120
        assert _is_sm121(device) is expected_121
    assert _is_sm120(torch.device("cpu")) is False
    assert _is_sm121(torch.device("cpu")) is False
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _dev: (12, 1))
    assert supports_triton_gate(64, 256, 2048, 4, device) is True
    assert supports_triton_gate(64, 320, 2560, 4, device) is True
    assert supports_triton_gate(64, 384, 3072, 4, device) is False


@pytest.mark.parametrize("rows", [1, 16, 64, 100, 128, 512, 520, 2048, 4096])
def test_prepared_hyperconnection_gate_prefill_matches_reference(rows: int):
    _requires_cuda()
    from b12x.norm.hyperconnection import reference
    from ignition.preparation.aot import aot_forward
    from ignition.preparation.tuning import RecordedPreparationSession
    from hyperflare_recipes.components.hyperconnection_gate import PreparedHyperconnectionGate

    device = torch.device("cuda:0")
    gen = torch.Generator(device="cpu").manual_seed(1000 + rows)
    weight = (torch.randn((10240, 320), generator=gen) * 0.05).bfloat16().to(device).contiguous()
    proj_down = (torch.randn((rows, 320), generator=gen) * 0.5).bfloat16().to(device).contiguous()
    normalized = (torch.randn((rows, 10240), generator=gen) * 0.5).bfloat16().to(device).contiguous()

    bottleneck = reference.scaled_silu(proj_down, streams=4)
    expected = _reference_gate(bottleneck, weight, normalized)

    with torch.inference_mode(), RecordedPreparationSession(
        device=device,
        checkpoint=f"test-hc-gate-prefill-{rows}",
        workload_schema="test-hc-gate",
        numerical_policy="bf16",
        autotune_effort="off",
    ) as session:
        src_example = torch.zeros((rows, 320), dtype=torch.bfloat16, device=device)
        norm_example = torch.zeros((rows, 10240), dtype=torch.bfloat16, device=device)
        out_example = torch.zeros((rows, 2560), dtype=torch.bfloat16, device=device)
        ws_example = torch.zeros((rows, 10240), dtype=torch.bfloat16, device=device)
        gate = PreparedHyperconnectionGate(
            src_example, weight, norm_example, out_example, ws_example,
            session=session, name="gate", allow_triton_gate=True,
        )
        gate.functional(session=session)
        if gate.plan is not None:
            session.tune(show_progress=False)

        cap = torch.cuda.get_device_capability(device)
        if cap in ((12, 0), (12, 1)) and rows >= 64:
            expected_bm = 64 if cap == (12, 1) else (128 if rows >= 512 else 64)
            expected_evict = True if cap == (12, 1) else (rows >= 4096)
            from hyperflare_recipes.components.hyperconnection_gate import HYPERCONNECTION_GATE_CONTRACT

            assert gate.implementation == "triton_bptr_4acc"
            assert gate.plan is not None and gate.plan.contract is HYPERCONNECTION_GATE_CONTRACT
            assert gate._options["BM"] == expected_bm
            assert gate._options["CHECK_M"] is (rows % expected_bm != 0)
            assert gate._options["EVICT_NORM"] is expected_evict
        else:
            assert gate.plan is not None and gate.implementation is None

        eager_out = gate(bottleneck, normalized)
        torch.testing.assert_close(eager_out, expected, rtol=1e-2, atol=2e-2)

        def run():
            return gate(bottleneck, normalized)

        compiled = aot_forward(run)
        compiled_out = compiled(run)
        torch.testing.assert_close(compiled_out, eager_out, rtol=0.0, atol=0.0)


@pytest.mark.parametrize("rows", [1, 64, 512])
def test_prepared_hyperconnection_gate_default_preserves_b12x(rows: int):
    _requires_cuda()
    from ignition.preparation.tuning import RecordedPreparationSession
    from hyperflare_recipes.components.hyperconnection_gate import PreparedHyperconnectionGate

    device = torch.device("cuda:0")
    weight = torch.zeros((10240, 320), dtype=torch.bfloat16, device=device)
    with torch.inference_mode(), RecordedPreparationSession(
        device=device,
        checkpoint=f"test-hc-gate-default-{rows}",
        workload_schema="test-hc-gate",
        numerical_policy="bf16",
        autotune_effort="off",
    ) as session:
        src_example = torch.zeros((rows, 320), dtype=torch.bfloat16, device=device)
        norm_example = torch.zeros((rows, 10240), dtype=torch.bfloat16, device=device)
        out_example = torch.zeros((rows, 2560), dtype=torch.bfloat16, device=device)
        ws_example = torch.zeros((rows, 10240), dtype=torch.bfloat16, device=device)
        gate = PreparedHyperconnectionGate(
            src_example, weight, norm_example, out_example, ws_example,
            session=session, name="gate",
        )
        assert gate.plan is not None
        assert gate.implementation is None


def test_prepared_hyperconnection_gate_inactive_zeros_and_live_nan():
    _requires_cuda()
    from ignition.preparation.tuning import RecordedPreparationSession
    from hyperflare_recipes.components.hyperconnection_gate import PreparedHyperconnectionGate

    device = torch.device("cuda:0")
    if torch.cuda.get_device_capability(device) not in ((12, 0), (12, 1)):
        pytest.skip("requires SM120 or SM121 Triton hyperconnection gate")

    rows = 520
    gen = torch.Generator(device="cpu").manual_seed(4242)
    weight = (torch.randn((10240, 320), generator=gen) * 0.05).bfloat16().to(device).contiguous()
    bottleneck = (torch.randn((rows, 320), generator=gen) * 0.5).bfloat16().to(device).contiguous()
    normalized = (torch.randn((rows, 10240), generator=gen) * 0.5).bfloat16().to(device).contiguous()
    # Mark trailing rows inactive (zero) and inject a NaN on a single live row.
    bottleneck[512:].zero_()
    normalized[512:].zero_()
    normalized[17, 128] = float("nan")

    with torch.inference_mode(), RecordedPreparationSession(
        device=device,
        checkpoint="test-hc-gate-nan-zeros",
        workload_schema="test-hc-gate",
        numerical_policy="bf16",
        autotune_effort="off",
    ) as session:
        src_example = torch.zeros((rows, 320), dtype=torch.bfloat16, device=device)
        norm_example = torch.zeros((rows, 10240), dtype=torch.bfloat16, device=device)
        out_example = torch.zeros((rows, 2560), dtype=torch.bfloat16, device=device)
        ws_example = torch.zeros((rows, 10240), dtype=torch.bfloat16, device=device)
        gate = PreparedHyperconnectionGate(
            src_example, weight, norm_example, out_example, ws_example,
            session=session, name="gate", allow_triton_gate=True,
        )
        gate.functional(session=session)
        assert gate.implementation == "triton_bptr_4acc"

        out = gate(bottleneck, normalized)
        assert torch.all(out[512:] == 0)
        assert torch.isnan(out[17, 128]).item()
        assert torch.isfinite(out[:17]).all()
        assert torch.isfinite(out[18:512]).all()


@pytest.mark.parametrize("rows", [1, 16, 64, 128, 512, 2048])
@pytest.mark.parametrize("has_injection", [True, False])
def test_prepared_hyperconnection_mix_runtime_compiled_parity(rows: int, has_injection: bool):
    _requires_cuda()
    from b12x.norm.hyperconnection import reference
    from ignition.preparation.aot import aot_forward
    from ignition.preparation.tuning import RecordedPreparationSession
    from hyperflare_recipes.recipes.qwen38.hyperconnection import (
        HyperconnectionScratch,
        PreparedHyperconnection,
    )

    device = torch.device("cuda:0")
    module = _make_hc_module(device, has_injection=has_injection, seed=2000 + rows + int(has_injection))
    gen = torch.Generator(device="cpu").manual_seed(3000 + rows)
    residual = (torch.randn((rows, 10240), generator=gen) * 0.25).bfloat16().to(device).contiguous()

    expected_norm = reference.grouped_rmsnorm(residual, module.hc_norm.weight, streams=4, eps=1e-6)
    expected_down = torch.nn.functional.linear(expected_norm, module.input_mix_weight_down.weight)
    expected_bottleneck = reference.scaled_silu(expected_down, streams=4)
    expected_logits = torch.nn.functional.linear(expected_bottleneck, module.input_mix_weight_up.weight)
    expected_mixed = reference.gate_mean(expected_norm, expected_logits, streams=4)
    expected_inj = (
        torch.nn.functional.linear(expected_norm, module.block_inject_weight.weight)
        if has_injection
        else None
    )

    with torch.inference_mode(), RecordedPreparationSession(
        device=device,
        checkpoint=f"test-hc-mix-prefill-{rows}-{int(has_injection)}",
        workload_schema="test-hc-mix",
        numerical_policy="bf16",
        autotune_effort="off",
    ) as session:
        scratch = HyperconnectionScratch.allocate(rows, device)
        priming = torch.zeros_like(scratch.normalized)
        hc = PreparedHyperconnection(
            module, scratch, priming_state=priming, session=session, name="hc",
            allow_triton_gate=True,
        )
        hc.functional(session=session)
        session.tune(show_progress=False)

        if torch.cuda.get_device_capability(device) in ((12, 0), (12, 1)) and rows >= 64:
            assert hc.gate.implementation == "triton_bptr_4acc"
        else:
            assert hc.gate.plan is not None

        out_buf = torch.empty((rows, 2560), dtype=torch.bfloat16, device=device)
        inj_buf = torch.empty((rows, 4), dtype=torch.bfloat16, device=device) if has_injection else None

        def run():
            mixed, inj = hc.mix_runtime(residual)
            out_buf.copy_(mixed)
            if inj is not None:
                inj_buf.copy_(inj)

        compiled = aot_forward(run)
        compiled(run)
        torch.testing.assert_close(out_buf, expected_mixed, rtol=2e-2, atol=2e-2)
        if has_injection:
            torch.testing.assert_close(inj_buf, expected_inj, rtol=2e-2, atol=2e-2)


def test_sm120_combine_norm_guard_and_thresholds(monkeypatch):
    """Triton combine_norm rejects SM103 and enforces per-architecture SM120/SM121 token thresholds."""
    from hyperflare_recipes.components.hyperconnection_combine import supports_triton_combine_norm

    device = torch.device("cuda:0")
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _dev: (10, 3))
    assert supports_triton_combine_norm(4096, device, fuse_mlp=False) is False
    assert supports_triton_combine_norm(4096, device, fuse_mlp=True) is False
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _dev: (12, 1))
    assert supports_triton_combine_norm(1023, device, hidden=2560, fuse_mlp=True) is False
    assert supports_triton_combine_norm(1024, device, hidden=2560, fuse_mlp=True) is True
    assert supports_triton_combine_norm(2047, device, hidden=2560, fuse_mlp=False) is False
    assert supports_triton_combine_norm(2048, device, hidden=2560, fuse_mlp=False) is True
    assert supports_triton_combine_norm(2047, device, hidden=2048, fuse_mlp=False) is False
    assert supports_triton_combine_norm(2048, device, hidden=2048, fuse_mlp=False) is True
    assert supports_triton_combine_norm(2047, device, hidden=2048, fuse_mlp=True) is False
    assert supports_triton_combine_norm(2048, device, hidden=2048, fuse_mlp=True) is True
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _dev: (12, 0))
    assert supports_triton_combine_norm(63, device, fuse_mlp=True) is False
    assert supports_triton_combine_norm(64, device, fuse_mlp=True) is True
    assert supports_triton_combine_norm(1023, device, fuse_mlp=False) is False
    assert supports_triton_combine_norm(1024, device, fuse_mlp=False) is True
    assert supports_triton_combine_norm(4096, device, hidden=2048, fuse_mlp=False) is True
    assert supports_triton_combine_norm(4096, device, hidden=2048, fuse_mlp=True) is True
    assert supports_triton_combine_norm(4096, device, hidden=3072, fuse_mlp=False) is True
    assert supports_triton_combine_norm(4096, device, hidden=2304, fuse_mlp=False) is False
    assert supports_triton_combine_norm(4096, device, hidden=2304, fuse_mlp=True) is False
    assert supports_triton_combine_norm(4096, torch.device("cpu"), fuse_mlp=True) is False


@pytest.mark.parametrize("rows", [64, 512, 1024, 2048, 4096])
@pytest.mark.parametrize("fuse_mlp", [False, True])
def test_triton_combine_norm_compiled_parity(rows: int, fuse_mlp: bool):
    _requires_cuda()
    from b12x.norm.hyperconnection import reference
    from ignition.preparation.aot import aot_forward
    from ignition.preparation.tuning import RecordedPreparationSession
    from hyperflare_recipes.recipes.qwen38.hyperconnection import (
        HyperconnectionScratch,
        PreparedHyperconnection,
    )

    device = torch.device("cuda:0")
    first_mod = _make_hc_module(device, has_injection=True, seed=5000 + rows)
    second_mod = _make_hc_module(device, has_injection=True, seed=6000 + rows)
    gen = torch.Generator(device="cpu").manual_seed(7000 + rows + int(fuse_mlp))
    residual = (torch.randn((rows, 10240), generator=gen) * 0.25).bfloat16().to(device).contiguous()
    routed = (torch.randn((rows, 2560), generator=gen) * 0.25).bfloat16().to(device).contiguous()
    shared = (torch.randn((rows, 2560), generator=gen) * 0.25).bfloat16().to(device).contiguous()
    sgate = (torch.randn((rows, 1), generator=gen) * 0.5).bfloat16().to(device).contiguous()
    packed_inj = (torch.randn((rows, 336), generator=gen) * 0.5).bfloat16().to(device).contiguous()
    injection = packed_inj[:, 320:324]

    block = routed + shared * torch.sigmoid(sgate) if fuse_mlp else routed
    expected_comb = reference.combine(residual, block, injection, streams=4)
    expected_norm = reference.grouped_rmsnorm(expected_comb, second_mod.hc_norm.weight, streams=4, eps=1e-6)

    with torch.inference_mode(), RecordedPreparationSession(
        device=device,
        checkpoint=f"test-hc-cn-{rows}-{int(fuse_mlp)}",
        workload_schema="test-hc-cn",
        numerical_policy="bf16",
        autotune_effort="off",
    ) as session:
        scratch = HyperconnectionScratch.allocate(rows, device)
        priming = torch.zeros_like(scratch.normalized)

        # Default allow_triton_combine_norm=False must stay on b12x regardless of row count.
        first_default = PreparedHyperconnection(
            first_mod, scratch, priming_state=priming, session=session, name="first_default",
        )
        second_default = PreparedHyperconnection(
            second_mod, scratch, priming_state=priming, session=session, name="second_default",
        )
        first_default.prepare_combine_norm(
            second_default, priming_state=priming, session=session, name="cn_default",
            fuse_mlp=fuse_mlp,
        )
        assert "combine_norm" in first_default.plans
        assert first_default._triton_combine_norm is None
        assert first_default._triton_combine_norm_mlp is None

        first = PreparedHyperconnection(
            first_mod, scratch, priming_state=priming, session=session, name="first",
            allow_triton_gate=True,
        )
        second = PreparedHyperconnection(
            second_mod, scratch, priming_state=priming, session=session, name="second",
            allow_triton_gate=True,
        )
        first.prepare_combine_norm(
            second, priming_state=priming, session=session, name="cn",
            fuse_mlp=fuse_mlp, allow_triton_combine_norm=True,
        )
        first.functional(session=session)
        second.functional(session=session)
        session.tune(show_progress=False)

        from hyperflare_recipes.components.hyperconnection_combine import supports_triton_combine_norm

        expect_triton = supports_triton_combine_norm(rows, device, hidden=2560, fuse_mlp=fuse_mlp)
        if expect_triton:
            assert "combine_norm" not in first.plans
            if fuse_mlp:
                assert first._triton_combine_norm_mlp is not None
                assert first._triton_combine_norm is None
            else:
                assert first._triton_combine_norm is not None
                assert first._triton_combine_norm_mlp is None
        else:
            assert "combine_norm" in first.plans

        out_comb = torch.empty_like(residual)
        out_norm = torch.empty_like(residual)

        def run():
            if fuse_mlp and first._triton_combine_norm_mlp is not None:
                c, n = first.combine_norm_mlp_runtime(residual, routed, shared, sgate, injection)
            else:
                c, n = first.combine_norm_runtime(residual, block, injection)
            out_comb.copy_(c)
            out_norm.copy_(n)

        aot_forward(run)(run)
        torch.testing.assert_close(out_comb, expected_comb, rtol=2e-2, atol=2e-2)
        torch.testing.assert_close(out_norm, expected_norm, rtol=2e-2, atol=2e-2)


@pytest.mark.parametrize("rows", [512, 2048])
def test_combine_norm_exact_bf16_rounding_compiled(rows: int):
    """FUSE_MLP=True matches unfused routed + shared * sigmoid(gate) bit-for-bit under aot_forward."""
    _requires_cuda()
    from ignition.preparation.aot import aot_forward
    from hyperflare_recipes.components.hyperconnection_combine import (
        launch_combine_norm,
        warmup_combine_norm,
    )

    device = torch.device("cuda:0")
    if torch.cuda.get_device_capability(device) != (12, 0):
        pytest.skip("requires SM120 Triton combine_norm kernel")

    gen = torch.Generator(device=device).manual_seed(9000 + rows)
    state = (torch.randn((rows, 10240), generator=gen, dtype=torch.bfloat16, device=device) * 0.25).contiguous()
    gain = (1.0 + torch.randn(10240, generator=gen, dtype=torch.float32, device=device) * 0.05).contiguous()
    routed = (torch.randn((rows, 2560), generator=gen, dtype=torch.bfloat16, device=device) * 0.25).contiguous()
    shared = (torch.randn((rows, 2560), generator=gen, dtype=torch.bfloat16, device=device) * 0.25).contiguous()
    sgate = (torch.randn((rows, 1), generator=gen, dtype=torch.bfloat16, device=device) * 0.5).contiguous()
    inj = (torch.randn((rows, 336), generator=gen, dtype=torch.bfloat16, device=device) * 0.5)[:, 320:324]
    blk = routed + shared * torch.sigmoid(sgate)

    c_tmp, n_tmp = torch.empty_like(state), torch.empty_like(state)
    g_plain, o_plain = warmup_combine_norm(state, blk, inj, gain, c_tmp, n_tmp, eps=1e-6, fuse_mlp=False)
    g_fused, o_fused = warmup_combine_norm(state, routed, inj, gain, c_tmp, n_tmp, eps=1e-6, fuse_mlp=True)
    out_p = [torch.empty_like(state), torch.empty_like(state)]
    out_f = [torch.empty_like(state), torch.empty_like(state)]

    def run():
        cp, np_ = launch_combine_norm(state, blk, inj, gain, grid=g_plain, options=o_plain)
        cf, nf = launch_combine_norm(
            state, routed, inj, gain, grid=g_fused, options=o_fused,
            shared_projected=shared, shared_gate=sgate,
        )
        out_p[0].copy_(cp)
        out_p[1].copy_(np_)
        out_f[0].copy_(cf)
        out_f[1].copy_(nf)

    aot_forward(run)(run)
    assert torch.equal(out_f[0], out_p[0])
    assert torch.equal(out_f[1], out_p[1])


def test_triton_combine_norm_inactive_zeros_and_live_nan():
    _requires_cuda()
    from hyperflare_recipes.components.hyperconnection_combine import (
        launch_combine_norm,
        warmup_combine_norm,
    )

    device = torch.device("cuda:0")
    if torch.cuda.get_device_capability(device) != (12, 0):
        pytest.skip("requires SM120 Triton combine_norm kernel")

    rows = 128
    gen = torch.Generator(device=device).manual_seed(9191)
    state = (torch.randn((rows, 10240), generator=gen, dtype=torch.bfloat16, device=device) * 0.25).contiguous()
    gain = (1.0 + torch.randn(10240, generator=gen, dtype=torch.float32, device=device) * 0.05).contiguous()
    routed = (torch.randn((rows, 2560), generator=gen, dtype=torch.bfloat16, device=device) * 0.25).contiguous()
    shared = (torch.randn((rows, 2560), generator=gen, dtype=torch.bfloat16, device=device) * 0.25).contiguous()
    sgate = (torch.randn((rows, 1), generator=gen, dtype=torch.bfloat16, device=device) * 0.5).contiguous()
    inj = (torch.randn((rows, 4), generator=gen, dtype=torch.bfloat16, device=device) * 0.5).contiguous()
    state[100:].zero_()
    routed[100:].zero_()
    shared[100:].zero_()
    sgate[100:].zero_()
    routed[7, 42] = float("nan")
    shared[9, 513] = float("nan")

    c_tmp, n_tmp = torch.empty_like(state), torch.empty_like(state)
    grid, options = warmup_combine_norm(state, routed, inj, gain, c_tmp, n_tmp, eps=1e-6, fuse_mlp=True)
    comb, norm = launch_combine_norm(
        state, routed, inj, gain, grid=grid, options=options,
        shared_projected=shared, shared_gate=sgate,
    )
    assert torch.all(comb[100:] == 0) and torch.all(norm[100:] == 0)
    assert torch.isnan(comb[7, 42]).item() and torch.isnan(norm[7, :2560]).all()
    assert torch.isnan(comb[9, 513]).item() and torch.isnan(norm[9, :2560]).all()
    assert torch.isfinite(comb[:7]).all() and torch.isfinite(comb[10:100]).all()


def test_combine_norm_single_row_following_stays_on_b12x():
    """Single-row following mixer (last_layer_single_row_tail) keeps b12x combine_norm."""
    _requires_cuda()
    from ignition.preparation.tuning import RecordedPreparationSession
    from hyperflare_recipes.recipes.qwen38.hyperconnection import (
        HyperconnectionScratch,
        PreparedHyperconnection,
    )

    device = torch.device("cuda:0")
    first_mod = _make_hc_module(device, has_injection=True, seed=9201)
    second_mod = _make_hc_module(device, has_injection=True, seed=9202)
    with torch.inference_mode(), RecordedPreparationSession(
        device=device,
        checkpoint="test-hc-cn-tail1",
        workload_schema="test-hc-cn-tail1",
        numerical_policy="bf16",
        autotune_effort="off",
    ) as session:
        full_scratch = HyperconnectionScratch.allocate(2048, device)
        tail_scratch = full_scratch.rows(1)
        full_priming = torch.zeros_like(full_scratch.normalized)
        tail_priming = full_priming[:1]
        first = PreparedHyperconnection(
            first_mod, full_scratch, priming_state=full_priming, session=session, name="first",
            allow_triton_gate=True,
        )
        following = PreparedHyperconnection(
            second_mod, tail_scratch, priming_state=tail_priming, session=session, name="following",
            allow_triton_gate=True,
        )
        first.prepare_combine_norm(
            following, priming_state=tail_priming, session=session, name="cn_tail1",
            allow_triton_combine_norm=True,
        )
        assert "combine_norm" in first.plans
        assert first._triton_combine_norm is None
        assert first._triton_combine_norm_mlp is None


def test_prepared_moe_parts_runtime_preserves_num_valid_tokens():
    """PreparedQwenMoe.parts_runtime forwards num_valid_tokens and matches finish_runtime."""
    from types import SimpleNamespace
    from hyperflare_recipes.recipes.qwen38.moe import PreparedQwenMoe, PreparedSharedExpert

    seen = {}
    class FakeExperts:
        reduces_into_shared = False

        def __call__(self, src, ids, weights, *, num_valid_tokens=None):
            seen["experts_num_valid_tokens"] = num_valid_tokens
            return src * 2.0

    moe = PreparedQwenMoe.__new__(PreparedQwenMoe)
    moe.concurrent_shared = None
    moe.experts = FakeExperts()
    moe.shared = SimpleNamespace(
        project_runtime=lambda src: (src * 3.0, torch.full((src.shape[0], 1), 0.5, dtype=src.dtype)),
        finish_runtime=PreparedSharedExpert.finish_runtime,
    )
    moe.router_projection = lambda src: src
    def fake_routing(logits, **kwargs):
        seen.update(kwargs)
        return SimpleNamespace(ids=torch.zeros((logits.shape[0], 1), dtype=torch.int32),
                               weights=torch.ones((logits.shape[0], 1), dtype=torch.float32))
    moe.routing = fake_routing

    src = torch.randn((4, 8), dtype=torch.bfloat16)
    valid = torch.tensor([2], dtype=torch.int32)
    routed, projected, gate = moe.parts_runtime(src, num_valid_tokens=valid)
    assert seen["num_valid_tokens"] is valid
    assert seen["experts_num_valid_tokens"] is valid
    expected = moe(src, num_valid_tokens=valid)
    assert torch.equal(PreparedSharedExpert.finish_runtime(projected, gate, routed), expected)


def test_prepared_moe_parts_runtime_with_concurrent_shared_cuda():
    """PreparedQwenMoe.parts_runtime matches canonical execution when ConcurrentSharedExpert is active."""
    _requires_cuda()
    from hyperflare_recipes.recipes.qwen38.moe import PreparedQwenMoe, PreparedSharedExpert, QwenMoeScratch
    from ignition.preparation.aot import aot_forward
    from ignition.preparation.scratch import ScratchArena
    from ignition.preparation.tuning import RecordedPreparationSession
    from tests.recipes.test_qwen38_pipelined_prefill_cuda import _make_nvfp4_moe_weights

    device = torch.device("cuda:0")
    tokens = 64
    live = 37
    weights = _make_nvfp4_moe_weights(device, world=1, seed=713, rank=0)
    gen = torch.Generator(device=device).manual_seed(719)
    src = (torch.randn((tokens, 2560), generator=gen, device=device) * 0.2).bfloat16().contiguous()
    src[live:].zero_()
    num_valid = torch.tensor([live], dtype=torch.int32, device=device)
    scratch = QwenMoeScratch.allocate(tokens, device, intermediate=640)

    session = RecordedPreparationSession(
        device=device,
        checkpoint="test_moe_parts_concurrent",
        workload_schema="test_moe_parts_concurrent",
        numerical_policy="default",
        autotune_effort="off",
    )
    with session:
        arena = ScratchArena(device, overlap=True)
        session.register_scratch(arena)
        moe = PreparedQwenMoe(
            src, weights, session=session, name="moe_overlap", scratch=scratch,
            workspace=arena, projection_workspace=arena, prefill=True, num_valid_tokens=num_valid,
        )
        assert moe.concurrent_shared is not None
        moe.functional(session=session)
        session.tune(show_progress=False)
        arena.release_preparation()

        out_parts = torch.empty((tokens, 2560), dtype=torch.bfloat16, device=device)
        out_ref = torch.empty((tokens, 2560), dtype=torch.bfloat16, device=device)

        def run_parts():
            routed, projected, gate = moe.parts_runtime(src, num_valid_tokens=num_valid)
            out_parts.copy_(PreparedSharedExpert.finish_runtime(projected, gate, routed))

        def run_ref():
            out_ref.copy_(moe(src, num_valid_tokens=num_valid))

        aot_forward(run_parts)(run_parts)
        aot_forward(run_ref)(run_ref)
        torch.testing.assert_close(out_parts[:live], out_ref[:live], rtol=2e-2, atol=2e-2)
        assert torch.all(out_parts[live:] == 0)


def test_sm120_tiled_combine_down_guard_and_thresholds(monkeypatch):
    """Tiled combine_down rejects SM103, enforces SM121 rank-256/320 (tokens >= 4096), SM120 (> 4096), and matching shapes."""
    from hyperflare_recipes.components.hyperconnection_combine import supports_tiled_combine_down

    device = torch.device("cuda:0")
    down_336 = torch.empty((336, 10240), dtype=torch.bfloat16)
    down_320 = torch.empty((320, 10240), dtype=torch.bfloat16)
    down_260 = torch.empty((260, 8192), dtype=torch.bfloat16)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _dev: (10, 3))
    assert supports_tiled_combine_down(8192, 8192, 320, down_336, device, has_next_injection=True) is False
    assert supports_tiled_combine_down(8192, 8192, 256, down_260, device, has_next_injection=True) is False
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _dev: (12, 1))
    assert supports_tiled_combine_down(4095, 4095, 320, down_336, device, has_next_injection=True) is False
    assert supports_tiled_combine_down(4096, 4096, 320, down_336, device, has_next_injection=True) is True
    assert supports_tiled_combine_down(8192, 8192, 320, down_336, device, has_next_injection=True) is True
    assert supports_tiled_combine_down(4096, 4096, 256, down_260, device, has_next_injection=True) is True
    assert supports_tiled_combine_down(8192, 8192, 256, down_260, device, has_next_injection=True) is True
    assert supports_tiled_combine_down(
        8192, 8192, 384, torch.empty((388, 12288), dtype=torch.bfloat16), device, has_next_injection=True
    ) is False
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _dev: (12, 0))
    assert supports_tiled_combine_down(4096, 4096, 320, down_336, device, has_next_injection=True) is False
    assert supports_tiled_combine_down(4097, 4097, 320, down_336, device, has_next_injection=True) is True
    assert supports_tiled_combine_down(8192, 1, 320, down_336, device, has_next_injection=True) is False
    assert supports_tiled_combine_down(8192, 8192, 160, down_336, device, has_next_injection=True) is False
    assert supports_tiled_combine_down(8192, 8192, 320, down_320, device, has_next_injection=True) is False
    assert supports_tiled_combine_down(8192, 8192, 320, down_320, device, has_next_injection=False) is True
    down_272 = torch.empty((272, 8192), dtype=torch.bfloat16)
    down_256 = torch.empty((256, 8192), dtype=torch.bfloat16)
    assert supports_tiled_combine_down(8192, 8192, 256, down_272, device, has_next_injection=True) is True
    assert supports_tiled_combine_down(8192, 8192, 256, down_256, device, has_next_injection=True) is False
    assert supports_tiled_combine_down(8192, 8192, 256, down_256, device, has_next_injection=False) is True
    assert supports_tiled_combine_down(8192, 8192, 256, down_272, device, has_next_injection=True, hidden=2560) is False
    assert supports_tiled_combine_down(8192, 8192, 320, down_336, torch.device("cpu"), has_next_injection=True) is False


@pytest.mark.parametrize("tokens", [4100, 8192])
@pytest.mark.parametrize("fuse_mlp", [False, True])
@pytest.mark.parametrize("has_next_inj", [True, False])
def test_tiled_combine_down_silu_compiled_parity(tokens: int, fuse_mlp: bool, has_next_inj: bool):
    _requires_cuda()
    from b12x.norm.hyperconnection import reference
    from ignition.preparation.aot import aot_forward
    from hyperflare_recipes.components.hyperconnection_combine import (
        launch_combine_norm,
        launch_tiled_combine_down,
        warmup_combine_norm,
        warmup_tiled_combine_down,
    )

    device = torch.device("cuda:0")
    if torch.cuda.get_device_capability(device) != (12, 0):
        pytest.skip("requires SM120 fused tiled combine_norm + down kernel")

    gen = torch.Generator(device=device).manual_seed(707 + tokens + int(fuse_mlp) * 10 + int(has_next_inj))
    state = (torch.randn((tokens, 10240), generator=gen, device=device) * 0.2).bfloat16().contiguous()
    routed = (torch.randn((tokens, 2560), generator=gen, device=device) * 0.2).bfloat16().contiguous()
    shared = (torch.randn((tokens, 2560), generator=gen, device=device) * 0.2).bfloat16().contiguous()
    sgate_full = (torch.randn((tokens, 4), generator=gen, device=device) * 0.5).bfloat16().contiguous()
    sgate = sgate_full[:, :1]
    inj_full = (torch.randn((tokens, 336), generator=gen, device=device) * 0.5).bfloat16().contiguous()
    inj = inj_full[:, 320:324]
    gain = (1.0 + torch.randn(10240, generator=gen, device=device) * 0.05).float().contiguous()
    down_rows = 336 if has_next_inj else 320
    down_w = (torch.randn((down_rows, 10240), generator=gen, device=device) * 0.01).bfloat16().contiguous()

    blk = routed + shared * torch.sigmoid(sgate) if fuse_mlp else routed
    c_tmp, n_tmp = torch.empty_like(state), torch.empty_like(state)
    bn_tmp = torch.empty((tokens, 320), dtype=torch.bfloat16, device=device)

    cn_grid, cn_opts = warmup_combine_norm(state, blk, inj, gain, c_tmp, n_tmp, eps=1e-6, fuse_mlp=False)
    ref_comb, ref_norm = launch_combine_norm(state, blk, inj, gain, grid=cn_grid, options=cn_opts)
    ref_down = torch.nn.functional.linear(ref_norm, down_w)
    ref_bn = reference.scaled_silu(ref_down[:, :320].contiguous(), streams=4)
    ref_inj = ref_down[:, 320:324].contiguous() if has_next_inj else None

    spec = warmup_tiled_combine_down(
        state, routed if fuse_mlp else blk, inj, gain, down_w, c_tmp, n_tmp, bn_tmp,
        eps=1e-6, has_next_injection=has_next_inj, fuse_mlp=fuse_mlp,
    )
    assert spec[1]["CHECK_M"] is (tokens % 64 != 0)
    out_comb = torch.empty_like(state)
    out_norm = torch.empty_like(state)
    out_bn = torch.empty((tokens, 320), dtype=torch.bfloat16, device=device)
    out_inj = torch.empty((tokens, 4), dtype=torch.bfloat16, device=device) if has_next_inj else None

    def run():
        c, n, bn, ni = launch_tiled_combine_down(
            state, routed if fuse_mlp else blk, inj, gain, down_w, spec=spec,
            shared_projected=shared if fuse_mlp else None,
            shared_gate=sgate if fuse_mlp else None,
        )
        out_comb.copy_(c)
        out_norm.copy_(n)
        out_bn.copy_(bn)
        if ni is not None:
            out_inj.copy_(ni)

    aot_forward(run)(run)
    assert torch.equal(out_comb, ref_comb)
    norm_rel = (out_norm.float() - ref_norm.float()).norm() / ref_norm.float().norm().clamp(min=1e-8)
    bn_rel = (out_bn.float() - ref_bn.float()).norm() / ref_bn.float().norm().clamp(min=1e-8)
    assert norm_rel < 1e-4, f"norm_rel={norm_rel}"
    assert bn_rel < 2e-3, f"bn_rel={bn_rel}"
    if has_next_inj:
        inj_rel = (out_inj.float() - ref_inj.float()).norm() / ref_inj.float().norm().clamp(min=1e-8)
        assert inj_rel < 2e-3, f"inj_rel={inj_rel}"

    if fuse_mlp:
        # Bit-exact BF16 rounding parity between FUSE_MLP=True and unfused FUSE_MLP=False.
        spec_plain = warmup_tiled_combine_down(
            state, blk, inj, gain, down_w, c_tmp, n_tmp, bn_tmp,
            eps=1e-6, has_next_injection=has_next_inj, fuse_mlp=False,
        )
        p_comb, p_norm, p_bn, p_inj = launch_tiled_combine_down(
            state, blk, inj, gain, down_w, spec=spec_plain,
        )
        assert torch.equal(out_comb, p_comb)
        assert torch.equal(out_norm, p_norm)
        assert torch.equal(out_bn, p_bn)
        if has_next_inj:
            assert torch.equal(out_inj, p_inj)


@pytest.mark.parametrize("fuse_mlp", [False, True])
@pytest.mark.parametrize("has_next_inj", [True, False])
def test_prepared_hyperconnection_tiled_combine_mix_early_return_and_parity(fuse_mlp: bool, has_next_inj: bool):
    _requires_cuda()
    from ignition.preparation.aot import aot_forward
    from ignition.preparation.tuning import RecordedPreparationSession
    from hyperflare_recipes.recipes.qwen38.hyperconnection import (
        HyperconnectionScratch,
        PreparedHyperconnection,
    )

    device = torch.device("cuda:0")
    if torch.cuda.get_device_capability(device) != (12, 0):
        pytest.skip("requires SM120 fused tiled combine_norm + down kernel")

    rows = 4100
    first_mod = _make_hc_module(device, has_injection=True, seed=8100 + int(fuse_mlp))
    second_mod = _make_hc_module(device, has_injection=has_next_inj, seed=8200 + int(has_next_inj))
    gen = torch.Generator(device="cpu").manual_seed(8300 + int(fuse_mlp) * 2 + int(has_next_inj))
    residual = (torch.randn((rows, 10240), generator=gen) * 0.2).bfloat16().to(device).contiguous()
    routed = (torch.randn((rows, 2560), generator=gen) * 0.2).bfloat16().to(device).contiguous()
    shared = (torch.randn((rows, 2560), generator=gen) * 0.2).bfloat16().to(device).contiguous()
    sgate = (torch.randn((rows, 1), generator=gen) * 0.5).bfloat16().to(device).contiguous()
    packed_inj = (torch.randn((rows, 336), generator=gen) * 0.5).bfloat16().to(device).contiguous()
    injection = packed_inj[:, 320:324]
    block = routed + shared * torch.sigmoid(sgate) if fuse_mlp else routed

    with torch.inference_mode(), RecordedPreparationSession(
        device=device,
        checkpoint=f"test-hc-tiled-mix-{int(fuse_mlp)}-{int(has_next_inj)}",
        workload_schema="test-hc-tiled-mix",
        numerical_policy="bf16",
        autotune_effort="off",
    ) as session:
        scratch = HyperconnectionScratch.allocate(rows, device)
        priming = torch.zeros_like(scratch.normalized)

        # allow_combine_mix=False (default) keeps separate combine_norm + mix_runtime.
        ref_first = PreparedHyperconnection(
            first_mod, scratch, priming_state=priming, session=session, name="ref_first",
            allow_triton_gate=True,
        )
        ref_second = PreparedHyperconnection(
            second_mod, scratch, priming_state=priming, session=session, name="ref_second",
            allow_triton_gate=True,
        )
        ref_first.prepare_combine_norm(
            ref_second, priming_state=priming, session=session, name="ref_cn",
            fuse_mlp=fuse_mlp, allow_triton_combine_norm=True,
        )
        assert not ref_first.has_combine_mix and not ref_first.has_combine_mix_mlp
        assert (ref_first._triton_combine_norm_mlp if fuse_mlp else ref_first._triton_combine_norm) is not None

        # allow_combine_mix=True selects tiled combine_down and returns early without combine_norm.
        first = PreparedHyperconnection(
            first_mod, scratch, priming_state=priming, session=session, name="first",
            allow_triton_gate=True,
        )
        second = PreparedHyperconnection(
            second_mod, scratch, priming_state=priming, session=session, name="second",
            allow_triton_gate=True,
        )
        first.prepare_combine_norm(
            second, priming_state=priming, session=session, name="cn",
            fuse_mlp=fuse_mlp, allow_triton_combine_norm=True, allow_combine_mix=True,
        )
        assert "combine_norm" not in first.plans
        assert first._triton_combine_norm is None
        assert first._triton_combine_norm_mlp is None
        assert first.has_combine_mix_mlp is fuse_mlp
        assert first.has_combine_mix is (not fuse_mlp)

        for hc_op in (ref_first, ref_second, first, second):
            hc_op.functional(session=session)
        session.tune(show_progress=False)

        ref_c, ref_n = (
            ref_first.combine_norm_mlp_runtime(residual, routed, shared, sgate, injection)
            if fuse_mlp
            else ref_first.combine_norm_runtime(residual, block, injection)
        )
        ref_mixed, ref_next_inj = ref_second.mix_runtime(ref_c, ref_n)

        out_c = torch.empty_like(residual)
        out_m = torch.empty((rows, 2560), dtype=torch.bfloat16, device=device)
        out_i = torch.empty((rows, 4), dtype=torch.bfloat16, device=device) if has_next_inj else None

        def run():
            if fuse_mlp:
                c, m, ni = first.combine_mix_mlp_runtime(residual, routed, shared, sgate, injection)
            else:
                c, m, ni = first.combine_mix_runtime(residual, block, injection)
            out_c.copy_(c)
            out_m.copy_(m)
            if ni is not None:
                out_i.copy_(ni)

        aot_forward(run)(run)
        assert torch.equal(out_c, ref_c)
        torch.testing.assert_close(out_m, ref_mixed, rtol=2e-2, atol=2e-2)
        if has_next_inj:
            torch.testing.assert_close(out_i, ref_next_inj, rtol=2e-2, atol=2e-2)


def test_tiled_combine_down_inactive_zeros_and_live_nan():
    _requires_cuda()
    from hyperflare_recipes.components.hyperconnection_combine import (
        launch_tiled_combine_down,
        warmup_tiled_combine_down,
    )

    device = torch.device("cuda:0")
    if torch.cuda.get_device_capability(device) != (12, 0):
        pytest.skip("requires SM120 fused tiled combine_norm + down kernel")

    tokens = 4100
    gen = torch.Generator(device=device).manual_seed(9393)
    state = (torch.randn((tokens, 10240), generator=gen, device=device) * 0.2).bfloat16().contiguous()
    routed = (torch.randn((tokens, 2560), generator=gen, device=device) * 0.2).bfloat16().contiguous()
    shared = (torch.randn((tokens, 2560), generator=gen, device=device) * 0.2).bfloat16().contiguous()
    sgate = (torch.randn((tokens, 1), generator=gen, device=device) * 0.5).bfloat16().contiguous()
    inj = (torch.randn((tokens, 4), generator=gen, device=device) * 0.5).bfloat16().contiguous()
    gain = (1.0 + torch.randn(10240, generator=gen, device=device) * 0.05).float().contiguous()
    down_w = (torch.randn((336, 10240), generator=gen, device=device) * 0.01).bfloat16().contiguous()
    state[4090:].zero_()
    routed[4090:].zero_()
    shared[4090:].zero_()
    sgate[4090:].zero_()
    routed[13, 77] = float("nan")

    c_tmp, n_tmp = torch.empty_like(state), torch.empty_like(state)
    bn_tmp = torch.empty((tokens, 320), dtype=torch.bfloat16, device=device)
    spec = warmup_tiled_combine_down(
        state, routed, inj, gain, down_w, c_tmp, n_tmp, bn_tmp,
        eps=1e-6, has_next_injection=True, fuse_mlp=True,
    )
    comb, norm, bn, next_inj = launch_tiled_combine_down(
        state, routed, inj, gain, down_w, spec=spec,
        shared_projected=shared, shared_gate=sgate,
    )
    assert torch.all(comb[4090:] == 0) and torch.all(norm[4090:] == 0)
    assert torch.all(bn[4090:] == 0) and torch.all(next_inj[4090:] == 0)
    assert torch.isnan(comb[13, 77]).item()
    assert torch.isnan(bn[13]).all() and torch.isnan(next_inj[13]).all()
    assert torch.isfinite(comb[:13]).all() and torch.isfinite(comb[14:4090]).all()
