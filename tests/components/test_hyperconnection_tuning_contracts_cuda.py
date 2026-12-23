# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CUDA parity, autotuning, aot_forward, and CUDAGraph tests for hyperconnection TuningContracts."""

from __future__ import annotations

from dataclasses import replace
import gc
import os
import weakref

import pytest
import torch

CUDA = pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1" or not torch.cuda.is_available(),
    reason="requires FLARE_RUN_CUDA_TESTS=1 and a CUDA device",
)


def _require_sm12x() -> torch.device:
    if os.environ.get("FLARE_RUN_CUDA_TESTS") != "1":
        pytest.skip("requires FLARE_RUN_CUDA_TESTS=1")
    if not torch.cuda.is_available():
        pytest.skip("requires a CUDA device")
    device = torch.device("cuda", 0)
    if torch.cuda.get_device_capability(device) not in ((12, 0), (12, 1)):
        pytest.skip("requires SM120 or SM121 GPU")
    return device


def _ref_rmsnorm_grouped_fp32(x: torch.Tensor, gain: torch.Tensor, *, hidden: int, eps: float) -> torch.Tensor:
    xf = x.float().view(-1, 4, hidden)
    inv_rms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (xf * inv_rms * gain.float().view(1, 4, hidden)).flatten(1).to(torch.bfloat16)


def _ref_combine_norm_fp32(
    state: torch.Tensor,
    block_output: torch.Tensor,
    injection_logits: torch.Tensor,
    norm_gain: torch.Tensor,
    *,
    hidden: int,
    eps: float,
    shared_projected: torch.Tensor | None = None,
    shared_gate: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if shared_projected is not None and shared_gate is not None:
        sg = torch.sigmoid(shared_gate.float()).to(torch.bfloat16).float()
        blk = (block_output.float() + (shared_projected.float() * sg).to(torch.bfloat16).float()).to(torch.bfloat16).float()
    else:
        blk = block_output.float()
    scale = 2.0 * torch.sigmoid(injection_logits.float() * 0.25)
    combined = (state.float().view(-1, 4, hidden) + scale.unsqueeze(-1) * blk.unsqueeze(1)).flatten(1).to(torch.bfloat16)
    cf = combined.float().view(-1, 4, hidden)
    inv_rms = torch.rsqrt(cf.pow(2).mean(dim=-1) + eps)
    normalized = (cf * inv_rms.unsqueeze(-1) * norm_gain.float().view(1, 4, hidden)).flatten(1).to(torch.bfloat16)
    return combined, normalized, inv_rms


def _ref_gate_fp32(bottleneck: torch.Tensor, weight: torch.Tensor, normalized: torch.Tensor, *, hidden: int) -> torch.Tensor:
    logits = (bottleneck.float() @ weight.float().t()).to(torch.bfloat16).float().view(-1, 4, hidden)
    gates = torch.sigmoid(logits).to(torch.bfloat16).float()
    norm = normalized.float().view(-1, 4, hidden)
    prod = (gates * norm).to(torch.bfloat16).float()
    return (prod.sum(dim=1) * 0.25).to(torch.bfloat16)


@CUDA
@torch.inference_mode()
@pytest.mark.parametrize("hidden,rank,rows", [(2048, 256, 256), (2560, 320, 512), (3072, 384, 512)])
@pytest.mark.parametrize("effort", ["off", "default"])
def test_hyperconnection_gate_contract_cuda_parity_aot_and_cudagraph(
    hidden: int, rank: int, rows: int, effort: str
):
    device = _require_sm12x()
    from ignition.preparation.aot import aot_forward
    from ignition.preparation.tuning import RecordedPreparationSession
    from hyperflare_recipes.components.hyperconnection_gate import (
        HYPERCONNECTION_GATE_CONTRACT,
        PreparedHyperconnectionGate,
    )

    gen = torch.Generator(device="cpu").manual_seed(1700 + hidden + rank + rows)
    weight = (torch.randn((4 * hidden, rank), generator=gen) * 0.05).bfloat16().to(device).contiguous()
    bottleneck = (torch.randn((rows, rank), generator=gen) * 0.5).bfloat16().to(device).contiguous()
    normalized = (torch.randn((rows, 4 * hidden), generator=gen) * 0.5).bfloat16().to(device).contiguous()
    expected = _ref_gate_fp32(bottleneck, weight, normalized, hidden=hidden)

    with RecordedPreparationSession(
        device=device,
        checkpoint=f"test-hc-gate-contract-{hidden}-{rank}-{rows}-{effort}",
        workload_schema="test-hc-gate-contract",
        numerical_policy="bf16",
        autotune_effort=effort,
    ) as session:
        src_ex = torch.zeros((rows, rank), dtype=torch.bfloat16, device=device)
        norm_ex = torch.zeros((rows, 4 * hidden), dtype=torch.bfloat16, device=device)
        out_ex = torch.zeros((rows, hidden), dtype=torch.bfloat16, device=device)
        ws_ex = torch.zeros((rows, 4 * hidden), dtype=torch.bfloat16, device=device)
        gate = PreparedHyperconnectionGate(
            src_ex, weight, norm_ex, out_ex, ws_ex,
            session=session, name="gate", allow_triton_gate=True,
        )
        assert gate.plan is not None and gate.plan.contract is HYPERCONNECTION_GATE_CONTRACT
        gate.functional(session=session)
        session.tune(show_progress=False)

        eager = gate(bottleneck, normalized)
        torch.testing.assert_close(eager, expected, rtol=2e-2, atol=2e-2)

        out_aot = torch.full_like(expected, float("nan"))

        def run():
            out_aot.copy_(gate(bottleneck, normalized))

        aot_forward(run)(run)
        torch.testing.assert_close(out_aot, eager, rtol=0.0, atol=0.0)

        out_cg = torch.full_like(expected, float("nan"))
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out_cg.copy_(gate(bottleneck, normalized))
        graph.replay()
        torch.cuda.synchronize(device)
        torch.testing.assert_close(out_cg, eager, rtol=0.0, atol=0.0)


@CUDA
@torch.inference_mode()
@pytest.mark.parametrize("rows,hidden", [(1024, 2048), (2048, 2560)])
@pytest.mark.parametrize("fuse_mlp", [False, True])
@pytest.mark.parametrize("effort", ["off", "default"])
def test_combine_norm_contract_cuda_parity_inplace_and_aot(
    rows: int, hidden: int, fuse_mlp: bool, effort: str
):
    device = _require_sm12x()
    from ignition.preparation.aot import aot_forward
    from ignition.preparation.tuning import RecordedPreparationSession
    from hyperflare_recipes.components.hyperconnection_combine import (
        COMBINE_NORM_CONTRACT,
        CombineNormBenchmarkInputs,
        CombineNormQuery,
        launch_combine_norm_plan,
        plan_combine_norm,
    )

    gen = torch.Generator(device="cpu").manual_seed(2900 + rows + hidden + int(fuse_mlp))
    state = (torch.randn((rows, 4 * hidden), generator=gen) * 0.2).bfloat16().to(device).contiguous()
    block = (torch.randn((rows, hidden), generator=gen) * 0.2).bfloat16().to(device).contiguous()
    shared = (torch.randn((rows, hidden), generator=gen) * 0.2).bfloat16().to(device).contiguous()
    sgate = (torch.randn((rows, 1), generator=gen) * 0.5).bfloat16().to(device).contiguous()
    inj = (torch.randn((rows, 4), generator=gen) * 0.5).bfloat16().to(device).contiguous()
    gain = (1.0 + torch.randn((4 * hidden,), generator=gen) * 0.05).float().to(device).contiguous()

    ref_c, ref_n, _ = _ref_combine_norm_fp32(
        state, block, inj, gain, hidden=hidden, eps=1e-6,
        shared_projected=shared if fuse_mlp else None,
        shared_gate=sgate if fuse_mlp else None,
    )

    query = CombineNormQuery(tokens=rows, hidden=hidden, streams=4, fuse_mlp=fuse_mlp, eps=1e-6)
    with RecordedPreparationSession(
        device=device,
        checkpoint=f"test-hc-cn-contract-{rows}-{hidden}-{int(fuse_mlp)}-{effort}",
        workload_schema="test-hc-cn-contract",
        numerical_policy="bf16",
        autotune_effort=effort,
    ) as session:
        plan = plan_combine_norm(query, device=device)
        assert plan.contract is COMBINE_NORM_CONTRACT
        bench = CombineNormBenchmarkInputs(query, device)
        session.declare((
            plan.request(
                name="cn",
                prepare_call=lambda st: replace(bench.call(st, gain), owners=()),
                benchmark_call=lambda st: bench.call(st, gain),
            ),
        ))
        session.tune(show_progress=False)
        scratch_layout = tuple((tuple(spec.shape), spec.dtype) for spec in plan.scratch_specs())

        # Out-of-place via aot_forward (pre-filled with NaN).
        out_c = torch.full_like(state, float("nan"))
        out_n = torch.full_like(state, float("nan"))

        def run():
            c, n = launch_combine_norm_plan(
                state, block, inj, gain,
                plan=plan, query=query, scratch_layout=scratch_layout,
                shared_projected=shared if fuse_mlp else None,
                shared_gate=sgate if fuse_mlp else None,
                out_combined=out_c, out_normalized=out_n,
            )
            assert c is out_c and n is out_n

        aot_forward(run)(run)
        torch.testing.assert_close(out_c, ref_c, rtol=1e-2, atol=2e-2)
        torch.testing.assert_close(out_n, ref_n, rtol=2e-2, atol=2e-2)

        # In-place combined carry (out_combined is state_in) via aot_forward.
        state_ip = state.clone()
        norm_ip = torch.full_like(state, float("nan"))

        def run_inplace():
            launch_combine_norm_plan(
                state_ip, block, inj, gain,
                plan=plan, query=query, scratch_layout=scratch_layout,
                shared_projected=shared if fuse_mlp else None,
                shared_gate=sgate if fuse_mlp else None,
                out_combined=state_ip, out_normalized=norm_ip,
            )

        aot_forward(run_inplace)(run_inplace)
        torch.testing.assert_close(state_ip, out_c, rtol=0.0, atol=0.0)
        torch.testing.assert_close(norm_ip, out_n, rtol=0.0, atol=0.0)


@CUDA
@torch.inference_mode()
@pytest.mark.parametrize("hidden,lowrank,write_normalized", [(2560, 320, False), (2048, 256, False), (2560, 320, True)])
@pytest.mark.parametrize("fuse_mlp", [False, True])
@pytest.mark.parametrize("effort", ["off", "default"])
def test_tiled_combine_down_contract_cuda_parity_aot_and_cudagraph(
    hidden: int, lowrank: int, write_normalized: bool, fuse_mlp: bool, effort: str
):
    device = _require_sm12x()
    from ignition.preparation.aot import aot_forward
    from ignition.preparation.tuning import RecordedPreparationSession
    from hyperflare_recipes.components.hyperconnection_combine import (
        TILED_COMBINE_DOWN_CONTRACT,
        TiledCombineDownBenchmarkInputs,
        TiledCombineDownQuery,
        launch_tiled_combine_down_plan,
        plan_tiled_combine_down,
    )

    rows = 4096
    down_rows = ((lowrank + 4 + 15) // 16) * 16
    gen = torch.Generator(device="cpu").manual_seed(4100 + hidden + lowrank + int(write_normalized) + int(fuse_mlp))
    state = (torch.randn((rows, 4 * hidden), generator=gen) * 0.2).bfloat16().to(device).contiguous()
    block = (torch.randn((rows, hidden), generator=gen) * 0.2).bfloat16().to(device).contiguous()
    shared = (torch.randn((rows, hidden), generator=gen) * 0.2).bfloat16().to(device).contiguous()
    sgate = (torch.randn((rows, 1), generator=gen) * 0.5).bfloat16().to(device).contiguous()
    inj = (torch.randn((rows, 4), generator=gen) * 0.5).bfloat16().to(device).contiguous()
    gain = (1.0 + torch.randn((4 * hidden,), generator=gen) * 0.05).float().to(device).contiguous()
    down_w = (torch.randn((down_rows, 4 * hidden), generator=gen) * 0.01).bfloat16().to(device).contiguous()

    ref_c, ref_n, ref_ir = _ref_combine_norm_fp32(
        state, block, inj, gain, hidden=hidden, eps=1e-6,
        shared_projected=shared if fuse_mlp else None,
        shared_gate=sgate if fuse_mlp else None,
    )
    ref_proj = (ref_n.float() @ down_w[: lowrank + 4].float().t()).to(torch.bfloat16)
    ref_s = (ref_proj[:, :lowrank].float() * 0.25).to(torch.bfloat16).float()
    ref_bot = (ref_s * torch.sigmoid(ref_s)).to(torch.bfloat16)
    ref_ni = ref_proj[:, lowrank : lowrank + 4].contiguous()

    query = TiledCombineDownQuery(
        tokens=rows, hidden=hidden, lowrank=lowrank, down_rows=down_rows,
        streams=4, has_next_injection=True, fuse_mlp=fuse_mlp,
        write_normalized=write_normalized, eps=1e-6,
    )
    with RecordedPreparationSession(
        device=device,
        checkpoint=f"test-hc-tiled-{hidden}-{lowrank}-{int(write_normalized)}-{int(fuse_mlp)}-{effort}",
        workload_schema="test-hc-tiled",
        numerical_policy="bf16",
        autotune_effort=effort,
    ) as session:
        plan = plan_tiled_combine_down(query, device=device)
        assert plan.contract is TILED_COMBINE_DOWN_CONTRACT
        bench = TiledCombineDownBenchmarkInputs(query, device)
        session.declare((
            plan.request(
                name="tiled",
                prepare_call=lambda st: replace(bench.call(st, gain, down_w), owners=()),
                benchmark_call=lambda st: bench.call(st, gain, down_w),
            ),
        ))
        session.tune(show_progress=False)
        tactic = plan.prepared.selection.config.tactic
        scratch_layout = tuple((tuple(spec.shape), spec.dtype) for spec in plan.scratch_specs())

        out_c = torch.full_like(ref_c, float("nan"))
        out_aux = torch.full_like(ref_n if write_normalized else ref_ir, float("nan"))
        out_bot = torch.full_like(ref_bot, float("nan"))
        out_ni = torch.full_like(ref_ni, float("nan"))

        def run():
            c, aux, bot, ni = launch_tiled_combine_down_plan(
                state, block, inj, gain, down_w,
                plan=plan, query=query, scratch_layout=scratch_layout, tactic=tactic,
                shared_projected=shared if fuse_mlp else None,
                shared_gate=sgate if fuse_mlp else None,
            )
            out_c.copy_(c)
            out_aux.copy_(aux)
            out_bot.copy_(bot)
            out_ni.copy_(ni)

        aot_forward(run)(run)
        torch.testing.assert_close(out_c, ref_c, rtol=1e-2, atol=2e-2)
        torch.testing.assert_close(out_aux, ref_n if write_normalized else ref_ir, rtol=2e-2, atol=2e-2)
        torch.testing.assert_close(out_bot, ref_bot, rtol=2e-2, atol=2e-2)
        torch.testing.assert_close(out_ni, ref_ni, rtol=2e-2, atol=2e-2)

        # Verify CUDA Graph capture and replay (including cooperative PC when selected).
        cg_c = torch.full_like(ref_c, float("nan"))
        cg_bot = torch.full_like(ref_bot, float("nan"))
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            c, _aux, bot, _ni = launch_tiled_combine_down_plan(
                state, block, inj, gain, down_w,
                plan=plan, query=query, scratch_layout=scratch_layout, tactic=tactic,
                shared_projected=shared if fuse_mlp else None,
                shared_gate=sgate if fuse_mlp else None,
            )
            cg_c.copy_(c)
            cg_bot.copy_(bot)
        graph.replay()
        torch.cuda.synchronize(device)
        torch.testing.assert_close(cg_c, out_c, rtol=0.0, atol=0.0)
        torch.testing.assert_close(cg_bot, out_bot, rtol=0.0, atol=0.0)


@CUDA
@torch.inference_mode()
def test_tiled_combine_down_pc_40sm_portability_cuda():
    device = _require_sm12x()
    if torch.cuda.get_device_capability(device) != (12, 1):
        pytest.skip("requires SM121 GPU for 40-SM cooperative PC portability test")
    from b12x._lib.utils.device import limit_active_sm_count, track_capture_min_compute_sms
    from ignition.preparation.aot import aot_forward
    from ignition.preparation.tuning import RecordedPreparationSession
    from ignition.runtime_patches.static_triton import track_capture_cooperative_policies
    from hyperflare_recipes.components.hyperconnection_combine import (
        TiledCombineDownBenchmarkInputs,
        TiledCombineDownQuery,
        launch_tiled_combine_down_plan,
        plan_tiled_combine_down,
    )

    rows, hidden, lowrank = 4096, 2560, 320
    down_rows = 336
    gen = torch.Generator(device="cpu").manual_seed(5501)
    state = (torch.randn((rows, 4 * hidden), generator=gen) * 0.2).bfloat16().to(device).contiguous()
    block = (torch.randn((rows, hidden), generator=gen) * 0.2).bfloat16().to(device).contiguous()
    inj = (torch.randn((rows, 4), generator=gen) * 0.5).bfloat16().to(device).contiguous()
    gain = (1.0 + torch.randn((4 * hidden,), generator=gen) * 0.05).float().to(device).contiguous()
    down_w = (torch.randn((down_rows, 4 * hidden), generator=gen) * 0.01).bfloat16().to(device).contiguous()

    ref_c, ref_n, ref_ir = _ref_combine_norm_fp32(state, block, inj, gain, hidden=hidden, eps=1e-6)
    ref_proj = (ref_n.float() @ down_w[: lowrank + 4].float().t()).to(torch.bfloat16)
    ref_s = (ref_proj[:, :lowrank].float() * 0.25).to(torch.bfloat16).float()
    ref_bot = (ref_s * torch.sigmoid(ref_s)).to(torch.bfloat16)
    ref_ni = ref_proj[:, lowrank : lowrank + 4].contiguous()

    query = TiledCombineDownQuery(
        tokens=rows, hidden=hidden, lowrank=lowrank, down_rows=down_rows,
        streams=4, has_next_injection=True, fuse_mlp=False,
        write_normalized=False, eps=1e-6,
    )
    with limit_active_sm_count(40, device=device):
        with RecordedPreparationSession(
            device=device,
            checkpoint="test-hc-tiled-pc-40sm",
            workload_schema="test-hc-tiled-pc-40sm",
            numerical_policy="bf16",
            autotune_effort="default",
        ) as session:
            plan = plan_tiled_combine_down(query, device=device)
            bench = TiledCombineDownBenchmarkInputs(query, device)
            session.declare((
                plan.request(
                    name="tiled_40sm",
                    prepare_call=lambda st: replace(bench.call(st, gain, down_w), owners=()),
                    benchmark_call=lambda st: bench.call(st, gain, down_w),
                ),
            ))
            session.tune(show_progress=False)
            tactic = plan.prepared.selection.config.tactic
            scratch_layout = tuple((tuple(spec.shape), spec.dtype) for spec in plan.scratch_specs())

            out_c = torch.full_like(ref_c, float("nan"))
            out_ir = torch.full_like(ref_ir, float("nan"))
            out_bot = torch.full_like(ref_bot, float("nan"))
            out_ni = torch.full_like(ref_ni, float("nan"))

            def run():
                c, ir, bot, ni = launch_tiled_combine_down_plan(
                    state, block, inj, gain, down_w,
                    plan=plan, query=query, scratch_layout=scratch_layout, tactic=tactic,
                )
                out_c.copy_(c)
                out_ir.copy_(ir)
                out_bot.copy_(bot)
                out_ni.copy_(ni)

            aot_forward(run)(run)
            torch.testing.assert_close(out_c, ref_c, rtol=1e-2, atol=2e-2)
            torch.testing.assert_close(out_ir, ref_ir, rtol=2e-2, atol=2e-2)
            torch.testing.assert_close(out_bot, ref_bot, rtol=2e-2, atol=2e-2)
            torch.testing.assert_close(out_ni, ref_ni, rtol=2e-2, atol=2e-2)

            if tactic[0] == "pc":
                cg_bot = torch.full_like(ref_bot, float("nan"))
                graph = torch.cuda.CUDAGraph()
                with track_capture_min_compute_sms() as sm_tr, track_capture_cooperative_policies() as pol_tr:
                    with torch.cuda.graph(graph):
                        _c, _ir, bot, _ni = launch_tiled_combine_down_plan(
                            state, block, inj, gain, down_w,
                            plan=plan, query=query, scratch_layout=scratch_layout, tactic=tactic,
                        )
                        cg_bot.copy_(bot)
                graph.replay()
                torch.cuda.synchronize(device)
                torch.testing.assert_close(cg_bot, out_bot, rtol=0.0, atol=0.0)
                assert sm_tr["min_compute_sms"] == 1 + int(tactic[3])
                assert "clamp_largest_axis" in pol_tr.values()


def test_combine_norm_fuse_mlp_b12x_winner_runtime_and_owner_release_cuda(monkeypatch):
    """Verify COMBINE_NORM_CONTRACT(fuse_mlp=True) with a ('b12x',) winner and owner-free priming on GB10."""
    device = _require_sm12x()
    import hyperflare_recipes.components.hyperconnection_combine as hc_comb
    from hyperflare_recipes.components.native_operator import NativeConfig
    from hyperflare_recipes.recipes.qwen38 import hyperconnection as hc_mod
    from ignition.preparation.tuning import RecordedPreparationSession

    rows, hidden, lowrank = 1024, 2048, 256
    res_w = 4 * hidden
    gen = torch.Generator(device="cpu").manual_seed(7701)
    priming_state = torch.zeros((rows, res_w), dtype=torch.bfloat16, device=device)
    state = (torch.randn((rows, res_w), generator=gen) * 0.2).bfloat16().to(device).contiguous()
    block = (torch.randn((rows, hidden), generator=gen) * 0.2).bfloat16().to(device).contiguous()
    inj = (torch.randn((rows, 4), generator=gen) * 0.5).bfloat16().to(device).contiguous()
    gain = (1.0 + torch.randn((res_w,), generator=gen) * 0.05).float().to(device).contiguous()

    ref_c, ref_n, _ = _ref_combine_norm_fp32(state, block, inj, gain, hidden=hidden, eps=1e-6)

    def _make_pair():
        s0 = hc_mod.HyperconnectionScratch.allocate(rows, device, lowrank=lowrank, hidden_size=hidden)
        s1 = hc_mod.HyperconnectionScratch.allocate(rows, device, lowrank=lowrank, hidden_size=hidden)
        first = hc_mod.PreparedHyperconnection.__new__(hc_mod.PreparedHyperconnection)
        first.tokens = rows
        first.hidden_size = hidden
        first.lowrank = lowrank
        first.injection = s0.injection_logits
        first.plans = {}
        first.scratch = s0
        fol = hc_mod.PreparedHyperconnection.__new__(hc_mod.PreparedHyperconnection)
        fol.tokens = rows
        fol.hidden_size = hidden
        fol.lowrank = lowrank
        fol.eps = 1e-6
        fol.injection = s1.injection_logits
        fol.norm_gain = gain
        fol.down = type("Down", (), {"weight": torch.zeros((lowrank + 16, res_w), dtype=torch.bfloat16, device=device)})()
        fol.gate = type("Gate", (), {"supports_from_combined": False})()
        fol.scratch = s1
        return first, fol

    refs = []
    orig_ctor = hc_mod.CombineNormBenchmarkInputs

    def _tracked_ctor(*args, **kwargs):
        obj = orig_ctor(*args, **kwargs)
        refs.append(weakref.ref(obj))
        return obj

    monkeypatch.setattr(hc_mod, "CombineNormBenchmarkInputs", _tracked_ctor)
    orig_tactics = hc_comb._combine_norm_tactics
    monkeypatch.setattr(hc_comb, "_combine_norm_tactics", lambda q, d: (("b12x",),))
    try:
        with RecordedPreparationSession(
            device=device,
            checkpoint="test-hc-cn-fuse-mlp-b12x-winner",
            workload_schema="test-hc-cn-fuse-mlp-b12x-winner",
            numerical_policy="bf16",
            autotune_effort="default",
        ) as session:
            first, fol = _make_pair()
            first.prepare_combine_norm(
                fol,
                priming_state=priming_state,
                session=session,
                name="cn_b12x_win",
                fuse_mlp=True,
                allow_triton_combine_norm=True,
                allow_combine_mix=False,
            )
            session.tune(show_progress=False)
            gc.collect()
            plan = first._combine_norm_mlp_tuned["plan"]
            assert not getattr(plan.prepared, "owners", ())
            assert all(r() is None for r in refs)
            assert first._triton_combine_norm_mlp is None
            assert "combine_norm" not in first.plans
            assert first._combine_norm_mlp_tuned["plan"].prepared.selection.config == NativeConfig(("b12x",))

            seen_scratch = []
            orig_exec = hc_comb._execute_combine_norm_tuned

            def _spy_exec(*args):
                seen_scratch.append((tuple(args[8].shape), args[9]))
                return orig_exec(*args)

            monkeypatch.setattr(hc_comb, "_execute_combine_norm_tuned", _spy_exec)
            out_c, out_n = first.combine_norm_runtime(state, block, inj)
            torch.cuda.synchronize(device)
            assert seen_scratch == [((1,), False)]
            torch.testing.assert_close(out_c, ref_c, rtol=1e-2, atol=2e-2)
            torch.testing.assert_close(out_n, ref_n, rtol=2e-2, atol=2e-2)
    finally:
        monkeypatch.setattr(hc_comb, "_combine_norm_tactics", orig_tactics)
