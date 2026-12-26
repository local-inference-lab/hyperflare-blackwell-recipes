# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CUDA parity and CUDA-graph capture tests for SM120 PDL decode hyperconnection."""

from __future__ import annotations

import os

import pytest
import torch

from hyperflare_recipes.components.hyperconnection_decode_pdl import (
    launch_decode_combine_mix_pdl,
    supports_decode_combine_mix_pdl,
    warmup_decode_combine_mix_pdl,
)
from hyperflare_recipes.recipes.qwen38.hyperconnection import (
    HyperconnectionScratch,
    PreparedHyperconnection,
    packed_down_projection,
)
from hyperflare_recipes.recipes.qwen38.moe import PreparedSharedExpert
from ignition.preparation.compilation import compile_forward
from ignition.preparation.tuning import RecordedPreparationSession

pytestmark = pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1",
    reason="explicit CUDA assignment required",
)


def _requires_sm120():
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    if torch.cuda.get_device_capability(0)[0] < 12:
        pytest.skip("SM120+ required")


def _make_hc_module(
    hidden_size: int,
    lowrank: int,
    *,
    has_inject: bool,
    device: torch.device,
    seed: int,
) -> torch.nn.Module:
    g = torch.Generator(device=device).manual_seed(seed)
    residual_width = 4 * hidden_size
    mod = torch.nn.Module()
    mod.hc_count = 4
    mod.hidden_size = hidden_size
    mod.hc_norm = torch.nn.Module()
    mod.hc_norm.eps = 1e-6
    mod.hc_norm.weight = torch.nn.Parameter(
        torch.randn((residual_width,), dtype=torch.bfloat16, device=device, generator=g) * 0.1,
        requires_grad=False,
    )
    mod.input_mix_weight_down = torch.nn.Module()
    mod.input_mix_weight_down.weight = torch.nn.Parameter(
        torch.randn((lowrank, residual_width), dtype=torch.bfloat16, device=device, generator=g) * 0.05,
        requires_grad=False,
    )
    mod.input_mix_weight_up = torch.nn.Module()
    mod.input_mix_weight_up.weight = torch.nn.Parameter(
        torch.randn((residual_width, lowrank), dtype=torch.bfloat16, device=device, generator=g) * 0.05,
        requires_grad=False,
    )
    if has_inject:
        mod.block_inject_weight = torch.nn.Module()
        mod.block_inject_weight.weight = torch.nn.Parameter(
            torch.randn((4, residual_width), dtype=torch.bfloat16, device=device, generator=g) * 0.05,
            requires_grad=False,
        )
    else:
        mod.block_inject_weight = None
    packed_down_projection(mod)
    return mod


def _pytorch_reference(
    residual: torch.Tensor,
    block_out: torch.Tensor,
    injection: torch.Tensor,
    norm_gain: torch.Tensor,
    w_down: torch.Tensor,
    w_up: torch.Tensor,
    *,
    hidden_size: int,
    lowrank: int,
    has_next_injection: bool,
    fuse_mlp: bool,
    eps: float,
    shared_projected: torch.Tensor | None = None,
    shared_gate: torch.Tensor | None = None,
):
    rows = residual.shape[0]
    k = 4 * hidden_size
    n_down = lowrank + (4 if has_next_injection else 0)
    if fuse_mlp:
        eff_block = PreparedSharedExpert.finish_runtime(shared_projected, shared_gate, block_out)
    else:
        eff_block = block_out
    scale = 2.0 * torch.sigmoid(injection.float() * 0.25)
    combined = (
        residual.view(rows, 4, hidden_size).float()
        + scale[:, :, None] * eff_block.float()[:, None, :]
    ).to(torch.bfloat16).view(rows, k)
    r4 = combined.view(rows, 4, hidden_size).float()
    inv_rms = torch.rsqrt((r4 * r4).mean(dim=-1, keepdim=True) + eps)
    normalized = (r4 * inv_rms * norm_gain.view(1, 4, hidden_size)).to(torch.bfloat16).view(rows, k)
    proj = (normalized.float() @ w_down[:n_down].float().T).to(torch.bfloat16)
    bn_in = (proj[:, :lowrank].float() * 0.25).to(torch.bfloat16)
    bottleneck = (bn_in.float() * torch.sigmoid(bn_in.float())).to(torch.bfloat16)
    next_inj = proj[:, lowrank:lowrank + 4] if has_next_injection else None
    up = (bottleneck.float() @ w_up.float().T).to(torch.bfloat16)
    gate = torch.sigmoid(up.float()).to(torch.bfloat16)
    out = (
        (gate.view(rows, 4, hidden_size).float() * normalized.view(rows, 4, hidden_size).float())
        .to(torch.bfloat16)
        .float()
        .sum(dim=1)
        * 0.25
    ).to(torch.bfloat16)
    return combined, out, next_inj


@pytest.mark.parametrize("hidden_size,lowrank", [(2560, 320), (2048, 256)])
@pytest.mark.parametrize("tokens", [1, 2, 4, 6, 8, 12, 16, 24, 32, 33, 40, 48, 64])
@pytest.mark.parametrize("fuse_mlp", [False, True])
@pytest.mark.parametrize("has_next_injection", [True, False])
@torch.inference_mode()
def test_decode_combine_mix_pdl_parity(hidden_size, lowrank, tokens, fuse_mlp, has_next_injection):
    _requires_sm120()
    if tokens > 32 and torch.cuda.get_device_capability(0) != (12, 1):
        pytest.skip("M=33..64 PDL decode combine+mix is SM121-scoped")
    device = torch.device("cuda", 0)
    k = 4 * hidden_size
    g = torch.Generator(device=device).manual_seed(tokens * 97 + hidden_size + int(fuse_mlp) * 7)
    residual = torch.randn((tokens, k), dtype=torch.bfloat16, device=device, generator=g) * 0.5
    block_out = torch.randn((tokens, hidden_size), dtype=torch.bfloat16, device=device, generator=g) * 0.5
    sp = torch.randn((tokens, hidden_size), dtype=torch.bfloat16, device=device, generator=g) * 0.5 if fuse_mlp else None
    sg = torch.randn((tokens, 1), dtype=torch.bfloat16, device=device, generator=g) * 0.5 if fuse_mlp else None
    inj = torch.randn((tokens, 4), dtype=torch.bfloat16, device=device, generator=g) * 0.5
    gain = (1.0 + torch.randn((k,), dtype=torch.float32, device=device, generator=g) * 0.1).contiguous()
    n_down = lowrank + (4 if has_next_injection else 0)
    w_down_rows = ((n_down + 15) // 16 * 16) if has_next_injection else lowrank
    w_down = torch.randn((w_down_rows, k), dtype=torch.bfloat16, device=device, generator=g) * 0.05
    w_up = torch.randn((k, lowrank), dtype=torch.bfloat16, device=device, generator=g) * 0.05

    assert supports_decode_combine_mix_pdl(
        tokens, tokens, hidden_size, lowrank, w_down, w_up, device,
        has_next_injection=has_next_injection,
    )
    spec = warmup_decode_combine_mix_pdl(
        tokens=tokens, hidden_size=hidden_size, lowrank=lowrank,
        has_next_injection=has_next_injection, fuse_mlp=fuse_mlp, eps=1e-6, device=device,
    )
    comb, out, next_inj = launch_decode_combine_mix_pdl(
        residual, block_out, inj, gain, w_down, w_up,
        spec=spec, shared_projected=sp, shared_gate=sg,
    )
    ref_comb, ref_out, ref_next_inj = _pytorch_reference(
        residual, block_out, inj, gain, w_down, w_up,
        hidden_size=hidden_size, lowrank=lowrank,
        has_next_injection=has_next_injection, fuse_mlp=fuse_mlp, eps=1e-6,
        shared_projected=sp, shared_gate=sg,
    )
    torch.testing.assert_close(comb, ref_comb, rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(out, ref_out, rtol=2e-2, atol=2e-2)
    if has_next_injection:
        assert next_inj is not None
        torch.testing.assert_close(next_inj, ref_next_inj, rtol=2e-2, atol=2e-2)
    else:
        assert next_inj is None


@pytest.mark.parametrize("tokens", [1, 6, 12, 24, 40, 64])
@pytest.mark.parametrize("fuse_mlp", [False, True])
@pytest.mark.parametrize("has_next_injection", [True, False])
@torch.inference_mode()
def test_prepared_hyperconnection_decode_pdl_matches_unfused_and_captures_graph(
    tokens, fuse_mlp, has_next_injection
):
    _requires_sm120()
    if tokens > 32 and torch.cuda.get_device_capability(0) != (12, 1):
        pytest.skip("M=33..64 PDL decode combine+mix is SM121-scoped")
    device = torch.device("cuda", 0)
    first_mod = _make_hc_module(2560, 320, has_inject=True, device=device, seed=101)
    second_mod = _make_hc_module(2560, 320, has_inject=has_next_injection, device=device, seed=202)

    g = torch.Generator(device=device).manual_seed(303 + tokens)
    residual = torch.randn((tokens, 10240), dtype=torch.bfloat16, device=device, generator=g) * 0.5
    routed = torch.randn((tokens, 2560), dtype=torch.bfloat16, device=device, generator=g) * 0.5
    shared = torch.randn((tokens, 2560), dtype=torch.bfloat16, device=device, generator=g) * 0.5
    sgate = torch.randn((tokens, 1), dtype=torch.bfloat16, device=device, generator=g) * 0.5
    injection = torch.randn((tokens, 4), dtype=torch.bfloat16, device=device, generator=g) * 0.5
    block = PreparedSharedExpert.finish_runtime(shared, sgate, routed) if fuse_mlp else routed

    with RecordedPreparationSession(
        device=device,
        checkpoint=f"test-hc-pdl-{tokens}-{int(fuse_mlp)}-{int(has_next_injection)}",
        workload_schema="test-hc-pdl",
        numerical_policy="bf16",
        autotune_effort="off",
    ) as session:
        scratch = HyperconnectionScratch.allocate(tokens, device)
        priming = torch.zeros_like(scratch.normalized)

        ref_first = PreparedHyperconnection(
            first_mod, scratch, priming_state=priming, session=session, name="ref_first",
        )
        ref_second = PreparedHyperconnection(
            second_mod, scratch, priming_state=priming, session=session, name="ref_second",
        )
        ref_first.prepare_combine_norm(
            ref_second, priming_state=priming, session=session, name="ref_cn",
            fuse_mlp=False, allow_triton_combine_norm=False, allow_combine_mix=False,
        )
        assert not ref_first.has_combine_mix and not ref_first.has_combine_mix_mlp

        first = PreparedHyperconnection(
            first_mod, scratch, priming_state=priming, session=session, name="first",
        )
        second = PreparedHyperconnection(
            second_mod, scratch, priming_state=priming, session=session, name="second",
        )
        first.prepare_combine_norm(
            second, priming_state=priming, session=session, name="cn",
            fuse_mlp=fuse_mlp, allow_triton_combine_norm=False, allow_combine_mix=True,
        )
        assert "combine_norm" not in first.plans
        assert first.has_combine_mix_mlp is fuse_mlp
        assert first.has_combine_mix is (not fuse_mlp)

        for hc_op in (ref_first, ref_second, first, second):
            hc_op.functional(session=session)
        session.tune(show_progress=False)

        ref_c, ref_n = ref_first.combine_norm_runtime(residual, block, injection)
        ref_m, ref_ni = ref_second.mix_runtime(ref_c, ref_n)

        out_c = torch.empty_like(residual)
        out_m = torch.empty((tokens, 2560), dtype=torch.bfloat16, device=device)
        out_i = torch.empty((tokens, 4), dtype=torch.bfloat16, device=device) if has_next_injection else None

        def forward():
            if fuse_mlp:
                c, m, ni = first.combine_mix_mlp_runtime(residual, routed, shared, sgate, injection)
            else:
                c, m, ni = first.combine_mix_runtime(residual, block, injection)
            out_c.copy_(c)
            out_m.copy_(m)
            if ni is not None:
                out_i.copy_(ni)

        compiled = compile_forward(forward)
        compiled()
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            compiled()
        before = torch.cuda.memory_stats()["allocation.all.allocated"]
        graph.replay()
        torch.cuda.synchronize()
        assert torch.cuda.memory_stats()["allocation.all.allocated"] == before

        torch.testing.assert_close(out_c, ref_c, rtol=2e-2, atol=2e-2)
        torch.testing.assert_close(out_m, ref_m, rtol=2e-2, atol=2e-2)
        if has_next_injection:
            torch.testing.assert_close(out_i, ref_ni, rtol=2e-2, atol=2e-2)
        graph.reset()


@pytest.mark.parametrize("fuse_mlp", [True, False], ids=["mlp", "oblique"])
@torch.inference_mode()
def test_prepared_hyperconnection_tuned_decode_pdl_replay(fuse_mlp, tmp_path, monkeypatch):
    import gc
    import weakref

    from hyperflare_recipes.components import hyperconnection_decode_pdl as pdl
    from hyperflare_recipes.recipes.qwen38 import hyperconnection as hc
    from hyperflare_recipes.recipes.qwen38.steering import (
        LayerSteering,
        steer_attention,
    )

    _requires_sm120()
    device = torch.device("cuda:0")
    tokens, hidden, lowrank = 8, 2560, 320
    fixtures = []

    def benchmark_inputs(query, dev, **weights):
        inputs = pdl.DecodeCombineMixPdlBenchmarkInputs(query, dev, **weights)
        fixtures.append(weakref.ref(inputs))
        return inputs

    monkeypatch.setattr(hc, "DecodeCombineMixPdlBenchmarkInputs", benchmark_inputs)
    with RecordedPreparationSession(
        device=device, checkpoint="qwen-hc-decode", workload_schema="decode-pdl",
        numerical_policy="bf16", autotune_effort="default",
    ) as session:
        session.cache_dir = tmp_path
        scratch = HyperconnectionScratch.allocate(tokens, device)
        priming = torch.zeros_like(scratch.normalized)
        first, following = (
            PreparedHyperconnection(
                _make_hc_module(hidden, lowrank, has_inject=True, device=device, seed=seed),
                scratch, priming_state=priming, session=session, name=name,
            ) for name, seed in (("first", 101), ("following", 202))
        )
        first.prepare_combine_norm(
            following, priming_state=priming, session=session, name="combine_mix", allow_combine_mix=True,
            fuse_mlp=fuse_mlp, steer_rank=0 if fuse_mlp else 2, steer_oblique=not fuse_mlp,
        )
        plan = first._pdl_decode_combine_mix_mlp if fuse_mlp else first._pdl_decode_combine_mix
        assert plan.contract is pdl.DECODE_COMBINE_MIX_PDL_CONTRACT
        first.functional(session=session)
        following.functional(session=session)
        session.tune(show_progress=False)
        gc.collect()
        assert fixtures and all(ref() is None for ref in fixtures)
        assert plan.prepared.owners == ()
        assert plan.prepared.selection.source == "tuned"

        weights = (following.norm_gain, following.down.weight, following.gate.weight)
        inputs = pdl.DecodeCombineMixPdlBenchmarkInputs(
            plan.query, device, norm_gain=weights[0], w_down=weights[1], w_up=weights[2],
        )
        residual, block, inj = inputs.residual, inputs.block_out, inputs.injection
        shared, gate = inputs.shared_projected, inputs.shared_gate
        outputs = (inputs.combined, inputs.block_input, inputs.next_injection)
        if fuse_mlp:
            references = {None: _pytorch_reference(
                residual, block, inj, *weights, hidden_size=hidden, lowrank=lowrank, has_next_injection=True,
                fuse_mlp=True, eps=following.eps, shared_projected=shared, shared_gate=gate,
            )}
        else:
            # Match the tuned reduction order so zero scale compares identical BF16 bits.
            plain = warmup_decode_combine_mix_pdl(
                tokens=tokens, hidden_size=hidden, lowrank=lowrank, has_next_injection=True,
                fuse_mlp=False, eps=following.eps, device=device, config=plan.prepared.selection.config,
            )
            scale = inputs.steer_token_scale.view(tokens, 1)
            layer = LayerSteering(inputs.steer_strength, inputs.steer_basis, inputs.steer_read_basis)
            steering = (layer.basis, layer.read_basis, layer.strength, scale)
            references = {}
            for value in (0.0, 1.0, 0.5):
                ref_block = block if value == 0.0 else steer_attention(block, layer, scale.fill_(value))
                references[value] = launch_decode_combine_mix_pdl(residual, ref_block, inj, *weights, spec=plain)

        def forward():
            if fuse_mlp:
                result = first.combine_mix_mlp_runtime(residual, block, shared, gate, inj)
            else:
                result = first.combine_mix_runtime(residual, block, inj, steering_tensors=steering)
            for out, tensor in zip(outputs, result):
                out.copy_(tensor)

        compiled = compile_forward(forward)
        compiled()
        torch.cuda.synchronize(device)
        graph = torch.cuda.CUDAGraph()
        try:
            with session.capture(), torch.cuda.graph(graph):
                compiled()
            session.freeze()
            for value in ((None,) if fuse_mlp else (0.0, 1.0, 0.5, 0.0)):
                if value is not None:
                    scale.fill_(value)
                for out in outputs:
                    out.fill_(float("nan"))
                before = torch.cuda.memory_stats(device)["allocation.all.allocated"]
                graph.replay()
                torch.cuda.synchronize(device)
                assert torch.cuda.memory_stats(device)["allocation.all.allocated"] == before
                for actual, expected in zip(outputs, references[value], strict=True):
                    if value == 0.0:
                        assert torch.equal(actual.view(torch.uint16), expected.view(torch.uint16))
                    else:
                        torch.testing.assert_close(actual, expected, rtol=2e-2, atol=2e-2)
                if value in (1.0, 0.5):
                    assert not torch.equal(outputs[0], references[0.0][0])
            assert plan.prepared.owners == ()
        finally:
            graph.reset()


@torch.inference_mode()
def test_combine_norm_mlp_pdl_waits_before_global_access_and_dependent_launch():
    """CombineNormMlpPdl must emit griddepcontrol.wait before launch_dependents and global memory ops."""
    import ast
    import inspect

    from hyperflare_recipes.components import hyperconnection_decode_pdl as hc_pdl

    src = inspect.getsource(hc_pdl.CombineNormMlpPdl.kernel)
    tree = ast.parse(inspect.cleandoc(src))
    wait_lines = [
        n.lineno
        for n in ast.walk(tree)
        if isinstance(n, ast.Call)
        and isinstance(n.func, ast.Name)
        and n.func.id == "_pdl_wait"
    ]
    launch_lines = [
        n.lineno
        for n in ast.walk(tree)
        if isinstance(n, ast.Call)
        and isinstance(n.func, ast.Name)
        and n.func.id == "_pdl_launch"
    ]
    gmem_lines = [
        n.lineno
        for n in ast.walk(tree)
        if isinstance(n, ast.Call)
        and isinstance(n.func, ast.Name)
        and n.func.id.startswith(("ld_global", "st_global"))
    ]
    assert wait_lines, "CombineNormMlpPdl.kernel must emit _pdl_wait()"
    assert launch_lines, "CombineNormMlpPdl.kernel must emit _pdl_launch()"
    assert min(wait_lines) < min(launch_lines)
    assert min(wait_lines) < min(gmem_lines)

    _requires_sm120()
    device = torch.device("cuda", 0)
    spec_on = hc_pdl.DecodeCombineMixPdlSpec(
        tokens=4, hidden_size=2560, lowrank=320,
        has_next_injection=True, fuse_mlp=True, eps=1e-6, use_m1=False, use_pdl=True,
    )
    spec_off = hc_pdl.DecodeCombineMixPdlSpec(
        tokens=4, hidden_size=2560, lowrank=320,
        has_next_injection=True, fuse_mlp=True, eps=1e-6, use_m1=False, use_pdl=False,
    )
    g = torch.Generator(device=device).manual_seed(777)
    k = 4 * 2560
    residual = torch.randn((4, k), dtype=torch.bfloat16, device=device, generator=g) * 0.5
    block_out = torch.randn((4, 2560), dtype=torch.bfloat16, device=device, generator=g) * 0.5
    sp = torch.randn((4, 2560), dtype=torch.bfloat16, device=device, generator=g) * 0.5
    sg = torch.randn((4, 1), dtype=torch.bfloat16, device=device, generator=g) * 0.5
    inj = torch.randn((4, 4), dtype=torch.bfloat16, device=device, generator=g) * 0.5
    gain = (1.0 + torch.randn((k,), dtype=torch.float32, device=device, generator=g) * 0.1).contiguous()
    w_down = torch.randn((336, k), dtype=torch.bfloat16, device=device, generator=g) * 0.05
    w_up = torch.randn((k, 320), dtype=torch.bfloat16, device=device, generator=g) * 0.05

    c_on, o_on, ni_on = launch_decode_combine_mix_pdl(
        residual, block_out, inj, gain, w_down, w_up, spec=spec_on, shared_projected=sp, shared_gate=sg,
    )
    c_off, o_off, ni_off = launch_decode_combine_mix_pdl(
        residual, block_out, inj, gain, w_down, w_up, spec=spec_off, shared_projected=sp, shared_gate=sg,
    )
    torch.cuda.synchronize(device)
    assert torch.equal(c_on.view(torch.uint16), c_off.view(torch.uint16))
    assert torch.equal(o_on.view(torch.uint16), o_off.view(torch.uint16))
    assert ni_on is not None and ni_off is not None
    assert torch.equal(ni_on.view(torch.uint16), ni_off.view(torch.uint16))

    if torch.cuda.get_device_capability(device) == (12, 1):
        spec40_on = hc_pdl.DecodeCombineMixPdlSpec(
            tokens=40, hidden_size=2560, lowrank=320,
            has_next_injection=True, fuse_mlp=True, eps=1e-6, use_m1=False, use_pdl=True,
        )
        spec40_off = hc_pdl.DecodeCombineMixPdlSpec(
            tokens=40, hidden_size=2560, lowrank=320,
            has_next_injection=True, fuse_mlp=True, eps=1e-6, use_m1=False, use_pdl=False,
        )
        residual40 = torch.randn((40, k), dtype=torch.bfloat16, device=device, generator=g) * 0.5
        block40 = torch.randn((40, 2560), dtype=torch.bfloat16, device=device, generator=g) * 0.5
        sp40 = torch.randn((40, 2560), dtype=torch.bfloat16, device=device, generator=g) * 0.5
        sg40 = torch.randn((40, 1), dtype=torch.bfloat16, device=device, generator=g) * 0.5
        inj40 = torch.randn((40, 4), dtype=torch.bfloat16, device=device, generator=g) * 0.5
        c40_on, o40_on, ni40_on = launch_decode_combine_mix_pdl(
            residual40, block40, inj40, gain, w_down, w_up, spec=spec40_on, shared_projected=sp40, shared_gate=sg40,
        )
        c40_off, o40_off, ni40_off = launch_decode_combine_mix_pdl(
            residual40, block40, inj40, gain, w_down, w_up, spec=spec40_off, shared_projected=sp40, shared_gate=sg40,
        )
        torch.cuda.synchronize(device)
        assert torch.equal(c40_on.view(torch.uint16), c40_off.view(torch.uint16))
        assert torch.equal(o40_on.view(torch.uint16), o40_off.view(torch.uint16))
        assert ni40_on is not None and ni40_off is not None
        assert torch.equal(ni40_on.view(torch.uint16), ni40_off.view(torch.uint16))


@pytest.mark.parametrize(
    "hidden_size,lowrank,tokens,cn_warps,down_variant,down_split_k,down_warps,gate_warps",
    [
        # M=1 tunable warps + one-pass CombineNormMlpPdl
        (2560, 320, 1, 10, "m1", 1, 4, 8),
        (2048, 256, 1, 8, "m1", 1, 8, 8),
        # M<=32 reaching dsmem16 + split_k in (1, 2, 4) + down_warps in (4, 8) + cn_warps=10
        (2560, 320, 4, 10, "dsmem8", 1, 4, 8),
        (2560, 320, 8, 10, "dsmem8", 2, 4, 4),
        (2560, 320, 16, 10, "dsmem16", 1, 8, 8),
        (2560, 320, 16, 10, "dsmem16", 2, 4, 8),
        (2560, 320, 24, 10, "dsmem16", 4, 4, 8),
        (2048, 256, 32, 4, "dsmem16", 2, 8, 2),
        # M=33..64 with split_k=1/2/4 and down_warps=4/8 (SM120 and SM121 via contract)
        (2560, 320, 40, 10, "dsmem16", 1, 8, 8),
        (2560, 320, 40, 10, "dsmem16", 2, 4, 8),
        (2560, 320, 64, 10, "dsmem16", 2, 4, 8),
        (2560, 320, 64, 10, "dsmem16", 4, 8, 8),
        # Generalized shape beyond (2048, 2560)
        (3072, 384, 16, 12, "dsmem16", 2, 8, 8),
    ],
)
@pytest.mark.parametrize("fuse_mlp", [False, True])
def test_decode_combine_mix_pdl_tuned_configs_parity(
    hidden_size,
    lowrank,
    tokens,
    cn_warps,
    down_variant,
    down_split_k,
    down_warps,
    gate_warps,
    fuse_mlp,
):
    """Every newly exposed schedule knob matches the independent PyTorch reference."""
    _requires_sm120()
    from hyperflare_recipes.components import hyperconnection_decode_pdl as hc_pdl

    device = torch.device("cuda", 0)
    k = 4 * hidden_size
    g = torch.Generator(device=device).manual_seed(
        tokens * 131 + hidden_size + cn_warps * 17 + down_split_k * 7 + int(fuse_mlp) * 3
    )
    residual = torch.randn((tokens, k), dtype=torch.bfloat16, device=device, generator=g) * 0.5
    block_out = torch.randn((tokens, hidden_size), dtype=torch.bfloat16, device=device, generator=g) * 0.5
    sp = torch.randn((tokens, hidden_size), dtype=torch.bfloat16, device=device, generator=g) * 0.5 if fuse_mlp else None
    sg = torch.randn((tokens, 1), dtype=torch.bfloat16, device=device, generator=g) * 0.5 if fuse_mlp else None
    inj = torch.randn((tokens, 4), dtype=torch.bfloat16, device=device, generator=g) * 0.5
    gain = (1.0 + torch.randn((k,), dtype=torch.float32, device=device, generator=g) * 0.1).contiguous()
    w_down_rows = ((lowrank + 4 + 15) // 16) * 16
    w_down = torch.randn((w_down_rows, k), dtype=torch.bfloat16, device=device, generator=g) * 0.05
    w_up = torch.randn((k, lowrank), dtype=torch.bfloat16, device=device, generator=g) * 0.05

    query = hc_pdl.DecodeCombineMixPdlQuery(
        tokens=tokens,
        hidden_size=hidden_size,
        lowrank=lowrank,
        has_next_injection=True,
        fuse_mlp=fuse_mlp,
        use_pdl=True,
        autotune_effort="off",
    )
    cfg = hc_pdl.DecodeCombineMixPdlConfig(
        cn_warps=cn_warps,
        down_variant=down_variant,
        down_split_k=down_split_k,
        down_warps=down_warps,
        gate_warps=gate_warps,
    )
    with RecordedPreparationSession(
        device=device,
        checkpoint=f"test-hc-pdl-cfg-{hidden_size}-{tokens}-{down_variant}-sk{down_split_k}-dw{down_warps}",
        workload_schema="test-hc-pdl-cfg",
        numerical_policy="bf16",
        autotune_effort="off",
    ) as session:
        plan = hc_pdl.plan_decode_combine_mix_pdl(query, device=device, eps=1e-6, override=cfg)
        session.declare(
            (
                plan.request(
                    name="pdl_cfg",
                prepare_call=lambda state: hc_pdl.prepare_decode_combine_mix_pdl_call(
                    state,
                    residual=residual,
                    block_out=block_out,
                    injection=inj,
                    norm_gain=gain,
                    w_down=w_down,
                    w_up=w_up,
                    shared_projected=sp,
                    shared_gate=sg,
                ),
            ),
            )
        )
        session.tune(show_progress=False)
        assert plan._prepared.owners == ()
        comb, out, next_inj = hc_pdl.launch_decode_combine_mix_pdl_plan(
            residual, block_out, inj, gain, w_down, w_up,
            plan=plan, shared_projected=sp, shared_gate=sg,
        )
        torch.cuda.synchronize(device)

    ref_comb, ref_out, ref_next_inj = _pytorch_reference(
        residual, block_out, inj, gain, w_down, w_up,
        hidden_size=hidden_size, lowrank=lowrank,
        has_next_injection=True, fuse_mlp=fuse_mlp, eps=1e-6,
        shared_projected=sp, shared_gate=sg,
    )
    torch.testing.assert_close(comb, ref_comb, rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(out, ref_out, rtol=2e-2, atol=2e-2)
    assert next_inj is not None
    torch.testing.assert_close(next_inj, ref_next_inj, rtol=2e-2, atol=2e-2)


@pytest.mark.parametrize("effort", ["off", "default"])
@pytest.mark.parametrize("tokens", [16, 40])
def test_decode_combine_mix_pdl_session_tune_capture_freeze_and_zero_owner_leak(
    effort, tokens, tmp_path, monkeypatch
):
    """PreparationSession tunes, captures, freezes, and releases transient benchmark fixtures."""
    import gc
    import weakref

    _requires_sm120()
    monkeypatch.setenv("B12X_TUNING_CACHE_DIR", str(tmp_path))
    from hyperflare_recipes.components import hyperconnection_decode_pdl as hc_pdl
    from ignition.preparation.tuning import benchmark_resource

    device = torch.device("cuda", 0)
    hidden_size, lowrank = 2560, 320
    k = 4 * hidden_size
    g = torch.Generator(device=device).manual_seed(909 + tokens)
    residual = torch.randn((tokens, k), dtype=torch.bfloat16, device=device, generator=g) * 0.5
    block_out = torch.randn((tokens, hidden_size), dtype=torch.bfloat16, device=device, generator=g) * 0.5
    sp = torch.randn((tokens, hidden_size), dtype=torch.bfloat16, device=device, generator=g) * 0.5
    sg = torch.randn((tokens, 1), dtype=torch.bfloat16, device=device, generator=g) * 0.5
    inj = torch.randn((tokens, 4), dtype=torch.bfloat16, device=device, generator=g) * 0.5
    gain = (1.0 + torch.randn((k,), dtype=torch.float32, device=device, generator=g) * 0.1).contiguous()
    w_down = torch.randn((336, k), dtype=torch.bfloat16, device=device, generator=g) * 0.05
    w_up = torch.randn((k, lowrank), dtype=torch.bfloat16, device=device, generator=g) * 0.05

    bench_ref = None
    with RecordedPreparationSession(
        device=device,
        checkpoint=f"test-hc-pdl-sess-{effort}-{tokens}",
        workload_schema="test-hc-pdl-sess",
        numerical_policy="bf16",
        autotune_effort=effort,
    ) as session:
        query = hc_pdl.make_decode_combine_mix_pdl_query(
            tokens=tokens,
            hidden_size=hidden_size,
            lowrank=lowrank,
            has_next_injection=True,
            fuse_mlp=True,
            device=device,
            autotune_effort=effort,
        )
        plan = hc_pdl.plan_decode_combine_mix_pdl(query, device=device, eps=1e-6)

        def _bench(state):
            nonlocal bench_ref
            inputs = benchmark_resource(
                session,
                ("decode_pdl_bench", str(device), tokens, hidden_size, lowrank),
                lambda: hc_pdl.DecodeCombineMixPdlBenchmarkInputs(query, device),
            )
            bench_ref = weakref.ref(inputs)
            return inputs.call(state, norm_gain=gain, w_down=w_down, w_up=w_up)

        session.declare(
            (
                plan.request(
                    name="mhc.decode_pdl",
                prepare_call=lambda state: hc_pdl.prepare_decode_combine_mix_pdl_call(
                    state,
                    residual=residual,
                    block_out=block_out,
                    injection=inj,
                    norm_gain=gain,
                    w_down=w_down,
                    w_up=w_up,
                    shared_projected=sp,
                    shared_gate=sg,
                ),
                benchmark_call=_bench,
            ),
            )
        )
        session.tune(show_progress=False)
        assert plan._prepared.owners == ()
        if effort == "off":
            selected = plan.prepared.selection.config
            assert selected == hc_pdl.DECODE_COMBINE_MIX_PDL_CONTRACT.default_config(
                query, hc_pdl._device_identity_for_decode_pdl(device)
            )
        gc.collect()
        if bench_ref is not None:
            assert bench_ref() is None

        out_c = torch.full_like(residual, float("nan"))
        out_m = torch.full((tokens, hidden_size), float("nan"), dtype=torch.bfloat16, device=device)
        out_i = torch.full((tokens, 4), float("nan"), dtype=torch.bfloat16, device=device)

        def forward():
            c, m, ni = hc_pdl.launch_decode_combine_mix_pdl_plan(
                residual, block_out, inj, gain, w_down, w_up,
                plan=plan, shared_projected=sp, shared_gate=sg,
            )
            out_c.copy_(c)
            out_m.copy_(m)
            out_i.copy_(ni)

        compiled = compile_forward(forward)
        compiled()
        torch.cuda.synchronize(device)
        graph = torch.cuda.CUDAGraph()
        with session.capture(), torch.cuda.graph(graph):
            compiled()
        session.freeze()
        out_c.fill_(float("nan"))
        out_m.fill_(float("nan"))
        out_i.fill_(float("nan"))
        before = torch.cuda.memory_stats()["allocation.all.allocated"]
        graph.replay()
        torch.cuda.synchronize(device)
        assert torch.cuda.memory_stats()["allocation.all.allocated"] == before
        graph.reset()

    ref_comb, ref_out, ref_next_inj = _pytorch_reference(
        residual, block_out, inj, gain, w_down, w_up,
        hidden_size=hidden_size, lowrank=lowrank,
        has_next_injection=True, fuse_mlp=True, eps=1e-6,
        shared_projected=sp, shared_gate=sg,
    )
    torch.testing.assert_close(out_c, ref_comb, rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(out_m, ref_out, rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(out_i, ref_next_inj, rtol=2e-2, atol=2e-2)


@pytest.mark.parametrize("sm_limit", [40, 2, 1])
def test_decode_combine_mix_pdl_respects_active_sm_limit(sm_limit, tmp_path, monkeypatch):
    """Contract and warmup clamp down_split_k cleanly under reduced active-SM budgets (40/2/1 SMs)."""
    _requires_sm120()
    monkeypatch.setenv("B12X_TUNING_CACHE_DIR", str(tmp_path))
    from b12x._lib.utils.device import limit_active_sm_count
    from hyperflare_recipes.components import hyperconnection_decode_pdl as hc_pdl

    device = torch.device("cuda", 0)
    tokens, hidden_size, lowrank = 16, 2560, 320
    k = 4 * hidden_size
    g = torch.Generator(device=device).manual_seed(551 + sm_limit)
    residual = torch.randn((tokens, k), dtype=torch.bfloat16, device=device, generator=g) * 0.5
    block_out = torch.randn((tokens, hidden_size), dtype=torch.bfloat16, device=device, generator=g) * 0.5
    inj = torch.randn((tokens, 4), dtype=torch.bfloat16, device=device, generator=g) * 0.5
    gain = (1.0 + torch.randn((k,), dtype=torch.float32, device=device, generator=g) * 0.1).contiguous()
    w_down = torch.randn((336, k), dtype=torch.bfloat16, device=device, generator=g) * 0.05
    w_up = torch.randn((k, lowrank), dtype=torch.bfloat16, device=device, generator=g) * 0.05

    with limit_active_sm_count(sm_limit, device=device):
        with RecordedPreparationSession(
            device=device,
            checkpoint=f"test-hc-pdl-sm{sm_limit}",
            workload_schema="test-hc-pdl-sm",
            numerical_policy="bf16",
            autotune_effort="default",
        ) as session:
            query = hc_pdl.make_decode_combine_mix_pdl_query(
                tokens=tokens,
                hidden_size=hidden_size,
                lowrank=lowrank,
                has_next_injection=True,
                fuse_mlp=False,
                device=device,
                autotune_effort="default",
            )
            plan = hc_pdl.plan_decode_combine_mix_pdl(query, device=device, eps=1e-6)
            bench = hc_pdl.DecodeCombineMixPdlBenchmarkInputs(
                query, device, norm_gain=gain, w_down=w_down, w_up=w_up
            )
            session.declare(
                (
                    plan.request(
                        name=f"mhc.decode_pdl.sm{sm_limit}",
                        prepare_call=lambda state: hc_pdl.prepare_decode_combine_mix_pdl_call(
                            state,
                            residual=residual,
                            block_out=block_out,
                            injection=inj,
                            norm_gain=gain,
                            w_down=w_down,
                            w_up=w_up,
                        ),
                        benchmark_call=lambda state: bench.call(state),
                    ),
                )
            )
            session.tune(show_progress=False)
            selected = plan.prepared.selection.config
            assert selected.down_split_k <= sm_limit
            comb, out, next_inj = hc_pdl.launch_decode_combine_mix_pdl_plan(
                residual, block_out, inj, gain, w_down, w_up, plan=plan
            )
            torch.cuda.synchronize(device)

    ref_comb, ref_out, ref_next_inj = _pytorch_reference(
        residual, block_out, inj, gain, w_down, w_up,
        hidden_size=hidden_size, lowrank=lowrank,
        has_next_injection=True, fuse_mlp=False, eps=1e-6,
    )
    torch.testing.assert_close(comb, ref_comb, rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(out, ref_out, rtol=2e-2, atol=2e-2)
    assert next_inj is not None
    torch.testing.assert_close(next_inj, ref_next_inj, rtol=2e-2, atol=2e-2)
