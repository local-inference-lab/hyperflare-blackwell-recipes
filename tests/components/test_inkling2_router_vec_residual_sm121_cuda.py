# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CUDA parity and CUDAGraph tests for Inkling 2 split-K router and vectorized residual mix on SM120/SM121."""

from __future__ import annotations

import os
from types import SimpleNamespace

import pytest
import torch

from hyperflare_recipes.components import (
    inkling2_router_ops as router_ops,
    inkling2_vec_residual as vec_res_ops,
)


def _require_sm12x_cuda() -> torch.device:
    if os.environ.get("FLARE_RUN_CUDA_TESTS") != "1":
        pytest.skip("requires assigned CUDA device (FLARE_RUN_CUDA_TESTS=1)")
    if not torch.cuda.is_available():
        pytest.skip("CUDA device unavailable")
    cap = torch.cuda.get_device_capability(0)
    if cap not in ((12, 0), (12, 1)):
        pytest.skip(f"requires SM120 or SM121 CUDA device, got {cap}")
    return torch.device("cuda:0")


def _make_session(device: torch.device):
    from ignition.preparation.tuning import RecordedPreparationSession

    return RecordedPreparationSession(
        device=device,
        checkpoint="test-inkling2-sm12x",
        workload_schema="test",
        numerical_policy="test",
        autotune_effort="off",
        compile_workers=2,
    )


def _fp32_vec_residual_reference(
    sources: tuple[torch.Tensor, ...],
    queries: torch.Tensor,
    norms: tuple[torch.Tensor, ...],
    *,
    addend: torch.Tensor | None,
    eps: float,
) -> tuple[torch.Tensor, ...]:
    """Independent FP32 reference for normalized attention-residual mix + RMSNorm."""
    xs = [s.float() for s in sources]
    if addend is not None:
        xs[-1] = xs[-1] + addend.float()
    stacked = torch.stack(xs, dim=0)  # [S, T, H]
    rstd = torch.rsqrt(stacked.pow(2).mean(dim=-1, keepdim=True) + eps)  # [S, T, 1]
    normed = stacked * rstd  # [S, T, H]
    outputs = []
    for i, norm_w in enumerate(norms):
        q = queries[i].float()  # [H]
        logits = torch.einsum("sth,h->st", normed, q)  # [S, T]
        probs = torch.softmax(logits, dim=0)  # [S, T]
        mixed = torch.einsum("st,sth->th", probs, normed)  # [T, H]
        out_rstd = torch.rsqrt(mixed.pow(2).mean(dim=-1, keepdim=True) + eps)
        outputs.append((mixed * out_rstd * norm_w.float()).to(torch.bfloat16))
    return tuple(outputs)


@torch.no_grad()
@pytest.mark.parametrize(
    "hidden,experts,tokens,valid_count",
    [
        (2304, 128, 1, 1),
        (2304, 128, 4, 4),
        (2304, 128, 8, 5),
        (2304, 128, 8, 0),
        (2304, 256, 4, 3),
        (4608, 128, 4, 3),
    ],
)
def test_splitk_router_parity_and_padding_mask_sm12x(hidden, experts, tokens, valid_count):
    device = _require_sm12x_cuda()
    from hyperflare_recipes.components.linear import UnquantizedProjection
    from hyperflare_recipes.components.moe import PreparedRouter, RouterScratch

    torch.manual_seed(401 + hidden + experts + tokens * 17 + valid_count)
    top_k, route_scale = 8, 2.5
    source = torch.randn((tokens, hidden), dtype=torch.bfloat16, device=device) * 0.25
    weight = torch.randn((experts, hidden), dtype=torch.bfloat16, device=device) * 0.25
    bias = torch.randn((experts,), dtype=torch.float32, device=device) * 0.1
    valid_tokens = torch.tensor([valid_count], dtype=torch.int32, device=device)
    logits_ex = torch.empty((tokens, experts), dtype=torch.float32, device=device)

    assert router_ops.splitk_router_eligible(source, weight, bias, top_k)

    with _make_session(device) as session:
        splitk = router_ops.PreparedInkling2SplitKRouter(
            source,
            weight,
            bias,
            session=session,
            name="splitk",
            route_scale=route_scale,
            num_valid_tokens=valid_tokens,
        ).functional(session=session)
        ref_proj = UnquantizedProjection(
            source,
            weight,
            torch.empty_like(logits_ex),
            session=session,
            name="ref_proj",
        ).functional(session=session)
        ref_router = PreparedRouter(
            logits_ex,
            RouterScratch.allocate(tokens, device, experts=experts, top_k=top_k),
            session=session,
            name="ref_router",
            score_func="sigmoid",
            renormalize=True,
            routed_scaling_factor=route_scale,
            correction_bias=bias,
            num_valid_tokens=valid_tokens,
        ).functional(session=session)
        session.tune()
        assert splitk.plan.prepared.owners == ()

        actual = splitk(source, num_valid_tokens=valid_tokens)
        expected = ref_router(ref_proj(source), num_valid_tokens=valid_tokens)

    if valid_count > 0:
        assert torch.equal(actual.ids[:valid_count], expected.ids[:valid_count])
        torch.testing.assert_close(actual.weights[:valid_count], expected.weights[:valid_count], rtol=1e-4, atol=1e-4)
    if valid_count < tokens:
        assert (actual.ids[valid_count:] == -1).all()
        assert (actual.weights[valid_count:] == 0.0).all()
        assert torch.equal(actual.ids[valid_count:], expected.ids[valid_count:])
        assert torch.equal(actual.weights[valid_count:], expected.weights[valid_count:])


@torch.no_grad()
@pytest.mark.parametrize("case", ["zero_all", "equal_logits"])
def test_splitk_router_tie_breaking_sm12x(case):
    """Tied scores break toward the highest expert index, matching PreparedRouter."""
    device = _require_sm12x_cuda()
    from hyperflare_recipes.components.linear import UnquantizedProjection
    from hyperflare_recipes.components.moe import PreparedRouter, RouterScratch

    tokens, hidden, experts, top_k, route_scale = 4, 2304, 128, 8, 2.5
    if case == "zero_all":
        source = torch.zeros((tokens, hidden), dtype=torch.bfloat16, device=device)
        weight = torch.zeros((experts, hidden), dtype=torch.bfloat16, device=device)
        bias = torch.zeros((experts,), dtype=torch.float32, device=device)
    else:
        torch.manual_seed(919)
        source = torch.randn((tokens, hidden), dtype=torch.bfloat16, device=device) * 0.25
        base_row = torch.randn((1, hidden), dtype=torch.bfloat16, device=device) * 0.25
        weight = base_row.expand(experts, hidden).contiguous()
        bias = torch.zeros((experts,), dtype=torch.float32, device=device)
        bias[16:32] = 0.5
        bias[96:112] = 0.5

    valid_tokens = torch.tensor([tokens], dtype=torch.int32, device=device)
    logits_ex = torch.empty((tokens, experts), dtype=torch.float32, device=device)

    with _make_session(device) as session:
        splitk = router_ops.PreparedInkling2SplitKRouter(
            source,
            weight,
            bias,
            session=session,
            name="splitk_tied",
            route_scale=route_scale,
            num_valid_tokens=valid_tokens,
        ).functional(session=session)
        ref_proj = UnquantizedProjection(
            source,
            weight,
            torch.empty_like(logits_ex),
            session=session,
            name="ref_proj_tied",
        ).functional(session=session)
        ref_router = PreparedRouter(
            logits_ex,
            RouterScratch.allocate(tokens, device, experts=experts, top_k=top_k),
            session=session,
            name="ref_router_tied",
            score_func="sigmoid",
            renormalize=True,
            routed_scaling_factor=route_scale,
            correction_bias=bias,
            num_valid_tokens=valid_tokens,
        ).functional(session=session)
        session.tune()

        actual = splitk(source, num_valid_tokens=valid_tokens)
        expected = ref_router(ref_proj(source), num_valid_tokens=valid_tokens)

    assert torch.equal(actual.ids, expected.ids)
    if case == "zero_all":
        descending = torch.arange(experts - 1, experts - 1 - top_k, -1, dtype=torch.int32, device=device)
        assert torch.equal(actual.ids, descending.unsqueeze(0).expand(tokens, top_k))
    torch.testing.assert_close(actual.weights, expected.weights, rtol=1e-4, atol=1e-4)


@torch.no_grad()
@pytest.mark.parametrize("tokens", [1, 8])
def test_splitk_router_cudagraph_capture_and_replay_sm12x(tokens):
    """PreparedInkling2SplitKRouter captures cleanly (2 nodes) and replays with zero allocations."""
    device = _require_sm12x_cuda()
    from cuda.bindings import driver

    torch.manual_seed(523 + tokens * 31)
    hidden, experts, route_scale = 2304, 128, 2.5
    source = torch.randn((tokens, hidden), dtype=torch.bfloat16, device=device) * 0.25
    weight = torch.randn((experts, hidden), dtype=torch.bfloat16, device=device) * 0.25
    bias = torch.randn((experts,), dtype=torch.float32, device=device) * 0.1
    valid_tokens = torch.tensor([tokens], dtype=torch.int32, device=device)

    with _make_session(device) as session:
        splitk = router_ops.PreparedInkling2SplitKRouter(
            source,
            weight,
            bias,
            session=session,
            name="splitk_graph",
            route_scale=route_scale,
            num_valid_tokens=valid_tokens,
        ).functional(session=session)
        session.tune()
        assert splitk.plan.prepared.owners == ()

        expected = splitk(source, num_valid_tokens=valid_tokens)
        graph = torch.cuda.CUDAGraph(keep_graph=True)
        with session.capture(), torch.cuda.graph(graph):
            captured = splitk(source, num_valid_tokens=valid_tokens)
        session.freeze()

        status, _, count = driver.cuGraphGetNodes(graph.raw_cuda_graph())
        assert status == driver.CUresult.CUDA_SUCCESS
        assert count == 2

        for _ in range(3):
            before = torch.cuda.memory_stats()["allocation.all.allocated"]
            graph.replay()
            torch.cuda.synchronize()
            assert torch.cuda.memory_stats()["allocation.all.allocated"] == before
            assert torch.equal(captured.ids, expected.ids)
            torch.testing.assert_close(captured.weights, expected.weights, rtol=0, atol=0)

        # In-place input and valid-token mutation updates captured outputs on replay.
        new_source = torch.randn((tokens, hidden), dtype=torch.bfloat16, device=device) * 0.25
        source.copy_(new_source)
        new_valid = max(1, tokens - 2) if tokens > 1 else 0
        valid_tokens.fill_(new_valid)
        graph.replay()
        torch.cuda.synchronize()
        expected_updated = splitk(source, num_valid_tokens=valid_tokens)
        assert torch.equal(captured.ids, expected_updated.ids)
        torch.testing.assert_close(captured.weights, expected_updated.weights, rtol=0, atol=0)
        graph.reset()


@torch.no_grad()
def test_prepared_loop_layer_uses_splitk_router_live_on_sm12x():
    """PreparedLoopLayer._build_router activates SplitKRouter without RouterScratch on live SM120/SM121."""
    device = _require_sm12x_cuda()
    from hyperflare_recipes.components.moe import RouterScratch
    from hyperflare_recipes.recipes.inkling2.mini_decoder import PreparedLoopLayer
    from ignition.preparation.examples import declaration_tensor

    torch.manual_seed(613)
    tokens, hidden, experts = 4, 2304, 128
    source = torch.randn((tokens, hidden), dtype=torch.bfloat16, device=device) * 0.25
    weights = SimpleNamespace(
        router=torch.randn((experts, hidden), dtype=torch.bfloat16, device=device) * 0.25,
        correction=torch.randn((experts,), dtype=torch.float32, device=device) * 0.1,
    )
    text = SimpleNamespace(experts=experts, experts_per_token=8, route_scale=2.5)
    meta = SimpleNamespace(live_counts=torch.tensor([3], dtype=torch.int32, device=device))

    examples: dict = {}

    def example(role, shape, dtype=torch.bfloat16):
        return declaration_tensor(examples, "inkling.mlp." + role, shape, dtype, device)

    with _make_session(device) as session:
        layer = object.__new__(PreparedLoopLayer)
        routes = layer._build_router(
            source,
            weights,
            text,
            meta,
            tokens=tokens,
            session=session,
            name="live_loop",
            example=example,
            examples=examples,
        )
        assert routes is None
        assert layer.splitk_router is not None
        assert layer.router is None
        assert layer.router_projection is None
        session.tune()
        out = layer._route(source, meta)
        assert out.ids.shape == (tokens, 8)
        assert out.weights.shape == (tokens, 8)
        assert (out.ids[3:] == -1).all()
        assert (out.weights[3:] == 0.0).all()
        assert (out.ids[:3] >= 0).all() and (out.ids[:3] < experts).all()
        assert torch.isfinite(out.weights[:3]).all()
        # Sanity check RouterScratch symbol remains functional for >8-token paths.
        wide_scratch = RouterScratch.allocate(16, device, experts=experts, top_k=8)
        assert wide_scratch.ids.shape == (16, 8)


@torch.no_grad()
@pytest.mark.parametrize("tokens", [1, 4, 8, 16])
@pytest.mark.parametrize("streams,addend", [(1, False), (1, True), (3, False), (3, True)])
def test_vec_residual_mix_parity_against_triton_and_fp32_sm12x(monkeypatch, tokens, streams, addend):
    """Unmocked PreparedResidualMix selects PreparedVecResidualMix and matches Triton and FP32 references."""
    device = _require_sm12x_cuda()
    import hyperflare_recipes.recipes.inkling2.residual as residual_mod

    torch.manual_seed(701 + tokens + streams * 13 + int(addend) * 29)
    hidden, sources, eps = 2304, 2, 1e-6
    inputs = tuple(torch.randn((tokens, hidden), dtype=torch.bfloat16, device=device) for _ in range(sources))
    add = torch.randn((tokens, hidden), dtype=torch.bfloat16, device=device) if addend else None
    queries = torch.randn((streams, hidden), dtype=torch.float32, device=device) * (hidden ** -0.5)
    norms = tuple(torch.randn((hidden,), dtype=torch.bfloat16, device=device) for _ in range(streams))

    assert vec_res_ops.supports_vec_residual_mix(tokens, hidden, sources, device)
    with _make_session(device) as session:
        op = residual_mod.PreparedResidualMix(
            inputs[0],
            queries,
            norms,
            sources=sources,
            eps=eps,
            session=session,
            name="sm12x_vec_mix",
            addend=addend,
        )
        assert op._vec_mix is not None
        assert op.fused_compiled is None
        session.tune()
        assert op._vec_mix.plan.prepared.owners == ()
        actual = op(inputs, addend=add)

    monkeypatch.setattr(residual_mod, "supports_vec_residual_mix", lambda *_a: False)
    triton_op = residual_mod.PreparedResidualMix(
        inputs[0],
        queries,
        norms,
        sources=sources,
        eps=eps,
        session=None,
        name="triton_ref",
        addend=addend,
    )
    assert triton_op._vec_mix is None
    triton_ref = triton_op(inputs, addend=add)
    fp32_ref = _fp32_vec_residual_reference(inputs, queries, norms, addend=add, eps=eps)

    for s in range(streams):
        assert torch.isfinite(actual[s]).all()
        torch.testing.assert_close(actual[s], triton_ref[s], rtol=1e-2, atol=1e-2)
        torch.testing.assert_close(actual[s], fp32_ref[s], rtol=2e-2, atol=2e-2)
        rel_l2 = (actual[s].float() - triton_ref[s].float()).norm() / triton_ref[s].float().norm()
        assert rel_l2.item() <= 1e-3


@torch.no_grad()
@pytest.mark.parametrize("tokens,streams,addend", [(1, 1, False), (1, 3, True), (8, 3, False), (16, 1, True)])
def test_vec_residual_mix_single_node_cudagraph_and_replay_sm12x(tokens, streams, addend):
    """PreparedResidualMix captures as strictly 1 CUDA graph node and replays with zero allocations."""
    device = _require_sm12x_cuda()
    from cuda.bindings import driver
    from hyperflare_recipes.recipes.inkling2.residual import PreparedResidualMix

    torch.manual_seed(809 + tokens * 5 + streams * 11 + int(addend))
    hidden, sources, eps = 2304, 2, 1e-6
    inputs = tuple(torch.randn((tokens, hidden), dtype=torch.bfloat16, device=device) for _ in range(sources))
    add = torch.randn((tokens, hidden), dtype=torch.bfloat16, device=device) if addend else None
    queries = torch.randn((streams, hidden), dtype=torch.float32, device=device) * (hidden ** -0.5)
    norms = tuple(torch.randn((hidden,), dtype=torch.bfloat16, device=device) for _ in range(streams))

    with _make_session(device) as session:
        op = PreparedResidualMix(
            inputs[0],
            queries,
            norms,
            sources=sources,
            eps=eps,
            session=session,
            name="sm12x_vec_graph",
            addend=addend,
        )
        assert op._vec_mix is not None
        session.tune()
        assert op._vec_mix.plan.prepared.owners == ()

        expected = op(inputs, addend=add)
        graph = torch.cuda.CUDAGraph(keep_graph=True)
        with session.capture(), torch.cuda.graph(graph):
            outputs = op(inputs, addend=add)
        session.freeze()

        status, _, count = driver.cuGraphGetNodes(graph.raw_cuda_graph())
        assert status == driver.CUresult.CUDA_SUCCESS
        assert count == 1

        for _ in range(3):
            before = torch.cuda.memory_stats()["allocation.all.allocated"]
            graph.replay()
            torch.cuda.synchronize()
            assert torch.cuda.memory_stats()["allocation.all.allocated"] == before
            for got, want in zip(outputs, expected, strict=True):
                torch.testing.assert_close(got, want, rtol=0, atol=0)

        # In-place input mutation updates captured outputs on replay.
        for src in inputs:
            src.normal_()
        if add is not None:
            add.normal_()
        graph.replay()
        torch.cuda.synchronize()
        updated = op(inputs, addend=add)
        for got, want in zip(outputs, updated, strict=True):
            torch.testing.assert_close(got, want, rtol=0, atol=0)
        graph.reset()


@torch.no_grad()
def test_vec_residual_mix_shared_weights_and_fallback_sm12x():
    """Shared norms reuse one persistent FP32 weight and ineligible shapes fall back cleanly on SM12x."""
    device = _require_sm12x_cuda()
    from hyperflare_recipes.recipes.inkling2.residual import PreparedResidualMix

    hidden, streams = 2304, 3
    src_a = torch.zeros((4, hidden), dtype=torch.bfloat16, device=device)
    src_b = torch.zeros((8, hidden), dtype=torch.bfloat16, device=device)
    queries = torch.randn((streams, hidden), dtype=torch.float32, device=device) * (hidden ** -0.5)
    norms = tuple(torch.randn((hidden,), dtype=torch.bfloat16, device=device) for _ in range(streams))
    examples: dict = {}

    with _make_session(device) as session:
        first = PreparedResidualMix(
            src_a, queries, norms, sources=2, eps=1e-6, session=session, name="mix_a", examples=examples,
        )
        second = PreparedResidualMix(
            src_b, queries, norms, sources=2, eps=1e-6, session=session, name="mix_b", examples=examples,
        )
        assert first._vec_mix is not None and second._vec_mix is not None
        assert first._vec_mix.weight is second._vec_mix.weight
        assert first._vec_mix.weight.data_ptr() == second._vec_mix.weight.data_ptr()

        # Ineligible shapes fall back to Triton cleanly on SM12x.
        fallback_3src = PreparedResidualMix(
            src_a, queries, norms, sources=3, eps=1e-6, session=session, name="mix_3src",
        )
        assert fallback_3src._vec_mix is None
        assert fallback_3src.fused_compiled is not None

        wide_tokens = 17 if torch.cuda.get_device_capability(0) == (12, 1) else 33
        src_wide = torch.zeros((wide_tokens, hidden), dtype=torch.bfloat16, device=device)
        fallback_wide = PreparedResidualMix(
            src_wide, queries, norms, sources=2, eps=1e-6, session=session, name="mix_wide",
        )
        assert fallback_wide._vec_mix is None
        assert fallback_wide.fused_compiled is not None
        session.tune()
        assert first._vec_mix.plan.prepared.owners == ()
        assert second._vec_mix.plan.prepared.owners == ()


@torch.no_grad()
def test_sm121_40sm_portability_parity():
    """Both operators preserve numerical parity under limit_active_sm_count(40) (40-SM Spark SKUs)."""
    device = _require_sm12x_cuda()
    from b12x._lib.utils.device import limit_active_sm_count
    from hyperflare_recipes.components.linear import UnquantizedProjection
    from hyperflare_recipes.components.moe import PreparedRouter, RouterScratch
    import hyperflare_recipes.recipes.inkling2.residual as residual_mod

    with limit_active_sm_count(40):
        torch.manual_seed(977)
        hidden, experts, tokens, route_scale = 2304, 128, 8, 2.5
        source = torch.randn((tokens, hidden), dtype=torch.bfloat16, device=device) * 0.25
        weight = torch.randn((experts, hidden), dtype=torch.bfloat16, device=device) * 0.25
        bias = torch.randn((experts,), dtype=torch.float32, device=device) * 0.1
        valid_tokens = torch.tensor([6], dtype=torch.int32, device=device)
        logits_ex = torch.empty((tokens, experts), dtype=torch.float32, device=device)

        # Verify large (4608, 256) router shape stays rejected on SM121.
        if torch.cuda.get_device_capability(0) == (12, 1):
            big_s = torch.empty((4, 4608), dtype=torch.bfloat16, device=device)
            big_w = torch.empty((256, 4608), dtype=torch.bfloat16, device=device)
            big_b = torch.empty((256,), dtype=torch.float32, device=device)
            assert not router_ops.splitk_router_eligible(big_s, big_w, big_b, top_k=8)

        with _make_session(device) as session:
            splitk = router_ops.PreparedInkling2SplitKRouter(
                source, weight, bias, session=session, name="splitk_40sm",
                route_scale=route_scale, num_valid_tokens=valid_tokens,
            ).functional(session=session)
            ref_proj = UnquantizedProjection(
                source, weight, torch.empty_like(logits_ex), session=session, name="ref_proj_40sm",
            ).functional(session=session)
            ref_router = PreparedRouter(
                logits_ex, RouterScratch.allocate(tokens, device, experts=experts, top_k=8),
                session=session, name="ref_router_40sm", score_func="sigmoid", renormalize=True,
                routed_scaling_factor=route_scale, correction_bias=bias, num_valid_tokens=valid_tokens,
            ).functional(session=session)

            inputs = tuple(torch.randn((16, hidden), dtype=torch.bfloat16, device=device) for _ in range(2))
            add = torch.randn((16, hidden), dtype=torch.bfloat16, device=device)
            queries = torch.randn((3, hidden), dtype=torch.float32, device=device) * (hidden ** -0.5)
            norms = tuple(torch.randn((hidden,), dtype=torch.bfloat16, device=device) for _ in range(3))
            vec_op = residual_mod.PreparedResidualMix(
                inputs[0], queries, norms, sources=2, eps=1e-6,
                session=session, name="vec_40sm", addend=True,
            )
            assert vec_op._vec_mix is not None
            session.tune()

            r_actual = splitk(source, num_valid_tokens=valid_tokens)
            r_expected = ref_router(ref_proj(source), num_valid_tokens=valid_tokens)
            assert torch.equal(r_actual.ids, r_expected.ids)
            torch.testing.assert_close(r_actual.weights, r_expected.weights, rtol=1e-4, atol=1e-4)

            v_actual = vec_op(inputs, addend=add)
            v_ref = _fp32_vec_residual_reference(inputs, queries, norms, addend=add, eps=1e-6)
            for got, want in zip(v_actual, v_ref, strict=True):
                torch.testing.assert_close(got, want, rtol=2e-2, atol=2e-2)
