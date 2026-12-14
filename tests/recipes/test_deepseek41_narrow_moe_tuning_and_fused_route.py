# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU tests for sparse EP-local MoE tuning fixtures and fused route_topk wiring."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from hyperflare_recipes.components.moe import (
    PreparedRoutedExperts,
    PreparedRouter,
    RouterScratch,
    supports_route_topk_ep_local,
)
from hyperflare_recipes.fixtures.fused_moe import ExpertBenchmarkInputs
from hyperflare_recipes.recipes.deepseek41.decoder import PreparedLayer


@pytest.mark.parametrize("layout", ["interleaved", "contiguous"])
def test_expert_benchmark_inputs_ep_local_sparsity(layout: str):
    source = torch.zeros((32, 64), dtype=torch.bfloat16)
    local_experts = 96
    top_k = 6

    dense = ExpertBenchmarkInputs(
        source,
        experts=local_experts,
        top_k=top_k,
        allocate_router=RouterScratch.allocate,
    )
    assert bool((dense.routes >= 0).all())
    assert bool((dense.routes < local_experts).all())

    sparse = ExpertBenchmarkInputs(
        source,
        experts=local_experts,
        top_k=top_k,
        allocate_router=RouterScratch.allocate,
        ep_local_world_size=4,
        ep_expert_layout=layout,
    )
    assert sparse.routes.shape == dense.routes.shape
    assert bool((sparse.routes >= -1).all())
    assert bool((sparse.routes < local_experts).all())
    # Roughly 3/4 of routes belong to remote ranks and are masked to -1.
    masked_fraction = (sparse.routes < 0).float().mean().item()
    assert 0.50 < masked_fraction < 0.95

    sparse.producers[0]()
    assert torch.equal(sparse.router.ids, sparse.routes[0])
    assert bool((sparse.router.weights[sparse.router.ids < 0] == 0.0).all())
    if bool((sparse.router.ids >= 0).any()):
        assert bool((sparse.router.weights[sparse.router.ids >= 0] > 0.0).all())

    with pytest.raises(ValueError, match="ep_local_world_size"):
        ExpertBenchmarkInputs(
            source, experts=local_experts, top_k=top_k,
            allocate_router=RouterScratch.allocate, ep_local_world_size=0,
        )
    with pytest.raises(ValueError, match="EP expert layout"):
        ExpertBenchmarkInputs(
            source, experts=local_experts, top_k=top_k,
            allocate_router=RouterScratch.allocate, ep_local_world_size=4, ep_expert_layout="striped",
        )


def test_prepared_router_fused_ep_local_and_fallback():
    logits = torch.zeros((8, 32), dtype=torch.float32)
    scratch = RouterScratch.allocate(8, torch.device("cpu"), experts=32, top_k=4)
    ep_rank = torch.tensor([2], dtype=torch.int32)

    captured_invocations = []
    captured_calls = []

    class _FakePlan:
        def __init__(self, query):
            self.query = query

        def request(self, *, name, prepare_call):
            return SimpleNamespace(name=name, prepare_call=prepare_call)

    def _fake_plan_route_topk(inv):
        captured_invocations.append(inv)
        return _FakePlan(inv)

    def _fake_route_topk(plan, x, sel, ids, wts, **opts):
        captured_calls.append(opts)

    if supports_route_topk_ep_local():
        with (
            patch("hyperflare_recipes.components.moe.fused_moe.plan_route_topk", _fake_plan_route_topk),
            patch("hyperflare_recipes.components.moe.fused_moe.route_topk", _fake_route_topk),
            patch("hyperflare_recipes.components.moe.declare", lambda session, reqs: None),
        ):
            router = PreparedRouter(
                logits,
                scratch,
                session=SimpleNamespace(),
                name="narrow.topk",
                ep_world_size=4,
                ep_layout="interleaved",
                ep_rank=ep_rank,
            )
            assert router.ep_local_fused is True
            assert captured_invocations[-1].ep_world_size == 4
            assert captured_invocations[-1].ep_layout == "interleaved"
            router.functional(session=SimpleNamespace())
            router(logits)
            assert captured_calls[-1]["ep_rank"] is ep_rank

    # Fallback when b12x does not expose ep_world_size on RouteTopKInvocation.
    captured_invocations.clear()
    captured_calls.clear()
    with (
        patch("hyperflare_recipes.components.moe.supports_route_topk_ep_local", return_value=False),
        patch("hyperflare_recipes.components.moe.fused_moe.plan_route_topk", _fake_plan_route_topk),
        patch("hyperflare_recipes.components.moe.fused_moe.route_topk", _fake_route_topk),
        patch("hyperflare_recipes.components.moe.declare", lambda session, reqs: None),
    ):
        router_fb = PreparedRouter(
            logits,
            scratch,
            session=SimpleNamespace(),
            name="narrow.topk.fb",
            ep_world_size=4,
            ep_layout="contiguous",
            ep_rank=ep_rank,
        )
        assert router_fb.ep_local_fused is False
        router_fb.functional(session=SimpleNamespace())
        router_fb(logits)
        assert "ep_rank" not in captured_calls[-1]

    # Validation checks on ep_world_size, ep_layout, ep_rank, and integrated routing guard.
    with pytest.raises(ValueError, match="ep_world_size"):
        PreparedRouter(logits, scratch, session=SimpleNamespace(), name="bad", ep_world_size=0)
    with pytest.raises(ValueError, match="EP expert layout"):
        PreparedRouter(logits, scratch, session=SimpleNamespace(), name="bad", ep_layout="invalid")
    with pytest.raises(ValueError, match="must divide num_experts"):
        PreparedRouter(
            logits, scratch, session=SimpleNamespace(), name="bad", ep_world_size=3, ep_rank=ep_rank
        )
    with pytest.raises(ValueError, match="int32 \\[1\\] ep_rank"):
        PreparedRouter(
            logits, scratch, session=SimpleNamespace(), name="bad",
            ep_world_size=4, ep_rank=torch.tensor([2], dtype=torch.int64),
        )
    with pytest.raises(ValueError, match="int32 \\[1\\] ep_rank"):
        PreparedRouter(
            logits, scratch, session=SimpleNamespace(), name="bad",
            ep_world_size=4, ep_rank=torch.tensor(2, dtype=torch.int32),
        )


def test_prepared_layer_ep_local_routes_skips_filter_when_fused():
    layer = object.__new__(PreparedLayer)
    layer.ep_local_only = True
    layer.world_size = 4
    layer.ep_total_experts = 32
    layer.ep_expert_layout = "interleaved"
    layer.ep_rank_tensor = torch.tensor([1], dtype=torch.int32)

    raw_ids = torch.tensor([[0, 1, 2, 5]], dtype=torch.int32)
    raw_weights = torch.tensor([[0.25, 0.25, 0.25, 0.25]], dtype=torch.float32)

    # When fused in route_topk, _ep_local_routes returns tensors unchanged.
    layer.router = SimpleNamespace(ep_local_fused=True)
    out_ids, out_weights = layer._ep_local_routes(raw_ids, raw_weights)
    assert out_ids is raw_ids
    assert out_weights is raw_weights

    # When not fused, _ep_local_routes filters to rank 1 interleaved (ids 1 -> 0, 5 -> 1; 0, 2 -> -1).
    layer.router = SimpleNamespace(ep_local_fused=False)
    filt_ids, filt_weights = layer._ep_local_routes(raw_ids, raw_weights)
    assert torch.equal(filt_ids, torch.tensor([[-1, 0, -1, 1]], dtype=torch.int32))
    assert torch.equal(filt_weights, torch.tensor([[0.0, 0.25, 0.0, 0.25]], dtype=torch.float32))


def test_prepared_routed_experts_rejects_integrated_fused_ep_router():
    class _FakeExperts:
        num_experts = 96
        has_csf_blocks = False
        representation = None
        nvfp4_csf = None
        plan = SimpleNamespace(activation=SimpleNamespace(outer_scale="token", a16_max_tokens=0, mode=SimpleNamespace(value="w4a8_mx")))
        w1_fp4 = w2_fp4 = w1_blockscale = w2_blockscale = w1_alphas = w2_alphas = a1_gscale = a2_gscale = torch.empty(0)

    with (
        patch("b12x.moe.fused_moe.materialize_scale_templates", lambda *a, **kw: None),
        patch("hyperflare_recipes.components.moe.record_numeric_tensor", lambda *a, **kw: None),
        pytest.raises(ValueError, match="integrated expert routing does not support fused EP-local routers"),
    ):
        PreparedRoutedExperts(
            torch.zeros((8, 64), dtype=torch.bfloat16),
            _FakeExperts(),
            torch.zeros((8, 6), dtype=torch.int32),
            torch.ones((8, 6), dtype=torch.float32),
            torch.zeros((8, 64), dtype=torch.bfloat16),
            session=SimpleNamespace(),
            name="test.experts",
            router=SimpleNamespace(ep_local_fused=True),
        )


def test_ep_local_capability_probes_cache_per_callable_and_respect_monkeypatch(monkeypatch):
    import inspect

    from hyperflare_recipes.components import moe as moe_mod

    real_signature = inspect.signature
    calls: list[object] = []

    def _counting_signature(obj, *args, **kwargs):
        calls.append(obj)
        return real_signature(obj, *args, **kwargs)

    def _route_without(num_tokens):
        return num_tokens

    def _route_with(num_tokens, ep_world_size=1):
        return num_tokens, ep_world_size

    def _exec_without(max_tokens):
        return max_tokens

    def _exec_with(max_tokens, ep_local_world_size=1):
        return max_tokens, ep_local_world_size

    class _UnhashableCallable:
        __hash__ = None

        def __call__(self, max_tokens, ep_local_world_size=1):
            return max_tokens, ep_local_world_size

    monkeypatch.setattr(moe_mod.inspect, "signature", _counting_signature)

    monkeypatch.setattr(moe_mod.fused_moe, "RouteTopKInvocation", _route_without)
    assert [moe_mod.supports_route_topk_ep_local() for _ in range(3)] == [False, False, False]
    assert calls.count(_route_without) == 1

    monkeypatch.setattr(moe_mod.fused_moe, "RouteTopKInvocation", _route_with)
    assert [moe_mod.supports_route_topk_ep_local() for _ in range(3)] == [True, True, True]
    assert calls.count(_route_with) == 1

    monkeypatch.setattr(moe_mod.fused_moe, "ExecutionCapacity", _exec_without)
    assert [moe_mod.supports_execution_ep_local() for _ in range(3)] == [False, False, False]
    assert calls.count(_exec_without) == 1

    monkeypatch.setattr(moe_mod.fused_moe, "ExecutionCapacity", _exec_with)
    assert [moe_mod.supports_execution_ep_local() for _ in range(3)] == [True, True, True]
    assert calls.count(_exec_with) == 1

    unhashable = _UnhashableCallable()
    monkeypatch.setattr(moe_mod.fused_moe, "ExecutionCapacity", unhashable)
    assert moe_mod.supports_execution_ep_local() is True


def test_prepared_routed_experts_strips_default_and_rejects_bool_ep_local_kwargs(monkeypatch):
    from hyperflare_recipes.components import moe_sm103, tiered_moe_offload

    seen: list[tuple[str, dict]] = []

    def _fake_sm103(source, experts, *args, **kwargs):
        seen.append(("sm103", kwargs))
        return "sm103-ok"

    def _fake_tiered(source, experts, *args, **kwargs):
        seen.append(("tiered", kwargs))
        return "tiered-ok"

    monkeypatch.setattr(moe_sm103, "Sm103RoutedExperts", _fake_sm103)
    monkeypatch.setattr(
        tiered_moe_offload.PreparedTieredRoutedExperts,
        "from_offloaded_scales",
        staticmethod(_fake_tiered),
    )

    for backend_cls, tag, label in (
        (moe_sm103.Sm103Experts, "sm103", "Sm103RoutedExperts"),
        (tiered_moe_offload.OffloadedLayerScales, "tiered", "PreparedTieredRoutedExperts"),
        (tiered_moe_offload.OffloadedTrellisLayer, "tiered", "PreparedTieredRoutedExperts"),
    ):
        fake_experts = object.__new__(backend_cls)
        if backend_cls is not moe_sm103.Sm103Experts:
            object.__setattr__(fake_experts, "_is_offloaded_layer_scales", True)
        seen.clear()
        result = PreparedRoutedExperts(
            None,
            fake_experts,
            ep_local_world_size=1,
            ep_expert_layout="contiguous",
            extra="keep",
        )
        assert result == f"{tag}-ok"
        assert seen == [(tag, {"extra": "keep"})]
        for bad_world in (4, True, 0):
            with pytest.raises(ValueError, match=label):
                PreparedRoutedExperts(None, fake_experts, ep_local_world_size=bad_world)
