# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Serialized expert candidates share bounded scratch and exact routing inputs."""

import os
from types import SimpleNamespace
import weakref

import pytest
import torch
from b12x._lib.scratch import ScratchBufferSpec, scratch_tensor

from hyperflare_recipes.components import moe
from hyperflare_recipes.fixtures import fused_moe as moe_fixtures
from ignition.preparation.scratch import ScratchArena


def test_expert_fixture_lifetime_belongs_to_its_producer_calls():
    source = torch.zeros(4, 32, dtype=torch.bfloat16)
    fixture = moe_fixtures.ExpertBenchmarkInputs(source, experts=16, top_k=4,
                                                allocate_router=moe.RouterScratch.allocate)
    owner = weakref.ref(fixture)
    producers = fixture.producers
    del fixture
    assert owner() is not None
    for produce in producers:
        produce()
    del produce, producers
    assert owner() is None


@pytest.mark.parametrize("a4_prefill", [False, True])
@pytest.mark.parametrize("tokens", [4, 17])
@pytest.mark.parametrize("storage", ["arena", "tensor"])
def test_candidate_cohort_reuses_exact_operands_and_one_arena(monkeypatch, tokens, storage, a4_prefill):
    source = torch.full((tokens, 32), 7, dtype=torch.bfloat16)
    ids = torch.zeros((tokens, 10), dtype=torch.int32)
    weights = torch.zeros((tokens, 10), dtype=torch.float32)
    output = torch.zeros_like(source)
    planes = {name: torch.zeros(16, dtype=torch.uint8) for name in
              ("w1_fp4", "w2_fp4", "w1_blockscale", "w2_blockscale",
               "w1_alphas", "w2_alphas", "a1_gscale", "a2_gscale")}
    experts = SimpleNamespace(num_experts=512, has_csf_blocks=False,
                              plan=SimpleNamespace(activation=SimpleNamespace(outer_scale="tensor")),
                              **planes, representation=None, nvfp4_csf=None,
                              _impl=SimpleNamespace(**planes, representation=None, nvfp4_csf=None))
    arena = ScratchArena("cpu")
    arena.reserve(256)
    if storage != "arena":
        arena.freeze()
    workspace = arena if storage == "arena" else arena.tensor
    resources, requests, runs = {}, [], []
    session = SimpleNamespace(prepare=lambda declarations: requests.extend(declarations))

    def specs(size):
        return (ScratchBufferSpec(name="workspace", shape=(size,),
            dtype=torch.uint8, device=torch.device("cpu")),)

    plan = SimpleNamespace(scratch_specs=lambda: specs(16),
        request=lambda **kwargs: SimpleNamespace(**kwargs))
    def plan_execution(**kwargs):
        assert kwargs["invocation"]["a4_prefill"] is a4_prefill
        assert kwargs["invocation"]["tuning_route_source"] == "b12x"
        assert kwargs["invocation"]["tuning_route_pattern"] == moe.TUNING_WORKLOAD_VERSION
        return plan

    monkeypatch.setattr(moe.fused_moe, "plan_execution", plan_execution)
    monkeypatch.setattr(moe.fused_moe, "bind", lambda plan, **kwargs: SimpleNamespace(**kwargs))
    finalizers = []
    monkeypatch.setattr(moe, "register_finalizer", lambda session, callback, **kwargs: finalizers.append(callback))
    router_plan = SimpleNamespace(query=SimpleNamespace(routed_scaling_factor=2.5))

    def route(*args, **kwargs):
        pytest.fail("expert tuning must use b12x synthetic routes")

    monkeypatch.setattr(moe.fused_moe, "route_topk", route)

    def resource(session, key, factory):
        if key not in resources:
            resources[key] = factory()
        return resources[key]

    monkeypatch.setattr(moe_fixtures, "benchmark_resource", resource)
    operator = moe.PreparedRoutedExperts(source, experts, ids, weights, output,
        session=session, name="prefill.layer0.experts", workspace=workspace,
        router_plan=router_plan, a4_prefill=a4_prefill)
    if storage == "arena":
        arena.freeze()
    assert operator.scratch is None

    def candidate(index, size):
        def bind(**kwargs):
            scratch_tensor(kwargs["scratch"], specs(size), owner="TP MoE")
            assert kwargs["a4_prefill"] is a4_prefill
            return SimpleNamespace(**kwargs)

        def run(binding):
            runs.append(index)
            binding.output.copy_(binding.a)
            binding.scratch.fill_(index + 1)

        return SimpleNamespace(scratch=SimpleNamespace(scratch_specs=lambda: specs(size)),
            bind=bind, run=run)

    calls = [requests[0].benchmark_call(candidate(index, size))
             for index, size in enumerate((32, 128, 256))]
    fixture = resources[("moe_inputs", "prefill.layer0.experts")]
    reference = moe_fixtures.ExpertBenchmarkInputs(source, experts=512, top_k=10,
        allocate_router=moe.RouterScratch.allocate,
        router_plan=router_plan)
    assert len(resources) == 1
    assert all(call.owners[0] is fixture and call.owners[1].data_ptr() == arena.tensor.data_ptr() for call in calls)
    assert all(call.output is fixture.output and call.owners[2].scratch.data_ptr() == arena.tensor.data_ptr() for call in calls)
    assert all(call.owners[3] is experts and call.owners[2].input_scales_static for call in calls)
    assert all(call.owners[2].a4_prefill is a4_prefill for call in calls)
    assert all(call.reset is None and call.restore is None for call in calls)
    assert all(call.produce is call.benchmark_producers[0] for call in calls)
    assert operator.scratch is None
    assert len(fixture.producers) == len(reference.routes) == 8
    for index in (0, 1, 2, 0):
        call = calls[index]
        for produce, expected_produce in zip(call.benchmark_producers, reference.producers, strict=True):
            fixture.source.fill_(float("nan"))
            fixture.router.ids.fill_(-1)
            fixture.router.weights.fill_(float("nan"))
            fixture.output.fill_(float("nan"))
            produce()
            expected_produce()
            assert torch.equal(fixture.source, reference.source)
            assert torch.equal(fixture.router.ids, reference.router.ids)
            assert torch.equal(fixture.router.weights, reference.router.weights)
            call.run()
            assert torch.equal(fixture.output, reference.source)
    assert runs == [index for index in (0, 1, 2, 0) for _ in fixture.producers]
    assert torch.all(source == 7) and not ids.count_nonzero() and not weights.count_nonzero()
    assert not output.count_nonzero()
    requests[0].prepare_call(candidate(0, 16))
    for finalize in finalizers:
        finalize()
    assert operator.scratch.data_ptr() == arena.tensor.data_ptr()
    assert operator.binding.a4_prefill is a4_prefill
    with pytest.raises((ValueError, RuntimeError), match=f"requires {512 if storage == 'arena' else 257}"):
        requests[0].benchmark_call(candidate(3, 257))
    tensors = (fixture.fixture, fixture.source, fixture.output, fixture.routes,
        *(getattr(fixture.router, field) for field in fixture.router.__dataclass_fields__),
        fixture.route_weights)
    storage = {value.untyped_storage().data_ptr(): value.untyped_storage().nbytes()
               for value in tensors if value is not None}
    assert fixture.nbytes == sum(storage.values())


@pytest.mark.parametrize("a4_prefill", [False, True])
@pytest.mark.parametrize("tokens", [1, 128])
def test_expert_precision_reaches_the_canonical_execution_query(monkeypatch, tokens, a4_prefill):
    from b12x.moe.fused_moe._impl import B12XFP4ExpertWeights, _PreparedWeightRepresentation
    from b12x.moe.fused_moe.weights import PreparedExperts

    api = moe.fused_moe
    weight_plan = api.plan_weights(
        source=api.PackedSource(format="modelopt_nvfp4", w13_layout="w13"),
        activation=api.ActivationSpec(mode="a16", nonlinearity="silu", io_dtype=torch.bfloat16),
        geometry=api.MoEGeometry(num_experts=2, hidden_size=256, intermediate_size=256))
    w13 = torch.empty((2, 512, 128), dtype=torch.uint8, device="meta")
    w2 = torch.empty((2, 256, 128), dtype=torch.uint8, device="meta")
    scales13 = torch.empty((2, 512, 16), dtype=torch.float8_e4m3fn, device="meta")
    scales2 = torch.empty((2, 256, 16), dtype=torch.float8_e4m3fn, device="meta")
    global_scales = torch.empty(2, device="meta")
    representation = _PreparedWeightRepresentation(quant_mode="w4a16",
        layout=weight_plan._impl.required_weight_layout("w4a16"),
        value=SimpleNamespace(w13=w13, w2=w2, w13_scale=scales13, w2_scale=scales2))
    experts = PreparedExperts(plan=weight_plan, _impl=B12XFP4ExpertWeights(
        plan=weight_plan._impl, w1_fp4=w13, w2_fp4=w2,
        w1_blockscale=scales13, w2_blockscale=scales2, w1_alphas=global_scales,
        w2_alphas=global_scales, a1_gscale=global_scales, a2_gscale=global_scales,
        representation=representation, a4_prefill_scales=True))
    declarations, finalizers = [], []
    session = SimpleNamespace(prepare=lambda requests: declarations.extend(requests))
    monkeypatch.setattr(moe, "register_finalizer", lambda _, callback, **kwargs: finalizers.append(callback))
    source = torch.empty((tokens, 256), dtype=torch.bfloat16, device="meta")
    operation = moe.PreparedRoutedExperts(source, experts,
        torch.empty((tokens, 1), dtype=torch.int32, device="meta"),
        torch.empty((tokens, 1), dtype=torch.float32, device="meta"), torch.empty_like(source),
        session=session, name="experts", a4_prefill=a4_prefill,
        routing=api.RoutingSpec(deterministic_output=False))
    assert experts._impl.a4_prefill_scales
    assert operation.plan.query.a4_prefill is a4_prefill
    assert operation.plan.invocation["a4_prefill"] is a4_prefill
    assert operation.plan.query.quant_modes == ("w4a16",)
    assert declarations[0].plan is operation.plan
    assert len(finalizers) == 1


@pytest.mark.parametrize("a4_prefill_terms,expected", [(None, 1), (1, 1), (2, 2)])
def test_expert_a4_prefill_terms_reaches_the_canonical_execution_query(monkeypatch, a4_prefill_terms, expected):
    from b12x.moe.fused_moe._impl import B12XFP4ExpertWeights, _PreparedWeightRepresentation
    from b12x.moe.fused_moe.weights import PreparedExperts

    api = moe.fused_moe
    weight_plan = api.plan_weights(
        source=api.PackedSource(format="modelopt_nvfp4", w13_layout="w13"),
        activation=api.ActivationSpec(mode="a16", nonlinearity="silu", io_dtype=torch.bfloat16, a4_prefill=True),
        geometry=api.MoEGeometry(num_experts=2, hidden_size=256, intermediate_size=256))
    w13 = torch.empty((2, 512, 128), dtype=torch.uint8, device="meta")
    w2 = torch.empty((2, 256, 128), dtype=torch.uint8, device="meta")
    scales13 = torch.empty((2, 512, 16), dtype=torch.float8_e4m3fn, device="meta")
    scales2 = torch.empty((2, 256, 16), dtype=torch.float8_e4m3fn, device="meta")
    global_scales = torch.empty(2, device="meta")
    representation = _PreparedWeightRepresentation(quant_mode="w4a16",
        layout=weight_plan._impl.required_weight_layout("w4a16"),
        value=SimpleNamespace(w13=w13, w2=w2, w13_scale=scales13, w2_scale=scales2))
    experts = PreparedExperts(plan=weight_plan, _impl=B12XFP4ExpertWeights(
        plan=weight_plan._impl, w1_fp4=w13, w2_fp4=w2,
        w1_blockscale=scales13, w2_blockscale=scales2, w1_alphas=global_scales,
        w2_alphas=global_scales, a1_gscale=global_scales, a2_gscale=global_scales,
        representation=representation, a4_prefill_scales=True))
    declarations, finalizers = [], []
    session = SimpleNamespace(prepare=lambda requests: declarations.extend(requests))
    monkeypatch.setattr(moe, "register_finalizer", lambda _, callback, **kwargs: finalizers.append(callback))
    source = torch.empty((128, 256), dtype=torch.bfloat16, device="meta")
    operation = moe.PreparedRoutedExperts(source, experts,
        torch.empty((128, 1), dtype=torch.int32, device="meta"),
        torch.empty((128, 1), dtype=torch.float32, device="meta"), torch.empty_like(source),
        session=session, name="experts", a4_prefill=True, a4_prefill_terms=a4_prefill_terms,
        routing=api.RoutingSpec(deterministic_output=False))
    assert operation.plan.query.a4_prefill is True
    assert operation.plan.query.controls["w4a16_a4_prefill_terms"] == expected
    if a4_prefill_terms is None:
        assert "a4_prefill_terms" not in operation.plan.invocation
    else:
        assert operation.plan.invocation["a4_prefill_terms"] == a4_prefill_terms


def test_host_mapped_experts_mark_reaches_tuning_invocation_without_active_storage(monkeypatch):
    from b12x.moe.fused_moe._impl import B12XFP4ExpertWeights, _PreparedWeightRepresentation
    from b12x.moe.fused_moe.weights import PreparedExperts

    api = moe.fused_moe
    weight_plan = api.plan_weights(
        source=api.PackedSource(format="modelopt_nvfp4", w13_layout="w13"),
        activation=api.ActivationSpec(mode="a16", nonlinearity="silu", io_dtype=torch.bfloat16, a4_prefill=False),
        geometry=api.MoEGeometry(num_experts=2, hidden_size=256, intermediate_size=256))

    def _make_experts():
        w13 = torch.empty((2, 512, 128), dtype=torch.uint8, device="meta")
        w2 = torch.empty((2, 256, 128), dtype=torch.uint8, device="meta")
        scales13 = torch.empty((2, 512, 16), dtype=torch.float8_e4m3fn, device="meta")
        scales2 = torch.empty((2, 256, 16), dtype=torch.float8_e4m3fn, device="meta")
        global_scales = torch.empty(2, device="meta")
        representation = _PreparedWeightRepresentation(
            quant_mode="w4a16",
            layout=weight_plan._impl.required_weight_layout("w4a16"),
            value=SimpleNamespace(w13=w13, w2=w2, w13_scale=scales13, w2_scale=scales2),
        )
        return PreparedExperts(plan=weight_plan, _impl=B12XFP4ExpertWeights(
            plan=weight_plan._impl, w1_fp4=w13, w2_fp4=w2,
            w1_blockscale=scales13, w2_blockscale=scales2, w1_alphas=global_scales,
            w2_alphas=global_scales, a1_gscale=global_scales, a2_gscale=global_scales,
            representation=representation, a4_prefill_scales=False))

    mapped = _make_experts()
    resident = _make_experts()
    moe.mark_host_mapped_experts(mapped)

    session = SimpleNamespace(prepare=lambda _requests: None)
    monkeypatch.setattr(moe, "register_finalizer", lambda *_a, **_k: None)
    source = torch.empty((8, 256), dtype=torch.bfloat16, device="meta")
    ids = torch.empty((8, 1), dtype=torch.int32, device="meta")
    weights = torch.empty((8, 1), dtype=torch.float32, device="meta")

    mapped_op = moe.PreparedRoutedExperts(
        source, mapped, ids, weights, torch.empty_like(source),
        session=session, name="mapped", routing=api.RoutingSpec(deterministic_output=False),
    )
    resident_op = moe.PreparedRoutedExperts(
        source, resident, ids, weights, torch.empty_like(source),
        session=session, name="resident", routing=api.RoutingSpec(deterministic_output=False),
    )
    assert mapped_op.plan.invocation.get("host_mapped_weights") is True
    assert "host_mapped_weights" not in resident_op.plan.invocation


def test_csf_scale_expansion_benchmark_forwards_prequantized_a_scales(monkeypatch):
    tokens = 4
    source = torch.zeros((tokens, 32), dtype=torch.float8_e4m3fn)
    a_scales = torch.zeros((tokens, 1), dtype=torch.uint8)
    ids = torch.zeros((tokens, 4), dtype=torch.int32)
    weights = torch.zeros((tokens, 4), dtype=torch.float32)
    output = torch.zeros((tokens, 32), dtype=torch.bfloat16)
    planes = {name: torch.zeros(16, dtype=torch.uint8) for name in
              ("w1_fp4", "w2_fp4", "w1_blockscale", "w2_blockscale",
               "w1_alphas", "w2_alphas", "a1_gscale", "a2_gscale")}
    active_buf = torch.zeros(16, dtype=torch.uint8)
    csf = SimpleNamespace(
        first=SimpleNamespace(fixed=None, exceptions=None, task_offsets=None, value_lut=None),
        second=SimpleNamespace(fixed=None, exceptions=None, task_offsets=None, value_lut=None),
        active=active_buf,
        indexed_scales=(),
    )
    experts = SimpleNamespace(
        num_experts=16,
        has_csf_blocks=True,
        plan=SimpleNamespace(activation=SimpleNamespace(outer_scale="token")),
        **planes,
        representation=None,
        nvfp4_csf=csf,
        _impl=SimpleNamespace(
            **planes,
            representation=None,
            nvfp4_csf=csf,
        ),
    )
    arena = ScratchArena("cpu")
    arena.reserve(256)
    resources, requests = {}, []
    session = SimpleNamespace(prepare=lambda declarations: requests.extend(declarations))
    specs = (ScratchBufferSpec(name="workspace", shape=(16,), dtype=torch.uint8, device=torch.device("cpu")),)
    scale_plan = SimpleNamespace(request=lambda **kwargs: SimpleNamespace(**kwargs))
    exec_plan = SimpleNamespace(scratch_specs=lambda: specs, request=lambda **kwargs: SimpleNamespace(**kwargs))

    monkeypatch.setattr(moe.fused_moe, "plan_scale_expansion", lambda *args, **kwargs: scale_plan)
    monkeypatch.setattr(moe.fused_moe, "plan_execution", lambda **kwargs: exec_plan)
    monkeypatch.setattr(moe, "register_finalizer", lambda *args, **kwargs: None)
    monkeypatch.setattr(moe_fixtures, "benchmark_resource", lambda _s, k, f: resources.setdefault(k, f()))
    monkeypatch.setattr(
        "b12x.preparation.capture_benchmark_call",
        lambda call: call,
    )

    moe.PreparedRoutedExperts(
        source, experts, ids, weights, output,
        session=session, name="prefill16384.layer0.experts", workspace=arena,
        a_scales=a_scales,
    )
    arena.freeze()
    assert len(requests) == 2
    scale_req, moe_req = requests

    scale_state = SimpleNamespace(bind=lambda **kwargs: SimpleNamespace(run=lambda: None, **kwargs))
    scale_req.benchmark_call(scale_state)
    fixture = resources[("moe_inputs", "prefill16384.layer0.experts")]
    assert fixture.a_scales is not None
    assert fixture.a_scales.shape == a_scales.shape and fixture.a_scales.dtype == a_scales.dtype

    bound = {}

    def moe_bind(**kwargs):
        bound.update(kwargs)
        return SimpleNamespace(**kwargs)

    moe_state = SimpleNamespace(
        scratch=SimpleNamespace(scratch_specs=lambda: specs),
        bind=moe_bind,
        run=lambda b: None,
    )
    moe_req.benchmark_call(moe_state)
    assert bound["a_scales"] is fixture.a_scales


def test_a4_prefill_terms_reaches_execution_invocation_only_and_validates(monkeypatch):
    source = torch.zeros((16, 32), dtype=torch.bfloat16)
    ids = torch.zeros((16, 4), dtype=torch.int32)
    weights = torch.zeros((16, 4), dtype=torch.float32)
    output = torch.zeros_like(source)
    planes = {name: torch.zeros(16, dtype=torch.uint8) for name in
              ("w1_fp4", "w2_fp4", "w1_blockscale", "w2_blockscale",
               "w1_alphas", "w2_alphas", "a1_gscale", "a2_gscale")}
    active_buf = torch.zeros(16, dtype=torch.uint8)

    def make_experts(*, outer_scale="tensor", csf=True):
        decoder = (
            SimpleNamespace(
                first=SimpleNamespace(fixed=None, exceptions=None, task_offsets=None, value_lut=None),
                second=SimpleNamespace(fixed=None, exceptions=None, task_offsets=None, value_lut=None),
                active=active_buf,
                indexed_scales=(),
            )
            if csf
            else None
        )
        return SimpleNamespace(
            num_experts=16,
            has_csf_blocks=csf,
            plan=SimpleNamespace(activation=SimpleNamespace(outer_scale=outer_scale)),
            **planes,
            representation=None,
            nvfp4_csf=decoder,
            _impl=SimpleNamespace(
                **planes,
                representation=None,
                nvfp4_csf=decoder,
            ),
        )

    specs = (ScratchBufferSpec(name="workspace", shape=(16,), dtype=torch.uint8, device=torch.device("cpu")),)
    seen = {}
    session = SimpleNamespace(prepare=lambda declarations: None)
    monkeypatch.setattr(moe, "register_finalizer", lambda session, callback, **kwargs: seen.setdefault("finalizers", []).append(callback))
    monkeypatch.setattr(
        moe.fused_moe,
        "plan_scale_expansion",
        lambda *args, **kwargs: seen.setdefault("scale_invocation", kwargs["invocation"]) and SimpleNamespace(
            request=lambda **kw: SimpleNamespace(**kw)
        ),
    )
    monkeypatch.setattr(
        moe.fused_moe,
        "plan_execution",
        lambda **kwargs: seen.setdefault("exec_invocation", kwargs["invocation"]) and SimpleNamespace(
            scratch_specs=lambda: specs, request=lambda **kw: SimpleNamespace(**kw)
        ),
    )
    monkeypatch.setattr(moe.fused_moe, "bind", lambda plan, **kwargs: seen.setdefault("bind_kwargs", kwargs) and SimpleNamespace(**kwargs))

    arena = ScratchArena("cpu")
    arena.reserve(256)
    moe.PreparedRoutedExperts(
        source, make_experts(), ids, weights, output,
        session=session, name="prefill.layer3.experts", workspace=arena,
        a4_prefill=True, a4_prefill_terms=2,
    )
    arena.freeze()
    assert "a4_prefill_terms" not in seen["scale_invocation"]
    assert seen["exec_invocation"]["a4_prefill"] is True
    assert seen["exec_invocation"]["a4_prefill_terms"] == 2
    for finalize in seen["finalizers"]:
        finalize()
    assert seen["bind_kwargs"]["a4_prefill"] is True
    assert "a4_prefill_terms" not in seen["bind_kwargs"]

    materialize_calls = []
    monkeypatch.setattr(
        moe.fused_moe,
        "materialize_scale_templates",
        lambda experts: materialize_calls.append(experts),
    )

    for name, experts_kw, call_kw, exc_type, match in (
        ("bad.bool", {"csf": False}, {"a4_prefill": True, "a4_prefill_terms": True}, TypeError, "integer"),
        ("bad.range", {"csf": False}, {"a4_prefill": True, "a4_prefill_terms": 3}, ValueError, "1 or 2"),
        ("bad.disabled", {"csf": False}, {"a4_prefill": False, "a4_prefill_terms": 2}, ValueError, "requires a4_prefill=True"),
        ("bad.token_outer", {"outer_scale": "token", "csf": False}, {"a4_prefill": True, "a4_prefill_terms": 2}, ValueError, "requires a4_prefill=True"),
    ):
        err_arena = ScratchArena("cpu")
        err_arena.reserve(256)
        before_calls = len(materialize_calls)
        with pytest.raises(exc_type, match=match):
            moe.PreparedRoutedExperts(
                source, make_experts(**experts_kw), ids, weights, output,
                session=session, name=name, workspace=err_arena, **call_kw,
            )
        assert len(materialize_calls) == before_calls


@pytest.mark.parametrize("has_csf", [False, True])
def test_prequant_mxfp8_tuning_binds_prequant_buffers_and_separates_invocation(monkeypatch, has_csf):
    source = torch.zeros((5, 64), dtype=torch.bfloat16)
    ids = torch.zeros((5, 6), dtype=torch.int32)
    weights = torch.zeros((5, 6), dtype=torch.float32)
    output = torch.zeros_like(source)
    planes = {name: torch.zeros(16, dtype=torch.uint8) for name in
              ("w1_fp4", "w2_fp4", "w1_blockscale", "w2_blockscale",
               "w1_alphas", "w2_alphas", "a1_gscale", "a2_gscale")}
    experts = SimpleNamespace(
        num_experts=32,
        has_csf_blocks=has_csf,
        plan=SimpleNamespace(
            source=SimpleNamespace(format="fp4_e8m0_k32"),
            activation=SimpleNamespace(mode="a8", outer_scale="expert"),
        ),
        **planes,
        representation=None,
        nvfp4_csf=None,
        _impl=SimpleNamespace(**planes, representation=None, nvfp4_csf=None),
    )
    arena = ScratchArena("cpu")
    arena.reserve(256)
    resources, requests, seen = {}, [], {}
    session = SimpleNamespace(prepare=lambda declarations: requests.extend(declarations))
    specs = (ScratchBufferSpec(name="workspace", shape=(32,), dtype=torch.uint8, device=torch.device("cpu")),)

    monkeypatch.setattr(moe.fused_moe, "materialize_scale_templates", lambda *a, **kw: None)
    monkeypatch.setattr(
        moe.fused_moe,
        "plan_scale_expansion",
        lambda *args, **kwargs: seen.setdefault("scale_invocation", kwargs["invocation"]) and SimpleNamespace(
            request=lambda **kw: SimpleNamespace(**kw)
        ),
    )
    monkeypatch.setattr(
        moe.fused_moe,
        "plan_execution",
        lambda **kwargs: seen.setdefault("exec_invocation", kwargs["invocation"]) and SimpleNamespace(
            scratch_specs=lambda: specs, request=lambda **kw: SimpleNamespace(**kw)
        ),
    )
    monkeypatch.setattr(moe.fused_moe, "bind", lambda plan, **kwargs: SimpleNamespace(**kwargs))
    monkeypatch.setattr(moe, "register_finalizer", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        moe_fixtures,
        "benchmark_resource",
        lambda session, key, factory: resources.setdefault(key, factory()),
    )
    if has_csf:
        import b12x.preparation as b12x_prep

        monkeypatch.setattr(b12x_prep, "capture_benchmark_call", lambda call: call)

    operator = moe.PreparedRoutedExperts(
        source, experts, ids, weights, output,
        session=session, name="decode.layer3.experts", workspace=arena,
        prequant_mxfp8=True,
    )
    arena.freeze()
    assert operator.prequant_mxfp8_tuning is True
    assert seen["exec_invocation"]["prequant_mxfp8"] is True
    if has_csf:
        assert "prequant_mxfp8" not in seen["scale_invocation"]
        scale_state = SimpleNamespace(bind=lambda **kw: SimpleNamespace(run=lambda: None, **kw))
        scale_call = requests[0].benchmark_call(scale_state)
        assert scale_call.owners[-1].prequant_a_values is not None

    bound_kwargs = []
    exec_request = requests[-1]
    candidate = SimpleNamespace(
        scratch=SimpleNamespace(scratch_specs=lambda: specs),
        bind=lambda **kw: bound_kwargs.append(kw) or SimpleNamespace(**kw),
        run=lambda binding: binding.output.copy_(binding.a),
    )
    bench_call = exec_request.benchmark_call(candidate)
    fixture = resources[("moe_inputs", "decode.layer3.experts")]
    assert len(resources) == 1
    assert fixture.prequant_a_values is not None
    assert fixture.prequant_a_scales is not None
    assert bound_kwargs[-1]["prequant_a_values"] is fixture.prequant_a_values
    assert bound_kwargs[-1]["prequant_a_scales"] is fixture.prequant_a_scales

    fixture.prequant_a_values.fill_(0)
    fixture.prequant_a_scales.fill_(0)
    bench_call.produce()
    expected_v, expected_s = moe_fixtures.quantize_mxfp8_fixture(fixture.fixture)
    assert torch.equal(fixture.prequant_a_values, expected_v)
    assert torch.equal(fixture.prequant_a_scales, expected_s)
    assert fixture.nbytes >= (
        fixture.prequant_a_values_fixture.nbytes
        + fixture.prequant_a_scales_fixture.nbytes
        + fixture.prequant_a_values.nbytes
        + fixture.prequant_a_scales.nbytes
    )

    prep_bound = []
    prep_candidate = SimpleNamespace(
        scratch=SimpleNamespace(scratch_specs=lambda: specs),
        bind=lambda **kw: prep_bound.append(kw) or SimpleNamespace(**kw),
        run=lambda binding: None,
    )
    exec_request.prepare_call(prep_candidate)
    assert prep_bound[-1]["prequant_a_values"].shape == (5, 64)
    assert prep_bound[-1]["prequant_a_values"].dtype == torch.uint8
    assert prep_bound[-1]["prequant_a_scales"].shape == (5, 2)
    assert prep_bound[-1]["prequant_a_scales"].dtype == torch.uint8
    assert bool(prep_bound[-1]["prequant_a_scales"].eq(127).all())


@pytest.mark.parametrize(
    ("source_format", "mode"),
    [("modelopt_nvfp4", "a4"), ("fp4_e8m0_k32", "a16")],
)
def test_prequant_mxfp8_tuning_ignores_non_w4a8_contracts(monkeypatch, source_format, mode):
    source = torch.zeros((4, 64), dtype=torch.bfloat16)
    ids = torch.zeros((4, 6), dtype=torch.int32)
    weights = torch.zeros((4, 6), dtype=torch.float32)
    output = torch.zeros_like(source)
    planes = {name: torch.zeros(16, dtype=torch.uint8) for name in
              ("w1_fp4", "w2_fp4", "w1_blockscale", "w2_blockscale",
               "w1_alphas", "w2_alphas", "a1_gscale", "a2_gscale")}
    experts = SimpleNamespace(
        num_experts=32,
        has_csf_blocks=False,
        plan=SimpleNamespace(
            source=SimpleNamespace(format=source_format),
            activation=SimpleNamespace(mode=mode, outer_scale="expert"),
        ),
        **planes,
        representation=None,
        nvfp4_csf=None,
        _impl=SimpleNamespace(**planes, representation=None, nvfp4_csf=None),
    )
    arena = ScratchArena("cpu")
    seen = {}
    session = SimpleNamespace(prepare=lambda declarations: None)
    specs = (ScratchBufferSpec(name="workspace", shape=(16,), dtype=torch.uint8, device=torch.device("cpu")),)
    monkeypatch.setattr(moe.fused_moe, "materialize_scale_templates", lambda *a, **kw: None)
    monkeypatch.setattr(
        moe.fused_moe,
        "plan_execution",
        lambda **kwargs: seen.setdefault("exec_invocation", kwargs["invocation"]) and SimpleNamespace(
            scratch_specs=lambda: specs, request=lambda **kw: SimpleNamespace(**kw)
        ),
    )
    monkeypatch.setattr(moe, "register_finalizer", lambda *args, **kwargs: None)
    operator = moe.PreparedRoutedExperts(
        source, experts, ids, weights, output,
        session=session, name="decode.layer3.experts", workspace=arena,
        prequant_mxfp8=True,
    )
    assert operator.prequant_mxfp8_tuning is False
    assert "prequant_mxfp8" not in seen["exec_invocation"]

    with pytest.raises(ValueError, match="prequant_mxfp8 cannot be combined"):
        moe.PreparedRoutedExperts(
            source, experts, ids, weights, output,
            session=session, name="decode.layer3.bad", workspace=arena,
            a_scales=torch.full((4, 2), 127, dtype=torch.uint8),
            prequant_mxfp8=True,
        )


@pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1" or not moe.fused_moe.is_supported(),
    reason="requires an explicitly assigned CUDA device and fused_moe support",
)
@torch.no_grad()
def test_prequant_mxfp8_fixture_matches_b12x_and_tunes_without_quant_penalty_cuda():
    from b12x._lib.quant.mxfp8_rows import quantize_mxfp8_rows_cute
    from ignition.preparation.tuning import RecordedPreparationSession

    device = torch.device("cuda:0")
    gen = torch.Generator(device="cpu").manual_seed(123)
    sample = torch.randn((8, 5120), generator=gen, dtype=torch.bfloat16).to(device)
    sample[1].zero_()
    sample[2, :32].zero_()
    sample[3, :32] = torch.tensor(600.0, dtype=torch.bfloat16, device=device)
    sample[4, :32] = torch.tensor(-1e-6, dtype=torch.bfloat16, device=device)
    values_fix, scales_fix = moe_fixtures.quantize_mxfp8_fixture(sample)
    values_cute = torch.empty((8, 5120), dtype=torch.uint8, device=device)
    scales_cute = torch.empty((8, 5120 // 32), dtype=torch.uint8, device=device)
    scales_mma = torch.empty(128 * (5120 // 32), dtype=torch.uint8, device=device)
    quantize_mxfp8_rows_cute(sample, values_cute, scales_cute, scales_mma, expected_m=8)
    torch.cuda.synchronize()
    assert torch.equal(values_fix, values_cute)
    assert torch.equal(scales_fix, scales_cute)

    hidden, inter, num_experts, tokens, top_k = 5120, 576, 32, 8, 6
    w_gen = torch.Generator(device="cpu").manual_seed(999)
    w13 = torch.randint(0, 256, (num_experts, 2 * inter, hidden // 2), generator=w_gen, dtype=torch.uint8).to(device)
    w2 = torch.randint(0, 256, (num_experts, hidden, inter // 2), generator=w_gen, dtype=torch.uint8).to(device)
    s13 = torch.randint(118, 122, (num_experts, 2 * inter, hidden // 32), generator=w_gen, dtype=torch.uint8).to(device)
    s2 = torch.randint(118, 122, (num_experts, hidden, inter // 32), generator=w_gen, dtype=torch.uint8).to(device)
    wplan = moe.fused_moe.plan_weights(
        source=moe.fused_moe.PackedSource(format="fp4_e8m0_k32", w13_layout="w31"),
        activation=moe.fused_moe.ActivationSpec(
            mode="a8", nonlinearity="silu", io_dtype=torch.bfloat16, swiglu_limit=10.0,
        ),
        geometry=moe.fused_moe.MoEGeometry(
            num_experts=num_experts, hidden_size=hidden, intermediate_size=inter,
        ),
    )
    experts = moe.fused_moe.prepare_weights(
        plan=wplan,
        weights=moe.fused_moe.PackedWeights(
            w13=w13, w2=w2, w13_block_scales=s13, w2_block_scales=s2,
            w13_global_scales=torch.ones(num_experts, dtype=torch.float32, device=device),
            w2_global_scales=torch.ones(num_experts, dtype=torch.float32, device=device),
        ),
    )
    arena = ScratchArena(device, overlap=True)
    src = torch.zeros((tokens, hidden), dtype=torch.bfloat16, device=device)
    rt = moe.RouterScratch.allocate(tokens, device, experts=num_experts, top_k=top_k)
    out = torch.zeros_like(src)
    with RecordedPreparationSession(
        device=device, checkpoint="prequant-w4a8-tuning-test",
        workload_schema="w4a8-prequant-m8", numerical_policy="checkpoint", compile_workers=4,
    ) as session:
        session.register_scratch(arena)
        op = moe.PreparedRoutedExperts(
            src, experts, rt.ids, rt.weights, out,
            session=session, name="decode.experts", workspace=arena, prequant_mxfp8=True,
        )
        assert op.prequant_mxfp8_tuning is True
        op.functional(session=session)
        session.tune(show_progress=False)
        arena.release_preparation()
        state = op.plan._prepared.state
        cfg = state.config
        print(
            f"tuned prequant_mxfp8=True: backend={cfg.backend} tile_n={cfg.micro_fc1_tile_n} "
            f"stg={cfg.micro_fc1_pipeline_stages} fq={cfg.compact_fuse_input_quantization} "
            f"accepts_prequant_mxfp8={op.accepts_prequant_mxfp8}"
        )
        # Verify fq=False compact micro skips the standalone quantizer when prequant buffers are bound.
        if getattr(state, "compact_launches", None) is not None and not cfg.compact_fuse_input_quantization:
            assert op.accepts_prequant_mxfp8 is True
            quant_calls = []
            orig_quant = state.compact_launches.quantize
            try:
                object.__setattr__(
                    state.compact_launches,
                    "quantize",
                    lambda *a, **kw: quant_calls.append(1) or orig_quant(*a, **kw),
                )
            except Exception:
                quant_calls = None
            if quant_calls is not None:
                try:
                    bench_resources = {}
                    bench_session = SimpleNamespace(
                        benchmark_resource=lambda key, factory: bench_resources.setdefault(key, factory()),
                    )
                    scratch = torch.empty(
                        state.scratch.scratch_specs()[0].nbytes, dtype=torch.uint8, device=device,
                    )
                    prequant_call = moe_fixtures.benchmark_call(
                        state, source=src, experts=experts, top_k=top_k, session=bench_session,
                        name="verify.prequant", workspace=scratch,
                        allocate_router=moe.RouterScratch.allocate, router_plan=None,
                        precision=op.precision, output_template=out, prequant_mxfp8=True,
                    )
                    prequant_call.produce()
                    prequant_call.run()
                    torch.cuda.synchronize()
                    assert quant_calls == []
                    ref_call = moe_fixtures.benchmark_call(
                        state, source=src, experts=experts, top_k=top_k, session=bench_session,
                        name="verify.standalone", workspace=scratch,
                        allocate_router=moe.RouterScratch.allocate, router_plan=None,
                        precision=op.precision, output_template=out, prequant_mxfp8=False,
                    )
                    ref_call.produce()
                    ref_call.run()
                    torch.cuda.synchronize()
                    assert quant_calls == [1]
                    assert torch.equal(prequant_call.output, ref_call.output)
                finally:
                    object.__setattr__(state.compact_launches, "quantize", orig_quant)
