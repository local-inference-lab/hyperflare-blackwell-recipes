# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU contracts for Qwen shared-expert schedule selection and binding."""

import pickle
from contextlib import contextmanager
from functools import partial
from types import SimpleNamespace

import pytest
import torch
from b12x.gemm import bf16_gemv
from b12x.moe import fused_moe
from b12x.norm import hyperconnection
from ignition.preparation import forward_metadata, tuning
from ignition.preparation.scratch import ScratchArena

from hyperflare_recipes.components import expert_overlap as overlap
from hyperflare_recipes.recipes.qwen38 import bootstrap, moe, staged
from tests.components.test_shared_expert_schedule_tuning import _FakePlan, _install_fake_race_harness


class _Plan:
    handle = 1

    def request(self, **kwargs):
        return SimpleNamespace(plan=self, **kwargs)

    def memory_requirements(self):
        return SimpleNamespace(scratch_nbytes=0)


class _Session:
    """Keep arena binding ahead of session finalizers, without preparing CUDA kernels."""

    autotune = True

    def __init__(self):
        self.arena = ScratchArena("cpu")
        self.arena._auxiliary_stream = SimpleNamespace(cuda_stream=1)
        self.requests = []
        self.finalizers = []
        self.events = []

    def declare(self, requests, *, coordinator):
        self.requests.extend(requests)

    def register_finalizer(self, callback):
        self.finalizers.append(callback)

    def finalize(self, *, rebind=False):
        if rebind:
            # TP layout reconciliation can run the arena callbacks twice.
            for callback in self.arena._finalizers:
                callback()
        self.arena.freeze()
        self.arena.finalize()
        for callback in self.finalizers:
            callback()
        self.finalizers.clear()
        self.requests.clear()


class _Experts:
    def __init__(self, source, weights, *args, workspace, session, **kwargs):
        self.plan = _Plan()
        self.reduces_into_shared = weights.reduce
        self._is_tiered_routed_experts = weights.tiered
        self._use_direct_pool_decode = weights.direct
        self.events = session.events
        workspace.register_finalizer(partial(setattr, self, "binding", weights.binding))

    def functional(self, *, session):
        session.arena.register_finalizer(partial(setattr, self, "binding", None))
        return self

    def __call__(self, source, ids, weights, **kwargs):
        assert not self.reduces_into_shared
        self.events.append("experts")
        self.options = kwargs
        self.rows = source * (ids[:, :1] + 1)
        if kwargs.get("defer_join"):
            return self.rows, "prediction"
        return self.rows

    def stage_rows(self, source, ids, weights):
        assert self.reduces_into_shared
        self.events.append("stage")
        self.rows = source * (ids[:, :1] + 1)
        return SimpleNamespace(rows=self.rows)

    def reduce(self, shared, *, staged):
        self.events.append("reduce")
        assert staged.rows is self.rows
        return staged.rows + shared


def _swiglu(gate_up, *, out, **kwargs):
    gate, up = gate_up.chunk(2, dim=-1)
    out.copy_(torch.nn.functional.silu(gate) * up)


@pytest.fixture
def session(monkeypatch):
    session = _Session()
    monkeypatch.setattr(tuning, "RecordedPreparationSession", _Session)
    monkeypatch.setattr(moe, "PreparedRoutedExperts", _Experts)
    monkeypatch.setattr(bf16_gemv, "plan", lambda query: _Plan())
    monkeypatch.setattr(fused_moe, "plan_route_topk", lambda query: _Plan())
    monkeypatch.setattr(hyperconnection, "plan", lambda caps, **kwargs: _Plan())
    monkeypatch.setattr(hyperconnection, "run_swiglu", _swiglu)

    def project(source, weight, *, out, **kwargs):
        return torch.mm(source, weight.T, out=out)

    def route(plan, logits, selected, ids, weights, *, num_valid_tokens=None):
        session.events.append("route")
        values, indices = logits.float().topk(ids.shape[1])
        selected.copy_(values)
        ids.copy_(indices)
        weights.copy_(values.softmax(-1))
        if num_valid_tokens is not None:
            ids[num_valid_tokens.item():] = -1
            weights[num_valid_tokens.item():] = 0

    def shared(source, weights, scales, gains, activation_scales, kinds, outputs, workspace,
               plans, activation, limit, round_silu, stream, order, *args, dependency=None):
        joining = dependency is not None
        session.events.append(("join" if joining else "fork", order))
        if joining:
            session.join_dependency = dependency
        if order == int(joining):
            project(source, weights[0], out=outputs[0])
            _swiglu(outputs[0], out=outputs[1])
            project(outputs[1], weights[1], out=outputs[2])
            if len(weights) == 3:
                project(source, weights[2], out=outputs[3])

    monkeypatch.setattr(bf16_gemv, "mm", project)
    monkeypatch.setattr(fused_moe, "route_topk", route)
    monkeypatch.setattr(overlap, "_start_shared_expert", shared)
    monkeypatch.setattr(overlap, "_join_shared_expert",
                        lambda source, routed, *args: shared(source, *args, dependency=routed))
    return session


def _layer(session, *, rows=2, packed=False, num_experts=256, reduce=False, valid=False,
           implementation="micro", tc=False, direct=False, offloaded=False, tiered=False,
           prefill=False, a4=False, terms=None, reserve_sms=0, dense="auto", shard=False,
           encoded=False, separate=False, width=32):
    hidden = 2048 if num_experts == 256 else 2560
    source = torch.zeros(rows, hidden, dtype=torch.bfloat16)
    router = source.new_zeros(num_experts + 16, hidden)
    router[2, 0] = 1
    router[num_experts, 2] = 1
    up = source.new_zeros(2 * width, hidden)
    up[0, 0] = up[width, 1] = 1
    down = source.new_zeros(hidden, width)
    down[:, 0] = 1
    experts = SimpleNamespace(
        num_experts=num_experts, hidden_size=hidden, intermediate_size=32, format="modelopt_nvfp4",
        binding=SimpleNamespace(implementation=implementation, nvfp4_decode_tc_launches=() if tc else None),
        reduce=reduce, direct=direct, tiered=tiered, _is_offloaded_layer_scales=offloaded,
    )
    weights = moe.QwenMoeWeights(
        router[:num_experts], experts,
        moe.SharedExpertWeights(up, down, router[num_experts:num_experts + 1]),
        router_and_gate=router if packed else None, experts_a4_prefill=a4, experts_a4_prefill_terms=terms,
    )
    return moe.PreparedQwenMoe(
        source, weights, session=session, name=f"moe{len(session.requests)}", workspace=session.arena,
        scratch=moe.QwenMoeScratch.allocate(rows, "cpu", intermediate=width, hidden_size=hidden,
            num_experts=num_experts, top_k=8 if num_experts == 256 else 10, pack_router_and_gate=packed),
        projection_workspace=None if separate else session.arena, prefill=prefill, reserve_sms=reserve_sms,
        num_valid_tokens=torch.tensor([rows], dtype=torch.int32) if valid else None,
        shard_source=source[:1] if shard else None, shared_encoding=() if encoded else None,
        dense_activation_mode=dense,
    ).functional(session=session)


@pytest.mark.parametrize("options,deferred", [
    ({"rows": 1}, True), ({"rows": 2}, True), ({"rows": 3}, False), ({"rows": 256}, False),
    ({"implementation": "grouped"}, False), ({"tc": True}, False), ({"direct": True}, False),
])
def test_autotune_off_uses_materialized_binding(session, options, deferred):
    session.autotune_effort = "off"
    layer = _layer(session, **options)
    session.finalize()
    assert layer.experts.binding is None
    assert layer.concurrent_shared.defer_launch is deferred
    assert layer.shared_expert_schedule == ("overlap_deferred" if deferred else "overlap_immediate")
    assert layer._schedule_handle is None
    assert not hasattr(session, "_shared_expert_schedule_tuning")


@pytest.mark.parametrize("options", [{"offloaded": True}, {"tiered": True}, {"tiered": True, "direct": True}])
def test_offload_keeps_conservative_overlap_without_a_trial(session, options):
    layer = _layer(session, **options)
    session.finalize()
    assert layer.concurrent_shared.defer_launch is (not options.get("direct", False))
    assert layer._schedule_handle is None
    assert not overlap.has_shared_expert_schedule_targets(session)


@pytest.mark.parametrize("options", [{"rows": 257}, {"shard": True}, {"separate": True},
                                     {"encoded": True, "dense": "a16"}, {}])
def test_serial_only_layers_never_register(session, options):
    session.arena.overlap = bool(options)
    layer = _layer(session, **options)
    session.finalize()
    assert layer.shared_expert_schedule == "serial"
    assert layer._schedule_handle is layer._overlap_owner is layer.concurrent_shared is None
    assert not overlap.has_shared_expert_schedule_targets(session)


def test_schedule_keys_separate_routing_and_precision_contracts(session):
    variants = [
        {}, {"packed": True}, {"num_experts": 512}, {"prefill": True}, {"reserve_sms": 2},
        {"valid": True}, {"reduce": True}, {"dense": "a16"}, {"prefill": True, "a4": True},
        {"prefill": True, "a4": True, "terms": 2}, {"tc": True}, {"width": 64},
    ]
    layers = [_layer(session, **options) for options in variants]
    assert not overlap.has_shared_expert_schedule_targets(session)
    session.finalize()
    keys = [layer._schedule_handle.key for layer in layers]
    assert len(set(keys)) == len(variants)
    assert (keys[0].hidden, keys[0].sh_intermediate, keys[0].rows) == (2048, 32, 2)
    signature = keys[0].to_geometry()["routed_signature"]
    assert (signature["recipe"], signature["cls"]) == ("qwen38", "PreparedQwenMoe")
    assert (signature["num_experts"], signature["top_k"], signature["routed_intermediate"]) == (256, 8, 32)
    assert signature["gate_dtype"] == signature["router_dtype"] == "torch.bfloat16"
    assert signature["shared_gate_up_format"]["shape"] == (64, 2048)
    assert signature["shared_down_format"]["shape"] == (2048, 32)
    assert signature["experts_format"]["format"] == "modelopt_nvfp4"
    assert keys[-1].sh_intermediate == 64
    assert keys[2].hidden == 2560 and dict(keys[2].routed_signature)["top_k"] == 10
    assert layers[3]._build_schedule_trial().signature_kind == "prefill"
    overlap.bind_default_shared_expert_schedules(session)


@pytest.mark.parametrize("packed", [False, True])
@pytest.mark.parametrize("reduce", [False, True])
@pytest.mark.parametrize("valid", [False, True])
@pytest.mark.parametrize("schedule", overlap.BASE_SHARED_EXPERT_SCHEDULES)
def test_candidate_and_bound_execution(session, packed, reduce, valid, schedule):
    layer = _layer(session, rows=3, packed=packed, reduce=reduce, valid=valid)
    session.finalize()
    session.arena.release_preparation()
    assert layer._overlap_owner.mlp is layer._overlap_owner.arena is None
    source = torch.ones(3, layer.hidden_size, dtype=torch.bfloat16)
    source[:, 1] = torch.tensor([2, 3, 4])
    source[:, 2] = torch.tensor([-1, 0, 1])
    live = torch.tensor([2], dtype=torch.int32)
    routed = 3 * source
    if valid:
        routed[-1].zero_()
    projected = torch.nn.functional.silu(source[:, :1]) * source[:, 1:2]
    expected = routed + projected * torch.sigmoid(source[:, 2:3])
    result = layer._run_schedule(source, schedule=schedule, num_valid_tokens=live)
    torch.testing.assert_close(result, expected, rtol=0, atol=0)
    order = overlap.schedule_launch_order(schedule)
    events = ["route", "stage" if reduce else "experts"]
    if order is not None:
        events = [("fork", order), *events, ("join", order)]
        assert session.join_dependency is layer.experts.rows
    if reduce:
        events.append("reduce")
    else:
        assert layer.experts.options == ({"num_valid_tokens": live} if valid else {})
    assert session.events == events
    assert layer.concurrent_shared.schedule == layer.shared_expert_schedule == "overlap_immediate"
    layer.apply_shared_expert_schedule(schedule)
    assert layer._schedule_handle is None
    if schedule == "serial":
        assert layer._overlap_owner is layer.concurrent_shared is None
        with pytest.raises(ValueError, match="without an overlap owner"):
            layer._run_schedule(source, schedule="overlap_deferred")
    else:
        assert layer._overlap_owner is layer.concurrent_shared
        assert layer.concurrent_shared.launch_order == order
    session.events.clear()
    result = layer(source, num_valid_tokens=live if valid else None)
    torch.testing.assert_close(result, expected, rtol=0, atol=0)
    assert session.events == events


@pytest.mark.parametrize("packed", [False, True])
def test_bound_schedule_preserves_uncombined_outputs_and_prediction(session, packed):
    session.autotune = False
    layer = _layer(session, packed=packed, tiered=True)
    session.finalize()
    layer.experts._supports_defer_join = True
    pending = [None]
    source = torch.ones(2, layer.hidden_size, dtype=torch.bfloat16)
    routed, projected, gate = layer.parts_runtime(source, pending_pred_out=pending)
    assert pending == ["prediction"]
    assert session.join_dependency is routed
    assert gate.stride(0) == (layer.num_experts + 16 if packed else 1)
    separate = layer(source, combine_output=False)
    torch.testing.assert_close(separate, (routed, projected * torch.sigmoid(gate)))
    torch.testing.assert_close(sum(separate), layer(source))


@pytest.mark.parametrize("packed", [False, True])
def test_trial_forward_serialization_and_gate_plan(session, packed):
    layer = _layer(session, packed=packed, valid=packed)
    session.finalize()
    trial = layer._schedule_handle.make_trial()
    assert ("shared_gate" in dict(trial.plans)) is not packed
    if not packed:
        assert dict(trial.plans)["shared_gate"] is layer.shared.gate_projection.plan
    trial.produce_inputs[0]()
    for schedule in overlap.BASE_SHARED_EXPERT_SCHEDULES:
        forward = trial.build_candidate_forward(schedule)
        restored = forward_metadata.loads(forward_metadata.dumps(forward))
        assert restored.schedule == schedule
        assert restored.moe.concurrent_shared is restored.moe._overlap_owner
        assert all(getattr(restored.moe, name) is None for name in (
            "source", "scratch", "router_logits", "router", "routed_output", "output",
        ))
        assert (restored.live_counts is not None) is packed
        clone = pickle.loads(pickle.dumps(forward))
        clone()
        forward()
        torch.testing.assert_close(clone.output_buf, trial.output_tensor)
    overlap.bind_default_shared_expert_schedules(session)


def test_arena_rebind_registers_once_and_separate_gate_plans_race_separately(session, monkeypatch):
    events = _install_fake_race_harness(monkeypatch, winner={0: "serial", 1: "overlap_deferred"})
    first, second, other = (_layer(session) for _ in range(3))
    session.finalize(rebind=True)
    other.shared.gate_projection.plan = _FakePlan("different.gate")
    report = overlap.tune_shared_expert_schedules(session)
    assert [row["targets"] for row in report] == [2, 1]
    assert [kwargs["default"] for _, kwargs in events["race_calls"]] == ["overlap_deferred"] * 2
    assert set(events["validated_schedules"]) == set(overlap.BASE_SHARED_EXPERT_SCHEDULES)
    assert first._overlap_owner is second._overlap_owner is None
    assert other.concurrent_shared.defer_launch
    assert all(layer._schedule_handle is None for layer in (first, second, other))
    assert not overlap.has_shared_expert_schedule_targets(session)


@pytest.mark.parametrize("tiered", [False, True])
def test_stage_identity_includes_schedule_even_with_identical_overlap_flags(tiered):
    experts = SimpleNamespace(
        _is_tiered_routed_experts=tiered, _pred_weights_list=(), is_tiled_prefill=False,
        _use_direct_pool_decode=False, _use_direct_pool_prefill=False, _direct_pool_prefill_share_a1=False,
        _direct_pool_prefill_k_max=0, _has_tl_dma=False, _w_router_nvme=None, _bias_dma=None, _bias_nvme=None,
        runtime=SimpleNamespace(config=SimpleNamespace(predictor_mode="none")),
    )
    layer = SimpleNamespace(experts=experts, concurrent_shared=None)
    tags = {staged._moe_structural_tag(layer, None)}
    for schedule in overlap.BASE_SHARED_EXPERT_SCHEDULES:
        layer.shared_expert_schedule = schedule
        tags.add(staged._moe_structural_tag(layer, None))
    assert len(tags) == 4


def test_disabled_autotune_skips_bootstrap_race(session):
    session.autotune = False
    layer = _layer(session)
    session.finalize()
    report = {}
    bootstrap._tune_shared_expert_schedules(
        session, report, compile_decoder=True, coordinator=None, config=None,
        progress=None, core_storage=None, report=pytest.fail,
    )
    assert not report and layer._schedule_handle is None
    assert layer.shared_expert_schedule == "overlap_deferred"


@pytest.mark.parametrize("compile_decoder", [False, True])
def test_bootstrap_tunes_in_transient_storage_or_binds_defaults(session, monkeypatch, tmp_path, compile_decoder):
    layers = [_layer(session), _layer(session, tc=True)]
    session.finalize()
    calls = _install_fake_race_harness(monkeypatch, winner="serial")
    events = []

    @contextmanager
    def transient():
        events.append("enter")
        yield
        events.append("exit")

    @contextmanager
    def phase(progress, label):
        events.append(label)
        yield

    coordinator = SimpleNamespace(ranks=(0,), barrier=lambda *args: events.append("barrier"))
    monkeypatch.setattr(bootstrap, "phase", phase)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: events.append("empty"))
    report = {}
    bootstrap._tune_shared_expert_schedules(
        session, report, compile_decoder=compile_decoder, coordinator=coordinator,
        config=SimpleNamespace(kernel_cache=tmp_path), progress=None,
        core_storage=SimpleNamespace(transient=transient), report=events.append,
    )
    assert not overlap.has_shared_expert_schedule_targets(session)
    assert all(layer._schedule_handle is None for layer in layers)
    if compile_decoder:
        [(names, options)] = calls["capture_calls"]
        assert len(names) == 6
        assert options["coordinator"] is coordinator and options["cache_root"] == tmp_path
        assert all(layer.concurrent_shared is layer._overlap_owner is None for layer in layers)
        assert [row["implementation"] for row in report["shared_expert_schedules"]] == ["serial", "serial"]
        assert events[:3] == ["Tune shared-expert overlap", "enter", "barrier"]
        assert events[-3:] == ["exit", "empty", f"shared-expert overlap schedules: {report['shared_expert_schedules']}"]
    else:
        assert not calls["capture_calls"] and not events and not report
        assert [layer.concurrent_shared.schedule for layer in layers] == ["overlap_deferred", "overlap_immediate"]
