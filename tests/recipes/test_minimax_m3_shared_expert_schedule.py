# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""MiniMax M3 shared-expert scheduling, output layouts, and preparation lifetimes."""

from contextlib import contextmanager
from types import SimpleNamespace

import pytest
import torch

from hyperflare_recipes.components.collectives import WeightedGroupSource
from hyperflare_recipes.components.expert_overlap import (
    BASE_SHARED_EXPERT_SCHEDULES,
    ConcurrentSharedExpert,
    has_shared_expert_schedule_targets,
    tune_shared_expert_schedules,
)
from hyperflare_recipes.components.mlp import MLPScratch, MLPWeights
from hyperflare_recipes.components.moe import RouterScratch
from hyperflare_recipes.recipes.minimax_m3 import bootstrap, decoder
from ignition.preparation.scratch import ScratchArena
from ignition.preparation.tuning import RecordedPreparationSession
from tests.components.test_shared_expert_schedule_tuning import _FakePlan, _install_fake_race_harness


class _Declarations(RecordedPreparationSession):
    """Collect child plans without materializing their CUDA kernels."""

    def __init__(self):
        self.autotune = True
        self.autotune_effort = "default"
        self.lock_gpu_clocks = False
        self.requests = []
        self.finalizers = []

    def declare(self, requests, *, coordinator=None):
        self.requests.extend(requests)

    def register_finalizer(self, callback):
        self.finalizers.append(callback)


class _Overlap(ConcurrentSharedExpert):
    """Record the effective fork and join orders without launching a CUDA stream."""

    def __init__(self, mlp, **kwargs):
        super().__init__(mlp, stream=SimpleNamespace(cuda_stream=1), **kwargs)
        self.orders = []

    def start(self, source, *, launch_order=None):
        self.orders.append(("start", self.launch_order if launch_order is None else launch_order))
        return source

    def finish(self, pending, routed, *, launch_order=None):
        self.orders.append(("finish", self.launch_order if launch_order is None else launch_order))
        return self.mlp(pending)


class _Experts:
    """Produce distinguishable branch values and poison unused grouped lanes."""

    def __init__(self, source, experts, ids, weights, output, *, router, route_output, **kwargs):
        self.plan = _FakePlan("experts")
        self.experts = experts
        self.router = router
        self.top_k = ids.shape[1]
        self.output_source = (output if route_output is None else
                              WeightedGroupSource(route_output, weights, ids, experts.num_experts))

    def functional(self, *, session):
        self.grouped_output = isinstance(self.output_source, WeightedGroupSource)
        self.integrated_routing = self.experts.integrated
        self._is_offloaded_layer_scales = self.experts.offload == "scales"
        self._is_tiered_routed_experts = self.experts.offload == "tiered"
        self.output_source = None
        return self

    def route(self, logits, *, num_valid_tokens):
        self.live = self.router.runtime_options(num_valid_tokens=num_valid_tokens)["num_valid_tokens"]
        selected, ids = logits.topk(self.top_k)
        ids[self.live.item():] = -1
        return RouterScratch(selected, ids.int(), torch.full_like(selected, 1 / self.top_k))

    def __call__(self, source, ids, weights, *, router_logits, selected_logits, num_valid_tokens):
        assert torch.equal(self.live, num_valid_tokens)
        if not self.grouped_output:
            return torch.where(ids[:, :1] >= 0, source / 2, 0.0)
        values = torch.stack([source * (i + 1) for i in range(self.top_k)], dim=1)
        ids[0, -1] = self.experts.num_experts
        values[0, -1] = float("nan")
        values[ids < 0] = float("nan")
        weights[ids < 0] = float("nan")
        return WeightedGroupSource(values, weights, ids, self.experts.num_experts)


@pytest.fixture
def session(monkeypatch):
    monkeypatch.setattr(decoder, "PreparedRoutedExperts", _Experts)
    monkeypatch.setattr(decoder, "ConcurrentSharedExpert", _Overlap)
    monkeypatch.setattr(decoder.UnquantizedProjection, "__call__", lambda op, x: x.float() @ op.weight.T)
    monkeypatch.setattr(decoder.PreparedMLP, "__call__", lambda op, x: x * 2)
    return _Declarations()


def _layer(session, *, tokens=3, dense=False, overlap=True, arena_overlap=True, grouped=False,
           integrated=True, offload=None, partial_dtype=torch.bfloat16, experts_format="nvfp4",
           num_experts=8, top_k=2, swiglu_limit=7.0, swiglu_alpha=1.702, routed_scaling_factor=2.0,
           **options):
    hidden = 16
    config = SimpleNamespace(hidden=hidden, text=dict(
        num_local_experts=num_experts, num_experts_per_tok=top_k, swiglu_limit=swiglu_limit,
        swiglu_alpha=swiglu_alpha, routed_scaling_factor=routed_scaling_factor,
    ))
    weights = SimpleNamespace(
        mlp=MLPWeights(torch.ones(32, hidden, dtype=torch.bfloat16), torch.ones(hidden, 16, dtype=torch.bfloat16)),
        router=torch.eye(num_experts, hidden), correction=torch.zeros(num_experts),
        experts=None if dense else SimpleNamespace(
            num_experts=num_experts, intermediate_size=32, format=experts_format, integrated=integrated,
            offload=offload, _is_offloaded_layer_scales=offload == "weights",
        ),
    )
    source = torch.zeros(tokens, hidden, dtype=torch.bfloat16)
    scratch = SimpleNamespace(
        partial=torch.empty_like(source, dtype=partial_dtype), experts=torch.empty_like(source),
        shared=MLPScratch.allocate(tokens, hidden, 16, "cpu"), dense=MLPScratch.allocate(tokens, hidden, 16, "cpu"),
        router=RouterScratch.allocate(tokens, "cpu", experts=num_experts, top_k=top_k),
        router_logits=torch.zeros(tokens, num_experts),
    )
    return decoder.PreparedFeedForward(
        weights, config, source, scratch, _metadata(tokens), session=session, name="ffn",
        workspace=ScratchArena("cpu", overlap=arena_overlap), overlap=overlap,
        route_output=torch.empty(tokens, top_k, hidden, dtype=source.dtype) if grouped else None,
        **options,
    )


def _metadata(live):
    return SimpleNamespace(live_counts=torch.tensor([live, 1], dtype=torch.int32))


def test_dense_layer_only_runs_mlp(session):
    layer = _layer(session, dense=True)
    assert layer.experts is layer.concurrent is layer.concurrent_shared is layer._overlap_owner is None
    assert layer.shared_expert_schedule == "serial"
    assert not has_shared_expert_schedule_targets(session)
    source = torch.arange(48, dtype=torch.bfloat16).reshape(3, 16)
    torch.testing.assert_close(layer(source, metadata=None), source * 2)


@pytest.mark.parametrize("settings, options", [
    ({"autotune": False}, {}),
    ({"autotune_effort": "off"}, {}),
    ({}, {"tune_overlap": False}),
    ({}, {"tokens": 257}),
    ({}, {"offload": "weights"}),
    ({}, {"offload": "scales"}),
    ({}, {"offload": "tiered"}),
])
def test_ineligible_layers_keep_immediate_overlap_without_targets(session, settings, options):
    vars(session).update(settings)
    layer = _layer(session, **options)
    assert layer.shared_expert_schedule == "overlap_immediate"
    assert layer.concurrent is layer.concurrent_shared is layer._overlap_owner
    assert layer.concurrent.launch_order == 0
    assert not has_shared_expert_schedule_targets(session)
    assert tune_shared_expert_schedules(session) == []


def test_registration_row_limit_is_inclusive(session):
    _layer(session, tokens=256)
    assert has_shared_expert_schedule_targets(session)


def test_serial_and_incompatible_workspace(session):
    layer = _layer(session, overlap=False)
    assert layer.shared_expert_schedule == "serial"
    assert layer.concurrent is layer.concurrent_shared is layer._overlap_owner is None
    with pytest.raises(RuntimeError, match="stream overlap is disabled"):
        _layer(session, arena_overlap=False)
    assert not has_shared_expert_schedule_targets(session)


def test_distinct_geometry_and_child_plans_do_not_coalesce(session, monkeypatch):
    variants = [
        {}, {"prefill": True}, {"combine_output": False}, {"grouped": True}, {"integrated": False},
        {"num_experts": 16}, {"top_k": 4}, {"swiglu_limit": 6.0}, {"swiglu_alpha": 1.5},
        {"routed_scaling_factor": 1.0}, {"partial_dtype": torch.float32}, {"experts_format": "mxfp4"},
    ]
    for options in variants:
        _layer(session, **options)
    different_plan = _layer(session)
    different_plan.experts.plan = _FakePlan("other-expert-kernel")
    _install_fake_race_harness(monkeypatch, winner="serial")
    report = tune_shared_expert_schedules(session)
    assert len(report) == len(variants) + 1
    assert all(entry["targets"] == 1 for entry in report)
    assert report[0]["geometry"] == report[-1]["geometry"]
    signatures = [entry["geometry"]["routed_signature"] for entry in report[:-1]]
    assert signatures[0]["recipe"] == "minimax_m3"
    assert signatures[0]["integrated_routing"] is True
    assert signatures[3]["grouped_output"] is True
    assert different_plan.concurrent is different_plan._overlap_owner is None


def test_bind_launch_order_and_release_serial_owner(session):
    layer = _layer(session, tune_overlap=False)
    source, metadata = torch.ones(3, 16, dtype=torch.bfloat16), _metadata(3)
    owner = layer.concurrent
    for schedule, order in (("overlap_deferred", 1), ("overlap_immediate", 0)):
        layer.apply_shared_expert_schedule(schedule)
        assert layer.shared_expert_schedule == schedule
        assert layer.concurrent is owner and owner.launch_order == order
        layer(source, metadata=metadata)
        assert owner.orders == [("start", order), ("finish", order)]
        owner.orders.clear()
    layer.apply_shared_expert_schedule("serial")
    assert layer.concurrent is layer.concurrent_shared is layer._overlap_owner is None
    assert layer.shared_expert_schedule == "serial"
    torch.testing.assert_close(layer(source, metadata=metadata), (source.float() / 2 + 2).bfloat16())
    assert not owner.orders
    with pytest.raises(ValueError, match="without an overlap owner"):
        layer.apply_shared_expert_schedule("overlap_immediate")
    with pytest.raises(ValueError, match="without an active overlap owner"):
        layer._run_schedule(source, schedule="overlap_deferred", num_valid_tokens=metadata.live_counts[:1])


def test_trial_override_is_isolated_and_requires_live_count(session):
    layer = _layer(session, partial_dtype=torch.float32)
    owner = layer.concurrent
    source = torch.ones(3, 16, dtype=torch.bfloat16)
    live = _metadata(2).live_counts[:1]
    for schedule, order in zip(BASE_SHARED_EXPERT_SCHEDULES, (None, 0, 1), strict=True):
        actual = layer._run_schedule(source, schedule=schedule, num_valid_tokens=live)
        assert owner.orders == ([] if order is None else [("start", order), ("finish", order)])
        owner.orders.clear()
        assert layer.shared_expert_schedule == "overlap_immediate"
        assert layer.concurrent_shared is layer._overlap_owner is owner and owner.launch_order == 0
        torch.testing.assert_close(actual[:2], torch.full((2, 16), 2.5))
        torch.testing.assert_close(actual[2], torch.full((16,), 2.0))
    with pytest.raises(ValueError, match="requires num_valid_tokens"):
        layer._run_schedule(source, schedule="serial", num_valid_tokens=None)


@pytest.mark.parametrize("partial_dtype", [torch.bfloat16, torch.float32])
def test_fused_branches_and_canonical_partial(session, partial_dtype):
    layer = _layer(session, partial_dtype=partial_dtype)
    source = torch.ones(3, 16, dtype=torch.bfloat16)
    metadata = _metadata(2)
    routed, shared = layer(source, metadata=metadata, combine_output=False)
    torch.testing.assert_close(shared, 2 * source)
    torch.testing.assert_close(routed[:2], source[:2] / 2)
    assert not routed[2].count_nonzero()
    expected = (routed.float() + shared.float()).to(partial_dtype)
    torch.testing.assert_close(layer(source, metadata=metadata), expected, rtol=0, atol=0)


def test_only_trials_reduce_grouped_routes_and_mask_poisoned_lanes(session):
    layer = _layer(session, grouped=True, combine_output=False)
    assert isinstance(layer.output_source, WeightedGroupSource)
    source, metadata = torch.ones(3, 16, dtype=torch.bfloat16), _metadata(2)
    grouped, shared = layer(source, metadata=metadata, combine_output=False)
    assert isinstance(grouped, WeightedGroupSource)
    assert grouped.ids[0, 1] == grouped.id_limit and (grouped.ids[2] < 0).all()
    assert grouped.values[0, 1].isnan().all() and grouped.values[2].isnan().all()
    assert grouped.weights[2].isnan().all()
    torch.testing.assert_close(shared, source * 2)
    with pytest.raises(ValueError, match="combine_output=True.*grouped route_output"):
        layer(source, metadata=metadata)
    expected = torch.tensor([2.5, 3.5, 2.0], dtype=source.dtype)[:, None].expand_as(source)
    for schedule in BASE_SHARED_EXPERT_SCHEDULES:
        actual = layer._run_schedule(source, schedule=schedule, num_valid_tokens=metadata.live_counts[:1])
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize("prefill", [False, True])
@pytest.mark.parametrize("grouped, combine_output", [(False, True), (False, False), (True, False)])
def test_trial_owns_inputs_after_declaration_release(session, prefill, grouped, combine_output):
    layer = _layer(session, prefill=prefill, grouped=grouped, combine_output=combine_output)
    layer.scratch = layer.output_source = None
    trial = layer._build_schedule_trial()
    assert trial.signature_kind == ("prefill" if prefill else "decode")
    trial.produce_inputs[0]()
    forward = trial.build_candidate_forward("overlap_deferred")
    assert forward.run_kwargs == {"combine_output": grouped or combine_output}
    forward()
    source = forward.source_buf.float()
    if not grouped and not combine_output:
        assert trial.output_tensor.shape == (2, *source.shape)
        torch.testing.assert_close(trial.output_tensor[0], (source * 0.5).bfloat16())
        torch.testing.assert_close(trial.output_tensor[1], (source * 2.0).bfloat16())
    else:
        expected = source * (3.5 if grouped else 2.5)
        if grouped:
            expected[0] = source[0] * 2.5
        torch.testing.assert_close(trial.output_tensor, expected.bfloat16())


def test_bootstrap_tunes_one_cohort_and_binds_both_layers(session, monkeypatch, tmp_path):
    events = _install_fake_race_harness(monkeypatch, winner="overlap_deferred")
    layers = [_layer(session), _layer(session)]
    barriers = []
    coordinator = SimpleNamespace(ranks=(0,), barrier=lambda key, ranks: barriers.append(key))

    @contextmanager
    def transient():
        assert not events["race_calls"]
        yield
        assert len(events["race_calls"]) == 1

    tuning = {}
    bootstrap._tune_shared_expert_schedules(session, tuning, compile_decoder=True, coordinator=coordinator,
        config=SimpleNamespace(kernel_cache=tmp_path), core_storage=SimpleNamespace(transient=transient), progress=None)
    record, = tuning["shared_expert_schedules"]
    assert record["targets"] == 2 and record["implementation"] == "overlap_deferred"
    assert barriers and events["capture_calls"][0][1]["cache_root"] == tmp_path
    assert not has_shared_expert_schedule_targets(session)
    for layer in layers:
        assert layer.shared_expert_schedule == "overlap_deferred"
        assert layer.concurrent.launch_order == 1


@pytest.mark.parametrize("compile_decoder, register", [(False, True), (True, False)])
def test_bootstrap_skips_uncompiled_or_empty_catalog(session, compile_decoder, register):
    if register:
        _layer(session)
    tuning = {}
    bootstrap._tune_shared_expert_schedules(session, tuning, compile_decoder=compile_decoder,
        coordinator=None, config=None, core_storage=None, progress=None)
    assert not tuning
    assert has_shared_expert_schedule_targets(session) is register
