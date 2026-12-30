# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""DeepSeek V4 shared-expert schedule selection, trial isolation, and serving orders."""

from contextlib import contextmanager
from types import SimpleNamespace

import pytest
import torch
from b12x.moe import fused_moe

from hyperflare_recipes.components.expert_overlap import (
    BASE_SHARED_EXPERT_SCHEDULES,
    ConcurrentSharedExpert,
    has_shared_expert_schedule_targets,
    tune_shared_expert_schedules,
)
from hyperflare_recipes.components.mlp import MLPScratch, MLPWeights
from hyperflare_recipes.components.moe import RouterScratch
from hyperflare_recipes.recipes.deepseek4 import bootstrap, decoder, dspark
from hyperflare_recipes.recipes.deepseek4.weights import ExpertWeights, LayerWeights
from ignition.preparation.scratch import ScratchArena
from ignition.preparation.tuning import RecordedPreparationSession
from tests.components.test_shared_expert_schedule_tuning import _FakePlan, _install_fake_race_harness


class _Declarations(RecordedPreparationSession):
    """Collect child requests without materializing CUDA kernels."""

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
    """Observe fork and join orders without launching an auxiliary stream."""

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
    def __init__(self, source, experts, ids, weights, output, **kwargs):
        self.plan = _FakePlan("experts")
        self.offload = experts.offload

    def functional(self, *, session):
        self._is_offloaded_layer_scales = self.offload == "scales"
        self._is_tiered_routed_experts = self.offload == "tiered"
        return self

    def __call__(self, source, ids, weights):
        return torch.where(ids[:, :1] >= 0, source / 2, 0.0)


def _route(plan, logits, selected, ids, weights, *, num_valid_tokens, **kwargs):
    values, indices = logits.topk(ids.shape[1])
    selected.copy_(values)
    ids.copy_(indices)
    ids[num_valid_tokens.item():] = -1
    weights.copy_((ids >= 0).float() / ids.shape[1])


def _mix(inputs, weights, scratch, **kwargs):
    def forward(source, *state):
        if state:
            return (*state, source)
        return source, scratch.post, scratch.comb, source[:, 0]

    return SimpleNamespace(functional=lambda: forward)


@pytest.fixture
def session(monkeypatch):
    monkeypatch.setattr(decoder, "PreparedMHC", _mix)
    monkeypatch.setattr(decoder, "PreparedAttention", lambda *a, **kw: lambda x, metadata, indices: (x, ()))
    monkeypatch.setattr(decoder, "PreparedRoutedExperts", _Experts)
    monkeypatch.setattr(decoder, "ConcurrentSharedExpert", _Overlap)
    monkeypatch.setattr(decoder.UnquantizedProjection, "__call__", lambda op, x: x.float() @ op.weight.float().T)
    monkeypatch.setattr(fused_moe, "route_topk", _route)
    monkeypatch.setattr(decoder.PreparedMLP, "__call__", lambda op, x: x * 2)
    return _Declarations()


def _metadata(rows, live=None):
    return SimpleNamespace(token_ids=torch.zeros(rows, dtype=torch.int64), positions=torch.arange(rows),
                           live_counts=torch.tensor([rows if live is None else live, 1], dtype=torch.int32),
                           max_query_tokens=rows)


def _inputs(rows, *, hidden=16, token_routes=False, offload=None, num_experts=8, top_k=2, routed_intermediate=32,
            swiglu_limit=7.0, experts_format="mxfp4", router_dtype=torch.float32, correction_dtype=torch.float32):
    text = dict(rms_norm_eps=1e-6, hc_eps=1e-6, hc_sinkhorn_iters=20, swiglu_limit=swiglu_limit)
    pool = SimpleNamespace(config=SimpleNamespace(text=text))
    experts = ExpertWeights(
        router=torch.eye(num_experts, hidden, dtype=router_dtype),
        correction=torch.zeros(num_experts, dtype=correction_dtype), vision_correction=torch.zeros(num_experts),
        token_experts=torch.arange(top_k, dtype=torch.int32)[None, :] if token_routes else None,
        experts=SimpleNamespace(num_experts=num_experts, intermediate_size=routed_intermediate,
                                format=experts_format, offload=offload, _is_offloaded_layer_scales=offload == "weights"),
        shared=MLPWeights(torch.ones(32, hidden, dtype=torch.bfloat16), torch.ones(hidden, 16, dtype=torch.bfloat16)),
    )
    residual = {key: torch.ones(1) for kind in ("attn", "ffn") for key in (
        f"hc_{kind}_fn", f"hc_{kind}_scale", f"hc_{kind}_base", f"{kind}_norm.weight",
    )}
    source = torch.empty(rows, hidden, dtype=torch.bfloat16)
    hc = decoder.MHCScratch(torch.empty(rows, 4, hidden, dtype=source.dtype), torch.ones(rows, 4),
                            torch.eye(4).expand(rows, -1, -1), source)
    scratch = SimpleNamespace(
        residual=hc.residual, attention_hc=hc, ffn_hc=hc, attention=SimpleNamespace(output=source),
        attention_output=torch.empty_like(source), router_logits=torch.zeros(rows, num_experts),
        router=RouterScratch.allocate(rows, "cpu", experts=num_experts, top_k=top_k),
        shared=MLPScratch.allocate(rows, hidden, 16, "cpu"), routed=torch.empty_like(source),
        mlp_partial=torch.empty_like(source), mlp_output=torch.empty_like(source),
    )
    return LayerWeights({}, experts, residual), scratch, _metadata(rows), pool


def _layer(session, *, rows=8, mode="decode", world_size=1, overlap=True, tune_overlap=True, **options):
    weights, scratch, metadata, pool = _inputs(rows, **options)
    return decoder.PreparedLayer(
        0, weights, scratch, metadata, pool, None, shard=SimpleNamespace(world_size=world_size), mode=mode,
        runtime=None, coordinator=None, session=session, name="layer", workspace=ScratchArena("cpu", overlap=overlap),
        carry=False, defer_post=True, tune_overlap=tune_overlap,
    )


@pytest.mark.parametrize("options", [
    {"token_routes": True}, {"overlap": False}, {"rows": 257}, {"mode": "prefill", "rows": 2047},
])
def test_serial_layers_have_no_schedule_target(session, options):
    layer = _layer(session, **options)
    assert layer.shared_expert_schedule == "serial"
    assert layer.concurrent_shared is layer._overlap_owner is None
    assert not has_shared_expert_schedule_targets(session)
    if options.get("token_routes"):
        source = torch.ones(8, 16, dtype=torch.bfloat16)
        metadata = _metadata(8)
        (output, *_), _ = layer((source[:, None, :],), metadata, None)
        torch.testing.assert_close(output, source * 2.5)
        with pytest.raises(ValueError, match="a prepared text router"):
            layer._run_schedule(source, schedule="serial", num_valid_tokens=metadata.live_counts[:1])


@pytest.mark.parametrize("settings, options, order", [
    ({"autotune": False}, {}, 1),
    ({"autotune_effort": "off"}, {"rows": 9}, 0),
    ({}, {"tune_overlap": False, "rows": 256}, 0),
    ({}, {"mode": "prefill", "rows": 2048}, 1),
    ({}, {"offload": "weights"}, 1),
    ({}, {"offload": "scales"}, 1),
    ({}, {"offload": "tiered"}, 1),
])
def test_excluded_layers_preserve_overlap_order(session, settings, options, order):
    vars(session).update(settings)
    layer = _layer(session, **options)
    assert layer.shared_expert_schedule == ("overlap_deferred" if order else "overlap_immediate")
    assert layer.concurrent_shared is layer._overlap_owner
    assert layer.concurrent_shared.launch_order == order
    session.autotune, session.autotune_effort = True, "default"
    assert not has_shared_expert_schedule_targets(session)


def test_registration_includes_256_rows(session):
    _layer(session, rows=256)
    assert has_shared_expert_schedule_targets(session)


def test_geometry_and_materialized_expert_plan_separate_cohorts(session, monkeypatch):
    variants = [
        {}, {"mode": "verify"}, {"mode": "draft"}, {"rows": 16}, {"world_size": 2},
        {"num_experts": 16}, {"top_k": 4}, {"routed_intermediate": 64}, {"swiglu_limit": 6.0},
        {"experts_format": "nvfp4"}, {"router_dtype": torch.bfloat16}, {"correction_dtype": torch.bfloat16},
    ]
    for options in variants:
        _layer(session, **options)
    other = _layer(session)
    digest = other._schedule_plan_digest()
    other.experts.plan = _FakePlan("other-experts")
    assert other._schedule_plan_digest() != digest
    _install_fake_race_harness(monkeypatch, winner="serial")
    report = tune_shared_expert_schedules(session)
    assert len(report) == len(variants) + 1
    assert all(record["targets"] == 1 for record in report)
    geometries = [record["geometry"] for record in report]
    assert geometries[-1] == geometries[0]
    for i, geometry in enumerate(geometries[:-1]):
        assert geometry not in geometries[:i], variants[i]
    signature = geometries[0]["routed_signature"]
    assert signature["recipe"] == "deepseek4"
    assert signature["shared_gate_up_format"]["shape"] == (32, 16)
    assert signature["shared_down_format"]["shape"] == (16, 16)
    assert signature["correction_dtype"] == str(torch.float32)


def test_serving_uses_bound_order_and_reduces_distinct_branches(session):
    layer = _layer(session, tune_overlap=False)
    owner, reduce = layer.concurrent_shared, layer.mlp_reduce
    source = torch.arange(1, 129, dtype=torch.bfloat16).reshape(8, 16)
    metadata = _metadata(8, live=7)
    routed = source / 2
    routed[-1].zero_()

    operands = []

    def observe_reduce(actual, *, addend):
        operands.append((actual.clone(), addend.clone()))
        return reduce(actual, addend=addend)

    layer.mlp_reduce = observe_reduce
    for schedule, order in (("overlap_deferred", 1), ("overlap_immediate", 0), ("serial", None)):
        layer.apply_shared_expert_schedule(schedule)
        assert layer.shared_expert_schedule == schedule
        if order is None:
            assert layer.concurrent_shared is layer._overlap_owner is None
        else:
            assert layer.concurrent_shared is layer._overlap_owner is owner and owner.launch_order == order
        (output, *_), _ = layer((source[:, None, :],), metadata, None)
        (actual, addend), = operands
        operands.clear()
        torch.testing.assert_close(actual, routed, rtol=0, atol=0)
        torch.testing.assert_close(addend, source * 2, rtol=0, atol=0)
        torch.testing.assert_close(output, routed + source * 2, rtol=0, atol=0)
        assert owner.orders == ([] if order is None else [("start", order), ("finish", order)])
        owner.orders.clear()
    with pytest.raises(ValueError, match="without an overlap owner"):
        layer.apply_shared_expert_schedule("overlap_immediate")
    with pytest.raises(ValueError, match="without an active overlap owner"):
        layer._run_schedule(source, schedule="overlap_deferred", num_valid_tokens=metadata.live_counts[:1])


def test_trial_orders_and_live_rows_do_not_change_serving_schedule(session):
    layer = _layer(session)
    owner = layer.concurrent_shared
    source = torch.ones(8, 16, dtype=torch.bfloat16)
    live = _metadata(8, live=6).live_counts[:1]
    for schedule, order in zip(BASE_SHARED_EXPERT_SCHEDULES, (None, 0, 1), strict=True):
        routed, shared = layer._run_schedule(source, schedule=schedule, num_valid_tokens=live)
        torch.testing.assert_close(routed[:6], source[:6] / 2, rtol=0, atol=0)
        assert not routed[6:].count_nonzero()
        torch.testing.assert_close(shared, source * 2, rtol=0, atol=0)
        assert owner.orders == ([] if order is None else [("start", order), ("finish", order)])
        owner.orders.clear()
        assert layer.shared_expert_schedule == "overlap_deferred"
        assert layer.concurrent_shared is layer._overlap_owner is owner and owner.launch_order == 1
    with pytest.raises(ValueError, match="num_valid_tokens"):
        layer._run_schedule(source, schedule="overlap_immediate", num_valid_tokens=None)
    assert not owner.orders


@pytest.mark.parametrize("mode", ["decode", "verify", "draft"])
def test_trial_produces_bf16_sum(session, mode):
    trial = _layer(session, mode=mode)._build_schedule_trial()
    assert trial.signature_kind == "decode"
    trial.produce_inputs[0]()
    for schedule in BASE_SHARED_EXPERT_SCHEDULES:
        forward = trial.build_candidate_forward(schedule)
        source = forward.source_buf
        assert source.dtype == torch.bfloat16 and source.count_nonzero()
        expected = source / 2 + source * 2
        trial.output_tensor.fill_(float("nan"))
        forward()
        torch.testing.assert_close(trial.output_tensor, expected, rtol=0, atol=0)


@pytest.mark.parametrize("draft", [False, True])
@pytest.mark.parametrize("settings", [{}, {"tune_overlap": False}])
def test_decoder_and_draft_forward_registration_policy(session, monkeypatch, draft, settings):
    # The embedding lookup requires CUDA weights even during declaration.
    def embedding(weight, ids, output, **kwargs):
        def lookup(*, token_ids, num_rows):
            return weight[token_ids]

        return SimpleNamespace(functional=lambda **options: lookup)

    monkeypatch.setattr(dspark if draft else decoder, "PreparedEmbedding", embedding)
    # The final layer declares the mHC post operation at the model's hidden width.
    hidden = 4096
    layer, scratch, metadata, pool = _inputs(8, hidden=hidden)
    pool.config.text.update(rope_theta=10000, compress_rope_theta=10000,
                            rope_scaling=dict(original_max_position_embeddings=4096, beta_fast=32, beta_slow=1, factor=4))
    scratch.head_residual = scratch.residual
    scratch.embedding, scratch.collapsed, scratch.hidden = (
        torch.empty_like(scratch.ffn_hc.normalized) for _ in range(3)
    )
    scratch.local_logits, scratch.logits = (torch.empty(8, 16, dtype=torch.bfloat16) for _ in range(2))
    head_mix = {"fn": torch.ones(4, 4 * hidden)}
    norm = torch.ones(hidden)
    weights = SimpleNamespace(
        config=pool.config, shard=SimpleNamespace(world_size=1), layers=(layer,), head_mix=head_mix, norm=norm,
        embedding=torch.ones(16, hidden, dtype=torch.bfloat16), head=torch.ones(16, hidden, dtype=torch.bfloat16),
        draft=SimpleNamespace(layers=(layer,), head_mix=head_mix, norm=norm, draft_head=None) if draft else None,
    )
    options = dict(runtime=None, vocabulary_runtime=None, coordinator=None, session=session, name="decoder",
                   workspace=ScratchArena("cpu"), **settings)
    if draft:
        model = dspark.PreparedDraft(weights, scratch, metadata, pool, **options)
    else:
        model = decoder.PreparedDecoder(weights, None, scratch, metadata, pool, mode="decode", **options)
    prepared, = model.layers
    assert prepared.concurrent_shared.launch_order == 1
    assert has_shared_expert_schedule_targets(session) is settings.get("tune_overlap", True)


def test_bootstrap_races_one_cohort_in_transient_storage(session, monkeypatch, tmp_path):
    events = _install_fake_race_harness(monkeypatch, winner="overlap_immediate")
    layers = [_layer(session), _layer(session)]
    barriers = []
    coordinator = SimpleNamespace(ranks=(0,), barrier=lambda key, ranks: barriers.append(key))
    scopes = []

    @contextmanager
    def transient():
        assert not events["capture_calls"]
        yield
        scopes.append(len(events["race_calls"]))

    tuning = {}
    bootstrap._tune_shared_expert_schedules(session, tuning, compile_decoder=True, coordinator=coordinator,
        config=SimpleNamespace(kernel_cache=tmp_path), core_storage=SimpleNamespace(transient=transient), progress=None)
    record, = tuning["shared_expert_schedules"]
    assert scopes == [1] and len(events["race_calls"]) == 1
    assert record["targets"] == 2 and record["implementation"] == "overlap_immediate"
    assert barriers and events["capture_calls"][0][1]["cache_root"] == tmp_path
    assert not has_shared_expert_schedule_targets(session)
    for layer in layers:
        assert layer.shared_expert_schedule == "overlap_immediate"
        assert layer.concurrent_shared is layer._overlap_owner and layer.concurrent_shared.launch_order == 0


@pytest.mark.parametrize("compile_decoder, register", [(False, True), (True, False)])
def test_bootstrap_skips_uncompiled_or_empty_catalog(session, compile_decoder, register):
    if register:
        _layer(session)
    tuning = {}
    bootstrap._tune_shared_expert_schedules(session, tuning, compile_decoder=compile_decoder,
        coordinator=None, config=None, core_storage=None, progress=None)
    assert not tuning
    assert has_shared_expert_schedule_targets(session) is register


def test_trial_serial_residual_fusion_matches_serving_and_separates_cohorts(session, monkeypatch):
    residual_calls: list[bool] = []
    supports = {"value": True}
    fused_addend = {"value": False}
    orig_mlp_init = decoder.PreparedMLP.__init__

    def _init_mlp(self, *args, **kwargs):
        orig_mlp_init(self, *args, **kwargs)
        self._test_supports_residual = bool(supports["value"])

    def _call_mlp(op, x, *, residual=None):
        residual_calls.append(residual is not None)
        out = x * 2
        return out if residual is None else torch.add(residual, out)

    class _FakeAllReduce:
        def __init__(self, *args, **kwargs):
            self.single = not fused_addend["value"]
            self.fused_addend = bool(fused_addend["value"])

        def functional(self, *, session=None):
            return self

        def __call__(self, source, *, addend=None):
            return source if addend is None else torch.add(source, addend)

    monkeypatch.setattr(decoder.PreparedMLP, "__init__", _init_mlp)
    monkeypatch.setattr(
        decoder.PreparedMLP,
        "supports_residual",
        property(lambda self: getattr(self, "_test_supports_residual", False)),
    )
    monkeypatch.setattr(decoder.PreparedMLP, "__call__", _call_mlp)
    monkeypatch.setattr(decoder, "PreparedAllReduce", _FakeAllReduce)
    monkeypatch.setattr(decoder, "_ExpertReduction", _FakeAllReduce)

    fused_layer = _layer(session)
    fused_addend["value"] = True
    unfused_layer = _layer(session)
    fused_addend["value"] = False
    supports["value"] = False
    no_residual_layer = _layer(session)

    # Verify trials before schedule binding (binding "serial" releases _overlap_owner).
    trial_fused = fused_layer._build_schedule_trial()
    trial_fused.produce_inputs[0]()
    for schedule, expect_residual in zip(BASE_SHARED_EXPERT_SCHEDULES, (True, False, False), strict=True):
        residual_calls.clear()
        forward = trial_fused.build_candidate_forward(schedule)
        source = forward.source_buf
        expected = source / 2 + source * 2
        trial_fused.output_tensor.fill_(float("nan"))
        forward()
        assert residual_calls == [expect_residual]
        torch.testing.assert_close(trial_fused.output_tensor, expected, rtol=0, atol=0)

    for layer in (unfused_layer, no_residual_layer):
        trial = layer._build_schedule_trial()
        trial.produce_inputs[0]()
        residual_calls.clear()
        forward = trial.build_candidate_forward("serial")
        expected = forward.source_buf / 2 + forward.source_buf * 2
        trial.output_tensor.fill_(float("nan"))
        forward()
        assert residual_calls == [False]
        torch.testing.assert_close(trial.output_tensor, expected, rtol=0, atol=0)

    _install_fake_race_harness(monkeypatch, winner="serial")
    report = tune_shared_expert_schedules(session)
    assert len(report) == 3
    sigs = [record["geometry"]["routed_signature"] for record in report]
    assert (sigs[0]["shared_supports_residual"], sigs[0]["fuse_residual"]) == (True, True)
    assert (sigs[1]["shared_supports_residual"], sigs[1]["fuse_residual"]) == (True, False)
    assert (sigs[2]["shared_supports_residual"], sigs[2]["fuse_residual"]) == (False, True)

    # Verify serving __call__ matches each layer's serial trial residual-fusion policy.
    serving_source = torch.ones(8, 16, dtype=torch.bfloat16)
    serving_meta = _metadata(8)
    for layer, expect_residual in ((fused_layer, True), (unfused_layer, False), (no_residual_layer, False)):
        assert layer.shared_expert_schedule == "serial"
        residual_calls.clear()
        (out, *_), _ = layer((serving_source[:, None, :],), serving_meta, None)
        assert residual_calls == [expect_residual]
        torch.testing.assert_close(out, serving_source / 2 + serving_source * 2, rtol=0, atol=0)
