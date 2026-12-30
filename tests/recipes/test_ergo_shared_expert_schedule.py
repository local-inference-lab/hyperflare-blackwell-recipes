# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU contracts for Ergo shared-expert scheduling and rank-local trials."""

from contextlib import contextmanager
from types import SimpleNamespace

import pytest
import torch

from hyperflare_recipes.components.expert_overlap import (
    BASE_SHARED_EXPERT_SCHEDULES,
    ConcurrentSharedExpert,
    has_shared_expert_schedule_targets,
    tune_shared_expert_schedules,
)
from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.recipes.ergo import bootstrap, decoder, dspark, moe
from hyperflare_recipes.recipes.ergo.weights import LayerWeights, ModelWeights, MoEFeedForwardWeights
from ignition.preparation.scratch import ScratchArena
from tests.components.test_shared_expert_schedule_tuning import _FakePlan, _install_fake_race_harness


class _Plan(_FakePlan):
    handle = 1

    def memory_requirements(self):
        return SimpleNamespace(scratch_nbytes=0)


class _Functional:
    def functional(self, **kwargs):
        return self


class _Projection(_Functional):
    bias = None

    def __init__(self, source, weight, output, *, name, **kwargs):
        self.weight = weight
        self.output = output
        self.plan = _Plan(name.rsplit(".", 1)[-1])

    def __call__(self, source):
        return source.float() @ self.weight.float().T


class _Router(_Functional):
    def __init__(self, logits, scratch, *, session, **kwargs):
        self.plan = _Plan("topk")
        self.top_k = scratch.ids.shape[1]
        self.events = session.events

    def __call__(self, logits, *, num_valid_tokens):
        self.events.append("route")
        values, ids = logits.topk(self.top_k)
        inactive = torch.arange(len(logits))[:, None] >= num_valid_tokens
        weights = torch.full_like(values, 1 / self.top_k).masked_fill_(inactive, 0)
        return moe.RouterScratch(values, ids.int().masked_fill_(inactive, -1), weights)


class _Experts(_Functional):
    def __init__(self, *args, session, **kwargs):
        self.plan = _Plan("experts")
        self.events = session.events

    def __call__(self, source, ids, weights):
        self.events.append("experts")
        return (source[:, None, :] / 2).expand(-1, ids.shape[1], -1).contiguous()


class _Finalizer(_Functional):
    def __init__(self, routes, *args, **kwargs):
        self.shape = routes.shape

    def run(self, routes, weights, ids, live, output=None):
        assert routes.shape == self.shape
        assert weights.dtype == torch.float32 and ids.dtype == torch.int32
        assert torch.equal(ids[:, 0] >= 0, torch.arange(len(routes)) < live)
        computed = (routes.float() * weights[..., None]).sum(1).bfloat16()
        if output is not None:
            output.copy_(computed)
            return output
        return computed


class _Shared(_Functional):
    def __init__(self, source, up, down, projected, intermediate, output, *, activation, session, **kwargs):
        self.activation = activation
        self.activation_plan = _Plan(activation)
        self.up_projection = _Projection(source, up, projected, name="up")
        self.down_projection = _Projection(intermediate, down, output, name="down")
        self.intermediate = intermediate
        self.events = session.events

    def __call__(self, source):
        self.events.append("shared")
        return source * 2


class _CpuOverlap(ConcurrentSharedExpert):
    """Use the arena and schedule binding with synchronous fork and join operations."""

    def __init__(self, mlp, **kwargs):
        self.events = mlp.events
        super().__init__(mlp, stream=SimpleNamespace(cuda_stream=1), **kwargs)

    def start(self, source, *, launch_order=None):
        self.events.append(("fork", self.launch_order if launch_order is None else launch_order))
        return source

    def finish(self, pending, routed, *, launch_order=None):
        assert routed.ndim == 3
        self.events.append(("join", self.launch_order if launch_order is None else launch_order))
        return pending * 2


@pytest.fixture
def session(monkeypatch):
    monkeypatch.setattr(moe, "UnquantizedProjection", _Projection)
    monkeypatch.setattr(moe, "PreparedRouter", _Router)
    monkeypatch.setattr(moe, "PreparedRoutedExperts", _Experts)
    monkeypatch.setattr(moe, "PreparedPerExpertRouteFinalizer", _Finalizer)
    monkeypatch.setattr(moe, "PreparedUngatedMLP", _Shared)
    monkeypatch.setattr(moe, "ConcurrentSharedExpert", _CpuOverlap)
    return SimpleNamespace(autotune=True, autotune_effort="default", events=[])


def _site(
    session, *, tokens=4, world_size=1, num_experts=4, top_k=2, routed_intermediate=64,
    routed_scaling_factor=1.0, eps=1e-6, experts_format="mxfp4", shared_up_format=torch.bfloat16,
    shared_down_format=torch.bfloat16, router_dtype=torch.bfloat16, router_bias_dtype=torch.float32,
    **options,
):
    hidden, local_shared = 8, 64
    config = SimpleNamespace(
        hidden=hidden, shared_intermediate_size=local_shared * world_size, num_experts=num_experts,
        top_k=top_k, routed_scaling_factor=routed_scaling_factor, eps=eps,
    )
    weights = MoEFeedForwardWeights(
        router=torch.eye(num_experts, hidden, dtype=router_dtype),
        router_bias=None if router_bias_dtype is None else torch.zeros(num_experts, dtype=router_bias_dtype),
        experts=SimpleNamespace(intermediate_size=routed_intermediate, format=experts_format),
        expert_output_norm=torch.ones(num_experts, hidden),
        shared_up=torch.ones(local_shared, hidden, dtype=shared_up_format),
        shared_down=torch.ones(hidden, local_shared, dtype=shared_down_format),
        shared_output_norm=torch.ones(hidden),
    )
    source = torch.arange(1, tokens * hidden + 1).view(tokens, hidden).bfloat16()
    metadata = SimpleNamespace(live_counts=torch.tensor([tokens, 1], dtype=torch.int32))
    return dict(
        weights=weights, config=config, shard=TensorParallelShard(0, world_size), source=source,
        metadata=metadata, runtime=None, route_runtime=None, coordinator=None, session=session,
        name="ergo", workspace=ScratchArena("cpu", overlap=True), examples={}, **options,
    )


def _check_branches(pair, source, live):
    routed, shared = pair
    assert source[:live].count_nonzero() > 0
    assert routed.dtype == shared.dtype == torch.bfloat16
    assert torch.equal(routed[:live], source[:live] / 2)
    assert routed[live:].count_nonzero() == 0
    assert torch.equal(shared, source * 2)


@pytest.mark.parametrize("tokens,overlap", [(4, False), (257, True), (8192, True)])
def test_serial_sites_preserve_chunked_routing(session, tokens, overlap):
    args = _site(session, tokens=tokens, overlap=overlap)
    layer = moe.PreparedMoE(**args)
    assert layer.shared_expert_schedule == "serial"
    assert layer.concurrent_shared is layer._overlap_owner is None
    assert not has_shared_expert_schedule_targets(session)
    source, metadata = args["source"], args["metadata"]
    metadata.live_counts[0] = tokens - 1
    _check_branches(layer(source, metadata), source, tokens - 1)
    if tokens == 8192:
        assert layer.chunk < layer.tokens
        with pytest.raises(ValueError, match="requires an unchunked MoE site"):
            layer._run_schedule(source, schedule="serial", num_valid_tokens=metadata.live_counts[:1])


def test_overlap_requires_parallel_scratch(session):
    args = _site(session, overlap=True)
    args["workspace"] = ScratchArena("cpu", overlap=False)
    with pytest.raises(RuntimeError, match="stream overlap is disabled"):
        moe.PreparedMoE(**args)
    assert not has_shared_expert_schedule_targets(session)


@pytest.mark.parametrize("reason", ["autotune", "effort", "compile"])
def test_untuned_sites_keep_immediate_overlap(session, reason):
    args = _site(session, tune_overlap=reason != "compile")
    if reason == "autotune":
        session.autotune = False
    elif reason == "effort":
        session.autotune_effort = "off"
    layer = moe.PreparedMoE(**args)
    assert layer.shared_expert_schedule == "overlap_immediate"
    assert layer.concurrent_shared is layer._overlap_owner
    assert layer.concurrent_shared.launch_order == 0
    assert not getattr(session, "_shared_expert_schedule_tuning", None)
    _check_branches(layer(args["source"], args["metadata"]), args["source"], layer.tokens)


def test_overlap_includes_256_rows(session):
    layer = moe.PreparedMoE(**_site(session, tokens=256))
    assert layer.chunk == layer.tokens == 256
    assert layer.concurrent_shared.launch_order == 0
    assert has_shared_expert_schedule_targets(session)


def test_schedule_keys_separate_routing_and_weight_formats(session, monkeypatch):
    _install_fake_race_harness(monkeypatch, winner="overlap_immediate")
    changes = dict(
        prefill=True, num_experts=8, top_k=4, routed_intermediate=128, world_size=2,
        routed_scaling_factor=2.0, eps=1e-5, experts_format="mxfp8", shared_up_format=torch.float32,
        shared_down_format=torch.float32, router_dtype=torch.float32, router_bias_dtype=None,
    )
    moe.PreparedMoE(**_site(session))
    for field, value in changes.items():
        moe.PreparedMoE(**_site(session, **{field: value}))
    moe.PreparedMoE(**_site(session, router_bias_dtype=torch.bfloat16))
    report = tune_shared_expert_schedules(session)
    assert len(report) == len(changes) + 2
    assert all(row["targets"] == 1 for row in report)
    signatures = [row["geometry"]["routed_signature"] for row in report]
    base = signatures[0]
    assert base["recipe"] == "ergo" and base["cls"] == "PreparedMoE"
    for field, signature in zip(changes, signatures[1:-1], strict=True):
        assert {key for key in base if base[key] != signature[key]} == {field}
    assert signatures[-1]["router_bias_dtype"] == str(torch.bfloat16)


def test_materialized_expert_plans_separate_equal_shapes(session, monkeypatch):
    events = _install_fake_race_harness(monkeypatch, winner={0: "serial", 1: "overlap_deferred"})
    a = moe.PreparedMoE(**_site(session))
    b = moe.PreparedMoE(**_site(session))
    assert a._schedule_plan_digest() == b._schedule_plan_digest()
    b.experts.plan = _Plan("other_experts")
    assert a._schedule_plan_digest() != b._schedule_plan_digest()
    first, second = tune_shared_expert_schedules(session)
    assert first["geometry"] == second["geometry"]
    assert len(events["race_calls"]) == 2
    assert a.concurrent_shared is None and b.concurrent_shared.launch_order == 1


def test_forward_reduces_raw_routes_and_shared_output_in_bound_order(session):
    args = _site(session, tune_overlap=False)
    layer = moe.PreparedMoE(**args)
    source, metadata = args["source"], args["metadata"]
    route_reduce, finalize, shared_reduce = layer.route_reduce, layer.finalize.run, layer.shared_reduce

    def reduce_routes(routes):
        session.events.append("route_reduce")
        assert routes.shape == (layer.tokens, layer.top_k * layer.hidden)
        return route_reduce(routes) * 4

    def finalize_routes(*operands, **kwargs):
        session.events.append("finalize")
        return finalize(*operands, **kwargs)

    def reduce_shared(shared):
        session.events.append("shared_reduce")
        return -shared_reduce(shared)

    layer.route_reduce, layer.finalize.run, layer.shared_reduce = reduce_routes, finalize_routes, reduce_shared
    for schedule, order in (("overlap_deferred", 1), ("overlap_immediate", 0), ("serial", None)):
        layer.apply_shared_expert_schedule(schedule)
        assert layer.shared_expert_schedule == schedule
        assert layer.concurrent_shared is layer._overlap_owner
        if order is None:
            assert layer.concurrent_shared is None
            local = ["route", "experts", "shared"]
        else:
            assert layer.concurrent_shared.launch_order == order
            local = [("fork", order), "route", "experts", ("join", order)]
        session.events.clear()
        routed, shared = layer(source, metadata)
        assert session.events == [*local, "route_reduce", "finalize", "shared_reduce"]
        assert torch.equal(routed, source * 2)
        assert torch.equal(shared, source * -2)
    with pytest.raises(ValueError, match="without an overlap owner"):
        layer.apply_shared_expert_schedule("overlap_immediate")
    with pytest.raises(ValueError, match="without an active overlap owner"):
        layer._run_schedule(source, schedule="overlap_deferred", num_valid_tokens=metadata.live_counts[:1])


def test_rank_local_trials_preserve_serving_state(session):
    args = _site(session)
    layer = moe.PreparedMoE(**args)
    source = args["source"]
    owner = layer.concurrent_shared
    live = torch.tensor([3], dtype=torch.int32)

    def unexpected_call(*args):
        pytest.fail("rank-local trials must not enter collectives or local finalization")

    layer.route_reduce = layer.shared_reduce = layer.finalize.run = unexpected_call
    expected_routes = (source[:, None, :] / 2).expand(-1, layer.top_k, -1).contiguous()
    for schedule, order in (("serial", None), ("overlap_immediate", 0), ("overlap_deferred", 1)):
        session.events.clear()
        partial_routes, shared_partial = layer._run_schedule(source, schedule=schedule, num_valid_tokens=live)
        assert partial_routes.shape == (layer.tokens, layer.top_k, layer.hidden)
        assert shared_partial.shape == (layer.tokens, layer.hidden)
        assert torch.equal(partial_routes, expected_routes)
        assert torch.equal(shared_partial, source * 2)
        if order is None:
            assert session.events == ["route", "experts", "shared"]
        else:
            assert session.events == [("fork", order), "route", "experts", ("join", order)]
        assert layer.shared_expert_schedule == "overlap_immediate"
        assert layer.concurrent_shared is layer._overlap_owner is owner
        assert owner.launch_order == 0
    with pytest.raises(ValueError, match="requires num_valid_tokens"):
        layer._run_schedule(source, schedule="serial", num_valid_tokens=None)


@pytest.mark.parametrize("prefill,kind", [(False, "decode"), (True, "prefill")])
def test_trial_validates_raw_routes_and_shared_partials_separately(session, prefill, kind):
    layer = moe.PreparedMoE(**_site(session, prefill=prefill))
    trial = layer._build_schedule_trial()
    assert trial.signature_kind == kind
    assert trial.output_tensor.shape == (layer.tokens, layer.top_k + 1, layer.hidden)
    for schedule in BASE_SHARED_EXPERT_SCHEDULES:
        forward = trial.build_candidate_forward(schedule)
        for produce in (*trial.produce_inputs, *trial.holdout_producers):
            produce()
            source = forward.source_buf
            assert source.count_nonzero() > 0
            trial.output_tensor.fill_(float("nan"))
            forward()
            assert trial.output_tensor.dtype == torch.bfloat16
            expected_routes = (source[:, None, :] / 2).expand(-1, layer.top_k, -1)
            assert torch.equal(trial.output_tensor[:, : layer.top_k, :], expected_routes)
            assert torch.equal(trial.output_tensor[:, layer.top_k, :], source * 2)


def test_trial_rejects_branch_changes_hidden_by_local_norm_or_bf16_sum(session):
    """Per-rank scaling, absorbed drift, or small-route sign flips must fail even under shared jitter."""
    layer = moe.PreparedMoE(**_site(session))

    def rms_norm(x):
        return x * torch.rsqrt(x.float().pow(2).mean(dim=-1, keepdim=True) + 1e-6).bfloat16()

    scale_factor = {"value": 1.0}
    shared_override = {"value": None}

    def scaled_experts(source, ids, weights):
        return (torch.ones_like(source)[:, None, :] * scale_factor["value"]).expand(-1, ids.shape[1], -1).contiguous()

    def constant_shared(source):
        return torch.full_like(source, 0.0 if shared_override["value"] is None else shared_override["value"])

    layer.experts = scaled_experts
    layer.shared_mlp = constant_shared
    layer.concurrent_shared = layer._overlap_owner = None

    trial = layer._build_schedule_trial()
    serial_forward = trial.build_candidate_forward("serial")
    trial.produce_inputs[0]()
    serial_forward()
    reference = trial.output_tensor.clone()
    trial.validate_output()
    ref_routed_norm = rms_norm(reference[:, : layer.top_k, :]).mean(dim=1)
    ref_legacy_sum = torch.add(ref_routed_norm, reference[:, layer.top_k, :])

    # Case 1: scaling raw routes by 2x leaves local RMSNorm + BF16 sum bit-identical, yet fails raw validation.
    scale_factor["value"] = 2.0
    serial_forward()
    scaled_routed_norm = rms_norm(trial.output_tensor[:, : layer.top_k, :]).mean(dim=1)
    assert torch.equal(torch.add(scaled_routed_norm, trial.output_tensor[:, layer.top_k, :]), ref_legacy_sum)
    with pytest.raises(AssertionError):
        trial.validate_output()

    # Case 2: opposite perturbation across routed vs shared (routed +0.5, shared -0.5) cancels in BF16 sum.
    scale_factor["value"] = 1.5
    shared_override["value"] = -0.5
    serial_forward()
    routed_sum_old = torch.add(trial.output_tensor[:, 0, :], trial.output_tensor[:, layer.top_k, :])
    assert torch.equal(routed_sum_old, torch.add(reference[:, 0, :], reference[:, layer.top_k, :]))
    with pytest.raises(AssertionError):
        trial.validate_output()

    # Case 3: smaller shared drift (1/1024 on routed=1.0) rounds away in BF16 sum, yet fails per-slice validation.
    scale_factor["value"] = 1.0
    shared_override["value"] = 1.0 / 1024.0
    serial_forward()
    assert torch.equal(torch.add(ref_routed_norm, trial.output_tensor[:, layer.top_k, :]), ref_legacy_sum)
    with pytest.raises(AssertionError):
        trial.validate_output()

    # Case 4: small-magnitude raw route sign reversal (+0.0078125 -> -0.0078125, abs diff 0.015625 < 0.02)
    # must STILL fail per-slice validation even when another route is 1.0 and shared jitters 1.0 -> 1.0078125!
    ref0 = torch.zeros((layer.tokens, layer.top_k + 1, layer.hidden), dtype=torch.bfloat16)
    ref0[:, 0, :] = 1.0
    ref0[:, 1, :] = 0.0078125
    ref0[:, layer.top_k, :] = 1.0
    ref_jittered = ref0.clone()
    ref_jittered[:, layer.top_k, :] = 1.0078125
    candidate = ref0.clone()
    candidate[:, 1, :] = -0.0078125
    assert float((candidate - ref0).abs().max()) < 0.02
    with pytest.raises(AssertionError):
        moe._validate_ergo_per_slice_close(candidate, [ref0, ref_jittered, ref0.clone()], rtol=trial.rtol, atol=trial.atol)

    # Case 5: excessive serial reference per-slice rel_l2 jitter (1.0 -> 1.03125 = 3.125% > 2% hard cap)
    # must fail closed even when the candidate matches ref0 exactly.
    noisy_ref = ref0.clone()
    noisy_ref[:, 0, :] = 1.03125
    with pytest.raises(AssertionError, match="rel_l2"):
        moe._validate_ergo_per_slice_close(ref0.clone(), [ref0, noisy_ref, ref0.clone()], rtol=trial.rtol, atol=trial.atol)

    # Case 6: zero and near-zero ReLU^2 slices with sub-atol jitter must pass (atol-consistent L2 floor),
    # while > 2*atol jitter on those same slices must still fail closed.
    zero_ref0 = torch.zeros((layer.tokens, layer.top_k + 1, layer.hidden), dtype=torch.float32)
    zero_ref0[:, 1, :] = 1e-6
    zero_ref_sub = zero_ref0.clone()
    zero_ref_sub[:, 0, :] = 1e-7
    zero_ref_sub[:, 1, :] = 1.5e-6
    zero_cand_sub = zero_ref0.clone()
    zero_cand_sub[:, 0, :] = 5e-7
    zero_cand_sub[:, 1, :] = 2e-6
    moe._validate_ergo_per_slice_close(
        zero_cand_sub, [zero_ref0, zero_ref_sub, zero_ref0.clone()], rtol=trial.rtol, atol=trial.atol
    )
    # Any observed serial sample within the 2*atol repeatability floor must also pass candidate validation.
    zero_ref_mid = zero_ref0.clone()
    zero_ref_mid[:, 0, :] = 1.52587890625e-5
    moe._validate_ergo_per_slice_close(
        zero_ref_mid.clone(), [zero_ref0, zero_ref_mid, zero_ref0.clone()], rtol=trial.rtol, atol=trial.atol
    )
    zero_ref_excess = zero_ref0.clone()
    zero_ref_excess[:, 0, :] = 5e-5
    with pytest.raises(AssertionError):
        moe._validate_ergo_per_slice_close(
            zero_ref0.clone(), [zero_ref0, zero_ref_excess, zero_ref0.clone()], rtol=trial.rtol, atol=trial.atol
        )


@pytest.mark.parametrize("mode,tune", [("decode", False), ("verify", False), ("prefill", True)])
def test_decoder_propagates_tuning_and_mode(session, monkeypatch, mode, tune):
    for name in ("PreparedShardedEmbedding", "PreparedVocabularyProjection", "PreparedInitialRMSNorm",
                 "PreparedAttention", "PreparedResidualBoundary"):
        monkeypatch.setattr(decoder, name, lambda *args, **kwargs: _Functional())
    args = _site(session)
    config, meta = args["config"], args["metadata"]
    config.head_dim, config.rope_theta, config.layers = 8, 10000.0, 1
    config.is_moe_layer = lambda index: True
    meta.token_ids = torch.arange(4)
    norm = torch.ones(config.hidden)
    layer = LayerWeights(None, args["weights"], norm, norm, norm, norm, norm, norm, norm, norm)
    weights = ModelWeights(config, args["shard"], torch.eye(8), norm, torch.eye(8), (layer,), 0)
    scratch = decoder.Scratch(torch.empty(4, 8), torch.empty(4, 8), 4)
    options = dict(
        mode=mode, runtime=None, route_runtime=None, embedding_runtime=None, vocabulary_runtime=None,
        coordinator=None, session=session, name="target", workspace=args["workspace"], tune_overlap=tune,
    )
    if mode == "verify":
        target = dspark._speculative_decoder(weights, None, scratch, meta, None, **options)
    else:
        target = decoder.PreparedDecoder(weights, scratch, meta, None, **options)
    block = target.layers[0].feed_forward
    assert block.concurrent_shared.launch_order == 0
    assert has_shared_expert_schedule_targets(session) is tune
    assert block._build_schedule_trial().signature_kind == ("prefill" if mode == "prefill" else "decode")


def test_bootstrap_races_one_cohort_in_transient_storage(session, monkeypatch, tmp_path):
    events = _install_fake_race_harness(monkeypatch, winner="overlap_deferred")
    layers = [moe.PreparedMoE(**_site(session)) for _ in range(2)]
    tuning = {}
    storage_races = []

    @contextmanager
    def transient():
        assert not events["capture_calls"]
        yield
        storage_races.extend(events["race_calls"])
        assert all(layer.concurrent_shared.launch_order == 1 for layer in layers)

    bootstrap._tune_shared_expert_schedules(
        session, tuning, compile_decoder=True, coordinator=None, config=SimpleNamespace(kernel_cache=tmp_path),
        core_storage=SimpleNamespace(transient=transient), progress=None,
    )
    assert len(storage_races) == 1
    record, = tuning["shared_expert_schedules"]
    assert record["targets"] == 2 and record["implementation"] == "overlap_deferred"
    assert all(layer.shared_expert_schedule == "overlap_deferred" for layer in layers)
    assert events["capture_calls"][0][1]["cache_root"] == tmp_path
    assert set(events["validated_schedules"]) == set(BASE_SHARED_EXPERT_SCHEDULES)
    assert not has_shared_expert_schedule_targets(session)


@pytest.mark.parametrize("compile_decoder", [False, True])
def test_bootstrap_skips_disabled_or_empty_races(session, compile_decoder):
    if not compile_decoder:
        moe.PreparedMoE(**_site(session))
    tuning = {}
    storage = SimpleNamespace(transient=lambda: pytest.fail("no trial storage expected"))
    bootstrap._tune_shared_expert_schedules(
        session, tuning, compile_decoder=compile_decoder, coordinator=None, config=None,
        core_storage=storage, progress=None,
    )
    assert not tuning
    assert has_shared_expert_schedule_targets(session) is not compile_decoder


def test_trial_bounds_resident_bytes_and_clears_cached_references_after_final_holdout(session):
    layer = moe.PreparedMoE(**_site(session))
    trial = layer._build_schedule_trial()
    owners_bytes = sum(t.nbytes for t in trial.owners)
    num_slices = layer.tokens * (layer.top_k + 1)
    expected_ref_bytes = (
        len(trial.produce_inputs) + int(bool(trial.holdout_producers))
    ) * (trial.output_tensor.nbytes + num_slices * (4 + 4 + 1))
    assert trial.resident_bytes == owners_bytes + expected_ref_bytes

    serial_calls = 0
    orig_run_schedule = layer._run_schedule

    def counting_run_schedule(source, *, schedule, num_valid_tokens):
        nonlocal serial_calls
        if schedule == "serial":
            serial_calls += 1
        return orig_run_schedule(source, schedule=schedule, num_valid_tokens=num_valid_tokens)

    layer._run_schedule = counting_run_schedule
    forward = trial.build_candidate_forward("overlap_immediate")

    # First validation on bench step 0 samples 3 serial repeats and caches the compact reference.
    trial.produce_inputs[0]()
    forward()
    trial.validate_output()
    assert serial_calls == 3

    # Second validation on bench step 0 reuses the cached compact reference (0 extra serial runs).
    forward()
    trial.validate_output()
    assert serial_calls == 3

    # Final holdout validates against fresh serial samples and clears cached bench references.
    for holdout in trial.holdout_producers:
        holdout()
        forward()
        trial.validate_output()
    assert serial_calls == 3 + 3 * len(trial.holdout_producers)

    # Re-validating bench step 0 after the final holdout must resample, proving the cache cleared.
    trial.produce_inputs[0]()
    forward()
    trial.validate_output()
    assert serial_calls == 6 + 3 * len(trial.holdout_producers)
