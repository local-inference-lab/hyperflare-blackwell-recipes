# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Step-5 shared-expert schedule selection with CPU operands and bound scratch."""

from contextlib import contextmanager, nullcontext
from functools import partial
from types import SimpleNamespace

import pytest
import torch
from b12x.preparation import FrozenMapping
from ignition.preparation.scratch import ScratchArena
from ignition.preparation.tuning import RecordedPreparationSession

from hyperflare_recipes.components import causal_draft, expert_overlap
from hyperflare_recipes.components.expert_overlap import BASE_SHARED_EXPERT_SCHEDULES, has_shared_expert_schedule_targets
from hyperflare_recipes.components.paged_batch import Metadata
from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.components.weights import MLPWeights
from hyperflare_recipes.recipes.step5 import bootstrap, decoder, speculative
from hyperflare_recipes.recipes.step5.config import ModelConfig


class _Session(RecordedPreparationSession):
    """Use the recorded session's FIFO scratch binding without CUDA compilation."""

    def __init__(self):
        self.autotune = True
        self.autotune_effort = "default"
        self.lock_gpu_clocks = False
        self.arena = ScratchArena("cpu")
        self.events = []


class _Plan:
    handle = 1
    prepared = SimpleNamespace(programs=())
    invocation = FrozenMapping({})
    contract = SimpleNamespace(query_schema_version=1, config_schema_version=1, semantic_version=1,
                               candidate_contract_version=1, config_payload=lambda config: config)

    def __init__(self, role, kernel="default"):
        self.component_id = role
        self.selection = SimpleNamespace(query=self.invocation, config=FrozenMapping({"kernel": kernel}))

    def memory_requirements(self):
        return SimpleNamespace(scratch_nbytes=0)


class _Projection:
    bias = None

    def __init__(self, source, weight, output, *, name, **kwargs):
        self.weight, self.output = weight, output
        self.plan = _Plan(name.rsplit(".", 1)[-1])

    def functional(self, *, session=None):
        return self

    def __call__(self, source):
        return source[:, :self.output.shape[1]].clone()


class _Router:
    def __init__(self, logits, scratch, *, num_valid_tokens, **kwargs):
        self.plan = _Plan("route")
        self.ids, self.live = scratch.ids, num_valid_tokens

    def functional(self, *, session=None):
        return self

    def __call__(self, logits, *, num_valid_tokens=None):
        ids = logits.topk(self.ids.shape[1]).indices.clone()
        live = self.live if num_valid_tokens is None else num_valid_tokens
        if live is not None:
            ids[live.item():].fill_(-1)
        return SimpleNamespace(ids=ids, weights=torch.ones_like(ids, dtype=torch.float32))


class _Experts:
    def __init__(self, source, experts, ids, weights, output, *, workspace, session, **kwargs):
        self.plan = _Plan("experts")
        self.source, self.ids, self.output = source, ids, output
        self.events = session.events
        binding = SimpleNamespace(implementation=experts.implementation)
        workspace.register_finalizer(partial(setattr, self, "binding", binding))

    def functional(self, *, session=None):
        return self

    def __call__(self, source=None, ids=None, weights=None):
        self.events.append("routed")
        src = self.source if source is None else source
        idx = self.ids if ids is None else ids
        out = torch.mul(src, 0.5)
        return out.masked_fill_(idx[:, :1] < 0, 0)


class _MLP:
    activation_plan = None

    def __init__(self, source, weights, gate_up, intermediate, output, *, session, **kwargs):
        self.events = session.events
        self.up_projection = _Projection(source, weights.gate_up, gate_up, name="gate_up")
        self.down_projection = _Projection(intermediate, weights.down, output, name="down")
        self.intermediate = intermediate

    def functional(self, *, session=None):
        return self

    def __call__(self, source):
        self.events.append("shared")
        return torch.mul(source, 2)


class _Overlap(expert_overlap.ConcurrentSharedExpert):
    """Run the bound shared MLP at the requested fork or join on CPU."""

    def __init__(self, mlp, **kwargs):
        super().__init__(mlp, stream=SimpleNamespace(cuda_stream=0), **kwargs)

    def functional(self, *, session=None):
        return self

    def start(self, source, *, launch_order=None):
        order = self.launch_order if launch_order is None else launch_order
        self.mlp.events.append(("start", order))
        if order == 0:
            return self.mlp(source)
        return source

    def finish(self, source, routed, *, launch_order=None):
        order = self.launch_order if launch_order is None else launch_order
        self.mlp.events.append(("finish", order))
        if order == 1:
            return self.mlp(source)
        return source


@pytest.fixture
def session(monkeypatch):
    monkeypatch.setattr(decoder, "PreparedMLP", _MLP)
    monkeypatch.setattr(decoder, "UnquantizedProjection", _Projection)
    monkeypatch.setattr(decoder, "PreparedRouter", _Router)
    monkeypatch.setattr(decoder, "PreparedRoutedExperts", _Experts)
    monkeypatch.setattr(decoder, "ConcurrentSharedExpert", _Overlap)
    return _Session()


def _inputs(rows, *, dense=False, num_experts=8, top_k=2, routed_intermediate=32, implementation="micro",
            scale=1.0, limit=7.0, experts_format="nvfp4", router_dtype=torch.bfloat16, correction_dtype=torch.float32,
            gate_dtype=torch.bfloat16, down_dtype=torch.bfloat16, offloaded=False):
    hidden, shared = 64, 32
    config = ModelConfig(dict(
        hidden_size=hidden, intermediate_size=shared, share_expert_dim=shared, vocab_size=128, rms_norm_eps=1e-6,
        moe_num_experts=num_experts, moe_top_k=top_k, moe_router_scaling_factor=scale,
        swiglu_limits=[5.0], swiglu_limits_shared=[limit], layer_types=["full_attention"],
        num_attention_heads=1, num_attention_groups_full_attention=1, head_dim_full_attention=hidden,
        partial_rotary_factors=[1.0], rope_theta=[10000],
        sparse_config=dict(sparse_indexer_num_heads=1, num_provider_groups=1, topk=1),
    ), {}, {})
    weights = SimpleNamespace(
        mlp=MLPWeights(torch.empty(2 * shared, hidden, dtype=gate_dtype), torch.empty(hidden, shared, dtype=down_dtype)),
        experts=None if dense else SimpleNamespace(intermediate_size=routed_intermediate, format=experts_format,
            implementation=implementation, _is_offloaded_layer_scales=offloaded),
        router=torch.empty(num_experts, hidden, dtype=router_dtype),
        correction=None if correction_dtype is None else torch.zeros(num_experts, dtype=correction_dtype),
        input_norm=torch.ones(hidden), post_attention_norm=torch.ones(hidden),
    )
    scratch = decoder.Scratch.allocate(config, TensorParallelShard(0, 1), rows, rows, 128, "cpu")
    return weights, config, scratch


def _layer(session, *, rows=2, overlap=True, tune_overlap=True, prefill=False, activation_mode="auto",
           num_valid_tokens=None, reduce_output=False, **geometry):
    return decoder.PreparedFeedForward(0, *_inputs(rows, **geometry), runtime=None, coordinator=None,
        session=session, name="mlp", workspace=session.arena, overlap=overlap, reduce_output=reduce_output,
        prefill=prefill, tune_overlap=tune_overlap, activation_mode=activation_mode, num_valid_tokens=num_valid_tokens)


def _source(layer):
    shape = (layer._tokens, layer._hidden)
    return torch.arange(1, shape[0] * shape[1] + 1).view(shape).bfloat16() / 32


def _assert_serial(layer):
    assert layer.shared_expert_schedule == "serial"
    assert layer.concurrent is layer.concurrent_shared is layer._overlap_owner is None
    assert layer._schedule_handle is None


def _assert_overlap(layer, schedule):
    assert layer.shared_expert_schedule == schedule
    assert layer.concurrent is layer.concurrent_shared is layer._overlap_owner
    assert layer.concurrent.launch_order == (1 if schedule == "overlap_deferred" else 0)


@pytest.mark.parametrize("reduce_output", [False, True])
def test_dense_layer_has_no_routed_schedule(session, reduce_output):
    layer = _layer(session, dense=True, reduce_output=reduce_output)
    session.arena.finalize()
    _assert_serial(layer)
    assert layer.experts is None
    assert not has_shared_expert_schedule_targets(session)
    source = _source(layer)
    torch.testing.assert_close(layer(source), source * 2, rtol=0, atol=0)
    with pytest.raises(ValueError, match="requires routed experts"):
        layer._run_schedule(source, schedule="serial")


@pytest.mark.parametrize("options", [{"overlap": False}, {"rows": 257}])
def test_serial_routed_layers_do_not_register(session, options):
    layer = _layer(session, **options)
    session.arena.finalize()
    _assert_serial(layer)
    assert not has_shared_expert_schedule_targets(session)
    source = _source(layer)
    torch.testing.assert_close(layer(source), source.float() * 2.5, rtol=0, atol=0)


def test_overlap_requires_parallel_scratch(session):
    session.arena = ScratchArena("cpu", overlap=False)
    with pytest.raises(RuntimeError, match="overlap is disabled"):
        _layer(session, overlap=True)


@pytest.mark.parametrize("reason", ["autotune", "effort", "compile", "weights", "scales", "tiered"])
@pytest.mark.parametrize("rows,implementation,expected", [
    (1, "micro", "overlap_deferred"), (2, "micro", "overlap_deferred"),
    (2, "dynamic", "overlap_immediate"), (3, "micro", "overlap_immediate"),
])
def test_ineligible_layers_keep_the_finalized_default(session, reason, rows, implementation, expected):
    session.autotune = reason != "autotune"
    session.autotune_effort = "off" if reason == "effort" else "default"
    layer = _layer(session, rows=rows, implementation=implementation, tune_overlap=reason != "compile",
                   offloaded=reason == "weights")
    layer.experts._is_offloaded_layer_scales = reason == "scales"
    layer.experts._is_tiered_routed_experts = reason == "tiered"
    _assert_overlap(layer, "overlap_immediate")
    session.arena.finalize()
    _assert_overlap(layer, expected)
    assert layer._schedule_handle is None
    assert not getattr(session, "_shared_expert_schedule_tuning", None)


def test_inclusive_overlap_limit_registers_once_on_scratch_rebind(session):
    layer = _layer(session, rows=256)
    assert not has_shared_expert_schedule_targets(session)
    callbacks = tuple(session.arena._finalizers)
    session.arena.finalize()
    handle = layer._schedule_handle
    assert handle.key.rows == 256
    for callback in callbacks:
        callback()
    _assert_overlap(layer, "overlap_immediate")
    assert layer._schedule_handle is handle
    assert session._shared_expert_schedule_tuning._entries == [handle]
    layer.apply_shared_expert_schedule("serial")
    for callback in callbacks:
        callback()
    _assert_serial(layer)
    assert layer._schedule_handle is None


@pytest.mark.parametrize("field,variant", [
    ("prefill", {"prefill": True}), ("num_experts", {"num_experts": 16}), ("top_k", {"top_k": 4}),
    ("routed_intermediate", {"routed_intermediate": 64}), ("default_defer", {"implementation": "dynamic"}),
    ("has_num_valid_tokens", {"num_valid_tokens": torch.tensor([2], dtype=torch.int32)}),
    ("activation_mode", {"activation_mode": "a16"}), ("routed_scaling_factor", {"scale": 2.5}),
    ("swiglu_limit_shared", {"limit": None}), ("experts_format", {"experts_format": "mxfp4"}),
    ("shared_gate_up_format", {"gate_dtype": torch.float32}), ("shared_down_format", {"down_dtype": torch.float32}),
    ("router_dtype", {"router_dtype": torch.float32}), ("correction_dtype", {"correction_dtype": torch.bfloat16}),
    ("correction_dtype", {"correction_dtype": None}),
])
def test_routed_geometry_separates_schedule_keys(session, field, variant):
    base, other = _layer(session), _layer(session, **variant)
    session.arena.finalize()
    left, right = base._schedule_handle.key, other._schedule_handle.key
    assert left != right
    assert dict(left.routed_signature)[field] != dict(right.routed_signature)[field]


def test_materialized_expert_plans_separate_identical_geometry(session):
    first, second = _layer(session), _layer(session)
    session.arena.finalize()
    a, b = first._schedule_handle, second._schedule_handle
    assert a.key == b.key and a.plan_signature() == b.plan_signature()
    second.experts.plan = _Plan("experts", kernel="alternate")
    assert a.plan_signature() != b.plan_signature()


_ORDERS = {
    "overlap_deferred": [("start", 1), "routed", ("finish", 1), "shared"],
    "overlap_immediate": [("start", 0), "shared", "routed", ("finish", 0)],
    "serial": ["routed", "shared"],
}


@pytest.mark.parametrize("reduce_output", [False, True])
def test_forward_uses_bound_order_and_fp32_sum(session, reduce_output):
    layer = _layer(session, reduce_output=reduce_output)
    session.arena.finalize()
    source = _source(layer)
    expected = (source * 2).float() + (source / 2).float()
    assert not torch.equal(expected, expected.bfloat16().float())
    for schedule in ("overlap_deferred", "overlap_immediate", "serial"):
        layer.apply_shared_expert_schedule(schedule)
        assert layer._schedule_handle is None
        if schedule == "serial":
            _assert_serial(layer)
        else:
            _assert_overlap(layer, schedule)
        session.events.clear()
        result = layer(source)
        assert session.events == _ORDERS[schedule]
        torch.testing.assert_close(result, expected, rtol=0, atol=0)
    with pytest.raises(ValueError, match="without an overlap owner"):
        layer.apply_shared_expert_schedule("overlap_immediate")
    with pytest.raises(ValueError, match="without an active overlap owner"):
        layer._run_schedule(source, schedule="overlap_deferred")


@pytest.mark.parametrize("with_counts", [False, True])
def test_schedule_overrides_preserve_binding_and_update_only_live_tokens(session, with_counts):
    metadata = Metadata.allocate(2, 2, 1, "cpu")
    metadata.live_counts.fill_(2)
    layer = _layer(session, num_valid_tokens=metadata.live_counts[:1] if with_counts else None)
    session.arena.finalize()
    owner, handle = layer.concurrent, layer._schedule_handle
    source = _source(layer)
    assert source.count_nonzero() == source.numel()
    live = torch.tensor([1], dtype=torch.int32) if with_counts else None
    expected_routed = source / 2
    if with_counts:
        expected_routed[1:].zero_()
        with pytest.raises(ValueError, match="requires num_valid_tokens"):
            layer._run_schedule(source, schedule="serial")
    for schedule in BASE_SHARED_EXPERT_SCHEDULES:
        session.events.clear()
        metadata.live_counts[0] = 2
        routed, shared = layer._run_schedule(source, schedule=schedule, num_valid_tokens=live)
        assert session.events == _ORDERS[schedule]
        assert metadata.live_counts.tolist() == [2, 2]
        torch.testing.assert_close(routed, expected_routed, rtol=0, atol=0)
        torch.testing.assert_close(shared, source * 2, rtol=0, atol=0)
        _assert_overlap(layer, "overlap_deferred")
        assert layer.concurrent is owner and layer._schedule_handle is handle


@pytest.mark.parametrize("prefill,kind", [(False, "decode"), (True, "prefill")])
@pytest.mark.parametrize("with_counts", [False, True])
def test_trial_writes_bf16_branch_sum_to_private_output(session, prefill, kind, with_counts):
    bound = torch.zeros(1, dtype=torch.int32) if with_counts else None
    layer = _layer(session, prefill=prefill, num_valid_tokens=bound)
    session.arena.finalize()
    trial = layer._build_schedule_trial()
    assert trial.signature_kind == kind
    for schedule in BASE_SHARED_EXPERT_SCHEDULES:
        forward = trial.build_candidate_forward(schedule)
        trial.produce_inputs[0]()
        source = forward.source_buf.clone()
        assert source.abs().amax(dim=1).gt(0).all()
        trial.output_tensor.fill_(float("nan"))
        forward()
        torch.testing.assert_close(trial.output_tensor, source / 2 + source * 2, rtol=0, atol=0)


@pytest.mark.parametrize("mode", ["prefill", "decode", "verify"])
@pytest.mark.parametrize("tune_overlap", [False, True])
def test_decoder_and_speculative_target_respect_tuning_policy(session, monkeypatch, mode, tune_overlap):
    class _Decl:
        def __init__(self, *args, **kwargs):
            self.operands = args
            for k, v in kwargs.items():
                setattr(self, k, v)

        def functional(self, *args, **kwargs):
            return self

    def declaration(*args, **kwargs):
        return _Decl(*args, **kwargs)

    for component in ("PreparedShardedEmbedding", "PreparedRMSNorm", "PreparedVocabularyProjection"):
        monkeypatch.setattr(decoder, component, declaration)
    monkeypatch.setattr(decoder, "PreparedAttention", partial(declaration, reduction=True))
    layer, config, scratch = _inputs(2)
    weights = SimpleNamespace(config=config, shard=TensorParallelShard(0, 1), layers=(layer,),
                              draft=(), embedding=scratch.embedding, norm=layer.input_norm, head=scratch.logits)
    collectives = dict(runtime=None, embedding_runtime=None, vocabulary_runtime=None, coordinator=None)
    pool = SimpleNamespace(backing=scratch.embedding)
    if mode == "verify":
        monkeypatch.setattr(causal_draft, "PreparedBatch", partial(declaration,
            validation_input=torch.zeros(1), validation_sum=torch.zeros(1)))
        monkeypatch.setattr(speculative, "PreparedProposals", declaration)
        owner = SimpleNamespace(weights=weights, scratch=scratch, session=session, pool=pool, workspace=session.arena,
            overlap=True, collectives=collectives, inputs=SimpleNamespace(page_tables=torch.zeros(1, 1)),
            requests=SimpleNamespace(vocab_size=config.vocabulary), completion=None, frame=None, sequence=None,
            rng=None, offset=None, generation=None, draft_scratch=None)
        if not tune_overlap:
            owner.tune_overlap = False
        round_ = speculative.PreparedRound(owner, 1, 2, "verify")
        target = round_.decoder
    else:
        metadata = Metadata.allocate(2, 1 if mode == "prefill" else 2, 1, "cpu")
        target = decoder.PreparedDecoder(weights, scratch, metadata, pool, mode=mode, session=session, name=mode,
            workspace=session.arena, tune_overlap=tune_overlap, **collectives)
    session.arena.finalize()
    block = target.layers[0].feed_forward
    _assert_overlap(block, "overlap_deferred")
    assert has_shared_expert_schedule_targets(session) is tune_overlap
    if tune_overlap:
        assert block._build_schedule_trial().signature_kind == ("prefill" if mode == "prefill" else "decode")


def test_bootstrap_races_one_cohort_in_transient_storage(session, monkeypatch, tmp_path):
    layers = [_layer(session), _layer(session)]
    session.arena.finalize()
    history = []

    @contextmanager
    def transient():
        history.append("enter")
        yield
        history.append("exit")

    class Forward:
        def __init__(self, name, fn):
            self.execution_identity, self.fn = name, fn

        def __call__(self):
            self.fn()

        def retire_after_capture(self):
            self.fn = None
            history.append("retire")

    def capture(forwards, signatures, *, cache_root, **kwargs):
        assert cache_root == tmp_path
        history.append("capture")
        return {}, {name: Forward(name, fn) for name, fn in forwards.items()}

    def race(candidates, *, default, **kwargs):
        history.append("race")
        assert default == "overlap_deferred"
        assert set(candidates) == set(BASE_SHARED_EXPERT_SCHEDULES)
        for composition in candidates.values():
            call = composition.prepared_call()
            call.produce()
            call.reset()
            call.run()
            call.validate()
        return {"implementation": "overlap_immediate"}

    monkeypatch.setattr(expert_overlap, "capture_forwards", capture)
    monkeypatch.setattr(expert_overlap, "composition_race_session", lambda *args, **kwargs: nullcontext())
    monkeypatch.setattr(expert_overlap, "race_compositions", race)
    tuning = {}
    kwargs = dict(coordinator=None, config=SimpleNamespace(kernel_cache=tmp_path),
                  core_storage=SimpleNamespace(transient=transient), progress=None)
    bootstrap._tune_shared_expert_schedules(session, tuning, compile_decoder=False, **kwargs)
    assert not history and not tuning and has_shared_expert_schedule_targets(session)
    bootstrap._tune_shared_expert_schedules(session, tuning, compile_decoder=True, **kwargs)
    report, = tuning["shared_expert_schedules"]
    assert report["targets"] == 2 and report["implementation"] == "overlap_immediate"
    assert history == ["enter", "capture", "race", "retire", "retire", "retire", "exit"]
    for layer in layers:
        _assert_overlap(layer, "overlap_immediate")
        assert layer._schedule_handle is None
    assert not has_shared_expert_schedule_targets(session)
    history.clear()
    skipped = {}
    bootstrap._tune_shared_expert_schedules(session, skipped, compile_decoder=True, **kwargs)
    assert not history and not skipped
