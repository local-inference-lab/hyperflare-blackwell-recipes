# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU contract tests for preparation-time ConcurrentSharedExpert schedule tuning."""

from __future__ import annotations

from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch
from b12x.preparation import FrozenMapping

from hyperflare_recipes.components import expert_overlap
from hyperflare_recipes.components.expert_overlap import (
    ALL_SHARED_EXPERT_SCHEDULES,
    BASE_SHARED_EXPERT_SCHEDULES,
    SHARED_EXPERT_SCHEDULE_OVERLAP_DEFERRED,
    SHARED_EXPERT_SCHEDULE_OVERLAP_IMMEDIATE,
    SHARED_EXPERT_SCHEDULE_SERIAL,
    SHARED_EXPERT_SCHEDULE_SPLIT_DOWN_POST_ROUTE,
    SHARED_EXPERT_SCHEDULE_SPLIT_DOWN_PRE_ROUTE,
    ConcurrentSharedExpert,
    active_sm_count_for_device,
    candidate_shared_expert_schedules,
    default_shared_expert_schedule,
    has_shared_expert_schedule_targets,
    make_shared_expert_schedule_key,
    schedule_launch_order,
    select_shared_expert_schedule,
    session_autotune_enabled,
    tune_shared_expert_schedules,
)
from ignition.preparation.scratch import ScratchArena


class _FakePlan:
    def __init__(self, name: str):
        self.name = name
        self.selection = SimpleNamespace(
            query=FrozenMapping({"name": name}),
            config=FrozenMapping({"impl": "k0"}),
        )
        self.prepared = SimpleNamespace(programs=())
        self.contract = SimpleNamespace(
            query_schema_version=1,
            config_schema_version=1,
            semantic_version=1,
            candidate_contract_version=1,
            config_payload=lambda cfg: cfg,
        )
        self.invocation = FrozenMapping({"name": name})
        self.component_id = f"test.{name}"


def _install_fake_race_harness(
    monkeypatch,
    *,
    winner: str | dict[int, str],
    corrupt_schedule: str | None = None,
):
    """Stub capture_forwards, reset_captured_graphs, composition_race_session, and race_compositions."""
    events: dict[str, list] = {
        "capture_calls": [],
        "reset_graphs": [],
        "retired_forwards": [],
        "race_sessions": [],
        "race_calls": [],
        "validated_schedules": [],
    }

    class _FakeGraph:
        def __init__(self, name: str):
            self.name = name

    class _FakeCompiledForward:
        def __init__(self, name: str, fn):
            self.name = name
            self._fn = fn
            self.execution_identity = f"exec-id:{name}"
            self.retired = False

        def __call__(self):
            self._fn()
            if corrupt_schedule is not None and f"shared-expert-{corrupt_schedule}-" in self.name:
                # Corrupt output to prove validate() rejects divergent schedules.
                for cell in getattr(self._fn, "__closure__", None) or ():
                    val = cell.cell_contents
                    if isinstance(val, torch.Tensor) and val.ndim == 2:
                        val.add_(5.0)

        def retire_after_capture(self):
            self.retired = True
            events["retired_forwards"].append(self.name)

    def fake_capture(forwards, signatures, **kwargs):
        events["capture_calls"].append((tuple(forwards), dict(kwargs)))
        graphs = {name: _FakeGraph(name) for name in forwards}
        compiled = {name: _FakeCompiledForward(name, fn) for name, fn in forwards.items()}
        return graphs, compiled

    def fake_reset_graphs(graphs, *, drain_device=None):
        events["reset_graphs"].append((tuple(graphs), drain_device))

    def fake_race_session(session, *, coordinator, cache_policy):
        events["race_sessions"].append((session, coordinator, cache_policy))
        return nullcontext("shared-race-session")

    def fake_race(candidates, **kwargs):
        events["race_calls"].append((tuple(candidates), dict(kwargs)))
        # Verify every PreparedComposition satisfies ignition identity invariants and passes
        # NaN reset + numerical validation across its producers.
        for name, comp in candidates.items():
            identity = comp.identity()
            assert identity["forward"].startswith(f"exec-id:shared-expert-{name}-")
            call = comp.prepared_call()
            assert call.reset is not None
            assert call.validate is not None
            for produce in call.benchmark_producers:
                produce()
                call.reset()
                assert torch.isnan(call.output).all()
                call.run()
                call.validate()
                events["validated_schedules"].append(name)
        chosen = winner[len(events["race_calls"]) - 1] if isinstance(winner, dict) else winner
        return {
            "implementation": chosen,
            "source": "benchmarked",
            "cache_hits": 0,
            "benchmarked_candidates": len(candidates),
            "rejected_candidates": 0,
            "coverage": {"measured_count": len(candidates)},
        }

    monkeypatch.setattr(expert_overlap, "capture_forwards", fake_capture)
    monkeypatch.setattr(expert_overlap, "reset_captured_graphs", fake_reset_graphs)
    monkeypatch.setattr(expert_overlap, "composition_race_session", fake_race_session)
    monkeypatch.setattr(expert_overlap, "race_compositions", fake_race)
    return events


def test_schedule_candidates_launch_orders_and_defaults():
    assert candidate_shared_expert_schedules(split_down=False) == BASE_SHARED_EXPERT_SCHEDULES
    assert candidate_shared_expert_schedules(split_down=True) == ALL_SHARED_EXPERT_SCHEDULES
    assert BASE_SHARED_EXPERT_SCHEDULES == (
        "serial",
        "overlap_immediate",
        "overlap_deferred",
    )
    assert ALL_SHARED_EXPERT_SCHEDULES == (
        "serial",
        "overlap_immediate",
        "overlap_deferred",
        "split_down_pre_route",
        "split_down_post_route",
    )
    assert schedule_launch_order(SHARED_EXPERT_SCHEDULE_SERIAL) is None
    assert schedule_launch_order(SHARED_EXPERT_SCHEDULE_OVERLAP_IMMEDIATE) == 0
    assert schedule_launch_order(SHARED_EXPERT_SCHEDULE_OVERLAP_DEFERRED) == 1
    assert schedule_launch_order(SHARED_EXPERT_SCHEDULE_SPLIT_DOWN_PRE_ROUTE) == 2
    assert schedule_launch_order(SHARED_EXPERT_SCHEDULE_SPLIT_DOWN_POST_ROUTE) == 2
    with pytest.raises(ValueError, match="unknown shared-expert schedule"):
        schedule_launch_order("invalid")

    assert default_shared_expert_schedule(overlap=False) == "serial"
    assert default_shared_expert_schedule(overlap=True) == "overlap_immediate"
    assert default_shared_expert_schedule(overlap=True, defer_launch=True) == "overlap_deferred"
    assert default_shared_expert_schedule(overlap=True, split_down=True) == "split_down_pre_route"
    assert (
        default_shared_expert_schedule(overlap=True, split_down=True, split_after_route=True)
        == "split_down_post_route"
    )
    with pytest.raises(ValueError, match="mutually exclusive"):
        default_shared_expert_schedule(overlap=True, defer_launch=True, split_down=True)


def test_schedule_key_normalization_and_sm_differentiation():
    assert active_sm_count_for_device(torch.device("cpu")) == 1
    assert active_sm_count_for_device(None) == 1

    key_a = make_shared_expert_schedule_key(
        hidden=4096,
        sh_intermediate=1024,
        routed_signature={"recipe": "glm53", "top_k": 8, "modes": ["a16", "bf16"]},
        rows=8,
        active_sms=48,
    )
    key_b = make_shared_expert_schedule_key(
        hidden=4096,
        sh_intermediate=1024,
        routed_signature={"modes": ("a16", "bf16"), "top_k": 8, "recipe": "glm53"},
        rows=8,
        active_sms=48,
    )
    assert key_a == key_b
    assert hash(key_a) == hash(key_b)
    # Geometry must be directly accepted by b12x FrozenMapping used in race_compositions.
    frozen = FrozenMapping(key_a.to_geometry())
    assert frozen["active_sms"] == 48
    assert frozen["routed_signature"]["recipe"] == "glm53"

    # Changing active_sms (40 vs 44 vs 48 SM Spark variants), rows, or split_down must differ.
    key_40 = make_shared_expert_schedule_key(
        hidden=4096, sh_intermediate=1024, routed_signature="glm53-tp2", rows=8, active_sms=40
    )
    key_44 = make_shared_expert_schedule_key(
        hidden=4096, sh_intermediate=1024, routed_signature="glm53-tp2", rows=8, active_sms=44
    )
    key_split = make_shared_expert_schedule_key(
        hidden=4096,
        sh_intermediate=1024,
        routed_signature="glm53-tp2",
        rows=8,
        active_sms=44,
        split_down=True,
    )
    assert len({key_40, key_44, key_split}) == 3

    with pytest.raises(ValueError, match="positive integer"):
        make_shared_expert_schedule_key(
            hidden=0, sh_intermediate=1024, routed_signature="x", rows=1, active_sms=48
        )
    with pytest.raises(ValueError, match="non-empty"):
        make_shared_expert_schedule_key(
            hidden=4096, sh_intermediate=1024, routed_signature={}, rows=1, active_sms=48
        )


def test_concurrent_shared_expert_set_schedule_override_and_flags_split_down(monkeypatch):
    owner = ConcurrentSharedExpert.__new__(ConcurrentSharedExpert)
    owner.outputs = [torch.zeros((2, 8)), torch.zeros((2, 4)), torch.zeros((2, 8))]
    owner.weights = [torch.zeros((8, 8)), torch.zeros((8, 4))]
    owner.scales = [None, None]
    owner.gains = [None, None]
    owner.activation_scales = [None, None]
    owner.scale_kinds = [0, 0]
    owner.workspace = torch.zeros(16, dtype=torch.uint8)
    owner.plans = [1, 2, 3]
    owner.activation = "swiglu"
    owner.limit = float("inf")
    owner.round_silu = True
    owner.stream_handle = 7
    owner.bound_encoded = []
    owner.encoding_offsets = [0, 0, 0]
    owner.quantizers = [0, 0]
    owner.flag_tensors = []
    owner.flag_indices = []
    owner.mlp = SimpleNamespace(down_projection=SimpleNamespace(output=owner.outputs[2]))

    owner.set_schedule(SHARED_EXPERT_SCHEDULE_OVERLAP_DEFERRED)
    assert owner.launch_order == 1 and owner.defer_launch is True
    assert owner.schedule == SHARED_EXPERT_SCHEDULE_OVERLAP_DEFERRED

    owner.set_schedule(SHARED_EXPERT_SCHEDULE_SPLIT_DOWN_POST_ROUTE)
    assert owner.launch_order == 2 and owner.defer_launch is False
    assert owner.schedule == SHARED_EXPERT_SCHEDULE_SPLIT_DOWN_POST_ROUTE

    owner.set_schedule(SHARED_EXPERT_SCHEDULE_OVERLAP_IMMEDIATE)
    assert owner.launch_order == 0 and owner.defer_launch is False

    with pytest.raises(ValueError, match="overlap schedule"):
        owner.set_schedule(SHARED_EXPERT_SCHEDULE_SERIAL)

    observed_orders: list[tuple[str, int]] = []
    monkeypatch.setattr(
        expert_overlap,
        "_start_shared_expert",
        lambda *args: observed_orders.append(("start", args[13])),
    )
    monkeypatch.setattr(
        expert_overlap,
        "_join_shared_expert",
        lambda *args: observed_orders.append(("join", args[14])),
    )
    monkeypatch.setattr(expert_overlap, "order_barrier", lambda anchor, deps: None)

    src = torch.zeros((2, 8))
    owner.start(src, launch_order=2)
    owner.finish(src, src, launch_order=2)
    assert observed_orders == [("start", 2), ("join", 2)]
    # Explicit launch_order override must not mutate the bound schedule.
    assert owner.launch_order == 0
    with pytest.raises(ValueError, match="launch_order override"):
        owner.start(src, launch_order=9)

    # Verify _start_shared_expert_flags / _join_shared_expert_flags honor launch_order == 2 phases.
    flag_phases: list[tuple[str, int]] = []

    class _FakeStream:
        def __init__(self, *args, **kwargs):
            pass

        def wait_stream(self, other):
            pass

    monkeypatch.setattr(torch.cuda, "current_stream", lambda device=None: _FakeStream())
    monkeypatch.setattr(torch.cuda, "ExternalStream", _FakeStream)
    monkeypatch.setattr(
        expert_overlap,
        "_run_shared_expert",
        lambda *args, phase=0, **kwargs: flag_phases.append(("run", phase)),
    )
    expert_overlap._start_shared_expert_flags(
        src,
        owner.weights,
        owner.scales,
        owner.gains,
        owner.activation_scales,
        owner.scale_kinds,
        owner.outputs,
        owner.workspace,
        [torch.zeros(1, dtype=torch.int32)],
        [0, -1],
        owner.plans,
        owner.activation,
        owner.limit,
        owner.round_silu,
        7,
        2,
        [],
        owner.encoding_offsets,
        owner.quantizers,
        [],
    )
    expert_overlap._join_shared_expert_flags(
        src,
        src,
        owner.weights,
        owner.scales,
        owner.gains,
        owner.activation_scales,
        owner.scale_kinds,
        owner.outputs,
        owner.workspace,
        [torch.zeros(1, dtype=torch.int32)],
        [0, -1],
        owner.plans,
        owner.activation,
        owner.limit,
        owner.round_silu,
        7,
        2,
        [],
        owner.encoding_offsets,
        owner.quantizers,
    )
    assert flag_phases == [("run", 1), ("run", 2)]


@pytest.mark.parametrize(
    "session",
    [
        None,
        SimpleNamespace(autotune=False),
        SimpleNamespace(autotune=True, autotune_effort="off"),
        SimpleNamespace(autotune=False, autotune_effort="default"),
    ],
)
def test_select_shared_expert_schedule_autotune_off_zero_overhead(monkeypatch, session):
    assert session_autotune_enabled(session) is False
    monkeypatch.setattr(
        expert_overlap,
        "capture_forwards",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("capture must not run")),
    )
    monkeypatch.setattr(
        expert_overlap,
        "race_compositions",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("race must not run")),
    )
    build_calls = []
    key = make_shared_expert_schedule_key(
        hidden=4096, sh_intermediate=1024, routed_signature="glm53", rows=4, active_sms=48
    )
    result = select_shared_expert_schedule(
        key=key,
        default_schedule=SHARED_EXPERT_SCHEDULE_OVERLAP_DEFERRED,
        session=session,
        build_candidate_forward=lambda name: build_calls.append(name),
    )
    assert result["implementation"] == SHARED_EXPERT_SCHEDULE_OVERLAP_DEFERRED
    assert result["source"] == "default"
    assert result["benchmarked_candidates"] == 0
    assert result["session_cache_hit"] is False
    assert build_calls == []


@pytest.mark.parametrize("split_down", [False, True])
def test_select_shared_expert_schedule_races_caches_and_cleans_up(monkeypatch, split_down):
    expected_winner = (
        SHARED_EXPERT_SCHEDULE_SPLIT_DOWN_POST_ROUTE
        if split_down
        else SHARED_EXPERT_SCHEDULE_OVERLAP_DEFERRED
    )
    events = _install_fake_race_harness(monkeypatch, winner=expected_winner)
    session = SimpleNamespace(autotune=True, autotune_effort="default")
    source_buf = torch.empty((4, 8), dtype=torch.bfloat16)
    output_buf = torch.empty((4, 8), dtype=torch.bfloat16)
    patterns = [torch.full((4, 8), float(i + 1), dtype=torch.bfloat16) for i in range(4)]
    producers = tuple((lambda p=p: source_buf.copy_(p)) for p in patterns[:3])
    holdouts = (lambda: source_buf.copy_(patterns[3]),)

    executed: list[str] = []

    def build_forward(schedule: str):
        def _run():
            executed.append(schedule)
            output_buf.copy_(source_buf * 2.0)

        return _run

    key = make_shared_expert_schedule_key(
        hidden=4096,
        sh_intermediate=1024,
        routed_signature={"recipe": "glm53", "top_k": 8},
        rows=4,
        active_sms=44,
        split_down=split_down,
    )
    plans = (("router", _FakePlan("router")), ("experts", _FakePlan("experts")), ("ignored", object()))
    first = select_shared_expert_schedule(
        key=key,
        default_schedule=SHARED_EXPERT_SCHEDULE_OVERLAP_IMMEDIATE,
        session=session,
        build_candidate_forward=build_forward,
        plans=plans,
        output_tensor=output_buf,
        produce_inputs=producers,
        holdout_producers=holdouts,
    )
    expected_candidates = candidate_shared_expert_schedules(split_down=split_down)
    assert first["implementation"] == expected_winner
    assert first["source"] == "benchmarked"
    assert first["session_cache_hit"] is False
    captured_names = events["capture_calls"][0][0]
    assert len(captured_names) == len(expected_candidates)
    for cname, sched in zip(captured_names, expected_candidates, strict=True):
        assert cname.startswith(f"shared-expert-{sched}-4-")
    assert events["race_calls"][0][0] == expected_candidates
    race_kwargs = events["race_calls"][0][1]
    assert race_kwargs["operation"] == "shared-expert-overlap-schedule"
    assert race_kwargs["geometry"]["active_sms"] == 44
    assert race_kwargs["geometry"]["split_down"] is split_down
    assert race_kwargs["default"] == SHARED_EXPERT_SCHEDULE_OVERLAP_IMMEDIATE
    # Graphs and compiled forwards are always cleaned up after racing.
    assert len(events["reset_graphs"]) == 1
    assert len(events["retired_forwards"]) == len(expected_candidates)
    # Holdout pattern ran on winning schedule.
    assert executed[-1] == expected_winner
    assert torch.equal(output_buf, patterns[3] * 2.0)

    # Second call with identical key hits the session cache without recapturing or reracing.
    second = select_shared_expert_schedule(
        key=key,
        default_schedule=SHARED_EXPERT_SCHEDULE_OVERLAP_IMMEDIATE,
        session=session,
        build_candidate_forward=lambda name: (_ for _ in ()).throw(AssertionError("cache hit expected")),
        plans=plans,
        output_tensor=output_buf,
        produce_inputs=producers,
    )
    assert second["implementation"] == expected_winner
    assert second["session_cache_hit"] is True
    assert len(events["race_calls"]) == 1

    # Different active_sms misses the session cache and triggers a fresh race.
    key_48 = make_shared_expert_schedule_key(
        hidden=4096,
        sh_intermediate=1024,
        routed_signature={"recipe": "glm53", "top_k": 8},
        rows=4,
        active_sms=48,
        split_down=split_down,
    )
    third = select_shared_expert_schedule(
        key=key_48,
        default_schedule=SHARED_EXPERT_SCHEDULE_OVERLAP_IMMEDIATE,
        session=session,
        build_candidate_forward=build_forward,
        plans=plans,
        output_tensor=output_buf,
        produce_inputs=producers,
    )
    assert third["session_cache_hit"] is False
    assert len(events["race_calls"]) == 2
    # Different active_sms must use distinct ForwardCache names to avoid cache collisions.
    assert set(events["capture_calls"][0][0]).isdisjoint(set(events["capture_calls"][1][0]))


def test_select_shared_expert_schedule_rejects_bad_candidate_and_rank_disagreement(monkeypatch):
    source_buf = torch.ones((4, 8), dtype=torch.bfloat16)
    output_buf = torch.empty((4, 8), dtype=torch.bfloat16)
    key = make_shared_expert_schedule_key(
        hidden=4096, sh_intermediate=1024, routed_signature="glm53", rows=4, active_sms=48
    )

    # (a) split_down schedule rejected when key.split_down=False.
    with pytest.raises(ValueError, match="split_down=True"):
        select_shared_expert_schedule(
            key=key,
            default_schedule=SHARED_EXPERT_SCHEDULE_SERIAL,
            session=SimpleNamespace(autotune=False),
            candidates=(SHARED_EXPERT_SCHEDULE_SERIAL, SHARED_EXPERT_SCHEDULE_SPLIT_DOWN_PRE_ROUTE),
        )

    # (b) Divergent candidate fails numerical validation and still cleans up graphs/forwards.
    events = _install_fake_race_harness(
        monkeypatch,
        winner=SHARED_EXPERT_SCHEDULE_OVERLAP_IMMEDIATE,
        corrupt_schedule=SHARED_EXPERT_SCHEDULE_OVERLAP_DEFERRED,
    )
    with pytest.raises(AssertionError):
        select_shared_expert_schedule(
            key=key,
            default_schedule=SHARED_EXPERT_SCHEDULE_OVERLAP_IMMEDIATE,
            session=SimpleNamespace(autotune=True),
            build_candidate_forward=lambda _sched: (lambda: output_buf.copy_(source_buf)),
            output_tensor=output_buf,
            produce_inputs=(lambda: source_buf.fill_(1.0),),
        )
    assert len(events["reset_graphs"]) == 1
    assert len(events["retired_forwards"]) == len(BASE_SHARED_EXPERT_SCHEDULES)

    # (c) Multi-rank schedule disagreement raises RuntimeError and cleans up.
    events2 = _install_fake_race_harness(
        monkeypatch, winner=SHARED_EXPERT_SCHEDULE_OVERLAP_IMMEDIATE
    )
    disagreeing_coord = SimpleNamespace(
        ranks=(0, 1),
        barrier=lambda key, ranks: None,
        same_on_every_rank=lambda value: False,
    )
    with pytest.raises(RuntimeError, match="different shared-expert overlap schedules"):
        select_shared_expert_schedule(
            key=key,
            default_schedule=SHARED_EXPERT_SCHEDULE_OVERLAP_IMMEDIATE,
            session=SimpleNamespace(autotune=True),
            build_candidate_forward=lambda _sched: (lambda: output_buf.copy_(source_buf)),
            output_tensor=output_buf,
            produce_inputs=(lambda: source_buf.fill_(1.0),),
            coordinator=disagreeing_coord,
        )
    assert len(events2["reset_graphs"]) == 1
    assert len(events2["retired_forwards"]) == len(BASE_SHARED_EXPERT_SCHEDULES)


def test_glm53_moe_schedule_registration_dedup_and_binding(monkeypatch):
    from hyperflare_recipes.recipes.glm53 import moe

    launches: list[tuple[str, int | None]] = []

    class _FakeOp:
        def __init__(self, name, out):
            self.name = name
            self.out = out
            self.plan = _FakePlan(name)

        def __call__(self, *args, **kwargs):
            launches.append((self.name, None))
            return self.out

    class _FakeMLP(_FakeOp):
        def __init__(self, name, out):
            super().__init__(name, out)
            self.up_projection = SimpleNamespace(plan=_FakePlan(f"{name}.up"))
            self.down_projection = SimpleNamespace(plan=_FakePlan(f"{name}.down"))
            self.activation_plan = None

    class _FakeConcurrent:
        def __init__(self, mlp, *, parallel_plans, session, workspace, defer_launch=False, **kw):
            del parallel_plans, session, workspace, kw
            self.mlp = mlp
            self._defer_launch = bool(defer_launch)
            self.launch_order = int(self._defer_launch)

        @property
        def defer_launch(self):
            return self._defer_launch

        def set_schedule(self, schedule: str):
            order = schedule_launch_order(schedule)
            assert order is not None
            self._defer_launch = order == 1
            self.launch_order = order

        def start(self, source, *, anchors=(), launch_order=None):
            active = self.launch_order if launch_order is None else launch_order
            launches.append(("fork", active))
            return SimpleNamespace(source=source)

        def finish(self, pending, routed, *, launch_order=None):
            active = self.launch_order if launch_order is None else launch_order
            launches.append(("join", active))
            return self.mlp.out

    def _make_glm(rows: int, *, session, overlap: bool):
        routed = torch.full((rows, 4096), 2.0, dtype=torch.bfloat16)
        shared = torch.full((rows, 4096), 3.0, dtype=torch.bfloat16)
        monkeypatch.setattr(
            moe, "UnquantizedProjection", lambda *a, **k: _FakeOp("router", torch.zeros((rows, 288)))
        )
        monkeypatch.setattr(
            moe, "PreparedRouter", lambda *a, **k: _FakeOp("route", SimpleNamespace(ids=None, weights=None))
        )
        monkeypatch.setattr(moe, "PreparedMLP", lambda *a, **k: _FakeMLP("shared", shared))
        monkeypatch.setattr(moe, "PreparedRoutedExperts", lambda *a, **k: _FakeOp("experts", routed))
        monkeypatch.setattr(moe, "ConcurrentSharedExpert", _FakeConcurrent)
        gate = SimpleNamespace(
            num_group=1,
            topk_group=1,
            top_k=8,
            num_experts=288,
            norm_topk_prob=True,
            routed_scaling_factor=2.5,
        )
        weights = SimpleNamespace(
            router=torch.zeros((288, 4096), dtype=torch.bfloat16),
            correction=torch.zeros(288),
            shared=None,
            experts_a4_prefill=False,
            experts=SimpleNamespace(num_experts=288, hidden_size=4096, intermediate_size=1024),
        )
        source = torch.zeros((rows, 4096), dtype=torch.bfloat16)
        return moe.PreparedGlmMoe(
            SimpleNamespace(gate=gate, config=SimpleNamespace(swiglu_limit=None)),
            source,
            weights,
            moe.MoeScratch.allocate(rows, 2, "cpu"),
            session=session,
            name="moe",
            workspace=ScratchArena("cpu", overlap=overlap),
        )

    # 1. --autotune-effort off: zero registrations, exact conservative defaults.
    off_session = SimpleNamespace(autotune=False, autotune_effort="off")
    glm_r1_off = _make_glm(1, session=off_session, overlap=True)
    glm_r4_off = _make_glm(4, session=off_session, overlap=True)
    assert has_shared_expert_schedule_targets(off_session) is False
    assert glm_r1_off.concurrent_shared.launch_order == 1
    assert glm_r4_off.concurrent_shared.launch_order == 0
    assert tune_shared_expert_schedules(off_session) == []

    # 2. workspace.overlap=False even with autotune=True: never registers.
    no_ov_session = SimpleNamespace(autotune=True, autotune_effort="default")
    glm_no_ov = _make_glm(4, session=no_ov_session, overlap=False)
    assert has_shared_expert_schedule_targets(no_ov_session) is False
    assert glm_no_ov.concurrent_shared is None

    # 3. autotune=True: two identical rows=4 layers coalesce into ONE race; rows=1 gets a second race.
    events = _install_fake_race_harness(
        monkeypatch,
        winner={0: SHARED_EXPERT_SCHEDULE_SERIAL, 1: SHARED_EXPERT_SCHEDULE_OVERLAP_DEFERRED},
    )
    on_session = SimpleNamespace(autotune=True, autotune_effort="default")
    layer0 = _make_glm(4, session=on_session, overlap=True)
    layer1 = _make_glm(4, session=on_session, overlap=True)
    layer_r1 = _make_glm(1, session=on_session, overlap=True)
    assert has_shared_expert_schedule_targets(on_session) is True

    report = tune_shared_expert_schedules(on_session)
    assert len(report) == 2
    assert len(events["race_calls"]) == 2
    assert len(events["race_sessions"]) == 1  # Shared race session across both keys.
    assert report[0]["targets"] == 2 and report[0]["implementation"] == "serial"
    assert report[1]["targets"] == 1 and report[1]["implementation"] == "overlap_deferred"
    assert has_shared_expert_schedule_targets(on_session) is False

    # Both rows=4 layers bound "serial" (concurrent_shared disabled) and run serially.
    assert layer0.concurrent_shared is None and layer1.concurrent_shared is None
    launches.clear()
    out0 = layer0(torch.zeros((4, 4096), dtype=torch.bfloat16))
    assert [name for name, _ in launches] == ["router", "route", "experts", "shared"]
    assert torch.equal(out0, torch.full((4, 4096), 5.0, dtype=torch.bfloat16))

    # rows=1 layer kept overlap_deferred (launch_order=1).
    assert layer_r1.concurrent_shared is not None and layer_r1.concurrent_shared.launch_order == 1


def test_nemotron_h_moe_schedule_registration_dedup_and_binding(monkeypatch):
    from hyperflare_recipes.recipes.nemotron_h import moe

    launches: list[tuple[str, int | None]] = []

    class _FakeOp:
        def __init__(self, name, out):
            self.name = name
            self.out = out
            self.plan = _FakePlan(name)

        def __call__(self, *args, **kwargs):
            launches.append((self.name, None))
            return self.out

    class _FakeMLP(_FakeOp):
        def __init__(self, name, out):
            super().__init__(name, out)
            self.up_projection = SimpleNamespace(plan=_FakePlan(f"{name}.up"))
            self.down_projection = SimpleNamespace(plan=_FakePlan(f"{name}.down"))
            self.activation_plan = None

    class _FakeConcurrent:
        def __init__(self, mlp, *, parallel_plans, session, workspace, defer_launch=False, **kw):
            del parallel_plans, session, workspace, kw
            self.mlp = mlp
            self._defer_launch = bool(defer_launch)
            self.launch_order = int(self._defer_launch)

        def set_schedule(self, schedule: str):
            order = schedule_launch_order(schedule)
            assert order is not None
            self._defer_launch = order == 1
            self.launch_order = order

        def start(self, source, *, anchors=(), launch_order=None):
            active = self.launch_order if launch_order is None else launch_order
            launches.append(("fork", active))
            return SimpleNamespace(source=source)

        def finish(self, pending, routed, *, launch_order=None):
            active = self.launch_order if launch_order is None else launch_order
            launches.append(("join", active))
            return self.mlp.out

    def _make_nh(tokens: int, *, session, overlap: bool):
        hidden = 128
        latent = 64
        routed = torch.full((tokens, hidden), 2.0, dtype=torch.bfloat16)
        shared = torch.full((tokens, hidden), 3.0, dtype=torch.bfloat16)
        monkeypatch.setattr(
            moe, "UnquantizedProjection", lambda *a, **k: _FakeOp("router", torch.zeros((tokens, 16)))
        )
        monkeypatch.setattr(
            moe, "PreparedRouter", lambda *a, **k: _FakeOp("route", SimpleNamespace(ids=None, weights=None))
        )
        monkeypatch.setattr(
            moe,
            "prepare_projection",
            lambda src, w, out, *, name, **k: _FakeOp(
                "down" if name.endswith(".latent_down") else "up",
                torch.zeros((tokens, latent), dtype=torch.bfloat16) if name.endswith(".latent_down") else routed,
            ),
        )
        monkeypatch.setattr(
            moe,
            "PreparedRoutedExperts",
            lambda *a, **k: _FakeOp("experts", torch.zeros((tokens, latent), dtype=torch.bfloat16)),
        )
        monkeypatch.setattr(moe, "PreparedUngatedMLP", lambda *a, **k: _FakeMLP("shared", shared))
        monkeypatch.setattr(moe, "ConcurrentSharedExpert", _FakeConcurrent)

        config = SimpleNamespace(
            hidden=hidden,
            text={"routed_scaling_factor": 1.0, "moe_latent_size": latent},
            block_config=lambda idx: {"n_routed_experts": 16, "num_experts_per_tok": 4},
            local_shared_intermediate=lambda shard: 64,
        )
        experts_plan = SimpleNamespace(
            activation=SimpleNamespace(a16_max_tokens=0, mode=SimpleNamespace(value="a16")),
            source=SimpleNamespace(format=None),
        )
        weights = {
            "router": torch.zeros((16, hidden), dtype=torch.bfloat16),
            "correction": torch.zeros(16, dtype=torch.float32),
            "latent_down": torch.zeros((latent, hidden), dtype=torch.bfloat16),
            "latent_up": torch.zeros((hidden, latent), dtype=torch.bfloat16),
            "experts": SimpleNamespace(plan=experts_plan),
            "shared_up": torch.zeros((64, hidden), dtype=torch.bfloat16),
            "shared_down": torch.zeros((hidden, 64), dtype=torch.bfloat16),
        }
        source = torch.zeros((tokens, hidden), dtype=torch.bfloat16)
        return moe.PreparedLatentMoE(
            weights,
            source,
            config,
            1,
            session=session,
            name="nh",
            workspace=ScratchArena("cpu", overlap=overlap),
        )

    # 1. --autotune-effort off: exact conservative defaults, zero registrations.
    off_session = SimpleNamespace(autotune=False, autotune_effort="off")
    nh_t4_off = _make_nh(4, session=off_session, overlap=True)
    nh_t1_off = _make_nh(1, session=off_session, overlap=True)
    assert has_shared_expert_schedule_targets(off_session) is False
    assert nh_t4_off.concurrent_shared.launch_order == 1
    assert nh_t1_off.concurrent_shared.launch_order == 0

    # 2. workspace.overlap=False: never registers.
    no_ov_session = SimpleNamespace(autotune=True, autotune_effort="default")
    nh_no_ov = _make_nh(4, session=no_ov_session, overlap=False)
    assert has_shared_expert_schedule_targets(no_ov_session) is False
    assert nh_no_ov.concurrent_shared is None

    # 3. autotune=True: two tokens=4 layers coalesce into ONE race and bind "overlap_immediate".
    events = _install_fake_race_harness(
        monkeypatch, winner=SHARED_EXPERT_SCHEDULE_OVERLAP_IMMEDIATE
    )
    on_session = SimpleNamespace(autotune=True, autotune_effort="default")
    nh0 = _make_nh(4, session=on_session, overlap=True)
    nh1 = _make_nh(4, session=on_session, overlap=True)
    # Before tuning, conservative default for tokens=4 is overlap_deferred (launch_order=1).
    assert nh0.concurrent_shared.launch_order == 1
    assert nh1.concurrent_shared.launch_order == 1

    report = tune_shared_expert_schedules(on_session)
    assert len(report) == 1
    assert report[0]["targets"] == 2
    assert report[0]["implementation"] == SHARED_EXPERT_SCHEDULE_OVERLAP_IMMEDIATE
    assert len(events["race_calls"]) == 1
    assert nh0.concurrent_shared.launch_order == 0
    assert nh1.concurrent_shared.launch_order == 0

    # Executing with metadata runs overlap_immediate fork/join.
    launches.clear()
    meta = SimpleNamespace(live_counts=torch.tensor([4], dtype=torch.int32))
    out = nh0(torch.zeros((4, 128), dtype=torch.bfloat16), meta)
    assert launches == [
        ("fork", 0),
        ("router", None),
        ("route", None),
        ("down", None),
        ("experts", None),
        ("up", None),
        ("join", 0),
    ]
    assert torch.equal(out, torch.full((4, 128), 5.0, dtype=torch.bfloat16))


def test_nemotron_h_sm121_tokens32_conservative_off_vs_autotune_on(monkeypatch):
    from hyperflare_recipes.recipes.nemotron_h import moe

    class _FakeOp:
        def __init__(self, name, out):
            self.name = name
            self.out = out
            self.plan = _FakePlan(name)

        def __call__(self, *args, **kwargs):
            return self.out

    class _FakeMLP(_FakeOp):
        def __init__(self, name, out):
            super().__init__(name, out)
            self.up_projection = SimpleNamespace(plan=_FakePlan(f"{name}.up"))
            self.down_projection = SimpleNamespace(plan=_FakePlan(f"{name}.down"))
            self.activation_plan = None

    class _FakeConcurrent:
        def __init__(self, mlp, *, parallel_plans, session, workspace, defer_launch=False, **kw):
            del parallel_plans, session, workspace, kw
            self.mlp = mlp
            self._defer_launch = bool(defer_launch)
            self.launch_order = int(self._defer_launch)

        def set_schedule(self, schedule: str):
            order = schedule_launch_order(schedule)
            assert order is not None
            self._defer_launch = order == 1
            self.launch_order = order

        def start(self, source, *, anchors=(), launch_order=None):
            return SimpleNamespace(source=source)

        def finish(self, pending, routed, *, launch_order=None):
            return self.mlp.out

    tokens, hidden, latent = 32, 128, 64
    routed = torch.full((tokens, hidden), 2.0, dtype=torch.bfloat16)
    shared = torch.full((tokens, hidden), 3.0, dtype=torch.bfloat16)
    monkeypatch.setattr(moe, "UnquantizedProjection", lambda *a, **k: _FakeOp("router", torch.zeros((tokens, 16))))
    monkeypatch.setattr(moe, "PreparedRouter", lambda *a, **k: _FakeOp("route", SimpleNamespace(ids=None, weights=None)))
    monkeypatch.setattr(
        moe,
        "prepare_projection",
        lambda src, w, out, *, name, **k: _FakeOp(
            "down" if name.endswith(".latent_down") else "up",
            torch.zeros((tokens, latent), dtype=torch.bfloat16) if name.endswith(".latent_down") else routed,
        ),
    )
    monkeypatch.setattr(
        moe, "PreparedRoutedExperts", lambda *a, **k: _FakeOp("experts", torch.zeros((tokens, latent), dtype=torch.bfloat16))
    )
    monkeypatch.setattr(moe, "PreparedUngatedMLP", lambda *a, **k: _FakeMLP("shared", shared))
    monkeypatch.setattr(moe, "ConcurrentSharedExpert", _FakeConcurrent)

    config = SimpleNamespace(
        hidden=hidden,
        text={"routed_scaling_factor": 1.0, "moe_latent_size": latent},
        block_config=lambda idx: {"n_routed_experts": 16, "num_experts_per_tok": 4},
        local_shared_intermediate=lambda shard: 64,
    )
    experts_plan = SimpleNamespace(
        activation=SimpleNamespace(a16_max_tokens=0, mode=SimpleNamespace(value="a16")),
        source=SimpleNamespace(format=None),
    )
    weights = {
        "router": torch.zeros((16, hidden), dtype=torch.bfloat16),
        "correction": torch.zeros(16, dtype=torch.float32),
        "latent_down": torch.zeros((latent, hidden), dtype=torch.bfloat16),
        "latent_up": torch.zeros((hidden, latent), dtype=torch.bfloat16),
        "experts": SimpleNamespace(plan=experts_plan),
        "shared_up": torch.zeros((64, hidden), dtype=torch.bfloat16),
        "shared_down": torch.zeros((hidden, 64), dtype=torch.bfloat16),
    }

    # Simulate SM121 capability check without allocating CUDA tensors.
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda dev: (12, 1))
    orig_device_type = torch.device

    class _FakeSm121Source:
        shape = (tokens, hidden)
        dtype = torch.bfloat16
        device = SimpleNamespace(type="cuda", index=0)

    monkeypatch.setattr(
        moe,
        "declaration_tensor",
        lambda ex, name, shape, dtype, dev: torch.zeros(shape, dtype=dtype, device="cpu"),
    )
    monkeypatch.setattr(
        moe.RouterScratch,
        "allocate",
        classmethod(lambda cls, t, dev, **kw: SimpleNamespace(ids=None, weights=None)),
    )
    monkeypatch.setattr(expert_overlap, "active_sm_count_for_device", lambda dev: 44)
    orig_make_buffers = expert_overlap.make_bf16_schedule_trial_buffers
    monkeypatch.setattr(
        expert_overlap,
        "make_bf16_schedule_trial_buffers",
        lambda r, h, dev, **kw: orig_make_buffers(r, h, orig_device_type("cpu"), **kw),
    )

    # 1. --autotune-effort off on SM121 at tokens=32 (>16): stays serial with no overlap owner.
    off_session = SimpleNamespace(autotune=False, autotune_effort="off")
    off_block = moe.PreparedLatentMoE(
        weights, _FakeSm121Source(), config, 1, session=off_session, name="nh32",
        workspace=ScratchArena("cpu", overlap=True),
    )
    assert off_block._overlap_owner is None
    assert off_block.concurrent_shared is None
    assert off_block.shared_expert_schedule == SHARED_EXPERT_SCHEDULE_SERIAL
    assert has_shared_expert_schedule_targets(off_session) is False

    # 2. autotune=True on SM121 at tokens=32 (<=64): starts serial, races, and binds winner.
    events = _install_fake_race_harness(monkeypatch, winner=SHARED_EXPERT_SCHEDULE_OVERLAP_IMMEDIATE)
    on_session = SimpleNamespace(autotune=True, autotune_effort="default")
    on_block = moe.PreparedLatentMoE(
        weights, _FakeSm121Source(), config, 1, session=on_session, name="nh32_on",
        workspace=ScratchArena("cpu", overlap=True),
    )
    assert on_block._overlap_owner is not None
    assert on_block.concurrent_shared is None  # Conservative default until tuned.
    assert on_block.shared_expert_schedule == SHARED_EXPERT_SCHEDULE_SERIAL
    assert has_shared_expert_schedule_targets(on_session) is True

    # Ensure trial live_counts uses CPU in this mock.
    on_block._device = orig_device_type("cpu")
    report = tune_shared_expert_schedules(on_session)
    assert len(report) == 1
    assert report[0]["geometry"]["active_sms"] == 44
    assert report[0]["implementation"] == SHARED_EXPERT_SCHEDULE_OVERLAP_IMMEDIATE
    assert len(events["race_calls"]) == 1
    assert on_block.concurrent_shared is on_block._overlap_owner
    assert on_block.concurrent_shared.launch_order == 0


def test_glm53_offloaded_experts_skip_schedule_registration(monkeypatch):
    """Blocker 2: glm53 --enable-offload (OffloadedLayerScales / PreparedTieredRoutedExperts) must not register."""
    from hyperflare_recipes.recipes.glm53 import moe

    class _FakeOp:
        def __init__(self, name, out):
            self.plan = _FakePlan(name)
            self.out = out

        def __call__(self, *args, **kwargs):
            return self.out

    class _FakeMLP(_FakeOp):
        def __init__(self, name, out):
            super().__init__(name, out)
            self.up_projection = SimpleNamespace(plan=_FakePlan(f"{name}.up"))
            self.down_projection = SimpleNamespace(plan=_FakePlan(f"{name}.down"))
            self.activation_plan = None

    class PreparedTieredRoutedExperts(_FakeOp):
        _is_tiered_routed_experts = True

    class _FakeConcurrent:
        def __init__(self, mlp, *, defer_launch=False, **kw):
            del mlp, kw
            self.launch_order = int(bool(defer_launch))

    rows = 4
    monkeypatch.setattr(moe, "UnquantizedProjection", lambda *a, **k: _FakeOp("router", torch.zeros((rows, 288))))
    monkeypatch.setattr(moe, "PreparedRouter", lambda *a, **k: _FakeOp("route", SimpleNamespace(ids=None, weights=None)))
    monkeypatch.setattr(moe, "PreparedMLP", lambda *a, **k: _FakeMLP("shared", torch.zeros((rows, 4096), dtype=torch.bfloat16)))
    monkeypatch.setattr(moe, "ConcurrentSharedExpert", _FakeConcurrent)

    gate = SimpleNamespace(
        num_group=1, topk_group=1, top_k=8, num_experts=288,
        norm_topk_prob=True, routed_scaling_factor=2.5,
    )
    source = torch.zeros((rows, 4096), dtype=torch.bfloat16)

    # Case A: weights.experts carries _is_offloaded_layer_scales = True.
    monkeypatch.setattr(moe, "PreparedRoutedExperts", lambda *a, **k: _FakeOp("experts", torch.zeros((rows, 4096), dtype=torch.bfloat16)))
    offload_weights = SimpleNamespace(
        router=torch.zeros((288, 4096), dtype=torch.bfloat16),
        correction=torch.zeros(288),
        shared=None,
        experts_a4_prefill=False,
        experts=SimpleNamespace(
            num_experts=288, hidden_size=4096, intermediate_size=1024, _is_offloaded_layer_scales=True
        ),
    )
    sess_a = SimpleNamespace(autotune=True, autotune_effort="default")
    glm_a = moe.PreparedGlmMoe(
        SimpleNamespace(gate=gate, config=SimpleNamespace(swiglu_limit=None)),
        source, offload_weights, moe.MoeScratch.allocate(rows, 2, "cpu"),
        session=sess_a, name="moe_offload", workspace=ScratchArena("cpu", overlap=True),
    )
    assert glm_a.concurrent_shared is not None
    assert has_shared_expert_schedule_targets(sess_a) is False

    # Case B: PreparedRoutedExperts factory returns PreparedTieredRoutedExperts.
    monkeypatch.setattr(
        moe,
        "PreparedRoutedExperts",
        lambda *a, **k: PreparedTieredRoutedExperts("tiered", torch.zeros((rows, 4096), dtype=torch.bfloat16)),
    )
    normal_weights = SimpleNamespace(
        router=torch.zeros((288, 4096), dtype=torch.bfloat16),
        correction=torch.zeros(288),
        shared=None,
        experts_a4_prefill=False,
        experts=SimpleNamespace(num_experts=288, hidden_size=4096, intermediate_size=1024),
    )
    sess_b = SimpleNamespace(autotune=True, autotune_effort="default")
    moe.PreparedGlmMoe(
        SimpleNamespace(gate=gate, config=SimpleNamespace(swiglu_limit=None)),
        source, normal_weights, moe.MoeScratch.allocate(rows, 2, "cpu"),
        session=sess_b, name="moe_tiered", workspace=ScratchArena("cpu", overlap=True),
    )
    assert has_shared_expert_schedule_targets(sess_b) is False


def test_glm53_combine_output_false_eliminates_serial_residual_bias(monkeypatch):
    """Blocker 3: TP2/TP4 combine_output=False must never invoke shared(..., residual=routed) during serial trials."""
    from hyperflare_recipes.recipes.glm53 import moe

    residual_calls: list[bool] = []

    class _FakeOp:
        def __init__(self, name, out):
            self.plan = _FakePlan(name)
            self.out = out

        def __call__(self, *args, **kwargs):
            return self.out

    class _FakeResidualMLP(_FakeOp):
        supports_residual = True

        def __init__(self, name, out):
            super().__init__(name, out)
            self.up_projection = SimpleNamespace(plan=_FakePlan(f"{name}.up"))
            self.down_projection = SimpleNamespace(plan=_FakePlan(f"{name}.down"))
            self.activation_plan = None

        def __call__(self, source, *, residual=None):
            residual_calls.append(residual is not None)
            return self.out if residual is None else torch.add(residual, self.out)

    class _FakeConcurrent:
        def __init__(self, mlp, *, defer_launch=False, **kw):
            del kw
            self.mlp = mlp
            self.launch_order = int(bool(defer_launch))

        def set_schedule(self, schedule: str):
            order = schedule_launch_order(schedule)
            assert order is not None
            self.launch_order = order

        def start(self, source, *, anchors=(), launch_order=None):
            return SimpleNamespace(source=source)

        def finish(self, pending, routed, *, launch_order=None):
            return self.mlp.out

    rows = 4
    routed = torch.full((rows, 4096), 2.0, dtype=torch.bfloat16)
    shared = torch.full((rows, 4096), 3.0, dtype=torch.bfloat16)
    monkeypatch.setattr(moe, "UnquantizedProjection", lambda *a, **k: _FakeOp("router", torch.zeros((rows, 288))))
    monkeypatch.setattr(moe, "PreparedRouter", lambda *a, **k: _FakeOp("route", SimpleNamespace(ids=None, weights=None)))
    monkeypatch.setattr(moe, "PreparedMLP", lambda *a, **k: _FakeResidualMLP("shared", shared))
    monkeypatch.setattr(moe, "PreparedRoutedExperts", lambda *a, **k: _FakeOp("experts", routed))
    monkeypatch.setattr(moe, "ConcurrentSharedExpert", _FakeConcurrent)

    gate = SimpleNamespace(
        num_group=1, topk_group=1, top_k=8, num_experts=288,
        norm_topk_prob=True, routed_scaling_factor=2.5,
    )
    weights = SimpleNamespace(
        router=torch.zeros((288, 4096), dtype=torch.bfloat16),
        correction=torch.zeros(288),
        shared=None,
        experts_a4_prefill=False,
        experts=SimpleNamespace(num_experts=288, hidden_size=4096, intermediate_size=1024),
    )
    source = torch.zeros((rows, 4096), dtype=torch.bfloat16)
    events = _install_fake_race_harness(monkeypatch, winner=SHARED_EXPERT_SCHEDULE_OVERLAP_IMMEDIATE)
    session = SimpleNamespace(autotune=True, autotune_effort="default")

    glm_tp2 = moe.PreparedGlmMoe(
        SimpleNamespace(gate=gate, config=SimpleNamespace(swiglu_limit=None)),
        source, weights, moe.MoeScratch.allocate(rows, 2, "cpu"),
        session=session, name="moe_tp2", workspace=ScratchArena("cpu", overlap=True),
    )
    # Simulate decoder/mtp notifying PreparedGlmMoe that mlp_reduce.fused_addend=True -> combine_output=False.
    glm_tp2.set_schedule_combine_output(session, combine_output=False)

    glm_tp1 = moe.PreparedGlmMoe(
        SimpleNamespace(gate=gate, config=SimpleNamespace(swiglu_limit=None)),
        source, weights, moe.MoeScratch.allocate(rows, 2, "cpu"),
        session=session, name="moe_tp1", workspace=ScratchArena("cpu", overlap=True),
        combine_output=True,
    )
    report = tune_shared_expert_schedules(session)
    # combine_output=False and combine_output=True must NOT coalesce into the same race.
    assert len(report) == 2
    assert len(events["race_calls"]) == 2
    assert report[0]["geometry"]["routed_signature"]["combine_output"] is False
    assert report[1]["geometry"]["routed_signature"]["combine_output"] is True

    # Re-run the combine_output=False trial directly and verify residual=routed is NEVER passed on serial.
    residual_calls.clear()
    trial = glm_tp2._build_schedule_trial()
    trial.produce_inputs[0]()
    trial.build_candidate_forward(SHARED_EXPERT_SCHEDULE_SERIAL)()
    assert residual_calls == [False]
    assert torch.equal(trial.output_tensor, torch.stack((routed, shared)))

    # By contrast, combine_output=True DOES use residual=routed on serial when supports_residual=True.
    residual_calls.clear()
    trial_tp1 = glm_tp1._build_schedule_trial()
    trial_tp1.produce_inputs[0]()
    trial_tp1.build_candidate_forward(SHARED_EXPERT_SCHEDULE_SERIAL)()
    assert residual_calls == [True]
    assert torch.equal(trial_tp1.output_tensor, routed + shared)


def test_heterogeneous_layers_and_child_plan_differences_never_coalesce(monkeypatch):
    """Blocker 1: different moe_intermediate_size, weight formats, or child plan identities race separately."""
    from hyperflare_recipes.recipes.nemotron_h import moe

    class _FakeOp:
        def __init__(self, name, out, impl="k0"):
            self.plan = _FakePlan(name)
            self.plan.selection = SimpleNamespace(
                query=FrozenMapping({"name": name}),
                config=FrozenMapping({"impl": impl}),
            )
            self.out = out

        def __call__(self, *args, **kwargs):
            return self.out

    class _FakeMLP(_FakeOp):
        def __init__(self, name, out, impl="k0"):
            super().__init__(name, out, impl=impl)
            self.up_projection = SimpleNamespace(plan=_FakePlan(f"{name}.up"))
            self.down_projection = SimpleNamespace(plan=_FakePlan(f"{name}.down"))
            self.activation_plan = None

    class _FakeConcurrent:
        def __init__(self, mlp, *, defer_launch=False, **kw):
            del kw
            self.mlp = mlp
            self.launch_order = int(bool(defer_launch))

        def set_schedule(self, schedule: str):
            self.launch_order = schedule_launch_order(schedule)

        def start(self, source, *, anchors=(), launch_order=None):
            return SimpleNamespace(source=source)

        def finish(self, pending, routed, *, launch_order=None):
            return self.mlp.out

    tokens, hidden, latent = 4, 128, 64
    routed = torch.full((tokens, hidden), 2.0, dtype=torch.bfloat16)
    shared = torch.full((tokens, hidden), 3.0, dtype=torch.bfloat16)
    monkeypatch.setattr(moe, "UnquantizedProjection", lambda *a, **k: _FakeOp("router", torch.zeros((tokens, 16))))
    monkeypatch.setattr(moe, "PreparedRouter", lambda *a, **k: _FakeOp("route", SimpleNamespace(ids=None, weights=None)))
    monkeypatch.setattr(
        moe,
        "prepare_projection",
        lambda src, w, out, *, name, **k: _FakeOp(
            "down" if name.endswith(".latent_down") else "up",
            torch.zeros((tokens, latent), dtype=torch.bfloat16) if name.endswith(".latent_down") else routed,
        ),
    )
    monkeypatch.setattr(moe, "PreparedUngatedMLP", lambda *a, **k: _FakeMLP("shared", shared))
    monkeypatch.setattr(moe, "ConcurrentSharedExpert", _FakeConcurrent)

    impl_iter = iter(["k_a", "k_a", "k_b"])
    monkeypatch.setattr(
        moe,
        "PreparedRoutedExperts",
        lambda *a, **k: _FakeOp("experts", torch.zeros((tokens, latent), dtype=torch.bfloat16), impl=next(impl_iter)),
    )

    def _make(inter_size: int, shared_codec: str | None, session):
        config = SimpleNamespace(
            hidden=hidden,
            text={"routed_scaling_factor": 1.0, "moe_latent_size": latent},
            block_config=lambda idx: {
                "n_routed_experts": 16,
                "num_experts_per_tok": 4,
                "moe_intermediate_size": inter_size,
            },
            local_shared_intermediate=lambda shard: 64,
        )
        experts_plan = SimpleNamespace(
            activation=SimpleNamespace(a16_max_tokens=0, mode=SimpleNamespace(value="a16")),
            source=SimpleNamespace(format=SimpleNamespace(value="nvfp4")),
            geometry=SimpleNamespace(num_experts=16, hidden_size=latent, intermediate_size=inter_size),
        )
        shared_up = (
            torch.zeros((64, hidden), dtype=torch.bfloat16)
            if shared_codec is None
            else SimpleNamespace(codec=shared_codec, group_size=128)
        )
        weights = {
            "router": torch.zeros((16, hidden), dtype=torch.bfloat16),
            "correction": torch.zeros(16, dtype=torch.float32),
            "latent_down": torch.zeros((latent, hidden), dtype=torch.bfloat16),
            "latent_up": torch.zeros((hidden, latent), dtype=torch.bfloat16),
            "experts": SimpleNamespace(plan=experts_plan),
            "shared_up": shared_up,
            "shared_down": torch.zeros((hidden, 64), dtype=torch.bfloat16),
        }
        return moe.PreparedLatentMoE(
            weights,
            torch.zeros((tokens, hidden), dtype=torch.bfloat16),
            config,
            1,
            session=session,
            name="nh",
            workspace=ScratchArena("cpu", overlap=True),
        )

    events = _install_fake_race_harness(
        monkeypatch,
        winner={
            0: SHARED_EXPERT_SCHEDULE_OVERLAP_IMMEDIATE,
            1: SHARED_EXPERT_SCHEDULE_OVERLAP_DEFERRED,
            2: SHARED_EXPERT_SCHEDULE_SERIAL,
        },
    )
    session = SimpleNamespace(autotune=True, autotune_effort="default")
    # Layer A: inter=256, impl=k_a
    layer_a = _make(256, None, session)
    # Layer B: inter=512 (heterogeneous moe_intermediate_size), impl=k_a
    layer_b = _make(512, None, session)
    # Layer C: same static key as Layer A (inter=256), but DIFFERENT materialized child plan (impl=k_b)!
    layer_c = _make(256, None, session)

    report = tune_shared_expert_schedules(session)
    assert len(report) == 3
    assert len(events["race_calls"]) == 3
    assert layer_a.shared_expert_schedule == SHARED_EXPERT_SCHEDULE_OVERLAP_IMMEDIATE
    assert layer_b.shared_expert_schedule == SHARED_EXPERT_SCHEDULE_OVERLAP_DEFERRED
    assert layer_c.shared_expert_schedule == SHARED_EXPERT_SCHEDULE_SERIAL
    assert layer_c.concurrent_shared is None


def test_registry_tune_passes_same_single_rank_coordinator_to_session_and_race(monkeypatch):
    """Registry tune() must pass the same coordinator instance/barrier to composition_race_session and race_compositions."""
    from contextlib import contextmanager
    import hyperflare_recipes.components.expert_overlap as eo

    seen = {}

    @contextmanager
    def _fake_race_session(session, *, coordinator, cache_policy):
        seen["session_coordinator"] = coordinator
        yield SimpleNamespace(collective_barrier=coordinator.barrier, cache_policy=cache_policy)

    def _fake_race(candidates, *, coordinator, race_session, **kwargs):
        seen["race_coordinator"] = coordinator
        assert race_session.collective_barrier == coordinator.barrier
        return {
            "implementation": "serial",
            "source": "benchmarked",
            "cache_hits": 0,
            "benchmarked_candidates": len(candidates),
            "rejected_candidates": 0,
            "coverage": {},
        }

    class _FakeCompiled:
        def __init__(self, name):
            self.name = name

        def __call__(self):
            out.zero_()

        def retire_after_capture(self):
            pass

    def _fake_capture(forwards, signatures, **kwargs):
        del signatures
        seen["capture_coordinator"] = kwargs.get("coordinator")
        graphs = {name: SimpleNamespace(replay=lambda: out.zero_(), reset=lambda: None) for name in forwards}
        compiled = {name: _FakeCompiled(name) for name in forwards}
        return graphs, compiled

    monkeypatch.setattr(eo, "composition_race_session", _fake_race_session)
    monkeypatch.setattr(eo, "race_compositions", _fake_race)
    monkeypatch.setattr(eo, "capture_forwards", _fake_capture)

    session = SimpleNamespace(autotune=True, autotune_effort="default", _tuning_finalizers=[])
    out = torch.zeros(2, 16)
    applied = []
    key = eo.SharedExpertScheduleKey(
        hidden=16, sh_intermediate=32, routed_signature="coord-test", rows=2, active_sms=48
    )

    def _make_trial():
        return eo.SharedExpertScheduleTrial(
            build_candidate_forward=lambda schedule: (lambda: out.zero_()),
            plans=(("p", SimpleNamespace(plan_id="id0")),),
            output_tensor=out,
            produce_inputs=(lambda: None,),
        )

    eo.register_shared_expert_schedule_target(
        session,
        key=key,
        default_schedule="serial",
        apply_schedule=applied.append,
        make_trial=_make_trial,
    )
    report = eo.tune_shared_expert_schedules(session)
    assert len(report) == 1
    assert applied == ["serial"]
    assert seen["session_coordinator"] is seen["race_coordinator"]
    assert seen["capture_coordinator"] is None


def test_measured_repeatability_validation_tolerates_atomic_jitter_but_rejects_drift(monkeypatch):
    """Measured repeatability allows atomicAdd jitter matching serial self-variance while rejecting systematic drift."""
    from contextlib import contextmanager
    import hyperflare_recipes.components.expert_overlap as eo

    out = torch.zeros((4, 64), dtype=torch.float32)
    base = torch.ones((4, 64), dtype=torch.float32) * 2.0
    serial_calls = [0]

    class _FakeCompiled:
        def __init__(self, schedule):
            self.schedule = schedule

        def __call__(self):
            out.copy_(base)
            if self.schedule == "serial":
                # Simulate 1-element non-deterministic atomicAdd jitter of 0.04.
                serial_calls[0] += 1
                if serial_calls[0] == 2:
                    out[0, 0] += 0.04
            elif self.schedule == "overlap_immediate":
                # Same scale jitter on one element -> must pass.
                out[0, 1] += 0.04
            elif self.schedule == "overlap_deferred":
                # Systematic drift of +0.07 across all elements -> passes elementwise 2*0.04=0.08,
                # MUST FAIL relative L2 repeatability bound!
                out.add_(0.07)

        def retire_after_capture(self):
            pass

    @contextmanager
    def _fake_race_session(session, *, coordinator, cache_policy):
        yield SimpleNamespace(collective_barrier=coordinator.barrier, cache_policy=cache_policy)

    def _fake_capture(forwards, signatures, **kwargs):
        del signatures, kwargs
        graphs = {name: SimpleNamespace(reset=lambda: None) for name in forwards}
        compiled = {}
        for name in forwards:
            for sched in ("serial", "overlap_immediate", "overlap_deferred"):
                if f"-{sched}-" in name:
                    compiled[name] = _FakeCompiled(sched)
                    break
        return graphs, compiled

    verdicts = {}

    def _fake_race(candidates, **kwargs):
        del kwargs
        for name, comp in candidates.items():
            comp.call.produce()
            comp.call.reset()
            comp.call.run()
            try:
                comp.call.validate()
                verdicts[name] = "ok"
            except AssertionError as exc:
                verdicts[name] = str(exc)
        return {
            "implementation": "overlap_immediate",
            "source": "benchmarked",
            "cache_hits": 0,
            "benchmarked_candidates": len(candidates),
            "rejected_candidates": 1,
            "coverage": {},
        }

    monkeypatch.setattr(eo, "composition_race_session", _fake_race_session)
    monkeypatch.setattr(eo, "capture_forwards", _fake_capture)
    monkeypatch.setattr(eo, "race_compositions", _fake_race)

    session = SimpleNamespace(autotune=True, autotune_effort="default")
    key = eo.SharedExpertScheduleKey(
        hidden=64, sh_intermediate=128, routed_signature="rep-test", rows=4, active_sms=48
    )
    res = eo.select_shared_expert_schedule(
        key=key,
        default_schedule="serial",
        session=session,
        build_candidate_forward=lambda s: (lambda: None),
        plans=(("p", SimpleNamespace(plan_id="id0")),),
        output_tensor=out,
        produce_inputs=(lambda: None,),
    )
    assert res["implementation"] == "overlap_immediate"
    assert verdicts["serial"] == "ok"
    assert verdicts["overlap_immediate"] == "ok"
    assert "rel_l2" in verdicts["overlap_deferred"]


def test_registry_tune_batches_capture_forwards_outside_race_session_and_clocks(monkeypatch):
    """SharedExpertScheduleTuning.tune() must batch capture_forwards once across groups before entering clocks/race_session."""
    from contextlib import contextmanager
    import hyperflare_recipes.components.expert_overlap as eo

    events: list[str] = []
    capture_calls: list[list[str]] = []
    seen_workloads: list[dict[str, object]] = []

    class _FakeCompiled:
        def __init__(self, out_t):
            self.out_t = out_t
            self.retired = False

        def __call__(self):
            self.out_t.zero_()

        def retire_after_capture(self):
            self.retired = True

    @contextmanager
    def _fake_clocks():
        events.append("enter_clocks")
        try:
            yield
        finally:
            events.append("exit_clocks")

    @contextmanager
    def _fake_race_session(session, *, coordinator, cache_policy):
        events.append("enter_race_session")
        try:
            yield SimpleNamespace(collective_barrier=coordinator.barrier, cache_policy=cache_policy)
        finally:
            events.append("exit_race_session")

    out_by_prefix: dict[str, torch.Tensor] = {}

    def _fake_capture(forwards, signatures, **kwargs):
        del signatures, kwargs
        events.append("capture_forwards")
        capture_calls.append(sorted(forwards.keys()))
        graphs = {name: SimpleNamespace(reset=lambda: None) for name in forwards}
        compiled = {}
        for name in forwards:
            out_t = out_by_prefix["rows2"] if "-2-" in name else out_by_prefix["rows8"]
            compiled[name] = _FakeCompiled(out_t)
        return graphs, compiled

    def _fake_race(candidates, *, workload, **kwargs):
        del kwargs
        events.append("race_compositions")
        seen_workloads.append(dict(workload))
        return {
            "implementation": "serial",
            "source": "benchmarked",
            "cache_hits": 0,
            "benchmarked_candidates": len(candidates),
            "rejected_candidates": 0,
            "coverage": {},
        }

    monkeypatch.setattr(eo, "composition_race_session", _fake_race_session)
    monkeypatch.setattr(eo, "capture_forwards", _fake_capture)
    monkeypatch.setattr(eo, "race_compositions", _fake_race)

    session = SimpleNamespace(autotune=True, autotune_effort="default", _tuning_clocks=_fake_clocks)
    out2 = torch.zeros(2, 16)
    out8 = torch.zeros(8, 16)
    out_by_prefix["rows2"] = out2
    out_by_prefix["rows8"] = out8
    applied: list[tuple[int, str]] = []

    for rows, out_t in ((2, out2), (8, out8)):
        key = eo.SharedExpertScheduleKey(
            hidden=16, sh_intermediate=32, routed_signature="batch-test", rows=rows, active_sms=48
        )
        eo.register_shared_expert_schedule_target(
            session,
            key=key,
            default_schedule="serial",
            apply_schedule=lambda sched, r=rows: applied.append((r, sched)),
            make_trial=lambda o=out_t: eo.SharedExpertScheduleTrial(
                build_candidate_forward=lambda s: (lambda: o.zero_()),
                plans=(("p", SimpleNamespace(plan_id="id0")),),
                output_tensor=o,
                produce_inputs=(lambda: None,),
            ),
        )

    report = eo.tune_shared_expert_schedules(session)
    assert len(report) == 2
    assert len(capture_calls) == 1
    assert len(capture_calls[0]) == 6
    assert events == [
        "capture_forwards",
        "enter_clocks",
        "enter_race_session",
        "race_compositions",
        "race_compositions",
        "exit_race_session",
        "exit_clocks",
    ]
    assert all(
        wl["candidates"] == ["serial", "overlap_immediate", "overlap_deferred"]
        for wl in seen_workloads
    )
    assert applied == [(2, "serial"), (8, "serial")]


def test_nemotron_h_standalone_num_valid_tokens_none_and_serial_releases_overlap_owner(monkeypatch):
    """PreparedLatentMoE(num_valid_tokens=None) must omit num_valid_tokens in trial forward, and serial must release _overlap_owner."""
    import hyperflare_recipes.recipes.nemotron_h.moe as nh_moe

    router_calls: list[dict[str, object]] = []

    class _FakePlan:
        def __init__(self, pid):
            self.plan_id = pid

    class _FakeOp:
        def __init__(self, out):
            self.out = out
            self.plan = _FakePlan("p")

        def functional(self, *, session):
            return self

        def __call__(self, *args, **kwargs):
            return self.out

    class _FakeRouter:
        def __init__(self):
            self.plan = _FakePlan("r")

        def functional(self, *, session):
            return self

        def __call__(self, logits, **kwargs):
            router_calls.append(dict(kwargs))
            if kwargs.get("num_valid_tokens") is not None:
                raise ValueError("router was prepared without num_valid_tokens")
            return SimpleNamespace(ids=None, weights=None)

    class _FakeMLP(_FakeOp):
        def __init__(self, out):
            super().__init__(out)
            self.up_projection = SimpleNamespace(plan=_FakePlan("up"))
            self.down_projection = SimpleNamespace(plan=_FakePlan("down"))
            self.activation_plan = None

    class _FakeConcurrent:
        def __init__(self, mlp, **kw):
            del kw
            self.mlp = mlp

        def functional(self, *, session):
            return self

        def set_schedule(self, schedule):
            self.schedule = schedule

        def start(self, source, *, launch_order=None):
            return SimpleNamespace(source=source)

        def finish(self, pending, routed, *, launch_order=None):
            return self.mlp.out

    tokens, hidden, latent = 4, 128, 64
    monkeypatch.setattr(nh_moe, "UnquantizedProjection", lambda *a, **k: _FakeOp(torch.zeros((tokens, 16))))
    monkeypatch.setattr(nh_moe, "PreparedRouter", lambda *a, **k: _FakeRouter())
    monkeypatch.setattr(nh_moe, "prepare_projection", lambda *a, **k: _FakeOp(torch.zeros((tokens, hidden), dtype=torch.bfloat16)))
    monkeypatch.setattr(nh_moe, "PreparedRoutedExperts", lambda *a, **k: _FakeOp(torch.zeros((tokens, latent), dtype=torch.bfloat16)))
    monkeypatch.setattr(nh_moe, "PreparedUngatedMLP", lambda *a, **k: _FakeMLP(torch.zeros((tokens, hidden), dtype=torch.bfloat16)))
    monkeypatch.setattr(nh_moe, "ConcurrentSharedExpert", _FakeConcurrent)

    config = SimpleNamespace(
        hidden=hidden,
        text={"routed_scaling_factor": 1.0, "moe_latent_size": latent},
        block_config=lambda idx: {"n_routed_experts": 16, "num_experts_per_tok": 4, "moe_intermediate_size": 64},
        local_shared_intermediate=lambda shard: 64,
    )
    weights = {
        "router": torch.zeros((16, hidden), dtype=torch.bfloat16),
        "correction": torch.zeros(16, dtype=torch.float32),
        "latent_down": torch.zeros((latent, hidden), dtype=torch.bfloat16),
        "latent_up": torch.zeros((hidden, latent), dtype=torch.bfloat16),
        "experts": SimpleNamespace(
            plan=SimpleNamespace(
                source=SimpleNamespace(format=SimpleNamespace(value="fp4_e8m0_k32")),
                activation=SimpleNamespace(a16_max_tokens=0, mode=SimpleNamespace(value="a16")),
            )
        ),
        "shared_up": torch.zeros((64, hidden), dtype=torch.bfloat16),
        "shared_down": torch.zeros((hidden, 64), dtype=torch.bfloat16),
    }
    session = SimpleNamespace(autotune=True, autotune_effort="default")
    workspace = ScratchArena("cpu", overlap=True)
    moe = nh_moe.PreparedLatentMoE(
        weights,
        torch.zeros((tokens, hidden), dtype=torch.bfloat16),
        config,
        0,
        session=session,
        name="nh_standalone",
        workspace=workspace,
        num_valid_tokens=None,
    )
    assert moe._has_num_valid_tokens is False
    trial = moe._build_schedule_trial()
    fwd = trial.build_candidate_forward("serial")
    fwd()
    assert router_calls == [{}]
    assert moe._overlap_owner is not None
    moe.apply_shared_expert_schedule("serial")
    assert moe.concurrent_shared is None
    assert moe._overlap_owner is None


def test_repeatability_hard_ceilings_fail_closed_on_outlier_and_clamp_candidate_l2():
    """Blocker 1: reference outlier / 5% L2 jitter fail closed, and candidate max_l2 stays hard-capped at 0.02."""
    import hyperflare_recipes.components.expert_overlap as eo

    base = torch.ones((4, 64), dtype=torch.float32) * 2.0

    # 1. Single-element reference outlier (+0.5 on base=2.0 -> ref_l2 ~ 0.0156 < 0.02, but ref_max=0.5 > 0.04) MUST fail closed.
    outlier = base.clone()
    outlier[0, 0] += 0.5
    with pytest.raises(AssertionError, match="max_abs"):
        eo.measure_reference_repeatability(
            [base, outlier, base.clone()],
            reference_schedule="serial",
            rtol=2e-2,
            atol=2e-2,
        )

    # 2. 5% reference L2 jitter MUST fail closed against the 2% hard ceiling.
    noisy_5pct = base * 1.05
    with pytest.raises(AssertionError, match="rel_l2"):
        eo.measure_reference_repeatability(
            [base, noisy_5pct, base.clone()],
            reference_schedule="serial",
            rtol=2e-2,
            atol=2e-2,
        )

    # 3. Valid 1.5% reference L2 jitter (3 * 0.015 = 0.045 would exceed 0.02 if uncapped) MUST clamp candidate max_l2 to 0.02.
    jitter_15 = base * 1.015
    ref_stats = eo.measure_reference_repeatability(
        [base, jitter_15, base.clone()],
        reference_schedule="serial",
        rtol=2e-2,
        atol=2e-2,
    )
    cand_within = base * 1.018
    eo.validate_schedule_output_close(cand_within, ref_stats, rtol=2e-2, atol=2e-2)
    cand_over_cap = base * 1.028
    with pytest.raises(AssertionError, match="0.020000"):
        eo.validate_schedule_output_close(cand_over_cap, ref_stats, rtol=2e-2, atol=2e-2)


def test_reference_repeatability_does_not_depend_on_which_sample_came_first():
    """BF16 atomic-add noise is measured from the median, and one bad sample still fails in full."""
    from itertools import permutations

    def measure(samples):
        return expert_overlap.measure_reference_repeatability(
            samples, reference_schedule="serial", rtol=2e-2, atol=2e-2,
        )

    base = torch.ones((4, 64), dtype=torch.bfloat16)
    middle, high = base.clone(), base.clone()
    middle[1, 3] += 3 / 128
    high[1, 3] += 6 / 128

    # Three rounding outcomes, six BF16 steps apart end to end: 0.046875 is over the 0.04 cap.
    for samples in permutations((base, middle, high)):
        reference, max_jitter, _, _ = measure(samples)
        assert torch.equal(reference, middle)
        assert max_jitter == 3 / 128

    # The same distance in one sample, with the other two in agreement, is a fault wherever it lands.
    for samples in permutations((base, base.clone(), high)):
        with pytest.raises(AssertionError, match="max_abs=0.046875 exceeds hard cap 0.040000"):
            measure(samples)

    with pytest.raises(ValueError, match="exactly three samples, got 2"):
        measure((base, middle))


def test_schedule_plans_include_experts_scale_plan_and_projection_quantizer_plans(monkeypatch):
    """Should Fix 1 & Simplify 2: _schedule_plans collects scale_plan & quantizer_plan, uses bound method, clears _schedule_handle."""
    import hyperflare_recipes.components.expert_overlap as eo
    from hyperflare_recipes.recipes.glm53 import moe as glm_moe
    from hyperflare_recipes.recipes.nemotron_h import moe as nh_moe

    class _FakeProj:
        def __init__(self, pid, qpid=None, act_pid=None):
            self.plan = _FakePlan(pid)
            self.quantizer_plan = None if qpid is None else _FakePlan(qpid)
            self.act_plan = None if act_pid is None else _FakePlan(act_pid)

        def __call__(self, *a, **k):
            return torch.zeros((4, 16), dtype=torch.bfloat16)

    class _FakeExperts:
        def __init__(self, pid, spid=None):
            self.plan = _FakePlan(pid)
            self.scale_plan = None if spid is None else _FakePlan(spid)

    class _FakeShared:
        def __init__(self, up_q=None, down_q=None):
            self.up_projection = _FakeProj("sh_up", qpid=up_q)
            self.down_projection = _FakeProj("sh_down", qpid=down_q, act_pid="sh_act_q")
            self.activation_plan = _FakePlan("sh_act")

    plans_a = eo.collect_shared_expert_schedule_plans(
        router_projection=_FakeProj("rproj", qpid="rq0"),
        router_role="routing",
        router=SimpleNamespace(plan=_FakePlan("route")),
        experts=_FakeExperts("exp", spid="scale_a"),
        shared=_FakeShared(up_q="up_q_a", down_q="down_q_a"),
        extra_projections=(("down", _FakeProj("lat_down", qpid="ld_q_a")), ("up", _FakeProj("lat_up", qpid="lu_q_a"))),
    )
    roles_a = {role for role, _ in plans_a}
    assert {
        "router_projection",
        "router_projection_quantizer",
        "routing",
        "experts",
        "experts_scale",
        "down",
        "down_quantizer",
        "up",
        "up_quantizer",
        "shared_up",
        "shared_up_quantizer",
        "shared_down",
        "shared_down_quantizer",
        "shared_act",
        "shared_act_quant",
    } <= roles_a

    # Changing experts.scale_plan or a projection's quantizer_plan MUST change child_plans_digest.
    plans_diff_scale = eo.collect_shared_expert_schedule_plans(
        router_projection=_FakeProj("rproj", qpid="rq0"),
        router_role="routing",
        router=SimpleNamespace(plan=_FakePlan("route")),
        experts=_FakeExperts("exp", spid="scale_b"),
        shared=_FakeShared(up_q="up_q_a", down_q="down_q_a"),
        extra_projections=(("down", _FakeProj("lat_down", qpid="ld_q_a")), ("up", _FakeProj("lat_up", qpid="lu_q_a"))),
    )
    plans_diff_quant = eo.collect_shared_expert_schedule_plans(
        router_projection=_FakeProj("rproj", qpid="rq0"),
        router_role="routing",
        router=SimpleNamespace(plan=_FakePlan("route")),
        experts=_FakeExperts("exp", spid="scale_a"),
        shared=_FakeShared(up_q="up_q_b", down_q="down_q_a"),
        extra_projections=(("down", _FakeProj("lat_down", qpid="ld_q_a")), ("up", _FakeProj("lat_up", qpid="lu_q_a"))),
    )
    d_a = eo.child_plans_digest(plans_a)
    assert d_a != eo.child_plans_digest(plans_diff_scale)
    assert d_a != eo.child_plans_digest(plans_diff_quant)

    # Verify PreparedGlmMoe and PreparedLatentMoE both expose bound _schedule_plan_digest (no lambda cycle)
    # and bind_shared_expert_schedule clears _schedule_handle on bind.
    assert hasattr(glm_moe.PreparedGlmMoe, "_schedule_plan_digest")
    assert hasattr(nh_moe.PreparedLatentMoE, "_schedule_plan_digest")
    holder = SimpleNamespace(
        _overlap_owner=SimpleNamespace(set_schedule=lambda s: None),
        concurrent_shared=None,
        shared_expert_schedule="serial",
        _schedule_handle=object(),
    )
    eo.bind_shared_expert_schedule(holder, "overlap_immediate")
    assert holder._schedule_handle is None


def test_to_geometry_value_preserves_duplicate_pair_keys():
    """Nit 1: _to_geometry_value must not silently drop duplicate first keys when converting tuples."""
    import hyperflare_recipes.components.expert_overlap as eo

    unique_pairs = (("a", 1), ("b", 2))
    assert eo._to_geometry_value(unique_pairs) == {"a": 1, "b": 2}
    dup_pairs = (("a", 1), ("a", 2))
    assert eo._to_geometry_value(dup_pairs) == (("a", 1), ("a", 2))


def test_session_cache_key_respects_candidates_params_and_plans(monkeypatch):
    """Round-3 Should Fix 1: narrowed candidates or changed cache_policy/numerics/rtol/atol/plans must miss session cache."""
    import hyperflare_recipes.components.expert_overlap as eo

    key = eo.SharedExpertScheduleKey(
        hidden=16, sh_intermediate=32, routed_signature="cache-param-test", rows=4, active_sms=48
    )
    out = torch.zeros((4, 16), dtype=torch.bfloat16)
    plans_a = (("p", _FakePlan("plan_a")),)
    plans_b = (("p", _FakePlan("plan_b")),)
    events = _install_fake_race_harness(
        monkeypatch,
        winner={
            0: SHARED_EXPERT_SCHEDULE_SERIAL,
            1: SHARED_EXPERT_SCHEDULE_OVERLAP_IMMEDIATE,
            2: SHARED_EXPERT_SCHEDULE_OVERLAP_DEFERRED,
            3: SHARED_EXPERT_SCHEDULE_SERIAL,
            4: SHARED_EXPERT_SCHEDULE_OVERLAP_IMMEDIATE,
            5: SHARED_EXPERT_SCHEDULE_OVERLAP_DEFERRED,
            6: SHARED_EXPERT_SCHEDULE_SERIAL,
        },
    )
    session = SimpleNamespace(autotune=True, autotune_effort="default")

    def _run(**overrides):
        kwargs = dict(
            key=key,
            default_schedule=SHARED_EXPERT_SCHEDULE_OVERLAP_IMMEDIATE,
            session=session,
            build_candidate_forward=lambda s: (lambda: out.fill_(1.0)),
            plans=plans_a,
            output_tensor=out,
            produce_inputs=(lambda: None,),
        )
        kwargs.update(overrides)
        return select_shared_expert_schedule(**kwargs)

    # 1. Full candidate set caches "serial".
    r1 = _run()
    assert r1["implementation"] == SHARED_EXPERT_SCHEDULE_SERIAL
    assert r1["session_cache_hit"] is False

    # 2. Narrowed candidates excluding "serial" MUST miss cache and NEVER return "serial".
    r2 = _run(
        candidates=(
            SHARED_EXPERT_SCHEDULE_OVERLAP_IMMEDIATE,
            SHARED_EXPERT_SCHEDULE_OVERLAP_DEFERRED,
        )
    )
    assert r2["session_cache_hit"] is False
    assert r2["implementation"] == SHARED_EXPERT_SCHEDULE_OVERLAP_IMMEDIATE

    # 3. Changing cache_policy, numerics, rtol, atol, or plans MUST each miss session cache.
    for diff_kwargs in (
        {"cache_policy": "warm"},
        {"numerics": "custom-numerics-v2"},
        {"rtol": 1e-2},
        {"atol": 1e-2},
        {"plans": plans_b},
    ):
        res = _run(**diff_kwargs)
        assert res["session_cache_hit"] is False, f"expected cache miss for {diff_kwargs}"

    assert len(events["race_calls"]) == 7

    # 4. Repeating the exact first call hits the session cache.
    r_hit = _run(build_candidate_forward=lambda s: (_ for _ in ()).throw(AssertionError("hit expected")))
    assert r_hit["session_cache_hit"] is True
    assert r_hit["implementation"] == SHARED_EXPERT_SCHEDULE_SERIAL


def test_registry_geometry_is_catalog_independent_and_aggregates_resident_bytes(monkeypatch):
    """Geometry stays pure across single vs multi-cohort tune(), cohorts separate by group_index + compilation_variant, and resident_bytes aggregates per device."""
    import hyperflare_recipes.components.expert_overlap as eo

    static_key = eo.SharedExpertScheduleKey(
        hidden=16, sh_intermediate=32, routed_signature="catalog-indep", rows=4, active_sms=48
    )
    plan_a = (("p", _FakePlan("plan_a")),)
    plan_b = (("p", _FakePlan("plan_b")),)
    digest_a = eo.child_plans_digest(plan_a)
    digest_b = eo.child_plans_digest(plan_b)
    assert digest_a != digest_b

    # Pass 1: single cohort (plan_a only).
    events_single = _install_fake_race_harness(monkeypatch, winner=SHARED_EXPERT_SCHEDULE_SERIAL)
    sess1 = SimpleNamespace(autotune=True, autotune_effort="default")
    out1 = torch.zeros((4, 16), dtype=torch.bfloat16)
    eo.register_shared_expert_schedule_target(
        sess1,
        key=static_key,
        default_schedule=SHARED_EXPERT_SCHEDULE_SERIAL,
        apply_schedule=lambda s: None,
        make_trial=lambda: eo.SharedExpertScheduleTrial(
            build_candidate_forward=lambda s: (lambda: out1.fill_(1.0)),
            plans=plan_a,
            output_tensor=out1,
            produce_inputs=(lambda: None,),
            resident_bytes=1024,
        ),
        plan_signature=lambda: digest_a,
    )
    rep1 = eo.tune_shared_expert_schedules(sess1)
    assert len(rep1) == 1
    geom_single = events_single["race_calls"][0][1]["geometry"]
    names_single = set(events_single["capture_calls"][0][0])
    assert "child_plans_digest" not in geom_single["routed_signature"]

    # Pass 2: two cohorts sharing static_key (plan_a and plan_b) in one tune() pass.
    events_multi = _install_fake_race_harness(
        monkeypatch,
        winner={0: SHARED_EXPERT_SCHEDULE_SERIAL, 1: SHARED_EXPERT_SCHEDULE_OVERLAP_IMMEDIATE},
    )
    sess2 = SimpleNamespace(autotune=True, autotune_effort="default")
    out2a = torch.zeros((4, 16), dtype=torch.bfloat16)
    out2b = torch.zeros((4, 16), dtype=torch.bfloat16)
    applied_a, applied_b = [], []
    eo.register_shared_expert_schedule_target(
        sess2,
        key=static_key,
        default_schedule=SHARED_EXPERT_SCHEDULE_SERIAL,
        apply_schedule=applied_a.append,
        make_trial=lambda: eo.SharedExpertScheduleTrial(
            build_candidate_forward=lambda s: (lambda: out2a.fill_(1.0)),
            plans=plan_a,
            output_tensor=out2a,
            produce_inputs=(lambda: None,),
            resident_bytes=1024,
        ),
        plan_signature=lambda: digest_a,
    )
    eo.register_shared_expert_schedule_target(
        sess2,
        key=static_key,
        default_schedule=SHARED_EXPERT_SCHEDULE_SERIAL,
        apply_schedule=applied_b.append,
        make_trial=lambda: eo.SharedExpertScheduleTrial(
            build_candidate_forward=lambda s: (lambda: out2b.fill_(1.0)),
            plans=plan_b,
            output_tensor=out2b,
            produce_inputs=(lambda: None,),
            resident_bytes=2048,
        ),
        plan_signature=lambda: digest_b,
    )
    rep2 = eo.tune_shared_expert_schedules(sess2)
    assert len(rep2) == 2
    assert applied_a == [SHARED_EXPERT_SCHEDULE_SERIAL]
    assert applied_b == [SHARED_EXPERT_SCHEDULE_OVERLAP_IMMEDIATE]
    # Geometry is identical and catalog-independent across single-cohort and multi-cohort runs!
    assert events_multi["race_calls"][0][1]["geometry"] == geom_single
    assert events_multi["race_calls"][1][1]["geometry"] == geom_single
    # ForwardCache names for cohort 0 match Pass 1 exactly, and cohort 1 gets 3 distinct group_index names (6 total).
    names_multi = set(events_multi["capture_calls"][0][0])
    assert len(names_multi) == 6
    assert names_single.issubset(names_multi)
    # Aggregate per-device resident_bytes (1024 + 2048 = 3072) reported to race_compositions.
    assert events_multi["race_calls"][0][1]["resident_bytes"] == 3072
    assert events_multi["race_calls"][1][1]["resident_bytes"] == 3072

    # Pass 3 in sess2: registering plan_a again hits sess2's session cache with ZERO new races.
    applied_a2 = []
    eo.register_shared_expert_schedule_target(
        sess2,
        key=static_key,
        default_schedule=SHARED_EXPERT_SCHEDULE_SERIAL,
        apply_schedule=applied_a2.append,
        make_trial=lambda: eo.SharedExpertScheduleTrial(
            build_candidate_forward=lambda s: (_ for _ in ()).throw(AssertionError("hit expected")),
            plans=plan_a,
            output_tensor=out2a,
            produce_inputs=(lambda: None,),
            resident_bytes=1024,
        ),
        plan_signature=lambda: digest_a,
    )
    rep3 = eo.tune_shared_expert_schedules(sess2)
    assert rep3[0]["session_cache_hit"] is True
    assert applied_a2 == [SHARED_EXPERT_SCHEDULE_SERIAL]
    assert len(events_multi["race_calls"]) == 2


def test_collect_shared_expert_schedule_plans_dedups_aliased_act_plan():
    """Round-3 Nit 2: when down_projection.quantizer_plan is down_projection.act_plan, do not append duplicate entry."""
    import hyperflare_recipes.components.expert_overlap as eo

    shared_act_q = _FakePlan("fused_act_down_q")
    down_proj = SimpleNamespace(
        plan=_FakePlan("down"),
        quantizer_plan=shared_act_q,
        act_plan=shared_act_q,
    )
    shared = SimpleNamespace(
        up_projection=SimpleNamespace(plan=_FakePlan("up")),
        down_projection=down_proj,
        activation_plan=None,
    )
    plans = eo.collect_shared_expert_schedule_plans(
        router_projection=SimpleNamespace(plan=_FakePlan("rproj")),
        router_role="routing",
        router=SimpleNamespace(plan=_FakePlan("route")),
        experts=SimpleNamespace(plan=_FakePlan("exp")),
        shared=shared,
    )
    roles = [role for role, _ in plans]
    assert "shared_down_quantizer" in roles
    assert "shared_act_quant" not in roles


def test_run_schedule_fails_closed_without_overlap_owner_and_on_invalid_schedule(monkeypatch):
    """Round-4 Should Fix 1: both PreparedLatentMoE and PreparedGlmMoe _run_schedule fail closed on invalid or overlapped schedules when _overlap_owner is None."""
    from hyperflare_recipes.recipes.glm53 import moe as glm_moe
    from hyperflare_recipes.recipes.nemotron_h import moe as nh_moe

    class _FakeOp:
        def __init__(self, out):
            self.out = out
            self.plan = _FakePlan("p")

        def __call__(self, *args, **kwargs):
            return self.out

    class _FakeMLP(_FakeOp):
        def __init__(self, out):
            super().__init__(out)
            self.up_projection = SimpleNamespace(plan=_FakePlan("up"))
            self.down_projection = SimpleNamespace(plan=_FakePlan("down"))
            self.activation_plan = None
            self.supports_residual = False

    class _FakeConcurrent:
        def __init__(self, mlp, **kw):
            del kw
            self.mlp = mlp

        def set_schedule(self, schedule):
            self.schedule = schedule

        def start(self, source, *, anchors=(), launch_order=None):
            return SimpleNamespace(source=source)

        def finish(self, pending, routed, *, launch_order=None):
            return self.mlp.out

    tokens, hidden, latent = 4, 128, 64
    x_nh = torch.zeros((tokens, hidden), dtype=torch.bfloat16)
    monkeypatch.setattr(nh_moe, "UnquantizedProjection", lambda *a, **k: _FakeOp(torch.zeros((tokens, 16))))
    monkeypatch.setattr(nh_moe, "PreparedRouter", lambda *a, **k: _FakeOp(SimpleNamespace(ids=None, weights=None)))
    monkeypatch.setattr(nh_moe, "prepare_projection", lambda *a, **k: _FakeOp(x_nh))
    monkeypatch.setattr(nh_moe, "PreparedRoutedExperts", lambda *a, **k: _FakeOp(torch.zeros((tokens, latent), dtype=torch.bfloat16)))
    monkeypatch.setattr(nh_moe, "PreparedUngatedMLP", lambda *a, **k: _FakeMLP(x_nh))
    monkeypatch.setattr(nh_moe, "ConcurrentSharedExpert", _FakeConcurrent)

    nh_block = nh_moe.PreparedLatentMoE(
        {
            "router": torch.zeros((16, hidden), dtype=torch.bfloat16),
            "correction": torch.zeros(16, dtype=torch.float32),
            "latent_down": torch.zeros((latent, hidden), dtype=torch.bfloat16),
            "latent_up": torch.zeros((hidden, latent), dtype=torch.bfloat16),
            "experts": SimpleNamespace(
                plan=SimpleNamespace(
                    source=SimpleNamespace(format=SimpleNamespace(value="fp4_e8m0_k32")),
                    activation=SimpleNamespace(a16_max_tokens=0, mode=SimpleNamespace(value="a16")),
                )
            ),
            "shared_up": torch.zeros((64, hidden), dtype=torch.bfloat16),
            "shared_down": torch.zeros((hidden, 64), dtype=torch.bfloat16),
        },
        x_nh,
        SimpleNamespace(
            hidden=hidden,
            text={"routed_scaling_factor": 1.0, "moe_latent_size": latent},
            block_config=lambda idx: {"n_routed_experts": 16, "num_experts_per_tok": 4, "moe_intermediate_size": 64},
            local_shared_intermediate=lambda shard: 64,
        ),
        0,
        session=SimpleNamespace(autotune=True, autotune_effort="default"),
        name="nh_fc",
        workspace=ScratchArena("cpu", overlap=True),
    )
    nh_block.apply_shared_expert_schedule(SHARED_EXPERT_SCHEDULE_SERIAL)
    assert nh_block._overlap_owner is None
    assert nh_block._run_schedule(x_nh, schedule=SHARED_EXPERT_SCHEDULE_SERIAL).shape == x_nh.shape
    with pytest.raises(ValueError, match="without an active overlap owner"):
        nh_block._run_schedule(x_nh, schedule=SHARED_EXPERT_SCHEDULE_OVERLAP_IMMEDIATE)
    with pytest.raises(ValueError):
        nh_block._run_schedule(x_nh, schedule="not_a_schedule")

    x_glm = torch.zeros((tokens, 4096), dtype=torch.bfloat16)
    monkeypatch.setattr(glm_moe, "UnquantizedProjection", lambda *a, **k: _FakeOp(torch.zeros((tokens, 288))))
    monkeypatch.setattr(glm_moe, "PreparedRouter", lambda *a, **k: _FakeOp(SimpleNamespace(ids=None, weights=None)))
    monkeypatch.setattr(glm_moe, "PreparedRoutedExperts", lambda *a, **k: _FakeOp(x_glm))
    monkeypatch.setattr(glm_moe, "PreparedMLP", lambda *a, **k: _FakeMLP(x_glm))
    monkeypatch.setattr(glm_moe, "ConcurrentSharedExpert", _FakeConcurrent)

    glm_block = glm_moe.PreparedGlmMoe(
        SimpleNamespace(
            gate=SimpleNamespace(
                num_group=1, topk_group=1, top_k=8, num_experts=288,
                norm_topk_prob=True, routed_scaling_factor=2.5,
            ),
            config=SimpleNamespace(swiglu_limit=10.0),
        ),
        x_glm,
        SimpleNamespace(
            router=torch.zeros((288, 4096), dtype=torch.bfloat16),
            correction=torch.zeros(288),
            experts=SimpleNamespace(num_experts=288, hidden_size=4096, intermediate_size=2048),
            shared=SimpleNamespace(gate_up=None, down=None),
            experts_a4_prefill=False,
        ),
        glm_moe.MoeScratch.allocate(tokens, 1, torch.device("cpu")),
        session=SimpleNamespace(autotune=True, autotune_effort="default"),
        name="glm_fc",
        workspace=ScratchArena("cpu", overlap=True),
    )
    glm_block.apply_shared_expert_schedule(SHARED_EXPERT_SCHEDULE_SERIAL)
    assert glm_block._overlap_owner is None
    assert glm_block._run_schedule(x_glm, schedule=SHARED_EXPERT_SCHEDULE_SERIAL).shape == x_glm.shape
    with pytest.raises(ValueError, match="without an active overlap owner"):
        glm_block._run_schedule(x_glm, schedule=SHARED_EXPERT_SCHEDULE_OVERLAP_IMMEDIATE)
    with pytest.raises(ValueError):
        glm_block._run_schedule(x_glm, schedule="not_a_schedule")


def test_heterogeneous_child_plans_keep_rank_invariant_catalog_names_with_variant_isolation(monkeypatch):
    """Ranks with different child-plan digests share catalog names while isolating compilation_variant."""
    captured: list[tuple[dict[str, object], dict[str, object]]] = []

    class _FakeGraph:
        def __init__(self, name: str):
            self.name = name

    class _FakeCompiled:
        def __init__(self, name: str, fn):
            self.name = name
            self._fn = fn
            self.execution_identity = f"exec-id:{name}"

        def __call__(self):
            return self._fn()

        def retire_after_capture(self):
            pass

    def fake_capture(forwards, signatures, **kwargs):
        captured.append((dict(forwards), dict(signatures)))
        return (
            {name: _FakeGraph(name) for name in forwards},
            {name: _FakeCompiled(name, fn) for name, fn in forwards.items()},
        )

    monkeypatch.setattr(expert_overlap, "capture_forwards", fake_capture)
    monkeypatch.setattr(expert_overlap, "reset_captured_graphs", lambda *a, **k: None)
    monkeypatch.setattr(
        expert_overlap,
        "composition_race_session",
        lambda *a, **k: nullcontext("shared-race-session"),
    )
    monkeypatch.setattr(
        expert_overlap,
        "race_compositions",
        lambda candidates, **k: {
            "implementation": "serial",
            "source": "benchmarked",
            "cache_hits": 0,
            "benchmarked_candidates": len(candidates),
            "rejected_candidates": 0,
            "coverage": {"measured_count": len(candidates)},
        },
    )

    key = make_shared_expert_schedule_key(
        hidden=6144,
        sh_intermediate=2048,
        routed_signature={"recipe": "glm54", "world_size": 9, "quant": "w4a16"},
        rows=8,
        active_sms=188,
        split_down=False,
    )
    out = torch.zeros((8, 6144), dtype=torch.bfloat16)

    for digest in ("workstation-plan-a", "maxq-plan-b"):
        select_shared_expert_schedule(
            key=key,
            default_schedule=SHARED_EXPERT_SCHEDULE_SERIAL,
            session=SimpleNamespace(autotune=True, autotune_effort="default"),
            build_candidate_forward=lambda sched: (lambda: out.zero_()),
            plans=(),
            output_tensor=out,
            produce_inputs=(lambda: None,),
            reset_output=lambda: out.fill_(float("nan")),
            coordinator=None,
            candidates=BASE_SHARED_EXPERT_SCHEDULES,
            _plan_digest=digest,
        )

    assert len(captured) == 2
    rank0_fwds, _ = captured[0]
    rank1_fwds, _ = captured[1]
    assert list(rank0_fwds.keys()) == list(rank1_fwds.keys())
    assert {getattr(fn, "compilation_variant") for fn in rank0_fwds.values()} == {"workstation-plan-a"}
    assert {getattr(fn, "compilation_variant") for fn in rank1_fwds.values()} == {"maxq-plan-b"}

    # Distinct group_index values keep separate catalog keys within the same rank.
    g0 = expert_overlap._schedule_forward_names(key, BASE_SHARED_EXPERT_SCHEDULES, group_index=0)
    g1 = expert_overlap._schedule_forward_names(key, BASE_SHARED_EXPERT_SCHEDULES, group_index=1)
    assert set(g0.values()).isdisjoint(set(g1.values()))

    # Non-shared existing compilation_variant tags compose rather than being overwritten.
    def _prefixed_forward():
        return out.zero_()

    _prefixed_forward.compilation_variant = "bf12.abcd"
    expert_overlap._attach_compilation_variant(_prefixed_forward, "workstation-plan-a")
    assert _prefixed_forward.compilation_variant == "bf12.abcd.workstation-plan-a"

    # Non-attribute-assignable callables fail loudly rather than wrapping in an unpicklable local class.
    class _SlottedCallable:
        __slots__ = ()

        def __call__(self):
            return None

    with pytest.raises((AttributeError, TypeError)):
        expert_overlap._attach_compilation_variant(_SlottedCallable(), "workstation-plan-a")


def test_batched_tune_keeps_rank_invariant_catalog_names_across_heterogeneous_cohorts(monkeypatch):
    """SharedExpertScheduleTuning.tune() emits rank-invariant catalog names across ranks with distinct multi-cohort plan digests."""
    captured_per_rank: list[dict[str, object]] = []

    class _FakeGraph:
        def __init__(self, name: str):
            self.name = name

    class _FakeCompiled:
        def __init__(self, name: str, fn):
            self.name = name
            self._fn = fn
            self.execution_identity = f"exec-id:{name}:{getattr(fn, 'compilation_variant', 'shared')}"

        def __call__(self):
            return self._fn()

        def retire_after_capture(self):
            pass

    def fake_capture(forwards, signatures, **kwargs):
        captured_per_rank.append(dict(forwards))
        return (
            {name: _FakeGraph(name) for name in forwards},
            {name: _FakeCompiled(name, fn) for name, fn in forwards.items()},
        )

    monkeypatch.setattr(expert_overlap, "capture_forwards", fake_capture)
    monkeypatch.setattr(expert_overlap, "reset_captured_graphs", lambda *a, **k: None)
    monkeypatch.setattr(
        expert_overlap,
        "composition_race_session",
        lambda *a, **k: nullcontext("shared-race-session"),
    )
    monkeypatch.setattr(
        expert_overlap,
        "race_compositions",
        lambda candidates, **k: {
            "implementation": SHARED_EXPERT_SCHEDULE_SERIAL,
            "source": "benchmarked",
            "cache_hits": 0,
            "benchmarked_candidates": len(candidates),
            "rejected_candidates": 0,
            "coverage": {"measured_count": len(candidates)},
        },
    )

    static_key = make_shared_expert_schedule_key(
        hidden=6144,
        sh_intermediate=2048,
        routed_signature={"recipe": "glm54", "world_size": 9, "quant": "w4a16"},
        rows=8,
        active_sms=188,
        split_down=False,
    )
    rank_plan_pairs = [
        ("ws-cohort-0", "ws-cohort-1"),
        ("maxq-cohort-0", "maxq-cohort-1"),
    ]
    for sig0, sig1 in rank_plan_pairs:
        session = SimpleNamespace(autotune=True, autotune_effort="default")
        applied: list[str] = []
        for sig in (sig0, sig1):
            out = torch.zeros((8, 6144), dtype=torch.bfloat16)
            plan = (("p", _FakePlan(sig)),)
            expert_overlap.register_shared_expert_schedule_target(
                session,
                key=static_key,
                default_schedule=SHARED_EXPERT_SCHEDULE_SERIAL,
                apply_schedule=applied.append,
                make_trial=lambda o=out, p=plan: expert_overlap.SharedExpertScheduleTrial(
                    build_candidate_forward=lambda _s, buf=o: (lambda: buf.zero_()),
                    plans=p,
                    output_tensor=o,
                    produce_inputs=(lambda: None,),
                    resident_bytes=1024,
                ),
                plan_signature=lambda s=sig: s,
            )
        report = expert_overlap.tune_shared_expert_schedules(session)
        assert len(report) == 2
        assert applied == [SHARED_EXPERT_SCHEDULE_SERIAL, SHARED_EXPERT_SCHEDULE_SERIAL]

    assert len(captured_per_rank) == 2
    rank0_fwds, rank1_fwds = captured_per_rank
    assert list(rank0_fwds.keys()) == list(rank1_fwds.keys())
    assert len(rank0_fwds) == 2 * len(BASE_SHARED_EXPERT_SCHEDULES)
    g0_names = set(
        expert_overlap._schedule_forward_names(static_key, BASE_SHARED_EXPERT_SCHEDULES, group_index=0).values()
    )
    g1_names = set(
        expert_overlap._schedule_forward_names(static_key, BASE_SHARED_EXPERT_SCHEDULES, group_index=1).values()
    )
    assert set(rank0_fwds.keys()) == g0_names | g1_names
    assert {getattr(rank0_fwds[n], "compilation_variant") for n in g0_names} == {"ws-cohort-0"}
    assert {getattr(rank0_fwds[n], "compilation_variant") for n in g1_names} == {"ws-cohort-1"}
    assert {getattr(rank1_fwds[n], "compilation_variant") for n in g0_names} == {"maxq-cohort-0"}
    assert {getattr(rank1_fwds[n], "compilation_variant") for n in g1_names} == {"maxq-cohort-1"}
