# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU unit and contract tests for Nemotron-H preparation-time overlap tuning."""

from __future__ import annotations

from contextlib import contextmanager
import gc
from types import SimpleNamespace
import weakref

import pytest
import torch
import torch.nn.functional as F

from hyperflare_recipes.components.linear import UnquantizedProjection
from hyperflare_recipes.components.recurrent import DeltaMetadata, DeltaState
from hyperflare_recipes.components.weights import MLPWeights
from hyperflare_recipes.recipes.nemotron_h import dflash, mamba, overlap_tuning
from hyperflare_recipes.recipes.nemotron_h.overlap_tuning import (
    DRAFT_MLP_OVERLAP_RACE_MAX_TOKENS,
    MAMBA_OVERLAP_RACE_MAX_TOKENS,
    OVERLAP_SCHEDULE_OVERLAPPED,
    OVERLAP_SCHEDULE_SERIAL,
    ProjectionOverlapTrial,
    default_draft_mlp_overlap_schedule,
    default_mamba_overlap_schedule,
    make_projection_overlap_key,
    measure_reference_repeatability,
    _projection_overlap_report,
    select_projection_overlap,
    session_autotune_enabled,
    _tune_projection_overlaps,
    validate_overlap_output_close,
)
from ignition.preparation.scratch import ScratchArena
from ignition.preparation.tuning import RecordedPreparationSession


class _FakeSession:
    def __init__(
        self,
        *,
        autotune=True,
        autotune_effort=None,
        coordinator=None,
        tuning_replica=None,
    ):
        self.autotune = autotune
        if autotune_effort is not None:
            self.autotune_effort = autotune_effort
        self._coordinator = coordinator
        self.tuning_replica = tuning_replica
        self.device = SimpleNamespace(ordinal=0)
        self.cache_dir = None
        self.namespace = {}


class _FakeRecordedSession(RecordedPreparationSession):
    """Minimal RecordedPreparationSession subclass exercising finalizer ordering on CPU."""

    def __init__(
        self, *, autotune_effort="default", coordinator=None, tuning_replica=None
    ):
        self.autotune_effort = autotune_effort
        self.autotune = autotune_effort != "off"
        self._coordinator = coordinator
        self.tuning_replica = tuning_replica
        self.device = SimpleNamespace(ordinal=0)
        self.cache_dir = None
        self.namespace = {}
        self.lock_gpu_clocks = False
        self._finalizers = []

    def register_finalizer(self, callback):
        self._finalizers.append(callback)

    def run_finalizers(self):
        for cb in list(self._finalizers):
            cb()


class _FakeCompiledForward:
    def __init__(self, fn, identity):
        self._fn = fn
        self.execution_identity = identity
        self.retired = False

    def __call__(self):
        return self._fn()

    def retire_after_capture(self):
        self.retired = True


def _patch_race_harness(monkeypatch, *, winner_fn):
    calls = []
    retired_forwards = []
    reset_calls = []

    @contextmanager
    def fake_race_session(session, *, coordinator, cache_policy):
        del session, coordinator
        yield SimpleNamespace(cache_policy=cache_policy)

    def fake_capture(
        forwards, signatures, *, session, device, stream, pool, coordinator, **kwargs
    ):
        del signatures, session, device, stream, pool, coordinator, kwargs
        compiled = {}
        graphs = {}
        for name, fn in forwards.items():
            cf = _FakeCompiledForward(fn, identity=f"id:{name}")
            compiled[name] = cf
            graphs[name] = SimpleNamespace(name=name)
            retired_forwards.append(cf)
        return graphs, compiled

    def fake_reset(graphs, *, drain_device=None):
        reset_calls.append((sorted(graphs.keys()), drain_device))
        graphs.clear()

    def fake_race(
        candidates,
        *,
        operation,
        geometry,
        numerics,
        workload,
        default,
        session,
        coordinator,
        cache_policy,
        resident_bytes=0,
        race_session=None,
    ):
        del session, coordinator, race_session
        # Verify every candidate satisfies PreparedComposition & owners=() contract.
        for name, comp in candidates.items():
            assert comp.call.owners == (), f"candidate {name} retained non-empty owners"
            assert comp.call.capture_safe is True
            assert comp.call.validate is not None
            for prod in comp.call.benchmark_producers:
                prod()
                if comp.call.reset is not None:
                    comp.call.reset()
                comp.invoke()
                comp.call.validate()
        impl = winner_fn(geometry, candidates, default)
        calls.append(
            {
                "operation": operation,
                "geometry": geometry,
                "numerics": numerics,
                "workload": workload,
                "default": default,
                "cache_policy": cache_policy,
                "resident_bytes": resident_bytes,
                "candidates": tuple(candidates.keys()),
                "winner": impl,
            }
        )
        return {
            "implementation": impl,
            "source": "benchmarked",
            "cache_hits": 0,
            "benchmarked_candidates": len(candidates),
            "rejected_candidates": 0,
            "coverage": {},
        }

    monkeypatch.setattr(overlap_tuning, "composition_race_session", fake_race_session)
    monkeypatch.setattr(overlap_tuning, "capture_forwards", fake_capture)
    monkeypatch.setattr(overlap_tuning, "reset_captured_graphs", fake_reset)
    monkeypatch.setattr(overlap_tuning, "race_compositions", fake_race)
    return calls, retired_forwards, reset_calls


def test_session_autotune_enabled_matrix():
    assert not session_autotune_enabled(None)
    assert not session_autotune_enabled(_FakeSession(autotune=False))
    assert not session_autotune_enabled(
        _FakeSession(autotune=False, autotune_effort="off")
    )
    assert not session_autotune_enabled(
        _FakeSession(autotune=True, autotune_effort="off")
    )
    assert not session_autotune_enabled(
        _FakeSession(autotune=False, autotune_effort="default")
    )
    assert session_autotune_enabled(_FakeSession(autotune=True))
    assert session_autotune_enabled(
        _FakeSession(autotune=True, autotune_effort="default")
    )
    assert session_autotune_enabled(
        _FakeSession(autotune=True, autotune_effort="audit")
    )


def test_default_schedules_preserve_off_mode_heuristics(monkeypatch):
    monkeypatch.setattr(overlap_tuning, "is_sm121_device", lambda dev: True)
    assert (
        default_mamba_overlap_schedule(16, torch.device("cpu"))
        == OVERLAP_SCHEDULE_OVERLAPPED
    )
    assert (
        default_mamba_overlap_schedule(17, torch.device("cpu"))
        == OVERLAP_SCHEDULE_SERIAL
    )
    assert (
        default_mamba_overlap_schedule(64, torch.device("cpu"))
        == OVERLAP_SCHEDULE_SERIAL
    )
    assert (
        default_draft_mlp_overlap_schedule(16, torch.device("cpu"))
        == OVERLAP_SCHEDULE_OVERLAPPED
    )
    assert (
        default_draft_mlp_overlap_schedule(17, torch.device("cpu"))
        == OVERLAP_SCHEDULE_SERIAL
    )
    assert (
        default_draft_mlp_overlap_schedule(64, torch.device("cpu"))
        == OVERLAP_SCHEDULE_SERIAL
    )

    monkeypatch.setattr(overlap_tuning, "is_sm121_device", lambda dev: False)
    assert (
        default_mamba_overlap_schedule(16, torch.device("cpu"))
        == OVERLAP_SCHEDULE_OVERLAPPED
    )
    assert (
        default_mamba_overlap_schedule(64, torch.device("cpu"))
        == OVERLAP_SCHEDULE_OVERLAPPED
    )
    assert (
        default_mamba_overlap_schedule(65, torch.device("cpu"))
        == OVERLAP_SCHEDULE_SERIAL
    )
    assert (
        default_draft_mlp_overlap_schedule(16, torch.device("cpu"))
        == OVERLAP_SCHEDULE_OVERLAPPED
    )
    assert (
        default_draft_mlp_overlap_schedule(32, torch.device("cpu"))
        == OVERLAP_SCHEDULE_OVERLAPPED
    )
    assert (
        default_draft_mlp_overlap_schedule(128, torch.device("cpu"))
        == OVERLAP_SCHEDULE_OVERLAPPED
    )


def test_overlap_key_catalog_independent_and_active_sm_sensitive():
    k40 = make_projection_overlap_key(
        kind="mamba_input_gate",
        rows=32,
        hidden=256,
        signature={"mode": "decode"},
        active_sms=40,
    )
    k44 = make_projection_overlap_key(
        kind="mamba_input_gate",
        rows=32,
        hidden=256,
        signature={"mode": "decode"},
        active_sms=44,
    )
    k48 = make_projection_overlap_key(
        kind="mamba_input_gate",
        rows=32,
        hidden=256,
        signature={"mode": "decode"},
        active_sms=48,
    )
    assert len({k40, k44, k48}) == 3
    assert set(k40.to_geometry().keys()) == {
        "kind",
        "rows",
        "hidden",
        "active_sms",
        "signature",
    }
    assert k40.to_geometry()["active_sms"] == 40


def test_repeatability_and_output_validation_hard_caps():
    ref = torch.ones((4, 8), dtype=torch.bfloat16)
    stats = measure_reference_repeatability(
        [ref, ref.clone()],
        reference_schedule=OVERLAP_SCHEDULE_SERIAL,
        rtol=2e-2,
        atol=2e-2,
    )
    validate_overlap_output_close(ref.clone(), stats, rtol=2e-2, atol=2e-2)

    with pytest.raises(AssertionError, match="non-finite"):
        bad = ref.clone()
        bad[0, 0] = float("nan")
        measure_reference_repeatability(
            [bad], reference_schedule=OVERLAP_SCHEDULE_SERIAL, rtol=2e-2, atol=2e-2
        )

    with pytest.raises(AssertionError, match="self-repeatability"):
        noisy = ref.clone()
        noisy[0, 0] = 5.0
        measure_reference_repeatability(
            [ref, noisy],
            reference_schedule=OVERLAP_SCHEDULE_SERIAL,
            rtol=2e-2,
            atol=2e-2,
        )

    with pytest.raises(AssertionError, match="non-finite"):
        bad = ref.clone()
        bad[0, 0] = float("inf")
        validate_overlap_output_close(bad, stats, rtol=2e-2, atol=2e-2)

    with pytest.raises(AssertionError):
        validate_overlap_output_close(ref * 2.0, stats, rtol=2e-2, atol=2e-2)


def test_select_projection_overlap_off_skips_race(monkeypatch):
    calls, _, _ = _patch_race_harness(
        monkeypatch, winner_fn=lambda geom, cands, default: OVERLAP_SCHEDULE_OVERLAPPED
    )
    key = make_projection_overlap_key(
        kind="draft_mlp_up",
        rows=32,
        hidden=16,
        signature={"intermediate": 32},
        active_sms=48,
    )
    session = _FakeSession(autotune=False, autotune_effort="off")
    res = select_projection_overlap(
        key=key, default_schedule=OVERLAP_SCHEDULE_SERIAL, session=session, trial=None
    )
    assert res["implementation"] == OVERLAP_SCHEDULE_SERIAL
    assert res["source"] == "default"
    assert calls == []


def test_select_projection_overlap_races_caches_and_cleans_up(monkeypatch):
    calls, retired, resets = _patch_race_harness(
        monkeypatch, winner_fn=lambda geom, cands, default: OVERLAP_SCHEDULE_OVERLAPPED
    )
    session = _FakeSession(autotune=True, autotune_effort="default")
    key = make_projection_overlap_key(
        kind="draft_mlp_up",
        rows=8,
        hidden=16,
        signature={"intermediate": 32},
        active_sms=48,
    )
    src = torch.zeros((8, 16), dtype=torch.bfloat16)
    out = torch.zeros((8, 32), dtype=torch.bfloat16)
    w = torch.randn((32, 16), dtype=torch.bfloat16) * 0.1
    cleaned = [0]
    prepared = [0]

    def make_trial(*, numerics="bf16-test-v1", rtol=2e-2, atol=2e-2):
        patterns = [
            torch.full((8, 16), 0.1 * (i + 1), dtype=torch.bfloat16) for i in range(4)
        ]

        def build(schedule):
            def run():
                assert schedule in (
                    OVERLAP_SCHEDULE_SERIAL,
                    OVERLAP_SCHEDULE_OVERLAPPED,
                )
                out.copy_(F.linear(src, w))

            return run

        return ProjectionOverlapTrial(
            build_candidate_forward=build,
            plans=(),
            output_tensor=out,
            produce_inputs=tuple((lambda p=p: src.copy_(p)) for p in patterns[:3]),
            holdout_producers=(lambda p=patterns[3]: src.copy_(p),),
            prepare_state=lambda: prepared.__setitem__(0, prepared[0] + 1),
            cleanup=lambda: cleaned.__setitem__(0, cleaned[0] + 1),
            numerics=numerics,
            rtol=rtol,
            atol=atol,
        )

    res1 = select_projection_overlap(
        key=key,
        default_schedule=OVERLAP_SCHEDULE_SERIAL,
        session=session,
        trial=make_trial(),
        _plan_digest="digest_a",
    )
    assert res1["implementation"] == OVERLAP_SCHEDULE_OVERLAPPED
    assert res1["session_cache_hit"] is False
    assert len(calls) == 1
    assert calls[0]["cache_policy"] == "cold"
    assert calls[0]["candidates"] == (
        OVERLAP_SCHEDULE_SERIAL,
        OVERLAP_SCHEDULE_OVERLAPPED,
    )
    assert prepared[0] == 1 and cleaned[0] == 1
    assert len(resets) == 1
    assert all(cf.retired for cf in retired)

    # Identical cache key hits in-session cache with zero additional race calls.
    res2 = select_projection_overlap(
        key=key,
        default_schedule=OVERLAP_SCHEDULE_SERIAL,
        session=session,
        trial=make_trial(),
        _plan_digest="digest_a",
    )
    assert res2["implementation"] == OVERLAP_SCHEDULE_OVERLAPPED
    assert res2["session_cache_hit"] is True
    assert len(calls) == 1

    # Different plan digest or cache_policy must NOT alias cached result.
    res3 = select_projection_overlap(
        key=key,
        default_schedule=OVERLAP_SCHEDULE_SERIAL,
        session=session,
        trial=make_trial(),
        _plan_digest="digest_b",
    )
    assert res3["session_cache_hit"] is False
    assert len(calls) == 2

    res4 = select_projection_overlap(
        key=key,
        default_schedule=OVERLAP_SCHEDULE_SERIAL,
        session=session,
        trial=make_trial(),
        cache_policy="warm",
        _plan_digest="digest_a",
    )
    assert res4["session_cache_hit"] is False
    assert len(calls) == 3


def test_projection_overlap_tuning_coalesces_and_respects_finalizer_order(monkeypatch):
    calls, _, _ = _patch_race_harness(
        monkeypatch,
        winner_fn=lambda geom, cands, default: (
            OVERLAP_SCHEDULE_OVERLAPPED
            if geom["rows"] == 16
            else OVERLAP_SCHEDULE_SERIAL
        ),
    )
    session = _FakeRecordedSession(autotune_effort="default")
    events = []
    bound = {}

    def make_trial(rows):
        src = torch.zeros((rows, 8), dtype=torch.bfloat16)
        out = torch.zeros((rows, 8), dtype=torch.bfloat16)
        pat = torch.full((rows, 8), 0.25, dtype=torch.bfloat16)

        def build(schedule):
            def run():
                out.copy_(src)

            return run

        return ProjectionOverlapTrial(
            build_candidate_forward=build,
            plans=(),
            output_tensor=out,
            produce_inputs=(lambda: src.copy_(pat),),
            holdout_producers=(lambda: src.copy_(pat),),
            cleanup=lambda: events.append(f"cleanup:{rows}"),
        )

    # Register 2 identical targets for rows=16 (same plan digest) + 1 for rows=32 + 1 with different digest.
    handles = []
    for name, rows, digest in (
        ("layer0_r16", 16, "digA"),
        ("layer1_r16", 16, "digA"),
        ("layer2_r16_diff", 16, "digB"),
        ("layer0_r32", 32, "digC"),
    ):
        key = make_projection_overlap_key(
            kind="mamba_input_gate",
            rows=rows,
            hidden=8,
            signature={"mode": "decode"},
            active_sms=48,
        )
        h = overlap_tuning.register_projection_overlap_target(
            session,
            key=key,
            default_schedule=OVERLAP_SCHEDULE_SERIAL,
            make_trial=lambda r=rows: make_trial(r),
            apply_schedule=lambda sched, n=name: (
                bound.__setitem__(n, sched),
                events.append(f"bind:{n}:{sched}"),
            ),
            plan_signature=lambda d=digest: d,
        )
        handles.append((name, h))

    # Simulate ConcurrentProjectionChain._finalize_functional registered AFTER __init__ and BEFORE mark_functional.
    for name, h in handles:
        session.register_finalizer(lambda n=name: events.append(f"chain_finalize:{n}"))
        overlap_tuning.mark_projection_overlap_functional(session, h)

    # Simulate CoreStorage active during RecordedPreparationSession.tune() finalizers.
    transient_entered = []

    class _FakeStorage:
        @contextmanager
        def transient(self, *, allow_pinned=False):
            transient_entered.append(allow_pinned)
            yield

    monkeypatch.setattr(overlap_tuning, "active_core_storage", lambda: _FakeStorage())

    session.run_finalizers()

    # Every chain_finalize must precede every bind event.
    last_chain = max(i for i, e in enumerate(events) if e.startswith("chain_finalize:"))
    first_bind = min(i for i, e in enumerate(events) if e.startswith("bind:"))
    assert last_chain < first_bind
    # Coalesced: 4 targets -> 3 unique (key, plan_digest) races!
    assert len(calls) == 3
    assert transient_entered == [False]
    assert bound == {
        "layer0_r16": OVERLAP_SCHEDULE_OVERLAPPED,
        "layer1_r16": OVERLAP_SCHEDULE_OVERLAPPED,
        "layer2_r16_diff": OVERLAP_SCHEDULE_OVERLAPPED,
        "layer0_r32": OVERLAP_SCHEDULE_SERIAL,
    }
    report = _projection_overlap_report(session)
    assert len(report) == 3
    assert sum(item["targets"] for item in report) == 4


def test_tuning_replica_nonzero_skips_race_and_binds_default(monkeypatch):
    calls, _, _ = _patch_race_harness(
        monkeypatch, winner_fn=lambda geom, cands, default: OVERLAP_SCHEDULE_OVERLAPPED
    )
    session = _FakeRecordedSession(
        autotune_effort="default", tuning_replica=SimpleNamespace(index=1)
    )
    bound = []
    key = make_projection_overlap_key(
        kind="draft_mlp_up",
        rows=32,
        hidden=8,
        signature={"intermediate": 16},
        active_sms=48,
    )
    overlap_tuning.register_projection_overlap_target(
        session,
        key=key,
        default_schedule=OVERLAP_SCHEDULE_SERIAL,
        make_trial=lambda: pytest.fail("replica index != 0 must not build trials"),
        apply_schedule=lambda sched: bound.append(sched),
    )
    session.run_finalizers()
    assert calls == []
    assert bound == [OVERLAP_SCHEDULE_SERIAL]


# ---------------------------------------------------------------------------
# Real DraftMLP and PreparedMamba CPU wiring tests
# ---------------------------------------------------------------------------


class _FakeUnquantizedProjection(UnquantizedProjection):
    """Real UnquantizedProjection subclass executing CPU F.linear without CUDA."""

    def __init__(self, source, weight, output, *, session=None, name=None):
        del session, name
        self.weight = weight
        self.output = output
        self.bias = None
        self.plan = SimpleNamespace(handle=id(self), selection=None, prepared=None)
        self.quantizer_plan = None
        self.output_layout = None
        self.functional_called = False
        self.calls = 0

    def functional(self, *, session, release_weight=False):
        del session, release_weight
        self.functional_called = True
        if self.output is not None:
            self.output_layout = (
                tuple(self.output.shape),
                self.output.stride(),
                self.output.dtype,
            )
            self.output = None
        return self

    def __call__(self, source, output=None, *, weight=None):
        self.calls += 1
        w = self.weight if weight is None else weight
        res = F.linear(source, w)
        if output is not None:
            output.copy_(res)
            return output
        return res


class _FakeConcurrentChain:
    def __init__(self, projections, *, parallel_plans, session, workspace, **kwargs):
        del kwargs
        if not isinstance(workspace, ScratchArena) or not workspace.overlap:
            raise ValueError("requires active overlap ScratchArena")
        self.projections = tuple(projections)
        self.parallel_plans = tuple(parallel_plans)
        self.functional_called = False
        self.start_calls = 0
        self.finish_calls = 0
        self._session = session

    def functional(self, *, session):
        self.functional_called = True
        for p in self.projections:
            p.functional(session=session)
        return self

    def start(self, source, **kwargs):
        del kwargs
        self.start_calls += 1
        return self.projections[0](source)

    def finish(self, pending, dependency):
        del dependency
        self.finish_calls += 1
        return pending


def _patch_draft_mlp_cpu(monkeypatch, *, sm121: bool, active_sms: int = 48):
    monkeypatch.setattr(dflash, "UnquantizedProjection", _FakeUnquantizedProjection)
    monkeypatch.setattr(dflash, "ConcurrentProjectionChain", _FakeConcurrentChain)
    monkeypatch.setattr(overlap_tuning, "is_sm121_device", lambda dev: sm121)
    monkeypatch.setattr(
        overlap_tuning, "active_sm_count_for_device", lambda dev: active_sms
    )


def test_draft_mlp_effort_off_preserves_sm121_and_sm120_defaults(monkeypatch):
    hidden, inter = 16, 32
    weights = (
        torch.randn((inter, hidden), dtype=torch.bfloat16) * 0.1,
        torch.randn((inter, hidden), dtype=torch.bfloat16) * 0.1,
        torch.randn((hidden, inter), dtype=torch.bfloat16) * 0.1,
    )
    arena = ScratchArena("cpu", overlap=True)
    off_session = _FakeRecordedSession(autotune_effort="off")

    # SM121 effort="off": <= 16 overlaps, > 16 stays serial without creating ConcurrentProjectionChain.
    _patch_draft_mlp_cpu(monkeypatch, sm121=True, active_sms=48)
    mlp16 = dflash.DraftMLP(
        weights,
        torch.zeros((16, hidden), dtype=torch.bfloat16),
        session=off_session,
        name="d16",
        workspace=arena,
    )
    mlp32 = dflash.DraftMLP(
        weights,
        torch.zeros((32, hidden), dtype=torch.bfloat16),
        session=off_session,
        name="d32",
        workspace=arena,
    )
    assert isinstance(mlp16.concurrent_up, _FakeConcurrentChain)
    assert mlp16.overlap_schedule == OVERLAP_SCHEDULE_OVERLAPPED
    assert mlp32.concurrent_up is None
    assert mlp32.overlap_schedule == OVERLAP_SCHEDULE_SERIAL
    assert off_session._finalizers == []

    # SM120 effort="off": 32 overlaps directly with zero races.
    _patch_draft_mlp_cpu(monkeypatch, sm121=False, active_sms=170)
    mlp32_sm120 = dflash.DraftMLP(
        weights,
        torch.zeros((32, hidden), dtype=torch.bfloat16),
        session=off_session,
        name="d32_sm120",
        workspace=arena,
    )
    assert isinstance(mlp32_sm120.concurrent_up, _FakeConcurrentChain)
    assert mlp32_sm120.overlap_schedule == OVERLAP_SCHEDULE_OVERLAPPED
    assert off_session._finalizers == []


@pytest.mark.parametrize(
    "winner", [OVERLAP_SCHEDULE_OVERLAPPED, OVERLAP_SCHEDULE_SERIAL]
)
def test_draft_mlp_autotune_races_binds_releases_unused_owner_and_matches_numerics(
    monkeypatch, winner
):
    _patch_draft_mlp_cpu(monkeypatch, sm121=True, active_sms=40)
    calls, _, _ = _patch_race_harness(
        monkeypatch, winner_fn=lambda geom, cands, default: winner
    )

    hidden, inter, tokens = 16, 32, 32
    torch.manual_seed(7)
    w_gate = torch.randn((inter, hidden), dtype=torch.bfloat16) * 0.1
    w_up = torch.randn((inter, hidden), dtype=torch.bfloat16) * 0.1
    w_down = torch.randn((hidden, inter), dtype=torch.bfloat16) * 0.1
    arena = ScratchArena("cpu", overlap=True)
    session = _FakeRecordedSession(autotune_effort="default")

    mlp = dflash.DraftMLP(
        (w_gate, w_up, w_down),
        torch.zeros((tokens, hidden), dtype=torch.bfloat16),
        session=session,
        name="draft.layer0.mlp",
        workspace=arena,
    )
    assert mlp._overlap_owner is not None
    owner_ref = weakref.ref(mlp._overlap_owner)
    mlp.functional(session=session)
    assert mlp.up.functional_called is True
    assert mlp.gate.functional_called is True
    assert mlp.down.functional_called is True

    session.run_finalizers()
    gc.collect()

    assert len(calls) == 1
    assert calls[0]["geometry"]["kind"] == "draft_mlp_up"
    assert calls[0]["geometry"]["rows"] == 32
    assert calls[0]["geometry"]["active_sms"] == 40
    assert calls[0]["default"] == OVERLAP_SCHEDULE_SERIAL
    assert mlp.overlap_schedule == winner
    assert mlp._overlap_owner is None
    assert mlp._overlap_handle is None

    if winner == OVERLAP_SCHEDULE_OVERLAPPED:
        assert isinstance(mlp.concurrent_up, _FakeConcurrentChain)
        assert owner_ref() is mlp.concurrent_up
    else:
        assert mlp.concurrent_up is None
        assert owner_ref() is None  # Unused overlap owner fully released!

    x = torch.randn((tokens, hidden), dtype=torch.bfloat16) * 0.2
    actual = mlp(x)
    expected = F.linear(
        (F.silu(F.linear(x, w_gate).float()) * F.linear(x, w_up).float()).bfloat16(),
        w_down,
    )
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    if winner == OVERLAP_SCHEDULE_OVERLAPPED:
        assert mlp.concurrent_up.start_calls > 0
        assert mlp.concurrent_up.finish_calls > 0


def test_draft_mlp_overlap_false_and_fused_path_never_register(monkeypatch):
    _patch_draft_mlp_cpu(monkeypatch, sm121=True, active_sms=48)
    hidden, inter = 16, 32
    weights = (
        torch.randn((inter, hidden), dtype=torch.bfloat16) * 0.1,
        torch.randn((inter, hidden), dtype=torch.bfloat16) * 0.1,
        torch.randn((hidden, inter), dtype=torch.bfloat16) * 0.1,
    )
    session = _FakeRecordedSession(autotune_effort="default")
    arena_no_overlap = ScratchArena("cpu", overlap=False)
    mlp = dflash.DraftMLP(
        weights,
        torch.zeros((16, hidden), dtype=torch.bfloat16),
        session=session,
        name="no_ov",
        workspace=arena_no_overlap,
    )
    mlp.functional(session=session)
    assert mlp.concurrent_up is None
    assert mlp._overlap_owner is None
    assert session._finalizers == []

    # Fused MLPWeights path
    class _FakePreparedMLP:
        def __init__(self, *args, **kwargs):
            self.called = False

        def functional(self, *, session):
            self.called = True
            return self

        def __call__(self, x):
            return x

    monkeypatch.setattr(dflash, "PreparedMLP", _FakePreparedMLP)
    fused_weights = MLPWeights(
        gate_up=torch.zeros((2 * inter, hidden), dtype=torch.bfloat16),
        down=torch.zeros((hidden, inter), dtype=torch.bfloat16),
    )
    arena_ov = ScratchArena("cpu", overlap=True)
    fused_mlp = dflash.DraftMLP(
        fused_weights,
        torch.zeros((16, hidden), dtype=torch.bfloat16),
        session=session,
        name="fused",
        workspace=arena_ov,
    )
    fused_mlp.functional(session=session)
    assert fused_mlp.fused.called is True
    assert fused_mlp._overlap_handle is None
    assert session._finalizers == []


class _FakeMambaConfig:
    def __init__(self, *, hidden=16, heads=2, dim=8, dstate=4, groups=1, conv_kernel=4):
        self.hidden = hidden
        self._heads = heads
        self._groups = groups
        self._width = heads * dim
        self._channels = self._width + 2 * groups * dstate
        self.text = {
            "mamba_head_dim": dim,
            "ssm_state_size": dstate,
            "conv_kernel": conv_kernel,
            "layer_norm_epsilon": 1e-5,
        }

    def local_mamba_heads(self, shard=None):
        del shard
        return self._heads

    def local_n_groups(self, shard=None):
        del shard
        return self._groups

    def local_mamba_width(self, shard=None):
        del shard
        return self._width

    def local_convolution_width(self, shard=None):
        del shard
        return self._channels


def _patch_mamba_cpu(monkeypatch, *, sm121: bool, active_sms: int = 48):
    def fake_prepare_projection(
        source, weight, output, *, session, name, activation_mode, workspace
    ):
        del activation_mode, workspace
        return _FakeUnquantizedProjection(
            source, weight, output, session=session, name=name
        )

    class _FakeShortConvPlan:
        def __init__(self):
            self.selection = None
            self.prepared = None

        def scratch_specs(self):
            return (SimpleNamespace(nbytes=64),)

    def fake_run_short_conv(
        plan,
        *,
        scratch,
        x,
        conv_weight,
        conv_bias,
        conv_state,
        state_slot_ids,
        out,
        **kwargs,
    ):
        del plan, scratch, conv_weight, conv_bias, kwargs
        # Mutate active conv_state slots to verify state snapshot/restore!
        for slot in state_slot_ids.tolist():
            if slot >= 0:
                conv_state[slot].add_(0.25)
        out.copy_(F.silu(x))

    class _FakeRecurrence:
        def __init__(self, args, *rest, **kwargs):
            del rest, kwargs
            self.plan = SimpleNamespace(handle=id(self), selection=None, prepared=None)
            self.output_shape = tuple(args["out"].shape)

        def __call__(self, args, *rest, **kwargs):
            del rest, kwargs
            state = args["recurrent_state"]
            for slot in args["final_state_indices"].tolist():
                if slot >= 0:
                    state[slot].add_(0.5)
            out = args["x"].clone()
            args["out"].copy_(out)
            return out

    class _FakeGatedNorm:
        def __init__(self, hidden, gate, weight, output, live, **kwargs):
            del hidden, gate, output, live, kwargs
            self.weight = weight

        def functional(self, *, session, dynamic_live=True):
            del session, dynamic_live
            return self

        def __call__(self, hidden, gate, *, live=None):
            del live
            return (
                hidden.float() * F.silu(gate.float()) * self.weight.float()
            ).bfloat16()

    monkeypatch.setattr(mamba, "prepare_projection", fake_prepare_projection)
    monkeypatch.setattr(mamba, "UnquantizedProjection", _FakeUnquantizedProjection)
    monkeypatch.setattr(mamba, "ConcurrentProjectionChain", _FakeConcurrentChain)
    monkeypatch.setattr(mamba, "prepare_sequence_binding", lambda *a, **kw: None)
    monkeypatch.setattr(mamba, "run_short_conv", fake_run_short_conv)
    monkeypatch.setattr(mamba, "PreparedMambaUpdate", _FakeRecurrence)
    monkeypatch.setattr(mamba, "PreparedMambaScan", _FakeRecurrence)
    monkeypatch.setattr(mamba, "PreparedMambaVerification", _FakeRecurrence)
    monkeypatch.setattr(mamba, "PreparedGatedRMSNorm", _FakeGatedNorm)
    monkeypatch.setattr(mamba.short_conv, "Caps", lambda **kw: SimpleNamespace(**kw))
    monkeypatch.setattr(
        mamba.short_conv, "invocation_from_tensors", lambda **kw: SimpleNamespace(**kw)
    )
    monkeypatch.setattr(
        mamba.short_conv, "plan", lambda caps, invocation: _FakeShortConvPlan()
    )
    monkeypatch.setattr(overlap_tuning, "is_sm121_device", lambda dev: sm121)
    monkeypatch.setattr(
        overlap_tuning, "active_sm_count_for_device", lambda dev: active_sms
    )


def _make_mamba_fixtures(tokens, sequences, *, conv_cols=10, mode="decode"):
    cfg = _FakeMambaConfig()
    width, channels, heads, dim, dstate = cfg._width, cfg._channels, cfg._heads, 8, 4
    torch.manual_seed(13)
    weights = {
        "input": {
            "gate": torch.randn((width, cfg.hidden), dtype=torch.bfloat16) * 0.1,
            "xbc_dt": torch.randn((channels + heads, cfg.hidden), dtype=torch.bfloat16)
            * 0.1,
        },
        "output": torch.randn((cfg.hidden, width), dtype=torch.bfloat16) * 0.1,
        "convolution": torch.randn((channels, 4), dtype=torch.bfloat16) * 0.1,
        "convolution_bias": torch.zeros((channels,), dtype=torch.bfloat16),
        "A": -torch.ones((heads,), dtype=torch.float32),
        "D": torch.ones((heads,), dtype=torch.bfloat16),
        "dt_bias": torch.zeros((heads,), dtype=torch.bfloat16),
        "output_norm": torch.ones((width,), dtype=torch.bfloat16),
    }
    slots = max(4, sequences + 2)
    state = DeltaState(
        convolution=torch.randn((slots, channels, conv_cols), dtype=torch.bfloat16)
        * 0.1,
        recurrent=torch.randn((slots, heads, dim, dstate), dtype=torch.bfloat16) * 0.1,
    )
    meta = DeltaMetadata.allocate(sequences, torch.device("cpu"))
    meta.num_seqs.fill_(sequences)
    meta.num_tokens.fill_(tokens)
    replay = (
        SimpleNamespace(backing=torch.zeros((slots, 16), dtype=torch.uint8))
        if mode == "verify"
        else None
    )
    records = (
        (
            torch.randn((slots, heads, 16, dim), dtype=torch.bfloat16) * 0.1,
            torch.randn((slots, cfg._groups, 16, dstate), dtype=torch.bfloat16) * 0.1,
            torch.full((slots, heads, 16), 0.01, dtype=torch.float32),
        )
        if mode == "verify"
        else None
    )
    return cfg, weights, state, meta, replay, records


def test_prepared_mamba_effort_off_preserves_capability_cutoffs(monkeypatch):
    arena = ScratchArena("cpu", overlap=True)
    off_session = _FakeRecordedSession(autotune_effort="off")

    _patch_mamba_cpu(monkeypatch, sm121=True, active_sms=48)
    for tokens, expect_overlap in ((16, True), (32, False), (128, False)):
        cfg, w, state, meta, _, _ = _make_mamba_fixtures(tokens, min(tokens, 32))
        blk = mamba.PreparedMamba(
            w,
            torch.zeros((tokens, cfg.hidden), dtype=torch.bfloat16),
            state,
            meta,
            cfg,
            mode="decode" if tokens <= 32 else "prefill",
            session=off_session,
            name=f"m{tokens}",
            workspace=arena,
        )
        assert (blk.concurrent_gate is not None) is expect_overlap
        assert blk._overlap_owner is None
        assert off_session._finalizers == []

    _patch_mamba_cpu(monkeypatch, sm121=False, active_sms=170)
    for tokens, expect_overlap in ((32, True), (64, True), (128, False)):
        cfg, w, state, meta, _, _ = _make_mamba_fixtures(
            tokens, 1 if tokens >= 64 else tokens
        )
        blk = mamba.PreparedMamba(
            w,
            torch.zeros((tokens, cfg.hidden), dtype=torch.bfloat16),
            state,
            meta,
            cfg,
            mode="prefill" if tokens >= 64 else "decode",
            session=off_session,
            name=f"m120_{tokens}",
            workspace=arena,
        )
        assert (blk.concurrent_gate is not None) is expect_overlap
        assert off_session._finalizers == []


@pytest.mark.parametrize(
    "mode,tokens,sequences,tree_mode,winner",
    [
        ("decode", 32, 32, False, OVERLAP_SCHEDULE_OVERLAPPED),
        ("decode", 32, 32, False, OVERLAP_SCHEDULE_SERIAL),
        ("prefill", 64, 1, False, OVERLAP_SCHEDULE_SERIAL),
        ("verify", 16, 2, False, OVERLAP_SCHEDULE_OVERLAPPED),
        ("verify", 16, 2, True, OVERLAP_SCHEDULE_OVERLAPPED),
    ],
)
def test_prepared_mamba_autotune_races_restores_state_and_releases_refs(
    monkeypatch, mode, tokens, sequences, tree_mode, winner
):
    _patch_mamba_cpu(monkeypatch, sm121=True, active_sms=44)
    if tree_mode:
        from hyperflare_recipes.recipes.nemotron_h import litetree

        def fake_tree_conv(
            xbc, w, b, conv_state, qsl, slots, fresh, tree_parent, *, max_width
        ):
            del w, b, qsl, fresh, max_width
            assert tree_parent.shape == (tokens,)
            for slot in slots.tolist():
                if slot >= 0:
                    conv_state[slot].add_(0.25)
            return F.silu(xbc)

        monkeypatch.setattr(litetree, "run_tree_short_conv", fake_tree_conv)

    calls, _, _ = _patch_race_harness(
        monkeypatch, winner_fn=lambda geom, cands, default: winner
    )

    cfg, w, state, meta, replay, records = _make_mamba_fixtures(
        tokens, sequences, mode=mode
    )
    orig_conv = state.convolution.clone()
    orig_ssm = state.recurrent.clone()
    orig_records = None if records is None else tuple(r.clone() for r in records)

    arena = ScratchArena("cpu", overlap=True)
    session = _FakeRecordedSession(autotune_effort="default")
    blk = mamba.PreparedMamba(
        w,
        torch.zeros((tokens, cfg.hidden), dtype=torch.bfloat16),
        state,
        meta,
        cfg,
        mode=mode,
        session=session,
        name=f"mamba_{mode}",
        workspace=arena,
        replay=replay,
        records=records,
        verification_width=8 if mode == "verify" else 1,
        tree_mode=tree_mode,
    )
    assert blk._overlap_owner is not None
    owner_ref = weakref.ref(blk._overlap_owner)
    blk.functional(session=session)
    assert blk.input_gate.functional_called is True

    session.run_finalizers()
    gc.collect()

    assert len(calls) == 1
    assert calls[0]["geometry"]["kind"] == "mamba_input_gate"
    assert calls[0]["geometry"]["rows"] == tokens
    assert calls[0]["geometry"]["active_sms"] == 44
    assert blk.overlap_schedule == winner
    assert blk._overlap_owner is None
    assert blk._overlap_handle is None
    assert blk._trial_state is None
    assert blk._trial_records is None

    # Borrowed state & verify records must be restored byte-for-byte after racing!
    assert torch.equal(state.convolution, orig_conv)
    assert torch.equal(state.recurrent, orig_ssm)
    if records is not None:
        for cur, orig in zip(records, orig_records, strict=True):
            assert torch.equal(cur, orig)

    if winner == OVERLAP_SCHEDULE_OVERLAPPED:
        assert isinstance(blk.concurrent_gate, _FakeConcurrentChain)
        assert owner_ref() is blk.concurrent_gate
    else:
        assert blk.concurrent_gate is None
        assert owner_ref() is None  # Unused overlap owner fully released!


def test_prepared_mamba_above_race_max_tokens_and_overlap_false_never_register(
    monkeypatch,
):
    _patch_mamba_cpu(monkeypatch, sm121=True, active_sms=48)
    session = _FakeRecordedSession(autotune_effort="default")
    arena = ScratchArena("cpu", overlap=True)

    # tokens > MAMBA_OVERLAP_RACE_MAX_TOKENS stays serial and does not register
    cfg, w, state, meta, _, _ = _make_mamba_fixtures(
        MAMBA_OVERLAP_RACE_MAX_TOKENS + 64, 1, mode="prefill"
    )
    blk_big = mamba.PreparedMamba(
        w,
        torch.zeros(
            (MAMBA_OVERLAP_RACE_MAX_TOKENS + 64, cfg.hidden), dtype=torch.bfloat16
        ),
        state,
        meta,
        cfg,
        mode="prefill",
        session=session,
        name="big",
        workspace=arena,
    )
    assert blk_big.concurrent_gate is None
    assert blk_big._overlap_owner is None
    assert session._finalizers == []

    # workspace.overlap=False never overlaps or registers
    arena_no_ov = ScratchArena("cpu", overlap=False)
    cfg2, w2, state2, meta2, _, _ = _make_mamba_fixtures(8, 8, mode="decode")
    blk_no_ov = mamba.PreparedMamba(
        w2,
        torch.zeros((8, cfg2.hidden), dtype=torch.bfloat16),
        state2,
        meta2,
        cfg2,
        mode="decode",
        session=session,
        name="no_ov",
        workspace=arena_no_ov,
    )
    assert blk_no_ov.concurrent_gate is None
    assert blk_no_ov._overlap_owner is None
    assert session._finalizers == []


def test_plain_preparation_session_tunes_on_arena_finalize(monkeypatch):
    _patch_draft_mlp_cpu(monkeypatch, sm121=True, active_sms=48)
    calls, _, _ = _patch_race_harness(
        monkeypatch, winner_fn=lambda geom, cands, default: OVERLAP_SCHEDULE_OVERLAPPED
    )
    hidden, inter, tokens = 16, 32, 32
    weights = (
        torch.randn((inter, hidden), dtype=torch.bfloat16) * 0.1,
        torch.randn((inter, hidden), dtype=torch.bfloat16) * 0.1,
        torch.randn((hidden, inter), dtype=torch.bfloat16) * 0.1,
    )
    arena = ScratchArena("cpu", overlap=True)
    plain_session = _FakeSession(autotune=True)
    mlp = dflash.DraftMLP(
        weights,
        torch.zeros((tokens, hidden), dtype=torch.bfloat16),
        session=plain_session,
        name="plain",
        workspace=arena,
    )
    mlp.functional(session=plain_session)
    assert len(calls) == 0
    arena.finalize()
    assert len(calls) == 1
    assert mlp.overlap_schedule == OVERLAP_SCHEDULE_OVERLAPPED
    assert isinstance(mlp.concurrent_up, _FakeConcurrentChain)
    # Explicit tune call after finalize is an idempotent no-op.
    assert _tune_projection_overlaps(plain_session) == []


def test_select_projection_overlap_cleans_up_on_race_failure_and_rank_mismatch(
    monkeypatch,
):
    cleaned = [0]
    resets = []
    retired = []

    @contextmanager
    def fake_race_session(session, *, coordinator, cache_policy):
        del session, coordinator, cache_policy
        yield SimpleNamespace()

    def fake_capture(
        forwards, signatures, *, session, device, stream, pool, coordinator, **kwargs
    ):
        del signatures, session, device, stream, pool, coordinator, kwargs
        compiled = {}
        graphs = {}
        for name, fn in forwards.items():
            cf = _FakeCompiledForward(fn, identity=f"id:{name}")
            compiled[name] = cf
            graphs[name] = SimpleNamespace(name=name)
            retired.append(cf)
        return graphs, compiled

    def fake_reset(graphs, *, drain_device=None):
        resets.append(sorted(graphs.keys()))
        graphs.clear()

    def failing_race(*args, **kwargs):
        del args, kwargs
        raise RuntimeError("simulated race failure")

    monkeypatch.setattr(overlap_tuning, "composition_race_session", fake_race_session)
    monkeypatch.setattr(overlap_tuning, "capture_forwards", fake_capture)
    monkeypatch.setattr(overlap_tuning, "reset_captured_graphs", fake_reset)
    monkeypatch.setattr(overlap_tuning, "race_compositions", failing_race)

    src = torch.zeros((4, 8), dtype=torch.bfloat16)
    out = torch.zeros((4, 8), dtype=torch.bfloat16)
    pat = torch.ones((4, 8), dtype=torch.bfloat16) * 0.25
    key = make_projection_overlap_key(
        kind="draft_mlp_up",
        rows=4,
        hidden=8,
        signature={"intermediate": 8},
        active_sms=48,
    )
    trial = ProjectionOverlapTrial(
        build_candidate_forward=lambda sched: (lambda: out.copy_(src)),
        plans=(),
        output_tensor=out,
        produce_inputs=(lambda: src.copy_(pat),),
        holdout_producers=(lambda: src.copy_(pat),),
        prepare_state=lambda: None,
        cleanup=lambda: cleaned.__setitem__(0, cleaned[0] + 1),
    )
    session = _FakeSession(autotune=True, autotune_effort="default")
    with pytest.raises(RuntimeError, match="simulated race failure"):
        select_projection_overlap(
            key=key,
            default_schedule=OVERLAP_SCHEDULE_SERIAL,
            session=session,
            trial=trial,
        )
    assert cleaned[0] == 1
    assert len(resets) == 1
    assert all(cf.retired for cf in retired)

    # Distributed rank disagreement raises RuntimeError and still cleans up.
    def agreeing_race(*args, **kwargs):
        del args, kwargs
        return {
            "implementation": OVERLAP_SCHEDULE_OVERLAPPED,
            "source": "benchmarked",
            "cache_hits": 0,
            "benchmarked_candidates": 2,
            "rejected_candidates": 0,
            "coverage": {},
        }

    class _DisagreeingCoordinator:
        ranks = (0, 1)

        @staticmethod
        def barrier(key, ranks):
            del key, ranks

        @staticmethod
        def same_on_every_rank(value):
            del value
            return False

    monkeypatch.setattr(overlap_tuning, "race_compositions", agreeing_race)
    with pytest.raises(RuntimeError, match="different projection overlap schedules"):
        select_projection_overlap(
            key=key,
            default_schedule=OVERLAP_SCHEDULE_SERIAL,
            session=session,
            trial=trial,
            coordinator=_DisagreeingCoordinator(),
        )
    assert cleaned[0] == 2


def test_prepared_mamba_unsplit_input_and_shared_state_lifo_restore(monkeypatch):
    _patch_mamba_cpu(monkeypatch, sm121=True, active_sms=48)
    calls, _, _ = _patch_race_harness(
        monkeypatch, winner_fn=lambda geom, cands, default: OVERLAP_SCHEDULE_OVERLAPPED
    )
    session = _FakeRecordedSession(autotune_effort="default")
    arena = ScratchArena("cpu", overlap=True)

    # Unsplit single-tensor input weight never registers overlap tuning.
    cfg, w, state, meta, _, _ = _make_mamba_fixtures(8, 8, mode="decode")
    unsplit_w = dict(w)
    unsplit_w["input"] = (
        torch.randn(
            (cfg._width + cfg._channels + cfg._heads, cfg.hidden), dtype=torch.bfloat16
        )
        * 0.1
    )
    blk_unsplit = mamba.PreparedMamba(
        unsplit_w,
        torch.zeros((8, cfg.hidden), dtype=torch.bfloat16),
        state,
        meta,
        cfg,
        mode="decode",
        session=session,
        name="unsplit",
        workspace=arena,
    )
    assert blk_unsplit.split_input is False
    assert blk_unsplit.concurrent_gate is None
    assert session._finalizers == []
    with pytest.raises(
        ValueError, match="without a prepared ConcurrentProjectionChain"
    ):
        blk_unsplit.apply_overlap_schedule(OVERLAP_SCHEDULE_OVERLAPPED)

    # Two different token buckets sharing one DeltaState restore exact original bytes (LIFO).
    orig_conv = state.convolution.clone()
    orig_ssm = state.recurrent.clone()
    meta4 = DeltaMetadata.allocate(4, torch.device("cpu"))
    meta4.num_seqs.fill_(4)
    meta4.num_tokens.fill_(4)
    blk4 = mamba.PreparedMamba(
        w,
        torch.zeros((4, cfg.hidden), dtype=torch.bfloat16),
        state,
        meta4,
        cfg,
        mode="decode",
        session=session,
        name="m4",
        workspace=arena,
    )
    blk8 = mamba.PreparedMamba(
        w,
        torch.zeros((8, cfg.hidden), dtype=torch.bfloat16),
        state,
        meta,
        cfg,
        mode="decode",
        session=session,
        name="m8",
        workspace=arena,
    )
    blk4.functional(session=session)
    blk8.functional(session=session)
    session.run_finalizers()

    assert len(calls) == 2
    assert torch.equal(state.convolution, orig_conv)
    assert torch.equal(state.recurrent, orig_ssm)


def test_schedule_callback_rejects_invalid_target_without_incrementing():
    registry = overlap_tuning.ProjectionOverlapTuning()
    plain = _FakeSession(autotune=True)
    assert registry._total_callbacks == 0
    with pytest.raises(TypeError, match="RecordedPreparationSession or ScratchArena"):
        registry.schedule_callback(plain, workspace=None)
    assert registry._total_callbacks == 0


def test_validate_overlap_output_close_unconditional_l2_and_nonzero_jitter_caps():
    # 1. ref_max_jitter == 0.0 still enforces relative-L2 bound unconditionally even when atol is loose.
    ref_small = torch.full((4, 8), 0.1, dtype=torch.bfloat16)
    stats_zero = measure_reference_repeatability(
        [ref_small, ref_small.clone()],
        reference_schedule=OVERLAP_SCHEDULE_SERIAL,
        rtol=1e-2,
        atol=0.5,
    )
    cand_drift = torch.full(
        (4, 8), 0.11, dtype=torch.bfloat16
    )  # max_abs=0.01 < atol=0.5, rel_l2=0.10 > 0.01
    with pytest.raises(AssertionError, match="rel_l2"):
        validate_overlap_output_close(cand_drift, stats_zero, rtol=1e-2, atol=0.5)

    # Exact max_l2 = float(rtol) when ref_max_jitter == 0.0: rtol < cand_l2 < 0.02 MUST reject.
    ref_one = torch.full((4, 8), 1.0, dtype=torch.bfloat16)
    stats_one = measure_reference_repeatability(
        [ref_one, ref_one.clone()],
        reference_schedule=OVERLAP_SCHEDULE_SERIAL,
        rtol=1e-2,
        atol=0.5,
    )
    cand_between = torch.full(
        (4, 8), 1.015625, dtype=torch.bfloat16
    )  # rel_l2 = 0.015625: 0.01 < rel_l2 < 0.02
    with pytest.raises(AssertionError, match="rel_l2"):
        validate_overlap_output_close(cand_between, stats_one, rtol=1e-2, atol=0.5)

    # 2. ref_max_jitter > 0.0 widens acceptance up to hard caps and rejects beyond cand_l2_cap / cand_atol_cap.
    ref0 = torch.full((4, 8), 2.0, dtype=torch.bfloat16)
    ref1 = ref0.clone()
    ref1[0, 0] = 2.03125  # max_abs=0.03125 <= max(0.04, 0.04), rel_l2 ~ 0.0027 <= 0.02
    stats_jitter = measure_reference_repeatability(
        [ref0, ref1],
        reference_schedule=OVERLAP_SCHEDULE_SERIAL,
        rtol=2e-2,
        atol=2e-2,
    )
    assert stats_jitter[1] > 0.0
    # Candidate matching jitter magnitude passes.
    ok_cand = ref0.clone()
    ok_cand[0, 0] = 2.03125
    validate_overlap_output_close(ok_cand, stats_jitter, rtol=2e-2, atol=2e-2)
    # Candidate exceeding cand_l2_cap (= max(rtol, 0.02) = 0.02) fails even when within elementwise eff_atol.
    bad_l2 = torch.full(
        (4, 8), 2.046875, dtype=torch.bfloat16
    )  # rel_l2 ~ 0.0234 > 0.02
    with pytest.raises(AssertionError, match="rel_l2"):
        validate_overlap_output_close(bad_l2, stats_jitter, rtol=2e-2, atol=2e-2)
    # Candidate exceeding cand_atol_cap fails elementwise check.
    bad_atol = ref0.clone()
    bad_atol[0, 0] = 2.25
    with pytest.raises(AssertionError):
        validate_overlap_output_close(bad_atol, stats_jitter, rtol=2e-2, atol=2e-2)


def test_select_projection_overlap_repeats_every_pattern_including_holdout(monkeypatch):
    _patch_race_harness(
        monkeypatch, winner_fn=lambda geom, cands, default: OVERLAP_SCHEDULE_SERIAL
    )
    session = _FakeSession(autotune=True, autotune_effort="default")
    key = make_projection_overlap_key(
        kind="draft_mlp_up",
        rows=4,
        hidden=8,
        signature={"intermediate": 8},
        active_sms=48,
    )
    src = torch.zeros((4, 8), dtype=torch.bfloat16)
    out = torch.zeros((4, 8), dtype=torch.bfloat16)
    ref_calls_per_pattern = [0, 0, 0]
    current_pat = [0]

    def make_prod(idx):
        pat = torch.full((4, 8), 0.1 * (idx + 1), dtype=torch.bfloat16)

        def _prod():
            current_pat[0] = idx
            src.copy_(pat)

        return _prod

    def build(schedule):
        def run():
            if schedule == OVERLAP_SCHEDULE_SERIAL:
                ref_calls_per_pattern[current_pat[0]] += 1
            out.copy_(src)

        return run

    trial = ProjectionOverlapTrial(
        build_candidate_forward=build,
        plans=(),
        output_tensor=out,
        produce_inputs=(make_prod(0), make_prod(1)),
        holdout_producers=(make_prod(2),),
    )
    select_projection_overlap(
        key=key, default_schedule=OVERLAP_SCHEDULE_SERIAL, session=session, trial=trial
    )
    # Every pattern (2 bench + 1 holdout) is sampled twice during reference repeatability collection
    # plus 1 validation run in fake_race (bench) or winner holdout validation (holdout) -> >= 3 each.
    assert all(c >= 3 for c in ref_calls_per_pattern), ref_calls_per_pattern


def test_draft_mlp_above_race_max_tokens_preserves_default_schedule_under_autotune(
    monkeypatch,
):
    hidden, inter, big_tokens = 16, 32, DRAFT_MLP_OVERLAP_RACE_MAX_TOKENS + 64
    weights = (
        torch.randn((inter, hidden), dtype=torch.bfloat16) * 0.1,
        torch.randn((inter, hidden), dtype=torch.bfloat16) * 0.1,
        torch.randn((hidden, inter), dtype=torch.bfloat16) * 0.1,
    )
    arena = ScratchArena("cpu", overlap=True)

    # On SM120 (non-SM121), tokens > 64 preserves unconditional overlap under effort="default" without racing.
    _patch_draft_mlp_cpu(monkeypatch, sm121=False, active_sms=170)
    sm120_session = _FakeRecordedSession(autotune_effort="default")
    mlp_sm120 = dflash.DraftMLP(
        weights,
        torch.zeros((big_tokens, hidden), dtype=torch.bfloat16),
        session=sm120_session,
        name="big_sm120_default",
        workspace=arena,
    )
    mlp_sm120.functional(session=sm120_session)
    assert isinstance(mlp_sm120.concurrent_up, _FakeConcurrentChain)
    assert mlp_sm120._overlap_owner is None
    assert mlp_sm120._overlap_handle is None
    assert mlp_sm120.overlap_schedule == OVERLAP_SCHEDULE_OVERLAPPED
    assert sm120_session._finalizers == []

    # Under effort="off" on SM120, unconditional overlap default is likewise preserved.
    off_sm120 = _FakeRecordedSession(autotune_effort="off")
    mlp_off_sm120 = dflash.DraftMLP(
        weights,
        torch.zeros((big_tokens, hidden), dtype=torch.bfloat16),
        session=off_sm120,
        name="big_sm120_off",
        workspace=arena,
    )
    assert isinstance(mlp_off_sm120.concurrent_up, _FakeConcurrentChain)
    assert mlp_off_sm120.overlap_schedule == OVERLAP_SCHEDULE_OVERLAPPED

    # On SM121, tokens > 64 preserves serial default under effort="default" without racing or parallel scratch.
    _patch_draft_mlp_cpu(monkeypatch, sm121=True, active_sms=48)
    sm121_session = _FakeRecordedSession(autotune_effort="default")
    mlp_sm121 = dflash.DraftMLP(
        weights,
        torch.zeros((big_tokens, hidden), dtype=torch.bfloat16),
        session=sm121_session,
        name="big_sm121_default",
        workspace=arena,
    )
    mlp_sm121.functional(session=sm121_session)
    assert mlp_sm121.concurrent_up is None
    assert mlp_sm121._overlap_owner is None
    assert mlp_sm121._overlap_handle is None
    assert mlp_sm121.overlap_schedule == OVERLAP_SCHEDULE_SERIAL
    assert sm121_session._finalizers == []


@pytest.mark.parametrize("num_blocks", [1, 2])
def test_plain_preparation_session_quantized_projection_finalizer_order(
    monkeypatch, num_blocks
):
    """Standalone PreparationSession + QuantizedProjection must finalize all projections before tuning."""
    from hyperflare_recipes.components.linear import QuantizedProjection

    class _DeferredQuantizedProjection(QuantizedProjection):
        def __init__(
            self, source, weight, output, *, session=None, name=None, workspace=None
        ):
            del source, session, name
            self.weight = weight
            self.output = output
            self.bias = None
            self.plan = SimpleNamespace(handle=id(self), selection=None, prepared=None)
            self.quantizer_plan = None
            self.preparation_arena = workspace
            self.workspace_nbytes = None
            self.finalized = False

        def functional(self, *, session, release_weight=False):
            del session, release_weight
            self.output = None
            self.workspace_nbytes = None
            # Mirrors real QuantizedProjection.functional(): registers _finalize_functional on ScratchArena!
            self.preparation_arena.register_finalizer(self._finalize_functional)
            return self

        def _finalize_functional(self):
            self.workspace_nbytes = 64
            self.finalized = True

        def __call__(self, source, output=None, *, weight=None):
            if self.output is None and self.workspace_nbytes is None:
                raise RuntimeError(
                    "functional projection requires preparation before execution"
                )
            w = self.weight if weight is None else weight
            res = F.linear(source, w)
            if output is not None:
                output.copy_(res)
                return output
            return res

    # Exercise BOTH DraftMLP and PreparedMamba with deferred QuantizedProjection on a plain PreparationSession!
    monkeypatch.setattr(dflash, "UnquantizedProjection", _DeferredQuantizedProjection)
    monkeypatch.setattr(dflash, "QuantizedProjection", _DeferredQuantizedProjection)
    monkeypatch.setattr(
        dflash,
        "_draft_projection",
        lambda src,
        w,
        out,
        *,
        session,
        name,
        workspace,
        examples=None,
        example_role=None: _DeferredQuantizedProjection(
            src, w, out, session=session, name=name, workspace=workspace
        ),
    )
    monkeypatch.setattr(dflash, "ConcurrentProjectionChain", _FakeConcurrentChain)
    monkeypatch.setattr(overlap_tuning, "is_sm121_device", lambda dev: True)
    monkeypatch.setattr(overlap_tuning, "active_sm_count_for_device", lambda dev: 48)
    calls, _, _ = _patch_race_harness(
        monkeypatch, winner_fn=lambda geom, cands, default: OVERLAP_SCHEDULE_OVERLAPPED
    )

    hidden, inter, tokens = 16, 32, 32
    weights = (
        torch.randn((inter, hidden), dtype=torch.bfloat16) * 0.1,
        torch.randn((inter, hidden), dtype=torch.bfloat16) * 0.1,
        torch.randn((hidden, inter), dtype=torch.bfloat16) * 0.1,
    )
    arena = ScratchArena("cpu", overlap=True)
    plain_session = _FakeSession(autotune=True)
    mlps = []
    for idx in range(num_blocks):
        mlp = dflash.DraftMLP(
            weights,
            torch.zeros((tokens, hidden), dtype=torch.bfloat16),
            session=plain_session,
            name=f"q_mlp_{idx}",
            workspace=arena,
        )
        mlps.append(mlp)
    for mlp in mlps:
        mlp.functional(session=plain_session)
    assert len(calls) == 0

    # Must NOT raise RuntimeError("functional projection requires preparation before execution")!
    arena.finalize()
    assert len(calls) == 1  # Coalesced across num_blocks!
    for mlp in mlps:
        assert mlp.gate.finalized is True
        assert mlp.up.finalized is True
        assert mlp.down.finalized is True
        assert mlp.overlap_schedule == OVERLAP_SCHEDULE_OVERLAPPED
        assert mlp._overlap_workspace is None
        assert mlp._overlap_owner is None
        assert mlp._overlap_handle is None

    # Repeat for PreparedMamba on a plain PreparationSession with deferred QuantizedProjection.
    _patch_mamba_cpu(monkeypatch, sm121=True, active_sms=48)
    monkeypatch.setattr(mamba, "QuantizedProjection", _DeferredQuantizedProjection)
    monkeypatch.setattr(
        mamba,
        "prepare_projection",
        lambda src,
        w,
        out,
        *,
        session,
        name,
        activation_mode,
        workspace: _DeferredQuantizedProjection(
            src, w, out, session=session, name=name, workspace=workspace
        ),
    )
    arena_m = ScratchArena("cpu", overlap=True)
    plain_m = _FakeSession(autotune=True)
    cfg, mw, state, meta, _, _ = _make_mamba_fixtures(16, 16, mode="decode")
    blks = []
    for idx in range(num_blocks):
        blk = mamba.PreparedMamba(
            mw,
            torch.zeros((16, cfg.hidden), dtype=torch.bfloat16),
            state,
            meta,
            cfg,
            mode="decode",
            session=plain_m,
            name=f"q_mamba_{idx}",
            workspace=arena_m,
        )
        blks.append(blk)
    for blk in blks:
        blk.functional(session=plain_m)
    arena_m.finalize()
    assert len(calls) == 2
    for blk in blks:
        assert blk.input_gate.finalized is True
        assert blk.input_xbc_dt.finalized is True
        assert blk.output.finalized is True
        assert blk.overlap_schedule == OVERLAP_SCHEDULE_OVERLAPPED
        assert blk._overlap_workspace is None
        assert blk._overlap_owner is None
        assert blk._overlap_handle is None


def test_multi_group_catalog_bounded_batching_and_pre_trial_cache_hit(monkeypatch):
    race_calls, compiled_forwards, _ = _patch_race_harness(
        monkeypatch, winner_fn=lambda geom, cands, default: OVERLAP_SCHEDULE_OVERLAPPED
    )
    capture_calls: list[int] = []
    orig_capture = overlap_tuning.capture_forwards

    def counting_capture(forwards, *args, **kwargs):
        capture_calls.append(len(forwards))
        return orig_capture(forwards, *args, **kwargs)

    monkeypatch.setattr(overlap_tuning, "capture_forwards", counting_capture)
    session = _FakeRecordedSession(autotune_effort="default")
    registry = overlap_tuning._session_overlap_registry(session, create=True)
    assert registry is not None

    num_groups = 14
    live_trials = 0
    max_live_trials = 0
    make_trial_calls = 0
    events: list[str] = []
    bound_wave1: dict[int, str] = {}

    def register_mamba_wave(bound_map: dict[int, str]) -> None:
        for group_idx in range(num_groups):
            key = make_projection_overlap_key(
                kind="mamba_input_gate",
                rows=(group_idx % 4) + 1,
                hidden=16,
                signature={"group": group_idx, "mode": "decode"},
                active_sms=48,
            )

            def make_trial_fn(idx=group_idx):
                nonlocal live_trials, max_live_trials, make_trial_calls
                make_trial_calls += 1
                events.append(f"make:{idx}")
                src = torch.zeros((4, 16), dtype=torch.bfloat16)
                out = torch.zeros((4, 16), dtype=torch.bfloat16)
                pat = torch.full((4, 16), 0.1 * (idx + 1), dtype=torch.bfloat16)

                def prepare_state():
                    nonlocal live_trials, max_live_trials
                    live_trials += 1
                    max_live_trials = max(max_live_trials, live_trials)
                    events.append(f"prepare:{idx}")

                def cleanup():
                    nonlocal live_trials
                    live_trials -= 1
                    events.append(f"cleanup:{idx}")

                def build(schedule):
                    return lambda: out.copy_(src)

                return ProjectionOverlapTrial(
                    build_candidate_forward=build,
                    plans=(),
                    output_tensor=out,
                    produce_inputs=(lambda p=pat, s=src: s.copy_(p),),
                    prepare_state=prepare_state,
                    cleanup=cleanup,
                    resident_bytes=285 << 20,
                    numerics="bf16-mamba-gate-overlap-v1",
                )

            registry.register(
                key=key,
                default_schedule=OVERLAP_SCHEDULE_SERIAL,
                make_trial=make_trial_fn,
                apply_schedule=lambda sched, idx=group_idx: bound_map.__setitem__(
                    idx, sched
                ),
                plan_signature=lambda idx=group_idx: f"plan-{idx}",
                numerics="bf16-mamba-gate-overlap-v1",
                estimated_trial_bytes=285 << 20,
            )

    # Wave 1: 14 distinct ~285 MiB Mamba groups exceed the 256 MiB batch budget individually ->
    # must run 1 group per batch, cleaning up each batch BEFORE making/preparing the next!
    register_mamba_wave(bound_wave1)
    report1 = registry.tune(session)
    assert len(report1) == num_groups
    assert make_trial_calls == num_groups
    assert len(capture_calls) == num_groups
    assert capture_calls == [2] * num_groups
    assert len(compiled_forwards) == 2 * num_groups
    assert all(fwd.retired for fwd in compiled_forwards)
    assert len(race_calls) == num_groups
    assert max_live_trials == 1
    assert live_trials == 0
    assert all(bound_wave1[i] == OVERLAP_SCHEDULE_OVERLAPPED for i in range(num_groups))
    for i in range(num_groups - 1):
        assert events.index(f"cleanup:{i}") < events.index(f"make:{i + 1}")
        assert events.index(f"cleanup:{i}") < events.index(f"prepare:{i + 1}")

    # Wave 2: Same 14 distinct groups on the same session -> in-session cache hit BEFORE make_trial()!
    bound_wave2: dict[int, str] = {}
    register_mamba_wave(bound_wave2)
    report2 = registry.tune(session)
    assert len(report2) == num_groups
    assert make_trial_calls == num_groups  # ZERO additional make_trial() calls!
    assert len(capture_calls) == num_groups  # ZERO additional capture_forwards() calls!
    assert len(race_calls) == num_groups  # ZERO additional race_compositions() calls!
    assert all(item["session_cache_hit"] is True for item in report2)
    assert all(bound_wave2[i] == OVERLAP_SCHEDULE_OVERLAPPED for i in range(num_groups))

    # Small groups (6 x 4 MiB) respect custom batch budget (10 MiB -> 3 batches of 2).
    small_live = 0
    small_max_live = 0
    small_session = _FakeRecordedSession(autotune_effort="default")
    small_reg = overlap_tuning._session_overlap_registry(small_session, create=True)
    assert small_reg is not None
    before_caps = len(capture_calls)
    for idx in range(6):
        key = make_projection_overlap_key(
            kind="draft_mlp_up",
            rows=8 + idx,
            hidden=16,
            signature={"group": idx},
            active_sms=48,
        )

        def make_small_trial(i=idx):
            src = torch.zeros((4, 16), dtype=torch.bfloat16)
            out = torch.zeros((4, 16), dtype=torch.bfloat16)
            pat = torch.full((4, 16), 0.1 * (i + 1), dtype=torch.bfloat16)

            def prep():
                nonlocal small_live, small_max_live
                small_live += 1
                small_max_live = max(small_max_live, small_live)

            def clean():
                nonlocal small_live
                small_live -= 1

            return ProjectionOverlapTrial(
                build_candidate_forward=lambda _s: (lambda: out.copy_(src)),
                plans=(),
                output_tensor=out,
                produce_inputs=(lambda p=pat, s=src: s.copy_(p),),
                prepare_state=prep,
                cleanup=clean,
                resident_bytes=4 << 20,
                numerics="bf16-draft-mlp-up-overlap-v1",
            )

        small_reg.register(
            key=key,
            default_schedule=OVERLAP_SCHEDULE_SERIAL,
            make_trial=make_small_trial,
            apply_schedule=lambda _s: None,
            plan_signature=lambda i=idx: f"small-{i}",
            numerics="bf16-draft-mlp-up-overlap-v1",
            estimated_trial_bytes=4 << 20,
        )

    small_report = small_reg.tune(small_session, batch_budget_bytes=10 << 20)
    assert len(small_report) == 6
    assert capture_calls[before_caps:] == [4, 4, 4]
    assert small_max_live == 2
    assert small_live == 0


def test_explicit_coordinator_forwarding_and_mamba_verify_ring_length_key(monkeypatch):
    # 1. Explicit coordinator passed to DraftMLP is forwarded into registry.tune().
    _patch_draft_mlp_cpu(monkeypatch, sm121=True, active_sms=48)
    _patch_race_harness(
        monkeypatch, winner_fn=lambda geom, cands, default: OVERLAP_SCHEDULE_OVERLAPPED
    )
    seen_coordinators = []
    orig_tune = overlap_tuning.ProjectionOverlapTuning.tune

    def spy_tune(self, session, *, coordinator=None, **kwargs):
        seen_coordinators.append(coordinator)
        return orig_tune(self, session, coordinator=None, **kwargs)

    monkeypatch.setattr(overlap_tuning.ProjectionOverlapTuning, "tune", spy_tune)
    explicit_coord = object()
    hidden, inter, tokens = 16, 32, 32
    weights = (
        torch.randn((inter, hidden), dtype=torch.bfloat16) * 0.1,
        torch.randn((inter, hidden), dtype=torch.bfloat16) * 0.1,
        torch.randn((hidden, inter), dtype=torch.bfloat16) * 0.1,
    )
    arena = ScratchArena("cpu", overlap=True)
    session = _FakeRecordedSession(autotune_effort="default")
    mlp = dflash.DraftMLP(
        weights,
        torch.zeros((tokens, hidden), dtype=torch.bfloat16),
        session=session,
        name="coord_mlp",
        workspace=arena,
        coordinator=explicit_coord,
    )
    mlp.functional(session=session)
    session.run_finalizers()
    assert seen_coordinators == [explicit_coord]

    # 2. PreparedMamba verify overlap_key includes ring_length and distinguishes ring lengths.
    _patch_mamba_cpu(monkeypatch, sm121=True, active_sms=48)
    cfg, mw, state, meta, replay, records_short = _make_mamba_fixtures(
        16, 2, mode="verify"
    )
    records_long = tuple(
        torch.zeros(
            (r.shape[0], r.shape[1], r.shape[2] + 4, *r.shape[3:]), dtype=r.dtype
        )
        for r in records_short
    )
    session_m = _FakeRecordedSession(autotune_effort="default")
    arena_m = ScratchArena("cpu", overlap=True)
    m_short = mamba.PreparedMamba(
        mw,
        torch.zeros((16, cfg.hidden), dtype=torch.bfloat16),
        state,
        meta,
        cfg,
        mode="verify",
        session=session_m,
        name="m_short",
        workspace=arena_m,
        coordinator=explicit_coord,
        replay=replay,
        records=records_short,
        verification_width=8,
    )
    m_long = mamba.PreparedMamba(
        mw,
        torch.zeros((16, cfg.hidden), dtype=torch.bfloat16),
        state,
        meta,
        cfg,
        mode="verify",
        session=session_m,
        name="m_long",
        workspace=arena_m,
        coordinator=explicit_coord,
        replay=replay,
        records=records_long,
        verification_width=8,
    )
    assert m_short._overlap_handle is not None and m_long._overlap_handle is not None
    import json

    sig_short = json.loads(m_short._overlap_handle.key.signature)
    sig_long = json.loads(m_long._overlap_handle.key.signature)
    assert sig_short["ring_length"] == int(records_short[0].shape[2])
    assert sig_long["ring_length"] == int(records_long[0].shape[2])
    assert m_short._overlap_handle.key != m_long._overlap_handle.key


def test_schedule_callback_validates_target_before_setting_coordinator_and_rejects_conflict():
    registry = overlap_tuning.ProjectionOverlapTuning()
    coord_a = object()
    coord_b = object()
    plain_session = _FakeSession(autotune=True)

    # Invalid target (plain session + workspace=None) must raise TypeError WITHOUT mutating _coordinator.
    with pytest.raises(TypeError, match="RecordedPreparationSession or ScratchArena"):
        registry.schedule_callback(plain_session, workspace=None, coordinator=coord_a)
    assert registry._coordinator is None
    assert registry._total_callbacks == 0

    # Valid registration sets _coordinator; conflicting coordinator raises ValueError without incrementing.
    rec_session = _FakeRecordedSession(autotune_effort="default")
    registry.schedule_callback(rec_session, coordinator=coord_a)
    assert registry._coordinator is coord_a
    assert registry._total_callbacks == 1
    with pytest.raises(ValueError, match="conflicting coordinators"):
        registry.schedule_callback(rec_session, coordinator=coord_b)
    assert registry._coordinator is coord_a
    assert registry._total_callbacks == 1


def test_draft_mlp_overlap_key_includes_world_size(monkeypatch):
    import json

    _patch_draft_mlp_cpu(monkeypatch, sm121=True, active_sms=48)
    hidden, inter, tokens = 16, 32, 32
    weights = (
        torch.randn((inter, hidden), dtype=torch.bfloat16) * 0.1,
        torch.randn((inter, hidden), dtype=torch.bfloat16) * 0.1,
        torch.randn((hidden, inter), dtype=torch.bfloat16) * 0.1,
    )
    arena = ScratchArena("cpu", overlap=True)
    s1 = _FakeRecordedSession(autotune_effort="default")
    mlp1 = dflash.DraftMLP(
        weights,
        torch.zeros((tokens, hidden), dtype=torch.bfloat16),
        session=s1,
        name="ws1",
        workspace=arena,
    )
    s2 = _FakeRecordedSession(autotune_effort="default")
    coord2 = SimpleNamespace(ranks=(0, 1))
    mlp2 = dflash.DraftMLP(
        weights,
        torch.zeros((tokens, hidden), dtype=torch.bfloat16),
        session=s2,
        name="ws2",
        workspace=arena,
        coordinator=coord2,
    )
    assert mlp1._overlap_handle is not None and mlp2._overlap_handle is not None
    assert json.loads(mlp1._overlap_handle.key.signature)["world_size"] == 1
    assert json.loads(mlp2._overlap_handle.key.signature)["world_size"] == 2
    assert mlp1._overlap_handle.key != mlp2._overlap_handle.key


def test_multi_rank_alignment_divergent_plans_active_sms_and_session_cache(monkeypatch):
    import json
    import threading
    import torch.distributed as dist
    from b12x.preparation import FrozenMapping
    from ignition.preparation.composition_tuning import _CONTRACT

    gather_lock = threading.Lock()
    gather_ready = threading.Barrier(2)
    gather_slot: list[object] = [None, None]
    same_slot: list[object] = [None, None]

    def fake_all_gather_object(output_list, obj, group=None):
        rank = group["rank"]
        with gather_lock:
            gather_slot[rank] = obj
        gather_ready.wait()
        output_list[0] = gather_slot[0]
        output_list[1] = gather_slot[1]
        gather_ready.wait()

    monkeypatch.setattr(dist, "all_gather_object", fake_all_gather_object)

    class _TwoRankCoordinator:
        def __init__(self, rank: int, trace: list[tuple[str, object]]):
            self.rank = rank
            self.ranks = (0, 1)
            self.group = {"rank": rank}
            self.trace = trace

        def barrier(self, name: str, ranks) -> None:
            self.trace.append(("barrier", name))
            gather_ready.wait()

        def same_on_every_rank(self, value) -> bool:
            self.trace.append(("same", value))
            with gather_lock:
                same_slot[self.rank] = value
            gather_ready.wait()
            ok = same_slot[0] == same_slot[1]
            gather_ready.wait()
            return ok

    per_rank_race_geoms: dict[int, list[dict[str, object]]] = {0: [], 1: []}
    per_rank_collective_sigs: dict[int, list[dict[str, object]]] = {0: [], 1: []}
    per_rank_race_idx: dict[int, int] = {0: 0, 1: 0}

    _patch_race_harness(
        monkeypatch, winner_fn=lambda geom, cands, default: OVERLAP_SCHEDULE_OVERLAPPED
    )
    orig_race = overlap_tuning.race_compositions

    def spy_race(
        candidates,
        *,
        operation,
        geometry,
        numerics,
        workload,
        default,
        session,
        coordinator,
        cache_policy,
        resident_bytes=0,
        race_session=None,
    ):
        rank = coordinator.rank
        call_idx = per_rank_race_idx[rank]
        per_rank_race_idx[rank] += 1
        per_rank_race_geoms[rank].append(dict(geometry))
        query = FrozenMapping(
            dict(
                operation=operation,
                geometry=geometry,
                numerics=numerics,
                workload=workload,
                default=default,
                catalog={name: f"cat-{name}" for name in candidates},
            )
        )
        per_rank_collective_sigs[rank].append(_CONTRACT.collective_signature(query))
        res = orig_race(
            candidates,
            operation=operation,
            geometry=geometry,
            numerics=numerics,
            workload=workload,
            default=default,
            session=session,
            coordinator=coordinator,
            cache_policy=cache_policy,
            resident_bytes=resident_bytes,
            race_session=race_session,
        )
        winner = (
            OVERLAP_SCHEDULE_OVERLAPPED
            if call_idx % 2 == 0
            else OVERLAP_SCHEDULE_SERIAL
        )
        res["implementation"] = winner
        return res

    monkeypatch.setattr(overlap_tuning, "race_compositions", spy_race)

    orig_capture = overlap_tuning.capture_forwards
    per_rank_captures: dict[int, list[tuple[str, ...]]] = {0: [], 1: []}

    def spy_capture(forwards, signatures, *, coordinator=None, **kwargs):
        if coordinator is not None:
            per_rank_captures[coordinator.rank].append(tuple(sorted(forwards.keys())))
        return orig_capture(forwards, signatures, coordinator=coordinator, **kwargs)

    monkeypatch.setattr(overlap_tuning, "capture_forwards", spy_capture)

    traces: dict[int, list[tuple[str, object]]] = {0: [], 1: []}
    make_counts: dict[int, int] = {0: 0, 1: 0}
    bound_w1: dict[int, dict[int, str]] = {0: {}, 1: {}}
    bound_w2: dict[int, dict[int, str]] = {0: {}, 1: {}}
    bound_w3: dict[int, dict[int, str]] = {0: {}, 1: {}}
    errors: list[BaseException] = []

    def run_rank(rank: int) -> None:
        try:
            session = _FakeRecordedSession(autotune_effort="default")
            coord = _TwoRankCoordinator(rank, traces[rank])
            registry = overlap_tuning._session_overlap_registry(session, create=True)
            assert registry is not None

            active_sms = 48 if rank == 0 else 44
            plan_sigs = ("p0", "p0") if rank == 0 else ("p0", "p1")

            def register_wave(bound_map: dict[int, str]) -> None:
                for idx in range(2):
                    key = make_projection_overlap_key(
                        kind="mamba_input_gate",
                        rows=16,
                        hidden=16,
                        signature={"mode": "decode", "layer_kind": "split"},
                        active_sms=active_sms,
                    )

                    def make_trial_fn(i=idx):
                        make_counts[rank] += 1
                        src = torch.zeros((4, 16), dtype=torch.bfloat16)
                        out = torch.zeros((4, 16), dtype=torch.bfloat16)
                        pat = torch.full((4, 16), 0.1 * (i + 1), dtype=torch.bfloat16)
                        return ProjectionOverlapTrial(
                            build_candidate_forward=lambda _s: (lambda: out.copy_(src)),
                            plans=(),
                            output_tensor=out,
                            produce_inputs=(lambda p=pat, s=src: s.copy_(p),),
                            resident_bytes=285 << 20,
                            numerics="bf16-mamba-gate-overlap-v1",
                        )

                    registry.register(
                        key=key,
                        default_schedule=OVERLAP_SCHEDULE_SERIAL,
                        make_trial=make_trial_fn,
                        apply_schedule=lambda sched, i=idx: bound_map.__setitem__(
                            i, sched
                        ),
                        plan_signature=lambda ps=plan_sigs[idx]: ps,
                        numerics="bf16-mamba-gate-overlap-v1",
                        estimated_trial_bytes=285 << 20,
                    )

            key0 = make_projection_overlap_key(
                kind="mamba_input_gate",
                rows=16,
                hidden=16,
                signature={"mode": "decode", "layer_kind": "split"},
                active_sms=active_sms,
            )
            group0_identity = json.dumps(
                {
                    "geom": [key0.kind, key0.rows, key0.hidden, key0.signature],
                    "active_sms": [48, 44],
                    "plans": ["p0", "p0"],
                },
                sort_keys=True,
            )
            dist_key0 = overlap_tuning._overlap_session_cache_key(
                key0,
                overlap_tuning.OVERLAP_SCHEDULES,
                cache_policy="cold",
                numerics="bf16-mamba-gate-overlap-v1",
                rtol=overlap_tuning.DEFAULT_OVERLAP_RTOL,
                atol=overlap_tuning.DEFAULT_OVERLAP_ATOL,
                plan_digest="p0",
                group_identity=group0_identity,
            )
            if rank == 0:
                overlap_tuning._session_overlap_cache(session)[dist_key0] = {
                    "implementation": OVERLAP_SCHEDULE_SERIAL,
                    "source": "cached",
                    "cache_hits": 1,
                    "benchmarked_candidates": 0,
                    "rejected_candidates": 0,
                    "coverage": {},
                }

            # Wave 1: Group 0 -> OVERLAPPED, Group 1 -> SERIAL; Group 1 MUST NOT overwrite Group 0 on rank 0!
            register_wave(bound_w1[rank])
            rep1 = registry.tune(session, coordinator=coord)
            assert len(rep1) == 2

            # Wave 2: Both ranks hit distinct cross-rank cache keys -> 0 make_trial() calls and identical bindings!
            before_makes = make_counts[rank]
            register_wave(bound_w2[rank])
            rep2 = registry.tune(session, coordinator=coord)
            assert len(rep2) == 2
            assert make_counts[rank] == before_makes
            assert all(item["session_cache_hit"] is True for item in rep2)

            # Wave 3: Tamper rank 0 Group 0 cached implementation to SERIAL while rank 1 has OVERLAPPED ->
            # cache disagreement forces BOTH ranks to re-race Group 0 while skipping Group 1!
            if rank == 0:
                overlap_tuning._session_overlap_cache(session)[dist_key0][
                    "implementation"
                ] = OVERLAP_SCHEDULE_SERIAL
            register_wave(bound_w3[rank])
            rep3 = registry.tune(session, coordinator=coord)
            assert len(rep3) == 2
            assert rep3[0]["session_cache_hit"] is False
            assert rep3[1]["session_cache_hit"] is True
        except BaseException as exc:
            errors.append(exc)

    threads = [threading.Thread(target=run_rank, args=(r,)) for r in (0, 1)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=15)
        assert not t.is_alive(), "multi-rank alignment test deadlocked!"
    assert not errors, errors

    assert len(per_rank_captures[0]) == 3
    assert per_rank_captures[0] == per_rank_captures[1]
    assert traces[0] == traces[1]
    assert make_counts == {0: 3, 1: 3}
    assert per_rank_race_geoms[0] == per_rank_race_geoms[1]
    assert all(g["active_sms"] == [48, 44] for g in per_rank_race_geoms[0])
    assert per_rank_collective_sigs[0] == per_rank_collective_sigs[1]
    expected = {0: OVERLAP_SCHEDULE_OVERLAPPED, 1: OVERLAP_SCHEDULE_SERIAL}
    assert bound_w1[0] == bound_w1[1] == expected
    assert bound_w2[0] == bound_w2[1] == expected
    assert bound_w3[0] == bound_w3[1] == expected
