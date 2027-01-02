# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Multi-GPU two-polarity graph_pool_handle device-scoping tests for GLM-5.3 and Nemotron-H tuning."""

from __future__ import annotations

from contextlib import contextmanager
from types import SimpleNamespace

import pytest
import torch

from hyperflare_recipes.recipes.glm53 import selection_tuning as glm53_tuning
from hyperflare_recipes.recipes.nemotron_h import overlap_tuning as nh_tuning


class _MultiOrdinalCudaEnv:
    """Simulated multi-GPU CUDA environment tracking torch.cuda.device and graph_pool_handle."""

    def __init__(
        self,
        monkeypatch: pytest.MonkeyPatch,
        *,
        ambient: int = 0,
        device_count: int = 2,
        fail_out_of_range: bool = False,
    ):
        self.active = ambient
        self.device_count = device_count
        self.enters: list[int] = []
        self.pool_devices: list[int] = []

        @contextmanager
        def _fake_device(dev):
            idx = self._resolve(dev)
            if fail_out_of_range and not (0 <= idx < self.device_count):
                raise RuntimeError(f"CUDA error: invalid device ordinal {idx}")
            prev = self.active
            self.active = idx
            self.enters.append(idx)
            try:
                yield
            finally:
                self.active = prev

        monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
        monkeypatch.setattr(torch.cuda, "device_count", lambda: self.device_count)
        monkeypatch.setattr(torch.cuda, "current_device", lambda: self.active)
        monkeypatch.setattr(torch.cuda, "device", _fake_device)
        monkeypatch.setattr(torch.cuda, "synchronize", lambda _dev=None: None)
        monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
        monkeypatch.setattr(
            torch.cuda,
            "Stream",
            lambda device=None: SimpleNamespace(device=device),
        )
        monkeypatch.setattr(
            torch.cuda,
            "graph_pool_handle",
            lambda: self.pool_devices.append(self.active) or ("pool", self.active),
        )

    def _resolve(self, dev) -> int:
        if dev is None:
            return self.active
        if isinstance(dev, int) and not isinstance(dev, bool):
            return dev
        parsed = torch.device(dev)
        if parsed.type != "cuda":
            raise AssertionError(f"unexpected non-CUDA device: {parsed!r}")
        return self.active if parsed.index is None else int(parsed.index)


class _FakeCudaOutput:
    """Minimal CUDA-device-tagged tensor wrapper delegating math/clone to a CPU tensor."""

    def __init__(self, data: torch.Tensor, device: torch.device):
        self._data = data
        self.device = device
        self.shape = data.shape
        self.dtype = data.dtype

    def clone(self) -> torch.Tensor:
        return self._data.clone()

    def copy_(self, other: torch.Tensor) -> None:
        self._data.copy_(other)

    def fill_(self, value: float) -> _FakeCudaOutput:
        self._data.fill_(value)
        return self


def _make_overlap_trial(
    device: torch.device,
    *,
    tag: str,
) -> nh_tuning.ProjectionOverlapTrial:
    out_cpu = torch.ones((4, 8), dtype=torch.bfloat16)
    out = _FakeCudaOutput(out_cpu, device)

    def _build(_schedule: str):
        def _run() -> None:
            out.copy_(torch.ones((4, 8), dtype=torch.bfloat16))

        return _run

    return nh_tuning.ProjectionOverlapTrial(
        build_candidate_forward=_build,
        plans=(),
        output_tensor=out,
        produce_inputs=(lambda: None, lambda: None),
        holdout_producers=(lambda: None,),
        numerics=f"bf16-{tag}",
    )


def _patch_overlap_capture_and_race(monkeypatch: pytest.MonkeyPatch, captured_pools: list[tuple[torch.device, object]]):
    @contextmanager
    def _fake_race_session(_session, *, coordinator, cache_policy):
        del coordinator
        yield SimpleNamespace(cache_policy=cache_policy)

    def _fake_capture(forwards, signatures, *, session, device, stream, pool, coordinator, **kwargs):
        del signatures, session, stream, coordinator, kwargs
        captured_pools.append((device, pool))
        compiled = {}
        graphs = {}
        for name, fn in forwards.items():
            class _CallableCompiled:
                def __init__(self, _fn, _name):
                    self._fn = _fn
                    self.execution_identity = f"id:{_name}"

                def __call__(self):
                    return self._fn()

                def retire_after_capture(self):
                    return None

            compiled[name] = _CallableCompiled(fn, name)
            graphs[name] = SimpleNamespace(name=name)
        return graphs, compiled

    def _fake_race(candidates, *, default, **_kwargs):
        return {
            "implementation": default,
            "source": "benchmarked",
            "cache_hits": 0,
            "benchmarked_candidates": len(candidates),
            "rejected_candidates": 0,
            "coverage": {},
        }

    real_validate = nh_tuning.validate_overlap_output_close
    monkeypatch.setattr(nh_tuning, "composition_race_session", _fake_race_session)
    monkeypatch.setattr(nh_tuning, "capture_forwards", _fake_capture)
    monkeypatch.setattr(nh_tuning, "reset_captured_graphs", lambda graphs, **_kw: graphs.clear())
    monkeypatch.setattr(nh_tuning, "race_compositions", _fake_race)
    monkeypatch.setattr(nh_tuning, "pdl_compile_options", lambda _dev: {})
    monkeypatch.setattr(
        nh_tuning,
        "validate_overlap_output_close",
        lambda out, stats, **kw: real_validate(out._data if isinstance(out, _FakeCudaOutput) else out, stats, **kw),
    )


@pytest.mark.parametrize(("ambient", "target"), [(0, 1), (1, 0)])
def test_glm53_selection_tuning_scopes_graph_pool_handle_both_polarities(monkeypatch, ambient, target):
    env = _MultiOrdinalCudaEnv(monkeypatch, ambient=ambient)
    target_dev = torch.device("cuda", target)
    captured_pools: list[tuple[torch.device, object]] = []

    @contextmanager
    def _fake_trial_session(_session, *, device, coordinator):
        del device, coordinator
        yield SimpleNamespace(tune=lambda show_progress=False: None)

    class _FakeFixture:
        def __init__(self, _positions, _window, _context, _trials):
            self.operation = SimpleNamespace()
            self.forwards = {"pull": lambda: None, "ring": lambda: None}
            self.holdout_indices = ()
            self.shared = SimpleNamespace(close=lambda: None)

        def produce(self, _index):
            return None

        def reset(self):
            return None

        def validate(self):
            return None

    def _fake_capture(forwards, signatures, *, session, device, stream, pool, coordinator, **kwargs):
        del signatures, session, stream, coordinator, kwargs
        captured_pools.append((device, pool))
        compiled = {
            name: SimpleNamespace(retire_after_capture=lambda: None)
            for name in forwards
        }
        graphs = {name: SimpleNamespace(name=name) for name in forwards}
        return graphs, compiled

    monkeypatch.setattr(glm53_tuning, "trial_session", _fake_trial_session)
    monkeypatch.setattr(glm53_tuning, "_Fixture", _FakeFixture)
    monkeypatch.setattr(glm53_tuning, "capture_forwards", _fake_capture)
    monkeypatch.setattr(glm53_tuning, "reset_captured_graphs", lambda graphs, **_kw: graphs.clear())
    monkeypatch.setattr(glm53_tuning, "pdl_compile_options", lambda _dev: {})

    coordinator = SimpleNamespace(ranks=(0, 1), barrier=lambda *_a, **_kw: None)
    context = SimpleNamespace(
        selection_tuning=None,
        coordinator=coordinator,
        shards=SimpleNamespace(index=SimpleNamespace(device=target_dev)),
    )
    tuner = glm53_tuning.ContextGatherTuning(context)
    bound: list[str] = []
    gather = SimpleNamespace(positions=64, window=32, bind=lambda impl: bound.append(impl))
    tuner.gathers.append(gather)
    monkeypatch.setattr(tuner, "_identities", lambda _op: ())
    monkeypatch.setattr(tuner, "_race", lambda _fixture, _compiled, _trials: {"implementation": "pull"})

    result = tuner.tune(SimpleNamespace())
    assert result["implementation"] == "pull"
    assert bound == ["pull"]
    assert env.pool_devices == [target]
    assert captured_pools == [(target_dev, ("pool", target))]
    assert env.active == ambient


@pytest.mark.parametrize(("ambient", "target"), [(0, 1), (1, 0)])
def test_nemotron_h_select_projection_overlap_scopes_graph_pool_handle_both_polarities(monkeypatch, ambient, target):
    env = _MultiOrdinalCudaEnv(monkeypatch, ambient=ambient)
    target_dev = torch.device("cuda", target)
    captured_pools: list[tuple[torch.device, object]] = []
    _patch_overlap_capture_and_race(monkeypatch, captured_pools)

    session = SimpleNamespace(
        autotune=True,
        autotune_effort="default",
        _coordinator=None,
        tuning_replica=None,
        device=SimpleNamespace(ordinal=target),
        cache_dir=None,
        namespace={},
    )
    key = nh_tuning.make_projection_overlap_key(
        kind="draft_mlp_up",
        rows=4,
        hidden=8,
        signature={"intermediate": 8},
        active_sms=48,
    )
    trial = _make_overlap_trial(target_dev, tag=f"single-{target}")
    result = nh_tuning.select_projection_overlap(
        key=key,
        default_schedule=nh_tuning.OVERLAP_SCHEDULE_SERIAL,
        session=session,
        trial=trial,
        _plan_digest=f"digest-{ambient}-{target}",
    )
    assert result["implementation"] == nh_tuning.OVERLAP_SCHEDULE_SERIAL
    assert env.pool_devices == [target]
    assert captured_pools == [(target_dev, ("pool", target))]
    assert env.active == ambient


@pytest.mark.parametrize("ambient", [0, 1])
def test_nemotron_h_batched_overlap_tuning_scopes_graph_pool_handle_per_device(monkeypatch, ambient):
    env = _MultiOrdinalCudaEnv(monkeypatch, ambient=ambient)
    captured_pools: list[tuple[torch.device, object]] = []
    _patch_overlap_capture_and_race(monkeypatch, captured_pools)

    session = SimpleNamespace(
        autotune=True,
        autotune_effort="default",
        _coordinator=None,
        tuning_replica=None,
        device=SimpleNamespace(ordinal=ambient),
        cache_dir=None,
        namespace={},
        lock_gpu_clocks=False,
    )
    dev0 = torch.device("cuda", 0)
    dev1 = torch.device("cuda", 1)
    registry = nh_tuning.ProjectionOverlapTuning()
    bound: list[tuple[int, str]] = []

    for ordinal, dev in ((0, dev0), (1, dev1)):
        key = nh_tuning.make_projection_overlap_key(
            kind="draft_mlp_up",
            rows=4 + ordinal,
            hidden=8,
            signature={"intermediate": 8, "ordinal": ordinal},
            active_sms=48,
        )
        registry.register(
            key=key,
            default_schedule=nh_tuning.OVERLAP_SCHEDULE_SERIAL,
            plan_signature=lambda o=ordinal: f"batch-digest-{o}",
            make_trial=lambda d=dev, o=ordinal: _make_overlap_trial(d, tag=f"batch-{o}"),
            apply_schedule=lambda impl, o=ordinal: bound.append((o, impl)),
        )

    report = registry.tune(session)
    assert len(report) == 2
    assert bound == [(0, nh_tuning.OVERLAP_SCHEDULE_SERIAL), (1, nh_tuning.OVERLAP_SCHEDULE_SERIAL)]
    assert env.pool_devices == [0, 1]
    assert captured_pools == [(dev0, ("pool", 0)), (dev1, ("pool", 1))]
    assert env.active == ambient


def test_tuning_graph_pool_handle_safe_on_simulated_single_gpu_host(monkeypatch):
    """Out-of-range mocked cuda:1 ordinal falls back to nullcontext on a 1-GPU CUDA host."""
    env = _MultiOrdinalCudaEnv(monkeypatch, ambient=0, device_count=1, fail_out_of_range=True)
    captured_pools: list[tuple[torch.device, object]] = []
    _patch_overlap_capture_and_race(monkeypatch, captured_pools)

    session = SimpleNamespace(
        autotune=True,
        autotune_effort="default",
        _coordinator=None,
        tuning_replica=None,
        device=SimpleNamespace(ordinal=1),
        cache_dir=None,
        namespace={},
    )
    key = nh_tuning.make_projection_overlap_key(
        kind="draft_mlp_up",
        rows=4,
        hidden=8,
        signature={"intermediate": 8},
        active_sms=48,
    )
    trial = _make_overlap_trial(torch.device("cuda", 1), tag="single-gpu-host")
    result = nh_tuning.select_projection_overlap(
        key=key,
        default_schedule=nh_tuning.OVERLAP_SCHEDULE_SERIAL,
        session=session,
        trial=trial,
        _plan_digest="digest-1gpu",
    )
    assert result["implementation"] == nh_tuning.OVERLAP_SCHEDULE_SERIAL
    assert env.enters == []
    assert env.pool_devices == [0]
    assert env.active == 0
