# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""GLM prefill transport trials share one Ignition capture stream."""

from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch

from ignition.preparation.capture import _register_captured_graph
from ignition.preparation.runtime_core import RecordedExportGraph
from hyperflare_recipes.recipes.glm53 import selection_tuning as tuning
from hyperflare_recipes.recipes.glm53.dcp import ContextParallel, ContextShards, PreparedContextGather


@pytest.mark.parametrize("fail_holdout", [False, True])
def test_transport_trials_release_siblings_before_retiring_forwards(monkeypatch, fail_holdout):
    events = []
    coordinator = SimpleNamespace(ranks=tuple(range(4)), barrier=lambda *args: None)
    context = ContextParallel(ContextShards.on(0, 4, "cpu"), None, None, coordinator)
    registry = tuning.ContextGatherTuning(context)
    gather = SimpleNamespace(positions=4096, window=1024, plans=lambda kind: (), bind=events.append)
    registry.register(gather)
    kinds = PreparedContextGather.IMPLEMENTATIONS

    def validate():
        if fail_holdout:
            raise AssertionError("holdout mismatch")

    fixture = SimpleNamespace(operation=gather, forwards=dict.fromkeys(kinds), holdout_indices=(1,),
        produce=lambda index: None, reset=lambda: None, validate=validate,
        shared=SimpleNamespace(close=lambda: events.append("closed")))
    trials = SimpleNamespace(tune=lambda **kw: None)
    monkeypatch.setattr(tuning, "trial_session", lambda *args, **kw: nullcontext(trials))
    monkeypatch.setattr(tuning, "_Fixture", lambda *args: fixture)
    monkeypatch.setattr(registry, "_race", lambda *args: {"implementation": "ring"})
    monkeypatch.setattr(torch.cuda, "Stream", lambda device: object())
    monkeypatch.setattr(torch.cuda, "graph_pool_handle", object)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device: None)

    # Keep references so garbage collection cannot stand in for explicit graph reset.
    recorder = SimpleNamespace(release_template=events.append)
    graphs = {kind: RecordedExportGraph(recorder, i, None, ()) for i, kind in enumerate(kinds, 1)}

    def capture(forwards, signatures, *, device, stream, **kwargs):
        for name in forwards:
            _register_captured_graph(graphs[name], name=name, device=device, stream=stream)
        return graphs.copy(), {name: Forward() for name in forwards}

    class Forward:
        def __call__(self):
            events.append("holdout")

        def retire_after_capture(self):
            assert all(graph.recorded == 0 for graph in graphs.values())
            events.append("retired")

    monkeypatch.setattr(tuning, "capture_forwards", capture)
    if fail_holdout:
        with pytest.raises(AssertionError, match="holdout mismatch"):
            registry.tune(None)
    else:
        assert registry.tune(None)["implementation"] == "ring"
    assert sorted(event for event in events if isinstance(event, int)) == list(range(1, len(kinds) + 1))
    assert events[events.index("retired"):] == ["retired"] * len(kinds) + ["closed"]
