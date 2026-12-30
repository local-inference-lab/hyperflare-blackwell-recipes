# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Check shared capture streams and the owners released after their graphs."""

import ast
from contextlib import nullcontext
import gc
import os
from pathlib import Path
from types import SimpleNamespace
import weakref

import pytest
import torch

from ignition.preparation import capture
from ignition.preparation.runtime_core import RecordedExportGraph
from hyperflare_recipes.components import capture_cleanup
from hyperflare_recipes.components.tiered_moe_offload import TieredMoeAttachment
from hyperflare_recipes.recipes.deepseek41 import bootstrap as deepseek_bootstrap
from hyperflare_recipes.recipes.glm53 import bootstrap as glm_bootstrap
from hyperflare_recipes.recipes.glm54 import bootstrap as glm54_bootstrap
from hyperflare_recipes.recipes.kimi3 import bootstrap as kimi_bootstrap
from hyperflare_recipes.recipes.kimi3 import row_reductions
from hyperflare_recipes.recipes.kimi31 import selection_tuning, slot_tuning
from hyperflare_recipes.recipes.kimi31.local_slots import SlotGeometry
from hyperflare_recipes.recipes.mistral5 import bootstrap as mistral_bootstrap
from hyperflare_recipes.recipes.qwen38 import bootstrap as qwen_bootstrap


class _Owner:
    def __init__(self, name, events):
        self.name = name
        self.events = events

    def close(self):
        self.events.append(self.name)


@pytest.fixture
def stream_log(monkeypatch):
    stream, events = object(), []
    monkeypatch.setattr(capture_cleanup, "_undrained_preparations", [])

    def synchronize(device):
        # A holdout barrier must not count as the drain inside the reset reservation.
        key = capture._capture_stream_key(device, stream)
        events.append(("drain" if key in capture._resetting_streams else "sync", device))

    monkeypatch.setattr(torch.cuda, "synchronize", synchronize)
    monkeypatch.setattr(torch.cuda, "Stream", lambda device: stream)
    monkeypatch.setattr(torch.cuda, "graph_pool_handle", object)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    return stream, events


def _siblings(names, device, stream, events):
    recorder = SimpleNamespace(release_template=events.append)
    graphs = {name: RecordedExportGraph(recorder, i, None, ()) for i, name in enumerate(names, 1)}
    for name, graph in graphs.items():
        capture._register_captured_graph(graph, name=name, device=device, stream=stream)
    with pytest.raises(capture._SiblingResetRejected, match="live sibling"):
        next(iter(graphs.values())).reset()
    return graphs


@pytest.mark.parametrize("export", [False, True])
def test_memory_trials_release_the_stream_before_returning_cache_blocks(monkeypatch, stream_log, export):
    stream, events = stream_log
    device = torch.device("cuda:2")
    held = {}

    def capture_trials(forwards, signatures, *, device, stream, **kwargs):
        held.update(_siblings(forwards, device, stream, events))
        return held.copy(), {}

    monkeypatch.setattr(glm_bootstrap, "capture_forwards", capture_trials)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: events.append("cache"))
    trials = glm_bootstrap._capture_trial_graphs(
        {"decode": None, "prefill": None}, {}, session=None, device=device, stream=stream,
        graph_pool=None, collective=None, coordinator=None, progress=None, core_storage=object() if export else None,
    )
    glm_bootstrap._release_trial_graphs(trials, device=device)
    assert not trials
    assert events == (["cache"] if export else [("drain", device), 1, 2, "cache"])
    assert all(graph.recorded == 0 for graph in held.values())


@pytest.mark.parametrize("captured", [False, True])
def test_failed_preparation_drains_before_closing_owners(stream_log, captured):
    stream, events = stream_log
    device = torch.device("cuda:3")
    graphs = _siblings(("decode", "prefill"), device, stream, events) if captured else {}

    def owner(name):
        return SimpleNamespace(close=lambda: events.append(name))

    qwen_bootstrap._close_failed_preparation(
        graphs, device=device, tiered=owner("tiered"), session=owner("session"),
        grammar_delivery=owner("grammar") if captured else None, export_table=owner("table"),
    )
    if captured:
        assert events == [("drain", device), 1, 2, "tiered", "session", "grammar", "table"]
    else:
        assert events == [("sync", device), "tiered", "session", "table"]


@pytest.mark.parametrize("bootstrap", [deepseek_bootstrap, kimi_bootstrap], ids=["deepseek41", "kimi3"])
@pytest.mark.parametrize("captured", [False, True])
def test_failed_preparation_drains_before_closing_grammar_and_tiered(stream_log, bootstrap, captured):
    stream, events = stream_log
    device = torch.device("cuda:3")
    graphs = _siblings(("decode", "prefill"), device, stream, events) if captured else {}
    grammar = SimpleNamespace(close=lambda: events.append("grammar"))
    tiered = SimpleNamespace(close=lambda: events.append("tiered"))
    extra = {}
    if bootstrap is deepseek_bootstrap and captured:
        extra["repack_tuning_graphs"] = {"repack": SimpleNamespace(graph=graphs.pop("prefill"))}

    bootstrap._close_failed_preparation(graphs, device=device, grammar_delivery=grammar, tiered=tiered, **extra)
    teardown = [("drain", device), 1, 2] if captured else [("sync", device)]
    assert events == [*teardown, "grammar", "tiered"]


@pytest.mark.parametrize("bootstrap", [deepseek_bootstrap, kimi_bootstrap, qwen_bootstrap],
                         ids=["deepseek41", "kimi3", "qwen38"])
@pytest.mark.parametrize("captured", [False, True])
def test_unconfirmed_drain_keeps_graphs_and_owners_live(monkeypatch, stream_log, bootstrap, captured):
    stream, events = stream_log
    device = torch.device("cuda:1")
    graphs = _siblings(("decode", "prefill"), device, stream, events) if captured else {}
    owner = SimpleNamespace(close=lambda: events.append("closed"))
    extra = {"session": owner, "export_table": owner} if bootstrap is qwen_bootstrap else {}

    def fail_drain(device):
        raise RuntimeError("drain failed")

    with monkeypatch.context() as patch:
        patch.setattr(torch.cuda, "synchronize", fail_drain)
        with pytest.raises(RuntimeError, match="drain failed"):
            bootstrap._close_failed_preparation(graphs, device=device, tiered=owner, grammar_delivery=owner, **extra)
    assert not events
    capture.reset_captured_graphs(graphs, drain_device=device)
    assert events == ([("drain", device), 1, 2] if captured else [("sync", device)])


def _fail_drain(monkeypatch, events):
    def synchronize(device):
        events.append(("failed drain", device))
        raise RuntimeError("drain failed")

    monkeypatch.setattr(torch.cuda, "synchronize", synchronize)


@pytest.mark.parametrize("drain_fails", [False, True])
def test_deepseek_rank_closes_dcp_only_after_drain(monkeypatch, stream_log, drain_fails):
    stream, events = stream_log
    device = torch.device("cuda:1")
    graphs = _siblings(("decode", "prefill"), device, stream, events)
    refs = []

    def fail_rank(snapshot, config, *, _dcp_cleanup, **kwargs):
        subgroup = _Owner("subgroup", events)
        gather = _Owner("gather", events)
        refs.extend((weakref.ref(subgroup), weakref.ref(gather)))
        _dcp_cleanup.extend((deepseek_bootstrap._ProcessGroupCloser([subgroup]), gather))
        deepseek_bootstrap._close_failed_preparation(
            graphs, device=device, grammar_delivery=None, tiered=_Owner("tiered", events), dcp_cleanup=_dcp_cleanup,
        )
        raise RuntimeError("preparation failed")

    monkeypatch.setattr(deepseek_bootstrap, "_prepare_rank_impl", fail_rank)
    monkeypatch.setattr(torch.distributed, "destroy_process_group", lambda pg: events.append("destroy"))
    with monkeypatch.context() as patch:
        if drain_fails:
            _fail_drain(patch, events)
        with pytest.raises(RuntimeError, match="drain failed" if drain_fails else "preparation failed"):
            deepseek_bootstrap.prepare_rank(".", SimpleNamespace(autotune_effort="off"), rank=0, group=object())
    if drain_fails:
        gc.collect()
        assert all(ref() is not None for ref in refs)
        assert events == [("failed drain", device)]
        capture.reset_captured_graphs(graphs, drain_device=device)
    else:
        assert events == [("drain", device), 1, 2, "tiered", "gather", "destroy"]


@pytest.mark.parametrize("drain_fails", [False, True])
def test_deepseek_outer_handler_drains_before_closing_dcp(monkeypatch, stream_log, drain_fails):
    _, events = stream_log
    device = torch.device("cuda:1")
    refs = []

    def fail_outside_capture(snapshot, config, *, _dcp_cleanup, **kwargs):
        subgroup = _Owner("subgroup", events)
        gather = _Owner("gather", events)
        refs.extend((weakref.ref(subgroup), weakref.ref(gather)))
        _dcp_cleanup.extend((deepseek_bootstrap._ProcessGroupCloser([subgroup]), gather))
        raise RuntimeError("outer failure")

    monkeypatch.setattr(deepseek_bootstrap, "_prepare_rank_impl", fail_outside_capture)
    monkeypatch.setattr(torch.distributed, "destroy_process_group", lambda pg: events.append("destroy"))
    with monkeypatch.context() as patch:
        if drain_fails:
            _fail_drain(patch, events)
        with pytest.raises(RuntimeError, match="drain failed" if drain_fails else "outer failure"):
            deepseek_bootstrap.prepare_rank(
                ".", SimpleNamespace(autotune_effort="off", devices=(1,)), rank=0, group=object(),
            )
    if drain_fails:
        gc.collect()
        assert all(ref() is not None for ref in refs)
        assert events == [("failed drain", device)]
    else:
        assert events == [("sync", device), "gather", "destroy"]


@pytest.mark.parametrize("drain_fails", [False, True])
def test_kimi_tuning_failure_restores_storage_after_cleanup(monkeypatch, stream_log, drain_fails):
    _, events = stream_log
    device = torch.device("cuda:1")
    pool = SimpleNamespace(release_backing=lambda: events.append("release"), materialize=lambda: events.append("restore"))
    grammar = _Owner("grammar", events)
    tiered = TieredMoeAttachment(None)
    tiered.runtime = _Owner("tiered", events)
    refs = weakref.ref(grammar), weakref.ref(tiered.runtime)

    def tune():
        events.append("tune")
        raise RuntimeError("tuning failed")

    session = SimpleNamespace(tune=tune)
    if drain_fails:
        _fail_drain(monkeypatch, events)
    with pytest.raises(RuntimeError, match="drain failed" if drain_fails else "tuning failed"):
        with kimi_bootstrap._defer_tuning_storage(
            pool, device=device, session=session, grammar_delivery=grammar, tiered=tiered,
        ):
            session.tune()
    if drain_fails:
        del grammar, tiered
        gc.collect()
        assert all(ref() is not None for ref in refs)
        assert events == ["release", "tune", ("failed drain", device), "restore"]
    else:
        assert events == ["release", "tune", ("sync", device), "grammar", "tiered", "restore"]


@pytest.mark.parametrize("drain_fails", [False, True])
@pytest.mark.parametrize("catalog", ["trials", "serving", "both"])
def test_glm54_post_capture_sync_failure(monkeypatch, stream_log, catalog, drain_fails):
    stream, events = stream_log
    device = torch.device("cuda:1")
    graphs = _siblings(("decode", "prefill"), device, stream, events)
    tiered = TieredMoeAttachment(None)
    tiered.runtime = _Owner("tiered", events)
    collective = _Owner("collective", events)

    def rank_resources():
        return (*tiered.close_resources(), collective, None, collective)

    def fail_post_capture(device):
        if capture._capture_stream_key(device, stream) in capture._resetting_streams:
            return drain(device)
        events.append("post-capture sync")
        raise RuntimeError("post-capture sync failed")

    with monkeypatch.context() as patch:
        if drain_fails:
            _fail_drain(patch, events)
        drain = torch.cuda.synchronize
        patch.setattr(torch.cuda, "synchronize", fail_post_capture)
        with pytest.raises(RuntimeError, match="drain failed" if drain_fails else "post-capture sync failed"), (
            glm54_bootstrap._close_failed_preparation(device=device, rank_resources=rank_resources)
        ) as preparation:
            preparation.session = _Owner("session", events)
            preparation.grammar_delivery = _Owner("grammar", events)
            refs = [weakref.ref(owner) for owner in (
                preparation.session, tiered.runtime, collective, preparation.grammar_delivery,
            )]
            if catalog == "both":
                preparation.trials = {"decode": graphs["decode"]}
                preparation.serving = {"decode": graphs["prefill"]}
            else:
                setattr(preparation, catalog, graphs)
            torch.cuda.synchronize(device)
    if drain_fails:
        siblings = [weakref.ref(graph) for graph in graphs.values()]
        del preparation, tiered, collective, graphs
        gc.collect()
        assert all(ref() is not None for ref in (*refs, *siblings))
        assert events == ["post-capture sync", ("failed drain", device)]
        capture.reset_captured_graphs((ref() for ref in siblings), drain_device=device)
        assert events[-3:] == [("drain", device), 1, 2]
    else:
        assert events == ["post-capture sync", ("drain", device), 1, 2, "session", "tiered", "collective", "grammar"]


def _release_live_siblings(bootstrap, graphs, device, events):
    def owner(name):
        return _Owner(name, events)

    if bootstrap is glm_bootstrap:
        bootstrap._release_trial_graphs(graphs, device=device)
        assert not graphs
    elif bootstrap is glm54_bootstrap:
        with pytest.raises(RuntimeError, match="preparation failed"), bootstrap._close_failed_preparation(
            device=device, rank_resources=lambda: (owner("tiered"), owner("collective")),
        ) as preparation:
            preparation.serving = graphs
            preparation.session = owner("session")
            preparation.grammar_delivery = owner("grammar")
            raise RuntimeError("preparation failed")
    elif bootstrap is mistral_bootstrap:
        cleanup = bootstrap._RankCleanup(device)
        cleanup.graphs = graphs
        cleanup.decoders = [owner("decoder")]
        cleanup.session = owner("session")
        cleanup.grammar_delivery = owner("grammar")
        cleanup.collectives = [owner("collective")]
        cleanup.tiered = owner("tiered")
        cleanup.close()
    else:
        extra = {}
        if bootstrap is qwen_bootstrap:
            extra = {"session": owner("session"), "export_table": owner("table")}
        bootstrap._close_failed_preparation(
            graphs, device=device, grammar_delivery=owner("grammar"), tiered=owner("tiered"), **extra,
        )


@pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1" or not torch.cuda.is_available(),
    reason="requires FLARE_RUN_CUDA_TESTS=1 and a CUDA device",
)
@pytest.mark.parametrize("bootstrap, closes", [
    pytest.param(glm_bootstrap, (), id="glm53"),
    pytest.param(qwen_bootstrap, ("tiered", "session", "grammar", "table"), id="qwen38"),
    pytest.param(deepseek_bootstrap, ("grammar", "tiered"), id="deepseek41"),
    pytest.param(kimi_bootstrap, ("grammar", "tiered"), id="kimi3"),
    pytest.param(glm54_bootstrap, ("session", "tiered", "collective", "grammar"), id="glm54"),
    pytest.param(mistral_bootstrap, ("decoder", "session", "grammar", "collective", "tiered"), id="mistral5"),
])
def test_live_cuda_sibling_teardown(monkeypatch, bootstrap, closes):
    device = torch.device("cuda", torch.cuda.current_device())
    stream = torch.cuda.Stream(device=device)
    graphs, events = {}, []
    with torch.cuda.stream(stream):
        value = torch.zeros(1, device=device, dtype=torch.int32)
        value.add_(1).zero_()
        for name, increment in (("decode", 1), ("prefill", 2)):
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                value.add_(increment)
            graph.register_destroy_callback(lambda name=name: events.append(name))
            capture._register_captured_graph(graph, name=name, device=device, stream=stream)
            graphs[name] = graph
        with pytest.raises(capture._SiblingResetRejected, match="live sibling"):
            graphs["decode"].reset()
        siblings = tuple(graphs.values())
        for graph in siblings:
            graph.replay()
        replay_done = stream.record_event()

    synchronize = torch.cuda.synchronize

    def observe_drain(target):
        synchronize(target)
        events.append(("drain", target, replay_done.query()))

    with monkeypatch.context() as patch:
        patch.setattr(torch.cuda, "synchronize", observe_drain)
        _release_live_siblings(bootstrap, graphs, device, events)
    assert events == [("drain", device, True), "decode", "prefill", *closes]
    assert all(not graph._has_graph_exec for graph in siblings)
    assert capture._capture_stream_key(device, stream) not in capture._live_capture_stream_graphs
    with torch.cuda.stream(stream):
        value.mul_(2)
    torch.cuda.synchronize()
    assert value.item() == 6


def _tune(module, monkeypatch):
    session = SimpleNamespace(autotune=True, autotune_effort="default", _tuning_clocks=nullcontext,
                              tune=lambda **kwargs: None)
    coordinator = SimpleNamespace(ranks=(0, 1), barrier=lambda *args: None)
    device = torch.device("cpu")
    if module is row_reductions:
        geometry = module.RowGeometry(3584, rows=1)
        owner = SimpleNamespace(device=device, rank=0, world_size=2)
        choice = SimpleNamespace(spec=geometry, layout=SimpleNamespace(owner=owner), control_plan=None)
        registry = module.RowReductionTuning(coordinator, device, 1e-5, None)
        monkeypatch.setattr(registry, "groups", lambda: [((geometry, ()), [choice])])
        return registry.tune(session)

    shards = SimpleNamespace(index=torch.zeros(1, dtype=torch.int64), world=2, rank=0)
    context = SimpleNamespace(coordinator=coordinator, shards=shards, candidates=None, candidate_owners=None)
    registry = selection_tuning.CandidateSelectionTuning(context, None)
    merge = SimpleNamespace(rows=1, alternatives=("replicated", "owner"), implementation="replicated",
                            plans=lambda kind: (), bind=lambda kind: None, functional=lambda **kwargs: None)

    def prepare_merge(indices, scores, positions, rank, output, **kwargs):
        merge.output = output
        return merge

    monkeypatch.setattr(module, "PreparedCandidateSelection", prepare_merge)
    monkeypatch.setattr(module, "trial_session", lambda *args, **kwargs: nullcontext(session))
    if module is selection_tuning:
        registry.register(merge)
        return registry._tune_selections(session)
    local = SimpleNamespace(geometry=SlotGeometry(130, 64, 64, rows=1), plan=object())
    monkeypatch.setattr(module, "PreparedLocalSlots", lambda *args, **kwargs: local)
    monkeypatch.setattr(module, "plan_identity", lambda plan: plan)
    registry.register_slots(local, merge)
    return module._run_local_slots(registry, session, device, coordinator)


@pytest.mark.parametrize("module", [row_reductions, selection_tuning, slot_tuning], ids=["rows", "selection", "slots"])
@pytest.mark.parametrize("failure", [None, "capture", "race"])
def test_tuning_releases_siblings_before_retiring_forwards(monkeypatch, stream_log, module, failure):
    _, events = stream_log
    held = {}
    error = RuntimeError(f"failed {failure}")

    class Compiled:
        def __init__(self, forward):
            if module is row_reductions:
                self.outputs = (forward.out,)
            elif module is selection_tuning:
                self.outputs = (forward.selection.output,)
            else:
                self.outputs = forward.output

        def __call__(self):
            for tensor in self.outputs:
                tensor.zero_()

        def retire_after_capture(self):
            assert all(graph.recorded == 0 for graph in held.values())
            events.append("retire")

    def capture_trials(forwards, signatures, *, device, stream, **kwargs):
        if failure == "capture":
            raise error
        held.update(_siblings(forwards, device, stream, events))
        return held.copy(), {name: Compiled(forward) for name, forward in forwards.items()}

    def race(candidates, *, default, **kwargs):
        if failure == "race":
            raise error
        return {"implementation": default}

    monkeypatch.setattr(module, "capture_forwards", capture_trials)
    monkeypatch.setattr(module, "composition_race_session", lambda *args, **kwargs: nullcontext())
    monkeypatch.setattr(module, "race_compositions", race)
    if failure:
        with pytest.raises(RuntimeError) as raised:
            _tune(module, monkeypatch)
        assert raised.value is error
    else:
        expected = {row_reductions: "separate", selection_tuning: "replicated", slot_tuning: "global"}
        assert _tune(module, monkeypatch)[0]["implementation"] == expected[module]
    if failure == "capture":
        assert events == []
    else:
        teardown = [event for event in events if event != ("sync", torch.device("cpu"))]
        assert teardown == [("drain", torch.device("cpu")), 1, 2, "retire", "retire"]


def _loop_reset_lines(tree):
    aliases = {node.asname or node.name for node in ast.walk(tree)
               if isinstance(node, ast.alias) and node.name == "capture_forwards"}
    aliases.add("capture_forwards")
    if not any(isinstance(node, ast.Call) and (
        isinstance(node.func, ast.Name) and node.func.id in aliases
        or isinstance(node.func, ast.Attribute) and node.func.attr == "capture_forwards"
    ) for node in ast.walk(tree)):
        return
    for loop in ast.walk(tree):
        match loop:
            case ast.For(target=ast.Name(id=target)):
                pass
            case ast.For(target=ast.Tuple(elts=[_, ast.Name(id=target)]), iter=ast.Call()):
                pass
            case _:
                continue
        for node in ast.walk(loop):
            if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute) or node.func.attr != "reset":
                continue
            receiver = node.func.value
            if isinstance(receiver, ast.Subscript):
                receiver = receiver.slice
            if isinstance(receiver, ast.Name) and receiver.id == target:
                yield node.lineno


def test_reset_guard_distinguishes_loop_members_from_per_tactic_graphs():
    tree = ast.parse("""\
trials, compiled = capture_forwards(forwards, signatures)
for graph in trials.values():
    graph.reset()
for _, sibling in trials.items():
    sibling.reset()
for name in trials:
    trials[name].reset()
for tactic in tactics:
    graph = torch.cuda.CUDAGraph()
    graph.reset()
""")
    assert list(_loop_reset_lines(tree)) == [3, 5, 7]


def test_capture_modules_do_not_reset_graphs_in_a_loop():
    root = Path(__file__).resolve().parents[2] / "hyperflare_recipes"
    violations = []
    for path in root.rglob("*.py"):
        source = path.read_bytes()
        if b"capture_forwards" not in source or b"reset" not in source:
            continue
        tree = ast.parse(source, filename=str(path))
        violations.extend(f"{path.relative_to(root)}:{line}" for line in _loop_reset_lines(tree))
    assert violations == []
