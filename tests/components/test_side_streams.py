# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU contract tests for side-stream view-aliasing guards and TorchDynamo tracing."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch


def test_side_streams_view_aliasing_and_overlapping_launch_rejection(monkeypatch):
    """side_streams catches overlapping view aliases and rejects overlapping in-flight launches."""
    from torch._subclasses.fake_tensor import FakeTensorMode
    from torch.fx.experimental.symbolic_shapes import ShapeEnv
    from hyperflare_recipes.components import side_streams

    x = torch.zeros((8, 4), dtype=torch.bfloat16)
    y = torch.zeros((8, 4), dtype=torch.bfloat16)
    anchor = torch.zeros((1,), dtype=torch.bfloat16)

    # Exact and sliced view aliasing against an output must fail.
    with pytest.raises(ValueError, match="alias|overlap|operand"):
        side_streams._check_disjoint(anchor, [x], [x[:4]])
    with pytest.raises(ValueError, match="alias|overlap|operand"):
        side_streams._check_disjoint(x[:4], [y], [x])
    with pytest.raises(ValueError, match="alias|overlap|operand"):
        side_streams._check_disjoint(anchor, [y], [x[:4], x[2:6]])
    with pytest.raises(ValueError, match="alias|overlap|operand"):
        side_streams._check_disjoint(anchor, [x.view(torch.uint8)], [x])

    # Disjoint slices of the same storage (e.g. ScratchArena sub-views) are permitted.
    side_streams._check_disjoint(anchor, [x[:4]], [x[4:]])
    # Aliasing between read-only anchor and read-only input is permitted.
    side_streams._check_disjoint(x[:4], [x], [y])

    # FakeTensorMode tracing must also catch view aliasing without emitting data_ptr warnings.
    with FakeTensorMode(shape_env=ShapeEnv()) as mode:
        fx = mode.from_tensor(x)
        fy = mode.from_tensor(y)
        fa = mode.from_tensor(anchor)
        with pytest.raises(ValueError, match="alias|overlap|operand"):
            side_streams._check_disjoint(fa, [fx], [fx[:4]])
        side_streams._check_disjoint(fa, [fx[:4]], [fx[4:]])
        side_streams._check_disjoint(fa, [fx], [fy])

    # Overlapping in-flight launch on the same task handle raises RuntimeError.
    class _FakeStream:
        def __init__(self, handle=0, device=None):
            self.cuda_stream = handle
            self.device = device

        def wait_stream(self, _other):
            pass

        def wait_event(self, _ev):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    class _FakeEvent:
        def record(self, _stream):
            pass

    monkeypatch.setattr(torch.cuda, "ExternalStream", lambda handle, device=None: _FakeStream(handle, device))
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device=None: _FakeStream(0, device))
    monkeypatch.setattr(torch.cuda, "default_stream", lambda device=None: _FakeStream(0, device))
    monkeypatch.setattr(torch.cuda, "stream", lambda s: s)
    monkeypatch.setattr(torch.cuda, "Event", _FakeEvent)

    handle = 999_991
    side_streams._TASKS[handle] = SimpleNamespace(purpose="test-overlap", run=lambda ins, outs: None)
    side_streams._EVENTS.pop(handle, None)
    try:
        launch_impl = side_streams._launch._init_fn
        join_impl = side_streams._join._init_fn
        launch_impl(anchor, [x], [y], handle, 1234)
        with pytest.raises(RuntimeError, match="still in flight"):
            launch_impl(anchor, [x], [y], handle, 1234)
        join_impl(anchor, [x], [y], handle)
        # After join, re-launching succeeds cleanly.
        launch_impl(anchor, [x], [y], handle, 1234)
        join_impl(anchor, [x], [y], handle)

        # TorchDynamo fullgraph compile must trace Task.launch/join/wait_on without hitting
        # UntypedStorage.data_ptr(), while still rejecting overlapping views via register_fake.
        task = side_streams.Task.__new__(side_streams.Task)
        task.run = lambda ins, outs: None
        task.purpose = "test-compile"
        task.low_priority = False
        task.high_priority = False
        task.stream_handle = 1234
        task.handle = handle

        def _compiled_disjoint(a, inp, out):
            task.launch(a, (inp,), (out,))
            task.join(a, (inp,), (out,))
            return out + 1

        compiled = torch.compile(_compiled_disjoint, fullgraph=True, dynamic=False, backend="aot_eager")
        assert compiled(anchor, x, y).shape == y.shape

        def _compiled_disjoint_slices(a, buf):
            task.launch(a, (buf[:4],), (buf[4:],))
            task.join(a, (buf[:4],), (buf[4:],))
            return buf[4:] + 1

        assert torch.compile(
            _compiled_disjoint_slices, fullgraph=True, dynamic=False, backend="aot_eager"
        )(anchor, x).shape == x[4:].shape

        def _compiled_overlap(a, buf):
            task.launch(a, (buf[:6],), (buf[2:8],))
            task.join(a, (buf[:6],), (buf[2:8],))
            return buf + 1

        with pytest.raises(Exception, match="alias|overlap|operand"):
            torch.compile(_compiled_overlap, fullgraph=True, dynamic=False, backend="aot_eager")(anchor, x)

        def _compiled_wait_on_overlap(buf):
            task.wait_on(0, buf[:6], (buf[2:8],))
            return buf + 1

        with pytest.raises(Exception, match="alias|overlap|operand"):
            torch.compile(_compiled_wait_on_overlap, fullgraph=True, dynamic=False, backend="aot_eager")(x)

        # wait_on(retire=False) keeps the event live for trailing join (preventing relaunch until join).
        cuda_dep = SimpleNamespace(is_cuda=True, device=torch.device("cpu"))
        launch_impl(anchor, [x], [y], handle, 1234)
        wait_on_impl = side_streams._wait_on._init_fn
        wait_on_impl(cuda_dep, [y], handle, 4321, False)
        assert handle in side_streams._EVENTS
        with pytest.raises(RuntimeError, match="still in flight"):
            launch_impl(anchor, [x], [y], handle, 1234)
        join_impl(anchor, [x], [y], handle)
        assert handle not in side_streams._EVENTS

        # wait_on(retire=True) retires the event for terminal handoff so subsequent launch succeeds cleanly.
        launch_impl(anchor, [x], [y], handle, 1234)
        wait_on_impl(cuda_dep, [y], handle, 4321, True)
        assert handle not in side_streams._EVENTS
        with pytest.raises(RuntimeError, match="without a preceding launch"):
            join_impl(anchor, [x], [y], handle)
        launch_impl(anchor, [x], [y], handle, 1234)
        join_impl(anchor, [x], [y], handle)

        # Non-CUDA dependency must fail fast without retiring _EVENTS[handle] (even when retire=True).
        launch_impl(anchor, [x], [y], handle, 1234)
        ev_live = side_streams._EVENTS[handle]
        with pytest.raises(ValueError, match="CUDA dependency"):
            wait_on_impl(anchor, [y], handle, 4321, False)
        assert side_streams._EVENTS.get(handle) is ev_live
        with pytest.raises(ValueError, match="CUDA dependency"):
            wait_on_impl(anchor, [y], handle, 4321, True)
        assert side_streams._EVENTS.get(handle) is ev_live
        join_impl(anchor, [x], [y], handle)
        assert handle not in side_streams._EVENTS

        # target_stream == 0 on a CUDA dependency must synchronize default_stream (never silently skipped),
        # wait_event failure must not retire _EVENTS[handle], and negative handles must fail fast.
        waited: list[tuple[str, int, object]] = []

        class _RecordingStream:
            def __init__(self, kind: str, stream_id: int):
                self.kind = kind
                self.stream_id = stream_id

            def wait_event(self, ev):
                waited.append((self.kind, self.stream_id, ev))

        monkeypatch.setattr(torch.cuda, "default_stream", lambda device=None: _RecordingStream("default", 0))
        monkeypatch.setattr(torch.cuda, "ExternalStream", lambda s, device=None: _RecordingStream("external", s))

        ev0 = _FakeEvent()
        side_streams._EVENTS[handle] = ev0
        wait_on_impl(cuda_dep, [y], handle, 0, True)
        assert waited == [("default", 0, ev0)]
        assert handle not in side_streams._EVENTS

        # target_stream == 0 during CUDA graph capture raises RuntimeError without retiring _EVENTS[handle].
        with monkeypatch.context() as mp:
            mp.setattr(torch.cuda, "is_available", lambda: True)
            mp.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
            ev_cap = _FakeEvent()
            side_streams._EVENTS[handle] = ev_cap
            with pytest.raises(RuntimeError, match="legacy default stream during CUDA graph capture"):
                wait_on_impl(cuda_dep, [y], handle, 0, True)
            assert side_streams._EVENTS.get(handle) is ev_cap
            side_streams._EVENTS.pop(handle, None)

        ev1 = _FakeEvent()
        side_streams._EVENTS[handle] = ev1
        wait_on_impl(cuda_dep, [y], handle, 777, True)
        assert waited[-1] == ("external", 777, ev1)

        class _FailingStream:
            def wait_event(self, _ev):
                raise RuntimeError("injected wait_event failure")

        monkeypatch.setattr(torch.cuda, "ExternalStream", lambda s, device=None: _FailingStream())
        monkeypatch.setattr(torch.cuda, "current_stream", lambda device=None: _FailingStream())
        ev_fail = _FakeEvent()
        side_streams._EVENTS[handle] = ev_fail
        with pytest.raises(RuntimeError, match="injected wait_event failure"):
            wait_on_impl(cuda_dep, [y], handle, 888, True)
        assert side_streams._EVENTS.get(handle) is ev_fail
        with pytest.raises(RuntimeError, match="injected wait_event failure"):
            join_impl(anchor, [x], [y], handle)
        assert side_streams._EVENTS.get(handle) is ev_fail
        side_streams._EVENTS.pop(handle, None)

        with pytest.raises(ValueError, match="non-negative"):
            task.wait_on(-1, anchor, (y,))
        with pytest.raises(ValueError, match="non-negative"):
            task.wait_on(True, anchor, (y,))
        with pytest.raises(ValueError, match="non-negative"):
            wait_on_impl(anchor, [y], handle, -1, False)
        with pytest.raises(ValueError, match="non-negative"):
            wait_on_impl(anchor, [y], handle, True, False)
        with pytest.raises(ValueError, match="non-negative"):
            side_streams._fake_wait_on(anchor, [y], handle, -1, False)
        with pytest.raises(ValueError, match="non-negative"):
            side_streams._fake_wait_on(anchor, [y], handle, True, False)
        with pytest.raises(ValueError, match="non-negative"):
            side_streams._fake_wait_on(anchor, [y], handle, False, False)
        with pytest.raises(ValueError, match="CUDA dependency"):
            side_streams._fake_wait_on(anchor, [y], handle, 0, False)

        def _compiled_wait_on_cpu_dep(dep, out):
            task.wait_on(0, dep, (out,))
            return out + 1

        with pytest.raises(Exception, match="CUDA dependency"):
            torch.compile(_compiled_wait_on_cpu_dep, fullgraph=True, dynamic=False, backend="aot_eager")(anchor, y)

        with FakeTensorMode(shape_env=ShapeEnv()):
            cuda_fake_a = torch.empty((1,), dtype=torch.bfloat16, device="cuda")
            cuda_fake_y = torch.empty((8, 4), dtype=torch.bfloat16, device="cuda")
            side_streams._fake_wait_on(cuda_fake_a, [cuda_fake_y], handle, 0, False)
            with pytest.raises(ValueError, match="alias|overlap|operand"):
                side_streams._fake_wait_on(cuda_fake_y[:6], [cuda_fake_y[2:8]], handle, 0, False)
    finally:
        side_streams._EVENTS.pop(handle, None)
        side_streams._TASKS.pop(handle, None)


def test_side_streams_wait_on_accepts_symint_and_rejects_bool_and_negative(monkeypatch):
    """Task.wait_on and _fake_wait_on accept torch.SymInt handles while rejecting bool and negative int."""
    from torch._subclasses.fake_tensor import FakeTensorMode
    from torch.fx.experimental.symbolic_shapes import ShapeEnv
    from hyperflare_recipes.components import side_streams

    task = side_streams.Task.__new__(side_streams.Task)
    task.run = lambda inputs, outputs: None
    task.purpose = "symint_wait_on_test"
    task.low_priority = False
    task.high_priority = False
    task.stream_handle = 1234
    task.handle = next(side_streams._HANDLES)
    side_streams._TASKS[task.handle] = task

    try:
        recorded: list[tuple[int, object, bool]] = []
        monkeypatch.setattr(
            side_streams,
            "_wait_on",
            lambda dep, outs, handle, target_stream, retire: recorded.append((handle, target_stream, retire)),
        )

        dep_cpu = torch.zeros(1)
        out_cpu = torch.zeros(2)

        # Concrete non-negative ints pass; negative ints, bools, and non-ints are rejected.
        task.wait_on(0, dep_cpu, (out_cpu,))
        task.wait_on(42, dep_cpu, (out_cpu,), retire=True)
        assert recorded == [(task.handle, 0, False), (task.handle, 42, True)]

        for bad in (-1, -99, True, False, "0", 1.5, None):
            with pytest.raises(ValueError, match="non-negative integer stream handle"):
                task.wait_on(bad, dep_cpu, (out_cpu,))
            with pytest.raises(ValueError, match="non-negative integer stream handle"):
                side_streams._fake_wait_on(dep_cpu, [out_cpu], task.handle, bad, False)

        # Symbolic torch.SymInt stream handles pass both Task.wait_on and _fake_wait_on under FakeTensorMode.
        shape_env = ShapeEnv()
        sym_stream = shape_env.create_unbacked_symint()
        assert isinstance(sym_stream, torch.SymInt)

        with FakeTensorMode(shape_env=shape_env):
            cuda_fake_dep = torch.empty((1,), dtype=torch.bfloat16, device="cuda")
            cuda_fake_out = torch.empty((4,), dtype=torch.bfloat16, device="cuda")
            task.wait_on(sym_stream, cuda_fake_dep, (cuda_fake_out,), retire=True)
            assert recorded[-1] == (task.handle, sym_stream, True)
            side_streams._fake_wait_on(cuda_fake_dep, [cuda_fake_out], task.handle, sym_stream, True)
            side_streams._fake_wait_on(cuda_fake_dep, [cuda_fake_out], task.handle, 0, False)
            side_streams._fake_wait_on(cuda_fake_dep, [cuda_fake_out], task.handle, 1234, False)

        # Eager _wait_on runtime still rejects non-concrete SymInt/bool/negative values.
        with pytest.raises(ValueError, match="non-negative integer stream handle"):
            side_streams._validate_stream_handle(sym_stream, allow_symint=False)
    finally:
        side_streams._EVENTS.pop(task.handle, None)
        side_streams._TASKS.pop(task.handle, None)


def test_side_streams_symbolic_zero_dim_byte_span_never_inverts():
    """Symbolic dim >= 0 that may be 0 must clamp (dim - 1) at 0 instead of shrinking hi < lo."""
    from torch._subclasses.fake_tensor import FakeTensorMode
    from torch.fx.experimental.symbolic_shapes import ShapeEnv, statically_known_true
    from hyperflare_recipes.components import side_streams

    shape_env = ShapeEnv()
    with FakeTensorMode(shape_env=shape_env):
        n = shape_env.create_unbacked_symint()
        torch._check(n >= 0)
        buf = torch.empty((n, 4), dtype=torch.float32)
        span = side_streams._tensor_byte_span(buf)
        assert span is not None
        _, lo, hi = span
        assert not statically_known_true(hi < lo)
        # Overlapping view on the same symbolic buffer is still conservatively flagged as overlapping.
        assert side_streams._spans_may_overlap(lo, hi, lo, hi)


def test_side_streams_close_fails_closed_while_in_flight_and_rejects_post_close_ops(monkeypatch):
    """Task.close() rejects closing with an in-flight event and closed tasks fail with RuntimeError."""
    from hyperflare_recipes.components import side_streams

    def _make_task(handle: int):
        task = side_streams.Task.__new__(side_streams.Task)
        task.handle = handle
        task.run = lambda inputs, outputs: None
        task.purpose = "close-test"
        task.low_priority = False
        task.high_priority = False
        task.stream_handle = 0
        task._closed = False
        side_streams._TASKS[handle] = task
        return task

    h1 = next(side_streams._HANDLES)
    t1 = _make_task(h1)
    side_streams._EVENTS[h1] = object()
    try:
        # Must fail closed while an unjoined event is in flight without popping _TASKS or _EVENTS.
        with pytest.raises(RuntimeError, match="still in flight"):
            t1.close()
        assert h1 in side_streams._TASKS
        assert h1 in side_streams._EVENTS
        assert t1.run is not None

        # Once the event is retired/joined, close() succeeds cleanly and is idempotent.
        side_streams._EVENTS.pop(h1)
        t1.close()
        assert h1 not in side_streams._TASKS
        assert h1 not in side_streams._EVENTS
        assert t1.run is None
        t1.close()

        anchor = torch.zeros((1,), dtype=torch.bfloat16)
        x = torch.zeros((4,), dtype=torch.bfloat16)
        y = torch.zeros((4,), dtype=torch.bfloat16)
        with pytest.raises(RuntimeError, match="closed"):
            t1.launch(anchor, (x,), (y,))
        with pytest.raises(RuntimeError, match="closed"):
            t1.join(anchor, (x,), (y,))
        with pytest.raises(RuntimeError, match="closed"):
            t1.wait_on(0, anchor, (y,))
        with pytest.raises(RuntimeError, match="closed or unregistered"):
            side_streams._launch._init_fn(anchor, [x], [y], h1, 0)
        with pytest.raises(RuntimeError, match="closed or unregistered"):
            side_streams._join._init_fn(anchor, [x], [y], h1)
        cuda_dep = SimpleNamespace(is_cuda=True, device=torch.device("cpu"))
        with pytest.raises(RuntimeError, match="closed or unregistered"):
            side_streams._wait_on._init_fn(cuda_dep, [y], h1, 0, False)

        monkeypatch.setattr(side_streams, "TRACE", [])
        with pytest.raises(RuntimeError, match="closed or unregistered"):
            side_streams._record("join", h1)
    finally:
        side_streams._EVENTS.pop(h1, None)
        side_streams._TASKS.pop(h1, None)


def test_side_streams_require_open_skips_runtime_checks_during_dynamo_compile(monkeypatch):
    """Task._require_open skips handle/callable checks while Dynamo traces compile workers."""
    from torch.fx.experimental.symbolic_shapes import ShapeEnv
    from hyperflare_recipes.components import side_streams

    class _UnavailablePlaceholder:
        pass

    shape_env = ShapeEnv()
    sym_handle = shape_env.create_unbacked_symint()

    task = side_streams.Task.__new__(side_streams.Task)
    task.handle = sym_handle
    task.run = _UnavailablePlaceholder()
    task.purpose = "staged-compile-test"
    task._closed = False

    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    task._require_open()

    # Outside compilation, unregistered/closed/missing-callable tasks still fail closed.
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: False)
    task.handle = next(side_streams._HANDLES)
    with pytest.raises(RuntimeError, match="closed"):
        task._require_open()

    side_streams._TASKS[task.handle] = task
    try:
        task.run = None
        with pytest.raises(RuntimeError, match="closed"):
            task._require_open()
        task.run = lambda inputs, outputs: None
        task._closed = True
        with pytest.raises(RuntimeError, match="closed"):
            task._require_open()
    finally:
        side_streams._TASKS.pop(task.handle, None)
