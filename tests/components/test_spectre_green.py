# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Unit and SM120 integration tests for SPECTRE-GREEN (spatially partitioned DFlash2 staging)."""

from __future__ import annotations

import gc
import importlib.util
import os
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from hyperflare_recipes.components import spectre_green as spectre_green_mod
from hyperflare_recipes.components.dflash2 import PreparedContextCapture
from hyperflare_recipes.components.spectre_green import (
    SPECTRE_CONTROL_BYTES,
    SPECTRE_METRICS_COUNT,
    SPECTRE_STOP_FLAG_OFFSET,
    PreparedSpectreGreenDFlash2,
    SpectreGreenConfig,
    SpectreGreenControlBlock,
    SpectreGreenDraftController,
    SpectreGreenMetrics,
    SpectreGreenPartition,
    build_spectre_persistent_worker,
    decode_spectre_metrics,
    encode_spectre_metrics,
)


class _FakeSM:
    def __init__(self, count: int) -> None:
        self.smCount = count


class _FakeDevResource:
    def __init__(self, count: int) -> None:
        self.sm = _FakeSM(count)


class _FakeDriver:
    """In-memory fake CUDA driver modeling Green Context split, rollback, and retryable close."""

    class CUdevResourceType:
        CU_DEV_RESOURCE_TYPE_SM = 1

    class CUgreenCtxCreate_flags:
        CU_GREEN_CTX_DEFAULT_STREAM = 1

    class CUstream_flags:
        CU_STREAM_NON_BLOCKING = 1

    def __init__(
        self,
        total_sms: int = 188,
        *,
        fail_on: str | None = None,
        fail_once_on: str | None = None,
    ) -> None:
        self.total_sms = total_sms
        self.fail_on = fail_on
        self.fail_once_on = fail_once_on
        self._failed_once: set[str] = set()
        self.next_handle = 100
        self.destroyed_streams: list[int] = []
        self.destroyed_ctxs: list[int] = []
        self.synced_streams: list[int] = []
        self.destroy_order: list[tuple[str, int]] = []

    def _rc(self, op: str) -> int:
        if self.fail_on == op:
            return 999
        if self.fail_once_on == op and op not in self._failed_once:
            self._failed_once.add(op)
            return 888
        return 0

    def cuDeviceGet(self, ordinal: int):
        return (self._rc("cuDeviceGet"), ordinal)

    def cuDeviceGetDevResource(self, dev: int, res_type: int):
        return (self._rc("cuDeviceGetDevResource"), _FakeDevResource(self.total_sms))

    def cuDevSmResourceSplitByCount(
        self, nb_groups: int, res: _FakeDevResource, flags: int, min_count: int
    ):
        if self._rc("cuDevSmResourceSplitByCount") != 0:
            return (999, [], 0, _FakeDevResource(0))
        # Simulate Blackwell SM120 8-SM alignment rounding.
        aligned = ((min_count + 7) // 8) * 8
        rem = res.sm.smCount - aligned
        return (0, [_FakeDevResource(aligned)], 1, _FakeDevResource(rem))

    def cuDevResourceGenerateDesc(self, resources, count: int):
        self.next_handle += 1
        return (self._rc("cuDevResourceGenerateDesc"), self.next_handle)

    def cuGreenCtxCreate(self, desc, dev, flags):
        self.next_handle += 1
        op = "cuGreenCtxCreate_first" if self.next_handle == 103 else "cuGreenCtxCreate_second"
        rc = self._rc(op) or self._rc("cuGreenCtxCreate")
        return (rc, self.next_handle)

    def cuGreenCtxStreamCreate(self, ctx, flags, priority):
        self.next_handle += 1
        op = "cuGreenCtxStreamCreate_first" if self.next_handle == 105 else "cuGreenCtxStreamCreate_second"
        rc = self._rc(op) or self._rc("cuGreenCtxStreamCreate")
        return (rc, self.next_handle)

    def cuStreamSynchronize(self, stream):
        rc = self._rc("cuStreamSynchronize")
        if rc == 0:
            self.synced_streams.append(int(stream))
        return (rc,)

    def cuStreamDestroy(self, stream):
        rc = self._rc("cuStreamDestroy")
        if rc == 0:
            self.destroyed_streams.append(int(stream))
            self.destroy_order.append(("stream", int(stream)))
        return (rc,)

    def cuGreenCtxDestroy(self, ctx):
        rc = self._rc("cuGreenCtxDestroy")
        if rc == 0:
            self.destroyed_ctxs.append(int(ctx))
            self.destroy_order.append(("ctx", int(ctx)))
        return (rc,)


class _FakeEvent:
    def __init__(self, name: str, log: list[str]) -> None:
        self.name = name
        self.log = log

    def record(self, stream=None) -> None:
        sname = "default" if stream is None else getattr(stream, "name", str(stream))
        self.log.append(f"{self.name}.record({sname})")

    def synchronize(self) -> None:
        self.log.append(f"{self.name}.sync()")


class _FakeStream:
    def __init__(self, name: str, log: list[str], *, fail_sync: bool = False) -> None:
        self.name = name
        self.log = log
        self.fail_sync = fail_sync

    def wait_event(self, event: _FakeEvent) -> None:
        self.log.append(f"{self.name}.wait({event.name})")

    def synchronize(self) -> None:
        if self.fail_sync:
            raise RuntimeError(f"{self.name}.sync failed")
        self.log.append(f"{self.name}.sync()")

    def __enter__(self):
        self.log.append(f"enter({self.name})")
        return self

    def __exit__(self, exc_type, exc, tb):
        self.log.append(f"exit({self.name})")
        return False


def test_spectre_green_config_validation() -> None:
    cfg = SpectreGreenConfig()
    assert cfg.worker_sm_count == 16
    assert cfg.tap_last_layer_id == 47
    assert cfg.trailing_target_layers == 16
    assert cfg.overlap_window_fraction == pytest.approx(0.25)

    with pytest.raises(ValueError, match="positive integer"):
        SpectreGreenConfig(worker_sm_count=0)
    with pytest.raises(ValueError, match="positive integer"):
        SpectreGreenConfig(worker_sm_count=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="strictly increasing"):
        SpectreGreenConfig(tap_layer_ids=(15, 15, 23))
    with pytest.raises(ValueError, match="strictly increasing"):
        SpectreGreenConfig(tap_layer_ids=(15, 64), num_target_layers=64)
    with pytest.raises(ValueError, match="sync_mode"):
        SpectreGreenConfig(sync_mode="gpu_semaphore")


def test_spectre_green_control_block_u64_u32_and_validation() -> None:
    ctrl = SpectreGreenControlBlock.allocate()
    assert ctrl.host_view.shape == (SPECTRE_CONTROL_BYTES,)
    assert ctrl.stop_flag == 0
    assert ctrl.poison_flag == 0
    assert ctrl.submitted_epoch == 0
    assert ctrl.joined_epoch == 0
    assert not ctrl.is_halted()

    # Full uint64 counter range above signed int64 max!
    huge = (1 << 63) + 12345
    ctrl.increment_metric(0, huge)
    snap = ctrl.snapshot_metrics()
    assert snap.rounds_started == huge

    e1 = ctrl.advance_submitted_epoch()
    e2 = ctrl.advance_submitted_epoch()
    assert (e1, e2) == (1, 2)
    ctrl.record_joined_epoch(e2)
    assert ctrl.joined_epoch == 2

    ctrl.request_stop()
    assert ctrl.is_halted()
    ctrl.set_poison(7)
    assert ctrl.poison_flag == 7
    assert ctrl.snapshot_metrics().poison_events == 1
    ctrl.set_poison(9)
    assert ctrl.snapshot_metrics().poison_events == 1

    with pytest.raises(ValueError, match="poison code"):
        ctrl.set_poison(0)
    with pytest.raises(ValueError, match="poison code"):
        ctrl.set_poison(1 << 32)

    # Reject misaligned and non-1D views.
    raw = torch.zeros((SPECTRE_CONTROL_BYTES + 16,), dtype=torch.uint8)
    with pytest.raises(ValueError, match="8-byte aligned"):
        SpectreGreenControlBlock(raw[1 : 1 + SPECTRE_CONTROL_BYTES])
    with pytest.raises(ValueError, match="flat contiguous"):
        SpectreGreenControlBlock(torch.zeros((8, 16), dtype=torch.uint8))

    # Metrics encode/decode round-trip.
    sample = SpectreGreenMetrics(
        rounds_started=(1 << 63) + 5,
        rounds_overlapped=99,
        rounds_fallback=1,
        tap_signals=100,
        draft_joins=99,
        poison_events=1,
        last_submitted_epoch=100,
        last_joined_epoch=99,
    )
    encoded = encode_spectre_metrics(sample)
    assert len(encoded) == SPECTRE_METRICS_COUNT * 8
    assert decode_spectre_metrics(encoded) == sample


def test_spectre_green_partition_lifecycle_rollback_and_retryable_close() -> None:
    drv = _FakeDriver(total_sms=188)
    part = SpectreGreenPartition.create(
        torch.device("cuda"),  # unindexed cuda device must work cleanly
        worker_sm_count=16,
        driver=drv,
        stream_factory=lambda h, dev: (int(h), dev),
    )
    assert part.device == torch.device("cuda", 0)
    assert part.total_sm_count == 188
    assert part.draft_sm_count == 16
    assert part.compute_sm_count == 172
    assert not part.closed

    part.close()
    assert part.closed
    # Streams MUST be destroyed strictly before green contexts!
    assert [kind for kind, _ in drv.destroy_order] == ["stream", "stream", "ctx", "ctx"]
    assert len(drv.synced_streams) == 2

    # Retryable close(): if cuStreamSynchronize fails once, handles are retained and retry succeeds!
    drv_retry = _FakeDriver(total_sms=188, fail_once_on="cuStreamSynchronize")
    part_retry = SpectreGreenPartition.create(
        0,
        worker_sm_count=16,
        driver=drv_retry,
        stream_factory=lambda h, dev: (int(h), dev),
    )
    with pytest.raises(RuntimeError, match="close\\(\\) encountered"):
        part_retry.close()
    assert part_retry.closed  # blocks new submissions while closing
    assert len(drv_retry.destroyed_streams) == 1
    assert len(drv_retry.destroyed_ctxs) == 1
    # Retry cleans up the remaining stream + green context!
    part_retry.close()
    assert len(drv_retry.destroyed_streams) == 2
    assert len(drv_retry.destroyed_ctxs) == 2

    # Partial creation rollback destroys everything created so far in stream->ctx order.
    for fail_point, exp_streams, exp_ctxs in (
        ("cuGreenCtxCreate_second", 0, 1),
        ("cuGreenCtxStreamCreate_first", 0, 2),
        ("cuGreenCtxStreamCreate_second", 1, 2),
    ):
        fdrv = _FakeDriver(total_sms=188, fail_on=fail_point)
        with pytest.raises(RuntimeError, match="CUDA driver call"):
            SpectreGreenPartition.create(
                0,
                worker_sm_count=16,
                driver=fdrv,
                stream_factory=lambda h, dev: (int(h), dev),
            )
        assert len(fdrv.destroyed_streams) == exp_streams
        assert len(fdrv.destroyed_ctxs) == exp_ctxs

    # Rollback must NEVER destroy a Green Context if destroying its child stream fails!
    fdrv_stuck = _FakeDriver(total_sms=188, fail_on="cuStreamDestroy")
    with pytest.raises(RuntimeError, match="factory boom"):
        SpectreGreenPartition.create(
            0,
            worker_sm_count=16,
            driver=fdrv_stuck,
            stream_factory=lambda _h, _dev: (_ for _ in ()).throw(RuntimeError("factory boom")),
        )
    assert fdrv_stuck.destroyed_streams == []
    assert fdrv_stuck.destroyed_ctxs == []

    with pytest.raises(ValueError, match="strictly less"):
        SpectreGreenPartition.create(0, worker_sm_count=188, driver=_FakeDriver(188))


def test_spectre_green_controller_acceptance_gated_commit_fallback_and_failure_drain(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Isolate fake-stream CPU contract test even when pytest runs on a live CUDA host!
    monkeypatch.setattr(spectre_green_mod, "_resolve_active_stream", lambda explicit: explicit)

    log: list[str] = []
    c_stream = _FakeStream("compute", log)
    d_stream = _FakeStream("draft", log)
    other_stream = _FakeStream("other", log)
    ev_counter = [0]

    def _ev_factory():
        names = ["tap_evt", "done_evt", "fb_evt", "extra_evt"]
        name = names[min(ev_counter[0], len(names) - 1)]
        ev_counter[0] += 1
        return _FakeEvent(name, log)

    drv = _FakeDriver(total_sms=188)
    part = SpectreGreenPartition.create(
        0,
        worker_sm_count=16,
        driver=drv,
        stream_factory=lambda h, dev: d_stream if int(h) == 105 else c_stream,
    )
    ctrl = SpectreGreenDraftController(
        SpectreGreenConfig(),
        partition=part,
        event_factory=_ev_factory,
    )

    # 1. Acceptance-gated commit: stage_fn writes private staging; commit_fn commits ONLY accepted rows.
    committed_ring = torch.zeros((4, 3), dtype=torch.float32)

    def _commit(staged: torch.Tensor, target_out: dict[str, object]) -> torch.Tensor:
        accepted = int(target_out["accepted_count"])
        committed_ring[:accepted].copy_(staged[:accepted])
        return committed_ring.clone()

    runner = PreparedSpectreGreenDFlash2(
        ctrl,
        stage_fn=lambda aux: aux * 2.0,
        commit_fn=_commit,
    )
    aux_candidates = torch.tensor(
        [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [99.0, 99.0, 99.0], [88.0, 88.0, 88.0]]
    )
    target_out, staged_out, ring_after = runner.run_step(
        target_prefix_fn=lambda: (torch.tensor([10.0]), aux_candidates),
        # Verification accepts only first 2 of 4 candidate rows (partial rejection!).
        target_suffix_fn=lambda h: {"accepted_count": 2, "token": int(h.item())},
        compute_stream=c_stream,
    )
    assert target_out["accepted_count"] == 2
    assert torch.equal(staged_out, aux_candidates * 2.0)
    # Rejected rows [2, 3] MUST NOT pollute committed_ring!
    assert torch.equal(ring_after[:2], aux_candidates[:2] * 2.0)
    assert torch.equal(ring_after[2:], torch.zeros((2, 3)))
    assert "tap_evt.record(compute)" in log
    assert "draft.wait(tap_evt)" in log
    assert "done_evt.record(draft)" in log
    assert "compute.wait(done_evt)" in log

    # 2. Single-owner dispatch: bound PreparedContextCapture hook owned by runner_hook
    #    must NOT double-dispatch AND must return runner_hook's exact staged values!
    meta = SimpleNamespace(
        positions=torch.arange(4, dtype=torch.int64),
        starts=torch.zeros(1, dtype=torch.int64),
    )
    cap = PreparedContextCapture(meta, columns=16, window=8)
    runner_hook = PreparedSpectreGreenDFlash2(ctrl, stage_fn=lambda aux: aux + 1.0)
    runner_hook.bind_capture(cap, compute_stream=c_stream)
    with pytest.raises(RuntimeError, match="already has an on_tap_complete"):
        runner_hook.bind_capture(cap, compute_stream=c_stream)

    h0 = torch.full((4, 8), 1.0, dtype=torch.bfloat16)
    h1 = torch.full((4, 8), 2.0, dtype=torch.bfloat16)

    def _prefix_with_hook():
        st = cap.begin()
        st = cap(st, h0, 0)
        st = cap(st, h1, 8)
        return torch.tensor([5.0]), st[0]

    t_out, s_out, _ = runner_hook.run_step(
        target_prefix_fn=_prefix_with_hook,
        target_suffix_fn=lambda h: h * 3.0,
        compute_stream=c_stream,
    )
    expected_aux = torch.cat([h0, h1], dim=1)
    assert torch.equal(t_out, torch.tensor([15.0]))
    assert torch.equal(s_out, expected_aux + 1.0)
    assert ctrl.control.snapshot_metrics().rounds_overlapped == 2

    # 2b. Another runner launching a hook on the shared controller MUST be rejected!
    with pytest.raises(RuntimeError, match="different runner"):
        runner.run_step(
            target_prefix_fn=_prefix_with_hook,
            target_suffix_fn=lambda h: h,
            compute_stream=c_stream,
        )
    assert not ctrl.in_flight

    # 2c. Pre-existing in-flight round at run_step entry MUST be rejected!
    ctrl.control.clear_halt_flags()
    ctrl.on_tap_last(aux_candidates, stage_fn=lambda a: a, compute_stream=c_stream)
    with pytest.raises(RuntimeError, match="already has an in-flight round"):
        runner.run_step(
            target_prefix_fn=lambda: (torch.tensor([1.0]), aux_candidates),
            target_suffix_fn=lambda h: h,
            compute_stream=c_stream,
        )
    ctrl.abort_in_flight()
    ctrl.control.clear_halt_flags()

    # 3. Stop flag forces serial fallback AND cross-stream join orders other_stream after compute!
    ctrl.control.request_stop()
    log.clear()
    overlapped = ctrl.on_tap_last(
        aux_candidates, stage_fn=lambda a: a * 2.0, compute_stream=c_stream
    )
    assert overlapped is False
    fb_out = ctrl.join(target_stream=other_stream)
    assert torch.equal(fb_out, aux_candidates * 2.0)
    assert "fb_evt.record(compute)" in log
    assert "other.wait(fb_evt)" in log

    # 3b. Serial fallback stage_fn failure poisons and drains producer_stream!
    log.clear()
    with pytest.raises(RuntimeError, match="fb boom"):
        ctrl.on_tap_last(
            aux_candidates,
            stage_fn=lambda aux: (_ for _ in ()).throw(RuntimeError("fb boom")),
            compute_stream=c_stream,
        )
    assert ctrl.control.poison_flag != 0
    assert "compute.sync()" in log
    assert not ctrl.in_flight

    # 4. Exception inside overlapped stage_fn drains draft_stream before clearing in_flight.
    ctrl.control.clear_halt_flags()
    log.clear()
    with pytest.raises(RuntimeError, match="boom"):
        ctrl.on_tap_last(
            aux_candidates,
            stage_fn=lambda aux: (_ for _ in ()).throw(RuntimeError("boom")),
            compute_stream=c_stream,
        )
    assert ctrl.control.poison_flag != 0
    assert "draft.sync()" in log
    assert not ctrl.in_flight
    assert not ctrl.unrecovered_failure

    # 5. Exception inside commit_fn MUST fail closed (_unrecovered_failure) and drain compute_stream!
    ctrl.control.clear_halt_flags()
    log.clear()
    bad_commit_runner = PreparedSpectreGreenDFlash2(
        ctrl,
        stage_fn=lambda aux: aux * 2.0,
        commit_fn=lambda _s, _t: (_ for _ in ()).throw(RuntimeError("partial kv write")),
    )
    with pytest.raises(RuntimeError, match="partial kv write"):
        bad_commit_runner.run_step(
            target_prefix_fn=lambda: (torch.tensor([1.0]), aux_candidates),
            target_suffix_fn=lambda h: h,
            compute_stream=c_stream,
        )
    assert ctrl.unrecovered_failure is True
    assert "compute.sync()" in log
    with pytest.raises(RuntimeError, match="unrecovered GPU failure"):
        runner.run_step(
            target_prefix_fn=lambda: (torch.tensor([1.0]), aux_candidates),
            target_suffix_fn=lambda h: h,
            compute_stream=c_stream,
        )

    # 6. If draft_stream drain sync itself fails on a fresh controller, _unrecovered_failure latches!
    ctrl2 = SpectreGreenDraftController(
        SpectreGreenConfig(),
        partition=part,
        event_factory=_ev_factory,
    )
    d_stream.fail_sync = True
    with pytest.raises(RuntimeError, match="boom2"):
        ctrl2.on_tap_last(
            aux_candidates,
            stage_fn=lambda aux: (_ for _ in ()).throw(RuntimeError("boom2")),
            compute_stream=c_stream,
        )
    assert ctrl2.unrecovered_failure is True
    with pytest.raises(RuntimeError, match="unrecovered GPU failure"):
        ctrl2.on_tap_last(aux_candidates, stage_fn=lambda a: a, compute_stream=c_stream)

    part.close()


def test_spectre_green_capture_and_stream_mismatch_guards(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    log: list[str] = []
    caller_stream = _FakeStream("caller", log)
    c_stream = _FakeStream("compute", log)
    d_stream = _FakeStream("draft", log)
    drv = _FakeDriver(total_sms=188)
    part = SpectreGreenPartition.create(
        0,
        worker_sm_count=16,
        driver=drv,
        stream_factory=lambda h, dev: d_stream if int(h) == 105 else c_stream,
    )
    ctrl = SpectreGreenDraftController(
        SpectreGreenConfig(),
        partition=part,
        event_factory=lambda: _FakeEvent("ev", log),
    )
    runner = PreparedSpectreGreenDFlash2(ctrl, stage_fn=lambda aux: aux)

    # Mismatched caller_stream vs compute_stream during graph capture MUST fail BEFORE prefix!
    monkeypatch.setattr(
        spectre_green_mod,
        "_resolve_active_stream",
        lambda explicit: caller_stream if explicit is None else explicit,
    )
    monkeypatch.setattr(
        spectre_green_mod,
        "_is_stream_capturing",
        lambda s: s is caller_stream,
    )
    prefix_called = False

    def _prefix():
        nonlocal prefix_called
        prefix_called = True
        return torch.tensor([1.0]), torch.tensor([2.0])

    with pytest.raises(RuntimeError, match="capture directly on compute_stream"):
        runner.run_step(
            target_prefix_fn=_prefix,
            target_suffix_fn=lambda h: h,
            compute_stream=c_stream,
        )
    assert prefix_called is False

    # bind_capture MUST reject when the active writer stream mismatches the bound compute_stream!
    meta = SimpleNamespace(
        positions=torch.arange(2, dtype=torch.int64),
        starts=torch.zeros(1, dtype=torch.int64),
    )
    cap = PreparedContextCapture(meta, columns=8, window=4)
    runner.bind_capture(cap, compute_stream=c_stream)
    st = cap.begin()
    with pytest.raises(RuntimeError, match="different CUDA stream"):
        cap(st, torch.ones((2, 8), dtype=torch.bfloat16), 0)

    part.close()


def test_prepared_context_capture_one_shot_and_overwrite_guard() -> None:
    """PreparedContextCapture fires on_tap_complete once and forbids post-handoff overwrite."""
    meta = SimpleNamespace(
        positions=torch.arange(4, dtype=torch.int64),
        starts=torch.zeros(1, dtype=torch.int64),
    )
    calls: list[torch.Tensor] = []
    cap = PreparedContextCapture(
        meta,
        columns=16,
        window=8,
        on_tap_complete=lambda st: calls.append(st[0].clone()),
    )
    h0 = torch.full((4, 8), 1.0, dtype=torch.bfloat16)
    h1 = torch.full((4, 8), 2.0, dtype=torch.bfloat16)

    state = cap.begin()
    state = cap(state, h0, 0)
    assert len(calls) == 0
    state = cap(state, h1, 8)
    assert len(calls) == 1
    # Overwriting the handed-off buffer before begin() MUST fail closed!
    with pytest.raises(RuntimeError, match="already handed off"):
        cap(state, h1, 8)
    with pytest.raises(RuntimeError, match="already handed off"):
        cap.write_selected(state, h1, 8)
    assert len(calls) == 1

    # Next begin() starts a fresh round and fires cleanly once.
    state2 = cap.begin()
    cap.write_selected(state2, h0, 0)
    cap.write_selected(state2, h1, 8)
    assert len(calls) == 2

    # Default behavior (on_tap_complete=None) remains completely unchanged.
    plain = PreparedContextCapture(meta, columns=16, window=8)
    st_plain = plain.begin()
    plain(st_plain, h0, 0)
    plain(st_plain, h1, 8)
    plain(st_plain, h1, 8)
    assert plain.on_tap_complete is None


def test_build_spectre_persistent_worker_against_real_ignition_class() -> None:
    """Validate against the REAL installed ignition.preparation.execution.PersistentWorker."""
    from ignition.preparation.execution import PersistentWorker

    cfg = SpectreGreenConfig(worker_sm_count=16)
    sentinel_graph = object()
    worker = build_spectre_persistent_worker(
        name="spectre_dflash2",
        graph=sentinel_graph,
        config=cfg,
    )
    assert isinstance(worker, PersistentWorker)
    assert worker.name == "spectre_dflash2"
    assert worker.graph is sentinel_graph
    assert worker.worker_sm_count == 16
    assert worker.stop_flag_buffer == cfg.control_buffer_name
    assert worker.stop_flag_offset == SPECTRE_STOP_FLAG_OFFSET


def test_bench_spectre_green_dry_run_and_non_aliasing_math_on_cpu() -> None:
    bench_path = Path(__file__).resolve().parents[2] / "tools/bench_spectre_green.py"
    spec = importlib.util.spec_from_file_location("bench_spectre_green", bench_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    args = mod.parse_args(["--dry-run", "--batches", "1,4", "--worker-sms", "16"])
    mod.run_dry_run(args)

    # Verify ping-pong target + context-conditioned draft matches out-of-place reference on CPU!
    wl = mod._make_workload(
        batch=2,
        block_size=4,
        target_hidden=32,
        draft_hidden=16,
        trailing_layers=4,
        draft_layers=3,
        vocab_shortlist=24,
        device=torch.device("cpu"),
    )
    ref_t, ref_kv, ref_dr = mod._run_reference_out_of_place(wl, block_size=4)
    tmp_t0 = torch.empty((2, 32), dtype=torch.bfloat16)
    tmp_t1 = torch.empty((2, 32), dtype=torch.bfloat16)
    out_t = torch.empty((2, 24), dtype=torch.bfloat16)
    tmp_ctx = torch.empty((2, 16), dtype=torch.bfloat16)
    out_kv = torch.empty((2, 16), dtype=torch.bfloat16)
    tmp_dr0 = torch.empty((8, 16), dtype=torch.bfloat16)
    tmp_dr1 = torch.empty((8, 16), dtype=torch.bfloat16)
    out_dr = torch.empty((8, 24), dtype=torch.bfloat16)

    mod._run_target_tail(wl, tmp_t0=tmp_t0, tmp_t1=tmp_t1, out_logits=out_t)
    mod._run_dflash2_draft(
        wl,
        block_size=4,
        tmp_ctx=tmp_ctx,
        out_kv=out_kv,
        tmp_dr0=tmp_dr0,
        tmp_dr1=tmp_dr1,
        out_draft_logits=out_dr,
    )
    assert torch.equal(out_t, ref_t)
    assert torch.equal(out_kv, ref_kv)
    assert torch.equal(out_dr, ref_dr)

    # Prove draft logits genuinely depend on out_kv (perturbing tapped_aux changes out_dr)!
    wl2 = dict(wl)
    wl2["tapped_aux"] = wl["tapped_aux"] + 1.0
    out_dr2 = torch.empty_like(out_dr)
    mod._run_dflash2_draft(
        wl2,
        block_size=4,
        tmp_ctx=tmp_ctx,
        out_kv=out_kv,
        tmp_dr0=tmp_dr0,
        tmp_dr1=tmp_dr1,
        out_draft_logits=out_dr2,
    )
    assert not torch.equal(out_dr, out_dr2)


def _exercise_sm120_partition(
    part: SpectreGreenPartition, device: torch.device
) -> dict[str, object]:
    """Run real SM120 controller + CUDA Graph capture/replay and return pure-Python checks.

    Never executes pytest assertions inside this function so neither pytest
    rewritten assertion locals nor AssertionError tracebacks can retain
    CUDA tensors with record_stream(draft_stream) across partition.close().
    """
    graph = None
    runner = ctrl = None
    aux = mid = w_t1 = w_t2 = w_ctx = w_dr = None
    tmp_t = out_t = out_ctx = out_dr = committed_ring = None
    eager_ctx = eager_dr = None
    new_aux = new_mid = ref_t = ref_ctx = ref_dr = zeros_tail = None
    try:
        g = torch.Generator(device="cpu").manual_seed(1234)
        b_rows, h_target, h_draft = 4, 2048, 1024
        aux = (torch.randn((b_rows, h_target), generator=g) * 0.2).to(
            device=device, dtype=torch.bfloat16
        )
        mid = (torch.randn((b_rows, h_target), generator=g) * 0.2).to(
            device=device, dtype=torch.bfloat16
        )
        w_t1 = (torch.randn((h_target, h_target), generator=g) * 0.02).to(
            device=device, dtype=torch.bfloat16
        )
        w_t2 = (torch.randn((h_target, h_target), generator=g) * 0.02).to(
            device=device, dtype=torch.bfloat16
        )
        w_ctx = (torch.randn((h_target, h_draft), generator=g) * 0.02).to(
            device=device, dtype=torch.bfloat16
        )
        w_dr = (torch.randn((h_draft, h_draft), generator=g) * 0.02).to(
            device=device, dtype=torch.bfloat16
        )
        torch.cuda.synchronize(device)

        tmp_t = torch.empty((b_rows, h_target), device=device, dtype=torch.bfloat16)
        out_t = torch.empty((b_rows, h_target), device=device, dtype=torch.bfloat16)
        out_ctx = torch.empty((b_rows, h_draft), device=device, dtype=torch.bfloat16)
        out_dr = torch.empty((b_rows, h_draft), device=device, dtype=torch.bfloat16)
        committed_ring = torch.zeros((b_rows, h_draft), device=device, dtype=torch.bfloat16)
        eager_ctx = torch.empty_like(out_ctx)
        eager_dr = torch.empty_like(out_dr)
        zeros_tail = torch.zeros((2, h_draft), device=device, dtype=torch.bfloat16)

        ctrl = SpectreGreenDraftController(SpectreGreenConfig(), partition=part)

        def _stage(a: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            torch.mm(a, w_ctx, out=out_ctx)
            torch.mm(out_ctx, w_dr, out=out_dr)
            return out_ctx, out_dr

        def _commit(staged: tuple[torch.Tensor, torch.Tensor], _target_out: torch.Tensor):
            committed_ring[:2].copy_(staged[0][:2])
            return committed_ring

        runner = PreparedSpectreGreenDFlash2(ctrl, stage_fn=_stage, commit_fn=_commit)

        def _run_once():
            return runner.run_step(
                target_prefix_fn=lambda: (mid, aux),
                target_suffix_fn=lambda h: (
                    torch.mm(h, w_t1, out=tmp_t),
                    torch.mm(tmp_t, w_t2, out=out_t),
                )[1],
                compute_stream=part.compute_stream,
                cross_stream_inputs=(aux, mid, w_t1, w_t2, w_ctx, w_dr),
            )

        # Warmup eager run through the actual PreparedSpectreGreenDFlash2 controller.
        _run_once()
        torch.cuda.synchronize(device)

        # Capture the ACTUAL PreparedSpectreGreenDFlash2.run_step into a CUDA Graph.
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=part.compute_stream):
            _run_once()
        torch.cuda.synchronize(device)

        def _bf16_close(got: torch.Tensor, ref: torch.Tensor) -> tuple[bool, float, float]:
            max_diff = float((got.float() - ref.float()).abs().max().item())
            cos = float(
                torch.nn.functional.cosine_similarity(
                    got.float().flatten(), ref.float().flatten(), dim=0
                ).item()
            )
            return bool(torch.allclose(got, ref, atol=1e-2, rtol=1e-2) and cos > 0.99999), max_diff, cos

        step_checks: list[dict[str, object]] = []
        # Replay 5 times with DISTINCT changing inputs each step.
        for step in range(5):
            gs = torch.Generator(device="cpu").manual_seed(5000 + step)
            new_aux = (torch.randn((b_rows, h_target), generator=gs) * 0.2).to(
                device=device, dtype=torch.bfloat16
            )
            new_mid = (torch.randn((b_rows, h_target), generator=gs) * 0.2).to(
                device=device, dtype=torch.bfloat16
            )
            aux.copy_(new_aux)
            mid.copy_(new_mid)
            out_t.zero_()
            out_ctx.zero_()
            out_dr.zero_()
            committed_ring.zero_()
            torch.cuda.synchronize(device)

            with torch.cuda.stream(part.compute_stream):
                graph.replay()
            torch.cuda.synchronize(device)

            # Compare against 188-SM full-GPU out-of-place reference (BF16 GEMM reduction tolerance).
            ref_t = (new_mid @ w_t1) @ w_t2
            ref_ctx = new_aux @ w_ctx
            ref_dr = ref_ctx @ w_dr
            ok_t, max_t, cos_t = _bf16_close(out_t, ref_t)
            ok_ctx, max_ctx, cos_ctx = _bf16_close(out_ctx, ref_ctx)
            ok_dr, max_dr, cos_dr = _bf16_close(out_dr, ref_dr)
            ok_ring_acc = bool(torch.equal(committed_ring[:2], out_ctx[:2]))
            ok_ring_rej = bool(torch.equal(committed_ring[2:], zeros_tail))

            # Also verify 0-ULP bit-exactness of graph replay vs eager on the SAME 16-SM draft stream.
            with torch.cuda.stream(part.draft_stream):
                torch.mm(aux, w_ctx, out=eager_ctx)
                torch.mm(eager_ctx, w_dr, out=eager_dr)
            part.draft_stream.synchronize()
            graph_vs_eager_exact = bool(
                torch.equal(out_ctx, eager_ctx) and torch.equal(out_dr, eager_dr)
            )
            step_checks.append(
                {
                    "step": step,
                    "ok_t": ok_t,
                    "ok_ctx": ok_ctx,
                    "ok_dr": ok_dr,
                    "ok_ring_acc": ok_ring_acc,
                    "ok_ring_rej": ok_ring_rej,
                    "graph_vs_eager_exact": graph_vs_eager_exact,
                    "max_diffs": (max_t, max_ctx, max_dr),
                    "cos": (cos_t, cos_ctx, cos_dr),
                }
            )

        snap = ctrl.control.snapshot_metrics()
        return {
            "rounds_overlapped": snap.rounds_overlapped,
            "draft_joins": snap.draft_joins,
            "steps": step_checks,
        }
    finally:
        # Explicitly retire CUDA Graph, closures, cuBLAS workspaces, and ALL CUDA tensors
        # BEFORE partition.close().
        graph = None
        _run_once = _stage = _commit = _bf16_close = None  # type: ignore[assignment]
        runner = ctrl = None
        aux = mid = w_t1 = w_t2 = w_ctx = w_dr = None
        tmp_t = out_t = out_ctx = out_dr = committed_ring = None
        eager_ctx = eager_dr = None
        new_aux = new_mid = ref_t = ref_ctx = ref_dr = zeros_tail = None
        clear_cublas = getattr(torch._C, "_cuda_clearCublasWorkspaces", None)
        if clear_cublas is not None:
            clear_cublas()
        gc.collect()
        torch.cuda.synchronize(device)
        torch.cuda.empty_cache()


@pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS", "0") != "1"
    or not torch.cuda.is_available()
    or torch.cuda.get_device_capability(0)[0] != 12,
    reason="requires live Blackwell SM120 GPU with FLARE_RUN_CUDA_TESTS=1",
)
def test_spectre_green_sm120_real_partition_controller_and_graph_replay() -> None:
    """Live SM120 proof: real Green Context split + actual controller CUDA Graph replay."""
    device = torch.device("cuda", 0)
    with SpectreGreenPartition.create(device, worker_sm_count=16) as part:
        try:
            draft_sms = part.draft_sm_count
            compute_sms = part.compute_sm_count
            total_sms = part.total_sm_count
            report = _exercise_sm120_partition(part, device)
        finally:
            clear_cublas = getattr(torch._C, "_cuda_clearCublasWorkspaces", None)
            if clear_cublas is not None:
                clear_cublas()
            gc.collect()
            torch.cuda.synchronize(device)
            torch.cuda.empty_cache()

    # Assert strictly AFTER partition.close() so AssertionError tracebacks hold zero CUDA tensors.
    assert draft_sms >= 16
    assert compute_sms > 0
    assert draft_sms + compute_sms <= total_sms
    assert int(report["rounds_overlapped"]) >= 2
    assert int(report["draft_joins"]) >= 2
    steps = report["steps"]
    assert isinstance(steps, list) and len(steps) == 5
    for st in steps:
        assert st["ok_t"], st
        assert st["ok_ctx"], st
        assert st["ok_dr"], st
        assert st["ok_ring_acc"], st
        assert st["ok_ring_rej"], st
        assert st["graph_vs_eager_exact"], st
