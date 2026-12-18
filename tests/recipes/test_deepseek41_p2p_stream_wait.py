# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Unit and CUDA-graph capture/replay tests for DeepSeek V4.1 P2P side-stream waits."""

from __future__ import annotations

import contextlib
import os
from types import SimpleNamespace

import pytest
import torch

from hyperflare_recipes.components import collectives
from hyperflare_recipes.recipes.deepseek41 import decoder as ds41_decoder
from hyperflare_recipes.recipes.deepseek41 import engram as ds41_engram


class _FakeCudaTensor:
    is_cuda = True
    device = torch.device("cpu")


class _RecordingStream:
    def __init__(self, calls: list[tuple[str, object]], tag: str = "target") -> None:
        self._calls = calls
        self._tag = tag

    def wait_stream(self, other) -> None:
        self._calls.append((f"{self._tag}.wait_stream", other))

    def wait_event(self, event) -> None:
        self._calls.append((f"{self._tag}.wait_event", event))


@pytest.mark.parametrize(
    "wait_rs_handle,p2p_event,signal_stream_handle,signal_event_handle",
    [
        (42, "fake_p2p_ev", 0, -1),
        (42, "fake_p2p_ev", 67890, 7),
        (42, None, 0, -1),
        (999, "fake_p2p_ev", 0, -1),  # unknown handle in _OWNERS
        (-1, "fake_p2p_ev", 0, -1),  # disabled handle ignores event
        (-1, None, 0, -1),
    ],
)
def test_engram_lookup_a2a_chunk_on_stream_unconditionally_waits_main(
    monkeypatch, wait_rs_handle, p2p_event, signal_stream_handle, signal_event_handle
):
    calls: list[tuple[str, object]] = []
    main_stream = object()
    target_stream = _RecordingStream(calls, tag="target")
    signal_stream = _RecordingStream(calls, tag="signal")
    fake_owner = SimpleNamespace(runtime=SimpleNamespace(p2p_done_event=p2p_event))
    ext_stream_args: list[tuple[int, object]] = []

    class _RecordingEvent:
        def record(self, stream) -> None:
            calls.append(("signal_ev.record", stream))

    signal_ev = _RecordingEvent()
    fake_event_slot = SimpleNamespace(get=lambda: signal_ev)

    def _fake_external_stream(handle, device=None):
        ext_stream_args.append((handle, device))
        if handle == 12345:
            return target_stream
        if handle == 67890:
            return signal_stream
        raise AssertionError(f"unexpected stream handle: {handle}")

    @contextlib.contextmanager
    def _fake_stream_ctx(s):
        calls.append(("enter_stream", s))
        yield

    monkeypatch.setattr(torch.cuda, "current_stream", lambda _dev: main_stream)
    monkeypatch.setattr(torch.cuda, "ExternalStream", _fake_external_stream)
    monkeypatch.setattr(torch.cuda, "stream", _fake_stream_ctx)
    monkeypatch.setattr(collectives, "_OWNERS", {42: fake_owner})
    monkeypatch.setattr(ds41_decoder, "_MLP1_EVENTS", {7: fake_event_slot})
    monkeypatch.setattr(
        ds41_engram,
        "_run_lookup_a2a_chunk",
        lambda *args, **kwargs: calls.append(("run_lookup", None)),
    )

    dummy = _FakeCudaTensor()
    ds41_decoder._engram_lookup_a2a_chunk_on_stream._init_fn(
        dummy,
        dummy,
        dummy,
        dummy,
        dummy,
        dummy,
        dummy,
        0,
        64,
        64,
        128,
        3,
        8,
        8,
        1024,
        False,
        12345,
        0,
        0,
        0,
        wait_rs_handle,
        signal_stream_handle,
        signal_event_handle,
    )

    expected: list[tuple[str, object]] = [("target.wait_stream", main_stream)]
    if wait_rs_handle == 42 and p2p_event is not None:
        expected.append(("target.wait_event", p2p_event))
    expected.extend([("enter_stream", target_stream), ("run_lookup", None)])
    expected_ext = [(12345, dummy.device)]
    if signal_stream_handle != 0 and signal_event_handle >= 0:
        expected.extend([("signal_ev.record", target_stream), ("signal.wait_event", signal_ev)])
        expected_ext.append((signal_stream_handle, dummy.device))
    assert calls == expected
    assert ext_stream_args == expected_ext


@pytest.mark.parametrize(
    "wait_rs_handle,p2p_event",
    [
        (99, "fake_p2p_ev"),
        (99, None),
        (999, "fake_p2p_ev"),  # unknown handle in _OWNERS
        (-1, "fake_p2p_ev"),  # disabled handle ignores event
        (-1, None),
    ],
)
def test_engram_gather_kconcat_views3_seg_dma_on_p2p_unconditionally_waits_main(
    monkeypatch, wait_rs_handle, p2p_event
):
    calls: list[tuple[str, object]] = []
    main_stream = object()
    target_stream = _RecordingStream(calls, tag="target")
    fake_owner = SimpleNamespace(runtime=SimpleNamespace(p2p_done_event=p2p_event))
    fake_op = SimpleNamespace(_pending_dma_views=None)
    ext_stream_args: list[tuple[int, object]] = []

    def _fake_external_stream(handle, device=None):
        ext_stream_args.append((handle, device))
        return target_stream

    @contextlib.contextmanager
    def _fake_stream_ctx(s):
        calls.append(("enter_stream", s))
        yield

    monkeypatch.setattr(torch.cuda, "current_stream", lambda _dev: main_stream)
    monkeypatch.setattr(torch.cuda, "ExternalStream", _fake_external_stream)
    monkeypatch.setattr(torch.cuda, "stream", _fake_stream_ctx)
    monkeypatch.setattr(collectives, "_OWNERS", {99: fake_owner})
    monkeypatch.setattr(ds41_engram, "_ENGRAM_VIEWS3_OPS", {7: fake_op})
    monkeypatch.setattr(
        ds41_engram,
        "_exec_engram_views3_seg_gather",
        lambda op, sv, sc: calls.append(("exec_gather", op)) or ("views",),
    )

    dummy = _FakeCudaTensor()
    ds41_engram._start_engram_gather_kconcat_views3_seg_dma_on_p2p._init_fn(
        dummy,
        dummy,
        dummy,
        [],
        7,
        54321,
        wait_rs_handle,
    )

    expected: list[tuple[str, object]] = [("target.wait_stream", main_stream)]
    if wait_rs_handle == 99 and p2p_event is not None:
        expected.append(("target.wait_event", p2p_event))
    expected.extend([("enter_stream", target_stream), ("exec_gather", fake_op)])
    assert calls == expected
    assert ext_stream_args == [(54321, dummy.device)]
    assert fake_op._pending_dma_views == ("views",)


class _RsOwnerStub:
    def __init__(self, p2p_done_event: torch.cuda.Event) -> None:
        self.runtime = SimpleNamespace(p2p_done_event=p2p_done_event)


class _SingleGpuGatherRuntime:
    def __init__(self, dst_vals: torch.Tensor, dst_sc: torch.Tensor) -> None:
        self.dst_vals = dst_vals
        self.dst_sc = dst_sc
        self.stream_handles: list[int] = []

    def all_gather_segments_to_scratch(
        self,
        segments: tuple[torch.Tensor, torch.Tensor],
        *,
        shard_shape: tuple[int, int],
        dtype: torch.dtype,
        plan: object,
        local_view: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        assert shard_shape == (3, 256)
        assert dtype == torch.uint8
        assert local_view is segments[0]
        self.stream_handles.append(int(torch.cuda.current_stream(segments[0].device).cuda_stream))
        self.dst_vals.copy_(segments[0])
        self.dst_sc.copy_(segments[1])
        return (self.dst_vals, self.dst_sc)


class _Views3OpStub:
    def __init__(self, runtime: _SingleGpuGatherRuntime) -> None:
        self.gather = SimpleNamespace(runtime=runtime, plan=None)
        self.v_block_rows = 2
        self.s_block_rows = 1
        self._pending_dma_views = None


@pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1" or not torch.cuda.is_available(),
    reason="requires FLARE_RUN_CUDA_TESTS=1 and CUDA device",
)
@torch.no_grad()
def test_cuda_graph_capture_and_replay_p2p_stream_wait_custom_ops():
    """Capture and replay both public P2P-wait custom ops with recorded and unrecorded events."""
    device = torch.device("cuda", 0)
    world = 2
    shard_rows = 4
    chunk_rows = 4
    begin = 0
    half_tokens = 8
    tokens = 8
    local_heads = 2
    staged_heads = 2
    table_rows = 64

    capture_weight_cpu = (
        torch.linspace(-1.5, 1.5, tokens * staged_heads * 256, dtype=torch.float32)
        .reshape(tokens * staged_heads, 256)
        .to(torch.float8_e4m3fn)
        .view(torch.uint8)
        .contiguous()
    )
    replay_weight_cpu = (
        torch.linspace(2.0, -2.0, tokens * staged_heads * 256, dtype=torch.float32)
        .reshape(tokens * staged_heads, 256)
        .to(torch.float8_e4m3fn)
        .view(torch.uint8)
        .contiguous()
    )
    scales_cpu = (
        (125 + (torch.arange(tokens * staged_heads * 8, dtype=torch.int64) % 5))
        .to(torch.uint8)
        .reshape(tokens * staged_heads, 8)
        .contiguous()
    )
    hashes_cpu = (
        torch.arange(tokens * staged_heads, dtype=torch.int32).reshape(tokens, staged_heads) % table_rows
    ).contiguous()
    hashes_cpu[1, 1] = -1
    capture_count_cpu = torch.tensor([6], dtype=torch.int32)
    replay_count_cpu = torch.tensor([5], dtype=torch.int32)
    rank_cpu = torch.tensor([0], dtype=torch.int32)

    capture_vals_cpu = (torch.arange(2 * 256, dtype=torch.int64) % 251).to(torch.uint8).reshape(2, 256).contiguous()
    capture_sc_cpu = (torch.arange(256, dtype=torch.int64) % 199).to(torch.uint8).reshape(1, 256).contiguous()
    replay_vals_cpu = (
        ((torch.arange(2 * 256, dtype=torch.int64) * 3 + 7) % 251).to(torch.uint8).reshape(2, 256).contiguous()
    )
    replay_sc_cpu = (
        ((torch.arange(256, dtype=torch.int64) * 5 + 11) % 199).to(torch.uint8).reshape(1, 256).contiguous()
    )

    expected_out = torch.empty((world, chunk_rows, local_heads, 256), dtype=torch.bfloat16)
    ds41_engram._lookup_a2a_chunk_cpu(
        replay_weight_cpu,
        scales_cpu,
        hashes_cpu,
        replay_count_cpu,
        rank_cpu,
        expected_out,
        begin=begin,
        chunk_rows=chunk_rows,
        shard_rows=shard_rows,
        half_tokens=half_tokens,
        world=world,
        local_heads=local_heads,
        staged_heads=staged_heads,
        table_rows=table_rows,
        strided_rank=False,
    )
    assert bool((expected_out != 0).any())

    def _run_case(record_p2p_event: bool) -> None:
        compute_stream = torch.cuda.Stream(device=device)
        p2p_stream = torch.cuda.Stream(device=device)
        lookup_stream = torch.cuda.Stream(device=device)
        gather_stream = torch.cuda.Stream(device=device)
        compute_handle = int(compute_stream.cuda_stream)
        lookup_handle = int(lookup_stream.cuda_stream)
        gather_handle = int(gather_stream.cuda_stream)

        source = torch.empty((1,), dtype=torch.bfloat16, device=device)
        staged_weight = capture_weight_cpu.to(device)
        weight = torch.zeros_like(staged_weight)
        scales = scales_cpu.to(device)
        hashes = hashes_cpu.to(device)
        count = capture_count_cpu.to(device)
        rank_tensor = rank_cpu.to(device)
        out = torch.full((world, chunk_rows, local_heads, 256), -99.0, dtype=torch.bfloat16, device=device)

        staged_vals = capture_vals_cpu.to(device)
        staged_sc = capture_sc_cpu.to(device)
        source_vals = torch.zeros_like(staged_vals)
        source_sc = torch.zeros_like(staged_sc)
        dst_vals = torch.zeros_like(staged_vals)
        dst_sc = torch.zeros_like(staged_sc)
        dma_token = torch.empty((1,), dtype=torch.uint8, device=device)
        p2p_scratch = torch.zeros((1,), dtype=torch.int32, device=device)

        p2p_done_event = torch.cuda.Event()
        rs_owner = _RsOwnerStub(p2p_done_event)
        gather_rt = _SingleGpuGatherRuntime(dst_vals, dst_sc)
        gather_op = _Views3OpStub(gather_rt)
        sig_slot = ds41_decoder._Mlp1EventSlot()
        owner_handle = next(collectives._HANDLES)
        op_handle = next(ds41_engram._ENGRAM_VIEWS3_HANDLES)
        collectives._OWNERS[owner_handle] = rs_owner
        ds41_engram._ENGRAM_VIEWS3_OPS[op_handle] = gather_op

        def _run_step() -> None:
            if record_p2p_event:
                p2p_stream.wait_stream(compute_stream)
                with torch.cuda.stream(p2p_stream):
                    p2p_scratch.add_(1)
                    p2p_done_event.record(p2p_stream)
            # Mutate side-stream inputs on compute_stream after p2p_stream forks so
            # both custom ops must establish a main -> side-stream wait edge.
            weight.copy_(staged_weight)
            source_vals.copy_(staged_vals)
            source_sc.copy_(staged_sc)

            torch.ops.flare.engram_lookup_a2a_chunk_on_stream(
                source,
                weight,
                scales,
                hashes,
                count,
                rank_tensor,
                out,
                begin,
                chunk_rows,
                shard_rows,
                half_tokens,
                world,
                local_heads,
                staged_heads,
                table_rows,
                False,
                lookup_handle,
                0,
                0,
                0,
                owner_handle,
                compute_handle,
                sig_slot.handle,
            )
            torch.ops.flare.start_engram_gather_kconcat_views3_seg_dma_on_p2p(
                source_vals,
                source_sc,
                dma_token,
                [],
                op_handle,
                gather_handle,
                owner_handle,
            )
            compute_stream.wait_stream(gather_stream)
            if record_p2p_event:
                compute_stream.wait_stream(p2p_stream)

        try:
            # Warm up Triton compilation and lazy event creation outside capture.
            with torch.cuda.stream(compute_stream):
                _run_step()
            torch.cuda.synchronize(device)

            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=compute_stream):
                _run_step()

            # Reset scratch/outputs and stage distinct replay inputs outside the graph.
            out.fill_(-77.0)
            weight.zero_()
            source_vals.zero_()
            source_sc.zero_()
            dst_vals.zero_()
            dst_sc.zero_()
            p2p_scratch.zero_()
            staged_weight.copy_(replay_weight_cpu)
            staged_vals.copy_(replay_vals_cpu)
            staged_sc.copy_(replay_sc_cpu)
            count.copy_(replay_count_cpu)
            torch.cuda.synchronize(device)

            with torch.cuda.stream(compute_stream):
                graph.replay()
            torch.cuda.synchronize(device)

            assert torch.equal(out.cpu(), expected_out), f"lookup mismatch (record_p2p_event={record_p2p_event})"
            assert torch.equal(dst_vals.cpu(), replay_vals_cpu), f"vals mismatch (record_p2p_event={record_p2p_event})"
            assert torch.equal(dst_sc.cpu(), replay_sc_cpu), f"sc mismatch (record_p2p_event={record_p2p_event})"
            assert int(p2p_scratch.item()) == (1 if record_p2p_event else 0)
            assert gather_rt.stream_handles == [gather_handle, gather_handle]
            assert gather_op._pending_dma_views == (dst_vals, dst_sc)
        finally:
            collectives._OWNERS.pop(owner_handle, None)
            ds41_engram._ENGRAM_VIEWS3_OPS.pop(op_handle, None)
            ds41_decoder._MLP1_EVENTS.pop(sig_slot.handle, None)

    for record_p2p_event in (True, False):
        _run_case(record_p2p_event)
