# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Tests for differential-sentinel export-disposable scratch read detection."""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest
import torch

from qualify.disposable_replay import (
    DEFAULT_SENTINELS,
    DisposableReplayError,
    check_disposable_sentinel_replay,
    collect_disposable_ranges,
    fill_disposable_ranges,
    main as cli_main,
    split_ranges_at_allocation_boundaries,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def _run_cuda_snippet(code: str) -> None:
    env = dict(os.environ)
    existing = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{REPO_ROOT}:{existing}" if existing else str(REPO_ROOT)
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=REPO_ROOT,
        env=env,
        text=True,
        capture_output=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stdout + result.stderr


class _PoolStub:
    def __init__(self, pool_id: tuple[int, int]):
        self.id = pool_id


class _NumericStorageStub:
    def __init__(self, spans=()):
        self._spans = tuple(spans)

    def ranges(self):
        return list(self._spans)


class _StorageStub:
    def __init__(
        self,
        *,
        device: int = 0,
        dynamic_regions=(),
        graph_pool_id=(0, 10),
        cublas_pool_id=(0, 11),
        warmup_pool_id=(0, 12),
        unused=(),
        numeric_spans=(),
    ):
        self.device = device
        self.dynamic_regions = tuple(dynamic_regions)
        self.graph_pool = _PoolStub(graph_pool_id)
        self._cublas_workspace_pool = (
            None if cublas_pool_id is None else _PoolStub(cublas_pool_id)
        )
        self._warmup_pool = (
            None if warmup_pool_id is None else _PoolStub(warmup_pool_id)
        )
        self._unused = tuple(unused)
        self.numeric_storage = _NumericStorageStub(numeric_spans)

    def unused_ranges(self, *, snapshot=None):
        return self._unused


def test_collect_disposable_ranges_excludes_dynamic_and_includes_pools_and_unused():
    dynamic = SimpleNamespace(address=0x5000, extent=0x1000)
    storage = _StorageStub(
        device=0,
        dynamic_regions=(dynamic,),
        graph_pool_id=(0, 10),
        cublas_pool_id=(0, 11),
        warmup_pool_id=(0, 12),
        unused=((0x9000, 0x9400), (0xA000, 0xA000)),
    )
    prepared = SimpleNamespace(
        export_zero_ranges=(
            (0x1000, 0x200),
            (0x1000, 0x200),
            (0x2000, 0),
            (0x5200, 0x100),
        )
    )
    snapshot = [
        {
            "device": 0,
            "segment_pool_id": (0, 10),
            "address": 0x6000,
            "total_size": 0x800,
        },
        {
            "device": 0,
            "segment_pool_id": (0, 11),
            "address": 0x7000,
            "total_size": 0x400,
        },
        {
            "device": 0,
            "segment_pool_id": (0, 12),
            "address": 0x8000,
            "total_size": 0x400,
        },
        {
            "device": 1,
            "segment_pool_id": (0, 10),
            "address": 0xB000,
            "total_size": 0x400,
        },
        {
            "device": 0,
            "segment_pool_id": (0, 99),
            "address": 0xC000,
            "total_size": 0x400,
        },
    ]

    ranges = collect_disposable_ranges(prepared, storage=storage, snapshot=snapshot)
    assert ranges == (
        (0x1000, 0x200),
        (0x6000, 0x800),
        (0x7000, 0x400),
        (0x8000, 0x400),
        (0x9000, 0x400),
    )

    no_pools = collect_disposable_ranges(
        prepared,
        storage=storage,
        include_pools=False,
        include_unused=False,
        snapshot=snapshot,
    )
    assert no_pools == ((0x1000, 0x200),)

    with pytest.raises(ValueError, match="nonnegative"):
        collect_disposable_ranges(SimpleNamespace(export_zero_ranges=((0x1000, -4),)))
    with pytest.raises(ValueError, match="positive address"):
        collect_disposable_ranges(SimpleNamespace(export_zero_ranges=((0, 16),)))
    with pytest.raises(TypeError, match="integers"):
        collect_disposable_ranges(SimpleNamespace(export_zero_ranges=((True, 16),)))


def test_split_ranges_at_allocation_boundaries_never_merges_across_allocations():
    allocations = [
        (0x1000, 0x1000),
        (0x2000, 0x1000),
        (0x5000, 0x2000),
    ]

    def query(addr: int) -> tuple[int, int]:
        for base, size in allocations:
            if base <= addr < base + size:
                return base, size
        raise ValueError(f"unmapped {addr:#x}")

    split = split_ranges_at_allocation_boundaries(
        [
            (0x1800, 0x1000),
            (0x1000, 0x900),
            (0x5100, 0x200),
            (0x5200, 0x300),
        ],
        query_allocation=query,
    )
    assert split == (
        (0x1000, 0x1000),
        (0x2000, 0x800),
        (0x5100, 0x400),
    )

    with pytest.raises(ValueError, match="unmapped"):
        split_ranges_at_allocation_boundaries([(0x9000, 64)], query_allocation=query)

    with pytest.raises(ValueError, match="invalid range"):
        split_ranges_at_allocation_boundaries(
            [(0x1000, 64)], query_allocation=lambda _: (0x2000, 64)
        )


def test_differential_sentinels_catch_zero_init_scratch_read_and_second_graph_in_catalog():
    # Pin the distinction between zero-filling and differential sentinel poisoning:
    # scratch starts all-zero, so a single 0x00 fill cannot distinguish an uninitialized
    # read from a valid zero; default (0xA5, 0x5A) must catch it even when the buggy
    # graph runs second behind a clean graph, and allocation queries must happen once.
    step_input = torch.tensor([7, 11], dtype=torch.int32)
    scratch = torch.zeros((4,), dtype=torch.uint8)
    output = torch.zeros((2,), dtype=torch.int32)

    backing = {
        step_input.data_ptr(): step_input,
        scratch.data_ptr(): scratch,
        output.data_ptr(): output,
    }
    query_calls = 0
    fill_patterns: list[int] = []

    def query(addr: int) -> tuple[int, int]:
        nonlocal query_calls
        query_calls += 1
        t = backing[addr]
        return t.data_ptr(), t.nbytes

    def fake_memset(addr: int, fill_byte: int, size: int) -> None:
        t = backing[addr]
        assert size == t.nbytes
        t.view(torch.uint8).fill_(fill_byte)
        fill_patterns.append(fill_byte)

    class _CleanGraph:
        def replay(self):
            output.copy_(step_input * 2)

    class _ZeroInitBuggyGraph:
        def replay(self):
            # Bug: reads 1 byte of disposable scratch without writing it first.
            output[0] = step_input[0] + int(scratch[0].item())
            output[1] = step_input[1]

    prepared = SimpleNamespace(
        serving_graphs={
            "first_clean": _CleanGraph(),
            "second_buggy": _ZeroInitBuggyGraph(),
        },
        signatures={
            "first_clean": SimpleNamespace(kind="prefill", inputs=("token_ids",)),
            "second_buggy": SimpleNamespace(kind="decode", inputs=("token_ids",)),
        },
        buffers={"token_ids": step_input, "logits": output},
        export_zero_ranges=(
            (step_input.data_ptr(), step_input.nbytes),
            (scratch.data_ptr(), scratch.nbytes),
            (output.data_ptr(), output.nbytes),
        ),
        device=None,
    )

    # Under zero-only fill, the buggy read of scratch[0]==0 goes silently undetected.
    fill_disposable_ranges(
        prepared.export_zero_ranges,
        fill_byte=0x00,
        query_allocation=query,
        memset_fn=fake_memset,
    )
    step_input.copy_(torch.tensor([7, 11], dtype=torch.int32))
    prepared.serving_graphs["second_buggy"].replay()
    assert output.tolist() == [7, 11]

    # Single-pattern sentinels must be rejected by check_disposable_sentinel_replay.
    with pytest.raises(ValueError, match="at least two distinct"):
        check_disposable_sentinel_replay(
            prepared, sentinels=(0x00,), query_allocation=query, memset_fn=fake_memset
        )

    # Default differential sentinels (0xA5, 0x5A) catch second_buggy after first_clean passes.
    query_calls = 0
    fill_patterns.clear()
    with pytest.raises(DisposableReplayError, match="second_buggy.*logits.*0xa5.*0x5a"):
        check_disposable_sentinel_replay(
            prepared,
            stage_active=False,
            query_allocation=query,
            memset_fn=fake_memset,
        )
    # Ranges were pre-split once (3 ranges -> 3 queries), not re-queried per graph/pass.
    assert query_calls == 3
    assert set(fill_patterns) == set(DEFAULT_SENTINELS)


def test_partially_written_disposable_outputs_and_readiness_timestamps():
    # Multi-frame completion_records and prompt_logprobs only write active frame/rows;
    # readiness_timestamps advances monotonically on every launch. Clean graphs must
    # pass without false positives while active-slot scratch reads still fail loudly.
    step_input = torch.tensor([3, 5], dtype=torch.int32)
    scratch = torch.zeros((4,), dtype=torch.int32)
    completion_records = torch.full((2, 4), -777, dtype=torch.int32)
    prompt_logprobs = torch.full((2, 4), float("nan"), dtype=torch.float32)
    readiness_timestamps = torch.zeros((2,), dtype=torch.int64)
    clock = [1_000_000]

    backing = {
        scratch.data_ptr(): scratch,
        completion_records.data_ptr(): completion_records,
        prompt_logprobs.data_ptr(): prompt_logprobs,
    }

    def query(addr: int) -> tuple[int, int]:
        t = backing[addr]
        return t.data_ptr(), t.nbytes

    def fake_memset(addr: int, fill_byte: int, size: int) -> None:
        backing[addr].view(torch.uint8).fill_(fill_byte)

    class _PartialCleanGraph:
        def replay(self):
            # Only writes frame 0, slot 0 and advances wall-clock timestamp.
            scratch[:2].copy_(step_input * 4)
            completion_records[0, 0] = scratch[0]
            prompt_logprobs[0, :2] = scratch[:2].float()
            clock[0] += 5_100_000_000
            readiness_timestamps[0] = clock[0]

    prepared = SimpleNamespace(
        serving_graphs={"scored_prefill64": _PartialCleanGraph()},
        signatures={
            "scored_prefill64": SimpleNamespace(
                kind="scored_prefill", inputs=("token_ids",)
            )
        },
        buffers={
            "token_ids": step_input,
            "completion_records": completion_records,
            "prompt_logprobs": prompt_logprobs,
            "readiness_timestamps": readiness_timestamps,
        },
        export_zero_ranges=(
            (scratch.data_ptr(), scratch.nbytes),
            (completion_records.data_ptr(), completion_records.nbytes),
            (prompt_logprobs.data_ptr(), prompt_logprobs.nbytes),
        ),
        device=None,
    )

    report = check_disposable_sentinel_replay(
        prepared, stage_active=False, query_allocation=query, memset_fn=fake_memset
    )
    assert len(report.graphs) == 1
    assert report.graphs[0].checked_buffers == ("completion_records", "prompt_logprobs")
    assert set(report.graphs[0].mutated_buffers) == {
        "completion_records",
        "prompt_logprobs",
    }


def test_device_private_mutable_state_in_resources_restores_and_skips_weights():
    @dataclass
    class _RequestState:
        consumed_tokens: torch.Tensor
        rng_counter: torch.Tensor

    step_input = torch.tensor([4, 9], dtype=torch.int32)
    scratch = torch.zeros((4,), dtype=torch.int32)
    logits = torch.zeros((2,), dtype=torch.int32)
    req_state = _RequestState(
        consumed_tokens=torch.tensor([10], dtype=torch.int64),
        rng_counter=torch.tensor([0], dtype=torch.int64),
    )
    immutable_weight = torch.tensor([100, 200], dtype=torch.int32)
    storage = _StorageStub(
        numeric_spans=(
            (
                immutable_weight.data_ptr(),
                immutable_weight.data_ptr() + immutable_weight.nbytes,
            ),
        )
    )

    backing = {scratch.data_ptr(): scratch, logits.data_ptr(): logits}

    def query(addr: int) -> tuple[int, int]:
        t = backing[addr]
        return t.data_ptr(), t.nbytes

    def fake_memset(addr: int, fill_byte: int, size: int) -> None:
        backing[addr].view(torch.uint8).fill_(fill_byte)

    class _StatefulCleanGraph:
        def replay(self):
            # Depends on private request state and mutates it on every replay.
            req_state.consumed_tokens.add_(1)
            req_state.rng_counter.add_(1)
            logits[0] = step_input[0] + int(req_state.consumed_tokens[0].item())
            logits[1] = step_input[1] + int(immutable_weight[0].item())

    prepared = SimpleNamespace(
        serving_graphs={"decode1": _StatefulCleanGraph()},
        signatures={"decode1": SimpleNamespace(kind="decode", inputs=("token_ids",))},
        buffers={"token_ids": step_input, "logits": logits},
        resources=(req_state, immutable_weight),
        export_zero_ranges=(
            (scratch.data_ptr(), scratch.nbytes),
            (logits.data_ptr(), logits.nbytes),
        ),
        device=None,
    )

    report = check_disposable_sentinel_replay(
        prepared,
        storage=storage,
        include_pools=False,
        include_unused=False,
        stage_active=False,
        query_allocation=query,
        memset_fn=fake_memset,
    )
    assert len(report.graphs) == 1
    assert "resource[0].consumed_tokens" in report.graphs[0].checked_buffers
    assert "resource[0].consumed_tokens" in report.graphs[0].mutated_buffers
    # Immutable weight in numeric_storage was not snapshotted or checked as mutable state.
    assert all("resource[1]" not in name for name in report.graphs[0].checked_buffers)


def test_active_staging_executes_helios_catalog_and_clamps_device_region():
    # Simulate a minimal Helios catalog with init, prefill, decode, snapshot, restore, and vision
    # plus an elastic DeviceRegion with an unmapped tail and a strided persistent view.
    scratch = torch.zeros((8,), dtype=torch.int32)
    kv_backing = torch.tensor(
        [[1, 2], [3, 4], [900, 901], [902, 903]], dtype=torch.int32
    )
    region = SimpleNamespace(address=kv_backing.data_ptr(), nbytes=16, extent=32)
    storage = _StorageStub(device=0, dynamic_regions=(region,))
    strided_state = torch.zeros((4, 4), dtype=torch.int32)[
        :, ::2
    ]  # non-contiguous view

    buffers = {
        "frame_index": torch.zeros((1,), dtype=torch.int32),
        "submission_sequence": torch.zeros((1,), dtype=torch.int64),
        "admission_count": torch.zeros((1,), dtype=torch.int32),
        "admission_slots": torch.full((2,), -1, dtype=torch.int32),
        "admission_generations": torch.zeros((2,), dtype=torch.int64),
        "admission_max_new_tokens": torch.zeros((2,), dtype=torch.int32),
        "admission_parameters": torch.zeros((2, 6), dtype=torch.float32),
        "admission_top_k": torch.zeros((2,), dtype=torch.int32),
        "admission_seed_bits": torch.zeros((2,), dtype=torch.int64),
        "admission_eos_count": torch.zeros((2,), dtype=torch.int32),
        "admission_grammar_enabled": torch.zeros((2,), dtype=torch.int32),
        "state_num_ops": torch.zeros((1,), dtype=torch.int32),
        "state_request_slots": torch.full((2,), -1, dtype=torch.int32),
        "state_source_slots": torch.zeros((2,), dtype=torch.int32),
        "state_destination_slots": torch.zeros((2,), dtype=torch.int32),
        "state_operation": torch.zeros((2,), dtype=torch.int32),
        "state_qsa_slots": torch.full((2,), -1, dtype=torch.int32),
        "state_accepted_tokens": torch.zeros((2,), dtype=torch.int32),
        "state_expected_consumed": torch.full((2,), -1, dtype=torch.int64),
        "live_rows": torch.zeros((1,), dtype=torch.int32),
        "row_slot_ids": torch.full((2,), -1, dtype=torch.int32),
        "row_generations": torch.zeros((2,), dtype=torch.int64),
        "query_lengths": torch.zeros((2,), dtype=torch.int32),
        "sample_enabled": torch.zeros((2,), dtype=torch.int32),
        "token_ids": torch.zeros((64,), dtype=torch.int64),
        "prefill_positions": torch.zeros((64, 3), dtype=torch.int64),
        "page_tables": torch.full((2, 4), -1, dtype=torch.int32),
        "completion_records": torch.zeros((2, 2, 4), dtype=torch.int64),
        "state_pool": kv_backing,
        "memory_capacity": torch.tensor([2, 2], dtype=torch.int32),
        "strided_state": strided_state,
        "vision_slot": torch.full((1,), -1, dtype=torch.int32),
        "vision_generation": torch.zeros((1,), dtype=torch.int64),
        "vision_num_patches": torch.zeros((1,), dtype=torch.int32),
        "vision_cu_seqlens": torch.zeros((2,), dtype=torch.int32),
        "vision_pixel_values": torch.zeros((16, 4), dtype=torch.float32),
    }

    admitted = {"slot0_gen": 0, "consumed": 0, "snap": False}

    class _InitGraph:
        def replay(self):
            assert int(buffers["admission_count"][0]) == 1
            admitted["slot0_gen"] = int(buffers["admission_generations"][0])
            buffers["completion_records"][0, 0, 0] = admitted["slot0_gen"]

    class _PrefillGraph:
        def replay(self):
            assert int(buffers["live_rows"][0]) == 1
            qlen = int(buffers["query_lengths"][0])
            assert qlen == 64
            admitted["consumed"] = qlen
            kv_backing[0, 0] = int(buffers["token_ids"][0]) + qlen
            buffers["completion_records"][0, 0, 1] = qlen

    class _DecodeGraph:
        def replay(self):
            assert int(buffers["live_rows"][0]) == 1
            assert int(buffers["sample_enabled"][0]) == 1
            strided_state[0, 0] = admitted["consumed"] + 1
            buffers["completion_records"][0, 0, 2] = strided_state[0, 0]

    class _VisionGraph:
        def replay(self):
            patches = int(buffers["vision_num_patches"][0])
            assert patches == 16
            strided_state[1, 0] = patches

    backing = {
        scratch.data_ptr(): scratch,
        buffers["completion_records"].data_ptr(): buffers["completion_records"],
    }

    def query(addr: int) -> tuple[int, int]:
        t = backing[addr]
        return t.data_ptr(), t.nbytes

    def fake_memset(addr: int, fill_byte: int, size: int) -> None:
        backing[addr].view(torch.uint8).fill_(fill_byte)

    prepared = SimpleNamespace(
        max_active=2,
        serving_graphs={
            "init1": _InitGraph(),
            "terminal_prefill64": _PrefillGraph(),
            "decode1": _DecodeGraph(),
            "vision16": _VisionGraph(),
        },
        signatures={
            "init1": SimpleNamespace(
                kind="init",
                token_capacity=1,
                batch_capacity=1,
                inputs=(
                    "admission_count",
                    "admission_slots",
                    "admission_generations",
                    "state_num_ops",
                ),
            ),
            "terminal_prefill64": SimpleNamespace(
                kind="terminal_prefill",
                token_capacity=64,
                batch_capacity=1,
                inputs=(
                    "live_rows",
                    "row_slot_ids",
                    "query_lengths",
                    "token_ids",
                    "sample_enabled",
                ),
            ),
            "decode1": SimpleNamespace(
                kind="decode",
                token_capacity=1,
                batch_capacity=1,
                inputs=("live_rows", "row_slot_ids", "sample_enabled"),
            ),
            "vision16": SimpleNamespace(
                kind="vision",
                token_capacity=16,
                batch_capacity=1,
                inputs=(
                    "vision_slot",
                    "vision_generation",
                    "vision_num_patches",
                    "vision_cu_seqlens",
                    "vision_pixel_values",
                ),
            ),
        },
        buffers=buffers,
        export_zero_ranges=(
            (scratch.data_ptr(), scratch.nbytes),
            (
                buffers["completion_records"].data_ptr(),
                buffers["completion_records"].nbytes,
            ),
        ),
        device=None,
    )

    report = check_disposable_sentinel_replay(
        prepared,
        storage=storage,
        include_pools=False,
        include_unused=False,
        query_allocation=query,
        memset_fn=fake_memset,
    )
    assert [g.name for g in report.graphs] == [
        "init1",
        "terminal_prefill64",
        "decode1",
        "vision16",
    ]
    assert all(g.active_staged for g in report.graphs)
    assert all(len(g.mutated_buffers) > 0 for g in report.graphs)
    # Unmapped tail of kv_backing was never touched.
    assert kv_backing[2:].tolist() == [[900, 901], [902, 903]]


def test_cli_defers_torch_import_rejects_empty_graphs_and_multigpu(monkeypatch):
    # Importing qualify.disposable_replay in a fresh process must not import torch eagerly
    # so ignition.cli.environment.apply can configure CUDA_VISIBLE_DEVICES before CUDA init.
    env = dict(os.environ)
    existing = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{REPO_ROOT}:{existing}" if existing else str(REPO_ROOT)
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys, qualify.disposable_replay; assert 'torch' not in sys.modules",
        ],
        cwd=REPO_ROOT,
        env=env,
        text=True,
        capture_output=True,
        timeout=30,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr

    # Empty --graphs must be rejected cleanly by argparse (nargs="+").
    with pytest.raises(SystemExit) as exc:
        cli_main(["some-model", "--graphs"])
    assert exc.value.code != 0

    # Multi-GPU plans (world_size > 1) must fail closed instead of deadlocking rank 0.
    from qualify import disposable_replay as dr

    calls: list[str] = []
    fake_plan = SimpleNamespace(
        world_size=2,
        gpus=(SimpleNamespace(index=0), SimpleNamespace(index=1)),
        recipe=SimpleNamespace(b12x_environment={"B12X_TEST": "1"}),
    )
    monkeypatch.setattr("hyperflare_recipes.recipes.recipes", lambda: ())
    monkeypatch.setattr(
        "ignition.cli.parse_args", lambda argv, **kw: SimpleNamespace(config=None)
    )
    monkeypatch.setattr(
        "ignition.cli.config.Configuration.load", lambda path=None: SimpleNamespace()
    )
    monkeypatch.setattr(
        "ignition.cli.preparation.resolve_model",
        lambda *a, **k: SimpleNamespace(directory=None),
    )
    monkeypatch.setattr(
        "ignition.cli.preparation.Host.discover", lambda: SimpleNamespace()
    )
    monkeypatch.setattr(
        "ignition.cli.preparation.resolve_parameters", lambda *a, **k: SimpleNamespace()
    )
    monkeypatch.setattr("ignition.cli.preparation.derive", lambda *a, **k: fake_plan)
    monkeypatch.setattr(
        "ignition.cli.environment.apply", lambda *a, **k: calls.append("env.apply")
    )

    with pytest.raises(ValueError, match="single-GPU.*world_size=2"):
        dr._prepare_and_check_cli(
            SimpleNamespace(
                model="fake",
                gpus="0,1",
                graphs=None,
                sentinels=[0xA5, 0x5A],
                no_compile=True,
                strict_bitwise=False,
            ),
            [],
        )
    assert calls == []


@pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1",
    reason="requires explicit CUDA test opt-in (FLARE_RUN_CUDA_TESTS=1)",
)
def test_cuda_fill_disposable_ranges_clears_core_storage_pools_and_adjacent_allocations():
    _run_cuda_snippet(
        """
from types import SimpleNamespace
import torch
from ignition.preparation.core_storage import CoreStorage
from ignition.preparation.persistent import persistent_empty
from qualify.disposable_replay import collect_disposable_ranges, fill_disposable_ranges

device = torch.device("cuda:0")
torch.cuda.set_device(device)
storage = CoreStorage(device=0)
try:
    with storage:
        keep = persistent_empty((4096,), torch.uint8, device)
        keep.fill_(0x33)
        disposable_persistent = persistent_empty((4096,), torch.uint8, device)
        host_region = storage.host_allocate("disposable_host", (4096,), torch.uint8)
        with torch.cuda.use_mem_pool(storage.graph_pool):
            pool_tensor = torch.zeros((4096,), dtype=torch.uint8, device=device)
        extra_a = torch.zeros((4096,), dtype=torch.uint8, device=device)
        extra_b = torch.zeros((4096,), dtype=torch.uint8, device=device)
        torch.cuda.synchronize(device)

        prepared = SimpleNamespace(
            export_zero_ranges=(
                (disposable_persistent.data_ptr(), disposable_persistent.nbytes),
                (host_region.address, host_region.extent),
                (extra_a.data_ptr(), extra_a.nbytes),
                (extra_b.data_ptr(), extra_b.nbytes),
            )
        )
        ranges = collect_disposable_ranges(prepared, storage=storage)
        for sentinel in (0xA5, 0x5A):
            summary = fill_disposable_ranges(ranges, fill_byte=sentinel, device=device)
            assert summary.filled_ranges >= 4
            assert summary.filled_bytes >= 5 * 4096
            assert torch.all(disposable_persistent == sentinel)
            assert torch.all(host_region.host_view == sentinel)
            assert torch.all(pool_tensor == sentinel)
            assert torch.all(extra_a == sentinel)
            assert torch.all(extra_b == sentinel)
            assert torch.all(keep == 0x33)
finally:
    storage.close()
"""
    )


@pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1",
    reason="requires explicit CUDA test opt-in (FLARE_RUN_CUDA_TESTS=1)",
)
def test_cuda_check_disposable_sentinel_replay_passes_clean_and_catches_zero_init_buggy_second_graph():
    _run_cuda_snippet(
        """
from types import SimpleNamespace
import torch
from ignition.preparation.core_storage import CoreStorage
from ignition.preparation.persistent import persistent_empty
from qualify.disposable_replay import DisposableReplayError, check_disposable_sentinel_replay

device = torch.device("cuda:0")
torch.cuda.set_device(device)
storage = CoreStorage(device=0)
try:
    with storage:
        weight = persistent_empty((64,), torch.float32, device)
        weight.fill_(2.5)
        token_input = persistent_empty((64,), torch.float32, device)
        token_input.copy_(torch.arange(64, dtype=torch.float32, device=device))
        scratch = persistent_empty((64,), torch.int32, device)
        scratch.zero_()  # Zero-initialized at prep; differential sentinels must still catch reads!
        logits = persistent_empty((2, 64), torch.float32, device)

        stream = torch.cuda.Stream(device=device)

        def capture(fn):
            stream.wait_stream(torch.cuda.current_stream(device))
            with torch.cuda.stream(stream), torch.cuda.use_mem_pool(storage.graph_pool):
                fn()
            stream.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, pool=storage.graph_pool, stream=stream):
                fn()
            return graph

        def clean_prefill():
            tmp = token_input * weight
            scratch.copy_(tmp.to(torch.int32))
            logits[0].copy_(scratch.float() + 1.0)  # Partial write: frame 1 untouched!

        def clean_decode():
            scratch.copy_((token_input + weight).to(torch.int32))
            logits[0].copy_(scratch.float() * 3.0)

        def buggy_decode():
            # Bug: reads zero-initialized disposable scratch without overwriting it first.
            logits[0].copy_(token_input + scratch.float())

        g_prefill = capture(clean_prefill)
        g_decode = capture(clean_decode)
        g_buggy = capture(buggy_decode)
        try:
            scratch.zero_()
            logits.zero_()
            torch.cuda.synchronize(device)

            clean_prepared = SimpleNamespace(
                serving_graphs={"prefill64": g_prefill, "decode1": g_decode},
                signatures={
                    "prefill64": SimpleNamespace(kind="prefill", inputs=("token_ids",)),
                    "decode1": SimpleNamespace(kind="decode", inputs=("token_ids",)),
                },
                buffers={"token_ids": token_input, "logits": logits},
                export_zero_ranges=(
                    (token_input.data_ptr(), token_input.nbytes),
                    (scratch.data_ptr(), scratch.nbytes),
                    (logits.data_ptr(), logits.nbytes),
                ),
                device=device,
            )
            report = check_disposable_sentinel_replay(
                clean_prepared, storage=storage, stage_active=False
            )
            assert [g.name for g in report.graphs] == ["prefill64", "decode1"]
            assert report.sentinels == (0xA5, 0x5A)
            assert report.filled_bytes_per_pass >= scratch.nbytes + logits.nbytes
            assert all("logits" in g.mutated_buffers for g in report.graphs)

            # Place buggy graph SECOND behind clean_prefill with zero-initialized scratch.
            scratch.zero_()
            torch.cuda.synchronize(device)
            mixed_prepared = SimpleNamespace(
                serving_graphs={"prefill64": g_prefill, "decode1_buggy": g_buggy},
                signatures={
                    "prefill64": SimpleNamespace(kind="prefill", inputs=("token_ids",)),
                    "decode1_buggy": SimpleNamespace(kind="decode", inputs=("token_ids",)),
                },
                buffers={"token_ids": token_input, "logits": logits},
                export_zero_ranges=(
                    (token_input.data_ptr(), token_input.nbytes),
                    (scratch.data_ptr(), scratch.nbytes),
                    (logits.data_ptr(), logits.nbytes),
                ),
                device=device,
            )
            try:
                check_disposable_sentinel_replay(
                    mixed_prepared, storage=storage, stage_active=False
                )
            except DisposableReplayError as exc:
                assert "decode1_buggy" in str(exc) and "logits" in str(exc)
            else:
                raise AssertionError("buggy second graph reading disposable scratch was not caught")
        finally:
            torch.cuda.synchronize(device)
            g_prefill.reset()
            g_decode.reset()
            g_buggy.reset()
finally:
    storage.close()
"""
    )


def test_nondeterministic_float_disambiguation_and_strict_bitwise():
    import random

    rng = random.Random(123)
    scratch = torch.zeros(16, dtype=torch.uint8)
    logits = torch.zeros(8, dtype=torch.float32)
    status = torch.zeros(4, dtype=torch.int32)
    base_ptr = scratch.data_ptr()

    def memset_cpu(addr: int, fill_byte: int, size: int) -> None:
        offset = addr - base_ptr
        scratch[offset : offset + size] = fill_byte

    def query(addr: int) -> tuple[int, int]:
        return base_ptr, scratch.nbytes

    class _NoisyCleanGraph:
        def replay(self) -> None:
            # Simulates atomic BF16 scatter-add noise without reading disposable scratch.
            noise = torch.tensor(
                [rng.uniform(-0.05, 0.05) for _ in range(8)], dtype=torch.float32
            )
            logits.copy_(torch.arange(8, dtype=torch.float32) + noise)
            status.fill_(7)

    clean_prepared = SimpleNamespace(
        serving_graphs={"prefill64": _NoisyCleanGraph()},
        signatures={"prefill64": SimpleNamespace(kind="prefill", inputs=())},
        buffers={"logits": logits, "status": status},
        export_zero_ranges=((base_ptr, scratch.nbytes),),
        device=None,
    )
    report = check_disposable_sentinel_replay(
        clean_prepared,
        stage_active=False,
        query_allocation=query,
        memset_fn=memset_cpu,
    )
    assert len(report.graphs) == 1
    res = report.graphs[0]
    assert res.bitwise_exact is False
    assert res.nondeterministic_buffers == ("logits",)
    assert res.repeat_max_abs_diff > 0.0
    assert res.sentinel_max_abs_diff > 0.0

    with pytest.raises(DisposableReplayError, match="logits"):
        check_disposable_sentinel_replay(
            clean_prepared,
            stage_active=False,
            strict_bitwise=True,
            query_allocation=query,
            memset_fn=memset_cpu,
        )

    class _NoisyBuggyFloatGraph:
        def replay(self) -> None:
            # Noisy like MoE, AND leaks poisoned float32 scratch (0xFF -> NaN, 0x5A -> 3.8e16).
            noise = torch.tensor(
                [rng.uniform(-0.05, 0.05) for _ in range(8)], dtype=torch.float32
            )
            leaked = scratch[:4].view(torch.float32)[0]
            logits.copy_(torch.arange(8, dtype=torch.float32) + noise + leaked)
            status.fill_(7)

    buggy_float_prepared = SimpleNamespace(
        serving_graphs={"prefill64": _NoisyBuggyFloatGraph()},
        signatures={"prefill64": SimpleNamespace(kind="prefill", inputs=())},
        buffers={"logits": logits, "status": status},
        export_zero_ranges=((base_ptr, scratch.nbytes),),
        device=None,
    )
    with pytest.raises(DisposableReplayError, match="logits"):
        check_disposable_sentinel_replay(
            buggy_float_prepared,
            stage_active=False,
            query_allocation=query,
            memset_fn=memset_cpu,
        )

    class _NoisyBuggyControlGraph:
        def replay(self) -> None:
            # Float logits are noisy, while deterministic int32 status leaks disposable scratch.
            noise = torch.tensor(
                [rng.uniform(-0.05, 0.05) for _ in range(8)], dtype=torch.float32
            )
            logits.copy_(torch.arange(8, dtype=torch.float32) + noise)
            status.fill_(int(scratch[0].item()))

    buggy_ctrl_prepared = SimpleNamespace(
        serving_graphs={"prefill64": _NoisyBuggyControlGraph()},
        signatures={"prefill64": SimpleNamespace(kind="prefill", inputs=())},
        buffers={"logits": logits, "status": status},
        export_zero_ranges=((base_ptr, scratch.nbytes),),
        device=None,
    )
    with pytest.raises(DisposableReplayError, match="status"):
        check_disposable_sentinel_replay(
            buggy_ctrl_prepared,
            stage_active=False,
            query_allocation=query,
            memset_fn=memset_cpu,
        )


def test_external_runtime_buffers_and_raw_k_ring_excluded_from_poisoning():
    backing = torch.zeros(96, dtype=torch.uint8)
    ple_weights = backing[0:32]
    scratch = backing[32:64]
    raw_k_ring = backing[64:96]
    ple_weights.fill_(11)
    raw_k_ring.fill_(22)
    out = torch.zeros(4, dtype=torch.int32)
    base_ptr = backing.data_ptr()
    written: list[tuple[int, int, int]] = []

    def memset_cpu(addr: int, fill_byte: int, size: int) -> None:
        written.append((addr, size, fill_byte))
        offset = addr - base_ptr
        backing[offset : offset + size] = fill_byte

    def query(addr: int) -> tuple[int, int]:
        return base_ptr, backing.nbytes

    class _ReaderGraph:
        def replay(self) -> None:
            # Reads preserved external ple_weights and persistent raw_k_ring; never reads scratch.
            out[0] = int(ple_weights[0].item()) + int(raw_k_ring[0].item())

    prepared = SimpleNamespace(
        serving_graphs={"decode1": _ReaderGraph()},
        signatures={"decode1": SimpleNamespace(kind="decode", inputs=())},
        buffers={"ple_weights": ple_weights, "out": out},
        resources=({3: SimpleNamespace(raw_k_ring=raw_k_ring)},),
        export_zero_ranges=((base_ptr, backing.nbytes),),
        device=None,
    )
    report = check_disposable_sentinel_replay(
        prepared,
        stage_active=False,
        query_allocation=query,
        memset_fn=memset_cpu,
    )
    assert report.filled_bytes_per_pass == scratch.nbytes
    assert all(
        addr == scratch.data_ptr() and size == scratch.nbytes
        for addr, size, _ in written
    )
    assert int(ple_weights[0].item()) == 11
    assert int(raw_k_ring[0].item()) == 22


def test_active_completion_error_rejected():
    completion_records = torch.zeros((2, 2, 16), dtype=torch.int64)
    frame_index = torch.zeros((1,), dtype=torch.int32)
    admission_count = torch.zeros((1,), dtype=torch.int32)
    scratch = torch.zeros(16, dtype=torch.uint8)
    base_ptr = scratch.data_ptr()

    def memset_cpu(addr: int, fill_byte: int, size: int) -> None:
        offset = addr - base_ptr
        scratch[offset : offset + size] = fill_byte

    def query(addr: int) -> tuple[int, int]:
        return base_ptr, scratch.nbytes

    class _FailingAdmissionGraph:
        def replay(self) -> None:
            completion_records[0, 0, 5] = 0
            completion_records[0, 0, 6] = 5  # ADMISSION_ERROR

    prepared = SimpleNamespace(
        serving_graphs={"init1": _FailingAdmissionGraph()},
        signatures={
            "init1": SimpleNamespace(
                kind="init", inputs=("admission_count", "frame_index")
            )
        },
        buffers={
            "admission_count": admission_count,
            "admission_slots": torch.full((2,), -1, dtype=torch.int32),
            "frame_index": frame_index,
            "completion_records": completion_records,
        },
        export_zero_ranges=((base_ptr, scratch.nbytes),),
        device=None,
    )
    with pytest.raises(DisposableReplayError, match="error=5"):
        check_disposable_sentinel_replay(
            prepared,
            stage_active=True,
            query_allocation=query,
            memset_fn=memset_cpu,
        )


def test_cli_rejects_world_size_gt_1(monkeypatch):
    import qualify.disposable_replay as dr

    monkeypatch.setattr("hyperflare_recipes.recipes.recipes", lambda: {})
    monkeypatch.setattr(
        "ignition.cli.parse_args",
        lambda argv, recipes=None, prog=None: SimpleNamespace(config=None),
    )
    monkeypatch.setattr(
        "ignition.cli.config.Configuration.load", lambda cfg: SimpleNamespace()
    )
    monkeypatch.setattr(
        "ignition.cli.preparation.resolve_model",
        lambda cfg, model, recipes=None: SimpleNamespace(
            directory=None, recipe=SimpleNamespace()
        ),
    )
    monkeypatch.setattr(
        "ignition.cli.preparation.Host.discover", lambda: SimpleNamespace()
    )
    monkeypatch.setattr(
        "ignition.cli.preparation.resolve_parameters",
        lambda model, parsed, cfg: SimpleNamespace(),
    )
    monkeypatch.setattr(
        "ignition.cli.preparation.derive",
        lambda cfg, model, host, gpus=None, parameters=None: SimpleNamespace(
            world_size=2, gpus=(0, 1), recipe=SimpleNamespace(b12x_environment={})
        ),
    )
    with pytest.raises(ValueError, match="world_size=1"):
        dr.main(["dummy-model", "--gpus", "0,1"])


def test_cli_applies_environment_before_preparing_and_checks_single_gpu(monkeypatch):
    import qualify.disposable_replay as dr

    order: list[str] = []
    env_calls: list[tuple[object, object, object]] = []

    monkeypatch.setattr("hyperflare_recipes.recipes.recipes", lambda: {})
    monkeypatch.setattr(
        "ignition.cli.parse_args",
        lambda argv, recipes=None, prog=None: SimpleNamespace(config=None),
    )
    monkeypatch.setattr(
        "ignition.cli.config.Configuration.load",
        lambda cfg: SimpleNamespace(directory=lambda key: Path("/tmp")),
    )
    monkeypatch.setattr(
        "ignition.cli.preparation.resolve_model",
        lambda cfg, model, recipes=None: SimpleNamespace(
            directory=Path("/tmp/model"), recipe=SimpleNamespace(prepare=object())
        ),
    )
    monkeypatch.setattr(
        "ignition.cli.preparation.Host.discover", lambda: SimpleNamespace()
    )
    monkeypatch.setattr(
        "ignition.cli.preparation.resolve_parameters",
        lambda model, parsed, cfg: SimpleNamespace(),
    )
    monkeypatch.setattr(
        "ignition.cli.preparation.derive",
        lambda cfg, model, host, gpus=None, parameters=None: SimpleNamespace(
            world_size=1,
            gpus=(2,),
            recipe=SimpleNamespace(b12x_environment={"FOO": "bar"}),
        ),
    )

    def fake_apply(cfg, gpus, b12x_env):
        order.append("environment.apply")
        env_calls.append((cfg, gpus, b12x_env))
        raise RuntimeError("stop-after-env")

    monkeypatch.setattr("ignition.cli.environment.apply", fake_apply)
    monkeypatch.setattr(
        "torch.cuda.set_device",
        lambda idx: order.append(f"set_device:{idx}"),
    )

    with pytest.raises(RuntimeError, match="stop-after-env"):
        dr.main(["dummy-model", "--gpus", "2"])
    assert order == ["environment.apply"]
    assert env_calls[0][1] == (2,)
    assert env_calls[0][2] == {"FOO": "bar"}


def test_init_contract_staging_and_bootstrap_completion_error():
    scratch = torch.zeros(16, dtype=torch.uint8)
    base_ptr = scratch.data_ptr()

    def memset_cpu(addr: int, fill_byte: int, size: int) -> None:
        offset = addr - base_ptr
        scratch[offset : offset + size] = fill_byte

    def query(addr: int) -> tuple[int, int]:
        return base_ptr, scratch.nbytes

    def _make_buffers():
        return {
            "frame_index": torch.zeros(1, dtype=torch.int32),
            "submission_sequence": torch.zeros(1, dtype=torch.int64),
            "admission_count": torch.zeros(1, dtype=torch.int32),
            "admission_slots": torch.full((2,), -1, dtype=torch.int32),
            "admission_generations": torch.zeros(2, dtype=torch.int64),
            "admission_sampling_params": torch.zeros((2, 4), dtype=torch.float32),
            "state_num_ops": torch.zeros(1, dtype=torch.int32),
            "state_request_slots": torch.full((2,), -1, dtype=torch.int32),
            "state_source_slots": torch.full((2,), -1, dtype=torch.int32),
            "state_destination_slots": torch.zeros(2, dtype=torch.int32),
            "state_operation": torch.zeros(2, dtype=torch.int32),
            "state_qsa_slots": torch.full((2,), -1, dtype=torch.int32),
            "state_accepted_tokens": torch.zeros(2, dtype=torch.int32),
            "state_expected_consumed": torch.full((2,), -1, dtype=torch.int32),
            "live_rows": torch.zeros(1, dtype=torch.int32),
            "row_slot_ids": torch.full((2,), -1, dtype=torch.int32),
            "row_generations": torch.zeros(2, dtype=torch.int64),
            "request_state_rows": torch.zeros((2, 8), dtype=torch.int32),
            "query_lengths": torch.zeros(2, dtype=torch.int32),
            "sample_enabled": torch.zeros(2, dtype=torch.int32),
            "page_tables": torch.full((2, 4), -1, dtype=torch.int32),
            "token_ids": torch.zeros(128, dtype=torch.int32),
            "completion_records": torch.zeros((2, 2, 16), dtype=torch.int64),
        }

    # Case 1: Qwen3.8/Qwen4-style contract (LIVE_STATE_ROW + CONSTANT(1)).
    bufs_qwen = _make_buffers()
    seen_qwen: list[tuple[int, int]] = []

    class _QwenInitGraph:
        def replay(self) -> None:
            src = int(bufs_qwen["state_source_slots"][0].item())
            acc = int(bufs_qwen["state_accepted_tokens"][0].item())
            seen_qwen.append((src, acc))
            if src != 1 or acc != 1:
                bufs_qwen["completion_records"][0, 0, 6] = 72

    class _NoopPrefill:
        def replay(self) -> None:
            bufs_qwen["completion_records"][0, 0, 6] = 0

    prepared_qwen = SimpleNamespace(
        serving_graphs={"init1": _QwenInitGraph(), "prefill64": _NoopPrefill()},
        signatures={
            "init1": SimpleNamespace(
                kind="init", inputs=("state_source_slots",), token_capacity=1
            ),
            "prefill64": SimpleNamespace(
                kind="prefill", inputs=("token_ids",), token_capacity=64
            ),
        },
        buffers=bufs_qwen,
        server_config={
            "model_contract": {
                "cache": {"page_tokens": 64},
                "graphs": [
                    {
                        "graph": "init1",
                        "inputs": [
                            {
                                "buffer": "state_source_slots",
                                "source": 16,
                                "value_offset": 0,
                            },
                            {
                                "buffer": "state_accepted_tokens",
                                "source": 1,
                                "value_offset": 1,
                            },
                        ],
                    }
                ],
            }
        },
        export_zero_ranges=((base_ptr, scratch.nbytes),),
        device=None,
    )
    report = check_disposable_sentinel_replay(
        prepared_qwen,
        stage_active=True,
        query_allocation=query,
        memset_fn=memset_cpu,
    )
    assert len(report.graphs) == 2
    assert seen_qwen and all(pair == (1, 1) for pair in seen_qwen)

    # Case 2: Nemotron-H-style contract (CONSTANT(-1) + CONSTANT(0)) + bootstrap error check.
    bufs_nem = _make_buffers()
    seen_nem: list[tuple[int, int]] = []

    class _FailingBootstrapInit:
        def replay(self) -> None:
            seen_nem.append(
                (
                    int(bufs_nem["state_source_slots"][0].item()),
                    int(bufs_nem["state_accepted_tokens"][0].item()),
                )
            )
            bufs_nem["completion_records"][0, 0, 6] = 72

    prepared_nem = SimpleNamespace(
        serving_graphs={"init1": _FailingBootstrapInit(), "prefill64": _NoopPrefill()},
        signatures={
            "init1": SimpleNamespace(
                kind="init", inputs=("state_source_slots",), token_capacity=1
            ),
            "prefill64": SimpleNamespace(
                kind="prefill", inputs=("token_ids",), token_capacity=64
            ),
        },
        buffers=bufs_nem,
        server_config={
            "model_contract": {
                "cache": {"page_tokens": 64},
                "graphs": [
                    {
                        "graph": "init1",
                        "inputs": [
                            {
                                "buffer": "state_source_slots",
                                "source": 1,
                                "value_offset": -1,
                            },
                            {
                                "buffer": "state_accepted_tokens",
                                "source": 1,
                                "value_offset": 0,
                            },
                        ],
                    }
                ],
            }
        },
        export_zero_ranges=((base_ptr, scratch.nbytes),),
        device=None,
    )
    with pytest.raises(DisposableReplayError, match="error=72"):
        check_disposable_sentinel_replay(
            prepared_nem,
            graph_names=("prefill64",),
            stage_active=True,
            query_allocation=query,
            memset_fn=memset_cpu,
        )
    assert seen_nem == [(-1, 0)]


def test_tight_repeatability_envelope_catches_small_finite_sentinel_leak():
    import random

    rng = random.Random(7)
    scratch = torch.zeros(32, dtype=torch.uint8)
    logits = torch.zeros(8, dtype=torch.float32)
    packed = torch.zeros(128, dtype=torch.uint8)
    base_ptr = scratch.data_ptr()

    def memset_cpu(addr: int, fill_byte: int, size: int) -> None:
        offset = addr - base_ptr
        scratch[offset : offset + size] = fill_byte

    def query(addr: int) -> tuple[int, int]:
        return base_ptr, scratch.nbytes

    class _SmallFiniteFloatLeak:
        def replay(self) -> None:
            # Tiny atomic noise (~1e-3), large base scale (~10.0), and a finite
            # sentinel-dependent shift of 0.5 (well below 4 * base_scale and 1.0,
            # yet far above 10 * r_diff).
            noise = torch.tensor(
                [rng.uniform(-1e-3, 1e-3) for _ in range(8)], dtype=torch.float32
            )
            leak = 0.0 if int(scratch[0].item()) == 0xA5 else 0.5
            logits.copy_(torch.full((8,), 10.0, dtype=torch.float32) + noise + leak)

    prepared_float = SimpleNamespace(
        serving_graphs={"decode1": _SmallFiniteFloatLeak()},
        signatures={"decode1": SimpleNamespace(kind="decode", inputs=())},
        buffers={"logits": logits},
        export_zero_ranges=((base_ptr, scratch.nbytes),),
        device=None,
    )
    with pytest.raises(
        DisposableReplayError, match="exceeds same-sentinel repeatability"
    ):
        check_disposable_sentinel_replay(
            prepared_float,
            stage_active=False,
            query_allocation=query,
            memset_fn=memset_cpu,
        )

    step = 0

    class _SmallPackedByteLeak:
        def replay(self) -> None:
            nonlocal step
            step += 1
            packed.zero_()
            # Only 2 bytes vary across same-sentinel repeats, while a different
            # sentinel corrupts 16 bytes (< r_changed + 64, > 4 * r_changed).
            packed[0] = step % 2
            packed[1] = (step + 1) % 2
            if int(scratch[0].item()) != 0xA5:
                packed[10:26] = 0x77

    prepared_u8 = SimpleNamespace(
        serving_graphs={"decode1": _SmallPackedByteLeak()},
        signatures={"decode1": SimpleNamespace(kind="decode", inputs=())},
        buffers={"state_pool": packed},
        export_zero_ranges=((base_ptr, scratch.nbytes),),
        device=None,
    )
    with pytest.raises(DisposableReplayError, match="exceeding repeat envelope"):
        check_disposable_sentinel_replay(
            prepared_u8,
            stage_active=False,
            query_allocation=query,
            memset_fn=memset_cpu,
        )


def test_request_pending_token_sentinel_flip_not_exempted():
    import random

    rng = random.Random(99)
    scratch = torch.zeros(16, dtype=torch.uint8)
    logits = torch.zeros(8, dtype=torch.float32)
    pending = torch.zeros(2, dtype=torch.int64)
    base_ptr = scratch.data_ptr()

    def memset_cpu(addr: int, fill_byte: int, size: int) -> None:
        offset = addr - base_ptr
        scratch[offset : offset + size] = fill_byte

    def query(addr: int) -> tuple[int, int]:
        return base_ptr, scratch.nbytes

    class _TokenFlipOnSentinel:
        def replay(self) -> None:
            noise = torch.tensor(
                [rng.uniform(-1e-3, 1e-3) for _ in range(8)], dtype=torch.float32
            )
            logits.copy_(torch.arange(8, dtype=torch.float32) + noise)
            # Token ID flips deterministically with sentinel byte.
            pending[0] = 42 if int(scratch[0].item()) == 0xA5 else 99

    prepared = SimpleNamespace(
        serving_graphs={"decode1": _TokenFlipOnSentinel()},
        signatures={"decode1": SimpleNamespace(kind="decode", inputs=())},
        buffers={"logits": logits, "request_pending_token": pending},
        export_zero_ranges=((base_ptr, scratch.nbytes),),
        device=None,
    )
    with pytest.raises(DisposableReplayError, match="request_pending_token"):
        check_disposable_sentinel_replay(
            prepared,
            stage_active=False,
            query_allocation=query,
            memset_fn=memset_cpu,
        )


def test_vision_arena_slot0_hashed_and_catches_disposable_leak():
    @dataclass
    class _VisionFeatureState:
        arena: torch.Tensor
        count: torch.Tensor

    scratch = torch.zeros(16, dtype=torch.uint8)
    arena = torch.zeros((4, 8, 4), dtype=torch.float32)
    count = torch.zeros(2, dtype=torch.int32)
    vision_state = _VisionFeatureState(arena=arena, count=count)

    spans = {
        scratch.data_ptr(): (scratch, scratch.nbytes),
        arena.data_ptr(): (arena, arena.nbytes),
    }

    def query(addr: int) -> tuple[int, int]:
        for base, (_, size) in spans.items():
            if base <= addr < base + size:
                return base, size
        raise KeyError(addr)

    def memset_cpu(addr: int, fill_byte: int, size: int) -> None:
        for base, (tensor, total) in spans.items():
            if base <= addr < base + total:
                raw = tensor.view(torch.uint8).reshape(-1)
                off = addr - base
                raw[off : off + size] = fill_byte
                return
        raise KeyError(addr)

    class _CleanVisionGraph:
        def replay(self) -> None:
            arena[0, :2].fill_(1.5)
            count[0] = 2

    class _BuggyVisionGraph:
        def replay(self) -> None:
            arena[0, :2].fill_(float(scratch[0].item()))
            count[0] = 2

    clean_prepared = SimpleNamespace(
        serving_graphs={"vision16": _CleanVisionGraph()},
        signatures={"vision16": SimpleNamespace(kind="vision", inputs=())},
        buffers={},
        resources=(vision_state,),
        export_zero_ranges=(
            (scratch.data_ptr(), scratch.nbytes),
            (arena.data_ptr(), arena.nbytes),
        ),
        device=None,
    )
    report = check_disposable_sentinel_replay(
        clean_prepared,
        stage_active=False,
        query_allocation=query,
        memset_fn=memset_cpu,
    )
    checked = report.graphs[0].checked_buffers
    assert any(name.endswith(".arena[0]") for name in checked)
    assert any(name.endswith(".arena[0]") for name in report.graphs[0].mutated_buffers)

    buggy_prepared = SimpleNamespace(
        serving_graphs={"vision16": _BuggyVisionGraph()},
        signatures={"vision16": SimpleNamespace(kind="vision", inputs=())},
        buffers={},
        resources=(vision_state,),
        export_zero_ranges=(
            (scratch.data_ptr(), scratch.nbytes),
            (arena.data_ptr(), arena.nbytes),
        ),
        device=None,
    )
    with pytest.raises(DisposableReplayError, match=r"arena\[0\]"):
        check_disposable_sentinel_replay(
            buggy_prepared,
            stage_active=False,
            query_allocation=query,
            memset_fn=memset_cpu,
        )


def test_pristine_restore_unions_step_inputs_and_respects_page_tokens():
    scratch = torch.zeros(16, dtype=torch.uint8)
    token_ids = torch.full((256,), 7, dtype=torch.int32)
    vision_pixels = torch.full((16, 4), 3.0, dtype=torch.float32)
    query_lengths = torch.zeros(2, dtype=torch.int32)
    page_tables = torch.full((2, 4), -1, dtype=torch.int32)
    live_rows = torch.zeros(1, dtype=torch.int32)
    row_slot_ids = torch.full((2,), -1, dtype=torch.int32)
    row_generations = torch.zeros(2, dtype=torch.int64)
    sample_enabled = torch.zeros(2, dtype=torch.int32)
    completion_records = torch.zeros((2, 2, 16), dtype=torch.int64)
    vision_num_patches = torch.zeros(1, dtype=torch.int32)

    spans = {
        scratch.data_ptr(): (scratch, scratch.nbytes),
        token_ids.data_ptr(): (token_ids, token_ids.nbytes),
        vision_pixels.data_ptr(): (vision_pixels, vision_pixels.nbytes),
    }

    def query(addr: int) -> tuple[int, int]:
        for base, (_, size) in spans.items():
            if base <= addr < base + size:
                return base, size
        raise KeyError(addr)

    def memset_cpu(addr: int, fill_byte: int, size: int) -> None:
        for base, (tensor, total) in spans.items():
            if base <= addr < base + total:
                raw = tensor.view(torch.uint8).reshape(-1)
                off = addr - base
                raw[off : off + size] = fill_byte
                return
        raise KeyError(addr)

    observed_qlen: list[int] = []
    observed_pages: list[list[int]] = []

    class _PrefillGraph:
        def replay(self) -> None:
            observed_qlen.append(int(query_lengths[0].item()))
            observed_pages.append(page_tables[0].tolist())

    class _VisionGraph:
        def replay(self) -> None:
            pass

    prepared = SimpleNamespace(
        serving_graphs={"prefill256": _PrefillGraph(), "vision16": _VisionGraph()},
        signatures={
            "prefill256": SimpleNamespace(
                kind="prefill", inputs=("token_ids",), token_capacity=256
            ),
            "vision16": SimpleNamespace(
                kind="vision", inputs=("vision_pixel_values",), token_capacity=16
            ),
        },
        buffers={
            "token_ids": token_ids,
            "vision_pixel_values": vision_pixels,
            "vision_num_patches": vision_num_patches,
            "query_lengths": query_lengths,
            "page_tables": page_tables,
            "live_rows": live_rows,
            "row_slot_ids": row_slot_ids,
            "row_generations": row_generations,
            "sample_enabled": sample_enabled,
            "completion_records": completion_records,
        },
        server_config={"model_contract": {"cache": {"page_tokens": 16}}},
        export_zero_ranges=(
            (scratch.data_ptr(), scratch.nbytes),
            (token_ids.data_ptr(), token_ids.nbytes),
            (vision_pixels.data_ptr(), vision_pixels.nbytes),
        ),
        device=None,
    )
    check_disposable_sentinel_replay(
        prepared,
        stage_active=True,
        query_allocation=query,
        memset_fn=memset_cpu,
    )
    assert observed_qlen and all(q == 64 for q in observed_qlen)
    assert observed_pages and all(p == [0, 1, 2, 3] for p in observed_pages)
    # Second graph's disposable step input must be restored to its pristine value.
    assert torch.equal(vision_pixels, torch.full((16, 4), 3.0, dtype=torch.float32))
    assert torch.equal(token_ids, torch.full((256,), 7, dtype=torch.int32))


def test_discrete_buffer_bitwise_overlap_passes_tie_and_rejects_sentinel_leak():
    import random

    rng = random.Random(31)
    scratch = torch.zeros(16, dtype=torch.uint8)
    logits = torch.zeros(8, dtype=torch.float32)
    records = torch.zeros((2, 2, 17), dtype=torch.int64)
    base_ptr = scratch.data_ptr()

    def memset_cpu(addr: int, fill_byte: int, size: int) -> None:
        offset = addr - base_ptr
        scratch[offset : offset + size] = fill_byte

    def query(addr: int) -> tuple[int, int]:
        return base_ptr, scratch.nbytes

    # Case A: sentinel-dependent corruption in completion_records -> disjoint digests -> MUST FAIL.
    class _SentinelCorruptRecordsGraph:
        def replay(self) -> None:
            noise = torch.tensor(
                [rng.uniform(-1e-3, 1e-3) for _ in range(8)], dtype=torch.float32
            )
            logits.copy_(torch.arange(8, dtype=torch.float32) + noise)
            tok = 11 if int(scratch[0].item()) == 0xA5 else 12
            records.zero_()
            records[0, 0, 4] = tok
            records[0, 0, 16] = tok

    bad_prepared = SimpleNamespace(
        serving_graphs={"terminal_prefill64": _SentinelCorruptRecordsGraph()},
        signatures={
            "terminal_prefill64": SimpleNamespace(kind="terminal_prefill", inputs=())
        },
        buffers={"logits": logits, "completion_records": records},
        export_zero_ranges=((base_ptr, scratch.nbytes),),
        device=None,
    )
    with pytest.raises(DisposableReplayError, match="disjoint digests"):
        check_disposable_sentinel_replay(
            bad_prepared,
            stage_active=False,
            query_allocation=query,
            memset_fn=memset_cpu,
        )

    # Case B: sentinel-independent transient tie -> bitwise digest overlap across sentinels -> PASSES
    # with strict_bitwise=False, and FAILS with strict_bitwise=True.
    call_idx = 0

    class _TransientTieRecordsGraph:
        def replay(self) -> None:
            nonlocal call_idx
            call_idx += 1
            noise = torch.tensor(
                [rng.uniform(-1e-3, 1e-3) for _ in range(8)], dtype=torch.float32
            )
            logits.copy_(torch.arange(8, dtype=torch.float32) + noise)
            tok = 11 if (call_idx % 2 == 0) else 12
            records.zero_()
            records[0, 0, 4] = tok
            records[0, 0, 16] = tok

    ok_prepared = SimpleNamespace(
        serving_graphs={"terminal_prefill64": _TransientTieRecordsGraph()},
        signatures={
            "terminal_prefill64": SimpleNamespace(kind="terminal_prefill", inputs=())
        },
        buffers={"logits": logits, "completion_records": records},
        export_zero_ranges=((base_ptr, scratch.nbytes),),
        device=None,
    )
    report = check_disposable_sentinel_replay(
        ok_prepared,
        stage_active=False,
        query_allocation=query,
        memset_fn=memset_cpu,
    )
    assert report.graphs[0].bitwise_exact is False
    assert "completion_records" in report.graphs[0].nondeterministic_buffers

    with pytest.raises(DisposableReplayError, match="completion_records"):
        check_disposable_sentinel_replay(
            ok_prepared,
            stage_active=False,
            strict_bitwise=True,
            query_allocation=query,
            memset_fn=memset_cpu,
        )


def test_vision_arena_slot0_nondeterministic_float_disambiguation():
    """Disposable float vision_state.arena[0] reaches _disambiguate_nondeterminism and records 0xFF."""
    @dataclass
    class _VisionFeatureState:
        arena: torch.Tensor
        count: torch.Tensor

    scratch = torch.zeros(16, dtype=torch.uint8)
    arena = torch.zeros((4, 8, 4), dtype=torch.float32)
    count = torch.zeros(2, dtype=torch.int32)
    vision_state = _VisionFeatureState(arena=arena, count=count)

    spans = {
        scratch.data_ptr(): (scratch, scratch.nbytes),
        arena.data_ptr(): (arena, arena.nbytes),
    }

    def query(addr: int) -> tuple[int, int]:
        for base, (_, size) in spans.items():
            if base <= addr < base + size:
                return base, size
        raise KeyError(addr)

    def memset_cpu(addr: int, fill_byte: int, size: int) -> None:
        for base, (tensor, total) in spans.items():
            if base <= addr < base + total:
                raw = tensor.view(torch.uint8).reshape(-1)
                off = addr - base
                raw[off : off + size] = fill_byte
                return
        raise KeyError(addr)

    # Small sentinel-independent float jitter (simulates atomic reduction order noise).
    class _NondetVisionGraph:
        def __init__(self) -> None:
            self.calls = 0

        def replay(self) -> None:
            self.calls += 1
            jitter = 1e-5 if (self.calls % 2) else 0.0
            arena[0, :2].fill_(2.0 + jitter)
            count[0] = 2

    prepared = SimpleNamespace(
        serving_graphs={"vision16": _NondetVisionGraph()},
        signatures={"vision16": SimpleNamespace(kind="vision", inputs=())},
        buffers={},
        resources=(vision_state,),
        export_zero_ranges=(
            (scratch.data_ptr(), scratch.nbytes),
            (arena.data_ptr(), arena.nbytes),
        ),
        device=None,
    )
    report = check_disposable_sentinel_replay(
        prepared,
        stage_active=False,
        strict_bitwise=False,
        query_allocation=query,
        memset_fn=memset_cpu,
    )
    res = report.graphs[0]
    assert res.bitwise_exact is False
    assert any(name.endswith(".arena[0]") for name in res.nondeterministic_buffers)
    assert res.sentinels == (0xA5, 0x5A, 0xFF)

    prepared_strict = SimpleNamespace(
        serving_graphs={"vision16": _NondetVisionGraph()},
        signatures={"vision16": SimpleNamespace(kind="vision", inputs=())},
        buffers={},
        resources=(vision_state,),
        export_zero_ranges=(
            (scratch.data_ptr(), scratch.nbytes),
            (arena.data_ptr(), arena.nbytes),
        ),
        device=None,
    )
    with pytest.raises(DisposableReplayError, match=r"arena\[0\]"):
        check_disposable_sentinel_replay(
            prepared_strict,
            stage_active=False,
            strict_bitwise=True,
            query_allocation=query,
            memset_fn=memset_cpu,
        )


def test_snapshot_restore_staging_respects_memory_capacity_bounds():
    """Snapshot/restore staging stays within memory_capacity[0] and fails cleanly when < 3 rows exist."""
    scratch = torch.zeros(16, dtype=torch.uint8)
    base_ptr = scratch.data_ptr()
    raw_view = scratch.view(torch.uint8)

    def query(_addr: int) -> tuple[int, int]:
        return base_ptr, scratch.nbytes

    def memset_cpu(addr: int, fill_byte: int, size: int) -> None:
        off = addr - base_ptr
        raw_view[off : off + size] = fill_byte

    def _make_buffers(state_rows: int) -> dict[str, torch.Tensor]:
        return {
            "memory_capacity": torch.tensor([state_rows, 64], dtype=torch.int64),
            "live_rows": torch.zeros(1, dtype=torch.int32),
            "row_slot_ids": torch.full((4,), -1, dtype=torch.int32),
            "row_generations": torch.zeros(4, dtype=torch.int64),
            "query_lengths": torch.zeros(4, dtype=torch.int32),
            "token_ids": torch.zeros(16, dtype=torch.int64),
            "page_tables": torch.full((4, 8), -1, dtype=torch.int32),
            "request_state_rows": torch.zeros((4, 2), dtype=torch.int64),
            "admission_count": torch.zeros(1, dtype=torch.int32),
            "admission_slots": torch.full((4,), -1, dtype=torch.int32),
            "admission_generations": torch.zeros(4, dtype=torch.int64),
            "state_request_slots": torch.full((4,), -1, dtype=torch.int64),
            "state_source_slots": torch.full((4,), -1, dtype=torch.int64),
            "state_destination_slots": torch.full((4,), -1, dtype=torch.int64),
            "state_operation": torch.zeros(4, dtype=torch.int32),
            "state_expected_consumed": torch.full((4,), -1, dtype=torch.int64),
            "state_num_ops": torch.zeros(1, dtype=torch.int32),
            "completion_records": torch.zeros((2, 4, 16), dtype=torch.int64),
        }

    # Case 1: max_active=2, memory_capacity=[3, 64] (backed_slots = 1 + slots = 3 -> valid rows {0, 1, 2}).
    bufs3 = _make_buffers(3)
    seen_snap: list[tuple[int, int]] = []
    seen_rest: list[tuple[int, int]] = []

    class _Noop:
        def replay(self) -> None:
            pass

    class _RecordSnap:
        def replay(self) -> None:
            seen_snap.append(
                (
                    int(bufs3["state_source_slots"][0].item()),
                    int(bufs3["state_destination_slots"][0].item()),
                )
            )

    class _RecordRestore:
        def replay(self) -> None:
            seen_rest.append(
                (
                    int(bufs3["state_source_slots"][0].item()),
                    int(bufs3["state_destination_slots"][0].item()),
                )
            )

    prepared3 = SimpleNamespace(
        max_active=2,
        serving_graphs={
            "init1": _Noop(),
            "prefill64": _Noop(),
            "snapshot1": _RecordSnap(),
            "restore1": _RecordRestore(),
        },
        signatures={
            "init1": SimpleNamespace(kind="init", inputs=("state_source_slots",), token_capacity=1),
            "prefill64": SimpleNamespace(kind="prefill", inputs=("token_ids",), token_capacity=64),
            "snapshot1": SimpleNamespace(kind="snapshot", inputs=("state_destination_slots",), token_capacity=1),
            "restore1": SimpleNamespace(kind="restore", inputs=("state_source_slots",), token_capacity=1),
        },
        buffers=bufs3,
        export_zero_ranges=((base_ptr, scratch.nbytes),),
        device=None,
    )
    report3 = check_disposable_sentinel_replay(
        prepared3,
        graph_names=("snapshot1", "restore1"),
        stage_active=True,
        query_allocation=query,
        memset_fn=memset_cpu,
    )
    assert len(report3.graphs) == 2
    assert seen_snap and all(pair == (1, 2) for pair in seen_snap)
    assert seen_rest and all(pair == (2, 1) for pair in seen_rest)

    # Case 2: memory_capacity=[2, 64] (null row 0 + live row 1 only): snapshot/restore fail cleanly; init works.
    bufs2 = _make_buffers(2)
    prepared2 = SimpleNamespace(
        max_active=1,
        serving_graphs={
            "init1": _Noop(),
            "snapshot1": _Noop(),
            "restore1": _Noop(),
        },
        signatures={
            "init1": SimpleNamespace(kind="init", inputs=("state_source_slots",), token_capacity=1),
            "snapshot1": SimpleNamespace(kind="snapshot", inputs=("state_destination_slots",), token_capacity=1),
            "restore1": SimpleNamespace(kind="restore", inputs=("state_source_slots",), token_capacity=1),
        },
        buffers=bufs2,
        export_zero_ranges=((base_ptr, scratch.nbytes),),
        device=None,
    )
    init_report = check_disposable_sentinel_replay(
        prepared2,
        graph_names=("init1",),
        stage_active=True,
        query_allocation=query,
        memset_fn=memset_cpu,
    )
    assert len(init_report.graphs) == 1
    for gname in ("snapshot1", "restore1"):
        with pytest.raises(ValueError, match=r"memory_capacity\[0\]=2 < 3"):
            check_disposable_sentinel_replay(
                prepared2,
                graph_names=(gname,),
                stage_active=True,
                query_allocation=query,
                memset_fn=memset_cpu,
            )


def test_init_contract_inputs_matches_real_qwen38_contract_prepare():
    """_init_contract_inputs resolves real qwen38.contract.prepare() enum values and value_offset."""
    from hyperflare_recipes.recipes.qwen38 import contract as qwen38_contract
    from qualify import disposable_replay as dr
    from ignition.preparation.execution import GraphSignature

    consumed_region = SimpleNamespace(offset=0, nbytes=8)
    layout = SimpleNamespace(
        row_bytes=64,
        regions=(SimpleNamespace(name="consumed_tokens", offset=0, nbytes=8, shape=(1,), dtype=torch.int64),),
        region=lambda name: consumed_region,
    )
    pool = SimpleNamespace(
        layout=layout,
        backing=torch.zeros((3, 64), dtype=torch.uint8),
        pages={"layer0.key": torch.zeros((4, 64), dtype=torch.uint8)},
    )
    buffers = {
        "state_pool": pool.backing,
        "request_pending_token": torch.zeros(4, dtype=torch.int64),
        "page_tables": torch.zeros((4, 4), dtype=torch.int32),
        "cache.layer0.key": pool.pages["layer0.key"],
    }
    signatures = {
        "init1": GraphSignature(
            kind="init",
            inputs=(
                "state_source_slots",
                "state_destination_slots",
                "state_request_slots",
                "state_operation",
                "state_expected_consumed",
                "state_num_ops",
                "state_qsa_slots",
                "state_accepted_tokens",
                "admission_count",
                "admission_slots",
                "admission_generations",
            ),
            token_capacity=1,
            batch_capacity=1,
        )
    }
    model_contract = qwen38_contract.prepare(
        signatures,
        buffers,
        pool,
        image_slots=0,
        page_tokens=64,
        draft_lag=None,
    )
    prepared = SimpleNamespace(
        signatures=signatures,
        server_config={"model_contract": model_contract},
    )
    assert dr._init_contract_inputs(prepared, "init1", model_slot=1) == (1, 1)
    # Also exercise fallback lookup by protobuf GraphOperation enum (p.INIT == 1) without signatures.
    prepared_no_sigs = SimpleNamespace(
        signatures={},
        server_config={"model_contract": model_contract},
    )
    assert dr._init_contract_inputs(prepared_no_sigs, None, model_slot=1) == (1, 1)


@pytest.mark.parametrize(
    "dtype", [torch.float32, torch.bfloat16, torch.float8_e4m3fn]
)
def test_low_precision_float_repeatability_envelope_catches_small_leaks(dtype):
    """BF16 and FP8 E4M3 buffers do not inherit a 25%/400% storage-eps floor, and FP8 enforces changed-element cap."""
    scratch = torch.zeros(32, dtype=torch.uint8)
    buf = torch.zeros(32, dtype=dtype)
    base_ptr = scratch.data_ptr()

    def memset_cpu(addr: int, fill_byte: int, size: int) -> None:
        offset = addr - base_ptr
        scratch[offset : offset + size] = fill_byte

    def query(_addr: int) -> tuple[int, int]:
        return base_ptr, scratch.nbytes

    calls = 0

    class _LowPrecisionLeak:
        def replay(self) -> None:
            nonlocal calls
            calls += 1
            out = torch.full((32,), 8.0, dtype=torch.float32)
            if dtype == torch.float8_e4m3fn:
                # 1-element repeat jitter of 1 ULP near 1.0 (0.125), while a different
                # sentinel corrupts 16 elements by 1.0 (well below 400% of base_scale=8.0,
                # and exceeding 4 * repeat_changed=4).
                out[0] = 1.0 if (calls % 2) else 1.125
                if int(scratch[0].item()) != 0xA5:
                    out[4:20] = 7.0
            elif dtype == torch.bfloat16:
                # 1 ULP repeat jitter at 0.5 (~0.004), while a different sentinel adds 0.5
                # (well below old 25% floor of 2.0 on base_scale=8.0, above 10 * r_diff).
                out[0] = 0.5 if (calls % 2) else 0.50390625
                if int(scratch[0].item()) != 0xA5:
                    out[1:] = 8.5
            else:
                out[0] = 8.0 if (calls % 2) else 8.001
                if int(scratch[0].item()) != 0xA5:
                    out[1:] = 8.5
            buf.copy_(out.to(dtype))

    prepared = SimpleNamespace(
        serving_graphs={"decode1": _LowPrecisionLeak()},
        signatures={"decode1": SimpleNamespace(kind="decode", inputs=())},
        buffers={"logits": buf},
        export_zero_ranges=((base_ptr, scratch.nbytes),),
        device=None,
    )
    with pytest.raises(
        DisposableReplayError,
        match=r"(exceeds same-sentinel repeatability|exceeding repeat envelope)",
    ):
        check_disposable_sentinel_replay(
            prepared,
            stage_active=False,
            query_allocation=query,
            memset_fn=memset_cpu,
        )


def test_tether_ple_immutable_weights_and_active_tiered_moe_handling():
    """tether_ple_* and immutable weights are excluded from poisoning; active tiered_moe fails closed."""
    from ignition.preparation.rebuild_manifest import declare_weights

    scratch = torch.zeros(32, dtype=torch.uint8)
    tether_weights = torch.full((16,), 0x22, dtype=torch.uint8)
    resident_weight = torch.full((16,), 0x44, dtype=torch.uint8)
    out = torch.zeros(4, dtype=torch.float32)
    spans = {
        scratch.data_ptr(): (scratch, scratch.nbytes),
        tether_weights.data_ptr(): (tether_weights, tether_weights.nbytes),
        resident_weight.data_ptr(): (resident_weight, resident_weight.nbytes),
    }

    def query(addr: int) -> tuple[int, int]:
        for base, (_, size) in spans.items():
            if base <= addr < base + size:
                return base, size
        raise KeyError(addr)

    def memset_cpu(addr: int, fill_byte: int, size: int) -> None:
        for base, (tensor, total) in spans.items():
            if base <= addr < base + total:
                raw = tensor.view(torch.uint8).reshape(-1)
                off = addr - base
                raw[off : off + size] = fill_byte
                return
        raise KeyError(addr)

    class _ReadsLiveWeightsGraph:
        def replay(self) -> None:
            # Must stay identical across sentinels because neither tether_ple_* nor
            # declared resident weights may be poisoned.
            out.fill_(float(tether_weights[0].item() + resident_weight[0].item()))

    rebuild = declare_weights({"w": resident_weight}, components=("w",))
    prepared = SimpleNamespace(
        serving_graphs={"decode1": _ReadsLiveWeightsGraph()},
        signatures={"decode1": SimpleNamespace(kind="decode", inputs=())},
        buffers={"tether_ple_weights": tether_weights, "logits": out},
        rebuild_weights=rebuild,
        export_zero_ranges=(
            (scratch.data_ptr(), scratch.nbytes),
            (tether_weights.data_ptr(), tether_weights.nbytes),
            (resident_weight.data_ptr(), resident_weight.nbytes),
        ),
        device=None,
    )
    report = check_disposable_sentinel_replay(
        prepared,
        stage_active=False,
        query_allocation=query,
        memset_fn=memset_cpu,
    )
    assert report.graphs[0].bitwise_exact is True
    assert int(tether_weights[0].item()) == 0x22
    assert int(resident_weight[0].item()) == 0x44

    class _FakeTieredMoeRuntime:
        def build_startup_tuning_graph(self):
            return None

        def zero_ranges(self):
            return ()

    prepared_tiered = SimpleNamespace(
        serving_graphs={"decode1": _ReadsLiveWeightsGraph()},
        signatures={"decode1": SimpleNamespace(kind="decode", inputs=())},
        buffers={"logits": out},
        resources=(_FakeTieredMoeRuntime(),),
        export_zero_ranges=((scratch.data_ptr(), scratch.nbytes),),
        device=None,
    )
    with pytest.raises(ValueError, match="tiered_moe_init"):
        check_disposable_sentinel_replay(
            prepared_tiered,
            stage_active=True,
            query_allocation=query,
            memset_fn=memset_cpu,
        )


def test_active_staging_nemotron_parse_vision_and_speculative_query_lengths():
    scratch = torch.zeros(16, dtype=torch.uint8)
    base_ptr = scratch.data_ptr()

    def memset_cpu(addr: int, fill_byte: int, size: int) -> None:
        off = addr - base_ptr
        scratch[off : off + size] = fill_byte

    def query(addr: int) -> tuple[int, int]:
        return base_ptr, scratch.nbytes

    buffers = {
        "frame_index": torch.zeros(1, dtype=torch.int32),
        "submission_sequence": torch.zeros(1, dtype=torch.int64),
        "live_rows": torch.zeros(1, dtype=torch.int32),
        "row_slot_ids": torch.full((2,), -1, dtype=torch.int32),
        "row_generations": torch.zeros(2, dtype=torch.int64),
        "request_state_rows": torch.zeros((2, 4), dtype=torch.int32),
        "query_lengths": torch.zeros(2, dtype=torch.int32),
        "sample_enabled": torch.zeros(2, dtype=torch.int32),
        "page_tables": torch.full((2, 4), -1, dtype=torch.int32),
        "token_ids": torch.zeros(16, dtype=torch.int32),
        "completion_records": torch.zeros((2, 2, 16), dtype=torch.int64),
        "vision_slot": torch.full((1,), -1, dtype=torch.int32),
        "vision_generation": torch.zeros(1, dtype=torch.int64),
        "vision_feature_slot": torch.zeros(1, dtype=torch.int32),
        "vision_feature_offset": torch.zeros(1, dtype=torch.int32),
        "vision_num_patches": torch.zeros(1, dtype=torch.int32),
        "vision_num_features": torch.zeros(1, dtype=torch.int32),
        "vision_cu_seqlens": torch.zeros(2, dtype=torch.int32),
        "vision_pixel_values": torch.zeros((16, 4), dtype=torch.float32),
        "vision_position_ids": torch.zeros((2, 2), dtype=torch.int64),
    }
    seen_spec_qlens: list[int] = []
    seen_packed_spec_qlens: list[int] = []
    seen_vision: list[tuple[int, int, int, list[list[int]]]] = []

    class _SpecGraph:
        def replay(self) -> None:
            seen_spec_qlens.append(int(buffers["query_lengths"][0].item()))

    class _PackedSpecGraph:
        def replay(self) -> None:
            seen_packed_spec_qlens.append(int(buffers["query_lengths"][0].item()))

    class _VisionGraph:
        def replay(self) -> None:
            seen_vision.append(
                (
                    int(buffers["vision_num_patches"][0].item()),
                    int(buffers["vision_num_features"][0].item()),
                    int(buffers["vision_cu_seqlens"][1].item()),
                    buffers["vision_position_ids"].tolist(),
                )
            )

    prepared = SimpleNamespace(
        max_active=2,
        serving_graphs={
            "speculative2x2": _SpecGraph(),
            "speculative2x8p4": _PackedSpecGraph(),
            "vision1024": _VisionGraph(),
        },
        signatures={
            "speculative2x2": SimpleNamespace(
                kind="speculative",
                batch_capacity=2,
                token_capacity=2,
                inputs=("live_rows", "row_slot_ids", "query_lengths", "sample_enabled"),
            ),
            "speculative2x8p4": SimpleNamespace(
                kind="speculative",
                batch_capacity=2,
                token_capacity=8,
                packed_token_capacity=4,
                inputs=("live_rows", "row_slot_ids", "query_lengths", "sample_enabled"),
            ),
            "vision1024": SimpleNamespace(
                kind="vision",
                batch_capacity=1,
                token_capacity=1024,
                inputs=("vision_num_patches", "vision_cu_seqlens", "vision_position_ids"),
            ),
        },
        buffers=buffers,
        server_config={
            "model_contract": {
                "cache": {"page_tokens": 64},
                "frontend": {
                    "image_layout": "NEMOTRON_PARSE_IMAGE_LAYOUT",
                },
                "graphs": [],
            }
        },
        export_zero_ranges=((base_ptr, scratch.nbytes),),
        device=None,
    )
    report = check_disposable_sentinel_replay(
        prepared,
        stage_active=True,
        query_allocation=query,
        memset_fn=memset_cpu,
    )
    assert len(report.graphs) == 3
    assert seen_spec_qlens and all(q == 2 for q in seen_spec_qlens)
    assert seen_packed_spec_qlens and all(q == 4 for q in seen_packed_spec_qlens)
    assert seen_vision and all(
        row == (16, 5, 26, [[64, 64], [64, 64]]) for row in seen_vision
    )


def test_prepare_and_check_cli_passes_path_snapshot_for_local_dir_and_hub_fetch(
    tmp_path, monkeypatch
):
    """CLI passes pathlib.Path to recipe.prepare for both local dirs and str fetch() results."""
    import json

    import ignition.cli as ignition_cli
    import ignition.cli.config as ignition_config
    import ignition.cli.environment as ignition_env
    import ignition.cli.preparation as ignition_prep
    import ignition.preparation.core_storage as core_storage_mod
    import ignition.preparation.tuning_replicas as tuning_replicas_mod
    import qualify.disposable_replay as dr
    from hyperflare_recipes.recipes.qwen38_dense.recipe import (
        CANONICAL_08B_GEOMETRY,
        _checkpoint_geometry,
    )

    (tmp_path / "config.json").write_text(
        json.dumps(
            {
                "text_config": {
                    "hidden_size": 1024,
                    "layer_types": ["linear_attention"] * 24,
                    "num_key_value_heads": 2,
                    "head_dim": 256,
                    "linear_num_key_heads": 16,
                    "linear_num_value_heads": 16,
                }
            }
        ),
        encoding="utf-8",
    )

    class _DummyStorage:
        def __init__(self, *, world: int):
            self.world = world

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def close(self):
            pass

    class _DummyPrepared:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    seen_snapshots: list[object] = []

    def _fake_prepare_recipe(prepare_fn, snapshot, plan, **kwargs):
        seen_snapshots.append(snapshot)
        assert isinstance(snapshot, Path), f"expected Path snapshot, got {type(snapshot).__name__}"
        assert _checkpoint_geometry(snapshot) == CANONICAL_08B_GEOMETRY
        return _DummyPrepared()

    monkeypatch.setattr(ignition_cli, "parse_args", lambda *a, **kw: SimpleNamespace(config=None))
    monkeypatch.setattr(ignition_env, "apply", lambda *a, **kw: None)
    monkeypatch.setattr(
        ignition_config.Configuration,
        "load",
        staticmethod(lambda path=None: SimpleNamespace(directory=lambda name: tmp_path)),
    )
    monkeypatch.setattr(ignition_prep.Host, "discover", staticmethod(lambda: object()))
    monkeypatch.setattr(ignition_prep, "resolve_parameters", lambda *a, **kw: object())
    monkeypatch.setattr(
        ignition_prep,
        "derive",
        lambda *a, **kw: SimpleNamespace(
            world_size=1,
            gpus=(0,),
            recipe=SimpleNamespace(b12x_environment=None),
        ),
    )
    monkeypatch.setattr(ignition_prep, "fetch", lambda model, hub_cache: str(tmp_path))
    monkeypatch.setattr(torch.cuda, "set_device", lambda idx: None)
    monkeypatch.setattr(core_storage_mod, "CoreStorage", _DummyStorage)
    monkeypatch.setattr(tuning_replicas_mod, "prepare_recipe", _fake_prepare_recipe)
    monkeypatch.setattr(
        dr,
        "check_disposable_sentinel_replay",
        lambda *a, **kw: SimpleNamespace(graphs=()),
    )

    cli_args = SimpleNamespace(
        model="qwen3.5-0.8b",
        gpus="0",
        no_compile=True,
        graphs=None,
        sentinels=DEFAULT_SENTINELS,
        strict_bitwise=False,
    )

    for directory in (tmp_path, None):
        model_stub = SimpleNamespace(
            directory=directory,
            recipe=SimpleNamespace(prepare=lambda *a, **kw: None),
        )
        monkeypatch.setattr(ignition_prep, "resolve_model", lambda *a, m=model_stub, **kw: m)
        dr._prepare_and_check_cli(cli_args, ())

    assert len(seen_snapshots) == 2
    assert all(isinstance(s, Path) and s == tmp_path for s in seen_snapshots)


def test_disambiguate_captures_multi_hop_newly_diverging_discrete_private_buffer():
    """A discrete private buffer flipping on a later re-collection pass is disambiguated cleanly."""
    scratch = torch.zeros(16, dtype=torch.uint8)
    base_ptr = scratch.data_ptr()
    logits = torch.zeros(4, dtype=torch.float32)
    aux_float = torch.zeros(4, dtype=torch.float32)
    histogram = torch.zeros(4, dtype=torch.int32)

    def memset_cpu(addr: int, fill_byte: int, size: int) -> None:
        offset = addr - base_ptr
        scratch[offset : offset + size] = fill_byte

    def query(addr: int) -> tuple[int, int]:
        return base_ptr, scratch.nbytes

    call_idx = [0]

    class _SpeculateState:
        def __init__(self, hist):
            self.histogram = hist

    class _MultiHopGraph:
        def replay(self) -> None:
            # Passes 1-2: fast pass (0xA5, 0x5A) -> only logits diverges slightly.
            # Passes 3-6: re-collection #0 (dig_a, dig_b, 0x5A, 0xFF) -> logits + aux_float diverge.
            # Passes 7-10: re-collection #1 (dig_a, dig_b, 0x5A, 0xFF) -> histogram flips on 0x5A
            #              for the first time (unseen in re-collection #0!).
            # Passes 11+: bounded retry #2 captures histogram in snap_a/snap_b/probe_snaps, and
            #             histogram reproduces baseline digest bitwise across sentinels.
            c = call_idx[0]
            call_idx[0] += 1
            jitter = 1e-4 if (c % 2 == 1) else 0.0
            logits.fill_(1.0 + jitter)
            aux_float.fill_(2.0 + (1e-4 if c >= 3 and (c % 2 == 0) else 0.0))
            if c in (8, 12):
                histogram[0] = 3
            else:
                histogram[0] = 2

    prepared = SimpleNamespace(
        serving_graphs={"speculative2x6p6": _MultiHopGraph()},
        signatures={
            "speculative2x6p6": SimpleNamespace(kind="speculative", inputs=())
        },
        buffers={"logits": logits, "aux_float": aux_float},
        resources=[_SpeculateState(histogram)],
        export_zero_ranges=((base_ptr, scratch.nbytes),),
        device=None,
    )

    report = check_disposable_sentinel_replay(
        prepared,
        stage_active=False,
        query_allocation=query,
        memset_fn=memset_cpu,
    )
    assert len(report.graphs) == 1
    assert "logits" in report.graphs[0].nondeterministic_buffers
    assert "resource[0].histogram" in report.graphs[0].nondeterministic_buffers


def test_disambiguate_discrete_buffer_past_retry_cap_accepts_overlap_and_rejects_sentinel_leak():
    """Past the bounded snapshot retry cap, discrete buffers require bitwise sentinel overlap and float buffers fail closed."""
    scratch = torch.zeros(16, dtype=torch.uint8)
    base_ptr = scratch.data_ptr()

    def memset_cpu(addr: int, fill_byte: int, size: int) -> None:
        offset = addr - base_ptr
        scratch[offset : offset + size] = fill_byte

    def query(addr: int) -> tuple[int, int]:
        return base_ptr, scratch.nbytes

    class _SpeculateState:
        def __init__(self, hist):
            self.histogram = hist

    def _run_scenario(*, leak_sentinel_into_histogram: bool, late_float_flip: bool):
        logits = torch.zeros(4, dtype=torch.float32)
        f1 = torch.zeros(2, dtype=torch.float32)
        f2 = torch.zeros(2, dtype=torch.float32)
        f3 = torch.zeros(2, dtype=torch.float32)
        f4 = torch.zeros(2, dtype=torch.float32)
        histogram = torch.zeros(2, dtype=torch.int32)
        call_idx = [0]

        class _LateFlipGraph:
            def replay(self) -> None:
                # Passes 0-1: fast pass -> only logits diverges.
                # Passes 2-5: collect #0 -> f1 diverges (retry 1).
                # Passes 6-9: collect #1 -> f2 diverges (retry 2).
                # Passes 10-13: collect #2 -> f3 diverges (retry 3).
                # Passes 14-17: collect #3 (final) -> histogram (and optionally f4) flips on 0x5A (pass 16).
                c = call_idx[0]
                call_idx[0] += 1
                jitter = 1e-4 if (c % 2 == 1) else 0.0
                logits.fill_(1.0 + jitter)
                f1.fill_(1.0 + (1e-4 if c >= 2 and c % 2 == 0 else 0.0))
                f2.fill_(1.0 + (1e-4 if c >= 6 and c % 2 == 0 else 0.0))
                f3.fill_(1.0 + (1e-4 if c >= 10 and c % 2 == 0 else 0.0))
                if late_float_flip and c == 16:
                    f4.fill_(1.0 + 1e-4)
                else:
                    f4.fill_(1.0)
                if leak_sentinel_into_histogram:
                    # Reads sentinel byte directly once collect #3 runs -> disjoint digests per sentinel.
                    histogram[0] = int(scratch[0].item()) if c >= 14 else 7
                else:
                    # Transient single-pass flip on pass 16; subsequent passes reproduce baseline 7.
                    histogram[0] = 8 if c == 16 else 7

        prepared = SimpleNamespace(
            serving_graphs={"speculative2x6p6": _LateFlipGraph()},
            signatures={
                "speculative2x6p6": SimpleNamespace(kind="speculative", inputs=())
            },
            buffers={"logits": logits, "f1": f1, "f2": f2, "f3": f3, "f4": f4},
            resources=[_SpeculateState(histogram)],
            export_zero_ranges=((base_ptr, scratch.nbytes),),
            device=None,
        )
        return check_disposable_sentinel_replay(
            prepared,
            stage_active=False,
            query_allocation=query,
            memset_fn=memset_cpu,
        )

    # 1. Transient discrete flip beyond retry cap passes via strict bitwise sentinel overlap.
    report = _run_scenario(leak_sentinel_into_histogram=False, late_float_flip=False)
    assert "resource[0].histogram" in report.graphs[0].nondeterministic_buffers

    # 2. Real sentinel leak into the discrete buffer MUST still fail with disjoint digests.
    with pytest.raises(DisposableReplayError, match="non-float buffer.*disjoint digests"):
        _run_scenario(leak_sentinel_into_histogram=True, late_float_flip=False)

    # 3. Unsnapshotted float buffer beyond retry cap MUST still fail closed.
    with pytest.raises(DisposableReplayError, match="without repeatability snapshot"):
        _run_scenario(leak_sentinel_into_histogram=False, late_float_flip=True)
