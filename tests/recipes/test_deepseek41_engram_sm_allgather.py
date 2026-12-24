# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU contract tests for zero-DMA SmP2PAllGather wiring in offloaded DeepSeek V4.1 Engram."""

from __future__ import annotations

from collections import deque
import contextlib
from dataclasses import replace
import sys
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
from torch.fx.experimental.proxy_tensor import make_fx
from b12x.comm.pcie.pcie_sm_allgather import PCIeSmP2PAllGather
from b12x.sequence import engram as b12x_engram
from ignition.preparation.compilation import _lower_storage

from hyperflare_recipes.components import collectives as col_mod
from hyperflare_recipes.components.collectives import PreparedAllGather
from hyperflare_recipes.components.embedding_partition import EmbeddingHeadPartition
from hyperflare_recipes.components.paged_batch import Metadata
from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.parameters import TieredMoeOffloadParameters
from hyperflare_recipes.recipes.deepseek41 import bootstrap as ds_bootstrap
from hyperflare_recipes.recipes.deepseek41 import engram as ds_engram
from hyperflare_recipes.recipes.deepseek41.tp3_policy import DeepSeek41TP3Policy
from ignition.components import engram as core_engram
from ignition.components.engram import EngramInputs
from ignition.preparation.runtime_core import FileSource


def _cpu_sm_allgather(
    *,
    rank: int = 0,
    world_size: int = 2,
    max_bytes: int = ds_bootstrap.ENGRAM_SM_ALL_GATHER_MAX_ROWS * 6144 * 2,
) -> PCIeSmP2PAllGather:
    return PCIeSmP2PAllGather(
        rank=rank,
        world_size=world_size,
        device="cpu",
        max_bytes=max_bytes,
        signal_ptrs=[0x1000 + i * 0x1000 for i in range(world_size)],
        staging_ptrs=[0x10000 + i * 0x100000 for i in range(world_size)],
        exchange_group=SimpleNamespace(tag="pg"),
        threads=256,
        blocks=32,
        stream_affine=False,
    )


def _offload_config(
    *,
    devices: tuple[int, ...] = (0, 1),
    prefill_chunk: int = 8192,
    offload_enabled: bool = True,
    row_shard_prefill: bool = False,
    engram_full_projection: bool = True,
    trellismx: bool = True,
    trellismx_sidecar_sha256: str | None = None,
) -> ds_bootstrap.PreparationConfig:
    base = ds_bootstrap.PreparationConfig().parameters
    params = replace(
        base,
        prefill_chunk=prefill_chunk,
        row_shard_prefill=row_shard_prefill,
        speculation=None,
        tiered_moe_offload=TieredMoeOffloadParameters(enabled=offload_enabled),
    )
    policy = DeepSeek41TP3Policy.resolve(
        world_size=len(devices),
        prefill_chunk_size=prefill_chunk,
        row_shard_prefill=row_shard_prefill,
        trellismx=trellismx,
        tiered_offload=offload_enabled,
    )
    if policy.memory.engram_full_projection != engram_full_projection:
        policy = replace(
            policy,
            memory=replace(policy.memory, engram_full_projection=engram_full_projection),
        )
    return ds_bootstrap.PreparationConfig(
        devices=devices,
        parameters=params,
        policy=policy,
        trellismx_sidecar_sha256=trellismx_sidecar_sha256,
    )


def _make_tables(tmp_path, geometry, world: int, rank: int, tokens: int) -> ds_engram.Tables:
    rows = geometry.num_embeddings[0]
    staged_heads = 24 // world if world > 1 else 24
    timings = SimpleNamespace(
        timestamps=torch.zeros((2, 3), dtype=torch.int64),
        frame=torch.zeros((1,), dtype=torch.int32),
    )
    partition = EmbeddingHeadPartition.for_rank(geometry.offsets[0], rows, rank, world)
    inputs = {
        1: EngramInputs(
            weights=torch.zeros((tokens * staged_heads, 256), dtype=torch.uint8),
            scales=torch.zeros((tokens * staged_heads, 8), dtype=torch.uint8),
            hashes=torch.full((tokens, staged_heads), -1, dtype=torch.int64),
            ready=SimpleNamespace(cuda_event=777),
            timings=timings,
            interval=0,
        )
    }
    mailbox_tensor = torch.zeros((tokens * staged_heads + 1,), dtype=torch.int64)
    mailboxes = {1: SimpleNamespace(host_view=mailbox_tensor, device_view=mailbox_tensor)}
    sources = {
        1: (
            FileSource(tmp_path / "w.bin", 0, rows * 256),
            FileSource(tmp_path / "s.bin", 0, rows * 8),
        )
    }
    row_mapping = {1: torch.tensor(partition.row_mapping, dtype=torch.int64)}
    columns = torch.tensor(
        [head * 256 + col for head in range(rank, 24, world) for col in range(256)],
        dtype=torch.int64,
    )
    return ds_engram.Tables(
        geometry,
        tuple(range(32)),
        sources,
        inputs,
        mailboxes,
        torch.tensor([9], dtype=torch.int64),
        TensorParallelShard(rank, world),
        row_mapping,
        columns,
        no_readiness_barrier=True,
    )


def test_should_load_engram_full_offloaded_and_unchanged_paths():
    local = SimpleNamespace(spans_hosts=False)
    roce = SimpleNamespace(spans_hosts=True)

    # Offloaded single-host PCIe TP>1 enables load_engram_full when policy allows it.
    for devices in ((0, 1), (0, 1, 2), (0, 1, 2, 3), (0, 1, 2, 3, 4, 5)):
        cfg = _offload_config(devices=devices, prefill_chunk=8192, offload_enabled=True)
        assert ds_bootstrap._should_load_engram_full(cfg, world_size=len(devices), coordinator=local) is True

    # Policy opt-out, small prefill, single rank, unsupported world size, and offloaded RoCE stay False.
    cfg_no_full = _offload_config(devices=(0, 1), prefill_chunk=8192, offload_enabled=True, engram_full_projection=False)
    assert ds_bootstrap._should_load_engram_full(cfg_no_full, world_size=2, coordinator=local) is False

    cfg_small = _offload_config(devices=(0, 1), prefill_chunk=256, offload_enabled=True)
    assert ds_bootstrap._should_load_engram_full(cfg_small, world_size=2, coordinator=local) is False

    cfg_tp1 = _offload_config(devices=(0,), prefill_chunk=8192, offload_enabled=True)
    assert ds_bootstrap._should_load_engram_full(cfg_tp1, world_size=1, coordinator=local) is False

    cfg_tp2_offload = _offload_config(devices=(0, 1), prefill_chunk=8192, offload_enabled=True)
    assert ds_bootstrap._should_load_engram_full(cfg_tp2_offload, world_size=12, coordinator=local) is False
    assert ds_bootstrap._should_load_engram_full(cfg_tp2_offload, world_size=16, coordinator=local) is False
    assert ds_bootstrap._should_load_engram_full(cfg_tp2_offload, world_size=2, coordinator=roce) is False
    assert ds_bootstrap._should_load_engram_full(cfg_tp2_offload, world_size=2, coordinator=None) is False

    # Offload policies requesting DMA-only projection_gather must not enable SM-P2P projection_full.
    cfg_proj_gather = replace(
        cfg_tp2_offload,
        policy=replace(
            cfg_tp2_offload.policy,
            memory=replace(cfg_tp2_offload.policy.memory, engram_projection_gather=True),
        ),
    )
    assert ds_bootstrap._should_load_engram_full(cfg_proj_gather, world_size=2, coordinator=local) is False

    # Non-offloaded PCIe and RoCE paths keep prior behavior.
    cfg_res_pcie = _offload_config(devices=(0, 1, 2, 3), prefill_chunk=8192, offload_enabled=False)
    assert ds_bootstrap._should_load_engram_full(cfg_res_pcie, world_size=4, coordinator=local) is True
    assert ds_bootstrap._should_load_engram_full(cfg_res_pcie, world_size=4, coordinator=roce) is False

    cfg_res_roce_rs = _offload_config(
        devices=(0, 1, 2, 3), prefill_chunk=8192, offload_enabled=False, row_shard_prefill=True
    )
    assert ds_bootstrap._should_load_engram_full(cfg_res_roce_rs, world_size=4, coordinator=roce) is True


def test_offloaded_bootstrap_creates_zero_dma_sm_all_gather_without_dma_all_reduce(monkeypatch):
    local = SimpleNamespace(spans_hosts=False)
    roce = SimpleNamespace(spans_hosts=True)
    peer_storage = object()
    storage = SimpleNamespace(peer_storage=peer_storage)

    sm_calls: list[dict[str, object]] = []
    ar_calls: list[dict[str, object]] = []
    sm_sentinel = _cpu_sm_allgather(rank=0, world_size=2)

    def _fake_sm_ag(group, device, *, max_bytes, ipc=None, **kwargs):
        sm_calls.append({"group": group, "device": device, "max_bytes": max_bytes, "ipc": ipc, **kwargs})
        return sm_sentinel

    monkeypatch.setattr(ds_bootstrap, "create_sm_all_gather_runtime", _fake_sm_ag)
    monkeypatch.setattr(
        ds_bootstrap,
        "create_all_reduce_runtime",
        lambda group, device, **kw: ar_calls.append(kw) or "oneshot_ar",
    )
    monkeypatch.setattr(
        ds_bootstrap,
        "create_dma_all_reduce_runtime",
        lambda *a, **kw: pytest.fail("tiered MoE offload must not allocate DmaAllReduce"),
    )
    monkeypatch.setattr(ds_bootstrap, "create_all_gather_runtime", lambda *a, **kw: "vocab_ag")
    monkeypatch.setattr(ds_bootstrap, "create_result_broadcast_runtime", lambda *a, **kw: "result_bcast")

    cfg_8k = _offload_config(devices=(0, 1), prefill_chunk=8192, offload_enabled=True)
    load_full = ds_bootstrap._should_load_engram_full(cfg_8k, world_size=2, coordinator=local)
    assert load_full is True

    collective, prefill, vocab, result, draft_vocab = ds_bootstrap._collective_runtimes(
        cfg_8k, "grp", "cuda:0", coordinator=local, core_storage=storage,
        verification_samples=16, load_engram_full=load_full,
    )
    assert collective == "oneshot_ar"
    assert prefill is None
    assert vocab == "vocab_ag"
    assert result is None
    assert draft_vocab is None
    assert ar_calls[0]["max_tokens"] >= 8192

    engram_rt = ds_bootstrap._engram_gather_runtime(
        cfg_8k, "grp", "cuda:0", coordinator=local, core_storage=storage,
        prefill_collective=prefill, load_engram_full=load_full,
    )
    assert engram_rt is sm_sentinel
    assert engram_rt.USES_DMA_COPY is False
    assert sm_calls == [{
        "group": "grp",
        "device": "cuda:0",
        "max_bytes": ds_bootstrap.ENGRAM_SM_ALL_GATHER_MAX_ROWS * 6144 * 2,
        "ipc": peer_storage,
    }]

    # Smaller prefill chunks cap max_bytes to the configured prefill capacity.
    sm_calls.clear()
    cfg_1k = _offload_config(devices=(0, 1), prefill_chunk=1024, offload_enabled=True)
    engram_rt_1k = ds_bootstrap._engram_gather_runtime(
        cfg_1k, "grp", "cuda:0", coordinator=local, core_storage=storage,
        prefill_collective=None, load_engram_full=True,
    )
    assert engram_rt_1k is sm_sentinel
    assert sm_calls[0]["max_bytes"] == 1024 * 6144 * 2

    # Non-offloaded DMA, RoCE, load_engram_full=False, and world==1 do not allocate SmP2PAllGather.
    sm_calls.clear()
    dma_rt = object()
    roce_rt = object()
    cfg_res = _offload_config(
        devices=(0, 1), prefill_chunk=8192, offload_enabled=False, trellismx_sidecar_sha256="ab" * 32
    )
    assert ds_bootstrap._engram_gather_runtime(
        cfg_res, "grp", "cuda:0", coordinator=local, core_storage=storage,
        prefill_collective=dma_rt, load_engram_full=True,
    ) is dma_rt
    assert ds_bootstrap._engram_gather_runtime(
        cfg_res, "grp", "cuda:0", coordinator=local, core_storage=storage,
        prefill_collective=None, load_engram_full=True,
    ) is None
    assert ds_bootstrap._engram_gather_runtime(
        cfg_8k, "grp", "cuda:0", coordinator=roce, core_storage=storage,
        prefill_collective=roce_rt, load_engram_full=False,
    ) is roce_rt
    assert ds_bootstrap._engram_gather_runtime(
        cfg_8k, "grp", "cuda:0", coordinator=local, core_storage=storage,
        prefill_collective=None, load_engram_full=False,
    ) is None
    cfg_tp1 = _offload_config(devices=(0,), prefill_chunk=8192, offload_enabled=True)
    assert ds_bootstrap._engram_gather_runtime(
        cfg_tp1, "grp", "cuda:0", coordinator=local, core_storage=storage,
        prefill_collective=None, load_engram_full=True,
    ) is None
    assert ds_bootstrap._engram_gather_runtime(
        cfg_8k, None, "cuda:0", coordinator=local, core_storage=storage,
        prefill_collective=None, load_engram_full=True,
    ) is None
    cfg_small = _offload_config(devices=(0, 1), prefill_chunk=256, offload_enabled=True)
    assert ds_bootstrap._engram_gather_runtime(
        cfg_small, "grp", "cuda:0", coordinator=local, core_storage=storage,
        prefill_collective=None, load_engram_full=True,
    ) is None
    cfg_proj_gather = replace(
        cfg_8k,
        policy=replace(
            cfg_8k.policy,
            memory=replace(cfg_8k.policy.memory, engram_projection_gather=True),
        ),
    )
    assert ds_bootstrap._engram_gather_runtime(
        cfg_proj_gather, "grp", "cuda:0", coordinator=local, core_storage=storage,
        prefill_collective=None, load_engram_full=True,
    ) is None
    assert sm_calls == []


def test_sm_all_gather_supported_world_sizes_fails_closed_when_b12x_module_missing(monkeypatch):
    local = SimpleNamespace(spans_hosts=False)
    storage = SimpleNamespace(peer_storage=object())
    cfg_8k = _offload_config(devices=(0, 1), prefill_chunk=8192, offload_enabled=True)

    monkeypatch.setitem(sys.modules, "b12x.comm.pcie.pcie_sm_allgather", None)
    assert ds_bootstrap._sm_all_gather_supported_world_sizes() == ()
    assert ds_bootstrap._should_load_engram_full(cfg_8k, world_size=2, coordinator=local) is False
    assert ds_bootstrap._engram_gather_runtime(
        cfg_8k, "grp", "cuda:0", coordinator=local, core_storage=storage,
        prefill_collective=None, load_engram_full=True,
    ) is None


def test_capture_collective_target_wraps_and_deduplicates_three_collectives():
    events: list[tuple[str, str]] = []

    class _FakeCollective:
        def __init__(self, label: str):
            self.label = label

        @contextlib.contextmanager
        def capture(self, *, stream=None):
            events.append(("enter", self.label))
            try:
                yield
            finally:
                events.append(("exit", self.label))

    ar = _FakeCollective("ar")
    dma = _FakeCollective("dma")
    sm = _FakeCollective("sm")

    wrapped_offload = ds_bootstrap._capture_collective_target(ar, None, sm)
    assert isinstance(wrapped_offload, ds_bootstrap._CaptureCollectives)
    assert wrapped_offload._items == (ar, sm)
    with wrapped_offload.capture(stream="s0"):
        events.append(("body", "ok"))
    assert events == [
        ("enter", "ar"),
        ("enter", "sm"),
        ("body", "ok"),
        ("exit", "sm"),
        ("exit", "ar"),
    ]

    wrapped_dma = ds_bootstrap._capture_collective_target(ar, dma, dma)
    assert isinstance(wrapped_dma, ds_bootstrap._CaptureCollectives)
    assert wrapped_dma._items == (ar, dma)
    assert ds_bootstrap._capture_collective_target(ar, ar, ar) is ar
    assert ds_bootstrap._capture_collective_target(None, None) is None

    # _CaptureCollectives.capture routes through enter_runtime_capture, supporting runtimes
    # whose capture() takes no stream argument and tracking _runtime_in_capture_context depth
    # alongside a real PCIeSmP2PAllGather instance across both normal exit and exceptions.
    no_stream_events: list[str] = []

    class _NoStreamCollective:
        @contextlib.contextmanager
        def capture(self):
            no_stream_events.append("enter")
            try:
                yield
            finally:
                no_stream_events.append("exit")

    no_stream_rt = _NoStreamCollective()
    sm_rt = _cpu_sm_allgather(rank=0, world_size=2)
    stream_token = object()
    wrapped_real = ds_bootstrap._capture_collective_target(no_stream_rt, None, sm_rt)
    assert isinstance(wrapped_real, ds_bootstrap._CaptureCollectives)
    assert wrapped_real._items == (no_stream_rt, sm_rt)
    assert col_mod._runtime_in_capture_context(no_stream_rt) is False
    assert col_mod._runtime_in_capture_context(sm_rt) is False

    with wrapped_real.capture(stream=stream_token):
        assert col_mod._ACTIVE_CAPTURE_DEPTH.get(id(no_stream_rt), 0) == 1
        assert col_mod._ACTIVE_CAPTURE_DEPTH.get(id(sm_rt), 0) == 1
        assert col_mod._runtime_in_capture_context(no_stream_rt) is True
        assert col_mod._runtime_in_capture_context(sm_rt) is True
        assert sm_rt._capture_context_depth == 1
        assert sm_rt._capture_stream is stream_token
    assert no_stream_events == ["enter", "exit"]
    assert col_mod._ACTIVE_CAPTURE_DEPTH.get(id(no_stream_rt), 0) == 0
    assert col_mod._ACTIVE_CAPTURE_DEPTH.get(id(sm_rt), 0) == 0
    assert col_mod._runtime_in_capture_context(no_stream_rt) is False
    assert col_mod._runtime_in_capture_context(sm_rt) is False
    assert sm_rt._capture_context_depth == 0
    assert sm_rt._capture_stream is None

    no_stream_events.clear()
    with pytest.raises(RuntimeError, match="capture boom"):
        with wrapped_real.capture(stream=stream_token):
            assert col_mod._runtime_in_capture_context(sm_rt) is True
            raise RuntimeError("capture boom")
    assert no_stream_events == ["enter", "exit"]
    assert col_mod._ACTIVE_CAPTURE_DEPTH.get(id(no_stream_rt), 0) == 0
    assert col_mod._ACTIVE_CAPTURE_DEPTH.get(id(sm_rt), 0) == 0
    assert col_mod._runtime_in_capture_context(sm_rt) is False
    assert sm_rt._capture_context_depth == 0


def _install_engram_cpu_stubs(monkeypatch, *, world: int):
    monkeypatch.setattr(dist, "get_process_group_ranks", lambda _grp: list(range(world)))
    declared: list[object] = []
    monkeypatch.setattr(col_mod, "declare", lambda session, reqs, **kw: declared.extend(reqs))
    monkeypatch.setattr(core_engram.engram, "Caps", lambda **kw: SimpleNamespace(**kw))
    monkeypatch.setattr(
        core_engram.engram,
        "plan",
        lambda caps, **kw: SimpleNamespace(handle=77, request=lambda **rkw: SimpleNamespace(**rkw)),
    )
    monkeypatch.setattr(core_engram, "declare", lambda session, reqs: None)
    monkeypatch.setattr(ds_engram, "declare", lambda session, reqs: None)
    monkeypatch.setattr(ds_engram.hyperconnection, "Caps", lambda **kw: SimpleNamespace(**kw))
    monkeypatch.setattr(
        ds_engram.hyperconnection,
        "plan",
        lambda caps, **kw: SimpleNamespace(request=lambda **rkw: SimpleNamespace(**rkw)),
    )

    class _FakeWait:
        def __init__(self, timings, interval, **kw):
            self.timings, self.interval, self.handle = timings, interval, 0

        def functional(self, *, session):
            return self

        def operands(self, source):
            b = torch.zeros((1, 8), dtype=torch.bfloat16)
            return b, torch.empty_like(b)

    monkeypatch.setattr(core_engram, "PreparedReadinessWait", _FakeWait)
    return declared


@pytest.mark.parametrize("world", [2, 3, 4, 6])
@pytest.mark.parametrize("tokens,expected_chunks", [(512, 1), (2048, 1), (4096, 2), (8192, 4)])
def test_prepared_engram_prefill_uses_chunked_sm_p2p_all_gather(
    monkeypatch, tmp_path, world: int, tokens: int, expected_chunks: int
):
    declared = _install_engram_cpu_stubs(monkeypatch, world=world)
    geometry = b12x_engram.build_geometry(layer_ids=(1,), base_table_size=101, compressed_vocab_size=32)
    rows = geometry.num_embeddings[0]
    (tmp_path / "w.bin").write_bytes(bytes(rows * 256))
    (tmp_path / "s.bin").write_bytes(bytes(rows * 8))

    proj_inputs: list[tuple[object, torch.Tensor]] = []
    mix_calls: list[torch.Tensor] = []

    class _RecordingProj:
        def __init__(self, source, weight, output, **kw):
            self.weight = weight

        def functional(self, **kw):
            return self

        def __call__(self, x):
            proj_inputs.append((self.weight, x.clone()))
            return torch.full((x.shape[0], 25600), 1.5, dtype=torch.bfloat16)

    def _forbid_reduce(*args, **kwargs):
        raise AssertionError("PreparedChunkedAllReduce must not be constructed on SM-P2P prefill path")

    monkeypatch.setattr(ds_engram, "QuantizedProjection", _RecordingProj)
    monkeypatch.setattr(ds_engram, "PreparedChunkedAllReduce", _forbid_reduce)
    monkeypatch.setattr(
        ds_engram.hyperconnection,
        "run_engram_mix",
        lambda src, proj, norm_w, *, eps, plan, out, token_mask: mix_calls.append(proj) or out.copy_(src),
    )

    sm_rt = _cpu_sm_allgather(rank=0, world_size=world)
    local_cols = 6144 // world
    expected_local = (
        torch.arange(tokens, dtype=torch.float32)[:, None] * 0.25
        + torch.arange(local_cols, dtype=torch.float32)[None, :] * 0.001
    ).to(torch.bfloat16)

    def _fake_lookup_compact(source, weight, scales, hashes, count, out, *rest):
        out.copy_(expected_local)

    def _fake_lookup(source, weight, scales, hashes, count, out, *rest):
        out.zero_()
        out[:, :local_cols].copy_(expected_local)

    monkeypatch.setattr(core_engram, "_lookup_compact", _fake_lookup_compact)
    monkeypatch.setattr(core_engram, "_lookup", _fake_lookup)

    gather_calls: list[tuple[tuple[int, ...], tuple[int, ...], object]] = []

    def _fake_sm_exec(inp, *, plan=None, out=None, launcher=None):
        gather_calls.append((tuple(inp.shape), tuple(out.shape), plan))
        for r in range(world):
            out[r].copy_(inp + float(r * 10))
        return out

    monkeypatch.setattr(sm_rt, "all_gather_to_dst", _fake_sm_exec)

    tables = _make_tables(tmp_path, geometry, world, rank=0, tokens=tokens)
    meta = Metadata.allocate(tokens, 1, 2, "cpu", max_query_tokens=tokens)
    meta.positions.copy_(torch.arange(tokens, dtype=torch.int64))
    meta.token_ids.copy_(torch.arange(tokens, dtype=torch.int64) % 32)
    meta.live_counts[0] = tokens
    pool = SimpleNamespace(config=SimpleNamespace(text={"rms_norm_eps": 1e-6}))
    scratch = ds_engram.EngramScratch.allocate(tokens, "cpu", world=world, full_projection=True)
    source = torch.zeros((tokens, 4, 5120), dtype=torch.bfloat16)
    output = torch.zeros_like(source)
    full_weight_sentinel = object()
    weights = {
        "projection": object(),
        "projection_full": full_weight_sentinel,
        "weight": torch.ones(5120, dtype=torch.float32),
    }

    op = ds_engram.PreparedEngram(
        1,
        weights,
        tables,
        source,
        output,
        meta,
        pool,
        scratch=scratch,
        session=object(),
        name="prefill.layer1.engram",
        workspace=None,
        runtime=object(),
        gather_runtime=sm_rt,
    )

    assert op.use_all_gather is True
    assert op.use_projection_gather is False
    assert op.use_all_to_all is False
    assert op.reduce is None
    with pytest.raises(ValueError, match="sharded reduce path, not all-gather"):
        op.enable_side()
    assert len(op.gather_bounds) == expected_chunks
    assert len(op.gather_parts) == expected_chunks
    assert len(declared) == expected_chunks
    for part in op.gather_parts:
        assert isinstance(part, PreparedAllGather)
        assert part.sm_p2p is True
        assert part.dma is False
        assert part.roce is False
        assert part.plan.query.surface == "SmP2PAllGather.all_gather_to_dst"

    result = op(source, meta)
    assert result.shape == source.shape
    assert len(gather_calls) == expected_chunks
    for ((begin, end), part), (in_shape, out_shape, plan) in zip(
        zip(op.gather_bounds, op.gather_parts, strict=True), gather_calls, strict=True
    ):
        step = end - begin
        assert in_shape == (step, local_cols)
        assert out_shape == (world, step, local_cols)
        assert plan is part.plan

    assert len(proj_inputs) == 1
    assert proj_inputs[0][0] is full_weight_sentinel
    gathered_full = proj_inputs[0][1]
    expected_full = torch.cat([expected_local + float(r * 10) for r in range(world)], dim=1)
    assert gathered_full.shape == (tokens, 6144)
    assert torch.equal(gathered_full.view(torch.uint16), expected_full.view(torch.uint16))
    assert len(mix_calls) == 1


@pytest.mark.parametrize("tokens", [1, 8, 256])
def test_prepared_engram_decode_and_small_prefill_keep_reduce_path_with_sm_gather_runtime(
    monkeypatch, tmp_path, tokens: int
):
    world = 2
    _install_engram_cpu_stubs(monkeypatch, world=world)
    geometry = b12x_engram.build_geometry(layer_ids=(1,), base_table_size=101, compressed_vocab_size=32)
    rows = geometry.num_embeddings[0]
    (tmp_path / "w.bin").write_bytes(bytes(rows * 256))
    (tmp_path / "s.bin").write_bytes(bytes(rows * 8))

    reduce_calls: list[torch.Tensor] = []

    class _FakeProj:
        def __init__(self, source, weight, output, **kw):
            self.weight = weight

        def functional(self, **kw):
            return self

        def __call__(self, x):
            return torch.ones((x.shape[0], 25600), dtype=torch.bfloat16)

    class _FakeReduce:
        def __init__(self, src, dst, *, runtime, **kw):
            self.runtime = runtime

        def functional(self, **kw):
            return self

        def __call__(self, x):
            reduce_calls.append(x)
            return x

    monkeypatch.setattr(ds_engram, "QuantizedProjection", _FakeProj)
    monkeypatch.setattr(ds_engram, "PreparedChunkedAllReduce", _FakeReduce)
    monkeypatch.setattr(core_engram, "_lookup_compact", lambda *a, **kw: None)
    monkeypatch.setattr(core_engram, "_lookup", lambda *a, **kw: None)
    monkeypatch.setattr(
        ds_engram.hyperconnection,
        "run_engram_mix",
        lambda src, proj, norm_w, *, eps, plan, out, token_mask: out.copy_(src),
    )

    sm_rt = _cpu_sm_allgather(rank=0, world_size=world)
    monkeypatch.setattr(
        sm_rt,
        "all_gather_to_dst",
        lambda *a, **kw: pytest.fail("decode and <512-token prefill must not call SmP2PAllGather"),
    )

    tables = _make_tables(tmp_path, geometry, world, rank=0, tokens=tokens)
    meta = Metadata.allocate(tokens, 1, 2, "cpu", max_query_tokens=tokens)
    meta.live_counts[0] = tokens
    pool = SimpleNamespace(config=SimpleNamespace(text={"rms_norm_eps": 1e-6}))
    scratch = ds_engram.EngramScratch.allocate(tokens, "cpu", world=world, full_projection=True)
    source = torch.zeros((tokens, 4, 5120), dtype=torch.bfloat16)
    output = torch.zeros_like(source)
    oneshot_rt = object()
    sharded_weight = object()
    weights = {
        "projection": sharded_weight,
        "projection_full": object(),
        "weight": torch.ones(5120, dtype=torch.float32),
    }

    op = ds_engram.PreparedEngram(
        1,
        weights,
        tables,
        source,
        output,
        meta,
        pool,
        scratch=scratch,
        session=object(),
        name="decode.layer1.engram",
        workspace=None,
        runtime=oneshot_rt,
        gather_runtime=sm_rt,
    )
    assert op.use_all_gather is False
    assert op.gather_parts == ()
    assert op.reduce is not None
    assert op.reduce.runtime is oneshot_rt
    assert op.projection.weight is sharded_weight

    op(source, meta)
    assert len(reduce_calls) == 1


def test_prepared_engram_sm_p2p_guards_missing_full_projection_single_rank_and_tiny_capacity(
    monkeypatch, tmp_path
):
    geometry = b12x_engram.build_geometry(layer_ids=(1,), base_table_size=101, compressed_vocab_size=32)
    rows = geometry.num_embeddings[0]
    (tmp_path / "w.bin").write_bytes(bytes(rows * 256))
    (tmp_path / "s.bin").write_bytes(bytes(rows * 8))

    monkeypatch.setattr(
        ds_engram,
        "QuantizedProjection",
        lambda *a, **kw: SimpleNamespace(functional=lambda **fkw: SimpleNamespace()),
    )
    monkeypatch.setattr(
        ds_engram,
        "PreparedChunkedAllReduce",
        lambda *a, **kw: SimpleNamespace(functional=lambda **fkw: SimpleNamespace()),
    )

    tokens = 512
    meta = Metadata.allocate(tokens, 1, 2, "cpu", max_query_tokens=tokens)
    pool = SimpleNamespace(config=SimpleNamespace(text={"rms_norm_eps": 1e-6}))
    source = torch.zeros((tokens, 4, 5120), dtype=torch.bfloat16)
    output = torch.zeros_like(source)

    # Without projection_full, SmP2PAllGather does not activate projection_gather or use_all_gather.
    _install_engram_cpu_stubs(monkeypatch, world=2)
    sm_rt = _cpu_sm_allgather(rank=0, world_size=2)
    tables_tp2 = _make_tables(tmp_path, geometry, world=2, rank=0, tokens=tokens)
    scratch_tp2 = ds_engram.EngramScratch.allocate(tokens, "cpu", world=2)
    op_no_full = ds_engram.PreparedEngram(
        1,
        {"projection": object(), "projection_gather": True, "weight": torch.ones(5120, dtype=torch.float32)},
        tables_tp2,
        source,
        output,
        meta,
        pool,
        scratch=scratch_tp2,
        session=object(),
        name="no_full",
        workspace=None,
        runtime=object(),
        gather_runtime=sm_rt,
    )
    assert op_no_full.use_projection_gather is False
    assert op_no_full.use_all_gather is False
    assert op_no_full.reduce is not None

    # Undersized SM-P2P shard_capacity (< one row of 3072 BF16 = 6144 B) fails closed.
    tiny_sm_rt = _cpu_sm_allgather(rank=0, world_size=2, max_bytes=4096)
    with pytest.raises(ValueError, match="SM-P2P runtime shard capacity is too small"):
        ds_engram.PreparedEngram(
            1,
            {
                "projection": object(),
                "projection_full": object(),
                "weight": torch.ones(5120, dtype=torch.float32),
            },
            tables_tp2,
            source,
            output,
            meta,
            pool,
            scratch=scratch_tp2,
            session=object(),
            name="tiny_cap",
            workspace=None,
            runtime=object(),
            gather_runtime=tiny_sm_rt,
        )

    # Single-rank path stays unchanged.
    _install_engram_cpu_stubs(monkeypatch, world=1)
    tables_tp1 = _make_tables(tmp_path, geometry, world=1, rank=0, tokens=tokens)
    scratch_tp1 = ds_engram.EngramScratch.allocate(tokens, "cpu", world=1)
    op_tp1 = ds_engram.PreparedEngram(
        1,
        {"projection": object(), "weight": torch.ones(5120, dtype=torch.float32)},
        tables_tp1,
        source,
        output,
        meta,
        pool,
        scratch=scratch_tp1,
        session=object(),
        name="tp1",
        workspace=None,
        runtime=None,
        gather_runtime=None,
    )
    assert op_tp1.sharded is False
    assert op_tp1.use_all_gather is False
    assert op_tp1.reduce is None


def _storage_root(node):
    seen = set()
    cur = node
    while isinstance(cur, torch.fx.Node) and cur not in seen:
        seen.add(cur)
        if cur.op == "call_function" and isinstance(cur.target, torch._ops.OpOverload):
            schema = cur.target._schema
            if len(schema.returns) == 1 and schema.returns[0].alias_info is not None:
                aliases = schema.returns[0].alias_info.before_set
                next_node = None
                for idx, arg_spec in enumerate(schema.arguments):
                    if arg_spec.alias_info is not None and aliases & arg_spec.alias_info.before_set:
                        val = cur.args[idx] if idx < len(cur.args) else cur.kwargs.get(arg_spec.name)
                        if isinstance(val, torch.fx.Node):
                            next_node = val
                            break
                if next_node is not None:
                    cur = next_node
                    continue
        break
    return cur


def _trace_storage_dag(fn):
    module = make_fx(
        fn,
        tracing_mode="fake",
        _allow_non_fake_inputs=True,
        _disable_torch_fn_metadata_mode=True,
    )()
    calls = _lower_storage(module)
    lowered_ops = [
        node.target._schema.name
        for node in module.graph.nodes
        if node.op == "call_function" and isinstance(node.target, torch._ops.OpOverload)
    ]
    call_names = [
        inv.target._schema.name
        if isinstance(inv.target, torch._ops.OpOverload)
        else getattr(inv.target, "__name__", str(inv.target))
        for inv in calls
    ]
    storage_nodes = []
    transitive_roots = {}
    next_aux_id = len(calls)
    for node in module.graph.nodes:
        if node.op == "call_function" and node.target is torch.ops.flare.storage_call.default:
            reads = set()
            for x in node.args[0]:
                if isinstance(x, torch.fx.Node):
                    reads.add(_storage_root(x))
                    reads.update(transitive_roots.get(x, ()))
            writes = {_storage_root(x) for x in node.args[1] if isinstance(x, torch.fx.Node)}
            handle = int(node.args[2])
            storage_nodes.append((handle, reads, writes))
        elif (
            node.op == "call_function"
            and isinstance(node.target, torch._ops.OpOverload)
            and node.target._schema.is_mutable
        ):
            reads = set()
            writes = set()
            schema = node.target._schema
            for idx, arg_spec in enumerate(schema.arguments):
                val = node.args[idx] if idx < len(node.args) else node.kwargs.get(arg_spec.name)
                if not isinstance(val, torch.fx.Node):
                    continue
                if arg_spec.alias_info is not None and arg_spec.alias_info.is_write:
                    writes.add(_storage_root(val))
                else:
                    reads.add(_storage_root(val))
                    reads.update(transitive_roots.get(val, ()))
            if writes:
                storage_nodes.append((next_aux_id, reads, writes))
                next_aux_id += 1
        else:
            root = _storage_root(node)
            acc = {root} if root is not node else set()
            for inp in node.all_input_nodes:
                acc.add(_storage_root(inp))
                acc.update(transitive_roots.get(inp, ()))
            if acc:
                transitive_roots[node] = acc

    n = len(storage_nodes)
    adj = {h: set() for h, _, _ in storage_nodes}
    for i in range(n):
        hi, ri, wi = storage_nodes[i]
        for j in range(i + 1, n):
            hj, rj, wj = storage_nodes[j]
            if (wi & rj) or (wi & wj) or (ri & wj):
                adj[hi].add(hj)
    return lowered_ops, call_names, adj


def _has_dep_path(adj, src_handle: int, dst_handle: int) -> bool:
    visited = {src_handle}
    queue = deque([src_handle])
    while queue:
        u = queue.popleft()
        if u == dst_handle:
            return True
        for v in adj.get(u, ()):
            if v not in visited:
                visited.add(v)
                queue.append(v)
    return False


def test_prepared_engram_sm_p2p_chunked_lowered_storage_dag_serializes_chunks(monkeypatch, tmp_path):
    """PreparedEngram chains chunk dependencies on shared SmP2PAllGather with zero snapshots."""
    world, tokens = 2, 8192
    _install_engram_cpu_stubs(monkeypatch, world=world)
    geometry = b12x_engram.build_geometry(layer_ids=(1,), base_table_size=101, compressed_vocab_size=32)
    rows = geometry.num_embeddings[0]
    (tmp_path / "w.bin").write_bytes(bytes(rows * 256))
    (tmp_path / "s.bin").write_bytes(bytes(rows * 8))

    class _FakeTraceProj:
        def __init__(self, source, weight, output, **kw):
            self.weight = weight

        def functional(self, **kw):
            return self

        def __call__(self, x):
            return x[:, :1].expand(x.shape[0], 25600).contiguous()

    def _fake_trace_mix(src, proj, norm_w, *, eps, plan, out, token_mask):
        out.copy_(src + proj[:, : src.shape[1]] * token_mask.to(src.dtype)[:, None])

    monkeypatch.setattr(ds_engram, "QuantizedProjection", _FakeTraceProj)
    monkeypatch.setattr(ds_engram.hyperconnection, "run_engram_mix", _fake_trace_mix)

    sm_rt = _cpu_sm_allgather(rank=0, world_size=world)
    pool = SimpleNamespace(config=SimpleNamespace(text={"rms_norm_eps": 1e-6}))

    tables = _make_tables(tmp_path, geometry, world, rank=0, tokens=tokens)
    meta = Metadata.allocate(tokens, 1, 2, "cpu", max_query_tokens=tokens)
    scratch = ds_engram.EngramScratch.allocate(tokens, "cpu", world=world, full_projection=True)
    source = torch.empty((tokens, 4, 5120), dtype=torch.bfloat16)
    output = torch.empty_like(source)
    weights = {
        "projection": object(),
        "projection_full": object(),
        "weight": torch.empty(5120, dtype=torch.float32),
    }
    op = ds_engram.PreparedEngram(
        1,
        weights,
        tables,
        source,
        output,
        meta,
        pool,
        scratch=scratch,
        session=object(),
        name="dag.prefill.layer1.engram",
        workspace=None,
        runtime=object(),
        gather_runtime=sm_rt,
    )
    assert len(op.gather_parts) == 4

    def forward_chained():
        return op(source, meta)

    lowered, names, adj = _trace_storage_dag(forward_chained)

    assert "flare::snapshot" not in lowered
    ag_handles = [i for i, n in enumerate(names) if n == "flare::pcie_all_gather"]
    assert len(ag_handles) == 4
    for idx in range(len(ag_handles) - 1):
        assert _has_dep_path(adj, ag_handles[idx], ag_handles[idx + 1])

    # Negative control: omitting dependencies leaves consecutive chunk gathers unordered in the DAG.
    def forward_unlinked():
        local = op.lookup_local(source, meta)
        chunks = [
            part(op.slice_exchange_chunk(local, begin, end))
            for (begin, end), part in zip(op.gather_bounds, op.gather_parts, strict=True)
        ]
        projected = op.project_gathered(chunks)
        return op.mix(source, projected, meta)

    _, names_nc, adj_nc = _trace_storage_dag(forward_unlinked)

    nc_handles = [i for i, n in enumerate(names_nc) if n == "flare::pcie_all_gather"]
    assert len(nc_handles) == 4
    for idx in range(len(nc_handles) - 1):
        assert not _has_dep_path(adj_nc, nc_handles[idx], nc_handles[idx + 1])


def test_verify_512_tokens_keeps_sharded_reduce_and_configure_engram_side_under_trellismx_offload(
    monkeypatch, tmp_path
):
    """Verify graphs at 512 tokens stay on sharded reduce so TrellisMX offload engram_side succeeds."""
    from hyperflare_recipes.components import side_streams as side_streams_mod
    from hyperflare_recipes.recipes.deepseek41 import decoder as ds_decoder

    world, tokens = 2, 512
    _install_engram_cpu_stubs(monkeypatch, world=world)
    geometry = b12x_engram.build_geometry(layer_ids=(1, 14), base_table_size=101, compressed_vocab_size=32)

    # Build a 2-layer Tables fixture (layers 1 and 14) matching DeepSeek V4.1 Engram placement.
    staged_heads = 24 // world
    timings = SimpleNamespace(
        timestamps=torch.zeros((2, 3), dtype=torch.int64),
        frame=torch.zeros((1,), dtype=torch.int32),
    )
    inputs_map, mailboxes_map, sources_map, row_mapping_map = {}, {}, {}, {}
    for ordinal, layer in enumerate((1, 14)):
        rows = geometry.num_embeddings[ordinal]
        w_file = tmp_path / f"w_{layer}.bin"
        s_file = tmp_path / f"s_{layer}.bin"
        w_file.write_bytes(bytes(rows * 256))
        s_file.write_bytes(bytes(rows * 8))
        partition = EmbeddingHeadPartition.for_rank(geometry.offsets[ordinal], rows, 0, world)
        inputs_map[layer] = EngramInputs(
            weights=torch.zeros((tokens * staged_heads, 256), dtype=torch.uint8),
            scales=torch.zeros((tokens * staged_heads, 8), dtype=torch.uint8),
            hashes=torch.full((tokens, staged_heads), -1, dtype=torch.int64),
            ready=SimpleNamespace(cuda_event=777 + ordinal),
            timings=timings,
            interval=ordinal,
        )
        mb = torch.zeros((tokens * staged_heads + 1,), dtype=torch.int64)
        mailboxes_map[layer] = SimpleNamespace(host_view=mb, device_view=mb)
        sources_map[layer] = (
            FileSource(w_file, 0, rows * 256),
            FileSource(s_file, 0, rows * 8),
        )
        row_mapping_map[layer] = torch.tensor(partition.row_mapping, dtype=torch.int64)
    columns = torch.tensor(
        [head * 256 + col for head in range(0, 24, world) for col in range(256)],
        dtype=torch.int64,
    )
    tables = ds_engram.Tables(
        geometry,
        tuple(range(32)),
        sources_map,
        inputs_map,
        mailboxes_map,
        torch.tensor([9], dtype=torch.int64),
        TensorParallelShard(0, world),
        row_mapping_map,
        columns,
        no_readiness_barrier=True,
    )

    monkeypatch.setattr(
        ds_engram,
        "QuantizedProjection",
        lambda *a, **kw: SimpleNamespace(functional=lambda **fkw: SimpleNamespace()),
    )
    monkeypatch.setattr(
        ds_engram,
        "PreparedChunkedAllReduce",
        lambda src, dst, *, runtime, **kw: SimpleNamespace(
            runtime=runtime, functional=lambda **fkw: SimpleNamespace(runtime=runtime)
        ),
    )
    registered_tasks: list[tuple[object, str, bool]] = []
    monkeypatch.setattr(
        side_streams_mod,
        "register",
        lambda fn, purpose, device, *, low_priority=True: registered_tasks.append((fn, purpose, low_priority))
        or SimpleNamespace(fn=fn, purpose=purpose, low_priority=low_priority),
    )

    policy = DeepSeek41TP3Policy.resolve(
        world_size=world,
        prefill_chunk_size=8192,
        trellismx=True,
        tiered_offload=True,
    )
    assert policy.decode.engram_side_layers == frozenset({1, 14})
    assert policy.decode.engram_side_split is True

    sm_rt = _cpu_sm_allgather(rank=0, world_size=world)
    oneshot_rt = object()

    # _layer_engram_gather_runtime keeps SM-P2P prefill-only while preserving prefill dispatch.
    assert ds_decoder._layer_engram_gather_runtime(sm_rt, mode="prefill", layer_runtime=oneshot_rt) is sm_rt
    assert ds_decoder._layer_engram_gather_runtime(sm_rt, mode="decode", layer_runtime=oneshot_rt) is None
    assert ds_decoder._layer_engram_gather_runtime(sm_rt, mode="verify", layer_runtime=oneshot_rt) is None

    meta = Metadata.allocate(tokens, 1, 2, "cpu", max_query_tokens=tokens)
    pool = SimpleNamespace(config=SimpleNamespace(text={"rms_norm_eps": 1e-6}))
    scratch = ds_engram.EngramScratch.allocate(tokens, "cpu", world=world, full_projection=False)
    source = torch.zeros((tokens, 4, 5120), dtype=torch.bfloat16)
    output = torch.zeros_like(source)
    weights = {
        "projection": object(),
        "projection_full": object(),
        "weight": torch.ones(5120, dtype=torch.float32),
    }

    verify_gather_rt = ds_decoder._layer_engram_gather_runtime(sm_rt, mode="verify", layer_runtime=oneshot_rt)
    eng1 = ds_engram.PreparedEngram(
        1,
        weights,
        tables,
        source,
        output,
        meta,
        pool,
        scratch=scratch,
        session=object(),
        name="verify512.layer1.engram",
        workspace=None,
        runtime=oneshot_rt,
        gather_runtime=verify_gather_rt,
        policy=policy,
    )
    eng14 = ds_engram.PreparedEngram(
        14,
        weights,
        tables,
        source,
        output,
        meta,
        pool,
        scratch=scratch,
        session=object(),
        name="verify512.layer14.engram",
        workspace=None,
        runtime=oneshot_rt,
        gather_runtime=verify_gather_rt,
        policy=policy,
    )
    assert eng1.use_all_gather is False and eng1.reduce is not None
    assert eng14.use_all_gather is False and eng14.reduce is not None

    def _stub_layer(engram=None):
        return SimpleNamespace(
            boundary=None,
            engram=engram,
            engram_side=None,
            engram_side_consumer=None,
            engram_side_stage1=None,
            engram_side_stage1_consumer=None,
            engram_side_stage2=None,
            engram_side_stage2_consumer=None,
            attention=None,
            tokens=tokens,
        )

    layers = [_stub_layer() for _ in range(16)]
    layers[1].engram = eng1
    layers[14].engram = eng14

    ds_decoder.configure_engram_side(
        layers,
        policy.decode.engram_side_layers,
        "verify",
        split=policy.decode.engram_side_split,
        dsa_overlap=policy.decode.engram2_dsa_overlap,
        tokens=tokens,
        stage1_layer=policy.decode.engram2_stage1_layer,
        stage2_layer=policy.decode.engram2_stage2_layer,
        runtime=oneshot_rt,
    )
    assert layers[0].engram_side is eng1
    assert layers[0].engram_side_consumer == 1
    assert layers[12].engram_side_stage1 is eng14
    assert layers[12].engram_side_stage1_consumer == 14
    assert layers[13].engram_side_stage2 is eng14
    assert layers[13].engram_side_stage2_consumer == 14
    assert len(registered_tasks) == 3

    # Backstop check: bypassing the prefill-only filter still fails closed in enable_side.
    bad_eng1 = ds_engram.PreparedEngram(
        1,
        weights,
        tables,
        source,
        output,
        meta,
        pool,
        scratch=scratch,
        session=object(),
        name="verify512.bad.layer1.engram",
        workspace=None,
        runtime=oneshot_rt,
        gather_runtime=sm_rt,
        policy=policy,
    )
    assert bad_eng1.use_all_gather is True and bad_eng1.reduce is None
    bad_layers = [_stub_layer() for _ in range(2)]
    bad_layers[1].engram = bad_eng1
    with pytest.raises(ValueError, match="sharded reduce path, not all-gather"):
        ds_decoder.configure_engram_side(
            bad_layers,
            frozenset({1}),
            "verify",
            split=True,
            tokens=tokens,
            runtime=oneshot_rt,
        )
