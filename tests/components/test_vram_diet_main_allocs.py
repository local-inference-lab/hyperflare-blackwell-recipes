# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU contract tests and SM120 CUDA parity tests for persistent weight-gather and repack-scratch placement."""

from __future__ import annotations

import contextlib
import os
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from hyperflare_recipes.components import weight_gather
from hyperflare_recipes.components.weight_gather import (
    _precompact_wob_last_rank,
    _prepack_pair_u8,
)
from hyperflare_recipes.recipes.deepseek41 import bootstrap as ds_bootstrap

_RUN_CUDA = os.environ.get("FLARE_RUN_CUDA_TESTS", "0").strip() == "1"


def test_precompact_wob_and_prepack_pair_use_persistent_empty_with_512b_alignment(monkeypatch) -> None:
    """Retained weight-gather precompact and prepack buffers allocate via persistent_empty(..., alignment=512)."""
    calls: list[tuple[tuple[int, ...], torch.dtype, torch.device, int]] = []
    real_empty = torch.empty

    def spy_persistent_empty(shape, dtype, device, *, stride=None, alignment=256):
        del stride
        calls.append((tuple(shape), dtype, torch.device(device), int(alignment)))
        return real_empty(shape, dtype=dtype, device=device)

    monkeypatch.setattr(weight_gather, "persistent_empty", spy_persistent_empty)

    # 1. _prepack_pair_u8 allocates a 512B-aligned persistent buffer and reuses it zero-copy on repeat calls.
    vals = torch.arange(1024, dtype=torch.uint8).view(32, 32)
    sc = torch.arange(512, dtype=torch.uint8).view(1, 512)
    packed = _prepack_pair_u8(vals, sc)
    assert len(calls) == 1
    assert calls[0] == ((1536,), torch.uint8, torch.device("cpu"), 512)
    assert torch.equal(packed[:1024], vals.reshape(-1))
    assert torch.equal(packed[1024:], sc.reshape(-1))

    # Adjacent views into the same packed storage hit the zero-copy path with no second allocation.
    reused = _prepack_pair_u8(packed[:1024].view(32, 32), packed[1024:].view(1, 512))
    assert len(calls) == 1
    assert reused.data_ptr() == packed.data_ptr()
    assert torch.equal(reused, packed)

    # 2. _precompact_wob_last_rank allocates via persistent_empty with 512B alignment and exact live bytes.
    hidden, local_cols, last_cols = 4, 8, 4
    m_tiles, local_ktiles, last_ktiles = 1, 2, 1
    full_v = hidden * local_cols
    full_s = m_tiles * local_ktiles * 512
    src = torch.arange(full_v + full_s, dtype=torch.int64).remainder(251).to(torch.uint8)
    compact_spec = ("wob", hidden, local_cols, last_cols, m_tiles, local_ktiles, last_ktiles)
    compacted = _precompact_wob_last_rank(src, compact_spec)
    expected_bytes = hidden * last_cols + m_tiles * last_ktiles * 512
    assert len(calls) == 2
    assert calls[1] == ((expected_bytes,), torch.uint8, torch.device("cpu"), 512)
    assert torch.equal(
        compacted[: hidden * last_cols].view(hidden, last_cols),
        src[:full_v].view(hidden, local_cols)[:, :last_cols],
    )
    assert torch.equal(
        compacted[hidden * last_cols :].view(m_tiles, last_ktiles, 512),
        src[full_v:].view(m_tiles, local_ktiles, 512)[:, :last_ktiles, :],
    )


def test_capture_w4a8_resident_repack_allocates_scratch_transiently_in_graph_pool(
    monkeypatch, tmp_path: Path
) -> None:
    """_capture_w4a8_resident_repack never places repack_scratch in persistent storage."""
    from ignition.preparation import persistent as _persistent
    from hyperflare_recipes.components import tiered_moe_kernel

    persistent_empty_calls: list[tuple[tuple[int, ...], torch.dtype]] = []
    persistent_zero_calls: list[tuple[tuple[int, ...], torch.dtype]] = []
    recorded_tensors: list[torch.Tensor] = []
    repack_calls: list[tuple[str, torch.Tensor, torch.Tensor]] = []
    phase = {"state": "init"}

    def spy_persistent_empty(shape, dtype, device, **_kw):
        persistent_empty_calls.append((tuple(shape), dtype))
        return torch.empty(shape, dtype=dtype, device=device)

    def spy_persistent_zeros(shape, dtype, device, **_kw):
        persistent_zero_calls.append((tuple(shape), dtype))
        return torch.zeros(shape, dtype=dtype, device=device)

    class FakeGraph:
        def __init__(self, keep_graph=False):
            self.keep_graph = keep_graph

    @contextlib.contextmanager
    def fake_graph_ctx(graph, pool=None, stream=None):
        del graph, pool, stream
        phase["state"] = "capture"
        try:
            yield
        finally:
            phase["state"] = "post_capture"

    @contextlib.contextmanager
    def fake_transient_ctx(_storage):
        phase["state"] = "warmup"
        try:
            yield
        finally:
            phase["state"] = "post_warmup"

    class FakeStream:
        def wait_stream(self, _other):
            pass

        def synchronize(self):
            pass

    fake_mod = SimpleNamespace(
        tiered_moe_repack_w4a8_resident=lambda w13, w2, s1, s2, h, inter, n64, flag, *_rest: repack_calls.append(
            (phase["state"], s1, s2)
        ),
        tiered_moe_finish_w4a8_repack=lambda needed, ready, status: None,
    )

    monkeypatch.setattr(_persistent, "persistent_empty", spy_persistent_empty)
    monkeypatch.setattr(ds_bootstrap, "persistent_zeros", spy_persistent_zeros)
    monkeypatch.setattr(ds_bootstrap, "record_numeric_tensor", recorded_tensors.append)
    monkeypatch.setattr(ds_bootstrap, "transient_storage_context", fake_transient_ctx)
    monkeypatch.setattr(tiered_moe_kernel, "initialize", lambda _cache_dir: fake_mod)
    monkeypatch.setattr(torch.cuda, "device", lambda _d: contextlib.nullcontext())
    monkeypatch.setattr(torch.cuda, "current_stream", lambda _d: FakeStream())
    monkeypatch.setattr(torch.cuda, "stream", lambda _s: contextlib.nullcontext())
    monkeypatch.setattr(torch.cuda, "CUDAGraph", FakeGraph)
    monkeypatch.setattr(torch.cuda, "graph", fake_graph_ctx)

    hidden, inter, experts = 256, 128, 4
    w1_fp4 = torch.zeros((experts, 2 * inter, hidden // 2), dtype=torch.uint8)
    w2_fp4 = torch.zeros((experts, hidden, inter // 2), dtype=torch.uint8)
    rep_val = SimpleNamespace(w13_rp=True, w2_rp=True, n64_repack=False)
    impl = SimpleNamespace(
        representation=SimpleNamespace(value=rep_val),
        plan=SimpleNamespace(w13_layout="w13"),
        w1_fp4=w1_fp4,
        w2_fp4=w2_fp4,
    )
    layer = SimpleNamespace(experts=SimpleNamespace(experts=SimpleNamespace(_impl=impl)))

    tuning_graphs, bindings, buffers, scratch = ds_bootstrap._capture_w4a8_resident_repack(
        (layer,),
        hidden_size=hidden,
        intermediate_size=inter,
        device=torch.device("cpu"),
        stream=FakeStream(),
        graph_pool=("fake_pool", 1),
        core_storage=None,
        serving_graph_names=("decode1",),
        chunk_experts=2,
        kernel_cache=tmp_path / "kcache",
    )

    assert scratch is None
    assert persistent_empty_calls == []
    assert persistent_zero_calls == [((1,), torch.int32)] * 3
    assert len(recorded_tensors) == 3
    assert set(tuning_graphs) == {"w4a8_resident_repack"}
    assert "decode1" in bindings
    assert set(buffers) == {"w4a8_repack_needed", "w4a8_repack_ready", "w4a8_repack_status"}
    assert [entry[0] for entry in repack_calls] == ["warmup", "capture"]
    expected_words = 2 * max(2 * inter * (hidden // 8), hidden * (inter // 8))
    for _st, s1, s2 in repack_calls:
        assert s1 is s2
        assert s1.dtype == torch.int32
        assert s1.numel() == expected_words
    assert repack_calls[0][1] is not repack_calls[1][1]


@pytest.mark.skipif(
    not (_RUN_CUDA and torch.cuda.is_available()),
    reason="requires FLARE_RUN_CUDA_TESTS=1 and a CUDA device",
)
def test_persistent_weight_gather_and_transient_repack_scratch_cuda(tmp_path: Path) -> None:
    """SM120 CUDA test: persistent_empty packs into PersistentTensorArena and repack_scratch reuses graph_pool."""
    from b12x.moe import fused_moe as moe
    from ignition.preparation import persistent as _persistent

    device = torch.device("cuda", 0)
    torch.cuda.set_device(device)
    torch.manual_seed(123)

    class _CudaPersistentStorageStub:
        """Minimal real-CUDA PersistentTensorArena storage implementing CoreStorage._persistent_empty."""

        def __init__(self, dev: torch.device, capacity_bytes: int = 8 << 20):
            self.device = 0 if dev.index is None else int(dev.index)
            self._slab = torch.empty((capacity_bytes + 512,), dtype=torch.uint8, device=dev)
            base_ptr = self._slab.data_ptr()
            self._base_off = (512 - (base_ptr % 512)) % 512
            self.used = 0
            self.allocations: list[tuple[tuple[int, ...], torch.dtype, int, int]] = []

        def _persistent_empty(self, shape, stride, dtype, nbytes, alignment):
            aligned = (self.used + alignment - 1) & ~(alignment - 1)
            byte_off = self._base_off + aligned
            assert byte_off + nbytes <= self._slab.numel()
            self.used = aligned + nbytes
            self.allocations.append((tuple(shape), dtype, int(nbytes), int(alignment)))
            elem_off = byte_off // dtype.itemsize
            return torch.empty(0, dtype=dtype, device=self._slab.device).set_(
                self._slab.untyped_storage(), elem_off, shape, stride
            )

    storage = _CudaPersistentStorageStub(device)
    token = _persistent._ACTIVE_STORAGE.set(storage)
    try:
        # 1. Verify _prepack_pair_u8 and _precompact_wob_last_rank allocate in persistent storage
        #    with 512B alignment and 0 B PyTorch caching-allocator growth.
        src_vals = torch.randint(0, 256, (128, 512), dtype=torch.uint8, device=device)
        src_sc = torch.randint(0, 256, (4, 512), dtype=torch.uint8, device=device)
        torch.cuda.synchronize(device)
        alloc_before = torch.cuda.memory_allocated(device)
        used_before = storage.used

        packed = _prepack_pair_u8(src_vals, src_sc)
        assert packed.data_ptr() % 512 == 0
        assert torch.cuda.memory_allocated(device) == alloc_before
        assert storage.used - used_before >= packed.nbytes
        assert storage.allocations[-1][3] == 512
        assert torch.equal(packed[: src_vals.numel()], src_vals.reshape(-1))
        assert torch.equal(packed[src_vals.numel() :], src_sc.reshape(-1))

        # Second call on adjacent views into the packed buffer hits zero-copy fast path.
        used_after_pack = storage.used
        reused = _prepack_pair_u8(
            packed[: src_vals.numel()].view_as(src_vals),
            packed[src_vals.numel() :].view_as(src_sc),
        )
        assert reused.data_ptr() == packed.data_ptr()
        assert storage.used == used_after_pack

        # _precompact_wob_last_rank also packs into persistent storage with 512B alignment.
        hidden, local_cols, last_cols = 256, 384, 256
        m_tiles, local_ktiles, last_ktiles = 2, 3, 2
        wob_src = torch.randint(
            0, 256, (hidden * local_cols + m_tiles * local_ktiles * 512,), dtype=torch.uint8, device=device
        )
        compact_spec = ("wob", hidden, local_cols, last_cols, m_tiles, local_ktiles, last_ktiles)
        alloc_before_cmp = torch.cuda.memory_allocated(device)
        used_before_cmp = storage.used
        compacted = _precompact_wob_last_rank(wob_src, compact_spec)
        assert compacted.data_ptr() % 512 == 0
        assert torch.cuda.memory_allocated(device) == alloc_before_cmp
        assert storage.used - used_before_cmp >= compacted.nbytes
        assert storage.allocations[-1][3] == 512
        assert torch.equal(
            compacted[: hidden * last_cols].view(hidden, last_cols),
            wob_src[: hidden * local_cols].view(hidden, local_cols)[:, :last_cols],
        )

        # 2. Verify _capture_w4a8_resident_repack keeps repack_scratch out of persistent storage,
        #    reuses an already-primed graph_pool with 0 B extra pool growth, and repacks bit-exact.
        hidden_m, inter_m, experts = 5120, 768, 8
        w1_logical = torch.randint(
            0, 256, (experts, 2 * inter_m, hidden_m // 2), dtype=torch.uint8, device=device
        )
        w2_logical = torch.randint(
            0, 256, (experts, hidden_m, inter_m // 2), dtype=torch.uint8, device=device
        )
        w1_scales = torch.randint(
            110, 136, (experts, 2 * inter_m, hidden_m // 32), dtype=torch.uint8, device=device
        )
        w2_scales = torch.randint(
            110, 136, (experts, hidden_m, inter_m // 32), dtype=torch.uint8, device=device
        )
        ones = torch.ones(experts, dtype=torch.float32, device=device)
        plan = moe.plan_weights(
            source=moe.PackedSource(format="fp4_e8m0_k32", w13_layout="w13"),
            activation=moe.ActivationSpec(mode="a8", nonlinearity="silu", io_dtype=torch.bfloat16),
            geometry=moe.MoEGeometry(num_experts=experts, hidden_size=hidden_m, intermediate_size=inter_m),
            constraints=moe.WeightPlanConstraints(scale_compression=None),
        )
        packed_w = moe.PackedWeights(
            w13=w1_logical.clone(),
            w2=w2_logical.clone(),
            w13_block_scales=w1_scales.clone(),
            w2_block_scales=w2_scales.clone(),
            w13_global_scales=ones.clone(),
            w2_global_scales=ones.clone(),
        )
        prepared = moe.prepare_weights(plan=plan, weights=packed_w)
        impl = prepared._impl
        ref_w1 = impl.w1_fp4.clone()
        ref_w2 = impl.w2_fp4.clone()

        stream = torch.cuda.Stream(device=device)
        graph_pool = torch.cuda.graph_pool_handle()

        # Prime graph_pool with a serving graph larger than repack_scratch (32 MiB > ~15 MiB for chunk=4).
        primer = torch.cuda.CUDAGraph(keep_graph=True)
        with torch.cuda.device(device), torch.cuda.graph(primer, pool=graph_pool, stream=stream):
            prime_buf = torch.empty((8 << 20,), dtype=torch.int32, device=device)  # 32 MiB
            prime_buf.zero_()
            del prime_buf
        stream.synchronize()

        def _graph_pool_bytes() -> int:
            pid = tuple(graph_pool)
            return sum(
                int(seg.get("total_size", 0))
                for seg in torch.cuda.memory_snapshot()
                if tuple(seg.get("segment_pool_id", ())) == pid
            )

        used_before_repack = storage.used
        pool_bytes_before = _graph_pool_bytes()
        assert pool_bytes_before >= (32 << 20)

        layer = SimpleNamespace(experts=SimpleNamespace(experts=prepared))
        tuning_graphs, _bindings, buffers, scratch = ds_bootstrap._capture_w4a8_resident_repack(
            (layer,),
            hidden_size=hidden_m,
            intermediate_size=inter_m,
            device=device,
            stream=stream,
            graph_pool=graph_pool,
            core_storage=None,
            serving_graph_names=("decode1",),
            chunk_experts=4,
            kernel_cache=tmp_path / "kcache",
        )
        try:
            assert scratch is None
            persistent_delta = storage.used - used_before_repack
            # Only the three 4-byte flags (<= 1 KiB with 256B alignment) land in persistent storage.
            assert persistent_delta <= 1024, f"repack_scratch leaked into persistent arena: {persistent_delta} B"
            # graph_pool did not grow because repack_scratch (~15 MiB) reused the existing 32 MiB serving pool.
            assert _graph_pool_bytes() == pool_bytes_before

            # Load raw logical MXFP4 weights + set repack_needed=1, replay tuning graph, verify bit-exact parity.
            impl.w1_fp4.view(torch.uint8).reshape(-1).copy_(w1_logical.reshape(-1))
            impl.w2_fp4.view(torch.uint8).reshape(-1).copy_(w2_logical.reshape(-1))
            buffers["w4a8_repack_needed"].fill_(1)
            buffers["w4a8_repack_ready"].zero_()
            buffers["w4a8_repack_status"].fill_(-1)
            with torch.cuda.stream(stream):
                tuning_graphs["w4a8_resident_repack"].graph.replay()
            stream.synchronize()

            assert torch.equal(impl.w1_fp4, ref_w1)
            assert torch.equal(impl.w2_fp4, ref_w2)
            assert int(buffers["w4a8_repack_needed"].item()) == 0
            assert int(buffers["w4a8_repack_ready"].item()) == 1
            assert int(buffers["w4a8_repack_status"].item()) == 0

            # Second replay is strictly idempotent.
            with torch.cuda.stream(stream):
                tuning_graphs["w4a8_resident_repack"].graph.replay()
            stream.synchronize()
            assert torch.equal(impl.w1_fp4, ref_w1)
            assert torch.equal(impl.w2_fp4, ref_w2)
        finally:
            tuning_graphs["w4a8_resident_repack"].graph.reset()
            primer.reset()
    finally:
        _persistent._ACTIVE_STORAGE.reset(token)
