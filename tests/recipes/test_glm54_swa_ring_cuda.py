# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Layout, tracing, accepted-prefix parity and CUDA graph replay for GLM-5.4 SWA rings."""

from __future__ import annotations

import os
from types import SimpleNamespace

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.fx.experimental.proxy_tensor import make_fx
from triton.runtime.interpreter import InterpretedFunction

from hyperflare_recipes.recipes.glm54 import stack as glm54_stack
from hyperflare_recipes.recipes.glm54.contract import INDEX_RECORD_BYTES, LATENT_RECORD_BYTES, PAGE_RECORDS
from hyperflare_recipes.recipes.glm54.pool import ContinuationPool
from tests.components._triton_test_support import assert_cuda_graph_zero_alloc_replay


def _require_cuda() -> torch.device:
    if os.environ.get("FLARE_RUN_CUDA_TESTS") != "1":
        pytest.skip("requires assigned CUDA device (FLARE_RUN_CUDA_TESTS=1)")
    if not torch.cuda.is_available():
        pytest.skip("CUDA device unavailable")
    return torch.device("cuda:0")


def _make_strided_ring(
    num_slots: int, window: int, rec_bytes: int, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    """Allocate a non-contiguous state_pool-like ring view with extra trailing columns per slot."""
    backing = torch.randint(0, 255, (num_slots, window + 4, rec_bytes), dtype=torch.uint8, device=device)
    ring = backing[:, :window, :]
    assert not ring.is_contiguous()
    return backing, ring


def _ring_views(backing, byte_offsets, window):
    return [
        backing[:, start : start + window * LATENT_RECORD_BYTES].view(backing.shape[0], window, LATENT_RECORD_BYTES)
        for start in byte_offsets
    ]


def test_glm54_shared_ring_offsets():
    pool = ContinuationPool.allocate(None, slots=2, pages=1, device="cpu", mtp=True)
    layers = range(pool.decoder.loop_start, pool.decoder.loop_end)
    rings = [pool.loop_layer(i).cache for i in layers]
    starts = [pool.layout.region(f"layer{i}.loop1.latent").offset for i in layers]
    assert len(set(b - a for a, b in zip(starts, starts[1:]))) > 1
    offsets = glm54_stack._compute_shared_ring_layer_offsets_u64
    assert offsets(rings) == tuple((start - starts[0]) // 8 for start in starts)
    assert offsets([]) is None
    assert offsets([torch.empty((2, 0, LATENT_RECORD_BYTES), dtype=torch.uint8)]) is None
    assert offsets([ring.clone() for ring in rings[:2]]) is None

    size = 2 * LATENT_RECORD_BYTES
    backing = torch.empty((2, 2 * size + 16), dtype=torch.uint8)
    assert offsets(_ring_views(backing, [8, size + 16], 2)) == (0, (size + 8) // 8)
    assert offsets(_ring_views(backing, [0, 0], 2)) is None
    assert offsets(_ring_views(backing, [0, size - 8], 2)) is None
    cross = torch.empty((3, 2 * size), dtype=torch.uint8)
    assert offsets([
        cross[:2, :size].view(2, 2, LATENT_RECORD_BYTES),
        cross.as_strided((2, 2, LATENT_RECORD_BYTES), (2 * size, LATENT_RECORD_BYTES, 1), storage_offset=2 * size - 8),
    ]) is None
    row_shift = torch.empty((3, size), dtype=torch.uint8)
    assert offsets([row_shift[:2].view(2, 2, LATENT_RECORD_BYTES), row_shift[1:3].view(2, 2, LATENT_RECORD_BYTES)]) is None
    assert offsets(_ring_views(backing, [1, size + 1], 2)) is None
    assert offsets(_ring_views(backing, [0, size + 1], 2)) is None
    assert offsets(_ring_views(backing[:1].expand(2, -1), [0, size], 2)) is None
    assert offsets(_ring_views(torch.empty((2, 2 * size + 1), dtype=torch.uint8), [0, size], 2)) is None


def test_glm54_spec_ring_batched_rejects_invalid_layout_before_empty_launch():
    size = 2 * LATENT_RECORD_BYTES
    backing = torch.full((3, 2 * size), 0xFF, dtype=torch.uint8)
    rings = _ring_views(backing, [0, size], 2)
    slab = torch.zeros((2, 3, LATENT_RECORD_BYTES), dtype=torch.uint8)
    offsets_tuple = (0, size // 8)
    offsets = torch.tensor(offsets_tuple)
    metadata = glm54_stack.DecoderMetadata.allocate(3, 1, 1, "cpu").indexed

    def commit(
        records=slab,
        caches=rings,
        table=offsets,
        expected=offsets_tuple,
        emitted=None,
        width=0,
        window=2,
    ):
        emitted_arg = torch.ones(1, dtype=torch.int32) if emitted is None else emitted
        glm54_stack._commit_spec_swa_ring_batched_op(
            records, caches, table, expected, metadata.positions, metadata.query_start_loc, metadata.state_slots,
            emitted_arg, torch.tensor([3]), width, window,
        )

    for records in (slab[0], slab.float(), slab[:, :2], slab[:, :, :-1].contiguous(), slab.transpose(0, 1)):
        with pytest.raises(ValueError, match="records"):
            commit(records=records)
    for caches in ([], rings[:1]):
        with pytest.raises(ValueError, match="one ring"):
            commit(caches=caches)
    for caches in ([r.clone() for r in rings], _ring_views(backing.float(), [0, size], 2), [rings[0], rings[1][:, :1]]):
        with pytest.raises(ValueError, match="aligned uint8 storage"):
            commit(caches=caches)
    for expected in ((0, 0), (0, size // 8 + 1), (0,)):
        with pytest.raises(ValueError, match="bound ring layout"):
            commit(expected=expected)
    for table in (offsets.int(), offsets[:1], offsets[None], torch.arange(4)[::2]):
        with pytest.raises(ValueError, match="int64 offset"):
            commit(table=table)
    for emitted in (torch.ones(1, dtype=torch.int64), torch.ones(2, dtype=torch.int32)):
        with pytest.raises(ValueError, match="invalid speculative SWA request metadata"):
            commit(emitted=emitted)
    for window in (0, 3):
        with pytest.raises(ValueError, match="window"):
            commit(window=window)
    with pytest.raises(ValueError, match="max_width"):
        commit(width=3, window=2)
    with pytest.raises(ValueError, match="CUDA"):
        commit()
    assert torch.all(backing == 0xFF)


def _ring_stack(rings):
    stack = object.__new__(glm54_stack.PreparedGlm54Stack)
    stack.device = rings[0].device
    stack.mode = "decode"
    stack.dcp = None
    stack.dcp_size = 1
    stack.record_swa, stack.paged_swa = True, False
    stack.loop_start, stack.loop_count = 1, len(rings)
    stack.loop_swa_window = rings[0].shape[1]
    stack.verification_width = 4
    stack.memory_capacity = torch.tensor([rings[0].shape[0]], device=stack.device)
    stack.layers = stack.cycle1_layers = ()
    stack.state = SimpleNamespace(layers=[None] + [SimpleNamespace(loop=SimpleNamespace(cache=r)) for r in rings])
    stack._spec_ring_offsets_host = None
    stack._spec_ring_bound_caches = None
    stack._spec_ring_layer_offsets_u64 = None
    stack.rebind_pages()
    return stack


def test_glm54_spec_ring_stack_rejects_invalid_records():
    rings = [torch.zeros((2, 4, LATENT_RECORD_BYTES), dtype=torch.uint8) for _ in range(2)]
    stack = _ring_stack(rings)
    metadata = glm54_stack.DecoderMetadata.allocate(4, 1, 1, "cpu")
    counts = torch.tensor([1])
    slab = torch.empty((2, 4, LATENT_RECORD_BYTES), dtype=torch.uint8)
    for records in (slab[:1], (slab[0],)):
        with pytest.raises(ValueError, match="expected 2 loop layer records"):
            stack.commit_swa_records(records, counts, metadata)
    for records in (slab[0], slab.float(), slab[:, :, :-1].contiguous(), slab[:, :3].contiguous()):
        with pytest.raises(ValueError, match="uint8"):
            stack.commit_swa_records(records, counts, metadata)


def test_glm54_spec_ring_stack_trace_and_rebind():
    batched = torch.ops.flare.glm54_commit_spec_swa_ring_batched.default
    single = torch.ops.flare.glm54_commit_spec_swa_ring.default
    with FakeTensorMode():
        device = torch.device("cuda:0")
        size = 4 * LATENT_RECORD_BYTES
        backing = torch.empty((3, 3 * size + 64), dtype=torch.uint8, device=device)
        rings = _ring_views(backing, [16, size + 16, 2 * size + 48], 4)
        stack = _ring_stack(rings)
        metadata = glm54_stack.DecoderMetadata.allocate(4, 1, 1, device)
        counts = torch.ones(1, dtype=torch.int64, device=device)
        slab = torch.empty((3, 4, LATENT_RECORD_BYTES), dtype=torch.uint8, device=device)

        def trace(records):
            gm = make_fx(lambda x: stack.commit_swa_records(x, counts, metadata), tracing_mode="fake")(records)
            calls = [n for n in gm.graph.nodes if n.target in (batched, single)]
            return gm, calls

        table = stack._spec_ring_layer_offsets_u64
        assert table is not None and table.shape == (3,) and table.dtype == torch.int64
        gm, (call,) = trace(slab)
        assert call.target == batched and call.args[0].op == "placeholder"
        assert all(getattr(gm, node.target) is ring for node, ring in zip(call.args[1], rings, strict=True))
        assert getattr(gm, call.args[2].target) is table
        assert tuple(call.args[3]) == stack._spec_ring_offsets_host
        assert call.args[7].meta["val"].dtype == torch.int32

        # A stale offset table must not address a different field in the same state row.
        stack.state.layers[2].loop.cache = _ring_views(backing, [size + 32], 4)[0]
        assert [n.target for n in trace(slab)[1]] == [single] * len(rings)
        version = table._version
        stack.rebind_pages()
        assert stack._spec_ring_layer_offsets_u64 is table and table._version > version
        assert [n.target for n in trace(slab)[1]] == [batched]
        assert [n.target for n in trace(tuple(slab))[1]] == [batched]

        for layer in stack.state.layers[1:]:
            layer.loop.cache = layer.loop.cache.clone()
        stack.rebind_pages()
        assert stack._spec_ring_layer_offsets_u64 is None
        for records in (slab, tuple(slab)):
            gm, calls = trace(records)
            assert [n.target for n in calls] == [single] * len(rings)
            for node, layer in zip(calls, stack.state.layers[1:], strict=True):
                assert getattr(gm, node.args[1].target) is layer.loop.cache


def test_glm54_spec_ring_stack_torch_compile_stale_offset_fallback():
    batched = torch.ops.flare.glm54_commit_spec_swa_ring_batched.default
    single = torch.ops.flare.glm54_commit_spec_swa_ring.default
    size = 4 * LATENT_RECORD_BYTES
    backing = torch.empty((3, 3 * size + 64), dtype=torch.uint8)
    rings = _ring_views(backing, [16, size + 16, 2 * size + 48], 4)
    stack = _ring_stack(rings)
    # Seed the device-table attributes on CPU so one compiled callable exercises guard invalidation.
    stack._spec_ring_bound_caches = tuple(rings)
    stack._spec_ring_layer_offsets_u64 = torch.tensor(stack._spec_ring_offsets_host, dtype=torch.int64)
    metadata = glm54_stack.DecoderMetadata.allocate(4, 1, 1, "cpu")
    counts = torch.ones(1, dtype=torch.int64)
    slab = torch.empty((3, 4, LATENT_RECORD_BYTES), dtype=torch.uint8)

    compiled_graphs: list[list[object]] = []

    def backend(gm, example_inputs):
        compiled_graphs.append([n.target for n in gm.graph.nodes if n.target in (batched, single)])
        return lambda *args: None

    torch._dynamo.reset()
    compiled = torch.compile(
        lambda x: stack.commit_swa_records(x, counts, metadata),
        backend=backend,
        fullgraph=True,
    )

    compiled(slab)
    assert compiled_graphs == [[batched]]
    # Shifting a ring view without rebind_pages() must invalidate guards on the same compiled callable.
    shifted = _ring_views(backing, [size + 32], 4)[0]
    stack.state.layers[2].loop.cache = shifted
    compiled(slab)
    assert compiled_graphs[-1] == [single] * len(rings)
    # Cloned independent storage without rebind_pages() must also stay on per-layer commits.
    stack.state.layers[2].loop.cache = rings[1].clone()
    compiled(slab)
    assert compiled_graphs[-1] == [single] * len(rings)
    # Rebinding to valid shared rings restores the single batched op on the same compiled callable.
    stack.state.layers[2].loop.cache = shifted
    rebound = stack._loop_ring_caches()
    new_offsets = glm54_stack._compute_shared_ring_layer_offsets_u64(rebound)
    assert new_offsets is not None
    stack._spec_ring_offsets_host = new_offsets
    stack._spec_ring_bound_caches = tuple(rebound)
    stack._spec_ring_layer_offsets_u64.copy_(torch.tensor(new_offsets, dtype=torch.int64))
    compiled(slab)
    assert compiled_graphs[-1] == [batched]


def test_glm54_swa_ring_stage_and_commit_cuda_parity_and_inactive_rows():
    device = _require_cuda()
    window = 16
    rec_bytes = glm54_stack.LATENT_RECORD_BYTES
    seqs = 5
    seq_lens = [10, 20, 6, 8, 4]
    total_tokens = sum(seq_lens)
    q_start = torch.tensor([0, 10, 30, 36, 44, 48], dtype=torch.int32, device=device)
    # seq 2 has inactive state_slot=0; seq 3 has OOB state_slot=mem_cap; seq 4 has -1 sentinel.
    mem_cap = torch.tensor([4], dtype=torch.int64, device=device)
    state_slots = torch.tensor([1, 2, 0, 4, -1], dtype=torch.int64, device=device)
    positions = torch.empty((total_tokens,), dtype=torch.int64, device=device)
    for s, e, p0 in [(0, 10, 5), (10, 30, 30), (30, 36, 12), (36, 44, 12), (44, 48, 12)]:
        positions[s:e] = torch.arange(p0, p0 + (e - s), dtype=torch.int64, device=device)

    backing, ring = _make_strided_ring(4, window, rec_bytes, device)
    backing_guard_before = backing[:, window:, :].clone()
    chunk = torch.full((seqs * window + total_tokens, rec_bytes), 0xAB, dtype=torch.uint8, device=device)

    glm54_stack._stage_swa_prior_op(ring, chunk, positions, q_start, state_slots, mem_cap, window)

    # Verify seq 0 staged prior 5 records [0..4] and left [5..15] untouched sentinel 0xAB
    for j in range(5):
        assert torch.equal(chunk[0 * window + j], ring[1, j % window])
    assert torch.all(chunk[5:window] == 0xAB)
    # Verify seq 1 staged prior 16 records [14..29] modulo window
    for j in range(window):
        assert torch.equal(chunk[1 * window + j], ring[2, (30 - window + j) % window])
    # Verify inactive seqs 2, 3, and 4 did not touch chunk
    assert torch.all(chunk[2 * window : 5 * window] == 0xAB)

    # Fill chunk token region with fresh unique payload and commit back into strided ring
    fresh = torch.randint(0, 255, (total_tokens, rec_bytes), dtype=torch.uint8, device=device)
    chunk[seqs * window :] = fresh
    ring_before = ring.clone()
    glm54_stack._commit_swa_ring_op(chunk, ring, positions, q_start, state_slots, mem_cap, window)

    # seq 0 committed all 10 records at positions 5..14
    for i in range(10):
        assert torch.equal(ring[1, (5 + i) % window], fresh[0 + i])
    # seq 1 committed trailing 16 of 20 records at positions 34..49
    for j in range(window):
        local_idx = (20 - window) + j
        assert torch.equal(ring[2, (30 + local_idx) % window], fresh[10 + local_idx])
    # Slot 0, slot 3, and trailing strided backing columns must be untouched
    assert torch.equal(ring[0], ring_before[0])
    assert torch.equal(ring[3], ring_before[3])
    assert torch.equal(backing[:, window:, :], backing_guard_before)

    chunk_ref = chunk.clone()

    def _reset():
        ring.copy_(ring_before)
        chunk.copy_(chunk_ref)

    def _stage_and_commit():
        glm54_stack._stage_swa_prior_op(ring, chunk, positions, q_start, state_slots, mem_cap, window)
        glm54_stack._commit_swa_ring_op(chunk, ring, positions, q_start, state_slots, mem_cap, window)

    assert_cuda_graph_zero_alloc_replay(_stage_and_commit, reset=_reset)


def test_glm54_swa_ring_spec_commit_cuda_parity_and_graph_replay():
    device = _require_cuda()
    window = 16
    rec_bytes = glm54_stack.LATENT_RECORD_BYTES
    seqs = 4
    width = 4
    total_tokens = seqs * width
    q_start = torch.tensor([0, 4, 8, 12, 16], dtype=torch.int32, device=device)
    # seq 2 inactive (0); seq 3 inactive (-1)
    state_slots = torch.tensor([1, 2, 0, -1], dtype=torch.int64, device=device)
    emitted = torch.tensor([3, 1, 4, 4], dtype=torch.int32, device=device)
    mem_cap = torch.tensor([4], dtype=torch.int64, device=device)
    positions = torch.tensor(
        [20, 21, 22, 23, 5, 6, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17],
        dtype=torch.int64,
        device=device,
    )

    backing, ring = _make_strided_ring(4, window, rec_bytes, device)
    backing_guard_before = backing[:, window:, :].clone()
    records = torch.randint(0, 255, (total_tokens, rec_bytes), dtype=torch.uint8, device=device)
    ring_ref = ring.clone()

    def _run():
        glm54_stack._commit_spec_swa_ring_op(
            records, ring, positions, q_start, state_slots, emitted, mem_cap, width, window
        )

    # Eager warmup before CUDA graph capture so Triton compiles outside capture.
    _run()
    torch.cuda.synchronize(device)
    ring.copy_(ring_ref)

    assert_cuda_graph_zero_alloc_replay(_run, reset=lambda: ring.copy_(ring_ref))

    # Check exact accepted records updated and rejected/inactive slots + trailing stride preserved
    for col in range(3):
        assert torch.equal(ring[1, (20 + col) % window], records[col])
    assert torch.equal(ring[1, 23 % window], ring_ref[1, 23 % window])
    assert torch.equal(ring[2, 5 % window], records[4])
    for col in range(1, 4):
        assert torch.equal(ring[2, (5 + col) % window], ring_ref[2, (5 + col) % window])
    assert torch.equal(ring[0], ring_ref[0])
    assert torch.equal(ring[3], ring_ref[3])
    assert torch.equal(backing[:, window:, :], backing_guard_before)


def _check_batched_spec_commit(device):
    layers, window, width = 28, 8, 4
    starts = []
    row_bytes = 16
    for layer in range(layers):
        # Match Glm54TextConfig's 7 full-indexer loop layers (26, 30, 34, 38, 42, 46, 50),
        # leaving 6 inter-ring index-page gaps between consecutive loop1.latent rings.
        if layer in (0, 4, 8, 12, 16, 20, 24):
            row_bytes += PAGE_RECORDS * INDEX_RECORD_BYTES
        starts.append(row_bytes)
        row_bytes += window * LATENT_RECORD_BYTES + 16
    backing = torch.full((7, row_bytes), 0xFF, dtype=torch.uint8, device=device)
    rings = _ring_views(backing, starts, window)
    offsets_tuple = glm54_stack._compute_shared_ring_layer_offsets_u64(rings)
    assert offsets_tuple is not None
    offsets = torch.tensor(offsets_tuple, device=device)

    # The first and last requests start outside the slab. The penultimate request extends past its end.
    q_start = torch.tensor([-1, 0, 4, 7, 9, 10, 11, 12, 13, 13, 17, 18], dtype=torch.int32, device=device)
    slots = torch.tensor([4, 1, 2, 3, 0, -1, 6, 4, 4, 5, 3], device=device)
    emitted = torch.tensor([1, 2, 4, 0, 1, 1, 1, -1, 4, 4, 1], dtype=torch.int32, device=device)
    capacity = torch.tensor([6], device=device)
    positions = torch.tensor([7, 8, 9, 10, 15, -1, 17, 18, 19, 20, 21, 22, 23, 24, 25], device=device)
    tokens = positions.numel()
    records = torch.arange(layers * tokens * LATENT_RECORD_BYTES, dtype=torch.int32, device=device)
    records = records.remainder(251).to(torch.uint8).view(layers, tokens, LATENT_RECORD_BYTES)
    metadata = (positions, q_start, slots, emitted, capacity)

    # Whole-row equality covers every gap, trailing guard, inactive slot and rejected column.
    expected = torch.full_like(backing, 0xFF)
    for ring, src in zip(_ring_views(expected, starts, window), records, strict=True):
        ring[1, 7], ring[1, 0] = src[0], src[1]
        ring[2, 7], ring[2, 1] = src[4], src[6]
        ring[5, :2] = src[13:15]

    if device.type == "cpu":
        kernel = InterpretedFunction(glm54_stack._commit_spec_swa_ring_batched_kernel.fn)
        kernel[(layers, slots.numel(), width)](
            records.view(torch.int64), rings[0].view(torch.int64), offsets, *metadata,
            tokens, window, row_bytes // 8, glm54_stack._RECORD_U64, glm54_stack._BLOCK_U64,
        )
    else:
        reference = backing.clone()
        for ring, src in zip(_ring_views(reference, starts, window), records, strict=True):
            glm54_stack._commit_spec_swa_ring_op(src, ring, *metadata, width, window)
        assert torch.equal(reference, expected)

        def commit():
            glm54_stack._commit_spec_swa_ring_batched_op(
                records, rings, offsets, offsets_tuple, *metadata, width, window
            )

        commit()
        assert torch.equal(backing, reference)
        assert_cuda_graph_zero_alloc_replay(commit, reset=lambda: backing.fill_(0xFF))
    assert torch.equal(backing, expected)


def test_glm54_swa_ring_spec_commit_batched_interpreter():
    _check_batched_spec_commit(torch.device("cpu"))


def test_glm54_swa_ring_spec_commit_batched_cuda_parity_and_graph_replay():
    _check_batched_spec_commit(_require_cuda())


def test_glm54_spec_ring_batched_opcheck_and_torch_compile_cuda():
    device = _require_cuda()
    layers, window, width, seqs = 4, 8, 4, 2
    starts = []
    row_bytes = 16
    for layer in range(layers):
        if layer in (0, 2):
            row_bytes += PAGE_RECORDS * INDEX_RECORD_BYTES
        starts.append(row_bytes)
        row_bytes += window * LATENT_RECORD_BYTES + 32

    backing = torch.full((4, row_bytes), 0xEE, dtype=torch.uint8, device=device)
    rings = _ring_views(backing, starts, window)
    stack = _ring_stack(rings)
    stack.verification_width = width
    assert stack._spec_ring_layer_offsets_u64 is not None

    metadata = glm54_stack.DecoderMetadata.allocate(seqs * width, seqs, 1, device)
    metadata.indexed.positions.copy_(torch.tensor([6, 7, 8, 9, 14, 15, 16, 17], dtype=torch.int64, device=device))
    metadata.indexed.query_start_loc.copy_(torch.tensor([0, 4, 8], dtype=torch.int32, device=device))
    metadata.indexed.state_slots.copy_(torch.tensor([1, 2], dtype=torch.int64, device=device))
    emitted = torch.tensor([3, 2], dtype=torch.int64, device=device)
    emitted_i32 = emitted.to(torch.int32)
    records = torch.arange(layers * seqs * width * LATENT_RECORD_BYTES, dtype=torch.int32, device=device)
    records = records.remainder(241).to(torch.uint8).view(layers, seqs * width, LATENT_RECORD_BYTES)

    # 1. torch.library.opcheck validates schema, fake tensor, autograd, and AOT dispatch.
    # opcheck's deepcopy_tensors clones each list leaf into independent storage, so pass one
    # ring layer here and verify multi-layer aliased state_pool views via torch.compile below.
    torch.library.opcheck(
        torch.ops.flare.glm54_commit_spec_swa_ring_batched.default,
        (
            records[:1],
            rings[:1],
            stack._spec_ring_layer_offsets_u64[:1],
            stack._spec_ring_offsets_host[:1],
            metadata.indexed.positions,
            metadata.indexed.query_start_loc,
            metadata.indexed.state_slots,
            emitted_i32,
            stack.memory_capacity,
            width,
            window,
        ),
        test_utils=("test_schema", "test_autograd_registration", "test_faketensor", "test_aot_dispatch_static"),
    )

    def make_expected(layer_starts):
        out = torch.full_like(backing, 0xEE)
        for ring, src in zip(_ring_views(out, layer_starts, window), records, strict=True):
            for col in range(3):
                ring[1, (6 + col) % window] = src[col]
            for col in range(2):
                ring[2, (14 + col) % window] = src[4 + col]
        return out

    expected = make_expected(starts)

    # 2. Real aot_eager and Inductor torch.compile(fullgraph=True) in-place parity on aliased rings.
    for backend in ("aot_eager", "inductor"):
        backing.fill_(0xEE)
        torch._dynamo.reset()
        compiled = torch.compile(
            lambda x: stack.commit_swa_records(x, emitted, metadata),
            backend=backend,
            fullgraph=True,
        )
        compiled(records)
        torch.cuda.synchronize(device)
        assert torch.equal(backing, expected), f"compiled backend={backend} mismatch"

    # 3. Legacy tuple input plus guard invalidation across shifted views, independent storage,
    # and rebind_pages() WITHOUT resetting Dynamo (in-place as_strided_() is tested via fresh
    # compiles immediately below).
    backing.fill_(0xEE)
    compiled(tuple(records))
    torch.cuda.synchronize(device)
    assert torch.equal(backing, expected)

    shifted_offset = starts[1] + 16
    shifted_view = _ring_views(backing, [shifted_offset], window)[0]
    expected_shifted = make_expected([starts[0], shifted_offset, starts[2], starts[3]])

    stack.state.layers[2].loop.cache = shifted_view
    backing.fill_(0xEE)
    compiled(records)
    torch.cuda.synchronize(device)
    assert torch.equal(backing, expected_shifted)

    # Independent storage replacement on the same compiled callable must write to the clone, not backing.
    cloned_ring = torch.full((4, window, LATENT_RECORD_BYTES), 0xEE, dtype=torch.uint8, device=device)
    expected_clone = cloned_ring.clone()
    for col in range(3):
        expected_clone[1, (6 + col) % window] = records[1, col]
    for col in range(2):
        expected_clone[2, (14 + col) % window] = records[1, 4 + col]
    expected_without_l1 = torch.full_like(backing, 0xEE)
    for idx, s in ((0, starts[0]), (2, starts[2]), (3, starts[3])):
        ring = _ring_views(expected_without_l1, [s], window)[0]
        for col in range(3):
            ring[1, (6 + col) % window] = records[idx, col]
        for col in range(2):
            ring[2, (14 + col) % window] = records[idx, 4 + col]

    stack.state.layers[2].loop.cache = cloned_ring
    backing.fill_(0xEE)
    compiled(records)
    torch.cuda.synchronize(device)
    assert torch.equal(cloned_ring, expected_clone)
    assert torch.equal(backing, expected_without_l1)

    # Restoring the shifted shared view and calling rebind_pages() returns the same callable to batched parity.
    stack.state.layers[2].loop.cache = shifted_view
    stack.rebind_pages()
    assert stack._spec_ring_layer_offsets_u64 is not None
    backing.fill_(0xEE)
    compiled(records)
    torch.cuda.synchronize(device)
    assert torch.equal(backing, expected_shifted)

    # In-place as_strided_() preserves Python tensor identity (`ring is bound`): recompiling after
    # an in-place view mutation must fail closed at the custom op boundary instead of writing to the
    # stale bound offset, while eager falls back cleanly to per-layer commits.
    mutated_offset = shifted_offset + 16
    shifted_view.as_strided_(shifted_view.shape, shifted_view.stride(), mutated_offset)
    for backend in ("aot_eager", "inductor"):
        backing.fill_(0xEE)
        torch._dynamo.reset()
        with torch._inductor.config.patch(fx_graph_cache=False):
            compiled_mutated = torch.compile(
                lambda x: stack.commit_swa_records(x, emitted, metadata),
                backend=backend,
                fullgraph=True,
            )
            with pytest.raises(ValueError, match="bound ring layout"):
                compiled_mutated(records)
        torch.cuda.synchronize(device)
        assert torch.all(backing == 0xEE)
    expected_mutated = make_expected([starts[0], mutated_offset, starts[2], starts[3]])
    stack.commit_swa_records(records, emitted, metadata)
    torch.cuda.synchronize(device)
    assert torch.equal(backing, expected_mutated)


def test_glm54_warmup_and_cycle1_ring_staged_commit_cuda():
    device = _require_cuda()
    layers, window, seqs, width = 4, 8, 2, 4
    tokens = seqs * width

    # Exercise _warmup_ring_swa_staging including both speculative commit kernels live on CUDA.
    glm54_stack._warmup_ring_swa_staging(device, window_size=window, include_spec_commit=True)

    starts = []
    row_bytes = 16
    for layer in range(layers):
        if layer in (0, 2):
            row_bytes += PAGE_RECORDS * INDEX_RECORD_BYTES
        starts.append(row_bytes)
        row_bytes += window * LATENT_RECORD_BYTES + 16

    backing = torch.full((4, row_bytes), 0xCC, dtype=torch.uint8, device=device)
    rings = _ring_views(backing, starts, window)
    # Seed distinct prior history in slot 1 (positions 0..3) so _stage_swa_prior_op can be checked.
    for layer_idx, ring in enumerate(rings):
        for p in range(4):
            ring[1, p] = (layer_idx * 17 + p + 1) % 251

    backing_initial = backing.clone()
    stack = _ring_stack(rings)
    stack._functional = True
    stack.sequences = seqs
    stack.tokens = tokens
    stack.verification_width = width
    stack._extra_page_size = PAGE_RECORDS
    stack._chunk_swa_blocks = (seqs * window + tokens + PAGE_RECORDS - 1) // PAGE_RECORDS

    emitted = torch.tensor([3, 2], dtype=torch.int64, device=device)
    metadata = glm54_stack.DecoderMetadata.allocate(tokens, seqs, 1, device)
    metadata.indexed.positions.copy_(torch.tensor([4, 5, 6, 7, 0, 1, 2, 3], dtype=torch.int64, device=device))
    metadata.indexed.requests.copy_(torch.tensor([0, 0, 0, 0, 1, 1, 1, 1], dtype=torch.int32, device=device))
    metadata.indexed.query_start_loc.copy_(torch.tensor([0, 4, 8], dtype=torch.int32, device=device))
    metadata.indexed.state_slots.copy_(torch.tensor([1, 2], dtype=torch.int64, device=device))

    written_records = torch.arange(layers * tokens * LATENT_RECORD_BYTES, dtype=torch.int32, device=device)
    written_records = written_records.remainder(239).to(torch.uint8).view(layers, tokens, LATENT_RECORD_BYTES)
    staged_prior_checks: list[bool] = []

    def make_stub_layer(layer_idx: int, *, verify_prior: bool):
        def _layer(
            hidden,
            indexed,
            *,
            prev_topk_indices,
            prev_selected_lengths,
            swa_selected_indices,
            swa_selected_lengths,
            extra_cache,
            extra_slots,
            num_valid_tokens,
            token_scale,
            linear_latent_cache=None,
        ):
            assert linear_latent_cache is None
            flat = extra_cache.view(-1, LATENT_RECORD_BYTES)
            if verify_prior:
                # Seq 0 started at pos=4, so prior 4 records must be staged at flat[0..3].
                prior_ok = all(
                    torch.equal(
                        flat[p],
                        torch.full((LATENT_RECORD_BYTES,), (layer_idx * 17 + p + 1) % 251, dtype=torch.uint8, device=device),
                    )
                    for p in range(4)
                )
                staged_prior_checks.append(prior_ok)
            flat[extra_slots] = written_records[layer_idx]
            return hidden + 1, None, None

        return _layer

    stack.cycle1_layers = tuple(make_stub_layer(i, verify_prior=True) for i in range(layers))
    dummy_topk = [(torch.zeros((tokens, 1), dtype=torch.int32, device=device), torch.zeros((tokens,), dtype=torch.int32, device=device)) for _ in range(layers)]
    hidden_in = torch.zeros((tokens, 8), dtype=torch.bfloat16, device=device)
    num_valid = torch.tensor([tokens], dtype=torch.int32, device=device)

    hidden_out, recorded_slab = stack._run_cycle1_ring_staged(
        hidden_in,
        metadata.indexed,
        dummy_topk,
        num_valid_tokens=num_valid,
        token_scale=None,
    )
    torch.cuda.synchronize(device)
    assert all(staged_prior_checks) and len(staged_prior_checks) == layers
    # Staging with record_swa=True must not mutate rings before commit_swa_records().
    assert torch.equal(backing, backing_initial)
    assert torch.equal(hidden_out, torch.full_like(hidden_in, layers))
    assert isinstance(recorded_slab, torch.Tensor)
    assert recorded_slab.shape == (layers, tokens, LATENT_RECORD_BYTES)
    assert recorded_slab.dtype == torch.uint8 and recorded_slab.is_contiguous()
    assert torch.equal(recorded_slab, written_records)

    expected = backing_initial.clone()
    for ring, src in zip(_ring_views(expected, starts, window), written_records, strict=True):
        for col in range(3):
            ring[1, (4 + col) % window] = src[col]
        for col in range(2):
            ring[2, col % window] = src[4 + col]

    stack.commit_swa_records(recorded_slab, emitted, metadata)
    torch.cuda.synchronize(device)
    assert torch.equal(backing, expected)

    # Also verify _run_cycle1_ring_staged + commit_swa_records under Inductor torch.compile(fullgraph=True).
    backing.copy_(backing_initial)
    stack.cycle1_layers = tuple(make_stub_layer(i, verify_prior=False) for i in range(layers))
    torch._dynamo.reset()

    def stage_and_commit(h):
        h_out, slab = stack._run_cycle1_ring_staged(
            h,
            metadata.indexed,
            dummy_topk,
            num_valid_tokens=num_valid,
            token_scale=None,
        )
        stack.commit_swa_records(slab, emitted, metadata)
        return h_out

    compiled = torch.compile(stage_and_commit, backend="inductor", fullgraph=True)
    h_compiled = compiled(hidden_in)
    torch.cuda.synchronize(device)
    assert torch.equal(h_compiled, torch.full_like(hidden_in, layers))
    assert torch.equal(backing, expected)
