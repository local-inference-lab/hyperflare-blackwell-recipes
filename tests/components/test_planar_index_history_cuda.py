# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CUDA PTX, parity, and CUDAGraph tests for planar_index_history unpack kernels."""

import os

import pytest
import torch

from hyperflare_recipes.components import planar_index_history as pih
from .test_planar_index_history import (
    _history_steps,
    operands,
)

pytestmark = pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1",
    reason="requires an explicitly assigned CUDA device",
)


@pytest.mark.parametrize("world", [2, 4, 8, 16])
@torch.no_grad()
def test_compiled_planar_history_mutates_peer_visible_bytes_in_place(world):
    from torch._inductor.utils import run_and_get_code

    if torch.cuda.get_device_capability() not in ((12, 0), (12, 1)):
        pytest.skip("requires SM120 or SM121")
    with torch.device("cuda"):
        values = operands(world, world)
    cache, table, end, _, stage, addresses, output, _ = values
    generator = torch.Generator(device=cache.device).manual_seed(670)
    cache.random_(0, 256, generator=generator)
    # Rank zero packs into the address read by the unpack kernel. Other owners
    # have already published their pages on the same device.
    peers = [torch.empty_like(stage).random_(0, 256, generator=generator) for _ in range(world - 1)]
    addresses.copy_(torch.tensor([stage.data_ptr(), *(peer.data_ptr() for peer in peers)]))
    end.fill_(output.shape[0] * 64)
    history = pih.PreparedPlanarIndexHistory(*values, runtime=None, session=None, coordinator=None, name="index")
    compiled = torch.compile(history, backend="inductor", fullgraph=True, dynamic=False)
    for page in (1, 2):
        table.fill_(page)
        stage.fill_(201)
        output.fill_(173)
        if page == 1:
            result, codes = run_and_get_code(compiled)
            launches = [line for code in codes for line in code.splitlines() if ".run(" in line]
            assert any("_pack" in line for line in launches) and any("_unpack" in line for line in launches)
            assert not any("clone" in line or "aten.copy_(" in line or "aten.copy_.default(" in line
                           for code in codes for line in code.splitlines() if not line.lstrip().startswith("#"))
        else:
            # A fused copy may have no ATen call. Even one stage clone would
            # allocate at least stage.nbytes, unlike the eight-lane signals.
            before = torch.cuda.memory_stats(cache.device)["allocated_bytes.all.allocated"]
            result = compiled()
            after = torch.cuda.memory_stats(cache.device)["allocated_bytes.all.allocated"]
            assert after - before < stage.nbytes
        assert result is output
        local = cache[2 * page:2 * page + 2].repeat(table.numel(), 1)
        assert torch.equal(stage, local)
        sources = [local, *peers]
        keys = torch.stack([src[:, :8192].reshape(-1, 128) for src in sources], dim=1)
        scales = torch.stack([src[:, 8192:].reshape(-1, 4) for src in sources], dim=1)
        assert torch.equal(output[:, :8192], keys.reshape(-1, 8192))
        assert torch.equal(output[:, 8192:], scales.reshape(-1, 256))

    for kernel, grid, args, options in _history_steps(values):
        if kernel in (pih._unpack, pih._unpack_direct_or_mrd, pih._twohop_hop2_or_unpack, pih._twohop_unpack_tail):
            binary = kernel[grid](*args, **options)
            assert binary.n_spills == 0, kernel.__name__


def _planar_token_slice(buf_pages, token_idx):
    page = token_idx // 64
    slot = token_idx % 64
    keys = buf_pages[page, slot * 32 : (slot + 1) * 32]
    scale = buf_pages[page, 2048 + slot]
    return keys, scale


def test_planar_index_history_unpack_evict_first_ptx_parity_and_cudagraph():
    device = torch.device("cuda", 0)
    torch.manual_seed(670)

    # 1. _unpack (WORLD=2): parity, PTX evict_first, n_spills == 0, CUDAGraph replay.
    pages = 8
    total = pages * 64
    s0 = torch.randint(0, 2**31 - 1, (pages // 2, 2112), dtype=torch.int32, device=device)
    s1 = torch.randint(0, 2**31 - 1, (pages // 2, 2112), dtype=torch.int32, device=device)
    addrs = torch.tensor([s0.data_ptr(), s1.data_ptr()], dtype=torch.int64, device=device)
    end = torch.tensor([total], dtype=torch.int64, device=device)
    ready = torch.zeros((1, 8), dtype=torch.bfloat16, device=device)
    signal = torch.ones((1, 8), dtype=torch.bfloat16, device=device)
    output = torch.full((pages, 2112), -7, dtype=torch.int32, device=device)
    grid = (min(1024, pages * 8),)

    compiled = pih._unpack[grid](
        addrs, end, ready, output, signal,
        WORLD=2, MAXIMUM=total, num_warps=4,
    )
    torch.cuda.synchronize(device)
    assert compiled.n_spills == 0
    assert any("evict_first" in line and "ld.global" in line for line in compiled.asm["ptx"].splitlines())

    for tok in (0, 1, 63, 64, 127, 255, total - 2, total - 1):
        src = s0 if tok % 2 == 0 else s1
        ek, es = _planar_token_slice(src, tok // 2)
        ak, as_ = _planar_token_slice(output, tok)
        assert torch.equal(ak, ek) and torch.equal(as_, es)
    assert torch.all(signal == 0)

    expected_out = output.clone()
    output.fill_(-7)
    signal.fill_(1)
    graph = torch.cuda.CUDAGraph()
    try:
        with torch.cuda.graph(graph):
            pih._unpack[grid](
                addrs, end, ready, output, signal,
                WORLD=2, MAXIMUM=total, num_warps=4,
            )
        output.fill_(-7)
        signal.fill_(1)
        alloc_before = torch.cuda.memory_stats(device)["allocation.all.allocated"]
        graph.replay()
        torch.cuda.synchronize(device)
        alloc_after = torch.cuda.memory_stats(device)["allocation.all.allocated"]
        assert alloc_after == alloc_before
        assert torch.equal(output, expected_out)
        assert torch.all(signal == 0)
    finally:
        graph.reset()

    # 2. _unpack_direct_or_mrd (WORLD=4, fast branch end <= FAST_LIMIT).
    world = 4
    slot_pages = 2
    fast_limit = world * slot_pages * 64
    stage = torch.randint(0, 2**31 - 1, (world * slot_pages, 2112), dtype=torch.int32, device=device)
    rank0 = torch.tensor([0], dtype=torch.int64, device=device)
    end_fast = torch.tensor([fast_limit], dtype=torch.int64, device=device)
    out4 = torch.full((world * slot_pages, 2112), -7, dtype=torch.int32, device=device)
    addrs4 = torch.zeros((world,), dtype=torch.int64, device=device)
    c4 = pih._unpack_direct_or_mrd[(16, 3)](
        stage, addrs4, end_fast, rank0, ready, out4, signal,
        WORLD=world, MAXIMUM=fast_limit, FAST_LIMIT=fast_limit,
        SLOT_PAGES=slot_pages, num_warps=4,
    )
    torch.cuda.synchronize(device)
    assert c4.n_spills == 0
    assert any("evict_first" in line and "ld.global" in line for line in c4.asm["ptx"].splitlines())
    for owner in (1, 2, 3):
        src_slice = stage[owner * slot_pages : (owner + 1) * slot_pages]
        for row in (0, 63, 64, slot_pages * 64 - 1):
            ek, es = _planar_token_slice(src_slice, row)
            ak, as_ = _planar_token_slice(out4, row * world + owner)
            assert torch.equal(ak, ek) and torch.equal(as_, es)

    # 3. _twohop_hop2_or_unpack and _twohop_unpack_tail (WORLD=8, ISLANDS=2).
    world8 = 8
    slot8 = 2
    fast8 = world8 * slot8 * 64
    stage8 = torch.randint(0, 2**31 - 1, (world8 * slot8, 2112), dtype=torch.int32, device=device)
    end8 = torch.tensor([fast8], dtype=torch.int64, device=device)
    peer_dst = [torch.full((world8 * slot8, 2112), -7, dtype=torch.int32, device=device) for _ in range(world8)]
    addrs8 = torch.tensor([t.data_ptr() for t in peer_dst], dtype=torch.int64, device=device)
    out8 = torch.full((world8 * slot8, 2112), -7, dtype=torch.int32, device=device)
    c8_h2 = pih._twohop_hop2_or_unpack[(16, 3)](
        stage8, addrs8, end8, rank0, ready, out8, signal,
        WORLD=world8, ISLANDS=2, MAXIMUM=fast8, FAST_LIMIT=fast8,
        SLOT_PAGES=slot8, num_warps=4,
    )
    c8_tail = pih._twohop_unpack_tail[(16, 3)](
        stage8, end8, rank0, ready, out8, signal,
        WORLD=world8, ISLANDS=2, MAXIMUM=fast8, FAST_LIMIT=fast8,
        SLOT_PAGES=slot8, num_warps=4,
    )
    torch.cuda.synchronize(device)
    assert c8_h2.n_spills == 0 and c8_tail.n_spills == 0
    assert any("evict_first" in line and "ld.global" in line for line in c8_h2.asm["ptx"].splitlines())
    assert any("evict_first" in line and "ld.global" in line for line in c8_tail.asm["ptx"].splitlines())
    for owner in (1, 2, 3, 4, 5, 6, 7):
        src_slice = stage8[owner * slot8 : (owner + 1) * slot8]
        for row in (0, 63, 64, slot8 * 64 - 1):
            ek, es = _planar_token_slice(src_slice, row)
            ak, as_ = _planar_token_slice(out8, row * world8 + owner)
            assert torch.equal(ak, ek) and torch.equal(as_, es)
    for local_peer in (1, 2, 3):
        assert torch.equal(peer_dst[local_peer][4 * slot8 : 5 * slot8], stage8[4 * slot8 : 5 * slot8])


@torch.no_grad()
def test_compiled_functional_planar_history_rejects_overlapping_table_before_triton_write():
    with torch.device("cuda"):
        values = operands(2, 2)
    cache, table, end, _, stage, addresses, output, _ = values
    generator = torch.Generator(device=cache.device).manual_seed(671)
    cache.random_(0, 256, generator=generator)
    peer = torch.empty_like(stage).random_(0, 256, generator=generator)
    addresses.copy_(torch.tensor([stage.data_ptr(), peer.data_ptr()], dtype=torch.int64))
    end.fill_(output.shape[0] * 64)
    table.fill_(1)
    history = pih.PreparedPlanarIndexHistory(
        *values, runtime=None, session=None, coordinator=None, name="index"
    ).functional()
    compiled = torch.compile(
        lambda t, e: history(t, e), backend="inductor", fullgraph=True, dynamic=False
    )
    stage.fill_(201)
    result = compiled(table, end)
    expected_stage = cache[2:4].repeat(table.numel(), 1)
    assert torch.equal(stage, expected_stage)
    assert result.shape == output.shape

    stage.fill_(201)
    snapshot = stage.clone()
    bad_table = stage.view(torch.int32).flatten()[: table.numel()]
    assert bad_table.shape == table.shape and bad_table.stride() == table.stride()
    with torch._dynamo.config.patch(error_on_recompile=True):
        with pytest.raises(ValueError, match="overlap"):
            compiled(bad_table, end)
    torch.cuda.synchronize(cache.device)
    assert torch.equal(stage, snapshot)


@torch.no_grad()
def test_compiled_cuda_validation_rejects_misaligned_and_overlapping_bindings():
    with torch.device("cuda"):
        values = operands(2, 2)
    cache, table, end, rank, stage, addresses, output, signals = values

    def make_validate_fn():
        def validate_fn(c, t, e, r, s, a, o, s0, s1, s2, s3):
            pih.validate_planar_history(c, t, e, r, s, a, o, (s0, s1, s2, s3))
            return o + 0
        return validate_fn

    # 1. Warmed with a 4-byte-aligned CUDA slice (outside Inductor's 16-byte auto-align copy),
    #    static Inductor rejects a subsequent 1-byte-misaligned CUDA slice without recompiling.
    stage_buf = torch.zeros(stage.numel() + 16, dtype=torch.uint8, device="cuda")
    stage_off4 = stage_buf[4 : 4 + stage.numel()].view_as(stage)
    stage_off1 = stage_buf[1 : 1 + stage.numel()].view_as(stage)
    compiled_align = torch.compile(make_validate_fn(), backend="inductor", fullgraph=True, dynamic=False)
    assert compiled_align(cache, table, end, rank, stage_off4, addresses, output, *signals).shape == output.shape
    with torch._dynamo.config.patch(error_on_recompile=True):
        with pytest.raises(ValueError, match="word-aligned"):
            compiled_align(cache, table, end, rank, stage_off1, addresses, output, *signals)

    # 2. In-graph misaligned CUDA slice from a 16-byte-aligned backing buffer is rejected.
    def in_graph_slice(backing_buf, c, t, e, r, a, o, s0, s1, s2, s3):
        bad_stage = backing_buf[1 : 1 + stage.numel()].view_as(stage)
        pih.validate_planar_history(c, t, e, r, bad_stage, a, o, (s0, s1, s2, s3))
        return o + 0

    with pytest.raises(ValueError, match="word-aligned"):
        torch.compile(in_graph_slice, backend="inductor", fullgraph=True, dynamic=False)(
            stage_buf, cache, table, end, rank, addresses, output, *signals
        )

    # 3. Static CUDA Inductor allows disjoint shared-backing pages and rejects stage=output[:stage_pages].
    compiled_overlap = torch.compile(make_validate_fn(), backend="inductor", fullgraph=True, dynamic=False)
    shared = torch.zeros((stage.shape[0] + output.shape[0], pih.PAGE_BYTES), dtype=torch.uint8, device="cuda")
    assert compiled_overlap(
        cache, table, end, rank, shared[: stage.shape[0]], addresses, shared[stage.shape[0] :], *signals
    ).shape == output.shape
    with torch._dynamo.config.patch(error_on_recompile=True):
        with pytest.raises(ValueError, match="overlap"):
            compiled_overlap(cache, table, end, rank, output[: stage.shape[0]], addresses, output, *signals)
