# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CUDA PTX, parity, and CUDAGraph tests for planar_index_history unpack kernels."""

import os

import pytest
import torch

from hyperflare_recipes.components import planar_index_history as pih

pytestmark = pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1",
    reason="requires an explicitly assigned CUDA device",
)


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
