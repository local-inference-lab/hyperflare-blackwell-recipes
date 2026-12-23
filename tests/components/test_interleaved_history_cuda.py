# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CUDA PTX, parity, and CUDAGraph tests for interleaved_history unpack kernels."""

import os

import pytest
import torch
import triton

from hyperflare_recipes.components import interleaved_history as ih

pytestmark = pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1",
    reason="requires an explicitly assigned CUDA device",
)


def test_interleaved_history_unpack_evict_first_ptx_parity_and_cudagraph():
    device = torch.device("cuda", 0)
    torch.manual_seed(669)
    words = 144
    block = triton.next_power_of_2(words)

    # 1. _unpack (WORLD=2): parity, PTX evict_first, n_spills == 0, CUDAGraph replay.
    total = 256
    s0 = torch.randint(0, 2**31 - 1, (total // 2, words), dtype=torch.int32, device=device)
    s1 = torch.randint(0, 2**31 - 1, (total // 2, words), dtype=torch.int32, device=device)
    addrs = torch.tensor([s0.data_ptr(), s1.data_ptr()], dtype=torch.int64, device=device)
    end = torch.tensor([total], dtype=torch.int64, device=device)
    ready = torch.zeros((1, 8), dtype=torch.bfloat16, device=device)
    signal = torch.ones((1, 8), dtype=torch.bfloat16, device=device)
    output = torch.full((total, words), -7, dtype=torch.int32, device=device)
    grid = (min(1024, triton.cdiv(total, 8)),)

    compiled = ih._unpack[grid](
        addrs, end, ready, output, signal,
        WORLD=2, MAXIMUM=total, WORDS=words, BLOCK=block, num_warps=4,
    )
    torch.cuda.synchronize(device)
    assert compiled.n_spills == 0
    assert any("evict_first" in line and "ld.global" in line for line in compiled.asm["ptx"].splitlines())

    expected = torch.empty((total, words), dtype=torch.int32, device=device)
    expected[0::2] = s0
    expected[1::2] = s1
    assert torch.equal(output, expected)
    assert torch.all(signal == 0)

    # Zero-allocation CUDAGraph replay from poisoned output.
    output.fill_(-7)
    signal.fill_(1)
    graph = torch.cuda.CUDAGraph()
    try:
        with torch.cuda.graph(graph):
            ih._unpack[grid](
                addrs, end, ready, output, signal,
                WORLD=2, MAXIMUM=total, WORDS=words, BLOCK=block, num_warps=4,
            )
        output.fill_(-7)
        signal.fill_(1)
        alloc_before = torch.cuda.memory_stats(device)["allocation.all.allocated"]
        graph.replay()
        torch.cuda.synchronize(device)
        alloc_after = torch.cuda.memory_stats(device)["allocation.all.allocated"]
        assert alloc_after == alloc_before
        assert torch.equal(output, expected)
        assert torch.all(signal == 0)
    finally:
        graph.reset()

    # 2. _unpack_direct_or_mrd (WORLD=4, fast branch end <= FAST_LIMIT).
    world = 4
    slot_rows = 32
    fast_limit = world * slot_rows
    stage = torch.randint(0, 2**31 - 1, (world * slot_rows, words), dtype=torch.int32, device=device)
    rank0 = torch.tensor([0], dtype=torch.int64, device=device)
    end_fast = torch.tensor([fast_limit], dtype=torch.int64, device=device)
    out4 = torch.full((fast_limit, words), -7, dtype=torch.int32, device=device)
    addrs4 = torch.zeros((world,), dtype=torch.int64, device=device)
    c4 = ih._unpack_direct_or_mrd[(8, 3)](
        stage, addrs4, end_fast, rank0, ready, out4, signal,
        WORLD=world, MAXIMUM=fast_limit, FAST_LIMIT=fast_limit,
        SLOT_ROWS=slot_rows, WORDS=words, BLOCK=block, num_warps=4,
    )
    torch.cuda.synchronize(device)
    assert c4.n_spills == 0
    assert any("evict_first" in line and "ld.global" in line for line in c4.asm["ptx"].splitlines())
    for owner in (1, 2, 3):
        src_slice = stage[owner * slot_rows : (owner + 1) * slot_rows]
        assert torch.equal(out4[owner::world], src_slice)

    # 3. _twohop_unpack_tail (WORLD=8, ISLANDS=2).
    world8 = 8
    slot8 = 16
    fast8 = world8 * slot8
    stage8 = torch.randint(0, 2**31 - 1, (world8 * slot8, words), dtype=torch.int32, device=device)
    end8 = torch.tensor([fast8], dtype=torch.int64, device=device)
    out8 = torch.full((fast8, words), -7, dtype=torch.int32, device=device)
    c8 = ih._twohop_unpack_tail[(4, 3)](
        stage8, end8, rank0, ready, out8, signal,
        WORLD=world8, ISLANDS=2, MAXIMUM=fast8, FAST_LIMIT=fast8,
        SLOT_ROWS=slot8, WORDS=words, BLOCK=block, num_warps=4,
    )
    torch.cuda.synchronize(device)
    assert c8.n_spills == 0
    assert any("evict_first" in line and "ld.global" in line for line in c8.asm["ptx"].splitlines())
    for d_local in (1, 2, 3):
        owner = 0 ^ 4 ^ d_local
        src_slice = stage8[owner * slot8 : (owner + 1) * slot8]
        assert torch.equal(out8[owner::world8], src_slice)

    # 4. _twohop_hop2_or_unpack (WORLD=8, ISLANDS=2, fast branch end <= FAST_LIMIT).
    peer_dst = [torch.full((world8 * slot8, words), -7, dtype=torch.int32, device=device) for _ in range(world8)]
    addrs8 = torch.tensor([t.data_ptr() for t in peer_dst], dtype=torch.int64, device=device)
    out8_h2 = torch.full((fast8, words), -7, dtype=torch.int32, device=device)
    c8_h2 = ih._twohop_hop2_or_unpack[(4, 3)](
        stage8, addrs8, end8, rank0, ready, out8_h2, signal,
        WORLD=world8, ISLANDS=2, MAXIMUM=fast8, FAST_LIMIT=fast8,
        SLOT_ROWS=slot8, WORDS=words, BLOCK=block, num_warps=4,
    )
    torch.cuda.synchronize(device)
    assert c8_h2.n_spills == 0
    assert any("evict_first" in line and "ld.global" in line for line in c8_h2.asm["ptx"].splitlines())
    # Verify twin (rank 4) and intra-switch local peers (ranks 1, 2, 3) unpacked accurately.
    for owner in (1, 2, 3, 4):
        src_slice = stage8[owner * slot8 : (owner + 1) * slot8]
        assert torch.equal(out8_h2[owner::world8], src_slice)
    for local_peer in (1, 2, 3):
        assert torch.equal(peer_dst[local_peer][4 * slot8 : 5 * slot8], stage8[4 * slot8 : 5 * slot8])

    # 5. end > FAST_LIMIT fallback branches for _unpack_direct_or_mrd (WORLD=4) and _twohop_hop2_or_unpack (WORLD=8).
    over4 = fast_limit + 64
    peer4 = [torch.randint(0, 2**31 - 1, (over4 // world + 1, words), dtype=torch.int32, device=device) for _ in range(world)]
    addrs4_over = torch.tensor([t.data_ptr() for t in peer4], dtype=torch.int64, device=device)
    end4_over = torch.tensor([over4], dtype=torch.int64, device=device)
    out4_over = torch.full((over4, words), -7, dtype=torch.int32, device=device)
    ih._unpack_direct_or_mrd[(8, 3)](
        stage, addrs4_over, end4_over, rank0, ready, out4_over, signal,
        WORLD=world, MAXIMUM=over4, FAST_LIMIT=fast_limit,
        SLOT_ROWS=slot_rows, WORDS=words, BLOCK=block, num_warps=4,
    )
    torch.cuda.synchronize(device)
    for owner in range(world):
        rows_o = (over4 - owner + world - 1) // world
        assert torch.equal(out4_over[owner::world], peer4[owner][:rows_o])

    over8 = fast8 + 64
    peer8 = [torch.randint(0, 2**31 - 1, (over8 // world8 + 1, words), dtype=torch.int32, device=device) for _ in range(world8)]
    addrs8_over = torch.tensor([t.data_ptr() for t in peer8], dtype=torch.int64, device=device)
    end8_over = torch.tensor([over8], dtype=torch.int64, device=device)
    out8_over = torch.full((over8, words), -7, dtype=torch.int32, device=device)
    ih._twohop_hop2_or_unpack[(4, 3)](
        stage8, addrs8_over, end8_over, rank0, ready, out8_over, signal,
        WORLD=world8, ISLANDS=2, MAXIMUM=over8, FAST_LIMIT=fast8,
        SLOT_ROWS=slot8, WORDS=words, BLOCK=block, num_warps=4,
    )
    torch.cuda.synchronize(device)
    for owner in range(world8):
        rows_o = (over8 - owner + world8 - 1) // world8
        assert torch.equal(out8_over[owner::world8], peer8[owner][:rows_o])
