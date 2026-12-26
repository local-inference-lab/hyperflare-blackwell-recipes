# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CUDA byte parity, peer visibility and graph replay for interleaved history."""

import os

import pytest
import torch
import triton

from hyperflare_recipes.components import interleaved_history as ih
from tests.components._triton_test_support import assert_cuda_graph_zero_alloc_replay, traced_mutated_tensors
from tests.components.test_interleaved_history import (
    _check_streaming_loads,
    _prepare,
    _simulate_transfer,
    operands,
)

pytestmark = pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1",
    reason="requires an explicitly assigned CUDA device",
)


@pytest.mark.parametrize("world", [2, 4, 8, 16])
@pytest.mark.parametrize("dtype", [torch.uint8, torch.float8_e4m3fn])
@pytest.mark.parametrize("count", [-(2**32), 0, 1, 63, 64, 65, 2**32])
def test_cuda_interleaves_bytes_and_preserves_inactive_rows(world, dtype, count):
    compiled = _simulate_transfer(world, dtype, "cuda", count, width=576)
    if torch.cuda.get_device_capability() == (12, 0):
        for kernel, binary in compiled:
            assert binary.n_spills == 0, kernel.__name__
            _check_streaming_loads(kernel, binary)


@torch.library.custom_op("flare_test::history_barrier", mutates_args=("ready",))
def _barrier(signal: torch.Tensor, ready: torch.Tensor) -> None:
    """Model the collective dependency with an already completed signal row."""


@_barrier.register_fake
def _fake_barrier(signal, ready):
    pass


@pytest.mark.parametrize("world", [2, 4, 8, 16])
@pytest.mark.parametrize("dtype", [torch.uint8, torch.float8_e4m3fn])
@pytest.mark.parametrize("functional", [False, True], ids=["bound", "functional"])
@torch.no_grad()
def test_inductor_writes_published_stage_and_output_in_place(monkeypatch, world, dtype, functional):
    from torch._inductor import config
    from torch._inductor.fx_passes import post_grad

    history = _prepare(operands(world, dtype, "cuda"))
    history.publish = lambda signal: _barrier(signal, history.ready)
    history.consume = lambda signal: _barrier(signal, history.completed)
    history.cache.view(torch.uint8)[0].fill_(19)
    history.cache.view(torch.uint8)[1].fill_(253)
    history.table[0] = 1
    history.end.fill_(history.maximum)
    peers = [torch.full_like(history.stage, i) for i in range(1, world)]
    # The gather reads rank zero through its original address, not a graph tensor edge.
    addresses = [history.stage.data_ptr(), *(peer.data_ptr() for peer in peers)]
    history.addresses.copy_(torch.tensor(addresses, device="cuda"))
    args = (history.table, history.end) if functional else ()
    if functional:
        history.functional()

    def reset():
        history.stage.fill_(201)
        if not functional:
            history.output.view(torch.uint8).fill_(173)
        history.packed.fill_(1)
        history.copied.fill_(1)

    def run(*metadata):
        return history(*metadata)

    reset()
    eager = run(*args).view(torch.uint8)
    eager_output = eager if functional else eager.clone()
    eager_stage = history.stage.clone()
    assert torch.equal(eager_stage, history.cache.view(torch.uint8).flip(0).reshape_as(eager_stage))
    assert torch.equal(eager_output, torch.stack([eager_stage, *peers], dim=1).reshape_as(eager_output))
    writes = traced_mutated_tensors(lambda: run(*args))
    first = {"Stage", "Signal"} if world == 2 else {"Stage", "Output", "Signal"}
    assert writes == [first, *([{"Output", "Signal"}] * (2 if world >= 8 else 1))]

    # Observe Inductor's final clone decisions, not just the post-copy-back values.
    clones = []
    guard = torch.ops.flare.interleaved_history_guard_storage.default
    guards = []
    decompose = post_grad.decompose_triton_kernel_wrapper_functional

    def record_clones(graph):
        for node in graph.nodes:
            if node.target == torch.ops.higher_order.triton_kernel_wrapper_functional:
                clones.append(set(node.kwargs["tensors_to_clone"]))
            if node.target is guard or (node.target is torch.ops.higher_order.with_effects and node.args[1] is guard):
                guards.append(node)
        return decompose(graph)

    reset()
    torch._dynamo.reset_code(run.__code__)
    with monkeypatch.context() as patch, config.patch(force_disable_caches=True):
        patch.setattr(post_grad, "decompose_triton_kernel_wrapper_functional", record_clones)
        compiled = torch.compile(run, backend="inductor", fullgraph=True, dynamic=False)
        result = compiled(*args)
    assert len(guards) == int(functional)
    assert len(clones) == len(writes)
    assert all(names.isdisjoint({"Cache", "Stage", "Output", "Signal"}) for names in clones), clones
    assert history.stage.data_ptr() == addresses[0]
    assert result.dtype == dtype
    if functional:
        assert result.data_ptr() != eager.data_ptr()
    else:
        assert result.data_ptr() == history.output.data_ptr()
    assert torch.equal(history.stage, eager_stage) and torch.equal(result.view(torch.uint8), eager_output)
    assert not history.packed.count_nonzero() and not history.copied.count_nonzero()

    # Retain and poison the graph's own output, not the earlier functional result.
    replay = [history.stage]

    def capture():
        replay.append(compiled(*args).view(torch.uint8))

    def reset_replay():
        reset()
        if functional:
            replay[1].fill_(173)

    assert_cuda_graph_zero_alloc_replay(capture, replay, reset=reset_replay, check_determinism=True)
    assert torch.equal(history.stage, eager_stage) and torch.equal(replay[1], eager_output)
    assert not history.packed.count_nonzero() and not history.copied.count_nonzero()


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
