# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Admission of repeated demands into the persistent pool."""

from contextlib import contextmanager
import os

import pytest
import torch

if os.environ.get("FLARE_RUN_CUDA_TESTS") != "1":
    pytest.skip("set FLARE_RUN_CUDA_TESTS=1 to run CUDA offload tests", allow_module_level=True)

from tests.components import test_tiered_moe_offload_cuda as harness

kernel_cache_dir = harness.kernel_cache_dir
kernel_mod = harness.kernel_mod


@contextmanager
def _running(worker, control):
    worker.start()
    thread = worker._thread
    try:
        yield
    finally:
        try:
            worker.wait_idle()
        finally:
            worker.stop()
            assert not thread.is_alive()
            control.close()


@pytest.mark.parametrize("mode", [1, 2], ids=["direct", "grouped"])
@pytest.mark.parametrize("decayed", [False, True])
def test_varrate_admission(kernel_mod, mode, decayed):
    """An evicted resident retains its integer score but has no demand history."""
    device = torch.device("cuda:0")
    stream = torch.cuda.Stream(device=device)
    experts, capacity = 64, 16
    sizes = [12288, 24576]
    gen = torch.Generator().manual_seed(872)
    disk = [torch.randint(256, (sizes[e % 2],), generator=gen, dtype=torch.uint8) for e in range(experts)]
    control, pool, status, layers, priority, vo, ro, state, canon, active = harness._alloc_varrate_harness(
        device=device, L=1, E=experts, num_rates=2, s_active=capacity,
        device_pool_bytes=capacity * max(sizes) + 4 * sum(sizes),
    )
    state[12] = torch.zeros((8, experts), device=device, dtype=torch.int32)
    rates = torch.arange(experts, device=device, dtype=torch.int32) % 2
    lengths = torch.tensor(sizes, device=device, dtype=torch.int64)
    w13 = torch.empty(2 * experts, device=device, dtype=torch.int64)
    w2 = torch.empty(experts, device=device, dtype=torch.int64)
    worker = harness._VarRateHostTransferWorker(
        control=control, device_pool=pool, device_completions=state[1], disk_extents=disk,
        host_pool_bytes=sum(t.numel() for t in disk),
    )

    def demand(expert, rows, keep):
        ids = torch.full((rows, 1), expert, device=device, dtype=torch.int32)
        weights = torch.ones_like(ids, dtype=torch.float32)
        out, scores = torch.empty_like(ids), torch.empty_like(weights)
        kernel_mod.tiered_moe_demand_and_remap(
            *state, ids, weights, None, out, scores, *active[:5], 0, experts, capacity, -1, -1,
            *canon, active[5], 0, 0, 0, None, vo, ro, rates, lengths, 2, mode,
            decayed_admission=decayed,
        )
        kernel_mod.tiered_moe_wait_and_bind_p8(
            *state[:7], *state[9:11], state[13], state[16], state[18], state[20],
            *active[:5], vo, rates, lengths, w13, w2, 0, experts, *canon, active[5],
        )
        stream.synchronize()
        assert torch.equal(out, ids) and torch.equal(scores, weights)
        assert active[0].item() == 1 and active[1][0].item() == expert
        slot = active[2][0].item()
        assert slot >= 0 and (slot < state[2][5].item()) == keep
        assert state[3][expert].item() == (slot if keep else -1)
        assert state[5][expert].item() == -1
        start = 4 * w13[2 * expert].item()
        assert start == vo[slot].item()
        assert torch.equal(pool[start : start + disk[expert].numel()].cpu(), disk[expert])

    with _running(worker, control):
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            kernel_mod.tiered_moe_init_varrate(
                *state[:3], layers, priority, rates, lengths, vo, ro, *state[3:], status,
                1, experts, 2, experts, experts, capacity, capacity, *canon,
            )
            stream.synchronize()
            assert status.item() == 0
            resident = state[3] >= 0
            target = experts - 1
            assert not resident[target].item()
            # The short and wide paths share one history, including duplicate routes.
            for visit, rows in enumerate((1, 8, 9, 16), 1):
                demand(target, rows, visit >= (4 if decayed else 2))
                assert state[12][4, target].item() == visit
            victim = (resident & (state[3] < 0)).nonzero().item()
            assert state[12][0, victim].item() == 2
            assert state[12][6, victim].item() == 1
            demand(victim, 1, not decayed)
            assert state[12][6].sum().item() == (1 if decayed else 2)


@pytest.mark.parametrize("decayed", [False, True])
def test_fixed_rate_exclusive_admission(kernel_mod, decayed):
    """Fixed-rate promotion exchanges a resident for a RAM expert only on admission."""
    device = torch.device("cuda:0")
    stream = torch.cuda.Stream(device=device)
    experts, slab, capacity = 64, 4096, 16
    disk = torch.randint(256, (experts, slab), generator=torch.Generator().manual_seed(873), dtype=torch.uint8)
    control, pool, status, layers, priority, state, active = harness._alloc_harness(
        device=device, L=1, E=experts, slab_bytes=slab, vram_slots=32, s_active=capacity,
    )
    state[12] = torch.zeros((8, experts), device=device, dtype=torch.int32)
    worker = harness._HostTransferWorker(
        control=control, device_pool=pool, device_completions=state[1], disk_slabs=disk,
        host_pool_bytes=16 * slab, ring_capacity=64, completion_slots=256, use_device_completions=True,
    )
    with _running(worker, control):
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            kernel_mod.tiered_moe_init(
                *state[:3], layers, priority, *state[3:], status, 1, experts, slab, experts, experts, capacity, capacity,
            )
            stream.synchronize()
            assert status.item() == 0
            target = (state[4] >= 0).nonzero()[0].item()
            assert state[3][target].item() == -1
            ids = torch.full((1, 1), target, device=device, dtype=torch.int32)
            weights = torch.ones_like(ids, dtype=torch.float32)
            args = (
                ids, weights, None, torch.empty_like(ids), torch.empty_like(weights),
                *active, 0, experts, capacity, -1, -1,
            )
            with pytest.raises(RuntimeError, match="decayed admission requires"):
                kernel_mod.tiered_moe_demand_and_wait(
                    *state[:12], state[12][0], *state[13:], *args, decayed_admission=True,
                )
            for visit in range(1, 5):
                kernel_mod.tiered_moe_demand_and_wait(*state, *args, decayed_admission=decayed)
                stream.synchronize()
                keep = not decayed or visit == 4
                assert active[0].item() == 1 and active[1][0].item() == target
                slot = active[2][0].item()
                assert slot >= 0 and (slot < state[2][5].item()) == keep
                assert torch.equal(pool[slot].cpu(), disk[target])
                assert state[3][target].item() == (slot if keep else -1)
                assert (state[4][target].item() < 0) == keep
                assert state[12][4, target].item() == visit
                assert state[12][6].sum().item() == int(keep)
