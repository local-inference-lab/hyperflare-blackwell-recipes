# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0
"""Direct demand, completed-slot reuse and refill on the transfer queue."""

from contextlib import contextmanager

import os

import pytest
import torch

if os.environ.get("FLARE_RUN_CUDA_TESTS") != "1":
    pytest.skip("set FLARE_RUN_CUDA_TESTS=1 to run CUDA offload tests", allow_module_level=True)

from tests.components.test_tiered_moe_admission_cuda import _running, harness

kernel_cache_dir = harness.kernel_cache_dir
kernel_mod = harness.kernel_mod


@contextmanager
def _replay(mod):
    device = torch.device("cuda:0")
    stream = torch.cuda.Stream()
    sizes = [12288, 24576]
    experts, capacity = 64, 16
    gen = torch.Generator().manual_seed(147)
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
    expected = torch.zeros_like(state[1])
    ring = torch.zeros(2 + 2048 + 4 * experts, device=device, dtype=torch.int64)
    worker = harness._VarRateHostTransferWorker(
        control=control, device_pool=pool, device_completions=state[1], disk_extents=disk,
        host_pool_bytes=sum(t.numel() for t in disk),
    )
    ids = torch.full((1, 1), -1, dtype=torch.int32, device=device)
    weights = torch.ones_like(ids, dtype=torch.float32)
    out, scores = torch.empty_like(ids), torch.empty_like(weights)
    full = [*state, *canon, expected]

    def forward(*, fail=False):
        mod.tiered_moe_demand_and_remap(
            *state, ids, weights, None, out, scores, *active[:5], 0, experts, capacity, -1, -1,
            *canon, active[5], 0, 0, 0, expected, vo, ro, rates, lengths, 2, 2, True, refill=ring,
        )
        if fail:
            stream.synchronize()
            worker.wait_idle()
            ticket = active[3][0].item()
            assert ticket >= 0
            state[1][ticket] = -(1 << 63)
        mod.tiered_moe_wait_and_bind_p8(
            *state[:7], *state[9:11], state[13], state[16], state[18], state[20],
            *active[:5], vo, rates, lengths, w13, w2, 0, experts, *canon, active[5],
        )
        mod.tiered_moe_idle_refill(full, active, ring, vo, ro, rates, lengths, 0, experts, 1, 2800, 0)

    def step(expert, *, fail=False):
        start = len(worker.commands_seen)
        ids.fill_(expert)
        if fail:
            forward(fail=True)
        else:
            graph.replay()
        stream.synchronize()
        worker.wait_idle()
        assert active[0].item() == 1 and out.item() == expert
        slot = active[2][0].item()
        if fail:
            assert slot == -1
            assert state[5][expert].item() == -1
            return worker.commands_seen[start:]
        offset = vo[slot].item()
        assert offset == 4 * w13[2 * expert].item()
        assert torch.equal(pool[offset:offset + disk[expert].numel()].cpu(), disk[expert])
        return worker.commands_seen[start:]

    with _running(worker, control):
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            mod.tiered_moe_init_varrate(
                *state[:3], layers, priority, rates, lengths, vo, ro, *state[3:], status,
                1, experts, 2, experts, experts, capacity, capacity, *canon, comp_slot_expected=expected,
            )
            stream.synchronize()
            assert status.item() == 0
            worker.wait_idle()
            forward()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream, capture_error_mode="thread_local"):
                forward()
            assert len(step(63)) == 1
            assert ring[1].item() == 1
            yield step, full, ring


def test_faulted_copy_is_not_published(kernel_mod):
    with _replay(kernel_mod) as (step, state, ring):
        before = ring[1].item()
        assert step(62, fail=True)
        assert ring[1].item() == before
        assert ring[2050:].view(-1, 4)[62, 0].item() == 0
        assert state[3][62].item() == -1


@pytest.mark.parametrize("fault", ["none", "cookie", "pin", "cursor", "rate", "unpack", "owner"])
def test_reuse(kernel_mod, fault):
    with _replay(kernel_mod) as (step, state, ring):
        record = ring[2050:].view(-1, 4)[63]
        slot = record[3].item() & 0xffffffff
        if fault == "cookie":
            record[0] += 1 << 40
        elif fault == "pin":
            record[1] += 1
        elif fault == "cursor":
            state[2][8] += state[2][6]
        elif fault == "rate":
            record[3] ^= 1 << 32
        elif fault == "unpack":
            state[27][slot] = 1
        elif fault == "owner":
            state[13][slot] = -1
        assert len(step(63)) == int(fault != "none")


@pytest.mark.parametrize("block", ["none", "transfer", "pin", "score", "source", "format", "stale"])
def test_refill(kernel_mod, block):
    with _replay(kernel_mod) as (step, state, ring):
        stamp = ring[2].item()
        residents = state[3].clone()
        victims = residents[1::2]
        slots = victims[victims >= 0].long()
        assert slots.numel()
        if block == "pin":
            state[15][slots] = state[2][7] + 1
        elif block == "transfer":
            state[16][slots] = 1
        elif block == "score":
            state[12][1, 1::2] = torch.tensor(10.0).view(torch.int32).item()
        elif block == "source":
            src = state[4][62].item()
            state[4][63] = src
            state[18][src] = 63
        elif block == "format":
            state[26][state[4][63]] = 255
        elif block == "stale":
            ring[2] -= 1
        commands = step(0)
        assert len(commands) == int(block == "none")
        if block == "none":
            assert commands[0][:2] == (harness.OPCODE_HOST_TO_DEV, 63)
            slot = state[5][63].item()
            assert slot in slots.tolist() and state[14][slot].item() == stamp
            assert state[3][residents == slot].item() == -1
            assert not step(63)
        else:
            assert torch.equal(residents, state[3])
