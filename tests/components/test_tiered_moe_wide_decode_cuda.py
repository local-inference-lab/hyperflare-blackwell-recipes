# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0
"""TrellisMX request and binding checks.

A direct pass and resident-first tiled loading must reproduce the same routes,
weights and three projection byte strings for every live expert.
"""

import os

import pytest
import torch

from tests.components.tiered_moe_routes import check_order, check_partition

if os.environ.get("FLARE_RUN_CUDA_TESTS") != "1":
    pytest.skip("set FLARE_RUN_CUDA_TESTS=1 to run CUDA offload tests", allow_module_level=True)

from tests.components import test_tiered_moe_offload_cuda as harness

kernel_cache_dir = harness.kernel_cache_dir
kernel_mod = harness.kernel_mod

_EXPERTS = 384
_CAP = 128
_RATES = (12288, 24576)
_WAVE = 32
_RESIDENT_PAIRS = 100


def _routes(rows, repeat):
    # The permutation crosses warp and expert bitset boundaries, including expert 383.
    ids = (383 - 37 * torch.arange(rows * 6, dtype=torch.int32)) % _EXPERTS
    if repeat:
        ids[1:3] = torch.tensor([0, 1])
        for i in (31, 32, 63, 64, 95):
            if i < ids.numel():
                ids[i] = ids[i % 3]
        ids[5] = -1
        ids[7] = _EXPERTS
    return ids.view(rows, 6)


def _exercise(mod, disk, pool_bytes, *, tiled, repeat, mode=1, device_completions=True, trace=None, disjoint=False):
    device = torch.device("cuda:0")
    stream = torch.cuda.Stream(device=device)
    stream.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(stream):
        control, pool, status, layers, priority, vo, ro, state, canon, active = harness._alloc_varrate_harness(
            device=device, L=1, E=_EXPERTS, num_rates=2, device_pool_bytes=pool_bytes, s_active=_CAP,
        )
        rates = torch.arange(_EXPERTS, dtype=torch.int32, device=device) % 2
        sizes = torch.tensor(_RATES, dtype=torch.int64, device=device)
        w13 = torch.zeros(2 * _EXPERTS, dtype=torch.int64, device=device)
        w2 = torch.zeros(_EXPERTS, dtype=torch.int64, device=device)
        offsets = (vo, ro, rates, sizes)
        bases = (w13, w2)
        cold = torch.zeros(_EXPERTS, dtype=torch.int32, device=device)
        count = torch.zeros(1, dtype=torch.int32, device=device)
        flag = torch.zeros_like(count)
        slots = torch.full((2 * _WAVE,), -1, dtype=torch.int32, device=device)
        wave = (slots, slots.clone(), slots.long().zero_(), slots.clone())
        commands = torch.zeros_like(slots, dtype=torch.uint8)

    def snapshot(out, scores):
        stream.synchronize()
        actual = out.cpu()
        gate_up, down = w13.tolist(), w2.tolist()
        data = pool.cpu()
        slabs = {}
        for e in set(actual.flatten().tolist()) - {-1}:
            assert 0 <= e < _EXPERTS
            length = disk[e].numel()
            gate, up = gate_up[2 * e : 2 * e + 2]
            assert 0 <= gate * 4 <= data.numel() - length
            assert up == gate + length // 12 and down[e] == gate + length // 6
            slabs[e] = data[gate * 4 : gate * 4 + length]
        return actual, scores.cpu(), slabs

    host_bytes = sum(x.numel() for x in disk) - (_RESIDENT_PAIRS * sum(_RATES) if disjoint else 0)
    worker = harness._VarRateHostTransferWorker(
        control=control, device_pool=pool, device_completions=state[1], disk_extents=disk,
        host_pool_bytes=host_bytes, use_device_completions=device_completions,
    )
    worker.start()
    results = []
    try:
        with torch.cuda.stream(stream):
            mod.tiered_moe_init_varrate(
                *state[:3], layers, priority, rates, sizes, vo, ro, *state[3:], status,
                1, _EXPERTS, 2, _EXPERTS, _EXPERTS, _CAP, _CAP, *canon,
            )
            stream.synchronize()
            if pool_bytes < _CAP * max(_RATES):
                assert status.item() == 1 and state[2][0].item() == 0
                assert not worker.commands_seen
                return []
            assert status.item() == 0
            worker.wait_idle()
            if disjoint:
                assert torch.all((state[3] >= 0) ^ (state[4] >= 0)).item()
                assert state[2][4:6].tolist() == [_EXPERTS - 2 * _RESIDENT_PAIRS, 2 * _RESIDENT_PAIRS]
            steps = [(8, 8), (9, 8 if repeat else 9), (16, 16), (8, 5 if repeat else 8), (9, 0)]
            if trace is not None and repeat:
                steps.insert(0, (1, 1))
                if not disjoint:
                    # A resident hit can still have a RAM copy awaiting retirement.
                    # Reuse a completed startup slot, first with a too-new cookie,
                    # then with its matching cookie. No work is in flight here.
                    expert = torch.nonzero((state[3] >= 0) & (state[4] >= 0))[0].item()
                    ram = state[4][expert].item()
                    mapped_offset = 256 + worker.ring_capacity * 64
                    completions = state[1] if device_completions else control.host_view[mapped_offset:].view(torch.int64)
                    slot = completions.argmax().item()
                    cookie = completions[slot].item()
                    assert cookie > 0
                    state[4][expert] = state[18][ram] = -1
                    state[9][expert], state[10][expert] = ram, slot
                    state[20][ram] = slot
                    canon[1][ram] = canon[3][expert] = 1
                    steps[:1] = [(1, 1)] * 3
            for step, (rows, valid) in enumerate(steps):
                start = len(worker.commands_seen)
                ids = _routes(rows, repeat and rows > 1)
                if rows == 1:
                    if disjoint:
                        ids.fill_(torch.nonzero(state[3] >= 0)[0].item())
                    else:
                        ids.fill_(expert)
                        state[11][expert] = state[21][ram] = cookie + int(step == 0)
                weights = torch.arange(1, ids.numel() + 1, dtype=torch.float32).view_as(ids) / 128
                routes = (ids.to(device), weights.to(device), torch.tensor([valid], dtype=torch.int32, device=device))
                out, scores = torch.empty_like(routes[0]), torch.empty_like(routes[1])
                w13.fill_(-1)
                w2.fill_(-1)
                parts = []
                if tiled:
                    mod.tiered_moe_trellis_tiled_plan(
                        *state, *routes, out, scores, cold, count, *wave, *offsets, *bases,
                        0, _EXPERTS, _WAVE, *canon, commands, 1,
                    )
                    parts.append(snapshot(out, scores))
                    for i in range((rows * 6 + _WAVE - 1) // _WAVE):
                        mod.tiered_moe_trellis_tiled_wave_prepare(
                            *state[:7], *state[13:22], *routes, out, scores, flag, *active[:3],
                            cold, count, *wave, *offsets, *bases, 0, _EXPERTS, i, _WAVE,
                            *canon[:3], *canon[4:6], commands, None, None, 1, 32, 0,
                        )
                        parts.append(snapshot(out, scores))
                else:
                    mod.tiered_moe_demand_and_remap(
                        *state, *routes, out, scores, *active[:5], 0, _EXPERTS, _CAP, -1, 0,
                        *canon, active[5], 0, 0, 0, None, *offsets, 2, mode,
                    )
                    mod.tiered_moe_wait_and_bind_p8(
                        *state[:7], *state[9:11], state[13], state[16], state[18], state[20],
                        *active[:5], vo, rates, sizes, *bases, 0, _EXPERTS, *canon, active[5],
                    )
                    parts.append(snapshot(out, scores))
                    check_order(ids, valid, _EXPERTS, active[0].item(), active[1].tolist())
                worker.wait_idle()
                if rows == 1:
                    assert len(worker.commands_seen) == start
                    if not disjoint:
                        assert state[9][expert].item() == (ram if step == 0 else -1)
                        assert state[4][expert].item() == (-1 if step == 0 else ram)
                        assert state[18][ram].item() == (-1 if step == 0 else expert)
                        assert state[20][ram].item() == (slot if step == 0 else -1)
                        assert canon[3][expert].item() == int(step == 0)
                if trace is not None:
                    # Compare both command order and the ownership left for the next layer.
                    trace.append((worker.commands_seen[start:], state[2][:16].tolist(),
                                  [t.tolist() for t in (*state[3:], *canon, *active, *bases)]))
                results.append(check_partition(parts, ids, weights, valid, disk))
    finally:
        worker.stop()
        control.close()
    return results


def _disk():
    gen = torch.Generator().manual_seed(912)
    return [torch.randint(256, (_RATES[e % 2],), generator=gen, dtype=torch.uint8) for e in range(_EXPERTS)]


def test_insufficient_bypass_pool(kernel_mod):
    _exercise(kernel_mod, _disk(), (_CAP - 1) * max(_RATES), tiled=False, repeat=False)


@pytest.mark.parametrize("repeat", [False, True])
def test_wide_decode_matches_tiled(kernel_mod, repeat):
    disk = _disk()
    # With no persistent slots, all 96 distinct routes must fit in bypass at once.
    pool_bytes = _CAP * max(_RATES) + (sum(_RATES) if repeat else 0)
    direct = _exercise(kernel_mod, disk, pool_bytes, tiled=False, repeat=repeat)
    tiled = _exercise(kernel_mod, disk, pool_bytes, tiled=True, repeat=repeat)
    for bound, reference in zip(direct, tiled, strict=True):
        assert bound.keys() == reference.keys()
        for e, slab in bound.items():
            assert torch.equal(slab, reference[e]), e


@pytest.mark.parametrize("repeat,disjoint", [(False, False), (True, False), (True, True)])
@pytest.mark.parametrize("device_completions", [False, True])
def test_grouped_demand_matches_direct(kernel_mod, repeat, disjoint, device_completions):
    disk = _disk()
    # Even with bypass storage the device pool must not fit all experts.
    pairs = _RESIDENT_PAIRS if disjoint else int(repeat)
    pool_bytes = _CAP * max(_RATES) + pairs * sum(_RATES)
    assert pool_bytes < sum(x.numel() for x in disk)
    direct, grouped = [], []
    for mode, trace in ((1, direct), (2, grouped)):
        _exercise(kernel_mod, disk, pool_bytes, tiled=False, repeat=repeat, mode=mode,
                  device_completions=device_completions, trace=trace, disjoint=disjoint)
    assert direct == grouped
