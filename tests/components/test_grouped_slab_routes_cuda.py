# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Compare direct grouped demand with logical routes and original expert bytes."""

import os

import pytest
import torch

if os.environ.get("FLARE_RUN_CUDA_TESTS") != "1":
    pytest.skip("set FLARE_RUN_CUDA_TESTS=1 to run CUDA offload tests", allow_module_level=True)

from tests.components import test_cross_layer_rate_slabs_cuda as slabs
from tests.components.tiered_moe_routes import check_order, check_partition

kernel_cache_dir = slabs.kernel_cache_dir
kernel_mod = slabs.kernel_mod


def _cases(hot, cold):
    for step, rows in enumerate((16, 5, 8, *range(9, 18), 21)):
        x = torch.arange(rows * 6, dtype=torch.int32)
        ids = cold[(x + 96 * step) % len(cold)].view(rows, 6)
        weights = (x.float() + 1).view(rows, 6) / 128
        yield ids, weights, rows
        ids = ids.clone()
        ids[0, :4] = torch.tensor([hot[0], hot[0], -1, 384])
        ids[1, 0] = ids[0, 4]
        if rows > 10:
            ids.view(-1)[31:33] = ids[0, 4].item()
        yield ids, weights, rows - 1
        yield ids, weights, 0


@pytest.mark.parametrize("saved", [False, True])
def test_grouped_slab_routes(kernel_mod, saved):
    sizes = tuple(12288 * i for i in range(1, 5))
    rates = torch.arange(384).repeat(8, 1) % len(sizes)
    d = slabs.Directory(
        kernel_mod, rates, 128 * max(sizes) + 16 * sum(sizes), 128, shared=True,
        draft=False, sizes=sizes, decayed=True, refill=True, saved=saved,
    )
    d.active[5] = d.active[5].new_zeros((2, d.capacity))
    with d.live() as stream:
        layer = 1
        base = layer * d.experts
        disk = d.worker.disk_extents[base:base + d.experts]
        directory = d.state[3][base:base + d.experts].cpu()
        hot = torch.where(directory >= 0)[0].tolist()
        cold = torch.where(directory < 0)[0].int().flip(0)
        assert hot and len(cold) >= 192
        # Exercise both route ordering thresholds and repeated IDs.
        for ids, weights, valid in _cases(hot, cold):
            chosen, scores = ids.cuda(), weights.cuda()
            mapped, out = torch.empty_like(chosen), torch.empty_like(scores)
            live = torch.tensor([valid], dtype=torch.int32, device="cuda")
            d.demand(layer, chosen, scores, mapped, out, live)
            d.wait(layer)
            stream.synchronize()
            d.worker.wait_idle()
            count = d.active[0].item()
            active = d.active[1].tolist()
            check_order(ids, valid, d.experts, count, active, saved=saved)
            slots = d.active[2][:count].tolist()
            offsets = d.vo.tolist()
            gate, down, pool = d.gate.tolist(), d.down.tolist(), d.pool.cpu()
            bindings = {}
            for e, slot in zip(active[:count], slots, strict=True):
                start, up = gate[2 * e:2 * e + 2]
                length = disk[e].numel()
                assert 0 <= slot < len(offsets) and offsets[slot] == start * 4
                assert 0 <= start * 4 <= pool.numel() - length
                assert up == start + length // 12 and down[e] == start + length // 6
                bindings[e] = pool[start * 4:start * 4 + length]
            check_partition([(mapped.cpu(), out.cpu(), bindings)], ids, weights, valid, disk)
            d.check()


def test_wide_slab_order(kernel_mod):
    """Across 96-slot waves the transfer list contains just the cold experts in ID order."""
    sizes = tuple(12288 * i for i in range(1, 5))
    rates = torch.arange(384).repeat(8, 1) % len(sizes)
    d = slabs.Directory(
        kernel_mod, rates, 96 * max(sizes) + 16 * sum(sizes), 96, shared=True,
        draft=False, sizes=sizes, decayed=True, saved=True,
    )
    with d.live() as stream:
        for rows in (17, 32, 43, 48, 64):
            ids = torch.arange(rows * 6, dtype=torch.int32).flip(0).view(rows, 6)
            prior = d.state[3][:d.experts].cpu()
            cold = torch.where(prior[:ids.numel()] < 0)[0].tolist()
            groups = torch.empty(d.experts + 1, device="cuda", dtype=torch.int32)
            scores = torch.ones(ids.shape, device="cuda")
            chosen = ids.cuda()
            mapped, out = torch.empty_like(chosen), torch.empty_like(scores)
            seen = torch.zeros_like(ids, dtype=torch.bool)
            for wave in range((ids.numel() + d.capacity - 1) // d.capacity):
                kernel_mod.tiered_moe_demand_and_remap(
                    *d.state, chosen, scores, None, mapped, out, *d.active[:5], 0, d.experts, d.capacity,
                    -1, -1, *d.canon, d.active[5], 0, 0, 0, d.expected, d.vo, d.ro, d.rates, d.sizes,
                    d.sizes.numel(), 2, decayed_admission=True, rate_slabs=d.slabs, groups=groups, wave=wave,
                )
                d.wait(0)
                stream.synchronize()
                d.worker.wait_idle()
                active = cold[wave*d.capacity:(wave+1)*d.capacity]
                assert groups[-1].item() == len(cold)
                assert d.active[0].item() == len(active)
                assert d.active[1][:len(active)].tolist() == active
                present = torch.isin(ids, torch.tensor(active, dtype=ids.dtype))
                if not wave:
                    present |= prior[ids.long()] >= 0
                assert torch.equal(mapped.cpu(), torch.where(present, ids, -1))
                assert torch.equal(out.cpu(), present.float())
                assert not (seen & present).any()
                seen |= present
                d.check()
            assert seen.all()
