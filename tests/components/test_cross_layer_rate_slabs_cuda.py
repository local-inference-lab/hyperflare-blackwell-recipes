# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Variable-rate transfer, eviction and replay with the AsyncTransfer ABI worker."""

from contextlib import contextmanager
import os

import pytest
import torch

if os.environ.get("FLARE_RUN_CUDA_TESTS") != "1":
    pytest.skip("set FLARE_RUN_CUDA_TESTS=1 to run CUDA offload tests", allow_module_level=True)

from tests.components.test_tiered_moe_admission_cuda import _running, harness

kernel_cache_dir = harness.kernel_cache_dir
kernel_mod = harness.kernel_mod
SIZES = (4 * 12288, 5 * 12288, 6 * 12288, 8 * 12288)


class Directory:
    def __init__(self, mod, rates, pool_bytes, capacity, *, shared, draft, sizes=SIZES, disk=None,
                 worker_type=harness._VarRateHostTransferWorker, decayed=False, reuse=False, refill=False, saved=False,
                 workspace_end=0):
        self.mod = mod
        self.workspace_end = workspace_end
        self.draft = draft
        self.decayed = decayed
        self.reuse = reuse
        self.layers, self.experts = rates.shape
        self.capacity = capacity
        if draft:
            rates = torch.cat((rates, torch.full_like(rates[:1], sizes.index(max(sizes)))))
        layers = rates.shape[0]
        n = rates.numel()
        self.sizes = torch.tensor(sizes, dtype=torch.int64, device="cuda")
        self.rates = rates.flatten().to("cuda", torch.int32)
        (self.control, self.pool, self.status, weights, self.order, self.vo, self.ro, self.state,
         self.canon, self.active) = harness._alloc_varrate_harness(
            device=torch.device("cuda:0"), L=layers, E=self.experts, num_rates=len(sizes),
            device_pool_bytes=pool_bytes, s_active=capacity,
        )
        self.weights = weights[:self.layers]
        if draft:
            self.state[2] = torch.zeros(self.state[2].numel() + 1024, dtype=torch.int64, device="cuda")
        self.meta = self.state[2]
        self.state[12] = torch.zeros((8, n), dtype=torch.int32, device="cuda")
        self.expected = torch.zeros_like(self.state[1])
        extension = layers * 8 * 9 + (layers + 1) // 2 if saved else 0
        self.slabs = torch.zeros(5 + 7 * n + 8 * 8 * 2 + extension, dtype=torch.int64, device="cuda") if shared else None
        self.refill = None
        if refill or not shared:
            self.refill = torch.zeros(2050 + (4 if shared else 4 * n), dtype=torch.int64, device="cuda")
        self.gate = torch.zeros(2 * self.experts, dtype=torch.int64, device="cuda")
        self.down = torch.zeros(self.experts, dtype=torch.int64, device="cuda")
        if disk is None:
            gen = torch.Generator().manual_seed(1214)
            disk = [torch.randn(sizes[r] // 4, generator=gen).view(torch.uint8) for r in rates.flatten().tolist()]
        self.worker = worker_type(
            control=self.control, device_pool=self.pool, device_completions=self.state[1],
            disk_extents=disk, host_pool_bytes=sum(t.numel() for t in disk),
        )
        if shared:
            self.begin = self.slabs[:5].view(torch.int32)[:len(sizes) + 1]
            self.slots, self.owner = self.slabs[5:5 + n].view(torch.int32).chunk(2)
            self.generation = self.slabs[5 + n:5 + 2 * n]
            if saved:
                start = 5 + 7 * n + 8 * 8 * 2
                end = start + layers * 8 * 9
                self.groups = self.slabs[start:end].view(layers, 8, 9)
                self.forecasts = self.slabs[end:].view(torch.int32)[:layers]

    @contextmanager
    def live(self, *, pins=None):
        with _running(self.worker, self.control):
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                self.init(pins=pins)
                yield stream
                stream.synchronize()
                self.worker.wait_idle()

    def launch_init(self, pins=None):
        n = self.rates.numel()
        if self.refill is not None:
            self.refill.zero_()
        self.mod.tiered_moe_init_varrate(
            *self.state[:3], self.weights, self.order, self.rates, self.sizes, self.vo, self.ro,
            *self.state[3:], self.status, self.order.shape[0], self.experts, self.sizes.numel(), n, n, self.capacity,
            self.capacity, *self.canon, comp_slot_expected=self.expected, rate_slabs=self.slabs,
            pinned_draft_ids=pins, workspace_end=self.workspace_end,
        )

    def init(self, expected_status=0, *, pins=None):
        self.launch_init(pins)
        torch.cuda.current_stream().synchronize()
        self.worker.wait_idle()
        assert self.status.item() == expected_status

    def demand(self, layer, ids, scores, out, weights, valid=None, *, l2_misses=None):
        self.mod.tiered_moe_demand_and_remap(
            *self.state, ids, scores, valid, out, weights, *self.active[:5], layer, self.experts,
            self.capacity, -1, -1, *self.canon, self.active[5], 0, 0, 0, self.expected, self.vo,
            self.ro, self.rates, self.sizes, self.sizes.numel(), 2 if layer < self.layers else 0,
            decayed_admission=self.decayed, refill=self.refill if layer < self.layers else None,
            rate_slabs=self.slabs, reuse_bypass_slots=self.reuse, l2_misses=l2_misses,
        )

    def wait(self, layer):
        state = self.state
        self.mod.tiered_moe_wait_and_bind_p8(
            *state[:7], *state[9:11], state[13], state[16], state[18], state[20],
            *self.active[:5], self.vo, self.rates, self.sizes, self.gate, self.down,
            layer, self.experts, *self.canon, self.active[5], rate_slabs=self.slabs,
        )
        if self.refill is not None and self.slabs is None:
            # Record passing copies. A 1 us budget cannot issue a refill of these sizes.
            self.idle(layer, 1, 1)

    def idle(self, layer, rows, window_us):
        self.mod.tiered_moe_idle_refill(
            [*self.state, *self.canon, self.expected], self.active, self.refill, self.vo, self.ro,
            self.rates, self.sizes, layer, self.experts, rows, window_us, 0, self.slabs,
        )

    def check(self):
        resident = self.state[3].long().cpu()
        ids = torch.where(resident >= 0)[0]
        slots = resident[ids]
        assert slots.unique().numel() == ids.numel()
        assert not (self.state[5] >= 0).any()
        assert not (self.state[16] >= 0).any()
        assert not (self.state[20] >= 0).any()
        if self.slabs is not None:
            owners = self.owner.cpu()
            assert (owners >= 0).sum() == ids.numel()
            assert torch.equal(owners[slots], ids)
            assert torch.equal(self.state[13].cpu()[slots], ids % self.experts)


    def submit(self, layer, ids):
        ids = torch.as_tensor(ids, dtype=torch.int32, device="cuda").view(-1, 1)
        weights = torch.ones_like(ids, dtype=torch.float32)
        self.demand(layer, ids, weights, torch.empty_like(ids), torch.empty_like(weights))

    def visit(self, layer, ids):
        self.submit(layer, ids)
        self.wait(layer)
        torch.cuda.current_stream().synchronize()
        self.worker.wait_idle()
        count = self.active[0].item()
        experts = self.active[1][:count].cpu()
        slots = self.active[2][:count].cpu()
        assert (slots >= 0).all()
        return experts.long(), slots.long()


def directory(mod, *, capacity=64, shared=True):
    rates = torch.arange(40 * 64).view(40, 64) % 4
    return Directory(mod, rates, capacity * max(SIZES) + 40 * 6 * sum(SIZES), capacity, shared=shared, draft=True)


def test_short_demand_snapshot(kernel_mod):
    d = directory(kernel_mod)
    with d.live() as stream:
        layer = 7
        resident = d.state[3].view(-1, 64)[layer] >= 0
        warm = torch.where(resident)[0][:6]
        cold = torch.where(~resident)[0][:36]
        assert len(warm) == 6 and len(cold) == 36
        status = torch.empty(2, dtype=torch.int32, device="cuda")
        for routes, rows, expected in ((warm, 0, [0, 0]), (warm, 1, [0, 0]), (cold, 6, [1, 1])):
            ids = routes.int().view(-1, 6)
            w = torch.full_like(ids, 1 / 6, dtype=torch.float32)
            args = (layer, ids, w, torch.empty_like(ids), torch.empty_like(w), ids.new_tensor([rows]))
            status.fill_(-1)
            d.demand(*args, l2_misses=status)
            n = d.active[0].item()
            assert n == 6 * rows
            pending = ((d.active[3][:n] >= 0) | (d.active[2][:n] < 0)).cpu()
            assert status.tolist() == [int(pending[:32].any()), int(pending[32:].any())] == expected
            d.wait(layer)
            stream.synchronize()
            d.worker.wait_idle()
            assert status.tolist() == expected
        for bad in (status[:1], status.float()):
            with pytest.raises(RuntimeError, match="L2 demand status"):
                d.demand(*args, l2_misses=bad)


@pytest.mark.parametrize("classes", range(1, 9))
def test_size_classes(kernel_mod, classes):
    sizes = tuple(4096 * (i + 1) for i in range(classes))
    rates = torch.arange(64).repeat(8, 1) % classes
    d = Directory(kernel_mod, rates, 32 * max(sizes) + 8 * sum(sizes), 32,
                  shared=True, draft=False, sizes=sizes)
    with d.live():
        assert d.begin.tolist() == [8 * r for r in range(classes + 1)]
        layer = 7
        base = layer * 64
        ids = list(range(32, 32 + classes))
        d.state[12][0, base + 32:base + 32 + classes] = 1
        physical = d.rates[d.owner[:8 * classes].long()].cpu()
        experts, slots = d.visit(layer, ids)
        assert torch.equal(d.state[3].cpu()[base + experts], slots)
        assert torch.equal(physical[slots], rates[layer, experts])
        for e, slot in zip(experts.tolist(), slots.tolist(), strict=True):
            offset = d.vo[slot].item()
            extent = d.worker.disk_extents[base + e]
            assert torch.equal(d.pool.view(-1)[offset:offset + extent.numel()].cpu(), extent)
        d.check()


@pytest.mark.parametrize("classes", [4, 8])
@pytest.mark.parametrize("rows", [1, 4, 8, 12, 16])
def test_decayed_bypass(kernel_mod, classes, rows):
    sizes = tuple(4096 * (r + 1) for r in range(classes))
    rates = torch.arange(384).repeat(8, 1) % classes
    d = Directory(kernel_mod, rates, 128 * max(sizes) + 8 * sum(sizes), 128,
                  shared=True, draft=False, sizes=sizes, decayed=True, reuse=True, refill=True)
    with d.live() as stream:
        ids = torch.arange(128, 128 + 8 * rows, device="cuda", dtype=torch.int32).view(rows, 8)
        weights = torch.arange(ids.numel(), device="cuda").float().view_as(ids).softmax(-1)
        mapped, scores = torch.empty_like(ids), torch.empty_like(weights)

        def replay():
            d.demand(7, ids, weights, mapped, scores)
            d.wait(7)
            stream.synchronize()
            d.worker.wait_idle()
            assert torch.equal(mapped, ids) and torch.equal(scores.view(torch.int32), weights.view(torch.int32))
            assert d.active[0].item() == ids.numel()
            return d.active[2][:ids.numel()].long().cpu()

        before = len(d.worker.commands_seen)
        slots = replay()
        assert (slots >= d.meta[5].item()).all()
        assert len(d.worker.commands_seen) == before + ids.numel()
        d.idle(7, rows, 2800)
        assert torch.equal(slots, replay())
        assert len(d.worker.commands_seen) == before + ids.numel()
        # An entire ring of different misses overwrites each passing copy.
        others = torch.arange(128, 256, device="cuda", dtype=torch.int32).view(16, 8)
        w = torch.full_like(others, 0.125, dtype=torch.float32)
        d.demand(0, others, w, torch.empty_like(others), torch.empty_like(w))
        d.wait(0)
        stream.synchronize()
        d.worker.wait_idle()
        before = len(d.worker.commands_seen)
        slots = replay()
        assert len(d.worker.commands_seen) == before + ids.numel()
        pool = d.pool.cpu()
        for e, s in zip(ids.flatten().tolist(), slots.tolist(), strict=True):
            disk = d.worker.disk_extents[7 * 384 + e]
            start = d.vo[s].item()
            assert torch.equal(pool[start:start + len(disk)], disk)

        # The next demand contributes one to four uses aged by 1,024 sweeps.
        d.meta[7] = 1024 * d.layers - 1
        d.state[12][1].view(torch.float32)[384 + 32:384 + 32 + classes] = 4
        experts, slots = d.visit(1, list(range(32, 32 + classes)))
        assert (slots < d.meta[5].item()).all()
        assert torch.equal(d.state[3].cpu()[384 + experts], slots)
        assert (d.state[12][1].view(torch.float32).cpu()[384 + experts] == 3).all()
        if rows == 16:
            overflow = torch.arange(144, device="cuda", dtype=torch.int32).view(16, 9)
            w = torch.full_like(overflow, 1 / 9, dtype=torch.float32)
            with pytest.raises(RuntimeError, match="active slot capacity"):
                d.demand(7, overflow, w, torch.empty_like(overflow), torch.empty_like(w))
        d.check()


@pytest.mark.parametrize("classes", [4, 8])
@pytest.mark.parametrize("reuse", [False, True])
def test_pinned_bypass_wrap(kernel_mod, classes, reuse):
    sizes = tuple(4096 * (r + 1) for r in range(classes))
    rates = torch.arange(64).repeat(8, 1) % classes
    d = Directory(kernel_mod, rates, 8 * max(sizes) + 8 * sum(sizes), 8, shared=True,
                  draft=False, sizes=sizes, decayed=True, reuse=reuse)
    with d.live():
        _, initial = d.visit(7, list(range(32, 40)))
        # Pin the first slot while the next miss wraps past it.
        _, wrapped = d.visit(7, [32, 40])
        assert torch.equal(wrapped, initial[:2])
        before = len(d.worker.commands_seen)
        _, repeated = d.visit(7, [32])
        assert len(d.worker.commands_seen) == before + int(not reuse)
        assert (repeated.item() == initial[0].item()) == reuse
        d.check()


@pytest.mark.parametrize("classes", [4, 8])
@pytest.mark.parametrize("rows", [1, 4, 8, 12, 16])
def test_idle_slab_refill(kernel_mod, classes, rows):
    sizes = tuple(4096 * (r + 1) for r in range(classes))
    rates = torch.arange(64).repeat(8, 1) % classes
    d = Directory(kernel_mod, rates, 8 * max(sizes) + 8 * sum(sizes), 8, shared=True, draft=False,
                  sizes=sizes, decayed=True, reuse=False, refill=True)
    with d.live() as stream:
        ids = list(range(32, 32 + classes))
        _, slots = d.visit(6, ids)
        assert (slots >= d.meta[5].item()).all()
        d.visit(7, list(range(32, 40)))
        before = len(d.worker.commands_seen)
        d.idle(7, rows, 1)
        d.idle(7, rows, 1)
        stream.synchronize()
        d.worker.wait_idle()
        issued = d.worker.commands_seen[before:]
        requests = [idx for op, idx, *_ in issued if op == harness.OPCODE_HOST_TO_DEV]
        assert len(set(requests)) == len(issued) > 0
        assert all(idx // 64 == 6 for idx in requests)
        assert sum(item[-1] for item in issued) <= (54100 if rows <= 8 else 30914)
        assert (d.state[5].cpu()[requests] >= 0).all()
        before = len(d.worker.commands_seen)
        _, slots = d.visit(6, [idx % 64 for idx in requests])
        assert len(d.worker.commands_seen) == before
        assert torch.equal(slots, d.state[3].cpu()[requests])
        for idx, s in zip(requests, slots.tolist(), strict=True):
            disk = d.worker.disk_extents[idx]
            start = d.vo[s].item()
            assert torch.equal(d.pool[start:start + len(disk)].cpu(), disk)
        d.check()


@pytest.mark.parametrize("classes", [4, 8])
@pytest.mark.parametrize("rows", [1, 4, 8, 9, 12, 16])
def test_single_strict_slab_prediction(kernel_mod, classes, rows):
    from hyperflare_recipes.components.tiered_moe_offload import quantize_rowwise_int8_packed

    sizes = tuple(4096 * (r + 1) for r in range(classes))
    rates = torch.arange(64).repeat(8, 1) % classes
    d = Directory(kernel_mod, rates, 32 * max(sizes) + 8 * sum(sizes), 32, shared=True,
                  draft=False, sizes=sizes, decayed=True)
    with d.live() as stream:
        # Expert 40 has a passing copy. Among the two available class-zero
        # slots, (1, 0) has fewer uses than (0, 0) but a higher prediction.
        d.visit(0, [0])
        d.visit(1, [40])
        cold, warm = d.state[3][64].item(), d.state[3][0].item()
        assert cold >= 0 and warm >= 0
        d.state[15][d.slots[:d.begin[1].item()].long()] = 1 << 62
        d.state[15][[cold, warm]] = 0
        device = d.pool.device
        rng = torch.Generator(device=device).manual_seed(1214)

        def values(*shape):
            return (torch.randn(shape, device=device, generator=rng) * 0.02).bfloat16()

        def matrix(*shape):
            return quantize_rowwise_int8_packed(values(*shape))

        dim, hidden, experts, attn = 32, 64, d.experts, 256
        shared = [
            matrix(dim, hidden), matrix(dim, dim), values(dim), values(dim),
            matrix(dim, 2 * dim), values(dim), matrix(dim, 2 * dim), values(dim),
            matrix(dim, 2 * dim), values(dim), values(dim),
            matrix(attn, dim), matrix(2 * attn, dim), matrix(dim, attn),
        ]
        for _ in range(5):
            shared.extend([values(dim), matrix(dim, dim), values(dim), matrix(dim, dim), values(dim), matrix(dim, dim)])
        projection = [
            matrix(dim, hidden), matrix(dim, dim), values(dim), matrix(experts, dim), values(4, dim), values(4, dim),
        ]
        bias = values(experts)
        bias[0], bias[32], bias[40] = 4.5, 7.0, 8.0
        near = [matrix(experts, hidden), None, matrix(experts, dim), bias]
        source = values(rows, hidden)
        ids = torch.randint(experts, (rows, 6), generator=rng, dtype=torch.int32, device=device)
        weights = torch.rand((rows, 6), generator=rng, device=device).softmax(-1)
        features = torch.empty((2, 8, dim), dtype=torch.bfloat16, device=device)
        scores = torch.empty(2 * 16 * experts + 4 * 8 * dim + 2 * 8 * 512 + 1, device=device)
        state = torch.zeros((16, dim), device=device)
        kv = torch.zeros((2 * d.layers, 2, 8, attn), device=device)
        live = torch.zeros(16, device=device)
        live[rows - 1] = 0.12

        def predict(valid):
            count = torch.tensor([valid], dtype=torch.int32, device=device)
            kernel_mod.tiered_moe_predict_shadow_recur_and_issue(
                *d.state, source, ids, weights, count, features, scores, state, kv, shared, *projection,
                *near, 0, 1, 4, None, None, None, None, None, None, -1, 0,
                1, 0, 48, 1.0, 1.0, 1.0, 1.0, -5.0, 1.0, -5.0, 2, 0,
                *d.canon, comp_slot_expected=d.expected, run_l0_gru=1, vram_slot_byte_off=d.vo,
                ram_slot_byte_off=d.ro, expert_rate_all=d.rates, rate_bytes=d.sizes, num_rates=classes,
                tok_surv=live, rate_slabs=d.slabs,
            )
            stream.synchronize()
            d.worker.wait_idle()

        before = len(d.worker.commands_seen)
        predict(rows - 1)
        assert len(d.worker.commands_seen) == before
        predict(rows)
        p = (scores[:rows * experts].view(rows, experts)[-1].double() - 5).sigmoid()
        assert 0.3 <= p[0] < 0.85 <= p[32] < p[40] < 0.99
        assert len(d.worker.commands_seen) == before
        # The strict predictor requires an individual row above 0.99.
        # Protect expert zero, and let expert 32 compete for the warmer
        # cross-layer slot with enough history to displace it.
        bias[0], bias[32], bias[40] = 10.5, 11.0, 12.0
        d.state[12][1].view(torch.float32)[64 + 32] = 5.0
        predict(rows)
        p = (scores[:rows * experts].view(rows, experts)[-1].double() - 5).sigmoid()
        assert 0.99 <= p[0] < p[32] < p[40]
        assert d.state[3][64].item() == cold and d.state[5][64 + 32].item() == warm
        predict(rows)
        d.visit(1, [0, 32, 40])
        assert [cmd[1] for cmd in d.worker.commands_seen[before:]] == [64 + 32]
        d.check()


def test_router_shared_slot(kernel_cache_dir, kernel_mod):
    _check_router_shared_slot(kernel_cache_dir, kernel_mod)


@pytest.mark.parametrize("rows", [8, 16])
@pytest.mark.parametrize("saved", [False, True])
@pytest.mark.parametrize("combined", [False, True], ids=["split", "combined"])
def test_early_router_shared_slot(kernel_cache_dir, kernel_mod, rows, saved, combined):
    _check_router_shared_slot(kernel_cache_dir, kernel_mod, early_rows=rows, saved=saved, combined=combined)


def _check_router_shared_slot(kernel_cache_dir, kernel_mod, early_rows=None, saved=False, combined=False):
    from hyperflare_recipes.components.tiered_moe.ops import (
        _op_fork_direct_prefetch, _op_join_predict, _op_router_mix,
    )

    sizes = (4096, 8192, 12288, 16384)
    rows, experts, width = (early_rows, 384, 5120) if early_rows else (16, 64, 64)
    rates = torch.arange(experts).repeat(8, 1) % len(sizes)
    d = Directory(kernel_mod, rates, 32 * max(sizes) + 16 * sum(sizes), 32,
                  shared=True, draft=False, sizes=sizes, decayed=True, reuse=not saved, refill=saved, saved=saved)
    with d.live() as stream:
        d.visit(0, [0])
        # Saved choices are confined to the target layer. Without them,
        # cross-layer replacement may evict from the preceding layer.
        resident = experts if saved else 0
        slot = d.state[3][resident].item()
        other = d.state[3][0].item()
        target = experts + 32
        assert slot >= 0 and d.state[3][target].item() < 0
        pins = d.state[15]
        pins[d.slots[:d.begin[1].item()].long()] = 1 << 62
        pins[slot] = 0
        heat = d.state[12][1].view(torch.float32)
        heat[resident], heat[target] = 1.0, 2.0
        device = d.pool.device
        x = torch.zeros((rows, width), dtype=torch.bfloat16, device=device)
        gate = torch.zeros((experts, width), dtype=x.dtype, device=device)
        bias = torch.zeros(experts, device=device)
        norm = None
        if early_rows:
            residual = x.new_ones((rows, 4, width))
            residual[:-1, 0, 0] = 0
            mix = torch.eye(4, device=device).repeat(rows, 1, 1)
            pre = mix[:, 0].contiguous()
            history = torch.zeros((8, 20), device=device)
            history[1, :16] = mix[0].flatten()
            history[1, 16] = 1
            norm = x.new_ones(width)
            # Six residents score 0.72. At a dot of zero the missing scores fall
            # below the 0.12 floor. A dot of two gives p=0.852, between 0.85 and 0.99.
            assert (d.state[3][experts:experts + 6] >= 0).all()
            bias[:6] = 0.22
            gate[32, 0], norm[0] = 1, 2
        else:
            # A margin of 0.332 gives p=0.989 on rows 0..14. Only row 15 clears 0.99.
            bias[32], gate[32, 0], x[15, 0] = 0.332, 1, 3
        count = torch.zeros(1, dtype=torch.int32, device=device)
        token = torch.empty(1, dtype=x.dtype, device=device)
        reads = [*d.state[:2], *d.state[3:], *d.canon, d.expected]
        # Legacy callers own exactly 17 rows. Keep a canary after either layout.
        storage = torch.full((17 * experts + int(combined) + 1,), -17., device=device)
        scratch = [storage[:-1], gate, bias, torch.empty_like(count)]
        branch = torch.cuda.Stream()

        def predict(kind=1, destination=1):
            if early_rows:
                _op_router_mix(residual, mix if kind else None, mix, pre, count, history, x,
                               0 if kind else 1, str(kernel_cache_dir))
            _op_fork_direct_prefetch(
                d.meta, reads, token, scratch, x, count, x, gate, bias, None, None,
                destination, 0, 0, 0, 1, 2, 48, branch.cuda_stream, str(kernel_cache_dir),
                vram_slot_byte_off=d.vo, ram_slot_byte_off=d.ro, expert_rate_all=d.rates,
                rate_bytes=d.sizes, num_rates=len(sizes), router_kind=kind, router_top_k=6, rate_slabs=d.slabs,
                early_norm=norm,
            )
            _op_join_predict(d.meta, token, x, gate, bias, None, x, branch.cuda_stream)

        before = len(d.worker.commands_seen)
        predict()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream, capture_error_mode="thread_local"):
            predict()

        def replay(live):
            count.fill_(live)
            if combined:
                scratch[0][-1].fill_(float("nan"))
            graph.replay()
            stream.synchronize()
            d.worker.wait_idle()
            assert storage[-1].item() == -17.
            if combined:
                assert scratch[0][-1].item() == experts // 8
            if early_rows:
                scores = scratch[0][:rows * experts].view(rows, experts)
                expected = torch.full_like(scores, -1e30)
                expected[:live] = 0.5 + bias
                if live == rows:
                    assert abs(scores[-1, 32].item() - 0.880797078) < 2e-7
                    expected[-1, 32] = scores[-1, 32]
                assert torch.equal(scores, expected)

        replay(0)
        replay(rows - 1)
        if not early_rows:
            heat[resident] = 4.0
            replay(rows)
            heat[resident] = 1.0
        pins[slot] = 1 << 62
        if saved:
            # Even an unpinned slot outside this layer must be left alone.
            pins[other] = 0
        replay(rows)
        assert len(d.worker.commands_seen) == before and d.owner[slot].item() == resident
        pins[slot] = 0

        pending = d.forecasts[1] if saved else d.slabs.view(torch.int32)[9]

        def check_refresh():
            scratch[0][16 * experts:].fill_(float("nan"))
            predict(kind=0)
            stream.synchronize()
            assert 0.94 < scratch[0][16 * experts + 32].item() < 0.96
            assert scratch[0][16 * experts + 33].item() == 0
            assert storage[-1].item() == -17.
            if combined:
                # Same-layer refresh uses a separate score launch.
                assert torch.isnan(scratch[0][-1]).item()

        if early_rows:
            check_refresh()
            assert pending.item() == -1 and d.owner[slot].item() == resident
            # The only available resident has more uses than the forecast
            # expert. The early gate can still issue its first load.
            heat[resident], heat[target] = 4.0, 0.0
        replay(rows)
        if saved:
            # Only layer one's expert 1 is available in class 1. Its high
            # score protects it even when the prediction ticket is busy.
            candidate = d.state[3][experts + 1].item()
            assert candidate >= 0
            pins[d.slots[d.begin[1].item():d.begin[2].item()].long()] = 1 << 62
            pins[candidate] = 0
            groups = d.groups
            choices = groups[1, 1, 1:].view(4, 2)
            choices.fill_(0)
        if early_rows:
            check_refresh()
        if saved:
            assert (choices.view(torch.int32)[:, :2] == -1).all()
        assert pending.item() == target
        assert d.state[5][target].item() == slot and d.owner[slot].item() == target
        assert d.state[3][resident].item() < 0
        if saved:
            assert d.state[3][0].item() == other and d.owner[other].item() == 0
        replay(rows)
        if saved:
            # Layer two is allowed to issue before demand retires layer one.
            other_slot = d.state[3][2 * experts].item()
            assert other_slot >= 0
            pins[other_slot] = 0
            predict(destination=2)
            predict(destination=2)
            stream.synchronize()
            d.worker.wait_idle()
            assert d.forecasts[1:3].tolist() == [target, target + experts]
            assert d.owner[other_slot].item() == target + experts
            assert d.owner[slot].item() == target
        _, slots = d.visit(1, [32])
        assert pending.item() == -1
        assert slots.item() == slot
        start = d.vo[slot].item()
        expected = [(harness.OPCODE_HOST_TO_DEV, target, start, sizes[0])]
        if saved:
            assert (d.forecasts == -1).all()
            assert d.state[3][target + experts].item() == other_slot
            expected.append((harness.OPCODE_HOST_TO_DEV, target + experts, d.vo[other_slot].item(), sizes[0]))
        assert [(op, idx, off, n) for op, idx, _, off, n in d.worker.commands_seen[before:]] == expected
        assert torch.equal(d.pool[start:start + sizes[0]].cpu(), d.worker.disk_extents[target])
        if saved:
            # Move the predicted mass away from expert 1 without issuing.
            bias.zero_()
            bias[100:106] = 0.22
            predict(kind=0)
            assert choices[0].view(torch.int32)[:2].tolist() == [candidate, experts + 1]
            assert choices[0, 1].item() == d.generation[candidate].item()
            assert (choices.view(torch.int32)[1:, :2] == -1).all()
            assert (d.state[3][[experts + 33, experts + 37]] < 0).all()
            heat[experts + 33] = heat[experts + 37] = 4.0
            # Stale generation: use the bypass ring even though the owner
            # and the physical size class still agree.
            choices[0, 1] += 1
            # Repeated rows must share one demand at either width.
            _, passed = d.visit(1, [33] * rows)
            assert d.meta[5].item() <= passed.item() < d.meta[5].item() + d.meta[6].item()
            assert d.owner[candidate].item() == experts + 1
            transfers = len(d.worker.commands_seen)
            _, same = d.visit(1, [33] * rows)
            assert same.item() == passed.item() and len(d.worker.commands_seen) == transfers
            # A fresh choice permits an admitted miss to replace that owner.
            predict(kind=0)
            _, admitted = d.visit(1, [37] * rows)
            assert admitted.item() == candidate and d.owner[candidate].item() == experts + 37
            assert d.state[3][experts + 1].item() == -1
            assert len(d.worker.commands_seen) == transfers + 1
        d.check()


def test_early_router_history(kernel_cache_dir, kernel_mod):
    from hyperflare_recipes.components.tiered_moe.ops import _op_router_mix

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        rows, width = 3, 5120
        history = torch.zeros((2, 20), device="cuda")
        live = torch.zeros(1, dtype=torch.int32, device="cuda")
        residual = torch.zeros((rows, 4, width), dtype=torch.bfloat16, device="cuda")
        residual[0, 1] = 4
        residual[1, 1] = -2
        residual[2] = float("nan")
        ffn = history.new_zeros((rows, 4, 4))
        attention = torch.zeros_like(ffn)
        pre = history.new_zeros((rows, 4))
        # Only C[1,2] B[2,3] p[3] connects the nonzero stream. B C is zero.
        ffn[:, 1, 2] = 1
        attention[0, 2, 3], attention[1, 2, 3] = 0.25, 0.75
        pre[0, 3], pre[1, 3] = 0.5, 1
        attention[2] = pre[2] = float("nan")
        estimate = residual.new_empty((rows, width))
        same = torch.empty_like(estimate)
        terminal = torch.empty_like(estimate)
        expected = torch.zeros_like(estimate)
        cache = str(kernel_cache_dir)

        def step():
            _op_router_mix(residual, None, ffn, pre, live, history, same, 0, cache)
            _op_router_mix(residual, ffn, ffn, pre, live, history, estimate, 0, cache)
            _op_router_mix(residual, None, attention, pre, live, history, terminal, 1, cache)

        step()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            step()

        live.fill_(2)
        graph.replay()
        assert torch.equal(estimate, expected)
        assert torch.equal(same, expected) and torch.equal(terminal, expected)
        means = torch.zeros_like(history)
        means[0, 6], means[1, 11], means[:, 19] = 1, 0.5, 0.75
        assert torch.equal(history, means)
        pre.zero_()
        live.zero_()
        graph.replay()
        assert torch.equal(estimate, expected) and torch.equal(history, means)
        live.fill_(2)
        graph.replay()
        expected[0], expected[1] = 1, -1
        assert torch.equal(estimate, expected)
        means[:, 19] = 0
        assert torch.equal(history, means)
        graph.replay()
        assert torch.equal(estimate, expected.zero_())
        # The same-layer forecast reads the live pre weights, not the history.
        pre[:2, 2] = 1
        graph.replay()
        assert torch.equal(terminal, expected) and torch.equal(estimate, expected)
        expected[0], expected[1] = 1, -1
        assert torch.equal(same, expected)


def test_pinned_draft_resize(kernel_mod):
    import struct

    # There are no K4 target slots to borrow. Change only the worker's mapped
    # byte count and replay the same directory graph on a poisoned pool.
    rates = torch.arange(384).repeat(2, 1) % 3
    slab = max(SIZES)
    d = Directory(kernel_mod, rates, 400 * slab, 64, shared=True, draft=True, saved=True)
    chosen = torch.cat((torch.arange(28, 128), torch.arange(128, 256, 2), torch.arange(348, 384)))
    pins = chosen.to("cuda", torch.int32)
    with d.live(pins=pins) as stream:
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            d.launch_init(pins)
        bases = []
        for size in (400, 300, 400):
            struct.pack_into("<Q", d.worker.host_buf, 32, size * slab)
            d.pool.fill_(0xA5)
            graph.replay()
            stream.synchronize()
            d.worker.wait_idle()
            assert d.status.item() == 0
            d.check()
            base, capacity = d.meta[5:7].tolist()
            assert capacity == 64 and d.meta[16 + 4 * d.layers + 1].item() == 0
            row = d.state[3][-384:].cpu()
            assert torch.equal(torch.where(row >= 0)[0], chosen)
            slots = row[chosen].long()
            assert torch.equal(slots, torch.arange(base - 200, base))
            bases.append(base)
            candidates = d.slots[:d.begin[-1].item()].long().cpu()
            assert torch.equal(candidates.sort().values, torch.arange(base - 200))
            offsets = d.vo.cpu()[slots]
            assert offsets[0] >= capacity * slab and offsets[-1] + slab <= size * slab
            assert (offsets.diff() == slab).all()
            clock = d.meta[7].item()
            for layer in range(d.layers):
                d.visit(layer, list(range(368, 384)))
            assert d.meta[7].item() == clock + d.layers
            before = len(d.worker.commands_seen)
            for ids in chosen.split(16):
                experts, hits = d.visit(d.layers, ids)
                assert torch.equal(hits, row[experts].long())
            assert d.meta[7].item() == clock + d.layers
            assert len(d.worker.commands_seen) == before
            # A request outside the selector must use bypass, never a pin.
            _, misses = d.visit(d.layers, [0])
            assert d.meta[7].item() == clock + d.layers + 1
            assert base <= misses.item() < base + capacity
            assert torch.equal(d.state[3][-384:].cpu(), row)
            assert (d.state[15].cpu()[slots] == -1).all()
            payload = d.pool.cpu()
            for e, start in zip(chosen.tolist(), offsets.tolist(), strict=True):
                assert torch.equal(payload[start:start + slab], d.worker.disk_extents[d.layers * 384 + e])
            assert (payload[size * slab:] == 0xA5).all()
            d.check()
        assert bases[0] == bases[2] > bases[1]
        before = len(d.worker.commands_seen)
        invalid = pins.clone()
        invalid[1] = invalid[0]
        d.init(expected_status=15, pins=invalid)
        struct.pack_into("<Q", d.worker.host_buf, 32, (64 + 200) * slab - 1)
        d.init(expected_status=15, pins=pins)
        assert len(d.worker.commands_seen) == before


def test_migration(kernel_mod):
    d = directory(kernel_mod)
    with d.live():
        d.check()
        meta = d.meta.cpu()
        base, capacity = meta[5:7].tolist()
        offsets = d.vo.cpu()
        loan_count = meta[16 + 4 * 40 + 1]
        assert loan_count == 128
        loans = meta[16 + 20 * 41:][:loan_count] & 0xffffffff
        limits = d.begin.tolist()
        targets = d.slots[:limits[-1]].long().cpu()
        assert torch.equal(torch.cat((targets, loans)).sort().values, torch.arange(base))
        physical_rate = torch.full((base,), 3)
        for r in range(4):
            physical_rate[targets[limits[r]:limits[r + 1]]] = r
        starts = torch.cat((offsets[base:base + capacity], offsets[:base]))
        sizes = torch.cat((torch.full((capacity,), max(SIZES)), d.sizes.cpu()[physical_rate]))
        assert torch.equal(starts, sizes.cumsum(0) - sizes)
        assert (d.owner[loans] == -1).all()
        original = d.owner.cpu()
        assert torch.equal(d.rates.cpu()[original[targets].long()], physical_rate[targets])
        d.visit(40, list(range(16)))
        draft_slots = d.state[3][-64:][:16].long().cpu()
        assert torch.isin(draft_slots, loans).all()
        payload = d.pool.cpu()
        for e, s in enumerate(draft_slots):
            start = offsets[s]
            assert torch.equal(payload[start:start + SIZES[3]], d.worker.disk_extents[40 * 64 + e])
        active = list(range(32, 48))
        d.visit(0, active)
        before = len(d.worker.commands_seen)
        d.visit(0, active)
        assert len(d.worker.commands_seen) == before
        for _ in range(2):
            for layer in reversed(range(40)):
                d.visit(layer, active)
        d.check()
        assert torch.equal(d.vo.cpu(), offsets)
        assert torch.equal(d.state[3][-64:][:16].cpu(), draft_slots)
        assert torch.equal(d.owner.cpu()[draft_slots], 40 * 64 + torch.arange(16))
        final = d.pool.cpu()
        for s in draft_slots:
            start = offsets[s]
            assert torch.equal(final[start:start + SIZES[3]], payload[start:start + SIZES[3]])
        after = d.owner.cpu()
        changed = targets[(after[targets] // 64) != (original[targets] // 64)]
        assert torch.equal(physical_rate[changed].unique(), torch.arange(4))
        assert (d.state[3][original[changed].long()] < 0).all()
        assert (d.generation[changed] != 0).all()
        assert torch.equal(d.rates.cpu()[after[targets].long()], physical_rate[targets])
        for s in changed:
            disk = d.worker.disk_extents[after[s]]
            start = offsets[s]
            assert torch.equal(final[start:start + disk.numel()], disk)
        d.init()
        d.check()
        assert torch.equal(d.owner.cpu(), original)


def _project(source, planes, weights, dtype):
    # Fix every addition's order so CPU and GPU use the same FP32 operations.
    x = source.to(dtype).float().unsqueeze(1)
    up, gate, down = planes.to(dtype).float().unbind(2)
    values = (x * up) * (x * gate).clamp_min(0) * down * weights.unsqueeze(2)
    result = values[:, 0]
    for i in range(1, weights.shape[1]):
        result = result + values[:, i]
    return result.to(dtype)


def _metrics(actual, expected, case):
    x, y = actual.cpu().double(), expected.double()
    diff = (x - y).abs()
    direction = (x / x.norm() - y / y.norm()).square().sum()
    kl = (y.softmax(-1) * (y.log_softmax(-1) - x.log_softmax(-1))).sum(-1)
    print(case, f"max_abs_err={diff.max().item()} rel_err={(diff / y.abs().clamp_min(1e-30)).max().item()}",
          f"cosine={(1 - direction / 2).item()} kl={kl.max().item()}")
    assert y.isfinite().all() and y.count_nonzero()
    i = diff.argmax()
    if diff.max() > 0:
        print(f"index={i} actual={x.flatten()[i]} expected={y.flatten()[i]}")


def _exact(actual, expected, case):
    _metrics(actual, expected, case)
    if not torch.equal(actual.cpu().view(torch.uint8), expected.contiguous().view(torch.uint8)):
        pytest.fail(case)


@pytest.mark.parametrize("classes", [4, 8])
def test_graph_payload_parity(kernel_mod, classes):
    if classes == 4:
        d = directory(kernel_mod, capacity=96)
    else:
        sizes = tuple(12288 * (r + 1) for r in range(classes))
        rates = torch.arange(64).repeat(40, 1) % classes
        d = Directory(kernel_mod, rates, 96 * max(sizes) + 40 * 3 * sum(sizes), 96, shared=True,
                      draft=False, sizes=sizes, decayed=True, reuse=True)
    layer = 37
    gen = torch.Generator().manual_seed(411214)
    with d.live() as stream:
        # Reference reads the original host extents in logical expert order.
        disk = d.worker.disk_extents[layer * 64:(layer + 1) * 64]
        ref = torch.stack([p.view(torch.float32).view(3, -1)[:, :32] for p in disk])
        offsets = torch.arange(32, device="cuda")
        values = d.pool.view(torch.float32)
        for rows in (1, 4, 8, 9, 12, 16, 17, 32, 48, 64):
            x = torch.randn(rows, 32, generator=gen)
            w = torch.rand(rows, 6, generator=gen).softmax(-1)
            source, weights = x.cuda(), w.cuda()
            ids = torch.zeros((rows, 6), device="cuda", dtype=torch.int32)
            mapped, scores = torch.empty_like(ids), torch.empty_like(weights)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream, capture_error_mode="thread_local"):
                tiles = []
                for start in range(0, rows, 16):
                    span = slice(start, start + 16)
                    d.demand(layer, ids[span], weights[span], mapped[span], scores[span])
                    d.wait(layer)
                    e = mapped[span].long()
                    ptr = torch.stack((d.gate[2 * e], d.gate[2 * e + 1], d.down[e]), -1)
                    tiles.append(values[ptr.unsqueeze(3) + offsets])
                planes = torch.cat(tiles)
                outputs = [_project(source, planes, scores, dtype) for dtype in (torch.float32, torch.bfloat16)]
            for step, shift in enumerate((32, 32, 13, 45, 32)):
                chosen = (torch.arange(rows * 6, dtype=torch.int32).view(rows, 6) + shift) % 64
                ids.copy_(chosen)
                before = len(d.worker.commands_seen)
                graph.replay()
                stream.synchronize()
                d.worker.wait_idle()
                assert torch.equal(mapped.cpu(), chosen) and torch.equal(scores.cpu().view(torch.int32), w.view(torch.int32))
                if rows == 1 and step == 1:
                    assert len(d.worker.commands_seen) == before
                original = ref[chosen.long()]
                assert torch.equal(planes.cpu().view(torch.uint8), original.view(torch.uint8))
                for y in outputs:
                    expected = _project(x, original, w, y.dtype)
                    _exact(y, expected, f"rows={rows} replay={step} dtype={y.dtype}")
                d.check()
            graph.reset()


@pytest.mark.parametrize("classes", [4, 8])
def test_scan(kernel_mod, kernel_cache_dir, request, classes):
    from pathlib import Path

    from torch.utils.cpp_extension import load

    here = Path(__file__).resolve()
    scan = load(
        "rate_slab_scan", [str(here.with_name("rate_slab_scan.cu"))], build_directory=str(kernel_cache_dir),
        extra_include_paths=[str(here.parents[2] / "hyperflare_recipes/components/tiered_moe_kernel/csrc")],
        extra_cuda_cflags=["-O3", "--use_fast_math"],
    ).scan
    rates = torch.arange(40 * 384).view(40, 384) % classes
    sizes = tuple(4096 * (r + 1) for r in range(classes))
    capacity, per_class = 96, 8000 // classes
    d = Directory(kernel_mod, rates, capacity * max(sizes) + per_class * sum(sizes), capacity,
                  shared=True, draft=False, sizes=sizes)
    with d.live() as stream:
        limits = d.begin.tolist()
        assert limits == [per_class * r for r in range(classes + 1)]
        clock = 4096
        gen = torch.Generator().manual_seed(773)
        freq = torch.rand(rates.numel(), generator=gen) * 12 + 1
        last = torch.randint(10, clock, freq.shape, generator=gen)
        expected = []
        history, used, pin, ticket = d.state[12], d.state[14], d.state[15], d.state[16]
        unpack = d.canon[5]
        for lo, hi in zip(limits, limits[1:]):
            slots = d.slots[lo:hi].long().cpu()
            owner = d.owner.cpu()[slots].long()
            freq[owner[-4:]] = 0
            last[owner[-4:]] = 9
            pin[slots[-1]] = clock
            ticket[slots[-2]] = 5
            unpack[slots[-3]] = 1
            age = (clock - last[owner]).float() / 40
            scores = (freq[owner] * torch.exp2(-age / 1024) + 0.02) / (1 + age)
            scores[-3:] = torch.inf
            scores[owner < 96] = torch.inf
            expected.extend(slots[scores.argsort(stable=True)[:8]].tolist())
            used[slots.cuda()] = last[owner].cuda()
        history[1].view(torch.float32).copy_(freq)
        history[2].copy_(last)
        result = d.slabs[-128:].view(torch.int32).view(-1, 4)[:classes * 8, 0]
        d.meta[7] = clock - 1
        ids = torch.arange(96, device="cuda", dtype=torch.int32).view(16, 6)
        args = (d.slabs, history, used, pin, ticket, unpack, d.meta, d.state[3], ids, classes)
        scan(*args)
        assert result.tolist() == expected
        graph = torch.cuda.CUDAGraph()
        loops = 128
        with torch.cuda.graph(graph, stream=stream, capture_error_mode="thread_local"):
            for _ in range(loops):
                scan(*args)
        for _ in range(8):
            graph.replay()
        events = [torch.cuda.Event(enable_timing=True) for _ in range(33)]
        for event in events:
            event.record()
            graph.replay()
        stream.synchronize()
        times = sorted(a.elapsed_time(b) * 1000 / loops for a, b in zip(events, events[1:]))
        us = (times[15] + times[16]) / 2
        assert result.tolist() == expected
        print(f"winners={expected} batch_min_us={times[0]} batch_max_us={times[-1]} scan_us={us} est_40L_ms={us*0.04}")
        request.node.user_properties.extend([("scan_us", us), ("est_40L_ms", us * 0.04)])
        if torch.cuda.get_device_capability() == (12, 0):
            assert us < 10 and us * 0.04 < 0.4


@pytest.mark.parametrize("rows,conflict", [(1, False), (8, False), (16, False), (16, True)])
def test_saved_slab_reservations(kernel_mod, rows, conflict):
    """Mix permanent and passing copies, crossing warp and circular-buffer boundaries."""
    sizes = (12288, 24576, 36864, 49152)
    rates = torch.arange(384).repeat(4, 1) % len(sizes)
    capacity = 96
    d = Directory(kernel_mod, rates, capacity * max(sizes) + 24 * sum(sizes), capacity,
                  shared=True, draft=False, sizes=sizes, decayed=True, refill=True, saved=True)
    d.active[5] = torch.zeros((2, capacity), dtype=torch.uint8, device="cuda")
    layer = 1
    base = d.experts * layer
    with d.live() as stream:
        table = d.groups
        choices = table[layer, :4, 1:].view(4, 4, 2)
        # Give each class four candidates. The first is stale, the second
        # pinned, and the last two are usable in their listed order.
        residents = d.state[3][base:base + 16].view(4, 4).T.long()
        assert (residents >= 0).all()
        saved = choices.view(torch.int32)
        saved[:, :, 0] = residents
        saved[:, :, 1] = d.owner[residents]
        choices[:, :, 1] = d.generation[residents]
        choices[:, 0, 1] += 1
        d.state[15][residents[:, 1]] = 1 << 62
        start = d.meta[5].item()
        assert d.meta[6].item() == capacity
        d.meta[8] = capacity - 3
        if conflict:
            d.state[15][start + capacity - 3] = 1 << 62
        # Reserve the final completion index first. A split tail must wrap.
        half = d.state[1].numel() // 2
        d.meta[11] = (d.meta[11] & ~0xffffffff) | (half - 1)
        ids = torch.arange(128, 128 + 6 * rows, dtype=torch.int32, device="cuda").view(rows, 6)
        heats = d.state[12][1].view(torch.float32)
        ids = ids.flip(0).contiguous()
        heats[base + ids.flatten()[::2].long()] = 5
        weights = torch.full_like(ids, 1.0 / 6, dtype=torch.float32)
        mapped, scores = torch.empty_like(ids), torch.empty_like(weights)
        before = len(d.worker.commands_seen)
        d.demand(layer, ids, weights, mapped, scores)
        stream.synchronize()
        d.worker.wait_idle()
        count = d.active[0].item()
        assert count == ids.numel()
        experts = d.active[1][:count].long().cpu()
        slots = d.active[2][:count].long().cpu()
        assert torch.equal(experts, ids.flatten().cpu())
        assert slots.unique().numel() == count
        assert d.active[5][0, :count].tolist() == [1] * (count - 1) + [2]
        assert d.active[5][1, :count].tolist() == [0] * (count - 1) + [1]
        assert len(d.worker.commands_seen) == before + count + 1
        assert d.active[3][:count].tolist() == [(half - 1 + i) % half for i in range(count)]
        assert torch.equal(d.generation[slots].cpu(), d.active[4][:count].cpu())
        expected = [row[2:] for row in residents.tolist()]
        cursor = capacity - 3 + int(conflict)
        for expert, slot in zip(experts.tolist(), slots.tolist(), strict=True):
            available = expected[expert % 4]
            if not expert % 2 and available:
                assert slot == available.pop(0)
                assert d.owner[slot].item() == base + expert
            else:
                assert slot == start + cursor % capacity
                cursor += 1
        assert d.meta[8].item() == cursor
        d.wait(layer)
        stream.synchronize()
        d.worker.wait_idle()
        assert torch.equal(mapped, ids) and torch.equal(weights, scores)
        payload = d.pool.cpu()
        for expert, slot in zip(experts.tolist(), slots.tolist(), strict=True):
            extent = d.worker.disk_extents[base + expert]
            offset = d.vo[slot].item()
            assert torch.equal(payload[offset:offset + extent.numel()], extent)
            assert d.state[3][base + expert].item() == (slot if slot < start else -1)
        assert (d.owner[residents[:, :2]] == torch.arange(base, base + 8, device="cuda").view(2, 4).T).all()
        d.check()


@pytest.mark.parametrize("rows", [1, 9, 16])
def test_saved_single_request(kernel_mod, rows):
    rates = torch.arange(384).repeat(4, 1) % 4
    d = Directory(kernel_mod, rates, 96 * max(SIZES) + 24 * sum(SIZES), 96,
                  shared=True, draft=False, decayed=True, refill=True, saved=True)
    d.active[5] = torch.zeros((2, 96), dtype=torch.uint8, device="cuda")
    with d.live() as stream:
        ids = torch.tensor([192, 4, 3, 0, 2, 1], device="cuda", dtype=torch.int32).repeat(rows, 1)
        scores = torch.full_like(ids, 1 / 6, dtype=torch.float32)
        before = len(d.worker.commands_seen)
        d.demand(0, ids, scores, torch.empty_like(ids), torch.empty_like(scores))
        stream.synchronize()
        d.worker.wait_idle()
        assert d.active[0].item() == 6
        assert torch.equal(d.active[1][:6], ids[0])
        assert len(d.worker.commands_seen) == before + 1
        assert d.active[5][:, 0].tolist() == [1, 0]
        d.wait(0)
        d.check()


def test_batch_reservations_and_wait(kernel_mod):
    d = directory(kernel_mod)
    with d.live() as stream:
        slots = d.slots[:d.begin[1].item()].long()
        hit = d.state[3][0].item()
        left = slots[slots != hit]
        free, busy, unpack = left[-3:].tolist()
        d.state[15][left[:-3]] = 1 << 62
        d.state[16][busy] = 1
        d.canon[5][unpack] = 1
        # The live hit appears after two admissions. Only one victim is eligible.
        d.state[12][0, 32:41:4] = 2
        old = d.owner[free].item()
        d.submit(0, [32, 36, 0, 32])
        stream.synchronize()
        d.worker.wait_idle()
        assert d.active[0].item() == 3
        ids = d.active[1][:3].tolist()
        slots = dict(zip(ids, d.active[2][:3].tolist(), strict=True))
        assert slots[0] == hit and slots[32] == free and slots[36] >= d.meta[5].item()
        assert d.state[3][old].item() == d.state[3][32].item() == -1
        assert d.owner[free].item() == 32 and d.state[5][32].item() == free
        i = ids.index(32)
        cookie = d.active[4][i].item()
        assert d.generation[free].item() == cookie
        d.active[4][i] = cookie - 1
        d.wait(0)
        assert d.active[2][i].item() == -1 and d.owner[free].item() == 32
        assert d.state[3][32].item() == -1
        d.active[2][i], d.active[4][i] = free, cookie
        d.wait(0)
        assert d.state[3][32].item() == free
        d.state[16][busy] = -1
        d.canon[5][unpack] = 0
        d.check()

        d.submit(0, [40])
        stream.synchronize()
        d.worker.wait_idle()
        s, ticket = d.active[2][0].item(), d.active[3][0].item()
        assert 0 <= s < d.meta[5].item() and ticket >= 0
        d.state[1][ticket] = -(1 << 63)
        d.wait(0)
        assert d.active[2][0].item() == -1 and d.state[3][40].item() == -1
        assert d.owner[s].item() == d.state[13][s].item() == -1
        d.check()


@pytest.mark.parametrize("classes", [1, 4, 8])
def test_unclaimed_slab_completion(kernel_mod, classes):
    sizes = tuple(4096 * (r + 1) for r in range(classes))
    rates = torch.arange(64).repeat(8, 1) % classes
    d = Directory(kernel_mod, rates, 32 * max(sizes) + 8 * sum(sizes), 32,
                  shared=True, draft=False, sizes=sizes)
    with d.live() as stream:
        # Leave an actual H2D reservation for the directory to retire without a routed wait.
        idx = 64 + 31
        d.state[12][0, idx] = 1
        d.submit(1, [31])
        stream.synchronize()
        d.worker.wait_idle()
        slot = d.state[5][idx].item()
        assert 0 <= slot < d.meta[5].item()
        pending = d.slabs[:5].view(torch.int32)[9]
        assert pending.item() == -1
        pending.fill_(idx)
        before = len(d.worker.commands_seen)
        d.visit(0, [])
        assert pending.item() == -1 and d.state[3][idx].item() == slot
        _, slots = d.visit(1, [31, 31])
        assert slots.tolist() == [slot] and len(d.worker.commands_seen) == before
        offset = d.vo[slot].item()
        data = d.worker.disk_extents[idx]
        assert torch.equal(d.pool[offset:offset + len(data)].cpu(), data)
        d.check()


def test_incomplete_backing(kernel_mod):
    import struct

    d = directory(kernel_mod)
    with _running(d.worker, d.control):
        struct.pack_into("<Q", d.worker.host_buf, 40, d.worker.host_pool.numel() - 1)
        d.init(expected_status=14)
        assert not d.worker.commands_seen
        assert (d.state[3] == -1).all()


@pytest.mark.parametrize("split", [False, True])
def test_single_pass_migrated_weights(kernel_mod, tmp_path, split):
    from hyperflare_recipes.components.tiered_moe.trellis import PreparedTrellisExperts
    from tests.components.test_trellis_projection import check_rows, sidecar
    from tests.components.trellis_projection_reference import E, fixture, reference

    data = fixture()
    sizes = tuple(s * 180 for s in SIZES)
    pool = torch.from_numpy(data.pool).view(torch.uint8)
    banks = pool.pin_memory().split(sizes)
    rates = torch.from_numpy(data.rates).repeat(2, 1)
    disk = [banks[r] for r in rates.flatten().tolist()]
    d = Directory(kernel_mod, rates, 96 * max(sizes) + 12 * sum(sizes), 96, shared=True, draft=False,
                  sizes=sizes, disk=disk)
    if split:
        d.active[5] = d.active[5].new_zeros((2, d.capacity))
    with d.live() as stream:
        resident, moving = sidecar(data, torch), sidecar(data, torch)
        moving.w13_stream = moving.w2_stream = d.pool.view(torch.int32)
        moving.w13_expert_base_upload = d.gate
        moving.w2_expert_base = d.down
        live = torch.tensor([d.pool.nbytes], device="cuda", dtype=torch.int64)
        snapshot = torch.empty_like(d.gate), torch.empty_like(d.down), torch.empty(
            (E, 8), dtype=torch.int64, device="cuda",
        )
        prior = d.owner.cpu()
        d.visit(1, [20, 21])
        for rows in (1, 4, 8, 16, 32, 64):
            wave = min(16, rows)
            static = PreparedTrellisExperts(resident, wave, str(tmp_path))
            dynamic = PreparedTrellisExperts(moving, wave, str(tmp_path), pool_bytes=live)
            x = torch.from_numpy(data.source[:wave]).to("cuda", torch.bfloat16)
            w = torch.from_numpy(data.weights[:wave]).cuda()
            ids = torch.arange(80, 86, dtype=torch.int32, device="cuda").repeat(wave, 1)
            mapped, scores = torch.empty_like(ids), torch.empty_like(w)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream, capture_error_mode="thread_local"):
                d.demand(1, ids, w, mapped, scores)
                kernel_mod.tiered_moe_arrivals(
                    d.meta, *d.state[:2], *d.active, d.canon[5], d.vo, d.rates, d.sizes, live, *snapshot, 1,
                )
                arrived = dynamic(x, mapped, scores, arrivals=snapshot)
                d.wait(1)
                bound = dynamic(x, mapped, scores)
            for step in range(max(2, rows // wave)):
                if rows == 1 and step == 1:
                    # Turn the passing ring once to force admission on the next demand.
                    d.visit(0, list(range(160, 256)))
                if rows > 1:
                    ids.add_(step + 1)
                expected = static(x, ids, w)
                stream.synchronize()
                start = len(d.worker.commands_seen)
                graph.replay()
                stream.synchronize()
                d.worker.wait_idle()
                if rows == 1 and not step:
                    transfers = d.worker.commands_seen[start:]
                    assert len(transfers) == 6 + int(split)
                    assert (snapshot[2][:, 0] == 4).sum().item() == int(split)
                    if split:
                        gate, down = transfers[-2:]
                        assert gate[1] == down[1] == E + 85
                        assert gate[4] == 2 * down[4] and gate[4] + down[4] == disk[E + 85].numel()
                        assert gate[2] + gate[4] == down[2] and gate[3] + gate[4] == down[3]
                assert torch.equal(arrived, bound) and torch.equal(bound, expected)
                oracle = reference(data, ids.cpu().numpy(), w.cpu().numpy())
                check_rows(arrived.float().cpu().numpy(), oracle)
                _metrics(arrived, torch.from_numpy(oracle), f"trellis rows={rows} step={step}")
                d.check()
            if rows == 1:
                slots = d.state[3][E + 80:E + 86].cpu().long()
                assert (slots >= 0).all() and (prior[slots] < E).all()
            graph.reset()


@pytest.mark.skipif(not os.environ.get("FLARE_DS41_SNAPSHOT"), reason="requires the DS41 TrellisMX checkpoint")
def test_cross_layer_draft_checkpoint(tmp_path):
    torch.multiprocessing.spawn(harness._tiered_draft_checkpoint, args=(tmp_path, True), nprocs=1)


@pytest.mark.skipif(not os.environ.get("FLARE_MOE_RATE_TRACE"), reason="requires a recorded 40-layer trace")
@pytest.mark.parametrize("width", [8, 16])
def test_recorded_transfers(kernel_mod, width):
    import numpy as np

    trace = np.load(os.environ["FLARE_MOE_RATE_TRACE"])
    rates = torch.from_numpy(trace["rates"])
    steps = torch.from_numpy(np.ascontiguousarray(trace[f"ids{width}"])).cuda()
    assert rates.shape == (40, 384) and steps.shape[1:] == (40, width, 6)

    def replay(shared):
        # Scale every extent and the byte budget together. Preserve the slot IDs
        # and their rates, including the 96-entry bypass ring and 128 draft loans.
        d = Directory(kernel_mod, rates, int(trace["pool"]) // 180, 96, shared=shared, draft=True)
        d.order[:40].copy_(torch.from_numpy(trace["order"]))
        d.weights.copy_(torch.from_numpy(trace["weights"]))
        with d.live() as stream:
            if not shared:
                refs = d.meta[16 + 20 * 41:][:128] & 0xffffffff
                loans = torch.where(torch.isin(d.state[3].long(), refs))[0]
                assert loans.numel() == 128 and (d.rates[loans] == 3).all()
                d.state[3][loans] = -1
                d.state[12][0, loans] = 0
                d.state[13][refs] = -1
                d.state[15][refs] = 1 << 62
            assert torch.equal(torch.where(d.state[3].cpu() >= 0)[0], torch.from_numpy(np.sort(trace["init"])))
            start = len(d.worker.commands_seen)
            ids = torch.empty_like(steps[0])
            scores = torch.ones_like(ids[0], dtype=torch.float32)
            out, weights = torch.empty_like(ids[0]), torch.empty_like(scores)
            empty = torch.full((1, 1), -1, device="cuda", dtype=torch.int32)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream, capture_error_mode="thread_local"):
                d.submit(40, empty)
                for layer in range(40):
                    d.demand(layer, ids[layer], scores, out, weights)
                    d.wait(layer)
            for row in steps:
                ids.copy_(row)
                graph.replay()
            stream.synchronize()
            d.worker.wait_idle()
            d.check()
            commands = d.worker.commands_seen[start:]
            assert all(c[0] == harness.OPCODE_HOST_TO_DEV for c in commands)
            counts = np.bincount([SIZES.index(c[-1]) for c in commands], minlength=4)
            policy = "global_decay" if shared else "fit_pass"
            expected = trace[f"{policy}{width}"]
            np.testing.assert_array_equal(counts, expected[:4])
            assert d.state[12][4].sum() == expected[4]
            total = sum(c[-1] for c in commands)
            print(f"{policy} width={width} transfers={len(commands)} bytes={total}")
            return total

    local = replay(False)
    assert 0 < replay(True) < local


def test_tiled_after_migration(kernel_mod):
    d = directory(kernel_mod)
    with d.live() as stream:
        layer = 39
        initial = d.owner.cpu()
        base = layer * d.experts
        d.state[12][0, base + 32:base + 36] = 1
        _, slots = d.visit(layer, [32, 33, 34, 35, 36])
        assert (initial[slots[:4]] // d.experts != layer).all()
        assert slots[4] == d.meta[5]
        owners = d.owner.clone()
        routes = torch.tensor([[32, 33, 34, 35, 38]], device="cuda", dtype=torch.int32)
        weights = torch.ones_like(routes, dtype=torch.float32)
        hit_ids, hit_weights = torch.empty_like(routes), torch.empty_like(weights)
        cold_ids, cold_weights = torch.empty_like(routes), torch.empty_like(weights)

        def zeros(n, dtype=torch.int32):
            return torch.zeros(n, device="cuda", dtype=dtype)

        wave = 32
        scratch = [zeros(64), zeros(1), zeros(64), zeros(64), zeros(64, torch.int64), zeros(64)]
        commands = zeros(64, torch.uint8)
        bindings = [d.vo, d.ro, d.rates, d.sizes, d.gate, d.down]
        kernel_mod.tiered_moe_trellis_tiled_plan(
            *d.state, routes, weights, None, hit_ids, hit_weights, *scratch, *bindings,
            layer, d.experts, wave, *d.canon, commands, 0, d.expected,
        )
        kernel_mod.tiered_moe_trellis_tiled_wave_prepare(
            *d.state[:7], *d.state[13:], routes, weights, None, cold_ids, cold_weights,
            zeros(1), *d.active[:3], *scratch, *bindings, layer, d.experts, 0, wave,
            *d.canon[:3], *d.canon[4:], commands, None, None, 0, 0, 0, d.expected,
        )
        stream.synchronize()
        d.worker.wait_idle()
        assert hit_ids.tolist() == [[32, 33, 34, 35, -1]]
        assert cold_ids.tolist() == [[-1, -1, -1, -1, 38]]
        assert torch.equal(d.owner, owners)
        assert torch.equal(d.gate[64:72:2] * 4, d.vo[slots[:4]])
        assert d.gate[76] * 4 == d.vo[slots[4]]
        before = len(d.worker.commands_seen)
        d.visit(layer, [36])
        assert len(d.worker.commands_seen) == before + 1
        d.check()


@pytest.mark.skipif(not os.environ.get("FLARE_DS41_SNAPSHOT"), reason="requires the DS41 TrellisMX checkpoint")
@pytest.mark.parametrize("shared", [False, True])
def test_wide_trellis_checkpoint(tmp_path, shared):
    torch.multiprocessing.spawn(_wide_checkpoint, args=(tmp_path, shared), nprocs=1)


@pytest.mark.skipif(not os.environ.get("FLARE_DS41_SNAPSHOT"), reason="requires the DS41 TrellisMX checkpoint")
def test_tp2_wide_trellis_checkpoint(tmp_path):
    """Both ranks must finish forced misses and match the tiled projection on their own shard."""
    if torch.cuda.device_count() < 2 or any(torch.cuda.get_device_capability(i) != (12, 0) for i in range(2)):
        pytest.skip("requires two SM120 GPUs")
    if not torch.distributed.is_gloo_available():
        pytest.skip("requires Gloo for layout agreement")
    torch.multiprocessing.spawn(_wide_tp2, args=(tmp_path,), nprocs=2)


def _wide_tp2(rank, tmp_path):
    import torch.distributed as dist

    dist.init_process_group("gloo", rank=rank, world_size=2, init_method=(tmp_path / "rendezvous").as_uri())
    try:
        _wide_checkpoint(rank, tmp_path, True, group=dist.group.WORLD)
    finally:
        dist.destroy_process_group()


def _wide_checkpoint(rank, tmp_path, shared, group=None):
    from ignition.preparation.core_storage import CoreStorage

    from hyperflare_recipes.components.tiered_moe.packer import TieredExpertExtentPacker, TieredMoeConfig
    from hyperflare_recipes.components.tiered_moe.runtime import TieredMoeRuntime
    from hyperflare_recipes.recipes.deepseek41.trellismx import (
        ds41_inline_csf_options,
        load_trellismx_layer_payload,
        resolve_trellismx_source,
    )

    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    world = 1 if group is None else torch.distributed.get_world_size(group)
    local = 2304 // world
    kernels = tmp_path / "kernels"
    cfg = TieredMoeConfig(
        num_layers=1, num_experts=384, hidden_size=5120, intermediate_size=local, top_k=6,
        extents_dir=tmp_path / f"extents-{rank}", s_active_decode=96, s_active_prefill=96,
        rank=rank, world_size=world, derived_scales=world == 2,
        cross_layer_slabs=shared, decayed_eviction=True, grouped_demand=True, resident_first=True,
        concurrent_wait=True, fuse_trellis_experts=True, single_pass_trellis_experts=True, request_before_shared=True,
    )
    source = resolve_trellismx_source(os.environ["FLARE_DS41_SNAPSHOT"], world_size=world, num_layers=1)
    packer = TieredExpertExtentPacker(cfg, group=group, kernel_cache=kernels)
    storage = CoreStorage(device=rank)
    try:
        with storage:
            with storage.transient():
                packer.ingest_trellismx_layer(
                    0, lambda layer, streams: load_trellismx_layer_payload(source, layer, streams, rank=rank),
                    global_intermediate_size=2304, swiglu_limit=10.0, device=device,
                    manifest_sha256=source.manifest_sha256, options=ds41_inline_csf_options(local_intermediate=local),
                )
            rt = TieredMoeRuntime(
                cfg, packer, router_weights=(), device=device, kernel_cache=kernels, core_storage=None,
            )
            try:
                if group is not None:
                    rt.layout.validate_rank_layout(
                        packer.expert_rates_cpu, world, group,
                        layer_weights=rt.layer_weights, priority_order=rt.priority_order,
                    )
                _wide_replay(rt)
            finally:
                rt.close()
    finally:
        packer.close()
        storage.close()


def _wide_replay(rt):
    from dataclasses import replace
    import struct

    from ignition.preparation.scratch import ScratchArena
    from ignition.preparation.tuning import RecordedPreparationSession

    from hyperflare_recipes.components.tiered_moe.experts import PreparedTieredRoutedExperts

    cfg, device = rt.config, rt.device
    gen = torch.Generator(device=device).manual_seed(1214)
    x = torch.randn(64, 5120, dtype=torch.bfloat16, device=device, generator=gen)
    ids = torch.arange(384, device=device, dtype=torch.int32).view(64, 6)
    weights = torch.rand(ids.shape, device=device, generator=gen).softmax(-1)
    valid = torch.tensor([64], dtype=torch.int32, device=device)
    arena = ScratchArena(device, overlap=True)
    with RecordedPreparationSession(
        device=device, checkpoint="ds41", workload_schema="trellis", numerical_policy="checkpoint",
        compile_workers=1, autotune_effort="off",
    ) as session:
        session.register_scratch(arena)
        ops = []
        for name in ("tiled", "wide"):
            rt.config = replace(cfg, single_pass_trellis_experts=False) if name == "tiled" else cfg
            ops.append(PreparedTieredRoutedExperts(
                x, rt, 0, ids, weights, torch.empty_like(x), session=session, name=name, workspace=arena,
            ).functional(session=session))
        session.tune(show_progress=False)
        arena.release_preparation()
        assert not ops[0].request_before_shared and ops[1].request_before_shared
        graphs = []
        for op in (ops[0], torch.compile(ops[1], fullgraph=True, dynamic=False)):
            op(x, ids, weights, num_valid_tokens=valid)
            graph = torch.cuda.CUDAGraph()
            with session.capture(), torch.cuda.graph(graph, capture_error_mode="thread_local"):
                output = op(x, ids, weights, num_valid_tokens=valid)
            graphs.append((graph, output))

    rt.build_startup_tuning_graph(
        stream=torch.cuda.Stream(device=device), graph_pool=None, core_storage=None, serving_graph_names=("wide",),
    )
    blobs = [torch.from_file(str(p), size=p.stat().st_size, dtype=torch.uint8) for p in rt.seg_paths]
    disk = [blobs[s][p:p + n] for s, _, p, n in struct.iter_unpack("<IIQQ", rt.dir_path.read_bytes())]
    worker = harness._VarRateHostTransferWorker(
        control=rt.control_region, device_pool=rt.device_pool, device_completions=rt.device_completions,
        disk_extents=disk, host_pool_bytes=rt.layout.total_model_bytes, ring_capacity=cfg.ring_capacity,
        completion_slots=cfg.completion_slots,
    )
    worker.start()
    try:
        rt._init_graph.replay()
        torch.cuda.synchronize(device)
        assert rt.init_status.item() == 0 and rt.dir_meta[5:7].tolist() == [0, 96]
        for rows in (64, 32, 48, 17, 0, 16, 64):
            valid.fill_(rows)
            ids.copy_(ids.flip(0))
            for graph, output in graphs:
                before = len(worker.commands_seen)
                rt.device_pool.fill_(165)
                output.fill_(float("nan"))
                graph.replay()
                torch.cuda.synchronize(device)
                worker.wait_idle()
                if rows in (32, 48, 64):
                    assert len(worker.commands_seen) - before == rows * cfg.top_k
                assert not output[rows:].count_nonzero()
                assert not (rt.inflight_slot >= 0).any() and not (rt.vram_slot_comp >= 0).any()
            if rows:
                _exact(graphs[1][1], graphs[0][1].cpu(), f"wide rows={rows}")
        for graph, _ in graphs:
            graph.reset()
    finally:
        worker.stop()
