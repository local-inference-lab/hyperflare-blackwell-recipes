# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CUDA test for resident expert slots that move between layers.

Every expert the planner hands to a consumer is copied out of the device pool on the
consumer's own stream, so a binding published before its transfer finished is visible.
The host worker clears each destination and copies it in two delayed halves.
"""

from __future__ import annotations

import os
import random
import struct
import threading
import time

import pytest
import torch

if os.environ.get("FLARE_RUN_CUDA_TESTS") != "1":
    pytest.skip("set FLARE_RUN_CUDA_TESTS=1 to run CUDA slot-sharing tests", allow_module_level=True)

from hyperflare_recipes.components.tiered_moe_kernel import initialize as init_tiered_kernel
from tests.components.test_tiered_moe_offload_cuda import (
    CMD_FMT, OPCODE_DISK_TO_DEV, OPCODE_DISK_TO_HOST, OPCODE_HOST_TO_DEV, _alloc_varrate_harness, _VarRateHostTransferWorker,
)

LAYERS, EXPERTS, ACTIVE, WAVE = 3, 16, 8, 4
RATE_BYTES = [12288, 24576]
SLOTS = 6  # persistent slots of each size
EPOCH, SCALE, UNSEEN = 1 << 20, 256, -(1 << 31)  # score constants of csrc/expert_pool.cuh


@pytest.fixture(scope="module")
def kernel_cache_dir(tmp_path_factory):
    return tmp_path_factory.mktemp("slot_sharing_kernel_cache")


@pytest.fixture(scope="module")
def kernel_mod(kernel_cache_dir):
    return init_tiered_kernel(kernel_cache_dir)


class _SlowWorker(_VarRateHostTransferWorker):
    """Clear the destination, copy it in two halves with a delay, then signal."""

    delay = 0.0
    device_copies = 0
    fail = False
    hold = False

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.started, self.release = threading.Event(), threading.Event()

    def _run(self) -> None:
        torch.cuda.set_device(self.device)
        stream = torch.cuda.Stream(device=self.device)
        pool = self.device_pool.view(-1)
        head = 0
        while not self._stop.is_set():
            (tail,) = struct.unpack_from("<Q", self.host_buf, 64)
            if head == tail:
                time.sleep(0.0001)
                continue
            fields = struct.unpack_from(CMD_FMT, self.host_buf, 256 + (head & (self.ring_capacity - 1)) * 64)
            opcode, _, extent, slot, host, dev, size, _, signal, _ = fields
            if opcode == OPCODE_DISK_TO_HOST:
                self.host_pool[host : host + size].copy_(self.disk_extents[extent][:size])
            elif opcode in (OPCODE_HOST_TO_DEV, OPCODE_DISK_TO_DEV):
                src = self.host_pool[host : host + size] if opcode == OPCODE_HOST_TO_DEV else self.disk_extents[extent][:size]
                half = size // 2
                with torch.cuda.stream(stream):
                    pool[dev : dev + size].zero_()
                    pool[dev : dev + half].copy_(src[:half], non_blocking=True)
                    stream.synchronize()
                    self.started.set()
                    while self.hold and not self.release.wait(0.001):
                        if self._stop.is_set():
                            return
                    time.sleep(self.delay)
                    pool[dev + half : dev + size].copy_(src[half:], non_blocking=True)
                    stream.synchronize()
                self.device_copies += 1
            else:
                raise AssertionError(f"unexpected transfer {opcode}")
            self._signal_buf[0] = -(1 << 63) + signal if self.fail else signal
            with torch.cuda.stream(stream):
                self.device_completions[slot : slot + 1].copy_(self._signal_buf, non_blocking=True)
            stream.synchronize()
            head += 1
            struct.pack_into("<Q", self.host_buf, 128, head)


class _Harness:
    def __init__(self, mod, share: bool):
        self.mod, self.share, self.device = mod, share, torch.device("cuda:0")
        self.stream = torch.cuda.Stream(device=self.device)
        gen = torch.Generator().manual_seed(20261229)
        rates = [e % len(RATE_BYTES) for e in range(EXPERTS)] * LAYERS
        self.weights = [torch.randint(1, 255, (RATE_BYTES[r],), dtype=torch.uint8, generator=gen) for r in rates]
        pool_bytes = ACTIVE * max(RATE_BYTES) + SLOTS * sum(RATE_BYTES)
        (self.control, self.pool, status, layer_weights, order, self.vram_off, self.ram_off,
         self.state, self.canon, self.active) = _alloc_varrate_harness(
            device=self.device, L=LAYERS, E=EXPERTS, num_rates=len(RATE_BYTES),
            device_pool_bytes=pool_bytes, s_active=ACTIVE)
        self.rates = torch.tensor(rates, dtype=torch.int32, device=self.device)
        self.rate_bytes = torch.tensor(RATE_BYTES, dtype=torch.int64, device=self.device)
        self.expected = torch.zeros((512,), dtype=torch.int64, device=self.device)
        self.worker = _SlowWorker(
            control=self.control, device_pool=self.pool, device_completions=self.state[1],
            disk_extents=self.weights, host_pool_bytes=sum(RATE_BYTES[r] for r in rates))
        # With sharing on, the demand kernel waits on the device for its copies. Load the bind
        # kernel first: loading it behind that wait would hold the GIL the worker thread needs.
        bound = [torch.ones((n,), dtype=torch.int64, device=self.device) for n in (2 * EXPERTS, EXPERTS)]
        self._wait_for_inputs()
        with torch.cuda.stream(self.stream):
            self._bind(0, bound)
        self.stream.synchronize()
        assert not any(t.any() for t in bound)
        self.worker.start()
        self._wait_for_inputs()
        with torch.cuda.stream(self.stream):
            mod.tiered_moe_init_varrate(
                *self.state[:3], layer_weights, order, self.rates, self.rate_bytes, self.vram_off, self.ram_off,
                *self.state[3:], status, LAYERS, EXPERTS, len(RATE_BYTES),
                LAYERS * EXPERTS, LAYERS * EXPERTS, ACTIVE, ACTIVE,
                *self.canon, comp_slot_expected=self.expected, share_expert_slots=int(share))
        self.stream.synchronize()
        self.worker.wait_idle()
        assert status.item() == 0
        assert (int(self.state[14][0]) == -1) is share, "slot sharing is not in the requested state"
        self.start = self.layer_counts()
        assert min(self.start) > 0
        self.worker.device_copies = 0

    def _wait_for_inputs(self):
        """Tensors are filled on the default stream; finish those fills before kernels use them."""
        self.stream.wait_stream(torch.cuda.default_stream(self.device))

    def close(self):
        self.worker.stop()
        self.control.close()

    def resident(self) -> dict[int, int]:
        return {i: s for i, s in enumerate(self.state[3].cpu().tolist()) if s >= 0}

    def layer_counts(self) -> list[int]:
        return [sum(i // EXPERTS == layer for i in self.resident()) for layer in range(LAYERS)]

    def _bind(self, layer: int, tables):
        s, a = self.state, self.active
        self.mod.tiered_moe_wait_and_bind_p8(
            *s[:7], s[9], s[10], s[13], s[16], s[18], s[20], *a[:5],
            self.vram_off, self.rates, self.rate_bytes, *tables, layer, EXPERTS, *self.canon, a[5])

    def _snapshot(self, tables):
        return self.pool.clone(), tables[0].clone(), tables[1].clone()

    def _check(self, layer: int, experts, snapshot, what: str):
        pool, gate_up, down = (t.cpu() for t in snapshot)
        for e in experts:
            want = self.weights[layer * EXPERTS + e]
            third = want.numel() // 3
            for part, base in enumerate((gate_up[2 * e], gate_up[2 * e + 1], down[e])):
                got = pool[int(base) * 4 : int(base) * 4 + third]
                assert torch.equal(got, want[part * third : (part + 1) * third]), f"{what}: layer {layer} expert {e} part {part}"

    def tiled(self, layer: int, rows: list[list[int]]):
        """Plan and run every wave without a host sync, then check each consumer's view."""
        zeros = lambda n, t: torch.zeros((n,), dtype=t, device=self.device)
        ids = torch.tensor(rows, dtype=torch.int32, device=self.device)
        weights = torch.rand(ids.shape, device=self.device) + 0.1
        hit_ids, hit_weights = torch.full_like(ids, -1), torch.zeros_like(weights)
        cold, cold_count, flag = zeros(EXPERTS, torch.int32), zeros(1, torch.int32), zeros(1, torch.int32)
        wave = [torch.full((2 * WAVE,), -1, dtype=torch.int32, device=self.device) for _ in range(2)]
        wave += [zeros(2 * WAVE, torch.int64), torch.full((2 * WAVE,), -1, dtype=torch.int32, device=self.device)]
        wave_cmds = zeros(2 * WAVE, torch.uint8)
        tables = zeros(2 * EXPERTS, torch.int64), zeros(EXPERTS, torch.int64)
        s, c, views = self.state, self.canon, []
        self._wait_for_inputs()
        with torch.cuda.stream(self.stream):
            self.mod.tiered_moe_trellis_tiled_plan(
                *s, ids, weights, None, hit_ids, hit_weights, cold, cold_count, *wave,
                self.vram_off, self.ram_off, self.rates, self.rate_bytes, *tables,
                layer, EXPERTS, WAVE, *c, wave_cmds, comp_slot_expected=self.expected)
            first = self._snapshot(tables)
            hit_tables = tables[0].clone(), tables[1].clone()
            for w in range((EXPERTS + WAVE - 1) // WAVE):
                out_ids, out_weights = torch.full_like(ids, -1), torch.zeros_like(weights)
                self.mod.tiered_moe_trellis_tiled_wave_prepare(
                    *s[:7], *s[13:22], ids, weights, None, out_ids, out_weights, flag, *self.active[:3],
                    cold, cold_count, *wave, self.vram_off, self.ram_off, self.rates, self.rate_bytes, *tables,
                    layer, EXPERTS, w, WAVE, c[0], c[1], c[2], c[4], c[5], wave_cmds, comp_slot_expected=self.expected)
                views.append((out_ids, out_weights, self._snapshot(tables)))
            last = self._snapshot(hit_tables)
        self.stream.synchronize()
        hits = sorted({e for e in hit_ids.flatten().tolist() if e >= 0})
        self._check(layer, hits, first, "hit after plan")
        self._check(layer, hits, last, "hit after the last wave")
        seen, total = (hit_ids >= 0).int(), hit_weights.clone()
        for out_ids, out_weights, view in views:
            seen, total = seen + (out_ids >= 0).int(), total + out_weights
            assert torch.equal(out_ids[out_ids >= 0], ids[out_ids >= 0])
            self._check(layer, sorted({e for e in out_ids.flatten().tolist() if e >= 0}), view, "wave")
        assert (seen == 1).all(), "an expert was left out or used twice"
        assert torch.equal(total, weights)

    def direct(self, layer: int, rows: list[list[int]]):
        ids = torch.tensor(rows, dtype=torch.int32, device=self.device)
        weights = torch.rand(ids.shape, device=self.device) + 0.1
        out_ids, out_weights = torch.full_like(ids, -1), torch.zeros_like(weights)
        tables = (torch.zeros((2 * EXPERTS,), dtype=torch.int64, device=self.device),
                  torch.zeros((EXPERTS,), dtype=torch.int64, device=self.device))
        s, c, a = self.state, self.canon, self.active
        self._wait_for_inputs()
        with torch.cuda.stream(self.stream):
            self.mod.tiered_moe_demand_and_remap(
                *s, ids, weights, None, out_ids, out_weights, *a[:5], layer, EXPERTS, ACTIVE, -1, 0,
                *c, a[5], 0, 0, 0, self.expected, self.vram_off, self.ram_off, self.rates, self.rate_bytes,
                len(RATE_BYTES), 1)
            self._bind(layer, tables)
            view = self._snapshot(tables)
        self.stream.synchronize()
        assert torch.equal(out_ids, ids) and torch.equal(out_weights, weights)
        self._check(layer, sorted({e for row in rows for e in row}), view, "direct")

    def check_directory(self):
        self.worker.wait_idle()
        pool, offsets, owners = self.pool.cpu(), self.vram_off.cpu().tolist(), self.state[13].cpu().tolist()
        resident = self.resident()
        assert len(set(resident.values())) == len(resident) == sum(self.start)
        for i, slot in resident.items():
            assert owners[slot] == (i if self.share else i % EXPERTS)
            want = self.weights[i]
            assert torch.equal(pool[offsets[slot] : offsets[slot] + want.numel()], want)
        return resident


def _fault(cache_dir, fault):
    """Break one retained copy. The launch must fail; it may not continue without the expert."""
    h = _Harness(init_tiered_kernel(cache_dir), share=True)
    missing = next(e for e in range(EXPERTS) if e not in h.resident())
    rows = [[missing] * 3] * 16
    if fault == "direct":
        h.worker.fail = True
        run = lambda: h.direct(0, rows[:2])
    elif fault in ("cookie", "slot", "ticket"):
        def run():
            wait = h.mod.tiered_moe_trellis_tiled_wave_prepare

            def stale(*args, **kwargs):
                slots, tickets, cookies = args[27:30]
                target = {"cookie": cookies, "slot": slots, "ticket": tickets}[fault]
                target[0] += 1
                return wait(*args, **kwargs)

            h.mod = type("Kernels", (), {
                "tiered_moe_trellis_tiled_plan": staticmethod(h.mod.tiered_moe_trellis_tiled_plan),
                "tiered_moe_trellis_tiled_wave_prepare": staticmethod(stale)})
            h.tiled(0, rows)
    elif fault == "failed_copy":
        h.worker.fail = True
        run = lambda: h.tiled(0, rows)
    else:
        h.worker.hold = True
        stopper = threading.Thread(target=lambda: (h.worker.started.wait(30), h.worker.stop()))
        stopper.start()
        run = lambda: h.tiled(0, rows)
    with pytest.raises(RuntimeError, match=r"(?i)illegal instruction|unspecified launch failure|launch failed"):
        run()
    os._exit(17)  # the context is gone, so skip its teardown


@pytest.mark.parametrize("fault", ["cookie", "slot", "ticket", "failed_copy", "worker_stop", "direct"])
def test_broken_copy_fails_the_launch(kernel_cache_dir, kernel_mod, fault):
    # A device trap invalidates the CUDA context, so it needs its own process.
    import multiprocessing

    child = multiprocessing.get_context("spawn").Process(target=_fault, args=(kernel_cache_dir, fault))
    child.start()
    try:
        child.join(timeout=45)
        assert child.exitcode == 17
    finally:
        if child.is_alive():
            child.kill()
            child.join()


def test_slow_copy_finishes_before_it_is_used(kernel_mod):
    h = _Harness(kernel_mod, share=True)
    try:
        missing = next(e for e in range(EXPERTS) if e not in h.resident())
        h.worker.hold = True
        releaser = threading.Thread(target=lambda: (h.worker.started.wait(30), time.sleep(0.05), h.worker.release.set()))
        releaser.start()
        h.tiled(0, [[missing] * 3] * 16)
        releaser.join()
        assert missing in h.check_directory()
    finally:
        h.close()


def _rows(rng, count, experts):
    return [rng.sample(experts, 3) for _ in range(count)]


def _traffic(h: _Harness, rounds: int, direct_every: int = 0):
    """One layer at a time uses many experts; the busy layer changes every 40 rounds."""
    rng = random.Random(7)
    moved = 0
    for r in range(rounds):
        busy = r // 40 % LAYERS
        for layer in range(LAYERS):
            experts = list(range(3, 14)) if layer == busy else [(layer + k) % EXPERTS for k in (0, 5, 10)]
            if direct_every and r % direct_every == 0:
                h.direct(layer, _rows(rng, 2, experts))
            else:
                h.tiled(layer, _rows(rng, 16, experts))
        if r % 20 == 19:
            h.check_directory()
            moved += h.layer_counts() != h.start
    return moved


@pytest.mark.parametrize("delay", [0.0, 0.002])
@pytest.mark.parametrize("direct_every", [0, 3])
def test_shared_slots_supply_every_expert_while_moving_between_layers(kernel_mod, delay, direct_every):
    h = _Harness(kernel_mod, share=True)
    h.worker.delay = delay
    try:
        assert _traffic(h, 120, direct_every) > 0, "no slot changed layer"
    finally:
        h.close()


def test_sharing_copies_less_than_fixed_slots(kernel_mod):
    copies = {}
    for share in (False, True):
        h = _Harness(kernel_mod, share)
        try:
            moved = _traffic(h, 120)
            h.worker.wait_idle()
            copies[share] = h.worker.device_copies
            assert share or moved == 0
        finally:
            h.close()
    assert copies[True] < copies[False], copies


def test_large_prompt_round_leaves_residency_unchanged(kernel_mod):
    h = _Harness(kernel_mod, share=True)
    try:
        _traffic(h, 40)
        before = h.check_directory()
        rng = random.Random(9)
        for layer in range(LAYERS):
            h.tiled(layer, _rows(rng, 80, list(range(EXPERTS))))
        assert h.check_directory() == before
        _traffic(h, 20)
        h.check_directory()
    finally:
        h.close()


def _near_epoch_end(h: _Harness, rounds: int):
    """Move the clock to ``rounds`` rounds before the scores are rebased, with every score keeping its age."""
    clock, scores = h.state[2], h.state[12]
    skipped = EPOCH - rounds - int(clock[7]) // LAYERS
    assert skipped > 0
    clock[7] += skipped * LAYERS
    scores[scores != UNSEEN] += skipped * SCALE


@pytest.mark.parametrize("kind", ["tiled", "direct", "prompt"])
def test_score_rebase_keeps_every_age_and_expert(kernel_mod, kind):
    h = _Harness(kernel_mod, share=True)
    rng = random.Random(11)
    clock, scores = h.state[2], h.state[12]
    boundary = LAYERS * EPOCH + 1
    try:
        _traffic(h, 40)
        _near_epoch_end(h, 30)
        rebased = moved = 0
        for r in range(60):
            for layer in range(LAYERS):
                experts = list(range(3, 14)) if layer == r // 20 else [(layer + k) % EXPERTS for k in (0, 5, 10)]
                step, before = int(clock[7]) + 1, scores.cpu().tolist()
                at_boundary = step == boundary
                if kind == "prompt" and at_boundary:
                    rows, run = _rows(rng, 80, experts), h.tiled
                elif kind == "direct":
                    rows, run = _rows(rng, 2, experts), h.direct
                else:
                    rows, run = _rows(rng, 16, experts), h.tiled
                residents = h.resident()
                run(layer, rows)
                moved += step >= boundary and h.resident() != residents
                assert int(clock[7]) == step
                used = {layer * EXPERTS + e for row in rows for e in row} if len(rows) <= 64 else set()
                shift = EPOCH * SCALE if at_boundary else 0
                for i, (old, new) in enumerate(zip(before, scores.cpu().tolist())):
                    if i not in used:
                        assert new == (old if old == UNSEEN else old - shift), (step, i)
                    else:
                        assert new >= (step - 1) // LAYERS % EPOCH * SCALE, (step, i)
                rebased += at_boundary
            if r % 10 == 9:
                h.check_directory()
        assert rebased == 1 and moved > 0
    finally:
        h.close()


def test_all_eight_expert_sizes_move_between_layers(kernel_mod, monkeypatch):
    """Use the maximum rate count with both direct decode and tiled consumers."""
    # Each layer starts with two of its four experts of each size on the card.
    # The directory needs at least one temporary slot per size plus its header.
    monkeypatch.setitem(globals(), "EXPERTS", 32)
    monkeypatch.setitem(globals(), "ACTIVE", 12)
    monkeypatch.setitem(globals(), "RATE_BYTES", [12288 * n for n in range(1, 9)])
    h = _Harness(kernel_mod, share=True)
    try:
        rates = h.rates.tolist()
        owners = {slot: i for i, slot in h.check_directory().items()}
        assert len(owners) == SLOTS * len(RATE_BYTES)
        moved = set()
        # The direct call requests all eight sizes. The tiled call uses all
        # 32 experts, pinning the hits while it borrows slots from other layers.
        direct = [list(range(16, 20)), list(range(20, 24))]
        tiled = [[(row + 11 * k) % EXPERTS for k in range(3)] for row in range(16)]
        for layer in range(LAYERS):
            for consume, rows in ((h.direct, direct), (h.tiled, tiled)):
                consume(layer, rows)
                current = {slot: i for i, slot in h.check_directory().items()}
                assert current.keys() == owners.keys()
                for slot, new in current.items():
                    old = owners[slot]
                    assert rates[new] == rates[old]
                    if new // EXPERTS != old // EXPERTS:
                        moved.add(rates[new])
                owners = current
        assert moved == set(range(len(RATE_BYTES)))
    finally:
        h.close()
