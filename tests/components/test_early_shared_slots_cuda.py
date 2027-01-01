# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CUDA tests for early copies together with shared expert slots.

Each layer runs as in a decode graph: demand on the main stream, then the next layer's request and this
layer's keep on a second stream while the main stream reads the experts, then a join and the publication.
"""

from __future__ import annotations

import os
import random

import pytest
import torch

if os.environ.get("FLARE_RUN_CUDA_TESTS") != "1":
    pytest.skip("set FLARE_RUN_CUDA_TESTS=1 to run CUDA early-copy tests", allow_module_level=True)

from hyperflare_recipes.components.tiered_moe.runtime import EARLY_STATE_WORDS
from hyperflare_recipes.components.tiered_moe_kernel import initialize as init_tiered_kernel
from tests.components.test_expert_slot_sharing_cuda import ACTIVE, EXPERTS, _Harness

LAYERS, HIDDEN = 5, 64


@pytest.fixture(scope="module")
def kernel_cache_dir(tmp_path_factory):
    return tmp_path_factory.mktemp("early_slots_kernel_cache")


@pytest.fixture(scope="module")
def kernel_mod(kernel_cache_dir):
    return init_tiered_kernel(kernel_cache_dir)


class _EarlyHarness(_Harness):
    def __init__(self, mod):
        super().__init__(mod, share=True, layers=LAYERS, early_slots=2)
        assert self.state[2][6].item() == ACTIVE + 2
        self.early = torch.zeros((2, EARLY_STATE_WORDS), dtype=torch.int64, device=self.device)
        self.aux = torch.cuda.Stream(device=self.device)
        self.hidden = torch.ones((16, HIDDEN), dtype=torch.bfloat16, device=self.device)
        self.scores = torch.empty((16 * EXPERTS,), dtype=torch.float32, device=self.device)
        # Load every kernel while no copy is outstanding, for the reason given in _Harness.
        # The larger rate has one resident per layer. Leave those slots untouched for admission.
        self.round([self.residents(layer)[:1] for layer in range(LAYERS)], [None] * LAYERS)
        self.worker.device_copies = 0

    def residents(self, layer: int) -> list[int]:
        return [i % EXPERTS for i in sorted(self.resident()) if i // EXPERTS == layer]

    def absent(self, layer: int) -> list[int]:
        return sorted(set(range(EXPERTS)) - set(self.residents(layer)))

    def _ask(self, layer: int, guess: int | None):
        router = torch.full((EXPERTS, HIDDEN), -1.0, dtype=torch.bfloat16, device=self.device)
        if guess is not None:
            router[guess] = 1
        valid = torch.full((1,), 0 if guess is None else 1, dtype=torch.int32, device=self.device)
        return router, valid

    def layer(self, layer: int, experts: list[int], guess: int | None, *, break_reservation: bool = False):
        """Run one layer that needs ``experts`` and asks for ``guess`` of the next layer."""
        ids = torch.tensor([experts], dtype=torch.int32, device=self.device)
        weights = torch.rand(ids.shape, device=self.device) + 0.1
        expected_weights = weights.clone()
        out_ids, out_weights = torch.full_like(ids, -1), torch.zeros_like(weights)
        tables = (torch.zeros((2 * EXPERTS,), dtype=torch.int64, device=self.device),
                  torch.zeros((EXPERTS,), dtype=torch.int64, device=self.device))
        router, valid = self._ask(layer + 1, guess)
        s, c, a, last = self.state, self.canon, self.active, layer == LAYERS - 1
        assert not (last and guess is not None)
        self.stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(self.stream):
            self.mod.tiered_moe_demand_and_remap(
                *s, ids, weights, None, out_ids, out_weights, *a[:5], layer, EXPERTS, ACTIVE, -1, 0,
                *c, a[5], 0, 0, 0, self.expected, self.vram_off, self.ram_off, self.rates, self.rate_bytes, 2, 1,
                early_state=self.early)
            if break_reservation:
                self.early[layer & 1, 7] += 1  # the resident slot that demand reserved
        keep = (s[2], self.pool, self.early, self.vram_off, layer, EXPERTS)
        if not last:
            self.aux.wait_stream(self.stream)
            with torch.cuda.stream(self.aux):
                self.mod.tiered_moe_direct_prefetch(
                    *s, self.hidden[:1], valid, self.scores, router, None, layer + 1, 1, None, None, -1, 0, 1, 2, 48,
                    *c, 0, 0, 0, self.expected, self.vram_off, self.ram_off, self.rates, self.rate_bytes, 2,
                    one_expert_top_k=1, early_state=self.early)
                self.mod.tiered_moe_early_keep(*keep)
        with torch.cuda.stream(self.stream):
            self._bind(layer, tables)
            view = self._snapshot(tables)
            if last:
                self.mod.tiered_moe_early_keep(*keep)
            else:
                self.stream.wait_stream(self.aux)
            self.mod.tiered_moe_early_publish(
                s[0], s[1], s[2], s[3], s[4], s[13], s[15], s[16], s[17], s[18], s[20], s[21],
                c[0], c[1], self.expected, self.early, layer, EXPERTS, int(last))
        # The allocator can reuse default-stream storage while the two other
        # streams still read the router or write the binding tables. Keep all
        # three allocations through the existing round join.
        def check(_held=(tables, router, valid)):
            assert ids.tolist() == [experts] and torch.equal(weights, expected_weights)
            self._check_layer(layer, experts, ids, weights, out_ids, out_weights, view)

        return check

    def _check_layer(self, layer, experts, ids, weights, out_ids, out_weights, view):
        assert torch.equal(out_ids, ids) and torch.equal(out_weights, weights)
        self._check(layer, experts, view, "early")

    def round(self, needs: list[list[int]], guesses: list[int | None]):
        """``guesses[l]`` is an expert of layer ``l``. Nothing asks for layer 0."""
        assert guesses[0] is None
        checks = [self.layer(l, needs[l], guesses[l + 1] if l + 1 < LAYERS else None) for l in range(LAYERS)]
        self.stream.synchronize()
        for check in checks:
            check()
        assert not self.early.any(), "an early copy crossed the end of the round"

    def check_directory(self):
        # The two early slots must be free again, along with every other temporary slot.
        base = int(self.state[2][5])
        assert (self.state[13][base : base + ACTIVE + 2] == -1).all() and (self.state[16][: base + ACTIVE + 2] == -1).all()
        return super().check_directory()


@pytest.fixture
def harness(kernel_mod):
    h = _EarlyHarness(kernel_mod)
    yield h
    h.close()


def _quiet(h):
    return [h.residents(layer)[:1] for layer in range(LAYERS)]


@pytest.mark.parametrize("rate", [0, 1])
@pytest.mark.parametrize("target", [1, 2, LAYERS - 1])
def test_a_right_guess_crosses_the_link_once_and_can_stay(harness, target, rate):
    h, needs, guesses = harness, _quiet(harness), [None] * LAYERS
    guess = next(e for e in h.absent(target) if e % 2 == rate)
    needs[target] = [*needs[target], guess]
    guesses[target] = guess
    h.round(needs, guesses)
    h.worker.wait_idle()
    assert h.worker.device_copies == 1
    # Preloaded experts nobody has asked for rank below a requested one, so this expert is kept.
    assert guess in h.residents(target)
    h.check_directory()
    h.round(needs, [None] * LAYERS)
    h.worker.wait_idle()
    assert h.worker.device_copies == 1


@pytest.mark.parametrize("target", [1, LAYERS - 1])
def test_a_wrong_guess_changes_no_resident(harness, target):
    h, needs, guesses = harness, _quiet(harness), [None] * LAYERS
    before = h.resident()
    guesses[target] = h.absent(target)[0]
    h.round(needs, guesses)
    h.worker.wait_idle()
    assert h.worker.device_copies == 1
    assert h.check_directory() == before


def test_a_resident_guess_copies_nothing(harness):
    h, needs = harness, _quiet(harness)
    h.round(needs, [None, *(need[0] for need in needs[1:])])
    h.worker.wait_idle()
    assert h.worker.device_copies == 0


def test_a_late_wrong_guess_blocks_only_its_own_slot(harness):
    """Layer 3 shares layer 1's slot. While layer 1's wrong guess is still copying, layer 3 gets none."""
    h, needs, guesses = harness, _quiet(harness), [None] * LAYERS
    guesses[1], guesses[3] = h.absent(1)[0], h.absent(3)[0]
    h.worker.hold = True
    checks = [h.layer(l, needs[l], guesses[l + 1]) for l in range(LAYERS - 1)]
    h.stream.synchronize()  # returns, although the copy is still held
    assert h.worker.device_copies == 0
    h.worker.release.set()
    checks.append(h.layer(LAYERS - 1, needs[-1], None))
    h.stream.synchronize()
    for check in checks:
        check()
    h.worker.wait_idle()
    assert h.worker.device_copies == 1
    assert not h.early.any()
    h.check_directory()


@pytest.mark.parametrize("delay", [0.0, 0.002])
@pytest.mark.parametrize("accuracy", [0.0, 0.6, 1.0])
def test_random_rounds_supply_every_expert(harness, delay, accuracy):
    h, rng = harness, random.Random(11)
    h.worker.delay = delay
    moved = 0
    for r in range(60):
        busy = r // 20 % LAYERS
        counts = [ACTIVE if layer == busy else rng.randint(1, 4) for layer in range(LAYERS)]
        needs = [rng.sample(range(EXPERTS), count) for count in counts]
        guesses: list[int | None] = [None]
        for layer in range(1, LAYERS):
            absent = h.absent(layer)
            right = [e for e in needs[layer] if e in absent]
            guesses.append(rng.choice(right if right and rng.random() < accuracy else absent) if absent else None)
        h.round(needs, guesses)
        if r % 10 == 9:
            h.check_directory()
            moved += h.layer_counts() != h.start
    assert moved, "no slot changed layer"


def test_right_guesses_add_no_copies(kernel_mod):
    copies = []
    for early in (False, True):
        h, rng = _EarlyHarness(kernel_mod), random.Random(5)
        try:
            for _ in range(30):
                needs = [rng.sample(range(EXPERTS), 3) for _ in range(LAYERS)]
                right = [[e for e in needs[l] if e in h.absent(l)] for l in range(LAYERS)]
                h.round(needs, [None, *((r[0] if early and r else None) for r in right[1:])])
            h.worker.wait_idle()
            copies.append((h.worker.device_copies, h.check_directory()))
        finally:
            h.close()
    # The guess replaces one demand copy and leaves the replacement rule alone.
    assert copies[0][0] == copies[1][0]
    assert copies[0][1].keys() == copies[1][1].keys()


def _fault(cache_dir, fault):
    """Break one early copy. The launch must fail; it may not continue without the expert."""
    h = _EarlyHarness(init_tiered_kernel(cache_dir))
    needs, guess = _quiet(h), h.absent(1)[0]
    needs[1] = [*needs[1], guess]
    if fault == "failed_copy":
        h.worker.fail = True
    with pytest.raises(RuntimeError, match=r"(?i)illegal instruction|unspecified launch failure|launch failed"):
        h.layer(0, needs[0], guess)
        if fault in ("cookie", "slot"):
            # Words 2 and 4 of a record are the cookie and the early slot.
            h.stream.synchronize()
            h.worker.wait_idle()
            h.early[1, {"cookie": 2, "slot": 4}[fault]] += 1
        h.layer(1, needs[1], None, break_reservation=fault == "reservation")
        h.stream.synchronize()
    os._exit(17)  # the context is gone, so skip its teardown


@pytest.mark.parametrize("fault", ["cookie", "slot", "reservation", "failed_copy"])
def test_a_broken_early_copy_fails_the_launch(kernel_cache_dir, kernel_mod, fault):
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
