# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Host tests of the directory arithmetic behind the prefill workspace."""

import ctypes
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
CSRC = HERE.parents[1] / "hyperflare_recipes/components/tiered_moe_kernel/csrc"
LAYERS, EXPERTS, TOTAL = 40, 384, 40 * 384
BYTES = np.array([8847360, 11059200, 13271040, 17694720], np.int64)
END = (64 << 20) + (2 << 30)
RING = 96


def ptr(array):
    return ctypes.c_void_p(array.ctypes.data)


@pytest.fixture(scope="module")
def lib(tmp_path_factory):
    compiler = shutil.which("g++")
    if compiler is None:
        pytest.skip("requires a host C++ compiler")
    out = tmp_path_factory.mktemp("workspace") / "workspace.so"
    subprocess.run([compiler, "-std=c++17", "-O1", "-Wall", "-Wextra", "-Werror", "-shared", "-fPIC", f"-I{CSRC}",
                    str(HERE / "prefill_workspace_spread.cpp"), "-o", str(out)], check=True)
    handle = ctypes.CDLL(str(out))
    handle.spread.restype = ctypes.c_uint64
    handle.spread.argtypes = [ctypes.c_int64, *[ctypes.c_int] * 3, *[ctypes.c_void_p] * 6]
    handle.valid.argtypes = [ctypes.c_int64, ctypes.c_int64, ctypes.c_void_p, ctypes.c_void_p]
    handle.forget.argtypes = [*[ctypes.c_int64] * 3, *[ctypes.c_void_p] * 4]
    handle.take.argtypes = [ctypes.c_size_t, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int,
                            ctypes.c_void_p]
    handle.insert_ring.argtypes = [*[ctypes.c_int64] * 4, ctypes.c_void_p]
    handle.insert_ring.restype = ctypes.c_int64
    return handle


@pytest.mark.parametrize("tp", [1, 2])
@pytest.mark.parametrize("ring_slots", [64, 96, 128])
def test_ring_position_retains_sizes_and_workspace(lib, tp, ring_slots):
    random = np.random.default_rng(2304)
    sizes = random.choice(BYTES // tp, 6400)
    order = random.permutation(len(sizes))
    initial = np.empty_like(sizes)
    initial[order] = sizes[order].cumsum() - sizes[order]
    used, length = int(sizes.sum()), ring_slots * int(BYTES.max() // tp)
    for end in (0, 1, int(sizes[order[0]]), END, used - 1, used):
        offsets = initial.copy()
        base = lib.insert_ring(end, len(sizes), used, length, ptr(offsets))
        assert base == int(sizes[initial < end].sum())
        np.testing.assert_array_equal(offsets, initial + length * (initial >= end))
        starts = np.append(offsets, base)
        spans = np.append(sizes, length)
        indices = starts.argsort()
        np.testing.assert_array_equal(starts[indices], spans[indices].cumsum() - spans[indices])
        assert starts[indices[-1]] + spans[indices[-1]] == used + length


class Directory:
    """Startup order of tiered_moe_init_varrate_kernel: one span per layer and size, residents in rank order."""

    def __init__(self, seed=0, residents=175):
        rng = np.random.default_rng(seed)
        self.order = np.stack([rng.permutation(EXPERTS) for _ in range(LAYERS)]).astype(np.int32)
        self.rate = rng.integers(0, len(BYTES), TOTAL, dtype=np.int32)
        self.placement = np.ones(TOTAL, np.int32)
        self.spans = np.zeros((LAYERS, len(BYTES), 4), np.int64)
        self.offsets = np.zeros(TOTAL, np.int64)
        self.slot = np.full(TOTAL, -1, np.int32)
        self.owner = np.full(TOTAL, -1, np.int32)
        slot = cursor = 0
        for layer in range(LAYERS):
            chosen = layer * EXPERTS + self.order[layer, :residents]
            self.placement[chosen] |= 2
            for rate in range(len(BYTES)):
                members = chosen[self.rate[chosen] == rate]
                self.spans[layer, rate, :2] = slot, len(members)
                for index in members:
                    self.slot[index], self.owner[slot], self.offsets[slot] = slot, index, cursor
                    cursor += BYTES[rate]
                    slot += 1
        self.targets, self.bytes = slot, cursor
        self.offsets[slot:slot + RING] = cursor + BYTES[-1] * np.arange(RING)
        self.contiguous = self.offsets.copy()

    def spread(self, lib, end=END):
        return lib.spread(end, LAYERS, EXPERTS, len(BYTES), ptr(self.order), ptr(self.rate), ptr(self.placement),
                          ptr(BYTES), ptr(self.spans), ptr(self.offsets))

    def meta(self):
        meta = np.zeros(16, np.int64)
        meta[[0, 1, 3, 4, 5, 6]] = LAYERS, EXPERTS, self.targets + RING, TOTAL, self.targets, RING
        return meta


@pytest.mark.parametrize("seed", range(3))
def test_spread_keeps_every_layer(lib, seed):
    d = Directory(seed)
    assert d.spread(lib) == d.bytes
    used = d.offsets[:d.targets]
    sizes = BYTES[d.rate[d.owner[:d.targets]]]
    order = np.argsort(used)
    np.testing.assert_array_equal(used[order], np.concatenate([[0], np.cumsum(sizes[order])[:-1]]))
    np.testing.assert_array_equal(d.offsets[d.targets:], d.contiguous[d.targets:])

    def lost(offsets):
        return np.bincount(d.owner[:d.targets][offsets[:d.targets] < END] // EXPERTS, minlength=LAYERS)

    # The contiguous layout takes the whole first layer, which this test must notice.
    assert lost(d.contiguous)[0] == 175 and not lost(d.contiguous)[5:].any()
    assert np.ptp(lost(d.offsets)) <= 1 and lost(d.offsets).max() < 8
    # Each layer loses exactly its lowest ranks.
    for layer in range(LAYERS):
        gone = lost(d.offsets)[layer]
        ranks = d.slot[layer * EXPERTS + d.order[layer, :175]]
        assert (d.offsets[ranks[175 - gone:]] < END).all() and (d.offsets[ranks[:175 - gone]] >= END).all()


@pytest.mark.parametrize("end", [1, 4096, END, 1 << 50])
def test_spread_accepts_any_end(lib, end):
    d = Directory()
    assert d.spread(lib, end) == d.bytes
    assert len(set(d.offsets[:d.targets].tolist())) == d.targets and d.offsets[:d.targets].min() == 0


@pytest.mark.parametrize("tp", [1, 2])
@pytest.mark.parametrize("capacity", [96, 128])
def test_move_ring_after_spread(lib, tp, capacity):
    # Exercise the same order as directory startup, including partial final slots.
    d = Directory(5)
    rank_sizes = BYTES // tp
    stride = rank_sizes.max()
    used = lib.spread(END, LAYERS, EXPERTS, len(rank_sizes), ptr(d.order), ptr(d.rate), ptr(d.placement),
                      ptr(rank_sizes), ptr(d.spans), ptr(d.offsets))
    assert used == d.bytes // tp
    count = d.targets + capacity
    before = d.offsets[:d.targets].copy()
    first = lib.insert_ring(END, d.targets, used, capacity * stride, ptr(d.offsets))
    d.offsets[d.targets:count] = first + stride * np.arange(capacity)
    meta = d.meta()
    meta[3], meta[6] = count, capacity
    assert END <= first < END + stride
    assert lib.valid(END, TOTAL, ptr(meta), ptr(d.offsets))
    np.testing.assert_array_equal(d.offsets[:d.targets] < END, before < END)
    np.testing.assert_array_equal(d.offsets[:d.targets], before + (before >= END) * capacity * stride)
    sizes = np.concatenate((rank_sizes[d.rate[d.owner[:d.targets]]], np.full(capacity, stride)))
    order = np.argsort(d.offsets[:count])
    np.testing.assert_array_equal(d.offsets[order], sizes[order].cumsum() - sizes[order])
    assert d.offsets[order[-1]] + sizes[order[-1]] == used + capacity * stride


@pytest.mark.parametrize("move", [False, True])
def test_forget_leaves_no_reference_into_the_workspace(lib, move):
    d = Directory(5)
    d.spread(lib)
    if move:
        first = lib.insert_ring(END, d.targets, d.bytes, RING * BYTES[-1], ptr(d.offsets))
        d.offsets[d.targets:d.targets + RING] = first + BYTES[-1] * np.arange(RING)
    rng = np.random.default_rng(5)
    resident, transfer = d.slot.copy(), np.full(TOTAL, -1, np.int32)
    passing = np.zeros(TOTAL, np.int32)
    owner = np.where(d.owner >= 0, d.owner % EXPERTS, -1).astype(np.int32)
    ticket = np.full(TOTAL, -1, np.int32)
    base = d.owner.copy()
    # A forecast or refill has reserved these slots, so their experts are not resident yet.
    for slot in rng.choice(d.targets, 600, replace=False):
        index = d.owner[slot]
        resident[index], transfer[index], ticket[slot] = -1, slot, slot % 1000
    # Passing copies live in the ring, which the workspace never reaches.
    absent = np.flatnonzero((d.slot < 0))[:RING]
    transfer[absent], passing[absent] = d.targets + np.arange(RING), 1
    ints = [resident, transfer, passing, owner, base, ticket]
    longs = [rng.integers(1, 1 << 40, TOTAL, dtype=np.uint64) for _ in range(4)]
    small = [np.ones(TOTAL, np.uint8) for _ in range(3)]
    before = [a.copy() for a in (*ints, *longs, *small)]

    def table(arrays):
        return (ctypes.c_void_p * len(arrays))(*[a.ctypes.data for a in arrays])

    lib.forget(END, TOTAL, d.targets, ptr(d.offsets), table(ints), table(longs), table(small))
    inside = np.zeros(TOTAL, bool)
    inside[:d.targets] = d.offsets[:d.targets] < END
    for table_ in (resident, transfer):
        assert not inside[table_[table_ >= 0]].any()
    for a in (owner, base, ticket):
        assert (a[inside] == -1).all()
    for a in (*longs, *small[1:]):
        assert not a[inside].any()
    # Everything outside keeps its state, also the ring and its owners.
    old = dict(zip("resident transfer passing owner base ticket".split(), before))
    for name, a in dict(owner=owner, base=base, ticket=ticket).items():
        np.testing.assert_array_equal(a[~inside], old[name][~inside])
    for name, a in dict(resident=resident, transfer=transfer).items():
        kept = (old[name] < 0) | ~inside[np.maximum(old[name], 0)]
        np.testing.assert_array_equal(a[kept], old[name][kept])
    assert (passing[absent] == 1).all()


def test_range_rejects_unsafe_directories(lib):
    d = Directory()
    d.spread(lib)
    good = d.meta()
    assert lib.valid(END, TOTAL, ptr(good), ptr(d.offsets))
    for word, value in ((0, 41), (1, 256), (4, TOTAL - 1), (5, 0), (5, d.targets + RING), (6, RING - 1), (12, 1)):
        meta = good.copy()
        meta[word] = value
        assert not lib.valid(END, TOTAL, ptr(meta), ptr(d.offsets)), word
    # A pool that shrank until its staging ring starts inside the workspace.
    offsets = d.offsets.copy()
    offsets[d.targets] = END - 1
    assert not lib.valid(END, TOTAL, ptr(good), ptr(offsets))


@pytest.mark.parametrize("bytes_, device, failed", [
    ([512, 1024], [0, 0], 0), ([4096], [0], 0), ([4608], [0], 1), ([100], [0], 1), ([0], [0], 1), ([512], [1], 1),
    ([4096, 512], [0, 0], 1),
])
def test_capture_window_stays_inside(lib, bytes_, device, failed):
    total = ctypes.c_size_t()
    sizes, devices = np.array(bytes_, np.uintp), np.array(device, np.int32)
    assert lib.take(4096, 0, ptr(sizes), ptr(devices), len(bytes_), ctypes.byref(total)) == failed
    assert total.value <= 4096
