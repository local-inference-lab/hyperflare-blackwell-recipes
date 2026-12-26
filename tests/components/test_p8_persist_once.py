# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""P8 kernel constants occupy persistent core storage once."""

from types import SimpleNamespace

import pytest
import torch

from b12x._lib.device_constants import (
    allocate_constant,
    copy_to_device_constant,
    persistent_constant_allocator,
)
from hyperflare_recipes.components.tiered_moe import packer
from ignition.preparation import persistent

FIELDS = (
    "scale_component_packed", "ones", "expert_rate", "w13_expert_base", "w2_expert_base",
    "w13_expert_base_upload", "sentinel", "zero_lut", "zero_rotation",
)


class Arena:
    """A CPU stand-in for one persistent region, filled front to back."""

    def __init__(self, nbytes):
        self.data = torch.zeros(nbytes, dtype=torch.uint8)
        self.address, self.nbytes, self.used = self.data.data_ptr(), nbytes, 0

    def empty(self, shape, *, dtype, device):
        size = torch.Size(shape).numel() * dtype.itemsize
        start = (self.used + 255) // 256 * 256
        self.used = start + size
        assert self.used <= self.nbytes
        return self.data[start:self.used].view(dtype).view(shape)

    def copy(self, tensor):
        return self.empty(tensor.shape, dtype=tensor.dtype, device=tensor.device).copy_(tensor)


@pytest.fixture
def arena(monkeypatch):
    arena = Arena(1 << 20)
    token = persistent._ACTIVE_STORAGE.set(SimpleNamespace(persistent_regions=[arena]))
    monkeypatch.setattr(packer, "persistent_copy", arena.copy)
    yield arena
    persistent._ACTIVE_STORAGE.reset(token)


def runtime(rows=384):
    """Allocate the retained fields as P8NativeTPMoE does, with prompt scales in shared storage."""
    rt = SimpleNamespace(w13_derived=object(), w2_derived=object(), w13_sfb=None, w2_sfb=None)
    rt.scale_component_packed = copy_to_device_constant(torch.randn(rows * 4).half(), "cpu")
    rt.expert_rate = copy_to_device_constant(torch.arange(rows, dtype=torch.int32), "cpu")
    for name in ("w13_expert_base", "w2_expert_base", "w13_expert_base_upload"):
        setattr(rt, name, copy_to_device_constant(torch.arange(rows), "cpu"))
    rt.ones = allocate_constant((rows,), dtype=torch.float32, device="cpu").fill_(1)
    for name in ("sentinel", "zero_lut", "zero_rotation"):
        setattr(rt, name, allocate_constant((1,), dtype=torch.uint8, device="cpu").zero_())
    return rt


def test_kernel_constants_keep_their_persistent_storage(arena, monkeypatch):
    recorded = []
    monkeypatch.setattr(packer, "record_numeric_tensor", recorded.append)
    with persistent_constant_allocator(arena.empty):
        rt = runtime()
        before = {name: getattr(rt, name) for name in FIELDS}
        used = arena.used
        packer.persist_p8_runtime_fields(rt)
    assert arena.used == used
    assert all(getattr(rt, name) is before[name] for name in FIELDS)
    assert {id(t) for t in recorded} == {id(t) for t in before.values()}


def test_transient_fields_are_still_copied(arena, monkeypatch):
    monkeypatch.setattr(packer, "record_numeric_tensor", lambda t: None)
    rt = runtime()
    before = {name: getattr(rt, name) for name in FIELDS}
    packer.persist_p8_runtime_fields(rt)
    for name in FIELDS:
        moved = getattr(rt, name)
        assert arena.address <= moved.data_ptr() < arena.address + arena.used
        assert moved.data_ptr() != before[name].data_ptr()
        assert torch.equal(moved, before[name])


def test_a_tensor_that_leaves_the_region_is_copied(arena):
    whole = arena.data.view(torch.int16)
    assert packer._persist_once(whole) is whole
    inside = whole[8:16]
    assert packer._persist_once(inside) is inside
    arena.nbytes -= 2
    arena.used = 0
    assert packer._persist_once(whole[-4:]).data_ptr() == arena.address
    spread = whole[-9::4]
    assert packer._persist_once(spread) is not spread


def test_without_core_storage_the_field_is_copied(monkeypatch):
    calls = []
    monkeypatch.setattr(packer, "persistent_copy", lambda t: calls.append(t) or t.clone())
    source = torch.ones(3)
    assert packer._persist_once(source) is not source
    assert len(calls) == 1
