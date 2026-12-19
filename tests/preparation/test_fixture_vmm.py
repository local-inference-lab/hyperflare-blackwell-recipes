# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Exercise disposable CUDA borrowing on CPU storage with a simulated driver."""

import ctypes
from types import SimpleNamespace

import pytest
import torch
from b12x._lib.scratch import ScratchBufferSpec

from hyperflare_recipes.fixtures import projection, resources, varlen_attention


@pytest.fixture
def driver(monkeypatch):
    probes = []
    holes = set()

    def query(base, size, address):
        probes.append(address.value)
        return 1 if address.value in holes else 0

    lib = SimpleNamespace(cuMemGetAddressRange_v2=query)
    monkeypatch.setattr(ctypes, "CDLL", lambda name: lib)
    resources._address_range_query.cache_clear()
    try:
        yield SimpleNamespace(probes=probes, holes=holes, lib=lib)
    finally:
        resources._address_range_query.cache_clear()


def test_backing_checks_unaligned_span_across_granules_and_remapping(driver):
    granule = 2 << 20
    start = (1 << 40) + granule - 7
    end = start + 2 * granule + 13
    assert resources.vmm_span_is_backed(start, end)
    assert driver.probes == [start, start + 7, start + granule + 7, end - 6, end - 1]
    for address in tuple(driver.probes):
        driver.holes.add(address)
        assert not resources.vmm_span_is_backed(start, end)
        driver.holes.clear()
        assert resources.vmm_span_is_backed(start, end)


def test_backing_uses_operand_context_and_restores_current_device(driver, monkeypatch):
    from contextlib import contextmanager

    active = [0]

    @contextmanager
    def device(target):
        active.append(target.index)
        try:
            yield
        finally:
            active.pop()

    monkeypatch.setattr(torch.cuda, "current_device", lambda: active[-1])
    monkeypatch.setattr(torch.cuda, "device", device)
    driver.lib.cuMemGetAddressRange_v2 = lambda base, size, address: int(active[-1] != 1)
    assert resources.vmm_span_is_backed(1, 3, device=torch.device("cuda:1"))
    assert not resources.vmm_span_is_backed(1, 3)
    with torch.cuda.device(torch.device("cuda:1")):
        assert resources.vmm_span_is_backed(1, 3, device=torch.device("cuda"))


def test_backing_rejects_hole_after_short_mapping(driver):
    start = 1 << 40

    @ctypes.CFUNCTYPE(
        ctypes.c_int, ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_size_t), ctypes.c_uint64
    )
    def query(base, size, address):
        base[0] = start
        size[0] = 65536
        return int(address == start + 65536)

    driver.lib.cuMemGetAddressRange_v2 = query
    assert not resources.vmm_span_is_backed(start, start + 131072)


def test_backing_excludes_end_and_empty_ranges(driver):
    end = 2 << 20
    driver.holes.add(end)
    assert resources.vmm_span_is_backed(end, end)
    assert resources.vmm_span_is_backed(end, end - 1)
    assert resources.vmm_span_is_backed(end - 1, end)
    assert driver.probes == [end - 1]
    assert not resources.vmm_span_is_backed(end, end + 1)


@pytest.mark.parametrize("missing", ["library", "symbol"])
def test_unavailable_driver_cannot_authorize_borrowing(driver, monkeypatch, missing):
    def unavailable(name):
        raise OSError(name)

    if missing == "library":
        monkeypatch.setattr(ctypes, "CDLL", unavailable)
    else:
        del driver.lib.cuMemGetAddressRange_v2
    assert not resources.vmm_span_is_backed(1, 2)


class _DeviceTensor(torch.Tensor):
    # Exercise the CUDA-only decision with real CPU views and storage aliases.
    is_cuda = True


@pytest.fixture
def low_memory(monkeypatch, driver):
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (0, 1 << 30))
    empty_strided = torch.empty_strided

    def unpinned(*args, **kwargs):
        kwargs.pop("pin_memory", None)
        return empty_strided(*args, **kwargs)

    monkeypatch.setattr(torch, "empty_strided", unpinned)
    return driver


@pytest.mark.parametrize("missing", [None, "source", "output"])
def test_projection_requires_both_strided_spans(low_memory, missing):
    storage = torch.zeros(8, 16).as_subclass(_DeviceTensor)
    source, output = storage[1:4, 3:7], storage[4:7, 1:6]
    if missing == "source":
        low_memory.holes.add(source.data_ptr())
    if missing == "output":
        low_memory.holes.add(output[-1, -1].data_ptr() + output.element_size() - 1)
    inputs = projection.Inputs(source, output, reuse_disposable=True)
    for actual, original in ((inputs.source, source), (inputs.output, output)):
        assert (actual.data_ptr() == original.data_ptr()) == (missing is None)
        assert actual.stride() == original.stride()
    inputs.source.fill_(float("nan"))
    inputs.produce()
    assert torch.equal(inputs.source, inputs.seed)
    inputs.output.fill_(7)
    if missing is None:
        assert torch.equal(source, inputs.seed) and output.eq(7).all()
    else:
        assert not storage.count_nonzero()


@pytest.mark.parametrize("reason", ["overlap", "free", "unavailable", "not_disposable"])
def test_projection_rejects_ineligible_borrows_before_probing(low_memory, monkeypatch, reason):
    def memory_info(device):
        if reason == "unavailable":
            raise RuntimeError("memory information unavailable")
        return (1 << 30 if reason == "free" else 0, 1 << 30)

    monkeypatch.setattr(torch.cuda, "mem_get_info", memory_info)
    storage = torch.zeros(8, 16).as_subclass(_DeviceTensor)
    source = storage[:4]
    output = storage[3:7] if reason == "overlap" else storage[4:]
    inputs = projection.Inputs(source, output, reuse_disposable=reason != "not_disposable")
    assert inputs.source.data_ptr() != source.data_ptr()
    assert inputs.output.data_ptr() != output.data_ptr()
    assert not storage.count_nonzero() and not low_memory.probes


@pytest.mark.parametrize("borrow,missing_qkv,missing_out", [
    (True, False, False), (True, True, False), (True, False, True), (True, True, True),
    (False, False, True),
])
def test_attention_binds_backed_output_and_restores_packed_qkv(low_memory, borrow, missing_qkv, missing_out):
    packed = torch.zeros(6, 3, 2, 8).as_subclass(_DeviceTensor)[1:5]
    q, k, v = packed.unbind(1)
    out = torch.zeros(6, 3, 8).as_subclass(_DeviceTensor)[1:5, :2]
    if missing_qkv:
        low_memory.holes.add(v[-1, -1, -1].data_ptr() + v.element_size() - 1)
    if missing_out:
        low_memory.holes.add(out[-1, -1, -1].data_ptr() + out.element_size() - 1)
    arguments = dict(q=q, k=k, v=v, out=out, cu_seqlens_q=torch.zeros(3, dtype=torch.int32), max_seqlen_q=2)
    inputs = varlen_attention.attention_benchmark_inputs(arguments, reuse_disposable=borrow)
    assert (inputs.q.data_ptr() == q.data_ptr()) == (borrow and not missing_qkv)
    assert inputs.v.data_ptr() - inputs.q.data_ptr() == v.data_ptr() - q.data_ptr()
    assert inputs.k.stride() == k.stride()
    assert inputs.cu_seqlens_q.tolist() == [0, 2, 4]
    assert (inputs.out is not None) == missing_out
    extra = (out[-1, -1, -1].data_ptr() - out.data_ptr() + out.element_size()) if missing_out else 0
    assert inputs.nbytes == 2 * packed.nbytes + inputs.cu_seqlens_q.nbytes + extra
    spec = ScratchBufferSpec(name="workspace", shape=(0,), dtype=torch.uint8, device=torch.device("cpu"))
    state = SimpleNamespace(scratch_plan=SimpleNamespace(scratch_specs=lambda: (spec,)),
                            bind=lambda **kw: SimpleNamespace(**kw), run=lambda b: b.out.copy_(b.q + b.k + b.v))
    call = varlen_attention.benchmark_call(state, arguments=arguments, inputs=lambda: inputs, workspace=None)
    target = inputs.out if missing_out else out
    assert (target.shape, target.stride(), target.dtype) == (out.shape, out.stride(), out.dtype)
    inputs.q.fill_(float("nan"))
    call.produce()
    call.invoke()
    assert torch.equal(target, inputs.seed_q + inputs.seed_k + inputs.seed_v)
    assert arguments["out"] is out
    if missing_out:
        assert not out.count_nonzero()
    if missing_qkv or not borrow:
        assert not packed.count_nonzero()


def test_private_output_allows_borrowing_partially_overlapping_backed_qkv(low_memory):
    storage = torch.zeros(5, 3, 2, 8).as_subclass(_DeviceTensor)
    q, k, v = storage[:4].unbind(1)
    out = storage[1:, 0]
    low_memory.holes.add(out[-1, -1, -1].data_ptr() + out.element_size() - 1)
    inputs = varlen_attention.attention_benchmark_inputs(
        dict(q=q, k=k, v=v, out=out, cu_seqlens_q=torch.zeros(2, dtype=torch.int32), max_seqlen_q=4),
        reuse_disposable=True,
    )
    assert inputs.out.data_ptr() != out.data_ptr() and inputs.out.stride() == out.stride()
    assert (inputs.q.data_ptr(), inputs.k.data_ptr(), inputs.v.data_ptr()) == (q.data_ptr(), k.data_ptr(), v.data_ptr())
    inputs.out.fill_(7)
    assert torch.equal(q, inputs.seed_q) and not storage[-1].count_nonzero()


def test_attention_only_borrows_disjoint_backed_groups(low_memory):
    q, k, v = [torch.zeros(4, 2, 8).as_subclass(_DeviceTensor) for _ in range(3)]
    low_memory.holes.add(k.data_ptr())
    inputs = varlen_attention.attention_benchmark_inputs(
        dict(q=q, k=k, v=v, out=q, cu_seqlens_q=torch.zeros(2, dtype=torch.int32), max_seqlen_q=4),
        reuse_disposable=True,
    )
    assert not q.count_nonzero() and not k.count_nonzero()
    assert inputs.q.data_ptr() != q.data_ptr() and inputs.k.data_ptr() != k.data_ptr()
    assert inputs.v.data_ptr() == v.data_ptr() and torch.equal(v, inputs.seed_v)
