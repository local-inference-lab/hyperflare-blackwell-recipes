# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Share serial candidate fixtures without retaining them after a tuning race."""

import ctypes
from functools import cache
from weakref import ref

import torch


@cache
def _address_range_query():
    try:
        query = ctypes.CDLL("libcuda.so.1").cuMemGetAddressRange_v2
    except (OSError, AttributeError):
        return None
    if isinstance(query, ctypes._CFuncPtr):
        query.argtypes = (ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_size_t), ctypes.c_uint64)
        query.restype = ctypes.c_int
    return query


def vmm_span_is_backed(lo: int, hi: int, *, device: torch.device | None = None) -> bool:
    """Check [lo, hi) in the operand's CUDA context, defaulting to the active device."""
    if hi <= lo:
        return True
    if (device is not None and device.type == "cuda" and device.index is not None
            and device.index != torch.cuda.current_device()):
        with torch.cuda.device(device):
            return _probe_span(lo, hi)
    return _probe_span(lo, hi)


def _probe_span(lo: int, hi: int) -> bool:
    """Probe mapping boundaries, 2 MiB scratch granules and the last byte of [lo, hi)."""
    query = _address_range_query()
    if query is None:
        return False
    base, size = ctypes.c_uint64(), ctypes.c_size_t()
    granule = 2 << 20
    address = lo
    while True:
        base.value = 0
        size.value = 0
        if query(ctypes.byref(base), ctypes.byref(size), ctypes.c_uint64(address)) != 0:
            return False
        if address == hi - 1:
            return True
        next_boundary = (address // granule + 1) * granule
        if size.value and base.value <= address < base.value + size.value:
            next_boundary = min(next_boundary, base.value + size.value)
        address = min(next_boundary, hi - 1)


def tensor_byte_span(tensor):
    """Return absolute and storage-relative bounds including padding between rows."""
    elems = 1 + sum((s - 1) * st for s, st in zip(tensor.shape, tensor.stride(), strict=True)) if tensor.numel() else 0
    start = tensor.storage_offset() * tensor.element_size()
    end = start + elems * tensor.element_size()
    base = tensor.untyped_storage().data_ptr()
    return base + start, base + end, start, end


def restore_seed(value, seed):
    """Restore matching private storage without a strided host-copy device temporary."""
    size = value.untyped_storage().nbytes() // value.element_size()
    value.as_strided((size,), (1,), 0).copy_(seed.as_strided((size,), (1,), 0), non_blocking=True)


def candidate_inputs(factory, *, session=None):
    """Acquire one fixture whose lifetime belongs to the live candidate calls.

    b12x runs each candidate's producer and invocation in stream order. Calls
    can share mutable operands when the producer restores every input and the
    kernel fully writes its output. Each call must retain the returned owner.
    """
    reference = None

    def acquire():
        nonlocal reference
        value = None if reference is None else reference()
        if value is None:
            from ignition.preparation.tuning import RecordedPreparationSession

            if isinstance(session, RecordedPreparationSession):
                # A preceding operator can leave its fixture in the session cache.
                # Live trials own their storage independently of that cache entry.
                session.release_benchmark_cache()
            value = factory()
            reference = ref(value)
        return value

    return acquire
