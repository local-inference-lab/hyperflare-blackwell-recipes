# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Lifecycle, CUDA device scoping, rollback, and fail-closed IPC teardown tests for SharedPages."""

from __future__ import annotations

import os
from types import SimpleNamespace

import b12x.comm.pcie as pcie_mod
import pytest
import torch
import torch.distributed as dist

from hyperflare_recipes.components.shared_pages import SharedPages

cuda = pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1" or not torch.cuda.is_available(),
    reason="requires an explicitly assigned CUDA device and FLARE_RUN_CUDA_TESTS=1",
)


class _FakeIPC:
    def __init__(self, *, current_device: int = 0, expose_get_device: bool = True):
        self.current_device = current_device
        self.set_device_calls: list[int] = []
        self.close_calls: list[tuple[int, int]] = []
        self.free_calls: list[tuple[int, int]] = []
        self.fail_close_ptrs: dict[int, int] = {}
        self.fail_free_times: int = 0
        self.fail_set_device_times: int = 0
        self.fail_set_device_targets: dict[int, int] = {}
        if not expose_get_device:
            self.cudaGetDevice = None  # type: ignore[assignment]

    def cudaGetDevice(self) -> int:
        return self.current_device

    def cudaSetDevice(self, idx: int) -> None:
        self.set_device_calls.append(idx)
        if self.fail_set_device_times > 0:
            self.fail_set_device_times -= 1
            raise RuntimeError(f"cudaSetDevice({idx}) boom")
        remaining = self.fail_set_device_targets.get(idx, 0)
        if remaining > 0:
            self.fail_set_device_targets[idx] = remaining - 1
            raise RuntimeError(f"cudaSetDevice({idx}) restore boom")
        self.current_device = idx

    def cudaIpcCloseMemHandle(self, ptr: int) -> None:
        self.close_calls.append((ptr, self.current_device))
        remaining = self.fail_close_ptrs.get(ptr, 0)
        if remaining > 0:
            self.fail_close_ptrs[ptr] = remaining - 1
            raise RuntimeError(f"cudaIpcCloseMemHandle({ptr}) boom")

    def cudaFree(self, ptr: int) -> None:
        self.free_calls.append((ptr, self.current_device))
        if self.fail_free_times > 0:
            self.fail_free_times -= 1
            raise RuntimeError(f"cudaFree({ptr}) boom")


def _patch_cpu_shared_pages(
    monkeypatch,
    *,
    world_size: int = 2,
    remote_ptrs: tuple[int, ...] = (0x2000,),
    peer_statuses: list[list[bool]] | None = None,
):
    """Patch allocate_shared_buffer, tensor creation, CUDA sync state, and dist collectives for CPU unit testing."""
    alloc_devices: list[int] = []
    gather_inputs: list[bool] = []
    queued_statuses = list(peer_statuses or [])
    peer_ptrs = (0x1000, *remote_ptrs)

    def fake_alloc(group, nbytes, *, zero_fill=True, ipc=None):
        alloc_devices.append(ipc.current_device)
        return SimpleNamespace(
            local_ptr=0x1000,
            peer_ptrs=peer_ptrs,
            remote_ptrs=remote_ptrs,
            nbytes=nbytes,
        )

    orig_as_tensor = torch.as_tensor
    orig_tensor = torch.tensor

    def fake_as_tensor(data, *args, device=None, **kwargs):
        if hasattr(data, "__cuda_array_interface__"):
            nbytes = data.__cuda_array_interface__["shape"][0]
            return torch.zeros((nbytes,), dtype=torch.uint8)
        return orig_as_tensor(data, *args, device=device, **kwargs)

    def fake_tensor(data, *args, device=None, **kwargs):
        if device is not None and torch.device(device).type == "cuda":
            return orig_tensor(data, *args, **kwargs)
        return orig_tensor(data, *args, device=device, **kwargs)

    def fake_all_gather_object(out_list, obj, group=None):
        gather_inputs.append(bool(obj))
        if queued_statuses:
            vals = queued_statuses.pop(0)
            for i, v in enumerate(vals):
                out_list[i] = v
        else:
            out_list[0] = bool(obj)
            for i in range(1, len(out_list)):
                out_list[i] = False

    monkeypatch.setattr(pcie_mod, "allocate_shared_buffer", fake_alloc)
    monkeypatch.setattr(torch, "as_tensor", fake_as_tensor)
    monkeypatch.setattr(torch, "tensor", fake_tensor)
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: False)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda dev: None)
    monkeypatch.setattr(dist, "get_world_size", lambda group=None: world_size)
    monkeypatch.setattr(dist, "all_gather_object", fake_all_gather_object)
    return alloc_devices, gather_inputs


def test_shared_pages_normalizes_unindexed_cuda_device_and_restores_caller_device(monkeypatch):
    """Unindexed 'cuda' resolves via current_device(), non-CUDA rejects, and caller device is restored on init/close."""
    with pytest.raises(ValueError, match="CUDA device"):
        SharedPages("g", "cpu", 64, ipc=_FakeIPC())

    alloc_devices, _ = _patch_cpu_shared_pages(monkeypatch)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 2)
    ipc = _FakeIPC(current_device=0)

    with SharedPages("g", "cuda", 64, ipc=ipc) as pages:
        assert pages.device == torch.device("cuda", 2)
        assert alloc_devices == [2]
        assert ipc.current_device == 0

    assert ipc.close_calls == [(0x2000, 2)]
    assert ipc.free_calls == [(0x1000, 2)]
    assert ipc.current_device == 0
    # Second close is an idempotent no-op.
    pages.close()
    assert len(ipc.close_calls) == 1 and len(ipc.free_calls) == 1


def test_shared_pages_restores_device_when_ipc_lacks_cuda_get_device(monkeypatch):
    """Fallback device capture and torch.cuda.device() binding work even before torch.cuda.is_initialized()."""
    from contextlib import contextmanager

    _patch_cpu_shared_pages(monkeypatch)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: False)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 3)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda dev: None)

    # 1. ipc lacks cudaGetDevice (like CudaRTLibrary) while CUDA is available but uninitialized.
    ipc = _FakeIPC(current_device=3, expose_get_device=False)
    pages = SharedPages("g", "cuda:1", 64, ipc=ipc)
    assert ipc.set_device_calls == [1, 3]
    assert ipc.current_device == 3
    pages.close()
    assert ipc.close_calls == [(0x2000, 1)]
    assert ipc.free_calls == [(0x1000, 1)]
    assert ipc.current_device == 3

    # 2. ipc lacks cudaSetDevice while CUDA is available but uninitialized -> uses torch.cuda.device(target).
    entered_devices: list[int] = []
    exited_devices: list[int] = []

    @contextmanager
    def _fake_cuda_device(idx: int):
        entered_devices.append(int(idx))
        try:
            yield
        finally:
            exited_devices.append(int(idx))

    monkeypatch.setattr(torch.cuda, "device", _fake_cuda_device)

    class _NoSetDeviceIPC:
        def __init__(self):
            self.current_device = 0
            self.closed: list[int] = []
            self.freed: list[int] = []

        def cudaIpcCloseMemHandle(self, ptr: int) -> None:
            self.closed.append(ptr)

        def cudaFree(self, ptr: int) -> None:
            self.freed.append(ptr)

    ipc_no_set = _NoSetDeviceIPC()
    pages_no_set = SharedPages("g", "cuda:1", 64, ipc=ipc_no_set)
    assert entered_devices == [1] and exited_devices == [1]
    pages_no_set.close()
    assert entered_devices == [1, 1, 1] and exited_devices == [1, 1, 1]
    assert ipc_no_set.closed == [0x2000] and ipc_no_set.freed == [0x1000]


def test_shared_pages_init_rolls_back_symmetrically_on_post_alloc_oom(monkeypatch):
    """Post-allocate_shared_buffer OOM coordinates collective close() across ranks without leaking or deadlocking."""
    _patch_cpu_shared_pages(monkeypatch)
    ipc = _FakeIPC(current_device=0)

    def _oom_tensor(*args, **kwargs):
        raise RuntimeError("CUDA out of memory")

    monkeypatch.setattr(torch, "tensor", _oom_tensor)

    with pytest.raises(RuntimeError, match="CUDA out of memory"):
        SharedPages("g", "cuda:1", 64, ipc=ipc)
    assert ipc.close_calls == [(0x2000, 1)]
    assert ipc.free_calls == [(0x1000, 1)]
    assert ipc.current_device == 0

    # KeyboardInterrupt must NOT enter collective rollback.
    ipc_kb = _FakeIPC(current_device=0)
    monkeypatch.setattr(torch, "tensor", lambda *a, **kw: (_ for _ in ()).throw(KeyboardInterrupt()))
    with pytest.raises(KeyboardInterrupt):
        SharedPages("g", "cuda:1", 64, ipc=ipc_kb)
    assert ipc_kb.close_calls == [] and ipc_kb.free_calls == []


def test_shared_pages_close_withholds_cuda_free_on_peer_or_local_unmap_failure_and_retries(monkeypatch):
    """Any unmap failure withholds cudaFree on all ranks and allows retry without double-closing."""
    statuses = [
        [False, False],  # init
        [False, False],  # close #1 sync
        [False, True],   # close #1 unmap (peer failed -> withhold cudaFree)
        [False, False],  # close #2 sync
        [False, False],  # close #2 unmap
        [False, False],  # close #2 free
    ]
    _patch_cpu_shared_pages(monkeypatch, world_size=2, peer_statuses=statuses)
    ipc = _FakeIPC(current_device=0)
    pages = SharedPages("g", "cuda:1", 64, ipc=ipc)

    with pytest.raises(RuntimeError, match="retaining SharedPages local export"):
        pages.close()
    assert ipc.close_calls == [(0x2000, 1)]
    assert ipc.free_calls == []
    assert pages._closed is False

    # Retry skips already-closed 0x2000, participates in collective, and frees local_ptr once.
    pages.close()
    assert ipc.close_calls == [(0x2000, 1)]
    assert ipc.free_calls == [(0x1000, 1)]
    assert pages._closed is True

    # Multi-pointer partial unmap: 0x2000 succeeds, 0x3000 & 0x4000 fail -> secondary note attached,
    # single device switch/restore per close attempt, and retry closes only 0x3000 & 0x4000.
    _patch_cpu_shared_pages(monkeypatch, world_size=4, remote_ptrs=(0x2000, 0x3000, 0x4000))
    ipc_multi = _FakeIPC(current_device=0)
    ipc_multi.fail_close_ptrs[0x3000] = 1
    ipc_multi.fail_close_ptrs[0x4000] = 1
    pages_multi = SharedPages("g", "cuda:1", 64, ipc=ipc_multi)
    ipc_multi.set_device_calls.clear()

    with pytest.raises(RuntimeError, match=f"cudaIpcCloseMemHandle\\({0x3000}\\) boom") as exc_info:
        pages_multi.close()
    assert any(f"cudaIpcCloseMemHandle({0x4000}) boom" in n for n in getattr(exc_info.value, "__notes__", ()))
    assert ipc_multi.set_device_calls == [1, 0]
    assert ipc_multi.free_calls == []

    pages_multi.close()
    assert ipc_multi.close_calls == [
        (0x2000, 1), (0x3000, 1), (0x4000, 1),
        (0x3000, 1), (0x4000, 1),
    ]
    assert ipc_multi.free_calls == [(0x1000, 1)]
    assert pages_multi._closed is True


def test_shared_pages_restore_errors_never_double_close_double_free_or_deadlock_init(monkeypatch):
    """Restore-time cudaSetDevice failures after succeeding IPC calls never double-close, double-free, or hang __init__."""
    # 1. Restore failure after succeeding allocate_shared_buffer still reaches collective rollback and frees cleanly.
    _, gather_init = _patch_cpu_shared_pages(monkeypatch, world_size=2)
    ipc_init = _FakeIPC(current_device=0)
    ipc_init.fail_set_device_targets[0] = 1
    with pytest.raises(RuntimeError, match="cudaSetDevice\\(0\\) restore boom"):
        SharedPages("g", "cuda:1", 64, ipc=ipc_init)
    # Gathers: init=True -> rollback close(sync=False, unmap=False, free=False).
    assert gather_init == [True, False, False, False]
    assert ipc_init.close_calls == [(0x2000, 1)]
    assert ipc_init.free_calls == [(0x1000, 1)]

    # 2. Restore failure after succeeding cudaIpcCloseMemHandle surfaces error without double-closing on retry.
    _, gather_unmap = _patch_cpu_shared_pages(monkeypatch, world_size=2)
    ipc_unmap = _FakeIPC(current_device=0)
    pages_u = SharedPages("g", "cuda:1", 64, ipc=ipc_unmap)
    ipc_unmap.fail_set_device_targets[0] = 1
    with pytest.raises(RuntimeError, match="cudaSetDevice\\(0\\) restore boom"):
        pages_u.close()
    assert ipc_unmap.close_calls == [(0x2000, 1)]
    assert ipc_unmap.free_calls == []
    assert pages_u._open_remote_ptrs == []
    # Retry skips cudaIpcCloseMemHandle (no double-close) and frees local_ptr once.
    pages_u.close()
    assert ipc_unmap.close_calls == [(0x2000, 1)]
    assert ipc_unmap.free_calls == [(0x1000, 1)]
    assert pages_u._closed is True

    # 3. Restore failure after succeeding cudaFree surfaces error without double-freeing on retry.
    _patch_cpu_shared_pages(monkeypatch, world_size=2)
    ipc_free = _FakeIPC(current_device=0)
    pages_f = SharedPages("g", "cuda:1", 64, ipc=ipc_free)
    # Restore fails on the SECOND restore (after cudaFree, not after unmap).
    orig_set = ipc_free.cudaSetDevice
    restore_count = 0

    def _fail_second_restore(idx: int) -> None:
        nonlocal restore_count
        if idx == 0:
            restore_count += 1
            if restore_count == 2:
                ipc_free.set_device_calls.append(idx)
                raise RuntimeError("cudaSetDevice(0) free restore boom")
        orig_set(idx)

    ipc_free.cudaSetDevice = _fail_second_restore  # type: ignore[method-assign]
    with pytest.raises(RuntimeError, match="free restore boom"):
        pages_f.close()
    assert ipc_free.free_calls == [(0x1000, 1)]
    assert pages_f._local_freed is True
    assert pages_f._closed is False
    # Retry skips cudaFree (zero double-free!) and completes collective close.
    pages_f.close()
    assert ipc_free.free_calls == [(0x1000, 1)]
    assert pages_f._closed is True


def test_shared_pages_close_retries_free_without_double_free_and_survives_set_device_error(monkeypatch):
    """Peer free failure avoids double-free on retry; entry cudaSetDevice error during close still reaches collectives."""
    statuses = [
        [False, False],  # init
        [False, False],  # close #1 sync
        [False, False],  # close #1 unmap
        [False, True],   # close #1 free (peer failed)
        [False, False],  # close #2 sync
        [False, False],  # close #2 unmap
        [False, False],  # close #2 free (peer recovered)
    ]
    _patch_cpu_shared_pages(monkeypatch, world_size=2, peer_statuses=statuses)
    ipc = _FakeIPC(current_device=0)
    pages = SharedPages("g", "cuda:1", 64, ipc=ipc)
    with pytest.raises(RuntimeError, match="peer rank failed to free"):
        pages.close()
    assert ipc.free_calls == [(0x1000, 1)]
    assert pages._closed is False

    pages.close()
    assert ipc.free_calls == [(0x1000, 1)]
    assert pages._closed is True

    # Entry cudaSetDevice error during unmap stays inside try/except, participates in gather, and withholds cudaFree.
    _, gather_inputs = _patch_cpu_shared_pages(monkeypatch, world_size=2)
    ipc_sd = _FakeIPC(current_device=0)
    pages_sd = SharedPages("g", "cuda:1", 64, ipc=ipc_sd)
    ipc_sd.fail_set_device_times = 1
    with pytest.raises(RuntimeError, match="cudaSetDevice\\(1\\) boom"):
        pages_sd.close()
    assert gather_inputs == [False, False, True]
    assert ipc_sd.free_calls == []
    pages_sd.close()
    assert ipc_sd.free_calls == [(0x1000, 1)]


def test_shared_pages_close_fails_closed_on_sync_error_and_exit_preserves_body_exc(monkeypatch):
    """Sync failure prevents unmap/free; __exit__ attaches close note on Exception and skips collective on BaseException."""
    _patch_cpu_shared_pages(monkeypatch, world_size=2)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda dev: (_ for _ in ()).throw(RuntimeError("sync boom")))
    ipc = _FakeIPC(current_device=0)
    pages = SharedPages("g", "cuda:1", 64, ipc=ipc)

    with pytest.raises(RuntimeError, match="sync boom"):
        pages.close()
    assert ipc.close_calls == [] and ipc.free_calls == []

    # __exit__ preserves body Exception and attaches close failure via __notes__.
    with pytest.raises(ValueError, match="body failure") as exc_info:
        with pages:
            raise ValueError("body failure")
    assert any("sync boom" in note for note in getattr(exc_info.value, "__notes__", ()))

    # __exit__ does NOT enter blocking collective close() on KeyboardInterrupt.
    gather_called = False

    def _fail_gather(*args, **kwargs):
        nonlocal gather_called
        gather_called = True
        raise AssertionError("collective close must not run on KeyboardInterrupt")

    monkeypatch.setattr(dist, "all_gather_object", _fail_gather)
    with pytest.raises(KeyboardInterrupt):
        with pages:
            raise KeyboardInterrupt()
    assert gather_called is False


@cuda
def test_shared_pages_real_cuda_single_rank_device_normalization_and_lifecycle(monkeypatch):
    """Exercise real CudaRTLibrary allocation, _DeviceArray view, unindexed 'cuda', and teardown on CUDA."""
    from b12x.comm.pcie import CudaRTLibrary

    device = torch.device("cuda", 0)
    torch.cuda.set_device(device)
    ipc = CudaRTLibrary()

    def single_rank_alloc(group, nbytes, *, zero_fill=True, ipc=None):
        ptr = ipc.cudaMalloc(nbytes)
        if zero_fill:
            ipc.cudaMemset(ptr, 0, nbytes)
        return SimpleNamespace(local_ptr=ptr, peer_ptrs=(ptr,), remote_ptrs=(), nbytes=nbytes)

    def single_gather(out_list, obj, group=None):
        out_list[0] = obj

    monkeypatch.setattr(pcie_mod, "allocate_shared_buffer", single_rank_alloc)
    monkeypatch.setattr(dist, "get_world_size", lambda group=None: 1)
    monkeypatch.setattr(dist, "all_gather_object", single_gather)

    with SharedPages("world1", "cuda", 256, ipc=ipc) as pages:
        assert pages.device == torch.device("cuda", 0)
        assert pages.tensor.device == device
        assert pages.tensor.shape == (256,)
        assert pages.addresses.shape == (1,)
        assert int(pages.addresses[0].item()) == pages._buffer.local_ptr
        pages.tensor.fill_(7)
        torch.cuda.synchronize(device)
        assert int(pages.tensor[0].item()) == 7
    assert pages._closed is True
    # Idempotent repeated close on real CUDA.
    pages.close()
