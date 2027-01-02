# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Device storage every rank of an exchange group can read through CUDA IPC."""

from contextlib import contextmanager

import torch
import torch.distributed as dist


class _DeviceArray:
    def __init__(self, pointer, nbytes):
        self.__cuda_array_interface__ = {"shape": (nbytes,), "typestr": "|u1", "data": (pointer, False),
                                         "version": 3, "strides": None}


def _resolve_cuda_device(device) -> torch.device:
    resolved = torch.device(device)
    if resolved.type != "cuda":
        raise ValueError(f"shared pages require a CUDA device, got {resolved}")
    if resolved.index is None:
        return torch.device("cuda", torch.cuda.current_device())
    return resolved


@contextmanager
def _cuda_runtime_device(ipc, device: torch.device):
    """Bind the CUDA runtime device for IPC calls and restore the caller device on exit."""
    target = int(device.index)
    set_device = getattr(ipc, "cudaSetDevice", None)
    if callable(set_device):
        get_device = getattr(ipc, "cudaGetDevice", None)
        if callable(get_device):
            previous = int(get_device())
        elif torch.cuda.is_available():
            previous = int(torch.cuda.current_device())
        else:
            previous = None
        switched = previous != target
        if switched:
            set_device(target)
        body_exc = None
        try:
            yield
        except BaseException as exc:
            body_exc = exc
            raise
        finally:
            if switched and previous is not None:
                try:
                    set_device(previous)
                except Exception as restore_exc:
                    if body_exc is not None:
                        body_exc.add_note(f"failed to restore CUDA device {previous}: {restore_exc!r}")
                    else:
                        raise
        return
    if torch.cuda.is_available():
        with torch.cuda.device(target):
            yield
        return
    yield


def _gather_statuses(failed: bool, group, *, prior_error: Exception | None = None) -> list[bool]:
    world_size = dist.get_world_size(group=group)
    statuses: list[bool] = [False] * world_size
    try:
        dist.all_gather_object(statuses, bool(failed), group=group)
    except Exception as gather_exc:
        if prior_error is not None:
            gather_exc.add_note(f"prior local failure before collective status exchange: {prior_error!r}")
        raise
    return statuses


class SharedPages:
    """One byte buffer per rank, exported to and mapped by every other rank.

    `tensor` is this rank's buffer; `addresses` holds every rank's buffer address in
    this process, as int64 device values that kernels convert to pointers. Peer
    buffers are written only by their owners; readers must order reads after the
    owner's writes through a collective. All ranks allocate and close together,
    after native replay has drained. `ipc` is the CudaRTLibrary-compatible allocator.
    """

    def __init__(self, group, device, nbytes, *, ipc=None):
        from b12x.comm.pcie import CudaRTLibrary, allocate_shared_buffer

        if type(nbytes) is not int or nbytes <= 0 or nbytes % 16:
            raise ValueError("shared pages require a positive size of whole 16-byte packs")
        self.group = group
        self.device = _resolve_cuda_device(device)
        self.nbytes = nbytes
        # Core preparation supplies symmetric mappings that native restore reproduces.
        self._ipc = CudaRTLibrary() if ipc is None else ipc
        self._buffer = None
        self._open_remote_ptrs: list[int] = []
        self._local_freed = False
        self._closed = False

        init_error = None
        try:
            with _cuda_runtime_device(self._ipc, self.device):
                self._buffer = allocate_shared_buffer(group, nbytes, zero_fill=True, ipc=self._ipc)
                self._open_remote_ptrs = list(self._buffer.remote_ptrs)
        except Exception as exc:
            if self._buffer is None:
                raise
            # Allocation succeeded across all ranks, but restoring the caller device failed;
            # keep ownership and coordinate symmetric collective rollback below.
            init_error = exc

        if init_error is None:
            try:
                self.tensor = torch.as_tensor(_DeviceArray(self._buffer.local_ptr, nbytes), device=self.device)
                self.addresses = torch.tensor(self._buffer.peer_ptrs, dtype=torch.int64, device=self.device)
            except Exception as exc:
                init_error = exc
        try:
            init_statuses = _gather_statuses(init_error is not None, group)
        except Exception as gather_exc:
            if init_error is not None:
                init_error.add_note(f"failed to coordinate SharedPages rollback: {gather_exc!r}")
                raise init_error
            raise
        if any(init_statuses):
            error = init_error if init_error is not None else RuntimeError(
                "peer rank failed during SharedPages initialization"
            )
            try:
                self.close()
            except Exception as close_exc:
                error.add_note(f"SharedPages rollback close failure: {close_exc!r}")
            raise error

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        if exc is None:
            self.close()
            return False
        if not isinstance(exc, Exception):
            # Do not enter a blocking collective on KeyboardInterrupt / SystemExit.
            return False
        try:
            self.close()
        except Exception as close_exc:
            exc.add_note(f"SharedPages.__exit__ close failure: {close_exc!r}")
        return False

    def close(self):
        if self._closed:
            return
        sync_error = None
        if torch.cuda.is_available() and torch.cuda.is_initialized():
            try:
                torch.cuda.synchronize(self.device)
            except Exception as exc:
                sync_error = exc
        sync_statuses = _gather_statuses(sync_error is not None, self.group, prior_error=sync_error)
        if any(sync_statuses):
            if sync_error is not None:
                raise sync_error
            raise RuntimeError("peer rank failed to synchronize before SharedPages.close()")

        # Every importer unmaps before any owner frees its export.
        # Record per-handle completion inside _cuda_runtime_device so a restore error never double-closes.
        unmap_error = None
        if self._open_remote_ptrs:
            pending_remote = list(self._open_remote_ptrs)
            try:
                with _cuda_runtime_device(self._ipc, self.device):
                    remaining_remote: list[int] = []
                    for pointer in pending_remote:
                        try:
                            self._ipc.cudaIpcCloseMemHandle(pointer)
                        except Exception as exc:
                            remaining_remote.append(pointer)
                            if unmap_error is None:
                                unmap_error = exc
                            else:
                                unmap_error.add_note(f"secondary cudaIpcCloseMemHandle failure: {exc!r}")
                    self._open_remote_ptrs = remaining_remote
            except Exception as exc:
                if unmap_error is None:
                    unmap_error = exc
                else:
                    unmap_error.add_note(f"CUDA device restore failure during unmap: {exc!r}")

        unmap_statuses = _gather_statuses(
            bool(self._open_remote_ptrs) or unmap_error is not None,
            self.group,
            prior_error=unmap_error,
        )
        if any(unmap_statuses):
            if unmap_error is not None:
                raise unmap_error
            raise RuntimeError("peer rank failed to close CUDA IPC handle; retaining SharedPages local export")

        free_error = None
        if not self._local_freed:
            try:
                with _cuda_runtime_device(self._ipc, self.device):
                    self._ipc.cudaFree(self._buffer.local_ptr)
                    self._local_freed = True
            except Exception as exc:
                free_error = exc

        free_statuses = _gather_statuses(
            (not self._local_freed) or free_error is not None,
            self.group,
            prior_error=free_error,
        )
        if any(free_statuses):
            if free_error is not None:
                raise free_error
            raise RuntimeError("peer rank failed to free SharedPages local buffer")
        self._closed = True
