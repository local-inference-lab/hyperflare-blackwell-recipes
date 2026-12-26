# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""SPECTRE-GREEN: asynchronous mid-layer DFlash2 staging on an isolated CUDA Green Context.

Partitions a Blackwell SM120 GPU via CUDA Green Contexts
(``cuDevSmResourceSplitByCount`` -> ``cuDevResourceGenerateDesc`` ->
``cuGreenCtxCreate`` -> ``cuGreenCtxStreamCreate``) into:
  - ``compute_green_ctx``: runs the target model trailing layers (after
    ``tap_last``), LM head, and stochastic verification.
  - ``draft_green_ctx`` (default ``worker_sm_count=16`` minimum SMs; actual SM
    counts are queried from the CUDA driver): runs data-independent DFlash2
    staging (context projection into private staging buffers + context-only
    pre-conditioning) concurrently with the target suffix.

Correctness and lifecycle invariants:
  1. **Acceptance-gated commit**: during speculative verification, candidate
     rows cannot be committed to the persistent DFlash2 KV ring until target
     verification determines accepted counts. ``PreparedSpectreGreenDFlash2``
     therefore separates:
       - ``stage_fn(auxiliary)`` (runs overlapped on ``draft_stream`` right
         after ``tap_last``, writing strictly into private staging buffers),
       - ``commit_fn(staged_out, target_out)`` (runs on ``compute_stream``
         strictly AFTER ``join()`` once ``target_out`` / accepted counts are
         ready, guaranteeing rejected rows never pollute the committed KV ring).
  2. **Event-based cross-stream fork/join (`sync_mode="event"`)**: uses
     ``cudaEventRecord`` + ``cudaStreamWaitEvent`` anchored on the actual
     producer stream (recorded at ``on_tap_last``) and consumer stream (joined
     at ``join``), with ``record_stream`` lifetime tracking for any CUDA
     tensors crossing streams. CUDA Graph capture requires capturing directly
     on ``compute_stream`` (mismatching caller/compute capture streams fail
     closed before prefix work runs).
  3. **Strict failure recovery & resource safety**:
       - If staging (overlapped or fallback), prefix/suffix compute, or commit
         raises, in-flight draft work is poisoned and drained, compute work is
         drained before returning ownership, and any partial ``commit_fn``
         failure or undrainable GPU error latches ``_unrecovered_failure``
         fail-closed.
       - ``SpectreGreenPartition.close()`` checks every driver ``CUresult``,
         synchronizes and destroys streams strictly before destroying their
         owning Green Contexts, and retains any handle whose teardown failed.
       - Callers must retire dependent CUDA graphs and drop tensors recorded on
         partition streams (and flush PyTorch allocator cache) before ``close()``.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, fields
import gc
import struct
from typing import TYPE_CHECKING, Any

import torch

if TYPE_CHECKING:
    from ignition.preparation.execution import PersistentWorker

SPECTRE_CONTROL_BYTES = 128
SPECTRE_STOP_FLAG_OFFSET = 0
SPECTRE_POISON_FLAG_OFFSET = 4
SPECTRE_SUBMITTED_EPOCH_OFFSET = 8
SPECTRE_JOINED_EPOCH_OFFSET = 12
SPECTRE_METRICS_OFFSET = 16
SPECTRE_METRICS_COUNT = 8
SPECTRE_DEFAULT_WORKER_SMS = 16
SPECTRE_SYNC_MODES = ("event",)
_UINT32_MAX = 0xFFFFFFFF


@dataclass(frozen=True)
class SpectreGreenConfig:
    """Configuration for spatially partitioned asynchronous DFlash2 staging."""

    worker_sm_count: int = SPECTRE_DEFAULT_WORKER_SMS
    tap_layer_ids: tuple[int, ...] = (15, 23, 31, 39, 47)
    num_target_layers: int = 64
    sync_mode: str = "event"
    enable_fallback: bool = True
    control_buffer_name: str = "spectre_green_dflash2_control"

    def __post_init__(self) -> None:
        if type(self.worker_sm_count) is not int or self.worker_sm_count <= 0:
            raise ValueError(
                f"worker_sm_count must be a positive integer, got {self.worker_sm_count!r}"
            )
        if type(self.num_target_layers) is not int or self.num_target_layers <= 1:
            raise ValueError(
                f"num_target_layers must be an integer > 1, got {self.num_target_layers!r}"
            )
        if not isinstance(self.tap_layer_ids, tuple) or not self.tap_layer_ids:
            raise ValueError("tap_layer_ids must be a non-empty tuple of ints")
        prev = -1
        for layer_id in self.tap_layer_ids:
            if type(layer_id) is not int:
                raise ValueError(
                    f"tap_layer_ids entries must be ints, got {layer_id!r}"
                )
            if layer_id <= prev or layer_id >= self.num_target_layers:
                raise ValueError(
                    f"tap_layer_ids must be strictly increasing within [0, {self.num_target_layers}), "
                    f"got {self.tap_layer_ids!r}"
                )
            prev = layer_id
        if self.sync_mode not in SPECTRE_SYNC_MODES:
            raise ValueError(
                f"sync_mode must be one of {SPECTRE_SYNC_MODES}, got {self.sync_mode!r}"
            )
        if not self.control_buffer_name or not isinstance(self.control_buffer_name, str):
            raise ValueError("control_buffer_name must be a non-empty string")

    @property
    def tap_last_layer_id(self) -> int:
        return self.tap_layer_ids[-1]

    @property
    def trailing_target_layers(self) -> int:
        return self.num_target_layers - 1 - self.tap_last_layer_id

    @property
    def overlap_window_fraction(self) -> float:
        return self.trailing_target_layers / float(self.num_target_layers)


@dataclass(frozen=True)
class SpectreGreenMetrics:
    """Host-decoded metrics from the 8 x uint64 control-block counter region."""

    rounds_started: int = 0
    rounds_overlapped: int = 0
    rounds_fallback: int = 0
    tap_signals: int = 0
    draft_joins: int = 0
    poison_events: int = 0
    last_submitted_epoch: int = 0
    last_joined_epoch: int = 0


def decode_spectre_metrics(raw: bytes | bytearray | memoryview | torch.Tensor) -> SpectreGreenMetrics:
    """Decode the 8 x uint64 little-endian metrics block."""
    if isinstance(raw, torch.Tensor):
        buf = bytes(raw.detach().to("cpu", dtype=torch.uint8).contiguous().view(-1).tolist())
    else:
        buf = bytes(raw)
    if len(buf) < SPECTRE_METRICS_COUNT * 8:
        raise ValueError(
            f"expected at least {SPECTRE_METRICS_COUNT * 8} bytes for metrics, got {len(buf)}"
        )
    vals = struct.unpack("<8Q", buf[: SPECTRE_METRICS_COUNT * 8])
    return SpectreGreenMetrics(
        rounds_started=vals[0],
        rounds_overlapped=vals[1],
        rounds_fallback=vals[2],
        tap_signals=vals[3],
        draft_joins=vals[4],
        poison_events=vals[5],
        last_submitted_epoch=vals[6],
        last_joined_epoch=vals[7],
    )


def encode_spectre_metrics(metrics: SpectreGreenMetrics) -> bytes:
    """Encode a ``SpectreGreenMetrics`` snapshot into 64 little-endian bytes."""
    return struct.pack(
        "<8Q",
        int(metrics.rounds_started),
        int(metrics.rounds_overlapped),
        int(metrics.rounds_fallback),
        int(metrics.tap_signals),
        int(metrics.draft_joins),
        int(metrics.poison_events),
        int(metrics.last_submitted_epoch),
        int(metrics.last_joined_epoch),
    )


class SpectreGreenControlBlock:
    """128-byte host-owned control block for stop/poison/epoch/metrics state.

    Layout (little-endian, 8-byte aligned):
      - ``[0..4)``   ``stop_flag`` (uint32, compatible with Ignition ``PersistentWorker``)
      - ``[4..8)``   ``poison_flag`` (uint32)
      - ``[8..12)``  ``submitted_epoch`` (uint32, host-submitted tap sequence)
      - ``[12..16)`` ``joined_epoch`` (uint32, host-joined event sequence)
      - ``[16..80)`` ``metrics`` (uint64[8])
      - ``[80..128)`` reserved zero padding
    """

    def __init__(
        self,
        host_view: torch.Tensor,
        *,
        device_view: torch.Tensor | None = None,
        buffer_name: str = "spectre_green_dflash2_control",
    ) -> None:
        if (
            host_view.device.type != "cpu"
            or host_view.ndim != 1
            or host_view.dtype != torch.uint8
            or host_view.numel() < SPECTRE_CONTROL_BYTES
            or not host_view.is_contiguous()
        ):
            raise ValueError(
                f"host_view must be a flat contiguous CPU uint8 tensor with >= {SPECTRE_CONTROL_BYTES} bytes"
            )
        if int(host_view.data_ptr()) % 8 != 0:
            raise ValueError("host_view must be 8-byte aligned")
        self.host_view = host_view
        self.device_view = host_view if device_view is None else device_view
        self.buffer_name = buffer_name

    @classmethod
    def allocate(
        cls,
        *,
        storage: Any | None = None,
        buffer_name: str = "spectre_green_dflash2_control",
    ) -> SpectreGreenControlBlock:
        """Allocate a zero-initialized 128-byte control block (MappedHost if storage supplied)."""
        if storage is not None:
            region = storage.host_allocate(
                buffer_name, (SPECTRE_CONTROL_BYTES,), torch.uint8
            )
            region.host_view.zero_()
            return cls(
                region.host_view,
                device_view=region.device_view,
                buffer_name=buffer_name,
            )
        buf = torch.zeros((SPECTRE_CONTROL_BYTES,), dtype=torch.uint8, device="cpu")
        return cls(buf, device_view=buf, buffer_name=buffer_name)

    def _raw_bytes(self) -> memoryview:
        return memoryview(self.host_view.numpy())

    def _read_u32(self, offset: int) -> int:
        return struct.unpack_from("<I", self._raw_bytes(), offset)[0]

    def _write_u32(self, offset: int, value: int) -> None:
        if type(value) is not int or not 0 <= value <= _UINT32_MAX:
            raise ValueError(f"uint32 value out of range [0, {_UINT32_MAX}]: {value!r}")
        struct.pack_into("<I", self._raw_bytes(), offset, value)

    def _read_u64_metric(self, index: int) -> int:
        if not 0 <= index < SPECTRE_METRICS_COUNT:
            raise IndexError(f"metric index out of range: {index}")
        return struct.unpack_from("<Q", self._raw_bytes(), SPECTRE_METRICS_OFFSET + index * 8)[0]

    def _write_u64_metric(self, index: int, value: int) -> None:
        if not 0 <= index < SPECTRE_METRICS_COUNT:
            raise IndexError(f"metric index out of range: {index}")
        val = int(value) & 0xFFFFFFFFFFFFFFFF
        struct.pack_into("<Q", self._raw_bytes(), SPECTRE_METRICS_OFFSET + index * 8, val)

    @property
    def stop_flag(self) -> int:
        return self._read_u32(SPECTRE_STOP_FLAG_OFFSET)

    @property
    def poison_flag(self) -> int:
        return self._read_u32(SPECTRE_POISON_FLAG_OFFSET)

    @property
    def submitted_epoch(self) -> int:
        return self._read_u32(SPECTRE_SUBMITTED_EPOCH_OFFSET)

    @property
    def joined_epoch(self) -> int:
        return self._read_u32(SPECTRE_JOINED_EPOCH_OFFSET)

    def is_halted(self) -> bool:
        return self.stop_flag != 0 or self.poison_flag != 0

    def request_stop(self) -> None:
        self._write_u32(SPECTRE_STOP_FLAG_OFFSET, 1)

    def set_poison(self, code: int = 1) -> None:
        if type(code) is not int or not 1 <= code <= _UINT32_MAX:
            raise ValueError(f"poison code must be an int in [1, {_UINT32_MAX}], got {code!r}")
        was_poisoned = self.poison_flag != 0
        self._write_u32(SPECTRE_POISON_FLAG_OFFSET, code)
        if not was_poisoned:
            self.increment_metric(5, 1)

    def clear_halt_flags(self) -> None:
        self._write_u32(SPECTRE_STOP_FLAG_OFFSET, 0)
        self._write_u32(SPECTRE_POISON_FLAG_OFFSET, 0)

    def advance_submitted_epoch(self) -> int:
        nxt = (self.submitted_epoch + 1) & _UINT32_MAX
        if nxt == 0:
            nxt = 1
        self._write_u32(SPECTRE_SUBMITTED_EPOCH_OFFSET, nxt)
        self._write_u64_metric(6, nxt)
        return nxt

    def record_joined_epoch(self, epoch: int) -> None:
        self._write_u32(SPECTRE_JOINED_EPOCH_OFFSET, int(epoch) & _UINT32_MAX)
        self._write_u64_metric(7, int(epoch) & _UINT32_MAX)

    def increment_metric(self, index: int, delta: int = 1) -> None:
        cur = self._read_u64_metric(index)
        self._write_u64_metric(index, (cur + int(delta)) & 0xFFFFFFFFFFFFFFFF)

    def snapshot_metrics(self) -> SpectreGreenMetrics:
        mv = self._raw_bytes()[
            SPECTRE_METRICS_OFFSET : SPECTRE_METRICS_OFFSET + SPECTRE_METRICS_COUNT * 8
        ]
        return decode_spectre_metrics(mv)


def _check_cu(result: Any, op_name: str) -> None:
    rc = result[0] if isinstance(result, tuple) else result
    rc_int = int(rc)
    if rc_int != 0:
        raise RuntimeError(f"CUDA driver call {op_name} failed with CUresult={rc_int}")


def _make_external_stream(stream_handle: Any, device: torch.device) -> Any:
    return torch.cuda.ExternalStream(int(stream_handle), device=device)


def _same_stream(a: Any | None, b: Any | None) -> bool:
    if a is b:
        return True
    if a is None or b is None:
        return False
    a_ptr = getattr(a, "cuda_stream", None)
    b_ptr = getattr(b, "cuda_stream", None)
    if isinstance(a_ptr, int) and isinstance(b_ptr, int):
        return a_ptr == b_ptr
    return False


def _is_stream_capturing(stream: Any) -> bool:
    if stream is None or not torch.cuda.is_available():
        return False
    if not isinstance(stream, torch.cuda.Stream):
        return False
    is_cap = getattr(torch.cuda, "is_current_stream_capturing", None)
    if is_cap is None:
        return False
    with torch.cuda.stream(stream):
        return bool(is_cap())


def _record_stream_recursive(obj: Any, stream: Any) -> None:
    """Call ``tensor.record_stream(stream)`` on any CUDA tensors crossing streams."""
    if stream is None or not isinstance(stream, torch.cuda.Stream):
        return
    if isinstance(obj, torch.Tensor):
        if obj.is_cuda:
            obj.record_stream(stream)
    elif isinstance(obj, (tuple, list)):
        for item in obj:
            _record_stream_recursive(item, stream)
    elif isinstance(obj, dict):
        for item in obj.values():
            _record_stream_recursive(item, stream)


class SpectreGreenPartition:
    """Owns spatially partitioned compute + draft CUDA Green Contexts and streams.

    Splits a CUDA device's SMs via ``cuDevSmResourceSplitByCount`` into:
      - ``draft_green_ctx`` (``draft_sm_count`` SMs >= requested ``worker_sm_count``)
      - ``compute_green_ctx`` (``compute_sm_count`` remaining SMs)

    Both streams are created with ``CU_STREAM_NON_BLOCKING`` inside their
    respective Green Contexts. Callers MUST retire dependent CUDA graphs and
    release any tensors recorded on ``compute_stream`` or ``draft_stream``
    (followed by ``gc.collect()``, ``torch.cuda.synchronize()``, and
    ``torch.cuda.empty_cache()``) before calling ``close()``.
    """

    def __init__(
        self,
        *,
        device_ordinal: int,
        total_sm_count: int,
        compute_sm_count: int,
        draft_sm_count: int,
        compute_ctx: Any,
        draft_ctx: Any,
        compute_cu_stream: Any,
        draft_cu_stream: Any,
        compute_stream: Any,
        draft_stream: Any,
        driver: Any,
    ) -> None:
        self.device_ordinal = int(device_ordinal)
        self.device = torch.device("cuda", self.device_ordinal)
        self.total_sm_count = int(total_sm_count)
        self.compute_sm_count = int(compute_sm_count)
        self.draft_sm_count = int(draft_sm_count)
        self._compute_ctx = compute_ctx
        self._draft_ctx = draft_ctx
        self._compute_cu_stream = compute_cu_stream
        self._draft_cu_stream = draft_cu_stream
        self.compute_stream = compute_stream
        self.draft_stream = draft_stream
        self._driver = driver
        self._closing = False
        self._closed = False

    @property
    def closed(self) -> bool:
        return self._closed or self._closing

    @classmethod
    def create(
        cls,
        device: int | torch.device = 0,
        *,
        worker_sm_count: int = SPECTRE_DEFAULT_WORKER_SMS,
        driver: Any | None = None,
        stream_factory: Callable[[Any, torch.device], Any] | None = None,
    ) -> SpectreGreenPartition:
        """Partition ``device`` into compute + draft Green Contexts with isolated streams."""
        if type(worker_sm_count) is not int or worker_sm_count <= 0:
            raise ValueError(
                f"worker_sm_count must be a positive integer, got {worker_sm_count!r}"
            )
        if isinstance(device, torch.device):
            if device.type != "cuda":
                raise ValueError(f"SpectreGreenPartition requires a CUDA device, got {device}")
            if device.index is not None:
                device_ordinal = int(device.index)
            elif driver is None:
                device_ordinal = int(torch.cuda.current_device())
            else:
                device_ordinal = 0
        else:
            device_ordinal = int(device)

        if driver is None:
            from cuda.bindings import driver as cuda_driver

            driver = cuda_driver
            if not torch.cuda.is_initialized():
                torch.cuda.init()
            torch.cuda.set_device(device_ordinal)

        if stream_factory is None:
            stream_factory = _make_external_stream

        res = driver.cuDeviceGet(device_ordinal)
        _check_cu(res, "cuDeviceGet")
        cu_dev = res[1]

        res_type = driver.CUdevResourceType.CU_DEV_RESOURCE_TYPE_SM
        res = driver.cuDeviceGetDevResource(cu_dev, res_type)
        _check_cu(res, "cuDeviceGetDevResource")
        full_sm_res = res[1]
        total_sms = int(full_sm_res.sm.smCount)
        if worker_sm_count >= total_sms:
            raise ValueError(
                f"worker_sm_count ({worker_sm_count}) must be strictly less than "
                f"device total SM count ({total_sms})"
            )

        res = driver.cuDevSmResourceSplitByCount(1, full_sm_res, 0, worker_sm_count)
        _check_cu(res, "cuDevSmResourceSplitByCount")
        draft_groups, nb_groups, compute_res = res[1], res[2], res[3]
        if int(nb_groups) < 1 or not draft_groups:
            raise RuntimeError(
                f"cuDevSmResourceSplitByCount produced 0 draft groups for worker_sm_count={worker_sm_count}"
            )
        draft_res = draft_groups[0]
        actual_draft_sms = int(draft_res.sm.smCount)
        actual_compute_sms = int(compute_res.sm.smCount)
        if actual_draft_sms < worker_sm_count or actual_compute_sms <= 0:
            raise RuntimeError(
                f"invalid SM split: draft={actual_draft_sms}, compute={actual_compute_sms}, total={total_sms}"
            )

        res = driver.cuDevResourceGenerateDesc([draft_res], 1)
        _check_cu(res, "cuDevResourceGenerateDesc(draft)")
        draft_desc = res[1]

        res = driver.cuDevResourceGenerateDesc([compute_res], 1)
        _check_cu(res, "cuDevResourceGenerateDesc(compute)")
        compute_desc = res[1]

        draft_ctx: Any | None = None
        compute_ctx: Any | None = None
        draft_cu_stream: Any | None = None
        compute_cu_stream: Any | None = None
        try:
            ctx_flags = int(driver.CUgreenCtxCreate_flags.CU_GREEN_CTX_DEFAULT_STREAM)
            res = driver.cuGreenCtxCreate(draft_desc, cu_dev, ctx_flags)
            _check_cu(res, "cuGreenCtxCreate(draft)")
            draft_ctx = res[1]

            res = driver.cuGreenCtxCreate(compute_desc, cu_dev, ctx_flags)
            _check_cu(res, "cuGreenCtxCreate(compute)")
            compute_ctx = res[1]

            stream_flags = int(driver.CUstream_flags.CU_STREAM_NON_BLOCKING)
            res = driver.cuGreenCtxStreamCreate(draft_ctx, stream_flags, 0)
            _check_cu(res, "cuGreenCtxStreamCreate(draft)")
            draft_cu_stream = res[1]

            res = driver.cuGreenCtxStreamCreate(compute_ctx, stream_flags, 0)
            _check_cu(res, "cuGreenCtxStreamCreate(compute)")
            compute_cu_stream = res[1]

            torch_dev = torch.device("cuda", device_ordinal)
            draft_stream = stream_factory(draft_cu_stream, torch_dev)
            compute_stream = stream_factory(compute_cu_stream, torch_dev)
            return cls(
                device_ordinal=device_ordinal,
                total_sm_count=total_sms,
                compute_sm_count=actual_compute_sms,
                draft_sm_count=actual_draft_sms,
                compute_ctx=compute_ctx,
                draft_ctx=draft_ctx,
                compute_cu_stream=compute_cu_stream,
                draft_cu_stream=draft_cu_stream,
                compute_stream=compute_stream,
                draft_stream=draft_stream,
                driver=driver,
            )
        except BaseException as orig_exc:
            rollback_errors: list[str] = []
            # Destroy each stream strictly before its owning Green Context; never destroy
            # a Green Context whose child stream failed to destroy.
            for st, ctx, label in (
                (compute_cu_stream, compute_ctx, "compute"),
                (draft_cu_stream, draft_ctx, "draft"),
            ):
                stream_ok = True
                if st is not None:
                    try:
                        _check_cu(driver.cuStreamDestroy(st), f"cuStreamDestroy(rollback:{label})")
                    except Exception as exc:
                        stream_ok = False
                        rollback_errors.append(str(exc))
                if ctx is not None and stream_ok:
                    try:
                        _check_cu(
                            driver.cuGreenCtxDestroy(ctx),
                            f"cuGreenCtxDestroy(rollback:{label})",
                        )
                    except Exception as exc:
                        rollback_errors.append(str(exc))
            if rollback_errors:
                orig_exc.add_note(
                    f"rollback cleanup also reported: {'; '.join(rollback_errors)}"
                )
            raise

    def close(self) -> None:
        """Synchronize and destroy streams before green contexts; retain handles on failure."""
        if self._closed:
            return
        # Block new submissions immediately while keeping close() retryable on failure.
        self._closing = True
        errors: list[Exception] = []

        # Reclaim cyclic garbage, release cached per-stream cuBLAS/cuBLASLt workspaces,
        # and flush PyTorch caching-allocator events WHILE Green Context streams are still
        # valid so CUDACachingAllocator::insert_events never calls cuEventRecord on a
        # destroyed Green Context stream.
        if torch.cuda.is_available() and (
            isinstance(self.compute_stream, torch.cuda.Stream)
            or isinstance(self.draft_stream, torch.cuda.Stream)
        ):
            try:
                gc.collect()
                if self._compute_cu_stream is not None and hasattr(self._driver, "cuStreamSynchronize"):
                    _check_cu(
                        self._driver.cuStreamSynchronize(self._compute_cu_stream),
                        "cuStreamSynchronize(compute:pre-flush)",
                    )
                if self._draft_cu_stream is not None and hasattr(self._driver, "cuStreamSynchronize"):
                    _check_cu(
                        self._driver.cuStreamSynchronize(self._draft_cu_stream),
                        "cuStreamSynchronize(draft:pre-flush)",
                    )
                clear_cublas = getattr(torch._C, "_cuda_clearCublasWorkspaces", None)
                if clear_cublas is not None:
                    clear_cublas()
                gc.collect()
                torch.cuda.synchronize(self.device)
                torch.cuda.empty_cache()
            except Exception as exc:
                errors.append(exc)

        # 1. Compute stream -> compute green context (never destroy context while stream lives).
        if self._compute_cu_stream is not None:
            try:
                if hasattr(self._driver, "cuStreamSynchronize"):
                    _check_cu(
                        self._driver.cuStreamSynchronize(self._compute_cu_stream),
                        "cuStreamSynchronize(compute)",
                    )
                _check_cu(
                    self._driver.cuStreamDestroy(self._compute_cu_stream),
                    "cuStreamDestroy(compute)",
                )
                self._compute_cu_stream = None
                self.compute_stream = None
            except Exception as exc:
                errors.append(exc)

        # 2. Draft stream -> draft green context.
        if self._draft_cu_stream is not None:
            try:
                if hasattr(self._driver, "cuStreamSynchronize"):
                    _check_cu(
                        self._driver.cuStreamSynchronize(self._draft_cu_stream),
                        "cuStreamSynchronize(draft)",
                    )
                _check_cu(
                    self._driver.cuStreamDestroy(self._draft_cu_stream),
                    "cuStreamDestroy(draft)",
                )
                self._draft_cu_stream = None
                self.draft_stream = None
            except Exception as exc:
                errors.append(exc)

        if self._compute_ctx is not None and self._compute_cu_stream is None:
            try:
                _check_cu(
                    self._driver.cuGreenCtxDestroy(self._compute_ctx),
                    "cuGreenCtxDestroy(compute)",
                )
                self._compute_ctx = None
            except Exception as exc:
                errors.append(exc)

        if self._draft_ctx is not None and self._draft_cu_stream is None:
            try:
                _check_cu(
                    self._driver.cuGreenCtxDestroy(self._draft_ctx),
                    "cuGreenCtxDestroy(draft)",
                )
                self._draft_ctx = None
            except Exception as exc:
                errors.append(exc)

        if (
            self._compute_cu_stream is None
            and self._draft_cu_stream is None
            and self._compute_ctx is None
            and self._draft_ctx is None
        ):
            self._closed = True
        if errors:
            raise RuntimeError(
                f"SpectreGreenPartition.close() encountered {len(errors)} error(s): {errors[0]}"
            ) from errors[0]

    def __enter__(self) -> SpectreGreenPartition:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()


class _NullStreamContext:
    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False


def _stream_ctx(stream: Any):
    if stream is None:
        return _NullStreamContext()
    if isinstance(stream, torch.cuda.Stream):
        return torch.cuda.stream(stream)
    if hasattr(stream, "__enter__") and hasattr(stream, "__exit__"):
        return stream
    return _NullStreamContext()


def _resolve_active_stream(explicit_stream: Any | None) -> Any | None:
    if explicit_stream is not None:
        return explicit_stream
    if torch.cuda.is_available():
        return torch.cuda.current_stream()
    return None


def _default_event_factory() -> Any:
    return torch.cuda.Event(enable_timing=False)


class SpectreGreenDraftController:
    """State machine orchestrating mid-layer tap signaling and isolated Green Context staging.

    Lifecycle per step:
      1. ``on_tap_last(auxiliary, stage_fn=..., compute_stream=...)``:
         resolves the actual producer stream (explicit ``compute_stream`` or
         current active CUDA stream), records ``tap_ready_event`` on that
         producer stream, waits on ``partition.draft_stream``, records tensor
         lifetime via ``record_stream``, executes ``stage_fn(auxiliary)`` into
         private staging storage on ``draft_stream``, and records ``draft_done_event``.
      2. ``join(target_stream=...)``:
         waits ``target_stream`` (defaulting to the round's producer stream) on
         ``draft_done_event`` (or ``fallback_done_event`` if fallback ran on a
         different stream), records returned tensors onto ``target_stream``,
         and returns ``staged_out``.
    """

    def __init__(
        self,
        config: SpectreGreenConfig,
        *,
        partition: SpectreGreenPartition | None = None,
        control: SpectreGreenControlBlock | None = None,
        event_factory: Callable[[], Any] | None = None,
    ) -> None:
        self.config = config
        self.partition = partition
        self.control = (
            SpectreGreenControlBlock.allocate(buffer_name=config.control_buffer_name)
            if control is None
            else control
        )
        if event_factory is None:
            event_factory = _default_event_factory
        self._event_factory = event_factory
        self._tap_ready_event: Any | None = None
        self._draft_done_event: Any | None = None
        self._fallback_done_event: Any | None = None
        self._in_flight: bool = False
        self._in_flight_overlapped: bool = False
        self._in_flight_epoch: int = 0
        self._in_flight_owner: object | None = None
        self._round_producer_stream: Any | None = None
        self._pending_staged: Any = None
        self._unrecovered_failure: bool = False

    @property
    def in_flight(self) -> bool:
        return self._in_flight

    @property
    def in_flight_owner(self) -> object | None:
        return self._in_flight_owner

    @property
    def unrecovered_failure(self) -> bool:
        return self._unrecovered_failure

    def mark_unrecovered_failure(self, *, poison_code: int = 6) -> None:
        """Fail-closed latch when persistent state or GPU completion cannot be proven clean."""
        self.control.set_poison(poison_code)
        self._unrecovered_failure = True

    def _can_overlap(self) -> bool:
        return (
            not self._unrecovered_failure
            and not self.control.is_halted()
            and self.partition is not None
            and not self.partition.closed
            and self.partition.draft_stream is not None
        )

    def _ensure_events(self) -> tuple[Any, Any, Any]:
        if self._tap_ready_event is None:
            self._tap_ready_event = self._event_factory()
        if self._draft_done_event is None:
            self._draft_done_event = self._event_factory()
        if self._fallback_done_event is None:
            self._fallback_done_event = self._event_factory()
        return self._tap_ready_event, self._draft_done_event, self._fallback_done_event

    def _drain_stream_on_failure(self, stream: Any | None) -> None:
        """Ensure no GPU work remains active on ``stream`` before releasing ownership."""
        if stream is None:
            return
        if _is_stream_capturing(stream):
            self._unrecovered_failure = True
            return
        sync_fn = getattr(stream, "synchronize", None)
        if sync_fn is None:
            return
        try:
            sync_fn()
        except Exception:
            self._unrecovered_failure = True

    def on_tap_last(
        self,
        auxiliary: Any,
        *,
        stage_fn: Callable[[Any], Any],
        compute_stream: Any | None = None,
        owner: object | None = None,
    ) -> bool:
        """Signal tap completion and launch data-independent DFlash2 staging on the draft Green Context.

        Returns ``True`` if launched asynchronously on the Green Context, or
        ``False`` if executed via serial fallback on the producer stream.
        """
        if self._unrecovered_failure:
            raise RuntimeError(
                "SpectreGreenDraftController has an unrecovered GPU failure and cannot continue"
            )
        if self._in_flight:
            self.control.set_poison(2)
            raise RuntimeError(
                "SpectreGreenDraftController.on_tap_last() called while a previous round is still in flight"
            )

        producer_stream = _resolve_active_stream(compute_stream)
        capturing = _is_stream_capturing(producer_stream)
        if capturing and self.control.is_halted():
            raise RuntimeError(
                "cannot capture SPECTRE-GREEN graph while stop_flag or poison_flag is set"
            )

        self.control.increment_metric(0, 1)  # rounds_started
        epoch = self.control.advance_submitted_epoch()
        self.control.increment_metric(3, 1)  # tap_signals

        if not self._can_overlap():
            if not self.config.enable_fallback:
                raise RuntimeError(
                    "SPECTRE-GREEN overlap unavailable (halted or no active Green Context) "
                    "and enable_fallback=False"
                )
            _, _, fb_evt = self._ensure_events()
            try:
                with _stream_ctx(producer_stream):
                    staged_out = stage_fn(auxiliary)
                    if producer_stream is not None:
                        fb_evt.record(producer_stream)
            except BaseException:
                self.control.set_poison(3)
                self._drain_stream_on_failure(producer_stream)
                raise
            self._pending_staged = staged_out
            self._round_producer_stream = producer_stream
            self._in_flight = True
            self._in_flight_overlapped = False
            self._in_flight_epoch = epoch
            self._in_flight_owner = owner
            self.control.increment_metric(2, 1)  # rounds_fallback
            return False

        assert self.partition is not None
        d_stream = self.partition.draft_stream
        tap_evt, done_evt, _ = self._ensure_events()

        try:
            if producer_stream is not None:
                tap_evt.record(producer_stream)
            else:
                tap_evt.record()
            d_stream.wait_event(tap_evt)
            _record_stream_recursive(auxiliary, d_stream)
            with _stream_ctx(d_stream):
                staged_out = stage_fn(auxiliary)
                done_evt.record(d_stream)
        except BaseException:
            self.control.set_poison(3)
            self._drain_stream_on_failure(d_stream)
            if not self._unrecovered_failure:
                self._in_flight = False
                self._in_flight_overlapped = False
                self._in_flight_owner = None
                self._round_producer_stream = None
                self._pending_staged = None
            raise

        self._pending_staged = staged_out
        self._round_producer_stream = producer_stream
        self._in_flight = True
        self._in_flight_overlapped = True
        self._in_flight_epoch = epoch
        self._in_flight_owner = owner
        return True

    def join(self, *, target_stream: Any | None = None) -> Any:
        """Join the draft stream onto ``target_stream`` (defaulting to producer stream) and return staged output."""
        if self._unrecovered_failure:
            raise RuntimeError(
                "SpectreGreenDraftController has an unrecovered GPU failure and cannot join"
            )
        if not self._in_flight:
            raise RuntimeError(
                "SpectreGreenDraftController.join() called with no in-flight round"
            )

        staged_out = self._pending_staged
        epoch = self._in_flight_epoch
        overlapped = self._in_flight_overlapped
        producer_stream = self._round_producer_stream
        consumer_stream = producer_stream if target_stream is None else target_stream

        try:
            if overlapped:
                assert self._draft_done_event is not None
                if consumer_stream is not None:
                    consumer_stream.wait_event(self._draft_done_event)
                    _record_stream_recursive(staged_out, consumer_stream)
                else:
                    self._draft_done_event.synchronize()
                self.control.increment_metric(1, 1)  # rounds_overlapped
            else:
                # Serial fallback ran on producer_stream; if consumer_stream differs, order them!
                if (
                    producer_stream is not None
                    and consumer_stream is not None
                    and not _same_stream(consumer_stream, producer_stream)
                ):
                    assert self._fallback_done_event is not None
                    consumer_stream.wait_event(self._fallback_done_event)
                    _record_stream_recursive(staged_out, consumer_stream)
            self.control.increment_metric(4, 1)  # draft_joins
            self.control.record_joined_epoch(epoch)
        except BaseException:
            self.control.set_poison(4)
            if overlapped and self.partition is not None and self.partition.draft_stream is not None:
                self._drain_stream_on_failure(self.partition.draft_stream)
            elif not overlapped:
                self._drain_stream_on_failure(producer_stream)
            if not self._unrecovered_failure:
                self._in_flight = False
                self._in_flight_overlapped = False
                self._in_flight_owner = None
                self._round_producer_stream = None
                self._pending_staged = None
            raise

        self._in_flight = False
        self._in_flight_overlapped = False
        self._in_flight_owner = None
        self._round_producer_stream = None
        self._pending_staged = None
        return staged_out

    def abort_in_flight(self) -> None:
        """Explicitly poison and drain an in-flight round (e.g. if target suffix raised)."""
        if not self._in_flight:
            return
        self.control.set_poison(5)
        if (
            self._in_flight_overlapped
            and self.partition is not None
            and self.partition.draft_stream is not None
        ):
            self._drain_stream_on_failure(self.partition.draft_stream)
        elif not self._in_flight_overlapped:
            self._drain_stream_on_failure(self._round_producer_stream)
        if not self._unrecovered_failure:
            self._in_flight = False
            self._in_flight_overlapped = False
            self._in_flight_owner = None
            self._round_producer_stream = None
            self._pending_staged = None


class PreparedSpectreGreenDFlash2:
    """High-level coordinator enforcing acceptance-gated commit and single-owner dispatch.

    Separates:
      - ``stage_fn(auxiliary)``: data-independent DFlash2 context projection /
        private staging overlapped on the 16-SM draft Green Context while target
        layers ``tap_last + 1 .. N - 1`` + LM head + verification execute.
      - ``commit_fn(staged_out, target_out)`` (optional): acceptance-gated KV
        ring commit + token-conditioned draft head executed strictly AFTER
        ``join()`` on ``compute_stream``, ensuring rejected verification tokens
        never pollute committed draft KV state.
    """

    def __init__(
        self,
        controller: SpectreGreenDraftController,
        *,
        stage_fn: Callable[[Any], Any],
        commit_fn: Callable[[Any, Any], Any] | None = None,
    ) -> None:
        self.controller = controller
        self.stage_fn = stage_fn
        self.commit_fn = commit_fn

    def bind_capture(
        self,
        capture: Any,
        *,
        compute_stream: Any | None = None,
        replace: bool = False,
    ) -> None:
        """Attach a one-shot-per-round ``on_tap_complete`` callback to ``PreparedContextCapture``."""
        if not hasattr(capture, "on_tap_complete"):
            raise TypeError(
                "capture object does not support the opt-in on_tap_complete hook"
            )
        if capture.on_tap_complete is not None and not replace:
            raise RuntimeError(
                "capture already has an on_tap_complete callback bound (pass replace=True to override)"
            )

        def _trigger(state: tuple[Any, ...]) -> None:
            auxiliary = state[0]
            active_stream = _resolve_active_stream(None)
            if (
                compute_stream is not None
                and active_stream is not None
                and not _same_stream(active_stream, compute_stream)
            ):
                raise RuntimeError(
                    "PreparedContextCapture wrote on a different CUDA stream than the bound compute_stream"
                )
            producer = active_stream if compute_stream is None else compute_stream
            self.controller.on_tap_last(
                auxiliary,
                stage_fn=self.stage_fn,
                compute_stream=producer,
                owner=self,
            )

        capture.on_tap_complete = _trigger

    def run_step(
        self,
        *,
        target_prefix_fn: Callable[[], Any],
        target_suffix_fn: Callable[[Any], Any],
        compute_stream: Any | None = None,
        cross_stream_inputs: tuple[Any, ...] = (),
    ) -> tuple[Any, Any, Any]:
        """Execute one overlapped target + DFlash2 step and return ``(target_out, staged_out, commit_out)``.

        Single-owner dispatch:
          - Rejects pre-existing in-flight controller state at entry.
          - If a bound ``PreparedContextCapture`` hook owned by THIS runner
            launched ``on_tap_last`` during ``target_prefix_fn``, ``run_step``
            does NOT double-dispatch; if a different runner launched on the
            shared controller, ``run_step`` aborts and raises.
        Stream & capture contracts:
          - Caller-to-compute and compute-to-caller ordering events are emitted
            whenever ``compute_stream`` differs from the caller's active stream.
          - Pass caller-owned inputs referenced by closures in
            ``cross_stream_inputs`` when invoking from a different stream so
            ``record_stream`` protects their allocator lifetime.
          - CUDA Graph capture requires ``caller_stream`` and ``compute_stream``
            to be the same stream; mismatching capture streams fail closed
            before running ``target_prefix_fn``.
        """
        if self.controller.unrecovered_failure:
            raise RuntimeError(
                "SpectreGreenDraftController has an unrecovered GPU failure and cannot run_step()"
            )
        if self.controller.in_flight:
            raise RuntimeError(
                "SpectreGreenDraftController already has an in-flight round on entry to run_step()"
            )

        caller_stream = _resolve_active_stream(None)
        c_stream = (
            self.controller.partition.compute_stream
            if compute_stream is None and self.controller.partition is not None
            else compute_stream
        )
        cross_caller = (
            caller_stream is not None
            and c_stream is not None
            and not _same_stream(caller_stream, c_stream)
        )
        if cross_caller and (
            _is_stream_capturing(caller_stream) or _is_stream_capturing(c_stream)
        ):
            raise RuntimeError(
                "CUDA Graph capture requires caller_stream and compute_stream to match; "
                "capture directly on compute_stream"
            )

        if cross_caller:
            entry_evt = self.controller._event_factory()
            entry_evt.record(caller_stream)
            c_stream.wait_event(entry_evt)
            if cross_stream_inputs:
                _record_stream_recursive(cross_stream_inputs, c_stream)

        entered_compute = False
        entered_commit = False
        try:
            entered_compute = True
            with _stream_ctx(c_stream):
                hidden_mid, auxiliary = target_prefix_fn()
            if c_stream is not None:
                _record_stream_recursive((hidden_mid, auxiliary), c_stream)

            if self.controller.in_flight:
                if self.controller.in_flight_owner is not self:
                    self.controller.abort_in_flight()
                    raise RuntimeError(
                        "In-flight SPECTRE-GREEN round was launched by a different runner"
                    )
            else:
                self.controller.on_tap_last(
                    auxiliary,
                    stage_fn=self.stage_fn,
                    compute_stream=c_stream,
                    owner=self,
                )

            with _stream_ctx(c_stream):
                target_out = target_suffix_fn(hidden_mid)
            staged_out = self.controller.join(target_stream=c_stream)
            if self.commit_fn is not None:
                entered_commit = True
                with _stream_ctx(c_stream):
                    commit_out = self.commit_fn(staged_out, target_out)
            else:
                commit_out = None
        except BaseException:
            if self.controller.in_flight:
                self.controller.abort_in_flight()
            if entered_commit:
                # Partial commit may have modified persistent KV ring state: fail closed.
                self.controller.mark_unrecovered_failure(poison_code=6)
            if entered_compute and c_stream is not None:
                self.controller._drain_stream_on_failure(c_stream)
            raise

        if cross_caller:
            exit_evt = self.controller._event_factory()
            exit_evt.record(c_stream)
            caller_stream.wait_event(exit_evt)
            _record_stream_recursive((target_out, staged_out, commit_out), caller_stream)

        return target_out, staged_out, commit_out


def build_spectre_persistent_worker(
    *,
    name: str,
    graph: Any,
    config: SpectreGreenConfig,
    control: SpectreGreenControlBlock | None = None,
) -> PersistentWorker:
    """Build an Ignition ``PersistentWorker`` descriptor for the 16-SM SPECTRE-GREEN draft worker.

    Populates only fields defined by the installed ``PersistentWorker`` dataclass
    (``name``, ``graph``, ``worker_sm_count``, ``stop_flag_buffer``, ``stop_flag_offset``),
    plus optional metrics fields when supported by the installed Ignition version.
    """
    from ignition.preparation.execution import PersistentWorker

    buf_name = config.control_buffer_name if control is None else control.buffer_name
    valid_fields = {f.name for f in fields(PersistentWorker)}
    kwargs: dict[str, Any] = {
        "name": name,
        "graph": graph,
        "worker_sm_count": config.worker_sm_count,
        "stop_flag_buffer": buf_name,
        "stop_flag_offset": SPECTRE_STOP_FLAG_OFFSET,
    }
    if "metrics_buffer" in valid_fields:
        kwargs["metrics_buffer"] = buf_name
    if "metrics_offset" in valid_fields:
        kwargs["metrics_offset"] = SPECTRE_METRICS_OFFSET
    if "metrics_count" in valid_fields:
        kwargs["metrics_count"] = SPECTRE_METRICS_COUNT
    return PersistentWorker(**kwargs)


__all__ = [
    "SPECTRE_CONTROL_BYTES",
    "SPECTRE_DEFAULT_WORKER_SMS",
    "SPECTRE_JOINED_EPOCH_OFFSET",
    "SPECTRE_METRICS_COUNT",
    "SPECTRE_METRICS_OFFSET",
    "SPECTRE_POISON_FLAG_OFFSET",
    "SPECTRE_STOP_FLAG_OFFSET",
    "SPECTRE_SUBMITTED_EPOCH_OFFSET",
    "SPECTRE_SYNC_MODES",
    "PreparedSpectreGreenDFlash2",
    "SpectreGreenConfig",
    "SpectreGreenControlBlock",
    "SpectreGreenDraftController",
    "SpectreGreenMetrics",
    "SpectreGreenPartition",
    "build_spectre_persistent_worker",
    "decode_spectre_metrics",
    "encode_spectre_metrics",
]
