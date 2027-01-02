# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Detect uninitialized reads of export-disposable scratch via differential sentinels.

Export-disposable ranges (``PreparedModel.export_zero_ranges``, live
``CoreStorage`` scratch-pool segments in ``graph_pool``,
``_cublas_workspace_pool``, and ``_warmup_pool``, and inactive tails from
``CoreStorage.unused_ranges()``) are memory spans that no captured graph may
read before writing. Zero-filling alone hides reads of uninitialized memory
because an all-zero buffer masks stale reads that happen to expect zero.

This qualifier instead uses differential non-zero sentinel poisoning (default
``(0xA5, 0x5A)``): for each captured graph, it fills every pre-split
export-disposable range with sentinel A, restores step inputs and mutable
persistent state, normalizes partially written disposable output buffers to a
fixed zero baseline, replays the graph, and hashes deterministic outputs and
persistent state. It then repeats the exact same step with sentinel B and
compares SHA-256 digests across every sentinel pass. With ``strict_bitwise=True``,
any digest mismatch fails immediately. With ``strict_bitwise=False`` (default),
graphs with non-deterministic floating-point or packed-byte atomic reductions
are disambiguated by replaying the baseline sentinel twice to establish a tight
same-sentinel repeatability envelope and probing with ``0xFF`` (universal NaN
byte); any deterministic divergence, non-finite value, or sentinel drift beyond
the repeatability envelope fails.

Use :func:`check_disposable_sentinel_replay` on any ``PreparedModel`` or run
``python -m qualify.disposable_replay MODEL`` to prepare a single-GPU
checkpoint and check its serving graph catalog with active workloads.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, fields, is_dataclass
import hashlib
from pathlib import Path
import sys
from typing import Any

# Reserved execution step-input buffers uploaded by Helios before each launch.
# Output buffers (completion_records, completion_logprobs, prompt_logprobs,
# logits) are intentionally excluded so they are normalized identically before
# each sentinel pass rather than carrying dirty cross-graph residues.
_RESERVED_STEP_INPUT_BUFFERS = frozenset(
    {
        "frame_index",
        "submission_sequence",
        "logprob_requested",
        "logprob_token_ids",
        "logprob_token_id_counts",
        "prompt_target_tokens",
        "grammar_row_mask_index",
        "grammar_masks",
    }
)

# Disposable output buffers that may be only partially written by a graph
# (e.g., only the active frame of completion_records or scored rows of
# prompt_logprobs). Normalizing these to zero before every sentinel pass avoids
# false mismatches on unwritten slots while still comparing every written slot
# byte-for-byte across sentinel patterns.
_DISPOSABLE_OUTPUT_BUFFERS = (
    "completion_records",
    "completion_logprobs",
    "completion_speculative_survival",
    "prompt_logprobs",
    "logits",
)

# Hardware wall-clock instrumentation buffers whose contents advance on every
# replay independently of disposable memory.
_NON_DETERMINISTIC_BUFFERS = frozenset({"readiness_timestamps"})
# Universal IEEE/OCP NaN byte across FP64, FP32, FP16, BF16, FP8 E4M3, and FP8 E5M2.
_NAN_POISON_SENTINEL = 0xFF

# Runtime-loaded external embedding/tier tables and active host-worker mailboxes
# declared in export_zero_ranges solely so native export does not duplicate them
# in the snapshot payload. They hold live weights or protocol state during active
# replay and must not be overwritten with sentinel bytes.
_EXTERNAL_RUNTIME_BUFFER_PREFIXES = ("ple_", "tether_ple_", "engram_", "tiered_")

# Upper bound for any single unnamed private resource tensor snapshotted as
# mutable state (protects against copying unrecorded multi-GiB embedding tables).
_MAX_PRIVATE_STATE_TENSOR_BYTES = 256 << 20

DEFAULT_SENTINELS: tuple[int, int] = (0xA5, 0x5A)


class DisposableReplayError(RuntimeError):
    """Raised when a captured graph diverges across differential sentinel fills."""


@dataclass(frozen=True)
class FillSummary:
    """Counts recorded by one allocation-safe disposable sentinel fill pass."""

    input_ranges: int
    filled_ranges: int
    filled_bytes: int
    fill_byte: int


@dataclass(frozen=True)
class GraphReplayResult:
    """Outcome for one captured graph checked under differential sentinel fills."""

    name: str
    kind: str | None
    sentinels: tuple[int, ...]
    filled_ranges: int
    filled_bytes: int
    checked_buffers: tuple[str, ...]
    mutated_buffers: tuple[str, ...]
    active_staged: bool
    bitwise_exact: bool = True
    nondeterministic_buffers: tuple[str, ...] = ()
    repeat_max_abs_diff: float = 0.0
    sentinel_max_abs_diff: float = 0.0


@dataclass(frozen=True)
class DisposableReplayReport:
    """Summary returned by :func:`check_disposable_sentinel_replay`."""

    graphs: tuple[GraphReplayResult, ...]
    sentinels: tuple[int, ...]
    disposable_ranges: int
    filled_ranges_per_pass: int
    filled_bytes_per_pass: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "sentinels": [f"0x{b:02x}" for b in self.sentinels],
            "disposable_ranges": self.disposable_ranges,
            "filled_ranges_per_pass": self.filled_ranges_per_pass,
            "filled_bytes_per_pass": self.filled_bytes_per_pass,
            "graphs": [asdict(item) for item in self.graphs],
        }


def _validate_range(item: Any) -> tuple[int, int]:
    if not isinstance(item, (tuple, list)) or len(item) != 2:
        raise TypeError(
            f"disposable range must be a (address, size) pair; got {item!r}"
        )
    address, size = item
    if type(address) is not int or type(size) is not int:
        raise TypeError(
            "disposable range address and size must be integers; "
            f"got ({type(address).__name__}, {type(size).__name__})"
        )
    if size < 0:
        raise ValueError(f"disposable range size must be nonnegative; got {size}")
    if size > 0 and address <= 0:
        raise ValueError(
            f"nonempty disposable range requires a positive address; got {address:#x}"
        )
    return address, size


def _validate_sentinels(sentinels: Sequence[int]) -> tuple[int, ...]:
    values = tuple(sentinels)
    if len(values) < 2:
        raise ValueError(
            "differential sentinel detection requires at least two distinct byte patterns; "
            f"got {values!r}"
        )
    for byte in values:
        if type(byte) is not int or not 0 <= byte <= 255:
            raise ValueError(
                f"sentinel byte must be an integer in [0, 255]; got {byte!r}"
            )
    if len(set(values)) < 2:
        raise ValueError(
            f"differential sentinel detection requires at least two distinct values; got {values!r}"
        )
    return values


def collect_disposable_ranges(
    prepared: Any,
    *,
    storage: Any | None = None,
    include_pools: bool = True,
    include_unused: bool = True,
    snapshot: Sequence[Mapping[str, Any]] | None = None,
) -> tuple[tuple[int, int], ...]:
    """Return every export-disposable ``(address, size)`` span that no kernel may read.

    Matches the ``zero_ranges`` assembly in
    ``ignition.preparation.runtime_core.export_model``: declared
    ``prepared.export_zero_ranges`` outside dynamic regions, live
    ``CoreStorage`` scratch-pool segments (``graph_pool``,
    ``_cublas_workspace_pool``, ``_warmup_pool``), and ``storage.unused_ranges()``.
    """
    dynamic = () if storage is None else tuple(getattr(storage, "dynamic_regions", ()))
    raw_ranges: list[tuple[int, int]] = []
    for entry in getattr(prepared, "export_zero_ranges", ()):
        address, size = _validate_range(entry)
        if size == 0:
            continue
        if any(
            region.address <= address < region.address + region.extent
            for region in dynamic
        ):
            continue
        raw_ranges.append((address, size))

    if storage is not None and (include_pools or include_unused):
        import torch

        mem_snapshot = (
            torch.cuda.memory_snapshot(include_traces=False)
            if snapshot is None
            else snapshot
        )
        if include_pools:
            zero_pool_ids = {tuple(storage.graph_pool.id)}
            for attr in ("_cublas_workspace_pool", "_warmup_pool"):
                pool = getattr(storage, attr, None)
                if pool is not None:
                    zero_pool_ids.add(tuple(pool.id))
            storage_device = storage.device
            for segment in mem_snapshot:
                if (
                    segment.get("device") == storage_device
                    and tuple(segment.get("segment_pool_id", ())) in zero_pool_ids
                ):
                    address, size = _validate_range(
                        (int(segment["address"]), int(segment["total_size"]))
                    )
                    if size > 0:
                        raw_ranges.append((address, size))
        if include_unused:
            for start, end in storage.unused_ranges(snapshot=mem_snapshot):
                address, size = _validate_range((int(start), int(end) - int(start)))
                if size > 0:
                    raw_ranges.append((address, size))

    return tuple(sorted(set(raw_ranges)))


def _cuda_query_allocation(address: int) -> tuple[int, int]:
    from cuda.bindings import driver as cuda

    status, base, size = cuda.cuMemGetAddressRange(address)
    if status != cuda.CUresult.CUDA_SUCCESS:
        raise ValueError(
            f"cuMemGetAddressRange({address:#x}) failed with {status}; "
            "disposable range must target a live CUDA allocation"
        )
    return int(base), int(size)


def split_ranges_at_allocation_boundaries(
    ranges: Iterable[tuple[int, int]],
    *,
    query_allocation: Callable[[int], tuple[int, int]] | None = None,
) -> tuple[tuple[int, int], ...]:
    """Split disposable spans at CUDA allocation boundaries and coalesce within each allocation.

    ``cuMemsetD8`` rejects a single call that crosses two distinct CUDA allocations even
    when their virtual addresses are contiguous. Grouping and coalescing strictly inside
    each enclosing allocation preserves boundary safety while minimizing driver calls.
    """
    query = _cuda_query_allocation if query_allocation is None else query_allocation
    by_allocation: dict[tuple[int, int], list[tuple[int, int]]] = {}
    for entry in ranges:
        address, size = _validate_range(entry)
        if size == 0:
            continue
        cursor = address
        remaining = size
        while remaining > 0:
            alloc_base, alloc_size = query(cursor)
            if alloc_size <= 0 or not (alloc_base <= cursor < alloc_base + alloc_size):
                raise ValueError(
                    f"allocation query for {cursor:#x} returned invalid range "
                    f"[{alloc_base:#x}, {alloc_base + alloc_size:#x})"
                )
            chunk = min(remaining, alloc_base + alloc_size - cursor)
            by_allocation.setdefault((alloc_base, alloc_size), []).append(
                (cursor, cursor + chunk)
            )
            cursor += chunk
            remaining -= chunk

    coalesced: list[tuple[int, int]] = []
    for spans in by_allocation.values():
        spans.sort()
        cur_start, cur_end = spans[0]
        for start, end in spans[1:]:
            if start <= cur_end:
                if end > cur_end:
                    cur_end = end
            else:
                coalesced.append((cur_start, cur_end - cur_start))
                cur_start, cur_end = start, end
        coalesced.append((cur_start, cur_end - cur_start))

    coalesced.sort()
    return tuple(coalesced)


def _cuda_memset(address: int, fill_byte: int, size: int) -> None:
    from cuda.bindings import driver as cuda

    (status,) = cuda.cuMemsetD8(address, fill_byte, size)
    if status != cuda.CUresult.CUDA_SUCCESS:
        raise RuntimeError(
            f"cuMemsetD8({address:#x}, {fill_byte:#x}, {size}) failed with {status}"
        )


def _fill_presplit_ranges(
    split_ranges: Sequence[tuple[int, int]],
    *,
    input_count: int,
    fill_byte: int,
    device: Any = None,
    memset_fn: Callable[[int, int, int], None] | None = None,
) -> FillSummary:
    if type(fill_byte) is not int or not 0 <= fill_byte <= 255:
        raise ValueError(f"fill_byte must be an integer in [0, 255]; got {fill_byte!r}")
    if not split_ranges:
        return FillSummary(
            input_ranges=input_count,
            filled_ranges=0,
            filled_bytes=0,
            fill_byte=fill_byte,
        )
    use_cuda = memset_fn is None
    if use_cuda:
        import torch

        if device is not None:
            torch.cuda.set_device(device)
        torch.cuda.synchronize(device)
    writer = _cuda_memset if memset_fn is None else memset_fn
    filled_bytes = 0
    for address, size in split_ranges:
        writer(address, fill_byte, size)
        filled_bytes += size
    if use_cuda:
        import torch

        torch.cuda.synchronize(device)
    return FillSummary(
        input_ranges=input_count,
        filled_ranges=len(split_ranges),
        filled_bytes=filled_bytes,
        fill_byte=fill_byte,
    )


def fill_disposable_ranges(
    ranges: Sequence[tuple[int, int]],
    *,
    fill_byte: int,
    device: Any = None,
    query_allocation: Callable[[int], tuple[int, int]] | None = None,
    memset_fn: Callable[[int, int, int], None] | None = None,
) -> FillSummary:
    """Fill every export-disposable range with a sentinel byte without crossing boundaries.

    These ranges are memory spans that no captured graph may read before writing;
    filling them with distinct sentinel bytes detects uninitialized reads rather
    than serving as a runtime initialization contract.
    """
    validated = [item for item in (_validate_range(r) for r in ranges) if item[1] > 0]
    split = (
        split_ranges_at_allocation_boundaries(
            validated, query_allocation=query_allocation
        )
        if validated
        else ()
    )
    return _fill_presplit_ranges(
        split,
        input_count=len(validated),
        fill_byte=fill_byte,
        device=device,
        memset_fn=memset_fn,
    )


def _tensor_span_bytes(tensor: Any) -> int:
    """Exact byte span from data_ptr() to past the last addressed element (strided-safe)."""
    if tensor.numel() == 0:
        return 0
    strides = tensor.stride()
    max_elem = sum(
        (dim - 1) * st for dim, st in zip(tensor.shape, strides, strict=True)
    )
    return (max_elem + 1) * tensor.element_size()


def _tensor_overlaps_intervals(
    tensor: Any, intervals: Sequence[tuple[int, int]]
) -> bool:
    span = _tensor_span_bytes(tensor)
    if span == 0 or not intervals:
        return False
    start = tensor.data_ptr()
    end = start + span
    return any(start < stop and begin < end for begin, stop in intervals)


def _live_buffer_view(
    name: str,
    tensor: Any,
    buffers: Mapping[str, Any],
    dynamic_regions: Sequence[Any],
) -> Any | None:
    """Restrict elastic VMM buffers to their physically mapped prefix before CPU readback."""
    import torch

    if tensor.numel() == 0 or tensor.is_meta:
        return None
    view = tensor
    if name == "state_pool":
        cap = buffers.get("memory_capacity")
        if isinstance(cap, torch.Tensor) and cap.numel() > 0:
            rows = int(cap.reshape(-1)[0].item())
            if rows <= 0:
                return None
            if view.ndim >= 1 and rows < view.shape[0]:
                view = view[:rows]
    ptr = view.data_ptr()
    mapped_end: int | None = None
    for region in dynamic_regions:
        if region.address <= ptr < region.address + region.extent:
            mapped = getattr(region, "nbytes", getattr(region, "mapped", None))
            if mapped is not None:
                mapped_end = int(region.address) + int(mapped)
            break
    if mapped_end is None and view.is_cuda:
        try:
            alloc_base, alloc_size = _cuda_query_allocation(ptr)
            mapped_end = alloc_base + alloc_size
        except ValueError:
            pass
    if mapped_end is not None:
        avail_bytes = mapped_end - ptr
        if avail_bytes <= 0:
            return None
        span_bytes = _tensor_span_bytes(view)
        if avail_bytes < span_bytes:
            if view.ndim >= 1 and view.stride(0) > 0:
                row_bytes = view.stride(0) * view.element_size()
                max_rows = avail_bytes // row_bytes
                if max_rows <= 0:
                    return None
                if max_rows < view.shape[0]:
                    view = view[:max_rows]
            else:
                return None
    return view


def _tensor_sha256(tensor: Any) -> str:
    """Stream one tensor to CPU, compute its bitwise SHA-256 digest, and release the copy."""
    import torch

    cpu = tensor.detach().cpu() if tensor.device.type != "cpu" else tensor.detach()
    flat = cpu.contiguous().reshape(-1)
    if flat.numel() == 0:
        return hashlib.sha256(b"").hexdigest()
    raw = flat.view(torch.uint8).numpy()
    return hashlib.sha256(memoryview(raw)).hexdigest()


def _catalog_graphs(prepared: Any) -> Mapping[str, Any]:
    serving = getattr(prepared, "serving_graphs", None)
    if serving is not None:
        return serving
    graphs = getattr(prepared, "graphs", None)
    if graphs is None:
        raise TypeError("prepared model must expose serving_graphs or graphs")
    return graphs


def _step_input_names(prepared: Any, graph_name: str) -> set[str]:
    names = set(_RESERVED_STEP_INPUT_BUFFERS)
    signatures = getattr(prepared, "signatures", None) or {}
    signature = signatures.get(graph_name)
    if signature is not None:
        names.update(getattr(signature, "inputs", ()))
    return names


def _immutable_weight_intervals(
    prepared: Any, storage: Any | None
) -> tuple[tuple[int, int], ...]:
    intervals: list[tuple[int, int]] = []
    if storage is not None:
        numeric = getattr(storage, "numeric_storage", None)
        if numeric is not None and hasattr(numeric, "ranges"):
            intervals.extend((int(a), int(b)) for a, b in numeric.ranges())
        for arena in getattr(storage, "_weight_arenas", ()):
            for mapping in getattr(arena, "mappings", ()):
                addr = getattr(mapping, "address", 0)
                nbytes = getattr(mapping, "nbytes", 0)
                if addr > 0 and nbytes > 0:
                    intervals.append((int(addr), int(addr) + int(nbytes)))
    rebuild = getattr(prepared, "rebuild_weights", None)
    if rebuild is not None:
        from ignition.preparation.rebuild_manifest import declared_views

        for _name, _owner, tensor, _group, _storage in declared_views(rebuild):
            if not tensor.is_meta and tensor.numel() > 0:
                ptr = tensor.data_ptr()
                intervals.append((ptr, ptr + _tensor_span_bytes(tensor)))
    return tuple(intervals)


def _discover_private_mutable_tensors(
    prepared: Any,
    disposable_intervals: Sequence[tuple[int, int]],
    immutable_intervals: Sequence[tuple[int, int]],
    dynamic_regions: Sequence[Any],
    known_ptrs: set[int],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Discover device-private mutable state and vision output slices in resources.

    Returns ``(private_state, disposable_private_outputs)``:
    - ``private_state`` covers non-disposable, non-weight request state, vision
      feature metadata, grammar delivery commit trackers, and speculative state
      so active replays restore identically across sentinel passes.
    - ``disposable_private_outputs`` covers active output slices of disposable
      private arenas (such as ``vision_state.arena[0]`` for staged
      ``vision_feature_slot = 0``), which are normalized to zero before replay
      and hashed after replay so vision encoder outputs are verified.
    """
    import torch

    resources = getattr(prepared, "resources", None)
    if not resources:
        resources = getattr(prepared, "_resources", None)
    if not resources:
        return {}, {}

    buffers = getattr(prepared, "buffers", None) or {}
    found: dict[str, Any] = {}
    disposable_outputs: dict[str, Any] = {}
    visited_objs: set[int] = set()
    skip_types = (torch.nn.Module, torch.cuda.CUDAGraph, torch.cuda.Stream)

    def _capture_vision_arena_slot0(prefix: str, obj: Any) -> bool:
        arena = getattr(obj, "arena", None)
        if (
            not isinstance(arena, torch.Tensor)
            or arena.is_meta
            or arena.ndim < 2
            or arena.shape[0] <= 0
            or arena.numel() == 0
        ):
            return False
        slot0 = arena[0]
        span = _tensor_span_bytes(slot0)
        if span == 0 or span > _MAX_PRIVATE_STATE_TENSOR_BYTES:
            return False
        ptr = slot0.data_ptr()
        if ptr in known_ptrs or _tensor_overlaps_intervals(slot0, immutable_intervals):
            return False
        known_ptrs.add(ptr)
        slot_name = f"{prefix}.arena[0]"
        if _tensor_overlaps_intervals(slot0, disposable_intervals):
            disposable_outputs[slot_name] = slot0
        else:
            found[slot_name] = slot0
        return True

    def visit(prefix: str, value: Any, depth: int) -> None:
        if (
            value is None
            or depth > 5
            or isinstance(value, (int, float, str, bytes, bool))
        ):
            return
        if isinstance(value, skip_types):
            return
        if isinstance(value, torch.Tensor):
            if value.is_meta or value.numel() == 0:
                return
            span = _tensor_span_bytes(value)
            if span == 0 or span > _MAX_PRIVATE_STATE_TENSOR_BYTES:
                return
            ptr = value.data_ptr()
            if ptr in known_ptrs:
                return
            if _tensor_overlaps_intervals(value, disposable_intervals):
                return
            if _tensor_overlaps_intervals(value, immutable_intervals):
                return
            view = _live_buffer_view(prefix, value, buffers, dynamic_regions)
            if (
                view is None
                or _tensor_span_bytes(view) > _MAX_PRIVATE_STATE_TENSOR_BYTES
            ):
                return
            known_ptrs.add(ptr)
            found[prefix] = view
            return

        obj_id = id(value)
        if obj_id in visited_objs:
            return
        visited_objs.add(obj_id)

        if is_dataclass(value) and not isinstance(value, type):
            cls_name = type(value).__name__.lower()
            if "weight" in cls_name or "scratch" in cls_name:
                return
            captured_arena = "vision" in cls_name and _capture_vision_arena_slot0(
                prefix, value
            )
            for field in fields(value):
                if captured_arena and field.name == "arena":
                    continue
                visit(f"{prefix}.{field.name}", getattr(value, field.name), depth + 1)
        elif isinstance(value, dict):
            for key, child in value.items():
                if isinstance(key, str) and "weight" in key.lower():
                    continue
                visit(f"{prefix}.{key}", child, depth + 1)
        elif isinstance(value, (tuple, list)):
            for idx, child in enumerate(value):
                visit(f"{prefix}[{idx}]", child, depth + 1)
        elif hasattr(value, "__dict__"):
            cls_name = type(value).__name__.lower()
            if any(
                tag in cls_name
                for tag in (
                    "weight",
                    "scratch",
                    "table",
                    "session",
                    "pool",
                    "collective",
                    "arena",
                )
            ):
                return
            if any(
                tag in cls_name
                for tag in ("request", "state", "grammar", "speculat", "vision", "rng")
            ):
                captured_arena = "vision" in cls_name and _capture_vision_arena_slot0(
                    prefix, value
                )
                for attr, child in vars(value).items():
                    if attr.startswith("_") or "weight" in attr.lower():
                        continue
                    if captured_arena and attr == "arena":
                        continue
                    visit(f"{prefix}.{attr}", child, depth + 1)

    for idx, item in enumerate(resources):
        if item is getattr(prepared, "core_data", None):
            continue
        visit(f"resource[{idx}]", item, 0)
    return found, disposable_outputs


def _snapshot_restore_state(
    prepared: Any,
    graph_name: str,
    disposable_intervals: Sequence[tuple[int, int]],
    dynamic_regions: Sequence[Any],
    private_state: Mapping[str, Any],
    *,
    disposable_private_outputs: Mapping[str, Any] | None = None,
    step_inputs_override: Iterable[str] | None = None,
) -> tuple[list[tuple[Any, Any]], list[Any]]:
    """Capture one CPU restore snapshot of step inputs and persistent mutable state.

    Returns ``(restore_pairs, normalized_output_views)``. Disposable output
    buffers (including private disposable output slices such as
    ``vision_state.arena[0]``) are excluded from restore and returned separately
    so they are zeroed identically before every sentinel pass without preserving
    stale cross-graph bytes.
    """
    import torch

    buffers = getattr(prepared, "buffers", None) or {}
    step_inputs = (
        set(step_inputs_override)
        if step_inputs_override is not None
        else _step_input_names(prepared, graph_name)
    )
    output_set = set(_DISPOSABLE_OUTPUT_BUFFERS)
    restore_pairs: list[tuple[Any, Any]] = []
    normalized_outputs: list[Any] = []

    for name, tensor in buffers.items():
        if not isinstance(tensor, torch.Tensor) or tensor.numel() == 0:
            continue
        if name in _NON_DETERMINISTIC_BUFFERS:
            continue
        view = _live_buffer_view(name, tensor, buffers, dynamic_regions)
        if view is None:
            continue
        overlaps_disposable = _tensor_overlaps_intervals(view, disposable_intervals)
        if name in output_set and overlaps_disposable:
            normalized_outputs.append(view)
            continue
        if name in step_inputs or not overlaps_disposable:
            restore_pairs.append((view, view.detach().cpu().clone()))

    for view in private_state.values():
        restore_pairs.append((view, view.detach().cpu().clone()))
    if disposable_private_outputs:
        for view in disposable_private_outputs.values():
            normalized_outputs.append(view)

    return restore_pairs, normalized_outputs


def _apply_restore_and_normalize(
    restore_pairs: Sequence[tuple[Any, Any]],
    normalized_outputs: Sequence[Any],
) -> None:
    import torch

    with torch.no_grad():
        for target_view, cpu_value in restore_pairs:
            target_view.copy_(cpu_value, non_blocking=False)
        for output_view in normalized_outputs:
            output_view.zero_()


def _hash_checked_buffers(
    prepared: Any,
    graph_name: str,
    disposable_intervals: Sequence[tuple[int, int]],
    dynamic_regions: Sequence[Any],
    private_state: Mapping[str, Any],
    *,
    disposable_private_outputs: Mapping[str, Any] | None = None,
    precomputed_cpu: Mapping[str, Any] | None = None,
) -> dict[str, str]:
    """Stream deterministic output and persistent-state tensors one by one into SHA-256 digests."""
    import torch

    buffers = getattr(prepared, "buffers", None) or {}
    step_inputs = _step_input_names(prepared, graph_name)
    digests: dict[str, str] = {}

    for name in _DISPOSABLE_OUTPUT_BUFFERS:
        if precomputed_cpu is not None and name in precomputed_cpu:
            digests[name] = _tensor_sha256(precomputed_cpu[name])
            continue
        tensor = buffers.get(name)
        if isinstance(tensor, torch.Tensor) and tensor.numel() > 0:
            view = _live_buffer_view(name, tensor, buffers, dynamic_regions)
            if view is not None:
                digests[name] = _tensor_sha256(view)

    for name, tensor in buffers.items():
        if (
            name in digests
            or name in step_inputs
            or name in _NON_DETERMINISTIC_BUFFERS
            or not isinstance(tensor, torch.Tensor)
            or tensor.numel() == 0
        ):
            continue
        if _tensor_overlaps_intervals(tensor, disposable_intervals):
            continue
        if precomputed_cpu is not None and name in precomputed_cpu:
            digests[name] = _tensor_sha256(precomputed_cpu[name])
            continue
        view = _live_buffer_view(name, tensor, buffers, dynamic_regions)
        if view is not None:
            digests[name] = _tensor_sha256(view)

    for name, view in private_state.items():
        if precomputed_cpu is not None and name in precomputed_cpu:
            digests[name] = _tensor_sha256(precomputed_cpu[name])
        else:
            digests[name] = _tensor_sha256(view)

    if disposable_private_outputs:
        for name, view in disposable_private_outputs.items():
            if precomputed_cpu is not None and name in precomputed_cpu:
                digests[name] = _tensor_sha256(precomputed_cpu[name])
            else:
                digests[name] = _tensor_sha256(view)

    return digests


def _set_scalar(buffers: Mapping[str, Any], name: str, value: int | float) -> None:
    tensor = buffers.get(name)
    if tensor is not None and tensor.numel() > 0:
        tensor.fill_(value)


def _set_row(
    buffers: Mapping[str, Any], name: str, index: int, value: int | float
) -> None:
    tensor = buffers.get(name)
    if tensor is not None and tensor.ndim >= 1 and index < tensor.shape[0]:
        tensor[index] = value


def _find_graph_by_kind(
    prepared: Any, kinds: tuple[str, ...], *, smallest: bool = True
) -> str | None:
    catalog = _catalog_graphs(prepared)
    signatures = getattr(prepared, "signatures", None) or {}
    candidates = [
        (
            getattr(signatures[name], "token_capacity", 0),
            getattr(signatures[name], "batch_capacity", 0),
            name,
        )
        for name in catalog
        if name in signatures and getattr(signatures[name], "kind", None) in kinds
    ]
    if not candidates:
        return None
    candidates.sort(reverse=not smallest)
    return candidates[0][2]


def _stage_admission_inputs(
    buffers: Mapping[str, Any],
    *,
    slot: int = 0,
    generation: int = 1,
    max_new_tokens: int = 16,
    seed: int = 42,
    operation: int = 1,
    source_slot: int | None = None,
    dest_slot: int | None = None,
    qsa_slot: int | None = None,
    accepted_tokens: int = 1,
    expected_consumed: int = 0,
) -> None:
    import torch

    with torch.no_grad():
        _set_scalar(buffers, "frame_index", 0)
        _set_scalar(buffers, "submission_sequence", 1)
        _set_scalar(buffers, "admission_count", 1)
        _set_scalar(buffers, "admission_slots", -1)
        _set_row(buffers, "admission_slots", 0, slot)
        _set_scalar(buffers, "admission_generations", 0)
        _set_row(buffers, "admission_generations", 0, generation)
        _set_scalar(buffers, "admission_max_new_tokens", 0)
        _set_row(buffers, "admission_max_new_tokens", 0, max_new_tokens)
        _set_scalar(buffers, "admission_top_k", 1)
        _set_scalar(buffers, "admission_seed_bits", seed)
        _set_scalar(buffers, "admission_eos_count", 0)
        _set_scalar(buffers, "admission_eos_token_ids", -1)
        _set_scalar(buffers, "admission_grammar_mask", -1)
        _set_scalar(buffers, "admission_grammar_enabled", 0)
        _set_scalar(buffers, "admission_histogram", 0)
        params = buffers.get("admission_parameters")
        if params is not None and params.ndim >= 2 and params.shape[0] > 0:
            params.zero_()
            # Layout: (temperature, top_p, min_p, repetition_penalty, presence_penalty, frequency_penalty).
            if params.shape[1] >= 1:
                params[0, 0] = 1.0
            if params.shape[1] >= 2:
                params[0, 1] = 1.0
            if params.shape[1] >= 4:
                params[0, 3] = 1.0
        _set_scalar(buffers, "state_num_ops", 1)
        _set_scalar(buffers, "state_request_slots", -1)
        _set_row(buffers, "state_request_slots", 0, slot)
        model_slot = slot + 1
        req_rows = buffers.get("request_state_rows")
        if req_rows is not None and req_rows.ndim >= 2 and slot < req_rows.shape[0]:
            req_rows[slot].zero_()
            req_rows[slot, 0] = model_slot
        elif req_rows is not None and req_rows.ndim == 1 and slot < req_rows.shape[0]:
            req_rows[slot] = model_slot
        _set_scalar(buffers, "state_source_slots", -1)
        default_source = -1 if operation == 1 else model_slot
        _set_row(
            buffers,
            "state_source_slots",
            0,
            default_source if source_slot is None else source_slot,
        )
        _set_scalar(buffers, "state_destination_slots", 0)
        _set_row(
            buffers,
            "state_destination_slots",
            0,
            model_slot if dest_slot is None else dest_slot,
        )
        _set_scalar(buffers, "state_operation", 0)
        _set_row(buffers, "state_operation", 0, operation)
        _set_scalar(buffers, "state_qsa_slots", -1)
        _set_row(
            buffers, "state_qsa_slots", 0, model_slot if qsa_slot is None else qsa_slot
        )
        _set_scalar(buffers, "state_accepted_tokens", 0)
        _set_row(buffers, "state_accepted_tokens", 0, accepted_tokens)
        _set_scalar(buffers, "state_expected_consumed", -1)
        _set_row(buffers, "state_expected_consumed", 0, expected_consumed)


def _stage_sequence_rows(
    buffers: Mapping[str, Any],
    *,
    slot: int = 0,
    generation: int = 1,
    query_length: int = 0,
    sample_enabled: bool = True,
    position_start: int = 0,
    num_pages: int = 2,
    submission_sequence: int = 2,
) -> None:
    import torch

    with torch.no_grad():
        _set_scalar(buffers, "frame_index", 0)
        _set_scalar(buffers, "submission_sequence", submission_sequence)
        _set_scalar(buffers, "live_rows", 1)
        _set_scalar(buffers, "row_slot_ids", -1)
        _set_row(buffers, "row_slot_ids", 0, slot)
        _set_scalar(buffers, "row_generations", 0)
        _set_row(buffers, "row_generations", 0, generation)
        req_rows = buffers.get("request_state_rows")
        if req_rows is not None and req_rows.ndim >= 2 and slot < req_rows.shape[0]:
            req_rows[slot].zero_()
            req_rows[slot, 0] = slot + 1
        elif req_rows is not None and req_rows.ndim == 1 and slot < req_rows.shape[0]:
            req_rows[slot] = slot + 1
        _set_scalar(buffers, "query_lengths", 0)
        if query_length > 0:
            _set_row(buffers, "query_lengths", 0, query_length)
        _set_scalar(buffers, "sample_enabled", 1 if sample_enabled else 0)
        _set_scalar(buffers, "vision_token_indices", -1)
        _set_scalar(buffers, "vision_feature_slot", -1)

        page_tables = buffers.get("page_tables")
        if (
            page_tables is not None
            and page_tables.ndim >= 2
            and slot < page_tables.shape[0]
        ):
            page_tables[slot].fill_(-1)
            usable = min(num_pages, page_tables.shape[1])
            if usable > 0:
                page_tables[slot, :usable] = torch.arange(
                    usable, dtype=page_tables.dtype, device=page_tables.device
                )

        if query_length > 0:
            token_ids = buffers.get("token_ids")
            if token_ids is not None and token_ids.numel() >= query_length:
                flat = token_ids.reshape(-1)
                flat[:query_length] = torch.arange(
                    1, query_length + 1, dtype=token_ids.dtype, device=token_ids.device
                )
            positions = buffers.get("prefill_positions")
            if positions is not None and positions.shape[0] >= query_length:
                positions.zero_()
                pos = torch.arange(
                    position_start,
                    position_start + query_length,
                    dtype=positions.dtype,
                    device=positions.device,
                )
                if positions.ndim == 2:
                    positions[:query_length] = pos[:, None].expand(
                        -1, positions.shape[1]
                    )
                else:
                    positions[:query_length] = pos
            targets = buffers.get("prompt_target_tokens")
            if targets is not None and targets.numel() >= query_length:
                targets.reshape(-1)[:query_length] = torch.arange(
                    2, query_length + 2, dtype=targets.dtype, device=targets.device
                )


def _model_page_tokens(prepared: Any) -> int:
    """Return the model KV page size in tokens from ``prepared.server_config`` (default 64)."""
    server_config = getattr(prepared, "server_config", None)
    if isinstance(server_config, Mapping):
        mc = server_config.get("model_contract")
        if isinstance(mc, Mapping):
            cache = mc.get("cache")
            if isinstance(cache, Mapping):
                pt = cache.get("page_tokens")
                if isinstance(pt, int) and pt > 0:
                    return pt
        pt = server_config.get("page_tokens")
        if isinstance(pt, int) and pt > 0:
            return pt
    pt = getattr(prepared, "page_tokens", None)
    if isinstance(pt, int) and pt > 0:
        return pt
    return 64


def _is_nemotron_parse_vision_layout(prepared: Any) -> bool:
    """Return True when ``model_contract.frontend.image_layout`` is ``NEMOTRON_PARSE_IMAGE_LAYOUT``."""
    server_config = getattr(prepared, "server_config", None)
    if not isinstance(server_config, Mapping):
        return False
    mc = server_config.get("model_contract")
    if not isinstance(mc, Mapping):
        return False
    frontend = mc.get("frontend")
    if not isinstance(frontend, Mapping):
        return False
    layout = frontend.get("image_layout")
    from ignition.preparation import runtime_core_pb2 as p

    np_layout = getattr(p, "NEMOTRON_PARSE_IMAGE_LAYOUT", None)
    return (np_layout is not None and layout == np_layout) or layout == "NEMOTRON_PARSE_IMAGE_LAYOUT"


def _init_contract_inputs(
    prepared: Any,
    init_graph_name: str | None,
    *,
    model_slot: int,
) -> tuple[int, int]:
    """Resolve ``(state_source_slots, state_accepted_tokens)`` for ``init`` from ``model_contract``.

    Recipes differ in how ``init`` binds ``state_source_slots`` and
    ``state_accepted_tokens`` (for example, Qwen3.8/Qwen4 bind
    ``LIVE_STATE_ROW`` and ``CONSTANT(1)``, whereas Nemotron-H binds
    ``CONSTANT(-1)`` and ``CONSTANT(0)``). Reading the contract avoids
    recipe-specific staging mismatches.
    """
    buffers = getattr(prepared, "buffers", None) or {}
    default_source = model_slot if "state_qsa_slots" in buffers else -1
    default_accepted = 1 if "state_qsa_slots" in buffers else 0

    server_config = getattr(prepared, "server_config", None)
    if not isinstance(server_config, Mapping):
        return default_source, default_accepted
    mc = server_config.get("model_contract")
    if not isinstance(mc, Mapping):
        return default_source, default_accepted
    graphs = mc.get("graphs")
    if not isinstance(graphs, Sequence):
        return default_source, default_accepted

    signatures = getattr(prepared, "signatures", None) or {}
    target_graph = None
    for entry in graphs:
        if not isinstance(entry, Mapping):
            continue
        gname = entry.get("graph")
        if init_graph_name is not None and gname == init_graph_name:
            target_graph = entry
            break
    from ignition.preparation import runtime_core_pb2 as p

    if target_graph is None:
        for entry in graphs:
            if not isinstance(entry, Mapping):
                continue
            gname = entry.get("graph")
            sig = signatures.get(gname)
            gkind = entry.get("kind")
            if (sig is not None and getattr(sig, "kind", None) == "init") or gkind in (
                "init",
                "INIT",
                p.INIT,
            ):
                target_graph = entry
                break
    if target_graph is None:
        return default_source, default_accepted

    source_slot = default_source
    accepted_tokens = default_accepted
    for binding in target_graph.get("inputs") or ():
        if not isinstance(binding, Mapping):
            continue
        buf = binding.get("buffer")
        src_enum = binding.get("source")
        offset = int(binding.get("value_offset", 0) or 0)
        if buf == "state_source_slots":
            if src_enum in (p.LIVE_STATE_ROW, "LIVE_STATE_ROW"):
                source_slot = model_slot + offset
            elif src_enum in (p.CONSTANT, "CONSTANT"):
                source_slot = offset
        elif buf == "state_accepted_tokens":
            if src_enum in (p.CONSTANT, "CONSTANT"):
                accepted_tokens = offset
    return source_slot, accepted_tokens


def _stage_active_graph_workload(
    prepared: Any,
    graph_name: str,
    *,
    use_cuda: bool,
    device: Any,
) -> bool:
    """Stage a genuine active workload for ``graph_name`` from its Helios GraphSignature.

    Returns ``True`` when the signature matches a recognized Helios graph kind
    and active inputs were staged, or ``False`` for custom/unrecognized
    synthetic graphs (which keep their caller-seeded buffers).
    """
    import torch

    signatures = getattr(prepared, "signatures", None) or {}
    sig = signatures.get(graph_name)
    buffers = getattr(prepared, "buffers", None) or {}
    if sig is None or not buffers:
        return False
    kind = getattr(sig, "kind", None)
    if kind is None:
        return False
    has_helios_rows = "live_rows" in buffers and "row_slot_ids" in buffers
    has_admission = "admission_count" in buffers and "admission_slots" in buffers
    if not (has_helios_rows or has_admission or "vision_num_patches" in buffers):
        return False

    catalog = _catalog_graphs(prepared)

    def _run_bootstrap(helper_name: str) -> None:
        rec_buf = buffers.get("completion_records")
        if isinstance(rec_buf, torch.Tensor) and rec_buf.numel() > 0:
            with torch.no_grad():
                rec_buf.zero_()
        if use_cuda:
            torch.cuda.synchronize(device)
        catalog[helper_name].replay()
        if use_cuda:
            torch.cuda.synchronize(device)
        _check_completion_error(buffers, helper_name, 0)

    init_graph = _find_graph_by_kind(prepared, ("init",), smallest=True)
    prefill_graph = _find_graph_by_kind(
        prepared, ("terminal_prefill", "prefill"), smallest=True
    )
    snapshot_graph = _find_graph_by_kind(prepared, ("snapshot",), smallest=True)
    page_tokens = _model_page_tokens(prepared)
    init_source_slot, init_accepted_tokens = _init_contract_inputs(
        prepared,
        init_graph
        if init_graph is not None
        else (graph_name if kind == "init" else None),
        model_slot=1,
    )

    max_active = max(int(getattr(prepared, "max_active", 1)), 1)
    cap = buffers.get("memory_capacity")
    if isinstance(cap, torch.Tensor) and cap.numel() > 0:
        actual_rows = int(cap.reshape(-1)[0].item())
    else:
        actual_rows = max_active + 2
    snapshot_row = min(max_active + 1, actual_rows - 1)
    if kind in ("snapshot", "restore") and actual_rows < 3:
        raise ValueError(
            f"cannot stage {kind!r} workload for graph {graph_name!r}: "
            f"memory_capacity[0]={actual_rows} < 3 "
            "(requires null row 0, live row 1, and a distinct snapshot row)"
        )

    if kind == "init":
        _stage_admission_inputs(
            buffers,
            slot=0,
            generation=1,
            operation=1,
            source_slot=init_source_slot,
            accepted_tokens=init_accepted_tokens,
        )
        if has_helios_rows:
            _stage_sequence_rows(
                buffers, slot=0, generation=1, query_length=0, sample_enabled=False
            )
        return True

    if kind in ("prefill", "terminal_prefill", "scored_prefill"):
        if init_graph is not None and has_admission:
            _stage_admission_inputs(
                buffers,
                slot=0,
                generation=1,
                operation=1,
                source_slot=init_source_slot,
                accepted_tokens=init_accepted_tokens,
            )
            if has_helios_rows:
                _stage_sequence_rows(
                    buffers, slot=0, generation=1, query_length=0, sample_enabled=False
                )
            _run_bootstrap(init_graph)
        token_cap = max(int(getattr(sig, "token_capacity", 64)), 1)
        active_len = min(64, token_cap)
        _stage_sequence_rows(
            buffers,
            slot=0,
            generation=1,
            query_length=active_len,
            sample_enabled=(kind == "terminal_prefill"),
            position_start=0,
            num_pages=max(1, (active_len + page_tokens - 1) // page_tokens),
            submission_sequence=2,
        )
        return True

    if kind in ("decode", "speculative", "mixed"):
        if init_graph is not None and has_admission:
            _stage_admission_inputs(
                buffers,
                slot=0,
                generation=1,
                operation=1,
                source_slot=init_source_slot,
                accepted_tokens=init_accepted_tokens,
            )
            if has_helios_rows:
                _stage_sequence_rows(
                    buffers, slot=0, generation=1, query_length=0, sample_enabled=False
                )
            _run_bootstrap(init_graph)
        if prefill_graph is not None and has_helios_rows:
            pf_sig = signatures[prefill_graph]
            pf_len = min(64, max(int(getattr(pf_sig, "token_capacity", 64)), 1))
            _stage_sequence_rows(
                buffers,
                slot=0,
                generation=1,
                query_length=pf_len,
                sample_enabled=True,
                position_start=0,
                num_pages=max(1, (pf_len + page_tokens - 1) // page_tokens),
                submission_sequence=2,
            )
            _run_bootstrap(prefill_graph)
        packed_cap = int(getattr(sig, "packed_token_capacity", 0) or 0)
        spec_limit = max(int(getattr(sig, "token_capacity", 1)), 1)
        if packed_cap > 0:
            spec_limit = min(spec_limit, packed_cap)
        spec_query_length = (
            spec_limit
            if kind == "speculative" and "query_lengths" in (getattr(sig, "inputs", ()) or ())
            else 0
        )
        _stage_sequence_rows(
            buffers,
            slot=0,
            generation=1,
            query_length=spec_query_length,
            sample_enabled=True,
            num_pages=2,
            submission_sequence=3,
        )
        if kind == "mixed":
            _set_scalar(buffers, "prefill_row", -1)
        if "speculative_prefix_limits" in buffers:
            _set_scalar(buffers, "speculative_prefix_limits", 1)
        return True

    if kind in ("snapshot", "restore", "resume"):
        consumed = 64
        if init_graph is not None and has_admission:
            _stage_admission_inputs(
                buffers,
                slot=0,
                generation=1,
                operation=1,
                source_slot=init_source_slot,
                accepted_tokens=init_accepted_tokens,
            )
            if has_helios_rows:
                _stage_sequence_rows(
                    buffers, slot=0, generation=1, query_length=0, sample_enabled=False
                )
            _run_bootstrap(init_graph)
        if prefill_graph is not None and has_helios_rows:
            pf_sig = signatures[prefill_graph]
            consumed = min(64, max(int(getattr(pf_sig, "token_capacity", 64)), 1))
            _stage_sequence_rows(
                buffers,
                slot=0,
                generation=1,
                query_length=consumed,
                sample_enabled=False,
                position_start=0,
                num_pages=max(1, (consumed + page_tokens - 1) // page_tokens),
                submission_sequence=2,
            )
            _run_bootstrap(prefill_graph)
        if kind == "snapshot":
            _stage_admission_inputs(
                buffers,
                slot=0,
                generation=1,
                operation=0,
                source_slot=1,
                dest_slot=snapshot_row,
                qsa_slot=-1,
                accepted_tokens=0,
                expected_consumed=consumed,
            )
            _stage_sequence_rows(
                buffers,
                slot=0,
                generation=1,
                query_length=0,
                sample_enabled=False,
                submission_sequence=3,
            )
            return True
        if kind == "restore":
            if snapshot_graph is not None:
                _stage_admission_inputs(
                    buffers,
                    slot=0,
                    generation=1,
                    operation=0,
                    source_slot=1,
                    dest_slot=snapshot_row,
                    qsa_slot=-1,
                    accepted_tokens=0,
                    expected_consumed=consumed,
                )
                _stage_sequence_rows(
                    buffers,
                    slot=0,
                    generation=1,
                    query_length=0,
                    sample_enabled=False,
                    submission_sequence=3,
                )
                _run_bootstrap(snapshot_graph)
            _stage_admission_inputs(
                buffers,
                slot=0,
                generation=2,
                operation=0,
                source_slot=snapshot_row,
                dest_slot=1,
                qsa_slot=1,
                accepted_tokens=1,
                expected_consumed=consumed,
            )
            _stage_sequence_rows(
                buffers,
                slot=0,
                generation=2,
                query_length=0,
                sample_enabled=False,
                submission_sequence=4,
            )
            return True
        _stage_sequence_rows(
            buffers,
            slot=0,
            generation=1,
            query_length=0,
            sample_enabled=False,
            num_pages=max(1, (consumed + page_tokens - 1) // page_tokens),
            submission_sequence=3,
        )
        return True

    if kind == "vision" and "vision_num_patches" in buffers:
        if init_graph is not None and has_admission:
            _stage_admission_inputs(
                buffers,
                slot=0,
                generation=1,
                operation=1,
                source_slot=init_source_slot,
                accepted_tokens=init_accepted_tokens,
            )
            if has_helios_rows:
                _stage_sequence_rows(
                    buffers, slot=0, generation=1, query_length=0, sample_enabled=False
                )
            _run_bootstrap(init_graph)
        with torch.no_grad():
            pixels = buffers.get("vision_pixel_values")
            patch_cap = max(int(getattr(sig, "token_capacity", 16)), 4)
            if pixels is not None and pixels.ndim >= 1:
                patch_cap = min(patch_cap, pixels.shape[0])
            active_patches = max(4, min(16, (patch_cap // 4) * 4))
            is_nemotron_parse_vision = _is_nemotron_parse_vision_layout(prepared)
            _set_scalar(buffers, "frame_index", 0)
            _set_scalar(buffers, "submission_sequence", 2)
            _set_scalar(buffers, "vision_slot", 0)
            _set_scalar(buffers, "vision_generation", 1)
            _set_scalar(buffers, "vision_feature_slot", 0)
            _set_scalar(buffers, "vision_feature_offset", 0)
            _set_scalar(buffers, "vision_num_patches", active_patches)
            _set_scalar(
                buffers,
                "vision_num_features",
                active_patches // 4 + (1 if is_nemotron_parse_vision else 0),
            )
            cu = buffers.get("vision_cu_seqlens")
            if cu is not None and cu.numel() >= 2:
                cu.zero_()
                cu[1] = active_patches + (10 if is_nemotron_parse_vision else 0)
            if pixels is not None and pixels.shape[0] >= active_patches:
                pixels.zero_()
                pixels[:active_patches].fill_(0.25)
            pos_ids = buffers.get("vision_position_ids")
            if pos_ids is not None:
                pos_ids.zero_()
                if is_nemotron_parse_vision and pos_ids.shape == (2, 2):
                    w_pad = 64
                    h_pad = (active_patches // 4) * 16
                    pos_ids[0, 0] = h_pad
                    pos_ids[0, 1] = w_pad
                    pos_ids[1, 0] = h_pad
                    pos_ids[1, 1] = w_pad
            interp_idx = buffers.get("vision_interpolation_indices")
            if interp_idx is not None:
                interp_idx.zero_()
            interp_w = buffers.get("vision_interpolation_weights")
            if interp_w is not None:
                interp_w.zero_()
                if interp_w.ndim >= 2 and interp_w.shape[1] >= 1:
                    interp_w[:active_patches, 0] = 1.0
            merge_idx = buffers.get("vision_merge_indices")
            if merge_idx is not None:
                merge_idx.zero_()
        return True

    return False


def _check_completion_error(
    buffers: Mapping[str, Any], graph_name: str, pattern: int
) -> None:
    import torch

    rec_buf = buffers.get("completion_records")
    if (
        isinstance(rec_buf, torch.Tensor)
        and rec_buf.ndim == 3
        and rec_buf.shape[2] >= 16
    ):
        frame_buf = buffers.get("frame_index")
        fidx = (
            int(frame_buf.reshape(-1)[0].item())
            if isinstance(frame_buf, torch.Tensor) and frame_buf.numel() > 0
            else 0
        )
        rec0 = rec_buf[fidx, 0].detach().cpu().tolist()
        err_code = int(rec0[6])
        if err_code != 0:
            raise DisposableReplayError(
                f"graph {graph_name!r}: active workload failed with completion "
                f"error={err_code} (status={rec0[5]}, consumed={rec0[2]}, "
                f"generated={rec0[3]}, token={rec0[4]}) under sentinel 0x{pattern:02x}"
            )


def _snapshot_selected_buffers(
    prepared: Any,
    names: Sequence[str],
    dynamic_regions: Sequence[Any],
    private_state: Mapping[str, Any],
    disposable_private_outputs: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Copy live prefixes of the named buffers (public or private) to CPU."""
    import torch

    buffers = getattr(prepared, "buffers", None) or {}
    private_map = private_state
    disp_map = disposable_private_outputs or {}
    out: dict[str, Any] = {}
    for name in names:
        if name in buffers:
            tensor = buffers.get(name)
        elif name in private_map:
            tensor = private_map.get(name)
        else:
            tensor = disp_map.get(name)
        if not isinstance(tensor, torch.Tensor) or tensor.numel() == 0:
            continue
        view = (
            _live_buffer_view(name, tensor, buffers, dynamic_regions)
            if name in buffers
            else tensor
        )
        if view is not None:
            out[name] = view.detach().cpu().clone()
    return out


def _disambiguate_nondeterminism(
    *,
    prepared: Any,
    graph: Any,
    graph_name: str,
    diverged_buffers: list[str],
    validated_sentinels: tuple[int, ...],
    split_ranges: Sequence[tuple[int, int]],
    input_count: int,
    restore_pairs: Sequence[tuple[Any, Any]],
    normalized_outputs: Sequence[Any],
    disposable_intervals: Sequence[tuple[int, int]],
    dynamic_regions: Sequence[Any],
    private_state: Mapping[str, Any],
    disposable_private_outputs: Mapping[str, Any],
    buffers: Mapping[str, Any],
    active_staged: bool,
    use_cuda: bool,
    effective_device: Any,
    memset_fn: Callable[[int, int, int], None] | None,
) -> tuple[tuple[str, ...], float, float]:
    """Distinguish atomic-reduction non-determinism from uninitialized sentinel reads.

    Replays the baseline sentinel twice to measure same-sentinel repeatability and also
    probes with ``0xFF`` (universal IEEE/OCP NaN across FP64/FP32/FP16/BF16/FP8). Any
    buffer that is deterministic under repeated baseline runs yet changes under a
    different sentinel fails immediately, as does any sentinel-introduced NaN/Inf or
    magnitude/byte-churn blowup beyond the measured repeatability envelope.
    """
    import torch

    first_sentinel = validated_sentinels[0]
    probe_sentinels = list(validated_sentinels[1:])
    if _NAN_POISON_SENTINEL not in validated_sentinels:
        probe_sentinels.append(_NAN_POISON_SENTINEL)

    def _run_pass(
        pattern: int, snapshot_names: Sequence[str]
    ) -> tuple[dict[str, str], dict[str, Any]]:
        _fill_presplit_ranges(
            split_ranges,
            input_count=input_count,
            fill_byte=pattern,
            device=effective_device,
            memset_fn=memset_fn,
        )
        _apply_restore_and_normalize(restore_pairs, normalized_outputs)
        if use_cuda:
            torch.cuda.synchronize(effective_device)
        graph.replay()
        if use_cuda:
            torch.cuda.synchronize(effective_device)
        if active_staged:
            _check_completion_error(buffers, graph_name, pattern)
        snaps = _snapshot_selected_buffers(
            prepared,
            snapshot_names,
            dynamic_regions,
            private_state,
            disposable_private_outputs,
        )
        digests = _hash_checked_buffers(
            prepared,
            graph_name,
            disposable_intervals,
            dynamic_regions,
            private_state,
            disposable_private_outputs=disposable_private_outputs,
            precomputed_cpu=snaps,
        )
        return digests, snaps

    base_snap_names = list(diverged_buffers)
    for extra_name in ("completion_records", "request_pending_token", "logits"):
        if extra_name in buffers and extra_name not in base_snap_names:
            base_snap_names.append(extra_name)

    def _collect_repeat_and_probes(
        snap_names: Sequence[str],
    ) -> tuple[
        dict[str, str],
        dict[str, Any],
        dict[str, str],
        dict[str, Any],
        dict[int, dict[str, str]],
        dict[int, dict[str, Any]],
        set[str],
    ]:
        da, sa = _run_pass(first_sentinel, snap_names)
        db, sb = _run_pass(first_sentinel, snap_names)
        p_digs: dict[int, dict[str, str]] = {}
        p_snaps: dict[int, dict[str, Any]] = {}
        repro: set[str] = set()
        for pattern in probe_sentinels:
            ds, ss = _run_pass(pattern, snap_names)
            p_digs[pattern] = ds
            for buf_name in sorted(da):
                if ds.get(buf_name) != da[buf_name]:
                    repro.add(buf_name)
            p_snaps[pattern] = ss
        return da, sa, db, sb, p_digs, p_snaps, repro

    snap_names_set: set[str] = set(base_snap_names)
    (
        dig_a,
        snap_a,
        dig_b,
        snap_b,
        probe_digests,
        probe_snaps,
        repro_diverged,
    ) = _collect_repeat_and_probes(sorted(snap_names_set))
    for _ in range(3):
        missing_snaps = sorted(
            name
            for name in repro_diverged
            if name not in snap_a and name not in snap_names_set
        )
        if not missing_snaps:
            break
        snap_names_set.update(missing_snaps)
        (
            dig_a,
            snap_a,
            dig_b,
            snap_b,
            probe_digests,
            probe_snaps,
            repro_diverged,
        ) = _collect_repeat_and_probes(sorted(snap_names_set))

    # Rare transient atomic-order flips (e.g. packed uint8 KV cache on Nemotron-H) may
    # diverge once on the fast pass yet match bitwise across all re-run sentinels including 0xFF.
    if not repro_diverged:
        for buf_name in sorted(diverged_buffers):
            ta = snap_a.get(buf_name)
            if (
                ta is not None
                and ta.is_floating_point()
                and not bool(torch.isfinite(ta.float()).all())
            ):
                raise DisposableReplayError(
                    f"graph {graph_name!r} buffer {buf_name!r}: non-finite values under "
                    f"baseline sentinel 0x{first_sentinel:02x}"
                )
        return tuple(sorted(diverged_buffers)), 0.0, 0.0

    # Cache of extra replay digests per sentinel for resolving rare transient
    # atomic-order flips or discrete argmax near-ties via strict bitwise digest
    # overlap across sentinels (any sentinel-dependent scratch read produces
    # disjoint digests and fails).
    extra_digests: dict[int, list[dict[str, str]]] = {
        first_sentinel: [dig_a, dig_b],
        **{p: [probe_digests[p]] for p in probe_sentinels},
    }

    def _has_bitwise_sentinel_overlap(target_buf: str, max_trials: int = 4) -> bool:
        base_set = {
            d[target_buf] for d in extra_digests[first_sentinel] if target_buf in d
        }
        for pattern in probe_sentinels:
            probe_set = {
                d[target_buf] for d in extra_digests[pattern] if target_buf in d
            }
            while not (base_set & probe_set):
                progressed = False
                if len(extra_digests[pattern]) < max_trials:
                    d_extra, _ = _run_pass(pattern, ())
                    extra_digests[pattern].append(d_extra)
                    if target_buf in d_extra:
                        probe_set.add(d_extra[target_buf])
                    progressed = True
                if base_set & probe_set:
                    break
                if len(extra_digests[first_sentinel]) < max_trials:
                    d_extra, _ = _run_pass(first_sentinel, ())
                    extra_digests[first_sentinel].append(d_extra)
                    if target_buf in d_extra:
                        base_set.add(d_extra[target_buf])
                    progressed = True
                if not progressed:
                    return False
        return True

    has_numeric_nondet = False
    for buf_name in sorted(repro_diverged):
        if buf_name in snap_a and buf_name in snap_b:
            ta, tb = snap_a[buf_name], snap_b[buf_name]
            if (ta.is_floating_point() or ta.dtype == torch.uint8) and not torch.equal(
                ta, tb
            ):
                has_numeric_nondet = True
                break

    if not has_numeric_nondet:
        # Rare transient atomic flips (e.g. a 1-ULP FP8 KV cache flip on a probe
        # pass while both baseline passes matched) still reproduce the baseline
        # digest bitwise across every probe sentinel; real scratch reads do not.
        if all(_has_bitwise_sentinel_overlap(b) for b in sorted(repro_diverged)):
            return tuple(sorted(repro_diverged)), 0.0, 0.0
        # If the extra baseline passes inside _has_bitwise_sentinel_overlap revealed
        # genuine same-sentinel numeric variance (where the initial pair happened to
        # coincide), capture a differing baseline snapshot and fall through to the
        # tight repeatability envelope checks.
        for buf_name in sorted(repro_diverged):
            ta = snap_a.get(buf_name)
            if ta is None or not (ta.is_floating_point() or ta.dtype == torch.uint8):
                continue
            base_digs = {
                d[buf_name] for d in extra_digests[first_sentinel] if buf_name in d
            }
            if len(base_digs) > 1:
                for _ in range(4):
                    _, extra_snap = _run_pass(first_sentinel, sorted(repro_diverged))
                    if not torch.equal(ta, extra_snap[buf_name]):
                        snap_b = {**snap_b, **extra_snap}
                        has_numeric_nondet = True
                        break
                if has_numeric_nondet:
                    break
        if not has_numeric_nondet:
            first_buf = sorted(repro_diverged)[0]
            raise DisposableReplayError(
                f"graph {graph_name!r} buffer {first_buf!r}: output diverged across sentinels "
                "without same-sentinel floating-point or packed-cache non-determinism "
                "(graph read uninitialized export-disposable scratch)"
            )

    max_repeat_diff = 0.0
    max_sentinel_diff = 0.0
    nondet_names: list[str] = []

    def _resolve_buffer_tensor(name: str) -> Any:
        if name in buffers:
            return buffers.get(name)
        if name in private_state:
            return private_state.get(name)
        return disposable_private_outputs.get(name)

    for buf_name in sorted(repro_diverged):
        if (
            buf_name not in snap_a
            or buf_name not in snap_b
            or any(buf_name not in snaps for snaps in probe_snaps.values())
        ):
            tensor = _resolve_buffer_tensor(buf_name)
            if (
                isinstance(tensor, torch.Tensor)
                and not tensor.is_floating_point()
                and tensor.dtype != torch.uint8
            ):
                if not _has_bitwise_sentinel_overlap(buf_name):
                    raise DisposableReplayError(
                        f"graph {graph_name!r} buffer {buf_name!r}: non-float buffer "
                        f"({tensor.dtype}) produced disjoint digests across sentinels "
                        "(graph read uninitialized export-disposable scratch)"
                    )
                nondet_names.append(buf_name)
                continue
            raise DisposableReplayError(
                f"graph {graph_name!r} buffer {buf_name!r}: diverged across sentinels "
                "without repeatability snapshot"
            )
        ta, tb = snap_a[buf_name], snap_b[buf_name]
        is_numeric = ta.is_floating_point() or ta.dtype == torch.uint8
        if not is_numeric:
            # Discrete buffer downstream of numeric atomic-reduction noise (such
            # as greedy argmax on a near-tie): accept only if every probe sentinel
            # reproduces a bitwise-identical SHA-256 digest observed under the
            # baseline sentinel. Any sentinel-dependent read produces disjoint
            # digests and fails.
            if not _has_bitwise_sentinel_overlap(buf_name):
                raise DisposableReplayError(
                    f"graph {graph_name!r} buffer {buf_name!r}: non-float buffer "
                    f"({ta.dtype}) produced disjoint digests across sentinels "
                    "(graph read uninitialized export-disposable scratch)"
                )
            nondet_names.append(buf_name)
            continue
        if torch.equal(ta, tb):
            # A rare atomic-reduction flip can leave two baseline passes identical
            # while a single probe pass flips; if every probe sentinel reproduces a
            # baseline digest bitwise, it is a transient flip rather than a scratch read.
            if _has_bitwise_sentinel_overlap(buf_name):
                nondet_names.append(buf_name)
                continue
            base_digs = {
                d[buf_name] for d in extra_digests[first_sentinel] if buf_name in d
            }
            if len(base_digs) > 1:
                for _ in range(4):
                    _, extra_snap = _run_pass(first_sentinel, (buf_name,))
                    if not torch.equal(ta, extra_snap[buf_name]):
                        tb = extra_snap[buf_name]
                        break
            if torch.equal(ta, tb):
                raise DisposableReplayError(
                    f"graph {graph_name!r} buffer {buf_name!r}: buffer is bitwise deterministic "
                    f"under repeated sentinel 0x{first_sentinel:02x} yet diverged across sentinels "
                    "(graph read uninitialized export-disposable scratch)"
                )
        nondet_names.append(buf_name)
        if ta.is_floating_point():
            af, bf = ta.float(), tb.float()
            base_finite = bool(torch.isfinite(af).all()) and bool(
                torch.isfinite(bf).all()
            )
            if not base_finite:
                raise DisposableReplayError(
                    f"graph {graph_name!r} buffer {buf_name!r}: non-finite values under "
                    f"baseline sentinel 0x{first_sentinel:02x}"
                )
            r_diff = float((af - bf).abs().max().item())
            if r_diff == 0.0:
                raise DisposableReplayError(
                    f"graph {graph_name!r} buffer {buf_name!r}: zero same-sentinel "
                    f"magnitude diff under repeated sentinel 0x{first_sentinel:02x} "
                    "yet diverged across sentinels (graph read uninitialized "
                    "export-disposable scratch)"
                )
            if r_diff > max_repeat_diff:
                max_repeat_diff = r_diff
            base_scale = max(
                float(af.abs().max().item()), float(bf.abs().max().item()), 1.0
            )
            # Use FP32 comparison precision (not storage eps, which would be 12.5%-25% on FP8/BF16).
            eps = float(torch.finfo(torch.float32).eps)
            envelope = max(10.0 * r_diff, 32.0 * eps * base_scale)
            is_fp8 = ta.element_size() == 1
            ta_u8 = ta.view(torch.uint8) if is_fp8 else None
            r_changed_fp8 = (
                int((ta_u8 != tb.view(torch.uint8)).sum().item()) if is_fp8 else 0
            )
            fp8_byte_envelope = 4 * r_changed_fp8
            for pattern, snaps in probe_snaps.items():
                raw_ts = snaps[buf_name]
                ts = raw_ts.float()
                if not bool(torch.isfinite(ts).all()):
                    raise DisposableReplayError(
                        f"graph {graph_name!r} buffer {buf_name!r}: sentinel 0x{pattern:02x} "
                        "introduced NaN/Inf (graph read uninitialized export-disposable scratch)"
                    )
                s_diff = float((af - ts).abs().max().item())
                if s_diff > max_sentinel_diff:
                    max_sentinel_diff = s_diff
                s_changed_fp8 = (
                    int((ta_u8 != raw_ts.view(torch.uint8)).sum().item())
                    if is_fp8
                    else 0
                )
                exceeds_mag = s_diff > envelope
                exceeds_fp8_count = is_fp8 and s_changed_fp8 > fp8_byte_envelope
                if exceeds_mag or exceeds_fp8_count:
                    # A single baseline repeat pair can miss rare MoE top-k router flips
                    # that appear on a probe pass; sample up to 2 extra baseline repeats
                    # before failing so genuine sentinel leaks still fail while MoE tails
                    # are measured honestly without loose constant floors.
                    for _ in range(2):
                        _, extra_snap = _run_pass(first_sentinel, (buf_name,))
                        raw_ef = extra_snap[buf_name]
                        ef = raw_ef.float()
                        if not bool(torch.isfinite(ef).all()):
                            raise DisposableReplayError(
                                f"graph {graph_name!r} buffer {buf_name!r}: non-finite values under "
                                f"baseline sentinel 0x{first_sentinel:02x}"
                            )
                        r_diff = max(r_diff, float((af - ef).abs().max().item()))
                        if r_diff > max_repeat_diff:
                            max_repeat_diff = r_diff
                        envelope = max(10.0 * r_diff, 32.0 * eps * base_scale)
                        if is_fp8:
                            r_changed_fp8 = max(
                                r_changed_fp8,
                                int((ta_u8 != raw_ef.view(torch.uint8)).sum().item()),
                            )
                            fp8_byte_envelope = 4 * r_changed_fp8
                        exceeds_mag = s_diff > envelope
                        exceeds_fp8_count = is_fp8 and s_changed_fp8 > fp8_byte_envelope
                        if not (exceeds_mag or exceeds_fp8_count):
                            break
                if exceeds_mag:
                    raise DisposableReplayError(
                        f"graph {graph_name!r} buffer {buf_name!r}: sentinel 0x{pattern:02x} "
                        f"max_abs_diff={s_diff:.6g} exceeds same-sentinel repeatability "
                        f"envelope={envelope:.6g} (repeat_diff={r_diff:.6g})"
                    )
                if exceeds_fp8_count:
                    raise DisposableReplayError(
                        f"graph {graph_name!r} buffer {buf_name!r}: sentinel 0x{pattern:02x} "
                        f"changed {s_changed_fp8} FP8 elements, exceeding repeat envelope "
                        f"{fp8_byte_envelope} (repeat_changed={r_changed_fp8})"
                    )
        elif ta.dtype == torch.uint8:
            # Packed byte state pools (e.g. state_pool holding BF16/FP32 recurrent states).
            r_changed = int((ta != tb).sum().item())
            if r_changed == 0:
                raise DisposableReplayError(
                    f"graph {graph_name!r} buffer {buf_name!r}: zero byte changes "
                    f"under repeated sentinel 0x{first_sentinel:02x} yet diverged "
                    "across sentinels (graph read uninitialized export-disposable scratch)"
                )
            byte_envelope = 4 * r_changed
            for pattern, snaps in probe_snaps.items():
                ts = snaps[buf_name]
                s_changed = int((ta != ts).sum().item())
                if s_changed > byte_envelope:
                    for _ in range(2):
                        _, extra_snap = _run_pass(first_sentinel, (buf_name,))
                        r_changed = max(
                            r_changed, int((ta != extra_snap[buf_name]).sum().item())
                        )
                        byte_envelope = 4 * r_changed
                        if s_changed <= byte_envelope:
                            break
                if s_changed > byte_envelope:
                    raise DisposableReplayError(
                        f"graph {graph_name!r} buffer {buf_name!r}: sentinel 0x{pattern:02x} "
                        f"changed {s_changed} bytes, exceeding repeat envelope {byte_envelope} "
                        f"(repeat_changed={r_changed})"
                    )
                if pattern == _NAN_POISON_SENTINEL and ta.numel() >= 2:
                    n2 = (ta.numel() // 2) * 2
                    a16 = ta.reshape(-1)[:n2].view(torch.int16)
                    s16 = ts.reshape(-1)[:n2].view(torch.int16)
                    new_ffff = int(((s16 == -1) & (a16 != -1)).sum().item())
                    b16 = tb.reshape(-1)[:n2].view(torch.int16)
                    base_ffff = int(((b16 == -1) & (a16 != -1)).sum().item())
                    if new_ffff > 4 * base_ffff:
                        raise DisposableReplayError(
                            f"graph {graph_name!r} buffer {buf_name!r}: NaN-poison sentinel 0xFF "
                            f"introduced {new_ffff} new 0xFFFF halfwords (repeat={base_ffff})"
                        )
        else:
            raise DisposableReplayError(
                f"graph {graph_name!r} buffer {buf_name!r}: non-float buffer ({ta.dtype}) "
                "diverged across sentinels"
            )

    return tuple(nondet_names), max_repeat_diff, max_sentinel_diff


def check_disposable_sentinel_replay(
    prepared: Any,
    *,
    graph_names: Sequence[str] | None = None,
    storage: Any | None = None,
    sentinels: Sequence[int] = DEFAULT_SENTINELS,
    include_pools: bool = True,
    include_unused: bool = True,
    stage_active: bool = True,
    strict_bitwise: bool = False,
    progress: Callable[[str], None] | None = None,
    snapshot: Sequence[Mapping[str, Any]] | None = None,
    query_allocation: Callable[[int], tuple[int, int]] | None = None,
    memset_fn: Callable[[int, int, int], None] | None = None,
) -> DisposableReplayReport:
    """Detect uninitialized reads of export-disposable ranges across a graph catalog.

    Pre-splits all export-disposable ranges at CUDA allocation boundaries once,
    then checks each graph independently across every pattern in ``sentinels``
    (default ``(0xA5, 0x5A)``). Before each sentinel pass, disposable ranges are
    filled with the sentinel byte, step inputs and mutable persistent state
    (including device-private tensors discovered in ``prepared.resources``) are
    restored identically, and partially written disposable output buffers are
    normalized to zero. After each replay, deterministic output and persistent
    state buffers are streamed into SHA-256 digests and compared across sentinel
    passes. With ``strict_bitwise=True``, any mismatch fails immediately; with
    ``strict_bitwise=False``, non-deterministic floating-point or packed-byte
    buffers are disambiguated against a tight same-sentinel repeatability
    envelope plus a ``0xFF`` NaN-poison probe.
    """
    import torch

    validated_sentinels = _validate_sentinels(sentinels)
    catalog = _catalog_graphs(prepared)
    if not catalog:
        raise ValueError("prepared model graph catalog is empty")
    if graph_names is None:
        selected = tuple(catalog.keys())
    else:
        selected = tuple(graph_names)
        if not selected:
            raise ValueError("graph_names must be nonempty when specified")
        unknown = [name for name in selected if name not in catalog]
        if unknown:
            raise KeyError(f"unknown graph names not in catalog: {unknown}")

    effective_device = getattr(prepared, "device", None)
    use_cuda = memset_fn is None
    if use_cuda and effective_device is not None:
        torch.cuda.set_device(effective_device)

    ranges = collect_disposable_ranges(
        prepared,
        storage=storage,
        include_pools=include_pools,
        include_unused=include_unused,
        snapshot=snapshot,
    )
    buffers = getattr(prepared, "buffers", None) or {}
    external_intervals: list[tuple[int, int]] = []
    for buf_name, tensor in buffers.items():
        if isinstance(tensor, torch.Tensor) and tensor.numel() > 0:
            if buf_name.startswith(_EXTERNAL_RUNTIME_BUFFER_PREFIXES):
                ptr = tensor.data_ptr()
                external_intervals.append((ptr, ptr + _tensor_span_bytes(tensor)))
    # Also preserve persistent QSA raw_k_ring caches across active decode replays;
    # they appear in export_zero_ranges because cores load with an empty cache.
    resources = (
        getattr(prepared, "resources", None)
        or getattr(prepared, "_resources", None)
        or ()
    )
    for item in resources:
        if (
            stage_active
            and callable(getattr(item, "build_startup_tuning_graph", None))
            and callable(getattr(item, "zero_ranges", None))
        ):
            raise ValueError(
                "active disposable sentinel replay does not yet support tiered_moe "
                "runtimes whose startup directory state requires tiered_moe_init replay"
            )
        if isinstance(item, Mapping):
            for child in item.values():
                ring = getattr(child, "raw_k_ring", None)
                if isinstance(ring, torch.Tensor) and ring.numel() > 0:
                    ptr = ring.data_ptr()
                    external_intervals.append((ptr, ptr + _tensor_span_bytes(ring)))

    def _subtract(
        spans: Sequence[tuple[int, int]], exclusions: Sequence[tuple[int, int]]
    ) -> list[tuple[int, int]]:
        if not exclusions:
            return list(spans)
        merged_exc: list[tuple[int, int]] = []
        for lo, hi in sorted(exclusions):
            if lo >= hi:
                continue
            if merged_exc and lo <= merged_exc[-1][1]:
                merged_exc[-1] = (merged_exc[-1][0], max(hi, merged_exc[-1][1]))
            else:
                merged_exc.append((lo, hi))
        out: list[tuple[int, int]] = []
        for addr, size in spans:
            cur, end = addr, addr + size
            for lo, hi in merged_exc:
                if hi <= cur:
                    continue
                if lo >= end:
                    break
                if cur < lo:
                    out.append((cur, lo - cur))
                cur = max(cur, hi)
            if cur < end:
                out.append((cur, end - cur))
        return out

    immutable_intervals = _immutable_weight_intervals(prepared, storage)
    poisonable_ranges = _subtract(
        ranges, (*external_intervals, *immutable_intervals)
    )
    split_ranges = (
        split_ranges_at_allocation_boundaries(
            poisonable_ranges, query_allocation=query_allocation
        )
        if poisonable_ranges
        else ()
    )
    disposable_intervals = tuple((addr, addr + size) for addr, size in split_ranges)
    dynamic_regions = (
        () if storage is None else tuple(getattr(storage, "dynamic_regions", ()))
    )
    known_ptrs = {
        tensor.data_ptr()
        for tensor in buffers.values()
        if isinstance(tensor, torch.Tensor) and tensor.numel() > 0
    }
    private_state, disposable_private_outputs = _discover_private_mutable_tensors(
        prepared, disposable_intervals, immutable_intervals, dynamic_regions, known_ptrs
    )
    signatures = getattr(prepared, "signatures", None) or {}
    all_step_inputs: set[str] = set()
    for name in selected:
        all_step_inputs.update(_step_input_names(prepared, name))

    pristine_restore, pristine_outputs = _snapshot_restore_state(
        prepared,
        selected[0],
        disposable_intervals,
        dynamic_regions,
        private_state,
        disposable_private_outputs=disposable_private_outputs,
        step_inputs_override=all_step_inputs,
    )

    results: list[GraphReplayResult] = []
    last_summary = FillSummary(
        input_ranges=len(ranges),
        filled_ranges=len(split_ranges),
        filled_bytes=sum(size for _, size in split_ranges),
        fill_byte=validated_sentinels[-1],
    )

    try:
        for name in selected:
            graph = catalog[name]
            _apply_restore_and_normalize(pristine_restore, pristine_outputs)
            active_staged = (
                _stage_active_graph_workload(
                    prepared, name, use_cuda=use_cuda, device=effective_device
                )
                if stage_active
                else False
            )
            restore_pairs, normalized_outputs = _snapshot_restore_state(
                prepared,
                name,
                disposable_intervals,
                dynamic_regions,
                private_state,
                disposable_private_outputs=disposable_private_outputs,
            )
            _apply_restore_and_normalize(restore_pairs, normalized_outputs)
            pre_digests = _hash_checked_buffers(
                prepared,
                name,
                disposable_intervals,
                dynamic_regions,
                private_state,
                disposable_private_outputs=disposable_private_outputs,
            )

            first_sentinel = validated_sentinels[0]
            first_digests: dict[str, str] | None = None
            diverged_names: list[str] = []
            diverged_pattern: int | None = None
            for pattern in validated_sentinels:
                last_summary = _fill_presplit_ranges(
                    split_ranges,
                    input_count=len(ranges),
                    fill_byte=pattern,
                    device=effective_device,
                    memset_fn=memset_fn,
                )
                _apply_restore_and_normalize(restore_pairs, normalized_outputs)
                if use_cuda:
                    torch.cuda.synchronize(effective_device)
                graph.replay()
                if use_cuda:
                    torch.cuda.synchronize(effective_device)
                if active_staged:
                    _check_completion_error(buffers, name, pattern)
                digests = _hash_checked_buffers(
                    prepared,
                    name,
                    disposable_intervals,
                    dynamic_regions,
                    private_state,
                    disposable_private_outputs=disposable_private_outputs,
                )
                if first_digests is None:
                    first_digests = digests
                else:
                    if set(digests) != set(first_digests):
                        raise DisposableReplayError(
                            f"graph {name!r}: checked buffer set changed between sentinel "
                            f"0x{first_sentinel:02x} and 0x{pattern:02x}"
                        )
                    for buf_name in sorted(first_digests):
                        if digests[buf_name] != first_digests[buf_name]:
                            if buf_name not in diverged_names:
                                diverged_names.append(buf_name)
                            if diverged_pattern is None:
                                diverged_pattern = pattern

            assert first_digests is not None
            bitwise_exact = True
            nondet_buffers: tuple[str, ...] = ()
            repeat_max = 0.0
            sentinel_max = 0.0
            graph_sentinels = validated_sentinels
            if diverged_names:
                has_numeric_diverged = False
                for bname in diverged_names:
                    if bname in buffers:
                        tensor_val = buffers[bname]
                    elif bname in private_state:
                        tensor_val = private_state[bname]
                    else:
                        tensor_val = disposable_private_outputs.get(bname)
                    if isinstance(tensor_val, torch.Tensor) and (
                        tensor_val.is_floating_point()
                        or tensor_val.dtype == torch.uint8
                    ):
                        has_numeric_diverged = True
                        break
                if strict_bitwise or not has_numeric_diverged:
                    assert diverged_pattern is not None
                    raise DisposableReplayError(
                        f"graph {name!r} buffer {diverged_names[0]!r}: output diverged between "
                        f"sentinel 0x{first_sentinel:02x} and 0x{diverged_pattern:02x} "
                        "(graph read uninitialized export-disposable scratch)"
                    )
                nondet_buffers, repeat_max, sentinel_max = _disambiguate_nondeterminism(
                    prepared=prepared,
                    graph=graph,
                    graph_name=name,
                    diverged_buffers=diverged_names,
                    validated_sentinels=validated_sentinels,
                    split_ranges=split_ranges,
                    input_count=len(ranges),
                    restore_pairs=restore_pairs,
                    normalized_outputs=normalized_outputs,
                    disposable_intervals=disposable_intervals,
                    dynamic_regions=dynamic_regions,
                    private_state=private_state,
                    disposable_private_outputs=disposable_private_outputs,
                    buffers=buffers,
                    active_staged=active_staged,
                    use_cuda=use_cuda,
                    effective_device=effective_device,
                    memset_fn=memset_fn,
                )
                if _NAN_POISON_SENTINEL not in graph_sentinels:
                    graph_sentinels = (*graph_sentinels, _NAN_POISON_SENTINEL)
                bitwise_exact = False

            mutated = tuple(
                buf_name
                for buf_name in sorted(first_digests)
                if pre_digests.get(buf_name) != first_digests[buf_name]
            )
            sig = signatures.get(name)
            results.append(
                GraphReplayResult(
                    name=name,
                    kind=None if sig is None else getattr(sig, "kind", None),
                    sentinels=graph_sentinels,
                    filled_ranges=last_summary.filled_ranges,
                    filled_bytes=last_summary.filled_bytes,
                    checked_buffers=tuple(sorted(first_digests)),
                    mutated_buffers=mutated,
                    active_staged=active_staged,
                    bitwise_exact=bitwise_exact,
                    nondeterministic_buffers=nondet_buffers,
                    repeat_max_abs_diff=repeat_max,
                    sentinel_max_abs_diff=sentinel_max,
                )
            )
            if progress is not None:
                mode = "bitwise" if bitwise_exact else f"nondet({len(nondet_buffers)})"
                progress(
                    f"checked [{len(results)}/{len(selected)}] {name} "
                    f"(active={active_staged}, {mode}, mutated={len(mutated)})"
                )
    finally:
        _apply_restore_and_normalize(pristine_restore, pristine_outputs)

    return DisposableReplayReport(
        graphs=tuple(results),
        sentinels=validated_sentinels,
        disposable_ranges=len(ranges),
        filled_ranges_per_pass=last_summary.filled_ranges,
        filled_bytes_per_pass=last_summary.filled_bytes,
    )


def _parse_sentinel_byte(value: str) -> int:
    parsed = int(value, 0)
    if not 0 <= parsed <= 255:
        raise argparse.ArgumentTypeError(
            f"sentinel byte must be in [0, 255]; got {value!r}"
        )
    return parsed


def _prepare_and_check_cli(
    args: argparse.Namespace, extra_args: Sequence[str]
) -> DisposableReplayReport:
    from hyperflare_recipes.recipes import recipes as official_recipes
    from ignition.cli import environment, parse_args as ignition_parse_args
    from ignition.cli.config import Configuration
    from ignition.cli.preparation import (
        Host,
        derive,
        fetch,
        resolve_model,
        resolve_parameters,
    )

    official = official_recipes()
    export_argv = ["export", args.model]
    if args.gpus is not None:
        export_argv.extend(["--gpus", args.gpus])
    export_argv.extend(extra_args)
    parsed = ignition_parse_args(
        export_argv, recipes=official, prog="qualify.disposable_replay"
    )

    configuration = Configuration.load(getattr(parsed, "config", None))
    model = resolve_model(configuration, args.model, recipes=official)
    host = Host.discover()
    parameters = resolve_parameters(model, parsed, configuration)
    plan = derive(configuration, model, host, gpus=args.gpus, parameters=parameters)
    if plan.world_size != 1:
        raise ValueError(
            "qualify.disposable_replay supports single-GPU (world_size=1) plans only; "
            f"got world_size={plan.world_size}"
        )

    # Apply device visibility (CUDA_VISIBLE_DEVICES) and recipe b12x_environment
    # before importing torch or initializing CUDA.
    environment.apply(configuration, plan.gpus, plan.recipe.b12x_environment)

    import torch
    from ignition.preparation.core_storage import CoreStorage
    from ignition.preparation.tuning_replicas import prepare_recipe

    snapshot = Path(
        model.directory
        if model.directory is not None
        else fetch(model, configuration.directory("hub_cache"))
    )

    torch.cuda.set_device(0)
    storage = CoreStorage(world=plan.world_size)
    try:
        with storage:
            prepared = prepare_recipe(
                model.recipe.prepare,
                snapshot,
                plan,
                compile_forwards=not args.no_compile,
                kernel_cache=configuration.directory("kernel_cache"),
                progress=lambda message: print(message, file=sys.stderr, flush=True),
                core_storage=storage,
            )
        with prepared:
            root = getattr(prepared, "model", prepared)
            graph_names = None if args.graphs is None else tuple(args.graphs)
            return check_disposable_sentinel_replay(
                root,
                graph_names=graph_names,
                storage=storage,
                sentinels=tuple(args.sentinels),
                strict_bitwise=args.strict_bitwise,
                progress=lambda message: print(message, file=sys.stderr, flush=True),
            )
    finally:
        storage.close()


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Detect uninitialized reads of export-disposable ranges by poisoning them "
            "with differential non-zero sentinels before replaying each captured graph."
        )
    )
    parser.add_argument(
        "model", help="Registered model alias, repository ID, or local checkpoint path"
    )
    parser.add_argument(
        "--gpus", default=None, help="Comma-separated GPU indices (default: planned)"
    )
    parser.add_argument(
        "--graphs",
        nargs="+",
        default=None,
        help="Non-empty subset of graph names to check (default: all serving graphs)",
    )
    parser.add_argument(
        "--sentinels",
        nargs="+",
        type=_parse_sentinel_byte,
        default=list(DEFAULT_SENTINELS),
        help="At least two distinct sentinel bytes (default: 0xa5 0x5a)",
    )
    parser.add_argument(
        "--no-compile", action="store_true", help="Disable Inductor forward compilation"
    )
    parser.add_argument(
        "--strict-bitwise",
        action="store_true",
        help="Require bitwise SHA-256 identity without repeatability/0xFF disambiguation",
    )
    parser.add_argument(
        "--output", type=Path, default=None, help="Optional path to write JSON report"
    )
    args, extra_args = parser.parse_known_args(argv)

    report = _prepare_and_check_cli(args, extra_args)
    mib = 1 << 20
    patterns = ", ".join(f"0x{b:02x}" for b in report.sentinels)
    print(
        f"PASS: checked {len(report.graphs)} graphs across sentinels [{patterns}]; "
        f"filled {report.filled_ranges_per_pass} ranges "
        f"({report.filled_bytes_per_pass / mib:.2f} MiB) before each pass",
        flush=True,
    )
    for item in report.graphs:
        det_note = (
            "bitwise"
            if item.bitwise_exact
            else (
                f"nondet={len(item.nondeterministic_buffers)} "
                f"repeat_diff={item.repeat_max_abs_diff:.4g} "
                f"sentinel_diff={item.sentinel_max_abs_diff:.4g}"
            )
        )
        print(
            f"  - {item.name} (kind={item.kind}, active={item.active_staged}, "
            f"{det_note}, mutated={len(item.mutated_buffers)}, "
            f"checked={len(item.checked_buffers)})",
            flush=True,
        )
    if args.output is not None:
        from qualify.provenance import write_json

        write_json(args.output, report.to_dict())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
