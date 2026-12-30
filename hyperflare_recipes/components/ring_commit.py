# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Commit accepted token prefixes from packed staging into multiple byte rings."""

import contextlib

import torch
from torch._guards import detect_fake_mode
import triton
import triton.language as tl

from ignition.preparation.persistent import persistent_copy
from ignition.preparation.tensor_metadata import record_numeric_tensor

_MAX_TRITON_BLOCK = 1_048_576


def _launch_device_context(tensor: torch.Tensor):
    device = tensor.device
    if device.type != "cuda":
        return contextlib.nullcontext()
    if torch.compiler.is_dynamo_compiling():
        return torch.cuda.device(device)
    if detect_fake_mode(tensor) is not None:
        return contextlib.nullcontext()
    return torch.cuda.device(device)


def _is_8byte_aligned_base(tensor: torch.Tensor) -> bool:
    if torch.compiler.is_dynamo_compiling():
        return True
    if tensor.storage_offset() % 8 != 0:
        return False
    if detect_fake_mode(tensor) is None:
        return tensor.data_ptr() % 8 == 0
    return True


@torch.library.custom_op(
    "flare::ring_commit_require_u64_aligned",
    mutates_args=("backing",),
)
def _require_u64_aligned(backing: torch.Tensor, staging: torch.Tensor) -> None:
    if backing.data_ptr() % 8 != 0 or staging.data_ptr() % 8 != 0:
        raise ValueError("compiled u64 ring commit requires 8-byte-aligned backing and staging bases")


@_require_u64_aligned.register_fake
def _require_u64_aligned_fake(backing: torch.Tensor, staging: torch.Tensor) -> None:
    return None


@triton.jit
def _commit(Staged, Backing, Offsets, Rows, Starts, Lengths, ROW_STRIDE: tl.constexpr,
            STAGED_STRIDE: tl.constexpr, REGION_STRIDE: tl.constexpr,
            ROWS_STRIDE: tl.constexpr, STARTS_STRIDE: tl.constexpr, LENGTHS_STRIDE: tl.constexpr,
            WINDOW: tl.constexpr, RECORD: tl.constexpr, BLOCK: tl.constexpr, USE_U64: tl.constexpr):
    item = tl.program_id(0).to(tl.int64)
    request = tl.program_id(1).to(tl.int64)
    region = tl.program_id(2).to(tl.int64)
    length = tl.load(Lengths + request * LENGTHS_STRIDE).to(tl.int64)
    start = tl.load(Starts + request * STARTS_STRIDE).to(tl.int64)
    row = tl.load(Rows + request * ROWS_STRIDE).to(tl.int64)
    token = tl.maximum(0, length - WINDOW) + item
    if not ((token < length) & (row > 0)):
        return

    offset = tl.load(Offsets + region).to(tl.int64)
    slot = (start + token) % WINDOW
    source = Staged + (region * REGION_STRIDE + request * STAGED_STRIDE + (WINDOW + token) * RECORD)
    destination = Backing + (row * ROW_STRIDE + offset + slot * RECORD)
    lane = tl.arange(0, BLOCK)
    if USE_U64:
        mask = lane < (RECORD // 8)
        value = tl.load(source.to(tl.pointer_type(tl.int64)) + lane, mask, other=0, eviction_policy="evict_first")
        tl.store(destination.to(tl.pointer_type(tl.int64)) + lane, value, mask, eviction_policy="evict_first")
    else:
        mask = lane < RECORD
        value = tl.load(source + lane, mask, other=0, eviction_policy="evict_first")
        tl.store(destination + lane, value, mask, eviction_policy="evict_first")


class PreparedRingCommit:
    """Commit per-region staging produced inside a speculative forward.

    Admission validates distinct positive destination rows in
    ``1 <= row < backing.shape[0]``, non-negative start positions, and accepted
    counts in ``0 <= count <= token_capacity``. Row zero and unaccepted ring
    records are preserved; when an accepted prefix exceeds ``window_tokens``,
    only its last ``window_tokens`` records are written. The kernel receives the
    complete ``uint8`` backing tensor directly so compiled forwards mutate it
    in place. Compiled ``torch.compile`` and ``aot_forward`` paths select
    64-bit word transfers when the prepared geometry and tensor strides are
    8-byte aligned and guard base-pointer alignment before launch, raising
    ``ValueError`` instead of issuing misaligned 64-bit loads or stores.
    """

    def __init__(self, backing, offsets, rows, starts, *, token_capacity, window_tokens, record_bytes, staging=None):
        if (backing.device.type != "cuda" or backing.dtype != torch.uint8 or backing.ndim != 2
                or not backing.shape[0] or backing.stride(1) != 1 or backing.stride(0) < backing.shape[1]
                or rows.ndim != 1 or rows.numel() == 0 or starts.shape != rows.shape
                or rows.dtype != torch.int64 or starts.dtype != torch.int64
                or any(value.device != backing.device for value in (rows, starts))):
            raise ValueError("ring commits require nonempty CUDA byte backing and matching int64 row/position vectors")
        if any(type(value) is not int or value <= 0 for value in (token_capacity, window_tokens, record_bytes)):
            raise ValueError("ring and staging capacities must be positive integers")
        offsets = tuple(offsets)
        size = window_tokens * record_bytes
        if (not offsets or any(type(offset) is not int or offset < 0 or offset + size > backing.shape[1]
                               for offset in offsets)
                or any(first + size > second for first, second in zip(sorted(offsets), sorted(offsets)[1:]))):
            raise ValueError("ring regions must be distinct non-overlapping fields within each backing row")
        offsets_u64_aligned = record_bytes % 8 == 0 and all(offset % 8 == 0 for offset in offsets)
        u64_block = max(16, triton.next_power_of_2(record_bytes // 8)) if record_bytes % 8 == 0 else None
        byte_block = max(16, triton.next_power_of_2(record_bytes))
        backing_u64_aligned = (
            offsets_u64_aligned
            and _is_8byte_aligned_base(backing)
            and backing.stride(0) % 8 == 0
        )
        grid = (min(token_capacity, window_tokens), rows.numel(), len(offsets))
        if grid[1] > 65535 or grid[2] > 65535 or grid[0] * grid[1] * grid[2] >= 2**31:
            raise ValueError("ring commit exceeds Triton launch grid limits")
        initial_block = u64_block if backing_u64_aligned else byte_block
        if initial_block > _MAX_TRITON_BLOCK:
            raise ValueError("ring commit record exceeds Triton block size limit")
        self.backing, self.rows, self.starts = backing, rows, starts
        self.offsets = persistent_copy(torch.tensor(offsets, dtype=torch.int64, device=backing.device))
        record_numeric_tensor(self.offsets)
        from ignition.preparation.scratch import bind_scratch

        shape = (len(offsets), rows.numel(), (window_tokens + token_capacity) * record_bytes)
        self.staging_shape, self.rows_shape = shape, tuple(rows.shape)
        self.staging = bind_scratch({"staging": (shape, torch.uint8)}, device=backing.device,
            workspace=None if staging is None else {"staging": staging})["staging"]
        self.staging.zero_()
        self.token_capacity = token_capacity
        self.window_tokens, self.record_bytes = window_tokens, record_bytes
        self._backing_u64_aligned = backing_u64_aligned
        self._u64_block = u64_block
        self._byte_block = byte_block
        self.grid = grid

    def functional(self):
        self.staging = self.rows = self.starts = None
        return self

    def _use_u64(self, staging: torch.Tensor) -> bool:
        backing = self.backing
        return (
            self._backing_u64_aligned
            and _is_8byte_aligned_base(backing)
            and backing.stride(0) % 8 == 0
            and _is_8byte_aligned_base(staging)
            and (self.staging_shape[0] <= 1 or staging.stride(0) % 8 == 0)
            and (self.staging_shape[1] <= 1 or staging.stride(1) % 8 == 0)
        )

    def __call__(self, counts, *, staging, rows, starts):
        backing = self.backing
        if (counts.shape != self.rows_shape or counts.dtype not in (torch.int32, torch.int64)
                or counts.device != backing.device):
            raise ValueError("accepted counts must match the ring commit's request rows")
        for name, vector in (("rows", rows), ("starts", starts)):
            if vector.shape != self.rows_shape or vector.dtype != torch.int64 or vector.device != backing.device:
                raise ValueError(f"ring commit {name} must be a matching int64 vector on the backing device")
        if (staging.shape != self.staging_shape or staging.dtype != torch.uint8 or staging.device != backing.device
                or staging.stride(2) != 1 or staging.stride(1) < 0 or staging.stride(0) < 0):
            raise ValueError("ring commit staging requires contiguous record bytes of the prepared shape on the backing device")
        use_u64 = self._use_u64(staging)
        block = self._u64_block if use_u64 else self._byte_block
        if block > _MAX_TRITON_BLOCK:
            raise ValueError("ring commit record exceeds Triton block size limit")
        if use_u64 and (
            torch.compiler.is_dynamo_compiling()
            or detect_fake_mode(backing) is not None
            or detect_fake_mode(staging) is not None
        ):
            _require_u64_aligned(backing, staging)

        with _launch_device_context(self.backing):
            torch.library.wrap_triton(_commit)[self.grid](
                staging, self.backing, self.offsets, rows, starts, counts,
                self.backing.stride(0), staging.stride(1), staging.stride(0),
                rows.stride(0), starts.stride(0), counts.stride(0),
                self.window_tokens, self.record_bytes, block, use_u64, num_warps=4)
