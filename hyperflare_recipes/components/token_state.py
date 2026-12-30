# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Packed token consumption and optional previous-token context for captured forwards."""

import contextlib

import torch
import triton
import triton.language as tl
from torch._guards import detect_fake_mode
from torch._subclasses.fake_tensor import is_fake, maybe_get_fake_mode
from torch._subclasses.functional_tensor import FunctionalTensor
from torch.fx.experimental.proxy_tensor import get_proxy_mode

from ignition.components.sampling import DeviceRequestState, _check_tensor, _compile

_MAX_INT32 = (1 << 31) - 1
_MIN_INT64 = -(1 << 63)
_MAX_INT64 = (1 << 63) - 1

_GATHER_POINTER_PARAMS = (
    "Slots",
    "Epochs",
    "Live",
    "Generation",
    "Status",
    "Pending",
    "Consumed",
    "History",
    "PackedPending",
    "PackedPositions",
    "PackedHistory",
    "PackedActive",
)

_CONSUME_POINTER_PARAMS = (
    "Tokens",
    "CuSeq",
    "Slots",
    "Epochs",
    "Live",
    "Generation",
    "Status",
    "Error",
    "Pending",
    "Consumed",
    "History",
)


@triton.jit(do_not_specialize_on_alignment=_GATHER_POINTER_PARAMS)
def _gather(Slots, Epochs, Live, Generation, Status, Pending, Consumed, History,
            PackedPending, PackedPositions, PackedHistory, PackedActive, ROWS: tl.constexpr, CS: tl.constexpr, HS: tl.constexpr, HISTORY: tl.constexpr, PAD: tl.constexpr, SLOTS: tl.constexpr = 4):
    row = tl.program_id(0)
    slot = tl.load(Slots + row)
    valid = (row < tl.load(Live)) & (slot >= 0) & (slot < SLOTS)
    valid &= tl.load(Generation + slot, valid, other=-1) == tl.load(Epochs + row)
    valid &= tl.load(Status + slot, valid, other=0) == 1
    tl.store(PackedPending + row, tl.load(Pending + slot, valid, other=-1))
    tl.store(PackedPositions + row, tl.load(Consumed + slot * CS, valid, other=0))
    tl.store(PackedActive + row, valid.to(tl.int32))
    if HISTORY:
        history_index = tl.arange(0, 2)
        history = tl.load(History + slot * HS + history_index, valid, other=PAD)
        tl.store(PackedHistory + row * 2 + history_index, history)


@triton.jit(do_not_specialize_on_alignment=_CONSUME_POINTER_PARAMS)
def _consume(Tokens, CuSeq, Slots, Epochs, Live, Generation, Status, Error, Pending, Consumed,
             History, ROWS: tl.constexpr, CAPACITY: tl.constexpr, CS: tl.constexpr, HS: tl.constexpr, HISTORY: tl.constexpr, SLOTS: tl.constexpr = 4):
    slot = tl.program_id(0)
    _n0: tl.constexpr = 1 if ROWS <= 1 else ROWS - 1
    _n1: tl.constexpr = _n0 | (_n0 >> 1)
    _n2: tl.constexpr = _n1 | (_n1 >> 2)
    _n3: tl.constexpr = _n2 | (_n2 >> 4)
    _n4: tl.constexpr = _n3 | (_n3 >> 8)
    _n5: tl.constexpr = _n4 | (_n4 >> 16)
    _pow2: tl.constexpr = 1 if ROWS <= 1 else _n5 + 1
    TILE: tl.constexpr = _pow2 if _pow2 <= 1024 else 1024

    live = tl.load(Live)
    gen = tl.load(Generation + slot)
    count = tl.full((), 0, tl.int32)
    matched_row = tl.full((), 0, tl.int32)
    num_tiles: tl.constexpr = (ROWS + TILE - 1) // TILE
    lane_offs = tl.arange(0, TILE)
    for tile_idx in tl.range(0, num_tiles):
        rows = tile_idx * TILE + lane_offs
        in_bounds = rows < ROWS
        matches = in_bounds & (rows < live)
        matches &= tl.load(Slots + rows, in_bounds, other=-1) == slot
        matches &= tl.load(Epochs + rows, in_bounds, other=-1) == gen
        count += tl.sum(matches.to(tl.int32), 0)
        tile_row = tl.max(tl.where(matches, rows, 0), 0)
        matched_row = tl.maximum(matched_row, tile_row)

    if (count > 0) & (tl.load(Status + slot) == 1):
        if count > 1:
            tl.store(Status + slot, 3)
            tl.store(Error + slot, 4)
        else:
            row = matched_row
            start, end = tl.load(CuSeq + row), tl.load(CuSeq + row + 1)
            length = end - start
            pending = tl.load(Pending + slot)
            first = tl.load(Tokens + start, (start >= 0) & (start < CAPACITY), other=-1)
            valid = (start >= 0) & (end <= CAPACITY) & (end >= start)
            valid &= (length == 0) | (pending < 0) | ((length == 1) & (first == pending))
            if not valid:
                tl.store(Status + slot, 3)
                tl.store(Error + slot, 3)
            elif length > 0:
                consumed = tl.load(Consumed + slot * CS)
                if HISTORY:
                    old_last = tl.load(History + slot * HS + 1)
                    last = tl.load(Tokens + end - 1)
                    previous = tl.load(Tokens + end - 2, length >= 2, other=0)
                    previous = tl.where(length >= 2, previous, old_last)
                    tl.store(History + slot * HS, previous)
                    tl.store(History + slot * HS + 1, last)
                final = consumed + length
                tl.store(Consumed + slot * CS, final)
                tl.store(Pending + slot, -1)


def _cuda_is_available() -> bool:
    return torch.cuda.is_available()


@torch.compiler.assume_constant_result
def _has_cuda_device(device_index: int | None) -> bool:
    if not _cuda_is_available():
        return False
    count = torch.cuda.device_count()
    if device_index is None:
        return count > 0
    return 0 <= device_index < count


def _unwrap_tensor(value: torch.Tensor) -> torch.Tensor:
    inner = value
    while isinstance(inner, FunctionalTensor):
        inner = inner.from_functional()
    return inner


def _launch_device_context(device: torch.device, *args: torch.Tensor | None):
    if device.type != "cuda" or not _has_cuda_device(device.index):
        return contextlib.nullcontext()
    if torch.compiler.is_dynamo_compiling():
        return torch.cuda.device(device)
    tensors = tuple(_unwrap_tensor(arg) for arg in args if isinstance(arg, torch.Tensor))
    if detect_fake_mode(tensors) is not None or any(is_fake(arg) for arg in tensors):
        return contextlib.nullcontext()
    return torch.cuda.device(device)


def _check_operand(tensor, shape, dtype, device, name: str, *, contiguous: bool = True) -> None:
    if not isinstance(tensor, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor")
    if tensor.layout != torch.strided or tensor.is_nested:
        raise ValueError(f"{name} requires strided non-nested tensor storage")
    _check_tensor(tensor, shape, dtype, device, name, contiguous=contiguous)
    if torch.compiler.is_compiling():
        return
    inner = _unwrap_tensor(tensor)
    if inner.is_neg() or inner.is_conj():
        raise ValueError(f"{name} does not support lazy-negated or conjugated tensor views")
    if get_proxy_mode() is None and not is_fake(inner) and inner.numel() > 0:
        if inner.data_ptr() % inner.element_size() != 0:
            raise ValueError(f"{name} requires naturally aligned tensor storage")


def _check_fake_modes(*tensors: torch.Tensor | None) -> None:
    if torch.compiler.is_compiling() or get_proxy_mode() is not None:
        return
    present = tuple(_unwrap_tensor(t) for t in tensors if isinstance(t, torch.Tensor))
    if not present:
        return
    fake_flags = []
    modes = []
    for tensor in present:
        try:
            tensor_is_fake = bool(is_fake(tensor))
            mode = maybe_get_fake_mode(tensor)
        except AssertionError as exc:
            raise ValueError("token state operands must share one FakeTensorMode") from exc
        fake_flags.append(tensor_is_fake)
        if mode is not None:
            modes.append(mode)
    if any(fake_flags) and not all(fake_flags):
        raise ValueError("token state operands cannot mix real tensors and FakeTensors")
    if modes and any(mode is not modes[0] for mode in modes[1:]):
        raise ValueError("token state operands must share one FakeTensorMode")


def _row_layout(tensor: torch.Tensor, *, allow_data_ptr: bool):
    inner = _unwrap_tensor(tensor)
    elem = inner.element_size()
    if allow_data_ptr and not is_fake(inner):
        storage_key = None
        base = inner.data_ptr()
    else:
        storage_key = inner.untyped_storage()._cdata
        base = inner.storage_offset() * elem
    if inner.is_contiguous():
        return (storage_key, base, 1, inner.numel() * elem, inner.numel() * elem)
    if inner.ndim == 1:
        return (storage_key, base, inner.shape[0], elem, inner.stride(0) * elem)
    if inner.ndim == 2 and inner.stride(1) == 1:
        return (storage_key, base, inner.shape[0], inner.shape[1] * elem, inner.stride(0) * elem)
    raise ValueError("token state overlap check requires contiguous or row-strided 1D/2D tensors")


def _contiguous_overlaps_strided(lo: int, hi: int, base: int, count: int, row_bytes: int, step_bytes: int) -> bool:
    if count <= 0 or row_bytes <= 0 or hi <= lo:
        return False
    i_min = max(0, (lo - base - row_bytes) // step_bytes + 1)
    i_max = min(count - 1, (hi - base - 1) // step_bytes)
    return i_min <= i_max


def _layouts_overlap(left, right) -> bool:
    key_a, base_a, count_a, row_a, step_a = left
    key_b, base_b, count_b, row_b, step_b = right
    if key_a != key_b:
        return False
    if count_a <= 0 or count_b <= 0 or row_a <= 0 or row_b <= 0:
        return False
    end_a = base_a + (count_a - 1) * step_a + row_a
    end_b = base_b + (count_b - 1) * step_b + row_b
    if end_a <= base_b or end_b <= base_a:
        return False
    contig_a = count_a == 1 or row_a >= step_a
    contig_b = count_b == 1 or row_b >= step_b
    if contig_a and contig_b:
        return True
    if contig_a:
        return _contiguous_overlaps_strided(base_a, end_a, base_b, count_b, row_b, step_b)
    if contig_b:
        return _contiguous_overlaps_strided(base_b, end_b, base_a, count_a, row_a, step_a)
    if count_a > count_b:
        base_a, count_a, row_a, step_a, base_b, count_b, row_b, step_b = (
            base_b, count_b, row_b, step_b, base_a, count_a, row_a, step_a
        )
    for index in range(count_a):
        lo = base_a + index * step_a
        if _contiguous_overlaps_strided(lo, lo + row_a, base_b, count_b, row_b, step_b):
            return True
    return False


def _check_disjoint(
    writes: tuple[tuple[str, torch.Tensor | None], ...],
    reads: tuple[tuple[str, torch.Tensor | None], ...],
    *,
    allow_data_ptr: bool,
) -> None:
    if torch.compiler.is_compiling():
        return
    write_layouts = [
        (name, _row_layout(tensor, allow_data_ptr=allow_data_ptr))
        for name, tensor in writes
        if isinstance(tensor, torch.Tensor)
    ]
    read_layouts = [
        (name, _row_layout(tensor, allow_data_ptr=allow_data_ptr))
        for name, tensor in reads
        if isinstance(tensor, torch.Tensor)
    ]
    for i, (name_a, layout_a) in enumerate(write_layouts):
        for name_b, layout_b in write_layouts[i + 1 :]:
            if _layouts_overlap(layout_a, layout_b):
                raise ValueError(f"token state mutable buffers must not overlap: {name_a} and {name_b}")
        for name_b, layout_b in read_layouts:
            if _layouts_overlap(layout_a, layout_b):
                raise ValueError(f"token state mutable buffer overlaps input: {name_a} and {name_b}")


@torch.library.custom_op(
    "flare::token_state_guard_consume",
    mutates_args=("anchor",),
)
def _guard_consume(
    anchor: torch.Tensor,
    other_writes: list[torch.Tensor],
    reads: list[torch.Tensor],
    write_names: str,
    read_names: str,
) -> None:
    w_names = write_names.split(",") if write_names else []
    r_names = read_names.split(",") if read_names else []
    writes = tuple(
        (w_names[index] if index < len(w_names) else f"write_{index}", tensor)
        for index, tensor in enumerate((anchor, *other_writes))
    )
    read_pairs = tuple(
        (r_names[index] if index < len(r_names) else f"read_{index}", tensor)
        for index, tensor in enumerate(reads)
    )
    for name, tensor in (*writes, *read_pairs):
        inner = _unwrap_tensor(tensor)
        if not is_fake(inner) and inner.numel() > 0 and inner.data_ptr() % inner.element_size() != 0:
            raise ValueError(f"{name} requires naturally aligned tensor storage")
    _check_disjoint(writes, read_pairs, allow_data_ptr=True)


@_guard_consume.register_fake
def _guard_consume_fake(
    anchor: torch.Tensor,
    other_writes: list[torch.Tensor],
    reads: list[torch.Tensor],
    write_names: str,
    read_names: str,
) -> None:
    return None


def _emit_consume_guard(
    write_pairs: tuple[tuple[str, torch.Tensor | None], ...],
    read_pairs: tuple[tuple[str, torch.Tensor | None], ...],
) -> None:
    live_writes = [(name, tensor) for name, tensor in write_pairs if isinstance(tensor, torch.Tensor)]
    live_reads = [(name, tensor) for name, tensor in read_pairs if isinstance(tensor, torch.Tensor)]
    if not live_writes:
        return
    _guard_consume(
        live_writes[0][1],
        [tensor for _, tensor in live_writes[1:]],
        [tensor for _, tensor in live_reads],
        ",".join(name for name, _ in live_writes),
        ",".join(name for name, _ in live_reads),
    )


def _resolve_neg_if_tracing(tensor: torch.Tensor | None) -> torch.Tensor | None:
    if tensor is None:
        return None
    if torch.compiler.is_compiling() or get_proxy_mode() is not None:
        return tensor.resolve_neg()
    return tensor


class PreparedTokenState:
    """Gather packed decode inputs and commit consumed prefill/decode spans.

    Call ``gather`` before forward and ``consume`` after forward. ``token_ids``
    is packed by ``cu_seqlens``; each live row must refer to a unique physical
    slot and its epoch. A pending sample can only be consumed as a one-token
    span containing that sample. Zero-token spans do not change state. Neither
    operation changes penalty counts or RNG state. Recipes may supply a strided
    two-token history for previous-token embeddings. Without history, these
    kernels only gather and commit counters, pending tokens, and active flags.
    """

    def __init__(self, state: DeviceRequestState, token_ids, cu_seqlens, row_slot_ids, row_generations, live_rows,
                 *, history: torch.Tensor | None = None, history_pad_id: int = 0, buffers=None):
        if type(history_pad_id) is not int or not _MIN_INT64 <= history_pad_id <= _MAX_INT64:
            raise ValueError("history_pad_id must be a signed 64-bit integer")
        if not isinstance(row_slot_ids, torch.Tensor):
            raise TypeError("row_slot_ids must be a torch.Tensor")
        if not isinstance(token_ids, torch.Tensor):
            raise TypeError("token_ids must be a torch.Tensor")
        if not isinstance(getattr(state, "generation", None), torch.Tensor):
            raise TypeError("state.generation must be a torch.Tensor")
        capacity = state.capacity
        rows, device = row_slot_ids.numel(), state.generation.device
        if (
            device.type != "cuda"
            or type(capacity) is not int
            or not 1 <= capacity <= _MAX_INT32
            or row_slot_ids.ndim != 1
            or not 1 <= rows <= capacity
            or token_ids.ndim != 1
            or not 1 <= token_ids.numel() <= _MAX_INT32
        ):
            raise ValueError("token state requires CUDA storage, rows within request capacity and a nonempty packed token capacity")

        for tensor, shape, dtype, name, contiguous in (
            (state.generation, (capacity,), torch.int64, "state.generation", True),
            (state.status, (capacity,), torch.int32, "state.status", True),
            (state.error_code, (capacity,), torch.int32, "state.error_code", True),
            (state.pending_token, (capacity,), torch.int64, "state.pending_token", True),
            (state.consumed_tokens, (capacity,), torch.int64, "state.consumed_tokens", False),
            (row_slot_ids, (rows,), torch.int32, "row_slot_ids", True),
            (row_generations, (rows,), torch.int64, "row_generations", True),
            (live_rows, (1,), torch.int32, "live_rows", True),
            (token_ids, (token_ids.numel(),), torch.int64, "token_ids", True),
            (cu_seqlens, (rows + 1,), torch.int32, "cu_seqlens", True),
        ):
            _check_operand(tensor, shape, dtype, device, name, contiguous=contiguous)
        if state.consumed_tokens.stride(0) <= 0:
            raise ValueError("state.consumed_tokens requires positive row stride")
        if history is not None:
            _check_operand(history, (capacity, 2), torch.int64, device, "history", contiguous=False)
            min_row_stride = 2 if capacity > 1 else 1
            if history.stride(0) < min_row_stride or history.stride(1) != 1:
                raise ValueError("history requires non-overlapping positive row stride and contiguous columns")

        self.state = state

        def empty(shape, dtype, name):
            if buffers is None:
                return state.generation.new_empty(shape, dtype=dtype)
            out = buffers.zeros(shape, dtype)
            _check_operand(out, shape, dtype, device, name)
            return out

        self.pending_tokens = empty((rows,), torch.int64, "pending_tokens")
        self.positions = empty((rows,), torch.int64, "positions")
        self.history = None if history is None else empty((rows, 2), torch.int64, "packed_history")
        self.active = empty((rows,), torch.int32, "active")

        _check_fake_modes(
            state.generation,
            state.status,
            state.error_code,
            state.pending_token,
            state.consumed_tokens,
            token_ids,
            cu_seqlens,
            row_slot_ids,
            row_generations,
            live_rows,
            history,
            self.pending_tokens,
            self.positions,
            self.history,
            self.active,
        )
        allow_ptr = get_proxy_mode() is None
        _check_disjoint(
            (
                ("pending_tokens", self.pending_tokens),
                ("positions", self.positions),
                ("packed_history", self.history),
                ("active", self.active),
            ),
            (
                ("token_ids", token_ids),
                ("cu_seqlens", cu_seqlens),
                ("row_slot_ids", row_slot_ids),
                ("row_generations", row_generations),
                ("live_rows", live_rows),
                ("state.generation", state.generation),
                ("state.status", state.status),
                ("state.error_code", state.error_code),
                ("state.pending_token", state.pending_token),
                ("state.consumed_tokens", state.consumed_tokens),
                ("history", history),
            ),
            allow_data_ptr=allow_ptr,
        )
        _check_disjoint(
            (
                ("state.status", state.status),
                ("state.error_code", state.error_code),
                ("state.pending_token", state.pending_token),
                ("state.consumed_tokens", state.consumed_tokens),
                ("history", history),
            ),
            (
                ("token_ids", token_ids),
                ("cu_seqlens", cu_seqlens),
                ("row_slot_ids", row_slot_ids),
                ("row_generations", row_generations),
                ("live_rows", live_rows),
                ("state.generation", state.generation),
            ),
            allow_data_ptr=allow_ptr,
        )

        self._gather_args = (row_slot_ids, row_generations, live_rows, state.generation, state.status,
            state.pending_token, state.consumed_tokens, history,
            self.pending_tokens, self.positions, self.history, self.active, rows,
            state.consumed_tokens.stride(0), 0 if history is None else history.stride(0), history is not None, history_pad_id, capacity)
        self._consume_args = (token_ids, cu_seqlens, row_slot_ids, row_generations, live_rows, state.generation,
            state.status, state.error_code, state.pending_token, state.consumed_tokens,
            history, rows, token_ids.numel(),
            state.consumed_tokens.stride(0), 0 if history is None else history.stride(0), history is not None, capacity)
        self._rows = rows
        self._token_capacity = token_ids.numel()
        self._prepared = False

    def prepare(self) -> None:
        if self._prepared:
            return
        device = self.state.generation.device
        with _launch_device_context(device, *self._gather_args[:12], *self._consume_args[:11]):
            gather = _compile(_gather, self._gather_args, (self._rows, 1, 1))
            consume = _compile(_consume, self._consume_args, (self.state.capacity, 1, 1))
        self._gather = gather
        self._consume = consume
        self._prepared = True

    def functional(self, *, dynamic_inputs=False):
        """Keep prepared kernels while supplying packed storage at each invocation."""
        if type(dynamic_inputs) is not bool:
            raise ValueError("dynamic_inputs must be a bool")
        if not self._prepared:
            raise RuntimeError("token state prepare() must complete before functional execution")
        if self._gather_args is not None:
            self._gather_inputs, self._gather_constants = self._gather_args[:8], self._gather_args[12:]
            self._consume_inputs = self._consume_args[2:]
            self._gather_args = self._consume_args = None
            self._gather.args = self._consume.args = None
            self.pending_tokens = self.positions = self.history = self.active = None
        elif not dynamic_inputs and any(value is None for value in self._gather_inputs[:3]):
            raise ValueError("functional token state with dynamic_inputs=True cannot revert to bound row operands")
        if dynamic_inputs:
            self._gather_inputs = (None, None, None, *self._gather_inputs[3:])
            self._consume_inputs = (None, None, None, *self._consume_inputs[3:])
        return self

    def _runtime_rows(self, defaults, row_slot_ids, row_generations, live_rows):
        inputs = list(defaults)
        for index, value in enumerate((row_slot_ids, row_generations, live_rows)):
            if value is not None:
                inputs[index] = value
        if any(value is None for value in inputs[:3]):
            raise ValueError("functional token state requires runtime row operands")
        device = self.state.generation.device
        for tensor, shape, dtype, name in ((inputs[0], (self._rows,), torch.int32, "row_slot_ids"),
                (inputs[1], (self._rows,), torch.int64, "row_generations"),
                (inputs[2], (1,), torch.int32, "live_rows")):
            _check_operand(tensor, shape, dtype, device, name)
        inputs[0] = _resolve_neg_if_tracing(inputs[0])
        inputs[1] = _resolve_neg_if_tracing(inputs[1])
        inputs[2] = _resolve_neg_if_tracing(inputs[2])
        return inputs

    def gather(self, row_slot_ids=None, row_generations=None, live_rows=None):
        if not self._prepared:
            raise RuntimeError("token state prepare() must complete before capture")
        device = self.state.generation.device
        if self._gather_args is None:
            from ignition.preparation.triton import launch_triton

            inputs = self._runtime_rows(self._gather_inputs, row_slot_ids, row_generations, live_rows)
            proto = inputs[0]
            pending = proto.new_empty((self._rows,), dtype=torch.int64)
            positions = proto.new_empty((self._rows,), dtype=torch.int64)
            history = (proto.new_empty((self._rows, 2), dtype=torch.int64)
                       if self._gather_constants[3] else None)
            active = proto.new_empty((self._rows,), dtype=torch.int32)
            _check_fake_modes(*inputs, pending, positions, history, active)
            if torch.compiler.is_compiling() or get_proxy_mode() is not None:
                _emit_consume_guard(
                    (
                        ("pending_tokens", pending),
                        ("positions", positions),
                        ("packed_history", history),
                        ("active", active),
                    ),
                    (
                        ("row_slot_ids", inputs[0]),
                        ("row_generations", inputs[1]),
                        ("live_rows", inputs[2]),
                        ("state.generation", inputs[3]),
                        ("state.status", inputs[4]),
                        ("state.pending_token", inputs[5]),
                        ("state.consumed_tokens", inputs[6]),
                        ("history", inputs[7]),
                    ),
                )
            args = (*inputs, pending, positions, history, active, *self._gather_constants)
            with _launch_device_context(device, *inputs, pending, positions, history, active):
                launch_triton(self._gather.kernel, self._gather.compiled, args, self._gather.grid,
                              **self._gather.options)
            return pending, positions, history, active
        if any(value is not None for value in (row_slot_ids, row_generations, live_rows)):
            raise ValueError("runtime row operands require functional token state")
        with _launch_device_context(device, *self._gather_args[:12]):
            self._gather()

    def consume(self, token_ids=None, cu_seqlens=None, *, row_slot_ids=None,
                row_generations=None, live_rows=None) -> None:
        if not self._prepared:
            raise RuntimeError("token state prepare() must complete before capture")
        device = self.state.generation.device
        if self._consume_args is None:
            from ignition.preparation.triton import launch_triton

            if token_ids is None or cu_seqlens is None:
                raise ValueError("functional token consumption requires tokens and packed row boundaries")
            _check_operand(token_ids, (self._token_capacity,), torch.int64, device, "token_ids")
            _check_operand(cu_seqlens, (self._rows + 1,), torch.int32, device, "cu_seqlens")
            token_ids = _resolve_neg_if_tracing(token_ids)
            cu_seqlens = _resolve_neg_if_tracing(cu_seqlens)
            inputs = self._runtime_rows(self._consume_inputs, row_slot_ids, row_generations, live_rows)
            _check_fake_modes(token_ids, cu_seqlens, *inputs[:9])
            write_pairs = (
                ("state.status", inputs[4]),
                ("state.error_code", inputs[5]),
                ("state.pending_token", inputs[6]),
                ("state.consumed_tokens", inputs[7]),
                ("history", inputs[8]),
            )
            read_pairs = (
                ("token_ids", token_ids),
                ("cu_seqlens", cu_seqlens),
                ("row_slot_ids", inputs[0]),
                ("row_generations", inputs[1]),
                ("live_rows", inputs[2]),
                ("state.generation", inputs[3]),
            )
            if torch.compiler.is_compiling():
                _emit_consume_guard(write_pairs, read_pairs)
            else:
                proxy = get_proxy_mode() is not None
                _check_disjoint(write_pairs, read_pairs, allow_data_ptr=not proxy)
                if proxy:
                    _emit_consume_guard(write_pairs, read_pairs)
            args = (token_ids, cu_seqlens, *inputs)
            with _launch_device_context(device, token_ids, cu_seqlens, *inputs[:9]):
                launch_triton(self._consume.kernel, self._consume.compiled, args, self._consume.grid,
                              **self._consume.options)
            return
        if any(value is not None for value in (token_ids, cu_seqlens, row_slot_ids, row_generations, live_rows)):
            raise ValueError("runtime token operands require functional token state")
        with _launch_device_context(device, *self._consume_args[:11]):
            self._consume()
