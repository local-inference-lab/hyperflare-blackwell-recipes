# SPDX-License-Identifier: Apache-2.0

"""Gather BF16 column partitions together with bit-preserved FP32 columns."""

import contextlib
from dataclasses import dataclass

import torch
from torch._guards import detect_fake_mode
from torch._subclasses.fake_tensor import FakeTensor
from torch._subclasses.functional_tensor import FunctionalTensor
from torch.fx.experimental.proxy_tensor import get_proxy_mode
import triton
import triton.language as tl

from hyperflare_recipes.components.collectives import (
    ConcurrentAllGather,
    ConcurrentGatherShards,
    PreparedAllGather,
    PreparedGatherShards,
    _island_row_shard,
)

_MAX_PACK_BLOCK = 512
_UNPACK_BLOCK_R = 4
_MAX_UNPACK_BLOCK_C = 256
_MAX_GRID_X = (1 << 31) - 1
_MAX_GRID_YZ = 65535


def _is_dma_runtime(runtime):
    if runtime is None:
        return False
    from b12x.comm import pcie

    return isinstance(runtime, pcie.DmaAllReduce)


def _is_island_gather_runtime(runtime):
    return runtime is not None and _island_row_shard(runtime)


@triton.jit
def _pack_column_pair_kernel(
    First, Second, Send,
    first_stride, second_stride, send_stride,
    FIRST_W: tl.constexpr, SECOND_BF16_W: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    col_base = tl.program_id(1).to(tl.int64) * BLOCK
    cols = col_base + tl.arange(0, BLOCK).to(tl.int64)
    first_row = row * first_stride
    second_row = row * second_stride
    send_row = row * send_stride
    m_first = cols < FIRST_W
    v_first = tl.load(First + first_row + cols, mask=m_first, other=0)
    tl.store(Send + send_row + cols, v_first, mask=m_first)
    m_second = cols < SECOND_BF16_W
    v_second = tl.load(Second + second_row + cols, mask=m_second, other=0)
    tl.store(Send + send_row + (FIRST_W + cols), v_second, mask=m_second)


@triton.jit
def _unpack_dma_column_pair_kernel(
    Received, OutFirst, OutSecond,
    rec_rank_stride, rec_row_stride,
    out1_row_stride, out2_row_stride,
    ROWS,
    FIRST_W: tl.constexpr, SECOND_BF16_W: tl.constexpr,
    BLOCK_R: tl.constexpr, BLOCK_C: tl.constexpr,
):
    row_tile = tl.program_id(0).to(tl.int64)
    rank = tl.program_id(1).to(tl.int64)
    col_base = tl.program_id(2).to(tl.int64) * BLOCK_C
    rows = row_tile * BLOCK_R + tl.arange(0, BLOCK_R).to(tl.int64)
    cols = col_base + tl.arange(0, BLOCK_C).to(tl.int64)
    m_row = rows < ROWS
    rec_base = Received + rank * rec_rank_stride + rows[:, None] * rec_row_stride
    m1 = m_row[:, None] & (cols[None, :] < FIRST_W)
    v1 = tl.load(rec_base + cols[None, :], mask=m1, other=0)
    tl.store(
        OutFirst + rows[:, None] * out1_row_stride + (rank * FIRST_W + cols[None, :]),
        v1,
        mask=m1,
    )
    m2 = m_row[:, None] & (cols[None, :] < SECOND_BF16_W)
    v2 = tl.load(rec_base + (FIRST_W + cols[None, :]), mask=m2, other=0)
    tl.store(
        OutSecond + rows[:, None] * out2_row_stride + (rank * SECOND_BF16_W + cols[None, :]),
        v2,
        mask=m2,
    )


def _unwrap_tensor(value):
    inner = value
    while isinstance(inner, FunctionalTensor):
        inner = inner.from_functional()
    return inner


def _is_contiguous_dense(value):
    return value.is_contiguous() and (value.ndim == 0 or value.stride(-1) == 1)


def _check_tensor_types(*values):
    for value in values:
        if not isinstance(value, torch.Tensor):
            raise TypeError("paired column gathering requires tensor operands")
        if value.layout != torch.strided or value.is_nested:
            raise ValueError("paired column gathering requires strided non-nested tensors")
    if not torch.compiler.is_compiling():
        unwrapped = tuple(_unwrap_tensor(value) for value in values)
        if any(inner.is_neg() for inner in unwrapped):
            raise ValueError("paired column gathering does not support lazy-negated tensor views")
        if get_proxy_mode() is None:
            modes = {inner.fake_mode if isinstance(inner, FakeTensor) else None for inner in unwrapped}
            if len(modes) != 1:
                raise ValueError("paired column operands must share one real or fake tensor mode")


def _launch_device_context(*values):
    if not values[0].is_cuda:
        return contextlib.nullcontext()
    if torch.compiler.is_dynamo_compiling():
        return torch.cuda.device(values[0].device)
    unwrapped = tuple(_unwrap_tensor(value) for value in values)
    if detect_fake_mode(unwrapped) is None and not any(isinstance(value, FakeTensor) for value in unwrapped):
        return torch.cuda.device(values[0].device)
    return contextlib.nullcontext()


def _fake_mode_context(*values):
    if torch.compiler.is_compiling() or get_proxy_mode() is not None:
        return contextlib.nullcontext()
    for value in values:
        inner = _unwrap_tensor(value)
        if isinstance(inner, FakeTensor):
            return inner.fake_mode
    return contextlib.nullcontext()


def _alloc_empty(prototype, shape, *, dtype, device):
    if not torch.compiler.is_compiling() and get_proxy_mode() is None:
        inner = _unwrap_tensor(prototype)
        if isinstance(inner, FakeTensor):
            return prototype.new_empty(shape, dtype=dtype)
    return torch.empty(shape, dtype=dtype, device=device)


def _alloc_zeros(prototype, shape, *, dtype, device):
    if not torch.compiler.is_compiling() and get_proxy_mode() is None:
        inner = _unwrap_tensor(prototype)
        if isinstance(inner, FakeTensor):
            return prototype.new_zeros(shape, dtype=dtype)
    return torch.zeros(shape, dtype=dtype, device=device)


def _tensor_byte_span(value, *, allow_data_ptr=True):
    inner = _unwrap_tensor(value)
    elem_size = inner.element_size()
    shape = inner.shape
    strides = inner.stride()
    if any(stride < 0 for stride in strides):
        raise ValueError("paired column gathering requires non-negative tensor strides")
    if inner.numel() == 0:
        span_bytes = 0
    else:
        max_elem = sum((size - 1) * stride for size, stride in zip(shape, strides) if size > 1)
        span_bytes = (max_elem + 1) * elem_size
    offset = inner.storage_offset() * elem_size
    storage_span = (inner.untyped_storage()._cdata, offset, offset + span_bytes)
    addr_span = None
    if allow_data_ptr and not inner.is_meta and not isinstance(inner, FakeTensor):
        start = inner.data_ptr()
        if start % elem_size != 0:
            raise ValueError("paired columns require naturally aligned storage")
        addr_span = (inner.device, start, start + span_bytes)
    return storage_span, addr_span


def _spans_overlap(first_span, second_span):
    (s0, lo0, hi0), a0 = first_span
    (s1, lo1, hi1), a1 = second_span
    if s0 == s1 and max(lo0, lo1) < min(hi0, hi1):
        return True
    if a0 is not None and a1 is not None and a0[0] == a1[0] and max(a0[1], a1[1]) < min(a0[2], a1[2]):
        return True
    return False


def _validate_storage(first, second, *, allow_data_ptr=True, **destinations):
    # Storage identity and byte offsets also describe aliases during metadata-only tracing,
    # while concrete tensors also compare physical address spans and natural alignment.
    fields = (("first", first), ("second", second), *destinations.items())
    unwrapped = tuple(_unwrap_tensor(value) for _, value in fields)
    if any(inner.is_neg() for inner in unwrapped):
        raise ValueError("paired column gathering does not support lazy-negated tensor views")
    ranges = [(name, _tensor_byte_span(value, allow_data_ptr=allow_data_ptr)) for name, value in fields]
    for index, (name, span) in enumerate(ranges):
        for other, other_span in ranges[max(index + 1, 2):]:
            if _spans_overlap(span, other_span):
                raise ValueError(f"paired-column live storage overlaps: {name} and {other}")


@torch.library.custom_op(
    "flare::column_pair_gather_guard_storage",
    mutates_args=("anchor",),
)
def _guard_storage(
    anchor: torch.Tensor,
    other_writes: list[torch.Tensor],
    reads: list[torch.Tensor],
    write_names: str,
) -> None:
    first, second = reads[0], reads[1]
    all_tensors = (first, second, anchor, *other_writes)
    if any(not _is_contiguous_dense(value) for value in all_tensors):
        raise ValueError("paired columns require contiguous storage on one device")
    names = write_names.split(",") if write_names else []
    destinations = {"output_first": anchor}
    for index, tensor in enumerate(other_writes):
        name = names[index] if index < len(names) else f"scratch_{index}"
        destinations[name] = tensor
    _validate_storage(first, second, allow_data_ptr=True, **destinations)


@_guard_storage.register_fake
def _guard_storage_fake(
    anchor: torch.Tensor,
    other_writes: list[torch.Tensor],
    reads: list[torch.Tensor],
    write_names: str,
) -> None:
    return None


def _check_grid_limits(rows, world, first_width, second_width):
    if rows > _MAX_GRID_X:
        raise ValueError("paired column row count exceeds CUDA gridDim.x limit")
    if world > _MAX_GRID_YZ:
        raise ValueError("paired column world size exceeds CUDA gridDim.y limit")
    max_w = max(first_width, 2 * second_width)
    pack_block = min(triton.next_power_of_2(max_w), _MAX_PACK_BLOCK)
    unpack_block_c = min(triton.next_power_of_2(max_w), _MAX_UNPACK_BLOCK_C)
    if triton.cdiv(max_w, pack_block) > _MAX_GRID_YZ or triton.cdiv(max_w, unpack_block_c) > _MAX_GRID_YZ:
        raise ValueError("paired column width exceeds CUDA column tile grid limit")


def _pack_columns(first, second, send, first_width):
    _check_tensor_types(first, second, send)
    if first.ndim != 2 or second.ndim != 2 or send.ndim != 2:
        raise ValueError("paired column packing requires 2D tensors")
    if first.dtype != torch.bfloat16 or send.dtype != torch.bfloat16:
        raise TypeError("first and send paired columns require BF16 storage")
    if second.dtype != torch.float32:
        raise TypeError("second paired columns require FP32 storage")
    rows, second_width = first.shape[0], second.shape[1]
    second_bf16_w = 2 * second_width
    if (
        type(first_width) is not int
        or first_width <= 0
        or first.shape[1] != first_width
        or second.shape[0] != rows
        or rows <= 0
        or second_width <= 0
        or send.shape != (rows, first_width + second_bf16_w)
    ):
        raise ValueError("paired column packing shapes are inconsistent")
    if any(value.device != first.device or not _is_contiguous_dense(value) for value in (first, second, send)):
        raise ValueError("paired column packing requires contiguous storage on one device")
    max_w = max(first_width, second_bf16_w)
    block = min(triton.next_power_of_2(max_w), _MAX_PACK_BLOCK)
    col_tiles = triton.cdiv(max_w, block)
    if rows > _MAX_GRID_X or col_tiles > _MAX_GRID_YZ:
        raise ValueError("paired column packing grid exceeds CUDA limits")
    if first.is_cuda:
        second_bf16 = second.view(torch.bfloat16)
        with _launch_device_context(first, second, send):
            torch.library.wrap_triton(_pack_column_pair_kernel)[(rows, col_tiles)](
                first, second_bf16, send,
                first.stride(0), second_bf16.stride(0), send.stride(0),
                first_width, second_bf16_w, block,
                num_warps=4,
            )
        return
    send.narrow(1, 0, first_width).copy_(first)
    send.narrow(1, first_width, second_bf16_w).copy_(second.view(torch.bfloat16))


def _unpack_dma_columns(received, out_first, out_second, world, first_width, second_width):
    _check_tensor_types(received, out_first, out_second)
    if (
        type(world) is not int
        or world < 2
        or type(first_width) is not int
        or first_width <= 0
        or type(second_width) is not int
        or second_width <= 0
    ):
        raise ValueError("paired column unpacking requires valid world and column widths")
    if received.ndim != 3 or out_first.ndim != 2 or out_second.ndim != 2:
        raise ValueError("paired column unpacking requires 3D received and 2D output tensors")
    if received.dtype != torch.bfloat16 or out_first.dtype != torch.bfloat16:
        raise TypeError("received and first output paired columns require BF16 storage")
    if out_second.dtype != torch.float32:
        raise TypeError("second output paired columns require FP32 storage")
    count = out_first.shape[0]
    second_bf16_w = 2 * second_width
    if (
        count <= 0
        or received.shape != (world, count, first_width + second_bf16_w)
        or out_first.shape != (count, world * first_width)
        or out_second.shape != (count, world * second_width)
    ):
        raise ValueError("paired column unpacking shapes are inconsistent")
    if any(
        value.device != received.device or not _is_contiguous_dense(value)
        for value in (received, out_first, out_second)
    ):
        raise ValueError("paired column unpacking requires contiguous storage on one device")
    max_w = max(first_width, second_bf16_w)
    block_r = _UNPACK_BLOCK_R
    block_c = min(triton.next_power_of_2(max_w), _MAX_UNPACK_BLOCK_C)
    row_tiles = triton.cdiv(count, block_r)
    col_tiles = triton.cdiv(max_w, block_c)
    if row_tiles > _MAX_GRID_X or world > _MAX_GRID_YZ or col_tiles > _MAX_GRID_YZ:
        raise ValueError("paired column unpacking grid exceeds CUDA limits")
    if received.is_cuda:
        out_second_bf16 = out_second.view(torch.bfloat16)
        grid = (row_tiles, world, col_tiles)
        with _launch_device_context(received, out_first, out_second):
            torch.library.wrap_triton(_unpack_dma_column_pair_kernel)[grid](
                received, out_first, out_second_bf16,
                received.stride(0), received.stride(1),
                out_first.stride(0), out_second_bf16.stride(0),
                count, first_width, second_bf16_w, block_r, block_c,
                num_warps=4,
            )
        return
    rec = received.transpose(0, 1)
    out_first.view(count, world, first_width).copy_(rec.narrow(2, 0, first_width))
    out_second.view(count, world, second_width).view(torch.bfloat16).copy_(
        rec.narrow(2, first_width, second_bf16_w)
    )


@dataclass(frozen=True)
class PendingColumnPairGather:
    chunks: tuple
    owner: object = None

    @property
    def output(self):
        return self.chunks[-1][2].output


def validate_columns(first, second, output_first, output_second, *, world, columns, max_rows):
    if (
        type(world) is not int
        or world < 2
        or type(max_rows) is not int
        or max_rows <= 0
        or type(columns) is not int
        or columns <= 0
    ):
        raise ValueError("paired column gathering requires multiple ranks and positive row capacity")
    _check_tensor_types(first, second, output_first, output_second)
    if any(value.ndim != 2 for value in (first, second, output_first, output_second)):
        raise ValueError("paired column gathering requires matrices")
    rows, first_width = first.shape
    second_width = second.shape[1]
    if (
        min(rows, first_width, second_width) <= 0
        or second.shape[0] != rows
        or output_first.shape != (rows, world * first_width)
        or output_second.shape != (rows, world * second_width)
        or columns != first_width + 2 * second_width
        or columns % 8
    ):
        raise ValueError("paired column dimensions differ from their exchange channel")
    _check_grid_limits(rows, world, first_width, second_width)
    if first.dtype != torch.bfloat16 or output_first.dtype != torch.bfloat16:
        raise TypeError("first paired columns require BF16 storage")
    if second.dtype != torch.float32 or output_second.dtype != torch.float32:
        raise TypeError("second paired columns require FP32 storage")
    if any(
        value.device != first.device or not _is_contiguous_dense(value)
        for value in (first, second, output_first, output_second)
    ):
        raise ValueError("paired columns require contiguous storage on one device")
    if torch.compiler.is_compiling():
        _guard_storage(output_first, [output_second], [first, second], "output_second")
        return
    proxy = get_proxy_mode() is not None
    _validate_storage(
        first,
        second,
        allow_data_ptr=not proxy,
        output_first=output_first,
        output_second=output_second,
    )
    if proxy:
        _guard_storage(output_first, [output_second], [first, second], "output_second")


class PreparedColumnPairGather:
    """Pack two column shards into bounded caller-owned send/receive buffers.

    FP32 columns use two BF16 transport lanes without numerical conversion.
    Each chunk is consumed before another overwrites the shared transport buffers.
    Outputs and transport buffers must be disjoint from each other and both inputs.
    """

    def __init__(self, first, second, output_first, output_second, *, runtime,
                 session, coordinator, name, buffers, allocator=None, concurrent=False,
                 transport: str | None = None):
        if runtime is None:
            raise ValueError("paired column gathering requires a collective runtime")
        world = getattr(runtime, "world_size", None)
        if type(world) is not int or world < 2:
            raise ValueError("paired column gathering requires multiple ranks and positive row capacity")
        _check_tensor_types(first, second, output_first, output_second)
        if any(value.ndim != 2 for value in (first, second, output_first, output_second)):
            raise ValueError("paired column gathering requires matrices")
        self.dma = _is_dma_runtime(runtime)
        self.island = _is_island_gather_runtime(runtime)
        self.rank_major = self.dma or self.island
        if self.dma:
            columns = first.shape[1] + 2 * second.shape[1]
            shard_capacity = getattr(runtime, "shard_capacity", None)
            max_rows = (
                shard_capacity // (columns * 2)
                if type(shard_capacity) is int and columns > 0
                else 0
            )
        elif self.island:
            columns = first.shape[1] + 2 * second.shape[1]
            island_rs = getattr(runtime, "island_rs", None)
            max_elements = getattr(island_rs, "max_elements", None)
            max_rows = (
                (max_elements // world) // columns
                if type(max_elements) is int and columns > 0
                else 0
            )
        else:
            heads_per_rank = getattr(runtime, "heads_per_rank", None)
            query_head_dim = getattr(runtime, "query_head_dim", None)
            columns = (
                heads_per_rank * query_head_dim
                if (
                    type(heads_per_rank) is int
                    and type(query_head_dim) is int
                    and heads_per_rank > 0
                    and query_head_dim > 0
                )
                else 0
            )
            max_rows = getattr(runtime, "max_batch_size", None)
        validate_columns(first, second, output_first, output_second, world=world,
                         columns=columns, max_rows=max_rows)
        self.first, self.second = first, second
        self.output_first, self.output_second = output_first, output_second
        self.device = first.device
        self.world, self.columns = world, columns
        self.rows = first.shape[0]
        self.first_width, self.second_width = first.shape[1], second.shape[1]
        chunk_rows = min(self.rows, max_rows)
        self.chunk_rows = chunk_rows
        staged_buffers = {}

        def _check_2d_buffer(value, width, *, min_rows=0):
            if (
                not isinstance(value, torch.Tensor)
                or value.layout != torch.strided
                or value.is_nested
                or value.ndim != 2
                or value.shape[0] < min_rows
                or value.shape[1] != width
                or value.dtype != torch.bfloat16
                or value.device != first.device
                or not _is_contiguous_dense(value)
            ):
                raise ValueError("shared paired-column buffers have incompatible geometry")

        def _check_3d_buffer(value, *, min_rows=0):
            if (
                not isinstance(value, torch.Tensor)
                or value.layout != torch.strided
                or value.is_nested
                or value.ndim != 3
                or value.shape[0] != world
                or value.shape[1] < min_rows
                or value.shape[2] != columns
                or value.dtype != torch.bfloat16
                or value.device != first.device
                or not _is_contiguous_dense(value)
            ):
                raise ValueError("shared paired-column buffers have incompatible geometry")

        def allocate(field, width):
            value = buffers.get(field)
            if value is not None:
                _check_2d_buffer(value, width)
            if value is None or value.shape[0] < chunk_rows:
                shape = (chunk_rows, width)
                value = (
                    _alloc_zeros(first, shape, dtype=torch.bfloat16, device=first.device)
                    if allocator is None
                    else allocator.zeros(shape, torch.bfloat16)
                )
                _check_2d_buffer(value, width, min_rows=chunk_rows)
                staged_buffers[field] = value
            return value if value.shape[0] == chunk_rows else value.narrow(0, 0, chunk_rows)

        with _fake_mode_context(first):
            send_view = allocate("send", columns)
            if self.rank_major:
                value = buffers.get("received_dma")
                if value is not None:
                    _check_3d_buffer(value)
                if value is None or value.shape[1] < chunk_rows:
                    shape = (world, chunk_rows, columns)
                    value = (
                        _alloc_zeros(first, shape, dtype=torch.bfloat16, device=first.device)
                        if allocator is None
                        else allocator.zeros(shape, torch.bfloat16)
                    )
                    _check_3d_buffer(value, min_rows=chunk_rows)
                    staged_buffers["received_dma"] = value
                received_view = value.view(-1).narrow(0, 0, world * chunk_rows * columns).view(
                    world, chunk_rows, columns
                )
            else:
                received_view = allocate("received", world * columns)
            _check_tensor_types(first, second, output_first, output_second, send_view, received_view)
            if torch.compiler.is_compiling():
                _guard_storage(
                    output_first,
                    [output_second, send_view, received_view],
                    [first, second],
                    "output_second,send,received",
                )
            else:
                proxy = get_proxy_mode() is not None
                _validate_storage(
                    first,
                    second,
                    allow_data_ptr=not proxy,
                    output_first=output_first,
                    output_second=output_second,
                    send=send_view,
                    received=received_view,
                )
                if proxy:
                    _guard_storage(
                        output_first,
                        [output_second, send_view, received_view],
                        [first, second],
                        "output_second,send,received",
                    )
            self.send = send_view
            self.received = received_view
            self.bounds = tuple((begin, min(begin + chunk_rows, self.rows))
                                for begin in range(0, self.rows, chunk_rows))
            if self.dma:
                self.parts = tuple(
                    PreparedAllGather(
                        self.send.narrow(0, 0, end - begin),
                        self.received.view(-1).narrow(0, 0, world * (end - begin) * columns).view(
                            world, end - begin, columns
                        ),
                        runtime=runtime, session=session, coordinator=coordinator, name=f"{name}.{index}",
                    )
                    for index, (begin, end) in enumerate(self.bounds)
                )
            elif self.island:
                self.parts = tuple(
                    PreparedGatherShards(
                        self.send.narrow(0, 0, end - begin),
                        self.received.view(-1).narrow(0, 0, world * (end - begin) * columns).view(
                            world * (end - begin), columns
                        ),
                        runtime=runtime, session=session, coordinator=coordinator, name=f"{name}.{index}",
                        concurrent=concurrent, transport=transport,
                    )
                    for index, (begin, end) in enumerate(self.bounds)
                )
            else:
                self.parts = tuple(
                    PreparedAllGather(
                        self.send.narrow(0, 0, end - begin),
                        self.received.narrow(0, 0, end - begin),
                        runtime=runtime, session=session, coordinator=coordinator, name=f"{name}.{index}",
                    )
                    for index, (begin, end) in enumerate(self.bounds)
                )
            buffers.update(staged_buffers)
        self.concurrent = None
        self._send_buffer = None
        self._functional = False

    def _validate_execution_inputs(self, first, second):
        _check_tensor_types(first, second)
        if first.ndim != 2 or second.ndim != 2:
            raise ValueError("paired column gathering requires matrices")
        if first.shape != (self.rows, self.first_width) or second.shape != (self.rows, self.second_width):
            raise ValueError("paired column input shapes do not match prepared geometry")
        if first.dtype != torch.bfloat16:
            raise TypeError("first paired columns require BF16 storage")
        if second.dtype != torch.float32:
            raise TypeError("second paired columns require FP32 storage")
        expected_device = getattr(self, "device", first.device)
        if first.device != expected_device or second.device != expected_device:
            raise ValueError("paired column inputs must reside on the prepared device")
        if not _is_contiguous_dense(first) or not _is_contiguous_dense(second):
            raise ValueError("paired column inputs require contiguous storage")
        if not torch.compiler.is_compiling() and get_proxy_mode() is None:
            _tensor_byte_span(first, allow_data_ptr=True)
            _tensor_byte_span(second, allow_data_ptr=True)

    def enable_concurrent(self, *, workspace, session, parallel_plans, send_buffer=None):
        if self.concurrent is not None:
            raise ValueError("paired gather concurrency was already enabled")
        if getattr(self, "_functional", False) or self.first is None:
            raise ValueError("paired gather concurrency must be enabled before functional()")
        send_slice = None
        if send_buffer is not None:
            if len(self.parts) != 1:
                raise ValueError("shared send_buffer requires a single paired-gather chunk")
            _check_tensor_types(send_buffer)
            if (
                send_buffer.ndim != 2
                or send_buffer.shape[0] < self.chunk_rows
                or send_buffer.shape[1] != self.columns
                or send_buffer.dtype != torch.bfloat16
                or send_buffer.device != self.device
                or not _is_contiguous_dense(send_buffer)
            ):
                raise ValueError("shared paired-column send_buffer has incompatible geometry")
            send_slice = send_buffer if send_buffer.shape[0] == self.chunk_rows else send_buffer.narrow(0, 0, self.chunk_rows)
            if torch.compiler.is_compiling():
                _guard_storage(
                    self.output_first,
                    [self.output_second, self.received, send_slice],
                    [self.first, self.second],
                    "output_second,received,send_buffer",
                )
            else:
                proxy = get_proxy_mode() is not None
                _validate_storage(
                    self.first,
                    self.second,
                    allow_data_ptr=not proxy,
                    output_first=self.output_first,
                    output_second=self.output_second,
                    received=self.received,
                    send_buffer=send_slice,
                )
                if proxy:
                    _guard_storage(
                        self.output_first,
                        [self.output_second, self.received, send_slice],
                        [self.first, self.second],
                        "output_second,received,send_buffer",
                    )
        wrapper = ConcurrentGatherShards if self.island else ConcurrentAllGather
        self.concurrent = tuple(
            wrapper(
                part, workspace=workspace, session=session,
                parallel_plans=parallel_plans, send_buffer=send_slice,
            )
            for part in self.parts
        )
        self._send_buffer = send_slice
        return self

    def functional(self, *, session):
        if getattr(self, "_functional", False):
            return self
        self.rows = self.first.shape[0]
        self.chunk_rows = self.send.shape[0]
        for part in self.parts:
            part.functional(session=session)
        if self.concurrent is not None:
            for item in self.concurrent:
                item.functional(session=session)
        self.first = self.second = self.output_first = self.output_second = self.send = self.received = None
        self._functional = True
        return self

    def start(self, first, second, *, dependencies=(), anchors=()):
        if self.concurrent is None:
            raise ValueError("paired gather concurrency was not enabled")
        if len(self.bounds) > 1 and not getattr(self, "_functional", True):
            raise ValueError("multi-chunk concurrent paired gather requires functional() before start()")
        self._validate_execution_inputs(first, second)
        if not torch.compiler.is_compiling():
            destinations = {}
            send_buffer = getattr(self, "_send_buffer", None)
            if send_buffer is not None:
                destinations["send_buffer"] = send_buffer
            received = getattr(self, "received", None)
            if received is not None:
                destinations["received"] = received
            if destinations:
                _validate_storage(
                    first,
                    second,
                    allow_data_ptr=get_proxy_mode() is None,
                    **destinations,
                )
        with _fake_mode_context(first):
            pending = []
            deps = tuple(dependencies)
            last_index = len(self.bounds) - 1
            for idx, ((begin, end), item) in enumerate(zip(self.bounds, self.concurrent, strict=True)):
                count = end - begin
                send = _alloc_empty(first, (count, self.columns), dtype=torch.bfloat16, device=first.device)
                _pack_columns(first.narrow(0, begin, count), second.narrow(0, begin, count), send, self.first_width)
                chunk_anchors = anchors if idx == last_index else ()
                if self.island:
                    token = item.start(send, dependencies=deps, clone=False, anchors=chunk_anchors)
                else:
                    token = item.start(send, dependencies=deps, anchors=chunk_anchors)
                pending.append((begin, end, token))
                deps = (token.output,)
            return PendingColumnPairGather(tuple(pending), owner=self)

    def finish(self, pending, dependency):
        if self.concurrent is None:
            raise ValueError("paired gather concurrency was not enabled")
        if not isinstance(pending, PendingColumnPairGather):
            raise TypeError("finish requires a PendingColumnPairGather handle")
        if pending.owner is not self:
            raise ValueError("pending paired gather handle belongs to a different operation")
        if len(pending.chunks) != len(self.concurrent) or any(
            not isinstance(entry, tuple) or len(entry) != 3 for entry in pending.chunks
        ):
            raise ValueError("pending paired gather chunks do not match prepared concurrency")
        if tuple((begin, end) for begin, end, _ in pending.chunks) != self.bounds:
            raise ValueError("pending paired gather chunk bounds do not match prepared geometry")
        if any(not isinstance(getattr(token, "output", None), torch.Tensor) for _, _, token in pending.chunks):
            raise ValueError("pending paired gather chunks contain an invalid collective token")
        _check_tensor_types(dependency)
        target_device = getattr(self, "device", dependency.device)
        if dependency.device != target_device:
            raise ValueError("paired gather finish dependency must reside on the prepared device")
        with _fake_mode_context(dependency):
            output_first = _alloc_empty(
                dependency,
                (self.rows, self.world * self.first_width),
                dtype=torch.bfloat16,
                device=target_device,
            )
            output_second = _alloc_empty(
                dependency,
                (self.rows, self.world * self.second_width),
                dtype=torch.float32,
                device=target_device,
            )
            dep = dependency
            for (begin, end, token), item in zip(pending.chunks, self.concurrent, strict=True):
                count = end - begin
                raw = item.finish(token, dep)
                if self.rank_major:
                    _unpack_dma_columns(
                        raw.view(self.world, count, self.columns),
                        output_first.narrow(0, begin, count), output_second.narrow(0, begin, count),
                        self.world, self.first_width, self.second_width,
                    )
                else:
                    received = raw.view(count, self.world, self.columns)
                    output_first.narrow(0, begin, count).view(count, self.world, self.first_width).copy_(
                        received.narrow(2, 0, self.first_width))
                    output_second.narrow(0, begin, count).view(count, self.world, self.second_width).view(
                        torch.bfloat16).copy_(received.narrow(2, self.first_width, 2 * self.second_width))
                dep = raw
            return output_first, output_second

    def __call__(self, first=None, second=None, *, dependencies=()):
        local = self.first is None
        if local:
            if first is None or second is None:
                raise ValueError("functional paired gather requires both column shards")
            self._validate_execution_inputs(first, second)
        else:
            if first is not None or second is not None:
                if first is not self.first or second is not self.second:
                    raise ValueError(
                        "bound paired gather does not accept replacement operands; call functional() first"
                    )
            first, second = self.first, self.second
        with _fake_mode_context(first):
            if local:
                output_first = _alloc_empty(
                    first, (self.rows, self.world * self.first_width), dtype=torch.bfloat16, device=first.device
                )
                output_second = _alloc_empty(
                    second, (self.rows, self.world * self.second_width), dtype=torch.float32, device=second.device
                )
            else:
                output_first, output_second = self.output_first, self.output_second
            deps = tuple(dependencies)
            for (begin, end), gather in zip(self.bounds, self.parts, strict=True):
                count = end - begin
                send = (
                    _alloc_empty(first, (count, self.columns), dtype=torch.bfloat16, device=first.device)
                    if local
                    else self.send.narrow(0, 0, count)
                )
                _pack_columns(first.narrow(0, begin, count), second.narrow(0, begin, count), send, self.first_width)
                raw = gather(send, dependencies=deps) if deps else gather(send)
                deps = (raw,) if deps else ()
                if self.rank_major:
                    _unpack_dma_columns(
                        raw.view(self.world, count, self.columns),
                        output_first.narrow(0, begin, count), output_second.narrow(0, begin, count),
                        self.world, self.first_width, self.second_width,
                    )
                else:
                    received = raw.view(count, self.world, self.columns)
                    output_first.narrow(0, begin, count).view(count, self.world, self.first_width).copy_(
                        received.narrow(2, 0, self.first_width))
                    output_second.narrow(0, begin, count).view(count, self.world, self.second_width).view(
                        torch.bfloat16).copy_(received.narrow(2, self.first_width, 2 * self.second_width))
            return output_first, output_second
