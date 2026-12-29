# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Combine context-parallel attention across hosts by log-sum-exp, over a RoCE all-gather.

Under decode context parallelism every rank attends all heads over its share of the
context and keeps its own head shard of the combined result. Ranks on one host
exchange shards through b12x's PCIe reduce-scatter. Ranks on separate hosts pack, per
row, the partial outputs and natural-log LSEs of every other rank's head shard, in
rank order without their own, and all-gather the packs. Each rank then merges its own
shard from its local partial and the block each peer packed for it.

A pack row holds (W - 1) * H/W * D BF16 partial values, then (W - 1) * H/W FP32 LSEs
stored as BF16 pairs.
"""

import contextlib
import itertools as _itertools
import weakref as _weakref

import torch
import triton
import triton.language as tl
from torch._guards import detect_fake_mode
from torch._subclasses.fake_tensor import is_fake
from torch._subclasses.functional_tensor import FunctionalTensor
from torch.fx.experimental.proxy_tensor import get_proxy_mode


def pack_width(world, heads, head_dim):
    """BF16 elements in one row's pack of `heads` total heads."""
    if (not all(type(n) is int and n > 0 for n in (world, heads, head_dim))
            or world < 2 or heads % world or head_dim % 2):
        raise ValueError("head packs require at least two equal positive head shards and a positive even head_dim")
    return (world - 1) * (heads // world) * (head_dim + 2)


@triton.jit
def _pack(Partial, Lse, Send, Rank, partial_row_stride: tl.int64, partial_head_stride: tl.int64,
          lse_row_stride: tl.int64, send_stride: tl.int64, WORLD: tl.constexpr, LOCAL: tl.constexpr,
          DIM: tl.constexpr, BLOCK_DIM: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    block = tl.program_id(1).to(tl.int64)
    head = tl.program_id(2).to(tl.int64)
    rank = tl.load(Rank).to(tl.int64)
    # Blocks follow rank order and skip this rank's own shard.
    target = block + (block >= rank).to(tl.int64)
    source = target * LOCAL + head
    slot = block * LOCAL + head
    columns = tl.arange(0, BLOCK_DIM).to(tl.int64)
    col_mask = columns < DIM
    values = tl.load(Partial + row * partial_row_stride + source * partial_head_stride + columns,
                     mask=col_mask, other=0.0, eviction_policy="evict_first")
    tl.store(Send + row * send_stride + slot * DIM + columns, values, mask=col_mask)
    # One mutable operand owns both regions, including the aligned FP32 tail.
    values_elems = tl.full((), (WORLD - 1) * LOCAL * DIM, tl.int64)
    lse_base = (Send + row * send_stride + values_elems).to(tl.pointer_type(tl.float32))
    lse = tl.load(Lse + row * lse_row_stride + source)
    tl.store(lse_base + slot, lse)


@triton.jit
def _merge(Received, Partial, Lse, Output, Rank, received_stride: tl.int64, pack_stride: tl.int64,
           partial_row_stride: tl.int64, partial_head_stride: tl.int64, lse_row_stride: tl.int64,
           output_row_stride: tl.int64, output_head_stride: tl.int64, WORLD: tl.constexpr,
           LOCAL: tl.constexpr, DIM: tl.constexpr, BLOCK_DIM: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    head = tl.program_id(1).to(tl.int64)
    rank = tl.load(Rank).to(tl.int64)
    columns = tl.arange(0, BLOCK_DIM).to(tl.int64)
    col_mask = columns < DIM
    own = rank * LOCAL + head
    own_lse = tl.load(Lse + row * lse_row_stride + own)
    largest = own_lse
    values_elems = tl.full((), (WORLD - 1) * LOCAL * DIM, tl.int64)
    peers = ()
    for source in tl.static_range(WORLD):
        source_i64 = tl.full((), source, tl.int64)
        peer = source_i64 != rank
        block = rank - (rank > source_i64).to(tl.int64)
        slot = block * LOCAL + head
        peer_base = Received + row * received_stride + source_i64 * pack_stride
        peer_lse_base = (peer_base + values_elems).to(tl.pointer_type(tl.float32))
        lse = tl.load(peer_lse_base + slot, mask=peer, other=-float("inf"))
        largest = tl.maximum(largest, lse)
        peers += ((peer, lse, peer_base + slot * DIM),)
    # A head no rank attended anything for combines to zero.
    base = tl.where(largest > -float("inf"), largest, 0.0)
    weight = tl.exp(own_lse - base)
    total = weight
    values = tl.load(Partial + row * partial_row_stride + own * partial_head_stride + columns,
                     mask=col_mask, other=0.0, eviction_policy="evict_first")
    combined = tl.where(weight > 0, weight * values.to(tl.float32), 0.0)
    for source in tl.static_range(WORLD):
        peer, lse, peer_values = peers[source]
        weight = tl.exp(lse - base)
        values = tl.load(peer_values + columns, mask=peer & col_mask, other=0.0, eviction_policy="evict_first")
        total += weight
        combined += tl.where(weight > 0, weight * values.to(tl.float32), 0.0)
    # The largest finite contributor has weight one. Empty heads have zero numerator and denominator.
    result = combined / tl.maximum(total, 1.0, propagate_nan=tl.PropagateNan.ALL)
    tl.store(Output + row * output_row_stride + head * output_head_stride + columns,
             result.to(Output.dtype.element_ty), mask=col_mask)


def _unwrap_tensor(value):
    while isinstance(value, torch.Tensor):
        if isinstance(value, FunctionalTensor):
            value = value.elem
        elif torch._is_functional_tensor(value):
            torch._sync(value)
            value = torch._from_functional_tensor(value)
        elif torch._C._functorch.is_functorch_wrapped_tensor(value):
            value = torch._C._functorch.get_unwrapped(value)
        else:
            return value
    return value


def _launch_device_context(device, *tensors):
    if torch.compiler.is_dynamo_compiling():
        return torch.cuda.device(device)
    unwrapped = tuple(_unwrap_tensor(t) for t in tensors if isinstance(t, torch.Tensor))
    if (device.type != "cuda" or detect_fake_mode(unwrapped) is not None
            or any(is_fake(t) for t in unwrapped) or not torch.cuda.is_available()):
        return contextlib.nullcontext()
    return torch.cuda.device(device)


def _launch(kernel, grid, args, **meta):
    with _launch_device_context(args[0].device, *args):
        if torch.compiler.is_compiling() or get_proxy_mode() is not None or is_fake(_unwrap_tensor(args[0])):
            torch.library.wrap_triton(kernel)[grid](*args, **meta)
        else:
            kernel[grid](*args, **meta)


def _validate_inputs(partial, lse, rank, world):
    if (not isinstance(partial, torch.Tensor) or partial.layout != torch.strided or partial.ndim != 3
            or partial.dtype != torch.bfloat16 or not partial.is_cuda or partial.stride(2) != 1):
        raise ValueError("partial must be a BF16 CUDA tensor [rows, heads, dim] with unit inner stride")
    rows, heads, dim = partial.shape
    width = pack_width(world, heads, dim)
    row_stride, head_stride = partial.stride()[:2]
    if (row_stride < 0 or head_stride < 0 or (rows and head_stride < dim)
            or (rows > 1 and row_stride < (heads - 1) * head_stride + dim
                and (row_stride < dim or head_stride < (rows - 1) * row_stride + dim))):
        raise ValueError("partial requires disjoint rows and heads")
    if (not isinstance(lse, torch.Tensor) or lse.layout != torch.strided or lse.device != partial.device
            or lse.dtype != torch.float32 or lse.shape != (rows, heads) or lse.stride(1) != 1 or lse.stride(0) < 0):
        raise ValueError("lse must be FP32 [rows, heads] with unit inner stride on the partial device")
    if (not isinstance(rank, torch.Tensor) or rank.layout != torch.strided or rank.device != partial.device
            or rank.numel() != 1 or rank.dtype not in (torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8)):
        raise ValueError("rank must be a single integer on the partial device")
    return rows, heads // world, dim, width


def _validate_buffer(name, tensor, device, rows, width, *, writable):
    if (not isinstance(tensor, torch.Tensor) or tensor.layout != torch.strided or tensor.device != device
            or tensor.dtype != torch.bfloat16 or tensor.ndim != 2 or tensor.shape[0] < rows or tensor.shape[1] < width
            or tensor.stride(1) != 1 or tensor.stride(0) < 0
            or (rows > 1 and (tensor.stride(0) % 2 or (writable and tensor.stride(0) < width)))):
        raise ValueError(f"{name} requires BF16 rows of at least {width} contiguous elements with aligned row strides")


def _validate_output(output, device, rows, local, dim):
    if (not isinstance(output, torch.Tensor) or output.layout != torch.strided or output.device != device
            or output.dtype != torch.bfloat16 or output.shape != (rows, local, dim) or output.stride(2) != 1):
        raise ValueError("output requires disjoint BF16 rows and heads with unit inner stride on the partial device")
    row_stride, head_stride = output.stride()[:2]
    if (row_stride < 0 or head_stride < 0 or (rows and local > 1 and head_stride < dim)
            or (rows > 1 and row_stride < (local - 1) * head_stride + dim
                and (row_stride < dim or (local > 1 and head_stride < (rows - 1) * row_stride + dim)))):
        raise ValueError("output requires disjoint BF16 rows and heads with unit inner stride on the partial device")


def _byte_span(tensor):
    tensor = _unwrap_tensor(tensor)
    size = tensor.element_size()
    if is_fake(tensor) or tensor.is_meta:
        storage = tensor.untyped_storage()._cdata
        start = tensor.storage_offset() * size
    else:
        storage = None
        start = tensor.data_ptr()
    last = sum((n - 1) * stride for n, stride in zip(tensor.shape, tensor.stride()))
    return storage, start, start + (last + 1) * size


def _check_disjoint(destination, *inputs):
    if not destination.numel():
        return
    storage, start, end = _byte_span(destination)
    for tensor in inputs:
        if tensor.numel():
            other, lo, hi = _byte_span(tensor)
            if storage == other and start < hi and lo < end:
                raise ValueError("head exchange destination overlaps another operand")


def _validate_storage(destination: torch.Tensor, partial: torch.Tensor, lse: torch.Tensor,
                      rank: torch.Tensor, received: torch.Tensor | None) -> None:
    buffer = _unwrap_tensor(destination if received is None else received)
    if buffer.storage_offset() % 2 or (not is_fake(buffer) and not buffer.is_meta and buffer.data_ptr() % 4):
        raise ValueError("head pack FP32 tails require 4-byte alignment")
    if received is None:
        _check_disjoint(destination, partial, lse, rank)
    else:
        _check_disjoint(destination, partial, lse, rank, received)


# Addresses can change on graph reuse. Keep the check without declaring a second mutation of the destination.
_guard_storage = torch.library.custom_op("flare::head_exchange_guard_storage", _validate_storage, mutates_args=())
_guard_storage.register_fake(_validate_storage)
_guard_storage.register_effect(torch.library.EffectType.ORDERED)


def _check_storage(destination, partial, lse, rank, received):
    if torch.compiler.is_compiling() or get_proxy_mode() is not None:
        _guard_storage(destination, partial, lse, rank, received)
    else:
        _validate_storage(destination, partial, lse, rank, received)


def pack(partial, lse, send, rank, world):
    """Write every other rank's head shard of `partial` [rows, H, D] and `lse` [rows, H] into `send` [rows, width].

    `rank` is this rank as a one-element device tensor, so compiled forwards serve every rank.
    """
    rows, local, dim, width = _validate_inputs(partial, lse, rank, world)
    _validate_buffer("send", send, partial.device, rows, width, writable=True)
    _check_storage(send, partial, lse, rank, None)
    if rows == 0:
        return
    _launch(_pack, (rows, world - 1, local),
            (partial, lse, send, rank, partial.stride(0), partial.stride(1), lse.stride(0), send.stride(0)),
            WORLD=world, LOCAL=local, DIM=dim, BLOCK_DIM=triton.next_power_of_2(dim), num_warps=4)


def merge(received, partial, lse, output, rank, world):
    """Combine this rank's head shard into `output` [rows, H/W, D] from its own partial and the gathered packs."""
    rows, local, dim, width = _validate_inputs(partial, lse, rank, world)
    _validate_buffer("received", received, partial.device, rows, world * width, writable=False)
    _validate_output(output, partial.device, rows, local, dim)
    _check_storage(output, partial, lse, rank, received)
    if rows == 0:
        return
    _launch(_merge, (rows, local),
            (received, partial, lse, output, rank, received.stride(0), width, partial.stride(0), partial.stride(1),
             lse.stride(0), output.stride(0), output.stride(1)),
            WORLD=world, LOCAL=local, DIM=dim, BLOCK_DIM=triton.next_power_of_2(dim), num_warps=4)


def create_head_exchange(
    group,
    device,
    *,
    max_rows,
    heads,
    head_dim,
    query_head_dim=None,
    ipc=None,
    threads=None,
    block_limit=None,
):
    """Allocate b12x staging for all-gathering head shards and LSE-combining partial attention.

    Queries may be wider than the combined values: latent attention gathers absorbed queries of
    `query_head_dim` and combines `head_dim` outputs.
    """
    import torch.distributed as dist
    from b12x.comm.pcie import DcpAllToAll

    world_size = dist.get_world_size(group)
    query_head_dim = head_dim if query_head_dim is None else query_head_dim
    pack_width(world_size, heads, head_dim)
    if (type(max_rows) is not int or max_rows <= 0 or type(query_head_dim) is not int
            or query_head_dim <= 0 or head_dim % 8 or query_head_dim % 8):
        raise ValueError("head exchanges require positive capacity and positive head widths divisible by eight")
    return DcpAllToAll.from_exchange_group(
        exchange_group=group,
        device=device,
        max_batch_size=max_rows,
        total_heads=heads,
        head_dim=head_dim,
        query_head_dim=query_head_dim,
        stream_affine=False,
        ipc=ipc,
        threads=threads,
        block_limit=block_limit,
    )


_OWNERS = _weakref.WeakValueDictionary()
_HANDLES = _itertools.count(1)


@torch.library.custom_op("flare::pcie_lse_reduce_scatter", mutates_args=("output",))
def _lse_reduce_scatter(partial: torch.Tensor, lse: torch.Tensor, output: torch.Tensor, handle: int) -> None:
    owner = _OWNERS[handle]
    owner.runtime.lse_reduce_scatter(
        partial,
        lse,
        out=output,
        plan=owner.plan,
        is_lse_base_on_e=owner.is_lse_base_on_e,
    )


@_lse_reduce_scatter.register_fake
def _fake_lse_reduce_scatter(partial, lse, output, handle):
    pass


class PreparedLseReduceScatter:
    """Combine every rank's partial attention by natural-log LSE and keep this rank's heads.

    Partial outputs are [rows, heads, dim] over all heads with FP32 [rows, heads] LSE;
    the output holds this rank's contiguous head shard. Operations sharing the
    channel must execute serially on every rank. Over RoCEnante, ranks all-gather
    the shards each peer keeps through `staging` (send [rows, width] and received
    [rows, W * width] BF16, from head_exchange.pack_width) and merge locally;
    `rank` is this rank as a one-element device tensor.
    """

    def __init__(self, partial, lse, output, *, runtime, session, coordinator, name, staging=None, rank=None,
                 threads=None, block_limit=None, is_lse_base_on_e: bool = True):
        import torch.distributed as dist
        from b12x.comm import pcie
        from b12x.preparation import CollectiveRequirement, PreparedCall
        from hyperflare_recipes.components.collectives import PreparedAllGather, _roce
        from ignition.preparation.tuning import declare

        self.is_lse_base_on_e = bool(is_lse_base_on_e)
        self.roce = _roce(runtime)
        if self.roce:
            if not self.is_lse_base_on_e:
                raise ValueError("RoCE head combination requires natural-log LSE (is_lse_base_on_e=True)")
            world = runtime.world_size
            rows, local, dim, width = _validate_inputs(partial, lse, rank, world)
            if not rows or not isinstance(staging, (tuple, list)) or len(staging) != 2:
                raise ValueError("RoCE head combination requires positive rows and send and receive staging")
            send, received = staging
            _validate_buffer("send", send, partial.device, rows, width, writable=True)
            _validate_buffer("received", received, partial.device, rows, world * width, writable=True)
            _validate_output(output, partial.device, rows, local, dim)
            if send.shape[1] != width or received.shape[1] != world * width:
                raise ValueError("RoCE staging must hold exactly one send pack and one received pack per rank")
            self.send, self.received = send[:rows], received[:rows]
            _validate_storage(self.send, partial, lse, rank, None)
            _validate_storage(output, partial, lse, rank, self.received)
            _check_disjoint(self.received, partial, lse, rank, self.send)
            _check_disjoint(output, self.send)
            self.output, self.rank, self.world = output, rank, world
            self.prepared_geometry = (rows, local * world, dim)
            self.gather = PreparedAllGather(self.send, self.received, runtime=runtime, session=session,
                                            coordinator=coordinator, name=f"{name}.gather")
            return
        # Partials and outputs have the channel's value width, which a latent query may exceed.
        if (not all(isinstance(t, torch.Tensor) for t in (partial, lse, output)) or partial.ndim != 3
                or partial.device != lse.device or partial.device != output.device):
            raise ValueError("PCIe head combination requires partial, lse and output on the same device")
        rows = partial.shape[0]
        if (partial.shape != (rows, runtime.total_heads, runtime.head_dim) or partial.dtype != torch.bfloat16
                or lse.shape != (rows, runtime.total_heads) or lse.dtype != torch.float32
                or output.shape != (rows, runtime.heads_per_rank, runtime.head_dim)
                or output.dtype != torch.bfloat16 or not 0 < rows <= runtime.max_batch_size):
            raise ValueError("LSE reduce-scatter requires BF16 partials, FP32 LSE and a head shard of its channel")
        self.runtime, self.output = runtime, output
        call = {
            "partial_output": partial,
            "partial_lse": lse,
            "out": output,
            "is_lse_base_on_e": self.is_lse_base_on_e,
        }
        geometry = {key: value for key, value in (("threads", threads), ("block_limit", block_limit))
                    if value is not None}
        query = pcie.query_from_runtime(runtime, surface="DcpAllToAll.lse_reduce_scatter", call={**call, **geometry})
        self.plan = pcie.plan(query, runtime=runtime)
        if session is not None:
            ranks = tuple(dist.get_process_group_ranks(runtime.exchange_group))
            declare(session, (self.plan.request(name=name,
                prepare_call=lambda state: PreparedCall(run=lambda: state.run(**call), output=output,
                                                        owners=(runtime, partial, lse, output)),
                collective=CollectiveRequirement(key=name, ranks=ranks)),), coordinator=coordinator)
        self.handle = next(_HANDLES)
        _OWNERS[self.handle] = self

    def functional(self, *, session):
        if self.output is not None:
            self.output_layout = tuple(self.output.shape), tuple(self.output.stride()), self.output.dtype
            self.output = None
            if self.roce:
                self.send_layout = tuple(self.send.shape), tuple(self.send.stride()), self.send.dtype
                self.send = self.received = None
                self.gather.functional(session=session)
        return self

    def __call__(self, partial, lse):
        if self.roce:
            rows, local, dim, _ = _validate_inputs(partial, lse, self.rank, self.world)
            if (rows, local * self.world, dim) != self.prepared_geometry:
                raise ValueError("RoCE head combination inputs must match the prepared geometry")
            if self.send is not None:
                _check_storage(self.send, partial, lse, self.rank, None)
            if self.received is not None:
                _check_storage(self.received, partial, lse, self.rank, None)
            if self.output is not None and self.received is not None:
                _check_storage(self.output, partial, lse, self.rank, self.received)
            output = self.output
            if output is None:
                output = torch.empty_strided(
                    self.output_layout[0], self.output_layout[1],
                    dtype=self.output_layout[2], device=partial.device,
                )
            send = self.send
            if send is None:
                send = torch.empty_strided(
                    self.send_layout[0], self.send_layout[1],
                    dtype=self.send_layout[2], device=partial.device,
                )
            pack(partial, lse, send, self.rank, self.world)
            received = self.gather(send)
            merge(received, partial, lse, output, self.rank, self.world)
            return output
        output = self.output
        if output is None:
            output = torch.empty_strided(self.output_layout[0], self.output_layout[1], dtype=self.output_layout[2], device=partial.device)
        _lse_reduce_scatter(partial, lse, output, self.handle)
        return output
