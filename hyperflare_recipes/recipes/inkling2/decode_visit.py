# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""One launch for the index and bias preparation of a decode layer visit.

A decode visit of an Inkling 2 layer prepares three things before the fused
value-norm/writer launch and the paged attention of the same visit:

* the flat cache slot of every token (its ring slot for a sliding loop layer,
  its paged slot for a global layer), and for a sliding loop layer the rotated
  ring page table with the per-request key counts;
* the relative-logit projection of the visit, ``relative @ projection``, a
  ``[tokens * heads, rank] @ [rank, extent]`` BF16 matmul whose rank the recipe
  passes as the visit's geometry;
* the FP32 copy of the row sinks, the BF16 sink columns of the fused projection
  result.

The compiled decode forward lowers those into one matmul launch and two to five
index launches per visit. In the exported core measured for this component, the
`norm_pointwise` post of the critical path holds 203 Inductor nodes: 48 for the
matmul, 48 for the sink copies and 32 for the index arithmetic, every one of
them shorter than its own launch. The visit pays launch latency instead of
arithmetic, and each launch is a separate captured node with its own dependency
gap.

:class:`PreparedDecodeVisit` offers the same tensors in one launch with one
program per role: the projection blocks, the sink copy, and the index
arithmetic of the visit. The kernel computes the same integer arithmetic as the
eager expressions with the same clamps and widths, and the projection uses the
same BF16 tensor-core dot the Inductor template chose (``BLOCK_M=32``,
``BLOCK_N=64``, ``BLOCK_K=16``, FP32 accumulator), so on every geometry the test
compares, each output equals the eager expression (`torch.equal`). The sink
columns are read out of the projection result the visit already holds
(`SINK_OFFSET` of every row) instead of from a slice of it: a slice is a
non-contiguous argument, which makes the Inductor-compiled forward clone it into
a contiguous buffer before this launch. The same holds for the relative rows,
which the clip glue already materializes contiguously.
`tests/recipes/test_inkling2_decode_visit_cuda.py` compares every tensor against the
eager expressions, pins a captured visit to one node where the eager chain
captures at least four (34 for a sliding loop layer and 19 for a global layer in
the captured-graph microbenchmark of the recipe's Mini TP1 capacity-1 geometry),
and covers pickling, AOT export and a decode-mode `PreparedAttention`. Its
admission and declaration rejections run without a GPU in the CPU test layer.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch.fx.experimental.proxy_tensor import get_proxy_mode

from ignition.preparation.triton import launch_triton, prepare_triton

from .pool import PAGE_TOKENS

PROJECTION_BLOCK_N = 64
PROJECTION_BLOCK_M = 32


@triton.jit(do_not_specialize=["rel_stride_t", "rel_stride_h", "proj_stride_k",
                               "bias_stride_m", "sink_stride_t", "sink_stride_h",
                               "token_page_stride", "pages_stride"])
def _decode_visit_prepare(
    Relative, Projection, Bias,
    Sink, SinkOut,
    Positions, StateRows, Requests, Starts, Lengths, TokenPages,
    Slots, Pages, OutLengths,
    rel_stride_t, rel_stride_h, proj_stride_k, bias_stride_m,
    sink_stride_t, sink_stride_h, token_page_stride, pages_stride,
    BIAS_BLOCKS: tl.constexpr, ROWS: tl.constexpr, RANK: tl.constexpr, HEADS: tl.constexpr,
    EXTENT: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, SINK_ELEMS: tl.constexpr,
    PAGE: tl.constexpr,
    TOKENS: tl.constexpr, BLOCK_TOKENS: tl.constexpr, REQUESTS: tl.constexpr,
    BLOCK_REQ: tl.constexpr, RING: tl.constexpr, WINDOW: tl.constexpr,
    ROW_PAGES: tl.constexpr, COUNT: tl.constexpr, BLOCK_PAGES: tl.constexpr,
    SINK_OFFSET: tl.constexpr, LOCAL: tl.constexpr, TOKEN_PAGE_COLS: tl.constexpr,
):
    """The bias projection, the visit's cache metadata and its sink copy in one launch.

    Program ``p < BIAS_BLOCKS`` projects the relative rows into bias columns
    ``[p * BLOCK_N, (p + 1) * BLOCK_N)``; program ``BIAS_BLOCKS`` copies the row
    sinks to FP32; the last program computes the cache slots, the rotated ring
    page table and the key counts of the visit.
    """
    pid = tl.program_id(0)
    if pid < BIAS_BLOCKS:
        rows = tl.arange(0, BLOCK_M)
        rank = tl.arange(0, RANK)
        columns = pid * BLOCK_N + tl.arange(0, BLOCK_N)
        token = rows // HEADS
        head = rows % HEADS
        relative = tl.load(Relative + token[:, None] * rel_stride_t + head[:, None] * rel_stride_h
                           + rank[None, :],
                           mask=rows[:, None] < ROWS, other=0.0)
        projection = tl.load(Projection + rank[:, None] * proj_stride_k + columns[None, :],
                             mask=columns[None, :] < EXTENT, other=0.0)
        bias = tl.dot(relative, projection)
        tl.store(Bias + rows[:, None] * bias_stride_m + columns[None, :],
                 bias.to(tl.bfloat16), mask=rows[:, None] < ROWS)
    elif pid == BIAS_BLOCKS:
        columns = tl.arange(0, BLOCK_N)
        column_mask = columns < SINK_ELEMS
        token = columns // HEADS
        head = columns % HEADS
        sink = tl.load(Sink + token * sink_stride_t + SINK_OFFSET + head * sink_stride_h,
                       mask=column_mask, other=0.0)
        tl.store(SinkOut + columns, sink.to(tl.float32), mask=column_mask)
    else:
        tokens = tl.arange(0, BLOCK_TOKENS)
        token_mask = tokens < TOKENS
        positions = tl.load(Positions + tokens, mask=token_mask, other=-1).to(tl.int64)
        safe = tl.where(positions >= 0, positions, 0)
        if LOCAL:
            requests = tl.load(Requests + tokens, mask=token_mask, other=0).to(tl.int64)
            rows = tl.load(StateRows + requests, mask=token_mask, other=0).to(tl.int64)
            slot = safe % RING
            page = rows * ROW_PAGES + slot // PAGE
            slot_out = tl.where(positions >= 0, page * PAGE + slot % PAGE, -1)
        else:
            page_col = safe // PAGE
            page = tl.load(TokenPages + tokens * token_page_stride + page_col,
                           mask=token_mask & (page_col < TOKEN_PAGE_COLS), other=-1).to(tl.int64)
            slot_out = tl.where((positions >= 0) & (page >= 0),
                                page * PAGE + safe % PAGE, -1)
        tl.store(Slots + tokens, slot_out, mask=token_mask)
        request = tl.arange(0, BLOCK_REQ)
        request_mask = request < REQUESTS
        starts = tl.load(Starts + request, mask=request_mask, other=0).to(tl.int64)
        lengths = tl.load(Lengths + request, mask=request_mask, other=0).to(tl.int64)
        if LOCAL:
            state_rows = tl.load(StateRows + request, mask=request_mask, other=0).to(tl.int64)
            current = tl.maximum(starts + lengths - 1, 0)
            first = tl.maximum(current - WINDOW + 1, 0) // PAGE
            page_columns = tl.arange(0, BLOCK_PAGES)
            page_mask = (request[:, None] < REQUESTS) & (page_columns[None, :] < COUNT)
            pages = state_rows[:, None] * ROW_PAGES + (first[:, None] + page_columns[None, :]) % COUNT
            tl.store(Pages + request[:, None] * pages_stride + page_columns[None, :],
                     pages.to(tl.int32), mask=page_mask)
            counts = tl.where(lengths > 0, current + 1 - first * PAGE, 0)
        else:
            counts = tl.where(lengths > 0, starts + lengths, 0)
        tl.store(OutLengths + request, counts.to(tl.int32), mask=request_mask)


class PreparedDecodeVisit:
    """The relative-bias projection, the cache metadata and the sink copy of one decode visit in one launch."""

    # The launch arguments that the kernel reads with unit stride in their last
    # dimension; `_check` names them in its rejection.
    ARGUMENTS = ("relative", "projection", "bias", "sink_source", "sink", "positions", "state_rows",
                 "requests", "starts", "lengths", "token_pages", "slots", "pages", "out_lengths")

    @classmethod
    def covered(cls, *, tokens: int, heads: int, rank: int, extent: int, ring: int, window: int,
                row_pages: int, requests: int, local: bool, sink_offset: int,
                page_tokens: int = PAGE_TOKENS) -> bool:
        """Whether the fused decode visit covers this geometry."""
        if (tokens <= 0 or heads <= 0 or rank <= 0 or requests <= 0 or extent <= 0
                or sink_offset < 0 or page_tokens <= 0):
            return False
        # The kernel spans the contraction with `tl.arange`, which needs a power of two.
        if rank & (rank - 1):
            return False
        if tokens * heads > PROJECTION_BLOCK_M or extent % PROJECTION_BLOCK_N != 0:
            return False
        if local and (ring < page_tokens or ring % page_tokens != 0 or window <= 0 or row_pages <= 0):
            return False
        return True

    def __init__(self, *, tokens: int, heads: int, rank: int, extent: int, ring: int, window: int,
                 row_pages: int, requests: int, local: bool, sink_offset: int, device,
                 page_tokens: int = PAGE_TOKENS):
        if not self.covered(tokens=tokens, heads=heads, rank=rank, extent=extent, ring=ring,
                            window=window, row_pages=row_pages, requests=requests, local=local,
                            sink_offset=sink_offset, page_tokens=page_tokens):
            raise ValueError("uncovered decode visit geometry")
        self.tokens, self.heads, self.rank, self.extent = (
            int(tokens), int(heads), int(rank), int(extent))
        self.ring, self.window, self.row_pages = int(ring), int(window), int(row_pages)
        self.requests, self.local, self.device = int(requests), bool(local), device
        self.sink_offset, self.page_tokens = int(sink_offset), int(page_tokens)
        self.compiled = None
        self._declarations = None
        count = ring // self.page_tokens if local else 1
        blocks = extent // PROJECTION_BLOCK_N
        self.options = dict(
            BIAS_BLOCKS=blocks, ROWS=tokens * heads, RANK=self.rank, HEADS=heads, EXTENT=extent,
            BLOCK_M=PROJECTION_BLOCK_M, BLOCK_N=PROJECTION_BLOCK_N,
            SINK_ELEMS=tokens * heads, PAGE=self.page_tokens,
            TOKENS=tokens, BLOCK_TOKENS=triton.next_power_of_2(max(tokens, 1)),
            REQUESTS=requests, BLOCK_REQ=triton.next_power_of_2(max(requests, 1)),
            RING=int(ring), WINDOW=int(window), ROW_PAGES=int(row_pages), COUNT=count,
            BLOCK_PAGES=triton.next_power_of_2(max(count, 1)), SINK_OFFSET=int(sink_offset),
            LOCAL=bool(local), TOKEN_PAGE_COLS=0,
            num_warps=4, num_stages=2, enable_fp_fusion=False,
        )
        self.grid = (blocks + 2, 1, 1)

    @classmethod
    def prepare(cls, *, tokens, heads, rank, extent, ring, window, row_pages, requests, local,
                sink_offset, device, page_tokens=PAGE_TOKENS):
        """Return the prepared visit, or None when its geometry is not covered."""
        if not cls.covered(tokens=tokens, heads=heads, rank=rank, extent=extent, ring=ring,
                           window=window, row_pages=row_pages, requests=requests, local=local,
                           sink_offset=sink_offset, page_tokens=page_tokens):
            return None
        return cls(tokens=tokens, heads=heads, rank=rank, extent=extent, ring=ring, window=window,
                   row_pages=row_pages, requests=requests, local=local,
                   sink_offset=sink_offset, device=device, page_tokens=page_tokens)

    def warm(self, *, relative, projection, positions, state_rows, requests, starts, lengths,
             token_pages, sink):
        """Specialize the launch on the declarations of one visit and return the callable.

        The declaration tensors fix the pointer types of the launch, so every call has
        to pass tensors of the same dtypes, shapes and device; a mismatch would read
        one width out of the other buffer. `_check` rejects it instead.
        """
        if relative.ndim != 3 or tuple(relative.shape) != (self.tokens, self.heads, self.rank) or relative.dtype is not torch.bfloat16:
            raise ValueError(f"invalid relative tensor: shape={tuple(relative.shape)}, dtype={relative.dtype}")
        if projection.ndim != 2 or tuple(projection.shape) != (self.rank, self.extent) or projection.dtype is not torch.bfloat16:
            raise ValueError(f"invalid projection tensor: shape={tuple(projection.shape)}, dtype={projection.dtype}")
        if sink.ndim != 2 or sink.shape[0] != self.tokens or sink.shape[1] < self.sink_offset + self.heads or sink.dtype is not torch.bfloat16:
            raise ValueError(f"invalid sink tensor: shape={tuple(sink.shape)}, dtype={sink.dtype}")
        if token_pages.ndim != 2 or token_pages.shape[0] != self.tokens:
            raise ValueError(f"invalid token_pages tensor: shape={tuple(token_pages.shape)}")
        self.options["TOKEN_PAGE_COLS"] = int(token_pages.shape[1])
        bias = torch.empty((self.tokens * self.heads, self.extent), dtype=torch.bfloat16,
                           device=self.device)
        sink_out = torch.empty((self.tokens, self.heads), dtype=torch.float32, device=self.device)
        slots = torch.empty((self.tokens,), dtype=torch.int64, device=self.device)
        pages = self._pages(self.device)
        out_lengths = torch.empty((self.requests,), dtype=torch.int32, device=self.device)
        arguments = self._arguments(relative, projection, bias, sink, sink_out, positions,
                                    state_rows, requests, starts, lengths, token_pages, slots,
                                    pages, out_lengths)
        self._prepare(arguments)
        self._declarations = tuple(self._describe(t) for t in arguments[:14])
        return self

    def _pages(self, device):
        """The page table buffer the kernel writes, or a one-element placeholder for a global layer.

        A sliding loop layer's visit writes the rotated ring page table; a global
        layer keeps the metadata's page table, so its kernel program never stores
        into this argument.
        """
        shape = (self.requests, self.ring // self.page_tokens) if self.local else (1,)
        return torch.empty(shape, dtype=torch.int32, device=device)

    def _prepare(self, arguments):
        """Prepare the launch from the arguments of one call and keep the compiled handle."""
        self.compiled = prepare_triton(_decode_visit_prepare, arguments, self.grid,
                                       **self.options).compiled

    def __getstate__(self):
        """Drop the compiled launch handle when Ignition serializes forwards for AOT workers.

        A `CompiledKernel` holds a process-local device handle, so it is not part of
        the serialized forward. The first eager call after unpickling prepares the
        launch again from that call's arguments.
        """
        state = self.__dict__.copy()
        state["compiled"] = None
        return state

    @staticmethod
    def _describe(tensor):
        return (tensor.dtype, tuple(tensor.shape))

    def _check(self, tensors):
        """Reject a call whose tensors the prepared launch cannot read.

        The declarations fix the dtype and shape of every argument. The kernel reads
        the one-dimensional arguments contiguously and the last dimension of the two-
        and three-dimensional ones with unit stride, so a call has to preserve those
        strides and stay on the prepared device.
        """
        given = tuple(self._describe(t) for t in tensors[:14])
        if given != self._declarations:
            raise ValueError(f"the fused decode visit was prepared for {self._declarations} "
                             f"and was called with {given}")
        for name, tensor in zip(self.ARGUMENTS, tensors, strict=True):
            if tensor.device != self.device:
                raise ValueError(f"the fused decode visit was prepared on {self.device} and was "
                                 f"called with {name} on {tensor.device}")
            if tensor.dim() == 1 and not tensor.is_contiguous():
                raise ValueError(f"the fused decode visit reads {name} as one contiguous row")
            if tensor.dim() > 1 and tensor.stride(-1) != 1:
                raise ValueError(f"the fused decode visit reads the last dimension of {name} "
                                 "with unit stride")

    def _arguments(self, relative, projection, bias, sink_source, sink, positions, state_rows,
                   requests, starts, lengths, token_pages, slots, pages, out_lengths):
        """The launch arguments: the visit's tensors and the strides they are read with."""
        return (relative, projection, bias, sink_source, sink, positions, state_rows, requests,
                starts, lengths, token_pages, slots, pages, out_lengths,
                relative.stride(0), relative.stride(1), projection.stride(0), bias.stride(0),
                sink_source.stride(0), sink_source.stride(1), token_pages.stride(0),
                pages.stride(0))

    def __call__(self, relative, projection, sink_source, positions, state_rows, requests,
                 starts, lengths, token_pages):
        """Launch the visit preparation and return the bias rows, cache slots, page table, key counts and sinks.

        `sink_source` is the visit's prepared projection result, not a slice of it:
        its sink columns start at `SINK_OFFSET` of every row. Passing the slice
        instead would make the Inductor-compiled forward clone it into a contiguous
        buffer before this launch, which is the copy the launch removes.

        The page table of a global layer is `None`: its kernel program keeps the
        metadata's own table, which the recipe passes to the attention.
        """
        if self._declarations is None:
            raise RuntimeError("PreparedDecodeVisit must be warmed before calling")
        device = relative.device
        bias = torch.empty((self.tokens * self.heads, self.extent), dtype=torch.bfloat16,
                           device=device)
        sink = torch.empty((self.tokens, self.heads), dtype=torch.float32, device=device)
        slots = torch.empty((self.tokens,), dtype=torch.int64, device=device)
        pages = self._pages(device)
        out_lengths = torch.empty((self.requests,), dtype=torch.int32, device=device)
        arguments = self._arguments(relative, projection, bias, sink_source, sink, positions,
                                    state_rows, requests, starts, lengths, token_pages, slots,
                                    pages, out_lengths)
        self._check(arguments[:14])
        if torch.compiler.is_compiling() or get_proxy_mode() is not None:
            compiled = None
        else:
            if self.compiled is None:
                if torch.cuda.is_current_stream_capturing():
                    raise RuntimeError(
                        "PreparedDecodeVisit cannot lazily compile during CUDA graph capture; "
                        "call warm() or run one eager step before capturing"
                    )
                self._prepare(arguments)
            compiled = self.compiled
        launch_triton(_decode_visit_prepare, compiled, arguments, self.grid, **self.options)
        return bias, slots, pages if self.local else None, out_lengths, sink
