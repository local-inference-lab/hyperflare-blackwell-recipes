# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Packed causal depthwise convolutions with explicit raw-history snapshots."""

import struct

import torch
from torch.fx.experimental.proxy_tensor import get_proxy_mode
import triton
import triton.language as tl

from hyperflare_recipes.components.sm103 import is_sm103
from hyperflare_recipes.components.sm103_inkling2_seams_kernel import prepare as prepare_sm103_seams
from ignition.preparation.tensor_metadata import record_numeric_tensor

_SM103_MAX_CONV_WIDTH = 8


@triton.jit
def _write_conv_output(
    Y,
    Add0,
    Add1,
    row_idx,
    channel,
    conv_bf16,
    col_live,
    CHANNELS: tl.constexpr,
    HAS_ADD0: tl.constexpr,
    HAS_ADD1: tl.constexpr,
):
    off = row_idx.to(tl.int64) * CHANNELS + channel
    if HAS_ADD0:
        add0 = tl.load(Add0 + off, col_live, other=0).to(tl.float32)
        if HAS_ADD1:
            add1 = tl.load(Add1 + off, col_live, other=0).to(tl.float32)
            acc = (add0 + add1) + conv_bf16.to(tl.float32)
        else:
            acc = add0 + conv_bf16.to(tl.float32)
        tl.store(Y + off, acc.to(tl.bfloat16), col_live)
    else:
        tl.store(Y + off, conv_bf16, col_live)


@triton.jit
def _forward(
    X, Weight, Dynamic, History, Requests, Positions, QueryStarts, Slots, Y, Previous,
    Add0, Add1,
    TOKENS: tl.constexpr, SEQS: tl.constexpr, CHANNELS: tl.constexpr, WIDTH: tl.constexpr,
    XS: tl.constexpr, WS0: tl.constexpr, WS1: tl.constexpr,
    DS0: tl.constexpr, DS1: tl.constexpr, DS2: tl.constexpr,
    HS0: tl.constexpr, HS1: tl.constexpr, DYNAMIC: tl.constexpr,
    GROUP: tl.constexpr, SCALE: tl.constexpr, BLOCK: tl.constexpr,
    HAS_ADD0: tl.constexpr, HAS_ADD1: tl.constexpr,
    raw_slot=0,
    SAVE_RAW: tl.constexpr = False,
):
    row = tl.program_id(0)
    channel = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    column_live = channel < CHANNELS
    if HAS_ADD0:
        tl.extra.cuda.gdc_wait()
    if not SAVE_RAW:
        if row < SEQS:
            slot = tl.load(Slots + row).to(tl.int64)
            for lag in tl.static_range(WIDTH - 1):
                value = tl.load(History + slot * HS0 + lag * HS1 + channel, column_live & (slot >= 0), other=0)
                tl.store(Previous + (row * (WIDTH - 1) + lag) * CHANNELS + channel, value, column_live)
    if row < TOKENS:
        row_i64 = row.to(tl.int64)
        request = tl.load(Requests + row).to(tl.int32)
        position = tl.load(Positions + row)
        live = (position >= 0) & (request >= 0) & (request < SEQS)
        begin = tl.load(QueryStarts + request, live, other=0)
        slot = tl.load(Slots + request, live, other=0).to(tl.int64)
        if SAVE_RAW:
            raw_current = tl.load(X + row_i64 * XS + channel, column_live, other=0)
            slab_base = tl.cast(raw_slot, tl.int64) * (TOKENS * CHANNELS)
            tl.store(Previous + slab_base + row_i64 * CHANNELS + channel, raw_current, column_live)
            current = tl.where(live, raw_current.to(tl.float32), 0.0)
        else:
            current = tl.load(X + row_i64 * XS + channel, column_live & live, other=0).to(tl.float32)
        total = tl.full((BLOCK,), 0., tl.float32)
        for tap in tl.static_range(WIDTH):
            lag = tap if DYNAMIC else WIDTH - 1 - tap
            relative = row - begin - lag
            from_batch = relative >= 0
            valid = live & (position - lag >= 0)
            value = tl.load(
                X + (row_i64 - lag) * XS + channel,
                column_live & valid & from_batch,
                other=0,
            ).to(tl.float32)
            old = tl.load(
                History + slot * HS0 + (WIDTH - 1 + relative) * HS1 + channel,
                column_live & valid & ~from_batch & (slot >= 0),
                other=0,
            ).to(tl.float32)
            value = tl.where(from_batch, value, old)
            if DYNAMIC:
                weight = tl.load(Weight + tap * WS0 + channel * WS1, column_live, other=0).to(tl.float32)
                delta = tl.load(
                    Dynamic + row_i64 * DS0 + (channel // GROUP) * DS1 + tap * DS2,
                    column_live & live,
                    other=0,
                ).to(tl.float32)
                weight = weight + delta
            else:
                weight = tl.load(Weight + channel * WS0 + tap * WS1, column_live, other=0).to(tl.float32)
            product = value * weight
            if tap == 0:
                total = product
            else:
                total = total + product
        result = (total + current) * SCALE
        conv_bf16 = tl.where(live, result, 0.).to(tl.bfloat16)
        _write_conv_output(
            Y, Add0, Add1, row, channel, conv_bf16, column_live, CHANNELS, HAS_ADD0, HAS_ADD1
        )


@triton.jit
def _batched_commit_inplace(
    RawSlab, Backing, Offsets, Starts, QueryStarts, Slots, Counts,
    TOKENS: tl.constexpr, CHANNELS: tl.constexpr, LENGTH: tl.constexpr,
    ROW_STRIDE_ELEMS: tl.constexpr, BLOCK: tl.constexpr,
):
    """Batched in-place multi-layer causal-convolution commit for width-4 histories.

    Reads the surviving history taps into registers before overwriting in place,
    eliminating per-layer Previous snapshots and committing all layers in one launch.
    """
    tl.static_assert(LENGTH == 3)
    conv_id = tl.program_id(0).to(tl.int64)
    req = tl.program_id(1).to(tl.int64)
    channel = tl.program_id(2) * BLOCK + tl.arange(0, BLOCK)
    col_live = channel < CHANNELS

    count = tl.load(Counts + req).to(tl.int32)
    slot = tl.load(Slots + req).to(tl.int64)
    if (count <= 0) or (slot < 0):
        return

    start = tl.load(Starts + req).to(tl.int32)
    begin = tl.load(QueryStarts + req).to(tl.int32)
    hist_off = tl.load(Offsets + conv_id)
    h_base = Backing + slot * ROW_STRIDE_ELEMS + hist_off + channel
    raw_base = RawSlab + conv_id * (TOKENS * CHANNELS) + channel
    zero = tl.zeros((BLOCK,), dtype=tl.bfloat16)

    # For LENGTH == 3 and count >= 1, only history indices 1 and 2 can survive.
    h1 = tl.load(h_base + 1 * CHANNELS, col_live & (count == 1), other=0)
    h2 = tl.load(h_base + 2 * CHANNELS, col_live & (count < 3), other=0)
    for lag in tl.static_range(LENGTH):
        relative = count - LENGTH + lag
        token = begin + relative
        from_batch = relative >= 0
        val_new = tl.load(raw_base + token.to(tl.int64) * CHANNELS,
                          col_live & from_batch & (token >= 0) & (token < TOKENS), other=0)
        old_idx = LENGTH + relative
        val_old = tl.where(old_idx == 1, h1, h2)
        val = tl.where(start + relative >= 0, tl.where(from_batch, val_new, val_old), zero)
        tl.store(h_base + lag * CHANNELS, val, col_live)


@triton.jit
def _forward_prefill_ring(
    X, Weight, Dynamic, History, Requests, Positions, QueryStarts, Slots, Y, Previous,
    TOKENS: tl.constexpr, SEQS: tl.constexpr, CHANNELS: tl.constexpr,
    XS: tl.constexpr, WS0: tl.constexpr, WS1: tl.constexpr,
    DS0: tl.constexpr, DS1: tl.constexpr, DS2: tl.constexpr,
    HS0: tl.constexpr, HS1: tl.constexpr, DYNAMIC: tl.constexpr,
    GROUP: tl.constexpr, SCALE: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_C: tl.constexpr,
):
    """Sliding-register-ring causal width-4 prefill convolution (1 read of X/token, zero spills)."""
    pid_m = tl.program_id(0)
    cols = tl.program_id(1) * BLOCK_C + tl.arange(0, BLOCK_C)
    col_live = cols < CHANNELS

    grid_m = tl.num_programs(0)
    req_i = pid_m
    while req_i < SEQS:
        slot_s = tl.load(Slots + req_i).to(tl.int64)
        for lag in tl.static_range(3):
            val_s = tl.load(History + slot_s * HS0 + lag * HS1 + cols, col_live & (slot_s >= 0), other=0)
            tl.store(Previous + (req_i * 3 + lag) * CHANNELS + cols, val_s, col_live)
        req_i += grid_m

    # Load all 4 channel weights once into registers for the entire BLOCK_M token tile.
    if DYNAMIC:
        w0 = tl.load(Weight + 0 * WS0 + cols * WS1, col_live, other=0).to(tl.float32)
        w1 = tl.load(Weight + 1 * WS0 + cols * WS1, col_live, other=0).to(tl.float32)
        w2 = tl.load(Weight + 2 * WS0 + cols * WS1, col_live, other=0).to(tl.float32)
        w3 = tl.load(Weight + 3 * WS0 + cols * WS1, col_live, other=0).to(tl.float32)
        dyn_h_off = (cols // GROUP) * DS1
    else:
        w0 = tl.load(Weight + cols * WS0 + 0 * WS1, col_live, other=0).to(tl.float32)
        w1 = tl.load(Weight + cols * WS0 + 1 * WS1, col_live, other=0).to(tl.float32)
        w2 = tl.load(Weight + cols * WS0 + 2 * WS1, col_live, other=0).to(tl.float32)
        w3 = tl.load(Weight + cols * WS0 + 3 * WS1, col_live, other=0).to(tl.float32)

    t0 = pid_m * BLOCK_M
    t_last = t0 + BLOCK_M - 1
    in_full = t_last < TOKENS
    r_first = tl.load(Requests + t0, t0 < TOKENS, other=-1).to(tl.int32)
    r_last = tl.load(Requests + t_last, in_full, other=-2).to(tl.int32)
    p_first = tl.load(Positions + t0, t0 < TOKENS, other=-1)
    p_last = tl.load(Positions + t_last, in_full, other=-1)

    if in_full and (r_first >= 0) and (r_first < SEQS) and (r_first == r_last) and (p_first >= 0) and (p_last == p_first + BLOCK_M - 1):
        # Fast path: contiguous live rows from a single request — stream X once via a 3-slot register ring.
        begin = tl.load(QueryStarts + r_first)
        slot = tl.load(Slots + r_first).to(tl.int64)
        rel3 = t0 - begin - 3
        rel2 = t0 - begin - 2
        rel1 = t0 - begin - 1
        x3 = tl.where(
            p_first - 3 >= 0,
            tl.load(X + (t0 - 3).to(tl.int64) * XS + cols, col_live & (rel3 >= 0) & (p_first - 3 >= 0), other=0).to(tl.float32)
            if True else tl.zeros((BLOCK_C,), tl.float32),
            0.0,
        )
        if (slot >= 0) and (rel3 < 0) and (p_first - 3 >= 0):
            x3 = tl.load(History + slot * HS0 + (3 + rel3) * HS1 + cols, col_live, other=0).to(tl.float32)
        x2 = tl.load(X + (t0 - 2).to(tl.int64) * XS + cols, col_live & (rel2 >= 0) & (p_first - 2 >= 0), other=0).to(tl.float32)
        if (slot >= 0) and (rel2 < 0) and (p_first - 2 >= 0):
            x2 = tl.load(History + slot * HS0 + (3 + rel2) * HS1 + cols, col_live, other=0).to(tl.float32)
        x1 = tl.load(X + (t0 - 1).to(tl.int64) * XS + cols, col_live & (rel1 >= 0) & (p_first - 1 >= 0), other=0).to(tl.float32)
        if (slot >= 0) and (rel1 < 0) and (p_first - 1 >= 0):
            x1 = tl.load(History + slot * HS0 + (3 + rel1) * HS1 + cols, col_live, other=0).to(tl.float32)

        for i in range(BLOCK_M):
            row_i64 = (t0 + i).to(tl.int64)
            x0 = tl.load(X + row_i64 * XS + cols, col_live, other=0).to(tl.float32)
            if DYNAMIC:
                d_base = Dynamic + row_i64 * DS0 + dyn_h_off
                d0 = tl.load(d_base + 0 * DS2, col_live, other=0).to(tl.float32)
                d1 = tl.load(d_base + 1 * DS2, col_live, other=0).to(tl.float32)
                d2 = tl.load(d_base + 2 * DS2, col_live, other=0).to(tl.float32)
                d3 = tl.load(d_base + 3 * DS2, col_live, other=0).to(tl.float32)
                total = ((x0 * (w0 + d0) + x1 * (w1 + d1)) + x2 * (w2 + d2)) + x3 * (w3 + d3)
            else:
                total = ((x3 * w0 + x2 * w1) + x1 * w2) + x0 * w3
            tl.store(Y + row_i64 * CHANNELS + cols, (total + x0) * SCALE, col_live)
            x3 = x2
            x2 = x1
            x1 = x0
    else:
        # General fallback for partial tail tiles or tiles straddling request boundaries.
        for i in range(BLOCK_M):
            row = t0 + i
            if row < TOKENS:
                row_i64 = row.to(tl.int64)
                req = tl.load(Requests + row).to(tl.int32)
                pos = tl.load(Positions + row)
                live = (pos >= 0) & (req >= 0) & (req < SEQS)
                begin = tl.load(QueryStarts + req, live, other=0)
                slot = tl.load(Slots + req, live, other=0).to(tl.int64)
                cur = tl.load(X + row_i64 * XS + cols, col_live & live, other=0).to(tl.float32)
                total = tl.zeros((BLOCK_C,), tl.float32)
                for tap in tl.static_range(4):
                    lag = tap if DYNAMIC else 3 - tap
                    rel = row - begin - lag
                    from_batch = rel >= 0
                    valid = live & (pos - lag >= 0)
                    val = tl.load(X + (row_i64 - lag) * XS + cols, col_live & valid & from_batch, other=0).to(tl.float32)
                    old = tl.load(History + slot * HS0 + (3 + rel) * HS1 + cols, col_live & valid & ~from_batch & (slot >= 0), other=0).to(tl.float32)
                    val = tl.where(from_batch, val, old)
                    wt = w0 if tap == 0 else (w1 if tap == 1 else (w2 if tap == 2 else w3))
                    if DYNAMIC:
                        delta = tl.load(Dynamic + row_i64 * DS0 + dyn_h_off + tap * DS2, col_live & live, other=0).to(tl.float32)
                        wt = wt + delta
                    prod = val * wt
                    if tap == 0:
                        total = prod
                    else:
                        total = total + prod
                res = (total + cur) * SCALE
                tl.store(Y + row_i64 * CHANNELS + cols, tl.where(live, res, 0.0), col_live)

@triton.jit
def _commit(
    Previous, X, Starts, QueryStarts, Slots, Counts, History,
    TOKENS: tl.constexpr, CHANNELS: tl.constexpr, LENGTH: tl.constexpr,
    XS: tl.constexpr, HS0: tl.constexpr, HS1: tl.constexpr, BLOCK: tl.constexpr,
):
    request = tl.program_id(0)
    channel = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    count = tl.load(Counts + request)
    slot = tl.load(Slots + request).to(tl.int64)
    live = (count > 0) & (slot >= 0)
    start = tl.load(Starts + request)
    begin = tl.load(QueryStarts + request)
    for lag in tl.static_range(LENGTH):
        relative = count - LENGTH + lag
        token = begin + relative
        from_batch = relative >= 0
        value = tl.load(
            X + token.to(tl.int64) * XS + channel,
            (channel < CHANNELS) & live & from_batch & (token < TOKENS),
            other=0,
        )
        old = tl.load(
            Previous + (request * LENGTH + LENGTH + relative) * CHANNELS + channel,
            (channel < CHANNELS) & live & ~from_batch,
            other=0,
        )
        value = tl.where(start + relative >= 0, tl.where(from_batch, value, old), 0.)
        tl.store(History + slot * HS0 + lag * HS1 + channel, value, (channel < CHANNELS) & live)


@triton.jit
def _forward_and_commit_decode(
    X, Weight, Dynamic, History, Starts, QueryStarts, Slots, Lengths, Y,
    Add0, Add1,
    TOKENS: tl.constexpr, SEQS: tl.constexpr, CHANNELS: tl.constexpr, WIDTH: tl.constexpr,
    XS: tl.constexpr, WS0: tl.constexpr, WS1: tl.constexpr,
    DS0: tl.constexpr, DS1: tl.constexpr, DS2: tl.constexpr,
    HS0: tl.constexpr, HS1: tl.constexpr, DYNAMIC: tl.constexpr,
    GROUP: tl.constexpr, SCALE: tl.constexpr, BLOCK: tl.constexpr,
    HAS_ADD0: tl.constexpr, HAS_ADD1: tl.constexpr,
):
    """Single-launch decode convolution with in-place history shift (at most one token per request)."""
    req = tl.program_id(0)
    channel = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    col_live = channel < CHANNELS
    if HAS_ADD0:
        tl.extra.cuda.gdc_wait()

    zero_bf16 = tl.zeros((BLOCK,), dtype=tl.bfloat16)
    total_live = tl.load(QueryStarts + SEQS)
    if req >= total_live and req < TOKENS:
        _write_conv_output(
            Y, Add0, Add1, req, channel, zero_bf16, col_live, CHANNELS, HAS_ADD0, HAS_ADD1
        )

    length = tl.load(Lengths + req)
    slot = tl.load(Slots + req).to(tl.int64)
    live = (length > 0) & (slot >= 0)
    if live:
        start = tl.load(Starts + req)
        tok = tl.load(QueryStarts + req).to(tl.int64)
        cur_bf16 = tl.load(X + tok * XS + channel, col_live, other=0)
        cur = cur_bf16.to(tl.float32)

        h_base = History + slot * HS0 + channel
        total = tl.full((BLOCK,), 0., tl.float32)
        for tap in tl.static_range(WIDTH):
            lag = tap if DYNAMIC else WIDTH - 1 - tap
            valid = (start - lag) >= 0
            if lag == 0:
                val = cur
            else:
                val = tl.load(h_base + (WIDTH - 1 - lag) * HS1, col_live & valid, other=0).to(tl.float32)
            if DYNAMIC:
                w = tl.load(Weight + tap * WS0 + channel * WS1, col_live, other=0).to(tl.float32)
                delta = tl.load(
                    Dynamic + tok * DS0 + (channel // GROUP) * DS1 + tap * DS2, col_live, other=0
                ).to(tl.float32)
                w = w + delta
            else:
                w = tl.load(Weight + channel * WS0 + tap * WS1, col_live, other=0).to(tl.float32)
            prod = val * w
            if tap == 0:
                total = prod
            else:
                total = total + prod
        res = (total + cur) * SCALE
        conv_bf16 = res.to(tl.bfloat16)
        _write_conv_output(
            Y, Add0, Add1, tok, channel, conv_bf16, col_live, CHANNELS, HAS_ADD0, HAS_ADD1
        )

        # Shift history left by one in ascending order so each read precedes its slot's overwrite.
        for lag in tl.static_range(WIDTH - 2):
            older = tl.load(h_base + (lag + 1) * HS1, col_live, other=0)
            tl.store(h_base + lag * HS1, tl.where(start - (WIDTH - 2 - lag) >= 0, older, 0), col_live)
        tl.store(h_base + (WIDTH - 2) * HS1, tl.where(start >= 0, cur_bf16, 0), col_live)
    elif length > 0:
        tok = tl.load(QueryStarts + req).to(tl.int64)
        if tok < TOKENS:
            _write_conv_output(
                Y, Add0, Add1, tok, channel, zero_bf16, col_live, CHANNELS, HAS_ADD0, HAS_ADD1
            )


def _indices_ready(tensors) -> bool:
    return all(
        t.is_cuda and t.is_contiguous() and t.dtype in (torch.int32, torch.int64)
        for t in tensors
    )


def _aligned_16(tensor: torch.Tensor | None) -> bool:
    return tensor is None or (tensor.data_ptr() % 16) == 0


def validate_commit_counts(counts, metadata, device, message="convolution commit counts must match the request rows"):
    if (
        counts.shape != metadata.state_rows.shape
        or counts.device != device
        or counts.dtype not in (torch.int32, torch.int64)
        or not counts.is_contiguous()
    ):
        raise ValueError(message)


class PreparedCausalConvolution:
    """Residual-scaled convolution and accepted-prefix raw-history commits.

    Static weights are ``[channels, 1, W]`` or ``[channels, W]`` in oldest-first
    order. With positive ``dynamic_heads``, weights are ``[W, channels]`` in
    current-first order, and calls supply BF16 ``[tokens, heads, W]`` additive
    coefficients. Multiplication and ordered accumulation use FP32 without FMA;
    the convolution output rounds to BF16 before any optional ``addend0`` /
    ``addend1`` FP32 residual accumulation and final BF16 store to ``out``. The
    residual scales are ``1/sqrt(W+1)`` and ``1/sqrt(2W+1)`` respectively.

    History is BF16 ``[slots, W-1, channels]``, oldest first, with a possibly
    padded slot stride. Forward returns an independent history snapshot and
    leaves persistent history unchanged. Retain that snapshot and the raw input
    until ``commit`` consumes the accepted counts. Active destination slots must
    be unique. Complete-forward warmup resolves both kernels before capture.
    """

    def __init__(self, weight, history, *, dynamic_heads=0):
        if (
            type(dynamic_heads) is not int
            or dynamic_heads < 0
            or weight.device.type != "cuda"
            or history.device != weight.device
            or weight.dtype not in (torch.bfloat16, torch.float32)
            or history.dtype != torch.bfloat16
            or history.ndim != 3
            or min(history.shape) <= 0
            or history.stride(2) != 1
            or history.stride(1) != history.shape[2]
            or history.stride(0) < history.shape[1] * history.shape[2]
        ):
            raise ValueError("causal convolution requires CUDA FP32/BF16 weights and dense BF16 history rows")
        self.channels = history.shape[2]
        self.width = history.shape[1] + 1
        if dynamic_heads:
            if weight.shape != (self.width, self.channels) or self.channels % dynamic_heads:
                raise ValueError("dynamic convolution weights and head groups must match history geometry")
        else:
            if weight.shape not in ((self.channels, self.width), (self.channels, 1, self.width)):
                raise ValueError("static convolution weights must match history channels and width")
            weight = weight.view(self.channels, self.width)
        self.weight, self.history, self.dynamic_heads = weight, history, dynamic_heads
        self.scale = (self.width * (2 if dynamic_heads else 1) + 1) ** -0.5
        self._sm103_ext = None
        if (
            is_sm103(weight.device)
            and (self.channels % 8) == 0
            and (not self.dynamic_heads or (self.channels // self.dynamic_heads) % 8 == 0)
            and 2 <= self.width <= _SM103_MAX_CONV_WIDTH
            and not torch.cuda.is_current_stream_capturing()
        ):
            self._sm103_ext = prepare_sm103_seams(device=weight.device)
        record_numeric_tensor(weight)

    def _source(self, source):
        if (
            source.ndim != 2
            or source.shape[1] != self.channels
            or source.dtype != torch.bfloat16
            or source.device != self.history.device
            or source.stride(1) != 1
            or source.stride(0) < self.channels
        ):
            raise ValueError("causal convolution input requires BF16 token rows with contiguous channels")

    def _dynamic_strides(self, source, dynamic):
        if self.dynamic_heads:
            if (
                dynamic is None
                or dynamic.shape != (source.shape[0], self.dynamic_heads, self.width)
                or dynamic.dtype != torch.bfloat16
                or dynamic.device != source.device
            ):
                raise ValueError("dynamic convolution requires matching BF16 per-head tap coefficients")
            return dynamic.stride()
        if dynamic is not None:
            raise ValueError("static convolution does not consume dynamic tap coefficients")
        return (0, 0, 0)

    def _prepare_residual_io(self, source, addend0, addend1, out):
        tokens = source.shape[0]
        if addend1 is not None and addend0 is None:
            raise ValueError("causal convolution addend1 requires addend0")
        for tensor in (addend0, addend1):
            if tensor is not None and (
                tensor.shape != (tokens, self.channels)
                or tensor.dtype != torch.bfloat16
                or tensor.device != source.device
                or not tensor.is_contiguous()
            ):
                raise ValueError("causal convolution residual addends require contiguous BF16 [tokens, channels]")
        if out is None:
            return torch.empty_like(source, memory_format=torch.contiguous_format)
        if (
            out.shape != (tokens, self.channels)
            or out.dtype != torch.bfloat16
            or out.device != source.device
            or not out.is_contiguous()
        ):
            raise ValueError("causal convolution output requires contiguous BF16 [tokens, channels]")
        return out

    def _sm103_kernel(self, source, idx_tensors, *, addend0=None, addend1=None, out=None, previous=None):
        if torch.compiler.is_compiling() or get_proxy_mode() is not None:
            return None
        if not is_sm103(source.device):
            return None
        if (
            (self.channels % 8) != 0
            or (self.dynamic_heads and (self.channels // self.dynamic_heads) % 8 != 0)
            or not (2 <= self.width <= _SM103_MAX_CONV_WIDTH)
            or (source.stride(0) % 8) != 0
            or (self.history.stride(0) % 8) != 0
            or (self.history.stride(1) % 8) != 0
            or not _aligned_16(source)
            or not _aligned_16(self.history)
            or not _aligned_16(out)
            or not _aligned_16(previous)
            or not _aligned_16(addend0)
            or not _aligned_16(addend1)
            or not _indices_ready(idx_tensors)
        ):
            return None
        ext = getattr(self, "_sm103_ext", None)
        if ext is None:
            if torch.cuda.is_current_stream_capturing():
                return None
            ext = prepare_sm103_seams(device=source.device)
            self._sm103_ext = ext
        return ext

    def _launch_forward(
        self, source, metadata, *, dynamic=None, addend0=None, addend1=None, out=None,
        previous, raw_slot=0, save_raw=False,
    ):
        self._source(source)
        ds = self._dynamic_strides(source, dynamic)
        output = self._prepare_residual_io(source, addend0, addend1, out)
        has_add0 = addend0 is not None
        has_add1 = addend1 is not None
        tokens, requests = source.shape[0], metadata.state_rows.numel()
        group = self.channels // self.dynamic_heads if self.dynamic_heads else 1
        if not save_raw:
            ext = self._sm103_kernel(
                source,
                (metadata.requests, metadata.positions, metadata.query_start_loc, metadata.state_rows),
                addend0=addend0,
                addend1=addend1,
                out=output,
                previous=previous,
            )
            if ext is not None:
                ext.launch_causal_conv_forward_pdl(
                    source, self.weight, dynamic, self.history,
                    metadata.requests, metadata.positions, metadata.query_start_loc, metadata.state_rows,
                    output, previous, addend0, addend1, group, float(self.scale),
                )
                return output
            if self.width == 4 and not has_add0 and not has_add1 and tokens >= 1024 and tokens >= 64 * requests:
                block_m = 32
                block_c = 128
                torch.library.wrap_triton(_forward_prefill_ring)[(triton.cdiv(tokens, block_m), triton.cdiv(self.channels, block_c))](
                    source, self.weight, dynamic, self.history, metadata.requests, metadata.positions,
                    metadata.query_start_loc, metadata.state_rows, output, previous,
                    tokens, requests, self.channels, source.stride(0), *self.weight.stride(),
                    *ds, self.history.stride(0), self.history.stride(1), bool(self.dynamic_heads),
                    group, self.scale,
                    block_m, block_c, num_warps=4, enable_fp_fusion=False,
                )
                return output
        rows = tokens if save_raw else max(tokens, requests)
        torch.library.wrap_triton(_forward)[(rows, triton.cdiv(self.channels, 128))](
            source, self.weight, dynamic, self.history, metadata.requests, metadata.positions,
            metadata.query_start_loc, metadata.state_rows, output, previous,
            addend0 if has_add0 else source, addend1 if has_add1 else source,
            tokens, requests, self.channels, self.width, source.stride(0), *self.weight.stride(),
            *ds, self.history.stride(0), self.history.stride(1), bool(self.dynamic_heads),
            group, self.scale, 128,
            has_add0, has_add1, raw_slot, save_raw,
            enable_fp_fusion=False, launch_pdl=has_add0,
        )
        return output

    def __call__(self, source, metadata, *, dynamic=None, addend0=None, addend1=None, out=None):
        requests = metadata.state_rows.numel()
        previous = torch.empty((requests, self.width - 1, self.channels), dtype=source.dtype, device=source.device)
        output = self._launch_forward(
            source, metadata, dynamic=dynamic, addend0=addend0, addend1=addend1, out=out,
            previous=previous, save_raw=False,
        )
        return output, previous

    def forward_save_raw(
        self, source, metadata, raw_out, raw_slot, *, dynamic=None, addend0=None, addend1=None
    ):
        """Verify-mode forward that omits Previous snapshots and packs raw inputs into raw_out[raw_slot]."""
        tokens = source.shape[0]
        if (raw_out.ndim != 3 or raw_out.shape[1:] != (tokens, self.channels)
                or raw_out.dtype != torch.bfloat16 or raw_out.device != source.device
                or not raw_out.is_contiguous()):
            raise ValueError("raw_out must be a contiguous BF16 [convs, tokens, channels] slab")
        if not isinstance(raw_slot, int) or isinstance(raw_slot, bool) or not (0 <= raw_slot < raw_out.shape[0]):
            raise ValueError(f"raw_slot must be an int in [0, {raw_out.shape[0]}), got {raw_slot!r}")
        return self._launch_forward(
            source, metadata, dynamic=dynamic, addend0=addend0, addend1=addend1,
            previous=raw_out, raw_slot=raw_slot, save_raw=True,
        )

    def commit(self, previous, source, metadata, *, counts=None):
        """Commit raw inputs through each request's accepted count; zero counts preserve bytes."""
        self._source(source)
        if (
            previous.shape != (metadata.state_rows.numel(), self.width - 1, self.channels)
            or previous.dtype != torch.bfloat16
            or previous.device != source.device
            or not previous.is_contiguous()
        ):
            raise ValueError("convolution commit requires its matching contiguous raw-history snapshot")
        counts = metadata.lengths if counts is None else counts
        validate_commit_counts(counts, metadata, source.device)
        ext = self._sm103_kernel(
            source,
            (metadata.starts, metadata.query_start_loc, metadata.state_rows, counts),
            previous=previous,
        )
        if ext is not None:
            ext.launch_causal_conv_commit_pdl(
                previous, source, metadata.starts, metadata.query_start_loc, metadata.state_rows, counts, self.history
            )
            return
        torch.library.wrap_triton(_commit)[(counts.numel(), triton.cdiv(self.channels, 128))](
            previous, source, metadata.starts, metadata.query_start_loc, metadata.state_rows, counts, self.history,
            source.shape[0], self.channels, self.width - 1, source.stride(0),
            self.history.stride(0), self.history.stride(1), 128, enable_fp_fusion=False,
        )

    def forward_and_commit(self, source, metadata, *, dynamic=None, addend0=None, addend1=None, out=None):
        """Fused single-launch forward and in-place history commit for single-token-per-request decode."""
        self._source(source)
        ds = self._dynamic_strides(source, dynamic)
        tokens, requests = source.shape[0], metadata.state_rows.numel()
        if tokens != requests:
            raise ValueError("fused decode convolution requires one token capacity per request row")
        output = self._prepare_residual_io(source, addend0, addend1, out)
        has_add0 = addend0 is not None
        has_add1 = addend1 is not None
        group = self.channels // self.dynamic_heads if self.dynamic_heads else 1
        ext = self._sm103_kernel(
            source,
            (metadata.starts, metadata.query_start_loc, metadata.state_rows, metadata.lengths),
            addend0=addend0,
            addend1=addend1,
            out=output,
        )
        if ext is not None:
            ext.launch_causal_conv_forward_commit_decode_pdl(
                source, self.weight, dynamic, self.history,
                metadata.starts, metadata.query_start_loc, metadata.state_rows, metadata.lengths,
                output, addend0, addend1, group, float(self.scale),
            )
            return output
        add0_buf = source if not has_add0 else addend0
        add1_buf = source if not has_add1 else addend1
        torch.library.wrap_triton(_forward_and_commit_decode)[(requests, triton.cdiv(self.channels, 128))](
            source, self.weight, dynamic, self.history, metadata.starts, metadata.query_start_loc,
            metadata.state_rows, metadata.lengths, output,
            add0_buf, add1_buf,
            tokens, requests, self.channels, self.width, source.stride(0), *self.weight.stride(),
            *ds, self.history.stride(0), self.history.stride(1), bool(self.dynamic_heads),
            group, self.scale, 128,
            has_add0, has_add1,
            enable_fp_fusion=False, launch_pdl=has_add0,
        )
        return output


def _pack_batched_static_descs(convolutions: tuple[PreparedCausalConvolution, ...], device: torch.device) -> torch.Tensor:
    packed = bytearray()
    for conv in convolutions:
        packed.extend(
            struct.pack(
                "<QIIII",
                int(conv.history.data_ptr()),
                int(conv.channels),
                int(conv.history.stride(0)),
                int(conv.history.stride(1)),
                0,
            )
        )
    cpu_tensor = torch.tensor(list(packed), dtype=torch.uint8).view(len(convolutions), 24).view(torch.int64)
    gpu_tensor = cpu_tensor.to(device=device).contiguous()
    try:
        from ignition.preparation.persistent import persistent_copy

        return persistent_copy(gpu_tensor)
    except Exception:
        return gpu_tensor


class PreparedBatchedCausalConvCommit:
    """Batched multi-layer history commit collapsing sequential ``_commit`` chains into one PDL launch."""

    def __init__(self, convolutions, *, kernel_cache=None):
        convs = tuple(convolutions)
        if not convs:
            raise ValueError("batched causal convolution commit requires at least one convolution")
        first = convs[0]
        self.device = first.history.device
        self.width = first.width
        self.length = self.width - 1
        for conv in convs:
            if not isinstance(conv, PreparedCausalConvolution):
                raise TypeError("batched causal convolution commit expects PreparedCausalConvolution instances")
            if conv.history.device != self.device or conv.width != self.width:
                raise ValueError("batched causal convolution commit requires matching device and kernel width")
        self.convolutions = convs
        self.use_sm103_cuda = (
            is_sm103(self.device)
            and self.length > 0
            and all(
                (conv.channels % 8) == 0
                and (conv.history.stride(0) % 8) == 0
                and (conv.history.stride(1) % 8) == 0
                and (conv.history.data_ptr() % 16) == 0
                for conv in convs
            )
        )
        self._sm103_ext = None
        self.static_descs = None
        if self.use_sm103_cuda:
            self._sm103_ext = prepare_sm103_seams(kernel_cache, device=self.device)
            self.static_descs = _pack_batched_static_descs(convs, self.device)

    def _can_use_sm103_cuda(self, items, metadata, counts) -> bool:
        if not self.use_sm103_cuda or self._sm103_ext is None or self.static_descs is None:
            return False
        if torch.compiler.is_compiling() or get_proxy_mode() is not None:
            return False
        if not _indices_ready((metadata.starts, metadata.query_start_loc, metadata.state_rows, counts)):
            return False
        tokens = items[0][1].shape[0]
        for prev, src in items:
            if (
                src.shape[0] != tokens
                or (src.stride(0) % 8) != 0
                or (src.data_ptr() % 16) != 0
                or (prev.data_ptr() % 16) != 0
            ):
                return False
        return True

    def __call__(self, items, metadata, *, counts=None):
        """Commit ``(previous, source)`` pairs matching the prepared convolution sequence."""
        if len(items) != len(self.convolutions):
            raise ValueError("batched causal convolution commit item count differs from the prepared convolutions")
        counts = metadata.lengths if counts is None else counts
        validate_commit_counts(counts, metadata, self.device)
        for conv, (prev, src) in zip(self.convolutions, items, strict=True):
            conv._source(src)
            if (
                prev.shape != (metadata.state_rows.numel(), conv.width - 1, conv.channels)
                or prev.dtype != torch.bfloat16
                or prev.device != self.device
                or not prev.is_contiguous()
            ):
                raise ValueError("convolution commit requires its matching contiguous raw-history snapshot")
        if self._can_use_sm103_cuda(items, metadata, counts):
            prev_list = [prev for prev, _ in items]
            x_list = [src for _, src in items]
            tokens = x_list[0].shape[0]
            self._sm103_ext.launch_causal_conv_batched_commit_pdl(
                self.static_descs,
                prev_list,
                x_list,
                metadata.starts,
                metadata.query_start_loc,
                metadata.state_rows,
                counts,
                tokens,
                self.length,
            )
            return
        for conv, (prev, src) in zip(self.convolutions, items, strict=True):
            conv.commit(prev, src, metadata, counts=counts)

    commit = __call__

    @staticmethod
    def commit_many(entries, metadata, *, counts=None, kernel_cache=None):
        """Stateless batched commit over ``(conv, previous, source)`` tuples."""
        entries = tuple(entries)
        if not entries:
            return
        first_conv = entries[0][0]
        device = first_conv.history.device
        width = first_conv.width
        counts = metadata.lengths if counts is None else counts
        validate_commit_counts(counts, metadata, device)
        tokens = entries[0][2].shape[0]
        can_batch = (
            is_sm103(device)
            and width > 1
            and not torch.compiler.is_compiling()
            and get_proxy_mode() is None
            and _indices_ready((metadata.starts, metadata.query_start_loc, metadata.state_rows, counts))
        )
        for conv, prev, src in entries:
            conv._source(src)
            if (
                prev.shape != (metadata.state_rows.numel(), conv.width - 1, conv.channels)
                or prev.dtype != torch.bfloat16
                or prev.device != src.device
                or not prev.is_contiguous()
            ):
                raise ValueError("convolution commit requires its matching contiguous raw-history snapshot")
            if (
                conv.history.device != device
                or conv.width != width
                or src.shape[0] != tokens
                or (conv.channels % 8) != 0
                or (src.stride(0) % 8) != 0
                or (conv.history.stride(0) % 8) != 0
                or (conv.history.stride(1) % 8) != 0
                or not _aligned_16(src)
                or not _aligned_16(prev)
                or not _aligned_16(conv.history)
            ):
                can_batch = False
        if can_batch and not torch.cuda.is_current_stream_capturing():
            ext = prepare_sm103_seams(kernel_cache, device=device)
            ext.launch_causal_conv_batched_commit_stateless_pdl(
                [prev for _, prev, _ in entries],
                [src for _, _, src in entries],
                [conv.history for conv, _, _ in entries],
                metadata.starts,
                metadata.query_start_loc,
                metadata.state_rows,
                counts,
                tokens,
                width - 1,
            )
            return
        for conv, prev, src in entries:
            conv.commit(prev, src, metadata, counts=counts)


def batched_commit_inplace(raw_slab, backing_bf16, offsets, metadata, counts, *, row_stride_elems):
    """Commit all width-4 convolutions in raw_slab [N, T, C] into backing_bf16 in one Triton launch."""
    if (raw_slab.ndim != 3 or raw_slab.dtype != torch.bfloat16 or not raw_slab.is_contiguous()
            or backing_bf16.ndim != 2 or backing_bf16.dtype != torch.bfloat16
            or not backing_bf16.is_contiguous() or backing_bf16.stride(0) != row_stride_elems):
        raise ValueError("batched_commit_inplace requires contiguous BF16 raw_slab and 2D backing matching row_stride_elems")
    n_convs, tokens, channels = raw_slab.shape
    if offsets.shape != (n_convs,) or offsets.dtype != torch.int64 or not offsets.is_contiguous():
        raise ValueError("batched_commit_inplace offsets must be contiguous int64 [n_convs]")
    validate_commit_counts(counts, metadata, raw_slab.device, "batched_commit_inplace counts must match request rows")
    block = 256 if channels >= 256 else 128
    torch.library.wrap_triton(_batched_commit_inplace)[(n_convs, counts.numel(), triton.cdiv(channels, block))](
        raw_slab, backing_bf16, offsets, metadata.starts, metadata.query_start_loc,
        metadata.state_rows, counts, tokens, channels, 3, row_stride_elems, block,
        enable_fp_fusion=False)
