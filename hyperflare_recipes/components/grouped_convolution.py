# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Block-local dynamic depthwise convolution and Qwen3 RMSNorm with explicit BF16 rounding."""

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from .linear import UnquantizedProjection, prepare_projection

_MAX_FUSED_NORM_HIDDEN = 8192


def _row_norm_launch_config(hidden: int) -> tuple[int, int]:
    block_h = max(64, triton.next_power_of_2(hidden))
    if block_h <= 256:
        return block_h, 2
    if block_h <= 1024:
        return block_h, 4
    if block_h <= 2048:
        return block_h, 8
    return block_h, 16


@triton.jit
def _round(value):
    return tl.inline_asm_elementwise("cvt.rn.bf16.f32 $0, $1;", constraints="=h,f", args=[value],
                                    dtype=tl.bfloat16, is_pure=True, pack=1)


@triton.jit
def _convolve(X, Delta, Base, Y, N: tl.constexpr, H: tl.constexpr, GROUP: tl.constexpr,
              WIDTH: tl.constexpr, TAPS: tl.constexpr, DS: tl.constexpr, SIDE: tl.constexpr,
              BLOCK: tl.constexpr):
    offset = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    row, feature = offset // H, offset % H
    valid = offset < N * H
    total = tl.full((BLOCK,), 0, tl.bfloat16)
    for tap in tl.static_range(TAPS):
        x = tl.load(X + offset - tap * H, valid & (row % WIDTH >= tap), other=0).to(tl.float32)
        delta = tl.load(Delta + row * DS + (SIDE * TAPS + tap) * (H // GROUP) + feature // GROUP,
                        valid, other=0).to(tl.float32)
        base = tl.load(Base + (SIDE * TAPS + tap) * H + feature, valid, other=0).to(tl.float32)
        coefficient = _round(base + delta)
        product = _round(coefficient.to(tl.float32) * x)
        total = _round(total.to(tl.float32) + product.to(tl.float32))
    tl.store(Y + offset, total, valid)


@triton.jit
def _convolve_2d(
    X, Delta, Base, Y,
    H: tl.constexpr, GROUP: tl.constexpr, WIDTH: tl.constexpr, TAPS: tl.constexpr,
    XS: tl.constexpr, DS: tl.constexpr, YS: tl.constexpr,
    SIDE: tl.constexpr, BLOCK_H: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.program_id(1) * BLOCK_H + tl.arange(0, BLOCK_H)
    valid = cols < H
    row_in_block = row % WIDTH
    delta_row = row * DS
    total = tl.zeros((BLOCK_H,), dtype=tl.bfloat16)
    for tap in tl.static_range(TAPS):
        x = tl.load(X + (row - tap) * XS + cols, mask=valid & (row_in_block >= tap), other=0).to(tl.float32)
        delta = tl.load(
            Delta + delta_row + (SIDE * TAPS + tap) * (H // GROUP) + cols // GROUP,
            mask=valid, other=0,
        ).to(tl.float32)
        base = tl.load(Base + (SIDE * TAPS + tap) * H + cols, mask=valid, other=0).to(tl.float32)
        coefficient = _round(base + delta)
        product = _round(coefficient.to(tl.float32) * x)
        total = product if tap == 0 else _round(total.to(tl.float32) + product.to(tl.float32))
    tl.store(Y + row * YS + cols, total, mask=valid)


@triton.jit
def _convolve_residual_norm(
    X, Delta, Base, Residual, Weight, Indices, OutResidual, OutNorm,
    N: tl.constexpr, H: tl.constexpr, GROUP: tl.constexpr, WIDTH: tl.constexpr, TAPS: tl.constexpr,
    XS: tl.constexpr, DS: tl.constexpr, RS: tl.constexpr, ORS: tl.constexpr, ONS: tl.constexpr,
    SIDE: tl.constexpr, EPS: tl.constexpr, BLOCK_H: tl.constexpr, INDEXED: tl.constexpr,
):
    out_row = tl.program_id(0)
    if INDEXED:
        src_row = tl.load(Indices + out_row).to(tl.int32)
        src_row = tl.where(src_row < 0, src_row + N, src_row)
    else:
        src_row = out_row
    cols = tl.arange(0, BLOCK_H)
    valid = cols < H
    row_in_block = src_row % WIDTH
    delta_row = src_row * DS
    total = tl.zeros((BLOCK_H,), dtype=tl.bfloat16)
    for tap in tl.static_range(TAPS):
        x = tl.load(
            X + (src_row - tap) * XS + cols,
            mask=valid & (row_in_block >= tap),
            other=0,
        ).to(tl.float32)
        delta = tl.load(
            Delta + delta_row + (SIDE * TAPS + tap) * (H // GROUP) + cols // GROUP,
            mask=valid,
            other=0,
        ).to(tl.float32)
        base = tl.load(Base + (SIDE * TAPS + tap) * H + cols, mask=valid, other=0).to(tl.float32)
        coefficient = _round(base + delta)
        product = _round(coefficient.to(tl.float32) * x)
        total = product if tap == 0 else _round(total.to(tl.float32) + product.to(tl.float32))
    res = tl.load(Residual + src_row * RS + cols, mask=valid, other=0).to(tl.float32)
    updated = _round(res + total.to(tl.float32))
    if not INDEXED:
        tl.store(OutResidual + out_row * ORS + cols, updated, mask=valid)
    u_f32 = tl.where(valid, updated.to(tl.float32), 0.0)
    sum_sq = tl.sum(u_f32 * u_f32, axis=0)
    inv = libdevice.rsqrt(tl.div_rn(sum_sq, float(H)) + EPS)
    normed = _round(u_f32 * inv)
    w = tl.load(Weight + cols, mask=valid, other=0).to(tl.float32)
    out = _round(w * normed.to(tl.float32))
    tl.store(OutNorm + out_row * ONS + cols, out, mask=valid)


@triton.jit
def _qwen3_rmsnorm(
    X, Weight, Indices, Out,
    N: tl.constexpr, H: tl.constexpr, XS: tl.constexpr, OS: tl.constexpr,
    EPS: tl.constexpr, BLOCK_H: tl.constexpr, INDEXED: tl.constexpr,
):
    out_row = tl.program_id(0)
    if INDEXED:
        src_row = tl.load(Indices + out_row).to(tl.int32)
        src_row = tl.where(src_row < 0, src_row + N, src_row)
    else:
        src_row = out_row
    cols = tl.arange(0, BLOCK_H)
    valid = cols < H
    x = tl.load(X + src_row * XS + cols, mask=valid, other=0).to(tl.float32)
    sum_sq = tl.sum(x * x, axis=0)
    inv = libdevice.rsqrt(tl.div_rn(sum_sq, float(H)) + EPS)
    normed = _round(x * inv)
    w = tl.load(Weight + cols, mask=valid, other=0).to(tl.float32)
    out = _round(w * normed.to(tl.float32))
    tl.store(Out + out_row * OS + cols, out, mask=valid)


def _valid_row_indices(indices: torch.Tensor | None, device: torch.device, hidden: int) -> bool:
    if indices is None:
        return True
    return (
        indices.is_cuda
        and indices.device == device
        and indices.ndim == 1
        and indices.numel() > 0
        and indices.dtype in (torch.int32, torch.int64)
        and indices.numel() * hidden < 2**31
    )


def can_qwen3_rmsnorm(source: torch.Tensor, weight: torch.Tensor, *, indices: torch.Tensor | None = None) -> bool:
    if (
        not source.is_cuda
        or source.dtype != torch.bfloat16
        or source.ndim != 2
        or source.stride(1) != 1
        or source.shape[0] <= 0
        or not weight.is_cuda
        or weight.device != source.device
        or weight.dtype != torch.bfloat16
        or not weight.is_contiguous()
        or weight.shape != (source.shape[1],)
        or not 0 < source.shape[1] <= _MAX_FUSED_NORM_HIDDEN
        or source.shape[0] * source.stride(0) >= 2**31
    ):
        return False
    return _valid_row_indices(indices, source.device, source.shape[1])


def qwen3_rmsnorm(source: torch.Tensor, weight: torch.Tensor, eps: float, *, indices: torch.Tensor | None = None):
    """Single-kernel BF16 RMSNorm matching Qwen3RMSNorm rounding (BF16 cast before weight multiply)."""
    if not can_qwen3_rmsnorm(source, weight, indices=indices):
        raise ValueError("qwen3_rmsnorm requires matching CUDA BF16 operands with hidden <= 8192")
    rows, hidden = source.shape
    block_h, num_warps = _row_norm_launch_config(hidden)
    indexed = indices is not None
    index_arg = indices.contiguous() if indexed else source
    out_rows = index_arg.numel() if indexed else rows
    output = torch.empty((out_rows, hidden), dtype=torch.bfloat16, device=source.device)
    torch.library.wrap_triton(_qwen3_rmsnorm)[(out_rows,)](
        source, weight, index_arg, output,
        rows if indexed else 0, hidden, source.stride(0), output.stride(0),
        float(eps), block_h, indexed, num_warps=num_warps,
    )
    return output


class PreparedGroupedConvolution:
    def __init__(self, source, weights, *, block_size, group_size, session, name, buffers, token_capacity=None,
                 runtime=None, coordinator=None, workspace=None):
        self.block_size, self.group_size = block_size, group_size
        self.base, self.tokens, self.hidden = weights["base"], *source.shape
        capacity = self.tokens if token_capacity is None else token_capacity
        if capacity < self.tokens:
            raise ValueError("dynamic convolution scratch capacity must cover its input rows")
        if self.base.ndim != 3 or self.base.shape[0] != 2 or self.base.shape[2] != self.hidden:
            raise ValueError("dynamic convolution requires two sides of hidden-width tap weights")
        self.taps = self.base.shape[1]
        if self.hidden % group_size or self.tokens % block_size or not 1 <= self.taps <= block_size:
            raise ValueError("dynamic convolution groups and blocks must divide their input extents")
        from hyperflare_recipes.components.muse_glimmer_kernels import (
            is_muse_glimmer_kernels_supported,
        )

        self._mg_conv_supported = (
            self.block_size == 16
            and self.group_size == 16
            and self.taps == 2
            and self.hidden * 2 <= 48 * 1024
            and is_muse_glimmer_kernels_supported(source.device)
        )
        channels = 2 * self.taps * self.hidden // group_size

        def ensure_buffer(key, width, dtype):
            if key not in buffers:
                buffers[key] = torch.zeros((capacity, width), dtype=dtype, device=source.device)
            elif buffers[key].ndim != 2 or buffers[key].shape[0] < self.tokens or buffers[key].shape[1] != width:
                raise ValueError(f"dynamic convolution buffer {key} must have shape (>= {self.tokens}, {width})")
            return buffers[key][:self.tokens]

        self.coefficients = ensure_buffer("coefficients", channels, torch.bfloat16)
        self.before = ensure_buffer("before", self.hidden, torch.bfloat16)
        self.after = ensure_buffer("after", self.hidden, torch.bfloat16)
        self.gather = None
        local = self.coefficients
        if runtime is not None:
            from hyperflare_recipes.components.collectives import PreparedChunkedAllGather

            if channels % runtime.world_size:
                raise ValueError("dynamic convolution channels must be divisible by tensor-parallel world size")
            local = ensure_buffer("local_coefficients", channels // runtime.world_size, source.dtype)
            self.gather = PreparedChunkedAllGather(local, self.coefficients, runtime=runtime,
                session=session, coordinator=coordinator, name=name + ".gather")
        if isinstance(weights["projection"], torch.Tensor):
            self.project = UnquantizedProjection(source, weights["projection"], local,
                                                 session=session, name=name + ".coefficients")
        else:
            self.project = prepare_projection(source, weights["projection"], local,
                                              session=session, name=name + ".coefficients",
                                              activation_mode="auto", workspace=workspace)
        self._functional_layout = None

    def functional(self, *, session):
        """Return convolution outputs as local values while retaining weights and its prepared plan."""
        if self._functional_layout is None:
            self._functional_layout = (tuple(self.coefficients.shape), self.coefficients.stride(),
                                       self.coefficients.dtype, tuple(self.before.shape), self.before.stride(),
                                       self.before.dtype)
            self.project.functional(session=session)
            if self.gather is not None:
                self.gather.functional(session=session)
            self.coefficients = self.before = self.after = None
        return self

    def convolve(self, source, side, output=None, coefficients=None):
        functional = self._functional_layout is not None
        coefficients = self.coefficients if coefficients is None else coefficients
        if output is None:
            if functional:
                _, _, _, shape, stride, dtype = self._functional_layout
                output = torch.empty_strided(shape, stride, dtype=dtype, device=source.device)
            else:
                output = self.before if side == 0 else self.after
        tokens = source.shape[0]
        if (tokens > 0 and source.is_cuda and coefficients.is_cuda and self.base.is_cuda
                and source.device == output.device == coefficients.device == self.base.device
                and source.dtype == torch.bfloat16 and output.dtype == torch.bfloat16
                and coefficients.dtype == torch.bfloat16 and self.base.dtype == torch.bfloat16
                and source.stride(1) == 1 and output.stride(1) == 1 and coefficients.stride(1) == 1
                and self.base.is_contiguous()
                and tokens * max(source.stride(0), output.stride(0), coefficients.stride(0)) < 2**31):
            block_h = 256 if tokens * triton.cdiv(self.hidden, 512) < 128 else 512
            torch.library.wrap_triton(_convolve_2d)[(tokens, triton.cdiv(self.hidden, block_h))](
                source, coefficients, self.base, output, self.hidden, self.group_size,
                self.block_size, self.taps, source.stride(0), coefficients.stride(0), output.stride(0),
                side, block_h, num_warps=4)
            return output
        torch.library.wrap_triton(_convolve)[(triton.cdiv(source.numel(), 256),)](
            source, coefficients, self.base, output, tokens, self.hidden, self.group_size,
            self.block_size, self.taps, coefficients.stride(0), side, 256)
        return output

    def can_fuse_residual_norm(self, source, coefficients, residual, weight, *, indices=None):
        channels = 2 * self.taps * (self.hidden // self.group_size)
        if not (
            self._functional_layout is not None
            and source.is_cuda
            and coefficients.is_cuda
            and residual.is_cuda
            and self.base.is_cuda
            and weight.is_cuda
            and source.device == coefficients.device == residual.device == self.base.device == weight.device
            and source.dtype == torch.bfloat16
            and coefficients.dtype == torch.bfloat16
            and residual.dtype == torch.bfloat16
            and self.base.dtype == torch.bfloat16
            and weight.dtype == torch.bfloat16
            and source.ndim == 2
            and source.shape[0] > 0
            and residual.shape == source.shape
            and coefficients.ndim == 2
            and coefficients.shape[0] == source.shape[0]
            and coefficients.shape[1] >= channels
            and source.shape[1] == self.hidden
            and weight.shape == (self.hidden,)
            and source.stride(1) == 1
            and coefficients.stride(1) == 1
            and residual.stride(1) == 1
            and self.base.is_contiguous()
            and weight.is_contiguous()
            and 0 < self.hidden <= _MAX_FUSED_NORM_HIDDEN
            and source.shape[0] * max(source.stride(0), coefficients.stride(0), residual.stride(0), self.hidden) < 2**31
        ):
            return False
        return _valid_row_indices(indices, source.device, self.hidden)

    def finish_residual_norm(self, source, coefficients, residual, weight, eps, *, indices=None):
        """Fuse finish (side=1) convolution, BF16 residual add, and Qwen3RMSNorm into one launch.

        When ``indices`` is supplied, gathers the selected rows during the fused pass and returns
        only the normalized output without materializing the unused residual matrix.
        """
        if not self.can_fuse_residual_norm(source, coefficients, residual, weight, indices=indices):
            raise ValueError("fused convolution residual normalization requires functional CUDA BF16 operands with hidden <= 8192")
        tokens = source.shape[0]
        if (
            indices is None
            and self._mg_conv_supported
            and tokens % 16 == 0
            and coefficients.shape[1] == 4 * (self.hidden // 16)
            and source.is_contiguous()
            and coefficients.is_contiguous()
            and residual.is_contiguous()
        ):
            from hyperflare_recipes.components.muse_glimmer_kernels import (
                op_dflash2_dyn_conv2_res_norm,
            )

            batch = tokens // 16
            out_r3, out_n3 = op_dflash2_dyn_conv2_res_norm(
                source.view(batch, 16, self.hidden),
                coefficients,
                self.base.view(4, self.hidden),
                residual.view(batch, 16, self.hidden),
                weight,
                float(eps),
            )
            return out_r3.view(tokens, self.hidden), out_n3.view(tokens, self.hidden)
        block_h, num_warps = _row_norm_launch_config(self.hidden)
        indexed = indices is not None
        index_arg = indices.contiguous() if indexed else source
        out_rows = index_arg.numel() if indexed else tokens
        out_residual = (
            torch.empty((0,), dtype=torch.bfloat16, device=source.device)
            if indexed
            else torch.empty((tokens, self.hidden), dtype=torch.bfloat16, device=source.device)
        )
        out_norm = torch.empty((out_rows, self.hidden), dtype=torch.bfloat16, device=source.device)
        out_residual_stride = 0 if indexed else out_residual.stride(0)
        torch.library.wrap_triton(_convolve_residual_norm)[(out_rows,)](
            source, coefficients, self.base, residual, weight, index_arg, out_residual, out_norm,
            tokens if indexed else 0, self.hidden, self.group_size, self.block_size, self.taps,
            source.stride(0), coefficients.stride(0), residual.stride(0),
            out_residual_stride, out_norm.stride(0),
            1, float(eps), block_h, indexed, num_warps=num_warps,
        )
        return out_norm if indexed else (out_residual, out_norm)

    def prepare(self, source):
        local = self.project(source)
        coefficients = local if self.gather is None else self.gather(local)
        before = self.convolve(source, 0, coefficients=coefficients)
        return (before, coefficients) if self._functional_layout is not None else before

    def finish(self, source, coefficients=None):
        if self._functional_layout is None:
            return self.convolve(source, 1, self.after)
        return self.convolve(source, 1, coefficients=coefficients)
