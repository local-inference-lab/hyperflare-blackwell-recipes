# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Prepared per-cycle loop damping gate and residual blend for GLM-5.4."""

from __future__ import annotations

import contextlib
import math
import struct

import torch
import triton
import triton.language as tl
from torch._subclasses.fake_tensor import FakeTensor, FakeTensorMode, is_fake
from torch._subclasses.functional_tensor import FunctionalTensor
from torch.fx.experimental.proxy_tensor import get_proxy_mode
from torch.utils._python_dispatch import _get_current_dispatch_mode_stack

from ignition.preparation.tensor_metadata import record_numeric_tensor
from ignition.preparation.triton import warmup_triton


# PyTorch F.rms_norm accumulates BF16 inputs in FP32 and defaults eps to finfo(float32).eps.
DEFAULT_LOOP_GATE_EPS: float = float(torch.finfo(torch.float32).eps)
_MIN_POS_F32: float = float(struct.unpack("f", struct.pack("I", 1))[0])
_MAX_F32: float = float(torch.finfo(torch.float32).max)

_BLOCK_D: int = 1024
_MAX_TOKENS: int = (1 << 31) - 1
_MAX_GRID_Y: int = 65535
_MAX_HIDDEN_SIZE: int = _MAX_GRID_Y * _BLOCK_D
# Key order matches ignition.preparation.triton._launch_options so warmup and runtime share one cache key.
_LAUNCH_OPTIONS: dict[str, int | bool] = {
    "BLOCK_D": _BLOCK_D,
    "enable_fp_fusion": False,
    "num_warps": 4,
    "num_ctas": 1,
    "num_stages": 3,
}

_BETA_POINTER_PARAMS: tuple[str, ...] = (
    "cycle_input_ptr",
    "weight_ptr",
    "bias_ptr",
    "out_beta_ptr",
)
_RESIDUAL_POINTER_PARAMS: tuple[str, ...] = (
    "cycle_input_ptr",
    "cycle_output_ptr",
    "beta_ptr",
    "out_ptr",
)


@triton.jit(
    do_not_specialize=("stride_in_row", "stride_out_row", "hidden_size", "eps"),
    do_not_specialize_on_alignment=_BETA_POINTER_PARAMS,
)
def _loop_gate_beta_kernel(
    cycle_input_ptr,
    weight_ptr,
    bias_ptr,
    out_beta_ptr,
    stride_in_row,
    stride_out_row,
    hidden_size,
    eps,
    BLOCK_D: tl.constexpr,
):
    """Fuse weightless RMSNorm, scalar gate projection, and sigmoid into one pass per token."""
    row = tl.program_id(0).to(tl.int64)
    row_base = cycle_input_ptr + row * stride_in_row
    cols = tl.arange(0, BLOCK_D)

    acc_sq = tl.zeros((BLOCK_D,), dtype=tl.float32)
    acc_xw = tl.zeros((BLOCK_D,), dtype=tl.float32)
    for d in range(0, hidden_size, BLOCK_D):
        offs = d + cols
        mask = offs < hidden_size
        x = tl.load(
            row_base + offs,
            mask=mask,
            other=0.0,
            eviction_policy="evict_first",
        ).to(tl.float32)
        w = tl.load(weight_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        acc_sq += x * x
        acc_xw += x * w

    sum_sq = tl.sum(acc_sq, axis=0)
    sum_xw = tl.sum(acc_xw, axis=0)
    rstd = tl.rsqrt(sum_sq / hidden_size + eps)
    dot = sum_xw * rstd
    # Guard NaN dot products from poisoned inactive rows so beta stays finite.
    safe_dot = tl.where(dot == dot, dot, 0.0)
    bias = tl.load(bias_ptr).to(tl.float32)
    beta = tl.sigmoid(safe_dot + bias)
    tl.store(
        out_beta_ptr + row * stride_out_row,
        beta.to(out_beta_ptr.dtype.element_ty),
    )


@triton.jit(
    do_not_specialize=(
        "stride_in_row",
        "stride_out_in_row",
        "stride_beta_row",
        "stride_dst_row",
        "hidden_size",
    ),
    do_not_specialize_on_alignment=_RESIDUAL_POINTER_PARAMS,
)
def _loop_damp_residual_kernel(
    cycle_input_ptr,
    cycle_output_ptr,
    beta_ptr,
    out_ptr,
    stride_in_row,
    stride_out_in_row,
    stride_beta_row,
    stride_dst_row,
    hidden_size,
    BLOCK_D: tl.constexpr,
):
    """Blend cycle_input + beta * (cycle_output - cycle_input) in FP32 and store BF16."""
    row = tl.program_id(0).to(tl.int64)
    tile = tl.program_id(1).to(tl.int64)
    cols = tile * BLOCK_D + tl.arange(0, BLOCK_D)
    mask = cols < hidden_size

    x_in = tl.load(
        cycle_input_ptr + row * stride_in_row + cols,
        mask=mask,
        other=0.0,
        eviction_policy="evict_first",
    ).to(tl.float32)
    x_out = tl.load(
        cycle_output_ptr + row * stride_out_in_row + cols,
        mask=mask,
        other=0.0,
        eviction_policy="evict_first",
    ).to(tl.float32)
    beta = tl.load(beta_ptr + row * stride_beta_row).to(tl.float32)

    blended = x_in + beta * (x_out - x_in)
    # Endpoints avoid 0 * inf or inf - inf NaNs when beta is exactly 0 or 1.
    blended = tl.where(beta == 0.0, x_in, tl.where(beta == 1.0, x_out, blended))
    tl.store(
        out_ptr + row * stride_dst_row + cols,
        blended.to(tl.bfloat16),
        mask=mask,
    )


@triton.jit(
    do_not_specialize=("stride_out_row", "eps"),
    do_not_specialize_on_alignment=("bias_ptr", "out_beta_ptr"),
)
def _loop_gate_beta_aligned_kernel(
    cycle_input_ptr,
    weight_ptr,
    bias_ptr,
    out_beta_ptr,
    stride_in_row,
    stride_out_row,
    hidden_size,
    eps,
    BLOCK_D: tl.constexpr,
):
    """16-byte aligned vectorized fast path for loop gate beta."""
    row = tl.program_id(0).to(tl.int64)
    row_base = cycle_input_ptr + row * stride_in_row
    cols = tl.arange(0, BLOCK_D)

    acc_sq = tl.zeros((BLOCK_D,), dtype=tl.float32)
    acc_xw = tl.zeros((BLOCK_D,), dtype=tl.float32)
    for d in range(0, hidden_size, BLOCK_D):
        offs = d + cols
        mask = offs < hidden_size
        x = tl.load(
            row_base + offs,
            mask=mask,
            other=0.0,
            eviction_policy="evict_first",
        ).to(tl.float32)
        w = tl.load(weight_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        acc_sq += x * x
        acc_xw += x * w

    sum_sq = tl.sum(acc_sq, axis=0)
    sum_xw = tl.sum(acc_xw, axis=0)
    rstd = tl.rsqrt(sum_sq / hidden_size + eps)
    dot = sum_xw * rstd
    safe_dot = tl.where(dot == dot, dot, 0.0)
    bias = tl.load(bias_ptr).to(tl.float32)
    beta = tl.sigmoid(safe_dot + bias)
    tl.store(
        out_beta_ptr + row * stride_out_row,
        beta.to(out_beta_ptr.dtype.element_ty),
    )


@triton.jit(
    do_not_specialize=("stride_beta_row",),
    do_not_specialize_on_alignment=("beta_ptr",),
)
def _loop_damp_residual_aligned_kernel(
    cycle_input_ptr,
    cycle_output_ptr,
    beta_ptr,
    out_ptr,
    stride_in_row,
    stride_out_in_row,
    stride_beta_row,
    stride_dst_row,
    hidden_size,
    BLOCK_D: tl.constexpr,
):
    """16-byte aligned vectorized fast path for loop damp residual blend."""
    row = tl.program_id(0).to(tl.int64)
    tile = tl.program_id(1).to(tl.int64)
    cols = tile * BLOCK_D + tl.arange(0, BLOCK_D)
    mask = cols < hidden_size

    x_in = tl.load(
        cycle_input_ptr + row * stride_in_row + cols,
        mask=mask,
        other=0.0,
        eviction_policy="evict_first",
    ).to(tl.float32)
    x_out = tl.load(
        cycle_output_ptr + row * stride_out_in_row + cols,
        mask=mask,
        other=0.0,
        eviction_policy="evict_first",
    ).to(tl.float32)
    beta = tl.load(beta_ptr + row * stride_beta_row).to(tl.float32)

    blended = x_in + beta * (x_out - x_in)
    blended = tl.where(beta == 0.0, x_in, tl.where(beta == 1.0, x_out, blended))
    tl.store(
        out_ptr + row * stride_dst_row + cols,
        blended.to(tl.bfloat16),
        mask=mask,
    )


def _is_aligned_bf16_tensor(tensor: torch.Tensor) -> bool:
    """Return True when a concrete BF16 tensor satisfies 16-byte pointer and 16-element row-stride alignment."""
    if tensor.data_ptr() % 16 != 0:
        return False
    if tensor.ndim == 2 and tensor.stride(0) % 16 != 0:
        return False
    return True


def _use_aligned_beta(cycle_input: torch.Tensor, weight: torch.Tensor, hidden_size: int) -> bool:
    return (
        hidden_size % 16 == 0
        and _is_aligned_bf16_tensor(cycle_input)
        and _is_aligned_bf16_tensor(weight)
    )


def _use_aligned_residual(
    cycle_input: torch.Tensor,
    cycle_output: torch.Tensor,
    out: torch.Tensor,
    hidden_size: int,
) -> bool:
    return (
        hidden_size % 16 == 0
        and _is_aligned_bf16_tensor(cycle_input)
        and _is_aligned_bf16_tensor(cycle_output)
        and _is_aligned_bf16_tensor(out)
    )


def _cuda_is_available() -> bool:
    return bool(torch.cuda.is_available())


@torch.compiler.assume_constant_result
def _has_cuda_device(device_index: int | None) -> bool:
    if not _cuda_is_available():
        return False
    count = int(torch.cuda.device_count())
    if count <= 0:
        return False
    if device_index is None:
        return True
    return 0 <= device_index < count


def _launch_device_context(device: torch.device):
    if device.type == "cuda" and _has_cuda_device(device.index):
        return torch.cuda.device(device)
    return contextlib.nullcontext()


def _unwrap_tensor(tensor: torch.Tensor, *, in_fake_kernel: bool = False) -> torch.Tensor:
    if not in_fake_kernel and torch.compiler.is_compiling():
        return tensor
    while isinstance(tensor, FunctionalTensor):
        tensor = FunctionalTensor.from_functional(tensor)
    return tensor


def _is_fake_tensor(tensor: torch.Tensor, *, in_fake_kernel: bool = False) -> bool:
    if not in_fake_kernel and torch.compiler.is_compiling():
        return False
    raw = _unwrap_tensor(tensor, in_fake_kernel=in_fake_kernel)
    return isinstance(raw, FakeTensor) or is_fake(raw)


def _has_concrete_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _can_inspect_storage(*tensors: torch.Tensor, in_fake_kernel: bool = False) -> bool:
    if not in_fake_kernel and torch.compiler.is_compiling():
        return False
    any_fake = any(_is_fake_tensor(t, in_fake_kernel=in_fake_kernel) for t in tensors)
    if any_fake:
        if not all(_is_fake_tensor(t, in_fake_kernel=in_fake_kernel) for t in tensors):
            return False
        for t in tensors:
            raw = _unwrap_tensor(t, in_fake_kernel=in_fake_kernel)
            if not _has_concrete_int(raw.storage_offset()):
                return False
            if any(not _has_concrete_int(s) for s in raw.shape):
                return False
            if any(not _has_concrete_int(s) for s in raw.stride()):
                return False
        return True
    return get_proxy_mode() is None


def _active_fake_mode() -> FakeTensorMode | None:
    for mode in reversed(_get_current_dispatch_mode_stack()):
        if isinstance(mode, FakeTensorMode):
            return mode
    return None


def _check_fake_modes_for_allocation(context: str, source: torch.Tensor) -> None:
    if torch.compiler.is_compiling():
        return
    raw = _unwrap_tensor(source)
    active_mode = _active_fake_mode()
    if _is_fake_tensor(raw):
        source_mode = getattr(raw, "fake_mode", None)
        if active_mode is not source_mode:
            raise ValueError(f"{context} operands must share the same FakeTensorMode")
    elif active_mode is not None and not getattr(active_mode, "allow_non_fake_inputs", False):
        raise ValueError(f"{context} operands must share the same FakeTensorMode")


def _check_fake_modes(context: str, *tensors: object) -> None:
    if torch.compiler.is_compiling():
        return
    fake_modes = set()
    has_concrete = False
    for tensor in tensors:
        if not isinstance(tensor, torch.Tensor):
            continue
        raw = _unwrap_tensor(tensor)
        if _is_fake_tensor(raw):
            fake_modes.add(getattr(raw, "fake_mode", None))
        else:
            has_concrete = True
    if not fake_modes:
        return
    if len(fake_modes) > 1:
        raise ValueError(f"{context} operands must share the same FakeTensorMode")
    if has_concrete:
        fake_mode = next(iter(fake_modes))
        active_mode = _active_fake_mode()
        if active_mode is not fake_mode or not getattr(fake_mode, "allow_non_fake_inputs", False):
            raise ValueError(f"{context} operands must share the same FakeTensorMode")


def _has_valid_2d_overlap_layout(tensor: object) -> bool:
    if not isinstance(tensor, torch.Tensor):
        return False
    raw = _unwrap_tensor(tensor)
    if raw.layout != torch.strided or raw.is_nested:
        return False
    if not torch.compiler.is_compiling() and (raw.is_neg() or raw.is_conj()):
        return False
    return raw.ndim == 2 and raw.stride(1) == 1 and raw.stride(0) >= 0


def _is_eager_identical_view(dst: object, src: object) -> bool:
    if not (isinstance(dst, torch.Tensor) and isinstance(src, torch.Tensor)):
        return False
    d_raw = _unwrap_tensor(dst)
    s_raw = _unwrap_tensor(src)
    if (
        d_raw.layout != torch.strided
        or d_raw.is_nested
        or s_raw.layout != torch.strided
        or s_raw.is_nested
        or d_raw.is_neg()
        or d_raw.is_conj()
        or s_raw.is_neg()
        or s_raw.is_conj()
    ):
        return False
    if dst is src:
        return True
    if torch.is_grad_enabled() and dst.requires_grad:
        return False
    return _can_inspect_storage(dst, src) and _identical_view(dst, src)


def _check_tensor_hygiene(
    tensor: object,
    name: str,
    context: str,
    *,
    allow_fake: bool = True,
) -> torch.Tensor:
    if not isinstance(tensor, torch.Tensor):
        raise TypeError(f"{context} {name} must be a torch.Tensor, got {type(tensor).__name__}")
    raw = _unwrap_tensor(tensor)
    if raw.layout != torch.strided or raw.is_nested:
        raise ValueError(f"{context} {name} must be a strided non-nested tensor")
    if not torch.compiler.is_compiling():
        if raw.is_neg() or raw.is_conj():
            raise ValueError(f"{context} {name} cannot be a negated or conjugated view")
    is_fake_t = _is_fake_tensor(raw)
    if is_fake_t and not allow_fake:
        raise ValueError(f"{context} {name} cannot be a FakeTensor during concrete kernel launch")
    if not is_fake_t and not torch.compiler.is_compiling() and get_proxy_mode() is None:
        if raw.numel() > 0 and raw.data_ptr() % raw.element_size() != 0:
            raise ValueError(
                f"{context} {name} data pointer must be {raw.element_size()}-byte aligned"
            )
    return tensor


def _row_byte_layout(
    tensor: torch.Tensor, *, in_fake_kernel: bool = False
) -> tuple[int, int, int, int] | None:
    """Return ``(base_ptr, rows, row_stride_bytes, row_width_bytes)`` for 1D/2D unit-inner-stride tensors."""
    raw = _unwrap_tensor(tensor, in_fake_kernel=in_fake_kernel)
    if raw.numel() == 0:
        return None
    esize = raw.element_size()
    base = (
        int(raw.storage_offset()) * esize
        if _is_fake_tensor(raw, in_fake_kernel=in_fake_kernel)
        else raw.data_ptr()
    )
    if raw.ndim == 1:
        if raw.stride(0) != 1 and raw.shape[0] > 1:
            raise ValueError("unexpected non-contiguous 1D layout")
        return base, 1, 0, int(raw.shape[0]) * esize
    if raw.ndim == 2:
        rows, cols = int(raw.shape[0]), int(raw.shape[1])
        s0, s1 = int(raw.stride(0)), int(raw.stride(1))
        if (cols > 1 and s1 != 1) or s0 < 0:
            raise ValueError("unexpected 2D layout for overlap check")
        width_bytes = cols * esize
        if rows == 1:
            return base, 1, 0, width_bytes
        if s0 == 0:
            return base, 1, 0, width_bytes
        stride_bytes = s0 * esize
        if stride_bytes <= width_bytes:
            return base, 1, 0, (rows - 1) * stride_bytes + width_bytes
        return base, rows, stride_bytes, width_bytes
    raise ValueError(f"unsupported tensor rank {raw.ndim} for overlap check")


def _dense_overlaps_strided(
    dense_lo: int,
    dense_hi: int,
    base: int,
    rows: int,
    stride: int,
    width: int,
) -> bool:
    if dense_hi <= base:
        return False
    last_hi = base + (rows - 1) * stride + width
    if dense_lo >= last_hi:
        return False
    # First row i with base + i * stride + width > dense_lo:
    # i * stride >= dense_lo - base - width + 1
    num = dense_lo - base - width + 1
    first_row = 0 if num <= 0 else (num + stride - 1) // stride
    if first_row >= rows:
        return False
    row_lo = base + first_row * stride
    return row_lo < dense_hi


def _layouts_overlap(
    left: tuple[int, int, int, int] | None,
    right: tuple[int, int, int, int] | None,
) -> bool:
    if left is None or right is None:
        return False
    a_base, a_rows, a_stride, a_width = left
    b_base, b_rows, b_stride, b_width = right
    a_hi = a_base + (a_rows - 1) * a_stride + a_width
    b_hi = b_base + (b_rows - 1) * b_stride + b_width
    if a_base >= b_hi or b_base >= a_hi:
        return False
    if a_rows == 1 and b_rows == 1:
        return True
    if a_rows == 1:
        return _dense_overlaps_strided(a_base, a_hi, b_base, b_rows, b_stride, b_width)
    if b_rows == 1:
        return _dense_overlaps_strided(b_base, b_hi, a_base, a_rows, a_stride, a_width)
    # Both tensors have rows > 1 and stride > width.
    if a_stride == b_stride:
        stride = a_stride
        # Intervals [a_base + i*S, a_base + i*S + a_width) and [b_base + j*S, b_base + j*S + b_width)
        # overlap iff there exist valid (i, j) with -a_width < (a_base - b_base) + (i - j)*S < b_width.
        diff = a_base - b_base
        min_k = ((-a_width - diff) // stride) + 1
        max_k = (b_width - diff - 1) // stride
        # Valid k = i - j ranges in [-(b_rows - 1), a_rows - 1].
        lo_k = max(min_k, -(b_rows - 1))
        hi_k = min(max_k, a_rows - 1)
        return lo_k <= hi_k
    # Iterate over the overlapping row slice of whichever tensor has fewer rows.
    if a_rows > b_rows:
        a_base, a_rows, a_stride, a_width, b_base, b_rows, b_stride, b_width = (
            b_base,
            b_rows,
            b_stride,
            b_width,
            a_base,
            a_rows,
            a_stride,
            a_width,
        )
        a_hi = a_base + (a_rows - 1) * a_stride + a_width
        b_hi = b_base + (b_rows - 1) * b_stride + b_width
    start_num = b_base - a_base - a_width + 1
    row_start = 0 if start_num <= 0 else (start_num + a_stride - 1) // a_stride
    row_end = min(a_rows, (b_hi - 1 - a_base) // a_stride + 1)
    for row_idx in range(row_start, row_end):
        r_lo = a_base + row_idx * a_stride
        if _dense_overlaps_strided(r_lo, r_lo + a_width, b_base, b_rows, b_stride, b_width):
            return True
    return False


def _spans_overlap(
    left: torch.Tensor, right: torch.Tensor, *, in_fake_kernel: bool = False
) -> bool:
    if left.device != right.device or left.numel() == 0 or right.numel() == 0:
        return False
    l_raw = _unwrap_tensor(left, in_fake_kernel=in_fake_kernel)
    r_raw = _unwrap_tensor(right, in_fake_kernel=in_fake_kernel)
    if _is_fake_tensor(l_raw, in_fake_kernel=in_fake_kernel) or _is_fake_tensor(
        r_raw, in_fake_kernel=in_fake_kernel
    ):
        if not (
            _is_fake_tensor(l_raw, in_fake_kernel=in_fake_kernel)
            and _is_fake_tensor(r_raw, in_fake_kernel=in_fake_kernel)
        ):
            return False
        if l_raw.untyped_storage() is not r_raw.untyped_storage():
            return False
    return _layouts_overlap(
        _row_byte_layout(l_raw, in_fake_kernel=in_fake_kernel),
        _row_byte_layout(r_raw, in_fake_kernel=in_fake_kernel),
    )


def _effective_strides(tensor: torch.Tensor, *, in_fake_kernel: bool = False) -> tuple[int, ...]:
    raw = _unwrap_tensor(tensor, in_fake_kernel=in_fake_kernel)
    return tuple(
        0 if size <= 1 else int(stride)
        for size, stride in zip(raw.shape, raw.stride())
    )


def _identical_view(
    left: torch.Tensor, right: torch.Tensor, *, in_fake_kernel: bool = False
) -> bool:
    l_raw = _unwrap_tensor(left, in_fake_kernel=in_fake_kernel)
    r_raw = _unwrap_tensor(right, in_fake_kernel=in_fake_kernel)
    if (
        l_raw.device != r_raw.device
        or l_raw.dtype != r_raw.dtype
        or l_raw.shape != r_raw.shape
        or _effective_strides(l_raw, in_fake_kernel=in_fake_kernel)
        != _effective_strides(r_raw, in_fake_kernel=in_fake_kernel)
    ):
        return False
    if _is_fake_tensor(l_raw, in_fake_kernel=in_fake_kernel) or _is_fake_tensor(
        r_raw, in_fake_kernel=in_fake_kernel
    ):
        return (
            _is_fake_tensor(l_raw, in_fake_kernel=in_fake_kernel)
            and _is_fake_tensor(r_raw, in_fake_kernel=in_fake_kernel)
            and l_raw.untyped_storage() is r_raw.untyped_storage()
            and int(l_raw.storage_offset()) == int(r_raw.storage_offset())
        )
    return l_raw.data_ptr() == r_raw.data_ptr()


def _validate_eps(eps: float | None) -> float:
    resolved = DEFAULT_LOOP_GATE_EPS if eps is None else eps
    if isinstance(resolved, bool) or not isinstance(resolved, (int, float)):
        raise ValueError(f"loop gate eps must be a finite positive float, got {eps!r}")
    try:
        value = float(resolved)
    except OverflowError as exc:
        raise ValueError(f"loop gate eps must be a finite positive float, got {eps!r}") from exc
    if not math.isfinite(value) or value <= 0.0:
        raise ValueError(f"loop gate eps must be a finite positive float, got {eps!r}")
    try:
        f32_value = struct.unpack("f", struct.pack("f", value))[0]
    except OverflowError as exc:
        raise ValueError(
            f"loop gate eps must be representable as a finite positive float32, got {eps!r}"
        ) from exc
    if not math.isfinite(f32_value) or f32_value <= 0.0:
        raise ValueError(
            f"loop gate eps must be representable as a finite positive float32, got {eps!r}"
        )
    return value


def _resolve_eps_for_dispatch(eps: float | None) -> float:
    if eps is None:
        return DEFAULT_LOOP_GATE_EPS
    if (
        isinstance(eps, (int, float))
        and not isinstance(eps, bool)
        and _MIN_POS_F32 <= eps <= _MAX_F32
    ):
        return float(eps)
    return _validate_eps(eps)


def _validate_grid_limits(tokens: int, hidden_size: int, context: str) -> None:
    if tokens < 0 or tokens > _MAX_TOKENS:
        raise ValueError(f"{context} tokens must be in [0, {_MAX_TOKENS}], got {tokens}")
    if hidden_size <= 0 or hidden_size > _MAX_HIDDEN_SIZE:
        raise ValueError(
            f"{context} hidden_size must be in [1, {_MAX_HIDDEN_SIZE}], got {hidden_size}"
        )


def _validate_writable_2d_rows(
    tensor: torch.Tensor,
    tokens: int,
    hidden_size: int,
    name: str,
    context: str,
) -> None:
    if tensor.stride(0) < 0:
        raise ValueError(f"{context} {name} cannot have a negative row stride")
    if tokens > 1 and int(tensor.stride(0)) < hidden_size:
        raise ValueError(
            f"{context} writable {name} rows cannot self-overlap "
            f"(stride(0)={tensor.stride(0)} < hidden_size={hidden_size})"
        )


def _validate_2d_bf16_cycle_input(
    cycle_input: object,
    context: str,
    *,
    allow_fake: bool = True,
) -> tuple[int, int]:
    tensor = _check_tensor_hygiene(cycle_input, "cycle_input", context, allow_fake=allow_fake)
    if (
        tensor.ndim != 2
        or tensor.dtype != torch.bfloat16
        or tensor.stride(1) != 1
        or tensor.stride(0) < 0
    ):
        raise ValueError(
            f"{context} cycle_input must be a 2D BF16 tensor [tokens, hidden_size] with unit inner stride"
        )
    tokens, hidden_size = int(tensor.shape[0]), int(tensor.shape[1])
    _validate_grid_limits(tokens, hidden_size, context)
    if tensor.device.type != "cuda":
        raise ValueError(f"{context} requires CUDA tensors, got {tensor.device}")
    return tokens, hidden_size


def _check_beta_allocation_compat(
    cycle_input: torch.Tensor,
    weight: object,
    bias: object,
    hidden_size: int,
) -> None:
    _check_tensor_hygiene(weight, "weight", "loop gate", allow_fake=True)
    _check_tensor_hygiene(bias, "bias", "loop gate", allow_fake=True)
    if (
        weight.shape not in ((1, hidden_size), (hidden_size,))
        or weight.dtype != torch.bfloat16
        or not weight.is_contiguous()
    ):
        raise ValueError(
            f"loop gate weight must be contiguous BF16 [1, {hidden_size}] or [{hidden_size}], "
            f"got {tuple(weight.shape)} {weight.dtype}"
        )
    if bias.shape != (1,) or bias.dtype != torch.bfloat16 or not bias.is_contiguous():
        raise ValueError(
            f"loop gate bias must be contiguous BF16 [1], got {tuple(bias.shape)} {bias.dtype}"
        )
    if not (cycle_input.device == weight.device == bias.device):
        raise ValueError("loop gate operands must reside on the same CUDA device")


def _check_residual_allocation_compat(
    cycle_input: torch.Tensor,
    cycle_output: object,
    beta: object,
    tokens: int,
    hidden_size: int,
) -> None:
    _check_tensor_hygiene(cycle_output, "cycle_output", "loop damp residual", allow_fake=True)
    _check_tensor_hygiene(beta, "beta", "loop damp residual", allow_fake=True)
    if (
        cycle_output.shape != (tokens, hidden_size)
        or cycle_output.dtype != torch.bfloat16
        or cycle_output.stride(1) != 1
        or cycle_output.stride(0) < 0
    ):
        raise ValueError(
            f"loop damp residual cycle_output must be BF16 [{tokens}, {hidden_size}] with unit inner stride, "
            f"got {tuple(cycle_output.shape)} {cycle_output.dtype}"
        )
    if (
        beta.shape not in ((tokens, 1), (tokens,))
        or beta.dtype not in (torch.float32, torch.bfloat16)
        or not beta.is_contiguous()
        or beta.stride(0) < 0
    ):
        raise ValueError(
            f"loop damp residual beta must be contiguous FP32 or BF16 [{tokens}, 1] or [{tokens}], "
            f"got {tuple(beta.shape)} {beta.dtype}"
        )
    if not (cycle_input.device == cycle_output.device == beta.device):
        raise ValueError("loop damp residual operands must reside on the same CUDA device")


def _validate_gate_beta_inputs(
    cycle_input: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    *,
    allow_fake: bool = True,
) -> tuple[int, int]:
    _check_tensor_hygiene(cycle_input, "cycle_input", "loop gate", allow_fake=allow_fake)
    _check_tensor_hygiene(weight, "weight", "loop gate", allow_fake=allow_fake)
    _check_tensor_hygiene(bias, "bias", "loop gate", allow_fake=allow_fake)
    _check_fake_modes("loop gate", cycle_input, weight, bias)

    if (
        cycle_input.ndim != 2
        or cycle_input.dtype != torch.bfloat16
        or cycle_input.stride(1) != 1
        or cycle_input.stride(0) < 0
    ):
        raise ValueError(
            "loop gate cycle_input must be a 2D BF16 tensor [tokens, hidden_size] with unit inner stride"
        )
    tokens, hidden_size = int(cycle_input.shape[0]), int(cycle_input.shape[1])
    _validate_grid_limits(tokens, hidden_size, "loop gate")
    if (
        weight.shape not in ((1, hidden_size), (hidden_size,))
        or weight.dtype != torch.bfloat16
        or not weight.is_contiguous()
    ):
        raise ValueError(
            f"loop gate weight must be contiguous BF16 [1, {hidden_size}] or [{hidden_size}], "
            f"got {tuple(weight.shape)} {weight.dtype}"
        )
    if bias.shape != (1,) or bias.dtype != torch.bfloat16 or not bias.is_contiguous():
        raise ValueError(
            f"loop gate bias must be contiguous BF16 [1], got {tuple(bias.shape)} {bias.dtype}"
        )
    if not (cycle_input.device == weight.device == bias.device):
        raise ValueError("loop gate operands must reside on the same CUDA device")
    if cycle_input.device.type != "cuda":
        raise ValueError(f"loop gate requires CUDA tensors, got {cycle_input.device}")
    return tokens, hidden_size


def _validate_gate_beta_operands(
    cycle_input: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    out_beta: torch.Tensor,
    *,
    allow_fake: bool = True,
    in_fake_kernel: bool = False,
) -> tuple[int, int]:
    tokens, hidden_size = _validate_gate_beta_inputs(
        cycle_input, weight, bias, allow_fake=allow_fake
    )
    _check_tensor_hygiene(out_beta, "out_beta", "loop gate", allow_fake=allow_fake)
    _check_fake_modes("loop gate", cycle_input, weight, bias, out_beta)
    if (
        out_beta.shape != (tokens, 1)
        or out_beta.dtype not in (torch.float32, torch.bfloat16)
        or not out_beta.is_contiguous()
        or out_beta.stride(0) < 0
        or (tokens > 1 and int(out_beta.stride(0)) < 1)
    ):
        raise ValueError(
            f"loop gate out_beta must be contiguous FP32 or BF16 [{tokens}, 1], "
            f"got {tuple(out_beta.shape)} {out_beta.dtype}"
        )
    if out_beta.device != cycle_input.device:
        raise ValueError("loop gate operands must reside on the same CUDA device")
    for name, src in (("cycle_input", cycle_input), ("weight", weight), ("bias", bias)):
        if _can_inspect_storage(out_beta, src, in_fake_kernel=in_fake_kernel):
            if _spans_overlap(out_beta, src, in_fake_kernel=in_fake_kernel):
                raise ValueError(f"loop gate out_beta cannot overlap {name}")
    return tokens, hidden_size


def _validate_damp_residual_inputs(
    cycle_input: torch.Tensor,
    cycle_output: torch.Tensor,
    beta: torch.Tensor,
    *,
    allow_fake: bool = True,
) -> tuple[int, int]:
    _check_tensor_hygiene(cycle_input, "cycle_input", "loop damp residual", allow_fake=allow_fake)
    _check_tensor_hygiene(cycle_output, "cycle_output", "loop damp residual", allow_fake=allow_fake)
    _check_tensor_hygiene(beta, "beta", "loop damp residual", allow_fake=allow_fake)
    _check_fake_modes("loop damp residual", cycle_input, cycle_output, beta)

    if (
        cycle_input.ndim != 2
        or cycle_input.dtype != torch.bfloat16
        or cycle_input.stride(1) != 1
        or cycle_input.stride(0) < 0
    ):
        raise ValueError(
            "loop damp residual cycle_input must be 2D BF16 [tokens, hidden_size] with unit inner stride"
        )
    tokens, hidden_size = int(cycle_input.shape[0]), int(cycle_input.shape[1])
    _validate_grid_limits(tokens, hidden_size, "loop damp residual")
    if (
        cycle_output.shape != (tokens, hidden_size)
        or cycle_output.dtype != torch.bfloat16
        or cycle_output.stride(1) != 1
        or cycle_output.stride(0) < 0
    ):
        raise ValueError(
            f"loop damp residual cycle_output must be BF16 [{tokens}, {hidden_size}] with unit inner stride, "
            f"got {tuple(cycle_output.shape)} {cycle_output.dtype}"
        )
    if (
        beta.shape not in ((tokens, 1), (tokens,))
        or beta.dtype not in (torch.float32, torch.bfloat16)
        or not beta.is_contiguous()
        or beta.stride(0) < 0
    ):
        raise ValueError(
            f"loop damp residual beta must be contiguous FP32 or BF16 [{tokens}, 1] or [{tokens}], "
            f"got {tuple(beta.shape)} {beta.dtype}"
        )
    if not (cycle_input.device == cycle_output.device == beta.device):
        raise ValueError("loop damp residual operands must reside on the same CUDA device")
    if cycle_input.device.type != "cuda":
        raise ValueError(f"loop damp residual requires CUDA tensors, got {cycle_input.device}")
    return tokens, hidden_size


def _validate_damp_residual_operands(
    cycle_input: torch.Tensor,
    cycle_output: torch.Tensor,
    beta: torch.Tensor,
    out: torch.Tensor,
    *,
    allow_fake: bool = True,
) -> tuple[int, int]:
    tokens, hidden_size = _validate_damp_residual_inputs(
        cycle_input, cycle_output, beta, allow_fake=allow_fake
    )
    _check_tensor_hygiene(out, "out", "loop damp residual", allow_fake=allow_fake)
    _check_fake_modes("loop damp residual", cycle_input, cycle_output, beta, out)
    if (
        out.shape != (tokens, hidden_size)
        or out.dtype != torch.bfloat16
        or out.stride(1) != 1
        or out.stride(0) < 0
    ):
        raise ValueError(
            f"loop damp residual out must be BF16 [{tokens}, {hidden_size}] with unit inner stride, "
            f"got {tuple(out.shape)} {out.dtype}"
        )
    _validate_writable_2d_rows(out, tokens, hidden_size, "out", "loop damp residual")
    if out.device != cycle_input.device:
        raise ValueError("loop damp residual operands must reside on the same CUDA device")
    return tokens, hidden_size


def _validate_damp_residual_aliasing(
    cycle_input: torch.Tensor,
    cycle_output: torch.Tensor,
    beta: torch.Tensor,
    out: torch.Tensor,
    *,
    in_fake_kernel: bool = False,
) -> tuple[bool, bool]:
    """Validate destination aliasing against all three read operands.

    Returns ``(matches_cycle_output, matches_cycle_input)`` for inspectable tensors.
    """
    if _can_inspect_storage(out, beta, in_fake_kernel=in_fake_kernel):
        if _spans_overlap(out, beta, in_fake_kernel=in_fake_kernel):
            raise ValueError("loop damp residual out cannot overlap beta")

    if _can_inspect_storage(out, cycle_output, in_fake_kernel=in_fake_kernel):
        matches_output = out is cycle_output or _identical_view(
            out, cycle_output, in_fake_kernel=in_fake_kernel
        )
        if not matches_output and _spans_overlap(out, cycle_output, in_fake_kernel=in_fake_kernel):
            raise ValueError("loop damp residual out cannot partially overlap cycle_output")
    else:
        matches_output = out is cycle_output

    if _can_inspect_storage(out, cycle_input, in_fake_kernel=in_fake_kernel):
        matches_input = out is cycle_input or _identical_view(
            out, cycle_input, in_fake_kernel=in_fake_kernel
        )
        if not matches_input and _spans_overlap(out, cycle_input, in_fake_kernel=in_fake_kernel):
            raise ValueError("loop damp residual out cannot partially overlap cycle_input")
    else:
        matches_input = out is cycle_input

    return matches_output, matches_input


def _launch_gate_beta(
    cycle_input: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    out_beta: torch.Tensor,
    eps: float,
) -> None:
    resolved_eps = _validate_eps(eps)
    tokens, hidden_size = _validate_gate_beta_operands(
        cycle_input, weight, bias, out_beta, allow_fake=False
    )
    if tokens == 0:
        return
    kernel = (
        _loop_gate_beta_aligned_kernel
        if _use_aligned_beta(cycle_input, weight, hidden_size)
        else _loop_gate_beta_kernel
    )
    with _launch_device_context(cycle_input.device):
        kernel[(tokens,)](
            cycle_input,
            weight,
            bias,
            out_beta,
            cycle_input.stride(0),
            out_beta.stride(0),
            hidden_size,
            resolved_eps,
            **_LAUNCH_OPTIONS,
        )


def _launch_damp_residual(
    cycle_input: torch.Tensor,
    cycle_output: torch.Tensor,
    beta: torch.Tensor,
    out: torch.Tensor,
) -> None:
    tokens, hidden_size = _validate_damp_residual_operands(
        cycle_input, cycle_output, beta, out, allow_fake=False
    )
    _validate_damp_residual_aliasing(cycle_input, cycle_output, beta, out)
    if tokens == 0:
        return
    grid = (tokens, triton.cdiv(hidden_size, _BLOCK_D))
    kernel = (
        _loop_damp_residual_aligned_kernel
        if _use_aligned_residual(cycle_input, cycle_output, out, hidden_size)
        else _loop_damp_residual_kernel
    )
    with _launch_device_context(cycle_input.device):
        kernel[grid](
            cycle_input,
            cycle_output,
            beta,
            out,
            cycle_input.stride(0),
            cycle_output.stride(0),
            beta.stride(0),
            out.stride(0),
            hidden_size,
            **_LAUNCH_OPTIONS,
        )


def _reject_neg_or_conj_dispatch(*_args, **_kwargs) -> None:
    raise ValueError("loop gate operands cannot be negated or conjugated views")


@torch.library.custom_op("flare::loop_gate_guard_beta", mutates_args=())
def _loop_gate_guard_beta_op(
    cycle_input: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    out_beta: torch.Tensor,
) -> torch.Tensor:
    _validate_gate_beta_operands(cycle_input, weight, bias, out_beta, allow_fake=False)
    return torch.empty((0,), dtype=torch.int8, device=cycle_input.device)


@_loop_gate_guard_beta_op.register_fake
def _loop_gate_guard_beta_fake(
    cycle_input: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    out_beta: torch.Tensor,
) -> torch.Tensor:
    _validate_gate_beta_operands(
        cycle_input, weight, bias, out_beta, allow_fake=True, in_fake_kernel=True
    )
    return torch.empty((0,), dtype=torch.int8, device=cycle_input.device)


@torch.library.custom_op("flare::loop_gate_guard_residual", mutates_args=())
def _loop_gate_guard_residual_op(
    cycle_input: torch.Tensor,
    cycle_output: torch.Tensor,
    beta: torch.Tensor,
    out: torch.Tensor,
    weight: torch.Tensor | None = None,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    _validate_damp_residual_operands(cycle_input, cycle_output, beta, out, allow_fake=False)
    _validate_damp_residual_aliasing(cycle_input, cycle_output, beta, out)
    if weight is not None:
        _check_tensor_hygiene(weight, "weight", "PreparedLoopDampGate", allow_fake=False)
        if _spans_overlap(out, weight):
            raise ValueError("PreparedLoopDampGate out cannot overlap weight")
    if bias is not None:
        _check_tensor_hygiene(bias, "bias", "PreparedLoopDampGate", allow_fake=False)
        if _spans_overlap(out, bias):
            raise ValueError("PreparedLoopDampGate out cannot overlap bias")
    return torch.empty((0,), dtype=torch.int8, device=cycle_input.device)


@_loop_gate_guard_residual_op.register_fake
def _loop_gate_guard_residual_fake(
    cycle_input: torch.Tensor,
    cycle_output: torch.Tensor,
    beta: torch.Tensor,
    out: torch.Tensor,
    weight: torch.Tensor | None = None,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    _validate_damp_residual_operands(cycle_input, cycle_output, beta, out, allow_fake=True)
    _validate_damp_residual_aliasing(cycle_input, cycle_output, beta, out, in_fake_kernel=True)
    if weight is not None:
        _check_tensor_hygiene(weight, "weight", "PreparedLoopDampGate", allow_fake=True)
        _check_fake_modes("PreparedLoopDampGate", cycle_input, cycle_output, beta, out, weight)
        if _can_inspect_storage(out, weight, in_fake_kernel=True) and _spans_overlap(
            out, weight, in_fake_kernel=True
        ):
            raise ValueError("PreparedLoopDampGate out cannot overlap weight")
    if bias is not None:
        _check_tensor_hygiene(bias, "bias", "PreparedLoopDampGate", allow_fake=True)
        _check_fake_modes("PreparedLoopDampGate", cycle_input, cycle_output, beta, out, bias)
        if _can_inspect_storage(out, bias, in_fake_kernel=True) and _spans_overlap(
            out, bias, in_fake_kernel=True
        ):
            raise ValueError("PreparedLoopDampGate out cannot overlap bias")
    return torch.empty((0,), dtype=torch.int8, device=cycle_input.device)


@torch.library.custom_op("flare::_loop_gate_beta_impl", mutates_args=("out_beta",))
def _loop_gate_beta_impl_op(
    cycle_input: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    out_beta: torch.Tensor,
    eps: float,
    guard_token: torch.Tensor | None = None,
) -> None:
    del guard_token
    _launch_gate_beta(cycle_input, weight, bias, out_beta, eps)


@_loop_gate_beta_impl_op.register_fake
def _loop_gate_beta_impl_fake(
    cycle_input: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    out_beta: torch.Tensor,
    eps: float,
    guard_token: torch.Tensor | None = None,
) -> None:
    del guard_token
    _validate_eps(eps)
    _validate_gate_beta_operands(
        cycle_input, weight, bias, out_beta, allow_fake=True, in_fake_kernel=True
    )


@torch.library.custom_op("flare::_loop_damp_residual_impl", mutates_args=("out",))
def _loop_damp_residual_impl_op(
    cycle_input: torch.Tensor,
    cycle_output: torch.Tensor,
    beta: torch.Tensor,
    out: torch.Tensor,
    guard_token: torch.Tensor | None = None,
) -> None:
    del guard_token
    _launch_damp_residual(cycle_input, cycle_output, beta, out)


@_loop_damp_residual_impl_op.register_fake
def _loop_damp_residual_impl_fake(
    cycle_input: torch.Tensor,
    cycle_output: torch.Tensor,
    beta: torch.Tensor,
    out: torch.Tensor,
    guard_token: torch.Tensor | None = None,
) -> None:
    del guard_token
    _validate_damp_residual_operands(cycle_input, cycle_output, beta, out, allow_fake=True)
    _validate_damp_residual_aliasing(cycle_input, cycle_output, beta, out, in_fake_kernel=True)


@torch.library.custom_op("flare::_loop_damp_residual_inplace_impl", mutates_args=("cycle_output",))
def _loop_damp_residual_inplace_impl_op(
    cycle_input: torch.Tensor,
    cycle_output: torch.Tensor,
    beta: torch.Tensor,
    guard_token: torch.Tensor | None = None,
) -> None:
    del guard_token
    _launch_damp_residual(cycle_input, cycle_output, beta, cycle_output)


@_loop_damp_residual_inplace_impl_op.register_fake
def _loop_damp_residual_inplace_impl_fake(
    cycle_input: torch.Tensor,
    cycle_output: torch.Tensor,
    beta: torch.Tensor,
    guard_token: torch.Tensor | None = None,
) -> None:
    del guard_token
    _validate_damp_residual_operands(cycle_input, cycle_output, beta, cycle_output, allow_fake=True)
    _validate_damp_residual_aliasing(
        cycle_input, cycle_output, beta, cycle_output, in_fake_kernel=True
    )


@torch.library.custom_op("flare::_loop_damp_residual_inplace_input_impl", mutates_args=("cycle_input",))
def _loop_damp_residual_inplace_input_impl_op(
    cycle_input: torch.Tensor,
    cycle_output: torch.Tensor,
    beta: torch.Tensor,
    guard_token: torch.Tensor | None = None,
) -> None:
    del guard_token
    _launch_damp_residual(cycle_input, cycle_output, beta, cycle_input)


@_loop_damp_residual_inplace_input_impl_op.register_fake
def _loop_damp_residual_inplace_input_impl_fake(
    cycle_input: torch.Tensor,
    cycle_output: torch.Tensor,
    beta: torch.Tensor,
    guard_token: torch.Tensor | None = None,
) -> None:
    del guard_token
    _validate_damp_residual_operands(cycle_input, cycle_output, beta, cycle_input, allow_fake=True)
    _validate_damp_residual_aliasing(
        cycle_input, cycle_output, beta, cycle_input, in_fake_kernel=True
    )


_LOOP_GATE_DEF_LIB = torch.library.Library("flare", "FRAGMENT")
_LOOP_GATE_DEF_LIB.define(
    "loop_gate_beta(Tensor cycle_input, Tensor weight, Tensor bias, Tensor(a!) out_beta, float eps) -> ()"
)
_LOOP_GATE_DEF_LIB.define(
    "loop_damp_residual(Tensor cycle_input, Tensor cycle_output, Tensor beta, Tensor(a!) out) -> ()"
)
_LOOP_GATE_DEF_LIB.define(
    "loop_damp_residual_inplace(Tensor cycle_input, Tensor(a!) cycle_output, Tensor beta) -> ()"
)
_LOOP_GATE_DEF_LIB.define(
    "loop_damp_residual_inplace_input(Tensor(a!) cycle_input, Tensor cycle_output, Tensor beta) -> ()"
)


def _loop_gate_beta_composite(
    cycle_input: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    out_beta: torch.Tensor,
    eps: float,
) -> None:
    guard_token = _loop_gate_guard_beta_op(cycle_input, weight, bias, out_beta)
    _loop_gate_beta_impl_op(cycle_input, weight, bias, out_beta, eps, guard_token)


def _loop_damp_residual_composite(
    cycle_input: torch.Tensor,
    cycle_output: torch.Tensor,
    beta: torch.Tensor,
    out: torch.Tensor,
) -> None:
    guard_token = _loop_gate_guard_residual_op(cycle_input, cycle_output, beta, out)
    _loop_damp_residual_impl_op(cycle_input, cycle_output, beta, out, guard_token)


def _loop_damp_residual_inplace_composite(
    cycle_input: torch.Tensor,
    cycle_output: torch.Tensor,
    beta: torch.Tensor,
) -> None:
    guard_token = _loop_gate_guard_residual_op(cycle_input, cycle_output, beta, cycle_output)
    _loop_damp_residual_inplace_impl_op(cycle_input, cycle_output, beta, guard_token)


def _loop_damp_residual_inplace_input_composite(
    cycle_input: torch.Tensor,
    cycle_output: torch.Tensor,
    beta: torch.Tensor,
) -> None:
    guard_token = _loop_gate_guard_residual_op(cycle_input, cycle_output, beta, cycle_input)
    _loop_damp_residual_inplace_input_impl_op(cycle_input, cycle_output, beta, guard_token)


_LOOP_GATE_DISPATCH_LIB = torch.library.Library("flare", "IMPL")
_LOOP_GATE_DISPATCH_LIB.impl(
    "loop_gate_beta", _loop_gate_beta_composite, "CompositeImplicitAutograd"
)
_LOOP_GATE_DISPATCH_LIB.impl(
    "loop_damp_residual", _loop_damp_residual_composite, "CompositeImplicitAutograd"
)
_LOOP_GATE_DISPATCH_LIB.impl(
    "loop_damp_residual_inplace",
    _loop_damp_residual_inplace_composite,
    "CompositeImplicitAutograd",
)
_LOOP_GATE_DISPATCH_LIB.impl(
    "loop_damp_residual_inplace_input",
    _loop_damp_residual_inplace_input_composite,
    "CompositeImplicitAutograd",
)

for _op_name in (
    "loop_gate_guard_beta",
    "loop_gate_guard_residual",
    "_loop_gate_beta_impl",
    "_loop_damp_residual_impl",
    "_loop_damp_residual_inplace_impl",
    "_loop_damp_residual_inplace_input_impl",
    "loop_gate_beta",
    "loop_damp_residual",
    "loop_damp_residual_inplace",
    "loop_damp_residual_inplace_input",
):
    _LOOP_GATE_DISPATCH_LIB.impl(_op_name, _reject_neg_or_conj_dispatch, "Negative")
    _LOOP_GATE_DISPATCH_LIB.impl(_op_name, _reject_neg_or_conj_dispatch, "Conjugate")

_loop_gate_beta_op = torch.ops.flare.loop_gate_beta.default
_loop_damp_residual_op = torch.ops.flare.loop_damp_residual.default
_loop_damp_residual_inplace_op = torch.ops.flare.loop_damp_residual_inplace.default
_loop_damp_residual_inplace_input_op = torch.ops.flare.loop_damp_residual_inplace_input.default


def compute_loop_gate_beta(
    cycle_input: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    out_beta: torch.Tensor | None = None,
    *,
    eps: float | None = None,
    beta_dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Compute per-token loop damping scalar ``beta = sigmoid(linear(rms_norm(cycle_input), weight, bias))``.

    Writes into ``out_beta`` when provided (FP32 or BF16, shape ``[tokens, 1]``)
    or allocates a contiguous ``[tokens, 1]`` tensor of ``beta_dtype``.
    """
    resolved_eps = _resolve_eps_for_dispatch(eps)
    if out_beta is None:
        if beta_dtype not in (torch.float32, torch.bfloat16):
            raise ValueError(f"loop gate beta_dtype must be float32 or bfloat16, got {beta_dtype}")
        tokens, hidden_size = _validate_2d_bf16_cycle_input(cycle_input, "loop gate", allow_fake=True)
        _check_beta_allocation_compat(cycle_input, weight, bias, hidden_size)
        _check_fake_modes("loop gate", cycle_input, weight, bias)
        _check_fake_modes_for_allocation("loop gate", cycle_input)
        out_beta = torch.empty((tokens, 1), dtype=beta_dtype, device=cycle_input.device)
    _check_fake_modes("loop gate", cycle_input, weight, bias, out_beta)
    if torch.compiler.is_compiling() or get_proxy_mode() is not None:
        _loop_gate_beta_op(cycle_input, weight, bias, out_beta, resolved_eps)
    else:
        _loop_gate_beta_impl_op(cycle_input, weight, bias, out_beta, resolved_eps)
    return out_beta


def apply_loop_damp_residual(
    cycle_input: torch.Tensor,
    cycle_output: torch.Tensor,
    beta: torch.Tensor,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute ``cycle_input + beta * (cycle_output - cycle_input)`` in FP32 and store BF16.

    Supports ``out`` aliasing ``cycle_output`` (or ``cycle_input``) identically for
    in-place updates, or allocates a contiguous BF16 output when ``out`` is ``None``.
    """
    fresh_out = out is None
    if fresh_out:
        tokens, hidden_size = _validate_2d_bf16_cycle_input(
            cycle_input, "loop damp residual", allow_fake=True
        )
        _check_residual_allocation_compat(cycle_input, cycle_output, beta, tokens, hidden_size)
        _check_fake_modes("loop damp residual", cycle_input, cycle_output, beta)
        _check_fake_modes_for_allocation("loop damp residual", cycle_input)
        out = torch.empty((tokens, hidden_size), dtype=torch.bfloat16, device=cycle_input.device)
    _check_fake_modes("loop damp residual", cycle_input, cycle_output, beta, out)
    traced = torch.compiler.is_compiling() or get_proxy_mode() is not None
    if fresh_out:
        use_inplace_output = False
        use_inplace_input = False
    elif traced:
        use_inplace_output = out is cycle_output
        use_inplace_input = out is cycle_input
    else:
        use_inplace_output = _is_eager_identical_view(out, cycle_output)
        use_inplace_input = _is_eager_identical_view(out, cycle_input)
    if use_inplace_output:
        if traced:
            _loop_damp_residual_inplace_op(cycle_input, cycle_output, beta)
        else:
            _loop_damp_residual_inplace_impl_op(cycle_input, cycle_output, beta)
            if out is not cycle_output and not _is_fake_tensor(out):
                torch.autograd.graph.increment_version(out)
        return out
    if use_inplace_input:
        if traced:
            _loop_damp_residual_inplace_input_op(cycle_input, cycle_output, beta)
        else:
            _loop_damp_residual_inplace_input_impl_op(cycle_input, cycle_output, beta)
            if out is not cycle_input and not _is_fake_tensor(out):
                torch.autograd.graph.increment_version(out)
        return out

    if traced:
        _loop_damp_residual_op(cycle_input, cycle_output, beta, out)
    else:
        _loop_damp_residual_impl_op(cycle_input, cycle_output, beta, out)
    return out


class PreparedLoopDampGate:
    """Prepared GLM-5.4 per-cycle damping gate with pre-warmed entry and exit kernels.

    Supports caller-owned output buffers for static CUDA graph capture as well as
    invocation-local allocations in functional mode for whole-forward compilation.
    Caller-owned buffers are not reentrant across concurrent streams.
    """

    def __init__(
        self,
        weight: torch.Tensor,
        bias: torch.Tensor,
        *,
        eps: float | None = None,
        beta_dtype: torch.dtype | None = None,
        out_beta: torch.Tensor | None = None,
        out: torch.Tensor | None = None,
        warmup: bool = True,
    ) -> None:
        if not isinstance(warmup, bool):
            raise TypeError(f"PreparedLoopDampGate warmup must be a bool, got {type(warmup).__name__}")
        _check_tensor_hygiene(weight, "weight", "PreparedLoopDampGate", allow_fake=True)
        _check_tensor_hygiene(bias, "bias", "PreparedLoopDampGate", allow_fake=True)
        _check_fake_modes("PreparedLoopDampGate", weight, bias)

        if weight.ndim not in (1, 2) or (weight.ndim == 2 and weight.shape[0] != 1):
            raise ValueError(
                f"PreparedLoopDampGate weight must have shape [1, hidden_size] or [hidden_size], "
                f"got {tuple(weight.shape)}"
            )
        hidden_size = int(weight.shape[-1])
        if hidden_size <= 0 or hidden_size > _MAX_HIDDEN_SIZE:
            raise ValueError(
                f"PreparedLoopDampGate hidden_size must be in [1, {_MAX_HIDDEN_SIZE}], got {hidden_size}"
            )
        if weight.dtype != torch.bfloat16 or not weight.is_contiguous():
            raise ValueError(
                f"PreparedLoopDampGate weight must be contiguous BF16 with positive hidden_size, "
                f"got {tuple(weight.shape)} {weight.dtype}"
            )
        if bias.shape != (1,) or bias.dtype != torch.bfloat16 or not bias.is_contiguous():
            raise ValueError(
                f"PreparedLoopDampGate bias must be contiguous BF16 [1], got {tuple(bias.shape)} {bias.dtype}"
            )
        if weight.device != bias.device or weight.device.type != "cuda":
            raise ValueError("PreparedLoopDampGate weight and bias must reside on the same CUDA device")

        resolved_eps = _validate_eps(eps)
        if out_beta is not None:
            _check_tensor_hygiene(out_beta, "out_beta", "PreparedLoopDampGate", allow_fake=True)
            _check_fake_modes("PreparedLoopDampGate", weight, bias, out_beta)
            if (
                out_beta.ndim != 2
                or out_beta.shape[1] != 1
                or out_beta.dtype not in (torch.float32, torch.bfloat16)
                or not out_beta.is_contiguous()
                or out_beta.stride(0) < 0
                or (int(out_beta.shape[0]) > 1 and int(out_beta.stride(0)) < 1)
                or out_beta.device != weight.device
            ):
                raise ValueError("PreparedLoopDampGate out_beta must be contiguous FP32/BF16 [tokens, 1] on device")
            _validate_grid_limits(int(out_beta.shape[0]), hidden_size, "PreparedLoopDampGate")
            if beta_dtype is not None and out_beta.dtype != beta_dtype:
                raise ValueError(
                    f"PreparedLoopDampGate beta_dtype {beta_dtype} does not match out_beta dtype {out_beta.dtype}"
                )
            if _can_inspect_storage(weight, bias, out_beta):
                if _spans_overlap(out_beta, weight):
                    raise ValueError("PreparedLoopDampGate out_beta cannot overlap weight")
                if _spans_overlap(out_beta, bias):
                    raise ValueError("PreparedLoopDampGate out_beta cannot overlap bias")
            resolved_beta_dtype = out_beta.dtype
        else:
            resolved_beta_dtype = torch.float32 if beta_dtype is None else beta_dtype
            if resolved_beta_dtype not in (torch.float32, torch.bfloat16):
                raise ValueError(
                    f"PreparedLoopDampGate beta_dtype must be float32 or bfloat16, got {resolved_beta_dtype}"
                )

        if out is not None:
            _check_tensor_hygiene(out, "out", "PreparedLoopDampGate", allow_fake=True)
            _check_fake_modes("PreparedLoopDampGate", weight, bias, out)
            if (
                out.ndim != 2
                or out.shape[1] != hidden_size
                or out.dtype != torch.bfloat16
                or out.stride(1) != 1
                or out.stride(0) < 0
                or out.device != weight.device
            ):
                raise ValueError(
                    f"PreparedLoopDampGate out must be BF16 [tokens, {hidden_size}] with unit inner stride on device"
                )
            out_tokens = int(out.shape[0])
            _validate_grid_limits(out_tokens, hidden_size, "PreparedLoopDampGate")
            _validate_writable_2d_rows(out, out_tokens, hidden_size, "out", "PreparedLoopDampGate")
            if out_beta is not None and out.shape[0] != out_beta.shape[0]:
                raise ValueError("PreparedLoopDampGate out and out_beta must share the same token capacity")
            if _can_inspect_storage(weight, bias, out):
                if _spans_overlap(out, weight):
                    raise ValueError("PreparedLoopDampGate out cannot overlap weight")
                if _spans_overlap(out, bias):
                    raise ValueError("PreparedLoopDampGate out cannot overlap bias")
            if out_beta is not None and _can_inspect_storage(out, out_beta):
                if _spans_overlap(out, out_beta):
                    raise ValueError("PreparedLoopDampGate out cannot overlap out_beta")

        record_numeric_tensor(weight)
        record_numeric_tensor(bias)
        self.weight = weight
        self.bias = bias
        self.hidden_size = hidden_size
        self.eps = resolved_eps
        self.beta_dtype = resolved_beta_dtype
        self.out_beta = out_beta
        self.out = out

        if warmup:
            self._warmup()

    def _warmup(self) -> None:
        device = self.weight.device
        sample_in = torch.empty((1, self.hidden_size), dtype=torch.bfloat16, device=device)
        sample_out = torch.empty((1, self.hidden_size), dtype=torch.bfloat16, device=device)
        sample_beta = torch.empty((1, 1), dtype=self.beta_dtype, device=device)
        with _launch_device_context(device):
            warmup_triton(
                _loop_gate_beta_kernel,
                (
                    sample_in,
                    self.weight,
                    self.bias,
                    sample_beta,
                    sample_in.stride(0),
                    sample_beta.stride(0),
                    self.hidden_size,
                    self.eps,
                ),
                (1,),
                **_LAUNCH_OPTIONS,
            )
            warmup_triton(
                _loop_damp_residual_kernel,
                (
                    sample_in,
                    sample_out,
                    sample_beta,
                    sample_out,
                    sample_in.stride(0),
                    sample_out.stride(0),
                    sample_beta.stride(0),
                    sample_out.stride(0),
                    self.hidden_size,
                ),
                (1, triton.cdiv(self.hidden_size, _BLOCK_D)),
                **_LAUNCH_OPTIONS,
            )
            if _use_aligned_beta(sample_in, self.weight, self.hidden_size):
                warmup_triton(
                    _loop_gate_beta_aligned_kernel,
                    (
                        sample_in,
                        self.weight,
                        self.bias,
                        sample_beta,
                        sample_in.stride(0),
                        sample_beta.stride(0),
                        self.hidden_size,
                        self.eps,
                    ),
                    (1,),
                    **_LAUNCH_OPTIONS,
                )
            if _use_aligned_residual(sample_in, sample_out, sample_out, self.hidden_size):
                warmup_triton(
                    _loop_damp_residual_aligned_kernel,
                    (
                        sample_in,
                        sample_out,
                        sample_beta,
                        sample_out,
                        sample_in.stride(0),
                        sample_out.stride(0),
                        sample_beta.stride(0),
                        sample_out.stride(0),
                        self.hidden_size,
                    ),
                    (1, triton.cdiv(self.hidden_size, _BLOCK_D)),
                    **_LAUNCH_OPTIONS,
                )

    def functional(self) -> PreparedLoopDampGate:
        """Release caller-owned output buffers so calls allocate invocation-local tensors."""
        self.out_beta = None
        self.out = None
        return self

    def compute_beta(
        self,
        cycle_input: torch.Tensor,
        *,
        out_beta: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute per-token ``beta`` for the cycle entry hidden state."""
        resolved_eps = _resolve_eps_for_dispatch(self.eps)
        tokens, hidden_size = _validate_2d_bf16_cycle_input(
            cycle_input, "loop gate", allow_fake=True
        )
        if hidden_size != self.hidden_size:
            raise ValueError(
                f"PreparedLoopDampGate cycle_input hidden_size ({hidden_size}) "
                f"does not match prepared hidden_size ({self.hidden_size})"
            )
        dst = out_beta
        if dst is not None:
            _check_tensor_hygiene(dst, "out_beta", "PreparedLoopDampGate", allow_fake=True)
            if dst.dtype != self.beta_dtype:
                raise ValueError(
                    f"PreparedLoopDampGate out_beta dtype ({dst.dtype}) "
                    f"does not match prepared beta_dtype ({self.beta_dtype})"
                )
        elif self.out_beta is not None:
            if int(self.out_beta.shape[0]) != tokens:
                raise ValueError(
                    f"PreparedLoopDampGate prepared out_beta rows ({self.out_beta.shape[0]}) "
                    f"do not match cycle_input rows ({tokens})"
                )
            dst = self.out_beta
        else:
            if self.beta_dtype not in (torch.float32, torch.bfloat16):
                raise ValueError(
                    f"loop gate beta_dtype must be float32 or bfloat16, got {self.beta_dtype}"
                )
            _check_beta_allocation_compat(cycle_input, self.weight, self.bias, hidden_size)
            _check_fake_modes("loop gate", cycle_input, self.weight, self.bias)
            _check_fake_modes_for_allocation("loop gate", cycle_input)
            dst = torch.empty((tokens, 1), dtype=self.beta_dtype, device=cycle_input.device)
        _check_fake_modes("loop gate", cycle_input, self.weight, self.bias, dst)
        if torch.compiler.is_compiling() or get_proxy_mode() is not None:
            _loop_gate_beta_op(cycle_input, self.weight, self.bias, dst, resolved_eps)
        else:
            _loop_gate_beta_impl_op(cycle_input, self.weight, self.bias, dst, resolved_eps)
        return dst

    def apply_residual(
        self,
        cycle_input: torch.Tensor,
        cycle_output: torch.Tensor,
        beta: torch.Tensor,
        *,
        out: torch.Tensor | None = None,
        inplace: bool = False,
    ) -> torch.Tensor:
        """Apply the cycle exit residual blend, optionally aliasing ``cycle_output`` in place."""
        if not isinstance(inplace, bool):
            raise TypeError(
                f"PreparedLoopDampGate inplace must be a bool, got {type(inplace).__name__}"
            )
        tokens, hidden_size = _validate_2d_bf16_cycle_input(
            cycle_input, "loop damp residual", allow_fake=True
        )
        if cycle_input.device != self.weight.device:
            raise ValueError(
                f"PreparedLoopDampGate operands must reside on prepared device {self.weight.device}, "
                f"got {cycle_input.device}"
            )
        if hidden_size != self.hidden_size:
            raise ValueError(
                f"PreparedLoopDampGate hidden_size ({hidden_size}) "
                f"does not match prepared hidden_size ({self.hidden_size})"
            )
        if not isinstance(beta, torch.Tensor):
            raise TypeError(
                f"loop damp residual beta must be a torch.Tensor, got {type(beta).__name__}"
            )
        if beta.dtype != self.beta_dtype:
            raise ValueError(
                f"PreparedLoopDampGate beta dtype ({beta.dtype}) "
                f"does not match prepared beta_dtype ({self.beta_dtype})"
            )
        traced = torch.compiler.is_compiling() or get_proxy_mode() is not None
        extra_version_target: torch.Tensor | None = None
        if inplace:
            if out is not None:
                _check_tensor_hygiene(out, "out", "PreparedLoopDampGate", allow_fake=True)
                same_target = out is cycle_output or (
                    not traced and _is_eager_identical_view(out, cycle_output)
                )
                if not same_target:
                    raise ValueError(
                        "PreparedLoopDampGate apply_residual(inplace=True) cannot take a distinct out tensor"
                    )
                if out is not cycle_output:
                    extra_version_target = out
            dst = cycle_output
            fresh_dst = False
        elif out is not None:
            dst = out
            fresh_dst = False
        elif self.out is not None:
            if isinstance(cycle_output, torch.Tensor) and self.out.shape != cycle_output.shape:
                raise ValueError(
                    f"PreparedLoopDampGate prepared out shape {tuple(self.out.shape)} "
                    f"does not match cycle_output shape {tuple(cycle_output.shape)}"
                )
            dst = self.out
            fresh_dst = False
        else:
            _check_residual_allocation_compat(cycle_input, cycle_output, beta, tokens, hidden_size)
            _check_fake_modes("loop damp residual", cycle_input, cycle_output, beta)
            _check_fake_modes_for_allocation("loop damp residual", cycle_input)
            dst = torch.empty((tokens, hidden_size), dtype=torch.bfloat16, device=cycle_input.device)
            fresh_dst = True

        _check_fake_modes("loop damp residual", cycle_input, cycle_output, beta, dst)
        if not fresh_dst and not traced and _has_valid_2d_overlap_layout(dst):
            if _can_inspect_storage(dst, self.weight) and _spans_overlap(dst, self.weight):
                raise ValueError("PreparedLoopDampGate out cannot overlap weight")
            if _can_inspect_storage(dst, self.bias) and _spans_overlap(dst, self.bias):
                raise ValueError("PreparedLoopDampGate out cannot overlap bias")

        guard_token = None
        if traced:
            guard_token = _loop_gate_guard_residual_op(
                cycle_input, cycle_output, beta, dst, self.weight, self.bias
            )

        if fresh_dst:
            use_inplace_output = False
            use_inplace_input = False
        elif traced:
            use_inplace_output = dst is cycle_output
            use_inplace_input = dst is cycle_input
        else:
            use_inplace_output = _is_eager_identical_view(dst, cycle_output)
            use_inplace_input = _is_eager_identical_view(dst, cycle_input)

        if use_inplace_output:
            _loop_damp_residual_inplace_impl_op(cycle_input, cycle_output, beta, guard_token)
            if not traced:
                if dst is not cycle_output and not _is_fake_tensor(dst):
                    torch.autograd.graph.increment_version(dst)
                if extra_version_target is not None and not _is_fake_tensor(extra_version_target):
                    torch.autograd.graph.increment_version(extra_version_target)
            return dst
        if use_inplace_input:
            _loop_damp_residual_inplace_input_impl_op(cycle_input, cycle_output, beta, guard_token)
            if not traced and dst is not cycle_input and not _is_fake_tensor(dst):
                torch.autograd.graph.increment_version(dst)
            return dst

        _loop_damp_residual_impl_op(cycle_input, cycle_output, beta, dst, guard_token)
        return dst


__all__ = [
    "DEFAULT_LOOP_GATE_EPS",
    "PreparedLoopDampGate",
    "apply_loop_damp_residual",
    "compute_loop_gate_beta",
]
