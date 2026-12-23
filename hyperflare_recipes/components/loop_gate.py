# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Prepared per-cycle loop damping gate and residual blend for GLM-5.4."""

from __future__ import annotations

import math

import torch
import triton
import triton.language as tl
from torch.fx.experimental.proxy_tensor import get_proxy_mode

from ignition.preparation.tensor_metadata import record_numeric_tensor
from ignition.preparation.triton import warmup_triton


# PyTorch F.rms_norm accumulates BF16 inputs in FP32 and defaults eps to finfo(float32).eps.
DEFAULT_LOOP_GATE_EPS: float = float(torch.finfo(torch.float32).eps)

_BLOCK_D: int = 1024
# Key order matches ignition.preparation.triton._launch_options so warmup and runtime share one cache key.
_LAUNCH_OPTIONS: dict[str, int | bool] = {
    "BLOCK_D": _BLOCK_D,
    "enable_fp_fusion": False,
    "num_warps": 4,
    "num_ctas": 1,
    "num_stages": 3,
}


@triton.jit(do_not_specialize=("hidden_size", "eps"))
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
            row_base + offs, mask=mask, other=0.0, eviction_policy="evict_first"
        ).to(tl.float32)
        w = tl.load(weight_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        acc_sq += x * x
        acc_xw += x * w

    sum_sq = tl.sum(acc_sq, axis=0)
    sum_xw = tl.sum(acc_xw, axis=0)
    rstd = tl.rsqrt(sum_sq / hidden_size + eps)
    dot = sum_xw * rstd
    # Guard non-finite dot products from poisoned inactive rows so beta stays finite.
    safe_dot = tl.where(dot == dot, dot, 0.0)
    bias = tl.load(bias_ptr).to(tl.float32)
    beta = tl.sigmoid(safe_dot + bias)
    tl.store(
        out_beta_ptr + row * stride_out_row,
        beta.to(out_beta_ptr.dtype.element_ty),
    )


@triton.jit(do_not_specialize=("hidden_size",))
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


def _byte_span(tensor: torch.Tensor) -> tuple[int, int]:
    start = tensor.data_ptr()
    if tensor.numel() == 0:
        return start, start
    extent = 1 + sum((size - 1) * stride for size, stride in zip(tensor.shape, tensor.stride()))
    return start, start + extent * tensor.element_size()


def _spans_overlap(left: torch.Tensor, right: torch.Tensor) -> bool:
    if left.device != right.device or left.numel() == 0 or right.numel() == 0:
        return False
    a0, a1 = _byte_span(left)
    b0, b1 = _byte_span(right)
    return a0 < b1 and b0 < a1


def _identical_view(left: torch.Tensor, right: torch.Tensor) -> bool:
    return (
        left.device == right.device
        and left.dtype == right.dtype
        and left.shape == right.shape
        and left.stride() == right.stride()
        and left.data_ptr() == right.data_ptr()
    )


def _validate_eps(eps: float | None) -> float:
    resolved = DEFAULT_LOOP_GATE_EPS if eps is None else eps
    if isinstance(resolved, bool) or not isinstance(resolved, (int, float)):
        raise ValueError(f"loop gate eps must be a finite positive float, got {eps!r}")
    value = float(resolved)
    if not math.isfinite(value) or value <= 0.0:
        raise ValueError(f"loop gate eps must be a finite positive float, got {eps!r}")
    return value


def _validate_gate_beta_operands(
    cycle_input: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    out_beta: torch.Tensor,
) -> tuple[int, int]:
    if cycle_input.ndim != 2 or cycle_input.dtype != torch.bfloat16 or cycle_input.stride(1) != 1:
        raise ValueError(
            "loop gate cycle_input must be a 2D BF16 tensor [tokens, hidden_size] with unit inner stride"
        )
    tokens, hidden_size = int(cycle_input.shape[0]), int(cycle_input.shape[1])
    if hidden_size <= 0:
        raise ValueError(f"loop gate hidden_size must be positive, got {hidden_size}")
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
    if (
        out_beta.shape != (tokens, 1)
        or out_beta.dtype not in (torch.float32, torch.bfloat16)
        or not out_beta.is_contiguous()
    ):
        raise ValueError(
            f"loop gate out_beta must be contiguous FP32 or BF16 [{tokens}, 1], "
            f"got {tuple(out_beta.shape)} {out_beta.dtype}"
        )
    if not (cycle_input.device == weight.device == bias.device == out_beta.device):
        raise ValueError("loop gate operands must reside on the same CUDA device")
    if cycle_input.device.type != "cuda":
        raise ValueError(f"loop gate requires CUDA tensors, got {cycle_input.device}")
    return tokens, hidden_size


def _validate_damp_residual_operands(
    cycle_input: torch.Tensor,
    cycle_output: torch.Tensor,
    beta: torch.Tensor,
    out: torch.Tensor,
) -> tuple[int, int]:
    if cycle_input.ndim != 2 or cycle_input.dtype != torch.bfloat16 or cycle_input.stride(1) != 1:
        raise ValueError(
            "loop damp residual cycle_input must be 2D BF16 [tokens, hidden_size] with unit inner stride"
        )
    tokens, hidden_size = int(cycle_input.shape[0]), int(cycle_input.shape[1])
    if hidden_size <= 0:
        raise ValueError(f"loop damp residual hidden_size must be positive, got {hidden_size}")
    for name, tensor in (("cycle_output", cycle_output), ("out", out)):
        if tensor.shape != (tokens, hidden_size) or tensor.dtype != torch.bfloat16 or tensor.stride(1) != 1:
            raise ValueError(
                f"loop damp residual {name} must be BF16 [{tokens}, {hidden_size}] with unit inner stride, "
                f"got {tuple(tensor.shape)} {tensor.dtype}"
            )
    if (
        beta.shape not in ((tokens, 1), (tokens,))
        or beta.dtype not in (torch.float32, torch.bfloat16)
        or not beta.is_contiguous()
    ):
        raise ValueError(
            f"loop damp residual beta must be contiguous FP32 or BF16 [{tokens}, 1] or [{tokens}], "
            f"got {tuple(beta.shape)} {beta.dtype}"
        )
    if not (cycle_input.device == cycle_output.device == beta.device == out.device):
        raise ValueError("loop damp residual operands must reside on the same CUDA device")
    if cycle_input.device.type != "cuda":
        raise ValueError(f"loop damp residual requires CUDA tensors, got {cycle_input.device}")
    return tokens, hidden_size


def _launch_gate_beta(
    cycle_input: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    out_beta: torch.Tensor,
    eps: float,
) -> None:
    tokens, hidden_size = int(cycle_input.shape[0]), int(cycle_input.shape[1])
    if tokens == 0:
        return
    with torch.cuda.device(cycle_input.device):
        _loop_gate_beta_kernel[(tokens,)](
            cycle_input,
            weight,
            bias,
            out_beta,
            cycle_input.stride(0),
            out_beta.stride(0),
            hidden_size,
            eps,
            **_LAUNCH_OPTIONS,
        )


def _launch_damp_residual(
    cycle_input: torch.Tensor,
    cycle_output: torch.Tensor,
    beta: torch.Tensor,
    out: torch.Tensor,
) -> None:
    tokens, hidden_size = int(cycle_input.shape[0]), int(cycle_input.shape[1])
    if tokens == 0:
        return
    grid = (tokens, triton.cdiv(hidden_size, _BLOCK_D))
    with torch.cuda.device(cycle_input.device):
        _loop_damp_residual_kernel[grid](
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


@torch.library.custom_op("flare::loop_gate_beta", mutates_args=("out_beta",))
def _loop_gate_beta_op(
    cycle_input: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    out_beta: torch.Tensor,
    eps: float,
) -> None:
    _launch_gate_beta(cycle_input, weight, bias, out_beta, eps)


@_loop_gate_beta_op.register_fake
def _loop_gate_beta_fake(
    cycle_input: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    out_beta: torch.Tensor,
    eps: float,
) -> None:
    pass


@torch.library.custom_op("flare::loop_damp_residual", mutates_args=("out",))
def _loop_damp_residual_op(
    cycle_input: torch.Tensor,
    cycle_output: torch.Tensor,
    beta: torch.Tensor,
    out: torch.Tensor,
) -> None:
    _launch_damp_residual(cycle_input, cycle_output, beta, out)


@_loop_damp_residual_op.register_fake
def _loop_damp_residual_fake(
    cycle_input: torch.Tensor,
    cycle_output: torch.Tensor,
    beta: torch.Tensor,
    out: torch.Tensor,
) -> None:
    pass


@torch.library.custom_op("flare::loop_damp_residual_inplace", mutates_args=("cycle_output",))
def _loop_damp_residual_inplace_op(
    cycle_input: torch.Tensor,
    cycle_output: torch.Tensor,
    beta: torch.Tensor,
) -> None:
    _launch_damp_residual(cycle_input, cycle_output, beta, cycle_output)


@_loop_damp_residual_inplace_op.register_fake
def _loop_damp_residual_inplace_fake(
    cycle_input: torch.Tensor,
    cycle_output: torch.Tensor,
    beta: torch.Tensor,
) -> None:
    pass


@torch.library.custom_op("flare::loop_damp_residual_inplace_input", mutates_args=("cycle_input",))
def _loop_damp_residual_inplace_input_op(
    cycle_input: torch.Tensor,
    cycle_output: torch.Tensor,
    beta: torch.Tensor,
) -> None:
    _launch_damp_residual(cycle_input, cycle_output, beta, cycle_input)


@_loop_damp_residual_inplace_input_op.register_fake
def _loop_damp_residual_inplace_input_fake(
    cycle_input: torch.Tensor,
    cycle_output: torch.Tensor,
    beta: torch.Tensor,
) -> None:
    pass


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
    resolved_eps = _validate_eps(eps)
    if out_beta is None:
        if beta_dtype not in (torch.float32, torch.bfloat16):
            raise ValueError(f"loop gate beta_dtype must be float32 or bfloat16, got {beta_dtype}")
        if cycle_input.ndim != 2:
            raise ValueError(
                "loop gate cycle_input must be a 2D BF16 tensor [tokens, hidden_size] with unit inner stride"
            )
        out_beta = torch.empty((cycle_input.shape[0], 1), dtype=beta_dtype, device=cycle_input.device)
    _validate_gate_beta_operands(cycle_input, weight, bias, out_beta)
    _loop_gate_beta_op(cycle_input, weight, bias, out_beta, resolved_eps)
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
    if out is None:
        if cycle_input.ndim != 2:
            raise ValueError(
                "loop damp residual cycle_input must be 2D BF16 [tokens, hidden_size] with unit inner stride"
            )
        out = torch.empty(cycle_input.shape, dtype=torch.bfloat16, device=cycle_input.device)
    _validate_damp_residual_operands(cycle_input, cycle_output, beta, out)

    if out is cycle_output:
        _loop_damp_residual_inplace_op(cycle_input, cycle_output, beta)
        return out
    if out is cycle_input:
        _loop_damp_residual_inplace_input_op(cycle_input, cycle_output, beta)
        return out

    if not torch.compiler.is_compiling() and get_proxy_mode() is None:
        if _spans_overlap(out, cycle_output):
            if _identical_view(out, cycle_output):
                _loop_damp_residual_inplace_op(cycle_input, cycle_output, beta)
                return out
            raise ValueError("loop damp residual out cannot partially overlap cycle_output")
        if _spans_overlap(out, cycle_input):
            if _identical_view(out, cycle_input):
                _loop_damp_residual_inplace_input_op(cycle_input, cycle_output, beta)
                return out
            raise ValueError("loop damp residual out cannot partially overlap cycle_input")
        if _spans_overlap(out, beta):
            raise ValueError("loop damp residual out cannot overlap beta")

    _loop_damp_residual_op(cycle_input, cycle_output, beta, out)
    return out


class PreparedLoopDampGate:
    """Prepared GLM-5.4 per-cycle damping gate with pre-warmed entry and exit kernels.

    Supports caller-owned output buffers for static CUDA graph capture as well as
    invocation-local allocations in functional mode for whole-forward compilation.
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
        if weight.ndim not in (1, 2) or (weight.ndim == 2 and weight.shape[0] != 1):
            raise ValueError(
                f"PreparedLoopDampGate weight must have shape [1, hidden_size] or [hidden_size], "
                f"got {tuple(weight.shape)}"
            )
        hidden_size = int(weight.shape[-1])
        if hidden_size <= 0 or weight.dtype != torch.bfloat16 or not weight.is_contiguous():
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
            if (
                out_beta.ndim != 2
                or out_beta.shape[1] != 1
                or out_beta.dtype not in (torch.float32, torch.bfloat16)
                or not out_beta.is_contiguous()
                or out_beta.device != weight.device
            ):
                raise ValueError("PreparedLoopDampGate out_beta must be contiguous FP32/BF16 [tokens, 1] on device")
            if beta_dtype is not None and out_beta.dtype != beta_dtype:
                raise ValueError(
                    f"PreparedLoopDampGate beta_dtype {beta_dtype} does not match out_beta dtype {out_beta.dtype}"
                )
            resolved_beta_dtype = out_beta.dtype
        else:
            resolved_beta_dtype = torch.float32 if beta_dtype is None else beta_dtype
            if resolved_beta_dtype not in (torch.float32, torch.bfloat16):
                raise ValueError(
                    f"PreparedLoopDampGate beta_dtype must be float32 or bfloat16, got {resolved_beta_dtype}"
                )

        if out is not None:
            if (
                out.ndim != 2
                or out.shape[1] != hidden_size
                or out.dtype != torch.bfloat16
                or out.stride(1) != 1
                or out.device != weight.device
            ):
                raise ValueError(
                    f"PreparedLoopDampGate out must be BF16 [tokens, {hidden_size}] with unit inner stride on device"
                )
            if out_beta is not None and out.shape[0] != out_beta.shape[0]:
                raise ValueError("PreparedLoopDampGate out and out_beta must share the same token capacity")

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
        with torch.cuda.device(device):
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
        dst = out_beta
        if dst is None and self.out_beta is not None:
            if self.out_beta.shape[0] != cycle_input.shape[0]:
                raise ValueError(
                    f"PreparedLoopDampGate prepared out_beta rows ({self.out_beta.shape[0]}) "
                    f"do not match cycle_input rows ({cycle_input.shape[0]})"
                )
            dst = self.out_beta
        return compute_loop_gate_beta(
            cycle_input,
            self.weight,
            self.bias,
            dst,
            eps=self.eps,
            beta_dtype=self.beta_dtype,
        )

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
        if inplace:
            if out is not None and out is not cycle_output:
                raise ValueError("PreparedLoopDampGate apply_residual(inplace=True) cannot take a distinct out tensor")
            dst = cycle_output
        elif out is not None:
            dst = out
        elif self.out is not None:
            if self.out.shape != cycle_output.shape:
                raise ValueError(
                    f"PreparedLoopDampGate prepared out shape {tuple(self.out.shape)} "
                    f"does not match cycle_output shape {tuple(cycle_output.shape)}"
                )
            dst = self.out
        else:
            dst = None
        return apply_loop_damp_residual(cycle_input, cycle_output, beta, dst)


__all__ = [
    "DEFAULT_LOOP_GATE_EPS",
    "PreparedLoopDampGate",
    "apply_loop_damp_residual",
    "compute_loop_gate_beta",
]
