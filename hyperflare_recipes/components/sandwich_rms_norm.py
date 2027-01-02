# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Fused two-stage sandwich RMSNorm and post-norm residual add for BF16 decoders.

Replaces the unfused two-kernel sandwich boundary:

    post_normed = rms_norm(branch, post_weight, eps=post_eps)
    hidden_new  = residual + post_normed
    next_input  = rms_norm(hidden_new, next_weight, eps=pre_eps)

with a single-pass row-parallel Triton kernel that keeps ``branch`` and
``hidden_new`` in registers across both reductions, cutting global memory traffic
from six ``[rows, hidden]`` tensor transfers to four (and three instead of five
for the single-stage post-norm residual add on final or steered layers).
"""

from __future__ import annotations

import math

import torch
import triton
import triton.language as tl

from hyperflare_recipes.components._cuda_device import cuda_device_context, same_operand_device

_MAX_TRITON_HIDDEN = 8192


def _select_block_and_warps(hidden: int) -> tuple[int, int]:
    """Return ``(BLOCK, num_warps)`` with zero register spills on SM120/SM121."""
    block = max(triton.next_power_of_2(hidden), 64)
    if block <= 256:
        return block, 2
    if block <= 1024:
        return block, 4
    if block <= 4096:
        return block, 8
    return block, 16


@triton.jit
def _sandwich_rms_norm_kernel(
    branch_ptr,
    residual_ptr,
    post_weight_ptr,
    next_weight_ptr,
    residual_out_ptr,
    next_input_ptr,
    branch_stride,
    residual_stride,
    residual_out_stride,
    next_input_stride,
    hidden_size: tl.constexpr,
    post_eps: tl.constexpr,
    pre_eps: tl.constexpr,
    ZERO_CENTERED: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    mask = cols < hidden_size

    branch = tl.load(
        branch_ptr + row * branch_stride + cols,
        mask=mask,
        other=0.0,
        eviction_policy="evict_first",
    ).to(tl.float32)
    post_rstd = tl.rsqrt(tl.sum(branch * branch, axis=0) / hidden_size + post_eps)
    post_w = tl.load(post_weight_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    if ZERO_CENTERED:
        post_w = 1.0 + post_w
    post_normed = (branch * post_rstd * post_w).to(tl.bfloat16)

    residual = tl.load(
        residual_ptr + row * residual_stride + cols,
        mask=mask,
        other=0.0,
        eviction_policy="evict_first",
    ).to(tl.float32)
    hidden_bf16 = (residual + post_normed.to(tl.float32)).to(tl.bfloat16)
    tl.store(residual_out_ptr + row * residual_out_stride + cols, hidden_bf16, mask=mask)

    hidden_f = hidden_bf16.to(tl.float32)
    pre_rstd = tl.rsqrt(tl.sum(hidden_f * hidden_f, axis=0) / hidden_size + pre_eps)
    next_w = tl.load(next_weight_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    if ZERO_CENTERED:
        next_w = 1.0 + next_w
    next_bf16 = (hidden_f * pre_rstd * next_w).to(tl.bfloat16)
    tl.store(next_input_ptr + row * next_input_stride + cols, next_bf16, mask=mask)


@triton.jit
def _post_rms_norm_residual_add_kernel(
    branch_ptr,
    residual_ptr,
    post_weight_ptr,
    residual_out_ptr,
    branch_stride,
    residual_stride,
    residual_out_stride,
    hidden_size: tl.constexpr,
    post_eps: tl.constexpr,
    ZERO_CENTERED: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    mask = cols < hidden_size

    branch = tl.load(
        branch_ptr + row * branch_stride + cols,
        mask=mask,
        other=0.0,
        eviction_policy="evict_first",
    ).to(tl.float32)
    post_rstd = tl.rsqrt(tl.sum(branch * branch, axis=0) / hidden_size + post_eps)
    post_w = tl.load(post_weight_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    if ZERO_CENTERED:
        post_w = 1.0 + post_w
    post_normed = (branch * post_rstd * post_w).to(tl.bfloat16)

    residual = tl.load(
        residual_ptr + row * residual_stride + cols,
        mask=mask,
        other=0.0,
        eviction_policy="evict_first",
    ).to(tl.float32)
    hidden_bf16 = (residual + post_normed.to(tl.float32)).to(tl.bfloat16)
    tl.store(residual_out_ptr + row * residual_out_stride + cols, hidden_bf16, mask=mask)


def _validate_eps(value: float, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite non-negative float, got {value!r}")
    eps = float(value)
    if not math.isfinite(eps) or eps < 0.0:
        raise ValueError(f"{name} must be a finite non-negative float, got {value!r}")
    return eps


def _validate_common(
    branch: torch.Tensor,
    residual: torch.Tensor,
    post_weight: torch.Tensor,
    next_weight: torch.Tensor | None,
    *,
    op_name: str,
) -> tuple[int | torch.SymInt, int, torch.device | None, object | None]:
    if branch.ndim != 2 or residual.ndim != 2 or residual.shape != branch.shape:
        raise ValueError(
            f"{op_name} requires equal-shaped 2D branch and residual tensors, "
            f"got {tuple(branch.shape)} and {tuple(residual.shape)}"
        )
    if branch.dtype != residual.dtype:
        raise ValueError(
            f"{op_name} requires matching branch and residual dtypes, "
            f"got {branch.dtype} and {residual.dtype}"
        )
    rows, hidden = branch.shape
    if isinstance(hidden, int) and hidden <= 0:
        raise ValueError(f"{op_name} requires positive hidden_size, got {hidden}")
    if post_weight.ndim != 1 or post_weight.shape[0] != hidden or not post_weight.is_contiguous():
        raise ValueError(
            f"{op_name} requires contiguous 1D post_weight of shape ({hidden},), "
            f"got {tuple(post_weight.shape)}"
        )
    if next_weight is not None and (
        next_weight.ndim != 1 or next_weight.shape[0] != hidden or not next_weight.is_contiguous()
    ):
        raise ValueError(
            f"{op_name} requires contiguous 1D next_weight of shape ({hidden},), "
            f"got {tuple(next_weight.shape)}"
        )
    target_device, first_tensor = same_operand_device(
        branch,
        residual,
        post_weight,
        next_weight,
        op_name=op_name,
    )
    return rows, hidden, target_device, first_tensor


def _can_use_triton(
    branch: torch.Tensor,
    residual: torch.Tensor,
    post_weight: torch.Tensor,
    next_weight: torch.Tensor | None,
    hidden: int | torch.SymInt,
) -> bool:
    weights = (post_weight,) if next_weight is None else (post_weight, next_weight)
    return (
        branch.device.type == "cuda"
        and branch.dtype == torch.bfloat16
        and residual.dtype == torch.bfloat16
        and branch.stride(1) == 1
        and residual.stride(1) == 1
        and branch.stride(0) >= 0
        and residual.stride(0) >= 0
        and all(w.dtype in (torch.bfloat16, torch.float32) for w in weights)
        and type(hidden) is int
        and 0 < hidden <= _MAX_TRITON_HIDDEN
    )


def _rms_norm_ref(x: torch.Tensor, weight: torch.Tensor, *, eps: float, zero_centered: bool) -> torch.Tensor:
    xf = x.float()
    rstd = torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
    scale = (1.0 + weight.float()) if zero_centered else weight.float()
    return (xf * rstd * scale).to(x.dtype)


def sandwich_rms_norm_reference(
    branch: torch.Tensor,
    residual: torch.Tensor,
    post_weight: torch.Tensor,
    next_weight: torch.Tensor,
    *,
    post_eps: float,
    pre_eps: float,
    zero_centered: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Reference implementation matching the two-stage BF16 sandwich RMSNorm contract."""
    post_normed = _rms_norm_ref(branch, post_weight, eps=post_eps, zero_centered=zero_centered)
    residual_out = (residual + post_normed).contiguous()
    next_input = _rms_norm_ref(residual_out, next_weight, eps=pre_eps, zero_centered=zero_centered).contiguous()
    return residual_out, next_input


def post_rms_norm_residual_add_reference(
    branch: torch.Tensor,
    residual: torch.Tensor,
    post_weight: torch.Tensor,
    *,
    eps: float,
    zero_centered: bool = True,
) -> torch.Tensor:
    """Reference implementation matching post-norm residual add."""
    post_normed = _rms_norm_ref(branch, post_weight, eps=eps, zero_centered=zero_centered)
    return (residual + post_normed).contiguous()


def sandwich_rms_norm(
    branch: torch.Tensor,
    residual: torch.Tensor,
    post_weight: torch.Tensor,
    next_weight: torch.Tensor,
    *,
    post_eps: float,
    pre_eps: float,
    zero_centered: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply fused ``post_norm(branch) + residual`` and ``pre_norm(residual_out)``.

    Returns ``(residual_out, next_input)`` as fresh contiguous tensors.
    """
    from torch.fx.experimental.symbolic_shapes import statically_known_true

    post_eps_f = _validate_eps(post_eps, "post_eps")
    pre_eps_f = _validate_eps(pre_eps, "pre_eps")
    zero_centered_b = bool(zero_centered)
    rows, hidden, target_device, first_tensor = _validate_common(
        branch,
        residual,
        post_weight,
        next_weight,
        op_name="sandwich_rms_norm",
    )
    if not _can_use_triton(branch, residual, post_weight, next_weight, hidden):
        return sandwich_rms_norm_reference(
            branch,
            residual,
            post_weight,
            next_weight,
            post_eps=post_eps_f,
            pre_eps=pre_eps_f,
            zero_centered=zero_centered_b,
        )
    residual_out = torch.empty((rows, hidden), dtype=residual.dtype, device=residual.device)
    next_input = torch.empty((rows, hidden), dtype=residual.dtype, device=residual.device)
    if statically_known_true(rows == 0):
        return residual_out, next_input
    block, num_warps = _select_block_and_warps(hidden)
    with cuda_device_context(target_device, tensor=first_tensor):
        torch.library.wrap_triton(_sandwich_rms_norm_kernel)[(rows,)](
            branch,
            residual,
            post_weight,
            next_weight,
            residual_out,
            next_input,
            branch.stride(0),
            residual.stride(0),
            residual_out.stride(0),
            next_input.stride(0),
            hidden_size=hidden,
            post_eps=post_eps_f,
            pre_eps=pre_eps_f,
            ZERO_CENTERED=zero_centered_b,
            BLOCK=block,
            num_warps=num_warps,
            enable_fp_fusion=False,
        )
    return residual_out, next_input


def post_rms_norm_residual_add(
    branch: torch.Tensor,
    residual: torch.Tensor,
    post_weight: torch.Tensor,
    *,
    eps: float,
    zero_centered: bool = True,
) -> torch.Tensor:
    """Apply fused ``residual + post_norm(branch)`` and return a fresh contiguous tensor."""
    from torch.fx.experimental.symbolic_shapes import statically_known_true

    eps_f = _validate_eps(eps, "eps")
    zero_centered_b = bool(zero_centered)
    rows, hidden, target_device, first_tensor = _validate_common(
        branch,
        residual,
        post_weight,
        None,
        op_name="post_rms_norm_residual_add",
    )
    if not _can_use_triton(branch, residual, post_weight, None, hidden):
        return post_rms_norm_residual_add_reference(
            branch,
            residual,
            post_weight,
            eps=eps_f,
            zero_centered=zero_centered_b,
        )
    residual_out = torch.empty((rows, hidden), dtype=residual.dtype, device=residual.device)
    if statically_known_true(rows == 0):
        return residual_out
    block, num_warps = _select_block_and_warps(hidden)
    with cuda_device_context(target_device, tensor=first_tensor):
        torch.library.wrap_triton(_post_rms_norm_residual_add_kernel)[(rows,)](
            branch,
            residual,
            post_weight,
            residual_out,
            branch.stride(0),
            residual.stride(0),
            residual_out.stride(0),
            hidden_size=hidden,
            post_eps=eps_f,
            ZERO_CENTERED=zero_centered_b,
            BLOCK=block,
            num_warps=num_warps,
            enable_fp_fusion=False,
        )
    return residual_out
