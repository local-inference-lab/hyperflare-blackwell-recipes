# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Fused QSA attention output gating and inactive-row masking.

Eliminates the unfused QSA output chain in Qwen3.8 / Qwen4 decoder layers:
  gate.reshape(...) -> sigmoid(gate) -> attended * sigmoid(gate)
  -> o_proj -> (request_ids < 0) -> masked_fill_(0)

Because eligible QSA ``o_proj`` layers have no bias and finite weights,
zeroing inactive rows (``request_ids < 0``) before ``o_proj`` produces
exact zero outputs while reading the strided gate slice directly from
``projected_qkv`` with zero intermediate copies. Inactive rows early-exit
before loading ``attended`` or ``projected_qkv``, preventing NaN/Inf
contamination from padded scratch rows.
"""

from __future__ import annotations

import contextlib

import torch
import triton
import triton.language as tl

_HEAD_DIM_SUPPORTED = 256


@triton.jit
def _qsa_gate_mask_bf16_kernel(
    ATTENDED,
    PROJECTED_QKV,
    REQUEST_IDS,
    OUT,
    ATT_STRIDE_M,
    ATT_STRIDE_H,
    QKV_STRIDE_M,
    OUT_STRIDE_M,
    Q_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
):
    """Fused strided gate sigmoid * attended with inactive-row zeroing (BF16)."""
    pid = tl.program_id(0)
    m = (pid // Q_HEADS).to(tl.int64)
    h = (pid % Q_HEADS).to(tl.int64)

    d = tl.arange(0, HEAD_DIM)
    out_ptrs = OUT + m * OUT_STRIDE_M + h * HEAD_DIM + d

    req_id = tl.load(REQUEST_IDS + m)
    if req_id < 0:
        tl.store(out_ptrs, tl.zeros((HEAD_DIM,), dtype=tl.bfloat16))
        return

    att = tl.load(ATTENDED + m * ATT_STRIDE_M + h * ATT_STRIDE_H + d, eviction_policy="evict_first").to(tl.float32)
    gate_col = h * (2 * HEAD_DIM) + HEAD_DIM
    gate = tl.load(PROJECTED_QKV + m * QKV_STRIDE_M + gate_col + d, eviction_policy="evict_first").to(tl.float32)
    sig = tl.sigmoid(gate).to(tl.bfloat16).to(tl.float32)
    gated = (att * sig).to(tl.bfloat16)
    tl.store(out_ptrs, gated)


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
    from torch._subclasses.functional_tensor import FunctionalTensor

    inner = value
    while isinstance(inner, FunctionalTensor):
        inner = inner.from_functional()
    return inner


def _validate_inputs(
    attended: torch.Tensor,
    projected_qkv: torch.Tensor,
    request_ids: torch.Tensor,
    q_heads: int,
    head_dim: int,
) -> tuple[int | torch.SymInt, int]:
    if type(q_heads) is not int or q_heads <= 0:
        raise ValueError(f"q_heads must be a positive int, got {q_heads!r}")
    if type(head_dim) is not int or head_dim <= 0:
        raise ValueError(f"head_dim must be a positive int, got {head_dim!r}")
    if attended.ndim != 3 or attended.shape[1] != q_heads or attended.shape[2] != head_dim:
        raise ValueError(
            f"attended must have shape [tokens, {q_heads}, {head_dim}], got {tuple(attended.shape)}"
        )
    tokens = attended.shape[0]
    q_width = q_heads * 2 * head_dim
    if projected_qkv.ndim != 2 or projected_qkv.shape[0] != tokens or projected_qkv.shape[1] < q_width:
        raise ValueError(
            f"projected_qkv must have shape [{tokens}, >= {q_width}], got {tuple(projected_qkv.shape)}"
        )
    if request_ids.ndim != 1 or request_ids.shape[0] != tokens:
        raise ValueError(
            f"request_ids must have shape [{tokens}], got {tuple(request_ids.shape)}"
        )
    if not (attended.device == projected_qkv.device == request_ids.device):
        raise ValueError("attended, projected_qkv, and request_ids must share one device")
    if not attended.is_floating_point():
        raise ValueError(f"attended must have a floating-point dtype, got {attended.dtype}")
    if attended.dtype != projected_qkv.dtype:
        raise ValueError(
            f"attended dtype {attended.dtype} must match projected_qkv dtype {projected_qkv.dtype}"
        )
    if request_ids.dtype not in (torch.int32, torch.int64):
        raise ValueError(f"request_ids must be int32 or int64, got {request_ids.dtype}")
    if attended.stride(2) != 1 or projected_qkv.stride(1) != 1 or not request_ids.is_contiguous():
        raise ValueError("attended last dim, projected_qkv last dim, and request_ids must be contiguous")
    return tokens, q_heads * head_dim


def qsa_gate_mask_reference(
    attended: torch.Tensor,
    projected_qkv: torch.Tensor,
    request_ids: torch.Tensor,
    *,
    q_heads: int,
    head_dim: int = _HEAD_DIM_SUPPORTED,
) -> torch.Tensor:
    """Reference PyTorch implementation of strided QSA gate + inactive-row masking."""
    tokens, k = _validate_inputs(attended, projected_qkv, request_ids, q_heads, head_dim)
    q_width = q_heads * 2 * head_dim
    gate = projected_qkv[:, :q_width].view(tokens, q_heads, 2 * head_dim)[..., head_dim:]
    if attended.dtype == torch.float64:
        gated = (attended * torch.sigmoid(gate)).reshape(tokens, k)
    else:
        sig = torch.sigmoid(gate.float()).to(attended.dtype)
        gated = (attended.float() * sig.float()).to(attended.dtype).reshape(tokens, k)
    return torch.where((request_ids < 0)[:, None], torch.zeros_like(gated), gated)


def _can_use_triton(attended: torch.Tensor, head_dim: int) -> bool:
    return (
        attended.device.type == "cuda"
        and attended.dtype == torch.bfloat16
        and head_dim == _HEAD_DIM_SUPPORTED
    )


def _launch_device_context(device: torch.device, *args: torch.Tensor | None):
    from torch._guards import detect_fake_mode
    from torch._subclasses.fake_tensor import is_fake
    from torch.fx.experimental.proxy_tensor import get_proxy_mode

    if device.type != "cuda" or not _has_cuda_device(device.index):
        return contextlib.nullcontext()
    if torch.compiler.is_dynamo_compiling():
        return torch.cuda.device(device)
    tensors = tuple(_unwrap_tensor(arg) for arg in args if isinstance(arg, torch.Tensor))
    if (
        get_proxy_mode() is not None
        or detect_fake_mode(tensors) is not None
        or any(is_fake(arg) or getattr(arg, "is_meta", False) for arg in tensors)
    ):
        return contextlib.nullcontext()
    return torch.cuda.device(device)


def qsa_gate_mask(
    attended: torch.Tensor,
    projected_qkv: torch.Tensor,
    request_ids: torch.Tensor,
    *,
    q_heads: int,
    head_dim: int = _HEAD_DIM_SUPPORTED,
) -> torch.Tensor:
    """Compute ``attended * sigmoid(gate)`` with inactive rows zeroed in one kernel."""
    from torch.fx.experimental.symbolic_shapes import statically_known_true

    tokens, k = _validate_inputs(attended, projected_qkv, request_ids, q_heads, head_dim)
    if not _can_use_triton(attended, head_dim):
        return qsa_gate_mask_reference(
            attended, projected_qkv, request_ids, q_heads=q_heads, head_dim=head_dim
        )
    out = torch.empty((tokens, k), dtype=attended.dtype, device=attended.device)
    if statically_known_true(tokens == 0):
        return out
    num_warps = 2 if statically_known_true(tokens >= 512) else 4
    with _launch_device_context(attended.device, attended, projected_qkv, request_ids):
        torch.library.wrap_triton(_qsa_gate_mask_bf16_kernel)[(tokens * q_heads,)](
            attended,
            projected_qkv,
            request_ids,
            out,
            attended.stride(0),
            attended.stride(1),
            projected_qkv.stride(0),
            out.stride(0),
            Q_HEADS=q_heads,
            HEAD_DIM=head_dim,
            num_warps=num_warps,
        )
    return out
