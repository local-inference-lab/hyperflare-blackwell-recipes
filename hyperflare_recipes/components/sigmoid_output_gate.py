# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Coalesced fused Triton sigmoid attention output gate.

Replaces the unfused BF16 output-gating sequence:

    (attended * torch.sigmoid(gate.view_as(attended))).flatten(1).contiguous()

with a single Triton kernel that reads contiguous ``attended`` and strided
``gate`` slices (such as the gate tail of a fused QKVG projection) with
``evict_first`` streaming hints and writes contiguous ``[tokens, width]``
output directly for the downstream output projection.
"""

from __future__ import annotations

import math

import torch
import triton
import triton.language as tl

from hyperflare_recipes.components._cuda_device import cuda_device_context, same_operand_device


def _select_tile_and_warps(width: int) -> tuple[int, int]:
    """Return ``(BLOCK_N, num_warps)`` keeping 8 BF16 elements (128 bits) per thread."""
    if width <= 256:
        return 256, 1
    if width < 1024:
        return 512, 2
    return 1024, 4


@triton.jit
def _sigmoid_output_gate_bf16_kernel(
    attended_ptr,
    gate_ptr,
    out_ptr,
    att_stride_m,
    gate_stride_m,
    out_stride_m,
    width: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    col_blk = tl.program_id(1).to(tl.int64)
    cols = col_blk * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = cols < width

    att = tl.load(
        attended_ptr + row * att_stride_m + cols,
        mask=mask,
        other=0.0,
        eviction_policy="evict_first",
    ).to(tl.float32)
    gate = tl.load(
        gate_ptr + row * gate_stride_m + cols,
        mask=mask,
        other=0.0,
        eviction_policy="evict_first",
    ).to(tl.float32)
    sig = tl.sigmoid(gate).to(tl.bfloat16).to(tl.float32)
    out = (att * sig).to(tl.bfloat16)
    tl.store(out_ptr + row * out_stride_m + cols, out, mask=mask)


def _row_view_stride(tensor: torch.Tensor) -> tuple[int | None, bool]:
    """Return ``(row_stride, is_row_contiguous)`` for a 2D or 3D tensor."""
    if tensor.ndim == 2:
        return int(tensor.stride(0)), tensor.stride(1) == 1
    if tensor.ndim == 3:
        ok = tensor.stride(2) == 1 and tensor.stride(1) == tensor.shape[2]
        return (int(tensor.stride(0)) if ok else None), ok
    return None, False


def _validate_inputs(
    attended: torch.Tensor,
    gate: torch.Tensor,
) -> tuple[int | torch.SymInt, int, torch.device | None, object | None]:
    if attended.ndim not in (2, 3):
        raise ValueError(f"sigmoid_output_gate requires 2D or 3D attended tensor, got {attended.ndim}D")
    if gate.ndim not in (2, 3):
        raise ValueError(f"sigmoid_output_gate requires 2D or 3D gate tensor, got {gate.ndim}D")
    tokens = attended.shape[0]
    if gate.shape[0] != tokens:
        raise ValueError(
            f"sigmoid_output_gate token mismatch: attended has {tokens}, gate has {gate.shape[0]}"
        )
    att_width = math.prod(attended.shape[1:])
    gate_width = math.prod(gate.shape[1:])
    if att_width != gate_width:
        raise ValueError(
            f"sigmoid_output_gate width mismatch: attended has {att_width}, gate has {gate_width}"
        )
    if attended.dtype != gate.dtype:
        raise ValueError(
            f"sigmoid_output_gate requires matching dtypes, got {attended.dtype} and {gate.dtype}"
        )
    target_device, first_tensor = same_operand_device(
        attended,
        gate,
        op_name="sigmoid_output_gate",
    )
    return tokens, att_width, target_device, first_tensor


def sigmoid_output_gate_reference(attended: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    """Reference BF16/FP32/FP64 sigmoid output gate matching PyTorch's unfused expression."""
    tokens = attended.shape[0]
    width = math.prod(attended.shape[1:])
    return (attended.reshape(tokens, width) * torch.sigmoid(gate.reshape(tokens, width))).contiguous()


def sigmoid_output_gate(attended: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    """Compute ``(attended * torch.sigmoid(gate)).reshape(tokens, width).contiguous()``."""
    from torch.fx.experimental.symbolic_shapes import statically_known_true

    tokens, width, target_device, first_tensor = _validate_inputs(attended, gate)
    att_stride, att_ok = _row_view_stride(attended)
    gate_stride, gate_ok = _row_view_stride(gate)
    can_triton = (
        attended.device.type == "cuda"
        and attended.dtype == torch.bfloat16
        and att_ok
        and gate_ok
        and att_stride is not None
        and gate_stride is not None
        and att_stride >= 0
        and gate_stride >= 0
        and type(width) is int
        and width > 0
    )
    if not can_triton:
        return sigmoid_output_gate_reference(attended, gate)
    out = torch.empty((tokens, width), dtype=attended.dtype, device=attended.device)
    if statically_known_true(tokens == 0):
        return out
    block_n, num_warps = _select_tile_and_warps(width)
    grid = (tokens, triton.cdiv(width, block_n))
    with cuda_device_context(target_device, tensor=first_tensor):
        torch.library.wrap_triton(_sigmoid_output_gate_bf16_kernel)[grid](
            attended,
            gate,
            out,
            att_stride,
            gate_stride,
            out.stride(0),
            width=width,
            BLOCK_N=block_n,
            num_warps=num_warps,
        )
    return out
