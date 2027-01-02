# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Kimi K3 single-kernel SiTU, RMSNorm and gating steps between projections.

Each kernel replaces a chain of small eager and generated kernels with one launch while keeping the
canonical rounding points: SiTU and gating compute in FP32 and round once; RMSNorm rounds the
normalized value to BF16 before applying its weight.
"""

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from hyperflare_recipes.components._cuda_device import cuda_device_context, same_operand_device


@triton.jit
def _situ(Source, Output, source_stride, output_stride, WIDTH: tl.constexpr, BLOCK: tl.constexpr):
    row, block = tl.program_id(0).to(tl.int64), tl.program_id(1)
    columns = block * BLOCK + tl.arange(0, BLOCK)
    valid = columns < WIDTH
    gate = tl.load(Source + row * source_stride + columns, valid, other=0., eviction_policy="evict_first").to(tl.float32)
    up = tl.load(Source + row * source_stride + WIDTH + columns, valid, other=0., eviction_policy="evict_first").to(tl.float32)
    sigmoid = 1. / (1. + tl.exp(-gate))
    value = 4. * libdevice.tanh(gate / 4.) * sigmoid * (25. * libdevice.tanh(up / 25.))
    tl.store(Output + row * output_stride + columns, value.to(Output.dtype.element_ty), valid)


def situ(gate_up, out):
    """``out = situ(gate_up)`` for gate/up halves of each row, matching ``model.situ``."""
    rows, width = out.shape
    if gate_up.shape != (rows, 2 * width) or gate_up.stride(-1) != 1 or out.stride(-1) != 1:
        raise ValueError("SiTU takes [rows, 2 * width] gate/up rows and writes [rows, width]")
    target_device, first_tensor = same_operand_device(gate_up, out, op_name="situ")
    block = min(1024, triton.next_power_of_2(width))
    with cuda_device_context(target_device, tensor=first_tensor):
        torch.library.wrap_triton(_situ)[(rows, triton.cdiv(width, block))](
            gate_up, out, gate_up.stride(0), out.stride(0), width, block, num_warps=4)
    return out


@triton.jit
def _rms_norm(Source, Weight, Output, Begin, source_stride, output_stride, eps, WIDTH: tl.constexpr,
              OUTPUT_WIDTH: tl.constexpr, OFFSET: tl.constexpr, BLOCK: tl.constexpr,
              SOURCE_CG: tl.constexpr = False):
    row = tl.program_id(0).to(tl.int64)
    columns = tl.arange(0, BLOCK)
    valid = columns < WIDTH
    if SOURCE_CG:
        value = tl.load(Source + row * source_stride + columns, valid, other=0., cache_modifier=".cg").to(tl.float32)
    else:
        value = tl.load(Source + row * source_stride + columns, valid, other=0.).to(tl.float32)
    normalized = (value * tl.rsqrt(tl.sum(value * value) / WIDTH + eps)).to(Output.dtype.element_ty)
    begin = tl.load(Begin) if OFFSET else 0
    keep = (columns >= begin) & (columns < begin + OUTPUT_WIDTH)
    weight = tl.load(Weight + columns - begin, keep, other=0.).to(tl.float32)
    tl.store(Output + row * output_stride + columns - begin, (weight * normalized.to(tl.float32)).to(Output.dtype.element_ty), keep)


def rms_norm_columns(source, weight, out, eps, begin=None):
    """Canonical RMSNorm over each full row of ``source``, writing ``out.shape[1]`` columns from ``begin``.

    ``weight`` holds the weights of the written columns only. ``begin`` is a one-element integer tensor, so
    tensor-parallel ranks share one compiled forward; ``None`` writes the leading columns.
    """
    rows, width = source.shape
    if out.shape[0] != rows or not 0 < out.shape[1] <= width or weight.shape != (out.shape[1],):
        raise ValueError("RMSNorm writes a column range of its rows")
    if source.stride(-1) != 1 or out.stride(-1) != 1:
        raise ValueError("RMSNorm rows must be contiguous")
    if begin is not None and (begin.shape != (1,) or begin.dtype not in (torch.int32, torch.int64)):
        raise ValueError("RMSNorm column offsets are one-element integer tensors")
    target_device, first_tensor = same_operand_device(source, weight, out, begin, op_name="rms_norm_columns")
    block = triton.next_power_of_2(width)
    with cuda_device_context(target_device, tensor=first_tensor):
        torch.library.wrap_triton(_rms_norm)[(rows,)](
            source, weight, out, source if begin is None else begin, source.stride(0), out.stride(0), float(eps),
            width, out.shape[1], begin is not None, block, False, num_warps=4 if block <= 2048 else 8)
    return out


@triton.jit
def _rms_norm_rows(Source, Output, source_stride, output_stride, eps, WIDTH: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    columns = tl.arange(0, BLOCK)
    valid = columns < WIDTH
    value = tl.load(Source + row * source_stride + columns, valid, other=0.).to(tl.float32)
    normalized = (value * tl.rsqrt(tl.sum(value * value) / WIDTH + eps)).to(Output.dtype.element_ty)
    tl.store(Output + row * output_stride + columns, normalized, valid)


def rms_norm_rows(source, out, eps):
    """Weightless canonical RMSNorm rounded to ``out.dtype``, matching the first stage of ``rms_norm_columns``."""
    rows, width = source.shape
    if out.shape != (rows, width) or source.stride(-1) != 1 or out.stride(-1) != 1:
        raise ValueError("RMSNorm rows require matching contiguous 2D tensors")
    target_device, first_tensor = same_operand_device(source, out, op_name="rms_norm_rows")
    block = triton.next_power_of_2(width)
    with cuda_device_context(target_device, tensor=first_tensor):
        torch.library.wrap_triton(_rms_norm_rows)[(rows,)](
            source, out, source.stride(0), out.stride(0), float(eps), width, block,
            num_warps=4 if block <= 2048 else 8)
    return out


@triton.jit
def _scale_columns(Source, Weight, Output, source_stride, output_stride, WIDTH: tl.constexpr, BLOCK: tl.constexpr):
    row, block = tl.program_id(0).to(tl.int64), tl.program_id(1)
    columns = block * BLOCK + tl.arange(0, BLOCK)
    valid = columns < WIDTH
    value = tl.load(Source + row * source_stride + columns, valid, other=0.).to(tl.float32)
    weight = tl.load(Weight + columns, valid, other=0.).to(tl.float32)
    tl.store(Output + row * output_stride + columns, (weight * value).to(Output.dtype.element_ty), valid)


def scale_columns(source, weight, out):
    """Multiply normalized columns by ``weight`` in FP32 and round to ``out.dtype``, matching ``rms_norm_columns``."""
    rows, width = source.shape
    if out.shape != (rows, width) or weight.shape != (width,) or source.stride(-1) != 1 or out.stride(-1) != 1:
        raise ValueError("column scaling requires matching contiguous 2D tensors and weight vector")
    target_device, first_tensor = same_operand_device(source, weight, out, op_name="scale_columns")
    block = min(1024, triton.next_power_of_2(width))
    with cuda_device_context(target_device, tensor=first_tensor):
        torch.library.wrap_triton(_scale_columns)[(rows, triton.cdiv(width, block))](
            source, weight, out, source.stride(0), out.stride(0), width, block, num_warps=4)
    return out


@triton.jit
def _sigmoid_gate(Value, Gate, value_stride, gate_stride, WIDTH: tl.constexpr, BLOCK: tl.constexpr):
    row, block = tl.program_id(0).to(tl.int64), tl.program_id(1)
    columns = block * BLOCK + tl.arange(0, BLOCK)
    valid = columns < WIDTH
    value = tl.load(Value + row * value_stride + columns, valid, other=0.).to(tl.float32)
    gate = tl.load(Gate + row * gate_stride + columns, valid, other=0.).to(tl.float32)
    gate = (1. / (1. + tl.exp(-gate))).to(Value.dtype.element_ty).to(tl.float32)
    tl.store(Value + row * value_stride + columns, (value * gate).to(Value.dtype.element_ty), valid)


def sigmoid_gate(value, gate):
    """``value.mul_(gate.sigmoid())`` with the sigmoid rounded to BF16 first, as the eager pair does."""
    rows, width = value.shape
    if gate.shape != value.shape or value.stride(-1) != 1 or gate.stride(-1) != 1:
        raise ValueError("sigmoid gating takes matching contiguous rows")
    target_device, first_tensor = same_operand_device(value, gate, op_name="sigmoid_gate")
    block = min(1024, triton.next_power_of_2(width))
    with cuda_device_context(target_device, tensor=first_tensor):
        torch.library.wrap_triton(_sigmoid_gate)[(rows, triton.cdiv(width, block))](
            value, gate, value.stride(0), gate.stride(0), width, block, num_warps=4)
    return value


@triton.jit
def _unpack_norm_q(Gathered, Weight, Out, g_row_stride, g_rank_stride, out_stride, eps,
                   LOCAL_Q: tl.constexpr, NORM_WIDTH: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    valid = cols < NORM_WIDTH
    rank = cols // LOCAL_Q
    offset = cols % LOCAL_Q
    value = tl.load(Gathered + row * g_row_stride + rank * g_rank_stride + offset,
                    mask=valid, other=0.0).to(tl.float32)
    normalized = (value * tl.rsqrt(tl.sum(value * value) / NORM_WIDTH + eps)).to(Out.dtype.element_ty)
    weight = tl.load(Weight + cols, mask=valid, other=0.0).to(tl.float32)
    tl.store(Out + row * out_stride + cols, (weight * normalized.to(tl.float32)).to(Out.dtype.element_ty), mask=valid)


@triton.jit
def _unpack_norm_kv_and_tail(Gathered, Weight, LatentOut, g_row_stride, g_rank_stride, lat_stride, eps,
                             LOCAL_Q: tl.constexpr, LOCAL_KV: tl.constexpr,
                             KV_NORM_WIDTH: tl.constexpr, TAIL_WIDTH: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    valid = cols < KV_NORM_WIDTH
    rank = cols // LOCAL_KV
    offset = LOCAL_Q + (cols % LOCAL_KV)
    value = tl.load(Gathered + row * g_row_stride + rank * g_rank_stride + offset,
                    mask=valid, other=0.0).to(tl.float32)
    normalized = (value * tl.rsqrt(tl.sum(value * value) / KV_NORM_WIDTH + eps)).to(LatentOut.dtype.element_ty)
    weight = tl.load(Weight + cols, mask=valid, other=0.0).to(tl.float32)
    tl.store(LatentOut + row * lat_stride + cols,
             (weight * normalized.to(tl.float32)).to(LatentOut.dtype.element_ty), mask=valid)
    if TAIL_WIDTH > 0:
        tail_cols = tl.arange(0, 64)
        tail_valid = tail_cols < TAIL_WIDTH
        tail_index = KV_NORM_WIDTH + tail_cols
        tail_rank = tail_index // LOCAL_KV
        tail_offset = LOCAL_Q + (tail_index % LOCAL_KV)
        tail_value = tl.load(Gathered + row * g_row_stride + tail_rank * g_rank_stride + tail_offset,
                             mask=tail_valid, other=0.0)
        tl.store(LatentOut + row * lat_stride + tail_index, tail_value, mask=tail_valid)


@triton.jit
def _unpack_norm_qkv(
    Gathered,
    QWeight,
    KVWeight,
    QOut,
    LatentOut,
    g_row_stride,
    g_rank_stride,
    q_out_stride,
    lat_stride,
    eps,
    LOCAL_Q: tl.constexpr,
    LOCAL_KV: tl.constexpr,
    Q_NORM_WIDTH: tl.constexpr,
    KV_NORM_WIDTH: tl.constexpr,
    TAIL_WIDTH: tl.constexpr,
    Q_BLOCK: tl.constexpr,
    KV_BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    branch = tl.program_id(1)
    if branch == 0:
        q_cols = tl.arange(0, Q_BLOCK)
        q_valid = q_cols < Q_NORM_WIDTH
        q_rank = q_cols // LOCAL_Q
        q_offset = q_cols % LOCAL_Q
        q_val = tl.load(
            Gathered + row * g_row_stride + q_rank * g_rank_stride + q_offset,
            mask=q_valid,
            other=0.0,
        ).to(tl.float32)
        q_norm = (q_val * tl.rsqrt(tl.sum(q_val * q_val) / Q_NORM_WIDTH + eps)).to(QOut.dtype.element_ty)
        q_w = tl.load(QWeight + q_cols, mask=q_valid, other=0.0).to(tl.float32)
        tl.store(
            QOut + row * q_out_stride + q_cols,
            (q_w * q_norm.to(tl.float32)).to(QOut.dtype.element_ty),
            mask=q_valid,
        )
    else:
        kv_cols = tl.arange(0, KV_BLOCK)
        kv_valid = kv_cols < KV_NORM_WIDTH
        kv_rank = kv_cols // LOCAL_KV
        kv_offset = LOCAL_Q + (kv_cols % LOCAL_KV)
        kv_val = tl.load(
            Gathered + row * g_row_stride + kv_rank * g_rank_stride + kv_offset,
            mask=kv_valid,
            other=0.0,
        ).to(tl.float32)
        kv_norm = (kv_val * tl.rsqrt(tl.sum(kv_val * kv_val) / KV_NORM_WIDTH + eps)).to(LatentOut.dtype.element_ty)
        kv_w = tl.load(KVWeight + kv_cols, mask=kv_valid, other=0.0).to(tl.float32)
        tl.store(
            LatentOut + row * lat_stride + kv_cols,
            (kv_w * kv_norm.to(tl.float32)).to(LatentOut.dtype.element_ty),
            mask=kv_valid,
        )
        if TAIL_WIDTH > 0:
            tail_cols = tl.arange(0, 64)
            tail_valid = tail_cols < TAIL_WIDTH
            tail_index = KV_NORM_WIDTH + tail_cols
            tail_rank = tail_index // LOCAL_KV
            tail_offset = LOCAL_Q + (tail_index % LOCAL_KV)
            tail_value = tl.load(
                Gathered + row * g_row_stride + tail_rank * g_rank_stride + tail_offset,
                mask=tail_valid,
                other=0.0,
            )
            tl.store(LatentOut + row * lat_stride + tail_index, tail_value, mask=tail_valid)


def unpack_and_rms_norm_qkv(gathered, local_q: int, local_kv: int, q_weight, kv_weight, q_norm_out, latent_out, eps: float):
    """Unpack rank-interleaved latents and apply canonical Q/KV RMSNorm and tail copy in one launch."""
    rows, world, width = gathered.shape
    q_width = q_norm_out.shape[1]
    kv_norm_width = kv_weight.shape[0]
    tail_width = latent_out.shape[1] - kv_norm_width
    if (local_q + local_kv > width or q_width > world * local_q or latent_out.shape[1] > world * local_kv
            or not 0 <= tail_width <= 64 or q_weight.shape != (q_width,)
            or q_norm_out.shape[0] != rows or latent_out.shape[0] != rows
            or gathered.stride(2) != 1 or q_norm_out.stride(1) != 1 or latent_out.stride(1) != 1):
        raise ValueError("fused latent unpacking requires complete rank shards, contiguous rows and at most 64 tail columns")
    target_device, first_tensor = same_operand_device(
        gathered, q_weight, kv_weight, q_norm_out, latent_out, op_name="unpack_and_rms_norm_qkv"
    )
    q_block = triton.next_power_of_2(q_width)
    kv_block = triton.next_power_of_2(kv_norm_width)
    warps = 4 if max(q_block, kv_block) <= 2048 else 8
    with cuda_device_context(target_device, tensor=first_tensor):
        torch.library.wrap_triton(_unpack_norm_qkv)[(rows, 2)](
            gathered, q_weight, kv_weight, q_norm_out, latent_out,
            gathered.stride(0), gathered.stride(1), q_norm_out.stride(0), latent_out.stride(0),
            float(eps), local_q, local_kv, q_width, kv_norm_width, tail_width, q_block, kv_block,
            num_warps=warps,
        )
