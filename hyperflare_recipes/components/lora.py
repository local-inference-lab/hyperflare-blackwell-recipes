# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Per-token low-rank updates to materialized projections.

The kernels multiply BF16 operands on Tensor Cores and accumulate in FP32. The
down projection reduces ``x @ a.T`` into an FP32 partial buffer. Decode row
counts split that reduction across CTAs so a small launch still occupies
multiple SMs; the up projection reduces the partials in a fixed order, so the
update is deterministic without atomics. Projections sharing one activation
run one grouped down launch and one up launch per output.
"""

from __future__ import annotations

from typing import NamedTuple

import torch
import triton
import triton.language as tl

MAX_LORA_RANK = 32
MAX_LORA_GROUP_RANK = 96

_BLOCK_M = 16
_BLOCK_N = 64
_BLOCK_K = 64
# Down CTAs a launch aims for when the row tiles alone leave SMs idle.
# Capped at 8 so the up-projection split-K partial reduction stays bounded on decode.
_DOWN_CTA_TARGET = 8


class LoraLaunchGeometry(NamedTuple):
    """Static down-projection launch shape for one activation row count."""

    tiles_m: int
    split_k: int
    down_ctas: int
    blocks_per_split: int
    block_m: int
    block_k: int
    block_r: int


def lora_launch_geometry(rows: int, inputs: int, rank_total: int) -> LoraLaunchGeometry:
    """Choose the down-projection launch shape from tensor shapes only.

    The K reduction splits across CTAs until the launch approaches
    ``_DOWN_CTA_TARGET`` CTAs, but only while every split still covers at least
    two K blocks. The choice never reads scale values, so each compiled graph
    keeps one fixed launch shape across CUDA graph replay and AOT compilation.
    """
    tiles_m = triton.cdiv(rows, _BLOCK_M)
    total_blocks = triton.cdiv(inputs, _BLOCK_K)
    split_cap = max(1, _DOWN_CTA_TARGET // tiles_m)
    split_cap = min(split_cap, max(1, total_blocks // 2))
    blocks_per_split = triton.cdiv(total_blocks, split_cap)
    split_k = triton.cdiv(total_blocks, blocks_per_split)
    return LoraLaunchGeometry(
        tiles_m=tiles_m,
        split_k=split_k,
        down_ctas=tiles_m * split_k,
        blocks_per_split=blocks_per_split,
        block_m=_BLOCK_M,
        block_k=_BLOCK_K,
        block_r=max(16, triton.next_power_of_2(rank_total)),
    )


@triton.jit(do_not_specialize=["M"])
def _lora_down_kernel(
    X,
    A,
    Scale,
    Partials,
    stride_x,
    stride_a,
    stride_scale,
    M,
    K: tl.constexpr,
    R: tl.constexpr,
    SPLIT_K: tl.constexpr,
    BLOCKS_PER_SPLIT: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_R: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    m = tl.program_id(0).to(tl.int64) * BLOCK_M + tl.arange(0, BLOCK_M)
    scales = tl.load(Scale + m * stride_scale, mask=m < M, other=0.0)
    if tl.sum((scales != 0.0).to(tl.int32), 0) == 0:
        return
    split = tl.program_id(1)
    r = tl.arange(0, BLOCK_R)
    acc = tl.zeros((BLOCK_M, BLOCK_R), tl.float32)
    first = split * BLOCKS_PER_SPLIT
    for block in range(BLOCKS_PER_SPLIT):
        k = (first + block) * BLOCK_K + tl.arange(0, BLOCK_K)
        columns = k[None, :] < K
        x = tl.load(
            X + m[:, None] * stride_x + k[None, :],
            (m[:, None] < M) & columns,
            other=0.0,
        ).to(tl.bfloat16)
        a = tl.load(
            A + r[:, None] * stride_a + k[None, :],
            (r[:, None] < R) & columns,
            other=0.0,
        ).to(tl.bfloat16)
        acc = tl.dot(x, tl.trans(a), acc, out_dtype=tl.float32)
    split_stride = M.to(tl.int64) * R
    dst = Partials + split.to(tl.int64) * split_stride + m[:, None] * R + r[None, :]
    tl.store(dst, acc, (m[:, None] < M) & (r[None, :] < R))


@triton.jit(do_not_specialize=["M"])
def _lora_up_kernel(
    Out,
    Partials,
    B,
    Scale,
    stride_out,
    stride_b,
    stride_scale,
    r_offset,
    M,
    N: tl.constexpr,
    R: tl.constexpr,
    R_TOTAL: tl.constexpr,
    SPLIT_K: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_R: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    m = tl.program_id(0).to(tl.int64) * BLOCK_M + tl.arange(0, BLOCK_M)
    scales = tl.load(Scale + m * stride_scale, mask=m < M, other=0.0)
    if tl.sum((scales != 0.0).to(tl.int32), 0) == 0:
        return
    n = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    r = tl.arange(0, BLOCK_R)
    rows = m[:, None] < M
    columns = r[None, :] < R
    coeff = tl.zeros((BLOCK_M, BLOCK_R), tl.float32)
    split_stride = M.to(tl.int64) * R_TOTAL
    for split in tl.static_range(SPLIT_K):
        coeff += tl.load(
            Partials
            + split * split_stride
            + m[:, None] * R_TOTAL
            + r_offset
            + r[None, :],
            rows & columns,
            other=0.0,
        )
    weights = tl.load(
        B + n[:, None] * stride_b + r[None, :],
        (n[:, None] < N) & (r[None, :] < R),
        other=0.0,
    ).to(tl.bfloat16)
    delta = tl.dot(
        (coeff * scales[:, None]).to(tl.bfloat16),
        tl.trans(weights),
        out_dtype=tl.float32,
    )
    # Disabled rows must not pass through a floating-point register, even in a mixed tile.
    active = (m[:, None] < M) & (scales[:, None] != 0.0) & (n[None, :] < N)
    dst = Out + m[:, None] * stride_out + n[None, :]
    base = tl.load(dst, active, other=0.0).to(tl.float32)
    tl.store(dst, base + delta, active)


def apply_lora_cuda_(out, x, a, b, scale, *, partials=None):
    """Update one disposable projection; auxiliary streams retain partials until the join."""
    apply_lora_group_cuda_([out], x, a, [b], scale, partials=partials)


def apply_lora_group_cuda_(outs, x, a_cat, bs, scale, *, partials=None):
    """Update projections that share one activation with a single down launch.

    ``outs[i]`` receives ``scale * ((x @ a_i.T) @ b_i.T)`` in place, where
    ``a_i`` is the row slice of ``a_cat`` matching ``bs[i].shape[1]``. Ranks
    come from the ``bs`` shapes and must sum to at most ``MAX_LORA_GROUP_RANK``.
    Rows with a zero scale stay bitwise untouched.
    """
    if len(outs) != len(bs) or not outs:
        raise ValueError("expected one LoRA B factor [N,R] per output")
    rows, inputs = x.shape
    if rows == 0:
        return
    ranks = []
    for out, b in zip(outs, bs, strict=True):
        if b.ndim != 2 or out.shape != (rows, b.shape[0]):
            raise ValueError(
                "each LoRA output must be [M,N] matching its B factor [N,R]"
            )
        if not 1 <= b.shape[1] <= MAX_LORA_RANK:
            raise ValueError(f"LoRA ranks must be in [1, {MAX_LORA_RANK}]")
        ranks.append(b.shape[1])
    rank_total = sum(ranks)
    if rank_total > MAX_LORA_GROUP_RANK:
        raise ValueError(
            f"grouped LoRA ranks sum to {rank_total}; supported is a sum of at most {MAX_LORA_GROUP_RANK}"
        )
    if a_cat.shape != (rank_total, inputs):
        raise ValueError(
            f"a_cat must be [{rank_total}, {inputs}] with one row block per projection"
        )
    geometry = lora_launch_geometry(rows, inputs, rank_total)
    shape = (geometry.split_k, rows, rank_total)
    if partials is None:
        partials = torch.empty(shape, device=x.device, dtype=torch.float32)
    elif (partials.shape != shape or partials.device != x.device
          or partials.dtype != torch.float32 or not partials.is_contiguous()):
        raise ValueError(f"LoRA split-K workspace must be contiguous FP32 {shape} on the activation device")
    torch.library.wrap_triton(_lora_down_kernel)[(geometry.tiles_m, geometry.split_k)](
        x,
        a_cat,
        scale,
        partials,
        x.stride(0),
        a_cat.stride(0),
        scale.stride(0),
        rows,
        K=inputs,
        R=rank_total,
        SPLIT_K=geometry.split_k,
        BLOCKS_PER_SPLIT=geometry.blocks_per_split,
        BLOCK_M=geometry.block_m,
        BLOCK_R=geometry.block_r,
        BLOCK_K=geometry.block_k,
        num_warps=4,
    )
    r_offset = 0
    for out, b, rank in zip(outs, bs, ranks, strict=True):
        torch.library.wrap_triton(_lora_up_kernel)[
            (geometry.tiles_m, triton.cdiv(out.shape[1], _BLOCK_N))
        ](
            out,
            partials,
            b,
            scale,
            out.stride(0),
            b.stride(0),
            scale.stride(0),
            r_offset,
            rows,
            N=out.shape[1],
            R=rank,
            R_TOTAL=rank_total,
            SPLIT_K=geometry.split_k,
            BLOCK_M=geometry.block_m,
            BLOCK_R=max(16, triton.next_power_of_2(rank)),
            BLOCK_N=_BLOCK_N,
            num_warps=4,
        )
        r_offset += rank
