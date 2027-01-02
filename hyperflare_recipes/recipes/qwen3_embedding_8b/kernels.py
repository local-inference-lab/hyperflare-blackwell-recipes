# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""BF16 kernels for the packed Qwen3 encoder. Each residual belongs to one graph."""

import torch
import triton
import triton.language as tl


@triton.jit
def _add_norm(X, Delta, Weight, Out, Eps: tl.constexpr, Width: tl.constexpr):
    col = tl.arange(0, Width)
    i = tl.program_id(0) * Width + col
    x = tl.load(X + i)
    if Delta is not None:
        x += tl.load(Delta + i)
        tl.store(X + i, x)
    f = x.to(tl.float32)
    inv = tl.rsqrt(tl.sum(f * f, 0) / Width + Eps)
    tl.store(Out + i, (f * inv).to(tl.bfloat16) * tl.load(Weight + col))


def add_norm(x, delta, weight, eps):
    """Accumulate the residual in place and return the normalized activation."""
    out = torch.empty_like(x)
    _add_norm[(x.shape[0],)](x, delta, weight, out, eps, x.shape[1], num_warps=4)
    return out


@triton.jit
def _qk_rope(QKV, WQ, WK, Cos, Sin, Eps: tl.constexpr,
             Q: tl.constexpr, KV: tl.constexpr, D: tl.constexpr):
    head = tl.program_id(0)
    row = tl.program_id(1)
    col = tl.arange(0, D // 2)
    ptr = QKV + (row * (Q + 2 * KV) + head) * D + col
    x = tl.load(ptr).to(tl.float32)
    y = tl.load(ptr + D // 2).to(tl.float32)
    inv = tl.rsqrt(tl.sum(x * x + y * y, 0) / D + Eps)
    w = WQ if head < Q else WK
    a = (x * inv).to(tl.bfloat16) * tl.load(w + col)
    b = (y * inv).to(tl.bfloat16) * tl.load(w + col + D // 2)
    # Qwen repeats the same frequencies on both halves of each head.
    c = tl.load(Cos + row * D + col)
    s = tl.load(Sin + row * D + col)
    tl.store(ptr, a * c - b * s)
    tl.store(ptr + D // 2, b * c + a * s)


def qk_rope(qkv, wq, wk, cos, sin, eps, heads):
    """Update Q and K in the packed projection. The V slice stays untouched."""
    q, kv, _ = heads
    _qk_rope[(q + kv, qkv.shape[0])](qkv, wq, wk, cos, sin, eps, q, kv, qkv.shape[2],
                                    num_warps=1, enable_fp_fusion=False)


@triton.jit
def _swiglu(X, Width: tl.constexpr, Block: tl.constexpr):
    i = tl.program_id(0) * Block + tl.arange(0, Block)
    j = i + (i // Width) * Width
    x = tl.load(X + j).to(tl.float32)
    up = tl.load(X + j + Width)
    tl.store(X + j, (x * tl.sigmoid(x)).to(tl.bfloat16) * up)


def swiglu_(gate_up):
    """Overwrite each gate element after its only read. The down projection accepts the row stride."""
    width = gate_up.shape[1] // 2
    block = 1024
    _swiglu[(gate_up.shape[0] * width // block,)](gate_up, width, block)
    return gate_up[:, :width]
