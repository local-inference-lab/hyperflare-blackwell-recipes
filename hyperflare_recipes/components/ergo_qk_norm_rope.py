# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Fused per-head QK-RMSNorm, RoPE, and DSpark RMSNorm Triton kernels for Ergo."""

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from hyperflare_recipes.components._cuda_device import cuda_device_context, same_operand_device


def precompute_ergo_inv_freq(
    head_dim: int = 128,
    rope_theta: float = 1_000_000.0,
    *,
    device: torch.device | str = "cuda",
) -> torch.Tensor:
    """Precompute FP64 ``[head_dim // 2]`` inverse frequencies (512 B) for 1M-context phase-accurate RoPE."""
    if head_dim <= 0 or head_dim % 2 != 0:
        raise ValueError("head_dim must be a positive even integer")
    exponents = torch.arange(0, head_dim, 2, device=device, dtype=torch.float64) / float(head_dim)
    return (1.0 / (float(rope_theta) ** exponents)).contiguous()


def precompute_ergo_cos_sin(
    max_position: int,
    head_dim: int = 128,
    rope_theta: float = 1_000_000.0,
    *,
    device: torch.device | str = "cuda",
) -> torch.Tensor:
    """Precompute FP32 ``[max_position, head_dim]`` ``[cos | sin]`` table using FP64 rotary angles."""
    if head_dim <= 0 or head_dim % 2 != 0:
        raise ValueError("head_dim must be a positive even integer")
    inv_freq = precompute_ergo_inv_freq(head_dim, rope_theta, device=device)
    positions = torch.arange(max_position, device=device, dtype=torch.float64)
    angles = torch.outer(positions, inv_freq)
    return torch.cat((torch.cos(angles).to(torch.float32), torch.sin(angles).to(torch.float32)), dim=-1).contiguous()


@triton.jit
def _ergo_qk_norm_rope_pair(
    qkv_ptr,
    qkv_stride,
    positions_ptr,
    q_weight_ptr,
    k_weight_ptr,
    cos_sin_ptr,
    cos_sin_stride,
    tokens,
    tok64,
    token_mask,
    mask,
    head,
    is_q,
    out_ty: tl.constexpr,
    eps: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    APPLY_ROPE: tl.constexpr,
    USE_INV_FREQ: tl.constexpr,
):
    half: tl.constexpr = HEAD_DIM // 2
    pairs = tl.arange(0, half)[None, :]

    # Interleaved pairs (2i, 2i + 1) across each head.
    row = qkv_ptr + tok64 * qkv_stride + head * HEAD_DIM + 2 * pairs
    x0 = tl.load(row, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
    x1 = tl.load(row + 1, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)

    w_ptr = tl.where(is_q, q_weight_ptr, k_weight_ptr) + 2 * pairs
    w0 = tl.load(w_ptr).to(tl.float32)
    w1 = tl.load(w_ptr + 1).to(tl.float32)

    sum_sq = tl.sum(x0 * x0, axis=1) + tl.sum(x1 * x1, axis=1)
    rstd = tl.rsqrt(sum_sq / HEAD_DIM + eps)[:, None]
    # Round normalized Q/K to compute dtype (BF16) before RoPE to match reference semantics.
    n0 = (x0 * rstd * w0).to(out_ty)
    n1 = (x1 * rstd * w1).to(out_ty)

    if APPLY_ROPE:
        f0 = n0.to(tl.float32)
        f1 = n1.to(tl.float32)
        if USE_INV_FREQ:
            pos_f = tl.maximum(tl.load(positions_ptr + tokens, mask=token_mask, other=0), 0).to(tl.float64)[:, None]
            inv = tl.load(cos_sin_ptr + pairs).to(tl.float64)
            angles = pos_f * inv
            cos = libdevice.cos(angles).to(tl.float32)
            sin = libdevice.sin(angles).to(tl.float32)
        else:
            pos = tl.load(positions_ptr + tokens, mask=token_mask, other=0).to(tl.int64)[:, None]
            cs = cos_sin_ptr + pos * cos_sin_stride + pairs
            cos = tl.load(cs, mask=mask, other=1.0).to(tl.float32)
            sin = tl.load(cs + half, mask=mask, other=0.0).to(tl.float32)
        r0 = f0 * cos - f1 * sin
        r1 = f1 * cos + f0 * sin
        n0 = r0.to(out_ty)
        n1 = r1.to(out_ty)
    return n0, n1


@triton.jit
def _ergo_qk_norm_rope_kernel(
    qkv_ptr,
    qkv_stride,
    positions_ptr,
    q_weight_ptr,
    k_weight_ptr,
    cos_sin_ptr,
    cos_sin_stride,
    q_out_ptr,
    q_out_stride,
    k_out_ptr,
    k_out_stride,
    v_out_ptr,
    v_out_stride,
    num_tokens,
    eps: tl.constexpr,
    NUM_Q_HEADS: tl.constexpr,
    NUM_KV_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    APPLY_ROPE: tl.constexpr,
    USE_INV_FREQ: tl.constexpr,
    BLOCK_T: tl.constexpr,
):
    head = tl.program_id(1)
    tokens = tl.program_id(0) * BLOCK_T + tl.arange(0, BLOCK_T)
    token_mask = tokens < num_tokens
    mask = token_mask[:, None]
    tok64 = tokens.to(tl.int64)[:, None]
    cols = tl.arange(0, HEAD_DIM)[None, :]

    # Copy V heads into contiguous v_out directly inside the same launch.
    if head >= NUM_Q_HEADS + NUM_KV_HEADS:
        v_head = head - (NUM_Q_HEADS + NUM_KV_HEADS)
        src = qkv_ptr + tok64 * qkv_stride + head * HEAD_DIM + cols
        dst = v_out_ptr + tok64 * v_out_stride + v_head * HEAD_DIM + cols
        tl.store(dst, tl.load(src, mask=mask, other=0.0, eviction_policy="evict_first"), mask=mask)
        return

    is_q = head < NUM_Q_HEADS
    n0, n1 = _ergo_qk_norm_rope_pair(
        qkv_ptr,
        qkv_stride,
        positions_ptr,
        q_weight_ptr,
        k_weight_ptr,
        cos_sin_ptr,
        cos_sin_stride,
        tokens,
        tok64,
        token_mask,
        mask,
        head,
        is_q,
        q_out_ptr.dtype.element_ty,
        eps,
        HEAD_DIM,
        APPLY_ROPE,
        USE_INV_FREQ,
    )
    vals = tl.interleave(n0, n1)
    if is_q:
        q_out = q_out_ptr + tok64 * q_out_stride + head * HEAD_DIM + cols
        tl.store(q_out, vals, mask=mask)
    else:
        k_head = head - NUM_Q_HEADS
        k_out = k_out_ptr + tok64 * k_out_stride + k_head * HEAD_DIM + cols
        tl.store(k_out, vals, mask=mask)


@triton.jit
def _ergo_qk_norm_rope_scatter_kernel(
    qkv_ptr,
    qkv_stride,
    positions_ptr,
    q_weight_ptr,
    k_weight_ptr,
    cos_sin_ptr,
    cos_sin_stride,
    q_out_ptr,
    q_out_stride,
    k_cache_ptr,
    k_cache_s0,
    k_cache_s1,
    k_cache_s2,
    v_cache_ptr,
    v_cache_s0,
    v_cache_s1,
    v_cache_s2,
    cache_slots_ptr,
    cache_capacity,
    num_tokens,
    eps: tl.constexpr,
    NUM_Q_HEADS: tl.constexpr,
    NUM_KV_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    APPLY_ROPE: tl.constexpr,
    USE_INV_FREQ: tl.constexpr,
    CACHE_PAGE_SIZE: tl.constexpr,
    BLOCK_T: tl.constexpr,
):
    head = tl.program_id(1)
    tokens = tl.program_id(0) * BLOCK_T + tl.arange(0, BLOCK_T)
    token_mask = tokens < num_tokens
    mask = token_mask[:, None]
    tok64 = tokens.to(tl.int64)[:, None]
    cols = tl.arange(0, HEAD_DIM)[None, :]

    if head >= NUM_Q_HEADS + NUM_KV_HEADS:
        v_head = (head - (NUM_Q_HEADS + NUM_KV_HEADS)).to(tl.int64)
        slots = tl.load(cache_slots_ptr + tokens, mask=token_mask, other=-1).to(tl.int64)
        valid_slot = token_mask & (slots >= 0) & (slots < cache_capacity)
        if tl.sum(valid_slot.to(tl.int32), axis=0) == 0:
            return
        safe_slot = tl.where(valid_slot, slots, 0)
        page = (safe_slot // CACHE_PAGE_SIZE)[:, None]
        offset = (safe_slot - (safe_slot // CACHE_PAGE_SIZE) * CACHE_PAGE_SIZE)[:, None]
        slot_mask = valid_slot[:, None]
        src = qkv_ptr + tok64 * qkv_stride + head * HEAD_DIM + cols
        v_val = tl.load(src, mask=slot_mask, other=0.0, eviction_policy="evict_first")
        v_dst = v_cache_ptr + page * v_cache_s0 + offset * v_cache_s1 + v_head * v_cache_s2 + cols
        v_ty = v_cache_ptr.dtype.element_ty
        # Direct FP32 -> E4M3FN conversion emits saturating round-to-nearest-even matching b12x PagedKVWriteKernel.
        tl.store(v_dst, v_val.to(tl.float32).to(v_ty), mask=slot_mask)
        return

    is_q = head < NUM_Q_HEADS
    if not is_q:
        slots = tl.load(cache_slots_ptr + tokens, mask=token_mask, other=-1).to(tl.int64)
        valid_slot = token_mask & (slots >= 0) & (slots < cache_capacity)
        if tl.sum(valid_slot.to(tl.int32), axis=0) == 0:
            return

    n0, n1 = _ergo_qk_norm_rope_pair(
        qkv_ptr,
        qkv_stride,
        positions_ptr,
        q_weight_ptr,
        k_weight_ptr,
        cos_sin_ptr,
        cos_sin_stride,
        tokens,
        tok64,
        token_mask,
        mask,
        head,
        is_q,
        q_out_ptr.dtype.element_ty,
        eps,
        HEAD_DIM,
        APPLY_ROPE,
        USE_INV_FREQ,
    )
    if is_q:
        q_out = q_out_ptr + tok64 * q_out_stride + head * HEAD_DIM + cols
        tl.store(q_out, tl.interleave(n0, n1), mask=mask)
    else:
        k_head = (head - NUM_Q_HEADS).to(tl.int64)
        slots = tl.load(cache_slots_ptr + tokens, mask=token_mask, other=-1).to(tl.int64)
        valid_slot = token_mask & (slots >= 0) & (slots < cache_capacity)
        safe_slot = tl.where(valid_slot, slots, 0)
        page = (safe_slot // CACHE_PAGE_SIZE)[:, None]
        offset = (safe_slot - (safe_slot // CACHE_PAGE_SIZE) * CACHE_PAGE_SIZE)[:, None]
        slot_mask = valid_slot[:, None]
        k_ty = k_cache_ptr.dtype.element_ty
        k_vals = tl.interleave(n0.to(tl.float32).to(k_ty), n1.to(tl.float32).to(k_ty))
        k_dst = k_cache_ptr + page * k_cache_s0 + offset * k_cache_s1 + k_head * k_cache_s2 + cols
        tl.store(k_dst, k_vals, mask=slot_mask)


@triton.jit
def _ergo_qk_norm_rope_scatter_out_kernel(
    qkv_ptr,
    qkv_stride,
    positions_ptr,
    q_weight_ptr,
    k_weight_ptr,
    cos_sin_ptr,
    cos_sin_stride,
    q_out_ptr,
    q_out_stride,
    k_out_ptr,
    k_out_stride,
    v_out_ptr,
    v_out_stride,
    k_cache_ptr,
    k_cache_s0,
    k_cache_s1,
    k_cache_s2,
    v_cache_ptr,
    v_cache_s0,
    v_cache_s1,
    v_cache_s2,
    cache_slots_ptr,
    cache_capacity,
    num_tokens,
    eps: tl.constexpr,
    NUM_Q_HEADS: tl.constexpr,
    NUM_KV_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    APPLY_ROPE: tl.constexpr,
    USE_INV_FREQ: tl.constexpr,
    CACHE_PAGE_SIZE: tl.constexpr,
    WRITE_K_OUT: tl.constexpr,
    WRITE_V_OUT: tl.constexpr,
    BLOCK_T: tl.constexpr,
):
    head = tl.program_id(1)
    tokens = tl.program_id(0) * BLOCK_T + tl.arange(0, BLOCK_T)
    token_mask = tokens < num_tokens
    mask = token_mask[:, None]
    tok64 = tokens.to(tl.int64)[:, None]
    cols = tl.arange(0, HEAD_DIM)[None, :]

    if head >= NUM_Q_HEADS + NUM_KV_HEADS:
        v_head = (head - (NUM_Q_HEADS + NUM_KV_HEADS)).to(tl.int64)
        src = qkv_ptr + tok64 * qkv_stride + head * HEAD_DIM + cols
        v_val = tl.load(src, mask=mask, other=0.0, eviction_policy="evict_first")
        if WRITE_V_OUT:
            dst = v_out_ptr + tok64 * v_out_stride + v_head * HEAD_DIM + cols
            tl.store(dst, v_val, mask=mask)
        slots = tl.load(cache_slots_ptr + tokens, mask=token_mask, other=-1).to(tl.int64)
        valid_slot = token_mask & (slots >= 0) & (slots < cache_capacity)
        if tl.sum(valid_slot.to(tl.int32), axis=0) != 0:
            safe_slot = tl.where(valid_slot, slots, 0)
            page = (safe_slot // CACHE_PAGE_SIZE)[:, None]
            offset = (safe_slot - (safe_slot // CACHE_PAGE_SIZE) * CACHE_PAGE_SIZE)[:, None]
            slot_mask = valid_slot[:, None]
            v_dst = v_cache_ptr + page * v_cache_s0 + offset * v_cache_s1 + v_head * v_cache_s2 + cols
            v_ty = v_cache_ptr.dtype.element_ty
            tl.store(v_dst, v_val.to(tl.float32).to(v_ty), mask=slot_mask)
        return

    is_q = head < NUM_Q_HEADS
    n0, n1 = _ergo_qk_norm_rope_pair(
        qkv_ptr,
        qkv_stride,
        positions_ptr,
        q_weight_ptr,
        k_weight_ptr,
        cos_sin_ptr,
        cos_sin_stride,
        tokens,
        tok64,
        token_mask,
        mask,
        head,
        is_q,
        q_out_ptr.dtype.element_ty,
        eps,
        HEAD_DIM,
        APPLY_ROPE,
        USE_INV_FREQ,
    )
    if is_q:
        q_out = q_out_ptr + tok64 * q_out_stride + head * HEAD_DIM + cols
        tl.store(q_out, tl.interleave(n0, n1), mask=mask)
    else:
        k_head = (head - NUM_Q_HEADS).to(tl.int64)
        if WRITE_K_OUT:
            k_out = k_out_ptr + tok64 * k_out_stride + k_head * HEAD_DIM + cols
            tl.store(k_out, tl.interleave(n0, n1), mask=mask)
        slots = tl.load(cache_slots_ptr + tokens, mask=token_mask, other=-1).to(tl.int64)
        valid_slot = token_mask & (slots >= 0) & (slots < cache_capacity)
        if tl.sum(valid_slot.to(tl.int32), axis=0) != 0:
            safe_slot = tl.where(valid_slot, slots, 0)
            page = (safe_slot // CACHE_PAGE_SIZE)[:, None]
            offset = (safe_slot - (safe_slot // CACHE_PAGE_SIZE) * CACHE_PAGE_SIZE)[:, None]
            slot_mask = valid_slot[:, None]
            k_ty = k_cache_ptr.dtype.element_ty
            k_vals = tl.interleave(n0.to(tl.float32).to(k_ty), n1.to(tl.float32).to(k_ty))
            k_dst = k_cache_ptr + page * k_cache_s0 + offset * k_cache_s1 + k_head * k_cache_s2 + cols
            tl.store(k_dst, k_vals, mask=slot_mask)


def ergo_qk_norm_rope(
    qkv: torch.Tensor,
    *,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    num_q_heads: int,
    num_kv_heads: int,
    eps: float = 1e-12,
    positions: torch.Tensor | None = None,
    cos_sin_cache: torch.Tensor | None = None,
    q_out: torch.Tensor | None = None,
    k_out: torch.Tensor | None = None,
    v_out: torch.Tensor | None = None,
    k_cache: torch.Tensor | None = None,
    v_cache: torch.Tensor | None = None,
    cache_slots: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    """Run Ergo per-head QK-RMSNorm, optional interleaved-pair FP32 RoPE, and KV extraction or paged cache scatter.

    When ``k_cache``, ``v_cache``, and ``cache_slots`` are all None, returns contiguous
    ``(q_out, k_out, v_out)`` shaped ``([T, Hq, D], [T, Hkv, D], [T, Hkv, D])``.
    When ``k_cache``, ``v_cache``, and ``cache_slots`` are provided, scatters K and V directly
    into ``[num_pages, page_size, Hkv, D]`` FP8 or BF16 cache tensors (skipping negative or
    out-of-range slots) and writes ``k_out``/``v_out`` only when explicitly provided.
    When ``cos_sin_cache`` is None (Ergo global NoPE layers), RoPE is omitted.
    """
    if qkv.ndim != 2 or qkv.stride(1) != 1 or qkv.dtype != torch.bfloat16:
        raise ValueError("Ergo QK-norm/RoPE requires 2D BF16 packed QKV with unit inner stride")
    head_dim = int(q_weight.shape[0])
    if (head_dim & (head_dim - 1)) != 0 or head_dim <= 0:
        raise ValueError("Ergo QK-norm/RoPE requires power-of-two head_dim")
    expected_cols = (num_q_heads + 2 * num_kv_heads) * head_dim
    if qkv.shape[1] != expected_cols:
        raise ValueError(f"packed QKV width {qkv.shape[1]} != {(num_q_heads + 2 * num_kv_heads) * head_dim}")
    if q_weight.shape != (head_dim,) or k_weight.shape != (head_dim,):
        raise ValueError("q_weight and k_weight must have shape (head_dim,)")
    if q_weight.dtype != torch.float32 or k_weight.dtype != torch.float32:
        raise ValueError("q_weight and k_weight must be FP32")

    apply_rope = cos_sin_cache is not None
    use_inv_freq = False
    if apply_rope:
        if positions is None or positions.ndim != 1 or positions.shape[0] < qkv.shape[0]:
            raise ValueError("RoPE layers require 1D positions with length >= num_tokens")
        if (
            cos_sin_cache.ndim == 1
            and cos_sin_cache.shape[0] == head_dim // 2
            and cos_sin_cache.dtype in (torch.float64, torch.float32)
        ):
            use_inv_freq = True
        elif cos_sin_cache.ndim != 2 or cos_sin_cache.shape[1] != head_dim or cos_sin_cache.dtype != torch.float32:
            raise ValueError("cos_sin_cache must be FP64/FP32 [head_dim//2] inv_freq or FP32 [max_position, head_dim]")

    cache_flags = (k_cache is not None, v_cache is not None, cache_slots is not None)
    if any(cache_flags) and not all(cache_flags):
        raise ValueError("k_cache, v_cache, and cache_slots must all be provided together")
    scatter_kv = k_cache is not None
    if scatter_kv:
        if (
            k_cache.ndim != 4
            or v_cache.ndim != 4
            or k_cache.stride(3) != 1
            or v_cache.stride(3) != 1
            or k_cache.shape != v_cache.shape
            or k_cache.shape[1] <= 0
            or k_cache.shape[2] != num_kv_heads
            or k_cache.shape[3] != head_dim
        ):
            raise ValueError("k_cache and v_cache must have matching [pages, page_size, Hkv, D] layout with unit inner stride")
        if k_cache.dtype not in (torch.float8_e4m3fn, torch.bfloat16) or v_cache.dtype != k_cache.dtype:
            raise ValueError("k_cache and v_cache must share dtype float8_e4m3fn or bfloat16")
        if cache_slots.ndim != 1 or cache_slots.shape[0] < qkv.shape[0] or cache_slots.dtype not in (torch.int64, torch.int32):
            raise ValueError("cache_slots must be 1D int64/int32 with length >= num_tokens")

    target_device, first_tensor = same_operand_device(
        qkv,
        q_weight,
        k_weight,
        positions if apply_rope else None,
        cos_sin_cache,
        q_out,
        k_out,
        v_out,
        k_cache,
        v_cache,
        cache_slots,
        op_name="ergo_qk_norm_rope",
    )

    num_tokens = qkv.shape[0]
    if q_out is None:
        q_out = torch.empty((num_tokens, num_q_heads, head_dim), dtype=qkv.dtype, device=qkv.device)
    if not scatter_kv:
        if k_out is None:
            k_out = torch.empty((num_tokens, num_kv_heads, head_dim), dtype=qkv.dtype, device=qkv.device)
        if v_out is None:
            v_out = torch.empty((num_tokens, num_kv_heads, head_dim), dtype=qkv.dtype, device=qkv.device)
    if num_tokens == 0:
        return q_out, k_out, v_out

    q_size = num_q_heads * head_dim
    kv_size = num_kv_heads * head_dim
    q_flat = q_out.view(num_tokens, q_size)
    block_t = 16 if num_tokens >= 16 else max(1, triton.next_power_of_2(num_tokens))
    grid = (triton.cdiv(num_tokens, block_t), num_q_heads + 2 * num_kv_heads)
    if scatter_kv:
        page_size = int(k_cache.shape[1])
        cache_capacity = int(k_cache.shape[0]) * page_size
        if k_out is None and v_out is None:
            with cuda_device_context(target_device, tensor=first_tensor):
                torch.library.wrap_triton(_ergo_qk_norm_rope_scatter_kernel)[grid](
                    qkv,
                    qkv.stride(0),
                    positions if apply_rope else qkv,
                    q_weight,
                    k_weight,
                    cos_sin_cache if apply_rope else q_weight,
                    cos_sin_cache.stride(0) if (apply_rope and not use_inv_freq) else 0,
                    q_flat,
                    q_flat.stride(0),
                    k_cache,
                    k_cache.stride(0),
                    k_cache.stride(1),
                    k_cache.stride(2),
                    v_cache,
                    v_cache.stride(0),
                    v_cache.stride(1),
                    v_cache.stride(2),
                    cache_slots,
                    cache_capacity,
                    num_tokens,
                    eps=float(eps),
                    NUM_Q_HEADS=num_q_heads,
                    NUM_KV_HEADS=num_kv_heads,
                    HEAD_DIM=head_dim,
                    APPLY_ROPE=apply_rope,
                    USE_INV_FREQ=use_inv_freq,
                    CACHE_PAGE_SIZE=page_size,
                    BLOCK_T=block_t,
                    num_warps=4,
                    enable_fp_fusion=False,
                )
            return q_out, None, None
        write_k = k_out is not None
        write_v = v_out is not None
        k_flat = k_out.view(num_tokens, kv_size) if write_k else torch.empty((1,), dtype=qkv.dtype, device=qkv.device)
        v_flat = v_out.view(num_tokens, kv_size) if write_v else torch.empty((1,), dtype=qkv.dtype, device=qkv.device)
        with cuda_device_context(target_device, tensor=first_tensor):
            torch.library.wrap_triton(_ergo_qk_norm_rope_scatter_out_kernel)[grid](
                qkv,
                qkv.stride(0),
                positions if apply_rope else qkv,
                q_weight,
                k_weight,
                cos_sin_cache if apply_rope else q_weight,
                cos_sin_cache.stride(0) if (apply_rope and not use_inv_freq) else 0,
                q_flat,
                q_flat.stride(0),
                k_flat,
                k_flat.stride(0) if write_k else 0,
                v_flat,
                v_flat.stride(0) if write_v else 0,
                k_cache,
                k_cache.stride(0),
                k_cache.stride(1),
                k_cache.stride(2),
                v_cache,
                v_cache.stride(0),
                v_cache.stride(1),
                v_cache.stride(2),
                cache_slots,
                cache_capacity,
                num_tokens,
                eps=float(eps),
                NUM_Q_HEADS=num_q_heads,
                NUM_KV_HEADS=num_kv_heads,
                HEAD_DIM=head_dim,
                APPLY_ROPE=apply_rope,
                USE_INV_FREQ=use_inv_freq,
                CACHE_PAGE_SIZE=page_size,
                WRITE_K_OUT=write_k,
                WRITE_V_OUT=write_v,
                BLOCK_T=block_t,
                num_warps=4,
                enable_fp_fusion=False,
            )
        return q_out, k_out, v_out

    k_flat = k_out.view(num_tokens, kv_size)
    v_flat = v_out.view(num_tokens, kv_size)
    with cuda_device_context(target_device, tensor=first_tensor):
        torch.library.wrap_triton(_ergo_qk_norm_rope_kernel)[grid](
            qkv,
            qkv.stride(0),
            positions if apply_rope else qkv,
            q_weight,
            k_weight,
            cos_sin_cache if apply_rope else q_weight,
            cos_sin_cache.stride(0) if (apply_rope and not use_inv_freq) else 0,
            q_flat,
            q_flat.stride(0),
            k_flat,
            k_flat.stride(0),
            v_flat,
            v_flat.stride(0),
            num_tokens,
            eps=float(eps),
            NUM_Q_HEADS=num_q_heads,
            NUM_KV_HEADS=num_kv_heads,
            HEAD_DIM=head_dim,
            APPLY_ROPE=apply_rope,
            USE_INV_FREQ=use_inv_freq,
            BLOCK_T=block_t,
            num_warps=4,
            enable_fp_fusion=False,
        )
    return q_out, k_out, v_out


@triton.jit
def _dspark_rms_norm_kernel(
    x_ptr,
    x_stride,
    w_ptr,
    out_ptr,
    out_stride,
    num_rows,
    eps: tl.constexpr,
    HIDDEN: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    if row >= num_rows:
        return
    sum_sq = tl.zeros((BLOCK_H,), dtype=tl.float32)
    for start in tl.static_range(0, HIDDEN, BLOCK_H):
        cols = start + tl.arange(0, BLOCK_H)
        mask = cols < HIDDEN
        xv = tl.load(x_ptr + row * x_stride + cols, mask=mask, other=0.0).to(tl.float32)
        sum_sq += xv * xv
    rstd = tl.rsqrt(tl.sum(sum_sq, axis=0) / HIDDEN + eps)
    out_ty = out_ptr.dtype.element_ty
    for start in tl.static_range(0, HIDDEN, BLOCK_H):
        cols = start + tl.arange(0, BLOCK_H)
        mask = cols < HIDDEN
        xv = tl.load(x_ptr + row * x_stride + cols, mask=mask, other=0.0).to(tl.float32)
        wv = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        tl.store(out_ptr + row * out_stride + cols, (xv * rstd * wv).to(out_ty), mask=mask)


def dspark_rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """Fused FP32-accumulated RMSNorm for 2-D BF16 DSpark hidden states."""
    target_device, first_tensor = same_operand_device(x, weight, op_name="dspark_rms_norm")
    rows, hidden = x.shape
    out = torch.empty_like(x)
    if rows == 0:
        return out
    block_h = min(2048, triton.next_power_of_2(hidden))
    with cuda_device_context(target_device, tensor=first_tensor):
        torch.library.wrap_triton(_dspark_rms_norm_kernel)[(rows,)](
            x,
            x.stride(0),
            weight,
            out,
            out.stride(0),
            rows,
            eps=float(eps),
            HIDDEN=hidden,
            BLOCK_H=block_h,
            num_warps=8,
        )
    return out


@triton.jit
def _dspark_qk_norm_neox_rope_kernel(
    qkv_ptr,
    qkv_stride,
    positions_ptr,
    q_weight_ptr,
    k_weight_ptr,
    inv_freq_ptr,
    q_out_ptr,
    q_out_stride,
    k_out_ptr,
    k_out_stride,
    v_out_ptr,
    v_out_stride,
    num_tokens,
    eps: tl.constexpr,
    NUM_Q_HEADS: tl.constexpr,
    NUM_KV_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_T: tl.constexpr,
):
    head = tl.program_id(1)
    tokens = tl.program_id(0) * BLOCK_T + tl.arange(0, BLOCK_T)
    token_mask = tokens < num_tokens
    mask = token_mask[:, None]
    tok64 = tokens.to(tl.int64)[:, None]

    if head >= NUM_Q_HEADS + NUM_KV_HEADS:
        v_head = head - (NUM_Q_HEADS + NUM_KV_HEADS)
        cols = tl.arange(0, HEAD_DIM)[None, :]
        src = qkv_ptr + tok64 * qkv_stride + head * HEAD_DIM + cols
        dst = v_out_ptr + tok64 * v_out_stride + v_head * HEAD_DIM + cols
        tl.store(dst, tl.load(src, mask=mask, other=0.0, eviction_policy="evict_first"), mask=mask)
        return

    is_q = head < NUM_Q_HEADS
    half: tl.constexpr = HEAD_DIM // 2
    offs = tl.arange(0, half)[None, :]

    base = qkv_ptr + tok64 * qkv_stride + head * HEAD_DIM
    x0 = tl.load(base + offs, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
    x1 = tl.load(base + half + offs, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)

    w_ptr = tl.where(is_q, q_weight_ptr, k_weight_ptr)
    w0 = tl.load(w_ptr + offs).to(tl.float32)
    w1 = tl.load(w_ptr + half + offs).to(tl.float32)

    sum_sq = tl.sum(x0 * x0, axis=1) + tl.sum(x1 * x1, axis=1)
    rstd = tl.rsqrt(sum_sq / HEAD_DIM + eps)[:, None]
    out_ty = q_out_ptr.dtype.element_ty
    n0 = (x0 * rstd * w0).to(out_ty).to(tl.float32)
    n1 = (x1 * rstd * w1).to(out_ty).to(tl.float32)

    pos = tl.maximum(tl.load(positions_ptr + tokens, mask=token_mask, other=0), 0).to(tl.float64)[:, None]
    inv = tl.load(inv_freq_ptr + offs).to(tl.float64)
    angles = pos * inv
    cos = libdevice.cos(angles).to(tl.float32)
    sin = libdevice.sin(angles).to(tl.float32)
    r0 = (n0 * cos - n1 * sin).to(out_ty)
    r1 = (n1 * cos + n0 * sin).to(out_ty)

    if is_q:
        out_base = q_out_ptr + tok64 * q_out_stride + head * HEAD_DIM
    else:
        k_head = head - NUM_Q_HEADS
        out_base = k_out_ptr + tok64 * k_out_stride + k_head * HEAD_DIM
    tl.store(out_base + offs, r0, mask=mask)
    tl.store(out_base + half + offs, r1, mask=mask)


def dspark_qk_norm_neox_rope(
    qkv: torch.Tensor,
    *,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    inv_freq: torch.Tensor,
    positions: torch.Tensor,
    num_q_heads: int,
    num_kv_heads: int,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused Qwen3/NeoX half-split per-head QK-RMSNorm, RoPE, and contiguous V copy for DSpark."""
    target_device, first_tensor = same_operand_device(
        qkv, q_weight, k_weight, inv_freq, positions, op_name="dspark_qk_norm_neox_rope"
    )
    num_tokens = qkv.shape[0]
    head_dim = int(q_weight.shape[0])
    q_out = torch.empty((num_tokens, num_q_heads, head_dim), dtype=qkv.dtype, device=qkv.device)
    k_out = torch.empty((num_tokens, num_kv_heads, head_dim), dtype=qkv.dtype, device=qkv.device)
    v_out = torch.empty((num_tokens, num_kv_heads, head_dim), dtype=qkv.dtype, device=qkv.device)
    if num_tokens == 0:
        return q_out, k_out, v_out

    q_flat = q_out.view(num_tokens, num_q_heads * head_dim)
    k_flat = k_out.view(num_tokens, num_kv_heads * head_dim)
    v_flat = v_out.view(num_tokens, num_kv_heads * head_dim)
    block_t = 16 if num_tokens >= 16 else max(1, triton.next_power_of_2(num_tokens))
    grid = (triton.cdiv(num_tokens, block_t), num_q_heads + 2 * num_kv_heads)
    with cuda_device_context(target_device, tensor=first_tensor):
        torch.library.wrap_triton(_dspark_qk_norm_neox_rope_kernel)[grid](
            qkv,
            qkv.stride(0),
            positions,
            q_weight,
            k_weight,
            inv_freq,
            q_flat,
            q_flat.stride(0),
            k_flat,
            k_flat.stride(0),
            v_flat,
            v_flat.stride(0),
            num_tokens,
            eps=float(eps),
            NUM_Q_HEADS=num_q_heads,
            NUM_KV_HEADS=num_kv_heads,
            HEAD_DIM=head_dim,
            BLOCK_T=block_t,
            num_warps=4,
            enable_fp_fusion=False,
        )
    return q_out, k_out, v_out


@triton.jit
def _dspark_context_kv_norm_rope_write_5l_kernel(
    kv_ptr,
    kv_tok_stride,
    kv_layer_stride,
    key_norms_ptr,
    key_norms_stride,
    inv_freq_ptr,
    positions_ptr,
    slots_ptr,
    k0_ptr, v0_ptr,
    k1_ptr, v1_ptr,
    k2_ptr, v2_ptr,
    k3_ptr, v3_ptr,
    k4_ptr, v4_ptr,
    cache_slot_stride,
    cache_capacity,
    num_tokens,
    eps: tl.constexpr,
    NUM_KV_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_T: tl.constexpr,
):
    pid_lh = tl.program_id(1)
    layer = pid_lh // (2 * NUM_KV_HEADS)
    rem = pid_lh % (2 * NUM_KV_HEADS)
    is_v = rem >= NUM_KV_HEADS
    head = rem - NUM_KV_HEADS if is_v else rem

    tokens = tl.program_id(0) * BLOCK_T + tl.arange(0, BLOCK_T)
    token_mask = tokens < num_tokens
    slots = tl.load(slots_ptr + tokens, mask=token_mask, other=-1).to(tl.int64)
    live_mask = token_mask & (slots >= 0) & (slots < cache_capacity)
    if tl.sum(live_mask.to(tl.int32), axis=0) == 0:
        return

    tok64 = tokens.to(tl.int64)[:, None]
    slot64 = tl.where(live_mask, slots, 0)[:, None]
    mask = live_mask[:, None]
    kv_width: tl.constexpr = NUM_KV_HEADS * HEAD_DIM

    if is_v:
        cols = tl.arange(0, HEAD_DIM)[None, :]
        src = kv_ptr + tok64 * kv_tok_stride + layer * kv_layer_stride + kv_width + head * HEAD_DIM + cols
        vals = tl.load(src, mask=mask, other=0.0, eviction_policy="evict_first")
        dst_off = slot64 * cache_slot_stride + head * HEAD_DIM + cols
        if layer == 0:
            tl.store(v0_ptr + dst_off, vals, mask=mask)
        elif layer == 1:
            tl.store(v1_ptr + dst_off, vals, mask=mask)
        elif layer == 2:
            tl.store(v2_ptr + dst_off, vals, mask=mask)
        elif layer == 3:
            tl.store(v3_ptr + dst_off, vals, mask=mask)
        else:
            tl.store(v4_ptr + dst_off, vals, mask=mask)
        return

    half: tl.constexpr = HEAD_DIM // 2
    cols = tl.arange(0, half)[None, :]
    src_base = kv_ptr + tok64 * kv_tok_stride + layer * kv_layer_stride + head * HEAD_DIM + cols
    x0 = tl.load(src_base, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
    x1 = tl.load(src_base + half, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)

    w_base = key_norms_ptr + layer * key_norms_stride + cols
    w0 = tl.load(w_base).to(tl.float32)
    w1 = tl.load(w_base + half).to(tl.float32)

    sum_sq = tl.sum(x0 * x0, axis=1) + tl.sum(x1 * x1, axis=1)
    rstd = tl.rsqrt(sum_sq / HEAD_DIM + eps)[:, None]
    out_ty = k0_ptr.dtype.element_ty
    n0 = (x0 * rstd * w0).to(out_ty).to(tl.float32)
    n1 = (x1 * rstd * w1).to(out_ty).to(tl.float32)

    pos_f = tl.maximum(tl.load(positions_ptr + tokens, mask=token_mask, other=0), 0).to(tl.float64)[:, None]
    inv = tl.load(inv_freq_ptr + cols).to(tl.float64)
    angles = pos_f * inv
    cos = libdevice.cos(angles).to(tl.float32)
    sin = libdevice.sin(angles).to(tl.float32)
    r0 = (n0 * cos - n1 * sin).to(out_ty)
    r1 = (n1 * cos + n0 * sin).to(out_ty)

    dst_off = slot64 * cache_slot_stride + head * HEAD_DIM + cols
    if layer == 0:
        tl.store(k0_ptr + dst_off, r0, mask=mask)
        tl.store(k0_ptr + dst_off + half, r1, mask=mask)
    elif layer == 1:
        tl.store(k1_ptr + dst_off, r0, mask=mask)
        tl.store(k1_ptr + dst_off + half, r1, mask=mask)
    elif layer == 2:
        tl.store(k2_ptr + dst_off, r0, mask=mask)
        tl.store(k2_ptr + dst_off + half, r1, mask=mask)
    elif layer == 3:
        tl.store(k3_ptr + dst_off, r0, mask=mask)
        tl.store(k3_ptr + dst_off + half, r1, mask=mask)
    else:
        tl.store(k4_ptr + dst_off, r0, mask=mask)
        tl.store(k4_ptr + dst_off + half, r1, mask=mask)


def dspark_context_kv_norm_rope_write_5l(
    kv: torch.Tensor,
    *,
    key_norms: torch.Tensor,
    inv_freq: torch.Tensor,
    positions: torch.Tensor,
    slots: torch.Tensor,
    k_caches: tuple[torch.Tensor, ...],
    v_caches: tuple[torch.Tensor, ...],
    num_kv_heads: int,
    head_dim: int,
    eps: float = 1e-6,
) -> None:
    """Fuse 5-layer DSpark context key RMSNorm, NeoX RoPE, and paged BF16 KV cache write into one kernel."""
    if len(k_caches) != 5 or len(v_caches) != 5:
        raise ValueError("5-layer fused DSpark context writer requires exactly 5 key and value caches")
    target_device, first_tensor = same_operand_device(
        kv,
        key_norms,
        inv_freq,
        positions,
        slots,
        *k_caches,
        *v_caches,
        op_name="dspark_context_kv_norm_rope_write_5l",
    )
    num_tokens = kv.shape[0]
    if num_tokens == 0:
        return
    width = num_kv_heads * head_dim
    kv_3d = kv.view(num_tokens, 5, 2 * width)
    k_flat = [c.view(-1, width) for c in k_caches]
    v_flat = [c.view(-1, width) for c in v_caches]
    cache_capacity = min(c.shape[0] for c in (*k_flat, *v_flat))
    block_t = 16 if num_tokens >= 16 else max(1, triton.next_power_of_2(num_tokens))
    grid = (triton.cdiv(num_tokens, block_t), 5 * 2 * num_kv_heads)
    with cuda_device_context(target_device, tensor=first_tensor):
        torch.library.wrap_triton(_dspark_context_kv_norm_rope_write_5l_kernel)[grid](
            kv_3d,
            kv_3d.stride(0),
            kv_3d.stride(1),
            key_norms,
            key_norms.stride(0),
            inv_freq,
            positions,
            slots,
            k_flat[0], v_flat[0],
            k_flat[1], v_flat[1],
            k_flat[2], v_flat[2],
            k_flat[3], v_flat[3],
            k_flat[4], v_flat[4],
            k_flat[0].stride(0),
            cache_capacity,
            num_tokens,
            eps=float(eps),
            NUM_KV_HEADS=num_kv_heads,
            HEAD_DIM=head_dim,
            BLOCK_T=block_t,
            num_warps=4,
            enable_fp_fusion=False,
        )
