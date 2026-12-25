# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CUDA-graph-safe fused SM103 Triton operators for GLM-5.4 LoopLM MLA, DSA IndexShare, and damp gates.

Implements exact GLM-5.4 ``GlmLoopForConditionalGeneration`` math:
  1. Interleaved 3D MRoPE (``mrope_section=[8, 12, 12]``, ``qk_rope_head_dim=64``, ``rope_theta=8_000_000``)
  2. ``glm54_kv_norm_mrope_fp8_write``: fused RMSNorm(512, eps=1e-5) + interleaved 3D MRoPE(64)
     + 576-byte native FP8 E4M3 paged KV cache write (for Cycle-0 full bank and Cycle-1 128-tok SWA bank)
  3. ``glm54_q_mrope_fp8_pack``: fused interleaved 3D MRoPE(64) + 576-byte ``[q_abs, q_rope]`` FP8 pack
     for FlashInfer ``BatchSparseMLADecodePagedTSWrapper``
  4. ``glm54_indexer_k_norm_mrope_hadamard_fp8_write``: fused FP32 LayerNorm(128, eps=1e-6)
     + interleaved 3D MRoPE(64) + 128-pt orthonormal FP32 Walsh-Hadamard + 132-byte FP8+scale paged write
  5. ``glm54_indexer_q_mrope_hadamard_fp8_quant``: fused interleaved 3D MRoPE(64) + 128-pt orthonormal
     FP32 Walsh-Hadamard + per-head FP8 quantization folding ``q_scale * (128**-0.5) * (32**-0.5)``
     into FP32 indexer head weights for ``fp8_paged_mqa_logits``
  6. ``glm54_loop_damp_gate`` / ``glm54_loop_damp_blend``: unweighted FP32 RMSNorm + sigmoid gate
     and residual blend ``cycle_input + beta * (hidden - cycle_input)``
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from hyperflare_recipes.components.loop_gate import (
    apply_loop_damp_residual,
    compute_loop_gate_beta,
)

GLM54_MROPE_SECTION = (8, 12, 12)
GLM54_ROPE_DIM = 64
GLM54_ROPE_HALF = 32
GLM54_ROPE_THETA = 8_000_000.0
GLM54_KV_LORA_RANK = 512
GLM54_MLA_HEADS = 64
GLM54_INDEX_HEADS = 32
GLM54_INDEX_DIM = 128
GLM54_FP8_MAX = 448.0


def compute_mrope_axes(mrope_section: tuple[int, int, int] = GLM54_MROPE_SECTION) -> list[int]:
    """Compute GLM-5.4 interleaved 3D MRoPE axis indices per frequency pair."""
    remaining = list(mrope_section)
    axes: list[int] = []
    for pair in range(sum(remaining)):
        axis = pair % 3
        while remaining[axis] == 0:
            axis = (axis + 1) % 3
        axes.append(axis)
        remaining[axis] -= 1
    return axes


def make_glm54_rope_tables(
    device: torch.device | str,
    *,
    rope_theta: float = GLM54_ROPE_THETA,
    mrope_section: tuple[int, int, int] = GLM54_MROPE_SECTION,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return ``(inv_freq [32] fp32, mrope_axes [32] int32)`` on ``device``."""
    dim = 2 * sum(mrope_section)
    inv_freq = 1.0 / (rope_theta ** (torch.arange(0, dim, 2, dtype=torch.float32, device=device) / dim))
    axes = torch.tensor(compute_mrope_axes(mrope_section), dtype=torch.int32, device=device)
    return inv_freq.contiguous(), axes.contiguous()


def make_hadamard_matrix_128(device: torch.device | str) -> torch.Tensor:
    """Return orthonormal 128x128 Sylvester Walsh-Hadamard matrix in FP32 (``H @ H.T == I``)."""
    h = torch.tensor([[1.0]], dtype=torch.float32)
    for _ in range(7):
        h = torch.cat((torch.cat((h, h), dim=1), torch.cat((h, -h), dim=1)), dim=0)
    return (h * (128.0 ** -0.5)).to(device=device).contiguous()


@triton.jit
def _load_mrope_cos_sin(
    PositionsPtr,
    InvFreqPtr,
    AxesPtr,
    tok_idx,
    IS_3D: tl.constexpr,
    POS_STRIDE: tl.constexpr,
):
    """Compute 32-pair (cos, sin) in FP32 for token ``tok_idx`` under 1D or 3D MRoPE."""
    offs = tl.arange(0, 32)
    inv_f = tl.load(InvFreqPtr + offs).to(tl.float32)
    if IS_3D:
        axis = tl.load(AxesPtr + offs).to(tl.int64)
        pos = tl.load(PositionsPtr + axis * POS_STRIDE + tok_idx).to(tl.float32)
    else:
        pos = tl.load(PositionsPtr + tok_idx).to(tl.float32)
    angle = pos * inv_f
    return tl.cos(angle), tl.sin(angle)


@triton.jit
def _apply_interleave_rope_64(
    BasePtr,
    cos,
    sin,
):
    """Load 64 interleaved values ``(x0,x1,...)`` and return concatenated halves ``(re[32], im[32])`` in FP32."""
    offs = tl.arange(0, 32)
    x_even = tl.load(BasePtr + 2 * offs).to(tl.float32)
    x_odd = tl.load(BasePtr + 2 * offs + 1).to(tl.float32)
    re = x_even * cos - x_odd * sin
    im = x_odd * cos + x_even * sin
    return re, im


# ---------------------------------------------------------------------------
# 1. Fused KV RMSNorm(512) + interleaved 3D MRoPE(64) + 576B FP8 paged write
# ---------------------------------------------------------------------------


@triton.jit
def _glm54_kv_norm_mrope_fp8_write_kernel(
    KvAPtr,
    KvAStride,
    KvAOffset,
    NormWPtr,
    PositionsPtr,
    InvFreqPtr,
    AxesPtr,
    SlotPtr,
    KvCacheFp8Ptr,
    KvNormBf16Ptr,
    KvScaleInvPtr,
    NUM_TOKENS,
    RMS_EPS: tl.constexpr,
    IS_3D: tl.constexpr,
    POS_STRIDE,
    HAS_NORM_OUT: tl.constexpr,
    HAS_KV_SCALE_INV: tl.constexpr,
):
    tok = tl.program_id(0)
    if tok >= NUM_TOKENS:
        return
    slot = tl.load(SlotPtr + tok).to(tl.int64)
    if slot < 0:
        return

    row_ptr = KvAPtr + tok.to(tl.int64) * KvAStride + KvAOffset
    offs512 = tl.arange(0, 512)
    kv_raw = tl.load(row_ptr + offs512).to(tl.float32)
    norm_w = tl.load(NormWPtr + offs512).to(tl.float32)
    var = tl.sum(kv_raw * kv_raw, axis=0) * (1.0 / 512.0)
    kv_norm = kv_raw * tl.rsqrt(var + RMS_EPS) * norm_w

    if HAS_NORM_OUT:
        tl.store(KvNormBf16Ptr + tok.to(tl.int64) * 512 + offs512, kv_norm.to(tl.bfloat16))

    cos, sin = _load_mrope_cos_sin(PositionsPtr, InvFreqPtr, AxesPtr, tok.to(tl.int64), IS_3D, POS_STRIDE)
    k_re, k_im = _apply_interleave_rope_64(row_ptr + 512, cos, sin)

    if HAS_KV_SCALE_INV:
        sc = tl.load(KvScaleInvPtr).to(tl.float32)
        kv_norm = kv_norm * sc
        k_re = k_re * sc
        k_im = k_im * sc

    kv_fp8 = tl.clamp(kv_norm, -448.0, 448.0).to(tl.float8e4nv)
    k_re_fp8 = tl.clamp(k_re, -448.0, 448.0).to(tl.float8e4nv)
    k_im_fp8 = tl.clamp(k_im, -448.0, 448.0).to(tl.float8e4nv)

    dst = KvCacheFp8Ptr + slot * 576
    tl.store(dst + offs512, kv_fp8)
    offs32 = tl.arange(0, 32)
    tl.store(dst + 512 + offs32, k_re_fp8)
    tl.store(dst + 544 + offs32, k_im_fp8)


def glm54_kv_norm_mrope_fp8_write(
    kv_a: torch.Tensor,
    norm_weight: torch.Tensor,
    positions: torch.Tensor,
    inv_freq: torch.Tensor,
    mrope_axes: torch.Tensor,
    slot_mapping: torch.Tensor,
    kv_cache_fp8: torch.Tensor,
    *,
    kv_a_col_offset: int = 0,
    kv_norm_bf16_out: torch.Tensor | None = None,
    kv_scale_inv: torch.Tensor | None = None,
    rms_eps: float = 1e-5,
) -> None:
    """Fused KV RMSNorm(512) + interleaved 3D MRoPE(64) + 576-byte native FP8 paged cache write."""
    num_tokens = int(kv_a.shape[0])
    is_3d = positions.ndim == 2
    pos_stride = int(positions.stride(0)) if is_3d else 0
    kv_flat = kv_cache_fp8.view(torch.float8_e4m3fn).reshape(-1)
    dummy_bf16 = kv_a
    dummy_f32 = inv_freq
    _glm54_kv_norm_mrope_fp8_write_kernel[(num_tokens,)](
        kv_a,
        int(kv_a.stride(0)),
        int(kv_a_col_offset),
        norm_weight,
        positions,
        inv_freq,
        mrope_axes,
        slot_mapping,
        kv_flat,
        kv_norm_bf16_out if kv_norm_bf16_out is not None else dummy_bf16,
        kv_scale_inv if kv_scale_inv is not None else dummy_f32,
        num_tokens,
        RMS_EPS=rms_eps,
        IS_3D=is_3d,
        POS_STRIDE=pos_stride,
        HAS_NORM_OUT=kv_norm_bf16_out is not None,
        HAS_KV_SCALE_INV=kv_scale_inv is not None,
        num_warps=4,
    )


# ---------------------------------------------------------------------------
# 2. Fused Q interleaved 3D MRoPE(64) + [q_abs(512), q_rope(64)] 576B FP8 pack
# ---------------------------------------------------------------------------


@triton.jit
def _glm54_q_mrope_fp8_pack_kernel(
    QAbsPtr,
    QAbsTokStride,
    QAbsHeadStride,
    QRopePtr,
    QRopeTokStride,
    QRopeHeadStride,
    PositionsPtr,
    InvFreqPtr,
    AxesPtr,
    QOutFp8Ptr,
    QScaleInvPtr,
    NUM_TOKENS,
    NUM_HEADS: tl.constexpr,
    HEADS_PER_CTA: tl.constexpr,
    IS_3D: tl.constexpr,
    POS_STRIDE,
    HAS_Q_SCALE_INV: tl.constexpr,
):
    tok = tl.program_id(0)
    h_blk = tl.program_id(1)
    if tok >= NUM_TOKENS:
        return

    tok64 = tok.to(tl.int64)
    cos, sin = _load_mrope_cos_sin(PositionsPtr, InvFreqPtr, AxesPtr, tok64, IS_3D, POS_STRIDE)
    offs512 = tl.arange(0, 512)
    offs32 = tl.arange(0, 32)
    sc = tl.load(QScaleInvPtr).to(tl.float32) if HAS_Q_SCALE_INV else 1.0

    h0 = h_blk * HEADS_PER_CTA
    for dh in tl.static_range(HEADS_PER_CTA):
        head = h0 + dh
        if head < NUM_HEADS:
            head64 = head.to(tl.int64)
            q_abs = tl.load(QAbsPtr + tok64 * QAbsTokStride + head64 * QAbsHeadStride + offs512).to(tl.float32)
            q_rope_base = QRopePtr + tok64 * QRopeTokStride + head64 * QRopeHeadStride
            q_re, q_im = _apply_interleave_rope_64(q_rope_base, cos, sin)
            if HAS_Q_SCALE_INV:
                q_abs = q_abs * sc
                q_re = q_re * sc
                q_im = q_im * sc
            dst = QOutFp8Ptr + (tok64 * NUM_HEADS + head64) * 576
            tl.store(dst + offs512, tl.clamp(q_abs, -448.0, 448.0).to(tl.float8e4nv))
            tl.store(dst + 512 + offs32, tl.clamp(q_re, -448.0, 448.0).to(tl.float8e4nv))
            tl.store(dst + 544 + offs32, tl.clamp(q_im, -448.0, 448.0).to(tl.float8e4nv))


def glm54_q_mrope_fp8_pack(
    q_abs: torch.Tensor,
    q_rope_raw: torch.Tensor,
    positions: torch.Tensor,
    inv_freq: torch.Tensor,
    mrope_axes: torch.Tensor,
    q_out_fp8: torch.Tensor,
    *,
    q_scale_inv: torch.Tensor | None = None,
) -> torch.Tensor:
    """Pack absorbed ``q_abs [M, H, 512]`` + interleaved 3D MRoPE ``q_rope_raw [M, H, 64]`` into FP8 ``[M, H, 576]``."""
    num_tokens, num_heads = int(q_abs.shape[0]), int(q_abs.shape[1])
    is_3d = positions.ndim == 2
    pos_stride = int(positions.stride(0)) if is_3d else 0
    heads_per_cta = 16 if (num_tokens >= 64 and num_heads % 16 == 0) else 1
    _glm54_q_mrope_fp8_pack_kernel[(num_tokens, triton.cdiv(num_heads, heads_per_cta))](
        q_abs,
        int(q_abs.stride(0)),
        int(q_abs.stride(1)),
        q_rope_raw,
        int(q_rope_raw.stride(0)),
        int(q_rope_raw.stride(1)),
        positions,
        inv_freq,
        mrope_axes,
        q_out_fp8.view(torch.float8_e4m3fn).reshape(-1),
        q_scale_inv if q_scale_inv is not None else inv_freq,
        num_tokens,
        NUM_HEADS=num_heads,
        HEADS_PER_CTA=heads_per_cta,
        IS_3D=is_3d,
        POS_STRIDE=pos_stride,
        HAS_Q_SCALE_INV=q_scale_inv is not None,
        num_warps=4,
    )
    return q_out_fp8


# ---------------------------------------------------------------------------
# 3. Fused Indexer K: FP32 LayerNorm(128) + 3D MRoPE(64) + 128-pt Hadamard + 132B FP8 write
# ---------------------------------------------------------------------------


@triton.jit
def _fwht_128(v):
    """Exact FP32 orthonormal 128-pt Walsh-Hadamard transform via 7 in-register butterfly stages."""
    a, b = tl.split(tl.reshape(v, (64, 2)))
    v = tl.reshape(tl.join(a + b, a - b), (128,))
    t = tl.trans(tl.reshape(v, (32, 2, 2)), (0, 2, 1))
    a, b = tl.split(t)
    v = tl.reshape(tl.trans(tl.join(a + b, a - b), (0, 2, 1)), (128,))
    t = tl.trans(tl.reshape(v, (16, 2, 4)), (0, 2, 1))
    a, b = tl.split(t)
    v = tl.reshape(tl.trans(tl.join(a + b, a - b), (0, 2, 1)), (128,))
    t = tl.trans(tl.reshape(v, (8, 2, 8)), (0, 2, 1))
    a, b = tl.split(t)
    v = tl.reshape(tl.trans(tl.join(a + b, a - b), (0, 2, 1)), (128,))
    t = tl.trans(tl.reshape(v, (4, 2, 16)), (0, 2, 1))
    a, b = tl.split(t)
    v = tl.reshape(tl.trans(tl.join(a + b, a - b), (0, 2, 1)), (128,))
    t = tl.trans(tl.reshape(v, (2, 2, 32)), (0, 2, 1))
    a, b = tl.split(t)
    v = tl.reshape(tl.trans(tl.join(a + b, a - b), (0, 2, 1)), (128,))
    t = tl.trans(tl.reshape(v, (2, 64)), (1, 0))
    a, b = tl.split(t)
    v = tl.reshape(tl.trans(tl.join(a + b, a - b), (1, 0)), (128,))
    return v * 0.08838834764831845  # 128 ** -0.5


@triton.jit
def _glm54_indexer_k_norm_mrope_hadamard_fp8_write_kernel(
    WkOutPtr,
    WkStride,
    WkColOffset,
    NormWPtr,
    NormBPtr,
    PositionsPtr,
    InvFreqPtr,
    AxesPtr,
    SlotPtr,
    IndexCacheU8Ptr,
    IndexPageStride,
    NUM_TOKENS,
    LN_EPS: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    IS_3D: tl.constexpr,
    POS_STRIDE,
):
    tok = tl.program_id(0)
    if tok >= NUM_TOKENS:
        return
    slot = tl.load(SlotPtr + tok).to(tl.int64)
    if slot < 0:
        return

    row_ptr = WkOutPtr + tok.to(tl.int64) * WkStride + WkColOffset
    offs128 = tl.arange(0, 128)
    k_raw = tl.load(row_ptr + offs128).to(tl.float32)

    # Exact FP32 LayerNorm(128, eps=1e-6)
    mean = tl.sum(k_raw, axis=0) * (1.0 / 128.0)
    centered = k_raw - mean
    var = tl.sum(centered * centered, axis=0) * (1.0 / 128.0)
    nw = tl.load(NormWPtr + offs128).to(tl.float32)
    nb = tl.load(NormBPtr + offs128).to(tl.float32)
    k_ln = centered * tl.rsqrt(var + LN_EPS) * nw + nb

    # Split [k_rot (0:64), k_pass (64:128)], apply interleaved 3D MRoPE to k_rot, then in-register FWHT-128
    cos, sin = _load_mrope_cos_sin(PositionsPtr, InvFreqPtr, AxesPtr, tok.to(tl.int64), IS_3D, POS_STRIDE)
    k_rot, k_pass = tl.split(tl.trans(tl.reshape(k_ln, (2, 64)), (1, 0)))
    k_even, k_odd = tl.split(tl.reshape(k_rot, (32, 2)))
    k_re = k_even * cos - k_odd * sin
    k_im = k_odd * cos + k_even * sin
    k_rot_out = tl.reshape(tl.trans(tl.join(k_re, k_im), (1, 0)), (64,))
    k_vec128 = tl.reshape(tl.trans(tl.join(k_rot_out, k_pass), (1, 0)), (128,))
    k_had = _fwht_128(k_vec128)

    # Planar FlashInfer fp8_paged_mqa_logits page layout:
    # bytes [0, PAGE_SIZE * 128): PAGE_SIZE FP8 keys (128 B each)
    # bytes [PAGE_SIZE * 128, PAGE_SIZE * 132): PAGE_SIZE FP32 per-token scales
    amax = tl.max(tl.abs(k_had), axis=0)
    scale = tl.maximum(amax * (1.0 / 448.0), 1e-12)
    inv_scale = 1.0 / scale
    k_q = tl.clamp(k_had * inv_scale, -448.0, 448.0).to(tl.float8e4nv)

    page = slot // PAGE_SIZE
    offset = slot % PAGE_SIZE
    page_base = IndexCacheU8Ptr + page * IndexPageStride
    tl.store(page_base + offset * 128 + offs128, k_q.to(tl.uint8, bitcast=True))
    scales_base = (page_base + PAGE_SIZE * 128).to(tl.pointer_type(tl.float32))
    tl.store(scales_base + offset, scale)


def glm54_indexer_k_norm_mrope_hadamard_fp8_write(
    wk_out: torch.Tensor,
    k_norm_weight: torch.Tensor,
    k_norm_bias: torch.Tensor,
    hadamard_128: torch.Tensor | None,
    positions: torch.Tensor,
    inv_freq: torch.Tensor,
    mrope_axes: torch.Tensor,
    slot_mapping: torch.Tensor,
    index_cache_u8: torch.Tensor,
    *,
    wk_col_offset: int = 0,
    page_size: int = 64,
    ln_eps: float = 1e-6,
) -> None:
    """Fused GlmLoopIndexer key path: FP32 LayerNorm(128) + 3D MRoPE(64) + FWHT(128) + planar 132B/tok page write."""
    del hadamard_128
    num_tokens = int(wk_out.shape[0])
    is_3d = positions.ndim == 2
    pos_stride = int(positions.stride(0)) if is_3d else 0
    page_stride = int(page_size) * 132
    _glm54_indexer_k_norm_mrope_hadamard_fp8_write_kernel[(num_tokens,)](
        wk_out,
        int(wk_out.stride(0)),
        int(wk_col_offset),
        k_norm_weight,
        k_norm_bias,
        positions,
        inv_freq,
        mrope_axes,
        slot_mapping,
        index_cache_u8.view(torch.uint8).reshape(-1),
        page_stride,
        num_tokens,
        LN_EPS=ln_eps,
        PAGE_SIZE=int(page_size),
        IS_3D=is_3d,
        POS_STRIDE=pos_stride,
        num_warps=2,
    )


# ---------------------------------------------------------------------------
# 4. Fused Indexer Q: 3D MRoPE(64) + 128-pt FWHT + FP8 quant + weight fold
# ---------------------------------------------------------------------------


@triton.jit
def _glm54_indexer_q_mrope_hadamard_fp8_quant_kernel(
    WqOutPtr,
    WqTokStride,
    WqHeadStride,
    RawWeightsPtr,
    RawWeightsStride,
    PositionsPtr,
    InvFreqPtr,
    AxesPtr,
    QOutFp8Ptr,
    WeightsFoldedOutPtr,
    NUM_TOKENS,
    NUM_HEADS: tl.constexpr,
    SCALE_FACTOR: tl.constexpr,
    IS_3D: tl.constexpr,
    POS_STRIDE,
):
    tok = tl.program_id(0)
    head = tl.program_id(1)
    if tok >= NUM_TOKENS or head >= NUM_HEADS:
        return

    q_base = WqOutPtr + tok.to(tl.int64) * WqTokStride + head.to(tl.int64) * WqHeadStride
    cos, sin = _load_mrope_cos_sin(PositionsPtr, InvFreqPtr, AxesPtr, tok.to(tl.int64), IS_3D, POS_STRIDE)

    offs128 = tl.arange(0, 128)
    raw = tl.load(q_base + offs128).to(tl.float32)
    q_rot, q_pass = tl.split(tl.trans(tl.reshape(raw, (2, 64)), (1, 0)))
    q_even, q_odd = tl.split(tl.reshape(q_rot, (32, 2)))
    q_re = q_even * cos - q_odd * sin
    q_im = q_odd * cos + q_even * sin
    q_rot_out = tl.reshape(tl.trans(tl.join(q_re, q_im), (1, 0)), (64,))
    q_vec128 = tl.reshape(tl.trans(tl.join(q_rot_out, q_pass), (1, 0)), (128,))
    q_had = _fwht_128(q_vec128)

    amax = tl.max(tl.abs(q_had), axis=0)
    q_scale = tl.maximum(amax * (1.0 / 448.0), 1e-12)
    q_fp8 = tl.clamp(q_had * (1.0 / q_scale), -448.0, 448.0).to(tl.float8e4nv)

    dst_q = QOutFp8Ptr + (tok.to(tl.int64) * NUM_HEADS + head.to(tl.int64)) * 128
    tl.store(dst_q + offs128, q_fp8)

    raw_w = tl.load(RawWeightsPtr + tok.to(tl.int64) * RawWeightsStride + head).to(tl.float32)
    folded_w = raw_w * q_scale * SCALE_FACTOR
    tl.store(WeightsFoldedOutPtr + tok.to(tl.int64) * NUM_HEADS + head, folded_w)


def glm54_indexer_q_mrope_hadamard_fp8_quant(
    wq_out: torch.Tensor,
    raw_weights: torch.Tensor,
    hadamard_128: torch.Tensor | None,
    positions: torch.Tensor,
    inv_freq: torch.Tensor,
    mrope_axes: torch.Tensor,
    q_out_fp8: torch.Tensor,
    weights_folded_out: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused GlmLoopIndexer query path: 3D MRoPE(64) + FWHT(128) + FP8 quant + weight scale fold."""
    del hadamard_128
    num_tokens, num_heads = int(wq_out.shape[0]), int(wq_out.shape[1])
    is_3d = positions.ndim == 2
    pos_stride = int(positions.stride(0)) if is_3d else 0
    scale_factor = (128.0 ** -0.5) * (float(num_heads) ** -0.5)
    _glm54_indexer_q_mrope_hadamard_fp8_quant_kernel[(num_tokens, num_heads)](
        wq_out,
        int(wq_out.stride(0)),
        int(wq_out.stride(1)),
        raw_weights,
        int(raw_weights.stride(0)),
        positions,
        inv_freq,
        mrope_axes,
        q_out_fp8.view(torch.float8_e4m3fn).reshape(-1),
        weights_folded_out.reshape(-1),
        num_tokens,
        NUM_HEADS=num_heads,
        SCALE_FACTOR=scale_factor,
        IS_3D=is_3d,
        POS_STRIDE=pos_stride,
        num_warps=2,
    )
    return q_out_fp8, weights_folded_out


# ---------------------------------------------------------------------------
# 5. Fused Loop Damp Gate & Blend (delegated to shared components.loop_gate)
# ---------------------------------------------------------------------------


def glm54_loop_damp_gate(
    cycle_input: torch.Tensor,
    gate_weight: torch.Tensor,
    gate_bias: torch.Tensor,
    beta_out: torch.Tensor,
) -> torch.Tensor:
    """Compute ``beta = sigmoid(linear(rms_norm(cycle_input), gate_weight, gate_bias))`` into ``beta_out [M]``."""
    compute_loop_gate_beta(
        cycle_input,
        gate_weight,
        gate_bias,
        out_beta=beta_out.view(-1, 1),
    )
    return beta_out


def glm54_loop_damp_blend(
    cycle_input: torch.Tensor,
    hidden_states: torch.Tensor,
    beta: torch.Tensor,
) -> torch.Tensor:
    """In-place residual damp blend ``hidden_states = cycle_input + beta * (hidden_states - cycle_input)``."""
    apply_loop_damp_residual(
        cycle_input,
        hidden_states,
        beta,
        out=hidden_states,
    )
    return hidden_states


__all__ = [
    "GLM54_FP8_MAX",
    "GLM54_INDEX_DIM",
    "GLM54_INDEX_HEADS",
    "GLM54_KV_LORA_RANK",
    "GLM54_MLA_HEADS",
    "GLM54_MROPE_SECTION",
    "GLM54_ROPE_DIM",
    "GLM54_ROPE_HALF",
    "GLM54_ROPE_THETA",
    "compute_mrope_axes",
    "glm54_indexer_k_norm_mrope_hadamard_fp8_write",
    "glm54_indexer_q_mrope_hadamard_fp8_quant",
    "glm54_kv_norm_mrope_fp8_write",
    "glm54_loop_damp_blend",
    "glm54_loop_damp_gate",
    "glm54_q_mrope_fp8_pack",
    "make_glm54_rope_tables",
    "make_hadamard_matrix_128",
]
