# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""SM103 Gated DeltaProduct (GDP) linear-attention prefill, decode, and MTP kernels.

NemoChonk (Mistral 5) uses Gated DeltaProduct with ``num_householder = 3``,
``qk_head_dim = 128``, ``v_head_dim = 64``, and causal depthwise convolution
``kernel_size = 4``. Nano uses 24 heads with unbounded softplus decay; Flash uses
40 heads with log-decay clamped at ``lower_bound = -20.0``.

Per real token ``t`` and its ``H`` Householder sub-steps ``j = 0 .. H - 1`` over
the FP32 state matrix ``S [V=64, K=128]``:

    g_t     = max(-exp(A_log) * softplus(a_t + dt_bias), lower_bound)
    alpha_t = exp(g_t)
    beta_tj = sigmoid(b_tj)
    S       = alpha_t * S
    for j in 0 .. H - 1:
        k_hat = l2norm(k_tj)
        u     = S @ k_hat
        S    += (beta_tj * (v_tj - u)) (outer) k_hat
    out_t   = scale * (S @ l2norm(q_t))

On SM103 (GB300):
- Prefill preparation (``PreparedGdpPrefillPrep``) runs a 4-token pipelined,
  vectorized CUDA C++ sliding-window conv1d + SiLU kernel with region-specialized
  contiguous Q/K/V stores, fused beta transpose, optional fused Flash bounded
  log-decay, and a PDL-overlapped race-free trailing 3-tap ``conv_state`` commit.
- Prefill recurrence (``Sm103GdpPrefill``) executes cuDNN's native Frost GDP engine
  (``cudnn.linear_attention.ops.gdp``) directly inside CUDA graphs.
- Per-head gated RMSNorm (``PreparedGatedRmsNorm``) runs a packed 128-bit vectorized
  CUDA C++ kernel with quarter-warp butterfly reductions and optional inline
  Blackwell 128x4 swizzled MXFP8 quantization (``q_out``, ``scale_out``).
- Single-step and speculative decode provide a 4-in-1 warp-specialized per-head
  CUDA C++ kernel (``PreparedFusedGdpDecode``) performing conv1d + SiLU, in-register
  L2 normalization, beta/decay extraction, ``T_STEPS`` Householder recurrence,
  gated RMSNorm, and optional inline Blackwell 128x4 swizzled MXFP8 quantization
  directly from ``in_proj`` to ``output`` / ``(q_out, scale_out)``. With
  ``read_only_state=True``, speculative verification reads ``conv_state`` and
  ``state_pool`` strictly read-only and records compact raw inputs for
  single-launch multi-layer in-place commit via ``PreparedGdpStateAdvance``.
"""

from __future__ import annotations

from functools import lru_cache
import hashlib
import math
import os
from pathlib import Path
from typing import Sequence

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from ignition.preparation.triton import launch_triton, warmup_triton


_GDP_SM103_CUDA_SRC = r"""
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>

namespace {

__device__ __forceinline__ float exact_sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float fast_sigmoid(float x) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
    float t;
    asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(0.5f * x));
    return fmaf(0.5f, t, 0.5f);
#else
    return 1.0f / (1.0f + __expf(-x));
#endif
}

__device__ __forceinline__ float bf16_round(float x) {
    return __bfloat162float(__float2bfloat16(x));
}

__device__ __forceinline__ void unpack_bf16x8(const uint4& v, float (&out)[8]) {
    const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&v);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 f = __bfloat1622float2(p[i]);
        out[2 * i + 0] = f.x;
        out[2 * i + 1] = f.y;
    }
}

__device__ __forceinline__ void load_bf16x8(const __nv_bfloat16* ptr, float (&out)[8]) {
    uint4 v = *reinterpret_cast<const uint4*>(ptr);
    unpack_bf16x8(v, out);
}

__device__ __forceinline__ void store_bf16x8(__nv_bfloat16* ptr, const float (&in)[8]) {
    uint4 v;
    __nv_bfloat162* p = reinterpret_cast<__nv_bfloat162*>(&v);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        p[i] = __floats2bfloat162_rn(in[2 * i + 0], in[2 * i + 1]);
    }
    *reinterpret_cast<uint4*>(ptr) = v;
}

__device__ __forceinline__ void unpack_bf16x4(const uint2& v, float (&out)[4]) {
    const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&v);
    float2 f0 = __bfloat1622float2(p[0]);
    float2 f1 = __bfloat1622float2(p[1]);
    out[0] = f0.x; out[1] = f0.y; out[2] = f1.x; out[3] = f1.y;
}

__device__ __forceinline__ uint2 pack_bf16x4(const float (&in)[4]) {
    uint2 v;
    __nv_bfloat162* p = reinterpret_cast<__nv_bfloat162*>(&v);
    p[0] = __floats2bfloat162_rn(in[0], in[1]);
    p[1] = __floats2bfloat162_rn(in[2], in[3]);
    return v;
}

__device__ __forceinline__ float warp8_reduce_sum(float val, unsigned mask = 0xffffffffu) {
    val += __shfl_xor_sync(mask, val, 4);
    val += __shfl_xor_sync(mask, val, 2);
    val += __shfl_xor_sync(mask, val, 1);
    return val;
}

__device__ __forceinline__ float warp32_reduce_sum(float val) {
    val += __shfl_xor_sync(0xffffffffu, val, 16);
    val += __shfl_xor_sync(0xffffffffu, val, 8);
    val += __shfl_xor_sync(0xffffffffu, val, 4);
    val += __shfl_xor_sync(0xffffffffu, val, 2);
    val += __shfl_xor_sync(0xffffffffu, val, 1);
    return val;
}

__device__ __forceinline__ uint16_t f32x2_to_e4m3x2(float lo, float hi) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    uint16_t out;
    asm volatile("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(out) : "f"(hi), "f"(lo));
    return out;
#else
    return 0;
#endif
}

__device__ __forceinline__ int64_t mxfp8_sf_offset(int64_t row, int64_t group, int64_t scale_cols) {
    return (group & 3)
        + (group >> 2) * 512
        + (row & 31) * 16
        + ((row & 127) >> 5) * 4
        + (row >> 7) * 128 * scale_cols;
}

__device__ __forceinline__ int amax_to_ue8m0(float amax) {
    int bits = __float_as_int(amax * (1.0f / 448.0f));
    int exponent = (bits >> 23) & 0xFF;
    int mantissa = bits & 0x7FFFFF;
    int round_up = (mantissa != 0) && ((exponent != 0) || (mantissa > 0x400000));
    return min(exponent + round_up, 254);
}

__device__ __forceinline__ void quantize_mxfp8_vec8(
    const float (&y)[8],
    uint8_t* __restrict__ q_ptr,
    uint8_t* __restrict__ scale_ptr,
    int64_t row,
    int col0,
    int width,
    int scale_cols,
    unsigned mask
) {
    float amax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        amax = fmaxf(amax, fabsf(y[i]));
    }
    amax = fmaxf(amax, __shfl_xor_sync(mask, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(mask, amax, 1));

    int e8m0 = amax_to_ue8m0(amax);
    float inv_scale = (e8m0 == 0) ? 0.0f : __int_as_float((254 - e8m0) << 23);

    float qf[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        qf[i] = fmaxf(fminf(y[i] * inv_scale, 448.0f), -448.0f);
    }
    uint16_t p0 = f32x2_to_e4m3x2(qf[0], qf[1]);
    uint16_t p1 = f32x2_to_e4m3x2(qf[2], qf[3]);
    uint16_t p2 = f32x2_to_e4m3x2(qf[4], qf[5]);
    uint16_t p3 = f32x2_to_e4m3x2(qf[6], qf[7]);
    uint2 packed;
    packed.x = static_cast<uint32_t>(p0) | (static_cast<uint32_t>(p1) << 16);
    packed.y = static_cast<uint32_t>(p2) | (static_cast<uint32_t>(p3) << 16);
    *reinterpret_cast<uint2*>(q_ptr + row * static_cast<int64_t>(width) + col0) = packed;

    if ((threadIdx.x & 3) == 0) {
        int64_t group = col0 >> 5;
        scale_ptr[mxfp8_sf_offset(row, group, static_cast<int64_t>(scale_cols))] = static_cast<uint8_t>(e8m0);
    }
}

__device__ __forceinline__ void quantize_mxfp8_halfwarp_vec2(
    float y0,
    float y1,
    uint8_t* __restrict__ q_ptr,
    uint8_t* __restrict__ scale_ptr,
    int64_t row,
    int64_t h,
    int lane,
    int num_heads,
    int scale_cols
) {
    float amax = fmaxf(fabsf(y0), fabsf(y1));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 8));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));

    int e8m0 = amax_to_ue8m0(amax);
    float inv_scale = (e8m0 == 0) ? 0.0f : __int_as_float((254 - e8m0) << 23);

    float q0 = fmaxf(fminf(y0 * inv_scale, 448.0f), -448.0f);
    float q1 = fmaxf(fminf(y1 * inv_scale, 448.0f), -448.0f);
    uint16_t packed = f32x2_to_e4m3x2(q0, q1);
    const int64_t width = static_cast<int64_t>(num_heads) * 64;
    *reinterpret_cast<uint16_t*>(q_ptr + row * width + h * 64 + lane * 2) = packed;

    if ((lane & 15) == 0) {
        const int64_t sc = static_cast<int64_t>(scale_cols);
        int64_t group = h * 2 + (lane >> 4);
        scale_ptr[mxfp8_sf_offset(row, group, sc)] = static_cast<uint8_t>(e8m0);
        if ((num_heads & 1) && h == num_heads - 1 && lane == 16) {
            const int64_t gp = static_cast<int64_t>(num_heads) * 2;
            scale_ptr[mxfp8_sf_offset(row, gp, sc)] = 0;
            scale_ptr[mxfp8_sf_offset(row, gp + 1, sc)] = 0;
        }
    }
}

__device__ __forceinline__ void zero_padded_mxfp8_scales_head(
    uint8_t* __restrict__ scale_ptr,
    int64_t total_rows,
    int64_t pad_rows,
    int64_t h,
    int lane,
    int num_heads,
    int scale_cols
) {
    const int64_t g0 = h * 2;
    const int64_t g1 = g0 + 1;
    const int64_t sc = static_cast<int64_t>(scale_cols);
    const bool odd_tail = ((num_heads & 1) != 0) && (h == num_heads - 1);
    const int64_t gp = static_cast<int64_t>(num_heads) * 2;
    #pragma unroll 1
    for (int64_t r = total_rows + lane; r < pad_rows; r += 32) {
        scale_ptr[mxfp8_sf_offset(r, g0, sc)] = 0;
        scale_ptr[mxfp8_sf_offset(r, g1, sc)] = 0;
        if (odd_tail) {
            scale_ptr[mxfp8_sf_offset(r, gp, sc)] = 0;
            scale_ptr[mxfp8_sf_offset(r, gp + 1, sc)] = 0;
        }
    }
}

__device__ __forceinline__ int find_seq_idx(const int32_t* cu_seqlens, int num_seqs, int64_t tok) {
    int lo = 0;
    int hi = num_seqs;
    while (lo < hi) {
        int mid = (lo + hi) >> 1;
        if (static_cast<int64_t>(cu_seqlens[mid + 1]) <= tok) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    return lo;
}

// ---------------------------------------------------------------------------
// Kernel 1a: 4-token pipelined prefill conv1d (k=4) + SiLU + contiguous Q/K/V
// scatter + optional fused beta transpose & Flash bounded log-decay.
// Grid: (c_tiles + extra_aux, t_tiles), Block: 128 threads (512 channels/CTA).
// ---------------------------------------------------------------------------
constexpr int PREFILL_BLOCK_THREADS = 128;
constexpr int PREFILL_BLOCK_T = 16;

__global__ void __launch_bounds__(PREFILL_BLOCK_THREADS)
gdp_prefill_prep_bf16_kernel(
    const __nv_bfloat16* __restrict__ qkv_ptr,
    const __nv_bfloat16* __restrict__ conv_weight_ptr,
    const __nv_bfloat16* __restrict__ conv_state_ptr,
    const int32_t* __restrict__ cu_seqlens_ptr,
    const int32_t* __restrict__ state_idx_ptr,
    const uint8_t* __restrict__ has_init_ptr,
    __nv_bfloat16* __restrict__ q_out_ptr,
    __nv_bfloat16* __restrict__ k_out_ptr,
    __nv_bfloat16* __restrict__ v_out_ptr,
    const __nv_bfloat16* __restrict__ beta_in_ptr,
    void* __restrict__ beta_out_ptr,
    const void* __restrict__ decay_in_ptr,
    const float* __restrict__ a_log_ptr,
    const float* __restrict__ dt_bias_ptr,
    float* __restrict__ log_decay_out_ptr,
    int64_t qkv_t_stride,
    int64_t state_slot_stride,
    int64_t state_tap_stride,
    int64_t q_t_stride,
    int64_t k_t_stride,
    int64_t v_t_stride,
    int64_t beta_in_t_stride,
    int64_t beta_out_t_stride,
    int64_t decay_in_t_stride,
    int64_t total_tokens,
    int num_seqs,
    int num_householder,
    int h_qk,
    int h_v,
    int k_dim,
    int v_dim,
    int q_dim,
    int k_total,
    int conv_dim,
    int num_c_tiles,
    float lower_bound,
    uint32_t flags
) {
    constexpr uint32_t F_HAS_INIT_MASK  = 1u << 1;
    constexpr uint32_t F_TRANSPOSE_BETA = 1u << 2;
    constexpr uint32_t F_BETA_OUT_FP32  = 1u << 3;
    constexpr uint32_t F_BOUNDED_DECAY  = 1u << 4;
    constexpr uint32_t F_DECAY_IN_FP32  = 1u << 5;

    const int bx = static_cast<int>(blockIdx.x);
    const int64_t t_start = static_cast<int64_t>(blockIdx.y) * PREFILL_BLOCK_T;
    const int64_t t_end = min(t_start + PREFILL_BLOCK_T, total_tokens);
    const int tid = threadIdx.x;

    // Extra CTA column (bx == num_c_tiles) computes beta transpose + bounded log-decay
    // for this tile's tokens [t_start .. t_end - 1] in parallel with conv CTAs.
    if (bx >= num_c_tiles) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
        cudaGridDependencySynchronize();
#endif
        const int64_t seq_min = (num_seqs > 0) ? static_cast<int64_t>(cu_seqlens_ptr[0]) : 0;
        const int64_t seq_max = (num_seqs > 0) ? static_cast<int64_t>(cu_seqlens_ptr[num_seqs]) : 0;
        const int64_t n_tok = t_end - t_start;
        if (n_tok > 0) {
            if (flags & F_TRANSPOSE_BETA) {
                const int beta_total = num_householder * h_v;
                const int64_t total_elems = n_tok * static_cast<int64_t>(beta_total);
                for (int64_t idx = tid; idx < total_elems; idx += PREFILL_BLOCK_THREADS) {
                    int64_t dt = idx / beta_total;
                    int c = static_cast<int>(idx - dt * beta_total);
                    int64_t tok = t_start + dt;
                    int bh = c / num_householder;
                    int bu = c - bh * num_householder;
                    int dst_off = bu * h_v + bh;
                    float val = (tok >= seq_min && tok < seq_max)
                        ? __bfloat162float(beta_in_ptr[tok * beta_in_t_stride + c])
                        : 0.0f;
                    if (flags & F_BETA_OUT_FP32) {
                        reinterpret_cast<float*>(beta_out_ptr)[tok * beta_out_t_stride + dst_off] = val;
                    } else {
                        reinterpret_cast<__nv_bfloat16*>(beta_out_ptr)[tok * beta_out_t_stride + dst_off] = __float2bfloat16(val);
                    }
                }
            }
            if (flags & F_BOUNDED_DECAY) {
                const int64_t total_elems = n_tok * static_cast<int64_t>(h_v);
                for (int64_t idx = tid; idx < total_elems; idx += PREFILL_BLOCK_THREADS) {
                    int64_t dt = idx / h_v;
                    int h = static_cast<int>(idx - dt * h_v);
                    int64_t tok = t_start + dt;
                    float dval = (flags & F_DECAY_IN_FP32)
                        ? reinterpret_cast<const float*>(decay_in_ptr)[tok * decay_in_t_stride + h]
                        : __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(decay_in_ptr)[tok * decay_in_t_stride + h]);
                    float x = dval + __ldg(dt_bias_ptr + h);
                    float sp = (x <= 20.0f) ? log1pf(__expf(x)) : x;
                    float lg = -__expf(__ldg(a_log_ptr + h)) * sp;
                    log_decay_out_ptr[tok * static_cast<int64_t>(h_v) + h] = fmaxf(lg, lower_bound);
                }
            }
        }
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
        cudaTriggerProgrammaticLaunchCompletion();
#endif
        return;
    }

    const int c0 = (bx * PREFILL_BLOCK_THREADS + tid) << 2;
    if (c0 >= conv_dim || t_start >= t_end) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
        cudaTriggerProgrammaticLaunchCompletion();
#endif
        return;
    }

    // Preload static 4-tap conv weights for this thread's 4 channels before PDL sync.
    float w0[4], w1[4], w2[4], w3[4];
    const uint4* w_ptr4 = reinterpret_cast<const uint4*>(conv_weight_ptr + static_cast<int64_t>(c0) * 4);
    #pragma unroll
    for (int pair = 0; pair < 2; ++pair) {
        uint4 wv = __ldg(w_ptr4 + pair);
        const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&wv);
        float2 f01 = __bfloat1622float2(wp[0]);
        float2 f23 = __bfloat1622float2(wp[1]);
        float2 f45 = __bfloat1622float2(wp[2]);
        float2 f67 = __bfloat1622float2(wp[3]);
        w0[2 * pair + 0] = f01.x; w1[2 * pair + 0] = f01.y;
        w2[2 * pair + 0] = f23.x; w3[2 * pair + 0] = f23.y;
        w0[2 * pair + 1] = f45.x; w1[2 * pair + 1] = f45.y;
        w2[2 * pair + 1] = f67.x; w3[2 * pair + 1] = f67.y;
    }

    // Region-specialized destination pointer computed ONCE per thread.
    __nv_bfloat16* dst_ptr;
    int64_t dst_t_stride;
    int dst_c0;
    if (c0 < q_dim) {
        dst_ptr = q_out_ptr;
        dst_t_stride = q_t_stride;
        dst_c0 = c0;
    } else if (c0 < q_dim + k_total) {
        int k_rel = c0 - q_dim;
        int uk = num_householder * k_dim;
        int kh = k_rel / uk;
        int krem = k_rel - kh * uk;
        int ku = krem / k_dim;
        int kd = krem - ku * k_dim;
        dst_ptr = k_out_ptr;
        dst_t_stride = k_t_stride;
        dst_c0 = (ku * h_qk + kh) * k_dim + kd;
    } else {
        int v_rel = c0 - q_dim - k_total;
        int uv = num_householder * v_dim;
        int vh = v_rel / uv;
        int vrem = v_rel - vh * uv;
        int vu = vrem / v_dim;
        int vd = vrem - vu * v_dim;
        dst_ptr = v_out_ptr;
        dst_t_stride = v_t_stride;
        dst_c0 = (vu * h_v + vh) * v_dim + vd;
    }

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    cudaGridDependencySynchronize();
#endif

    const uint2 zero2 = make_uint2(0u, 0u);

    auto eval4 = [&](const float (&a0)[4], const float (&a1)[4],
                     const float (&a2)[4], const float (&a3)[4]) -> uint2 {
        float y[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float acc = fmaf(a0[i], w0[i], fmaf(a1[i], w1[i], fmaf(a2[i], w2[i], a3[i] * w3[i])));
            y[i] = acc * fast_sigmoid(acc);
        }
        return pack_bf16x4(y);
    };

    auto load_taps_at = [&](int64_t tok, int64_t seq_start, int seq_idx,
                            float (&x0)[4], float (&x1)[4], float (&x2)[4]) {
        int64_t local_pos = tok - seq_start;
        if (local_pos >= 3) {
            uint2 v0 = *reinterpret_cast<const uint2*>(qkv_ptr + (tok - 3) * qkv_t_stride + c0);
            uint2 v1 = *reinterpret_cast<const uint2*>(qkv_ptr + (tok - 2) * qkv_t_stride + c0);
            uint2 v2 = *reinterpret_cast<const uint2*>(qkv_ptr + (tok - 1) * qkv_t_stride + c0);
            unpack_bf16x4(v0, x0);
            unpack_bf16x4(v1, x1);
            unpack_bf16x4(v2, x2);
            return;
        }
        int64_t slot = static_cast<int64_t>(state_idx_ptr[seq_idx]);
        bool use_init = (slot >= 0);
        if (use_init && (flags & F_HAS_INIT_MASK)) {
            use_init = (has_init_ptr[seq_idx] != 0);
        }
        const __nv_bfloat16* s_base = conv_state_ptr + max(slot, static_cast<int64_t>(0)) * state_slot_stride + c0;
        uint2 v0 = zero2, v1 = zero2, v2 = zero2;
        if (local_pos == 0) {
            if (use_init) {
                v0 = *reinterpret_cast<const uint2*>(s_base + 0 * state_tap_stride);
                v1 = *reinterpret_cast<const uint2*>(s_base + 1 * state_tap_stride);
                v2 = *reinterpret_cast<const uint2*>(s_base + 2 * state_tap_stride);
            }
        } else if (local_pos == 1) {
            if (use_init) {
                v0 = *reinterpret_cast<const uint2*>(s_base + 1 * state_tap_stride);
                v1 = *reinterpret_cast<const uint2*>(s_base + 2 * state_tap_stride);
            }
            v2 = *reinterpret_cast<const uint2*>(qkv_ptr + (tok - 1) * qkv_t_stride + c0);
        } else {
            if (use_init) {
                v0 = *reinterpret_cast<const uint2*>(s_base + 2 * state_tap_stride);
            }
            v1 = *reinterpret_cast<const uint2*>(qkv_ptr + (tok - 2) * qkv_t_stride + c0);
            v2 = *reinterpret_cast<const uint2*>(qkv_ptr + (tok - 1) * qkv_t_stride + c0);
        }
        unpack_bf16x4(v0, x0);
        unpack_bf16x4(v1, x1);
        unpack_bf16x4(v2, x2);
    };

    int s = find_seq_idx(cu_seqlens_ptr, num_seqs, t_start);
    int64_t tok = t_start;
    while (tok < t_end) {
        while (s < num_seqs && tok >= static_cast<int64_t>(cu_seqlens_ptr[s + 1])) {
            ++s;
        }
        if (s >= num_seqs) {
            for (; tok < t_end; ++tok) {
                *reinterpret_cast<uint2*>(dst_ptr + tok * dst_t_stride + dst_c0) = zero2;
            }
            break;
        }
        int64_t seq_start = static_cast<int64_t>(cu_seqlens_ptr[s]);
        int64_t seq_end = static_cast<int64_t>(cu_seqlens_ptr[s + 1]);
        if (tok < seq_start) {
            int64_t z_end = min(seq_start, t_end);
            for (; tok < z_end; ++tok) {
                *reinterpret_cast<uint2*>(dst_ptr + tok * dst_t_stride + dst_c0) = zero2;
            }
            continue;
        }
        int64_t seg_end = min(seq_end, t_end);
        float x0[4], x1[4], x2[4];
        load_taps_at(tok, seq_start, s, x0, x1, x2);

        // Pipelined 4-token loop: issue 4 independent loads back-to-back to saturate HBM3e.
        while (tok + 4 <= seg_end) {
            uint2 r3 = *reinterpret_cast<const uint2*>(qkv_ptr + (tok + 0) * qkv_t_stride + c0);
            uint2 r4 = *reinterpret_cast<const uint2*>(qkv_ptr + (tok + 1) * qkv_t_stride + c0);
            uint2 r5 = *reinterpret_cast<const uint2*>(qkv_ptr + (tok + 2) * qkv_t_stride + c0);
            uint2 r6 = *reinterpret_cast<const uint2*>(qkv_ptr + (tok + 3) * qkv_t_stride + c0);
            float x3[4], x4[4], x5[4], x6[4];
            unpack_bf16x4(r3, x3);
            unpack_bf16x4(r4, x4);
            unpack_bf16x4(r5, x5);
            unpack_bf16x4(r6, x6);
            *reinterpret_cast<uint2*>(dst_ptr + (tok + 0) * dst_t_stride + dst_c0) = eval4(x0, x1, x2, x3);
            *reinterpret_cast<uint2*>(dst_ptr + (tok + 1) * dst_t_stride + dst_c0) = eval4(x1, x2, x3, x4);
            *reinterpret_cast<uint2*>(dst_ptr + (tok + 2) * dst_t_stride + dst_c0) = eval4(x2, x3, x4, x5);
            *reinterpret_cast<uint2*>(dst_ptr + (tok + 3) * dst_t_stride + dst_c0) = eval4(x3, x4, x5, x6);
            #pragma unroll
            for (int i = 0; i < 4; ++i) { x0[i] = x4[i]; x1[i] = x5[i]; x2[i] = x6[i]; }
            tok += 4;
        }
        for (; tok < seg_end; ++tok) {
            uint2 r3 = *reinterpret_cast<const uint2*>(qkv_ptr + tok * qkv_t_stride + c0);
            float x3[4];
            unpack_bf16x4(r3, x3);
            *reinterpret_cast<uint2*>(dst_ptr + tok * dst_t_stride + dst_c0) = eval4(x0, x1, x2, x3);
            #pragma unroll
            for (int i = 0; i < 4; ++i) { x0[i] = x1[i]; x1[i] = x2[i]; x2[i] = x3[i]; }
        }
    }

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    cudaTriggerProgrammaticLaunchCompletion();
#endif
}

// ---------------------------------------------------------------------------
// Kernel 1b: 128-bit vectorized PDL-overlapped trailing 3-tap conv_state commit.
// Runs strictly after Kernel 1a finishes all conv_state reads so seq_len < 3
// with has_initial_state=True is 100% race-free across all CTAs.
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(128)
gdp_prefill_save_conv_state_bf16_kernel(
    const __nv_bfloat16* __restrict__ qkv_ptr,
    __nv_bfloat16* __restrict__ conv_state_ptr,
    const int32_t* __restrict__ cu_seqlens_ptr,
    const int32_t* __restrict__ state_idx_ptr,
    const uint8_t* __restrict__ has_init_ptr,
    int64_t qkv_t_stride,
    int64_t state_slot_stride,
    int64_t state_tap_stride,
    int conv_dim,
    bool has_init_mask
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    cudaGridDependencySynchronize();
#endif
    const int seq = static_cast<int>(blockIdx.y);
    const int c0 = (static_cast<int>(blockIdx.x) * 128 + threadIdx.x) << 3;
    if (c0 < conv_dim) {
        int64_t slot = static_cast<int64_t>(state_idx_ptr[seq]);
        if (slot >= 0) {
            int64_t st = static_cast<int64_t>(cu_seqlens_ptr[seq]);
            int64_t en = static_cast<int64_t>(cu_seqlens_ptr[seq + 1]);
            int64_t seq_len = en - st;
            if (seq_len > 0) {
                bool use_init = !has_init_mask || (has_init_ptr[seq] != 0);
                __nv_bfloat16* s_base = conv_state_ptr + slot * state_slot_stride + c0;
                const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
                uint4 t0, t1, t2;
                if (seq_len >= 3) {
                    t0 = *reinterpret_cast<const uint4*>(qkv_ptr + (en - 3) * qkv_t_stride + c0);
                    t1 = *reinterpret_cast<const uint4*>(qkv_ptr + (en - 2) * qkv_t_stride + c0);
                    t2 = *reinterpret_cast<const uint4*>(qkv_ptr + (en - 1) * qkv_t_stride + c0);
                } else if (seq_len == 2) {
                    t0 = use_init ? *reinterpret_cast<const uint4*>(s_base + 2 * state_tap_stride) : zero4;
                    t1 = *reinterpret_cast<const uint4*>(qkv_ptr + (en - 2) * qkv_t_stride + c0);
                    t2 = *reinterpret_cast<const uint4*>(qkv_ptr + (en - 1) * qkv_t_stride + c0);
                } else {
                    t0 = use_init ? *reinterpret_cast<const uint4*>(s_base + 1 * state_tap_stride) : zero4;
                    t1 = use_init ? *reinterpret_cast<const uint4*>(s_base + 2 * state_tap_stride) : zero4;
                    t2 = *reinterpret_cast<const uint4*>(qkv_ptr + (en - 1) * qkv_t_stride + c0);
                }
                *reinterpret_cast<uint4*>(s_base + 0 * state_tap_stride) = t0;
                *reinterpret_cast<uint4*>(s_base + 1 * state_tap_stride) = t1;
                *reinterpret_cast<uint4*>(s_base + 2 * state_tap_stride) = t2;
            }
        }
    }
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    cudaTriggerProgrammaticLaunchCompletion();
#endif
}

// ---------------------------------------------------------------------------
// Kernel 2: CTA-packed per-head Mamba-2 gated RMSNorm (group_size = 64)
// with optional inline Blackwell 128x4 swizzled MXFP8 quantization.
// Each 64-element group is owned by 8 lanes (lane8 = 0..7, 8 elems/lane),
// so lanes 0..3 form MXFP8 block 2*group and lanes 4..7 form block 2*group+1.
// ---------------------------------------------------------------------------
template <bool NORM_BEFORE_GATE, bool STORE_BF16, bool QUANT_OUT>
__global__ void gated_rms_norm_64_bf16_kernel(
    const __nv_bfloat16* __restrict__ x_ptr,
    const __nv_bfloat16* __restrict__ gate_ptr,
    const __nv_bfloat16* __restrict__ weight_ptr,
    __nv_bfloat16* __restrict__ out_ptr,
    uint8_t* __restrict__ q_out_ptr,
    uint8_t* __restrict__ scale_out_ptr,
    int64_t x_row_stride,
    int64_t gate_row_stride,
    int64_t out_row_stride,
    int64_t rows,
    int64_t grid_rows,
    int n_groups,
    int scale_cols,
    int rows_per_cta,
    float eps
) {
    const int group = threadIdx.x >> 3;
    const int lane8 = threadIdx.x & 7;
    const bool active = (group < n_groups);
    const int ch0 = (group << 6) + (lane8 << 3);
    const int width = n_groups << 6;
    const int64_t r_start = static_cast<int64_t>(blockIdx.x) * rows_per_cta;
    const int64_t r_end = min(r_start + rows_per_cta, grid_rows);

    float w[8];
    if (active && r_start < rows) {
        uint4 wv = __ldg(reinterpret_cast<const uint4*>(weight_ptr + ch0));
        unpack_bf16x8(wv, w);
    }

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    cudaGridDependencySynchronize();
#endif

    if (active) {
        const unsigned active_mask = __activemask();
        const bool odd_tail = ((n_groups & 1) != 0) && (group == n_groups - 1) && (lane8 == 4);
        const int64_t gp = static_cast<int64_t>(n_groups) * 2;
        const int64_t sc = static_cast<int64_t>(scale_cols);
        for (int64_t r = r_start; r < r_end; ++r) {
            if constexpr (QUANT_OUT) {
                if (r >= rows) {
                    if ((lane8 & 3) == 0) {
                        int64_t mxfp8_group = ch0 >> 5;
                        scale_out_ptr[mxfp8_sf_offset(r, mxfp8_group, sc)] = 0;
                        if (odd_tail) {
                            scale_out_ptr[mxfp8_sf_offset(r, gp, sc)] = 0;
                            scale_out_ptr[mxfp8_sf_offset(r, gp + 1, sc)] = 0;
                        }
                    }
                    continue;
                }
            }
            float x[8], g[8];
            load_bf16x8(x_ptr + r * x_row_stride + ch0, x);
            load_bf16x8(gate_ptr + r * gate_row_stride + ch0, g);
            float out[8];
            if constexpr (NORM_BEFORE_GATE) {
                float sq = 0.0f;
                #pragma unroll
                for (int i = 0; i < 8; ++i) sq = fmaf(x[i], x[i], sq);
                float inv_rms = rsqrtf(warp8_reduce_sum(sq, active_mask) * (1.0f / 64.0f) + eps);
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    out[i] = x[i] * inv_rms * w[i] * (g[i] * fast_sigmoid(g[i]));
                }
            } else {
                float gx[8];
                float sq = 0.0f;
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    float v = x[i] * (g[i] * fast_sigmoid(g[i]));
                    gx[i] = v;
                    sq = fmaf(v, v, sq);
                }
                float inv_rms = rsqrtf(warp8_reduce_sum(sq, active_mask) * (1.0f / 64.0f) + eps);
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    out[i] = gx[i] * inv_rms * w[i];
                }
            }
            if constexpr (QUANT_OUT) {
                uint4 packed;
                __nv_bfloat162* p = reinterpret_cast<__nv_bfloat162*>(&packed);
                float q_in[8];
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    __nv_bfloat162 b2 = __floats2bfloat162_rn(out[2 * i + 0], out[2 * i + 1]);
                    p[i] = b2;
                    float2 f2 = __bfloat1622float2(b2);
                    q_in[2 * i + 0] = f2.x;
                    q_in[2 * i + 1] = f2.y;
                }
                if constexpr (STORE_BF16) {
                    *reinterpret_cast<uint4*>(out_ptr + r * out_row_stride + ch0) = packed;
                }
                quantize_mxfp8_vec8(q_in, q_out_ptr, scale_out_ptr, r, ch0, width, scale_cols, active_mask);
                if (odd_tail) {
                    scale_out_ptr[mxfp8_sf_offset(r, gp, sc)] = 0;
                    scale_out_ptr[mxfp8_sf_offset(r, gp + 1, sc)] = 0;
                }
            } else if constexpr (STORE_BF16) {
                store_bf16x8(out_ptr + r * out_row_stride + ch0, out);
            }
        }
    }

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    cudaTriggerProgrammaticLaunchCompletion();
#endif
}

// ---------------------------------------------------------------------------
// Kernel 3a: Warp-specialized 2-barrier-per-token 4-in-1 fused GDP decode.
// Warps 0..3: conv1d + SiLU + in-register L2-norm for Q and K[0..2] (uint2).
// Warps 4..6: conv1d + SiLU for V[0..2] (bf162).
// Warp  7:    alpha, beta[0..2], and gate[0..63] preload.
// All warps:  Householder recurrence over register-resident S[64, 128].
// Warp  0:    Single-warp gated RMSNorm across V=64 (0 extra barriers).
// ---------------------------------------------------------------------------
template <int BLOCK_THREADS, int V_PER_THREAD, bool READ_ONLY_STATE, bool SAVE_VERIFY,
          bool HAS_LOWER_BOUND, bool NORM_BEFORE_GATE, bool USE_QK_L2NORM, bool QUANT_OUT>
__global__ void __launch_bounds__(BLOCK_THREADS)
fused_gdp_decode_bf16_kernel(
    const __nv_bfloat16* __restrict__ in_proj_ptr,
    const __nv_bfloat16* __restrict__ db_ptr,
    const __nv_bfloat16* __restrict__ conv_weight_ptr,
    const float* __restrict__ a_log_ptr,
    const float* __restrict__ dt_bias_ptr,
    const __nv_bfloat16* __restrict__ o_norm_ptr,
    __nv_bfloat16* __restrict__ conv_state_ptr,
    float* __restrict__ state_pool_ptr,
    const int32_t* __restrict__ init_idx_ptr,
    const int32_t* __restrict__ out_idx_ptr,
    __nv_bfloat16* __restrict__ output_ptr,
    uint8_t* __restrict__ q_out_ptr,
    uint8_t* __restrict__ scale_out_ptr,
    __nv_bfloat16* __restrict__ verify_qkv_ptr,
    __nv_bfloat16* __restrict__ verify_decay_ptr,
    __nv_bfloat16* __restrict__ verify_beta_ptr,
    int64_t in_proj_b_stride,
    int64_t in_proj_t_stride,
    int64_t db_b_stride,
    int64_t db_t_stride,
    int64_t conv_slot_stride,
    int64_t conv_tap_stride,
    int64_t ssm_slot_stride,
    int64_t ssm_h_stride,
    int64_t out_b_stride,
    int64_t out_t_stride,
    int64_t vqkv_b_stride,
    int64_t vqkv_t_stride,
    int64_t vdec_b_stride,
    int64_t vdec_t_stride,
    int64_t vbet_b_stride,
    int64_t vbet_t_stride,
    int t_steps,
    int num_heads,
    int scale_cols,
    float scale,
    float lower_bound,
    float eps,
    bool store_bf16
) {
    const int64_t h = static_cast<int64_t>(blockIdx.x);
    const int64_t b = static_cast<int64_t>(blockIdx.y);
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int k_lane = tid & 7;
    const int v_grp = tid >> 3;
    constexpr int V_ROWS_PER_STEP = BLOCK_THREADS / 8;

    const int64_t q_dim = static_cast<int64_t>(num_heads) * 128;
    const int64_t k_total = static_cast<int64_t>(num_heads) * 384;
    const int64_t conv_dim = q_dim + k_total + static_cast<int64_t>(num_heads) * 192;

    // Preload static weights BEFORE PDL sync.
    int64_t c_conv = 0;
    float w0[4], w1[4], w2[4], w3[4];
    if (warp < 4) {
        c_conv = (warp == 0)
            ? (h * 128 + lane * 4)
            : (q_dim + h * 384 + (warp - 1) * 128 + lane * 4);
        const uint4* wp = reinterpret_cast<const uint4*>(conv_weight_ptr + c_conv * 4);
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            uint4 wv = __ldg(wp + p);
            const __nv_bfloat162* bp = reinterpret_cast<const __nv_bfloat162*>(&wv);
            float2 f01 = __bfloat1622float2(bp[0]);
            float2 f23 = __bfloat1622float2(bp[1]);
            float2 f45 = __bfloat1622float2(bp[2]);
            float2 f67 = __bfloat1622float2(bp[3]);
            w0[2 * p + 0] = f01.x; w1[2 * p + 0] = f01.y; w2[2 * p + 0] = f23.x; w3[2 * p + 0] = f23.y;
            w0[2 * p + 1] = f45.x; w1[2 * p + 1] = f45.y; w2[2 * p + 1] = f67.x; w3[2 * p + 1] = f67.y;
        }
    } else if (warp < 7) {
        c_conv = q_dim + k_total + h * 192 + (warp - 4) * 64 + lane * 2;
        uint4 wv = __ldg(reinterpret_cast<const uint4*>(conv_weight_ptr + c_conv * 4));
        const __nv_bfloat162* bp = reinterpret_cast<const __nv_bfloat162*>(&wv);
        float2 f01 = __bfloat1622float2(bp[0]);
        float2 f23 = __bfloat1622float2(bp[1]);
        float2 f45 = __bfloat1622float2(bp[2]);
        float2 f67 = __bfloat1622float2(bp[3]);
        w0[0] = f01.x; w1[0] = f01.y; w2[0] = f23.x; w3[0] = f23.y;
        w0[1] = f45.x; w1[1] = f45.y; w2[1] = f67.x; w3[1] = f67.y;
    }

    float neg_exp_a = 0.0f;
    float dt_bias_val = 0.0f;
    if (warp == 7 && lane == 0) {
        neg_exp_a = -expf(__ldg(a_log_ptr + h));
        dt_bias_val = __ldg(dt_bias_ptr + h);
    }

    float2 onorm_w = make_float2(0.0f, 0.0f);
    if (warp == 0) {
        __nv_bfloat162 ow = __ldg(reinterpret_cast<const __nv_bfloat162*>(o_norm_ptr + h * 64 + lane * 2));
        onorm_w = __bfloat1622float2(ow);
    }

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    cudaGridDependencySynchronize();
#endif

    const int64_t init_slot = static_cast<int64_t>(init_idx_ptr[b]);
    if (init_slot < 0) {
        if (warp == 0) {
            __nv_bfloat162 z2 = __floats2bfloat162_rn(0.0f, 0.0f);
            const int64_t width = static_cast<int64_t>(num_heads) * 64;
            const int64_t sc = static_cast<int64_t>(scale_cols);
            for (int t = 0; t < t_steps; ++t) {
                if (store_bf16) {
                    *reinterpret_cast<__nv_bfloat162*>(
                        output_ptr + b * out_b_stride + t * out_t_stride + h * 64 + lane * 2
                    ) = z2;
                }
                if constexpr (QUANT_OUT) {
                    int64_t row = b * static_cast<int64_t>(t_steps) + t;
                    *reinterpret_cast<uint16_t*>(q_out_ptr + row * width + h * 64 + lane * 2) = 0u;
                    if ((lane & 15) == 0) {
                        int64_t group = h * 2 + (lane >> 4);
                        scale_out_ptr[mxfp8_sf_offset(row, group, sc)] = 0;
                        if ((num_heads & 1) && h == num_heads - 1 && lane == 16) {
                            const int64_t gp = static_cast<int64_t>(num_heads) * 2;
                            scale_out_ptr[mxfp8_sf_offset(row, gp, sc)] = 0;
                            scale_out_ptr[mxfp8_sf_offset(row, gp + 1, sc)] = 0;
                        }
                    }
                }
            }
        } else if constexpr (QUANT_OUT) {
            if (b == 0 && warp == 1) {
                const int64_t total_rows = static_cast<int64_t>(gridDim.y) * t_steps;
                const int64_t pad_rows = ((total_rows + 127) / 128) * 128;
                zero_padded_mxfp8_scales_head(
                    scale_out_ptr, total_rows, pad_rows, h, lane, num_heads, scale_cols
                );
            }
        }
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
        cudaTriggerProgrammaticLaunchCompletion();
#endif
        return;
    }

    // Load FP32 state S [64, 128] in coalesced float4 chunks.
    float4 s_reg[V_PER_THREAD][4];
    float* s_head = state_pool_ptr + init_slot * ssm_slot_stride + h * ssm_h_stride;
    #pragma unroll
    for (int vr = 0; vr < V_PER_THREAD; ++vr) {
        int v_row = v_grp + vr * V_ROWS_PER_STEP;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            s_reg[vr][i] = *reinterpret_cast<const float4*>(s_head + v_row * 128 + k_lane * 4 + i * 32);
        }
    }

    // Load 3-tap conv_state (vectorized uint2 for Q/K, bf162 for V).
    const __nv_bfloat16* cs_init = conv_state_ptr + init_slot * conv_slot_stride;
    float s0[4], s1[4], s2[4];
    if (warp < 4) {
        unpack_bf16x4(*reinterpret_cast<const uint2*>(cs_init + 0 * conv_tap_stride + c_conv), s0);
        unpack_bf16x4(*reinterpret_cast<const uint2*>(cs_init + 1 * conv_tap_stride + c_conv), s1);
        unpack_bf16x4(*reinterpret_cast<const uint2*>(cs_init + 2 * conv_tap_stride + c_conv), s2);
    } else if (warp < 7) {
        float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(cs_init + 0 * conv_tap_stride + c_conv));
        float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(cs_init + 1 * conv_tap_stride + c_conv));
        float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(cs_init + 2 * conv_tap_stride + c_conv));
        s0[0] = f0.x; s0[1] = f0.y;
        s1[0] = f1.x; s1[1] = f1.y;
        s2[0] = f2.x; s2[1] = f2.y;
    }

    __shared__ float s_q[128];
    __shared__ float s_k[3][128];
    __shared__ float s_v[3][64];
    __shared__ float s_gate[64];
    __shared__ float s_silu_gate[NORM_BEFORE_GATE ? 64 : 1];
    __shared__ float s_gx[64];
    __shared__ float s_alpha;
    __shared__ float s_beta[3];

    for (int t = 0; t < t_steps; ++t) {
        const __nv_bfloat16* tok_in = in_proj_ptr + b * in_proj_b_stride + t * in_proj_t_stride;

        // Stage 1: All conv1d + SiLU + in-register L2-norm + alpha/beta + gate in parallel (0 barriers).
        if (warp < 4) {
            uint2 raw = *reinterpret_cast<const uint2*>(tok_in + c_conv);
            if constexpr (SAVE_VERIFY) {
                *reinterpret_cast<uint2*>(verify_qkv_ptr + b * vqkv_b_stride + t * vqkv_t_stride + c_conv) = raw;
            }
            float x3[4], y[4];
            unpack_bf16x4(raw, x3);
            float sq = 0.0f;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float acc = (s0[i] * w0[i] + s1[i] * w1[i]) + (s2[i] * w2[i] + x3[i] * w3[i]);
                float v = bf16_round(acc * exact_sigmoid(acc));
                y[i] = v;
                sq = fmaf(v, v, sq);
                s0[i] = s1[i]; s1[i] = s2[i]; s2[i] = x3[i];
            }
            if constexpr (USE_QK_L2NORM) {
                float inv_n = rsqrtf(warp32_reduce_sum(sq) + 1e-6f);
                #pragma unroll
                for (int i = 0; i < 4; ++i) y[i] *= inv_n;
            }
            float* dst_vec = (warp == 0) ? s_q : s_k[warp - 1];
            *reinterpret_cast<float4*>(dst_vec + lane * 4) = make_float4(y[0], y[1], y[2], y[3]);
        } else if (warp < 7) {
            __nv_bfloat162 raw = *reinterpret_cast<const __nv_bfloat162*>(tok_in + c_conv);
            if constexpr (SAVE_VERIFY) {
                *reinterpret_cast<__nv_bfloat162*>(verify_qkv_ptr + b * vqkv_b_stride + t * vqkv_t_stride + c_conv) = raw;
            }
            float2 x3 = __bfloat1622float2(raw);
            float acc0 = (s0[0] * w0[0] + s1[0] * w1[0]) + (s2[0] * w2[0] + x3.x * w3[0]);
            float acc1 = (s0[1] * w0[1] + s1[1] * w1[1]) + (s2[1] * w2[1] + x3.y * w3[1]);
            s0[0] = s1[0]; s1[0] = s2[0]; s2[0] = x3.x;
            s0[1] = s1[1]; s1[1] = s2[1]; s2[1] = x3.y;
            float y0 = bf16_round(acc0 * exact_sigmoid(acc0));
            float y1 = bf16_round(acc1 * exact_sigmoid(acc1));
            *reinterpret_cast<float2*>(s_v[warp - 4] + lane * 2) = make_float2(y0, y1);
        } else if (warp == 7) {
            __nv_bfloat162 g2 = *reinterpret_cast<const __nv_bfloat162*>(tok_in + conv_dim + h * 64 + lane * 2);
            float2 gf = __bfloat1622float2(g2);
            float sg0 = gf.x * exact_sigmoid(gf.x);
            float sg1 = gf.y * exact_sigmoid(gf.y);
            *reinterpret_cast<float2*>(s_gate + lane * 2) = make_float2(sg0, sg1);
            const __nv_bfloat16* tok_db = db_ptr + b * db_b_stride + t * db_t_stride;
            if (lane == 0) {
                __nv_bfloat16 dec_bf = tok_db[h];
                if constexpr (SAVE_VERIFY) {
                    verify_decay_ptr[b * vdec_b_stride + t * vdec_t_stride + h] = dec_bf;
                }
                float x = __bfloat162float(dec_bf) + dt_bias_val;
                float sp = (x <= 20.0f) ? log1pf(expf(x)) : x;
                float g = neg_exp_a * sp;
                if constexpr (HAS_LOWER_BOUND) {
                    g = fmaxf(g, lower_bound);
                }
                s_alpha = expf(g);
            } else if (lane <= 3) {
                int u = lane - 1;
                __nv_bfloat16 bet_bf = tok_db[num_heads + h * 3 + u];
                if constexpr (SAVE_VERIFY) {
                    verify_beta_ptr[b * vbet_b_stride + t * vbet_t_stride + h * 3 + u] = bet_bf;
                }
                s_beta[u] = exact_sigmoid(__bfloat162float(bet_bf));
            }
        }

        // Barrier #1: SMEM s_q, s_k, s_v, s_gate, s_alpha, s_beta are ready.
        __syncthreads();

        // Stage 2: Householder recurrence over S in registers.
        float alpha = s_alpha;
        #pragma unroll
        for (int vr = 0; vr < V_PER_THREAD; ++vr) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                s_reg[vr][i].x *= alpha;
                s_reg[vr][i].y *= alpha;
                s_reg[vr][i].z *= alpha;
                s_reg[vr][i].w *= alpha;
            }
        }

        #pragma unroll 1
        for (int u = 0; u < 3; ++u) {
            float4 kv[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                kv[i] = *reinterpret_cast<const float4*>(s_k[u] + k_lane * 4 + i * 32);
            }
            float beta_u = s_beta[u];
            #pragma unroll
            for (int vr = 0; vr < V_PER_THREAD; ++vr) {
                int v_row = v_grp + vr * V_ROWS_PER_STEP;
                float dot = 0.0f;
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    dot = fmaf(s_reg[vr][i].x, kv[i].x, dot);
                    dot = fmaf(s_reg[vr][i].y, kv[i].y, dot);
                    dot = fmaf(s_reg[vr][i].z, kv[i].z, dot);
                    dot = fmaf(s_reg[vr][i].w, kv[i].w, dot);
                }
                float pred = warp8_reduce_sum(dot);
                float delta = beta_u * (s_v[u][v_row] - pred);
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    s_reg[vr][i].x = fmaf(delta, kv[i].x, s_reg[vr][i].x);
                    s_reg[vr][i].y = fmaf(delta, kv[i].y, s_reg[vr][i].y);
                    s_reg[vr][i].z = fmaf(delta, kv[i].z, s_reg[vr][i].z);
                    s_reg[vr][i].w = fmaf(delta, kv[i].w, s_reg[vr][i].w);
                }
            }
        }

        float4 qv[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            qv[i] = *reinterpret_cast<const float4*>(s_q + k_lane * 4 + i * 32);
        }
        #pragma unroll
        for (int vr = 0; vr < V_PER_THREAD; ++vr) {
            int v_row = v_grp + vr * V_ROWS_PER_STEP;
            float qdot = 0.0f;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                qdot = fmaf(s_reg[vr][i].x, qv[i].x, qdot);
                qdot = fmaf(s_reg[vr][i].y, qv[i].y, qdot);
                qdot = fmaf(s_reg[vr][i].z, qv[i].z, qdot);
                qdot = fmaf(s_reg[vr][i].w, qv[i].w, qdot);
            }
            float out_v = bf16_round(scale * warp8_reduce_sum(qdot));
            if (k_lane == 0) {
                float sg = s_gate[v_row];
                if constexpr (NORM_BEFORE_GATE) {
                    s_gx[v_row] = out_v;
                    s_silu_gate[v_row] = sg;
                } else {
                    s_gx[v_row] = out_v * sg;
                }
            }
        }

        // Barrier #2: s_gx ready for Warp 0; s_q/s_k/s_v/s_gate free for step t+1.
        __syncthreads();

        // Single-warp gated RMSNorm across all 64 channels (0 extra barriers!).
        if (warp == 0) {
            float2 gx2 = *reinterpret_cast<const float2*>(s_gx + lane * 2);
            float sq = gx2.x * gx2.x + gx2.y * gx2.y;
            float inv_rms = rsqrtf(warp32_reduce_sum(sq) * (1.0f / 64.0f) + eps);
            float y0 = gx2.x * inv_rms * onorm_w.x;
            float y1 = gx2.y * inv_rms * onorm_w.y;
            if constexpr (NORM_BEFORE_GATE) {
                float2 sg2 = *reinterpret_cast<const float2*>(s_silu_gate + lane * 2);
                y0 *= sg2.x;
                y1 *= sg2.y;
            }
            __nv_bfloat162 b2 = __floats2bfloat162_rn(y0, y1);
            if (store_bf16) {
                *reinterpret_cast<__nv_bfloat162*>(
                    output_ptr + b * out_b_stride + t * out_t_stride + h * 64 + lane * 2
                ) = b2;
            }
            if constexpr (QUANT_OUT) {
                float2 bf = __bfloat1622float2(b2);
                int64_t row = b * static_cast<int64_t>(t_steps) + t;
                quantize_mxfp8_halfwarp_vec2(
                    bf.x, bf.y, q_out_ptr, scale_out_ptr, row, h, lane, num_heads, scale_cols
                );
            }
        }
    }

    if constexpr (!READ_ONLY_STATE) {
        const int64_t out_slot = static_cast<int64_t>(out_idx_ptr[b]);
        if (out_slot >= 0) {
            float* s_dst = state_pool_ptr + out_slot * ssm_slot_stride + h * ssm_h_stride;
            #pragma unroll
            for (int vr = 0; vr < V_PER_THREAD; ++vr) {
                int v_row = v_grp + vr * V_ROWS_PER_STEP;
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    *reinterpret_cast<float4*>(s_dst + v_row * 128 + k_lane * 4 + i * 32) = s_reg[vr][i];
                }
            }
            __nv_bfloat16* cs_dst = conv_state_ptr + out_slot * conv_slot_stride;
            if (warp < 4) {
                *reinterpret_cast<uint2*>(cs_dst + 0 * conv_tap_stride + c_conv) = pack_bf16x4(s0);
                *reinterpret_cast<uint2*>(cs_dst + 1 * conv_tap_stride + c_conv) = pack_bf16x4(s1);
                *reinterpret_cast<uint2*>(cs_dst + 2 * conv_tap_stride + c_conv) = pack_bf16x4(s2);
            } else if (warp < 7) {
                *reinterpret_cast<__nv_bfloat162*>(cs_dst + 0 * conv_tap_stride + c_conv) = __floats2bfloat162_rn(s0[0], s0[1]);
                *reinterpret_cast<__nv_bfloat162*>(cs_dst + 1 * conv_tap_stride + c_conv) = __floats2bfloat162_rn(s1[0], s1[1]);
                *reinterpret_cast<__nv_bfloat162*>(cs_dst + 2 * conv_tap_stride + c_conv) = __floats2bfloat162_rn(s2[0], s2[1]);
            }
        }
    }

    if constexpr (QUANT_OUT) {
        if (b == 0 && warp == 7) {
            const int64_t total_rows = static_cast<int64_t>(gridDim.y) * t_steps;
            const int64_t pad_rows = ((total_rows + 127) / 128) * 128;
            zero_padded_mxfp8_scales_head(
                scale_out_ptr, total_rows, pad_rows, h, lane, num_heads, scale_cols
            );
        }
    }

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    cudaTriggerProgrammaticLaunchCompletion();
#endif
}

// ---------------------------------------------------------------------------
// Kernel 3a-v2: 2-barrier multi-step read-only speculative GDP decode (512T).
// Precomputes conv1d + SiLU + L2-norm + gate + alpha/beta for all T steps
// upfront across warps 0..7+T-1 (1 barrier), runs the entire T-step
// Householder recurrence barrier-free in registers (V_PER_THREAD=1), then
// runs T parallel gated RMSNorm warps after barrier #2 (2 barriers total
// instead of 2*T).
// ---------------------------------------------------------------------------
template <int T_MAX, bool HAS_LOWER_BOUND, bool NORM_BEFORE_GATE, bool USE_QK_L2NORM, bool QUANT_OUT>
__global__ void __launch_bounds__(512, 1)
fused_gdp_decode_v2_ro_bf16_kernel(
    const __nv_bfloat16* __restrict__ in_proj_ptr,
    const __nv_bfloat16* __restrict__ db_ptr,
    const __nv_bfloat16* __restrict__ conv_weight_ptr,
    const float* __restrict__ a_log_ptr,
    const float* __restrict__ dt_bias_ptr,
    const __nv_bfloat16* __restrict__ o_norm_ptr,
    const __nv_bfloat16* __restrict__ conv_state_ptr,
    const float* __restrict__ state_pool_ptr,
    const int32_t* __restrict__ init_idx_ptr,
    __nv_bfloat16* __restrict__ output_ptr,
    uint8_t* __restrict__ q_out_ptr,
    uint8_t* __restrict__ scale_out_ptr,
    __nv_bfloat16* __restrict__ verify_qkv_ptr,
    __nv_bfloat16* __restrict__ verify_decay_ptr,
    __nv_bfloat16* __restrict__ verify_beta_ptr,
    int64_t in_proj_b_stride, int64_t in_proj_t_stride,
    int64_t db_b_stride, int64_t db_t_stride,
    int64_t conv_slot_stride, int64_t conv_tap_stride,
    int64_t ssm_slot_stride, int64_t ssm_h_stride,
    int64_t out_b_stride, int64_t out_t_stride,
    int64_t vqkv_b_stride, int64_t vqkv_t_stride,
    int64_t vdec_b_stride, int64_t vdec_t_stride,
    int64_t vbet_b_stride, int64_t vbet_t_stride,
    int t_steps, int num_heads, int scale_cols, float scale, float lower_bound, float eps,
    bool store_bf16
) {
    const int64_t h = static_cast<int64_t>(blockIdx.x);
    const int64_t b = static_cast<int64_t>(blockIdx.y);
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int k_lane = tid & 7;
    const int v_row = tid >> 3;

    const int64_t q_dim = static_cast<int64_t>(num_heads) * 128;
    const int64_t k_total = static_cast<int64_t>(num_heads) * 384;
    const int64_t conv_dim = q_dim + k_total + static_cast<int64_t>(num_heads) * 192;

    // Preload static weights BEFORE PDL sync.
    int64_t c_conv = 0;
    float w0[4], w1[4], w2[4], w3[4];
    if (warp < 4) {
        c_conv = (warp == 0)
            ? (h * 128 + lane * 4)
            : (q_dim + h * 384 + (warp - 1) * 128 + lane * 4);
        const uint4* wp = reinterpret_cast<const uint4*>(conv_weight_ptr + c_conv * 4);
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            uint4 wv = __ldg(wp + p);
            const __nv_bfloat162* bp = reinterpret_cast<const __nv_bfloat162*>(&wv);
            float2 f01 = __bfloat1622float2(bp[0]);
            float2 f23 = __bfloat1622float2(bp[1]);
            float2 f45 = __bfloat1622float2(bp[2]);
            float2 f67 = __bfloat1622float2(bp[3]);
            w0[2 * p + 0] = f01.x; w1[2 * p + 0] = f01.y; w2[2 * p + 0] = f23.x; w3[2 * p + 0] = f23.y;
            w0[2 * p + 1] = f45.x; w1[2 * p + 1] = f45.y; w2[2 * p + 1] = f67.x; w3[2 * p + 1] = f67.y;
        }
    } else if (warp < 7) {
        c_conv = q_dim + k_total + h * 192 + (warp - 4) * 64 + lane * 2;
        uint4 wv = __ldg(reinterpret_cast<const uint4*>(conv_weight_ptr + c_conv * 4));
        const __nv_bfloat162* bp = reinterpret_cast<const __nv_bfloat162*>(&wv);
        float2 f01 = __bfloat1622float2(bp[0]);
        float2 f23 = __bfloat1622float2(bp[1]);
        float2 f45 = __bfloat1622float2(bp[2]);
        float2 f67 = __bfloat1622float2(bp[3]);
        w0[0] = f01.x; w1[0] = f01.y; w2[0] = f23.x; w3[0] = f23.y;
        w0[1] = f45.x; w1[1] = f45.y; w2[1] = f67.x; w3[1] = f67.y;
    }

    float neg_exp_a = 0.0f;
    float dt_bias_val = 0.0f;
    if (warp == 7 && lane < T_MAX) {
        neg_exp_a = -expf(__ldg(a_log_ptr + h));
        dt_bias_val = __ldg(dt_bias_ptr + h);
    }

    float2 onorm_w = make_float2(0.0f, 0.0f);
    if (warp < T_MAX) {
        onorm_w = __bfloat1622float2(
            __ldg(reinterpret_cast<const __nv_bfloat162*>(o_norm_ptr + h * 64 + lane * 2))
        );
    }

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    cudaGridDependencySynchronize();
#endif

    const int64_t init_slot = static_cast<int64_t>(init_idx_ptr[b]);
    if (init_slot < 0) {
        if (warp < t_steps) {
            if (store_bf16) {
                *reinterpret_cast<__nv_bfloat162*>(
                    output_ptr + b * out_b_stride + warp * out_t_stride + h * 64 + lane * 2
                ) = __floats2bfloat162_rn(0.0f, 0.0f);
            }
            if constexpr (QUANT_OUT) {
                const int64_t width = static_cast<int64_t>(num_heads) * 64;
                const int64_t sc = static_cast<int64_t>(scale_cols);
                int64_t row = b * static_cast<int64_t>(t_steps) + warp;
                *reinterpret_cast<uint16_t*>(q_out_ptr + row * width + h * 64 + lane * 2) = 0u;
                if ((lane & 15) == 0) {
                    int64_t group = h * 2 + (lane >> 4);
                    scale_out_ptr[mxfp8_sf_offset(row, group, sc)] = 0;
                    if ((num_heads & 1) && h == num_heads - 1 && lane == 16) {
                        const int64_t gp = static_cast<int64_t>(num_heads) * 2;
                        scale_out_ptr[mxfp8_sf_offset(row, gp, sc)] = 0;
                        scale_out_ptr[mxfp8_sf_offset(row, gp + 1, sc)] = 0;
                    }
                }
            }
        } else if constexpr (QUANT_OUT) {
            if (b == 0 && warp == 8) {
                const int64_t total_rows = static_cast<int64_t>(gridDim.y) * t_steps;
                const int64_t pad_rows = ((total_rows + 127) / 128) * 128;
                zero_padded_mxfp8_scales_head(
                    scale_out_ptr, total_rows, pad_rows, h, lane, num_heads, scale_cols
                );
            }
        }
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
        cudaTriggerProgrammaticLaunchCompletion();
#endif
        return;
    }

    const float* s_head = state_pool_ptr + init_slot * ssm_slot_stride + h * ssm_h_stride;
    float4 s_reg[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        s_reg[i] = *reinterpret_cast<const float4*>(s_head + v_row * 128 + k_lane * 4 + i * 32);
    }

    __shared__ float s_q[T_MAX][128];
    __shared__ float s_k[T_MAX][3][128];
    __shared__ float s_v[T_MAX][3][64];
    __shared__ float s_gate[T_MAX][64];
    __shared__ float s_gx[T_MAX][64];
    __shared__ float s_alpha[T_MAX];
    __shared__ float s_beta[T_MAX][3];

    const __nv_bfloat16* cs_init = conv_state_ptr + init_slot * conv_slot_stride;
    if (warp < 4) {
        float s0[4], s1[4], s2[4];
        unpack_bf16x4(*reinterpret_cast<const uint2*>(cs_init + 0 * conv_tap_stride + c_conv), s0);
        unpack_bf16x4(*reinterpret_cast<const uint2*>(cs_init + 1 * conv_tap_stride + c_conv), s1);
        unpack_bf16x4(*reinterpret_cast<const uint2*>(cs_init + 2 * conv_tap_stride + c_conv), s2);
        for (int t = 0; t < t_steps; ++t) {
            const __nv_bfloat16* tok_in = in_proj_ptr + b * in_proj_b_stride + t * in_proj_t_stride;
            uint2 raw = *reinterpret_cast<const uint2*>(tok_in + c_conv);
            *reinterpret_cast<uint2*>(verify_qkv_ptr + b * vqkv_b_stride + t * vqkv_t_stride + c_conv) = raw;
            float x3[4], y[4];
            unpack_bf16x4(raw, x3);
            float sq = 0.0f;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float acc = fmaf(s0[i], w0[i], fmaf(s1[i], w1[i], fmaf(s2[i], w2[i], x3[i] * w3[i])));
                float v = bf16_round(acc * fast_sigmoid(acc));
                y[i] = v;
                sq = fmaf(v, v, sq);
                s0[i] = s1[i]; s1[i] = s2[i]; s2[i] = x3[i];
            }
            if constexpr (USE_QK_L2NORM) {
                float inv_n = rsqrtf(warp32_reduce_sum(sq) + 1e-6f);
                #pragma unroll
                for (int i = 0; i < 4; ++i) y[i] *= inv_n;
            }
            float* dst = (warp == 0) ? s_q[t] : s_k[t][warp - 1];
            *reinterpret_cast<float4*>(dst + lane * 4) = make_float4(y[0], y[1], y[2], y[3]);
        }
    } else if (warp < 7) {
        float s0[2], s1[2], s2[2];
        float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(cs_init + 0 * conv_tap_stride + c_conv));
        float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(cs_init + 1 * conv_tap_stride + c_conv));
        float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(cs_init + 2 * conv_tap_stride + c_conv));
        s0[0] = f0.x; s0[1] = f0.y;
        s1[0] = f1.x; s1[1] = f1.y;
        s2[0] = f2.x; s2[1] = f2.y;
        for (int t = 0; t < t_steps; ++t) {
            const __nv_bfloat16* tok_in = in_proj_ptr + b * in_proj_b_stride + t * in_proj_t_stride;
            __nv_bfloat162 raw = *reinterpret_cast<const __nv_bfloat162*>(tok_in + c_conv);
            *reinterpret_cast<__nv_bfloat162*>(verify_qkv_ptr + b * vqkv_b_stride + t * vqkv_t_stride + c_conv) = raw;
            float2 x3 = __bfloat1622float2(raw);
            float acc0 = fmaf(s0[0], w0[0], fmaf(s1[0], w1[0], fmaf(s2[0], w2[0], x3.x * w3[0])));
            float acc1 = fmaf(s0[1], w0[1], fmaf(s1[1], w1[1], fmaf(s2[1], w2[1], x3.y * w3[1])));
            s0[0] = s1[0]; s1[0] = s2[0]; s2[0] = x3.x;
            s0[1] = s1[1]; s1[1] = s2[1]; s2[1] = x3.y;
            float y0 = bf16_round(acc0 * fast_sigmoid(acc0));
            float y1 = bf16_round(acc1 * fast_sigmoid(acc1));
            *reinterpret_cast<float2*>(s_v[t][warp - 4] + lane * 2) = make_float2(y0, y1);
        }
    } else if (warp == 7) {
        if (lane < t_steps) {
            int t = lane;
            const __nv_bfloat16* tok_db = db_ptr + b * db_b_stride + t * db_t_stride;
            __nv_bfloat16 dec_bf = tok_db[h];
            verify_decay_ptr[b * vdec_b_stride + t * vdec_t_stride + h] = dec_bf;
            float x = __bfloat162float(dec_bf) + dt_bias_val;
            float sp = (x <= 20.0f) ? log1pf(__expf(x)) : x;
            float g = neg_exp_a * sp;
            if constexpr (HAS_LOWER_BOUND) g = fmaxf(g, lower_bound);
            s_alpha[t] = __expf(g);
            #pragma unroll
            for (int u = 0; u < 3; ++u) {
                __nv_bfloat16 bet_bf = tok_db[num_heads + h * 3 + u];
                verify_beta_ptr[b * vbet_b_stride + t * vbet_t_stride + h * 3 + u] = bet_bf;
                s_beta[t][u] = fast_sigmoid(__bfloat162float(bet_bf));
            }
        }
    } else if (warp >= 8 && warp < 8 + t_steps) {
        int t = warp - 8;
        const __nv_bfloat16* tok_in = in_proj_ptr + b * in_proj_b_stride + t * in_proj_t_stride;
        float2 gf = __bfloat1622float2(
            *reinterpret_cast<const __nv_bfloat162*>(tok_in + conv_dim + h * 64 + lane * 2)
        );
        *reinterpret_cast<float2*>(s_gate[t] + lane * 2) = make_float2(
            gf.x * fast_sigmoid(gf.x), gf.y * fast_sigmoid(gf.y)
        );
    }

    __syncthreads();

    for (int t = 0; t < t_steps; ++t) {
        float alpha = s_alpha[t];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            s_reg[i].x *= alpha; s_reg[i].y *= alpha; s_reg[i].z *= alpha; s_reg[i].w *= alpha;
        }
        #pragma unroll
        for (int u = 0; u < 3; ++u) {
            float4 kv[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                kv[i] = *reinterpret_cast<const float4*>(s_k[t][u] + k_lane * 4 + i * 32);
            }
            float dot = 0.0f;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                dot = fmaf(s_reg[i].x, kv[i].x, dot);
                dot = fmaf(s_reg[i].y, kv[i].y, dot);
                dot = fmaf(s_reg[i].z, kv[i].z, dot);
                dot = fmaf(s_reg[i].w, kv[i].w, dot);
            }
            float delta = s_beta[t][u] * (s_v[t][u][v_row] - warp8_reduce_sum(dot));
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                s_reg[i].x = fmaf(delta, kv[i].x, s_reg[i].x);
                s_reg[i].y = fmaf(delta, kv[i].y, s_reg[i].y);
                s_reg[i].z = fmaf(delta, kv[i].z, s_reg[i].z);
                s_reg[i].w = fmaf(delta, kv[i].w, s_reg[i].w);
            }
        }
        float4 qv[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            qv[i] = *reinterpret_cast<const float4*>(s_q[t] + k_lane * 4 + i * 32);
        }
        float qdot = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            qdot = fmaf(s_reg[i].x, qv[i].x, qdot);
            qdot = fmaf(s_reg[i].y, qv[i].y, qdot);
            qdot = fmaf(s_reg[i].z, qv[i].z, qdot);
            qdot = fmaf(s_reg[i].w, qv[i].w, qdot);
        }
        float out_v = bf16_round(scale * warp8_reduce_sum(qdot));
        if (k_lane == 0) {
            if constexpr (NORM_BEFORE_GATE) {
                s_gx[t][v_row] = out_v;
            } else {
                s_gx[t][v_row] = out_v * s_gate[t][v_row];
            }
        }
    }

    __syncthreads();

    if (warp < t_steps) {
        int t = warp;
        float2 gx2 = *reinterpret_cast<const float2*>(s_gx[t] + lane * 2);
        float sq = gx2.x * gx2.x + gx2.y * gx2.y;
        float inv_rms = rsqrtf(warp32_reduce_sum(sq) * (1.0f / 64.0f) + eps);
        float y0 = gx2.x * inv_rms * onorm_w.x;
        float y1 = gx2.y * inv_rms * onorm_w.y;
        if constexpr (NORM_BEFORE_GATE) {
            float2 sg2 = *reinterpret_cast<const float2*>(s_gate[t] + lane * 2);
            y0 *= sg2.x;
            y1 *= sg2.y;
        }
        __nv_bfloat162 b2 = __floats2bfloat162_rn(y0, y1);
        if (store_bf16) {
            *reinterpret_cast<__nv_bfloat162*>(
                output_ptr + b * out_b_stride + t * out_t_stride + h * 64 + lane * 2
            ) = b2;
        }
        if constexpr (QUANT_OUT) {
            float2 bf = __bfloat1622float2(b2);
            int64_t row = b * static_cast<int64_t>(t_steps) + t;
            quantize_mxfp8_halfwarp_vec2(
                bf.x, bf.y, q_out_ptr, scale_out_ptr, row, h, lane, num_heads, scale_cols
            );
        }
    } else if constexpr (QUANT_OUT) {
        if (b == 0 && warp == 8) {
            const int64_t total_rows = static_cast<int64_t>(gridDim.y) * t_steps;
            const int64_t pad_rows = ((total_rows + 127) / 128) * 128;
            zero_padded_mxfp8_scales_head(
                scale_out_ptr, total_rows, pad_rows, h, lane, num_heads, scale_cols
            );
        }
    }

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    cudaTriggerProgrammaticLaunchCompletion();
#endif
}

// ---------------------------------------------------------------------------
// Kernel 3b: Multi-layer single-launch post-verify in-place GDP state advance.
// ---------------------------------------------------------------------------
template <bool HAS_LOWER_BOUND, bool USE_QK_L2NORM>
__global__ void __launch_bounds__(256)
gdp_state_advance_multilayer_kernel(
    const int64_t* __restrict__ conv_state_ptrs,
    const int64_t* __restrict__ conv_slot_strides,
    const int64_t* __restrict__ conv_tap_strides,
    const int64_t* __restrict__ ssm_state_ptrs,
    const int64_t* __restrict__ ssm_slot_strides,
    const int64_t* __restrict__ ssm_h_strides,
    const int64_t* __restrict__ conv_weight_ptrs,
    const int64_t* __restrict__ a_log_ptrs,
    const int64_t* __restrict__ dt_bias_ptrs,
    const __nv_bfloat16* __restrict__ verify_qkv_ptr,
    const __nv_bfloat16* __restrict__ verify_decay_ptr,
    const __nv_bfloat16* __restrict__ verify_beta_ptr,
    const void* __restrict__ state_rows_ptr,
    const void* __restrict__ counts_ptr,
    int64_t vqkv_l_stride,
    int64_t vqkv_b_stride,
    int64_t vqkv_t_stride,
    int64_t vdec_l_stride,
    int64_t vdec_b_stride,
    int64_t vdec_t_stride,
    int64_t vbet_l_stride,
    int64_t vbet_b_stride,
    int64_t vbet_t_stride,
    int max_t_steps,
    int num_heads,
    float lower_bound,
    bool state_rows_i64,
    bool counts_i64
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    cudaGridDependencySynchronize();
#endif

    const int64_t h = static_cast<int64_t>(blockIdx.x);
    const int64_t b = static_cast<int64_t>(blockIdx.y);
    const int64_t layer = static_cast<int64_t>(blockIdx.z);

    const int64_t row = state_rows_i64
        ? reinterpret_cast<const int64_t*>(state_rows_ptr)[b]
        : static_cast<int64_t>(reinterpret_cast<const int32_t*>(state_rows_ptr)[b]);
    const int64_t raw_cnt = counts_i64
        ? reinterpret_cast<const int64_t*>(counts_ptr)[b]
        : static_cast<int64_t>(reinterpret_cast<const int32_t*>(counts_ptr)[b]);
    const int cnt = static_cast<int>(min(raw_cnt, static_cast<int64_t>(max_t_steps)));
    if (row < 0 || cnt <= 0) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
        cudaTriggerProgrammaticLaunchCompletion();
#endif
        return;
    }

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int k_lane = tid & 7;
    const int v_grp = tid >> 3;  // 0..31 (V_PER_THREAD = 2 -> v_row = v_grp, v_grp + 32)

    __nv_bfloat16* conv_state_ptr = reinterpret_cast<__nv_bfloat16*>(conv_state_ptrs[layer]);
    const int64_t conv_slot_stride = conv_slot_strides[layer];
    const int64_t conv_tap_stride = conv_tap_strides[layer];
    float* state_pool_ptr = reinterpret_cast<float*>(ssm_state_ptrs[layer]);
    const int64_t ssm_slot_stride = ssm_slot_strides[layer];
    const int64_t ssm_h_stride = ssm_h_strides[layer];
    const __nv_bfloat16* conv_weight_ptr = reinterpret_cast<const __nv_bfloat16*>(conv_weight_ptrs[layer]);
    const float* a_log_ptr = reinterpret_cast<const float*>(a_log_ptrs[layer]);
    const float* dt_bias_ptr = reinterpret_cast<const float*>(dt_bias_ptrs[layer]);

    const int64_t q_dim = static_cast<int64_t>(num_heads) * 128;
    const int64_t k_total = static_cast<int64_t>(num_heads) * 384;

    // Load S [64, 128]: 2 rows per thread x 4 float4.
    float4 s_reg[2][4];
    float* s_head = state_pool_ptr + row * ssm_slot_stride + h * ssm_h_stride;
    #pragma unroll
    for (int vr = 0; vr < 2; ++vr) {
        int v_row = v_grp + vr * 32;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            s_reg[vr][i] = *reinterpret_cast<const float4*>(s_head + v_row * 128 + k_lane * 4 + i * 32);
        }
    }

    __nv_bfloat16* cs_ptr = conv_state_ptr + row * conv_slot_stride;
    int64_t c_conv = 0;
    float s0[4], s1[4], s2[4];
    float w0[4], w1[4], w2[4], w3[4];
    if (warp < 4) {
        c_conv = (warp == 0)
            ? (h * 128 + lane * 4)
            : (q_dim + h * 384 + (warp - 1) * 128 + lane * 4);
        unpack_bf16x4(*reinterpret_cast<const uint2*>(cs_ptr + 0 * conv_tap_stride + c_conv), s0);
        unpack_bf16x4(*reinterpret_cast<const uint2*>(cs_ptr + 1 * conv_tap_stride + c_conv), s1);
        unpack_bf16x4(*reinterpret_cast<const uint2*>(cs_ptr + 2 * conv_tap_stride + c_conv), s2);
        if (warp >= 1) {
            const uint4* wp = reinterpret_cast<const uint4*>(conv_weight_ptr + c_conv * 4);
            #pragma unroll
            for (int p = 0; p < 2; ++p) {
                uint4 wv = __ldg(wp + p);
                const __nv_bfloat162* bp = reinterpret_cast<const __nv_bfloat162*>(&wv);
                float2 f01 = __bfloat1622float2(bp[0]);
                float2 f23 = __bfloat1622float2(bp[1]);
                float2 f45 = __bfloat1622float2(bp[2]);
                float2 f67 = __bfloat1622float2(bp[3]);
                w0[2 * p + 0] = f01.x; w1[2 * p + 0] = f01.y; w2[2 * p + 0] = f23.x; w3[2 * p + 0] = f23.y;
                w0[2 * p + 1] = f45.x; w1[2 * p + 1] = f45.y; w2[2 * p + 1] = f67.x; w3[2 * p + 1] = f67.y;
            }
        }
    } else if (warp < 7) {
        c_conv = q_dim + k_total + h * 192 + (warp - 4) * 64 + lane * 2;
        float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(cs_ptr + 0 * conv_tap_stride + c_conv));
        float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(cs_ptr + 1 * conv_tap_stride + c_conv));
        float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(cs_ptr + 2 * conv_tap_stride + c_conv));
        s0[0] = f0.x; s0[1] = f0.y;
        s1[0] = f1.x; s1[1] = f1.y;
        s2[0] = f2.x; s2[1] = f2.y;
        uint4 wv = __ldg(reinterpret_cast<const uint4*>(conv_weight_ptr + c_conv * 4));
        const __nv_bfloat162* bp = reinterpret_cast<const __nv_bfloat162*>(&wv);
        float2 w01 = __bfloat1622float2(bp[0]);
        float2 w23 = __bfloat1622float2(bp[1]);
        float2 w45 = __bfloat1622float2(bp[2]);
        float2 w67 = __bfloat1622float2(bp[3]);
        w0[0] = w01.x; w1[0] = w01.y; w2[0] = w23.x; w3[0] = w23.y;
        w0[1] = w45.x; w1[1] = w45.y; w2[1] = w67.x; w3[1] = w67.y;
    }

    float neg_exp_a = 0.0f;
    float dt_bias_val = 0.0f;
    if (warp == 7 && lane == 0) {
        neg_exp_a = -expf(__ldg(a_log_ptr + h));
        dt_bias_val = __ldg(dt_bias_ptr + h);
    }

    __shared__ float s_k[3][128];
    __shared__ float s_v[3][64];
    __shared__ float s_alpha;
    __shared__ float s_beta[3];

    const __nv_bfloat16* vqkv_base = verify_qkv_ptr + layer * vqkv_l_stride + b * vqkv_b_stride;
    const __nv_bfloat16* vdec_base = verify_decay_ptr + layer * vdec_l_stride + b * vdec_b_stride;
    const __nv_bfloat16* vbet_base = verify_beta_ptr + layer * vbet_l_stride + b * vbet_b_stride;

    for (int t = 0; t < cnt; ++t) {
        const __nv_bfloat16* qkv_t = vqkv_base + t * vqkv_t_stride;

        if (warp == 0) {
            float x3[4];
            unpack_bf16x4(*reinterpret_cast<const uint2*>(qkv_t + c_conv), x3);
            #pragma unroll
            for (int i = 0; i < 4; ++i) { s0[i] = s1[i]; s1[i] = s2[i]; s2[i] = x3[i]; }
        } else if (warp < 4) {
            float x3[4], y[4];
            unpack_bf16x4(*reinterpret_cast<const uint2*>(qkv_t + c_conv), x3);
            float sq = 0.0f;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float acc = (s0[i] * w0[i] + s1[i] * w1[i]) + (s2[i] * w2[i] + x3[i] * w3[i]);
                float v = bf16_round(acc * exact_sigmoid(acc));
                y[i] = v;
                sq = fmaf(v, v, sq);
                s0[i] = s1[i]; s1[i] = s2[i]; s2[i] = x3[i];
            }
            if constexpr (USE_QK_L2NORM) {
                float inv_n = rsqrtf(warp32_reduce_sum(sq) + 1e-6f);
                #pragma unroll
                for (int i = 0; i < 4; ++i) y[i] *= inv_n;
            }
            *reinterpret_cast<float4*>(s_k[warp - 1] + lane * 4) = make_float4(y[0], y[1], y[2], y[3]);
        } else if (warp < 7) {
            float2 x3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(qkv_t + c_conv));
            float acc0 = (s0[0] * w0[0] + s1[0] * w1[0]) + (s2[0] * w2[0] + x3.x * w3[0]);
            float acc1 = (s0[1] * w0[1] + s1[1] * w1[1]) + (s2[1] * w2[1] + x3.y * w3[1]);
            s0[0] = s1[0]; s1[0] = s2[0]; s2[0] = x3.x;
            s0[1] = s1[1]; s1[1] = s2[1]; s2[1] = x3.y;
            float y0 = bf16_round(acc0 * exact_sigmoid(acc0));
            float y1 = bf16_round(acc1 * exact_sigmoid(acc1));
            *reinterpret_cast<float2*>(s_v[warp - 4] + lane * 2) = make_float2(y0, y1);
        } else {
            if (lane == 0) {
                float dval = __bfloat162float(vdec_base[t * vdec_t_stride + h]);
                float x = dval + dt_bias_val;
                float sp = (x <= 20.0f) ? log1pf(expf(x)) : x;
                float g = neg_exp_a * sp;
                if constexpr (HAS_LOWER_BOUND) {
                    g = fmaxf(g, lower_bound);
                }
                s_alpha = expf(g);
            } else if (lane <= 3) {
                int u = lane - 1;
                float bval = __bfloat162float(vbet_base[t * vbet_t_stride + h * 3 + u]);
                s_beta[u] = exact_sigmoid(bval);
            }
        }

        __syncthreads();

        float alpha = s_alpha;
        #pragma unroll
        for (int vr = 0; vr < 2; ++vr) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                s_reg[vr][i].x *= alpha;
                s_reg[vr][i].y *= alpha;
                s_reg[vr][i].z *= alpha;
                s_reg[vr][i].w *= alpha;
            }
        }

        #pragma unroll 1
        for (int u = 0; u < 3; ++u) {
            float4 kv[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                kv[i] = *reinterpret_cast<const float4*>(s_k[u] + k_lane * 4 + i * 32);
            }
            float beta_u = s_beta[u];
            #pragma unroll
            for (int vr = 0; vr < 2; ++vr) {
                int v_row = v_grp + vr * 32;
                float dot = 0.0f;
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    dot = fmaf(s_reg[vr][i].x, kv[i].x, dot);
                    dot = fmaf(s_reg[vr][i].y, kv[i].y, dot);
                    dot = fmaf(s_reg[vr][i].z, kv[i].z, dot);
                    dot = fmaf(s_reg[vr][i].w, kv[i].w, dot);
                }
                float pred = warp8_reduce_sum(dot);
                float delta = beta_u * (s_v[u][v_row] - pred);
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    s_reg[vr][i].x = fmaf(delta, kv[i].x, s_reg[vr][i].x);
                    s_reg[vr][i].y = fmaf(delta, kv[i].y, s_reg[vr][i].y);
                    s_reg[vr][i].z = fmaf(delta, kv[i].z, s_reg[vr][i].z);
                    s_reg[vr][i].w = fmaf(delta, kv[i].w, s_reg[vr][i].w);
                }
            }
        }

        if (t + 1 < cnt) {
            __syncthreads();
        }
    }

    // Commit updated S and conv_state in-place.
    #pragma unroll
    for (int vr = 0; vr < 2; ++vr) {
        int v_row = v_grp + vr * 32;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            *reinterpret_cast<float4*>(s_head + v_row * 128 + k_lane * 4 + i * 32) = s_reg[vr][i];
        }
    }
    if (warp < 4) {
        *reinterpret_cast<uint2*>(cs_ptr + 0 * conv_tap_stride + c_conv) = pack_bf16x4(s0);
        *reinterpret_cast<uint2*>(cs_ptr + 1 * conv_tap_stride + c_conv) = pack_bf16x4(s1);
        *reinterpret_cast<uint2*>(cs_ptr + 2 * conv_tap_stride + c_conv) = pack_bf16x4(s2);
    } else if (warp < 7) {
        *reinterpret_cast<__nv_bfloat162*>(cs_ptr + 0 * conv_tap_stride + c_conv) = __floats2bfloat162_rn(s0[0], s0[1]);
        *reinterpret_cast<__nv_bfloat162*>(cs_ptr + 1 * conv_tap_stride + c_conv) = __floats2bfloat162_rn(s1[0], s1[1]);
        *reinterpret_cast<__nv_bfloat162*>(cs_ptr + 2 * conv_tap_stride + c_conv) = __floats2bfloat162_rn(s2[0], s2[1]);
    }

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    cudaTriggerProgrammaticLaunchCompletion();
#endif
}

}  // namespace

void launch_gdp_prefill_prep_bf16(
    int64_t qkv_ptr, int64_t conv_weight_ptr, int64_t conv_state_ptr,
    int64_t cu_seqlens_ptr, int64_t state_idx_ptr, int64_t has_init_ptr,
    int64_t q_out_ptr, int64_t k_out_ptr, int64_t v_out_ptr,
    int64_t beta_in_ptr, int64_t beta_out_ptr,
    int64_t decay_in_ptr, int64_t a_log_ptr, int64_t dt_bias_ptr, int64_t log_decay_out_ptr,
    int64_t qkv_t_stride, int64_t state_slot_stride, int64_t state_tap_stride,
    int64_t q_t_stride, int64_t k_t_stride, int64_t v_t_stride,
    int64_t beta_in_t_stride, int64_t beta_out_t_stride, int64_t decay_in_t_stride,
    int64_t total_tokens, int num_seqs, int num_householder,
    int h_qk, int h_v, int k_dim, int v_dim, int q_dim, int k_total, int conv_dim,
    double lower_bound, int64_t flags_i64
) {
    uint32_t flags = static_cast<uint32_t>(flags_i64);
    int num_c_tiles = (conv_dim + (PREFILL_BLOCK_THREADS * 4) - 1) / (PREFILL_BLOCK_THREADS * 4);
    int num_t_tiles = static_cast<int>((total_tokens + PREFILL_BLOCK_T - 1) / PREFILL_BLOCK_T);
    bool has_aux = ((flags & ((1u << 2) | (1u << 4))) != 0);
    int extra_c = has_aux ? 1 : 0;
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();

    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;

    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(
        static_cast<unsigned int>(num_c_tiles + extra_c),
        static_cast<unsigned int>(num_t_tiles)
    );
    cfg.blockDim = dim3(PREFILL_BLOCK_THREADS);
    cfg.dynamicSmemBytes = 0;
    cfg.stream = stream;
    cfg.attrs = attr;
    cfg.numAttrs = 1;

    cudaError_t err = cudaLaunchKernelEx(
        &cfg,
        gdp_prefill_prep_bf16_kernel,
        reinterpret_cast<const __nv_bfloat16*>(qkv_ptr),
        reinterpret_cast<const __nv_bfloat16*>(conv_weight_ptr),
        reinterpret_cast<const __nv_bfloat16*>(conv_state_ptr),
        reinterpret_cast<const int32_t*>(cu_seqlens_ptr),
        reinterpret_cast<const int32_t*>(state_idx_ptr),
        reinterpret_cast<const uint8_t*>(has_init_ptr),
        reinterpret_cast<__nv_bfloat16*>(q_out_ptr),
        reinterpret_cast<__nv_bfloat16*>(k_out_ptr),
        reinterpret_cast<__nv_bfloat16*>(v_out_ptr),
        reinterpret_cast<const __nv_bfloat16*>(beta_in_ptr),
        reinterpret_cast<void*>(beta_out_ptr),
        reinterpret_cast<const void*>(decay_in_ptr),
        reinterpret_cast<const float*>(a_log_ptr),
        reinterpret_cast<const float*>(dt_bias_ptr),
        reinterpret_cast<float*>(log_decay_out_ptr),
        qkv_t_stride, state_slot_stride, state_tap_stride,
        q_t_stride, k_t_stride, v_t_stride,
        beta_in_t_stride, beta_out_t_stride, decay_in_t_stride,
        total_tokens, num_seqs, num_householder,
        h_qk, h_v, k_dim, v_dim, q_dim, k_total, conv_dim, num_c_tiles,
        static_cast<float>(lower_bound), flags
    );
    TORCH_CHECK(err == cudaSuccess, "gdp_prefill_prep_bf16_kernel launch failed: ", cudaGetErrorString(err));

    if ((flags & (1u << 0)) && num_seqs > 0) {
        cudaLaunchConfig_t cfg2 = {};
        cfg2.gridDim = dim3(
            static_cast<unsigned int>((conv_dim + 1023) / 1024),
            static_cast<unsigned int>(num_seqs)
        );
        cfg2.blockDim = dim3(128);
        cfg2.dynamicSmemBytes = 0;
        cfg2.stream = stream;
        cfg2.attrs = attr;
        cfg2.numAttrs = 1;
        cudaError_t err2 = cudaLaunchKernelEx(
            &cfg2,
            gdp_prefill_save_conv_state_bf16_kernel,
            reinterpret_cast<const __nv_bfloat16*>(qkv_ptr),
            reinterpret_cast<__nv_bfloat16*>(conv_state_ptr),
            reinterpret_cast<const int32_t*>(cu_seqlens_ptr),
            reinterpret_cast<const int32_t*>(state_idx_ptr),
            reinterpret_cast<const uint8_t*>(has_init_ptr),
            qkv_t_stride, state_slot_stride, state_tap_stride,
            conv_dim, (flags & (1u << 1)) != 0
        );
        TORCH_CHECK(err2 == cudaSuccess, "gdp_prefill_save_conv_state_bf16_kernel launch failed: ", cudaGetErrorString(err2));
    }
}

void launch_gated_rms_norm_64_bf16(
    int64_t x_ptr, int64_t gate_ptr, int64_t weight_ptr, int64_t out_ptr,
    int64_t q_out_ptr, int64_t scale_out_ptr,
    int64_t x_row_stride, int64_t gate_row_stride, int64_t out_row_stride,
    int64_t rows, int n_groups, int scale_cols, double eps,
    bool norm_before_gate, bool store_bf16, bool quant_out
) {
    if (rows <= 0) return;
    int block_threads = ((n_groups * 8 + 31) / 32) * 32;
    int64_t grid_rows = quant_out ? (((rows + 127) / 128) * 128) : rows;
    int rows_per_cta = (grid_rows >= 256) ? 4 : 1;
    int64_t grid_x = (grid_rows + rows_per_cta - 1) / rows_per_cta;
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();

    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;

    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(static_cast<unsigned int>(grid_x));
    cfg.blockDim = dim3(static_cast<unsigned int>(block_threads));
    cfg.dynamicSmemBytes = 0;
    cfg.stream = stream;
    cfg.attrs = attr;
    cfg.numAttrs = 1;

    auto dispatch = [&](auto nbg_tag, auto sb_tag, auto q_tag) {
        constexpr bool NBG = decltype(nbg_tag)::value;
        constexpr bool SB = decltype(sb_tag)::value;
        constexpr bool Q = decltype(q_tag)::value;
        cudaError_t err = cudaLaunchKernelEx(
            &cfg, gated_rms_norm_64_bf16_kernel<NBG, SB, Q>,
            reinterpret_cast<const __nv_bfloat16*>(x_ptr),
            reinterpret_cast<const __nv_bfloat16*>(gate_ptr),
            reinterpret_cast<const __nv_bfloat16*>(weight_ptr),
            reinterpret_cast<__nv_bfloat16*>(out_ptr),
            reinterpret_cast<uint8_t*>(q_out_ptr),
            reinterpret_cast<uint8_t*>(scale_out_ptr),
            x_row_stride, gate_row_stride, out_row_stride,
            rows, grid_rows, n_groups, scale_cols, rows_per_cta, static_cast<float>(eps)
        );
        TORCH_CHECK(err == cudaSuccess, "gated_rms_norm_64_bf16_kernel launch failed: ", cudaGetErrorString(err));
    };

    auto d_mode = [&](auto nbg_tag) {
        if (store_bf16 && !quant_out) dispatch(nbg_tag, std::true_type{}, std::false_type{});
        else if (store_bf16 && quant_out) dispatch(nbg_tag, std::true_type{}, std::true_type{});
        else dispatch(nbg_tag, std::false_type{}, std::true_type{});
    };

    if (norm_before_gate) d_mode(std::true_type{});
    else d_mode(std::false_type{});
}

void launch_fused_gdp_decode_bf16(
    int64_t in_proj_ptr, int64_t db_ptr, int64_t conv_weight_ptr,
    int64_t a_log_ptr, int64_t dt_bias_ptr, int64_t o_norm_ptr,
    int64_t conv_state_ptr, int64_t state_pool_ptr,
    int64_t init_idx_ptr, int64_t out_idx_ptr, int64_t output_ptr,
    int64_t q_out_ptr, int64_t scale_out_ptr,
    int64_t verify_qkv_ptr, int64_t verify_decay_ptr, int64_t verify_beta_ptr,
    int64_t in_proj_b_stride, int64_t in_proj_t_stride,
    int64_t db_b_stride, int64_t db_t_stride,
    int64_t conv_slot_stride, int64_t conv_tap_stride,
    int64_t ssm_slot_stride, int64_t ssm_h_stride,
    int64_t out_b_stride, int64_t out_t_stride,
    int64_t vqkv_b_stride, int64_t vqkv_t_stride,
    int64_t vdec_b_stride, int64_t vdec_t_stride,
    int64_t vbet_b_stride, int64_t vbet_t_stride,
    int batch, int t_steps, int num_heads, int scale_cols,
    double scale, double lower_bound, double eps,
    bool read_only_state, bool save_verify, bool has_lower_bound,
    bool norm_before_gate, bool use_qk_l2norm,
    bool store_bf16, bool quant_out
) {
    if (batch <= 0 || t_steps <= 0 || num_heads <= 0) return;
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();

    // Small grids (<= 152 CTAs, e.g. B=1..3) use 512 threads (V_PER_THREAD=1) for minimum
    // per-head latency; larger batches use 256 threads (V_PER_THREAD=2) for higher SM occupancy.
    bool use_512 = (batch * num_heads <= 152);
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;

    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(static_cast<unsigned int>(num_heads), static_cast<unsigned int>(batch));
    cfg.blockDim = dim3(use_512 ? 512u : 256u);
    cfg.dynamicSmemBytes = 0;
    cfg.stream = stream;
    cfg.attrs = attr;
    cfg.numAttrs = 1;

    // Fast 2-barrier multi-step read-only speculative verify path (2 <= t_steps <= 8, 512 threads).
    if (use_512 && read_only_state && save_verify && t_steps >= 2 && t_steps <= 8) {
        auto dispatch_v2 = [&](auto tmax_tag, auto lb_tag, auto nbg_tag, auto l2_tag, auto q_tag) {
            constexpr int TMAX = decltype(tmax_tag)::value;
            constexpr bool LB = decltype(lb_tag)::value;
            constexpr bool NBG = decltype(nbg_tag)::value;
            constexpr bool L2 = decltype(l2_tag)::value;
            constexpr bool Q = decltype(q_tag)::value;
            cudaError_t err = cudaLaunchKernelEx(
                &cfg,
                fused_gdp_decode_v2_ro_bf16_kernel<TMAX, LB, NBG, L2, Q>,
                reinterpret_cast<const __nv_bfloat16*>(in_proj_ptr),
                reinterpret_cast<const __nv_bfloat16*>(db_ptr),
                reinterpret_cast<const __nv_bfloat16*>(conv_weight_ptr),
                reinterpret_cast<const float*>(a_log_ptr),
                reinterpret_cast<const float*>(dt_bias_ptr),
                reinterpret_cast<const __nv_bfloat16*>(o_norm_ptr),
                reinterpret_cast<const __nv_bfloat16*>(conv_state_ptr),
                reinterpret_cast<const float*>(state_pool_ptr),
                reinterpret_cast<const int32_t*>(init_idx_ptr),
                reinterpret_cast<__nv_bfloat16*>(output_ptr),
                reinterpret_cast<uint8_t*>(q_out_ptr),
                reinterpret_cast<uint8_t*>(scale_out_ptr),
                reinterpret_cast<__nv_bfloat16*>(verify_qkv_ptr),
                reinterpret_cast<__nv_bfloat16*>(verify_decay_ptr),
                reinterpret_cast<__nv_bfloat16*>(verify_beta_ptr),
                in_proj_b_stride, in_proj_t_stride,
                db_b_stride, db_t_stride,
                conv_slot_stride, conv_tap_stride,
                ssm_slot_stride, ssm_h_stride,
                out_b_stride, out_t_stride,
                vqkv_b_stride, vqkv_t_stride,
                vdec_b_stride, vdec_t_stride,
                vbet_b_stride, vbet_t_stride,
                t_steps, num_heads, scale_cols,
                static_cast<float>(scale), static_cast<float>(lower_bound), static_cast<float>(eps),
                store_bf16
            );
            TORCH_CHECK(err == cudaSuccess, "fused_gdp_decode_v2_ro_bf16_kernel launch failed: ", cudaGetErrorString(err));
        };
        auto d_v2_q = [&](auto tmax_tag, auto lb_tag, auto nbg_tag, auto l2_tag) {
            if (quant_out) dispatch_v2(tmax_tag, lb_tag, nbg_tag, l2_tag, std::true_type{});
            else dispatch_v2(tmax_tag, lb_tag, nbg_tag, l2_tag, std::false_type{});
        };
        auto d_v2_tmax = [&](auto lb_tag, auto nbg_tag, auto l2_tag) {
            if (t_steps <= 5) d_v2_q(std::integral_constant<int, 5>{}, lb_tag, nbg_tag, l2_tag);
            else d_v2_q(std::integral_constant<int, 8>{}, lb_tag, nbg_tag, l2_tag);
        };
        auto d_v2_lb = [&](auto nbg_tag, auto l2_tag) {
            if (has_lower_bound) d_v2_tmax(std::true_type{}, nbg_tag, l2_tag);
            else d_v2_tmax(std::false_type{}, nbg_tag, l2_tag);
        };
        if (!norm_before_gate && use_qk_l2norm) d_v2_lb(std::false_type{}, std::true_type{});
        else if (norm_before_gate && use_qk_l2norm) d_v2_lb(std::true_type{}, std::true_type{});
        else if (!norm_before_gate && !use_qk_l2norm) d_v2_lb(std::false_type{}, std::false_type{});
        else d_v2_lb(std::true_type{}, std::false_type{});
        return;
    }

    auto dispatch = [&](auto bt_tag, auto vp_tag, auto ro_tag, auto sv_tag, auto lb_tag, auto nbg_tag, auto l2_tag, auto q_tag) {
        constexpr int BT = decltype(bt_tag)::value;
        constexpr int VP = decltype(vp_tag)::value;
        constexpr bool RO = decltype(ro_tag)::value;
        constexpr bool SV = decltype(sv_tag)::value;
        constexpr bool LB = decltype(lb_tag)::value;
        constexpr bool NBG = decltype(nbg_tag)::value;
        constexpr bool L2 = decltype(l2_tag)::value;
        constexpr bool Q = decltype(q_tag)::value;
        cudaError_t err = cudaLaunchKernelEx(
            &cfg,
            fused_gdp_decode_bf16_kernel<BT, VP, RO, SV, LB, NBG, L2, Q>,
            reinterpret_cast<const __nv_bfloat16*>(in_proj_ptr),
            reinterpret_cast<const __nv_bfloat16*>(db_ptr),
            reinterpret_cast<const __nv_bfloat16*>(conv_weight_ptr),
            reinterpret_cast<const float*>(a_log_ptr),
            reinterpret_cast<const float*>(dt_bias_ptr),
            reinterpret_cast<const __nv_bfloat16*>(o_norm_ptr),
            reinterpret_cast<__nv_bfloat16*>(conv_state_ptr),
            reinterpret_cast<float*>(state_pool_ptr),
            reinterpret_cast<const int32_t*>(init_idx_ptr),
            reinterpret_cast<const int32_t*>(out_idx_ptr),
            reinterpret_cast<__nv_bfloat16*>(output_ptr),
            reinterpret_cast<uint8_t*>(q_out_ptr),
            reinterpret_cast<uint8_t*>(scale_out_ptr),
            reinterpret_cast<__nv_bfloat16*>(verify_qkv_ptr),
            reinterpret_cast<__nv_bfloat16*>(verify_decay_ptr),
            reinterpret_cast<__nv_bfloat16*>(verify_beta_ptr),
            in_proj_b_stride, in_proj_t_stride,
            db_b_stride, db_t_stride,
            conv_slot_stride, conv_tap_stride,
            ssm_slot_stride, ssm_h_stride,
            out_b_stride, out_t_stride,
            vqkv_b_stride, vqkv_t_stride,
            vdec_b_stride, vdec_t_stride,
            vbet_b_stride, vbet_t_stride,
            t_steps, num_heads, scale_cols,
            static_cast<float>(scale), static_cast<float>(lower_bound), static_cast<float>(eps),
            store_bf16
        );
        TORCH_CHECK(err == cudaSuccess, "fused_gdp_decode_bf16_kernel launch failed: ", cudaGetErrorString(err));
    };

    auto d_inner = [&](auto bt_tag, auto vp_tag, auto nbg_tag, auto l2_tag) {
        auto d_q = [&](auto ro_tag, auto sv_tag, auto lb_tag) {
            if (quant_out) dispatch(bt_tag, vp_tag, ro_tag, sv_tag, lb_tag, nbg_tag, l2_tag, std::true_type{});
            else dispatch(bt_tag, vp_tag, ro_tag, sv_tag, lb_tag, nbg_tag, l2_tag, std::false_type{});
        };
        auto d_lb = [&](auto ro_tag, auto sv_tag) {
            if (has_lower_bound) d_q(ro_tag, sv_tag, std::true_type{});
            else d_q(ro_tag, sv_tag, std::false_type{});
        };
        if (!read_only_state && !save_verify) d_lb(std::false_type{}, std::false_type{});
        else if (!read_only_state && save_verify) d_lb(std::false_type{}, std::true_type{});
        else if (read_only_state && !save_verify) d_lb(std::true_type{}, std::false_type{});
        else d_lb(std::true_type{}, std::true_type{});
    };

    auto d_bt = [&](auto nbg_tag, auto l2_tag) {
        if (use_512) d_inner(std::integral_constant<int, 512>{}, std::integral_constant<int, 1>{}, nbg_tag, l2_tag);
        else d_inner(std::integral_constant<int, 256>{}, std::integral_constant<int, 2>{}, nbg_tag, l2_tag);
    };

    if (!norm_before_gate && use_qk_l2norm) d_bt(std::false_type{}, std::true_type{});
    else if (norm_before_gate && use_qk_l2norm) d_bt(std::true_type{}, std::true_type{});
    else if (!norm_before_gate && !use_qk_l2norm) d_bt(std::false_type{}, std::false_type{});
    else d_bt(std::true_type{}, std::false_type{});
}

void launch_gdp_state_advance_multilayer(
    int64_t conv_state_ptrs, int64_t conv_slot_strides, int64_t conv_tap_strides,
    int64_t ssm_state_ptrs, int64_t ssm_slot_strides, int64_t ssm_h_strides,
    int64_t conv_weight_ptrs, int64_t a_log_ptrs, int64_t dt_bias_ptrs,
    int64_t verify_qkv_ptr, int64_t verify_decay_ptr, int64_t verify_beta_ptr,
    int64_t state_rows_ptr, int64_t counts_ptr,
    int64_t vqkv_l_stride, int64_t vqkv_b_stride, int64_t vqkv_t_stride,
    int64_t vdec_l_stride, int64_t vdec_b_stride, int64_t vdec_t_stride,
    int64_t vbet_l_stride, int64_t vbet_b_stride, int64_t vbet_t_stride,
    int num_layers, int batch, int max_t_steps, int num_heads,
    double lower_bound, bool has_lower_bound, bool use_qk_l2norm,
    bool state_rows_i64, bool counts_i64
) {
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();

    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;

    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(
        static_cast<unsigned int>(num_heads),
        static_cast<unsigned int>(batch),
        static_cast<unsigned int>(num_layers)
    );
    cfg.blockDim = dim3(256);
    cfg.dynamicSmemBytes = 0;
    cfg.stream = stream;
    cfg.attrs = attr;
    cfg.numAttrs = 1;

    auto dispatch = [&](auto lb_tag, auto l2_tag) {
        constexpr bool LB = decltype(lb_tag)::value;
        constexpr bool L2 = decltype(l2_tag)::value;
        cudaError_t err = cudaLaunchKernelEx(
            &cfg,
            gdp_state_advance_multilayer_kernel<LB, L2>,
            reinterpret_cast<const int64_t*>(conv_state_ptrs),
            reinterpret_cast<const int64_t*>(conv_slot_strides),
            reinterpret_cast<const int64_t*>(conv_tap_strides),
            reinterpret_cast<const int64_t*>(ssm_state_ptrs),
            reinterpret_cast<const int64_t*>(ssm_slot_strides),
            reinterpret_cast<const int64_t*>(ssm_h_strides),
            reinterpret_cast<const int64_t*>(conv_weight_ptrs),
            reinterpret_cast<const int64_t*>(a_log_ptrs),
            reinterpret_cast<const int64_t*>(dt_bias_ptrs),
            reinterpret_cast<const __nv_bfloat16*>(verify_qkv_ptr),
            reinterpret_cast<const __nv_bfloat16*>(verify_decay_ptr),
            reinterpret_cast<const __nv_bfloat16*>(verify_beta_ptr),
            reinterpret_cast<const void*>(state_rows_ptr),
            reinterpret_cast<const void*>(counts_ptr),
            vqkv_l_stride, vqkv_b_stride, vqkv_t_stride,
            vdec_l_stride, vdec_b_stride, vdec_t_stride,
            vbet_l_stride, vbet_b_stride, vbet_t_stride,
            max_t_steps, num_heads, static_cast<float>(lower_bound),
            state_rows_i64, counts_i64
        );
        TORCH_CHECK(err == cudaSuccess, "gdp_state_advance_multilayer_kernel launch failed: ", cudaGetErrorString(err));
    };

    if (has_lower_bound && use_qk_l2norm) dispatch(std::true_type{}, std::true_type{});
    else if (!has_lower_bound && use_qk_l2norm) dispatch(std::false_type{}, std::true_type{});
    else if (has_lower_bound && !use_qk_l2norm) dispatch(std::true_type{}, std::false_type{});
    else dispatch(std::false_type{}, std::false_type{});
}
"""

_GDP_SM103_CPP_SRC = r"""
void launch_gdp_prefill_prep_bf16(
    int64_t qkv_ptr, int64_t conv_weight_ptr, int64_t conv_state_ptr,
    int64_t cu_seqlens_ptr, int64_t state_idx_ptr, int64_t has_init_ptr,
    int64_t q_out_ptr, int64_t k_out_ptr, int64_t v_out_ptr,
    int64_t beta_in_ptr, int64_t beta_out_ptr,
    int64_t decay_in_ptr, int64_t a_log_ptr, int64_t dt_bias_ptr, int64_t log_decay_out_ptr,
    int64_t qkv_t_stride, int64_t state_slot_stride, int64_t state_tap_stride,
    int64_t q_t_stride, int64_t k_t_stride, int64_t v_t_stride,
    int64_t beta_in_t_stride, int64_t beta_out_t_stride, int64_t decay_in_t_stride,
    int64_t total_tokens, int num_seqs, int num_householder,
    int h_qk, int h_v, int k_dim, int v_dim, int q_dim, int k_total, int conv_dim,
    double lower_bound, int64_t flags_i64);
void launch_gated_rms_norm_64_bf16(
    int64_t x_ptr, int64_t gate_ptr, int64_t weight_ptr, int64_t out_ptr,
    int64_t q_out_ptr, int64_t scale_out_ptr,
    int64_t x_row_stride, int64_t gate_row_stride, int64_t out_row_stride,
    int64_t rows, int n_groups, int scale_cols, double eps,
    bool norm_before_gate, bool store_bf16, bool quant_out);
void launch_fused_gdp_decode_bf16(
    int64_t in_proj_ptr, int64_t db_ptr, int64_t conv_weight_ptr,
    int64_t a_log_ptr, int64_t dt_bias_ptr, int64_t o_norm_ptr,
    int64_t conv_state_ptr, int64_t state_pool_ptr,
    int64_t init_idx_ptr, int64_t out_idx_ptr, int64_t output_ptr,
    int64_t q_out_ptr, int64_t scale_out_ptr,
    int64_t verify_qkv_ptr, int64_t verify_decay_ptr, int64_t verify_beta_ptr,
    int64_t in_proj_b_stride, int64_t in_proj_t_stride,
    int64_t db_b_stride, int64_t db_t_stride,
    int64_t conv_slot_stride, int64_t conv_tap_stride,
    int64_t ssm_slot_stride, int64_t ssm_h_stride,
    int64_t out_b_stride, int64_t out_t_stride,
    int64_t vqkv_b_stride, int64_t vqkv_t_stride,
    int64_t vdec_b_stride, int64_t vdec_t_stride,
    int64_t vbet_b_stride, int64_t vbet_t_stride,
    int batch, int t_steps, int num_heads, int scale_cols,
    double scale, double lower_bound, double eps,
    bool read_only_state, bool save_verify, bool has_lower_bound,
    bool norm_before_gate, bool use_qk_l2norm,
    bool store_bf16, bool quant_out);
void launch_gdp_state_advance_multilayer(
    int64_t conv_state_ptrs, int64_t conv_slot_strides, int64_t conv_tap_strides,
    int64_t ssm_state_ptrs, int64_t ssm_slot_strides, int64_t ssm_h_strides,
    int64_t conv_weight_ptrs, int64_t a_log_ptrs, int64_t dt_bias_ptrs,
    int64_t verify_qkv_ptr, int64_t verify_decay_ptr, int64_t verify_beta_ptr,
    int64_t state_rows_ptr, int64_t counts_ptr,
    int64_t vqkv_l_stride, int64_t vqkv_b_stride, int64_t vqkv_t_stride,
    int64_t vdec_l_stride, int64_t vdec_b_stride, int64_t vdec_t_stride,
    int64_t vbet_l_stride, int64_t vbet_b_stride, int64_t vbet_t_stride,
    int num_layers, int batch, int max_t_steps, int num_heads,
    double lower_bound, bool has_lower_bound, bool use_qk_l2norm,
    bool state_rows_i64, bool counts_i64);
"""

_PREFILL_FLAG_UPDATE_STATE = 1 << 0
_PREFILL_FLAG_HAS_INIT_MASK = 1 << 1
_PREFILL_FLAG_TRANSPOSE_BETA = 1 << 2
_PREFILL_FLAG_BETA_OUT_FP32 = 1 << 3
_PREFILL_FLAG_BOUNDED_DECAY = 1 << 4
_PREFILL_FLAG_DECAY_IN_FP32 = 1 << 5


@lru_cache(maxsize=4)
def _load_gdp_cuda_ext(major: int, minor: int):
    from torch.utils.cpp_extension import load_inline

    arch_suffix = "a" if (major, minor) in ((9, 0), (10, 0), (10, 3)) else ""
    arch = f"{major}{minor}{arch_suffix}"
    digest = hashlib.sha256(
        (_GDP_SM103_CUDA_SRC + torch.__version__ + str(torch.version.cuda) + arch).encode()
    ).hexdigest()[:16]
    cache_root = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "flare-sm103-jit"
    build_dir = cache_root / f"gdp_sm103_{arch}_{digest}"
    build_dir.mkdir(parents=True, exist_ok=True)
    return load_inline(
        name=f"flare_gdp_sm103_{arch}_{digest}",
        cpp_sources=[_GDP_SM103_CPP_SRC],
        cuda_sources=[_GDP_SM103_CUDA_SRC],
        functions=[
            "launch_gdp_prefill_prep_bf16",
            "launch_gated_rms_norm_64_bf16",
            "launch_fused_gdp_decode_bf16",
            "launch_gdp_state_advance_multilayer",
        ],
        extra_cuda_cflags=[
            "-O3",
            "-std=c++20",
            "-DCCCL_DISABLE_CTK_COMPATIBILITY_CHECK",
            f"-gencode=arch=compute_{arch},code=sm_{arch}",
        ],
        build_directory=str(build_dir),
        verbose=False,
    )


@triton.jit
def _gdp_decode_conv1d_silu_scatter_kernel(
    qkv_ptr,
    conv_weight_ptr,
    conv_state_ptr,
    init_idx_ptr,
    out_idx_ptr,
    step_idx_ptr,
    q_out_ptr,
    k_out_ptr,
    v_out_ptr,
    beta_in_ptr,
    beta_out_ptr,
    qkv_b_stride,
    qkv_t_stride,
    state_slot_stride,
    state_tap_stride,
    step_b_stride,
    q_b_stride,
    q_t_stride,
    k_b_stride,
    k_t_stride,
    v_b_stride,
    v_t_stride,
    beta_in_b_stride,
    beta_in_t_stride,
    beta_out_b_stride,
    beta_out_t_stride,
    T_STEPS: tl.constexpr,
    NUM_HOUSEHOLDER: tl.constexpr,
    H_QK: tl.constexpr,
    H_V: tl.constexpr,
    K_DIM: tl.constexpr,
    V_DIM: tl.constexpr,
    Q_DIM: tl.constexpr,
    K_TOTAL: tl.constexpr,
    CONV_DIM: tl.constexpr,
    BLOCK_C: tl.constexpr,
    UPDATE_STATE: tl.constexpr,
    SCATTER_CONV_PER_TOKEN: tl.constexpr,
    TRANSPOSE_BETA: tl.constexpr,
):
    """Fused GDP decode/MTP conv1d (k=4) + SiLU + coalesced state update + Q/K/V/beta scatter."""
    b_idx = tl.program_id(0).to(tl.int64)
    c_block = tl.program_id(1).to(tl.int64)
    c_offs = c_block * BLOCK_C + tl.arange(0, BLOCK_C)
    c_mask = c_offs < CONV_DIM

    is_q = c_offs < Q_DIM
    is_k = (c_offs >= Q_DIM) & (c_offs < Q_DIM + K_TOTAL)
    is_v = (c_offs >= Q_DIM + K_TOTAL) & c_mask

    if TRANSPOSE_BETA:
        beta_total = NUM_HOUSEHOLDER * H_V
        is_beta = c_offs < beta_total
        b_h = c_offs // NUM_HOUSEHOLDER
        b_u = c_offs % NUM_HOUSEHOLDER
        b_dst_off = b_u * H_V + b_h

    k_rel = tl.maximum(c_offs - Q_DIM, 0)
    k_h = k_rel // (NUM_HOUSEHOLDER * K_DIM)
    k_rem = k_rel % (NUM_HOUSEHOLDER * K_DIM)
    k_u = k_rem // K_DIM
    k_d = k_rem % K_DIM
    k_dst_off = (k_u * H_QK + k_h) * K_DIM + k_d

    v_rel = tl.maximum(c_offs - Q_DIM - K_TOTAL, 0)
    v_h = v_rel // (NUM_HOUSEHOLDER * V_DIM)
    v_rem = v_rel % (NUM_HOUSEHOLDER * V_DIM)
    v_u = v_rem // V_DIM
    v_d = v_rem % V_DIM
    v_dst_off = (v_u * H_V + v_h) * V_DIM + v_d

    init_slot = tl.load(init_idx_ptr + b_idx).to(tl.int64)
    if init_slot < 0:
        zeros = tl.zeros((BLOCK_C,), dtype=q_out_ptr.dtype.element_ty)
        for t in tl.static_range(T_STEPS):
            tl.store(q_out_ptr + b_idx * q_b_stride + t * q_t_stride + c_offs, zeros, mask=is_q)
            tl.store(k_out_ptr + b_idx * k_b_stride + t * k_t_stride + k_dst_off, zeros, mask=is_k)
            tl.store(v_out_ptr + b_idx * v_b_stride + t * v_t_stride + v_dst_off, zeros, mask=is_v)
            if TRANSPOSE_BETA:
                b_zeros = tl.zeros((BLOCK_C,), dtype=beta_out_ptr.dtype.element_ty)
                tl.store(
                    beta_out_ptr + b_idx * beta_out_b_stride + t * beta_out_t_stride + b_dst_off,
                    b_zeros,
                    mask=is_beta,
                )
        return

    w0 = tl.load(conv_weight_ptr + c_offs * 4 + 0, mask=c_mask, other=0.0).to(tl.float32)
    w1 = tl.load(conv_weight_ptr + c_offs * 4 + 1, mask=c_mask, other=0.0).to(tl.float32)
    w2 = tl.load(conv_weight_ptr + c_offs * 4 + 2, mask=c_mask, other=0.0).to(tl.float32)
    w3 = tl.load(conv_weight_ptr + c_offs * 4 + 3, mask=c_mask, other=0.0).to(tl.float32)

    s_base = conv_state_ptr + init_slot * state_slot_stride + c_offs
    s0 = tl.load(s_base + 0 * state_tap_stride, mask=c_mask, other=0.0).to(tl.float32)
    s1 = tl.load(s_base + 1 * state_tap_stride, mask=c_mask, other=0.0).to(tl.float32)
    s2 = tl.load(s_base + 2 * state_tap_stride, mask=c_mask, other=0.0).to(tl.float32)

    for t in tl.static_range(T_STEPS):
        x = tl.load(
            qkv_ptr + b_idx * qkv_b_stride + t * qkv_t_stride + c_offs,
            mask=c_mask,
            other=0.0,
        ).to(tl.float32)
        acc = s0 * w0 + s1 * w1 + s2 * w2 + x * w3
        y = (acc * tl.sigmoid(acc)).to(q_out_ptr.dtype.element_ty)
        tl.store(q_out_ptr + b_idx * q_b_stride + t * q_t_stride + c_offs, y, mask=is_q)
        tl.store(k_out_ptr + b_idx * k_b_stride + t * k_t_stride + k_dst_off, y, mask=is_k)
        tl.store(v_out_ptr + b_idx * v_b_stride + t * v_t_stride + v_dst_off, y, mask=is_v)
        if TRANSPOSE_BETA:
            b_val = tl.load(
                beta_in_ptr + b_idx * beta_in_b_stride + t * beta_in_t_stride + c_offs,
                mask=is_beta,
                other=0.0,
            ).to(beta_out_ptr.dtype.element_ty)
            tl.store(
                beta_out_ptr + b_idx * beta_out_b_stride + t * beta_out_t_stride + b_dst_off,
                b_val,
                mask=is_beta,
            )
        s0 = s1
        s1 = s2
        s2 = x
        if SCATTER_CONV_PER_TOKEN and UPDATE_STATE:
            step_slot = tl.load(step_idx_ptr + b_idx * step_b_stride + t).to(tl.int64)
            if step_slot >= 0:
                dst = conv_state_ptr + step_slot * state_slot_stride + c_offs
                tl.store(dst + 0 * state_tap_stride, s0.to(conv_state_ptr.dtype.element_ty), mask=c_mask)
                tl.store(dst + 1 * state_tap_stride, s1.to(conv_state_ptr.dtype.element_ty), mask=c_mask)
                tl.store(dst + 2 * state_tap_stride, s2.to(conv_state_ptr.dtype.element_ty), mask=c_mask)

    if (not SCATTER_CONV_PER_TOKEN) and UPDATE_STATE:
        out_slot = tl.load(out_idx_ptr + b_idx).to(tl.int64)
        if out_slot >= 0:
            dst = conv_state_ptr + out_slot * state_slot_stride + c_offs
            tl.store(dst + 0 * state_tap_stride, s0.to(conv_state_ptr.dtype.element_ty), mask=c_mask)
            tl.store(dst + 1 * state_tap_stride, s1.to(conv_state_ptr.dtype.element_ty), mask=c_mask)
            tl.store(dst + 2 * state_tap_stride, s2.to(conv_state_ptr.dtype.element_ty), mask=c_mask)


@triton.jit
def _gdp_prefill_conv1d_silu_scatter_kernel(
    qkv_ptr,
    conv_weight_ptr,
    conv_state_ptr,
    cu_seqlens_ptr,
    state_idx_ptr,
    has_init_ptr,
    q_out_ptr,
    k_out_ptr,
    v_out_ptr,
    beta_in_ptr,
    beta_out_ptr,
    qkv_t_stride,
    state_slot_stride,
    state_tap_stride,
    q_t_stride,
    k_t_stride,
    v_t_stride,
    beta_in_t_stride,
    beta_out_t_stride,
    total_tokens,
    NUM_SEQS: tl.constexpr,
    BLOCK_T: tl.constexpr,
    NUM_HOUSEHOLDER: tl.constexpr,
    H_QK: tl.constexpr,
    H_V: tl.constexpr,
    K_DIM: tl.constexpr,
    V_DIM: tl.constexpr,
    Q_DIM: tl.constexpr,
    K_TOTAL: tl.constexpr,
    CONV_DIM: tl.constexpr,
    BLOCK_C: tl.constexpr,
    HAS_INIT_MASK: tl.constexpr,
    TRANSPOSE_BETA: tl.constexpr,
):
    """Triton fallback for varlen GDP prefill conv1d (k=4) + SiLU + Q/K/V/beta scatter."""
    t_block = tl.program_id(0).to(tl.int64)
    c_block = tl.program_id(1).to(tl.int64)
    c_offs = c_block * BLOCK_C + tl.arange(0, BLOCK_C)
    c_mask = c_offs < CONV_DIM

    w0 = tl.load(conv_weight_ptr + c_offs * 4 + 0, mask=c_mask, other=0.0).to(tl.float32)
    w1 = tl.load(conv_weight_ptr + c_offs * 4 + 1, mask=c_mask, other=0.0).to(tl.float32)
    w2 = tl.load(conv_weight_ptr + c_offs * 4 + 2, mask=c_mask, other=0.0).to(tl.float32)
    w3 = tl.load(conv_weight_ptr + c_offs * 4 + 3, mask=c_mask, other=0.0).to(tl.float32)

    is_q = c_offs < Q_DIM
    is_k = (c_offs >= Q_DIM) & (c_offs < Q_DIM + K_TOTAL)
    is_v = (c_offs >= Q_DIM + K_TOTAL) & c_mask

    if TRANSPOSE_BETA:
        beta_total = NUM_HOUSEHOLDER * H_V
        is_beta = c_offs < beta_total
        b_h = c_offs // NUM_HOUSEHOLDER
        b_u = c_offs % NUM_HOUSEHOLDER
        b_dst_off = b_u * H_V + b_h

    k_rel = tl.maximum(c_offs - Q_DIM, 0)
    k_h = k_rel // (NUM_HOUSEHOLDER * K_DIM)
    k_rem = k_rel % (NUM_HOUSEHOLDER * K_DIM)
    k_u = k_rem // K_DIM
    k_d = k_rem % K_DIM
    k_dst_off = (k_u * H_QK + k_h) * K_DIM + k_d

    v_rel = tl.maximum(c_offs - Q_DIM - K_TOTAL, 0)
    v_h = v_rel // (NUM_HOUSEHOLDER * V_DIM)
    v_rem = v_rel % (NUM_HOUSEHOLDER * V_DIM)
    v_u = v_rem // V_DIM
    v_d = v_rem % V_DIM
    v_dst_off = (v_u * H_V + v_h) * V_DIM + v_d

    for dt in tl.static_range(BLOCK_T):
        tok = t_block * BLOCK_T + dt
        if tok < total_tokens:
            seq_idx = tl.full([], 0, tl.int32)
            seq_start = tl.full([], 0, tl.int64)
            seq_end = tl.full([], 0, tl.int64)
            found = tl.full([], 0, tl.int32)
            for s in range(0, NUM_SEQS):
                st = tl.load(cu_seqlens_ptr + s).to(tl.int64)
                en = tl.load(cu_seqlens_ptr + s + 1).to(tl.int64)
                is_owner = (tok >= st) & (tok < en)
                seq_idx = tl.where(is_owner, s, seq_idx)
                seq_start = tl.where(is_owner, st, seq_start)
                seq_end = tl.where(is_owner, en, seq_end)
                found = tl.where(is_owner, 1, found)

            if found == 0:
                zeros = tl.zeros((BLOCK_C,), dtype=q_out_ptr.dtype.element_ty)
                tl.store(q_out_ptr + tok * q_t_stride + c_offs, zeros, mask=is_q)
                tl.store(k_out_ptr + tok * k_t_stride + k_dst_off, zeros, mask=is_k)
                tl.store(v_out_ptr + tok * v_t_stride + v_dst_off, zeros, mask=is_v)
                if TRANSPOSE_BETA:
                    b_zeros = tl.zeros((BLOCK_C,), dtype=beta_out_ptr.dtype.element_ty)
                    tl.store(beta_out_ptr + tok * beta_out_t_stride + b_dst_off, b_zeros, mask=is_beta)
            else:
                local_pos = tok - seq_start
                slot = tl.load(state_idx_ptr + seq_idx).to(tl.int64)
                use_init = slot >= 0
                if HAS_INIT_MASK:
                    use_init = use_init & (tl.load(has_init_ptr + seq_idx) != 0)
                s_base = conv_state_ptr + tl.maximum(slot, 0) * state_slot_stride + c_offs

                if local_pos >= 3:
                    x0 = tl.load(qkv_ptr + (tok - 3) * qkv_t_stride + c_offs, mask=c_mask, other=0.0).to(tl.float32)
                else:
                    x0 = tl.load(
                        s_base + local_pos * state_tap_stride,
                        mask=c_mask & use_init,
                        other=0.0,
                    ).to(tl.float32)
                if local_pos >= 2:
                    x1 = tl.load(qkv_ptr + (tok - 2) * qkv_t_stride + c_offs, mask=c_mask, other=0.0).to(tl.float32)
                else:
                    x1 = tl.load(
                        s_base + (local_pos + 1) * state_tap_stride,
                        mask=c_mask & use_init,
                        other=0.0,
                    ).to(tl.float32)
                if local_pos >= 1:
                    x2 = tl.load(qkv_ptr + (tok - 1) * qkv_t_stride + c_offs, mask=c_mask, other=0.0).to(tl.float32)
                else:
                    x2 = tl.load(
                        s_base + 2 * state_tap_stride,
                        mask=c_mask & use_init,
                        other=0.0,
                    ).to(tl.float32)
                x3 = tl.load(qkv_ptr + tok * qkv_t_stride + c_offs, mask=c_mask, other=0.0).to(tl.float32)

                acc = x0 * w0 + x1 * w1 + x2 * w2 + x3 * w3
                y = (acc * tl.sigmoid(acc)).to(q_out_ptr.dtype.element_ty)
                tl.store(q_out_ptr + tok * q_t_stride + c_offs, y, mask=is_q)
                tl.store(k_out_ptr + tok * k_t_stride + k_dst_off, y, mask=is_k)
                tl.store(v_out_ptr + tok * v_t_stride + v_dst_off, y, mask=is_v)
                if TRANSPOSE_BETA:
                    b_val = tl.load(
                        beta_in_ptr + tok * beta_in_t_stride + c_offs,
                        mask=is_beta,
                        other=0.0,
                    ).to(beta_out_ptr.dtype.element_ty)
                    tl.store(beta_out_ptr + tok * beta_out_t_stride + b_dst_off, b_val, mask=is_beta)


@triton.jit
def _gdp_prefill_save_conv_state_kernel(
    qkv_ptr,
    conv_state_ptr,
    cu_seqlens_ptr,
    state_idx_ptr,
    has_init_ptr,
    qkv_t_stride,
    state_slot_stride,
    state_tap_stride,
    CONV_DIM: tl.constexpr,
    BLOCK_C: tl.constexpr,
    HAS_INIT_MASK: tl.constexpr,
):
    """Commit the trailing 3 conv1d taps per prefill sequence into coalesced ``conv_state``."""
    seq = tl.program_id(0).to(tl.int64)
    c_block = tl.program_id(1).to(tl.int64)
    c_offs = c_block * BLOCK_C + tl.arange(0, BLOCK_C)
    c_mask = c_offs < CONV_DIM

    slot = tl.load(state_idx_ptr + seq).to(tl.int64)
    if slot < 0:
        return
    st = tl.load(cu_seqlens_ptr + seq).to(tl.int64)
    en = tl.load(cu_seqlens_ptr + seq + 1).to(tl.int64)
    seq_len = en - st
    if seq_len <= 0:
        return

    use_init = True
    if HAS_INIT_MASK:
        use_init = tl.load(has_init_ptr + seq) != 0

    s_base = conv_state_ptr + slot * state_slot_stride + c_offs
    if seq_len >= 3:
        t0 = tl.load(qkv_ptr + (en - 3) * qkv_t_stride + c_offs, mask=c_mask, other=0.0)
        t1 = tl.load(qkv_ptr + (en - 2) * qkv_t_stride + c_offs, mask=c_mask, other=0.0)
        t2 = tl.load(qkv_ptr + (en - 1) * qkv_t_stride + c_offs, mask=c_mask, other=0.0)
    elif seq_len == 2:
        t0 = tl.load(s_base + 2 * state_tap_stride, mask=c_mask & use_init, other=0.0)
        t1 = tl.load(qkv_ptr + (en - 2) * qkv_t_stride + c_offs, mask=c_mask, other=0.0)
        t2 = tl.load(qkv_ptr + (en - 1) * qkv_t_stride + c_offs, mask=c_mask, other=0.0)
    else:
        t0 = tl.load(s_base + 1 * state_tap_stride, mask=c_mask & use_init, other=0.0)
        t1 = tl.load(s_base + 2 * state_tap_stride, mask=c_mask & use_init, other=0.0)
        t2 = tl.load(qkv_ptr + (en - 1) * qkv_t_stride + c_offs, mask=c_mask, other=0.0)

    tl.store(s_base + 0 * state_tap_stride, t0.to(conv_state_ptr.dtype.element_ty), mask=c_mask)
    tl.store(s_base + 1 * state_tap_stride, t1.to(conv_state_ptr.dtype.element_ty), mask=c_mask)
    tl.store(s_base + 2 * state_tap_stride, t2.to(conv_state_ptr.dtype.element_ty), mask=c_mask)


@triton.jit
def _gated_rms_norm_kernel(
    x_ptr,
    gate_ptr,
    weight_ptr,
    out_ptr,
    x_row_stride,
    gate_row_stride,
    out_row_stride,
    eps,
    N_GROUPS: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    NORM_BEFORE_GATE: tl.constexpr,
):
    """Triton fallback for per-head Mamba-2 gated RMSNorm (SiLU gate)."""
    row = tl.program_id(0).to(tl.int64)
    group = tl.program_id(1).to(tl.int64)
    cols = tl.arange(0, GROUP_SIZE)
    ch = group * GROUP_SIZE + cols
    x = tl.load(x_ptr + row * x_row_stride + ch).to(tl.float32)
    g = tl.load(gate_ptr + row * gate_row_stride + ch).to(tl.float32)
    w = tl.load(weight_ptr + ch).to(tl.float32)
    silu_g = g * tl.sigmoid(g)
    if NORM_BEFORE_GATE:
        var = libdevice.div_rn(tl.sum(x * x, axis=0), tl.full([], GROUP_SIZE, tl.float32))
        out = x * libdevice.rsqrt(var + eps) * w * silu_g
    else:
        gx = x * silu_g
        var = libdevice.div_rn(tl.sum(gx * gx, axis=0), tl.full([], GROUP_SIZE, tl.float32))
        out = gx * libdevice.rsqrt(var + eps) * w
    tl.store(out_ptr + row * out_row_stride + ch, out.to(out_ptr.dtype.element_ty))


class PreparedGdpDecodePrep:
    """Fused GDP decode/MTP conv1d (k=4) + SiLU + coalesced conv state update + Q/K/V scatter."""

    def __init__(
        self,
        qkv: torch.Tensor,
        conv_weight: torch.Tensor,
        conv_state: torch.Tensor,
        init_indices: torch.Tensor,
        q_out: torch.Tensor,
        k_out: torch.Tensor,
        v_out: torch.Tensor,
        *,
        out_indices: torch.Tensor | None = None,
        conv_step_indices: torch.Tensor | None = None,
        beta_in: torch.Tensor | None = None,
        beta_out: torch.Tensor | None = None,
        update_state: bool = True,
    ) -> None:
        batch, t_steps, conv_dim = qkv.shape
        _, _, h_qk, k_dim = q_out.shape
        _, _, num_u, h_v, v_dim = v_out.shape
        q_dim = h_qk * k_dim
        k_total = num_u * h_qk * k_dim
        v_total = num_u * h_v * v_dim
        if conv_dim != q_dim + k_total + v_total:
            raise ValueError(f"Expected qkv last dim {q_dim + k_total + v_total}, got {conv_dim}")
        if conv_weight.shape != (conv_dim, 4):
            raise ValueError(f"Expected conv_weight [{conv_dim}, 4], got {tuple(conv_weight.shape)}")
        if conv_state.ndim != 3 or conv_state.shape[1:] != (3, conv_dim) or conv_state.stride(2) != 1:
            raise ValueError(
                f"Expected coalesced tap-major conv_state [pool, 3, {conv_dim}], got {tuple(conv_state.shape)}"
            )
        scatter_per_tok = conv_step_indices is not None
        if scatter_per_tok and conv_step_indices.shape != (batch, t_steps):
            raise ValueError(
                f"Expected conv_step_indices [{batch}, {t_steps}], got {tuple(conv_step_indices.shape)}"
            )
        transpose_beta = beta_in is not None or beta_out is not None
        if transpose_beta:
            if beta_in is None or beta_out is None:
                raise ValueError("beta_in and beta_out must both be provided when fusing beta transpose")
            if beta_in.shape != (batch, t_steps, num_u * h_v) or beta_in.stride(2) != 1:
                raise ValueError(
                    f"Expected contiguous-last beta_in [{batch}, {t_steps}, {num_u * h_v}], got {tuple(beta_in.shape)}"
                )
            if beta_out.shape != (batch, t_steps, num_u, h_v) or not beta_out.is_contiguous():
                raise ValueError(
                    f"Expected contiguous beta_out [{batch}, {t_steps}, {num_u}, {h_v}], got {tuple(beta_out.shape)}"
                )

        block_c = 128
        self.grid = (batch, triton.cdiv(conv_dim, block_c), 1)
        self.num_warps = 4
        self.options = {
            "T_STEPS": t_steps,
            "NUM_HOUSEHOLDER": num_u,
            "H_QK": h_qk,
            "H_V": h_v,
            "K_DIM": k_dim,
            "V_DIM": v_dim,
            "Q_DIM": q_dim,
            "K_TOTAL": k_total,
            "CONV_DIM": conv_dim,
            "BLOCK_C": block_c,
            "UPDATE_STATE": update_state,
            "SCATTER_CONV_PER_TOKEN": scatter_per_tok,
            "TRANSPOSE_BETA": transpose_beta,
        }
        beta_in_arg = beta_in if transpose_beta else qkv
        beta_out_arg = beta_out if transpose_beta else q_out
        self._args = (
            qkv,
            conv_weight,
            conv_state,
            init_indices,
            init_indices if out_indices is None else out_indices,
            init_indices if conv_step_indices is None else conv_step_indices,
            q_out,
            k_out,
            v_out,
            beta_in_arg,
            beta_out_arg,
            qkv.stride(0),
            qkv.stride(1),
            conv_state.stride(0),
            conv_state.stride(1),
            conv_step_indices.stride(0) if scatter_per_tok else 0,
            q_out.stride(0),
            q_out.stride(1),
            k_out.stride(0),
            k_out.stride(1),
            v_out.stride(0),
            v_out.stride(1),
            beta_in.stride(0) if transpose_beta else 0,
            beta_in.stride(1) if transpose_beta else 0,
            beta_out.stride(0) if transpose_beta else 0,
            beta_out.stride(1) if transpose_beta else 0,
        )
        valid_slots = (
            conv_step_indices[conv_step_indices >= 0].unique().long()
            if scatter_per_tok
            else (init_indices if out_indices is None else out_indices)[
                (init_indices if out_indices is None else out_indices) >= 0
            ].unique().long()
        )
        saved_conv = conv_state.index_select(0, valid_slots).clone() if (update_state and valid_slots.numel() > 0) else None
        self.compiled = warmup_triton(
            _gdp_decode_conv1d_silu_scatter_kernel,
            self._args,
            self.grid,
            num_warps=self.num_warps,
            **self.options,
        )
        if saved_conv is not None:
            conv_state.index_copy_(0, valid_slots, saved_conv)

    def __call__(self) -> None:
        launch_triton(
            _gdp_decode_conv1d_silu_scatter_kernel,
            self.compiled,
            self._args,
            self.grid,
            num_warps=self.num_warps,
            **self.options,
        )


class PreparedGdpPrefillPrep:
    """Prepared varlen GDP prefill conv1d (k=4) + SiLU + conv state save + Q/K/V/beta/log-decay prep.

    On CUDA BF16 inputs with channel dimensions divisible by 64, executes a 4-token
    pipelined CUDA C++ sliding-window kernel with region-specialized contiguous Q/K/V
    stores, fused beta transpose, optional Flash bounded log-decay computation
    (``max(-exp(a_log) * softplus(decay_in + dt_bias), lower_bound)``), and a
    PDL-overlapped race-free trailing 3-tap ``conv_state`` commit.
    """

    def __init__(
        self,
        qkv: torch.Tensor,
        conv_weight: torch.Tensor,
        conv_state: torch.Tensor,
        cu_seqlens: torch.Tensor,
        state_indices: torch.Tensor,
        q_out: torch.Tensor,
        k_out: torch.Tensor,
        v_out: torch.Tensor,
        *,
        has_initial_state: torch.Tensor | None = None,
        beta_in: torch.Tensor | None = None,
        beta_out: torch.Tensor | None = None,
        decay_in: torch.Tensor | None = None,
        a_log: torch.Tensor | None = None,
        dt_bias: torch.Tensor | None = None,
        log_decay_out: torch.Tensor | None = None,
        lower_bound: float | None = None,
        update_state: bool = True,
    ) -> None:
        if qkv.ndim != 2:
            raise ValueError(f"Expected 2D qkv [total_tokens, conv_dim], got {tuple(qkv.shape)}")
        total_tokens, conv_dim = qkv.shape
        _, h_qk, k_dim = q_out.shape
        _, num_u, h_v, v_dim = v_out.shape
        q_dim = h_qk * k_dim
        k_total = num_u * h_qk * k_dim
        v_total = num_u * h_v * v_dim
        if conv_dim != q_dim + k_total + v_total:
            raise ValueError(f"Expected qkv last dim {q_dim + k_total + v_total}, got {conv_dim}")
        if conv_weight.shape != (conv_dim, 4):
            raise ValueError(f"Expected conv_weight [{conv_dim}, 4], got {tuple(conv_weight.shape)}")
        if conv_state.ndim != 3 or conv_state.shape[1:] != (3, conv_dim) or conv_state.stride(2) != 1:
            raise ValueError(
                f"Expected coalesced tap-major conv_state [pool, 3, {conv_dim}], got {tuple(conv_state.shape)}"
            )
        num_seqs = state_indices.shape[0]
        if cu_seqlens.shape != (num_seqs + 1,):
            raise ValueError(f"Expected cu_seqlens [{num_seqs + 1}], got {tuple(cu_seqlens.shape)}")
        has_init_mask = has_initial_state is not None
        if has_init_mask and has_initial_state.shape != (num_seqs,):
            raise ValueError(f"Expected has_initial_state [{num_seqs}]")
        transpose_beta = beta_in is not None or beta_out is not None
        if transpose_beta:
            if beta_in is None or beta_out is None:
                raise ValueError("beta_in and beta_out must both be provided when fusing beta transpose")
            if beta_in.shape != (total_tokens, num_u * h_v) or beta_in.stride(1) != 1:
                raise ValueError(
                    f"Expected contiguous-last beta_in [{total_tokens}, {num_u * h_v}], got {tuple(beta_in.shape)}"
                )
            if beta_out.shape != (total_tokens, num_u, h_v) or not beta_out.is_contiguous():
                raise ValueError(
                    f"Expected contiguous beta_out [{total_tokens}, {num_u}, {h_v}], got {tuple(beta_out.shape)}"
                )

        fused_decay = decay_in is not None or log_decay_out is not None
        if fused_decay:
            if decay_in is None or a_log is None or dt_bias is None or log_decay_out is None or lower_bound is None:
                raise ValueError(
                    "Fused bounded log-decay requires decay_in, a_log, dt_bias, log_decay_out, and lower_bound"
                )
            if decay_in.shape != (total_tokens, h_v) or decay_in.stride(1) != 1:
                raise ValueError(
                    f"Expected contiguous-last decay_in [{total_tokens}, {h_v}], got {tuple(decay_in.shape)}"
                )
            if a_log.shape != (h_v,) or dt_bias.shape != (h_v,):
                raise ValueError(f"Expected a_log and dt_bias shape ({h_v},)")
            if (
                log_decay_out.shape != (total_tokens, h_v)
                or log_decay_out.dtype != torch.float32
                or not log_decay_out.is_contiguous()
            ):
                raise ValueError("Expected contiguous float32 log_decay_out matching decay_in")

        self.update_state = update_state
        self._use_cuda_ext = (
            qkv.device.type == "cuda"
            and qkv.dtype == torch.bfloat16
            and qkv.stride(1) == 1
            and conv_weight.dtype == torch.bfloat16
            and conv_weight.is_contiguous()
            and conv_state.dtype == torch.bfloat16
            and q_out.dtype == torch.bfloat16
            and k_out.dtype == torch.bfloat16
            and v_out.dtype == torch.bfloat16
            and q_out.is_contiguous()
            and k_out.is_contiguous()
            and v_out.is_contiguous()
            and cu_seqlens.dtype == torch.int32
            and state_indices.dtype == torch.int32
            and (not has_init_mask or has_initial_state.dtype in (torch.bool, torch.uint8))
            and (not transpose_beta or (beta_in.dtype == torch.bfloat16 and beta_out.dtype in (torch.float32, torch.bfloat16)))
            and (not fused_decay or decay_in.dtype in (torch.bfloat16, torch.float32))
            and k_dim % 64 == 0
            and v_dim % 64 == 0
            and conv_dim % 64 == 0
        )

        if self._use_cuda_ext:
            major, minor = torch.cuda.get_device_capability(qkv.device)
            self._ext = _load_gdp_cuda_ext(major, minor)
            a_log_f32 = a_log.float().contiguous() if (fused_decay and a_log.dtype != torch.float32) else a_log
            dt_bias_f32 = dt_bias.float().contiguous() if (fused_decay and dt_bias.dtype != torch.float32) else dt_bias

            flags = 0
            if update_state:
                flags |= _PREFILL_FLAG_UPDATE_STATE
            if has_init_mask:
                flags |= _PREFILL_FLAG_HAS_INIT_MASK
            if transpose_beta:
                flags |= _PREFILL_FLAG_TRANSPOSE_BETA
                if beta_out.dtype == torch.float32:
                    flags |= _PREFILL_FLAG_BETA_OUT_FP32
            if fused_decay:
                flags |= _PREFILL_FLAG_BOUNDED_DECAY
                if decay_in.dtype == torch.float32:
                    flags |= _PREFILL_FLAG_DECAY_IN_FP32

            self._keepalive = (
                qkv, conv_weight, conv_state, cu_seqlens, state_indices, has_initial_state,
                q_out, k_out, v_out, beta_in, beta_out, decay_in, a_log_f32, dt_bias_f32, log_decay_out,
            )
            self._cuda_args = (
                qkv.data_ptr(),
                conv_weight.data_ptr(),
                conv_state.data_ptr(),
                cu_seqlens.data_ptr(),
                state_indices.data_ptr(),
                0 if not has_init_mask else has_initial_state.data_ptr(),
                q_out.data_ptr(),
                k_out.data_ptr(),
                v_out.data_ptr(),
                0 if not transpose_beta else beta_in.data_ptr(),
                0 if not transpose_beta else beta_out.data_ptr(),
                0 if not fused_decay else decay_in.data_ptr(),
                0 if not fused_decay else a_log_f32.data_ptr(),
                0 if not fused_decay else dt_bias_f32.data_ptr(),
                0 if not fused_decay else log_decay_out.data_ptr(),
                qkv.stride(0),
                conv_state.stride(0),
                conv_state.stride(1),
                q_out.stride(0),
                k_out.stride(0),
                v_out.stride(0),
                0 if not transpose_beta else beta_in.stride(0),
                0 if not transpose_beta else beta_out.stride(0),
                0 if not fused_decay else decay_in.stride(0),
                total_tokens,
                num_seqs,
                num_u,
                h_qk,
                h_v,
                k_dim,
                v_dim,
                q_dim,
                k_total,
                conv_dim,
                0.0 if lower_bound is None else float(lower_bound),
                flags,
            )
            return

        block_t = 4
        block_c = 128
        self.num_warps = 4
        self._scatter_grid = (triton.cdiv(total_tokens, block_t), triton.cdiv(conv_dim, block_c), 1)
        self._scatter_opts = {
            "NUM_SEQS": num_seqs,
            "BLOCK_T": block_t,
            "NUM_HOUSEHOLDER": num_u,
            "H_QK": h_qk,
            "H_V": h_v,
            "K_DIM": k_dim,
            "V_DIM": v_dim,
            "Q_DIM": q_dim,
            "K_TOTAL": k_total,
            "CONV_DIM": conv_dim,
            "BLOCK_C": block_c,
            "HAS_INIT_MASK": has_init_mask,
            "TRANSPOSE_BETA": transpose_beta,
        }
        dummy_init = state_indices
        beta_in_arg = beta_in if transpose_beta else qkv
        beta_out_arg = beta_out if transpose_beta else q_out
        self._scatter_args = (
            qkv,
            conv_weight,
            conv_state,
            cu_seqlens,
            state_indices,
            has_initial_state if has_init_mask else dummy_init,
            q_out,
            k_out,
            v_out,
            beta_in_arg,
            beta_out_arg,
            qkv.stride(0),
            conv_state.stride(0),
            conv_state.stride(1),
            q_out.stride(0),
            k_out.stride(0),
            v_out.stride(0),
            beta_in.stride(0) if transpose_beta else 0,
            beta_out.stride(0) if transpose_beta else 0,
            total_tokens,
        )
        self._scatter_compiled = warmup_triton(
            _gdp_prefill_conv1d_silu_scatter_kernel,
            self._scatter_args,
            self._scatter_grid,
            num_warps=self.num_warps,
            **self._scatter_opts,
        )

        self._fallback_decay = (
            PreparedBoundedLogDecay(decay_in, a_log, dt_bias, log_decay_out, lower_bound=lower_bound)
            if fused_decay
            else None
        )

        if update_state:
            self._save_grid = (num_seqs, triton.cdiv(conv_dim, block_c), 1)
            self._save_opts = {
                "CONV_DIM": conv_dim,
                "BLOCK_C": block_c,
                "HAS_INIT_MASK": has_init_mask,
            }
            self._save_args = (
                qkv,
                conv_state,
                cu_seqlens,
                state_indices,
                has_initial_state if has_init_mask else dummy_init,
                qkv.stride(0),
                conv_state.stride(0),
                conv_state.stride(1),
            )
            valid_slots = state_indices[state_indices >= 0].unique().long()
            saved_conv = conv_state.index_select(0, valid_slots).clone() if valid_slots.numel() > 0 else None
            self._save_compiled = warmup_triton(
                _gdp_prefill_save_conv_state_kernel,
                self._save_args,
                self._save_grid,
                num_warps=self.num_warps,
                **self._save_opts,
            )
            if saved_conv is not None:
                conv_state.index_copy_(0, valid_slots, saved_conv)

    def __call__(self) -> None:
        if self._use_cuda_ext:
            self._ext.launch_gdp_prefill_prep_bf16(*self._cuda_args)
            return
        launch_triton(
            _gdp_prefill_conv1d_silu_scatter_kernel,
            self._scatter_compiled,
            self._scatter_args,
            self._scatter_grid,
            num_warps=self.num_warps,
            **self._scatter_opts,
        )
        if self._fallback_decay is not None:
            self._fallback_decay()
        if self.update_state:
            launch_triton(
                _gdp_prefill_save_conv_state_kernel,
                self._save_compiled,
                self._save_args,
                self._save_grid,
                num_warps=self.num_warps,
                **self._save_opts,
            )


def _swizzled_mxfp8_scale_shape(rows: int, cols: int) -> tuple[int, int]:
    """Return padded ``(padded_rows, padded_scale_cols)`` for Blackwell 128x4 MMA scales."""
    if cols % 32 != 0:
        raise ValueError(f"MXFP8 block quantization requires cols divisible by 32, got {cols}")
    padded_rows = ((rows + 127) // 128) * 128
    scale_cols = ((cols // 32 + 3) // 4) * 4
    return padded_rows, scale_cols


class PreparedGatedRmsNorm:
    """Prepared per-head Mamba-2 gated RMSNorm (``group_size=64``, SiLU gate, ``norm_before_gate=False``).

    On CUDA BF16 tensors with ``group_size=64`` and ``n_groups <= 128``, executes a
    128-bit vectorized CUDA C++ kernel and optionally fuses Blackwell 128x4 swizzled
    MXFP8 quantization into ``(q_out, scale_out)``. When ``q_out`` and ``scale_out``
    are supplied, ``store_bf16=False`` skips writing ``output`` while zero-filling
    padded scale rows and columns deterministically.
    """

    def __init__(
        self,
        x: torch.Tensor,
        gate: torch.Tensor,
        weight: torch.Tensor,
        output: torch.Tensor | None = None,
        *,
        group_size: int = 64,
        eps: float = 1e-5,
        norm_before_gate: bool = False,
        q_out: torch.Tensor | None = None,
        scale_out: torch.Tensor | None = None,
        store_bf16: bool = True,
    ) -> None:
        if x.ndim != 2 or gate.shape != x.shape:
            raise ValueError("Expected matching 2D tensors [rows, H_V * V_DIM]")
        rows, width = x.shape
        if width % group_size != 0 or weight.shape != (width,):
            raise ValueError(f"Expected width divisible by {group_size} and weight [{width}]")
        n_groups = width // group_size

        quant_out = q_out is not None or scale_out is not None
        if not store_bf16 and not quant_out:
            raise ValueError("At least one of store_bf16=True or (q_out, scale_out) must be enabled")
        if store_bf16:
            if output is None or output.shape != x.shape:
                raise ValueError("Expected matching 2D output tensor [rows, H_V * V_DIM] when store_bf16=True")

        scale_cols = 0
        if quant_out:
            if q_out is None or scale_out is None:
                raise ValueError("q_out and scale_out must both be provided when enabling inline MXFP8 quantization")
            if width % 32 != 0:
                raise ValueError(f"Inline MXFP8 quantization requires width divisible by 32, got {width}")
            if (
                q_out.device != x.device
                or q_out.dtype != torch.float8_e4m3fn
                or q_out.shape != (rows, width)
                or not q_out.is_contiguous()
            ):
                raise ValueError(
                    f"Expected contiguous float8_e4m3fn q_out [{rows}, {width}] on {x.device}, "
                    f"got {tuple(q_out.shape)} ({q_out.dtype})"
                )
            padded_rows, scale_cols = _swizzled_mxfp8_scale_shape(rows, width)
            if (
                scale_out.device != x.device
                or scale_out.dtype != torch.uint8
                or not scale_out.is_contiguous()
                or scale_out.shape not in ((padded_rows, scale_cols), (padded_rows * scale_cols,))
            ):
                raise ValueError(
                    f"Expected contiguous uint8 scale_out [{padded_rows}, {scale_cols}] on {x.device}, "
                    f"got {tuple(scale_out.shape)} ({scale_out.dtype})"
                )

        sm_ok = True
        if quant_out and x.device.type == "cuda":
            sm_ok = torch.cuda.get_device_capability(x.device) >= (8, 9)

        self._use_cuda_ext = (
            x.device.type == "cuda"
            and sm_ok
            and group_size == 64
            and n_groups <= 128
            and x.dtype == torch.bfloat16
            and gate.dtype == torch.bfloat16
            and weight.dtype == torch.bfloat16
            and x.stride(1) == 1
            and gate.stride(1) == 1
            and weight.is_contiguous()
            and (not store_bf16 or (output is not None and output.dtype == torch.bfloat16 and output.stride(1) == 1))
        )
        if self._use_cuda_ext:
            major, minor = torch.cuda.get_device_capability(x.device)
            self._ext = _load_gdp_cuda_ext(major, minor)
            self._keepalive = (x, gate, weight, output, q_out, scale_out)
            self._cuda_args = (
                x.data_ptr(),
                gate.data_ptr(),
                weight.data_ptr(),
                0 if not store_bf16 else output.data_ptr(),
                0 if not quant_out else q_out.data_ptr(),
                0 if not quant_out else scale_out.data_ptr(),
                x.stride(0),
                gate.stride(0),
                0 if not store_bf16 else output.stride(0),
                rows,
                n_groups,
                scale_cols,
                float(eps),
                bool(norm_before_gate),
                bool(store_bf16),
                bool(quant_out),
            )
            return

        if quant_out or not store_bf16:
            raise ValueError(
                "Inline MXFP8 quantization (q_out/scale_out) and store_bf16=False in PreparedGatedRmsNorm "
                "require BF16 CUDA tensors on SM >= 8.9 with group_size == 64 and n_groups <= 128"
            )

        self.grid = (rows, n_groups, 1)
        self.num_warps = 2
        self.options = {
            "N_GROUPS": n_groups,
            "GROUP_SIZE": group_size,
            "NORM_BEFORE_GATE": norm_before_gate,
        }
        self._args = (
            x,
            gate,
            weight,
            output,
            x.stride(0),
            gate.stride(0),
            output.stride(0),
            float(eps),
        )
        self.compiled = warmup_triton(
            _gated_rms_norm_kernel,
            self._args,
            self.grid,
            num_warps=self.num_warps,
            **self.options,
        )

    def __call__(self) -> None:
        if self._use_cuda_ext:
            self._ext.launch_gated_rms_norm_64_bf16(*self._cuda_args)
            return
        launch_triton(
            _gated_rms_norm_kernel,
            self.compiled,
            self._args,
            self.grid,
            num_warps=self.num_warps,
            **self.options,
        )


class PreparedFusedGdpDecode:
    """Zero-allocation 4-in-1 per-head GDP decode and speculative verification kernel.

    Fuses causal conv1d (k=4) + SiLU, in-register L2 normalization, beta/decay
    extraction, ``T_STEPS`` Householder recurrence (``U=3, K=128, V=64, H_QK == H_V``),
    per-head gated RMSNorm, and optional inline Blackwell 128x4 swizzled MXFP8
    quantization into one CUDA C++ + PDL launch reading directly from
    ``in_proj [B, T, conv_dim + gate_dim + H + 3*H]`` and writing directly to
    ``output [B, T, H*64]`` (or ``[B*T, H*64]``) and/or ``(q_out, scale_out)``.

    When ``q_out`` and ``scale_out`` are supplied, ``store_bf16=False`` skips
    writing BF16 ``output`` while zero-filling inactive batch rows
    (``init_indices < 0``) and padded scale rows/columns deterministically.

    When ``read_only_state=False``, updates ``conv_state[out_slot]`` and
    ``state_pool[out_slot]`` in-place in the same launch. When ``read_only_state=True``,
    leaves ``conv_state`` and ``state_pool`` strictly unmodified and optionally writes
    compact raw per-layer tuples (``verify_raw_qkv``, ``verify_decay``, ``verify_beta``)
    for post-verify in-place commit via ``PreparedGdpStateAdvance``.
    """

    def __init__(
        self,
        in_proj: torch.Tensor,
        conv_weight: torch.Tensor,
        a_log: torch.Tensor,
        dt_bias: torch.Tensor,
        o_norm: torch.Tensor,
        conv_state: torch.Tensor,
        state_pool: torch.Tensor,
        init_indices: torch.Tensor,
        output: torch.Tensor | None = None,
        *,
        decay_beta_in: torch.Tensor | None = None,
        out_indices: torch.Tensor | None = None,
        read_only_state: bool = False,
        verify_raw_qkv: torch.Tensor | None = None,
        verify_decay: torch.Tensor | None = None,
        verify_beta: torch.Tensor | None = None,
        lower_bound: float | None = None,
        eps: float = 1e-5,
        norm_before_gate: bool = False,
        use_qk_l2norm: bool = True,
        scale: float | None = None,
        q_out: torch.Tensor | None = None,
        scale_out: torch.Tensor | None = None,
        store_bf16: bool = True,
    ) -> None:
        if in_proj.ndim != 3 or in_proj.dtype != torch.bfloat16 or in_proj.stride(2) != 1:
            raise ValueError(
                f"Expected contiguous-last BF16 in_proj [B, T, in_proj_dim], got {tuple(in_proj.shape)} ({in_proj.dtype})"
            )
        batch, t_steps, in_proj_dim = in_proj.shape
        if state_pool.ndim != 4 or state_pool.dtype != torch.float32:
            raise ValueError(f"Expected float32 state_pool [pool, H, 64, 128], got {tuple(state_pool.shape)}")
        _, num_heads, v_dim, k_dim = state_pool.shape
        if k_dim != 128 or v_dim != 64:
            raise ValueError(f"Expected K=128, V=64, got K={k_dim}, V={v_dim}")
        num_u = 3
        conv_dim = num_heads * (k_dim + num_u * k_dim + num_u * v_dim)
        gate_dim = num_heads * v_dim
        if decay_beta_in is None:
            expected_in_proj = conv_dim + gate_dim + num_heads + num_u * num_heads
            if in_proj_dim != expected_in_proj:
                raise ValueError(f"Expected in_proj last dim {expected_in_proj}, got {in_proj_dim}")
            db_ptr = in_proj.data_ptr() + (conv_dim + gate_dim) * in_proj.element_size()
            db_b_stride = in_proj.stride(0)
            db_t_stride = in_proj.stride(1)
        else:
            expected_in_proj = conv_dim + gate_dim
            if in_proj_dim != expected_in_proj:
                raise ValueError(
                    f"Expected split in_proj last dim {expected_in_proj}, got {in_proj_dim}"
                )
            if (
                decay_beta_in.shape != (batch, t_steps, num_heads + num_u * num_heads)
                or decay_beta_in.dtype != torch.bfloat16
                or decay_beta_in.stride(2) != 1
            ):
                raise ValueError(
                    f"Expected contiguous-last BF16 decay_beta_in [{batch}, {t_steps}, {num_heads + num_u * num_heads}], "
                    f"got {tuple(decay_beta_in.shape)} ({decay_beta_in.dtype})"
                )
            db_ptr = decay_beta_in.data_ptr()
            db_b_stride = decay_beta_in.stride(0)
            db_t_stride = decay_beta_in.stride(1)
        if conv_weight.shape != (conv_dim, 4) or conv_weight.dtype != torch.bfloat16 or not conv_weight.is_contiguous():
            raise ValueError(f"Expected contiguous BF16 conv_weight [{conv_dim}, 4]")
        if conv_state.ndim != 3 or conv_state.shape[1:] != (3, conv_dim) or conv_state.dtype != torch.bfloat16 or conv_state.stride(2) != 1:
            raise ValueError(f"Expected coalesced BF16 conv_state [pool, 3, {conv_dim}]")
        if o_norm.shape != (gate_dim,) or o_norm.dtype != torch.bfloat16 or not o_norm.is_contiguous():
            raise ValueError(f"Expected contiguous BF16 o_norm [{gate_dim}]")
        if a_log.shape != (num_heads,) or dt_bias.shape != (num_heads,):
            raise ValueError(f"Expected a_log and dt_bias shape ({num_heads},)")
        if init_indices.shape != (batch,) or init_indices.dtype != torch.int32:
            raise ValueError(f"Expected int32 init_indices [{batch}]")
        out_idx = init_indices if out_indices is None else out_indices
        if out_idx.shape != (batch,) or out_idx.dtype != torch.int32:
            raise ValueError(f"Expected int32 out_indices [{batch}]")

        quant_out = q_out is not None or scale_out is not None
        if not store_bf16 and not quant_out:
            raise ValueError("At least one of store_bf16=True or (q_out, scale_out) must be enabled")

        if store_bf16:
            if output is None:
                raise ValueError("output must be provided when store_bf16=True")
            if output.ndim == 2:
                if output.shape != (batch * t_steps, gate_dim) or output.dtype != torch.bfloat16 or output.stride(1) != 1:
                    raise ValueError(f"Expected BF16 output [{batch * t_steps}, {gate_dim}]")
                out_b_stride = t_steps * output.stride(0)
                out_t_stride = output.stride(0)
            elif output.ndim == 3:
                if output.shape != (batch, t_steps, gate_dim) or output.dtype != torch.bfloat16 or output.stride(2) != 1:
                    raise ValueError(f"Expected BF16 output [{batch}, {t_steps}, {gate_dim}]")
                out_b_stride = output.stride(0)
                out_t_stride = output.stride(1)
            else:
                raise ValueError(f"Expected 2D or 3D output tensor, got {output.ndim}D")
            output_ptr = output.data_ptr()
        else:
            output_ptr = 0
            out_b_stride = 0
            out_t_stride = 0

        scale_cols = 0
        if quant_out:
            if q_out is None or scale_out is None:
                raise ValueError("q_out and scale_out must both be provided when enabling inline MXFP8 quantization")
            if (
                q_out.device != in_proj.device
                or q_out.dtype != torch.float8_e4m3fn
                or q_out.shape not in ((batch * t_steps, gate_dim), (batch, t_steps, gate_dim))
                or not q_out.is_contiguous()
            ):
                raise ValueError(
                    f"Expected contiguous float8_e4m3fn q_out [{batch * t_steps}, {gate_dim}] or "
                    f"[{batch}, {t_steps}, {gate_dim}] on {in_proj.device}, got {tuple(q_out.shape)} ({q_out.dtype})"
                )
            padded_rows, scale_cols = _swizzled_mxfp8_scale_shape(batch * t_steps, gate_dim)
            if (
                scale_out.device != in_proj.device
                or scale_out.dtype != torch.uint8
                or not scale_out.is_contiguous()
                or scale_out.shape not in ((padded_rows, scale_cols), (padded_rows * scale_cols,))
            ):
                raise ValueError(
                    f"Expected contiguous uint8 scale_out [{padded_rows}, {scale_cols}] on {in_proj.device}, "
                    f"got {tuple(scale_out.shape)} ({scale_out.dtype})"
                )

        save_verify = verify_raw_qkv is not None or verify_decay is not None or verify_beta is not None
        if save_verify:
            if verify_raw_qkv is None or verify_decay is None or verify_beta is None:
                raise ValueError("verify_raw_qkv, verify_decay, and verify_beta must all be provided together")
            if verify_raw_qkv.shape != (batch, t_steps, conv_dim) or verify_raw_qkv.dtype != torch.bfloat16 or verify_raw_qkv.stride(2) != 1:
                raise ValueError(f"Expected contiguous-last BF16 verify_raw_qkv [{batch}, {t_steps}, {conv_dim}]")
            if verify_decay.shape != (batch, t_steps, num_heads) or verify_decay.dtype != torch.bfloat16 or verify_decay.stride(2) != 1:
                raise ValueError(f"Expected contiguous-last BF16 verify_decay [{batch}, {t_steps}, {num_heads}]")
            if verify_beta.shape != (batch, t_steps, num_u * num_heads) or verify_beta.dtype != torch.bfloat16 or verify_beta.stride(2) != 1:
                raise ValueError(f"Expected contiguous-last BF16 verify_beta [{batch}, {t_steps}, {num_u * num_heads}]")

        a_log_f32 = a_log.float().contiguous() if a_log.dtype != torch.float32 else a_log.contiguous()
        dt_bias_f32 = dt_bias.float().contiguous() if dt_bias.dtype != torch.float32 else dt_bias.contiguous()
        major, minor = torch.cuda.get_device_capability(in_proj.device)
        if quant_out and (major, minor) < (8, 9):
            raise ValueError(
                f"Inline MXFP8 quantization in PreparedFusedGdpDecode requires SM >= 8.9, got SM {major}.{minor}"
            )
        self._ext = _load_gdp_cuda_ext(major, minor)
        self._keepalive = (
            in_proj, decay_beta_in, conv_weight, a_log_f32, dt_bias_f32, o_norm, conv_state, state_pool,
            init_indices, out_idx, output, q_out, scale_out, verify_raw_qkv, verify_decay, verify_beta,
        )
        self._cuda_args = (
            in_proj.data_ptr(),
            db_ptr,
            conv_weight.data_ptr(),
            a_log_f32.data_ptr(),
            dt_bias_f32.data_ptr(),
            o_norm.data_ptr(),
            conv_state.data_ptr(),
            state_pool.data_ptr(),
            init_indices.data_ptr(),
            out_idx.data_ptr(),
            output_ptr,
            0 if not quant_out else q_out.data_ptr(),
            0 if not quant_out else scale_out.data_ptr(),
            0 if not save_verify else verify_raw_qkv.data_ptr(),
            0 if not save_verify else verify_decay.data_ptr(),
            0 if not save_verify else verify_beta.data_ptr(),
            in_proj.stride(0),
            in_proj.stride(1),
            db_b_stride,
            db_t_stride,
            conv_state.stride(0),
            conv_state.stride(1),
            state_pool.stride(0),
            state_pool.stride(1),
            out_b_stride,
            out_t_stride,
            0 if not save_verify else verify_raw_qkv.stride(0),
            0 if not save_verify else verify_raw_qkv.stride(1),
            0 if not save_verify else verify_decay.stride(0),
            0 if not save_verify else verify_decay.stride(1),
            0 if not save_verify else verify_beta.stride(0),
            0 if not save_verify else verify_beta.stride(1),
            batch,
            t_steps,
            num_heads,
            scale_cols,
            (1.0 / math.sqrt(k_dim)) if scale is None else float(scale),
            0.0 if lower_bound is None else float(lower_bound),
            float(eps),
            bool(read_only_state),
            bool(save_verify),
            lower_bound is not None,
            bool(norm_before_gate),
            bool(use_qk_l2norm),
            bool(store_bf16),
            bool(quant_out),
        )

    def __call__(self) -> None:
        self._ext.launch_fused_gdp_decode_bf16(*self._cuda_args)


class PreparedGdpStateAdvance:
    """Single-launch multi-layer post-verify in-place GDP state commit.

    Advances both ``conv_state`` and FP32 ``state_pool`` in-place for
    ``step = 0 .. counts[b] - 1`` across all ``L`` GDP layers in one ``(H, B, L)``
    kernel launch using compact raw verify buffers captured during read-only
    speculative verification (``PreparedFusedGdpDecode(..., read_only_state=True)``).

    ``state_rows`` and ``counts`` may be bound in ``__init__`` for zero-argument
    CUDA-graph invocation and/or overridden per call via
    ``advance(state_rows=..., counts=...)``.
    """

    def __init__(
        self,
        conv_states: Sequence[torch.Tensor],
        state_pools: Sequence[torch.Tensor],
        conv_weights: Sequence[torch.Tensor],
        a_logs: Sequence[torch.Tensor],
        dt_biases: Sequence[torch.Tensor],
        verify_raw_qkv: torch.Tensor,
        verify_decay: torch.Tensor,
        verify_beta: torch.Tensor,
        *,
        state_rows: torch.Tensor | None = None,
        counts: torch.Tensor | None = None,
        lower_bound: float | None = None,
        use_qk_l2norm: bool = True,
    ) -> None:
        num_layers = len(conv_states)
        if num_layers == 0:
            raise ValueError("PreparedGdpStateAdvance requires at least one GDP layer")
        if not (len(state_pools) == len(conv_weights) == len(a_logs) == len(dt_biases) == num_layers):
            raise ValueError("All per-layer sequences must have the same length")
        if verify_raw_qkv.ndim != 4 or verify_raw_qkv.dtype != torch.bfloat16 or verify_raw_qkv.stride(3) != 1:
            raise ValueError("Expected contiguous-last BF16 verify_raw_qkv [L, B, T, conv_dim]")
        l_dim, batch, max_t_steps, conv_dim = verify_raw_qkv.shape
        if l_dim != num_layers:
            raise ValueError(f"Expected verify_raw_qkv layer dim {num_layers}, got {l_dim}")
        _, num_heads, v_dim, k_dim = state_pools[0].shape
        if k_dim != 128 or v_dim != 64:
            raise ValueError(f"Expected K=128, V=64, got K={k_dim}, V={v_dim}")
        expected_conv_dim = num_heads * (128 + 3 * 128 + 3 * 64)
        if conv_dim != expected_conv_dim:
            raise ValueError(f"Expected conv_dim {expected_conv_dim}, got {conv_dim}")
        if verify_decay.shape != (num_layers, batch, max_t_steps, num_heads) or verify_decay.dtype != torch.bfloat16 or verify_decay.stride(3) != 1:
            raise ValueError(f"Expected contiguous-last BF16 verify_decay [{num_layers}, {batch}, {max_t_steps}, {num_heads}]")
        if verify_beta.shape != (num_layers, batch, max_t_steps, 3 * num_heads) or verify_beta.dtype != torch.bfloat16 or verify_beta.stride(3) != 1:
            raise ValueError(f"Expected contiguous-last BF16 verify_beta [{num_layers}, {batch}, {max_t_steps}, {3 * num_heads}]")

        device = verify_raw_qkv.device
        a_logs_f32 = [t.float().contiguous() if t.dtype != torch.float32 else t.contiguous() for t in a_logs]
        dt_biases_f32 = [t.float().contiguous() if t.dtype != torch.float32 else t.contiguous() for t in dt_biases]

        for l_idx in range(num_layers):
            cs = conv_states[l_idx]
            sp = state_pools[l_idx]
            cw = conv_weights[l_idx]
            if cs.ndim != 3 or cs.shape[1:] != (3, conv_dim) or cs.dtype != torch.bfloat16 or cs.stride(2) != 1:
                raise ValueError(f"Layer {l_idx}: expected coalesced BF16 conv_state [pool, 3, {conv_dim}]")
            if sp.ndim != 4 or sp.shape[1:] != (num_heads, 64, 128) or sp.dtype != torch.float32:
                raise ValueError(f"Layer {l_idx}: expected float32 state_pool [pool, {num_heads}, 64, 128]")
            if cw.shape != (conv_dim, 4) or cw.dtype != torch.bfloat16 or not cw.is_contiguous():
                raise ValueError(f"Layer {l_idx}: expected contiguous BF16 conv_weight [{conv_dim}, 4]")

        def _i64_table(vals: list[int]) -> torch.Tensor:
            return torch.tensor(vals, dtype=torch.int64, device=device)

        self._conv_state_ptrs = _i64_table([t.data_ptr() for t in conv_states])
        self._conv_slot_strides = _i64_table([t.stride(0) for t in conv_states])
        self._conv_tap_strides = _i64_table([t.stride(1) for t in conv_states])
        self._ssm_state_ptrs = _i64_table([t.data_ptr() for t in state_pools])
        self._ssm_slot_strides = _i64_table([t.stride(0) for t in state_pools])
        self._ssm_h_strides = _i64_table([t.stride(1) for t in state_pools])
        self._conv_weight_ptrs = _i64_table([t.data_ptr() for t in conv_weights])
        self._a_log_ptrs = _i64_table([t.data_ptr() for t in a_logs_f32])
        self._dt_bias_ptrs = _i64_table([t.data_ptr() for t in dt_biases_f32])

        self._default_state_rows = state_rows
        self._default_counts = counts
        self._num_layers = num_layers
        self._batch = batch
        self._max_t_steps = max_t_steps
        self._num_heads = num_heads
        self._lower_bound = 0.0 if lower_bound is None else float(lower_bound)
        self._has_lower_bound = lower_bound is not None
        self._use_qk_l2norm = bool(use_qk_l2norm)

        major, minor = torch.cuda.get_device_capability(device)
        self._ext = _load_gdp_cuda_ext(major, minor)
        self._keepalive = (
            tuple(conv_states), tuple(state_pools), tuple(conv_weights),
            tuple(a_logs_f32), tuple(dt_biases_f32),
            verify_raw_qkv, verify_decay, verify_beta,
            state_rows, counts,
            self._conv_state_ptrs, self._conv_slot_strides, self._conv_tap_strides,
            self._ssm_state_ptrs, self._ssm_slot_strides, self._ssm_h_strides,
            self._conv_weight_ptrs, self._a_log_ptrs, self._dt_bias_ptrs,
        )
        self._prefix_args = (
            self._conv_state_ptrs.data_ptr(),
            self._conv_slot_strides.data_ptr(),
            self._conv_tap_strides.data_ptr(),
            self._ssm_state_ptrs.data_ptr(),
            self._ssm_slot_strides.data_ptr(),
            self._ssm_h_strides.data_ptr(),
            self._conv_weight_ptrs.data_ptr(),
            self._a_log_ptrs.data_ptr(),
            self._dt_bias_ptrs.data_ptr(),
            verify_raw_qkv.data_ptr(),
            verify_decay.data_ptr(),
            verify_beta.data_ptr(),
        )
        self._suffix_args = (
            verify_raw_qkv.stride(0),
            verify_raw_qkv.stride(1),
            verify_raw_qkv.stride(2),
            verify_decay.stride(0),
            verify_decay.stride(1),
            verify_decay.stride(2),
            verify_beta.stride(0),
            verify_beta.stride(1),
            verify_beta.stride(2),
            num_layers,
            batch,
            max_t_steps,
            num_heads,
            self._lower_bound,
            self._has_lower_bound,
            self._use_qk_l2norm,
        )

    def __call__(
        self,
        state_rows: torch.Tensor | None = None,
        counts: torch.Tensor | None = None,
    ) -> None:
        sr = self._default_state_rows if state_rows is None else state_rows
        cnt = self._default_counts if counts is None else counts
        if sr is None or cnt is None:
            raise ValueError("state_rows and counts must be supplied in __init__ or __call__")
        self._ext.launch_gdp_state_advance_multilayer(
            *self._prefix_args,
            sr.data_ptr(),
            cnt.data_ptr(),
            *self._suffix_args,
            sr.dtype == torch.int64,
            cnt.dtype == torch.int64,
        )


@triton.jit
def _bounded_log_decay_kernel(
    decay_ptr,
    a_log_ptr,
    dt_bias_ptr,
    output_ptr,
    decay_token_stride,
    numel,
    lower_bound,
    HEADS: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    offsets = tl.program_id(0).to(tl.int64) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < numel
    token = offsets // HEADS
    head = offsets % HEADS
    decay = tl.load(decay_ptr + token * decay_token_stride + head, mask=mask, other=0.0).to(tl.float32)
    a_log = tl.load(a_log_ptr + head, mask=mask, other=0.0).to(tl.float32)
    dt_bias = tl.load(dt_bias_ptr + head, mask=mask, other=0.0).to(tl.float32)
    x = decay + dt_bias
    softplus = tl.where(x <= 20.0, tl.log(1.0 + tl.exp(x)), x)
    log_decay = -tl.exp(a_log) * softplus
    tl.store(output_ptr + offsets, tl.maximum(log_decay, lower_bound), mask=mask)


@triton.jit
def _gdp_decode_mtp_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    state_pool_ptr,
    init_idx_ptr,
    out_idx_ptr,
    ssm_idx_ptr,
    a_log_ptr,
    a_ptr,
    dt_bias_ptr,
    b_ptr,
    out_ptr,
    q_b_stride,
    q_t_stride,
    q_h_stride,
    k_b_stride,
    k_t_stride,
    k_u_stride,
    k_h_stride,
    v_b_stride,
    v_t_stride,
    v_u_stride,
    v_h_stride,
    a_b_stride,
    a_t_stride,
    b_b_stride,
    b_t_stride,
    b_u_stride,
    out_b_stride,
    out_t_stride,
    out_h_stride,
    ssm_b_stride,
    state_slot_stride,
    state_h_stride,
    scale,
    lower_bound,
    T_STEPS: tl.constexpr,
    NUM_HOUSEHOLDER: tl.constexpr,
    H_QK: tl.constexpr,
    H_V: tl.constexpr,
    K_DIM: tl.constexpr,
    V_DIM: tl.constexpr,
    V_TILE: tl.constexpr,
    HAS_LOWER_BOUND: tl.constexpr,
    USE_QK_L2NORM: tl.constexpr,
    DISABLE_STATE_UPDATE: tl.constexpr,
    SCATTER_PER_TOKEN: tl.constexpr,
):
    """Fused SM103 GDP decode / MTP kernel over FP32 state pool ``[pool, HV, V, K]``."""
    b_idx = tl.program_id(0).to(tl.int64)
    hv = tl.program_id(1).to(tl.int64)
    vt = tl.program_id(2).to(tl.int64)

    init_slot = tl.load(init_idx_ptr + b_idx).to(tl.int64)
    v_offs = vt * V_TILE + tl.arange(0, V_TILE)
    k_offs = tl.arange(0, K_DIM)
    v_mask = v_offs < V_DIM

    if init_slot < 0:
        zeros = tl.zeros((V_TILE,), dtype=out_ptr.dtype.element_ty)
        for t in tl.static_range(T_STEPS):
            tl.store(
                out_ptr + b_idx * out_b_stride + t * out_t_stride + hv * out_h_stride + v_offs,
                zeros,
                mask=v_mask,
            )
        return

    hqk = hv % H_QK
    a_log = tl.load(a_log_ptr + hv).to(tl.float32)
    dt_bias = tl.load(dt_bias_ptr + hv).to(tl.float32)
    neg_exp_a = -tl.exp(a_log)

    s_base = state_pool_ptr + init_slot * state_slot_stride + hv * state_h_stride
    state = tl.load(
        s_base + v_offs[:, None] * K_DIM + k_offs[None, :],
        mask=v_mask[:, None],
        other=0.0,
    ).to(tl.float32)

    for t in tl.static_range(T_STEPS):
        a_val = tl.load(a_ptr + b_idx * a_b_stride + t * a_t_stride + hv).to(tl.float32)
        x = a_val + dt_bias
        softplus = tl.where(x <= 20.0, tl.log(1.0 + tl.exp(x)), x)
        g = neg_exp_a * softplus
        if HAS_LOWER_BOUND:
            g = tl.maximum(g, lower_bound)
        alpha = tl.exp(g)
        state = state * alpha

        for u in tl.static_range(NUM_HOUSEHOLDER):
            k_vec = tl.load(
                k_ptr + b_idx * k_b_stride + t * k_t_stride + u * k_u_stride + hqk * k_h_stride + k_offs
            ).to(tl.float32)
            if USE_QK_L2NORM:
                k_inv_norm = libdevice.rsqrt(tl.sum(k_vec * k_vec, axis=0) + 1e-6)
                k_vec = k_vec * k_inv_norm
            v_vec = tl.load(
                v_ptr + b_idx * v_b_stride + t * v_t_stride + u * v_u_stride + hv * v_h_stride + v_offs,
                mask=v_mask,
                other=0.0,
            ).to(tl.float32)
            b_logit = tl.load(
                b_ptr + b_idx * b_b_stride + t * b_t_stride + u * b_u_stride + hv
            ).to(tl.float32)
            beta = tl.sigmoid(b_logit)
            pred = tl.sum(state * k_vec[None, :], axis=1)
            delta = beta * (v_vec - pred)
            state = state + delta[:, None] * k_vec[None, :]

        q_vec = tl.load(
            q_ptr + b_idx * q_b_stride + t * q_t_stride + hqk * q_h_stride + k_offs
        ).to(tl.float32)
        if USE_QK_L2NORM:
            q_inv_norm = libdevice.rsqrt(tl.sum(q_vec * q_vec, axis=0) + 1e-6)
            q_vec = q_vec * q_inv_norm
        out_vec = scale * tl.sum(state * q_vec[None, :], axis=1)
        tl.store(
            out_ptr + b_idx * out_b_stride + t * out_t_stride + hv * out_h_stride + v_offs,
            out_vec.to(out_ptr.dtype.element_ty),
            mask=v_mask,
        )

        if SCATTER_PER_TOKEN and (not DISABLE_STATE_UPDATE):
            step_slot = tl.load(ssm_idx_ptr + b_idx * ssm_b_stride + t).to(tl.int64)
            if step_slot >= 0:
                dst = state_pool_ptr + step_slot * state_slot_stride + hv * state_h_stride
                tl.store(
                    dst + v_offs[:, None] * K_DIM + k_offs[None, :],
                    state,
                    mask=v_mask[:, None],
                )

    if (not SCATTER_PER_TOKEN) and (not DISABLE_STATE_UPDATE):
        out_slot = tl.load(out_idx_ptr + b_idx).to(tl.int64)
        if out_slot >= 0:
            dst = state_pool_ptr + out_slot * state_slot_stride + hv * state_h_stride
            tl.store(
                dst + v_offs[:, None] * K_DIM + k_offs[None, :],
                state,
                mask=v_mask[:, None],
            )


class PreparedBoundedLogDecay:
    """Prepared Triton kernel computing ``max(-exp(A_log) * softplus(a + dt_bias), lower_bound)``."""

    def __init__(
        self,
        decay: torch.Tensor,
        a_log: torch.Tensor,
        dt_bias: torch.Tensor,
        output: torch.Tensor,
        *,
        lower_bound: float,
    ) -> None:
        if decay.ndim != 2 or decay.stride(1) != 1:
            raise ValueError("Expected [tokens, heads] decay logits with contiguous heads")
        heads = decay.shape[1]
        if a_log.shape != (heads,) or dt_bias.shape != (heads,):
            raise ValueError(f"Expected a_log and dt_bias shape ({heads},)")
        if output.shape != decay.shape or output.dtype != torch.float32 or not output.is_contiguous():
            raise ValueError("Expected contiguous float32 output matching decay")

        block_size = 1024
        self.grid = (triton.cdiv(decay.numel(), block_size), 1, 1)
        self.options = {"HEADS": heads, "BLOCK_SIZE": block_size}
        self._args = (
            decay,
            a_log,
            dt_bias,
            output,
            decay.stride(0),
            decay.numel(),
            float(lower_bound),
        )
        self.compiled = warmup_triton(
            _bounded_log_decay_kernel,
            self._args,
            self.grid,
            **self.options,
        )

    def __call__(self) -> None:
        launch_triton(
            _bounded_log_decay_kernel,
            self.compiled,
            self._args,
            self.grid,
            **self.options,
        )


class Sm103GdpPrefill:
    """Prepared SM103 cuDNN Frost Gated DeltaProduct prefill over an FP32 state pool.

    Supports both Nano (unbounded in-kernel decay, ``lower_bound=None``) and Flash
    (bounded log-decay ``lower_bound=-20.0``). When ``precomputed_log_decay=True``,
    consumes ``log_decay_buf`` produced by ``PreparedGdpPrefillPrep`` directly
    without launching a separate ``PreparedBoundedLogDecay`` kernel.
    """

    def __init__(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        decay: torch.Tensor,
        beta_logits: torch.Tensor,
        a_log: torch.Tensor,
        dt_bias: torch.Tensor,
        ssm_state: torch.Tensor,
        state_indices: torch.Tensor,
        cu_seqlens: torch.Tensor,
        output: torch.Tensor,
        *,
        lower_bound: float | None = None,
        workspace_box: list[torch.Tensor | None] | None = None,
        log_decay_buf: torch.Tensor | None = None,
        precomputed_log_decay: bool = False,
    ) -> None:
        from cudnn.linear_attention.ops import gdp as cudnn_gdp
        from cudnn.linear_attention.ops.common import get_handle

        if q.ndim != 3 or k.ndim != 4 or v.ndim != 4:
            raise ValueError(
                "Expected q [T, H, K], k [T, U, H, K], v [T, U, HV, V]"
            )
        if beta_logits.dtype != torch.float32 or not beta_logits.is_contiguous():
            raise ValueError("cuDNN GDP prefill requires contiguous float32 beta_logits [T, U, HV]")
        if ssm_state.ndim != 4 or ssm_state.dtype != torch.float32:
            raise ValueError("Expected float32 ssm_state [pool, HV, V, K]")

        self.q = q
        self.k = k
        self.v = v
        self.beta_logits = beta_logits
        self.a_log = a_log
        self.dt_bias = dt_bias
        self.ssm_state = ssm_state
        self.state_indices = state_indices
        self.cu_seqlens = cu_seqlens
        self.output = output
        self.in_kernel_decay = lower_bound is None
        self.num_householder = k.shape[1]

        if lower_bound is not None:
            if precomputed_log_decay:
                if log_decay_buf is None:
                    raise ValueError("precomputed_log_decay=True requires log_decay_buf")
                self.log_decay = log_decay_buf
                self.bounded_decay = None
                decay_in = self.log_decay
            else:
                self.log_decay = (
                    torch.empty(decay.shape, dtype=torch.float32, device=decay.device)
                    if log_decay_buf is None
                    else log_decay_buf
                )
                self.bounded_decay = PreparedBoundedLogDecay(
                    decay, a_log, dt_bias, self.log_decay, lower_bound=lower_bound
                )
                self.bounded_decay()
                decay_in = self.log_decay
        else:
            self.log_decay = None
            self.bounded_decay = None
            decay_in = decay

        valid_slots = state_indices[state_indices >= 0].unique().long()
        saved_slots = ssm_state.index_select(0, valid_slots).clone() if valid_slots.numel() > 0 else None

        known = set(cudnn_gdp.fprop_cache)
        fwd = cudnn_gdp.run_gdp_fwd(
            q,
            k,
            v,
            decay_in,
            beta_logits,
            cu_seqlens,
            self.num_householder,
            scale=1.0 / math.sqrt(q.shape[-1]),
            initial_state=ssm_state,
            final_state_out=ssm_state,
            state_indices=state_indices,
            a_log=a_log if self.in_kernel_decay else None,
            dt_bias=dt_bias if self.in_kernel_decay else None,
            output_final_state=True,
            use_qk_l2norm_in_kernel=True,
            use_beta_sigmoid_in_kernel=True,
            safe_gate=self.in_kernel_decay,
        )
        if saved_slots is not None:
            ssm_state.index_copy_(0, valid_slots, saved_slots)
        output.copy_(fwd[0])
        built = set(cudnn_gdp.fprop_cache) - known
        if len(built) == 1:
            self._graph, self._tensors = cudnn_gdp.fprop_cache[built.pop()]
        else:
            matched = None
            for graph, tensors in cudnn_gdp.fprop_cache.values():
                if (
                    tuple(tensors["q"].get_dim()) == tuple(q.shape)
                    and tuple(tensors["k"].get_dim()) == tuple(k.shape)
                    and tuple(tensors["O"].get_dim()) == tuple(output.shape)
                    and (self.in_kernel_decay == ("a_log" in tensors))
                ):
                    matched = (graph, tensors)
                    break
            if matched is None:
                matched = next(reversed(cudnn_gdp.fprop_cache.values()))
            self._graph, self._tensors = matched
        self._handle = get_handle(q.device)
        ws_bytes = max(int(self._graph.get_workspace_size()), 1)
        if workspace_box is not None:
            existing = workspace_box[0]
            if existing is None or existing.numel() < ws_bytes:
                existing = torch.empty(ws_bytes, dtype=torch.uint8, device=q.device)
                workspace_box[0] = existing
            self._workspace = existing[:ws_bytes]
        else:
            self._workspace = torch.empty(ws_bytes, dtype=torch.uint8, device=q.device)
        self._variant_pack = {
            self._tensors["q"]: q,
            self._tensors["k"]: k,
            self._tensors["v"]: v,
            self._tensors["g"]: decay_in,
            self._tensors["beta"]: beta_logits,
            self._tensors["cu"]: cu_seqlens,
            self._tensors["O"]: output,
            self._tensors["state0"]: ssm_state,
            self._tensors["state_indices"]: state_indices,
            self._tensors["fs"]: ssm_state,
        }
        if self.in_kernel_decay:
            self._variant_pack[self._tensors["a_log"]] = a_log
            self._variant_pack[self._tensors["dt_bias"]] = dt_bias

    def __call__(self) -> None:
        import cudnn

        if self.bounded_decay is not None:
            self.bounded_decay()
        cudnn.set_stream(self._handle, torch.cuda.current_stream().cuda_stream)
        self._graph.execute(self._variant_pack, self._workspace, handle=self._handle)


class Sm103GdpDecodeMtp:
    """Prepared SM103 GDP decode / MTP verification kernel over an FP32 state pool.

    Routes Nano (``lower_bound=None``) to FlashInfer's native ``sm_103a``
    ``cake_gated_delta_product_mtp`` kernel and Flash (``lower_bound=-20.0``) to the
    fused Triton SM103 kernel with exact log-decay clamping. Both paths are zero-alloc
    and CUDA-graph capturable, and preserve inactive rows (``initial_state_indices < 0``).
    """

    def __init__(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        state_pool: torch.Tensor,
        initial_state_indices: torch.Tensor,
        a_log: torch.Tensor,
        a: torch.Tensor,
        dt_bias: torch.Tensor,
        b: torch.Tensor,
        output: torch.Tensor,
        *,
        lower_bound: float | None = None,
        output_state_indices: torch.Tensor | None = None,
        ssm_state_indices: torch.Tensor | None = None,
        disable_state_update: bool = False,
        use_qk_l2norm: bool = True,
        scale: float | None = None,
        v_tile: int | None = None,
    ) -> None:
        if q.ndim != 4 or k.ndim != 5 or v.ndim != 5:
            raise ValueError(
                "Expected q [B, T, H_QK, K], k [B, T, U, H_QK, K], v [B, T, U, H_V, V]"
            )
        batch, t_steps, h_qk, k_dim = q.shape
        if v_tile is None:
            v_tile = 4 if t_steps == 1 else 8
        _, _, num_householder, h_v, v_dim = v.shape
        if k_dim != 128 or v_dim != 64:
            raise ValueError(f"Expected K=128, V=64, got K={k_dim}, V={v_dim}")
        if state_pool.ndim != 4 or state_pool.dtype != torch.float32 or state_pool.shape[1:] != (h_v, v_dim, k_dim):
            raise ValueError(f"Expected float32 state_pool [pool, {h_v}, {v_dim}, {k_dim}]")
        if output.shape != (batch, t_steps, h_v, v_dim):
            raise ValueError(f"Expected output shape {(batch, t_steps, h_v, v_dim)}, got {tuple(output.shape)}")

        self.q = q
        self.k = k
        self.v = v
        self.state_pool = state_pool
        self.initial_state_indices = initial_state_indices
        self.output_state_indices = (
            initial_state_indices if output_state_indices is None else output_state_indices
        )
        self.ssm_state_indices = ssm_state_indices
        self.a_log = a_log.float().contiguous() if a_log.dtype != torch.float32 else a_log
        self.a = a
        self.dt_bias = dt_bias
        self.b = b
        self.output = output
        self.disable_state_update = disable_state_update
        self.use_qk_l2norm = use_qk_l2norm
        self.scale = (1.0 / math.sqrt(k_dim)) if scale is None else float(scale)
        self.lower_bound = lower_bound

        self.use_cake = lower_bound is None
        if self.use_cake:
            from flashinfer.cake_gdp import cake_gated_delta_product_mtp, is_cake_gdp_supported

            if not is_cake_gdp_supported(q.device):
                self.use_cake = False
            else:
                self._cake_fn = cake_gated_delta_product_mtp

        if not self.use_cake:
            scatter = ssm_state_indices is not None
            dummy_ssm = initial_state_indices
            self.grid = (batch, h_v, triton.cdiv(v_dim, v_tile))
            self.num_warps = 4
            self.options = {
                "T_STEPS": t_steps,
                "NUM_HOUSEHOLDER": num_householder,
                "H_QK": h_qk,
                "H_V": h_v,
                "K_DIM": k_dim,
                "V_DIM": v_dim,
                "V_TILE": v_tile,
                "HAS_LOWER_BOUND": lower_bound is not None,
                "USE_QK_L2NORM": use_qk_l2norm,
                "DISABLE_STATE_UPDATE": disable_state_update,
                "SCATTER_PER_TOKEN": scatter,
            }
            self._args = (
                q,
                k,
                v,
                state_pool,
                initial_state_indices,
                self.output_state_indices,
                ssm_state_indices if scatter else dummy_ssm,
                self.a_log,
                a,
                dt_bias,
                b,
                output,
                q.stride(0),
                q.stride(1),
                q.stride(2),
                k.stride(0),
                k.stride(1),
                k.stride(2),
                k.stride(3),
                v.stride(0),
                v.stride(1),
                v.stride(2),
                v.stride(3),
                a.stride(0),
                a.stride(1),
                b.stride(0),
                b.stride(1),
                b.stride(2),
                output.stride(0),
                output.stride(1),
                output.stride(2),
                ssm_state_indices.stride(0) if scatter else 0,
                state_pool.stride(0),
                state_pool.stride(1),
                self.scale,
                0.0 if lower_bound is None else float(lower_bound),
            )
            valid_slots = (
                ssm_state_indices[ssm_state_indices >= 0].unique().long()
                if scatter
                else self.output_state_indices[self.output_state_indices >= 0].unique().long()
            )
            saved_ssm = (
                state_pool.index_select(0, valid_slots).clone()
                if (not disable_state_update and valid_slots.numel() > 0)
                else None
            )
            self.compiled = warmup_triton(
                _gdp_decode_mtp_kernel,
                self._args,
                self.grid,
                num_warps=self.num_warps,
                **self.options,
            )
            if saved_ssm is not None:
                state_pool.index_copy_(0, valid_slots, saved_ssm)

    def __call__(self) -> None:
        if self.use_cake:
            self._cake_fn(
                self.q,
                self.k,
                self.v,
                self.state_pool,
                self.initial_state_indices,
                self.a_log,
                self.a,
                self.dt_bias,
                self.b,
                scale=self.scale,
                output=self.output,
                ssm_state_indices=self.ssm_state_indices,
                disable_state_update=self.disable_state_update,
                use_qk_l2norm=self.use_qk_l2norm,
                output_state_indices=self.output_state_indices,
            )
        else:
            launch_triton(
                _gdp_decode_mtp_kernel,
                self.compiled,
                self._args,
                self.grid,
                num_warps=self.num_warps,
                **self.options,
            )
