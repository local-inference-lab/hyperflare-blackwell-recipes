# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Wide residual stream operations and tanh-clamped squared-ReLU activation for SM103.

NemoChonk (Mistral 5) maintains ``num_residuals`` parallel residual streams of width
``hidden_size`` packed as ``[rows, num_residuals * hidden_size]``. Each sublayer reads
a learned sigmoid-weighted combination of the streams, applies RMSNorm, and optionally
quantizes the normalized activations to dynamic MXFP8 (E4M3 with upward-rounded UE8M0
32-element block scales in Blackwell 128x4 swizzled MMA layout). After a sublayer
computes its update, each stream retains ``1 - max_forget * sigmoid(-retention_logit)``
of its prior state and adds ``2 * sigmoid(write_logit) * update``.

On CUDA BF16 tensors with ``num_streams == 3`` and ``hidden_size <= 8192`` (divisible
by 32), both ``PreparedWideResidualStep`` and ``PreparedClampedReLU2`` execute
single-pass 128-bit vectorized CUDA C++ kernels launched with Hopper/Blackwell
programmatic dependent launch (PDL). Other configurations fall back to Triton kernels.

``PreparedWideResidualStep`` supports two optional fusion modes:
- ``init_from_embeddings`` writes token embeddings into every stream of ``new_streams``
  and computes the entry read(s) in one launch.
- ``ln1_weight`` (with optional ``ln1_bias``, ``ln1_out``, ``ln1_q_out``, and
  ``ln1_scale_out``) fuses LayerNorm (and optional MXFP8 quantization) directly onto
  the register-resident RMSNorm output of read 1 for sparse-MQA indexer Q input norms.
"""

from __future__ import annotations

from functools import lru_cache
import hashlib
import os
from pathlib import Path

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from ignition.preparation.triton import launch_triton, warmup_triton


_WIDE_RESIDUAL_CUDA_SRC = r"""
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>

namespace {

constexpr uint32_t FLAG_WRITE      = 1u << 0;
constexpr uint32_t FLAG_EXTRA_UPD  = 1u << 1;
constexpr uint32_t FLAG_READ1      = 1u << 2;
constexpr uint32_t FLAG_STORE1     = 1u << 3;
constexpr uint32_t FLAG_QUANT1     = 1u << 4;
constexpr uint32_t FLAG_READ2      = 1u << 5;
constexpr uint32_t FLAG_STORE2     = 1u << 6;
constexpr uint32_t FLAG_QUANT2     = 1u << 7;
constexpr uint32_t FLAG_HAS_LN1    = 1u << 8;
constexpr uint32_t FLAG_STORE_LN1  = 1u << 9;
constexpr uint32_t FLAG_QUANT_LN1  = 1u << 10;
constexpr uint32_t FLAG_LN1_BIAS   = 1u << 11;

__device__ __forceinline__ float fast_sigmoid(float x) {
    return 1.0f / (1.0f + __expf(-x));
}

__device__ __forceinline__ float fast_tanh(float x) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
    float y;
    asm("tanh.approx.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
#else
    return tanhf(x);
#endif
}

__device__ __forceinline__ float bf16_round(float x) {
    return __bfloat162float(__float2bfloat16(x));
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

__device__ __forceinline__ void load_bf16x8(const __nv_bfloat16* ptr, float (&out)[8]) {
    uint4 v = *reinterpret_cast<const uint4*>(ptr);
    const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&v);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 f = __bfloat1622float2(p[i]);
        out[2 * i + 0] = f.x;
        out[2 * i + 1] = f.y;
    }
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

__device__ __forceinline__ uint4 pack_bf16x8_and_sq(const float (&in)[8], float& sq_acc) {
    uint4 v;
    __nv_bfloat162* p = reinterpret_cast<__nv_bfloat162*>(&v);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        __nv_bfloat162 b2 = __floats2bfloat162_rn(in[2 * i + 0], in[2 * i + 1]);
        p[i] = b2;
        float2 f = __bfloat1622float2(b2);
        sq_acc = fmaf(f.x, f.x, sq_acc);
        sq_acc = fmaf(f.y, f.y, sq_acc);
    }
    return v;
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

struct alignas(32) bf16x16_t {
    uint64_t a, b, c, d;
};

__device__ __forceinline__ bf16x16_t ldg256_ev(const void* ptr) {
    bf16x16_t v;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
    asm volatile(
        "ld.global.nc.L1::evict_first.L2::evict_first.L2::256B.v4.b64 {%0,%1,%2,%3}, [%4];"
        : "=l"(v.a), "=l"(v.b), "=l"(v.c), "=l"(v.d)
        : "l"(ptr)
    );
#else
    const uint4* q = reinterpret_cast<const uint4*>(ptr);
    uint4 lo = __ldg(q);
    uint4 hi = __ldg(q + 1);
    uint4* dst = reinterpret_cast<uint4*>(&v);
    dst[0] = lo;
    dst[1] = hi;
#endif
    return v;
}

__device__ __forceinline__ bf16x16_t ldg256_cached(const void* ptr) {
    bf16x16_t v;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
    asm volatile(
        "ld.global.nc.L2::256B.v4.b64 {%0,%1,%2,%3}, [%4];"
        : "=l"(v.a), "=l"(v.b), "=l"(v.c), "=l"(v.d)
        : "l"(ptr)
    );
#else
    const uint4* q = reinterpret_cast<const uint4*>(ptr);
    uint4 lo = __ldg(q);
    uint4 hi = __ldg(q + 1);
    uint4* dst = reinterpret_cast<uint4*>(&v);
    dst[0] = lo;
    dst[1] = hi;
#endif
    return v;
}

__device__ __forceinline__ void stg256_cs(void* ptr, const bf16x16_t& v) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
    asm volatile(
        "st.global.cs.v4.u64 [%0], {%1,%2,%3,%4};"
        :: "l"(ptr), "l"(v.a), "l"(v.b), "l"(v.c), "l"(v.d)
    );
#else
    const uint4* src = reinterpret_cast<const uint4*>(&v);
    uint4* dst = reinterpret_cast<uint4*>(ptr);
    dst[0] = src[0];
    dst[1] = src[1];
#endif
}

__device__ __forceinline__ void unpack_bf16x16(const bf16x16_t& v, float (&out)[16]) {
    const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&v);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        float2 f = __bfloat1622float2(p[i]);
        out[2 * i + 0] = f.x;
        out[2 * i + 1] = f.y;
    }
}

__device__ __forceinline__ bf16x16_t pack_bf16x16(const float (&in)[16]) {
    bf16x16_t v;
    __nv_bfloat162* p = reinterpret_cast<__nv_bfloat162*>(&v);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        p[i] = __floats2bfloat162_rn(in[2 * i + 0], in[2 * i + 1]);
    }
    return v;
}

__device__ __forceinline__ bf16x16_t pack_bf16x16_and_sq(const float (&in)[16], float& sq_acc) {
    bf16x16_t v;
    __nv_bfloat162* p = reinterpret_cast<__nv_bfloat162*>(&v);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        __nv_bfloat162 b2 = __floats2bfloat162_rn(in[2 * i + 0], in[2 * i + 1]);
        p[i] = b2;
        float2 f = __bfloat1622float2(b2);
        sq_acc = fmaf(f.x, f.x, sq_acc);
        sq_acc = fmaf(f.y, f.y, sq_acc);
    }
    return v;
}

__device__ __forceinline__ int64_t mxfp8_sf_offset(int64_t row, int64_t group, int64_t scale_cols) {
    return (group & 3)
        + (group >> 2) * 512
        + (row & 31) * 16
        + ((row & 127) >> 5) * 4
        + (row >> 7) * 128 * scale_cols;
}

__device__ __forceinline__ void quantize_mxfp8_vec8(
    const float (&y)[8],
    uint8_t* __restrict__ q_ptr,
    uint8_t* __restrict__ scale_ptr,
    int64_t row,
    int col0,
    int hidden_size,
    int scale_cols
) {
    float amax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        amax = fmaxf(amax, fabsf(y[i]));
    }
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));

    int bits = __float_as_int(amax * (1.0f / 448.0f));
    int exponent = (bits >> 23) & 0xFF;
    int mantissa = bits & 0x7FFFFF;
    int round_up = (mantissa != 0) && ((exponent != 0) || (mantissa > 0x400000));
    int e8m0 = min(exponent + round_up, 254);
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
    *reinterpret_cast<uint2*>(q_ptr + row * static_cast<int64_t>(hidden_size) + col0) = packed;

    if ((threadIdx.x & 3) == 0) {
        int64_t group = col0 >> 5;
        scale_ptr[mxfp8_sf_offset(row, group, static_cast<int64_t>(scale_cols))] = static_cast<uint8_t>(e8m0);
    }
}

__device__ __forceinline__ float block_reduce_sum_1sync(float val, float* smem_red, int num_warps) {
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    val += __shfl_xor_sync(0xffffffffu, val, 16);
    val += __shfl_xor_sync(0xffffffffu, val, 8);
    val += __shfl_xor_sync(0xffffffffu, val, 4);
    val += __shfl_xor_sync(0xffffffffu, val, 2);
    val += __shfl_xor_sync(0xffffffffu, val, 1);
    if (lane == 0) {
        smem_red[warp] = val;
    }
    __syncthreads();
    float acc = 0.0f;
    for (int w = 0; w < num_warps; ++w) {
        acc += smem_red[w];
    }
    return acc;
}

__device__ __forceinline__ void block_reduce_sum2_1sync(
    float val1, float val2, float* smem_red, int num_warps, float& out1, float& out2
) {
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    val1 += __shfl_xor_sync(0xffffffffu, val1, 16);
    val1 += __shfl_xor_sync(0xffffffffu, val1, 8);
    val1 += __shfl_xor_sync(0xffffffffu, val1, 4);
    val1 += __shfl_xor_sync(0xffffffffu, val1, 2);
    val1 += __shfl_xor_sync(0xffffffffu, val1, 1);
    val2 += __shfl_xor_sync(0xffffffffu, val2, 16);
    val2 += __shfl_xor_sync(0xffffffffu, val2, 8);
    val2 += __shfl_xor_sync(0xffffffffu, val2, 4);
    val2 += __shfl_xor_sync(0xffffffffu, val2, 2);
    val2 += __shfl_xor_sync(0xffffffffu, val2, 1);
    if (lane == 0) {
        smem_red[warp] = val1;
        smem_red[32 + warp] = val2;
    }
    __syncthreads();
    float a1 = 0.0f;
    float a2 = 0.0f;
    for (int w = 0; w < num_warps; ++w) {
        a1 += smem_red[w];
        a2 += smem_red[32 + w];
    }
    out1 = a1;
    out2 = a2;
}

template <int THREADS, int VECS>
__global__ void __launch_bounds__(THREADS)
wide_residual_step3_wr_r1_fast_kernel(
    const __nv_bfloat16* __restrict__ streams,
    __nv_bfloat16* __restrict__ new_streams,
    const __nv_bfloat16* __restrict__ update,
    const __nv_bfloat16* __restrict__ write_logit,
    const __nv_bfloat16* __restrict__ retention_logit,
    const __nv_bfloat16* __restrict__ read_logit1,
    const __nv_bfloat16* __restrict__ weight1,
    __nv_bfloat16* __restrict__ out1,
    int64_t streams_row_stride,
    int64_t new_streams_row_stride,
    int64_t update_row_stride,
    int64_t out1_row_stride,
    int hidden_size,
    float eps1,
    float max_forget
) {
    const int64_t row = static_cast<int64_t>(blockIdx.x);
    const int tid = threadIdx.x;
    constexpr int NUM_WARPS = THREADS / 32;

    float ws[3], ret[3], f1[3];
    #pragma unroll
    for (int s = 0; s < 3; ++s) {
        ws[s] = fast_sigmoid(__bfloat162float(__ldg(write_logit + s))) * 2.0f;
        ret[s] = fmaf(fast_sigmoid(-__bfloat162float(__ldg(retention_logit + s))), -max_forget, 1.0f);
        f1[s] = bf16_round(fast_sigmoid(__bfloat162float(__ldg(read_logit1 + s))));
    }

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    cudaGridDependencySynchronize();
#endif

    const __nv_bfloat16* row_ptr = streams + row * streams_row_stride;
    __nv_bfloat16* new_row_ptr = new_streams + row * new_streams_row_stride;
    const __nv_bfloat16* upd_ptr = update + row * update_row_stride;

    float mix1[VECS][8];
    float sq1 = 0.0f;
    #pragma unroll
    for (int v = 0; v < VECS; ++v) {
        int col0 = (tid + v * THREADS) << 3;
        if (col0 < hidden_size) {
            float upd[8];
            load_bf16x8(upd_ptr + col0, upd);
            #pragma unroll
            for (int i = 0; i < 8; ++i) mix1[v][i] = 0.0f;
            #pragma unroll
            for (int s = 0; s < 3; ++s) {
                float x[8];
                load_bf16x8(row_ptr + static_cast<int64_t>(s) * hidden_size + col0, x);
                uint4 packed;
                __nv_bfloat162* p = reinterpret_cast<__nv_bfloat162*>(&packed);
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    __nv_bfloat162 b2 = __floats2bfloat162_rn(
                        fmaf(upd[2 * i + 0], ws[s], x[2 * i + 0] * ret[s]),
                        fmaf(upd[2 * i + 1], ws[s], x[2 * i + 1] * ret[s])
                    );
                    p[i] = b2;
                    float2 r2 = __bfloat1622float2(b2);
                    mix1[v][2 * i + 0] = fmaf(f1[s], r2.x, mix1[v][2 * i + 0]);
                    mix1[v][2 * i + 1] = fmaf(f1[s], r2.y, mix1[v][2 * i + 1]);
                }
                *reinterpret_cast<uint4*>(new_row_ptr + static_cast<int64_t>(s) * hidden_size + col0) = packed;
            }
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                float m = bf16_round(mix1[v][i]);
                mix1[v][i] = m;
                sq1 = fmaf(m, m, sq1);
            }
        }
    }

    __shared__ float s_red[NUM_WARPS];
    int lane = tid & 31;
    int warp = tid >> 5;
    sq1 += __shfl_xor_sync(0xffffffffu, sq1, 16);
    sq1 += __shfl_xor_sync(0xffffffffu, sq1, 8);
    sq1 += __shfl_xor_sync(0xffffffffu, sq1, 4);
    sq1 += __shfl_xor_sync(0xffffffffu, sq1, 2);
    sq1 += __shfl_xor_sync(0xffffffffu, sq1, 1);
    if (lane == 0) s_red[warp] = sq1;
    __syncthreads();

    float total_sq = 0.0f;
    #pragma unroll
    for (int w = 0; w < NUM_WARPS; ++w) total_sq += s_red[w];
    float inv_rms = rsqrtf(total_sq / static_cast<float>(hidden_size) + eps1);

    __nv_bfloat16* out_ptr = out1 + row * out1_row_stride;
    #pragma unroll
    for (int v = 0; v < VECS; ++v) {
        int col0 = (tid + v * THREADS) << 3;
        if (col0 < hidden_size) {
            float wreg[8], y[8];
            load_bf16x8(weight1 + col0, wreg);
            #pragma unroll
            for (int i = 0; i < 8; ++i) y[i] = mix1[v][i] * inv_rms * wreg[i];
            store_bf16x8(out_ptr + col0, y);
        }
    }

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    cudaTriggerProgrammaticLaunchCompletion();
#endif
}

template <int THREADS, int VECS, bool HAS_READ2>
__global__ void __launch_bounds__(THREADS)
wide_residual_step3_post_r12_fast_kernel(
    const __nv_bfloat16* __restrict__ streams,
    __nv_bfloat16* __restrict__ new_streams,
    const __nv_bfloat16* __restrict__ update,
    const __nv_bfloat16* __restrict__ extra_update,
    const __nv_bfloat16* __restrict__ write_logit,
    const __nv_bfloat16* __restrict__ retention_logit,
    const __nv_bfloat16* __restrict__ read_logit1,
    const __nv_bfloat16* __restrict__ weight1,
    __nv_bfloat16* __restrict__ out1,
    const __nv_bfloat16* __restrict__ read_logit2,
    const __nv_bfloat16* __restrict__ weight2,
    __nv_bfloat16* __restrict__ out2,
    int64_t streams_row_stride,
    int64_t new_streams_row_stride,
    int64_t update_row_stride,
    int64_t extra_update_row_stride,
    int64_t out1_row_stride,
    int64_t out2_row_stride,
    int hidden_size,
    float eps1,
    float eps2,
    float max_forget
) {
    const int64_t row = static_cast<int64_t>(blockIdx.x);
    const int tid = threadIdx.x;
    constexpr int NUM_WARPS = THREADS / 32;

    float ws[3], ret[3], f1[3], f2[3];
    #pragma unroll
    for (int s = 0; s < 3; ++s) {
        ws[s] = fast_sigmoid(__bfloat162float(__ldg(write_logit + s))) * 2.0f;
        ret[s] = fmaf(fast_sigmoid(-__bfloat162float(__ldg(retention_logit + s))), -max_forget, 1.0f);
        f1[s] = bf16_round(fast_sigmoid(__bfloat162float(__ldg(read_logit1 + s))));
        if constexpr (HAS_READ2) {
            f2[s] = bf16_round(fast_sigmoid(__bfloat162float(__ldg(read_logit2 + s))));
        }
    }

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    cudaGridDependencySynchronize();
#endif

    const __nv_bfloat16* row_ptr = streams + row * streams_row_stride;
    __nv_bfloat16* new_row_ptr = new_streams + row * new_streams_row_stride;
    const __nv_bfloat16* upd_ptr = update + row * update_row_stride;
    const __nv_bfloat16* ext_ptr = extra_update + row * extra_update_row_stride;

    float mix1[VECS][8];
    float mix2[HAS_READ2 ? VECS : 1][8];
    float sq1 = 0.0f;
    float sq2 = 0.0f;
    #pragma unroll
    for (int v = 0; v < VECS; ++v) {
        int col0 = (tid + v * THREADS) << 3;
        if (col0 < hidden_size) {
            float upd[8], ext[8];
            load_bf16x8(upd_ptr + col0, upd);
            load_bf16x8(ext_ptr + col0, ext);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                upd[i] += ext[i];
                mix1[v][i] = 0.0f;
                if constexpr (HAS_READ2) mix2[v][i] = 0.0f;
            }
            #pragma unroll
            for (int s = 0; s < 3; ++s) {
                float x[8];
                load_bf16x8(row_ptr + static_cast<int64_t>(s) * hidden_size + col0, x);
                uint4 packed;
                __nv_bfloat162* p = reinterpret_cast<__nv_bfloat162*>(&packed);
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    __nv_bfloat162 b2 = __floats2bfloat162_rn(
                        fmaf(upd[2 * i + 0], ws[s], x[2 * i + 0] * ret[s]),
                        fmaf(upd[2 * i + 1], ws[s], x[2 * i + 1] * ret[s])
                    );
                    p[i] = b2;
                    float2 r2 = __bfloat1622float2(b2);
                    mix1[v][2 * i + 0] = fmaf(f1[s], r2.x, mix1[v][2 * i + 0]);
                    mix1[v][2 * i + 1] = fmaf(f1[s], r2.y, mix1[v][2 * i + 1]);
                    if constexpr (HAS_READ2) {
                        mix2[v][2 * i + 0] = fmaf(f2[s], r2.x, mix2[v][2 * i + 0]);
                        mix2[v][2 * i + 1] = fmaf(f2[s], r2.y, mix2[v][2 * i + 1]);
                    }
                }
                *reinterpret_cast<uint4*>(new_row_ptr + static_cast<int64_t>(s) * hidden_size + col0) = packed;
            }
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                float m1 = bf16_round(mix1[v][i]);
                mix1[v][i] = m1;
                sq1 = fmaf(m1, m1, sq1);
                if constexpr (HAS_READ2) {
                    float m2 = bf16_round(mix2[v][i]);
                    mix2[v][i] = m2;
                    sq2 = fmaf(m2, m2, sq2);
                }
            }
        }
    }

    __shared__ float s_red[HAS_READ2 ? 2 * NUM_WARPS : NUM_WARPS];
    int lane = tid & 31;
    int warp = tid >> 5;
    sq1 += __shfl_xor_sync(0xffffffffu, sq1, 16);
    sq1 += __shfl_xor_sync(0xffffffffu, sq1, 8);
    sq1 += __shfl_xor_sync(0xffffffffu, sq1, 4);
    sq1 += __shfl_xor_sync(0xffffffffu, sq1, 2);
    sq1 += __shfl_xor_sync(0xffffffffu, sq1, 1);
    if constexpr (HAS_READ2) {
        sq2 += __shfl_xor_sync(0xffffffffu, sq2, 16);
        sq2 += __shfl_xor_sync(0xffffffffu, sq2, 8);
        sq2 += __shfl_xor_sync(0xffffffffu, sq2, 4);
        sq2 += __shfl_xor_sync(0xffffffffu, sq2, 2);
        sq2 += __shfl_xor_sync(0xffffffffu, sq2, 1);
    }
    if (lane == 0) {
        s_red[warp] = sq1;
        if constexpr (HAS_READ2) s_red[NUM_WARPS + warp] = sq2;
    }
    __syncthreads();

    float total_sq1 = 0.0f;
    float total_sq2 = 0.0f;
    #pragma unroll
    for (int w = 0; w < NUM_WARPS; ++w) {
        total_sq1 += s_red[w];
        if constexpr (HAS_READ2) total_sq2 += s_red[NUM_WARPS + w];
    }
    const float inv_h = 1.0f / static_cast<float>(hidden_size);
    float inv_rms1 = rsqrtf(total_sq1 * inv_h + eps1);
    float inv_rms2 = HAS_READ2 ? rsqrtf(total_sq2 * inv_h + eps2) : 0.0f;

    __nv_bfloat16* out1_ptr = out1 + row * out1_row_stride;
    __nv_bfloat16* out2_ptr = HAS_READ2 ? (out2 + row * out2_row_stride) : nullptr;
    #pragma unroll
    for (int v = 0; v < VECS; ++v) {
        int col0 = (tid + v * THREADS) << 3;
        if (col0 < hidden_size) {
            float w1_reg[8], y1[8];
            load_bf16x8(weight1 + col0, w1_reg);
            #pragma unroll
            for (int i = 0; i < 8; ++i) y1[i] = mix1[v][i] * inv_rms1 * w1_reg[i];
            store_bf16x8(out1_ptr + col0, y1);
            if constexpr (HAS_READ2) {
                float w2_reg[8], y2[8];
                load_bf16x8(weight2 + col0, w2_reg);
                #pragma unroll
                for (int i = 0; i < 8; ++i) y2[i] = mix2[v][i] * inv_rms2 * w2_reg[i];
                store_bf16x8(out2_ptr + col0, y2);
            }
        }
    }

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    cudaTriggerProgrammaticLaunchCompletion();
#endif
}

// 256-bit vectorized (16 BF16 elements per thread, VECS=1) fast kernels for H in {3072, 5632}.
// Avoids register spills while saturating Blackwell LDG.256 / STG.256 HBM3e bandwidth.
template <int THREADS>
__global__ void __launch_bounds__(THREADS, (THREADS <= 192) ? 4 : 2)
wide_residual_step3_wr_r1_fast_256_kernel(
    const __nv_bfloat16* __restrict__ streams,
    __nv_bfloat16* __restrict__ new_streams,
    const __nv_bfloat16* __restrict__ update,
    const __nv_bfloat16* __restrict__ write_logit,
    const __nv_bfloat16* __restrict__ retention_logit,
    const __nv_bfloat16* __restrict__ read_logit1,
    const __nv_bfloat16* __restrict__ weight1,
    __nv_bfloat16* __restrict__ out1,
    int64_t streams_row_stride,
    int64_t new_streams_row_stride,
    int64_t update_row_stride,
    int64_t out1_row_stride,
    int hidden_size,
    float eps1,
    float max_forget
) {
    const int64_t row = static_cast<int64_t>(blockIdx.x);
    const int tid = threadIdx.x;
    const int col0 = tid << 4;
    constexpr int NUM_WARPS = THREADS / 32;

    float ws[3], ret[3], f1[3];
    #pragma unroll
    for (int s = 0; s < 3; ++s) {
        ws[s] = fast_sigmoid(__bfloat162float(__ldg(write_logit + s))) * 2.0f;
        ret[s] = fmaf(fast_sigmoid(-__bfloat162float(__ldg(retention_logit + s))), -max_forget, 1.0f);
        f1[s] = bf16_round(fast_sigmoid(__bfloat162float(__ldg(read_logit1 + s))));
    }

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    cudaGridDependencySynchronize();
#endif

    const __nv_bfloat16* row_ptr = streams + row * streams_row_stride;
    __nv_bfloat16* new_row_ptr = new_streams + row * new_streams_row_stride;
    const __nv_bfloat16* upd_ptr = update + row * update_row_stride;

    float upd[16];
    unpack_bf16x16(ldg256_ev(upd_ptr + col0), upd);
    float m1[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) m1[i] = 0.0f;

    #pragma unroll
    for (int s = 0; s < 3; ++s) {
        float x[16];
        unpack_bf16x16(ldg256_ev(row_ptr + static_cast<int64_t>(s) * hidden_size + col0), x);
        bf16x16_t packed;
        __nv_bfloat162* p = reinterpret_cast<__nv_bfloat162*>(&packed);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            __nv_bfloat162 b2 = __floats2bfloat162_rn(
                fmaf(upd[2 * i + 0], ws[s], x[2 * i + 0] * ret[s]),
                fmaf(upd[2 * i + 1], ws[s], x[2 * i + 1] * ret[s])
            );
            p[i] = b2;
            float2 r2 = __bfloat1622float2(b2);
            m1[2 * i + 0] = fmaf(f1[s], r2.x, m1[2 * i + 0]);
            m1[2 * i + 1] = fmaf(f1[s], r2.y, m1[2 * i + 1]);
        }
        stg256_cs(new_row_ptr + static_cast<int64_t>(s) * hidden_size + col0, packed);
    }

    float sq1 = 0.0f;
    bf16x16_t mix1_pk = pack_bf16x16_and_sq(m1, sq1);

    __shared__ float s_red[NUM_WARPS];
    int lane = tid & 31;
    int warp = tid >> 5;
    sq1 += __shfl_xor_sync(0xffffffffu, sq1, 16);
    sq1 += __shfl_xor_sync(0xffffffffu, sq1, 8);
    sq1 += __shfl_xor_sync(0xffffffffu, sq1, 4);
    sq1 += __shfl_xor_sync(0xffffffffu, sq1, 2);
    sq1 += __shfl_xor_sync(0xffffffffu, sq1, 1);
    if (lane == 0) s_red[warp] = sq1;
    __syncthreads();

    float total_sq = 0.0f;
    #pragma unroll
    for (int w = 0; w < NUM_WARPS; ++w) total_sq += s_red[w];
    float inv_rms = rsqrtf(total_sq / static_cast<float>(hidden_size) + eps1);

    float mix1[16], wreg[16], y[16];
    unpack_bf16x16(mix1_pk, mix1);
    unpack_bf16x16(ldg256_cached(weight1 + col0), wreg);
    #pragma unroll
    for (int i = 0; i < 16; ++i) y[i] = mix1[i] * inv_rms * wreg[i];
    stg256_cs(out1 + row * out1_row_stride + col0, pack_bf16x16(y));

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    cudaTriggerProgrammaticLaunchCompletion();
#endif
}

template <int THREADS, bool HAS_READ2, bool HAS_LN1>
__global__ void __launch_bounds__(THREADS, (THREADS <= 192) ? 4 : 2)
wide_residual_step3_post_fast_256_kernel(
    const __nv_bfloat16* __restrict__ streams,
    __nv_bfloat16* __restrict__ new_streams,
    const __nv_bfloat16* __restrict__ update,
    const __nv_bfloat16* __restrict__ extra_update,
    const __nv_bfloat16* __restrict__ write_logit,
    const __nv_bfloat16* __restrict__ retention_logit,
    const __nv_bfloat16* __restrict__ read_logit1,
    const __nv_bfloat16* __restrict__ weight1,
    __nv_bfloat16* __restrict__ out1,
    const __nv_bfloat16* __restrict__ read_logit2,
    const __nv_bfloat16* __restrict__ weight2,
    __nv_bfloat16* __restrict__ out2,
    const __nv_bfloat16* __restrict__ ln1_weight,
    const __nv_bfloat16* __restrict__ ln1_bias,
    __nv_bfloat16* __restrict__ ln1_out,
    int64_t streams_row_stride,
    int64_t new_streams_row_stride,
    int64_t update_row_stride,
    int64_t extra_update_row_stride,
    int64_t out1_row_stride,
    int64_t out2_row_stride,
    int64_t ln1_out_row_stride,
    int hidden_size,
    float eps1,
    float eps2,
    float ln1_eps,
    float max_forget
) {
    const int64_t row = static_cast<int64_t>(blockIdx.x);
    const int tid = threadIdx.x;
    const int col0 = tid << 4;
    constexpr int NUM_WARPS = THREADS / 32;

    float ws[3], ret[3], f1[3], f2[3];
    #pragma unroll
    for (int s = 0; s < 3; ++s) {
        ws[s] = fast_sigmoid(__bfloat162float(__ldg(write_logit + s))) * 2.0f;
        ret[s] = fmaf(fast_sigmoid(-__bfloat162float(__ldg(retention_logit + s))), -max_forget, 1.0f);
        f1[s] = bf16_round(fast_sigmoid(__bfloat162float(__ldg(read_logit1 + s))));
        if constexpr (HAS_READ2) {
            f2[s] = bf16_round(fast_sigmoid(__bfloat162float(__ldg(read_logit2 + s))));
        }
    }

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    cudaGridDependencySynchronize();
#endif

    const __nv_bfloat16* row_ptr = streams + row * streams_row_stride;
    __nv_bfloat16* new_row_ptr = new_streams + row * new_streams_row_stride;
    const __nv_bfloat16* upd_ptr = update + row * update_row_stride;

    float upd[16];
    unpack_bf16x16(ldg256_ev(upd_ptr + col0), upd);
    if (extra_update != nullptr) {
        float ext[16];
        unpack_bf16x16(ldg256_ev(extra_update + row * extra_update_row_stride + col0), ext);
        #pragma unroll
        for (int i = 0; i < 16; ++i) upd[i] += ext[i];
    }

    float m1[16];
    float m2[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        m1[i] = 0.0f;
        if constexpr (HAS_READ2) m2[i] = 0.0f;
    }

    #pragma unroll
    for (int s = 0; s < 3; ++s) {
        float x[16];
        unpack_bf16x16(ldg256_ev(row_ptr + static_cast<int64_t>(s) * hidden_size + col0), x);
        bf16x16_t packed;
        __nv_bfloat162* p = reinterpret_cast<__nv_bfloat162*>(&packed);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            __nv_bfloat162 b2 = __floats2bfloat162_rn(
                fmaf(upd[2 * i + 0], ws[s], x[2 * i + 0] * ret[s]),
                fmaf(upd[2 * i + 1], ws[s], x[2 * i + 1] * ret[s])
            );
            p[i] = b2;
            float2 r2 = __bfloat1622float2(b2);
            m1[2 * i + 0] = fmaf(f1[s], r2.x, m1[2 * i + 0]);
            m1[2 * i + 1] = fmaf(f1[s], r2.y, m1[2 * i + 1]);
            if constexpr (HAS_READ2) {
                m2[2 * i + 0] = fmaf(f2[s], r2.x, m2[2 * i + 0]);
                m2[2 * i + 1] = fmaf(f2[s], r2.y, m2[2 * i + 1]);
            }
        }
        stg256_cs(new_row_ptr + static_cast<int64_t>(s) * hidden_size + col0, packed);
    }

    float sq1 = 0.0f;
    float sq2 = 0.0f;
    bf16x16_t mix1_pk = pack_bf16x16_and_sq(m1, sq1);
    bf16x16_t mix2_pk;
    if constexpr (HAS_READ2) {
        mix2_pk = pack_bf16x16_and_sq(m2, sq2);
    }

    __shared__ float s_red[HAS_LN1 ? 4 * NUM_WARPS : (HAS_READ2 ? 2 * NUM_WARPS : NUM_WARPS)];
    const int lane = tid & 31;
    const int warp = tid >> 5;
    sq1 += __shfl_xor_sync(0xffffffffu, sq1, 16);
    sq1 += __shfl_xor_sync(0xffffffffu, sq1, 8);
    sq1 += __shfl_xor_sync(0xffffffffu, sq1, 4);
    sq1 += __shfl_xor_sync(0xffffffffu, sq1, 2);
    sq1 += __shfl_xor_sync(0xffffffffu, sq1, 1);
    if constexpr (HAS_READ2) {
        sq2 += __shfl_xor_sync(0xffffffffu, sq2, 16);
        sq2 += __shfl_xor_sync(0xffffffffu, sq2, 8);
        sq2 += __shfl_xor_sync(0xffffffffu, sq2, 4);
        sq2 += __shfl_xor_sync(0xffffffffu, sq2, 2);
        sq2 += __shfl_xor_sync(0xffffffffu, sq2, 1);
    }
    if (lane == 0) {
        s_red[warp] = sq1;
        if constexpr (HAS_READ2) s_red[NUM_WARPS + warp] = sq2;
    }
    __syncthreads();

    float total_sq1 = 0.0f;
    float total_sq2 = 0.0f;
    #pragma unroll
    for (int w = 0; w < NUM_WARPS; ++w) {
        total_sq1 += s_red[w];
        if constexpr (HAS_READ2) total_sq2 += s_red[NUM_WARPS + w];
    }
    const float inv_h = 1.0f / static_cast<float>(hidden_size);
    const float inv_rms1 = rsqrtf(total_sq1 * inv_h + eps1);

    // Emit out2 first so mix2_pk dies before ln1 reductions begin (eliminates register spills).
    if constexpr (HAS_READ2) {
        const float inv_rms2 = rsqrtf(total_sq2 * inv_h + eps2);
        float mix2[16], w2_reg[16], y2[16];
        unpack_bf16x16(mix2_pk, mix2);
        unpack_bf16x16(ldg256_cached(weight2 + col0), w2_reg);
        #pragma unroll
        for (int i = 0; i < 16; ++i) y2[i] = mix2[i] * inv_rms2 * w2_reg[i];
        stg256_cs(out2 + row * out2_row_stride + col0, pack_bf16x16(y2));
    }

    float mix1[16], w1_reg[16];
    unpack_bf16x16(mix1_pk, mix1);
    unpack_bf16x16(ldg256_cached(weight1 + col0), w1_reg);
    bf16x16_t n1_pk;
    __nv_bfloat162* p1 = reinterpret_cast<__nv_bfloat162*>(&n1_pk);
    float l_sum = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        __nv_bfloat162 b2 = __floats2bfloat162_rn(
            mix1[2 * i + 0] * inv_rms1 * w1_reg[2 * i + 0],
            mix1[2 * i + 1] * inv_rms1 * w1_reg[2 * i + 1]
        );
        p1[i] = b2;
        if constexpr (HAS_LN1) {
            float2 r2 = __bfloat1622float2(b2);
            l_sum += r2.x + r2.y;
        }
    }
    stg256_cs(out1 + row * out1_row_stride + col0, n1_pk);

    if constexpr (HAS_LN1) {
        l_sum += __shfl_xor_sync(0xffffffffu, l_sum, 16);
        l_sum += __shfl_xor_sync(0xffffffffu, l_sum, 8);
        l_sum += __shfl_xor_sync(0xffffffffu, l_sum, 4);
        l_sum += __shfl_xor_sync(0xffffffffu, l_sum, 2);
        l_sum += __shfl_xor_sync(0xffffffffu, l_sum, 1);
        if (lane == 0) s_red[2 * NUM_WARPS + warp] = l_sum;
        __syncthreads();
        float total_mean = 0.0f;
        #pragma unroll
        for (int w = 0; w < NUM_WARPS; ++w) total_mean += s_red[2 * NUM_WARPS + w];
        const float mean = total_mean * inv_h;

        float n1_f[16];
        unpack_bf16x16(n1_pk, n1_f);
        float l_var = 0.0f;
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            float c = n1_f[i] - mean;
            l_var = fmaf(c, c, l_var);
        }
        l_var += __shfl_xor_sync(0xffffffffu, l_var, 16);
        l_var += __shfl_xor_sync(0xffffffffu, l_var, 8);
        l_var += __shfl_xor_sync(0xffffffffu, l_var, 4);
        l_var += __shfl_xor_sync(0xffffffffu, l_var, 2);
        l_var += __shfl_xor_sync(0xffffffffu, l_var, 1);
        if (lane == 0) s_red[3 * NUM_WARPS + warp] = l_var;
        __syncthreads();
        float total_var = 0.0f;
        #pragma unroll
        for (int w = 0; w < NUM_WARPS; ++w) total_var += s_red[3 * NUM_WARPS + w];
        const float inv_std = rsqrtf(total_var * inv_h + ln1_eps);

        float lw[16], lb[16], ln_y[16];
        unpack_bf16x16(ldg256_cached(ln1_weight + col0), lw);
        if (ln1_bias != nullptr) {
            unpack_bf16x16(ldg256_cached(ln1_bias + col0), lb);
        } else {
            #pragma unroll
            for (int i = 0; i < 16; ++i) lb[i] = 0.0f;
        }
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            ln_y[i] = fmaf((n1_f[i] - mean) * inv_std, lw[i], lb[i]);
        }
        stg256_cs(ln1_out + row * ln1_out_row_stride + col0, pack_bf16x16(ln_y));
    }

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    cudaTriggerProgrammaticLaunchCompletion();
#endif
}

template <int VECS, bool HAS_READ2, bool HAS_LN1, bool INIT_EMB>
__global__ void wide_residual_step3_bf16_kernel(
    const __nv_bfloat16* __restrict__ streams,
    __nv_bfloat16* __restrict__ new_streams,
    const __nv_bfloat16* __restrict__ update,
    const __nv_bfloat16* __restrict__ extra_update,
    const __nv_bfloat16* __restrict__ init_emb,
    const __nv_bfloat16* __restrict__ write_logit,
    const __nv_bfloat16* __restrict__ retention_logit,
    const __nv_bfloat16* __restrict__ read_logit1,
    const __nv_bfloat16* __restrict__ weight1,
    __nv_bfloat16* __restrict__ out1,
    uint8_t* __restrict__ q1,
    uint8_t* __restrict__ scale1,
    const __nv_bfloat16* __restrict__ read_logit2,
    const __nv_bfloat16* __restrict__ weight2,
    __nv_bfloat16* __restrict__ out2,
    uint8_t* __restrict__ q2,
    uint8_t* __restrict__ scale2,
    const __nv_bfloat16* __restrict__ ln1_weight,
    const __nv_bfloat16* __restrict__ ln1_bias,
    __nv_bfloat16* __restrict__ ln1_out,
    uint8_t* __restrict__ ln1_q,
    uint8_t* __restrict__ ln1_scale,
    int64_t num_tokens,
    int64_t streams_row_stride,
    int64_t new_streams_row_stride,
    int64_t update_row_stride,
    int64_t extra_update_row_stride,
    int64_t emb_row_stride,
    int64_t out1_row_stride,
    int64_t out2_row_stride,
    int64_t ln1_out_row_stride,
    int hidden_size,
    int scale_cols,
    float eps1,
    float eps2,
    float ln1_eps,
    float max_forget,
    uint32_t flags
) {
    const int64_t row = static_cast<int64_t>(blockIdx.x);
    const int tid = threadIdx.x;
    const int bdim = blockDim.x;
    const int n_vecs = hidden_size >> 3;

    // Padding rows only zero-fill Blackwell 128x4 swizzled MXFP8 scale tiles.
    if (row >= num_tokens) {
        if ((tid & 3) == 0) {
            #pragma unroll
            for (int v = 0; v < VECS; ++v) {
                int vec_idx = tid + v * bdim;
                if (vec_idx < n_vecs) {
                    int64_t group = (vec_idx << 3) >> 5;
                    int64_t sf_offs = mxfp8_sf_offset(row, group, static_cast<int64_t>(scale_cols));
                    if (flags & FLAG_QUANT1) scale1[sf_offs] = 0;
                    if constexpr (HAS_READ2) {
                        if (flags & FLAG_QUANT2) scale2[sf_offs] = 0;
                    }
                    if constexpr (HAS_LN1) {
                        if (flags & FLAG_QUANT_LN1) ln1_scale[sf_offs] = 0;
                    }
                }
            }
        }
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
        cudaTriggerProgrammaticLaunchCompletion();
#endif
        return;
    }

    // Preload 3-stream scalar parameters into registers before PDL sync (0 barriers).
    float ws_reg[3], ret_reg[3], f1_reg[3], f2_reg[3];
    #pragma unroll
    for (int s = 0; s < 3; ++s) {
        if constexpr (!INIT_EMB) {
            if (flags & FLAG_WRITE) {
                ws_reg[s] = fast_sigmoid(__bfloat162float(__ldg(write_logit + s))) * 2.0f;
                ret_reg[s] = fmaf(fast_sigmoid(-__bfloat162float(__ldg(retention_logit + s))), -max_forget, 1.0f);
            }
        }
        if (flags & FLAG_READ1) {
            f1_reg[s] = bf16_round(fast_sigmoid(__bfloat162float(__ldg(read_logit1 + s))));
        }
        if constexpr (HAS_READ2) {
            f2_reg[s] = bf16_round(fast_sigmoid(__bfloat162float(__ldg(read_logit2 + s))));
        }
    }

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    cudaGridDependencySynchronize();
#endif

    // Pack rounded BF16 mix values into uint4 (4 regs per 8 elements) to keep register pressure low.
    uint4 mix1_pk[VECS];
    uint4 mix2_pk[HAS_READ2 ? VECS : 1];
    float sq1 = 0.0f;
    float sq2 = 0.0f;

    __nv_bfloat16* new_row_ptr = new_streams + row * new_streams_row_stride;
    const __nv_bfloat16* row_ptr = streams + row * streams_row_stride;

    #pragma unroll
    for (int v = 0; v < VECS; ++v) {
        const int vec_idx = tid + v * bdim;
        const int col0 = vec_idx << 3;
        if (vec_idx < n_vecs) {
            float m1[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
            float m2[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
            if constexpr (INIT_EMB) {
                uint4 emb_raw = *reinterpret_cast<const uint4*>(init_emb + row * emb_row_stride + col0);
                float emb[8];
                unpack_bf16x8(emb_raw, emb);
                #pragma unroll
                for (int s = 0; s < 3; ++s) {
                    *reinterpret_cast<uint4*>(new_row_ptr + static_cast<int64_t>(s) * hidden_size + col0) = emb_raw;
                    if (flags & FLAG_READ1) {
                        #pragma unroll
                        for (int i = 0; i < 8; ++i) m1[i] = fmaf(f1_reg[s], emb[i], m1[i]);
                    }
                    if constexpr (HAS_READ2) {
                        #pragma unroll
                        for (int i = 0; i < 8; ++i) m2[i] = fmaf(f2_reg[s], emb[i], m2[i]);
                    }
                }
            } else {
                float upd[8];
                if (flags & FLAG_WRITE) {
                    load_bf16x8(update + row * update_row_stride + col0, upd);
                    if (flags & FLAG_EXTRA_UPD) {
                        float ext[8];
                        load_bf16x8(extra_update + row * extra_update_row_stride + col0, ext);
                        #pragma unroll
                        for (int i = 0; i < 8; ++i) upd[i] += ext[i];
                    }
                }
                #pragma unroll
                for (int s = 0; s < 3; ++s) {
                    float x[8];
                    load_bf16x8(row_ptr + static_cast<int64_t>(s) * hidden_size + col0, x);
                    if (flags & FLAG_WRITE) {
                        uint4 packed;
                        __nv_bfloat162* p = reinterpret_cast<__nv_bfloat162*>(&packed);
                        #pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            __nv_bfloat162 b2 = __floats2bfloat162_rn(
                                fmaf(upd[2 * i + 0], ws_reg[s], x[2 * i + 0] * ret_reg[s]),
                                fmaf(upd[2 * i + 1], ws_reg[s], x[2 * i + 1] * ret_reg[s])
                            );
                            p[i] = b2;
                            float2 r2 = __bfloat1622float2(b2);
                            x[2 * i + 0] = r2.x;
                            x[2 * i + 1] = r2.y;
                        }
                        *reinterpret_cast<uint4*>(new_row_ptr + static_cast<int64_t>(s) * hidden_size + col0) = packed;
                    }
                    if (flags & FLAG_READ1) {
                        #pragma unroll
                        for (int i = 0; i < 8; ++i) m1[i] = fmaf(f1_reg[s], x[i], m1[i]);
                    }
                    if constexpr (HAS_READ2) {
                        #pragma unroll
                        for (int i = 0; i < 8; ++i) m2[i] = fmaf(f2_reg[s], x[i], m2[i]);
                    }
                }
            }
            if (flags & FLAG_READ1) {
                mix1_pk[v] = pack_bf16x8_and_sq(m1, sq1);
            }
            if constexpr (HAS_READ2) {
                mix2_pk[v] = pack_bf16x8_and_sq(m2, sq2);
            }
        }
    }

    __shared__ float s_red[64];
    const int num_warps = bdim >> 5;
    const float inv_h = 1.0f / static_cast<float>(hidden_size);

    float total_sq1 = 0.0f;
    float total_sq2 = 0.0f;
    if constexpr (HAS_READ2) {
        if (flags & FLAG_READ1) {
            block_reduce_sum2_1sync(sq1, sq2, s_red, num_warps, total_sq1, total_sq2);
        } else {
            total_sq2 = block_reduce_sum_1sync(sq2, s_red, num_warps);
        }
    } else if (flags & FLAG_READ1) {
        total_sq1 = block_reduce_sum_1sync(sq1, s_red, num_warps);
    }

    // Emit out2 before READ1+LN1 so mix2_pk dies before LN1 reductions begin.
    if constexpr (HAS_READ2) {
        float inv_rms2 = rsqrtf(total_sq2 * inv_h + eps2);
        #pragma unroll
        for (int v = 0; v < VECS; ++v) {
            const int vec_idx = tid + v * bdim;
            const int col0 = vec_idx << 3;
            if (vec_idx < n_vecs) {
                float m2[8], w2_reg[8];
                unpack_bf16x8(mix2_pk[v], m2);
                load_bf16x8(weight2 + col0, w2_reg);
                uint4 packed;
                __nv_bfloat162* p = reinterpret_cast<__nv_bfloat162*>(&packed);
                float n2[8];
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    __nv_bfloat162 b2 = __floats2bfloat162_rn(
                        m2[2 * i + 0] * inv_rms2 * w2_reg[2 * i + 0],
                        m2[2 * i + 1] * inv_rms2 * w2_reg[2 * i + 1]
                    );
                    p[i] = b2;
                    float2 r2 = __bfloat1622float2(b2);
                    n2[2 * i + 0] = r2.x;
                    n2[2 * i + 1] = r2.y;
                }
                if (flags & FLAG_STORE2) {
                    *reinterpret_cast<uint4*>(out2 + row * out2_row_stride + col0) = packed;
                }
                if (flags & FLAG_QUANT2) {
                    quantize_mxfp8_vec8(n2, q2, scale2, row, col0, hidden_size, scale_cols);
                }
            }
        }
    }

    if (flags & FLAG_READ1) {
        float inv_rms1 = rsqrtf(total_sq1 * inv_h + eps1);
        float l_sum = 0.0f;
        #pragma unroll
        for (int v = 0; v < VECS; ++v) {
            const int vec_idx = tid + v * bdim;
            const int col0 = vec_idx << 3;
            if (vec_idx < n_vecs) {
                float m1[8], w1_reg[8];
                unpack_bf16x8(mix1_pk[v], m1);
                load_bf16x8(weight1 + col0, w1_reg);
                uint4 packed;
                __nv_bfloat162* p = reinterpret_cast<__nv_bfloat162*>(&packed);
                float tmp_n1[8];
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    __nv_bfloat162 b2 = __floats2bfloat162_rn(
                        m1[2 * i + 0] * inv_rms1 * w1_reg[2 * i + 0],
                        m1[2 * i + 1] * inv_rms1 * w1_reg[2 * i + 1]
                    );
                    p[i] = b2;
                    float2 r2 = __bfloat1622float2(b2);
                    tmp_n1[2 * i + 0] = r2.x;
                    tmp_n1[2 * i + 1] = r2.y;
                }
                if (flags & FLAG_STORE1) {
                    *reinterpret_cast<uint4*>(out1 + row * out1_row_stride + col0) = packed;
                }
                if (flags & FLAG_QUANT1) {
                    quantize_mxfp8_vec8(tmp_n1, q1, scale1, row, col0, hidden_size, scale_cols);
                }
                if constexpr (HAS_LN1) {
                    // Reuse mix1_pk in-place instead of allocating a third live register array.
                    mix1_pk[v] = packed;
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) l_sum += tmp_n1[i];
                }
            }
        }

        if constexpr (HAS_LN1) {
            __shared__ float s_red_ln[64];
            float mean = block_reduce_sum_1sync(l_sum, s_red_ln, num_warps) * inv_h;
            float l_var = 0.0f;
            #pragma unroll
            for (int v = 0; v < VECS; ++v) {
                const int vec_idx = tid + v * bdim;
                if (vec_idx < n_vecs) {
                    float tmp[8];
                    unpack_bf16x8(mix1_pk[v], tmp);
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        float c = tmp[i] - mean;
                        l_var = fmaf(c, c, l_var);
                    }
                }
            }
            float inv_std = rsqrtf(block_reduce_sum_1sync(l_var, s_red_ln + 32, num_warps) * inv_h + ln1_eps);
            #pragma unroll
            for (int v = 0; v < VECS; ++v) {
                const int vec_idx = tid + v * bdim;
                const int col0 = vec_idx << 3;
                if (vec_idx < n_vecs) {
                    float tmp[8], lw[8], lb[8];
                    unpack_bf16x8(mix1_pk[v], tmp);
                    load_bf16x8(ln1_weight + col0, lw);
                    if (flags & FLAG_LN1_BIAS) {
                        load_bf16x8(ln1_bias + col0, lb);
                    } else {
                        #pragma unroll
                        for (int i = 0; i < 8; ++i) lb[i] = 0.0f;
                    }
                    uint4 packed;
                    __nv_bfloat162* p = reinterpret_cast<__nv_bfloat162*>(&packed);
                    float ln_y[8];
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        __nv_bfloat162 b2 = __floats2bfloat162_rn(
                            fmaf((tmp[2 * i + 0] - mean) * inv_std, lw[2 * i + 0], lb[2 * i + 0]),
                            fmaf((tmp[2 * i + 1] - mean) * inv_std, lw[2 * i + 1], lb[2 * i + 1])
                        );
                        p[i] = b2;
                        float2 r2 = __bfloat1622float2(b2);
                        ln_y[2 * i + 0] = r2.x;
                        ln_y[2 * i + 1] = r2.y;
                    }
                    if (flags & FLAG_STORE_LN1) {
                        *reinterpret_cast<uint4*>(ln1_out + row * ln1_out_row_stride + col0) = packed;
                    }
                    if (flags & FLAG_QUANT_LN1) {
                        quantize_mxfp8_vec8(ln_y, ln1_q, ln1_scale, row, col0, hidden_size, scale_cols);
                    }
                }
            }
        }
    }

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    cudaTriggerProgrammaticLaunchCompletion();
#endif
}

__global__ void clamped_relu2_bf16_kernel(
    const __nv_bfloat16* __restrict__ x,
    __nv_bfloat16* __restrict__ out,
    int64_t num_vec8,
    float clamp_scale,
    float inv_clamp_scale
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    cudaGridDependencySynchronize();
#endif
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < num_vec8) {
        float v[8];
        load_bf16x8(x + (idx << 3), v);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            float c = clamp_scale * fast_tanh(v[i] * inv_clamp_scale);
            float r = fmaxf(0.0f, c);
            v[i] = r * r;
        }
        store_bf16x8(out + (idx << 3), v);
    }
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    cudaTriggerProgrammaticLaunchCompletion();
#endif
}

__global__ void clamped_relu2_mxfp8_bf16_kernel(
    const __nv_bfloat16* __restrict__ x,
    uint8_t* __restrict__ q_out,
    uint8_t* __restrict__ scale_out,
    int64_t num_tokens,
    int width,
    int groups_per_row,
    int scale_cols,
    float clamp_scale,
    float inv_clamp_scale
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    cudaGridDependencySynchronize();
#endif
    const int64_t row = static_cast<int64_t>(blockIdx.y);
    const int group = static_cast<int>(blockIdx.x) * (blockDim.x >> 2) + (threadIdx.x >> 2);
    const int lane4 = threadIdx.x & 3;
    if (group < groups_per_row) {
        if (row >= num_tokens) {
            if (lane4 == 0) {
                scale_out[mxfp8_sf_offset(row, group, static_cast<int64_t>(scale_cols))] = 0;
            }
        } else {
            const int col0 = (group << 5) + (lane4 << 3);
            float v[8];
            load_bf16x8(x + row * static_cast<int64_t>(width) + col0, v);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                float c = clamp_scale * fast_tanh(v[i] * inv_clamp_scale);
                float r = fmaxf(0.0f, c);
                v[i] = bf16_round(r * r);
            }
            quantize_mxfp8_vec8(v, q_out, scale_out, row, col0, width, scale_cols);
        }
    }
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    cudaTriggerProgrammaticLaunchCompletion();
#endif
}

}  // namespace

void launch_wide_residual_step3_bf16(
    int64_t streams_ptr,
    int64_t new_streams_ptr,
    int64_t update_ptr,
    int64_t extra_update_ptr,
    int64_t init_emb_ptr,
    int64_t write_logit_ptr,
    int64_t retention_logit_ptr,
    int64_t read_logit1_ptr,
    int64_t weight1_ptr,
    int64_t out1_ptr,
    int64_t q1_ptr,
    int64_t scale1_ptr,
    int64_t read_logit2_ptr,
    int64_t weight2_ptr,
    int64_t out2_ptr,
    int64_t q2_ptr,
    int64_t scale2_ptr,
    int64_t ln1_weight_ptr,
    int64_t ln1_bias_ptr,
    int64_t ln1_out_ptr,
    int64_t ln1_q_ptr,
    int64_t ln1_scale_ptr,
    int64_t grid_rows,
    int64_t num_tokens,
    int64_t streams_row_stride,
    int64_t new_streams_row_stride,
    int64_t update_row_stride,
    int64_t extra_update_row_stride,
    int64_t emb_row_stride,
    int64_t out1_row_stride,
    int64_t out2_row_stride,
    int64_t ln1_out_row_stride,
    int hidden_size,
    int scale_cols,
    double eps1,
    double eps2,
    double ln1_eps,
    double max_forget,
    int64_t flags_i64,
    bool init_emb
) {
    uint32_t flags = static_cast<uint32_t>(flags_i64);
    int n_vecs = hidden_size >> 3;
    bool has_r2 = (flags & FLAG_READ2) != 0;
    bool has_ln1 = (flags & FLAG_HAS_LN1) != 0;

    int vecs = 1;
    int block_threads = ((n_vecs + 31) / 32) * 32;
    if (num_tokens > 32 && !init_emb) {
        if (hidden_size == 5632) {
            vecs = 2;
            block_threads = 352;
        } else if (hidden_size == 3072) {
            vecs = 3;
            block_threads = 128;
        }
    }

    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;

    // Specialized zero-branch fast path for the common single-write + single-BF16-read boundary.
    constexpr uint32_t FAST_WR_R1_MASK = FLAG_WRITE | FLAG_READ1 | FLAG_STORE1;
    auto is_aligned_32 = [](int64_t ptr) -> bool { return (ptr & 31) == 0; };
    auto stride_aligned_16 = [](int64_t s) -> bool { return (s & 15) == 0; };
    if (!init_emb && flags == FAST_WR_R1_MASK && (hidden_size == 3072 || hidden_size == 5632)) {
        cudaLaunchConfig_t fcfg = {};
        fcfg.gridDim = dim3(static_cast<unsigned int>(grid_rows));
        fcfg.dynamicSmemBytes = 0;
        fcfg.stream = stream;
        fcfg.attrs = attr;
        fcfg.numAttrs = 1;
        bool use_256 = (num_tokens > 32)
            && is_aligned_32(streams_ptr) && is_aligned_32(new_streams_ptr)
            && is_aligned_32(update_ptr) && is_aligned_32(weight1_ptr) && is_aligned_32(out1_ptr)
            && stride_aligned_16(streams_row_stride) && stride_aligned_16(new_streams_row_stride)
            && stride_aligned_16(update_row_stride) && stride_aligned_16(out1_row_stride);
        if (use_256) {
            auto launch_fast_256 = [&](auto th_tag) {
                constexpr int TH = decltype(th_tag)::value;
                fcfg.blockDim = dim3(TH);
                cudaError_t err = cudaLaunchKernelEx(
                    &fcfg,
                    wide_residual_step3_wr_r1_fast_256_kernel<TH>,
                    reinterpret_cast<const __nv_bfloat16*>(streams_ptr),
                    reinterpret_cast<__nv_bfloat16*>(new_streams_ptr),
                    reinterpret_cast<const __nv_bfloat16*>(update_ptr),
                    reinterpret_cast<const __nv_bfloat16*>(write_logit_ptr),
                    reinterpret_cast<const __nv_bfloat16*>(retention_logit_ptr),
                    reinterpret_cast<const __nv_bfloat16*>(read_logit1_ptr),
                    reinterpret_cast<const __nv_bfloat16*>(weight1_ptr),
                    reinterpret_cast<__nv_bfloat16*>(out1_ptr),
                    streams_row_stride, new_streams_row_stride, update_row_stride, out1_row_stride,
                    hidden_size, static_cast<float>(eps1), static_cast<float>(max_forget)
                );
                TORCH_CHECK(err == cudaSuccess, "wide_residual_step3_wr_r1_fast_256_kernel launch failed: ", cudaGetErrorString(err));
            };
            if (hidden_size == 3072) launch_fast_256(std::integral_constant<int, 192>{});
            else launch_fast_256(std::integral_constant<int, 352>{});
            return;
        }
        auto launch_fast = [&](auto th_tag, auto v_tag) {
            constexpr int TH = decltype(th_tag)::value;
            constexpr int V = decltype(v_tag)::value;
            fcfg.blockDim = dim3(TH);
            cudaError_t err = cudaLaunchKernelEx(
                &fcfg,
                wide_residual_step3_wr_r1_fast_kernel<TH, V>,
                reinterpret_cast<const __nv_bfloat16*>(streams_ptr),
                reinterpret_cast<__nv_bfloat16*>(new_streams_ptr),
                reinterpret_cast<const __nv_bfloat16*>(update_ptr),
                reinterpret_cast<const __nv_bfloat16*>(write_logit_ptr),
                reinterpret_cast<const __nv_bfloat16*>(retention_logit_ptr),
                reinterpret_cast<const __nv_bfloat16*>(read_logit1_ptr),
                reinterpret_cast<const __nv_bfloat16*>(weight1_ptr),
                reinterpret_cast<__nv_bfloat16*>(out1_ptr),
                streams_row_stride, new_streams_row_stride, update_row_stride, out1_row_stride,
                hidden_size, static_cast<float>(eps1), static_cast<float>(max_forget)
            );
            TORCH_CHECK(err == cudaSuccess, "wide_residual_step3_wr_r1_fast_kernel launch failed: ", cudaGetErrorString(err));
        };
        if (hidden_size == 3072) {
            if (num_tokens <= 32) launch_fast(std::integral_constant<int, 384>{}, std::integral_constant<int, 1>{});
            else launch_fast(std::integral_constant<int, 128>{}, std::integral_constant<int, 3>{});
        } else {
            if (num_tokens <= 32) launch_fast(std::integral_constant<int, 704>{}, std::integral_constant<int, 1>{});
            else launch_fast(std::integral_constant<int, 352>{}, std::integral_constant<int, 2>{});
        }
        return;
    }

    // Specialized zero-branch fast path for BF16 post-step / attention-entry boundaries
    // (write [+ extra_update] + BF16 read1 [+ read2] [+ ln1]).
    constexpr uint32_t PURE_BF16_ALLOWED = FLAG_WRITE | FLAG_EXTRA_UPD | FLAG_READ1 | FLAG_STORE1
        | FLAG_READ2 | FLAG_STORE2 | FLAG_HAS_LN1 | FLAG_STORE_LN1 | FLAG_LN1_BIAS;
    constexpr uint32_t REQUIRED_BF16_CORE = FLAG_WRITE | FLAG_READ1 | FLAG_STORE1;
    bool pure_bf16_post = !init_emb
        && (hidden_size == 3072 || hidden_size == 5632)
        && ((flags & ~PURE_BF16_ALLOWED) == 0)
        && ((flags & REQUIRED_BF16_CORE) == REQUIRED_BF16_CORE)
        && (((flags & FLAG_READ2) != 0) == ((flags & FLAG_STORE2) != 0))
        && (((flags & FLAG_HAS_LN1) != 0) == ((flags & FLAG_STORE_LN1) != 0));
    if (pure_bf16_post) {
        bool has_extra = (flags & FLAG_EXTRA_UPD) != 0;
        bool has_ln1_bias = (flags & FLAG_LN1_BIAS) != 0;
        bool aligned_256 = is_aligned_32(streams_ptr) && is_aligned_32(new_streams_ptr)
            && is_aligned_32(update_ptr) && is_aligned_32(weight1_ptr) && is_aligned_32(out1_ptr)
            && stride_aligned_16(streams_row_stride) && stride_aligned_16(new_streams_row_stride)
            && stride_aligned_16(update_row_stride) && stride_aligned_16(out1_row_stride)
            && (!has_extra || (is_aligned_32(extra_update_ptr) && stride_aligned_16(extra_update_row_stride)))
            && (!has_r2 || (is_aligned_32(weight2_ptr) && is_aligned_32(out2_ptr) && stride_aligned_16(out2_row_stride)))
            && (!has_ln1 || (is_aligned_32(ln1_weight_ptr) && is_aligned_32(ln1_out_ptr) && stride_aligned_16(ln1_out_row_stride)))
            && (!has_ln1_bias || is_aligned_32(ln1_bias_ptr));
        if (aligned_256 && has_ln1) {
            cudaLaunchConfig_t fcfg = {};
            fcfg.gridDim = dim3(static_cast<unsigned int>(grid_rows));
            fcfg.dynamicSmemBytes = 0;
            fcfg.stream = stream;
            fcfg.attrs = attr;
            fcfg.numAttrs = 1;
            auto launch_256 = [&](auto th_tag, auto r2_tag, auto ln1_tag) {
                constexpr int TH = decltype(th_tag)::value;
                constexpr bool R2 = decltype(r2_tag)::value;
                constexpr bool LN1 = decltype(ln1_tag)::value;
                fcfg.blockDim = dim3(TH);
                cudaError_t err = cudaLaunchKernelEx(
                    &fcfg,
                    wide_residual_step3_post_fast_256_kernel<TH, R2, LN1>,
                    reinterpret_cast<const __nv_bfloat16*>(streams_ptr),
                    reinterpret_cast<__nv_bfloat16*>(new_streams_ptr),
                    reinterpret_cast<const __nv_bfloat16*>(update_ptr),
                    has_extra ? reinterpret_cast<const __nv_bfloat16*>(extra_update_ptr) : nullptr,
                    reinterpret_cast<const __nv_bfloat16*>(write_logit_ptr),
                    reinterpret_cast<const __nv_bfloat16*>(retention_logit_ptr),
                    reinterpret_cast<const __nv_bfloat16*>(read_logit1_ptr),
                    reinterpret_cast<const __nv_bfloat16*>(weight1_ptr),
                    reinterpret_cast<__nv_bfloat16*>(out1_ptr),
                    reinterpret_cast<const __nv_bfloat16*>(read_logit2_ptr),
                    reinterpret_cast<const __nv_bfloat16*>(weight2_ptr),
                    reinterpret_cast<__nv_bfloat16*>(out2_ptr),
                    reinterpret_cast<const __nv_bfloat16*>(ln1_weight_ptr),
                    has_ln1_bias ? reinterpret_cast<const __nv_bfloat16*>(ln1_bias_ptr) : nullptr,
                    reinterpret_cast<__nv_bfloat16*>(ln1_out_ptr),
                    streams_row_stride, new_streams_row_stride, update_row_stride, extra_update_row_stride,
                    out1_row_stride, out2_row_stride, ln1_out_row_stride,
                    hidden_size,
                    static_cast<float>(eps1), static_cast<float>(eps2), static_cast<float>(ln1_eps),
                    static_cast<float>(max_forget)
                );
                TORCH_CHECK(err == cudaSuccess, "wide_residual_step3_post_fast_256_kernel launch failed: ", cudaGetErrorString(err));
            };
            auto dispatch_flags = [&](auto th_tag) {
                if (has_r2) {
                    launch_256(th_tag, std::true_type{}, std::true_type{});
                } else {
                    launch_256(th_tag, std::false_type{}, std::true_type{});
                }
            };
            if (hidden_size == 3072) dispatch_flags(std::integral_constant<int, 192>{});
            else dispatch_flags(std::integral_constant<int, 352>{});
            return;
        }
    }

    // Specialized zero-branch 128-bit fast path for decode MoE post-step (write + extra_update + BF16 read1 [+ read2]).
    constexpr uint32_t FAST_POST_R1_MASK = FLAG_WRITE | FLAG_EXTRA_UPD | FLAG_READ1 | FLAG_STORE1;
    constexpr uint32_t FAST_POST_R12_MASK = FAST_POST_R1_MASK | FLAG_READ2 | FLAG_STORE2;
    if (!init_emb && (flags == FAST_POST_R1_MASK || flags == FAST_POST_R12_MASK) && (hidden_size == 3072 || hidden_size == 5632)) {
        cudaLaunchConfig_t fcfg = {};
        fcfg.gridDim = dim3(static_cast<unsigned int>(grid_rows));
        fcfg.dynamicSmemBytes = 0;
        fcfg.stream = stream;
        fcfg.attrs = attr;
        fcfg.numAttrs = 1;
        auto launch_post = [&](auto th_tag, auto v_tag, auto r2_tag) {
            constexpr int TH = decltype(th_tag)::value;
            constexpr int V = decltype(v_tag)::value;
            constexpr bool R2 = decltype(r2_tag)::value;
            fcfg.blockDim = dim3(TH);
            cudaError_t err = cudaLaunchKernelEx(
                &fcfg,
                wide_residual_step3_post_r12_fast_kernel<TH, V, R2>,
                reinterpret_cast<const __nv_bfloat16*>(streams_ptr),
                reinterpret_cast<__nv_bfloat16*>(new_streams_ptr),
                reinterpret_cast<const __nv_bfloat16*>(update_ptr),
                reinterpret_cast<const __nv_bfloat16*>(extra_update_ptr),
                reinterpret_cast<const __nv_bfloat16*>(write_logit_ptr),
                reinterpret_cast<const __nv_bfloat16*>(retention_logit_ptr),
                reinterpret_cast<const __nv_bfloat16*>(read_logit1_ptr),
                reinterpret_cast<const __nv_bfloat16*>(weight1_ptr),
                reinterpret_cast<__nv_bfloat16*>(out1_ptr),
                reinterpret_cast<const __nv_bfloat16*>(read_logit2_ptr),
                reinterpret_cast<const __nv_bfloat16*>(weight2_ptr),
                reinterpret_cast<__nv_bfloat16*>(out2_ptr),
                streams_row_stride, new_streams_row_stride, update_row_stride, extra_update_row_stride,
                out1_row_stride, out2_row_stride, hidden_size,
                static_cast<float>(eps1), static_cast<float>(eps2), static_cast<float>(max_forget)
            );
            TORCH_CHECK(err == cudaSuccess, "wide_residual_step3_post_r12_fast_kernel launch failed: ", cudaGetErrorString(err));
        };
        auto dispatch_post = [&](auto th_tag, auto v_tag) {
            if (flags == FAST_POST_R12_MASK) launch_post(th_tag, v_tag, std::true_type{});
            else launch_post(th_tag, v_tag, std::false_type{});
        };
        if (hidden_size == 3072) {
            if (num_tokens <= 32) dispatch_post(std::integral_constant<int, 384>{}, std::integral_constant<int, 1>{});
            else dispatch_post(std::integral_constant<int, 128>{}, std::integral_constant<int, 3>{});
        } else {
            if (num_tokens <= 32) dispatch_post(std::integral_constant<int, 704>{}, std::integral_constant<int, 1>{});
            else dispatch_post(std::integral_constant<int, 352>{}, std::integral_constant<int, 2>{});
        }
        return;
    }

    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(static_cast<unsigned int>(grid_rows));
    cfg.blockDim = dim3(static_cast<unsigned int>(block_threads));
    cfg.dynamicSmemBytes = 0;
    cfg.stream = stream;
    cfg.attrs = attr;
    cfg.numAttrs = 1;

    auto dispatch = [&](auto v_tag, auto r2_tag, auto ln1_tag, auto emb_tag) {
        constexpr int V = decltype(v_tag)::value;
        constexpr bool R2 = decltype(r2_tag)::value;
        constexpr bool LN1 = decltype(ln1_tag)::value;
        constexpr bool EMB = decltype(emb_tag)::value;
        cudaError_t err = cudaLaunchKernelEx(
            &cfg,
            wide_residual_step3_bf16_kernel<V, R2, LN1, EMB>,
            reinterpret_cast<const __nv_bfloat16*>(streams_ptr),
            reinterpret_cast<__nv_bfloat16*>(new_streams_ptr),
            reinterpret_cast<const __nv_bfloat16*>(update_ptr),
            reinterpret_cast<const __nv_bfloat16*>(extra_update_ptr),
            reinterpret_cast<const __nv_bfloat16*>(init_emb_ptr),
            reinterpret_cast<const __nv_bfloat16*>(write_logit_ptr),
            reinterpret_cast<const __nv_bfloat16*>(retention_logit_ptr),
            reinterpret_cast<const __nv_bfloat16*>(read_logit1_ptr),
            reinterpret_cast<const __nv_bfloat16*>(weight1_ptr),
            reinterpret_cast<__nv_bfloat16*>(out1_ptr),
            reinterpret_cast<uint8_t*>(q1_ptr),
            reinterpret_cast<uint8_t*>(scale1_ptr),
            reinterpret_cast<const __nv_bfloat16*>(read_logit2_ptr),
            reinterpret_cast<const __nv_bfloat16*>(weight2_ptr),
            reinterpret_cast<__nv_bfloat16*>(out2_ptr),
            reinterpret_cast<uint8_t*>(q2_ptr),
            reinterpret_cast<uint8_t*>(scale2_ptr),
            reinterpret_cast<const __nv_bfloat16*>(ln1_weight_ptr),
            reinterpret_cast<const __nv_bfloat16*>(ln1_bias_ptr),
            reinterpret_cast<__nv_bfloat16*>(ln1_out_ptr),
            reinterpret_cast<uint8_t*>(ln1_q_ptr),
            reinterpret_cast<uint8_t*>(ln1_scale_ptr),
            num_tokens,
            streams_row_stride,
            new_streams_row_stride,
            update_row_stride,
            extra_update_row_stride,
            emb_row_stride,
            out1_row_stride,
            out2_row_stride,
            ln1_out_row_stride,
            hidden_size,
            scale_cols,
            static_cast<float>(eps1),
            static_cast<float>(eps2),
            static_cast<float>(ln1_eps),
            static_cast<float>(max_forget),
            flags
        );
        TORCH_CHECK(err == cudaSuccess, "wide_residual_step3_bf16_kernel launch failed: ", cudaGetErrorString(err));
    };

    if (init_emb) {
        if (!has_r2 && !has_ln1) {
            dispatch(std::integral_constant<int, 1>{}, std::false_type{}, std::false_type{}, std::true_type{});
        } else if (has_r2 && !has_ln1) {
            dispatch(std::integral_constant<int, 1>{}, std::true_type{}, std::false_type{}, std::true_type{});
        } else if (!has_r2 && has_ln1) {
            dispatch(std::integral_constant<int, 1>{}, std::false_type{}, std::true_type{}, std::true_type{});
        } else {
            dispatch(std::integral_constant<int, 1>{}, std::true_type{}, std::true_type{}, std::true_type{});
        }
        return;
    }

    auto dispatch_r2_ln1 = [&](auto v_tag) {
        if (!has_r2 && !has_ln1) {
            dispatch(v_tag, std::false_type{}, std::false_type{}, std::false_type{});
        } else if (has_r2 && !has_ln1) {
            dispatch(v_tag, std::true_type{}, std::false_type{}, std::false_type{});
        } else if (!has_r2 && has_ln1) {
            dispatch(v_tag, std::false_type{}, std::true_type{}, std::false_type{});
        } else {
            dispatch(v_tag, std::true_type{}, std::true_type{}, std::false_type{});
        }
    };

    if (vecs == 1) {
        dispatch_r2_ln1(std::integral_constant<int, 1>{});
    } else if (vecs == 2) {
        dispatch_r2_ln1(std::integral_constant<int, 2>{});
    } else {
        dispatch_r2_ln1(std::integral_constant<int, 3>{});
    }
}

void launch_clamped_relu2_bf16(
    int64_t x_ptr,
    int64_t out_ptr,
    int64_t num_elements,
    double clamp_scale,
    double inv_clamp_scale
) {
    int64_t num_vec8 = num_elements >> 3;
    int block_threads = 256;
    int64_t grid_x = (num_vec8 + block_threads - 1) / block_threads;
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

    cudaError_t err = cudaLaunchKernelEx(
        &cfg,
        clamped_relu2_bf16_kernel,
        reinterpret_cast<const __nv_bfloat16*>(x_ptr),
        reinterpret_cast<__nv_bfloat16*>(out_ptr),
        num_vec8,
        static_cast<float>(clamp_scale),
        static_cast<float>(inv_clamp_scale)
    );
    TORCH_CHECK(err == cudaSuccess, "clamped_relu2_bf16_kernel launch failed: ", cudaGetErrorString(err));
}

void launch_clamped_relu2_mxfp8_bf16(
    int64_t x_ptr,
    int64_t q_ptr,
    int64_t scale_ptr,
    int64_t num_tokens,
    int64_t padded_rows,
    int width,
    int scale_cols,
    double clamp_scale,
    double inv_clamp_scale
) {
    int groups_per_row = width >> 5;
    int block_threads = 256;  // 64 MXFP8 groups per CTA
    int grid_x = (groups_per_row + 63) / 64;
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();

    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;

    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(static_cast<unsigned int>(grid_x), static_cast<unsigned int>(padded_rows));
    cfg.blockDim = dim3(static_cast<unsigned int>(block_threads));
    cfg.dynamicSmemBytes = 0;
    cfg.stream = stream;
    cfg.attrs = attr;
    cfg.numAttrs = 1;

    cudaError_t err = cudaLaunchKernelEx(
        &cfg,
        clamped_relu2_mxfp8_bf16_kernel,
        reinterpret_cast<const __nv_bfloat16*>(x_ptr),
        reinterpret_cast<uint8_t*>(q_ptr),
        reinterpret_cast<uint8_t*>(scale_ptr),
        num_tokens,
        width,
        groups_per_row,
        scale_cols,
        static_cast<float>(clamp_scale),
        static_cast<float>(inv_clamp_scale)
    );
    TORCH_CHECK(err == cudaSuccess, "clamped_relu2_mxfp8_bf16_kernel launch failed: ", cudaGetErrorString(err));
}
"""

_WIDE_RESIDUAL_CPP_SRC = r"""
void launch_wide_residual_step3_bf16(
    int64_t streams_ptr, int64_t new_streams_ptr, int64_t update_ptr,
    int64_t extra_update_ptr, int64_t init_emb_ptr, int64_t write_logit_ptr,
    int64_t retention_logit_ptr, int64_t read_logit1_ptr, int64_t weight1_ptr,
    int64_t out1_ptr, int64_t q1_ptr, int64_t scale1_ptr,
    int64_t read_logit2_ptr, int64_t weight2_ptr, int64_t out2_ptr,
    int64_t q2_ptr, int64_t scale2_ptr, int64_t ln1_weight_ptr,
    int64_t ln1_bias_ptr, int64_t ln1_out_ptr, int64_t ln1_q_ptr,
    int64_t ln1_scale_ptr, int64_t grid_rows, int64_t num_tokens,
    int64_t streams_row_stride, int64_t new_streams_row_stride,
    int64_t update_row_stride, int64_t extra_update_row_stride,
    int64_t emb_row_stride, int64_t out1_row_stride, int64_t out2_row_stride,
    int64_t ln1_out_row_stride, int hidden_size,
    int scale_cols, double eps1, double eps2, double ln1_eps,
    double max_forget, int64_t flags_i64, bool init_emb);
void launch_clamped_relu2_bf16(
    int64_t x_ptr, int64_t out_ptr, int64_t num_elements,
    double clamp_scale, double inv_clamp_scale);
void launch_clamped_relu2_mxfp8_bf16(
    int64_t x_ptr, int64_t q_ptr, int64_t scale_ptr,
    int64_t num_tokens, int64_t padded_rows, int width, int scale_cols,
    double clamp_scale, double inv_clamp_scale);
"""

_FLAG_WRITE = 1 << 0
_FLAG_EXTRA_UPD = 1 << 1
_FLAG_READ1 = 1 << 2
_FLAG_STORE1 = 1 << 3
_FLAG_QUANT1 = 1 << 4
_FLAG_READ2 = 1 << 5
_FLAG_STORE2 = 1 << 6
_FLAG_QUANT2 = 1 << 7
_FLAG_HAS_LN1 = 1 << 8
_FLAG_STORE_LN1 = 1 << 9
_FLAG_QUANT_LN1 = 1 << 10
_FLAG_LN1_BIAS = 1 << 11


@lru_cache(maxsize=4)
def _load_wide_residual_cuda_ext(major: int, minor: int):
    from torch.utils.cpp_extension import load_inline

    arch_suffix = "a" if (major, minor) in ((9, 0), (10, 0), (10, 3)) else ""
    arch = f"{major}{minor}{arch_suffix}"
    digest = hashlib.sha256(
        (_WIDE_RESIDUAL_CUDA_SRC + torch.__version__ + str(torch.version.cuda) + arch).encode()
    ).hexdigest()[:16]
    cache_root = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "flare-sm103-jit"
    build_dir = cache_root / f"wide_residual_{arch}_{digest}"
    build_dir.mkdir(parents=True, exist_ok=True)
    return load_inline(
        name=f"flare_wide_residual_{arch}_{digest}",
        cpp_sources=[_WIDE_RESIDUAL_CPP_SRC],
        cuda_sources=[_WIDE_RESIDUAL_CUDA_SRC],
        functions=[
            "launch_wide_residual_step3_bf16",
            "launch_clamped_relu2_bf16",
            "launch_clamped_relu2_mxfp8_bf16",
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


def _can_use_cuda_wide_residual(device: torch.device, dtype: torch.dtype, hidden_size: int, num_streams: int) -> bool:
    if device.type != "cuda" or dtype != torch.bfloat16:
        return False
    if num_streams != 3 or hidden_size % 32 != 0 or hidden_size > 8192:
        return False
    major, minor = torch.cuda.get_device_capability(device)
    return (major, minor) >= (8, 9)


@triton.jit
def _rms_norm_and_optional_mxfp8(
    mix,
    weight_ptr,
    out_ptr,
    q_ptr,
    scale_ptr,
    row,
    cols,
    mask,
    valid,
    out_row_stride,
    eps,
    HIDDEN_SIZE: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    STORE_NORMED: tl.constexpr,
    QUANTIZE: tl.constexpr,
):
    weight = tl.load(weight_ptr + cols, mask=mask, other=0.0)
    x = mix.to(weight.dtype).to(tl.float32)
    variance = libdevice.div_rn(
        tl.sum(x * x, axis=0), tl.full([], HIDDEN_SIZE, tl.float32)
    )
    normed = (x * libdevice.rsqrt(variance + eps) * weight.to(tl.float32)).to(
        weight.dtype
    )
    if STORE_NORMED:
        tl.store(out_ptr + row * out_row_stride + cols, normed, mask=mask)
    if QUANTIZE:
        groups = tl.arange(0, BLOCK_SIZE // 32)
        offs = groups[:, None] * 32 + tl.arange(0, 32)[None, :]
        y = tl.reshape(normed.to(tl.float32), (BLOCK_SIZE // 32, 32))
        bits = (tl.max(tl.abs(y), axis=1) * (1.0 / 448.0)).to(tl.int32, bitcast=True)
        exponent = (bits >> 23) & 0xFF
        mantissa = bits & 0x7FFFFF
        round_up = (mantissa != 0) & ((exponent != 0) | (mantissa > 0x400000))
        e8m0 = tl.minimum(exponent + round_up.to(tl.int32), 254)
        inv_scale = tl.where(
            e8m0 == 0, 0.0, ((254 - e8m0) << 23).to(tl.float32, bitcast=True)
        )
        quant = tl.maximum(tl.minimum(y * inv_scale[:, None], 448.0), -448.0)
        tl.store(
            q_ptr + row * HIDDEN_SIZE + offs,
            quant.to(tl.float8e4nv, fp_downcast_rounding="rtne"),
            mask=(offs < HIDDEN_SIZE) & valid,
        )
        # Blackwell 128x4 swizzled block-scale layout for FlashInfer / CuTe MMA.
        sf_offs = (
            (groups % 4)
            + (groups // 4) * 512
            + (row % 32) * 16
            + ((row % 128) // 32) * 4
            + (row // 128) * 128 * (HIDDEN_SIZE // 32)
        )
        e8m0 = tl.where(valid, e8m0, 0)
        tl.store(
            scale_ptr + sf_offs,
            e8m0.to(tl.uint8),
            mask=groups < (HIDDEN_SIZE // 32),
        )


@triton.jit
def _wide_residual_step_kernel(
    streams_ptr,
    new_streams_ptr,
    update_ptr,
    extra_update_ptr,
    write_logit_ptr,
    retention_logit_ptr,
    read_logit1_ptr,
    weight1_ptr,
    out1_ptr,
    q1_ptr,
    scale1_ptr,
    read_logit2_ptr,
    weight2_ptr,
    out2_ptr,
    q2_ptr,
    scale2_ptr,
    num_tokens,
    streams_row_stride,
    update_row_stride,
    extra_update_row_stride,
    out1_row_stride,
    out2_row_stride,
    eps1,
    eps2,
    max_forget,
    NUM_STREAMS: tl.constexpr,
    HIDDEN_SIZE: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    WRITE: tl.constexpr,
    EXTRA_UPDATE: tl.constexpr,
    READ1: tl.constexpr,
    STORE_NORMED1: tl.constexpr,
    QUANTIZE1: tl.constexpr,
    READ2: tl.constexpr,
    STORE_NORMED2: tl.constexpr,
    QUANTIZE2: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK_SIZE)
    valid = row < num_tokens
    mask = (cols < HIDDEN_SIZE) & valid
    row_ptr = streams_ptr + row * streams_row_stride

    if WRITE:
        update = tl.load(
            update_ptr + row * update_row_stride + cols, mask=mask, other=0.0
        ).to(tl.float32)
        if EXTRA_UPDATE:
            update = update + tl.load(
                extra_update_ptr + row * extra_update_row_stride + cols,
                mask=mask,
                other=0.0,
            ).to(tl.float32)

    mix1 = tl.zeros([BLOCK_SIZE], dtype=tl.float32)
    mix2 = tl.zeros([BLOCK_SIZE], dtype=tl.float32)

    for s in tl.static_range(NUM_STREAMS):
        x = tl.load(row_ptr + s * HIDDEN_SIZE + cols, mask=mask, other=0.0)
        if WRITE:
            write_scale = tl.sigmoid(tl.load(write_logit_ptr + s).to(tl.float32)) * 2.0
            retention = tl.fma(
                tl.sigmoid(-tl.load(retention_logit_ptr + s).to(tl.float32)),
                -max_forget,
                1.0,
            )
            x = tl.fma(update, write_scale, x.to(tl.float32) * retention).to(x.dtype)
            tl.store(
                new_streams_ptr
                + row * HIDDEN_SIZE * NUM_STREAMS
                + s * HIDDEN_SIZE
                + cols,
                x,
                mask=mask,
            )
        if READ1:
            logit1 = tl.load(read_logit1_ptr + s).to(tl.float32)
            factor1 = libdevice.div_rn(
                tl.full([], 1.0, tl.float32), 1.0 + libdevice.exp(-logit1)
            )
            mix1 = tl.fma(factor1.to(x.dtype).to(tl.float32), x.to(tl.float32), mix1)
        if READ2:
            logit2 = tl.load(read_logit2_ptr + s).to(tl.float32)
            factor2 = libdevice.div_rn(
                tl.full([], 1.0, tl.float32), 1.0 + libdevice.exp(-logit2)
            )
            mix2 = tl.fma(factor2.to(x.dtype).to(tl.float32), x.to(tl.float32), mix2)

    if READ1:
        _rms_norm_and_optional_mxfp8(
            mix1,
            weight1_ptr,
            out1_ptr,
            q1_ptr,
            scale1_ptr,
            row,
            cols,
            mask,
            valid,
            out1_row_stride,
            eps1,
            HIDDEN_SIZE,
            BLOCK_SIZE,
            STORE_NORMED1,
            QUANTIZE1,
        )
    if READ2:
        _rms_norm_and_optional_mxfp8(
            mix2,
            weight2_ptr,
            out2_ptr,
            q2_ptr,
            scale2_ptr,
            row,
            cols,
            mask,
            valid,
            out2_row_stride,
            eps2,
            HIDDEN_SIZE,
            BLOCK_SIZE,
            STORE_NORMED2,
            QUANTIZE2,
        )


@triton.jit
def _chunked_norm_and_mxfp8(
    mix,
    inv_rms,
    weight_ptr,
    out_ptr,
    q_ptr,
    scale_ptr,
    row,
    k0,
    cols,
    mask,
    valid,
    out_row_stride,
    HIDDEN_SIZE: tl.constexpr,
    BLOCK_K: tl.constexpr,
    STORE_NORMED: tl.constexpr,
    QUANTIZE: tl.constexpr,
):
    weight = tl.load(weight_ptr + cols, mask=mask, other=0.0)
    x = mix.to(weight.dtype).to(tl.float32)
    normed = (x * inv_rms * weight.to(tl.float32)).to(weight.dtype)
    if STORE_NORMED:
        tl.store(out_ptr + row * out_row_stride + cols, normed, mask=mask)
    if QUANTIZE:
        local_groups = tl.arange(0, BLOCK_K // 32)
        groups = (k0 // 32) + local_groups
        offs = groups[:, None] * 32 + tl.arange(0, 32)[None, :]
        y = tl.reshape(normed.to(tl.float32), (BLOCK_K // 32, 32))
        bits = (tl.max(tl.abs(y), axis=1) * (1.0 / 448.0)).to(tl.int32, bitcast=True)
        exponent = (bits >> 23) & 0xFF
        mantissa = bits & 0x7FFFFF
        round_up = (mantissa != 0) & ((exponent != 0) | (mantissa > 0x400000))
        e8m0 = tl.minimum(exponent + round_up.to(tl.int32), 254)
        inv_scale = tl.where(
            e8m0 == 0, 0.0, ((254 - e8m0) << 23).to(tl.float32, bitcast=True)
        )
        quant = tl.maximum(tl.minimum(y * inv_scale[:, None], 448.0), -448.0)
        tl.store(
            q_ptr + row * HIDDEN_SIZE + offs,
            quant.to(tl.float8e4nv, fp_downcast_rounding="rtne"),
            mask=(offs < HIDDEN_SIZE) & valid,
        )
        sf_offs = (
            (groups % 4)
            + (groups // 4) * 512
            + (row % 32) * 16
            + ((row % 128) // 32) * 4
            + (row // 128) * 128 * (HIDDEN_SIZE // 32)
        )
        e8m0 = tl.where(valid, e8m0, 0)
        tl.store(
            scale_ptr + sf_offs,
            e8m0.to(tl.uint8),
            mask=groups < (HIDDEN_SIZE // 32),
        )


@triton.jit
def _wide_residual_step_chunked_kernel(
    streams_ptr,
    new_streams_ptr,
    update_ptr,
    extra_update_ptr,
    write_logit_ptr,
    retention_logit_ptr,
    read_logit1_ptr,
    weight1_ptr,
    out1_ptr,
    q1_ptr,
    scale1_ptr,
    read_logit2_ptr,
    weight2_ptr,
    out2_ptr,
    q2_ptr,
    scale2_ptr,
    num_tokens,
    streams_row_stride,
    update_row_stride,
    extra_update_row_stride,
    out1_row_stride,
    out2_row_stride,
    eps1,
    eps2,
    max_forget,
    NUM_STREAMS: tl.constexpr,
    HIDDEN_SIZE: tl.constexpr,
    BLOCK_K: tl.constexpr,
    WRITE: tl.constexpr,
    EXTRA_UPDATE: tl.constexpr,
    READ1: tl.constexpr,
    STORE_NORMED1: tl.constexpr,
    QUANTIZE1: tl.constexpr,
    READ2: tl.constexpr,
    STORE_NORMED2: tl.constexpr,
    QUANTIZE2: tl.constexpr,
):
    """Chunked 2-pass wide-residual step avoiding register spills on wide prefill batches."""
    row = tl.program_id(0).to(tl.int64)
    valid = row < num_tokens
    row_ptr = streams_ptr + row * streams_row_stride
    new_row_ptr = new_streams_ptr + row * HIDDEN_SIZE * NUM_STREAMS
    k_offs = tl.arange(0, BLOCK_K)

    sum_sq1 = tl.full([], 0.0, tl.float32)
    sum_sq2 = tl.full([], 0.0, tl.float32)

    for k0 in range(0, HIDDEN_SIZE, BLOCK_K):
        cols = k0 + k_offs
        mask = (cols < HIDDEN_SIZE) & valid
        if WRITE:
            update = tl.load(
                update_ptr + row * update_row_stride + cols, mask=mask, other=0.0
            ).to(tl.float32)
            if EXTRA_UPDATE:
                update = update + tl.load(
                    extra_update_ptr + row * extra_update_row_stride + cols,
                    mask=mask,
                    other=0.0,
                ).to(tl.float32)
        mix1 = tl.zeros([BLOCK_K], dtype=tl.float32)
        mix2 = tl.zeros([BLOCK_K], dtype=tl.float32)
        for s in tl.static_range(NUM_STREAMS):
            x = tl.load(row_ptr + s * HIDDEN_SIZE + cols, mask=mask, other=0.0)
            if WRITE:
                write_scale = tl.sigmoid(tl.load(write_logit_ptr + s).to(tl.float32)) * 2.0
                retention = tl.fma(
                    tl.sigmoid(-tl.load(retention_logit_ptr + s).to(tl.float32)),
                    -max_forget,
                    1.0,
                )
                x = tl.fma(update, write_scale, x.to(tl.float32) * retention).to(x.dtype)
                tl.store(new_row_ptr + s * HIDDEN_SIZE + cols, x, mask=mask)
            if READ1:
                logit1 = tl.load(read_logit1_ptr + s).to(tl.float32)
                factor1 = libdevice.div_rn(
                    tl.full([], 1.0, tl.float32), 1.0 + libdevice.exp(-logit1)
                )
                mix1 = tl.fma(factor1.to(x.dtype).to(tl.float32), x.to(tl.float32), mix1)
            if READ2:
                logit2 = tl.load(read_logit2_ptr + s).to(tl.float32)
                factor2 = libdevice.div_rn(
                    tl.full([], 1.0, tl.float32), 1.0 + libdevice.exp(-logit2)
                )
                mix2 = tl.fma(factor2.to(x.dtype).to(tl.float32), x.to(tl.float32), mix2)
        if READ1:
            x1 = mix1.to(weight1_ptr.dtype.element_ty).to(tl.float32)
            sum_sq1 += tl.sum(x1 * x1, axis=0)
        if READ2:
            x2 = mix2.to(weight2_ptr.dtype.element_ty).to(tl.float32)
            sum_sq2 += tl.sum(x2 * x2, axis=0)

    if (not READ1) and (not READ2):
        return

    inv_rms1 = libdevice.rsqrt(
        libdevice.div_rn(sum_sq1, tl.full([], HIDDEN_SIZE, tl.float32)) + eps1
    )
    inv_rms2 = libdevice.rsqrt(
        libdevice.div_rn(sum_sq2, tl.full([], HIDDEN_SIZE, tl.float32)) + eps2
    )
    src_row_ptr = new_row_ptr if WRITE else row_ptr

    for k0 in range(0, HIDDEN_SIZE, BLOCK_K):
        cols = k0 + k_offs
        mask = (cols < HIDDEN_SIZE) & valid
        mix1 = tl.zeros([BLOCK_K], dtype=tl.float32)
        mix2 = tl.zeros([BLOCK_K], dtype=tl.float32)
        for s in tl.static_range(NUM_STREAMS):
            x = tl.load(src_row_ptr + s * HIDDEN_SIZE + cols, mask=mask, other=0.0)
            if READ1:
                logit1 = tl.load(read_logit1_ptr + s).to(tl.float32)
                factor1 = libdevice.div_rn(
                    tl.full([], 1.0, tl.float32), 1.0 + libdevice.exp(-logit1)
                )
                mix1 = tl.fma(factor1.to(x.dtype).to(tl.float32), x.to(tl.float32), mix1)
            if READ2:
                logit2 = tl.load(read_logit2_ptr + s).to(tl.float32)
                factor2 = libdevice.div_rn(
                    tl.full([], 1.0, tl.float32), 1.0 + libdevice.exp(-logit2)
                )
                mix2 = tl.fma(factor2.to(x.dtype).to(tl.float32), x.to(tl.float32), mix2)
        if READ1:
            _chunked_norm_and_mxfp8(
                mix1,
                inv_rms1,
                weight1_ptr,
                out1_ptr,
                q1_ptr,
                scale1_ptr,
                row,
                k0,
                cols,
                mask,
                valid,
                out1_row_stride,
                HIDDEN_SIZE,
                BLOCK_K,
                STORE_NORMED1,
                QUANTIZE1,
            )
        if READ2:
            _chunked_norm_and_mxfp8(
                mix2,
                inv_rms2,
                weight2_ptr,
                out2_ptr,
                q2_ptr,
                scale2_ptr,
                row,
                k0,
                cols,
                mask,
                valid,
                out2_row_stride,
                HIDDEN_SIZE,
                BLOCK_K,
                STORE_NORMED2,
                QUANTIZE2,
            )


@triton.jit
def _clamped_relu2_kernel(
    x_ptr,
    out_ptr,
    num_elements,
    clamp_scale,
    inv_clamp_scale,
    BLOCK_SIZE: tl.constexpr,
):
    offsets = tl.program_id(0).to(tl.int64) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < num_elements
    x = tl.load(x_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    clamped = clamp_scale * libdevice.tanh(x * inv_clamp_scale)
    relu = tl.maximum(0.0, clamped)
    tl.store(out_ptr + offsets, (relu * relu).to(out_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _clamped_relu2_mxfp8_kernel(
    x_ptr,
    q_ptr,
    scale_ptr,
    num_tokens,
    clamp_scale,
    inv_clamp_scale,
    WIDTH: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    valid = row < num_tokens
    groups = tl.arange(0, BLOCK_SIZE // 32)
    offs = groups[:, None] * 32 + tl.arange(0, 32)[None, :]
    mask = (offs < WIDTH) & valid
    x = tl.load(x_ptr + row * WIDTH + offs, mask=mask, other=0.0).to(tl.float32)
    clamped = clamp_scale * libdevice.tanh(x * inv_clamp_scale)
    relu = tl.maximum(0.0, clamped)
    # Match BF16 intermediate rounding before dynamic MXFP8 quantization.
    y = (relu * relu).to(x_ptr.dtype.element_ty).to(tl.float32)
    bits = (tl.max(tl.abs(y), axis=1) * (1.0 / 448.0)).to(tl.int32, bitcast=True)
    exponent = (bits >> 23) & 0xFF
    mantissa = bits & 0x7FFFFF
    round_up = (mantissa != 0) & ((exponent != 0) | (mantissa > 0x400000))
    e8m0 = tl.minimum(exponent + round_up.to(tl.int32), 254)
    inv_scale = tl.where(
        e8m0 == 0, 0.0, ((254 - e8m0) << 23).to(tl.float32, bitcast=True)
    )
    quant = tl.maximum(tl.minimum(y * inv_scale[:, None], 448.0), -448.0)
    tl.store(
        q_ptr + row * WIDTH + offs,
        quant.to(tl.float8e4nv, fp_downcast_rounding="rtne"),
        mask=mask,
    )
    sf_offs = (
        (groups % 4)
        + (groups // 4) * 512
        + (row % 32) * 16
        + ((row % 128) // 32) * 4
        + (row // 128) * 128 * (WIDTH // 32)
    )
    e8m0 = tl.where(valid, e8m0, 0)
    tl.store(scale_ptr + sf_offs, e8m0.to(tl.uint8), mask=groups < (WIDTH // 32))


def swizzled_mxfp8_scale_shape(rows: int, cols: int) -> tuple[int, int]:
    """Return padded ``[padded_rows, padded_scale_cols]`` for Blackwell 128x4 MMA scales."""
    if cols % 32 != 0:
        raise ValueError(f"MXFP8 block quantization requires cols divisible by 32, got {cols}")
    padded_rows = ((rows + 127) // 128) * 128
    scale_cols = ((cols // 32 + 3) // 4) * 4
    return padded_rows, scale_cols


def _grid_rows(rows: int, quantize: bool) -> int:
    return ((rows + 127) // 128) * 128 if quantize else rows


class PreparedWideResidualStep:
    """Prepared fused wide-residual write, read, RMSNorm, optional LayerNorm, and MXFP8 quantization.

    All scratch and output tensors are owned by the caller so CUDA graph capture
    performs no steady-state allocations. When ``q1``, ``q2``, or ``ln1_q_out`` is set,
    the launch grid rounds up to a multiple of 128 rows so Blackwell swizzled UE8M0
    padding tiles are zero-filled deterministically.

    Optional fusion modes:
    - ``init_from_embeddings`` (mutually exclusive with ``update``): broadcasts
      ``[rows, hidden_size]`` embeddings to every stream of ``new_streams`` (or
      ``streams``) and executes ``read1``/``read2`` in the same launch.
    - ``ln1_weight`` (requires ``read_logit1``): applies LayerNorm to the BF16-rounded
      RMSNorm output of read 1 while register-resident, writing ``ln1_out`` and/or
      swizzled MXFP8 ``(ln1_q_out, ln1_scale_out)``.
    """

    def __init__(
        self,
        streams: torch.Tensor,
        *,
        num_streams: int,
        hidden_size: int,
        max_forget: float = 0.1,
        new_streams: torch.Tensor | None = None,
        update: torch.Tensor | None = None,
        extra_update: torch.Tensor | None = None,
        write_logit: torch.Tensor | None = None,
        retention_logit: torch.Tensor | None = None,
        init_from_embeddings: torch.Tensor | None = None,
        read_logit1: torch.Tensor | None = None,
        weight1: torch.Tensor | None = None,
        out1: torch.Tensor | None = None,
        q1: torch.Tensor | None = None,
        scale1: torch.Tensor | None = None,
        eps1: float = 1e-5,
        ln1_weight: torch.Tensor | None = None,
        ln1_bias: torch.Tensor | None = None,
        ln1_out: torch.Tensor | None = None,
        ln1_q_out: torch.Tensor | None = None,
        ln1_scale_out: torch.Tensor | None = None,
        ln1_eps: float = 1e-6,
        read_logit2: torch.Tensor | None = None,
        weight2: torch.Tensor | None = None,
        out2: torch.Tensor | None = None,
        q2: torch.Tensor | None = None,
        scale2: torch.Tensor | None = None,
        eps2: float = 1e-5,
    ) -> None:
        rows = streams.shape[0]
        if streams.ndim != 2 or streams.shape[1] != num_streams * hidden_size:
            raise ValueError(
                f"Expected streams [rows, {num_streams * hidden_size}], got {tuple(streams.shape)}"
            )
        if hidden_size % 32 != 0:
            raise ValueError(f"Expected hidden_size divisible by 32, got {hidden_size}")

        write = update is not None
        init_emb = init_from_embeddings is not None
        extra = extra_update is not None
        read1 = read_logit1 is not None
        read2 = read_logit2 is not None
        quant1 = q1 is not None
        quant2 = q2 is not None
        store1 = out1 is not None
        store2 = out2 is not None
        has_ln1 = ln1_weight is not None
        store_ln1 = ln1_out is not None
        quant_ln1 = ln1_q_out is not None

        if init_emb and write:
            raise ValueError("init_from_embeddings and update are mutually exclusive")
        if init_emb:
            if init_from_embeddings.shape != (rows, hidden_size) or init_from_embeddings.stride(1) != 1:
                raise ValueError(
                    f"Expected contiguous-last init_from_embeddings [{rows}, {hidden_size}], "
                    f"got {tuple(init_from_embeddings.shape)}"
                )
        if write and (write_logit is None or retention_logit is None):
            raise ValueError("wide-residual write requires write_logit and retention_logit")
        if extra and not write:
            raise ValueError("extra_update requires update")
        if read1 and weight1 is None:
            raise ValueError("read1 requires weight1")
        if read2 and weight2 is None:
            raise ValueError("read2 requires weight2")
        if quant1 and scale1 is None:
            raise ValueError("q1 requires scale1")
        if quant2 and scale2 is None:
            raise ValueError("q2 requires scale2")
        if has_ln1:
            if not read1:
                raise ValueError("ln1_weight requires read_logit1 and weight1")
            if ln1_weight.shape != (hidden_size,):
                raise ValueError(f"Expected ln1_weight [{hidden_size}], got {tuple(ln1_weight.shape)}")
            if ln1_bias is not None and ln1_bias.shape != (hidden_size,):
                raise ValueError(f"Expected ln1_bias [{hidden_size}], got {tuple(ln1_bias.shape)}")
            if quant_ln1 and ln1_scale_out is None:
                raise ValueError("ln1_q_out requires ln1_scale_out")
            if not store_ln1 and not quant_ln1:
                raise ValueError("ln1_weight requires ln1_out and/or ln1_q_out")

        self.rows = rows
        self.hidden_size = hidden_size
        self.num_streams = num_streams
        self.chunked = rows > 32 and hidden_size > 4096
        dst_streams = streams if new_streams is None else new_streams
        grid_rows = _grid_rows(rows, quant1 or quant2 or quant_ln1)
        self.grid = (grid_rows, 1, 1)

        all_bf16_inputs = all(
            t is None or (t.dtype == torch.bfloat16 and t.stride(-1) == 1)
            for t in (
                streams,
                dst_streams,
                update,
                extra_update,
                init_from_embeddings,
                write_logit,
                retention_logit,
                read_logit1,
                weight1,
                out1,
                read_logit2,
                weight2,
                out2,
                ln1_weight,
                ln1_bias,
                ln1_out,
            )
        )
        self._use_cuda_ext = (
            all_bf16_inputs
            and _can_use_cuda_wide_residual(streams.device, streams.dtype, hidden_size, num_streams)
        )

        if self._use_cuda_ext:
            major, minor = torch.cuda.get_device_capability(streams.device)
            self._ext = _load_wide_residual_cuda_ext(major, minor)
            flags = 0
            if write:
                flags |= _FLAG_WRITE
            if extra:
                flags |= _FLAG_EXTRA_UPD
            if read1:
                flags |= _FLAG_READ1
            if store1:
                flags |= _FLAG_STORE1
            if quant1:
                flags |= _FLAG_QUANT1
            if read2:
                flags |= _FLAG_READ2
            if store2:
                flags |= _FLAG_STORE2
            if quant2:
                flags |= _FLAG_QUANT2
            if has_ln1:
                flags |= _FLAG_HAS_LN1
            if store_ln1:
                flags |= _FLAG_STORE_LN1
            if quant_ln1:
                flags |= _FLAG_QUANT_LN1
            if ln1_bias is not None:
                flags |= _FLAG_LN1_BIAS

            scale_cols = ((hidden_size // 32 + 3) // 4) * 4
            self._keepalive = (
                streams,
                dst_streams,
                update,
                extra_update,
                init_from_embeddings,
                write_logit,
                retention_logit,
                read_logit1,
                weight1,
                out1,
                q1,
                scale1,
                read_logit2,
                weight2,
                out2,
                q2,
                scale2,
                ln1_weight,
                ln1_bias,
                ln1_out,
                ln1_q_out,
                ln1_scale_out,
            )
            self._cuda_args = (
                streams.data_ptr(),
                dst_streams.data_ptr(),
                0 if update is None else update.data_ptr(),
                0 if extra_update is None else extra_update.data_ptr(),
                0 if init_from_embeddings is None else init_from_embeddings.data_ptr(),
                0 if write_logit is None else write_logit.data_ptr(),
                0 if retention_logit is None else retention_logit.data_ptr(),
                0 if read_logit1 is None else read_logit1.data_ptr(),
                0 if weight1 is None else weight1.data_ptr(),
                0 if out1 is None else out1.data_ptr(),
                0 if q1 is None else q1.data_ptr(),
                0 if scale1 is None else scale1.data_ptr(),
                0 if read_logit2 is None else read_logit2.data_ptr(),
                0 if weight2 is None else weight2.data_ptr(),
                0 if out2 is None else out2.data_ptr(),
                0 if q2 is None else q2.data_ptr(),
                0 if scale2 is None else scale2.data_ptr(),
                0 if ln1_weight is None else ln1_weight.data_ptr(),
                0 if ln1_bias is None else ln1_bias.data_ptr(),
                0 if ln1_out is None else ln1_out.data_ptr(),
                0 if ln1_q_out is None else ln1_q_out.data_ptr(),
                0 if ln1_scale_out is None else ln1_scale_out.data_ptr(),
                grid_rows,
                rows,
                streams.stride(0),
                dst_streams.stride(0),
                0 if update is None else update.stride(0),
                0 if extra_update is None else extra_update.stride(0),
                0 if init_from_embeddings is None else init_from_embeddings.stride(0),
                0 if out1 is None else out1.stride(0),
                0 if out2 is None else out2.stride(0),
                0 if ln1_out is None else ln1_out.stride(0),
                hidden_size,
                scale_cols,
                float(eps1),
                float(eps2),
                float(ln1_eps),
                float(max_forget),
                flags,
                init_emb,
            )
            return

        if init_emb or has_ln1:
            raise ValueError(
                "init_from_embeddings and fused ln1 require BF16 CUDA tensors with num_streams == 3 and hidden_size <= 8192"
            )

        dummy = streams
        if self.chunked:
            self._kernel = _wide_residual_step_chunked_kernel
            self.num_warps = 4
            size_opts = {"BLOCK_K": 1024}
        else:
            self._kernel = _wide_residual_step_kernel
            block_size = triton.next_power_of_2(hidden_size)
            self.num_warps = 4 if block_size <= 4096 else 8
            size_opts = {"BLOCK_SIZE": block_size}
        self.options = {
            "NUM_STREAMS": num_streams,
            "HIDDEN_SIZE": hidden_size,
            **size_opts,
            "WRITE": write,
            "EXTRA_UPDATE": extra,
            "READ1": read1,
            "STORE_NORMED1": store1,
            "QUANTIZE1": quant1,
            "READ2": read2,
            "STORE_NORMED2": store2,
            "QUANTIZE2": quant2,
        }
        self._args = (
            streams,
            dst_streams,
            dummy if update is None else update,
            dummy if extra_update is None else extra_update,
            dummy if write_logit is None else write_logit,
            dummy if retention_logit is None else retention_logit,
            dummy if read_logit1 is None else read_logit1,
            dummy if weight1 is None else weight1,
            dummy if out1 is None else out1,
            dummy if q1 is None else q1,
            dummy if scale1 is None else scale1,
            dummy if read_logit2 is None else read_logit2,
            dummy if weight2 is None else weight2,
            dummy if out2 is None else out2,
            dummy if q2 is None else q2,
            dummy if scale2 is None else scale2,
            rows,
            streams.stride(0),
            0 if update is None else update.stride(0),
            0 if extra_update is None else extra_update.stride(0),
            0 if out1 is None else out1.stride(0),
            0 if out2 is None else out2.stride(0),
            float(eps1),
            float(eps2),
            float(max_forget),
        )
        self.compiled = warmup_triton(
            self._kernel,
            self._args,
            self.grid,
            num_warps=self.num_warps,
            **self.options,
        )

    def __call__(self) -> None:
        if self._use_cuda_ext:
            self._ext.launch_wide_residual_step3_bf16(*self._cuda_args)
            return
        launch_triton(
            self._kernel,
            self.compiled,
            self._args,
            self.grid,
            num_warps=self.num_warps,
            **self.options,
        )


class PreparedClampedReLU2:
    """Prepared non-gated tanh-clamped squared-ReLU activation: ``relu(L * tanh(x / L))^2``.

    When ``q_out`` and ``scale_out`` are supplied, fuses dynamic MXFP8 quantization
    (UE8M0 32-element block scales in Blackwell 128x4 swizzled layout) for MXFP8 FFN
    down-projections.
    """

    def __init__(
        self,
        x: torch.Tensor,
        *,
        clamp_scale: float = 16.0,
        out: torch.Tensor | None = None,
        q_out: torch.Tensor | None = None,
        scale_out: torch.Tensor | None = None,
    ) -> None:
        if not x.is_contiguous():
            raise ValueError("PreparedClampedReLU2 requires a contiguous input tensor")
        if clamp_scale <= 0.0:
            raise ValueError(f"clamp_scale must be positive, got {clamp_scale}")
        self.fused_mxfp8 = q_out is not None
        self._use_cuda_ext = False

        if self.fused_mxfp8:
            if x.ndim != 2 or scale_out is None:
                raise ValueError("Fused MXFP8 ClampedReLU2 requires 2D input and scale_out")
            rows, width = x.shape
            if width % 32 != 0:
                raise ValueError(f"Fused MXFP8 ClampedReLU2 requires width % 32 == 0, got {width}")
            padded_rows = _grid_rows(rows, True)
            if x.device.type == "cuda" and x.dtype == torch.bfloat16 and q_out.is_contiguous() and scale_out.is_contiguous():
                major, minor = torch.cuda.get_device_capability(x.device)
                if (major, minor) >= (8, 9):
                    self._use_cuda_ext = True
                    self._ext = _load_wide_residual_cuda_ext(major, minor)
                    scale_cols = ((width // 32 + 3) // 4) * 4
                    self._keepalive = (x, q_out, scale_out)
                    self._cuda_args = (
                        x.data_ptr(),
                        q_out.data_ptr(),
                        scale_out.data_ptr(),
                        rows,
                        padded_rows,
                        width,
                        scale_cols,
                        float(clamp_scale),
                        float(1.0 / clamp_scale),
                    )
                    return

            block_size = triton.next_power_of_2(width)
            self.num_warps = 4 if block_size <= 4096 else 8
            self.grid = (padded_rows, 1, 1)
            self.options = {"WIDTH": width, "BLOCK_SIZE": block_size}
            self._args = (
                x,
                q_out,
                scale_out,
                rows,
                float(clamp_scale),
                float(1.0 / clamp_scale),
            )
            self.compiled = warmup_triton(
                _clamped_relu2_mxfp8_kernel,
                self._args,
                self.grid,
                num_warps=self.num_warps,
                **self.options,
            )
        else:
            if out is None or out.shape != x.shape or not out.is_contiguous():
                raise ValueError("PreparedClampedReLU2 requires a contiguous output matching x")
            num_elements = x.numel()
            if (
                x.device.type == "cuda"
                and x.dtype == torch.bfloat16
                and out.dtype == torch.bfloat16
                and num_elements % 8 == 0
            ):
                major, minor = torch.cuda.get_device_capability(x.device)
                if (major, minor) >= (8, 9):
                    self._use_cuda_ext = True
                    self._ext = _load_wide_residual_cuda_ext(major, minor)
                    self._keepalive = (x, out)
                    self._cuda_args = (
                        x.data_ptr(),
                        out.data_ptr(),
                        num_elements,
                        float(clamp_scale),
                        float(1.0 / clamp_scale),
                    )
                    return

            block_size = 1024
            self.num_warps = 4
            self.grid = (triton.cdiv(num_elements, block_size), 1, 1)
            self.options = {"BLOCK_SIZE": block_size}
            self._args = (
                x,
                out,
                num_elements,
                float(clamp_scale),
                float(1.0 / clamp_scale),
            )
            self.compiled = warmup_triton(
                _clamped_relu2_kernel,
                self._args,
                self.grid,
                num_warps=self.num_warps,
                **self.options,
            )

    def __call__(self) -> None:
        if self._use_cuda_ext:
            if self.fused_mxfp8:
                self._ext.launch_clamped_relu2_mxfp8_bf16(*self._cuda_args)
            else:
                self._ext.launch_clamped_relu2_bf16(*self._cuda_args)
            return
        kernel = _clamped_relu2_mxfp8_kernel if self.fused_mxfp8 else _clamped_relu2_kernel
        launch_triton(
            kernel,
            self.compiled,
            self._args,
            self.grid,
            num_warps=self.num_warps,
            **self.options,
        )
