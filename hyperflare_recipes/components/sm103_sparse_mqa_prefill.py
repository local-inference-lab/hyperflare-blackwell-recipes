# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""SM103 ping-pong ``tcgen05.mma`` FP8 sparse MQA prefill attention.

Provides :class:`PreparedSm103SparseMqaPrefill`, a CUDA-graph-safe operator matching
the ``PreparedFp8SparseMqa`` interface for NemoChonk MQA layers (``n_kv_heads = 1``,
``head_dim = 256``, ``q_heads`` up to ``32``, arbitrary selection width) with optional
fused Blackwell 128x4 swizzled MXFP8 output quantization.

Architecture summary:
- Consumes the 528-byte ``fp8_ds_mla`` paged KV cache layout:
  ``[K0 e4m3 (128 B) | K1 e4m3 (128 B) | V0 e4m3 (128 B) | V1 e4m3 (128 B) | 4 x FP32 scales (16 B)]``.
- Each 384-thread CTA (12 warps, 1 CTA/SM on SM103 ``tcgen05``) partitions all 512
  TMEM columns into two disjoint 256-column slices owned by two independent consumer
  warpgroups (``WG0`` = warps 0..3 for even ``BN = 64`` key tiles, ``WG1`` = warps 4..7
  for odd key tiles) fed by a dedicated 4-warp asynchronous producer warpgroup
  (warps 8..11) through a 5-stage ``BN = 64`` ring buffer (320 KV tokens in flight).
- Each consumer warpgroup performs warp-local softmax reductions and 2-term E4M3
  residual quantization for both ``Q`` and ``P * sV`` without cross-warpgroup barriers,
  launching ``PV0`` and ``PV1`` back-to-back with hardware MN-major transpose on ``V``
  and merging even/odd online-softmax accumulators once in the epilogue.
- Decode-sized batches (``rows <= 128``) dispatch a split-K schedule paired with an
  LSE merge kernel to saturate all 152 GB300 SMs.
"""

from __future__ import annotations

from functools import lru_cache
import hashlib
import os
from pathlib import Path

import torch

FP8_MQA_ROW_BYTES = 528
_HEAD_DIM = 256
_SPLIT_ROWS = 128


def _swizzled_mxfp8_scale_shape(rows: int, cols: int) -> tuple[int, int]:
    """Return padded ``[padded_rows, padded_scale_cols]`` for Blackwell 128x4 MMA scales."""
    if cols % 32 != 0:
        raise ValueError(f"MXFP8 block quantization requires cols divisible by 32, got {cols}")
    padded_rows = ((rows + 127) // 128) * 128
    scale_cols = ((cols // 32 + 3) // 4) * 4
    return padded_rows, scale_cols


def _next_pow2(n: int) -> int:
    p = 1
    while p < n:
        p <<= 1
    return p


def sm103_mqa_splits_for(rows: int) -> int:
    """Return the split-K factor per query row for decode-sized batches on SM103."""
    if not 0 < rows <= _SPLIT_ROWS:
        return 1
    return max(2, 256 // _next_pow2(max(rows, 4)))


_SM103_SPARSE_MQA_CUDA_SRC = r"""
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cmath>

namespace {

constexpr int ROW_BYTES = 528;
constexpr int HEAD_DIM = 256;
constexpr int HALF_DIM = 128;
constexpr int BN = 64;
constexpr int STAGES = 5;
constexpr int PROD_WARPS = 4;
constexpr int TOKENS_PER_WARP = BN / PROD_WARPS;  // 16

__device__ __forceinline__ uint32_t smem_u32(const void* p) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ void cp_async_cg_16_full(uint32_t smem_addr, const void* gmem_ptr) {
    asm volatile(
        "cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n"
        :: "r"(smem_addr), "l"(gmem_ptr)
    );
}

__device__ __forceinline__ void cp_async_cg_16(uint32_t smem_addr, const void* gmem_ptr, int src_bytes) {
    asm volatile(
        "cp.async.cg.shared.global.L2::128B [%0], [%1], 16, %2;\n"
        :: "r"(smem_addr), "l"(gmem_ptr), "r"(src_bytes)
    );
}

__device__ __forceinline__ void cp_async_mbar_arrive(uint64_t* bar) {
    asm volatile(
        "cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n"
        :: "r"(smem_u32(bar)) : "memory"
    );
}

__device__ __forceinline__ void mbar_init(uint64_t* bar, uint32_t count) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(smem_u32(bar)), "r"(count) : "memory");
}

__device__ __forceinline__ void mbar_arrive(uint64_t* bar) {
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(smem_u32(bar)) : "memory");
}

__device__ __forceinline__ void mbar_wait(uint64_t* bar, uint32_t phase) {
    asm volatile(
        "{\n .reg .pred p;\n SMQA_W_%=:\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra SMQA_W_%=;\n}"
        :: "r"(smem_u32(bar)), "r"(phase)
        : "memory"
    );
}

__device__ __forceinline__ void sync_wg0() {
    asm volatile("bar.sync 1, 128;\n" ::: "memory");
}

__device__ __forceinline__ void sync_wg1() {
    asm volatile("bar.sync 2, 128;\n" ::: "memory");
}

__device__ __forceinline__ void sync_consumers_256() {
    asm volatile("bar.sync 3, 256;\n" ::: "memory");
}

__device__ __forceinline__ void tc_alloc(uint32_t* smem_dst, uint32_t ncols) {
    asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;"
                 :: "r"(smem_u32(smem_dst)), "r"(ncols) : "memory");
    asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;" ::: "memory");
}

__device__ __forceinline__ void tc_dealloc(uint32_t taddr, uint32_t ncols) {
    asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;" :: "r"(taddr), "r"(ncols) : "memory");
}

__device__ __forceinline__ void tc_commit(uint64_t* bar) {
    asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];"
                 :: "r"(smem_u32(bar)) : "memory");
}

__device__ __forceinline__ void tc_fence_after() {
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
}

__device__ __forceinline__ void tc_wait_ld() {
    asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
}

__device__ __forceinline__ void tc_ld_16x256b_x8(uint32_t taddr, uint32_t (&r)[32]) {
    asm volatile(
        "tcgen05.ld.sync.aligned.16x256b.x8.b32 "
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
        "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, [%32];"
        : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]), "=r"(r[4]), "=r"(r[5]), "=r"(r[6]), "=r"(r[7]),
          "=r"(r[8]), "=r"(r[9]), "=r"(r[10]), "=r"(r[11]), "=r"(r[12]), "=r"(r[13]), "=r"(r[14]), "=r"(r[15]),
          "=r"(r[16]), "=r"(r[17]), "=r"(r[18]), "=r"(r[19]), "=r"(r[20]), "=r"(r[21]), "=r"(r[22]), "=r"(r[23]),
          "=r"(r[24]), "=r"(r[25]), "=r"(r[26]), "=r"(r[27]), "=r"(r[28]), "=r"(r[29]), "=r"(r[30]), "=r"(r[31])
        : "r"(taddr)
    );
}

__device__ __forceinline__ uint64_t make_desc_sw128(uint32_t smem_addr) {
    uint64_t d = 0;
    d |= static_cast<uint64_t>((smem_addr >> 4) & 0x3FFFU);
    d |= static_cast<uint64_t>(1024 >> 4) << 32;  // SBO = 1024 B
    d |= static_cast<uint64_t>(1) << 46;
    d |= static_cast<uint64_t>(2) << 61;          // SW128
    return d;
}

__device__ __forceinline__ uint64_t make_desc_sw64(uint32_t smem_addr) {
    uint64_t d = 0;
    d |= static_cast<uint64_t>((smem_addr >> 4) & 0x3FFFU);
    d |= static_cast<uint64_t>(512 >> 4) << 32;   // SBO = 512 B
    d |= static_cast<uint64_t>(1) << 46;
    d |= static_cast<uint64_t>(4) << 61;          // SW64
    return d;
}

__device__ __forceinline__ uint32_t make_idesc_fp8(uint32_t M, uint32_t N, bool b_mn_major) {
    uint32_t d = (1u << 4);  // D = F32, A = E4M3, B = E4M3
    if (b_mn_major) d |= (1u << 16);
    d |= ((N >> 3) & 0x3Fu) << 17;
    d |= ((M >> 4) & 0x1Fu) << 24;
    return d;
}

__device__ __forceinline__ void tc_mma_fp8(
    uint32_t tmem_d,
    uint64_t desc_a,
    uint64_t desc_b,
    uint32_t idesc,
    uint32_t accum
) {
    asm volatile(
        "{\n .reg .pred p;\n setp.ne.b32 p, %4, 0;\n"
        " tcgen05.mma.cta_group::1.kind::f8f6f4 [%0], %1, %2, %3, p;\n}"
        :: "r"(tmem_d), "l"(desc_a), "l"(desc_b), "r"(idesc), "r"(accum)
    );
}

__device__ __forceinline__ uint16_t pack_f32x2_to_e4m3x2(float v0, float v1) {
    uint16_t r;
    asm volatile("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(r) : "f"(v1), "f"(v0));
    return r;
}

__device__ __forceinline__ void unpack_e4m3x2_to_f32x2(uint16_t packed, float& v0, float& v1) {
    uint32_t h2;
    asm volatile("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2) : "h"(packed));
    float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&h2));
    v0 = f2.x;
    v1 = f2.y;
}

__device__ __forceinline__ float quad_max(float v) {
    const uint32_t mask = 0xFu << ((threadIdx.x & 28));
    v = fmaxf(v, __shfl_xor_sync(mask, v, 1));
    v = fmaxf(v, __shfl_xor_sync(mask, v, 2));
    return v;
}

__device__ __forceinline__ float quad_sum(float v) {
    const uint32_t mask = 0xFu << ((threadIdx.x & 28));
    v += __shfl_xor_sync(mask, v, 1);
    v += __shfl_xor_sync(mask, v, 2);
    return v;
}

__device__ __forceinline__ uint8_t compute_ue8m0(float amax) {
    if (amax == 0.0f) return 0u;
    float s = amax * (1.0f / 448.0f);
    uint32_t bits = __float_as_uint(s);
    uint32_t exp = (bits >> 23) & 0xFFu;
    uint32_t mant = bits & 0x7FFFFFu;
    if (mant != 0u && exp < 254u) exp += 1u;
    return static_cast<uint8_t>(exp);
}

__device__ __forceinline__ float ue8m0_inv_scale(uint8_t e8m0) {
    if (e8m0 == 0u) return 0.0f;
    uint32_t inv_exp = (e8m0 <= 254u) ? (254u - static_cast<uint32_t>(e8m0)) : 0u;
    if (inv_exp == 0u) return __uint_as_float(0x00400000u);  // 2^-127
    return __uint_as_float(inv_exp << 23);
}

__device__ __forceinline__ int64_t swizzled_sf_offset(int row, int group, int width_groups) {
    int64_t row_tile = row >> 7;
    int64_t col_tile = group >> 2;
    int64_t row_in_tile = row & 127;
    int64_t row_block = row_in_tile & 31;
    int64_t row_sub = row_in_tile >> 5;
    int64_t col_sub = group & 3;
    int64_t num_col_tiles = (width_groups + 3) >> 2;
    return ((row_tile * num_col_tiles + col_tile) * 32 + row_block) * 16 + row_sub * 4 + col_sub;
}

// 5-stage BN=64 ping-pong SMEM layout (~203 KiB <= 227 KiB SM103 opt-in limit).
// Dynamic shared memory base on SM103 is 1024-byte aligned, preserving SW128/SW64 alignment.
struct PingPongSt5Smem {
    uint8_t sKV[STAGES][4][BN][128];   // 5 * 32 KiB = 163,840 B (sKV[0] reused for epilogue merge)
    uint8_t sQ0[64][128];              // 8,192 B (SW128)
    uint8_t sQ1[64][128];              // 8,192 B (SW128)
    uint8_t sW[2][2][64][64];          // 2 WGs x {W0, W1} x 4 KiB = 16,384 B (SW64)
    float4 sScales[STAGES][BN];        // 5 * 1,024 B = 5,120 B (sScales[0] reused for merge m/l)
    float2 sQScales[2][32];            // 512 B: [half][head] = (s_hi, s_lo)
    uint32_t sValid[STAGES][4];        // 80 B: 16-bit valid mask per producer warp
    uint64_t mbar_kv_ready[STAGES];    // 40 B
    uint64_t mbar_kv_free[STAGES];     // 40 B
    uint64_t mbar_qk[2];               // 16 B
    uint64_t mbar_pv[2];               // 16 B
    uint32_t tmem_base;
};
static_assert(sizeof(PingPongSt5Smem) <= 232448, "PingPongSt5Smem exceeds SM103 opt-in shared memory");

__device__ __forceinline__ void load_and_quantize_q_half(
    const __nv_bfloat16* __restrict__ q_row,
    int head,
    int q_heads,
    int half_idx,
    int r_hi,
    int r_lo,
    int t,
    float scale_log2,
    uint8_t (&sQ_half)[64][128],
    float2 (&sQScales_half)[32]
) {
    if (head < q_heads) {
        const __nv_bfloat16* q_ptr = q_row + head * HEAD_DIM + half_idx * HALF_DIM;
        float vals[32];
        float amax = 0.0f;
        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            const uint2 raw = *reinterpret_cast<const uint2*>(q_ptr + c * 16 + t * 4);
            const __nv_bfloat162 b0 = *reinterpret_cast<const __nv_bfloat162*>(&raw.x);
            const __nv_bfloat162 b1 = *reinterpret_cast<const __nv_bfloat162*>(&raw.y);
            float f0 = __bfloat162float(b0.x) * scale_log2;
            float f1 = __bfloat162float(b0.y) * scale_log2;
            float f2 = __bfloat162float(b1.x) * scale_log2;
            float f3 = __bfloat162float(b1.y) * scale_log2;
            vals[c * 4 + 0] = f0;
            vals[c * 4 + 1] = f1;
            vals[c * 4 + 2] = f2;
            vals[c * 4 + 3] = f3;
            amax = fmaxf(amax, fmaxf(fmaxf(fabsf(f0), fabsf(f1)), fmaxf(fabsf(f2), fabsf(f3))));
        }
        amax = quad_max(amax);
        const float s_hi = (amax > 0.0f) ? (amax * (1.0f / 448.0f)) : 0.0f;
        const float inv_hi = (amax > 0.0f) ? (448.0f / amax) : 0.0f;

        float rmax = 0.0f;
        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            uint16_t p0 = pack_f32x2_to_e4m3x2(vals[c * 4 + 0] * inv_hi, vals[c * 4 + 1] * inv_hi);
            uint16_t p1 = pack_f32x2_to_e4m3x2(vals[c * 4 + 2] * inv_hi, vals[c * 4 + 3] * inv_hi);
            uint32_t packed = static_cast<uint32_t>(p0) | (static_cast<uint32_t>(p1) << 16);
            int sw_c = c ^ (r_hi & 7);
            *reinterpret_cast<uint32_t*>(&sQ_half[r_hi][sw_c * 16 + t * 4]) = packed;
            float u0, u1, u2, u3;
            unpack_e4m3x2_to_f32x2(p0, u0, u1);
            unpack_e4m3x2_to_f32x2(p1, u2, u3);
            vals[c * 4 + 0] -= u0 * s_hi;
            vals[c * 4 + 1] -= u1 * s_hi;
            vals[c * 4 + 2] -= u2 * s_hi;
            vals[c * 4 + 3] -= u3 * s_hi;
            rmax = fmaxf(
                rmax,
                fmaxf(
                    fmaxf(fabsf(vals[c * 4 + 0]), fabsf(vals[c * 4 + 1])),
                    fmaxf(fabsf(vals[c * 4 + 2]), fabsf(vals[c * 4 + 3]))
                )
            );
        }
        rmax = quad_max(rmax);
        const float s_lo = (rmax > 0.0f) ? (rmax * (1.0f / 448.0f)) : 0.0f;
        const float inv_lo = (rmax > 0.0f) ? (448.0f / rmax) : 0.0f;
        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            uint16_t p0 = pack_f32x2_to_e4m3x2(vals[c * 4 + 0] * inv_lo, vals[c * 4 + 1] * inv_lo);
            uint16_t p1 = pack_f32x2_to_e4m3x2(vals[c * 4 + 2] * inv_lo, vals[c * 4 + 3] * inv_lo);
            uint32_t packed = static_cast<uint32_t>(p0) | (static_cast<uint32_t>(p1) << 16);
            int sw_c = c ^ (r_lo & 7);
            *reinterpret_cast<uint32_t*>(&sQ_half[r_lo][sw_c * 16 + t * 4]) = packed;
        }
        if (t == 0) {
            sQScales_half[head] = make_float2(s_hi, s_lo);
        }
    } else {
        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            *reinterpret_cast<uint32_t*>(&sQ_half[r_hi][c * 16 + t * 4]) = 0u;
            *reinterpret_cast<uint32_t*>(&sQ_half[r_lo][c * 16 + t * 4]) = 0u;
        }
        if (t == 0) {
            sQScales_half[head] = make_float2(0.0f, 0.0f);
        }
    }
}

template <bool QUANTIZE_OUT>
__device__ __forceinline__ void store_half_epilogue(
    const float (&acc_half)[32],
    float inv_l,
    int row,
    int head,
    int half_idx,
    int t,
    int q_heads,
    __nv_bfloat16* __restrict__ o_row,
    uint8_t* __restrict__ out_fp8,
    uint8_t* __restrict__ out_sf,
    int64_t out_fp8_row_stride
) {
    __nv_bfloat16* h_base = o_row + head * HEAD_DIM + half_idx * HALF_DIM;
    #pragma unroll
    for (int g = 0; g < 4; ++g) {
        float yf[8];
        float amax = 0.0f;
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            const int blk = g * 4 + b;
            const __nv_bfloat16 bf0 = __float2bfloat16(acc_half[2 * blk + 0] * inv_l);
            const __nv_bfloat16 bf1 = __float2bfloat16(acc_half[2 * blk + 1] * inv_l);
            __nv_bfloat162 bf2;
            bf2.x = bf0;
            bf2.y = bf1;
            *reinterpret_cast<__nv_bfloat162*>(h_base + blk * 8 + 2 * t) = bf2;
            if constexpr (QUANTIZE_OUT) {
                float f0 = __bfloat162float(bf0);
                float f1 = __bfloat162float(bf1);
                yf[2 * b + 0] = f0;
                yf[2 * b + 1] = f1;
                amax = fmaxf(amax, fmaxf(fabsf(f0), fabsf(f1)));
            }
        }
        if constexpr (QUANTIZE_OUT) {
            amax = quad_max(amax);
            uint8_t e8m0 = compute_ue8m0(amax);
            float inv_s = ue8m0_inv_scale(e8m0);
            uint8_t* fp8_base = out_fp8 + static_cast<int64_t>(row) * out_fp8_row_stride
                              + head * HEAD_DIM + half_idx * HALF_DIM + g * 32;
            #pragma unroll
            for (int b = 0; b < 4; ++b) {
                float q0 = (inv_s == 0.0f) ? 0.0f : fminf(fmaxf(yf[2 * b + 0] * inv_s, -448.0f), 448.0f);
                float q1 = (inv_s == 0.0f) ? 0.0f : fminf(fmaxf(yf[2 * b + 1] * inv_s, -448.0f), 448.0f);
                *reinterpret_cast<uint16_t*>(fp8_base + b * 8 + 2 * t) = pack_f32x2_to_e4m3x2(q0, q1);
            }
            if (t == 0) {
                int sf_g = head * 8 + half_idx * 4 + g;
                out_sf[swizzled_sf_offset(row, sf_g, q_heads * 8)] = e8m0;
            }
        }
    }
}

template <bool QUANTIZE_OUT, bool SPLIT_K, bool PAGE64>
__global__ void __launch_bounds__(384, 1)
sm103_tcgen05_pingpong_sparse_mqa_kernel(
    const __nv_bfloat16* __restrict__ query,
    const uint8_t* __restrict__ kv_cache,
    const int32_t* __restrict__ selected,
    const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ requests,
    const int32_t* __restrict__ positions,
    __nv_bfloat16* __restrict__ output,
    uint8_t* __restrict__ out_fp8,
    uint8_t* __restrict__ out_sf,
    float* __restrict__ partial_out,
    float* __restrict__ partial_lse,
    int64_t query_row_stride,
    int64_t kv_page_stride,
    int64_t selected_row_stride,
    int64_t table_row_stride,
    int64_t output_row_stride,
    int64_t out_fp8_row_stride,
    int rows,
    int q_heads,
    int width,
    int page_size,
    int table_width,
    int splits,
    float scale_log2
) {
    const int row = static_cast<int>(blockIdx.x);
    const int split = SPLIT_K ? static_cast<int>(blockIdx.y) : 0;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    if constexpr (!SPLIT_K && QUANTIZE_OUT) {
        if (row >= rows) {
            const int width_groups = q_heads * 8;
            for (int g = tid; g < width_groups; g += 384) {
                out_sf[swizzled_sf_offset(row, g, width_groups)] = 0;
            }
            return;
        }
    }

    const int req = __ldg(requests + row);
    const int query_pos = __ldg(positions + row);

    if (req < 0) {
        if constexpr (SPLIT_K) {
            const int64_t partial = static_cast<int64_t>(split) * rows + row;
            float* p_row = partial_out + partial * q_heads * HEAD_DIM;
            for (int idx = tid; idx < q_heads * HEAD_DIM; idx += 384) {
                p_row[idx] = 0.0f;
            }
            if (tid < q_heads) {
                partial_lse[partial * q_heads + tid] = -INFINITY;
            }
        } else {
            __nv_bfloat16* o_row = output + static_cast<int64_t>(row) * output_row_stride;
            for (int idx = tid; idx < q_heads * HEAD_DIM; idx += 384) {
                o_row[idx] = __float2bfloat16(0.0f);
            }
            if constexpr (QUANTIZE_OUT) {
                uint8_t* fp8_row = out_fp8 + static_cast<int64_t>(row) * out_fp8_row_stride;
                for (int idx = tid; idx < q_heads * HEAD_DIM; idx += 384) {
                    fp8_row[idx] = 0;
                }
                const int width_groups = q_heads * 8;
                for (int g = tid; g < width_groups; g += 384) {
                    out_sf[swizzled_sf_offset(row, g, width_groups)] = 0;
                }
            }
        }
        return;
    }

    extern __shared__ uint8_t smem_raw[];
    PingPongSt5Smem& smem = *reinterpret_cast<PingPongSt5Smem*>(smem_raw);

    if (tid == 0) {
        #pragma unroll
        for (int s = 0; s < STAGES; ++s) {
            mbar_init(&smem.mbar_kv_ready[s], 128);
            mbar_init(&smem.mbar_kv_free[s], 1);
        }
        mbar_init(&smem.mbar_qk[0], 1);
        mbar_init(&smem.mbar_qk[1], 1);
        mbar_init(&smem.mbar_pv[0], 1);
        mbar_init(&smem.mbar_pv[1], 1);
    }
    if (warp_id == 0) {
        tc_alloc(&smem.tmem_base, 512);
    }
    __syncthreads();

    const int total_tiles = (width + BN - 1) / BN;
    const int step = SPLIT_K ? splits : 1;
    const int first_tile = SPLIT_K ? split : 0;
    const int my_tiles = (first_tile < total_tiles) ? ((total_tiles - 1 - first_tile) / step + 1) : 0;

    // Producer warpgroup (warps 8..11): 5-stage BN=64 asynchronous cp.async.cg gather.
    if (warp_id >= 8) {
        const int pw = warp_id - 8;
        const int k_base = pw * TOKENS_PER_WARP;
        const int part = lane >> 3;
        const int chunk = lane & 7;
        const int byte_off = part * HALF_DIM + chunk * 16;

        const int32_t* sel_row = selected + static_cast<int64_t>(row) * selected_row_stride;
        const int32_t* bt_row = block_table + static_cast<int64_t>(req) * table_row_stride;
        uint32_t free_phase[STAGES] = {0u, 0u, 0u, 0u, 0u};

        for (int it = 0; it < my_tiles; ++it) {
            const int stage = it % STAGES;
            if (it >= STAGES) {
                mbar_wait(&smem.mbar_kv_free[stage], free_phase[stage]);
                free_phase[stage] ^= 1u;
            }

            const int tile_col_base = (first_tile + it * step) * BN;
            bool valid = false;
            const uint8_t* row_ptr = kv_cache;
            if (lane < TOKENS_PER_WARP) {
                const int col = tile_col_base + k_base + lane;
                const int pos = (col < width) ? __ldg(sel_row + col) : -1;
                if (pos >= 0 && pos <= query_pos) {
                    const int lp = PAGE64 ? (pos >> 6) : (pos / page_size);
                    if (lp < table_width) {
                        const int page = __ldg(bt_row + lp);
                        if (page >= 0) {
                            valid = true;
                            const int off = PAGE64 ? (pos & 63) : (pos - lp * page_size);
                            row_ptr = kv_cache + static_cast<int64_t>(page) * kv_page_stride
                                    + static_cast<int64_t>(off) * ROW_BYTES;
                        }
                    }
                }
            }

            const uint32_t wmask = __ballot_sync(0xffffffffu, valid);
            if (lane == 0) {
                smem.sValid[stage][pw] = wmask;
            }
            if (wmask == 0xFFFFu) {
                if (lane < TOKENS_PER_WARP) {
                    cp_async_cg_16_full(
                        smem_u32(&smem.sScales[stage][k_base + lane]),
                        row_ptr + 512
                    );
                }
                #pragma unroll
                for (int i = 0; i < TOKENS_PER_WARP; ++i) {
                    const uint64_t ptr_u = __shfl_sync(0xffffffffu, reinterpret_cast<uint64_t>(row_ptr), i);
                    const int tok = k_base + i;
                    const int sw_chunk = chunk ^ (tok & 7);
                    cp_async_cg_16_full(
                        smem_u32(&smem.sKV[stage][part][tok][sw_chunk * 16]),
                        reinterpret_cast<const void*>(ptr_u + byte_off)
                    );
                }
            } else if (wmask != 0u) {
                if (lane < TOKENS_PER_WARP) {
                    cp_async_cg_16(
                        smem_u32(&smem.sScales[stage][k_base + lane]),
                        valid ? (row_ptr + 512) : kv_cache,
                        valid ? 16 : 0
                    );
                }
                #pragma unroll
                for (int i = 0; i < TOKENS_PER_WARP; ++i) {
                    const uint64_t ptr_u = __shfl_sync(0xffffffffu, reinterpret_cast<uint64_t>(row_ptr), i);
                    const int is_val = (wmask >> i) & 1;
                    const int tok = k_base + i;
                    const int sw_chunk = chunk ^ (tok & 7);
                    const uint32_t dst = smem_u32(&smem.sKV[stage][part][tok][sw_chunk * 16]);
                    const void* src = is_val
                        ? reinterpret_cast<const void*>(ptr_u + byte_off)
                        : reinterpret_cast<const void*>(kv_cache);
                    cp_async_cg_16(dst, src, is_val ? 16 : 0);
                }
            } else {
                // Zero-fill unused scales and KV slots in case another producer warp in this tile has valid keys.
                if (lane < TOKENS_PER_WARP) {
                    cp_async_cg_16(smem_u32(&smem.sScales[stage][k_base + lane]), kv_cache, 0);
                }
                #pragma unroll
                for (int i = 0; i < TOKENS_PER_WARP; ++i) {
                    const int tok = k_base + i;
                    const int sw_chunk = chunk ^ (tok & 7);
                    cp_async_cg_16(smem_u32(&smem.sKV[stage][part][tok][sw_chunk * 16]), kv_cache, 0);
                }
            }
            cp_async_mbar_arrive(&smem.mbar_kv_ready[stage]);
        }
        return;
    }

    // Dual ping-pong consumer warpgroups (WG0: even tiles, WG1: odd tiles).
    const int wg = tid >> 7;
    const int lw = (tid >> 5) & 3;
    const int group = lane >> 2;
    const int t = lane & 3;
    const int head = lw * 8 + group;
    const int r_hi = lw * 16 + group;
    const int r_lo = r_hi + 8;
    const bool head_active = (head < q_heads);
    const bool warp_active = (lw * 8 < q_heads);

    const uint32_t tbase = smem.tmem_base + static_cast<uint32_t>(wg * 256);
    const uint32_t trow = (static_cast<uint32_t>(lw * 32) << 16);
    const uint32_t idesc_qk = make_idesc_fp8(64, 64, false);
    const uint32_t idesc_pv = make_idesc_fp8(64, 128, true);

    const __nv_bfloat16* q_row = query + static_cast<int64_t>(row) * query_row_stride;
    if (wg == 0) {
        load_and_quantize_q_half(q_row, head, q_heads, 0, r_hi, r_lo, t, scale_log2, smem.sQ0, smem.sQScales[0]);
    } else {
        load_and_quantize_q_half(q_row, head, q_heads, 1, r_hi, r_lo, t, scale_log2, smem.sQ1, smem.sQScales[1]);
    }

    if (!head_active) {
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            *reinterpret_cast<uint32_t*>(&smem.sW[wg][0][r_hi][c * 16 + 4 * t]) = 0u;
            *reinterpret_cast<uint32_t*>(&smem.sW[wg][0][r_lo][c * 16 + 4 * t]) = 0u;
            *reinterpret_cast<uint32_t*>(&smem.sW[wg][1][r_hi][c * 16 + 4 * t]) = 0u;
            *reinterpret_cast<uint32_t*>(&smem.sW[wg][1][r_lo][c * 16 + 4 * t]) = 0u;
        }
    }
    sync_consumers_256();
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");

    const float sq0_hi = smem.sQScales[0][head].x;
    const float sq0_lo = smem.sQScales[0][head].y;
    const float sq1_hi = smem.sQScales[1][head].x;
    const float sq1_lo = smem.sQScales[1][head].y;

    float m_state = -1.0e30f;
    float l_state = 0.0f;
    float acc0[32];
    float acc1[32];
    #pragma unroll
    for (int i = 0; i < 32; ++i) {
        acc0[i] = 0.0f;
        acc1[i] = 0.0f;
    }

    uint32_t ph_qk = 0u;
    uint32_t ph_pv = 0u;

    for (int it = wg; it < my_tiles; it += 2) {
        const int st = it % STAGES;
        const uint32_t pass_parity = static_cast<uint32_t>((it / STAGES) & 1);
        mbar_wait(&smem.mbar_kv_ready[st], pass_parity);

        const uint64_t valid_mask =
            static_cast<uint64_t>(smem.sValid[st][0])
            | (static_cast<uint64_t>(smem.sValid[st][1]) << 16)
            | (static_cast<uint64_t>(smem.sValid[st][2]) << 32)
            | (static_cast<uint64_t>(smem.sValid[st][3]) << 48);

        if (valid_mask == 0ULL) {
            if (wg == 0) sync_wg0();
            else         sync_wg1();
            if ((tid & 127) == 0) {
                mbar_arrive(&smem.mbar_kv_free[st]);
            }
            continue;
        }

        if ((tid & 127) == 0) {
            const uint32_t qa0 = smem_u32(smem.sQ0);
            const uint32_t qa1 = smem_u32(smem.sQ1);
            const uint32_t kb0 = smem_u32(smem.sKV[st][0]);
            const uint32_t kb1 = smem_u32(smem.sKV[st][1]);
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                tc_mma_fp8(tbase + 0,  make_desc_sw128(qa0 + ks * 32), make_desc_sw128(kb0 + ks * 32), idesc_qk, ks == 0 ? 0u : 1u);
                tc_mma_fp8(tbase + 64, make_desc_sw128(qa1 + ks * 32), make_desc_sw128(kb1 + ks * 32), idesc_qk, ks == 0 ? 0u : 1u);
            }
            tc_commit(&smem.mbar_qk[wg]);
        }

        mbar_wait(&smem.mbar_qk[wg], ph_qk);
        ph_qk ^= 1u;
        tc_fence_after();

        float alpha = 1.0f;
        float sw0_hi = 0.0f, sw0_lo = 0.0f;
        float sw1_hi = 0.0f, sw1_lo = 0.0f;

        if (warp_active) {
            const bool all_valid = (valid_mask == ~0ULL);
            float scores[16];
            {
                uint32_t d[32];
                tc_ld_16x256b_x8(tbase + trow + 0, d);
                tc_wait_ld();
                #pragma unroll
                for (int b = 0; b < 8; ++b) {
                    const int k0 = b * 8 + 2 * t;
                    const float sK0_0 = smem.sScales[st][k0].x;
                    const float sK0_1 = smem.sScales[st][k0 + 1].x;
                    scores[2 * b + 0] = (__uint_as_float(d[4 * b + 0]) * sq0_hi + __uint_as_float(d[4 * b + 2]) * sq0_lo) * sK0_0;
                    scores[2 * b + 1] = (__uint_as_float(d[4 * b + 1]) * sq0_hi + __uint_as_float(d[4 * b + 3]) * sq0_lo) * sK0_1;
                }
            }
            float mp = -1.0e30f;
            {
                uint32_t d[32];
                tc_ld_16x256b_x8(tbase + trow + 64, d);
                tc_wait_ld();
                #pragma unroll
                for (int b = 0; b < 8; ++b) {
                    const int k0 = b * 8 + 2 * t;
                    const float sK1_0 = smem.sScales[st][k0].y;
                    const float sK1_1 = smem.sScales[st][k0 + 1].y;
                    const float s0 = scores[2 * b + 0] + (__uint_as_float(d[4 * b + 0]) * sq1_hi + __uint_as_float(d[4 * b + 2]) * sq1_lo) * sK1_0;
                    const float s1 = scores[2 * b + 1] + (__uint_as_float(d[4 * b + 1]) * sq1_hi + __uint_as_float(d[4 * b + 3]) * sq1_lo) * sK1_1;
                    scores[2 * b + 0] = s0;
                    scores[2 * b + 1] = s1;
                    mp = fmaxf(mp, fmaxf(s0, s1));
                }
                if (!all_valid) {
                    mp = -1.0e30f;
                    #pragma unroll
                    for (int b = 0; b < 8; ++b) {
                        const int k0 = b * 8 + 2 * t;
                        if (((valid_mask >> k0) & 1ULL) == 0ULL)       scores[2 * b + 0] = -1.0e30f;
                        if (((valid_mask >> (k0 + 1)) & 1ULL) == 0ULL) scores[2 * b + 1] = -1.0e30f;
                        mp = fmaxf(mp, fmaxf(scores[2 * b + 0], scores[2 * b + 1]));
                    }
                }
            }

            {
                const float m_tile = quad_max(mp);
                const float m_new = (l_state > 0.0f) ? fmaxf(m_state, m_tile) : m_tile;
                alpha = (l_state > 0.0f) ? exp2f(m_state - m_new) : 0.0f;
                m_state = m_new;

                float w0[16];
                float w1[16];
                float lp = 0.0f;
                float w0m = 0.0f;
                float w1m = 0.0f;
                #pragma unroll
                for (int b = 0; b < 8; ++b) {
                    const int k0 = b * 8 + 2 * t;
                    // Masked entries have scores == -1e30f, so exp2f(-1e30f - m_new) flushes to 0.0f.
                    const float e0 = exp2f(scores[2 * b + 0] - m_new);
                    const float e1 = exp2f(scores[2 * b + 1] - m_new);
                    lp += e0 + e1;
                    const float2 sv0 = *reinterpret_cast<const float2*>(&smem.sScales[st][k0].z);
                    const float2 sv1 = *reinterpret_cast<const float2*>(&smem.sScales[st][k0 + 1].z);
                    float v00 = e0 * sv0.x, v01 = e1 * sv1.x;
                    float v10 = e0 * sv0.y, v11 = e1 * sv1.y;
                    w0[2 * b + 0] = v00;
                    w0[2 * b + 1] = v01;
                    w1[2 * b + 0] = v10;
                    w1[2 * b + 1] = v11;
                    w0m = fmaxf(w0m, fmaxf(v00, v01));
                    w1m = fmaxf(w1m, fmaxf(v10, v11));
                }
                l_state = l_state * alpha + quad_sum(lp);
                w0m = quad_max(w0m);
                w1m = quad_max(w1m);

                sw0_hi = (w0m > 0.0f) ? (w0m * (1.0f / 448.0f)) : 0.0f;
                sw1_hi = (w1m > 0.0f) ? (w1m * (1.0f / 448.0f)) : 0.0f;
                const float inv0 = (w0m > 0.0f) ? (448.0f / w0m) : 0.0f;
                const float inv1 = (w1m > 0.0f) ? (448.0f / w1m) : 0.0f;

                float rw0m = 0.0f;
                float rw1m = 0.0f;
                #pragma unroll
                for (int b = 0; b < 8; ++b) {
                    const int chunk = b >> 1;
                    const int bo = (b & 1) * 8 + 2 * t;
                    const int sw_hi = chunk ^ ((r_hi >> 1) & 3);
                    uint16_t p0 = pack_f32x2_to_e4m3x2(w0[2 * b + 0] * inv0, w0[2 * b + 1] * inv0);
                    uint16_t p1 = pack_f32x2_to_e4m3x2(w1[2 * b + 0] * inv1, w1[2 * b + 1] * inv1);
                    *reinterpret_cast<uint16_t*>(&smem.sW[wg][0][r_hi][sw_hi * 16 + bo]) = p0;
                    *reinterpret_cast<uint16_t*>(&smem.sW[wg][1][r_hi][sw_hi * 16 + bo]) = p1;
                    float u0, u1;
                    unpack_e4m3x2_to_f32x2(p0, u0, u1);
                    w0[2 * b + 0] -= u0 * sw0_hi;
                    w0[2 * b + 1] -= u1 * sw0_hi;
                    rw0m = fmaxf(rw0m, fmaxf(fabsf(w0[2 * b + 0]), fabsf(w0[2 * b + 1])));
                    unpack_e4m3x2_to_f32x2(p1, u0, u1);
                    w1[2 * b + 0] -= u0 * sw1_hi;
                    w1[2 * b + 1] -= u1 * sw1_hi;
                    rw1m = fmaxf(rw1m, fmaxf(fabsf(w1[2 * b + 0]), fabsf(w1[2 * b + 1])));
                }
                rw0m = quad_max(rw0m);
                rw1m = quad_max(rw1m);
                sw0_lo = (rw0m > 0.0f) ? (rw0m * (1.0f / 448.0f)) : 0.0f;
                sw1_lo = (rw1m > 0.0f) ? (rw1m * (1.0f / 448.0f)) : 0.0f;
                const float inv0_lo = (rw0m > 0.0f) ? (448.0f / rw0m) : 0.0f;
                const float inv1_lo = (rw1m > 0.0f) ? (448.0f / rw1m) : 0.0f;
                #pragma unroll
                for (int b = 0; b < 8; ++b) {
                    const int chunk = b >> 1;
                    const int bo = (b & 1) * 8 + 2 * t;
                    const int sw_lo = chunk ^ ((r_lo >> 1) & 3);
                    *reinterpret_cast<uint16_t*>(&smem.sW[wg][0][r_lo][sw_lo * 16 + bo]) =
                        pack_f32x2_to_e4m3x2(w0[2 * b + 0] * inv0_lo, w0[2 * b + 1] * inv0_lo);
                    *reinterpret_cast<uint16_t*>(&smem.sW[wg][1][r_lo][sw_lo * 16 + bo]) =
                        pack_f32x2_to_e4m3x2(w1[2 * b + 0] * inv1_lo, w1[2 * b + 1] * inv1_lo);
                }
            }
        }

        if (wg == 0) sync_wg0();
        else         sync_wg1();
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");

        if ((tid & 127) == 0) {
            const uint32_t wa0 = smem_u32(smem.sW[wg][0]);
            const uint32_t wa1 = smem_u32(smem.sW[wg][1]);
            const uint32_t vb0 = smem_u32(smem.sKV[st][2]);
            const uint32_t vb1 = smem_u32(smem.sKV[st][3]);
            #pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                tc_mma_fp8(tbase + 0,   make_desc_sw64(wa0 + ks * 32), make_desc_sw128(vb0 + ks * 4096), idesc_pv, ks == 0 ? 0u : 1u);
                tc_mma_fp8(tbase + 128, make_desc_sw64(wa1 + ks * 32), make_desc_sw128(vb1 + ks * 4096), idesc_pv, ks == 0 ? 0u : 1u);
            }
            tc_commit(&smem.mbar_pv[wg]);
            tc_commit(&smem.mbar_kv_free[st]);
        }

        mbar_wait(&smem.mbar_pv[wg], ph_pv);
        ph_pv ^= 1u;
        tc_fence_after();

        if (warp_active) {
            #pragma unroll
            for (int half = 0; half < 2; ++half) {
                float* a_ptr = (half == 0) ? acc0 : acc1;
                const float sh = (half == 0) ? sw0_hi : sw1_hi;
                const float sl = (half == 0) ? sw0_lo : sw1_lo;
                #pragma unroll
                for (int c = 0; c < 2; ++c) {
                    uint32_t pv[32];
                    tc_ld_16x256b_x8(tbase + half * 128 + c * 64 + trow, pv);
                    tc_wait_ld();
                    #pragma unroll
                    for (int b = 0; b < 8; ++b) {
                        a_ptr[c * 16 + 2 * b + 0] = a_ptr[c * 16 + 2 * b + 0] * alpha
                            + __uint_as_float(pv[4 * b + 0]) * sh
                            + __uint_as_float(pv[4 * b + 2]) * sl;
                        a_ptr[c * 16 + 2 * b + 1] = a_ptr[c * 16 + 2 * b + 1] * alpha
                            + __uint_as_float(pv[4 * b + 1]) * sh
                            + __uint_as_float(pv[4 * b + 3]) * sl;
                    }
                }
            }
        }
    }

    // Wait for both consumer warpgroups to finish using SMEM/TMEM, then deallocate TMEM
    // and reuse sKV[0] (32 KiB) and sScales[0] to merge WG0 (even) and WG1 (odd) states.
    sync_consumers_256();
    if (warp_id == 0) {
        tc_dealloc(smem.tmem_base, 512);
    }

    float* merge_acc = reinterpret_cast<float*>(&smem.sKV[0][0][0][0]);  // [32][256]
    float2* merge_ml = reinterpret_cast<float2*>(&smem.sScales[0][0]);  // [2][32]

    if (head_active) {
        if (t == 0) {
            merge_ml[wg * 32 + head] = make_float2(m_state, l_state);
        }
        // WG0 stages acc1 (d=128..255) for WG1; WG1 stages acc0 (d=0..127) for WG0.
        float* dst_half = merge_acc + head * HEAD_DIM + ((wg == 0) ? HALF_DIM : 0);
        const float* src_arr = (wg == 0) ? acc1 : acc0;
        #pragma unroll
        for (int blk = 0; blk < 16; ++blk) {
            *reinterpret_cast<float2*>(dst_half + blk * 8 + 2 * t) =
                make_float2(src_arr[2 * blk + 0], src_arr[2 * blk + 1]);
        }
    }
    sync_consumers_256();

    if (head_active) {
        const float2 ml0 = merge_ml[head];
        const float2 ml1 = merge_ml[32 + head];
        const bool has0 = (ml0.y > 0.0f);
        const bool has1 = (ml1.y > 0.0f);

        float m_tot = -INFINITY;
        float w0_m = 0.0f;
        float w1_m = 0.0f;
        float l_tot = 0.0f;
        if (has0 && has1) {
            m_tot = fmaxf(ml0.x, ml1.x);
            w0_m = exp2f(ml0.x - m_tot);
            w1_m = exp2f(ml1.x - m_tot);
            l_tot = ml0.y * w0_m + ml1.y * w1_m;
        } else if (has0) {
            m_tot = ml0.x;
            w0_m = 1.0f;
            l_tot = ml0.y;
        } else if (has1) {
            m_tot = ml1.x;
            w1_m = 1.0f;
            l_tot = ml1.y;
        }

        const float inv_l = (l_tot > 0.0f) ? (1.0f / fmaxf(l_tot, 1.0e-20f)) : 0.0f;
        const float* peer_half = merge_acc + head * HEAD_DIM + wg * HALF_DIM;
        float merged[32];
        #pragma unroll
        for (int blk = 0; blk < 16; ++blk) {
            const float2 p = *reinterpret_cast<const float2*>(peer_half + blk * 8 + 2 * t);
            if (wg == 0) {
                merged[2 * blk + 0] = acc0[2 * blk + 0] * w0_m + p.x * w1_m;
                merged[2 * blk + 1] = acc0[2 * blk + 1] * w0_m + p.y * w1_m;
            } else {
                merged[2 * blk + 0] = p.x * w0_m + acc1[2 * blk + 0] * w1_m;
                merged[2 * blk + 1] = p.y * w0_m + acc1[2 * blk + 1] * w1_m;
            }
        }

        if constexpr (SPLIT_K) {
            const int64_t partial = static_cast<int64_t>(split) * rows + row;
            float* p_base = partial_out + (partial * q_heads + head) * HEAD_DIM + wg * HALF_DIM;
            #pragma unroll
            for (int blk = 0; blk < 16; ++blk) {
                *reinterpret_cast<float2*>(p_base + blk * 8 + 2 * t) =
                    make_float2(merged[2 * blk + 0] * inv_l, merged[2 * blk + 1] * inv_l);
            }
            if (wg == 0 && t == 0) {
                partial_lse[partial * q_heads + head] =
                    (l_tot > 0.0f) ? (m_tot + log2f(fmaxf(l_tot, 1.0e-20f))) : -INFINITY;
            }
        } else {
            __nv_bfloat16* o_row = output + static_cast<int64_t>(row) * output_row_stride;
            store_half_epilogue<QUANTIZE_OUT>(
                merged, inv_l, row, head, wg, t, q_heads, o_row, out_fp8, out_sf, out_fp8_row_stride
            );
        }
    }
}

template <bool QUANTIZE_OUT>
__global__ void sm103_merge_mqa_splits_kernel(
    const float* __restrict__ partial_out,
    const float* __restrict__ partial_lse,
    __nv_bfloat16* __restrict__ output,
    uint8_t* __restrict__ out_fp8,
    uint8_t* __restrict__ out_sf,
    int64_t output_row_stride,
    int64_t out_fp8_row_stride,
    int rows,
    int q_heads,
    int splits
) {
    const int row = static_cast<int>(blockIdx.x);
    const int head = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);

    if constexpr (QUANTIZE_OUT) {
        if (row >= rows) {
            if (tid < 8) {
                const int width_groups = q_heads * 8;
                const int g = head * 8 + tid;
                out_sf[swizzled_sf_offset(row, g, width_groups)] = 0;
            }
            return;
        }
    }

    __shared__ float s_weights[64];
    __shared__ float s_inv_denom;
    if (tid == 0) {
        float top = -INFINITY;
        for (int s = 0; s < splits; ++s) {
            float lse = partial_lse[(static_cast<int64_t>(s) * rows + row) * q_heads + head];
            top = fmaxf(top, lse);
        }
        float denom = 0.0f;
        for (int s = 0; s < splits; ++s) {
            float lse = partial_lse[(static_cast<int64_t>(s) * rows + row) * q_heads + head];
            float w = (top > -INFINITY) ? exp2f(lse - top) : 0.0f;
            s_weights[s] = w;
            denom += w;
        }
        s_inv_denom = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
    }
    __syncthreads();

    float acc = 0.0f;
    for (int s = 0; s < splits; ++s) {
        float w = s_weights[s];
        if (w != 0.0f) {
            int64_t p_idx = (static_cast<int64_t>(s) * rows + row) * q_heads + head;
            acc += partial_out[p_idx * HEAD_DIM + tid] * w;
        }
    }
    const __nv_bfloat16 bf = __float2bfloat16(acc * s_inv_denom);
    output[static_cast<int64_t>(row) * output_row_stride + head * HEAD_DIM + tid] = bf;

    if constexpr (QUANTIZE_OUT) {
        const float y = __bfloat162float(bf);
        float amax = fabsf(y);
        #pragma unroll
        for (int off = 16; off >= 1; off >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
        }
        const uint8_t e8m0 = compute_ue8m0(amax);
        const float inv_s = ue8m0_inv_scale(e8m0);
        const float qv = (inv_s == 0.0f) ? 0.0f : fminf(fmaxf(y * inv_s, -448.0f), 448.0f);
        const uint16_t p = pack_f32x2_to_e4m3x2(qv, 0.0f);
        out_fp8[static_cast<int64_t>(row) * out_fp8_row_stride + head * HEAD_DIM + tid] =
            static_cast<uint8_t>(p & 0xFFu);
        if ((tid & 31) == 0) {
            const int g = head * 8 + (tid >> 5);
            out_sf[swizzled_sf_offset(row, g, q_heads * 8)] = e8m0;
        }
    }
}

template <bool QUANTIZE_OUT, bool SPLIT_K, bool PAGE64>
void launch_typed(
    const __nv_bfloat16* query,
    const uint8_t* kv_cache,
    const int32_t* selected,
    const int32_t* block_table,
    const int32_t* requests,
    const int32_t* positions,
    __nv_bfloat16* output,
    uint8_t* out_fp8,
    uint8_t* out_sf,
    float* partial_out,
    float* partial_lse,
    int64_t query_row_stride,
    int64_t kv_page_stride,
    int64_t selected_row_stride,
    int64_t table_row_stride,
    int64_t output_row_stride,
    int64_t out_fp8_row_stride,
    int rows,
    int padded_rows,
    int q_heads,
    int width,
    int page_size,
    int table_width,
    int splits,
    float scale_log2,
    cudaStream_t stream
) {
    constexpr int smem_bytes = static_cast<int>(sizeof(PingPongSt5Smem));
    static bool attr_set = false;
    if (!attr_set) {
        cudaFuncSetAttribute(
            sm103_tcgen05_pingpong_sparse_mqa_kernel<QUANTIZE_OUT, SPLIT_K, PAGE64>,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            smem_bytes
        );
        attr_set = true;
    }
    const int grid_x = (!SPLIT_K && QUANTIZE_OUT) ? padded_rows : rows;
    dim3 grid(grid_x, SPLIT_K ? splits : 1, 1);
    sm103_tcgen05_pingpong_sparse_mqa_kernel<QUANTIZE_OUT, SPLIT_K, PAGE64><<<grid, 384, smem_bytes, stream>>>(
        query, kv_cache, selected, block_table, requests, positions,
        output, out_fp8, out_sf, partial_out, partial_lse,
        query_row_stride, kv_page_stride, selected_row_stride, table_row_stride,
        output_row_stride, out_fp8_row_stride,
        rows, q_heads, width, page_size, table_width, splits, scale_log2
    );
}

void launch_sm103_sparse_mqa(
    torch::Tensor query,
    torch::Tensor kv_cache,
    torch::Tensor selected,
    torch::Tensor block_table,
    torch::Tensor requests,
    torch::Tensor positions,
    torch::Tensor output,
    torch::Tensor out_fp8,
    torch::Tensor out_sf,
    torch::Tensor partial_out,
    torch::Tensor partial_lse,
    int padded_rows,
    int splits,
    bool quantize_out
) {
    const int rows = static_cast<int>(query.size(0));
    const int q_heads = static_cast<int>(query.size(1));
    const int width = static_cast<int>(selected.size(1));
    const int page_size = static_cast<int>(kv_cache.size(1));
    const int table_width = static_cast<int>(block_table.size(1));
    const bool page64 = (page_size == 64);
    const bool split_k = (splits > 1);
    const float scale_log2 = (1.0f / 16.0f) * 1.4426950408889634f;

    auto stream = c10::cuda::getCurrentCUDAStream().stream();

    const __nv_bfloat16* q_ptr = reinterpret_cast<const __nv_bfloat16*>(query.data_ptr());
    const uint8_t* kv_ptr = kv_cache.data_ptr<uint8_t>();
    const int32_t* sel_ptr = selected.data_ptr<int32_t>();
    const int32_t* bt_ptr = block_table.data_ptr<int32_t>();
    const int32_t* req_ptr = requests.data_ptr<int32_t>();
    const int32_t* pos_ptr = positions.data_ptr<int32_t>();
    __nv_bfloat16* out_ptr = reinterpret_cast<__nv_bfloat16*>(output.data_ptr());
    uint8_t* fp8_ptr = quantize_out ? reinterpret_cast<uint8_t*>(out_fp8.data_ptr()) : nullptr;
    uint8_t* sf_ptr = quantize_out ? out_sf.data_ptr<uint8_t>() : nullptr;
    float* p_ptr = split_k ? partial_out.data_ptr<float>() : nullptr;
    float* plse_ptr = split_k ? partial_lse.data_ptr<float>() : nullptr;

    const int64_t q_stride = query.stride(0);
    const int64_t kv_stride = kv_cache.stride(0);
    const int64_t sel_stride = selected.stride(0);
    const int64_t bt_stride = block_table.stride(0);
    const int64_t o_stride = output.stride(0);
    const int64_t fp8_stride = quantize_out ? out_fp8.stride(0) : 0;

    if (!split_k) {
        if (quantize_out) {
            if (page64) {
                launch_typed<true, false, true>(
                    q_ptr, kv_ptr, sel_ptr, bt_ptr, req_ptr, pos_ptr,
                    out_ptr, fp8_ptr, sf_ptr, p_ptr, plse_ptr,
                    q_stride, kv_stride, sel_stride, bt_stride, o_stride, fp8_stride,
                    rows, padded_rows, q_heads, width, page_size, table_width, splits, scale_log2, stream
                );
            } else {
                launch_typed<true, false, false>(
                    q_ptr, kv_ptr, sel_ptr, bt_ptr, req_ptr, pos_ptr,
                    out_ptr, fp8_ptr, sf_ptr, p_ptr, plse_ptr,
                    q_stride, kv_stride, sel_stride, bt_stride, o_stride, fp8_stride,
                    rows, padded_rows, q_heads, width, page_size, table_width, splits, scale_log2, stream
                );
            }
        } else {
            if (page64) {
                launch_typed<false, false, true>(
                    q_ptr, kv_ptr, sel_ptr, bt_ptr, req_ptr, pos_ptr,
                    out_ptr, fp8_ptr, sf_ptr, p_ptr, plse_ptr,
                    q_stride, kv_stride, sel_stride, bt_stride, o_stride, fp8_stride,
                    rows, padded_rows, q_heads, width, page_size, table_width, splits, scale_log2, stream
                );
            } else {
                launch_typed<false, false, false>(
                    q_ptr, kv_ptr, sel_ptr, bt_ptr, req_ptr, pos_ptr,
                    out_ptr, fp8_ptr, sf_ptr, p_ptr, plse_ptr,
                    q_stride, kv_stride, sel_stride, bt_stride, o_stride, fp8_stride,
                    rows, padded_rows, q_heads, width, page_size, table_width, splits, scale_log2, stream
                );
            }
        }
    } else {
        if (page64) {
            launch_typed<false, true, true>(
                q_ptr, kv_ptr, sel_ptr, bt_ptr, req_ptr, pos_ptr,
                out_ptr, fp8_ptr, sf_ptr, p_ptr, plse_ptr,
                q_stride, kv_stride, sel_stride, bt_stride, o_stride, fp8_stride,
                rows, padded_rows, q_heads, width, page_size, table_width, splits, scale_log2, stream
            );
        } else {
            launch_typed<false, true, false>(
                q_ptr, kv_ptr, sel_ptr, bt_ptr, req_ptr, pos_ptr,
                out_ptr, fp8_ptr, sf_ptr, p_ptr, plse_ptr,
                q_stride, kv_stride, sel_stride, bt_stride, o_stride, fp8_stride,
                rows, padded_rows, q_heads, width, page_size, table_width, splits, scale_log2, stream
            );
        }
        const int merge_rows = quantize_out ? padded_rows : rows;
        dim3 merge_grid(merge_rows, q_heads, 1);
        if (quantize_out) {
            sm103_merge_mqa_splits_kernel<true><<<merge_grid, HEAD_DIM, 0, stream>>>(
                p_ptr, plse_ptr, out_ptr, fp8_ptr, sf_ptr, o_stride, fp8_stride, rows, q_heads, splits
            );
        } else {
            sm103_merge_mqa_splits_kernel<false><<<merge_grid, HEAD_DIM, 0, stream>>>(
                p_ptr, plse_ptr, out_ptr, fp8_ptr, sf_ptr, o_stride, fp8_stride, rows, q_heads, splits
            );
        }
    }
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("launch_sm103_sparse_mqa", &launch_sm103_sparse_mqa, "Launch SM103 tcgen05 FP8 sparse MQA prefill kernel");
}
"""


@lru_cache(maxsize=1)
def load_sm103_sparse_mqa_ext():
    """Compile and cache the SM103 ``tcgen05`` sparse MQA CUDA extension."""
    from torch.utils.cpp_extension import load_inline

    src_hash = hashlib.sha256(_SM103_SPARSE_MQA_CUDA_SRC.encode("utf-8")).hexdigest()[:12]
    ext_name = f"sm103_sparse_mqa_prefill_{src_hash}"
    cache_root = Path(os.environ.get("TORCH_EXTENSIONS_DIR", str(Path.home() / ".cache" / "torch_extensions")))
    build_dir = cache_root / ext_name
    build_dir.mkdir(parents=True, exist_ok=True)
    return load_inline(
        name=ext_name,
        cpp_sources="",
        cuda_sources=_SM103_SPARSE_MQA_CUDA_SRC,
        extra_cuda_cflags=[
            "-gencode",
            "arch=compute_103a,code=sm_103a",
            "-O3",
            "--use_fast_math",
            "-std=c++20",
            "--expt-relaxed-constexpr",
        ],
        build_directory=str(build_dir),
        with_cuda=True,
        verbose=False,
    )


class PreparedSm103SparseMqaPrefill:
    """CUDA-graph-safe SM103 FP8 sparse MQA prefill attention operator.

    Binds all tensor arguments at preparation time and executes with zero runtime
    allocations inside :meth:`__call__`. Prefill row counts (``rows > 128``) require
    zero workspace bytes; decode-sized row counts (``rows <= 128``) allocate split-K
    scratch buffers unless caller-provided buffers are passed via ``partial`` and
    ``partial_lse``.
    """

    def __init__(
        self,
        query: torch.Tensor,
        kv_cache: torch.Tensor,
        selected: torch.Tensor,
        block_table: torch.Tensor,
        requests: torch.Tensor,
        positions: torch.Tensor,
        output: torch.Tensor,
        *,
        partial: torch.Tensor | None = None,
        partial_lse: torch.Tensor | None = None,
        out_fp8: torch.Tensor | None = None,
        out_sf: torch.Tensor | None = None,
    ) -> None:
        if query.ndim != 3 or query.shape[2] != _HEAD_DIM or query.dtype != torch.bfloat16:
            raise ValueError(f"Expected BF16 query [rows, q_heads, {_HEAD_DIM}]")
        rows, q_heads, dim = query.shape
        if not 1 <= q_heads <= 32:
            raise ValueError(f"Supported q_heads range is [1, 32], got {q_heads}")
        if output.shape != query.shape or output.dtype != torch.bfloat16 or output.device != query.device:
            raise ValueError(f"Expected BF16 output [{rows}, {q_heads}, {dim}] on query.device")
        if query.stride()[1:] != (dim, 1) or output.stride()[1:] != (dim, 1):
            raise ValueError("query and output must have contiguous inner [q_heads, 256] dimensions")
        if kv_cache.ndim != 3 or kv_cache.dtype != torch.uint8 or kv_cache.shape[2] != FP8_MQA_ROW_BYTES:
            raise ValueError(f"Expected uint8 kv_cache [pages, page_size, {FP8_MQA_ROW_BYTES}]")
        if kv_cache.stride()[1:] != (FP8_MQA_ROW_BYTES, 1):
            raise ValueError("kv_cache must be contiguous across [page_size, 528]")
        if selected.ndim != 2 or selected.shape[0] != rows or selected.dtype != torch.int32 or selected.stride(1) != 1:
            raise ValueError(f"Expected contiguous-inner int32 selected [{rows}, topk]")
        if block_table.ndim != 2 or block_table.dtype != torch.int32 or block_table.stride(1) != 1:
            raise ValueError("Expected contiguous-inner int32 block_table [reqs, width]")
        if requests.shape != (rows,) or requests.dtype != torch.int32 or not requests.is_contiguous():
            raise ValueError(f"Expected contiguous int32 requests [{rows}]")
        if positions.shape != (rows,) or positions.dtype != torch.int32 or not positions.is_contiguous():
            raise ValueError(f"Expected contiguous int32 positions [{rows}]")

        device = query.device
        quantize_out = out_fp8 is not None or out_sf is not None
        if quantize_out:
            if out_fp8 is None or out_sf is None:
                raise ValueError("out_fp8 and out_sf must both be provided when fusing MXFP8 quantization")
            expected_cols = q_heads * dim
            if out_fp8.dtype != torch.float8_e4m3fn or out_fp8.device != device:
                raise ValueError("out_fp8 must be a float8_e4m3fn tensor on query.device")
            if out_fp8.shape not in ((rows, expected_cols), (rows, q_heads, dim)) or not out_fp8.is_contiguous():
                raise ValueError(
                    f"out_fp8 must be contiguous [{rows}, {expected_cols}] or [{rows}, {q_heads}, {dim}]"
                )
            exp_sf_shape = _swizzled_mxfp8_scale_shape(rows, expected_cols)
            if out_sf.dtype != torch.uint8 or out_sf.device != device or out_sf.numel() < exp_sf_shape[0] * exp_sf_shape[1]:
                raise ValueError(f"out_sf must hold uint8 shape {exp_sf_shape} on query.device")
            self._out_fp8 = out_fp8.view(rows, expected_cols)
            self._out_sf = out_sf.view(-1)
            self._padded_rows = exp_sf_shape[0]
        else:
            self._out_fp8 = torch.empty((1,), dtype=torch.float8_e4m3fn, device=device)
            self._out_sf = torch.empty((1,), dtype=torch.uint8, device=device)
            self._padded_rows = rows

        self.splits = sm103_mqa_splits_for(rows)
        self.quantize_out = quantize_out

        self._query = query
        self._kv_cache = kv_cache
        self._selected = selected
        self._block_table = block_table
        self._requests = requests
        self._positions = positions
        self._output = output

        if self.splits > 1:
            if partial is None:
                partial = torch.empty((self.splits * rows, q_heads, dim), dtype=torch.float32, device=device)
            if partial_lse is None:
                partial_lse = torch.empty((self.splits * rows, q_heads), dtype=torch.float32, device=device)
            self.partial = partial
            self.partial_lse = partial_lse
            self.workspace_bytes = partial.nbytes + partial_lse.nbytes
        else:
            self.partial = torch.empty((1,), dtype=torch.float32, device=device)
            self.partial_lse = torch.empty((1,), dtype=torch.float32, device=device)
            self.workspace_bytes = 0

        self._ext = load_sm103_sparse_mqa_ext()

    def __call__(self) -> None:
        self._ext.launch_sm103_sparse_mqa(
            self._query,
            self._kv_cache,
            self._selected,
            self._block_table,
            self._requests,
            self._positions,
            self._output,
            self._out_fp8,
            self._out_sf,
            self.partial,
            self.partial_lse,
            self._padded_rows,
            self.splits,
            self.quantize_out,
        )
