// SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
// SPDX-License-Identifier: Apache-2.0
//
// Fused EXL3 MUL1 trellis decode GEMV + inline Hadamard-128 post-epilogue
// (3.0 / 3.5 / 4.0 / 5.0 / 6.0 bpw) for SM120a / SM121a.
//
// Design:
// - Zero dynamic SMEM: pre-rotated FP16 activations x_rot are read via __ldg
//   (fits in SM L1 and <0.2% of GB10 24 MiB L2), removing the K=19968 39 KiB
//   SMEM occupancy cliff that forced 1 CTA/SM on o_proj/mlp_down (52 CTAs on
//   48 SMs).
// - Dedicated warp-shuffle fast path for 4.0 bpw (HALF_BITS=8): each 16x16
//   tile is exactly 32 uint32 words (1 coalesced word per lane). Neighbors
//   exchange via __shfl_sync + __funnelshift_r with zero sm_t SMEM, zero
//   __syncwarp() barriers, zero bit-descriptor arithmetic, and one-tile
//   register prefetch using ld.global.cs.u32.
// - Factored MUL1 register decode using dp4a.u32.u32 with k_inv and k_bias
//   deferred outside the K-loop (exact algebra matching exl3.py
//   mul1_codebook_lut: (bsum + 1024) * half(0x1EEE) + half(0xC931)).
// - Inline fwht128_warp * svh -> BF16 epilogue eliminates intermediate
//   gemm_output, output_f16, and cross-CTA split-K c_tmp DRAM round-trips.

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>

__device__ __forceinline__ uint4 mg_exl3_ld_cs_u4(const uint4* ptr) {
    uint4 v;
    asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(ptr));
    return v;
}

__device__ __forceinline__ uint32_t mg_exl3_ld_cs_u32(const uint32_t* ptr) {
    uint32_t v;
    asm volatile("ld.global.cs.u32 %0, [%1];"
                 : "=r"(v) : "l"(ptr));
    return v;
}

__device__ __forceinline__ float mg_exl3_mul1_bsum(uint32_t state) {
    const uint32_t prod = (state & 0xFFFFu) * 0x83DCD12Du;
    uint32_t bsum;
    asm("dp4a.u32.u32 %0, %1, 0x01010101, 0;" : "=r"(bsum) : "r"(prod));
    return static_cast<float>(bsum);
}

__device__ __forceinline__ void mg_exl3_gemv_fwht128_warp(float v[4]) {
    const float a0 = v[0] + v[1];
    const float a1 = v[0] - v[1];
    const float a2 = v[2] + v[3];
    const float a3 = v[2] - v[3];
    v[0] = a0 + a2;
    v[1] = a1 + a3;
    v[2] = a0 - a2;
    v[3] = a1 - a3;
    const int lane = threadIdx.x & 31;
    #pragma unroll
    for (int mask = 1; mask < 32; mask <<= 1) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float other = __shfl_xor_sync(0xffffffffu, v[i], mask);
            v[i] = (lane & mask) ? (other - v[i]) : (v[i] + other);
        }
    }
    constexpr float kInvSqrt128 = 0.08838834764831845f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        v[i] *= kInvSqrt128;
    }
}

template <int HALF_BITS, int J>
__device__ __forceinline__ uint32_t mg_exl3_read_state(
    const uint32_t* __restrict__ sm_warp, int lane)
{
    constexpr int WIDTH_U32 = 4 * HALF_BITS;
    const int idx = lane * 8 + J;
    int end_bit;
    if constexpr ((HALF_BITS & 1) == 1) {
        constexpr int ka = HALF_BITS / 2;
        const int pair = idx >> 1;
        end_bit = ((idx & 1) == 0 ? (pair * HALF_BITS + ka) : ((pair + 1) * HALF_BITS))
                  + 128 * HALF_BITS;
    } else {
        constexpr int bits = HALF_BITS / 2;
        end_bit = (idx + 257) * bits;
    }
    const int start_bit = end_bit - 16;
    const int lw_raw = (end_bit - 1) >> 5;
    const int fw_raw = start_bit >> 5;
    const int fw = fw_raw - (fw_raw >= WIDTH_U32 ? WIDTH_U32 : 0);
    const int lw = lw_raw - (lw_raw >= WIDTH_U32 ? WIDTH_U32 : 0);
    const int sh = (lw_raw << 5) + 32 - end_bit;
    return __funnelshift_r(sm_warp[lw], sm_warp[fw], sh);
}

// Fast zero-SMEM-tile specialization for 4.0 bpw (HALF_BITS=8, 32 uint32 words/tile).
template <int K_SPLIT>
__device__ __forceinline__ void exl3_trellis_gemv_had128_k4_shfl_impl(
    const half* __restrict__ x_rot,
    const uint16_t* __restrict__ trellis,
    const half* __restrict__ svh,
    __nv_bfloat16* __restrict__ out_bf16,
    int M, int K, int N)
{
    constexpr int WIDTH_U32 = 32;
    const int n_blk = blockIdx.x;
    const int m = blockIdx.y;
    if (m >= M || (n_blk << 7) >= N || K <= 0 || N <= 0 || (K & 15) != 0 || (N & 127) != 0) return;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int k_grp = warp >> 3;
    const int tile_warp = warp & 7;
    const int lane = tid & 31;
    const int r = lane & 3;
    const int n_lo_off = 2 * (lane >> 3) + ((lane >> 2) & 1);
    const int n_tile = (n_blk << 3) + tile_warp;
    const int k_tiles = K >> 4;
    const int n_tiles = N >> 4;
    const int prev_lane = (lane - 1) & 31;

    __shared__ float sm_out[K_SPLIT][128];

    const half* x_row = x_rot + static_cast<size_t>(m) * K;
    const int k0 = 2 * r;
    const int k2 = 2 * r + 8;

    const uint32_t* t_base = reinterpret_cast<const uint32_t*>(trellis);
    const size_t k_tile_stride_u32 = static_cast<size_t>(n_tiles) * WIDTH_U32;
    const uint32_t* tile_ptr = t_base + static_cast<size_t>(k_grp) * k_tile_stride_u32
                                      + static_cast<size_t>(n_tile) * WIDTH_U32 + lane;
    const size_t step_u32 = static_cast<size_t>(K_SPLIT) * k_tile_stride_u32;

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    float sum_x = 0.0f;

    uint32_t w_p0 = (k_grp < k_tiles) ? mg_exl3_ld_cs_u32(tile_ptr) : 0u;
    uint32_t w_p1 = 0u;
    if (k_grp + K_SPLIT < k_tiles) {
        tile_ptr += step_u32;
        w_p1 = mg_exl3_ld_cs_u32(tile_ptr);
    }
    for (int kt = k_grp; kt < k_tiles; kt += K_SPLIT) {
        const uint32_t w_cur = w_p0;
        w_p0 = w_p1;
        if (kt + 2 * K_SPLIT < k_tiles) {
            tile_ptr += step_u32;
            w_p1 = mg_exl3_ld_cs_u32(tile_ptr);
        }
        const uint32_t w_prev = __shfl_sync(0xffffffffu, w_cur, prev_lane);
        const uint32_t w_lo = __funnelshift_r(w_cur, w_prev, 16);

        const half* xk = x_row + (kt << 4);
        const half2 h01 = __ldg(reinterpret_cast<const half2*>(xk + k0));
        const half2 h23 = __ldg(reinterpret_cast<const half2*>(xk + k2));
        const float2 f01 = __half22float2(h01);
        const float2 f23 = __half22float2(h23);
        sum_x += (f01.x + f01.y) + (f23.x + f23.y);

        acc0 += mg_exl3_mul1_bsum(w_lo >> 12) * f01.x;
        acc0 += mg_exl3_mul1_bsum(w_lo >> 8)  * f01.y;
        acc0 += mg_exl3_mul1_bsum(w_lo >> 4)  * f23.x;
        acc0 += mg_exl3_mul1_bsum(w_lo)       * f23.y;

        acc1 += mg_exl3_mul1_bsum(w_cur >> 12) * f01.x;
        acc1 += mg_exl3_mul1_bsum(w_cur >> 8)  * f01.y;
        acc1 += mg_exl3_mul1_bsum(w_cur >> 4)  * f23.x;
        acc1 += mg_exl3_mul1_bsum(w_cur)       * f23.y;
    }

    constexpr float kInv = 0.00676727294921875f;
    constexpr float kBiasEff = -3.453125f;
    acc0 = acc0 * kInv + sum_x * kBiasEff;
    acc1 = acc1 * kInv + sum_x * kBiasEff;

    acc0 += __shfl_xor_sync(0xffffffffu, acc0, 1);
    acc0 += __shfl_xor_sync(0xffffffffu, acc0, 2);
    acc1 += __shfl_xor_sync(0xffffffffu, acc1, 1);
    acc1 += __shfl_xor_sync(0xffffffffu, acc1, 2);
    if (r == 0) {
        sm_out[k_grp][(tile_warp << 4) + n_lo_off] = acc0;
        sm_out[k_grp][(tile_warp << 4) + n_lo_off + 8] = acc1;
    }
    __syncthreads();

    if (warp == 0) {
        const int col_local = lane << 2;
        const int col_global = (n_blk << 7) + col_local;
        float v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll
        for (int g = 0; g < K_SPLIT; ++g) {
            v[0] += sm_out[g][col_local + 0];
            v[1] += sm_out[g][col_local + 1];
            v[2] += sm_out[g][col_local + 2];
            v[3] += sm_out[g][col_local + 3];
        }
        mg_exl3_gemv_fwht128_warp(v);
        const uint2 sr = *reinterpret_cast<const uint2*>(svh + col_global);
        const half* sh = reinterpret_cast<const half*>(&sr);
        __nv_bfloat16 ob[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            ob[i] = __float2bfloat16(v[i] * __half2float(sh[i]));
        }
        *reinterpret_cast<uint2*>(out_bf16 + static_cast<size_t>(m) * N + col_global) =
            *reinterpret_cast<const uint2*>(ob);
    }
}

// General path for 3.0 / 3.5 / 5.0 / 6.0 bpw (zero dynamic SMEM via __ldg x_rot).
template <int HALF_BITS, int K_SPLIT>
__device__ __forceinline__ void exl3_trellis_gemv_had128_impl(
    const half* __restrict__ x_rot,
    const uint16_t* __restrict__ trellis,
    const half* __restrict__ svh,
    __nv_bfloat16* __restrict__ out_bf16,
    int M, int K, int N)
{
    if constexpr (HALF_BITS == 8) {
        exl3_trellis_gemv_had128_k4_shfl_impl<K_SPLIT>(x_rot, trellis, svh, out_bf16, M, K, N);
        return;
    } else {
        constexpr int WIDTH_U32 = 4 * HALF_BITS;
        constexpr int V4_WORDS = WIDTH_U32 / 4;
        constexpr int N_WARPS = 8 * K_SPLIT;

        const int n_blk = blockIdx.x;
        const int m = blockIdx.y;
        if (m >= M || (n_blk << 7) >= N || K <= 0 || N <= 0 || (K & 15) != 0 || (N & 127) != 0) return;

        const int tid = threadIdx.x;
        const int warp = tid >> 5;
        const int k_grp = warp >> 3;
        const int tile_warp = warp & 7;
        const int lane = tid & 31;
        const int r = lane & 3;
        const int n_lo_off = 2 * (lane >> 3) + ((lane >> 2) & 1);
        const int n_tile = (n_blk << 3) + tile_warp;
        const int k_tiles = K >> 4;
        const int n_tiles = N >> 4;

        __shared__ float sm_out[K_SPLIT][128];
        __shared__ uint32_t sm_t[N_WARPS][WIDTH_U32];

        const half* x_row = x_rot + static_cast<size_t>(m) * K;
        const int k0 = 2 * r;
        const int k2 = 2 * r + 8;

        const uint32_t* t_base = reinterpret_cast<const uint32_t*>(trellis);
        const size_t k_tile_stride_u32 = static_cast<size_t>(n_tiles) * WIDTH_U32;

        float acc0 = 0.0f;
        float acc1 = 0.0f;
        float sum_x = 0.0f;

        uint4 pref = {};
        if (k_grp < k_tiles && lane < V4_WORDS) {
            const uint32_t* p0 = t_base + static_cast<size_t>(k_grp) * k_tile_stride_u32
                                        + static_cast<size_t>(n_tile) * WIDTH_U32;
            pref = mg_exl3_ld_cs_u4(reinterpret_cast<const uint4*>(p0) + lane);
        }

        uint32_t* sm_warp = sm_t[warp];
        for (int kt = k_grp; kt < k_tiles; kt += K_SPLIT) {
            if (lane < V4_WORDS) {
                reinterpret_cast<uint4*>(sm_warp)[lane] = pref;
            }
            const int next_kt = kt + K_SPLIT;
            if (next_kt < k_tiles && lane < V4_WORDS) {
                const uint32_t* pn = t_base + static_cast<size_t>(next_kt) * k_tile_stride_u32
                                            + static_cast<size_t>(n_tile) * WIDTH_U32;
                pref = mg_exl3_ld_cs_u4(reinterpret_cast<const uint4*>(pn) + lane);
            }
            __syncwarp();

            const half* xk = x_row + (kt << 4);
            const half2 h01 = __ldg(reinterpret_cast<const half2*>(xk + k0));
            const half2 h23 = __ldg(reinterpret_cast<const half2*>(xk + k2));
            const float2 f01 = __half22float2(h01);
            const float2 f23 = __half22float2(h23);
            sum_x += (f01.x + f01.y) + (f23.x + f23.y);

            acc0 += mg_exl3_mul1_bsum(mg_exl3_read_state<HALF_BITS, 0>(sm_warp, lane)) * f01.x;
            acc0 += mg_exl3_mul1_bsum(mg_exl3_read_state<HALF_BITS, 1>(sm_warp, lane)) * f01.y;
            acc0 += mg_exl3_mul1_bsum(mg_exl3_read_state<HALF_BITS, 2>(sm_warp, lane)) * f23.x;
            acc0 += mg_exl3_mul1_bsum(mg_exl3_read_state<HALF_BITS, 3>(sm_warp, lane)) * f23.y;

            acc1 += mg_exl3_mul1_bsum(mg_exl3_read_state<HALF_BITS, 4>(sm_warp, lane)) * f01.x;
            acc1 += mg_exl3_mul1_bsum(mg_exl3_read_state<HALF_BITS, 5>(sm_warp, lane)) * f01.y;
            acc1 += mg_exl3_mul1_bsum(mg_exl3_read_state<HALF_BITS, 6>(sm_warp, lane)) * f23.x;
            acc1 += mg_exl3_mul1_bsum(mg_exl3_read_state<HALF_BITS, 7>(sm_warp, lane)) * f23.y;
            __syncwarp();
        }

        constexpr float kInv = 0.00676727294921875f;
        constexpr float kBiasEff = -3.453125f;
        acc0 = acc0 * kInv + sum_x * kBiasEff;
        acc1 = acc1 * kInv + sum_x * kBiasEff;

        acc0 += __shfl_xor_sync(0xffffffffu, acc0, 1);
        acc0 += __shfl_xor_sync(0xffffffffu, acc0, 2);
        acc1 += __shfl_xor_sync(0xffffffffu, acc1, 1);
        acc1 += __shfl_xor_sync(0xffffffffu, acc1, 2);
        if (r == 0) {
            sm_out[k_grp][(tile_warp << 4) + n_lo_off] = acc0;
            sm_out[k_grp][(tile_warp << 4) + n_lo_off + 8] = acc1;
        }
        __syncthreads();

        if (warp == 0) {
            const int col_local = lane << 2;
            const int col_global = (n_blk << 7) + col_local;
            float v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            #pragma unroll
            for (int g = 0; g < K_SPLIT; ++g) {
                v[0] += sm_out[g][col_local + 0];
                v[1] += sm_out[g][col_local + 1];
                v[2] += sm_out[g][col_local + 2];
                v[3] += sm_out[g][col_local + 3];
            }
            mg_exl3_gemv_fwht128_warp(v);
            const uint2 sr = *reinterpret_cast<const uint2*>(svh + col_global);
            const half* sh = reinterpret_cast<const half*>(&sr);
            __nv_bfloat16 ob[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                ob[i] = __float2bfloat16(v[i] * __half2float(sh[i]));
            }
            *reinterpret_cast<uint2*>(out_bf16 + static_cast<size_t>(m) * N + col_global) =
                *reinterpret_cast<const uint2*>(ob);
        }
    }
}

#define MG_DEF_EXL3_GEMV(NAME, HB, KS, LB_THR, LB_BLK) \
    extern "C" __global__ __launch_bounds__(LB_THR, LB_BLK) \
    void NAME( \
        const half* __restrict__ x_rot, const uint16_t* __restrict__ trellis, \
        const half* __restrict__ svh, __nv_bfloat16* __restrict__ out_bf16, int M, int K, int N) { \
        exl3_trellis_gemv_had128_impl<HB, KS>(x_rot, trellis, svh, out_bf16, M, K, N); \
    }

// K_SPLIT=1 (256 threads, 8 warps = 128-col Had128 block)
MG_DEF_EXL3_GEMV(exl3_trellis_gemv_had128_k3,   6,  1, 256, 2)
MG_DEF_EXL3_GEMV(exl3_trellis_gemv_had128_k3p5, 7,  1, 256, 2)
MG_DEF_EXL3_GEMV(exl3_trellis_gemv_had128_k4,   8,  1, 256, 4)
MG_DEF_EXL3_GEMV(exl3_trellis_gemv_had128_k5,   10, 1, 256, 2)
MG_DEF_EXL3_GEMV(exl3_trellis_gemv_had128_k6,   12, 1, 256, 2)

// K_SPLIT=2 (512 threads, 16 warps = 2 warps per 16-col tile)
MG_DEF_EXL3_GEMV(exl3_trellis_gemv_had128_ks2_k3,   6,  2, 512, 1)
MG_DEF_EXL3_GEMV(exl3_trellis_gemv_had128_ks2_k3p5, 7,  2, 512, 1)
MG_DEF_EXL3_GEMV(exl3_trellis_gemv_had128_ks2_k4,   8,  2, 512, 2)
MG_DEF_EXL3_GEMV(exl3_trellis_gemv_had128_ks2_k5,   10, 2, 512, 1)
MG_DEF_EXL3_GEMV(exl3_trellis_gemv_had128_ks2_k6,   12, 2, 512, 1)

// K_SPLIT=4 (1024 threads, 32 warps = 4 warps per 16-col tile, k4 zero-SMEM-tile)
MG_DEF_EXL3_GEMV(exl3_trellis_gemv_had128_ks4_k4,   8,  4, 1024, 1)

#undef MG_DEF_EXL3_GEMV
