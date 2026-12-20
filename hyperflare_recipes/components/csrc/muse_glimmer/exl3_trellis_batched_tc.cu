// SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
// SPDX-License-Identifier: Apache-2.0
//
// Batched concurrency (M=1..16) Tensor-Core mma.sync.aligned.m16n8k16 EXL3
// MUL1 trellis decode GEMM + inline Hadamard-128 post-epilogue (3.0 / 3.5 /
// 4.0 / 5.0 / 6.0 bpw) for SM120a / SM121a.
//
// Key insight:
//   Each EXL3 [K=16, N=16] trellis tile maps 1:1 onto two m16n8k16 B-fragments
//   (j=0..3 -> n_lo [0..7], j=4..7 -> n_hi [8..15]) with zero transpose and
//   zero shared-memory B staging. Register-dequantizing each trellis tile ONCE
//   across all 16 concurrent decode tokens cuts DRAM weight traffic by 16x
//   versus running M=1 GEMV sequentially.
//
// Cancellation-free exact FP16 decode:
//   mul1_bsum(state) is an exact integer in [0..1020]; subtracting 510 yields
//   an exact FP16 integer in [-510..+510] (zero rounding error in IEEE FP16),
//   removing catastrophic cancellation across K=19968..33280:
//     sum_k (bsum - 510) * kInv + sum_k x_k * (510 * kInv + kBiasEff).

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>

__device__ __forceinline__ uint32_t mg6_ld_cs_u32(const uint32_t* ptr) {
    uint32_t v;
    asm volatile("ld.global.cs.u32 %0, [%1];" : "=r"(v) : "l"(ptr));
    return v;
}

__device__ __forceinline__ uint4 mg6_ld_cs_u4(const uint4* ptr) {
    uint4 v;
    asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(ptr));
    return v;
}

__device__ __forceinline__ half mg6_mul1_bsum_centered_h(uint32_t state) {
    const uint32_t prod = (state & 0xFFFFu) * 0x83DCD12Du;
    uint32_t bsum;
    asm("dp4a.u32.u32 %0, %1, 0x01010101, 0;" : "=r"(bsum) : "r"(prod));
    return __short2half_rn(static_cast<short>(static_cast<int>(bsum) - 510));
}

__device__ __forceinline__ uint32_t mg6_pack_h2(half lo, half hi) {
    const half2 p = __halves2half2(lo, hi);
    return *reinterpret_cast<const uint32_t*>(&p);
}

__device__ __forceinline__ void mg6_mma_m16n8k16_f16(
    float d[4], const uint32_t a[4], const uint32_t b[2], const float c[4])
{
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
        : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(b[0]), "r"(b[1]),
          "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3]));
}

__device__ __forceinline__ void mg6_fwht128_warp(float v[4]) {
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
    for (int i = 0; i < 4; ++i) v[i] *= kInvSqrt128;
}

template <int HALF_BITS, int J>
__device__ __forceinline__ uint32_t mg6_read_state(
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
    const int fw = (fw_raw >= WIDTH_U32) ? (fw_raw - WIDTH_U32) : fw_raw;
    const int lw = (lw_raw >= WIDTH_U32) ? (lw_raw - WIDTH_U32) : lw_raw;
    const int sh = (lw_raw << 5) + 32 - end_bit;
    return __funnelshift_r(sm_warp[lw], sm_warp[fw], sh);
}

// Load [M=16, K=16] A-fragment directly from L1-cached FP16 x_rot (zero SMEM).
// Also accumulates row sums sx0 (row g) and sx1 (row g+8) for exact bias correction.
__device__ __forceinline__ void mg6_load_a_f16(
    uint32_t a[4], float& sx0, float& sx1,
    const half* __restrict__ x_rot, int eff_m, int K, int k_off, int g, int r)
{
    const int c0 = k_off + (r << 1);
    if (g < eff_m) {
        const half2 h0 = __ldg(reinterpret_cast<const half2*>(x_rot + static_cast<size_t>(g) * K + c0));
        const half2 h2 = __ldg(reinterpret_cast<const half2*>(x_rot + static_cast<size_t>(g) * K + c0 + 8));
        a[0] = *reinterpret_cast<const uint32_t*>(&h0);
        a[2] = *reinterpret_cast<const uint32_t*>(&h2);
        const float2 f0 = __half22float2(h0);
        const float2 f2 = __half22float2(h2);
        sx0 += (f0.x + f0.y) + (f2.x + f2.y);
    } else {
        a[0] = 0u;
        a[2] = 0u;
    }
    if (g + 8 < eff_m) {
        const half2 h1 = __ldg(reinterpret_cast<const half2*>(x_rot + static_cast<size_t>(g + 8) * K + c0));
        const half2 h3 = __ldg(reinterpret_cast<const half2*>(x_rot + static_cast<size_t>(g + 8) * K + c0 + 8));
        a[1] = *reinterpret_cast<const uint32_t*>(&h1);
        a[3] = *reinterpret_cast<const uint32_t*>(&h3);
        const float2 f1 = __half22float2(h1);
        const float2 f3 = __half22float2(h3);
        sx1 += (f1.x + f1.y) + (f3.x + f3.y);
    } else {
        a[1] = 0u;
        a[3] = 0u;
    }
}

// Generic batched M=1..16 Tensor-Core EXL3 decode GEMM + inline Had128 + residual.
// Grid: (N / 128, ceil(M / 16)), Block: 256 threads (8 warps = 128 cols).
// Each warp computes one [16, 16] trellis output tile (two m16n8k16 MMAs per kt).
template <int HALF_BITS, bool FAST_K4>
__device__ __forceinline__ void mg6_exl3_batched_tc_impl(
    const half* __restrict__ x_rot,
    const uint16_t* __restrict__ trellis,
    const half* __restrict__ svh,
    const __nv_bfloat16* __restrict__ residual,
    __nv_bfloat16* __restrict__ out_bf16,
    int M, int K, int N)
{
    constexpr int WIDTH_U32 = 4 * HALF_BITS;
    constexpr int V4_WORDS = WIDTH_U32 / 4;
    const int n_blk = blockIdx.x;
    const int m_base = blockIdx.y << 4;
    if (m_base >= M || (n_blk << 7) >= N || K <= 0 || N <= 0 || (K & 15) != 0 || (N & 127) != 0) return;

    const int eff_m = min(16, M - m_base);
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;  // 0..7
    const int r = lane & 3;   // 0..3
    const int prev_lane = (lane - 1) & 31;
    const int n_tile = (n_blk << 3) + warp;
    const int k_tiles = K >> 4;
    const int n_tiles = N >> 4;

    __shared__ float sm_out[16][128];  // 8 KiB
    __shared__ uint32_t sm_t[8][FAST_K4 ? 1 : WIDTH_U32];

    const half* x_base = x_rot + static_cast<size_t>(m_base) * K;
    const uint32_t* t_base = reinterpret_cast<const uint32_t*>(trellis);
    const size_t kt_stride = static_cast<size_t>(n_tiles) * WIDTH_U32;
    const uint32_t* tile_ptr = t_base + static_cast<size_t>(n_tile) * WIDTH_U32;

    float d_lo[4] = {0.f, 0.f, 0.f, 0.f};
    float d_hi[4] = {0.f, 0.f, 0.f, 0.f};
    float sx0 = 0.f, sx1 = 0.f;

    if constexpr (FAST_K4) {
        const uint32_t* lp = tile_ptr + lane;
        uint32_t w_pref = (k_tiles > 0) ? mg6_ld_cs_u32(lp) : 0u;
        for (int kt = 0; kt < k_tiles; ++kt) {
            const uint32_t w_cur = w_pref;
            if (kt + 1 < k_tiles) {
                lp += kt_stride;
                w_pref = mg6_ld_cs_u32(lp);
            }
            const uint32_t w_prev = __shfl_sync(0xffffffffu, w_cur, prev_lane);
            const uint32_t w_lo = __funnelshift_r(w_cur, w_prev, 16);

            uint32_t a[4];
            mg6_load_a_f16(a, sx0, sx1, x_base, eff_m, K, kt << 4, g, r);

            const uint32_t b_lo[2] = {
                mg6_pack_h2(mg6_mul1_bsum_centered_h(w_lo >> 12), mg6_mul1_bsum_centered_h(w_lo >> 8)),
                mg6_pack_h2(mg6_mul1_bsum_centered_h(w_lo >> 4),  mg6_mul1_bsum_centered_h(w_lo)),
            };
            const uint32_t b_hi[2] = {
                mg6_pack_h2(mg6_mul1_bsum_centered_h(w_cur >> 12), mg6_mul1_bsum_centered_h(w_cur >> 8)),
                mg6_pack_h2(mg6_mul1_bsum_centered_h(w_cur >> 4),  mg6_mul1_bsum_centered_h(w_cur)),
            };
            mg6_mma_m16n8k16_f16(d_lo, a, b_lo, d_lo);
            mg6_mma_m16n8k16_f16(d_hi, a, b_hi, d_hi);
        }
    } else {
        uint32_t* sm_w = sm_t[warp];
        for (int kt = 0; kt < k_tiles; ++kt) {
            const uint32_t* p = tile_ptr + static_cast<size_t>(kt) * kt_stride;
            if (lane < V4_WORDS) {
                reinterpret_cast<uint4*>(sm_w)[lane] = mg6_ld_cs_u4(reinterpret_cast<const uint4*>(p) + lane);
            }
            __syncwarp();
            uint32_t a[4];
            mg6_load_a_f16(a, sx0, sx1, x_base, eff_m, K, kt << 4, g, r);
            const uint32_t b_lo[2] = {
                mg6_pack_h2(mg6_mul1_bsum_centered_h(mg6_read_state<HALF_BITS, 0>(sm_w, lane)),
                            mg6_mul1_bsum_centered_h(mg6_read_state<HALF_BITS, 1>(sm_w, lane))),
                mg6_pack_h2(mg6_mul1_bsum_centered_h(mg6_read_state<HALF_BITS, 2>(sm_w, lane)),
                            mg6_mul1_bsum_centered_h(mg6_read_state<HALF_BITS, 3>(sm_w, lane))),
            };
            const uint32_t b_hi[2] = {
                mg6_pack_h2(mg6_mul1_bsum_centered_h(mg6_read_state<HALF_BITS, 4>(sm_w, lane)),
                            mg6_mul1_bsum_centered_h(mg6_read_state<HALF_BITS, 5>(sm_w, lane))),
                mg6_pack_h2(mg6_mul1_bsum_centered_h(mg6_read_state<HALF_BITS, 6>(sm_w, lane)),
                            mg6_mul1_bsum_centered_h(mg6_read_state<HALF_BITS, 7>(sm_w, lane))),
            };
            mg6_mma_m16n8k16_f16(d_lo, a, b_lo, d_lo);
            mg6_mma_m16n8k16_f16(d_hi, a, b_hi, d_hi);
            __syncwarp();
        }
    }

    // Reduce exact bias sum across t=0..3 for row g and row g+8.
    sx0 += __shfl_xor_sync(0xffffffffu, sx0, 1);
    sx0 += __shfl_xor_sync(0xffffffffu, sx0, 2);
    sx1 += __shfl_xor_sync(0xffffffffu, sx1, 1);
    sx1 += __shfl_xor_sync(0xffffffffu, sx1, 2);

    constexpr float kInv = 0.00676727294921875f;
    constexpr float kBiasCentered = 510.0f * kInv - 3.453125f;  // -0.0018157958984375f
    const float b0 = sx0 * kBiasCentered;
    const float b1 = sx1 * kBiasCentered;

    const int col_lo = (warp << 4) + (r << 1);
    const int col_hi = col_lo + 8;
    sm_out[g][col_lo + 0] = d_lo[0] * kInv + b0;
    sm_out[g][col_lo + 1] = d_lo[1] * kInv + b0;
    sm_out[g][col_hi + 0] = d_hi[0] * kInv + b0;
    sm_out[g][col_hi + 1] = d_hi[1] * kInv + b0;
    sm_out[g + 8][col_lo + 0] = d_lo[2] * kInv + b1;
    sm_out[g + 8][col_lo + 1] = d_lo[3] * kInv + b1;
    sm_out[g + 8][col_hi + 0] = d_hi[2] * kInv + b1;
    sm_out[g + 8][col_hi + 1] = d_hi[3] * kInv + b1;
    __syncthreads();

    // All 8 warps cooperate on inline fwht128_warp * svh (+ optional residual) -> BF16.
    const int col_local = lane << 2;
    const int col_global = (n_blk << 7) + col_local;
    const uint2 sr = *reinterpret_cast<const uint2*>(svh + col_global);
    const half* sh = reinterpret_cast<const half*>(&sr);
    const float sf[4] = {
        __half2float(sh[0]), __half2float(sh[1]), __half2float(sh[2]), __half2float(sh[3])
    };
    for (int mr = warp; mr < eff_m; mr += 8) {
        float v[4] = {
            sm_out[mr][col_local + 0], sm_out[mr][col_local + 1],
            sm_out[mr][col_local + 2], sm_out[mr][col_local + 3],
        };
        mg6_fwht128_warp(v);
        const size_t ooff = static_cast<size_t>(m_base + mr) * N + col_global;
        __nv_bfloat16 ob[4];
        if (residual) {
            const uint2 rr = *reinterpret_cast<const uint2*>(residual + ooff);
            const __nv_bfloat16* rb = reinterpret_cast<const __nv_bfloat16*>(&rr);
            #pragma unroll
            for (int i = 0; i < 4; ++i) ob[i] = __float2bfloat16(v[i] * sf[i] + __bfloat162float(rb[i]));
        } else {
            #pragma unroll
            for (int i = 0; i < 4; ++i) ob[i] = __float2bfloat16(v[i] * sf[i]);
        }
        *reinterpret_cast<uint2*>(out_bf16 + ooff) = *reinterpret_cast<const uint2*>(ob);
    }
}

#define MG6_DECL_BATCHED_TC(NAME, HB, FAST)                                              \
    extern "C" __global__ __launch_bounds__(256, 3)                                      \
    void NAME(                                                                           \
        const half* __restrict__ x_rot,                                                  \
        const uint16_t* __restrict__ trellis,                                            \
        const half* __restrict__ svh,                                                    \
        const __nv_bfloat16* __restrict__ residual,                                      \
        __nv_bfloat16* __restrict__ out_bf16,                                            \
        int M, int K, int N)                                                             \
    {                                                                                    \
        mg6_exl3_batched_tc_impl<HB, FAST>(x_rot, trellis, svh, residual, out_bf16, M, K, N); \
    }

MG6_DECL_BATCHED_TC(exl3_trellis_batched_tc_had128_k3,   6,  false)
MG6_DECL_BATCHED_TC(exl3_trellis_batched_tc_had128_k3p5, 7,  false)
MG6_DECL_BATCHED_TC(exl3_trellis_batched_tc_had128_k4,   8,  true)
MG6_DECL_BATCHED_TC(exl3_trellis_batched_tc_had128_k5,   10, false)
MG6_DECL_BATCHED_TC(exl3_trellis_batched_tc_had128_k6,   12, false)

// -----------------------------------------------------------------------------
// Race-free 2-stage private-slot SPLIT-K batched M=1..16 Tensor-Core EXL3
// decode GEMM (eliminates the 48-SM wave cliff on mlp_down [19968->6656] and
// q_proj [6656->4096] without atomics, done counters, or cudaMemset).
//   Stage 1 grid: (N / 128, split_k, ceil(M / 16)), Block: 256 (8 warps).
//   Writes FP32 partial c_tmp[(m_blk*16 + mr), sk, col] in raw centered units
//   plus pre-folded bias correction on sk == 0 only.
//   Stage 2 grid: (N / 128, M), Block: 32 (1 warp = 128 cols).
//   Sums partials in FP32, runs fwht128_warp * svh (+ residual) -> BF16.
// -----------------------------------------------------------------------------
template <int HALF_BITS, bool FAST_K4>
__device__ __forceinline__ void mg6_exl3_batched_tc_splitk_stage1_impl(
    const half* __restrict__ x_rot,
    const uint16_t* __restrict__ trellis,
    float* __restrict__ c_tmp,
    int M, int K, int N, int split_k)
{
    constexpr int WIDTH_U32 = 4 * HALF_BITS;
    constexpr int V4_WORDS = WIDTH_U32 / 4;
    const int n_blk = blockIdx.x;
    const int sk = blockIdx.y;
    const int m_base = blockIdx.z << 4;
    if (m_base >= M || (n_blk << 7) >= N || sk >= split_k ||
        K <= 0 || N <= 0 || split_k <= 0 || (K & 15) != 0 || (N & 127) != 0) return;

    const int eff_m = min(16, M - m_base);
    const int k_tiles_tot = K >> 4;
    const int kt0 = (k_tiles_tot * sk) / split_k;
    const int kt1 = (k_tiles_tot * (sk + 1)) / split_k;
    if (kt0 >= kt1) return;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int r = lane & 3;
    const int prev_lane = (lane - 1) & 31;
    const int n_tile = (n_blk << 3) + warp;
    const int n_tiles = N >> 4;

    __shared__ uint32_t sm_t[8][FAST_K4 ? 1 : WIDTH_U32];

    const half* x_base = x_rot + static_cast<size_t>(m_base) * K;
    const uint32_t* t_base = reinterpret_cast<const uint32_t*>(trellis);
    const size_t kt_stride = static_cast<size_t>(n_tiles) * WIDTH_U32;
    const uint32_t* tile_ptr = t_base + static_cast<size_t>(kt0) * kt_stride +
                               static_cast<size_t>(n_tile) * WIDTH_U32;

    float d_lo[4] = {0.f, 0.f, 0.f, 0.f};
    float d_hi[4] = {0.f, 0.f, 0.f, 0.f};
    float sx0 = 0.f, sx1 = 0.f;

    if constexpr (FAST_K4) {
        const uint32_t* lp = tile_ptr + lane;
        uint32_t w_pref = mg6_ld_cs_u32(lp);
        for (int kt = kt0; kt < kt1; ++kt) {
            const uint32_t w_cur = w_pref;
            if (kt + 1 < kt1) {
                lp += kt_stride;
                w_pref = mg6_ld_cs_u32(lp);
            }
            const uint32_t w_prev = __shfl_sync(0xffffffffu, w_cur, prev_lane);
            const uint32_t w_lo = __funnelshift_r(w_cur, w_prev, 16);

            uint32_t a[4];
            mg6_load_a_f16(a, sx0, sx1, x_base, eff_m, K, kt << 4, g, r);

            const uint32_t b_lo[2] = {
                mg6_pack_h2(mg6_mul1_bsum_centered_h(w_lo >> 12), mg6_mul1_bsum_centered_h(w_lo >> 8)),
                mg6_pack_h2(mg6_mul1_bsum_centered_h(w_lo >> 4),  mg6_mul1_bsum_centered_h(w_lo)),
            };
            const uint32_t b_hi[2] = {
                mg6_pack_h2(mg6_mul1_bsum_centered_h(w_cur >> 12), mg6_mul1_bsum_centered_h(w_cur >> 8)),
                mg6_pack_h2(mg6_mul1_bsum_centered_h(w_cur >> 4),  mg6_mul1_bsum_centered_h(w_cur)),
            };
            mg6_mma_m16n8k16_f16(d_lo, a, b_lo, d_lo);
            mg6_mma_m16n8k16_f16(d_hi, a, b_hi, d_hi);
        }
    } else {
        uint32_t* sm_w = sm_t[warp];
        for (int kt = kt0; kt < kt1; ++kt) {
            const uint32_t* p = tile_ptr + static_cast<size_t>(kt - kt0) * kt_stride;
            if (lane < V4_WORDS) {
                reinterpret_cast<uint4*>(sm_w)[lane] = mg6_ld_cs_u4(reinterpret_cast<const uint4*>(p) + lane);
            }
            __syncwarp();
            uint32_t a[4];
            mg6_load_a_f16(a, sx0, sx1, x_base, eff_m, K, kt << 4, g, r);
            const uint32_t b_lo[2] = {
                mg6_pack_h2(mg6_mul1_bsum_centered_h(mg6_read_state<HALF_BITS, 0>(sm_w, lane)),
                            mg6_mul1_bsum_centered_h(mg6_read_state<HALF_BITS, 1>(sm_w, lane))),
                mg6_pack_h2(mg6_mul1_bsum_centered_h(mg6_read_state<HALF_BITS, 2>(sm_w, lane)),
                            mg6_mul1_bsum_centered_h(mg6_read_state<HALF_BITS, 3>(sm_w, lane))),
            };
            const uint32_t b_hi[2] = {
                mg6_pack_h2(mg6_mul1_bsum_centered_h(mg6_read_state<HALF_BITS, 4>(sm_w, lane)),
                            mg6_mul1_bsum_centered_h(mg6_read_state<HALF_BITS, 5>(sm_w, lane))),
                mg6_pack_h2(mg6_mul1_bsum_centered_h(mg6_read_state<HALF_BITS, 6>(sm_w, lane)),
                            mg6_mul1_bsum_centered_h(mg6_read_state<HALF_BITS, 7>(sm_w, lane))),
            };
            mg6_mma_m16n8k16_f16(d_lo, a, b_lo, d_lo);
            mg6_mma_m16n8k16_f16(d_hi, a, b_hi, d_hi);
            __syncwarp();
        }
    }

    sx0 += __shfl_xor_sync(0xffffffffu, sx0, 1);
    sx0 += __shfl_xor_sync(0xffffffffu, sx0, 2);
    sx1 += __shfl_xor_sync(0xffffffffu, sx1, 1);
    sx1 += __shfl_xor_sync(0xffffffffu, sx1, 2);

    constexpr float kInv = 0.00676727294921875f;
    constexpr float kBiasCentered = 510.0f * kInv - 3.453125f;
    const float b0 = sx0 * kBiasCentered;
    const float b1 = sx1 * kBiasCentered;

    const int col_lo = (n_blk << 7) + (warp << 4) + (r << 1);
    const int col_hi = col_lo + 8;
    const size_t sk_stride = static_cast<size_t>(M) * N;
    float* out_sk = c_tmp + static_cast<size_t>(sk) * sk_stride;
    if (g < eff_m) {
        const size_t row0 = static_cast<size_t>(m_base + g) * N;
        *reinterpret_cast<float2*>(out_sk + row0 + col_lo) = make_float2(d_lo[0] * kInv + b0, d_lo[1] * kInv + b0);
        *reinterpret_cast<float2*>(out_sk + row0 + col_hi) = make_float2(d_hi[0] * kInv + b0, d_hi[1] * kInv + b0);
    }
    if (g + 8 < eff_m) {
        const size_t row1 = static_cast<size_t>(m_base + g + 8) * N;
        *reinterpret_cast<float2*>(out_sk + row1 + col_lo) = make_float2(d_lo[2] * kInv + b1, d_lo[3] * kInv + b1);
        *reinterpret_cast<float2*>(out_sk + row1 + col_hi) = make_float2(d_hi[2] * kInv + b1, d_hi[3] * kInv + b1);
    }
}

#define MG6_DECL_BATCHED_TC_SK(NAME, HB, FAST)                                              \
    extern "C" __global__ __launch_bounds__(256, 3)                                         \
    void NAME(                                                                              \
        const half* __restrict__ x_rot,                                                     \
        const uint16_t* __restrict__ trellis,                                               \
        float* __restrict__ c_tmp,                                                          \
        int M, int K, int N, int split_k)                                                   \
    {                                                                                       \
        mg6_exl3_batched_tc_splitk_stage1_impl<HB, FAST>(x_rot, trellis, c_tmp, M, K, N, split_k); \
    }

MG6_DECL_BATCHED_TC_SK(exl3_trellis_batched_tc_k3_splitk_stage1,   6,  false)
MG6_DECL_BATCHED_TC_SK(exl3_trellis_batched_tc_k3p5_splitk_stage1, 7,  false)
MG6_DECL_BATCHED_TC_SK(exl3_trellis_batched_tc_k4_splitk_stage1,   8,  true)
MG6_DECL_BATCHED_TC_SK(exl3_trellis_batched_tc_k5_splitk_stage1,   10, false)
MG6_DECL_BATCHED_TC_SK(exl3_trellis_batched_tc_k6_splitk_stage1,   12, false)

extern "C" __global__ __launch_bounds__(32, 8)
void exl3_trellis_batched_tc_splitk_reduce_had128_res(
    const float* __restrict__ c_tmp,
    const half* __restrict__ svh,
    const __nv_bfloat16* __restrict__ residual,
    __nv_bfloat16* __restrict__ out_bf16,
    int M, int N, int split_k)
{
    const int n_blk = blockIdx.x;
    const int m = blockIdx.y;
    if (m >= M || (n_blk << 7) >= N || split_k <= 0 || (N & 127) != 0) return;

    const int lane = threadIdx.x & 31;
    const int col_global = (n_blk << 7) + (lane << 2);
    const size_t sk_stride = static_cast<size_t>(M) * N;
    const size_t off = static_cast<size_t>(m) * N + col_global;

    float v[4] = {0.f, 0.f, 0.f, 0.f};
    for (int sk = 0; sk < split_k; ++sk) {
        const float4 p = *reinterpret_cast<const float4*>(c_tmp + static_cast<size_t>(sk) * sk_stride + off);
        v[0] += p.x; v[1] += p.y; v[2] += p.z; v[3] += p.w;
    }
    mg6_fwht128_warp(v);

    const uint2 sr = *reinterpret_cast<const uint2*>(svh + col_global);
    const half2 sh0 = *reinterpret_cast<const half2*>(&sr.x);
    const half2 sh1 = *reinterpret_cast<const half2*>(&sr.y);
    const float2 sf0 = __half22float2(sh0);
    const float2 sf1 = __half22float2(sh1);

    float o0 = v[0] * sf0.x;
    float o1 = v[1] * sf0.y;
    float o2 = v[2] * sf1.x;
    float o3 = v[3] * sf1.y;
    if (residual) {
        const __nv_bfloat162* rp = reinterpret_cast<const __nv_bfloat162*>(residual + off);
        const float2 r0 = __bfloat1622float2(rp[0]);
        const float2 r1 = __bfloat1622float2(rp[1]);
        o0 += r0.x; o1 += r0.y; o2 += r1.x; o3 += r1.y;
    }
    __nv_bfloat162* op = reinterpret_cast<__nv_bfloat162*>(out_bf16 + off);
    op[0] = __floats2bfloat162_rn(o0, o1);
    op[1] = __floats2bfloat162_rn(o2, o3);
}
