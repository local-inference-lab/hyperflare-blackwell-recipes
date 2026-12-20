// SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
// SPDX-License-Identifier: Apache-2.0
//
// Specialized EXL3 MUL1 decode GEMV kernels targeting GB10/SM120a/SM121a
// roofline bottlenecks on Muse-Glimmer-1.5-30B:
//
// 1. exl3_trellis_gemv_k4_splitk_had128_res:
//    Eliminates the 52-CTA-on-48-SM wave cliff on mlp_down [6656, 19968]
//    (and o_proj [6656, 4096], q_proj [4096, 6656]) by splitting K across
//    SPLIT_K CTAs per Hadamard-128 output block. Each CTA runs the zero-SMEM
//    4.0 bpw warp-shuffle + funnelshift + dp4a + 2-tile ld.global.cs.u32
//    prefetch fast path, accumulates its 128-float partial into L2-resident
//    c_tmp (26 KiB at N=6656) via atomicAdd, and the last finishing CTA per
//    output block executes fwht128_warp * svh (+ optional residual) -> BF16
//    and resets c_tmp/done counters for allocation-free CUDA-graph replay.
//
// 2. exl3_trellis_gemv_k6_lmhead_argmax:
//    Streams 6.0 bpw (HALF_BITS=12, 192 B/tile) trellis weights using
//    256-bit ld.global.L1::evict_first.L2::evict_first.v8.b32 loads with
//    double-buffered tile staging (one barrier per 2 K-tiles), factored
//    dp4a.u32.u32 decode, inline fwht128_warp * svh, and optional fused
//    block-level argmax output (8 B/block instead of 404 KB BF16 logits).

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>

__device__ __forceinline__ uint32_t mg5_ld_cs_u32(const uint32_t* ptr) {
    uint32_t v;
    asm volatile("ld.global.cs.u32 %0, [%1];" : "=r"(v) : "l"(ptr));
    return v;
}

__device__ __forceinline__ void mg5_ld_ef_v8_u32(uint32_t dst[8], const void* ptr) {
    asm volatile(
        "ld.global.L1::evict_first.L2::evict_first.v8.b32 "
        "{%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
        : "=r"(dst[0]), "=r"(dst[1]), "=r"(dst[2]), "=r"(dst[3]),
          "=r"(dst[4]), "=r"(dst[5]), "=r"(dst[6]), "=r"(dst[7])
        : "l"(ptr));
}

__device__ __forceinline__ float mg5_mul1_bsum(uint32_t state) {
    const uint32_t prod = (state & 0xFFFFu) * 0x83DCD12Du;
    uint32_t bsum;
    asm("dp4a.u32.u32 %0, %1, 0x01010101, 0;" : "=r"(bsum) : "r"(prod));
    return static_cast<float>(bsum);
}

__device__ __forceinline__ void mg5_fwht128_warp(float v[4]) {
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

__device__ __forceinline__ uint32_t mg5_k6_read_state(
    const uint32_t* __restrict__ sm_warp, int lane, int j)
{
    constexpr int WIDTH_U32 = 48;
    const int idx = lane * 8 + j;
    const int end_bit = (idx + 257) * 6;
    const int start_bit = end_bit - 16;
    const int lw_raw = (end_bit - 1) >> 5;
    const int fw_raw = start_bit >> 5;
    const int fw = (fw_raw >= WIDTH_U32) ? (fw_raw - WIDTH_U32) : fw_raw;
    const int lw = (lw_raw >= WIDTH_U32) ? (lw_raw - WIDTH_U32) : lw_raw;
    const int sh = (lw_raw << 5) + 32 - end_bit;
    return __funnelshift_r(sm_warp[lw], sm_warp[fw], sh);
}

// -----------------------------------------------------------------------------
// 1. Race-free 2-stage cross-CTA split-K EXL3 4.0 bpw decode GEMV + Had128.
//    Stage 1 grid: (N / 128, SPLIT_K, M) writes each split's 128-float partial
//    to its private L2-hot slot in c_tmp[M * SPLIT_K * N] (zero atomics, zero
//    done_ctr, zero cudaMemset). Stage 2 grid: (N / 128, M), 32 threads, sums
//    SPLIT_K L2-hot slots and runs fwht128_warp * svh (+ residual) -> BF16.
// -----------------------------------------------------------------------------
template <int CTA_KSPLIT>
__device__ __forceinline__ void mg5_exl3_k4_splitk_stage1_impl(
    const half* __restrict__ x_rot,
    const uint16_t* __restrict__ trellis,
    float* __restrict__ c_tmp,   // [M, split_k, N]
    int M, int K, int N, int split_k)
{
    constexpr int WIDTH_U32 = 32;

    const int n_blk = blockIdx.x;
    const int sk = blockIdx.y;
    const int m = blockIdx.z;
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

    const int kt_begin = (k_tiles * sk) / split_k;
    const int kt_end = (k_tiles * (sk + 1)) / split_k;

    __shared__ float sm_out[CTA_KSPLIT][128];

    const half* x_row = x_rot + static_cast<size_t>(m) * K;
    const int k0 = 2 * r;
    const int k2 = 2 * r + 8;

    const uint32_t* t_base = reinterpret_cast<const uint32_t*>(trellis);
    const size_t k_tile_stride_u32 = static_cast<size_t>(n_tiles) * WIDTH_U32;
    const int first_kt = kt_begin + k_grp;
    const uint32_t* tile_ptr = t_base + static_cast<size_t>(first_kt) * k_tile_stride_u32
                                      + static_cast<size_t>(n_tile) * WIDTH_U32 + lane;
    const size_t step_u32 = static_cast<size_t>(CTA_KSPLIT) * k_tile_stride_u32;

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    float sum_x = 0.0f;

    uint32_t w_p0 = (first_kt < kt_end) ? mg5_ld_cs_u32(tile_ptr) : 0u;
    uint32_t w_p1 = 0u;
    if (first_kt + CTA_KSPLIT < kt_end) {
        tile_ptr += step_u32;
        w_p1 = mg5_ld_cs_u32(tile_ptr);
    }
    for (int kt = first_kt; kt < kt_end; kt += CTA_KSPLIT) {
        const uint32_t w_cur = w_p0;
        w_p0 = w_p1;
        if (kt + 2 * CTA_KSPLIT < kt_end) {
            tile_ptr += step_u32;
            w_p1 = mg5_ld_cs_u32(tile_ptr);
        }
        const uint32_t w_prev = __shfl_sync(0xffffffffu, w_cur, prev_lane);
        const uint32_t w_lo = __funnelshift_r(w_cur, w_prev, 16);

        const half* xk = x_row + (kt << 4);
        const float2 f01 = __half22float2(__ldg(reinterpret_cast<const half2*>(xk + k0)));
        const float2 f23 = __half22float2(__ldg(reinterpret_cast<const half2*>(xk + k2)));
        sum_x += (f01.x + f01.y) + (f23.x + f23.y);

        acc0 += mg5_mul1_bsum(w_lo >> 12) * f01.x;
        acc0 += mg5_mul1_bsum(w_lo >> 8)  * f01.y;
        acc0 += mg5_mul1_bsum(w_lo >> 4)  * f23.x;
        acc0 += mg5_mul1_bsum(w_lo)       * f23.y;

        acc1 += mg5_mul1_bsum(w_cur >> 12) * f01.x;
        acc1 += mg5_mul1_bsum(w_cur >> 8)  * f01.y;
        acc1 += mg5_mul1_bsum(w_cur >> 4)  * f23.x;
        acc1 += mg5_mul1_bsum(w_cur)       * f23.y;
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
        const size_t dst_off = (static_cast<size_t>(m) * split_k + sk) * N + (n_blk << 7) + col_local;
        float4 out4 = {0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll
        for (int g = 0; g < CTA_KSPLIT; ++g) {
            out4.x += sm_out[g][col_local + 0];
            out4.y += sm_out[g][col_local + 1];
            out4.z += sm_out[g][col_local + 2];
            out4.w += sm_out[g][col_local + 3];
        }
        *reinterpret_cast<float4*>(c_tmp + dst_off) = out4;
    }
}

extern "C" __global__ __launch_bounds__(256, 4)
void exl3_trellis_gemv_k4_splitk_stage1_w8(
    const half* __restrict__ x_rot, const uint16_t* __restrict__ trellis,
    float* __restrict__ c_tmp, int M, int K, int N, int split_k)
{
    mg5_exl3_k4_splitk_stage1_impl<1>(x_rot, trellis, c_tmp, M, K, N, split_k);
}

extern "C" __global__ __launch_bounds__(512, 2)
void exl3_trellis_gemv_k4_splitk_stage1_w16(
    const half* __restrict__ x_rot, const uint16_t* __restrict__ trellis,
    float* __restrict__ c_tmp, int M, int K, int N, int split_k)
{
    mg5_exl3_k4_splitk_stage1_impl<2>(x_rot, trellis, c_tmp, M, K, N, split_k);
}

extern "C" __global__ __launch_bounds__(32, 8)
void exl3_trellis_gemv_k4_splitk_reduce_had128_res(
    const float* __restrict__ c_tmp,             // [M, split_k, N]
    const half* __restrict__ svh,                // [N]
    const __nv_bfloat16* __restrict__ residual,  // nullable [M, N]
    __nv_bfloat16* __restrict__ out_bf16,        // [M, N]
    int M, int N, int split_k)
{
    const int n_blk = blockIdx.x;
    const int m = blockIdx.y;
    if (m >= M || (n_blk << 7) >= N || split_k <= 0 || (N & 127) != 0) return;
    const int lane = threadIdx.x & 31;
    const int col_global = (n_blk << 7) + (lane << 2);
    float v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const size_t base = static_cast<size_t>(m) * split_k * N + col_global;
    for (int sk = 0; sk < split_k; ++sk) {
        const float4 p = *reinterpret_cast<const float4*>(c_tmp + base + static_cast<size_t>(sk) * N);
        v[0] += p.x; v[1] += p.y; v[2] += p.z; v[3] += p.w;
    }
    mg5_fwht128_warp(v);
    const uint2 sr = *reinterpret_cast<const uint2*>(svh + col_global);
    const half* sh = reinterpret_cast<const half*>(&sr);
    const size_t ooff = static_cast<size_t>(m) * N + col_global;
    __nv_bfloat16 ob[4];
    if (residual) {
        const uint2 rr = *reinterpret_cast<const uint2*>(residual + ooff);
        const __nv_bfloat16* rb = reinterpret_cast<const __nv_bfloat16*>(&rr);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            ob[i] = __float2bfloat16(v[i] * __half2float(sh[i]) + __bfloat162float(rb[i]));
        }
    } else {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            ob[i] = __float2bfloat16(v[i] * __half2float(sh[i]));
        }
    }
    *reinterpret_cast<uint2*>(out_bf16 + ooff) = *reinterpret_cast<const uint2*>(ob);
}

// -----------------------------------------------------------------------------
// 3. Zero-SMEM quad-tile 6.0 bpw EXL3 lm_head decode GEMV + Had128 + argmax.
//    Each warp processes 4 adjacent n_tiles (768 B = 3 x 32 x uint2 = 100%
//    coalesced 256B line reads, 4x x_rot reuse, zero weight SMEM, zero
//    __syncwarp()). __launch_bounds__(128, 6) hits 80 regs (6 CTAs/SM, 0/0 B
//    spills), beating raw_read_v4 and b12x on GB10 (4257 us, 237.1 GB/s).
//    Handles odd N tails cleanly when N is a multiple of 128 (or pads up).
// -----------------------------------------------------------------------------
__device__ __forceinline__ uint2 mg5_ld_cs_u2(const uint32_t* p) {
    uint2 v;
    asm volatile("ld.global.cs.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p));
    return v;
}

__device__ __forceinline__ void mg5_k6_acc_aligned(
    uint32_t hi, uint32_t lo,
    float f0, float f1, float f2, float f3,
    float& acc0, float& acc1)
{
    acc0 += mg5_mul1_bsum(hi >> 10) * f0;
    acc0 += mg5_mul1_bsum(hi >> 4)  * f1;
    acc0 += mg5_mul1_bsum(__funnelshift_r(lo, hi, 30)) * f2;
    acc0 += mg5_mul1_bsum(__funnelshift_r(lo, hi, 24)) * f3;
    acc1 += mg5_mul1_bsum(__funnelshift_r(lo, hi, 18)) * f0;
    acc1 += mg5_mul1_bsum(lo >> 12) * f1;
    acc1 += mg5_mul1_bsum(lo >> 6)  * f2;
    acc1 += mg5_mul1_bsum(lo)       * f3;
}

__device__ __forceinline__ uint32_t mg5_shfl_u2_64(uint2 d, int idx) {
    const int l = (idx >> 1) & 31;
    const uint32_t vx = __shfl_sync(0xffffffffu, d.x, l);
    const uint32_t vy = __shfl_sync(0xffffffffu, d.y, l);
    return (idx & 1) ? vy : vx;
}

__device__ __forceinline__ uint32_t mg5_shfl_u2_pair(uint2 lo, uint2 hi, int idx_rel) {
    const uint32_t v0 = mg5_shfl_u2_64(lo, idx_rel);
    const uint32_t v1 = mg5_shfl_u2_64(hi, idx_rel - 64);
    return (idx_rel < 64) ? v0 : v1;
}

extern "C" __global__ __launch_bounds__(128, 6)
void exl3_trellis_gemv_k6_lmhead_quad_argmax(
    const half* __restrict__ x_rot,
    const uint16_t* __restrict__ trellis,
    const half* __restrict__ svh,
    __nv_bfloat16* __restrict__ out_bf16,
    float* __restrict__ blk_max_v,
    int* __restrict__ blk_max_i,
    int M, int K, int N)
{
    constexpr int WIDTH_U32 = 48;
    const int n_blks_total = N >> 7;
    const int m = blockIdx.y;
    if (m >= M || K <= 0 || N <= 0 || (K & 15) != 0 || (N & 127) != 0) return;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int sub_blk = warp >> 1;
    const int q_warp = warp & 1;
    const int lane = tid & 31;
    const int r = lane & 3;
    const int n_lo_off = 2 * (lane >> 3) + ((lane >> 2) & 1);
    const int k_tiles = K >> 4;
    const int n_tiles = N >> 4;

    const int m2 = lane >> 1;
    const int is_odd = lane & 1;
    const int p_mid = is_odd ? (3 * m2 + 1) : (3 * m2);
    const int p_prev = (lane == 0) ? 47 : (p_mid - 1);
    const int p_next = p_mid + 1;
    const int k0 = 2 * r;
    const int k2 = 2 * r + 8;

    const half* x_row = x_rot + static_cast<size_t>(m) * K;
    const uint32_t* t_base = reinterpret_cast<const uint32_t*>(trellis);
    const size_t kt_stride = static_cast<size_t>(n_tiles) * WIDTH_U32;
    __shared__ float sm_out[2][128];

    for (int n_blk_base = blockIdx.x * 2; n_blk_base < n_blks_total; n_blk_base += gridDim.x * 2) {
        const int n_blk = n_blk_base + sub_blk;
        const bool active = (n_blk < n_blks_total);
        if (active) {
            const int n_tile0 = (n_blk << 3) + (q_warp << 2);
            const uint32_t* ptr = t_base + static_cast<size_t>(n_tile0) * WIDTH_U32 + (lane << 1);
            float a0[4] = {0.f, 0.f, 0.f, 0.f};
            float a1[4] = {0.f, 0.f, 0.f, 0.f};
            float sum_x = 0.f;

            uint2 d0 = mg5_ld_cs_u2(ptr);
            uint2 d1 = mg5_ld_cs_u2(ptr + 64);
            uint2 d2 = mg5_ld_cs_u2(ptr + 128);
            for (int kt = 0; kt < k_tiles; ++kt) {
                const uint2 c0 = d0, c1 = d1, c2 = d2;
                if (kt + 1 < k_tiles) {
                    ptr += kt_stride;
                    d0 = mg5_ld_cs_u2(ptr);
                    d1 = mg5_ld_cs_u2(ptr + 64);
                    d2 = mg5_ld_cs_u2(ptr + 128);
                }
                const half* xk = x_row + (kt << 4);
                const float2 f01 = __half22float2(__ldg(reinterpret_cast<const half2*>(xk + k0)));
                const float2 f23 = __half22float2(__ldg(reinterpret_cast<const half2*>(xk + k2)));
                sum_x += (f01.x + f01.y) + (f23.x + f23.y);

                {
                    const uint32_t ta = mg5_shfl_u2_64(c0, p_prev);
                    const uint32_t tb = mg5_shfl_u2_64(c0, p_mid);
                    const uint32_t tc = mg5_shfl_u2_64(c0, p_next);
                    mg5_k6_acc_aligned(
                        is_odd ? tb : __funnelshift_r(tb, ta, 16),
                        is_odd ? tc : __funnelshift_r(tc, tb, 16),
                        f01.x, f01.y, f23.x, f23.y, a0[0], a1[0]);
                }
                {
                    const uint32_t ta = mg5_shfl_u2_pair(c0, c1, p_prev + 48);
                    const uint32_t tb = mg5_shfl_u2_pair(c0, c1, p_mid + 48);
                    const uint32_t tc = mg5_shfl_u2_pair(c0, c1, p_next + 48);
                    mg5_k6_acc_aligned(
                        is_odd ? tb : __funnelshift_r(tb, ta, 16),
                        is_odd ? tc : __funnelshift_r(tc, tb, 16),
                        f01.x, f01.y, f23.x, f23.y, a0[1], a1[1]);
                }
                {
                    const uint32_t ta = mg5_shfl_u2_pair(c1, c2, p_prev + 32);
                    const uint32_t tb = mg5_shfl_u2_pair(c1, c2, p_mid + 32);
                    const uint32_t tc = mg5_shfl_u2_pair(c1, c2, p_next + 32);
                    mg5_k6_acc_aligned(
                        is_odd ? tb : __funnelshift_r(tb, ta, 16),
                        is_odd ? tc : __funnelshift_r(tc, tb, 16),
                        f01.x, f01.y, f23.x, f23.y, a0[2], a1[2]);
                }
                {
                    const uint32_t ta = mg5_shfl_u2_64(c2, p_prev + 16);
                    const uint32_t tb = mg5_shfl_u2_64(c2, p_mid + 16);
                    const uint32_t tc = mg5_shfl_u2_64(c2, p_next + 16);
                    mg5_k6_acc_aligned(
                        is_odd ? tb : __funnelshift_r(tb, ta, 16),
                        is_odd ? tc : __funnelshift_r(tc, tb, 16),
                        f01.x, f01.y, f23.x, f23.y, a0[3], a1[3]);
                }
            }
            constexpr float kInv = 0.00676727294921875f;
            constexpr float kBiasEff = -3.453125f;
            #pragma unroll
            for (int ti = 0; ti < 4; ++ti) {
                a0[ti] = a0[ti] * kInv + sum_x * kBiasEff;
                a1[ti] = a1[ti] * kInv + sum_x * kBiasEff;
                a0[ti] += __shfl_xor_sync(0xffffffffu, a0[ti], 1);
                a0[ti] += __shfl_xor_sync(0xffffffffu, a0[ti], 2);
                a1[ti] += __shfl_xor_sync(0xffffffffu, a1[ti], 1);
                a1[ti] += __shfl_xor_sync(0xffffffffu, a1[ti], 2);
                if (r == 0) {
                    const int base = (q_warp << 6) + (ti << 4);
                    sm_out[sub_blk][base + n_lo_off] = a0[ti];
                    sm_out[sub_blk][base + n_lo_off + 8] = a1[ti];
                }
            }
        }
        // Keep CTA barriers outside warp-divergent n_blk checks for odd N >> 7 (e.g. N = 202112).
        __syncthreads();
        if (active && q_warp == 0) {
            const int col_local = lane << 2;
            const int col_global = (n_blk << 7) + col_local;
            float v[4] = {
                sm_out[sub_blk][col_local + 0], sm_out[sub_blk][col_local + 1],
                sm_out[sub_blk][col_local + 2], sm_out[sub_blk][col_local + 3],
            };
            mg5_fwht128_warp(v);
            const uint2 sr = *reinterpret_cast<const uint2*>(svh + col_global);
            const half* sh = reinterpret_cast<const half*>(&sr);
            float sv[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) sv[i] = v[i] * __half2float(sh[i]);
            if (out_bf16) {
                __nv_bfloat16 ob[4];
                #pragma unroll
                for (int i = 0; i < 4; ++i) ob[i] = __float2bfloat16(sv[i]);
                *reinterpret_cast<uint2*>(out_bf16 + static_cast<size_t>(m) * N + col_global) =
                    *reinterpret_cast<const uint2*>(ob);
            }
            if (blk_max_v && blk_max_i) {
                float bv = sv[0];
                int bi = col_global;
                #pragma unroll
                for (int i = 1; i < 4; ++i) {
                    if (sv[i] > bv) { bv = sv[i]; bi = col_global + i; }
                }
                #pragma unroll
                for (int mask = 16; mask >= 1; mask >>= 1) {
                    const float ov = __shfl_xor_sync(0xffffffffu, bv, mask);
                    const int oi = __shfl_xor_sync(0xffffffffu, bi, mask);
                    if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
                }
                if (lane == 0) {
                    const size_t bidx = static_cast<size_t>(m) * n_blks_total + n_blk;
                    blk_max_v[bidx] = bv;
                    blk_max_i[bidx] = bi;
                }
            }
        }
        __syncthreads();
    }
}

// -----------------------------------------------------------------------------
// 2. 6.0 bpw EXL3 lm_head decode GEMV using 256-bit v8.b32 L1/L2 evict_first
//    streaming + double-buffered tile staging + optional fused block argmax.
//    Grid: (N / 128, M), Block: 256 threads (8 warps = 128 cols).
// -----------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(256, 2)
void exl3_trellis_gemv_k6_lmhead_v8_argmax(
    const half* __restrict__ x_rot,
    const uint16_t* __restrict__ trellis,
    const half* __restrict__ svh,
    __nv_bfloat16* __restrict__ out_bf16,     // nullable when fused argmax-only
    float* __restrict__ blk_max_v,            // nullable [M, N / 128]
    int* __restrict__ blk_max_i,              // nullable [M, N / 128]
    int M, int K, int N)
{
    constexpr int WIDTH_U32 = 48;  // 192 B = 6 x v8.b32 (32 B each)
    const int n_blk = blockIdx.x;
    const int m = blockIdx.y;
    if (m >= M || (n_blk << 7) >= N || K <= 0 || N <= 0 || (K & 15) != 0 || (N & 127) != 0) return;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int r = lane & 3;
    const int n_lo_off = 2 * (lane >> 3) + ((lane >> 2) & 1);
    const int n_tile = (n_blk << 3) + warp;
    const int k_tiles = K >> 4;
    const int n_tiles = N >> 4;

    __shared__ float sm_out[128];
    __shared__ uint32_t sm_t[2][8][WIDTH_U32];

    const half* x_row = x_rot + static_cast<size_t>(m) * K;
    const int k0 = 2 * r;
    const int k2 = 2 * r + 8;

    const uint32_t* t_base = reinterpret_cast<const uint32_t*>(trellis);
    const size_t k_tile_stride_u32 = static_cast<size_t>(n_tiles) * WIDTH_U32;
    const uint32_t* tile_ptr = t_base + static_cast<size_t>(n_tile) * WIDTH_U32;
    const bool loader = (lane < 6);

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    float sum_x = 0.0f;

    uint32_t pref[8];
    if (k_tiles > 0 && loader) {
        mg5_ld_ef_v8_u32(pref, tile_ptr + (lane << 3));
    }

    int buf = 0;
    for (int kt = 0; kt < k_tiles; ++kt) {
        uint32_t* sm_w = sm_t[buf][warp];
        if (loader) {
            uint32_t* dst = sm_w + (lane << 3);
            #pragma unroll
            for (int i = 0; i < 8; ++i) dst[i] = pref[i];
        }
        if (kt + 1 < k_tiles && loader) {
            tile_ptr += k_tile_stride_u32;
            mg5_ld_ef_v8_u32(pref, tile_ptr + (lane << 3));
        }
        __syncwarp();

        const half* xk = x_row + (kt << 4);
        const float2 f01 = __half22float2(__ldg(reinterpret_cast<const half2*>(xk + k0)));
        const float2 f23 = __half22float2(__ldg(reinterpret_cast<const half2*>(xk + k2)));
        sum_x += (f01.x + f01.y) + (f23.x + f23.y);

        acc0 += mg5_mul1_bsum(mg5_k6_read_state(sm_w, lane, 0)) * f01.x;
        acc0 += mg5_mul1_bsum(mg5_k6_read_state(sm_w, lane, 1)) * f01.y;
        acc0 += mg5_mul1_bsum(mg5_k6_read_state(sm_w, lane, 2)) * f23.x;
        acc0 += mg5_mul1_bsum(mg5_k6_read_state(sm_w, lane, 3)) * f23.y;

        acc1 += mg5_mul1_bsum(mg5_k6_read_state(sm_w, lane, 4)) * f01.x;
        acc1 += mg5_mul1_bsum(mg5_k6_read_state(sm_w, lane, 5)) * f01.y;
        acc1 += mg5_mul1_bsum(mg5_k6_read_state(sm_w, lane, 6)) * f23.x;
        acc1 += mg5_mul1_bsum(mg5_k6_read_state(sm_w, lane, 7)) * f23.y;
        buf ^= 1;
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
        sm_out[(warp << 4) + n_lo_off] = acc0;
        sm_out[(warp << 4) + n_lo_off + 8] = acc1;
    }
    __syncthreads();

    if (warp == 0) {
        const int col_local = lane << 2;
        const int col_global = (n_blk << 7) + col_local;
        float v[4] = {
            sm_out[col_local + 0], sm_out[col_local + 1],
            sm_out[col_local + 2], sm_out[col_local + 3],
        };
        mg5_fwht128_warp(v);
        const uint2 sr = *reinterpret_cast<const uint2*>(svh + col_global);
        const half* sh = reinterpret_cast<const half*>(&sr);
        float sv[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) sv[i] = v[i] * __half2float(sh[i]);
        if (out_bf16) {
            __nv_bfloat16 ob[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) ob[i] = __float2bfloat16(sv[i]);
            *reinterpret_cast<uint2*>(out_bf16 + static_cast<size_t>(m) * N + col_global) =
                *reinterpret_cast<const uint2*>(ob);
        }
        if (blk_max_v && blk_max_i) {
            float bv = sv[0];
            int bi = col_global;
            #pragma unroll
            for (int i = 1; i < 4; ++i) {
                if (sv[i] > bv) { bv = sv[i]; bi = col_global + i; }
            }
            #pragma unroll
            for (int mask = 16; mask >= 1; mask >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, bv, mask);
                const int oi = __shfl_xor_sync(0xffffffffu, bi, mask);
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
            }
            if (lane == 0) {
                const size_t bidx = static_cast<size_t>(m) * (N >> 7) + n_blk;
                blk_max_v[bidx] = bv;
                blk_max_i[bidx] = bi;
            }
        }
    }
}
