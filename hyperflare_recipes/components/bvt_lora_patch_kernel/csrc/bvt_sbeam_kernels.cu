// SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
// SPDX-License-Identifier: Apache-2.0
// SM120 Blackwell Warp-Register Stratified Beam Viterbi (beam_m in {8, 16, 32}) with optional
// 2-color Red-Black coordinate-descent polish (R400: k_step=8, s_bits=8) for BVT HYB-E4M3 PATCH_COMMIT.
// Architecture invariants:
//   1. Beam states (cost_f16, state_u16) remain in warp registers via __shfl_sync (0 B SMEM beam traffic).
//   2. Stratified 1-best-per-bucket selection avoids sorting and candidate SMEM buffers.
//   3. 4-way ILP in FP16 (half2 pair_mse_f16), 8 warps/CTA, 0 B global bp_scratch, exact ring closure.
//   4. Optional 2-color Red-Black CD polish runs in SMEM for L=1 (k_step=8, s_bits=8) before emit.

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <stdint.h>
#include <math.h>

static constexpr uint32_t HYB_HMUL = 0x61C86A4Du;
static constexpr uint32_t HYB_HADD = 0x85EBCA6Bu;
static constexpr float INV_SQRT_128 = 0.08838834764831845f;

__device__ __forceinline__ uint4 ldg_nc_v4(const uint4* ptr) {
    uint4 v;
    asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(ptr));
    return v;
}

__device__ __forceinline__ uint2 ldg_nc_v2(const uint2* ptr) {
    uint2 v;
    asm volatile("ld.global.nc.L1::no_allocate.v2.u32 {%0, %1}, [%2];"
                 : "=r"(v.x), "=r"(v.y) : "l"(ptr));
    return v;
}

__device__ __forceinline__ uint32_t ldg_nc_u32(const uint32_t* ptr) {
    uint32_t v;
    asm volatile("ld.global.nc.L1::no_allocate.u32 %0, [%1];"
                 : "=r"(v) : "l"(ptr));
    return v;
}

__device__ __forceinline__ uint32_t cvt_e4m3x2_to_f16x2(uint32_t e2) {
    uint32_t out;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(out) : "h"((uint16_t)e2));
    return out;
}

__device__ __forceinline__ half2 decode_d2_from_hash(
    uint32_t h, const uint32_t* __restrict__ s_lut_h2
) {
    uint32_t h2_bits = s_lut_h2[(h >> 18) & 0xFFFu];
    h2_bits ^= (((h & 0x40000000u) >> 15) | (h & 0x80000000u));
    return *reinterpret_cast<half2*>(&h2_bits);
}

__device__ __forceinline__ __half pair_mse_f16(
    half2 hx, half2 neg_sh, uint32_t h, const uint32_t* __restrict__ s_lut_h2
) {
    half2 d = __hfma2(neg_sh, decode_d2_from_hash(h, s_lut_h2), hx);
    d = __hmul2(d, d);
    return __hadd(d.x, d.y);
}

template <int K_STEP>
__device__ __forceinline__ void load_lane_striped_const(
    const uint8_t* sb_base, int lane, uint32_t u[8]
) {
    if constexpr (K_STEP == 5) {
        uint4 v0 = ldg_nc_v4(reinterpret_cast<const uint4*>(sb_base) + lane);
        u[0] = v0.x; u[1] = v0.y; u[2] = v0.z; u[3] = v0.w;
        u[4] = ldg_nc_u32(reinterpret_cast<const uint32_t*>(sb_base + 512) + lane);
    } else if constexpr (K_STEP == 6) {
        uint4 v0 = ldg_nc_v4(reinterpret_cast<const uint4*>(sb_base) + lane);
        uint2 v1 = ldg_nc_v2(reinterpret_cast<const uint2*>(sb_base + 512) + lane);
        u[0] = v0.x; u[1] = v0.y; u[2] = v0.z; u[3] = v0.w;
        u[4] = v1.x; u[5] = v1.y;
    } else {
        uint4 v0 = ldg_nc_v4(reinterpret_cast<const uint4*>(sb_base) + lane);
        uint4 v1 = ldg_nc_v4(reinterpret_cast<const uint4*>(sb_base + 512) + lane);
        u[0] = v0.x; u[1] = v0.y; u[2] = v0.z; u[3] = v0.w;
        u[4] = v1.x; u[5] = v1.y; u[6] = v1.z; u[7] = v1.w;
    }
}

template <int K_STEP>
__device__ __forceinline__ void store_lane_striped_const(
    uint8_t* sb_base, int lane, const uint32_t u[8]
) {
    if constexpr (K_STEP == 5) {
        reinterpret_cast<uint4*>(sb_base)[lane] = make_uint4(u[0], u[1], u[2], u[3]);
        reinterpret_cast<uint32_t*>(sb_base + 512)[lane] = u[4];
    } else if constexpr (K_STEP == 6) {
        reinterpret_cast<uint4*>(sb_base)[lane] = make_uint4(u[0], u[1], u[2], u[3]);
        reinterpret_cast<uint2*>(sb_base + 512)[lane] = make_uint2(u[4], u[5]);
    } else {
        reinterpret_cast<uint4*>(sb_base)[lane] = make_uint4(u[0], u[1], u[2], u[3]);
        reinterpret_cast<uint4*>(sb_base + 512)[lane] = make_uint4(u[4], u[5], u[6], u[7]);
    }
}

template <int K_STEP, int S_BITS>
__device__ __forceinline__ void load_ring_base_v(
    const uint8_t* __restrict__ codes_u8,
    uint16_t* __restrict__ s_ring_hw,
    uint8_t* __restrict__ s_v,
    int sb_n, int k32, int r, int n_sb_k, int lane
) {
    constexpr int RING_BITS = 64 * K_STEP;
    constexpr uint32_t SYM_MASK = (1u << K_STEP) - 1u;
    const int sb_k = k32 >> 1;
    const int ab = k32 & 1;
    const int sb_idx = sb_n * n_sb_k + sb_k;
    const uint8_t* sb_base = codes_u8 + (size_t)sb_idx * (size_t)(128 * K_STEP);

    if (lane < 4) {
        const int lane_sb = (r << 2) | lane;
        uint32_t u[8] = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
        load_lane_striped_const<K_STEP>(sb_base, lane_sb, u);
        #pragma unroll
        for (int i = 0; i < K_STEP; ++i) {
            const int h_idx = ab * K_STEP + i;
            s_ring_hw[lane * K_STEP + i] = (uint16_t)((u[h_idx >> 1] >> ((h_idx & 1) << 4)) & 0xFFFFu);
        }
    }
    __syncwarp();

    constexpr int N_HW = 4 * K_STEP;
    for (int p = lane; p < 64; p += 32) {
        int b_rot = p * K_STEP + S_BITS;
        if (b_rot >= RING_BITS) b_rot -= RING_BITS;
        int hi = b_rot >> 4;
        int bo = b_rot & 15;
        uint32_t w = (uint32_t)s_ring_hw[hi];
        if (bo + K_STEP > 16) {
            int hi2 = (hi + 1 >= N_HW) ? 0 : (hi + 1);
            w |= ((uint32_t)s_ring_hw[hi2]) << 16;
        }
        s_v[p] = (uint8_t)((w >> bo) & SYM_MASK);
    }
    __syncwarp();
}

__global__ void sbeam_fwht128_kernel(float* __restrict__ data, int total_chunks_128) {
    const int chunk = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (chunk >= total_chunks_128) return;

    float4* ptr = reinterpret_cast<float4*>(data + (size_t)chunk * 128) + lane;
    float4 v = *ptr;
    float a0 = v.x + v.y, b0 = v.x - v.y;
    float a1 = v.z + v.w, b1 = v.z - v.w;
    v.x = a0 + a1; v.y = b0 + b1; v.z = a0 - a1; v.w = b0 - b1;
    #pragma unroll
    for (int mask = 1; mask <= 16; mask <<= 1) {
        const bool hi = (lane & mask) != 0;
        float ox = __shfl_xor_sync(0xFFFFFFFFu, v.x, mask);
        float oy = __shfl_xor_sync(0xFFFFFFFFu, v.y, mask);
        float oz = __shfl_xor_sync(0xFFFFFFFFu, v.z, mask);
        float ow = __shfl_xor_sync(0xFFFFFFFFu, v.w, mask);
        v.x = hi ? (ox - v.x) : (v.x + ox);
        v.y = hi ? (oy - v.y) : (v.y + oy);
        v.z = hi ? (oz - v.z) : (v.z + oz);
        v.w = hi ? (ow - v.w) : (v.w + ow);
    }
    v.x *= INV_SQRT_128; v.y *= INV_SQRT_128; v.z *= INV_SQRT_128; v.w *= INV_SQRT_128;
    *ptr = v;
}

__global__ void sbeam_row_rms_init_kernel(
    const float* __restrict__ staged_h_f32, __half* __restrict__ row_scale_f16,
    int N, int K, float inv_lut_rms
) {
    const int row = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (row >= N) return;
    const float4* row_v4 = reinterpret_cast<const float4*>(staged_h_f32 + (size_t)row * (size_t)K);
    const int k4 = K >> 2;
    float sum_sq = 0.0f;
    for (int i = lane; i < k4; i += 32) {
        float4 v = row_v4[i];
        sum_sq += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sum_sq += __shfl_xor_sync(0xFFFFFFFFu, sum_sq, off);
    if (lane == 0) row_scale_f16[row] = __float2half(fmaxf(sqrtf(sum_sq / (float)K) * inv_lut_rms, 1e-6f));
}

__global__ void sbeam_finalize_row_scale_kernel(
    const float* __restrict__ ring_dot_num, const float* __restrict__ ring_dot_den,
    __half* __restrict__ row_scale_f16, int N, int n_k32
) {
    const int row = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (row >= N) return;
    const float* r_num = ring_dot_num + (size_t)row * (size_t)n_k32;
    const float* r_den = ring_dot_den + (size_t)row * (size_t)n_k32;
    float s_num = 0.0f, s_den = 0.0f;
    for (int k = lane; k < n_k32; k += 32) { s_num += r_num[k]; s_den += r_den[k]; }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        s_num += __shfl_xor_sync(0xFFFFFFFFu, s_num, off);
        s_den += __shfl_xor_sync(0xFFFFFFFFu, s_den, off);
    }
    if (lane == 0) row_scale_f16[row] = __float2half((s_den > 1e-12f) ? (s_num / s_den) : 0.0f);
}

template <int K_STEP, int S_BITS>
__global__ void sbeam_pack_vsteps_kernel(
    const uint8_t* __restrict__ v_out, uint8_t* __restrict__ codes_u8, int N, int K
) {
    const int n_sb_n = N >> 5, n_sb_k = K >> 6, n_k32 = K >> 5;
    const int total_sb = n_sb_n * n_sb_k;
    const int sb_idx = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (sb_idx >= total_sb) return;
    const int sb_n = sb_idx / n_sb_k, sb_k = sb_idx - sb_n * n_sb_k;
    const int r = lane >> 2, t4 = lane & 3;
    constexpr int RING_BITS = 64 * K_STEP;
    constexpr uint32_t SYM_MASK = (1u << K_STEP) - 1u;

    uint16_t lane_hw[2 * K_STEP];
    #pragma unroll
    for (int ab = 0; ab < 2; ++ab) {
        const int k32 = (sb_k << 1) + ab;
        const int ring_idx = ((sb_n * n_k32) + k32) * 8 + r;
        const uint8_t* vr = v_out + (size_t)ring_idx * 64;
        const int bit0 = t4 * 16 * K_STEP;
        #pragma unroll
        for (int hi = 0; hi < K_STEP; ++hi) {
            int b_unrot = bit0 + hi * 16 - S_BITS;
            if (b_unrot < 0) b_unrot += RING_BITS;
            int p = b_unrot / K_STEP, bo = b_unrot - p * K_STEP;
            uint32_t acc = 0u;
            int filled = 0;
            while (filled < 16) {
                uint32_t sym = ((uint32_t)vr[p & 63]) & SYM_MASK;
                acc |= ((sym >> bo) << filled);
                filled += (K_STEP - bo);
                p = (p + 1) & 63;
                bo = 0;
            }
            lane_hw[ab * K_STEP + hi] = (uint16_t)(acc & 0xFFFFu);
        }
    }
    uint32_t u[8] = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
    #pragma unroll
    for (int i = 0; i < K_STEP; ++i) u[i] = (uint32_t)lane_hw[2 * i] | ((uint32_t)lane_hw[2 * i + 1] << 16);
    store_lane_striped_const<K_STEP>(codes_u8 + (size_t)sb_idx * (size_t)(128 * K_STEP), lane, u);
}

// ============================================================================
// Warp-Register Stratified Beam Viterbi (BEAM_M in {8, 16, 32}) + Optional CD Polish
// ============================================================================

template <int K_STEP, int S_BITS, int BEAM_M, int WARPS_PER_CTA>
__global__ __launch_bounds__(WARPS_PER_CTA * 32, 2)
void fast_sbeam_viterbi_kernel(
    const float* __restrict__ staged_h_f32,
    const uint8_t* __restrict__ codes_base_u8,
    const __half* __restrict__ row_scale_f16,
    const uint16_t* __restrict__ g_lut_u16,
    uint8_t* __restrict__ v_out,
    float* __restrict__ ring_dot_num,
    float* __restrict__ ring_dot_den,
    int N,
    int K,
    int cd_polish_sweeps,
    float inv_lut_rms
) {
    static_assert(BEAM_M == 8 || BEAM_M == 16 || BEAM_M == 32, "BEAM_M must be 8, 16, or 32");
    constexpr int D_PAIRS = 64;
    constexpr int S_MASK = (1 << S_BITS) - 1;
    constexpr int SHIFT_HI = S_BITS - K_STEP;
    constexpr uint32_t WIN_MASK = (1u << (S_BITS + K_STEP)) - 1u;
    constexpr uint32_t H_STRIDE32 = (uint32_t)((32u << K_STEP) & WIN_MASK) * HYB_HMUL;

    extern __shared__ uint8_t smem_raw[];
    uint32_t* s_lut_h2 = reinterpret_cast<uint32_t*>(smem_raw);
    uint8_t* warp_base = smem_raw + 4096 * sizeof(uint32_t);
    // Per-warp SMEM: s_hx (256) + s_v (64) + s_ring_hw (64) + s_bp_prev (64*BEAM_M) + s_bp_sym (64*BEAM_M)
    constexpr size_t W_HX_OFF = 0;
    constexpr size_t W_V_OFF = 256;
    constexpr size_t W_HW_OFF = 320;
    constexpr size_t W_BPP_OFF = 384;
    constexpr size_t W_BPS_OFF = 384 + 64 * BEAM_M;
    constexpr size_t WARP_STRIDE = (W_BPS_OFF + 64 * BEAM_M + 15) & ~size_t(15);

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    constexpr int CTA_THREADS = WARPS_PER_CTA * 32;

    for (int i = tid; i < 4096; i += CTA_THREADS) {
        s_lut_h2[i] = cvt_e4m3x2_to_f16x2((uint32_t)g_lut_u16[i]);
    }
    __syncthreads();

    uint8_t* wptr = warp_base + (size_t)warp * WARP_STRIDE;
    half2* s_hx = reinterpret_cast<half2*>(wptr + W_HX_OFF);
    uint8_t* s_v = wptr + W_V_OFF;
    uint16_t* s_ring_hw = reinterpret_cast<uint16_t*>(wptr + W_HW_OFF);
    uint8_t* s_bp_prev = wptr + W_BPP_OFF;
    uint8_t* s_bp_sym = wptr + W_BPS_OFF;

    const int n_n32 = N >> 5;
    const int n_k32 = K >> 5;
    const int n_sb_k = K >> 6;
    const int total_rings = n_n32 * n_k32 * 8;
    const int global_warp = blockIdx.x * WARPS_PER_CTA + warp;
    const int total_warps = gridDim.x * WARPS_PER_CTA;

    const half2 neg_sh = __floats2half2_rn(-inv_lut_rms, -inv_lut_rms);

    for (int ring_idx = global_warp; ring_idx < total_rings; ring_idx += total_warps) {
        const int r = ring_idx & 7;
        const int tmp = ring_idx >> 3;
        const int k32 = tmp % n_k32;
        const int sb_n = tmp / n_k32;
        const int local_row_base = (sb_n << 5) + r;

        const float ir0 = inv_lut_rms / fmaxf(__half2float(row_scale_f16[local_row_base +  0]), 1e-6f);
        const float ir1 = inv_lut_rms / fmaxf(__half2float(row_scale_f16[local_row_base +  8]), 1e-6f);
        const float ir2 = inv_lut_rms / fmaxf(__half2float(row_scale_f16[local_row_base + 16]), 1e-6f);
        const float ir3 = inv_lut_rms / fmaxf(__half2float(row_scale_f16[local_row_base + 24]), 1e-6f);

        for (int p = lane; p < D_PAIRS; p += 32) {
            const int t4 = p >> 4;
            const int ni = (p >> 2) & 3;
            const int u  = p & 3;
            const int row = local_row_base + (ni << 3);
            const int col = (k32 << 5) + ((u >> 1) << 4) + (t4 << 2) + ((u & 1) << 1);
            const float* src = staged_h_f32 + (size_t)row * (size_t)K + col;
            const float mult = (ni == 0) ? ir0 : ((ni == 1) ? ir1 : ((ni == 2) ? ir2 : ir3));
            float x0 = fminf(fmaxf(src[0] * mult, -4.0f), 4.0f);
            float x1 = fminf(fmaxf(src[1] * mult, -4.0f), 4.0f);
            s_hx[p] = __floats2half2_rn(x0, x1);
        }
        __syncwarp();

        // Pull exact base ring anchor state (O(1), 0 warmup steps!)
        uint32_t s_anchor = 0u;
        if (codes_base_u8 != nullptr) {
            load_ring_base_v<K_STEP, S_BITS>(codes_base_u8, s_ring_hw, s_v, sb_n, k32, r, n_sb_k, lane);
            if (lane == 0) {
                uint32_t st_acc = 0u;
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    int pp = (64 - 4 + k) & 63;
                    st_acc = (st_acc >> K_STEP) | ((uint32_t)s_v[pp] << SHIFT_HI);
                }
                s_anchor = st_acc & (uint32_t)S_MASK;
            }
            s_anchor = __shfl_sync(0xFFFFFFFFu, s_anchor, 0);
        }

        // Beam state lives 100% in registers across lanes [0..BEAM_M-1]!
        __half my_bc = (lane == 0) ? __float2half(0.0f) : __float2half(60000.0f);
        uint32_t my_bs = s_anchor;
        int active_m = 1;

        #pragma unroll 1
        for (int p = 0; p < D_PAIRS; ++p) {
            const half2 hx = s_hx[p];
            const bool is_final_fixed =
                (K_STEP == 8 && p == 63) ||
                (K_STEP == 6 && p == 63) ||
                (K_STEP == 5 && (p == 62 || p == 63));

            if (is_final_fixed) {
                uint32_t fixed_v = 0u;
                if constexpr (K_STEP == 8) fixed_v = s_anchor;
                else if constexpr (K_STEP == 6) fixed_v = (s_anchor >> 4) & 0x3Fu;
                else fixed_v = (p == 62) ? ((s_anchor >> 1) & 0x1Fu) : ((s_anchor >> 6) & 0x1Fu);

                if (lane < active_m) {
                    uint32_t win = (my_bs | (fixed_v << S_BITS)) & WIN_MASK;
                    uint32_t h = win * HYB_HMUL + HYB_HADD;
                    __half c_step = pair_mse_f16(hx, neg_sh, h, s_lut_h2);
                    my_bc = __hlt(my_bc, __float2half(50000.0f)) ? __hadd(my_bc, c_step) : __float2half(60000.0f);
                    my_bs = (my_bs >> K_STEP) | (fixed_v << SHIFT_HI);
                    s_bp_prev[p * BEAM_M + lane] = (uint8_t)lane;
                    s_bp_sym[p * BEAM_M + lane] = (uint8_t)fixed_v;
                }
                __half g_min_f = (lane < active_m) ? my_bc : __float2half(60000.0f);
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    g_min_f = __hmin(g_min_f, __shfl_xor_sync(0xFFFFFFFFu, g_min_f, off));
                }
                if (lane < active_m && __hlt(my_bc, __float2half(50000.0f))) {
                    my_bc = __hsub(my_bc, g_min_f);
                }
                __syncwarp();
                continue;
            }

            // Evaluate transitions with 100% register-broadcast beam + stratified 1-best-per-bucket!
            __half best_c = __float2half(60000.0f);
            uint32_t best_v = 0u;
            uint32_t best_m = 0u;
            uint32_t best_ns = 0u;

            if constexpr (K_STEP == 8 && S_BITS == 8) {
                // R400: 256 states (8 per lane), 4-way ILP x 2 passes!
                #pragma unroll 1
                for (int pass = 0; pass < 2; ++pass) {
                    const uint32_t v0 = (uint32_t)(lane + (pass << 7));
                    __half bc0 = __float2half(60000.0f), bc1 = __float2half(60000.0f);
                    __half bc2 = __float2half(60000.0f), bc3 = __float2half(60000.0f);
                    uint32_t bm0 = 0u, bm1 = 0u, bm2 = 0u, bm3 = 0u;

                    int m_lim = active_m;
                    asm volatile("" : "+r"(m_lim));
                    #pragma unroll 1
                    for (int m = 0; m < m_lim; ++m) {
                        uint32_t sp = __shfl_sync(0xFFFFFFFFu, my_bs, m);
                        __half pc = __shfl_sync(0xFFFFFFFFu, my_bc, m);
                        uint32_t h0 = ((v0 << 8) | sp) * HYB_HMUL + HYB_HADD;
                        uint32_t h1 = h0 + H_STRIDE32;
                        uint32_t h2 = h1 + H_STRIDE32;
                        uint32_t h3 = h2 + H_STRIDE32;

                        __half c0 = __hadd(pc, pair_mse_f16(hx, neg_sh, h0, s_lut_h2));
                        __half c1 = __hadd(pc, pair_mse_f16(hx, neg_sh, h1, s_lut_h2));
                        __half c2 = __hadd(pc, pair_mse_f16(hx, neg_sh, h2, s_lut_h2));
                        __half c3 = __hadd(pc, pair_mse_f16(hx, neg_sh, h3, s_lut_h2));

                        if (__hlt(c0, bc0)) { bc0 = c0; bm0 = (uint32_t)m; }
                        if (__hlt(c1, bc1)) { bc1 = c1; bm1 = (uint32_t)m; }
                        if (__hlt(c2, bc2)) { bc2 = c2; bm2 = (uint32_t)m; }
                        if (__hlt(c3, bc3)) { bc3 = c3; bm3 = (uint32_t)m; }
                    }
                    if (__hlt(bc0, best_c)) { best_c = bc0; best_v = v0;      best_m = bm0; }
                    if (__hlt(bc1, best_c)) { best_c = bc1; best_v = v0 + 32; best_m = bm1; }
                    if (__hlt(bc2, best_c)) { best_c = bc2; best_v = v0 + 64; best_m = bm2; }
                    if (__hlt(bc3, best_c)) { best_c = bc3; best_v = v0 + 96; best_m = bm3; }
                }
                best_ns = best_v;
            } else if constexpr (K_STEP == 6 && S_BITS == 10) {
                // R300: 64 outgoing symbols v = lane, lane+32 (2 per lane)
                const uint32_t v0 = (uint32_t)lane;
                const uint32_t v1 = (uint32_t)(lane + 32);
                const bool ok0 = (p != 62) || ((v0 >> 2) == (s_anchor & 0xFu));
                const bool ok1 = (p != 62) || ((v1 >> 2) == (s_anchor & 0xFu));
                __half bc0 = __float2half(60000.0f), bc1 = __float2half(60000.0f);
                uint32_t bm0 = 0u, bm1 = 0u;
                uint32_t bs0 = 0u, bs1 = 0u;

                int m_lim = active_m;
                asm volatile("" : "+r"(m_lim));
                #pragma unroll 1
                for (int m = 0; m < m_lim; ++m) {
                    uint32_t sp = __shfl_sync(0xFFFFFFFFu, my_bs, m);
                    __half pc = __shfl_sync(0xFFFFFFFFu, my_bc, m);
                    if (ok0) {
                        uint32_t h0 = ((v0 << 10) | sp) * HYB_HMUL + HYB_HADD;
                        __half c0 = __hadd(pc, pair_mse_f16(hx, neg_sh, h0, s_lut_h2));
                        if (__hlt(c0, bc0)) { bc0 = c0; bm0 = (uint32_t)m; bs0 = sp; }
                    }
                    if (ok1) {
                        uint32_t h1 = ((v1 << 10) | sp) * HYB_HMUL + HYB_HADD;
                        __half c1 = __hadd(pc, pair_mse_f16(hx, neg_sh, h1, s_lut_h2));
                        if (__hlt(c1, bc1)) { bc1 = c1; bm1 = (uint32_t)m; bs1 = sp; }
                    }
                }
                if (__hlt(bc0, best_c)) { best_c = bc0; best_v = v0; best_m = bm0; best_ns = (bs0 >> 6) | (v0 << 4); }
                if (__hlt(bc1, best_c)) { best_c = bc1; best_v = v1; best_m = bm1; best_ns = (bs1 >> 6) | (v1 << 4); }
            } else {
                // R250: 32 outgoing symbols v = lane (1 per lane) - keep __shfl_sync uniform across all 32 lanes!
                const uint32_t v0 = (uint32_t)lane;
                const bool ok0 = (p != 61) || ((v0 >> 4) == (s_anchor & 1u));
                uint32_t bs0 = 0u;
                int m_lim = active_m;
                asm volatile("" : "+r"(m_lim));
                #pragma unroll 1
                for (int m = 0; m < m_lim; ++m) {
                    uint32_t sp = __shfl_sync(0xFFFFFFFFu, my_bs, m);
                    __half pc = __shfl_sync(0xFFFFFFFFu, my_bc, m);
                    if (ok0) {
                        uint32_t h0 = ((v0 << 11) | sp) * HYB_HMUL + HYB_HADD;
                        __half c0 = __hadd(pc, pair_mse_f16(hx, neg_sh, h0, s_lut_h2));
                        if (__hlt(c0, best_c)) { best_c = c0; best_m = (uint32_t)m; bs0 = sp; }
                    }
                }
                if (ok0) {
                    best_v = v0;
                    best_ns = (bs0 >> 5) | (v0 << 6);
                }
            }

            // Stratified fold from 32 lanes down to BEAM_M lanes (0 shfls for M=32, 1 for M=16, 2 for M=8!)
            if constexpr (BEAM_M <= 16) {
                __half oc = __shfl_xor_sync(0xFFFFFFFFu, best_c, 16);
                uint32_t ov = __shfl_xor_sync(0xFFFFFFFFu, best_v, 16);
                uint32_t om = __shfl_xor_sync(0xFFFFFFFFu, best_m, 16);
                uint32_t ons = __shfl_xor_sync(0xFFFFFFFFu, best_ns, 16);
                if (__hlt(oc, best_c) || (__heq(oc, best_c) && ov < best_v)) {
                    best_c = oc; best_v = ov; best_m = om; best_ns = ons;
                }
            }
            if constexpr (BEAM_M <= 8) {
                __half oc = __shfl_xor_sync(0xFFFFFFFFu, best_c, 8);
                uint32_t ov = __shfl_xor_sync(0xFFFFFFFFu, best_v, 8);
                uint32_t om = __shfl_xor_sync(0xFFFFFFFFu, best_m, 8);
                uint32_t ons = __shfl_xor_sync(0xFFFFFFFFu, best_ns, 8);
                if (__hlt(oc, best_c) || (__heq(oc, best_c) && ov < best_v)) {
                    best_c = oc; best_v = ov; best_m = om; best_ns = ons;
                }
            }

            // Normalize costs against warp min so FP16 stays well-conditioned
            __half g_min = (lane < BEAM_M) ? best_c : __float2half(60000.0f);
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                g_min = __hmin(g_min, __shfl_xor_sync(0xFFFFFFFFu, g_min, off));
            }
            if (lane < BEAM_M) {
                my_bc = __hlt(best_c, __float2half(50000.0f)) ? __hsub(best_c, g_min) : __float2half(60000.0f);
                my_bs = best_ns;
                s_bp_prev[p * BEAM_M + lane] = (uint8_t)best_m;
                s_bp_sym[p * BEAM_M + lane] = (uint8_t)best_v;
            }
            active_m = BEAM_M;
            __syncwarp();
        }

        // Pick best surviving beam slot at p=63 via warp reduction (strictly in [0, active_m-1])
        float raw_f = __half2float(my_bc);
        float my_f = (lane < active_m) ? (isfinite(raw_f) ? fminf(raw_f, 1e10f) : 1e10f) : 1e20f;
        int my_slot = (lane < active_m) ? lane : 0;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float of = __shfl_xor_sync(0xFFFFFFFFu, my_f, off);
            int os = __shfl_xor_sync(0xFFFFFFFFu, my_slot, off);
            if (of < my_f || (of == my_f && os < my_slot)) { my_f = of; my_slot = os; }
        }
        if (lane == 0) {
            int slot = (my_slot >= 0 && my_slot < BEAM_M) ? my_slot : 0;
            #pragma unroll 1
            for (int p = D_PAIRS - 1; p >= 0; --p) {
                s_v[p] = s_bp_sym[p * BEAM_M + slot];
                int nxt = (int)s_bp_prev[p * BEAM_M + slot];
                slot = (nxt < BEAM_M) ? nxt : 0;
            }
        }
        __syncwarp();

        // Optional fused 2-color Red-Black CD polish in SMEM (R400: k_step=8, s_bits=8 only).
        if (cd_polish_sweeps > 0) {
            if constexpr (K_STEP == 8 && S_BITS == 8) {
                constexpr uint32_t H_STEP_HI = 256u * HYB_HMUL;
                #pragma unroll 1
                for (int sw = 0; sw < cd_polish_sweeps; ++sw) {
                    #pragma unroll 1
                    for (int color = 0; color < 2; ++color) {
                        const int p = (lane << 1) | color;
                        const uint32_t v_prev = (uint32_t)s_v[(p - 1) & 63];
                        const uint32_t v_next = (uint32_t)s_v[(p + 1) & 63];
                        const half2 hx0 = s_hx[p];
                        const half2 hx1 = s_hx[(p + 1) & 63];
                        uint32_t h0 = v_prev * HYB_HMUL + HYB_HADD;
                        uint32_t h1 = (v_next << 8) * HYB_HMUL + HYB_HADD;
                        __half best_c = __float2half(60000.0f);
                        uint32_t best_v = (uint32_t)s_v[p];
                        int b_lim = 256;
                        asm volatile("" : "+r"(b_lim));
                        #pragma unroll 4
                        for (uint32_t cand = 0; cand < (uint32_t)b_lim; ++cand) {
                            __half c = __hadd(
                                pair_mse_f16(hx0, neg_sh, h0, s_lut_h2),
                                pair_mse_f16(hx1, neg_sh, h1, s_lut_h2)
                            );
                            if (__hlt(c, best_c)) { best_c = c; best_v = cand; }
                            h0 += H_STEP_HI;
                            h1 += HYB_HMUL;
                        }
                        s_v[p] = (uint8_t)best_v;
                        __syncwarp();
                    }
                }
            }
        }

        // Emit v_out and per-row optimal dot products
        float n0 = 0.0f, n1 = 0.0f, n2 = 0.0f, n3 = 0.0f;
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        for (int p = lane; p < D_PAIRS; p += 32) {
            v_out[(size_t)ring_idx * 64 + p] = s_v[p];
            uint32_t win;
            if constexpr (K_STEP == 8 && S_BITS == 8) {
                win = ((uint32_t)s_v[p] << 8) | (uint32_t)s_v[(p - 1) & 63];
            } else if constexpr (K_STEP == 6 && S_BITS == 10) {
                win = ((uint32_t)s_v[p] << 10) | ((uint32_t)s_v[(p - 1) & 63] << 4) | ((uint32_t)s_v[(p - 2) & 63] >> 2);
            } else {
                uint32_t st_acc = 0u;
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    int pp = (p - 4 + k) & 63;
                    st_acc = (st_acc >> K_STEP) | ((uint32_t)s_v[pp] << SHIFT_HI);
                }
                win = (st_acc & (uint32_t)S_MASK) | ((uint32_t)s_v[p] << S_BITS);
            }
            uint32_t h = (win & WIN_MASK) * HYB_HMUL + HYB_HADD;
            float2 qf = __half22float2(decode_d2_from_hash(h, s_lut_h2));
            const int t4 = p >> 4, ni = (p >> 2) & 3, u = p & 3;
            const int row = local_row_base + (ni << 3);
            const int col = (k32 << 5) + ((u >> 1) << 4) + (t4 << 2) + ((u & 1) << 1);
            const float* src = staged_h_f32 + (size_t)row * (size_t)K + col;
            const float pn = src[0] * qf.x + src[1] * qf.y;
            const float pd = qf.x * qf.x + qf.y * qf.y;
            if (ni == 0)      { n0 += pn; d0 += pd; }
            else if (ni == 1) { n1 += pn; d1 += pd; }
            else if (ni == 2) { n2 += pn; d2 += pd; }
            else              { n3 += pn; d3 += pd; }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            n0 += __shfl_xor_sync(0xFFFFFFFFu, n0, off); d0 += __shfl_xor_sync(0xFFFFFFFFu, d0, off);
            n1 += __shfl_xor_sync(0xFFFFFFFFu, n1, off); d1 += __shfl_xor_sync(0xFFFFFFFFu, d1, off);
            n2 += __shfl_xor_sync(0xFFFFFFFFu, n2, off); d2 += __shfl_xor_sync(0xFFFFFFFFu, d2, off);
            n3 += __shfl_xor_sync(0xFFFFFFFFu, n3, off); d3 += __shfl_xor_sync(0xFFFFFFFFu, d3, off);
        }
        if (lane == 0) {
            ring_dot_num[(size_t)(local_row_base +  0) * (size_t)n_k32 + k32] = n0;
            ring_dot_den[(size_t)(local_row_base +  0) * (size_t)n_k32 + k32] = d0;
            ring_dot_num[(size_t)(local_row_base +  8) * (size_t)n_k32 + k32] = n1;
            ring_dot_den[(size_t)(local_row_base +  8) * (size_t)n_k32 + k32] = d1;
            ring_dot_num[(size_t)(local_row_base + 16) * (size_t)n_k32 + k32] = n2;
            ring_dot_den[(size_t)(local_row_base + 16) * (size_t)n_k32 + k32] = d2;
            ring_dot_num[(size_t)(local_row_base + 24) * (size_t)n_k32 + k32] = n3;
            ring_dot_den[(size_t)(local_row_base + 24) * (size_t)n_k32 + k32] = d3;
        }
        __syncwarp();
    }
}

template <int BEAM_M>
static constexpr size_t sbeam_smem_bytes(int wpc) {
    constexpr size_t ws = (384 + 128 * BEAM_M + 15) & ~size_t(15);
    return 4096 * 4 + (size_t)wpc * ws;
}

extern "C" int bvt_sbeam_prepare_kernels() {
    #define PREP_SB(KS, SB, BM, WPC) do { \
        constexpr size_t SMEM = sbeam_smem_bytes<BM>(WPC); \
        if (SMEM > 49152) { \
            cudaError_t err = cudaFuncSetAttribute( \
                fast_sbeam_viterbi_kernel<KS, SB, BM, WPC>, \
                cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM); \
            if (err != cudaSuccess) return (int)err; \
        } \
    } while (0)
    PREP_SB(8,  8,  8, 8); PREP_SB(8,  8, 16, 8); PREP_SB(8,  8, 32, 8);
    PREP_SB(6, 10,  8, 8); PREP_SB(6, 10, 16, 8); PREP_SB(6, 10, 32, 8);
    PREP_SB(5, 11,  8, 8); PREP_SB(5, 11, 16, 8); PREP_SB(5, 11, 32, 8);
    #undef PREP_SB
    return 0;
}

extern "C" int bvt_sbeam_commit_cuda(
    float* staged_f32,
    uint8_t* codes_u8,
    const uint8_t* codes_base_u8,
    __half* row_scale_f16,
    const uint16_t* g_lut_u16,
    uint8_t* v_scratch,
    float* dot_num_scratch,
    float* dot_den_scratch,
    int N,
    int K,
    int k_step,
    int s_bits,
    int beam_m,
    int cd_polish_sweeps,
    int apply_fwht128,
    int grid_ctas,
    float lut_rms,
    cudaStream_t stream
) {
    if (N <= 0 || K <= 0 || (N & 31) != 0 || (K & 63) != 0) return -1;
    if (apply_fwht128 && (K & 127) != 0) return -2;
    const bool rate_ok = (k_step == 8 && s_bits == 8) ||
                         (k_step == 6 && s_bits == 10) ||
                         (k_step == 5 && s_bits == 11);
    if (!rate_ok) return -3;
    if (beam_m != 8 && beam_m != 16 && beam_m != 32) return -5;
    if (cd_polish_sweeps < 0 || (cd_polish_sweeps > 0 && !(k_step == 8 && s_bits == 8))) return -6;
    if (!isfinite(lut_rms) || lut_rms <= 0.0f) return -7;
    if (grid_ctas <= 0) return -8;

    const int wpc = 8;
    const float inv_lut_rms = 1.0f / lut_rms;
    const int n_k32 = K >> 5;
    const int total_rings = (N >> 5) * n_k32 * 8;
    cudaError_t err = cudaSuccess;

    if (apply_fwht128) {
        const int total_chunks = N * (K >> 7);
        sbeam_fwht128_kernel<<<(total_chunks + wpc - 1) / wpc, wpc * 32, 0, stream>>>(staged_f32, total_chunks);
        err = cudaGetLastError();
        if (err != cudaSuccess) return (int)err;
    }
    sbeam_row_rms_init_kernel<<<(N + wpc - 1) / wpc, wpc * 32, 0, stream>>>(staged_f32, row_scale_f16, N, K, inv_lut_rms);
    err = cudaGetLastError();
    if (err != cudaSuccess) return (int)err;

    #define LAUNCH_SB(KS, SB, BM, WPC) do { \
        constexpr size_t SMEM = sbeam_smem_bytes<BM>(WPC); \
        int max_g = (total_rings + (WPC) - 1) / (WPC); \
        int g = (grid_ctas > 0 && grid_ctas < max_g) ? grid_ctas : max_g; \
        fast_sbeam_viterbi_kernel<KS, SB, BM, WPC><<<g, (WPC) * 32, SMEM, stream>>>( \
            staged_f32, codes_base_u8, row_scale_f16, g_lut_u16, v_scratch, \
            dot_num_scratch, dot_den_scratch, N, K, cd_polish_sweeps, inv_lut_rms); \
    } while (0)
    #define DISPATCH_SB(KS, SB) do { \
        if (beam_m == 8)       LAUNCH_SB(KS, SB,  8, 8); \
        else if (beam_m == 16) LAUNCH_SB(KS, SB, 16, 8); \
        else if (beam_m == 32) LAUNCH_SB(KS, SB, 32, 8); \
    } while (0)
    if (k_step == 8 && s_bits == 8)       DISPATCH_SB(8,  8);
    else if (k_step == 6 && s_bits == 10) DISPATCH_SB(6, 10);
    else if (k_step == 5 && s_bits == 11) DISPATCH_SB(5, 11);
    #undef DISPATCH_SB
    #undef LAUNCH_SB
    err = cudaGetLastError();
    if (err != cudaSuccess) return (int)err;

    sbeam_finalize_row_scale_kernel<<<(N + wpc - 1) / wpc, wpc * 32, 0, stream>>>(dot_num_scratch, dot_den_scratch, row_scale_f16, N, n_k32);
    err = cudaGetLastError();
    if (err != cudaSuccess) return (int)err;

    const int total_sb = (N >> 5) * (K >> 6);
    const int grid_p = (total_sb + wpc - 1) / wpc;
    if (k_step == 8 && s_bits == 8)
        sbeam_pack_vsteps_kernel<8, 8><<<grid_p, wpc * 32, 0, stream>>>(v_scratch, codes_u8, N, K);
    else if (k_step == 6 && s_bits == 10)
        sbeam_pack_vsteps_kernel<6, 10><<<grid_p, wpc * 32, 0, stream>>>(v_scratch, codes_u8, N, K);
    else if (k_step == 5 && s_bits == 11)
        sbeam_pack_vsteps_kernel<5, 11><<<grid_p, wpc * 32, 0, stream>>>(v_scratch, codes_u8, N, K);

    return (int)cudaGetLastError();
}
