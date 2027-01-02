// SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
// SPDX-License-Identifier: Apache-2.0
// SM120 Blackwell CUDA kernels for BVT HYB-E4M3 3-op staged weight-patching adapters
// (PATCH_BEGIN -> PATCH_ACCUMULATE -> PATCH_COMMIT):
//   1. PATCH_BEGIN:      bvt_hyb_e4m3_unpack_dense_f32 + bvt_fwht128_inplace_f32 -> FP32 adapter_staging
//   2. PATCH_ACCUMULATE: standard FP32 staged += scale * (B @ A) (shared with MXFP8/NVFP4)
//   3. PATCH_COMMIT:     bvt_fwht128_inplace_f32 + bvt_row_rms_init_scale
//                        + bvt_hyb_e4m3_viterbi_commit + bvt_finalize_row_scale_f16
//                        + bvt_pack_vsteps_n32k64 -> (codes_u8, row_scale_f16)
//
// Hard SM120 Invariants:
//   - 0 B stack frame, 0 B spill stores, 0 B spill loads (0 STL / 0 LDL in cuobjdump SASS)
//   - CUDA-graph capturable (zero host allocs, zero host syncs, zero cudaFuncSetAttribute in capture)
//   - Bitwise deterministic (zero atomicAdd)
//   - AliasedFixedVaGuard safe (all-zero inputs during offline capture produce finite non-NaN outputs)
//   - Frozen bvt_v4_n32k64 ABI (hyb_n32k64, hash_msb_d2, rate_id in {0,1,3,5,6,7}, L<=16)

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <stdint.h>
#include <math.h>

static constexpr uint32_t HYB_HMUL = 0x61C86A4Du;
static constexpr uint32_t HYB_HADD = 0x85EBCA6Bu;
static constexpr float INV_SQRT_128 = 0.08838834764831845f;

// ============================================================================
// Device Helpers (100% Register-Resident, Zero Local Arrays)
// ============================================================================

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

__device__ __forceinline__ float fp8_e4m3fn_to_f32(uint32_t b) {
    uint32_t sign = (b >> 7) & 1u;
    uint32_t exp = (b >> 3) & 0xFu;
    uint32_t man = b & 0x7u;
    float val;
    if (exp == 0u) {
        val = (float)man * (1.0f / 512.0f);
    } else if (exp == 15u && man == 7u) {
        val = 0.0f;
    } else {
        uint32_t f_bits = ((exp + 120u) << 23) | (man << 20);
        val = __uint_as_float(f_bits);
    }
    return sign ? -val : val;
}

__device__ __forceinline__ uint16_t decode_pair_e4m3x2_d2(
    uint32_t win, const uint16_t* __restrict__ s_lut
) {
    uint32_t h = win * HYB_HMUL + HYB_HADD;
    uint32_t p = (uint32_t)s_lut[(h >> 18) & 0xFFFu];
    uint32_t s0 = ((h >> 30) & 1u) << 7;
    uint32_t s1 = ((h >> 31) & 1u) << 15;
    return (uint16_t)(p ^ (s0 | s1));
}

__device__ __forceinline__ uint32_t swz_h16(uint32_t idx) {
    return idx ^ ((idx >> 5) & 31u) ^ ((idx >> 10) & 31u);
}

__device__ __forceinline__ half2 decode_d2_from_hash(
    uint32_t h, const uint32_t* __restrict__ s_lut_h2
) {
    uint32_t h2_bits = s_lut_h2[(h >> 18) & 0xFFFu];
    h2_bits ^= (((h & 0x40000000u) >> 15) | (h & 0x80000000u));
    return *reinterpret_cast<half2*>(&h2_bits);
}

template <int K_STEP>
__device__ __forceinline__ void load_lane_striped_const(
    const uint8_t* sb_base, int lane, uint32_t u[8]
) {
    if constexpr (K_STEP == 3) {
        uint2 v0 = ldg_nc_v2(reinterpret_cast<const uint2*>(sb_base) + lane);
        u[0] = v0.x; u[1] = v0.y;
        u[2] = ldg_nc_u32(reinterpret_cast<const uint32_t*>(sb_base + 256) + lane);
    } else if constexpr (K_STEP == 4) {
        uint4 v0 = ldg_nc_v4(reinterpret_cast<const uint4*>(sb_base) + lane);
        u[0] = v0.x; u[1] = v0.y; u[2] = v0.z; u[3] = v0.w;
    } else if constexpr (K_STEP == 5) {
        uint4 v0 = ldg_nc_v4(reinterpret_cast<const uint4*>(sb_base) + lane);
        u[0] = v0.x; u[1] = v0.y; u[2] = v0.z; u[3] = v0.w;
        u[4] = ldg_nc_u32(reinterpret_cast<const uint32_t*>(sb_base + 512) + lane);
    } else if constexpr (K_STEP == 6) {
        uint4 v0 = ldg_nc_v4(reinterpret_cast<const uint4*>(sb_base) + lane);
        uint2 v1 = ldg_nc_v2(reinterpret_cast<const uint2*>(sb_base + 512) + lane);
        u[0] = v0.x; u[1] = v0.y; u[2] = v0.z; u[3] = v0.w;
        u[4] = v1.x; u[5] = v1.y;
    } else if constexpr (K_STEP == 7) {
        uint4 v0 = ldg_nc_v4(reinterpret_cast<const uint4*>(sb_base) + lane);
        uint2 v1 = ldg_nc_v2(reinterpret_cast<const uint2*>(sb_base + 512) + lane);
        u[0] = v0.x; u[1] = v0.y; u[2] = v0.z; u[3] = v0.w;
        u[4] = v1.x; u[5] = v1.y;
        u[6] = ldg_nc_u32(reinterpret_cast<const uint32_t*>(sb_base + 768) + lane);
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
    if constexpr (K_STEP == 3) {
        reinterpret_cast<uint2*>(sb_base)[lane] = make_uint2(u[0], u[1]);
        reinterpret_cast<uint32_t*>(sb_base + 256)[lane] = u[2];
    } else if constexpr (K_STEP == 4) {
        reinterpret_cast<uint4*>(sb_base)[lane] = make_uint4(u[0], u[1], u[2], u[3]);
    } else if constexpr (K_STEP == 5) {
        reinterpret_cast<uint4*>(sb_base)[lane] = make_uint4(u[0], u[1], u[2], u[3]);
        reinterpret_cast<uint32_t*>(sb_base + 512)[lane] = u[4];
    } else if constexpr (K_STEP == 6) {
        reinterpret_cast<uint4*>(sb_base)[lane] = make_uint4(u[0], u[1], u[2], u[3]);
        reinterpret_cast<uint2*>(sb_base + 512)[lane] = make_uint2(u[4], u[5]);
    } else if constexpr (K_STEP == 7) {
        reinterpret_cast<uint4*>(sb_base)[lane] = make_uint4(u[0], u[1], u[2], u[3]);
        reinterpret_cast<uint2*>(sb_base + 512)[lane] = make_uint2(u[4], u[5]);
        reinterpret_cast<uint32_t*>(sb_base + 768)[lane] = u[6];
    } else {
        reinterpret_cast<uint4*>(sb_base)[lane] = make_uint4(u[0], u[1], u[2], u[3]);
        reinterpret_cast<uint4*>(sb_base + 512)[lane] = make_uint4(u[4], u[5], u[6], u[7]);
    }
}

// ============================================================================
// Kernel 1 (PATCH_BEGIN Step 1): Templated Dense HYB-E4M3 Unpack -> FP32 Staging
// 0 B stack frame, 0 B spills across all 6 rates!
// ============================================================================

template <int K_STEP, int S_BITS>
__global__ void bvt_hyb_e4m3_unpack_dense_f32_kernel(
    const uint8_t* __restrict__ codes_u8,
    const __half* __restrict__ row_scale_f16,
    const uint16_t* __restrict__ g_lut_u16,
    float* __restrict__ staged_f32,
    int N,
    int K
) {
    __shared__ __align__(16) uint16_t s_lut[4096];
    for (int i = threadIdx.x; i < 4096; i += blockDim.x) {
        s_lut[i] = g_lut_u16[i];
    }
    __syncthreads();

    const int n_sb_n = N >> 5;
    const int n_sb_k = K >> 6;
    const int total_sb = n_sb_n * n_sb_k;
    const int warp_in_cta = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int warps_per_cta = blockDim.x >> 5;
    const int sb_idx = blockIdx.x * warps_per_cta + warp_in_cta;
    if (sb_idx >= total_sb) return;

    const int sb_n = sb_idx / n_sb_k;
    const int sb_k = sb_idx - sb_n * n_sb_k;
    constexpr uint32_t WIN_MASK = (1u << (S_BITS + K_STEP)) - 1u;

    const int r = lane >> 2;
    const int t4 = lane & 3;
    const int next_lane = (lane & 0x1C) | ((lane + 1) & 3);
    const int local_row_base = (sb_n << 5) + r;

    float rs4[4];
    #pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
        rs4[ni] = __half2float(row_scale_f16[local_row_base + (ni << 3)]);
    }

    const uint8_t* sb_base = codes_u8 + (size_t)sb_idx * (size_t)(128 * K_STEP);
    uint32_t raw_u32[8] = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
    load_lane_striped_const<K_STEP>(sb_base, lane, raw_u32);

    #pragma unroll
    for (int ab = 0; ab < 2; ++ab) {
        uint16_t hw_arr[K_STEP + 1];
        #pragma unroll
        for (int i = 0; i < K_STEP; ++i) {
            const int h_idx = ab * K_STEP + i;
            hw_arr[i] = (uint16_t)((raw_u32[h_idx >> 1] >> ((h_idx & 1) << 4)) & 0xFFFFu);
        }
        uint32_t halo16 = __shfl_sync(0xFFFFFFFFu, (uint32_t)hw_arr[0], next_lane);
        hw_arr[K_STEP] = (uint16_t)halo16;

        uint32_t w[5] = {0u, 0u, 0u, 0u, 0u};
        #pragma unroll
        for (int i = 0; i <= K_STEP; ++i) {
            w[i >> 1] |= ((uint32_t)hw_arr[i]) << ((i & 1) << 4);
        }

        const int k_base = (sb_k << 6) + (ab << 5) + (t4 << 2);
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const float sc = rs4[ni];
            float* dst = staged_f32 + (size_t)(local_row_base + (ni << 3)) * (size_t)K + k_base;
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                const int p_idx = (ni << 2) + u;
                const int bpos = p_idx * K_STEP;
                const int wi = bpos >> 5;
                const int bo = bpos & 31;
                uint32_t win = (w[wi] >> bo);
                if (bo + S_BITS + K_STEP > 32) {
                    win |= (w[wi + 1] << (32 - bo));
                }
                win &= WIN_MASK;
                uint16_t e4x2 = decode_pair_e4m3x2_d2(win, s_lut);
                float v0 = fp8_e4m3fn_to_f32(e4x2 & 0xFFu) * sc;
                float v1 = fp8_e4m3fn_to_f32((e4x2 >> 8) & 0xFFu) * sc;
                const int col_off = ((u >> 1) << 4) + ((u & 1) << 1);
                dst[col_off] = v0;
                dst[col_off + 1] = v1;
            }
        }
    }
}

// ============================================================================
// Kernel 2 (PATCH_BEGIN Step 2 & PATCH_COMMIT Step 1): In-Place Normalized FWHT128
// 1 warp per 128-element chunk, float4 coalesced, 0 B SMEM, 0 B spills.
// ============================================================================

__global__ void bvt_fwht128_inplace_f32_kernel(
    float* __restrict__ data,
    int total_chunks_128
) {
    const int warp_in_cta = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int warps_per_cta = blockDim.x >> 5;
    const int chunk = blockIdx.x * warps_per_cta + warp_in_cta;
    if (chunk >= total_chunks_128) return;

    float4* ptr = reinterpret_cast<float4*>(data + (size_t)chunk * 128) + lane;
    float4 v = *ptr;

    float a0 = v.x + v.y, b0 = v.x - v.y;
    float a1 = v.z + v.w, b1 = v.z - v.w;
    v.x = a0 + a1;
    v.y = b0 + b1;
    v.z = a0 - a1;
    v.w = b0 - b1;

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

    v.x *= INV_SQRT_128;
    v.y *= INV_SQRT_128;
    v.z *= INV_SQRT_128;
    v.w *= INV_SQRT_128;
    *ptr = v;
}

// ============================================================================
// Kernel 3 (PATCH_COMMIT Step 2): Deterministic Per-Row Initial RMS Scale
// ============================================================================

__global__ void bvt_row_rms_init_scale_kernel(
    const float* __restrict__ staged_h_f32,
    __half* __restrict__ row_scale_f16,
    int N,
    int K,
    float inv_lut_rms
) {
    const int warp_in_cta = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int warps_per_cta = blockDim.x >> 5;
    const int row = blockIdx.x * warps_per_cta + warp_in_cta;
    if (row >= N) return;

    const float4* row_v4 = reinterpret_cast<const float4*>(staged_h_f32 + (size_t)row * (size_t)K);
    const int k4 = K >> 2;
    float sum_sq = 0.0f;
    for (int i = lane; i < k4; i += 32) {
        float4 v = row_v4[i];
        sum_sq += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sum_sq += __shfl_xor_sync(0xFFFFFFFFu, sum_sq, off);
    }
    if (lane == 0) {
        float rms = sqrtf(sum_sq / (float)K);
        float sc = fmaxf(rms * inv_lut_rms, 1e-6f);
        row_scale_f16[row] = __float2half(sc);
    }
}

// ============================================================================
// Kernel 4 (PATCH_COMMIT Step 3): Zero-Spill Fused Direct-Read Exact L=16 Viterbi DP
// 0 B stack frame, 0 B spills across ALL 7 rate/state instantiations!
// ============================================================================

template <int K_STEP, int S_BITS, bool WRITE_BP, bool KEEP_BP_IDX>
__device__ __forceinline__ void dp_step_d2_tiled4(
    const __half* __restrict__ dp_cur,
    __half* __restrict__ dp_nxt,
    const uint32_t* __restrict__ s_lut_h2,
    uint8_t* __restrict__ bp_step,
    const half2 neg_sh,
    const half2 hx,
    const int lane,
    const bool pinned_mode
) {
    constexpr int S = 1 << S_BITS;
    constexpr int B = 1 << K_STEP;
    constexpr int S_MASK = S - 1;
    constexpr uint32_t WIN_MASK = (1u << (S_BITS + K_STEP)) - 1u;
    constexpr bool SAME_BASE_SP = ((32 << K_STEP) & S_MASK) == 0;
    constexpr uint32_t H_STRIDE32 = (uint32_t)((32u << K_STEP) & WIN_MASK) * HYB_HMUL;

    __half lane_min = __float2half(60000.0f);

    if constexpr (SAME_BASE_SP && (K_STEP == 7) && (S >= 128)) {
        int s_lim = S;
        asm volatile("" : "+r"(s_lim));
        #pragma unroll 1
        for (int s0 = lane; s0 < s_lim; s0 += 128) {
            const uint32_t base_win0 = ((uint32_t)s0 << K_STEP);
            const uint32_t base_sp   = base_win0 & (uint32_t)S_MASK;
            __half bc0 = __float2half(60000.0f), bc1 = __float2half(60000.0f);
            __half bc2 = __float2half(60000.0f), bc3 = __float2half(60000.0f);
            uint32_t bp0 = 0u, bp1 = 0u, bp2 = 0u, bp3 = 0u;
            uint32_t h0_cur = ((base_win0) & WIN_MASK) * HYB_HMUL + HYB_HADD;

            int b_lim = B;
            asm volatile("" : "+r"(b_lim));
            #pragma unroll 1
            for (uint32_t pidx = 0; pidx < (uint32_t)b_lim; ++pidx) {
                const __half prev_c = dp_cur[swz_h16(base_sp | pidx)];
                const uint32_t h0 = h0_cur;
                const uint32_t h1 = h0 + H_STRIDE32;
                const uint32_t h2 = h1 + H_STRIDE32;
                const uint32_t h3 = h2 + H_STRIDE32;
                h0_cur += HYB_HMUL;

                half2 d0 = __hfma2(neg_sh, decode_d2_from_hash(h0, s_lut_h2), hx);
                half2 d1 = __hfma2(neg_sh, decode_d2_from_hash(h1, s_lut_h2), hx);
                half2 d2 = __hfma2(neg_sh, decode_d2_from_hash(h2, s_lut_h2), hx);
                half2 d3 = __hfma2(neg_sh, decode_d2_from_hash(h3, s_lut_h2), hx);

                d0 = __hmul2(d0, d0);
                d1 = __hmul2(d1, d1);
                d2 = __hmul2(d2, d2);
                d3 = __hmul2(d3, d3);

                __half c0 = __hadd(prev_c, __hadd(d0.x, d0.y));
                __half c1 = __hadd(prev_c, __hadd(d1.x, d1.y));
                __half c2 = __hadd(prev_c, __hadd(d2.x, d2.y));
                __half c3 = __hadd(prev_c, __hadd(d3.x, d3.y));

                if constexpr (KEEP_BP_IDX) {
                    if (__hlt(c0, bc0)) { bc0 = c0; bp0 = pidx; }
                    if (__hlt(c1, bc1)) { bc1 = c1; bp1 = pidx; }
                    if (__hlt(c2, bc2)) { bc2 = c2; bp2 = pidx; }
                    if (__hlt(c3, bc3)) { bc3 = c3; bp3 = pidx; }
                } else {
                    bc0 = __hmin(bc0, c0);
                    bc1 = __hmin(bc1, c1);
                    bc2 = __hmin(bc2, c2);
                    bc3 = __hmin(bc3, c3);
                }
            }
            dp_nxt[swz_h16((uint32_t)(s0     ))] = bc0;
            dp_nxt[swz_h16((uint32_t)(s0 + 32))] = bc1;
            dp_nxt[swz_h16((uint32_t)(s0 + 64))] = bc2;
            dp_nxt[swz_h16((uint32_t)(s0 + 96))] = bc3;
            if constexpr (WRITE_BP) {
                bp_step[s0     ] = (uint8_t)bp0;
                bp_step[s0 + 32] = (uint8_t)bp1;
                bp_step[s0 + 64] = (uint8_t)bp2;
                bp_step[s0 + 96] = (uint8_t)bp3;
            }
            lane_min = __hmin(lane_min, __hmin(__hmin(bc0, bc1), __hmin(bc2, bc3)));
        }
    } else if constexpr (SAME_BASE_SP && (K_STEP == 8) && (S >= 64)) {
        #pragma unroll 1
        for (int s0 = lane; s0 < S; s0 += 64) {
            const uint32_t base_win0 = ((uint32_t)s0 << K_STEP);
            __half bc0 = __float2half(60000.0f), bc1 = __float2half(60000.0f);
            uint32_t bp0 = 0u, bp1 = 0u;
            uint32_t h0_cur = (base_win0 & WIN_MASK) * HYB_HMUL + HYB_HADD;

            #pragma unroll 2
            for (uint32_t pidx = 0; pidx < (uint32_t)B; ++pidx) {
                const __half prev_c = dp_cur[swz_h16(pidx)];
                const uint32_t h0 = h0_cur;
                const uint32_t h1 = h0 + H_STRIDE32;
                h0_cur += HYB_HMUL;

                half2 d0 = __hfma2(neg_sh, decode_d2_from_hash(h0, s_lut_h2), hx);
                half2 d1 = __hfma2(neg_sh, decode_d2_from_hash(h1, s_lut_h2), hx);
                d0 = __hmul2(d0, d0);
                d1 = __hmul2(d1, d1);
                __half c0 = __hadd(prev_c, __hadd(d0.x, d0.y));
                __half c1 = __hadd(prev_c, __hadd(d1.x, d1.y));

                if constexpr (KEEP_BP_IDX) {
                    if (__hlt(c0, bc0)) { bc0 = c0; bp0 = pidx; }
                    if (__hlt(c1, bc1)) { bc1 = c1; bp1 = pidx; }
                } else {
                    bc0 = __hmin(bc0, c0);
                    bc1 = __hmin(bc1, c1);
                }
            }
            dp_nxt[swz_h16((uint32_t)(s0     ))] = bc0;
            dp_nxt[swz_h16((uint32_t)(s0 + 32))] = bc1;
            if constexpr (WRITE_BP) {
                bp_step[s0     ] = (uint8_t)bp0;
                bp_step[s0 + 32] = (uint8_t)bp1;
            }
            lane_min = __hmin(lane_min, __hmin(bc0, bc1));
        }
    } else {
        for (int s_next = lane; s_next < S; s_next += 32) {
            const uint32_t base_win = ((uint32_t)s_next << K_STEP);
            const uint32_t base_sp  = base_win & (uint32_t)S_MASK;
            __half best_c = __float2half(60000.0f);
            uint32_t best_p = 0u;
            uint32_t h_cur = (base_win & WIN_MASK) * HYB_HMUL + HYB_HADD;
            #pragma unroll 4
            for (uint32_t pidx = 0; pidx < (uint32_t)B; ++pidx) {
                __half prev_c = dp_cur[swz_h16(base_sp | pidx)];
                half2 d = __hfma2(neg_sh, decode_d2_from_hash(h_cur, s_lut_h2), hx);
                h_cur += HYB_HMUL;
                d = __hmul2(d, d);
                __half c = __hadd(prev_c, __hadd(d.x, d.y));
                if constexpr (KEEP_BP_IDX) {
                    if (__hlt(c, best_c)) { best_c = c; best_p = pidx; }
                } else {
                    best_c = __hmin(best_c, c);
                }
            }
            dp_nxt[swz_h16((uint32_t)s_next)] = best_c;
            if constexpr (WRITE_BP) bp_step[s_next] = (uint8_t)best_p;
            lane_min = __hmin(lane_min, best_c);
        }
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        __half o = __shfl_xor_sync(0xFFFFFFFFu, lane_min, off);
        lane_min = __hmin(lane_min, o);
    }
    if (pinned_mode) {
        const __half thresh = __float2half(25000.0f);
        #pragma unroll 1
        for (int s = lane; s < S; s += 32) {
            uint32_t si = swz_h16((uint32_t)s);
            __half v = dp_nxt[si];
            if (__hlt(v, thresh)) dp_nxt[si] = __hsub(v, lane_min);
        }
    } else {
        #pragma unroll 1
        for (int s = lane; s < S; s += 32) {
            uint32_t si = swz_h16((uint32_t)s);
            dp_nxt[si] = __hsub(dp_nxt[si], lane_min);
        }
    }
    __syncwarp();
}

template <int K_STEP, int S_BITS, int WARPS_PER_CTA>
__global__ __launch_bounds__(WARPS_PER_CTA * 32, 2)
void bvt_hyb_e4m3_viterbi_commit_kernel(
    const float* __restrict__ staged_h_f32,
    const __half* __restrict__ row_scale_f16,
    const uint16_t* __restrict__ g_lut_u16,
    uint8_t* __restrict__ g_bp_scratch,
    uint8_t* __restrict__ v_out,
    float* __restrict__ ring_dot_num,
    float* __restrict__ ring_dot_den,
    int N,
    int K,
    float inv_lut_rms
) {
    constexpr int D_PAIRS = 64;
    constexpr int S = 1 << S_BITS;
    constexpr int S_MASK = S - 1;
    constexpr int SHIFT_HI = S_BITS - K_STEP;
    constexpr uint32_t WIN_MASK = (1u << (S_BITS + K_STEP)) - 1u;
    constexpr int HALF_W = 16;

    extern __shared__ uint8_t smem_raw[];
    uint32_t* s_lut_h2 = reinterpret_cast<uint32_t*>(smem_raw);
    __half* s_dp_base = reinterpret_cast<__half*>(smem_raw + 4096 * sizeof(uint32_t));
    half2* s_hx_base = reinterpret_cast<half2*>(s_dp_base + (size_t)WARPS_PER_CTA * 2 * S);
    uint8_t* s_best_v_base = reinterpret_cast<uint8_t*>(s_hx_base + (size_t)WARPS_PER_CTA * D_PAIRS);

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    constexpr int CTA_THREADS = WARPS_PER_CTA * 32;

    for (int i = tid; i < 4096; i += CTA_THREADS) {
        s_lut_h2[i] = cvt_e4m3x2_to_f16x2((uint32_t)g_lut_u16[i]);
    }
    __syncthreads();

    __half* s_dp0 = s_dp_base + (size_t)warp * 2 * S;
    __half* s_dp1 = s_dp0 + S;
    half2* s_hx = s_hx_base + (size_t)warp * D_PAIRS;
    uint8_t* s_best_v = s_best_v_base + (size_t)warp * D_PAIRS;

    const int n_n32 = N >> 5;
    const int n_k32 = K >> 5;
    const int total_rings = n_n32 * n_k32 * 8;
    const int global_warp = blockIdx.x * WARPS_PER_CTA + warp;
    const int total_warps = gridDim.x * WARPS_PER_CTA;
    uint8_t* my_bp = g_bp_scratch + (size_t)global_warp * D_PAIRS * S;

    const half2 neg_sh = __floats2half2_rn(-inv_lut_rms, -inv_lut_rms);

    for (int ring_idx = global_warp; ring_idx < total_rings; ring_idx += total_warps) {
        const int r = ring_idx & 7;
        const int tmp = ring_idx >> 3;
        const int k32 = tmp % n_k32;
        const int sb_n = tmp / n_k32;
        const int local_row_base = (sb_n << 5) + r;

        // Pure scalar registers (zero local stack frame!)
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

        __half* dp_cur = s_dp0;
        __half* dp_nxt = s_dp1;
        for (int s = lane; s < S; s += 32) dp_cur[swz_h16((uint32_t)s)] = __float2half(0.0f);
        __syncwarp();

        #pragma unroll 1
        for (int st = 0; st < HALF_W; ++st) {
            int p = (D_PAIRS - HALF_W + st) & 63;
            dp_step_d2_tiled4<K_STEP, S_BITS, false, false>(
                dp_cur, dp_nxt, s_lut_h2, nullptr, neg_sh, s_hx[p], lane, false
            );
            __half* t = dp_cur; dp_cur = dp_nxt; dp_nxt = t;
        }
        #pragma unroll 1
        for (int st = 0; st < HALF_W; ++st) {
            int p = st;
            dp_step_d2_tiled4<K_STEP, S_BITS, true, true>(
                dp_cur, dp_nxt, s_lut_h2, my_bp + (size_t)st * S, neg_sh, s_hx[p], lane, false
            );
            __half* t = dp_cur; dp_cur = dp_nxt; dp_nxt = t;
        }

        float best_val = 60000.0f;
        int best_s = 0;
        for (int s = lane; s < S; s += 32) {
            float v = __half2float(dp_cur[swz_h16((uint32_t)s)]);
            if (v < best_val) { best_val = v; best_s = s; }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xFFFFFFFFu, best_val, off);
            int os = __shfl_xor_sync(0xFFFFFFFFu, best_s, off);
            if (ov < best_val || (ov == best_val && os < best_s)) { best_val = ov; best_s = os; }
        }
        int s_anchor = 0;
        if (lane == 0) {
            int s = best_s;
            #pragma unroll 1
            for (int k = HALF_W - 1; k >= 0; --k) {
                uint8_t pidx = my_bp[(size_t)k * S + s];
                s = ((s << K_STEP) & S_MASK) | (int)pidx;
            }
            s_anchor = s;
        }
        s_anchor = __shfl_sync(0xFFFFFFFFu, s_anchor, 0);

        #pragma unroll 1
        for (int s = lane; s < S; s += 32) {
            dp_cur[swz_h16((uint32_t)s)] = __float2half((s == s_anchor) ? 0.0f : 30000.0f);
        }
        __syncwarp();

        #pragma unroll 1
        for (int p = 0; p < D_PAIRS; ++p) {
            dp_step_d2_tiled4<K_STEP, S_BITS, true, true>(
                dp_cur, dp_nxt, s_lut_h2, my_bp + (size_t)p * S, neg_sh, s_hx[p], lane, true
            );
            __half* t = dp_cur; dp_cur = dp_nxt; dp_nxt = t;
        }

        if (lane == 0) {
            int s = s_anchor;
            #pragma unroll 1
            for (int p = D_PAIRS - 1; p >= 0; --p) {
                uint8_t pidx = my_bp[(size_t)p * S + s];
                s_best_v[p] = (uint8_t)(s >> SHIFT_HI);
                s = ((s << K_STEP) & S_MASK) | (int)pidx;
            }
        }
        __syncwarp();

        // Pure scalar dot-product accumulators (zero local stack frame!)
        float n0 = 0.0f, n1 = 0.0f, n2 = 0.0f, n3 = 0.0f;
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;

        for (int p = lane; p < D_PAIRS; p += 32) {
            v_out[(size_t)ring_idx * D_PAIRS + p] = s_best_v[p];
            uint32_t st_acc = 0u;
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                int pp = (p - 8 + k) & 63;
                st_acc = (st_acc >> K_STEP) | ((uint32_t)s_best_v[pp] << SHIFT_HI);
            }
            uint32_t win = (st_acc & (uint32_t)S_MASK) | ((uint32_t)s_best_v[p] << S_BITS);
            uint32_t h = (win & WIN_MASK) * HYB_HMUL + HYB_HADD;
            float2 qf = __half22float2(decode_d2_from_hash(h, s_lut_h2));

            const int t4 = p >> 4;
            const int ni = (p >> 2) & 3;
            const int u  = p & 3;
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

// ============================================================================
// Kernel 5 (PATCH_COMMIT Step 4): Deterministic Optimal FP16 Row-Scale Finalizer
// ============================================================================

__global__ void bvt_finalize_row_scale_f16_kernel(
    const float* __restrict__ ring_dot_num,
    const float* __restrict__ ring_dot_den,
    __half* __restrict__ row_scale_f16,
    int N,
    int n_k32
) {
    const int warp_in_cta = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int warps_per_cta = blockDim.x >> 5;
    const int row = blockIdx.x * warps_per_cta + warp_in_cta;
    if (row >= N) return;

    const float* r_num = ring_dot_num + (size_t)row * (size_t)n_k32;
    const float* r_den = ring_dot_den + (size_t)row * (size_t)n_k32;
    float s_num = 0.0f;
    float s_den = 0.0f;
    for (int k = lane; k < n_k32; k += 32) {
        s_num += r_num[k];
        s_den += r_den[k];
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        s_num += __shfl_xor_sync(0xFFFFFFFFu, s_num, off);
        s_den += __shfl_xor_sync(0xFFFFFFFFu, s_den, off);
    }
    if (lane == 0) {
        float sc = (s_den > 1e-12f) ? (s_num / s_den) : 0.0f;
        row_scale_f16[row] = __float2half(sc);
    }
}

// ============================================================================
// Kernel 6 (PATCH_COMMIT Step 5): Templated Zero-Spill Warp-Striped Bit-Packer
// 0 B stack frame, 0 B spills across all 6 rates!
// ============================================================================

template <int K_STEP, int S_BITS>
__global__ void bvt_pack_vsteps_n32k64_kernel(
    const uint8_t* __restrict__ v_out,
    uint8_t* __restrict__ codes_u8,
    int N,
    int K
) {
    const int n_sb_n = N >> 5;
    const int n_sb_k = K >> 6;
    const int n_k32 = K >> 5;
    const int total_sb = n_sb_n * n_sb_k;
    const int warp_in_cta = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int warps_per_cta = blockDim.x >> 5;
    const int sb_idx = blockIdx.x * warps_per_cta + warp_in_cta;
    if (sb_idx >= total_sb) return;

    const int sb_n = sb_idx / n_sb_k;
    const int sb_k = sb_idx - sb_n * n_sb_k;
    const int r = lane >> 2;
    const int t4 = lane & 3;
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
            int b_rot = bit0 + hi * 16;
            int b_unrot = b_rot - S_BITS;
            if (b_unrot < 0) b_unrot += RING_BITS;
            int p = b_unrot / K_STEP;
            int bo = b_unrot - p * K_STEP;

            uint32_t acc = 0u;
            int filled = 0;
            while (filled < 16) {
                uint32_t sym = ((uint32_t)vr[p & 63]) & SYM_MASK;
                uint32_t piece = sym >> bo;
                int avail = K_STEP - bo;
                acc |= (piece << filled);
                filled += avail;
                p = (p + 1) & 63;
                bo = 0;
            }
            lane_hw[ab * K_STEP + hi] = (uint16_t)(acc & 0xFFFFu);
        }
    }

    uint32_t u[8] = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
    #pragma unroll
    for (int i = 0; i < K_STEP; ++i) {
        u[i] = (uint32_t)lane_hw[2 * i] | ((uint32_t)lane_hw[2 * i + 1] << 16);
    }

    uint8_t* sb_base = codes_u8 + (size_t)sb_idx * (size_t)(128 * K_STEP);
    store_lane_striped_const<K_STEP>(sb_base, lane, u);
}

// ============================================================================
// C API (Warmup Setup + Graph-Capturable Launchers)
// ============================================================================

extern "C" int bvt_lora_patch_prepare_kernels() {
    #define PREP_K(KS, SB, WPC) do { \
        constexpr size_t SMEM = 4096 * 4 + (size_t)(WPC) * (2 * (1u << (SB)) * 2 + 64 * 4 + 64); \
        if (SMEM > 49152) { \
            cudaError_t err = cudaFuncSetAttribute( \
                bvt_hyb_e4m3_viterbi_commit_kernel<KS, SB, WPC>, \
                cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM); \
            if (err != cudaSuccess) return (int)err; \
        } \
    } while (0)
    PREP_K(3, 11, 4);
    PREP_K(4, 11, 4);
    PREP_K(5, 11, 4);
    PREP_K(5, 10, 8);
    PREP_K(6, 10, 8);
    PREP_K(7,  9, 8);
    PREP_K(8,  8, 8);
    #undef PREP_K
    return 0;
}

static inline bool bvt_exact_rate_supported(int k_step, int s_bits) {
    return (k_step == 3 && s_bits == 11) || (k_step == 4 && s_bits == 11) ||
           (k_step == 5 && s_bits == 11) || (k_step == 5 && s_bits == 10) ||
           (k_step == 6 && s_bits == 10) || (k_step == 7 && s_bits == 9) ||
           (k_step == 8 && s_bits == 8);
}

extern "C" int bvt_lora_patch_begin_cuda(
    const uint8_t* codes_u8,
    const __half* row_scale_f16,
    const uint16_t* g_lut_u16,
    float* staged_f32,
    int N,
    int K,
    int k_step,
    int s_bits,
    int apply_fwht128,
    cudaStream_t stream
) {
    if (N <= 0 || K <= 0 || (N & 31) != 0 || (K & 63) != 0) return -1;
    if (apply_fwht128 && (K & 127) != 0) return -2;
    if (!bvt_exact_rate_supported(k_step, s_bits)) return -3;

    const int total_sb = (N >> 5) * (K >> 6);
    const int warps_per_cta = 8;
    const int grid_u = (total_sb + warps_per_cta - 1) / warps_per_cta;

    #define LAUNCH_U(KS, SB) \
        bvt_hyb_e4m3_unpack_dense_f32_kernel<KS, SB><<<grid_u, warps_per_cta * 32, 0, stream>>>( \
            codes_u8, row_scale_f16, g_lut_u16, staged_f32, N, K)

    if (k_step == 3 && s_bits == 11)      LAUNCH_U(3, 11);
    else if (k_step == 4 && s_bits == 11) LAUNCH_U(4, 11);
    else if (k_step == 5 && s_bits == 11) LAUNCH_U(5, 11);
    else if (k_step == 5 && s_bits == 10) LAUNCH_U(5, 10);
    else if (k_step == 6 && s_bits == 10) LAUNCH_U(6, 10);
    else if (k_step == 7 && s_bits == 9)  LAUNCH_U(7,  9);
    else if (k_step == 8 && s_bits == 8)  LAUNCH_U(8,  8);
    else return -3;
    #undef LAUNCH_U

    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return (int)err;

    if (apply_fwht128) {
        const int total_chunks = N * (K >> 7);
        const int grid_f = (total_chunks + warps_per_cta - 1) / warps_per_cta;
        bvt_fwht128_inplace_f32_kernel<<<grid_f, warps_per_cta * 32, 0, stream>>>(
            staged_f32, total_chunks
        );
        err = cudaGetLastError();
        if (err != cudaSuccess) return (int)err;
    }
    return 0;
}

extern "C" int bvt_lora_patch_commit_cuda(
    float* staged_f32,
    uint8_t* codes_u8,
    __half* row_scale_f16,
    const uint16_t* g_lut_u16,
    uint8_t* g_bp_scratch,
    uint8_t* v_scratch,
    float* dot_num_scratch,
    float* dot_den_scratch,
    int N,
    int K,
    int k_step,
    int s_bits,
    int apply_fwht128,
    int refine_row_scale,
    int grid_ctas,
    float lut_rms,
    cudaStream_t stream
) {
    if (N <= 0 || K <= 0 || (N & 31) != 0 || (K & 63) != 0) return -1;
    if (apply_fwht128 && (K & 127) != 0) return -2;
    if (!bvt_exact_rate_supported(k_step, s_bits)) return -3;
    if (!isfinite(lut_rms) || lut_rms <= 0.0f) return -5;
    if (grid_ctas <= 0) return -6;

    const int warps_per_cta = 8;
    const float inv_lut_rms = 1.0f / lut_rms;

    if (apply_fwht128) {
        const int total_chunks = N * (K >> 7);
        const int grid_f = (total_chunks + warps_per_cta - 1) / warps_per_cta;
        bvt_fwht128_inplace_f32_kernel<<<grid_f, warps_per_cta * 32, 0, stream>>>(
            staged_f32, total_chunks
        );
        cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess) return (int)err;
    }

    {
        const int grid_r = (N + warps_per_cta - 1) / warps_per_cta;
        bvt_row_rms_init_scale_kernel<<<grid_r, warps_per_cta * 32, 0, stream>>>(
            staged_f32, row_scale_f16, N, K, inv_lut_rms
        );
        cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess) return (int)err;
    }

    const int total_rings = (N >> 5) * (K >> 5) * 8;
    #define LAUNCH_V(KS, SB, WPC) do { \
        constexpr size_t SMEM = 4096 * 4 + (size_t)(WPC) * (2 * (1u << (SB)) * 2 + 64 * 4 + 64); \
        int max_g = (total_rings + (WPC) - 1) / (WPC); \
        int g = (grid_ctas > 0 && grid_ctas < max_g) ? grid_ctas : max_g; \
        bvt_hyb_e4m3_viterbi_commit_kernel<KS, SB, WPC><<<g, (WPC) * 32, SMEM, stream>>>( \
            staged_f32, row_scale_f16, g_lut_u16, g_bp_scratch, v_scratch, \
            dot_num_scratch, dot_den_scratch, N, K, inv_lut_rms \
        ); \
    } while (0)

    if (k_step == 3 && s_bits == 11)      LAUNCH_V(3, 11, 4);
    else if (k_step == 4 && s_bits == 11) LAUNCH_V(4, 11, 4);
    else if (k_step == 5 && s_bits == 11) LAUNCH_V(5, 11, 4);
    else if (k_step == 5 && s_bits == 10) LAUNCH_V(5, 10, 8);
    else if (k_step == 6 && s_bits == 10) LAUNCH_V(6, 10, 8);
    else if (k_step == 7 && s_bits == 9)  LAUNCH_V(7,  9, 8);
    else if (k_step == 8 && s_bits == 8)  LAUNCH_V(8,  8, 8);
    else return -3;
    #undef LAUNCH_V

    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return (int)err;

    if (refine_row_scale) {
        const int n_k32 = K >> 5;
        const int grid_s = (N + warps_per_cta - 1) / warps_per_cta;
        bvt_finalize_row_scale_f16_kernel<<<grid_s, warps_per_cta * 32, 0, stream>>>(
            dot_num_scratch, dot_den_scratch, row_scale_f16, N, n_k32
        );
        err = cudaGetLastError();
        if (err != cudaSuccess) return (int)err;
    }

    {
        const int total_sb = (N >> 5) * (K >> 6);
        const int grid_p = (total_sb + warps_per_cta - 1) / warps_per_cta;
        #define LAUNCH_P(KS, SB) \
            bvt_pack_vsteps_n32k64_kernel<KS, SB><<<grid_p, warps_per_cta * 32, 0, stream>>>( \
                v_scratch, codes_u8, N, K)
        if (k_step == 3 && s_bits == 11)      LAUNCH_P(3, 11);
        else if (k_step == 4 && s_bits == 11) LAUNCH_P(4, 11);
        else if (k_step == 5 && s_bits == 11) LAUNCH_P(5, 11);
        else if (k_step == 5 && s_bits == 10) LAUNCH_P(5, 10);
        else if (k_step == 6 && s_bits == 10) LAUNCH_P(6, 10);
        else if (k_step == 7 && s_bits == 9)  LAUNCH_P(7,  9);
        else if (k_step == 8 && s_bits == 8)  LAUNCH_P(8,  8);
        else return -4;
        #undef LAUNCH_P
        err = cudaGetLastError();
        if (err != cudaSuccess) return (int)err;
    }

    return 0;
}
