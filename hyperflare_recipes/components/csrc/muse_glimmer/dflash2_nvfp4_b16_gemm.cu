// SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
// SPDX-License-Identifier: Apache-2.0
//
// Fused W4A16_NVFP4 (gs=16, packed E2M1 U8 + FP8 E4M3 group scale + FP32
// tensor scale) B=16 Tensor-Core GEMM megakernels for the DFlash-2 drafter
// (meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant) on SM120a / SM121a.
//
// Architecture (zero SMEM, zero __syncthreads(), zero stack, 0/0 B spills):
//   - Sector-aligned K-contiguous loads across lanes t=0..3 with __shfl_sync
//     exchange (1.0x DRAM sector efficiency vs 4.0x amplification in naive B).
//   - 6-op dual-PRMT (__byte_perm) E2M1 -> FP16x2 decode + hardware
//     cvt.rn.f16x2.e4m3x2 scale decode + mma.sync.aligned.m16n8k16.
//   - Linear (fc/q/k/v/o/down + optional residual): NT=2 output tiles per warp
//     (2x A-fragment reuse), K_TILE=128 ld.global.L1::evict_first.L2::256B.v4.u32,
//     __launch_bounds__(128, 6) -> 80 regs, race-free 2-stage private-slot
//     SPLIT-K (no atomics, no done counters, no cudaMemset).
//   - Fused SwiGLU (gate+up+SiLU*mul): K_TILE=256 full-128B cache-line
//     ld.global.L1::evict_first.L2::evict_first.v8.b32, single pass with zero
//     intermediate gate/up DRAM buffers.
//
// Memory layout matches ModelOpt / safetensors:
//   weight_packed: uint8  [N, K / 2]   (lo nibble = even k, hi nibble = odd k)
//   weight_scale:  e4m3   [N, K / 16]  (per 16-elem K group)
//   weight_scale2: float  scalar       (per-tensor global scale)

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <stdint.h>

__device__ __forceinline__ uint32_t mg5_e2m1x2_to_f16x2(uint8_t byte_val) {
    constexpr uint32_t kLo = 0x3E3C3800u;
    constexpr uint32_t kHi = 0x46444240u;
    const uint32_t hb = __byte_perm(kLo, kHi, (byte_val & 7u) | (byte_val & 0x70u));
    const uint32_t mag = __byte_perm(hb, 0u, 0x1404u);
    const uint32_t sgn = ((static_cast<uint32_t>(byte_val) & 0x08u) << 12) |
                         ((static_cast<uint32_t>(byte_val) & 0x80u) << 24);
    return mag | sgn;
}

__device__ __forceinline__ uint32_t mg5_e4m3_to_f16x2_splat(uint8_t fp8_val) {
    uint32_t out;
    const uint16_t p = static_cast<uint16_t>(fp8_val) | (static_cast<uint16_t>(fp8_val) << 8);
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(out) : "h"(p));
    return out;
}

__device__ __forceinline__ uint4 mg5_ld_u4_l256(const void* ptr) {
    uint4 v;
    asm volatile("ld.global.L1::evict_first.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(ptr));
    return v;
}

__device__ __forceinline__ void mg5_ld_v8_ef(uint32_t v[8], const void* ptr) {
    asm volatile("ld.global.L1::evict_first.L2::evict_first.v8.b32 "
                 "{%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
                 : "=r"(v[0]), "=r"(v[1]), "=r"(v[2]), "=r"(v[3]),
                   "=r"(v[4]), "=r"(v[5]), "=r"(v[6]), "=r"(v[7]) : "l"(ptr));
}

__device__ __forceinline__ void mg5_mma_m16n8k16_f16(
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

__device__ __forceinline__ void mg5_load_a_ldg_bf16(
    uint32_t a[4], const __nv_bfloat16* __restrict__ x,
    int eff_m, int K, int k_off, int g, int t)
{
    const int c0 = k_off + (t << 1);
    if (g < eff_m) {
        const half2 h0 = __float22half2_rn(__bfloat1622float2(
            __ldg(reinterpret_cast<const __nv_bfloat162*>(x + static_cast<size_t>(g) * K + c0))));
        const half2 h2 = __float22half2_rn(__bfloat1622float2(
            __ldg(reinterpret_cast<const __nv_bfloat162*>(x + static_cast<size_t>(g) * K + c0 + 8))));
        a[0] = *reinterpret_cast<const uint32_t*>(&h0);
        a[2] = *reinterpret_cast<const uint32_t*>(&h2);
    } else {
        a[0] = 0u;
        a[2] = 0u;
    }
    if (g + 8 < eff_m) {
        const half2 h1 = __float22half2_rn(__bfloat1622float2(
            __ldg(reinterpret_cast<const __nv_bfloat162*>(x + static_cast<size_t>(g + 8) * K + c0))));
        const half2 h3 = __float22half2_rn(__bfloat1622float2(
            __ldg(reinterpret_cast<const __nv_bfloat162*>(x + static_cast<size_t>(g + 8) * K + c0 + 8))));
        a[1] = *reinterpret_cast<const uint32_t*>(&h1);
        a[3] = *reinterpret_cast<const uint32_t*>(&h3);
    } else {
        a[1] = 0u;
        a[3] = 0u;
    }
}

__device__ __forceinline__ void mg5_deq_mma(
    const uint32_t a[4], uint32_t wx, uint32_t wy, uint32_t sc2,
    int src, int t, float acc[4])
{
    const uint32_t rw = __shfl_sync(0xffffffffu, wx, src);
    const uint32_t ry = __shfl_sync(0xffffffffu, wy, src);
    const uint32_t rs = __shfl_sync(0xffffffffu, sc2, src);
    const half2 sc_h2 = *reinterpret_cast<const half2*>(&rs);
    const uint32_t b0r = mg5_e2m1x2_to_f16x2(static_cast<uint8_t>((rw >> (t << 3)) & 0xFFu));
    const uint32_t b1r = mg5_e2m1x2_to_f16x2(static_cast<uint8_t>((ry >> (t << 3)) & 0xFFu));
    const half2 b0s = __hmul2(*reinterpret_cast<const half2*>(&b0r), sc_h2);
    const half2 b1s = __hmul2(*reinterpret_cast<const half2*>(&b1r), sc_h2);
    const uint32_t b[2] = {
        *reinterpret_cast<const uint32_t*>(&b0s),
        *reinterpret_cast<const uint32_t*>(&b1s),
    };
    mg5_mma_m16n8k16_f16(acc, a, b, acc);
}

// -----------------------------------------------------------------------------
// 1. Race-free 2-stage SPLIT-K W4A16_NVFP4 B=16 linear GEMM (NT=2, K_TILE=128,
//    L2::256B prefetch, 80 regs, 0/0 B spills, 0 B SMEM, 0 barriers).
//    Stage 1 grid: (N / 64, split_k), Block: 128 threads (4 warps x 16 cols).
// -----------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(128, 6)
void dflash2_nvfp4_b16_gemm_linear_sk_stage1(
    const __nv_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ w_packed,
    const uint8_t* __restrict__ w_scale,
    float* __restrict__ c_tmp,
    int M, int K, int N, int split_k)
{
    const int cta_n = blockIdx.x << 6;
    const int sk = blockIdx.y;
    if (cta_n >= N || M <= 0 || K <= 0 || N <= 0 || split_k <= 0 ||
        (K & 127) != 0 || (N & 63) != 0) return;

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int base_lane = lane & ~3;
    const int n_base0 = cta_n + (warp << 4);
    const int eff_m = (M < 16) ? M : 16;

    const int k_tiles = K >> 7;
    const int kt0 = (k_tiles * sk) / split_k;
    const int kt1 = (k_tiles * (sk + 1)) / split_k;
    if (kt0 >= kt1) return;

    const size_t kh = static_cast<size_t>(K >> 1);
    const size_t kg = static_cast<size_t>(K >> 4);
    const uint8_t* wp_p[2];
    const uint8_t* ws_p[2];
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        const size_t rw = static_cast<size_t>(n_base0 + (i << 3) + g);
        wp_p[i] = w_packed + rw * kh + static_cast<size_t>(kt0) * 64u + (t << 4);
        ws_p[i] = w_scale  + rw * kg + static_cast<size_t>(kt0) * 8u + (t << 1);
    }

    float acc[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
    for (int kt = kt0; kt < kt1; ++kt) {
        uint4 w[2];
        uint16_t sp[2];
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            w[i] = mg5_ld_u4_l256(wp_p[i]);
            sp[i] = __ldg(reinterpret_cast<const uint16_t*>(ws_p[i]));
            wp_p[i] += 64;
            ws_p[i] += 8;
        }
        uint32_t sc0[2], sc1[2];
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            sc0[i] = mg5_e4m3_to_f16x2_splat(static_cast<uint8_t>(sp[i] & 0xFFu));
            sc1[i] = mg5_e4m3_to_f16x2_splat(static_cast<uint8_t>(sp[i] >> 8));
        }
        const int kb = kt << 7;
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            const int src = base_lane | s;
            uint32_t a0[4], a1[4];
            mg5_load_a_ldg_bf16(a0, x, eff_m, K, kb + (s << 5), g, t);
            mg5_load_a_ldg_bf16(a1, x, eff_m, K, kb + (s << 5) + 16, g, t);
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                mg5_deq_mma(a0, w[i].x, w[i].y, sc0[i], src, t, acc[i]);
                mg5_deq_mma(a1, w[i].z, w[i].w, sc1[i], src, t, acc[i]);
            }
        }
    }

    const size_t base = static_cast<size_t>(sk) * M * N;
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int col0 = n_base0 + (i << 3) + (t << 1);
        if (g < eff_m) {
            *reinterpret_cast<float2*>(c_tmp + base + static_cast<size_t>(g) * N + col0) =
                make_float2(acc[i][0], acc[i][1]);
        }
        if (g + 8 < eff_m) {
            *reinterpret_cast<float2*>(c_tmp + base + static_cast<size_t>(g + 8) * N + col0) =
                make_float2(acc[i][2], acc[i][3]);
        }
    }
}

extern "C" __global__ __launch_bounds__(256, 4)
void dflash2_nvfp4_b16_splitk_reduce(
    const float* __restrict__ c_tmp,
    const __nv_bfloat16* __restrict__ residual,
    __nv_bfloat16* __restrict__ out,
    int M, int N, int split_k, float scale2)
{
    const int idx2 = blockIdx.x * blockDim.x + threadIdx.x;
    const int eff_m = (M < 16) ? M : 16;
    if (eff_m <= 0 || N <= 0 || split_k <= 0 || (N & 1) != 0) return;
    if (idx2 >= ((eff_m * N) >> 1)) return;
    const int off = idx2 << 1;
    const size_t stride = static_cast<size_t>(M) * N;
    float s0 = 0.0f, s1 = 0.0f;
    for (int sk = 0; sk < split_k; ++sk) {
        const float2 p = *reinterpret_cast<const float2*>(c_tmp + static_cast<size_t>(sk) * stride + off);
        s0 += p.x;
        s1 += p.y;
    }
    s0 *= scale2;
    s1 *= scale2;
    if (residual) {
        const float2 rf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(residual + off));
        s0 += rf.x;
        s1 += rf.y;
    }
    *reinterpret_cast<__nv_bfloat162*>(out + off) = __floats2bfloat162_rn(s0, s1);
}

// -----------------------------------------------------------------------------
// 2. Single-pass fused gate_proj + up_proj + SiLU(gate)*up -> BF16
//    (K_TILE=256 full-128B cache-line v8.b32 L1::evict_first.L2::evict_first,
//    0 B SMEM, 0 barriers, 0/0 B spills; 192.5 GB/s = 70.5% roof on GB10).
//    Grid: (N / 32), Block: 128 threads (4 warps x 8 cols).
// -----------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(128, 4)
void dflash2_nvfp4_b16_gemm_swiglu_k256(
    const __nv_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ gate_packed,
    const uint8_t* __restrict__ gate_scale,
    const uint8_t* __restrict__ up_packed,
    const uint8_t* __restrict__ up_scale,
    __nv_bfloat16* __restrict__ out,
    int M, int K, int N, float gate_scale2, float up_scale2)
{
    const int cta_n = blockIdx.x << 5;
    if (cta_n >= N || M <= 0 || K <= 0 || N <= 0 || (K & 255) != 0 || (N & 31) != 0) return;

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int base_lane = lane & ~3;
    const int n_base = cta_n + (warp << 3);
    const int rw = n_base + g;
    const int eff_m = (M < 16) ? M : 16;

    const int k_tiles = K >> 8;
    const size_t woff = static_cast<size_t>(rw) * (K >> 1) + (t << 5);
    const size_t soff = static_cast<size_t>(rw) * (K >> 4) + (t << 2);
    const uint8_t* gp_p = gate_packed + woff;
    const uint8_t* gs_p = gate_scale  + soff;
    const uint8_t* up_p = up_packed   + woff;
    const uint8_t* us_p = up_scale    + soff;

    float ag[4] = {0.f, 0.f, 0.f, 0.f};
    float au[4] = {0.f, 0.f, 0.f, 0.f};
    for (int kt = 0; kt < k_tiles; ++kt) {
        uint32_t gw[8], uw[8];
        mg5_ld_v8_ef(gw, gp_p);
        const uint32_t gsp = __ldg(reinterpret_cast<const uint32_t*>(gs_p));
        mg5_ld_v8_ef(uw, up_p);
        const uint32_t usp = __ldg(reinterpret_cast<const uint32_t*>(us_p));
        gp_p += 128;
        gs_p += 16;
        up_p += 128;
        us_p += 16;
        const uint32_t gsc[4] = {
            mg5_e4m3_to_f16x2_splat(static_cast<uint8_t>(gsp & 0xFFu)),
            mg5_e4m3_to_f16x2_splat(static_cast<uint8_t>((gsp >> 8) & 0xFFu)),
            mg5_e4m3_to_f16x2_splat(static_cast<uint8_t>((gsp >> 16) & 0xFFu)),
            mg5_e4m3_to_f16x2_splat(static_cast<uint8_t>(gsp >> 24)),
        };
        const uint32_t usc[4] = {
            mg5_e4m3_to_f16x2_splat(static_cast<uint8_t>(usp & 0xFFu)),
            mg5_e4m3_to_f16x2_splat(static_cast<uint8_t>((usp >> 8) & 0xFFu)),
            mg5_e4m3_to_f16x2_splat(static_cast<uint8_t>((usp >> 16) & 0xFFu)),
            mg5_e4m3_to_f16x2_splat(static_cast<uint8_t>(usp >> 24)),
        };
        const int kb = kt << 8;
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            const int src = base_lane | s;
            const int sb = kb + (s << 6);
            #pragma unroll
            for (int kg = 0; kg < 4; ++kg) {
                uint32_t a[4];
                mg5_load_a_ldg_bf16(a, x, eff_m, K, sb + (kg << 4), g, t);
                mg5_deq_mma(a, gw[kg * 2], gw[kg * 2 + 1], gsc[kg], src, t, ag);
                mg5_deq_mma(a, uw[kg * 2], uw[kg * 2 + 1], usc[kg], src, t, au);
            }
        }
    }

    auto silu_mul = [](float a, float b) -> float {
        return (a / (1.0f + expf(-a))) * b;
    };
    const int col0 = n_base + (t << 1);
    if (g < eff_m) {
        *reinterpret_cast<__nv_bfloat162*>(out + static_cast<size_t>(g) * N + col0) =
            __floats2bfloat162_rn(
                silu_mul(ag[0] * gate_scale2, au[0] * up_scale2),
                silu_mul(ag[1] * gate_scale2, au[1] * up_scale2));
    }
    if (g + 8 < eff_m) {
        *reinterpret_cast<__nv_bfloat162*>(out + static_cast<size_t>(g + 8) * N + col0) =
            __floats2bfloat162_rn(
                silu_mul(ag[2] * gate_scale2, au[2] * up_scale2),
                silu_mul(ag[3] * gate_scale2, au[3] * up_scale2));
    }
}
