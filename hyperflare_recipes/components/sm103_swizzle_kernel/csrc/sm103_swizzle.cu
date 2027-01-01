// SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
// SPDX-License-Identifier: Apache-2.0

// SM103 Programmatic-Dependent-Launch (PDL) F8_128x4 scale swizzle, BF16->MXFP8 quantizer,
// split-Engram FP8 packer, fused mHC+Engram gate+seam norm kernel, standalone PDL RMSNorm->F8_128x4,
// and PDL 1-pass shifted-mHC seam norm kernel.
#include <torch/extension.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cooperative_groups.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdint>

namespace cg = cooperative_groups;

namespace {

__device__ __forceinline__ float redux_max_f32(float v) {
    uint32_t u = __float_as_uint(v);
    if (u == 0x80000000u) u = 0u;
    uint32_t ord = u ^ ((u & 0x80000000u) ? 0xffffffffu : 0x80000000u);
    uint32_t best_ord = __reduce_max_sync(0xffffffffu, ord);
    uint32_t best_u = best_ord ^ ((best_ord & 0x80000000u) ? 0x80000000u : 0xffffffffu);
    return __uint_as_float(best_u);
}

__device__ __forceinline__ float warp_sum_f32(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_down_sync(0xffffffffu, v, offset);
    }
    return v;
}

__device__ __forceinline__ float warp_sum_all_f32(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, offset);
    }
    return v;
}

__device__ __forceinline__ float group8_max_f32(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 4));
    return v;
}

__device__ __forceinline__ float group4_max_f32(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
    return v;
}

__device__ __forceinline__ float round_tf32(float v) {
    uint32_t bits;
    asm("cvt.rna.tf32.f32 %0, %1;" : "=r"(bits) : "f"(v));
    return __uint_as_float(bits);
}

__device__ __forceinline__ uint32_t quantize4_fp8(const float (&yf)[4], float inv_scale) {
    const uint32_t b0 = static_cast<uint8_t>(__nv_cvt_float_to_fp8(yf[0] * inv_scale, __NV_SATFINITE, __NV_E4M3));
    const uint32_t b1 = static_cast<uint8_t>(__nv_cvt_float_to_fp8(yf[1] * inv_scale, __NV_SATFINITE, __NV_E4M3));
    const uint32_t b2 = static_cast<uint8_t>(__nv_cvt_float_to_fp8(yf[2] * inv_scale, __NV_SATFINITE, __NV_E4M3));
    const uint32_t b3 = static_cast<uint8_t>(__nv_cvt_float_to_fp8(yf[3] * inv_scale, __NV_SATFINITE, __NV_E4M3));
    return b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
}

__device__ __forceinline__ void pdl_wait() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    cudaGridDependencySynchronize();
#endif
}

__device__ __forceinline__ void pdl_launch_dependents() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    cudaTriggerProgrammaticLaunchCompletion();
#endif
}

__global__ void __launch_bounds__(256, 4)
sm103_swizzle_f8_128x4_pdl_kernel(
    const int32_t* __restrict__ src,
    int32_t* __restrict__ dst,
    int64_t src_stride_col,
    int M,
    int K_TILES
) {
    const int kt = blockIdx.x * 8 + (threadIdx.x >> 5);
    const int mb = blockIdx.y;
    const int lane = threadIdx.x & 31;

    asm volatile("griddepcontrol.wait;" ::: "memory");
    if (kt < K_TILES) {
        const int32_t* col_ptr = src + static_cast<int64_t>(kt) * src_stride_col;
        const int r_base = mb * 128 + lane;
        int4 out4;
        out4.x = (r_base + 0 < M) ? col_ptr[r_base + 0] : 0x7F7F7F7F;
        out4.y = (r_base + 32 < M) ? col_ptr[r_base + 32] : 0x7F7F7F7F;
        out4.z = (r_base + 64 < M) ? col_ptr[r_base + 64] : 0x7F7F7F7F;
        out4.w = (r_base + 96 < M) ? col_ptr[r_base + 96] : 0x7F7F7F7F;
        int32_t* tile_dst = dst + (static_cast<int64_t>(mb) * K_TILES + kt) * 128 + lane * 4;
        *reinterpret_cast<int4*>(tile_dst) = out4;
    }
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}


__global__ void __launch_bounds__(128, 8)
sm103_quantize_bf16_f8_128x4_pdl_kernel(
    const __nv_bfloat16* __restrict__ X,
    uint8_t* __restrict__ Y_fp8,
    int32_t* __restrict__ Y_sf,
    int64_t x_stride_m,
    int M,
    int H,
    int K_TILES
) {
    const int m = blockIdx.x;
    const int kt = blockIdx.y;
    const int warp = threadIdx.x >> 5;  // 0..3 (4 x 32-element groups = 128 cols)
    const int lane = threadIdx.x & 31;
    __shared__ uint32_t s_exp[4];

    asm volatile("griddepcontrol.wait;" ::: "memory");
    const int col = kt * 128 + warp * 32 + lane;
    const float vf = __bfloat162float(X[static_cast<int64_t>(m) * x_stride_m + col]);
    const float amax = redux_max_f32(fabsf(vf));
    const float raw_sf = fmaxf(amax * (1.0f / 448.0f), 1e-30f);
    const uint32_t exp_u8 = ((__float_as_uint(raw_sf) + 0x7FFFFFu) >> 23) & 0xFFu;
    const float scale_f = __uint_as_float(exp_u8 << 23);
    const uint32_t q = static_cast<uint8_t>(
        __nv_cvt_float_to_fp8(vf / scale_f, __NV_SATFINITE, __NV_E4M3));

    uint32_t pack = q;
    pack |= __shfl_down_sync(0xffffffffu, q, 1) << 8;
    pack |= __shfl_down_sync(0xffffffffu, q, 2) << 16;
    pack |= __shfl_down_sync(0xffffffffu, q, 3) << 24;
    if ((lane & 3) == 0) {
        reinterpret_cast<uint32_t*>(Y_fp8 + static_cast<int64_t>(m) * H + kt * 128 + warp * 32)[lane >> 2] = pack;
    }
    if (lane == 0) {
        s_exp[warp] = exp_u8;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        const uint32_t packed_sf = s_exp[0] | (s_exp[1] << 8) | (s_exp[2] << 16) | (s_exp[3] << 24);
        const int64_t dst_off = (static_cast<int64_t>(m / 128) * K_TILES + kt) * 128
                                + (m & 31) * 4 + ((m & 127) >> 5);
        Y_sf[dst_off] = static_cast<int32_t>(packed_sf);
    }
    if ((M & 127) != 0 && m == 0) {
        const int in_tile = threadIdx.x;  // 0..127
        if (in_tile >= (M & 127)) {
            const int64_t tail_off = (static_cast<int64_t>(M / 128) * K_TILES + kt) * 128
                                     + (in_tile & 31) * 4 + (in_tile >> 5);
            Y_sf[tail_off] = 0x7F7F7F7F;
        }
    }
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}


// Fused BF16 RMSNorm -> E4M3 FP8 + F8_128x4 swizzled UE8M0 scales (+ optional BF16 output).
// Supports any H > 0 with H % 128 == 0; caches X in dynamic shared memory when H <= 16384.
__global__ void __launch_bounds__(256, 4)
sm103_rmsnorm_f8_128x4_pdl_kernel(
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ W,
    uint8_t* __restrict__ Y_fp8,
    int32_t* __restrict__ Y_sf,
    __nv_bfloat16* __restrict__ Y_bf16,
    int64_t x_stride_m,
    float eps,
    float out_scale,
    int M,
    int H,
    int use_smem_cache
) {
    const int m = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int K_TILES = H >> 7;

    extern __shared__ __align__(16) __nv_bfloat16 s_x[];
    __shared__ float s_red[8];
    __shared__ float s_rstd;

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    cudaGridDependencySynchronize();
#endif

    const __nv_bfloat16* xm = X + static_cast<int64_t>(m) * x_stride_m;
    const bool vec_aligned =
        ((reinterpret_cast<uintptr_t>(xm) & 15u) == 0u) && ((x_stride_m & 7) == 0);

    float sum_sq = 0.0f;
    if (vec_aligned) {
        for (int col = tid * 8; col < H; col += 256 * 8) {
            const uint4 x_u4 = *reinterpret_cast<const uint4*>(xm + col);
            if (use_smem_cache != 0) {
                *reinterpret_cast<uint4*>(s_x + col) = x_u4;
            }
            const __nv_bfloat16* x_b = reinterpret_cast<const __nv_bfloat16*>(&x_u4);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float xf = __bfloat162float(x_b[i]);
                sum_sq += xf * xf;
            }
        }
    } else {
        for (int col = tid; col < H; col += 256) {
            const __nv_bfloat16 xb = xm[col];
            if (use_smem_cache != 0) {
                s_x[col] = xb;
            }
            const float xf = __bfloat162float(xb);
            sum_sq += xf * xf;
        }
    }

    const float w_sum = warp_sum_f32(sum_sq);
    if (lane == 0) {
        s_red[warp] = w_sum;
    }
    __syncthreads();

    if (tid == 0) {
        float total_sq = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            total_sq += s_red[w];
        }
        s_rstd = rsqrtf(total_sq * (1.0f / static_cast<float>(H)) + eps) * out_scale;
    }
    __syncthreads();

    const float rstd = s_rstd;
    const __nv_bfloat16* x_src = (use_smem_cache != 0) ? s_x : xm;
    __nv_bfloat16* y_bf16_m = (Y_bf16 != nullptr) ? (Y_bf16 + static_cast<int64_t>(m) * H) : nullptr;
    uint8_t* y_fp8_m = Y_fp8 + static_cast<int64_t>(m) * H;
    const int64_t m_tile_base = (static_cast<int64_t>(m / 128) * K_TILES) * 128
                                + (m & 31) * 4 + ((m & 127) >> 5);

    for (int kt = warp; kt < K_TILES; kt += 8) {
        uint32_t packed_sf = 0u;
        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            const int grp = kt * 4 + g;
            const int col = grp * 32 + lane;
            const float xf = __bfloat162float(x_src[col]);
            const float wf = __bfloat162float(W[col]);
            const __nv_bfloat16 yb = __float2bfloat16_rn(xf * rstd * wf);
            if (y_bf16_m != nullptr) {
                y_bf16_m[col] = yb;
            }

            const float yf = __bfloat162float(yb);
            const float amax = redux_max_f32(fabsf(yf));
            const float raw_sf = fmaxf(amax * (1.0f / 448.0f), 1e-30f);
            const uint32_t raw_exp = ((__float_as_uint(raw_sf) + 0x7FFFFFu) >> 23) & 0xFFu;
            const uint32_t exp_u8 = raw_exp < 1u ? 1u : (raw_exp > 253u ? 253u : raw_exp);
            const float inv_scale = __uint_as_float((254u - exp_u8) << 23);
            const uint32_t q = static_cast<uint8_t>(
                __nv_cvt_float_to_fp8(yf * inv_scale, __NV_SATFINITE, __NV_E4M3));

            uint32_t pack = q;
            pack |= __shfl_down_sync(0xffffffffu, q, 1) << 8;
            pack |= __shfl_down_sync(0xffffffffu, q, 2) << 16;
            pack |= __shfl_down_sync(0xffffffffu, q, 3) << 24;
            if ((lane & 3) == 0) {
                reinterpret_cast<uint32_t*>(y_fp8_m + grp * 32)[lane >> 2] = pack;
            }
            packed_sf |= (exp_u8 << (g * 8));
        }
        if (lane == 0) {
            Y_sf[m_tile_base + static_cast<int64_t>(kt) * 128] = static_cast<int32_t>(packed_sf);
        }
    }

    if ((M & 127) != 0 && m == 0) {
        const int tail_start = M & 127;
        const int64_t tail_tile_base = static_cast<int64_t>(M / 128) * K_TILES * 128;
        for (int idx = tid; idx < 128 * K_TILES; idx += 256) {
            const int in_tile = idx & 127;
            const int kt = idx >> 7;
            if (in_tile >= tail_start) {
                const int64_t tail_off = tail_tile_base + static_cast<int64_t>(kt) * 128
                                         + (in_tile & 31) * 4 + (in_tile >> 5);
                Y_sf[tail_off] = 0x7F7F7F7F;
            }
        }
    }

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    cudaTriggerProgrammaticLaunchCompletion();
#endif
}

// Fused 1-pass shifted-mHC pre-mix + RMSNorm + E4M3 FP8 cast + scale layout writer.
// Specialised for hidden_size == 5120, hc_mult == 4.
// mode == 0: F8_128x4 swizzled Y_sf (with 0x7F7F7F7F tail padding when M % 128 != 0).
// mode == 1: MegaMoE routed Y_sf (strided [M, 40]) + optional Y_shared_sf (shared_block_m > 0).
template <int RANK>
struct Steer1PassSmem {
    float red_dot[RANK][8];
    float coeff[RANK];
};
template <>
struct Steer1PassSmem<0> {};

template <int STEER_RANK>
__device__ __forceinline__ void sm103_mhc_seam_1pass_pdl_impl(
    const __nv_bfloat16* __restrict__ X,         // [M, 5120]
    const __nv_bfloat16* __restrict__ Res,       // [M, 4, 5120]
    const float* __restrict__ PrevPre,           // [M, 4]
    const float* __restrict__ PostMix,           // [M, 4]
    const float* __restrict__ Comb,              // [M, 4, 4]
    const __nv_bfloat16* __restrict__ WNorm,     // [5120]
    const float* __restrict__ Basis,             // [STEER_RANK, 5120] or nullptr
    const float* __restrict__ ReadBasis,         // [STEER_RANK, 5120] or nullptr
    const float* __restrict__ Strength,          // optional [1] or [STEER_RANK]
    const float* __restrict__ TokenScale,        // [M, 1] or nullptr
    __nv_bfloat16* __restrict__ XSteered,        // [M, 5120] or nullptr
    __nv_bfloat16* __restrict__ YBf16,           // [M, 5120]
    uint8_t* __restrict__ YFp8,                  // [M, 5120]
    int32_t* __restrict__ YSf,                   // F8_128x4 or routed SF
    int32_t* __restrict__ YSharedSf,             // optional MegaMoE shared SF
    int64_t r_sf_stride_m,
    int64_t r_sf_stride_k,
    int64_t s_sf_stride_m,
    int64_t s_sf_stride_k,
    int64_t scale_row_stride,
    int64_t strength_stride,
    float strength_scalar,
    float norm_eps,
    float out_scale,
    int M,
    int mode,
    int shared_block_m
) {
    constexpr int H = 5120;
    constexpr int K_TILES = H / 128;  // 40
    const int m = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    __shared__ __align__(16) __nv_bfloat16 s_hin[H];
    __shared__ Steer1PassSmem<STEER_RANK> s_steer;
    __shared__ float s_red[8];
    __shared__ float s_rstd;

    pdl_wait();

    const __nv_bfloat16* xm = X + static_cast<int64_t>(m) * H;
    float s = 0.0f;
    float coeff[STEER_RANK > 0 ? STEER_RANK : 1];
    if constexpr (STEER_RANK > 0) {
        s = TokenScale[static_cast<int64_t>(m) * scale_row_stride];
        if (Strength == nullptr) {
            if (strength_scalar == 0.0f) {
                s = 0.0f;
            }
        } else {
            bool any_nonzero = false;
            #pragma unroll
            for (int r = 0; r < STEER_RANK; ++r) {
                any_nonzero |= (Strength[r * strength_stride] != 0.0f);
            }
            if (!any_nonzero) {
                s = 0.0f;
            }
        }
        if (s != 0.0f) {
            float d[STEER_RANK];
            #pragma unroll
            for (int r = 0; r < STEER_RANK; ++r) {
                d[r] = 0.0f;
            }
            for (int col = tid * 8; col < H; col += 256 * 8) {
                const uint4 x_u4 = *reinterpret_cast<const uint4*>(xm + col);
                const nv_bfloat162* x_b2 = reinterpret_cast<const nv_bfloat162*>(&x_u4);
                const float2 xf0 = __bfloat1622float2(x_b2[0]);
                const float2 xf1 = __bfloat1622float2(x_b2[1]);
                const float2 xf2 = __bfloat1622float2(x_b2[2]);
                const float2 xf3 = __bfloat1622float2(x_b2[3]);
                #pragma unroll
                for (int r = 0; r < STEER_RANK; ++r) {
                    const float* rb_ptr = ReadBasis + static_cast<int64_t>(r) * H + col;
                    const float4 rb0 = __ldg(reinterpret_cast<const float4*>(rb_ptr + 0));
                    const float4 rb1 = __ldg(reinterpret_cast<const float4*>(rb_ptr + 4));
                    d[r] += xf0.x * rb0.x + xf0.y * rb0.y + xf1.x * rb0.z + xf1.y * rb0.w
                          + xf2.x * rb1.x + xf2.y * rb1.y + xf3.x * rb1.z + xf3.y * rb1.w;
                }
            }
            #pragma unroll
            for (int r = 0; r < STEER_RANK; ++r) {
                const float wd = warp_sum_f32(d[r]);
                if (lane == 0) {
                    s_steer.red_dot[r][warp] = wd;
                }
            }
            __syncthreads();
            if (tid < STEER_RANK) {
                float total_d = 0.0f;
                #pragma unroll
                for (int w = 0; w < 8; ++w) {
                    total_d += s_steer.red_dot[tid][w];
                }
                const float str_r = (Strength != nullptr) ? Strength[tid * strength_stride] : strength_scalar;
                s_steer.coeff[tid] = total_d * (s * str_r);
            }
            __syncthreads();
        }
        #pragma unroll
        for (int r = 0; r < STEER_RANK; ++r) {
            coeff[r] = (s != 0.0f) ? s_steer.coeff[r] : 0.0f;
        }
    }

    const float p0 = PrevPre[m * 4 + 0];
    const float p1 = PrevPre[m * 4 + 1];
    const float p2 = PrevPre[m * 4 + 2];
    const float p3 = PrevPre[m * 4 + 3];

    const float po0 = PostMix[m * 4 + 0];
    const float po1 = PostMix[m * 4 + 1];
    const float po2 = PostMix[m * 4 + 2];
    const float po3 = PostMix[m * 4 + 3];

    const float* cm = Comb + m * 16;
    const float c00 = cm[0],  c01 = cm[1],  c02 = cm[2],  c03 = cm[3];
    const float c10 = cm[4],  c11 = cm[5],  c12 = cm[6],  c13 = cm[7];
    const float c20 = cm[8],  c21 = cm[9],  c22 = cm[10], c23 = cm[11];
    const float c30 = cm[12], c31 = cm[13], c32 = cm[14], c33 = cm[15];

    const __nv_bfloat16* rm = Res + static_cast<int64_t>(m) * (4 * H);

    float hin_sq = 0.0f;
    for (int col = tid * 8; col < H; col += 256 * 8) {
        uint4 x_u4 = *reinterpret_cast<const uint4*>(xm + col);
        if constexpr (STEER_RANK > 0) {
            if (s != 0.0f) {
                const nv_bfloat162* x_b2 = reinterpret_cast<const nv_bfloat162*>(&x_u4);
                float2 xf0 = __bfloat1622float2(x_b2[0]);
                float2 xf1 = __bfloat1622float2(x_b2[1]);
                float2 xf2 = __bfloat1622float2(x_b2[2]);
                float2 xf3 = __bfloat1622float2(x_b2[3]);
                #pragma unroll
                for (int r = 0; r < STEER_RANK; ++r) {
                    const float* b_ptr = Basis + static_cast<int64_t>(r) * H + col;
                    const float4 b0 = __ldg(reinterpret_cast<const float4*>(b_ptr + 0));
                    const float4 b1 = __ldg(reinterpret_cast<const float4*>(b_ptr + 4));
                    const float cr = coeff[r];
                    xf0.x -= cr * b0.x;
                    xf0.y -= cr * b0.y;
                    xf1.x -= cr * b0.z;
                    xf1.y -= cr * b0.w;
                    xf2.x -= cr * b1.x;
                    xf2.y -= cr * b1.y;
                    xf3.x -= cr * b1.z;
                    xf3.y -= cr * b1.w;
                }
                nv_bfloat162* xs_b2 = reinterpret_cast<nv_bfloat162*>(&x_u4);
                xs_b2[0] = __floats2bfloat162_rn(xf0.x, xf0.y);
                xs_b2[1] = __floats2bfloat162_rn(xf1.x, xf1.y);
                xs_b2[2] = __floats2bfloat162_rn(xf2.x, xf2.y);
                xs_b2[3] = __floats2bfloat162_rn(xf3.x, xf3.y);
            }
            *reinterpret_cast<uint4*>(XSteered + static_cast<int64_t>(m) * H + col) = x_u4;
        }
        const uint4 r0_u4 = *reinterpret_cast<const uint4*>(rm + 0 * H + col);
        const uint4 r1_u4 = *reinterpret_cast<const uint4*>(rm + 1 * H + col);
        const uint4 r2_u4 = *reinterpret_cast<const uint4*>(rm + 2 * H + col);
        const uint4 r3_u4 = *reinterpret_cast<const uint4*>(rm + 3 * H + col);

        const __nv_bfloat16* x_b = reinterpret_cast<const __nv_bfloat16*>(&x_u4);
        const __nv_bfloat16* r0_b = reinterpret_cast<const __nv_bfloat16*>(&r0_u4);
        const __nv_bfloat16* r1_b = reinterpret_cast<const __nv_bfloat16*>(&r1_u4);
        const __nv_bfloat16* r2_b = reinterpret_cast<const __nv_bfloat16*>(&r2_u4);
        const __nv_bfloat16* r3_b = reinterpret_cast<const __nv_bfloat16*>(&r3_u4);

        uint4 hin_u4;
        __nv_bfloat16* hin_b = reinterpret_cast<__nv_bfloat16*>(&hin_u4);

        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float xf = __bfloat162float(x_b[i]);
            const float rf0 = __bfloat162float(r0_b[i]);
            const float rf1 = __bfloat162float(r1_b[i]);
            const float rf2 = __bfloat162float(r2_b[i]);
            const float rf3 = __bfloat162float(r3_b[i]);
            const float nr0 = __bfloat162float(__float2bfloat16_rn(
                po0 * xf + c00 * rf0 + c10 * rf1 + c20 * rf2 + c30 * rf3));
            const float nr1 = __bfloat162float(__float2bfloat16_rn(
                po1 * xf + c01 * rf0 + c11 * rf1 + c21 * rf2 + c31 * rf3));
            const float nr2 = __bfloat162float(__float2bfloat16_rn(
                po2 * xf + c02 * rf0 + c12 * rf1 + c22 * rf2 + c32 * rf3));
            const float nr3 = __bfloat162float(__float2bfloat16_rn(
                po3 * xf + c03 * rf0 + c13 * rf1 + c23 * rf2 + c33 * rf3));
            const __nv_bfloat16 hb = __float2bfloat16_rn(
                p0 * nr0 + p1 * nr1 + p2 * nr2 + p3 * nr3);
            hin_b[i] = hb;
            const float hf = __bfloat162float(hb);
            hin_sq += hf * hf;
        }
        *reinterpret_cast<uint4*>(&s_hin[col]) = hin_u4;
    }

    const float whin = warp_sum_f32(hin_sq);
    if (lane == 0) {
        s_red[warp] = whin;
    }
    __syncthreads();

    if (tid == 0) {
        float total_sq = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            total_sq += s_red[w];
        }
        s_rstd = rsqrtf(total_sq * (1.0f / static_cast<float>(H)) + norm_eps) * out_scale;
    }
    __syncthreads();

    const float rstd = s_rstd;
    __nv_bfloat16* y_bf16_m = YBf16 + static_cast<int64_t>(m) * H;
    uint8_t* y_fp8_m = YFp8 + static_cast<int64_t>(m) * H;
    const int64_t m_tile_base = (static_cast<int64_t>(m / 128) * K_TILES) * 128
                                + (m & 31) * 4 + ((m & 127) >> 5);
    int64_t shared_dst_row = 0;
    if (mode != 0 && shared_block_m > 0) {
        const int aligned_block_m = ((shared_block_m + 127) / 128) * 128;
        const int blk = m / shared_block_m;
        const int in_blk = m % shared_block_m;
        shared_dst_row = static_cast<int64_t>(blk) * aligned_block_m
                         + (in_blk / 128) * 128
                         + (in_blk & 31) * 4
                         + ((in_blk & 127) >> 5);
    }

    for (int kt = warp; kt < K_TILES; kt += 8) {
        uint32_t packed_sf = 0u;
        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            const int grp = kt * 4 + g;
            const int col = grp * 32 + lane;
            const float hf = __bfloat162float(s_hin[col]);
            const float wf = __bfloat162float(WNorm[col]);
            const __nv_bfloat16 yb = __float2bfloat16_rn(hf * rstd * wf);
            y_bf16_m[col] = yb;

            const float yf = __bfloat162float(yb);
            const float amax = redux_max_f32(fabsf(yf));
            const float raw_sf = fmaxf(amax * (1.0f / 448.0f), 1e-30f);
            const uint32_t raw_exp = ((__float_as_uint(raw_sf) + 0x7FFFFFu) >> 23) & 0xFFu;
            const uint32_t exp_u8 = raw_exp < 1u ? 1u : (raw_exp > 253u ? 253u : raw_exp);
            const float inv_scale = __uint_as_float((254u - exp_u8) << 23);
            const uint32_t q = static_cast<uint8_t>(
                __nv_cvt_float_to_fp8(yf * inv_scale, __NV_SATFINITE, __NV_E4M3));

            uint32_t pack = q;
            pack |= __shfl_down_sync(0xffffffffu, q, 1) << 8;
            pack |= __shfl_down_sync(0xffffffffu, q, 2) << 16;
            pack |= __shfl_down_sync(0xffffffffu, q, 3) << 24;
            if ((lane & 3) == 0) {
                reinterpret_cast<uint32_t*>(y_fp8_m + grp * 32)[lane >> 2] = pack;
            }
            packed_sf |= (exp_u8 << (g * 8));
        }
        if (lane == 0) {
            if (mode == 0) {
                YSf[m_tile_base + static_cast<int64_t>(kt) * 128] = static_cast<int32_t>(packed_sf);
            } else {
                YSf[static_cast<int64_t>(m) * r_sf_stride_m + static_cast<int64_t>(kt) * r_sf_stride_k] =
                    static_cast<int32_t>(packed_sf);
                if (shared_block_m > 0 && YSharedSf != nullptr) {
                    YSharedSf[shared_dst_row * s_sf_stride_m + static_cast<int64_t>(kt) * s_sf_stride_k] =
                        static_cast<int32_t>(packed_sf);
                }
            }
        }
    }

    if (mode == 0 && (M & 127) != 0 && m == 0) {
        const int tail_start = M & 127;
        const int64_t tail_tile_base = static_cast<int64_t>(M / 128) * K_TILES * 128;
        for (int idx = tid; idx < 128 * K_TILES; idx += 256) {
            const int in_tile = idx & 127;
            const int kt = idx >> 7;
            if (in_tile >= tail_start) {
                const int64_t tail_off = tail_tile_base + static_cast<int64_t>(kt) * 128
                                         + (in_tile & 31) * 4 + (in_tile >> 5);
                YSf[tail_off] = 0x7F7F7F7F;
            }
        }
    }

    pdl_launch_dependents();
}

__global__ void __launch_bounds__(256, 4)
sm103_mhc_seam_1pass_pdl_kernel(
    const __nv_bfloat16* __restrict__ X,         // [M, 5120]
    const __nv_bfloat16* __restrict__ Res,       // [M, 4, 5120]
    const float* __restrict__ PrevPre,           // [M, 4]
    const float* __restrict__ PostMix,           // [M, 4]
    const float* __restrict__ Comb,              // [M, 4, 4]
    const __nv_bfloat16* __restrict__ WNorm,     // [5120]
    __nv_bfloat16* __restrict__ YBf16,           // [M, 5120]
    uint8_t* __restrict__ YFp8,                  // [M, 5120]
    int32_t* __restrict__ YSf,                   // F8_128x4 or routed SF
    int32_t* __restrict__ YSharedSf,             // optional MegaMoE shared SF
    int64_t r_sf_stride_m,
    int64_t r_sf_stride_k,
    int64_t s_sf_stride_m,
    int64_t s_sf_stride_k,
    float norm_eps,
    float out_scale,
    int M,
    int mode,
    int shared_block_m
) {
    sm103_mhc_seam_1pass_pdl_impl<0>(
        X, Res, PrevPre, PostMix, Comb, WNorm,
        nullptr, nullptr, nullptr, nullptr, nullptr,
        YBf16, YFp8, YSf, YSharedSf,
        r_sf_stride_m, r_sf_stride_k, s_sf_stride_m, s_sf_stride_k,
        0, 0, 0.0f, norm_eps, out_scale, M, mode, shared_block_m);
}

template <int RANK>
__global__ void __launch_bounds__(256, 4)
sm103_mhc_seam_steered_1pass_pdl_kernel(
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ Res,
    const float* __restrict__ PrevPre,
    const float* __restrict__ PostMix,
    const float* __restrict__ Comb,
    const __nv_bfloat16* __restrict__ WNorm,
    const float* __restrict__ Basis,
    const float* __restrict__ ReadBasis,
    const float* __restrict__ Strength,
    const float* __restrict__ TokenScale,
    __nv_bfloat16* __restrict__ XSteered,
    __nv_bfloat16* __restrict__ YBf16,
    uint8_t* __restrict__ YFp8,
    int32_t* __restrict__ YSf,
    int32_t* __restrict__ YSharedSf,
    int64_t r_sf_stride_m,
    int64_t r_sf_stride_k,
    int64_t s_sf_stride_m,
    int64_t s_sf_stride_k,
    int64_t scale_row_stride,
    int64_t strength_stride,
    float strength_scalar,
    float norm_eps,
    float out_scale,
    int M,
    int mode,
    int shared_block_m
) {
    sm103_mhc_seam_1pass_pdl_impl<RANK>(
        X, Res, PrevPre, PostMix, Comb, WNorm,
        Basis, ReadBasis, Strength, TokenScale, XSteered,
        YBf16, YFp8, YSf, YSharedSf,
        r_sf_stride_m, r_sf_stride_k, s_sf_stride_m, s_sf_stride_k,
        scale_row_stride, strength_stride, strength_scalar,
        norm_eps, out_scale, M, mode, shared_block_m);
}

__global__ void __launch_bounds__(256, 4)
sm103_pack_engram_f8_pdl_kernel(
    const uint8_t* __restrict__ v0,
    const uint8_t* __restrict__ v1,
    const int32_t* __restrict__ s0,
    const int32_t* __restrict__ s1,
    const bool* __restrict__ valid,
    uint8_t* __restrict__ v_out,
    int32_t* __restrict__ sf_out,
    int M,
    int k0,
    int k1,
    int aligned_m,
    int swizzle_128x4
) {
    const int total_k = k0 + k1;
    const int vec_per_row = total_k >> 4;  // 16 bytes per uint4
    const int kt0 = k0 >> 7;
    const int kt1 = k1 >> 7;
    const int total_kt = kt0 + kt1;
    const int64_t total_vecs = static_cast<int64_t>(M) * vec_per_row;
    const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;

    asm volatile("griddepcontrol.wait;" ::: "memory");

    for (int64_t idx = tid; idx < total_vecs; idx += stride) {
        const int r = static_cast<int>(idx / vec_per_row);
        const int col = static_cast<int>((idx % vec_per_row) << 4);
        uint4 val = make_uint4(0u, 0u, 0u, 0u);
        if (valid[r]) {
            if (col < k0) {
                val = *reinterpret_cast<const uint4*>(v0 + static_cast<int64_t>(r) * k0 + col);
            } else {
                val = *reinterpret_cast<const uint4*>(v1 + static_cast<int64_t>(r) * k1 + (col - k0));
            }
        }
        *reinterpret_cast<uint4*>(v_out + static_cast<int64_t>(r) * total_k + col) = val;
    }

    if (swizzle_128x4 != 0) {
        const int m_blocks = (M + 127) >> 7;
        const int64_t total_sf = static_cast<int64_t>(m_blocks) * total_kt * 128;
        for (int64_t idx = tid; idx < total_sf; idx += stride) {
            const int rem = static_cast<int>(idx & 127);
            const int tile = static_cast<int>(idx >> 7);
            const int mb = tile / total_kt;
            const int kt = tile % total_kt;
            const int in_tile = ((rem & 3) << 5) | (rem >> 2);
            const int r = (mb << 7) + in_tile;
            int32_t out_sf = 0x7F7F7F7F;
            if (r < M) {
                if (!valid[r]) {
                    out_sf = 0;
                } else if (kt < kt0) {
                    out_sf = s0[static_cast<int64_t>(r) * kt0 + kt];
                } else {
                    out_sf = s1[static_cast<int64_t>(r) * kt1 + (kt - kt0)];
                }
            }
            sf_out[idx] = out_sf;
        }
    } else {
        const int64_t total_sf = static_cast<int64_t>(total_kt) * aligned_m;
        for (int64_t idx = tid; idx < total_sf; idx += stride) {
            const int kt = static_cast<int>(idx / aligned_m);
            const int r = static_cast<int>(idx % aligned_m);
            int32_t out_sf = 0;
            if (r < M && valid[r]) {
                if (kt < kt0) {
                    out_sf = s0[static_cast<int64_t>(r) * kt0 + kt];
                } else {
                    out_sf = s1[static_cast<int64_t>(r) * kt1 + (kt - kt0)];
                }
            }
            sf_out[idx] = out_sf;
        }
    }

    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}


// Fused mhc_post + engram_gate (+ optional shifted-mHC pre-mix + RMSNorm + F8_128x4 cast).
// Specialised for hidden_size == 5120, hc_mult == 4.
__global__ void __launch_bounds__(256, 4)
sm103_engram_mhc_post_gate_seam_5120_pdl_kernel(
    const __nv_bfloat16* __restrict__ X,            // [M, 5120]
    const __nv_bfloat16* __restrict__ Res,          // [M, 4, 5120]
    const float* __restrict__ PrevPre,              // [M, 4] (may be nullptr when seam_mode == 0)
    const float* __restrict__ PostMix,              // [M, 4]
    const float* __restrict__ Comb,                 // [M, 4, 4]
    const __nv_bfloat16* __restrict__ KV,           // [M, 5, 5120]
    const float* __restrict__ WeightFused,          // [4, 5120]
    const bool* __restrict__ ImageMask,             // [M] or nullptr
    const __nv_bfloat16* __restrict__ WNorm,        // [5120] (may be nullptr when seam_mode == 0)
    __nv_bfloat16* __restrict__ GatedRes,           // [M, 4, 5120]
    __nv_bfloat16* __restrict__ YBf16,              // [M, 5120] (when seam_mode != 0)
    uint8_t* __restrict__ YFp8,                     // [M, 5120] (when seam_mode != 0)
    int32_t* __restrict__ YSf,                      // F8_128x4 (when seam_mode != 0)
    float eng_eps,
    float clamp_val,
    float norm_eps,
    float out_scale,
    int M,
    int seam_mode
) {
    constexpr int H = 5120;
    constexpr int K_TILES = H / 128;  // 40
    const int m = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    __shared__ __align__(16) __nv_bfloat16 s_u[4][H];
    __shared__ float s_red[8][12];
    __shared__ float s_gate[4];
    __shared__ float s_rstd_attn;
    __shared__ uint32_t s_exp[H / 32];  // 160

    asm volatile("griddepcontrol.wait;" ::: "memory");

    const float po0 = PostMix[m * 4 + 0];
    const float po1 = PostMix[m * 4 + 1];
    const float po2 = PostMix[m * 4 + 2];
    const float po3 = PostMix[m * 4 + 3];

    const float* cm = Comb + m * 16;
    const float c00 = cm[0],  c01 = cm[1],  c02 = cm[2],  c03 = cm[3];
    const float c10 = cm[4],  c11 = cm[5],  c12 = cm[6],  c13 = cm[7];
    const float c20 = cm[8],  c21 = cm[9],  c22 = cm[10], c23 = cm[11];
    const float c30 = cm[12], c31 = cm[13], c32 = cm[14], c33 = cm[15];

    const bool is_img = (ImageMask != nullptr) && ImageMask[m];

    float sx[4] = {0.f, 0.f, 0.f, 0.f};
    float sk[4] = {0.f, 0.f, 0.f, 0.f};
    float dt[4] = {0.f, 0.f, 0.f, 0.f};

    const __nv_bfloat16* xm = X + static_cast<int64_t>(m) * H;
    const __nv_bfloat16* rm = Res + static_cast<int64_t>(m) * (4 * H);
    const __nv_bfloat16* kvm = KV + static_cast<int64_t>(m) * (5 * H);

    for (int col = tid * 8; col < H; col += 256 * 8) {
        const uint4 x_u4 = *reinterpret_cast<const uint4*>(xm + col);
        const uint4 r0_u4 = *reinterpret_cast<const uint4*>(rm + 0 * H + col);
        const uint4 r1_u4 = *reinterpret_cast<const uint4*>(rm + 1 * H + col);
        const uint4 r2_u4 = *reinterpret_cast<const uint4*>(rm + 2 * H + col);
        const uint4 r3_u4 = *reinterpret_cast<const uint4*>(rm + 3 * H + col);

        const __nv_bfloat16* x_b = reinterpret_cast<const __nv_bfloat16*>(&x_u4);
        const __nv_bfloat16* r0_b = reinterpret_cast<const __nv_bfloat16*>(&r0_u4);
        const __nv_bfloat16* r1_b = reinterpret_cast<const __nv_bfloat16*>(&r1_u4);
        const __nv_bfloat16* r2_b = reinterpret_cast<const __nv_bfloat16*>(&r2_u4);
        const __nv_bfloat16* r3_b = reinterpret_cast<const __nv_bfloat16*>(&r3_u4);

        uint4 u_out[4];
        __nv_bfloat16* u0_b = reinterpret_cast<__nv_bfloat16*>(&u_out[0]);
        __nv_bfloat16* u1_b = reinterpret_cast<__nv_bfloat16*>(&u_out[1]);
        __nv_bfloat16* u2_b = reinterpret_cast<__nv_bfloat16*>(&u_out[2]);
        __nv_bfloat16* u3_b = reinterpret_cast<__nv_bfloat16*>(&u_out[3]);

        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float xf = __bfloat162float(x_b[i]);
            const float rf0 = __bfloat162float(r0_b[i]);
            const float rf1 = __bfloat162float(r1_b[i]);
            const float rf2 = __bfloat162float(r2_b[i]);
            const float rf3 = __bfloat162float(r3_b[i]);
            u0_b[i] = __float2bfloat16_rn(po0 * xf + c00 * rf0 + c10 * rf1 + c20 * rf2 + c30 * rf3);
            u1_b[i] = __float2bfloat16_rn(po1 * xf + c01 * rf0 + c11 * rf1 + c21 * rf2 + c31 * rf3);
            u2_b[i] = __float2bfloat16_rn(po2 * xf + c02 * rf0 + c12 * rf1 + c22 * rf2 + c32 * rf3);
            u3_b[i] = __float2bfloat16_rn(po3 * xf + c03 * rf0 + c13 * rf1 + c23 * rf2 + c33 * rf3);
        }

        *reinterpret_cast<uint4*>(&s_u[0][col]) = u_out[0];
        *reinterpret_cast<uint4*>(&s_u[1][col]) = u_out[1];
        *reinterpret_cast<uint4*>(&s_u[2][col]) = u_out[2];
        *reinterpret_cast<uint4*>(&s_u[3][col]) = u_out[3];

        if (!is_img) {
            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                const uint4 k_u4 = *reinterpret_cast<const uint4*>(kvm + s * H + col);
                const float4 wf_lo = *reinterpret_cast<const float4*>(WeightFused + s * H + col);
                const float4 wf_hi = *reinterpret_cast<const float4*>(WeightFused + s * H + col + 4);
                const __nv_bfloat16* k_b = reinterpret_cast<const __nv_bfloat16*>(&k_u4);
                const __nv_bfloat16* us_b = reinterpret_cast<const __nv_bfloat16*>(&u_out[s]);
                const float wf_arr[8] = {
                    wf_lo.x, wf_lo.y, wf_lo.z, wf_lo.w,
                    wf_hi.x, wf_hi.y, wf_hi.z, wf_hi.w
                };
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const float uf = __bfloat162float(us_b[i]);
                    const float kf = __bfloat162float(k_b[i]);
                    sx[s] += uf * uf;
                    sk[s] += kf * kf;
                    dt[s] += uf * wf_arr[i] * kf;
                }
            }
        }
    }

    if (!is_img) {
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            const float wsx = warp_sum_f32(sx[s]);
            const float wsk = warp_sum_f32(sk[s]);
            const float wdt = warp_sum_f32(dt[s]);
            if (lane == 0) {
                s_red[warp][s] = wsx;
                s_red[warp][4 + s] = wsk;
                s_red[warp][8 + s] = wdt;
            }
        }
    }
    __syncthreads();

    if (tid < 4) {
        if (is_img) {
            s_gate[tid] = 0.0f;
        } else {
            float tsx = 0.f, tsk = 0.f, tdt = 0.f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) {
                tsx += s_red[w][tid];
                tsk += s_red[w][4 + tid];
                tdt += s_red[w][8 + tid];
            }
            const float rx = rsqrtf(tsx * (1.0f / H) + eng_eps);
            const float rk = rsqrtf(tsk * (1.0f / H) + eng_eps);
            const float z = tdt * rx * rk * rsqrtf(static_cast<float>(H));
            const float mag = fmaxf(fabsf(z), clamp_val);
            const float sr = copysignf(sqrtf(mag), z);
            s_gate[tid] = 1.0f / (1.0f + expf(-sr));
        }
    }
    __syncthreads();

    const float g0 = s_gate[0], g1 = s_gate[1], g2 = s_gate[2], g3 = s_gate[3];
    const float p0 = (seam_mode != 0) ? PrevPre[m * 4 + 0] : 0.f;
    const float p1 = (seam_mode != 0) ? PrevPre[m * 4 + 1] : 0.f;
    const float p2 = (seam_mode != 0) ? PrevPre[m * 4 + 2] : 0.f;
    const float p3 = (seam_mode != 0) ? PrevPre[m * 4 + 3] : 0.f;

    __nv_bfloat16* grm = GatedRes + static_cast<int64_t>(m) * (4 * H);
    float hin_sq = 0.f;

    for (int col = tid * 8; col < H; col += 256 * 8) {
        uint4 u0_u4 = *reinterpret_cast<const uint4*>(&s_u[0][col]);
        uint4 u1_u4 = *reinterpret_cast<const uint4*>(&s_u[1][col]);
        uint4 u2_u4 = *reinterpret_cast<const uint4*>(&s_u[2][col]);
        uint4 u3_u4 = *reinterpret_cast<const uint4*>(&s_u[3][col]);

        if (!is_img) {
            const uint4 v_u4 = *reinterpret_cast<const uint4*>(kvm + 4 * H + col);
            const __nv_bfloat16* v_b = reinterpret_cast<const __nv_bfloat16*>(&v_u4);
            __nv_bfloat16* u0_b = reinterpret_cast<__nv_bfloat16*>(&u0_u4);
            __nv_bfloat16* u1_b = reinterpret_cast<__nv_bfloat16*>(&u1_u4);
            __nv_bfloat16* u2_b = reinterpret_cast<__nv_bfloat16*>(&u2_u4);
            __nv_bfloat16* u3_b = reinterpret_cast<__nv_bfloat16*>(&u3_u4);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float vf = __bfloat162float(v_b[i]);
                u0_b[i] = __float2bfloat16_rn(__bfloat162float(u0_b[i]) + g0 * vf);
                u1_b[i] = __float2bfloat16_rn(__bfloat162float(u1_b[i]) + g1 * vf);
                u2_b[i] = __float2bfloat16_rn(__bfloat162float(u2_b[i]) + g2 * vf);
                u3_b[i] = __float2bfloat16_rn(__bfloat162float(u3_b[i]) + g3 * vf);
            }
        }

        *reinterpret_cast<uint4*>(grm + 0 * H + col) = u0_u4;
        *reinterpret_cast<uint4*>(grm + 1 * H + col) = u1_u4;
        *reinterpret_cast<uint4*>(grm + 2 * H + col) = u2_u4;
        *reinterpret_cast<uint4*>(grm + 3 * H + col) = u3_u4;

        if (seam_mode != 0) {
            const __nv_bfloat16* g0_b = reinterpret_cast<const __nv_bfloat16*>(&u0_u4);
            const __nv_bfloat16* g1_b = reinterpret_cast<const __nv_bfloat16*>(&u1_u4);
            const __nv_bfloat16* g2_b = reinterpret_cast<const __nv_bfloat16*>(&u2_u4);
            const __nv_bfloat16* g3_b = reinterpret_cast<const __nv_bfloat16*>(&u3_u4);
            uint4 hin_u4;
            __nv_bfloat16* hin_b = reinterpret_cast<__nv_bfloat16*>(&hin_u4);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const __nv_bfloat16 hb = __float2bfloat16_rn(
                    p0 * __bfloat162float(g0_b[i]) +
                    p1 * __bfloat162float(g1_b[i]) +
                    p2 * __bfloat162float(g2_b[i]) +
                    p3 * __bfloat162float(g3_b[i]));
                hin_b[i] = hb;
                const float hf = __bfloat162float(hb);
                hin_sq += hf * hf;
            }
            // Safe in-place reuse: every thread has already consumed its own s_u[0..3][col..col+7].
            *reinterpret_cast<uint4*>(&s_u[0][col]) = hin_u4;
        }
    }

    if (seam_mode != 0) {
        const float whin = warp_sum_f32(hin_sq);
        if (lane == 0) {
            s_red[warp][0] = whin;
        }
        __syncthreads();
        if (tid == 0) {
            float total_sq = 0.f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) {
                total_sq += s_red[w][0];
            }
            s_rstd_attn = rsqrtf(total_sq * (1.0f / H) + norm_eps) * out_scale;
        }
        __syncthreads();

        const float rstd_attn = s_rstd_attn;
        __nv_bfloat16* y_bf16_m = YBf16 + static_cast<int64_t>(m) * H;
        uint8_t* y_fp8_m = YFp8 + static_cast<int64_t>(m) * H;

        for (int grp = warp; grp < (H / 32); grp += 8) {
            const int col = grp * 32 + lane;
            const float hf = __bfloat162float(s_u[0][col]);
            const float wf = __bfloat162float(WNorm[col]);
            const __nv_bfloat16 yb = __float2bfloat16_rn(hf * rstd_attn * wf);
            y_bf16_m[col] = yb;

            const float yf = __bfloat162float(yb);
            const float amax = redux_max_f32(fabsf(yf));
            const float raw_sf = fmaxf(amax * (1.0f / 448.0f), 1e-30f);
            const uint32_t raw_exp = ((__float_as_uint(raw_sf) + 0x7FFFFFu) >> 23) & 0xFFu;
            const uint32_t exp_u8 = raw_exp < 1u ? 1u : (raw_exp > 253u ? 253u : raw_exp);
            const float inv_scale = __uint_as_float((254u - exp_u8) << 23);
            const uint32_t q = static_cast<uint8_t>(
                __nv_cvt_float_to_fp8(yf * inv_scale, __NV_SATFINITE, __NV_E4M3));

            uint32_t pack = q;
            pack |= __shfl_down_sync(0xffffffffu, q, 1) << 8;
            pack |= __shfl_down_sync(0xffffffffu, q, 2) << 16;
            pack |= __shfl_down_sync(0xffffffffu, q, 3) << 24;
            if ((lane & 3) == 0) {
                reinterpret_cast<uint32_t*>(y_fp8_m + grp * 32)[lane >> 2] = pack;
            }
            if (lane == 0) {
                s_exp[grp] = exp_u8;
            }
        }
        __syncthreads();

        if (tid < K_TILES) {
            const uint32_t packed_sf =
                s_exp[tid * 4 + 0] |
                (s_exp[tid * 4 + 1] << 8) |
                (s_exp[tid * 4 + 2] << 16) |
                (s_exp[tid * 4 + 3] << 24);
            const int64_t dst_off = (static_cast<int64_t>(m / 128) * K_TILES + tid) * 128
                                    + (m & 31) * 4 + ((m & 127) >> 5);
            YSf[dst_off] = static_cast<int32_t>(packed_sf);
        }
        if ((M & 127) != 0 && m == 0) {
            for (int idx = tid; idx < 128 * K_TILES; idx += 256) {
                const int in_tile = idx & 127;
                const int kt = idx >> 7;
                if (in_tile >= (M & 127)) {
                    const int64_t tail_off = (static_cast<int64_t>(M / 128) * K_TILES + kt) * 128
                                             + (in_tile & 31) * 4 + (in_tile >> 5);
                    YSf[tail_off] = 0x7F7F7F7F;
                }
            }
        }
    }

    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}

// Cluster-8 (DSMEM) fused mHC_post + Engram gate (+ optional RMSNorm->FP8 seam) for M <= 64.
// Grid = (M * 8, 1, 1), Block = (160, 1, 1). Each thread owns 4 columns: col = (cta_rank*160 + tid)*4.
__global__ void __cluster_dims__(8, 1, 1) __launch_bounds__(160, 4)
sm103_engram_mhc_post_gate_seam_5120_cluster8_pdl_kernel(
    const __nv_bfloat16* __restrict__ X,            // [M, 5120]
    const __nv_bfloat16* __restrict__ Res,          // [M, 4, 5120]
    const float* __restrict__ PrevPre,              // [M, 4] (may be nullptr when seam_mode == 0)
    const float* __restrict__ PostMix,              // [M, 4]
    const float* __restrict__ Comb,                 // [M, 4, 4]
    const __nv_bfloat16* __restrict__ KV,           // [M, 5, 5120]
    const float* __restrict__ WeightFused,          // [4, 5120]
    const bool* __restrict__ ImageMask,             // [M] or nullptr
    const __nv_bfloat16* __restrict__ WNorm,        // [5120] (may be nullptr when seam_mode == 0)
    __nv_bfloat16* __restrict__ GatedRes,           // [M, 4, 5120]
    __nv_bfloat16* __restrict__ YBf16,              // [M, 5120] (when seam_mode != 0)
    uint8_t* __restrict__ YFp8,                     // [M, 5120] (when seam_mode != 0)
    int32_t* __restrict__ YSf,                      // F8_128x4 (when seam_mode != 0)
    float eng_eps,
    float clamp_val,
    float norm_eps,
    float out_scale,
    int M,
    int seam_mode
) {
    constexpr int H = 5120;
    constexpr int K_TILES = H / 128;  // 40
    const int m = static_cast<int>(blockIdx.x) >> 3;
    const int tid = static_cast<int>(threadIdx.x);  // 0..159 (5 warps)
    const int warp = tid >> 5;
    const int lane = tid & 31;

    cg::cluster_group cluster = cg::this_cluster();
    const int cta_rank = static_cast<int>(cluster.block_rank());
    const int col = (cta_rank * 160 + tid) * 4;

    __shared__ float s_warp_red[5][12];
    __shared__ float s_cta_red[12];
    __shared__ float s_tot_red[12];
    __shared__ float s_gate[4];
    __shared__ float s_warp_hin[5];
    __shared__ float s_cta_hin;
    __shared__ float s_rstd_attn;

    pdl_wait();

    const float4 post4 = *reinterpret_cast<const float4*>(PostMix + m * 4);
    const float4 c0 = *reinterpret_cast<const float4*>(Comb + m * 16 + 0);
    const float4 c1 = *reinterpret_cast<const float4*>(Comb + m * 16 + 4);
    const float4 c2 = *reinterpret_cast<const float4*>(Comb + m * 16 + 8);
    const float4 c3 = *reinterpret_cast<const float4*>(Comb + m * 16 + 12);

    const bool is_img = (ImageMask != nullptr) && ImageMask[m];

    const __nv_bfloat16* xm = X + static_cast<int64_t>(m) * H + col;
    const __nv_bfloat16* rm = Res + static_cast<int64_t>(m) * (4 * H) + col;
    const __nv_bfloat16* kvm = KV + static_cast<int64_t>(m) * (5 * H) + col;

    const uint2 x_u2 = *reinterpret_cast<const uint2*>(xm);
    const uint2 r0_u2 = *reinterpret_cast<const uint2*>(rm + 0 * H);
    const uint2 r1_u2 = *reinterpret_cast<const uint2*>(rm + 1 * H);
    const uint2 r2_u2 = *reinterpret_cast<const uint2*>(rm + 2 * H);
    const uint2 r3_u2 = *reinterpret_cast<const uint2*>(rm + 3 * H);

    const nv_bfloat162* x_b2 = reinterpret_cast<const nv_bfloat162*>(&x_u2);
    const nv_bfloat162* r0_b2 = reinterpret_cast<const nv_bfloat162*>(&r0_u2);
    const nv_bfloat162* r1_b2 = reinterpret_cast<const nv_bfloat162*>(&r1_u2);
    const nv_bfloat162* r2_b2 = reinterpret_cast<const nv_bfloat162*>(&r2_u2);
    const nv_bfloat162* r3_b2 = reinterpret_cast<const nv_bfloat162*>(&r3_u2);

    uint2 u_u2[4];
    float sx[4] = {0.f, 0.f, 0.f, 0.f};
    float sk[4] = {0.f, 0.f, 0.f, 0.f};
    float dt[4] = {0.f, 0.f, 0.f, 0.f};

    #pragma unroll
    for (int pair = 0; pair < 2; ++pair) {
        const float2 xf = __bfloat1622float2(x_b2[pair]);
        const float2 rf0 = __bfloat1622float2(r0_b2[pair]);
        const float2 rf1 = __bfloat1622float2(r1_b2[pair]);
        const float2 rf2 = __bfloat1622float2(r2_b2[pair]);
        const float2 rf3 = __bfloat1622float2(r3_b2[pair]);

        reinterpret_cast<nv_bfloat162*>(&u_u2[0])[pair] = __floats2bfloat162_rn(
            post4.x * xf.x + c0.x * rf0.x + c1.x * rf1.x + c2.x * rf2.x + c3.x * rf3.x,
            post4.x * xf.y + c0.x * rf0.y + c1.x * rf1.y + c2.x * rf2.y + c3.x * rf3.y);
        reinterpret_cast<nv_bfloat162*>(&u_u2[1])[pair] = __floats2bfloat162_rn(
            post4.y * xf.x + c0.y * rf0.x + c1.y * rf1.x + c2.y * rf2.x + c3.y * rf3.x,
            post4.y * xf.y + c0.y * rf0.y + c1.y * rf1.y + c2.y * rf2.y + c3.y * rf3.y);
        reinterpret_cast<nv_bfloat162*>(&u_u2[2])[pair] = __floats2bfloat162_rn(
            post4.z * xf.x + c0.z * rf0.x + c1.z * rf1.x + c2.z * rf2.x + c3.z * rf3.x,
            post4.z * xf.y + c0.z * rf0.y + c1.z * rf1.y + c2.z * rf2.y + c3.z * rf3.y);
        reinterpret_cast<nv_bfloat162*>(&u_u2[3])[pair] = __floats2bfloat162_rn(
            post4.w * xf.x + c0.w * rf0.x + c1.w * rf1.x + c2.w * rf2.x + c3.w * rf3.x,
            post4.w * xf.y + c0.w * rf0.y + c1.w * rf1.y + c2.w * rf2.y + c3.w * rf3.y);
    }

    if (!is_img) {
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            const uint2 k_u2 = *reinterpret_cast<const uint2*>(kvm + s * H);
            const float4 wf4 = *reinterpret_cast<const float4*>(WeightFused + s * H + col);
            const nv_bfloat162* k_b2 = reinterpret_cast<const nv_bfloat162*>(&k_u2);
            const nv_bfloat162* u_b2 = reinterpret_cast<const nv_bfloat162*>(&u_u2[s]);
            const float2 u0 = __bfloat1622float2(u_b2[0]);
            const float2 u1 = __bfloat1622float2(u_b2[1]);
            const float2 k0 = __bfloat1622float2(k_b2[0]);
            const float2 k1 = __bfloat1622float2(k_b2[1]);
            sx[s] = u0.x * u0.x + u0.y * u0.y + u1.x * u1.x + u1.y * u1.y;
            sk[s] = k0.x * k0.x + k0.y * k0.y + k1.x * k1.x + k1.y * k1.y;
            dt[s] = u0.x * wf4.x * k0.x + u0.y * wf4.y * k0.y + u1.x * wf4.z * k1.x + u1.y * wf4.w * k1.y;
        }
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            const float wsx = warp_sum_f32(sx[s]);
            const float wsk = warp_sum_f32(sk[s]);
            const float wdt = warp_sum_f32(dt[s]);
            if (lane == 0) {
                s_warp_red[warp][s] = wsx;
                s_warp_red[warp][4 + s] = wsk;
                s_warp_red[warp][8 + s] = wdt;
            }
        }
        __syncthreads();
        if (tid < 12) {
            float acc = 0.0f;
            #pragma unroll
            for (int w = 0; w < 5; ++w) {
                acc += s_warp_red[w][tid];
            }
            s_cta_red[tid] = acc;
        }
        cluster.sync();
        if (warp < 3) {
            const int sub = lane >> 3;   // 0..3
            const int peer = lane & 7;   // 0..7
            const int idx = warp * 4 + sub;
            float peer_v = *cluster.map_shared_rank(&s_cta_red[idx], peer);
            peer_v += __shfl_xor_sync(0xffffffffu, peer_v, 4);
            peer_v += __shfl_xor_sync(0xffffffffu, peer_v, 2);
            peer_v += __shfl_xor_sync(0xffffffffu, peer_v, 1);
            if (peer == 0) {
                s_tot_red[idx] = peer_v;
            }
        }
        __syncthreads();
        if (tid < 4) {
            const float tsx = s_tot_red[tid];
            const float tsk = s_tot_red[4 + tid];
            const float tdt = s_tot_red[8 + tid];
            const float rx = rsqrtf(tsx * (1.0f / H) + eng_eps);
            const float rk = rsqrtf(tsk * (1.0f / H) + eng_eps);
            const float z = tdt * rx * rk * rsqrtf(static_cast<float>(H));
            const float mag = fmaxf(fabsf(z), clamp_val);
            const float sr = copysignf(sqrtf(mag), z);
            s_gate[tid] = 1.0f / (1.0f + expf(-sr));
        }
        __syncthreads();
    } else {
        if (tid < 4) {
            s_gate[tid] = 0.0f;
        }
        __syncthreads();
    }

    const float g0 = s_gate[0], g1 = s_gate[1], g2 = s_gate[2], g3 = s_gate[3];
    if (!is_img) {
        const uint2 v_u2 = *reinterpret_cast<const uint2*>(kvm + 4 * H);
        const nv_bfloat162* v_b2 = reinterpret_cast<const nv_bfloat162*>(&v_u2);
        const float gs[4] = {g0, g1, g2, g3};
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            nv_bfloat162* u_b2 = reinterpret_cast<nv_bfloat162*>(&u_u2[s]);
            #pragma unroll
            for (int pair = 0; pair < 2; ++pair) {
                const float2 uf = __bfloat1622float2(u_b2[pair]);
                const float2 vf = __bfloat1622float2(v_b2[pair]);
                u_b2[pair] = __floats2bfloat162_rn(uf.x + gs[s] * vf.x, uf.y + gs[s] * vf.y);
            }
        }
    }

    __nv_bfloat16* grm = GatedRes + static_cast<int64_t>(m) * (4 * H) + col;
    *reinterpret_cast<uint2*>(grm + 0 * H) = u_u2[0];
    *reinterpret_cast<uint2*>(grm + 1 * H) = u_u2[1];
    *reinterpret_cast<uint2*>(grm + 2 * H) = u_u2[2];
    *reinterpret_cast<uint2*>(grm + 3 * H) = u_u2[3];

    if (seam_mode != 0) {
        const float4 prev4 = *reinterpret_cast<const float4*>(PrevPre + m * 4);
        float hf[4];
        float hin_sq = 0.0f;
        #pragma unroll
        for (int pair = 0; pair < 2; ++pair) {
            const float2 g0f = __bfloat1622float2(reinterpret_cast<const nv_bfloat162*>(&u_u2[0])[pair]);
            const float2 g1f = __bfloat1622float2(reinterpret_cast<const nv_bfloat162*>(&u_u2[1])[pair]);
            const float2 g2f = __bfloat1622float2(reinterpret_cast<const nv_bfloat162*>(&u_u2[2])[pair]);
            const float2 g3f = __bfloat1622float2(reinterpret_cast<const nv_bfloat162*>(&u_u2[3])[pair]);
            const float2 h_pair = __bfloat1622float2(__floats2bfloat162_rn(
                prev4.x * g0f.x + prev4.y * g1f.x + prev4.z * g2f.x + prev4.w * g3f.x,
                prev4.x * g0f.y + prev4.y * g1f.y + prev4.z * g2f.y + prev4.w * g3f.y));
            hf[2 * pair + 0] = h_pair.x;
            hf[2 * pair + 1] = h_pair.y;
            hin_sq += h_pair.x * h_pair.x + h_pair.y * h_pair.y;
        }
        const float whin = warp_sum_all_f32(hin_sq);
        if (lane == 0) {
            s_warp_hin[warp] = whin;
        }
        __syncthreads();
        if (tid == 0) {
            s_cta_hin = s_warp_hin[0] + s_warp_hin[1] + s_warp_hin[2] + s_warp_hin[3] + s_warp_hin[4];
        }
        cluster.sync();
        if (warp == 0) {
            float peer_sq = (lane < 8) ? *cluster.map_shared_rank(&s_cta_hin, lane) : 0.0f;
            peer_sq += __shfl_xor_sync(0xffffffffu, peer_sq, 4);
            peer_sq += __shfl_xor_sync(0xffffffffu, peer_sq, 2);
            peer_sq += __shfl_xor_sync(0xffffffffu, peer_sq, 1);
            if (lane == 0) {
                s_rstd_attn = rsqrtf(peer_sq * (1.0f / static_cast<float>(H)) + norm_eps) * out_scale;
            }
        }
        __syncthreads();
        cluster.barrier_arrive();

        const float rstd_attn = s_rstd_attn;
        const uint2 w_u2 = *reinterpret_cast<const uint2*>(WNorm + col);
        const nv_bfloat162* w_b2 = reinterpret_cast<const nv_bfloat162*>(&w_u2);
        const float2 wf0 = __bfloat1622float2(w_b2[0]);
        const float2 wf1 = __bfloat1622float2(w_b2[1]);
        const nv_bfloat162 yb0 = __floats2bfloat162_rn(hf[0] * rstd_attn * wf0.x, hf[1] * rstd_attn * wf0.y);
        const nv_bfloat162 yb1 = __floats2bfloat162_rn(hf[2] * rstd_attn * wf1.x, hf[3] * rstd_attn * wf1.y);
        uint2 out_u2;
        reinterpret_cast<nv_bfloat162*>(&out_u2)[0] = yb0;
        reinterpret_cast<nv_bfloat162*>(&out_u2)[1] = yb1;
        *reinterpret_cast<uint2*>(YBf16 + static_cast<int64_t>(m) * H + col) = out_u2;

        const float2 yf0 = __bfloat1622float2(yb0);
        const float2 yf1 = __bfloat1622float2(yb1);
        const float yf[4] = {yf0.x, yf0.y, yf1.x, yf1.y};
        const float local_amax = fmaxf(fmaxf(fabsf(yf[0]), fabsf(yf[1])), fmaxf(fabsf(yf[2]), fabsf(yf[3])));
        const float amax = group8_max_f32(local_amax);
        const float raw_sf = fmaxf(amax * (1.0f / 448.0f), 1e-30f);
        const uint32_t raw_exp = ((__float_as_uint(raw_sf) + 0x7FFFFFu) >> 23) & 0xFFu;
        const uint32_t exp_u8 = raw_exp < 1u ? 1u : (raw_exp > 253u ? 253u : raw_exp);
        const float inv_scale = __uint_as_float((254u - exp_u8) << 23);

        *reinterpret_cast<uint32_t*>(YFp8 + static_cast<int64_t>(m) * H + col) = quantize4_fp8(yf, inv_scale);

        const uint32_t e0 = exp_u8;
        const uint32_t e1 = __shfl_down_sync(0xffffffffu, exp_u8, 8);
        const uint32_t e2 = __shfl_down_sync(0xffffffffu, exp_u8, 16);
        const uint32_t e3 = __shfl_down_sync(0xffffffffu, exp_u8, 24);
        const int kt = cta_rank * 5 + warp;
        if (lane == 0) {
            const uint32_t packed_sf = e0 | (e1 << 8) | (e2 << 16) | (e3 << 24);
            const int64_t dst_off = (static_cast<int64_t>(m / 128) * K_TILES + kt) * 128
                                    + (m & 31) * 4 + ((m & 127) >> 5);
            YSf[dst_off] = static_cast<int32_t>(packed_sf);
        }
        if ((M & 127) != 0 && m == 0) {
            const int tail_start = M & 127;
            const int64_t kt_base = (static_cast<int64_t>(M / 128) * K_TILES + kt) * 128;
            #pragma unroll
            for (int in_tile = lane; in_tile < 128; in_tile += 32) {
                if (in_tile >= tail_start) {
                    YSf[kt_base + (in_tile & 31) * 4 + (in_tile >> 5)] = 0x7F7F7F7F;
                }
            }
        }
        pdl_launch_dependents();
        cluster.barrier_wait();
    } else {
        pdl_launch_dependents();
        cluster.barrier_arrive();
        cluster.barrier_wait();
    }
}

__global__ void __launch_bounds__(256, 4)
sm103_stage_engram_split4_kernel(
    const int32_t* __restrict__ hashes,
    int64_t* __restrict__ req0,
    int64_t* __restrict__ req1,
    int64_t* __restrict__ req2,
    int64_t* __restrict__ req3,
    int64_t* __restrict__ mb0,
    int64_t* __restrict__ mb1,
    int64_t* __restrict__ mb2,
    int64_t* __restrict__ mb3,
    bool* __restrict__ valid0,
    bool* __restrict__ valid1,
    int tokens,
    int64_t row_start_l0_p1,
    int64_t row_start_l1_p1
) {
    const int lane = threadIdx.x & 31;
    const int tok = blockIdx.x * 8 + (threadIdx.x >> 5);
    const int layer_ord = blockIdx.y;  // 0 or 1
    if (tok >= tokens) return;

    const int32_t h = (lane < 24)
        ? hashes[(static_cast<int64_t>(layer_ord) * tokens + tok) * 24 + lane]
        : -1;
    const uint32_t any_valid = __ballot_sync(0xffffffffu, h >= 0);
    if (lane == 0) {
        (layer_ord == 0 ? valid0 : valid1)[tok] = (any_valid != 0u);
    }

    const int32_t h_p1 = __shfl_sync(0xffffffffu, h, lane < 12 ? (lane + 12) : 0);
    if (lane < 24) {
        int64_t* r_p0 = (layer_ord == 0) ? req0 : req2;
        int64_t* r_p1 = (layer_ord == 0) ? req1 : req3;
        int64_t* m_p0 = (layer_ord == 0) ? mb0 : mb2;
        int64_t* m_p1 = (layer_ord == 0) ? mb1 : mb3;
        const int64_t off_p1 = (layer_ord == 0) ? row_start_l0_p1 : row_start_l1_p1;

        if (lane < 12) {
            const int64_t v_p0 = (h >= 0) ? static_cast<int64_t>(h) : -1LL;
            const int64_t v_p1 = (h_p1 >= 0) ? (static_cast<int64_t>(h_p1) - off_p1) : -1LL;
            const int64_t idx = static_cast<int64_t>(tok) * 12 + lane;
            r_p0[idx] = v_p0;
            m_p0[idx] = v_p0;
            r_p1[idx] = v_p1;
            m_p1[idx] = v_p1;
        } else {
            const int64_t tail_idx = static_cast<int64_t>(tokens + tok) * 12 + (lane - 12);
            r_p0[tail_idx] = -1LL;
            m_p0[tail_idx] = -1LL;
            r_p1[tail_idx] = -1LL;
            m_p1[tail_idx] = -1LL;
        }
    }
}

__global__ void __launch_bounds__(32, 1)
sm103_publish_4_mailboxes_kernel(
    uint64_t* __restrict__ mb0,
    uint64_t* __restrict__ mb1,
    uint64_t* __restrict__ mb2,
    uint64_t* __restrict__ mb3,
    int64_t flag0,
    int64_t flag1,
    int64_t flag2,
    int64_t flag3,
    const int64_t* __restrict__ sequence
) {
    if (threadIdx.x < 4) {
        uint64_t* target = (threadIdx.x == 0) ? (mb0 + flag0)
                         : (threadIdx.x == 1) ? (mb1 + flag1)
                         : (threadIdx.x == 2) ? (mb2 + flag2)
                                              : (mb3 + flag3);
        const uint64_t seq = static_cast<uint64_t>(*sequence);
        uint64_t old_val = 0;
        asm volatile("atom.exch.release.sys.global.b64 %0, [%1], %2;"
                     : "=l"(old_val) : "l"(target), "l"(seq) : "memory");
    }
}

struct ColdPlaneArgs {
    const uint32_t* src[4];
    uint32_t* dst[4];
    int64_t words[4];
};

__global__ void __launch_bounds__(1024, 1)
sm103_snapshot_cold_compact_pdl_kernel(
    const int32_t* __restrict__ live_slot_map,
    int32_t* __restrict__ staged_mask,
    int32_t* __restrict__ compact_ids,
    int32_t* __restrict__ decision,
    int rows,
    int max_cold_rows
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    cudaGridDependencySynchronize();
#endif
    __shared__ int warp_sums[32];
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const bool is_cold = (tid < rows) && (live_slot_map[tid] < 0);
    const uint32_t ballot = __ballot_sync(0xffffffffu, is_cold);
    const int lane_prefix = __popc(ballot & ((1u << lane) - 1u));
    if (lane == 0) {
        warp_sums[warp] = __popc(ballot);
    }
    __syncthreads();
    if (warp == 0) {
        int w_cnt = warp_sums[lane];
        #pragma unroll
        for (int offset = 1; offset < 32; offset <<= 1) {
            const int n = __shfl_up_sync(0xffffffffu, w_cnt, offset);
            if (lane >= offset) w_cnt += n;
        }
        warp_sums[lane] = w_cnt;
    }
    __syncthreads();
    const int total_cold = warp_sums[31];
    const int warp_base = (warp == 0) ? 0 : warp_sums[warp - 1];
    const int idx0 = warp_base + lane_prefix;
    const bool fits = (total_cold <= max_cold_rows);
    if (tid < rows) {
        staged_mask[tid] = (is_cold && fits) ? (idx0 + 1) : 0;
    }
    if (is_cold && fits) {
        compact_ids[idx0] = tid;
    }
    if (tid == 0) {
        decision[0] = fits ? total_cold : 0;
    }
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    cudaTriggerProgrammaticLaunchCompletion();
#endif
}

__global__ void __launch_bounds__(256, 4)
sm103_copy_cold_4planes_pdl_kernel(
    ColdPlaneArgs planes,
    const int32_t* __restrict__ compact_ids,
    const int32_t* __restrict__ decision,
    int min_cold
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    cudaGridDependencySynchronize();
#endif
    const int count = decision[0];
    if (count >= min_cold) {
        const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
        const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
        constexpr int UNROLL = 4;
        const int64_t step_u = stride * UNROLL;
        for (int r = 0; r < count; ++r) {
            const int64_t expert = static_cast<int64_t>(compact_ids[r]);
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                const int64_t w = planes.words[p];
                const uint32_t* sp = planes.src[p] + expert * w;
                uint32_t* dp = planes.dst[p] + static_cast<int64_t>(r) * w;
                if (((reinterpret_cast<uintptr_t>(sp) | reinterpret_cast<uintptr_t>(dp)) & 15u) == 0u) {
                    const int64_t vec_w = w >> 2;
                    const uint4* sp4 = reinterpret_cast<const uint4*>(sp);
                    uint4* dp4 = reinterpret_cast<uint4*>(dp);
                    int64_t i = tid;
                    for (; i + (UNROLL - 1) * stride < vec_w; i += step_u) {
                        uint4 v[UNROLL];
                        #pragma unroll
                        for (int u = 0; u < UNROLL; ++u) {
                            asm volatile("ld.global.cg.v4.u32 {%0, %1, %2, %3}, [%4];"
                                         : "=r"(v[u].x), "=r"(v[u].y), "=r"(v[u].z), "=r"(v[u].w)
                                         : "l"(sp4 + i + u * stride));
                        }
                        #pragma unroll
                        for (int u = 0; u < UNROLL; ++u) {
                            asm volatile("st.global.cs.v4.u32 [%0], {%1, %2, %3, %4};"
                                         :: "l"(dp4 + i + u * stride),
                                            "r"(v[u].x), "r"(v[u].y), "r"(v[u].z), "r"(v[u].w)
                                         : "memory");
                        }
                    }
                    for (; i < vec_w; i += stride) {
                        uint4 v;
                        asm volatile("ld.global.cg.v4.u32 {%0, %1, %2, %3}, [%4];"
                                     : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                                     : "l"(sp4 + i));
                        asm volatile("st.global.cs.v4.u32 [%0], {%1, %2, %3, %4};"
                                     :: "l"(dp4 + i), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
                                     : "memory");
                    }
                    const int64_t rem_base = vec_w << 2;
                    for (int64_t j = rem_base + tid; j < w; j += stride) {
                        uint32_t v;
                        asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(v) : "l"(sp + j));
                        asm volatile("st.global.cs.u32 [%0], %1;" :: "l"(dp + j), "r"(v) : "memory");
                    }
                } else {
                    for (int64_t j = tid; j < w; j += stride) {
                        uint32_t v;
                        asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(v) : "l"(sp + j));
                        asm volatile("st.global.cs.u32 [%0], %1;" :: "l"(dp + j), "r"(v) : "memory");
                    }
                }
            }
        }
    }
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    cudaTriggerProgrammaticLaunchCompletion();
#endif
}

// ---------------------------------------------------------------------------
// Cluster-8 (DSMEM) & Vectorized 1-CTA RMSNorm -> FP8 + F8_128x4 PDL Kernels
// ---------------------------------------------------------------------------

template <bool WRITE_BF16>
__global__ void __cluster_dims__(8, 1, 1) __launch_bounds__(160, 4)
sm103_rmsnorm_f8_5120_cluster8_pdl_kernel(
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ W,
    uint8_t* __restrict__ Y_fp8,
    int32_t* __restrict__ Y_sf,
    __nv_bfloat16* __restrict__ Y_bf16,
    int64_t x_stride_m,
    float eps,
    float out_scale,
    int M
) {
    constexpr int H = 5120;
    constexpr int K_TILES = H / 128;  // 40
    const int m = static_cast<int>(blockIdx.x) >> 3;
    const int tid = static_cast<int>(threadIdx.x);  // 0..159 (5 warps)
    const int warp = tid >> 5;                      // 0..4
    const int lane = tid & 31;                      // 0..31

    cg::cluster_group cluster = cg::this_cluster();
    const int cta_rank = static_cast<int>(cluster.block_rank());
    const int col = (cta_rank * 160 + tid) * 4;     // 4 contiguous cols/thread

    __shared__ float s_warp[5];
    __shared__ float s_cta_sq;
    __shared__ float s_rstd;

    pdl_wait();

    const uint2 x_u2 = *reinterpret_cast<const uint2*>(X + static_cast<int64_t>(m) * x_stride_m + col);
    const nv_bfloat162* x_b2 = reinterpret_cast<const nv_bfloat162*>(&x_u2);
    const float2 xf0 = __bfloat1622float2(x_b2[0]);
    const float2 xf1 = __bfloat1622float2(x_b2[1]);
    const float sum_sq = xf0.x * xf0.x + xf0.y * xf0.y + xf1.x * xf1.x + xf1.y * xf1.y;

    const float w_sq = warp_sum_all_f32(sum_sq);
    if (lane == 0) {
        s_warp[warp] = w_sq;
    }
    __syncthreads();

    if (tid == 0) {
        s_cta_sq = s_warp[0] + s_warp[1] + s_warp[2] + s_warp[3] + s_warp[4];
    }
    cluster.sync();

    if (warp == 0) {
        float peer_sq = (lane < 8) ? *cluster.map_shared_rank(&s_cta_sq, lane) : 0.0f;
        peer_sq += __shfl_xor_sync(0xffffffffu, peer_sq, 4);
        peer_sq += __shfl_xor_sync(0xffffffffu, peer_sq, 2);
        peer_sq += __shfl_xor_sync(0xffffffffu, peer_sq, 1);
        if (lane == 0) {
            s_rstd = rsqrtf(peer_sq * (1.0f / static_cast<float>(H)) + eps) * out_scale;
        }
    }
    __syncthreads();
    // Signal peer CTAs that this CTA has finished reading DSMEM peer s_cta_sq.
    cluster.barrier_arrive();

    const float rstd = s_rstd;
    const uint2 w_u2 = *reinterpret_cast<const uint2*>(W + col);
    const nv_bfloat162* w_b2 = reinterpret_cast<const nv_bfloat162*>(&w_u2);
    const float2 wf0 = __bfloat1622float2(w_b2[0]);
    const float2 wf1 = __bfloat1622float2(w_b2[1]);

    const nv_bfloat162 yb0 = __floats2bfloat162_rn(xf0.x * rstd * wf0.x, xf0.y * rstd * wf0.y);
    const nv_bfloat162 yb1 = __floats2bfloat162_rn(xf1.x * rstd * wf1.x, xf1.y * rstd * wf1.y);
    if constexpr (WRITE_BF16) {
        uint2 out_u2;
        nv_bfloat162* out_b2 = reinterpret_cast<nv_bfloat162*>(&out_u2);
        out_b2[0] = yb0;
        out_b2[1] = yb1;
        *reinterpret_cast<uint2*>(Y_bf16 + static_cast<int64_t>(m) * H + col) = out_u2;
    }

    const float2 yf0 = __bfloat1622float2(yb0);
    const float2 yf1 = __bfloat1622float2(yb1);
    const float yf[4] = {yf0.x, yf0.y, yf1.x, yf1.y};
    const float local_amax = fmaxf(fmaxf(fabsf(yf[0]), fabsf(yf[1])), fmaxf(fabsf(yf[2]), fabsf(yf[3])));
    const float amax = group8_max_f32(local_amax);  // 8 threads * 4 cols = 32 cols per UE8M0 group
    const float raw_sf = fmaxf(amax * (1.0f / 448.0f), 1e-30f);
    const uint32_t raw_exp = ((__float_as_uint(raw_sf) + 0x7FFFFFu) >> 23) & 0xFFu;
    const uint32_t exp_u8 = raw_exp < 1u ? 1u : (raw_exp > 253u ? 253u : raw_exp);
    const float inv_scale = __uint_as_float((254u - exp_u8) << 23);

    *reinterpret_cast<uint32_t*>(Y_fp8 + static_cast<int64_t>(m) * H + col) = quantize4_fp8(yf, inv_scale);

    const uint32_t e0 = exp_u8;
    const uint32_t e1 = __shfl_down_sync(0xffffffffu, exp_u8, 8);
    const uint32_t e2 = __shfl_down_sync(0xffffffffu, exp_u8, 16);
    const uint32_t e3 = __shfl_down_sync(0xffffffffu, exp_u8, 24);
    const int kt = cta_rank * 5 + warp;
    if (lane == 0) {
        const uint32_t packed_sf = e0 | (e1 << 8) | (e2 << 16) | (e3 << 24);
        const int64_t dst_off = (static_cast<int64_t>(m / 128) * K_TILES + kt) * 128
                                + (m & 31) * 4 + ((m & 127) >> 5);
        Y_sf[dst_off] = static_cast<int32_t>(packed_sf);
    }

    if ((M & 127) != 0 && m == 0) {
        const int tail_start = M & 127;
        const int64_t kt_base = (static_cast<int64_t>(M / 128) * K_TILES + kt) * 128;
        #pragma unroll
        for (int in_tile = lane; in_tile < 128; in_tile += 32) {
            if (in_tile >= tail_start) {
                Y_sf[kt_base + (in_tile & 31) * 4 + (in_tile >> 5)] = 0x7F7F7F7F;
            }
        }
    }

    pdl_launch_dependents();
    cluster.barrier_wait();
}

// Fast 1-CTA vectorized RMSNorm -> FP8 + F8_128x4 for H = 1280 (THREADS=160) and H = 1536 (THREADS=192).
// Each thread holds 8 contiguous BF16 elements (1 x uint4) in registers; 4 threads = 32 cols = 1 UE8M0 group.
template <int THREADS, bool WRITE_BF16>
__global__ void __launch_bounds__(THREADS, 4)
sm103_rmsnorm_f8_1cta_vec_pdl_kernel(
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ W,
    uint8_t* __restrict__ Y_fp8,
    int32_t* __restrict__ Y_sf,
    __nv_bfloat16* __restrict__ Y_bf16,
    int64_t x_stride_m,
    float eps,
    float out_scale,
    int M
) {
    constexpr int H = THREADS * 8;
    constexpr int K_TILES = H / 128;
    constexpr int kWarps = THREADS / 32;
    const int m = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int col = tid * 8;

    __shared__ float s_warp[kWarps];
    __shared__ float s_rstd;

    pdl_wait();

    const uint4 x_u4 = *reinterpret_cast<const uint4*>(X + static_cast<int64_t>(m) * x_stride_m + col);
    const nv_bfloat162* x_b2 = reinterpret_cast<const nv_bfloat162*>(&x_u4);
    float xf[8];
    float sum_sq = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 f2 = __bfloat1622float2(x_b2[i]);
        xf[2 * i + 0] = f2.x;
        xf[2 * i + 1] = f2.y;
        sum_sq += f2.x * f2.x + f2.y * f2.y;
    }

    const float w_sq = warp_sum_all_f32(sum_sq);
    if (lane == 0) {
        s_warp[warp] = w_sq;
    }
    __syncthreads();

    if (tid == 0) {
        float total_sq = 0.0f;
        #pragma unroll
        for (int w = 0; w < kWarps; ++w) {
            total_sq += s_warp[w];
        }
        s_rstd = rsqrtf(total_sq * (1.0f / static_cast<float>(H)) + eps) * out_scale;
    }
    __syncthreads();

    const float rstd = s_rstd;
    const uint4 w_u4 = *reinterpret_cast<const uint4*>(W + col);
    const nv_bfloat162* w_b2 = reinterpret_cast<const nv_bfloat162*>(&w_u4);

    uint4 y_u4;
    nv_bfloat162* y_b2 = reinterpret_cast<nv_bfloat162*>(&y_u4);
    float yf[8];
    float local_amax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 wf2 = __bfloat1622float2(w_b2[i]);
        const nv_bfloat162 yb = __floats2bfloat162_rn(xf[2 * i + 0] * rstd * wf2.x, xf[2 * i + 1] * rstd * wf2.y);
        y_b2[i] = yb;
        const float2 yf2 = __bfloat1622float2(yb);
        yf[2 * i + 0] = yf2.x;
        yf[2 * i + 1] = yf2.y;
        local_amax = fmaxf(local_amax, fmaxf(fabsf(yf2.x), fabsf(yf2.y)));
    }
    if constexpr (WRITE_BF16) {
        *reinterpret_cast<uint4*>(Y_bf16 + static_cast<int64_t>(m) * H + col) = y_u4;
    }

    const float amax = group4_max_f32(local_amax);  // 4 threads * 8 cols = 32 cols per UE8M0 group
    const float raw_sf = fmaxf(amax * (1.0f / 448.0f), 1e-30f);
    const uint32_t raw_exp = ((__float_as_uint(raw_sf) + 0x7FFFFFu) >> 23) & 0xFFu;
    const uint32_t exp_u8 = raw_exp < 1u ? 1u : (raw_exp > 253u ? 253u : raw_exp);
    const float inv_scale = __uint_as_float((254u - exp_u8) << 23);

    const float yf_lo[4] = {yf[0], yf[1], yf[2], yf[3]};
    const float yf_hi[4] = {yf[4], yf[5], yf[6], yf[7]};
    uint2 fp8_u2;
    fp8_u2.x = quantize4_fp8(yf_lo, inv_scale);
    fp8_u2.y = quantize4_fp8(yf_hi, inv_scale);
    *reinterpret_cast<uint2*>(Y_fp8 + static_cast<int64_t>(m) * H + col) = fp8_u2;

    // 1 warp = 256 cols = 2 K-tiles (lanes 0..15 -> kt = warp*2, lanes 16..31 -> kt = warp*2+1).
    const uint32_t e0 = exp_u8;
    const uint32_t e1 = __shfl_down_sync(0xffffffffu, exp_u8, 4);
    const uint32_t e2 = __shfl_down_sync(0xffffffffu, exp_u8, 8);
    const uint32_t e3 = __shfl_down_sync(0xffffffffu, exp_u8, 12);
    if ((lane & 15) == 0) {
        const int kt = warp * 2 + (lane >> 4);
        const uint32_t packed_sf = e0 | (e1 << 8) | (e2 << 16) | (e3 << 24);
        const int64_t dst_off = (static_cast<int64_t>(m / 128) * K_TILES + kt) * 128
                                + (m & 31) * 4 + ((m & 127) >> 5);
        Y_sf[dst_off] = static_cast<int32_t>(packed_sf);
    }

    if ((M & 127) != 0 && m == 0) {
        const int tail_start = M & 127;
        const int64_t tail_tile_base = static_cast<int64_t>(M / 128) * K_TILES * 128;
        for (int idx = tid; idx < 128 * K_TILES; idx += THREADS) {
            const int in_tile = idx & 127;
            const int kt = idx >> 7;
            if (in_tile >= tail_start) {
                Y_sf[tail_tile_base + static_cast<int64_t>(kt) * 128 + (in_tile & 31) * 4 + (in_tile >> 5)] = 0x7F7F7F7F;
            }
        }
    }

    pdl_launch_dependents();
}

// ---------------------------------------------------------------------------
// Cluster-8 (DSMEM) Shifted-mHC Seam Kernel (H = 5120, M <= 64)
// ---------------------------------------------------------------------------

struct W6C11Layout {
    uint32_t skip_combine, magic;
    uint64_t slot_base, slot_stride, token_stride;
    uint32_t ready, flag_mode, r1_fallbacks;
};
constexpr uint32_t kW6C11Magic = 0x31314336u;

__device__ __forceinline__ uint2 load_x_bf16x4_from_slots(
    const W6C11Layout* c11,
    const int64_t* topk_idx,
    int combine_topk,
    bool combine_has_shared,
    int m,
    int col
) {
    const uint64_t base = c11->slot_base
                        + static_cast<uint64_t>(m) * c11->token_stride
                        + static_cast<uint64_t>(col) * 2ull;
    const uint64_t sstride = c11->slot_stride;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (combine_has_shared) {
        const uint2 v = __ldcg(reinterpret_cast<const uint2*>(base + static_cast<uint64_t>(combine_topk) * sstride));
        const nv_bfloat162* b2 = reinterpret_cast<const nv_bfloat162*>(&v);
        const float2 f0 = __bfloat1622float2(b2[0]);
        const float2 f1 = __bfloat1622float2(b2[1]);
        acc[0] += f0.x; acc[1] += f0.y; acc[2] += f1.x; acc[3] += f1.y;
    }
    for (int k = 0; k < combine_topk; ++k) {
        if (topk_idx[static_cast<int64_t>(m) * combine_topk + k] >= 0) {
            const uint2 v = __ldcg(reinterpret_cast<const uint2*>(base + static_cast<uint64_t>(k) * sstride));
            const nv_bfloat162* b2 = reinterpret_cast<const nv_bfloat162*>(&v);
            const float2 f0 = __bfloat1622float2(b2[0]);
            const float2 f1 = __bfloat1622float2(b2[1]);
            acc[0] += f0.x; acc[1] += f0.y; acc[2] += f1.x; acc[3] += f1.y;
        }
    }
    uint2 out;
    nv_bfloat162* ob = reinterpret_cast<nv_bfloat162*>(&out);
    ob[0] = __floats2bfloat162_rn(acc[0], acc[1]);
    ob[1] = __floats2bfloat162_rn(acc[2], acc[3]);
    return out;
}

__device__ __forceinline__ uint4 load_x_bf16x8_from_slots(
    const W6C11Layout* c11,
    const int64_t* topk_idx,
    int combine_topk,
    bool combine_has_shared,
    int m,
    int col
) {
    const uint64_t base = c11->slot_base
                        + static_cast<uint64_t>(m) * c11->token_stride
                        + static_cast<uint64_t>(col) * 2ull;
    const uint64_t sstride = c11->slot_stride;
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    if (combine_has_shared) {
        const uint4 v = __ldcg(reinterpret_cast<const uint4*>(base + static_cast<uint64_t>(combine_topk) * sstride));
        const nv_bfloat162* b2 = reinterpret_cast<const nv_bfloat162*>(&v);
        #pragma unroll
        for (int l = 0; l < 4; ++l) {
            const float2 f = __bfloat1622float2(b2[l]);
            acc[2 * l + 0] += f.x;
            acc[2 * l + 1] += f.y;
        }
    }
    for (int k = 0; k < combine_topk; ++k) {
        if (topk_idx[static_cast<int64_t>(m) * combine_topk + k] >= 0) {
            const uint4 v = __ldcg(reinterpret_cast<const uint4*>(base + static_cast<uint64_t>(k) * sstride));
            const nv_bfloat162* b2 = reinterpret_cast<const nv_bfloat162*>(&v);
            #pragma unroll
            for (int l = 0; l < 4; ++l) {
                const float2 f = __bfloat1622float2(b2[l]);
                acc[2 * l + 0] += f.x;
                acc[2 * l + 1] += f.y;
            }
        }
    }
    uint4 out;
    nv_bfloat162* ob = reinterpret_cast<nv_bfloat162*>(&out);
    #pragma unroll
    for (int l = 0; l < 4; ++l) {
        ob[l] = __floats2bfloat162_rn(acc[2 * l + 0], acc[2 * l + 1]);
    }
    return out;
}

__device__ __forceinline__ uint32_t load_x_bf16x2_from_slots(
    const W6C11Layout* c11,
    const int64_t* topk_idx,
    int combine_topk,
    bool combine_has_shared,
    int m,
    int col
) {
    const uint64_t base = c11->slot_base
                        + static_cast<uint64_t>(m) * c11->token_stride
                        + static_cast<uint64_t>(col) * 2ull;
    const uint64_t sstride = c11->slot_stride;
    float a0 = 0.0f, a1 = 0.0f;
    if (combine_has_shared) {
        const uint32_t v = __ldcg(reinterpret_cast<const uint32_t*>(base + static_cast<uint64_t>(combine_topk) * sstride));
        const float2 f = __bfloat1622float2(*reinterpret_cast<const nv_bfloat162*>(&v));
        a0 += f.x; a1 += f.y;
    }
    for (int k = 0; k < combine_topk; ++k) {
        if (topk_idx[static_cast<int64_t>(m) * combine_topk + k] >= 0) {
            const uint32_t v = __ldcg(reinterpret_cast<const uint32_t*>(base + static_cast<uint64_t>(k) * sstride));
            const float2 f = __bfloat1622float2(*reinterpret_cast<const nv_bfloat162*>(&v));
            a0 += f.x; a1 += f.y;
        }
    }
    nv_bfloat162 ob = __floats2bfloat162_rn(a0, a1);
    return *reinterpret_cast<const uint32_t*>(&ob);
}

template <int RANK>
struct SteerClusterSmem {
    float warp_dot[RANK][5];
    float cta_dot[RANK];
    float coeff[RANK];
};
template <>
struct SteerClusterSmem<0> {};

template <int MODE, int STEER_RANK>
__device__ __forceinline__ void sm103_mhc_seam_5120_cluster8_pdl_impl(
    const __nv_bfloat16* __restrict__ X,         // [M, 5120]
    const __nv_bfloat16* __restrict__ Res,       // [M, 4, 5120]
    const float* __restrict__ PrevPre,           // [M, 4]
    const float* __restrict__ PostMix,           // [M, 4]
    const float* __restrict__ Comb,              // [M, 4, 4]
    const __nv_bfloat16* __restrict__ WNorm,     // [5120]
    const float* __restrict__ Basis,             // [STEER_RANK, 5120] or nullptr
    const float* __restrict__ ReadBasis,         // [STEER_RANK, 5120] or nullptr
    const float* __restrict__ Strength,          // optional [1] or [STEER_RANK]
    const float* __restrict__ TokenScale,        // [M, 1] or nullptr
    __nv_bfloat16* __restrict__ XSteered,        // [M, 5120] or nullptr
    __nv_bfloat16* __restrict__ YBf16,           // [M, 5120]
    uint8_t* __restrict__ YFp8,                  // [M, 5120]
    int32_t* __restrict__ YSf,                   // F8_128x4 or routed SF
    int32_t* __restrict__ YSharedSf,             // optional MegaMoE shared SF
    int64_t r_sf_stride_m,
    int64_t r_sf_stride_k,
    int64_t s_sf_stride_m,
    int64_t s_sf_stride_k,
    int64_t scale_row_stride,
    int64_t strength_stride,
    float strength_scalar,
    float norm_eps,
    float out_scale,
    int M,
    int shared_block_m,
    const W6C11Layout* __restrict__ w6c11,
    const int64_t* __restrict__ combine_topk_idx,
    int combine_topk,
    bool combine_has_shared
) {
    constexpr int H = 5120;
    constexpr int K_TILES = H / 128;  // 40
    const int m = static_cast<int>(blockIdx.x) >> 3;
    const int tid = static_cast<int>(threadIdx.x);  // 0..159 (5 warps)
    const int warp = tid >> 5;
    const int lane = tid & 31;

    cg::cluster_group cluster = cg::this_cluster();
    const int cta_rank = static_cast<int>(cluster.block_rank());
    const int col = (cta_rank * 160 + tid) * 4;

    __shared__ SteerClusterSmem<STEER_RANK> s_steer;
    __shared__ float s_warp[5];
    __shared__ float s_cta_sq;
    __shared__ float s_rstd;

    pdl_wait();

    const __nv_bfloat16* xm = X + static_cast<int64_t>(m) * H + col;
    uint2 x_u2;
    if constexpr (MODE == 0 && STEER_RANK == 0) {
        if (w6c11 != nullptr && combine_topk_idx != nullptr &&
            w6c11->magic == kW6C11Magic && w6c11->slot_base != 0ull) {
            x_u2 = load_x_bf16x4_from_slots(
                w6c11, combine_topk_idx, combine_topk, combine_has_shared, m, col);
        } else {
            x_u2 = *reinterpret_cast<const uint2*>(xm);
        }
    } else {
        x_u2 = *reinterpret_cast<const uint2*>(xm);
    }

    if constexpr (STEER_RANK > 0) {
        float s = TokenScale[static_cast<int64_t>(m) * scale_row_stride];
        if (Strength == nullptr) {
            if (strength_scalar == 0.0f) {
                s = 0.0f;
            }
        } else {
            bool any_nonzero = false;
            #pragma unroll
            for (int r = 0; r < STEER_RANK; ++r) {
                any_nonzero |= (Strength[r * strength_stride] != 0.0f);
            }
            if (!any_nonzero) {
                s = 0.0f;
            }
        }

        if (s != 0.0f) {
            const nv_bfloat162* x_b2_in = reinterpret_cast<const nv_bfloat162*>(&x_u2);
            const float2 xf0 = __bfloat1622float2(x_b2_in[0]);
            const float2 xf1 = __bfloat1622float2(x_b2_in[1]);

            #pragma unroll
            for (int r = 0; r < STEER_RANK; ++r) {
                const float4 rb = __ldg(reinterpret_cast<const float4*>(ReadBasis + static_cast<int64_t>(r) * H + col));
                const float local_d = xf0.x * rb.x + xf0.y * rb.y + xf1.x * rb.z + xf1.y * rb.w;
                const float warp_d = warp_sum_all_f32(local_d);
                if (lane == 0) {
                    s_steer.warp_dot[r][warp] = warp_d;
                }
            }
            __syncthreads();

            if (tid < STEER_RANK) {
                s_steer.cta_dot[tid] = s_steer.warp_dot[tid][0] + s_steer.warp_dot[tid][1]
                                       + s_steer.warp_dot[tid][2] + s_steer.warp_dot[tid][3]
                                       + s_steer.warp_dot[tid][4];
            }
            cluster.sync();

            if (warp == 0) {
                #pragma unroll
                for (int r = 0; r < STEER_RANK; ++r) {
                    float peer_d = (lane < 8) ? *cluster.map_shared_rank(&s_steer.cta_dot[r], lane) : 0.0f;
                    peer_d += __shfl_xor_sync(0xffffffffu, peer_d, 4);
                    peer_d += __shfl_xor_sync(0xffffffffu, peer_d, 2);
                    peer_d += __shfl_xor_sync(0xffffffffu, peer_d, 1);
                    if (lane == 0) {
                        const float str_r = (Strength != nullptr) ? Strength[r * strength_stride] : strength_scalar;
                        s_steer.coeff[r] = peer_d * (s * str_r);
                    }
                }
            }
            __syncthreads();

            float sx0 = xf0.x;
            float sx1 = xf0.y;
            float sx2 = xf1.x;
            float sx3 = xf1.y;
            #pragma unroll
            for (int r = 0; r < STEER_RANK; ++r) {
                const float coeff = s_steer.coeff[r];
                const float4 b = __ldg(reinterpret_cast<const float4*>(Basis + static_cast<int64_t>(r) * H + col));
                sx0 -= coeff * b.x;
                sx1 -= coeff * b.y;
                sx2 -= coeff * b.z;
                sx3 -= coeff * b.w;
            }
            nv_bfloat162* x_b2_out = reinterpret_cast<nv_bfloat162*>(&x_u2);
            x_b2_out[0] = __floats2bfloat162_rn(sx0, sx1);
            x_b2_out[1] = __floats2bfloat162_rn(sx2, sx3);
        }

        *reinterpret_cast<uint2*>(XSteered + static_cast<int64_t>(m) * H + col) = x_u2;
    }

    const float4 prev4 = *reinterpret_cast<const float4*>(PrevPre + m * 4);
    const float4 post4 = *reinterpret_cast<const float4*>(PostMix + m * 4);
    const float4 c0 = *reinterpret_cast<const float4*>(Comb + m * 16 + 0);
    const float4 c1 = *reinterpret_cast<const float4*>(Comb + m * 16 + 4);
    const float4 c2 = *reinterpret_cast<const float4*>(Comb + m * 16 + 8);
    const float4 c3 = *reinterpret_cast<const float4*>(Comb + m * 16 + 12);

    const __nv_bfloat16* rm = Res + static_cast<int64_t>(m) * (4 * H) + col;
    const uint2 r0_u2 = *reinterpret_cast<const uint2*>(rm + 0 * H);
    const uint2 r1_u2 = *reinterpret_cast<const uint2*>(rm + 1 * H);
    const uint2 r2_u2 = *reinterpret_cast<const uint2*>(rm + 2 * H);
    const uint2 r3_u2 = *reinterpret_cast<const uint2*>(rm + 3 * H);

    const nv_bfloat162* x_b2 = reinterpret_cast<const nv_bfloat162*>(&x_u2);
    const nv_bfloat162* r0_b2 = reinterpret_cast<const nv_bfloat162*>(&r0_u2);
    const nv_bfloat162* r1_b2 = reinterpret_cast<const nv_bfloat162*>(&r1_u2);
    const nv_bfloat162* r2_b2 = reinterpret_cast<const nv_bfloat162*>(&r2_u2);
    const nv_bfloat162* r3_b2 = reinterpret_cast<const nv_bfloat162*>(&r3_u2);

    float hf[4];
    float hin_sq = 0.0f;
    #pragma unroll
    for (int pair = 0; pair < 2; ++pair) {
        const float2 xf = __bfloat1622float2(x_b2[pair]);
        const float2 rf0 = __bfloat1622float2(r0_b2[pair]);
        const float2 rf1 = __bfloat1622float2(r1_b2[pair]);
        const float2 rf2 = __bfloat1622float2(r2_b2[pair]);
        const float2 rf3 = __bfloat1622float2(r3_b2[pair]);

        const float2 nr0 = __bfloat1622float2(__floats2bfloat162_rn(
            post4.x * xf.x + c0.x * rf0.x + c1.x * rf1.x + c2.x * rf2.x + c3.x * rf3.x,
            post4.x * xf.y + c0.x * rf0.y + c1.x * rf1.y + c2.x * rf2.y + c3.x * rf3.y));
        const float2 nr1 = __bfloat1622float2(__floats2bfloat162_rn(
            post4.y * xf.x + c0.y * rf0.x + c1.y * rf1.x + c2.y * rf2.x + c3.y * rf3.x,
            post4.y * xf.y + c0.y * rf0.y + c1.y * rf1.y + c2.y * rf2.y + c3.y * rf3.y));
        const float2 nr2 = __bfloat1622float2(__floats2bfloat162_rn(
            post4.z * xf.x + c0.z * rf0.x + c1.z * rf1.x + c2.z * rf2.x + c3.z * rf3.x,
            post4.z * xf.y + c0.z * rf0.y + c1.z * rf1.y + c2.z * rf2.y + c3.z * rf3.y));
        const float2 nr3 = __bfloat1622float2(__floats2bfloat162_rn(
            post4.w * xf.x + c0.w * rf0.x + c1.w * rf1.x + c2.w * rf2.x + c3.w * rf3.x,
            post4.w * xf.y + c0.w * rf0.y + c1.w * rf1.y + c2.w * rf2.y + c3.w * rf3.y));

        const float2 h_pair = __bfloat1622float2(__floats2bfloat162_rn(
            prev4.x * nr0.x + prev4.y * nr1.x + prev4.z * nr2.x + prev4.w * nr3.x,
            prev4.x * nr0.y + prev4.y * nr1.y + prev4.z * nr2.y + prev4.w * nr3.y));
        hf[2 * pair + 0] = h_pair.x;
        hf[2 * pair + 1] = h_pair.y;
        hin_sq += h_pair.x * h_pair.x + h_pair.y * h_pair.y;
    }

    const float w_sq = warp_sum_all_f32(hin_sq);
    if (lane == 0) {
        s_warp[warp] = w_sq;
    }
    __syncthreads();

    if (tid == 0) {
        s_cta_sq = s_warp[0] + s_warp[1] + s_warp[2] + s_warp[3] + s_warp[4];
    }
    cluster.sync();

    if (warp == 0) {
        float peer_sq = (lane < 8) ? *cluster.map_shared_rank(&s_cta_sq, lane) : 0.0f;
        peer_sq += __shfl_xor_sync(0xffffffffu, peer_sq, 4);
        peer_sq += __shfl_xor_sync(0xffffffffu, peer_sq, 2);
        peer_sq += __shfl_xor_sync(0xffffffffu, peer_sq, 1);
        if (lane == 0) {
            s_rstd = rsqrtf(peer_sq * (1.0f / static_cast<float>(H)) + norm_eps) * out_scale;
        }
    }
    __syncthreads();
    cluster.barrier_arrive();

    const float rstd = s_rstd;
    const uint2 w_u2 = *reinterpret_cast<const uint2*>(WNorm + col);
    const nv_bfloat162* w_b2 = reinterpret_cast<const nv_bfloat162*>(&w_u2);
    const float2 wf0 = __bfloat1622float2(w_b2[0]);
    const float2 wf1 = __bfloat1622float2(w_b2[1]);

    const nv_bfloat162 yb0 = __floats2bfloat162_rn(hf[0] * rstd * wf0.x, hf[1] * rstd * wf0.y);
    const nv_bfloat162 yb1 = __floats2bfloat162_rn(hf[2] * rstd * wf1.x, hf[3] * rstd * wf1.y);
    uint2 out_u2;
    nv_bfloat162* out_b2 = reinterpret_cast<nv_bfloat162*>(&out_u2);
    out_b2[0] = yb0;
    out_b2[1] = yb1;
    *reinterpret_cast<uint2*>(YBf16 + static_cast<int64_t>(m) * H + col) = out_u2;

    const float2 yf0 = __bfloat1622float2(yb0);
    const float2 yf1 = __bfloat1622float2(yb1);
    const float yf[4] = {yf0.x, yf0.y, yf1.x, yf1.y};
    const float local_amax = fmaxf(fmaxf(fabsf(yf[0]), fabsf(yf[1])), fmaxf(fabsf(yf[2]), fabsf(yf[3])));
    const float amax = group8_max_f32(local_amax);
    const float raw_sf = fmaxf(amax * (1.0f / 448.0f), 1e-30f);
    const uint32_t raw_exp = ((__float_as_uint(raw_sf) + 0x7FFFFFu) >> 23) & 0xFFu;
    const uint32_t exp_u8 = raw_exp < 1u ? 1u : (raw_exp > 253u ? 253u : raw_exp);
    const float inv_scale = __uint_as_float((254u - exp_u8) << 23);

    *reinterpret_cast<uint32_t*>(YFp8 + static_cast<int64_t>(m) * H + col) = quantize4_fp8(yf, inv_scale);

    const uint32_t e0 = exp_u8;
    const uint32_t e1 = __shfl_down_sync(0xffffffffu, exp_u8, 8);
    const uint32_t e2 = __shfl_down_sync(0xffffffffu, exp_u8, 16);
    const uint32_t e3 = __shfl_down_sync(0xffffffffu, exp_u8, 24);
    const int kt = cta_rank * 5 + warp;
    if (lane == 0) {
        const uint32_t packed_sf = e0 | (e1 << 8) | (e2 << 16) | (e3 << 24);
        if constexpr (MODE == 0) {
            const int64_t dst_off = (static_cast<int64_t>(m / 128) * K_TILES + kt) * 128
                                    + (m & 31) * 4 + ((m & 127) >> 5);
            YSf[dst_off] = static_cast<int32_t>(packed_sf);
        } else {
            YSf[static_cast<int64_t>(m) * r_sf_stride_m + static_cast<int64_t>(kt) * r_sf_stride_k] =
                static_cast<int32_t>(packed_sf);
            if (shared_block_m > 0 && YSharedSf != nullptr) {
                const int aligned_block_m = ((shared_block_m + 127) / 128) * 128;
                const int blk = m / shared_block_m;
                const int in_blk = m % shared_block_m;
                const int64_t shared_dst_row = static_cast<int64_t>(blk) * aligned_block_m
                                               + (in_blk / 128) * 128
                                               + (in_blk & 31) * 4
                                               + ((in_blk & 127) >> 5);
                YSharedSf[shared_dst_row * s_sf_stride_m + static_cast<int64_t>(kt) * s_sf_stride_k] =
                    static_cast<int32_t>(packed_sf);
            }
        }
    }

    if constexpr (MODE == 0) {
        if ((M & 127) != 0 && m == 0) {
            const int tail_start = M & 127;
            const int64_t kt_base = (static_cast<int64_t>(M / 128) * K_TILES + kt) * 128;
            #pragma unroll
            for (int in_tile = lane; in_tile < 128; in_tile += 32) {
                if (in_tile >= tail_start) {
                    YSf[kt_base + (in_tile & 31) * 4 + (in_tile >> 5)] = 0x7F7F7F7F;
                }
            }
        }
    }

    pdl_launch_dependents();
    cluster.barrier_wait();
}

template <int MODE>
__global__ void __cluster_dims__(8, 1, 1) __launch_bounds__(160, 2)
sm103_mhc_seam_5120_cluster8_pdl_kernel(
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ Res,
    const float* __restrict__ PrevPre,
    const float* __restrict__ PostMix,
    const float* __restrict__ Comb,
    const __nv_bfloat16* __restrict__ WNorm,
    __nv_bfloat16* __restrict__ YBf16,
    uint8_t* __restrict__ YFp8,
    int32_t* __restrict__ YSf,
    int32_t* __restrict__ YSharedSf,
    int64_t r_sf_stride_m,
    int64_t r_sf_stride_k,
    int64_t s_sf_stride_m,
    int64_t s_sf_stride_k,
    float norm_eps,
    float out_scale,
    int M,
    int shared_block_m,
    const W6C11Layout* __restrict__ w6c11,
    const int64_t* __restrict__ combine_topk_idx,
    int combine_topk,
    bool combine_has_shared
) {
    sm103_mhc_seam_5120_cluster8_pdl_impl<MODE, 0>(
        X, Res, PrevPre, PostMix, Comb, WNorm,
        nullptr, nullptr, nullptr, nullptr, nullptr,
        YBf16, YFp8, YSf, YSharedSf,
        r_sf_stride_m, r_sf_stride_k, s_sf_stride_m, s_sf_stride_k,
        0, 0, 0.0f, norm_eps, out_scale, M, shared_block_m,
        w6c11, combine_topk_idx, combine_topk, combine_has_shared);
}

template <int MODE, int RANK>
__global__ void __cluster_dims__(8, 1, 1) __launch_bounds__(160, 2)
sm103_mhc_seam_steered_5120_cluster8_pdl_kernel(
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ Res,
    const float* __restrict__ PrevPre,
    const float* __restrict__ PostMix,
    const float* __restrict__ Comb,
    const __nv_bfloat16* __restrict__ WNorm,
    const float* __restrict__ Basis,
    const float* __restrict__ ReadBasis,
    const float* __restrict__ Strength,
    const float* __restrict__ TokenScale,
    __nv_bfloat16* __restrict__ XSteered,
    __nv_bfloat16* __restrict__ YBf16,
    uint8_t* __restrict__ YFp8,
    int32_t* __restrict__ YSf,
    int32_t* __restrict__ YSharedSf,
    int64_t r_sf_stride_m,
    int64_t r_sf_stride_k,
    int64_t s_sf_stride_m,
    int64_t s_sf_stride_k,
    int64_t scale_row_stride,
    int64_t strength_stride,
    float strength_scalar,
    float norm_eps,
    float out_scale,
    int M,
    int shared_block_m
) {
    sm103_mhc_seam_5120_cluster8_pdl_impl<MODE, RANK>(
        X, Res, PrevPre, PostMix, Comb, WNorm,
        Basis, ReadBasis, Strength, TokenScale, XSteered,
        YBf16, YFp8, YSf, YSharedSf,
        r_sf_stride_m, r_sf_stride_k, s_sf_stride_m, s_sf_stride_k,
        scale_row_stride, strength_stride, strength_scalar,
        norm_eps, out_scale, M, shared_block_m,
        nullptr, nullptr, 0, false);
}

// ---------------------------------------------------------------------------
// Low-SMEM Auxiliary Shifted-mHC Kernel (<= 8 KB static SMEM, 0 B dynamic SMEM, <= 64 regs)
// Computes new_residual [M, 4, 5120] + hc_fn projection + Sinkhorn -> new_prev_mix, new_post_mix, new_comb.
// Designed to co-reside on SMs alongside 188 KB LowLatency GEMMs and MegaMoE CTAs.
// ---------------------------------------------------------------------------

template <int K_SPLITS, int O_SPLITS, int M_TILE, bool TF32_FN>
__global__ void __launch_bounds__(192, 5)
sm103_mhc_aux_5120_pdl_kernel(
    const __nv_bfloat16* __restrict__ X,          // [M, 5120]
    const __nv_bfloat16* __restrict__ Res,        // [M, 4, 5120]
    const float* __restrict__ PostMix,            // [M, 4]
    const float* __restrict__ Comb,               // [M, 4, 4]
    const float* __restrict__ Fn,                 // [24, 4 * 5120]
    const float* __restrict__ MixScales,          // [3]
    const float* __restrict__ MixBases,           // [24]
    __nv_bfloat16* __restrict__ NewRes,           // [M, 4, 5120]
    float* __restrict__ NewPrevMix,               // [M, 4]
    float* __restrict__ NewPostMix,               // [M, 4]
    float* __restrict__ NewComb,                  // [M, 4, 4]
    float* __restrict__ Workspace,                // [K_SPLITS, M, 25]
    uint32_t* __restrict__ Barrier,               // [M_CHUNKS] initialized to 0, reset by last CTA
    int M,
    float hc_norm_eps,
    float hc_pre_eps,
    float hc_post_scale,
    float sinkhorn_eps,
    int num_sinkhorn_iters
) {
    constexpr int H = 5120;
    constexpr int COLS_PER_CTA = H / K_SPLITS;  // 128 for K_SPLITS=40
    constexpr int O_PER_CTA = 24 / O_SPLITS;    // 6 for O_SPLITS=4
    static_assert(COLS_PER_CTA == 128, "sm103_mhc_aux_5120_pdl_kernel expects K_SPLITS == 40 (128 cols/CTA)");
    static_assert(O_PER_CTA == 6, "sm103_mhc_aux_5120_pdl_kernel expects O_SPLITS == 4 (6 outputs/CTA)");

    const int tid = static_cast<int>(threadIdx.x);  // 0..191 (6 warps)
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int k_split = static_cast<int>(blockIdx.x);
    const int o_split = static_cast<int>(blockIdx.y);
    const int m_chunk = static_cast<int>(blockIdx.z);
    const int col_base = k_split * COLS_PER_CTA;
    const int col = col_base + lane * 4;
    const int m_base = m_chunk * M_TILE;
    const int m_cnt = min(M_TILE, M - m_base);
    if (m_cnt <= 0) return;

    union Bf16x4 {
        uint2 u2;
        __nv_bfloat162 b2[2];
    };

    // Reuse Phase 1 SMEM (4096 B) for Phase 3 reduction (2400 B) -> total static SMEM = 4212 B <= 8 KB.
    union AuxShared {
        __align__(16) __nv_bfloat16 nr[M_TILE][4][COLS_PER_CTA];
        float red[M_TILE][6][25];
    };
    __shared__ AuxShared smem;
    __shared__ float s_sq[M_TILE];
    __shared__ float s_dot[M_TILE][O_PER_CTA];
    __shared__ int s_is_last;

    // Phase 1: warps 0..m_cnt-1 update 1 token each (32 lanes * 4 cols = 128 cols).
    if (warp < m_cnt) {
        const int m = m_base + warp;
        const float4 post4 = *reinterpret_cast<const float4*>(PostMix + m * 4);
        const float4 c0 = *reinterpret_cast<const float4*>(Comb + m * 16 + 0);
        const float4 c1 = *reinterpret_cast<const float4*>(Comb + m * 16 + 4);
        const float4 c2 = *reinterpret_cast<const float4*>(Comb + m * 16 + 8);
        const float4 c3 = *reinterpret_cast<const float4*>(Comb + m * 16 + 12);

        Bf16x4 xb, rb0, rb1, rb2, rb3;
        xb.u2 = *reinterpret_cast<const uint2*>(X + static_cast<int64_t>(m) * H + col);
        const __nv_bfloat16* rm = Res + static_cast<int64_t>(m) * (4 * H) + col;
        rb0.u2 = *reinterpret_cast<const uint2*>(rm + 0 * H);
        rb1.u2 = *reinterpret_cast<const uint2*>(rm + 1 * H);
        rb2.u2 = *reinterpret_cast<const uint2*>(rm + 2 * H);
        rb3.u2 = *reinterpret_cast<const uint2*>(rm + 3 * H);

        float sq = 0.0f;
        __nv_bfloat16* nrm = NewRes + static_cast<int64_t>(m) * (4 * H) + col;

        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            const float2 xf = __bfloat1622float2(xb.b2[h]);
            const float2 rf0 = __bfloat1622float2(rb0.b2[h]);
            const float2 rf1 = __bfloat1622float2(rb1.b2[h]);
            const float2 rf2 = __bfloat1622float2(rb2.b2[h]);
            const float2 rf3 = __bfloat1622float2(rb3.b2[h]);

            rb0.b2[h] = __floats2bfloat162_rn(
                post4.x * xf.x + c0.x * rf0.x + c1.x * rf1.x + c2.x * rf2.x + c3.x * rf3.x,
                post4.x * xf.y + c0.x * rf0.y + c1.x * rf1.y + c2.x * rf2.y + c3.x * rf3.y);
            rb1.b2[h] = __floats2bfloat162_rn(
                post4.y * xf.x + c0.y * rf0.x + c1.y * rf1.x + c2.y * rf2.x + c3.y * rf3.x,
                post4.y * xf.y + c0.y * rf0.y + c1.y * rf1.y + c2.y * rf2.y + c3.y * rf3.y);
            rb2.b2[h] = __floats2bfloat162_rn(
                post4.z * xf.x + c0.z * rf0.x + c1.z * rf1.x + c2.z * rf2.x + c3.z * rf3.x,
                post4.z * xf.y + c0.z * rf0.y + c1.z * rf1.y + c2.z * rf2.y + c3.z * rf3.y);
            rb3.b2[h] = __floats2bfloat162_rn(
                post4.w * xf.x + c0.w * rf0.x + c1.w * rf1.x + c2.w * rf2.x + c3.w * rf3.x,
                post4.w * xf.y + c0.w * rf0.y + c1.w * rf1.y + c2.w * rf2.y + c3.w * rf3.y);

            if (o_split == 0) {
                const float2 nf0 = __bfloat1622float2(rb0.b2[h]);
                const float2 nf1 = __bfloat1622float2(rb1.b2[h]);
                const float2 nf2 = __bfloat1622float2(rb2.b2[h]);
                const float2 nf3 = __bfloat1622float2(rb3.b2[h]);
                sq += nf0.x * nf0.x + nf0.y * nf0.y
                    + nf1.x * nf1.x + nf1.y * nf1.y
                    + nf2.x * nf2.x + nf2.y * nf2.y
                    + nf3.x * nf3.x + nf3.y * nf3.y;
            }
        }

        if (o_split == 0) {
            *reinterpret_cast<uint2*>(nrm + 0 * H) = rb0.u2;
            *reinterpret_cast<uint2*>(nrm + 1 * H) = rb1.u2;
            *reinterpret_cast<uint2*>(nrm + 2 * H) = rb2.u2;
            *reinterpret_cast<uint2*>(nrm + 3 * H) = rb3.u2;
            const float w_sq = warp_sum_all_f32(sq);
            if (lane == 0) {
                s_sq[warp] = w_sq;
            }
        }

        *reinterpret_cast<uint2*>(&smem.nr[warp][0][lane * 4]) = rb0.u2;
        *reinterpret_cast<uint2*>(&smem.nr[warp][1][lane * 4]) = rb1.u2;
        *reinterpret_cast<uint2*>(&smem.nr[warp][2][lane * 4]) = rb2.u2;
        *reinterpret_cast<uint2*>(&smem.nr[warp][3][lane * 4]) = rb3.u2;
    }
    __syncthreads();

    // Phase 2: all 6 warps compute 1 output logit each (o = o_split * 6 + warp) with 128-bit Fn loads.
    const int o = o_split * O_PER_CTA + warp;
    const int64_t fn_base = static_cast<int64_t>(o) * (4 * H) + col;
    float4 fn_r[4];
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        fn_r[r] = *reinterpret_cast<const float4*>(Fn + fn_base + r * H);
    }
    if (TF32_FN) {
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            fn_r[r].x = round_tf32(fn_r[r].x);
            fn_r[r].y = round_tf32(fn_r[r].y);
            fn_r[r].z = round_tf32(fn_r[r].z);
            fn_r[r].w = round_tf32(fn_r[r].w);
        }
    }

    #pragma unroll
    for (int ml = 0; ml < M_TILE; ++ml) {
        if (ml < m_cnt) {
            float a = 0.0f;
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                Bf16x4 nrb;
                nrb.u2 = *reinterpret_cast<const uint2*>(&smem.nr[ml][r][lane * 4]);
                const float2 n0 = __bfloat1622float2(nrb.b2[0]);
                const float2 n1 = __bfloat1622float2(nrb.b2[1]);
                a = fmaf(n0.x, fn_r[r].x, fmaf(n0.y, fn_r[r].y,
                    fmaf(n1.x, fn_r[r].z, fmaf(n1.y, fn_r[r].w, a))));
            }
            const float sum = warp_sum_all_f32(a);
            if (lane == 0) {
                s_dot[ml][warp] = sum;
            }
        }
    }
    __syncthreads();

    if (tid < m_cnt * O_PER_CTA) {
        const int ml = tid / O_PER_CTA;
        const int lo = tid % O_PER_CTA;
        float* const ws_dst = &Workspace[(static_cast<int64_t>(k_split) * M + (m_base + ml)) * 25 + o_split * O_PER_CTA + lo];
        asm volatile("st.relaxed.gpu.global.f32 [%0], %1;" :: "l"(ws_dst), "f"(s_dot[ml][lo]) : "memory");
    }
    if (o_split == 0 && tid < m_cnt) {
        float* const ws_sq = &Workspace[(static_cast<int64_t>(k_split) * M + (m_base + tid)) * 25 + 24];
        asm volatile("st.relaxed.gpu.global.f32 [%0], %1;" :: "l"(ws_sq), "f"(s_sq[tid]) : "memory");
    }

    __threadfence();
    if (tid == 0) {
        uint32_t old = 0u;
        asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], 1;"
                     : "=r"(old) : "l"(&Barrier[m_chunk]) : "memory");
        s_is_last = (old == static_cast<uint32_t>(K_SPLITS * O_SPLITS - 1)) ? 1 : 0;
    }
    __syncthreads();

    if (s_is_last) {
        asm volatile("fence.acq_rel.gpu;" ::: "memory");
        // Phase 3: all 6 warps reduce across k_split=0..39 in parallel (~7 iterations/warp).
        if (lane < 25) {
            for (int ml = 0; ml < m_cnt; ++ml) {
                float part = 0.0f;
                for (int k = warp; k < K_SPLITS; k += 6) {
                    const float* const ws_src = &Workspace[(static_cast<int64_t>(k) * M + (m_base + ml)) * 25 + lane];
                    float v = 0.0f;
                    asm volatile("ld.relaxed.gpu.global.f32 %0, [%1];" : "=f"(v) : "l"(ws_src) : "memory");
                    part += v;
                }
                smem.red[ml][warp][lane] = part;
            }
        }
        __syncthreads();

        const float s0 = MixScales[0];
        const float s1 = MixScales[1];
        const float s2 = MixScales[2];
        const float base_lane = (lane < 24) ? MixBases[lane] : 0.0f;

        if (warp < m_cnt) {
            const int m = m_base + warp;
            float hc_val = 0.0f;
            if (lane < 25) {
                #pragma unroll
                for (int w = 0; w < 6; ++w) {
                    hc_val += smem.red[warp][w][lane];
                }
            }
            const float hc_norm_sq = __shfl_sync(0xffffffffu, hc_val, 24);
            const float hc_rms_scale = rsqrtf(hc_norm_sq * (1.0f / static_cast<float>(4 * H)) + hc_norm_eps);

            const bool is_hc = (lane < 24);
            const bool is_pre = (lane < 4);
            const bool is_pre_or_post = (lane < 8);
            const bool is_comb = is_hc && !is_pre_or_post;

            float mix_val = 0.0f;
            if (is_hc) {
                const float scale_v = is_pre ? s0 : (is_pre_or_post ? s1 : s2);
                const float affine = hc_val * hc_rms_scale * scale_v + base_lane;
                if (is_pre_or_post) {
                    const float sig = 1.0f / (1.0f + __expf(-affine));
                    mix_val = is_pre ? (sig + hc_pre_eps) : (sig * hc_post_scale);
                } else {
                    mix_val = affine;
                }
            }

            float comb_val = is_comb ? mix_val : 0.0f;
            float row_max = comb_val;
            row_max = fmaxf(row_max, __shfl_xor_sync(0xffffffffu, row_max, 1));
            row_max = fmaxf(row_max, __shfl_xor_sync(0xffffffffu, row_max, 2));
            comb_val = __expf(comb_val - row_max);

            auto row_sum4 = [](float v) {
                v += __shfl_xor_sync(0xffffffffu, v, 1);
                v += __shfl_xor_sync(0xffffffffu, v, 2);
                return v;
            };
            auto col_sum4 = [](float v) {
                v += __shfl_xor_sync(0xffffffffu, v, 4);
                v += __shfl_xor_sync(0xffffffffu, v, 24);
                return v;
            };

            float r_sum = row_sum4(comb_val);
            comb_val = comb_val * (1.0f / r_sum) + sinkhorn_eps;
            comb_val *= (1.0f / (col_sum4(comb_val) + sinkhorn_eps));
            #pragma unroll 1
            for (int iter = 1; iter < num_sinkhorn_iters; ++iter) {
                r_sum = row_sum4(comb_val);
                comb_val *= (1.0f / (r_sum + sinkhorn_eps));
                comb_val *= (1.0f / (col_sum4(comb_val) + sinkhorn_eps));
            }

            if (is_pre) {
                NewPrevMix[m * 4 + lane] = mix_val;
            } else if (is_pre_or_post) {
                NewPostMix[m * 4 + (lane - 4)] = mix_val;
            } else if (is_comb) {
                NewComb[m * 16 + (lane - 8)] = comb_val;
            }
        }
        __syncthreads();
        if (tid == 0) {
            asm volatile("st.release.gpu.global.u32 [%0], 0;" :: "l"(&Barrier[m_chunk]) : "memory");
        }
        __threadfence();
    }
}

// Low-SMEM Low-CTA Auxiliary Shifted-mHC Kernel (K_SPLITS in {16, 20}, O_SPLITS=1, M_TILE=8, block=256).
// Only 20 (or 16) CTAs for M <= 8, eliminating 160-CTA SM starvation alongside 112-CTA q_a_kv_proj / 120-CTA router.
// Reads X and Res 1x, writes NewRes 1x, and optionally sums W6 v11 combine slots instead of reading X.
template <int K_SPLITS, int M_TILE, bool TF32_FN>
__global__ void __launch_bounds__(256, 2)
sm103_mhc_aux_5120_fast_pdl_kernel(
    const __nv_bfloat16* __restrict__ X,          // [M, 5120]
    const __nv_bfloat16* __restrict__ Res,        // [M, 4, 5120]
    const float* __restrict__ PostMix,            // [M, 4]
    const float* __restrict__ Comb,               // [M, 4, 4]
    const float* __restrict__ Fn,                 // [24, 4 * 5120]
    const float* __restrict__ MixScales,          // [3]
    const float* __restrict__ MixBases,           // [24]
    __nv_bfloat16* __restrict__ NewRes,           // [M, 4, 5120]
    float* __restrict__ NewPrevMix,               // [M, 4]
    float* __restrict__ NewPostMix,               // [M, 4]
    float* __restrict__ NewComb,                  // [M, 4, 4]
    float* __restrict__ Workspace,                // [K_SPLITS, M, 25]
    uint32_t* __restrict__ Barrier,               // [M_CHUNKS] initialized to 0, reset by last CTA
    int M,
    float hc_norm_eps,
    float hc_pre_eps,
    float hc_post_scale,
    float sinkhorn_eps,
    int num_sinkhorn_iters,
    const W6C11Layout* __restrict__ w6c11,
    const int64_t* __restrict__ combine_topk_idx,
    int combine_topk,
    bool combine_has_shared
) {
    constexpr int H = 5120;
    constexpr int COLS_PER_CTA = H / K_SPLITS;  // 256 for K_SPLITS=20, 320 for K_SPLITS=16
    static_assert(COLS_PER_CTA == 256 || COLS_PER_CTA == 320,
                  "sm103_mhc_aux_5120_fast_pdl_kernel expects K_SPLITS in {16, 20}");
    static_assert(M_TILE == 8, "sm103_mhc_aux_5120_fast_pdl_kernel expects M_TILE == 8");

    const int tid = static_cast<int>(threadIdx.x);  // 0..255 (8 warps)
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int k_split = static_cast<int>(blockIdx.x);
    const int m_chunk = static_cast<int>(blockIdx.z);
    const int col_base = k_split * COLS_PER_CTA;
    const int col = col_base + lane * 8;
    const int m_base = m_chunk * M_TILE;
    const int m_cnt = min(M_TILE, M - m_base);
    if (m_cnt <= 0) return;

    const bool use_slots = (w6c11 != nullptr && combine_topk_idx != nullptr &&
                            w6c11->magic == kW6C11Magic && w6c11->slot_base != 0ull);

    union Bf16x8 {
        uint4 u4;
        __nv_bfloat162 b2[4];
    };
    union Bf16x2 {
        uint32_t u1;
        __nv_bfloat162 b2;
    };

    union AuxFastShared {
        __align__(16) __nv_bfloat16 nr[M_TILE][4][COLS_PER_CTA];
        float red[M_TILE][8][25];
    };
    __shared__ AuxFastShared smem;
    __shared__ float s_sq[M_TILE];
    __shared__ float s_dot[M_TILE][24];
    __shared__ int s_is_last;

    // Phase 1: warps 0..m_cnt-1 update 1 token each (32 lanes * 8 cols = 256 cols + optional 64-col tail).
    if (warp < m_cnt) {
        const int m = m_base + warp;
        const float4 post4 = *reinterpret_cast<const float4*>(PostMix + m * 4);
        const float4 c0 = *reinterpret_cast<const float4*>(Comb + m * 16 + 0);
        const float4 c1 = *reinterpret_cast<const float4*>(Comb + m * 16 + 4);
        const float4 c2 = *reinterpret_cast<const float4*>(Comb + m * 16 + 8);
        const float4 c3 = *reinterpret_cast<const float4*>(Comb + m * 16 + 12);

        Bf16x8 xb, rb0, rb1, rb2, rb3;
        if (use_slots) {
            xb.u4 = load_x_bf16x8_from_slots(
                w6c11, combine_topk_idx, combine_topk, combine_has_shared, m, col);
        } else {
            xb.u4 = *reinterpret_cast<const uint4*>(X + static_cast<int64_t>(m) * H + col);
        }
        const __nv_bfloat16* rm = Res + static_cast<int64_t>(m) * (4 * H) + col;
        rb0.u4 = *reinterpret_cast<const uint4*>(rm + 0 * H);
        rb1.u4 = *reinterpret_cast<const uint4*>(rm + 1 * H);
        rb2.u4 = *reinterpret_cast<const uint4*>(rm + 2 * H);
        rb3.u4 = *reinterpret_cast<const uint4*>(rm + 3 * H);

        float sq = 0.0f;
        __nv_bfloat16* nrm = NewRes + static_cast<int64_t>(m) * (4 * H) + col;

        #pragma unroll
        for (int h = 0; h < 4; ++h) {
            const float2 xf = __bfloat1622float2(xb.b2[h]);
            const float2 rf0 = __bfloat1622float2(rb0.b2[h]);
            const float2 rf1 = __bfloat1622float2(rb1.b2[h]);
            const float2 rf2 = __bfloat1622float2(rb2.b2[h]);
            const float2 rf3 = __bfloat1622float2(rb3.b2[h]);

            rb0.b2[h] = __floats2bfloat162_rn(
                post4.x * xf.x + c0.x * rf0.x + c1.x * rf1.x + c2.x * rf2.x + c3.x * rf3.x,
                post4.x * xf.y + c0.x * rf0.y + c1.x * rf1.y + c2.x * rf2.y + c3.x * rf3.y);
            rb1.b2[h] = __floats2bfloat162_rn(
                post4.y * xf.x + c0.y * rf0.x + c1.y * rf1.x + c2.y * rf2.x + c3.y * rf3.x,
                post4.y * xf.y + c0.y * rf0.y + c1.y * rf1.y + c2.y * rf2.y + c3.y * rf3.y);
            rb2.b2[h] = __floats2bfloat162_rn(
                post4.z * xf.x + c0.z * rf0.x + c1.z * rf1.x + c2.z * rf2.x + c3.z * rf3.x,
                post4.z * xf.y + c0.z * rf0.y + c1.z * rf1.y + c2.z * rf2.y + c3.z * rf3.y);
            rb3.b2[h] = __floats2bfloat162_rn(
                post4.w * xf.x + c0.w * rf0.x + c1.w * rf1.x + c2.w * rf2.x + c3.w * rf3.x,
                post4.w * xf.y + c0.w * rf0.y + c1.w * rf1.y + c2.w * rf2.y + c3.w * rf3.y);

            const float2 nf0 = __bfloat1622float2(rb0.b2[h]);
            const float2 nf1 = __bfloat1622float2(rb1.b2[h]);
            const float2 nf2 = __bfloat1622float2(rb2.b2[h]);
            const float2 nf3 = __bfloat1622float2(rb3.b2[h]);
            sq += nf0.x * nf0.x + nf0.y * nf0.y
                + nf1.x * nf1.x + nf1.y * nf1.y
                + nf2.x * nf2.x + nf2.y * nf2.y
                + nf3.x * nf3.x + nf3.y * nf3.y;
        }

        *reinterpret_cast<uint4*>(nrm + 0 * H) = rb0.u4;
        *reinterpret_cast<uint4*>(nrm + 1 * H) = rb1.u4;
        *reinterpret_cast<uint4*>(nrm + 2 * H) = rb2.u4;
        *reinterpret_cast<uint4*>(nrm + 3 * H) = rb3.u4;

        *reinterpret_cast<uint4*>(&smem.nr[warp][0][lane * 8]) = rb0.u4;
        *reinterpret_cast<uint4*>(&smem.nr[warp][1][lane * 8]) = rb1.u4;
        *reinterpret_cast<uint4*>(&smem.nr[warp][2][lane * 8]) = rb2.u4;
        *reinterpret_cast<uint4*>(&smem.nr[warp][3][lane * 8]) = rb3.u4;

        if constexpr (COLS_PER_CTA == 320) {
            const int col_t = col_base + 256 + lane * 2;
            Bf16x2 xt, rt0, rt1, rt2, rt3;
            if (use_slots) {
                xt.u1 = load_x_bf16x2_from_slots(
                    w6c11, combine_topk_idx, combine_topk, combine_has_shared, m, col_t);
            } else {
                xt.u1 = *reinterpret_cast<const uint32_t*>(X + static_cast<int64_t>(m) * H + col_t);
            }
            const __nv_bfloat16* rmt = Res + static_cast<int64_t>(m) * (4 * H) + col_t;
            rt0.u1 = *reinterpret_cast<const uint32_t*>(rmt + 0 * H);
            rt1.u1 = *reinterpret_cast<const uint32_t*>(rmt + 1 * H);
            rt2.u1 = *reinterpret_cast<const uint32_t*>(rmt + 2 * H);
            rt3.u1 = *reinterpret_cast<const uint32_t*>(rmt + 3 * H);

            const float2 xf = __bfloat1622float2(xt.b2);
            const float2 rf0 = __bfloat1622float2(rt0.b2);
            const float2 rf1 = __bfloat1622float2(rt1.b2);
            const float2 rf2 = __bfloat1622float2(rt2.b2);
            const float2 rf3 = __bfloat1622float2(rt3.b2);

            rt0.b2 = __floats2bfloat162_rn(
                post4.x * xf.x + c0.x * rf0.x + c1.x * rf1.x + c2.x * rf2.x + c3.x * rf3.x,
                post4.x * xf.y + c0.x * rf0.y + c1.x * rf1.y + c2.x * rf2.y + c3.x * rf3.y);
            rt1.b2 = __floats2bfloat162_rn(
                post4.y * xf.x + c0.y * rf0.x + c1.y * rf1.x + c2.y * rf2.x + c3.y * rf3.x,
                post4.y * xf.y + c0.y * rf0.y + c1.y * rf1.y + c2.y * rf2.y + c3.y * rf3.y);
            rt2.b2 = __floats2bfloat162_rn(
                post4.z * xf.x + c0.z * rf0.x + c1.z * rf1.x + c2.z * rf2.x + c3.z * rf3.x,
                post4.z * xf.y + c0.z * rf0.y + c1.z * rf1.y + c2.z * rf2.y + c3.z * rf3.y);
            rt3.b2 = __floats2bfloat162_rn(
                post4.w * xf.x + c0.w * rf0.x + c1.w * rf1.x + c2.w * rf2.x + c3.w * rf3.x,
                post4.w * xf.y + c0.w * rf0.y + c1.w * rf1.y + c2.w * rf2.y + c3.w * rf3.y);

            const float2 nf0 = __bfloat1622float2(rt0.b2);
            const float2 nf1 = __bfloat1622float2(rt1.b2);
            const float2 nf2 = __bfloat1622float2(rt2.b2);
            const float2 nf3 = __bfloat1622float2(rt3.b2);
            sq += nf0.x * nf0.x + nf0.y * nf0.y
                + nf1.x * nf1.x + nf1.y * nf1.y
                + nf2.x * nf2.x + nf2.y * nf2.y
                + nf3.x * nf3.x + nf3.y * nf3.y;

            __nv_bfloat16* nrmt = NewRes + static_cast<int64_t>(m) * (4 * H) + col_t;
            *reinterpret_cast<uint32_t*>(nrmt + 0 * H) = rt0.u1;
            *reinterpret_cast<uint32_t*>(nrmt + 1 * H) = rt1.u1;
            *reinterpret_cast<uint32_t*>(nrmt + 2 * H) = rt2.u1;
            *reinterpret_cast<uint32_t*>(nrmt + 3 * H) = rt3.u1;

            *reinterpret_cast<uint32_t*>(&smem.nr[warp][0][256 + lane * 2]) = rt0.u1;
            *reinterpret_cast<uint32_t*>(&smem.nr[warp][1][256 + lane * 2]) = rt1.u1;
            *reinterpret_cast<uint32_t*>(&smem.nr[warp][2][256 + lane * 2]) = rt2.u1;
            *reinterpret_cast<uint32_t*>(&smem.nr[warp][3][256 + lane * 2]) = rt3.u1;
        }

        const float w_sq = warp_sum_all_f32(sq);
        if (lane == 0) {
            s_sq[warp] = w_sq;
        }
    }
    __syncthreads();

    // Phase 2: all 8 warps compute 3 outputs each (O_SPLITS=1, 8*3 = 24 outputs) from SMEM nr.
    #pragma unroll
    for (int io = 0; io < 3; ++io) {
        const int o = warp * 3 + io;
        const int64_t fn_base = static_cast<int64_t>(o) * (4 * H) + col;
        float4 fn_lo[4], fn_hi[4];
        float2 fn_t[4];
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            fn_lo[r] = *reinterpret_cast<const float4*>(Fn + fn_base + r * H);
            fn_hi[r] = *reinterpret_cast<const float4*>(Fn + fn_base + r * H + 4);
            if (TF32_FN) {
                fn_lo[r].x = round_tf32(fn_lo[r].x); fn_lo[r].y = round_tf32(fn_lo[r].y);
                fn_lo[r].z = round_tf32(fn_lo[r].z); fn_lo[r].w = round_tf32(fn_lo[r].w);
                fn_hi[r].x = round_tf32(fn_hi[r].x); fn_hi[r].y = round_tf32(fn_hi[r].y);
                fn_hi[r].z = round_tf32(fn_hi[r].z); fn_hi[r].w = round_tf32(fn_hi[r].w);
            }
            if constexpr (COLS_PER_CTA == 320) {
                const int64_t fn_t_base = static_cast<int64_t>(o) * (4 * H) + col_base + 256 + lane * 2;
                fn_t[r] = *reinterpret_cast<const float2*>(Fn + fn_t_base + r * H);
                if (TF32_FN) {
                    fn_t[r].x = round_tf32(fn_t[r].x);
                    fn_t[r].y = round_tf32(fn_t[r].y);
                }
            }
        }

        #pragma unroll
        for (int ml = 0; ml < M_TILE; ++ml) {
            if (ml < m_cnt) {
                float a = 0.0f;
                #pragma unroll
                for (int r = 0; r < 4; ++r) {
                    Bf16x8 nrb;
                    nrb.u4 = *reinterpret_cast<const uint4*>(&smem.nr[ml][r][lane * 8]);
                    const float2 n0 = __bfloat1622float2(nrb.b2[0]);
                    const float2 n1 = __bfloat1622float2(nrb.b2[1]);
                    const float2 n2 = __bfloat1622float2(nrb.b2[2]);
                    const float2 n3 = __bfloat1622float2(nrb.b2[3]);
                    a = fmaf(n0.x, fn_lo[r].x, fmaf(n0.y, fn_lo[r].y,
                        fmaf(n1.x, fn_lo[r].z, fmaf(n1.y, fn_lo[r].w, a))));
                    a = fmaf(n2.x, fn_hi[r].x, fmaf(n2.y, fn_hi[r].y,
                        fmaf(n3.x, fn_hi[r].z, fmaf(n3.y, fn_hi[r].w, a))));
                    if constexpr (COLS_PER_CTA == 320) {
                        Bf16x2 nrt;
                        nrt.u1 = *reinterpret_cast<const uint32_t*>(&smem.nr[ml][r][256 + lane * 2]);
                        const float2 nt = __bfloat1622float2(nrt.b2);
                        a = fmaf(nt.x, fn_t[r].x, fmaf(nt.y, fn_t[r].y, a));
                    }
                }
                const float sum = warp_sum_all_f32(a);
                if (lane == 0) {
                    s_dot[ml][o] = sum;
                }
            }
        }
    }
    __syncthreads();

    if (tid < m_cnt * 24) {
        const int ml = tid / 24;
        const int o = tid % 24;
        float* const ws_dst = &Workspace[(static_cast<int64_t>(k_split) * M + (m_base + ml)) * 25 + o];
        asm volatile("st.relaxed.gpu.global.f32 [%0], %1;" :: "l"(ws_dst), "f"(s_dot[ml][o]) : "memory");
    }
    if (tid < m_cnt) {
        float* const ws_sq = &Workspace[(static_cast<int64_t>(k_split) * M + (m_base + tid)) * 25 + 24];
        asm volatile("st.relaxed.gpu.global.f32 [%0], %1;" :: "l"(ws_sq), "f"(s_sq[tid]) : "memory");
    }

    __threadfence();
    if (tid == 0) {
        uint32_t old = 0u;
        asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], 1;"
                     : "=r"(old) : "l"(&Barrier[m_chunk]) : "memory");
        s_is_last = (old == static_cast<uint32_t>(K_SPLITS - 1)) ? 1 : 0;
    }
    __syncthreads();

    if (s_is_last) {
        asm volatile("fence.acq_rel.gpu;" ::: "memory");
        if (lane < 25) {
            for (int ml = 0; ml < m_cnt; ++ml) {
                float part = 0.0f;
                for (int k = warp; k < K_SPLITS; k += 8) {
                    const float* const ws_src = &Workspace[(static_cast<int64_t>(k) * M + (m_base + ml)) * 25 + lane];
                    float v = 0.0f;
                    asm volatile("ld.relaxed.gpu.global.f32 %0, [%1];" : "=f"(v) : "l"(ws_src) : "memory");
                    part += v;
                }
                smem.red[ml][warp][lane] = part;
            }
        }
        __syncthreads();

        const float s0 = MixScales[0];
        const float s1 = MixScales[1];
        const float s2 = MixScales[2];
        const float base_lane = (lane < 24) ? MixBases[lane] : 0.0f;

        if (warp < m_cnt) {
            const int m = m_base + warp;
            float hc_val = 0.0f;
            if (lane < 25) {
                #pragma unroll
                for (int w = 0; w < 8; ++w) {
                    hc_val += smem.red[warp][w][lane];
                }
            }
            const float hc_norm_sq = __shfl_sync(0xffffffffu, hc_val, 24);
            const float hc_rms_scale = rsqrtf(hc_norm_sq * (1.0f / static_cast<float>(4 * H)) + hc_norm_eps);

            const bool is_hc = (lane < 24);
            const bool is_pre = (lane < 4);
            const bool is_pre_or_post = (lane < 8);
            const bool is_comb = is_hc && !is_pre_or_post;

            float mix_val = 0.0f;
            if (is_hc) {
                const float scale_v = is_pre ? s0 : (is_pre_or_post ? s1 : s2);
                const float affine = hc_val * hc_rms_scale * scale_v + base_lane;
                if (is_pre_or_post) {
                    const float sig = 1.0f / (1.0f + __expf(-affine));
                    mix_val = is_pre ? (sig + hc_pre_eps) : (sig * hc_post_scale);
                } else {
                    mix_val = affine;
                }
            }

            float comb_val = is_comb ? mix_val : 0.0f;
            float row_max = comb_val;
            row_max = fmaxf(row_max, __shfl_xor_sync(0xffffffffu, row_max, 1));
            row_max = fmaxf(row_max, __shfl_xor_sync(0xffffffffu, row_max, 2));
            comb_val = __expf(comb_val - row_max);

            auto row_sum4 = [](float v) {
                v += __shfl_xor_sync(0xffffffffu, v, 1);
                v += __shfl_xor_sync(0xffffffffu, v, 2);
                return v;
            };
            auto col_sum4 = [](float v) {
                v += __shfl_xor_sync(0xffffffffu, v, 4);
                v += __shfl_xor_sync(0xffffffffu, v, 24);
                return v;
            };

            float r_sum = row_sum4(comb_val);
            comb_val = comb_val * (1.0f / r_sum) + sinkhorn_eps;
            comb_val *= (1.0f / (col_sum4(comb_val) + sinkhorn_eps));
            #pragma unroll 1
            for (int iter = 1; iter < num_sinkhorn_iters; ++iter) {
                r_sum = row_sum4(comb_val);
                comb_val *= (1.0f / (r_sum + sinkhorn_eps));
                comb_val *= (1.0f / (col_sum4(comb_val) + sinkhorn_eps));
            }

            if (is_pre) {
                NewPrevMix[m * 4 + lane] = mix_val;
            } else if (is_pre_or_post) {
                NewPostMix[m * 4 + (lane - 4)] = mix_val;
            } else if (is_comb) {
                NewComb[m * 16 + (lane - 8)] = comb_val;
            }
        }
        __syncthreads();
        if (tid == 0) {
            asm volatile("st.release.gpu.global.u32 [%0], 0;" :: "l"(&Barrier[m_chunk]) : "memory");
        }
        __threadfence();
    }
}

template <int K_SPLITS, int O_SPLITS, int BLOCK_THREADS, int M_TILE>
__global__ void __launch_bounds__(BLOCK_THREADS, 4)
sm103_mhc_aux_5120_o3_pdl_kernel(
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ Res,
    const float* __restrict__ PostMix,
    const float* __restrict__ Comb,
    const float* __restrict__ Fn,
    const float* __restrict__ MixScales,
    const float* __restrict__ MixBases,
    __nv_bfloat16* __restrict__ NewRes,
    float* __restrict__ NewPrevMix,
    float* __restrict__ NewPostMix,
    float* __restrict__ NewComb,
    float* __restrict__ Workspace,
    uint32_t* __restrict__ Barrier,
    int M,
    float hc_norm_eps,
    float hc_pre_eps,
    float hc_post_scale,
    float sinkhorn_eps,
    int num_sinkhorn_iters,
    const W6C11Layout* __restrict__ w6c11,
    const int64_t* __restrict__ combine_topk_idx,
    int combine_topk,
    bool combine_has_shared
) {
    constexpr int H = 5120;
    constexpr int COLS_PER_CTA = H / K_SPLITS;
    constexpr int OUT_PER_CTA = 24 / O_SPLITS;
    constexpr int NWARPS = BLOCK_THREADS / 32;
    static_assert(H % K_SPLITS == 0);
    static_assert(24 % O_SPLITS == 0);
    static_assert(OUT_PER_CTA == NWARPS);
    static_assert(COLS_PER_CTA == 256 || COLS_PER_CTA == 320);

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int k_split = static_cast<int>(blockIdx.x);
    const int o_split = static_cast<int>(blockIdx.y);
    const int m_chunk = static_cast<int>(blockIdx.z);
    const int col_base = k_split * COLS_PER_CTA;
    const int m_base = m_chunk * M_TILE;
    const int m_cnt = min(M_TILE, M - m_base);
    if (m_cnt <= 0) return;

    const bool use_slots = (w6c11 != nullptr && combine_topk_idx != nullptr &&
                            w6c11->magic == kW6C11Magic && w6c11->slot_base != 0ull);

    union Bf16x8 { uint4 u4; __nv_bfloat162 b2[4]; };
    union Bf16x2 { uint32_t u1; __nv_bfloat162 b2; };

    union Shared {
        __align__(16) __nv_bfloat16 nr[M_TILE][4][COLS_PER_CTA];
        float red[M_TILE][NWARPS][25];
    };
    __shared__ Shared smem;
    __shared__ float s_sq[M_TILE];
    __shared__ float s_dot[M_TILE][OUT_PER_CTA];
    __shared__ int s_is_last;

    if (o_split == 0 && tid < M_TILE) s_sq[tid] = 0.0f;

    for (int ml = warp; ml < m_cnt; ml += NWARPS) {
        const int m = m_base + ml;
        const float4 post4 = *reinterpret_cast<const float4*>(PostMix + m * 4);
        const float4 c0 = *reinterpret_cast<const float4*>(Comb + m * 16 + 0);
        const float4 c1 = *reinterpret_cast<const float4*>(Comb + m * 16 + 4);
        const float4 c2 = *reinterpret_cast<const float4*>(Comb + m * 16 + 8);
        const float4 c3 = *reinterpret_cast<const float4*>(Comb + m * 16 + 12);

        float sq = 0.0f;
        const int lcol = lane * 8;
        const int col = col_base + lcol;
        Bf16x8 xb, rb0, rb1, rb2, rb3;
        if (use_slots) {
            xb.u4 = load_x_bf16x8_from_slots(
                w6c11, combine_topk_idx, combine_topk, combine_has_shared, m, col);
        } else {
            xb.u4 = __ldg(reinterpret_cast<const uint4*>(X + static_cast<int64_t>(m) * H + col));
        }
        const __nv_bfloat16* rm = Res + static_cast<int64_t>(m) * (4 * H) + col;
        rb0.u4 = __ldg(reinterpret_cast<const uint4*>(rm + 0 * H));
        rb1.u4 = __ldg(reinterpret_cast<const uint4*>(rm + 1 * H));
        rb2.u4 = __ldg(reinterpret_cast<const uint4*>(rm + 2 * H));
        rb3.u4 = __ldg(reinterpret_cast<const uint4*>(rm + 3 * H));

        #pragma unroll
        for (int h = 0; h < 4; ++h) {
            const float2 xf = __bfloat1622float2(xb.b2[h]);
            const float2 rf0 = __bfloat1622float2(rb0.b2[h]);
            const float2 rf1 = __bfloat1622float2(rb1.b2[h]);
            const float2 rf2 = __bfloat1622float2(rb2.b2[h]);
            const float2 rf3 = __bfloat1622float2(rb3.b2[h]);
            rb0.b2[h] = __floats2bfloat162_rn(
                post4.x * xf.x + c0.x * rf0.x + c1.x * rf1.x + c2.x * rf2.x + c3.x * rf3.x,
                post4.x * xf.y + c0.x * rf0.y + c1.x * rf1.y + c2.x * rf2.y + c3.x * rf3.y);
            rb1.b2[h] = __floats2bfloat162_rn(
                post4.y * xf.x + c0.y * rf0.x + c1.y * rf1.x + c2.y * rf2.x + c3.y * rf3.x,
                post4.y * xf.y + c0.y * rf0.y + c1.y * rf1.y + c2.y * rf2.y + c3.y * rf3.y);
            rb2.b2[h] = __floats2bfloat162_rn(
                post4.z * xf.x + c0.z * rf0.x + c1.z * rf1.x + c2.z * rf2.x + c3.z * rf3.x,
                post4.z * xf.y + c0.z * rf0.y + c1.z * rf1.y + c2.z * rf2.y + c3.z * rf3.y);
            rb3.b2[h] = __floats2bfloat162_rn(
                post4.w * xf.x + c0.w * rf0.x + c1.w * rf1.x + c2.w * rf2.x + c3.w * rf3.x,
                post4.w * xf.y + c0.w * rf0.y + c1.w * rf1.y + c2.w * rf2.y + c3.w * rf3.y);
            if (o_split == 0) {
                const float2 nf0 = __bfloat1622float2(rb0.b2[h]);
                const float2 nf1 = __bfloat1622float2(rb1.b2[h]);
                const float2 nf2 = __bfloat1622float2(rb2.b2[h]);
                const float2 nf3 = __bfloat1622float2(rb3.b2[h]);
                sq += nf0.x * nf0.x + nf0.y * nf0.y
                    + nf1.x * nf1.x + nf1.y * nf1.y
                    + nf2.x * nf2.x + nf2.y * nf2.y
                    + nf3.x * nf3.x + nf3.y * nf3.y;
            }
        }
        if (o_split == 0) {
            __nv_bfloat16* nrm = NewRes + static_cast<int64_t>(m) * (4 * H) + col;
            *reinterpret_cast<uint4*>(nrm + 0 * H) = rb0.u4;
            *reinterpret_cast<uint4*>(nrm + 1 * H) = rb1.u4;
            *reinterpret_cast<uint4*>(nrm + 2 * H) = rb2.u4;
            *reinterpret_cast<uint4*>(nrm + 3 * H) = rb3.u4;
        }
        *reinterpret_cast<uint4*>(&smem.nr[ml][0][lcol]) = rb0.u4;
        *reinterpret_cast<uint4*>(&smem.nr[ml][1][lcol]) = rb1.u4;
        *reinterpret_cast<uint4*>(&smem.nr[ml][2][lcol]) = rb2.u4;
        *reinterpret_cast<uint4*>(&smem.nr[ml][3][lcol]) = rb3.u4;

        if constexpr (COLS_PER_CTA == 320) {
            const int lcol_t = 256 + lane * 2;
            const int col_t = col_base + lcol_t;
            Bf16x2 xt, rt0, rt1, rt2, rt3;
            if (use_slots) {
                xt.u1 = load_x_bf16x2_from_slots(
                    w6c11, combine_topk_idx, combine_topk, combine_has_shared, m, col_t);
            } else {
                xt.u1 = __ldg(reinterpret_cast<const uint32_t*>(X + static_cast<int64_t>(m) * H + col_t));
            }
            const __nv_bfloat16* rmt = Res + static_cast<int64_t>(m) * (4 * H) + col_t;
            rt0.u1 = __ldg(reinterpret_cast<const uint32_t*>(rmt + 0 * H));
            rt1.u1 = __ldg(reinterpret_cast<const uint32_t*>(rmt + 1 * H));
            rt2.u1 = __ldg(reinterpret_cast<const uint32_t*>(rmt + 2 * H));
            rt3.u1 = __ldg(reinterpret_cast<const uint32_t*>(rmt + 3 * H));
            const float2 xf = __bfloat1622float2(xt.b2);
            const float2 rf0 = __bfloat1622float2(rt0.b2);
            const float2 rf1 = __bfloat1622float2(rt1.b2);
            const float2 rf2 = __bfloat1622float2(rt2.b2);
            const float2 rf3 = __bfloat1622float2(rt3.b2);
            rt0.b2 = __floats2bfloat162_rn(
                post4.x * xf.x + c0.x * rf0.x + c1.x * rf1.x + c2.x * rf2.x + c3.x * rf3.x,
                post4.x * xf.y + c0.x * rf0.y + c1.x * rf1.y + c2.x * rf2.y + c3.x * rf3.y);
            rt1.b2 = __floats2bfloat162_rn(
                post4.y * xf.x + c0.y * rf0.x + c1.y * rf1.x + c2.y * rf2.x + c3.y * rf3.x,
                post4.y * xf.y + c0.y * rf0.y + c1.y * rf1.y + c2.y * rf2.y + c3.y * rf3.y);
            rt2.b2 = __floats2bfloat162_rn(
                post4.z * xf.x + c0.z * rf0.x + c1.z * rf1.x + c2.z * rf2.x + c3.z * rf3.x,
                post4.z * xf.y + c0.z * rf0.y + c1.z * rf1.y + c2.z * rf2.y + c3.z * rf3.y);
            rt3.b2 = __floats2bfloat162_rn(
                post4.w * xf.x + c0.w * rf0.x + c1.w * rf1.x + c2.w * rf2.x + c3.w * rf3.x,
                post4.w * xf.y + c0.w * rf0.y + c1.w * rf1.y + c2.w * rf2.y + c3.w * rf3.y);
            if (o_split == 0) {
                const float2 nf0 = __bfloat1622float2(rt0.b2);
                const float2 nf1 = __bfloat1622float2(rt1.b2);
                const float2 nf2 = __bfloat1622float2(rt2.b2);
                const float2 nf3 = __bfloat1622float2(rt3.b2);
                sq += nf0.x * nf0.x + nf0.y * nf0.y
                    + nf1.x * nf1.x + nf1.y * nf1.y
                    + nf2.x * nf2.x + nf2.y * nf2.y
                    + nf3.x * nf3.x + nf3.y * nf3.y;
                __nv_bfloat16* nrmt = NewRes + static_cast<int64_t>(m) * (4 * H) + col_t;
                *reinterpret_cast<uint32_t*>(nrmt + 0 * H) = rt0.u1;
                *reinterpret_cast<uint32_t*>(nrmt + 1 * H) = rt1.u1;
                *reinterpret_cast<uint32_t*>(nrmt + 2 * H) = rt2.u1;
                *reinterpret_cast<uint32_t*>(nrmt + 3 * H) = rt3.u1;
            }
            *reinterpret_cast<uint32_t*>(&smem.nr[ml][0][lcol_t]) = rt0.u1;
            *reinterpret_cast<uint32_t*>(&smem.nr[ml][1][lcol_t]) = rt1.u1;
            *reinterpret_cast<uint32_t*>(&smem.nr[ml][2][lcol_t]) = rt2.u1;
            *reinterpret_cast<uint32_t*>(&smem.nr[ml][3][lcol_t]) = rt3.u1;
        }
        if (o_split == 0) {
            const float w_sq = warp_sum_all_f32(sq);
            if (lane == 0) s_sq[ml] = w_sq;
        }
    }
    __syncthreads();

    const int o = o_split * OUT_PER_CTA + warp;
    const int64_t fn_base = static_cast<int64_t>(o) * (4 * H) + col_base;
    float acc[M_TILE];
    #pragma unroll
    for (int ml = 0; ml < M_TILE; ++ml) acc[ml] = 0.0f;

    const int lcol = lane * 8;
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        const float4 fn_lo = __ldg(reinterpret_cast<const float4*>(Fn + fn_base + r * H + lcol));
        const float4 fn_hi = __ldg(reinterpret_cast<const float4*>(Fn + fn_base + r * H + lcol + 4));
        #pragma unroll
        for (int ml = 0; ml < M_TILE; ++ml) {
            if (ml < m_cnt) {
                Bf16x8 nrb;
                nrb.u4 = *reinterpret_cast<const uint4*>(&smem.nr[ml][r][lcol]);
                const float2 n0 = __bfloat1622float2(nrb.b2[0]);
                const float2 n1 = __bfloat1622float2(nrb.b2[1]);
                const float2 n2 = __bfloat1622float2(nrb.b2[2]);
                const float2 n3 = __bfloat1622float2(nrb.b2[3]);
                acc[ml] = fmaf(n0.x, fn_lo.x, fmaf(n0.y, fn_lo.y,
                          fmaf(n1.x, fn_lo.z, fmaf(n1.y, fn_lo.w, acc[ml]))));
                acc[ml] = fmaf(n2.x, fn_hi.x, fmaf(n2.y, fn_hi.y,
                          fmaf(n3.x, fn_hi.z, fmaf(n3.y, fn_hi.w, acc[ml]))));
            }
        }
    }
    if constexpr (COLS_PER_CTA == 320) {
        const int lcol_t = 256 + lane * 2;
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            const float2 fn_t = __ldg(reinterpret_cast<const float2*>(Fn + fn_base + r * H + lcol_t));
            #pragma unroll
            for (int ml = 0; ml < M_TILE; ++ml) {
                if (ml < m_cnt) {
                    Bf16x2 nrt;
                    nrt.u1 = *reinterpret_cast<const uint32_t*>(&smem.nr[ml][r][lcol_t]);
                    const float2 nt = __bfloat1622float2(nrt.b2);
                    acc[ml] = fmaf(nt.x, fn_t.x, fmaf(nt.y, fn_t.y, acc[ml]));
                }
            }
        }
    }
    #pragma unroll
    for (int ml = 0; ml < M_TILE; ++ml) {
        if (ml < m_cnt) {
            const float sum = warp_sum_all_f32(acc[ml]);
            if (lane == 0) s_dot[ml][warp] = sum;
        }
    }
    __syncthreads();

    if (tid < m_cnt * OUT_PER_CTA) {
        const int ml = tid / OUT_PER_CTA;
        const int io = tid % OUT_PER_CTA;
        const int oo = o_split * OUT_PER_CTA + io;
        float* const ws_dst = &Workspace[(static_cast<int64_t>(k_split) * M + (m_base + ml)) * 25 + oo];
        asm volatile("st.relaxed.gpu.global.f32 [%0], %1;" :: "l"(ws_dst), "f"(s_dot[ml][io]) : "memory");
    }
    if (o_split == 0 && tid < m_cnt) {
        float* const ws_sq = &Workspace[(static_cast<int64_t>(k_split) * M + (m_base + tid)) * 25 + 24];
        asm volatile("st.relaxed.gpu.global.f32 [%0], %1;" :: "l"(ws_sq), "f"(s_sq[tid]) : "memory");
    }

    __threadfence();
    if (tid == 0) {
        uint32_t old = 0u;
        asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], 1;"
                     : "=r"(old) : "l"(&Barrier[m_chunk]) : "memory");
        s_is_last = (old == static_cast<uint32_t>(K_SPLITS * O_SPLITS - 1)) ? 1 : 0;
    }
    __syncthreads();

    if (s_is_last) {
        asm volatile("fence.acq_rel.gpu;" ::: "memory");
        if (lane < 25) {
            for (int ml = 0; ml < m_cnt; ++ml) {
                float part = 0.0f;
                for (int k = warp; k < K_SPLITS; k += NWARPS) {
                    const float* const ws_src = &Workspace[(static_cast<int64_t>(k) * M + (m_base + ml)) * 25 + lane];
                    float v = 0.0f;
                    asm volatile("ld.relaxed.gpu.global.f32 %0, [%1];" : "=f"(v) : "l"(ws_src) : "memory");
                    part += v;
                }
                smem.red[ml][warp][lane] = part;
            }
        }
        __syncthreads();

        const float s0 = MixScales[0];
        const float s1 = MixScales[1];
        const float s2 = MixScales[2];
        const float base_lane = (lane < 24) ? MixBases[lane] : 0.0f;

        for (int ml = warp; ml < m_cnt; ml += NWARPS) {
            const int m = m_base + ml;
            float hc_val = 0.0f;
            if (lane < 25) {
                #pragma unroll
                for (int w = 0; w < NWARPS; ++w) {
                    hc_val += smem.red[ml][w][lane];
                }
            }
            const float hc_norm_sq = __shfl_sync(0xffffffffu, hc_val, 24);
            const float hc_rms_scale = rsqrtf(hc_norm_sq * (1.0f / static_cast<float>(4 * H)) + hc_norm_eps);

            const bool is_hc = (lane < 24);
            const bool is_pre = (lane < 4);
            const bool is_pre_or_post = (lane < 8);
            const bool is_comb = is_hc && !is_pre_or_post;

            float mix_val = 0.0f;
            if (is_hc) {
                const float scale_v = is_pre ? s0 : (is_pre_or_post ? s1 : s2);
                const float affine = hc_val * hc_rms_scale * scale_v + base_lane;
                if (is_pre_or_post) {
                    const float sig = 1.0f / (1.0f + __expf(-affine));
                    mix_val = is_pre ? (sig + hc_pre_eps) : (sig * hc_post_scale);
                } else {
                    mix_val = affine;
                }
            }

            float comb_val = is_comb ? mix_val : 0.0f;
            float row_max = comb_val;
            row_max = fmaxf(row_max, __shfl_xor_sync(0xffffffffu, row_max, 1));
            row_max = fmaxf(row_max, __shfl_xor_sync(0xffffffffu, row_max, 2));
            comb_val = __expf(comb_val - row_max);

            auto row_sum4 = [](float v) {
                v += __shfl_xor_sync(0xffffffffu, v, 1);
                v += __shfl_xor_sync(0xffffffffu, v, 2);
                return v;
            };
            auto col_sum4 = [](float v) {
                v += __shfl_xor_sync(0xffffffffu, v, 4);
                v += __shfl_xor_sync(0xffffffffu, v, 24);
                return v;
            };

            float r_sum = row_sum4(comb_val);
            comb_val = comb_val * (1.0f / r_sum) + sinkhorn_eps;
            comb_val *= (1.0f / (col_sum4(comb_val) + sinkhorn_eps));
            #pragma unroll 1
            for (int iter = 1; iter < num_sinkhorn_iters; ++iter) {
                r_sum = row_sum4(comb_val);
                comb_val *= (1.0f / (r_sum + sinkhorn_eps));
                comb_val *= (1.0f / (col_sum4(comb_val) + sinkhorn_eps));
            }

            if (is_pre) {
                NewPrevMix[m * 4 + lane] = mix_val;
            } else if (is_pre_or_post) {
                NewPostMix[m * 4 + (lane - 4)] = mix_val;
            } else if (is_comb) {
                NewComb[m * 16 + (lane - 8)] = comb_val;
            }
        }
        __syncthreads();
        if (tid == 0) {
            asm volatile("st.release.gpu.global.u32 [%0], 0;" :: "l"(&Barrier[m_chunk]) : "memory");
        }
        __threadfence();
    }
}

}  // namespace

void launch_swizzle_f8_128x4_pdl(
    torch::Tensor src,
    torch::Tensor dst,
    int M,
    int K_TILES
) {
    const c10::cuda::OptionalCUDAGuard device_guard(src.device());
    const int m_blocks = (M + 127) / 128;
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3((K_TILES + 7) / 8, m_blocks, 1);
    cfg.blockDim = dim3(256, 1, 1);
    cfg.stream = c10::cuda::getCurrentCUDAStream().stream();
    cudaLaunchAttribute attr[2] = {};
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    attr[1].id = cudaLaunchAttributePriority;
    attr[1].val.priority = -1;
    cfg.attrs = attr;
    cfg.numAttrs = 2;
    cudaError_t err = cudaLaunchKernelEx(
        &cfg,
        sm103_swizzle_f8_128x4_pdl_kernel,
        src.data_ptr<int32_t>(),
        dst.data_ptr<int32_t>(),
        src.stride(1),
        M,
        K_TILES
    );
    TORCH_CHECK(err == cudaSuccess, "sm103_swizzle_f8_128x4_pdl failed: ", cudaGetErrorString(err));
}

void launch_quantize_bf16_f8_128x4_pdl(
    torch::Tensor x_bf16,
    torch::Tensor y_fp8,
    torch::Tensor y_sf,
    int M,
    int H
) {
    const c10::cuda::OptionalCUDAGuard device_guard(x_bf16.device());
    const int k_tiles = H / 128;
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(M, k_tiles, 1);
    cfg.blockDim = dim3(128, 1, 1);
    cfg.stream = c10::cuda::getCurrentCUDAStream().stream();
    cudaLaunchAttribute attr[2] = {};
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    attr[1].id = cudaLaunchAttributePriority;
    attr[1].val.priority = -1;
    cfg.attrs = attr;
    cfg.numAttrs = 2;
    cudaError_t err = cudaLaunchKernelEx(
        &cfg,
        sm103_quantize_bf16_f8_128x4_pdl_kernel,
        reinterpret_cast<const __nv_bfloat16*>(x_bf16.data_ptr()),
        reinterpret_cast<uint8_t*>(y_fp8.data_ptr()),
        y_sf.data_ptr<int32_t>(),
        x_bf16.stride(0),
        M,
        H,
        k_tiles
    );
    TORCH_CHECK(err == cudaSuccess, "sm103_quantize_bf16_f8_128x4_pdl failed: ", cudaGetErrorString(err));
}

void launch_rmsnorm_f8_128x4_legacy_pdl(
    torch::Tensor x,
    torch::Tensor weight,
    torch::Tensor y_fp8,
    torch::Tensor y_sf,
    c10::optional<torch::Tensor> y_bf16,
    double eps,
    double out_scale,
    bool return_bf16
) {
    TORCH_CHECK(x.is_cuda() && x.dim() == 2 && x.scalar_type() == torch::kBFloat16 && x.stride(1) == 1,
                "sm103_rmsnorm_f8_128x4_pdl requires contiguous-row BF16 2D x");
    const int M = static_cast<int>(x.size(0));
    const int H = static_cast<int>(x.size(1));
    TORCH_CHECK(H > 0 && (H % 128) == 0, "sm103_rmsnorm_f8_128x4_pdl requires H > 0 and H % 128 == 0");
    if (M <= 0) return;

    TORCH_CHECK(weight.is_cuda() && weight.is_contiguous() &&
                weight.scalar_type() == torch::kBFloat16 && weight.numel() == H,
                "sm103_rmsnorm_f8_128x4_pdl weight shape/dtype mismatch");
    TORCH_CHECK(y_fp8.is_cuda() && y_fp8.is_contiguous() &&
                y_fp8.numel() >= static_cast<int64_t>(M) * H,
                "sm103_rmsnorm_f8_128x4_pdl y_fp8 shape mismatch");
    const int64_t min_sf_elems = static_cast<int64_t>((M + 127) / 128) * 128 * (H / 128);
    TORCH_CHECK(y_sf.is_cuda() && y_sf.is_contiguous() &&
                y_sf.scalar_type() == torch::kInt32 && y_sf.numel() >= min_sf_elems,
                "sm103_rmsnorm_f8_128x4_pdl y_sf shape/dtype mismatch");
    if (return_bf16) {
        TORCH_CHECK(y_bf16.has_value() && y_bf16->is_cuda() && y_bf16->is_contiguous() &&
                    y_bf16->scalar_type() == torch::kBFloat16 &&
                    y_bf16->numel() >= static_cast<int64_t>(M) * H,
                    "sm103_rmsnorm_f8_128x4_pdl y_bf16 required when return_bf16=True");
    }

    const c10::cuda::OptionalCUDAGuard device_guard(x.device());
    const bool use_smem = (H <= 16384);
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(M, 1, 1);
    cfg.blockDim = dim3(256, 1, 1);
    cfg.dynamicSmemBytes = use_smem ? static_cast<size_t>(H) * sizeof(__nv_bfloat16) : 0;
    cfg.stream = c10::cuda::getCurrentCUDAStream().stream();
    cudaLaunchAttribute attr[2] = {};
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    attr[1].id = cudaLaunchAttributePriority;
    attr[1].val.priority = -1;
    cfg.attrs = attr;
    cfg.numAttrs = 2;

    cudaError_t err = cudaLaunchKernelEx(
        &cfg,
        sm103_rmsnorm_f8_128x4_pdl_kernel,
        reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(weight.data_ptr()),
        reinterpret_cast<uint8_t*>(y_fp8.data_ptr()),
        y_sf.data_ptr<int32_t>(),
        (return_bf16 && y_bf16.has_value())
            ? reinterpret_cast<__nv_bfloat16*>(y_bf16->data_ptr())
            : nullptr,
        x.stride(0),
        static_cast<float>(eps),
        static_cast<float>(out_scale),
        M,
        H,
        use_smem ? 1 : 0
    );
    TORCH_CHECK(err == cudaSuccess, "sm103_rmsnorm_f8_128x4_pdl failed: ", cudaGetErrorString(err));
}

void launch_rmsnorm_f8_128x4_pdl(
    torch::Tensor x,
    torch::Tensor weight,
    torch::Tensor y_fp8,
    torch::Tensor y_sf,
    c10::optional<torch::Tensor> y_bf16,
    double eps,
    double out_scale,
    bool return_bf16
) {
    TORCH_CHECK(x.is_cuda() && x.dim() == 2 && x.scalar_type() == torch::kBFloat16 && x.stride(1) == 1,
                "sm103_rmsnorm_f8_cluster_pdl requires contiguous-row BF16 2D x");
    const int M = static_cast<int>(x.size(0));
    const int H = static_cast<int>(x.size(1));
    TORCH_CHECK(H > 0 && (H % 128) == 0, "sm103_rmsnorm_f8_cluster_pdl requires H > 0 and H % 128 == 0");
    if (M <= 0) return;

    TORCH_CHECK(weight.is_cuda() && weight.is_contiguous() &&
                weight.scalar_type() == torch::kBFloat16 && weight.numel() == H,
                "sm103_rmsnorm_f8_cluster_pdl weight shape/dtype mismatch");
    TORCH_CHECK(y_fp8.is_cuda() && y_fp8.is_contiguous() &&
                y_fp8.numel() >= static_cast<int64_t>(M) * H,
                "sm103_rmsnorm_f8_cluster_pdl y_fp8 shape mismatch");
    const int64_t min_sf_elems = static_cast<int64_t>((M + 127) / 128) * 128 * (H / 128);
    TORCH_CHECK(y_sf.is_cuda() && y_sf.is_contiguous() &&
                y_sf.scalar_type() == torch::kInt32 && y_sf.numel() >= min_sf_elems,
                "sm103_rmsnorm_f8_cluster_pdl y_sf shape/dtype mismatch");
    if (return_bf16) {
        TORCH_CHECK(y_bf16.has_value() && y_bf16->is_cuda() && y_bf16->is_contiguous() &&
                    y_bf16->scalar_type() == torch::kBFloat16 &&
                    y_bf16->numel() >= static_cast<int64_t>(M) * H,
                    "sm103_rmsnorm_f8_cluster_pdl y_bf16 required when return_bf16=True");
    }

    const c10::cuda::OptionalCUDAGuard device_guard(x.device());
    cudaLaunchConfig_t cfg = {};
    cfg.stream = c10::cuda::getCurrentCUDAStream().stream();
    cudaLaunchAttribute attr[2] = {};
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    attr[1].id = cudaLaunchAttributePriority;
    attr[1].val.priority = -1;
    cfg.attrs = attr;
    cfg.numAttrs = 2;

    const auto* x_ptr = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
    const auto* w_ptr = reinterpret_cast<const __nv_bfloat16*>(weight.data_ptr());
    auto* y_fp8_ptr = reinterpret_cast<uint8_t*>(y_fp8.data_ptr());
    auto* y_sf_ptr = y_sf.data_ptr<int32_t>();
    auto* y_bf16_ptr = (return_bf16 && y_bf16.has_value())
        ? reinterpret_cast<__nv_bfloat16*>(y_bf16->data_ptr()) : nullptr;

    cudaError_t err = cudaSuccess;
    if (H == 5120 && M <= 64) {
        cfg.gridDim = dim3(M * 8, 1, 1);
        cfg.blockDim = dim3(160, 1, 1);
        auto fn = return_bf16 ? sm103_rmsnorm_f8_5120_cluster8_pdl_kernel<true>
                              : sm103_rmsnorm_f8_5120_cluster8_pdl_kernel<false>;
        err = cudaLaunchKernelEx(
            &cfg, fn, x_ptr, w_ptr, y_fp8_ptr, y_sf_ptr, y_bf16_ptr,
            x.stride(0), static_cast<float>(eps), static_cast<float>(out_scale), M);
    } else if (H == 1280) {
        cfg.gridDim = dim3(M, 1, 1);
        cfg.blockDim = dim3(160, 1, 1);
        auto fn = return_bf16 ? sm103_rmsnorm_f8_1cta_vec_pdl_kernel<160, true>
                              : sm103_rmsnorm_f8_1cta_vec_pdl_kernel<160, false>;
        err = cudaLaunchKernelEx(
            &cfg, fn, x_ptr, w_ptr, y_fp8_ptr, y_sf_ptr, y_bf16_ptr,
            x.stride(0), static_cast<float>(eps), static_cast<float>(out_scale), M);
    } else if (H == 1536) {
        cfg.gridDim = dim3(M, 1, 1);
        cfg.blockDim = dim3(192, 1, 1);
        auto fn = return_bf16 ? sm103_rmsnorm_f8_1cta_vec_pdl_kernel<192, true>
                              : sm103_rmsnorm_f8_1cta_vec_pdl_kernel<192, false>;
        err = cudaLaunchKernelEx(
            &cfg, fn, x_ptr, w_ptr, y_fp8_ptr, y_sf_ptr, y_bf16_ptr,
            x.stride(0), static_cast<float>(eps), static_cast<float>(out_scale), M);
    } else {
        const bool use_smem = (H <= 16384);
        cfg.gridDim = dim3(M, 1, 1);
        cfg.blockDim = dim3(256, 1, 1);
        cfg.dynamicSmemBytes = use_smem ? static_cast<size_t>(H) * sizeof(__nv_bfloat16) : 0;
        err = cudaLaunchKernelEx(
            &cfg, sm103_rmsnorm_f8_128x4_pdl_kernel,
            x_ptr, w_ptr, y_fp8_ptr, y_sf_ptr, y_bf16_ptr,
            x.stride(0), static_cast<float>(eps), static_cast<float>(out_scale), M, H,
            use_smem ? 1 : 0);
    }
    TORCH_CHECK(err == cudaSuccess, "sm103_rmsnorm_f8_cluster_pdl failed: ", cudaGetErrorString(err));
}

void launch_mhc_seam_1pass_legacy_pdl(
    torch::Tensor x,
    torch::Tensor res,
    torch::Tensor prev_pre,
    torch::Tensor post_mix,
    torch::Tensor comb,
    torch::Tensor w_norm,
    torch::Tensor y_bf16,
    torch::Tensor y_fp8,
    torch::Tensor y_sf,
    c10::optional<torch::Tensor> y_shared_sf,
    double norm_eps,
    double out_scale,
    [[maybe_unused]] double hc_post_scale,  // already folded into post_mix by mega_mhc
    int mode,
    int shared_sf_block_m
) {
    TORCH_CHECK(x.is_cuda() && x.dim() == 2 && x.is_contiguous() && x.scalar_type() == torch::kBFloat16,
                "sm103_mhc_seam_1pass_pdl requires contiguous BF16 2D x");
    const int M = static_cast<int>(x.size(0));
    TORCH_CHECK(x.size(1) == 5120, "sm103_mhc_seam_1pass_pdl requires hidden_size == 5120");
    TORCH_CHECK(mode == 0 || mode == 1, "sm103_mhc_seam_1pass_pdl requires mode in (0, 1)");
    TORCH_CHECK(shared_sf_block_m >= 0, "sm103_mhc_seam_1pass_pdl requires shared_sf_block_m >= 0");
    if (M <= 0) return;

    int64_t r_sf_stride_m = 0, r_sf_stride_k = 0, s_sf_stride_m = 0, s_sf_stride_k = 0;
    int32_t* shared_ptr = nullptr;
    if (mode != 0) {
        r_sf_stride_m = y_sf.stride(0);
        r_sf_stride_k = y_sf.stride(1);
        if (shared_sf_block_m > 0 && y_shared_sf.has_value()) {
            s_sf_stride_m = y_shared_sf->stride(0);
            s_sf_stride_k = y_shared_sf->stride(1);
            shared_ptr = y_shared_sf->data_ptr<int32_t>();
        }
    }

    const c10::cuda::OptionalCUDAGuard device_guard(x.device());
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(M, 1, 1);
    cfg.blockDim = dim3(256, 1, 1);
    cfg.stream = c10::cuda::getCurrentCUDAStream().stream();
    cudaLaunchAttribute attr[2] = {};
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    attr[1].id = cudaLaunchAttributePriority;
    attr[1].val.priority = -1;
    cfg.attrs = attr;
    cfg.numAttrs = 2;

    cudaError_t err = cudaLaunchKernelEx(
        &cfg,
        sm103_mhc_seam_1pass_pdl_kernel,
        reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(res.data_ptr()),
        prev_pre.data_ptr<float>(),
        post_mix.data_ptr<float>(),
        comb.data_ptr<float>(),
        reinterpret_cast<const __nv_bfloat16*>(w_norm.data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(y_bf16.data_ptr()),
        reinterpret_cast<uint8_t*>(y_fp8.data_ptr()),
        y_sf.data_ptr<int32_t>(),
        shared_ptr,
        r_sf_stride_m,
        r_sf_stride_k,
        s_sf_stride_m,
        s_sf_stride_k,
        static_cast<float>(norm_eps),
        static_cast<float>(out_scale),
        M,
        mode,
        shared_sf_block_m
    );
    TORCH_CHECK(err == cudaSuccess, "sm103_mhc_seam_1pass_legacy_pdl failed: ", cudaGetErrorString(err));
}

void launch_mhc_seam_1pass_pdl(
    torch::Tensor x,
    torch::Tensor res,
    torch::Tensor prev_pre,
    torch::Tensor post_mix,
    torch::Tensor comb,
    torch::Tensor w_norm,
    torch::Tensor y_bf16,
    torch::Tensor y_fp8,
    torch::Tensor y_sf,
    c10::optional<torch::Tensor> y_shared_sf,
    double norm_eps,
    double out_scale,
    [[maybe_unused]] double hc_post_scale,  // already folded into post_mix by mega_mhc
    int mode,
    int shared_sf_block_m,
    uint64_t w6c11_ptr = 0,
    c10::optional<torch::Tensor> combine_topk_idx = c10::nullopt,
    int combine_topk = 0,
    bool combine_has_shared = false
) {
    TORCH_CHECK(x.is_cuda() && x.dim() == 2 && x.is_contiguous() && x.scalar_type() == torch::kBFloat16,
                "sm103_mhc_seam_5120_cluster8_pdl requires contiguous BF16 2D x");
    const int M = static_cast<int>(x.size(0));
    TORCH_CHECK(x.size(1) == 5120, "sm103_mhc_seam_5120_cluster8_pdl requires hidden_size == 5120");
    TORCH_CHECK(mode == 0 || mode == 1, "sm103_mhc_seam_5120_cluster8_pdl requires mode in (0, 1)");
    TORCH_CHECK(shared_sf_block_m >= 0, "sm103_mhc_seam_5120_cluster8_pdl requires shared_sf_block_m >= 0");
    if (M <= 0) return;

    TORCH_CHECK(res.is_cuda() && res.is_contiguous() && res.scalar_type() == torch::kBFloat16 &&
                res.numel() >= static_cast<int64_t>(M) * 4 * 5120,
                "sm103_mhc_seam_5120_cluster8_pdl res shape/dtype mismatch");
    TORCH_CHECK(prev_pre.is_cuda() && prev_pre.is_contiguous() && prev_pre.scalar_type() == torch::kFloat32 &&
                prev_pre.numel() >= static_cast<int64_t>(M) * 4,
                "sm103_mhc_seam_5120_cluster8_pdl prev_pre shape/dtype mismatch");
    TORCH_CHECK(post_mix.is_cuda() && post_mix.is_contiguous() && post_mix.scalar_type() == torch::kFloat32 &&
                post_mix.numel() >= static_cast<int64_t>(M) * 4,
                "sm103_mhc_seam_5120_cluster8_pdl post_mix shape/dtype mismatch");
    TORCH_CHECK(comb.is_cuda() && comb.is_contiguous() && comb.scalar_type() == torch::kFloat32 &&
                comb.numel() >= static_cast<int64_t>(M) * 16,
                "sm103_mhc_seam_5120_cluster8_pdl comb shape/dtype mismatch");
    TORCH_CHECK(w_norm.is_cuda() && w_norm.is_contiguous() && w_norm.scalar_type() == torch::kBFloat16 &&
                w_norm.numel() == 5120,
                "sm103_mhc_seam_5120_cluster8_pdl w_norm shape/dtype mismatch");
    TORCH_CHECK(y_bf16.is_cuda() && y_bf16.is_contiguous() && y_bf16.scalar_type() == torch::kBFloat16 &&
                y_bf16.numel() >= static_cast<int64_t>(M) * 5120,
                "sm103_mhc_seam_5120_cluster8_pdl y_bf16 shape/dtype mismatch");
    TORCH_CHECK(y_fp8.is_cuda() && y_fp8.is_contiguous() &&
                y_fp8.numel() >= static_cast<int64_t>(M) * 5120,
                "sm103_mhc_seam_5120_cluster8_pdl y_fp8 shape mismatch");
    TORCH_CHECK(y_sf.is_cuda() && y_sf.scalar_type() == torch::kInt32,
                "sm103_mhc_seam_5120_cluster8_pdl y_sf must be CUDA int32");

    int64_t r_sf_stride_m = 0;
    int64_t r_sf_stride_k = 0;
    int64_t s_sf_stride_m = 0;
    int64_t s_sf_stride_k = 0;
    int32_t* shared_ptr = nullptr;
    if (mode == 0) {
        const int64_t min_sf_elems = static_cast<int64_t>((M + 127) / 128) * 128 * 40;
        TORCH_CHECK(y_sf.is_contiguous() && y_sf.numel() >= min_sf_elems,
                    "sm103_mhc_seam_5120_cluster8_pdl mode 0 y_sf size mismatch");
    } else {
        TORCH_CHECK(y_sf.dim() == 2 && y_sf.size(0) >= M && y_sf.size(1) == 40,
                    "sm103_mhc_seam_5120_cluster8_pdl mode 1 y_sf must have shape [>=M, 40]");
        r_sf_stride_m = y_sf.stride(0);
        r_sf_stride_k = y_sf.stride(1);
        if (shared_sf_block_m > 0) {
            TORCH_CHECK(y_shared_sf.has_value() && y_shared_sf->is_cuda() &&
                        y_shared_sf->scalar_type() == torch::kInt32 &&
                        y_shared_sf->dim() == 2 && y_shared_sf->size(1) == 40,
                        "sm103_mhc_seam_5120_cluster8_pdl mode 1 y_shared_sf shape/dtype mismatch");
            s_sf_stride_m = y_shared_sf->stride(0);
            s_sf_stride_k = y_shared_sf->stride(1);
            shared_ptr = y_shared_sf->data_ptr<int32_t>();
        }
    }

    const c10::cuda::OptionalCUDAGuard device_guard(x.device());
    cudaLaunchConfig_t cfg = {};
    cfg.stream = c10::cuda::getCurrentCUDAStream().stream();
    cudaLaunchAttribute attr[2] = {};
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    attr[1].id = cudaLaunchAttributePriority;
    attr[1].val.priority = -1;
    cfg.attrs = attr;
    cfg.numAttrs = 2;

    const auto* x_ptr = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
    const auto* res_ptr = reinterpret_cast<const __nv_bfloat16*>(res.data_ptr());
    const auto* prev_ptr = prev_pre.data_ptr<float>();
    const auto* post_ptr = post_mix.data_ptr<float>();
    const auto* comb_ptr = comb.data_ptr<float>();
    const auto* w_ptr = reinterpret_cast<const __nv_bfloat16*>(w_norm.data_ptr());
    auto* yb_ptr = reinterpret_cast<__nv_bfloat16*>(y_bf16.data_ptr());
    auto* yf_ptr = reinterpret_cast<uint8_t*>(y_fp8.data_ptr());
    auto* ysf_ptr = y_sf.data_ptr<int32_t>();

    const W6C11Layout* c11_dev = (w6c11_ptr != 0ull) ? reinterpret_cast<const W6C11Layout*>(w6c11_ptr) : nullptr;
    const int64_t* c_topk_ptr = combine_topk_idx.has_value() ? combine_topk_idx->data_ptr<int64_t>() : nullptr;

    cudaError_t err = cudaSuccess;
    if (M <= 64) {
        cfg.gridDim = dim3(M * 8, 1, 1);
        cfg.blockDim = dim3(160, 1, 1);
        auto fn = (mode == 0) ? sm103_mhc_seam_5120_cluster8_pdl_kernel<0>
                              : sm103_mhc_seam_5120_cluster8_pdl_kernel<1>;
        err = cudaLaunchKernelEx(
            &cfg, fn,
            x_ptr, res_ptr, prev_ptr, post_ptr, comb_ptr, w_ptr,
            yb_ptr, yf_ptr, ysf_ptr, shared_ptr,
            r_sf_stride_m, r_sf_stride_k, s_sf_stride_m, s_sf_stride_k,
            static_cast<float>(norm_eps), static_cast<float>(out_scale),
            M, shared_sf_block_m, c11_dev, c_topk_ptr, combine_topk, combine_has_shared);
    } else {
        cfg.gridDim = dim3(M, 1, 1);
        cfg.blockDim = dim3(256, 1, 1);
        err = cudaLaunchKernelEx(
            &cfg, sm103_mhc_seam_1pass_pdl_kernel,
            x_ptr, res_ptr, prev_ptr, post_ptr, comb_ptr, w_ptr,
            yb_ptr, yf_ptr, ysf_ptr, shared_ptr,
            r_sf_stride_m, r_sf_stride_k, s_sf_stride_m, s_sf_stride_k,
            static_cast<float>(norm_eps), static_cast<float>(out_scale),
            M, mode, shared_sf_block_m);
    }
    TORCH_CHECK(err == cudaSuccess, "sm103_mhc_seam_5120_cluster8_pdl failed: ", cudaGetErrorString(err));
}

void launch_mhc_seam_steered_pdl(
    torch::Tensor x,
    torch::Tensor res,
    torch::Tensor prev_pre,
    torch::Tensor post_mix,
    torch::Tensor comb,
    torch::Tensor w_norm,
    torch::Tensor basis,
    torch::Tensor read_basis,
    c10::optional<torch::Tensor> strength,
    double strength_scalar,
    torch::Tensor token_scale,
    torch::Tensor x_steered,
    torch::Tensor y_bf16,
    torch::Tensor y_fp8,
    torch::Tensor y_sf,
    c10::optional<torch::Tensor> y_shared_sf,
    double norm_eps,
    double out_scale,
    [[maybe_unused]] double hc_post_scale,
    int mode,
    int shared_sf_block_m
) {
    TORCH_CHECK(x.is_cuda() && x.dim() == 2 && x.is_contiguous() && x.scalar_type() == torch::kBFloat16,
                "sm103_mhc_seam_steered_pdl requires contiguous BF16 2D x");
    const int M = static_cast<int>(x.size(0));
    TORCH_CHECK(x.size(1) == 5120, "sm103_mhc_seam_steered_pdl requires hidden_size == 5120");
    TORCH_CHECK(mode == 0 || mode == 1, "sm103_mhc_seam_steered_pdl requires mode in (0, 1)");
    TORCH_CHECK(shared_sf_block_m >= 0, "sm103_mhc_seam_steered_pdl requires shared_sf_block_m >= 0");
    if (M <= 0) return;

    const auto x_dev = x.device();
    TORCH_CHECK(basis.is_cuda() && basis.device() == x_dev && basis.dim() == 2 && basis.is_contiguous() &&
                basis.scalar_type() == torch::kFloat32 &&
                basis.size(0) >= 1 && basis.size(0) <= 3 && basis.size(1) == 5120,
                "sm103_mhc_seam_steered_pdl basis must be contiguous FP32 [1..3, 5120] on x.device()");
    const int rank = static_cast<int>(basis.size(0));
    TORCH_CHECK(read_basis.is_cuda() && read_basis.device() == x_dev && read_basis.dim() == 2 &&
                read_basis.is_contiguous() && read_basis.scalar_type() == torch::kFloat32 &&
                read_basis.size(0) == rank && read_basis.size(1) == 5120,
                "sm103_mhc_seam_steered_pdl read_basis shape/dtype/device mismatch");
    TORCH_CHECK(token_scale.is_cuda() && token_scale.device() == x_dev && token_scale.dim() == 2 &&
                token_scale.scalar_type() == torch::kFloat32 &&
                token_scale.size(0) >= M && token_scale.size(1) == 1,
                "sm103_mhc_seam_steered_pdl token_scale must be FP32 [>=M, 1] on x.device()");
    const float* strength_ptr = nullptr;
    int64_t strength_stride = 0;
    if (strength.has_value()) {
        const auto& st = *strength;
        TORCH_CHECK(st.is_cuda() && st.device() == x_dev && st.dim() == 1 && st.is_contiguous() &&
                    st.scalar_type() == torch::kFloat32 &&
                    (st.size(0) == 1 || st.size(0) == rank),
                    "sm103_mhc_seam_steered_pdl strength must be contiguous FP32 [1] or [RANK] on x.device()");
        strength_ptr = st.data_ptr<float>();
        strength_stride = st.size(0) > 1 ? st.stride(0) : 0;
    }

    TORCH_CHECK(res.is_cuda() && res.device() == x_dev && res.is_contiguous() &&
                res.scalar_type() == torch::kBFloat16 &&
                res.numel() >= static_cast<int64_t>(M) * 4 * 5120,
                "sm103_mhc_seam_steered_pdl res shape/dtype/device mismatch");
    TORCH_CHECK(prev_pre.is_cuda() && prev_pre.device() == x_dev && prev_pre.is_contiguous() &&
                prev_pre.scalar_type() == torch::kFloat32 &&
                prev_pre.numel() >= static_cast<int64_t>(M) * 4,
                "sm103_mhc_seam_steered_pdl prev_pre shape/dtype/device mismatch");
    TORCH_CHECK(post_mix.is_cuda() && post_mix.device() == x_dev && post_mix.is_contiguous() &&
                post_mix.scalar_type() == torch::kFloat32 &&
                post_mix.numel() >= static_cast<int64_t>(M) * 4,
                "sm103_mhc_seam_steered_pdl post_mix shape/dtype/device mismatch");
    TORCH_CHECK(comb.is_cuda() && comb.device() == x_dev && comb.is_contiguous() &&
                comb.scalar_type() == torch::kFloat32 &&
                comb.numel() >= static_cast<int64_t>(M) * 16,
                "sm103_mhc_seam_steered_pdl comb shape/dtype/device mismatch");
    TORCH_CHECK(w_norm.is_cuda() && w_norm.device() == x_dev && w_norm.is_contiguous() &&
                w_norm.scalar_type() == torch::kBFloat16 && w_norm.numel() == 5120,
                "sm103_mhc_seam_steered_pdl w_norm shape/dtype/device mismatch");
    TORCH_CHECK(x_steered.is_cuda() && x_steered.device() == x_dev && x_steered.is_contiguous() &&
                x_steered.scalar_type() == torch::kBFloat16 &&
                x_steered.numel() >= static_cast<int64_t>(M) * 5120,
                "sm103_mhc_seam_steered_pdl x_steered shape/dtype/device mismatch");
    TORCH_CHECK(y_bf16.is_cuda() && y_bf16.device() == x_dev && y_bf16.is_contiguous() &&
                y_bf16.scalar_type() == torch::kBFloat16 &&
                y_bf16.numel() >= static_cast<int64_t>(M) * 5120,
                "sm103_mhc_seam_steered_pdl y_bf16 shape/dtype/device mismatch");
    TORCH_CHECK(y_fp8.is_cuda() && y_fp8.device() == x_dev && y_fp8.is_contiguous() &&
                y_fp8.numel() >= static_cast<int64_t>(M) * 5120,
                "sm103_mhc_seam_steered_pdl y_fp8 shape/device mismatch");
    TORCH_CHECK(y_sf.is_cuda() && y_sf.device() == x_dev && y_sf.scalar_type() == torch::kInt32,
                "sm103_mhc_seam_steered_pdl y_sf must be CUDA int32 on x.device()");

    int64_t r_sf_stride_m = 0;
    int64_t r_sf_stride_k = 0;
    int64_t s_sf_stride_m = 0;
    int64_t s_sf_stride_k = 0;
    int32_t* shared_ptr = nullptr;
    if (mode == 0) {
        const int64_t min_sf_elems = static_cast<int64_t>((M + 127) / 128) * 128 * 40;
        TORCH_CHECK(y_sf.is_contiguous() && y_sf.numel() >= min_sf_elems,
                    "sm103_mhc_seam_steered_pdl mode 0 y_sf size mismatch");
    } else {
        TORCH_CHECK(y_sf.dim() == 2 && y_sf.size(0) >= M && y_sf.size(1) == 40,
                    "sm103_mhc_seam_steered_pdl mode 1 y_sf must have shape [>=M, 40]");
        r_sf_stride_m = y_sf.stride(0);
        r_sf_stride_k = y_sf.stride(1);
        if (shared_sf_block_m > 0) {
            const int64_t blocks = (static_cast<int64_t>(M) + shared_sf_block_m - 1) / shared_sf_block_m;
            const int64_t aligned_block_m = ((static_cast<int64_t>(shared_sf_block_m) + 127) / 128) * 128;
            const int64_t min_shared_rows = blocks * aligned_block_m;
            TORCH_CHECK(y_shared_sf.has_value() && y_shared_sf->is_cuda() &&
                        y_shared_sf->device() == x_dev &&
                        y_shared_sf->scalar_type() == torch::kInt32 &&
                        y_shared_sf->dim() == 2 && y_shared_sf->size(0) >= min_shared_rows &&
                        y_shared_sf->size(1) == 40,
                        "sm103_mhc_seam_steered_pdl mode 1 y_shared_sf shape/dtype/device mismatch");
            s_sf_stride_m = y_shared_sf->stride(0);
            s_sf_stride_k = y_shared_sf->stride(1);
            shared_ptr = y_shared_sf->data_ptr<int32_t>();
        }
    }

    const c10::cuda::OptionalCUDAGuard device_guard(x.device());
    cudaLaunchConfig_t cfg = {};
    cfg.stream = c10::cuda::getCurrentCUDAStream().stream();
    cudaLaunchAttribute attr[2] = {};
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    attr[1].id = cudaLaunchAttributePriority;
    attr[1].val.priority = -1;
    cfg.attrs = attr;
    cfg.numAttrs = 2;

    const auto* x_ptr = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
    const auto* res_ptr = reinterpret_cast<const __nv_bfloat16*>(res.data_ptr());
    const auto* prev_ptr = prev_pre.data_ptr<float>();
    const auto* post_ptr = post_mix.data_ptr<float>();
    const auto* comb_ptr = comb.data_ptr<float>();
    const auto* w_ptr = reinterpret_cast<const __nv_bfloat16*>(w_norm.data_ptr());
    const auto* basis_ptr = basis.data_ptr<float>();
    const auto* read_basis_ptr = read_basis.data_ptr<float>();
    const auto* scale_ptr = token_scale.data_ptr<float>();
    auto* xs_ptr = reinterpret_cast<__nv_bfloat16*>(x_steered.data_ptr());
    auto* yb_ptr = reinterpret_cast<__nv_bfloat16*>(y_bf16.data_ptr());
    auto* yf_ptr = reinterpret_cast<uint8_t*>(y_fp8.data_ptr());
    auto* ysf_ptr = y_sf.data_ptr<int32_t>();
    const int64_t scale_row_stride = token_scale.stride(0);

    cudaError_t err = cudaSuccess;
    if (M <= 64) {
        cfg.gridDim = dim3(M * 8, 1, 1);
        cfg.blockDim = dim3(160, 1, 1);
        auto launch_cluster = [&](auto fn) {
            return cudaLaunchKernelEx(
                &cfg, fn,
                x_ptr, res_ptr, prev_ptr, post_ptr, comb_ptr, w_ptr,
                basis_ptr, read_basis_ptr, strength_ptr, scale_ptr,
                xs_ptr, yb_ptr, yf_ptr, ysf_ptr, shared_ptr,
                r_sf_stride_m, r_sf_stride_k, s_sf_stride_m, s_sf_stride_k,
                scale_row_stride, strength_stride, static_cast<float>(strength_scalar),
                static_cast<float>(norm_eps), static_cast<float>(out_scale),
                M, shared_sf_block_m);
        };
        if (mode == 0) {
            if (rank == 1) {
                err = launch_cluster(sm103_mhc_seam_steered_5120_cluster8_pdl_kernel<0, 1>);
            } else if (rank == 2) {
                err = launch_cluster(sm103_mhc_seam_steered_5120_cluster8_pdl_kernel<0, 2>);
            } else {
                err = launch_cluster(sm103_mhc_seam_steered_5120_cluster8_pdl_kernel<0, 3>);
            }
        } else {
            if (rank == 1) {
                err = launch_cluster(sm103_mhc_seam_steered_5120_cluster8_pdl_kernel<1, 1>);
            } else if (rank == 2) {
                err = launch_cluster(sm103_mhc_seam_steered_5120_cluster8_pdl_kernel<1, 2>);
            } else {
                err = launch_cluster(sm103_mhc_seam_steered_5120_cluster8_pdl_kernel<1, 3>);
            }
        }
    } else {
        cfg.gridDim = dim3(M, 1, 1);
        cfg.blockDim = dim3(256, 1, 1);
        auto launch_1pass = [&](auto fn) {
            return cudaLaunchKernelEx(
                &cfg, fn,
                x_ptr, res_ptr, prev_ptr, post_ptr, comb_ptr, w_ptr,
                basis_ptr, read_basis_ptr, strength_ptr, scale_ptr,
                xs_ptr, yb_ptr, yf_ptr, ysf_ptr, shared_ptr,
                r_sf_stride_m, r_sf_stride_k, s_sf_stride_m, s_sf_stride_k,
                scale_row_stride, strength_stride, static_cast<float>(strength_scalar),
                static_cast<float>(norm_eps), static_cast<float>(out_scale),
                M, mode, shared_sf_block_m);
        };
        if (rank == 1) {
            err = launch_1pass(sm103_mhc_seam_steered_1pass_pdl_kernel<1>);
        } else if (rank == 2) {
            err = launch_1pass(sm103_mhc_seam_steered_1pass_pdl_kernel<2>);
        } else {
            err = launch_1pass(sm103_mhc_seam_steered_1pass_pdl_kernel<3>);
        }
    }
    TORCH_CHECK(err == cudaSuccess, "sm103_mhc_seam_steered_pdl failed: ", cudaGetErrorString(err));
}

void launch_mhc_aux_5120_pdl(
    torch::Tensor x,
    torch::Tensor res,
    torch::Tensor post_mix,
    torch::Tensor comb,
    torch::Tensor fn,
    torch::Tensor mix_scales,
    torch::Tensor mix_bases,
    torch::Tensor new_res,
    torch::Tensor new_prev_mix,
    torch::Tensor new_post_mix,
    torch::Tensor new_comb,
    torch::Tensor workspace,
    torch::Tensor barrier,
    double hc_norm_eps,
    double hc_pre_eps,
    double hc_post_scale,
    double sinkhorn_eps,
    int num_sinkhorn_iters,
    bool tf32_fn,
    int k_splits = 16,
    uint64_t w6c11_ptr = 0,
    c10::optional<torch::Tensor> combine_topk_idx = c10::nullopt,
    int combine_topk = 0,
    bool combine_has_shared = false
) {
    TORCH_CHECK(k_splits == 20 || k_splits == 16 || k_splits == 40,
                "sm103_mhc_aux_5120_pdl k_splits must be 20, 16, or 40");
    TORCH_CHECK(x.is_cuda() && x.dim() == 2 && x.is_contiguous() && x.scalar_type() == torch::kBFloat16,
                "sm103_mhc_aux_5120_pdl requires contiguous BF16 2D x");
    const int M = static_cast<int>(x.size(0));
    TORCH_CHECK(x.size(1) == 5120 && M >= 1 && M <= 64,
                "sm103_mhc_aux_5120_pdl requires H == 5120 and 1 <= M <= 64");
    TORCH_CHECK(res.is_cuda() && res.is_contiguous() && res.scalar_type() == torch::kBFloat16 &&
                res.numel() >= static_cast<int64_t>(M) * 4 * 5120,
                "sm103_mhc_aux_5120_pdl res shape/dtype mismatch");
    TORCH_CHECK(post_mix.is_cuda() && post_mix.is_contiguous() && post_mix.scalar_type() == torch::kFloat32 &&
                post_mix.numel() >= static_cast<int64_t>(M) * 4,
                "sm103_mhc_aux_5120_pdl post_mix mismatch");
    TORCH_CHECK(comb.is_cuda() && comb.is_contiguous() && comb.scalar_type() == torch::kFloat32 &&
                comb.numel() >= static_cast<int64_t>(M) * 16,
                "sm103_mhc_aux_5120_pdl comb mismatch");
    TORCH_CHECK(fn.is_cuda() && fn.is_contiguous() && fn.scalar_type() == torch::kFloat32 &&
                fn.numel() == 24 * 4 * 5120,
                "sm103_mhc_aux_5120_pdl fn shape/dtype mismatch");
    TORCH_CHECK(mix_scales.is_cuda() && mix_scales.is_contiguous() && mix_scales.numel() == 3 &&
                mix_bases.is_cuda() && mix_bases.is_contiguous() && mix_bases.numel() == 24,
                "sm103_mhc_aux_5120_pdl mix_scales/mix_bases mismatch");
    TORCH_CHECK(new_res.is_cuda() && new_res.is_contiguous() && new_res.scalar_type() == torch::kBFloat16 &&
                new_res.numel() >= static_cast<int64_t>(M) * 4 * 5120,
                "sm103_mhc_aux_5120_pdl new_res mismatch");
    TORCH_CHECK(workspace.is_cuda() && workspace.is_contiguous() && workspace.scalar_type() == torch::kFloat32 &&
                workspace.numel() >= static_cast<int64_t>(k_splits) * M * 25,
                "sm103_mhc_aux_5120_pdl workspace too small");
    const int m_tile = (k_splits == 40) ? 4 : ((k_splits == 16 && M <= 4) ? 4 : 8);
    const int m_chunks = (M + m_tile - 1) / m_tile;
    TORCH_CHECK(barrier.is_cuda() && barrier.is_contiguous() && barrier.numel() >= m_chunks &&
                (barrier.scalar_type() == torch::kInt32 || barrier.scalar_type() == torch::kUInt32),
                "sm103_mhc_aux_5120_pdl barrier too small");

    const c10::cuda::OptionalCUDAGuard device_guard(x.device());
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();

    const auto* x_ptr = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
    const auto* res_ptr = reinterpret_cast<const __nv_bfloat16*>(res.data_ptr());
    const auto* post_ptr = post_mix.data_ptr<float>();
    const auto* comb_ptr = comb.data_ptr<float>();
    const auto* fn_ptr = fn.data_ptr<float>();
    const auto* sc_ptr = mix_scales.data_ptr<float>();
    const auto* bs_ptr = mix_bases.data_ptr<float>();
    auto* nres_ptr = reinterpret_cast<__nv_bfloat16*>(new_res.data_ptr());
    auto* nprev_ptr = new_prev_mix.data_ptr<float>();
    auto* npost_ptr = new_post_mix.data_ptr<float>();
    auto* ncomb_ptr = new_comb.data_ptr<float>();
    auto* ws_ptr = workspace.data_ptr<float>();
    auto* bar_ptr = reinterpret_cast<uint32_t*>(barrier.data_ptr());
    const W6C11Layout* c11_dev = (w6c11_ptr != 0ull) ? reinterpret_cast<const W6C11Layout*>(w6c11_ptr) : nullptr;
    const int64_t* c_topk_ptr = combine_topk_idx.has_value() ? combine_topk_idx->data_ptr<int64_t>() : nullptr;

    if (k_splits == 20) {
        dim3 grid(20, 1, m_chunks);
        dim3 block(256, 1, 1);
        auto kfn = tf32_fn ? sm103_mhc_aux_5120_fast_pdl_kernel<20, 8, true>
                           : sm103_mhc_aux_5120_fast_pdl_kernel<20, 8, false>;
        kfn<<<grid, block, 0, stream>>>(
            x_ptr, res_ptr, post_ptr, comb_ptr, fn_ptr, sc_ptr, bs_ptr,
            nres_ptr, nprev_ptr, npost_ptr, ncomb_ptr, ws_ptr, bar_ptr, M,
            static_cast<float>(hc_norm_eps), static_cast<float>(hc_pre_eps),
            static_cast<float>(hc_post_scale), static_cast<float>(sinkhorn_eps), num_sinkhorn_iters,
            c11_dev, c_topk_ptr, combine_topk, combine_has_shared);
    } else if (k_splits == 16 && M <= 8) {
        dim3 grid(16, 3, m_chunks);
        dim3 block(256, 1, 1);
        auto kfn = (m_tile == 4) ? sm103_mhc_aux_5120_o3_pdl_kernel<16, 3, 256, 4>
                                 : sm103_mhc_aux_5120_o3_pdl_kernel<16, 3, 256, 8>;
        kfn<<<grid, block, 0, stream>>>(
            x_ptr, res_ptr, post_ptr, comb_ptr, fn_ptr, sc_ptr, bs_ptr,
            nres_ptr, nprev_ptr, npost_ptr, ncomb_ptr, ws_ptr, bar_ptr, M,
            static_cast<float>(hc_norm_eps), static_cast<float>(hc_pre_eps),
            static_cast<float>(hc_post_scale), static_cast<float>(sinkhorn_eps), num_sinkhorn_iters,
            c11_dev, c_topk_ptr, combine_topk, combine_has_shared);
    } else if (k_splits == 16) {
        dim3 grid(20, 1, m_chunks);
        dim3 block(256, 1, 1);
        auto kfn = tf32_fn ? sm103_mhc_aux_5120_fast_pdl_kernel<20, 8, true>
                           : sm103_mhc_aux_5120_fast_pdl_kernel<20, 8, false>;
        kfn<<<grid, block, 0, stream>>>(
            x_ptr, res_ptr, post_ptr, comb_ptr, fn_ptr, sc_ptr, bs_ptr,
            nres_ptr, nprev_ptr, npost_ptr, ncomb_ptr, ws_ptr, bar_ptr, M,
            static_cast<float>(hc_norm_eps), static_cast<float>(hc_pre_eps),
            static_cast<float>(hc_post_scale), static_cast<float>(sinkhorn_eps), num_sinkhorn_iters,
            c11_dev, c_topk_ptr, combine_topk, combine_has_shared);
    } else {
        dim3 grid(40, 4, m_chunks);
        dim3 block(192, 1, 1);
        if (tf32_fn) {
            sm103_mhc_aux_5120_pdl_kernel<40, 4, 4, true><<<grid, block, 0, stream>>>(
                x_ptr, res_ptr, post_ptr, comb_ptr, fn_ptr, sc_ptr, bs_ptr,
                nres_ptr, nprev_ptr, npost_ptr, ncomb_ptr, ws_ptr, bar_ptr, M,
                static_cast<float>(hc_norm_eps), static_cast<float>(hc_pre_eps),
                static_cast<float>(hc_post_scale), static_cast<float>(sinkhorn_eps), num_sinkhorn_iters);
        } else {
            sm103_mhc_aux_5120_pdl_kernel<40, 4, 4, false><<<grid, block, 0, stream>>>(
                x_ptr, res_ptr, post_ptr, comb_ptr, fn_ptr, sc_ptr, bs_ptr,
                nres_ptr, nprev_ptr, npost_ptr, ncomb_ptr, ws_ptr, bar_ptr, M,
                static_cast<float>(hc_norm_eps), static_cast<float>(hc_pre_eps),
                static_cast<float>(hc_post_scale), static_cast<float>(sinkhorn_eps), num_sinkhorn_iters);
        }
    }
    cudaError_t err = cudaGetLastError();
    TORCH_CHECK(err == cudaSuccess, "sm103_mhc_aux_5120_pdl failed: ", cudaGetErrorString(err));
}

void launch_pack_engram_f8_pdl(
    torch::Tensor v0,
    c10::optional<torch::Tensor> v1,
    torch::Tensor s0,
    c10::optional<torch::Tensor> s1,
    torch::Tensor valid,
    torch::Tensor v_out,
    torch::Tensor sf_out,
    int aligned_m,
    bool swizzle_128x4
) {
    const c10::cuda::OptionalCUDAGuard device_guard(v0.device());
    const int M = static_cast<int>(v0.size(0));
    const int k0 = static_cast<int>(v0.size(1));
    const int k1 = v1.has_value() ? static_cast<int>(v1->size(1)) : 0;
    const int total_vecs = M * ((k0 + k1) >> 4);
    const int blocks = std::min(144, std::max(4, (total_vecs + 255) / 256));

    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(blocks, 1, 1);
    cfg.blockDim = dim3(256, 1, 1);
    cfg.stream = c10::cuda::getCurrentCUDAStream().stream();
    cudaLaunchAttribute attr[2] = {};
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    attr[1].id = cudaLaunchAttributePriority;
    attr[1].val.priority = -1;
    cfg.attrs = attr;
    cfg.numAttrs = 2;

    cudaError_t err = cudaLaunchKernelEx(
        &cfg,
        sm103_pack_engram_f8_pdl_kernel,
        reinterpret_cast<const uint8_t*>(v0.data_ptr()),
        v1.has_value() ? reinterpret_cast<const uint8_t*>(v1->data_ptr()) : nullptr,
        reinterpret_cast<const int32_t*>(s0.data_ptr()),
        s1.has_value() ? reinterpret_cast<const int32_t*>(s1->data_ptr()) : nullptr,
        valid.data_ptr<bool>(),
        reinterpret_cast<uint8_t*>(v_out.data_ptr()),
        sf_out.data_ptr<int32_t>(),
        M,
        k0,
        k1,
        aligned_m,
        swizzle_128x4 ? 1 : 0
    );
    TORCH_CHECK(err == cudaSuccess, "sm103_pack_engram_f8_pdl failed: ", cudaGetErrorString(err));
}

void launch_engram_mhc_post_gate_seam_pdl(
    torch::Tensor x,
    torch::Tensor res,
    c10::optional<torch::Tensor> prev_pre,
    torch::Tensor post_mix,
    torch::Tensor comb,
    torch::Tensor kv,
    torch::Tensor weight_fused,
    c10::optional<torch::Tensor> image_mask,
    c10::optional<torch::Tensor> w_norm,
    torch::Tensor gated_res,
    c10::optional<torch::Tensor> y_bf16,
    c10::optional<torch::Tensor> y_fp8,
    c10::optional<torch::Tensor> y_sf,
    double eng_eps,
    double clamp_val,
    double norm_eps,
    double out_scale,
    bool seam_mode
) {
    const c10::cuda::OptionalCUDAGuard device_guard(x.device());
    const int M = static_cast<int>(x.size(0));
    TORCH_CHECK(x.size(1) == 5120, "engram_mhc_post_gate_seam requires hidden_size == 5120");
    if (M <= 0) return;

    cudaLaunchConfig_t cfg = {};
    cfg.stream = c10::cuda::getCurrentCUDAStream().stream();
    cudaLaunchAttribute attr[2] = {};
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    attr[1].id = cudaLaunchAttributePriority;
    attr[1].val.priority = -1;
    cfg.attrs = attr;
    cfg.numAttrs = 2;

    cudaError_t err = cudaSuccess;
    if (M <= 64) {
        cfg.gridDim = dim3(M * 8, 1, 1);
        cfg.blockDim = dim3(160, 1, 1);
        err = cudaLaunchKernelEx(
            &cfg,
            sm103_engram_mhc_post_gate_seam_5120_cluster8_pdl_kernel,
            reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
            reinterpret_cast<const __nv_bfloat16*>(res.data_ptr()),
            prev_pre.has_value() ? prev_pre->data_ptr<float>() : nullptr,
            post_mix.data_ptr<float>(),
            comb.data_ptr<float>(),
            reinterpret_cast<const __nv_bfloat16*>(kv.data_ptr()),
            weight_fused.data_ptr<float>(),
            image_mask.has_value() ? image_mask->data_ptr<bool>() : nullptr,
            w_norm.has_value() ? reinterpret_cast<const __nv_bfloat16*>(w_norm->data_ptr()) : nullptr,
            reinterpret_cast<__nv_bfloat16*>(gated_res.data_ptr()),
            y_bf16.has_value() ? reinterpret_cast<__nv_bfloat16*>(y_bf16->data_ptr()) : nullptr,
            y_fp8.has_value() ? reinterpret_cast<uint8_t*>(y_fp8->data_ptr()) : nullptr,
            y_sf.has_value() ? y_sf->data_ptr<int32_t>() : nullptr,
            static_cast<float>(eng_eps),
            static_cast<float>(clamp_val),
            static_cast<float>(norm_eps),
            static_cast<float>(out_scale),
            M,
            seam_mode ? 1 : 0
        );
    } else {
        cfg.gridDim = dim3(M, 1, 1);
        cfg.blockDim = dim3(256, 1, 1);
        err = cudaLaunchKernelEx(
            &cfg,
            sm103_engram_mhc_post_gate_seam_5120_pdl_kernel,
            reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
            reinterpret_cast<const __nv_bfloat16*>(res.data_ptr()),
            prev_pre.has_value() ? prev_pre->data_ptr<float>() : nullptr,
            post_mix.data_ptr<float>(),
            comb.data_ptr<float>(),
            reinterpret_cast<const __nv_bfloat16*>(kv.data_ptr()),
            weight_fused.data_ptr<float>(),
            image_mask.has_value() ? image_mask->data_ptr<bool>() : nullptr,
            w_norm.has_value() ? reinterpret_cast<const __nv_bfloat16*>(w_norm->data_ptr()) : nullptr,
            reinterpret_cast<__nv_bfloat16*>(gated_res.data_ptr()),
            y_bf16.has_value() ? reinterpret_cast<__nv_bfloat16*>(y_bf16->data_ptr()) : nullptr,
            y_fp8.has_value() ? reinterpret_cast<uint8_t*>(y_fp8->data_ptr()) : nullptr,
            y_sf.has_value() ? y_sf->data_ptr<int32_t>() : nullptr,
            static_cast<float>(eng_eps),
            static_cast<float>(clamp_val),
            static_cast<float>(norm_eps),
            static_cast<float>(out_scale),
            M,
            seam_mode ? 1 : 0
        );
    }
    TORCH_CHECK(err == cudaSuccess, "sm103_engram_mhc_post_gate_seam_pdl failed: ", cudaGetErrorString(err));
}

void launch_publish_engram_split4(
    torch::Tensor hashes,
    torch::Tensor req0,
    torch::Tensor req1,
    torch::Tensor req2,
    torch::Tensor req3,
    torch::Tensor mb0,
    torch::Tensor mb1,
    torch::Tensor mb2,
    torch::Tensor mb3,
    torch::Tensor valid0,
    torch::Tensor valid1,
    torch::Tensor sequence,
    int64_t row_start_l0_p1,
    int64_t row_start_l1_p1
) {
    const c10::cuda::OptionalCUDAGuard device_guard(hashes.device());
    const int tokens = static_cast<int>(hashes.size(1));
    if (tokens <= 0) return;
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();

    sm103_stage_engram_split4_kernel<<<dim3((tokens + 7) / 8, 2, 1), dim3(256, 1, 1), 0, stream>>>(
        hashes.data_ptr<int32_t>(),
        req0.data_ptr<int64_t>(),
        req1.data_ptr<int64_t>(),
        req2.data_ptr<int64_t>(),
        req3.data_ptr<int64_t>(),
        mb0.data_ptr<int64_t>(),
        mb1.data_ptr<int64_t>(),
        mb2.data_ptr<int64_t>(),
        mb3.data_ptr<int64_t>(),
        valid0.data_ptr<bool>(),
        valid1.data_ptr<bool>(),
        tokens,
        row_start_l0_p1,
        row_start_l1_p1
    );
    sm103_publish_4_mailboxes_kernel<<<dim3(1, 1, 1), dim3(32, 1, 1), 0, stream>>>(
        reinterpret_cast<uint64_t*>(mb0.data_ptr<int64_t>()),
        reinterpret_cast<uint64_t*>(mb1.data_ptr<int64_t>()),
        reinterpret_cast<uint64_t*>(mb2.data_ptr<int64_t>()),
        reinterpret_cast<uint64_t*>(mb3.data_ptr<int64_t>()),
        mb0.numel() - 1,
        mb1.numel() - 1,
        mb2.numel() - 1,
        mb3.numel() - 1,
        sequence.data_ptr<int64_t>()
    );
    cudaError_t err = cudaGetLastError();
    TORCH_CHECK(err == cudaSuccess, "sm103_publish_engram_split4 failed: ", cudaGetErrorString(err));
}

void launch_stage_cold_experts_compact_pdl(
    torch::Tensor src0,
    torch::Tensor src1,
    torch::Tensor src2,
    torch::Tensor src3,
    torch::Tensor dst0,
    torch::Tensor dst1,
    torch::Tensor dst2,
    torch::Tensor dst3,
    torch::Tensor live_slot_map,
    torch::Tensor staged_mask,
    torch::Tensor compact_ids,
    torch::Tensor decision,
    int rows,
    int max_cold_rows,
    int min_cold
) {
    TORCH_CHECK(rows > 0 && rows <= 1024, "sm103 compact cold staging requires 0 < rows <= 1024");
    const c10::cuda::OptionalCUDAGuard device_guard(live_slot_map.device());
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();

    cudaLaunchAttribute attr[2] = {};
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    attr[1].id = cudaLaunchAttributePriority;
    attr[1].val.priority = -1;

    cudaLaunchConfig_t snap_cfg = {};
    snap_cfg.gridDim = dim3(1, 1, 1);
    snap_cfg.blockDim = dim3(1024, 1, 1);
    snap_cfg.stream = stream;
    snap_cfg.attrs = attr;
    snap_cfg.numAttrs = 2;
    cudaError_t err = cudaLaunchKernelEx(
        &snap_cfg,
        sm103_snapshot_cold_compact_pdl_kernel,
        live_slot_map.data_ptr<int32_t>(),
        staged_mask.data_ptr<int32_t>(),
        compact_ids.data_ptr<int32_t>(),
        decision.data_ptr<int32_t>(),
        rows,
        max_cold_rows
    );
    TORCH_CHECK(err == cudaSuccess, "sm103_snapshot_cold_compact_pdl failed: ", cudaGetErrorString(err));

    ColdPlaneArgs planes = {};
    const torch::Tensor srcs[4] = {src0, src1, src2, src3};
    const torch::Tensor dsts[4] = {dst0, dst1, dst2, dst3};
    for (int p = 0; p < 4; ++p) {
        planes.src[p] = reinterpret_cast<const uint32_t*>(srcs[p].data_ptr());
        planes.dst[p] = reinterpret_cast<uint32_t*>(dsts[p].data_ptr());
        planes.words[p] = srcs[p].nbytes() / (4 * static_cast<int64_t>(rows));
    }

    cudaLaunchConfig_t copy_cfg = {};
    copy_cfg.gridDim = dim3(144, 1, 1);
    copy_cfg.blockDim = dim3(256, 1, 1);
    copy_cfg.stream = stream;
    copy_cfg.attrs = attr;
    copy_cfg.numAttrs = 2;
    err = cudaLaunchKernelEx(
        &copy_cfg,
        sm103_copy_cold_4planes_pdl_kernel,
        planes,
        compact_ids.data_ptr<int32_t>(),
        decision.data_ptr<int32_t>(),
        min_cold
    );
    TORCH_CHECK(err == cudaSuccess, "sm103_copy_cold_4planes_pdl failed: ", cudaGetErrorString(err));
}

namespace batched_wv {
void run_batched_wv(
    torch::Tensor x_fp8,
    torch::Tensor x_sf,
    torch::Tensor wv_weight,
    torch::Tensor wv_sf_f8,
    torch::Tensor out,
    c10::optional<torch::Tensor> out_sf,
    int64_t split_k,
    bool quantize_output
);
}  // namespace batched_wv

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("launch_swizzle_f8_128x4_pdl", &launch_swizzle_f8_128x4_pdl,
          py::arg("src"), py::arg("dst"), py::arg("M"), py::arg("K_TILES"));
    m.def("launch_quantize_bf16_f8_128x4_pdl", &launch_quantize_bf16_f8_128x4_pdl,
          py::arg("x_bf16"), py::arg("y_fp8"), py::arg("y_sf"), py::arg("M"), py::arg("H"));
    m.def("launch_rmsnorm_f8_128x4_legacy_pdl", &launch_rmsnorm_f8_128x4_legacy_pdl,
          py::arg("x"), py::arg("weight"), py::arg("y_fp8"), py::arg("y_sf"),
          py::arg("y_bf16") = c10::nullopt, py::arg("eps"), py::arg("out_scale"),
          py::arg("return_bf16") = false);
    m.def("launch_rmsnorm_f8_128x4_pdl", &launch_rmsnorm_f8_128x4_pdl,
          py::arg("x"), py::arg("weight"), py::arg("y_fp8"), py::arg("y_sf"),
          py::arg("y_bf16") = c10::nullopt, py::arg("eps"), py::arg("out_scale"),
          py::arg("return_bf16") = false);
    m.def("launch_rmsnorm_f8_cluster_pdl", &launch_rmsnorm_f8_128x4_pdl,
          py::arg("x"), py::arg("weight"), py::arg("y_fp8"), py::arg("y_sf"),
          py::arg("y_bf16") = c10::nullopt, py::arg("eps"), py::arg("out_scale"),
          py::arg("return_bf16") = false);
    m.def("launch_mhc_seam_1pass_legacy_pdl", &launch_mhc_seam_1pass_legacy_pdl,
          py::arg("x"), py::arg("res"), py::arg("prev_pre"), py::arg("post_mix"), py::arg("comb"),
          py::arg("w_norm"), py::arg("y_bf16"), py::arg("y_fp8"), py::arg("y_sf"),
          py::arg("y_shared_sf") = c10::nullopt, py::arg("norm_eps"), py::arg("out_scale"),
          py::arg("hc_post_scale") = 1.0, py::arg("mode") = 0, py::arg("shared_sf_block_m") = 0);
    m.def("launch_mhc_seam_1pass_pdl", &launch_mhc_seam_1pass_pdl,
          py::arg("x"), py::arg("res"), py::arg("prev_pre"), py::arg("post_mix"), py::arg("comb"),
          py::arg("w_norm"), py::arg("y_bf16"), py::arg("y_fp8"), py::arg("y_sf"),
          py::arg("y_shared_sf") = c10::nullopt, py::arg("norm_eps"), py::arg("out_scale"),
          py::arg("hc_post_scale") = 1.0, py::arg("mode") = 0, py::arg("shared_sf_block_m") = 0,
          py::arg("w6c11_ptr") = 0ULL, py::arg("combine_topk_idx") = c10::nullopt,
          py::arg("combine_topk") = 0, py::arg("combine_has_shared") = false);
    m.def("launch_mhc_seam_5120_cluster8_pdl", &launch_mhc_seam_1pass_pdl,
          py::arg("x"), py::arg("res"), py::arg("prev_pre"), py::arg("post_mix"), py::arg("comb"),
          py::arg("w_norm"), py::arg("y_bf16"), py::arg("y_fp8"), py::arg("y_sf"),
          py::arg("y_shared_sf") = c10::nullopt, py::arg("norm_eps"), py::arg("out_scale"),
          py::arg("hc_post_scale") = 1.0, py::arg("mode") = 0, py::arg("shared_sf_block_m") = 0,
          py::arg("w6c11_ptr") = 0ULL, py::arg("combine_topk_idx") = c10::nullopt,
          py::arg("combine_topk") = 0, py::arg("combine_has_shared") = false);
    m.def("launch_mhc_seam_steered_pdl", &launch_mhc_seam_steered_pdl,
          py::arg("x"), py::arg("res"), py::arg("prev_pre"), py::arg("post_mix"), py::arg("comb"),
          py::arg("w_norm"), py::arg("basis"), py::arg("read_basis"),
          py::arg("strength") = c10::nullopt, py::arg("strength_scalar") = 0.0,
          py::arg("token_scale"), py::arg("x_steered"),
          py::arg("y_bf16"), py::arg("y_fp8"), py::arg("y_sf"),
          py::arg("y_shared_sf") = c10::nullopt, py::arg("norm_eps"), py::arg("out_scale"),
          py::arg("hc_post_scale") = 1.0, py::arg("mode") = 0, py::arg("shared_sf_block_m") = 0);
    m.def("launch_mhc_aux_5120_pdl", &launch_mhc_aux_5120_pdl,
          py::arg("x"), py::arg("res"), py::arg("post_mix"), py::arg("comb"), py::arg("fn"),
          py::arg("mix_scales"), py::arg("mix_bases"), py::arg("new_res"),
          py::arg("new_prev_mix"), py::arg("new_post_mix"), py::arg("new_comb"),
          py::arg("workspace"), py::arg("barrier"), py::arg("hc_norm_eps"),
          py::arg("hc_pre_eps"), py::arg("hc_post_scale"), py::arg("sinkhorn_eps"),
          py::arg("num_sinkhorn_iters"), py::arg("tf32_fn") = true, py::arg("k_splits") = 16,
          py::arg("w6c11_ptr") = 0ULL, py::arg("combine_topk_idx") = c10::nullopt,
          py::arg("combine_topk") = 0, py::arg("combine_has_shared") = false);
    m.def("launch_pack_engram_f8_pdl", &launch_pack_engram_f8_pdl,
          py::arg("v0"), py::arg("v1"), py::arg("s0"), py::arg("s1"), py::arg("valid"),
          py::arg("v_out"), py::arg("sf_out"), py::arg("aligned_m"), py::arg("swizzle_128x4"));
    m.def("launch_engram_mhc_post_gate_seam_pdl", &launch_engram_mhc_post_gate_seam_pdl,
          py::arg("x"), py::arg("res"), py::arg("prev_pre"), py::arg("post_mix"), py::arg("comb"),
          py::arg("kv"), py::arg("weight_fused"), py::arg("image_mask"), py::arg("w_norm"),
          py::arg("gated_res"), py::arg("y_bf16"), py::arg("y_fp8"), py::arg("y_sf"),
          py::arg("eng_eps"), py::arg("clamp_val"), py::arg("norm_eps"), py::arg("out_scale"),
          py::arg("seam_mode"));
    m.def("launch_publish_engram_split4", &launch_publish_engram_split4,
          py::arg("hashes"), py::arg("req0"), py::arg("req1"), py::arg("req2"), py::arg("req3"),
          py::arg("mb0"), py::arg("mb1"), py::arg("mb2"), py::arg("mb3"),
          py::arg("valid0"), py::arg("valid1"), py::arg("sequence"),
          py::arg("row_start_l0_p1"), py::arg("row_start_l1_p1"));
    m.def("launch_stage_cold_experts_compact_pdl", &launch_stage_cold_experts_compact_pdl,
          py::arg("src0"), py::arg("src1"), py::arg("src2"), py::arg("src3"),
          py::arg("dst0"), py::arg("dst1"), py::arg("dst2"), py::arg("dst3"),
          py::arg("live_slot_map"), py::arg("staged_mask"), py::arg("compact_ids"), py::arg("decision"),
          py::arg("rows"), py::arg("max_cold_rows"), py::arg("min_cold"));
    m.def("run_batched_wv", &batched_wv::run_batched_wv,
          py::arg("x_fp8"), py::arg("x_sf"), py::arg("wv_weight"), py::arg("wv_sf_f8"),
          py::arg("out"), py::arg("out_sf") = c10::nullopt,
          py::arg("split_k") = 2, py::arg("quantize_output") = true);
}
