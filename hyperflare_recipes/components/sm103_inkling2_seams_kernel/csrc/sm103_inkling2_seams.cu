// SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
// SPDX-License-Identifier: Apache-2.0

// SM103 Programmatic-Dependent-Launch (PDL) kernels for Inkling-2 dense seams:
// 1. 1-pass ResidualMix + optional Dual/Triple RMSNorm (8-CTA cluster DSMEM for M <= 64,
//    1-CTA zero-spill vectorized path for M > 64 or non-64-aligned hidden sizes).
// 2. CausalConvolution forward (with optional addend0/addend1), fused decode forward_and_commit,
//    single commit, and batched multi-layer commit (up to 192 convolutions in one PDL launch).

#include <torch/extension.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cooperative_groups.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>

namespace cg = cooperative_groups;

namespace flare::sm103_inkling2_seams {
namespace {

constexpr int kMaxResidualSources = 9;
constexpr int kMaxResidualHidden = 4608;
constexpr int kMaxConvWidth = 8;
constexpr int kMaxBatchedPersistentCommits = 192;
constexpr int kMaxBatchedStatelessCommits = 96;

struct IdxPtr {
    const void* ptr;
    bool is_i64;

    __device__ __forceinline__ int64_t load(int64_t idx) const {
        return is_i64
            ? static_cast<const int64_t*>(ptr)[idx]
            : static_cast<int64_t>(static_cast<const int32_t*>(ptr)[idx]);
    }
};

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

__device__ __forceinline__ float warp_max_all_f32(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, offset));
    }
    return v;
}

__device__ __forceinline__ void unpack_u4_bf16_to_f32(uint4 u, float (&out)[8]) {
    const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&u);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 f2 = __bfloat1622float2(b2[i]);
        out[2 * i + 0] = f2.x;
        out[2 * i + 1] = f2.y;
    }
}

__device__ __forceinline__ uint4 pack_f32_to_u4_bf16(const float (&in)[8]) {
    uint4 out;
    __nv_bfloat162* b2 = reinterpret_cast<__nv_bfloat162*>(&out);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        b2[i] = __floats2bfloat162_rn(in[2 * i + 0], in[2 * i + 1]);
    }
    return out;
}

__device__ __forceinline__ void unpack_u2_bf16_to_f32(uint2 u, float (&out)[4]) {
    const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&u);
    float2 f0 = __bfloat1622float2(b2[0]);
    float2 f1 = __bfloat1622float2(b2[1]);
    out[0] = f0.x; out[1] = f0.y;
    out[2] = f1.x; out[3] = f1.y;
}

__device__ __forceinline__ uint2 pack_f32_to_u2_bf16(const float (&in)[4]) {
    uint2 out;
    __nv_bfloat162* b2 = reinterpret_cast<__nv_bfloat162*>(&out);
    b2[0] = __floats2bfloat162_rn(in[0], in[1]);
    b2[1] = __floats2bfloat162_rn(in[2], in[3]);
    return out;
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

// ---------------------------------------------------------------------------
// 1. 1-Pass ResidualMix + Optional Dual/Triple RMSNorm
// ---------------------------------------------------------------------------

struct ResidualSourcePtrs {
    const __nv_bfloat16* ptr[kMaxResidualSources];
    int64_t stride[kMaxResidualSources];
};

struct ResidualStreamPtrs {
    const float* queries;
    const __nv_bfloat16* norms[3];
    void* outputs[3];
};

__device__ __forceinline__ uint8_t float_to_ue8m0_device(float value) {
    if (value == 0.0f) return 0u;
    const uint32_t bits = __float_as_uint(value);
    uint32_t exponent = (bits >> 23) & 0xFFu;
    const uint32_t mantissa = bits & 0x7FFFFFu;
    if ((mantissa > 0u && exponent != 0xFEu) && !(exponent == 0u && mantissa <= 0x400000u)) {
        ++exponent;
    }
    return static_cast<uint8_t>(exponent);
}

__device__ __forceinline__ float ue8m0_inv_scale_f32(uint8_t ue8m0) {
    if (ue8m0 == 0u) return 0.0f;
    if (ue8m0 < 254u) {
        return __uint_as_float(static_cast<uint32_t>(254u - ue8m0) << 23);
    }
    return 1.0f / __uint_as_float(static_cast<uint32_t>(ue8m0) << 23);
}

__device__ __forceinline__ int64_t get_sf_out_offset_128x4_device(int m_idx, int k_idx, int num_col_vecs) {
    const int inner_k = k_idx & 3;
    const int inner_m = (m_idx & 127) >> 5;
    const int outer_m = m_idx & 31;
    const int k_tile = k_idx >> 2;
    const int num_k_tiles = (num_col_vecs + 3) >> 2;
    const int m_tile = m_idx >> 7;
    return (static_cast<int64_t>(m_tile) * num_k_tiles + k_tile) * 512
         + outer_m * 16 + inner_m * 4 + inner_k;
}

__device__ __forceinline__ uint2 pack_f32_to_u2_fp8_e4m3(const float (&in)[8], float inv_scale) {
    uint2 out;
    __nv_fp8x4_e4m3 lo(make_float4(
        in[0] * inv_scale, in[1] * inv_scale, in[2] * inv_scale, in[3] * inv_scale));
    __nv_fp8x4_e4m3 hi(make_float4(
        in[4] * inv_scale, in[5] * inv_scale, in[6] * inv_scale, in[7] * inv_scale));
    out.x = lo.__x;
    out.y = hi.__x;
    return out;
}

// 8-CTA portable cluster DSMEM kernel for M <= 64 and H % 64 == 0 (H <= 4608).
// Each CTA processes H / 8 columns (576 cols = 72 uint4s for H = 4608) in 1 HBM pass.
template <int STREAMS, bool MIX_ONLY, bool STREAM0_MXFP8 = false>
__global__ void __cluster_dims__(1, 8, 1) __launch_bounds__(96, 4)
sm103_residual_mix_cluster8_pdl_kernel(
    ResidualSourcePtrs srcs,
    ResidualStreamPtrs strms,
    const __nv_bfloat16* __restrict__ addend,
    int64_t add_stride,
    int num_sources,
    bool has_addend,
    int hidden,
    float eps,
    uint8_t* __restrict__ aq0 = nullptr,
    uint8_t* __restrict__ asf0 = nullptr
) {
    constexpr int kWarps = 3;
    constexpr int kMaxColsPerCta = kMaxResidualHidden / 8;  // 576
    const int m = static_cast<int>(blockIdx.x);
    const int cta_c = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int u4_per_cta = hidden >> 6;  // H / 64
    const int col = (cta_c * u4_per_cta + tid) * 8;
    const bool active = (tid < u4_per_cta);
    const float inv_h = 1.0f / static_cast<float>(hidden);

    __shared__ __align__(16) float s_vals[kMaxResidualSources * kMaxColsPerCta];
    __shared__ float s_warp[kMaxResidualSources][kWarps][1 + STREAMS];
    __shared__ float s_red_sq[kMaxResidualSources];
    __shared__ float s_red_dot[kMaxResidualSources][STREAMS];
    __shared__ float s_weights[kMaxResidualSources][STREAMS];
    __shared__ float s_mix_sq[STREAMS];
    __shared__ float s_out_rstd[STREAMS];

    pdl_wait();

    float q_reg[STREAMS][8];
    if (active) {
        #pragma unroll
        for (int k = 0; k < STREAMS; ++k) {
            const float* q_ptr = strms.queries + static_cast<int64_t>(k) * hidden + col;
            const float4 q0 = *reinterpret_cast<const float4*>(q_ptr);
            const float4 q1 = *reinterpret_cast<const float4*>(q_ptr + 4);
            q_reg[k][0] = q0.x; q_reg[k][1] = q0.y; q_reg[k][2] = q0.z; q_reg[k][3] = q0.w;
            q_reg[k][4] = q1.x; q_reg[k][5] = q1.y; q_reg[k][6] = q1.z; q_reg[k][7] = q1.w;
        }
    }

    for (int s = 0; s < num_sources; ++s) {
        float ssq = 0.0f;
        float d[STREAMS];
        #pragma unroll
        for (int k = 0; k < STREAMS; ++k) d[k] = 0.0f;

        if (active) {
            const uint4 x_u4 = *reinterpret_cast<const uint4*>(
                srcs.ptr[s] + static_cast<int64_t>(m) * srcs.stride[s] + col);
            float v[8];
            unpack_u4_bf16_to_f32(x_u4, v);
            if (has_addend && s == num_sources - 1) {
                const uint4 a_u4 = *reinterpret_cast<const uint4*>(
                    addend + static_cast<int64_t>(m) * add_stride + col);
                float a[8];
                unpack_u4_bf16_to_f32(a_u4, a);
                #pragma unroll
                for (int i = 0; i < 8; ++i) v[i] += a[i];
            }
            float* dst_s = s_vals + s * kMaxColsPerCta + tid * 8;
            *reinterpret_cast<float4*>(dst_s + 0) = make_float4(v[0], v[1], v[2], v[3]);
            *reinterpret_cast<float4*>(dst_s + 4) = make_float4(v[4], v[5], v[6], v[7]);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                ssq += v[i] * v[i];
                #pragma unroll
                for (int k = 0; k < STREAMS; ++k) {
                    d[k] += v[i] * q_reg[k][i];
                }
            }
        }

        const float w_sq = warp_sum_f32(ssq);
        float w_d[STREAMS];
        #pragma unroll
        for (int k = 0; k < STREAMS; ++k) w_d[k] = warp_sum_f32(d[k]);
        if (lane == 0) {
            s_warp[s][warp][0] = w_sq;
            #pragma unroll
            for (int k = 0; k < STREAMS; ++k) s_warp[s][warp][1 + k] = w_d[k];
        }
    }
    __syncthreads();

    if (tid < num_sources) {
        float c_sq = 0.0f;
        float c_d[STREAMS];
        #pragma unroll
        for (int k = 0; k < STREAMS; ++k) c_d[k] = 0.0f;
        #pragma unroll
        for (int w = 0; w < kWarps; ++w) {
            c_sq += s_warp[tid][w][0];
            #pragma unroll
            for (int k = 0; k < STREAMS; ++k) c_d[k] += s_warp[tid][w][1 + k];
        }
        s_red_sq[tid] = c_sq;
        #pragma unroll
        for (int k = 0; k < STREAMS; ++k) s_red_dot[tid][k] = c_d[k];
    }

    cg::cluster_group cluster = cg::this_cluster();
    cluster.sync();

    if (warp == 0) {
        const bool is_src = (lane < num_sources);
        float inv_s = 0.0f;
        if (is_src) {
            float total_sq = 0.0f;
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                total_sq += cluster.map_shared_rank(s_red_sq, r)[lane];
            }
            inv_s = rsqrtf(total_sq * inv_h + eps);
        }
        #pragma unroll
        for (int k = 0; k < STREAMS; ++k) {
            float score = -INFINITY;
            if (is_src) {
                float total_dot = 0.0f;
                #pragma unroll
                for (int r = 0; r < 8; ++r) {
                    const float* peer_dot = cluster.map_shared_rank(&s_red_dot[0][0], r);
                    total_dot += peer_dot[lane * STREAMS + k];
                }
                score = total_dot * inv_s;
            }
            const float max_sc = warp_max_all_f32(score);
            const float p = is_src ? expf(score - max_sc) : 0.0f;
            const float sum_p = warp_sum_all_f32(p);
            if (is_src) {
                s_weights[lane][k] = (p / sum_p) * inv_s;
            }
        }
    }
    __syncthreads();

    float mix_reg[STREAMS][8];
    #pragma unroll
    for (int k = 0; k < STREAMS; ++k) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) mix_reg[k][i] = 0.0f;
    }

    if (active) {
        for (int s = 0; s < num_sources; ++s) {
            const float* src_s = s_vals + s * kMaxColsPerCta + tid * 8;
            const float4 v0 = *reinterpret_cast<const float4*>(src_s + 0);
            const float4 v1 = *reinterpret_cast<const float4*>(src_s + 4);
            #pragma unroll
            for (int k = 0; k < STREAMS; ++k) {
                const float w = s_weights[s][k];
                mix_reg[k][0] += w * v0.x; mix_reg[k][1] += w * v0.y;
                mix_reg[k][2] += w * v0.z; mix_reg[k][3] += w * v0.w;
                mix_reg[k][4] += w * v1.x; mix_reg[k][5] += w * v1.y;
                mix_reg[k][6] += w * v1.z; mix_reg[k][7] += w * v1.w;
            }
        }
    }

    if constexpr (MIX_ONLY) {
        if (active) {
            #pragma unroll
            for (int k = 0; k < STREAMS; ++k) {
                float* out_k = static_cast<float*>(strms.outputs[k]) + static_cast<int64_t>(m) * hidden + col;
                *reinterpret_cast<float4*>(out_k + 0) = make_float4(
                    mix_reg[k][0], mix_reg[k][1], mix_reg[k][2], mix_reg[k][3]);
                *reinterpret_cast<float4*>(out_k + 4) = make_float4(
                    mix_reg[k][4], mix_reg[k][5], mix_reg[k][6], mix_reg[k][7]);
            }
        }
        cluster.sync();
    } else {
        #pragma unroll
        for (int k = 0; k < STREAMS; ++k) {
            float msq = 0.0f;
            if (active) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) msq += mix_reg[k][i] * mix_reg[k][i];
            }
            const float w_msq = warp_sum_f32(msq);
            if (lane == 0) s_warp[0][warp][k] = w_msq;
        }
        __syncthreads();

        if (tid < STREAMS) {
            float c_msq = 0.0f;
            #pragma unroll
            for (int w = 0; w < kWarps; ++w) c_msq += s_warp[0][w][tid];
            s_mix_sq[tid] = c_msq;
        }
        cluster.sync();

        if (tid < STREAMS) {
            float total_msq = 0.0f;
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                total_msq += cluster.map_shared_rank(s_mix_sq, r)[tid];
            }
            s_out_rstd[tid] = rsqrtf(total_msq * inv_h + eps);
        }
        __syncthreads();

        if constexpr (STREAM0_MXFP8) {
            float out_bf[8];
            float amax = 0.0f;
            if (active) {
                const float rstd0 = s_out_rstd[0];
                const uint4 g0_u4 = *reinterpret_cast<const uint4*>(strms.norms[0] + col);
                float g0[8];
                unpack_u4_bf16_to_f32(g0_u4, g0);
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const float v = __bfloat162float(__float2bfloat16_rn(mix_reg[0][i] * rstd0 * g0[i]));
                    out_bf[i] = v;
                    amax = fmaxf(amax, fabsf(v));
                }
            }
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
            if (active) {
                const uint8_t ue8m0 = float_to_ue8m0_device(amax * (1.0f / 448.0f));
                const float inv_scale = ue8m0_inv_scale_f32(ue8m0);
                *reinterpret_cast<uint2*>(aq0 + static_cast<int64_t>(m) * hidden + col) =
                    pack_f32_to_u2_fp8_e4m3(out_bf, inv_scale);
                if ((lane & 3) == 0) {
                    asf0[get_sf_out_offset_128x4_device(m, col >> 5, hidden >> 5)] = ue8m0;
                }
                #pragma unroll
                for (int k = 1; k < STREAMS; ++k) {
                    const float rstd = s_out_rstd[k];
                    const uint4 g_u4 = *reinterpret_cast<const uint4*>(strms.norms[k] + col);
                    float g[8];
                    unpack_u4_bf16_to_f32(g_u4, g);
                    float out_f[8];
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        out_f[i] = mix_reg[k][i] * rstd * g[i];
                    }
                    __nv_bfloat16* out_k = static_cast<__nv_bfloat16*>(strms.outputs[k])
                                           + static_cast<int64_t>(m) * hidden + col;
                    *reinterpret_cast<uint4*>(out_k) = pack_f32_to_u4_bf16(out_f);
                }
            }
        } else if (active) {
            #pragma unroll
            for (int k = 0; k < STREAMS; ++k) {
                const float rstd = s_out_rstd[k];
                const uint4 g_u4 = *reinterpret_cast<const uint4*>(strms.norms[k] + col);
                float g[8];
                unpack_u4_bf16_to_f32(g_u4, g);
                float out_f[8];
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    out_f[i] = mix_reg[k][i] * rstd * g[i];
                }
                __nv_bfloat16* out_k = static_cast<__nv_bfloat16*>(strms.outputs[k])
                                       + static_cast<int64_t>(m) * hidden + col;
                *reinterpret_cast<uint4*>(out_k) = pack_f32_to_u4_bf16(out_f);
            }
        }
        cluster.sync();
    }

    pdl_launch_dependents();
}

// 1-CTA per token online-softmax kernel for M > 64 or H % 64 != 0 (H % 8 == 0, H <= 4608).
// Each thread holds 1 uint4 (8 elements), yielding zero column loops and zero local spills.
template <int THREADS, int STREAMS, bool MIX_ONLY>
__global__ void __launch_bounds__(THREADS, 1)
sm103_residual_mix_1cta_pdl_kernel(
    ResidualSourcePtrs srcs,
    ResidualStreamPtrs strms,
    const __nv_bfloat16* __restrict__ addend,
    int64_t add_stride,
    int num_sources,
    bool has_addend,
    int hidden,
    float eps
) {
    constexpr int kWarps = THREADS / 32;
    const int m = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int col = tid * 8;
    const bool active = (col < hidden);
    const float inv_h = 1.0f / static_cast<float>(hidden);

    __shared__ float s_warp_sq[kWarps];
    __shared__ float s_warp_d[kWarps][STREAMS];
    __shared__ float s_max[STREAMS];
    __shared__ float s_den[STREAMS];
    __shared__ float s_rescale[STREAMS];
    __shared__ float s_weight[STREAMS];
    __shared__ float s_out_rstd[STREAMS];

    pdl_wait();

    float q_reg[STREAMS][8];
    float mix_reg[STREAMS][8];
    #pragma unroll
    for (int k = 0; k < STREAMS; ++k) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) mix_reg[k][i] = 0.0f;
    }

    if (active) {
        #pragma unroll
        for (int k = 0; k < STREAMS; ++k) {
            const float* q_ptr = strms.queries + static_cast<int64_t>(k) * hidden + col;
            const float4 q0 = *reinterpret_cast<const float4*>(q_ptr);
            const float4 q1 = *reinterpret_cast<const float4*>(q_ptr + 4);
            q_reg[k][0] = q0.x; q_reg[k][1] = q0.y; q_reg[k][2] = q0.z; q_reg[k][3] = q0.w;
            q_reg[k][4] = q1.x; q_reg[k][5] = q1.y; q_reg[k][6] = q1.z; q_reg[k][7] = q1.w;
        }
    }

    for (int s = 0; s < num_sources; ++s) {
        float v[8];
        float ssq = 0.0f;
        float d[STREAMS];
        #pragma unroll
        for (int k = 0; k < STREAMS; ++k) d[k] = 0.0f;

        if (active) {
            const uint4 x_u4 = *reinterpret_cast<const uint4*>(
                srcs.ptr[s] + static_cast<int64_t>(m) * srcs.stride[s] + col);
            unpack_u4_bf16_to_f32(x_u4, v);
            if (has_addend && s == num_sources - 1) {
                const uint4 a_u4 = *reinterpret_cast<const uint4*>(
                    addend + static_cast<int64_t>(m) * add_stride + col);
                float a[8];
                unpack_u4_bf16_to_f32(a_u4, a);
                #pragma unroll
                for (int i = 0; i < 8; ++i) v[i] += a[i];
            }
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                ssq += v[i] * v[i];
                #pragma unroll
                for (int k = 0; k < STREAMS; ++k) d[k] += v[i] * q_reg[k][i];
            }
        }

        const float w_sq = warp_sum_f32(ssq);
        float w_d[STREAMS];
        #pragma unroll
        for (int k = 0; k < STREAMS; ++k) w_d[k] = warp_sum_f32(d[k]);
        if (lane == 0) {
            s_warp_sq[warp] = w_sq;
            #pragma unroll
            for (int k = 0; k < STREAMS; ++k) s_warp_d[warp][k] = w_d[k];
        }
        __syncthreads();

        if (tid == 0) {
            float total_sq = 0.0f;
            float total_d[STREAMS];
            #pragma unroll
            for (int k = 0; k < STREAMS; ++k) total_d[k] = 0.0f;
            #pragma unroll
            for (int w = 0; w < kWarps; ++w) {
                total_sq += s_warp_sq[w];
                #pragma unroll
                for (int k = 0; k < STREAMS; ++k) total_d[k] += s_warp_d[w][k];
            }
            const float inv_s = rsqrtf(total_sq * inv_h + eps);
            #pragma unroll
            for (int k = 0; k < STREAMS; ++k) {
                const float score = total_d[k] * inv_s;
                if (s == 0) {
                    s_max[k] = score;
                    s_den[k] = 1.0f;
                    s_rescale[k] = 0.0f;
                    s_weight[k] = inv_s;
                } else {
                    const float prev_max = s_max[k];
                    const float peak = fmaxf(prev_max, score);
                    const float rescale = expf(prev_max - peak);
                    const float prob = expf(score - peak);
                    s_max[k] = peak;
                    s_den[k] = s_den[k] * rescale + prob;
                    s_rescale[k] = rescale;
                    s_weight[k] = prob * inv_s;
                }
            }
        }
        __syncthreads();

        if (active) {
            if (s == 0) {
                #pragma unroll
                for (int k = 0; k < STREAMS; ++k) {
                    const float w = s_weight[k];
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) mix_reg[k][i] = v[i] * w;
                }
            } else {
                #pragma unroll
                for (int k = 0; k < STREAMS; ++k) {
                    const float r = s_rescale[k];
                    const float w = s_weight[k];
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) mix_reg[k][i] = mix_reg[k][i] * r + v[i] * w;
                }
            }
        }
    }

    if constexpr (MIX_ONLY) {
        if (active) {
            #pragma unroll
            for (int k = 0; k < STREAMS; ++k) {
                const float inv_den = 1.0f / s_den[k];
                float* out_k = static_cast<float*>(strms.outputs[k]) + static_cast<int64_t>(m) * hidden + col;
                *reinterpret_cast<float4*>(out_k + 0) = make_float4(
                    mix_reg[k][0] * inv_den, mix_reg[k][1] * inv_den,
                    mix_reg[k][2] * inv_den, mix_reg[k][3] * inv_den);
                *reinterpret_cast<float4*>(out_k + 4) = make_float4(
                    mix_reg[k][4] * inv_den, mix_reg[k][5] * inv_den,
                    mix_reg[k][6] * inv_den, mix_reg[k][7] * inv_den);
            }
        }
    } else {
        #pragma unroll
        for (int k = 0; k < STREAMS; ++k) {
            const float inv_den = 1.0f / s_den[k];
            float msq = 0.0f;
            if (active) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    mix_reg[k][i] *= inv_den;
                    msq += mix_reg[k][i] * mix_reg[k][i];
                }
            }
            const float w_msq = warp_sum_f32(msq);
            if (lane == 0) s_warp_d[warp][k] = w_msq;
        }
        __syncthreads();

        if (tid < STREAMS) {
            float total_msq = 0.0f;
            #pragma unroll
            for (int w = 0; w < kWarps; ++w) total_msq += s_warp_d[w][tid];
            s_out_rstd[tid] = rsqrtf(total_msq * inv_h + eps);
        }
        __syncthreads();

        if (active) {
            #pragma unroll
            for (int k = 0; k < STREAMS; ++k) {
                const float rstd = s_out_rstd[k];
                const uint4 g_u4 = *reinterpret_cast<const uint4*>(strms.norms[k] + col);
                float g[8];
                unpack_u4_bf16_to_f32(g_u4, g);
                float out_f[8];
                #pragma unroll
                for (int i = 0; i < 8; ++i) out_f[i] = mix_reg[k][i] * rstd * g[i];
                __nv_bfloat16* out_k = static_cast<__nv_bfloat16*>(strms.outputs[k])
                                       + static_cast<int64_t>(m) * hidden + col;
                *reinterpret_cast<uint4*>(out_k) = pack_f32_to_u4_bf16(out_f);
            }
        }
    }

    pdl_launch_dependents();
}

// 2-pass L2-hot prefill ResidualMix + optional RMSNorm for M > 64 and H <= 4608 (H % 16 == 0).
// Launches grid=(M, 1, 1) with 288 threads (9 warps, 16 cols = 2 uint4s/thread).
// Pass 1 computes all S source norms and S*STREAMS query dots with ZERO barriers inside the source loop.
// One barrier + warp-0 softmax computes all weights s_w[s][k]. Pass 2 mixes from L1/L2-hot sources
// across all STREAMS simultaneously (reading sources once even for STREAMS=3), using <2 KB SMEM
// for high occupancy (4-6 CTAs/SM -> ~5-6 TB/s HBM3e).
template <int STREAMS, bool MIX_ONLY>
__global__ void __launch_bounds__(288, 3)
sm103_residual_mix_prefill_pdl_kernel(
    ResidualSourcePtrs srcs,
    ResidualStreamPtrs strms,
    const __nv_bfloat16* __restrict__ addend,
    int64_t add_stride,
    int M,
    int num_sources,
    bool has_addend,
    int hidden,
    float eps
) {
    constexpr int kWarps = 9;
    const int m = static_cast<int>(blockIdx.x);
    if (m >= M) return;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int col0 = tid * 16;
    const int col1 = col0 + 8;
    const bool act0 = (col0 < hidden);
    const bool act1 = (col1 < hidden);
    const float inv_h = 1.0f / static_cast<float>(hidden);

    __shared__ float s_warp_sq[kMaxResidualSources][kWarps];
    __shared__ float s_warp_d[kMaxResidualSources][kWarps][STREAMS];
    __shared__ float s_w[kMaxResidualSources][STREAMS];
    __shared__ float s_out_rstd[STREAMS];

    pdl_wait();

    // Pass 1: accumulate per-source ssq and per-(source, stream) dot with ZERO barriers inside loop.
    for (int s = 0; s < num_sources; ++s) {
        float v0[8], v1[8];
        float ssq = 0.0f;
        float d[STREAMS];
        #pragma unroll
        for (int k = 0; k < STREAMS; ++k) d[k] = 0.0f;

        const __nv_bfloat16* src_row = srcs.ptr[s] + static_cast<int64_t>(m) * srcs.stride[s];
        const __nv_bfloat16* add_row = (has_addend && s == num_sources - 1)
                                           ? (addend + static_cast<int64_t>(m) * add_stride)
                                           : nullptr;

        if (act0) {
            unpack_u4_bf16_to_f32(*reinterpret_cast<const uint4*>(src_row + col0), v0);
            if (add_row != nullptr) {
                float a0[8];
                unpack_u4_bf16_to_f32(*reinterpret_cast<const uint4*>(add_row + col0), a0);
                #pragma unroll
                for (int i = 0; i < 8; ++i) v0[i] += a0[i];
            }
            #pragma unroll
            for (int i = 0; i < 8; ++i) ssq = fmaf(v0[i], v0[i], ssq);
            #pragma unroll
            for (int k = 0; k < STREAMS; ++k) {
                const float* qp = strms.queries + static_cast<int64_t>(k) * hidden + col0;
                const float4 qa = __ldg(reinterpret_cast<const float4*>(qp + 0));
                const float4 qb = __ldg(reinterpret_cast<const float4*>(qp + 4));
                d[k] = fmaf(v0[0], qa.x, d[k]); d[k] = fmaf(v0[1], qa.y, d[k]);
                d[k] = fmaf(v0[2], qa.z, d[k]); d[k] = fmaf(v0[3], qa.w, d[k]);
                d[k] = fmaf(v0[4], qb.x, d[k]); d[k] = fmaf(v0[5], qb.y, d[k]);
                d[k] = fmaf(v0[6], qb.z, d[k]); d[k] = fmaf(v0[7], qb.w, d[k]);
            }
        }
        if (act1) {
            unpack_u4_bf16_to_f32(*reinterpret_cast<const uint4*>(src_row + col1), v1);
            if (add_row != nullptr) {
                float a1[8];
                unpack_u4_bf16_to_f32(*reinterpret_cast<const uint4*>(add_row + col1), a1);
                #pragma unroll
                for (int i = 0; i < 8; ++i) v1[i] += a1[i];
            }
            #pragma unroll
            for (int i = 0; i < 8; ++i) ssq = fmaf(v1[i], v1[i], ssq);
            #pragma unroll
            for (int k = 0; k < STREAMS; ++k) {
                const float* qp = strms.queries + static_cast<int64_t>(k) * hidden + col1;
                const float4 qa = __ldg(reinterpret_cast<const float4*>(qp + 0));
                const float4 qb = __ldg(reinterpret_cast<const float4*>(qp + 4));
                d[k] = fmaf(v1[0], qa.x, d[k]); d[k] = fmaf(v1[1], qa.y, d[k]);
                d[k] = fmaf(v1[2], qa.z, d[k]); d[k] = fmaf(v1[3], qa.w, d[k]);
                d[k] = fmaf(v1[4], qb.x, d[k]); d[k] = fmaf(v1[5], qb.y, d[k]);
                d[k] = fmaf(v1[6], qb.z, d[k]); d[k] = fmaf(v1[7], qb.w, d[k]);
            }
        }

        const float w_sq = warp_sum_f32(ssq);
        float w_d[STREAMS];
        #pragma unroll
        for (int k = 0; k < STREAMS; ++k) w_d[k] = warp_sum_f32(d[k]);
        if (lane == 0) {
            s_warp_sq[s][warp] = w_sq;
            #pragma unroll
            for (int k = 0; k < STREAMS; ++k) s_warp_d[s][warp][k] = w_d[k];
        }
    }
    __syncthreads();

    // Warp 0 reduces all S sources across 9 warps and computes normalized softmax weights s_w[s][k].
    if (warp == 0) {
        const bool is_src = (lane < num_sources);
        float inv_s = 0.0f;
        if (is_src) {
            float total_sq = 0.0f;
            #pragma unroll
            for (int w = 0; w < kWarps; ++w) total_sq += s_warp_sq[lane][w];
            inv_s = rsqrtf(total_sq * inv_h + eps);
        }
        #pragma unroll
        for (int k = 0; k < STREAMS; ++k) {
            float score = -INFINITY;
            if (is_src) {
                float total_d = 0.0f;
                #pragma unroll
                for (int w = 0; w < kWarps; ++w) total_d += s_warp_d[lane][w][k];
                score = total_d * inv_s;
            }
            const float max_sc = warp_max_all_f32(score);
            const float p = is_src ? expf(score - max_sc) : 0.0f;
            const float sum_p = warp_sum_all_f32(p);
            if (is_src) {
                s_w[lane][k] = (p / sum_p) * inv_s;
            }
        }
    }
    __syncthreads();

    // Pass 2: mix L1/L2-hot sources into per-stream accumulators.
    float mix0[STREAMS][8];
    float mix1[STREAMS][8];
    #pragma unroll
    for (int k = 0; k < STREAMS; ++k) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            mix0[k][i] = 0.0f;
            mix1[k][i] = 0.0f;
        }
    }

    for (int s = 0; s < num_sources; ++s) {
        const __nv_bfloat16* src_row = srcs.ptr[s] + static_cast<int64_t>(m) * srcs.stride[s];
        const __nv_bfloat16* add_row = (has_addend && s == num_sources - 1)
                                           ? (addend + static_cast<int64_t>(m) * add_stride)
                                           : nullptr;
        if (act0) {
            float v0[8];
            unpack_u4_bf16_to_f32(*reinterpret_cast<const uint4*>(src_row + col0), v0);
            if (add_row != nullptr) {
                float a0[8];
                unpack_u4_bf16_to_f32(*reinterpret_cast<const uint4*>(add_row + col0), a0);
                #pragma unroll
                for (int i = 0; i < 8; ++i) v0[i] += a0[i];
            }
            #pragma unroll
            for (int k = 0; k < STREAMS; ++k) {
                const float w = s_w[s][k];
                #pragma unroll
                for (int i = 0; i < 8; ++i) mix0[k][i] = fmaf(v0[i], w, mix0[k][i]);
            }
        }
        if (act1) {
            float v1[8];
            unpack_u4_bf16_to_f32(*reinterpret_cast<const uint4*>(src_row + col1), v1);
            if (add_row != nullptr) {
                float a1[8];
                unpack_u4_bf16_to_f32(*reinterpret_cast<const uint4*>(add_row + col1), a1);
                #pragma unroll
                for (int i = 0; i < 8; ++i) v1[i] += a1[i];
            }
            #pragma unroll
            for (int k = 0; k < STREAMS; ++k) {
                const float w = s_w[s][k];
                #pragma unroll
                for (int i = 0; i < 8; ++i) mix1[k][i] = fmaf(v1[i], w, mix1[k][i]);
            }
        }
    }

    if constexpr (MIX_ONLY) {
        #pragma unroll
        for (int k = 0; k < STREAMS; ++k) {
            float* out_row = static_cast<float*>(strms.outputs[k]) + static_cast<int64_t>(m) * hidden;
            if (act0) {
                *reinterpret_cast<float4*>(out_row + col0 + 0) = make_float4(mix0[k][0], mix0[k][1], mix0[k][2], mix0[k][3]);
                *reinterpret_cast<float4*>(out_row + col0 + 4) = make_float4(mix0[k][4], mix0[k][5], mix0[k][6], mix0[k][7]);
            }
            if (act1) {
                *reinterpret_cast<float4*>(out_row + col1 + 0) = make_float4(mix1[k][0], mix1[k][1], mix1[k][2], mix1[k][3]);
                *reinterpret_cast<float4*>(out_row + col1 + 4) = make_float4(mix1[k][4], mix1[k][5], mix1[k][6], mix1[k][7]);
            }
        }
    } else {
        #pragma unroll
        for (int k = 0; k < STREAMS; ++k) {
            float msq = 0.0f;
            if (act0) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) msq = fmaf(mix0[k][i], mix0[k][i], msq);
            }
            if (act1) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) msq = fmaf(mix1[k][i], mix1[k][i], msq);
            }
            const float w_msq = warp_sum_f32(msq);
            if (lane == 0) s_warp_d[0][warp][k] = w_msq;
        }
        __syncthreads();

        if (warp == 0 && lane < STREAMS) {
            float total_msq = 0.0f;
            #pragma unroll
            for (int w = 0; w < kWarps; ++w) total_msq += s_warp_d[0][w][lane];
            s_out_rstd[lane] = rsqrtf(total_msq * inv_h + eps);
        }
        __syncthreads();

        #pragma unroll
        for (int k = 0; k < STREAMS; ++k) {
            const float rstd = s_out_rstd[k];
            __nv_bfloat16* out_row = static_cast<__nv_bfloat16*>(strms.outputs[k]) + static_cast<int64_t>(m) * hidden;
            if (act0) {
                float g0[8];
                unpack_u4_bf16_to_f32(__ldg(reinterpret_cast<const uint4*>(strms.norms[k] + col0)), g0);
                float out_f[8];
                #pragma unroll
                for (int i = 0; i < 8; ++i) out_f[i] = mix0[k][i] * rstd * g0[i];
                *reinterpret_cast<uint4*>(out_row + col0) = pack_f32_to_u4_bf16(out_f);
            }
            if (act1) {
                float g1[8];
                unpack_u4_bf16_to_f32(__ldg(reinterpret_cast<const uint4*>(strms.norms[k] + col1)), g1);
                float out_f[8];
                #pragma unroll
                for (int i = 0; i < 8; ++i) out_f[i] = mix1[k][i] * rstd * g1[i];
                *reinterpret_cast<uint4*>(out_row + col1) = pack_f32_to_u4_bf16(out_f);
            }
        }
    }

    pdl_launch_dependents();
}

// ---------------------------------------------------------------------------
// 2. CausalConvolution PDL Kernels (Forward, Decode Forward+Commit, Commit, Batched Commit)
// ---------------------------------------------------------------------------

template <bool HAS_ADD0, bool HAS_ADD1>
__device__ __forceinline__ void write_conv_output_u4(
    __nv_bfloat16* __restrict__ Y,
    const __nv_bfloat16* __restrict__ Add0,
    const __nv_bfloat16* __restrict__ Add1,
    int64_t row_idx,
    int ch,
    int channels,
    const uint4& conv_u4
) {
    const int64_t off = row_idx * channels + ch;
    if constexpr (!HAS_ADD0) {
        *reinterpret_cast<uint4*>(Y + off) = conv_u4;
    } else {
        float c[8];
        float a0[8];
        unpack_u4_bf16_to_f32(conv_u4, c);
        unpack_u4_bf16_to_f32(*reinterpret_cast<const uint4*>(Add0 + off), a0);
        if constexpr (HAS_ADD1) {
            float a1[8];
            unpack_u4_bf16_to_f32(*reinterpret_cast<const uint4*>(Add1 + off), a1);
            float out_f[8];
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                out_f[i] = __fadd_rn(__fadd_rn(a0[i], a1[i]), c[i]);
            }
            *reinterpret_cast<uint4*>(Y + off) = pack_f32_to_u4_bf16(out_f);
        } else {
            float out_f[8];
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                out_f[i] = __fadd_rn(a0[i], c[i]);
            }
            *reinterpret_cast<uint4*>(Y + off) = pack_f32_to_u4_bf16(out_f);
        }
    }
}

template <bool DYNAMIC, bool WEIGHT_BF16, bool HAS_ADD0, bool HAS_ADD1>
__global__ void __launch_bounds__(128, 4)
sm103_causal_conv_forward_pdl_kernel(
    const __nv_bfloat16* __restrict__ X,
    const void* __restrict__ Weight,
    const __nv_bfloat16* __restrict__ Dynamic,
    const __nv_bfloat16* __restrict__ History,
    IdxPtr Requests,
    IdxPtr Positions,
    IdxPtr QueryStarts,
    IdxPtr Slots,
    __nv_bfloat16* __restrict__ Y,
    __nv_bfloat16* __restrict__ Previous,
    const __nv_bfloat16* __restrict__ Add0,
    const __nv_bfloat16* __restrict__ Add1,
    int tokens,
    int seqs,
    int channels,
    int width,
    int64_t xs,
    int64_t ws0,
    int64_t ws1,
    int64_t ds0,
    int64_t ds1,
    int64_t ds2,
    int64_t hs0,
    int64_t hs1,
    int group,
    float scale
) {
    const int64_t row = static_cast<int64_t>(blockIdx.x);
    const int ch = (static_cast<int>(blockIdx.y) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x)) * 8;
    const bool col_live = (ch < channels);

    pdl_wait();

    if (col_live) {
        if (row < seqs) {
            const int64_t slot = Slots.load(row);
            for (int lag = 0; lag < width - 1; ++lag) {
                const uint4 val = (slot >= 0)
                    ? *reinterpret_cast<const uint4*>(History + slot * hs0 + static_cast<int64_t>(lag) * hs1 + ch)
                    : uint4{0u, 0u, 0u, 0u};
                *reinterpret_cast<uint4*>(
                    Previous + (row * (width - 1) + lag) * channels + ch) = val;
            }
        }

        if (row < tokens) {
            const int64_t request = Requests.load(row);
            const int64_t position = Positions.load(row);
            const bool live = (position >= 0) && (request >= 0) && (request < seqs);
            uint4 conv_u4 = {0u, 0u, 0u, 0u};
            if (live) {
                const int64_t begin = QueryStarts.load(request);
                const int64_t slot = Slots.load(request);
                float cur[8];
                unpack_u4_bf16_to_f32(*reinterpret_cast<const uint4*>(X + row * xs + ch), cur);
                float total[8];
                #pragma unroll
                for (int i = 0; i < 8; ++i) total[i] = 0.0f;

                const int head = DYNAMIC ? (ch / group) : 0;
                for (int tap = 0; tap < width; ++tap) {
                    const int lag = DYNAMIC ? tap : (width - 1 - tap);
                    const int64_t relative = row - begin - lag;
                    const bool from_batch = (relative >= 0);
                    const bool valid = (position - lag >= 0);
                    float val[8];
                    if (valid) {
                        const uint4 src_u4 = from_batch
                            ? *reinterpret_cast<const uint4*>(X + (row - lag) * xs + ch)
                            : ((slot >= 0)
                                ? *reinterpret_cast<const uint4*>(
                                      History + slot * hs0 + static_cast<int64_t>(width - 1 + relative) * hs1 + ch)
                                : uint4{0u, 0u, 0u, 0u});
                        unpack_u4_bf16_to_f32(src_u4, val);
                    } else {
                        #pragma unroll
                        for (int i = 0; i < 8; ++i) val[i] = 0.0f;
                    }

                    const float delta = DYNAMIC
                        ? __bfloat162float(Dynamic[row * ds0 + static_cast<int64_t>(head) * ds1 + tap * ds2])
                        : 0.0f;
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const int64_t w_off = DYNAMIC
                            ? (static_cast<int64_t>(tap) * ws0 + static_cast<int64_t>(ch + i) * ws1)
                            : (static_cast<int64_t>(ch + i) * ws0 + static_cast<int64_t>(tap) * ws1);
                        float w = WEIGHT_BF16
                            ? __bfloat162float(static_cast<const __nv_bfloat16*>(Weight)[w_off])
                            : static_cast<const float*>(Weight)[w_off];
                        if constexpr (DYNAMIC) {
                            w = __fadd_rn(w, delta);
                        }
                        const float prod = __fmul_rn(val[i], w);
                        total[i] = (tap == 0) ? prod : __fadd_rn(total[i], prod);
                    }
                }
                float res[8];
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    res[i] = __fmul_rn(__fadd_rn(total[i], cur[i]), scale);
                }
                conv_u4 = pack_f32_to_u4_bf16(res);
            }
            write_conv_output_u4<HAS_ADD0, HAS_ADD1>(Y, Add0, Add1, row, ch, channels, conv_u4);
        }
    }

    pdl_launch_dependents();
}

// 32-token register-tiled sliding-window static CausalConvolution forward (width == 4, tokens >= 64).
// Uses 4 BF16s/thread (uint2) with 256 threads/CTA and compact BF16 sliding history registers to keep
// register pressure low (<56 regs/thread -> 32-48 warps/SM) while preserving exact non-FMA rounding.
template <bool WEIGHT_BF16, bool HAS_ADD0, bool HAS_ADD1>
__global__ void __launch_bounds__(256, 4)
sm103_causal_conv_forward_tiled4_pdl_kernel(
    const __nv_bfloat16* __restrict__ X,
    const void* __restrict__ Weight,
    const __nv_bfloat16* __restrict__ History,
    IdxPtr Requests,
    IdxPtr Positions,
    IdxPtr QueryStarts,
    IdxPtr Slots,
    __nv_bfloat16* __restrict__ Y,
    __nv_bfloat16* __restrict__ Previous,
    const __nv_bfloat16* __restrict__ Add0,
    const __nv_bfloat16* __restrict__ Add1,
    int tokens,
    int seqs,
    int channels,
    int64_t xs,
    int64_t ws0,
    int64_t ws1,
    int64_t hs0,
    int64_t hs1,
    float scale
) {
    constexpr int kTileT = 32;
    const int tile_start = static_cast<int>(blockIdx.x) * kTileT;
    const int ch = (static_cast<int>(blockIdx.y) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x)) * 4;

    pdl_wait();

    if (ch < channels) {
        // Save Previous history snapshots once (tile 0 handles seq rows)
        if (blockIdx.x == 0) {
            for (int r = 0; r < seqs; ++r) {
                const int64_t slot = Slots.load(r);
                #pragma unroll
                for (int lag = 0; lag < 3; ++lag) {
                    const uint2 val = (slot >= 0)
                        ? *reinterpret_cast<const uint2*>(History + slot * hs0 + static_cast<int64_t>(lag) * hs1 + ch)
                        : uint2{0u, 0u};
                    *reinterpret_cast<uint2*>(
                        Previous + (static_cast<int64_t>(r) * 3 + lag) * channels + ch) = val;
                }
            }
        }

        // Preload static weights [4 taps x 4 channels] into registers ONCE per CTA.
        float w[4][4];
        #pragma unroll
        for (int tap = 0; tap < 4; ++tap) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int64_t w_off = static_cast<int64_t>(ch + i) * ws0 + static_cast<int64_t>(tap) * ws1;
                w[tap][i] = WEIGHT_BF16
                    ? __bfloat162float(static_cast<const __nv_bfloat16*>(Weight)[w_off])
                    : static_cast<const float*>(Weight)[w_off];
            }
        }

        const int tile_end = min(tokens, tile_start + kTileT);
        // Compact BF16 sliding register window (6 32-bit regs instead of 24 FP32 regs).
        uint2 win0_u = {0u, 0u}, win1_u = {0u, 0u}, win2_u = {0u, 0u};
        int64_t prev_req = -2;
        int64_t prev_pos = -2;

        auto load_lag_u2 = [&](int64_t row, int64_t begin, int64_t slot, int64_t position, int lag) -> uint2 {
            if (position - lag >= 0) {
                const int64_t rel = row - begin - lag;
                return (rel >= 0)
                    ? *reinterpret_cast<const uint2*>(X + (row - lag) * xs + ch)
                    : ((slot >= 0)
                        ? *reinterpret_cast<const uint2*>(History + slot * hs0 + static_cast<int64_t>(3 + rel) * hs1 + ch)
                        : uint2{0u, 0u});
            }
            return uint2{0u, 0u};
        };

        for (int row = tile_start; row < tile_end; ++row) {
            const int64_t request = Requests.load(row);
            const int64_t position = Positions.load(row);
            const bool live = (position >= 0) && (request >= 0) && (request < seqs);
            const int64_t out_off = static_cast<int64_t>(row) * channels + ch;

            // Preload addends before conv compute to overlap DRAM latency with ALU.
            uint2 add0_u = {0u, 0u};
            uint2 add1_u = {0u, 0u};
            if constexpr (HAS_ADD0) {
                add0_u = *reinterpret_cast<const uint2*>(Add0 + out_off);
            }
            if constexpr (HAS_ADD1) {
                add1_u = *reinterpret_cast<const uint2*>(Add1 + out_off);
            }

            uint2 conv_u2 = {0u, 0u};
            if (live) {
                const uint2 cur_u = *reinterpret_cast<const uint2*>(X + static_cast<int64_t>(row) * xs + ch);
                const bool contiguous = (request == prev_req) && (position == prev_pos + 1);
                if (!contiguous) {
                    const int64_t begin = QueryStarts.load(request);
                    const int64_t slot = Slots.load(request);
                    win0_u = load_lag_u2(row, begin, slot, position, 3);
                    win1_u = load_lag_u2(row, begin, slot, position, 2);
                    win2_u = load_lag_u2(row, begin, slot, position, 1);
                }

                float cur[4], f0[4], f1[4], f2[4];
                unpack_u2_bf16_to_f32(cur_u, cur);
                unpack_u2_bf16_to_f32(win0_u, f0);
                unpack_u2_bf16_to_f32(win1_u, f1);
                unpack_u2_bf16_to_f32(win2_u, f2);

                float res[4];
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    float t0 = __fmul_rn(f0[i],  w[0][i]);
                    float t1 = __fadd_rn(t0, __fmul_rn(f1[i],  w[1][i]));
                    float t2 = __fadd_rn(t1, __fmul_rn(f2[i],  w[2][i]));
                    float t3 = __fadd_rn(t2, __fmul_rn(cur[i], w[3][i]));
                    res[i] = __fmul_rn(__fadd_rn(t3, cur[i]), scale);
                }
                conv_u2 = pack_f32_to_u2_bf16(res);

                win0_u = win1_u;
                win1_u = win2_u;
                win2_u = cur_u;
                prev_req = request;
                prev_pos = position;
            } else {
                prev_req = -2;
                prev_pos = -2;
            }

            if constexpr (!HAS_ADD0) {
                *reinterpret_cast<uint2*>(Y + out_off) = conv_u2;
            } else {
                float c[4], a0[4];
                unpack_u2_bf16_to_f32(conv_u2, c);
                unpack_u2_bf16_to_f32(add0_u, a0);
                if constexpr (HAS_ADD1) {
                    float a1[4], out_f[4];
                    unpack_u2_bf16_to_f32(add1_u, a1);
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        out_f[i] = __fadd_rn(__fadd_rn(a0[i], a1[i]), c[i]);
                    }
                    *reinterpret_cast<uint2*>(Y + out_off) = pack_f32_to_u2_bf16(out_f);
                } else {
                    float out_f[4];
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        out_f[i] = __fadd_rn(a0[i], c[i]);
                    }
                    *reinterpret_cast<uint2*>(Y + out_off) = pack_f32_to_u2_bf16(out_f);
                }
            }
        }
    }

    pdl_launch_dependents();
}

template <bool DYNAMIC, bool WEIGHT_BF16, bool HAS_ADD0, bool HAS_ADD1, int FIXED_WIDTH>
__global__ void __launch_bounds__(128, 4)
sm103_causal_conv_forward_commit_decode_pdl_kernel(
    const __nv_bfloat16* __restrict__ X,
    const void* __restrict__ Weight,
    const __nv_bfloat16* __restrict__ Dynamic,
    __nv_bfloat16* __restrict__ History,
    IdxPtr Starts,
    IdxPtr QueryStarts,
    IdxPtr Slots,
    IdxPtr Lengths,
    __nv_bfloat16* __restrict__ Y,
    const __nv_bfloat16* __restrict__ Add0,
    const __nv_bfloat16* __restrict__ Add1,
    int tokens,
    int seqs,
    int channels,
    int width_arg,
    int64_t xs,
    int64_t ws0,
    int64_t ws1,
    int64_t ds0,
    int64_t ds1,
    int64_t ds2,
    int64_t hs0,
    int64_t hs1,
    int group,
    float scale
) {
    const int width = (FIXED_WIDTH > 0) ? FIXED_WIDTH : width_arg;
    const int64_t req = static_cast<int64_t>(blockIdx.x);
    const int ch = (static_cast<int>(blockIdx.y) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x)) * 8;
    const bool col_live = (ch < channels);

    pdl_wait();

    if (col_live) {
        const uint4 zero_u4 = {0u, 0u, 0u, 0u};
        const int64_t total_live = QueryStarts.load(seqs);
        if (req >= total_live && req < tokens) {
            write_conv_output_u4<HAS_ADD0, HAS_ADD1>(Y, Add0, Add1, req, ch, channels, zero_u4);
        }

        const int64_t length = Lengths.load(req);
        const int64_t slot = Slots.load(req);
        const bool live = (length > 0) && (slot >= 0);
        if (live) {
            const int64_t start = Starts.load(req);
            const int64_t tok = QueryStarts.load(req);
            const uint4 cur_u4 = *reinterpret_cast<const uint4*>(X + tok * xs + ch);
            float cur[8];
            unpack_u4_bf16_to_f32(cur_u4, cur);

            __nv_bfloat16* h_base = History + slot * hs0 + ch;
            uint4 h0 = zero_u4, h1 = zero_u4, h2 = zero_u4, h3 = zero_u4, h4 = zero_u4, h5 = zero_u4, h6 = zero_u4;
            if constexpr (FIXED_WIDTH == 4) {
                h0 = *reinterpret_cast<const uint4*>(h_base + 0 * hs1);
                h1 = *reinterpret_cast<const uint4*>(h_base + 1 * hs1);
                h2 = *reinterpret_cast<const uint4*>(h_base + 2 * hs1);
            } else {
                if (width - 1 > 0) h0 = *reinterpret_cast<const uint4*>(h_base + 0 * hs1);
                if (width - 1 > 1) h1 = *reinterpret_cast<const uint4*>(h_base + 1 * hs1);
                if (width - 1 > 2) h2 = *reinterpret_cast<const uint4*>(h_base + 2 * hs1);
                if (width - 1 > 3) h3 = *reinterpret_cast<const uint4*>(h_base + 3 * hs1);
                if (width - 1 > 4) h4 = *reinterpret_cast<const uint4*>(h_base + 4 * hs1);
                if (width - 1 > 5) h5 = *reinterpret_cast<const uint4*>(h_base + 5 * hs1);
                if (width - 1 > 6) h6 = *reinterpret_cast<const uint4*>(h_base + 6 * hs1);
            }

            auto select_h = [&](int idx) -> uint4 {
                switch (idx) {
                    case 0: return h0;
                    case 1: return h1;
                    case 2: return h2;
                    case 3: return h3;
                    case 4: return h4;
                    case 5: return h5;
                    default: return h6;
                }
            };

            float total[8];
            #pragma unroll
            for (int i = 0; i < 8; ++i) total[i] = 0.0f;

            const int head = DYNAMIC ? (ch / group) : 0;
            const int tap_limit = (FIXED_WIDTH > 0) ? FIXED_WIDTH : width;
            for (int tap = 0; tap < tap_limit; ++tap) {
                const int lag = DYNAMIC ? tap : (width - 1 - tap);
                const bool valid = (start - lag) >= 0;
                float val[8];
                if (valid) {
                    if (lag == 0) {
                        #pragma unroll
                        for (int i = 0; i < 8; ++i) val[i] = cur[i];
                    } else {
                        unpack_u4_bf16_to_f32(select_h(width - 1 - lag), val);
                    }
                } else {
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) val[i] = 0.0f;
                }

                const float delta = DYNAMIC
                    ? __bfloat162float(Dynamic[tok * ds0 + static_cast<int64_t>(head) * ds1 + tap * ds2])
                    : 0.0f;
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int64_t w_off = DYNAMIC
                        ? (static_cast<int64_t>(tap) * ws0 + static_cast<int64_t>(ch + i) * ws1)
                        : (static_cast<int64_t>(ch + i) * ws0 + static_cast<int64_t>(tap) * ws1);
                    float w = WEIGHT_BF16
                        ? __bfloat162float(static_cast<const __nv_bfloat16*>(Weight)[w_off])
                        : static_cast<const float*>(Weight)[w_off];
                    if constexpr (DYNAMIC) {
                        w = __fadd_rn(w, delta);
                    }
                    const float prod = __fmul_rn(val[i], w);
                    total[i] = (tap == 0) ? prod : __fadd_rn(total[i], prod);
                }
            }
            float res[8];
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                res[i] = __fmul_rn(__fadd_rn(total[i], cur[i]), scale);
            }
            const uint4 conv_u4 = pack_f32_to_u4_bf16(res);
            write_conv_output_u4<HAS_ADD0, HAS_ADD1>(Y, Add0, Add1, tok, ch, channels, conv_u4);

            if constexpr (FIXED_WIDTH == 4) {
                *reinterpret_cast<uint4*>(h_base + 0 * hs1) = (start - 2 >= 0) ? h1 : zero_u4;
                *reinterpret_cast<uint4*>(h_base + 1 * hs1) = (start - 1 >= 0) ? h2 : zero_u4;
                *reinterpret_cast<uint4*>(h_base + 2 * hs1) = (start >= 0) ? cur_u4 : zero_u4;
            } else {
                for (int lag = 0; lag < width - 2; ++lag) {
                    const uint4 out_h = (start - (width - 2 - lag) >= 0) ? select_h(lag + 1) : zero_u4;
                    *reinterpret_cast<uint4*>(h_base + static_cast<int64_t>(lag) * hs1) = out_h;
                }
                *reinterpret_cast<uint4*>(h_base + static_cast<int64_t>(width - 2) * hs1) =
                    (start >= 0) ? cur_u4 : zero_u4;
            }
        } else if (length > 0) {
            const int64_t tok = QueryStarts.load(req);
            if (tok < tokens) {
                write_conv_output_u4<HAS_ADD0, HAS_ADD1>(Y, Add0, Add1, tok, ch, channels, zero_u4);
            }
        }
    }

    pdl_launch_dependents();
}

__global__ void __launch_bounds__(128, 4)
sm103_causal_conv_commit_pdl_kernel(
    const __nv_bfloat16* __restrict__ Previous,
    const __nv_bfloat16* __restrict__ X,
    IdxPtr Starts,
    IdxPtr QueryStarts,
    IdxPtr Slots,
    IdxPtr Counts,
    __nv_bfloat16* __restrict__ History,
    int tokens,
    int channels,
    int length,
    int64_t xs,
    int64_t hs0,
    int64_t hs1
) {
    const int64_t req = static_cast<int64_t>(blockIdx.x);
    const int ch = (static_cast<int>(blockIdx.y) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x)) * 8;

    pdl_wait();

    if (ch < channels) {
        const int64_t count = Counts.load(req);
        const int64_t slot = Slots.load(req);
        if (count > 0 && slot >= 0) {
            const int64_t start = Starts.load(req);
            const int64_t begin = QueryStarts.load(req);
            const uint4 zero_u4 = {0u, 0u, 0u, 0u};
            for (int lag = 0; lag < length; ++lag) {
                const int64_t relative = count - length + lag;
                const int64_t token = begin + relative;
                const bool from_batch = (relative >= 0);
                uint4 out_u4 = zero_u4;
                if (start + relative >= 0) {
                    if (from_batch) {
                        if (token < tokens) {
                            out_u4 = *reinterpret_cast<const uint4*>(X + token * xs + ch);
                        }
                    } else {
                        out_u4 = *reinterpret_cast<const uint4*>(
                            Previous + (req * length + length + relative) * channels + ch);
                    }
                }
                *reinterpret_cast<uint4*>(
                    History + slot * hs0 + static_cast<int64_t>(lag) * hs1 + ch) = out_u4;
            }
        }
    }

    pdl_launch_dependents();
}

struct BatchedCommitStaticDesc {
    uint64_t history_ptr;
    uint32_t channels;
    uint32_t hs0;
    uint32_t hs1;
    uint32_t _pad;
};

struct BatchedCommitDynamicArgs {
    uint64_t prev_ptrs[kMaxBatchedPersistentCommits];
    uint64_t x_ptrs[kMaxBatchedPersistentCommits];
    uint32_t x_strides[kMaxBatchedPersistentCommits];
};

static_assert(sizeof(BatchedCommitDynamicArgs) == 3840, "BatchedCommitDynamicArgs must fit 4KB param limit");

__global__ void __launch_bounds__(256, 4)
sm103_causal_conv_batched_commit_pdl_kernel(
    const BatchedCommitStaticDesc* __restrict__ static_descs,
    BatchedCommitDynamicArgs args,
    IdxPtr Starts,
    IdxPtr QueryStarts,
    IdxPtr Slots,
    IdxPtr Counts,
    int tokens,
    int length,
    int num_items
) {
    const int item_idx = static_cast<int>(blockIdx.x);
    const int64_t req = static_cast<int64_t>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);

    __shared__ int64_t s_count, s_slot, s_start, s_begin;

    pdl_wait();

    if (item_idx < num_items) {
        if (tid == 0) {
            s_count = Counts.load(req);
            s_slot = Slots.load(req);
            if (s_count > 0 && s_slot >= 0) {
                s_start = Starts.load(req);
                s_begin = QueryStarts.load(req);
            }
        }
        __syncthreads();

        const int64_t count = s_count;
        const int64_t slot = s_slot;
        if (count > 0 && slot >= 0) {
            const int64_t start = s_start;
            const int64_t begin = s_begin;
            const BatchedCommitStaticDesc desc = static_descs[item_idx];
            const __nv_bfloat16* Previous = reinterpret_cast<const __nv_bfloat16*>(args.prev_ptrs[item_idx]);
            const __nv_bfloat16* X = reinterpret_cast<const __nv_bfloat16*>(args.x_ptrs[item_idx]);
            __nv_bfloat16* History = reinterpret_cast<__nv_bfloat16*>(desc.history_ptr);
            const int64_t channels = static_cast<int64_t>(desc.channels);
            const int64_t hs0 = static_cast<int64_t>(desc.hs0);
            const int64_t hs1 = static_cast<int64_t>(desc.hs1);
            const int64_t xs = static_cast<int64_t>(args.x_strides[item_idx]);
            const int u4_count = static_cast<int>(desc.channels >> 3);
            const uint4 zero_u4 = {0u, 0u, 0u, 0u};

            for (int lag = 0; lag < length; ++lag) {
                const int64_t relative = count - length + lag;
                const int64_t token = begin + relative;
                const bool valid_pos = (start + relative >= 0);
                const bool from_batch = (relative >= 0);
                const bool live_batch = valid_pos && from_batch && (token < tokens);
                const bool live_prev = valid_pos && !from_batch;
                const __nv_bfloat16* src_row = live_batch
                    ? (X + token * xs)
                    : (live_prev ? (Previous + (req * length + length + relative) * channels) : nullptr);
                __nv_bfloat16* dst_row = History + slot * hs0 + static_cast<int64_t>(lag) * hs1;

                for (int u4_idx = tid; u4_idx < u4_count; u4_idx += 256) {
                    const uint4 out_u4 = (src_row != nullptr)
                        ? reinterpret_cast<const uint4*>(src_row)[u4_idx]
                        : zero_u4;
                    reinterpret_cast<uint4*>(dst_row)[u4_idx] = out_u4;
                }
            }
        }
    }

    pdl_launch_dependents();
}

struct StatelessCommitEntry {
    uint64_t prev_ptr;
    uint64_t x_ptr;
    uint64_t history_ptr;
    uint32_t channels;
    uint32_t x_stride;
    uint32_t hs0;
    uint32_t hs1;
};

struct BatchedCommitStatelessArgs {
    StatelessCommitEntry entries[kMaxBatchedStatelessCommits];
};

static_assert(sizeof(BatchedCommitStatelessArgs) == 3840, "BatchedCommitStatelessArgs must fit 4KB param limit");

__global__ void __launch_bounds__(256, 4)
sm103_causal_conv_batched_commit_stateless_pdl_kernel(
    BatchedCommitStatelessArgs args,
    IdxPtr Starts,
    IdxPtr QueryStarts,
    IdxPtr Slots,
    IdxPtr Counts,
    int tokens,
    int length,
    int num_items
) {
    const int item_idx = static_cast<int>(blockIdx.x);
    const int64_t req = static_cast<int64_t>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);

    __shared__ int64_t s_count, s_slot, s_start, s_begin;

    pdl_wait();

    if (item_idx < num_items) {
        if (tid == 0) {
            s_count = Counts.load(req);
            s_slot = Slots.load(req);
            if (s_count > 0 && s_slot >= 0) {
                s_start = Starts.load(req);
                s_begin = QueryStarts.load(req);
            }
        }
        __syncthreads();

        const int64_t count = s_count;
        const int64_t slot = s_slot;
        if (count > 0 && slot >= 0) {
            const int64_t start = s_start;
            const int64_t begin = s_begin;
            const StatelessCommitEntry e = args.entries[item_idx];
            const __nv_bfloat16* Previous = reinterpret_cast<const __nv_bfloat16*>(e.prev_ptr);
            const __nv_bfloat16* X = reinterpret_cast<const __nv_bfloat16*>(e.x_ptr);
            __nv_bfloat16* History = reinterpret_cast<__nv_bfloat16*>(e.history_ptr);
            const int64_t channels = static_cast<int64_t>(e.channels);
            const int64_t hs0 = static_cast<int64_t>(e.hs0);
            const int64_t hs1 = static_cast<int64_t>(e.hs1);
            const int64_t xs = static_cast<int64_t>(e.x_stride);
            const int u4_count = static_cast<int>(e.channels >> 3);
            const uint4 zero_u4 = {0u, 0u, 0u, 0u};

            for (int lag = 0; lag < length; ++lag) {
                const int64_t relative = count - length + lag;
                const int64_t token = begin + relative;
                const bool valid_pos = (start + relative >= 0);
                const bool from_batch = (relative >= 0);
                const bool live_batch = valid_pos && from_batch && (token < tokens);
                const bool live_prev = valid_pos && !from_batch;
                const __nv_bfloat16* src_row = live_batch
                    ? (X + token * xs)
                    : (live_prev ? (Previous + (req * length + length + relative) * channels) : nullptr);
                __nv_bfloat16* dst_row = History + slot * hs0 + static_cast<int64_t>(lag) * hs1;

                for (int u4_idx = tid; u4_idx < u4_count; u4_idx += 256) {
                    const uint4 out_u4 = (src_row != nullptr)
                        ? reinterpret_cast<const uint4*>(src_row)[u4_idx]
                        : zero_u4;
                    reinterpret_cast<uint4*>(dst_row)[u4_idx] = out_u4;
                }
            }
        }
    }

    pdl_launch_dependents();
}

// ---------------------------------------------------------------------------
// Host Launch Helpers
// ---------------------------------------------------------------------------

inline IdxPtr make_idx_ptr(const torch::Tensor& t) {
    TORCH_CHECK(t.is_cuda() && t.is_contiguous() &&
                (t.scalar_type() == torch::kInt32 || t.scalar_type() == torch::kInt64),
                "metadata index tensor must be contiguous CUDA int32 or int64");
    return IdxPtr{t.data_ptr(), t.scalar_type() == torch::kInt64};
}

template <int STREAMS, bool MIX_ONLY, bool STREAM0_MXFP8 = false>
void dispatch_residual_cluster8(
    cudaStream_t stream,
    const ResidualSourcePtrs& srcs,
    const ResidualStreamPtrs& strms,
    const __nv_bfloat16* add_ptr,
    int64_t add_stride,
    int M,
    int num_sources,
    bool has_addend,
    int H,
    float eps,
    uint8_t* aq0 = nullptr,
    uint8_t* asf0 = nullptr
) {
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(static_cast<unsigned int>(M), 8u, 1u);
    cfg.blockDim = dim3(96u, 1u, 1u);
    cfg.dynamicSmemBytes = 0u;
    cfg.stream = stream;
    cudaLaunchAttribute attr[2];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    attr[1].id = cudaLaunchAttributeClusterDimension;
    attr[1].val.clusterDim = {1u, 8u, 1u};
    cfg.attrs = attr;
    cfg.numAttrs = 2;

    cudaError_t err = cudaLaunchKernelEx(
        &cfg,
        sm103_residual_mix_cluster8_pdl_kernel<STREAMS, MIX_ONLY, STREAM0_MXFP8>,
        srcs, strms, add_ptr, add_stride, num_sources, has_addend, H, eps, aq0, asf0
    );
    TORCH_CHECK(err == cudaSuccess, "sm103_residual_mix_cluster8_pdl failed: ", cudaGetErrorString(err));
}

template <int THREADS, int STREAMS, bool MIX_ONLY>
void dispatch_residual_1cta(
    cudaStream_t stream,
    const ResidualSourcePtrs& srcs,
    const ResidualStreamPtrs& strms,
    const __nv_bfloat16* add_ptr,
    int64_t add_stride,
    int M,
    int num_sources,
    bool has_addend,
    int H,
    float eps
) {
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(static_cast<unsigned int>(M), 1u, 1u);
    cfg.blockDim = dim3(static_cast<unsigned int>(THREADS), 1u, 1u);
    cfg.dynamicSmemBytes = 0u;
    cfg.stream = stream;
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = attr;
    cfg.numAttrs = 1;

    cudaError_t err = cudaLaunchKernelEx(
        &cfg,
        sm103_residual_mix_1cta_pdl_kernel<THREADS, STREAMS, MIX_ONLY>,
        srcs, strms, add_ptr, add_stride, num_sources, has_addend, H, eps
    );
    TORCH_CHECK(err == cudaSuccess, "sm103_residual_mix_1cta_pdl failed: ", cudaGetErrorString(err));
}

template <int STREAMS, bool MIX_ONLY>
void dispatch_residual_prefill(
    cudaStream_t stream,
    const ResidualSourcePtrs& srcs,
    const ResidualStreamPtrs& strms,
    const __nv_bfloat16* add_ptr,
    int64_t add_stride,
    int M,
    int num_sources,
    bool has_addend,
    int H,
    float eps
) {
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(static_cast<unsigned int>(M), 1u, 1u);
    cfg.blockDim = dim3(288u, 1u, 1u);
    cfg.dynamicSmemBytes = 0u;
    cfg.stream = stream;
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = attr;
    cfg.numAttrs = 1;

    cudaError_t err = cudaLaunchKernelEx(
        &cfg,
        sm103_residual_mix_prefill_pdl_kernel<STREAMS, MIX_ONLY>,
        srcs, strms, add_ptr, add_stride, M, num_sources, has_addend, H, eps
    );
    TORCH_CHECK(err == cudaSuccess, "sm103_residual_mix_prefill_pdl failed: ", cudaGetErrorString(err));
}

template <int STREAMS, bool MIX_ONLY>
void launch_residual_by_shape(
    cudaStream_t stream,
    const ResidualSourcePtrs& srcs,
    const ResidualStreamPtrs& strms,
    const __nv_bfloat16* add_ptr,
    int64_t add_stride,
    int M,
    int num_sources,
    bool has_addend,
    int H,
    float eps
) {
    if (M <= 64 && (H % 64) == 0) {
        dispatch_residual_cluster8<STREAMS, MIX_ONLY>(
            stream, srcs, strms, add_ptr, add_stride, M, num_sources, has_addend, H, eps);
    } else if (M > 64 && H <= kMaxResidualHidden && (H % 16) == 0) {
        dispatch_residual_prefill<STREAMS, MIX_ONLY>(
            stream, srcs, strms, add_ptr, add_stride, M, num_sources, has_addend, H, eps);
    } else if (H > 2304) {
        dispatch_residual_1cta<576, STREAMS, MIX_ONLY>(
            stream, srcs, strms, add_ptr, add_stride, M, num_sources, has_addend, H, eps);
    } else if (H > 1024) {
        dispatch_residual_1cta<288, STREAMS, MIX_ONLY>(
            stream, srcs, strms, add_ptr, add_stride, M, num_sources, has_addend, H, eps);
    } else {
        dispatch_residual_1cta<128, STREAMS, MIX_ONLY>(
            stream, srcs, strms, add_ptr, add_stride, M, num_sources, has_addend, H, eps);
    }
}

void launch_residual_mix_pdl(
    std::vector<torch::Tensor> sources,
    torch::Tensor queries,
    std::vector<torch::Tensor> norms,
    std::vector<torch::Tensor> outputs,
    c10::optional<torch::Tensor> addend,
    double eps,
    bool mix_only
) {
    const int num_sources = static_cast<int>(sources.size());
    const int num_streams = static_cast<int>(outputs.size());
    TORCH_CHECK(num_sources >= 1 && num_sources <= kMaxResidualSources,
                "residual mix requires 1..9 sources");
    TORCH_CHECK(num_streams >= 1 && num_streams <= 3,
                "residual mix requires 1..3 output streams");
    if (!mix_only) {
        TORCH_CHECK(static_cast<int>(norms.size()) == num_streams,
                    "norms length must match output streams");
    }

    const torch::Tensor& ref = sources[0];
    TORCH_CHECK(ref.is_cuda() && ref.dim() == 2 && ref.scalar_type() == torch::kBFloat16 && ref.stride(1) == 1,
                "sources must be 2D CUDA BF16 tensors with contiguous columns");
    const int M = static_cast<int>(ref.size(0));
    const int H = static_cast<int>(ref.size(1));
    TORCH_CHECK(H > 0 && H <= kMaxResidualHidden && (H % 8) == 0,
                "hidden size must be a positive multiple of 8 and <= 4608");
    if (M == 0) return;

    const c10::cuda::OptionalCUDAGuard device_guard(ref.device());
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();

    ResidualSourcePtrs srcs = {};
    for (int s = 0; s < num_sources; ++s) {
        const torch::Tensor& t = sources[s];
        TORCH_CHECK(t.is_cuda() && t.device() == ref.device() && t.dim() == 2 &&
                    t.size(0) == M && t.size(1) == H && t.scalar_type() == torch::kBFloat16 &&
                    t.stride(1) == 1 && (t.stride(0) % 8) == 0 &&
                    (reinterpret_cast<uintptr_t>(t.data_ptr()) % 16) == 0,
                    "all residual sources must be 16B-aligned BF16 [M, H]");
        srcs.ptr[s] = reinterpret_cast<const __nv_bfloat16*>(t.data_ptr());
        srcs.stride[s] = t.stride(0);
    }

    TORCH_CHECK(queries.is_cuda() && queries.device() == ref.device() && queries.is_contiguous() &&
                queries.scalar_type() == torch::kFloat32 && queries.dim() == 2 &&
                queries.size(0) == num_streams && queries.size(1) == H &&
                (reinterpret_cast<uintptr_t>(queries.data_ptr()) % 16) == 0,
                "queries must be 16B-aligned contiguous FP32 [STREAMS, H]");

    ResidualStreamPtrs strms = {};
    strms.queries = queries.data_ptr<float>();
    for (int k = 0; k < num_streams; ++k) {
        const torch::Tensor& out = outputs[k];
        const auto expected_dtype = mix_only ? torch::kFloat32 : torch::kBFloat16;
        TORCH_CHECK(out.is_cuda() && out.device() == ref.device() && out.is_contiguous() &&
                    out.scalar_type() == expected_dtype && out.dim() == 2 &&
                    out.size(0) == M && out.size(1) == H &&
                    (reinterpret_cast<uintptr_t>(out.data_ptr()) % 16) == 0,
                    "output stream shape/dtype/alignment mismatch");
        strms.outputs[k] = out.data_ptr();
        if (!mix_only) {
            const torch::Tensor& n = norms[k];
            TORCH_CHECK(n.is_cuda() && n.device() == ref.device() && n.is_contiguous() &&
                        n.scalar_type() == torch::kBFloat16 && n.dim() == 1 && n.size(0) == H &&
                        (reinterpret_cast<uintptr_t>(n.data_ptr()) % 16) == 0,
                        "norm weight must be 16B-aligned contiguous BF16 [H]");
            strms.norms[k] = reinterpret_cast<const __nv_bfloat16*>(n.data_ptr());
        }
    }

    const __nv_bfloat16* add_ptr = nullptr;
    int64_t add_stride = 0;
    const bool has_addend = addend.has_value();
    if (has_addend) {
        const torch::Tensor& a = *addend;
        TORCH_CHECK(a.is_cuda() && a.device() == ref.device() && a.dim() == 2 &&
                    a.size(0) == M && a.size(1) == H && a.scalar_type() == torch::kBFloat16 &&
                    a.stride(1) == 1 && (a.stride(0) % 8) == 0 &&
                    (reinterpret_cast<uintptr_t>(a.data_ptr()) % 16) == 0,
                    "addend must be 16B-aligned BF16 [M, H]");
        add_ptr = reinterpret_cast<const __nv_bfloat16*>(a.data_ptr());
        add_stride = a.stride(0);
    }

    const float eps_f = static_cast<float>(eps);
    if (mix_only) {
        if (num_streams == 1) launch_residual_by_shape<1, true>(stream, srcs, strms, add_ptr, add_stride, M, num_sources, has_addend, H, eps_f);
        else if (num_streams == 2) launch_residual_by_shape<2, true>(stream, srcs, strms, add_ptr, add_stride, M, num_sources, has_addend, H, eps_f);
        else launch_residual_by_shape<3, true>(stream, srcs, strms, add_ptr, add_stride, M, num_sources, has_addend, H, eps_f);
    } else {
        if (num_streams == 1) launch_residual_by_shape<1, false>(stream, srcs, strms, add_ptr, add_stride, M, num_sources, has_addend, H, eps_f);
        else if (num_streams == 2) launch_residual_by_shape<2, false>(stream, srcs, strms, add_ptr, add_stride, M, num_sources, has_addend, H, eps_f);
        else launch_residual_by_shape<3, false>(stream, srcs, strms, add_ptr, add_stride, M, num_sources, has_addend, H, eps_f);
    }
}

void launch_residual_mix_mxfp8_pdl(
    std::vector<torch::Tensor> sources,
    torch::Tensor queries,
    std::vector<torch::Tensor> norms,
    std::vector<torch::Tensor> bf16_rest_outputs,
    torch::Tensor aq0,
    torch::Tensor asf0,
    c10::optional<torch::Tensor> addend,
    double eps
) {
    const int num_sources = static_cast<int>(sources.size());
    const int num_streams = static_cast<int>(norms.size());
    TORCH_CHECK(num_sources >= 1 && num_sources <= kMaxResidualSources,
                "residual mix mxfp8 requires 1..9 sources");
    TORCH_CHECK(num_streams >= 1 && num_streams <= 3,
                "residual mix mxfp8 requires 1..3 streams");
    TORCH_CHECK(static_cast<int>(bf16_rest_outputs.size()) == num_streams - 1,
                "bf16_rest_outputs must hold num_streams - 1 tensors");

    const torch::Tensor& ref = sources[0];
    TORCH_CHECK(ref.is_cuda() && ref.dim() == 2 && ref.scalar_type() == torch::kBFloat16 && ref.stride(1) == 1,
                "sources must be 2D CUDA BF16 tensors with contiguous columns");
    const int M = static_cast<int>(ref.size(0));
    const int H = static_cast<int>(ref.size(1));
    TORCH_CHECK(M <= 64 && H > 0 && H <= kMaxResidualHidden && (H % 256) == 0,
                "residual mix mxfp8 requires M <= 64 and H % 256 == 0 <= 4608");
    if (M == 0) return;

    const c10::cuda::OptionalCUDAGuard device_guard(ref.device());
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();

    ResidualSourcePtrs srcs = {};
    for (int s = 0; s < num_sources; ++s) {
        const torch::Tensor& t = sources[s];
        TORCH_CHECK(t.is_cuda() && t.device() == ref.device() && t.dim() == 2 &&
                    t.size(0) == M && t.size(1) == H && t.scalar_type() == torch::kBFloat16 &&
                    t.stride(1) == 1 && (t.stride(0) % 8) == 0 &&
                    (reinterpret_cast<uintptr_t>(t.data_ptr()) % 16) == 0,
                    "all residual sources must be 16B-aligned BF16 [M, H]");
        srcs.ptr[s] = reinterpret_cast<const __nv_bfloat16*>(t.data_ptr());
        srcs.stride[s] = t.stride(0);
    }

    TORCH_CHECK(queries.is_cuda() && queries.device() == ref.device() && queries.is_contiguous() &&
                queries.scalar_type() == torch::kFloat32 && queries.dim() == 2 &&
                queries.size(0) == num_streams && queries.size(1) == H &&
                (reinterpret_cast<uintptr_t>(queries.data_ptr()) % 16) == 0,
                "queries must be 16B-aligned contiguous FP32 [STREAMS, H]");

    ResidualStreamPtrs strms = {};
    strms.queries = queries.data_ptr<float>();
    for (int k = 0; k < num_streams; ++k) {
        const torch::Tensor& n = norms[k];
        TORCH_CHECK(n.is_cuda() && n.device() == ref.device() && n.is_contiguous() &&
                    n.scalar_type() == torch::kBFloat16 && n.dim() == 1 && n.size(0) == H &&
                    (reinterpret_cast<uintptr_t>(n.data_ptr()) % 16) == 0,
                    "norm weight must be 16B-aligned contiguous BF16 [H]");
        strms.norms[k] = reinterpret_cast<const __nv_bfloat16*>(n.data_ptr());
        if (k >= 1) {
            const torch::Tensor& out = bf16_rest_outputs[k - 1];
            TORCH_CHECK(out.is_cuda() && out.device() == ref.device() && out.is_contiguous() &&
                        out.scalar_type() == torch::kBFloat16 && out.dim() == 2 &&
                        out.size(0) == M && out.size(1) == H &&
                        (reinterpret_cast<uintptr_t>(out.data_ptr()) % 16) == 0,
                        "rest output stream shape/dtype/alignment mismatch");
            strms.outputs[k] = out.data_ptr();
        }
    }

    TORCH_CHECK(aq0.is_cuda() && aq0.device() == ref.device() && aq0.is_contiguous() &&
                aq0.dim() == 2 && aq0.size(0) == M && aq0.size(1) == H &&
                aq0.element_size() == 1 && (reinterpret_cast<uintptr_t>(aq0.data_ptr()) % 8) == 0,
                "aq0 must be 8B-aligned contiguous 1-byte [M, H]");
    const int64_t need_sf = static_cast<int64_t>((M + 127) / 128) * (((H / 32) + 3) / 4) * 512;
    TORCH_CHECK(asf0.is_cuda() && asf0.device() == ref.device() && asf0.is_contiguous() &&
                asf0.scalar_type() == torch::kUInt8 && asf0.numel() >= need_sf,
                "asf0 must be contiguous uint8 covering SfLayout.layout_128x4");

    const __nv_bfloat16* add_ptr = nullptr;
    int64_t add_stride = 0;
    const bool has_addend = addend.has_value();
    if (has_addend) {
        const torch::Tensor& a = *addend;
        TORCH_CHECK(a.is_cuda() && a.device() == ref.device() && a.dim() == 2 &&
                    a.size(0) == M && a.size(1) == H && a.scalar_type() == torch::kBFloat16 &&
                    a.stride(1) == 1 && (a.stride(0) % 8) == 0 &&
                    (reinterpret_cast<uintptr_t>(a.data_ptr()) % 16) == 0,
                    "addend must be 16B-aligned BF16 [M, H]");
        add_ptr = reinterpret_cast<const __nv_bfloat16*>(a.data_ptr());
        add_stride = a.stride(0);
    }

    uint8_t* aq0_ptr = reinterpret_cast<uint8_t*>(aq0.data_ptr());
    uint8_t* asf0_ptr = asf0.data_ptr<uint8_t>();
    const float eps_f = static_cast<float>(eps);
    if (num_streams == 1) {
        dispatch_residual_cluster8<1, false, true>(
            stream, srcs, strms, add_ptr, add_stride, M, num_sources, has_addend, H, eps_f, aq0_ptr, asf0_ptr);
    } else if (num_streams == 2) {
        dispatch_residual_cluster8<2, false, true>(
            stream, srcs, strms, add_ptr, add_stride, M, num_sources, has_addend, H, eps_f, aq0_ptr, asf0_ptr);
    } else {
        dispatch_residual_cluster8<3, false, true>(
            stream, srcs, strms, add_ptr, add_stride, M, num_sources, has_addend, H, eps_f, aq0_ptr, asf0_ptr);
    }
}

template <bool DYNAMIC, bool WEIGHT_BF16, bool HAS_ADD0, bool HAS_ADD1>
void dispatch_conv_forward(
    cudaStream_t stream,
    dim3 grid,
    dim3 block,
    const __nv_bfloat16* x_ptr,
    const void* w_ptr,
    const __nv_bfloat16* dyn_ptr,
    const __nv_bfloat16* hist_ptr,
    IdxPtr reqs,
    IdxPtr pos,
    IdxPtr qstarts,
    IdxPtr slots,
    __nv_bfloat16* y_ptr,
    __nv_bfloat16* prev_ptr,
    const __nv_bfloat16* add0_ptr,
    const __nv_bfloat16* add1_ptr,
    int tokens, int seqs, int channels, int width,
    int64_t xs, int64_t ws0, int64_t ws1,
    int64_t ds0, int64_t ds1, int64_t ds2,
    int64_t hs0, int64_t hs1, int group, float scale
) {
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = grid;
    cfg.blockDim = block;
    cfg.dynamicSmemBytes = 0u;
    cfg.stream = stream;
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = attr;
    cfg.numAttrs = 1;

    cudaError_t err = cudaLaunchKernelEx(
        &cfg,
        sm103_causal_conv_forward_pdl_kernel<DYNAMIC, WEIGHT_BF16, HAS_ADD0, HAS_ADD1>,
        x_ptr, w_ptr, dyn_ptr, hist_ptr, reqs, pos, qstarts, slots, y_ptr, prev_ptr,
        add0_ptr, add1_ptr, tokens, seqs, channels, width,
        xs, ws0, ws1, ds0, ds1, ds2, hs0, hs1, group, scale
    );
    TORCH_CHECK(err == cudaSuccess, "sm103_causal_conv_forward_pdl failed: ", cudaGetErrorString(err));
}

template <bool DYNAMIC, bool WEIGHT_BF16, bool HAS_ADD0, bool HAS_ADD1>
void dispatch_conv_forward_decode(
    cudaStream_t stream,
    dim3 grid,
    dim3 block,
    const __nv_bfloat16* x_ptr,
    const void* w_ptr,
    const __nv_bfloat16* dyn_ptr,
    __nv_bfloat16* hist_ptr,
    IdxPtr starts,
    IdxPtr qstarts,
    IdxPtr slots,
    IdxPtr lengths,
    __nv_bfloat16* y_ptr,
    const __nv_bfloat16* add0_ptr,
    const __nv_bfloat16* add1_ptr,
    int tokens, int seqs, int channels, int width,
    int64_t xs, int64_t ws0, int64_t ws1,
    int64_t ds0, int64_t ds1, int64_t ds2,
    int64_t hs0, int64_t hs1, int group, float scale
) {
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = grid;
    cfg.blockDim = block;
    cfg.dynamicSmemBytes = 0u;
    cfg.stream = stream;
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = attr;
    cfg.numAttrs = 1;

    cudaError_t err;
    if (width == 4) {
        err = cudaLaunchKernelEx(
            &cfg,
            sm103_causal_conv_forward_commit_decode_pdl_kernel<DYNAMIC, WEIGHT_BF16, HAS_ADD0, HAS_ADD1, 4>,
            x_ptr, w_ptr, dyn_ptr, hist_ptr, starts, qstarts, slots, lengths, y_ptr,
            add0_ptr, add1_ptr, tokens, seqs, channels, width,
            xs, ws0, ws1, ds0, ds1, ds2, hs0, hs1, group, scale
        );
    } else {
        err = cudaLaunchKernelEx(
            &cfg,
            sm103_causal_conv_forward_commit_decode_pdl_kernel<DYNAMIC, WEIGHT_BF16, HAS_ADD0, HAS_ADD1, 0>,
            x_ptr, w_ptr, dyn_ptr, hist_ptr, starts, qstarts, slots, lengths, y_ptr,
            add0_ptr, add1_ptr, tokens, seqs, channels, width,
            xs, ws0, ws1, ds0, ds1, ds2, hs0, hs1, group, scale
        );
    }
    TORCH_CHECK(err == cudaSuccess, "sm103_causal_conv_forward_commit_decode_pdl failed: ", cudaGetErrorString(err));
}

template <bool WEIGHT_BF16, bool HAS_ADD0, bool HAS_ADD1>
void dispatch_conv_forward_tiled4(
    cudaStream_t stream,
    const __nv_bfloat16* x_ptr,
    const void* w_ptr,
    const __nv_bfloat16* hist_ptr,
    IdxPtr reqs,
    IdxPtr pos,
    IdxPtr qstarts,
    IdxPtr slots,
    __nv_bfloat16* y_ptr,
    __nv_bfloat16* prev_ptr,
    const __nv_bfloat16* add0_ptr,
    const __nv_bfloat16* add1_ptr,
    int tokens, int seqs, int channels,
    int64_t xs, int64_t ws0, int64_t ws1,
    int64_t hs0, int64_t hs1, float scale
) {
    constexpr int kTileT = 32;
    constexpr int kThreads = 256;
    constexpr int kBlockCh = kThreads * 4;
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(static_cast<unsigned int>((tokens + kTileT - 1) / kTileT),
                       static_cast<unsigned int>((channels + kBlockCh - 1) / kBlockCh), 1u);
    cfg.blockDim = dim3(static_cast<unsigned int>(kThreads), 1u, 1u);
    cfg.dynamicSmemBytes = 0u;
    cfg.stream = stream;
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = attr;
    cfg.numAttrs = 1;

    cudaError_t err = cudaLaunchKernelEx(
        &cfg,
        sm103_causal_conv_forward_tiled4_pdl_kernel<WEIGHT_BF16, HAS_ADD0, HAS_ADD1>,
        x_ptr, w_ptr, hist_ptr, reqs, pos, qstarts, slots, y_ptr, prev_ptr,
        add0_ptr, add1_ptr, tokens, seqs, channels, xs, ws0, ws1, hs0, hs1, scale
    );
    TORCH_CHECK(err == cudaSuccess, "sm103_causal_conv_forward_tiled4_pdl failed: ", cudaGetErrorString(err));
}

void launch_causal_conv_forward_pdl(
    torch::Tensor x,
    torch::Tensor weight,
    c10::optional<torch::Tensor> dynamic,
    torch::Tensor history,
    torch::Tensor requests,
    torch::Tensor positions,
    torch::Tensor query_start_loc,
    torch::Tensor state_rows,
    torch::Tensor out,
    torch::Tensor previous,
    c10::optional<torch::Tensor> addend0,
    c10::optional<torch::Tensor> addend1,
    int group,
    double scale
) {
    const int tokens = static_cast<int>(x.size(0));
    const int seqs = static_cast<int>(state_rows.numel());
    const int channels = static_cast<int>(history.size(2));
    const int width = static_cast<int>(history.size(1)) + 1;
    const int max_rows = std::max(tokens, seqs);
    if (max_rows == 0 || channels == 0) return;

    const bool is_dynamic = dynamic.has_value();
    const bool weight_bf16 = (weight.scalar_type() == torch::kBFloat16);
    const bool has_add0 = addend0.has_value();
    const bool has_add1 = addend1.has_value();
    TORCH_CHECK(!has_add1 || has_add0, "addend1 requires addend0");
    TORCH_CHECK((channels % 8) == 0 && (!is_dynamic || (group % 8) == 0),
                "channels and dynamic group must be multiples of 8");

    const c10::cuda::OptionalCUDAGuard device_guard(x.device());
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();

    const auto* x_ptr = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
    const void* w_ptr = weight.data_ptr();
    const auto* dyn_ptr = is_dynamic ? reinterpret_cast<const __nv_bfloat16*>(dynamic->data_ptr()) : nullptr;
    const auto* hist_ptr = reinterpret_cast<const __nv_bfloat16*>(history.data_ptr());
    auto* y_ptr = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
    auto* prev_ptr = reinterpret_cast<__nv_bfloat16*>(previous.data_ptr());
    const auto* add0_ptr = has_add0 ? reinterpret_cast<const __nv_bfloat16*>(addend0->data_ptr()) : nullptr;
    const auto* add1_ptr = has_add1 ? reinterpret_cast<const __nv_bfloat16*>(addend1->data_ptr()) : nullptr;

    const IdxPtr reqs = make_idx_ptr(requests);
    const IdxPtr pos = make_idx_ptr(positions);
    const IdxPtr qstarts = make_idx_ptr(query_start_loc);
    const IdxPtr slots = make_idx_ptr(state_rows);

    const float scale_f = static_cast<float>(scale);

    // Fast 64-token register-tiled sliding window for static width-4 prefill (tokens >= 64)
    if (!is_dynamic && width == 4 && tokens >= 64) {
        #define DISPATCH_TILED4(WBF16, A0, A1) \
            dispatch_conv_forward_tiled4<WBF16, A0, A1>( \
                stream, x_ptr, w_ptr, hist_ptr, reqs, pos, qstarts, slots, \
                y_ptr, prev_ptr, add0_ptr, add1_ptr, tokens, seqs, channels, \
                x.stride(0), weight.stride(0), weight.stride(1), \
                history.stride(0), history.stride(1), scale_f)
        if (!weight_bf16) {
            if (!has_add0) DISPATCH_TILED4(false, false, false);
            else if (!has_add1) DISPATCH_TILED4(false, true, false);
            else DISPATCH_TILED4(false, true, true);
        } else {
            if (!has_add0) DISPATCH_TILED4(true, false, false);
            else if (!has_add1) DISPATCH_TILED4(true, true, false);
            else DISPATCH_TILED4(true, true, true);
        }
        #undef DISPATCH_TILED4
        return;
    }

    const int block_threads = (max_rows <= 64) ? 32 : 128;
    const int block_ch = block_threads * 8;
    const dim3 grid(static_cast<unsigned int>(max_rows),
                    static_cast<unsigned int>((channels + block_ch - 1) / block_ch), 1u);
    const dim3 block(static_cast<unsigned int>(block_threads), 1u, 1u);

    const int64_t ds0 = is_dynamic ? dynamic->stride(0) : 0;
    const int64_t ds1 = is_dynamic ? dynamic->stride(1) : 0;
    const int64_t ds2 = is_dynamic ? dynamic->stride(2) : 0;

    #define DISPATCH_FWD(DYN, WBF16, A0, A1) \
        dispatch_conv_forward<DYN, WBF16, A0, A1>( \
            stream, grid, block, x_ptr, w_ptr, dyn_ptr, hist_ptr, reqs, pos, qstarts, slots, \
            y_ptr, prev_ptr, add0_ptr, add1_ptr, tokens, seqs, channels, width, \
            x.stride(0), weight.stride(0), weight.stride(1), ds0, ds1, ds2, \
            history.stride(0), history.stride(1), group, scale_f)

    if (!is_dynamic && !weight_bf16) {
        if (!has_add0) DISPATCH_FWD(false, false, false, false);
        else if (!has_add1) DISPATCH_FWD(false, false, true, false);
        else DISPATCH_FWD(false, false, true, true);
    } else if (!is_dynamic && weight_bf16) {
        if (!has_add0) DISPATCH_FWD(false, true, false, false);
        else if (!has_add1) DISPATCH_FWD(false, true, true, false);
        else DISPATCH_FWD(false, true, true, true);
    } else if (is_dynamic && !weight_bf16) {
        if (!has_add0) DISPATCH_FWD(true, false, false, false);
        else if (!has_add1) DISPATCH_FWD(true, false, true, false);
        else DISPATCH_FWD(true, false, true, true);
    } else {
        if (!has_add0) DISPATCH_FWD(true, true, false, false);
        else if (!has_add1) DISPATCH_FWD(true, true, true, false);
        else DISPATCH_FWD(true, true, true, true);
    }
    #undef DISPATCH_FWD
}

void launch_causal_conv_forward_commit_decode_pdl(
    torch::Tensor x,
    torch::Tensor weight,
    c10::optional<torch::Tensor> dynamic,
    torch::Tensor history,
    torch::Tensor starts,
    torch::Tensor query_start_loc,
    torch::Tensor state_rows,
    torch::Tensor lengths,
    torch::Tensor out,
    c10::optional<torch::Tensor> addend0,
    c10::optional<torch::Tensor> addend1,
    int group,
    double scale
) {
    const int tokens = static_cast<int>(x.size(0));
    const int seqs = static_cast<int>(state_rows.numel());
    const int channels = static_cast<int>(history.size(2));
    const int width = static_cast<int>(history.size(1)) + 1;
    TORCH_CHECK(width >= 2 && width <= kMaxConvWidth, "decode conv requires 2 <= width <= 8");
    if (seqs == 0 || channels == 0) return;

    const bool is_dynamic = dynamic.has_value();
    const bool weight_bf16 = (weight.scalar_type() == torch::kBFloat16);
    const bool has_add0 = addend0.has_value();
    const bool has_add1 = addend1.has_value();
    TORCH_CHECK(!has_add1 || has_add0, "addend1 requires addend0");
    TORCH_CHECK((channels % 8) == 0 && (!is_dynamic || (group % 8) == 0),
                "channels and dynamic group must be multiples of 8");

    const c10::cuda::OptionalCUDAGuard device_guard(x.device());
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();

    const int block_threads = (seqs <= 64) ? 32 : 128;
    const int block_ch = block_threads * 8;
    const dim3 grid(static_cast<unsigned int>(seqs),
                    static_cast<unsigned int>((channels + block_ch - 1) / block_ch), 1u);
    const dim3 block(static_cast<unsigned int>(block_threads), 1u, 1u);

    const auto* x_ptr = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
    const void* w_ptr = weight.data_ptr();
    const auto* dyn_ptr = is_dynamic ? reinterpret_cast<const __nv_bfloat16*>(dynamic->data_ptr()) : nullptr;
    auto* hist_ptr = reinterpret_cast<__nv_bfloat16*>(history.data_ptr());
    auto* y_ptr = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
    const auto* add0_ptr = has_add0 ? reinterpret_cast<const __nv_bfloat16*>(addend0->data_ptr()) : nullptr;
    const auto* add1_ptr = has_add1 ? reinterpret_cast<const __nv_bfloat16*>(addend1->data_ptr()) : nullptr;

    const IdxPtr s_idx = make_idx_ptr(starts);
    const IdxPtr qstarts = make_idx_ptr(query_start_loc);
    const IdxPtr slots = make_idx_ptr(state_rows);
    const IdxPtr lens = make_idx_ptr(lengths);

    const int64_t ds0 = is_dynamic ? dynamic->stride(0) : 0;
    const int64_t ds1 = is_dynamic ? dynamic->stride(1) : 0;
    const int64_t ds2 = is_dynamic ? dynamic->stride(2) : 0;
    const float scale_f = static_cast<float>(scale);

    #define DISPATCH_DEC(DYN, WBF16, A0, A1) \
        dispatch_conv_forward_decode<DYN, WBF16, A0, A1>( \
            stream, grid, block, x_ptr, w_ptr, dyn_ptr, hist_ptr, s_idx, qstarts, slots, lens, \
            y_ptr, add0_ptr, add1_ptr, tokens, seqs, channels, width, \
            x.stride(0), weight.stride(0), weight.stride(1), ds0, ds1, ds2, \
            history.stride(0), history.stride(1), group, scale_f)

    if (!is_dynamic && !weight_bf16) {
        if (!has_add0) DISPATCH_DEC(false, false, false, false);
        else if (!has_add1) DISPATCH_DEC(false, false, true, false);
        else DISPATCH_DEC(false, false, true, true);
    } else if (!is_dynamic && weight_bf16) {
        if (!has_add0) DISPATCH_DEC(false, true, false, false);
        else if (!has_add1) DISPATCH_DEC(false, true, true, false);
        else DISPATCH_DEC(false, true, true, true);
    } else if (is_dynamic && !weight_bf16) {
        if (!has_add0) DISPATCH_DEC(true, false, false, false);
        else if (!has_add1) DISPATCH_DEC(true, false, true, false);
        else DISPATCH_DEC(true, false, true, true);
    } else {
        if (!has_add0) DISPATCH_DEC(true, true, false, false);
        else if (!has_add1) DISPATCH_DEC(true, true, true, false);
        else DISPATCH_DEC(true, true, true, true);
    }
    #undef DISPATCH_DEC
}

void launch_causal_conv_commit_pdl(
    torch::Tensor previous,
    torch::Tensor x,
    torch::Tensor starts,
    torch::Tensor query_start_loc,
    torch::Tensor state_rows,
    torch::Tensor counts,
    torch::Tensor history
) {
    const int tokens = static_cast<int>(x.size(0));
    const int seqs = static_cast<int>(counts.numel());
    const int channels = static_cast<int>(history.size(2));
    const int length = static_cast<int>(history.size(1));
    if (seqs == 0 || channels == 0 || length == 0) return;

    TORCH_CHECK((channels % 8) == 0, "channels must be a multiple of 8");
    const c10::cuda::OptionalCUDAGuard device_guard(x.device());
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();

    const int block_threads = (seqs <= 64) ? 32 : 128;
    const int block_ch = block_threads * 8;
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(static_cast<unsigned int>(seqs),
                       static_cast<unsigned int>((channels + block_ch - 1) / block_ch), 1u);
    cfg.blockDim = dim3(static_cast<unsigned int>(block_threads), 1u, 1u);
    cfg.dynamicSmemBytes = 0u;
    cfg.stream = stream;
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = attr;
    cfg.numAttrs = 1;

    cudaError_t err = cudaLaunchKernelEx(
        &cfg,
        sm103_causal_conv_commit_pdl_kernel,
        reinterpret_cast<const __nv_bfloat16*>(previous.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
        make_idx_ptr(starts),
        make_idx_ptr(query_start_loc),
        make_idx_ptr(state_rows),
        make_idx_ptr(counts),
        reinterpret_cast<__nv_bfloat16*>(history.data_ptr()),
        tokens, channels, length, x.stride(0), history.stride(0), history.stride(1)
    );
    TORCH_CHECK(err == cudaSuccess, "sm103_causal_conv_commit_pdl failed: ", cudaGetErrorString(err));
}

void launch_causal_conv_batched_commit_pdl(
    torch::Tensor static_descs,
    std::vector<torch::Tensor> previous_list,
    std::vector<torch::Tensor> x_list,
    torch::Tensor starts,
    torch::Tensor query_start_loc,
    torch::Tensor state_rows,
    torch::Tensor counts,
    int tokens,
    int length
) {
    const int total_items = static_cast<int>(previous_list.size());
    TORCH_CHECK(total_items > 0 && static_cast<int>(x_list.size()) == total_items,
                "batched commit requires matching non-empty previous and x lists");
    TORCH_CHECK(static_descs.is_cuda() && static_descs.is_contiguous() &&
                static_descs.scalar_type() == torch::kInt64 &&
                static_descs.dim() == 2 && static_descs.size(0) == total_items &&
                static_descs.size(1) == 3,
                "static_descs must be contiguous CUDA int64 [num_items, 3]");

    const int seqs = static_cast<int>(counts.numel());
    if (seqs == 0 || length == 0) return;

    const c10::cuda::OptionalCUDAGuard device_guard(starts.device());
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();

    const IdxPtr s_idx = make_idx_ptr(starts);
    const IdxPtr qstarts = make_idx_ptr(query_start_loc);
    const IdxPtr slots = make_idx_ptr(state_rows);
    const IdxPtr cnts = make_idx_ptr(counts);
    const auto* base_descs = reinterpret_cast<const BatchedCommitStaticDesc*>(static_descs.data_ptr());

    for (int offset = 0; offset < total_items; offset += kMaxBatchedPersistentCommits) {
        const int chunk = std::min(kMaxBatchedPersistentCommits, total_items - offset);
        BatchedCommitDynamicArgs args = {};
        for (int i = 0; i < chunk; ++i) {
            const torch::Tensor& p = previous_list[offset + i];
            const torch::Tensor& x = x_list[offset + i];
            TORCH_CHECK(p.is_cuda() && p.is_contiguous() && p.scalar_type() == torch::kBFloat16 &&
                        (reinterpret_cast<uintptr_t>(p.data_ptr()) % 16) == 0,
                        "batched commit previous must be 16B-aligned contiguous BF16");
            TORCH_CHECK(x.is_cuda() && x.scalar_type() == torch::kBFloat16 &&
                        x.stride(1) == 1 && (x.stride(0) % 8) == 0 &&
                        (reinterpret_cast<uintptr_t>(x.data_ptr()) % 16) == 0,
                        "batched commit x must be 16B-aligned BF16");
            args.prev_ptrs[i] = reinterpret_cast<uint64_t>(p.data_ptr());
            args.x_ptrs[i] = reinterpret_cast<uint64_t>(x.data_ptr());
            args.x_strides[i] = static_cast<uint32_t>(x.stride(0));
        }

        cudaLaunchConfig_t cfg = {};
        cfg.gridDim = dim3(static_cast<unsigned int>(chunk), static_cast<unsigned int>(seqs), 1u);
        cfg.blockDim = dim3(256u, 1u, 1u);
        cfg.dynamicSmemBytes = 0u;
        cfg.stream = stream;
        cudaLaunchAttribute attr[1];
        attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attr[0].val.programmaticStreamSerializationAllowed = 1;
        cfg.attrs = attr;
        cfg.numAttrs = 1;

        cudaError_t err = cudaLaunchKernelEx(
            &cfg,
            sm103_causal_conv_batched_commit_pdl_kernel,
            base_descs + offset,
            args,
            s_idx, qstarts, slots, cnts,
            tokens, length, chunk
        );
        TORCH_CHECK(err == cudaSuccess, "sm103_causal_conv_batched_commit_pdl failed: ", cudaGetErrorString(err));
    }
}

void launch_causal_conv_batched_commit_stateless_pdl(
    std::vector<torch::Tensor> previous_list,
    std::vector<torch::Tensor> x_list,
    std::vector<torch::Tensor> history_list,
    torch::Tensor starts,
    torch::Tensor query_start_loc,
    torch::Tensor state_rows,
    torch::Tensor counts,
    int tokens,
    int length
) {
    const int total_items = static_cast<int>(previous_list.size());
    TORCH_CHECK(total_items > 0 && static_cast<int>(x_list.size()) == total_items &&
                static_cast<int>(history_list.size()) == total_items,
                "stateless batched commit requires matching non-empty lists");
    const int seqs = static_cast<int>(counts.numel());
    if (seqs == 0 || length == 0) return;

    const c10::cuda::OptionalCUDAGuard device_guard(starts.device());
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();

    const IdxPtr s_idx = make_idx_ptr(starts);
    const IdxPtr qstarts = make_idx_ptr(query_start_loc);
    const IdxPtr slots = make_idx_ptr(state_rows);
    const IdxPtr cnts = make_idx_ptr(counts);

    for (int offset = 0; offset < total_items; offset += kMaxBatchedStatelessCommits) {
        const int chunk = std::min(kMaxBatchedStatelessCommits, total_items - offset);
        BatchedCommitStatelessArgs args = {};
        for (int i = 0; i < chunk; ++i) {
            const torch::Tensor& p = previous_list[offset + i];
            const torch::Tensor& x = x_list[offset + i];
            const torch::Tensor& h = history_list[offset + i];
            const int channels = static_cast<int>(h.size(2));
            TORCH_CHECK((channels % 8) == 0 &&
                        p.is_cuda() && p.is_contiguous() && p.scalar_type() == torch::kBFloat16 &&
                        (reinterpret_cast<uintptr_t>(p.data_ptr()) % 16) == 0 &&
                        x.is_cuda() && x.scalar_type() == torch::kBFloat16 && x.stride(1) == 1 &&
                        (x.stride(0) % 8) == 0 && (reinterpret_cast<uintptr_t>(x.data_ptr()) % 16) == 0 &&
                        h.is_cuda() && h.scalar_type() == torch::kBFloat16 && h.stride(2) == 1 &&
                        (h.stride(0) % 8) == 0 && (h.stride(1) % 8) == 0 &&
                        (reinterpret_cast<uintptr_t>(h.data_ptr()) % 16) == 0,
                        "stateless batched commit tensors must be 16B-aligned BF16");
            args.entries[i] = StatelessCommitEntry{
                reinterpret_cast<uint64_t>(p.data_ptr()),
                reinterpret_cast<uint64_t>(x.data_ptr()),
                reinterpret_cast<uint64_t>(h.data_ptr()),
                static_cast<uint32_t>(channels),
                static_cast<uint32_t>(x.stride(0)),
                static_cast<uint32_t>(h.stride(0)),
                static_cast<uint32_t>(h.stride(1)),
            };
        }

        cudaLaunchConfig_t cfg = {};
        cfg.gridDim = dim3(static_cast<unsigned int>(chunk), static_cast<unsigned int>(seqs), 1u);
        cfg.blockDim = dim3(256u, 1u, 1u);
        cfg.dynamicSmemBytes = 0u;
        cfg.stream = stream;
        cudaLaunchAttribute attr[1];
        attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attr[0].val.programmaticStreamSerializationAllowed = 1;
        cfg.attrs = attr;
        cfg.numAttrs = 1;

        cudaError_t err = cudaLaunchKernelEx(
            &cfg,
            sm103_causal_conv_batched_commit_stateless_pdl_kernel,
            args,
            s_idx, qstarts, slots, cnts,
            tokens, length, chunk
        );
        TORCH_CHECK(err == cudaSuccess, "sm103_causal_conv_batched_commit_stateless_pdl failed: ", cudaGetErrorString(err));
    }
}

// ---------------------------------------------------------------------------
// 5. Fused Speculative Decode Metadata, Validation, Draft RNG, Commit & SaveHidden
// ---------------------------------------------------------------------------

constexpr int kMaxFusedRows = 64;
constexpr int kMaxFusedSlots = 64;
constexpr int kMaxFusedWidth = 16;

__global__ void sm103_fused_metadata_pack_pdl_kernel(
    const int64_t* __restrict__ starts,
    IdxPtr lengths,
    const int64_t* __restrict__ state_rows,
    const int32_t* __restrict__ pages,
    int64_t pages_stride0,
    const int64_t* __restrict__ tokens,
    IdxPtr live_rows,
    const int64_t* __restrict__ rotary_offset,  // nullable
    int64_t* __restrict__ out_token_ids,
    int64_t* __restrict__ out_sample_indices,
    int32_t* __restrict__ out_query_start_loc,
    int64_t* __restrict__ out_state_rows,
    int64_t* __restrict__ out_starts,
    int32_t* __restrict__ out_lengths,
    int64_t* __restrict__ out_requests,
    int64_t* __restrict__ out_positions,
    int32_t* __restrict__ out_page_table,
    int32_t* __restrict__ out_token_page_table,  // nullable when rows == 1
    int32_t* __restrict__ out_live_counts,
    int64_t* __restrict__ out_rotary_positions,  // nullable
    int rows,
    int width,
    int blocks,
    int token_capacity,
    int sample_count
) {
    __shared__ int32_t s_ends[kMaxFusedRows];
    __shared__ int32_t s_begins[kMaxFusedRows];
    __shared__ int32_t s_lens[kMaxFusedRows];

    pdl_wait();

    const int tid = static_cast<int>(threadIdx.x);
    if (tid == 0) {
        int32_t acc = 0;
        for (int r = 0; r < rows; ++r) {
            const int32_t len = static_cast<int32_t>(lengths.load(r));
            s_lens[r] = len;
            s_begins[r] = acc;
            acc += len;
            s_ends[r] = acc;
        }
    }
    __syncthreads();

    const int32_t total = s_ends[rows - 1];
    const int bid = static_cast<int>(blockIdx.x);

    if (bid == 0) {
        if (tid == 0) {
            out_query_start_loc[0] = 0;
            out_live_counts[0] = total;
            const int32_t lr = static_cast<int32_t>(live_rows.load(0));
            out_live_counts[1] = (lr < 0) ? 0 : ((lr > rows) ? rows : lr);
        }
        if (tid < rows) {
            const int32_t len = s_lens[tid];
            out_query_start_loc[tid + 1] = s_ends[tid];
            out_starts[tid] = starts[tid];
            out_lengths[tid] = len;
            out_state_rows[tid] = (len > 0) ? state_rows[tid] : 0LL;
        }
        const int total_toks = rows * width;
        for (int off = tid; off < token_capacity; off += static_cast<int>(blockDim.x)) {
            int req = 0;
            for (int r = 0; r < rows; ++r) {
                if (off >= s_ends[r]) req++;
            }
            if (req >= rows) req = rows - 1;
            const int32_t col = off - s_begins[req];
            const bool live = (off < total);
            int idx = req * width + col;
            if (idx < 0) idx = 0;
            if (idx >= total_toks) idx = total_toks - 1;
            out_requests[off] = static_cast<int64_t>(req);
            const int64_t pos = live ? (starts[req] + static_cast<int64_t>(col)) : -1LL;
            out_positions[off] = pos;
            out_token_ids[off] = live ? tokens[idx] : 0LL;
            if (out_rotary_positions != nullptr) {
                out_rotary_positions[off] = (pos >= 0) ? (pos + rotary_offset[req]) : -1LL;
            }
        }
        const int spr = sample_count / rows;
        for (int s = tid; s < sample_count; s += static_cast<int>(blockDim.x)) {
            const int r = s / spr;
            const int c = s - r * spr;
            int val = s_begins[r] + c;
            if (val < 0) val = 0;
            if (val >= token_capacity) val = token_capacity - 1;
            out_sample_indices[s] = static_cast<int64_t>(val);
        }
    }

    // Copy pages[r, :] -> out_page_table[r, :] (CTAs 0..rows-1) and
    // pages[req(off), :] -> out_token_page_table[off, :] (CTAs rows..rows+token_capacity-1 when rows > 1).
    if (bid < rows) {
        const int32_t* src = pages + static_cast<int64_t>(bid) * pages_stride0;
        int32_t* dst = out_page_table + static_cast<int64_t>(bid) * blocks;
        const bool vec4 = ((blocks & 3) == 0) &&
                          ((reinterpret_cast<uintptr_t>(src) & 15u) == 0u) &&
                          ((reinterpret_cast<uintptr_t>(dst) & 15u) == 0u);
        if (vec4) {
            const int vblocks = blocks >> 2;
            const uint4* src4 = reinterpret_cast<const uint4*>(src);
            uint4* dst4 = reinterpret_cast<uint4*>(dst);
            for (int i = tid; i < vblocks; i += static_cast<int>(blockDim.x)) {
                dst4[i] = src4[i];
            }
        } else {
            for (int i = tid; i < blocks; i += static_cast<int>(blockDim.x)) {
                dst[i] = src[i];
            }
        }
    } else if (rows > 1 && out_token_page_table != nullptr) {
        const int off = bid - rows;
        if (off < token_capacity) {
            int req = 0;
            for (int r = 0; r < rows; ++r) {
                if (off >= s_ends[r]) req++;
            }
            if (req >= rows) req = rows - 1;
            const int32_t* src = pages + static_cast<int64_t>(req) * pages_stride0;
            int32_t* dst = out_token_page_table + static_cast<int64_t>(off) * blocks;
            const bool vec4 = ((blocks & 3) == 0) &&
                              ((reinterpret_cast<uintptr_t>(src) & 15u) == 0u) &&
                              ((reinterpret_cast<uintptr_t>(dst) & 15u) == 0u);
            if (vec4) {
                const int vblocks = blocks >> 2;
                const uint4* src4 = reinterpret_cast<const uint4*>(src);
                uint4* dst4 = reinterpret_cast<uint4*>(dst);
                for (int i = tid; i < vblocks; i += static_cast<int>(blockDim.x)) {
                    dst4[i] = src4[i];
                }
            } else {
                for (int i = tid; i < blocks; i += static_cast<int>(blockDim.x)) {
                    dst[i] = src[i];
                }
            }
        }
    }

    pdl_launch_dependents();
}

__global__ void sm103_fused_decode_propose_setup_pdl_kernel(
    const int32_t* __restrict__ row_slot_ids,
    const int64_t* __restrict__ row_generations,
    const int32_t* __restrict__ live_rows,
    const int32_t* __restrict__ query_lengths,
    const int32_t* __restrict__ page_tables,
    int64_t page_tables_stride0,
    const int64_t* __restrict__ request_state_rows,
    int64_t state_rows_stride0,
    const int64_t* __restrict__ r_generation,
    int32_t* __restrict__ r_status,
    int32_t* __restrict__ r_error_code,
    const int64_t* __restrict__ r_consumed,
    int64_t consumed_stride,
    const int64_t* __restrict__ r_pending,
    const int64_t* __restrict__ r_seed,
    const int64_t* __restrict__ owner_generation,
    const int64_t* __restrict__ owner_offset,
    const bool* __restrict__ allowed,  // nullable
    bool* __restrict__ out_active,
    int64_t* __restrict__ out_before,
    int32_t* __restrict__ out_limits,
    int64_t* __restrict__ out_states,
    int64_t* __restrict__ out_candidates,
    int64_t* __restrict__ out_drafts,
    bool* __restrict__ out_valid,
    int64_t* __restrict__ out_base_offset,
    int64_t* __restrict__ out_seed,
    int64_t* __restrict__ out_sampled,
    int64_t* __restrict__ out_draft_inputs,   // nullable
    int32_t* __restrict__ out_draft_lengths,  // nullable
    int64_t* __restrict__ out_markov_token,   // nullable
    int rows,
    int capacity,
    int blocks,
    int width,
    int block_size,
    int target_token_capacity,
    int page_tokens,
    IdxPtr memory_capacity,
    int vocab_size,
    int64_t noise_token
) {
    __shared__ int32_t s_slot[kMaxFusedRows];
    __shared__ int32_t s_safe[kMaxFusedRows];
    __shared__ int32_t s_len[kMaxFusedRows];
    __shared__ bool s_resident[kMaxFusedRows];
    __shared__ bool s_present[kMaxFusedRows];
    __shared__ bool s_pages_ok[kMaxFusedRows];
    __shared__ int32_t s_need_pages[kMaxFusedRows];
    __shared__ bool s_bad[kMaxFusedRows];
    __shared__ int32_t s_offered_sum;

    pdl_wait();

    const int tid = static_cast<int>(threadIdx.x);
    const int32_t live_cnt = live_rows[0];
    const int64_t max_state_rows = memory_capacity.load(0);
    const int64_t max_pages = memory_capacity.load(1);

    if (tid < rows) {
        const int32_t sl = row_slot_ids[tid];
        const int32_t sf = (sl < 0) ? 0 : ((sl >= capacity) ? (capacity - 1) : sl);
        const bool res = (tid < live_cnt) && (sl >= 0) && (sl < capacity) &&
                         (row_generations[tid] == r_generation[sf]);
        const int32_t ln = query_lengths[tid];
        const bool pres = res && (r_status[sf] == 1);
        const int64_t pos = r_consumed[static_cast<int64_t>(sf) * consumed_stride];
        const int64_t end = pos + static_cast<int64_t>(ln);
        int64_t need = (end > 0) ? ((end + page_tokens - 1) / page_tokens) : 0;
        if (need > blocks) need = blocks;
        s_slot[tid] = sl;
        s_safe[tid] = sf;
        s_len[tid] = ln;
        s_resident[tid] = res;
        s_present[tid] = pres;
        s_need_pages[tid] = static_cast<int32_t>(need);
        s_pages_ok[tid] = true;
    }
    __syncthreads();

    // Parallel page table bounds check across all 256 threads.
    for (int r = 0; r < rows; ++r) {
        if (!s_present[r]) continue;
        const int need = s_need_pages[r];
        const int32_t* pt = page_tables + static_cast<int64_t>(s_safe[r]) * page_tables_stride0;
        bool ok = true;
        for (int p = tid; p < need; p += static_cast<int>(blockDim.x)) {
            const int32_t pg = pt[p];
            if (pg < 0 || pg >= max_pages) {
                ok = false;
                break;
            }
        }
        if (!ok) s_pages_ok[r] = false;
    }
    if (tid == 0) {
        int32_t sum = 0;
        for (int r = 0; r < rows; ++r) {
            if (s_present[r] && s_len[r] > 0 && s_len[r] <= width) sum += s_len[r];
        }
        s_offered_sum = sum;
    }
    __syncthreads();

    if (tid < rows) {
        const int32_t sl = s_slot[tid];
        const int32_t sf = s_safe[tid];
        const int32_t ln = s_len[tid];
        int dup_cnt = 0;
        if (s_resident[tid]) {
            for (int j = 0; j < rows; ++j) {
                if (s_resident[j] && s_slot[j] == sl) dup_cnt++;
            }
        }
        const int64_t pos = r_consumed[static_cast<int64_t>(sf) * consumed_stride];
        const int64_t end = pos + static_cast<int64_t>(ln);
        const int64_t st = request_state_rows[static_cast<int64_t>(sf) * state_rows_stride0];
        const int64_t pend = r_pending[sf];
        bool valid = (dup_cnt <= 1) && (live_cnt <= rows) && (ln > 0) && (ln <= width) &&
                     (s_offered_sum <= target_token_capacity) &&
                     (pos >= 0) && (end <= static_cast<int64_t>(blocks) * page_tokens) &&
                     s_pages_ok[tid] &&
                     (st > 0) && (st < max_state_rows) &&
                     (pend >= 0) && (pend < vocab_size);
        s_bad[tid] = s_present[tid] && !valid;
    }
    __syncthreads();

    // Update status/error_code for any bad slot (single-rank world_size == 1).
    if (tid < capacity) {
        bool slot_bad = false;
        for (int r = 0; r < rows; ++r) {
            if (s_bad[r] && s_slot[r] == tid) {
                slot_bad = true;
                break;
            }
        }
        if (slot_bad) {
            r_status[tid] = 3;      // ERROR
            r_error_code[tid] = 32; // validation failure
        }
    }
    __syncthreads();

    // Populate propose() tensors directly from validated request state.
    if (tid < rows) {
        const int32_t sf = s_safe[tid];
        bool act = s_resident[tid] && (r_status[sf] == 1);
        if (allowed != nullptr) act = act && allowed[tid];
        const int64_t pend = r_pending[sf];
        out_active[tid] = act;
        out_before[tid] = r_consumed[static_cast<int64_t>(sf) * consumed_stride];
        out_limits[tid] = act ? query_lengths[tid] : 0;
        out_states[tid] = request_state_rows[static_cast<int64_t>(sf) * state_rows_stride0];
        out_candidates[static_cast<int64_t>(tid) * width] = pend;
        for (int c = 1; c < width; ++c) {
            out_candidates[static_cast<int64_t>(tid) * width + c] = 0LL;
        }
        for (int c = 0; c < width - 1; ++c) {
            out_drafts[static_cast<int64_t>(tid) * (width - 1) + c] = 0LL;
            out_valid[static_cast<int64_t>(tid) * (width - 1) + c] = false;
        }
        out_base_offset[tid] = (owner_generation[sf] == r_generation[sf]) ? owner_offset[sf] : 0LL;
        out_seed[tid] = r_seed[sf] ^ 0x4D54505F44524146LL;
        out_sampled[tid] = 0LL;
        if (out_draft_inputs != nullptr) {
            out_draft_inputs[static_cast<int64_t>(tid) * block_size] = pend;
            for (int c = 1; c < block_size; ++c) {
                out_draft_inputs[static_cast<int64_t>(tid) * block_size + c] = noise_token;
            }
        }
        if (out_draft_lengths != nullptr) {
            out_draft_lengths[tid] = act ? block_size : 0;
        }
        if (out_markov_token != nullptr) {
            out_markov_token[tid] = act ? pend : 0LL;
        }
    }

    pdl_launch_dependents();
}

__global__ void sm103_fused_commit_draft_rng_pdl_kernel(
    const int32_t* __restrict__ row_slot_ids,
    const bool* __restrict__ active,
    const int64_t* __restrict__ base_offset,
    const int64_t* __restrict__ r_generation,
    int64_t* __restrict__ owner_offset,
    int64_t* __restrict__ owner_generation,
    const int64_t* __restrict__ drafts,       // nullable
    int64_t* __restrict__ candidates,         // nullable
    int rows,
    int capacity,
    int width,
    int advance_drafts
) {
    pdl_wait();
    const int tid = static_cast<int>(threadIdx.x);
    if (tid < capacity) {
        int64_t base_sum = 0;
        bool matched = false;
        for (int r = 0; r < rows; ++r) {
            if (active[r] && row_slot_ids[r] == tid) {
                matched = true;
                base_sum += base_offset[r];
            }
        }
        if (matched) {
            owner_offset[tid] = base_sum + static_cast<int64_t>(4 * advance_drafts);
            owner_generation[tid] = r_generation[tid];
        }
    }
    if (drafts != nullptr && candidates != nullptr && tid < rows) {
        for (int c = 0; c < width - 1; ++c) {
            candidates[static_cast<int64_t>(tid) * width + 1 + c] =
                drafts[static_cast<int64_t>(tid) * (width - 1) + c];
        }
    }
    pdl_launch_dependents();
}

__global__ void sm103_fused_speculative_commit_pdl_kernel(
    // Request state (read + mutated)
    const int64_t* __restrict__ r_generation,
    int32_t* __restrict__ r_status,
    int32_t* __restrict__ r_error_code,
    int64_t* __restrict__ r_consumed,
    int64_t consumed_stride,
    int64_t* __restrict__ r_generated,
    int64_t* __restrict__ r_pending,
    const int64_t* __restrict__ r_max_new,
    const int64_t* __restrict__ r_eos_ids,
    int eos_width,
    const int32_t* __restrict__ r_eos_count,
    int64_t* __restrict__ r_rng_counter,
    int64_t rng_counter_stride,
    int32_t* __restrict__ r_histogram,
    int vocab_size,
    // Speculative RNG (nullable)
    int64_t* __restrict__ rng_generation,
    int64_t* __restrict__ rng_target_offset,
    // Inputs & Acceptance
    const int32_t* __restrict__ slots,
    const int64_t* __restrict__ generations,
    const int32_t* __restrict__ live_rows,
    const int64_t* __restrict__ inputs,
    const int64_t* __restrict__ acc_token_ids,
    const int32_t* __restrict__ acc_proposed,
    const int32_t* __restrict__ acc_accepted,
    const int32_t* __restrict__ acc_offered,
    const bool* __restrict__ acc_valid,
    const int64_t* __restrict__ acc_rng_inc,
    const float* __restrict__ acc_survival,      // nullable
    const int32_t* __restrict__ token_limits,    // nullable
    const int64_t* __restrict__ copy_offered_mask,  // nullable
    // Completion records & survival (nullable)
    int64_t* __restrict__ records,
    float* __restrict__ survival,
    const int32_t* __restrict__ frame_index,
    const int64_t* __restrict__ sequence,
    // Outputs
    int64_t* __restrict__ out_emitted_ids,
    int64_t* __restrict__ out_committed_input_ids,
    int32_t* __restrict__ out_emitted_count,
    int32_t* __restrict__ out_accepted_count,
    int32_t* __restrict__ out_accepted_drafts,
    int32_t* __restrict__ out_commit_column,
    int64_t* __restrict__ out_consumed_before,
    int64_t* __restrict__ out_generated_before,
    int64_t* __restrict__ out_history_before,
    int rows,
    int width,
    int capacity,
    int token_capacity,
    int draft_context_lag  // -1 when None
) {
    __shared__ int32_t s_safe[kMaxFusedRows];
    __shared__ bool s_selected[kMaxFusedRows];
    __shared__ int32_t s_owner[kMaxFusedSlots];

    // Per-row computed commit state (evaluated before any state mutation).
    __shared__ int64_t s_emitted[kMaxFusedRows];
    __shared__ int64_t s_emitted_drafts[kMaxFusedRows];
    __shared__ int64_t s_offered[kMaxFusedRows];
    __shared__ int64_t s_remaining[kMaxFusedRows];
    __shared__ int64_t s_pending_out[kMaxFusedRows];
    __shared__ int64_t s_pending_rec[kMaxFusedRows];
    __shared__ int64_t s_consumed_new[kMaxFusedRows];
    __shared__ int64_t s_generated_new[kMaxFusedRows];
    __shared__ int32_t s_status_new[kMaxFusedRows];
    __shared__ int32_t s_error_new[kMaxFusedRows];
    __shared__ int64_t s_counter_new[kMaxFusedRows];
    __shared__ int64_t s_rng_off_new[kMaxFusedRows];
    __shared__ int64_t s_rng_gen_new[kMaxFusedRows];
    __shared__ int64_t s_gen_val[kMaxFusedRows];
    __shared__ int32_t s_src_row[kMaxFusedRows];
    __shared__ bool s_live[kMaxFusedRows];

    pdl_wait();

    const int tid = static_cast<int>(threadIdx.x);
    const int32_t live_cnt = live_rows[0];

    if (tid < capacity) {
        s_owner[tid] = -1;
    }
    if (tid < rows) {
        const int32_t sl = slots[tid];
        const int32_t sf = (sl < 0) ? 0 : ((sl >= capacity) ? (capacity - 1) : sl);
        const bool sel = (tid < live_cnt) && (live_cnt >= 0) && (live_cnt <= rows) &&
                         (sl >= 0) && (sl < capacity) && (r_generation[sf] == generations[tid]);
        s_safe[tid] = sf;
        s_selected[tid] = sel;
        out_consumed_before[tid] = r_consumed[static_cast<int64_t>(sf) * consumed_stride];
        out_generated_before[tid] = r_generated[sf];
        out_history_before[tid * 2 + 0] = 0LL;
        out_history_before[tid * 2 + 1] = 0LL;
    }
    __syncthreads();

    if (tid < rows) {
        const int32_t sf = s_safe[tid];
        const bool sel = s_selected[tid];
        const int32_t my_slot = slots[tid];
        int cnt = 0;
        int src = 0;
        if (sel) {
            for (int j = 0; j < rows; ++j) {
                if (s_selected[j] && slots[j] == my_slot) {
                    cnt++;
                    if (j > src) src = j;
                }
            }
        }
        const bool leader = sel && (src == tid);
        if (leader) {
            s_owner[sf] = tid;
        }
        s_src_row[tid] = src;

        const int64_t* ids = acc_token_ids + static_cast<int64_t>(src) * width;
        const int64_t* inp = inputs + static_cast<int64_t>(src) * width;
        const int64_t proposed = static_cast<int64_t>(acc_proposed[src]);
        const int64_t accepted = static_cast<int64_t>(acc_accepted[src]);
        const int64_t offered = static_cast<int64_t>(acc_offered[src]);
        const bool dist_valid = acc_valid[src];
        const int64_t inc = acc_rng_inc[src];

        const int32_t status_before = r_status[sf];
        const int32_t error_before = r_error_code[sf];
        const int64_t gen_before = r_generated[sf];
        const int64_t pend_before = r_pending[sf];
        const int64_t max_new = r_max_new[sf];
        const int64_t remaining = (max_new > gen_before) ? (max_new - gen_before) : 0LL;
        const bool enabled = (cnt == 1) && (status_before == 1) && (remaining > 0);

        bool framing_valid = (offered >= 0) && (offered <= width - 1) &&
                             (pend_before >= 0) && (pend_before < vocab_size) &&
                             (inp[0] == pend_before);
        for (int c = 0; c < width; ++c) {
            if (c < proposed) {
                if (ids[c] < 0 || ids[c] >= vocab_size) framing_valid = false;
                if (inp[c] < 0 || inp[c] >= vocab_size) framing_valid = false;
            }
            if (c < width - 1 && c < accepted) {
                if (ids[c] != inp[c + 1]) framing_valid = false;
            }
        }
        if (rng_generation == nullptr) {
            framing_valid = framing_valid && (inc == 0);
        } else {
            framing_valid = framing_valid && (inc >= 0);
        }
        int64_t lim = width;
        if (token_limits != nullptr) {
            lim = static_cast<int64_t>(token_limits[src]);
            framing_valid = framing_valid && (lim >= 1) && (lim <= width);
        }
        const bool shape_valid = framing_valid && (proposed >= 1) && (proposed <= width) &&
                                 (accepted == proposed - 1) && (offered >= accepted);
        const bool valid = dist_valid && shape_valid;

        const int32_t eos_cnt = r_eos_count[sf];
        const int64_t* eos_row = r_eos_ids + static_cast<int64_t>(sf) * eos_width;
        int64_t eos_pos = width;
        bool is_eos[kMaxFusedWidth];
        for (int c = 0; c < width; ++c) {
            bool match = false;
            const int64_t tok = ids[c];
            for (int e = 0; e < eos_cnt && e < eos_width; ++e) {
                if (tok == eos_row[e]) {
                    match = true;
                    break;
                }
            }
            is_eos[c] = match;
            if (match && c < proposed && (c + 1) < eos_pos) {
                eos_pos = c + 1;
            }
        }

        int64_t emitted = proposed;
        if (remaining < emitted) emitted = remaining;
        if (eos_pos < emitted) emitted = eos_pos;
        if (token_limits != nullptr && lim < emitted) emitted = lim;
        if (!(enabled && valid)) emitted = 0;

        const int64_t acc_nonneg = (accepted > 0) ? accepted : 0LL;
        const int64_t emitted_drafts = (acc_nonneg < emitted) ? acc_nonneg : emitted;
        int64_t pend_idx = emitted - 1;
        if (pend_idx < 0) pend_idx = 0;
        if (pend_idx >= width) pend_idx = width - 1;
        const int64_t pending = ids[pend_idx];
        const int64_t consumed = r_consumed[static_cast<int64_t>(sf) * consumed_stride] + emitted;
        const int64_t generated = gen_before + emitted;

        bool eos_taken = false;
        for (int c = 0; c < width; ++c) {
            if (c < emitted && is_eos[c]) {
                eos_taken = true;
                break;
            }
        }
        const bool terminal = (generated >= max_new) || eos_taken;
        const bool failed = enabled && !valid;
        const bool duplicate = (cnt > 1);
        const int32_t status = (duplicate || failed)
                                   ? 3
                                   : (((cnt == 1) && (status_before == 1) && (terminal || remaining == 0))
                                          ? 2
                                          : status_before);
        const bool spec_valid = dist_valid
                                    ? shape_valid
                                    : (framing_valid && (shape_valid || (proposed == 0 && accepted == 0)));
        const int32_t error = duplicate ? 4 : (failed ? (spec_valid ? 1 : 6) : error_before);
        const int64_t gen_v = r_generation[sf];
        const int64_t counter_new = r_rng_counter[static_cast<int64_t>(sf) * rng_counter_stride] + emitted;

        if (rng_generation != nullptr) {
            const int64_t off = rng_target_offset[sf];
            const int64_t base = (rng_generation[sf] == gen_v) ? off : 0LL;
            const bool adv = (emitted > 0) && (inc > 0);
            s_rng_off_new[tid] = adv ? (base + inc) : off;
            s_rng_gen_new[tid] = adv ? gen_v : rng_generation[sf];
        }

        s_emitted[tid] = emitted;
        s_emitted_drafts[tid] = emitted_drafts;
        s_offered[tid] = offered;
        s_remaining[tid] = remaining;
        s_pending_out[tid] = (emitted > 0) ? pending : pend_before;
        s_pending_rec[tid] = (emitted > 0) ? pending : -1LL;
        s_consumed_new[tid] = consumed;
        s_generated_new[tid] = generated;
        s_status_new[tid] = status;
        s_error_new[tid] = error;
        s_counter_new[tid] = counter_new;
        s_gen_val[tid] = gen_v;
        s_live[tid] = enabled && valid;

        // Per-row outputs (disjoint from request state).
        for (int c = 0; c < width; ++c) {
            const bool take = sel && (c < emitted);
            out_emitted_ids[static_cast<int64_t>(tid) * width + c] = take ? ids[c] : -1LL;
            out_committed_input_ids[static_cast<int64_t>(tid) * width + c] = take ? inp[c] : -1LL;
        }
        out_emitted_count[tid] = sel ? static_cast<int32_t>(emitted) : 0;
        out_accepted_count[tid] = sel ? static_cast<int32_t>(emitted) : 0;
        out_accepted_drafts[tid] = sel ? static_cast<int32_t>(emitted_drafts) : 0;
        out_commit_column[tid] = sel ? static_cast<int32_t>(emitted - 1) : -1;
    }
    __syncthreads();

    // Commit per-slot request state, histogram, completion records, and survival.
    if (tid < capacity) {
        const int r = s_owner[tid];
        const int frame = (frame_index != nullptr) ? static_cast<int>(frame_index[0]) : 0;
        if (r >= 0) {
            const int src = s_src_row[r];
            const int64_t* ids = acc_token_ids + static_cast<int64_t>(src) * width;
            const int64_t emitted = s_emitted[r];
            const int64_t emitted_drafts = s_emitted_drafts[r];
            const int64_t offered = s_offered[r];
            const bool live = s_live[r];

            r_consumed[static_cast<int64_t>(tid) * consumed_stride] = s_consumed_new[r];
            r_generated[tid] = s_generated_new[r];
            r_pending[tid] = s_pending_out[r];
            r_rng_counter[static_cast<int64_t>(tid) * rng_counter_stride] = s_counter_new[r];
            r_status[tid] = s_status_new[r];
            r_error_code[tid] = s_error_new[r];
            if (rng_generation != nullptr) {
                rng_target_offset[tid] = s_rng_off_new[r];
                rng_generation[tid] = s_rng_gen_new[r];
            }
            for (int c = 0; c < emitted && c < width; ++c) {
                int64_t tok = ids[c];
                if (tok < 0) tok = 0;
                if (tok >= vocab_size) tok = vocab_size - 1;
                r_histogram[static_cast<int64_t>(tid) * vocab_size + tok] += 1;
            }

            if (records != nullptr) {
                const int rec_fields = 16 + token_capacity;
                int64_t* rec = records + (static_cast<int64_t>(frame) * capacity + tid) * rec_fields;
                rec[0] = s_gen_val[r];
                rec[1] = sequence[0];
                rec[2] = s_consumed_new[r];
                rec[3] = s_generated_new[r];
                rec[4] = s_pending_rec[r];
                rec[5] = static_cast<int64_t>(s_status_new[r]);
                rec[6] = static_cast<int64_t>(s_error_new[r]);
                rec[7] = 0LL;
                rec[8] = emitted;
                rec[9] = live ? offered : 0LL;
                rec[10] = emitted_drafts;
                rec[11] = (live && copy_offered_mask != nullptr) ? copy_offered_mask[src] : 0LL;
                rec[12] = -1LL;
                if (draft_context_lag >= 0) {
                    const int64_t d = s_consumed_new[r] - static_cast<int64_t>(draft_context_lag);
                    rec[13] = (d > 0) ? d : 0LL;
                } else {
                    rec[13] = -1LL;
                }
                rec[14] = 0LL;
                rec[15] = static_cast<int64_t>(width);
                for (int c = 0; c < token_capacity; ++c) {
                    rec[16 + c] = (c < emitted && c < width) ? ids[c] : -1LL;
                }
            }

            if (survival != nullptr) {
                const int surv_cols = token_capacity - 1;
                float* surv = survival + (static_cast<int64_t>(frame) * capacity + tid) * surv_cols;
                int64_t logical = (s_remaining[r] > 1) ? (s_remaining[r] - 1) : 0LL;
                if (offered < logical) logical = offered;
                if (token_limits != nullptr) {
                    const int64_t tl = (token_limits[src] > 1) ? static_cast<int64_t>(token_limits[src] - 1) : 0LL;
                    if (tl < logical) logical = tl;
                }
                int64_t extent = (emitted > emitted_drafts) ? logical : emitted_drafts;
                if (logical < extent) extent = logical;
                const float* src_s = acc_survival + static_cast<int64_t>(src) * (width - 1);
                for (int c = 0; c < surv_cols; ++c) {
                    surv[c] = (live && c < extent && c < width - 1) ? src_s[c] : -1.0f;
                }
            }
        } else {
            if (records != nullptr) {
                const int rec_fields = 16 + token_capacity;
                int64_t* rec = records + (static_cast<int64_t>(frame) * capacity + tid) * rec_fields;
                for (int c = 0; c < 16; ++c) rec[c] = 0LL;
                rec[4] = -1LL;
                rec[12] = -1LL;
                if (draft_context_lag < 0) rec[13] = -1LL;
                for (int c = 0; c < token_capacity; ++c) rec[16 + c] = -1LL;
            }
            if (survival != nullptr) {
                const int surv_cols = token_capacity - 1;
                float* surv = survival + (static_cast<int64_t>(frame) * capacity + tid) * surv_cols;
                for (int c = 0; c < surv_cols; ++c) surv[c] = -1.0f;
            }
        }
    }

    pdl_launch_dependents();
}

__global__ void sm103_fused_save_last_hidden_pdl_kernel(
    const __nv_bfloat16* __restrict__ hidden,
    __nv_bfloat16* __restrict__ last_hidden,
    int64_t last_hidden_stride0,
    const int64_t* __restrict__ state_rows,
    const int32_t* __restrict__ counts,
    int rows,
    int width,
    int hidden_size
) {
    pdl_wait();
    const int r = static_cast<int>(blockIdx.x);
    if (r >= rows) return;
    const int32_t cnt = counts[r];
    if (cnt <= 0) return;
    int col = cnt - 1;
    if (col >= width) col = width - 1;
    const int64_t dst_row = state_rows[r];
    const __nv_bfloat16* src = hidden + static_cast<int64_t>(r * width + col) * hidden_size;
    __nv_bfloat16* dst = last_hidden + dst_row * last_hidden_stride0;
    const int vec = hidden_size >> 3;
    const uint4* src4 = reinterpret_cast<const uint4*>(src);
    uint4* dst4 = reinterpret_cast<uint4*>(dst);
    for (int i = static_cast<int>(threadIdx.x); i < vec; i += static_cast<int>(blockDim.x)) {
        dst4[i] = src4[i];
    }
    pdl_launch_dependents();
}

void launch_fused_metadata_pack_pdl(
    torch::Tensor starts,
    torch::Tensor lengths,
    torch::Tensor state_rows,
    torch::Tensor pages,
    torch::Tensor tokens,
    torch::Tensor live_rows,
    c10::optional<torch::Tensor> rotary_offset,
    torch::Tensor out_token_ids,
    torch::Tensor out_sample_indices,
    torch::Tensor out_query_start_loc,
    torch::Tensor out_state_rows,
    torch::Tensor out_starts,
    torch::Tensor out_lengths,
    torch::Tensor out_requests,
    torch::Tensor out_positions,
    torch::Tensor out_page_table,
    c10::optional<torch::Tensor> out_token_page_table,
    torch::Tensor out_live_counts,
    c10::optional<torch::Tensor> out_rotary_positions
) {
    const int rows = static_cast<int>(tokens.size(0));
    const int width = static_cast<int>(tokens.size(1));
    const int blocks = static_cast<int>(pages.size(1));
    const int token_capacity = static_cast<int>(out_token_ids.numel());
    const int sample_count = static_cast<int>(out_sample_indices.numel());
    TORCH_CHECK(rows >= 1 && rows <= kMaxFusedRows, "fused metadata pack requires 1 <= rows <= 64");

    const c10::cuda::OptionalCUDAGuard device_guard(tokens.device());
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();

    const unsigned int grid_x = (rows == 1) ? 1u : static_cast<unsigned int>(rows + token_capacity);
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(grid_x, 1u, 1u);
    cfg.blockDim = dim3(256u, 1u, 1u);
    cfg.dynamicSmemBytes = 0u;
    cfg.stream = stream;
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = attr;
    cfg.numAttrs = 1;

    cudaError_t err = cudaLaunchKernelEx(
        &cfg,
        sm103_fused_metadata_pack_pdl_kernel,
        starts.data_ptr<int64_t>(),
        make_idx_ptr(lengths),
        state_rows.data_ptr<int64_t>(),
        pages.data_ptr<int32_t>(),
        pages.stride(0),
        tokens.data_ptr<int64_t>(),
        make_idx_ptr(live_rows),
        rotary_offset.has_value() ? rotary_offset->data_ptr<int64_t>() : nullptr,
        out_token_ids.data_ptr<int64_t>(),
        out_sample_indices.data_ptr<int64_t>(),
        out_query_start_loc.data_ptr<int32_t>(),
        out_state_rows.data_ptr<int64_t>(),
        out_starts.data_ptr<int64_t>(),
        out_lengths.data_ptr<int32_t>(),
        out_requests.data_ptr<int64_t>(),
        out_positions.data_ptr<int64_t>(),
        out_page_table.data_ptr<int32_t>(),
        out_token_page_table.has_value() ? out_token_page_table->data_ptr<int32_t>() : nullptr,
        out_live_counts.data_ptr<int32_t>(),
        out_rotary_positions.has_value() ? out_rotary_positions->data_ptr<int64_t>() : nullptr,
        rows, width, blocks, token_capacity, sample_count
    );
    TORCH_CHECK(err == cudaSuccess, "sm103_fused_metadata_pack_pdl failed: ", cudaGetErrorString(err));
}

void launch_fused_decode_propose_setup_pdl(
    torch::Tensor row_slot_ids,
    torch::Tensor row_generations,
    torch::Tensor live_rows,
    torch::Tensor query_lengths,
    torch::Tensor page_tables,
    torch::Tensor request_state_rows,
    torch::Tensor r_generation,
    torch::Tensor r_status,
    torch::Tensor r_error_code,
    torch::Tensor r_consumed,
    torch::Tensor r_pending,
    torch::Tensor r_seed,
    torch::Tensor owner_generation,
    torch::Tensor owner_offset,
    c10::optional<torch::Tensor> allowed,
    torch::Tensor out_active,
    torch::Tensor out_before,
    torch::Tensor out_limits,
    torch::Tensor out_states,
    torch::Tensor out_candidates,
    torch::Tensor out_drafts,
    torch::Tensor out_valid,
    torch::Tensor out_base_offset,
    torch::Tensor out_seed,
    torch::Tensor out_sampled,
    c10::optional<torch::Tensor> out_draft_inputs,
    c10::optional<torch::Tensor> out_draft_lengths,
    c10::optional<torch::Tensor> out_markov_token,
    int target_token_capacity,
    int page_tokens,
    torch::Tensor memory_capacity,
    int vocab_size,
    int64_t noise_token
) {
    const int rows = static_cast<int>(out_active.numel());
    const int capacity = static_cast<int>(r_generation.numel());
    const int blocks = static_cast<int>(page_tables.size(1));
    const int width = static_cast<int>(out_candidates.size(1));
    const int block_size = out_draft_inputs.has_value() ? static_cast<int>(out_draft_inputs->size(1)) : 0;
    TORCH_CHECK(rows >= 1 && rows <= kMaxFusedRows && capacity <= kMaxFusedSlots,
                "fused decode propose setup requires rows <= 64 and capacity <= 64");

    const c10::cuda::OptionalCUDAGuard device_guard(r_generation.device());
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();

    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(1u, 1u, 1u);
    cfg.blockDim = dim3(256u, 1u, 1u);
    cfg.dynamicSmemBytes = 0u;
    cfg.stream = stream;
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = attr;
    cfg.numAttrs = 1;

    cudaError_t err = cudaLaunchKernelEx(
        &cfg,
        sm103_fused_decode_propose_setup_pdl_kernel,
        row_slot_ids.data_ptr<int32_t>(),
        row_generations.data_ptr<int64_t>(),
        live_rows.data_ptr<int32_t>(),
        query_lengths.data_ptr<int32_t>(),
        page_tables.data_ptr<int32_t>(),
        page_tables.stride(0),
        request_state_rows.data_ptr<int64_t>(),
        request_state_rows.stride(0),
        r_generation.data_ptr<int64_t>(),
        r_status.data_ptr<int32_t>(),
        r_error_code.data_ptr<int32_t>(),
        r_consumed.data_ptr<int64_t>(),
        r_consumed.stride(0),
        r_pending.data_ptr<int64_t>(),
        r_seed.data_ptr<int64_t>(),
        owner_generation.data_ptr<int64_t>(),
        owner_offset.data_ptr<int64_t>(),
        allowed.has_value() ? allowed->data_ptr<bool>() : nullptr,
        out_active.data_ptr<bool>(),
        out_before.data_ptr<int64_t>(),
        out_limits.data_ptr<int32_t>(),
        out_states.data_ptr<int64_t>(),
        out_candidates.data_ptr<int64_t>(),
        out_drafts.data_ptr<int64_t>(),
        out_valid.data_ptr<bool>(),
        out_base_offset.data_ptr<int64_t>(),
        out_seed.data_ptr<int64_t>(),
        out_sampled.data_ptr<int64_t>(),
        out_draft_inputs.has_value() ? out_draft_inputs->data_ptr<int64_t>() : nullptr,
        out_draft_lengths.has_value() ? out_draft_lengths->data_ptr<int32_t>() : nullptr,
        out_markov_token.has_value() ? out_markov_token->data_ptr<int64_t>() : nullptr,
        rows, capacity, blocks, width, block_size,
        target_token_capacity, page_tokens, make_idx_ptr(memory_capacity), vocab_size, noise_token
    );
    TORCH_CHECK(err == cudaSuccess, "sm103_fused_decode_propose_setup_pdl failed: ", cudaGetErrorString(err));
}

void launch_fused_commit_draft_rng_pdl(
    torch::Tensor row_slot_ids,
    torch::Tensor active,
    torch::Tensor base_offset,
    torch::Tensor r_generation,
    torch::Tensor owner_offset,
    torch::Tensor owner_generation,
    c10::optional<torch::Tensor> drafts,
    c10::optional<torch::Tensor> candidates,
    int advance_drafts
) {
    const int rows = static_cast<int>(active.numel());
    const int capacity = static_cast<int>(r_generation.numel());
    const int width = candidates.has_value() ? static_cast<int>(candidates->size(1)) : 1;
    TORCH_CHECK(rows <= kMaxFusedRows && capacity <= kMaxFusedSlots,
                "fused commit_draft_rng requires rows <= 64 and capacity <= 64");

    const c10::cuda::OptionalCUDAGuard device_guard(r_generation.device());
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();

    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(1u, 1u, 1u);
    cfg.blockDim = dim3(64u, 1u, 1u);
    cfg.dynamicSmemBytes = 0u;
    cfg.stream = stream;
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = attr;
    cfg.numAttrs = 1;

    cudaError_t err = cudaLaunchKernelEx(
        &cfg,
        sm103_fused_commit_draft_rng_pdl_kernel,
        row_slot_ids.data_ptr<int32_t>(),
        active.data_ptr<bool>(),
        base_offset.data_ptr<int64_t>(),
        r_generation.data_ptr<int64_t>(),
        owner_offset.data_ptr<int64_t>(),
        owner_generation.data_ptr<int64_t>(),
        drafts.has_value() ? drafts->data_ptr<int64_t>() : nullptr,
        candidates.has_value() ? candidates->data_ptr<int64_t>() : nullptr,
        rows, capacity, width, advance_drafts
    );
    TORCH_CHECK(err == cudaSuccess, "sm103_fused_commit_draft_rng_pdl failed: ", cudaGetErrorString(err));
}

void launch_fused_speculative_commit_pdl(
    torch::Tensor r_generation,
    torch::Tensor r_status,
    torch::Tensor r_error_code,
    torch::Tensor r_consumed,
    torch::Tensor r_generated,
    torch::Tensor r_pending,
    torch::Tensor r_max_new,
    torch::Tensor r_eos_ids,
    torch::Tensor r_eos_count,
    torch::Tensor r_rng_counter,
    torch::Tensor r_histogram,
    c10::optional<torch::Tensor> rng_generation,
    c10::optional<torch::Tensor> rng_target_offset,
    torch::Tensor slots,
    torch::Tensor generations,
    torch::Tensor live_rows,
    torch::Tensor inputs,
    torch::Tensor acc_token_ids,
    torch::Tensor acc_proposed,
    torch::Tensor acc_accepted,
    torch::Tensor acc_offered,
    torch::Tensor acc_valid,
    torch::Tensor acc_rng_inc,
    c10::optional<torch::Tensor> acc_survival,
    c10::optional<torch::Tensor> token_limits,
    c10::optional<torch::Tensor> copy_offered_mask,
    c10::optional<torch::Tensor> records,
    c10::optional<torch::Tensor> survival,
    c10::optional<torch::Tensor> frame_index,
    c10::optional<torch::Tensor> sequence,
    torch::Tensor out_emitted_ids,
    torch::Tensor out_committed_input_ids,
    torch::Tensor out_emitted_count,
    torch::Tensor out_accepted_count,
    torch::Tensor out_accepted_drafts,
    torch::Tensor out_commit_column,
    torch::Tensor out_consumed_before,
    torch::Tensor out_generated_before,
    torch::Tensor out_history_before,
    int vocab_size,
    int token_capacity,
    int draft_context_lag
) {
    const int rows = static_cast<int>(inputs.size(0));
    const int width = static_cast<int>(inputs.size(1));
    const int capacity = static_cast<int>(r_generation.numel());
    const int eos_width = static_cast<int>(r_eos_ids.size(1));
    TORCH_CHECK(rows >= 1 && rows <= kMaxFusedRows && width >= 1 && width <= kMaxFusedWidth &&
                capacity <= kMaxFusedSlots,
                "fused speculative commit requires rows <= 64, width <= 16, capacity <= 64");

    const c10::cuda::OptionalCUDAGuard device_guard(inputs.device());
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();

    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(1u, 1u, 1u);
    cfg.blockDim = dim3(64u, 1u, 1u);
    cfg.dynamicSmemBytes = 0u;
    cfg.stream = stream;
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = attr;
    cfg.numAttrs = 1;

    cudaError_t err = cudaLaunchKernelEx(
        &cfg,
        sm103_fused_speculative_commit_pdl_kernel,
        r_generation.data_ptr<int64_t>(),
        r_status.data_ptr<int32_t>(),
        r_error_code.data_ptr<int32_t>(),
        r_consumed.data_ptr<int64_t>(),
        r_consumed.stride(0),
        r_generated.data_ptr<int64_t>(),
        r_pending.data_ptr<int64_t>(),
        r_max_new.data_ptr<int64_t>(),
        r_eos_ids.data_ptr<int64_t>(),
        eos_width,
        r_eos_count.data_ptr<int32_t>(),
        r_rng_counter.data_ptr<int64_t>(),
        r_rng_counter.stride(0),
        r_histogram.data_ptr<int32_t>(),
        vocab_size,
        rng_generation.has_value() ? rng_generation->data_ptr<int64_t>() : nullptr,
        rng_target_offset.has_value() ? rng_target_offset->data_ptr<int64_t>() : nullptr,
        slots.data_ptr<int32_t>(),
        generations.data_ptr<int64_t>(),
        live_rows.data_ptr<int32_t>(),
        inputs.data_ptr<int64_t>(),
        acc_token_ids.data_ptr<int64_t>(),
        acc_proposed.data_ptr<int32_t>(),
        acc_accepted.data_ptr<int32_t>(),
        acc_offered.data_ptr<int32_t>(),
        acc_valid.data_ptr<bool>(),
        acc_rng_inc.data_ptr<int64_t>(),
        acc_survival.has_value() ? acc_survival->data_ptr<float>() : nullptr,
        token_limits.has_value() ? token_limits->data_ptr<int32_t>() : nullptr,
        copy_offered_mask.has_value() ? copy_offered_mask->data_ptr<int64_t>() : nullptr,
        records.has_value() ? records->data_ptr<int64_t>() : nullptr,
        survival.has_value() ? survival->data_ptr<float>() : nullptr,
        frame_index.has_value() ? frame_index->data_ptr<int32_t>() : nullptr,
        sequence.has_value() ? sequence->data_ptr<int64_t>() : nullptr,
        out_emitted_ids.data_ptr<int64_t>(),
        out_committed_input_ids.data_ptr<int64_t>(),
        out_emitted_count.data_ptr<int32_t>(),
        out_accepted_count.data_ptr<int32_t>(),
        out_accepted_drafts.data_ptr<int32_t>(),
        out_commit_column.data_ptr<int32_t>(),
        out_consumed_before.data_ptr<int64_t>(),
        out_generated_before.data_ptr<int64_t>(),
        out_history_before.data_ptr<int64_t>(),
        rows, width, capacity, token_capacity, draft_context_lag
    );
    TORCH_CHECK(err == cudaSuccess, "sm103_fused_speculative_commit_pdl failed: ", cudaGetErrorString(err));
}

void launch_fused_save_last_hidden_pdl(
    torch::Tensor hidden,
    torch::Tensor last_hidden,
    torch::Tensor state_rows,
    torch::Tensor counts,
    int rows,
    int width
) {
    const int hidden_size = static_cast<int>(last_hidden.size(1));
    TORCH_CHECK(hidden.is_cuda() && hidden.is_contiguous() && hidden.scalar_type() == torch::kBFloat16 &&
                last_hidden.is_cuda() && last_hidden.scalar_type() == torch::kBFloat16 &&
                last_hidden.stride(1) == 1 && (hidden_size % 8) == 0 && (last_hidden.stride(0) % 8) == 0,
                "fused save_last_hidden requires 16B-aligned BF16 tensors");

    const c10::cuda::OptionalCUDAGuard device_guard(hidden.device());
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();

    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(static_cast<unsigned int>(rows), 1u, 1u);
    cfg.blockDim = dim3(256u, 1u, 1u);
    cfg.dynamicSmemBytes = 0u;
    cfg.stream = stream;
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = attr;
    cfg.numAttrs = 1;

    cudaError_t err = cudaLaunchKernelEx(
        &cfg,
        sm103_fused_save_last_hidden_pdl_kernel,
        reinterpret_cast<const __nv_bfloat16*>(hidden.data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(last_hidden.data_ptr()),
        last_hidden.stride(0),
        state_rows.data_ptr<int64_t>(),
        counts.data_ptr<int32_t>(),
        rows, width, hidden_size
    );
    TORCH_CHECK(err == cudaSuccess, "sm103_fused_save_last_hidden_pdl failed: ", cudaGetErrorString(err));
}

}  // namespace
}  // namespace flare::sm103_inkling2_seams

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("launch_residual_mix_pdl", &flare::sm103_inkling2_seams::launch_residual_mix_pdl,
          py::arg("sources"), py::arg("queries"), py::arg("norms"), py::arg("outputs"),
          py::arg("addend") = c10::nullopt, py::arg("eps"), py::arg("mix_only"));
    m.def("launch_residual_mix_mxfp8_pdl", &flare::sm103_inkling2_seams::launch_residual_mix_mxfp8_pdl,
          py::arg("sources"), py::arg("queries"), py::arg("norms"), py::arg("bf16_rest_outputs"),
          py::arg("aq0"), py::arg("asf0"), py::arg("addend") = c10::nullopt, py::arg("eps"));
    m.def("launch_causal_conv_forward_pdl", &flare::sm103_inkling2_seams::launch_causal_conv_forward_pdl,
          py::arg("x"), py::arg("weight"), py::arg("dynamic") = c10::nullopt, py::arg("history"),
          py::arg("requests"), py::arg("positions"), py::arg("query_start_loc"), py::arg("state_rows"),
          py::arg("out"), py::arg("previous"), py::arg("addend0") = c10::nullopt,
          py::arg("addend1") = c10::nullopt, py::arg("group"), py::arg("scale"));
    m.def("launch_causal_conv_forward_commit_decode_pdl",
          &flare::sm103_inkling2_seams::launch_causal_conv_forward_commit_decode_pdl,
          py::arg("x"), py::arg("weight"), py::arg("dynamic") = c10::nullopt, py::arg("history"),
          py::arg("starts"), py::arg("query_start_loc"), py::arg("state_rows"), py::arg("lengths"),
          py::arg("out"), py::arg("addend0") = c10::nullopt, py::arg("addend1") = c10::nullopt,
          py::arg("group"), py::arg("scale"));
    m.def("launch_causal_conv_commit_pdl", &flare::sm103_inkling2_seams::launch_causal_conv_commit_pdl,
          py::arg("previous"), py::arg("x"), py::arg("starts"), py::arg("query_start_loc"),
          py::arg("state_rows"), py::arg("counts"), py::arg("history"));
    m.def("launch_causal_conv_batched_commit_pdl",
          &flare::sm103_inkling2_seams::launch_causal_conv_batched_commit_pdl,
          py::arg("static_descs"), py::arg("previous_list"), py::arg("x_list"),
          py::arg("starts"), py::arg("query_start_loc"), py::arg("state_rows"), py::arg("counts"),
          py::arg("tokens"), py::arg("length"));
    m.def("launch_causal_conv_batched_commit_stateless_pdl",
          &flare::sm103_inkling2_seams::launch_causal_conv_batched_commit_stateless_pdl,
          py::arg("previous_list"), py::arg("x_list"), py::arg("history_list"),
          py::arg("starts"), py::arg("query_start_loc"), py::arg("state_rows"), py::arg("counts"),
          py::arg("tokens"), py::arg("length"));
    m.def("launch_fused_metadata_pack_pdl", &flare::sm103_inkling2_seams::launch_fused_metadata_pack_pdl,
          py::arg("starts"), py::arg("lengths"), py::arg("state_rows"), py::arg("pages"),
          py::arg("tokens"), py::arg("live_rows"), py::arg("rotary_offset") = c10::nullopt,
          py::arg("out_token_ids"), py::arg("out_sample_indices"), py::arg("out_query_start_loc"),
          py::arg("out_state_rows"), py::arg("out_starts"), py::arg("out_lengths"),
          py::arg("out_requests"), py::arg("out_positions"), py::arg("out_page_table"),
          py::arg("out_token_page_table") = c10::nullopt, py::arg("out_live_counts"),
          py::arg("out_rotary_positions") = c10::nullopt);
    m.def("launch_fused_decode_propose_setup_pdl",
          &flare::sm103_inkling2_seams::launch_fused_decode_propose_setup_pdl,
          py::arg("row_slot_ids"), py::arg("row_generations"), py::arg("live_rows"),
          py::arg("query_lengths"), py::arg("page_tables"), py::arg("request_state_rows"),
          py::arg("r_generation"), py::arg("r_status"), py::arg("r_error_code"),
          py::arg("r_consumed"), py::arg("r_pending"), py::arg("r_seed"),
          py::arg("owner_generation"), py::arg("owner_offset"), py::arg("allowed") = c10::nullopt,
          py::arg("out_active"), py::arg("out_before"), py::arg("out_limits"), py::arg("out_states"),
          py::arg("out_candidates"), py::arg("out_drafts"), py::arg("out_valid"),
          py::arg("out_base_offset"), py::arg("out_seed"), py::arg("out_sampled"),
          py::arg("out_draft_inputs") = c10::nullopt, py::arg("out_draft_lengths") = c10::nullopt,
          py::arg("out_markov_token") = c10::nullopt,
          py::arg("target_token_capacity"), py::arg("page_tokens"), py::arg("memory_capacity"),
          py::arg("vocab_size"), py::arg("noise_token"));
    m.def("launch_fused_commit_draft_rng_pdl",
          &flare::sm103_inkling2_seams::launch_fused_commit_draft_rng_pdl,
          py::arg("row_slot_ids"), py::arg("active"), py::arg("base_offset"),
          py::arg("r_generation"), py::arg("owner_offset"), py::arg("owner_generation"),
          py::arg("drafts") = c10::nullopt, py::arg("candidates") = c10::nullopt,
          py::arg("advance_drafts"));
    m.def("launch_fused_speculative_commit_pdl",
          &flare::sm103_inkling2_seams::launch_fused_speculative_commit_pdl,
          py::arg("r_generation"), py::arg("r_status"), py::arg("r_error_code"),
          py::arg("r_consumed"), py::arg("r_generated"), py::arg("r_pending"),
          py::arg("r_max_new"), py::arg("r_eos_ids"), py::arg("r_eos_count"),
          py::arg("r_rng_counter"), py::arg("r_histogram"),
          py::arg("rng_generation") = c10::nullopt, py::arg("rng_target_offset") = c10::nullopt,
          py::arg("slots"), py::arg("generations"), py::arg("live_rows"),
          py::arg("inputs"), py::arg("acc_token_ids"), py::arg("acc_proposed"),
          py::arg("acc_accepted"), py::arg("acc_offered"), py::arg("acc_valid"),
          py::arg("acc_rng_inc"), py::arg("acc_survival") = c10::nullopt,
          py::arg("token_limits") = c10::nullopt, py::arg("copy_offered_mask") = c10::nullopt,
          py::arg("records") = c10::nullopt, py::arg("survival") = c10::nullopt,
          py::arg("frame_index") = c10::nullopt, py::arg("sequence") = c10::nullopt,
          py::arg("out_emitted_ids"), py::arg("out_committed_input_ids"),
          py::arg("out_emitted_count"), py::arg("out_accepted_count"),
          py::arg("out_accepted_drafts"), py::arg("out_commit_column"),
          py::arg("out_consumed_before"), py::arg("out_generated_before"),
          py::arg("out_history_before"),
          py::arg("vocab_size"), py::arg("token_capacity"), py::arg("draft_context_lag"));
    m.def("launch_fused_save_last_hidden_pdl",
          &flare::sm103_inkling2_seams::launch_fused_save_last_hidden_pdl,
          py::arg("hidden"), py::arg("last_hidden"), py::arg("state_rows"),
          py::arg("counts"), py::arg("rows"), py::arg("width"));
}
