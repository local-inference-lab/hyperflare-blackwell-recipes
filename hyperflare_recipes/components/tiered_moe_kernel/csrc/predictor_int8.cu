// SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
// SPDX-License-Identifier: Apache-2.0

#include "abi_ring.cuh"
#include "early_router_score.cuh"
#include "kernels_decl.cuh"
#include "prediction_rows.cuh"
#include "prefetch_policy.cuh"
#include "rate_slabs.cuh"
#include "vram_candidate.cuh"

namespace tiered_moe {

// ==================== Shared BF16/FP32 Vectorized Dot-Product Helpers ====================

__device__ __forceinline__ float silu_f(float x) {
    return x / (1.0f + __expf(-x));
}

__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffff, v, off);
    return v;
}

__device__ __forceinline__ float warp_max(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_down_sync(0xffffffff, v, off));
    return v;
}

__device__ __forceinline__ int32_t warp_sum_i32(int32_t v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffff, v, off);
    return v;
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
// SM80+/SM120 INT8 Tensor Core MMA tile: accumulates 16 weight rows [row_base..row_base+15]
// against up to 8 int8 activation rows B[n_tok, K] over chunk range [c_start..c_end) of K/32.
__device__ __forceinline__ void mma_m16n8k32_i8_range(
    const int8_t* __restrict__ W,
    size_t w_stride,
    const int8_t* __restrict__ B,
    size_t b_stride,
    int row_base, int M, int n_tok,
    int c_start, int c_end,
    int lane,
    int32_t& d0, int32_t& d1, int32_t& d2, int32_t& d3
) {
    const int gid = lane >> 2;
    const int tid_g = lane & 3;
    const int r0 = row_base + gid;
    const int r1 = r0 + 8;
    const uint32_t* a_r0 = (r0 < M) ? reinterpret_cast<const uint32_t*>(W + static_cast<size_t>(r0) * w_stride) : nullptr;
    const uint32_t* a_r1 = (r1 < M) ? reinterpret_cast<const uint32_t*>(W + static_cast<size_t>(r1) * w_stride) : nullptr;
    const uint32_t* b_r = (gid < n_tok) ? reinterpret_cast<const uint32_t*>(B + static_cast<size_t>(gid) * b_stride) : nullptr;

    d0 = 0; d1 = 0; d2 = 0; d3 = 0;
    #pragma unroll 4
    for (int c = c_start; c < c_end; ++c) {
        const int k = c << 3;
        uint32_t a0 = (a_r0 != nullptr) ? __ldg(a_r0 + k + tid_g) : 0u;
        uint32_t a2 = (a_r0 != nullptr) ? __ldg(a_r0 + k + tid_g + 4) : 0u;
        uint32_t a1 = (a_r1 != nullptr) ? __ldg(a_r1 + k + tid_g) : 0u;
        uint32_t a3 = (a_r1 != nullptr) ? __ldg(a_r1 + k + tid_g + 4) : 0u;
        uint32_t b0 = (b_r != nullptr) ? b_r[k + tid_g] : 0u;
        uint32_t b1 = (b_r != nullptr) ? b_r[k + tid_g + 4] : 0u;
        asm volatile(
            "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
            : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3)
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
        );
    }
}
#endif

template <int MAX_T>
__device__ __forceinline__ void dot_i8_i8_dp4a_multi(
    const int8_t* __restrict__ a_mat,  // [tc, K], 16-byte aligned rows, K % 16 == 0
    const int8_t* __restrict__ b,      // [K], 16-byte aligned
    int K, int tc, int lane, int32_t out[MAX_T]
) {
    const int4* b4 = reinterpret_cast<const int4*>(b);
    const int4* a4 = reinterpret_cast<const int4*>(a_mat);
    const int n16 = K >> 4;
    #pragma unroll
    for (int t = 0; t < MAX_T; ++t) out[t] = 0;
    for (int i = lane; i < n16; i += 32) {
        int4 vb = b4[i];
        #pragma unroll
        for (int t = 0; t < MAX_T; ++t) {
            if (t < tc) {
                int4 va = a4[t * n16 + i];
                int32_t s = out[t];
                s = __dp4a(va.x, vb.x, s);
                s = __dp4a(va.y, vb.y, s);
                s = __dp4a(va.z, vb.z, s);
                s = __dp4a(va.w, vb.w, s);
                out[t] = s;
            }
        }
    }
}

__global__ void quantize_bf16_rows_i8_kernel(
    const uint8_t* control_raw,
    const int64_t* dir_meta,
    const __nv_bfloat16* __restrict__ x_in,   // [T, K], K % 16 == 0
    const int32_t* __restrict__ num_valid_ptr,
    int8_t* __restrict__ q_out,               // [T, K]
    float* __restrict__ sc_out,               // [T]
    int T_cap, int K
) {
    if (dir_meta[0] == 0 || dir_meta[12] != 0) return;
    const int n_tok = (num_valid_ptr != nullptr) ? min(T_cap, max(0, *num_valid_ptr)) : T_cap;
    const int t = blockIdx.x;
    if (t >= n_tok) return;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const __nv_bfloat16* row = x_in + static_cast<size_t>(t) * K;
    int8_t* qrow = q_out + static_cast<size_t>(t) * K;

    float amax = 0.0f;
    for (int j = tid; j < K; j += 256) {
        amax = fmaxf(amax, fabsf(__bfloat162float(row[j])));
    }
    amax = warp_max(amax);
    __shared__ float s_w[8];
    if (lane == 0) s_w[warp] = amax;
    __syncthreads();
    if (tid == 0) {
        float g = 0.0f;
        for (int w = 0; w < 8; ++w) g = fmaxf(g, s_w[w]);
        g = fmaxf(g, 1e-8f);
        s_w[0] = 127.0f / g;
        sc_out[t] = g * (1.0f / 127.0f);
    }
    __syncthreads();
    const float inv_sc = s_w[0];
    for (int j = tid; j < K; j += 256) {
        qrow[j] = static_cast<int8_t>(__float2int_rn(__bfloat162float(row[j]) * inv_sc));
    }
}

__device__ __forceinline__ float dot_bf16_uint4(
    const __nv_bfloat16* __restrict__ a,
    const __nv_bfloat16* __restrict__ b,
    int H, int lane, int stride
) {
    // Coalesced 16-byte (8 x bf16) vectorized dot product; H must be a multiple of 8.
    const uint4* a4 = reinterpret_cast<const uint4*>(a);
    const uint4* b4 = reinterpret_cast<const uint4*>(b);
    const int n4 = H >> 3;
    float acc = 0.0f;
    for (int i = lane; i < n4; i += stride) {
        uint4 va = a4[i];
        uint4 vb = b4[i];
        const __nv_bfloat162* pa = reinterpret_cast<const __nv_bfloat162*>(&va);
        const __nv_bfloat162* pb = reinterpret_cast<const __nv_bfloat162*>(&vb);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float2 fa = __bfloat1622float2(pa[k]);
            float2 fb = __bfloat1622float2(pb[k]);
            acc += fa.x * fb.x + fa.y * fb.y;
        }
    }
    return acc;
}

__device__ __forceinline__ float dot_f32_bf16_uint4(
    const float* __restrict__ a,
    const __nv_bfloat16* __restrict__ b,
    int H, int lane, int stride
) {
    const uint4* b4 = reinterpret_cast<const uint4*>(b);
    const int n4 = H >> 3;
    float acc = 0.0f;
    for (int i = lane; i < n4; i += stride) {
        uint4 vb = b4[i];
        const __nv_bfloat162* pb = reinterpret_cast<const __nv_bfloat162*>(&vb);
        const int base = i << 3;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float2 fb = __bfloat1622float2(pb[k]);
            acc += a[base + 2 * k] * fb.x + a[base + 2 * k + 1] * fb.y;
        }
    }
    return acc;
}

template <int MAX_T>
__device__ __forceinline__ void dot_f32_bf16_uint4_multi(
    const float* __restrict__ a_mat,  // [tc, stride_a], stride_a multiple of 8
    const __nv_bfloat16* __restrict__ b,
    int H, int stride_a, int tc, int lane, float out[MAX_T]
) {
    const uint4* b4 = reinterpret_cast<const uint4*>(b);
    const int n4 = H >> 3;
    const int sa4 = stride_a >> 2;
    const float4* a4 = reinterpret_cast<const float4*>(a_mat);
    #pragma unroll
    for (int t = 0; t < MAX_T; ++t) out[t] = 0.0f;
    for (int i = lane; i < n4; i += 32) {
        uint4 vb = b4[i];
        const __nv_bfloat162* pb = reinterpret_cast<const __nv_bfloat162*>(&vb);
        float2 f0 = __bfloat1622float2(pb[0]);
        float2 f1 = __bfloat1622float2(pb[1]);
        float2 f2 = __bfloat1622float2(pb[2]);
        float2 f3 = __bfloat1622float2(pb[3]);
        const int i2 = i << 1;
        #pragma unroll
        for (int t = 0; t < MAX_T; ++t) {
            if (t < tc) {
                float4 r0 = a4[t * sa4 + i2];
                float4 r1 = a4[t * sa4 + i2 + 1];
                out[t] += r0.x * f0.x + r0.y * f0.y + r0.z * f1.x + r0.w * f1.y
                        + r1.x * f2.x + r1.y * f2.y + r1.z * f3.x + r1.w * f3.y;
            }
        }
    }
}

template <int MAX_T>
__device__ __forceinline__ void dot_bf16_uint4_multi(
    const __nv_bfloat16* __restrict__ a_mat,  // [tc, H]
    const __nv_bfloat16* __restrict__ b,
    int H, int tc, int lane, float out[MAX_T]
) {
    const uint4* b4 = reinterpret_cast<const uint4*>(b);
    const int n4 = H >> 3;
    #pragma unroll
    for (int t = 0; t < MAX_T; ++t) out[t] = 0.0f;
    for (int i = lane; i < n4; i += 32) {
        uint4 vb = b4[i];
        const __nv_bfloat162* pb = reinterpret_cast<const __nv_bfloat162*>(&vb);
        float2 fb0 = __bfloat1622float2(pb[0]);
        float2 fb1 = __bfloat1622float2(pb[1]);
        float2 fb2 = __bfloat1622float2(pb[2]);
        float2 fb3 = __bfloat1622float2(pb[3]);
        #pragma unroll
        for (int t = 0; t < MAX_T; ++t) {
            if (t < tc) {
                uint4 va = reinterpret_cast<const uint4*>(a_mat + static_cast<size_t>(t) * H)[i];
                const __nv_bfloat162* pa = reinterpret_cast<const __nv_bfloat162*>(&va);
                float2 fa0 = __bfloat1622float2(pa[0]);
                float2 fa1 = __bfloat1622float2(pa[1]);
                float2 fa2 = __bfloat1622float2(pa[2]);
                float2 fa3 = __bfloat1622float2(pa[3]);
                out[t] += fa0.x * fb0.x + fa0.y * fb0.y
                        + fa1.x * fb1.x + fa1.y * fb1.y
                        + fa2.x * fb2.x + fa2.y * fb2.y
                        + fa3.x * fb3.x + fa3.y * fb3.y;
            }
        }
    }
}

// Per-row quantized INT8 packed format: shape [M, K + 16] int8_t where K % 16 == 0,
// bytes [0..K) store signed int8 weights, and bytes [K..K+4) store the FP32 row scale.
__device__ __forceinline__ float4 unpack_i8x4(uint32_t w) {
    return make_float4(
        static_cast<float>(static_cast<int8_t>(w & 0xffu)),
        static_cast<float>(static_cast<int8_t>((w >> 8) & 0xffu)),
        static_cast<float>(static_cast<int8_t>((w >> 16) & 0xffu)),
        static_cast<float>(static_cast<int8_t>((w >> 24) & 0xffu))
    );
}

__device__ __forceinline__ float dot_f32_i8_uint4_raw(
    const float* __restrict__ a,
    const int8_t* __restrict__ b,
    int K, int lane, int stride
) {
    // 8 x int8 (uint2 = 64-bit coalesced load) per lane matches the 8-element warp tiling
    // of BF16 so D=768 (96 chunks = 3.0 warps) and D_attn=256 (32 chunks = 1.0 warp) run at 100% lane occupancy.
    const uint2* b2 = reinterpret_cast<const uint2*>(b);
    const float4* a4 = reinterpret_cast<const float4*>(a);
    const int n8 = K >> 3;
    float acc = 0.0f;
    for (int i = lane; i < n8; i += stride) {
        uint2 vb = b2[i];
        float4 q0 = unpack_i8x4(vb.x);
        float4 q1 = unpack_i8x4(vb.y);
        const int i2 = i << 1;
        float4 r0 = a4[i2];
        float4 r1 = a4[i2 + 1];
        acc += r0.x * q0.x + r0.y * q0.y + r0.z * q0.z + r0.w * q0.w
             + r1.x * q1.x + r1.y * q1.y + r1.z * q1.z + r1.w * q1.w;
    }
    return acc;
}

template <int MAX_T>
__device__ __forceinline__ void dot_f32_i8_uint4_raw_multi(
    const float* __restrict__ a_mat,  // [tc, stride_a], stride_a multiple of 8
    const int8_t* __restrict__ b,
    int K, int stride_a, int tc, int lane, float out[MAX_T]
) {
    const uint2* b2 = reinterpret_cast<const uint2*>(b);
    const int n8 = K >> 3;
    const int sa4 = stride_a >> 2;
    const float4* a4 = reinterpret_cast<const float4*>(a_mat);
    #pragma unroll
    for (int t = 0; t < MAX_T; ++t) out[t] = 0.0f;
    for (int i = lane; i < n8; i += 32) {
        uint2 vb = b2[i];
        float4 q0 = unpack_i8x4(vb.x);
        float4 q1 = unpack_i8x4(vb.y);
        const int i2 = i << 1;
        #pragma unroll
        for (int t = 0; t < MAX_T; ++t) {
            if (t < tc) {
                const int base = t * sa4 + i2;
                float4 r0 = a4[base];
                float4 r1 = a4[base + 1];
                out[t] += r0.x * q0.x + r0.y * q0.y + r0.z * q0.z + r0.w * q0.w
                        + r1.x * q1.x + r1.y * q1.y + r1.z * q1.z + r1.w * q1.w;
            }
        }
    }
}

template <int MAX_T>
__device__ __forceinline__ void dot_bf16_i8_uint4_raw_multi(
    const __nv_bfloat16* __restrict__ a_mat,  // [tc, K]
    const int8_t* __restrict__ b,
    int K, int tc, int lane, float out[MAX_T]
) {
    const uint2* b2 = reinterpret_cast<const uint2*>(b);
    const int n8 = K >> 3;
    #pragma unroll
    for (int t = 0; t < MAX_T; ++t) out[t] = 0.0f;
    for (int i = lane; i < n8; i += 32) {
        uint2 vb = b2[i];
        float4 q0 = unpack_i8x4(vb.x);
        float4 q1 = unpack_i8x4(vb.y);
        #pragma unroll
        for (int t = 0; t < MAX_T; ++t) {
            if (t < tc) {
                uint4 va = reinterpret_cast<const uint4*>(a_mat + static_cast<size_t>(t) * K)[i];
                const __nv_bfloat162* pa = reinterpret_cast<const __nv_bfloat162*>(&va);
                float2 f0 = __bfloat1622float2(pa[0]);
                float2 f1 = __bfloat1622float2(pa[1]);
                float2 f2 = __bfloat1622float2(pa[2]);
                float2 f3 = __bfloat1622float2(pa[3]);
                out[t] += f0.x * q0.x + f0.y * q0.y + f1.x * q0.z + f1.y * q0.w
                        + f2.x * q1.x + f2.y * q1.y + f3.x * q1.z + f3.y * q1.w;
            }
        }
    }
}

template <typename WType>
__device__ __forceinline__ size_t w_row_stride(int K);
template <>
__device__ __forceinline__ size_t w_row_stride<__nv_bfloat16>(int K) { return static_cast<size_t>(K); }
template <>
__device__ __forceinline__ size_t w_row_stride<int8_t>(int K) { return static_cast<size_t>(K + 16); }

template <typename WType>
__device__ __forceinline__ float w_row_scale(const WType* row, int K);
template <>
__device__ __forceinline__ float w_row_scale<__nv_bfloat16>(const __nv_bfloat16*, int) { return 1.0f; }
template <>
__device__ __forceinline__ float w_row_scale<int8_t>(const int8_t* row, int K) {
    return *reinterpret_cast<const float*>(row + K);
}

template <typename WType>
__device__ __forceinline__ float w_elem_f32(const WType* row, int col, int K);
template <>
__device__ __forceinline__ float w_elem_f32<__nv_bfloat16>(const __nv_bfloat16* row, int col, int) {
    return __bfloat162float(row[col]);
}
template <>
__device__ __forceinline__ float w_elem_f32<int8_t>(const int8_t* row, int col, int K) {
    return static_cast<float>(row[col]) * (*reinterpret_cast<const float*>(row + K));
}

template <typename WType>
__device__ __forceinline__ float dot_f32_w(
    const float* __restrict__ a, const WType* __restrict__ w_mat, int row, int K, int lane, int stride
) {
    const WType* wp = w_mat + static_cast<size_t>(row) * w_row_stride<WType>(K);
    if constexpr (std::is_same<WType, int8_t>::value) {
        return dot_f32_i8_uint4_raw(a, wp, K, lane, stride) * w_row_scale<int8_t>(wp, K);
    } else {
        return dot_f32_bf16_uint4(a, wp, K, lane, stride);
    }
}

template <typename WType, int MAX_T>
__device__ __forceinline__ void dot_f32_w_multi(
    const float* __restrict__ a_mat, const WType* __restrict__ w_mat, int row,
    int K, int stride_a, int tc, int lane, float out[MAX_T]
) {
    const WType* wp = w_mat + static_cast<size_t>(row) * w_row_stride<WType>(K);
    if constexpr (std::is_same<WType, int8_t>::value) {
        dot_f32_i8_uint4_raw_multi<MAX_T>(a_mat, wp, K, stride_a, tc, lane, out);
        const float sc = w_row_scale<int8_t>(wp, K);
        #pragma unroll
        for (int t = 0; t < MAX_T; ++t) out[t] *= sc;
    } else {
        dot_f32_bf16_uint4_multi<MAX_T>(a_mat, wp, K, stride_a, tc, lane, out);
    }
}

template <typename WType, int MAX_T>
__device__ __forceinline__ void dot_f32_w_pair_multi(
    const float* __restrict__ a0_mat, const float* __restrict__ a1_mat,
    const WType* __restrict__ w_mat, int row,
    int D, int tc, int lane, float out[MAX_T]
) {
    const WType* wp = w_mat + static_cast<size_t>(row) * w_row_stride<WType>(2 * D);
    float d0[MAX_T], d1[MAX_T];
    if constexpr (std::is_same<WType, int8_t>::value) {
        dot_f32_i8_uint4_raw_multi<MAX_T>(a0_mat, wp, D, D, tc, lane, d0);
        dot_f32_i8_uint4_raw_multi<MAX_T>(a1_mat, wp + D, D, D, tc, lane, d1);
        const float sc = w_row_scale<int8_t>(wp, 2 * D);
        #pragma unroll
        for (int t = 0; t < MAX_T; ++t) out[t] = (d0[t] + d1[t]) * sc;
    } else {
        dot_f32_bf16_uint4_multi<MAX_T>(a0_mat, wp, D, D, tc, lane, d0);
        dot_f32_bf16_uint4_multi<MAX_T>(a1_mat, wp + D, D, D, tc, lane, d1);
        #pragma unroll
        for (int t = 0; t < MAX_T; ++t) out[t] = d0[t] + d1[t];
    }
}

template <typename WType, int MAX_T>
__device__ __forceinline__ void dot_bf16_w_multi(
    const __nv_bfloat16* __restrict__ a_mat, const WType* __restrict__ w_mat, int row,
    int K, int tc, int lane, float out[MAX_T]
) {
    const WType* wp = w_mat + static_cast<size_t>(row) * w_row_stride<WType>(K);
    if constexpr (std::is_same<WType, int8_t>::value) {
        dot_bf16_i8_uint4_raw_multi<MAX_T>(a_mat, wp, K, tc, lane, out);
        const float sc = w_row_scale<int8_t>(wp, K);
        #pragma unroll
        for (int t = 0; t < MAX_T; ++t) out[t] *= sc;
    } else {
        dot_bf16_uint4_multi<MAX_T>(a_mat, wp, K, tc, lane, out);
    }
}

template <typename WType, int MAX_T>
__device__ __forceinline__ void dot_bf16_w_pair_multi(
    const __nv_bfloat16* __restrict__ a0_mat, const __nv_bfloat16* __restrict__ a1_mat,
    const WType* __restrict__ w_mat, int row,
    int D, int tc, int lane, float out[MAX_T]
) {
    const WType* wp = w_mat + static_cast<size_t>(row) * w_row_stride<WType>(2 * D);
    float d0[MAX_T], d1[MAX_T];
    if constexpr (std::is_same<WType, int8_t>::value) {
        dot_bf16_i8_uint4_raw_multi<MAX_T>(a0_mat, wp, D, tc, lane, d0);
        dot_bf16_i8_uint4_raw_multi<MAX_T>(a1_mat, wp + D, D, tc, lane, d1);
        const float sc = w_row_scale<int8_t>(wp, 2 * D);
        #pragma unroll
        for (int t = 0; t < MAX_T; ++t) out[t] = (d0[t] + d1[t]) * sc;
    } else {
        dot_bf16_uint4_multi<MAX_T>(a0_mat, wp, D, tc, lane, d0);
        dot_bf16_uint4_multi<MAX_T>(a1_mat, wp + D, D, tc, lane, d1);
        #pragma unroll
        for (int t = 0; t < MAX_T; ++t) out[t] = d0[t] + d1[t];
    }
}

// ==================== Kernel 3: ShadowRecurDepthAttn Predictor (D <= 1024) ====================
// Shared canonical input + per-layer LoRA-r + expert embedding -> continuous cross-layer GRU
// state s_l -> 4-head causal depth-axis self-attention over [s_0..s_l] -> shared 4-block
// FiLM-modulated SwiGLU trunk -> optional NVMe block -> folded Q_eff dual-horizon scoring.

__global__ void shadow_ctx_lo_kernel(
    const uint8_t* control_raw,
    const int64_t* dir_meta,
    const __nv_bfloat16* __restrict__ ctx_in,      // [T, H]
    const int32_t* __restrict__ num_valid_ptr,
    const __nv_bfloat16* __restrict__ ctx_norm_w,  // [H]
    const __nv_bfloat16* __restrict__ fc1_w,       // [R_ctx, H]
    const __nv_bfloat16* __restrict__ fc1_b,       // [R_ctx]
    float* __restrict__ a_out,                     // [T, R_ctx]
    int T_cap, int H, int R_ctx
) {
    if (dir_meta[0] == 0 || dir_meta[12] != 0) return;
    const int n_tok = min(8, (num_valid_ptr != nullptr) ? min(T_cap, max(0, *num_valid_ptr)) : T_cap);
    if (n_tok <= 0) return;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int r = blockIdx.x * 8 + warp;
    const float inv_H = 1.0f / static_cast<float>(H);
    const int n4 = H >> 3;

    __shared__ float s_inv_rms[8];
    __shared__ float s_red[8];

    // Pass 1: per-token RMSNorm inverse RMS across H (no smem cap on H)
    for (int t = 0; t < n_tok; ++t) {
        const uint4* x4 = reinterpret_cast<const uint4*>(ctx_in + static_cast<size_t>(t) * H);
        float sq = 0.0f;
        for (int i = tid; i < n4; i += 256) {
            uint4 vx = x4[i];
            const __nv_bfloat162* px = reinterpret_cast<const __nv_bfloat162*>(&vx);
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float2 fx = __bfloat1622float2(px[k]);
                sq += fx.x * fx.x + fx.y * fx.y;
            }
        }
        sq = warp_sum(sq);
        if (lane == 0) s_red[warp] = sq;
        __syncthreads();
        if (tid == 0) {
            float tot = 0.0f;
            for (int w = 0; w < 8; ++w) tot += s_red[w];
            s_inv_rms[t] = rsqrtf(tot * inv_H + 1e-5f);
        }
        __syncthreads();
    }

    // Pass 2: fused RMSNorm + fc1 GEMV + SiLU (4-token tiling amortizes norm_w and fc1_w)
    if (r < R_ctx) {
        const uint4* nw4 = reinterpret_cast<const uint4*>(ctx_norm_w);
        const uint4* w4 = reinterpret_cast<const uint4*>(fc1_w + static_cast<size_t>(r) * H);
        const float br = __bfloat162float(fc1_b[r]);
        for (int t0 = 0; t0 < n_tok; t0 += 4) {
            const int tc = min(4, n_tok - t0);
            float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            for (int i = lane; i < n4; i += 32) {
                uint4 vnw = nw4[i];
                uint4 vw = w4[i];
                const __nv_bfloat162* pnw = reinterpret_cast<const __nv_bfloat162*>(&vnw);
                const __nv_bfloat162* pw = reinterpret_cast<const __nv_bfloat162*>(&vw);
                float2 nw0 = __bfloat1622float2(pnw[0]);
                float2 nw1 = __bfloat1622float2(pnw[1]);
                float2 nw2 = __bfloat1622float2(pnw[2]);
                float2 nw3 = __bfloat1622float2(pnw[3]);
                float2 w0 = __bfloat1622float2(pw[0]);
                float2 w1 = __bfloat1622float2(pw[1]);
                float2 w2 = __bfloat1622float2(pw[2]);
                float2 w3 = __bfloat1622float2(pw[3]);
                float2 eff0 = make_float2(nw0.x * w0.x, nw0.y * w0.y);
                float2 eff1 = make_float2(nw1.x * w1.x, nw1.y * w1.y);
                float2 eff2 = make_float2(nw2.x * w2.x, nw2.y * w2.y);
                float2 eff3 = make_float2(nw3.x * w3.x, nw3.y * w3.y);
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    if (k < tc) {
                        uint4 vx = reinterpret_cast<const uint4*>(ctx_in + static_cast<size_t>(t0 + k) * H)[i];
                        const __nv_bfloat162* px = reinterpret_cast<const __nv_bfloat162*>(&vx);
                        float2 x0 = __bfloat1622float2(px[0]);
                        float2 x1 = __bfloat1622float2(px[1]);
                        float2 x2 = __bfloat1622float2(px[2]);
                        float2 x3 = __bfloat1622float2(px[3]);
                        acc[k] += x0.x * eff0.x + x0.y * eff0.y
                                + x1.x * eff1.x + x1.y * eff1.y
                                + x2.x * eff2.x + x2.y * eff2.y
                                + x3.x * eff3.x + x3.y * eff3.y;
                    }
                }
            }
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                if (k < tc) {
                    float s = warp_sum(acc[k]) * s_inv_rms[t0 + k];
                    if (lane == 0) {
                        a_out[static_cast<size_t>(t0 + k) * R_ctx + r] = silu_f(s + br);
                    }
                }
            }
        }
    }
}

__global__ void shadow_ctx_hi_kernel(
    const uint8_t* control_raw,
    const int64_t* dir_meta,
    const float* __restrict__ a_in,               // [T, R_ctx]
    const int32_t* __restrict__ num_valid_ptr,
    const __nv_bfloat16* __restrict__ fc2_w,      // [D, R_ctx]
    const __nv_bfloat16* __restrict__ fc2_b,      // [D]
    const __nv_bfloat16* __restrict__ h0_gate,    // [D] or nullptr
    float* __restrict__ s_ctx_out,                // [T, D]
    float* __restrict__ s_state_out,              // [T, D] or nullptr
    int ctx_mode, int T_cap, int R_ctx, int D
) {
    if (dir_meta[0] == 0 || dir_meta[12] != 0) return;
    const int n_tok = min(8, (num_valid_ptr != nullptr) ? min(T_cap, max(0, *num_valid_ptr)) : T_cap);
    if (n_tok <= 0) return;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int d = blockIdx.x * 8 + warp;

    __shared__ float s_a[2 * 1024];

    const __nv_bfloat16* w2 = (d < D) ? (fc2_w + static_cast<size_t>(d) * R_ctx) : nullptr;
    const float bd = (d < D) ? __bfloat162float(fc2_b[d]) : 0.0f;
    const float gd = (d < D && ctx_mode == 2 && h0_gate != nullptr) ? __bfloat162float(h0_gate[d]) : 1.0f;

    for (int t0 = 0; t0 < n_tok; t0 += 2) {
        const int tc = min(2, n_tok - t0);
        for (int k = 0; k < tc; ++k) {
            for (int j = tid; j < R_ctx; j += 256) {
                s_a[k * R_ctx + j] = a_in[static_cast<size_t>(t0 + k) * R_ctx + j];
            }
        }
        __syncthreads();
        if (d < D) {
            float acc[2];
            dot_f32_bf16_uint4_multi<2>(s_a, w2, R_ctx, R_ctx, tc, lane, acc);
            #pragma unroll
            for (int k = 0; k < 2; ++k) {
                if (k < tc) {
                    float val = warp_sum(acc[k]) + bd;
                    if (lane == 0) {
                        const size_t idx = static_cast<size_t>(t0 + k) * D + d;
                        s_ctx_out[idx] = val;
                        if (s_state_out != nullptr) {
                            s_state_out[idx] = (ctx_mode == 2) ? (gd * val) : val;
                        }
                    }
                }
            }
        }
        __syncthreads();
    }
}

__global__ void shadow_init_h0_null_kernel(
    const uint8_t* control_raw,
    const int64_t* dir_meta,
    const int32_t* __restrict__ num_valid_ptr,
    const __nv_bfloat16* __restrict__ h0_null,    // [D]
    float* __restrict__ s_state_out,              // [T, D]
    int T_cap, int D
) {
    if (dir_meta[0] == 0 || dir_meta[12] != 0) return;
    const int n_tok = min(8, (num_valid_ptr != nullptr) ? min(T_cap, max(0, *num_valid_ptr)) : T_cap);
    if (n_tok <= 0) return;
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d < D) {
        const float v = __bfloat162float(h0_null[d]);
        for (int t = 0; t < n_tok; ++t) {
            s_state_out[static_cast<size_t>(t) * D + d] = v;
        }
    }
}

template <typename WType, int MAX_T>
__global__ void shadow_encode_lo_kernel(
    const uint8_t* control_raw,
    const int64_t* dir_meta,
    const __nv_bfloat16* __restrict__ h_in,     // [T, H]
    const int8_t* __restrict__ h_q_in,          // optional [T, H] int8 (when WType==int8_t)
    const float* __restrict__ h_sc_in,          // optional [T]
    const int32_t* __restrict__ route_ids,      // [T, top_k]
    const float* __restrict__ route_weights,    // [T, top_k]
    const int32_t* __restrict__ num_valid_ptr,
    const WType* __restrict__ lora_a,           // [R_in, H] (1/h_scale pre-folded!)
    const WType* __restrict__ e_emb,            // [E, E_dim]
    float* __restrict__ a_out,                  // [T, R_in]
    float* __restrict__ e_out,                  // [T, E_dim]
    int T_cap, int H, int E, int top_k, int R_in, int E_dim
) {
    if (dir_meta[0] == 0 || dir_meta[12] != 0) return;
    const int n_tok = (num_valid_ptr != nullptr) ? min(T_cap, max(0, *num_valid_ptr)) : T_cap;
    if (n_tok <= 0) return;

    const int lane = threadIdx.x;
    const int c = blockIdx.x;

    if (c < R_in) {
        if constexpr (std::is_same<WType, int8_t>::value) {
            if (h_q_in != nullptr && h_sc_in != nullptr) {
                const int8_t* wp = lora_a + static_cast<size_t>(c) * w_row_stride<int8_t>(H);
                int32_t acc[MAX_T];
                dot_i8_i8_dp4a_multi<MAX_T>(h_q_in, wp, H, n_tok, lane, acc);
                const float wsc = w_row_scale<int8_t>(wp, H);
                #pragma unroll
                for (int k = 0; k < MAX_T; ++k) {
                    if (k < n_tok) {
                        int32_t s = warp_sum_i32(acc[k]);
                        if (lane == 0) a_out[k * R_in + c] = static_cast<float>(s) * (h_sc_in[k] * wsc);
                    }
                }
            } else {
                float acc[MAX_T];
                dot_bf16_w_multi<int8_t, MAX_T>(h_in, lora_a, c, H, n_tok, lane, acc);
                #pragma unroll
                for (int k = 0; k < MAX_T; ++k) {
                    if (k < n_tok) {
                        float s = warp_sum(acc[k]);
                        if (lane == 0) a_out[k * R_in + c] = s;
                    }
                }
            }
        } else {
            float acc[MAX_T];
            dot_bf16_w_multi<WType, MAX_T>(h_in, lora_a, c, H, n_tok, lane, acc);
            #pragma unroll
            for (int k = 0; k < MAX_T; ++k) {
                if (k < n_tok) {
                    float s = warp_sum(acc[k]);
                    if (lane == 0) a_out[k * R_in + c] = s;
                }
            }
        }
    }
    if (c < E_dim && lane < n_tok) {
        const size_t e_stride = w_row_stride<WType>(E_dim);
        const int t = lane;
        float val = 0.0f;
        for (int k = 0; k < top_k; ++k) {
            int e = route_ids[t * top_k + k];
            float wk = route_weights[t * top_k + k];
            if (e >= 0 && e < E && wk != 0.0f) {
                val += wk * w_elem_f32<WType>(e_emb + static_cast<size_t>(e) * e_stride, c, E_dim);
            }
        }
        e_out[t * E_dim + c] = val;
    }
}

template <typename WType, int MAX_T>
__global__ void shadow_encode_hi_kernel(
    const uint8_t* control_raw,
    const int64_t* dir_meta,
    const __nv_bfloat16* __restrict__ h_in,         // [T, H]
    const int8_t* __restrict__ h_q_in,              // optional [T, H] int8
    const float* __restrict__ h_sc_in,              // optional [T]
    const float* __restrict__ a_in,                 // [T, R_in]
    const float* __restrict__ e_in,                 // [T, E_dim]
    const int32_t* __restrict__ num_valid_ptr,
    const WType* __restrict__ shared_pin,           // [D, H]
    const WType* __restrict__ lora_b,               // [D, R_in]
    const WType* __restrict__ e_up,                 // [D, E_dim]
    const __nv_bfloat16* __restrict__ p_in_b,       // [D]
    float* __restrict__ u_out,                      // [T, D] (or shadow_state directly if layer == 0!)
    int T_cap, int H, int D, int R_in, int E_dim, float inv_h_scale, int add_to_out = 0
) {
    if (dir_meta[0] == 0 || dir_meta[12] != 0) return;
    const int n_tok = (num_valid_ptr != nullptr) ? min(T_cap, max(0, *num_valid_ptr)) : T_cap;
    if (n_tok <= 0) return;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int d = blockIdx.x * 4 + warp;

    if constexpr (std::is_same<WType, int8_t>::value) {
        __shared__ int8_t s_aq[MAX_T * 512];
        __shared__ int8_t s_eq[MAX_T * 512];
        __shared__ float s_asc[MAX_T];
        __shared__ float s_esc[MAX_T];
        for (int t = warp; t < n_tok; t += 4) {
            float am_a = 0.0f;
            for (int j = lane; j < R_in; j += 32) am_a = fmaxf(am_a, fabsf(a_in[t * R_in + j]));
            am_a = fmaxf(__shfl_sync(0xffffffffu, warp_max(am_a), 0), 1e-8f);
            float inv_a = 127.0f / am_a;
            if (lane == 0) s_asc[t] = am_a * (1.0f / 127.0f);
            for (int j = lane; j < R_in; j += 32) s_aq[t * R_in + j] = static_cast<int8_t>(__float2int_rn(a_in[t * R_in + j] * inv_a));

            float am_e = 0.0f;
            for (int j = lane; j < E_dim; j += 32) am_e = fmaxf(am_e, fabsf(e_in[t * E_dim + j]));
            am_e = fmaxf(__shfl_sync(0xffffffffu, warp_max(am_e), 0), 1e-8f);
            float inv_e = 127.0f / am_e;
            if (lane == 0) s_esc[t] = am_e * (1.0f / 127.0f);
            for (int j = lane; j < E_dim; j += 32) s_eq[t * E_dim + j] = static_cast<int8_t>(__float2int_rn(e_in[t * E_dim + j] * inv_e));
        }
        __syncthreads();
        if (d < D) {
            const float bd = __bfloat162float(p_in_b[d]);
            float sp_v[MAX_T];
            if (h_q_in != nullptr && h_sc_in != nullptr) {
                const int8_t* wp = shared_pin + static_cast<size_t>(d) * w_row_stride<int8_t>(H);
                int32_t dp[MAX_T];
                dot_i8_i8_dp4a_multi<MAX_T>(h_q_in, wp, H, n_tok, lane, dp);
                const float wsc = w_row_scale<int8_t>(wp, H);
                #pragma unroll
                for (int k = 0; k < MAX_T; ++k) {
                    sp_v[k] = (k < n_tok) ? (static_cast<float>(warp_sum_i32(dp[k])) * (h_sc_in[k] * wsc)) : 0.0f;
                }
            } else {
                float dp[MAX_T];
                dot_bf16_w_multi<int8_t, MAX_T>(h_in, shared_pin, d, H, n_tok, lane, dp);
                #pragma unroll
                for (int k = 0; k < MAX_T; ++k) sp_v[k] = (k < n_tok) ? warp_sum(dp[k]) : 0.0f;
            }
            const int8_t* wb = lora_b + static_cast<size_t>(d) * w_row_stride<int8_t>(R_in);
            const int8_t* we = e_up + static_cast<size_t>(d) * w_row_stride<int8_t>(E_dim);
            int32_t db[MAX_T], de[MAX_T];
            dot_i8_i8_dp4a_multi<MAX_T>(s_aq, wb, R_in, n_tok, lane, db);
            dot_i8_i8_dp4a_multi<MAX_T>(s_eq, we, E_dim, n_tok, lane, de);
            const float wsb = w_row_scale<int8_t>(wb, R_in);
            const float wse = w_row_scale<int8_t>(we, E_dim);
            #pragma unroll
            for (int k = 0; k < MAX_T; ++k) {
                if (k < n_tok) {
                    float sb = static_cast<float>(warp_sum_i32(db[k])) * (s_asc[k] * wsb);
                    float se = static_cast<float>(warp_sum_i32(de[k])) * (s_esc[k] * wse);
                    if (lane == 0) {
                        const float val = inv_h_scale * sp_v[k] + sb + se + bd;
                        const size_t idx = static_cast<size_t>(k) * D + d;
                        u_out[idx] = add_to_out ? (u_out[idx] + val) : val;
                    }
                }
            }
        }
    } else {
        __shared__ float s_a[MAX_T * 512];
        __shared__ float s_e[MAX_T * 512];
        const int n_a = n_tok * R_in;
        for (int idx = tid; idx < n_a; idx += 128) s_a[idx] = a_in[idx];
        const int n_e = n_tok * E_dim;
        for (int idx = tid; idx < n_e; idx += 128) s_e[idx] = e_in[idx];
        __syncthreads();
        if (d < D) {
            const float bd = __bfloat162float(p_in_b[d]);
            float dp[MAX_T], db[MAX_T], de[MAX_T];
            dot_bf16_w_multi<WType, MAX_T>(h_in, shared_pin, d, H, n_tok, lane, dp);
            dot_f32_w_multi<WType, MAX_T>(s_a, lora_b, d, R_in, R_in, n_tok, lane, db);
            dot_f32_w_multi<WType, MAX_T>(s_e, e_up, d, E_dim, E_dim, n_tok, lane, de);
            #pragma unroll
            for (int k = 0; k < MAX_T; ++k) {
                if (k < n_tok) {
                    float sp = warp_sum(dp[k]);
                    float sb = warp_sum(db[k]);
                    float se = warp_sum(de[k]);
                    if (lane == 0) {
                        const float val = inv_h_scale * sp + sb + se + bd;
                        const size_t idx = static_cast<size_t>(k) * D + d;
                        u_out[idx] = add_to_out ? (u_out[idx] + val) : val;
                    }
                }
            }
        }
    }
}

template <typename WType, int MAX_T>
__global__ void shadow_gru_norm_gate_kernel(
    const uint8_t* control_raw,
    const int64_t* dir_meta,
    const float* __restrict__ s_prev,          // [T, D]
    const float* __restrict__ u_in,            // [T, D]
    const int32_t* __restrict__ num_valid_ptr,
    const __nv_bfloat16* __restrict__ ns_w,    // [D]
    const __nv_bfloat16* __restrict__ nu_w,    // [D]
    const WType* __restrict__ wz,              // [D, 2*D]
    const __nv_bfloat16* __restrict__ bz,      // [D]
    const WType* __restrict__ wr,              // [D, 2*D]
    const __nv_bfloat16* __restrict__ br,      // [D]
    float* __restrict__ z_out,                 // [T, D]
    float* __restrict__ rsn_out,               // [T, D]
    float* __restrict__ un_out,                // [T, D]
    int T_cap, int D
) {
    if (dir_meta[0] == 0 || dir_meta[12] != 0) return;
    const int n_tok = (num_valid_ptr != nullptr) ? min(T_cap, max(0, *num_valid_ptr)) : T_cap;
    if (n_tok <= 0) return;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int d = blockIdx.x * 4 + warp;
    const float inv_D = 1.0f / static_cast<float>(D);

    if constexpr (std::is_same<WType, int8_t>::value) {
        __shared__ int8_t s_snq[MAX_T * 1024];
        __shared__ int8_t s_unq[MAX_T * 1024];
        __shared__ float s_ssc[MAX_T];
        __shared__ float s_usc[MAX_T];
        for (int t = warp; t < n_tok; t += 4) {
            float sq_s = 0.0f, sq_u = 0.0f;
            for (int j = lane; j < D; j += 32) {
                float vs = s_prev[t * D + j];
                float vu = u_in[t * D + j];
                sq_s += vs * vs;
                sq_u += vu * vu;
            }
            sq_s = __shfl_sync(0xffffffffu, warp_sum(sq_s), 0);
            sq_u = __shfl_sync(0xffffffffu, warp_sum(sq_u), 0);
            const float rs = rsqrtf(sq_s * inv_D + 1e-5f);
            const float ru = rsqrtf(sq_u * inv_D + 1e-5f);
            float am_s = 0.0f, am_u = 0.0f;
            for (int j = lane; j < D; j += 32) {
                am_s = fmaxf(am_s, fabsf(s_prev[t * D + j] * rs * __bfloat162float(ns_w[j])));
                am_u = fmaxf(am_u, fabsf(u_in[t * D + j] * ru * __bfloat162float(nu_w[j])));
            }
            am_s = fmaxf(__shfl_sync(0xffffffffu, warp_max(am_s), 0), 1e-8f);
            am_u = fmaxf(__shfl_sync(0xffffffffu, warp_max(am_u), 0), 1e-8f);
            const float inv_s = 127.0f / am_s;
            const float inv_u = 127.0f / am_u;
            if (lane == 0) {
                s_ssc[t] = am_s * (1.0f / 127.0f);
                s_usc[t] = am_u * (1.0f / 127.0f);
            }
            for (int j = lane; j < D; j += 32) {
                float sn = s_prev[t * D + j] * rs * __bfloat162float(ns_w[j]);
                float un = u_in[t * D + j] * ru * __bfloat162float(nu_w[j]);
                s_snq[t * D + j] = static_cast<int8_t>(__float2int_rn(sn * inv_s));
                s_unq[t * D + j] = static_cast<int8_t>(__float2int_rn(un * inv_u));
            }
        }
        __syncthreads();
        if (d < D) {
            const size_t row_s = w_row_stride<int8_t>(2 * D);
            const int8_t* wzp = wz + static_cast<size_t>(d) * row_s;
            const int8_t* wrp = wr + static_cast<size_t>(d) * row_s;
            const float wsc_z = w_row_scale<int8_t>(wzp, 2 * D);
            const float wsc_r = w_row_scale<int8_t>(wrp, 2 * D);
            int32_t d0[MAX_T], d1[MAX_T];
            dot_i8_i8_dp4a_multi<MAX_T>(s_snq, wzp, D, n_tok, lane, d0);
            dot_i8_i8_dp4a_multi<MAX_T>(s_unq, wzp + D, D, n_tok, lane, d1);
            const float bzd = __bfloat162float(bz[d]);
            #pragma unroll
            for (int k = 0; k < MAX_T; ++k) {
                if (k < n_tok) {
                    float dz = (static_cast<float>(warp_sum_i32(d0[k])) * s_ssc[k]
                              + static_cast<float>(warp_sum_i32(d1[k])) * s_usc[k]) * wsc_z;
                    if (lane == 0) z_out[k * D + d] = 1.0f / (1.0f + __expf(-(dz + bzd)));
                }
            }
            dot_i8_i8_dp4a_multi<MAX_T>(s_snq, wrp, D, n_tok, lane, d0);
            dot_i8_i8_dp4a_multi<MAX_T>(s_unq, wrp + D, D, n_tok, lane, d1);
            const float brd = __bfloat162float(br[d]);
            #pragma unroll
            for (int k = 0; k < MAX_T; ++k) {
                if (k < n_tok) {
                    float dr = (static_cast<float>(warp_sum_i32(d0[k])) * s_ssc[k]
                              + static_cast<float>(warp_sum_i32(d1[k])) * s_usc[k]) * wsc_r;
                    if (lane == 0) {
                        float r = 1.0f / (1.0f + __expf(-(dr + brd)));
                        rsn_out[k * D + d] = r * (static_cast<float>(s_snq[k * D + d]) * s_ssc[k]);
                        un_out[k * D + d] = static_cast<float>(s_unq[k * D + d]) * s_usc[k];
                    }
                }
            }
        }
    } else {
        __shared__ __nv_bfloat16 s_sn[MAX_T * 1024];
        __shared__ __nv_bfloat16 s_un[MAX_T * 1024];
        for (int t = warp; t < n_tok; t += 4) {
            float sq_s = 0.0f, sq_u = 0.0f;
            for (int j = lane; j < D; j += 32) {
                float vs = s_prev[t * D + j];
                float vu = u_in[t * D + j];
                sq_s += vs * vs;
                sq_u += vu * vu;
            }
            sq_s = __shfl_sync(0xffffffffu, warp_sum(sq_s), 0);
            sq_u = __shfl_sync(0xffffffffu, warp_sum(sq_u), 0);
            const float rs = rsqrtf(sq_s * inv_D + 1e-5f);
            const float ru = rsqrtf(sq_u * inv_D + 1e-5f);
            for (int j = lane; j < D; j += 32) {
                float sn = s_prev[t * D + j] * rs * __bfloat162float(ns_w[j]);
                float un = u_in[t * D + j] * ru * __bfloat162float(nu_w[j]);
                s_sn[t * D + j] = __float2bfloat16(sn);
                s_un[t * D + j] = __float2bfloat16(un);
            }
        }
        __syncthreads();
        if (d < D) {
            float dz_acc[MAX_T];
            dot_bf16_w_pair_multi<WType, MAX_T>(s_sn, s_un, wz, d, D, n_tok, lane, dz_acc);
            const float bzd = __bfloat162float(bz[d]);
            #pragma unroll
            for (int k = 0; k < MAX_T; ++k) {
                if (k < n_tok) {
                    float dz = warp_sum(dz_acc[k]);
                    if (lane == 0) z_out[k * D + d] = 1.0f / (1.0f + __expf(-(dz + bzd)));
                }
            }
            float dr_acc[MAX_T];
            dot_bf16_w_pair_multi<WType, MAX_T>(s_sn, s_un, wr, d, D, n_tok, lane, dr_acc);
            const float brd = __bfloat162float(br[d]);
            #pragma unroll
            for (int k = 0; k < MAX_T; ++k) {
                if (k < n_tok) {
                    float dr = warp_sum(dr_acc[k]);
                    if (lane == 0) {
                        float r = 1.0f / (1.0f + __expf(-(dr + brd)));
                        rsn_out[k * D + d] = r * __bfloat162float(s_sn[k * D + d]);
                        un_out[k * D + d] = __bfloat162float(s_un[k * D + d]);
                    }
                }
            }
        }
    }
}

template <typename WType, int MAX_T>
__global__ void shadow_gru_cand_kernel(
    const uint8_t* control_raw,
    const int64_t* dir_meta,
    float* __restrict__ s_state,               // [T, D] updated in-place!
    const float* __restrict__ z_in,            // [T, D]
    const float* __restrict__ rsn_in,          // [T, D]
    const float* __restrict__ un_in,           // [T, D]
    const int32_t* __restrict__ num_valid_ptr,
    const WType* __restrict__ wc,              // [D, 2*D]
    const __nv_bfloat16* __restrict__ bc,      // [D]
    int T_cap, int D
) {
    if (dir_meta[0] == 0 || dir_meta[12] != 0) return;
    const int n_tok = (num_valid_ptr != nullptr) ? min(T_cap, max(0, *num_valid_ptr)) : T_cap;
    if (n_tok <= 0) return;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int d = blockIdx.x * 4 + warp;

    if constexpr (std::is_same<WType, int8_t>::value) {
        __shared__ int8_t s_rq[MAX_T * 1024];
        __shared__ int8_t s_uq[MAX_T * 1024];
        __shared__ float s_rsc[MAX_T];
        __shared__ float s_usc[MAX_T];
        for (int t = warp; t < n_tok; t += 4) {
            float am_r = 0.0f, am_u = 0.0f;
            for (int j = lane; j < D; j += 32) {
                am_r = fmaxf(am_r, fabsf(rsn_in[t * D + j]));
                am_u = fmaxf(am_u, fabsf(un_in[t * D + j]));
            }
            am_r = fmaxf(__shfl_sync(0xffffffffu, warp_max(am_r), 0), 1e-8f);
            am_u = fmaxf(__shfl_sync(0xffffffffu, warp_max(am_u), 0), 1e-8f);
            const float inv_r = 127.0f / am_r;
            const float inv_u = 127.0f / am_u;
            if (lane == 0) {
                s_rsc[t] = am_r * (1.0f / 127.0f);
                s_usc[t] = am_u * (1.0f / 127.0f);
            }
            for (int j = lane; j < D; j += 32) {
                s_rq[t * D + j] = static_cast<int8_t>(__float2int_rn(rsn_in[t * D + j] * inv_r));
                s_uq[t * D + j] = static_cast<int8_t>(__float2int_rn(un_in[t * D + j] * inv_u));
            }
        }
        __syncthreads();
        if (d < D) {
            const int8_t* wcp = wc + static_cast<size_t>(d) * w_row_stride<int8_t>(2 * D);
            const float wsc = w_row_scale<int8_t>(wcp, 2 * D);
            int32_t d0[MAX_T], d1[MAX_T];
            dot_i8_i8_dp4a_multi<MAX_T>(s_rq, wcp, D, n_tok, lane, d0);
            dot_i8_i8_dp4a_multi<MAX_T>(s_uq, wcp + D, D, n_tok, lane, d1);
            const float bcd = __bfloat162float(bc[d]);
            #pragma unroll
            for (int k = 0; k < MAX_T; ++k) {
                if (k < n_tok) {
                    float dc = (static_cast<float>(warp_sum_i32(d0[k])) * s_rsc[k]
                              + static_cast<float>(warp_sum_i32(d1[k])) * s_usc[k]) * wsc;
                    if (lane == 0) {
                        float cand = silu_f(dc + bcd);
                        float z = z_in[k * D + d];
                        float prev = s_state[k * D + d];
                        s_state[k * D + d] = (1.0f - z) * prev + z * cand;
                    }
                }
            }
        }
    } else {
        __shared__ __nv_bfloat16 s_rsn[MAX_T * 1024];
        __shared__ __nv_bfloat16 s_un[MAX_T * 1024];
        const int tot = n_tok * D;
        for (int idx = tid; idx < tot; idx += 128) {
            s_rsn[idx] = __float2bfloat16(rsn_in[idx]);
            s_un[idx] = __float2bfloat16(un_in[idx]);
        }
        __syncthreads();
        if (d < D) {
            float dc_acc[MAX_T];
            dot_bf16_w_pair_multi<WType, MAX_T>(s_rsn, s_un, wc, d, D, n_tok, lane, dc_acc);
            const float bcd = __bfloat162float(bc[d]);
            #pragma unroll
            for (int k = 0; k < MAX_T; ++k) {
                if (k < n_tok) {
                    float dc = warp_sum(dc_acc[k]);
                    if (lane == 0) {
                        float cand = silu_f(dc + bcd);
                        float z = z_in[k * D + d];
                        float prev = s_state[k * D + d];
                        s_state[k * D + d] = (1.0f - z) * prev + z * cand;
                    }
                }
            }
        }
    }
}

template <typename WType, int MAX_T>
__global__ void shadow_depth_attn_qkv_kernel(
    const uint8_t* control_raw,
    const int64_t* dir_meta,
    const float* __restrict__ s_state,         // [T, D]
    const int32_t* __restrict__ num_valid_ptr,
    const __nv_bfloat16* __restrict__ da_nw,   // [D]
    const WType* __restrict__ da_qw,           // [D_attn, D] or nullptr when q_out == nullptr
    const WType* __restrict__ da_kvw,          // [2*D_attn, D]
    float* __restrict__ q_out,                 // [T, D_attn] or nullptr (skips Q GEMV for Slot 0)
    float* __restrict__ kv_cache,              // [L+1, 2, 8, D_attn]
    int kv_slot, int T_cap, int D, int D_attn
) {
    if (dir_meta[0] == 0 || dir_meta[12] != 0) return;
    if (kv_slot < 0 || kv_slot >= MAX_DEPTH_SLOTS) return;
    const int n_tok = (num_valid_ptr != nullptr) ? min(T_cap, max(0, *num_valid_ptr)) : T_cap;
    if (n_tok <= 0) return;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int c = blockIdx.x * 2 + warp;
    const float inv_D = 1.0f / static_cast<float>(D);

    const size_t k_layer_base = (static_cast<size_t>(kv_slot) * 2) * 8 * D_attn;
    const size_t v_layer_base = (static_cast<size_t>(kv_slot) * 2 + 1) * 8 * D_attn;

    if constexpr (std::is_same<WType, int8_t>::value) {
        __shared__ int8_t s_xq[MAX_T * 1024];
        __shared__ float s_xsc[MAX_T];
        for (int t = warp; t < n_tok; t += 2) {
            float sq = 0.0f;
            for (int j = lane; j < D; j += 32) {
                float v = s_state[t * D + j];
                sq += v * v;
            }
            sq = __shfl_sync(0xffffffffu, warp_sum(sq), 0);
            const float r = rsqrtf(sq * inv_D + 1e-5f);
            float am = 0.0f;
            for (int j = lane; j < D; j += 32) {
                am = fmaxf(am, fabsf(s_state[t * D + j] * r * __bfloat162float(da_nw[j])));
            }
            am = fmaxf(__shfl_sync(0xffffffffu, warp_max(am), 0), 1e-8f);
            const float inv_s = 127.0f / am;
            if (lane == 0) s_xsc[t] = am * (1.0f / 127.0f);
            for (int j = lane; j < D; j += 32) {
                s_xq[t * D + j] = static_cast<int8_t>(__float2int_rn(s_state[t * D + j] * r * __bfloat162float(da_nw[j]) * inv_s));
            }
        }
        __syncthreads();
        if (c < D_attn) {
            const size_t rs = w_row_stride<int8_t>(D);
            int32_t acc[MAX_T];
            float wsc = 0.0f;
            if (q_out != nullptr && da_qw != nullptr) {
                const int8_t* wq = da_qw + static_cast<size_t>(c) * rs;
                dot_i8_i8_dp4a_multi<MAX_T>(s_xq, wq, D, n_tok, lane, acc);
                wsc = w_row_scale<int8_t>(wq, D);
                #pragma unroll
                for (int k = 0; k < MAX_T; ++k) {
                    if (k < n_tok) {
                        float s = static_cast<float>(warp_sum_i32(acc[k])) * (s_xsc[k] * wsc);
                        if (lane == 0) q_out[k * D_attn + c] = s;
                    }
                }
            }
            const int8_t* wk = da_kvw + static_cast<size_t>(c) * rs;
            dot_i8_i8_dp4a_multi<MAX_T>(s_xq, wk, D, n_tok, lane, acc);
            wsc = w_row_scale<int8_t>(wk, D);
            #pragma unroll
            for (int k = 0; k < MAX_T; ++k) {
                if (k < n_tok) {
                    float s = static_cast<float>(warp_sum_i32(acc[k])) * (s_xsc[k] * wsc);
                    if (lane == 0) kv_cache[k_layer_base + static_cast<size_t>(k) * D_attn + c] = s;
                }
            }
            const int8_t* wv = da_kvw + static_cast<size_t>(D_attn + c) * rs;
            dot_i8_i8_dp4a_multi<MAX_T>(s_xq, wv, D, n_tok, lane, acc);
            wsc = w_row_scale<int8_t>(wv, D);
            #pragma unroll
            for (int k = 0; k < MAX_T; ++k) {
                if (k < n_tok) {
                    float s = static_cast<float>(warp_sum_i32(acc[k])) * (s_xsc[k] * wsc);
                    if (lane == 0) kv_cache[v_layer_base + static_cast<size_t>(k) * D_attn + c] = s;
                }
            }
        }
    } else {
        __shared__ __nv_bfloat16 s_x[MAX_T * 1024];
        for (int t = warp; t < n_tok; t += 2) {
            float sq = 0.0f;
            for (int j = lane; j < D; j += 32) {
                float v = s_state[t * D + j];
                sq += v * v;
            }
            sq = __shfl_sync(0xffffffffu, warp_sum(sq), 0);
            const float r = rsqrtf(sq * inv_D + 1e-5f);
            for (int j = lane; j < D; j += 32) {
                s_x[t * D + j] = __float2bfloat16(s_state[t * D + j] * r * __bfloat162float(da_nw[j]));
            }
        }
        __syncthreads();
        if (c < D_attn) {
            float acc[MAX_T];
            if (q_out != nullptr && da_qw != nullptr) {
                dot_bf16_w_multi<WType, MAX_T>(s_x, da_qw, c, D, n_tok, lane, acc);
                #pragma unroll
                for (int k = 0; k < MAX_T; ++k) {
                    if (k < n_tok) {
                        float s = warp_sum(acc[k]);
                        if (lane == 0) q_out[k * D_attn + c] = s;
                    }
                }
            }
            dot_bf16_w_multi<WType, MAX_T>(s_x, da_kvw, c, D, n_tok, lane, acc);
            #pragma unroll
            for (int k = 0; k < MAX_T; ++k) {
                if (k < n_tok) {
                    float s = warp_sum(acc[k]);
                    if (lane == 0) kv_cache[k_layer_base + static_cast<size_t>(k) * D_attn + c] = s;
                }
            }
            dot_bf16_w_multi<WType, MAX_T>(s_x, da_kvw, D_attn + c, D, n_tok, lane, acc);
            #pragma unroll
            for (int k = 0; k < MAX_T; ++k) {
                if (k < n_tok) {
                    float s = warp_sum(acc[k]);
                    if (lane == 0) kv_cache[v_layer_base + static_cast<size_t>(k) * D_attn + c] = s;
                }
            }
        }
    }
}

// Grid: (4 heads, T_cap tokens), Block: 32 (1 warp per (head, token)):
// Single-pass register online FlashAttention over j = start_slot..kv_slot with zero __syncthreads() and zero smem.
__global__ void shadow_depth_attn_sdpa_kernel(
    const uint8_t* control_raw,
    const int64_t* dir_meta,
    const float* __restrict__ q_in,            // [T, D_attn]
    const float* __restrict__ kv_cache,        // [L+1, 2, 8, D_attn]
    const int32_t* __restrict__ num_valid_ptr,
    float* __restrict__ attn_out,              // [T, D_attn]
    int kv_slot, int start_slot, int T_cap, int D_attn
) {
    if (dir_meta[0] == 0 || dir_meta[12] != 0) return;
    if (kv_slot < 0 || kv_slot >= MAX_DEPTH_SLOTS || start_slot < 0 || start_slot > kv_slot) return;
    const int n_tok = (num_valid_ptr != nullptr) ? min(T_cap, max(0, *num_valid_ptr)) : T_cap;
    const int t = blockIdx.y;
    if (t >= n_tok) return;

    const int head = blockIdx.x;  // 0..3
    const int lane = threadIdx.x; // 0..31
    const int c0 = head * 64 + lane;
    const int c1 = c0 + 32;
    const float scale = 0.125f;   // 1 / sqrt(64)

    const float q0 = q_in[t * D_attn + c0];
    const float q1 = q_in[t * D_attn + c1];
    float m = -1e30f;
    float l_sum = 0.0f;
    float acc0 = 0.0f;
    float acc1 = 0.0f;

    const size_t tok_off = static_cast<size_t>(t) * D_attn;
    const size_t layer_stride = static_cast<size_t>(2 * 8) * D_attn;
    const size_t v_delta = static_cast<size_t>(8) * D_attn;

    for (int j = start_slot; j <= kv_slot; ++j) {
        const size_t k_base = static_cast<size_t>(j) * layer_stride + tok_off;
        const size_t v_base = k_base + v_delta;
        float sc = warp_sum(q0 * kv_cache[k_base + c0] + q1 * kv_cache[k_base + c1]) * scale;
        sc = __shfl_sync(0xffffffffu, sc, 0);
        const float m_new = fmaxf(m, sc);
        const float alpha = __expf(m - m_new);
        const float p = __expf(sc - m_new);
        l_sum = l_sum * alpha + p;
        acc0 = acc0 * alpha + p * kv_cache[v_base + c0];
        acc1 = acc1 * alpha + p * kv_cache[v_base + c1];
        m = m_new;
    }
    const float inv_l = 1.0f / fmaxf(l_sum, 1e-12f);
    attn_out[tok_off + c0] = acc0 * inv_l;
    attn_out[tok_off + c1] = acc1 * inv_l;
}

template <typename WType, int MAX_T>
__global__ void shadow_depth_attn_out_kernel(
    const uint8_t* control_raw,
    const int64_t* dir_meta,
    const float* __restrict__ s_state,         // [T, D]
    const float* __restrict__ attn_in,         // [T, D_attn]
    const int32_t* __restrict__ num_valid_ptr,
    const WType* __restrict__ da_ow,           // [D, D_attn]
    float* __restrict__ cur_out,               // [T, D]
    int T_cap, int D, int D_attn
) {
    if (dir_meta[0] == 0 || dir_meta[12] != 0) return;
    const int n_tok = (num_valid_ptr != nullptr) ? min(T_cap, max(0, *num_valid_ptr)) : T_cap;
    if (n_tok <= 0) return;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int d = blockIdx.x * 4 + warp;

    if constexpr (std::is_same<WType, int8_t>::value) {
        __shared__ int8_t s_aq[MAX_T * 256];
        __shared__ float s_asc[MAX_T];
        for (int t = warp; t < n_tok; t += 4) {
            float am = 0.0f;
            for (int j = lane; j < D_attn; j += 32) am = fmaxf(am, fabsf(attn_in[t * D_attn + j]));
            am = fmaxf(__shfl_sync(0xffffffffu, warp_max(am), 0), 1e-8f);
            const float inv_s = 127.0f / am;
            if (lane == 0) s_asc[t] = am * (1.0f / 127.0f);
            for (int j = lane; j < D_attn; j += 32) s_aq[t * D_attn + j] = static_cast<int8_t>(__float2int_rn(attn_in[t * D_attn + j] * inv_s));
        }
        __syncthreads();
        if (d < D) {
            const int8_t* wp = da_ow + static_cast<size_t>(d) * w_row_stride<int8_t>(D_attn);
            int32_t da[MAX_T];
            dot_i8_i8_dp4a_multi<MAX_T>(s_aq, wp, D_attn, n_tok, lane, da);
            const float wsc = w_row_scale<int8_t>(wp, D_attn);
            #pragma unroll
            for (int k = 0; k < MAX_T; ++k) {
                if (k < n_tok) {
                    float s = static_cast<float>(warp_sum_i32(da[k])) * (s_asc[k] * wsc);
                    if (lane == 0) cur_out[k * D + d] = s_state[k * D + d] + s;
                }
            }
        }
    } else {
        __shared__ float s_a[MAX_T * 256];
        const int tot = n_tok * D_attn;
        for (int idx = tid; idx < tot; idx += 128) s_a[idx] = attn_in[idx];
        __syncthreads();
        if (d < D) {
            float da[MAX_T];
            dot_f32_w_multi<WType, MAX_T>(s_a, da_ow, d, D_attn, D_attn, n_tok, lane, da);
            #pragma unroll
            for (int k = 0; k < MAX_T; ++k) {
                if (k < n_tok) {
                    float s = warp_sum(da[k]);
                    if (lane == 0) cur_out[k * D + d] = s_state[k * D + d] + s;
                }
            }
        }
    }
}

template <typename WType, int MAX_T>
__global__ void shadow_film_swiglu_gate_up_kernel(
    const uint8_t* control_raw,
    const int64_t* dir_meta,
    const float* __restrict__ cur_in,            // [T, D]
    const int32_t* __restrict__ num_valid_ptr,
    const __nv_bfloat16* __restrict__ nw,        // [D]
    const __nv_bfloat16* __restrict__ film_g,    // [D]
    const __nv_bfloat16* __restrict__ film_b,    // [D]
    const WType* __restrict__ wg,                // [D, D]
    const __nv_bfloat16* __restrict__ bg,        // [D]
    const WType* __restrict__ wu,                // [D, D]
    const __nv_bfloat16* __restrict__ bu,        // [D]
    float* __restrict__ mid_out,                 // [T, D]
    int T_cap, int E, int D, int tl_nvme_guard   // >= 0 means skip when rcap <= 0 || rcap >= E
) {
    if (dir_meta[0] == 0 || dir_meta[12] != 0) return;
    if (tl_nvme_guard >= 0) {
        const int64_t vcap_nvme = m_vram_cap(const_cast<int64_t*>(dir_meta), tl_nvme_guard);
        const int64_t rcap_nvme = m_ram_cap(const_cast<int64_t*>(dir_meta), tl_nvme_guard);
        if (layer_no_second_horizon_needed(vcap_nvme, rcap_nvme, E)) return;
    }
    const int n_tok = (num_valid_ptr != nullptr) ? min(T_cap, max(0, *num_valid_ptr)) : T_cap;
    if (n_tok <= 0) return;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int d = blockIdx.x * 4 + warp;
    const float inv_D = 1.0f / static_cast<float>(D);

    if constexpr (std::is_same<WType, int8_t>::value) {
        __shared__ int8_t s_uq[MAX_T * 1024];
        __shared__ float s_usc[MAX_T];
        for (int t = warp; t < n_tok; t += 4) {
            float sq = 0.0f;
            for (int j = lane; j < D; j += 32) {
                float v = cur_in[t * D + j];
                sq += v * v;
            }
            sq = __shfl_sync(0xffffffffu, warp_sum(sq), 0);
            const float r = rsqrtf(sq * inv_D + 1e-5f);
            float am = 0.0f;
            for (int j = lane; j < D; j += 32) {
                float xn = cur_in[t * D + j] * r * __bfloat162float(nw[j]);
                float xf = xn * (1.0f + __bfloat162float(film_g[j])) + __bfloat162float(film_b[j]);
                am = fmaxf(am, fabsf(xf));
            }
            am = fmaxf(__shfl_sync(0xffffffffu, warp_max(am), 0), 1e-8f);
            const float inv_s = 127.0f / am;
            if (lane == 0) s_usc[t] = am * (1.0f / 127.0f);
            for (int j = lane; j < D; j += 32) {
                float xn = cur_in[t * D + j] * r * __bfloat162float(nw[j]);
                float xf = xn * (1.0f + __bfloat162float(film_g[j])) + __bfloat162float(film_b[j]);
                s_uq[t * D + j] = static_cast<int8_t>(__float2int_rn(xf * inv_s));
            }
        }
        __syncthreads();
        if (d < D) {
            const size_t rs = w_row_stride<int8_t>(D);
            const int8_t* wgp = wg + static_cast<size_t>(d) * rs;
            const int8_t* wup = wu + static_cast<size_t>(d) * rs;
            int32_t dg[MAX_T];
            dot_i8_i8_dp4a_multi<MAX_T>(s_uq, wgp, D, n_tok, lane, dg);
            const float wsc_g = w_row_scale<int8_t>(wgp, D);
            const float bgd = __bfloat162float(bg[d]);
            float sg_v[MAX_T];
            #pragma unroll
            for (int k = 0; k < MAX_T; ++k) {
                sg_v[k] = (k < n_tok) ? silu_f(static_cast<float>(warp_sum_i32(dg[k])) * (s_usc[k] * wsc_g) + bgd) : 0.0f;
            }
            int32_t du[MAX_T];
            dot_i8_i8_dp4a_multi<MAX_T>(s_uq, wup, D, n_tok, lane, du);
            const float wsc_u = w_row_scale<int8_t>(wup, D);
            const float bud = __bfloat162float(bu[d]);
            #pragma unroll
            for (int k = 0; k < MAX_T; ++k) {
                if (k < n_tok) {
                    float su = static_cast<float>(warp_sum_i32(du[k])) * (s_usc[k] * wsc_u);
                    if (lane == 0) mid_out[k * D + d] = sg_v[k] * (su + bud);
                }
            }
        }
    } else {
        __shared__ __nv_bfloat16 s_u[MAX_T * 1024];
        for (int t = warp; t < n_tok; t += 4) {
            float sq = 0.0f;
            for (int j = lane; j < D; j += 32) {
                float v = cur_in[t * D + j];
                sq += v * v;
            }
            sq = __shfl_sync(0xffffffffu, warp_sum(sq), 0);
            const float r = rsqrtf(sq * inv_D + 1e-5f);
            for (int j = lane; j < D; j += 32) {
                float xn = cur_in[t * D + j] * r * __bfloat162float(nw[j]);
                float xf = xn * (1.0f + __bfloat162float(film_g[j])) + __bfloat162float(film_b[j]);
                s_u[t * D + j] = __float2bfloat16(xf);
            }
        }
        __syncthreads();
        if (d < D) {
            float dg[MAX_T];
            dot_bf16_w_multi<WType, MAX_T>(s_u, wg, d, D, n_tok, lane, dg);
            const float bgd = __bfloat162float(bg[d]);
            float sg_v[MAX_T];
            #pragma unroll
            for (int k = 0; k < MAX_T; ++k) {
                sg_v[k] = (k < n_tok) ? silu_f(warp_sum(dg[k]) + bgd) : 0.0f;
            }
            float du[MAX_T];
            dot_bf16_w_multi<WType, MAX_T>(s_u, wu, d, D, n_tok, lane, du);
            const float bud = __bfloat162float(bu[d]);
            #pragma unroll
            for (int k = 0; k < MAX_T; ++k) {
                if (k < n_tok) {
                    float su = warp_sum(du[k]);
                    if (lane == 0) mid_out[k * D + d] = sg_v[k] * (su + bud);
                }
            }
        }
    }
}

template <typename WType, int MAX_T>
__global__ void shadow_swiglu_down_res_kernel(
    const uint8_t* control_raw,
    const int64_t* dir_meta,
    const float* __restrict__ cur_in,            // [T, D]
    const float* __restrict__ mid_in,            // [T, D]
    const int32_t* __restrict__ num_valid_ptr,
    const WType* __restrict__ wd,                // [D, D]
    float* __restrict__ out_fp32,                // optional FP32 output (in-place cur_in allowed!)
    __nv_bfloat16* __restrict__ out_bf16,        // optional BF16 output
    int T_cap, int E, int D, int tl_nvme_guard
) {
    if (dir_meta[0] == 0 || dir_meta[12] != 0) return;
    if (tl_nvme_guard >= 0) {
        const int64_t vcap_nvme = m_vram_cap(const_cast<int64_t*>(dir_meta), tl_nvme_guard);
        const int64_t rcap_nvme = m_ram_cap(const_cast<int64_t*>(dir_meta), tl_nvme_guard);
        if (layer_no_second_horizon_needed(vcap_nvme, rcap_nvme, E)) return;
    }
    const int n_tok = (num_valid_ptr != nullptr) ? min(T_cap, max(0, *num_valid_ptr)) : T_cap;
    if (n_tok <= 0) return;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int d = blockIdx.x * 4 + warp;

    if constexpr (std::is_same<WType, int8_t>::value) {
        __shared__ int8_t s_mq[MAX_T * 1024];
        __shared__ float s_msc[MAX_T];
        for (int t = warp; t < n_tok; t += 4) {
            float am = 0.0f;
            for (int j = lane; j < D; j += 32) am = fmaxf(am, fabsf(mid_in[t * D + j]));
            am = fmaxf(__shfl_sync(0xffffffffu, warp_max(am), 0), 1e-8f);
            const float inv_s = 127.0f / am;
            if (lane == 0) s_msc[t] = am * (1.0f / 127.0f);
            for (int j = lane; j < D; j += 32) s_mq[t * D + j] = static_cast<int8_t>(__float2int_rn(mid_in[t * D + j] * inv_s));
        }
        __syncthreads();
        if (d < D) {
            const int8_t* wdp = wd + static_cast<size_t>(d) * w_row_stride<int8_t>(D);
            int32_t dd[MAX_T];
            dot_i8_i8_dp4a_multi<MAX_T>(s_mq, wdp, D, n_tok, lane, dd);
            const float wsc = w_row_scale<int8_t>(wdp, D);
            #pragma unroll
            for (int k = 0; k < MAX_T; ++k) {
                if (k < n_tok) {
                    float sd = static_cast<float>(warp_sum_i32(dd[k])) * (s_msc[k] * wsc);
                    if (lane == 0) {
                        float val = cur_in[k * D + d] + sd;
                        if (out_fp32 != nullptr) out_fp32[k * D + d] = val;
                        if (out_bf16 != nullptr) out_bf16[k * D + d] = __float2bfloat16(val);
                    }
                }
            }
        }
    } else {
        __shared__ __nv_bfloat16 s_m[MAX_T * 1024];
        const int tot = n_tok * D;
        for (int idx = tid; idx < tot; idx += 128) s_m[idx] = __float2bfloat16(mid_in[idx]);
        __syncthreads();
        if (d < D) {
            float dd[MAX_T];
            dot_bf16_w_multi<WType, MAX_T>(s_m, wd, d, D, n_tok, lane, dd);
            #pragma unroll
            for (int k = 0; k < MAX_T; ++k) {
                if (k < n_tok) {
                    float sd = warp_sum(dd[k]);
                    if (lane == 0) {
                        float val = cur_in[k * D + d] + sd;
                        if (out_fp32 != nullptr) out_fp32[k * D + d] = val;
                        if (out_bf16 != nullptr) out_bf16[k * D + d] = __float2bfloat16(val);
                    }
                }
            }
        }
    }
}

// Dual-horizon parallel scorer: blockIdx.y == 0 scores DMA horizon, blockIdx.y == 1 scores NVMe horizon SIMULTANEOUSLY!
// Router scoring activation matching b12x/moe/_shared/routing.py:
//   0 = softmax (raw logit), 1 = sigmoid + bias, 2 = sqrtsoftplus + bias.
__device__ __forceinline__ float router_score_activate(float lg, float rb, int score_mode) {
    if (score_mode == 1) {
        return 1.0f / (1.0f + __expf(-lg)) + rb;
    }
    if (score_mode == 2) {
        float sp = fmaxf(lg, 0.0f) + log1pf(__expf(-fabsf(lg)));
        return sqrtf(sp) + rb;
    }
    return lg;
}

template <typename WRouter, typename WPred, int MAX_T = 8, bool TileEmbedding = false>
__global__ void score_horizons_dual_kernel(
    const uint8_t* control_raw,
    const int64_t* dir_meta,
    const __nv_bfloat16* __restrict__ h_in,          // [T, H]
    const int8_t* __restrict__ h_q_in,               // optional [T, H] int8
    const float* __restrict__ h_sc_in,               // optional [T]
    const __nv_bfloat16* __restrict__ feat_dma_in,   // [T, D_b] or nullptr
    const __nv_bfloat16* __restrict__ feat_nvme_in,  // [T, D_b] or nullptr
    const int8_t* __restrict__ fd_q_in,              // optional [T, D_b] int8
    const float* __restrict__ fd_sc_in,              // optional [T]
    const int8_t* __restrict__ fn_q_in,              // optional [T, D_b] int8
    const float* __restrict__ fn_sc_in,              // optional [T]
    const int32_t* __restrict__ num_valid_ptr,
    const WRouter* __restrict__ w_router_dma,        // [E, H] (bf16 or int8 packed)
    const float* __restrict__ bias_dma,
    const WPred* __restrict__ q_dma_w,               // [E, D_b] or nullptr
    const __nv_bfloat16* __restrict__ q_dma_b,
    const WRouter* __restrict__ w_router_nvme,       // [E, H] or nullptr
    const float* __restrict__ bias_nvme,
    const WPred* __restrict__ q_nvme_w,              // [E, D_b] or nullptr
    const __nv_bfloat16* __restrict__ q_nvme_b,
    float* __restrict__ logits_dma_out,              // [T, E]
    float* __restrict__ logits_nvme_out,             // [T, E] or nullptr
    int T_cap, int H, int E, int D_b, int is_sigmoid, int tl_nvme,
    float gamma_dma, float gamma_nvme,
    const __nv_bfloat16* __restrict__ ctx_in = nullptr,
    float gamma_ctx = 0.0f
) {
    if (dir_meta[0] == 0 || dir_meta[12] != 0) return;

    const bool is_nvme = (blockIdx.y == 1);
    if (is_nvme) {
        if (w_router_nvme == nullptr || logits_nvme_out == nullptr) return;
        const int64_t vcap_nvme = m_vram_cap(const_cast<int64_t*>(dir_meta), tl_nvme);
        const int64_t rcap_nvme = m_ram_cap(const_cast<int64_t*>(dir_meta), tl_nvme);
        if (layer_no_second_horizon_needed(vcap_nvme, rcap_nvme, E)) return;
    }

    int n_tok = (num_valid_ptr != nullptr) ? min(T_cap, max(0, *num_valid_ptr)) : T_cap;
    if constexpr (TileEmbedding) {
        // The embedding predictor has only the near horizon and uses BF16 inputs.
        const int first = blockIdx.z * MAX_T;
        n_tok = min(n_tok - first, MAX_T);
        h_in += first * H;
        if (feat_dma_in) feat_dma_in += first * D_b;
        if (ctx_in) ctx_in += first * H;
        logits_dma_out += first * E;
    }
    if (n_tok <= 0) return;

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int e = blockIdx.x * 8 + warp;
    if (e >= E) return;

    const WRouter* w_mat = is_nvme ? w_router_nvme : w_router_dma;
    const __nv_bfloat16* feat_cur = is_nvme ? feat_nvme_in : feat_dma_in;
    const int8_t* fq_cur = is_nvme ? fn_q_in : fd_q_in;
    const float* fsc_cur = is_nvme ? fn_sc_in : fd_sc_in;
    const WPred* q_mat = is_nvme ? q_nvme_w : q_dma_w;
    const __nv_bfloat16* q_b_base = is_nvme ? q_nvme_b : q_dma_b;
    const float qb = (q_b_base != nullptr) ? __bfloat162float(q_b_base[e]) : 0.0f;
    const float* rb_base = is_nvme ? bias_nvme : bias_dma;
    const float rb = (rb_base != nullptr) ? rb_base[e] : 0.0f;
    const float gamma = is_nvme ? gamma_nvme : gamma_dma;
    float* out_base = is_nvme ? logits_nvme_out : logits_dma_out;

    float sh_v[MAX_T];
    if constexpr (std::is_same<WRouter, int8_t>::value) {
        if (h_q_in != nullptr && h_sc_in != nullptr) {
            const int8_t* wp = w_mat + static_cast<size_t>(e) * w_row_stride<int8_t>(H);
            int32_t acc_h[MAX_T];
            dot_i8_i8_dp4a_multi<MAX_T>(h_q_in, wp, H, n_tok, lane, acc_h);
            const float wsc = w_row_scale<int8_t>(wp, H);
            #pragma unroll
            for (int k = 0; k < MAX_T; ++k) {
                sh_v[k] = (k < n_tok) ? (static_cast<float>(warp_sum_i32(acc_h[k])) * (h_sc_in[k] * wsc)) : 0.0f;
            }
        } else {
            float acc_h[MAX_T];
            dot_bf16_w_multi<int8_t, MAX_T>(h_in, w_mat, e, H, n_tok, lane, acc_h);
            #pragma unroll
            for (int k = 0; k < MAX_T; ++k) sh_v[k] = (k < n_tok) ? warp_sum(acc_h[k]) : 0.0f;
        }
    } else {
        float acc_h[MAX_T];
        dot_bf16_w_multi<WRouter, MAX_T>(h_in, w_mat, e, H, n_tok, lane, acc_h);
        #pragma unroll
        for (int k = 0; k < MAX_T; ++k) sh_v[k] = (k < n_tok) ? warp_sum(acc_h[k]) : 0.0f;
    }

    float sq_v[MAX_T];
    if (q_mat != nullptr && feat_cur != nullptr) {
        if constexpr (std::is_same<WPred, int8_t>::value) {
            if (fq_cur != nullptr && fsc_cur != nullptr) {
                const int8_t* qp = q_mat + static_cast<size_t>(e) * w_row_stride<int8_t>(D_b);
                int32_t acc_q[MAX_T];
                dot_i8_i8_dp4a_multi<MAX_T>(fq_cur, qp, D_b, n_tok, lane, acc_q);
                const float qsc = w_row_scale<int8_t>(qp, D_b);
                #pragma unroll
                for (int k = 0; k < MAX_T; ++k) {
                    sq_v[k] = (k < n_tok) ? (static_cast<float>(warp_sum_i32(acc_q[k])) * (fsc_cur[k] * qsc)) : 0.0f;
                }
            } else {
                float acc_q[MAX_T];
                dot_bf16_w_multi<int8_t, MAX_T>(feat_cur, q_mat, e, D_b, n_tok, lane, acc_q);
                #pragma unroll
                for (int k = 0; k < MAX_T; ++k) sq_v[k] = (k < n_tok) ? warp_sum(acc_q[k]) : 0.0f;
            }
        } else {
            float acc_q[MAX_T];
            dot_bf16_w_multi<WPred, MAX_T>(feat_cur, q_mat, e, D_b, n_tok, lane, acc_q);
            #pragma unroll
            for (int k = 0; k < MAX_T; ++k) sq_v[k] = (k < n_tok) ? warp_sum(acc_q[k]) : 0.0f;
        }
    } else {
        #pragma unroll
        for (int k = 0; k < MAX_T; ++k) sq_v[k] = 0.0f;
    }

    const bool use_ctx = (!is_nvme && ctx_in != nullptr && gamma_ctx != 0.0f);
    float sc_v[MAX_T];
    if (use_ctx) {
        float acc_c[MAX_T];
        dot_bf16_w_multi<WRouter, MAX_T>(ctx_in, w_mat, e, H, n_tok, lane, acc_c);
        #pragma unroll
        for (int k = 0; k < MAX_T; ++k) sc_v[k] = (k < n_tok) ? warp_sum(acc_c[k]) : 0.0f;
    } else {
        #pragma unroll
        for (int k = 0; k < MAX_T; ++k) sc_v[k] = 0.0f;
    }

    #pragma unroll
    for (int k = 0; k < MAX_T; ++k) {
        if (k < n_tok && lane == 0) {
            float lg = gamma * sh_v[k] + gamma_ctx * sc_v[k] + sq_v[k] + qb;
            out_base[k * E + e] = router_score_activate(lg, rb, is_sigmoid);
        }
    }
}

// ==================== SM80+/SM120 Tensor Core (mma.sync.m16n8k32) INT8 ShadowRecur Kernels ====================
// Fixed M=16, N=8, K=32 Tensor Core tiles compute all T <= 8 tokens at identical constant latency,
// eliminating the linear T=1..8 scaling of scalar matvec kernels while preserving the exact packed
// INT8 weight layout [M, K + 16] with zero extra VRAM and zero external cuBLAS dependency.

// Grid: (max(R_in, E_dim) / 16), Block: 256 (8 warps intra-CTA Split-K over H).
__global__ void shadow_encode_lo_mma_i8_kernel(
    const uint8_t* control_raw,
    const int64_t* dir_meta,
    const int8_t* __restrict__ h_q,             // [T, H]
    const float* __restrict__ h_sc,             // [T]
    const int32_t* __restrict__ route_ids,      // [T, top_k]
    const float* __restrict__ route_weights,    // [T, top_k]
    const int32_t* __restrict__ num_valid_ptr,
    const int8_t* __restrict__ lora_a,          // [R_in, H + 16]
    const int8_t* __restrict__ e_emb,           // [E, E_dim + 16]
    float* __restrict__ a_out,                  // [T, R_in]
    float* __restrict__ e_out,                  // [T, E_dim]
    int T_cap, int H, int E, int top_k, int R_in, int E_dim
) {
    if (dir_meta[0] == 0 || dir_meta[12] != 0) return;
    const int n_tok = (num_valid_ptr != nullptr) ? min(T_cap, max(0, *num_valid_ptr)) : T_cap;
    if (n_tok <= 0) return;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row_base = blockIdx.x * 16;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    if (row_base < R_in) {
        const int chunks = H >> 5;
        const int c_per = (chunks + 7) >> 3;
        const int c0 = warp * c_per;
        const int c1 = min(chunks, c0 + c_per);
        int32_t d0, d1, d2, d3;
        mma_m16n8k32_i8_range(
            lora_a, static_cast<size_t>(H + 16), h_q, static_cast<size_t>(H),
            row_base, R_in, n_tok, c0, c1, lane, d0, d1, d2, d3);
        __shared__ int32_t s_red[8][32][4];
        s_red[warp][lane][0] = d0; s_red[warp][lane][1] = d1;
        s_red[warp][lane][2] = d2; s_red[warp][lane][3] = d3;
        __syncthreads();
        if (warp == 0) {
            int32_t s0 = 0, s1 = 0, s2 = 0, s3 = 0;
            #pragma unroll
            for (int w = 0; w < 8; ++w) {
                s0 += s_red[w][lane][0]; s1 += s_red[w][lane][1];
                s2 += s_red[w][lane][2]; s3 += s_red[w][lane][3];
            }
            const int gid = lane >> 2;
            const int tid_g = lane & 3;
            const int r0 = row_base + gid;
            const int r1 = r0 + 8;
            const int t0 = tid_g * 2;
            const int t1 = t0 + 1;
            const float w0 = (r0 < R_in) ? w_row_scale<int8_t>(lora_a + static_cast<size_t>(r0) * (H + 16), H) : 0.0f;
            const float w1 = (r1 < R_in) ? w_row_scale<int8_t>(lora_a + static_cast<size_t>(r1) * (H + 16), H) : 0.0f;
            if (t0 < n_tok) {
                const float hs0 = h_sc[t0];
                if (r0 < R_in) a_out[t0 * R_in + r0] = static_cast<float>(s0) * (hs0 * w0);
                if (r1 < R_in) a_out[t0 * R_in + r1] = static_cast<float>(s2) * (hs0 * w1);
            }
            if (t1 < n_tok) {
                const float hs1 = h_sc[t1];
                if (r0 < R_in) a_out[t1 * R_in + r0] = static_cast<float>(s1) * (hs1 * w0);
                if (r1 < R_in) a_out[t1 * R_in + r1] = static_cast<float>(s3) * (hs1 * w1);
            }
        }
    }
#endif
    // Compute 16 columns x n_tok tokens of e_emb in parallel across tid < 128!
    if (row_base < E_dim && tid < 16 * n_tok) {
        const int t = tid >> 4;
        const int c = row_base + (tid & 15);
        if (c < E_dim) {
            const size_t e_stride = static_cast<size_t>(E_dim + 16);
            float val = 0.0f;
            for (int k = 0; k < top_k; ++k) {
                int e = route_ids[t * top_k + k];
                float wk = route_weights[t * top_k + k];
                if (e >= 0 && e < E && wk != 0.0f) {
                    val += wk * w_elem_f32<int8_t>(e_emb + static_cast<size_t>(e) * e_stride, c, E_dim);
                }
            }
            e_out[t * E_dim + c] = val;
        }
    }
}

// Grid: (D / 16), Block: 256 (8 warps): split-K=8 on shared_pin [D, H], then parallel lora_b + e_up.
__global__ void shadow_encode_hi_mma_i8_kernel(
    const uint8_t* control_raw,
    const int64_t* dir_meta,
    const int8_t* __restrict__ h_q,             // [T, H]
    const float* __restrict__ h_sc,             // [T]
    const float* __restrict__ a_in,             // [T, R_in]
    const float* __restrict__ e_in,             // [T, E_dim]
    const int32_t* __restrict__ num_valid_ptr,
    const int8_t* __restrict__ shared_pin,      // [D, H + 16]
    const int8_t* __restrict__ lora_b,          // [D, R_in + 16]
    const int8_t* __restrict__ e_up,            // [D, E_dim + 16]
    const __nv_bfloat16* __restrict__ p_in_b,   // [D]
    float* __restrict__ u_out,                  // [T, D]
    int T_cap, int H, int D, int R_in, int E_dim, float inv_h_scale, int add_to_out = 0
) {
    if (dir_meta[0] == 0 || dir_meta[12] != 0) return;
    const int n_tok = (num_valid_ptr != nullptr) ? min(T_cap, max(0, *num_valid_ptr)) : T_cap;
    if (n_tok <= 0) return;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row_base = blockIdx.x * 16;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    __shared__ int8_t s_aq[8 * 512];
    __shared__ int8_t s_eq[8 * 512];
    __shared__ float s_asc[8];
    __shared__ float s_esc[8];
    __shared__ int32_t s_red[8][32][4];

    if (warp < n_tok) {
        const int t = warp;
        float am_a = 0.0f;
        for (int j = lane; j < R_in; j += 32) am_a = fmaxf(am_a, fabsf(a_in[t * R_in + j]));
        am_a = fmaxf(__shfl_sync(0xffffffffu, warp_max(am_a), 0), 1e-8f);
        const float inv_a = 127.0f / am_a;
        if (lane == 0) s_asc[t] = am_a * (1.0f / 127.0f);
        for (int j = lane; j < R_in; j += 32) s_aq[t * R_in + j] = static_cast<int8_t>(__float2int_rn(a_in[t * R_in + j] * inv_a));

        float am_e = 0.0f;
        for (int j = lane; j < E_dim; j += 32) am_e = fmaxf(am_e, fabsf(e_in[t * E_dim + j]));
        am_e = fmaxf(__shfl_sync(0xffffffffu, warp_max(am_e), 0), 1e-8f);
        const float inv_e = 127.0f / am_e;
        if (lane == 0) s_esc[t] = am_e * (1.0f / 127.0f);
        for (int j = lane; j < E_dim; j += 32) s_eq[t * E_dim + j] = static_cast<int8_t>(__float2int_rn(e_in[t * E_dim + j] * inv_e));
    }

    // 1. 8-warp Split-K on shared_pin [D, H] (overlaps smem quant before sync!)
    const int chunks_h = H >> 5;
    const int c_per_h = (chunks_h + 7) >> 3;
    const int ch0 = warp * c_per_h;
    const int ch1 = min(chunks_h, ch0 + c_per_h);
    int32_t p0, p1, p2, p3;
    mma_m16n8k32_i8_range(
        shared_pin, static_cast<size_t>(H + 16), h_q, static_cast<size_t>(H),
        row_base, D, n_tok, ch0, ch1, lane, p0, p1, p2, p3);
    s_red[warp][lane][0] = p0; s_red[warp][lane][1] = p1;
    s_red[warp][lane][2] = p2; s_red[warp][lane][3] = p3;
    __syncthreads();

    int32_t ps0 = 0, ps1 = 0, ps2 = 0, ps3 = 0;
    if (warp == 0) {
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            ps0 += s_red[w][lane][0]; ps1 += s_red[w][lane][1];
            ps2 += s_red[w][lane][2]; ps3 += s_red[w][lane][3];
        }
    }
    __syncthreads();

    // 2. Parallel warps 0..3 -> lora_b, warps 4..7 -> e_up!
    if (warp < 4) {
        const int cb = R_in >> 5;
        const int cp = (cb + 3) >> 2;
        const int b0 = warp * cp;
        const int b1 = min(cb, b0 + cp);
        int32_t d0, d1, d2, d3;
        mma_m16n8k32_i8_range(
            lora_b, static_cast<size_t>(R_in + 16), s_aq, static_cast<size_t>(R_in),
            row_base, D, n_tok, b0, b1, lane, d0, d1, d2, d3);
        s_red[warp][lane][0] = d0; s_red[warp][lane][1] = d1;
        s_red[warp][lane][2] = d2; s_red[warp][lane][3] = d3;
    } else {
        const int w4 = warp - 4;
        const int ce = E_dim >> 5;
        const int cp = (ce + 3) >> 2;
        const int e0 = w4 * cp;
        const int e1 = min(ce, e0 + cp);
        int32_t d0, d1, d2, d3;
        mma_m16n8k32_i8_range(
            e_up, static_cast<size_t>(E_dim + 16), s_eq, static_cast<size_t>(E_dim),
            row_base, D, n_tok, e0, e1, lane, d0, d1, d2, d3);
        s_red[warp][lane][0] = d0; s_red[warp][lane][1] = d1;
        s_red[warp][lane][2] = d2; s_red[warp][lane][3] = d3;
    }
    __syncthreads();

    if (warp == 0) {
        int32_t bs0 = 0, bs1 = 0, bs2 = 0, bs3 = 0;
        int32_t es0 = 0, es1 = 0, es2 = 0, es3 = 0;
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            bs0 += s_red[w][lane][0]; bs1 += s_red[w][lane][1];
            bs2 += s_red[w][lane][2]; bs3 += s_red[w][lane][3];
            es0 += s_red[w + 4][lane][0]; es1 += s_red[w + 4][lane][1];
            es2 += s_red[w + 4][lane][2]; es3 += s_red[w + 4][lane][3];
        }
        const int gid = lane >> 2;
        const int tid_g = lane & 3;
        const int r0 = row_base + gid;
        const int r1 = r0 + 8;
        const int t0 = tid_g * 2;
        const int t1 = t0 + 1;
        const float wp0 = (r0 < D) ? w_row_scale<int8_t>(shared_pin + static_cast<size_t>(r0) * (H + 16), H) : 0.0f;
        const float wp1 = (r1 < D) ? w_row_scale<int8_t>(shared_pin + static_cast<size_t>(r1) * (H + 16), H) : 0.0f;
        const float wb0 = (r0 < D) ? w_row_scale<int8_t>(lora_b + static_cast<size_t>(r0) * (R_in + 16), R_in) : 0.0f;
        const float wb1 = (r1 < D) ? w_row_scale<int8_t>(lora_b + static_cast<size_t>(r1) * (R_in + 16), R_in) : 0.0f;
        const float we0 = (r0 < D) ? w_row_scale<int8_t>(e_up + static_cast<size_t>(r0) * (E_dim + 16), E_dim) : 0.0f;
        const float we1 = (r1 < D) ? w_row_scale<int8_t>(e_up + static_cast<size_t>(r1) * (E_dim + 16), E_dim) : 0.0f;
        const float bd0 = (r0 < D) ? __bfloat162float(p_in_b[r0]) : 0.0f;
        const float bd1 = (r1 < D) ? __bfloat162float(p_in_b[r1]) : 0.0f;
        auto write_u = [&](int t, int r, int32_t ip, int32_t ib, int32_t ie, float wp, float wb, float we, float bd) {
            if (t >= n_tok || r >= D) return;
            float val = inv_h_scale * (static_cast<float>(ip) * h_sc[t] * wp)
                + static_cast<float>(ib) * (s_asc[t] * wb) + static_cast<float>(ie) * (s_esc[t] * we) + bd;
            size_t idx = static_cast<size_t>(t) * D + r;
            u_out[idx] = add_to_out ? (u_out[idx] + val) : val;
        };
        write_u(t0, r0, ps0, bs0, es0, wp0, wb0, we0, bd0);
        write_u(t0, r1, ps2, bs2, es2, wp1, wb1, we1, bd1);
        write_u(t1, r0, ps1, bs1, es1, wp0, wb0, we0, bd0);
        write_u(t1, r1, ps3, bs3, es3, wp1, wb1, we1, bd1);
    }
#endif
}

// Grid: (D / 16), Block: 256 (8 warps): warps 0..3 compute wz (split-K=4) and warps 4..7 compute wr simultaneously!
__global__ void shadow_gru_norm_gate_mma_i8_kernel(
    const uint8_t* control_raw,
    const int64_t* dir_meta,
    const float* __restrict__ s_prev,          // [T, D]
    const float* __restrict__ u_in,            // [T, D]
    const int32_t* __restrict__ num_valid_ptr,
    const __nv_bfloat16* __restrict__ ns_w,    // [D]
    const __nv_bfloat16* __restrict__ nu_w,    // [D]
    const int8_t* __restrict__ wz,             // [D, 2*D + 16]
    const __nv_bfloat16* __restrict__ bz,      // [D]
    const int8_t* __restrict__ wr,             // [D, 2*D + 16]
    const __nv_bfloat16* __restrict__ br,      // [D]
    float* __restrict__ z_out,                 // [T, D]
    float* __restrict__ rsn_out,               // [T, D]
    float* __restrict__ un_out,                // [T, D]
    int T_cap, int D
) {
    if (dir_meta[0] == 0 || dir_meta[12] != 0) return;
    const int n_tok = (num_valid_ptr != nullptr) ? min(T_cap, max(0, *num_valid_ptr)) : T_cap;
    if (n_tok <= 0) return;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row_base = blockIdx.x * 16;
    const float inv_D = 1.0f / static_cast<float>(D);

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    __shared__ int8_t s_snq[8 * 1024];
    __shared__ int8_t s_unq[8 * 1024];
    __shared__ float s_ssc[8];
    __shared__ float s_usc[8];
    __shared__ int32_t s_red_s[8][32][4];
    __shared__ int32_t s_red_u[8][32][4];

    if (warp < n_tok) {
        const int t = warp;
        float sq_s = 0.0f, sq_u = 0.0f;
        for (int j = lane; j < D; j += 32) {
            float vs = s_prev[t * D + j];
            float vu = u_in[t * D + j];
            sq_s += vs * vs; sq_u += vu * vu;
        }
        sq_s = __shfl_sync(0xffffffffu, warp_sum(sq_s), 0);
        sq_u = __shfl_sync(0xffffffffu, warp_sum(sq_u), 0);
        const float rs = rsqrtf(sq_s * inv_D + 1e-5f);
        const float ru = rsqrtf(sq_u * inv_D + 1e-5f);
        float am_s = 0.0f, am_u = 0.0f;
        for (int j = lane; j < D; j += 32) {
            am_s = fmaxf(am_s, fabsf(s_prev[t * D + j] * rs * __bfloat162float(ns_w[j])));
            am_u = fmaxf(am_u, fabsf(u_in[t * D + j] * ru * __bfloat162float(nu_w[j])));
        }
        am_s = fmaxf(__shfl_sync(0xffffffffu, warp_max(am_s), 0), 1e-8f);
        am_u = fmaxf(__shfl_sync(0xffffffffu, warp_max(am_u), 0), 1e-8f);
        const float inv_s = 127.0f / am_s;
        const float inv_u = 127.0f / am_u;
        if (lane == 0) { s_ssc[t] = am_s * (1.0f / 127.0f); s_usc[t] = am_u * (1.0f / 127.0f); }
        for (int j = lane; j < D; j += 32) {
            float sn = s_prev[t * D + j] * rs * __bfloat162float(ns_w[j]);
            float un = u_in[t * D + j] * ru * __bfloat162float(nu_w[j]);
            s_snq[t * D + j] = static_cast<int8_t>(__float2int_rn(sn * inv_s));
            s_unq[t * D + j] = static_cast<int8_t>(__float2int_rn(un * inv_u));
        }
    }
    __syncthreads();

    const int chunks = D >> 5;
    const int cp = (chunks + 3) >> 2;
    const int w4 = warp & 3;
    const int c0 = w4 * cp;
    const int c1 = min(chunks, c0 + cp);
    const int8_t* wmat = (warp < 4) ? wz : wr;
    const size_t wstride = static_cast<size_t>(2 * D + 16);
    int32_t ds0, ds1, ds2, ds3, du0, du1, du2, du3;
    mma_m16n8k32_i8_range(wmat, wstride, s_snq, static_cast<size_t>(D), row_base, D, n_tok, c0, c1, lane, ds0, ds1, ds2, ds3);
    mma_m16n8k32_i8_range(wmat + D, wstride, s_unq, static_cast<size_t>(D), row_base, D, n_tok, c0, c1, lane, du0, du1, du2, du3);
    s_red_s[warp][lane][0] = ds0; s_red_s[warp][lane][1] = ds1;
    s_red_s[warp][lane][2] = ds2; s_red_s[warp][lane][3] = ds3;
    s_red_u[warp][lane][0] = du0; s_red_u[warp][lane][1] = du1;
    s_red_u[warp][lane][2] = du2; s_red_u[warp][lane][3] = du3;
    __syncthreads();

    if (warp < 2) {
        const int base_w = warp * 4;
        int32_t ss0 = 0, ss1 = 0, ss2 = 0, ss3 = 0;
        int32_t su0 = 0, su1 = 0, su2 = 0, su3 = 0;
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            ss0 += s_red_s[base_w + w][lane][0]; ss1 += s_red_s[base_w + w][lane][1];
            ss2 += s_red_s[base_w + w][lane][2]; ss3 += s_red_s[base_w + w][lane][3];
            su0 += s_red_u[base_w + w][lane][0]; su1 += s_red_u[base_w + w][lane][1];
            su2 += s_red_u[base_w + w][lane][2]; su3 += s_red_u[base_w + w][lane][3];
        }
        const int gid = lane >> 2;
        const int tid_g = lane & 3;
        const int r0 = row_base + gid;
        const int r1 = r0 + 8;
        const int t0 = tid_g * 2;
        const int t1 = t0 + 1;
        const int8_t* wm = (warp == 0) ? wz : wr;
        const __nv_bfloat16* bm = (warp == 0) ? bz : br;
        const float w0 = (r0 < D) ? w_row_scale<int8_t>(wm + static_cast<size_t>(r0) * wstride, 2 * D) : 0.0f;
        const float w1 = (r1 < D) ? w_row_scale<int8_t>(wm + static_cast<size_t>(r1) * wstride, 2 * D) : 0.0f;
        const float b0 = (r0 < D) ? __bfloat162float(bm[r0]) : 0.0f;
        const float b1 = (r1 < D) ? __bfloat162float(bm[r1]) : 0.0f;
        auto finish = [&](int t, int r, int32_t is, int32_t iu, float ws, float bv) {
            if (t >= n_tok || r >= D) return;
            float val = (static_cast<float>(is) * s_ssc[t] + static_cast<float>(iu) * s_usc[t]) * ws + bv;
            float sig = 1.0f / (1.0f + __expf(-val));
            if (warp == 0) {
                z_out[t * D + r] = sig;
            } else {
                rsn_out[t * D + r] = sig * (static_cast<float>(s_snq[t * D + r]) * s_ssc[t]);
                un_out[t * D + r] = static_cast<float>(s_unq[t * D + r]) * s_usc[t];
            }
        };
        finish(t0, r0, ss0, su0, w0, b0);
        finish(t0, r1, ss2, su2, w1, b1);
        finish(t1, r0, ss1, su1, w0, b0);
        finish(t1, r1, ss3, su3, w1, b1);
    }
#endif
}

// Grid: (D / 16), Block: 256 (8 warps): split-K=8 on wc [D, 2*D] (4 warps rsn, 4 warps un).
__global__ void shadow_gru_cand_mma_i8_kernel(
    const uint8_t* control_raw,
    const int64_t* dir_meta,
    float* __restrict__ s_state,
    const float* __restrict__ z_in,
    const float* __restrict__ rsn_in,
    const float* __restrict__ un_in,
    const int32_t* __restrict__ num_valid_ptr,
    const int8_t* __restrict__ wc,
    const __nv_bfloat16* __restrict__ bc,
    int T_cap, int D
) {
    if (dir_meta[0] == 0 || dir_meta[12] != 0) return;
    const int n_tok = (num_valid_ptr != nullptr) ? min(T_cap, max(0, *num_valid_ptr)) : T_cap;
    if (n_tok <= 0) return;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row_base = blockIdx.x * 16;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    __shared__ int8_t s_rq[8 * 1024];
    __shared__ int8_t s_uq[8 * 1024];
    __shared__ float s_rsc[8];
    __shared__ float s_usc[8];
    __shared__ int32_t s_red[8][32][4];

    if (warp < n_tok) {
        const int t = warp;
        float am_r = 0.0f, am_u = 0.0f;
        for (int j = lane; j < D; j += 32) {
            am_r = fmaxf(am_r, fabsf(rsn_in[t * D + j]));
            am_u = fmaxf(am_u, fabsf(un_in[t * D + j]));
        }
        am_r = fmaxf(__shfl_sync(0xffffffffu, warp_max(am_r), 0), 1e-8f);
        am_u = fmaxf(__shfl_sync(0xffffffffu, warp_max(am_u), 0), 1e-8f);
        const float inv_r = 127.0f / am_r;
        const float inv_u = 127.0f / am_u;
        if (lane == 0) { s_rsc[t] = am_r * (1.0f / 127.0f); s_usc[t] = am_u * (1.0f / 127.0f); }
        for (int j = lane; j < D; j += 32) {
            s_rq[t * D + j] = static_cast<int8_t>(__float2int_rn(rsn_in[t * D + j] * inv_r));
            s_uq[t * D + j] = static_cast<int8_t>(__float2int_rn(un_in[t * D + j] * inv_u));
        }
    }
    __syncthreads();

    const int chunks = D >> 5;
    const int cp = (chunks + 3) >> 2;
    const int w4 = warp & 3;
    const int c0 = w4 * cp;
    const int c1 = min(chunks, c0 + cp);
    const size_t wstride = static_cast<size_t>(2 * D + 16);
    int32_t d0, d1, d2, d3;
    if (warp < 4) {
        mma_m16n8k32_i8_range(wc, wstride, s_rq, static_cast<size_t>(D), row_base, D, n_tok, c0, c1, lane, d0, d1, d2, d3);
    } else {
        mma_m16n8k32_i8_range(wc + D, wstride, s_uq, static_cast<size_t>(D), row_base, D, n_tok, c0, c1, lane, d0, d1, d2, d3);
    }
    s_red[warp][lane][0] = d0; s_red[warp][lane][1] = d1;
    s_red[warp][lane][2] = d2; s_red[warp][lane][3] = d3;
    __syncthreads();

    if (warp == 0) {
        int32_t rs0 = 0, rs1 = 0, rs2 = 0, rs3 = 0;
        int32_t us0 = 0, us1 = 0, us2 = 0, us3 = 0;
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            rs0 += s_red[w][lane][0]; rs1 += s_red[w][lane][1];
            rs2 += s_red[w][lane][2]; rs3 += s_red[w][lane][3];
            us0 += s_red[w + 4][lane][0]; us1 += s_red[w + 4][lane][1];
            us2 += s_red[w + 4][lane][2]; us3 += s_red[w + 4][lane][3];
        }
        const int gid = lane >> 2;
        const int tid_g = lane & 3;
        const int r0 = row_base + gid;
        const int r1 = r0 + 8;
        const int t0 = tid_g * 2;
        const int t1 = t0 + 1;
        const float w0 = (r0 < D) ? w_row_scale<int8_t>(wc + static_cast<size_t>(r0) * wstride, 2 * D) : 0.0f;
        const float w1 = (r1 < D) ? w_row_scale<int8_t>(wc + static_cast<size_t>(r1) * wstride, 2 * D) : 0.0f;
        const float b0 = (r0 < D) ? __bfloat162float(bc[r0]) : 0.0f;
        const float b1 = (r1 < D) ? __bfloat162float(bc[r1]) : 0.0f;
        auto finish = [&](int t, int r, int32_t ir, int32_t iu, float ws, float bv) {
            if (t >= n_tok || r >= D) return;
            float dc = (static_cast<float>(ir) * s_rsc[t] + static_cast<float>(iu) * s_usc[t]) * ws;
            float cand = silu_f(dc + bv);
            float z = z_in[t * D + r];
            s_state[t * D + r] = (1.0f - z) * s_state[t * D + r] + z * cand;
        };
        finish(t0, r0, rs0, us0, w0, b0);
        finish(t0, r1, rs2, us2, w1, b1);
        finish(t1, r0, rs1, us1, w0, b0);
        finish(t1, r1, rs3, us3, w1, b1);
    }
#endif
}

// Grid: dim3(D_attn / 16, 3), Block: 128 (4 warps split-K): blockIdx.y = 0(Q), 1(K), 2(V) in parallel!
__global__ void shadow_depth_attn_qkv_mma_i8_kernel(
    const uint8_t* control_raw,
    const int64_t* dir_meta,
    const float* __restrict__ s_state,
    const int32_t* __restrict__ num_valid_ptr,
    const __nv_bfloat16* __restrict__ da_nw,
    const int8_t* __restrict__ da_qw,
    const int8_t* __restrict__ da_kvw,
    float* __restrict__ q_out,
    float* __restrict__ kv_cache,
    int kv_slot, int T_cap, int D, int D_attn
) {
    if (dir_meta[0] == 0 || dir_meta[12] != 0) return;
    if (kv_slot < 0 || kv_slot >= MAX_DEPTH_SLOTS) return;
    const int n_tok = (num_valid_ptr != nullptr) ? min(T_cap, max(0, *num_valid_ptr)) : T_cap;
    if (n_tok <= 0) return;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row_base = blockIdx.x * 16;
    const int which = blockIdx.y;  // 0=Q, 1=K, 2=V
    if (which == 0 && (q_out == nullptr || da_qw == nullptr)) return;
    const float inv_D = 1.0f / static_cast<float>(D);

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    __shared__ int8_t s_xq[8 * 1024];
    __shared__ float s_xsc[8];
    __shared__ int32_t s_red[4][32][4];

    for (int t = warp; t < n_tok; t += 4) {
        float sq = 0.0f;
        for (int j = lane; j < D; j += 32) {
            float v = s_state[t * D + j];
            sq += v * v;
        }
        sq = __shfl_sync(0xffffffffu, warp_sum(sq), 0);
        const float r = rsqrtf(sq * inv_D + 1e-5f);
        float am = 0.0f;
        for (int j = lane; j < D; j += 32) {
            am = fmaxf(am, fabsf(s_state[t * D + j] * r * __bfloat162float(da_nw[j])));
        }
        am = fmaxf(__shfl_sync(0xffffffffu, warp_max(am), 0), 1e-8f);
        const float inv_s = 127.0f / am;
        if (lane == 0) s_xsc[t] = am * (1.0f / 127.0f);
        for (int j = lane; j < D; j += 32) {
            s_xq[t * D + j] = static_cast<int8_t>(__float2int_rn(s_state[t * D + j] * r * __bfloat162float(da_nw[j]) * inv_s));
        }
    }
    __syncthreads();

    const size_t wstride = static_cast<size_t>(D + 16);
    const int8_t* wmat = (which == 0) ? da_qw : (which == 1 ? da_kvw : da_kvw + static_cast<size_t>(D_attn) * wstride);
    const int chunks = D >> 5;
    const int cp = (chunks + 3) >> 2;
    const int c0 = warp * cp;
    const int c1 = min(chunks, c0 + cp);
    int32_t d0, d1, d2, d3;
    mma_m16n8k32_i8_range(wmat, wstride, s_xq, static_cast<size_t>(D), row_base, D_attn, n_tok, c0, c1, lane, d0, d1, d2, d3);
    s_red[warp][lane][0] = d0; s_red[warp][lane][1] = d1;
    s_red[warp][lane][2] = d2; s_red[warp][lane][3] = d3;
    __syncthreads();

    if (warp == 0) {
        int32_t s0 = 0, s1 = 0, s2 = 0, s3 = 0;
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            s0 += s_red[w][lane][0]; s1 += s_red[w][lane][1];
            s2 += s_red[w][lane][2]; s3 += s_red[w][lane][3];
        }
        const int gid = lane >> 2;
        const int tid_g = lane & 3;
        const int r0 = row_base + gid;
        const int r1 = r0 + 8;
        const int t0 = tid_g * 2;
        const int t1 = t0 + 1;
        const float w0 = (r0 < D_attn) ? w_row_scale<int8_t>(wmat + static_cast<size_t>(r0) * wstride, D) : 0.0f;
        const float w1 = (r1 < D_attn) ? w_row_scale<int8_t>(wmat + static_cast<size_t>(r1) * wstride, D) : 0.0f;
        float* dst = (which == 0)
            ? q_out
            : (kv_cache + (static_cast<size_t>(kv_slot) * 2 + (which - 1)) * 8 * D_attn);
        if (t0 < n_tok) {
            if (r0 < D_attn) dst[t0 * D_attn + r0] = static_cast<float>(s0) * (s_xsc[t0] * w0);
            if (r1 < D_attn) dst[t0 * D_attn + r1] = static_cast<float>(s2) * (s_xsc[t0] * w1);
        }
        if (t1 < n_tok) {
            if (r0 < D_attn) dst[t1 * D_attn + r0] = static_cast<float>(s1) * (s_xsc[t1] * w0);
            if (r1 < D_attn) dst[t1 * D_attn + r1] = static_cast<float>(s3) * (s_xsc[t1] * w1);
        }
    }
#endif
}

// Grid: (D / 16), Block: 128 (4 warps split-K over D_attn=256).
__global__ void shadow_depth_attn_out_mma_i8_kernel(
    const uint8_t* control_raw,
    const int64_t* dir_meta,
    const float* __restrict__ s_state,
    const float* __restrict__ attn_in,
    const int32_t* __restrict__ num_valid_ptr,
    const int8_t* __restrict__ da_ow,
    float* __restrict__ cur_out,
    int T_cap, int D, int D_attn
) {
    if (dir_meta[0] == 0 || dir_meta[12] != 0) return;
    const int n_tok = (num_valid_ptr != nullptr) ? min(T_cap, max(0, *num_valid_ptr)) : T_cap;
    if (n_tok <= 0) return;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row_base = blockIdx.x * 16;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    __shared__ int8_t s_aq[8 * 256];
    __shared__ float s_asc[8];
    __shared__ int32_t s_red[4][32][4];

    for (int t = warp; t < n_tok; t += 4) {
        float am = 0.0f;
        for (int j = lane; j < D_attn; j += 32) am = fmaxf(am, fabsf(attn_in[t * D_attn + j]));
        am = fmaxf(__shfl_sync(0xffffffffu, warp_max(am), 0), 1e-8f);
        const float inv_s = 127.0f / am;
        if (lane == 0) s_asc[t] = am * (1.0f / 127.0f);
        for (int j = lane; j < D_attn; j += 32) s_aq[t * D_attn + j] = static_cast<int8_t>(__float2int_rn(attn_in[t * D_attn + j] * inv_s));
    }
    __syncthreads();

    const int chunks = D_attn >> 5;
    const int cp = (chunks + 3) >> 2;
    const int c0 = warp * cp;
    const int c1 = min(chunks, c0 + cp);
    const size_t wstride = static_cast<size_t>(D_attn + 16);
    int32_t d0, d1, d2, d3;
    mma_m16n8k32_i8_range(da_ow, wstride, s_aq, static_cast<size_t>(D_attn), row_base, D, n_tok, c0, c1, lane, d0, d1, d2, d3);
    s_red[warp][lane][0] = d0; s_red[warp][lane][1] = d1;
    s_red[warp][lane][2] = d2; s_red[warp][lane][3] = d3;
    __syncthreads();

    if (warp == 0) {
        int32_t s0 = 0, s1 = 0, s2 = 0, s3 = 0;
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            s0 += s_red[w][lane][0]; s1 += s_red[w][lane][1];
            s2 += s_red[w][lane][2]; s3 += s_red[w][lane][3];
        }
        const int gid = lane >> 2;
        const int tid_g = lane & 3;
        const int r0 = row_base + gid;
        const int r1 = r0 + 8;
        const int t0 = tid_g * 2;
        const int t1 = t0 + 1;
        const float w0 = (r0 < D) ? w_row_scale<int8_t>(da_ow + static_cast<size_t>(r0) * wstride, D_attn) : 0.0f;
        const float w1 = (r1 < D) ? w_row_scale<int8_t>(da_ow + static_cast<size_t>(r1) * wstride, D_attn) : 0.0f;
        if (t0 < n_tok) {
            if (r0 < D) cur_out[t0 * D + r0] = s_state[t0 * D + r0] + static_cast<float>(s0) * (s_asc[t0] * w0);
            if (r1 < D) cur_out[t0 * D + r1] = s_state[t0 * D + r1] + static_cast<float>(s2) * (s_asc[t0] * w1);
        }
        if (t1 < n_tok) {
            if (r0 < D) cur_out[t1 * D + r0] = s_state[t1 * D + r0] + static_cast<float>(s1) * (s_asc[t1] * w0);
            if (r1 < D) cur_out[t1 * D + r1] = s_state[t1 * D + r1] + static_cast<float>(s3) * (s_asc[t1] * w1);
        }
    }
#endif
}

// Grid: (D / 16), Block: 256 (8 warps): warps 0..3 compute wg (split-K=4) and warps 4..7 compute wu simultaneously!
__global__ void shadow_film_swiglu_gate_up_mma_i8_kernel(
    const uint8_t* control_raw,
    const int64_t* dir_meta,
    const float* __restrict__ cur_in,
    const int32_t* __restrict__ num_valid_ptr,
    const __nv_bfloat16* __restrict__ nw,
    const __nv_bfloat16* __restrict__ film_g,
    const __nv_bfloat16* __restrict__ film_b,
    const int8_t* __restrict__ wg,
    const __nv_bfloat16* __restrict__ bg,
    const int8_t* __restrict__ wu,
    const __nv_bfloat16* __restrict__ bu,
    float* __restrict__ mid_out,
    int T_cap, int E, int D, int tl_nvme_guard
) {
    if (dir_meta[0] == 0 || dir_meta[12] != 0) return;
    if (tl_nvme_guard >= 0) {
        const int64_t vcap_nvme = m_vram_cap(const_cast<int64_t*>(dir_meta), tl_nvme_guard);
        const int64_t rcap_nvme = m_ram_cap(const_cast<int64_t*>(dir_meta), tl_nvme_guard);
        if (layer_no_second_horizon_needed(vcap_nvme, rcap_nvme, E)) return;
    }
    const int n_tok = (num_valid_ptr != nullptr) ? min(T_cap, max(0, *num_valid_ptr)) : T_cap;
    if (n_tok <= 0) return;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row_base = blockIdx.x * 16;
    const float inv_D = 1.0f / static_cast<float>(D);

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    __shared__ int8_t s_uq[8 * 1024];
    __shared__ float s_usc[8];
    __shared__ int32_t s_red[8][32][4];

    if (warp < n_tok) {
        const int t = warp;
        float sq = 0.0f;
        for (int j = lane; j < D; j += 32) {
            float v = cur_in[t * D + j];
            sq += v * v;
        }
        sq = __shfl_sync(0xffffffffu, warp_sum(sq), 0);
        const float r = rsqrtf(sq * inv_D + 1e-5f);
        float am = 0.0f;
        for (int j = lane; j < D; j += 32) {
            float xn = cur_in[t * D + j] * r * __bfloat162float(nw[j]);
            float xf = xn * (1.0f + __bfloat162float(film_g[j])) + __bfloat162float(film_b[j]);
            am = fmaxf(am, fabsf(xf));
        }
        am = fmaxf(__shfl_sync(0xffffffffu, warp_max(am), 0), 1e-8f);
        const float inv_s = 127.0f / am;
        if (lane == 0) s_usc[t] = am * (1.0f / 127.0f);
        for (int j = lane; j < D; j += 32) {
            float xn = cur_in[t * D + j] * r * __bfloat162float(nw[j]);
            float xf = xn * (1.0f + __bfloat162float(film_g[j])) + __bfloat162float(film_b[j]);
            s_uq[t * D + j] = static_cast<int8_t>(__float2int_rn(xf * inv_s));
        }
    }
    __syncthreads();

    const int chunks = D >> 5;
    const int cp = (chunks + 3) >> 2;
    const int w4 = warp & 3;
    const int c0 = w4 * cp;
    const int c1 = min(chunks, c0 + cp);
    const size_t wstride = static_cast<size_t>(D + 16);
    const int8_t* wmat = (warp < 4) ? wg : wu;
    int32_t d0, d1, d2, d3;
    mma_m16n8k32_i8_range(wmat, wstride, s_uq, static_cast<size_t>(D), row_base, D, n_tok, c0, c1, lane, d0, d1, d2, d3);
    s_red[warp][lane][0] = d0; s_red[warp][lane][1] = d1;
    s_red[warp][lane][2] = d2; s_red[warp][lane][3] = d3;
    __syncthreads();

    if (warp == 0) {
        int32_t g0 = 0, g1 = 0, g2 = 0, g3 = 0;
        int32_t u0 = 0, u1 = 0, u2 = 0, u3 = 0;
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            g0 += s_red[w][lane][0]; g1 += s_red[w][lane][1];
            g2 += s_red[w][lane][2]; g3 += s_red[w][lane][3];
            u0 += s_red[w + 4][lane][0]; u1 += s_red[w + 4][lane][1];
            u2 += s_red[w + 4][lane][2]; u3 += s_red[w + 4][lane][3];
        }
        const int gid = lane >> 2;
        const int tid_g = lane & 3;
        const int r0 = row_base + gid;
        const int r1 = r0 + 8;
        const int t0 = tid_g * 2;
        const int t1 = t0 + 1;
        const float wg0 = (r0 < D) ? w_row_scale<int8_t>(wg + static_cast<size_t>(r0) * wstride, D) : 0.0f;
        const float wg1 = (r1 < D) ? w_row_scale<int8_t>(wg + static_cast<size_t>(r1) * wstride, D) : 0.0f;
        const float wu0 = (r0 < D) ? w_row_scale<int8_t>(wu + static_cast<size_t>(r0) * wstride, D) : 0.0f;
        const float wu1 = (r1 < D) ? w_row_scale<int8_t>(wu + static_cast<size_t>(r1) * wstride, D) : 0.0f;
        const float bg0 = (r0 < D) ? __bfloat162float(bg[r0]) : 0.0f;
        const float bg1 = (r1 < D) ? __bfloat162float(bg[r1]) : 0.0f;
        const float bu0 = (r0 < D) ? __bfloat162float(bu[r0]) : 0.0f;
        const float bu1 = (r1 < D) ? __bfloat162float(bu[r1]) : 0.0f;
        auto finish = [&](int t, int r, int32_t ig, int32_t iu, float wsg, float wsu, float bvg, float bvu) {
            if (t >= n_tok || r >= D) return;
            float sc = s_usc[t];
            float sg = silu_f(static_cast<float>(ig) * (sc * wsg) + bvg);
            float su = static_cast<float>(iu) * (sc * wsu) + bvu;
            mid_out[t * D + r] = sg * su;
        };
        finish(t0, r0, g0, u0, wg0, wu0, bg0, bu0);
        finish(t0, r1, g2, u2, wg1, wu1, bg1, bu1);
        finish(t1, r0, g1, u1, wg0, wu0, bg0, bu0);
        finish(t1, r1, g3, u3, wg1, wu1, bg1, bu1);
    }
#endif
}

// Grid: (D / 16), Block: 128 (4 warps split-K over D).
__global__ void shadow_swiglu_down_res_mma_i8_kernel(
    const uint8_t* control_raw,
    const int64_t* dir_meta,
    const float* __restrict__ cur_in,
    const float* __restrict__ mid_in,
    const int32_t* __restrict__ num_valid_ptr,
    const int8_t* __restrict__ wd,
    float* __restrict__ out_fp32,
    __nv_bfloat16* __restrict__ out_bf16,
    int T_cap, int E, int D, int tl_nvme_guard
) {
    if (dir_meta[0] == 0 || dir_meta[12] != 0) return;
    if (tl_nvme_guard >= 0) {
        const int64_t vcap_nvme = m_vram_cap(const_cast<int64_t*>(dir_meta), tl_nvme_guard);
        const int64_t rcap_nvme = m_ram_cap(const_cast<int64_t*>(dir_meta), tl_nvme_guard);
        if (layer_no_second_horizon_needed(vcap_nvme, rcap_nvme, E)) return;
    }
    const int n_tok = (num_valid_ptr != nullptr) ? min(T_cap, max(0, *num_valid_ptr)) : T_cap;
    if (n_tok <= 0) return;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row_base = blockIdx.x * 16;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    __shared__ int8_t s_mq[8 * 1024];
    __shared__ float s_msc[8];
    __shared__ int32_t s_red[4][32][4];

    for (int t = warp; t < n_tok; t += 4) {
        float am = 0.0f;
        for (int j = lane; j < D; j += 32) am = fmaxf(am, fabsf(mid_in[t * D + j]));
        am = fmaxf(__shfl_sync(0xffffffffu, warp_max(am), 0), 1e-8f);
        const float inv_s = 127.0f / am;
        if (lane == 0) s_msc[t] = am * (1.0f / 127.0f);
        for (int j = lane; j < D; j += 32) s_mq[t * D + j] = static_cast<int8_t>(__float2int_rn(mid_in[t * D + j] * inv_s));
    }
    __syncthreads();

    const int chunks = D >> 5;
    const int cp = (chunks + 3) >> 2;
    const int c0 = warp * cp;
    const int c1 = min(chunks, c0 + cp);
    const size_t wstride = static_cast<size_t>(D + 16);
    int32_t d0, d1, d2, d3;
    mma_m16n8k32_i8_range(wd, wstride, s_mq, static_cast<size_t>(D), row_base, D, n_tok, c0, c1, lane, d0, d1, d2, d3);
    s_red[warp][lane][0] = d0; s_red[warp][lane][1] = d1;
    s_red[warp][lane][2] = d2; s_red[warp][lane][3] = d3;
    __syncthreads();

    if (warp == 0) {
        int32_t s0 = 0, s1 = 0, s2 = 0, s3 = 0;
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            s0 += s_red[w][lane][0]; s1 += s_red[w][lane][1];
            s2 += s_red[w][lane][2]; s3 += s_red[w][lane][3];
        }
        const int gid = lane >> 2;
        const int tid_g = lane & 3;
        const int r0 = row_base + gid;
        const int r1 = r0 + 8;
        const int t0 = tid_g * 2;
        const int t1 = t0 + 1;
        const float w0 = (r0 < D) ? w_row_scale<int8_t>(wd + static_cast<size_t>(r0) * wstride, D) : 0.0f;
        const float w1 = (r1 < D) ? w_row_scale<int8_t>(wd + static_cast<size_t>(r1) * wstride, D) : 0.0f;
        auto finish = [&](int t, int r, int32_t iv, float ws) {
            if (t >= n_tok || r >= D) return;
            float val = cur_in[t * D + r] + static_cast<float>(iv) * (s_msc[t] * ws);
            if (out_fp32 != nullptr) out_fp32[t * D + r] = val;
            if (out_bf16 != nullptr) out_bf16[t * D + r] = __float2bfloat16(val);
        };
        finish(t0, r0, s0, w0);
        finish(t0, r1, s2, w1);
        finish(t1, r0, s1, w0);
        finish(t1, r1, s3, w1);
    }
#endif
}

// Grid: dim3(E / 16, do_nvme ? 2 : 1), Block: 256 (8 warps split-K=8 over H and D_b).
__global__ void score_horizons_dual_mma_i8_kernel(
    const uint8_t* control_raw,
    const int64_t* dir_meta,
    const int8_t* __restrict__ h_q,
    const float* __restrict__ h_sc,
    const int8_t* __restrict__ fd_q,
    const float* __restrict__ fd_sc,
    const int8_t* __restrict__ fn_q,
    const float* __restrict__ fn_sc,
    const int32_t* __restrict__ num_valid_ptr,
    const int8_t* __restrict__ w_router_dma,
    const float* __restrict__ bias_dma,
    const int8_t* __restrict__ q_dma_w,
    const __nv_bfloat16* __restrict__ q_dma_b,
    const int8_t* __restrict__ w_router_nvme,
    const float* __restrict__ bias_nvme,
    const int8_t* __restrict__ q_nvme_w,
    const __nv_bfloat16* __restrict__ q_nvme_b,
    float* __restrict__ logits_dma_out,
    float* __restrict__ logits_nvme_out,
    int T_cap, int H, int E, int D_b, int is_sigmoid, int tl_nvme,
    float gamma_dma, float gamma_nvme
) {
    if (dir_meta[0] == 0 || dir_meta[12] != 0) return;
    const bool is_nvme = (blockIdx.y == 1);
    if (is_nvme) {
        if (w_router_nvme == nullptr || logits_nvme_out == nullptr) return;
        const int64_t vcap_nvme = m_vram_cap(const_cast<int64_t*>(dir_meta), tl_nvme);
        const int64_t rcap_nvme = m_ram_cap(const_cast<int64_t*>(dir_meta), tl_nvme);
        if (layer_no_second_horizon_needed(vcap_nvme, rcap_nvme, E)) return;
    }
    const int n_tok = (num_valid_ptr != nullptr) ? min(T_cap, max(0, *num_valid_ptr)) : T_cap;
    if (n_tok <= 0) return;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row_base = blockIdx.x * 16;

    const int8_t* w_mat = is_nvme ? w_router_nvme : w_router_dma;
    const int8_t* fq_cur = is_nvme ? fn_q : fd_q;
    const float* fsc_cur = is_nvme ? fn_sc : fd_sc;
    const int8_t* q_mat = is_nvme ? q_nvme_w : q_dma_w;
    const __nv_bfloat16* q_b_base = is_nvme ? q_nvme_b : q_dma_b;
    const float* rb_base = is_nvme ? bias_nvme : bias_dma;
    const float gamma = is_nvme ? gamma_nvme : gamma_dma;
    float* out_base = is_nvme ? logits_nvme_out : logits_dma_out;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    __shared__ int32_t s_red_h[8][32][4];
    __shared__ int32_t s_red_q[8][32][4];

    const int ch = H >> 5;
    const int cph = (ch + 7) >> 3;
    int32_t h0, h1, h2, h3;
    mma_m16n8k32_i8_range(
        w_mat, static_cast<size_t>(H + 16), h_q, static_cast<size_t>(H),
        row_base, E, n_tok, warp * cph, min(ch, (warp + 1) * cph), lane, h0, h1, h2, h3);
    s_red_h[warp][lane][0] = h0; s_red_h[warp][lane][1] = h1;
    s_red_h[warp][lane][2] = h2; s_red_h[warp][lane][3] = h3;

    if (q_mat != nullptr && fq_cur != nullptr) {
        const int cd = D_b >> 5;
        const int cpd = (cd + 7) >> 3;
        int32_t q0, q1, q2, q3;
        mma_m16n8k32_i8_range(
            q_mat, static_cast<size_t>(D_b + 16), fq_cur, static_cast<size_t>(D_b),
            row_base, E, n_tok, warp * cpd, min(cd, (warp + 1) * cpd), lane, q0, q1, q2, q3);
        s_red_q[warp][lane][0] = q0; s_red_q[warp][lane][1] = q1;
        s_red_q[warp][lane][2] = q2; s_red_q[warp][lane][3] = q3;
    } else {
        s_red_q[warp][lane][0] = 0; s_red_q[warp][lane][1] = 0;
        s_red_q[warp][lane][2] = 0; s_red_q[warp][lane][3] = 0;
    }
    __syncthreads();

    if (warp == 0) {
        int32_t sh0 = 0, sh1 = 0, sh2 = 0, sh3 = 0;
        int32_t sq0 = 0, sq1 = 0, sq2 = 0, sq3 = 0;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            sh0 += s_red_h[w][lane][0]; sh1 += s_red_h[w][lane][1];
            sh2 += s_red_h[w][lane][2]; sh3 += s_red_h[w][lane][3];
            sq0 += s_red_q[w][lane][0]; sq1 += s_red_q[w][lane][1];
            sq2 += s_red_q[w][lane][2]; sq3 += s_red_q[w][lane][3];
        }
        const int gid = lane >> 2;
        const int tid_g = lane & 3;
        const int r0 = row_base + gid;
        const int r1 = r0 + 8;
        const int t0 = tid_g * 2;
        const int t1 = t0 + 1;
        const float wh0 = (r0 < E) ? w_row_scale<int8_t>(w_mat + static_cast<size_t>(r0) * (H + 16), H) : 0.0f;
        const float wh1 = (r1 < E) ? w_row_scale<int8_t>(w_mat + static_cast<size_t>(r1) * (H + 16), H) : 0.0f;
        const float wq0 = (r0 < E && q_mat != nullptr) ? w_row_scale<int8_t>(q_mat + static_cast<size_t>(r0) * (D_b + 16), D_b) : 0.0f;
        const float wq1 = (r1 < E && q_mat != nullptr) ? w_row_scale<int8_t>(q_mat + static_cast<size_t>(r1) * (D_b + 16), D_b) : 0.0f;
        const float qb0 = (r0 < E && q_b_base != nullptr) ? __bfloat162float(q_b_base[r0]) : 0.0f;
        const float qb1 = (r1 < E && q_b_base != nullptr) ? __bfloat162float(q_b_base[r1]) : 0.0f;
        const float rb0 = (r0 < E && rb_base != nullptr) ? rb_base[r0] : 0.0f;
        const float rb1 = (r1 < E && rb_base != nullptr) ? rb_base[r1] : 0.0f;
        auto finish = [&](int t, int r, int32_t ih, int32_t iq, float wh, float wq, float qb, float rb) {
            if (t >= n_tok || r >= E) return;
            float sh = static_cast<float>(ih) * (h_sc[t] * wh);
            float sq = (fsc_cur != nullptr) ? (static_cast<float>(iq) * (fsc_cur[t] * wq)) : 0.0f;
            float lg = gamma * sh + sq + qb;
            out_base[t * E + r] = router_score_activate(lg, rb, is_sigmoid);
        };
        finish(t0, r0, sh0, sq0, wh0, wq0, qb0, rb0);
        finish(t0, r1, sh2, sq2, wh1, wq1, qb1, rb1);
        finish(t1, r0, sh1, sq1, wh0, wq0, qb0, rb0);
        finish(t1, r1, sh3, sq3, wh1, wq1, qb1, rb1);
    }
#endif
}

// Negative means no survival input. Zero denotes a masked row.
__global__ void set_tok_surv_kernel(
    const int64_t* dir_meta,
    float* __restrict__ tok_surv_out,
    const float* __restrict__ tok_surv_in,
    const int32_t* __restrict__ num_valid_ptr,
    int in_len
) {
    if (dir_meta[0] == 0 || dir_meta[12] != 0) return;
    const int t = threadIdx.x;
    if (tok_surv_in == nullptr || in_len <= 0) {
        tok_surv_out[t] = -1.0f;
        return;
    }
    const int n_tok = (num_valid_ptr != nullptr) ? min(in_len, max(0, *num_valid_ptr)) : in_len;
    float v = (t < n_tok) ? tok_surv_in[t] : 0.0f;
    if (!(v >= 0.0f)) v = 0.0f;
    if (v > 1.0f) v = 1.0f;
    tok_surv_out[t] = v;
}

#ifndef FLARE_MOE_FIRST_DEMAND
template<bool Forecast = false>
#endif
__global__ void issue_prefetch_kernel(
    uint8_t* control_raw,
    uint64_t* dev_comp,
    int64_t* dir_meta,
    int32_t* vram_slot,
    int32_t* ram_slot,
    int32_t* inflight_slot,
    int32_t* inflight_is_bypass,
    int32_t* inflight_comp,
    uint64_t* inflight_cookie,
    int32_t* ram_inflight_slot,
    int32_t* ram_inflight_comp,
    uint64_t* ram_inflight_cookie,
    int32_t* admit_score, int history_size,
    int32_t* vram_owner,
    uint64_t* vram_last_use,
    uint64_t* vram_pin_step,
    int32_t* vram_slot_comp,
    uint64_t* vram_slot_cookie,
    int32_t* ram_owner,
    uint64_t* ram_last_use,
    int32_t* ram_slot_comp,
    uint64_t* ram_slot_cookie,
    uint8_t* vram_slot_n_cmds,
    uint8_t* ram_slot_n_cmds,
    uint8_t* inflight_n_cmds,
    uint8_t* ram_inflight_n_cmds,
    uint8_t* ram_slot_format,
    uint8_t* vram_slot_needs_unpack,
    uint64_t* comp_slot_expected,
#ifndef FLARE_MOE_FIRST_DEMAND
    float* logits_in,   // [T, E], written before selection in the fused path
#else
    const float* __restrict__ logits_in,   // [T, E]
#endif
    const int32_t* __restrict__ num_valid_ptr,
    int target_layer, int E, int T_cap, int spec_width,
    int budget_m, int is_nvme_warm, int is_sigmoid, int max_bg_inflight,
    float cal_alpha, float cal_beta, int use_calibrated,
    int top_k_margin, int pin_horizon,
    CanonicalAtomConfig atom_cfg,
    const int64_t* vram_slot_byte_off = nullptr,
    const int64_t* ram_slot_byte_off = nullptr,
    const int32_t* expert_rate_all = nullptr,
    const int64_t* rate_bytes = nullptr,
    int num_rates = 1,
    const float* __restrict__ tok_surv = nullptr,
#ifndef FLARE_MOE_FIRST_DEMAND
    RouterPolicy router = {-1, 0.0}, float* probabilities = nullptr, RateSlabs slabs = {},
    forecast::Gate gate = {}
) {
    if constexpr (Forecast) {
        // The following layer's forecast runs alongside a persistent expert pass.
        // A separate one-block issue launch may wait behind that entire pass.
        if (T_cap <= 8)
            forecast::score<8>(gate.input, gate.norm, gate.weights, gate.bias, num_valid_ptr, T_cap, logits_in);
        else
            forecast::score<16>(gate.input, gate.norm, gate.weights, gate.bias, num_valid_ptr, T_cap, logits_in);
        if (!forecast::last_scorer(logits_in + 17 * forecast::experts)) return;
    } else if (blockIdx.x != 0 || threadIdx.x >= 256) return;
#else
    RouterPolicy router = {-1, 0.0}, float* probabilities = nullptr, RateSlabs slabs = {}
) {
    if (blockIdx.x != 0 || threadIdx.x >= 256) return;
#endif

    if (dir_meta[0] == 0 || dir_meta[12] != 0) return;

    const bool refresh = slabs.begin && router.early && router.kind == 0;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    auto* hdr = reinterpret_cast<ControlHeader*>(control_raw);

    __shared__ int32_t s_n_tok;
    __shared__ uint64_t s_active_inflight;
    __shared__ uint64_t s_ring_queued;
    __shared__ EvictionSweep sweep;
    __shared__ int64_t s_vbase, s_vcap, s_rbase, s_rcap;
    __shared__ int32_t s_is_dev;
    __shared__ uint64_t* s_comp;
    __shared__ uint64_t s_ring_cap;
    __shared__ uint64_t s_comp_slots;
    if (tid == 0) {
        s_n_tok = (num_valid_ptr != nullptr) ? min(T_cap, max(0, *num_valid_ptr)) : T_cap;
        sweep = EvictionSweep::read(dir_meta);
        s_vbase = m_vram_base(dir_meta, target_layer);
        s_vcap = m_vram_cap(dir_meta, target_layer);
        s_rbase = m_ram_base(dir_meta, target_layer);
        s_rcap = m_ram_cap(dir_meta, target_layer);
        if (refresh) {
            // A same-layer forecast only updates the device directory.
            s_active_inflight = s_ring_queued = s_ring_cap = s_comp_slots = 0;
            s_is_dev = 0;
            s_comp = nullptr;
        } else {
            s_active_inflight = ld_acquire_sys_u64(&hdr->active_inflight);
            uint64_t q_tail = hdr->cmd_tail;
            uint64_t q_head = ld_acquire_sys_u64(&hdr->cmd_head);
            s_ring_queued = (q_tail >= q_head) ? (q_tail - q_head) : 0ULL;
            bool dev_c = is_dev_completions(hdr, dev_comp);
            s_is_dev = dev_c ? 1 : 0;
            s_comp = dev_c ? dev_comp : completions_ptr(hdr, dev_comp);
            s_ring_cap = static_cast<uint64_t>(hdr->ring_capacity);
            s_comp_slots = static_cast<uint64_t>(hdr->completion_slots);
        }
    }
    __syncthreads();

    const int n_tok = s_n_tok;
    const auto limits = prefetch_limits(use_calibrated, s_rcap >= E, is_nvme_warm != 0, budget_m);
    if (n_tok <= 0 || limits.budget == 0) return;
    // The same-layer forecast refreshes replacement choices without submitting work.
    if (slabs.begin && (s_rcap < E || (!refresh && slabs.pending(target_layer) >= 0))) return;

    const bool calibrated_router = router.kind >= 0;
    const bool has_ram_tier = (s_rcap > 0);
    const bool is_varrate_pool = (vram_slot_byte_off != nullptr);
    // When the target layer is 100% RAM-resident (s_rcap >= E) and a calibrated
    // predictor is active, repurpose the 2nd horizon head (is_nvme_warm != 0) as
    // a far-ahead RAM->VRAM DMA prefetcher. Uncalibrated direct routing has low
    // 4-layer-ahead precision and wastes PCIe bandwidth if allowed to prefetch far.
    const bool ram_far_dma = (is_nvme_warm != 0) && has_ram_tier && (s_rcap >= E) && (use_calibrated != 0);
    const bool do_nvme_to_ram = (is_nvme_warm != 0) && !ram_far_dma;
    const VarrateDisjointFlags vr_flags = refresh ? VarrateDisjointFlags{} : query_varrate_disjoint_flags(
        hdr, dir_meta, vram_slot_byte_off, s_vcap, s_rcap, E);
    const bool varrate_disjoint = vr_flags.varrate_disjoint;
    const bool varrate_full_fit = vr_flags.varrate_full_fit;
    const bool exclusive_ram = vr_flags.exclusive_ram;
    const int64_t bypass_base = dir_meta[5];
    const int64_t bypass_cap = dir_meta[6];
    const bool partial_varrate_ram = varrate_disjoint && has_ram_tier && (s_rcap < static_cast<int64_t>(E));
    const bool use_bypass_prefetch = (!do_nvme_to_ram) && (!ram_far_dma) && (bypass_cap >= 64)
        && ((!is_varrate_pool && (exclusive_ram || !has_ram_tier)) || partial_varrate_ram);
    const uint64_t total_pending = do_nvme_to_ram
        ? s_active_inflight
        : (s_active_inflight + s_ring_queued);
    const bool single_tok_excl = (n_tok == 1 && exclusive_ram && !varrate_full_fit);
    const int disk_cmds = static_cast<int>(canonical_disk_cmds(atom_cfg));
    const int nvme_cap_exp = (E >= 512)
        ? min(max_bg_inflight, single_tok_excl ? 8 : 20)
        : min(max_bg_inflight, 8);
    const int nvme_cap = nvme_cap_exp * disk_cmds;
    const int link_cap = (do_nvme_to_ram || !has_ram_tier)
        ? nvme_cap
        : (single_tok_excl ? min(max_bg_inflight, 8) : max_bg_inflight);
    // Closed-loop queue pacing: count host-active transfers (inflight + host-queued IO/DMA/D2H)
    // and, on the H2D/2-tier branch, fresh ring-queued demand misses so speculative prefetch backs
    // off before saturating NVMe or PCIe behind demand reads without H2D bursts starving NVMe warm.
    if (do_nvme_to_ram) {
        const bool no_nvme = is_varrate_pool
            ? (varrate_disjoint
                ? varrate_full_fit
                : (s_vcap >= static_cast<int64_t>(E) || s_rcap >= static_cast<int64_t>(E)))
            : layer_no_nvme_needed(s_vcap, s_rcap, E);
        if (no_nvme) return;
        if (total_pending >= static_cast<uint64_t>(nvme_cap)) return;
    } else {
        if (!slabs.begin && s_vcap >= static_cast<int64_t>(E) && !exclusive_ram) return;
        if (!slabs.begin && s_vcap <= 0 && !use_bypass_prefetch) return;
        if ((!calibrated_router || (slabs.begin && !refresh)) && total_pending >= static_cast<uint64_t>(link_cap)) return;
    }

    __shared__ float s_union[SMEM_CAP];
    __shared__ float s_tmp[SMEM_CAP];
    __shared__ float s_red[8];
    __shared__ int32_t s_red_idx[8];
    __shared__ float s_thresh[16];
    __shared__ float s_sk;
    __shared__ float s_skp1;
    __shared__ int32_t s_pick_done;
    __shared__ int32_t s_top_ids[64];
    __shared__ float s_top_prob[64];
    __shared__ int32_t s_top_cnt;
    __shared__ uint64_t s_slot_scores[SMEM_CAP];
    __shared__ uint64_t s_rslot_scores[SMEM_CAP];
    __shared__ uint64_t s_red_u64[8];
    __shared__ int32_t s_red_u64_i[8];

    const float surv[8] = {1.0f, 0.72f, 0.52f, 0.37f, 0.27f, 0.20f, 0.15f, 0.12f};
    __shared__ float s_tok_surv[16];
    __shared__ int32_t s_has_live_surv;
    const int tok_lim = min(n_tok, 16);
    if (tid < tok_lim) {
        float v = (tok_surv != nullptr) ? tok_surv[tid] : 0.0f;
        s_tok_surv[tid] = (v > 0.0f) ? fminf(v, 1.0f) : 0.0f;
    }
    if (tid == 0) {
        int has_surv = 0;
        if (tok_surv != nullptr) {
            for (int t = 0; t < tok_lim; ++t) {
                if (tok_surv[t] > 0.0f) {
                    has_surv = 1;
                    break;
                }
            }
        }
        s_has_live_surv = has_surv;
    }
    __syncthreads();
    const bool has_live_surv = (s_has_live_surv != 0);

    if (limits.probability_floor > 0.0f && tok_surv && tok_surv[0] >= 0.0f && !has_live_surv) return;

    const int64_t slab_bytes_gate = dir_meta[2];
    const bool large_slab = (slab_bytes_gate >= (8LL << 20))
        || (is_varrate_pool && slab_bytes_gate >= (4LL << 20));
    float min_prob = 0.0f;

    if (use_calibrated != 0) {
        // Exact Platt-calibrated marginal union probability:
        //   When top_k_margin > 0: shift row by exact top-k rank boundary 0.5 * (s_(k) + s_(k+1))
        //   before applying sigmoid(cal_alpha * margin + cal_beta).
        //   P_union(e) = 1 - prod_{t=0..tok_lim-1} (1 - surv[t] * p_{t,e})
        if (router.early && slabs.saved && E == 384 && top_k_margin == 6) {
            // Each warp owns twelve logits per lane. Only the two values at
            // the cutoff are needed, so ties need no global expert ordering.
            for (int t = warp; t < tok_lim; t += 8) {
                const float* row = logits_in + t * 384;
                float values[12];
                #pragma unroll
                for (int j = 0; j < 12; ++j) values[j] = row[32 * j + lane];
                float sixth = 0.0f;
                #pragma unroll 1
                for (int rank = 0; rank < 7; ++rank) {
                    float local = -1e30f;
                    #pragma unroll
                    for (int j = 0; j < 12; ++j) local = fmaxf(local, values[j]);
                    float peak = local;
                    #pragma unroll
                    for (int delta = 16; delta; delta >>= 1)
                        peak = fmaxf(peak, __shfl_down_sync(0xffffffffu, peak, delta));
                    peak = __shfl_sync(0xffffffffu, peak, 0);
                    if (rank == 5) sixth = peak;
                    if (rank == 6) {
                        if (lane == 0) s_thresh[t] = RouterPolicy::midpoint(sixth, peak);
                        break;
                    }
                    const int winner = __ffs(__ballot_sync(0xffffffffu, peak == local)) - 1;
                    bool remove = lane == winner;
                    #pragma unroll
                    for (int j = 0; j < 12; ++j) {
                        if (remove && values[j] == peak) {
                            values[j] = -1e30f;
                            remove = false;
                        }
                    }
                }
            }
            __syncthreads();
            for (int e = tid; e < 384; e += 256) {
                float miss = 1.0f;
                #pragma unroll 4
                for (int t = 0; t < tok_lim; ++t) {
                    const float margin = logits_in[t * 384 + e] - s_thresh[t];
                    // Both calibrated curves are below the 0.12 floor for
                    // margins below -0.08. Keep the row product in order.
                    if (margin >= -0.08f) miss *= 1.0f - router.probability(margin);
                }
                s_union[e] = 1.0f - miss;
            }
            __syncthreads();
        } else if (E <= 1024) {
            // Warp-parallel register top-k margin: 1 warp per token, zero block barriers inside the k loop.
            for (int token = warp; token < tok_lim; token += 8) {
                float thresh = 0.0f;
                if (top_k_margin > 0 && top_k_margin < E) {
                    const float* row = logits_in + token * E;
                    // Compile-time unrolled register array + 32-bit mask keeps all 32 entries in
                    // hardware registers (zero local-memory spill).
                    float reg_v[32];
                    #pragma unroll
                    for (int j = 0; j < 32; ++j) {
                        int e = (j << 5) + lane;
                        reg_v[j] = (e < E) ? row[e] : -1e30f;
                    }
                    uint32_t used_mask = 0u;
                    float sk = -1e30f;
                    float skp1 = -1e30f;
                    for (int r = 0; r <= top_k_margin; ++r) {
                        float bv = -1e30f;
                        int bi = -1;
                        #pragma unroll
                        for (int j = 0; j < 32; ++j) {
                            if ((used_mask & (1u << j)) == 0u) {
                                float v = reg_v[j];
                                if (v > bv) {
                                    bv = v;
                                    bi = (j << 5) + lane;
                                }
                            }
                        }
                        #pragma unroll
                        for (int off = 16; off > 0; off >>= 1) {
                            float ov = __shfl_down_sync(0xffffffffu, bv, off);
                            int oi = __shfl_down_sync(0xffffffffu, bi, off);
                            if (ov > bv || (ov == bv && oi >= 0 && (bi < 0 || oi < bi))) {
                                bv = ov;
                                bi = oi;
                            }
                        }
                        int win_idx = __shfl_sync(0xffffffffu, bi, 0);
                        float win_val = __shfl_sync(0xffffffffu, bv, 0);
                        if (win_idx >= 0 && (win_idx & 31) == lane) {
                            used_mask |= (1u << (win_idx >> 5));
                        }
                        if (r == top_k_margin - 1) sk = win_val;
                        if (r == top_k_margin) skp1 = win_val;
                    }
                    thresh = RouterPolicy::midpoint(sk, skp1);
                }
                if (lane == 0) s_thresh[token] = thresh;
            }
            __syncthreads();
            for (int e = tid; e < E; e += 256) {
                float u_prod = 1.0f;
                for (int t = 0; t < tok_lim; ++t) {
                    const float sw = has_live_surv
                        ? s_tok_surv[t]
                        : surv[(spec_width > 1) ? (t % min(spec_width, 8)) : 0];
                    float sc_m = logits_in[t * E + e] - s_thresh[t];
                    if (calibrated_router) {
                        // The early gate uses the calibrated 0.12 row floor before union.
                        // The post-FFN shared gate requires a 0.99 row on its own.
                        const float p = router.probability(sc_m);
                        if (!slabs.begin || router.early || p >= PrefetchLimits::row_floor(true)) u_prod *= 1.0f - p;
                        continue;
                    }
                    float p_te = 1.0f / (1.0f + __expf(-(cal_alpha * sc_m + cal_beta)));
                    // Suppress low-probability per-token noise before multi-token unioning so
                    // weak scores from many rows do not trigger a transfer.
                    u_prod *= limits.miss_probability(p_te, sw, slabs.begin != nullptr);
                }
                s_union[e] = 1.0f - u_prod;
            }
            __syncthreads();
        } else {
            for (int e = tid; e < E; e += 256) s_union[e] = 1.0f;
            __syncthreads();
            for (int t = 0; t < tok_lim; ++t) {
                const float* row = logits_in + t * E;
                float thresh = 0.0f;
                if (top_k_margin > 0 && top_k_margin < E) {
                    for (int e = tid; e < E; e += 256) s_tmp[e] = row[e];
                    __syncthreads();
                    for (int r = 0; r <= top_k_margin; ++r) {
                        float bv = -1e30f;
                        int bi = -1;
                        for (int e = tid; e < E; e += 256) {
                            float v = s_tmp[e];
                            if (v > bv) { bv = v; bi = e; }
                        }
                        #pragma unroll
                        for (int off = 16; off > 0; off >>= 1) {
                            float ov = __shfl_down_sync(0xffffffffu, bv, off);
                            int oi = __shfl_down_sync(0xffffffffu, bi, off);
                            if (ov > bv) { bv = ov; bi = oi; }
                        }
                        if (lane == 0) { s_red[warp] = bv; s_red_idx[warp] = bi; }
                        __syncthreads();
                        if (tid == 0) {
                            float gv = -1e30f;
                            int gi = -1;
                            for (int w = 0; w < 8; ++w) {
                                if (s_red[w] > gv) { gv = s_red[w]; gi = s_red_idx[w]; }
                            }
                            if (gi >= 0) s_tmp[gi] = -1e30f;
                            if (r == top_k_margin - 1) s_sk = gv;
                            if (r == top_k_margin) s_skp1 = gv;
                        }
                        __syncthreads();
                    }
                    thresh = 0.5f * (s_sk + s_skp1);
                }
                const float sw = has_live_surv
                    ? s_tok_surv[t]
                    : surv[(spec_width > 1) ? (t % min(spec_width, 8)) : 0];
                for (int e = tid; e < E; e += 256) {
                    float sc_m = row[e] - thresh;
                    float p_te = 1.0f / (1.0f + expf(-(cal_alpha * sc_m + cal_beta)));
                    s_union[e] *= limits.miss_probability(p_te, sw, slabs.begin != nullptr);
                }
                __syncthreads();
            }
            for (int e = tid; e < E; e += 256) s_union[e] = 1.0f - s_union[e];
            __syncthreads();
        }
        // Hardware-geometry + closed-loop congestion precision gate:
        // - High-E small-slab (E >= 512 && !large_slab): closed-loop congestion ramp with total_pending.
        // - Large slabs (>= 8 MiB):
        //   * k_dma=1 RAM->VRAM: 0.60 when live per-token survival covers all admitted tokens
        //     (prevents demand stalls on admitted positions 3..7 without false-positive bloat),
        //     else legacy 0.52.
        //   * ram_far_dma (100% RAM-resident 2nd horizon k_nvme=4 & embed_L1..L3): strict 0.80.
        //   * NVMe->RAM warm (partial RAM): 0.58 when RAM >= 60% else 0.78; 2-tier: 0.78.
        // - Small slabs (< 8 MiB, E < 512): aggressive prefetching (0.22 / 0.30 / 0.38 / 0.55 far).
        if (E >= 512 && !large_slab) {
            if (do_nvme_to_ram) {
                const float base_p = exclusive_ram ? ((n_tok == 1) ? 0.78f : 0.56f) : 0.30f;
                const int low_mark = (single_tok_excl ? 2 : 4) * disk_cmds;
                const float cong = fminf(
                    1.0f,
                    fmaxf(0.0f, static_cast<float>(static_cast<int>(total_pending) - low_mark)
                                / static_cast<float>(max(1, nvme_cap - low_mark))));
                const float hi_p = single_tok_excl ? 0.90f : 0.86f;
                min_prob = base_p + cong * (hi_p - base_p);
            } else if (ram_far_dma) {
                const float base_p = (n_tok == 1) ? 0.70f : 0.55f;
                const int low_mark = max(4, link_cap / 4);
                const float cong = fminf(
                    1.0f,
                    fmaxf(0.0f, static_cast<float>(static_cast<int>(total_pending) - low_mark)
                                / static_cast<float>(max(1, link_cap - low_mark))));
                min_prob = base_p + cong * (0.86f - base_p);
            } else if (!has_ram_tier) {
                const float base_p = (n_tok == 1) ? 0.68f : 0.62f;
                const int low_mark = 4 * disk_cmds;
                const float cong = fminf(
                    1.0f,
                    fmaxf(0.0f, static_cast<float>(static_cast<int>(total_pending) - low_mark)
                                / static_cast<float>(max(1, nvme_cap - low_mark))));
                min_prob = base_p + cong * (0.88f - base_p);
            } else {
                const float base_p = single_tok_excl ? 0.68f : ((n_tok == 1) ? 0.45f : 0.28f);
                const int low_mark = single_tok_excl ? 2 : max(4, link_cap / 4);
                const float cong = fminf(
                    1.0f,
                    fmaxf(0.0f, static_cast<float>(static_cast<int>(total_pending) - low_mark)
                                / static_cast<float>(max(1, link_cap - low_mark))));
                const float hi_p = single_tok_excl ? 0.90f : 0.72f;
                min_prob = base_p + cong * (hi_p - base_p);
            }
        } else {
            min_prob = do_nvme_to_ram
                ? (large_slab ? ((s_rcap * 5 >= static_cast<int64_t>(E) * 3) ? 0.58f : 0.78f) : 0.30f)
                : (ram_far_dma
                    ? (large_slab ? 0.80f : 0.55f)
                    : (has_ram_tier ? (large_slab ? (has_live_surv ? 0.60f : 0.52f) : 0.22f)
                                    : (large_slab ? 0.78f : 0.38f)));
        }
    } else {
        for (int e = tid; e < E; e += 256) s_union[e] = 0.0f;
        __syncthreads();
        // Scale-invariant ReLU z-margin fallback for uncalibrated / direct routing
        const float inv_E = 1.0f / static_cast<float>(E);
        for (int t = 0; t < tok_lim; ++t) {
            const float* row = logits_in + t * E;
            float sum1 = 0.0f;
            float sum2 = 0.0f;
            for (int e = tid; e < E; e += 256) {
                float v = row[e];
                s_tmp[e] = v;
                sum1 += v;
                sum2 += v * v;
            }
            sum1 = warp_sum(sum1);
            sum2 = warp_sum(sum2);
            if (lane == 0) { s_red[warp] = sum1; s_red_idx[warp] = __float_as_int(sum2); }
            __syncthreads();
            if (tid == 0) {
                float gs1 = 0.0f, gs2 = 0.0f;
                for (int w = 0; w < 8; ++w) {
                    gs1 += s_red[w];
                    gs2 += __int_as_float(s_red_idx[w]);
                }
                float mu = gs1 * inv_E;
                float var = fmaxf(gs2 * inv_E - mu * mu, 1e-4f);
                s_red[0] = mu;
                s_red[1] = rsqrtf(var);
            }
            __syncthreads();
            float mu = s_red[0];
            float inv_sd = s_red[1];
            float sw = has_live_surv
                ? s_tok_surv[t]
                : surv[(spec_width > 1) ? (t % min(spec_width, 8)) : 0];
            for (int e = tid; e < E; e += 256) {
                float margin = (s_tmp[e] - mu) * inv_sd - 1.5f;
                if (margin > 0.0f) s_union[e] += sw * margin;
            }
            __syncthreads();
        }
        min_prob = do_nvme_to_ram
            ? (large_slab ? 1.25f : 1.05f)
            : (ram_far_dma
                ? (large_slab ? 1.45f : 1.15f)
                : (has_ram_tier ? (large_slab ? 0.95f : 0.65f) : (large_slab ? 1.55f : 1.35f)));
    }

    const bool is_dev = (s_is_dev != 0);
    uint64_t* comp = s_comp;
    const uint32_t comp_slots_u32 = static_cast<uint32_t>(s_comp_slots);
    const uint64_t step_clock = static_cast<uint64_t>(dir_meta[7]);
    VramEviction eviction{admit_score, history_size, target_layer, E, sweep.visits, step_clock};
    const uint64_t bypass_pin_h = static_cast<uint64_t>(max(1, pin_horizon - 2));
    const int eff_tok = min(n_tok, 8);
    const int dyn_cap = (E >= 512)
        ? (do_nvme_to_ram
            ? (single_tok_excl ? 4 : max(8, eff_tok * 4))
            : (ram_far_dma
                ? min(16, max(8, eff_tok * 2))
                : (has_ram_tier
                    ? (single_tok_excl ? 4 : max(12, eff_tok * 5 + 4))
                    : max(8, eff_tok * 4))))
        : (do_nvme_to_ram
            ? max(4, eff_tok * 2)
            : (ram_far_dma
                ? min(10, max(4, eff_tok + 2))
                : (has_ram_tier ? (large_slab ? max(6, eff_tok * 2 + 4) : max(6, eff_tok * 3 + 3))
                                : max(3, eff_tok * 2 - 2))));
    const int cmd_cost = (do_nvme_to_ram || !has_ram_tier) ? disk_cmds : 1;
    const int headroom = max(0, (link_cap - static_cast<int>(total_pending)) / cmd_cost);
    if (refresh) {
        for (int e = tid; e < E; e += 256) probabilities[e] = s_union[e];
        __syncthreads();
        slabs.remember(target_layer, num_rates, eviction.relative_to(0), s_union,
                       vram_last_use, vram_pin_step, vram_slot_comp, vram_slot_needs_unpack);
        return;
    }
    if (calibrated_router && slabs.begin) {
        min_prob = static_cast<float>(router.minimum());
    } else if (calibrated_router) {
        min_prob = fmaxf(0.12f, static_cast<float>(router.minimum()));
        // A pin through the upcoming demand protects the slot even when issue has no headroom.
        for (int e = tid; e < E; e += 256) {
            probabilities[e] = s_union[e];
            int idx = target_layer * E + e;
            int s = vram_slot[idx];
            if (s < 0 && !inflight_is_bypass[idx]) s = inflight_slot[idx];
            if (s >= 0 && RouterPolicy::protect(s_union[e]) && vram_pin_step[s] < step_clock + 1) {
                vram_pin_step[s] = step_clock + 1;
            }
        }
        __syncthreads();
        if (min_prob > 1.0f || total_pending >= static_cast<uint64_t>(link_cap)) return;
    } else {
        min_prob = fmaxf(limits.probability_floor, min_prob);
    }
    const int cap_m = min(min(min(limits.budget, dyn_cap), (E >= 512) ? 48 : 20), headroom);
    if (cap_m <= 0) return;
    // Keep NVMe lookahead strictly on the longer-horizon DISK_TO_HOST warm path when a RAM tier
    // exists so 1-hop NVMe reads cannot contend with layer l+1's demand batch or bg H2D lane.
    const bool allow_1hop_d2d = false;

    // Parallel filter across 256 threads: retire completed inflight transfers & apply confidence gate
    for (int e = tid; e < E; e += 256) {
        int idx = target_layer * E + e;
        if (slabs.begin) {
            // Selection consumes s_union. Retain resident probabilities for the victim scan.
            s_tmp[e] = s_union[e];
            if (!(s_union[e] >= min_prob) || vram_slot[idx] >= 0 || inflight_slot[idx] >= 0
                || ram_slot[idx] < 0 || ram_inflight_slot[idx] >= 0
                || slabs.copies[idx].reusable(
                    idx, expert_rate_all[idx], dir_meta, step_clock + 1, slabs.generation,
                    vram_owner, vram_slot_comp, vram_slot_needs_unpack, vram_slot_cookie,
                    vram_pin_step, vram_last_use)) {
                s_union[e] = -1.0f;
            }
            continue;
        }
        int32_t r_inf = ram_inflight_slot[idx];
        if (r_inf >= 0 && slot_group_done(
                comp, comp_slots_u32, ram_inflight_comp[idx],
                read_n_cmds(ram_inflight_n_cmds, idx), ram_inflight_cookie[idx], is_dev)) {
            ram_slot[idx] = r_inf;
            ram_owner[r_inf] = e;
            ram_slot_comp[r_inf] = -1;
            if (ram_slot_n_cmds != nullptr) ram_slot_n_cmds[r_inf] = 0;
            ram_inflight_slot[idx] = -1;
            if (ram_inflight_n_cmds != nullptr) ram_inflight_n_cmds[idx] = 0;
        }
        int32_t v_inf = inflight_slot[idx];
        if (v_inf >= 0 && slot_group_done(
                comp, comp_slots_u32, inflight_comp[idx],
                read_n_cmds(inflight_n_cmds, idx), inflight_cookie[idx], is_dev)) {
            if (inflight_is_bypass[idx] == 0) {
                vram_slot[idx] = v_inf;
                vram_owner[v_inf] = e;
                vram_slot_comp[v_inf] = -1;
                if (vram_slot_n_cmds != nullptr) vram_slot_n_cmds[v_inf] = 0;
                inflight_slot[idx] = -1;
                if (inflight_n_cmds != nullptr) inflight_n_cmds[idx] = 0;
            } else {
                // Keep completed bypass prefetch resident for target_layer's zero-wait hit;
                // extend pin horizon if predicted again so the bypass ring will not reclaim it early.
                vram_slot_comp[v_inf] = -1;
                if (vram_slot_n_cmds != nullptr) vram_slot_n_cmds[v_inf] = 0;
                if (s_union[e] >= min_prob) {
                    uint64_t want_pin = step_clock + bypass_pin_h;
                    if (vram_pin_step[v_inf] < want_pin) vram_pin_step[v_inf] = want_pin;
                }
            }
        }
        bool skip = (s_union[e] < min_prob) || (vram_slot[idx] >= 0) || (inflight_slot[idx] >= 0);
        if (!skip) {
            if (!do_nvme_to_ram) {
                if (ram_slot[idx] < 0 && has_ram_tier) {
                    // Allow high-confidence 1-hop fused DISK_TO_DEV prefetch for disk-only misses
                    // not already being warmed into RAM.
                    if (!(allow_1hop_d2d && ram_inflight_slot[idx] < 0 && s_union[e] >= 0.46f)) {
                        skip = true;
                    }
                }
            } else {
                if (ram_slot[idx] >= 0 || ram_inflight_slot[idx] >= 0) skip = true;
            }
        }
        if (skip) s_union[e] = -1.0f;
    }
    if (tid == 0) { s_top_cnt = 0; s_pick_done = 0; }
    __syncthreads();

    // Parallel warp-reduced top-m extraction (~0.1 us/pick)
    for (int pick = 0; pick < cap_m; ++pick) {
        float best_v = -1.0f;
        int best_i = -1;
        for (int e = tid; e < E; e += 256) {
            float v = s_union[e];
            if (v > best_v) { best_v = v; best_i = e; }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_down_sync(0xffffffffu, best_v, off);
            int oi = __shfl_down_sync(0xffffffffu, best_i, off);
            if (router.prefer(ov, oi, best_v, best_i)) { best_v = ov; best_i = oi; }
        }
        if (lane == 0) { s_red[warp] = best_v; s_red_idx[warp] = best_i; }
        __syncthreads();
        if (tid == 0) {
            float gv = -1.0f;
            int gi = -1;
            for (int w = 0; w < 8; ++w) {
                if (router.prefer(s_red[w], s_red_idx[w], gv, gi)) { gv = s_red[w]; gi = s_red_idx[w]; }
            }
            if (gi >= 0) {
                s_top_ids[s_top_cnt] = gi;
                s_top_prob[s_top_cnt] = gv;
                s_top_cnt += 1;
                s_union[gi] = -1.0f;
                s_pick_done = 0;
            } else {
                s_pick_done = 1;
            }
        }
        __syncthreads();
        if (s_pick_done) break;
    }

    const int top_cnt = s_top_cnt;
    if (top_cnt <= 0) return;

    const int64_t slab_bytes = dir_meta[2];
    const uint64_t epoch = static_cast<uint64_t>(dir_meta[10]);

    __shared__ uint64_t s_tail;
    __shared__ uint64_t s_cached_head;
    __shared__ uint64_t s_start_tail;
    __shared__ int32_t s_stop;
    if (tid == 0) {
        s_start_tail = hdr->cmd_tail;
        s_tail = s_start_tail;
        s_cached_head = ld_acquire_sys_u64(&hdr->cmd_head);
        s_stop = 0;
    }
    __syncthreads();

    const uint64_t ring_cap = s_ring_cap;

    if (slabs.begin) {
        const int e = s_top_ids[0];
        const int idx = target_layer * E + e;
        const int rate = expert_rate_all[idx];
        const int rs = ram_slot[idx];
        if (rate < 0 || rate >= num_rates || ram_owner[rs] != e || ram_slot_comp[rs] >= 0) return;

        // The concurrent wait can retire only slots pinned by this demand.
        // Test the pin before reading any fields that retirement can change.
        const auto history = eviction.relative_to(0);
        const float heat = history.faded(idx);
        // Saved eviction candidates refer to this layer's startup share.
        // A forecast may replace one of them but must not move that share.
        const auto* group = slabs.saved ? slabs.saved + target_layer * RateSlabs::max_rates + rate : nullptr;
        const int first = group ? group->first : slabs.begin[rate];
        const int end = group ? group->end : slabs.begin[rate + 1];
        for (int i = first + tid; i < end; i += 256) {
            const int s = slabs.slot_id[i];
            slabs.keys[i] = UINT64_MAX;
            if (vram_pin_step[s] >= step_clock || vram_slot_comp[s] >= 0 || vram_slot_needs_unpack[s]) continue;
            const int old = slabs.owner_base[s];
            if (old >= 0 && (vram_slot[old] != s || vram_owner[s] != old % E || inflight_slot[old] >= 0
                             || ram_slot[old] < 0 || expert_rate_all[old] != rate
                             || !router.can_replace(history.faded(old), heat))) continue;
            const unsigned local = unsigned(old - target_layer * E);
            const float probability = local < unsigned(E) ? s_tmp[local] : 0.0f;
            slabs.keys[i] = limits.slab_key(history.score(old, vram_last_use[s]), i, probability);
        }
        __syncthreads();
        slabs.select_range(rate, 1, first, end);
        if (tid) return;
        const auto victim = slabs.selected[rate * RateSlabs::batch];
        const int s = victim.slot;
        if (s < 0) return;
        uint32_t cs;
        uint64_t cookie;
        uint8_t count;
        if (!submit_expert_host_to_dev(
                hdr, ring_cap, comp, comp_slots_u32, is_dev, comp_slot_expected,
                s_tail, s_cached_head, dir_meta, atom_cfg, idx, rs, s, slab_bytes, PRIO_PREFETCH, epoch, false,
                ram_slot_format, vram_slot_needs_unpack, cs, cookie, count,
                vram_slot_byte_off, ram_slot_byte_off, expert_rate_all, rate_bytes)) return;

        if (victim.owner >= 0) {
            vram_slot[victim.owner] = -1;
            history.record_prefetch(victim.owner);
        }
        slabs.pending(target_layer) = slabs.owner_base[s] = idx;
        slabs.generation[s] = cookie;
        vram_owner[s] = e;
        vram_last_use[s] = 1;
        vram_pin_step[s] = step_clock + 1;
        inflight_slot[idx] = s;
        inflight_is_bypass[idx] = 0;
        inflight_comp[idx] = vram_slot_comp[s] = ram_slot_comp[rs] = cs;
        inflight_cookie[idx] = vram_slot_cookie[s] = ram_slot_cookie[rs] = cookie;
        if (inflight_n_cmds) inflight_n_cmds[idx] = count;
        if (vram_slot_n_cmds) vram_slot_n_cmds[s] = count;
        if (ram_slot_n_cmds) ram_slot_n_cmds[rs] = count;
        commit_ring_tail(hdr, ring_cap, s_tail);
        return;
    }

    const bool excl_d2h_mode = exclusive_ram && (bypass_cap >= 64)
        && (is_varrate_pool ? (s_vcap >= 4) : (s_vcap >= 8));
    const int L_meta_ex = sweep.layers;
    const bool var_rate_ex = (num_rates > 1 && expert_rate_all != nullptr && rate_bytes != nullptr
                              && vram_slot_byte_off != nullptr && ram_slot_byte_off != nullptr);
    const float promo_thr = (use_calibrated != 0) ? 0.48f : 1.40f;

    if (use_bypass_prefetch) {
        // Exclusive 2-level bypass + direct persistent-VRAM promotion via clean-ring DEV_TO_HOST
        // demotion, plus fused 1-hop DISK_TO_DEV (populating both Host RAM and bypass VRAM).
        const int vcap_i = static_cast<int>(min(s_vcap, static_cast<int64_t>(SMEM_CAP)));
        const int rcap_i = static_cast<int>(min(s_rcap, static_cast<int64_t>(SMEM_CAP)));

        if (excl_d2h_mode) {
            for (int i = tid; i < vcap_i; i += 256) {
                int32_t s = static_cast<int32_t>(s_vbase + i);
                uint64_t sc = UINT64_MAX;
                if (vram_pin_step[s] < step_clock) {
                    int32_t cs = vram_slot_comp[s];
                    bool busy = false;
                    if (cs >= 0) {
                        if (!slot_group_done(
                                comp, comp_slots_u32, cs,
                                read_n_cmds(vram_slot_n_cmds, s), vram_slot_cookie[s], is_dev)) {
                            busy = true;
                        } else {
                            vram_slot_comp[s] = -1;
                            if (vram_slot_n_cmds != nullptr) vram_slot_n_cmds[s] = 0;
                        }
                    }
                    if (!busy) {
                        int32_t own = vram_owner[s];
                        sc = eviction.score(own, vram_last_use[s]);
                    }
                }
                s_slot_scores[i] = sc;
            }
            for (int i = tid; i < rcap_i; i += 256) {
                int32_t s = static_cast<int32_t>(s_rbase + i);
                uint64_t sc = UINT64_MAX;
                int32_t cs = ram_slot_comp[s];
                bool busy = false;
                if (cs >= 0) {
                    if (!slot_group_done(
                            comp, comp_slots_u32, cs,
                            read_n_cmds(ram_slot_n_cmds, s), ram_slot_cookie[s], is_dev)) {
                        busy = true;
                    } else {
                        ram_slot_comp[s] = -1;
                        if (ram_slot_n_cmds != nullptr) ram_slot_n_cmds[s] = 0;
                    }
                }
                if (!busy) {
                    int32_t own = ram_owner[s];
                    if (own < 0) {
                        sc = 0ULL;
                    } else {
                        uint64_t lu = ram_last_use[s] > 1 ? ram_last_use[s] : uint64_t{1};
                        sc = (vram_slot[target_layer * E + own] >= 0) ? lu : ((1ULL << 62) | lu);
                    }
                }
                s_rslot_scores[i] = sc;
            }
            __syncthreads();
            // Protect RAM slots belonging to any candidate in this prefetch batch so an earlier
            // demotion or 1-hop fill never overwrites a RAM slot needed by a later pick.
            if (tid < top_cnt) {
                int32_t rs_p = ram_slot[target_layer * E + s_top_ids[tid]];
                if (rs_p >= s_rbase && rs_p < s_rbase + rcap_i) {
                    s_rslot_scores[rs_p - s_rbase] = UINT64_MAX;
                }
            }
            __syncthreads();
        }

        for (int p = 0; p < top_cnt; ++p) {
            if (s_stop) break;
            const int best_e = s_top_ids[p];
            const int idx = target_layer * E + best_e;
            const int32_t rslot_p = ram_slot[idx];
            const RateBucketSlice rbs = load_rate_bucket_slice(
                dir_meta, L_meta_ex, num_rates, target_layer, idx, var_rate_ex, expert_rate_all,
                s_vbase, vcap_i, s_rbase, rcap_i, SMEM_CAP);
            const int64_t vr_base = rbs.vr_base;
            const int vr_cap = rbs.vr_cap;
            const int vr_off = rbs.vr_off;
            const int64_t rr_base = rbs.rr_base;
            const int rr_cap = rbs.rr_cap;
            const int rr_off = rbs.rr_off;
            const bool bucket_excl_d2h = excl_d2h_mode && (!var_rate_ex || (vr_cap >= 4 && rr_cap >= 2));
            const bool want_promo = bucket_excl_d2h && (rslot_p >= 0) && (s_top_prob[p] >= promo_thr);
            int32_t free_vi = -1, vic_vi = -1, cold_ri = -1;
            uint64_t free_vv = UINT64_MAX, vic_vv = UINT64_MAX, cold_rv = UINT64_MAX;
            if (bucket_excl_d2h) {
                if (want_promo) {
                    smem_pick_min_u64(s_slot_scores + vr_off, vr_cap, tid, s_red_u64, s_red_u64_i, free_vi, free_vv);
                    if (free_vi >= 0 && free_vv == 0ULL) {
                        smem_pick_min_ge1_u64(s_slot_scores + vr_off, vr_cap, tid, s_red_u64, s_red_u64_i, vic_vi, vic_vv);
                    }
                }
                if ((want_promo && free_vi >= 0 && free_vv == 0ULL) || rslot_p < 0) {
                    smem_pick_min_u64(s_rslot_scores + rr_off, rr_cap, tid, s_red_u64, s_red_u64_i, cold_ri, cold_rv);
                }
            }

            if (tid == 0) {
                const uint64_t need_direct = ((rslot_p >= 0) ? uint64_t{1} : static_cast<uint64_t>(disk_cmds)) + 1ULL;
                const bool ram_slot_ok = (cold_ri >= 0) && (!varrate_full_fit || cold_rv == 0ULL);
                const bool do_direct = want_promo && (free_vi >= 0) && (free_vv == 0ULL)
                    && (vic_vi >= 0) && ram_slot_ok && (vram_owner[vr_base + vic_vi] >= 0)
                    && ring_ensure_space(hdr, ring_cap, s_tail, s_cached_head, need_direct, false)
                    && comp_group_ready(comp, comp_slots_u32, is_dev, dir_meta, comp_slot_expected, static_cast<uint32_t>(need_direct), PRIO_PREFETCH);
                if (do_direct) {
                    int32_t dst = static_cast<int32_t>(vr_base + free_vi);
                    uint32_t cslot = 0;
                    uint64_t cookie = 0;
                    uint8_t n_cmds = 1;
                    bool staged = false;
                    if (rslot_p >= 0) {
                        staged = submit_expert_host_to_dev(
                            hdr, ring_cap, comp, comp_slots_u32, is_dev, comp_slot_expected,
                            s_tail, s_cached_head, dir_meta, atom_cfg,
                            idx, rslot_p, dst, slab_bytes, PRIO_PREFETCH, epoch, false,
                            ram_slot_format, vram_slot_needs_unpack, cslot, cookie, n_cmds,
                            vram_slot_byte_off, ram_slot_byte_off, expert_rate_all, rate_bytes);
                    } else {
                        staged = submit_expert_disk_to_dev(
                            hdr, ring_cap, comp, comp_slots_u32, is_dev, comp_slot_expected,
                            s_tail, s_cached_head, dir_meta, atom_cfg,
                            idx, dst, -1, slab_bytes, PRIO_PREFETCH, epoch, false,
                            vram_slot_needs_unpack, ram_slot_format, cslot, cookie, n_cmds,
                            vram_slot_byte_off, ram_slot_byte_off, expert_rate_all, rate_bytes);
                    }
                    if (!staged) {
                        s_stop = 1;
                    } else {
                        s_slot_scores[vr_off + free_vi] = UINT64_MAX;
                        if (rslot_p >= 0) {
                            ram_slot[idx] = -1;
                            ram_owner[rslot_p] = -1;
                            ram_last_use[rslot_p] = 0;
                            ram_slot_comp[rslot_p] = static_cast<int32_t>(cslot);
                            ram_slot_cookie[rslot_p] = cookie;
                            if (ram_slot_n_cmds != nullptr) ram_slot_n_cmds[rslot_p] = n_cmds;
                        }

                        admit_score[idx] = ADMIT_THRESHOLD;
                        vram_owner[dst] = best_e;
                        vram_pin_step[dst] = step_clock + static_cast<uint64_t>(pin_horizon > 0 ? pin_horizon : 5);
                        vram_last_use[dst] = step_clock;
                        vram_slot_comp[dst] = static_cast<int32_t>(cslot);
                        vram_slot_cookie[dst] = cookie;
                        if (vram_slot_n_cmds != nullptr) vram_slot_n_cmds[dst] = n_cmds;
                        inflight_slot[idx] = dst;
                        inflight_is_bypass[idx] = 0;
                        inflight_comp[idx] = static_cast<int32_t>(cslot);
                        inflight_cookie[idx] = cookie;
                        if (inflight_n_cmds != nullptr) inflight_n_cmds[idx] = n_cmds;

                        if (vic_vi >= 0 && cold_ri >= 0) {
                            int32_t vic_vram = static_cast<int32_t>(vr_base + vic_vi);
                            int32_t dst_ram = static_cast<int32_t>(rr_base + cold_ri);
                            int32_t old_e = vram_owner[vic_vram];
                            if (old_e >= 0) {
                                int old_idx = target_layer * E + old_e;
                                uint32_t d2h_cslot = 0;
                                uint64_t d2h_cookie = 0;
                                uint8_t d2h_n_cmds = 1;
                                if (submit_expert_dev_to_host(
                                        hdr, ring_cap, comp, comp_slots_u32, is_dev, comp_slot_expected,
                                        s_tail, s_cached_head, dir_meta, atom_cfg,
                                        old_idx, vic_vram, dst_ram, slab_bytes, PRIO_WARM, epoch, false,
                                        vram_slot_needs_unpack, ram_slot_format, d2h_cslot, d2h_cookie, d2h_n_cmds,
                                        vram_slot_byte_off, ram_slot_byte_off, expert_rate_all, rate_bytes)) {
                                    s_slot_scores[vr_off + vic_vi] = UINT64_MAX;
                                    s_rslot_scores[rr_off + cold_ri] = UINT64_MAX;
                                    if (vram_slot[old_idx] == vic_vram) vram_slot[old_idx] = -1;
                                    if (inflight_slot[old_idx] == vic_vram) {
                                        inflight_slot[old_idx] = -1;
                                        inflight_is_bypass[old_idx] = 0;
                                        if (inflight_n_cmds != nullptr) inflight_n_cmds[old_idx] = 0;
                                    }
                                    eviction.record_prefetch(old_e);
                                    admit_score[old_idx] = 0;
                                    vram_owner[vic_vram] = -1;
                                    vram_last_use[vic_vram] = 0;
                                    vram_slot_comp[vic_vram] = static_cast<int32_t>(d2h_cslot);
                                    vram_slot_cookie[vic_vram] = d2h_cookie;
                                    if (vram_slot_n_cmds != nullptr) vram_slot_n_cmds[vic_vram] = d2h_n_cmds;

                                    int32_t old_re = ram_owner[dst_ram];
                                    if (old_re >= 0) {
                                        int old_ridx = target_layer * E + old_re;
                                        if (ram_slot[old_ridx] == dst_ram) ram_slot[old_ridx] = -1;
                                        if (ram_inflight_slot[old_ridx] == dst_ram) {
                                            ram_inflight_slot[old_ridx] = -1;
                                            if (ram_inflight_n_cmds != nullptr) ram_inflight_n_cmds[old_ridx] = 0;
                                        }
                                    }
                                    ram_owner[dst_ram] = old_e;
                                    ram_last_use[dst_ram] = step_clock;
                                    ram_slot_comp[dst_ram] = static_cast<int32_t>(d2h_cslot);
                                    ram_slot_cookie[dst_ram] = d2h_cookie;
                                    if (ram_slot_n_cmds != nullptr) ram_slot_n_cmds[dst_ram] = d2h_n_cmds;
                                    ram_inflight_slot[old_idx] = dst_ram;
                                    ram_inflight_comp[old_idx] = static_cast<int32_t>(d2h_cslot);
                                    ram_inflight_cookie[old_idx] = d2h_cookie;
                                    if (ram_inflight_n_cmds != nullptr) ram_inflight_n_cmds[old_idx] = d2h_n_cmds;
                                } else {
                                    s_stop = 1;
                                }
                            }
                        }
                    }
                } else {
                    int32_t dst = -1;
                    for (int64_t try_i = 0; try_i < bypass_cap; ++try_i) {
                        int32_t cand = static_cast<int32_t>(bypass_base + (dir_meta[8]++ % bypass_cap));
                        if (vram_pin_step[cand] >= step_clock) continue;
                        int32_t cs = vram_slot_comp[cand];
                        if (cs >= 0) {
                            if (!slot_group_done(
                                    comp, comp_slots_u32, cs,
                                    read_n_cmds(vram_slot_n_cmds, cand), vram_slot_cookie[cand], is_dev)) {
                                continue;
                            }
                            vram_slot_comp[cand] = -1;
                            if (vram_slot_n_cmds != nullptr) vram_slot_n_cmds[cand] = 0;
                        }
                        dst = cand;
                        break;
                    }
                    if (dst < 0) {
                        s_stop = 1;
                    } else {
                        uint32_t cslot = 0;
                        uint64_t cookie = 0;
                        uint8_t n_cmds = 1;
                        int32_t new_rslot = -1;
                        bool staged = false;
                        if (rslot_p >= 0) {
                            staged = submit_expert_host_to_dev(
                                hdr, ring_cap, comp, comp_slots_u32, is_dev, comp_slot_expected,
                                s_tail, s_cached_head, dir_meta, atom_cfg,
                                idx, rslot_p, dst, slab_bytes, PRIO_PREFETCH, epoch, false,
                                ram_slot_format, vram_slot_needs_unpack, cslot, cookie, n_cmds,
                                vram_slot_byte_off, ram_slot_byte_off, expert_rate_all, rate_bytes);
                        } else {
                            if (bucket_excl_d2h && !varrate_full_fit && cold_ri >= 0) {
                                new_rslot = static_cast<int32_t>(rr_base + cold_ri);
                            }
                            staged = submit_expert_disk_to_dev(
                                hdr, ring_cap, comp, comp_slots_u32, is_dev, comp_slot_expected,
                                s_tail, s_cached_head, dir_meta, atom_cfg,
                                idx, dst, new_rslot, slab_bytes, PRIO_PREFETCH, epoch, false,
                                vram_slot_needs_unpack, ram_slot_format, cslot, cookie, n_cmds,
                                vram_slot_byte_off, ram_slot_byte_off, expert_rate_all, rate_bytes);
                        }
                        if (!staged) {
                            s_stop = 1;
                        } else {
                            int32_t old_idx = vram_owner[dst];
                            if (old_idx >= 0) {
                                if (inflight_slot[old_idx] == dst && inflight_is_bypass[old_idx] == 1) {
                                    inflight_slot[old_idx] = -1;
                                    inflight_is_bypass[old_idx] = 0;
                                    if (inflight_n_cmds != nullptr) inflight_n_cmds[old_idx] = 0;
                                }
                            }
                            if (rslot_p >= 0) {
                                ram_last_use[rslot_p] = step_clock + 3;
                                ram_slot_comp[rslot_p] = static_cast<int32_t>(cslot);
                                ram_slot_cookie[rslot_p] = cookie;
                                if (ram_slot_n_cmds != nullptr) ram_slot_n_cmds[rslot_p] = n_cmds;
                            } else if (new_rslot >= 0) {
                                s_rslot_scores[rr_off + cold_ri] = UINT64_MAX;
                                int32_t old_re = ram_owner[new_rslot];
                                if (old_re >= 0) {
                                    int old_ridx = target_layer * E + old_re;
                                    if (ram_slot[old_ridx] == new_rslot) ram_slot[old_ridx] = -1;
                                    if (ram_inflight_slot[old_ridx] == new_rslot) {
                                        ram_inflight_slot[old_ridx] = -1;
                                        if (ram_inflight_n_cmds != nullptr) ram_inflight_n_cmds[old_ridx] = 0;
                                    }
                                }
                                ram_owner[new_rslot] = best_e;
                                ram_last_use[new_rslot] = step_clock + 5;
                                ram_slot_comp[new_rslot] = static_cast<int32_t>(cslot);
                                ram_slot_cookie[new_rslot] = cookie;
                                if (ram_slot_n_cmds != nullptr) ram_slot_n_cmds[new_rslot] = n_cmds;
                                ram_inflight_slot[idx] = new_rslot;
                                ram_inflight_comp[idx] = static_cast<int32_t>(cslot);
                                ram_inflight_cookie[idx] = cookie;
                                if (ram_inflight_n_cmds != nullptr) ram_inflight_n_cmds[idx] = n_cmds;
                            }
                            vram_owner[dst] = idx;
                            vram_pin_step[dst] = step_clock + bypass_pin_h;
                            vram_last_use[dst] = 0;
                            vram_slot_comp[dst] = static_cast<int32_t>(cslot);
                            vram_slot_cookie[dst] = cookie;
                            if (vram_slot_n_cmds != nullptr) vram_slot_n_cmds[dst] = n_cmds;
                            inflight_slot[idx] = dst;
                            inflight_is_bypass[idx] = 1;
                            inflight_comp[idx] = static_cast<int32_t>(cslot);
                            inflight_cookie[idx] = cookie;
                            if (inflight_n_cmds != nullptr) inflight_n_cmds[idx] = n_cmds;
                        }
                    }
                }
            }
            __syncthreads();
        }
        if (tid == 0 && s_tail > s_start_tail) {
            commit_ring_tail(hdr, ring_cap, s_tail);
        }
        return;
    }

    // Exclusive 2Q NVMe lookahead: warm cold experts into Host RAM (`DISK_TO_HOST`) so the
    // probation tier absorbs first-touch noise without polluting persistent VRAM or issuing
    // DEV_TO_HOST evictions; the higher-precision k_dma=1 horizon promotes hits into VRAM.
    if (do_nvme_to_ram && excl_d2h_mode) {
        const int rcap_i = static_cast<int>(min(s_rcap, static_cast<int64_t>(SMEM_CAP)));
        for (int i = tid; i < rcap_i; i += 256) {
            int32_t s = static_cast<int32_t>(s_rbase + i);
            uint64_t sc = UINT64_MAX;
            int32_t cs = ram_slot_comp[s];
            bool busy = false;
            if (cs >= 0) {
                if (!slot_group_done(
                        comp, comp_slots_u32, cs,
                        read_n_cmds(ram_slot_n_cmds, s), ram_slot_cookie[s], is_dev)) {
                    busy = true;
                } else {
                    ram_slot_comp[s] = -1;
                    if (ram_slot_n_cmds != nullptr) ram_slot_n_cmds[s] = 0;
                }
            }
            if (!busy) {
                int32_t own = ram_owner[s];
                if (own < 0) {
                    sc = 0ULL;
                } else {
                    uint64_t lu = ram_last_use[s] > 1 ? ram_last_use[s] : uint64_t{1};
                    sc = (vram_slot[target_layer * E + own] >= 0) ? lu : ((1ULL << 62) | lu);
                }
            }
            s_rslot_scores[i] = sc;
        }
        __syncthreads();

        for (int p = 0; p < top_cnt; ++p) {
            if (s_stop) break;
            const int best_e = s_top_ids[p];
            const int idx = target_layer * E + best_e;
            const RateBucketSlice rbs = load_rate_bucket_slice(
                dir_meta, L_meta_ex, num_rates, target_layer, idx, var_rate_ex, expert_rate_all,
                s_vbase, 0, s_rbase, rcap_i, SMEM_CAP);
            const int64_t rr_base = rbs.rr_base;
            const int rr_cap = rbs.rr_cap;
            const int rr_off = rbs.rr_off;
            if (rr_cap <= 0) continue;
            int32_t cold_ri = -1;
            uint64_t cold_rv = UINT64_MAX;
            smem_pick_min_u64(s_rslot_scores + rr_off, rr_cap, tid, s_red_u64, s_red_u64_i, cold_ri, cold_rv);
            if (cold_ri < 0) {
                if (var_rate_ex) continue;
                break;
            }

            if (tid == 0) {
                int32_t dst_ram = static_cast<int32_t>(rr_base + cold_ri);
                uint32_t cslot = 0;
                uint64_t cookie = 0;
                uint8_t n_cmds = 1;
                if (!submit_expert_disk_to_host(
                        hdr, ring_cap, comp, comp_slots_u32, is_dev, comp_slot_expected,
                        s_tail, s_cached_head, dir_meta, atom_cfg,
                        idx, dst_ram, slab_bytes, PRIO_WARM, epoch, false,
                        ram_slot_format, cslot, cookie, n_cmds,
                        ram_slot_byte_off, expert_rate_all, rate_bytes)) {
                    s_stop = 1;
                } else {
                    s_rslot_scores[rr_off + cold_ri] = UINT64_MAX;
                    int32_t old_re = ram_owner[dst_ram];
                    if (old_re >= 0) {
                        int old_ridx = target_layer * E + old_re;
                        if (ram_slot[old_ridx] == dst_ram) ram_slot[old_ridx] = -1;
                        if (ram_inflight_slot[old_ridx] == dst_ram) {
                            ram_inflight_slot[old_ridx] = -1;
                            if (ram_inflight_n_cmds != nullptr) ram_inflight_n_cmds[old_ridx] = 0;
                        }
                    }
                    ram_owner[dst_ram] = best_e;
                    ram_last_use[dst_ram] = step_clock + 7;
                    ram_slot_comp[dst_ram] = static_cast<int32_t>(cslot);
                    ram_slot_cookie[dst_ram] = cookie;
                    if (ram_slot_n_cmds != nullptr) ram_slot_n_cmds[dst_ram] = n_cmds;
                    ram_inflight_slot[idx] = dst_ram;
                    ram_inflight_comp[idx] = static_cast<int32_t>(cslot);
                    ram_inflight_cookie[idx] = cookie;
                    if (ram_inflight_n_cmds != nullptr) ram_inflight_n_cmds[idx] = n_cmds;
                }
            }
            __syncthreads();
        }
        if (tid == 0 && s_tail > s_start_tail) {
            commit_ring_tail(hdr, ring_cap, s_tail);
        }
        return;
    }

    // Parallel 256-thread snapshot of target layer's VRAM or RAM slot eviction scores (~0.5 us!)
    const int cap = static_cast<int>(min(do_nvme_to_ram ? s_rcap : s_vcap, static_cast<int64_t>(SMEM_CAP)));
    const int64_t base = do_nvme_to_ram ? s_rbase : s_vbase;

    if (!do_nvme_to_ram) {
        for (int i = tid; i < cap; i += 256) {
            int32_t s = static_cast<int32_t>(base + i);
            uint64_t sc = UINT64_MAX;
            if (vram_pin_step[s] < step_clock) {
                int32_t cs = vram_slot_comp[s];
                bool busy = false;
                if (cs >= 0) {
                    if (!slot_group_done(
                            comp, comp_slots_u32, cs,
                            read_n_cmds(vram_slot_n_cmds, s), vram_slot_cookie[s], is_dev)) {
                        busy = true;
                    } else {
                        vram_slot_comp[s] = -1;
                        if (vram_slot_n_cmds != nullptr) vram_slot_n_cmds[s] = 0;
                    }
                }
                if (!busy) {
                    int32_t own = vram_owner[s];
                    // Cache-preservation invariant: speculative prefetch in the non-D2H path must
                    // never evict a VRAM-only hot expert straight to NVMe (or consume a clean-ring
                    // slot without paired DEV_TO_HOST demotion) when a disjoint RAM tier exists.
                    if (varrate_disjoint) {
                        sc = UINT64_MAX;
                    } else {
                        sc = eviction.score(own, vram_last_use[s]);
                    }
                }
            }
            s_slot_scores[i] = sc;
        }
    } else {
        for (int i = tid; i < cap; i += 256) {
            int32_t s = static_cast<int32_t>(base + i);
            uint64_t sc = UINT64_MAX;
            int32_t cs = ram_slot_comp[s];
            bool busy = false;
            if (cs >= 0) {
                if (!slot_group_done(
                        comp, comp_slots_u32, cs,
                        read_n_cmds(ram_slot_n_cmds, s), ram_slot_cookie[s], is_dev)) {
                    busy = true;
                } else {
                    ram_slot_comp[s] = -1;
                    if (ram_slot_n_cmds != nullptr) ram_slot_n_cmds[s] = 0;
                }
            }
            if (!busy) {
                int32_t own = ram_owner[s];
                if (own < 0) {
                    sc = 0ULL;
                } else {
                    uint64_t lu = ram_last_use[s] > 1 ? ram_last_use[s] : uint64_t{1};
                    sc = (!exclusive_ram)
                        ? lu
                        : ((vram_slot[target_layer * E + own] >= 0) ? lu : ((1ULL << 62) | lu));
                }
            }
            s_slot_scores[i] = sc;
        }
    }
    __syncthreads();

    const int L_meta = sweep.layers;
    const bool var_rate = (num_rates > 1 && expert_rate_all != nullptr && rate_bytes != nullptr
                           && (do_nvme_to_ram ? (ram_slot_byte_off != nullptr) : (vram_slot_byte_off != nullptr)));
    // Parallel SMEM argmin + horizon-pinned staging + single batched ring commit (~3 us total!)
    for (int p = 0; p < top_cnt; ++p) {
        if (s_stop) break;
        const int best_e = s_top_ids[p];
        const int idx = target_layer * E + best_e;
        int sub_off = 0;
        int sub_len = cap;
        if (var_rate) {
            const int erate = expert_rate_all[idx];
            const int64_t sub_base = do_nvme_to_ram
                ? m_r_ram_base(dir_meta, L_meta, num_rates, target_layer, erate)
                : m_r_vram_base(dir_meta, L_meta, num_rates, target_layer, erate);
            const int64_t sub_cap = do_nvme_to_ram
                ? m_r_ram_cap(dir_meta, L_meta, num_rates, target_layer, erate)
                : m_r_vram_cap(dir_meta, L_meta, num_rates, target_layer, erate);
            sub_off = static_cast<int>(sub_base - base);
            sub_len = min(static_cast<int>(sub_cap), max(0, cap - sub_off));
            if (sub_len <= 0) continue;
        }

        int32_t sub_chosen_i = -1;
        uint64_t chosen_v = UINT64_MAX;
        smem_pick_min_u64(s_slot_scores + sub_off, sub_len, tid, s_red_u64, s_red_u64_i, sub_chosen_i, chosen_v);
        if (sub_chosen_i < 0) {
            if (var_rate) continue;
            break;
        }
        const int32_t chosen_i = sub_off + sub_chosen_i;

        if (tid == 0) {
            s_slot_scores[chosen_i] = UINT64_MAX;
            int32_t dst = static_cast<int32_t>(base + chosen_i);
            uint32_t cslot = 0;
            uint64_t cookie = 0;
            uint8_t n_cmds = 1;

            if (!do_nvme_to_ram) {
                int32_t rslot = ram_slot[idx];
                bool staged = false;
                if (rslot >= 0) {
                    staged = submit_expert_host_to_dev(
                        hdr, ring_cap, comp, comp_slots_u32, is_dev, comp_slot_expected,
                        s_tail, s_cached_head, dir_meta, atom_cfg,
                        idx, rslot, dst, slab_bytes, PRIO_PREFETCH, epoch, false,
                        ram_slot_format, vram_slot_needs_unpack, cslot, cookie, n_cmds,
                        vram_slot_byte_off, ram_slot_byte_off, expert_rate_all, rate_bytes);
                } else {
                    staged = submit_expert_disk_to_dev(
                        hdr, ring_cap, comp, comp_slots_u32, is_dev, comp_slot_expected,
                        s_tail, s_cached_head, dir_meta, atom_cfg,
                        idx, dst, -1, slab_bytes, PRIO_PREFETCH, epoch, false,
                        vram_slot_needs_unpack, ram_slot_format, cslot, cookie, n_cmds,
                        vram_slot_byte_off, ram_slot_byte_off, expert_rate_all, rate_bytes);
                }
                if (!staged) {
                    s_stop = 1;
                } else {
                    const int old_e = VramCandidate{dst, target_layer * E}.replace(
                        idx, vram_owner, vram_slot, inflight_slot, inflight_is_bypass, inflight_n_cmds);
                    if (old_e >= 0) {
                        eviction.record_prefetch(old_e);
                        admit_score[target_layer * E + old_e] = exclusive_ram ? 0 : ADMIT_THRESHOLD;
                    }
                    if (rslot >= 0) {
                        ram_last_use[rslot] = step_clock + 3;
                        ram_slot_comp[rslot] = static_cast<int32_t>(cslot);
                        ram_slot_cookie[rslot] = cookie;
                        if (ram_slot_n_cmds != nullptr) ram_slot_n_cmds[rslot] = n_cmds;
                    }
                    // Horizon-pinned cold-LRU: protected across the prefetch horizon (step_clock + 5)
                    // so later picks/layers NEVER cannibalize this prefetch before target_layer runs
                    // (supporting k_dma up to 3), while false positives expire immediately after (last_use = 1).
                    admit_score[idx] = ADMIT_THRESHOLD;
                    vram_pin_step[dst] = step_clock + static_cast<uint64_t>(pin_horizon > 0 ? pin_horizon : 5);
                    vram_last_use[dst] = 1;
                    vram_slot_comp[dst] = static_cast<int32_t>(cslot);
                    vram_slot_cookie[dst] = cookie;
                    if (vram_slot_n_cmds != nullptr) vram_slot_n_cmds[dst] = n_cmds;
                    inflight_slot[idx] = dst;
                    inflight_is_bypass[idx] = 0;
                    inflight_comp[idx] = static_cast<int32_t>(cslot);
                    inflight_cookie[idx] = cookie;
                    if (inflight_n_cmds != nullptr) inflight_n_cmds[idx] = n_cmds;
                }
            } else {
                if (!submit_expert_disk_to_host(
                        hdr, ring_cap, comp, comp_slots_u32, is_dev, comp_slot_expected,
                        s_tail, s_cached_head, dir_meta, atom_cfg,
                        idx, dst, slab_bytes, PRIO_WARM, epoch, false,
                        ram_slot_format, cslot, cookie, n_cmds,
                        ram_slot_byte_off, expert_rate_all, rate_bytes)) {
                    s_stop = 1;
                } else {
                    int32_t old_e = ram_owner[dst];
                    if (old_e >= 0) {
                        int old_idx = target_layer * E + old_e;
                        if (ram_slot[old_idx] == dst) ram_slot[old_idx] = -1;
                        if (ram_inflight_slot[old_idx] == dst) {
                            ram_inflight_slot[old_idx] = -1;
                            if (ram_inflight_n_cmds != nullptr) ram_inflight_n_cmds[old_idx] = 0;
                        }
                    }
                    ram_owner[dst] = best_e;
                    ram_last_use[dst] = step_clock + 7;
                    ram_slot_comp[dst] = static_cast<int32_t>(cslot);
                    ram_slot_cookie[dst] = cookie;
                    if (ram_slot_n_cmds != nullptr) ram_slot_n_cmds[dst] = n_cmds;
                    ram_inflight_slot[idx] = dst;
                    ram_inflight_comp[idx] = static_cast<int32_t>(cslot);
                    ram_inflight_cookie[idx] = cookie;
                    if (ram_inflight_n_cmds != nullptr) ram_inflight_n_cmds[idx] = n_cmds;
                }
            }
        }
        __syncthreads();
    }

    if (tid == 0 && s_tail > s_start_tail) {
        commit_ring_tail(hdr, ring_cap, s_tail);
    }
}

// ==================== Kernel 5: Early-Layer Embed-Reshaper (Layers 0..3 Draft-Window Warmup) ====================

__global__ void embed_reshaper_feat_kernel(
    const uint8_t* control_raw,
    const int64_t* dir_meta,
    const __nv_bfloat16* __restrict__ emb_in,     // [T, H]
    const int32_t* __restrict__ num_valid_ptr,
    const __nv_bfloat16* __restrict__ fc1_w,      // [R, H]
    const __nv_bfloat16* __restrict__ fc1_b,      // [R]
    __nv_bfloat16* __restrict__ feat_out,         // [T, R]
    int T_cap, int H, int R,
    const __nv_bfloat16* __restrict__ ctx_in = nullptr,     // [T, H] or nullptr
    const __nv_bfloat16* __restrict__ fc1_ctx_w = nullptr   // [R, H] or nullptr
) {
    if (dir_meta[0] == 0 || dir_meta[12] != 0) return;

    const int n_tok = (num_valid_ptr != nullptr) ? min(T_cap, max(0, *num_valid_ptr)) : T_cap;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r = blockIdx.x * 8 + warp;
    if (r >= R) return;

    const __nv_bfloat16* wr = fc1_w + static_cast<size_t>(r) * H;
    const __nv_bfloat16* wcr = (ctx_in != nullptr && fc1_ctx_w != nullptr)
        ? (fc1_ctx_w + static_cast<size_t>(r) * H)
        : nullptr;
    const float br = __bfloat162float(fc1_b[r]);
    for (int t = 0; t < n_tok; ++t) {
        float acc = dot_bf16_uint4(emb_in + static_cast<size_t>(t) * H, wr, H, lane, 32);
        if (wcr != nullptr) {
            acc += dot_bf16_uint4(ctx_in + static_cast<size_t>(t) * H, wcr, H, lane, 32);
        }
        acc = warp_sum(acc);
        if (lane == 0) {
            feat_out[t * R + r] = __float2bfloat16(silu_f(acc + br));
        }
    }
}


__global__ void activate_router_kernel(
    const float* logits, const float* bias, float* scores, int elements, int experts, int mode
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < elements) scores[i] = router_score_activate(logits[i], bias[i % experts], mode);
}

void tiered_moe_direct_prefetch(
    torch::Tensor control, torch::Tensor dev_comp, torch::Tensor dir_meta,
    torch::Tensor vram_slot, torch::Tensor ram_slot,
    torch::Tensor inflight_slot, torch::Tensor inflight_is_bypass,
    torch::Tensor inflight_comp, torch::Tensor inflight_cookie,
    torch::Tensor ram_inflight_slot, torch::Tensor ram_inflight_comp, torch::Tensor ram_inflight_cookie,
    torch::Tensor admit_score,
    torch::Tensor vram_owner, torch::Tensor vram_last_use, torch::Tensor vram_pin_step,
    torch::Tensor vram_slot_comp, torch::Tensor vram_slot_cookie,
    torch::Tensor ram_owner, torch::Tensor ram_last_use,
    torch::Tensor ram_slot_comp, torch::Tensor ram_slot_cookie,
    torch::Tensor h_in,
    c10::optional<torch::Tensor> num_valid_tokens,
    torch::Tensor logits_scratch,
    torch::Tensor w_router_dma, c10::optional<torch::Tensor> bias_dma,
    int tl_dma, int m_dma,
    c10::optional<torch::Tensor> w_router_nvme, c10::optional<torch::Tensor> bias_nvme,
    int tl_nvme, int m_nvme,
    int spec_width, int is_sigmoid, int max_bg_inflight,
    c10::optional<torch::Tensor> vram_slot_n_cmds,
    c10::optional<torch::Tensor> ram_slot_n_cmds,
    c10::optional<torch::Tensor> inflight_n_cmds,
    c10::optional<torch::Tensor> ram_inflight_n_cmds,
    c10::optional<torch::Tensor> ram_slot_format,
    c10::optional<torch::Tensor> vram_slot_needs_unpack,
    int atoms_per_expert, int64_t atom_bytes, int64_t sfb_bytes,
    c10::optional<torch::Tensor> comp_slot_expected,
    c10::optional<torch::Tensor> vram_slot_byte_off,
    c10::optional<torch::Tensor> ram_slot_byte_off,
    c10::optional<torch::Tensor> expert_rate_all,
    c10::optional<torch::Tensor> rate_bytes,
    int num_rates,
    c10::optional<torch::Tensor> tok_surv,
    int router_kind, double router_threshold, int router_top_k,
    c10::optional<torch::Tensor> rate_slabs,
    c10::optional<torch::Tensor> early_norm
) {
    CanonicalAtomConfig atom_cfg = make_validated_canonical_atom_config(
        atoms_per_expert, atom_bytes, sfb_bytes, "tiered_moe_direct_prefetch",
        vram_slot_byte_off.has_value() || expert_rate_all.has_value());
    uint64_t* comp_expected_ptr = extract_comp_slot_expected_ptr(
        comp_slot_expected, dev_comp, "tiered_moe_direct_prefetch");
    uint8_t* v_ncmds_ptr = vram_slot_n_cmds.has_value() ? vram_slot_n_cmds->data_ptr<uint8_t>() : nullptr;
    uint8_t* r_ncmds_ptr = ram_slot_n_cmds.has_value() ? ram_slot_n_cmds->data_ptr<uint8_t>() : nullptr;
    uint8_t* inf_ncmds_ptr = inflight_n_cmds.has_value() ? inflight_n_cmds->data_ptr<uint8_t>() : nullptr;
    uint8_t* rinf_ncmds_ptr = ram_inflight_n_cmds.has_value() ? ram_inflight_n_cmds->data_ptr<uint8_t>() : nullptr;
    uint8_t* r_fmt_ptr = ram_slot_format.has_value() ? ram_slot_format->data_ptr<uint8_t>() : nullptr;
    uint8_t* v_unpk_ptr = vram_slot_needs_unpack.has_value() ? vram_slot_needs_unpack->data_ptr<uint8_t>() : nullptr;
    auto stream = c10::cuda::getCurrentCUDAStream();
    int T_cap = static_cast<int>(h_in.size(0));
    int H = static_cast<int>(h_in.size(1));
    int E = static_cast<int>(w_router_dma.size(0));
    TORCH_CHECK(H > 0 && (H % 8) == 0, "direct_prefetch H must be a positive multiple of 8, got ", H);
    TORCH_CHECK(E > 0 && E <= SMEM_CAP, "direct_prefetch E must be in [1, ", SMEM_CAP, "], got ", E);
    TORCH_CHECK(logits_scratch.numel() >= static_cast<int64_t>(2 * 8 * E), "logits_scratch too small");

    const int32_t* nv_ptr = num_valid_tokens.has_value() ? num_valid_tokens->data_ptr<int32_t>() : nullptr;
    const int64_t* vbo_ptr = vram_slot_byte_off.has_value() ? vram_slot_byte_off->data_ptr<int64_t>() : nullptr;
    const int64_t* rbo_ptr = ram_slot_byte_off.has_value() ? ram_slot_byte_off->data_ptr<int64_t>() : nullptr;
    const int32_t* er_ptr = expert_rate_all.has_value() ? expert_rate_all->data_ptr<int32_t>() : nullptr;
    const int64_t* rb_ptr = rate_bytes.has_value() ? rate_bytes->data_ptr<int64_t>() : nullptr;
    const float* ts_ptr = (tok_surv.has_value() && tok_surv->numel() >= 8) ? tok_surv->data_ptr<float>() : nullptr;
    const RouterPolicy router{router_kind, router_threshold, early_norm.has_value()};
    const RateSlabs slabs = RateSlabs::bind(rate_slabs, vram_slot);
    if (rate_slabs) {
        TORCH_CHECK(((router_kind == 1 && tl_dma > 0) || (early_norm && router_kind == 0 && tl_dma >= 0))
                    && router_threshold == 1.1 && nv_ptr && !tok_surv
                    && history_stride(admit_score, vram_slot.numel()) && atoms_per_expert <= 1
                    && vbo_ptr && rbo_ptr && er_ptr && rb_ptr && v_unpk_ptr && comp_expected_ptr
                    && num_rates >= 1 && num_rates <= RateSlabs::max_rates && rate_bytes->numel() == num_rates
                    && expert_rate_all->numel() == vram_slot.numel(),
                    "cross-layer router prediction requires live rows, a calibrated gate and tracked single-extent slabs");
    }
    if (router_kind >= 0) {
        TORCH_CHECK(router_kind <= 1 && T_cap >= 1 && T_cap <= 16 && E <= 1024 &&
                    router_top_k > 0 && router_top_k < E && tl_dma >= 0 &&
                    (tl_dma + 1) * E <= vram_slot.numel() && tl_nvme < 0 &&
                    h_in.is_contiguous() && w_router_dma.is_contiguous() &&
                    bias_dma && bias_dma->is_contiguous() && bias_dma->numel() == E &&
                    H == (router_kind == 0 && !early_norm ? E : w_router_dma.size(1)) &&
                    logits_scratch.numel() >= 17 * E, "invalid calibrated router inputs");
        m_dma = router.budget();
    }
    int tok_grid = router_kind >= 0 ? T_cap : std::min(T_cap, 8);
    int score_blocks = (E + 7) / 8;
    const bool do_dma = (tl_dma >= 0 && m_dma > 0);
    const bool do_nvme = (tl_nvme >= 0 && m_nvme > 0 && w_router_nvme.has_value());
    float* lg_dma_ptr = logits_scratch.data_ptr<float>();
    float* lg_nvme_ptr = lg_dma_ptr + static_cast<size_t>(8) * E;

#ifndef FLARE_MOE_FIRST_DEMAND
    forecast::Gate gate{};
    const bool combine = early_norm && router_kind == 1 && do_dma && logits_scratch.numel() > 17 * E;
#endif
    if (early_norm) {
        TORCH_CHECK(rate_slabs && router_kind >= 0 && router_top_k == 6 && h_in.device() == dir_meta.device(),
                    "early router requires a top-six gate on shared slots");
#ifndef FLARE_MOE_FIRST_DEMAND
        if (combine) {
            gate = forecast::checked_gate(h_in, *early_norm, w_router_dma, *bias_dma, *num_valid_tokens, logits_scratch);
            // The two forecasts share a stream. Reset in the captured graph so
            // repeated executions and arbitrary warm-up values are both safe.
            C10_CUDA_CHECK(cudaMemsetAsync(lg_dma_ptr + 17 * E, 0, sizeof(float), stream));
        } else {
            early_router_scores(h_in, *early_norm, w_router_dma, *bias_dma, *num_valid_tokens, logits_scratch);
        }
#else
        early_router_scores(h_in, *early_norm, w_router_dma, *bias_dma, *num_valid_tokens, logits_scratch);
#endif
    } else if (router_kind == 0) {
        activate_router_kernel<<<(T_cap * E + 255) / 256, 256, 0, stream>>>(
            h_in.data_ptr<float>(), bias_dma->data_ptr<float>(), lg_dma_ptr, T_cap * E, E, is_sigmoid);
    } else if (router_kind == 1) {
        dim3 grid(score_blocks, 1, (T_cap + 7) / 8);
        score_horizons_dual_kernel<__nv_bfloat16, __nv_bfloat16, 8, true><<<grid, 256, 0, stream>>>(
            control.data_ptr<uint8_t>(), dir_meta.data_ptr<int64_t>(),
            reinterpret_cast<const __nv_bfloat16*>(h_in.data_ptr<at::BFloat16>()),
            nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nv_ptr,
            reinterpret_cast<const __nv_bfloat16*>(w_router_dma.data_ptr<at::BFloat16>()),
            bias_dma->data_ptr<float>(), nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
            lg_dma_ptr, nullptr, T_cap, H, E, 0, is_sigmoid, 0, 1.0f, 1.0f);
    } else if (do_dma || do_nvme) {
        dim3 grid_s(score_blocks, do_nvme ? 2 : 1, 1);
        const bool router_i8 = (w_router_dma.scalar_type() == at::kChar);
        if (router_i8) {
            TORCH_CHECK((H % 16) == 0, "direct_prefetch INT8 router requires H % 16 == 0, got ", H);
            TORCH_CHECK(!do_nvme || w_router_nvme->scalar_type() == at::kChar, "router dtype mismatch");
            score_horizons_dual_kernel<int8_t, __nv_bfloat16, 8><<<grid_s, 256, 0, stream>>>(
                control.data_ptr<uint8_t>(), dir_meta.data_ptr<int64_t>(),
                reinterpret_cast<const __nv_bfloat16*>(h_in.data_ptr<at::BFloat16>()),
                nullptr, nullptr,
                nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nv_ptr,
                w_router_dma.data_ptr<int8_t>(),
                bias_dma.has_value() ? bias_dma->data_ptr<float>() : nullptr,
                nullptr, nullptr,
                do_nvme ? w_router_nvme->data_ptr<int8_t>() : nullptr,
                bias_nvme.has_value() ? bias_nvme->data_ptr<float>() : nullptr,
                nullptr, nullptr,
                lg_dma_ptr, do_nvme ? lg_nvme_ptr : nullptr,
                tok_grid, H, E, 0, is_sigmoid, do_nvme ? tl_nvme : 0,
                1.0f, 1.0f);
        } else {
            score_horizons_dual_kernel<__nv_bfloat16, __nv_bfloat16, 8><<<grid_s, 256, 0, stream>>>(
                control.data_ptr<uint8_t>(), dir_meta.data_ptr<int64_t>(),
                reinterpret_cast<const __nv_bfloat16*>(h_in.data_ptr<at::BFloat16>()),
                nullptr, nullptr,
                nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nv_ptr,
                reinterpret_cast<const __nv_bfloat16*>(w_router_dma.data_ptr<at::BFloat16>()),
                bias_dma.has_value() ? bias_dma->data_ptr<float>() : nullptr,
                nullptr, nullptr,
                do_nvme ? reinterpret_cast<const __nv_bfloat16*>(w_router_nvme->data_ptr<at::BFloat16>()) : nullptr,
                bias_nvme.has_value() ? bias_nvme->data_ptr<float>() : nullptr,
                nullptr, nullptr,
                lg_dma_ptr, do_nvme ? lg_nvme_ptr : nullptr,
                tok_grid, H, E, 0, is_sigmoid, do_nvme ? tl_nvme : 0,
                1.0f, 1.0f);
        }
    }
    if (do_dma) {
#ifndef FLARE_MOE_FIRST_DEMAND
        auto issue = combine ? issue_prefetch_kernel<true> : issue_prefetch_kernel<false>;
        issue<<<combine ? score_blocks : 1, 256, 0, stream>>>(
#else
        issue_prefetch_kernel<<<1, 256, 0, stream>>>(
#endif
            control.data_ptr<uint8_t>(), reinterpret_cast<uint64_t*>(dev_comp.data_ptr<int64_t>()),
            dir_meta.data_ptr<int64_t>(), vram_slot.data_ptr<int32_t>(), ram_slot.data_ptr<int32_t>(),
            inflight_slot.data_ptr<int32_t>(), inflight_is_bypass.data_ptr<int32_t>(),
            inflight_comp.data_ptr<int32_t>(), reinterpret_cast<uint64_t*>(inflight_cookie.data_ptr<int64_t>()),
            ram_inflight_slot.data_ptr<int32_t>(), ram_inflight_comp.data_ptr<int32_t>(),
            reinterpret_cast<uint64_t*>(ram_inflight_cookie.data_ptr<int64_t>()),
            admit_score.data_ptr<int32_t>(), history_stride(admit_score, vram_slot.numel()),
            vram_owner.data_ptr<int32_t>(), reinterpret_cast<uint64_t*>(vram_last_use.data_ptr<int64_t>()),
            reinterpret_cast<uint64_t*>(vram_pin_step.data_ptr<int64_t>()),
            vram_slot_comp.data_ptr<int32_t>(), reinterpret_cast<uint64_t*>(vram_slot_cookie.data_ptr<int64_t>()),
            ram_owner.data_ptr<int32_t>(), reinterpret_cast<uint64_t*>(ram_last_use.data_ptr<int64_t>()),
            ram_slot_comp.data_ptr<int32_t>(), reinterpret_cast<uint64_t*>(ram_slot_cookie.data_ptr<int64_t>()),
            v_ncmds_ptr, r_ncmds_ptr, inf_ncmds_ptr, rinf_ncmds_ptr, r_fmt_ptr, v_unpk_ptr, comp_expected_ptr,
            lg_dma_ptr, nv_ptr,
            tl_dma, E, tok_grid, spec_width, m_dma, 0, is_sigmoid, max_bg_inflight,
            0.0f, 0.0f, rate_slabs ? 2 : int(router_kind >= 0), router_top_k, 5, atom_cfg,
            vbo_ptr, rbo_ptr, er_ptr, rb_ptr, num_rates, ts_ptr,
#ifndef FLARE_MOE_FIRST_DEMAND
            router, router_kind >= 0 ? lg_dma_ptr + 16 * E : nullptr, slabs, gate);
#else
            router, router_kind >= 0 ? lg_dma_ptr + 16 * E : nullptr, slabs);
#endif
    }
    if (do_nvme) {
        issue_prefetch_kernel<<<1, 256, 0, stream>>>(
            control.data_ptr<uint8_t>(), reinterpret_cast<uint64_t*>(dev_comp.data_ptr<int64_t>()),
            dir_meta.data_ptr<int64_t>(), vram_slot.data_ptr<int32_t>(), ram_slot.data_ptr<int32_t>(),
            inflight_slot.data_ptr<int32_t>(), inflight_is_bypass.data_ptr<int32_t>(),
            inflight_comp.data_ptr<int32_t>(), reinterpret_cast<uint64_t*>(inflight_cookie.data_ptr<int64_t>()),
            ram_inflight_slot.data_ptr<int32_t>(), ram_inflight_comp.data_ptr<int32_t>(),
            reinterpret_cast<uint64_t*>(ram_inflight_cookie.data_ptr<int64_t>()),
            admit_score.data_ptr<int32_t>(), history_stride(admit_score, vram_slot.numel()),
            vram_owner.data_ptr<int32_t>(), reinterpret_cast<uint64_t*>(vram_last_use.data_ptr<int64_t>()),
            reinterpret_cast<uint64_t*>(vram_pin_step.data_ptr<int64_t>()),
            vram_slot_comp.data_ptr<int32_t>(), reinterpret_cast<uint64_t*>(vram_slot_cookie.data_ptr<int64_t>()),
            ram_owner.data_ptr<int32_t>(), reinterpret_cast<uint64_t*>(ram_last_use.data_ptr<int64_t>()),
            ram_slot_comp.data_ptr<int32_t>(), reinterpret_cast<uint64_t*>(ram_slot_cookie.data_ptr<int64_t>()),
            v_ncmds_ptr, r_ncmds_ptr, inf_ncmds_ptr, rinf_ncmds_ptr, r_fmt_ptr, v_unpk_ptr, comp_expected_ptr,
            lg_nvme_ptr, nv_ptr,
            tl_nvme, E, tok_grid, spec_width, m_nvme, 1, is_sigmoid, max_bg_inflight,
            0.0f, 0.0f, 0, 0, 7, atom_cfg,
            vbo_ptr, rbo_ptr, er_ptr, rb_ptr, num_rates, ts_ptr);
    }
}

void tiered_moe_set_tok_surv(
    torch::Tensor dir_meta,
    torch::Tensor tok_surv_out,
    c10::optional<torch::Tensor> tok_surv_in,
    c10::optional<torch::Tensor> num_valid_tokens
) {
    auto stream = c10::cuda::getCurrentCUDAStream();
    TORCH_CHECK(tok_surv_out.numel() >= 8 && tok_surv_out.scalar_type() == at::kFloat,
                "tiered_moe_set_tok_surv expects float32[>=8] output buffer");
    const int capacity = tok_surv_out.numel() >= 16 ? 16 : 8;
    const float* in_ptr = nullptr;
    int in_len = 0;
    if (tok_surv_in.has_value()) {
        TORCH_CHECK(tok_surv_in->scalar_type() == at::kFloat && tok_surv_in->is_contiguous(),
                    "tiered_moe_set_tok_surv expects contiguous float32 input");
        in_ptr = tok_surv_in->data_ptr<float>();
        in_len = std::min(static_cast<int>(tok_surv_in->numel()), capacity);
    }
    const int32_t* nv_ptr = num_valid_tokens.has_value() ? num_valid_tokens->data_ptr<int32_t>() : nullptr;
    set_tok_surv_kernel<<<1, capacity, 0, stream>>>(
        dir_meta.data_ptr<int64_t>(),
        tok_surv_out.data_ptr<float>(),
        in_ptr,
        nv_ptr,
        in_len);
}

void tiered_moe_shadow_init_ctx(
    torch::Tensor control, torch::Tensor dir_meta,
    c10::optional<torch::Tensor> ctx_in,
    c10::optional<torch::Tensor> num_valid_tokens,
    torch::Tensor logits_scratch,
    torch::Tensor shadow_state,
    torch::Tensor shadow_kv_cache,
    torch::Tensor ctx_norm_w,
    torch::Tensor ctx_fc1_w,
    torch::Tensor ctx_fc1_b,
    torch::Tensor ctx_fc2_w,
    torch::Tensor ctx_fc2_b,
    c10::optional<torch::Tensor> ctx_h0_gate,
    c10::optional<torch::Tensor> ctx_h0_null,
    torch::Tensor da_nw,
    torch::Tensor da_kvw,
    int ctx_mode,
    int T_cap
) {
    auto stream = c10::cuda::getCurrentCUDAStream();
    TORCH_CHECK(ctx_mode >= 0 && ctx_mode <= 2, "shadow_init_ctx ctx_mode must be in [0, 2], got ", ctx_mode);
    int H = static_cast<int>(ctx_fc1_w.size(1));
    int R_ctx = static_cast<int>(ctx_fc1_w.size(0));
    int D = static_cast<int>(ctx_fc2_w.size(0));
    int D_attn = static_cast<int>(da_kvw.size(0)) / 2;
    const bool kvw_i8 = (da_kvw.scalar_type() == at::kChar);
    TORCH_CHECK(H > 0 && (H % 8) == 0, "shadow_init_ctx H must be a positive multiple of 8, got ", H);
    TORCH_CHECK(R_ctx > 0 && R_ctx <= 1024 && (R_ctx % 8) == 0,
                "shadow_init_ctx R_ctx must be a multiple of 8 in (0, 1024], got ", R_ctx);
    TORCH_CHECK(D > 0 && D <= 1024 && (D % 8) == 0,
                "shadow_init_ctx D must be a multiple of 8 in (0, 1024], got ", D);
    TORCH_CHECK(D_attn == 256 && da_kvw.size(0) == 2 * D_attn
                    && da_kvw.size(1) == (kvw_i8 ? (D + 16) : D),
                "shadow_init_ctx expects da_kvw shape (512, D) [bf16] or (512, D+16) [int8]");
    if (kvw_i8) {
        TORCH_CHECK((D % 16) == 0, "shadow_init_ctx INT8 da_kvw requires D % 16 == 0, got ", D);
    }
    TORCH_CHECK(ctx_norm_w.numel() == H, "shadow_init_ctx ctx_norm_w size mismatch");
    TORCH_CHECK(ctx_fc1_b.numel() == R_ctx, "shadow_init_ctx ctx_fc1_b size mismatch");
    TORCH_CHECK(ctx_fc2_w.size(1) == R_ctx && ctx_fc2_b.numel() == D, "shadow_init_ctx ctx_fc2 shape mismatch");
    TORCH_CHECK(da_nw.numel() == D, "shadow_init_ctx da_nw size mismatch");
    const PredictionRows rows(T_cap, shadow_state.dim() == 2 && shadow_state.size(0) == 16);
    const auto kv_stride = rows.bank_stride(shadow_kv_cache, 1, D_attn);
    TORCH_CHECK(shadow_state.numel() >= rows.capacity * D, "shadow_state too small");
    TORCH_CHECK(logits_scratch.numel() >= 8 * R_ctx + 8 * D + (rows.count > 8), "logits_scratch too small");
    if (ctx_h0_gate.has_value()) {
        TORCH_CHECK(ctx_h0_gate->numel() == D, "shadow_init_ctx ctx_h0_gate size mismatch");
    }
    if (ctx_h0_null.has_value()) {
        TORCH_CHECK(ctx_h0_null->numel() == D, "shadow_init_ctx ctx_h0_null size mismatch");
    }

    const int32_t* valid = num_valid_tokens.has_value() ? num_valid_tokens->data_ptr<int32_t>() : nullptr;
    auto bf16 = [](const torch::Tensor& t) -> const __nv_bfloat16* {
        return reinterpret_cast<const __nv_bfloat16*>(t.data_ptr<at::BFloat16>());
    };

    if (ctx_in.has_value()) {
        TORCH_CHECK(ctx_in->dim() == 2 && ctx_in->size(0) >= rows.count && ctx_in->size(1) == H && ctx_in->is_contiguous()
                        && ctx_in->scalar_type() == at::kBFloat16,
                    "shadow_init_ctx ctx_in must be contiguous BF16 [T, H]");
    }
    for (int first = 0; first < rows.count; first += 8) {
        const int tok_grid = std::min(rows.count - first, 8);
        const auto* nv_ptr = prediction_tile_valid(valid, first, logits_scratch, stream);
        if (!ctx_in.has_value()) {
            if (ctx_mode == 1 && ctx_h0_null.has_value()) {
                shadow_init_h0_null_kernel<<<(D + 255) / 256, 256, 0, stream>>>(
                    control.data_ptr<uint8_t>(), dir_meta.data_ptr<int64_t>(),
                    nv_ptr, bf16(*ctx_h0_null), shadow_state.data_ptr<float>() + first * D, tok_grid, D);
            }
            continue;
        }
        float* a_buf = logits_scratch.data_ptr<float>();
        float* s_ctx_buf = a_buf + static_cast<size_t>(8) * R_ctx;
        float* s_ptr = shadow_state.data_ptr<float>() + first * D;
        float* kv_ptr = shadow_kv_cache.data_ptr<float>() + (first / 8) * kv_stride;

        shadow_ctx_lo_kernel<<<(R_ctx + 7) / 8, 256, 0, stream>>>(
            control.data_ptr<uint8_t>(), dir_meta.data_ptr<int64_t>(),
            bf16(*ctx_in) + first * H, nv_ptr, bf16(ctx_norm_w), bf16(ctx_fc1_w), bf16(ctx_fc1_b),
            a_buf, tok_grid, H, R_ctx);

        shadow_ctx_hi_kernel<<<(D + 7) / 8, 256, 0, stream>>>(
            control.data_ptr<uint8_t>(), dir_meta.data_ptr<int64_t>(),
            a_buf, nv_ptr, bf16(ctx_fc2_w), bf16(ctx_fc2_b),
            ctx_h0_gate.has_value() ? bf16(*ctx_h0_gate) : nullptr,
            s_ctx_buf, (ctx_mode > 0) ? s_ptr : nullptr,
            ctx_mode, tok_grid, R_ctx, D);

        // Populate Slot 0 K/V from un-gated s_ctx (q_out == nullptr skips Q GEMV)
        auto launch_slot0_kv = [&]<typename WType, int MAX_T>(const WType* kvw_ptr) {
            shadow_depth_attn_qkv_kernel<WType, MAX_T><<<(D_attn + 1) / 2, 64, 0, stream>>>(
                control.data_ptr<uint8_t>(), dir_meta.data_ptr<int64_t>(),
                s_ctx_buf, nv_ptr, bf16(da_nw), nullptr, kvw_ptr,
                nullptr, kv_ptr, 0, tok_grid, D, D_attn);
        };
        if (kvw_i8) {
            if (tok_grid >= 2 && (D % 32) == 0) {
                shadow_depth_attn_qkv_mma_i8_kernel<<<dim3((D_attn + 15) / 16, 3, 1), 128, 0, stream>>>(
                    control.data_ptr<uint8_t>(), dir_meta.data_ptr<int64_t>(),
                    s_ctx_buf, nv_ptr, bf16(da_nw), nullptr, da_kvw.data_ptr<int8_t>(),
                    nullptr, kv_ptr, 0, tok_grid, D, D_attn);
            } else if (tok_grid <= 2) {
                launch_slot0_kv.template operator()<int8_t, 2>(da_kvw.data_ptr<int8_t>());
            } else if (tok_grid <= 4) {
                launch_slot0_kv.template operator()<int8_t, 4>(da_kvw.data_ptr<int8_t>());
            } else {
                launch_slot0_kv.template operator()<int8_t, 8>(da_kvw.data_ptr<int8_t>());
            }
        } else {
            if (tok_grid <= 2) {
                launch_slot0_kv.template operator()<__nv_bfloat16, 2>(bf16(da_kvw));
            } else if (tok_grid <= 4) {
                launch_slot0_kv.template operator()<__nv_bfloat16, 4>(bf16(da_kvw));
            } else {
                launch_slot0_kv.template operator()<__nv_bfloat16, 8>(bf16(da_kvw));
            }
        }
    }
}

void tiered_moe_predict_shadow_recur_and_issue(
    torch::Tensor control, torch::Tensor dev_comp, torch::Tensor dir_meta,
    torch::Tensor vram_slot, torch::Tensor ram_slot,
    torch::Tensor inflight_slot, torch::Tensor inflight_is_bypass,
    torch::Tensor inflight_comp, torch::Tensor inflight_cookie,
    torch::Tensor ram_inflight_slot, torch::Tensor ram_inflight_comp, torch::Tensor ram_inflight_cookie,
    torch::Tensor admit_score,
    torch::Tensor vram_owner, torch::Tensor vram_last_use, torch::Tensor vram_pin_step,
    torch::Tensor vram_slot_comp, torch::Tensor vram_slot_cookie,
    torch::Tensor ram_owner, torch::Tensor ram_last_use,
    torch::Tensor ram_slot_comp, torch::Tensor ram_slot_cookie,
    torch::Tensor h_in, torch::Tensor route_ids, torch::Tensor route_weights,
    c10::optional<torch::Tensor> num_valid_tokens,
    torch::Tensor feat_scratch, torch::Tensor logits_scratch,
    torch::Tensor shadow_state, torch::Tensor shadow_kv_cache,
    std::vector<torch::Tensor> shared_w,  // 44 shared BF16 tensors (L2-resident!)
    torch::Tensor lora_a, torch::Tensor lora_b, torch::Tensor p_in_b, torch::Tensor e_emb,
    torch::Tensor film_g, torch::Tensor film_b,
    torch::Tensor w_router_dma, c10::optional<torch::Tensor> bias_dma,
    torch::Tensor q_dma_w, torch::Tensor q_dma_b,
    int layer, int tl_dma, int m_dma,
    c10::optional<torch::Tensor> nv_film_g, c10::optional<torch::Tensor> nv_film_b,
    c10::optional<torch::Tensor> w_router_nvme, c10::optional<torch::Tensor> bias_nvme,
    c10::optional<torch::Tensor> q_nvme_w, c10::optional<torch::Tensor> q_nvme_b,
    int tl_nvme, int m_nvme,
    int spec_width, int is_sigmoid, int max_bg_inflight,
    double inv_h_scale, double gamma_dma, double gamma_nvme,
    double cal_alpha_dma, double cal_beta_dma,
    double cal_alpha_nvme, double cal_beta_nvme,
    int use_calibrated, int top_k_margin,
    c10::optional<torch::Tensor> vram_slot_n_cmds,
    c10::optional<torch::Tensor> ram_slot_n_cmds,
    c10::optional<torch::Tensor> inflight_n_cmds,
    c10::optional<torch::Tensor> ram_inflight_n_cmds,
    c10::optional<torch::Tensor> ram_slot_format,
    c10::optional<torch::Tensor> vram_slot_needs_unpack,
    int atoms_per_expert, int64_t atom_bytes, int64_t sfb_bytes,
    c10::optional<torch::Tensor> comp_slot_expected,
    int kv_slot_offset, int start_slot,
    int run_l0_gru, int l0_add_ctx,
    c10::optional<torch::Tensor> vram_slot_byte_off,
    c10::optional<torch::Tensor> ram_slot_byte_off,
    c10::optional<torch::Tensor> expert_rate_all,
    c10::optional<torch::Tensor> rate_bytes,
    int num_rates,
    c10::optional<torch::Tensor> tok_surv,
    c10::optional<torch::Tensor> rate_slabs
) {
    CanonicalAtomConfig atom_cfg = make_validated_canonical_atom_config(
        atoms_per_expert, atom_bytes, sfb_bytes, "tiered_moe_predict_shadow_recur_and_issue",
        vram_slot_byte_off.has_value() || expert_rate_all.has_value());
    uint64_t* comp_expected_ptr = extract_comp_slot_expected_ptr(
        comp_slot_expected, dev_comp, "tiered_moe_predict_shadow_recur_and_issue");
    uint8_t* v_ncmds_ptr = vram_slot_n_cmds.has_value() ? vram_slot_n_cmds->data_ptr<uint8_t>() : nullptr;
    uint8_t* r_ncmds_ptr = ram_slot_n_cmds.has_value() ? ram_slot_n_cmds->data_ptr<uint8_t>() : nullptr;
    uint8_t* inf_ncmds_ptr = inflight_n_cmds.has_value() ? inflight_n_cmds->data_ptr<uint8_t>() : nullptr;
    uint8_t* rinf_ncmds_ptr = ram_inflight_n_cmds.has_value() ? ram_inflight_n_cmds->data_ptr<uint8_t>() : nullptr;
    uint8_t* r_fmt_ptr = ram_slot_format.has_value() ? ram_slot_format->data_ptr<uint8_t>() : nullptr;
    uint8_t* v_unpk_ptr = vram_slot_needs_unpack.has_value() ? vram_slot_needs_unpack->data_ptr<uint8_t>() : nullptr;
    auto stream = c10::cuda::getCurrentCUDAStream();
    TORCH_CHECK(shared_w.size() == 44, "shadow_recur expects 44 shared tensors, got ", shared_w.size());
    const bool pred_i8 = (shared_w[0].scalar_type() == at::kChar);
    const bool router_i8 = (w_router_dma.scalar_type() == at::kChar);
    int T_cap = static_cast<int>(h_in.size(0));
    int H = static_cast<int>(h_in.size(1));
    int E = static_cast<int>(w_router_dma.size(0));
    int top_k = static_cast<int>(route_ids.size(1));
    int D = static_cast<int>(shared_w[0].size(0));
    int R_in = static_cast<int>(lora_a.size(0));
    int E_dim = static_cast<int>(e_emb.size(1)) - (e_emb.scalar_type() == at::kChar ? 16 : 0);
    int D_attn = static_cast<int>(shared_w[11].size(0));
    TORCH_CHECK(H > 0 && (H % 8) == 0, "shadow_recur H must be a positive multiple of 8, got ", H);
    TORCH_CHECK(E > 0 && E <= SMEM_CAP, "shadow_recur E must be in [1, ", SMEM_CAP, "], got ", E);
    TORCH_CHECK(D > 0 && D <= 1024 && (D % 8) == 0, "shadow_recur D must be a multiple of 8 in (0, 1024], got ", D);
    TORCH_CHECK(R_in > 0 && R_in <= 512 && (R_in % 8) == 0 && E_dim > 0 && E_dim <= 512 && (E_dim % 8) == 0, "R_in/E_dim must be multiples of 8 in (0, 512]");
    TORCH_CHECK(D_attn == 256, "shadow_recur expects D_attn == 256 (4 heads x 64)");
    if (pred_i8) {
        TORCH_CHECK((H % 16) == 0 && (D % 16) == 0 && (R_in % 16) == 0 && (E_dim % 16) == 0,
            "shadow_recur INT8 requires H, D, R_in, E_dim to be multiples of 16");
        TORCH_CHECK(lora_a.scalar_type() == at::kChar && lora_b.scalar_type() == at::kChar
            && e_emb.scalar_type() == at::kChar && q_dma_w.scalar_type() == at::kChar,
            "shadow_recur INT8 requires consistent int8 dtype across 2D predictor weights");
    }
    if (router_i8) {
        TORCH_CHECK((H % 16) == 0, "shadow_recur INT8 router requires H % 16 == 0");
    }
    TORCH_CHECK(layer >= 0 && layer < 128, "shadow_recur layer must be in [0, 128), got ", layer);
    TORCH_CHECK(kv_slot_offset >= 0, "shadow_recur kv_slot_offset must be non-negative, got ", kv_slot_offset);
    TORCH_CHECK(!(run_l0_gru != 0 && l0_add_ctx != 0), "shadow_recur run_l0_gru and l0_add_ctx are mutually exclusive");
    const int kv_slot = layer + kv_slot_offset;
    TORCH_CHECK(kv_slot >= 0 && kv_slot < MAX_DEPTH_SLOTS,
                "shadow_recur kv_slot must be in [0, ", MAX_DEPTH_SLOTS, "), got ", kv_slot);
    TORCH_CHECK(start_slot >= 0 && start_slot <= kv_slot,
                "shadow_recur start_slot must be in [0, kv_slot], got start_slot=", start_slot, " kv_slot=", kv_slot);
    const PredictionRows rows(T_cap, shadow_state.dim() == 2 && shadow_state.size(0) == 16);
    const auto kv_stride = rows.bank_stride(shadow_kv_cache, kv_slot + 1, D_attn);
    TORCH_CHECK(logits_scratch.numel() >= 2 * rows.capacity * E + 4 * 8 * D + 2 * 8 * 512 + (rows.count > 8),
                "logits_scratch too small");
    TORCH_CHECK(feat_scratch.numel() >= 2 * 8 * D, "feat_scratch too small");
    TORCH_CHECK(shadow_state.numel() >= rows.capacity * D, "shadow_state too small");
    TORCH_CHECK(route_ids.numel() >= rows.count * top_k && route_weights.numel() >= rows.count * top_k,
                "shadow_recur needs one set of routes per row");
    TORCH_CHECK(!tok_surv.has_value() || tok_surv->numel() >= rows.count, "tok_surv too small");

    const int32_t* nv_ptr = num_valid_tokens.has_value() ? num_valid_tokens->data_ptr<int32_t>() : nullptr;
    const int64_t* vbo_ptr = vram_slot_byte_off.has_value() ? vram_slot_byte_off->data_ptr<int64_t>() : nullptr;
    const int64_t* rbo_ptr = ram_slot_byte_off.has_value() ? ram_slot_byte_off->data_ptr<int64_t>() : nullptr;
    const int32_t* er_ptr = expert_rate_all.has_value() ? expert_rate_all->data_ptr<int32_t>() : nullptr;
    const int64_t* rb_ptr = rate_bytes.has_value() ? rate_bytes->data_ptr<int64_t>() : nullptr;
    const float* ts_ptr = (tok_surv.has_value() && tok_surv->numel() >= 8) ? tok_surv->data_ptr<float>() : nullptr;
    int d_blocks = (D + 3) / 4;
    int lo_blocks = std::max(R_in, E_dim);
    int qkv_blocks = (D_attn + 1) / 2;

    const RateSlabs slabs = RateSlabs::bind(rate_slabs, vram_slot);
    if (rate_slabs) {
        TORCH_CHECK(use_calibrated == 2 && tl_dma == layer + 1 && (tl_dma + 1) * E <= vram_slot.numel()
                    && history_stride(admit_score, vram_slot.numel()) && atoms_per_expert <= 1
                    && vbo_ptr && rbo_ptr && er_ptr && rb_ptr && v_unpk_ptr && comp_expected_ptr
                    && num_rates >= 1 && num_rates <= RateSlabs::max_rates && rate_bytes->numel() == num_rates
                    && expert_rate_all->numel() == vram_slot.numel(),
                    "cross-layer prediction requires a calibrated near head and tracked single-extent slabs");
    }
    const bool do_dma = (tl_dma >= 0 && m_dma > 0);
    const bool do_nvme = !rate_slabs && (
        tl_nvme >= 0 && m_nvme > 0
        && w_router_nvme.has_value() && q_nvme_w.has_value()
        && nv_film_g.has_value() && nv_film_b.has_value()
    );

    float* dma_scores = logits_scratch.data_ptr<float>();
    float* nvme_scores = dma_scores + rows.capacity * E;
    float* u_buf = nvme_scores + rows.capacity * E;
    float* z_buf = u_buf + static_cast<size_t>(8) * D;
    float* rsn_buf = z_buf + static_cast<size_t>(8) * D;
    float* un_buf = rsn_buf + static_cast<size_t>(8) * D;
    float* aux_lo = un_buf + static_cast<size_t>(8) * D;
    float* a_buf = aux_lo;
    float* e_buf = aux_lo + static_cast<size_t>(8) * 512;
    float* q_buf = aux_lo;
    float* attn_out = aux_lo + static_cast<size_t>(8) * 512;

    __nv_bfloat16* feat_dma = reinterpret_cast<__nv_bfloat16*>(feat_scratch.data_ptr<at::BFloat16>());
    __nv_bfloat16* feat_nvme = feat_dma + static_cast<size_t>(8) * D;

    auto bf16 = [](const torch::Tensor& t) -> const __nv_bfloat16* {
        return reinterpret_cast<const __nv_bfloat16*>(t.data_ptr<at::BFloat16>());
    };
    auto i8 = [](const torch::Tensor& t) -> const int8_t* {
        return t.data_ptr<int8_t>();
    };

    const bool do_gru = (layer > 0) || (run_l0_gru != 0);
    const bool do_l0_add = (layer == 0) && !do_gru && (l0_add_ctx != 0);

    auto run_step6_scalar = [&]<int MAX_T>(const PredictionTile& tile) {
        const int tok_grid = tile.count;
        const int32_t* nv_ptr = tile.valid;
        int score_blocks = (E + 7) / 8;
        if (!(do_dma || do_nvme)) return;
        const size_t hq_bytes = static_cast<size_t>(tok_grid) * H;
        const size_t step6_avail = static_cast<size_t>(4 * 8 * D + 2 * 8 * 512) * sizeof(float);
        const size_t hq_al = (hq_bytes + 15) & ~size_t{15};
        const size_t fq_al = (static_cast<size_t>(tok_grid) * D + 15) & ~size_t{15};
        const size_t sc_al = 32;
        const bool can_hq_s6 = router_i8 && (step6_avail >= hq_al + sc_al + 2 * (fq_al + sc_al));
        const bool can_fq_only = (!router_i8) && pred_i8 && (step6_avail >= 2 * (fq_al + sc_al));
        int8_t* hq_s6 = nullptr;
        float* hsc_s6 = nullptr;
        int8_t* fdq = nullptr;
        float* fdsc = nullptr;
        int8_t* fnq = nullptr;
        float* fnsc = nullptr;
        if (can_hq_s6) {
            uint8_t* base_p = reinterpret_cast<uint8_t*>(u_buf);
            hq_s6 = reinterpret_cast<int8_t*>(base_p); base_p += hq_al;
            hsc_s6 = reinterpret_cast<float*>(base_p); base_p += sc_al;
            quantize_bf16_rows_i8_kernel<<<tok_grid, 256, 0, stream>>>(
                control.data_ptr<uint8_t>(), dir_meta.data_ptr<int64_t>(),
                tile.hidden, nv_ptr, hq_s6, hsc_s6, tok_grid, H);
            if (pred_i8) {
                fdq = reinterpret_cast<int8_t*>(base_p); base_p += fq_al;
                fdsc = reinterpret_cast<float*>(base_p); base_p += sc_al;
                quantize_bf16_rows_i8_kernel<<<tok_grid, 256, 0, stream>>>(
                    control.data_ptr<uint8_t>(), dir_meta.data_ptr<int64_t>(),
                    feat_dma, nv_ptr, fdq, fdsc, tok_grid, D);
                if (do_nvme) {
                    fnq = reinterpret_cast<int8_t*>(base_p); base_p += fq_al;
                    fnsc = reinterpret_cast<float*>(base_p);
                    quantize_bf16_rows_i8_kernel<<<tok_grid, 256, 0, stream>>>(
                        control.data_ptr<uint8_t>(), dir_meta.data_ptr<int64_t>(),
                        feat_nvme, nv_ptr, fnq, fnsc, tok_grid, D);
                }
            }
        } else if (can_fq_only) {
            uint8_t* base_p = reinterpret_cast<uint8_t*>(u_buf);
            fdq = reinterpret_cast<int8_t*>(base_p); base_p += fq_al;
            fdsc = reinterpret_cast<float*>(base_p); base_p += sc_al;
            quantize_bf16_rows_i8_kernel<<<tok_grid, 256, 0, stream>>>(
                control.data_ptr<uint8_t>(), dir_meta.data_ptr<int64_t>(),
                feat_dma, nv_ptr, fdq, fdsc, tok_grid, D);
            if (do_nvme) {
                fnq = reinterpret_cast<int8_t*>(base_p); base_p += fq_al;
                fnsc = reinterpret_cast<float*>(base_p);
                quantize_bf16_rows_i8_kernel<<<tok_grid, 256, 0, stream>>>(
                    control.data_ptr<uint8_t>(), dir_meta.data_ptr<int64_t>(),
                    feat_nvme, nv_ptr, fnq, fnsc, tok_grid, D);
            }
        }
        dim3 grid_s(score_blocks, do_nvme ? 2 : 1, 1);
        auto launch_score = [&]<typename WRouter, typename WPred>(auto rptr, auto pptr) {
            score_horizons_dual_kernel<WRouter, WPred, MAX_T><<<grid_s, 256, 0, stream>>>(
                control.data_ptr<uint8_t>(), dir_meta.data_ptr<int64_t>(),
                tile.hidden, hq_s6, hsc_s6,
                feat_dma, do_nvme ? feat_nvme : nullptr,
                fdq, fdsc, fnq, fnsc, nv_ptr,
                rptr(w_router_dma),
                bias_dma.has_value() ? bias_dma->data_ptr<float>() : nullptr,
                pptr(q_dma_w), bf16(q_dma_b),
                do_nvme ? rptr(*w_router_nvme) : nullptr,
                bias_nvme.has_value() ? bias_nvme->data_ptr<float>() : nullptr,
                do_nvme ? pptr(*q_nvme_w) : nullptr,
                (do_nvme && q_nvme_b.has_value()) ? bf16(*q_nvme_b) : nullptr,
                tile.near_scores, do_nvme ? tile.far_scores : nullptr,
                tok_grid, H, E, D, is_sigmoid, do_nvme ? tl_nvme : 0,
                static_cast<float>(gamma_dma), static_cast<float>(gamma_nvme));
        };
        if (router_i8 && pred_i8) {
            launch_score.template operator()<int8_t, int8_t>(i8, i8);
        } else if (router_i8 && !pred_i8) {
            launch_score.template operator()<int8_t, __nv_bfloat16>(i8, bf16);
        } else if (!router_i8 && pred_i8) {
            launch_score.template operator()<__nv_bfloat16, int8_t>(bf16, i8);
        } else {
            launch_score.template operator()<__nv_bfloat16, __nv_bfloat16>(bf16, bf16);
        }
    };

    auto run_all = [&]<int MAX_T>(const PredictionTile& tile) {
        const int tok_grid = tile.count;
        const int32_t* nv_ptr = tile.valid;
        // Scratch regions available for temporary int8 quantized h_in/feat_dma/feat_nvme:
        // Step 1 uses z_buf..aux_lo (3*8*D + 2*8*512 floats) which are free until GRU step 2;
        // Step 6 uses u_buf..aux_lo (4*8*D + 2*8*512 floats) which are dead once feat_dma/nvme are written.
        const size_t hq_bytes = static_cast<size_t>(tok_grid) * H;
        const size_t step1_avail = static_cast<size_t>(3 * 8 * D) * sizeof(float);
        const bool can_hq_step1 = pred_i8 && (step1_avail >= hq_bytes + 64);
        int8_t* hq_s1 = can_hq_step1 ? reinterpret_cast<int8_t*>(z_buf) : nullptr;
        float* hsc_s1 = can_hq_step1 ? reinterpret_cast<float*>(hq_s1 + ((hq_bytes + 15) & ~size_t{15})) : nullptr;

        auto run_trunk = [&]<typename WType>(auto wptr) {
            if constexpr (std::is_same<WType, int8_t>::value) {
                if (can_hq_step1) {
                    quantize_bf16_rows_i8_kernel<<<tok_grid, 256, 0, stream>>>(
                        control.data_ptr<uint8_t>(), dir_meta.data_ptr<int64_t>(),
                        tile.hidden, nv_ptr, hq_s1, hsc_s1, tok_grid, H);
                }
            }
            // 1. Input encoding: a = lora_A(h), e = sum_k w_k e_emb[ids_k], u = inv_s*shared_pin(h) + lora_B(a) + e_up(e) + b
            shadow_encode_lo_kernel<WType, MAX_T><<<lo_blocks, 32, 0, stream>>>(
                control.data_ptr<uint8_t>(), dir_meta.data_ptr<int64_t>(),
                tile.hidden, hq_s1, hsc_s1,
                tile.ids, tile.weights, nv_ptr,
                wptr(lora_a), wptr(e_emb), a_buf, e_buf,
                tok_grid, H, E, top_k, R_in, E_dim);

            shadow_encode_hi_kernel<WType, MAX_T><<<d_blocks, 128, 0, stream>>>(
                control.data_ptr<uint8_t>(), dir_meta.data_ptr<int64_t>(),
                tile.hidden, hq_s1, hsc_s1, a_buf, e_buf, nv_ptr,
                wptr(shared_w[0]), wptr(lora_b), wptr(shared_w[1]), bf16(p_in_b),
                do_gru ? u_buf : tile.state,
                tok_grid, H, D, R_in, E_dim, static_cast<float>(inv_h_scale),
                do_l0_add ? 1 : 0);

            // 2. Continuous cross-layer GRU update (optional at layer 0 when initialized by shadow_init_ctx)
            if (do_gru) {
                shadow_gru_norm_gate_kernel<WType, MAX_T><<<d_blocks, 128, 0, stream>>>(
                    control.data_ptr<uint8_t>(), dir_meta.data_ptr<int64_t>(),
                    tile.state, u_buf, nv_ptr,
                    bf16(shared_w[2]), bf16(shared_w[3]),
                    wptr(shared_w[4]), bf16(shared_w[5]),
                    wptr(shared_w[6]), bf16(shared_w[7]),
                    z_buf, rsn_buf, un_buf, tok_grid, D);

                shadow_gru_cand_kernel<WType, MAX_T><<<d_blocks, 128, 0, stream>>>(
                    control.data_ptr<uint8_t>(), dir_meta.data_ptr<int64_t>(),
                    tile.state, z_buf, rsn_buf, un_buf, nv_ptr,
                    wptr(shared_w[8]), bf16(shared_w[9]), tok_grid, D);
            }

            // 3. Depth-axis 4-head causal self-attention over [start_slot .. kv_slot]
            shadow_depth_attn_qkv_kernel<WType, MAX_T><<<qkv_blocks, 64, 0, stream>>>(
                control.data_ptr<uint8_t>(), dir_meta.data_ptr<int64_t>(),
                tile.state, nv_ptr, bf16(shared_w[10]), wptr(shared_w[11]), wptr(shared_w[12]),
                q_buf, tile.kv, kv_slot, tok_grid, D, D_attn);

            shadow_depth_attn_sdpa_kernel<<<dim3(4, tok_grid, 1), 32, 0, stream>>>(
                control.data_ptr<uint8_t>(), dir_meta.data_ptr<int64_t>(),
                q_buf, tile.kv, nv_ptr, attn_out, kv_slot, start_slot, tok_grid, D_attn);

            shadow_depth_attn_out_kernel<WType, MAX_T><<<d_blocks, 128, 0, stream>>>(
                control.data_ptr<uint8_t>(), dir_meta.data_ptr<int64_t>(),
                tile.state, attn_out, nv_ptr, wptr(shared_w[13]), u_buf, tok_grid, D, D_attn);

            // 4. Shared 4-block FiLM-modulated SwiGLU trunk (u_buf updated in-place; block 3 also writes feat_dma BF16)
            const __nv_bfloat16* fg_base = bf16(film_g);
            const __nv_bfloat16* fb_base = bf16(film_b);
            for (int bi = 0; bi < 4; ++bi) {
                const int wi = 14 + bi * 6;
                shadow_film_swiglu_gate_up_kernel<WType, MAX_T><<<d_blocks, 128, 0, stream>>>(
                    control.data_ptr<uint8_t>(), dir_meta.data_ptr<int64_t>(),
                    u_buf, nv_ptr,
                    bf16(shared_w[wi + 0]),
                    fg_base + static_cast<size_t>(bi) * D,
                    fb_base + static_cast<size_t>(bi) * D,
                    wptr(shared_w[wi + 1]), bf16(shared_w[wi + 2]),
                    wptr(shared_w[wi + 3]), bf16(shared_w[wi + 4]),
                    z_buf, tok_grid, E, D, -1);

                shadow_swiglu_down_res_kernel<WType, MAX_T><<<d_blocks, 128, 0, stream>>>(
                    control.data_ptr<uint8_t>(), dir_meta.data_ptr<int64_t>(),
                    u_buf, z_buf, nv_ptr, wptr(shared_w[wi + 5]),
                    u_buf, (bi == 3) ? feat_dma : nullptr,
                    tok_grid, E, D, -1);
            }

            // 5. Optional NVMe / ram_far_dma FiLM-SwiGLU block (early-exits when 2nd horizon is unnecessary)
            if (do_nvme) {
                shadow_film_swiglu_gate_up_kernel<WType, MAX_T><<<d_blocks, 128, 0, stream>>>(
                    control.data_ptr<uint8_t>(), dir_meta.data_ptr<int64_t>(),
                    u_buf, nv_ptr,
                    bf16(shared_w[38]), bf16(*nv_film_g), bf16(*nv_film_b),
                    wptr(shared_w[39]), bf16(shared_w[40]),
                    wptr(shared_w[41]), bf16(shared_w[42]),
                    z_buf, tok_grid, E, D, tl_nvme);

                shadow_swiglu_down_res_kernel<WType, MAX_T><<<d_blocks, 128, 0, stream>>>(
                    control.data_ptr<uint8_t>(), dir_meta.data_ptr<int64_t>(),
                    u_buf, z_buf, nv_ptr, wptr(shared_w[43]),
                    nullptr, feat_nvme, tok_grid, E, D, tl_nvme);
            }
        };

        if (pred_i8) {
            run_trunk.template operator()<int8_t>(i8);
        } else {
            run_trunk.template operator()<__nv_bfloat16>(bf16);
        }

        // 6. Dual-horizon folded Q_eff scoring + row-relative top-k margin calibrated prefetch issue
        run_step6_scalar.template operator()<MAX_T>(tile);
    };

    auto run_mma = [&](const PredictionTile& tile, size_t hq_al_mma, size_t fq_al_mma, bool use_mma_score_i8) {
        const int tok_grid = tile.count;
        const int32_t* nv_ptr = tile.valid;
        int8_t* hq_s1 = reinterpret_cast<int8_t*>(z_buf);
        float* hsc_s1 = reinterpret_cast<float*>(hq_s1 + hq_al_mma);
        quantize_bf16_rows_i8_kernel<<<tok_grid, 256, 0, stream>>>(
            control.data_ptr<uint8_t>(), dir_meta.data_ptr<int64_t>(),
            tile.hidden, nv_ptr, hq_s1, hsc_s1, tok_grid, H);

        shadow_encode_lo_mma_i8_kernel<<<(std::max(R_in, E_dim) + 15) / 16, 256, 0, stream>>>(
            control.data_ptr<uint8_t>(), dir_meta.data_ptr<int64_t>(),
            hq_s1, hsc_s1, tile.ids, tile.weights, nv_ptr,
            i8(lora_a), i8(e_emb), a_buf, e_buf,
            tok_grid, H, E, top_k, R_in, E_dim);

        const int d16 = (D + 15) / 16;
        shadow_encode_hi_mma_i8_kernel<<<d16, 256, 0, stream>>>(
            control.data_ptr<uint8_t>(), dir_meta.data_ptr<int64_t>(),
            hq_s1, hsc_s1, a_buf, e_buf, nv_ptr,
            i8(shared_w[0]), i8(lora_b), i8(shared_w[1]), bf16(p_in_b),
            do_gru ? u_buf : tile.state,
            tok_grid, H, D, R_in, E_dim, static_cast<float>(inv_h_scale),
            do_l0_add ? 1 : 0);

        if (do_gru) {
            shadow_gru_norm_gate_mma_i8_kernel<<<d16, 256, 0, stream>>>(
                control.data_ptr<uint8_t>(), dir_meta.data_ptr<int64_t>(),
                tile.state, u_buf, nv_ptr,
                bf16(shared_w[2]), bf16(shared_w[3]),
                i8(shared_w[4]), bf16(shared_w[5]),
                i8(shared_w[6]), bf16(shared_w[7]),
                z_buf, rsn_buf, un_buf, tok_grid, D);

            shadow_gru_cand_mma_i8_kernel<<<d16, 256, 0, stream>>>(
                control.data_ptr<uint8_t>(), dir_meta.data_ptr<int64_t>(),
                tile.state, z_buf, rsn_buf, un_buf, nv_ptr,
                i8(shared_w[8]), bf16(shared_w[9]), tok_grid, D);
        }

        shadow_depth_attn_qkv_mma_i8_kernel<<<dim3((D_attn + 15) / 16, 3, 1), 128, 0, stream>>>(
            control.data_ptr<uint8_t>(), dir_meta.data_ptr<int64_t>(),
            tile.state, nv_ptr, bf16(shared_w[10]), i8(shared_w[11]), i8(shared_w[12]),
            q_buf, tile.kv, kv_slot, tok_grid, D, D_attn);

        shadow_depth_attn_sdpa_kernel<<<dim3(4, tok_grid, 1), 32, 0, stream>>>(
            control.data_ptr<uint8_t>(), dir_meta.data_ptr<int64_t>(),
            q_buf, tile.kv, nv_ptr, attn_out, kv_slot, start_slot, tok_grid, D_attn);

        shadow_depth_attn_out_mma_i8_kernel<<<d16, 128, 0, stream>>>(
            control.data_ptr<uint8_t>(), dir_meta.data_ptr<int64_t>(),
            tile.state, attn_out, nv_ptr, i8(shared_w[13]), u_buf, tok_grid, D, D_attn);

        const __nv_bfloat16* fg_base = bf16(film_g);
        const __nv_bfloat16* fb_base = bf16(film_b);
        for (int bi = 0; bi < 4; ++bi) {
            const int wi = 14 + bi * 6;
            shadow_film_swiglu_gate_up_mma_i8_kernel<<<d16, 256, 0, stream>>>(
                control.data_ptr<uint8_t>(), dir_meta.data_ptr<int64_t>(),
                u_buf, nv_ptr,
                bf16(shared_w[wi + 0]),
                fg_base + static_cast<size_t>(bi) * D,
                fb_base + static_cast<size_t>(bi) * D,
                i8(shared_w[wi + 1]), bf16(shared_w[wi + 2]),
                i8(shared_w[wi + 3]), bf16(shared_w[wi + 4]),
                z_buf, tok_grid, E, D, -1);

            shadow_swiglu_down_res_mma_i8_kernel<<<d16, 128, 0, stream>>>(
                control.data_ptr<uint8_t>(), dir_meta.data_ptr<int64_t>(),
                u_buf, z_buf, nv_ptr, i8(shared_w[wi + 5]),
                u_buf, (bi == 3) ? feat_dma : nullptr,
                tok_grid, E, D, -1);
        }

        if (do_nvme) {
            shadow_film_swiglu_gate_up_mma_i8_kernel<<<d16, 256, 0, stream>>>(
                control.data_ptr<uint8_t>(), dir_meta.data_ptr<int64_t>(),
                u_buf, nv_ptr,
                bf16(shared_w[38]), bf16(*nv_film_g), bf16(*nv_film_b),
                i8(shared_w[39]), bf16(shared_w[40]),
                i8(shared_w[41]), bf16(shared_w[42]),
                z_buf, tok_grid, E, D, tl_nvme);

            shadow_swiglu_down_res_mma_i8_kernel<<<d16, 128, 0, stream>>>(
                control.data_ptr<uint8_t>(), dir_meta.data_ptr<int64_t>(),
                u_buf, z_buf, nv_ptr, i8(shared_w[43]),
                nullptr, feat_nvme, tok_grid, E, D, tl_nvme);
        }

        if (do_dma || do_nvme) {
            if (use_mma_score_i8) {
                uint8_t* base_p = reinterpret_cast<uint8_t*>(u_buf);
                int8_t* hq_s6 = reinterpret_cast<int8_t*>(base_p); base_p += hq_al_mma;
                float* hsc_s6 = reinterpret_cast<float*>(base_p); base_p += 32;
                int8_t* fdq = reinterpret_cast<int8_t*>(base_p); base_p += fq_al_mma;
                float* fdsc = reinterpret_cast<float*>(base_p); base_p += 32;
                int8_t* fnq = reinterpret_cast<int8_t*>(base_p); base_p += fq_al_mma;
                float* fnsc = reinterpret_cast<float*>(base_p);

                quantize_bf16_rows_i8_kernel<<<tok_grid, 256, 0, stream>>>(
                    control.data_ptr<uint8_t>(), dir_meta.data_ptr<int64_t>(),
                    tile.hidden, nv_ptr, hq_s6, hsc_s6, tok_grid, H);
                quantize_bf16_rows_i8_kernel<<<tok_grid, 256, 0, stream>>>(
                    control.data_ptr<uint8_t>(), dir_meta.data_ptr<int64_t>(),
                    feat_dma, nv_ptr, fdq, fdsc, tok_grid, D);
                if (do_nvme) {
                    quantize_bf16_rows_i8_kernel<<<tok_grid, 256, 0, stream>>>(
                        control.data_ptr<uint8_t>(), dir_meta.data_ptr<int64_t>(),
                        feat_nvme, nv_ptr, fnq, fnsc, tok_grid, D);
                }
                score_horizons_dual_mma_i8_kernel<<<dim3((E + 15) / 16, do_nvme ? 2 : 1, 1), 256, 0, stream>>>(
                    control.data_ptr<uint8_t>(), dir_meta.data_ptr<int64_t>(),
                    hq_s6, hsc_s6, fdq, fdsc, do_nvme ? fnq : nullptr, do_nvme ? fnsc : nullptr, nv_ptr,
                    i8(w_router_dma),
                    bias_dma.has_value() ? bias_dma->data_ptr<float>() : nullptr,
                    i8(q_dma_w), bf16(q_dma_b),
                    do_nvme ? i8(*w_router_nvme) : nullptr,
                    bias_nvme.has_value() ? bias_nvme->data_ptr<float>() : nullptr,
                    do_nvme ? i8(*q_nvme_w) : nullptr,
                    (do_nvme && q_nvme_b.has_value()) ? bf16(*q_nvme_b) : nullptr,
                    tile.near_scores, do_nvme ? tile.far_scores : nullptr,
                    tok_grid, H, E, D, is_sigmoid, do_nvme ? tl_nvme : 0,
                    static_cast<float>(gamma_dma), static_cast<float>(gamma_nvme));
            } else if (tok_grid <= 2) {
                run_step6_scalar.template operator()<2>(tile);
            } else if (tok_grid <= 4) {
                run_step6_scalar.template operator()<4>(tile);
            } else {
                run_step6_scalar.template operator()<8>(tile);
            }
        }
    };

    // Keep the eight-row scalar and tensor core kernels. Score each tile on this
    // stream, then issue once per horizon so all valid rows share a single budget.
    for (int first = 0; first < rows.count; first += 8) {
        const int tok_grid = std::min(rows.count - first, 8);
        const PredictionTile tile{
            tok_grid, prediction_tile_valid(nv_ptr, first, logits_scratch, stream),
            bf16(h_in) + first * H,
            route_ids.data_ptr<int32_t>() + first * top_k, route_weights.data_ptr<float>() + first * top_k,
            shadow_state.data_ptr<float>() + first * D, shadow_kv_cache.data_ptr<float>() + (first / 8) * kv_stride,
            dma_scores + first * E, nvme_scores + first * E,
        };

        // A short final tile may need scalar scoring even when the first uses INT8 MMA.
        const size_t hq_bytes_mma = static_cast<size_t>(tok_grid) * H;
        const size_t step1_avail_mma = static_cast<size_t>(3 * 8 * D) * sizeof(float);
        const size_t step6_avail_mma = static_cast<size_t>(4 * 8 * D + 2 * 8 * 512) * sizeof(float);
        const size_t hq_al_mma = (hq_bytes_mma + 15) & ~size_t{15};
        const size_t fq_al_mma = (static_cast<size_t>(tok_grid) * D + 15) & ~size_t{15};
        const bool use_mma_trunk_i8 = pred_i8 && (tok_grid >= 2)
            && (H % 32 == 0) && (D % 32 == 0) && (R_in % 32 == 0) && (E_dim % 32 == 0)
            && (step1_avail_mma >= hq_al_mma + 64);
        const bool use_mma_score_i8 = use_mma_trunk_i8 && router_i8 && (E % 16 == 0)
            && (step6_avail_mma >= hq_al_mma + 32 + 2 * (fq_al_mma + 32));

        if (use_mma_trunk_i8) {
            run_mma(tile, hq_al_mma, fq_al_mma, use_mma_score_i8);
        } else if (tok_grid <= 2) {
            run_all.template operator()<2>(tile);
        } else if (tok_grid <= 4) {
            run_all.template operator()<4>(tile);
        } else {
            run_all.template operator()<8>(tile);
        }
    }

    const int dma_pin = std::max(3, (tl_dma - layer) + 2);
    const int far_pin = std::max(5, (tl_nvme - layer) + 2);
    if (do_dma) {
        issue_prefetch_kernel<<<1, 256, 0, stream>>>(
            control.data_ptr<uint8_t>(), reinterpret_cast<uint64_t*>(dev_comp.data_ptr<int64_t>()),
            dir_meta.data_ptr<int64_t>(), vram_slot.data_ptr<int32_t>(), ram_slot.data_ptr<int32_t>(),
            inflight_slot.data_ptr<int32_t>(), inflight_is_bypass.data_ptr<int32_t>(),
            inflight_comp.data_ptr<int32_t>(), reinterpret_cast<uint64_t*>(inflight_cookie.data_ptr<int64_t>()),
            ram_inflight_slot.data_ptr<int32_t>(), ram_inflight_comp.data_ptr<int32_t>(),
            reinterpret_cast<uint64_t*>(ram_inflight_cookie.data_ptr<int64_t>()),
            admit_score.data_ptr<int32_t>(), history_stride(admit_score, vram_slot.numel()),
            vram_owner.data_ptr<int32_t>(), reinterpret_cast<uint64_t*>(vram_last_use.data_ptr<int64_t>()),
            reinterpret_cast<uint64_t*>(vram_pin_step.data_ptr<int64_t>()),
            vram_slot_comp.data_ptr<int32_t>(), reinterpret_cast<uint64_t*>(vram_slot_cookie.data_ptr<int64_t>()),
            ram_owner.data_ptr<int32_t>(), reinterpret_cast<uint64_t*>(ram_last_use.data_ptr<int64_t>()),
            ram_slot_comp.data_ptr<int32_t>(), reinterpret_cast<uint64_t*>(ram_slot_cookie.data_ptr<int64_t>()),
            v_ncmds_ptr, r_ncmds_ptr, inf_ncmds_ptr, rinf_ncmds_ptr, r_fmt_ptr, v_unpk_ptr, comp_expected_ptr,
            dma_scores, nv_ptr,
            tl_dma, E, rows.count, spec_width, m_dma, 0, is_sigmoid, max_bg_inflight,
            static_cast<float>(cal_alpha_dma), static_cast<float>(cal_beta_dma), use_calibrated,
            top_k_margin, dma_pin, atom_cfg,
            vbo_ptr, rbo_ptr, er_ptr, rb_ptr, num_rates, ts_ptr, {-1, 0.0}, nullptr, slabs);
    }
    if (do_nvme) {
        issue_prefetch_kernel<<<1, 256, 0, stream>>>(
            control.data_ptr<uint8_t>(), reinterpret_cast<uint64_t*>(dev_comp.data_ptr<int64_t>()),
            dir_meta.data_ptr<int64_t>(), vram_slot.data_ptr<int32_t>(), ram_slot.data_ptr<int32_t>(),
            inflight_slot.data_ptr<int32_t>(), inflight_is_bypass.data_ptr<int32_t>(),
            inflight_comp.data_ptr<int32_t>(), reinterpret_cast<uint64_t*>(inflight_cookie.data_ptr<int64_t>()),
            ram_inflight_slot.data_ptr<int32_t>(), ram_inflight_comp.data_ptr<int32_t>(),
            reinterpret_cast<uint64_t*>(ram_inflight_cookie.data_ptr<int64_t>()),
            admit_score.data_ptr<int32_t>(), history_stride(admit_score, vram_slot.numel()),
            vram_owner.data_ptr<int32_t>(), reinterpret_cast<uint64_t*>(vram_last_use.data_ptr<int64_t>()),
            reinterpret_cast<uint64_t*>(vram_pin_step.data_ptr<int64_t>()),
            vram_slot_comp.data_ptr<int32_t>(), reinterpret_cast<uint64_t*>(vram_slot_cookie.data_ptr<int64_t>()),
            ram_owner.data_ptr<int32_t>(), reinterpret_cast<uint64_t*>(ram_last_use.data_ptr<int64_t>()),
            ram_slot_comp.data_ptr<int32_t>(), reinterpret_cast<uint64_t*>(ram_slot_cookie.data_ptr<int64_t>()),
            v_ncmds_ptr, r_ncmds_ptr, inf_ncmds_ptr, rinf_ncmds_ptr, r_fmt_ptr, v_unpk_ptr, comp_expected_ptr,
            nvme_scores, nv_ptr,
            tl_nvme, E, rows.count, spec_width, m_nvme, 1, is_sigmoid, max_bg_inflight,
            static_cast<float>(cal_alpha_nvme), static_cast<float>(cal_beta_nvme), use_calibrated,
            top_k_margin, far_pin, atom_cfg,
            vbo_ptr, rbo_ptr, er_ptr, rb_ptr, num_rates, ts_ptr);
    }
}

void tiered_moe_embed_prefetch(
    torch::Tensor control, torch::Tensor dev_comp, torch::Tensor dir_meta,
    torch::Tensor vram_slot, torch::Tensor ram_slot,
    torch::Tensor inflight_slot, torch::Tensor inflight_is_bypass,
    torch::Tensor inflight_comp, torch::Tensor inflight_cookie,
    torch::Tensor ram_inflight_slot, torch::Tensor ram_inflight_comp, torch::Tensor ram_inflight_cookie,
    torch::Tensor admit_score,
    torch::Tensor vram_owner, torch::Tensor vram_last_use, torch::Tensor vram_pin_step,
    torch::Tensor vram_slot_comp, torch::Tensor vram_slot_cookie,
    torch::Tensor ram_owner, torch::Tensor ram_last_use,
    torch::Tensor ram_slot_comp, torch::Tensor ram_slot_cookie,
    torch::Tensor emb_in, c10::optional<torch::Tensor> num_valid_tokens,
    torch::Tensor feat_scratch, torch::Tensor logits_scratch,
    torch::Tensor fc1_w, torch::Tensor fc1_b, torch::Tensor fc2_w, torch::Tensor fc2_b,
    torch::Tensor w_router_tgt, c10::optional<torch::Tensor> bias_tgt,
    int target_layer, int m_dma, int m_nvme, int spec_width, int is_sigmoid, int max_bg_inflight,
    double gamma_e, double cal_alpha, double cal_beta, int use_calibrated, int top_k_margin,
    c10::optional<torch::Tensor> vram_slot_n_cmds,
    c10::optional<torch::Tensor> ram_slot_n_cmds,
    c10::optional<torch::Tensor> inflight_n_cmds,
    c10::optional<torch::Tensor> ram_inflight_n_cmds,
    c10::optional<torch::Tensor> ram_slot_format,
    c10::optional<torch::Tensor> vram_slot_needs_unpack,
    int atoms_per_expert, int64_t atom_bytes, int64_t sfb_bytes,
    c10::optional<torch::Tensor> comp_slot_expected,
    c10::optional<torch::Tensor> ctx_in,
    c10::optional<torch::Tensor> fc1_ctx_w,
    double gamma_ctx,
    c10::optional<torch::Tensor> vram_slot_byte_off,
    c10::optional<torch::Tensor> ram_slot_byte_off,
    c10::optional<torch::Tensor> expert_rate_all,
    c10::optional<torch::Tensor> rate_bytes,
    int num_rates,
    c10::optional<torch::Tensor> tok_surv
) {
    CanonicalAtomConfig atom_cfg = make_validated_canonical_atom_config(
        atoms_per_expert, atom_bytes, sfb_bytes, "tiered_moe_embed_prefetch",
        vram_slot_byte_off.has_value() || expert_rate_all.has_value());
    uint64_t* comp_expected_ptr = extract_comp_slot_expected_ptr(
        comp_slot_expected, dev_comp, "tiered_moe_embed_prefetch");
    uint8_t* v_ncmds_ptr = vram_slot_n_cmds.has_value() ? vram_slot_n_cmds->data_ptr<uint8_t>() : nullptr;
    uint8_t* r_ncmds_ptr = ram_slot_n_cmds.has_value() ? ram_slot_n_cmds->data_ptr<uint8_t>() : nullptr;
    uint8_t* inf_ncmds_ptr = inflight_n_cmds.has_value() ? inflight_n_cmds->data_ptr<uint8_t>() : nullptr;
    uint8_t* rinf_ncmds_ptr = ram_inflight_n_cmds.has_value() ? ram_inflight_n_cmds->data_ptr<uint8_t>() : nullptr;
    uint8_t* r_fmt_ptr = ram_slot_format.has_value() ? ram_slot_format->data_ptr<uint8_t>() : nullptr;
    uint8_t* v_unpk_ptr = vram_slot_needs_unpack.has_value() ? vram_slot_needs_unpack->data_ptr<uint8_t>() : nullptr;
    auto stream = c10::cuda::getCurrentCUDAStream();
    const PredictionRows rows(static_cast<int>(emb_in.size(0)),
                              feat_scratch.dim() == 3 && feat_scratch.size(1) == 16);
    const int T_cap = rows.count;
    TORCH_CHECK(!tok_surv.has_value() || tok_surv->numel() >= T_cap, "tok_surv too small");
    int H = static_cast<int>(emb_in.size(1));
    int R = static_cast<int>(fc1_w.size(0));
    int E = static_cast<int>(w_router_tgt.size(0));
    TORCH_CHECK(H > 0 && (H % 8) == 0, "embed_prefetch H must be a positive multiple of 8, got ", H);
    TORCH_CHECK(R > 0 && (R % 8) == 0, "embed_prefetch R must be a positive multiple of 8, got ", R);
    TORCH_CHECK(E > 0 && E <= SMEM_CAP, "embed_prefetch E must be in [1, ", SMEM_CAP, "], got ", E);
    TORCH_CHECK(feat_scratch.numel() >= static_cast<int64_t>(rows.capacity * R), "feat_scratch too small");
    TORCH_CHECK(logits_scratch.numel() >= static_cast<int64_t>(rows.capacity * E), "logits_scratch too small");
    const int32_t* nv_ptr = num_valid_tokens.has_value() ? num_valid_tokens->data_ptr<int32_t>() : nullptr;
    const int64_t* vbo_ptr = vram_slot_byte_off.has_value() ? vram_slot_byte_off->data_ptr<int64_t>() : nullptr;
    const int64_t* rbo_ptr = ram_slot_byte_off.has_value() ? ram_slot_byte_off->data_ptr<int64_t>() : nullptr;
    const int32_t* er_ptr = expert_rate_all.has_value() ? expert_rate_all->data_ptr<int32_t>() : nullptr;
    const int64_t* rb_ptr = rate_bytes.has_value() ? rate_bytes->data_ptr<int64_t>() : nullptr;
    const float* ts_ptr = (tok_surv.has_value() && tok_surv->numel() >= 8) ? tok_surv->data_ptr<float>() : nullptr;
    const __nv_bfloat16* ctx_ptr = nullptr;
    if (ctx_in.has_value()) {
        TORCH_CHECK(ctx_in->dim() == 2 && ctx_in->size(0) >= T_cap && ctx_in->size(1) == H
                        && ctx_in->is_contiguous() && ctx_in->scalar_type() == at::kBFloat16,
                    "embed_prefetch ctx_in must be contiguous BF16 [>=T, H]");
        ctx_ptr = reinterpret_cast<const __nv_bfloat16*>(ctx_in->data_ptr<at::BFloat16>());
    }
    const __nv_bfloat16* fc1_ctx_ptr = nullptr;
    if (fc1_ctx_w.has_value()) {
        TORCH_CHECK(fc1_ctx_w->dim() == 2 && fc1_ctx_w->size(0) == R && fc1_ctx_w->size(1) == H
                        && fc1_ctx_w->is_contiguous() && fc1_ctx_w->scalar_type() == at::kBFloat16,
                    "embed_prefetch fc1_ctx_w must be contiguous BF16 [R, H]");
        fc1_ctx_ptr = reinterpret_cast<const __nv_bfloat16*>(fc1_ctx_w->data_ptr<at::BFloat16>());
    }

    int r_blocks = (R + 7) / 8;
    embed_reshaper_feat_kernel<<<r_blocks, 256, 0, stream>>>(
        control.data_ptr<uint8_t>(), dir_meta.data_ptr<int64_t>(),
        reinterpret_cast<const __nv_bfloat16*>(emb_in.data_ptr<at::BFloat16>()),
        nv_ptr,
        reinterpret_cast<const __nv_bfloat16*>(fc1_w.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(fc1_b.data_ptr<at::BFloat16>()),
        reinterpret_cast<__nv_bfloat16*>(feat_scratch.data_ptr<at::BFloat16>()),
        T_cap, H, R,
        ctx_ptr, fc1_ctx_ptr);

    const dim3 score_grid((E + 7) / 8, 1, T_cap > 8 ? 2 : 1);
    auto score = [&]<typename Router, bool Tiled>(const Router* router) {
        score_horizons_dual_kernel<Router, __nv_bfloat16, 8, Tiled><<<score_grid, 256, 0, stream>>>(
            control.data_ptr<uint8_t>(), dir_meta.data_ptr<int64_t>(),
            reinterpret_cast<const __nv_bfloat16*>(emb_in.data_ptr<at::BFloat16>()),
            nullptr, nullptr,
            reinterpret_cast<const __nv_bfloat16*>(feat_scratch.data_ptr<at::BFloat16>()),
            nullptr, nullptr, nullptr, nullptr, nullptr,
            nv_ptr,
            router,
            bias_tgt.has_value() ? bias_tgt->data_ptr<float>() : nullptr,
            reinterpret_cast<const __nv_bfloat16*>(fc2_w.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(fc2_b.data_ptr<at::BFloat16>()),
            nullptr, nullptr, nullptr, nullptr,
            logits_scratch.data_ptr<float>(), nullptr,
            T_cap, H, E, R, is_sigmoid, 0,
            static_cast<float>(gamma_e), 1.0f,
            ctx_ptr, static_cast<float>(gamma_ctx));
    };
    if (w_router_tgt.scalar_type() == at::kChar) {
        TORCH_CHECK((H % 16) == 0, "embed_prefetch INT8 router requires H % 16 == 0, got ", H);
        const auto* router = w_router_tgt.data_ptr<int8_t>();
        if (T_cap > 8) score.template operator()<int8_t, true>(router);
        else score.template operator()<int8_t, false>(router);
    } else {
        const auto* router = reinterpret_cast<const __nv_bfloat16*>(w_router_tgt.data_ptr<at::BFloat16>());
        if (T_cap > 8) score.template operator()<__nv_bfloat16, true>(router);
        else score.template operator()<__nv_bfloat16, false>(router);
    }

    if (m_dma > 0) {
        issue_prefetch_kernel<<<1, 256, 0, stream>>>(
            control.data_ptr<uint8_t>(), reinterpret_cast<uint64_t*>(dev_comp.data_ptr<int64_t>()),
            dir_meta.data_ptr<int64_t>(), vram_slot.data_ptr<int32_t>(), ram_slot.data_ptr<int32_t>(),
            inflight_slot.data_ptr<int32_t>(), inflight_is_bypass.data_ptr<int32_t>(),
            inflight_comp.data_ptr<int32_t>(), reinterpret_cast<uint64_t*>(inflight_cookie.data_ptr<int64_t>()),
            ram_inflight_slot.data_ptr<int32_t>(), ram_inflight_comp.data_ptr<int32_t>(),
            reinterpret_cast<uint64_t*>(ram_inflight_cookie.data_ptr<int64_t>()),
            admit_score.data_ptr<int32_t>(), history_stride(admit_score, vram_slot.numel()),
            vram_owner.data_ptr<int32_t>(), reinterpret_cast<uint64_t*>(vram_last_use.data_ptr<int64_t>()),
            reinterpret_cast<uint64_t*>(vram_pin_step.data_ptr<int64_t>()),
            vram_slot_comp.data_ptr<int32_t>(), reinterpret_cast<uint64_t*>(vram_slot_cookie.data_ptr<int64_t>()),
            ram_owner.data_ptr<int32_t>(), reinterpret_cast<uint64_t*>(ram_last_use.data_ptr<int64_t>()),
            ram_slot_comp.data_ptr<int32_t>(), reinterpret_cast<uint64_t*>(ram_slot_cookie.data_ptr<int64_t>()),
            v_ncmds_ptr, r_ncmds_ptr, inf_ncmds_ptr, rinf_ncmds_ptr, r_fmt_ptr, v_unpk_ptr, comp_expected_ptr,
            logits_scratch.data_ptr<float>(), nv_ptr,
            target_layer, E, T_cap, spec_width, m_dma, 0, is_sigmoid, max_bg_inflight,
            static_cast<float>(cal_alpha), static_cast<float>(cal_beta), use_calibrated, top_k_margin, target_layer + 3,
            atom_cfg,
            vbo_ptr, rbo_ptr, er_ptr, rb_ptr, num_rates, ts_ptr);
    }
    if (m_nvme > 0) {
        const int emb_far_pin = target_layer + 4;
        issue_prefetch_kernel<<<1, 256, 0, stream>>>(
            control.data_ptr<uint8_t>(), reinterpret_cast<uint64_t*>(dev_comp.data_ptr<int64_t>()),
            dir_meta.data_ptr<int64_t>(), vram_slot.data_ptr<int32_t>(), ram_slot.data_ptr<int32_t>(),
            inflight_slot.data_ptr<int32_t>(), inflight_is_bypass.data_ptr<int32_t>(),
            inflight_comp.data_ptr<int32_t>(), reinterpret_cast<uint64_t*>(inflight_cookie.data_ptr<int64_t>()),
            ram_inflight_slot.data_ptr<int32_t>(), ram_inflight_comp.data_ptr<int32_t>(),
            reinterpret_cast<uint64_t*>(ram_inflight_cookie.data_ptr<int64_t>()),
            admit_score.data_ptr<int32_t>(), history_stride(admit_score, vram_slot.numel()),
            vram_owner.data_ptr<int32_t>(), reinterpret_cast<uint64_t*>(vram_last_use.data_ptr<int64_t>()),
            reinterpret_cast<uint64_t*>(vram_pin_step.data_ptr<int64_t>()),
            vram_slot_comp.data_ptr<int32_t>(), reinterpret_cast<uint64_t*>(vram_slot_cookie.data_ptr<int64_t>()),
            ram_owner.data_ptr<int32_t>(), reinterpret_cast<uint64_t*>(ram_last_use.data_ptr<int64_t>()),
            ram_slot_comp.data_ptr<int32_t>(), reinterpret_cast<uint64_t*>(ram_slot_cookie.data_ptr<int64_t>()),
            v_ncmds_ptr, r_ncmds_ptr, inf_ncmds_ptr, rinf_ncmds_ptr, r_fmt_ptr, v_unpk_ptr, comp_expected_ptr,
            logits_scratch.data_ptr<float>(), nv_ptr,
            target_layer, E, T_cap, spec_width, m_nvme, 1, is_sigmoid, max_bg_inflight,
            static_cast<float>(cal_alpha), static_cast<float>(cal_beta), use_calibrated, top_k_margin, emb_far_pin,
            atom_cfg,
            vbo_ptr, rbo_ptr, er_ptr, rb_ptr, num_rates, ts_ptr);
    }
}

}  // namespace tiered_moe
