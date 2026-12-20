// SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
// SPDX-License-Identifier: Apache-2.0
//
// Fused post-GEMM epilogue prototype for b12x.gemm.trellis_linear:
//   output_bf16 = bf16(post_had128(gemm_output_f16) * svh_f16 [+ residual_bf16])
//
// Replaces the three-stage post-path (FP16 H128 matmul -> FP16 svh scale ->
// FP16-to-BF16 cast/copy) with one warp-per-128-block kernel, removing the
// intermediate output_f16 tensor and two global memory round-trips per call.
// Complete 128-element blocks use uint2 streaming loads (__ldcs); partial tail
// blocks when N is not divisible by 128 use scalar bounds-checked operations.

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>

__device__ __forceinline__ void mg_ep_fwht128_warp(float v[4]) {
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

// Standalone prototype: adaptive 1-warp (total_blocks < 192) or 4-warp CTA.
extern "C" __global__ __launch_bounds__(128, 4)
void exl3_trellis_post_had128_epilogue(
    const half* __restrict__ gemm_out,
    const half* __restrict__ svh,
    const __nv_bfloat16* __restrict__ residual,  // nullptr when unused
    __nv_bfloat16* __restrict__ out_bf16,
    int M, int N)
{
    if (M <= 0 || N <= 0) return;
    const int warp_in_cta = threadIdx.x >> 5;
    const int warps_per_cta = blockDim.x >> 5;
    const int wid = blockIdx.x * warps_per_cta + warp_in_cta;
    const int blocks_per_row = (N + 127) >> 7;
    const int total_blocks = M * blocks_per_row;
    if (wid >= total_blocks) return;

    const int m = wid / blocks_per_row;
    const int blk = wid - m * blocks_per_row;
    const int lane = threadIdx.x & 31;
    const int blk_start = blk << 7;
    const size_t row_off = static_cast<size_t>(m) * N;

    if (blk_start + 128 <= N && (row_off & 3) == 0) {
        const int col = blk_start + (lane << 2);
        const size_t off = row_off + col;
        const uint2 gr = __ldcs(reinterpret_cast<const uint2*>(gemm_out + off));
        const uint2 sr = *reinterpret_cast<const uint2*>(svh + col);
        const half* gh = reinterpret_cast<const half*>(&gr);
        const half* sh = reinterpret_cast<const half*>(&sr);

        float v[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            v[i] = __half2float(gh[i]);
        }
        mg_ep_fwht128_warp(v);

        __nv_bfloat16 ob[4];
        if (residual != nullptr) {
            const uint2 rr = *reinterpret_cast<const uint2*>(residual + off);
            const __nv_bfloat16* rb = reinterpret_cast<const __nv_bfloat16*>(&rr);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float y = v[i] * __half2float(sh[i]);
                ob[i] = __float2bfloat16(y + __bfloat162float(rb[i]));
            }
        } else {
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                ob[i] = __float2bfloat16(v[i] * __half2float(sh[i]));
            }
        }
        *reinterpret_cast<uint2*>(out_bf16 + off) = *reinterpret_cast<const uint2*>(ob);
    } else {
        const size_t row_off = static_cast<size_t>(m) * N;
        for (int k = lane; k < 128; k += 32) {
            const int col = blk_start + k;
            if (col < N) {
                const size_t off = row_off + col;
                float y = __half2float(gemm_out[off]) * __half2float(svh[col]);
                if (residual != nullptr) {
                    y += __bfloat162float(residual[off]);
                }
                out_bf16[off] = __float2bfloat16(y);
            }
        }
    }
}
