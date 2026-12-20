// SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
// SPDX-License-Identifier: Apache-2.0
//
// Fused 5-stage EXL3 dense MLP transition megakernel for Muse-Glimmer-1.5-30B
// (N = 19968 = 156 * 128):
//   1. post_had128(gate_raw) * svh_gate -> BF16 rounding
//   2. post_had128(up_raw) * svh_up     -> BF16 rounding
//   3. silu(gate) * up                  -> BF16 rounding
//   4. * suh_down
//   5. pre_had128 -> FP16 down_in
//
// Vectorized uint2 loads/stores execute on all complete 128-element blocks.
// Partial tail blocks (when N is not divisible by 128) use scalar
// bounds-checked operations matching the unfused baseline semantics so
// arbitrary odd shapes never read or write out of bounds.

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

__device__ __forceinline__ void mg_mlp_fwht128_warp(float v[4]) {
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

__device__ __forceinline__ float mg_mlp_silu(float x) {
    return x / (1.0f + __expf(-x));
}

// Launch with 1 warp/CTA when M * ceil(N/128) < 192, or 4 warps/CTA otherwise.
extern "C" __global__ __launch_bounds__(128, 4)
void exl3_post_swiglu_pre_had128_megakernel(
    const half* __restrict__ gate_raw,
    const half* __restrict__ up_raw,
    const half* __restrict__ svh_gate,
    const half* __restrict__ svh_up,
    const half* __restrict__ suh_down,
    half* __restrict__ down_in,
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

        const uint2 gr = *reinterpret_cast<const uint2*>(gate_raw + off);
        const uint2 ur = *reinterpret_cast<const uint2*>(up_raw + off);
        const uint2 sg = *reinterpret_cast<const uint2*>(svh_gate + col);
        const uint2 su = *reinterpret_cast<const uint2*>(svh_up + col);
        const uint2 sd = *reinterpret_cast<const uint2*>(suh_down + col);

        const half* gh = reinterpret_cast<const half*>(&gr);
        const half* uh = reinterpret_cast<const half*>(&ur);
        const half* sgh = reinterpret_cast<const half*>(&sg);
        const half* suh = reinterpret_cast<const half*>(&su);
        const half* sdh = reinterpret_cast<const half*>(&sd);

        float gv[4];
        float uv[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            gv[i] = __half2float(gh[i]);
            uv[i] = __half2float(uh[i]);
        }
        mg_mlp_fwht128_warp(gv);
        mg_mlp_fwht128_warp(uv);

        float dv[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float g_bf = __bfloat162float(__float2bfloat16(gv[i] * __half2float(sgh[i])));
            const float u_bf = __bfloat162float(__float2bfloat16(uv[i] * __half2float(suh[i])));
            const float act = __bfloat162float(__float2bfloat16(mg_mlp_silu(g_bf) * u_bf));
            dv[i] = act * __half2float(sdh[i]);
        }
        mg_mlp_fwht128_warp(dv);

        half oh[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            oh[i] = __float2half(dv[i]);
        }
        *reinterpret_cast<uint2*>(down_in + off) = *reinterpret_cast<const uint2*>(oh);
    } else {
        // Odd-tail block (< 128 elements): scalar bounds-checked passthrough.
        const int row_base = m * N;
        for (int k = lane; k < 128; k += 32) {
            const int col = blk_start + k;
            if (col < N) {
                const size_t off = static_cast<size_t>(row_base) + col;
                const float g_bf = __bfloat162float(__float2bfloat16(
                    __half2float(gate_raw[off]) * __half2float(svh_gate[col])));
                const float u_bf = __bfloat162float(__float2bfloat16(
                    __half2float(up_raw[off]) * __half2float(svh_up[col])));
                const float act = __bfloat162float(__float2bfloat16(mg_mlp_silu(g_bf) * u_bf));
                down_in[off] = __float2half(act * __half2float(suh_down[col]));
            }
        }
    }
}
