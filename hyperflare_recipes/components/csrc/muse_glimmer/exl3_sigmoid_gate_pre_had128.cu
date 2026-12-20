// SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
// SPDX-License-Identifier: Apache-2.0
//
// Fused attention sigmoid-gating + o_proj suh scaling + pre-Had128 megakernel:
//   o_in = pre_had128(bf16(attended * bf16(sigmoid(gate))) * suh_o) -> FP16 [M, D]
//
// Zero shared memory, 0 B local stack, 0/0 B spills on SM120a/SM121a.
// One warp (32 threads) processes one 128-element Hadamard block (4 elements/lane).

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

__device__ __forceinline__ void mg_sg_fwht128_warp(float v[4]) {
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

extern "C" __global__ __launch_bounds__(128, 4)
void exl3_sigmoid_gate_pre_had128(
    const __nv_bfloat16* __restrict__ attended, // [M, D]
    const __nv_bfloat16* __restrict__ gate,     // [M, D]
    const half* __restrict__ suh_o,             // [D]
    half* __restrict__ o_in,                    // [M, D]
    int M, int D)
{
    const int warp_global = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    const int nblks = (D + 127) >> 7;
    const int total_blks = M * nblks;
    if (warp_global >= total_blks) return;

    const int m = warp_global / nblks;
    const int blk = warp_global - m * nblks;
    const int blk_start = blk << 7;
    const size_t row_off = static_cast<size_t>(m) * D;

    if (blk_start + 128 <= D && (row_off & 3) == 0) {
        const int col = blk_start + (lane << 2);
        const size_t off = row_off + col;
        const uint2 ar = *reinterpret_cast<const uint2*>(attended + off);
        const uint2 gr = *reinterpret_cast<const uint2*>(gate + off);
        const uint2 sr = *reinterpret_cast<const uint2*>(suh_o + col);
        const __nv_bfloat16* ab = reinterpret_cast<const __nv_bfloat16*>(&ar);
        const __nv_bfloat16* gb = reinterpret_cast<const __nv_bfloat16*>(&gr);
        const half* sh = reinterpret_cast<const half*>(&sr);
        float v[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float g = __bfloat162float(gb[i]);
            const float sig = __bfloat162float(__float2bfloat16(1.0f / (1.0f + __expf(-g))));
            const float gated = __bfloat162float(__float2bfloat16(__bfloat162float(ab[i]) * sig));
            v[i] = gated * __half2float(sh[i]);
        }
        mg_sg_fwht128_warp(v);
        half oh[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            oh[i] = __float2half(v[i]);
        }
        *reinterpret_cast<uint2*>(o_in + off) = *reinterpret_cast<const uint2*>(oh);
    } else {
        for (int k = lane; k < 128; k += 32) {
            const int col = blk_start + k;
            if (col < D) {
                const float g = __bfloat162float(gate[row_off + col]);
                const float sig = __bfloat162float(__float2bfloat16(1.0f / (1.0f + __expf(-g))));
                const float gated = __bfloat162float(__float2bfloat16(
                    __bfloat162float(attended[row_off + col]) * sig));
                o_in[row_off + col] = __float2half(gated * __half2float(suh_o[col]));
            }
        }
    }
}
