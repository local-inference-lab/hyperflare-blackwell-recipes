// SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
// SPDX-License-Identifier: Apache-2.0
//
// Fused 6-stage Attention-to-MLP EXL3 transition megakernel for
// Muse-Glimmer-1.5-30B (H = 6656 = 52 * 128):
//   1. post_had128(o_raw) * svh_o -> BF16 rounding
//   2. centered post_attn_norm: (1 + w_post_attn), eps = 1e-8
//   3. residual += normed_o (single global DRAM write)
//   4. centered pre_ffn_norm: (1 + w_pre_ffn), eps = 1e-5
//   5. pre_had128(x_ffn * suh_gate) -> FP16 gate_in
//   6. pre_had128(x_ffn * suh_up)   -> FP16 up_in
//
// One CTA (512 threads = 16 warps) processes one token row with dynamic shared
// memory sized to H * sizeof(__nv_bfloat16) (13,312 B at H = 6656). Partial tail
// blocks when H is not divisible by 128 use scalar bounds-checked operations.

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

__device__ __forceinline__ float mg_op_warp_sum(float v) {
    #pragma unroll
    for (int m = 16; m > 0; m >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, m);
    }
    return v;
}

__device__ __forceinline__ void mg_op_fwht128_warp(float v[4]) {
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

extern "C" __global__ __launch_bounds__(512, 2)
void exl3_oproj_sandwich_mlp_pre_had128_megakernel(
    const half* __restrict__ o_raw,
    const half* __restrict__ svh_o,
    const __nv_bfloat16* __restrict__ w_post_attn,
    __nv_bfloat16* __restrict__ residual,
    const __nv_bfloat16* __restrict__ w_pre_ffn,
    const half* __restrict__ suh_gate,
    const half* __restrict__ suh_up,
    half* __restrict__ gate_in,
    half* __restrict__ up_in,
    int M, int H)
{
    const int m = blockIdx.x;
    if (m >= M || H <= 0) return;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int nblks = (H + 127) >> 7;
    const size_t row_off = static_cast<size_t>(m) * H;

    extern __shared__ __nv_bfloat16 sm_buf[];
    __shared__ float sm_red[16];

    // Pass 1: post_had128(o_raw) * svh_o -> sm_buf + sum-of-squares (eps=1e-8).
    float ss1 = 0.0f;
    for (int blk = warp; blk < nblks; blk += 16) {
        const int blk_start = blk << 7;
        if (blk_start + 128 <= H && (row_off & 3) == 0) {
            const int col = blk_start + (lane << 2);
            const size_t off = row_off + col;
            const uint2 r = *reinterpret_cast<const uint2*>(o_raw + off);
            const uint2 s = *reinterpret_cast<const uint2*>(svh_o + col);
            const half* rh = reinterpret_cast<const half*>(&r);
            const half* sh = reinterpret_cast<const half*>(&s);
            float v[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) v[i] = __half2float(rh[i]);
            mg_op_fwht128_warp(v);
            __nv_bfloat16 ob[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float bf = __bfloat162float(__float2bfloat16(v[i] * __half2float(sh[i])));
                ob[i] = __float2bfloat16(bf);
                ss1 += bf * bf;
            }
            *reinterpret_cast<uint2*>(sm_buf + col) = *reinterpret_cast<const uint2*>(ob);
        } else {
            for (int k = lane; k < 128; k += 32) {
                const int col = blk_start + k;
                if (col < H) {
                    const float bf = __bfloat162float(__float2bfloat16(
                        __half2float(o_raw[row_off + col]) * __half2float(svh_o[col])));
                    sm_buf[col] = __float2bfloat16(bf);
                    ss1 += bf * bf;
                }
            }
        }
    }
    ss1 = mg_op_warp_sum(ss1);
    if (lane == 0) sm_red[warp] = ss1;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 16) ? sm_red[lane] : 0.0f;
        #pragma unroll
        for (int k = 8; k > 0; k >>= 1) {
            v += __shfl_xor_sync(0xffffffffu, v, k);
        }
        if (lane == 0) sm_red[0] = rsqrtf(v / static_cast<float>(H) + 1e-8f);
    }
    __syncthreads();
    const float inv1 = sm_red[0];

    // Pass 2: residual += post_attn_norm(sm_buf) -> DRAM + sm_buf, sum-of-squares (eps=1e-5).
    float ss2 = 0.0f;
    for (int blk = warp; blk < nblks; blk += 16) {
        const int blk_start = blk << 7;
        if (blk_start + 128 <= H && (row_off & 3) == 0) {
            const int col = blk_start + (lane << 2);
            const size_t off = row_off + col;
            const uint2 or_ = *reinterpret_cast<const uint2*>(sm_buf + col);
            const uint2 wr = *reinterpret_cast<const uint2*>(w_post_attn + col);
            const uint2 rr = *reinterpret_cast<const uint2*>(residual + off);
            const __nv_bfloat16* ob = reinterpret_cast<const __nv_bfloat16*>(&or_);
            const __nv_bfloat16* wb = reinterpret_cast<const __nv_bfloat16*>(&wr);
            const __nv_bfloat16* rb = reinterpret_cast<const __nv_bfloat16*>(&rr);
            __nv_bfloat16 nres[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float normed = __bfloat162float(__float2bfloat16(
                    __bfloat162float(ob[i]) * inv1 * (1.0f + __bfloat162float(wb[i]))));
                const float rv = __bfloat162float(__float2bfloat16(__bfloat162float(rb[i]) + normed));
                nres[i] = __float2bfloat16(rv);
                ss2 += rv * rv;
            }
            *reinterpret_cast<uint2*>(residual + off) = *reinterpret_cast<const uint2*>(nres);
            *reinterpret_cast<uint2*>(sm_buf + col) = *reinterpret_cast<const uint2*>(nres);
        } else {
            for (int k = lane; k < 128; k += 32) {
                const int col = blk_start + k;
                if (col < H) {
                    const float normed = __bfloat162float(__float2bfloat16(
                        __bfloat162float(sm_buf[col]) * inv1 *
                        (1.0f + __bfloat162float(w_post_attn[col]))));
                    const float rv = __bfloat162float(__float2bfloat16(
                        __bfloat162float(residual[row_off + col]) + normed));
                    residual[row_off + col] = __float2bfloat16(rv);
                    sm_buf[col] = __float2bfloat16(rv);
                    ss2 += rv * rv;
                }
            }
        }
    }
    ss2 = mg_op_warp_sum(ss2);
    if (lane == 0) sm_red[warp] = ss2;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 16) ? sm_red[lane] : 0.0f;
        #pragma unroll
        for (int k = 8; k > 0; k >>= 1) {
            v += __shfl_xor_sync(0xffffffffu, v, k);
        }
        if (lane == 0) sm_red[0] = rsqrtf(v / static_cast<float>(H) + 1e-5f);
    }
    __syncthreads();
    const float inv2 = sm_red[0];

    // Pass 3: pre_ffn_norm(sm_buf) -> dual pre_had128 (suh_gate, suh_up).
    for (int blk = warp; blk < nblks; blk += 16) {
        const int blk_start = blk << 7;
        if (blk_start + 128 <= H && (row_off & 3) == 0) {
            const int col = blk_start + (lane << 2);
            const size_t off = row_off + col;
            const uint2 rr = *reinterpret_cast<const uint2*>(sm_buf + col);
            const uint2 wr = *reinterpret_cast<const uint2*>(w_pre_ffn + col);
            const uint2 sg = *reinterpret_cast<const uint2*>(suh_gate + col);
            const uint2 su = *reinterpret_cast<const uint2*>(suh_up + col);
            const __nv_bfloat16* rb = reinterpret_cast<const __nv_bfloat16*>(&rr);
            const __nv_bfloat16* wb = reinterpret_cast<const __nv_bfloat16*>(&wr);
            const half* sgh = reinterpret_cast<const half*>(&sg);
            const half* suh = reinterpret_cast<const half*>(&su);
            float gv[4];
            float uv[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float xn = __bfloat162float(__float2bfloat16(
                    __bfloat162float(rb[i]) * inv2 * (1.0f + __bfloat162float(wb[i]))));
                gv[i] = xn * __half2float(sgh[i]);
                uv[i] = xn * __half2float(suh[i]);
            }
            mg_op_fwht128_warp(gv);
            mg_op_fwht128_warp(uv);
            half gh[4];
            half uh[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                gh[i] = __float2half(gv[i]);
                uh[i] = __float2half(uv[i]);
            }
            *reinterpret_cast<uint2*>(gate_in + off) = *reinterpret_cast<const uint2*>(gh);
            *reinterpret_cast<uint2*>(up_in + off) = *reinterpret_cast<const uint2*>(uh);
        } else {
            for (int k = lane; k < 128; k += 32) {
                const int col = blk_start + k;
                if (col < H) {
                    const float xn = __bfloat162float(__float2bfloat16(
                        __bfloat162float(sm_buf[col]) * inv2 *
                        (1.0f + __bfloat162float(w_pre_ffn[col]))));
                    gate_in[row_off + col] = __float2half(xn * __half2float(suh_gate[col]));
                    up_in[row_off + col] = __float2half(xn * __half2float(suh_up[col]));
                }
            }
        }
    }
}
