// SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
// SPDX-License-Identifier: Apache-2.0
//
// Fused DFlash-2 dynamic convolution (k=2, g=16) + residual add + Qwen3 RMSNorm
// for SM120a / SM121a. Complete 16-aligned H rows execute via 128-bit uint4
// vectorized loads/stores (one Delta load per 8 BF16 elements); partial or
// unaligned tails use scalar bounds-checked operations.

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

__device__ __forceinline__ float mg_df2_block_reduce_sum_256(float val) {
    #pragma unroll
    for (int mask = 16; mask >= 1; mask >>= 1) {
        val += __shfl_xor_sync(0xffffffffu, val, mask);
    }
    __shared__ float warp_sums[8];
    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
    if (lane == 0) warp_sums[wid] = val;
    __syncthreads();
    if (wid == 0) {
        float out = (lane < 8) ? warp_sums[lane] : 0.0f;
        #pragma unroll
        for (int mask = 4; mask >= 1; mask >>= 1) {
            out += __shfl_xor_sync(0xffffffffu, out, mask);
        }
        if (lane == 0) warp_sums[0] = out;
    }
    __syncthreads();
    return warp_sums[0];
}

// Grid: (B * 16), Block: 256 threads, Dynamic SMEM: H * sizeof(__nv_bfloat16).
extern "C" __global__ __launch_bounds__(256, 4)
void dflash2_dyn_conv2_res_norm_fused(
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ Delta,
    const __nv_bfloat16* __restrict__ Base,
    const __nv_bfloat16* __restrict__ Residual,
    const __nv_bfloat16* __restrict__ Weight,
    __nv_bfloat16* __restrict__ OutResidual,
    __nv_bfloat16* __restrict__ OutNorm,
    int H, float eps)
{
    if (H <= 0) return;
    extern __shared__ __nv_bfloat16 s_buf[];
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int rb = row & 15;
    const int gstride = (H + 15) >> 4;
    const int ds = 4 * gstride;

    const __nv_bfloat16* x0_row = X + static_cast<size_t>(row) * H;
    const __nv_bfloat16* x1_row = X + static_cast<size_t>(rb > 0 ? (row - 1) : row) * H;
    const __nv_bfloat16* b0_row = Base + static_cast<size_t>(2) * H;
    const __nv_bfloat16* b1_row = Base + static_cast<size_t>(3) * H;
    const __nv_bfloat16* r_row = Residual + static_cast<size_t>(row) * H;
    const __nv_bfloat16* d0_row = Delta + static_cast<size_t>(row) * ds + 2 * gstride;
    const __nv_bfloat16* d1_row = Delta + static_cast<size_t>(row) * ds + 3 * gstride;
    __nv_bfloat16* ro_row = OutResidual + static_cast<size_t>(row) * H;
    __nv_bfloat16* no_row = OutNorm + static_cast<size_t>(row) * H;

    float sq = 0.0f;
    if ((H & 15) == 0) {
        const int chunks = H >> 3;
        const uint4* x0_ptr = reinterpret_cast<const uint4*>(x0_row);
        const uint4* x1_ptr = reinterpret_cast<const uint4*>(x1_row);
        const uint4* b0_ptr = reinterpret_cast<const uint4*>(b0_row);
        const uint4* b1_ptr = reinterpret_cast<const uint4*>(b1_row);
        const uint4* r_ptr = reinterpret_cast<const uint4*>(r_row);
        const uint4* w_ptr = reinterpret_cast<const uint4*>(Weight);
        uint4* ro_ptr = reinterpret_cast<uint4*>(ro_row);
        uint4* no_ptr = reinterpret_cast<uint4*>(no_row);
        uint4* s_u4 = reinterpret_cast<uint4*>(s_buf);

        for (int c = tid; c < chunks; c += 256) {
            const int g = c >> 1;
            const float del0 = __bfloat162float(d0_row[g]);
            const float del1 = (rb > 0) ? __bfloat162float(d1_row[g]) : 0.0f;
            const uint4 vx0 = x0_ptr[c];
            const uint4 vb0 = b0_ptr[c];
            const uint4 vr = r_ptr[c];
            const uint4 vx1 = (rb > 0) ? x1_ptr[c] : make_uint4(0, 0, 0, 0);
            const uint4 vb1 = (rb > 0) ? b1_ptr[c] : make_uint4(0, 0, 0, 0);

            const __nv_bfloat162* px0 = reinterpret_cast<const __nv_bfloat162*>(&vx0);
            const __nv_bfloat162* pb0 = reinterpret_cast<const __nv_bfloat162*>(&vb0);
            const __nv_bfloat162* px1 = reinterpret_cast<const __nv_bfloat162*>(&vx1);
            const __nv_bfloat162* pb1 = reinterpret_cast<const __nv_bfloat162*>(&vb1);
            const __nv_bfloat162* pr = reinterpret_cast<const __nv_bfloat162*>(&vr);
            uint4 out_r;
            __nv_bfloat162* po = reinterpret_cast<__nv_bfloat162*>(&out_r);

            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float2 fx0 = __bfloat1622float2(px0[k]);
                const float2 fb0 = __bfloat1622float2(pb0[k]);
                const float2 fr = __bfloat1622float2(pr[k]);
                const float c0x = __bfloat162float(__float2bfloat16_rn(fb0.x + del0));
                const float c0y = __bfloat162float(__float2bfloat16_rn(fb0.y + del0));
                float tx = __bfloat162float(__float2bfloat16_rn(c0x * fx0.x));
                float ty = __bfloat162float(__float2bfloat16_rn(c0y * fx0.y));
                if (rb > 0) {
                    const float2 fx1 = __bfloat1622float2(px1[k]);
                    const float2 fb1 = __bfloat1622float2(pb1[k]);
                    const float c1x = __bfloat162float(__float2bfloat16_rn(fb1.x + del1));
                    const float c1y = __bfloat162float(__float2bfloat16_rn(fb1.y + del1));
                    const float p1x = __bfloat162float(__float2bfloat16_rn(c1x * fx1.x));
                    const float p1y = __bfloat162float(__float2bfloat16_rn(c1y * fx1.y));
                    tx = __bfloat162float(__float2bfloat16_rn(tx + p1x));
                    ty = __bfloat162float(__float2bfloat16_rn(ty + p1y));
                }
                const __nv_bfloat162 upd = __floats2bfloat162_rn(fr.x + tx, fr.y + ty);
                po[k] = upd;
                const float2 fu = __bfloat1622float2(upd);
                sq += fu.x * fu.x + fu.y * fu.y;
            }
            ro_ptr[c] = out_r;
            s_u4[c] = out_r;
        }
        const float inv = rsqrtf(mg_df2_block_reduce_sum_256(sq) / static_cast<float>(H) + eps);
        for (int c = tid; c < chunks; c += 256) {
            const uint4 vu = s_u4[c];
            const uint4 vw = w_ptr[c];
            const __nv_bfloat162* pu = reinterpret_cast<const __nv_bfloat162*>(&vu);
            const __nv_bfloat162* pw = reinterpret_cast<const __nv_bfloat162*>(&vw);
            uint4 out_n;
            __nv_bfloat162* po = reinterpret_cast<__nv_bfloat162*>(&out_n);
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float2 fu = __bfloat1622float2(pu[k]);
                const float2 fw = __bfloat1622float2(pw[k]);
                const float nx = __bfloat162float(__float2bfloat16_rn(fu.x * inv));
                const float ny = __bfloat162float(__float2bfloat16_rn(fu.y * inv));
                po[k] = __floats2bfloat162_rn(fw.x * nx, fw.y * ny);
            }
            no_ptr[c] = out_n;
        }
    } else {
        for (int col = tid; col < H; col += 256) {
            const int g = col >> 4;
            const float del0 = __bfloat162float(d0_row[g]);
            const float c0 = __bfloat162float(__float2bfloat16_rn(__bfloat162float(b0_row[col]) + del0));
            float t = __bfloat162float(__float2bfloat16_rn(c0 * __bfloat162float(x0_row[col])));
            if (rb > 0) {
                const float del1 = __bfloat162float(d1_row[g]);
                const float c1 = __bfloat162float(__float2bfloat16_rn(__bfloat162float(b1_row[col]) + del1));
                const float p1 = __bfloat162float(__float2bfloat16_rn(c1 * __bfloat162float(x1_row[col])));
                t = __bfloat162float(__float2bfloat16_rn(t + p1));
            }
            const __nv_bfloat16 upd = __float2bfloat16_rn(__bfloat162float(r_row[col]) + t);
            ro_row[col] = upd;
            s_buf[col] = upd;
            const float fu = __bfloat162float(upd);
            sq += fu * fu;
        }
        const float inv = rsqrtf(mg_df2_block_reduce_sum_256(sq) / static_cast<float>(H) + eps);
        for (int col = tid; col < H; col += 256) {
            const float n = __bfloat162float(__float2bfloat16_rn(__bfloat162float(s_buf[col]) * inv));
            no_row[col] = __float2bfloat16_rn(__bfloat162float(Weight[col]) * n);
        }
    }
}
