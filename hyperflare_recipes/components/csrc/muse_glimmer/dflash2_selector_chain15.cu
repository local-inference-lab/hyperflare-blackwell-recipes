// SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
// SPDX-License-Identifier: Apache-2.0
//
// Persistent 1-launch 15-position DFlash-2 candidate selector megakernel
// (rank=256, top_k=16, softcap=20.0) for SM120a / SM121a.

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

// Grid: (B), Block: 512 threads (16 warps = top_k=16 candidates).
extern "C" __global__ __launch_bounds__(512, 2)
void dflash2_selector_chain15_megakernel(
    const __nv_bfloat16* __restrict__ pred_cb,
    const __nv_bfloat16* __restrict__ succ_cb,
    const __nv_bfloat16* __restrict__ feat,     // [B, 15, 256]
    const float* __restrict__ unary,            // [B, 15, 16]
    const int* __restrict__ ids,                // [B, 15, 16]
    const int* __restrict__ init_pred,          // [B]
    float* __restrict__ out_scores,             // [B, 15, 16]
    int* __restrict__ out_toks,                 // [B, 15]
    int B)
{
    const int b = blockIdx.x;
    if (b >= B) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    __shared__ float s_coded[256];
    __shared__ float s_scores[16];
    __shared__ int s_cur_pred;

    if (tid == 0) s_cur_pred = init_pred[b];
    __syncthreads();

    for (int pos = 0; pos < 15; ++pos) {
        if (warp == 0) {
            const int pid = s_cur_pred;
            const uint4 vp = reinterpret_cast<const uint4*>(pred_cb + static_cast<size_t>(pid) * 256)[lane];
            const uint4 vf = reinterpret_cast<const uint4*>(feat + (static_cast<size_t>(b) * 15 + pos) * 256)[lane];
            const __nv_bfloat162* pp = reinterpret_cast<const __nv_bfloat162*>(&vp);
            const __nv_bfloat162* pf = reinterpret_cast<const __nv_bfloat162*>(&vf);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 fp = __bfloat1622float2(pp[j]);
                const float2 ff = __bfloat1622float2(pf[j]);
                s_coded[lane * 8 + j * 2 + 0] = fp.x * ff.x;
                s_coded[lane * 8 + j * 2 + 1] = fp.y * ff.y;
            }
        }
        __syncthreads();

        const int tok = ids[(static_cast<size_t>(b) * 15 + pos) * 16 + warp];
        const uint4 vs = reinterpret_cast<const uint4*>(succ_cb + static_cast<size_t>(tok) * 256)[lane];
        const __nv_bfloat162* ps = reinterpret_cast<const __nv_bfloat162*>(&vs);
        float acc = 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 fs = __bfloat1622float2(ps[j]);
            acc += fs.x * s_coded[lane * 8 + j * 2 + 0] +
                   fs.y * s_coded[lane * 8 + j * 2 + 1];
        }
        #pragma unroll
        for (int mask = 16; mask >= 1; mask >>= 1) {
            acc += __shfl_xor_sync(0xffffffffu, acc, mask);
        }
        if (lane == 0) {
            const float u = unary[(static_cast<size_t>(b) * 15 + pos) * 16 + warp];
            const float sc = 20.0f * tanhf((u + acc) / 20.0f);
            s_scores[warp] = sc;
            out_scores[(static_cast<size_t>(b) * 15 + pos) * 16 + warp] = sc;
        }
        __syncthreads();
        if (tid == 0) {
            float best = s_scores[0];
            int bk = 0;
            #pragma unroll
            for (int k = 1; k < 16; ++k) {
                if (s_scores[k] > best) {
                    best = s_scores[k];
                    bk = k;
                }
            }
            const int next_tok = ids[(static_cast<size_t>(b) * 15 + pos) * 16 + bk];
            s_cur_pred = next_tok;
            out_toks[b * 15 + pos] = next_tok;
        }
        __syncthreads();
    }
}
