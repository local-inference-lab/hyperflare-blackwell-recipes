// SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
// SPDX-License-Identifier: Apache-2.0
//
// Fused weightless Q/K RMSNorm + qk_scale + inline RoPE for Muse-Glimmer-1.5-30B
// (32Q / 2KV, head_dim=128, eps=1e-5, qk_scale=3.87) on SM120a / SM121a.
//
// Replaces ~12 eager PyTorch launches per layer (two at::native::reduce_kernel
// RMSNorm passes plus RoPE split/chunk/cat/contiguous) with ONE deterministic
// zero-spill, zero-SMEM, CUDA-graph-capturable kernel launch.

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

__device__ __forceinline__ float mg_hn_warp_sum(float v) {
    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, mask);
    }
    return v;
}

// One warp per (token, head) for head_dim = 128 (4 elements per lane).
// Handles Q (0..n_q-1) with q_scale and K (n_q..n_q+n_k-1) with scale=1.0.
// When apply_rope != 0, applies standard split-half RoPE using rotary_dim
// (rotary_dim <= 128, multiple of 2) and positions[tok] * inv_freq[d].
// When q_in/k_in are padded/strided with last dim 128, row_stride_q/k let callers
// pass views directly without a copy. Outputs q_out/k_out are contiguous BF16.
extern "C" __global__ __launch_bounds__(128, 8)
void muse_head_norm_rope_qk_kernel(
    const __nv_bfloat16* __restrict__ q_in,
    const __nv_bfloat16* __restrict__ k_in,
    const int64_t* __restrict__ positions,   // nullable when apply_rope == 0
    const float* __restrict__ inv_freq,      // [rotary_dim/2], nullable when apply_rope == 0
    __nv_bfloat16* __restrict__ q_out,
    __nv_bfloat16* __restrict__ k_out,
    int tokens,
    int n_q,
    int n_k,
    int rotary_dim,
    float eps,
    float q_scale,
    int64_t q_tok_stride,
    int64_t k_tok_stride)
{
    const int total_heads = n_q + n_k;
    const int warp_in_block = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int flat_warp = blockIdx.x * 4 + warp_in_block;
    const int total_warps = tokens * total_heads;
    if (flat_warp >= total_warps) return;

    const int tok = flat_warp / total_heads;
    const int h_idx = flat_warp - tok * total_heads;
    const bool is_q = (h_idx < n_q);
    const int h = is_q ? h_idx : (h_idx - n_q);

    const __nv_bfloat16* src = is_q
        ? (q_in + static_cast<int64_t>(tok) * q_tok_stride + h * 128)
        : (k_in + static_cast<int64_t>(tok) * k_tok_stride + h * 128);
    __nv_bfloat16* dst = is_q
        ? (q_out + (static_cast<int64_t>(tok) * n_q + h) * 128)
        : (k_out + (static_cast<int64_t>(tok) * n_k + h) * 128);

    // Load 4 BF16 elements per lane (128 total): coalesced contiguous uint2 load.
    const int d_base = lane * 4;
    const uint2 raw = __ldg(reinterpret_cast<const uint2*>(src + d_base));
    const __nv_bfloat162 b0 = *reinterpret_cast<const __nv_bfloat162*>(&raw.x);
    const __nv_bfloat162 b1 = *reinterpret_cast<const __nv_bfloat162*>(&raw.y);
    const float2 f0 = __bfloat1622float2(b0);
    const float2 f1 = __bfloat1622float2(b1);

    float ss = f0.x * f0.x + f0.y * f0.y + f1.x * f1.x + f1.y * f1.y;
    ss = mg_hn_warp_sum(ss);
    const float inv_rms = rsqrtf(ss * (1.0f / 128.0f) + eps);
    const float scale = is_q ? (inv_rms * q_scale) : inv_rms;

    float v0 = f0.x * scale;
    float v1 = f0.y * scale;
    float v2 = f1.x * scale;
    float v3 = f1.y * scale;

    if (rotary_dim > 0 && positions != nullptr && inv_freq != nullptr) {
        const int half_r = rotary_dim >> 1;
        const int64_t pos_raw = __ldg(positions + tok);
        const float pos = static_cast<float>(pos_raw > 0 ? pos_raw : 0);

        // Compute norm-scaled partner element via warp shuffle when rotary_dim == 128 (full RoPE),
        // which avoids any second global load. For partial RoPE (rotary_dim < 128), load partner directly.
        if (rotary_dim == 128) {
            // Elements 0..63 live in lanes 0..15; elements 64..127 live in lanes 16..31.
            // Partner lane is lane ^ 16.
            const float p0 = __shfl_xor_sync(0xffffffffu, v0, 16);
            const float p1 = __shfl_xor_sync(0xffffffffu, v1, 16);
            const float p2 = __shfl_xor_sync(0xffffffffu, v2, 16);
            const float p3 = __shfl_xor_sync(0xffffffffu, v3, 16);
            const bool is_right = (lane >= 16);
            const int f_base = (lane & 15) * 4;
            const float4 fr = __ldg(reinterpret_cast<const float4*>(inv_freq + f_base));
            float s0, c0, s1, c1, s2, c2, s3, c3;
            __sincosf(pos * fr.x, &s0, &c0);
            __sincosf(pos * fr.y, &s1, &c1);
            __sincosf(pos * fr.z, &s2, &c2);
            __sincosf(pos * fr.w, &s3, &c3);
            if (!is_right) {
                v0 = v0 * c0 - p0 * s0;
                v1 = v1 * c1 - p1 * s1;
                v2 = v2 * c2 - p2 * s2;
                v3 = v3 * c3 - p3 * s3;
            } else {
                v0 = v0 * c0 + p0 * s0;
                v1 = v1 * c1 + p1 * s1;
                v2 = v2 * c2 + p2 * s2;
                v3 = v3 * c3 + p3 * s3;
            }
        } else if (d_base < rotary_dim) {
            float vals[4] = {v0, v1, v2, v3};
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int d = d_base + i;
                if (d < rotary_dim) {
                    const bool is_right = (d >= half_r);
                    const int freq_idx = is_right ? (d - half_r) : d;
                    const int partner_d = is_right ? (d - half_r) : (d + half_r);
                    const float p_val = __bfloat162float(__ldg(src + partner_d)) * scale;
                    float sn, cs;
                    __sincosf(pos * __ldg(inv_freq + freq_idx), &sn, &cs);
                    vals[i] = is_right ? (vals[i] * cs + p_val * sn) : (vals[i] * cs - p_val * sn);
                }
            }
            v0 = vals[0];
            v1 = vals[1];
            v2 = vals[2];
            v3 = vals[3];
        }
    }

    const __nv_bfloat162 o0 = __floats2bfloat162_rn(v0, v1);
    const __nv_bfloat162 o1 = __floats2bfloat162_rn(v2, v3);
    uint2 out_pack;
    out_pack.x = *reinterpret_cast<const uint32_t*>(&o0);
    out_pack.y = *reinterpret_cast<const uint32_t*>(&o1);
    *reinterpret_cast<uint2*>(dst + d_base) = out_pack;
}

extern "C" int launch_muse_head_norm_rope_qk(
    const void* q_in,
    const void* k_in,
    const void* positions,
    const void* inv_freq,
    void* q_out,
    void* k_out,
    int tokens,
    int n_q,
    int n_k,
    int rotary_dim,
    float eps,
    float q_scale,
    int64_t q_tok_stride,
    int64_t k_tok_stride,
    void* stream)
{
    if (!q_in || !k_in || !q_out || !k_out) return 1;
    if (tokens <= 0 || n_q <= 0 || n_k <= 0) return 2;
    if (rotary_dim < 0 || rotary_dim > 128 || (rotary_dim & 1) != 0) return 3;
    if (rotary_dim > 0 && (!positions || !inv_freq)) return 4;
    if ((q_tok_stride & 3) != 0 || (k_tok_stride & 3) != 0) return 5;
    const int total_warps = tokens * (n_q + n_k);
    const int grid = (total_warps + 3) >> 2;
    muse_head_norm_rope_qk_kernel<<<grid, 128, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<const __nv_bfloat16*>(q_in),
        reinterpret_cast<const __nv_bfloat16*>(k_in),
        reinterpret_cast<const int64_t*>(positions),
        reinterpret_cast<const float*>(inv_freq),
        reinterpret_cast<__nv_bfloat16*>(q_out),
        reinterpret_cast<__nv_bfloat16*>(k_out),
        tokens, n_q, n_k, rotary_dim, eps, q_scale, q_tok_stride, k_tok_stride);
    return cudaPeekAtLastError() == cudaSuccess ? 0 : 6;
}
