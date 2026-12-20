// SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
// SPDX-License-Identifier: Apache-2.0
//
// Tensor-Core mma.sync.aligned.m16n8k16 FP8-KV (E4M3, unit-scale) GQA-16:1
// split-KV decode attention with inline weightless Q-norm (eps=1e-5,
// qk_scale=3.87) and inline sigmoid output gate for Muse-Glimmer-1.5-30B
// (32Q / 2KV, head_dim=128).
//
// Register-pressure design:
// - The 16 Q heads map 1:1 onto the M=16 axis of mma.sync.m16n8k16 with no
//   row padding.
// - Normalized Q [16, 128] stays in shared memory (sm_q, 4096 B) shared across
//   4 warps per CTA; each warp streams A-fragments per k-tile instead of
//   holding 32 persistent Q-fragment registers across the KV loop.
// - Combined with FP8-to-BF16 pair conversion, the stage-1 kernel fits within
//   the register budget of __launch_bounds__(128, 4) with 0 B local spills on
//   both sm_121a and sm_120a.

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

__device__ __forceinline__ float mg_warp_sum(float v) {
    #pragma unroll
    for (int m = 16; m > 0; m >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, m);
    }
    return v;
}

__device__ __forceinline__ void mg_mma_m16n8k16_bf16(
    float d[4], const uint32_t a[4], const uint32_t b[2], const float c[4])
{
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};"
        : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(b[0]), "r"(b[1]),
          "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3])
    );
}

__device__ __forceinline__ uint32_t mg_fp8x2_to_bf16x2_u32(uint16_t packed_fp8) {
    const __nv_fp8_e4m3 lo = *reinterpret_cast<const __nv_fp8_e4m3*>(&packed_fp8);
    const __nv_fp8_e4m3 hi = *(reinterpret_cast<const __nv_fp8_e4m3*>(&packed_fp8) + 1);
    const __nv_bfloat162 bf = __halves2bfloat162(
        __float2bfloat16(static_cast<float>(lo)),
        __float2bfloat16(static_cast<float>(hi)));
    return *reinterpret_cast<const uint32_t*>(&bf);
}

// Stage 1: split-KV online softmax with Tensor Core m16n8k16.
// Grid: (B * HKV, ceil(num_splits / 4)), Block: 128 threads (4 warps/CTA).
// Each warp owns one independent split across all 16 Q heads for its KV head.
// Handles arbitrary positive S (including odd tails and S < num_splits) safely.
extern "C" __global__ __launch_bounds__(128, 4)
void muse_gqa16_tc_fp8_splitkv_stage1(
    const __nv_bfloat16* __restrict__ q_raw,
    const __nv_fp8_e4m3* __restrict__ k_cache,
    const __nv_fp8_e4m3* __restrict__ v_cache,
    float* __restrict__ part_o,  // [B, HKV, num_splits, 16, 128]
    float* __restrict__ part_m,  // [B, HKV, num_splits, 16]
    float* __restrict__ part_l,  // [B, HKV, num_splits, 16]
    int B, int HKV, int S, int num_splits, float sm_scale)
{
    const int b_kv = blockIdx.x;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int split = blockIdx.y * 4 + warp;
    if (b_kv >= B * HKV) return;

    const int b = b_kv / HKV;
    const int hkv = b_kv - b * HKV;

    // Cooperatively normalize Q [16, 128] into shared memory (4096 B) once per CTA.
    // All 4 warps participate so __syncthreads() is reached uniformly.
    __shared__ __nv_bfloat16 sm_q[16][128];
    const int q_base_b = b * (HKV * 16) + hkv * 16;
    #pragma unroll
    for (int qh = warp; qh < 16; qh += 4) {
        const uint2 qr = *reinterpret_cast<const uint2*>(
            q_raw + static_cast<size_t>(q_base_b + qh) * 128 + lane * 4);
        const __nv_bfloat16* qb = reinterpret_cast<const __nv_bfloat16*>(&qr);
        float v[4];
        float ss = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            v[i] = __bfloat162float(qb[i]);
            ss += v[i] * v[i];
        }
        const float qinv = rsqrtf(mg_warp_sum(ss) * (1.0f / 128.0f) + 1e-5f) * (3.87f * sm_scale);
        __nv_bfloat16 ob[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            ob[i] = __float2bfloat16(v[i] * qinv);
        }
        *reinterpret_cast<uint2*>(&sm_q[qh][lane * 4]) = *reinterpret_cast<const uint2*>(ob);
    }
    __syncthreads();

    if (split >= num_splits) return;

    // Per-warp scratch tile for 8 tokens x 128 FP8 dims (4 * 1024 B = 4096 B SMEM).
    __shared__ __nv_fp8_e4m3 sm_kv[4][8][128];

    const int group = lane >> 2;  // 0..7
    const int tid = lane & 3;     // 0..3

    const int chunk = (S > 0 && num_splits > 0) ? ((S + num_splits - 1) / num_splits) : 0;
    const int t_start = split * chunk;
    const int t_end = (S > t_start) ? min(S, t_start + chunk) : t_start;

    float m0 = -1e30f;
    float m1 = -1e30f;
    float l0 = 0.0f;
    float l1 = 0.0f;
    float o_acc[16][4];
    #pragma unroll
    for (int nt = 0; nt < 16; ++nt) {
        o_acc[nt][0] = 0.0f;
        o_acc[nt][1] = 0.0f;
        o_acc[nt][2] = 0.0f;
        o_acc[nt][3] = 0.0f;
    }

    const __nv_fp8_e4m3* kb_base = k_cache + (static_cast<size_t>(b_kv) * S) * 128;
    const __nv_fp8_e4m3* vb_base = v_cache + (static_cast<size_t>(b_kv) * S) * 128;
    const int kv_tok = lane >> 2;        // 0..7
    const int kv_off = (lane & 3) * 32;  // 0, 32, 64, 96

    for (int t = t_start; t < t_end; t += 8) {
        const int valid = min(8, t_end - t);
        if (kv_tok < valid) {
            const size_t g_off = static_cast<size_t>(t + kv_tok) * 128 + kv_off;
            const uint4 k0 = __ldcs(reinterpret_cast<const uint4*>(kb_base + g_off));
            const uint4 k1 = __ldcs(reinterpret_cast<const uint4*>(kb_base + g_off + 16));
            *reinterpret_cast<uint4*>(&sm_kv[warp][kv_tok][kv_off]) = k0;
            *reinterpret_cast<uint4*>(&sm_kv[warp][kv_tok][kv_off + 16]) = k1;
        }
        __syncwarp();

        float sc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll
        for (int kt = 0; kt < 8; ++kt) {
            const int k0 = kt * 16 + tid * 2;
            const int k1 = k0 + 8;
            const uint32_t a_q[4] = {
                *reinterpret_cast<const uint32_t*>(&sm_q[group][k0]),
                *reinterpret_cast<const uint32_t*>(&sm_q[group + 8][k0]),
                *reinterpret_cast<const uint32_t*>(&sm_q[group][k1]),
                *reinterpret_cast<const uint32_t*>(&sm_q[group + 8][k1]),
            };
            uint32_t b_k[2] = {0u, 0u};
            if (group < valid) {
                const uint16_t p0 = *reinterpret_cast<const uint16_t*>(&sm_kv[warp][group][k0]);
                const uint16_t p1 = *reinterpret_cast<const uint16_t*>(&sm_kv[warp][group][k1]);
                b_k[0] = mg_fp8x2_to_bf16x2_u32(p0);
                b_k[1] = mg_fp8x2_to_bf16x2_u32(p1);
            }
            mg_mma_m16n8k16_bf16(sc, a_q, b_k, sc);
        }

        // Mask out-of-bounds KV tail tokens (col = 2*tid, 2*tid+1).
        if (tid * 2 >= valid)     { sc[0] = -1e30f; sc[2] = -1e30f; }
        if (tid * 2 + 1 >= valid) { sc[1] = -1e30f; sc[3] = -1e30f; }

        float rm0 = fmaxf(sc[0], sc[1]);
        float rm1 = fmaxf(sc[2], sc[3]);
        rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffffu, rm0, 1));
        rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffffu, rm0, 2));
        rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffffu, rm1, 1));
        rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffffu, rm1, 2));

        const float m0_new = fmaxf(m0, rm0);
        const float m1_new = fmaxf(m1, rm1);
        const float a0 = __expf(m0 - m0_new);
        const float a1 = __expf(m1 - m1_new);
        const float p00 = (tid * 2 < valid)     ? __expf(sc[0] - m0_new) : 0.0f;
        const float p01 = (tid * 2 + 1 < valid) ? __expf(sc[1] - m0_new) : 0.0f;
        const float p10 = (tid * 2 < valid)     ? __expf(sc[2] - m1_new) : 0.0f;
        const float p11 = (tid * 2 + 1 < valid) ? __expf(sc[3] - m1_new) : 0.0f;

        float rl0 = p00 + p01;
        float rl1 = p10 + p11;
        rl0 += __shfl_xor_sync(0xffffffffu, rl0, 1);
        rl0 += __shfl_xor_sync(0xffffffffu, rl0, 2);
        rl1 += __shfl_xor_sync(0xffffffffu, rl1, 1);
        rl1 += __shfl_xor_sync(0xffffffffu, rl1, 2);
        l0 = l0 * a0 + rl0;
        l1 = l1 * a1 + rl1;
        m0 = m0_new;
        m1 = m1_new;

        #pragma unroll
        for (int nt = 0; nt < 16; ++nt) {
            o_acc[nt][0] *= a0;
            o_acc[nt][1] *= a0;
            o_acc[nt][2] *= a1;
            o_acc[nt][3] *= a1;
        }

        if (kv_tok < valid) {
            const size_t g_off = static_cast<size_t>(t + kv_tok) * 128 + kv_off;
            const uint4 v0 = __ldcs(reinterpret_cast<const uint4*>(vb_base + g_off));
            const uint4 v1 = __ldcs(reinterpret_cast<const uint4*>(vb_base + g_off + 16));
            *reinterpret_cast<uint4*>(&sm_kv[warp][kv_tok][kv_off]) = v0;
            *reinterpret_cast<uint4*>(&sm_kv[warp][kv_tok][kv_off + 16]) = v1;
        }
        __syncwarp();

        const __nv_bfloat162 bp0 = __halves2bfloat162(__float2bfloat16(p00), __float2bfloat16(p01));
        const __nv_bfloat162 bp1 = __halves2bfloat162(__float2bfloat16(p10), __float2bfloat16(p11));
        const uint32_t a_p[4] = {
            *reinterpret_cast<const uint32_t*>(&bp0),
            *reinterpret_cast<const uint32_t*>(&bp1),
            0u,
            0u,
        };

        const int v_t0 = tid * 2;
        const int v_t1 = v_t0 + 1;
        const bool v0_ok = (v_t0 < valid);
        const bool v1_ok = (v_t1 < valid);
        #pragma unroll
        for (int nt = 0; nt < 16; ++nt) {
            const int col_d = nt * 8 + group;
            const __nv_bfloat162 bv = __halves2bfloat162(
                v0_ok ? __float2bfloat16(static_cast<float>(sm_kv[warp][v_t0][col_d])) : __float2bfloat16(0.0f),
                v1_ok ? __float2bfloat16(static_cast<float>(sm_kv[warp][v_t1][col_d])) : __float2bfloat16(0.0f));
            const uint32_t b_v[2] = {*reinterpret_cast<const uint32_t*>(&bv), 0u};
            mg_mma_m16n8k16_bf16(o_acc[nt], a_p, b_v, o_acc[nt]);
        }
        __syncwarp();
    }

    const size_t base_p = (static_cast<size_t>(b_kv) * num_splits + split) * 16;
    if (tid == 0) {
        part_m[base_p + group]     = m0;
        part_l[base_p + group]     = l0;
        part_m[base_p + group + 8] = m1;
        part_l[base_p + group + 8] = l1;
    }
    #pragma unroll
    for (int nt = 0; nt < 16; ++nt) {
        const int col = nt * 8 + tid * 2;
        part_o[(base_p + group) * 128 + col]         = o_acc[nt][0];
        part_o[(base_p + group) * 128 + col + 1]     = o_acc[nt][1];
        part_o[(base_p + group + 8) * 128 + col]     = o_acc[nt][2];
        part_o[(base_p + group + 8) * 128 + col + 1] = o_acc[nt][3];
    }
}

// Stage 2: split-KV reduction with inline sigmoid output gate.
// Grid: (B * HKV * 16), Block: 32 threads (1 warp per output head).
extern "C" __global__ __launch_bounds__(32, 8)
void muse_gqa16_tc_reduce_gate(
    const float* __restrict__ part_o,
    const float* __restrict__ part_m,
    const float* __restrict__ part_l,
    const __nv_bfloat16* __restrict__ gate,
    __nv_bfloat16* __restrict__ out,
    int B, int HKV, int num_splits)
{
    const int bh = blockIdx.x;
    const int HQ = HKV * 16;
    if (bh >= B * HQ) return;

    const int b = bh / HQ;
    const int hq = bh - b * HQ;
    const int hkv = hq >> 4;
    const int qh = hq & 15;
    const int b_kv = b * HKV + hkv;
    const int lane = threadIdx.x & 31;

    float m_max = -1e30f;
    for (int s = 0; s < num_splits; ++s) {
        const size_t idx = (static_cast<size_t>(b_kv) * num_splits + s) * 16 + qh;
        if (part_l[idx] > 0.0f) {
            m_max = fmaxf(m_max, part_m[idx]);
        }
    }

    float l_sum = 0.0f;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int s = 0; s < num_splits; ++s) {
        const size_t idx = (static_cast<size_t>(b_kv) * num_splits + s) * 16 + qh;
        const float ls = part_l[idx];
        if (ls <= 0.0f) continue;
        const float w = __expf(part_m[idx] - m_max);
        l_sum += ls * w;
        const float* po = part_o + idx * 128 + lane * 4;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            acc[i] += po[i] * w;
        }
    }

    const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    const uint2 gr = *reinterpret_cast<const uint2*>(gate + static_cast<size_t>(bh) * 128 + lane * 4);
    const __nv_bfloat16* gb = reinterpret_cast<const __nv_bfloat16*>(&gr);
    __nv_bfloat16 ob[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float sig = 1.0f / (1.0f + __expf(-__bfloat162float(gb[i])));
        ob[i] = __float2bfloat16(acc[i] * inv_l * sig);
    }
    *reinterpret_cast<uint2*>(out + static_cast<size_t>(bh) * 128 + lane * 4) =
        *reinterpret_cast<const uint2*>(ob);
}
