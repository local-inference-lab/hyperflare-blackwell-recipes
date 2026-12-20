// SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
// SPDX-License-Identifier: Apache-2.0
//
// Tensor-Core mma.sync.aligned.m16n8k16 FP8-KV (E4M3, unit-scale) GQA-16:1
// prefill Flash-Attention with causal sliding-window (SWA, window > 0) or
// full-causal (NoPE, window <= 0) masking, inline weightless Q-norm
// (eps=1e-5, qk_scale=3.87), and inline sigmoid output gate for
// Muse-Glimmer-1.5-30B (32Q / 2KV, head_dim=128) on SM120a / SM121a.
//
// Parallelism & zero-spill layout:
//   - Grid: (B * HKV, S_q), Block: 128 threads (4 warps/CTA).
//   - For each query position q_pos in [0..S_q-1], all 16 Q heads of KV head
//     hkv map 1:1 onto the M=16 axis of mma.sync.m16n8k16 (zero padding).
//   - Normalized Q [16, 128] lives in sm_q (4096 B) shared across 4 warps;
//     each warp processes a disjoint KV range [k_start..k_end) inside the
//     active causal/SWA window, writing partial (O, m, l) to sm_part (8192 B)
//     and warp 0 reduces online softmax across all 4 warps + inline sigmoid
//     gate directly to BF16 in a SINGLE launch (zero global scratch!).

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

__device__ __forceinline__ float mg6p_warp_sum(float v) {
    #pragma unroll
    for (int m = 16; m > 0; m >>= 1) v += __shfl_xor_sync(0xffffffffu, v, m);
    return v;
}

__device__ __forceinline__ void mg6p_mma_bf16(
    float d[4], const uint32_t a[4], const uint32_t b[2], const float c[4])
{
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};"
        : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(b[0]), "r"(b[1]),
          "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3]));
}

__device__ __forceinline__ uint32_t mg6p_fp8x2_to_bf16x2(uint16_t packed_fp8) {
    uint32_t f16x2;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(f16x2) : "h"(packed_fp8));
    const float2 f = __half22float2(*reinterpret_cast<const half2*>(&f16x2));
    const __nv_bfloat162 bf = __floats2bfloat162_rn(f.x, f.y);
    return *reinterpret_cast<const uint32_t*>(&bf);
}

// Layout:
//   q_raw:   BF16 [B, S_q, HKV * 16, 128]
//   k_cache: FP8  [B, HKV, S_k, 128]
//   v_cache: FP8  [B, HKV, S_k, 128]
//   gate:    BF16 [B, S_q, HKV * 16, 128]  (nullable)
//   out:     BF16 [B, S_q, HKV * 16, 128]
//   window:  > 0 for causal sliding-window (last `window` tokens), <= 0 for full causal.
//   q_offset: starting absolute KV index of q_pos=0 (typically S_k - S_q).
extern "C" __global__ __launch_bounds__(128, 3)
void muse_gqa16_prefill_tc_fp8_swa(
    const __nv_bfloat16* __restrict__ q_raw,
    const __nv_fp8_e4m3* __restrict__ k_cache,
    const __nv_fp8_e4m3* __restrict__ v_cache,
    const __nv_bfloat16* __restrict__ gate,
    __nv_bfloat16* __restrict__ out,
    int B, int HKV, int S_q, int S_k, int window, int q_offset,
    int apply_qnorm, float sm_scale)
{
    const int b_kv = blockIdx.x;
    const int q_pos = blockIdx.y;
    if (b_kv >= B * HKV || q_pos >= S_q) return;

    const int b = b_kv / HKV;
    const int hkv = b_kv - b * HKV;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int group = lane >> 2;
    const int tid = lane & 3;

    const int abs_q = q_offset + q_pos;
    const int win_end = min(S_k, abs_q + 1);
    const int win_start = (window > 0) ? max(0, win_end - window) : 0;
    if (win_end <= win_start) return;

    __shared__ __nv_bfloat16 sm_q[16][128];   // 4096 B
    __shared__ __nv_fp8_e4m3 sm_kv[4][8][128]; // 4096 B
    __shared__ float sm_o[4][16][128];        // 32768 B (4 warps x 16 x 128 f32)
    __shared__ float sm_m[4][16];
    __shared__ float sm_l[4][16];

    const size_t q_tok_off = (static_cast<size_t>(b) * S_q + q_pos) * (HKV * 16) + hkv * 16;
    const float q_mult = apply_qnorm ? (3.87f * sm_scale) : sm_scale;
    #pragma unroll
    for (int qh = warp; qh < 16; qh += 4) {
        const __nv_bfloat162* qp2 = reinterpret_cast<const __nv_bfloat162*>(
            q_raw + (q_tok_off + qh) * 128 + lane * 4);
        const float2 f0 = __bfloat1622float2(qp2[0]);
        const float2 f1 = __bfloat1622float2(qp2[1]);
        const float ss = (f0.x * f0.x + f0.y * f0.y) + (f1.x * f1.x + f1.y * f1.y);
        const float qinv = apply_qnorm
            ? (rsqrtf(mg6p_warp_sum(ss) * (1.0f / 128.0f) + 1e-5f) * q_mult)
            : q_mult;
        __nv_bfloat162* sq2 = reinterpret_cast<__nv_bfloat162*>(&sm_q[qh][lane * 4]);
        sq2[0] = __floats2bfloat162_rn(f0.x * qinv, f0.y * qinv);
        sq2[1] = __floats2bfloat162_rn(f1.x * qinv, f1.y * qinv);
    }
    __syncthreads();

    const int span = win_end - win_start;
    const int chunk = (span + 3) >> 2;
    const int t0 = win_start + warp * chunk;
    const int t1 = min(win_end, t0 + chunk);

    const __nv_fp8_e4m3* k_base = k_cache + (static_cast<size_t>(b) * HKV + hkv) * S_k * 128;
    const __nv_fp8_e4m3* v_base = v_cache + (static_cast<size_t>(b) * HKV + hkv) * S_k * 128;

    float m0 = -1e30f, m1 = -1e30f, l0 = 0.f, l1 = 0.f;
    float o_acc[16][4];
    #pragma unroll
    for (int j = 0; j < 16; ++j) o_acc[j][0] = o_acc[j][1] = o_acc[j][2] = o_acc[j][3] = 0.f;

    for (int tb = t0; tb < t1; tb += 8) {
        const int valid = min(8, t1 - tb);
        // Load K [8, 128] FP8 into sm_kv[warp] (32 lanes x 4 bytes = 128 B/row).
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            uint32_t w = 0u;
            if (r < valid) {
                w = __ldg(reinterpret_cast<const uint32_t*>(k_base + static_cast<size_t>(tb + r) * 128 + lane * 4));
            }
            *reinterpret_cast<uint32_t*>(&sm_kv[warp][r][lane * 4]) = w;
        }
        __syncwarp();

        float s_acc[4] = {0.f, 0.f, 0.f, 0.f};
        #pragma unroll
        for (int kt = 0; kt < 8; ++kt) {
            const int d0 = kt * 16 + tid * 2;
            uint32_t a[4];
            a[0] = *reinterpret_cast<const uint32_t*>(&sm_q[group][d0]);
            a[1] = *reinterpret_cast<const uint32_t*>(&sm_q[group + 8][d0]);
            a[2] = *reinterpret_cast<const uint32_t*>(&sm_q[group][d0 + 8]);
            a[3] = *reinterpret_cast<const uint32_t*>(&sm_q[group + 8][d0 + 8]);
            const uint16_t k0 = *reinterpret_cast<const uint16_t*>(&sm_kv[warp][group][d0]);
            const uint16_t k1 = *reinterpret_cast<const uint16_t*>(&sm_kv[warp][group][d0 + 8]);
            const uint32_t b_f[2] = { mg6p_fp8x2_to_bf16x2(k0), mg6p_fp8x2_to_bf16x2(k1) };
            mg6p_mma_bf16(s_acc, a, b_f, s_acc);
        }

        const int col0 = tid * 2;
        const int col1 = col0 + 1;
        if (col0 >= valid) s_acc[0] = s_acc[2] = -1e30f;
        if (col1 >= valid) s_acc[1] = s_acc[3] = -1e30f;

        float rm0 = fmaxf(s_acc[0], s_acc[1]);
        float rm1 = fmaxf(s_acc[2], s_acc[3]);
        rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffffu, rm0, 1));
        rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffffu, rm0, 2));
        rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffffu, rm1, 1));
        rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffffu, rm1, 2));

        const float nm0 = fmaxf(m0, rm0);
        const float nm1 = fmaxf(m1, rm1);
        const float alpha0 = expf(m0 - nm0);
        const float alpha1 = expf(m1 - nm1);
        m0 = nm0; m1 = nm1;

        const float p0 = (col0 < valid) ? expf(s_acc[0] - m0) : 0.f;
        const float p1 = (col1 < valid) ? expf(s_acc[1] - m0) : 0.f;
        const float p2 = (col0 < valid) ? expf(s_acc[2] - m1) : 0.f;
        const float p3 = (col1 < valid) ? expf(s_acc[3] - m1) : 0.f;

        float rs0 = p0 + p1, rs1 = p2 + p3;
        rs0 += __shfl_xor_sync(0xffffffffu, rs0, 1);
        rs0 += __shfl_xor_sync(0xffffffffu, rs0, 2);
        rs1 += __shfl_xor_sync(0xffffffffu, rs1, 1);
        rs1 += __shfl_xor_sync(0xffffffffu, rs1, 2);
        l0 = l0 * alpha0 + rs0;
        l1 = l1 * alpha1 + rs1;

        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            o_acc[j][0] *= alpha0; o_acc[j][1] *= alpha0;
            o_acc[j][2] *= alpha1; o_acc[j][3] *= alpha1;
        }

        // Load V [8, 128] FP8 into sm_kv[warp].
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            uint32_t w = 0u;
            if (r < valid) {
                w = __ldg(reinterpret_cast<const uint32_t*>(v_base + static_cast<size_t>(tb + r) * 128 + lane * 4));
            }
            *reinterpret_cast<uint32_t*>(&sm_kv[warp][r][lane * 4]) = w;
        }
        __syncwarp();

        // Pack P [16, 8] into BF16 A-frag (zero-padded second K=8 half).
        uint32_t pa[4];
        const __nv_bfloat162 pf0 = __floats2bfloat162_rn(p0, p1);
        const __nv_bfloat162 pf1 = __floats2bfloat162_rn(p2, p3);
        pa[0] = *reinterpret_cast<const uint32_t*>(&pf0);
        pa[1] = *reinterpret_cast<const uint32_t*>(&pf1);
        pa[2] = 0u;
        pa[3] = 0u;

        // Accumulate O [16, 128] = sum_t P[16, 8] @ V[8, 128] using 16 m16n8k16 tiles.
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            const int dc = j * 8 + group;
            const int r0 = tid * 2;
            const uint8_t vlo = (r0 < valid) ? static_cast<uint8_t>(sm_kv[warp][r0][dc].__x) : 0u;
            const uint8_t vhi = (r0 + 1 < valid) ? static_cast<uint8_t>(sm_kv[warp][r0 + 1][dc].__x) : 0u;
            const uint16_t vb0 = static_cast<uint16_t>(vlo) | (static_cast<uint16_t>(vhi) << 8);
            const uint32_t bf[2] = { mg6p_fp8x2_to_bf16x2(vb0), 0u };
            mg6p_mma_bf16(o_acc[j], pa, bf, o_acc[j]);
        }
        __syncwarp();
    }

    if (tid == 0) {
        sm_m[warp][group] = m0;
        sm_m[warp][group + 8] = m1;
        sm_l[warp][group] = l0;
        sm_l[warp][group + 8] = l1;
    }
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        const int dc = j * 8 + tid * 2;
        sm_o[warp][group][dc + 0] = o_acc[j][0];
        sm_o[warp][group][dc + 1] = o_acc[j][1];
        sm_o[warp][group + 8][dc + 0] = o_acc[j][2];
        sm_o[warp][group + 8][dc + 1] = o_acc[j][3];
    }
    __syncthreads();

    // All 4 warps reduce online softmax across warp=0..3 and apply optional sigmoid gate.
    for (int qh = warp; qh < 16; qh += 4) {
        float mg = -1e30f;
        #pragma unroll
        for (int w = 0; w < 4; ++w) mg = fmaxf(mg, sm_m[w][qh]);
        float ws[4];
        float lg = 0.f;
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            ws[w] = (sm_l[w][qh] > 0.f) ? expf(sm_m[w][qh] - mg) : 0.f;
            lg += sm_l[w][qh] * ws[w];
        }
        const float inv_l = (lg > 0.f) ? (1.0f / lg) : 0.f;
        const size_t ooff = (q_tok_off + qh) * 128 + lane * 4;
        float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
        const int d0 = lane * 4;
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            const float wt = ws[w];
            a0 += sm_o[w][qh][d0 + 0] * wt;
            a1 += sm_o[w][qh][d0 + 1] * wt;
            a2 += sm_o[w][qh][d0 + 2] * wt;
            a3 += sm_o[w][qh][d0 + 3] * wt;
        }
        a0 *= inv_l; a1 *= inv_l; a2 *= inv_l; a3 *= inv_l;
        if (gate) {
            const __nv_bfloat162* gp2 = reinterpret_cast<const __nv_bfloat162*>(gate + ooff);
            const float2 g0 = __bfloat1622float2(gp2[0]);
            const float2 g1 = __bfloat1622float2(gp2[1]);
            a0 *= (1.0f / (1.0f + expf(-g0.x)));
            a1 *= (1.0f / (1.0f + expf(-g0.y)));
            a2 *= (1.0f / (1.0f + expf(-g1.x)));
            a3 *= (1.0f / (1.0f + expf(-g1.y)));
        }
        __nv_bfloat162* op2 = reinterpret_cast<__nv_bfloat162*>(out + ooff);
        op2[0] = __floats2bfloat162_rn(a0, a1);
        op2[1] = __floats2bfloat162_rn(a2, a3);
    }
}

// High-throughput Q_TILE=8 Tensor-Core FP8-KV GQA-16:1 prefill Flash-Attention
// (8 warps share every K/V tile from SMEM -> 8x lower K/V bandwidth, zero sm_o,
// zero cross-warp online-softmax reduction, zero stack frame, 0/0 B spills).
// Grid: (B * HKV, ceil(S_q / 8)), Block: 256 threads (8 warps = 8 query tokens).
extern "C" __global__ __launch_bounds__(256, 2)
void muse_gqa16_prefill_tc_fp8_swa_q8(
    const __nv_bfloat16* __restrict__ q_raw,
    const __nv_fp8_e4m3* __restrict__ k_cache,
    const __nv_fp8_e4m3* __restrict__ v_cache,
    const __nv_bfloat16* __restrict__ gate,
    __nv_bfloat16* __restrict__ out,
    int B, int HKV, int S_q, int S_k, int window, int q_offset,
    int apply_qnorm, float sm_scale)
{
    const int b_kv = blockIdx.x;
    const int q_base = blockIdx.y << 3;
    if (b_kv >= B * HKV || q_base >= S_q) return;

    const int b = b_kv / HKV;
    const int hkv = b_kv - b * HKV;
    const int tid_all = threadIdx.x;
    const int warp = tid_all >> 5;
    const int lane = tid_all & 31;
    const int group = lane >> 2;
    const int tid = lane & 3;

    const int q_pos = q_base + warp;
    const bool q_active = (q_pos < S_q);
    const int abs_q = q_offset + q_pos;
    const int win_end = q_active ? min(S_k, abs_q + 1) : 0;
    const int win_start = (q_active && window > 0) ? max(0, win_end - window) : 0;

    // Union KV span across all active queries in this 8-token CTA tile.
    const int eff_q = min(8, S_q - q_base);
    const int u_end = min(S_k, q_offset + q_base + eff_q);
    const int u_first_end = min(S_k, q_offset + q_base + 1);
    const int u_start = (window > 0) ? max(0, u_first_end - window) : 0;
    if (u_end <= u_start) return;

    __shared__ __nv_bfloat16 sm_q[8][16][128];  // 32768 B
    __shared__ __nv_fp8_e4m3 sm_k[8][128];      //  1024 B
    __shared__ __nv_fp8_e4m3 sm_v[8][128];      //  1024 B

    // Each warp normalizes its own query token's 16 Q heads into sm_q[warp].
    const float q_mult = apply_qnorm ? (3.87f * sm_scale) : sm_scale;
    const size_t q_tok_off = (static_cast<size_t>(b) * S_q + (q_active ? q_pos : q_base)) * (HKV * 16) + hkv * 16;
    if (q_active) {
        #pragma unroll
        for (int qh = 0; qh < 16; ++qh) {
            const __nv_bfloat162* qp2 = reinterpret_cast<const __nv_bfloat162*>(
                q_raw + (q_tok_off + qh) * 128 + lane * 4);
            const float2 f0 = __bfloat1622float2(qp2[0]);
            const float2 f1 = __bfloat1622float2(qp2[1]);
            const float ss = (f0.x * f0.x + f0.y * f0.y) + (f1.x * f1.x + f1.y * f1.y);
            const float qinv = apply_qnorm
                ? (rsqrtf(mg6p_warp_sum(ss) * (1.0f / 128.0f) + 1e-5f) * q_mult)
                : q_mult;
            __nv_bfloat162* sq2 = reinterpret_cast<__nv_bfloat162*>(&sm_q[warp][qh][lane * 4]);
            sq2[0] = __floats2bfloat162_rn(f0.x * qinv, f0.y * qinv);
            sq2[1] = __floats2bfloat162_rn(f1.x * qinv, f1.y * qinv);
        }
    }

    const __nv_fp8_e4m3* k_base = k_cache + (static_cast<size_t>(b) * HKV + hkv) * S_k * 128;
    const __nv_fp8_e4m3* v_base = v_cache + (static_cast<size_t>(b) * HKV + hkv) * S_k * 128;

    float m0 = -1e30f, m1 = -1e30f, l0 = 0.f, l1 = 0.f;
    float o_acc[16][4];
    #pragma unroll
    for (int j = 0; j < 16; ++j) o_acc[j][0] = o_acc[j][1] = o_acc[j][2] = o_acc[j][3] = 0.f;

    // Cooperative K/V tile load mapping: 256 threads = 8 rows x 32 lanes (4 B/lane = 128 B/row).
    const int ld_r = warp;
    const int ld_c = lane << 2;

    for (int tb = u_start; tb < u_end; tb += 8) {
        const int kv_idx = tb + ld_r;
        uint32_t kw = 0u, vw = 0u;
        if (kv_idx < u_end) {
            const size_t goff = static_cast<size_t>(kv_idx) * 128 + ld_c;
            kw = __ldg(reinterpret_cast<const uint32_t*>(k_base + goff));
            vw = __ldg(reinterpret_cast<const uint32_t*>(v_base + goff));
        }
        *reinterpret_cast<uint32_t*>(&sm_k[ld_r][ld_c]) = kw;
        *reinterpret_cast<uint32_t*>(&sm_v[ld_r][ld_c]) = vw;
        __syncthreads();

        const bool tile_live = q_active && (tb < win_end) && (tb + 8 > win_start);
        if (tile_live) {
            float s_acc[4] = {0.f, 0.f, 0.f, 0.f};
            #pragma unroll
            for (int kt = 0; kt < 8; ++kt) {
                const int d0 = kt * 16 + tid * 2;
                const uint32_t a[4] = {
                    *reinterpret_cast<const uint32_t*>(&sm_q[warp][group][d0]),
                    *reinterpret_cast<const uint32_t*>(&sm_q[warp][group + 8][d0]),
                    *reinterpret_cast<const uint32_t*>(&sm_q[warp][group][d0 + 8]),
                    *reinterpret_cast<const uint32_t*>(&sm_q[warp][group + 8][d0 + 8]),
                };
                const uint16_t k0 = *reinterpret_cast<const uint16_t*>(&sm_k[group][d0]);
                const uint16_t k1 = *reinterpret_cast<const uint16_t*>(&sm_k[group][d0 + 8]);
                const uint32_t b_f[2] = { mg6p_fp8x2_to_bf16x2(k0), mg6p_fp8x2_to_bf16x2(k1) };
                mg6p_mma_bf16(s_acc, a, b_f, s_acc);
            }

            const int col0 = tb + tid * 2;
            const int col1 = col0 + 1;
            const bool v0 = (col0 >= win_start) && (col0 < win_end);
            const bool v1 = (col1 >= win_start) && (col1 < win_end);
            if (!v0) s_acc[0] = s_acc[2] = -1e30f;
            if (!v1) s_acc[1] = s_acc[3] = -1e30f;

            float rm0 = fmaxf(s_acc[0], s_acc[1]);
            float rm1 = fmaxf(s_acc[2], s_acc[3]);
            rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffffu, rm0, 1));
            rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffffu, rm0, 2));
            rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffffu, rm1, 1));
            rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffffu, rm1, 2));

            const float nm0 = fmaxf(m0, rm0);
            const float nm1 = fmaxf(m1, rm1);
            const float alpha0 = expf(m0 - nm0);
            const float alpha1 = expf(m1 - nm1);
            m0 = nm0; m1 = nm1;

            const float p0 = v0 ? expf(s_acc[0] - m0) : 0.f;
            const float p1 = v1 ? expf(s_acc[1] - m0) : 0.f;
            const float p2 = v0 ? expf(s_acc[2] - m1) : 0.f;
            const float p3 = v1 ? expf(s_acc[3] - m1) : 0.f;

            float rs0 = p0 + p1, rs1 = p2 + p3;
            rs0 += __shfl_xor_sync(0xffffffffu, rs0, 1);
            rs0 += __shfl_xor_sync(0xffffffffu, rs0, 2);
            rs1 += __shfl_xor_sync(0xffffffffu, rs1, 1);
            rs1 += __shfl_xor_sync(0xffffffffu, rs1, 2);
            l0 = l0 * alpha0 + rs0;
            l1 = l1 * alpha1 + rs1;

            #pragma unroll
            for (int j = 0; j < 16; ++j) {
                o_acc[j][0] *= alpha0; o_acc[j][1] *= alpha0;
                o_acc[j][2] *= alpha1; o_acc[j][3] *= alpha1;
            }

            const __nv_bfloat162 pf0 = __floats2bfloat162_rn(p0, p1);
            const __nv_bfloat162 pf1 = __floats2bfloat162_rn(p2, p3);
            const uint32_t pa[4] = {
                *reinterpret_cast<const uint32_t*>(&pf0),
                *reinterpret_cast<const uint32_t*>(&pf1),
                0u, 0u
            };
            const int r0 = tid * 2;
            const bool r0_ok = (tb + r0 >= win_start) && (tb + r0 < win_end);
            const bool r1_ok = (tb + r0 + 1 >= win_start) && (tb + r0 + 1 < win_end);
            #pragma unroll
            for (int j = 0; j < 16; ++j) {
                const int dc = j * 8 + group;
                const uint8_t vlo = r0_ok ? static_cast<uint8_t>(sm_v[r0][dc].__x) : 0u;
                const uint8_t vhi = r1_ok ? static_cast<uint8_t>(sm_v[r0 + 1][dc].__x) : 0u;
                const uint16_t vb0 = static_cast<uint16_t>(vlo) | (static_cast<uint16_t>(vhi) << 8);
                const uint32_t bf[2] = { mg6p_fp8x2_to_bf16x2(vb0), 0u };
                mg6p_mma_bf16(o_acc[j], pa, bf, o_acc[j]);
            }
        }
        __syncthreads();
    }

    if (!q_active) return;
    const float inv0 = (l0 > 0.f) ? (1.0f / l0) : 0.f;
    const float inv1 = (l1 > 0.f) ? (1.0f / l1) : 0.f;
    const size_t base0 = (q_tok_off + group) * 128;
    const size_t base1 = (q_tok_off + group + 8) * 128;
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        const int dc = j * 8 + tid * 2;
        float a0 = o_acc[j][0] * inv0;
        float a1 = o_acc[j][1] * inv0;
        float a2 = o_acc[j][2] * inv1;
        float a3 = o_acc[j][3] * inv1;
        if (gate) {
            const float2 g0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(gate + base0 + dc));
            const float2 g1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(gate + base1 + dc));
            a0 *= (1.0f / (1.0f + expf(-g0.x)));
            a1 *= (1.0f / (1.0f + expf(-g0.y)));
            a2 *= (1.0f / (1.0f + expf(-g1.x)));
            a3 *= (1.0f / (1.0f + expf(-g1.y)));
        }
        *reinterpret_cast<__nv_bfloat162*>(out + base0 + dc) = __floats2bfloat162_rn(a0, a1);
        *reinterpret_cast<__nv_bfloat162*>(out + base1 + dc) = __floats2bfloat162_rn(a2, a3);
    }
}
