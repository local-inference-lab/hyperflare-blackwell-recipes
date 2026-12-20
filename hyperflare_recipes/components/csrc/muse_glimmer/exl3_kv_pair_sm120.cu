// SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
// SPDX-License-Identifier: Apache-2.0
//
// Single-launch deterministic fused K+V EXL3 4.0 bpw MUL1 projection with
// inline Hadamard-128 * svh for narrow GQA projections (e.g. Muse-Glimmer
// K=6656, N=256 each) on SM120a (188 SMs) / SM121a.
//
// Why this matters on RTX PRO 6000 (SM120, 188 SMs):
//   Two separate b12x W4A16GemmKernel launches on N=256 emit only 4 CTAs/SM-wave
//   (2.1% SM utilization) and pay ~14.24 us EACH (55.8 GB/s, 3.3% of peak GDDR7)
//   plus two separate post_had128 launches (~31 us/layer, ~1.61 ms/step).
//   Fusing K+V and splitting K across SPLIT_K CTAs per 128-column Hadamard block
//   saturates all 188 SMs in ONE launch. Each CTA writes its partial [16, 128]
//   slice into a private FP32 slot, synchronizes with an exact PTX acq_rel
//   integer arrival counter (zero FP atomics), and the last CTA sums all slots
//   in ascending split order, resets the counter to 0 (no cudaMemset across
//   CUDA graph replays), runs fwht128_warp * svh, and writes BF16 K and V.

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>

__device__ __forceinline__ uint32_t mgkv_ld_cs_u32(const uint32_t* ptr) {
    uint32_t v;
    asm volatile("ld.global.cs.u32 %0, [%1];" : "=r"(v) : "l"(ptr));
    return v;
}

__device__ __forceinline__ half mgkv_mul1_bsum_centered_h(uint32_t state) {
    const uint32_t prod = (state & 0xFFFFu) * 0x83DCD12Du;
    uint32_t bsum;
    asm("dp4a.u32.u32 %0, %1, 0x01010101, 0;" : "=r"(bsum) : "r"(prod));
    return __short2half_rn(static_cast<short>(static_cast<int>(bsum) - 510));
}

__device__ __forceinline__ uint32_t mgkv_pack_h2(half lo, half hi) {
    const half2 p = __halves2half2(lo, hi);
    return *reinterpret_cast<const uint32_t*>(&p);
}

__device__ __forceinline__ void mgkv_mma_m16n8k16_f16(
    float d[4], const uint32_t a[4], const uint32_t b[2], const float c[4])
{
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
        : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(b[0]), "r"(b[1]),
          "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3]));
}

__device__ __forceinline__ void mgkv_fwht128_warp(float v[4]) {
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
    for (int i = 0; i < 4; ++i) v[i] *= kInvSqrt128;
}

__device__ __forceinline__ void mgkv_load_a_f16(
    uint32_t a[4], float& sx0, float& sx1,
    const half* __restrict__ x_rot, int eff_m, int K, int k_off, int g, int r)
{
    const int c0 = k_off + (r << 1);
    if (g < eff_m) {
        const half2 h0 = __ldg(reinterpret_cast<const half2*>(x_rot + static_cast<size_t>(g) * K + c0));
        const half2 h2 = __ldg(reinterpret_cast<const half2*>(x_rot + static_cast<size_t>(g) * K + c0 + 8));
        a[0] = *reinterpret_cast<const uint32_t*>(&h0);
        a[2] = *reinterpret_cast<const uint32_t*>(&h2);
        const float2 f0 = __half22float2(h0);
        const float2 f2 = __half22float2(h2);
        sx0 += f0.x + f0.y + f2.x + f2.y;
    } else {
        a[0] = 0u;
        a[2] = 0u;
    }
    if (g + 8 < eff_m) {
        const half2 h1 = __ldg(reinterpret_cast<const half2*>(x_rot + static_cast<size_t>(g + 8) * K + c0));
        const half2 h3 = __ldg(reinterpret_cast<const half2*>(x_rot + static_cast<size_t>(g + 8) * K + c0 + 8));
        a[1] = *reinterpret_cast<const uint32_t*>(&h1);
        a[3] = *reinterpret_cast<const uint32_t*>(&h3);
        const float2 f1 = __half22float2(h1);
        const float2 f3 = __half22float2(h3);
        sx1 += f1.x + f1.y + f3.x + f3.y;
    } else {
        a[1] = 0u;
        a[3] = 0u;
    }
}

__device__ __forceinline__ uint32_t mgkv_atomic_inc_acq_rel(uint32_t* addr) {
    uint32_t old;
    asm volatile("atom.global.acq_rel.gpu.add.u32 %0, [%1], 1;"
                 : "=r"(old) : "l"(addr) : "memory");
    return old;
}

__device__ __forceinline__ float4 mgkv_ld_global_cg_f4(const float* ptr) {
    float4 v;
    asm volatile("ld.global.cg.v4.f32 {%0,%1,%2,%3}, [%4];"
                 : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
                 : "l"(ptr));
    return v;
}

__device__ __forceinline__ void mgkv_store_release_u32(uint32_t* addr, uint32_t val) {
    asm volatile("st.global.release.gpu.u32 [%0], %1;"
                 :: "l"(addr), "r"(val) : "memory");
}

// Grid: (split_k, 2 * (N / 128), ceil(M / 16))
// Block: 256 threads (8 warps, 1 warp per [16,16] n_tile inside a 128-col Hadamard block)
// c_tmp: FP32 [ceil(M/16), 2 * (N/128), split_k, 16, 128] (private per split)
// done_ctr: uint32 [ceil(M/16), 2 * (N/128)] initialized to 0 once before first call.
extern "C" __global__ __launch_bounds__(256, 3)
void exl3_kv_pair_k4_1launch_had128(
    const half* __restrict__ x_rot_k,
    const half* __restrict__ x_rot_v,
    const uint16_t* __restrict__ k_trellis,
    const uint16_t* __restrict__ v_trellis,
    const half* __restrict__ k_svh,
    const half* __restrict__ v_svh,
    float* __restrict__ c_tmp,
    uint32_t* __restrict__ done_ctr,
    __nv_bfloat16* __restrict__ k_out,
    __nv_bfloat16* __restrict__ v_out,
    int M, int K, int N, int split_k)
{
    const int sp = blockIdx.x;
    const int group_id = blockIdx.y;   // 0..n_groups-1 (K groups) then n_groups..2*n_groups-1 (V groups)
    const int m_blk = blockIdx.z;
    const int m_base = m_blk << 4;
    const int n_groups = N >> 7;
    if (m_base >= M || group_id >= (n_groups << 1) || sp >= split_k) return;

    const bool is_v = (group_id >= n_groups);
    const int n_blk = is_v ? (group_id - n_groups) : group_id;
    const uint16_t* trellis = is_v ? v_trellis : k_trellis;
    const half* svh = is_v ? v_svh : k_svh;
    __nv_bfloat16* out_bf16 = is_v ? v_out : k_out;

    const int eff_m = min(16, M - m_base);
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int r = lane & 3;
    const int prev_lane = (lane - 1) & 31;
    const int n_tile = (n_blk << 3) + warp;
    const int k_tiles = K >> 4;
    const int n_tiles = N >> 4;

    const int kt_per = (k_tiles + split_k - 1) / split_k;
    const int kt_begin = sp * kt_per;
    const int kt_end = min(k_tiles, kt_begin + kt_per);

    const half* x_base = (is_v ? x_rot_v : x_rot_k) + static_cast<size_t>(m_base) * K;
    const uint32_t* t_base = reinterpret_cast<const uint32_t*>(trellis);
    const size_t kt_stride = static_cast<size_t>(n_tiles) * 32;
    const uint32_t* lp = t_base + (static_cast<size_t>(kt_begin) * n_tiles + n_tile) * 32 + lane;

    float d_lo[4] = {0.f, 0.f, 0.f, 0.f};
    float d_hi[4] = {0.f, 0.f, 0.f, 0.f};
    float sx0 = 0.f, sx1 = 0.f;

    uint32_t w_pref = (kt_begin < kt_end) ? mgkv_ld_cs_u32(lp) : 0u;
    for (int kt = kt_begin; kt < kt_end; ++kt) {
        const uint32_t w_cur = w_pref;
        if (kt + 1 < kt_end) {
            lp += kt_stride;
            w_pref = mgkv_ld_cs_u32(lp);
        }
        const uint32_t w_prev = __shfl_sync(0xffffffffu, w_cur, prev_lane);
        const uint32_t w_lo = __funnelshift_r(w_cur, w_prev, 16);

        uint32_t a[4];
        mgkv_load_a_f16(a, sx0, sx1, x_base, eff_m, K, kt << 4, g, r);

        const uint32_t b_lo[2] = {
            mgkv_pack_h2(mgkv_mul1_bsum_centered_h(w_lo >> 12), mgkv_mul1_bsum_centered_h(w_lo >> 8)),
            mgkv_pack_h2(mgkv_mul1_bsum_centered_h(w_lo >> 4),  mgkv_mul1_bsum_centered_h(w_lo)),
        };
        const uint32_t b_hi[2] = {
            mgkv_pack_h2(mgkv_mul1_bsum_centered_h(w_cur >> 12), mgkv_mul1_bsum_centered_h(w_cur >> 8)),
            mgkv_pack_h2(mgkv_mul1_bsum_centered_h(w_cur >> 4),  mgkv_mul1_bsum_centered_h(w_cur)),
        };
        mgkv_mma_m16n8k16_f16(d_lo, a, b_lo, d_lo);
        mgkv_mma_m16n8k16_f16(d_hi, a, b_hi, d_hi);
    }

    sx0 += __shfl_xor_sync(0xffffffffu, sx0, 1);
    sx0 += __shfl_xor_sync(0xffffffffu, sx0, 2);
    sx1 += __shfl_xor_sync(0xffffffffu, sx1, 1);
    sx1 += __shfl_xor_sync(0xffffffffu, sx1, 2);

    constexpr float kInv = 0.00676727294921875f;
    constexpr float kBiasCentered = 510.0f * kInv - 3.453125f;
    const float b0 = sx0 * kBiasCentered;
    const float b1 = sx1 * kBiasCentered;

    // Write this split's partial directly to its private L2-hot slot (no sm_out needed!).
    const size_t total_groups = static_cast<size_t>(n_groups << 1);
    const size_t ctr_idx = static_cast<size_t>(m_blk) * total_groups + group_id;
    float* slot_base = c_tmp + (ctr_idx * split_k + sp) * (16 * 128);
    const int col_lo = (warp << 4) + (r << 1);
    const int col_hi = col_lo + 8;

    if (g < eff_m) {
        slot_base[g * 128 + col_lo + 0] = d_lo[0] * kInv + b0;
        slot_base[g * 128 + col_lo + 1] = d_lo[1] * kInv + b0;
        slot_base[g * 128 + col_hi + 0] = d_hi[0] * kInv + b0;
        slot_base[g * 128 + col_hi + 1] = d_hi[1] * kInv + b0;
    }
    if (g + 8 < eff_m) {
        slot_base[(g + 8) * 128 + col_lo + 0] = d_lo[2] * kInv + b1;
        slot_base[(g + 8) * 128 + col_lo + 1] = d_lo[3] * kInv + b1;
        slot_base[(g + 8) * 128 + col_hi + 0] = d_hi[2] * kInv + b1;
        slot_base[(g + 8) * 128 + col_hi + 1] = d_hi[3] * kInv + b1;
    }

    // Ensure all 8 warps finished storing their columns to L2 before publishing arrival.
    __syncthreads();
    __shared__ int s_is_last;
    if (tid == 0) {
        asm volatile("fence.acq_rel.gpu;" ::: "memory");
        const uint32_t old = mgkv_atomic_inc_acq_rel(done_ctr + ctr_idx);
        s_is_last = (old == static_cast<uint32_t>(split_k - 1)) ? 1 : 0;
    }
    __syncthreads();
    if (!s_is_last) return;

    // Acquire all arriving CTAs' L2 writes across the entire block, then read c_tmp
    // with .cg (bypassing L1 so sequential layers sharing c_tmp never read stale lines).
    asm volatile("fence.acq_rel.gpu;" ::: "memory");
    float* grp_base = c_tmp + ctr_idx * split_k * (16 * 128);
    const int col_local = lane << 2;
    const int col_global = (n_blk << 7) + col_local;
    const uint2 sr = *reinterpret_cast<const uint2*>(svh + col_global);
    const half* sh = reinterpret_cast<const half*>(&sr);
    const float sf[4] = {
        __half2float(sh[0]), __half2float(sh[1]), __half2float(sh[2]), __half2float(sh[3])
    };

    for (int mr = warp; mr < eff_m; mr += 8) {
        float v[4] = {0.f, 0.f, 0.f, 0.f};
        for (int s = 0; s < split_k; ++s) {
            const float4 p = mgkv_ld_global_cg_f4(grp_base + (s * 16 + mr) * 128 + col_local);
            v[0] += p.x;
            v[1] += p.y;
            v[2] += p.z;
            v[3] += p.w;
        }
        mgkv_fwht128_warp(v);
        __nv_bfloat16 ob[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) ob[i] = __float2bfloat16(v[i] * sf[i]);
        const size_t ooff = static_cast<size_t>(m_base + mr) * N + col_global;
        *reinterpret_cast<uint2*>(out_bf16 + ooff) = *reinterpret_cast<const uint2*>(ob);
    }
    __syncthreads();
    if (tid == 0) {
        mgkv_store_release_u32(done_ctr + ctr_idx, 0u);
    }
}

extern "C" int launch_exl3_kv_pair_k4_1launch_had128(
    const void* x_rot_k,
    const void* x_rot_v,
    const void* k_trellis,
    const void* v_trellis,
    const void* k_svh,
    const void* v_svh,
    void* c_tmp,
    void* done_ctr,
    void* k_out,
    void* v_out,
    int M, int K, int N, int split_k,
    void* stream)
{
    if (!x_rot_k || !x_rot_v || !k_trellis || !v_trellis || !k_svh || !v_svh || !c_tmp || !done_ctr || !k_out || !v_out) return 1;
    if (M <= 0 || K <= 0 || N <= 0 || (K & 15) != 0 || (N & 127) != 0) return 2;
    if (split_k <= 0 || split_k > (K >> 4)) return 3;
    const int n_groups = N >> 7;
    const int m_blks = (M + 15) >> 4;
    dim3 grid(split_k, n_groups << 1, m_blks);
    exl3_kv_pair_k4_1launch_had128<<<grid, 256, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<const half*>(x_rot_k),
        reinterpret_cast<const half*>(x_rot_v),
        reinterpret_cast<const uint16_t*>(k_trellis),
        reinterpret_cast<const uint16_t*>(v_trellis),
        reinterpret_cast<const half*>(k_svh),
        reinterpret_cast<const half*>(v_svh),
        reinterpret_cast<float*>(c_tmp),
        reinterpret_cast<uint32_t*>(done_ctr),
        reinterpret_cast<__nv_bfloat16*>(k_out),
        reinterpret_cast<__nv_bfloat16*>(v_out),
        M, K, N, split_k);
    return cudaPeekAtLastError() == cudaSuccess ? 0 : 4;
}

// Atomic-free 2-stage deterministic fused K+V EXL3 4.0 bpw MUL1 projection with
// inline Hadamard-128 * svh. Removes all cross-CTA atomic counters and persistent
// zero-initialization requirements across serialized CUDA graph exports/loads.
// Stage 1 Grid: (split_k, 2 * (N / 128), ceil(M / 16)), Block: 256 threads
// Stage 2 Grid: (2 * (N / 128), ceil(M / 16)), Block: 256 threads (8 warps)
extern "C" __global__ __launch_bounds__(256, 3)
void exl3_kv_pair_k4_stage1(
    const half* __restrict__ x_rot_k,
    const half* __restrict__ x_rot_v,
    const uint16_t* __restrict__ k_trellis,
    const uint16_t* __restrict__ v_trellis,
    float* __restrict__ c_tmp,
    int M, int K, int N, int split_k)
{
    const int sp = blockIdx.x;
    const int group_id = blockIdx.y;
    const int m_blk = blockIdx.z;
    const int m_base = m_blk << 4;
    const int n_groups = N >> 7;
    if (m_base >= M || group_id >= (n_groups << 1) || sp >= split_k) return;

    const bool is_v = (group_id >= n_groups);
    const int n_blk = is_v ? (group_id - n_groups) : group_id;
    const uint16_t* trellis = is_v ? v_trellis : k_trellis;

    const int eff_m = min(16, M - m_base);
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int r = lane & 3;
    const int prev_lane = (lane - 1) & 31;
    const int n_tile = (n_blk << 3) + warp;
    const int k_tiles = K >> 4;
    const int n_tiles = N >> 4;

    const int kt_per = (k_tiles + split_k - 1) / split_k;
    const int kt_begin = sp * kt_per;
    const int kt_end = min(k_tiles, kt_begin + kt_per);

    const half* x_base = (is_v ? x_rot_v : x_rot_k) + static_cast<size_t>(m_base) * K;
    const uint32_t* t_base = reinterpret_cast<const uint32_t*>(trellis);
    const size_t kt_stride = static_cast<size_t>(n_tiles) * 32;
    const uint32_t* lp = t_base + (static_cast<size_t>(kt_begin) * n_tiles + n_tile) * 32 + lane;

    float d_lo[4] = {0.f, 0.f, 0.f, 0.f};
    float d_hi[4] = {0.f, 0.f, 0.f, 0.f};
    float sx0 = 0.f, sx1 = 0.f;

    uint32_t w_pref = (kt_begin < kt_end) ? mgkv_ld_cs_u32(lp) : 0u;
    for (int kt = kt_begin; kt < kt_end; ++kt) {
        const uint32_t w_cur = w_pref;
        if (kt + 1 < kt_end) {
            lp += kt_stride;
            w_pref = mgkv_ld_cs_u32(lp);
        }
        const uint32_t w_prev = __shfl_sync(0xffffffffu, w_cur, prev_lane);
        const uint32_t w_lo = __funnelshift_r(w_cur, w_prev, 16);

        uint32_t a[4];
        mgkv_load_a_f16(a, sx0, sx1, x_base, eff_m, K, kt << 4, g, r);

        const uint32_t b_lo[2] = {
            mgkv_pack_h2(mgkv_mul1_bsum_centered_h(w_lo >> 12), mgkv_mul1_bsum_centered_h(w_lo >> 8)),
            mgkv_pack_h2(mgkv_mul1_bsum_centered_h(w_lo >> 4),  mgkv_mul1_bsum_centered_h(w_lo)),
        };
        const uint32_t b_hi[2] = {
            mgkv_pack_h2(mgkv_mul1_bsum_centered_h(w_cur >> 12), mgkv_mul1_bsum_centered_h(w_cur >> 8)),
            mgkv_pack_h2(mgkv_mul1_bsum_centered_h(w_cur >> 4),  mgkv_mul1_bsum_centered_h(w_cur)),
        };
        mgkv_mma_m16n8k16_f16(d_lo, a, b_lo, d_lo);
        mgkv_mma_m16n8k16_f16(d_hi, a, b_hi, d_hi);
    }

    sx0 += __shfl_xor_sync(0xffffffffu, sx0, 1);
    sx0 += __shfl_xor_sync(0xffffffffu, sx0, 2);
    sx1 += __shfl_xor_sync(0xffffffffu, sx1, 1);
    sx1 += __shfl_xor_sync(0xffffffffu, sx1, 2);

    constexpr float kInv = 0.00676727294921875f;
    constexpr float kBiasCentered = 510.0f * kInv - 3.453125f;
    const float b0 = sx0 * kBiasCentered;
    const float b1 = sx1 * kBiasCentered;

    const size_t total_groups = static_cast<size_t>(n_groups << 1);
    const size_t grp_idx = static_cast<size_t>(m_blk) * total_groups + group_id;
    float* slot_base = c_tmp + (grp_idx * split_k + sp) * (16 * 128);
    const int col_lo = (warp << 4) + (r << 1);
    const int col_hi = col_lo + 8;

    if (g < eff_m) {
        slot_base[g * 128 + col_lo + 0] = d_lo[0] * kInv + b0;
        slot_base[g * 128 + col_lo + 1] = d_lo[1] * kInv + b0;
        slot_base[g * 128 + col_hi + 0] = d_hi[0] * kInv + b0;
        slot_base[g * 128 + col_hi + 1] = d_hi[1] * kInv + b0;
    }
    if (g + 8 < eff_m) {
        slot_base[(g + 8) * 128 + col_lo + 0] = d_lo[2] * kInv + b1;
        slot_base[(g + 8) * 128 + col_lo + 1] = d_lo[3] * kInv + b1;
        slot_base[(g + 8) * 128 + col_hi + 0] = d_hi[2] * kInv + b1;
        slot_base[(g + 8) * 128 + col_hi + 1] = d_hi[3] * kInv + b1;
    }
}

extern "C" __global__ __launch_bounds__(256, 4)
void exl3_kv_pair_k4_reduce_had128(
    const float* __restrict__ c_tmp,
    const half* __restrict__ k_svh,
    const half* __restrict__ v_svh,
    __nv_bfloat16* __restrict__ k_out,
    __nv_bfloat16* __restrict__ v_out,
    int M, int N, int split_k)
{
    const int group_id = blockIdx.x;
    const int m_blk = blockIdx.y;
    const int m_base = m_blk << 4;
    const int n_groups = N >> 7;
    if (m_base >= M || group_id >= (n_groups << 1)) return;

    const bool is_v = (group_id >= n_groups);
    const int n_blk = is_v ? (group_id - n_groups) : group_id;
    const half* svh = is_v ? v_svh : k_svh;
    __nv_bfloat16* out_bf16 = is_v ? v_out : k_out;

    const int eff_m = min(16, M - m_base);
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;

    const size_t total_groups = static_cast<size_t>(n_groups << 1);
    const size_t grp_idx = static_cast<size_t>(m_blk) * total_groups + group_id;
    const float* grp_base = c_tmp + grp_idx * split_k * (16 * 128);
    const int col_local = lane << 2;
    const int col_global = (n_blk << 7) + col_local;
    const uint2 sr = *reinterpret_cast<const uint2*>(svh + col_global);
    const half* sh = reinterpret_cast<const half*>(&sr);
    const float sf[4] = {
        __half2float(sh[0]), __half2float(sh[1]), __half2float(sh[2]), __half2float(sh[3])
    };

    for (int mr = warp; mr < eff_m; mr += 8) {
        float v[4] = {0.f, 0.f, 0.f, 0.f};
        for (int s = 0; s < split_k; ++s) {
            const float4 p = *reinterpret_cast<const float4*>(grp_base + (s * 16 + mr) * 128 + col_local);
            v[0] += p.x;
            v[1] += p.y;
            v[2] += p.z;
            v[3] += p.w;
        }
        mgkv_fwht128_warp(v);
        __nv_bfloat16 ob[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) ob[i] = __float2bfloat16(v[i] * sf[i]);
        const size_t ooff = static_cast<size_t>(m_base + mr) * N + col_global;
        *reinterpret_cast<uint2*>(out_bf16 + ooff) = *reinterpret_cast<const uint2*>(ob);
    }
}

extern "C" int launch_exl3_kv_pair_k4_2stage_had128(
    const void* x_rot_k,
    const void* x_rot_v,
    const void* k_trellis,
    const void* v_trellis,
    const void* k_svh,
    const void* v_svh,
    void* c_tmp,
    void* k_out,
    void* v_out,
    int M, int K, int N, int split_k,
    void* stream)
{
    if (!x_rot_k || !x_rot_v || !k_trellis || !v_trellis || !k_svh || !v_svh || !c_tmp || !k_out || !v_out) return 1;
    if (M <= 0 || K <= 0 || N <= 0 || (K & 15) != 0 || (N & 127) != 0) return 2;
    if (split_k <= 0 || split_k > (K >> 4)) return 3;
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
    const int n_groups = N >> 7;
    const int m_blks = (M + 15) >> 4;
    exl3_kv_pair_k4_stage1<<<dim3(split_k, n_groups << 1, m_blks), 256, 0, st>>>(
        reinterpret_cast<const half*>(x_rot_k),
        reinterpret_cast<const half*>(x_rot_v),
        reinterpret_cast<const uint16_t*>(k_trellis),
        reinterpret_cast<const uint16_t*>(v_trellis),
        reinterpret_cast<float*>(c_tmp),
        M, K, N, split_k);
    exl3_kv_pair_k4_reduce_had128<<<dim3(n_groups << 1, m_blks), 256, 0, st>>>(
        reinterpret_cast<const float*>(c_tmp),
        reinterpret_cast<const half*>(k_svh),
        reinterpret_cast<const half*>(v_svh),
        reinterpret_cast<__nv_bfloat16*>(k_out),
        reinterpret_cast<__nv_bfloat16*>(v_out),
        M, N, split_k);
    return cudaPeekAtLastError() == cudaSuccess ? 0 : 4;
}

__device__ __forceinline__ uint4 mgkv_ld_cs_u4(const uint4* ptr) {
    uint4 v;
    asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(ptr));
    return v;
}

template <int HALF_BITS, int J>
__device__ __forceinline__ uint32_t mgkv_read_state(
    const uint32_t* __restrict__ sm_warp, int lane)
{
    constexpr int WIDTH_U32 = 4 * HALF_BITS;
    const int idx = lane * 8 + J;
    int end_bit;
    if constexpr ((HALF_BITS & 1) == 1) {
        constexpr int ka = HALF_BITS / 2;
        const int pair = idx >> 1;
        end_bit = ((idx & 1) == 0 ? (pair * HALF_BITS + ka) : ((pair + 1) * HALF_BITS))
                  + 128 * HALF_BITS;
    } else {
        constexpr int bits = HALF_BITS / 2;
        end_bit = (idx + 257) * bits;
    }
    const int start_bit = end_bit - 16;
    const int lw_raw = (end_bit - 1) >> 5;
    const int fw_raw = start_bit >> 5;
    const int fw = (fw_raw >= WIDTH_U32) ? (fw_raw - WIDTH_U32) : fw_raw;
    const int lw = (lw_raw >= WIDTH_U32) ? (lw_raw - WIDTH_U32) : lw_raw;
    const int sh = (lw_raw << 5) + 32 - end_bit;
    return __funnelshift_r(sm_warp[lw], sm_warp[fw], sh);
}

// Generic EXL3 MUL1 (3.0 / 3.5 / 5.0 / 6.0 bpw) atomic-free 2-stage fused K+V
// stage 1. Shares exl3_kv_pair_k4_reduce_had128 for stage 2 reduction + Had128.
template <int HALF_BITS>
__device__ __forceinline__ void exl3_kv_pair_hb_stage1_impl(
    const half* __restrict__ x_rot_k,
    const half* __restrict__ x_rot_v,
    const uint16_t* __restrict__ k_trellis,
    const uint16_t* __restrict__ v_trellis,
    float* __restrict__ c_tmp,
    int M, int K, int N, int split_k)
{
    constexpr int WIDTH_U32 = 4 * HALF_BITS;
    constexpr int V4_WORDS = WIDTH_U32 / 4;
    const int sp = blockIdx.x;
    const int group_id = blockIdx.y;
    const int m_blk = blockIdx.z;
    const int m_base = m_blk << 4;
    const int n_groups = N >> 7;
    if (m_base >= M || group_id >= (n_groups << 1) || sp >= split_k) return;

    const bool is_v = (group_id >= n_groups);
    const int n_blk = is_v ? (group_id - n_groups) : group_id;
    const uint16_t* trellis = is_v ? v_trellis : k_trellis;

    const int eff_m = min(16, M - m_base);
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int r = lane & 3;
    const int n_tile = (n_blk << 3) + warp;
    const int k_tiles = K >> 4;
    const int n_tiles = N >> 4;

    const int kt_per = (k_tiles + split_k - 1) / split_k;
    const int kt_begin = sp * kt_per;
    const int kt_end = min(k_tiles, kt_begin + kt_per);

    __shared__ uint32_t sm_t[8][WIDTH_U32];
    uint32_t* sm_w = sm_t[warp];

    const half* x_base = (is_v ? x_rot_v : x_rot_k) + static_cast<size_t>(m_base) * K;
    const uint32_t* t_base = reinterpret_cast<const uint32_t*>(trellis);
    const size_t kt_stride = static_cast<size_t>(n_tiles) * WIDTH_U32;
    const uint32_t* tile_ptr = t_base + static_cast<size_t>(n_tile) * WIDTH_U32;

    float d_lo[4] = {0.f, 0.f, 0.f, 0.f};
    float d_hi[4] = {0.f, 0.f, 0.f, 0.f};
    float sx0 = 0.f, sx1 = 0.f;

    for (int kt = kt_begin; kt < kt_end; ++kt) {
        const uint32_t* p = tile_ptr + static_cast<size_t>(kt) * kt_stride;
        if (lane < V4_WORDS) {
            reinterpret_cast<uint4*>(sm_w)[lane] = mgkv_ld_cs_u4(reinterpret_cast<const uint4*>(p) + lane);
        }
        __syncwarp();
        uint32_t a[4];
        mgkv_load_a_f16(a, sx0, sx1, x_base, eff_m, K, kt << 4, g, r);

        const uint32_t b_lo[2] = {
            mgkv_pack_h2(mgkv_mul1_bsum_centered_h(mgkv_read_state<HALF_BITS, 0>(sm_w, lane)),
                         mgkv_mul1_bsum_centered_h(mgkv_read_state<HALF_BITS, 1>(sm_w, lane))),
            mgkv_pack_h2(mgkv_mul1_bsum_centered_h(mgkv_read_state<HALF_BITS, 2>(sm_w, lane)),
                         mgkv_mul1_bsum_centered_h(mgkv_read_state<HALF_BITS, 3>(sm_w, lane))),
        };
        const uint32_t b_hi[2] = {
            mgkv_pack_h2(mgkv_mul1_bsum_centered_h(mgkv_read_state<HALF_BITS, 4>(sm_w, lane)),
                         mgkv_mul1_bsum_centered_h(mgkv_read_state<HALF_BITS, 5>(sm_w, lane))),
            mgkv_pack_h2(mgkv_mul1_bsum_centered_h(mgkv_read_state<HALF_BITS, 6>(sm_w, lane)),
                         mgkv_mul1_bsum_centered_h(mgkv_read_state<HALF_BITS, 7>(sm_w, lane))),
        };
        mgkv_mma_m16n8k16_f16(d_lo, a, b_lo, d_lo);
        mgkv_mma_m16n8k16_f16(d_hi, a, b_hi, d_hi);
        __syncwarp();
    }

    sx0 += __shfl_xor_sync(0xffffffffu, sx0, 1);
    sx0 += __shfl_xor_sync(0xffffffffu, sx0, 2);
    sx1 += __shfl_xor_sync(0xffffffffu, sx1, 1);
    sx1 += __shfl_xor_sync(0xffffffffu, sx1, 2);

    constexpr float kInv = 0.00676727294921875f;
    constexpr float kBiasCentered = 510.0f * kInv - 3.453125f;
    const float b0 = sx0 * kBiasCentered;
    const float b1 = sx1 * kBiasCentered;

    const size_t total_groups = static_cast<size_t>(n_groups << 1);
    const size_t grp_idx = static_cast<size_t>(m_blk) * total_groups + group_id;
    float* slot_base = c_tmp + (grp_idx * split_k + sp) * (16 * 128);
    const int col_lo = (warp << 4) + (r << 1);
    const int col_hi = col_lo + 8;

    if (g < eff_m) {
        slot_base[g * 128 + col_lo + 0] = d_lo[0] * kInv + b0;
        slot_base[g * 128 + col_lo + 1] = d_lo[1] * kInv + b0;
        slot_base[g * 128 + col_hi + 0] = d_hi[0] * kInv + b0;
        slot_base[g * 128 + col_hi + 1] = d_hi[1] * kInv + b0;
    }
    if (g + 8 < eff_m) {
        slot_base[(g + 8) * 128 + col_lo + 0] = d_lo[2] * kInv + b1;
        slot_base[(g + 8) * 128 + col_lo + 1] = d_lo[3] * kInv + b1;
        slot_base[(g + 8) * 128 + col_hi + 0] = d_hi[2] * kInv + b1;
        slot_base[(g + 8) * 128 + col_hi + 1] = d_hi[3] * kInv + b1;
    }
}

extern "C" __global__ __launch_bounds__(256, 3)
void exl3_kv_pair_k3_stage1(
    const half* __restrict__ x_rot_k, const half* __restrict__ x_rot_v,
    const uint16_t* __restrict__ k_trellis, const uint16_t* __restrict__ v_trellis,
    float* __restrict__ c_tmp, int M, int K, int N, int split_k)
{
    exl3_kv_pair_hb_stage1_impl<6>(x_rot_k, x_rot_v, k_trellis, v_trellis, c_tmp, M, K, N, split_k);
}

extern "C" __global__ __launch_bounds__(256, 3)
void exl3_kv_pair_k3p5_stage1(
    const half* __restrict__ x_rot_k, const half* __restrict__ x_rot_v,
    const uint16_t* __restrict__ k_trellis, const uint16_t* __restrict__ v_trellis,
    float* __restrict__ c_tmp, int M, int K, int N, int split_k)
{
    exl3_kv_pair_hb_stage1_impl<7>(x_rot_k, x_rot_v, k_trellis, v_trellis, c_tmp, M, K, N, split_k);
}

extern "C" __global__ __launch_bounds__(256, 3)
void exl3_kv_pair_k5_stage1(
    const half* __restrict__ x_rot_k, const half* __restrict__ x_rot_v,
    const uint16_t* __restrict__ k_trellis, const uint16_t* __restrict__ v_trellis,
    float* __restrict__ c_tmp, int M, int K, int N, int split_k)
{
    exl3_kv_pair_hb_stage1_impl<10>(x_rot_k, x_rot_v, k_trellis, v_trellis, c_tmp, M, K, N, split_k);
}

extern "C" __global__ __launch_bounds__(256, 3)
void exl3_kv_pair_k6_stage1(
    const half* __restrict__ x_rot_k, const half* __restrict__ x_rot_v,
    const uint16_t* __restrict__ k_trellis, const uint16_t* __restrict__ v_trellis,
    float* __restrict__ c_tmp, int M, int K, int N, int split_k)
{
    exl3_kv_pair_hb_stage1_impl<12>(x_rot_k, x_rot_v, k_trellis, v_trellis, c_tmp, M, K, N, split_k);
}

extern "C" int launch_exl3_kv_pair_2stage_had128(
    const void* x_rot_k,
    const void* x_rot_v,
    const void* k_trellis,
    const void* v_trellis,
    const void* k_svh,
    const void* v_svh,
    void* c_tmp,
    void* k_out,
    void* v_out,
    int M, int K, int N, int half_bits, int split_k,
    void* stream)
{
    if (!x_rot_k || !x_rot_v || !k_trellis || !v_trellis || !k_svh || !v_svh || !c_tmp || !k_out || !v_out) return 1;
    if (M <= 0 || K <= 0 || N <= 0 || (K & 15) != 0 || (N & 127) != 0) return 2;
    if (split_k <= 0 || split_k > (K >> 4)) return 3;
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
    const int n_groups = N >> 7;
    const int m_blks = (M + 15) >> 4;
    const dim3 g1(split_k, n_groups << 1, m_blks);
    const half* xk = reinterpret_cast<const half*>(x_rot_k);
    const half* xv = reinterpret_cast<const half*>(x_rot_v);
    const uint16_t* kt = reinterpret_cast<const uint16_t*>(k_trellis);
    const uint16_t* vt = reinterpret_cast<const uint16_t*>(v_trellis);
    float* tmp = reinterpret_cast<float*>(c_tmp);
    switch (half_bits) {
        case 6:  exl3_kv_pair_k3_stage1<<<g1, 256, 0, st>>>(xk, xv, kt, vt, tmp, M, K, N, split_k); break;
        case 7:  exl3_kv_pair_k3p5_stage1<<<g1, 256, 0, st>>>(xk, xv, kt, vt, tmp, M, K, N, split_k); break;
        case 8:  exl3_kv_pair_k4_stage1<<<g1, 256, 0, st>>>(xk, xv, kt, vt, tmp, M, K, N, split_k); break;
        case 10: exl3_kv_pair_k5_stage1<<<g1, 256, 0, st>>>(xk, xv, kt, vt, tmp, M, K, N, split_k); break;
        case 12: exl3_kv_pair_k6_stage1<<<g1, 256, 0, st>>>(xk, xv, kt, vt, tmp, M, K, N, split_k); break;
        default: return 5;
    }
    exl3_kv_pair_k4_reduce_had128<<<dim3(n_groups << 1, m_blks), 256, 0, st>>>(
        tmp,
        reinterpret_cast<const half*>(k_svh),
        reinterpret_cast<const half*>(v_svh),
        reinterpret_cast<__nv_bfloat16*>(k_out),
        reinterpret_cast<__nv_bfloat16*>(v_out),
        M, N, split_k);
    return cudaPeekAtLastError() == cudaSuccess ? 0 : 4;
}
