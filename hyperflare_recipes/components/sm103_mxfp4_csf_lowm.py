# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""SM103 zero-permute low-M W4A8-CSF MoE and fused unpermute+RMSNorm CUDA kernels.

Provides two CUDA-graph-capturable SM103 (GB300) extensions compiled via
``torch.utils.cpp_extension.load_inline``:

1. **Zero-permute low-M W4A8-CSF MoE** (``run_lowm_mxfp4_csf_moe``):
   Executes ``FC1 (MXFP8 x MXFP4-CSF -> ClampedReLU2 -> MXFP8)`` followed by
   split-K ``FC2 (MXFP8 x MXFP4-CSF -> weighted FP32 accumulate)`` and
   ``finalize`` (with optional fused ``routed_expert_norm`` RMSNorm) directly
   from ``topk_ids`` and ``topk_weights``. Eliminates ``flashinfer_moe_sort``,
   standalone output ``Memset``, and empty-row MMA tile padding for low token
   counts (``M <= 8``).

2. **Fused deterministic unpermute + RMSNorm** (``moe_unpermute_rmsnorm`` and
   ``rmsnorm_bf16_inplace``):
   Combines weighted reduction of unfused FC2 rows with ``routed_expert_norm``
   RMSNorm in a single vectorized launch with Programmatic Dependent Launch
   (PDL) support.
"""

from __future__ import annotations

from functools import cache

import torch
from torch.utils.cpp_extension import load_inline


_CUDA_SOURCE = r"""
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp4.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <torch/extension.h>

#include <cstdint>
#include <cmath>

namespace {

// ---------------------------------------------------------------------------
// Low-level SM103 (Blackwell) PTX helpers
// ---------------------------------------------------------------------------

static __device__ __forceinline__ void pdl_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}

static __device__ __forceinline__ void pdl_launch_dependents() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}

static __device__ __forceinline__ float ue8m0_to_float(uint8_t e) {
    uint32_t bits = static_cast<uint32_t>(e) << 23;
    return __uint_as_float(bits);
}

static __device__ __forceinline__ uint32_t pack_four_scales_splat(
    uint32_t base_splat,
    uint32_t mask4
) {
    uint32_t bits =
        (mask4 & 1u) |
        ((mask4 & 2u) << 7) |
        ((mask4 & 4u) << 14) |
        ((mask4 & 8u) << 21);
    return base_splat + bits;
}

static __device__ __forceinline__ void unpack_8_e2m1_to_half2x4(
    uint32_t w32,
    __half2& h0,
    __half2& h1,
    __half2& h2,
    __half2& h3
) {
#if defined(__CUDA_ARCH_SPECIFIC__) || defined(__CUDA_ARCH_FAMILY_SPECIFIC__)
    uint32_t r0, r1, r2, r3;
    asm("{ .reg .b8 b0, b1, b2, b3;\n"
        "  mov.b32 {b0, b1, b2, b3}, %4;\n"
        "  cvt.rn.f16x2.e2m1x2 %0, b0;\n"
        "  cvt.rn.f16x2.e2m1x2 %1, b1;\n"
        "  cvt.rn.f16x2.e2m1x2 %2, b2;\n"
        "  cvt.rn.f16x2.e2m1x2 %3, b3; }"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(w32));
    h0 = *reinterpret_cast<__half2*>(&r0);
    h1 = *reinterpret_cast<__half2*>(&r1);
    h2 = *reinterpret_cast<__half2*>(&r2);
    h3 = *reinterpret_cast<__half2*>(&r3);
#else
    __half2_raw r0 = __nv_cvt_fp4x2_to_halfraw2(static_cast<__nv_fp4x2_storage_t>(w32 & 0xFFu), __NV_E2M1);
    __half2_raw r1 = __nv_cvt_fp4x2_to_halfraw2(static_cast<__nv_fp4x2_storage_t>((w32 >> 8) & 0xFFu), __NV_E2M1);
    __half2_raw r2 = __nv_cvt_fp4x2_to_halfraw2(static_cast<__nv_fp4x2_storage_t>((w32 >> 16) & 0xFFu), __NV_E2M1);
    __half2_raw r3 = __nv_cvt_fp4x2_to_halfraw2(static_cast<__nv_fp4x2_storage_t>(w32 >> 24), __NV_E2M1);
    h0 = *reinterpret_cast<__half2*>(&r0);
    h1 = *reinterpret_cast<__half2*>(&r1);
    h2 = *reinterpret_cast<__half2*>(&r2);
    h3 = *reinterpret_cast<__half2*>(&r3);
#endif
}

static __device__ __forceinline__ __half2 cvt_e4m3x2_to_half2(uint16_t raw2) {
    __half2_raw hraw = __nv_cvt_fp8x2_to_halfraw2(
        static_cast<__nv_fp8x2_storage_t>(raw2), __NV_E4M3);
    return *reinterpret_cast<__half2*>(&hraw);
}

static __device__ __forceinline__ uint4 ld_global_cs_u4(const uint4* ptr) {
    uint4 v;
    asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(ptr));
    return v;
}

static __device__ __forceinline__ void fma_h2_f32(
    __half2 w,
    uint32_t x_raw,
    float& acc0,
    float& acc1
) {
    float2 wf = __half22float2(w);
    float2 xf = __half22float2(*reinterpret_cast<const __half2*>(&x_raw));
    acc0 = fmaf(wf.x, xf.x, acc0);
    acc1 = fmaf(wf.y, xf.y, acc1);
}

static __device__ __forceinline__ float dot32_fp4_h2_regs(
    uint4 w_vec,
    uint4 x0,
    uint4 x1,
    uint4 x2,
    uint4 x3
) {
    __half2 w0, w1, w2, w3;
    float acc0 = 0.0f;
    float acc1 = 0.0f;

    unpack_8_e2m1_to_half2x4(w_vec.x, w0, w1, w2, w3);
    fma_h2_f32(w0, x0.x, acc0, acc1);
    fma_h2_f32(w1, x0.y, acc0, acc1);
    fma_h2_f32(w2, x0.z, acc0, acc1);
    fma_h2_f32(w3, x0.w, acc0, acc1);

    unpack_8_e2m1_to_half2x4(w_vec.y, w0, w1, w2, w3);
    fma_h2_f32(w0, x1.x, acc0, acc1);
    fma_h2_f32(w1, x1.y, acc0, acc1);
    fma_h2_f32(w2, x1.z, acc0, acc1);
    fma_h2_f32(w3, x1.w, acc0, acc1);

    unpack_8_e2m1_to_half2x4(w_vec.z, w0, w1, w2, w3);
    fma_h2_f32(w0, x2.x, acc0, acc1);
    fma_h2_f32(w1, x2.y, acc0, acc1);
    fma_h2_f32(w2, x2.z, acc0, acc1);
    fma_h2_f32(w3, x2.w, acc0, acc1);

    unpack_8_e2m1_to_half2x4(w_vec.w, w0, w1, w2, w3);
    fma_h2_f32(w0, x3.x, acc0, acc1);
    fma_h2_f32(w1, x3.y, acc0, acc1);
    fma_h2_f32(w2, x3.z, acc0, acc1);
    fma_h2_f32(w3, x3.w, acc0, acc1);

    return acc0 + acc1;
}

// Decode up to 16 CSF 128x4 tiles across 8 warps into s_w_sf[16][512].
static __device__ __forceinline__ void decode_csf_chunk_16(
    int warp_id,
    int lane,
    int tc_base,
    int chunk_tc,
    int64_t base_flat_tile,
    uint32_t bs0,
    uint32_t bs1,
    uint32_t bs2,
    uint32_t bs3,
    const uint8_t* __restrict__ codes,
    const int32_t* __restrict__ tile_exc_offsets,
    const uint16_t* __restrict__ exc_u16,
    const int32_t* __restrict__ tile_far_offsets,
    const uint32_t* __restrict__ exc_far,
    uint8_t* __restrict__ s_w_sf
) {
    for (int t_loc = warp_id; t_loc < chunk_tc; t_loc += 8) {
        int64_t flat_tile = base_flat_tile + static_cast<int64_t>(tc_base + t_loc);
        const uint16_t* code_tile = reinterpret_cast<const uint16_t*>(codes + flat_tile * 64);
        uint32_t mask16 = static_cast<uint32_t>(__ldg(code_tile + lane));

        uint4 packed;
        packed.x = pack_four_scales_splat(bs0, mask16);
        packed.y = pack_four_scales_splat(bs1, mask16 >> 4);
        packed.z = pack_four_scales_splat(bs2, mask16 >> 8);
        packed.w = pack_four_scales_splat(bs3, mask16 >> 12);

        uint8_t* dst = s_w_sf + t_loc * 512;
        reinterpret_cast<uint4*>(dst)[lane] = packed;

        int32_t exc_start = __ldg(tile_exc_offsets + flat_tile);
        int32_t exc_end = __ldg(tile_exc_offsets + flat_tile + 1);
        int32_t far_start = (exc_far != nullptr) ? __ldg(tile_far_offsets + flat_tile) : 0;
        int32_t far_end = (exc_far != nullptr) ? __ldg(tile_far_offsets + flat_tile + 1) : 0;

        if (exc_start < exc_end || far_start < far_end) {
            __syncwarp();
            for (int32_t i = exc_start + lane; i < exc_end; i += 32) {
                uint32_t rec = static_cast<uint32_t>(__ldg(exc_u16 + i));
                uint32_t pos = rec & 0x1FFu;
                int32_t delta = static_cast<int32_t>(rec >> 9) - 63;
                dst[pos] = static_cast<uint8_t>(static_cast<int32_t>(dst[pos]) + delta);
            }
            for (int32_t i = far_start + lane; i < far_end; i += 32) {
                uint32_t frec = __ldg(exc_far + i);
                dst[frec & 0xFFFFu] = static_cast<uint8_t>(frec >> 16);
            }
        }
    }
}

// Vectorized 8-FP8 -> 4-half2 load into shared memory (128-bit SMEM store).
static __device__ __forceinline__ void load_x_chunk_vec8(
    int tid,
    const uint8_t* __restrict__ x_fp8_base,
    int chunk_tc,
    __half2* __restrict__ s_x_h2
) {
    // chunk_tc * 128 FP8 bytes = chunk_tc * 16 uint2 (8-byte) loads (<= 256 loads total).
    const int n_vec8 = chunk_tc << 4;
    const uint2* src_u2 = reinterpret_cast<const uint2*>(x_fp8_base);
    uint4* dst_u4 = reinterpret_cast<uint4*>(s_x_h2);
    if (tid < n_vec8) {
        uint2 raw = __ldg(src_u2 + tid);
        __half2 h0 = cvt_e4m3x2_to_half2(static_cast<uint16_t>(raw.x));
        __half2 h1 = cvt_e4m3x2_to_half2(static_cast<uint16_t>(raw.x >> 16));
        __half2 h2 = cvt_e4m3x2_to_half2(static_cast<uint16_t>(raw.y));
        __half2 h3 = cvt_e4m3x2_to_half2(static_cast<uint16_t>(raw.y >> 16));
        uint4 out_v;
        out_v.x = *reinterpret_cast<uint32_t*>(&h0);
        out_v.y = *reinterpret_cast<uint32_t*>(&h1);
        out_v.z = *reinterpret_cast<uint32_t*>(&h2);
        out_v.w = *reinterpret_cast<uint32_t*>(&h3);
        dst_u4[tid] = out_v;
    }
}

// ---------------------------------------------------------------------------
// Kernel 1: Zero-Permute Low-M FC1 (MXFP8 x MXFP4-CSF -> ClampedReLU2 -> MXFP8)
// ---------------------------------------------------------------------------
// Grid: (num_tokens * top_k * (I / 128)), Block: 256 threads (8 warps).
// Each CTA computes one 128-row output tile (4 MXFP8 quantization blocks of 32)
// with rolling 1-step software-pipelined weight loads (zero register spills).
// CTA (token, slot=0, tr=0) also zeroes fc2_acc_f32[token] to eliminate Memset.

template <bool ENABLE_PDL>
__global__ void __launch_bounds__(256, 4) lowm_fc1_csf_kernel(
    const uint8_t* __restrict__ x_fp8,       // [M, H]
    const uint8_t* __restrict__ x_sf,        // [M, H/32]
    const int32_t* __restrict__ topk_ids,    // [M, top_k]
    const uint8_t* __restrict__ w1_weight,   // [E_local, I, H/2]
    const uint8_t* __restrict__ w1_bases,    // [E_local, I]
    const uint8_t* __restrict__ w1_codes,    // [E_local, I/128, H/128, 64]
    const int32_t* __restrict__ w1_exc_offs,
    const uint16_t* __restrict__ w1_exc_u16,
    const int32_t* __restrict__ w1_far_offs,
    const uint32_t* __restrict__ w1_exc_far,
    uint8_t* __restrict__ mid_fp8,           // [M, top_k, I]
    uint8_t* __restrict__ mid_sf,            // [M, top_k, I/32]
    float* __restrict__ fc2_acc_f32,         // [M, H]
    int num_tokens,
    int top_k,
    int hidden_size,
    int inter_size,
    int local_expert_offset,
    int num_local_experts,
    float clamp_scale
) {
    if constexpr (ENABLE_PDL) {
        pdl_wait();
    }

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    const int tiles_r = inter_size >> 7;
    const int tiles_c = hidden_size >> 7;
    const int bid = blockIdx.x;
    const int tr = bid % tiles_r;
    const int route_idx = bid / tiles_r;
    const int tok = route_idx / top_k;
    const int slot = route_idx - tok * top_k;

    // Zero token's FP32 FC2 accumulator unconditionally (including all-masked padding rows).
    if (slot == 0 && tr == 0) {
        float* acc_row = fc2_acc_f32 + static_cast<int64_t>(tok) * hidden_size;
        const int h_vec4 = hidden_size >> 2;
        float4 z = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (int i = tid; i < h_vec4; i += 256) {
            reinterpret_cast<float4*>(acc_row)[i] = z;
        }
    }

    if constexpr (ENABLE_PDL) {
        if (tid == 0) pdl_launch_dependents();
    }

    const int32_t raw_eid = __ldg(topk_ids + route_idx);
    const int32_t eid = raw_eid - local_expert_offset;
    if (static_cast<uint32_t>(eid) >= static_cast<uint32_t>(num_local_experts)) {
        return;
    }

    __shared__ __align__(16) uint8_t s_w_sf[16 * 512]; // 8192 B (single-pass up to K=2048)
    __shared__ __align__(16) __half2 s_x_h2[1024];     // 4096 B
    __shared__ __align__(16) float s_x_sf[64];         // 256 B
    __shared__ __align__(16) float s_out[128];         // 512 B

    const uint8_t* base_row =
        w1_bases + static_cast<int64_t>(eid) * inter_size + static_cast<int64_t>(tr) * 128;
    const uint32_t bs0 = static_cast<uint32_t>(__ldg(base_row + lane)) * 0x01010101u;
    const uint32_t bs1 = static_cast<uint32_t>(__ldg(base_row + 32 + lane)) * 0x01010101u;
    const uint32_t bs2 = static_cast<uint32_t>(__ldg(base_row + 64 + lane)) * 0x01010101u;
    const uint32_t bs3 = static_cast<uint32_t>(__ldg(base_row + 96 + lane)) * 0x01010101u;

    const int64_t tiles_per_e = static_cast<int64_t>(tiles_r) * tiles_c;
    const int64_t base_flat_tile =
        static_cast<int64_t>(eid) * tiles_per_e + static_cast<int64_t>(tr) * tiles_c;

    const int group_id = tid >> 3;          // 0..31
    const int g_lane = tid & 7;             // 0..7
    const int row0_in_tile = group_id * 4;  // 0..124
    const int64_t row_stride_bytes = hidden_size >> 1;
    const uint8_t* w_expert_tile =
        w1_weight + (static_cast<int64_t>(eid) * inter_size + static_cast<int64_t>(tr) * 128) * row_stride_bytes;
    const uint8_t* w_r0 = w_expert_tile + static_cast<int64_t>(row0_in_tile + 0) * row_stride_bytes;
    const uint8_t* w_r1 = w_expert_tile + static_cast<int64_t>(row0_in_tile + 1) * row_stride_bytes;
    const uint8_t* w_r2 = w_expert_tile + static_cast<int64_t>(row0_in_tile + 2) * row_stride_bytes;
    const uint8_t* w_r3 = w_expert_tile + static_cast<int64_t>(row0_in_tile + 3) * row_stride_bytes;

    const int r4 = row0_in_tile >> 5;
    const int r32_0 = row0_in_tile & 31;
    const int c4 = g_lane & 3;
    const int sf_off0 = ((r32_0 + 0) << 4) | (r4 << 2) | c4;
    const int sf_off1 = ((r32_0 + 1) << 4) | (r4 << 2) | c4;
    const int sf_off2 = ((r32_0 + 2) << 4) | (r4 << 2) | c4;
    const int sf_off3 = ((r32_0 + 3) << 4) | (r4 << 2) | c4;

    const uint8_t* x_tok_fp8 = x_fp8 + static_cast<int64_t>(tok) * hidden_size;
    const uint8_t* x_tok_sf = x_sf + static_cast<int64_t>(tok) * (hidden_size >> 5);

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

    for (int tc_base = 0; tc_base < tiles_c; tc_base += 16) {
        const int chunk_tc = min(16, tiles_c - tc_base);
        const int chunk_k_blks = chunk_tc << 2;
        const int k_elem_base = tc_base << 7;

        uint4 w0_cur, w1_cur, w2_cur, w3_cur;
        if (g_lane < chunk_k_blks) {
            const int64_t byte_off0 = static_cast<int64_t>((tc_base << 2) + g_lane) << 4;
            w0_cur = ld_global_cs_u4(reinterpret_cast<const uint4*>(w_r0 + byte_off0));
            w1_cur = ld_global_cs_u4(reinterpret_cast<const uint4*>(w_r1 + byte_off0));
            w2_cur = ld_global_cs_u4(reinterpret_cast<const uint4*>(w_r2 + byte_off0));
            w3_cur = ld_global_cs_u4(reinterpret_cast<const uint4*>(w_r3 + byte_off0));
        }

        decode_csf_chunk_16(
            warp_id, lane, tc_base, chunk_tc, base_flat_tile,
            bs0, bs1, bs2, bs3,
            w1_codes, w1_exc_offs, w1_exc_u16, w1_far_offs, w1_exc_far,
            s_w_sf
        );

        load_x_chunk_vec8(tid, x_tok_fp8 + k_elem_base, chunk_tc, s_x_h2);
        if (tid < chunk_k_blks) {
            s_x_sf[tid] = ue8m0_to_float(__ldg(x_tok_sf + (tc_base << 2) + tid));
        }
        __syncthreads();

        // Rolling 1-step software pipeline: replace each row's weight register immediately
        // after consuming it, keeping 4x HBM MLP without doubling live weight registers.
        for (int blk_base = 0; blk_base < chunk_k_blks; blk_base += 8) {
            const int blk_local = blk_base + g_lane;
            const int next_blk = blk_local + 8;
            const bool has_next = next_blk < chunk_k_blks;
            const int64_t next_off = static_cast<int64_t>((tc_base << 2) + next_blk) << 4;
            if (blk_local < chunk_k_blks) {
                const int tc_local = blk_local >> 2;
                const uint4* x_u4 = reinterpret_cast<const uint4*>(s_x_h2 + (blk_local << 4));
                const float xs = s_x_sf[blk_local];
                const uint8_t* sf_tile = s_w_sf + tc_local * 512;

                uint4 x0 = x_u4[0];
                uint4 x1 = x_u4[1];
                uint4 x2 = x_u4[2];
                uint4 x3 = x_u4[3];

                acc0 = fmaf(dot32_fp4_h2_regs(w0_cur, x0, x1, x2, x3), xs * ue8m0_to_float(sf_tile[sf_off0]), acc0);
                if (has_next) w0_cur = ld_global_cs_u4(reinterpret_cast<const uint4*>(w_r0 + next_off));
                acc1 = fmaf(dot32_fp4_h2_regs(w1_cur, x0, x1, x2, x3), xs * ue8m0_to_float(sf_tile[sf_off1]), acc1);
                if (has_next) w1_cur = ld_global_cs_u4(reinterpret_cast<const uint4*>(w_r1 + next_off));
                acc2 = fmaf(dot32_fp4_h2_regs(w2_cur, x0, x1, x2, x3), xs * ue8m0_to_float(sf_tile[sf_off2]), acc2);
                if (has_next) w2_cur = ld_global_cs_u4(reinterpret_cast<const uint4*>(w_r2 + next_off));
                acc3 = fmaf(dot32_fp4_h2_regs(w3_cur, x0, x1, x2, x3), xs * ue8m0_to_float(sf_tile[sf_off3]), acc3);
                if (has_next) w3_cur = ld_global_cs_u4(reinterpret_cast<const uint4*>(w_r3 + next_off));
            }
        }
        if (tc_base + 16 < tiles_c) {
            __syncthreads();
        }
    }

    #pragma unroll
    for (int offset = 4; offset >= 1; offset >>= 1) {
        acc0 += __shfl_down_sync(0xffffffffu, acc0, offset, 8);
        acc1 += __shfl_down_sync(0xffffffffu, acc1, offset, 8);
        acc2 += __shfl_down_sync(0xffffffffu, acc2, offset, 8);
        acc3 += __shfl_down_sync(0xffffffffu, acc3, offset, 8);
    }

    if (g_lane == 0) {
        const float inv_limit = 1.0f / clamp_scale;
        auto clamped_relu2 = [&](float v) -> float {
            if (v <= 0.0f) return 0.0f;
            float t = clamp_scale * tanhf(v * inv_limit);
            return t * t;
        };
        s_out[row0_in_tile + 0] = clamped_relu2(acc0);
        s_out[row0_in_tile + 1] = clamped_relu2(acc1);
        s_out[row0_in_tile + 2] = clamped_relu2(acc2);
        s_out[row0_in_tile + 3] = clamped_relu2(acc3);
    }
    __syncthreads();

    if (tid < 128) {
        float y = s_out[tid];
        float amax = y;
        #pragma unroll
        for (int offset = 16; offset >= 1; offset >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, offset));
        }
        uint32_t bits = __float_as_uint(amax * (1.0f / 448.0f));
        int exponent = (bits >> 23) & 0xFF;
        uint32_t mantissa = bits & 0x7FFFFFu;
        int round_up = (mantissa != 0u) && ((exponent != 0) || (mantissa > 0x400000u));
        int e8m0 = min(exponent + round_up, 254);
        float inv_scale = (e8m0 == 0) ? 0.0f : __uint_as_float(static_cast<uint32_t>(254 - e8m0) << 23);
        float q = fminf(fmaxf(y * inv_scale, -448.0f), 448.0f);
        __nv_fp8_storage_t q_raw = __nv_cvt_float_to_fp8(q, __NV_SATFINITE, __NV_E4M3);

        const int64_t out_base = static_cast<int64_t>(route_idx) * inter_size + static_cast<int64_t>(tr) * 128;
        mid_fp8[out_base + tid] = static_cast<uint8_t>(q_raw);
        if (lane == 0) {
            const int64_t sf_base = static_cast<int64_t>(route_idx) * (inter_size >> 5) + static_cast<int64_t>(tr) * 4;
            mid_sf[sf_base + warp_id] = static_cast<uint8_t>(e8m0);
        }
    }
}

// ---------------------------------------------------------------------------
// Kernel 2: Zero-Permute Low-M Split-K FC2 (MXFP8 x MXFP4-CSF -> weighted FP32 atomicAdd)
// ---------------------------------------------------------------------------
// Grid: (num_tokens * top_k * (H / 128) * split_k), Block: 256 threads (8 warps).

template <bool ENABLE_PDL>
__global__ void __launch_bounds__(256, 4) lowm_fc2_csf_kernel(
    const uint8_t* __restrict__ mid_fp8,      // [M, top_k, I]
    const uint8_t* __restrict__ mid_sf,       // [M, top_k, I/32]
    const int32_t* __restrict__ topk_ids,     // [M, top_k]
    const float* __restrict__ topk_weights,   // [M, top_k]
    const uint8_t* __restrict__ w2_weight,    // [E_local, H, I/2]
    const uint8_t* __restrict__ w2_bases,     // [E_local, H]
    const uint8_t* __restrict__ w2_codes,     // [E_local, H/128, I/128, 64]
    const int32_t* __restrict__ w2_exc_offs,
    const uint16_t* __restrict__ w2_exc_u16,
    const int32_t* __restrict__ w2_far_offs,
    const uint32_t* __restrict__ w2_exc_far,
    float* __restrict__ fc2_acc_f32,          // [M, H]
    int num_tokens,
    int top_k,
    int hidden_size,
    int inter_size,
    int local_expert_offset,
    int num_local_experts,
    int split_k
) {
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    const int tiles_r = hidden_size >> 7;
    const int tiles_c = inter_size >> 7;

    const int bid = blockIdx.x;
    const int k_slice = bid % split_k;
    const int rem0 = bid / split_k;
    const int tr = rem0 % tiles_r;
    const int route_idx = rem0 / tiles_r;
    const int tok = route_idx / top_k;

    if constexpr (ENABLE_PDL) {
        if (tid == 0) pdl_launch_dependents();
    }

    const int32_t raw_eid = __ldg(topk_ids + route_idx);
    const int32_t eid = raw_eid - local_expert_offset;
    if (static_cast<uint32_t>(eid) >= static_cast<uint32_t>(num_local_experts)) {
        if constexpr (ENABLE_PDL) {
            pdl_wait();
        }
        return;
    }

    const int tc_per_split = (tiles_c + split_k - 1) / split_k;
    const int tc_start = k_slice * tc_per_split;
    const int tc_end = min(tiles_c, tc_start + tc_per_split);
    if (tc_start >= tc_end) {
        if constexpr (ENABLE_PDL) {
            pdl_wait();
        }
        return;
    }

    const float route_w = __ldg(topk_weights + route_idx);

    const uint8_t* base_row =
        w2_bases + static_cast<int64_t>(eid) * hidden_size + static_cast<int64_t>(tr) * 128;
    const uint32_t bs0 = static_cast<uint32_t>(__ldg(base_row + lane)) * 0x01010101u;
    const uint32_t bs1 = static_cast<uint32_t>(__ldg(base_row + 32 + lane)) * 0x01010101u;
    const uint32_t bs2 = static_cast<uint32_t>(__ldg(base_row + 64 + lane)) * 0x01010101u;
    const uint32_t bs3 = static_cast<uint32_t>(__ldg(base_row + 96 + lane)) * 0x01010101u;

    __shared__ __align__(16) uint8_t s_w_sf[16 * 512]; // 8192 B
    __shared__ __align__(16) __half2 s_x_h2[1024];     // 4096 B
    __shared__ __align__(16) float s_x_sf[64];         // 256 B

    const int64_t tiles_per_e = static_cast<int64_t>(tiles_r) * tiles_c;
    const int64_t base_flat_tile =
        static_cast<int64_t>(eid) * tiles_per_e + static_cast<int64_t>(tr) * tiles_c;

    const int group_id = tid >> 3;          // 0..31
    const int g_lane = tid & 7;             // 0..7
    const int row0_in_tile = group_id * 4;  // 0..124
    const int64_t row_stride_bytes = inter_size >> 1;
    const uint8_t* w_expert_tile =
        w2_weight + (static_cast<int64_t>(eid) * hidden_size + static_cast<int64_t>(tr) * 128) * row_stride_bytes;
    const uint8_t* w_r0 = w_expert_tile + static_cast<int64_t>(row0_in_tile + 0) * row_stride_bytes;
    const uint8_t* w_r1 = w_expert_tile + static_cast<int64_t>(row0_in_tile + 1) * row_stride_bytes;
    const uint8_t* w_r2 = w_expert_tile + static_cast<int64_t>(row0_in_tile + 2) * row_stride_bytes;
    const uint8_t* w_r3 = w_expert_tile + static_cast<int64_t>(row0_in_tile + 3) * row_stride_bytes;

    const int r4 = row0_in_tile >> 5;
    const int r32_0 = row0_in_tile & 31;
    const int c4 = g_lane & 3;
    const int sf_off0 = ((r32_0 + 0) << 4) | (r4 << 2) | c4;
    const int sf_off1 = ((r32_0 + 1) << 4) | (r4 << 2) | c4;
    const int sf_off2 = ((r32_0 + 2) << 4) | (r4 << 2) | c4;
    const int sf_off3 = ((r32_0 + 3) << 4) | (r4 << 2) | c4;

    const uint8_t* x_route_fp8 = mid_fp8 + static_cast<int64_t>(route_idx) * inter_size;
    const uint8_t* x_route_sf = mid_sf + static_cast<int64_t>(route_idx) * (inter_size >> 5);

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

    for (int tc_base = tc_start; tc_base < tc_end; tc_base += 16) {
        const int chunk_tc = min(16, tc_end - tc_base);
        const int chunk_k_blks = chunk_tc << 2;
        const int k_elem_base = tc_base << 7;

        uint4 w0_cur, w1_cur, w2_cur, w3_cur;
        if (g_lane < chunk_k_blks) {
            const int64_t byte_off0 = static_cast<int64_t>((tc_base << 2) + g_lane) << 4;
            w0_cur = ld_global_cs_u4(reinterpret_cast<const uint4*>(w_r0 + byte_off0));
            w1_cur = ld_global_cs_u4(reinterpret_cast<const uint4*>(w_r1 + byte_off0));
            w2_cur = ld_global_cs_u4(reinterpret_cast<const uint4*>(w_r2 + byte_off0));
            w3_cur = ld_global_cs_u4(reinterpret_cast<const uint4*>(w_r3 + byte_off0));
        }

        decode_csf_chunk_16(
            warp_id, lane, tc_base, chunk_tc, base_flat_tile,
            bs0, bs1, bs2, bs3,
            w2_codes, w2_exc_offs, w2_exc_u16, w2_far_offs, w2_exc_far,
            s_w_sf
        );

        if constexpr (ENABLE_PDL) {
            if (tc_base == tc_start) {
                pdl_wait();
            }
        }

        load_x_chunk_vec8(tid, x_route_fp8 + k_elem_base, chunk_tc, s_x_h2);
        if (tid < chunk_k_blks) {
            s_x_sf[tid] = ue8m0_to_float(__ldg(x_route_sf + (tc_base << 2) + tid));
        }
        __syncthreads();

        for (int blk_base = 0; blk_base < chunk_k_blks; blk_base += 8) {
            const int blk_local = blk_base + g_lane;
            const int next_blk = blk_local + 8;
            const bool has_next = next_blk < chunk_k_blks;
            const int64_t next_off = static_cast<int64_t>((tc_base << 2) + next_blk) << 4;
            if (blk_local < chunk_k_blks) {
                const int tc_local = blk_local >> 2;
                const uint4* x_u4 = reinterpret_cast<const uint4*>(s_x_h2 + (blk_local << 4));
                const float xs = s_x_sf[blk_local];
                const uint8_t* sf_tile = s_w_sf + tc_local * 512;

                uint4 x0 = x_u4[0];
                uint4 x1 = x_u4[1];
                uint4 x2 = x_u4[2];
                uint4 x3 = x_u4[3];

                acc0 = fmaf(dot32_fp4_h2_regs(w0_cur, x0, x1, x2, x3), xs * ue8m0_to_float(sf_tile[sf_off0]), acc0);
                if (has_next) w0_cur = ld_global_cs_u4(reinterpret_cast<const uint4*>(w_r0 + next_off));
                acc1 = fmaf(dot32_fp4_h2_regs(w1_cur, x0, x1, x2, x3), xs * ue8m0_to_float(sf_tile[sf_off1]), acc1);
                if (has_next) w1_cur = ld_global_cs_u4(reinterpret_cast<const uint4*>(w_r1 + next_off));
                acc2 = fmaf(dot32_fp4_h2_regs(w2_cur, x0, x1, x2, x3), xs * ue8m0_to_float(sf_tile[sf_off2]), acc2);
                if (has_next) w2_cur = ld_global_cs_u4(reinterpret_cast<const uint4*>(w_r2 + next_off));
                acc3 = fmaf(dot32_fp4_h2_regs(w3_cur, x0, x1, x2, x3), xs * ue8m0_to_float(sf_tile[sf_off3]), acc3);
                if (has_next) w3_cur = ld_global_cs_u4(reinterpret_cast<const uint4*>(w_r3 + next_off));
            }
        }
        if (tc_base + 16 < tc_end) {
            __syncthreads();
        }
    }

    #pragma unroll
    for (int offset = 4; offset >= 1; offset >>= 1) {
        acc0 += __shfl_down_sync(0xffffffffu, acc0, offset, 8);
        acc1 += __shfl_down_sync(0xffffffffu, acc1, offset, 8);
        acc2 += __shfl_down_sync(0xffffffffu, acc2, offset, 8);
        acc3 += __shfl_down_sync(0xffffffffu, acc3, offset, 8);
    }

    if (g_lane == 0) {
        float* dst = fc2_acc_f32 + static_cast<int64_t>(tok) * hidden_size + static_cast<int64_t>(tr) * 128 + row0_in_tile;
        atomicAdd(dst + 0, acc0 * route_w);
        atomicAdd(dst + 1, acc1 * route_w);
        atomicAdd(dst + 2, acc2 * route_w);
        atomicAdd(dst + 3, acc3 * route_w);
    }
}

// ---------------------------------------------------------------------------
// Kernel 3: Low-M Finalize (FP32 acc -> optional RMSNorm -> BF16 out)
// ---------------------------------------------------------------------------

template <typename NormWType, bool HAS_NORM, bool ENABLE_PDL>
__global__ void lowm_finalize_kernel(
    const float* __restrict__ fc2_acc_f32,     // [M, H]
    const NormWType* __restrict__ norm_weight, // [H] or nullptr
    __nv_bfloat16* __restrict__ out,           // [M, H]
    int hidden_size,
    float eps
) {
    if constexpr (ENABLE_PDL) {
        pdl_wait();
    }
    const int tok = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int num_warps = blockDim.x >> 5;

    const float* src = fc2_acc_f32 + static_cast<int64_t>(tok) * hidden_size;
    __nv_bfloat16* dst = out + static_cast<int64_t>(tok) * hidden_size;
    const int n_vec4 = hidden_size >> 2;

    if constexpr (!HAS_NORM) {
        for (int i = tid; i < n_vec4; i += blockDim.x) {
            float4 v = reinterpret_cast<const float4*>(src)[i];
            __nv_bfloat162 b0 = __float22bfloat162_rn(make_float2(v.x, v.y));
            __nv_bfloat162 b1 = __float22bfloat162_rn(make_float2(v.z, v.w));
            uint2 packed;
            packed.x = *reinterpret_cast<uint32_t*>(&b0);
            packed.y = *reinterpret_cast<uint32_t*>(&b1);
            reinterpret_cast<uint2*>(dst)[i] = packed;
        }
        return;
    }

    // With fused RMSNorm: accumulate sum of squares across row.
    float sq_sum = 0.0f;
    for (int i = tid; i < n_vec4; i += blockDim.x) {
        float4 v = reinterpret_cast<const float4*>(src)[i];
        sq_sum += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    }
    #pragma unroll
    for (int offset = 16; offset >= 1; offset >>= 1) {
        sq_sum += __shfl_xor_sync(0xffffffffu, sq_sum, offset);
    }
    __shared__ float s_warp[16];
    if (lane == 0) s_warp[warp_id] = sq_sum;
    __syncthreads();

    float total_sq = 0.0f;
    if (tid == 0) {
        for (int w = 0; w < num_warps; ++w) total_sq += s_warp[w];
        s_warp[0] = rsqrtf(total_sq / static_cast<float>(hidden_size) + eps);
    }
    __syncthreads();
    const float rstd = s_warp[0];

    for (int i = tid; i < n_vec4; i += blockDim.x) {
        float4 v = reinterpret_cast<const float4*>(src)[i];
        float w0, w1, w2, w3;
        if constexpr (std::is_same_v<NormWType, __nv_bfloat16>) {
            uint2 wp = reinterpret_cast<const uint2*>(norm_weight)[i];
            float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wp.x));
            float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wp.y));
            w0 = f0.x; w1 = f0.y; w2 = f1.x; w3 = f1.y;
        } else {
            float4 wf = reinterpret_cast<const float4*>(norm_weight)[i];
            w0 = wf.x; w1 = wf.y; w2 = wf.z; w3 = wf.w;
        }
        __nv_bfloat162 b0 = __float22bfloat162_rn(make_float2(v.x * rstd * w0, v.y * rstd * w1));
        __nv_bfloat162 b1 = __float22bfloat162_rn(make_float2(v.z * rstd * w2, v.w * rstd * w3));
        uint2 packed;
        packed.x = *reinterpret_cast<uint32_t*>(&b0);
        packed.y = *reinterpret_cast<uint32_t*>(&b1);
        reinterpret_cast<uint2*>(dst)[i] = packed;
    }
}

// ---------------------------------------------------------------------------
// Kernel 4: Fused Deterministic Unpermute + RMSNorm (for unfused FC2 finalize)
// ---------------------------------------------------------------------------
// Replaces moe_unpermute + PreparedRmsNorm with one vectorized 128-bit pass.
// Supports arbitrary H divisible by 8 (single-pass register path for H <= 2048,
// including Nano H=768 and Flash H=1536, plus general fallback for larger H).

template <typename NormWType, typename ScaleType, bool ENABLE_PDL>
__global__ void moe_unpermute_rmsnorm_kernel(
    const __nv_bfloat16* __restrict__ permuted_input,        // [permuted_m, H]
    const int32_t* __restrict__ expanded_to_permuted,        // [M, top_k]
    const ScaleType* __restrict__ topk_scales,               // [M, top_k]
    const NormWType* __restrict__ norm_weight,               // [H]
    __nv_bfloat16* __restrict__ output,                      // [M, H]
    int num_tokens,
    int hidden_size,
    int top_k,
    float eps
) {
    const int tok = blockIdx.x;
    if (tok >= num_tokens) return;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int num_warps = blockDim.x >> 5;

    // Load routing metadata into shared memory before PDL wait so it overlaps FC2 epilogue.
    __shared__ int32_t s_rows[32];
    __shared__ float s_scales[32];
    if (tid < top_k) {
        s_rows[tid] = __ldg(expanded_to_permuted + static_cast<int64_t>(tok) * top_k + tid);
        ScaleType sc = __ldg(topk_scales + static_cast<int64_t>(tok) * top_k + tid);
        if constexpr (std::is_same_v<ScaleType, float>) {
            s_scales[tid] = sc;
        } else if constexpr (std::is_same_v<ScaleType, __nv_bfloat16>) {
            s_scales[tid] = __bfloat162float(sc);
        } else {
            s_scales[tid] = __half2float(sc);
        }
    }
    __syncthreads();

    if constexpr (ENABLE_PDL) {
        pdl_wait();
    }

    const int n_vec8 = hidden_size >> 3;  // 8 BF16 elements = 16 bytes (uint4)
    __shared__ float s_warp[16];

    if (n_vec8 <= blockDim.x) {
        // Fast single-pass register path: covers all H <= 2048 (Nano 768, Flash 1536).
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
        const bool active = tid < n_vec8;
        if (active) {
            for (int k = 0; k < top_k; ++k) {
                int32_t prow = s_rows[k];
                if (prow >= 0) {
                    float sc = s_scales[k];
                    const uint4* row_ptr = reinterpret_cast<const uint4*>(
                        permuted_input + static_cast<int64_t>(prow) * hidden_size);
                    uint4 v = __ldg(row_ptr + tid);
                    float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.x));
                    float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.y));
                    float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.z));
                    float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.w));
                    a0 = fmaf(f0.x, sc, a0);
                    a1 = fmaf(f0.y, sc, a1);
                    a2 = fmaf(f1.x, sc, a2);
                    a3 = fmaf(f1.y, sc, a3);
                    a4 = fmaf(f2.x, sc, a4);
                    a5 = fmaf(f2.y, sc, a5);
                    a6 = fmaf(f3.x, sc, a6);
                    a7 = fmaf(f3.y, sc, a7);
                }
            }
        }

        float sq = a0 * a0 + a1 * a1 + a2 * a2 + a3 * a3 + a4 * a4 + a5 * a5 + a6 * a6 + a7 * a7;
        #pragma unroll
        for (int offset = 16; offset >= 1; offset >>= 1) {
            sq += __shfl_xor_sync(0xffffffffu, sq, offset);
        }
        if (lane == 0) s_warp[warp_id] = sq;
        __syncthreads();

        if (tid == 0) {
            float total_sq = 0.0f;
            for (int w = 0; w < num_warps; ++w) total_sq += s_warp[w];
            s_warp[0] = rsqrtf(total_sq / static_cast<float>(hidden_size) + eps);
        }
        __syncthreads();
        const float rstd = s_warp[0];

        if (active) {
            float w0, w1, w2, w3, w4, w5, w6, w7;
            if constexpr (std::is_same_v<NormWType, __nv_bfloat16>) {
                uint4 wp = __ldg(reinterpret_cast<const uint4*>(norm_weight) + tid);
                float2 wf0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wp.x));
                float2 wf1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wp.y));
                float2 wf2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wp.z));
                float2 wf3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wp.w));
                w0 = wf0.x; w1 = wf0.y; w2 = wf1.x; w3 = wf1.y;
                w4 = wf2.x; w5 = wf2.y; w6 = wf3.x; w7 = wf3.y;
            } else {
                const float4* wf_ptr = reinterpret_cast<const float4*>(norm_weight);
                float4 wf0 = __ldg(wf_ptr + tid * 2);
                float4 wf1 = __ldg(wf_ptr + tid * 2 + 1);
                w0 = wf0.x; w1 = wf0.y; w2 = wf0.z; w3 = wf0.w;
                w4 = wf1.x; w5 = wf1.y; w6 = wf1.z; w7 = wf1.w;
            }
            __nv_bfloat162 b0 = __float22bfloat162_rn(make_float2(a0 * rstd * w0, a1 * rstd * w1));
            __nv_bfloat162 b1 = __float22bfloat162_rn(make_float2(a2 * rstd * w2, a3 * rstd * w3));
            __nv_bfloat162 b2 = __float22bfloat162_rn(make_float2(a4 * rstd * w4, a5 * rstd * w5));
            __nv_bfloat162 b3 = __float22bfloat162_rn(make_float2(a6 * rstd * w6, a7 * rstd * w7));
            uint4 packed;
            packed.x = *reinterpret_cast<uint32_t*>(&b0);
            packed.y = *reinterpret_cast<uint32_t*>(&b1);
            packed.z = *reinterpret_cast<uint32_t*>(&b2);
            packed.w = *reinterpret_cast<uint32_t*>(&b3);
            reinterpret_cast<uint4*>(output + static_cast<int64_t>(tok) * hidden_size)[tid] = packed;
        }
        return;
    }

    // General two-pass path for H > 2048.
    float sq = 0.0f;
    for (int idx = tid; idx < n_vec8; idx += blockDim.x) {
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
        for (int k = 0; k < top_k; ++k) {
            int32_t prow = s_rows[k];
            if (prow >= 0) {
                float sc = s_scales[k];
                const uint4* row_ptr = reinterpret_cast<const uint4*>(
                    permuted_input + static_cast<int64_t>(prow) * hidden_size);
                uint4 v = __ldg(row_ptr + idx);
                float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.x));
                float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.y));
                float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.z));
                float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.w));
                a0 = fmaf(f0.x, sc, a0); a1 = fmaf(f0.y, sc, a1);
                a2 = fmaf(f1.x, sc, a2); a3 = fmaf(f1.y, sc, a3);
                a4 = fmaf(f2.x, sc, a4); a5 = fmaf(f2.y, sc, a5);
                a6 = fmaf(f3.x, sc, a6); a7 = fmaf(f3.y, sc, a7);
            }
        }
        sq += a0 * a0 + a1 * a1 + a2 * a2 + a3 * a3 + a4 * a4 + a5 * a5 + a6 * a6 + a7 * a7;
        __nv_bfloat162 b0 = __float22bfloat162_rn(make_float2(a0, a1));
        __nv_bfloat162 b1 = __float22bfloat162_rn(make_float2(a2, a3));
        __nv_bfloat162 b2 = __float22bfloat162_rn(make_float2(a4, a5));
        __nv_bfloat162 b3 = __float22bfloat162_rn(make_float2(a6, a7));
        uint4 packed;
        packed.x = *reinterpret_cast<uint32_t*>(&b0);
        packed.y = *reinterpret_cast<uint32_t*>(&b1);
        packed.z = *reinterpret_cast<uint32_t*>(&b2);
        packed.w = *reinterpret_cast<uint32_t*>(&b3);
        reinterpret_cast<uint4*>(output + static_cast<int64_t>(tok) * hidden_size)[idx] = packed;
    }
    #pragma unroll
    for (int offset = 16; offset >= 1; offset >>= 1) {
        sq += __shfl_xor_sync(0xffffffffu, sq, offset);
    }
    if (lane == 0) s_warp[warp_id] = sq;
    __syncthreads();
    if (tid == 0) {
        float total_sq = 0.0f;
        for (int w = 0; w < num_warps; ++w) total_sq += s_warp[w];
        s_warp[0] = rsqrtf(total_sq / static_cast<float>(hidden_size) + eps);
    }
    __syncthreads();
    const float rstd = s_warp[0];
    uint4* out_u4 = reinterpret_cast<uint4*>(output + static_cast<int64_t>(tok) * hidden_size);
    for (int idx = tid; idx < n_vec8; idx += blockDim.x) {
        uint4 v = out_u4[idx];
        float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.x));
        float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.y));
        float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.z));
        float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.w));
        float w0, w1, w2, w3, w4, w5, w6, w7;
        if constexpr (std::is_same_v<NormWType, __nv_bfloat16>) {
            uint4 wp = __ldg(reinterpret_cast<const uint4*>(norm_weight) + idx);
            float2 wf0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wp.x));
            float2 wf1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wp.y));
            float2 wf2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wp.z));
            float2 wf3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wp.w));
            w0 = wf0.x; w1 = wf0.y; w2 = wf1.x; w3 = wf1.y;
            w4 = wf2.x; w5 = wf2.y; w6 = wf3.x; w7 = wf3.y;
        } else {
            const float4* wf_ptr = reinterpret_cast<const float4*>(norm_weight);
            float4 wf0 = __ldg(wf_ptr + idx * 2);
            float4 wf1 = __ldg(wf_ptr + idx * 2 + 1);
            w0 = wf0.x; w1 = wf0.y; w2 = wf0.z; w3 = wf0.w;
            w4 = wf1.x; w5 = wf1.y; w6 = wf1.z; w7 = wf1.w;
        }
        __nv_bfloat162 b0 = __float22bfloat162_rn(make_float2(f0.x * rstd * w0, f0.y * rstd * w1));
        __nv_bfloat162 b1 = __float22bfloat162_rn(make_float2(f1.x * rstd * w2, f1.y * rstd * w3));
        __nv_bfloat162 b2 = __float22bfloat162_rn(make_float2(f2.x * rstd * w4, f2.y * rstd * w5));
        __nv_bfloat162 b3 = __float22bfloat162_rn(make_float2(f3.x * rstd * w6, f3.y * rstd * w7));
        uint4 packed;
        packed.x = *reinterpret_cast<uint32_t*>(&b0);
        packed.y = *reinterpret_cast<uint32_t*>(&b1);
        packed.z = *reinterpret_cast<uint32_t*>(&b2);
        packed.w = *reinterpret_cast<uint32_t*>(&b3);
        out_u4[idx] = packed;
    }
}

// ---------------------------------------------------------------------------
// Kernel 5: Standalone in-place BF16 RMSNorm (used when use_fused_finalize=True)
// ---------------------------------------------------------------------------

template <typename NormWType, bool ENABLE_PDL>
__global__ void rmsnorm_bf16_inplace_kernel(
    __nv_bfloat16* __restrict__ data,
    const NormWType* __restrict__ norm_weight,
    int hidden_size,
    float eps
) {
    if constexpr (ENABLE_PDL) {
        pdl_wait();
    }
    const int tok = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int num_warps = blockDim.x >> 5;
    const int n_vec8 = hidden_size >> 3;
    uint4* row_u4 = reinterpret_cast<uint4*>(data + static_cast<int64_t>(tok) * hidden_size);

    float sq = 0.0f;
    for (int idx = tid; idx < n_vec8; idx += blockDim.x) {
        uint4 v = row_u4[idx];
        float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.x));
        float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.y));
        float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.z));
        float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.w));
        sq += f0.x * f0.x + f0.y * f0.y + f1.x * f1.x + f1.y * f1.y
            + f2.x * f2.x + f2.y * f2.y + f3.x * f3.x + f3.y * f3.y;
    }
    #pragma unroll
    for (int offset = 16; offset >= 1; offset >>= 1) {
        sq += __shfl_xor_sync(0xffffffffu, sq, offset);
    }
    __shared__ float s_warp[16];
    if (lane == 0) s_warp[warp_id] = sq;
    __syncthreads();
    if (tid == 0) {
        float total_sq = 0.0f;
        for (int w = 0; w < num_warps; ++w) total_sq += s_warp[w];
        s_warp[0] = rsqrtf(total_sq / static_cast<float>(hidden_size) + eps);
    }
    __syncthreads();
    const float rstd = s_warp[0];

    for (int idx = tid; idx < n_vec8; idx += blockDim.x) {
        uint4 v = row_u4[idx];
        float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.x));
        float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.y));
        float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.z));
        float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.w));
        float w0, w1, w2, w3, w4, w5, w6, w7;
        if constexpr (std::is_same_v<NormWType, __nv_bfloat16>) {
            uint4 wp = __ldg(reinterpret_cast<const uint4*>(norm_weight) + idx);
            float2 wf0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wp.x));
            float2 wf1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wp.y));
            float2 wf2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wp.z));
            float2 wf3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wp.w));
            w0 = wf0.x; w1 = wf0.y; w2 = wf1.x; w3 = wf1.y;
            w4 = wf2.x; w5 = wf2.y; w6 = wf3.x; w7 = wf3.y;
        } else {
            const float4* wf_ptr = reinterpret_cast<const float4*>(norm_weight);
            float4 wf0 = __ldg(wf_ptr + idx * 2);
            float4 wf1 = __ldg(wf_ptr + idx * 2 + 1);
            w0 = wf0.x; w1 = wf0.y; w2 = wf0.z; w3 = wf0.w;
            w4 = wf1.x; w5 = wf1.y; w6 = wf1.z; w7 = wf1.w;
        }
        __nv_bfloat162 b0 = __float22bfloat162_rn(make_float2(f0.x * rstd * w0, f0.y * rstd * w1));
        __nv_bfloat162 b1 = __float22bfloat162_rn(make_float2(f1.x * rstd * w2, f1.y * rstd * w3));
        __nv_bfloat162 b2 = __float22bfloat162_rn(make_float2(f2.x * rstd * w4, f2.y * rstd * w5));
        __nv_bfloat162 b3 = __float22bfloat162_rn(make_float2(f3.x * rstd * w6, f3.y * rstd * w7));
        uint4 packed;
        packed.x = *reinterpret_cast<uint32_t*>(&b0);
        packed.y = *reinterpret_cast<uint32_t*>(&b1);
        packed.z = *reinterpret_cast<uint32_t*>(&b2);
        packed.w = *reinterpret_cast<uint32_t*>(&b3);
        row_u4[idx] = packed;
    }
}

// ---------------------------------------------------------------------------
// Host launch wrappers with PDL attribute support
// ---------------------------------------------------------------------------

template <typename KernelFn, typename... Args>
static inline void launch_with_pdl(
    KernelFn kernel,
    dim3 grid,
    dim3 block,
    size_t smem_bytes,
    cudaStream_t stream,
    bool enable_pdl,
    Args... args
) {
    if (enable_pdl) {
        cudaLaunchConfig_t cfg = {};
        cfg.gridDim = grid;
        cfg.blockDim = block;
        cfg.dynamicSmemBytes = smem_bytes;
        cfg.stream = stream;
        cudaLaunchAttribute attrs[1];
        attrs[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attrs[0].val.programmaticStreamSerializationAllowed = 1;
        cfg.attrs = attrs;
        cfg.numAttrs = 1;
        cudaError_t err = cudaLaunchKernelEx(&cfg, kernel, args...);
        TORCH_CHECK(err == cudaSuccess, "cudaLaunchKernelEx failed: ", cudaGetErrorString(err));
    } else {
        kernel<<<grid, block, smem_bytes, stream>>>(args...);
    }
}

}  // namespace

void lowm_mxfp4_csf_moe_launch(
    torch::Tensor x_fp8,
    torch::Tensor x_sf,
    torch::Tensor topk_ids,
    torch::Tensor topk_weights,
    torch::Tensor w1_weight,
    torch::Tensor w1_bases,
    torch::Tensor w1_codes,
    torch::Tensor w1_exc_offs,
    torch::Tensor w1_exc_u16,
    torch::Tensor w1_far_offs,
    torch::Tensor w1_exc_far,
    torch::Tensor w2_weight,
    torch::Tensor w2_bases,
    torch::Tensor w2_codes,
    torch::Tensor w2_exc_offs,
    torch::Tensor w2_exc_u16,
    torch::Tensor w2_far_offs,
    torch::Tensor w2_exc_far,
    torch::Tensor mid_fp8,
    torch::Tensor mid_sf,
    torch::Tensor fc2_acc_f32,
    torch::Tensor output,
    c10::optional<torch::Tensor> post_norm_weight,
    double post_norm_eps,
    double clamp_scale,
    int64_t local_expert_offset,
    int64_t split_k,
    bool enable_pdl
) {
    c10::cuda::CUDAGuard device_guard(x_fp8.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    const int num_tokens = static_cast<int>(topk_ids.size(0));
    if (num_tokens == 0) return;
    const int top_k = static_cast<int>(topk_ids.size(1));
    const int num_local_experts = static_cast<int>(w1_weight.size(0));
    const int inter_size = static_cast<int>(w1_weight.size(1));
    const int hidden_size = static_cast<int>(w1_weight.size(2) * 2);

    const uint16_t* w1_exc_ptr = w1_exc_u16.numel() > 0 ? w1_exc_u16.data_ptr<uint16_t>() : nullptr;
    const int32_t* w1_far_off_ptr = w1_exc_far.numel() > 0 ? w1_far_offs.data_ptr<int32_t>() : nullptr;
    const uint32_t* w1_exc_far_ptr = w1_exc_far.numel() > 0 ? w1_exc_far.data_ptr<uint32_t>() : nullptr;

    const uint16_t* w2_exc_ptr = w2_exc_u16.numel() > 0 ? w2_exc_u16.data_ptr<uint16_t>() : nullptr;
    const int32_t* w2_far_off_ptr = w2_exc_far.numel() > 0 ? w2_far_offs.data_ptr<int32_t>() : nullptr;
    const uint32_t* w2_exc_far_ptr = w2_exc_far.numel() > 0 ? w2_exc_far.data_ptr<uint32_t>() : nullptr;

    // 1. FC1 (128 rows per CTA)
    const int fc1_grid = num_tokens * top_k * (inter_size >> 7);
    if (enable_pdl) {
        launch_with_pdl(
            lowm_fc1_csf_kernel<true>,
            dim3(fc1_grid), dim3(256), 0, stream, true,
            reinterpret_cast<const uint8_t*>(x_fp8.data_ptr()),
            x_sf.data_ptr<uint8_t>(),
            topk_ids.data_ptr<int32_t>(),
            w1_weight.data_ptr<uint8_t>(),
            w1_bases.data_ptr<uint8_t>(),
            w1_codes.data_ptr<uint8_t>(),
            w1_exc_offs.data_ptr<int32_t>(),
            w1_exc_ptr,
            w1_far_off_ptr,
            w1_exc_far_ptr,
            reinterpret_cast<uint8_t*>(mid_fp8.data_ptr()),
            mid_sf.data_ptr<uint8_t>(),
            fc2_acc_f32.data_ptr<float>(),
            num_tokens, top_k, hidden_size, inter_size,
            static_cast<int>(local_expert_offset), num_local_experts,
            static_cast<float>(clamp_scale)
        );
    } else {
        launch_with_pdl(
            lowm_fc1_csf_kernel<false>,
            dim3(fc1_grid), dim3(256), 0, stream, false,
            reinterpret_cast<const uint8_t*>(x_fp8.data_ptr()),
            x_sf.data_ptr<uint8_t>(),
            topk_ids.data_ptr<int32_t>(),
            w1_weight.data_ptr<uint8_t>(),
            w1_bases.data_ptr<uint8_t>(),
            w1_codes.data_ptr<uint8_t>(),
            w1_exc_offs.data_ptr<int32_t>(),
            w1_exc_ptr,
            w1_far_off_ptr,
            w1_exc_far_ptr,
            reinterpret_cast<uint8_t*>(mid_fp8.data_ptr()),
            mid_sf.data_ptr<uint8_t>(),
            fc2_acc_f32.data_ptr<float>(),
            num_tokens, top_k, hidden_size, inter_size,
            static_cast<int>(local_expert_offset), num_local_experts,
            static_cast<float>(clamp_scale)
        );
    }

    // 2. FC2 (128 rows per CTA, split-K across all 152 SMs)
    const int eff_split_k = std::max(1, std::min(static_cast<int>(split_k), inter_size >> 7));
    const int fc2_grid = num_tokens * top_k * (hidden_size >> 7) * eff_split_k;
    if (enable_pdl) {
        launch_with_pdl(
            lowm_fc2_csf_kernel<true>,
            dim3(fc2_grid), dim3(256), 0, stream, true,
            reinterpret_cast<const uint8_t*>(mid_fp8.data_ptr()),
            mid_sf.data_ptr<uint8_t>(),
            topk_ids.data_ptr<int32_t>(),
            topk_weights.data_ptr<float>(),
            w2_weight.data_ptr<uint8_t>(),
            w2_bases.data_ptr<uint8_t>(),
            w2_codes.data_ptr<uint8_t>(),
            w2_exc_offs.data_ptr<int32_t>(),
            w2_exc_ptr,
            w2_far_off_ptr,
            w2_exc_far_ptr,
            fc2_acc_f32.data_ptr<float>(),
            num_tokens, top_k, hidden_size, inter_size,
            static_cast<int>(local_expert_offset), num_local_experts,
            eff_split_k
        );
    } else {
        launch_with_pdl(
            lowm_fc2_csf_kernel<false>,
            dim3(fc2_grid), dim3(256), 0, stream, false,
            reinterpret_cast<const uint8_t*>(mid_fp8.data_ptr()),
            mid_sf.data_ptr<uint8_t>(),
            topk_ids.data_ptr<int32_t>(),
            topk_weights.data_ptr<float>(),
            w2_weight.data_ptr<uint8_t>(),
            w2_bases.data_ptr<uint8_t>(),
            w2_codes.data_ptr<uint8_t>(),
            w2_exc_offs.data_ptr<int32_t>(),
            w2_exc_ptr,
            w2_far_off_ptr,
            w2_exc_far_ptr,
            fc2_acc_f32.data_ptr<float>(),
            num_tokens, top_k, hidden_size, inter_size,
            static_cast<int>(local_expert_offset), num_local_experts,
            eff_split_k
        );
    }

    // 3. Finalize (optional fused RMSNorm -> BF16 output)
    const int n_vec4 = hidden_size >> 2;
    const int fin_threads = std::min(512, ((n_vec4 + 31) / 32) * 32);
    __nv_bfloat16* out_ptr = reinterpret_cast<__nv_bfloat16*>(output.data_ptr());
    if (!post_norm_weight.has_value()) {
        if (enable_pdl) {
            launch_with_pdl(
                lowm_finalize_kernel<__nv_bfloat16, false, true>,
                dim3(num_tokens), dim3(fin_threads), 0, stream, true,
                fc2_acc_f32.data_ptr<float>(),
                static_cast<const __nv_bfloat16*>(nullptr),
                out_ptr, hidden_size, static_cast<float>(post_norm_eps)
            );
        } else {
            launch_with_pdl(
                lowm_finalize_kernel<__nv_bfloat16, false, false>,
                dim3(num_tokens), dim3(fin_threads), 0, stream, false,
                fc2_acc_f32.data_ptr<float>(),
                static_cast<const __nv_bfloat16*>(nullptr),
                out_ptr, hidden_size, static_cast<float>(post_norm_eps)
            );
        }
    } else {
        const auto& nw = post_norm_weight.value();
        if (nw.dtype() == torch::kBFloat16) {
            const auto* nw_ptr = reinterpret_cast<const __nv_bfloat16*>(nw.data_ptr());
            if (enable_pdl) {
                launch_with_pdl(
                    lowm_finalize_kernel<__nv_bfloat16, true, true>,
                    dim3(num_tokens), dim3(fin_threads), 0, stream, true,
                    fc2_acc_f32.data_ptr<float>(), nw_ptr, out_ptr,
                    hidden_size, static_cast<float>(post_norm_eps)
                );
            } else {
                launch_with_pdl(
                    lowm_finalize_kernel<__nv_bfloat16, true, false>,
                    dim3(num_tokens), dim3(fin_threads), 0, stream, false,
                    fc2_acc_f32.data_ptr<float>(), nw_ptr, out_ptr,
                    hidden_size, static_cast<float>(post_norm_eps)
                );
            }
        } else {
            const float* nw_ptr = nw.data_ptr<float>();
            if (enable_pdl) {
                launch_with_pdl(
                    lowm_finalize_kernel<float, true, true>,
                    dim3(num_tokens), dim3(fin_threads), 0, stream, true,
                    fc2_acc_f32.data_ptr<float>(), nw_ptr, out_ptr,
                    hidden_size, static_cast<float>(post_norm_eps)
                );
            } else {
                launch_with_pdl(
                    lowm_finalize_kernel<float, true, false>,
                    dim3(num_tokens), dim3(fin_threads), 0, stream, false,
                    fc2_acc_f32.data_ptr<float>(), nw_ptr, out_ptr,
                    hidden_size, static_cast<float>(post_norm_eps)
                );
            }
        }
    }
}

void moe_unpermute_rmsnorm_launch(
    torch::Tensor permuted_input,
    torch::Tensor output,
    torch::Tensor expanded_to_permuted,
    torch::Tensor topk_scales,
    torch::Tensor norm_weight,
    int64_t num_tokens,
    int64_t top_k,
    double eps,
    bool enable_pdl
) {
    if (num_tokens == 0) return;
    TORCH_CHECK(top_k > 0 && top_k <= 32, "moe_unpermute_rmsnorm supports 1 <= top_k <= 32");
    c10::cuda::CUDAGuard device_guard(output.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    const int hidden_size = static_cast<int>(output.size(1));
    const int n_vec8 = hidden_size >> 3;
    const int threads = std::min(256, std::max(32, ((n_vec8 + 31) / 32) * 32));
    const auto* perm_ptr = reinterpret_cast<const __nv_bfloat16*>(permuted_input.data_ptr());
    auto* out_ptr = reinterpret_cast<__nv_bfloat16*>(output.data_ptr());
    const int32_t* map_ptr = expanded_to_permuted.data_ptr<int32_t>();

    auto dispatch_norm = [&](auto scale_tag) {
        using ScaleT = decltype(scale_tag);
        const auto* sc_ptr = reinterpret_cast<const ScaleT*>(topk_scales.data_ptr());
        if (norm_weight.dtype() == torch::kBFloat16) {
            const auto* nw_ptr = reinterpret_cast<const __nv_bfloat16*>(norm_weight.data_ptr());
            if (enable_pdl) {
                launch_with_pdl(
                    moe_unpermute_rmsnorm_kernel<__nv_bfloat16, ScaleT, true>,
                    dim3(static_cast<unsigned int>(num_tokens)), dim3(threads), 0, stream, true,
                    perm_ptr, map_ptr, sc_ptr, nw_ptr, out_ptr,
                    static_cast<int>(num_tokens), hidden_size, static_cast<int>(top_k),
                    static_cast<float>(eps)
                );
            } else {
                launch_with_pdl(
                    moe_unpermute_rmsnorm_kernel<__nv_bfloat16, ScaleT, false>,
                    dim3(static_cast<unsigned int>(num_tokens)), dim3(threads), 0, stream, false,
                    perm_ptr, map_ptr, sc_ptr, nw_ptr, out_ptr,
                    static_cast<int>(num_tokens), hidden_size, static_cast<int>(top_k),
                    static_cast<float>(eps)
                );
            }
        } else {
            const float* nw_ptr = norm_weight.data_ptr<float>();
            if (enable_pdl) {
                launch_with_pdl(
                    moe_unpermute_rmsnorm_kernel<float, ScaleT, true>,
                    dim3(static_cast<unsigned int>(num_tokens)), dim3(threads), 0, stream, true,
                    perm_ptr, map_ptr, sc_ptr, nw_ptr, out_ptr,
                    static_cast<int>(num_tokens), hidden_size, static_cast<int>(top_k),
                    static_cast<float>(eps)
                );
            } else {
                launch_with_pdl(
                    moe_unpermute_rmsnorm_kernel<float, ScaleT, false>,
                    dim3(static_cast<unsigned int>(num_tokens)), dim3(threads), 0, stream, false,
                    perm_ptr, map_ptr, sc_ptr, nw_ptr, out_ptr,
                    static_cast<int>(num_tokens), hidden_size, static_cast<int>(top_k),
                    static_cast<float>(eps)
                );
            }
        }
    };

    if (topk_scales.dtype() == torch::kFloat32) {
        dispatch_norm(float{});
    } else if (topk_scales.dtype() == torch::kBFloat16) {
        dispatch_norm(__nv_bfloat16{});
    } else if (topk_scales.dtype() == torch::kFloat16) {
        dispatch_norm(__half{});
    } else {
        TORCH_CHECK(false, "Unsupported topk_scales dtype for moe_unpermute_rmsnorm");
    }
}

void rmsnorm_bf16_inplace_launch(
    torch::Tensor data,
    torch::Tensor norm_weight,
    double eps,
    bool enable_pdl
) {
    const int num_tokens = static_cast<int>(data.size(0));
    if (num_tokens == 0) return;
    c10::cuda::CUDAGuard device_guard(data.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    const int hidden_size = static_cast<int>(data.size(1));
    const int n_vec8 = hidden_size >> 3;
    const int threads = std::min(256, std::max(32, ((n_vec8 + 31) / 32) * 32));
    auto* ptr = reinterpret_cast<__nv_bfloat16*>(data.data_ptr());

    if (norm_weight.dtype() == torch::kBFloat16) {
        const auto* nw_ptr = reinterpret_cast<const __nv_bfloat16*>(norm_weight.data_ptr());
        if (enable_pdl) {
            launch_with_pdl(
                rmsnorm_bf16_inplace_kernel<__nv_bfloat16, true>,
                dim3(num_tokens), dim3(threads), 0, stream, true,
                ptr, nw_ptr, hidden_size, static_cast<float>(eps)
            );
        } else {
            launch_with_pdl(
                rmsnorm_bf16_inplace_kernel<__nv_bfloat16, false>,
                dim3(num_tokens), dim3(threads), 0, stream, false,
                ptr, nw_ptr, hidden_size, static_cast<float>(eps)
            );
        }
    } else {
        const float* nw_ptr = norm_weight.data_ptr<float>();
        if (enable_pdl) {
            launch_with_pdl(
                rmsnorm_bf16_inplace_kernel<float, true>,
                dim3(num_tokens), dim3(threads), 0, stream, true,
                ptr, nw_ptr, hidden_size, static_cast<float>(eps)
            );
        } else {
            launch_with_pdl(
                rmsnorm_bf16_inplace_kernel<float, false>,
                dim3(num_tokens), dim3(threads), 0, stream, false,
                ptr, nw_ptr, hidden_size, static_cast<float>(eps)
            );
        }
    }
}
"""

_CPP_DECL = r"""
void lowm_mxfp4_csf_moe_launch(
    torch::Tensor x_fp8,
    torch::Tensor x_sf,
    torch::Tensor topk_ids,
    torch::Tensor topk_weights,
    torch::Tensor w1_weight,
    torch::Tensor w1_bases,
    torch::Tensor w1_codes,
    torch::Tensor w1_exc_offs,
    torch::Tensor w1_exc_u16,
    torch::Tensor w1_far_offs,
    torch::Tensor w1_exc_far,
    torch::Tensor w2_weight,
    torch::Tensor w2_bases,
    torch::Tensor w2_codes,
    torch::Tensor w2_exc_offs,
    torch::Tensor w2_exc_u16,
    torch::Tensor w2_far_offs,
    torch::Tensor w2_exc_far,
    torch::Tensor mid_fp8,
    torch::Tensor mid_sf,
    torch::Tensor fc2_acc_f32,
    torch::Tensor output,
    c10::optional<torch::Tensor> post_norm_weight,
    double post_norm_eps,
    double clamp_scale,
    int64_t local_expert_offset,
    int64_t split_k,
    bool enable_pdl
);

void moe_unpermute_rmsnorm_launch(
    torch::Tensor permuted_input,
    torch::Tensor output,
    torch::Tensor expanded_to_permuted,
    torch::Tensor topk_scales,
    torch::Tensor norm_weight,
    int64_t num_tokens,
    int64_t top_k,
    double eps,
    bool enable_pdl
);

void rmsnorm_bf16_inplace_launch(
    torch::Tensor data,
    torch::Tensor norm_weight,
    double eps,
    bool enable_pdl
);
"""


@cache
def load_lowm_csf_ext():
    """Compile and cache the SM103 low-M CSF MoE and fused finalize CUDA extension."""
    return load_inline(
        name="flare_sm103_mxfp4_csf_lowm_v6",
        cpp_sources=[_CPP_DECL],
        cuda_sources=[_CUDA_SOURCE],
        functions=[
            "lowm_mxfp4_csf_moe_launch",
            "moe_unpermute_rmsnorm_launch",
            "rmsnorm_bf16_inplace_launch",
        ],
        extra_cuda_cflags=["-O3", "--use_fast_math", "-gencode=arch=compute_103a,code=sm_103a"],
        verbose=False,
    )


def select_lowm_fc2_split_k(
    num_tokens: int,
    top_k: int,
    hidden_size: int,
    intermediate_size: int,
    sm_count: int = 152,
) -> int:
    """Choose FC2 split-K factor so low-M FC2 fills multiple SM waves in a single K-chunk."""
    base_ctas = max(1, num_tokens * top_k * (hidden_size // 128))
    tiles_c = intermediate_size // 128
    # Keep each split <= 16 K-tiles (single-pass SMEM with zero inner syncthreads)
    # and launch >= 4 CTAs/SM (~608 CTAs on 152-SM GB300) for full HBM3e saturation.
    min_for_single_pass = max(1, (tiles_c + 15) // 16)
    target_ctas = sm_count * 4
    desired = max(min_for_single_pass, (target_ctas + base_ctas - 1) // base_ctas)
    best = min(tiles_c, desired)
    for cand in range(best, min(tiles_c, best * 2) + 1):
        if tiles_c % cand == 0:
            return cand
    return best


def run_lowm_mxfp4_csf_moe(
    *,
    x_fp8: torch.Tensor,
    x_sf: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    w1_weight: torch.Tensor,
    w1_bases: torch.Tensor,
    w1_codes: torch.Tensor,
    w1_exc_offsets: torch.Tensor,
    w1_exc_u16: torch.Tensor,
    w1_far_offsets: torch.Tensor,
    w1_exc_far: torch.Tensor,
    w2_weight: torch.Tensor,
    w2_bases: torch.Tensor,
    w2_codes: torch.Tensor,
    w2_exc_offsets: torch.Tensor,
    w2_exc_u16: torch.Tensor,
    w2_far_offsets: torch.Tensor,
    w2_exc_far: torch.Tensor,
    mid_fp8: torch.Tensor,
    mid_sf: torch.Tensor,
    fc2_acc_f32: torch.Tensor,
    output: torch.Tensor,
    post_norm_weight: torch.Tensor | None = None,
    post_norm_eps: float = 1e-5,
    clamp_scale: float = 16.0,
    local_expert_offset: int = 0,
    split_k: int | None = None,
    enable_pdl: bool = True,
) -> None:
    """Execute zero-permute low-M W4A8-CSF MoE into pre-allocated scratch and output."""
    num_tokens = int(topk_ids.size(0))
    top_k = int(topk_ids.size(1))
    inter_size = int(w1_weight.size(1))
    hidden_size = int(w1_weight.size(2) * 2)
    eff_split_k = (
        select_lowm_fc2_split_k(num_tokens, top_k, hidden_size, inter_size)
        if split_k is None
        else int(split_k)
    )
    load_lowm_csf_ext().lowm_mxfp4_csf_moe_launch(
        x_fp8,
        x_sf,
        topk_ids,
        topk_weights,
        w1_weight,
        w1_bases,
        w1_codes,
        w1_exc_offsets,
        w1_exc_u16,
        w1_far_offsets,
        w1_exc_far,
        w2_weight,
        w2_bases,
        w2_codes,
        w2_exc_offsets,
        w2_exc_u16,
        w2_far_offsets,
        w2_exc_far,
        mid_fp8,
        mid_sf,
        fc2_acc_f32,
        output,
        post_norm_weight,
        float(post_norm_eps),
        float(clamp_scale),
        int(local_expert_offset),
        eff_split_k,
        bool(enable_pdl),
    )


def moe_unpermute_rmsnorm(
    permuted_input: torch.Tensor,
    output: torch.Tensor,
    expanded_idx_to_permuted_idx: torch.Tensor,
    topk_scales: torch.Tensor,
    norm_weight: torch.Tensor,
    num_tokens: int,
    top_k: int,
    eps: float = 1e-5,
    enable_pdl: bool = False,
) -> None:
    """Fused deterministic weighted unpermute + RMSNorm into BF16 output."""
    load_lowm_csf_ext().moe_unpermute_rmsnorm_launch(
        permuted_input,
        output,
        expanded_idx_to_permuted_idx,
        topk_scales,
        norm_weight,
        int(num_tokens),
        int(top_k),
        float(eps),
        bool(enable_pdl),
    )


def rmsnorm_bf16_inplace(
    data: torch.Tensor,
    norm_weight: torch.Tensor,
    eps: float = 1e-5,
    enable_pdl: bool = False,
) -> None:
    """In-place vectorized BF16 RMSNorm with optional PDL wait."""
    load_lowm_csf_ext().rmsnorm_bf16_inplace_launch(
        data,
        norm_weight,
        float(eps),
        bool(enable_pdl),
    )
