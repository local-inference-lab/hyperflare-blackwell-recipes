// SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
// SPDX-License-Identifier: Apache-2.0

#include <c10/cuda/CUDAException.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <array>
#include <cmath>
#include <cstdint>
#include <mutex>

#include "fitq2_types.cuh"
#include "fitq2_unpack.cuh"
#include "kernels_decl.cuh"

namespace fitq2 {

namespace {

// Native SM80+/SM121a INT8 Tensor Core MMA: D(16x8, s32) = A(16x32, s8) * B(32x8, s8) + C(16x8, s32).
__device__ __forceinline__ void mma_m16n8k32_s8(
    int32_t& d0, int32_t& d1, int32_t& d2, int32_t& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    int32_t c0, int32_t c1, int32_t c2, int32_t c3
) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, "
        "{%4, %5, %6, %7}, "
        "{%8, %9}, "
        "{%10, %11, %12, %13};\n"
        : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "r"(c0), "r"(c1), "r"(c2), "r"(c3)
    );
}

// 16-byte-preserving XOR swizzle for 64-byte (16 uint32, BK=64) rows:
// - Keeps 4-word (16B) chunks contiguous for cp.async.16 and STS.128 (uint4)
// - Guarantees 32-way conflict-free LDS across all 32 lanes for mma.m16n8k32!
__device__ __forceinline__ int swizzle_k16(int row, int k_u32) {
    return k_u32 ^ ((row & 6) << 1);
}

// Core BM=128 x BN=64 x BK=64 Tensor Core MMA engine (256 threads = 4(M) x 2(N) warps).
// - All 256 threads decode 64x64 B in parallel (1 decode_tile_row_x4 + 1 STS.128 per thread, 0 idle!)
// - Only 2 K-steps per 128-element block (half as many __syncthreads() barriers as BK=32)
// - 2-stage cp.async overlaps DRAM fetch of next 64-col slice with decode + 16 MMAs
// - Skips M-subtile 1 (rows 64..127) automatically whenever tile_rows <= 64
// - Keeps all accumulators strictly in registers (0 local-memory traffic, 0 spill!).
template <int CodeId>
__device__ __forceinline__ void mma_tile_128x64_bk64_core(
    const uint32_t* __restrict__ matrix_streams,  // [K/16, N_total/16, W]
    int n_tiles_total,
    int n_tile_start,                             // Multiple of 4 (4 N-tiles = 64 rows)
    int K_in,
    int tile_rows,                                // 1 .. 128
    const int32_t* __restrict__ row_src_ids,      // [128] in SMEM
    const int8_t* __restrict__ A_base,            // [*, K_in]
    const float* __restrict__ A_scale_base,       // [*, K_in / 128]
    uint32_t (&raw_buf)[2][1024],                 // 8 KiB (2 stages x 4 K-tiles x 256 u32)
    uint32_t (&A_smem)[2][128][16],               // 16 KiB (2 stages x 128x64 s8)
    uint32_t (&B_smem)[64][16],                   // 4 KiB (64x64 s8)
    int tid,
    float (&lf0_a)[4], float (&lf1_a)[4], float (&lf2_a)[4], float (&lf3_a)[4],
    float (&lf0_b)[4], float (&lf1_b)[4], float (&lf2_b)[4], float (&lf3_b)[4]
) {
    using T = Fitq2CodeTraits<CodeId>;
    constexpr int kW = T::kW;
    constexpr int kTileVec4 = kW;  // (4 * kW) / 4 <= 64 chunks of 16B per K-tile

    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int warp_m = warp_id >> 1;  // 0..3
    const int warp_n = warp_id & 1;   // 0..1
    const int group_id = lane >> 2;   // 0..7
    const int tid_in_g = lane & 3;    // 0..3

    const bool has_m1 = (tile_rows > 64);

    const int ma_r0 = warp_m * 16 + group_id;
    const int ma_r1 = ma_r0 + 8;
    const int mb_r0 = ma_r0 + 64;
    const int mb_r1 = ma_r1 + 64;

    const int src_a0 = (ma_r0 < tile_rows) ? row_src_ids[ma_r0] : -1;
    const int src_a1 = (ma_r1 < tile_rows) ? row_src_ids[ma_r1] : -1;
    const int src_b0 = (mb_r0 < tile_rows) ? row_src_ids[mb_r0] : -1;
    const int src_b1 = (mb_r1 < tile_rows) ? row_src_ids[mb_r1] : -1;

#pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
        lf0_a[ni] = lf1_a[ni] = lf2_a[ni] = lf3_a[ni] = 0.0f;
        lf0_b[ni] = lf1_b[ni] = lf2_b[ni] = lf3_b[ni] = 0.0f;
    }

    const int n_blocks = K_in >> 7;
    const int total_steps = n_blocks << 1;  // 2 BK=64 slices per 128-block
    const size_t k_stride_u32 = static_cast<size_t>(n_tiles_total) * kW;
    const uint32_t* base_nt = matrix_streams + static_cast<size_t>(n_tile_start) * kW;

    // Cooperative A_smem loader (128x64 s8 = 512 chunks of 16B = 2 chunks/thread).
    // Thread tid handles rows a_row0 = tid >> 2 (0..63) and a_row1 = a_row0 + 64 (64..127), chunk a_q = tid & 3 (0..3).
    const int a_row0 = tid >> 2;          // 0..63
    const int a_row1 = a_row0 + 64;       // 64..127
    const int a_q = tid & 3;              // 0..3 (which 16B quarter of K=64)
    const int a_sw0 = swizzle_k16(a_row0, a_q << 2);
    const int a_sw1 = swizzle_k16(a_row1, a_q << 2);
    const int a_src0 = (a_row0 < tile_rows) ? row_src_ids[a_row0] : -1;
    const int a_src1 = (a_row1 < tile_rows) ? row_src_ids[a_row1] : -1;

    if (a_src0 < 0) {
        *reinterpret_cast<uint4*>(&A_smem[0][a_row0][a_sw0]) = make_uint4(0u, 0u, 0u, 0u);
        *reinterpret_cast<uint4*>(&A_smem[1][a_row0][a_sw0]) = make_uint4(0u, 0u, 0u, 0u);
    }
    if (a_src1 < 0) {
        *reinterpret_cast<uint4*>(&A_smem[0][a_row1][a_sw1]) = make_uint4(0u, 0u, 0u, 0u);
        *reinterpret_cast<uint4*>(&A_smem[1][a_row1][a_sw1]) = make_uint4(0u, 0u, 0u, 0u);
    }

    // Cooperative B raw_buf loader: 4 K-tiles x <=64 chunks of 16B -> all 256 threads, <=1 cp.async each!
    const int b_kq = tid >> 6;      // 0..3 (which K-tile in BK=64)
    const int b_vec = tid & 63;     // 0..63
    const bool do_b_load = (b_vec < kTileVec4);

    // Cooperative 64x64 B unpacker: ALL 256 threads decode 1 16-element row + 1 STS.128!
    const int u_kq = tid >> 6;      // 0..3 (which K-tile)
    const int u_nrow = tid & 63;    // 0..63
    const int u_nt = u_nrow >> 4;   // 0..3
    const int u_r = u_nrow & 15;    // 0..15
    const int u_sw = swizzle_k16(u_nrow, u_kq << 2);

    auto issue_k64 = [&](int step_idx, int stage) __attribute__((always_inline)) {
        if (do_b_load) {
            const int kt = (step_idx << 2) + b_kq;
            const uint32_t* g_ptr = base_nt + static_cast<size_t>(kt) * k_stride_u32 + (b_vec << 2);
            cp_async_cg_16(&raw_buf[stage][(b_kq << 8) + (b_vec << 2)], g_ptr);
        }
        const int k_byte_off = (step_idx << 6) + (a_q << 4);
        if (a_src0 >= 0) {
            cp_async_ca_16(&A_smem[stage][a_row0][a_sw0], A_base + static_cast<size_t>(a_src0) * K_in + k_byte_off);
        }
        if (a_src1 >= 0) {
            cp_async_ca_16(&A_smem[stage][a_row1][a_sw1], A_base + static_cast<size_t>(a_src1) * K_in + k_byte_off);
        }
        cp_async_commit();
    };

    // Prologue: load step 0 into stage 0.
    issue_k64(0, 0);
    cp_async_wait_group<0>();
    __syncthreads();

    const int n_warp_base = warp_n * 32;

    int step = 0;
    for (int b = 0; b < n_blocks; ++b) {
        int32_t c0_a[4], c1_a[4], c2_a[4], c3_a[4];
        int32_t c0_b[4], c1_b[4], c2_b[4], c3_b[4];
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            c0_a[ni] = c1_a[ni] = c2_a[ni] = c3_a[ni] = 0;
            c0_b[ni] = c1_b[ni] = c2_b[ni] = c3_b[ni] = 0;
        }

#pragma unroll 1
        for (int ks = 0; ks < 2; ++ks, ++step) {
            const int cur = ks;
            const int nxt = ks ^ 1;

            // 1. Prefetch next BK=64 slice into stage `nxt` (already free!).
            if (step + 1 < total_steps) {
                issue_k64(step + 1, nxt);
            }

            // 2. All 256 threads decode 64x64 B from raw_buf[cur] into B_smem[64][16].
            uint32_t q_s8x4[4];
            decode_tile_row_x4<CodeId, true>(&raw_buf[cur][(u_kq << 8) + u_nt * kW], u_r, q_s8x4);
            *reinterpret_cast<uint4*>(&B_smem[u_nrow][u_sw]) =
                make_uint4(q_s8x4[0], q_s8x4[1], q_s8x4[2], q_s8x4[3]);
            __syncthreads();

            // 3. Issue 2 K=32 MMA passes over B_smem[64][16] and A_smem[cur][128][16].
#pragma unroll
            for (int kh = 0; kh < 2; ++kh) {
                const int k_off = kh << 3;  // 0 or 8
                // Sub-tile 0: M-rows 0..63
                {
                    const uint32_t a0 = A_smem[cur][ma_r0][swizzle_k16(ma_r0, k_off + tid_in_g)];
                    const uint32_t a1 = A_smem[cur][ma_r1][swizzle_k16(ma_r1, k_off + tid_in_g)];
                    const uint32_t a2 = A_smem[cur][ma_r0][swizzle_k16(ma_r0, k_off + 4 + tid_in_g)];
                    const uint32_t a3 = A_smem[cur][ma_r1][swizzle_k16(ma_r1, k_off + 4 + tid_in_g)];
#pragma unroll
                    for (int ni = 0; ni < 4; ++ni) {
                        const int n_row = n_warp_base + ni * 8 + group_id;
                        const uint32_t b0 = B_smem[n_row][swizzle_k16(n_row, k_off + tid_in_g)];
                        const uint32_t b1 = B_smem[n_row][swizzle_k16(n_row, k_off + 4 + tid_in_g)];
                        mma_m16n8k32_s8(
                            c0_a[ni], c1_a[ni], c2_a[ni], c3_a[ni],
                            a0, a1, a2, a3,
                            b0, b1,
                            c0_a[ni], c1_a[ni], c2_a[ni], c3_a[ni]
                        );
                    }
                }
                // Sub-tile 1: M-rows 64..127 (skipped when tile_rows <= 64)
                if (has_m1) {
                    const uint32_t a0 = A_smem[cur][mb_r0][swizzle_k16(mb_r0, k_off + tid_in_g)];
                    const uint32_t a1 = A_smem[cur][mb_r1][swizzle_k16(mb_r1, k_off + tid_in_g)];
                    const uint32_t a2 = A_smem[cur][mb_r0][swizzle_k16(mb_r0, k_off + 4 + tid_in_g)];
                    const uint32_t a3 = A_smem[cur][mb_r1][swizzle_k16(mb_r1, k_off + 4 + tid_in_g)];
#pragma unroll
                    for (int ni = 0; ni < 4; ++ni) {
                        const int n_row = n_warp_base + ni * 8 + group_id;
                        const uint32_t b0 = B_smem[n_row][swizzle_k16(n_row, k_off + tid_in_g)];
                        const uint32_t b1 = B_smem[n_row][swizzle_k16(n_row, k_off + 4 + tid_in_g)];
                        mma_m16n8k32_s8(
                            c0_b[ni], c1_b[ni], c2_b[ni], c3_b[ni],
                            a0, a1, a2, a3,
                            b0, b1,
                            c0_b[ni], c1_b[ni], c2_b[ni], c3_b[ni]
                        );
                    }
                }
            }

            if (step + 1 < total_steps) {
                cp_async_wait_group<0>();
            }
            __syncthreads();
        }

        const float sca0 = (src_a0 >= 0) ? __ldg(A_scale_base + static_cast<size_t>(src_a0) * n_blocks + b) : 0.0f;
        const float sca1 = (src_a1 >= 0) ? __ldg(A_scale_base + static_cast<size_t>(src_a1) * n_blocks + b) : 0.0f;
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            lf0_a[ni] = fmaf(sca0, static_cast<float>(c0_a[ni]), lf0_a[ni]);
            lf1_a[ni] = fmaf(sca0, static_cast<float>(c1_a[ni]), lf1_a[ni]);
            lf2_a[ni] = fmaf(sca1, static_cast<float>(c2_a[ni]), lf2_a[ni]);
            lf3_a[ni] = fmaf(sca1, static_cast<float>(c3_a[ni]), lf3_a[ni]);
        }

        if (has_m1) {
            const float scb0 = (src_b0 >= 0) ? __ldg(A_scale_base + static_cast<size_t>(src_b0) * n_blocks + b) : 0.0f;
            const float scb1 = (src_b1 >= 0) ? __ldg(A_scale_base + static_cast<size_t>(src_b1) * n_blocks + b) : 0.0f;
#pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                lf0_b[ni] = fmaf(scb0, static_cast<float>(c0_b[ni]), lf0_b[ni]);
                lf1_b[ni] = fmaf(scb0, static_cast<float>(c1_b[ni]), lf1_b[ni]);
                lf2_b[ni] = fmaf(scb1, static_cast<float>(c2_b[ni]), lf2_b[ni]);
                lf3_b[ni] = fmaf(scb1, static_cast<float>(c3_b[ni]), lf3_b[ni]);
            }
        }
    }
}

struct GuGemmSmem {
    alignas(16) uint32_t raw_buf[2][1024];   // 8 KiB
    alignas(16) uint32_t A_smem[2][128][16]; // 16 KiB
    alignas(16) uint32_t B_smem[64][16];     // 4 KiB
    int32_t row_tokens[PREFILL_BM];          // 512 B
    int32_t row_slots[PREFILL_BM];           // 512 B
};  // Total: 29 KiB (2 CTAs/SM fit in default 64 KiB carveout!)

// Write 128x64 MMA result directly to global FP32 buffer gu_out[slot, N_total] (0 stack frame!).
template <int CodeId>
__device__ __forceinline__ void mma_128x64_to_global_f32(
    const uint32_t* __restrict__ matrix_streams,
    int n_tiles_total,
    int n_tile_start,
    int K_in,
    int N_total,
    int col_start,
    int tile_rows,
    const int8_t* __restrict__ A_base,
    const float* __restrict__ A_scale_base,
    GuGemmSmem& S,
    float* __restrict__ out_f32,
    int tid
) {
    float lf0_a[4], lf1_a[4], lf2_a[4], lf3_a[4];
    float lf0_b[4], lf1_b[4], lf2_b[4], lf3_b[4];
    mma_tile_128x64_bk64_core<CodeId>(
        matrix_streams, n_tiles_total, n_tile_start, K_in, tile_rows,
        S.row_tokens, A_base, A_scale_base, S.raw_buf, S.A_smem, S.B_smem, tid,
        lf0_a, lf1_a, lf2_a, lf3_a, lf0_b, lf1_b, lf2_b, lf3_b
    );

    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int warp_m = warp_id >> 1;
    const int warp_n = warp_id & 1;
    const int group_id = lane >> 2;
    const int tid_in_g = lane & 3;
    const int n_base = col_start + warp_n * 32 + 2 * tid_in_g;

    const int ma_r0 = warp_m * 16 + group_id;
    const int ma_r1 = ma_r0 + 8;
    if (ma_r0 < tile_rows) {
        float* p = out_f32 + static_cast<size_t>(S.row_slots[ma_r0]) * N_total + n_base;
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            p[ni * 8 + 0] = lf0_a[ni];
            p[ni * 8 + 1] = lf1_a[ni];
        }
    }
    if (ma_r1 < tile_rows) {
        float* p = out_f32 + static_cast<size_t>(S.row_slots[ma_r1]) * N_total + n_base;
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            p[ni * 8 + 0] = lf2_a[ni];
            p[ni * 8 + 1] = lf3_a[ni];
        }
    }

    if (tile_rows > 64) {
        const int mb_r0 = ma_r0 + 64;
        const int mb_r1 = ma_r1 + 64;
        if (mb_r0 < tile_rows) {
            float* p = out_f32 + static_cast<size_t>(S.row_slots[mb_r0]) * N_total + n_base;
#pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                p[ni * 8 + 0] = lf0_b[ni];
                p[ni * 8 + 1] = lf1_b[ni];
            }
        }
        if (mb_r1 < tile_rows) {
            float* p = out_f32 + static_cast<size_t>(S.row_slots[mb_r1]) * N_total + n_base;
#pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                p[ni * 8 + 0] = lf2_b[ni];
                p[ni * 8 + 1] = lf3_b[ni];
            }
        }
    }
}

__device__ __noinline__ void dispatch_mma_128x64_to_global_f32(
    uint8_t code_id,
    const uint32_t* __restrict__ matrix_streams,
    int n_tiles_total,
    int n_tile_start,
    int K_in,
    int N_total,
    int col_start,
    int tile_rows,
    const int8_t* __restrict__ A_base,
    const float* __restrict__ A_scale_base,
    GuGemmSmem& S,
    float* __restrict__ out_f32,
    int tid
) {
    switch (code_id) {
        case CODE_FQ3:    mma_128x64_to_global_f32<CODE_FQ3>(matrix_streams, n_tiles_total, n_tile_start, K_in, N_total, col_start, tile_rows, A_base, A_scale_base, S, out_f32, tid); return;
        case CODE_FQ3P5:  mma_128x64_to_global_f32<CODE_FQ3P5>(matrix_streams, n_tiles_total, n_tile_start, K_in, N_total, col_start, tile_rows, A_base, A_scale_base, S, out_f32, tid); return;
        case CODE_FQ2P5:  mma_128x64_to_global_f32<CODE_FQ2P5>(matrix_streams, n_tiles_total, n_tile_start, K_in, N_total, col_start, tile_rows, A_base, A_scale_base, S, out_f32, tid); return;
        case CODE_FQ2:    mma_128x64_to_global_f32<CODE_FQ2>(matrix_streams, n_tiles_total, n_tile_start, K_in, N_total, col_start, tile_rows, A_base, A_scale_base, S, out_f32, tid); return;
        case CODE_FQ4:    mma_128x64_to_global_f32<CODE_FQ4>(matrix_streams, n_tiles_total, n_tile_start, K_in, N_total, col_start, tile_rows, A_base, A_scale_base, S, out_f32, tid); return;
        case CODE_FQ4P5:  mma_128x64_to_global_f32<CODE_FQ4P5>(matrix_streams, n_tiles_total, n_tile_start, K_in, N_total, col_start, tile_rows, A_base, A_scale_base, S, out_f32, tid); return;
        case CODE_FQ1P75: mma_128x64_to_global_f32<CODE_FQ1P75>(matrix_streams, n_tiles_total, n_tile_start, K_in, N_total, col_start, tile_rows, A_base, A_scale_base, S, out_f32, tid); return;
        case CODE_FQ1P5:  mma_128x64_to_global_f32<CODE_FQ1P5>(matrix_streams, n_tiles_total, n_tile_start, K_in, N_total, col_start, tile_rows, A_base, A_scale_base, S, out_f32, tid); return;
        case CODE_FQ1P25: mma_128x64_to_global_f32<CODE_FQ1P25>(matrix_streams, n_tiles_total, n_tile_start, K_in, N_total, col_start, tile_rows, A_base, A_scale_base, S, out_f32, tid); return;
        case CODE_FQ1:    mma_128x64_to_global_f32<CODE_FQ1>(matrix_streams, n_tiles_total, n_tile_start, K_in, N_total, col_start, tile_rows, A_base, A_scale_base, S, out_f32, tid); return;
        case CODE_FQ0P75: mma_128x64_to_global_f32<CODE_FQ0P75>(matrix_streams, n_tiles_total, n_tile_start, K_in, N_total, col_start, tile_rows, A_base, A_scale_base, S, out_f32, tid); return;
        case CODE_FQ0P5:  mma_128x64_to_global_f32<CODE_FQ0P5>(matrix_streams, n_tiles_total, n_tile_start, K_in, N_total, col_start, tile_rows, A_base, A_scale_base, S, out_f32, tid); return;
        case CODE_FQ5:    mma_128x64_to_global_f32<CODE_FQ5>(matrix_streams, n_tiles_total, n_tile_start, K_in, N_total, col_start, tile_rows, A_base, A_scale_base, S, out_f32, tid); return;
        case CODE_FQ5P5:  mma_128x64_to_global_f32<CODE_FQ5P5>(matrix_streams, n_tiles_total, n_tile_start, K_in, N_total, col_start, tile_rows, A_base, A_scale_base, S, out_f32, tid); return;
        case CODE_FQ6:    mma_128x64_to_global_f32<CODE_FQ6>(matrix_streams, n_tiles_total, n_tile_start, K_in, N_total, col_start, tile_rows, A_base, A_scale_base, S, out_f32, tid); return;
        case CODE_PLAIN8: mma_128x64_to_global_f32<CODE_PLAIN8>(matrix_streams, n_tiles_total, n_tile_start, K_in, N_total, col_start, tile_rows, A_base, A_scale_base, S, out_f32, tid); return;
        default: return;
    }
}

struct DownTileSmem {
    __nv_bfloat16 C_lo_scaled[PREFILL_BM][64];  // 16 KiB (BF16: pre-scaled y = sr*(acc - centre*cterm), full FP32 exponent range)
    union {
        struct {
            alignas(16) uint32_t raw_buf[2][1024];   // 8 KiB (BK=64)
            alignas(16) uint32_t A_smem[2][128][16]; // 16 KiB (BK=64)
            alignas(16) uint32_t B_smem[64][16];     // 4 KiB (BK=64)
        } mma;
        struct {
            float C_hi[32][64];                      // 8 KiB (chunks of 32 rows)
            float fwht[2][128];                      // 1 KiB
        } epi;
    } work;
    int32_t row_slots[PREFILL_BM];       // 512 B
    float row_weights[PREFILL_BM];       // 512 B
    float row_cterm[PREFILL_BM];         // 512 B
    Fitq2MatrixDesc desc_dn;             // 32 B
};  // Total: 46,624 B <= 48 KiB static SMEM; 2 CTAs/SM = 93.2 KiB <= 99 KiB with MaxShared carveout!

// Pass 0 of down_prefill: compute cols 0..63, apply sr*(acc - centre*cterm), store BF16 into S.C_lo_scaled.
template <int CodeId>
__device__ __forceinline__ void mma_128x64_down_lo(
    const uint32_t* __restrict__ stream_slab,
    const float* __restrict__ s_row_slab,
    const int8_t* __restrict__ A_base,
    const float* __restrict__ A_scale_base,
    DownTileSmem& S,
    int K_in,
    int H,
    int blk,
    int tile_rows,
    int tid
) {
    const uint32_t* dn_streams = stream_slab + S.desc_dn.stream_offset_u32;
    const int n_tiles_total = H >> 4;
    const int nt_lo = blk << 3;

    float lf0_a[4], lf1_a[4], lf2_a[4], lf3_a[4];
    float lf0_b[4], lf1_b[4], lf2_b[4], lf3_b[4];
    mma_tile_128x64_bk64_core<CodeId>(
        dn_streams, n_tiles_total, nt_lo, K_in, tile_rows,
        S.row_slots, A_base, A_scale_base,
        S.work.mma.raw_buf, S.work.mma.A_smem, S.work.mma.B_smem, tid,
        lf0_a, lf1_a, lf2_a, lf3_a, lf0_b, lf1_b, lf2_b, lf3_b
    );

    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int warp_m = warp_id >> 1;
    const int warp_n = warp_id & 1;
    const int group_id = lane >> 2;
    const int tid_in_g = lane & 3;
    const int n_base = warp_n * 32 + 2 * tid_in_g;

    const float* sr_base = s_row_slab + S.desc_dn.s_row_offset + (blk << 7);
    const float unit = S.desc_dn.unit;
    const float ce = S.desc_dn.centre_eff;

    const int ma_r0 = warp_m * 16 + group_id;
    const int ma_r1 = ma_r0 + 8;
    const float ct_a0 = (ma_r0 < tile_rows) ? (ce * S.row_cterm[ma_r0]) : 0.0f;
    const float ct_a1 = (ma_r1 < tile_rows) ? (ce * S.row_cterm[ma_r1]) : 0.0f;
#pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
        const int c0 = n_base + ni * 8;
        const float sr0 = sr_base[c0] * unit;
        const float sr1 = sr_base[c0 + 1] * unit;
        S.C_lo_scaled[ma_r0][c0]     = __float2bfloat16(sr0 * (lf0_a[ni] - ct_a0));
        S.C_lo_scaled[ma_r0][c0 + 1] = __float2bfloat16(sr1 * (lf1_a[ni] - ct_a0));
        S.C_lo_scaled[ma_r1][c0]     = __float2bfloat16(sr0 * (lf2_a[ni] - ct_a1));
        S.C_lo_scaled[ma_r1][c0 + 1] = __float2bfloat16(sr1 * (lf3_a[ni] - ct_a1));
    }
    if (tile_rows > 64) {
        const int mb_r0 = ma_r0 + 64;
        const int mb_r1 = ma_r1 + 64;
        const float ct_b0 = (mb_r0 < tile_rows) ? (ce * S.row_cterm[mb_r0]) : 0.0f;
        const float ct_b1 = (mb_r1 < tile_rows) ? (ce * S.row_cterm[mb_r1]) : 0.0f;
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const int c0 = n_base + ni * 8;
            const float sr0 = sr_base[c0] * unit;
            const float sr1 = sr_base[c0 + 1] * unit;
            S.C_lo_scaled[mb_r0][c0]     = __float2bfloat16(sr0 * (lf0_b[ni] - ct_b0));
            S.C_lo_scaled[mb_r0][c0 + 1] = __float2bfloat16(sr1 * (lf1_b[ni] - ct_b0));
            S.C_lo_scaled[mb_r1][c0]     = __float2bfloat16(sr0 * (lf2_b[ni] - ct_b1));
            S.C_lo_scaled[mb_r1][c0 + 1] = __float2bfloat16(sr1 * (lf3_b[ni] - ct_b1));
        }
    }
    __syncthreads();
}

// Pass 1 of down_prefill: compute cols 64..127 -> combine with S.C_lo_scaled -> FWHT-128 -> BF16 slot_out.
template <int CodeId>
__device__ __forceinline__ void mma_128x64_down_hi_and_epilogue(
    const uint32_t* __restrict__ stream_slab,
    const float* __restrict__ s_row_slab,
    const uint32_t* __restrict__ signs_slab,
    const int8_t* __restrict__ A_base,
    const float* __restrict__ A_scale_base,
    __nv_bfloat16* __restrict__ slot_out,
    DownTileSmem& S,
    int K_in,
    int H,
    int blk,
    int tile_rows,
    int tid
) {
    const uint32_t* dn_streams = stream_slab + S.desc_dn.stream_offset_u32;
    const int n_tiles_total = H >> 4;
    const int nt_hi = (blk << 3) + 4;

    float lf0_a[4], lf1_a[4], lf2_a[4], lf3_a[4];
    float lf0_b[4], lf1_b[4], lf2_b[4], lf3_b[4];
    mma_tile_128x64_bk64_core<CodeId>(
        dn_streams, n_tiles_total, nt_hi, K_in, tile_rows,
        S.row_slots, A_base, A_scale_base,
        S.work.mma.raw_buf, S.work.mma.A_smem, S.work.mma.B_smem, tid,
        lf0_a, lf1_a, lf2_a, lf3_a, lf0_b, lf1_b, lf2_b, lf3_b
    );

    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int warp_m = warp_id >> 1;
    const int warp_n = warp_id & 1;
    const int group_id = lane >> 2;
    const int tid_in_g = lane & 3;
    const int n_base = warp_n * 32 + 2 * tid_in_g;

    const int grp = tid >> 7;
    const int col = tid & 127;
    const int out_row = (blk << 7) + col;

    const float sr = s_row_slab[S.desc_dn.s_row_offset + out_row] * S.desc_dn.unit;
    const float centre_eff = S.desc_dn.centre_eff;
    const uint8_t rot_out_log2 = S.desc_dn.rot_out_log2;
    const float os = (S.desc_dn.flags & FLAG_HAS_OUT_SIGNS)
        ? sign_bit_mult(signs_slab + S.desc_dn.out_signs_offset, out_row)
        : 1.0f;

    const int n_chunks = (tile_rows + 31) >> 5;
    for (int ch = 0; ch < n_chunks; ++ch) {
        const int sub = ch >> 1;
        const int hm = ch & 1;
        if ((warp_m >> 1) == hm) {
            const int local_wm = warp_m & 1;
            const int lr0 = local_wm * 16 + group_id;
            const int lr1 = lr0 + 8;
            if (sub == 0) {
#pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    S.work.epi.C_hi[lr0][n_base + ni * 8 + 0] = lf0_a[ni];
                    S.work.epi.C_hi[lr0][n_base + ni * 8 + 1] = lf1_a[ni];
                    S.work.epi.C_hi[lr1][n_base + ni * 8 + 0] = lf2_a[ni];
                    S.work.epi.C_hi[lr1][n_base + ni * 8 + 1] = lf3_a[ni];
                }
            } else {
#pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    S.work.epi.C_hi[lr0][n_base + ni * 8 + 0] = lf0_b[ni];
                    S.work.epi.C_hi[lr0][n_base + ni * 8 + 1] = lf1_b[ni];
                    S.work.epi.C_hi[lr1][n_base + ni * 8 + 0] = lf2_b[ni];
                    S.work.epi.C_hi[lr1][n_base + ni * 8 + 1] = lf3_b[ni];
                }
            }
        }
        __syncthreads();

        const int r_base = ch * 32;
        const int rem = tile_rows - r_base;
        const int pairs = ((rem > 32 ? 32 : rem) + 1) >> 1;
        for (int p = 0; p < pairs; ++p) {
            const int lr = p * 2 + grp;
            const int r = r_base + lr;
            const bool valid = (r < tile_rows);
            float y = 0.0f;
            if (valid) {
                if (col < 64) {
                    y = __bfloat162float(S.C_lo_scaled[r][col]);
                } else {
                    y = sr * (S.work.epi.C_hi[lr][col - 64] - centre_eff * S.row_cterm[r]);
                }
            }
            if (rot_out_log2 == 7) {
                y = fwht128_block(y, S.work.epi.fwht[grp], col) * os;
            }
            if (valid) {
                const int slot = S.row_slots[r];
                slot_out[static_cast<size_t>(slot) * H + out_row] = __float2bfloat16(S.row_weights[r] * y);
            }
        }
        __syncthreads();
    }
}

__device__ __noinline__ void dispatch_mma_128x64_down(
    uint8_t code_id,
    const uint32_t* __restrict__ stream_slab,
    const float* __restrict__ s_row_slab,
    const uint32_t* __restrict__ signs_slab,
    const int8_t* __restrict__ A_base,
    const float* __restrict__ A_scale_base,
    __nv_bfloat16* __restrict__ slot_out,
    DownTileSmem& S,
    int K_in,
    int H,
    int blk,
    int tile_rows,
    int tid
) {
    switch (code_id) {
        case CODE_FQ3: mma_128x64_down_lo<CODE_FQ3>(stream_slab, s_row_slab, A_base, A_scale_base, S, K_in, H, blk, tile_rows, tid); mma_128x64_down_hi_and_epilogue<CODE_FQ3>(stream_slab, s_row_slab, signs_slab, A_base, A_scale_base, slot_out, S, K_in, H, blk, tile_rows, tid); return;
        case CODE_FQ3P5: mma_128x64_down_lo<CODE_FQ3P5>(stream_slab, s_row_slab, A_base, A_scale_base, S, K_in, H, blk, tile_rows, tid); mma_128x64_down_hi_and_epilogue<CODE_FQ3P5>(stream_slab, s_row_slab, signs_slab, A_base, A_scale_base, slot_out, S, K_in, H, blk, tile_rows, tid); return;
        case CODE_FQ2P5: mma_128x64_down_lo<CODE_FQ2P5>(stream_slab, s_row_slab, A_base, A_scale_base, S, K_in, H, blk, tile_rows, tid); mma_128x64_down_hi_and_epilogue<CODE_FQ2P5>(stream_slab, s_row_slab, signs_slab, A_base, A_scale_base, slot_out, S, K_in, H, blk, tile_rows, tid); return;
        case CODE_FQ2: mma_128x64_down_lo<CODE_FQ2>(stream_slab, s_row_slab, A_base, A_scale_base, S, K_in, H, blk, tile_rows, tid); mma_128x64_down_hi_and_epilogue<CODE_FQ2>(stream_slab, s_row_slab, signs_slab, A_base, A_scale_base, slot_out, S, K_in, H, blk, tile_rows, tid); return;
        case CODE_FQ4: mma_128x64_down_lo<CODE_FQ4>(stream_slab, s_row_slab, A_base, A_scale_base, S, K_in, H, blk, tile_rows, tid); mma_128x64_down_hi_and_epilogue<CODE_FQ4>(stream_slab, s_row_slab, signs_slab, A_base, A_scale_base, slot_out, S, K_in, H, blk, tile_rows, tid); return;
        case CODE_FQ4P5: mma_128x64_down_lo<CODE_FQ4P5>(stream_slab, s_row_slab, A_base, A_scale_base, S, K_in, H, blk, tile_rows, tid); mma_128x64_down_hi_and_epilogue<CODE_FQ4P5>(stream_slab, s_row_slab, signs_slab, A_base, A_scale_base, slot_out, S, K_in, H, blk, tile_rows, tid); return;
        case CODE_FQ1P75: mma_128x64_down_lo<CODE_FQ1P75>(stream_slab, s_row_slab, A_base, A_scale_base, S, K_in, H, blk, tile_rows, tid); mma_128x64_down_hi_and_epilogue<CODE_FQ1P75>(stream_slab, s_row_slab, signs_slab, A_base, A_scale_base, slot_out, S, K_in, H, blk, tile_rows, tid); return;
        case CODE_FQ1P5: mma_128x64_down_lo<CODE_FQ1P5>(stream_slab, s_row_slab, A_base, A_scale_base, S, K_in, H, blk, tile_rows, tid); mma_128x64_down_hi_and_epilogue<CODE_FQ1P5>(stream_slab, s_row_slab, signs_slab, A_base, A_scale_base, slot_out, S, K_in, H, blk, tile_rows, tid); return;
        case CODE_FQ1P25: mma_128x64_down_lo<CODE_FQ1P25>(stream_slab, s_row_slab, A_base, A_scale_base, S, K_in, H, blk, tile_rows, tid); mma_128x64_down_hi_and_epilogue<CODE_FQ1P25>(stream_slab, s_row_slab, signs_slab, A_base, A_scale_base, slot_out, S, K_in, H, blk, tile_rows, tid); return;
        case CODE_FQ1: mma_128x64_down_lo<CODE_FQ1>(stream_slab, s_row_slab, A_base, A_scale_base, S, K_in, H, blk, tile_rows, tid); mma_128x64_down_hi_and_epilogue<CODE_FQ1>(stream_slab, s_row_slab, signs_slab, A_base, A_scale_base, slot_out, S, K_in, H, blk, tile_rows, tid); return;
        case CODE_FQ0P75: mma_128x64_down_lo<CODE_FQ0P75>(stream_slab, s_row_slab, A_base, A_scale_base, S, K_in, H, blk, tile_rows, tid); mma_128x64_down_hi_and_epilogue<CODE_FQ0P75>(stream_slab, s_row_slab, signs_slab, A_base, A_scale_base, slot_out, S, K_in, H, blk, tile_rows, tid); return;
        case CODE_FQ0P5: mma_128x64_down_lo<CODE_FQ0P5>(stream_slab, s_row_slab, A_base, A_scale_base, S, K_in, H, blk, tile_rows, tid); mma_128x64_down_hi_and_epilogue<CODE_FQ0P5>(stream_slab, s_row_slab, signs_slab, A_base, A_scale_base, slot_out, S, K_in, H, blk, tile_rows, tid); return;
        case CODE_FQ5: mma_128x64_down_lo<CODE_FQ5>(stream_slab, s_row_slab, A_base, A_scale_base, S, K_in, H, blk, tile_rows, tid); mma_128x64_down_hi_and_epilogue<CODE_FQ5>(stream_slab, s_row_slab, signs_slab, A_base, A_scale_base, slot_out, S, K_in, H, blk, tile_rows, tid); return;
        case CODE_FQ5P5: mma_128x64_down_lo<CODE_FQ5P5>(stream_slab, s_row_slab, A_base, A_scale_base, S, K_in, H, blk, tile_rows, tid); mma_128x64_down_hi_and_epilogue<CODE_FQ5P5>(stream_slab, s_row_slab, signs_slab, A_base, A_scale_base, slot_out, S, K_in, H, blk, tile_rows, tid); return;
        case CODE_FQ6: mma_128x64_down_lo<CODE_FQ6>(stream_slab, s_row_slab, A_base, A_scale_base, S, K_in, H, blk, tile_rows, tid); mma_128x64_down_hi_and_epilogue<CODE_FQ6>(stream_slab, s_row_slab, signs_slab, A_base, A_scale_base, slot_out, S, K_in, H, blk, tile_rows, tid); return;
        case CODE_PLAIN8: mma_128x64_down_lo<CODE_PLAIN8>(stream_slab, s_row_slab, A_base, A_scale_base, S, K_in, H, blk, tile_rows, tid); mma_128x64_down_hi_and_epilogue<CODE_PLAIN8>(stream_slab, s_row_slab, signs_slab, A_base, A_scale_base, slot_out, S, K_in, H, blk, tile_rows, tid); return;
        default: return;
    }
}

}  // namespace

// Step B0a: Count routes per expert (CUDA-graph safe, zero host sync).
__global__ void fitq2_prefill_count_kernel(
    const int32_t* __restrict__ topk_ids,  // [M * top_k]
    int total_slots,
    int num_experts,
    int32_t* __restrict__ counts           // [num_experts] (zeroed beforehand)
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_slots) {
        return;
    }
    const int e = topk_ids[idx];
    if (e >= 0 && e < num_experts) {
        atomicAdd(&counts[e], 1);
    }
}

// Step B0b: Warp-parallel exclusive scan of counts[0..E-1] -> offsets[0..E] and build BM tile descriptors.
__global__ void fitq2_prefill_plan_tiles_kernel(
    int32_t* __restrict__ counts,          // [E] (reset to 0 as scatter write cursors)
    int32_t* __restrict__ offsets,         // [E + 1]
    int32_t* __restrict__ tile_expert,     // [max_tiles]
    int32_t* __restrict__ tile_rows,       // [max_tiles]
    int32_t* __restrict__ tile_slot_start, // [max_tiles]
    int32_t* __restrict__ total_tiles_out, // [1]
    int num_experts,
    int bm
) {
    if (blockIdx.x != 0) {
        return;
    }
    const int lane = threadIdx.x;
    int slot_base = 0;
    int tile_base = 0;

    for (int base = 0; base < num_experts; base += 32) {
        const int e = base + lane;
        const int cnt = (e < num_experts) ? counts[e] : 0;
        const int ntiles = (cnt > 0) ? ((cnt + bm - 1) / bm) : 0;

        int c_scan = cnt;
        int t_scan = ntiles;
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const int c_up = __shfl_up_sync(0xFFFFFFFFu, c_scan, off);
            const int t_up = __shfl_up_sync(0xFFFFFFFFu, t_scan, off);
            if (lane >= off) {
                c_scan += c_up;
                t_scan += t_up;
            }
        }

        const int my_slot_start = slot_base + (c_scan - cnt);
        const int my_tile_start = tile_base + (t_scan - ntiles);

        if (e < num_experts) {
            offsets[e] = my_slot_start;
            counts[e] = 0;
            int rem = cnt;
            int start = my_slot_start;
            for (int ti = 0; ti < ntiles; ++ti) {
                const int take = (rem > bm) ? bm : rem;
                tile_expert[my_tile_start + ti] = e;
                tile_rows[my_tile_start + ti] = take;
                tile_slot_start[my_tile_start + ti] = start;
                start += take;
                rem -= take;
            }
        }

        slot_base += __shfl_sync(0xFFFFFFFFu, c_scan, 31);
        tile_base += __shfl_sync(0xFFFFFFFFu, t_scan, 31);
    }

    if (lane == 0) {
        offsets[num_experts] = slot_base;
        total_tiles_out[0] = tile_base;
    }
}

// Step B0c: Scatter routes into expert-grouped sorted arrays.
__global__ void fitq2_prefill_scatter_kernel(
    const int32_t* __restrict__ topk_ids,      // [M * top_k]
    const float* __restrict__ topk_weights,    // [M * top_k]
    const int32_t* __restrict__ offsets,       // [E + 1]
    int32_t* __restrict__ cursors,             // [E] (zeroed by plan kernel)
    int total_slots,
    int num_experts,
    int top_k,
    int32_t* __restrict__ sorted_slots,        // [total_slots]
    int32_t* __restrict__ sorted_tokens,       // [total_slots]
    float* __restrict__ sorted_weights         // [total_slots]
) {
    const int slot = blockIdx.x * blockDim.x + threadIdx.x;
    if (slot >= total_slots) {
        return;
    }
    const int e = topk_ids[slot];
    if (e < 0 || e >= num_experts) {
        return;
    }
    const int pos = offsets[e] + atomicAdd(&cursors[e], 1);
    sorted_slots[pos] = slot;
    sorted_tokens[pos] = slot / top_k;
    sorted_weights[pos] = topk_weights[slot];
}

// Prefill Kernel B1a: 2-stage cp.async BM=128 x BN=64 x BK=64 pure Tensor-Core gate_up GEMM.
// Grid: (max_prefill_tiles, (2 * I_local) / 64), Block: 256 threads (29 KiB SMEM, 0 stack frame, 0 spill).
__global__ __launch_bounds__(256, 2) void fitq2_gate_up_gemm_prefill_sm121_kernel(
    const int32_t* __restrict__ total_tiles,
    const int32_t* __restrict__ tile_expert,
    const int32_t* __restrict__ tile_rows_arr,
    const int32_t* __restrict__ tile_slot_start,
    const int32_t* __restrict__ sorted_slots,
    const int32_t* __restrict__ sorted_tokens,
    const uint32_t* __restrict__ stream_slab,
    const Fitq2MatrixDesc* __restrict__ descs,
    const int8_t* __restrict__ act_i8,       // [M, H]
    const float* __restrict__ act_scale,     // [M, H / 128]
    int H,
    int I_local,
    float* __restrict__ gu_out               // [M * top_k, 2 * I_local] (aliases slot_out)
) {
    const int tile_idx = blockIdx.x;
    if (tile_idx >= total_tiles[0]) {
        return;
    }

    __shared__ GuGemmSmem S;

    const int n_blk64 = blockIdx.y;
    const int tid = threadIdx.x;
    const int expert_id = tile_expert[tile_idx];
    const int nrows = tile_rows_arr[tile_idx];
    const int s_start = tile_slot_start[tile_idx];

    if (tid < nrows) {
        S.row_tokens[tid] = sorted_tokens[s_start + tid];
        S.row_slots[tid] = sorted_slots[s_start + tid];
    }
    __syncthreads();

    const Fitq2MatrixDesc desc_gu = descs[2 * expert_id + 0];
    const uint32_t* gu_streams = stream_slab + desc_gu.stream_offset_u32;
    const int two_il = 2 * I_local;
    const int n_tiles_total = two_il >> 4;
    const int nt_start = n_blk64 << 2;
    const int col_start = n_blk64 << 6;

    dispatch_mma_128x64_to_global_f32(
        desc_gu.code_id, gu_streams, n_tiles_total, nt_start, H, two_il, col_start,
        nrows, act_i8, act_scale, S, gu_out, tid
    );
}

// Prefill Kernel B1b: High-occupancy epilogue for gate_up.
// Grid: (M * top_k, I_local / 128), Block: 128 threads.
__global__ __launch_bounds__(128, 6) void fitq2_gate_up_epilogue_prefill_sm121_kernel(
    const int32_t* __restrict__ topk_ids,    // [M * top_k]
    const float* __restrict__ s_row_slab,
    const uint32_t* __restrict__ signs_slab,
    const Fitq2MatrixDesc* __restrict__ descs,
    const float* __restrict__ act_cterm,     // [M]
    const float* __restrict__ gu_out,        // [M * top_k, 2 * I_local]
    int I_local,
    int num_experts,
    int top_k,
    float swiglu_limit,
    int8_t* __restrict__ mid_i8,             // [M * top_k, I_local]
    float* __restrict__ mid_scale,           // [M * top_k, I_local / 128]
    float* __restrict__ mid_sum              // [M * top_k, I_local / 128]
) {
    __shared__ float smem_fwht[128];
    __shared__ float smem_red[4];

    const int blk = blockIdx.y;
    const int slot = blockIdx.x;
    const int tid = threadIdx.x;
    const int expert_id = topk_ids[slot];
    const int il_blocks = I_local >> 7;

    if (expert_id < 0 || expert_id >= num_experts) {
        mid_i8[static_cast<size_t>(slot) * I_local + (blk << 7) + tid] = 0;
        if (tid == 0) {
            mid_scale[static_cast<size_t>(slot) * il_blocks + blk] = 0.0f;
            mid_sum[static_cast<size_t>(slot) * il_blocks + blk] = 0.0f;
        }
        return;
    }

    const int m = slot / top_k;
    const int two_il = 2 * I_local;
    const int row_g = (blk << 7) + tid;
    const int row_u = I_local + row_g;
    const float* slot_gu = gu_out + static_cast<size_t>(slot) * two_il;

    const Fitq2MatrixDesc desc_gu = descs[2 * expert_id + 0];
    const Fitq2MatrixDesc desc_dn = descs[2 * expert_id + 1];
    const float* gu_s_row = s_row_slab + desc_gu.s_row_offset;
    const uint32_t* gu_out_signs = (desc_gu.flags & FLAG_HAS_OUT_SIGNS)
        ? (signs_slab + desc_gu.out_signs_offset)
        : nullptr;
    const float c_term = act_cterm[m];

    float g = gu_s_row[row_g] * desc_gu.unit * (slot_gu[row_g] - desc_gu.centre_eff * c_term);
    float u = gu_s_row[row_u] * desc_gu.unit * (slot_gu[row_u] - desc_gu.centre_eff * c_term);

    if (desc_gu.rot_out_log2 == 7) {
        g = fwht128_block(g, smem_fwht, tid);
        u = fwht128_block(u, smem_fwht, tid);
        if (gu_out_signs != nullptr) {
            g *= sign_bit_mult(gu_out_signs, row_g);
            u *= sign_bit_mult(gu_out_signs, row_u);
        }
    }

    if (swiglu_limit > 0.0f) {
        g = fminf(g, swiglu_limit);
        u = fminf(fmaxf(u, -swiglu_limit), swiglu_limit);
    }
    float h = silu_f32(g) * u;

    if (desc_dn.rot_in_log2 == 7) {
        if (desc_dn.flags & FLAG_HAS_IN_SIGNS) {
            const uint32_t* dn_in_signs = signs_slab + desc_dn.in_signs_offset;
            h *= sign_bit_mult(dn_in_signs, row_g);
        }
        h = fwht128_block(h, smem_fwht, tid);
    }

    float sc = 0.0f;
    float sa = 0.0f;
    quantize_a8_block128_cta(
        h, tid, smem_red,
        mid_i8 + static_cast<size_t>(slot) * I_local + (blk << 7),
        sc, sa
    );
    if (tid == 0) {
        mid_scale[static_cast<size_t>(slot) * il_blocks + blk] = sc;
        mid_sum[static_cast<size_t>(slot) * il_blocks + blk] = sa;
    }
}

// Prefill Kernel B2: Pipelined BM=128 x BN=64 x BK=64 Tensor-Core down projection (2 CTAs/SM via MaxShared).
// Grid: (max_prefill_tiles, H / 128), Block: 256 threads (46.6 KiB SMEM, 0 stack frame, 0 spill).
__global__ __launch_bounds__(256, 2) void fitq2_down_prefill_sm121_kernel(
    const int32_t* __restrict__ total_tiles,
    const int32_t* __restrict__ tile_expert,
    const int32_t* __restrict__ tile_rows_arr,
    const int32_t* __restrict__ tile_slot_start,
    const int32_t* __restrict__ sorted_slots,
    const float* __restrict__ sorted_weights,
    const uint32_t* __restrict__ stream_slab,
    const float* __restrict__ s_row_slab,
    const uint32_t* __restrict__ signs_slab,
    const Fitq2MatrixDesc* __restrict__ descs,
    const int8_t* __restrict__ mid_i8,       // [M * top_k, I_local]
    const float* __restrict__ mid_scale,     // [M * top_k, I_local / 128]
    const float* __restrict__ mid_sum,       // [M * top_k, I_local / 128]
    int H,
    int I_local,
    float routed_scaling_factor,
    __nv_bfloat16* __restrict__ slot_out     // [M * top_k, H]
) {
    const int tile_idx = blockIdx.x;
    if (tile_idx >= total_tiles[0]) {
        return;
    }

    __shared__ DownTileSmem S;

    const int blk = blockIdx.y;
    const int tid = threadIdx.x;
    const int expert_id = tile_expert[tile_idx];
    const int nrows = tile_rows_arr[tile_idx];
    const int s_start = tile_slot_start[tile_idx];
    const int il_blocks = I_local >> 7;

    if (tid == 0) {
        S.desc_dn = descs[2 * expert_id + 1];
    }
    if (tid < nrows) {
        const int slot = sorted_slots[s_start + tid];
        S.row_slots[tid] = slot;
        S.row_weights[tid] = sorted_weights[s_start + tid] * routed_scaling_factor;
        const float* ms = mid_scale + static_cast<size_t>(slot) * il_blocks;
        const float* ma = mid_sum + static_cast<size_t>(slot) * il_blocks;
        float ct = 0.0f;
        for (int b = 0; b < il_blocks; ++b) {
            ct = fmaf(ms[b], ma[b], ct);
        }
        S.row_cterm[tid] = ct;
    }
    __syncthreads();

    const uint8_t code_id = S.desc_dn.code_id;

    // Pass 0 + Pass 1 in single tail-call dispatch (zero caller live-across-call regs).
    dispatch_mma_128x64_down(
        code_id, stream_slab, s_row_slab, signs_slab, mid_i8, mid_scale,
        slot_out, S, I_local, H, blk, nrows, tid
    );
}

// Step B3: Vectorized deterministic top_k reduction [M * top_k, H] (BF16) -> [M, H] (BF16).
__global__ void fitq2_reduce_slots_bf16_kernel(
    const int32_t* __restrict__ topk_ids,
    const __nv_bfloat162* __restrict__ slot_out2,  // [M * top_k, H / 2]
    int M,
    int H_half,
    int num_experts,
    int top_k,
    __nv_bfloat162* __restrict__ output2           // [M, H / 2]
) {
    const int h2 = blockIdx.y * blockDim.x + threadIdx.x;
    const int m = blockIdx.x;
    if (h2 >= H_half || m >= M) {
        return;
    }
    float acc0 = 0.0f;
    float acc1 = 0.0f;
    for (int k = 0; k < top_k; ++k) {
        const int slot = m * top_k + k;
        const int e = topk_ids[slot];
        if (e >= 0 && e < num_experts) {
            const float2 v = __bfloat1622float2(slot_out2[static_cast<size_t>(slot) * H_half + h2]);
            acc0 += v.x;
            acc1 += v.y;
        }
    }
    output2[static_cast<size_t>(m) * H_half + h2] = __floats2bfloat162_rn(acc0, acc1);
}

void launch_fitq2_bucket_routes(
    const int32_t* topk_ids,
    const float* topk_weights,
    uint8_t* scratch_base,
    const Fitq2ScratchLayout& layout,
    int M,
    int num_experts,
    int top_k,
    int bm,
    cudaStream_t stream
) {
    const int total_slots = M * top_k;
    int32_t* counts = reinterpret_cast<int32_t*>(scratch_base + layout.prefill_counts_off);
    int32_t* offsets = reinterpret_cast<int32_t*>(scratch_base + layout.prefill_offsets_off);
    int32_t* tile_expert = reinterpret_cast<int32_t*>(scratch_base + layout.prefill_tile_expert_off);
    int32_t* tile_rows = reinterpret_cast<int32_t*>(scratch_base + layout.prefill_tile_rows_off);
    int32_t* tile_slot_start = reinterpret_cast<int32_t*>(scratch_base + layout.prefill_tile_slot_start_off);
    int32_t* sorted_slots = reinterpret_cast<int32_t*>(scratch_base + layout.prefill_sorted_slots_off);
    int32_t* sorted_tokens = reinterpret_cast<int32_t*>(scratch_base + layout.prefill_sorted_tokens_off);
    float* sorted_weights = reinterpret_cast<float*>(scratch_base + layout.prefill_sorted_weights_off);
    int32_t* total_tiles = reinterpret_cast<int32_t*>(scratch_base + layout.prefill_total_tiles_off);

    cudaError_t memset_err = cudaMemsetAsync(counts, 0, static_cast<size_t>(num_experts) * sizeof(int32_t), stream);
    TORCH_CHECK(memset_err == cudaSuccess, "FITQ 2.0 cudaMemsetAsync(counts) failed: ",
                cudaGetErrorString(memset_err));
    const int c_threads = 256;
    const int c_blocks = (total_slots + c_threads - 1) / c_threads;
    fitq2_prefill_count_kernel<<<c_blocks, c_threads, 0, stream>>>(
        topk_ids, total_slots, num_experts, counts
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    fitq2_prefill_plan_tiles_kernel<<<1, 32, 0, stream>>>(
        counts, offsets, tile_expert, tile_rows, tile_slot_start, total_tiles, num_experts, bm
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    fitq2_prefill_scatter_kernel<<<c_blocks, c_threads, 0, stream>>>(
        topk_ids, topk_weights, offsets, counts, total_slots, num_experts, top_k,
        sorted_slots, sorted_tokens, sorted_weights
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void launch_fitq2_reduce_slots_bf16(
    const int32_t* topk_ids,
    const void* slot_out_bf16,
    int M,
    int H,
    int num_experts,
    int top_k,
    void* output_bf16,
    cudaStream_t stream
) {
    const int H_half = H >> 1;
    const dim3 grid_red(M, (H_half + 255) / 256);
    fitq2_reduce_slots_bf16_kernel<<<grid_red, 256, 0, stream>>>(
        topk_ids,
        reinterpret_cast<const __nv_bfloat162*>(slot_out_bf16),
        M, H_half, num_experts, top_k,
        reinterpret_cast<__nv_bfloat162*>(output_bf16)
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void launch_fitq2_prefill(
    const int32_t* topk_ids,
    const float* topk_weights,
    const uint32_t* stream_slab,
    const float* s_row_slab,
    const uint32_t* signs_slab,
    const Fitq2MatrixDesc* descs,
    const int8_t* act_i8,
    const float* act_scale,
    const float* act_cterm,
    uint8_t* scratch_base,
    const Fitq2ScratchLayout& layout,
    void* output_bf16,
    int M,
    int H,
    int I_local,
    int num_experts,
    int top_k,
    float swiglu_limit,
    float routed_scaling_factor,
    cudaStream_t stream
) {
    if (M <= 0) {
        return;
    }

    // Opt in to max shared-memory carveout so 2 CTAs/SM of down_prefill (46.6 KiB each) reside on SM121.
    // The latch is per-device and mutex-protected, and attribute failures are surfaced.
    static std::mutex s_carveout_mutex;
    static std::array<bool, 64> s_carveout_set{};
    int device = 0;
    cudaError_t dev_err = cudaGetDevice(&device);
    TORCH_CHECK(dev_err == cudaSuccess, "FITQ 2.0 cudaGetDevice failed: ", cudaGetErrorString(dev_err));
    TORCH_CHECK(device >= 0 && device < static_cast<int>(s_carveout_set.size()),
                "FITQ 2.0 carveout latch does not support CUDA device ", device);
    {
        std::lock_guard<std::mutex> lock(s_carveout_mutex);
        if (!s_carveout_set[device]) {
            cudaError_t err = cudaFuncSetAttribute(
                fitq2_down_prefill_sm121_kernel,
                cudaFuncAttributePreferredSharedMemoryCarveout,
                cudaSharedmemCarveoutMaxShared
            );
            TORCH_CHECK(err == cudaSuccess, "FITQ 2.0 cudaFuncSetAttribute failed: ", cudaGetErrorString(err));
            s_carveout_set[device] = true;
        }
    }

    int8_t* mid_i8 = reinterpret_cast<int8_t*>(scratch_base + layout.mid_i8_off);
    float* mid_scale = reinterpret_cast<float*>(scratch_base + layout.mid_scale_off);
    float* mid_sum = reinterpret_cast<float*>(scratch_base + layout.mid_sum_off);

    int32_t* tile_expert = reinterpret_cast<int32_t*>(scratch_base + layout.prefill_tile_expert_off);
    int32_t* tile_rows = reinterpret_cast<int32_t*>(scratch_base + layout.prefill_tile_rows_off);
    int32_t* tile_slot_start = reinterpret_cast<int32_t*>(scratch_base + layout.prefill_tile_slot_start_off);
    int32_t* sorted_slots = reinterpret_cast<int32_t*>(scratch_base + layout.prefill_sorted_slots_off);
    int32_t* sorted_tokens = reinterpret_cast<int32_t*>(scratch_base + layout.prefill_sorted_tokens_off);
    float* sorted_weights = reinterpret_cast<float*>(scratch_base + layout.prefill_sorted_weights_off);
    int32_t* total_tiles = reinterpret_cast<int32_t*>(scratch_base + layout.prefill_total_tiles_off);
    float* gu_out = reinterpret_cast<float*>(scratch_base + layout.prefill_slot_out_off);
    __nv_bfloat16* slot_out = reinterpret_cast<__nv_bfloat16*>(scratch_base + layout.prefill_slot_out_off);

    // 1. Bucket tokens by expert into PREFILL_BM=128 tiles (fixed grid, CUDA-graph capturable).
    launch_fitq2_bucket_routes(
        topk_ids, topk_weights, scratch_base, layout, M, num_experts, top_k, PREFILL_BM, stream
    );

    // 2a. 2-stage cp.async BM=128 x BN=64 x BK=64 pure Tensor-core gate_up GEMM -> gu_out.
    const dim3 grid_gu_gemm(layout.max_prefill_tiles, (2 * I_local) / 64);
    fitq2_gate_up_gemm_prefill_sm121_kernel<<<grid_gu_gemm, 256, 0, stream>>>(
        total_tiles, tile_expert, tile_rows, tile_slot_start,
        sorted_slots, sorted_tokens,
        stream_slab, descs,
        act_i8, act_scale,
        H, I_local, gu_out
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    // 2b. High-occupancy epilogue: inverse FWHT-128 + SwiGLU + down forward FWHT-128 + A8 quant.
    const dim3 grid_gu_epi(M * top_k, I_local / 128);
    fitq2_gate_up_epilogue_prefill_sm121_kernel<<<grid_gu_epi, 128, 0, stream>>>(
        topk_ids, s_row_slab, signs_slab, descs, act_cterm, gu_out,
        I_local, num_experts, top_k, swiglu_limit,
        mid_i8, mid_scale, mid_sum
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    // 3. Pipelined BM=128 x BN=64 x BK=64 Tensor-core down projection -> weighted BF16 slot outputs.
    const dim3 grid_dn(layout.max_prefill_tiles, H / 128);
    fitq2_down_prefill_sm121_kernel<<<grid_dn, 256, 0, stream>>>(
        total_tiles, tile_expert, tile_rows, tile_slot_start,
        sorted_slots, sorted_weights,
        stream_slab, s_row_slab, signs_slab, descs,
        mid_i8, mid_scale, mid_sum,
        H, I_local, routed_scaling_factor,
        slot_out
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    // 4. Deterministic vectorized top_k reduction -> output[M, H].
    launch_fitq2_reduce_slots_bf16(
        topk_ids, slot_out, M, H, num_experts, top_k, output_bf16, stream
    );
}

}  // namespace fitq2
