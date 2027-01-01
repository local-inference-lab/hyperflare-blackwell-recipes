// SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
// SPDX-License-Identifier: Apache-2.0

#include <c10/cuda/CUDAException.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>

#include "fitq2_types.cuh"
#include "fitq2_unpack.cuh"
#include "kernels_decl.cuh"

namespace fitq2 {

namespace {

// 3-stage cp.async pipelined A8 dot product over one 128-row output block (8 N-tiles of 16 rows)
// across block-128 range [b_start, b_end) for MAX_R tokens sharing the same expert.
// Block: 128 threads; thread `tid` accumulates output row `tid` (nt = tid >> 4, r = tid & 15).
// Uses smem_tiles[3][512] (6 KiB) and smem_a[3][8][4] (384 B) with only ONE __syncthreads() per K-tile.
template <int CodeId, int MAX_R>
__device__ __forceinline__ void dot_block128_a8_pipelined(
    const uint32_t* __restrict__ matrix_streams,  // [K/16, N_total/16, W]
    int n_tiles_total,
    int n_tile_start,                             // Multiple of 8
    int K_in,
    int b_start,
    int b_end,
    const int32_t* __restrict__ smem_src_ids,     // [MAX_R] in SMEM (padded with valid id)
    const int8_t* __restrict__ a_i8_base,         // [*, K_in]
    const float* __restrict__ a_scale_base,       // [*, K_in / 128]
    uint32_t (&smem_tiles)[3][512],
    uint32_t (&smem_a)[3][8][4],
    int tid,
    float (&out_acc)[MAX_R]
) {
    using T = Fitq2CodeTraits<CodeId>;
    constexpr int kW = T::kW;
    constexpr int kLoadVec4 = 2 * kW;  // (8 * kW) / 4 <= 128 for all 16 codes

    float l_acc[MAX_R];
#pragma unroll
    for (int r = 0; r < MAX_R; ++r) {
        l_acc[r] = 0.0f;
    }
    if (b_end <= b_start) {
#pragma unroll
        for (int r = 0; r < MAX_R; ++r) {
            out_acc[r] = 0.0f;
        }
        return;
    }

    const int local_nt = tid >> 4;  // 0..7
    const int local_r = tid & 15;   // 0..15
    const int n_blocks = K_in >> 7;
    const int kt_base = b_start << 3;
    const int total_steps = (b_end - b_start) << 3;
    const size_t k_stride_u32 = static_cast<size_t>(n_tiles_total) * kW;
    const uint32_t* base_nt = matrix_streams + static_cast<size_t>(n_tile_start) * kW;

    auto issue_stage = [&](int step_idx, int stage) __attribute__((always_inline)) {
        const int kt = kt_base + step_idx;
        if (tid < kLoadVec4) {
            const uint32_t* g_ptr = base_nt + static_cast<size_t>(kt) * k_stride_u32 + (tid << 2);
            cp_async_cg_16(smem_tiles[stage] + (tid << 2), g_ptr);
        }
        if (tid < MAX_R) {
            const int src_id = smem_src_ids[tid];
            const int8_t* a_ptr = a_i8_base + static_cast<size_t>(src_id) * K_in + (kt << 4);
            cp_async_ca_16(&smem_a[stage][tid][0], a_ptr);
        }
        cp_async_commit();
    };

    // Prologue: prime 2 stages in flight (total_steps >= 8 because b_end > b_start).
    issue_stage(0, 0);
    issue_stage(1, 1);
    cp_async_wait_group<1>();
    __syncthreads();

    int stage_cur = 0;
    int stage_p2 = 2;
    int step = 0;

    for (int b = b_start; b < b_end; ++b) {
        int32_t acc_i32[MAX_R];
#pragma unroll
        for (int r = 0; r < MAX_R; ++r) {
            acc_i32[r] = 0;
        }

#pragma unroll 1
        for (int s = 0; s < 8; ++s, ++step) {
            if (step + 2 < total_steps) {
                issue_stage(step + 2, stage_p2);
            }

            uint32_t q_s8x4[4];
            decode_tile_row_x4<CodeId, true>(smem_tiles[stage_cur] + local_nt * kW, local_r, q_s8x4);

#pragma unroll
            for (int r = 0; r < MAX_R; ++r) {
                const uint32_t a0 = smem_a[stage_cur][r][0];
                const uint32_t a1 = smem_a[stage_cur][r][1];
                const uint32_t a2 = smem_a[stage_cur][r][2];
                const uint32_t a3 = smem_a[stage_cur][r][3];
                acc_i32[r] = dp4a_s8(q_s8x4[0], a0, acc_i32[r]);
                acc_i32[r] = dp4a_s8(q_s8x4[1], a1, acc_i32[r]);
                acc_i32[r] = dp4a_s8(q_s8x4[2], a2, acc_i32[r]);
                acc_i32[r] = dp4a_s8(q_s8x4[3], a3, acc_i32[r]);
            }

            if (step + 2 < total_steps) {
                cp_async_wait_group<1>();
                __syncthreads();
            } else if (step + 1 < total_steps) {
                cp_async_wait_group<0>();
                __syncthreads();
            }

            stage_cur = (stage_cur == 2) ? 0 : (stage_cur + 1);
            stage_p2 = (stage_p2 == 2) ? 0 : (stage_p2 + 1);
        }

#pragma unroll
        for (int r = 0; r < MAX_R; ++r) {
            const int src_id = smem_src_ids[r];
            const float sc = __ldg(a_scale_base + static_cast<size_t>(src_id) * n_blocks + b);
            l_acc[r] = fmaf(sc, static_cast<float>(acc_i32[r]), l_acc[r]);
        }
    }
#pragma unroll
    for (int r = 0; r < MAX_R; ++r) {
        out_acc[r] = l_acc[r];
    }
    __syncthreads();
}

template <int MAX_R>
__device__ __noinline__ void dispatch_dot_block128_a8(
    uint8_t code_id,
    const uint32_t* __restrict__ matrix_streams,
    int n_tiles_total,
    int n_tile_start,
    int K_in,
    int b_start,
    int b_end,
    const int32_t* __restrict__ smem_src_ids,
    const int8_t* __restrict__ a_i8_base,
    const float* __restrict__ a_scale_base,
    uint32_t (&smem_tiles)[3][512],
    uint32_t (&smem_a)[3][8][4],
    int tid,
    float (&out_acc)[MAX_R]
) {
    switch (code_id) {
        case CODE_FQ3:
            dot_block128_a8_pipelined<CODE_FQ3, MAX_R>(matrix_streams, n_tiles_total, n_tile_start, K_in, b_start, b_end, smem_src_ids, a_i8_base, a_scale_base, smem_tiles, smem_a, tid, out_acc);
            return;
        case CODE_FQ3P5:
            dot_block128_a8_pipelined<CODE_FQ3P5, MAX_R>(matrix_streams, n_tiles_total, n_tile_start, K_in, b_start, b_end, smem_src_ids, a_i8_base, a_scale_base, smem_tiles, smem_a, tid, out_acc);
            return;
        case CODE_FQ2P5:
            dot_block128_a8_pipelined<CODE_FQ2P5, MAX_R>(matrix_streams, n_tiles_total, n_tile_start, K_in, b_start, b_end, smem_src_ids, a_i8_base, a_scale_base, smem_tiles, smem_a, tid, out_acc);
            return;
        case CODE_FQ2:
            dot_block128_a8_pipelined<CODE_FQ2, MAX_R>(matrix_streams, n_tiles_total, n_tile_start, K_in, b_start, b_end, smem_src_ids, a_i8_base, a_scale_base, smem_tiles, smem_a, tid, out_acc);
            return;
        case CODE_FQ4:
            dot_block128_a8_pipelined<CODE_FQ4, MAX_R>(matrix_streams, n_tiles_total, n_tile_start, K_in, b_start, b_end, smem_src_ids, a_i8_base, a_scale_base, smem_tiles, smem_a, tid, out_acc);
            return;
        case CODE_FQ4P5:
            dot_block128_a8_pipelined<CODE_FQ4P5, MAX_R>(matrix_streams, n_tiles_total, n_tile_start, K_in, b_start, b_end, smem_src_ids, a_i8_base, a_scale_base, smem_tiles, smem_a, tid, out_acc);
            return;
        case CODE_FQ1P75:
            dot_block128_a8_pipelined<CODE_FQ1P75, MAX_R>(matrix_streams, n_tiles_total, n_tile_start, K_in, b_start, b_end, smem_src_ids, a_i8_base, a_scale_base, smem_tiles, smem_a, tid, out_acc);
            return;
        case CODE_FQ1P5:
            dot_block128_a8_pipelined<CODE_FQ1P5, MAX_R>(matrix_streams, n_tiles_total, n_tile_start, K_in, b_start, b_end, smem_src_ids, a_i8_base, a_scale_base, smem_tiles, smem_a, tid, out_acc);
            return;
        case CODE_FQ1P25:
            dot_block128_a8_pipelined<CODE_FQ1P25, MAX_R>(matrix_streams, n_tiles_total, n_tile_start, K_in, b_start, b_end, smem_src_ids, a_i8_base, a_scale_base, smem_tiles, smem_a, tid, out_acc);
            return;
        case CODE_FQ1:
            dot_block128_a8_pipelined<CODE_FQ1, MAX_R>(matrix_streams, n_tiles_total, n_tile_start, K_in, b_start, b_end, smem_src_ids, a_i8_base, a_scale_base, smem_tiles, smem_a, tid, out_acc);
            return;
        case CODE_FQ0P75:
            dot_block128_a8_pipelined<CODE_FQ0P75, MAX_R>(matrix_streams, n_tiles_total, n_tile_start, K_in, b_start, b_end, smem_src_ids, a_i8_base, a_scale_base, smem_tiles, smem_a, tid, out_acc);
            return;
        case CODE_FQ0P5:
            dot_block128_a8_pipelined<CODE_FQ0P5, MAX_R>(matrix_streams, n_tiles_total, n_tile_start, K_in, b_start, b_end, smem_src_ids, a_i8_base, a_scale_base, smem_tiles, smem_a, tid, out_acc);
            return;
        case CODE_FQ5:
            dot_block128_a8_pipelined<CODE_FQ5, MAX_R>(matrix_streams, n_tiles_total, n_tile_start, K_in, b_start, b_end, smem_src_ids, a_i8_base, a_scale_base, smem_tiles, smem_a, tid, out_acc);
            return;
        case CODE_FQ5P5:
            dot_block128_a8_pipelined<CODE_FQ5P5, MAX_R>(matrix_streams, n_tiles_total, n_tile_start, K_in, b_start, b_end, smem_src_ids, a_i8_base, a_scale_base, smem_tiles, smem_a, tid, out_acc);
            return;
        case CODE_FQ6:
            dot_block128_a8_pipelined<CODE_FQ6, MAX_R>(matrix_streams, n_tiles_total, n_tile_start, K_in, b_start, b_end, smem_src_ids, a_i8_base, a_scale_base, smem_tiles, smem_a, tid, out_acc);
            return;
        case CODE_PLAIN8:
            dot_block128_a8_pipelined<CODE_PLAIN8, MAX_R>(matrix_streams, n_tiles_total, n_tile_start, K_in, b_start, b_end, smem_src_ids, a_i8_base, a_scale_base, smem_tiles, smem_a, tid, out_acc);
            return;
        default:
#pragma unroll
            for (int r = 0; r < MAX_R; ++r) {
                out_acc[r] = 0.0f;
            }
            return;
    }
}

// 3-stage cp.async pipelined A16 (FP32 activation) dot product for reference / parity mode.
template <int CodeId>
__device__ __forceinline__ float dot_block128_a16_pipelined(
    const uint32_t* __restrict__ matrix_streams,
    int n_tiles_total,
    int n_tile_start,
    int K_in,
    const float* __restrict__ a_f32_row,
    uint32_t (&smem_tiles)[3][512],
    int tid
) {
    using T = Fitq2CodeTraits<CodeId>;
    constexpr int kW = T::kW;
    constexpr int kLoadVec4 = 2 * kW;

    const int local_nt = tid >> 4;
    const int local_r = tid & 15;
    const int total_steps = K_in >> 4;
    const size_t k_stride_u32 = static_cast<size_t>(n_tiles_total) * kW;
    const uint32_t* base_nt = matrix_streams + static_cast<size_t>(n_tile_start) * kW;

    auto issue_stage = [&](int kt, int stage) __attribute__((always_inline)) {
        if (tid < kLoadVec4) {
            const uint32_t* g_ptr = base_nt + static_cast<size_t>(kt) * k_stride_u32 + (tid << 2);
            cp_async_cg_16(smem_tiles[stage] + (tid << 2), g_ptr);
        }
        cp_async_commit();
    };

    issue_stage(0, 0);
    issue_stage(1, 1);
    cp_async_wait_group<1>();
    __syncthreads();

    int stage_cur = 0;
    int stage_p2 = 2;
    float acc_f32 = 0.0f;

#pragma unroll 1
    for (int kt = 0; kt < total_steps; ++kt) {
        if (kt + 2 < total_steps) {
            issue_stage(kt + 2, stage_p2);
        }

        uint32_t q_s8x4[4];
        decode_tile_row_x4<CodeId, true>(smem_tiles[stage_cur] + local_nt * kW, local_r, q_s8x4);

        const float* af = a_f32_row + (kt << 4);
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            const uint32_t qw = q_s8x4[w];
            const float q0 = static_cast<float>(static_cast<int8_t>(qw & 0xFFu));
            const float q1 = static_cast<float>(static_cast<int8_t>((qw >> 8) & 0xFFu));
            const float q2 = static_cast<float>(static_cast<int8_t>((qw >> 16) & 0xFFu));
            const float q3 = static_cast<float>(static_cast<int8_t>((qw >> 24) & 0xFFu));
            acc_f32 = fmaf(q0, af[w * 4 + 0], acc_f32);
            acc_f32 = fmaf(q1, af[w * 4 + 1], acc_f32);
            acc_f32 = fmaf(q2, af[w * 4 + 2], acc_f32);
            acc_f32 = fmaf(q3, af[w * 4 + 3], acc_f32);
        }

        if (kt + 2 < total_steps) {
            cp_async_wait_group<1>();
            __syncthreads();
        } else if (kt + 1 < total_steps) {
            cp_async_wait_group<0>();
            __syncthreads();
        }

        stage_cur = (stage_cur == 2) ? 0 : (stage_cur + 1);
        stage_p2 = (stage_p2 == 2) ? 0 : (stage_p2 + 1);
    }
    __syncthreads();
    return acc_f32;
}

__device__ __noinline__ float dispatch_dot_block128_a16(
    uint8_t code_id,
    const uint32_t* __restrict__ matrix_streams,
    int n_tiles_total,
    int n_tile_start,
    int K_in,
    const float* __restrict__ a_f32_row,
    uint32_t (&smem_tiles)[3][512],
    int tid
) {
    switch (code_id) {
        case CODE_FQ0P5:  return dot_block128_a16_pipelined<CODE_FQ0P5>(matrix_streams, n_tiles_total, n_tile_start, K_in, a_f32_row, smem_tiles, tid);
        case CODE_FQ0P75: return dot_block128_a16_pipelined<CODE_FQ0P75>(matrix_streams, n_tiles_total, n_tile_start, K_in, a_f32_row, smem_tiles, tid);
        case CODE_FQ1:    return dot_block128_a16_pipelined<CODE_FQ1>(matrix_streams, n_tiles_total, n_tile_start, K_in, a_f32_row, smem_tiles, tid);
        case CODE_FQ1P25: return dot_block128_a16_pipelined<CODE_FQ1P25>(matrix_streams, n_tiles_total, n_tile_start, K_in, a_f32_row, smem_tiles, tid);
        case CODE_FQ1P5:  return dot_block128_a16_pipelined<CODE_FQ1P5>(matrix_streams, n_tiles_total, n_tile_start, K_in, a_f32_row, smem_tiles, tid);
        case CODE_FQ1P75: return dot_block128_a16_pipelined<CODE_FQ1P75>(matrix_streams, n_tiles_total, n_tile_start, K_in, a_f32_row, smem_tiles, tid);
        case CODE_FQ2:    return dot_block128_a16_pipelined<CODE_FQ2>(matrix_streams, n_tiles_total, n_tile_start, K_in, a_f32_row, smem_tiles, tid);
        case CODE_FQ2P5:  return dot_block128_a16_pipelined<CODE_FQ2P5>(matrix_streams, n_tiles_total, n_tile_start, K_in, a_f32_row, smem_tiles, tid);
        case CODE_FQ3:    return dot_block128_a16_pipelined<CODE_FQ3>(matrix_streams, n_tiles_total, n_tile_start, K_in, a_f32_row, smem_tiles, tid);
        case CODE_FQ3P5:  return dot_block128_a16_pipelined<CODE_FQ3P5>(matrix_streams, n_tiles_total, n_tile_start, K_in, a_f32_row, smem_tiles, tid);
        case CODE_FQ4:    return dot_block128_a16_pipelined<CODE_FQ4>(matrix_streams, n_tiles_total, n_tile_start, K_in, a_f32_row, smem_tiles, tid);
        case CODE_FQ4P5:  return dot_block128_a16_pipelined<CODE_FQ4P5>(matrix_streams, n_tiles_total, n_tile_start, K_in, a_f32_row, smem_tiles, tid);
        case CODE_FQ5:    return dot_block128_a16_pipelined<CODE_FQ5>(matrix_streams, n_tiles_total, n_tile_start, K_in, a_f32_row, smem_tiles, tid);
        case CODE_FQ5P5:  return dot_block128_a16_pipelined<CODE_FQ5P5>(matrix_streams, n_tiles_total, n_tile_start, K_in, a_f32_row, smem_tiles, tid);
        case CODE_FQ6:    return dot_block128_a16_pipelined<CODE_FQ6>(matrix_streams, n_tiles_total, n_tile_start, K_in, a_f32_row, smem_tiles, tid);
        case CODE_PLAIN8: return dot_block128_a16_pipelined<CODE_PLAIN8>(matrix_streams, n_tiles_total, n_tile_start, K_in, a_f32_row, smem_tiles, tid);
        default:          return 0.0f;
    }
}

}  // namespace

// ============================================================================
// Path 1 (Tiny-M Split-K A8, M <= 2): saturates the available SMs via split-K CTAs.
// ============================================================================

// Grid: (M * top_k, 2 * (I_local / 128), split_k), Block: 128 threads.
__global__ __launch_bounds__(128, 6) void fitq2_gate_up_splitk_decode_kernel(
    const int32_t* __restrict__ topk_ids,          // [M, top_k]
    const uint32_t* __restrict__ stream_slab,
    const Fitq2MatrixDesc* __restrict__ descs,     // [num_experts * 2]
    const int8_t* __restrict__ act_i8,             // [M, H]
    const float* __restrict__ act_scale,           // [M, H / 128]
    int H,
    int I_local,
    int num_experts,
    int top_k,
    int split_k,
    float* __restrict__ gu_partials                // [M * top_k, split_k, 2 * I_local]
) {
    __shared__ alignas(16) uint32_t smem_tiles[3][512];
    __shared__ alignas(16) uint32_t smem_a[3][8][4];
    __shared__ int32_t smem_src_id[1];

    const int n_blk = blockIdx.y;   // 0 .. (2 * I_local / 128 - 1)
    const int slot = blockIdx.x;    // 0 .. (M * top_k - 1)
    const int sk = blockIdx.z;      // 0 .. (split_k - 1)
    const int tid = threadIdx.x;
    const int m = slot / top_k;
    const int expert_id = topk_ids[slot];

    const int two_il = 2 * I_local;
    const size_t out_base = (static_cast<size_t>(slot) * split_k + sk) * two_il + (n_blk << 7);

    if (expert_id < 0 || expert_id >= num_experts) {
        gu_partials[out_base + tid] = 0.0f;
        return;
    }

    if (tid == 0) {
        smem_src_id[0] = m;
    }
    __syncthreads();

    const Fitq2MatrixDesc desc_gu = descs[2 * expert_id + 0];
    const uint32_t* gu_streams = stream_slab + desc_gu.stream_offset_u32;

    const int n_tiles_total = two_il >> 4;
    const int nt_start = n_blk << 3;
    const int n_blocks = H >> 7;
    const int b_start = (n_blocks * sk) / split_k;
    const int b_end = (n_blocks * (sk + 1)) / split_k;

    float acc[1];
    dispatch_dot_block128_a8<1>(
        desc_gu.code_id, gu_streams, n_tiles_total, nt_start, H,
        b_start, b_end, smem_src_id, act_i8, act_scale,
        smem_tiles, smem_a, tid, acc
    );

    gu_partials[out_base + tid] = acc[0];
}

// Epilogue for Split-K gate_up: reduces split_k partials -> inverse FWHT-128 -> SwiGLU
// -> down in_signs -> forward FWHT-128 -> block-128 A8 quant.
// Grid: (M * top_k, I_local / 128), Block: 128 threads.
__global__ __launch_bounds__(128, 6) void fitq2_gate_up_epilogue_decode_kernel(
    const int32_t* __restrict__ topk_ids,          // [M, top_k]
    const float* __restrict__ s_row_slab,
    const uint32_t* __restrict__ signs_slab,
    const Fitq2MatrixDesc* __restrict__ descs,
    const float* __restrict__ act_cterm,           // [M]
    const float* __restrict__ gu_partials,         // [M * top_k, split_k, 2 * I_local]
    int I_local,
    int num_experts,
    int top_k,
    int split_k,
    float swiglu_limit,
    int8_t* __restrict__ mid_i8,                   // [M * top_k, I_local]
    float* __restrict__ mid_scale,                 // [M * top_k, I_local / 128]
    float* __restrict__ mid_sum                    // [M * top_k, I_local / 128]
) {
    __shared__ float smem_fwht[128];
    __shared__ float smem_red[4];

    const int blk = blockIdx.y;
    const int slot = blockIdx.x;
    const int tid = threadIdx.x;
    const int m = slot / top_k;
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

    const int two_il = 2 * I_local;
    const int row_g = (blk << 7) + tid;
    const int row_u = I_local + row_g;

    float acc_g = 0.0f;
    float acc_u = 0.0f;
    const float* slot_p = gu_partials + static_cast<size_t>(slot) * split_k * two_il;
    for (int sk = 0; sk < split_k; ++sk) {
        acc_g += slot_p[static_cast<size_t>(sk) * two_il + row_g];
        acc_u += slot_p[static_cast<size_t>(sk) * two_il + row_u];
    }

    const Fitq2MatrixDesc desc_gu = descs[2 * expert_id + 0];
    const Fitq2MatrixDesc desc_dn = descs[2 * expert_id + 1];
    const float* gu_s_row = s_row_slab + desc_gu.s_row_offset;
    const uint32_t* gu_out_signs = (desc_gu.flags & FLAG_HAS_OUT_SIGNS)
        ? (signs_slab + desc_gu.out_signs_offset)
        : nullptr;
    const float c_term = act_cterm[m];

    float g = gu_s_row[row_g] * desc_gu.unit * (acc_g - desc_gu.centre_eff * c_term);
    float u = gu_s_row[row_u] * desc_gu.unit * (acc_u - desc_gu.centre_eff * c_term);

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

// Parallel-expert down projection for Tiny-M A8 decode.
// Grid: (M * top_k, H / 128), Block: 128 threads.
__global__ __launch_bounds__(128, 6) void fitq2_down_parallel_decode_kernel(
    const int32_t* __restrict__ topk_ids,          // [M, top_k]
    const float* __restrict__ topk_weights,        // [M, top_k]
    const uint32_t* __restrict__ stream_slab,
    const float* __restrict__ s_row_slab,
    const uint32_t* __restrict__ signs_slab,
    const Fitq2MatrixDesc* __restrict__ descs,
    const int8_t* __restrict__ mid_i8,             // [M * top_k, I_local]
    const float* __restrict__ mid_scale,           // [M * top_k, I_local / 128]
    const float* __restrict__ mid_sum,             // [M * top_k, I_local / 128]
    int H,
    int I_local,
    int num_experts,
    float routed_scaling_factor,
    __nv_bfloat16* __restrict__ slot_out           // [M * top_k, H]
) {
    __shared__ union {
        struct {
            alignas(16) uint32_t tiles[3][512];
            alignas(16) uint32_t a[3][8][4];
        } pipe;
        float fwht[128];
    } smem;
    __shared__ int32_t smem_src_id[1];

    const int blk = blockIdx.y;
    const int slot = blockIdx.x;
    const int tid = threadIdx.x;
    const int out_row = (blk << 7) + tid;
    const int expert_id = topk_ids[slot];

    if (expert_id < 0 || expert_id >= num_experts) {
        slot_out[static_cast<size_t>(slot) * H + out_row] = __float2bfloat16(0.0f);
        return;
    }

    if (tid == 0) {
        smem_src_id[0] = slot;
    }
    __syncthreads();

    const Fitq2MatrixDesc desc_dn = descs[2 * expert_id + 1];
    const uint32_t* dn_streams = stream_slab + desc_dn.stream_offset_u32;
    const float* dn_s_row = s_row_slab + desc_dn.s_row_offset;
    const uint32_t* dn_out_signs = (desc_dn.flags & FLAG_HAS_OUT_SIGNS)
        ? (signs_slab + desc_dn.out_signs_offset)
        : nullptr;

    const int n_tiles_total = H >> 4;
    const int nt_start = blk << 3;
    const int il_blocks = I_local >> 7;

    float acc[1];
    dispatch_dot_block128_a8<1>(
        desc_dn.code_id, dn_streams, n_tiles_total, nt_start, I_local,
        0, il_blocks, smem_src_id, mid_i8, mid_scale,
        smem.pipe.tiles, smem.pipe.a, tid, acc
    );

    const float* m_scale_row = mid_scale + static_cast<size_t>(slot) * il_blocks;
    const float* m_sum_row = mid_sum + static_cast<size_t>(slot) * il_blocks;
    float c_term_dn = 0.0f;
    for (int b = 0; b < il_blocks; ++b) {
        c_term_dn = fmaf(m_scale_row[b], m_sum_row[b], c_term_dn);
    }

    float y = dn_s_row[out_row] * desc_dn.unit * (acc[0] - desc_dn.centre_eff * c_term_dn);
    if (desc_dn.rot_out_log2 == 7) {
        y = fwht128_block(y, smem.fwht, tid);
        if (dn_out_signs != nullptr) {
            y *= sign_bit_mult(dn_out_signs, out_row);
        }
    }

    const float rw = topk_weights[slot] * routed_scaling_factor;
    slot_out[static_cast<size_t>(slot) * H + out_row] = __float2bfloat16(rw * y);
}

// ============================================================================
// Path 2 (Expert-Grouped Multi-Token A8 Decode, 3 <= M <= prefill_threshold):
// Reads each active expert's weights ONCE for up to DECODE_BM=8 tokens.
// ============================================================================

// Grid: (max_decode_tiles, I_local / 128), Block: 128 threads.
__global__ __launch_bounds__(128, 4) void fitq2_gate_up_swiglu_grouped_decode_kernel(
    const int32_t* __restrict__ total_tiles,
    const int32_t* __restrict__ tile_expert,
    const int32_t* __restrict__ tile_rows_arr,
    const int32_t* __restrict__ tile_slot_start,
    const int32_t* __restrict__ sorted_slots,
    const int32_t* __restrict__ sorted_tokens,
    const uint32_t* __restrict__ stream_slab,
    const float* __restrict__ s_row_slab,
    const uint32_t* __restrict__ signs_slab,
    const Fitq2MatrixDesc* __restrict__ descs,
    const int8_t* __restrict__ act_i8,             // [M, H]
    const float* __restrict__ act_scale,           // [M, H / 128]
    const float* __restrict__ act_cterm,           // [M]
    int H,
    int I_local,
    float swiglu_limit,
    int8_t* __restrict__ mid_i8,                   // [M * top_k, I_local]
    float* __restrict__ mid_scale,                 // [M * top_k, I_local / 128]
    float* __restrict__ mid_sum                    // [M * top_k, I_local / 128]
) {
    const int tile_idx = blockIdx.x;
    if (tile_idx >= total_tiles[0]) {
        return;
    }

    __shared__ float smem_g[DECODE_BM][128];       // 4 KiB
    __shared__ union {
        struct {
            alignas(16) uint32_t tiles[3][512];    // 6 KiB
            alignas(16) uint32_t a[3][8][4];       // 384 B
        } pipe;
        struct {
            float u[DECODE_BM][128];               // 4 KiB
            float fwht[128];                       // 512 B
            float red[4];
        } epi;
    } smem;
    __shared__ int32_t row_tokens[DECODE_BM];
    __shared__ int32_t row_slots[DECODE_BM];

    const int blk = blockIdx.y;
    const int tid = threadIdx.x;
    const int expert_id = tile_expert[tile_idx];
    const int nrows = tile_rows_arr[tile_idx];
    const int s_start = tile_slot_start[tile_idx];

    if (tid < DECODE_BM) {
        const int idx = (tid < nrows) ? tid : 0;
        row_tokens[tid] = sorted_tokens[s_start + idx];
        row_slots[tid] = sorted_slots[s_start + idx];
    }
    __syncthreads();

    const Fitq2MatrixDesc desc_gu = descs[2 * expert_id + 0];
    const Fitq2MatrixDesc desc_dn = descs[2 * expert_id + 1];
    const uint32_t* gu_streams = stream_slab + desc_gu.stream_offset_u32;
    const float* gu_s_row = s_row_slab + desc_gu.s_row_offset;
    const uint32_t* gu_out_signs = (desc_gu.flags & FLAG_HAS_OUT_SIGNS)
        ? (signs_slab + desc_gu.out_signs_offset)
        : nullptr;
    const uint32_t* dn_in_signs = (desc_dn.flags & FLAG_HAS_IN_SIGNS)
        ? (signs_slab + desc_dn.in_signs_offset)
        : nullptr;

    const int n_tiles_total = (2 * I_local) >> 4;
    const int half_n_tiles = I_local >> 4;
    const int nt_g = blk << 3;
    const int nt_u = half_n_tiles + nt_g;
    const int h_blocks = H >> 7;

    if (nrows == 1) {
        float g1[1], u1[1];
        dispatch_dot_block128_a8<1>(
            desc_gu.code_id, gu_streams, n_tiles_total, nt_g, H, 0, h_blocks,
            row_tokens, act_i8, act_scale, smem.pipe.tiles, smem.pipe.a, tid, g1
        );
        smem_g[0][tid] = g1[0];
        dispatch_dot_block128_a8<1>(
            desc_gu.code_id, gu_streams, n_tiles_total, nt_u, H, 0, h_blocks,
            row_tokens, act_i8, act_scale, smem.pipe.tiles, smem.pipe.a, tid, u1
        );
        smem.epi.u[0][tid] = u1[0];
    } else if (nrows <= 4) {
        float g4[4], u4[4];
        dispatch_dot_block128_a8<4>(
            desc_gu.code_id, gu_streams, n_tiles_total, nt_g, H, 0, h_blocks,
            row_tokens, act_i8, act_scale, smem.pipe.tiles, smem.pipe.a, tid, g4
        );
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            smem_g[r][tid] = g4[r];
        }
        dispatch_dot_block128_a8<4>(
            desc_gu.code_id, gu_streams, n_tiles_total, nt_u, H, 0, h_blocks,
            row_tokens, act_i8, act_scale, smem.pipe.tiles, smem.pipe.a, tid, u4
        );
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            smem.epi.u[r][tid] = u4[r];
        }
    } else {
        float g8[8], u8[8];
        dispatch_dot_block128_a8<8>(
            desc_gu.code_id, gu_streams, n_tiles_total, nt_g, H, 0, h_blocks,
            row_tokens, act_i8, act_scale, smem.pipe.tiles, smem.pipe.a, tid, g8
        );
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            smem_g[r][tid] = g8[r];
        }
        dispatch_dot_block128_a8<8>(
            desc_gu.code_id, gu_streams, n_tiles_total, nt_u, H, 0, h_blocks,
            row_tokens, act_i8, act_scale, smem.pipe.tiles, smem.pipe.a, tid, u8
        );
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            smem.epi.u[r][tid] = u8[r];
        }
    }
    __syncthreads();

    const int row_g = (blk << 7) + tid;
    const int row_u = I_local + row_g;
    const float sr_g = gu_s_row[row_g] * desc_gu.unit;
    const float sr_u = gu_s_row[row_u] * desc_gu.unit;
    const float os_g = (gu_out_signs != nullptr) ? sign_bit_mult(gu_out_signs, row_g) : 1.0f;
    const float os_u = (gu_out_signs != nullptr) ? sign_bit_mult(gu_out_signs, row_u) : 1.0f;
    const float ds_in = (dn_in_signs != nullptr) ? sign_bit_mult(dn_in_signs, row_g) : 1.0f;
    const int il_blocks = I_local >> 7;

    for (int r = 0; r < nrows; ++r) {
        const int tok = row_tokens[r];
        const int slot = row_slots[r];
        const float c_term = act_cterm[tok];

        float g = sr_g * (smem_g[r][tid] - desc_gu.centre_eff * c_term);
        float u = sr_u * (smem.epi.u[r][tid] - desc_gu.centre_eff * c_term);

        if (desc_gu.rot_out_log2 == 7) {
            g = fwht128_block(g, smem.epi.fwht, tid) * os_g;
            u = fwht128_block(u, smem.epi.fwht, tid) * os_u;
        }
        if (swiglu_limit > 0.0f) {
            g = fminf(g, swiglu_limit);
            u = fminf(fmaxf(u, -swiglu_limit), swiglu_limit);
        }
        float h = silu_f32(g) * u;

        if (desc_dn.rot_in_log2 == 7) {
            h = fwht128_block(h * ds_in, smem.epi.fwht, tid);
        }

        float sc = 0.0f;
        float sa = 0.0f;
        quantize_a8_block128_cta(
            h, tid, smem.epi.red,
            mid_i8 + static_cast<size_t>(slot) * I_local + (blk << 7),
            sc, sa
        );
        if (tid == 0) {
            mid_scale[static_cast<size_t>(slot) * il_blocks + blk] = sc;
            mid_sum[static_cast<size_t>(slot) * il_blocks + blk] = sa;
        }
    }
}

// Grid: (max_decode_tiles, H / 128), Block: 128 threads.
__global__ __launch_bounds__(128, 4) void fitq2_down_grouped_decode_kernel(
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
    const int8_t* __restrict__ mid_i8,             // [M * top_k, I_local]
    const float* __restrict__ mid_scale,           // [M * top_k, I_local / 128]
    const float* __restrict__ mid_sum,             // [M * top_k, I_local / 128]
    int H,
    int I_local,
    float routed_scaling_factor,
    __nv_bfloat16* __restrict__ slot_out           // [M * top_k, H]
) {
    const int tile_idx = blockIdx.x;
    if (tile_idx >= total_tiles[0]) {
        return;
    }

    __shared__ union {
        struct {
            alignas(16) uint32_t tiles[3][512];    // 6 KiB
            alignas(16) uint32_t a[3][8][4];       // 384 B
        } pipe;
        struct {
            float y[DECODE_BM][128];               // 4 KiB
            float fwht[128];                       // 512 B
        } epi;
    } smem;
    __shared__ int32_t row_slots[DECODE_BM];
    __shared__ float row_weights[DECODE_BM];
    __shared__ float row_cterm[DECODE_BM];

    const int blk = blockIdx.y;
    const int tid = threadIdx.x;
    const int expert_id = tile_expert[tile_idx];
    const int nrows = tile_rows_arr[tile_idx];
    const int s_start = tile_slot_start[tile_idx];
    const int il_blocks = I_local >> 7;

    if (tid < DECODE_BM) {
        const int idx = (tid < nrows) ? tid : 0;
        const int slot = sorted_slots[s_start + idx];
        row_slots[tid] = slot;
        row_weights[tid] = sorted_weights[s_start + idx] * routed_scaling_factor;
        const float* ms = mid_scale + static_cast<size_t>(slot) * il_blocks;
        const float* ma = mid_sum + static_cast<size_t>(slot) * il_blocks;
        float ct = 0.0f;
        for (int b = 0; b < il_blocks; ++b) {
            ct = fmaf(ms[b], ma[b], ct);
        }
        row_cterm[tid] = ct;
    }
    __syncthreads();

    const Fitq2MatrixDesc desc_dn = descs[2 * expert_id + 1];
    const uint32_t* dn_streams = stream_slab + desc_dn.stream_offset_u32;
    const float* dn_s_row = s_row_slab + desc_dn.s_row_offset;
    const uint32_t* dn_out_signs = (desc_dn.flags & FLAG_HAS_OUT_SIGNS)
        ? (signs_slab + desc_dn.out_signs_offset)
        : nullptr;

    const int n_tiles_total = H >> 4;
    const int nt_start = blk << 3;

    if (nrows == 1) {
        float y1[1];
        dispatch_dot_block128_a8<1>(
            desc_dn.code_id, dn_streams, n_tiles_total, nt_start, I_local, 0, il_blocks,
            row_slots, mid_i8, mid_scale, smem.pipe.tiles, smem.pipe.a, tid, y1
        );
        smem.epi.y[0][tid] = y1[0];
    } else if (nrows <= 4) {
        float y4[4];
        dispatch_dot_block128_a8<4>(
            desc_dn.code_id, dn_streams, n_tiles_total, nt_start, I_local, 0, il_blocks,
            row_slots, mid_i8, mid_scale, smem.pipe.tiles, smem.pipe.a, tid, y4
        );
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            smem.epi.y[r][tid] = y4[r];
        }
    } else {
        float y8[8];
        dispatch_dot_block128_a8<8>(
            desc_dn.code_id, dn_streams, n_tiles_total, nt_start, I_local, 0, il_blocks,
            row_slots, mid_i8, mid_scale, smem.pipe.tiles, smem.pipe.a, tid, y8
        );
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            smem.epi.y[r][tid] = y8[r];
        }
    }
    __syncthreads();

    const int out_row = (blk << 7) + tid;
    const float sr = dn_s_row[out_row] * desc_dn.unit;
    const float os = (dn_out_signs != nullptr) ? sign_bit_mult(dn_out_signs, out_row) : 1.0f;

    for (int r = 0; r < nrows; ++r) {
        float y = sr * (smem.epi.y[r][tid] - desc_dn.centre_eff * row_cterm[r]);
        if (desc_dn.rot_out_log2 == 7) {
            y = fwht128_block(y, smem.epi.fwht, tid) * os;
        }
        const int slot = row_slots[r];
        slot_out[static_cast<size_t>(slot) * H + out_row] = __float2bfloat16(row_weights[r] * y);
    }
}

// ============================================================================
// Path 3 (Reference A16 FP32-activation Decode): pipelined, 0-spill.
// ============================================================================

__global__ __launch_bounds__(128, 4) void fitq2_gate_up_swiglu_decode_a16_kernel(
    const int32_t* __restrict__ topk_ids,
    const uint32_t* __restrict__ stream_slab,
    const float* __restrict__ s_row_slab,
    const uint32_t* __restrict__ signs_slab,
    const Fitq2MatrixDesc* __restrict__ descs,
    const float* __restrict__ act_cterm,
    const float* __restrict__ act_f32,
    int H,
    int I_local,
    int num_experts,
    int top_k,
    float swiglu_limit,
    float* __restrict__ mid_sum,
    float* __restrict__ mid_f32
) {
    __shared__ alignas(16) uint32_t smem_tiles[3][512];
    __shared__ float smem_fwht[128];
    __shared__ float smem_red[4];

    const int blk = blockIdx.y;
    const int slot = blockIdx.x;
    const int tid = threadIdx.x;
    const int m = slot / top_k;
    const int expert_id = topk_ids[slot];
    const int il_blocks = I_local >> 7;

    if (expert_id < 0 || expert_id >= num_experts) {
        mid_f32[static_cast<size_t>(slot) * I_local + (blk << 7) + tid] = 0.0f;
        if (tid == 0) {
            mid_sum[static_cast<size_t>(slot) * il_blocks + blk] = 0.0f;
        }
        return;
    }

    const Fitq2MatrixDesc desc_gu = descs[2 * expert_id + 0];
    const Fitq2MatrixDesc desc_dn = descs[2 * expert_id + 1];
    const uint32_t* gu_streams = stream_slab + desc_gu.stream_offset_u32;
    const float* gu_s_row = s_row_slab + desc_gu.s_row_offset;
    const uint32_t* gu_out_signs = (desc_gu.flags & FLAG_HAS_OUT_SIGNS)
        ? (signs_slab + desc_gu.out_signs_offset)
        : nullptr;

    const int n_tiles_total = (2 * I_local) >> 4;
    const int half_n_tiles = I_local >> 4;
    const int nt_g = blk << 3;
    const int nt_u = half_n_tiles + nt_g;

    const float* a_f32_row = act_f32 + static_cast<size_t>(m) * H;
    const float c_term = act_cterm[m];

    const float acc_g = dispatch_dot_block128_a16(
        desc_gu.code_id, gu_streams, n_tiles_total, nt_g, H, a_f32_row, smem_tiles, tid
    );
    const float acc_u = dispatch_dot_block128_a16(
        desc_gu.code_id, gu_streams, n_tiles_total, nt_u, H, a_f32_row, smem_tiles, tid
    );

    const int row_g = (blk << 7) + tid;
    const int row_u = I_local + row_g;

    float g = gu_s_row[row_g] * desc_gu.unit * (acc_g - desc_gu.centre_eff * c_term);
    float u = gu_s_row[row_u] * desc_gu.unit * (acc_u - desc_gu.centre_eff * c_term);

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

    mid_f32[static_cast<size_t>(slot) * I_local + row_g] = h;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    float wsum = h;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        wsum += __shfl_xor_sync(0xFFFFFFFFu, wsum, off);
    }
    if (lane == 0) {
        smem_red[warp] = wsum;
    }
    __syncthreads();
    if (tid == 0) {
        mid_sum[static_cast<size_t>(slot) * il_blocks + blk] =
            smem_red[0] + smem_red[1] + smem_red[2] + smem_red[3];
    }
}

__global__ __launch_bounds__(128, 4) void fitq2_down_parallel_decode_a16_kernel(
    const int32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_weights,
    const uint32_t* __restrict__ stream_slab,
    const float* __restrict__ s_row_slab,
    const uint32_t* __restrict__ signs_slab,
    const Fitq2MatrixDesc* __restrict__ descs,
    const float* __restrict__ mid_sum,
    const float* __restrict__ mid_f32,
    int H,
    int I_local,
    int num_experts,
    float routed_scaling_factor,
    __nv_bfloat16* __restrict__ slot_out
) {
    __shared__ alignas(16) uint32_t smem_tiles[3][512];
    __shared__ float smem_fwht[128];

    const int blk = blockIdx.y;
    const int slot = blockIdx.x;
    const int tid = threadIdx.x;
    const int out_row = (blk << 7) + tid;
    const int expert_id = topk_ids[slot];

    if (expert_id < 0 || expert_id >= num_experts) {
        slot_out[static_cast<size_t>(slot) * H + out_row] = __float2bfloat16(0.0f);
        return;
    }

    const Fitq2MatrixDesc desc_dn = descs[2 * expert_id + 1];
    const uint32_t* dn_streams = stream_slab + desc_dn.stream_offset_u32;
    const float* dn_s_row = s_row_slab + desc_dn.s_row_offset;
    const uint32_t* dn_out_signs = (desc_dn.flags & FLAG_HAS_OUT_SIGNS)
        ? (signs_slab + desc_dn.out_signs_offset)
        : nullptr;

    const int n_tiles_total = H >> 4;
    const int nt_start = blk << 3;
    const int il_blocks = I_local >> 7;

    const float* m_sum_row = mid_sum + static_cast<size_t>(slot) * il_blocks;
    const float* m_f32_row = mid_f32 + static_cast<size_t>(slot) * I_local;
    float c_term_dn = 0.0f;
    for (int b = 0; b < il_blocks; ++b) {
        c_term_dn += m_sum_row[b];
    }

    const float acc = dispatch_dot_block128_a16(
        desc_dn.code_id, dn_streams, n_tiles_total, nt_start, I_local, m_f32_row, smem_tiles, tid
    );

    float y = dn_s_row[out_row] * desc_dn.unit * (acc - desc_dn.centre_eff * c_term_dn);
    if (desc_dn.rot_out_log2 == 7) {
        y = fwht128_block(y, smem_fwht, tid);
        if (dn_out_signs != nullptr) {
            y *= sign_bit_mult(dn_out_signs, out_row);
        }
    }

    const float rw = topk_weights[slot] * routed_scaling_factor;
    slot_out[static_cast<size_t>(slot) * H + out_row] = __float2bfloat16(rw * y);
}

void launch_fitq2_decode(
    const int32_t* topk_ids,
    const float* topk_weights,
    const uint32_t* stream_slab,
    const float* s_row_slab,
    const uint32_t* signs_slab,
    const Fitq2MatrixDesc* descs,
    const int8_t* act_i8,
    const float* act_scale,
    const float* act_cterm,
    const float* act_f32,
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
    bool use_a16,
    cudaStream_t stream
) {
    if (M <= 0) {
        return;
    }
    int8_t* mid_i8 = reinterpret_cast<int8_t*>(scratch_base + layout.mid_i8_off);
    float* mid_scale = reinterpret_cast<float*>(scratch_base + layout.mid_scale_off);
    float* mid_sum = reinterpret_cast<float*>(scratch_base + layout.mid_sum_off);
    float* mid_f32 = use_a16 ? reinterpret_cast<float*>(scratch_base + layout.mid_f32_off) : nullptr;
    __nv_bfloat16* slot_out = reinterpret_cast<__nv_bfloat16*>(scratch_base + layout.prefill_slot_out_off);

    if (use_a16) {
        const dim3 grid_gu(M * top_k, I_local / 128);
        const dim3 grid_dn(M * top_k, H / 128);
        fitq2_gate_up_swiglu_decode_a16_kernel<<<grid_gu, 128, 0, stream>>>(
            topk_ids, stream_slab, s_row_slab, signs_slab, descs,
            act_cterm, act_f32, H, I_local, num_experts, top_k, swiglu_limit,
            mid_sum, mid_f32
        );
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        fitq2_down_parallel_decode_a16_kernel<<<grid_dn, 128, 0, stream>>>(
            topk_ids, topk_weights, stream_slab, s_row_slab, signs_slab, descs,
            mid_sum, mid_f32, H, I_local, num_experts, routed_scaling_factor,
            slot_out
        );
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        launch_fitq2_reduce_slots_bf16(
            topk_ids, slot_out, M, H, num_experts, top_k, output_bf16, stream
        );
        return;
    }

    const int sk = layout.decode_sk;
    if (sk > 1) {
        // Tiny-M (M <= 2): split-K parallel gate+up + parallel-expert down -> saturate the available SMs.
        float* gu_partials = reinterpret_cast<float*>(scratch_base + layout.decode_gu_partials_off);
        const dim3 grid_gu_sk(M * top_k, (2 * I_local) / 128, sk);
        const dim3 grid_gu_ep(M * top_k, I_local / 128);
        const dim3 grid_dn(M * top_k, H / 128);

        fitq2_gate_up_splitk_decode_kernel<<<grid_gu_sk, 128, 0, stream>>>(
            topk_ids, stream_slab, descs, act_i8, act_scale,
            H, I_local, num_experts, top_k, sk, gu_partials
        );
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        fitq2_gate_up_epilogue_decode_kernel<<<grid_gu_ep, 128, 0, stream>>>(
            topk_ids, s_row_slab, signs_slab, descs, act_cterm, gu_partials,
            I_local, num_experts, top_k, sk, swiglu_limit,
            mid_i8, mid_scale, mid_sum
        );
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        fitq2_down_parallel_decode_kernel<<<grid_dn, 128, 0, stream>>>(
            topk_ids, topk_weights, stream_slab, s_row_slab, signs_slab, descs,
            mid_i8, mid_scale, mid_sum, H, I_local, num_experts,
            routed_scaling_factor, slot_out
        );
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        launch_fitq2_reduce_slots_bf16(
            topk_ids, slot_out, M, H, num_experts, top_k, output_bf16, stream
        );
        return;
    }

    // Multi-token decode (M >= 3): group tokens by expert (DECODE_BM = 8) so shared expert weights
    // are read and unpacked once across all tokens sharing that expert.
    launch_fitq2_bucket_routes(
        topk_ids, topk_weights, scratch_base, layout, M, num_experts, top_k, DECODE_BM, stream
    );

    const int32_t* total_tiles = reinterpret_cast<const int32_t*>(scratch_base + layout.prefill_total_tiles_off);
    const int32_t* tile_expert = reinterpret_cast<const int32_t*>(scratch_base + layout.prefill_tile_expert_off);
    const int32_t* tile_rows = reinterpret_cast<const int32_t*>(scratch_base + layout.prefill_tile_rows_off);
    const int32_t* tile_slot_start = reinterpret_cast<const int32_t*>(scratch_base + layout.prefill_tile_slot_start_off);
    const int32_t* sorted_slots = reinterpret_cast<const int32_t*>(scratch_base + layout.prefill_sorted_slots_off);
    const int32_t* sorted_tokens = reinterpret_cast<const int32_t*>(scratch_base + layout.prefill_sorted_tokens_off);
    const float* sorted_weights = reinterpret_cast<const float*>(scratch_base + layout.prefill_sorted_weights_off);

    const dim3 grid_gu(layout.max_prefill_tiles, I_local / 128);
    const dim3 grid_dn(layout.max_prefill_tiles, H / 128);

    fitq2_gate_up_swiglu_grouped_decode_kernel<<<grid_gu, 128, 0, stream>>>(
        total_tiles, tile_expert, tile_rows, tile_slot_start,
        sorted_slots, sorted_tokens,
        stream_slab, s_row_slab, signs_slab, descs,
        act_i8, act_scale, act_cterm,
        H, I_local, swiglu_limit,
        mid_i8, mid_scale, mid_sum
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    fitq2_down_grouped_decode_kernel<<<grid_dn, 128, 0, stream>>>(
        total_tiles, tile_expert, tile_rows, tile_slot_start,
        sorted_slots, sorted_weights,
        stream_slab, s_row_slab, signs_slab, descs,
        mid_i8, mid_scale, mid_sum,
        H, I_local, routed_scaling_factor,
        slot_out
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    launch_fitq2_reduce_slots_bf16(
        topk_ids, slot_out, M, H, num_experts, top_k, output_bf16, stream
    );
}

}  // namespace fitq2
