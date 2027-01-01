// SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
// SPDX-License-Identifier: Apache-2.0

#include <c10/cuda/CUDAException.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>

#include "fitq2_types.cuh"
#include "fitq2_unpack.cuh"

namespace fitq2 {

// Stage 0: Layer-shared input sign + Sylvester FWHT + block-128 A8 / A16 activation prep.
// Supports any power-of-2 rot_in in {1, 16, 32, 64, 128, 256, 512, 1024} (rot_in_log2 in 0..10).
// Grid: (M, K / max(128, rot_in)), Block: max(128, rot_in) threads (<= 1024).
// Each CTA handles one rot_in block (or one 128-element A8 block when rot_in <= 128).
__global__ void fitq2_fwht_act_kernel(
    const __nv_bfloat16* __restrict__ x,        // [M, K]
    const uint32_t* __restrict__ sign_words,    // [K / 32] or nullptr when rot_in_log2 == 0
    int K,
    int rot_in_log2,
    bool emit_a16,
    int8_t* __restrict__ a_i8,                  // [M, K]
    float* __restrict__ a_scale,                // [M, K / 128]
    float* __restrict__ a_block_cterm,          // [M, K / 128] (partial scale * sum_a, or sum_x in A16)
    float* __restrict__ x_rot_f32               // [M, K] (written only when emit_a16)
) {
    extern __shared__ float smem[];  // blockDim.x floats + 32 reduction floats

    const int m = blockIdx.x;
    const int blk_size = blockDim.x;  // max(128, 1 << rot_in_log2)
    const int tid = threadIdx.x;
    const int col = blockIdx.y * blk_size + tid;
    if (col >= K) {
        return;
    }

    float v = __bfloat162float(x[static_cast<size_t>(m) * K + col]);
    if (rot_in_log2 > 0 && sign_words != nullptr) {
        v *= sign_bit_mult(sign_words, col);
    }

    const int rot_size = (rot_in_log2 > 0) ? (1 << rot_in_log2) : 1;
    if (rot_size > 1) {
        const int lane = tid & 31;
        // Warp-level butterfly stages up to min(rot_size, 32).
        const int warp_limit = (rot_size < 32) ? rot_size : 32;
        for (int stride = 1; stride < warp_limit; stride <<= 1) {
            const float other = __shfl_xor_sync(0xFFFFFFFFu, v, stride);
            v = (lane & stride) ? (other - v) : (v + other);
        }
        // Cross-warp stages in shared memory for rot_size >= 64 (up to 1024).
        if (rot_size >= 64) {
            for (int stride = 32; stride < rot_size; stride <<= 1) {
                smem[tid] = v;
                __syncthreads();
                const float other = smem[tid ^ stride];
                v = (tid & stride) ? (other - v) : (v + other);
                __syncthreads();
            }
        }
        v *= rsqrtf(static_cast<float>(rot_size));
    }

    if (emit_a16 && x_rot_f32 != nullptr) {
        x_rot_f32[static_cast<size_t>(m) * K + col] = v;
    }

    // Partition this CTA into sub-blocks of 128 elements (1 sub-block for rot<=128, up to 8 for rot=1024).
    // Each 128-element sub-block corresponds to 4 contiguous warps.
    const int sub_blk = tid >> 7;        // 0 .. (blk_size / 128 - 1)
    const int sub_tid = tid & 127;       // 0 .. 127
    const int sub_warp = sub_tid >> 5;   // 0 .. 3
    const int lane = tid & 31;
    const int global_b128 = (blockIdx.y * (blk_size >> 7)) + sub_blk;
    const int n_b128 = K >> 7;
    float* red_base = smem + blk_size + sub_blk * 4;

    if (emit_a16) {
        // Compute per-128-block sum of rotated FP32 activations for factored-centre A16 decode.
        float wsum = v;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            wsum += __shfl_xor_sync(0xFFFFFFFFu, wsum, off);
        }
        if (lane == 0) {
            red_base[sub_warp] = wsum;
        }
        __syncthreads();
        if (sub_tid == 0) {
            const float bsum = red_base[0] + red_base[1] + red_base[2] + red_base[3];
            a_block_cterm[static_cast<size_t>(m) * n_b128 + global_b128] = bsum;
        }
        return;
    }

    // Normative FITQ 2.0 block-128 A8 quantization (FORMAT.md section 4).
    float wmax = fabsf(v);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        wmax = fmaxf(wmax, __shfl_xor_sync(0xFFFFFFFFu, wmax, off));
    }
    if (lane == 0) {
        red_base[sub_warp] = wmax;
    }
    __syncthreads();
    float amax = fmaxf(fmaxf(red_base[0], red_base[1]), fmaxf(red_base[2], red_base[3]));
    if (amax < 1e-8f) {
        amax = 1e-8f;
    }
    const float s_inv = 127.0f / amax;
    const float scale = amax / 127.0f;

    int qi = __float2int_rn(v * s_inv);
    if (qi < -127) qi = -127;
    if (qi > 127) qi = 127;
    a_i8[static_cast<size_t>(m) * K + col] = static_cast<int8_t>(qi);

    int wsum = qi;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        wsum += __shfl_xor_sync(0xFFFFFFFFu, wsum, off);
    }
    __syncthreads();
    if (lane == 0) {
        red_base[sub_warp] = static_cast<float>(wsum);
    }
    __syncthreads();
    if (sub_tid == 0) {
        const float sum_a = red_base[0] + red_base[1] + red_base[2] + red_base[3];
        a_scale[static_cast<size_t>(m) * n_b128 + global_b128] = scale;
        a_block_cterm[static_cast<size_t>(m) * n_b128 + global_b128] = scale * sum_a;
    }
}

// Reduce per-128-block c_term partials [M, K/128] -> a_cterm[M] in deterministic block order.
__global__ void fitq2_reduce_cterm_kernel(
    const float* __restrict__ block_cterm,  // [M, n_b128]
    int M,
    int n_b128,
    float* __restrict__ a_cterm             // [M]
) {
    const int m = blockIdx.x * blockDim.x + threadIdx.x;
    if (m >= M) {
        return;
    }
    const float* row = block_cterm + static_cast<size_t>(m) * n_b128;
    float acc = 0.0f;
    for (int b = 0; b < n_b128; ++b) {
        acc += row[b];
    }
    a_cterm[m] = acc;
}

// Standalone unit-test kernel: unpack one 16x16 FITQ 2.0 tile to uint8[256].
__global__ void fitq2_unpack_tile_test_kernel(
    const uint32_t* __restrict__ words,
    uint8_t code_id,
    uint8_t* __restrict__ out_u8
) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        decode_ring_u8_dispatch(code_id, words, 256, out_u8);
    }
}

void launch_fitq2_fwht_act(
    const void* x_bf16,
    const uint32_t* sign_words,
    int M,
    int K,
    int rot_in_log2,
    bool emit_a16,
    int8_t* a_i8,
    float* a_scale,
    float* a_cterm,
    float* x_rot_f32,
    float* scratch_block_cterm,
    cudaStream_t stream
) {
    if (M <= 0 || K <= 0) {
        return;
    }
    const int rot_size = (rot_in_log2 > 0) ? (1 << rot_in_log2) : 1;
    const int blk_size = (rot_size > 128) ? rot_size : 128;
    const int n_b128 = K / 128;
    const dim3 grid(M, K / blk_size);
    const dim3 block(blk_size);
    const size_t smem_bytes = static_cast<size_t>(blk_size + (blk_size / 128) * 4) * sizeof(float);

    fitq2_fwht_act_kernel<<<grid, block, smem_bytes, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(x_bf16),
        sign_words,
        K,
        rot_in_log2,
        emit_a16,
        a_i8,
        a_scale,
        scratch_block_cterm,
        x_rot_f32
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    const int red_threads = 128;
    const int red_blocks = (M + red_threads - 1) / red_threads;
    fitq2_reduce_cterm_kernel<<<red_blocks, red_threads, 0, stream>>>(
        scratch_block_cterm,
        M,
        n_b128,
        a_cterm
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void launch_fitq2_unpack_tile_test(
    const uint32_t* words,
    uint8_t code_id,
    uint8_t* out_u8,
    cudaStream_t stream
) {
    fitq2_unpack_tile_test_kernel<<<1, 1, 0, stream>>>(words, code_id, out_u8);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace fitq2
