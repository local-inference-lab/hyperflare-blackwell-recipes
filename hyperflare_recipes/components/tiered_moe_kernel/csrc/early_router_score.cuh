// SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
// SPDX-License-Identifier: Apache-2.0

// Per-engine history, live-row masking and native CUDA streams.
#pragma once

#include <cuda/atomic>
#include <cuda_bf16.h>
#include <torch/extension.h>

namespace tiered_moe::forecast {

constexpr int width = 5120;
constexpr int experts = 384;

__device__ __forceinline__ float reduce_warp(float value) {
    #pragma unroll
    for (int offset = 16; offset; offset >>= 1)
        value += __shfl_down_sync(0xffffffffu, value, offset);
    return value;
}

struct alignas(16) Bf16Group {
    __nv_bfloat16 elements[8];
};

struct Gate {
    const Bf16Group *input, *norm, *weights;
    const float *bias;
};

Gate checked_gate(torch::Tensor input, torch::Tensor norm, torch::Tensor weight, torch::Tensor bias,
                  torch::Tensor live, torch::Tensor scores);

// One warp per expert; reuse the norm-weighted gate across all live rows.
template<int Rows>
__device__ __forceinline__ void score(
    const Bf16Group* input, const Bf16Group* norm, const Bf16Group* weights,
    const float* bias, const int* live, int rows, float* scores
) {
    constexpr int groups = width / 8;
    int expert = blockIdx.x * 8 + threadIdx.x / 32, lane = threadIdx.x & 31;
    int count = min(rows, max(0, *live));
    float acc[Rows] = {};
    if (count) {
        for (int g = lane; g < groups; g += 32) {
            auto w = weights[expert * groups + g], scale = norm[g];
            float f[8];
            #pragma unroll
            for (int i = 0; i < 8; ++i)
                f[i] = __bfloat162float(w.elements[i]) * __bfloat162float(scale.elements[i]);
            #pragma unroll
            for (int r = 0; r < Rows; ++r) {
                if (r < count) {
                    auto h = input[r * groups + g];
                    float dot = 0;
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) dot += f[i] * __bfloat162float(h.elements[i]);
                    acc[r] += dot;
                }
            }
        }
    }
    #pragma unroll
    for (int r = 0; r < Rows; ++r) {
        float v = reduce_warp(acc[r]);
        if (!lane && r < rows)
            scores[r * experts + expert] = r < count ? 1.f / (1.f + __expf(-v)) + bias[expert] : -1.e30f;
    }
}

// All output lanes publish before the representative thread increments.
// An acquire/release chain transfers visibility of every block's writes to
// the final block. Other blocks exit immediately, even on a partial grid.
__device__ __forceinline__ bool last_scorer(float* counter) {
    __shared__ int last;
    __syncthreads();
    if (threadIdx.x == 0) {
        cuda::atomic_ref<float, cuda::thread_scope_device> n(*counter);
        last = n.fetch_add(1.f, cuda::memory_order_acq_rel) == float(gridDim.x - 1);
    }
    __syncthreads();
    return last;
}

}  // namespace tiered_moe::forecast
