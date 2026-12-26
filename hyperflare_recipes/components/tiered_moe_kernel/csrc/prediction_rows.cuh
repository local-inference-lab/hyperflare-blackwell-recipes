// SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "abi_ring.cuh"
#include <algorithm>

namespace tiered_moe {

// The recurrent kernels address eight rows in each depth slot. Each tile owns
// its own complete slot sequence. Only the projections can reuse scratch.
struct PredictionTile {
    int count;
    const int32_t* valid;
    const __nv_bfloat16* hidden;
    const int32_t* ids;
    const float* weights;
    float* state;
    float* kv;
    float* near_scores;
    float* far_scores;
};

struct PredictionRows {
    int capacity;
    int count;

    PredictionRows(int requested, bool wide)
        : capacity(wide ? 16 : 8), count(std::min(requested, capacity)) {}

    int64_t bank_stride(const torch::Tensor& cache, int slots, int dim) const {
        const int banks = capacity / 8;
        TORCH_CHECK(cache.numel() % (banks * 2 * 8 * dim) == 0 &&
                    cache.numel() / banks >= static_cast<int64_t>(slots) * 2 * 8 * dim,
                    "shadow_kv_cache must hold a complete depth history per prediction tile");
        return cache.numel() / banks;
    }
};

// Graph replay can change the valid prefix without changing the launch shape.
// Keep the second tile's count on device, outside the shared projection space.
__global__ void prediction_tail_count(const int32_t* valid, int32_t* tail) {
    *tail = max(8, *valid) - 8;
}

inline const int32_t* prediction_tile_valid(
    const int32_t* valid, int first, const torch::Tensor& scratch, cudaStream_t stream
) {
    if (first == 0 || valid == nullptr) return valid;
    auto* tail = reinterpret_cast<int32_t*>(scratch.data_ptr<float>() + scratch.numel() - 1);
    prediction_tail_count<<<1, 1, 0, stream>>>(valid, tail);
    return tail;
}

}  // namespace tiered_moe
