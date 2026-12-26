// SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <cuda_runtime.h>

namespace trellis {
constexpr int MaxRows = 64, MaxSplitRows = 16;

// Flat views into tensors owned by the calling stream. The two sets of
// dynamic projection offsets can change between calls on that stream.
struct Inputs {
    const void *source;
    const int *ids;
    const float *weights;
    const uint32_t *pool;
    const int64_t *w13, *w2;
    const int *rates;
    const uint8_t *up_scales, *down_scales;
    const uint16_t *rot;
    const int *resident_ids;
    const float *saved;
    const void *prepared_tiles;
    const int64_t *pool_bytes;
    int64_t pool_words, up_bytes, down_bytes;
    const int64_t *arrivals;
    const int *groups;
    int blocks;
};
constexpr int plane_bytes(int rows) {
    constexpr int H = 5120, I = FLARE_TRELLIS_INTERMEDIATE, K = 6;
    return rows * (K * 16 + 2 * (H + K * I) + 2 * (H + K * I) / 32);
}
constexpr int scratch_bytes(int rows) {
    return plane_bytes(rows) + rows * 6 * 20 * FLARE_TRELLIS_INTERMEDIATE * sizeof(float);
}
int single_scratch_bytes(int rows, bool grouped = false);
cudaError_t launch(Inputs input, int rows, void *scratch, void *output, bool save, cudaStream_t stream);
} // namespace trellis
