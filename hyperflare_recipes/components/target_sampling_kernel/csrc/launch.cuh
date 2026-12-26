// SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include <cstdint>
#include <cuda_runtime.h>

namespace target {
constexpr int V = 129280, G = 16, T = 1024, SLICE = V / G, R = 8192;
constexpr int row_bytes = 4608;
struct Row;
struct In {
    const float *logits;
    const int *hist;
    const int64_t *cand;
    const int *slots;
    const float *params;
    const unsigned *gmask;
    const int *gen_on;
    const int *limits;
    const int64_t *gens;
    const int *live;
    const int64_t *genr;
    const int *status;
    const int *topk;
    const int64_t *indices;
    const int *offsets, *index;
    const unsigned *masks;
    float *scores, *out, *maximum;
    bool *valid;
    Row *scratch;
    int batch, width, capacity, packed, mask_rows, running;
    int64_t cstride, mask_stride;
};

cudaError_t launch(const In &a, cudaStream_t stream);
} // namespace target
