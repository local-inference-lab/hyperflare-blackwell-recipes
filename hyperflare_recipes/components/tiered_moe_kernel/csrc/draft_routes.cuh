// SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cmath>

#ifdef __CUDACC__
#define DRAFT_INLINE __device__ __forceinline__
#else
#define DRAFT_INLINE inline
#endif

namespace tiered_moe {

constexpr int draft_experts = 128;
constexpr int draft_picks = 3;

DRAFT_INLINE int prefix_row(const int* offsets, int index, int depth) {
    int b = index / depth;
    int row = offsets[b] + index % depth;
    return row < offsets[b + 1] ? row : -1;
}

DRAFT_INLINE bool in_prefix(const int* offsets, int batch, int row, int depth) {
    int first = 0;
    while (first + 1 < batch) {
        int mid = (first + batch) / 2;
        if (offsets[mid] <= row) first = mid;
        else batch = mid;
    }
    return row - offsets[first] < depth;
}

template <typename T>
struct DraftChoice {
    T score;
    int id;

    DRAFT_INLINE static T activate(T value) {
        return std::sqrt((value > 0 ? value : T(0)) + std::log1p(std::exp(-std::abs(value))));
    }

    DRAFT_INLINE void consider(T value, int expert) {
        if (expert >= 0 && !std::isnan(value)
            && (id < 0 || value > score || (value == score && expert > id))) {
            score = value;
            id = expert;
        }
    }
};

template <typename T>
DRAFT_INLINE void write_routes(
    const T* logits, const int* picks, T scale, bool normalize, T* selected, int* ids, T* weights
) {
    T sum = 0;
    for (int j = 0; j < draft_picks; ++j) {
        int e = picks[j];
        ids[j] = e;
        selected[j] = e < 0 ? T(0) : logits[e];
        weights[j] = e < 0 ? T(0) : DraftChoice<T>::activate(logits[e]);
        sum += weights[j];
    }
    for (int j = 0; j < draft_picks; ++j) {
        if (normalize) weights[j] /= sum + T(1e-20);
        weights[j] *= scale;
    }
}

}  // namespace tiered_moe

#undef DRAFT_INLINE
