// SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cmath>
#include <cstdint>

#ifdef __CUDACC__
#define PREFETCH_INLINE __device__ __forceinline__
#else
#define PREFETCH_INLINE inline
#endif

namespace tiered_moe {

struct RouterPolicy {
    int kind;
    double threshold;
    bool early = false;

    template <typename T>
    PREFETCH_INLINE static T midpoint(T kth, T runner_up) {
        return (kth + runner_up) * T(0.5);
    }

    template <typename T>
    PREFETCH_INLINE T probability(T margin) const {
        T arg = (kind == 0 ? T(23.64) : T(16.05)) * margin - (kind == 0 ? T(0.82) : T(0.83));
        T p = T(1) / (T(1) + std::exp(-arg));
        return p >= T(0.12) ? p : T(0);
    }

    template <typename T>
    PREFETCH_INLINE static bool protect(T probability) {
        return probability >= T(0.3);
    }

    // Early forecasts rank residents by use and age. They can load an
    // expert before its first demand, even when every resident has history.
    PREFETCH_INLINE bool can_replace(float resident, float incoming) const {
        return early || !(resident > incoming);
    }

    template <typename T>
    PREFETCH_INLINE bool prefer(T value, int id, T best, int previous) const {
        return value > best || (!early && kind >= 0 && id >= 0 && value == best && id < previous);
    }

    int budget() const { return kind == 0 ? 12 : 1; }

    PREFETCH_INLINE double minimum() const { return kind == 0 ? threshold : 0.85; }
};

struct PrefetchLimits {
    int budget;
    float probability_floor;

    // Correlated rows can inflate the union even when no single prediction
    // justifies displacing an expert from a shared class.
    PREFETCH_INLINE static float row_floor(bool shared) {
        return shared ? 0.99f : 0.12f;
    }

    PREFETCH_INLINE float row_weight(float survival) const {
        return probability_floor > 0.0f && survival > 0.0f ? 1.0f : survival;
    }

    PREFETCH_INLINE float miss_probability(float probability, float survival, bool shared = false) const {
        return probability < row_floor(shared) ? 1.0f : 1.0f - row_weight(survival) * probability;
    }

    // The decayed score fits in 31 bits. Prefer any unprotected victim
    // before breaking ties by use, age and physical slot order.
    PREFETCH_INLINE static uint64_t slab_key(uint64_t score, uint32_t rank, float probability) {
        return (uint64_t(RouterPolicy::protect(probability)) << 63) | (score << 32) | rank;
    }
};

PREFETCH_INLINE PrefetchLimits prefetch_limits(int calibration, bool all_in_ram, bool distant, int budget) {
    if (calibration != 2 || !all_in_ram) return {budget, 0.0f};
    return {int(!distant && budget > 0), 0.85f};
}

}  // namespace tiered_moe

#undef PREFETCH_INLINE
