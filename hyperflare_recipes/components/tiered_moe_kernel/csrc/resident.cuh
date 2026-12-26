// SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
// SPDX-License-Identifier: Apache-2.0


#pragma once

#include <cstdint>

namespace tiered_moe::resident {

#ifdef __CUDACC__
#define RESIDENT_INLINE __host__ __device__ inline
#else
#define RESIDENT_INLINE inline
#endif

RESIDENT_INLINE void bind_ready(
    int layer, int experts, int e, int slot, int completion,
    const uint8_t* unpack, const int64_t* offsets, const int32_t* rates, const int64_t* sizes,
    int64_t* gate_up, int64_t* down, uint8_t* ready
) {
    if (e < 0 || e >= experts || slot < 0 || completion >= 0 || (unpack && unpack[slot])) return;
    const int64_t words = sizes[rates[layer * experts + e]] / 12;
    const int64_t start = offsets[slot] / 4;
    gate_up[2 * e] = start;
    gate_up[2 * e + 1] = start + words;
    down[e] = start + 2 * words;
    ready[e] = 1;
}

RESIDENT_INLINE void split_route(
    int experts, const uint8_t* ready, int e, float weight,
    int32_t& hit, float& hit_weight, int32_t& miss, float& miss_weight
) {
    const bool valid = e >= 0 && e < experts;
    const bool resident = valid && ready[e];
    hit = resident ? e : -1;
    miss = valid && !resident ? e : -1;
    hit_weight = resident ? weight : 0.0f;
    miss_weight = valid && !resident ? weight : 0.0f;
}

#undef RESIDENT_INLINE

}  // namespace tiered_moe::resident
