// SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#ifdef __CUDACC__
#define CANDIDATE_INLINE __host__ __device__ inline
#else
#define CANDIDATE_INLINE inline
#endif

namespace tiered_moe {

// Persistent owners are relative to the target row that owns the slot. This lets
// target demand and prefetch evict a draft occupant with their usual base + owner.
struct VramCandidate {
    int slot;
    int owner_base;

    // Publish a successful reservation and retire only links to this slot.
    CANDIDATE_INLINE int replace(
        int index, int32_t* owner, int32_t* resident, int32_t* inflight,
        int32_t* bypass, uint8_t* n_cmds
    ) const {
        const int old = owner[slot];
        if (old >= 0) {
            const int prev = owner_base + old;
            if (resident[prev] == slot) resident[prev] = -1;
            if (inflight[prev] == slot) {
                inflight[prev] = -1;
                bypass[prev] = 0;
                if (n_cmds) n_cmds[prev] = 0;
            }
        }
        owner[slot] = index - owner_base;
        return old;
    }
};

CANDIDATE_INLINE int64_t draft_candidate(int slot, int owner_base) {
    return (static_cast<int64_t>(owner_base) << 32) | slot;
}

CANDIDATE_INLINE VramCandidate vram_candidate(
    const int64_t* directory, int64_t base, int offset, int row_base
) {
    if (base >= 0) return {static_cast<int>(base) + offset, row_base};
    const int64_t ref = directory[offset - base];
    return {static_cast<int>(ref), static_cast<int>(ref >> 32)};
}

// Protect one batched visit to each of three draft layers through the following
// target sweep. Leave at least half the candidate set open to target demand.
CANDIDATE_INLINE uint64_t draft_pin_until(
    uint64_t step, int layers, int capacity, int pinned, int route
) {
    // A draft row with no eviction candidates has only permanent hits.
    if (capacity == 0) return UINT64_MAX;
    return pinned + route < capacity / 2 ? step + (layers - 1) + 2 : step;
}

}  // namespace tiered_moe

#undef CANDIDATE_INLINE
