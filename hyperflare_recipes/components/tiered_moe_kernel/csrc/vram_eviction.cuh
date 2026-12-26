// SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cmath>
#include <cstdint>
#include <cstring>

#ifdef __CUDACC__
#define EVICTION_INLINE __device__ __forceinline__
#else
#define EVICTION_INLINE inline
#endif

namespace tiered_moe {

constexpr int ADMIT_THRESHOLD = 2;
constexpr int ADMIT_MAX_FREQ = 16;
constexpr int META_HEADER = 16;
constexpr int64_t NO_VRAM_VICTIMS = -1;

// Directory storage includes the draft row. Permanent draft hits cannot
// replace a target slot, so they contribute neither a visit nor a clock tick.
struct EvictionSweep {
    int layers;
    int visits;

    EVICTION_INLINE static EvictionSweep read(const int64_t* meta) {
        const int layers = int(meta[0]);
        const int tail = META_HEADER + 4 * (layers - 1);
        const bool fixed = layers > 1 && meta[tail] < NO_VRAM_VICTIMS && meta[tail + 1] == 0;
        return {layers, layers - int(fixed)};
    }

    EVICTION_INLINE bool fixed_draft(int layer) const {
        return visits < layers && layer == visits;
    }
};

// Plane zero retains the integer admission score used by startup and legacy
// deployments. The remaining planes follow experts across slot replacements.
struct VramEviction {
    // The opt-in profile lets the first demand compete for a slot. A
    // longer age offset gives repeated visits more weight than recency.
#ifdef FLARE_MOE_FIRST_DEMAND
    static constexpr bool first_demand = true;
    static constexpr float age_offset = 8.0f;
#else
    static constexpr bool first_demand = false;
    static constexpr float age_offset = 1.0f;
#endif

    enum Plane { Frequency, Count, Low, High, Demands, Ready, DemandVictims, PrefetchVictims, Planes };

    int32_t* data;
    int stride;
    int layer;
    int experts;
    int layers;
    uint64_t clock;

    EVICTION_INLINE static void reset(int32_t* data, int stride, int index) {
        data[index] = 0;
        if (stride) {
            for (int p = 1; p < Planes; ++p) data[p * stride + index] = 0;
        }
    }

    EVICTION_INLINE int32_t& at(Plane plane, int expert) const {
        return data[plane * stride + layer * experts + expert];
    }

    // Borrowed K4 slots encode the occupant relative to the lending target row.
    EVICTION_INLINE VramEviction relative_to(int owner_base) const {
        return {data + owner_base, stride, 0, experts, layers, clock};
    }

    EVICTION_INLINE static int32_t bits(float value) {
#ifdef __CUDA_ARCH__
        return __float_as_int(value);
#else
        int32_t result;
        std::memcpy(&result, &value, sizeof(value));
        return result;
#endif
    }

    EVICTION_INLINE uint64_t last_touch(int expert) const {
        return (uint64_t(uint32_t(at(High, expert))) << 32) | uint32_t(at(Low, expert));
    }

    EVICTION_INLINE float age(uint64_t stamp) const {
        return stamp < clock ? float(clock - stamp) / layers : 0.0f;
    }

    EVICTION_INLINE float stored_count(int expert) const {
#ifdef __CUDA_ARCH__
        float count = __int_as_float(at(Count, expert));
#else
        float count;
        std::memcpy(&count, &at(Count, expert), sizeof(count));
#endif
        return count;
    }

    EVICTION_INLINE float faded(int expert) const {
        return stored_count(expert) * exp2f(-age(last_touch(expert)) / 1024.0f);
    }

    // Before deduplication, bound admissions without rescoring the pool for
    // cold misses. Demand compares the actual decayed count after touch().
    EVICTION_INLINE bool may_admit(int expert, bool decayed) const {
        return decayed ? first_demand || stored_count(expert) + 1.0f >= 3.0f : at(Frequency, expert) >= ADMIT_THRESHOLD - 1;
    }

    EVICTION_INLINE void increment(Plane plane, int expert) const {
        int32_t& counter = at(plane, expert);
        counter = int32_t(uint32_t(counter) + 1u);
    }

    EVICTION_INLINE void touch(int expert, bool ready) const {
        if (!stride) return;
        at(Count, expert) = bits(faded(expert) + 1.0f);
        at(Low, expert) = int32_t(clock);
        at(High, expert) = int32_t(clock >> 32);
        increment(Demands, expert);
        if (ready) increment(Ready, expert);
    }

    EVICTION_INLINE bool admit(int expert, bool decayed) const {
        return decayed ? first_demand || faded(expert) >= 3.0f : at(Frequency, expert) >= ADMIT_THRESHOLD;
    }

    EVICTION_INLINE void record_demand(int victim) const {
        if (stride && victim >= 0) increment(DemandVictims, victim);
    }

    EVICTION_INLINE void record_prefetch(int victim) const {
        if (stride && victim >= 0) increment(PrefetchVictims, victim);
    }

    EVICTION_INLINE uint64_t score(int expert, uint64_t last_use) const {
        if (expert < 0) return 0;
        if (last_use <= 1) return 1;
        if (stride) {
            // Nonnegative FP32 bits sort in value order. Reserve 0 for free
            // slots and 1 for prefetched slots with no demand since loading.
            float priority = (faded(expert) + 0.02f) / (age_offset + age(last_use));
            return 2u + uint32_t(bits(priority));
        }
        int freq = at(Frequency, expert);
        if (freq < ADMIT_THRESHOLD) return last_use;
        if (freq > ADMIT_MAX_FREQ) freq = ADMIT_MAX_FREQ;
        return last_use + uint64_t(freq - ADMIT_THRESHOLD) * 2 * layers;
    }
};

// One bit per visit per expert. The oldest bit expires on the next shift.
// The visit clock starts after the startup slot priorities, independently of prefill.
struct DemandWindow {
    uint64_t* state;
    int experts;

    EVICTION_INLINE bool records(int tile_start) const {
        return state != nullptr && tile_start < 0;
    }

    EVICTION_INLINE void observe(int e, bool active, int slot, int base) const {
        uint64_t& last = state[1 + e];
        uint64_t& bits = state[1 + experts + e];
        if (active) last = experts + state[0];
        else if (state[0] == 1 && slot >= 0) last = experts - (slot - base);
        bits = (static_cast<uint32_t>(bits) << 1) | static_cast<uint32_t>(active);
    }

    EVICTION_INLINE int count(int e) const {
        uint32_t mask = static_cast<uint32_t>(state[1 + experts + e]);
#ifdef __CUDA_ARCH__
        return __popc(mask);
#else
        return __builtin_popcount(mask);
#endif
    }

    EVICTION_INLINE uint64_t score(int e) const {
        return state[1 + e] + 4 * count(e);
    }

    // The secondary key selects a victim but must never decide admission.
    EVICTION_INLINE uint64_t victim_key(int owner, bool pinned, bool busy) const {
        if (pinned || busy) return UINT64_MAX;
        // An expired draft loan has no history in this target's window.
        return owner < 0 || owner >= experts ? 0 : ((score(owner) + 1) << 10) | owner;
    }

    EVICTION_INLINE bool improves(int e, uint64_t victim) const {
        return score(e) + 1 > (victim >> 10);
    }
};

EVICTION_INLINE bool use_demand_window(int rows, bool inclusive, int64_t bypass, int active) {
    return rows >= 8 && inclusive && bypass >= active;
}

// Arrivals have the same last visit. Rank by count and then by deduplicated route order.
EVICTION_INLINE int miss_rank(const int8_t* counts, int u, int active) {
    int rank = 0;
    for (int i = 0; i < active; ++i) {
        rank += counts[i] > counts[u] || (counts[i] == counts[u] && i < u);
    }
    return rank;
}

}  // namespace tiered_moe

#undef EVICTION_INLINE
