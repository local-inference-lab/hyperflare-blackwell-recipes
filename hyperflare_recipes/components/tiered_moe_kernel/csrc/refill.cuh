// SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "vram_eviction.cuh"

#ifdef __CUDACC__
#define REFILL_INLINE __device__ __forceinline__
#else
#define REFILL_INLINE inline
#endif

namespace tiered_moe {

struct SlabVictim {
    int slot;
    int owner;
    uint64_t generation;

    REFILL_INLINE bool matches(int observed, uint64_t cookie, uint64_t pin, uint64_t until,
                               int ticket, bool unpack) const {
        return slot >= 0 && owner == observed && generation == cookie && pin <= until && ticket < 0 && !unpack;
    }
};

// The interval indexes the size-class directory, which excludes slots lent
// to the draft model. Its owners can change between prediction and demand.
struct SavedVictims {
    static constexpr int count = 4;
    int first, end;
    SlabVictim choices[count];

    REFILL_INLINE static uint32_t priority(const VramEviction& history, int owner, uint64_t used,
                                         float probability) {
        return probability >= 0.30f ? UINT32_MAX : uint32_t(history.score(owner, used));
    }
};
static_assert(sizeof(SavedVictims) == 9 * sizeof(int64_t));

struct PassingCopy {
    uint64_t cookie;
    uint64_t pin;
    uint64_t cursor;
    int32_t slot;
    int16_t rate;
    bool retain;

    REFILL_INLINE bool in_ring(int base, int capacity, uint64_t next, uint64_t generation) const {
        return cookie && capacity > 0 && (cookie >> 40) == (generation >> 40)
            && cookie <= generation && next > cursor
            && (retain || next - cursor <= uint64_t(capacity))
            && slot == base + int(cursor % capacity);
    }

    REFILL_INLINE bool ready(int index, int format, int owner, int ticket, int unpack,
                             uint64_t observed, uint64_t pinned, uint64_t used, uint64_t now) const {
        return index == owner && rate == format && ticket == -1 && !unpack
            && observed == cookie && pin < now && pinned == pin && used == pin;
    }

    // A cursor can skip a pinned slot. Retained copies survive that wrap,
    // but not writes by prefill or draft staging outside the ring.
    REFILL_INLINE bool reusable(int index, int format, const int64_t* meta, uint64_t now,
                               const uint64_t* generation, const int32_t* owners, const int32_t* tickets,
                               const uint8_t* unpack, const uint64_t* cookies, const uint64_t* pins,
                               const uint64_t* used) const {
        return in_ring(meta[5], meta[6], meta[8], meta[9]) && generation[slot] == cookie
            && ready(index, format, owners[slot], tickets[slot], unpack[slot], cookies[slot],
                     pins[slot], used[slot], now);
    }
};

struct RefillCandidate {
    uint64_t stamp;
    int32_t index;
    float count;

    REFILL_INLINE float score(const VramEviction& history) const {
        float age = history.age(stamp);
        return (count * exp2f(-age / 1024.0f) + 0.02f) / (age + VramEviction::age_offset);
    }

    REFILL_INLINE uint64_t rank(const VramEviction& history, int distance,
                                int resident, int inflight, bool passing, bool saved = false) const {
        if (resident >= 0 || inflight >= 0 || (passing && !saved) || stamp > history.clock
            || history.clock - stamp >= uint64_t(history.layers)
            || history.last_touch(index) != stamp || !(count > 0.0f)) return UINT64_MAX;
        // Saved victims use lane order, then recency within each lane's four entries.
        if (saved) distance = 4 * (distance % 256) + distance / 256;
        return (uint64_t(~uint32_t(VramEviction::bits(count))) << 32) | uint32_t(distance);
    }

    REFILL_INLINE uint64_t worth(const VramEviction& history) const {
        return 2u + uint32_t(VramEviction::bits((count + 0.02f) / (VramEviction::age_offset + history.age(stamp))));
    }
};

struct RefillRing {
    static constexpr int capacity = 1024;
    static constexpr int max_loads = 8;
    uint64_t first;
    uint64_t end;
    RefillCandidate pending[capacity];

    REFILL_INLINE PassingCopy* copies() {
        return reinterpret_cast<PassingCopy*>(this + 1);
    }

    // Shared slabs own their passing descriptors. Their queue tail holds
    // expert indices plus one, so zeroed storage denotes unused entries.
    REFILL_INLINE int32_t* outstanding() {
        return reinterpret_cast<int32_t*>(this + 1);
    }

    static constexpr uint64_t storage_bytes(bool shared, int64_t experts) {
        return sizeof(RefillRing) + (shared ? max_loads * sizeof(int32_t) : experts * sizeof(PassingCopy));
    }

    REFILL_INLINE void advance(int count) {
        end += count;
        if (end - first > capacity) first = end - capacity;
    }

    REFILL_INLINE void record(RefillCandidate candidate) {
        pending[end % capacity] = candidate;
        advance(1);
    }

    REFILL_INLINE bool pop(RefillCandidate& candidate) {
        if (end == first) return false;
        candidate = pending[first++ % capacity];
        return true;
    }

    REFILL_INLINE static int64_t window_bytes(int rows, int window_us) {
        int64_t bytes = int64_t(window_us) * 54100;
        return rows > 8 ? bytes * 4 / 7 : bytes;
    }

    // A transfer takes 36.3 microseconds per decimal MB. Discount the first
    // 5 MB already in flight, retaining a 1 MB floor for a nonempty queue.
    REFILL_INLINE static int64_t available_bytes(int rows, int window_us, int64_t outstanding_bytes) {
        int64_t capacity = int64_t(window_us) * 10000000;
        capacity = rows > 8 ? capacity * 4 / (7 * 363) : capacity / 363;
        if (!outstanding_bytes) return capacity;
        int64_t debt = outstanding_bytes > 6000000 ? outstanding_bytes - 5000000 : 1000000;
        return capacity > debt ? capacity - debt : 0;
    }

    REFILL_INLINE static int budget(int rows, int window_us, int64_t max_bytes, uint64_t backlog) {
        int cap = rows >= 8 ? 4 : max_loads;
        int64_t bytes = window_bytes(rows, window_us);
        if (max_bytes <= 0 || backlog >= uint64_t(cap)) return 0;
        int limit = bytes / max_bytes < cap ? int(bytes / max_bytes) : cap;
        return limit > int(backlog) ? limit - int(backlog) : 0;
    }
};

static_assert(sizeof(RefillRing) == (2 + 2 * 1024) * sizeof(int64_t));
static_assert(sizeof(PassingCopy) == 4 * sizeof(int64_t));

// One block visits the ring newest first. A tie goes to the lowest
// thread index, then the most recent of that thread's four entries.
struct RefillLane {
    static constexpr int threads = 256;
    static constexpr int entries = RefillRing::capacity / threads;
    uint32_t keys[entries];

    REFILL_INLINE void offer(int i, uint64_t rank) {
        // Eligible counts have positive FP32 bits. The invalid rank maps to zero.
        keys[i] = ~uint32_t(rank >> 32);
    }

    struct Pick {
        uint32_t key;
        int distance;
    };

    REFILL_INLINE Pick best(int tid) const {
        Pick pick{keys[0], tid};
        for (int i = 1; i < entries; ++i)
            if (keys[i] > pick.key) pick = {keys[i], tid + threads * i};
        return pick;
    }

    REFILL_INLINE void remove(int tid, int distance) {
        for (int i = 0; i < entries; ++i)
            if (tid + threads * i == distance) keys[i] = 0;
    }
};
static_assert(RefillLane::entries * RefillLane::threads == RefillRing::capacity);

}  // namespace tiered_moe

#undef REFILL_INLINE
