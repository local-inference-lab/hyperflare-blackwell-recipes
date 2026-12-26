// SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>
#include <cstdint>

namespace tiered_moe {

// A capture pool retains every segment until all its graphs are destroyed.
// PyTorch handles suballocation and reuse within these disjoint segments.
struct CaptureWindow {
    uintptr_t base = 0;
    size_t size = 0;
    size_t used = 0;
    int device = -1;
    bool failed = false;

    void* take(size_t bytes, int rank_device) {
        if (!base || device != rank_device || !bytes || bytes % 512 || used > size || bytes > size - used) {
            failed = true;
            return nullptr;
        }
        auto* segment = reinterpret_cast<void*>(base + used);
        used += bytes;
        return segment;
    }
};

#ifdef __CUDACC__
#define PREFILL_INLINE __host__ __device__ __forceinline__
#else
#define PREFILL_INLINE inline
#endif

// The target slots form a contiguous prefix. The first bypass offset is
// checked before invalidation, including when the device pool was resized.
struct PrefillRange {
    int64_t end;
    int64_t experts;

    PREFILL_INLINE bool valid(const int64_t* meta, const int64_t* offsets) const {
        const int64_t bypass = meta[5];
        return end > 0 && experts > 0 && meta[0] == experts / 384 && meta[1] == 384
            && meta[3] <= experts && meta[4] == experts && bypass > 0 && bypass < meta[3]
            && meta[6] == meta[3] - bypass && !meta[12] && offsets[bypass] >= end;
    }

    PREFILL_INLINE bool overlaps(int slot, int64_t bypass, const int64_t* offsets) const {
        return slot >= 0 && slot < bypass && offsets[slot] < end;
    }

    // Retire both directions of each binding independently. A predictor or
    // idle refill may own a ticket before it becomes a resident. Keeping its
    // completion cookie lets normal demand retire the matching host ticket.
    PREFILL_INLINE void forget(
        int index, int64_t bypass, const int64_t* offsets,
        int32_t* resident, int32_t* transfer, int32_t* passing, uint8_t* commands,
        int32_t* owner, int32_t* global_owner, uint64_t* generation,
        uint64_t* used, uint64_t* pin, int32_t* ticket, uint64_t* cookie,
        uint8_t* count, uint8_t* unpack
    ) const {
        if (overlaps(resident[index], bypass, offsets)) resident[index] = -1;
        if (overlaps(transfer[index], bypass, offsets)) {
            transfer[index] = -1;
            passing[index] = 0;
            commands[index] = 0;
        }
        if (overlaps(index, bypass, offsets)) {
            owner[index] = global_owner[index] = ticket[index] = -1;
            generation[index] = used[index] = pin[index] = cookie[index] = 0;
            count[index] = unpack[index] = 0;
        }
    }
};

// Place the lowest ranked startup resident of each layer in turn below `end`,
// then every other target slot. A prefill graph discards all slots in that
// prefix, so no layer may lose its whole share. Slot IDs keep their layer and
// size, and residents of one size fill their span in rank order. `spans` has
// four words per layer and size, starting with the first slot and the count.
PREFILL_INLINE uint64_t spread_prefix(
    int64_t end, int layers, int experts, int rates, const int32_t* order, const int32_t* rate,
    const int32_t* placement, const int64_t* bytes, const int64_t* spans, int64_t* offsets
) {
    for (int l = 0; l < layers; ++l) {
        for (int r = 0; r < rates; ++r) {
            const int64_t* span = spans + 4 * (l * rates + r);
            for (int64_t k = 0; k < span[1]; ++k) offsets[span[0] + k] = -1;
        }
    }
    int64_t cursor = 0;
    for (bool placed = true; placed && cursor < end;) {
        placed = false;
        for (int l = 0; l < layers && cursor < end; ++l) {
            int64_t seen[8] = {};
            for (int i = experts - 1; i >= 0; --i) {
                const int index = l * experts + order[l * experts + i];
                if (!(placement[index] & 2)) continue;
                const int r = rate[index];
                const int64_t* span = spans + 4 * (l * rates + r);
                const int64_t slot = span[0] + span[1] - ++seen[r];
                if (offsets[slot] >= 0) continue;
                offsets[slot] = cursor;
                cursor += bytes[r];
                placed = true;
                break;
            }
        }
    }
    for (int l = 0; l < layers; ++l) {
        for (int r = 0; r < rates; ++r) {
            const int64_t* span = spans + 4 * (l * rates + r);
            for (int64_t k = 0; k < span[1]; ++k) {
                int64_t& offset = offsets[span[0] + k];
                if (offset >= 0) continue;
                offset = cursor;
                cursor += bytes[r];
            }
        }
    }
    return cursor;
}

// The tail of a loan-backed pool is mapped a page at a time. Keep the
// frequently overwritten staging ring together near the base, after all
// slots touching prefill scratch. Slot IDs and resident capacity stay fixed.
PREFILL_INLINE int64_t insert_staging_ring(int64_t end, int64_t slots, int64_t used,
                                           int64_t bytes, int64_t* offsets) {
    int64_t start = used;
    for (int64_t i = 0; i < slots; ++i) {
        if (offsets[i] < end) continue;
        if (offsets[i] < start) start = offsets[i];
        offsets[i] += bytes;
    }
    return start;
}

#undef PREFILL_INLINE
}  // namespace tiered_moe
