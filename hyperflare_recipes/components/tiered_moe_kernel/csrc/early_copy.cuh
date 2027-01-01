// SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "abi_ring.cuh"
#include "expert_pool.cuh"

namespace tiered_moe::early {

// Each of the last two bypass slots holds at most one prediction. Demand
// reads the prediction in place. Only the stream join releases the slot
// and publishes a resident copy, if replacement gave it a destination.
enum Phase : int64_t { empty, submitted, consumed };

struct Record {
    int64_t phase, step, cookie, index, slot, host, ticket, reserved, bytes;
    int64_t reservation, source, destination;
    int64_t unused[4];
};
static_assert(sizeof(Record) == 16 * sizeof(int64_t));

inline Record* records(const torch::Tensor& state, const torch::Tensor& meta, int layer, int experts) {
    TORCH_CHECK(state.is_cuda() && state.device() == meta.device() && state.is_contiguous() &&
                state.scalar_type() == torch::kInt64 && state.dim() == 2 &&
                state.size(0) == 2 && state.size(1) == 16,
                "early_state must be a contiguous CUDA int64 tensor of shape [2, 16] on the directory device");
    TORCH_CHECK(meta.is_contiguous() && meta.numel() >= 16 && layer >= 0 &&
                experts > 0 && experts <= SMEM_CAP, "invalid early copy directory or layer");
    return reinterpret_cast<Record*>(state.data_ptr<int64_t>());
}

__device__ __forceinline__ void check_layout(const int64_t* meta, int layer, int experts) {
    if (layer < 0 || layer >= meta[0] || experts != meta[1] || meta[4] > INT32_MAX ||
        meta[4] != meta[0] * experts || meta[5] <= 0 || meta[6] < 2 ||
        meta[3] > INT32_MAX || meta[3] != meta[5] + meta[6]) __trap();
}

__device__ __forceinline__ int staging(const int64_t* meta, int layer) {
    return int(meta[3]) - 2 + (layer & 1);
}

__device__ __forceinline__ bool fits(int64_t offset, int64_t bytes, uint64_t size) {
    return offset >= 0 && bytes > 0 && ((offset | bytes) & 15) == 0 &&
           uint64_t(offset) <= size && uint64_t(bytes) <= size - uint64_t(offset);
}

// A reservation must survive the handoff to the copy stream unchanged.
// Zero denotes an unclaimed record, one a claim without admission.
__device__ __forceinline__ void check_claim(
    const Record& rec, const int64_t* meta, int layer, int experts
) {
    if (rec.phase != consumed || rec.step != meta[7] - 1 ||
        rec.index < 0 || rec.index >= meta[4] || rec.index / experts != layer ||
        rec.slot != staging(meta, layer) || rec.reserved < -1 || rec.reserved >= meta[5] ||
        rec.reservation != rec.reserved + 2) __trap();
}

struct Directory {
    const int64_t* meta;
    int32_t *slots, *hosts, *owners, *host_owners;
    int32_t *tickets, *host_tickets;
    uint64_t *cookies, *host_cookies;
    uint8_t *counts, *host_counts;
    const uint64_t* expected;

    __device__ __forceinline__ void check(const Record& rec, int parity, int experts, uint32_t count) const {
        const int64_t s = rec.slot, h = rec.host, i = rec.index;
        if (i < 0 || i >= meta[4] || ((i / experts) & 1) != parity ||
            s != staging(meta, parity) || h < 0 || h >= meta[4] ||
            rec.step <= 0 || rec.step > meta[7] || rec.cookie <= 0 || rec.cookie > meta[9] ||
            rec.ticket < count / 2 || rec.ticket >= count || !expected ||
            expected[rec.ticket] < uint64_t(rec.cookie) || expected[rec.ticket] > uint64_t(meta[9]) ||
            slots[i] >= 0 || owners[s] != -1 || host_owners[h] != i % experts ||
            (counts && counts[s] != 1) || (host_counts && host_counts[h] != 1) ||
            !expert_pool::matches(s, staging(meta, parity), meta[3], h, meta[4], hosts[i],
                                  rec.ticket, count, rec.cookie, tickets[s], cookies[s],
                                  host_tickets[h], host_cookies[h])) __trap();
    }

    __device__ __forceinline__ void release(Record& rec) const {
        tickets[rec.slot] = host_tickets[rec.host] = -1;
        cookies[rec.slot] = host_cookies[rec.host] = 0;
        if (counts) counts[rec.slot] = 0;
        if (host_counts) host_counts[rec.host] = 0;
        rec = {};
    }

    // A miss on an earlier layer can still be in flight. Neither the
    // predictor nor ordinary retirement waits for it before the final join.
    __device__ __forceinline__ bool discard(
        Record& rec, ControlHeader* hdr, uint64_t* comp, bool is_dev, bool drain
    ) const {
        if (rec.phase != submitted || rec.reserved != -1 || rec.reservation) __trap();
        const uint64_t value = ld_comp_u64(comp + rec.ticket, is_dev);
        if (comp_is_error(value)) __trap();
        if (value < uint64_t(rec.cookie)) {
            if (!drain) return false;
            if (!wait_cookie(hdr, comp, rec.ticket, rec.cookie, is_dev)) __trap();
        }
        release(rec);
        return true;
    }
};

}  // namespace tiered_moe::early
