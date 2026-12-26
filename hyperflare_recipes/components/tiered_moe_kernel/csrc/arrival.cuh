// SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstdint>

namespace tiered_moe {

// One immutable descriptor per global expert ID. The completion partition
// wraps independently for demand and background commands.
namespace arrivals {
constexpr int experts = 384;
constexpr int stride = 8;
enum Field { state, completions, cookie, first, count, begin, end, worker };
enum State { invalid = -1, ready = 1, device = 2, host = 3, split_device = 4 };

#ifdef __CUDACC__
#define ARRIVAL_INLINE __device__ __forceinline__
#else
#define ARRIVAL_INLINE inline
#endif

template <bool Split = false, class Read>
ARRIVAL_INLINE int poll(const int64_t* row, bool check_worker, Read read, bool gate = false) {
    const auto kind = row[state];
    if (kind == ready) return 1;
    if (kind != device && kind != host && (!Split || kind != split_device)) return -1;
    const auto lo = row[begin], hi = row[end], n = row[count];
    auto slot = row[first];
    if (lo < 0 || hi > UINT32_MAX || slot < lo || slot >= hi || n <= 0 || n > hi - lo ||
        n > UINT8_MAX || row[cookie] <= 0 || !row[completions] || !row[worker]) return -1;
    const auto* words = reinterpret_cast<const uint64_t*>(row[completions]);
    bool pending = false;
    if (Split && kind == split_device && n != 2) return -1;
    const int required = Split && gate && kind == split_device ? 1 : n;
    for (int k = 0; k < required; ++k) {
        const uint64_t value = read.completion(words + slot, kind == device || (Split && kind == split_device));
        if (value >> 63) return -1;
        // Slot reuse waits for the previous command before publishing a higher cookie.
        pending |= value < static_cast<uint64_t>(row[cookie]);
        if (++slot == hi) slot = lo;
    }
    if (!pending) return 1;
    if (check_worker && read.worker_state(reinterpret_cast<const uint32_t*>(row[worker])) != 1u) return -1;
    return 0;
}

#ifdef __CUDACC__
struct Acquire {
    ARRIVAL_INLINE uint64_t completion(const uint64_t* p, bool dev) const {
        uint64_t value;
        if (dev) asm volatile("ld.acquire.gpu.global.u64 %0, [%1];" : "=l"(value) : "l"(p) : "memory");
        else asm volatile("ld.acquire.sys.global.u64 %0, [%1];" : "=l"(value) : "l"(p) : "memory");
        return value;
    }
    ARRIVAL_INLINE uint32_t worker_state(const uint32_t* p) const {
        uint32_t value;
        asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(value) : "l"(p) : "memory");
        return value;
    }
};
#endif
#undef ARRIVAL_INLINE
}  // namespace arrivals

#ifdef __CUDACC__
// A polling lane must check the worker periodically. Synchronize all consumers
// with the acquiring lane before any weight load. Never read after a negative result.
template <bool Split = false>
__device__ __forceinline__ int arrival(
    const int64_t* table, int expert, bool check_worker = true, bool gate = false
) {
    if (!table || static_cast<unsigned>(expert) >= arrivals::experts) return -1;
    return arrivals::poll<Split>(table + expert * arrivals::stride, check_worker, arrivals::Acquire{}, gate);
}
#endif

}  // namespace tiered_moe
