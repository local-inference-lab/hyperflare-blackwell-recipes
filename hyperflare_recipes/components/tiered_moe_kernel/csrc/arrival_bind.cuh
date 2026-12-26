// SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "arrival.cuh"

namespace tiered_moe::arrivals {
#ifdef __CUDACC__
#define BIND_INLINE __host__ __device__ __forceinline__
#else
#define BIND_INLINE inline
#endif

BIND_INLINE bool canonical(
    bool resident, int vs, int rs, const uint8_t* unpack, const uint8_t* format, int nv, int nr
) {
    if (vs >= 0 && (vs >= nv || unpack[vs])) return false;
    return resident ? vs >= 0 : (rs >= 0 && rs < nr && format[rs] == 1);
}

BIND_INLINE void bind(
    int64_t* row, int64_t* w13, int64_t* w2, int64_t offset, int64_t size, int64_t pool,
    bool raw, int base, int64_t expected, int commands, uint32_t capacity,
    const uint64_t* words, const uint32_t* running, bool dev
) {
    if (raw || offset < 0 || offset % 4 || size <= 0 || size % 12 || pool < size || offset > pool - size) return;
    if (base == -1) {
        row[state] = ready;
    } else {
        if (capacity < 2 || base < 0 || static_cast<uint32_t>(base) >= capacity ||
            expected <= 0 || !words || !running) return;
        const uint32_t half = capacity / 2;
        const bool background = static_cast<uint32_t>(base) >= half;
        const uint32_t lo = background ? half : 0;
        const uint32_t hi = background ? capacity : half;
        // A zero command count is the single-command representation in wait_cookie_group.
        const int n = commands ? commands : 1;
        if (n < 1 || n > UINT8_MAX || static_cast<uint32_t>(n) > hi - lo) return;
        row[state] = dev ? device : host;
        row[completions] = reinterpret_cast<int64_t>(words);
        row[cookie] = expected;
        row[first] = base;
        row[count] = n;
        row[begin] = lo;
        row[end] = hi;
        row[worker] = reinterpret_cast<int64_t>(running);
    }
    const int64_t start = offset / 4, projection = size / 12;
    w13[0] = start;
    w13[1] = start + projection;
    *w2 = start + 2 * projection;
}

#undef BIND_INLINE
}  // namespace tiered_moe::arrivals
