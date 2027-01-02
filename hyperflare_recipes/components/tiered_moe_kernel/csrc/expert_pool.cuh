// SPDX-License-Identifier: Apache-2.0
#pragma once

// Single-extent Trellis experts with a complete host copy can trade device
// slots across layers without a writeback. The directory has one producer.
// All offers and reservations are temporary until the matching copy retires.
#include <cstdint>
#include <cmath>
#include <limits>

namespace tiered_moe::expert_pool {

#if defined(__CUDACC__)
#define POOL_INLINE __host__ __device__ __forceinline__
#else
#define POOL_INLINE inline
#endif

// In this mode no ages are needed for device replacement. Use that array
// for an immutable directory, in place of an extra captured allocation.
// Word zero tags the representation. The next words hold [begin,end) per
// rate, then one physical slot per persistent entry in rate-major order.
// The bypass part of the array pays for the header.
constexpr uint64_t pooled = UINT64_MAX;
constexpr int sample_count = 64;
constexpr int max_decode_rows = 64;
constexpr int count_scale = 256;
constexpr int32_t unseen = INT32_MIN;
constexpr int32_t seed = -32 * count_scale;

POOL_INLINE bool active(const int64_t* meta, const uint64_t* directory) {
    return meta[5] > 0 && meta[6] > 0 && meta[12] == 0 &&
           directory && directory[0] == pooled;
}

POOL_INLINE uint64_t span(int first, int end) {
    return (uint64_t(uint32_t(first)) << 32) | uint32_t(end);
}

POOL_INLINE int span_first(uint64_t bounds) { return int(bounds >> 32); }
POOL_INLINE int span_size(uint64_t bounds) { return int(uint32_t(bounds)) - span_first(bounds); }

// A key is 32*log2(sum of age-weighted requests) plus the current round.
// Keep timestamps relative to an epoch, independent of the monotonic
// directory clock used for pins and completion fences. One shift per
// million rounds bounds both the key and the signed difference forever.
constexpr uint32_t epoch_rounds = 1u << 20;
constexpr int32_t epoch_units = int32_t(epoch_rounds) * count_scale;
constexpr int32_t expired = -513 * count_scale;

POOL_INLINE bool epoch_start(uint64_t step, uint64_t layers) {
    const uint64_t offset = step - 1;
    return (offset & (epoch_rounds - 1)) == 0 && offset != 0 &&
           (offset / epoch_rounds) % layers == 0;
}

POOL_INLINE uint32_t round_at(uint64_t step, const int64_t* meta) {
    return uint32_t((step - 1) / uint64_t(meta[0])) & (epoch_rounds - 1);
}

POOL_INLINE int32_t shift_key(int32_t key) {
    if (key == unseen) return unseen;
    return key < epoch_units + expired ? expired : key - epoch_units;
}

POOL_INLINE int32_t relative(int32_t key, uint32_t round) {
    if (key == unseen) return unseen;
    return key - int32_t(round & (epoch_rounds - 1)) * count_scale;
}

POOL_INLINE int32_t touch(int32_t key, uint32_t round) {
    const int32_t base = int32_t(round & (epoch_rounds - 1)) * count_scale;
    const int32_t diff = relative(key, round);
    if (diff < -512 * count_scale) return base;
    const float rounds = float(diff) / (32 * count_scale);
    const float increment = log2f(1.0f + exp2f(rounds));
    return base + int32_t(increment * (32 * count_scale) + 0.5f);
}

POOL_INLINE int index(int count, uint32_t step, int lane) {
    const uint32_t n = uint32_t(count);
    const uint32_t k = n < sample_count ? n : sample_count;
    const uint32_t first = ((step * 2654435769u) >> 1) % n;
    const uint32_t offset = first + uint32_t(lane) * n / k;
    return int(offset >= n ? offset - n : offset);
}

POOL_INLINE int32_t pack(int expert, int slot, int stride) {
    return expert + (slot + 1) * stride;
}

POOL_INLINE int reserved(int value, int stride) { return value / stride - 1; }

POOL_INLINE bool matches(int slot, int64_t expected, int64_t slots, int host, int64_t hosts,
                         int mapped, int ticket, uint32_t tickets, uint64_t cookie,
                         int device_ticket, uint64_t device_cookie,
                         int host_ticket, uint64_t host_cookie) {
    return slot >= 0 && slot == expected && slot < slots && host >= 0 && host < hosts &&
           mapped == host && ticket >= 0 && uint32_t(ticket) < tickets && cookie &&
           device_ticket == ticket && host_ticket == ticket &&
           device_cookie == cookie && host_cookie == cookie;
}

#undef POOL_INLINE

#if defined(__CUDACC__)
// Called by the single initialization thread after it has waited for all
// preloads. Every rate has the same stride across layers. The existing
// allocation and the host table remain unchanged.
__device__ __forceinline__ void initialize(
    int64_t* meta, int rates, int active_max, int atoms,
    const int32_t* slots, const int32_t* hosts, int32_t* owners,
    const int32_t* host_owners, int32_t* scores, uint64_t* directory
) {
    const int layers = int(meta[0]), experts = int(meta[1]);
    const int64_t persistent = meta[5];
    if (atoms || meta[12] || meta[4] != meta[0] * experts ||
        meta[6] < rates + 1 || meta[6] < active_max || !persistent ||
        persistent > (INT32_MAX - experts) / SMEM_CAP || meta[4] > INT32_MAX) return;
    for (int i = 0; i < meta[4]; ++i) {
        const int host = hosts[i];
        const int slot = slots[i];
        if (host < 0 || host >= meta[4] || host_owners[host] != i % experts ||
            (slot >= 0 && (slot >= persistent || owners[slot] != i % experts))) return;
    }
    int cursor = 1 + rates;
    for (int r = 0; r < rates; ++r) {
        const int first = cursor;
        for (int l = 0; l < layers; ++l) {
            const int from = int(m_r_vram_base(meta, layers, rates, l, r));
            const int count = int(m_r_vram_cap(meta, layers, rates, l, r));
            for (int s = from; s < from + count; ++s) {
                const int e = owners[s];
                if (e < 0 || e >= experts || slots[l * experts + e] != s) __trap();
                directory[cursor++] = s;
                owners[s] = l * experts + e;
            }
        }
        directory[1 + r] = span(first, cursor);
    }
    if (cursor != 1 + rates + persistent) __trap();
    for (int i = 0; i < meta[4]; ++i) scores[i] = slots[i] < 0 ? unseen : seed;
    directory[0] = pooled;
}

// Called by every thread of the sole directory producer, including on
// empty demand and on prompt steps that leave the resident set alone.
__device__ __forceinline__ void begin_step(uint64_t step, const int64_t* meta, int32_t* scores) {
    if (!epoch_start(step, uint64_t(meta[0]))) return;
    for (int i = int(threadIdx.x); i < meta[4]; i += int(blockDim.x)) {
        scores[i] = shift_key(scores[i]);
    }
    __syncthreads();
}

// One warp considers two evenly spaced cohorts of candidates. All hits
// are pinned before this warp starts. Reserve one miss at a time so that
// a second miss cannot take the same slot even when it has a higher score.
__device__ __forceinline__ void reserve(
    int32_t* cold, int misses, int first, const int64_t* meta, uint64_t step,
    const uint64_t* directory, int32_t* owners, int32_t* slots,
    uint64_t* pin, const int32_t* tickets, const int32_t* scores,
    const int32_t* rates, const int64_t* sizes, const int64_t* offsets
) {
    if (threadIdx.x >= 32) return;
    const int lane = int(threadIdx.x);
    const uint32_t round = round_at(step, meta);
    for (int m = 0; m < misses; ++m) {
        const int e = cold[m], id = first + e;
        const int rate = rates[id];
        const auto bounds = directory[1 + rate];
        const int count = span_size(bounds);
        int best = relative(scores[id], round);
        int winner = -1, order = sample_count;
        for (int j = lane; j < sample_count && j < count; j += 32) {
            const int offset = index(count, uint32_t(step), j);
            const int s = int(directory[span_first(bounds) + offset]);
            if (s < 0 || s >= meta[5]) __trap();
            if (pin[s] == step) continue;
            const int old = owners[s];
            if (old < 0 || old >= meta[4] || slots[old] != s || tickets[s] >= 0 ||
                rates[old] != rate || offsets[s + 1] - offsets[s] != sizes[rate]) __trap();
            const int key = relative(scores[old], round);
            if (key < best) { best = key; winner = s; order = j; }
        }
        for (int d = 16; d > 0; d >>= 1) {
            const int score = __shfl_down_sync(0xffffffffu, best, d);
            const int candidate = __shfl_down_sync(0xffffffffu, winner, d);
            const int rank = __shfl_down_sync(0xffffffffu, order, d);
            if (score < best || (score == best && rank < order)) {
                best = score; winner = candidate; order = rank;
            }
        }
        if (lane == 0 && winner >= 0) {
            pin[winner] = step;
            slots[owners[winner]] = -1;
            owners[winner] = -1;
            cold[m] = pack(e, winner, SMEM_CAP);
        }
        __syncwarp();
    }
}
#endif
}  // namespace tiered_moe::expert_pool
