// SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "refill.cuh"

namespace tiered_moe {

// Only slot IDs move between owners. The physical size class, offset and draft
// eligibility of a slot are fixed by startup until the directory is rebuilt.
struct RateSlabs {
    int32_t* begin;
    int32_t* slot_id;
    int32_t* owner_base;
    uint64_t* generation;
    PassingCopy* copies;
    uint64_t* keys;
    SlabVictim* selected;
    SavedVictims* saved;
    int32_t* forecasts = nullptr;
    int forecast_count = 1;

    static constexpr int batch = 8;

    static constexpr int max_rates = 8;
    static constexpr int header = (max_rates + 2) / 2;
    static constexpr int draft_slots = 128;

    static RateSlabs bind(const c10::optional<torch::Tensor>& storage, const torch::Tensor& directory) {
        if (!storage) return {};
        const auto n = directory.numel();
        const auto base = header + 2 * batch * max_rates + 7 * n;
        const int layers = n / 384;
        const auto groups = base + layers * max_rates * 9;
        const bool per_layer = n % 384 == 0 && storage->numel() == groups + (layers + 1) / 2;
        const bool extended = per_layer || (n % 384 == 0 && storage->numel() == groups);
        TORCH_CHECK(storage->is_cuda() && storage->device() == directory.device() && storage->is_contiguous()
                    && (storage->numel() == base || extended), "invalid cross-layer slab directory");
        auto* words = storage->data_ptr<int64_t>();
        auto* slots = reinterpret_cast<int32_t*>(words + header);
        return {reinterpret_cast<int32_t*>(words), slots, slots + n,
                reinterpret_cast<uint64_t*>(words + header + n), reinterpret_cast<PassingCopy*>(words + header + 2 * n),
                reinterpret_cast<uint64_t*>(words + header + 6 * n), reinterpret_cast<SlabVictim*>(words + header + 7 * n),
                extended ? reinterpret_cast<SavedVictims*>(words + base) : nullptr,
                per_layer ? reinterpret_cast<int32_t*>(words + groups) : nullptr, per_layer ? layers : 1};
    }

    // A forecast owns its ticket until demand claims it or observes completion.
    // Directories without the per-layer array share one ticket in the header.
    __device__ int32_t& pending(int layer = 0) const {
        return forecasts ? forecasts[layer] : begin[max_rates + 1];
    }

    // Score one layer with the full block. A warp then retains the four best
    // candidates in its class, keeping lane order as the final tie breaker.
    __device__ void remember(int layer, int rates, VramEviction history, const float* probability,
                             const uint64_t* used, const uint64_t* pin, const int32_t* ticket,
                             const uint8_t* unpack) const {
        constexpr int experts = 384;
        if (!saved || history.experts != experts || layer < 0 || layer >= history.layers) return;
        __shared__ uint32_t priorities[experts];
        const int tid = threadIdx.x;
        const int rate = tid / 32;
        const auto* groups = saved + layer * max_rates;
        int begin_rank = 0;
        int count = 0;
        for (int r = 0; r < rates; ++r) {
            const int start = groups[r].first;
            const int length = groups[r].end - start;
            if (rate == r) begin_rank = count;
            // Directory initialization caps the combined class lengths at E.
            for (int j = tid; j < length; j += 256) {
                const int s = slot_id[start + j];
                uint32_t score = UINT32_MAX;
                if (pin[s] <= history.clock && ticket[s] < 0 && !unpack[s]) {
                    const int owner = owner_base[s];
                    const unsigned e = unsigned(owner - layer * experts);
                    const float p = e < experts ? probability[e] : 0.0f;
                    score = SavedVictims::priority(history, owner, used[s], p);
                }
                priorities[count + j] = score;
            }
            count += length;
        }
        __syncthreads();
        if (rate >= rates) return;
        auto& group = saved[layer * max_rates + rate];
        const int lane = tid % 32;
        const int first = group.first + lane;
        uint32_t scores[12];
        #pragma unroll
        for (int j = 0; j < 12; ++j) {
            const int offset = lane + 32 * j;
            scores[j] = first + 32 * j < group.end ? priorities[begin_rank + offset] : UINT32_MAX;
        }
        #pragma unroll
        for (int k = 0; k < SavedVictims::count; ++k) {
            uint32_t best = UINT32_MAX;
            int offset = -1;
            #pragma unroll
            for (int j = 0; j < 12; ++j) {
                if (scores[j] < best) {
                    best = scores[j];
                    offset = j;
                }
            }
            const uint32_t value = __reduce_min_sync(0xffffffffu, best);
            const int winner = __ffs(__ballot_sync(0xffffffffu, value == best)) - 1;
            if (lane == winner) {
                SlabVictim choice{-1, -1, 0};
                if (offset >= 0) {
                    int s = slot_id[first + 32 * offset];
                    choice = {s, owner_base[s], generation[s]};
                }
                group.choices[k] = choice;
                #pragma unroll
                for (int j = 0; j < 12; ++j) if (j == offset) scores[j] = UINT32_MAX;
            }
        }
    }

    // Match the nth admission of a class to its nth usable victim. The
    // directory is read-only until the entire block has validated its plan.
    // Every lane participates, including lanes beyond the end of the list.
    __device__ __forceinline__ int plan_demand(int layer, int rates, int rate, bool admit, bool active,
                                              const uint64_t* pins, uint64_t clock, const int32_t* tickets,
                                              const uint8_t* unpack, int& bypass_rank, int& bypass_count) const {
        constexpr unsigned full = 0xffffffffu;
        constexpr int warps = 8;
        const int tid = threadIdx.x;
        const int warp = tid / 32;
        const int lane = tid % 32;
        const unsigned earlier = (1u << lane) - 1;
        __shared__ unsigned requests[max_rates][warps], passing[warps];
        for (int r = 0; r < rates; ++r) {
            const unsigned mask = __ballot_sync(full, admit && r == rate);
            if (!lane) requests[r][warp] = mask;
        }
        __syncthreads();
        int destination = -1;
        if (admit) {
            int ordinal = __popc(requests[rate][warp] & earlier);
            for (int w = 0; w < warp; ++w) ordinal += __popc(requests[rate][w]);
            const auto& group = saved[layer * max_rates + rate];
            #pragma unroll
            for (int k = 0; k < SavedVictims::count; ++k) {
                const auto choice = group.choices[k];
                const int s = choice.slot;
                if (s >= 0 && choice.matches(owner_base[s], generation[s], pins[s], clock - 1,
                                              tickets[s], unpack[s]) && ordinal-- == 0) {
                    destination = s;
                }
            }
        }
        // Only temporary destinations advance the circular staging cursor.
        const unsigned mask = __ballot_sync(full, active && destination < 0);
        if (!lane) passing[warp] = mask;
        __syncthreads();
        bypass_rank = __popc(mask & earlier);
        bypass_count = 0;
        #pragma unroll
        for (int w = 0; w < warps; ++w) {
            const int n = __popc(passing[w]);
            if (w < warp) bypass_rank += n;
            bypass_count += n;
        }
        return destination;
    }

    // The submitted cookie includes the startup epoch. Reusing a completion
    // index or the same physical slot cannot validate an earlier reservation.
    __device__ bool owns(int s, int idx, uint64_t cookie, bool bypass, int owner) const {
        return generation[s] == cookie && (bypass ? owner == idx : owner_base[s] == idx);
    }

    // A rank is an index within slot_id, so it also breaks ties by physical
    // slot. Keep the common 2048 entries in registers. Larger pools continue
    // the same strided scan without rounding or truncating the candidate set.
    __device__ __forceinline__ void select(int rate, int limit = batch) const {
        select_range(rate, limit, begin[rate], begin[rate + 1]);
    }

    __device__ __forceinline__ void select_range(int rate, int limit, int start, int end) const {
        __shared__ uint32_t scores[8], indices[8], picks[batch];
        int tid = threadIdx.x;
        int first = start + tid;
        uint64_t local[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            int i = first + j * 256;
            local[j] = i < end ? keys[i] : UINT64_MAX;
        }
        #pragma unroll 1
        for (int rank = 0; rank < limit; ++rank) {
            uint64_t best = UINT64_MAX;
            #pragma unroll
            for (int j = 0; j < 8; ++j) best = min(best, local[j]);
            for (int i = first + 2048; i < end; i += 256) best = min(best, keys[i]);

            uint32_t value = best >> 32;
            uint32_t index = best;
            uint32_t low = __reduce_min_sync(0xffffffffu, value);
            index = __reduce_min_sync(0xffffffffu, value == low ? index : UINT32_MAX);
            if (!(tid & 31)) {
                scores[tid / 32] = low;
                indices[tid / 32] = index;
            }
            __syncthreads();
            if (tid < 32) {
                value = tid < 8 ? scores[tid] : UINT32_MAX;
                low = __reduce_min_sync(0xffffffffu, value);
                index = __reduce_min_sync(0xffffffffu, tid < 8 && value == low ? indices[tid] : UINT32_MAX);
                if (!tid) {
                    picks[rank] = index;
                    if (index != UINT32_MAX) keys[index] = UINT64_MAX;
                }
            }
            __syncthreads();
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                if (uint32_t(local[j]) == picks[rank]) local[j] = UINT64_MAX;
            }
        }
        if (tid < limit) {
            uint32_t index = picks[tid];
            int s = index == UINT32_MAX ? -1 : slot_id[index];
            selected[rate * batch + tid] = s < 0 ? SlabVictim{-1, -1, 0}
                                              : SlabVictim{s, owner_base[s], generation[s]};
        }
        __syncthreads();
    }
};

static __global__ void pin_slab_hits(const int64_t* meta, const int32_t* resident, uint64_t* pin,
                                    const int32_t* ids, const int32_t* valid, int rows, int k, int experts,
                                    int32_t* candidates = nullptr, VramEviction history = {}, bool decayed = false) {
    if (!meta[0] || meta[12]) return;
    int count = (valid ? min(rows, max(0, *valid)) : rows) * k;
    bool admit = false;
    for (int i = threadIdx.x; i < count; i += blockDim.x) {
        int e = ids[i];
        if (e >= 0 && e < experts) {
            int s = resident[e];
            if (s >= 0) atomicMax(reinterpret_cast<unsigned long long*>(pin + s), meta[7] + 1ULL);
            else if (candidates && history.may_admit(e, decayed)) admit = true;
        }
    }
    // One route per thread. Duplicates and passing copies only raise this upper bound.
    if (candidates) {
        int n = __syncthreads_count(admit);
        if (!threadIdx.x) *candidates = n;
    }
}

// A hit cannot be a victim. All other owners retain their pre-demand score
// until they leave the directory, so score them just once for the whole batch.
struct SlabRoutes {
    const int32_t* resident;
    const int32_t* ids;
    const int32_t* valid;
    int base, rows, k;
    bool decayed;
    int32_t* candidates;
};

static __global__ void score_slabs(RateSlabs slabs, const int64_t* meta, int32_t* data, int stride, int num_rates,
                                   const uint64_t* used, const uint64_t* pin, const int32_t* ticket,
                                   const uint8_t* unpack, const int32_t* candidates = nullptr, SlabRoutes routes = {}) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (!meta[0] || meta[12]) return;
    VramEviction h{data, stride, 0, int(meta[1]), EvictionSweep::read(meta).visits, uint64_t(meta[7] + 1)};
    // Each block excludes the same routed owners. Demand publishes their pins
    // before consuming victims, so scoring needs no grid-wide publication.
    __shared__ unsigned hits[12];
    if (routes.candidates) {
        if (threadIdx.x < 12) hits[threadIdx.x] = 0;
        int rows = routes.valid ? min(routes.rows, max(0, *routes.valid)) : routes.rows;
        int e = threadIdx.x < rows * routes.k ? routes.ids[threadIdx.x] : -1;
        bool valid = e >= 0 && e < 384;
        bool hit = valid && routes.resident[e] >= 0;
        bool admit = valid && !hit && h.may_admit(routes.base + e, routes.decayed);
        int n = __syncthreads_count(admit);
        if (!i) *routes.candidates = n;
        if (!n) return;
        if (hit) atomicOr(hits + (e >> 5), 1u << (e & 31));
        __syncthreads();
    }
    if (i >= slabs.begin[num_rates]) return;
    if (candidates && !*candidates) return;
    int s = slabs.slot_id[i];
    int owner = slabs.owner_base[s];
    unsigned local = unsigned(owner - routes.base);
    bool routed = routes.candidates && local < 384 && (hits[local >> 5] & (1u << (local & 31)));
    uint64_t score = h.score(owner, used[s]);
    slabs.keys[i] = routed || pin[s] >= h.clock || ticket[s] >= 0 || unpack[s]
        ? UINT64_MAX : (score << 32) | uint32_t(i);
}

static __global__ void select_slab_victims(RateSlabs slabs, const int64_t* meta, const int32_t* candidates = nullptr) {
    if (!meta[0] || meta[12]) return;
    int count = candidates ? min(*candidates, RateSlabs::batch) : RateSlabs::batch;
    if (count) slabs.select(blockIdx.x, count);
}

}  // namespace tiered_moe
