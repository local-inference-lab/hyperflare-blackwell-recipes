// SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
// SPDX-License-Identifier: Apache-2.0

#include "abi_ring.cuh"
#include "kernels_decl.cuh"
#include "rate_slabs.cuh"

namespace tiered_moe {

struct RefillDirectory {
    ControlHeader* header;
    uint64_t* completions;
    int64_t* meta;
    int32_t* vram;
    int32_t* ram;
    int32_t* transfer;
    int32_t* bypass;
    int32_t* ticket;
    uint64_t* cookie;
    int32_t* ram_transfer;
    int32_t* history;
    int32_t* owner;
    uint64_t* used;
    uint64_t* pin;
    int32_t* slot_ticket;
    uint64_t* slot_cookie;
    int32_t* ram_owner;
    uint64_t* ram_used;
    int32_t* ram_ticket;
    uint64_t* ram_cookie;
    uint8_t* slot_commands;
    uint8_t* ram_commands;
    uint8_t* commands;
    uint8_t* format;
    uint8_t* unpack;
    uint64_t* expected;
    const int64_t* vram_offsets;
    const int64_t* ram_offsets;
    const int32_t* rates;
    const int64_t* sizes;
    int num_rates;

    __device__ bool backed(int idx, int src, int experts) const {
        if (src < 0 || src >= meta[4] || ram[idx] != src || ram_owner[src] != idx % experts
            || ram_ticket[src] >= 0 || ram_transfer[idx] >= 0 || format[src] > RAM_FMT_CANONICAL) return false;
        int base = m_r_ram_base(meta, meta[0], num_rates, idx / experts, rates[idx]);
        int cap = m_r_ram_cap(meta, meta[0], num_rates, idx / experts, rates[idx]);
        return src >= base && src - base < cap;
    }

    __device__ bool replaceable(int s, int idx, int rate, int experts, uint64_t now) const {
        return idx >= 0 && owner[s] == idx % experts && rates[idx] == rate && vram[idx] == s
            && backed(idx, ram[idx], experts) && transfer[idx] < 0 && slot_ticket[s] < 0
            && pin[s] < now && used[s] != now;
    }

    __device__ bool available(int idx, int src, int experts) const {
        return backed(idx, src, experts) && vram[idx] < 0 && transfer[idx] < 0;
    }

    __device__ bool load(RefillCandidate candidate, int s, int old, VramEviction policy,
                         CanonicalAtomConfig atoms, uint64_t* comp, bool device,
                         uint64_t& tail, uint64_t& head) const {
        const int idx = candidate.index;
        const int src = ram[idx];
        uint32_t cs;
        uint64_t value;
        uint8_t count;
        if (!submit_expert_host_to_dev(
                header, header->ring_capacity, comp, header->completion_slots, device, expected,
                tail, head, meta, atoms, idx, src, s, meta[2], PRIO_PREFETCH, meta[10], false,
                format, unpack, cs, value, count, vram_offsets, ram_offsets, rates, sizes)) return false;

        if (old >= 0) {
            policy.relative_to(0).record_prefetch(old);
            vram[old] = -1;
            history[old] = ADMIT_THRESHOLD;
        }
        history[idx] = ADMIT_THRESHOLD;
        owner[s] = idx % policy.experts;
        pin[s] = policy.clock;
        used[s] = ram_used[src] = candidate.stamp;
        transfer[idx] = s;
        bypass[idx] = 0;
        ticket[idx] = slot_ticket[s] = ram_ticket[src] = cs;
        cookie[idx] = slot_cookie[s] = ram_cookie[src] = value;
        commands[idx] = slot_commands[s] = ram_commands[src] = count;
        return true;
    }
};

// Each warp publishes one winner. Different rounds use separate result
// slots so a fast warp cannot overwrite a choice that another still needs.
__device__ __forceinline__ int pick_saved_refill(RefillLane& lane, int round) {
    __shared__ RefillLane::Pick winners[8];
    __shared__ int picks[16];
    const int tid = threadIdx.x;
    const auto local = lane.best(tid);
    const unsigned top = __reduce_max_sync(0xffffffffu, local.key);
    const unsigned mask = __ballot_sync(0xffffffffu, local.key == top);
    if ((tid & 31) == __ffs(mask) - 1) winners[tid >> 5] = local;
    __syncthreads();
    if (tid < 32) {
        const unsigned key = tid < 8 ? winners[tid].key : 0u;
        const unsigned best = __reduce_max_sync(0xffffffffu, key);
        const unsigned leaders = __ballot_sync(0xffffffffu, key == best);
        if (!tid) picks[round] = best ? winners[__ffs(leaders) - 1].distance : -1;
    }
    __syncthreads();
    const int choice = picks[round];
    lane.remove(tid, choice);
    return choice;
}

// One block owns the ring after the last decoder merge. No routed wait or
// prediction can change the directory between the scan and publication.
__global__ void refill_slabs(
    RefillDirectory d, RefillRing* ring, RateSlabs slabs, CanonicalAtomConfig atoms,
    int layers, int experts, int rows, int window_us
) {
    const int tid = threadIdx.x;
    if (d.meta[0] < layers || d.meta[12] || !d.meta[6]) return;
    const uint64_t now = d.meta[7];
    const auto sweep = EvictionSweep::read(d.meta);
    VramEviction history{d.history, sweep.layers * experts, 0, experts, sweep.visits, now};
    __shared__ uint64_t scores[RefillRing::capacity], reduced[8];
    __shared__ int ids[8], n;
    __shared__ int64_t remaining;
    __shared__ unsigned free_entries;
    auto* hdr = d.header;
    uint64_t start = 0, head = 0, tail = 0;
    // After the final wait all unfinished copies are speculative. A completed
    // ticket costs no bytes but still needs its entry until demand retires it.
    const int entry = tid < RefillRing::max_loads ? ring->outstanding()[tid] : 0;
    const bool busy = __syncthreads_or(entry);
    if (tid < 32) {
        unsigned vacant = __ballot_sync(0xffffffffu, tid < RefillRing::max_loads && !entry);
        if (!tid) free_entries = vacant;
    }
    int64_t bytes = 0;
    if (slabs.saved && tid < 32) {
        for (int i = tid; i < RefillRing::max_loads + slabs.forecast_count; i += 32) {
            const int idx = i < RefillRing::max_loads ? entry - 1 : slabs.pending(i - RefillRing::max_loads);
            if (idx >= 0 && d.transfer[idx] >= 0 && !slot_group_done(
                    d.completions, hdr->completion_slots, d.ticket[idx], d.commands[idx], d.cookie[idx], true)) {
                bytes += d.sizes[d.rates[idx]];
            }
        }
        for (int offset = 16; offset; offset >>= 1) bytes += __shfl_down_sync(0xffffffffu, bytes, offset);
    }
    if (!tid) {
        n = ring->end - ring->first;
        ring->first = ring->end;
        remaining = 0;
        if (n && free_entries && (slabs.saved || (!busy && slabs.pending() < 0))) {
            start = tail = hdr->cmd_tail;
            head = ld_acquire_sys_u64(&hdr->cmd_head);
            if (slabs.saved)
                remaining = RefillRing::available_bytes(rows, window_us, bytes);
            else if (head == tail && !ld_acquire_sys_u64(&hdr->active_inflight))
                remaining = RefillRing::window_bytes(rows, window_us);
        }
    }
    __syncthreads();
    if (!remaining) return;
    RefillLane lane{};
    #pragma unroll
    for (int i = 0; i < RefillLane::entries; ++i) {
        int j = tid + i * RefillLane::threads;
        if (j >= n) continue;
        const auto c = ring->pending[(ring->end - j - 1) % RefillRing::capacity];
        int idx = c.index;
        if (!slabs.saved) scores[j] = UINT64_MAX;
        if (idx < 0 || idx >= layers * experts || !d.backed(idx, d.ram[idx], experts)) continue;
        if (slabs.saved && d.format[d.ram[idx]] != RAM_FMT_CANONICAL && canonical_needs_unpack(atoms)) continue;
        bool passing = !slabs.saved && slabs.copies[idx].reusable(
            idx, d.rates[idx], d.meta, now + 1, slabs.generation, d.owner, d.slot_ticket, d.unpack,
            d.slot_cookie, d.pin, d.used);
        const auto rank = c.rank(history, j, d.vram[idx], d.transfer[idx], passing, slabs.saved != nullptr);
        if (slabs.saved) lane.offer(i, rank);
        else scores[j] = rank;
    }
    __syncthreads();
    for (int k = 0; k < 16 && free_entries && remaining; ++k) {
        int choice;
        if (slabs.saved) {
            choice = pick_saved_refill(lane, k);
        } else {
            uint64_t best;
            smem_pick_min_u64(scores, n, tid, reduced, ids, choice, best);
            if (!tid && choice >= 0) scores[choice] = UINT64_MAX;
        }
        if (choice < 0) break;
        const auto c = ring->pending[(ring->end - choice - 1) % RefillRing::capacity];
        const int idx = c.index;
        const int rate = d.rates[idx];
        const int src = d.ram[idx];
        if (__syncthreads_or(d.sizes[rate] > remaining || !d.available(idx, src, experts))) continue;
        SlabVictim victim{-1, -1, 0};
        if (slabs.saved) {
            // Score each live choice at the end of the round. A successful
            // reservation changes its generation before another miss can use it.
            if (!tid) {
                const auto& group = slabs.saved[(idx / experts) * RateSlabs::max_rates + rate];
                uint64_t lowest = c.worth(history);
                for (auto v : group.choices) {
                    int s = v.slot;
                    if (s < 0 || !v.matches(slabs.owner_base[s], slabs.generation[s], d.pin[s], now,
                                            d.slot_ticket[s], d.unpack[s])) continue;
                    int old = v.owner;
                    if (old >= 0 && (d.vram[old] != s || d.owner[s] != old % experts || d.rates[old] != rate
                                     || d.transfer[old] >= 0 || !d.backed(old, d.ram[old], experts))) continue;
                    uint64_t score = history.score(old, d.used[s]);
                    if (score < lowest) {
                        lowest = score;
                        victim = v;
                    }
                }
            }
        } else {
            for (int i = slabs.begin[rate] + tid; i < slabs.begin[rate + 1]; i += blockDim.x) {
                const int s = slabs.slot_id[i];
                const int old = slabs.owner_base[s];
                const uint64_t score = history.score(old, d.used[s]);
                bool idle = d.pin[s] <= now && d.slot_ticket[s] < 0 && !d.unpack[s];
                bool backed = old < 0 || (d.vram[old] == s && d.owner[s] == old % experts && d.rates[old] == rate
                                          && d.transfer[old] < 0 && d.backed(old, d.ram[old], experts));
                slabs.keys[i] = idle && backed && score < c.worth(history) ? (score << 32) | uint32_t(i) : UINT64_MAX;
            }
            __syncthreads();
            slabs.select(rate, 1);
            if (!tid) victim = slabs.selected[rate * RateSlabs::batch];
        }
        if (!tid) {
            const int s = victim.slot;
            if (s >= 0 && d.load(c, s, victim.owner, history, atoms, d.completions, true, tail, head)) {
                slabs.owner_base[s] = idx;
                slabs.generation[s] = d.cookie[idx];
                ring->outstanding()[__ffs(free_entries) - 1] = idx + 1;
                free_entries &= free_entries - 1;
                remaining -= d.sizes[rate];
            }
        }
        __syncthreads();
    }
    if (!tid && tail != start) commit_ring_tail(hdr, hdr->ring_capacity, tail);
}

__global__ void idle_refill_kernel(
    RefillDirectory d, RefillRing* ring, CanonicalAtomConfig atoms, int layer, int experts,
    int rows, int window_us, const int32_t* count, const int32_t* active, const int32_t* slots,
    const int32_t* waits, const int64_t* cookies
) {
    auto* hdr = d.header;
    auto* meta = d.meta;
    if (meta[0] <= layer || meta[1] != experts || meta[12] || !*count || !meta[6]) return;
    if (m_vram_base(meta, layer) < NO_VRAM_VICTIMS) return;
    const int layers = meta[0];
    const int tid = threadIdx.x;
    const uint64_t now = meta[7];
    const bool device = is_dev_completions(hdr, d.completions);
    auto* comp = completions_ptr(hdr, d.completions);
    __shared__ int budget;
    __shared__ int scans;
    __shared__ uint64_t scores[SMEM_CAP];
    __shared__ uint64_t reduced[8];
    __shared__ int ids[8];
    uint64_t tail = 0, head = 0, start = 0;
    if (tid == 0) {
        start = tail = hdr->cmd_tail;
        head = ld_acquire_sys_u64(&hdr->cmd_head);
        uint64_t backlog = ld_acquire_sys_u64(&hdr->active_inflight) + (tail - head);
        int64_t largest = 0;
        for (int r = 0; r < d.num_rates; ++r) largest = max(largest, d.sizes[r]);
        budget = RefillRing::budget(rows, window_us, largest, backlog);
        if (is_varrate_disjoint_pool(hdr, meta, d.vram_offsets)) budget = 0;
        scans = min(16, int(ring->end - ring->first));
    }
    __syncthreads();

    // The graph joins wait, merge and prediction before this block takes the ring.
    // Thread zero publishes ownership only after the nonblocking reservation succeeds.
    __shared__ RefillCandidate candidate;
    for (int i = 0; i < scans; ++i) {
        if (!budget) break;
        if (tid == 0) ring->pop(candidate);
        __syncthreads();
        const int idx = candidate.index;
        if (idx < 0 || idx >= layers * experts) break;
        const int l = idx / experts;
        const int e = idx % experts;
        VramEviction history{d.history, layers * experts, l, experts, layers, now};
        const int src = d.ram[idx];
        const int rate = d.rates[idx];
        if (rate < 0 || rate >= d.num_rates) break;
        const int base = m_r_vram_base(meta, layers, d.num_rates, l, rate);
        const int n = m_r_vram_cap(meta, layers, d.num_rates, l, rate);
        const bool consider = d.available(idx, src, experts) && candidate.stamp < now
            && history.last_touch(e) == candidate.stamp && base >= 0 && n > 0 && n <= SMEM_CAP && base + n <= meta[5];
        if (consider) {
            const float priority = candidate.score(history);
            for (int j = tid; j < n; j += blockDim.x) {
                int s = base + j;
                int old = d.owner[s];
                uint64_t score = UINT64_MAX;
                if (old >= 0 && old < experts && d.replaceable(s, l * experts + old, rate, experts, now)) {
                    float victim = (history.faded(old) + 0.02f) / (history.age(d.used[s]) + VramEviction::age_offset);
                    if (priority > victim) score = (uint64_t(VramEviction::bits(victim)) << 32) | uint32_t(old);
                }
                scores[j] = score;
            }
            __syncthreads();
            int choice;
            uint64_t best;
            smem_pick_min_u64(scores, n, tid, reduced, ids, choice, best);
            if (tid == 0 && choice >= 0) {
                int s = base + choice;
                int victim = uint32_t(best);
                int old = l * experts + victim;
                if (d.available(idx, src, experts) && d.replaceable(s, old, rate, experts, now)
                    && d.load(candidate, s, old, history, atoms, comp, device, tail, head)) {
                    ring->copies()[old].cookie = ring->copies()[idx].cookie = 0;
                    --budget;
                }
            }
        }
        __syncthreads();
    }
    if (tid != 0) return;
    if (tail != start) commit_ring_tail(hdr, hdr->ring_capacity, tail);

    VramEviction history{d.history, layers * experts, layer, experts, layers, now};
    const int base = meta[5];
    const int capacity = meta[6];
    const uint64_t cursor = meta[8];
    for (int u = 0; u < *count; ++u) {
        int e = active[u];
        int idx = layer * experts + e;
        int s = slots[u];
        if (s < base || s >= base + capacity || waits[u] < 0 || cookies[u] <= 0) continue;
        if (d.slot_ticket[s] >= 0 || d.slot_cookie[s] != uint64_t(cookies[u]) || d.transfer[idx] >= 0
            || d.owner[s] != -1 || d.pin[s] != now || d.used[s] != now || d.unpack[s]) continue;
        ring->record({now, idx, history.faded(e)});
        if (!cursor) continue;
        uint64_t distance = (cursor - 1 + capacity - (s - base)) % capacity;
        if (distance >= cursor) continue;
        ring->copies()[idx] = {uint64_t(cookies[u]), now, cursor - 1 - distance, s, int16_t(d.rates[idx]), false};
        d.owner[s] = idx;
    }
}

void tiered_moe_idle_refill(
    std::vector<torch::Tensor> state, std::vector<torch::Tensor> active,
    torch::Tensor refill, torch::Tensor vram_offsets, torch::Tensor ram_offsets,
    torch::Tensor rates, torch::Tensor sizes, int layer, int experts, int rows,
    int window_us, int atoms_per_expert, c10::optional<torch::Tensor> rate_slabs
) {
    TORCH_CHECK(state.size() == 29 && active.size() == 6 && experts > 0 && layer >= 0
                && rows > 0 && rows <= 16 && window_us >= 1 && window_us <= 10000, "invalid refill arguments");
    auto total = state[3].numel();
    int layers = total / experts;
    int num_rates = sizes.numel();
    TORCH_CHECK(layer < layers && rates.numel() == total && total == layers * experts
                && history_stride(state[12], total) && num_rates >= 1 && num_rates <= MAX_RATES
                && state[2].numel() >= META_HEADER + 4 * layers * (1 + num_rates)
                && state[28].numel() == state[1].numel(), "invalid refill directory");
    TORCH_CHECK(refill.is_cuda() && refill.device() == state[3].device() && refill.is_contiguous()
                && refill.nbytes() == RefillRing::storage_bytes(rate_slabs.has_value(), total),
                "invalid refill storage");
    auto* ring = reinterpret_cast<RefillRing*>(refill.data_ptr<int64_t>());
    auto i32 = [&](int i) { return state[i].data_ptr<int32_t>(); };
    auto u64 = [&](int i) { return reinterpret_cast<uint64_t*>(state[i].data_ptr<int64_t>()); };
    auto u8 = [&](int i) { return state[i].data_ptr<uint8_t>(); };
    RefillDirectory directory{
        reinterpret_cast<ControlHeader*>(u8(0)), u64(1), state[2].data_ptr<int64_t>(),
        i32(3), i32(4), i32(5), i32(6), i32(7), u64(8), i32(9), i32(12),
        i32(13), u64(14), u64(15), i32(16), u64(17), i32(18), u64(19), i32(20), u64(21),
        u8(22), u8(23), u8(24), u8(26), u8(27), u64(28),
        vram_offsets.data_ptr<int64_t>(), ram_offsets.data_ptr<int64_t>(),
        rates.data_ptr<int32_t>(), sizes.data_ptr<int64_t>(), num_rates,
    };
    CanonicalAtomConfig atoms = make_validated_canonical_atom_config(
        atoms_per_expert, 0, 0, "tiered_moe_idle_refill", true);
    if (rate_slabs) {
        TORCH_CHECK(atoms_per_expert <= 1, "cross-layer refill requires single-extent experts");
        auto slabs = RateSlabs::bind(rate_slabs, state[3]);
        TORCH_CHECK(!slabs.saved || experts == 384, "saved victims require 384 experts per layer");
        refill_slabs<<<1, RefillLane::threads, 0, c10::cuda::getCurrentCUDAStream()>>>(
            directory, ring, slabs, atoms, layer + 1, experts, rows, window_us);
        return;
    }
    idle_refill_kernel<<<1, 256, 0, c10::cuda::getCurrentCUDAStream()>>>(
        directory, ring, atoms, layer, experts, rows, window_us, active[0].data_ptr<int32_t>(),
        active[1].data_ptr<int32_t>(), active[2].data_ptr<int32_t>(), active[3].data_ptr<int32_t>(),
        active[4].data_ptr<int64_t>());
}

}  // namespace tiered_moe
