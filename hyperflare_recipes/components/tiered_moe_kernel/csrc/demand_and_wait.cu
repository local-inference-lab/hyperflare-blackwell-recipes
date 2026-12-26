// SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
// SPDX-License-Identifier: Apache-2.0

#include "abi_ring.cuh"
#include "kernels_decl.cuh"
#include "rate_slabs.cuh"
#include "unpack_trellismx.cuh"
#include "unpack_w4a8.cuh"
#include "vram_candidate.cuh"

#include <atomic>

namespace tiered_moe {

// Invalidate directory and staging handoff state for an expert whose transfer wait failed
// (e.g., host worker stopped mid-group) so partial bytes are never gathered, written back,
// promoted to resident slots, or cleared of `vram_slot_needs_unpack`.
__device__ __forceinline__ void invalidate_failed_transfer(
    int32_t* vram_slot,
    int32_t* ram_slot,
    int32_t* inflight_slot,
    int32_t* inflight_is_bypass,
    int32_t* ram_inflight_slot,
    int32_t* ram_inflight_comp,
    int32_t* vram_owner,
    int32_t* ram_owner,
    uint8_t* inflight_n_cmds,
    uint8_t* ram_inflight_n_cmds,
    int32_t* gather_src_slots,
    int u,
    int e,
    int idx,
    int32_t cs
) {
    if (gather_src_slots != nullptr) {
        gather_src_slots[u] = -1;
    }
    int32_t s = inflight_slot[idx];
    if (s >= 0) {
        if (vram_slot[idx] == s) vram_slot[idx] = -1;
        if (!inflight_is_bypass[idx] || vram_owner[s] == idx) vram_owner[s] = -1;
        inflight_slot[idx] = -1;
        inflight_is_bypass[idx] = 0;
        if (inflight_n_cmds != nullptr) inflight_n_cmds[idx] = 0;
    }
    int32_t rs = ram_inflight_slot[idx];
    if (rs >= 0 && ram_inflight_comp[idx] == cs) {
        if (ram_slot[idx] == rs) ram_slot[idx] = -1;
        if (ram_owner[rs] == e) ram_owner[rs] = -1;
        ram_inflight_slot[idx] = -1;
        if (ram_inflight_n_cmds != nullptr) ram_inflight_n_cmds[idx] = 0;
    }
}

// ==================== Kernel 2: Parallel 256-Thread Demand Miss Resolution, Remap & Active List ====================
// Runs immediately after router top-k so Layer l demand misses begin DMA/NVMe transfer
// before any concurrent lookahead predictor runs.
// All slot-table scans and victim selections execute in parallel across 256 threads in SMEM.

template <bool Wide>
__global__ void tiered_moe_demand_and_remap_kernel(
    uint8_t* control_raw,
    uint64_t* dev_comp,
    int64_t* dir_meta,
    int32_t* vram_slot,
    int32_t* ram_slot,
    int32_t* inflight_slot,
    int32_t* inflight_is_bypass,
    int32_t* inflight_comp,
    uint64_t* inflight_cookie,
    int32_t* ram_inflight_slot,
    int32_t* ram_inflight_comp,
    uint64_t* ram_inflight_cookie,
    int32_t* admit_score, int history_size,
    int32_t* vram_owner,
    uint64_t* vram_last_use,
    uint64_t* vram_pin_step,
    int32_t* vram_slot_comp,
    uint64_t* vram_slot_cookie,
    int32_t* ram_owner,
    uint64_t* ram_last_use,
    int32_t* ram_slot_comp,
    uint64_t* ram_slot_cookie,
    uint8_t* vram_slot_n_cmds,
    uint8_t* ram_slot_n_cmds,
    uint8_t* inflight_n_cmds,
    uint8_t* ram_inflight_n_cmds,
    uint8_t* ram_slot_format,
    uint8_t* vram_slot_needs_unpack,
    uint64_t* comp_slot_expected,
    const int32_t* route_ids,
    const float* route_weights,
    const int32_t* num_valid_tokens_ptr,
    int32_t* out_local_ids,
    float* out_weights,
    int32_t* active_count_out,
    int32_t* active_expert_ids,
    int32_t* gather_src_slots,
    int32_t* wait_comp_slots,
    uint64_t* wait_cookies,
    uint8_t* wait_n_cmds,
    int layer, int E, int T_cap, int top_k, int S_active,
    int tile_start, int tile_end, int wait_inline,
    CanonicalAtomConfig atom_cfg,
    const int64_t* vram_slot_byte_off = nullptr,
    const int64_t* ram_slot_byte_off = nullptr,
    const int32_t* expert_rate_all = nullptr,
    const int64_t* rate_bytes = nullptr,
    int num_rates = 1,
    int direct_p8_mode = 0, bool decayed_admission = false, uint64_t* demand_window = nullptr,
    RefillRing* refill = nullptr, RateSlabs slabs = {}, int32_t* groups = nullptr, int wave = 0,
    uint8_t* split_gate = nullptr, bool reuse_bypass_slots = false, int32_t* l2_misses = nullptr
) {
    if (blockIdx.x != 0) return;
    const int tid = threadIdx.x;
    // Empty and fully resident requests return before classifying misses.
    if (l2_misses && tid < 2) l2_misses[tid] = 0;
    const int n_tok = (num_valid_tokens_ptr != nullptr)
        ? min(T_cap, max(0, *num_valid_tokens_ptr))
        : T_cap;

    const bool live = (dir_meta[0] > 0);
    const int s_cap = min(S_active, MAX_STAGING_SLOTS);
    const bool empty_wave = Wide && wave && (!live || groups[E] <= wave * s_cap);
    if (!live || empty_wave) {
        if (Wide && !wave) {
            for (int e = tid; e <= E; e += 256) groups[e] = 0;
        }
        const int total_rk = T_cap * top_k;
        for (int i = tid; i < total_rk; i += 256) {
            int t = i / top_k;
            int k = i - t * top_k;
            int e = route_ids[i];
            if (!empty_wave && t < n_tok && e >= 0 && e < E && (tile_start < 0 || (e >= tile_start && e < tile_end))) {
                out_local_ids[i] = direct_p8_mode ? e : ((tile_start >= 0) ? (e - tile_start) : (k % S_active));
                out_weights[i] = route_weights[i];
            } else {
                out_local_ids[i] = direct_p8_mode ? -1 : (k % S_active);
                out_weights[i] = 0.0f;
            }
        }
        for (int u = tid; u < s_cap; u += 256) {
            active_expert_ids[u] = -1;
        }
        if (tid == 0) *active_count_out = 0;
        return;
    }

    const bool full_res = (dir_meta[12] != 0);

    // Zero-SMEM, single-warp fast path for 100%-resident single-token decode:
    // avoids SMEM clearing, block barriers, step_clock global writes, and PCIe reads.
    if (full_res && T_cap == 1 && tile_start < 0 && top_k <= 32 && top_k <= s_cap) {
        if (tid >= 32) return;
        const int e = (n_tok > 0 && tid < top_k) ? route_ids[tid] : -1;
        const bool ok = (n_tok > 0 && tid < top_k && e >= 0 && e < E);
        const int match_key = ok ? e : (-2 - tid);
        const uint32_t eq_mask = __match_any_sync(0xffffffffu, match_key);
        const int leader = __ffs(eq_mask) - 1;
        const bool is_unique = ok && (tid == leader);
        const uint32_t uniq_mask = __ballot_sync(0xffffffffu, is_unique);
        if (ok) {
            const int pos = __popc(uniq_mask & ((1u << leader) - 1u));
            out_local_ids[tid] = direct_p8_mode ? e : pos;
            out_weights[tid] = route_weights[tid];
            if (is_unique) {
                active_expert_ids[pos] = e;
                gather_src_slots[pos] = vram_slot[layer * E + e];
                wait_comp_slots[pos] = -1;
                wait_cookies[pos] = 0;
                if (wait_n_cmds != nullptr) wait_n_cmds[pos] = 0;
            }
        } else if (tid < top_k) {
            out_local_ids[tid] = direct_p8_mode ? -1 : 0;
            out_weights[tid] = 0.0f;
        }
        const int U_fast = __popc(uniq_mask);
        for (int pos = U_fast + tid; pos < s_cap; pos += 32) {
            active_expert_ids[pos] = -1;
        }
        if (tid == 0) {
            *active_count_out = U_fast;
        }
        return;
    }

    __shared__ int16_t s_exp_to_loc[SMEM_CAP];
    __shared__ int32_t s_active_e[MAX_STAGING_SLOTS];
    __shared__ int8_t s_miss_count[MAX_STAGING_SLOTS];
    __shared__ int32_t s_miss_u[MAX_STAGING_SLOTS];
    __shared__ int32_t s_U;
    __shared__ uint64_t s_step_clock;
    __shared__ EvictionSweep sweep;
    __shared__ int64_t s_vbase, s_vcap, s_rbase, s_rcap;
    __shared__ uint64_t s_vscore[SMEM_CAP];
    __shared__ uint64_t s_rscore[SMEM_CAP];
    __shared__ uint64_t s_red_v[8];
    __shared__ int32_t s_red_i[8];
    __shared__ int32_t s_is_dev;
    __shared__ uint64_t* s_comp;
    __shared__ uint64_t s_ring_cap;
    __shared__ uint32_t s_comp_slots;

    auto* hdr = reinterpret_cast<ControlHeader*>(control_raw);

    for (int e = tid; e < E; e += 256) s_exp_to_loc[e] = -1;
    if (tid == 0) {
        if (!full_res) {
            sweep = EvictionSweep::read(dir_meta);
            if (!sweep.fixed_draft(layer)) ++dir_meta[7];
            s_step_clock = static_cast<uint64_t>(dir_meta[7]);
            s_vbase = m_vram_base(dir_meta, layer);
            s_vcap = m_vram_cap(dir_meta, layer);
            s_rbase = m_ram_base(dir_meta, layer);
            s_rcap = m_ram_cap(dir_meta, layer);
        }
        s_U = 0;
    }
    // Background loads have one device completion each. An unclaimed load
    // has no wait kernel; check it once per visit without stalling demand.
    const int forecasts = slabs.begin && !full_res ? slabs.forecast_count : 0;
    const int tickets = forecasts + (forecasts && refill ? RefillRing::max_loads : 0);
    for (int i = tid; i < tickets; i += blockDim.x) {
        const bool idle = i >= forecasts;
        int& entry = idle ? refill->outstanding()[i - forecasts] : slabs.pending(i);
        const int idx = entry - int(idle);
        if (idx >= 0) {
            const int s = inflight_slot[idx];
            const int rs = ram_slot[idx];
            const int cs = inflight_comp[idx];
            const auto cookie = inflight_cookie[idx];
            const bool source = rs >= 0 && ram_slot_comp[rs] == cs && ram_slot_cookie[rs] == cookie;
            if (s < 0) {
                // Tiled prefill may already have consumed the destination.
                if (source) {
                    ram_slot_comp[rs] = -1;
                    if (ram_slot_n_cmds) ram_slot_n_cmds[rs] = 0;
                }
                entry = idle ? 0 : -1;
            } else if (source && cs >= 0 && !inflight_is_bypass[idx] && slabs.owner_base[s] == idx
                       && slabs.generation[s] == cookie && vram_slot_comp[s] == cs && vram_slot_cookie[s] == cookie) {
                const auto value = ld_acquire_gpu_u64(dev_comp + cs);
                if (!comp_is_error(value) && value >= cookie) {
                    vram_slot[idx] = s;
                    inflight_slot[idx] = vram_slot_comp[s] = ram_slot_comp[rs] = -1;
                    if (inflight_n_cmds) inflight_n_cmds[idx] = 0;
                    if (vram_slot_n_cmds) vram_slot_n_cmds[s] = 0;
                    if (ram_slot_n_cmds) ram_slot_n_cmds[rs] = 0;
                    entry = idle ? 0 : -1;
                }
            }
        }
    }
    __syncthreads();

    const int total_rk = T_cap * top_k;
    const int valid_rk = n_tok * top_k;

    __shared__ uint64_t s_tail;
    __shared__ uint64_t s_cached_head;
    __shared__ uint64_t s_start_tail;
    const bool short_demand = slabs.begin && direct_p8_mode && T_cap <= 16 && !full_res;

    // Phase 1: Deterministic deduplication & local-id remapping (or identity preserving for direct_p8_mode)
    if constexpr (Wide) {
        // Rank cold experts once, before promotion changes the resident set.
        // Group zero is the hit pass; each pair of P8 banks shares one demand.
        if (!wave) {
            for (int i = tid; i < valid_rk; i += 256) {
                int e = route_ids[i];
                if (e >= 0 && e < E) s_exp_to_loc[e] = 1;
            }
            __syncthreads();
            for (int e = tid; e < E; e += 256) {
                const int idx = layer * E + e, slot = vram_slot[idx];
                if (s_exp_to_loc[e] < 0 || slot < 0) continue;
                s_exp_to_loc[e] = 0;
                if (!full_res) {
                    vram_pin_step[slot] = vram_last_use[slot] = s_step_clock;
                    const int rs = ram_slot[idx];
                    if (rs >= 0) ram_last_use[rs] = s_step_clock;
                    if (admit_score[idx] < ADMIT_MAX_FREQ) ++admit_score[idx];
                    VramEviction{admit_score, history_size, layer, E, sweep.visits, s_step_clock}.touch(e, true);
                }
            }
            __syncthreads();
        }
        // Wide demand has 384 experts. Scan full warps in expert order so
        // bank assignment and the transfer list use the same stable rank.
        if (tid < 32) {
            int cold = 0, hits = 0, count = 0;
            unsigned lower = (1u << tid) - 1;
            for (int base = 0; base < E; base += 32) {
                int e = base + tid;
                int group;
                if (!wave) {
                    int state = s_exp_to_loc[e];
                    unsigned mask = __ballot_sync(0xffffffffu, state > 0);
                    int rank = cold + __popc(mask & lower);
                    group = state > 0 ? 1 + rank / (s_cap / 2) : state;
                    groups[e] = group;
                    cold += __popc(mask);
                    hits += __popc(__ballot_sync(0xffffffffu, state == 0));
                } else {
                    group = groups[e];
                }
                bool selected = group > 0 && (group - 1) / 2 == wave;
                unsigned mask = __ballot_sync(0xffffffffu, selected);
                if (selected) {
                    int u = count + __popc(mask & lower);
                    if (u >= s_cap) __trap();
                    s_exp_to_loc[e] = u;
                    s_active_e[u] = active_expert_ids[u] = e;
                } else {
                    s_exp_to_loc[e] = !wave && group == 0 ? 0 : -1;
                }
                count += __popc(mask);
            }
            if (!tid) {
                if (!wave) {
                    groups[E] = cold;
                    if (!full_res) dir_meta[13] += hits;
                }
                *active_count_out = s_U = count;
            }
        }
        __syncthreads();
        for (int i = tid; i < total_rk; i += 256) {
            const int e = i < valid_rk ? route_ids[i] : -1;
            const bool selected = e >= 0 && e < E && s_exp_to_loc[e] >= 0;
            out_local_ids[i] = selected ? e : -1;
            out_weights[i] = selected ? route_weights[i] : 0.0f;
        }
        __syncthreads();
    } else if (short_demand && T_cap <= 8 && total_rk <= 32 && total_rk <= s_cap) {
        if (tid < 32) {
            const int e = tid < valid_rk ? route_ids[tid] : -1;
            const bool valid = e >= 0 && e < E;
            const unsigned match = __match_any_sync(0xffffffffu, e);
            const bool first = valid && __ffs(match) == tid + 1;
            const unsigned leaders = __ballot_sync(0xffffffffu, first);
            if (tid < total_rk) {
                out_local_ids[tid] = valid ? e : -1;
                out_weights[tid] = valid ? route_weights[tid] : 0.0f;
            }
            if (first) {
                const int u = __popc(leaders & ((1u << tid) - 1));
                s_active_e[u] = active_expert_ids[u] = e;
            }
            if (!tid) *active_count_out = s_U = __popc(leaders);
        }
        __syncthreads();
    } else if (short_demand && slabs.saved && E == 384 && top_k == 6 && !demand_window
               && tile_start < 0 && total_rk <= s_cap) {
        // Preserve first-route order across up to three warps. The order
        // determines both the passing cursor and the rank of a permanent load.
        __shared__ int first[384];
        __shared__ unsigned leaders[3];
        for (int e = tid; e < 384; e += blockDim.x) first[e] = 96;
        __syncthreads();
        const int e = tid < valid_rk ? route_ids[tid] : -1;
        const bool valid = unsigned(e) < 384;
        if (valid) atomicMin(first + e, tid);
        if (tid < total_rk) {
            out_local_ids[tid] = valid ? e : -1;
            out_weights[tid] = valid ? route_weights[tid] : 0.0f;
        }
        __syncthreads();
        const bool leader = valid && first[e] == tid;
        const unsigned mask = __ballot_sync(0xffffffffu, leader);
        const int warp = tid / 32, lane = tid % 32;
        if (!lane && warp < 3) leaders[warp] = mask;
        __syncthreads();
        if (leader) {
            int u = __popc(mask & ((1u << lane) - 1));
            if (warp >= 1) u += __popc(leaders[0]);
            if (warp >= 2) u += __popc(leaders[1]);
            s_active_e[u] = active_expert_ids[u] = e;
        }
        if (!tid) *active_count_out = s_U = __popc(leaders[0]) + __popc(leaders[1]) + __popc(leaders[2]);
        __syncthreads();
    } else if ((direct_p8_mode == 2 || short_demand) && tile_start < 0 && total_rk <= s_cap
        && total_rk <= static_cast<int>(blockDim.x)) {
        // The directory breaks ties by first route for short steps and by
        // expert ID for wider ones. Rank the corresponding bit set in parallel.
        __shared__ unsigned keys[SMEM_CAP / 32];
        __shared__ int prefix[SMEM_CAP / 32];
        if (tid < 32) keys[tid] = 0;
        __syncthreads();

        int e = tid < valid_rk ? route_ids[tid] : -1;
        const bool valid = e >= 0 && e < E;
        if (tid < total_rk) {
            out_local_ids[tid] = valid ? e : -1;
            out_weights[tid] = valid ? route_weights[tid] : 0.0f;
        }
        if (valid) {
            bool first = true;
            if (T_cap <= 8) {
                for (int i = 0; i < tid; ++i) first &= route_ids[i] != e;
            }
            int key = T_cap <= 8 ? tid : e;
            if (first) atomicOr(keys + (key >> 5), 1u << (key & 31));
        }
        __syncthreads();

        if (tid < 32) {
            int count = __popc(keys[tid]);
            int sum = count;
            for (int shift = 1; shift < 32; shift <<= 1) {
                int other = __shfl_up_sync(0xffffffffu, sum, shift);
                if (tid >= shift) sum += other;
            }
            prefix[tid] = sum - count;
            if (tid == 31) *active_count_out = s_U = sum;
        }
        __syncthreads();
        for (int key = tid; key < (T_cap <= 8 ? valid_rk : E); key += blockDim.x) {
            unsigned mask = keys[key >> 5];
            unsigned bit = 1u << (key & 31);
            if (mask & bit) {
                int u = prefix[key >> 5] + __popc(mask & (bit - 1));
                int expert = T_cap <= 8 ? route_ids[key] : key;
                s_active_e[u] = active_expert_ids[u] = expert;
                if (demand_window) s_exp_to_loc[expert] = static_cast<int16_t>(u);
            }
        }
        __syncthreads();
    } else if (T_cap <= 8 && tile_start < 0) {
        if (tid == 0) {
            int U = 0;
            for (int i = 0; i < valid_rk; ++i) {
                int e = route_ids[i];
                if (e < 0 || e >= E) {
                    out_local_ids[i] = direct_p8_mode ? -1 : 0;
                    out_weights[i] = 0.0f;
                    continue;
                }
                int16_t loc = s_exp_to_loc[e];
                if (loc < 0) {
                    if (U < s_cap) {
                        loc = static_cast<int16_t>(U);
                        s_exp_to_loc[e] = loc;
                        s_active_e[U] = e;
                        active_expert_ids[U] = e;
                        ++U;
                    } else {
                        out_local_ids[i] = direct_p8_mode ? -1 : 0;
                        out_weights[i] = 0.0f;
                        continue;
                    }
                }
                out_local_ids[i] = direct_p8_mode ? e : static_cast<int32_t>(loc);
                out_weights[i] = route_weights[i];
            }
            s_U = U;
            *active_count_out = U;
        }
        for (int i = valid_rk + tid; i < total_rk; i += 256) {
            out_local_ids[i] = direct_p8_mode ? -1 : 0;
            out_weights[i] = 0.0f;
        }
        __syncthreads();
    } else {
        for (int i = tid; i < valid_rk; i += 256) {
            int e = route_ids[i];
            if (e >= 0 && e < E && (tile_start < 0 || (e >= tile_start && e < tile_end))) {
                s_exp_to_loc[e] = 1;
            }
        }
        __syncthreads();
        if (tid == 0) {
            int U = 0;
            const int e_lo = (tile_start >= 0) ? tile_start : 0;
            const int e_hi = (tile_start >= 0) ? min(E, tile_end) : E;
            for (int e = e_lo; e < e_hi; ++e) {
                if (s_exp_to_loc[e] > 0 && U < s_cap) {
                    s_exp_to_loc[e] = static_cast<int16_t>(U);
                    s_active_e[U] = e;
                    active_expert_ids[U] = e;
                    ++U;
                } else {
                    s_exp_to_loc[e] = -1;
                }
            }
            s_U = U;
            *active_count_out = U;
        }
        __syncthreads();
        for (int i = tid; i < total_rk; i += 256) {
            if (i < valid_rk) {
                int e = route_ids[i];
                int16_t loc = (e >= 0 && e < E) ? s_exp_to_loc[e] : static_cast<int16_t>(-1);
                if (loc >= 0) {
                    out_local_ids[i] = direct_p8_mode ? e : static_cast<int32_t>(loc);
                    out_weights[i] = route_weights[i];
                    continue;
                }
            }
            out_local_ids[i] = direct_p8_mode ? -1 : 0;
            out_weights[i] = 0.0f;
        }
        __syncthreads();
    }

    const int U = s_U;
    if (split_gate && tid < U) split_gate[tid] = 0;
    for (int u = U + tid; u < s_cap; u += 256) {
        active_expert_ids[u] = -1;
    }
    const bool draft = !full_res && s_vbase < NO_VRAM_VICTIMS;
    if (U == 0 && !draft) return;

    // Fast path for 100%-resident VRAM: avoid PCIe ControlHeader reads completely.
    if (full_res) {
        if (tid < U) {
            int e = s_active_e[tid];
            int idx = layer * E + e;
            int32_t s = vram_slot[idx];
            gather_src_slots[tid] = s;
            wait_comp_slots[tid] = -1;
            wait_cookies[tid] = 0;
            if (wait_n_cmds != nullptr) wait_n_cmds[tid] = 0;
        }
        return;
    }
    uint64_t step_clock = s_step_clock;
    if (sweep.fixed_draft(layer)) {
        // A route outside the fixed selector needs a fresh bypass pin even
        // though ordinary draft waves reuse only permanent slots.
        if (__syncthreads_or(tid < U && vram_slot[layer * E + s_active_e[tid]] < 0)) {
            ++step_clock;
            if (!tid) dir_meta[7] = step_clock;
        }
    }
    VramEviction eviction{admit_score, history_size, layer, E, sweep.visits, step_clock};

    const DemandWindow window{draft ? nullptr : demand_window, E};
    const bool record_visit = window.records(tile_start);
    const bool use_window = record_visit && use_demand_window(
        n_tok, !is_varrate_disjoint_pool(hdr, dir_meta, vram_slot_byte_off), dir_meta[6], U);

    // Inclusive hits need neither mapped ring cursors nor completion metadata.
    bool need_ring = true;
    if (short_demand && !draft) {
        int idx = tid < U ? layer * E + s_active_e[tid] : 0;
        need_ring = __syncthreads_or(tid < U && (vram_slot[idx] < 0 || ram_inflight_slot[idx] >= 0));
    }
    if (short_demand && need_ring && tid == 32) {
        s_tail = s_start_tail = hdr->cmd_tail;
        s_cached_head = ld_acquire_sys_u64(&hdr->cmd_head);
    }
    if (tid == 0 && need_ring) {
        if (record_visit) ++demand_window[0];
        bool dev_c = is_dev_completions(hdr, dev_comp);
        s_is_dev = dev_c ? 1 : 0;
        s_comp = dev_c ? dev_comp : completions_ptr(hdr, dev_comp);
        s_ring_cap = static_cast<uint64_t>(hdr->ring_capacity);
        s_comp_slots = hdr->completion_slots;
    }
    __syncthreads();
    const bool is_dev = need_ring && s_is_dev != 0;
    uint64_t* comp = need_ring ? s_comp : nullptr;
    const uint32_t comp_slots = need_ring ? s_comp_slots : 0;
    const int64_t reserved = draft ? dir_meta[6] / 2 : 0;
    int pinned_count = 0;
    if (draft) {
        // The gather overwrites the entire staging prefix, including on empty and all-hit waves.
        for (int i = tid; i < reserved; i += 256) {
            const int slot = static_cast<int>(dir_meta[5]) + i;
            const int cs = vram_slot_comp[slot];
            if (cs >= 0 && !wait_cookie_group(
                    hdr, comp, comp_slots, static_cast<uint32_t>(cs), read_n_cmds(vram_slot_n_cmds, slot),
                    vram_slot_cookie[slot], is_dev)) {
                __trap();
            }
            const int owner = vram_owner[slot];
            if (owner >= 0 && inflight_slot[owner] == slot && inflight_is_bypass[owner]) {
                inflight_slot[owner] = -1;
                inflight_is_bypass[owner] = 0;
                if (inflight_n_cmds) inflight_n_cmds[owner] = 0;
            }
            vram_owner[slot] = -1;
            vram_slot_comp[slot] = -1;
            if (vram_slot_n_cmds) vram_slot_n_cmds[slot] = 0;
        }
        __syncthreads();
        if (U == 0) return;
        for (int start = 0; start < s_vcap; start += 256) {
            const int i = start + tid;
            pinned_count += __syncthreads_count(i < s_vcap &&
                vram_pin_step[vram_candidate(dir_meta, s_vbase, i, layer * E).slot] >= step_clock);
        }
    }
    if (record_visit) {
        for (int e = tid; e < E; e += 256) {
            window.observe(e, s_exp_to_loc[e] >= 0, vram_slot[layer * E + e], static_cast<int>(s_vbase));
        }
        __syncthreads();
    }

    // Phase 2: Parallel Pass 1 across U threads — retire completed inflight transfers & pin all active hits
    if (tid < U) {
        int e = s_active_e[tid];
        int idx = layer * E + e;
        int32_t r_inf = ram_inflight_slot[idx];
        if (r_inf >= 0 && slot_group_done(
                comp, comp_slots, ram_inflight_comp[idx],
                read_n_cmds(ram_inflight_n_cmds, idx), ram_inflight_cookie[idx], is_dev)) {
            ram_slot[idx] = r_inf;
            ram_owner[r_inf] = e;
            ram_slot_comp[r_inf] = -1;
            if (ram_slot_n_cmds != nullptr) ram_slot_n_cmds[r_inf] = 0;
            ram_inflight_slot[idx] = -1;
            if (ram_inflight_n_cmds != nullptr) ram_inflight_n_cmds[idx] = 0;
        }
        int32_t v_inf = inflight_slot[idx];
        bool bypass_ready_hit = false;
        int32_t bypass_ready_slot = -1;
        if (!slabs.begin && v_inf >= 0 && slot_group_done(
                comp, comp_slots, inflight_comp[idx],
                read_n_cmds(inflight_n_cmds, idx), inflight_cookie[idx], is_dev)) {
            if (inflight_is_bypass[idx] == 0) {
                vram_slot[idx] = v_inf;
                if (!draft) vram_owner[v_inf] = e;
            } else {
                bypass_ready_hit = true;
                bypass_ready_slot = v_inf;
                if (vram_owner[v_inf] == idx) vram_owner[v_inf] = -1;
            }
            vram_slot_comp[v_inf] = -1;
            if (vram_slot_n_cmds != nullptr) vram_slot_n_cmds[v_inf] = 0;
            inflight_slot[idx] = -1;
            inflight_is_bypass[idx] = 0;
            if (inflight_n_cmds != nullptr) inflight_n_cmds[idx] = 0;
        }
        if (admit_score[idx] < ADMIT_MAX_FREQ) admit_score[idx] += 1;
        int32_t vs = vram_slot[idx];
        eviction.touch(e, vs >= 0 || bypass_ready_hit);
        if (vs >= 0) {
            vram_pin_step[vs] = draft ? draft_pin_until(step_clock, sweep.layers, s_vcap, pinned_count, tid) : step_clock;
            vram_last_use[vs] = step_clock;
            int32_t rs_hit = ram_slot[idx];
            if (rs_hit >= 0) ram_last_use[rs_hit] = step_clock;
            gather_src_slots[tid] = vs;
            wait_comp_slots[tid] = -1;
            wait_cookies[tid] = 0;
            if (wait_n_cmds != nullptr) wait_n_cmds[tid] = 0;
            s_miss_count[tid] = 0;
        } else if (bypass_ready_hit) {
            vram_pin_step[bypass_ready_slot] = step_clock;
            vram_last_use[bypass_ready_slot] = step_clock;
            int32_t rs_hit = ram_slot[idx];
            if (rs_hit >= 0) ram_last_use[rs_hit] = step_clock;
            gather_src_slots[tid] = bypass_ready_slot;
            wait_comp_slots[tid] = -1;
            wait_cookies[tid] = 0;
            if (wait_n_cmds != nullptr) wait_n_cmds[tid] = 0;
            s_miss_count[tid] = 0;
        } else if (inflight_slot[idx] >= 0) {
            int32_t s = inflight_slot[idx];
            if (slabs.begin && !draft) atomicCAS(&slabs.pending(layer), idx, -1);
            vram_pin_step[s] = step_clock;
            vram_last_use[s] = step_clock;
            int32_t rs_hit = ram_slot[idx];
            if (rs_hit >= 0) ram_last_use[rs_hit] = step_clock;
            gather_src_slots[tid] = s;
            wait_comp_slots[tid] = inflight_comp[idx];
            wait_cookies[tid] = inflight_cookie[idx];
            if (wait_n_cmds != nullptr) wait_n_cmds[tid] = read_n_cmds(inflight_n_cmds, idx);
            s_miss_count[tid] = 0;
        } else {
            s_miss_count[tid] = use_window ? window.count(e) : 1;
        }
    }
    __syncthreads();
    PassingCopy* copies = slabs.begin ? slabs.copies : (refill ? refill->copies() : nullptr);
    const bool shared = slabs.begin && !draft;
    const bool saved = shared && slabs.saved && refill && !Wide && T_cap <= 16;
    // Saved victims refill only after graphs of up to eight rows. Wider graphs
    // leave no idle link, so their misses stay off the list.
    RefillRing* const misses = saved && T_cap > 8 ? nullptr : refill;
    if (!draft && copies && (shared || tid == 0)) {
        for (int u = tid; u < U; u += shared ? 256 : 1) {
            int e = s_active_e[u];
            int idx = layer * E + e;
            PassingCopy& pass = copies[idx];
            if (s_miss_count[u] == 0) {
                // A shared slab checks the passing slot's generation, so its copy
                // can outlive a short stay of the expert in the pool.
                if (!shared) pass.cookie = 0;
                continue;
            }
            int s = pass.slot;
            const bool hit = shared
                ? pass.reusable(idx, expert_rate_all[idx], dir_meta, step_clock, slabs.generation, vram_owner,
                                vram_slot_comp, vram_slot_needs_unpack, vram_slot_cookie, vram_pin_step, vram_last_use)
                : pass.in_ring(dir_meta[5], dir_meta[6], dir_meta[8], dir_meta[9])
                   && pass.ready(idx, expert_rate_all[idx], vram_owner[s], vram_slot_comp[s],
                                 vram_slot_needs_unpack[s], vram_slot_cookie[s],
                                 vram_pin_step[s], vram_last_use[s], step_clock);
            if (hit) {
                vram_pin_step[s] = vram_last_use[s] = pass.pin = step_clock;
                gather_src_slots[u] = s;
                wait_comp_slots[u] = -1;
                wait_cookies[u] = 0;
                if (wait_n_cmds) wait_n_cmds[u] = 0;
                int rs = ram_slot[idx];
                if (rs >= 0) ram_last_use[rs] = step_clock;
                eviction.increment(VramEviction::Ready, e);
                s_miss_count[u] = 0;
                continue;
            }
            pass.cookie = 0;
        }
    }
    if (!draft && copies) __syncthreads();
    const int M = __syncthreads_count(tid < U && s_miss_count[tid] != 0);
    // Freeze the first 64 slots after resolving reusable copies. The next
    // demand can recycle both slot arrays while this preload is in flight.
    if (l2_misses && tid < 64) {
        const bool pending = tid < U &&
            (s_miss_count[tid] != 0 || wait_comp_slots[tid] >= 0 || gather_src_slots[tid] < 0);
        const int any = __any_sync(0xffffffffu, pending);
        if (!(tid & 31)) l2_misses[tid >> 5] = any;
    }
    if (use_window) {
        if (tid < U && s_miss_count[tid] != 0) {
            s_miss_u[miss_rank(s_miss_count, tid, U)] = tid;
        }
    } else if (short_demand) {
        if (tid < 32) {
            int start = 0;
            for (int base = 0; base < U; base += 32) {
                int u = base + tid;
                bool miss = u < U && s_miss_count[u] != 0;
                unsigned mask = __ballot_sync(0xffffffffu, miss);
                if (miss) s_miss_u[start + __popc(mask & ((1u << tid) - 1))] = u;
                start += __popc(mask);
            }
        }
    } else if (tid == 0) {
        int m = 0;
        for (int u = 0; u < U; ++u) {
            if (s_miss_count[u] != 0) s_miss_u[m++] = u;
        }
    }
    if (tid == 0) dir_meta[13] += U - M;
    __syncthreads();
    if (M > 0) {
    // Phase 3: Parallel snapshot of layer's VRAM & RAM eviction scores into SMEM
    const int vcap = static_cast<int>(min(s_vcap, static_cast<int64_t>(SMEM_CAP)));
    const int rcap = static_cast<int>(min(s_rcap, static_cast<int64_t>(SMEM_CAP)));
    const int64_t vbase = s_vbase;
    const int64_t rbase = s_rbase;
    const bool is_varrate_pool = (vram_slot_byte_off != nullptr);
    // Shared slabs have complete, inclusive RAM backing.
    const auto vr_flags = short_demand ? VarrateDisjointFlags{}
        : query_varrate_disjoint_flags(hdr, dir_meta, vram_slot_byte_off, vcap, rcap, E);
    const bool varrate_disjoint = vr_flags.varrate_disjoint;
    const bool varrate_full_fit = vr_flags.varrate_full_fit;
    const bool exclusive_ram = vr_flags.exclusive_ram;

    for (int i = tid; !shared && i < vcap; i += 256) {
        const auto candidate = vram_candidate(dir_meta, vbase, i, layer * E);
        const int32_t s = candidate.slot;
        uint64_t sc = UINT64_MAX;
        const bool pinned = vram_pin_step[s] >= step_clock;
        bool busy = false;
        if (!pinned) {
            int32_t cs = vram_slot_comp[s];
            if (cs >= 0) {
                if (!slot_group_done(comp, comp_slots, cs, read_n_cmds(vram_slot_n_cmds, s), vram_slot_cookie[s], is_dev)) {
                    busy = true;
                } else {
                    vram_slot_comp[s] = -1;
                    if (vram_slot_n_cmds != nullptr) vram_slot_n_cmds[s] = 0;
                }
            }
        }
        if (use_window) {
            sc = window.victim_key(vram_owner[s], pinned, busy);
        } else if (!pinned && !busy) {
            sc = eviction.relative_to(candidate.owner_base).score(vram_owner[s], vram_last_use[s]);
        }
        s_vscore[i] = sc;
    }
    for (int i = tid; !shared && i < rcap; i += 256) {
        int32_t s = static_cast<int32_t>(rbase + i);
        uint64_t sc = UINT64_MAX;
        int32_t cs = ram_slot_comp[s];
        bool busy = false;
        if (cs >= 0) {
            if (!slot_group_done(comp, comp_slots, cs, read_n_cmds(ram_slot_n_cmds, s), ram_slot_cookie[s], is_dev)) {
                busy = true;
            } else {
                ram_slot_comp[s] = -1;
                if (ram_slot_n_cmds != nullptr) ram_slot_n_cmds[s] = 0;
            }
        }
        if (!busy) {
            int32_t own = ram_owner[s];
            if (own < 0) {
                sc = 0ULL;
            } else if (s_exp_to_loc[own] < 0) {
                uint64_t lu = ram_last_use[s] > 1 ? ram_last_use[s] : uint64_t{1};
                sc = (!exclusive_ram)
                    ? lu
                    : ((vram_slot[layer * E + own] >= 0) ? lu : ((1ULL << 62) | lu));
            }
        }
        s_rscore[i] = sc;
    }
    __syncthreads();

    // Phase 4: Parallel victim selection + batched DEMAND submission across M misses
    __shared__ int32_t s_need_ram;
    __shared__ int s_taken[RateSlabs::max_rates], s_rank;
    if (shared && tid < num_rates) s_taken[tid] = 0;
    __shared__ uint32_t s_demand_slots_used;
    __shared__ int32_t s_demand_drain_start;
    if (tid == 0) {
        if (!short_demand) {
            s_start_tail = hdr->cmd_tail;
            s_tail = s_start_tail;
            s_cached_head = ld_acquire_sys_u64(&hdr->cmd_head);
        }
        s_demand_slots_used = 0;
        s_demand_drain_start = 0;
    }
    __syncthreads();

    const int L_meta = static_cast<int>(dir_meta[0]);
    const int64_t slab_bytes = dir_meta[2];
    const uint64_t epoch = static_cast<uint64_t>(dir_meta[10]);
    const int64_t bypass_base = dir_meta[5] + reserved;
    const int64_t bypass_cap = dir_meta[6] - reserved;
    const uint64_t ring_cap = s_ring_cap;
    const bool var_rate = (expert_rate_all != nullptr && rate_bytes != nullptr && is_varrate_pool);

    // A batch owns consecutive ring and completion slots even when some
    // requests use persistent destinations. Fall back to serial reservation
    // on any conflict, before changing a cursor or invalidating a copy.
    if (shared && is_dev && !canonical_needs_unpack(atom_cfg) && (M > 1 || saved) && M <= bypass_cap
        && M + 1 <= comp_slots / 2 && s_tail - s_cached_head + M + 1 <= ring_cap) {
        const uint64_t packed = dir_meta[11];
        const uint32_t half = comp_slots / 2;
        const uint32_t start = uint32_t(packed) < half ? uint32_t(packed) : 0;
        const uint64_t cursor = dir_meta[8];
        const uint64_t prior = dir_meta[9];
        const bool active = tid < M;
        const int u = active ? s_miss_u[tid] : 0;
        const int e = s_active_e[u];
        const int idx = layer * E + e;
        const int rs = ram_slot[idx];
        const int rate = expert_rate_all[idx];
        const bool admit = active && eviction.admit(e, decayed_admission);
        int rank = tid, passing = M;
        const int persistent = saved ? slabs.plan_demand(layer, num_rates, rate, admit, active,
            vram_pin_step, step_clock, vram_slot_comp, vram_slot_needs_unpack, rank, passing) : -1;
        const bool bypass = persistent < 0;
        const int s = bypass ? int(bypass_base + (cursor + rank) % bypass_cap) : persistent;
        const int old = !active ? -1 : bypass ? vram_owner[s] : slabs.owner_base[s];
        const uint64_t bytes = rate_bytes[rate];
        const bool split = split_gate && M > 1 && tid == M - 1 && bytes && bytes % (3 * 4096) == 0;
        const uint32_t slot = (start + tid) % half;
        bool blocked = active && ((!saved && admit) || rs < 0 || ram_owner[rs] != e ||
                                  ram_inflight_slot[idx] >= 0 || vram_pin_step[s] >= step_clock ||
                                  vram_slot_comp[s] >= 0);
        if (old >= 0) {
            blocked |= bypass ? inflight_slot[old] == s :
                (vram_slot[old] != s || vram_owner[s] != old % E || inflight_slot[old] >= 0 ||
                 ram_slot[old] < 0 || expert_rate_all[old] != rate);
        }
        const int extra = __syncthreads_count(split);
        if (active) {
            for (uint32_t k = 0; k < 1u + split; ++k) {
                const uint32_t i = (slot + k) % half;
                const uint64_t value = ld_acquire_gpu_u64(comp + i);
                blocked |= comp_is_error(value) || value < comp_slot_expected[i];
            }
        }
        if (!tid) blocked |= ld_acquire_sys_u32(&hdr->worker_state) != STATE_RUNNING;
        if (!__syncthreads_or(blocked)) {
            if (active && bypass && old >= 0 && copies[old].slot == s) copies[old].cookie = 0;
            __syncthreads();
            if (active) {
                uint64_t tail = s_tail + tid;
                uint64_t head = s_cached_head;
                const uint64_t cookie = prior + tid + 1;
                const uint8_t parts = 1 + split;
                stage_host_copy(hdr, ring_cap, tail, head, comp_slots, slot, cookie, parts, idx,
                                ram_slot_byte_off[rs], vram_slot_byte_off[s], bytes, PRIO_DEMAND, epoch, true);
                comp_slot_expected[slot] = cookie;
                if (split) {
                    comp_slot_expected[(slot + 1) % half] = cookie;
                    split_gate[u] = 1;
                }
                if (bypass) {
                    vram_owner[s] = idx;
                    copies[idx] = {cookie, step_clock, cursor + rank, s, int16_t(rate), reuse_bypass_slots};
                } else {
                    if (old >= 0) {
                        atomicExch(vram_slot + old, -1);
                        eviction.relative_to(0).record_demand(old);
                        admit_score[old] = ADMIT_THRESHOLD;
                    }
                    slabs.owner_base[s] = idx;
                    vram_owner[s] = e;
                    admit_score[idx] = ADMIT_THRESHOLD;
                }
                if (misses) {
                    misses->pending[(misses->end + tid) % RefillRing::capacity] =
                        {step_clock, bypass ? idx : -1, bypass ? eviction.faded(e) : 0.0f};
                }
                slabs.generation[s] = cookie;
                vram_pin_step[s] = vram_last_use[s] = ram_last_use[rs] = step_clock;
                vram_slot_needs_unpack[s] = 0;
                vram_slot_comp[s] = ram_slot_comp[rs] = inflight_comp[idx] = wait_comp_slots[u] = slot;
                vram_slot_cookie[s] = ram_slot_cookie[rs] = inflight_cookie[idx] = wait_cookies[u] = cookie;
                if (vram_slot_n_cmds) vram_slot_n_cmds[s] = parts;
                if (ram_slot_n_cmds) ram_slot_n_cmds[rs] = parts;
                if (inflight_n_cmds) inflight_n_cmds[idx] = parts;
                if (wait_n_cmds) wait_n_cmds[u] = parts;
                gather_src_slots[u] = inflight_slot[idx] = s;
                inflight_is_bypass[idx] = bypass;
                __threadfence_system();
            }
            __syncthreads();
            if (!tid) {
                dir_meta[8] = cursor + passing;
                dir_meta[9] = prior + M;
                dir_meta[11] = (packed & 0xffffffff00000000ULL) | ((start + M + extra) % half);
                dir_meta[14] += M;
                if (misses) misses->advance(M);
                commit_ring_tail(hdr, ring_cap, s_tail + M + extra);
            }
            return;
        }
    }

    for (int m = 0; m < M; ++m) {
        const int u = s_miss_u[m];
        const int e = s_active_e[u];
        const int idx = layer * E + e;
        const RateBucketSlice rbs = load_rate_bucket_slice(
            dir_meta, L_meta, num_rates, layer, idx, var_rate, expert_rate_all,
            vbase, vcap, rbase, rcap, SMEM_CAP);
        const int64_t vr_base = rbs.vr_base;
        const int vr_cap = rbs.vr_cap;
        const int vr_off = rbs.vr_off;
        const int64_t rr_base = rbs.rr_base;
        const int rr_cap = rbs.rr_cap;
        const int rr_off = rbs.rr_off;
        const bool use_excl_d2h = (!is_varrate_pool)
            ? (exclusive_ram && vcap >= 8 && tile_start < 0)
            : (varrate_disjoint && vr_cap >= 4 && rr_cap >= 2 && tile_start < 0);

        if (tid == 0) {
            if (shared) {
                s_rank = eviction.admit(e, decayed_admission) ? s_taken[rbs.erate] : -1;
                if (s_rank >= 0 && !saved) ++s_taken[rbs.erate];
            }
            if (ram_slot[idx] < 0 && ram_inflight_slot[idx] >= 0) {
                int32_t r_inf = ram_inflight_slot[idx];
                if (wait_cookie_group(
                        hdr, comp, comp_slots,
                        static_cast<uint32_t>(ram_inflight_comp[idx]),
                        read_n_cmds(ram_inflight_n_cmds, idx),
                        ram_inflight_cookie[idx], is_dev)) {
                    ram_slot[idx] = r_inf;
                    ram_owner[r_inf] = e;
                    ram_slot_comp[r_inf] = -1;
                    if (ram_slot_n_cmds != nullptr) ram_slot_n_cmds[r_inf] = 0;
                    ram_inflight_slot[idx] = -1;
                    if (ram_inflight_n_cmds != nullptr) ram_inflight_n_cmds[idx] = 0;
                    if (r_inf >= rbase && r_inf < rbase + rcap) {
                        s_rscore[r_inf - rbase] = UINT64_MAX;
                    }
                } else {
                    if (ram_owner[r_inf] == e) ram_owner[r_inf] = -1;
                    if (ram_slot_comp[r_inf] == ram_inflight_comp[idx]) {
                        ram_slot_comp[r_inf] = -1;
                        if (ram_slot_n_cmds != nullptr) ram_slot_n_cmds[r_inf] = 0;
                    }
                    ram_inflight_slot[idx] = -1;
                    if (ram_inflight_n_cmds != nullptr) ram_inflight_n_cmds[idx] = 0;
                }
            }
            s_need_ram = (tile_start < 0 && rr_cap > 0 && (use_excl_d2h || (ram_slot[idx] < 0 && ram_inflight_slot[idx] < 0))) ? 1 : 0;
        }
        __syncthreads();

        int32_t best_vi = -1;
        uint64_t best_vv = UINT64_MAX;
        int32_t vic_vi = -1;
        uint64_t vic_vv = UINT64_MAX;
        SlabVictim victim{-1, -1, 0};
        if (saved) {
            // Demand has pinned every routed hit. Skip stale and pinned entries
            // without consuming a second admission or rescoring the pool.
            if (!tid && s_rank >= 0) {
                const auto& group = slabs.saved[layer * RateSlabs::max_rates + rbs.erate];
                int& rank = s_taken[rbs.erate];
                while (rank < SavedVictims::count) {
                    auto choice = group.choices[rank++];
                    int s = choice.slot;
                    if (s >= 0 && choice.matches(slabs.owner_base[s], slabs.generation[s],
                                                 vram_pin_step[s], step_clock - 1,
                                                 vram_slot_comp[s], vram_slot_needs_unpack[s])) {
                        victim = choice;
                        break;
                    }
                }
            }
        } else if (shared) {
            if (s_rank > 0 && s_rank % RateSlabs::batch == 0) slabs.select(rbs.erate);
            if (tid == 0 && s_rank >= 0) {
                victim = slabs.selected[rbs.erate * RateSlabs::batch + s_rank % RateSlabs::batch];
            }
        } else if (vr_cap > 0) {
            smem_pick_min_u64(s_vscore + vr_off, vr_cap, tid, s_red_v, s_red_i, best_vi, best_vv);
            if (use_excl_d2h && best_vi >= 0 && best_vv == 0ULL) {
                smem_pick_min_ge1_u64(s_vscore + vr_off, vr_cap, tid, s_red_v, s_red_i, vic_vi, vic_vv);
            }
        }

        int32_t best_ri = -1;
        uint64_t best_rv = UINT64_MAX;
        if (s_need_ram) {
            smem_pick_min_u64(s_rscore + rr_off, rr_cap, tid, s_red_v, s_red_i, best_ri, best_rv);
        }

        if (tid == 0) {
            const int32_t rslot_cur = ram_slot[idx];
            const auto best = best_vi >= 0 ? vram_candidate(dir_meta, vr_base, best_vi, layer * E)
                                           : VramCandidate{-1, layer * E};
            int32_t dst_vram = -1;
            int32_t dst_vi = -1;
            bool is_bypass = false;
            bool do_excl_d2h_demote = false;

            if (shared) {
                const int s = victim.slot;
                const int old = victim.owner;
                if (s >= 0 && slabs.generation[s] == victim.generation && slabs.owner_base[s] == old
                    && vram_pin_step[s] < step_clock && vram_slot_comp[s] < 0 && !vram_slot_needs_unpack[s]
                    && (old < 0 || (vram_slot[old] == s && vram_owner[s] == old % E
                                    && inflight_slot[old] < 0 && ram_slot[old] >= 0
                                    && expert_rate_all[old] == rbs.erate))) {
                    dst_vram = s;
                }
            } else if (use_excl_d2h) {
                const bool admit_ok = (!is_varrate_pool && !decayed_admission)
                    || eviction.admit(e, decayed_admission);
                const bool ram_slot_ok = (best_ri >= 0) && (!varrate_full_fit || best_rv == 0ULL);
                if (rslot_cur >= 0 && admit_ok && best_vi >= 0 && best_vv == 0ULL
                    && vic_vi >= 0 && ram_slot_ok && vram_owner[vr_base + vic_vi] >= 0) {
                    dst_vram = best.slot;
                    dst_vi = vr_off + best_vi;
                    do_excl_d2h_demote = true;
                }
            } else {
                const int32_t vic_e = (best_vi >= 0) ? vram_owner[best.slot] : -1;
                const bool vic_has_ram = (vic_e < 0) || (ram_slot[best.owner_base + vic_e] >= 0);
                // Cache-preservation invariant (disjoint variable-rate pools): when a disjoint
                // non-exclusive RAM tier for this rate bucket and a bypass ring are present, never
                // promote a miss by evicting a VRAM-only expert to NVMe; stream through bypass
                // instead so VRAM + RAM remain 100% NVMe-free when they fit. Inclusive and
                // fixed-rate pools retain their own exclusive/LRU paths.
                const bool can_evict_vram = (!varrate_disjoint) || (rr_cap == 0) || (bypass_cap == 0) || vic_has_ram;
                const bool want_promote = (vr_cap > 0) && (tile_start < 0) && can_evict_vram && (
                    use_window ? window.improves(e, best_vv) : (bypass_cap == 0 || eviction.admit(e, decayed_admission))
                );
                if (best_vi >= 0 && tile_start < 0 && (want_promote || best_vv == 0ULL)) {
                    dst_vram = best.slot;
                    dst_vi = vr_off + best_vi;
                }
            }
            if (dst_vram < 0 && bypass_cap > 0) {
                // Pass A: prefer expired (< step_clock) and completed bypass slots.
                for (int64_t try_i = 0; try_i < bypass_cap; ++try_i) {
                    int32_t cand = static_cast<int32_t>(bypass_base + (dir_meta[8]++ % bypass_cap));
                    if (vram_pin_step[cand] >= step_clock) continue;
                    int32_t cs = vram_slot_comp[cand];
                    if (cs >= 0) {
                        if (!slot_group_done(comp, comp_slots, cs, read_n_cmds(vram_slot_n_cmds, cand), vram_slot_cookie[cand], is_dev)) {
                            continue;
                        }
                        vram_slot_comp[cand] = -1;
                        if (vram_slot_n_cmds != nullptr) vram_slot_n_cmds[cand] = 0;
                    }
                    dst_vram = cand;
                    is_bypass = true;
                    break;
                }
                // Pass B: reclaim a completed future-pinned slot or unconsumed predictor bypass slot
                // (`vram_pin_step == step_clock && vram_last_use != step_clock`), while strictly
                // protecting bypass slots actively bound or demanded in this step (`vram_last_use == step_clock`).
                if (dst_vram < 0) {
                    for (int64_t try_i = 0; try_i < bypass_cap; ++try_i) {
                        int32_t cand = static_cast<int32_t>(bypass_base + (dir_meta[8]++ % bypass_cap));
                        if (vram_pin_step[cand] == step_clock && vram_last_use[cand] == step_clock) continue;
                        int32_t cs = vram_slot_comp[cand];
                        if (cs >= 0) {
                            if (!slot_group_done(comp, comp_slots, cs, read_n_cmds(vram_slot_n_cmds, cand), vram_slot_cookie[cand], is_dev)) {
                                continue;
                            }
                            vram_slot_comp[cand] = -1;
                            if (vram_slot_n_cmds != nullptr) vram_slot_n_cmds[cand] = 0;
                        }
                        dst_vram = cand;
                        is_bypass = true;
                        break;
                    }
                }
                // Pass C: rare fallback if every reclaimable bypass slot is simultaneously in-flight.
                if (dst_vram < 0) {
                    if (s_tail > s_start_tail) {
                        commit_ring_tail(hdr, ring_cap, s_tail);
                        s_start_tail = s_tail;
                    }
                    for (int64_t try_i = 0; try_i < bypass_cap; ++try_i) {
                        int32_t cand = static_cast<int32_t>(bypass_base + (dir_meta[8]++ % bypass_cap));
                        if (vram_pin_step[cand] == step_clock && vram_last_use[cand] == step_clock) continue;
                        int32_t cs = vram_slot_comp[cand];
                        if (cs >= 0) {
                            if (!wait_cookie_group(
                                    hdr, comp, comp_slots, static_cast<uint32_t>(cs),
                                    read_n_cmds(vram_slot_n_cmds, cand), vram_slot_cookie[cand], is_dev)) {
                                continue;
                            }
                            vram_slot_comp[cand] = -1;
                            if (vram_slot_n_cmds != nullptr) vram_slot_n_cmds[cand] = 0;
                        }
                        dst_vram = cand;
                        is_bypass = true;
                        break;
                    }
                }
            }
            if (!use_window && dst_vram < 0 && best_vi >= 0) {
                dst_vram = best.slot;
                dst_vi = vr_off + best_vi;
                is_bypass = false;
            }
            if (!shared && !draft && !use_window && dst_vram < 0 && vr_cap > 0) {
                for (int i = 0; i < vr_cap; ++i) {
                    int32_t s = static_cast<int32_t>(vr_base + i);
                    if (vram_pin_step[s] == step_clock) continue;
                    int32_t cs = vram_slot_comp[s];
                    if (cs >= 0 && !slot_group_done(comp, comp_slots, cs, read_n_cmds(vram_slot_n_cmds, s), vram_slot_cookie[s], is_dev)) {
                        continue;
                    }
                    vram_slot_comp[s] = -1;
                    if (vram_slot_n_cmds != nullptr) vram_slot_n_cmds[s] = 0;
                    dst_vram = s;
                    dst_vi = vr_off + i;
                    is_bypass = false;
                    break;
                }
            }

            uint32_t cslot = 0;
            uint64_t cookie = 0;
            uint8_t n_cmds = 1;
            int32_t rslot = rslot_cur;
            int32_t new_rslot = -1;
            bool submitted = false;
            if (slabs.begin && (rslot < 0 || ram_owner[rslot] != e || ram_inflight_slot[idx] >= 0)) {
                dst_vram = -1;
            }
            if (dst_vram >= 0 && comp_slot_expected == nullptr) {
                const uint32_t half_comp = comp_slots >> 1;
                const uint32_t need_comp = (rslot >= 0)
                    ? 1u
                    : static_cast<uint32_t>(canonical_disk_cmds(atom_cfg));
                if (s_demand_slots_used + need_comp > half_comp) {
                    if (s_tail > s_start_tail) {
                        commit_ring_tail(hdr, ring_cap, s_tail);
                        s_start_tail = s_tail;
                    }
                    bool drain_ok = true;
                    for (int dm = s_demand_drain_start; dm < m; ++dm) {
                        int du = s_miss_u[dm];
                        int32_t dcs = wait_comp_slots[du];
                        if (dcs < 0) continue;
                        if (!wait_cookie_group(
                                hdr, comp, comp_slots, static_cast<uint32_t>(dcs),
                                read_n_cmds(wait_n_cmds, du), wait_cookies[du], is_dev)) {
                            int de = s_active_e[du];
                            invalidate_failed_transfer(
                                vram_slot, ram_slot, inflight_slot, inflight_is_bypass,
                                ram_inflight_slot, ram_inflight_comp,
                                vram_owner, ram_owner, inflight_n_cmds, ram_inflight_n_cmds,
                                gather_src_slots, du, de, layer * E + de, dcs);
                            drain_ok = false;
                            break;
                        }
                    }
                    if (!drain_ok) {
                        dst_vram = -1;
                    } else {
                        s_demand_slots_used = 0;
                        s_demand_drain_start = m;
                    }
                }
            }
            if (dst_vram >= 0) {
                if (rslot >= 0) {
                    submitted = submit_expert_host_to_dev(
                        hdr, ring_cap, comp, comp_slots, is_dev, comp_slot_expected,
                        s_tail, s_cached_head, dir_meta, atom_cfg,
                        idx, rslot, dst_vram, slab_bytes, PRIO_DEMAND, epoch, true,
                        ram_slot_format, vram_slot_needs_unpack, cslot, cookie, n_cmds,
                        vram_slot_byte_off, ram_slot_byte_off, expert_rate_all, rate_bytes,
                        split_gate && shared && m + 1 == M && M > 1);
                    if (submitted && split_gate && n_cmds == 2) split_gate[u] = 1;
                } else {
                    if (best_ri >= 0 && tile_start < 0 && (!exclusive_ram || is_bypass)) {
                        new_rslot = static_cast<int32_t>(rr_base + best_ri);
                    }
                    submitted = submit_expert_disk_to_dev(
                        hdr, ring_cap, comp, comp_slots, is_dev, comp_slot_expected,
                        s_tail, s_cached_head, dir_meta, atom_cfg,
                        idx, dst_vram, new_rslot, slab_bytes, PRIO_DEMAND, epoch, true,
                        vram_slot_needs_unpack, ram_slot_format, cslot, cookie, n_cmds,
                        vram_slot_byte_off, ram_slot_byte_off, expert_rate_all, rate_bytes);
                }
            }

            if (!submitted) {
                gather_src_slots[u] = -1;
                wait_comp_slots[u] = -1;
                wait_cookies[u] = 0;
                if (wait_n_cmds != nullptr) wait_n_cmds[u] = 0;
            } else {
                // Let the copy engine start while this block reserves the remaining slabs.
                if (short_demand && shared && m == 0 && M > 1) {
                    commit_ring_tail(hdr, ring_cap, s_tail);
                    s_start_tail = s_tail;
                }
                s_demand_slots_used += static_cast<uint32_t>(n_cmds);
                if (!is_bypass) {
                    if (dst_vi >= 0) s_vscore[dst_vi] = UINT64_MAX;
                    if (shared) {
                        const int old = victim.owner;
                        if (old >= 0) {
                            atomicExch(vram_slot + old, -1);
                            eviction.relative_to(0).record_demand(old);
                            admit_score[old] = ADMIT_THRESHOLD;
                        }
                        vram_owner[dst_vram] = e;
                        admit_score[idx] = ADMIT_THRESHOLD;
                        // Kept misses hold their place in the list, which breaks ties between equal counts.
                        if (saved && misses) misses->record({step_clock, -1, 0.0f});
                    } else if (do_excl_d2h_demote) {
                        vram_owner[dst_vram] = e;
                        admit_score[idx] = ADMIT_THRESHOLD;
                    } else {
                        const int owner_base = best.owner_base;
                        const int old_e = VramCandidate{dst_vram, owner_base}.replace(
                            idx, vram_owner, vram_slot, inflight_slot, inflight_is_bypass, inflight_n_cmds);
                        if (old_e >= 0) {
                            eviction.relative_to(owner_base).record_demand(old_e);
                            admit_score[owner_base + old_e] = exclusive_ram ? 0 : ADMIT_THRESHOLD;
                        }
                        admit_score[idx] = ADMIT_THRESHOLD;
                    }
                } else {
                    int32_t old_idx = vram_owner[dst_vram];
                    if (old_idx >= 0) {
                        if (copies && copies[old_idx].slot == dst_vram) {
                            copies[old_idx].cookie = 0;
                        }
                        if (inflight_slot[old_idx] == dst_vram && inflight_is_bypass[old_idx] == 1) {
                            inflight_slot[old_idx] = -1;
                            inflight_is_bypass[old_idx] = 0;
                            if (inflight_n_cmds != nullptr) inflight_n_cmds[old_idx] = 0;
                        }
                    }
                    vram_owner[dst_vram] = idx;
                    if (shared) {
                        copies[idx] = {cookie, step_clock, uint64_t(dir_meta[8] - 1), dst_vram,
                                       int16_t(rbs.erate), reuse_bypass_slots};
                    }
                    if (shared && misses) misses->record({step_clock, idx, eviction.faded(e)});
                    if (exclusive_ram && rslot_cur < 0 && tile_start < 0) {
                        admit_score[idx] = 1;
                    }
                }

                if (slabs.begin) {
                    slabs.generation[dst_vram] = cookie;
                    if (!is_bypass) slabs.owner_base[dst_vram] = idx;
                }
                vram_pin_step[dst_vram] = draft && !is_bypass
                    ? draft_pin_until(step_clock, sweep.layers, s_vcap, pinned_count, u) : step_clock;
                vram_last_use[dst_vram] = step_clock;

                if (rslot >= 0) {
                    if (exclusive_ram && !is_bypass) {
                        ram_slot[idx] = -1;
                        ram_owner[rslot] = -1;
                        ram_last_use[rslot] = 0;
                    } else {
                        ram_last_use[rslot] = step_clock;
                    }
                    ram_slot_comp[rslot] = static_cast<int32_t>(cslot);
                    ram_slot_cookie[rslot] = cookie;
                    if (ram_slot_n_cmds != nullptr) ram_slot_n_cmds[rslot] = n_cmds;
                    if (rslot >= rbase && rslot < rbase + rcap) {
                        s_rscore[rslot - rbase] = UINT64_MAX;
                    }
                    dir_meta[14] += 1;
                } else {
                    if (new_rslot >= 0) {
                        s_rscore[rr_off + best_ri] = UINT64_MAX;
                        int32_t old_re = ram_owner[new_rslot];
                        if (old_re >= 0) {
                            int old_ridx = layer * E + old_re;
                            if (ram_slot[old_ridx] == new_rslot) ram_slot[old_ridx] = -1;
                            if (ram_inflight_slot[old_ridx] == new_rslot) {
                                ram_inflight_slot[old_ridx] = -1;
                                if (ram_inflight_n_cmds != nullptr) ram_inflight_n_cmds[old_ridx] = 0;
                            }
                        }
                        ram_owner[new_rslot] = e;
                        ram_last_use[new_rslot] = step_clock;
                        ram_slot_comp[new_rslot] = static_cast<int32_t>(cslot);
                        ram_slot_cookie[new_rslot] = cookie;
                        if (ram_slot_n_cmds != nullptr) ram_slot_n_cmds[new_rslot] = n_cmds;
                        ram_inflight_slot[idx] = new_rslot;
                        ram_inflight_comp[idx] = static_cast<int32_t>(cslot);
                        ram_inflight_cookie[idx] = cookie;
                        if (ram_inflight_n_cmds != nullptr) ram_inflight_n_cmds[idx] = n_cmds;
                    }
                    dir_meta[15] += 1;
                }

                vram_slot_comp[dst_vram] = static_cast<int32_t>(cslot);
                vram_slot_cookie[dst_vram] = cookie;
                if (vram_slot_n_cmds != nullptr) vram_slot_n_cmds[dst_vram] = n_cmds;
                inflight_slot[idx] = dst_vram;
                inflight_is_bypass[idx] = is_bypass ? 1 : 0;
                inflight_comp[idx] = static_cast<int32_t>(cslot);
                inflight_cookie[idx] = cookie;
                if (inflight_n_cmds != nullptr) inflight_n_cmds[idx] = n_cmds;
                gather_src_slots[u] = dst_vram;
                wait_comp_slots[u] = static_cast<int32_t>(cslot);
                wait_cookies[u] = cookie;
                if (wait_n_cmds != nullptr) wait_n_cmds[u] = n_cmds;

                if (do_excl_d2h_demote && !is_bypass) {
                    int32_t vic_vram = static_cast<int32_t>(vr_base + vic_vi);
                    int32_t dst_ram = static_cast<int32_t>(rr_base + best_ri);
                    int32_t old_e = vram_owner[vic_vram];
                    if (old_e >= 0) {
                        int old_idx = layer * E + old_e;
                        uint32_t d2h_cslot = 0;
                        uint64_t d2h_cookie = 0;
                        uint8_t d2h_ncmds = 1;
                        if (submit_expert_dev_to_host(
                                hdr, ring_cap, comp, comp_slots, is_dev, comp_slot_expected,
                                s_tail, s_cached_head, dir_meta, atom_cfg,
                                old_idx, vic_vram, dst_ram, slab_bytes, PRIO_WARM, epoch, true,
                                vram_slot_needs_unpack, ram_slot_format, d2h_cslot, d2h_cookie, d2h_ncmds,
                                vram_slot_byte_off, ram_slot_byte_off, expert_rate_all, rate_bytes)) {
                            s_vscore[vr_off + vic_vi] = UINT64_MAX;
                            s_rscore[rr_off + best_ri] = UINT64_MAX;
                            if (vram_slot[old_idx] == vic_vram) vram_slot[old_idx] = -1;
                            if (inflight_slot[old_idx] == vic_vram) {
                                inflight_slot[old_idx] = -1;
                                inflight_is_bypass[old_idx] = 0;
                                if (inflight_n_cmds != nullptr) inflight_n_cmds[old_idx] = 0;
                            }
                            eviction.record_demand(old_e);
                            admit_score[old_idx] = 0;
                            vram_owner[vic_vram] = -1;
                            vram_last_use[vic_vram] = 0;
                            vram_slot_comp[vic_vram] = static_cast<int32_t>(d2h_cslot);
                            vram_slot_cookie[vic_vram] = d2h_cookie;
                            if (vram_slot_n_cmds != nullptr) vram_slot_n_cmds[vic_vram] = d2h_ncmds;

                            int32_t old_re = ram_owner[dst_ram];
                            if (old_re >= 0) {
                                int old_ridx = layer * E + old_re;
                                if (ram_slot[old_ridx] == dst_ram) ram_slot[old_ridx] = -1;
                                if (ram_inflight_slot[old_ridx] == dst_ram) {
                                    ram_inflight_slot[old_ridx] = -1;
                                    if (ram_inflight_n_cmds != nullptr) ram_inflight_n_cmds[old_ridx] = 0;
                                }
                            }
                            ram_owner[dst_ram] = old_e;
                            ram_last_use[dst_ram] = step_clock;
                            ram_slot_comp[dst_ram] = static_cast<int32_t>(d2h_cslot);
                            ram_slot_cookie[dst_ram] = d2h_cookie;
                            if (ram_slot_n_cmds != nullptr) ram_slot_n_cmds[dst_ram] = d2h_ncmds;
                            ram_inflight_slot[old_idx] = dst_ram;
                            ram_inflight_comp[old_idx] = static_cast<int32_t>(d2h_cslot);
                            ram_inflight_cookie[old_idx] = d2h_cookie;
                            if (ram_inflight_n_cmds != nullptr) ram_inflight_n_cmds[old_idx] = d2h_ncmds;
                        }
                    }
                }
            }
        }
        __syncthreads();
    }

    if (tid == 0 && s_tail > s_start_tail) {
        commit_ring_tail(hdr, ring_cap, s_tail);
    }
    }  // if (M > 0)

    if (wait_inline != 0) {
        __syncthreads();
        for (int u = tid; u < U; u += 256) {
            int32_t cs = wait_comp_slots[u];
            if (cs < 0) continue;
            if (!wait_cookie_group(
                    hdr, comp, comp_slots, static_cast<uint32_t>(cs),
                    read_n_cmds(wait_n_cmds, u), wait_cookies[u], is_dev)) {
                int e = s_active_e[u];
                invalidate_failed_transfer(
                    vram_slot, ram_slot, inflight_slot, inflight_is_bypass,
                    ram_inflight_slot, ram_inflight_comp,
                    vram_owner, ram_owner, inflight_n_cmds, ram_inflight_n_cmds,
                    gather_src_slots, u, e, layer * E + e, cs);
                continue;
            }
            int e = s_active_e[u];
            int idx = layer * E + e;
            int32_t s = inflight_slot[idx];
            if (s >= 0) {
                if (inflight_is_bypass[idx] == 0) {
                    vram_slot[idx] = s;
                    if (dir_meta[META_HEADER + 4 * layer] >= 0) vram_owner[s] = e;
                } else {
                    if (vram_owner[s] == idx) vram_owner[s] = -1;
                }
                vram_slot_comp[s] = -1;
                if (vram_slot_n_cmds != nullptr) vram_slot_n_cmds[s] = 0;
                inflight_slot[idx] = -1;
                inflight_is_bypass[idx] = 0;
                if (inflight_n_cmds != nullptr) inflight_n_cmds[idx] = 0;
            }
            int32_t rs = ram_inflight_slot[idx];
            if (rs >= 0 && ram_inflight_comp[idx] == cs) {
                ram_slot[idx] = rs;
                ram_owner[rs] = e;
                ram_slot_comp[rs] = -1;
                if (ram_slot_n_cmds != nullptr) ram_slot_n_cmds[rs] = 0;
                ram_inflight_slot[idx] = -1;
                if (ram_inflight_n_cmds != nullptr) ram_inflight_n_cmds[idx] = 0;
            } else {
                int32_t rhit = ram_slot[idx];
                if (rhit >= 0 && ram_slot_comp[rhit] == cs) {
                    ram_slot_comp[rhit] = -1;
                    if (ram_slot_n_cmds != nullptr) ram_slot_n_cmds[rhit] = 0;
                }
            }
        }
    }
}

// ==================== Kernel 4: Wait on Pending Demand Cookies & Coalesced 188-SM uint4 Gather / Unpack ====================

__global__ void tiered_moe_wait_kernel(
    uint8_t* control_raw,
    uint64_t* dev_comp,
    const int64_t* dir_meta,
    int32_t* vram_slot,
    int32_t* ram_slot,
    int32_t* inflight_slot,
    int32_t* inflight_is_bypass,
    int32_t* ram_inflight_slot,
    int32_t* ram_inflight_comp,
    int32_t* vram_owner,
    int32_t* vram_slot_comp,
    int32_t* ram_owner,
    int32_t* ram_slot_comp,
    uint8_t* vram_slot_n_cmds,
    uint8_t* ram_slot_n_cmds,
    uint8_t* inflight_n_cmds,
    uint8_t* ram_inflight_n_cmds,
    const int32_t* active_count_ptr,
    const int32_t* active_expert_ids,
    int32_t* gather_src_slots,
    const int32_t* wait_comp_slots,
    const uint64_t* wait_cookies,
    const uint8_t* wait_n_cmds,
    int layer, int E, RateSlabs slabs = {}
) {
    if (blockIdx.x != 0) return;
    if (dir_meta[0] == 0 || dir_meta[12] != 0) return;

    const int U = *active_count_ptr;
    const int tid = threadIdx.x;
    if (tid >= U) return;

    auto* hdr = reinterpret_cast<ControlHeader*>(control_raw);
    const bool is_dev = is_dev_completions(hdr, dev_comp);
    uint64_t* comp = completions_ptr(hdr, dev_comp);
    const uint32_t comp_slots = hdr->completion_slots;
    for (int u = tid; u < U; u += blockDim.x) {
        int32_t cs = wait_comp_slots[u];
        if (cs < 0) continue;
        int e = active_expert_ids[u];
        int idx = layer * E + e;
        if (slabs.begin) {
            const int s = gather_src_slots[u];
            if (s < 0 || inflight_slot[idx] != s || vram_slot_comp[s] != cs ||
                !slabs.owns(s, idx, wait_cookies[u], inflight_is_bypass[idx], vram_owner[s])) {
                gather_src_slots[u] = -1;
                continue;
            }
        }
        if (!wait_cookie_group(
                hdr, comp, comp_slots, static_cast<uint32_t>(cs),
                read_n_cmds(wait_n_cmds, u), wait_cookies[u], is_dev)) {
            if (slabs.begin) {
                const int s = gather_src_slots[u];
                slabs.owner_base[s] = -1;
                vram_slot_comp[s] = -1;
                if (vram_slot_n_cmds) vram_slot_n_cmds[s] = 0;
                if (ram_slot[idx] >= 0) ram_slot_comp[ram_slot[idx]] = -1;
            }
            invalidate_failed_transfer(
                vram_slot, ram_slot, inflight_slot, inflight_is_bypass,
                ram_inflight_slot, ram_inflight_comp,
                vram_owner, ram_owner, inflight_n_cmds, ram_inflight_n_cmds,
                gather_src_slots, u, e, idx, cs);
            continue;
        }
        int32_t s = inflight_slot[idx];
        if (s >= 0) {
            if (inflight_is_bypass[idx] == 0) {
                vram_slot[idx] = s;
                if (dir_meta[META_HEADER + 4 * layer] >= 0) vram_owner[s] = e;
            } else {
                if (vram_owner[s] == idx) vram_owner[s] = -1;
            }
            vram_slot_comp[s] = -1;
            if (vram_slot_n_cmds != nullptr) vram_slot_n_cmds[s] = 0;
            inflight_slot[idx] = -1;
            inflight_is_bypass[idx] = 0;
            if (inflight_n_cmds != nullptr) inflight_n_cmds[idx] = 0;
        }
        int32_t rs = ram_inflight_slot[idx];
        if (rs >= 0 && ram_inflight_comp[idx] == cs) {
            ram_slot[idx] = rs;
            ram_owner[rs] = e;
            ram_slot_comp[rs] = -1;
            if (ram_slot_n_cmds != nullptr) ram_slot_n_cmds[rs] = 0;
            ram_inflight_slot[idx] = -1;
            if (ram_inflight_n_cmds != nullptr) ram_inflight_n_cmds[idx] = 0;
        } else {
            int32_t rhit = ram_slot[idx];
            if (rhit >= 0 && ram_slot_comp[rhit] == cs) {
                ram_slot_comp[rhit] = -1;
                if (ram_slot_n_cmds != nullptr) ram_slot_n_cmds[rhit] = 0;
            }
        }
    }
}

// 188-SM coalesced 16-byte (uint4) copy from DEVICE_POOL slots into shared contiguous b12x staging buffers.
// Zero int64 divisions and zero inner-loop branches for full GDDR7 saturation (~1.6 TB/s).
__global__ void tiered_moe_gather_kernel(
    const uint8_t* __restrict__ device_pool,
    const int32_t* __restrict__ active_count_ptr,
    const int32_t* __restrict__ active_expert_ids,
    const int32_t* __restrict__ gather_src_slots,
    uint8_t* __restrict__ stg_w1,
    uint8_t* __restrict__ stg_w2,
    uint8_t* __restrict__ stg_w1s,
    uint8_t* __restrict__ stg_w2s,
    float* __restrict__ stg_a1g,
    float* __restrict__ stg_w1a,
    float* __restrict__ stg_a2g,
    float* __restrict__ stg_w2a,
    const float* __restrict__ layer_a1g,
    const float* __restrict__ layer_w1a,
    const float* __restrict__ layer_a2g,
    const float* __restrict__ layer_w2a,
    int64_t slab_bytes,
    int64_t b_w1, int64_t b_w2, int64_t b_w1s, int64_t b_w2s,
    const int64_t* slot_offsets, const uint4* scales1, const uint4* scales2, int local_experts, int capacity
) {
    // Masked rows map to local ID zero. Never interpret stale bypass bytes as W4A8 on an empty wave.
    const bool empty = slot_offsets && *active_count_ptr == 0;
    const int U = empty ? 1 : *active_count_ptr;
    if (slot_offsets && U > capacity) __trap();
    if (U <= 0) return;

    // Copy per-expert FP32 scales on block 0; zero failed entries (`gather_src_slots[u] < 0`).
    if (blockIdx.x == 0) {
        for (int u = threadIdx.x; u < U; u += blockDim.x) {
            if (empty || gather_src_slots[u] < 0) {
                stg_a1g[u] = 0.0f;
                stg_w1a[u] = 0.0f;
                stg_a2g[u] = 0.0f;
                stg_w2a[u] = 0.0f;
            } else {
                int e = active_expert_ids[u];
                if (slot_offsets) e %= local_experts;
                stg_a1g[u] = layer_a1g[e];
                stg_w1a[u] = layer_w1a[e];
                stg_a2g[u] = layer_a2g[e];
                stg_w2a[u] = layer_w2a[e];
            }
        }
    }

    const int64_t v_w1 = b_w1 >> 4;
    const int64_t v_w2 = b_w2 >> 4;
    const int64_t v_w1s = b_w1s >> 4;
    const int64_t v_w2s = b_w2s >> 4;
    const int64_t off_w2 = v_w1;
    const int64_t off_w1s = v_w1 + v_w2;
    const int64_t off_w2s = off_w1s + v_w1s;

    uint4* dst_w1 = reinterpret_cast<uint4*>(stg_w1);
    uint4* dst_w2 = reinterpret_cast<uint4*>(stg_w2);
    uint4* dst_w1s = reinterpret_cast<uint4*>(stg_w1s);
    uint4* dst_w2s = reinterpret_cast<uint4*>(stg_w2s);

    const int tiles_per_exp = max(1, (static_cast<int>(gridDim.x) + U - 1) / U);
    const int total_tiles = U * tiles_per_exp;
    const int64_t stride = static_cast<int64_t>(tiles_per_exp) * blockDim.x;

    for (int tile_id = blockIdx.x; tile_id < total_tiles; tile_id += gridDim.x) {
        const int u = tile_id / tiles_per_exp;
        const int sub = tile_id - u * tiles_per_exp;
        const int64_t start = static_cast<int64_t>(sub) * blockDim.x + threadIdx.x;
        const int32_t src_slot = empty ? -1 : gather_src_slots[u];
        if (src_slot < 0) {
            const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
            uint4* d1 = dst_w1 + static_cast<int64_t>(u) * v_w1;
            for (int64_t i = start; i < v_w1; i += stride) d1[i] = zero4;
            uint4* d2 = dst_w2 + static_cast<int64_t>(u) * v_w2;
            for (int64_t i = start; i < v_w2; i += stride) d2[i] = zero4;
            uint4* d1s = dst_w1s + static_cast<int64_t>(u) * v_w1s;
            for (int64_t i = start; i < v_w1s; i += stride) d1s[i] = zero4;
            uint4* d2s = dst_w2s + static_cast<int64_t>(u) * v_w2s;
            for (int64_t i = start; i < v_w2s; i += stride) d2s[i] = zero4;
            continue;
        }
        const uint4* src = reinterpret_cast<const uint4*>(
            device_pool + (slot_offsets ? slot_offsets[src_slot] : static_cast<int64_t>(src_slot) * slab_bytes));

        uint4* d1 = dst_w1 + static_cast<int64_t>(u) * v_w1;
        for (int64_t i = start; i < v_w1; i += stride) d1[i] = __ldg(src + i);

        const uint4* s2 = src + off_w2;
        uint4* d2 = dst_w2 + static_cast<int64_t>(u) * v_w2;
        for (int64_t i = start; i < v_w2; i += stride) d2[i] = __ldg(s2 + i);

        const int local = slot_offsets ? active_expert_ids[u] % local_experts : 0;
        const uint4* s1s = slot_offsets ? scales1 + local * v_w1s : src + off_w1s;
        uint4* d1s = dst_w1s + static_cast<int64_t>(u) * v_w1s;
        for (int64_t i = start; i < v_w1s; i += stride) d1s[i] = __ldg(s1s + i);

        const uint4* s2s = slot_offsets ? scales2 + local * v_w2s : src + off_w2s;
        uint4* d2s = dst_w2s + static_cast<int64_t>(u) * v_w2s;
        for (int64_t i = start; i < v_w2s; i += stride) d2s[i] = __ldg(s2s + i);
    }
}

// Fused canonical gather-or-unpack kernel: VRAM hits run the coalesced uint4 gather loop;
// misses (`vram_slot_needs_unpack[src_slot] != 0`) unpack raw MXFP4 atoms directly into
// `stg_w1[u]`/`stg_w2[u]` and copy SFB into `stg_w1s[u]`/`stg_w2s[u]` with zero redundant copy.
__global__ void tiered_moe_gather_or_unpack_w4a8_kernel(
    const int64_t* __restrict__ dir_meta,
    const uint8_t* __restrict__ device_pool,
    const uint8_t* __restrict__ vram_slot_needs_unpack,
    const int32_t* __restrict__ active_count_ptr,
    const int32_t* __restrict__ active_expert_ids,
    const int32_t* __restrict__ gather_src_slots,
    uint8_t* __restrict__ stg_w1,
    uint8_t* __restrict__ stg_w2,
    uint8_t* __restrict__ stg_w1s,
    uint8_t* __restrict__ stg_w2s,
    float* __restrict__ stg_a1g,
    float* __restrict__ stg_w1a,
    float* __restrict__ stg_a2g,
    float* __restrict__ stg_w2a,
    const float* __restrict__ layer_a1g,
    const float* __restrict__ layer_w1a,
    const float* __restrict__ layer_a2g,
    const float* __restrict__ layer_w2a,
    int64_t slab_bytes,
    int64_t b_w1, int64_t b_w2, int64_t b_w1s, int64_t b_w2s,
    CanonicalAtomConfig atom_cfg,
    int32_t hidden_size,
    int32_t i_atom,
    int32_t n64_repack,
    int32_t canonical_presplit
) {
    const int U = *active_count_ptr;
    if (U <= 0) return;

    if (blockIdx.x == 0) {
        for (int u = threadIdx.x; u < U; u += blockDim.x) {
            if (gather_src_slots[u] < 0) {
                stg_a1g[u] = 0.0f;
                stg_w1a[u] = 0.0f;
                stg_a2g[u] = 0.0f;
                stg_w2a[u] = 0.0f;
            } else {
                int e = active_expert_ids[u];
                stg_a1g[u] = layer_a1g[e];
                stg_w1a[u] = layer_w1a[e];
                stg_a2g[u] = layer_a2g[e];
                stg_w2a[u] = layer_w2a[e];
            }
        }
    }

    const bool full_res = (dir_meta[12] != 0);
    const int64_t v_w1 = b_w1 >> 4;
    const int64_t v_w2 = b_w2 >> 4;
    const int64_t v_w1s = b_w1s >> 4;
    const int64_t v_w2s = b_w2s >> 4;
    const int64_t off_w2 = v_w1;
    const int64_t off_w1s = v_w1 + v_w2;
    const int64_t off_w2s = off_w1s + v_w1s;
    const int64_t raw_sfb_off_u4 =
        (static_cast<int64_t>(atom_cfg.atoms_per_expert) * static_cast<int64_t>(atom_cfg.atom_bytes)) >> 4;

    uint4* dst_w1 = reinterpret_cast<uint4*>(stg_w1);
    uint4* dst_w2 = reinterpret_cast<uint4*>(stg_w2);
    uint4* dst_w1s = reinterpret_cast<uint4*>(stg_w1s);
    uint4* dst_w2s = reinterpret_cast<uint4*>(stg_w2s);

    const int tiles_per_exp = max(1, (static_cast<int>(gridDim.x) + U - 1) / U);
    const int total_tiles = U * tiles_per_exp;
    const int64_t stride = static_cast<int64_t>(tiles_per_exp) * blockDim.x;

    for (int tile_id = blockIdx.x; tile_id < total_tiles; tile_id += gridDim.x) {
        const int u = tile_id / tiles_per_exp;
        const int sub = tile_id - u * tiles_per_exp;
        const int64_t start = static_cast<int64_t>(sub) * blockDim.x + threadIdx.x;
        const int32_t src_slot = gather_src_slots[u];
        if (src_slot < 0) {
            const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
            uint4* d1 = dst_w1 + static_cast<int64_t>(u) * v_w1;
            for (int64_t i = start; i < v_w1; i += stride) d1[i] = zero4;
            uint4* d2 = dst_w2 + static_cast<int64_t>(u) * v_w2;
            for (int64_t i = start; i < v_w2; i += stride) d2[i] = zero4;
            uint4* d1s = dst_w1s + static_cast<int64_t>(u) * v_w1s;
            for (int64_t i = start; i < v_w1s; i += stride) d1s[i] = zero4;
            uint4* d2s = dst_w2s + static_cast<int64_t>(u) * v_w2s;
            for (int64_t i = start; i < v_w2s; i += stride) d2s[i] = zero4;
            continue;
        }
        const uint8_t* slot_ptr = device_pool + static_cast<int64_t>(src_slot) * slab_bytes;
        const uint4* src = reinterpret_cast<const uint4*>(slot_ptr);
        const bool needs_unpack = (!full_res) && (vram_slot_needs_unpack[src_slot] != 0);

        if (!needs_unpack) {
            uint4* d1 = dst_w1 + static_cast<int64_t>(u) * v_w1;
            for (int64_t i = start; i < v_w1; i += stride) d1[i] = __ldg(src + i);

            const uint4* s2 = src + off_w2;
            uint4* d2 = dst_w2 + static_cast<int64_t>(u) * v_w2;
            for (int64_t i = start; i < v_w2; i += stride) d2[i] = __ldg(s2 + i);

            const uint4* s1s = src + off_w1s;
            uint4* d1s = dst_w1s + static_cast<int64_t>(u) * v_w1s;
            for (int64_t i = start; i < v_w1s; i += stride) d1s[i] = __ldg(s1s + i);

            const uint4* s2s = src + off_w2s;
            uint4* d2s = dst_w2s + static_cast<int64_t>(u) * v_w2s;
            for (int64_t i = start; i < v_w2s; i += stride) d2s[i] = __ldg(s2s + i);
        } else {
            unpack_canonical_w4a8_slot_range(
                slot_ptr,
                stg_w1 + static_cast<int64_t>(u) * b_w1,
                stg_w2 + static_cast<int64_t>(u) * b_w2,
                start, stride,
                atom_cfg.atoms_per_expert, atom_cfg.atom_bytes,
                hidden_size, i_atom, n64_repack, b_w1, b_w2, canonical_presplit);

            const uint4* s1s = src + raw_sfb_off_u4;
            uint4* d1s = dst_w1s + static_cast<int64_t>(u) * v_w1s;
            for (int64_t i = start; i < v_w1s; i += stride) d1s[i] = __ldg(s1s + i);

            const uint4* s2s = src + raw_sfb_off_u4 + v_w1s;
            uint4* d2s = dst_w2s + static_cast<int64_t>(u) * v_w2s;
            for (int64_t i = start; i < v_w2s; i += stride) d2s[i] = __ldg(s2s + i);
        }
    }
}

// Write canonical unpacked w13/w2 from staging back into `device_pool[src_slot]` for miss slots
// so subsequent VRAM hits and DEV_TO_HOST demotions observe canonical b12x W4A8 storage.
__global__ void tiered_moe_writeback_unpacked_kernel(
    const int64_t* __restrict__ dir_meta,
    uint8_t* __restrict__ device_pool,
    const uint8_t* __restrict__ vram_slot_needs_unpack,
    const int32_t* __restrict__ active_count_ptr,
    const int32_t* __restrict__ gather_src_slots,
    const uint8_t* __restrict__ stg_w1,
    const uint8_t* __restrict__ stg_w2,
    int64_t slab_bytes,
    int64_t b_w1,
    int64_t b_w2
) {
    if (dir_meta[0] == 0 || dir_meta[12] != 0) return;
    const int U = *active_count_ptr;
    if (U <= 0) return;

    const int64_t v_w1 = b_w1 >> 4;
    const int64_t v_w2 = b_w2 >> 4;
    const uint4* src_w1 = reinterpret_cast<const uint4*>(stg_w1);
    const uint4* src_w2 = reinterpret_cast<const uint4*>(stg_w2);

    const int tiles_per_exp = max(1, (static_cast<int>(gridDim.x) + U - 1) / U);
    const int total_tiles = U * tiles_per_exp;
    const int64_t stride = static_cast<int64_t>(tiles_per_exp) * blockDim.x;

    for (int tile_id = blockIdx.x; tile_id < total_tiles; tile_id += gridDim.x) {
        const int u = tile_id / tiles_per_exp;
        const int32_t src_slot = gather_src_slots[u];
        if (src_slot < 0 || vram_slot_needs_unpack[src_slot] == 0) continue;

        const int sub = tile_id - u * tiles_per_exp;
        const int64_t start = static_cast<int64_t>(sub) * blockDim.x + threadIdx.x;
        uint4* dst = reinterpret_cast<uint4*>(device_pool + static_cast<int64_t>(src_slot) * slab_bytes);

        const uint4* s1 = src_w1 + static_cast<int64_t>(u) * v_w1;
        for (int64_t i = start; i < v_w1; i += stride) dst[i] = __ldg(s1 + i);

        uint4* dst2 = dst + v_w1;
        const uint4* s2 = src_w2 + static_cast<int64_t>(u) * v_w2;
        for (int64_t i = start; i < v_w2; i += stride) dst2[i] = __ldg(s2 + i);
    }
}

__global__ void tiered_moe_clear_unpacked_flags_kernel(
    const int64_t* __restrict__ dir_meta,
    uint8_t* __restrict__ vram_slot_needs_unpack,
    const int32_t* __restrict__ active_count_ptr,
    const int32_t* __restrict__ gather_src_slots
) {
    if (blockIdx.x != 0) return;
    if (dir_meta[0] == 0 || dir_meta[12] != 0) return;
    const int U = *active_count_ptr;
    for (int u = threadIdx.x; u < U; u += blockDim.x) {
        const int32_t s = gather_src_slots[u];
        if (s >= 0 && vram_slot_needs_unpack[s] != 0) {
            vram_slot_needs_unpack[s] = 0;
        }
    }
}

static void launch_demand_and_remap_impl(
    torch::Tensor control, torch::Tensor dev_comp, torch::Tensor dir_meta,
    torch::Tensor vram_slot, torch::Tensor ram_slot,
    torch::Tensor inflight_slot, torch::Tensor inflight_is_bypass,
    torch::Tensor inflight_comp, torch::Tensor inflight_cookie,
    torch::Tensor ram_inflight_slot, torch::Tensor ram_inflight_comp, torch::Tensor ram_inflight_cookie,
    torch::Tensor admit_score,
    torch::Tensor vram_owner, torch::Tensor vram_last_use, torch::Tensor vram_pin_step,
    torch::Tensor vram_slot_comp, torch::Tensor vram_slot_cookie,
    torch::Tensor ram_owner, torch::Tensor ram_last_use,
    torch::Tensor ram_slot_comp, torch::Tensor ram_slot_cookie,
    torch::Tensor route_ids, torch::Tensor route_weights,
    c10::optional<torch::Tensor> num_valid_tokens,
    torch::Tensor out_local_ids, torch::Tensor out_weights,
    torch::Tensor active_count, torch::Tensor active_expert_ids,
    torch::Tensor gather_src_slots, torch::Tensor wait_comp_slots, torch::Tensor wait_cookies,
    int layer, int E, int S_active, int tile_start, int tile_end, int wait_inline,
    c10::optional<torch::Tensor> vram_slot_n_cmds,
    c10::optional<torch::Tensor> ram_slot_n_cmds,
    c10::optional<torch::Tensor> inflight_n_cmds,
    c10::optional<torch::Tensor> ram_inflight_n_cmds,
    c10::optional<torch::Tensor> ram_slot_format,
    c10::optional<torch::Tensor> vram_slot_needs_unpack,
    c10::optional<torch::Tensor> wait_n_cmds,
    int atoms_per_expert, int64_t atom_bytes, int64_t sfb_bytes,
    c10::optional<torch::Tensor> comp_slot_expected,
    c10::optional<torch::Tensor> vram_slot_byte_off,
    c10::optional<torch::Tensor> ram_slot_byte_off,
    c10::optional<torch::Tensor> expert_rate_all,
    c10::optional<torch::Tensor> rate_bytes,
    int num_rates,
    int direct_p8_mode, bool decayed_admission, c10::optional<torch::Tensor> demand_window,
    c10::optional<torch::Tensor> refill, c10::optional<torch::Tensor> rate_slabs = c10::nullopt,
    c10::optional<torch::Tensor> groups = c10::nullopt, int wave = 0, bool reuse_bypass_slots = false,
    c10::optional<torch::Tensor> l2_misses = c10::nullopt
) {
    CanonicalAtomConfig atom_cfg = make_validated_canonical_atom_config(
        atoms_per_expert, atom_bytes, sfb_bytes, "tiered_moe_demand_and_remap",
        vram_slot_byte_off.has_value() || expert_rate_all.has_value());
    uint64_t* comp_expected_ptr = extract_comp_slot_expected_ptr(
        comp_slot_expected, dev_comp, "tiered_moe_demand_and_remap");
    auto stream = c10::cuda::getCurrentCUDAStream();
    const int stride = history_stride(admit_score, vram_slot.numel());
    TORCH_CHECK(!decayed_admission || stride, "decayed admission requires decayed eviction");
    if (rate_slabs) {
        TORCH_CHECK(stride && !wait_inline && !demand_window && tile_start < 0
                    && num_rates >= 1 && num_rates <= RateSlabs::max_rates
                    && vram_slot_byte_off && ram_slot_byte_off
                    && rate_bytes && rate_bytes->numel() == num_rates
                    && expert_rate_all && expert_rate_all->numel() == stride
                    && vram_slot_needs_unpack && atoms_per_expert <= 1
                    && comp_expected_ptr && (direct_p8_mode || (layer + 1) * E == stride),
                    "cross-layer slabs require direct or draft demand with history and tracked completions");
        TORCH_CHECK(E > 0 && E <= SMEM_CAP && layer >= 0 && (layer + 1) * E <= stride
                    && S_active > 0 && S_active <= MAX_STAGING_SLOTS
                    && (groups || route_ids.numel() <= S_active || E <= S_active)
                    && active_expert_ids.numel() >= S_active && gather_src_slots.numel() >= S_active
                    && wait_comp_slots.numel() >= S_active && wait_cookies.numel() >= S_active
                    && (!wait_n_cmds || wait_n_cmds->numel() >= S_active),
                    "cross-layer demand exceeds active slot capacity");
    }
    RefillRing* passing = nullptr;
    if (refill) {
        TORCH_CHECK(stride && tile_start < 0 && direct_p8_mode && expert_rate_all && vram_slot_needs_unpack,
                    "passing copies require direct TrellisMX with demand history");
        TORCH_CHECK(refill->is_cuda() && refill->device() == vram_slot.device() && refill->is_contiguous()
                    && refill->nbytes() == RefillRing::storage_bytes(rate_slabs.has_value(), vram_slot.numel()),
                    "invalid refill storage");
        passing = reinterpret_cast<RefillRing*>(refill->data_ptr<int64_t>());
    }
    int T_cap = static_cast<int>(route_ids.size(0));
    int top_k = static_cast<int>(route_ids.size(1));
    const int32_t* nv_ptr = num_valid_tokens.has_value() ? num_valid_tokens->data_ptr<int32_t>() : nullptr;
    if (l2_misses) {
        TORCH_CHECK(l2_misses->is_cuda() && l2_misses->device() == route_ids.device() &&
                    l2_misses->is_contiguous() && l2_misses->scalar_type() == at::kInt &&
                    l2_misses->numel() == 2 && !groups && T_cap <= 16,
                    "L2 demand status requires two device int32 words for a short forward");
    }
    if (groups) {
        TORCH_CHECK(direct_p8_mode && tile_start < 0 && !wait_inline && !refill && !demand_window
                    && E == 384 && top_k == 6 && T_cap > 16 && T_cap <= 64
                    && S_active >= 2 && S_active <= MAX_STAGING_SLOTS && !(S_active % 2)
                    && active_expert_ids.numel() >= S_active && wave >= 0 && wave <= (E - 1) / S_active
                    && groups->is_cuda() && groups->device() == route_ids.device()
                    && groups->is_contiguous() && groups->numel() == E + 1,
                    "invalid wide demand");
    } else {
        TORCH_CHECK(!wave, "overflow demand requires route groups");
    }
    uint64_t* history = nullptr;
    if (demand_window.has_value()) {
        const auto& window = *demand_window;
        TORCH_CHECK(window.device() == route_ids.device() && window.is_cuda() && window.is_contiguous()
                    && window.dim() == 2 && layer >= 0 && layer < window.size(0) && window.size(1) == 2 * E + 1
                    && E > 0 && E <= SMEM_CAP && direct_p8_mode && vram_slot_byte_off.has_value(),
                    "demand_window requires contiguous CUDA int64 [layers, 2 * experts + 1] for direct P8");
        history = reinterpret_cast<uint64_t*>(window.data_ptr<int64_t>()) + layer * window.size(1);
    }
    const RateSlabs slabs = RateSlabs::bind(rate_slabs, vram_slot);
    uint8_t* split_gate = nullptr;
    if (slabs.begin && direct_p8_mode && T_cap <= 16 && top_k == 6 && wait_n_cmds
        && wait_n_cmds->dim() == 2 && wait_n_cmds->size(0) == 2
        && wait_n_cmds->size(1) == active_expert_ids.numel()) {
        split_gate = wait_n_cmds->data_ptr<uint8_t>() + active_expert_ids.numel();
    }
    const bool saved = slabs.saved && passing && !groups && T_cap <= 16;
    TORCH_CHECK(!slabs.saved || E == 384, "saved victims require 384 experts per layer");
    if (slabs.begin && direct_p8_mode && !saved) {
        auto* pin = reinterpret_cast<uint64_t*>(vram_pin_step.data_ptr<int64_t>());
        // Demand overwrites active_count after selection.
        auto* candidates = (!groups && T_cap <= 16 && T_cap * top_k <= 128) ? active_count.data_ptr<int32_t>() : nullptr;
        SlabRoutes routes{};
        if (candidates && E == 384 && T_cap * top_k <= S_active) {
            routes = {vram_slot.data_ptr<int32_t>() + layer * E, route_ids.data_ptr<int32_t>(), nv_ptr,
                      layer * E, T_cap, top_k, decayed_admission, candidates};
        } else if (!wave) pin_slab_hits<<<1, 128, 0, stream>>>(
            dir_meta.data_ptr<int64_t>(), vram_slot.data_ptr<int32_t>() + layer * E, pin,
            route_ids.data_ptr<int32_t>(), nv_ptr, T_cap, top_k, E, candidates,
            VramEviction{admit_score.data_ptr<int32_t>(), stride, layer, E, stride / E, 0}, decayed_admission);
        score_slabs<<<(stride + 127) / 128, 128, 0, stream>>>(
            slabs, dir_meta.data_ptr<int64_t>(), admit_score.data_ptr<int32_t>(), stride, num_rates,
            reinterpret_cast<uint64_t*>(vram_last_use.data_ptr<int64_t>()), pin,
            vram_slot_comp.data_ptr<int32_t>(), vram_slot_needs_unpack->data_ptr<uint8_t>(),
            routes.candidates ? nullptr : candidates, routes);
        select_slab_victims<<<num_rates, 256, 0, stream>>>(slabs, dir_meta.data_ptr<int64_t>(), candidates);
    }
    auto demand = groups ? tiered_moe_demand_and_remap_kernel<true> : tiered_moe_demand_and_remap_kernel<false>;
    demand<<<1, 256, 0, stream>>>(
        control.data_ptr<uint8_t>(),
        reinterpret_cast<uint64_t*>(dev_comp.data_ptr<int64_t>()),
        dir_meta.data_ptr<int64_t>(),
        vram_slot.data_ptr<int32_t>(), ram_slot.data_ptr<int32_t>(),
        inflight_slot.data_ptr<int32_t>(), inflight_is_bypass.data_ptr<int32_t>(),
        inflight_comp.data_ptr<int32_t>(), reinterpret_cast<uint64_t*>(inflight_cookie.data_ptr<int64_t>()),
        ram_inflight_slot.data_ptr<int32_t>(), ram_inflight_comp.data_ptr<int32_t>(),
        reinterpret_cast<uint64_t*>(ram_inflight_cookie.data_ptr<int64_t>()),
        admit_score.data_ptr<int32_t>(), stride,
        vram_owner.data_ptr<int32_t>(), reinterpret_cast<uint64_t*>(vram_last_use.data_ptr<int64_t>()),
        reinterpret_cast<uint64_t*>(vram_pin_step.data_ptr<int64_t>()),
        vram_slot_comp.data_ptr<int32_t>(), reinterpret_cast<uint64_t*>(vram_slot_cookie.data_ptr<int64_t>()),
        ram_owner.data_ptr<int32_t>(), reinterpret_cast<uint64_t*>(ram_last_use.data_ptr<int64_t>()),
        ram_slot_comp.data_ptr<int32_t>(), reinterpret_cast<uint64_t*>(ram_slot_cookie.data_ptr<int64_t>()),
        vram_slot_n_cmds.has_value() ? vram_slot_n_cmds->data_ptr<uint8_t>() : nullptr,
        ram_slot_n_cmds.has_value() ? ram_slot_n_cmds->data_ptr<uint8_t>() : nullptr,
        inflight_n_cmds.has_value() ? inflight_n_cmds->data_ptr<uint8_t>() : nullptr,
        ram_inflight_n_cmds.has_value() ? ram_inflight_n_cmds->data_ptr<uint8_t>() : nullptr,
        ram_slot_format.has_value() ? ram_slot_format->data_ptr<uint8_t>() : nullptr,
        vram_slot_needs_unpack.has_value() ? vram_slot_needs_unpack->data_ptr<uint8_t>() : nullptr,
        comp_expected_ptr,
        route_ids.data_ptr<int32_t>(), route_weights.data_ptr<float>(), nv_ptr,
        out_local_ids.data_ptr<int32_t>(), out_weights.data_ptr<float>(),
        active_count.data_ptr<int32_t>(), active_expert_ids.data_ptr<int32_t>(),
        gather_src_slots.data_ptr<int32_t>(), wait_comp_slots.data_ptr<int32_t>(),
        reinterpret_cast<uint64_t*>(wait_cookies.data_ptr<int64_t>()),
        wait_n_cmds.has_value() ? wait_n_cmds->data_ptr<uint8_t>() : nullptr,
        layer, E, T_cap, top_k, S_active, tile_start, tile_end, wait_inline, atom_cfg,
        vram_slot_byte_off.has_value() ? vram_slot_byte_off->data_ptr<int64_t>() : nullptr,
        ram_slot_byte_off.has_value() ? ram_slot_byte_off->data_ptr<int64_t>() : nullptr,
        expert_rate_all.has_value() ? expert_rate_all->data_ptr<int32_t>() : nullptr,
        rate_bytes.has_value() ? rate_bytes->data_ptr<int64_t>() : nullptr,
        num_rates, direct_p8_mode, decayed_admission, history, passing, slabs,
        groups ? groups->data_ptr<int32_t>() : nullptr, wave, split_gate, reuse_bypass_slots,
        l2_misses ? l2_misses->data_ptr<int32_t>() : nullptr);
}

void tiered_moe_demand_and_remap(
    torch::Tensor control, torch::Tensor dev_comp, torch::Tensor dir_meta,
    torch::Tensor vram_slot, torch::Tensor ram_slot,
    torch::Tensor inflight_slot, torch::Tensor inflight_is_bypass,
    torch::Tensor inflight_comp, torch::Tensor inflight_cookie,
    torch::Tensor ram_inflight_slot, torch::Tensor ram_inflight_comp, torch::Tensor ram_inflight_cookie,
    torch::Tensor admit_score,
    torch::Tensor vram_owner, torch::Tensor vram_last_use, torch::Tensor vram_pin_step,
    torch::Tensor vram_slot_comp, torch::Tensor vram_slot_cookie,
    torch::Tensor ram_owner, torch::Tensor ram_last_use,
    torch::Tensor ram_slot_comp, torch::Tensor ram_slot_cookie,
    torch::Tensor route_ids, torch::Tensor route_weights,
    c10::optional<torch::Tensor> num_valid_tokens,
    torch::Tensor out_local_ids, torch::Tensor out_weights,
    torch::Tensor active_count, torch::Tensor active_expert_ids,
    torch::Tensor gather_src_slots, torch::Tensor wait_comp_slots, torch::Tensor wait_cookies,
    int layer, int E, int S_active, int tile_start, int tile_end,
    c10::optional<torch::Tensor> vram_slot_n_cmds,
    c10::optional<torch::Tensor> ram_slot_n_cmds,
    c10::optional<torch::Tensor> inflight_n_cmds,
    c10::optional<torch::Tensor> ram_inflight_n_cmds,
    c10::optional<torch::Tensor> ram_slot_format,
    c10::optional<torch::Tensor> vram_slot_needs_unpack,
    c10::optional<torch::Tensor> wait_n_cmds,
    int atoms_per_expert, int64_t atom_bytes, int64_t sfb_bytes,
    c10::optional<torch::Tensor> comp_slot_expected,
    c10::optional<torch::Tensor> vram_slot_byte_off,
    c10::optional<torch::Tensor> ram_slot_byte_off,
    c10::optional<torch::Tensor> expert_rate_all,
    c10::optional<torch::Tensor> rate_bytes,
    int num_rates,
    int direct_p8_mode, bool decayed_admission, c10::optional<torch::Tensor> demand_window,
    c10::optional<torch::Tensor> refill, c10::optional<torch::Tensor> rate_slabs,
    c10::optional<torch::Tensor> groups, int wave, bool reuse_bypass_slots,
    c10::optional<torch::Tensor> l2_misses
) {
    launch_demand_and_remap_impl(
        control, dev_comp, dir_meta,
        vram_slot, ram_slot,
        inflight_slot, inflight_is_bypass, inflight_comp, inflight_cookie,
        ram_inflight_slot, ram_inflight_comp, ram_inflight_cookie,
        admit_score,
        vram_owner, vram_last_use, vram_pin_step, vram_slot_comp, vram_slot_cookie,
        ram_owner, ram_last_use, ram_slot_comp, ram_slot_cookie,
        route_ids, route_weights, num_valid_tokens,
        out_local_ids, out_weights,
        active_count, active_expert_ids, gather_src_slots, wait_comp_slots, wait_cookies,
        layer, E, S_active, tile_start, tile_end, 0,
        vram_slot_n_cmds, ram_slot_n_cmds, inflight_n_cmds, ram_inflight_n_cmds,
        ram_slot_format, vram_slot_needs_unpack, wait_n_cmds,
        atoms_per_expert, atom_bytes, sfb_bytes, comp_slot_expected,
        vram_slot_byte_off, ram_slot_byte_off, expert_rate_all, rate_bytes, num_rates, direct_p8_mode,
        decayed_admission, demand_window, refill, rate_slabs, groups, wave, reuse_bypass_slots, l2_misses);
}

void tiered_moe_demand_and_wait(
    torch::Tensor control, torch::Tensor dev_comp, torch::Tensor dir_meta,
    torch::Tensor vram_slot, torch::Tensor ram_slot,
    torch::Tensor inflight_slot, torch::Tensor inflight_is_bypass,
    torch::Tensor inflight_comp, torch::Tensor inflight_cookie,
    torch::Tensor ram_inflight_slot, torch::Tensor ram_inflight_comp, torch::Tensor ram_inflight_cookie,
    torch::Tensor admit_score,
    torch::Tensor vram_owner, torch::Tensor vram_last_use, torch::Tensor vram_pin_step,
    torch::Tensor vram_slot_comp, torch::Tensor vram_slot_cookie,
    torch::Tensor ram_owner, torch::Tensor ram_last_use,
    torch::Tensor ram_slot_comp, torch::Tensor ram_slot_cookie,
    torch::Tensor route_ids, torch::Tensor route_weights,
    c10::optional<torch::Tensor> num_valid_tokens,
    torch::Tensor out_local_ids, torch::Tensor out_weights,
    torch::Tensor active_count, torch::Tensor active_expert_ids,
    torch::Tensor gather_src_slots, torch::Tensor wait_comp_slots, torch::Tensor wait_cookies,
    int layer, int E, int S_active, int tile_start, int tile_end,
    c10::optional<torch::Tensor> vram_slot_n_cmds,
    c10::optional<torch::Tensor> ram_slot_n_cmds,
    c10::optional<torch::Tensor> inflight_n_cmds,
    c10::optional<torch::Tensor> ram_inflight_n_cmds,
    c10::optional<torch::Tensor> ram_slot_format,
    c10::optional<torch::Tensor> vram_slot_needs_unpack,
    c10::optional<torch::Tensor> wait_n_cmds,
    int atoms_per_expert, int64_t atom_bytes, int64_t sfb_bytes,
    c10::optional<torch::Tensor> comp_slot_expected, bool decayed_admission
) {
    launch_demand_and_remap_impl(
        control, dev_comp, dir_meta,
        vram_slot, ram_slot,
        inflight_slot, inflight_is_bypass, inflight_comp, inflight_cookie,
        ram_inflight_slot, ram_inflight_comp, ram_inflight_cookie,
        admit_score,
        vram_owner, vram_last_use, vram_pin_step, vram_slot_comp, vram_slot_cookie,
        ram_owner, ram_last_use, ram_slot_comp, ram_slot_cookie,
        route_ids, route_weights, num_valid_tokens,
        out_local_ids, out_weights,
        active_count, active_expert_ids, gather_src_slots, wait_comp_slots, wait_cookies,
        layer, E, S_active, tile_start, tile_end, 1,
        vram_slot_n_cmds, ram_slot_n_cmds, inflight_n_cmds, ram_inflight_n_cmds,
        ram_slot_format, vram_slot_needs_unpack, wait_n_cmds,
        atoms_per_expert, atom_bytes, sfb_bytes, comp_slot_expected,
        c10::nullopt, c10::nullopt, c10::nullopt, c10::nullopt, 1, 0, decayed_admission, c10::nullopt, c10::nullopt);
}

void tiered_moe_wait_and_gather(
    torch::Tensor control, torch::Tensor dev_comp, torch::Tensor dir_meta, torch::Tensor device_pool,
    torch::Tensor vram_slot, torch::Tensor ram_slot,
    torch::Tensor inflight_slot, torch::Tensor inflight_is_bypass,
    torch::Tensor ram_inflight_slot, torch::Tensor ram_inflight_comp,
    torch::Tensor vram_owner, torch::Tensor vram_slot_comp,
    torch::Tensor ram_owner, torch::Tensor ram_slot_comp,
    torch::Tensor active_count, torch::Tensor active_expert_ids,
    torch::Tensor gather_src_slots, torch::Tensor wait_comp_slots, torch::Tensor wait_cookies,
    torch::Tensor stg_w1, torch::Tensor stg_w2, torch::Tensor stg_w1s, torch::Tensor stg_w2s,
    torch::Tensor stg_a1g, torch::Tensor stg_w1a, torch::Tensor stg_a2g, torch::Tensor stg_w2a,
    torch::Tensor layer_a1g, torch::Tensor layer_w1a, torch::Tensor layer_a2g, torch::Tensor layer_w2a,
    int layer, int E, int64_t slab_bytes, int64_t b_w1, int64_t b_w2, int64_t b_w1s, int64_t b_w2s,
    c10::optional<torch::Tensor> vram_slot_n_cmds,
    c10::optional<torch::Tensor> ram_slot_n_cmds,
    c10::optional<torch::Tensor> inflight_n_cmds,
    c10::optional<torch::Tensor> ram_inflight_n_cmds,
    c10::optional<torch::Tensor> vram_slot_needs_unpack,
    c10::optional<torch::Tensor> wait_n_cmds,
    int atoms_per_expert, int64_t atom_bytes, int64_t sfb_bytes,
    int hidden_size, int i_atom, int n64_repack, int canonical_presplit,
    c10::optional<torch::Tensor> slot_offsets,
    c10::optional<torch::Tensor> scales1,
    c10::optional<torch::Tensor> scales2, c10::optional<torch::Tensor> rate_slabs
) {
    TORCH_CHECK(!rate_slabs || slot_offsets, "cross-layer gather requires draft slot offsets");
    // Materialize post-wait kernels before tiered_moe_wait_kernel launches so
    // CUDA lazy module loading cannot serialize against the concurrent host DMA stream.
    static uint64_t gather_loaded_mask = 0;
    int cur_dev = 0;
    if (cudaGetDevice(&cur_dev) == cudaSuccess && cur_dev >= 0 && cur_dev < 64) {
        const uint64_t bit = uint64_t{1} << cur_dev;
        if ((gather_loaded_mask & bit) == 0) {
            cudaFuncAttributes attr{};
            bool ok = (cudaFuncGetAttributes(&attr, tiered_moe_gather_kernel) == cudaSuccess);
            ok = ok && (cudaFuncGetAttributes(&attr, tiered_moe_gather_or_unpack_w4a8_kernel) == cudaSuccess);
            ok = ok && (cudaFuncGetAttributes(&attr, tiered_moe_writeback_unpacked_kernel) == cudaSuccess);
            ok = ok && (cudaFuncGetAttributes(&attr, tiered_moe_clear_unpacked_flags_kernel) == cudaSuccess);
            if (ok) {
                gather_loaded_mask |= bit;
            }
        }
    }
    auto stream = c10::cuda::getCurrentCUDAStream();
    CanonicalAtomConfig atom_cfg = make_validated_canonical_atom_config(
        atoms_per_expert, atom_bytes, sfb_bytes, "tiered_moe_wait_and_gather");
    if (slot_offsets) {
        const int64_t count = layer_a1g.numel();
        const int64_t cap = stg_a1g.numel();
        TORCH_CHECK(!atoms_per_expert && count > 0 && E % count == 0 && cap > 0 &&
                    slot_offsets->numel() >= vram_owner.numel() && b_w1 + b_w2 == slab_bytes &&
                    scales1 && scales2 && scales1->nbytes() == count * b_w1s && scales2->nbytes() == count * b_w2s &&
                    stg_w1.nbytes() == cap * b_w1 && stg_w2.nbytes() == cap * b_w2 &&
                    stg_w1s.nbytes() == cap * b_w1s && stg_w2s.nbytes() == cap * b_w2s,
                    "invalid draft staging or resident scales");
    }
    if (atoms_per_expert > 0) {
        TORCH_CHECK(
            vram_slot_needs_unpack.has_value(),
            "canonical multi-extent wait_and_gather requires vram_slot_needs_unpack");
        validate_canonical_unpack_geometry(
            atoms_per_expert, atom_bytes, sfb_bytes, hidden_size, i_atom, n64_repack, b_w1, b_w2,
            "tiered_moe_wait_and_gather", /*require_inplace_fit=*/true);
        const int64_t expected_slab =
            static_cast<int64_t>(atoms_per_expert) * atom_bytes + sfb_bytes;
        TORCH_CHECK(
            slab_bytes == expected_slab,
            "tiered_moe_wait_and_gather: canonical slab_bytes (", slab_bytes,
            ") != atoms_per_expert * atom_bytes + sfb_bytes (", expected_slab, ")");
        TORCH_CHECK(
            b_w1s >= 0 && b_w2s >= 0 && (b_w1s % 16) == 0 && (b_w2s % 16) == 0
                && b_w1s + b_w2s <= sfb_bytes,
            "tiered_moe_wait_and_gather: SFB bytes (", b_w1s, " + ", b_w2s,
            ") must be non-negative 16-byte multiples within sfb_bytes (", sfb_bytes, ")");
    }
    tiered_moe_wait_kernel<<<1, 256, 0, stream>>>(
        control.data_ptr<uint8_t>(),
        reinterpret_cast<uint64_t*>(dev_comp.data_ptr<int64_t>()),
        dir_meta.data_ptr<int64_t>(),
        vram_slot.data_ptr<int32_t>(), ram_slot.data_ptr<int32_t>(),
        inflight_slot.data_ptr<int32_t>(), inflight_is_bypass.data_ptr<int32_t>(),
        ram_inflight_slot.data_ptr<int32_t>(), ram_inflight_comp.data_ptr<int32_t>(),
        vram_owner.data_ptr<int32_t>(), vram_slot_comp.data_ptr<int32_t>(),
        ram_owner.data_ptr<int32_t>(), ram_slot_comp.data_ptr<int32_t>(),
        vram_slot_n_cmds.has_value() ? vram_slot_n_cmds->data_ptr<uint8_t>() : nullptr,
        ram_slot_n_cmds.has_value() ? ram_slot_n_cmds->data_ptr<uint8_t>() : nullptr,
        inflight_n_cmds.has_value() ? inflight_n_cmds->data_ptr<uint8_t>() : nullptr,
        ram_inflight_n_cmds.has_value() ? ram_inflight_n_cmds->data_ptr<uint8_t>() : nullptr,
        active_count.data_ptr<int32_t>(), active_expert_ids.data_ptr<int32_t>(),
        gather_src_slots.data_ptr<int32_t>(),
        wait_comp_slots.data_ptr<int32_t>(), reinterpret_cast<uint64_t*>(wait_cookies.data_ptr<int64_t>()),
        wait_n_cmds.has_value() ? wait_n_cmds->data_ptr<uint8_t>() : nullptr,
        layer, E, RateSlabs::bind(rate_slabs, vram_slot));

    if (atoms_per_expert <= 0) {
        tiered_moe_gather_kernel<<<752, 256, 0, stream>>>(
            device_pool.data_ptr<uint8_t>(),
            active_count.data_ptr<int32_t>(), active_expert_ids.data_ptr<int32_t>(),
            gather_src_slots.data_ptr<int32_t>(),
            reinterpret_cast<uint8_t*>(stg_w1.data_ptr()), reinterpret_cast<uint8_t*>(stg_w2.data_ptr()),
            reinterpret_cast<uint8_t*>(stg_w1s.data_ptr()), reinterpret_cast<uint8_t*>(stg_w2s.data_ptr()),
            stg_a1g.data_ptr<float>(), stg_w1a.data_ptr<float>(),
            stg_a2g.data_ptr<float>(), stg_w2a.data_ptr<float>(),
            layer_a1g.data_ptr<float>(), layer_w1a.data_ptr<float>(),
            layer_a2g.data_ptr<float>(), layer_w2a.data_ptr<float>(),
            slab_bytes, b_w1, b_w2, b_w1s, b_w2s,
            slot_offsets ? slot_offsets->data_ptr<int64_t>() : nullptr,
            scales1 ? reinterpret_cast<const uint4*>(scales1->data_ptr<int32_t>()) : nullptr,
            scales2 ? reinterpret_cast<const uint4*>(scales2->data_ptr<int32_t>()) : nullptr,
            static_cast<int>(layer_a1g.numel()), static_cast<int>(stg_a1g.numel()));
    } else {
        uint8_t* v_unpk_ptr = vram_slot_needs_unpack->data_ptr<uint8_t>();
        tiered_moe_gather_or_unpack_w4a8_kernel<<<752, 256, 0, stream>>>(
            dir_meta.data_ptr<int64_t>(),
            device_pool.data_ptr<uint8_t>(),
            v_unpk_ptr,
            active_count.data_ptr<int32_t>(), active_expert_ids.data_ptr<int32_t>(),
            gather_src_slots.data_ptr<int32_t>(),
            reinterpret_cast<uint8_t*>(stg_w1.data_ptr()), reinterpret_cast<uint8_t*>(stg_w2.data_ptr()),
            reinterpret_cast<uint8_t*>(stg_w1s.data_ptr()), reinterpret_cast<uint8_t*>(stg_w2s.data_ptr()),
            stg_a1g.data_ptr<float>(), stg_w1a.data_ptr<float>(),
            stg_a2g.data_ptr<float>(), stg_w2a.data_ptr<float>(),
            layer_a1g.data_ptr<float>(), layer_w1a.data_ptr<float>(),
            layer_a2g.data_ptr<float>(), layer_w2a.data_ptr<float>(),
            slab_bytes, b_w1, b_w2, b_w1s, b_w2s,
            atom_cfg, hidden_size, i_atom, n64_repack, canonical_presplit);

        tiered_moe_writeback_unpacked_kernel<<<752, 256, 0, stream>>>(
            dir_meta.data_ptr<int64_t>(),
            device_pool.data_ptr<uint8_t>(),
            v_unpk_ptr,
            active_count.data_ptr<int32_t>(),
            gather_src_slots.data_ptr<int32_t>(),
            reinterpret_cast<const uint8_t*>(stg_w1.data_ptr()),
            reinterpret_cast<const uint8_t*>(stg_w2.data_ptr()),
            slab_bytes, b_w1, b_w2);

        tiered_moe_clear_unpacked_flags_kernel<<<1, 256, 0, stream>>>(
            dir_meta.data_ptr<int64_t>(),
            v_unpk_ptr,
            active_count.data_ptr<int32_t>(),
            gather_src_slots.data_ptr<int32_t>());
    }
}

void tiered_moe_wait_only(
    torch::Tensor control, torch::Tensor dev_comp, torch::Tensor dir_meta,
    torch::Tensor vram_slot, torch::Tensor ram_slot,
    torch::Tensor inflight_slot, torch::Tensor inflight_is_bypass,
    torch::Tensor ram_inflight_slot, torch::Tensor ram_inflight_comp,
    torch::Tensor vram_owner, torch::Tensor vram_slot_comp,
    torch::Tensor ram_owner, torch::Tensor ram_slot_comp,
    torch::Tensor active_count, torch::Tensor active_expert_ids,
    torch::Tensor wait_comp_slots, torch::Tensor wait_cookies,
    int layer, int E,
    c10::optional<torch::Tensor> vram_slot_n_cmds,
    c10::optional<torch::Tensor> ram_slot_n_cmds,
    c10::optional<torch::Tensor> inflight_n_cmds,
    c10::optional<torch::Tensor> ram_inflight_n_cmds,
    c10::optional<torch::Tensor> wait_n_cmds,
    c10::optional<torch::Tensor> gather_src_slots
) {
    auto stream = c10::cuda::getCurrentCUDAStream();
    tiered_moe_wait_kernel<<<1, 256, 0, stream>>>(
        control.data_ptr<uint8_t>(),
        reinterpret_cast<uint64_t*>(dev_comp.data_ptr<int64_t>()),
        dir_meta.data_ptr<int64_t>(),
        vram_slot.data_ptr<int32_t>(), ram_slot.data_ptr<int32_t>(),
        inflight_slot.data_ptr<int32_t>(), inflight_is_bypass.data_ptr<int32_t>(),
        ram_inflight_slot.data_ptr<int32_t>(), ram_inflight_comp.data_ptr<int32_t>(),
        vram_owner.data_ptr<int32_t>(), vram_slot_comp.data_ptr<int32_t>(),
        ram_owner.data_ptr<int32_t>(), ram_slot_comp.data_ptr<int32_t>(),
        vram_slot_n_cmds.has_value() ? vram_slot_n_cmds->data_ptr<uint8_t>() : nullptr,
        ram_slot_n_cmds.has_value() ? ram_slot_n_cmds->data_ptr<uint8_t>() : nullptr,
        inflight_n_cmds.has_value() ? inflight_n_cmds->data_ptr<uint8_t>() : nullptr,
        ram_inflight_n_cmds.has_value() ? ram_inflight_n_cmds->data_ptr<uint8_t>() : nullptr,
        active_count.data_ptr<int32_t>(), active_expert_ids.data_ptr<int32_t>(),
        gather_src_slots.has_value() ? gather_src_slots->data_ptr<int32_t>() : nullptr,
        wait_comp_slots.data_ptr<int32_t>(), reinterpret_cast<uint64_t*>(wait_cookies.data_ptr<int64_t>()),
        wait_n_cmds.has_value() ? wait_n_cmds->data_ptr<uint8_t>() : nullptr,
        layer, E);
}

// Zero-copy TrellisMX P8 wait + 64-bit u32 stream-base pointer binder.
// Waits on any pending DEMAND cookies (single or multi-extent via wait_cookie_group),
// retires inflight directory state, and updates layer_w13_base_upload[2*e + 0/1] &
// layer_w2_base[e] directly to DEVICE_POOL uint32 word offsets.
__global__ void tiered_moe_wait_and_bind_p8_kernel(
    uint8_t* control_raw,
    uint64_t* dev_comp,
    const int64_t* dir_meta,
    int32_t* vram_slot,
    int32_t* ram_slot,
    int32_t* inflight_slot,
    int32_t* inflight_is_bypass,
    int32_t* ram_inflight_slot,
    int32_t* ram_inflight_comp,
    int32_t* vram_owner,
    int32_t* vram_slot_comp,
    int32_t* ram_owner,
    int32_t* ram_slot_comp,
    uint8_t* vram_slot_n_cmds,
    uint8_t* ram_slot_n_cmds,
    uint8_t* inflight_n_cmds,
    uint8_t* ram_inflight_n_cmds,
    const int32_t* active_count_ptr,
    const int32_t* active_expert_ids,
    int32_t* gather_src_slots,
    const int32_t* wait_comp_slots,
    const uint64_t* wait_cookies,
    const uint8_t* wait_n_cmds,
    const int64_t* vram_slot_byte_off,
    const int32_t* expert_rate_all,
    const int64_t* rate_bytes,
    int64_t* layer_w13_base_upload,
    int64_t* layer_w2_base,
    int layer, int E, RateSlabs slabs
) {
    if (blockIdx.x != 0) return;
    const int tid = threadIdx.x;
    if (dir_meta[0] == 0) {
        for (int e = tid; e < E; e += blockDim.x) {
            layer_w13_base_upload[2 * e + 0] = 0;
            layer_w13_base_upload[2 * e + 1] = 0;
            layer_w2_base[e] = 0;
        }
        return;
    }

    const int U = *active_count_ptr;
    if (tid >= U) return;

    const bool full_res = (dir_meta[12] != 0);
    const int64_t slab_bytes = dir_meta[2];
    auto* hdr = reinterpret_cast<ControlHeader*>(control_raw);
    const bool is_dev = full_res ? false : is_dev_completions(hdr, dev_comp);
    uint64_t* comp = full_res ? nullptr : completions_ptr(hdr, dev_comp);
    const uint32_t comp_slots = full_res ? 1u : hdr->completion_slots;

    for (int u = tid; u < U; u += blockDim.x) {
        const int e = active_expert_ids[u];
        const int idx = layer * E + e;
        if (!full_res) {
            int32_t cs = wait_comp_slots[u];
            if (cs >= 0) {
                if (slabs.begin) {
                    const int s = gather_src_slots[u];
                    if (s < 0 || inflight_slot[idx] != s || vram_slot_comp[s] != cs ||
                        !slabs.owns(s, idx, wait_cookies[u], inflight_is_bypass[idx], vram_owner[s])) {
                        gather_src_slots[u] = -1;
                        continue;
                    }
                }
                if (!wait_cookie_group(
                        hdr, comp, comp_slots, static_cast<uint32_t>(cs),
                        read_n_cmds(wait_n_cmds, u), wait_cookies[u], is_dev)) {
                    const int32_t failed_s = inflight_slot[idx];
                    const int32_t failed_rs = ram_inflight_slot[idx];
                    const int32_t failed_rc = ram_inflight_comp[idx];
                    if (slabs.begin) {
                        slabs.owner_base[failed_s] = -1;
                        slabs.copies[idx].cookie = 0;
                    }
                    invalidate_failed_transfer(
                        vram_slot, ram_slot, inflight_slot, inflight_is_bypass,
                        ram_inflight_slot, ram_inflight_comp,
                        vram_owner, ram_owner, inflight_n_cmds, ram_inflight_n_cmds,
                        gather_src_slots, u, e, idx, cs);
                    if (failed_s >= 0 && vram_slot_comp[failed_s] == cs) {
                        vram_slot_comp[failed_s] = -1;
                        if (vram_slot_n_cmds != nullptr) vram_slot_n_cmds[failed_s] = 0;
                    }
                    if (failed_rs >= 0 && failed_rc == cs && ram_slot_comp[failed_rs] == cs) {
                        ram_slot_comp[failed_rs] = -1;
                        if (ram_slot_n_cmds != nullptr) ram_slot_n_cmds[failed_rs] = 0;
                    } else {
                        const int32_t rhit = ram_slot[idx];
                        if (rhit >= 0 && ram_slot_comp[rhit] == cs) {
                            ram_slot_comp[rhit] = -1;
                            if (ram_slot_n_cmds != nullptr) ram_slot_n_cmds[rhit] = 0;
                        }
                    }
                    // Preserve existing bindings on worker abort rather than corrupting to slot 0.
                    continue;
                }
                int32_t s = inflight_slot[idx];
                if (s >= 0) {
                    if (inflight_is_bypass[idx] == 0) {
                        vram_slot[idx] = s;
                        vram_owner[s] = e;
                    } else if (!slabs.begin) {
                        if (vram_owner[s] == idx) vram_owner[s] = -1;
                    }
                    vram_slot_comp[s] = -1;
                    if (vram_slot_n_cmds != nullptr) vram_slot_n_cmds[s] = 0;
                    inflight_slot[idx] = -1;
                    inflight_is_bypass[idx] = 0;
                    if (inflight_n_cmds != nullptr) inflight_n_cmds[idx] = 0;
                }
                int32_t rs = ram_inflight_slot[idx];
                if (rs >= 0 && ram_inflight_comp[idx] == cs) {
                    ram_slot[idx] = rs;
                    ram_owner[rs] = e;
                    ram_slot_comp[rs] = -1;
                    if (ram_slot_n_cmds != nullptr) ram_slot_n_cmds[rs] = 0;
                    ram_inflight_slot[idx] = -1;
                    if (ram_inflight_n_cmds != nullptr) ram_inflight_n_cmds[idx] = 0;
                } else {
                    int32_t rhit = ram_slot[idx];
                    if (rhit >= 0 && ram_slot_comp[rhit] == cs) {
                        ram_slot_comp[rhit] = -1;
                        if (ram_slot_n_cmds != nullptr) ram_slot_n_cmds[rhit] = 0;
                    }
                }
            }
        }
        const int32_t src_slot = gather_src_slots[u];
        if (src_slot < 0) continue;
        const int64_t byte_off = static_cast<int64_t>(
            slot_byte_off(src_slot, slab_bytes, vram_slot_byte_off));
        const int64_t nbytes = static_cast<int64_t>(
            expert_extent_bytes(idx, slab_bytes, expert_rate_all, rate_bytes));
        const int64_t base_u32 = byte_off >> 2;
        const int64_t proj_u32 = nbytes / 12;
        layer_w13_base_upload[2 * e + 0] = base_u32;
        layer_w13_base_upload[2 * e + 1] = base_u32 + proj_u32;
        layer_w2_base[e] = base_u32 + 2 * proj_u32;
    }
}

// Helper: collect active indices `u` whose VRAM slot has `vram_slot_needs_unpack != 0` into
// `s_u_list[0..max_items-1]`. Active experts are deduplicated upstream and VRAM slots are
// exclusively pinned per expert, so distinct `u` map to distinct slots. Returns 0 immediately in
// one parallel `__syncthreads_or` pass when `K == 0` (100% canonical steady state).
__device__ __forceinline__ int collect_trellismx_unpack_slots(
    const uint8_t* __restrict__ vram_slot_needs_unpack,
    const int32_t* __restrict__ gather_src_slots,
    int u_lim,
    int max_items,
    int32_t* s_u_list,
    int32_t* s_count
) {
    const int tid = static_cast<int>(threadIdx.x);
    bool my_need = false;
    for (int u = tid; u < u_lim; u += static_cast<int>(blockDim.x)) {
        const int32_t s = gather_src_slots[u];
        if (s >= 0 && vram_slot_needs_unpack[s] != 0) {
            my_need = true;
            break;
        }
    }
    if (!__syncthreads_or(my_need)) return 0;

    if (tid == 0) {
        int k = 0;
        for (int u = 0; u < u_lim; ++u) {
            const int32_t s = gather_src_slots[u];
            if (s >= 0 && vram_slot_needs_unpack[s] != 0) {
                s_u_list[k++] = u;
                if (k >= max_items) break;
            }
        }
        *s_count = k;
    }
    __syncthreads();
    return *s_count;
}

// Multi-CTA (192-block) GDDR7 de-interleaver for active canonical multi-atom TrellisMX VRAM slots
// whose `vram_slot_needs_unpack[src_slot] != 0`.
// All threads exit in a single parallel `__syncthreads_or` check when `K == 0` (100% canonical
// steady state). When `K > 0`, Phase 1 distributes all `gridDim.x` blocks across the first
// `chunk_k = min(K, scratch_slots)` active slots (full GDDR7 bandwidth even for `K == 1`),
// writing canonical bytes into `unpack_scratch[0..chunk_k-1]`. Phase 2 copies them back into
// `device_pool` across all `gridDim.x` blocks. Any overflow `k >= scratch_slots` (e.g. cold NVMe
// prefill waves with `K > 16`) is handled by `tiered_moe_unpack_trellismx_overflow_kernel`.
// `vram_slot_needs_unpack` is strictly read-only across all unpack kernels; only the grid-barriered
// epilogue `tiered_moe_finish_trellismx_unpack_kernel` clears flags (and optionally submits RAM
// writeback), preventing any inter-CTA race on prologue flag reads.
__global__ void tiered_moe_unpack_trellismx_phase1_kernel(
    const uint8_t* __restrict__ control_raw,
    const int64_t* __restrict__ dir_meta,
    const uint8_t* __restrict__ device_pool,
    uint8_t* __restrict__ unpack_scratch,
    const uint8_t* __restrict__ vram_slot_needs_unpack,
    const int32_t* __restrict__ active_count_ptr,
    const int32_t* __restrict__ active_expert_ids,
    const int32_t* __restrict__ gather_src_slots,
    const int64_t* __restrict__ vram_slot_byte_off,
    const int32_t* __restrict__ expert_rate_all,
    const int64_t* __restrict__ rate_bytes,
    int layer,
    int E,
    int scratch_slots,
    int64_t scratch_stride_bytes,
    int atoms_per_expert,
    int hidden_size
) {
    (void)control_raw;
    if (dir_meta[0] == 0 || dir_meta[12] != 0) return;
    const int U = *active_count_ptr;
    if (U <= 0) return;

    __shared__ int32_t s_u_list[MAX_STAGING_SLOTS];
    __shared__ int32_t s_count;
    const int u_lim = (U < MAX_STAGING_SLOTS) ? U : MAX_STAGING_SLOTS;
    const int chunk_k = collect_trellismx_unpack_slots(
        vram_slot_needs_unpack, gather_src_slots, u_lim, scratch_slots, s_u_list, &s_count);
    if (chunk_k <= 0) return;

    const int b = static_cast<int>(blockIdx.x);
    const int grid_n = static_cast<int>(gridDim.x);
    const int slot_i = b % chunk_k;
    const int rank_in_slot = b / chunk_k;
    const int nblocks_slot = (grid_n - slot_i + chunk_k - 1) / chunk_k;
    const int u = s_u_list[slot_i];
    const int32_t src_slot = gather_src_slots[u];
    const int e = active_expert_ids[u];
    const int idx = layer * E + e;
    const int64_t slab_bytes = dir_meta[2];
    const int64_t nbytes = static_cast<int64_t>(
        expert_extent_bytes(idx, slab_bytes, expert_rate_all, rate_bytes));
    const uint8_t* slot_ptr = device_pool + slot_byte_off(src_slot, slab_bytes, vram_slot_byte_off);
    uint8_t* scratch_ptr = unpack_scratch + static_cast<int64_t>(slot_i) * scratch_stride_bytes;
    unpack_canonical_trellismx_slot_range(
        slot_ptr, scratch_ptr,
        static_cast<int64_t>(rank_in_slot) * static_cast<int64_t>(blockDim.x) + static_cast<int64_t>(threadIdx.x),
        static_cast<int64_t>(nblocks_slot) * static_cast<int64_t>(blockDim.x),
        atoms_per_expert, hidden_size, nbytes);
}

__global__ void tiered_moe_unpack_trellismx_phase2_kernel(
    const uint8_t* __restrict__ control_raw,
    const int64_t* __restrict__ dir_meta,
    uint8_t* __restrict__ device_pool,
    const uint8_t* __restrict__ unpack_scratch,
    const uint8_t* __restrict__ vram_slot_needs_unpack,
    const int32_t* __restrict__ active_count_ptr,
    const int32_t* __restrict__ active_expert_ids,
    const int32_t* __restrict__ gather_src_slots,
    const int64_t* __restrict__ vram_slot_byte_off,
    const int32_t* __restrict__ expert_rate_all,
    const int64_t* __restrict__ rate_bytes,
    int layer,
    int E,
    int scratch_slots,
    int64_t scratch_stride_bytes
) {
    (void)control_raw;
    if (dir_meta[0] == 0 || dir_meta[12] != 0) return;
    const int U = *active_count_ptr;
    if (U <= 0) return;

    __shared__ int32_t s_u_list[MAX_STAGING_SLOTS];
    __shared__ int32_t s_count;
    const int u_lim = (U < MAX_STAGING_SLOTS) ? U : MAX_STAGING_SLOTS;
    const int chunk_k = collect_trellismx_unpack_slots(
        vram_slot_needs_unpack, gather_src_slots, u_lim, scratch_slots, s_u_list, &s_count);
    if (chunk_k <= 0) return;

    const int b = static_cast<int>(blockIdx.x);
    const int grid_n = static_cast<int>(gridDim.x);
    const int slot_i = b % chunk_k;
    const int rank_in_slot = b / chunk_k;
    const int nblocks_slot = (grid_n - slot_i + chunk_k - 1) / chunk_k;
    const int u = s_u_list[slot_i];
    const int32_t src_slot = gather_src_slots[u];
    const int e = active_expert_ids[u];
    const int idx = layer * E + e;
    const int64_t slab_bytes = dir_meta[2];
    const int64_t nbytes = static_cast<int64_t>(
        expert_extent_bytes(idx, slab_bytes, expert_rate_all, rate_bytes));
    uint8_t* slot_ptr = device_pool + slot_byte_off(src_slot, slab_bytes, vram_slot_byte_off);
    const uint8_t* scratch_ptr = unpack_scratch + static_cast<int64_t>(slot_i) * scratch_stride_bytes;
    copy_trellismx_slot_range(
        slot_ptr, scratch_ptr, nbytes,
        static_cast<int64_t>(rank_in_slot) * static_cast<int64_t>(blockDim.x) + static_cast<int64_t>(threadIdx.x),
        static_cast<int64_t>(nblocks_slot) * static_cast<int64_t>(blockDim.x));
}

__global__ void tiered_moe_unpack_trellismx_overflow_kernel(
    const uint8_t* __restrict__ control_raw,
    const int64_t* __restrict__ dir_meta,
    uint8_t* __restrict__ device_pool,
    uint8_t* __restrict__ unpack_scratch,
    const uint8_t* __restrict__ vram_slot_needs_unpack,
    const int32_t* __restrict__ active_count_ptr,
    const int32_t* __restrict__ active_expert_ids,
    const int32_t* __restrict__ gather_src_slots,
    const int64_t* __restrict__ vram_slot_byte_off,
    const int32_t* __restrict__ expert_rate_all,
    const int64_t* __restrict__ rate_bytes,
    int layer,
    int E,
    int scratch_slots,
    int64_t scratch_stride_bytes,
    int atoms_per_expert,
    int hidden_size
) {
    (void)control_raw;
    if (dir_meta[0] == 0 || dir_meta[12] != 0) return;
    const int U = *active_count_ptr;
    if (U <= 0) return;

    __shared__ int32_t s_u_list[MAX_STAGING_SLOTS];
    __shared__ int32_t s_count;
    const int u_lim = (U < MAX_STAGING_SLOTS) ? U : MAX_STAGING_SLOTS;
    const int K = collect_trellismx_unpack_slots(
        vram_slot_needs_unpack, gather_src_slots, u_lim, MAX_STAGING_SLOTS, s_u_list, &s_count);
    if (K <= scratch_slots) return;

    const int b = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    uint8_t* scratch_b = unpack_scratch + static_cast<int64_t>(b) * scratch_stride_bytes;
    const int64_t slab_bytes = dir_meta[2];
    for (int i = scratch_slots + b; i < K; i += static_cast<int>(gridDim.x)) {
        const int u = s_u_list[i];
        const int32_t src_slot = gather_src_slots[u];
        const int e = active_expert_ids[u];
        const int idx = layer * E + e;
        const int64_t nbytes = static_cast<int64_t>(
            expert_extent_bytes(idx, slab_bytes, expert_rate_all, rate_bytes));
        uint8_t* slot_ptr = device_pool + slot_byte_off(src_slot, slab_bytes, vram_slot_byte_off);
        unpack_canonical_trellismx_slot_range(
            slot_ptr, scratch_b,
            static_cast<int64_t>(tid), static_cast<int64_t>(blockDim.x),
            atoms_per_expert, hidden_size, nbytes);
        __syncthreads();
        copy_trellismx_slot_range(
            slot_ptr, scratch_b, nbytes,
            static_cast<int64_t>(tid), static_cast<int64_t>(blockDim.x));
        __syncthreads();
    }
}

// Clear `vram_slot_needs_unpack` for unpacked active TrellisMX slots and optionally submit
// lazy 1x DEV_TO_HOST canonical writeback into RAM in inclusive 100%-RAM mode (`rcap >= E`),
// so steady-state HOST_TO_DEV reloads perform a single contiguous DMA with 0% unpack overhead.
__global__ void tiered_moe_finish_trellismx_unpack_kernel(
    uint8_t* control_raw,
    uint64_t* dev_comp,
    int64_t* dir_meta,
    const int32_t* vram_slot,
    const int32_t* ram_slot,
    const int32_t* ram_owner,
    int32_t* vram_slot_comp,
    uint64_t* vram_slot_cookie,
    uint8_t* vram_slot_n_cmds,
    int32_t* ram_slot_comp,
    uint64_t* ram_slot_cookie,
    uint8_t* ram_slot_n_cmds,
    uint8_t* ram_slot_format,
    uint8_t* vram_slot_needs_unpack,
    uint64_t* comp_slot_expected,
    const int32_t* active_count_ptr,
    const int32_t* active_expert_ids,
    const int32_t* gather_src_slots,
    const int64_t* vram_slot_byte_off,
    const int64_t* ram_slot_byte_off,
    const int32_t* expert_rate_all,
    const int64_t* rate_bytes,
    int layer,
    int E,
    CanonicalAtomConfig atom_cfg,
    int enable_ram_writeback
) {
    if (blockIdx.x != 0) return;
    if (dir_meta[0] == 0 || dir_meta[12] != 0) return;
    const int U = *active_count_ptr;
    if (U <= 0) return;

    const int u_lim = (U < MAX_STAGING_SLOTS) ? U : MAX_STAGING_SLOTS;
    const int tid = static_cast<int>(threadIdx.x);
    bool my_need = false;
    for (int u = tid; u < u_lim; u += static_cast<int>(blockDim.x)) {
        const int32_t s = gather_src_slots[u];
        if (s >= 0 && vram_slot_needs_unpack[s] != 0) {
            my_need = true;
            break;
        }
    }
    if (!__syncthreads_or(my_need)) return;
    if (tid != 0) return;

    auto* hdr = reinterpret_cast<ControlHeader*>(control_raw);
    const int64_t rcap_l = m_ram_cap(dir_meta, layer);
    const bool do_wb = (enable_ram_writeback != 0)
        && (ram_slot_format != nullptr)
        && (ram_slot_byte_off != nullptr)
        && (vram_slot_cookie != nullptr)
        && (ram_slot_cookie != nullptr)
        && (rcap_l >= E)
        && (ld_acquire_sys_u32(&hdr->worker_state) == STATE_RUNNING);

    const bool is_dev = do_wb ? is_dev_completions(hdr, dev_comp) : false;
    uint64_t* comp = do_wb ? completions_ptr(hdr, dev_comp) : nullptr;
    const uint32_t comp_slots = do_wb ? hdr->completion_slots : 1u;
    const uint64_t ring_cap = do_wb ? static_cast<uint64_t>(hdr->ring_capacity) : 0ULL;
    const uint64_t epoch = static_cast<uint64_t>(dir_meta[10]);
    const int64_t slab_bytes = dir_meta[2];
    uint64_t start_tail = do_wb ? hdr->cmd_tail : 0ULL;
    uint64_t tail = start_tail;
    uint64_t cached_head = do_wb ? ld_acquire_sys_u64(&hdr->cmd_head) : 0ULL;

    for (int u = 0; u < u_lim; ++u) {
        const int32_t s = gather_src_slots[u];
        if (s < 0 || vram_slot_needs_unpack[s] == 0) continue;
        vram_slot_needs_unpack[s] = 0;

        if (!do_wb) continue;
        const int e = active_expert_ids[u];
        const int idx = layer * E + e;
        // Only write back from persistent VRAM slots owned by `idx`: because `vram_slot_comp[s]`
        // protects `s` from eviction until DEV_TO_HOST completes, `idx` remains a VRAM hit and
        // cannot issue a concurrent HOST_TO_DEV from `rs` while DEV_TO_HOST is in flight.
        if (vram_slot[idx] != s) continue;
        const int32_t rs = ram_slot[idx];
        if (rs < 0 || ram_owner[rs] != e || ram_slot_format[rs] != RAM_FMT_RAW) continue;

        int32_t vcs = vram_slot_comp[s];
        if (vcs >= 0) {
            if (!slot_group_done(comp, comp_slots, vcs, read_n_cmds(vram_slot_n_cmds, s), vram_slot_cookie[s], is_dev)) {
                continue;
            }
            vram_slot_comp[s] = -1;
            if (vram_slot_n_cmds != nullptr) vram_slot_n_cmds[s] = 0;
        }
        int32_t rcs = ram_slot_comp[rs];
        if (rcs >= 0) {
            if (!slot_group_done(comp, comp_slots, rcs, read_n_cmds(ram_slot_n_cmds, rs), ram_slot_cookie[rs], is_dev)) {
                continue;
            }
            ram_slot_comp[rs] = -1;
            if (ram_slot_n_cmds != nullptr) ram_slot_n_cmds[rs] = 0;
        }

        uint32_t d2h_cslot = 0;
        uint64_t d2h_cookie = 0;
        uint8_t d2h_ncmds = 1;
        if (submit_expert_dev_to_host(
                hdr, ring_cap, comp, comp_slots, is_dev, comp_slot_expected,
                tail, cached_head, dir_meta, atom_cfg,
                idx, s, rs, slab_bytes, PRIO_WARM, epoch, false,
                vram_slot_needs_unpack, ram_slot_format, d2h_cslot, d2h_cookie, d2h_ncmds,
                vram_slot_byte_off, ram_slot_byte_off, expert_rate_all, rate_bytes)) {
            vram_slot_comp[s] = static_cast<int32_t>(d2h_cslot);
            vram_slot_cookie[s] = d2h_cookie;
            if (vram_slot_n_cmds != nullptr) vram_slot_n_cmds[s] = d2h_ncmds;
            ram_slot_comp[rs] = static_cast<int32_t>(d2h_cslot);
            ram_slot_cookie[rs] = d2h_cookie;
            if (ram_slot_n_cmds != nullptr) ram_slot_n_cmds[rs] = d2h_ncmds;
        }
    }

    if (do_wb && tail > start_tail) {
        commit_ring_tail(hdr, ring_cap, tail);
    }
}

void prematerialize_trellis_unpack_kernels() {
    static std::atomic<uint64_t> p8_unpack_loaded_mask{0};
    prematerialize_kernels_once(
        p8_unpack_loaded_mask,
        tiered_moe_unpack_trellismx_phase1_kernel,
        tiered_moe_unpack_trellismx_phase2_kernel,
        tiered_moe_unpack_trellismx_overflow_kernel,
        tiered_moe_finish_trellismx_unpack_kernel);
}

void launch_trellis_unpack_active(
    torch::Tensor control,
    torch::Tensor dev_comp,
    torch::Tensor dir_meta,
    torch::Tensor vram_slot,
    torch::Tensor ram_slot,
    torch::Tensor ram_owner,
    torch::Tensor vram_slot_comp,
    c10::optional<torch::Tensor> vram_slot_cookie,
    c10::optional<torch::Tensor> vram_slot_n_cmds,
    torch::Tensor ram_slot_comp,
    c10::optional<torch::Tensor> ram_slot_cookie,
    c10::optional<torch::Tensor> ram_slot_n_cmds,
    c10::optional<torch::Tensor> ram_slot_format,
    c10::optional<torch::Tensor> vram_slot_needs_unpack,
    torch::Tensor active_count,
    torch::Tensor active_expert_ids,
    torch::Tensor gather_src_slots,
    torch::Tensor vram_slot_byte_off,
    c10::optional<torch::Tensor> ram_slot_byte_off,
    torch::Tensor expert_rate_all,
    torch::Tensor rate_bytes,
    c10::optional<torch::Tensor> device_pool,
    c10::optional<torch::Tensor> unpack_scratch,
    int layer,
    int E,
    int atoms_per_expert,
    int hidden_size,
    int enable_ram_writeback,
    c10::optional<torch::Tensor> comp_slot_expected
) {
    if (atoms_per_expert <= 1) return;
    uint64_t* comp_expected_ptr = extract_comp_slot_expected_ptr(
        comp_slot_expected, dev_comp, "launch_trellis_unpack_active");
    uint8_t* v_ncmds_ptr = vram_slot_n_cmds.has_value() ? vram_slot_n_cmds->data_ptr<uint8_t>() : nullptr;
    uint8_t* r_ncmds_ptr = ram_slot_n_cmds.has_value() ? ram_slot_n_cmds->data_ptr<uint8_t>() : nullptr;
    uint8_t* r_fmt_ptr = ram_slot_format.has_value() ? ram_slot_format->data_ptr<uint8_t>() : nullptr;
    uint8_t* v_unpk_ptr = vram_slot_needs_unpack.has_value() ? vram_slot_needs_unpack->data_ptr<uint8_t>() : nullptr;
    TORCH_CHECK(
        device_pool.has_value() && unpack_scratch.has_value() && v_unpk_ptr != nullptr,
        "canonical multi-atom TrellisMX unpack requires device_pool, unpack_scratch, and vram_slot_needs_unpack");
    TORCH_CHECK(hidden_size > 0 && (hidden_size % 16) == 0, "hidden_size must be positive multiple of 16");
    TORCH_CHECK(
        unpack_scratch->is_contiguous() && unpack_scratch->dim() == 2 && unpack_scratch->size(0) > 0,
        "unpack_scratch must be a contiguous 2D [scratch_slots, max_slab_bytes] uint8 CUDA tensor");
    const int scratch_slots = static_cast<int>(unpack_scratch->size(0));
    const int64_t scratch_stride = static_cast<int64_t>(unpack_scratch->size(1)) * unpack_scratch->element_size();
    const int grid_blocks = (scratch_slots > 192) ? scratch_slots : 192;
    auto stream = c10::cuda::getCurrentCUDAStream();
    CanonicalAtomConfig atom_cfg{atoms_per_expert, 0u, 0u};

    tiered_moe_unpack_trellismx_phase1_kernel<<<grid_blocks, 256, 0, stream>>>(
        control.data_ptr<uint8_t>(),
        dir_meta.data_ptr<int64_t>(),
        device_pool->data_ptr<uint8_t>(),
        reinterpret_cast<uint8_t*>(unpack_scratch->data_ptr()),
        v_unpk_ptr,
        active_count.data_ptr<int32_t>(),
        active_expert_ids.data_ptr<int32_t>(),
        gather_src_slots.data_ptr<int32_t>(),
        vram_slot_byte_off.data_ptr<int64_t>(),
        expert_rate_all.data_ptr<int32_t>(),
        rate_bytes.data_ptr<int64_t>(),
        layer, E, scratch_slots, scratch_stride, atoms_per_expert, hidden_size);

    tiered_moe_unpack_trellismx_phase2_kernel<<<grid_blocks, 256, 0, stream>>>(
        control.data_ptr<uint8_t>(),
        dir_meta.data_ptr<int64_t>(),
        device_pool->data_ptr<uint8_t>(),
        reinterpret_cast<const uint8_t*>(unpack_scratch->data_ptr()),
        v_unpk_ptr,
        active_count.data_ptr<int32_t>(),
        active_expert_ids.data_ptr<int32_t>(),
        gather_src_slots.data_ptr<int32_t>(),
        vram_slot_byte_off.data_ptr<int64_t>(),
        expert_rate_all.data_ptr<int32_t>(),
        rate_bytes.data_ptr<int64_t>(),
        layer, E, scratch_slots, scratch_stride);

    tiered_moe_unpack_trellismx_overflow_kernel<<<scratch_slots, 1024, 0, stream>>>(
        control.data_ptr<uint8_t>(),
        dir_meta.data_ptr<int64_t>(),
        device_pool->data_ptr<uint8_t>(),
        reinterpret_cast<uint8_t*>(unpack_scratch->data_ptr()),
        v_unpk_ptr,
        active_count.data_ptr<int32_t>(),
        active_expert_ids.data_ptr<int32_t>(),
        gather_src_slots.data_ptr<int32_t>(),
        vram_slot_byte_off.data_ptr<int64_t>(),
        expert_rate_all.data_ptr<int32_t>(),
        rate_bytes.data_ptr<int64_t>(),
        layer, E, scratch_slots, scratch_stride, atoms_per_expert, hidden_size);

    tiered_moe_finish_trellismx_unpack_kernel<<<1, 256, 0, stream>>>(
        control.data_ptr<uint8_t>(),
        reinterpret_cast<uint64_t*>(dev_comp.data_ptr<int64_t>()),
        dir_meta.data_ptr<int64_t>(),
        vram_slot.data_ptr<int32_t>(),
        ram_slot.data_ptr<int32_t>(),
        ram_owner.data_ptr<int32_t>(),
        vram_slot_comp.data_ptr<int32_t>(),
        vram_slot_cookie.has_value() ? reinterpret_cast<uint64_t*>(vram_slot_cookie->data_ptr<int64_t>()) : nullptr,
        v_ncmds_ptr,
        ram_slot_comp.data_ptr<int32_t>(),
        ram_slot_cookie.has_value() ? reinterpret_cast<uint64_t*>(ram_slot_cookie->data_ptr<int64_t>()) : nullptr,
        r_ncmds_ptr,
        r_fmt_ptr,
        v_unpk_ptr,
        comp_expected_ptr,
        active_count.data_ptr<int32_t>(),
        active_expert_ids.data_ptr<int32_t>(),
        gather_src_slots.data_ptr<int32_t>(),
        vram_slot_byte_off.data_ptr<int64_t>(),
        ram_slot_byte_off.has_value() ? ram_slot_byte_off->data_ptr<int64_t>() : nullptr,
        expert_rate_all.data_ptr<int32_t>(),
        rate_bytes.data_ptr<int64_t>(),
        layer, E, atom_cfg, enable_ram_writeback);
}

void tiered_moe_wait_and_bind_p8(
    torch::Tensor control, torch::Tensor dev_comp, torch::Tensor dir_meta,
    torch::Tensor vram_slot, torch::Tensor ram_slot,
    torch::Tensor inflight_slot, torch::Tensor inflight_is_bypass,
    torch::Tensor ram_inflight_slot, torch::Tensor ram_inflight_comp,
    torch::Tensor vram_owner, torch::Tensor vram_slot_comp,
    torch::Tensor ram_owner, torch::Tensor ram_slot_comp,
    torch::Tensor active_count, torch::Tensor active_expert_ids,
    torch::Tensor gather_src_slots, torch::Tensor wait_comp_slots, torch::Tensor wait_cookies,
    torch::Tensor vram_slot_byte_off, torch::Tensor expert_rate_all, torch::Tensor rate_bytes,
    torch::Tensor layer_w13_base_upload, torch::Tensor layer_w2_base,
    int layer, int E,
    c10::optional<torch::Tensor> vram_slot_n_cmds,
    c10::optional<torch::Tensor> ram_slot_n_cmds,
    c10::optional<torch::Tensor> inflight_n_cmds,
    c10::optional<torch::Tensor> ram_inflight_n_cmds,
    c10::optional<torch::Tensor> ram_slot_format,
    c10::optional<torch::Tensor> vram_slot_needs_unpack,
    c10::optional<torch::Tensor> wait_n_cmds,
    c10::optional<torch::Tensor> device_pool,
    c10::optional<torch::Tensor> unpack_scratch,
    c10::optional<torch::Tensor> vram_slot_cookie,
    c10::optional<torch::Tensor> ram_slot_byte_off,
    c10::optional<torch::Tensor> ram_slot_cookie,
    int atoms_per_expert,
    int hidden_size,
    int enable_ram_writeback,
    c10::optional<torch::Tensor> comp_slot_expected, c10::optional<torch::Tensor> rate_slabs
) {
    TORCH_CHECK(!rate_slabs || atoms_per_expert <= 1, "cross-layer wait requires single-extent slots");
    uint8_t* v_ncmds_ptr = vram_slot_n_cmds.has_value() ? vram_slot_n_cmds->data_ptr<uint8_t>() : nullptr;
    uint8_t* r_ncmds_ptr = ram_slot_n_cmds.has_value() ? ram_slot_n_cmds->data_ptr<uint8_t>() : nullptr;
    uint8_t* inf_ncmds_ptr = inflight_n_cmds.has_value() ? inflight_n_cmds->data_ptr<uint8_t>() : nullptr;
    uint8_t* rinf_ncmds_ptr = ram_inflight_n_cmds.has_value() ? ram_inflight_n_cmds->data_ptr<uint8_t>() : nullptr;
    uint8_t* v_unpk_ptr = vram_slot_needs_unpack.has_value() ? vram_slot_needs_unpack->data_ptr<uint8_t>() : nullptr;
    const uint8_t* w_ncmds_ptr = wait_n_cmds.has_value() ? wait_n_cmds->data_ptr<uint8_t>() : nullptr;

    if (atoms_per_expert > 1) {
        TORCH_CHECK(
            device_pool.has_value() && unpack_scratch.has_value() && v_unpk_ptr != nullptr,
            "canonical multi-atom TrellisMX wait_and_bind_p8 requires device_pool, unpack_scratch, and vram_slot_needs_unpack");
        TORCH_CHECK(hidden_size > 0 && (hidden_size % 16) == 0, "hidden_size must be positive multiple of 16");
        TORCH_CHECK(
            unpack_scratch->is_contiguous() && unpack_scratch->dim() == 2 && unpack_scratch->size(0) > 0,
            "unpack_scratch must be a contiguous 2D [scratch_slots, max_slab_bytes] uint8 CUDA tensor");
        // Pre-materialize post-wait unpack kernels before wait kernel launches to avoid lazy loading deadlock.
        prematerialize_trellis_unpack_kernels();
    }

    auto stream = c10::cuda::getCurrentCUDAStream();
    tiered_moe_wait_and_bind_p8_kernel<<<1, 128, 0, stream>>>(
        control.data_ptr<uint8_t>(),
        reinterpret_cast<uint64_t*>(dev_comp.data_ptr<int64_t>()),
        dir_meta.data_ptr<int64_t>(),
        vram_slot.data_ptr<int32_t>(), ram_slot.data_ptr<int32_t>(),
        inflight_slot.data_ptr<int32_t>(), inflight_is_bypass.data_ptr<int32_t>(),
        ram_inflight_slot.data_ptr<int32_t>(), ram_inflight_comp.data_ptr<int32_t>(),
        vram_owner.data_ptr<int32_t>(), vram_slot_comp.data_ptr<int32_t>(),
        ram_owner.data_ptr<int32_t>(), ram_slot_comp.data_ptr<int32_t>(),
        v_ncmds_ptr, r_ncmds_ptr, inf_ncmds_ptr, rinf_ncmds_ptr,
        active_count.data_ptr<int32_t>(), active_expert_ids.data_ptr<int32_t>(),
        gather_src_slots.data_ptr<int32_t>(),
        wait_comp_slots.data_ptr<int32_t>(), reinterpret_cast<uint64_t*>(wait_cookies.data_ptr<int64_t>()),
        w_ncmds_ptr,
        vram_slot_byte_off.data_ptr<int64_t>(),
        expert_rate_all.data_ptr<int32_t>(),
        rate_bytes.data_ptr<int64_t>(),
        layer_w13_base_upload.data_ptr<int64_t>(),
        layer_w2_base.data_ptr<int64_t>(),
        layer, E, RateSlabs::bind(rate_slabs, vram_slot));

    if (atoms_per_expert > 1) {
        launch_trellis_unpack_active(
            control, dev_comp, dir_meta,
            vram_slot, ram_slot, ram_owner,
            vram_slot_comp, vram_slot_cookie, vram_slot_n_cmds,
            ram_slot_comp, ram_slot_cookie, ram_slot_n_cmds,
            ram_slot_format, vram_slot_needs_unpack,
            active_count, active_expert_ids, gather_src_slots,
            vram_slot_byte_off, ram_slot_byte_off,
            expert_rate_all, rate_bytes,
            device_pool, unpack_scratch,
            layer, E, atoms_per_expert, hidden_size, enable_ram_writeback,
            comp_slot_expected);
    }
}

// Mask active_expert_ids to [0 .. U-1] with valid transfers (gather_src_slots[u] >= 0),
// writing -1 for inactive or failed slots so CSF expansion skips them.
__global__ void tiered_moe_mask_csf_active_ids_kernel(
    const int32_t* __restrict__ active_count_ptr,
    const int32_t* __restrict__ active_expert_ids,
    const int32_t* __restrict__ gather_src_slots,
    int32_t* __restrict__ out_ids,
    int32_t s_active
) {
    const int U = max(0, min(*active_count_ptr, s_active));
    for (int u = threadIdx.x; u < s_active; u += blockDim.x) {
        out_ids[u] = (u < U && gather_src_slots[u] >= 0) ? active_expert_ids[u] : -1;
    }
}

// Coalesced uint4 gather of expanded CSF block scales for only the U active slots.
// Failed transfer slots (gather_src_slots[u] < 0) are zeroed to match tiered_moe_gather_kernel.
__global__ void tiered_moe_gather_csf_scales_kernel(
    const int32_t* __restrict__ active_count_ptr,
    const int32_t* __restrict__ active_expert_ids,
    const int32_t* __restrict__ gather_src_slots,
    const uint8_t* __restrict__ exp_w1s,
    const uint8_t* __restrict__ exp_w2s,
    uint8_t* __restrict__ stg_w1s,
    uint8_t* __restrict__ stg_w2s,
    int64_t b_w1s,
    int64_t b_w2s,
    int32_t num_experts,
    int32_t s_active
) {
    const int U = max(0, min(*active_count_ptr, s_active));
    if (U <= 0) return;

    const int64_t v_w1s = b_w1s >> 4;
    const int64_t v_w2s = b_w2s >> 4;
    const uint4* src_w1s = reinterpret_cast<const uint4*>(exp_w1s);
    const uint4* src_w2s = reinterpret_cast<const uint4*>(exp_w2s);
    uint4* dst_w1s = reinterpret_cast<uint4*>(stg_w1s);
    uint4* dst_w2s = reinterpret_cast<uint4*>(stg_w2s);

    const int tiles_per_exp = max(1, (static_cast<int>(gridDim.x) + U - 1) / U);
    const int total_tiles = U * tiles_per_exp;
    const int64_t stride = static_cast<int64_t>(tiles_per_exp) * blockDim.x;
    const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);

    for (int tile_id = blockIdx.x; tile_id < total_tiles; tile_id += gridDim.x) {
        const int u = tile_id / tiles_per_exp;
        const int sub = tile_id - u * tiles_per_exp;
        const int64_t start = static_cast<int64_t>(sub) * blockDim.x + threadIdx.x;
        const int32_t src_slot = gather_src_slots[u];
        const int32_t e = (src_slot >= 0) ? active_expert_ids[u] : -1;
        uint4* d1s = dst_w1s + static_cast<int64_t>(u) * v_w1s;
        uint4* d2s = dst_w2s + static_cast<int64_t>(u) * v_w2s;
        if (src_slot < 0 || e < 0 || e >= num_experts) {
            for (int64_t i = start; i < v_w1s; i += stride) d1s[i] = zero4;
            for (int64_t i = start; i < v_w2s; i += stride) d2s[i] = zero4;
            continue;
        }
        const uint4* s1s = src_w1s + static_cast<int64_t>(e) * v_w1s;
        for (int64_t i = start; i < v_w1s; i += stride) d1s[i] = __ldg(s1s + i);
        const uint4* s2s = src_w2s + static_cast<int64_t>(e) * v_w2s;
        for (int64_t i = start; i < v_w2s; i += stride) d2s[i] = __ldg(s2s + i);
    }
}

void tiered_moe_mask_csf_active_ids(
    torch::Tensor active_count,
    torch::Tensor active_expert_ids,
    torch::Tensor gather_src_slots,
    torch::Tensor out_ids,
    int s_active
) {
    TORCH_CHECK(s_active > 0, "tiered_moe_mask_csf_active_ids: s_active must be positive");
    TORCH_CHECK(
        active_count.is_cuda() && active_expert_ids.is_cuda() && gather_src_slots.is_cuda() && out_ids.is_cuda(),
        "tiered_moe_mask_csf_active_ids: all tensors must be CUDA");
    TORCH_CHECK(
        active_count.is_contiguous() && active_expert_ids.is_contiguous()
            && gather_src_slots.is_contiguous() && out_ids.is_contiguous(),
        "tiered_moe_mask_csf_active_ids: all tensors must be contiguous");
    TORCH_CHECK(
        active_expert_ids.numel() >= s_active && gather_src_slots.numel() >= s_active && out_ids.numel() >= s_active,
        "tiered_moe_mask_csf_active_ids: active buffers must cover s_active slots");
    auto stream = c10::cuda::getCurrentCUDAStream();
    tiered_moe_mask_csf_active_ids_kernel<<<1, 256, 0, stream>>>(
        active_count.data_ptr<int32_t>(),
        active_expert_ids.data_ptr<int32_t>(),
        gather_src_slots.data_ptr<int32_t>(),
        out_ids.data_ptr<int32_t>(),
        s_active);
}

void tiered_moe_gather_csf_scales(
    torch::Tensor active_count,
    torch::Tensor active_expert_ids,
    torch::Tensor gather_src_slots,
    torch::Tensor exp_w1s,
    torch::Tensor exp_w2s,
    torch::Tensor stg_w1s,
    torch::Tensor stg_w2s,
    int num_experts,
    int s_active
) {
    TORCH_CHECK(s_active > 0 && num_experts > 0, "tiered_moe_gather_csf_scales: s_active and num_experts must be positive");
    TORCH_CHECK(
        active_count.is_cuda() && active_expert_ids.is_cuda() && gather_src_slots.is_cuda()
            && exp_w1s.is_cuda() && exp_w2s.is_cuda() && stg_w1s.is_cuda() && stg_w2s.is_cuda(),
        "tiered_moe_gather_csf_scales: all tensors must be CUDA");
    TORCH_CHECK(
        active_count.is_contiguous() && active_expert_ids.is_contiguous() && gather_src_slots.is_contiguous()
            && exp_w1s.is_contiguous() && exp_w2s.is_contiguous()
            && stg_w1s.is_contiguous() && stg_w2s.is_contiguous(),
        "tiered_moe_gather_csf_scales: all tensors must be contiguous");
    TORCH_CHECK(
        exp_w1s.size(0) == num_experts && exp_w2s.size(0) == num_experts,
        "tiered_moe_gather_csf_scales: expansion scratch leading dim must match num_experts");
    TORCH_CHECK(
        stg_w1s.size(0) >= s_active && stg_w2s.size(0) >= s_active,
        "tiered_moe_gather_csf_scales: staging scale buffers must cover s_active slots");
    const int64_t b_w1s = exp_w1s[0].numel() * exp_w1s.element_size();
    const int64_t b_w2s = exp_w2s[0].numel() * exp_w2s.element_size();
    TORCH_CHECK(
        b_w1s > 0 && b_w2s > 0 && (b_w1s % 16) == 0 && (b_w2s % 16) == 0,
        "tiered_moe_gather_csf_scales: per-expert scale byte counts must be positive 16-byte multiples");
    TORCH_CHECK(
        stg_w1s[0].numel() * stg_w1s.element_size() == b_w1s
            && stg_w2s[0].numel() * stg_w2s.element_size() == b_w2s,
        "tiered_moe_gather_csf_scales: staging and expansion per-expert scale byte counts must match");
    auto stream = c10::cuda::getCurrentCUDAStream();
    tiered_moe_gather_csf_scales_kernel<<<752, 256, 0, stream>>>(
        active_count.data_ptr<int32_t>(),
        active_expert_ids.data_ptr<int32_t>(),
        gather_src_slots.data_ptr<int32_t>(),
        reinterpret_cast<const uint8_t*>(exp_w1s.data_ptr()),
        reinterpret_cast<const uint8_t*>(exp_w2s.data_ptr()),
        reinterpret_cast<uint8_t*>(stg_w1s.data_ptr()),
        reinterpret_cast<uint8_t*>(stg_w2s.data_ptr()),
        b_w1s,
        b_w2s,
        num_experts,
        s_active);
}

}  // namespace tiered_moe
