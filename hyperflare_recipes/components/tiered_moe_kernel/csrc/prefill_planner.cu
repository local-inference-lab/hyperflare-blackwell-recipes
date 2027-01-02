// SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
// SPDX-License-Identifier: Apache-2.0

// Resident-first direct-pool prefill planner, double-buffered cold-wave DMA
// pipelining, and legacy staged-tile prefill prefetch.
#include "abi_ring.cuh"
#include "kernels_decl.cuh"

namespace tiered_moe {

// Enqueue one wave of cold prefill experts into bypass_ring[buf_idx] with a single
// batched doorbell commit. Caller executes this on thread 0 only.
__device__ __forceinline__ void issue_prefill_wave_dma(
    ControlHeader* hdr,
    uint64_t* comp,
    bool is_dev,
    int64_t* dir_meta,
    int32_t* ram_slot,
    int32_t* inflight_slot,
    int32_t* inflight_is_bypass,
    int32_t* vram_owner,
    uint64_t* vram_last_use,
    uint64_t* vram_pin_step,
    int32_t* vram_slot_comp,
    uint64_t* vram_slot_cookie,
    uint64_t* ram_last_use,
    int32_t* ram_slot_comp,
    uint64_t* ram_slot_cookie,
    uint8_t* vram_slot_n_cmds,
    uint8_t* ram_slot_n_cmds,
    uint8_t* inflight_n_cmds,
    uint8_t* ram_slot_format,
    uint8_t* vram_slot_needs_unpack,
    uint64_t* comp_slot_expected,
    const int32_t* cold_experts,
    int32_t* wave_slots,
    int32_t* wave_comp,
    uint64_t* wave_cookies,
    int32_t* wave_rslots,
    uint8_t* wave_n_cmds,
    int layer, int E, int w_start, int w_cnt, int buf_idx, int wave_cap, uint64_t step_clock,
    CanonicalAtomConfig atom_cfg
) {
    if (w_cnt <= 0) return;
    const int64_t bypass_base = dir_meta[5];
    const int64_t bypass_cap = dir_meta[6];
    const int64_t slab_bytes = dir_meta[2];
    const uint64_t epoch = static_cast<uint64_t>(dir_meta[10]);
    const uint64_t ring_cap = static_cast<uint64_t>(hdr->ring_capacity);
    const uint32_t comp_slots = hdr->completion_slots;
    const int base_off = buf_idx * wave_cap;
    const int64_t slot_off = (bypass_cap >= static_cast<int64_t>(2 * wave_cap))
        ? static_cast<int64_t>(base_off)
        : int64_t{0};

    uint64_t start_tail = hdr->cmd_tail;
    uint64_t tail = start_tail;
    uint64_t cached_head = ld_acquire_sys_u64(&hdr->cmd_head);
    uint32_t wave_slots_used = 0;
    int wave_drain_start = 0;
    const uint32_t half_comp = comp_slots >> 1;

    for (int i = 0; i < w_cnt; ++i) {
        const int e = cold_experts[w_start + i];
        const int idx = layer * E + e;
        const int32_t dst_slot = static_cast<int32_t>(bypass_base + slot_off + i);

        // Drain any prior transfer targeting this bypass slot before overwriting it.
        int32_t prev_cs = vram_slot_comp[dst_slot];
        if (prev_cs >= 0) {
            if (tail > start_tail) {
                commit_ring_tail(hdr, ring_cap, tail);
                start_tail = tail;
            }
            if (!wait_cookie_group(
                    hdr, comp, comp_slots, static_cast<uint32_t>(prev_cs),
                    read_n_cmds(vram_slot_n_cmds, dst_slot), vram_slot_cookie[dst_slot], is_dev)) {
                wave_slots[base_off + i] = -1;
                wave_comp[base_off + i] = -1;
                wave_cookies[base_off + i] = 0;
                wave_rslots[base_off + i] = -1;
                if (wave_n_cmds != nullptr) wave_n_cmds[base_off + i] = 0;
                continue;
            }
            vram_slot_comp[dst_slot] = -1;
            if (vram_slot_n_cmds != nullptr) vram_slot_n_cmds[dst_slot] = 0;
        }

        uint32_t cslot = 0;
        uint64_t cookie = 0;
        uint8_t n_cmds = 1;
        int32_t rslot = ram_slot[idx];
        bool submitted = false;
        bool drain_ok = true;
        if (comp_slot_expected == nullptr) {
            const uint32_t need_comp = (rslot >= 0)
                ? 1u
                : static_cast<uint32_t>(canonical_disk_cmds(atom_cfg));
            if (wave_slots_used + need_comp > half_comp) {
                if (tail > start_tail) {
                    commit_ring_tail(hdr, ring_cap, tail);
                    start_tail = tail;
                }
                for (int di = wave_drain_start; di < i; ++di) {
                    int32_t dcs = wave_comp[base_off + di];
                    if (dcs < 0) continue;
                    if (!wait_cookie_group(
                            hdr, comp, comp_slots, static_cast<uint32_t>(dcs),
                            read_n_cmds(wave_n_cmds, base_off + di), wave_cookies[base_off + di], is_dev)) {
                        wave_slots[base_off + di] = -1;
                        drain_ok = false;
                        break;
                    }
                }
                if (drain_ok) {
                    wave_slots_used = 0;
                    wave_drain_start = i;
                }
            }
        }
        if (drain_ok) {
            if (rslot >= 0) {
                submitted = submit_expert_host_to_dev(
                    hdr, ring_cap, comp, comp_slots, is_dev, comp_slot_expected,
                    tail, cached_head, dir_meta, atom_cfg,
                    idx, rslot, dst_slot, slab_bytes, PRIO_DEMAND, epoch, true,
                    ram_slot_format, vram_slot_needs_unpack, cslot, cookie, n_cmds);
            } else {
                submitted = submit_expert_disk_to_dev(
                    hdr, ring_cap, comp, comp_slots, is_dev, comp_slot_expected,
                    tail, cached_head, dir_meta, atom_cfg,
                    idx, dst_slot, -1, slab_bytes, PRIO_DEMAND, epoch, true,
                    vram_slot_needs_unpack, ram_slot_format, cslot, cookie, n_cmds);
            }
        }
        if (!submitted) {
            wave_slots[base_off + i] = -1;
            wave_comp[base_off + i] = -1;
            wave_cookies[base_off + i] = 0;
            wave_rslots[base_off + i] = -1;
            if (wave_n_cmds != nullptr) wave_n_cmds[base_off + i] = 0;
            continue;
        }
        wave_slots_used += static_cast<uint32_t>(n_cmds);

        int32_t old_idx = vram_owner[dst_slot];
        if (old_idx >= 0 && inflight_slot[old_idx] == dst_slot && inflight_is_bypass[old_idx] == 1) {
            inflight_slot[old_idx] = -1;
            inflight_is_bypass[old_idx] = 0;
            if (inflight_n_cmds != nullptr) inflight_n_cmds[old_idx] = 0;
        }
        vram_owner[dst_slot] = -1;
        vram_pin_step[dst_slot] = step_clock;
        vram_last_use[dst_slot] = step_clock;

        if (rslot >= 0) {
            ram_last_use[rslot] = step_clock;
            ram_slot_comp[rslot] = static_cast<int32_t>(cslot);
            ram_slot_cookie[rslot] = cookie;
            if (ram_slot_n_cmds != nullptr) ram_slot_n_cmds[rslot] = n_cmds;
            dir_meta[14] += 1;
        } else {
            dir_meta[15] += 1;
        }

        vram_slot_comp[dst_slot] = static_cast<int32_t>(cslot);
        vram_slot_cookie[dst_slot] = cookie;
        if (vram_slot_n_cmds != nullptr) vram_slot_n_cmds[dst_slot] = n_cmds;
        wave_slots[base_off + i] = dst_slot;
        wave_comp[base_off + i] = static_cast<int32_t>(cslot);
        wave_cookies[base_off + i] = cookie;
        wave_rslots[base_off + i] = rslot;
        if (wave_n_cmds != nullptr) wave_n_cmds[base_off + i] = n_cmds;
    }

    if (tail > start_tail) {
        commit_ring_tail(hdr, ring_cap, tail);
    }
}

// Partition active prefill experts (read in O(E) from expert_tile_base) into
// resident Pass-0 hits (slot_map[e] >= 0) and cold misses (cold_experts[0..n_cold)),
// then immediately kick off Cold Wave 0 DMA into bypass_ring[0] so transfers
// overlap with Pass-0 resident compute.
__global__ void tiered_moe_prefill_plan_kernel(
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
    const int32_t* expert_tile_base,
    int32_t* slot_map,
    int32_t* active_flag,
    int32_t* cold_experts,
    int32_t* cold_count,
    int32_t* wave_slots,
    int32_t* wave_comp,
    uint64_t* wave_cookies,
    int32_t* wave_rslots,
    uint8_t* wave_n_cmds,
    int layer, int E, int wave_cap,
    CanonicalAtomConfig atom_cfg
) {
    if (blockIdx.x != 0) return;
    const int tid = threadIdx.x;

    // Warmup/capture outside Helios runs against a zeroed directory header.
    if (dir_meta[0] <= 0) {
        for (int e = tid; e < E; e += 256) {
            slot_map[e] = -1;
        }
        if (tid == 0) {
            active_flag[0] = 0;
            cold_count[0] = 0;
        }
        return;
    }

    // 100%-resident fast path: zero ControlHeader reads, zero DMA, single Pass 0.
    if (dir_meta[12] != 0) {
        const int total_tiles = expert_tile_base[E];
        for (int e = tid; e < E; e += 256) {
            const bool active = (expert_tile_base[e + 1] > expert_tile_base[e]);
            slot_map[e] = active ? vram_slot[layer * E + e] : -1;
        }
        if (tid == 0) {
            active_flag[0] = (total_tiles > 0) ? 1 : 0;
            cold_count[0] = 0;
        }
        return;
    }

    __shared__ uint8_t s_cold_flag[SMEM_CAP];
    __shared__ uint64_t s_step_clock;
    __shared__ int32_t s_is_dev;
    __shared__ uint64_t* s_comp;
    __shared__ uint32_t s_comp_slots;

    auto* hdr = reinterpret_cast<ControlHeader*>(control_raw);
    if (tid == 0) {
        s_step_clock = static_cast<uint64_t>(++dir_meta[7]);
        bool dev_c = is_dev_completions(hdr, dev_comp);
        s_is_dev = dev_c ? 1 : 0;
        s_comp = dev_c ? dev_comp : completions_ptr(hdr, dev_comp);
        s_comp_slots = hdr->completion_slots;
    }
    __syncthreads();

    const uint64_t step_clock = s_step_clock;
    const bool is_dev = (s_is_dev != 0);
    uint64_t* comp = s_comp;
    const uint32_t comp_slots = s_comp_slots;

    for (int e = tid; e < E; e += 256) {
        const bool active = (expert_tile_base[e + 1] > expert_tile_base[e]);
        if (!active) {
            slot_map[e] = -1;
            s_cold_flag[e] = 0;
            continue;
        }
        const int idx = layer * E + e;
        // Retire completed background RAM or persistent-VRAM transfers before classifying.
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
        if (v_inf >= 0 && slot_group_done(
                comp, comp_slots, inflight_comp[idx],
                read_n_cmds(inflight_n_cmds, idx), inflight_cookie[idx], is_dev)) {
            if (inflight_is_bypass[idx] == 0) {
                vram_slot[idx] = v_inf;
                vram_owner[v_inf] = e;
            } else {
                if (vram_owner[v_inf] == idx) vram_owner[v_inf] = -1;
            }
            vram_slot_comp[v_inf] = -1;
            if (vram_slot_n_cmds != nullptr) vram_slot_n_cmds[v_inf] = 0;
            inflight_slot[idx] = -1;
            inflight_is_bypass[idx] = 0;
            if (inflight_n_cmds != nullptr) inflight_n_cmds[idx] = 0;
        }

        int32_t vs = vram_slot[idx];
        if (vs >= 0) {
            vram_pin_step[vs] = step_clock;
            vram_last_use[vs] = step_clock;
            int32_t rs_hit = ram_slot[idx];
            if (rs_hit >= 0) ram_last_use[rs_hit] = step_clock;
            slot_map[e] = vs;
            s_cold_flag[e] = 0;
        } else {
            slot_map[e] = -1;
            s_cold_flag[e] = 1;
        }
    }
    __syncthreads();

    if (tid == 0) {
        int res_cnt = 0;
        int n_cold = 0;
        for (int e = 0; e < E; ++e) {
            if (slot_map[e] >= 0) {
                ++res_cnt;
            } else if (s_cold_flag[e] != 0) {
                cold_experts[n_cold++] = e;
            }
        }
        dir_meta[13] += res_cnt;
        active_flag[0] = (res_cnt > 0) ? 1 : 0;
        cold_count[0] = n_cold;

        if (n_cold > 0) {
            const int w0_cnt = min(wave_cap, n_cold);
            issue_prefill_wave_dma(
                hdr, comp, is_dev, dir_meta,
                ram_slot, inflight_slot, inflight_is_bypass,
                vram_owner, vram_last_use, vram_pin_step, vram_slot_comp, vram_slot_cookie,
                ram_last_use, ram_slot_comp, ram_slot_cookie,
                vram_slot_n_cmds, ram_slot_n_cmds, inflight_n_cmds, ram_slot_format, vram_slot_needs_unpack,
                comp_slot_expected,
                cold_experts, wave_slots, wave_comp, wave_cookies, wave_rslots, wave_n_cmds,
                layer, E, 0, w0_cnt, 0, wave_cap, step_clock, atom_cfg
            );
        }
    }
}

// Prepare Cold Wave `wave_idx`: enqueue Cold Wave `wave_idx + 1` into the
// alternate bypass ring buffer (when double-buffering fits), wait for Cold Wave
// `wave_idx` completions in parallel, and publish `slot_map` for direct-pool compute.
__global__ void tiered_moe_prefill_wave_prepare_kernel(
    uint8_t* control_raw,
    uint64_t* dev_comp,
    int64_t* dir_meta,
    int32_t* ram_slot,
    int32_t* inflight_slot,
    int32_t* inflight_is_bypass,
    int32_t* vram_owner,
    uint64_t* vram_last_use,
    uint64_t* vram_pin_step,
    int32_t* vram_slot_comp,
    uint64_t* vram_slot_cookie,
    uint64_t* ram_last_use,
    int32_t* ram_slot_comp,
    uint64_t* ram_slot_cookie,
    uint8_t* vram_slot_n_cmds,
    uint8_t* ram_slot_n_cmds,
    uint8_t* inflight_n_cmds,
    uint8_t* ram_slot_format,
    uint8_t* vram_slot_needs_unpack,
    uint64_t* comp_slot_expected,
    int32_t* slot_map,
    int32_t* active_flag,
    const int32_t* cold_experts,
    const int32_t* cold_count,
    int32_t* wave_slots,
    int32_t* wave_comp,
    uint64_t* wave_cookies,
    int32_t* wave_rslots,
    uint8_t* wave_n_cmds,
    int layer, int E, int wave_idx, int wave_cap,
    CanonicalAtomConfig atom_cfg
) {
    if (blockIdx.x != 0) return;
    const int tid = threadIdx.x;

    if (dir_meta[0] <= 0 || dir_meta[12] != 0) {
        if (tid == 0) active_flag[0] = 0;
        return;
    }

    const int n_cold = cold_count[0];
    const int w_start = wave_idx * wave_cap;
    if (w_start >= n_cold) {
        if (tid == 0) active_flag[0] = 0;
        return;
    }

    const int w_cnt = min(wave_cap, n_cold - w_start);
    const int64_t bypass_cap = dir_meta[6];
    const bool double_buf = (bypass_cap >= static_cast<int64_t>(2 * wave_cap));
    const int cur_buf = double_buf ? (wave_idx & 1) : 0;
    const int nxt_buf = cur_buf ^ 1;
    const int cur_off = cur_buf * wave_cap;

    __shared__ int32_t s_is_dev;
    __shared__ uint64_t* s_comp;
    __shared__ uint32_t s_comp_slots;

    auto* hdr = reinterpret_cast<ControlHeader*>(control_raw);
    if (tid == 0) {
        bool dev_c = is_dev_completions(hdr, dev_comp);
        s_is_dev = dev_c ? 1 : 0;
        s_comp = dev_c ? dev_comp : completions_ptr(hdr, dev_comp);
        s_comp_slots = hdr->completion_slots;
        const uint64_t step_clock = static_cast<uint64_t>(dir_meta[7]);

        if (double_buf) {
            const int w_next_start = (wave_idx + 1) * wave_cap;
            if (w_next_start < n_cold) {
                const int w_next_cnt = min(wave_cap, n_cold - w_next_start);
                issue_prefill_wave_dma(
                    hdr, s_comp, dev_c, dir_meta,
                    ram_slot, inflight_slot, inflight_is_bypass,
                    vram_owner, vram_last_use, vram_pin_step, vram_slot_comp, vram_slot_cookie,
                    ram_last_use, ram_slot_comp, ram_slot_cookie,
                    vram_slot_n_cmds, ram_slot_n_cmds, inflight_n_cmds, ram_slot_format, vram_slot_needs_unpack,
                    comp_slot_expected,
                    cold_experts, wave_slots, wave_comp, wave_cookies, wave_rslots, wave_n_cmds,
                    layer, E, w_next_start, w_next_cnt, nxt_buf, wave_cap, step_clock, atom_cfg
                );
            }
        } else if (wave_idx > 0) {
            issue_prefill_wave_dma(
                hdr, s_comp, dev_c, dir_meta,
                ram_slot, inflight_slot, inflight_is_bypass,
                vram_owner, vram_last_use, vram_pin_step, vram_slot_comp, vram_slot_cookie,
                ram_last_use, ram_slot_comp, ram_slot_cookie,
                vram_slot_n_cmds, ram_slot_n_cmds, inflight_n_cmds, ram_slot_format, vram_slot_needs_unpack,
                comp_slot_expected,
                cold_experts, wave_slots, wave_comp, wave_cookies, wave_rslots, wave_n_cmds,
                layer, E, w_start, w_cnt, 0, wave_cap, step_clock, atom_cfg
            );
        }
    }
    __syncthreads();

    const bool is_dev = (s_is_dev != 0);
    uint64_t* comp = s_comp;
    const uint32_t comp_slots = s_comp_slots;

    __shared__ int32_t s_any_valid;
    if (tid == 0) s_any_valid = 0;
    __syncthreads();

    for (int i = tid; i < w_cnt; i += 256) {
        const int32_t cs = wave_comp[cur_off + i];
        if (cs >= 0) {
            if (!wait_cookie_group(
                    hdr, comp, comp_slots, static_cast<uint32_t>(cs),
                    read_n_cmds(wave_n_cmds, cur_off + i), wave_cookies[cur_off + i], is_dev)) {
                wave_slots[cur_off + i] = -1;
                continue;
            }
            const int32_t dst_slot = wave_slots[cur_off + i];
            if (dst_slot >= 0 && vram_slot_comp[dst_slot] == cs) {
                vram_slot_comp[dst_slot] = -1;
                if (vram_slot_n_cmds != nullptr) vram_slot_n_cmds[dst_slot] = 0;
            }
            const int32_t rslot = wave_rslots[cur_off + i];
            if (rslot >= 0 && ram_slot_comp[rslot] == cs) {
                ram_slot_comp[rslot] = -1;
                if (ram_slot_n_cmds != nullptr) ram_slot_n_cmds[rslot] = 0;
            }
        }
    }

    for (int e = tid; e < E; e += 256) {
        slot_map[e] = -1;
    }
    __syncthreads();

    for (int i = tid; i < w_cnt; i += 256) {
        const int32_t s = wave_slots[cur_off + i];
        if (s >= 0) {
            const int e = cold_experts[w_start + i];
            slot_map[e] = s;
            s_any_valid = 1;
        }
    }
    __syncthreads();
    if (tid == 0) {
        active_flag[0] = s_any_valid;
    }
}

// Asynchronous exact next-tile prefetch for staged tiled prefill sweeps (non-direct-pool formats).
__global__ void tiered_moe_prefill_prefetch_tile_kernel(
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
    const int32_t* num_valid_ptr,
    int layer, int E, int T_cap, int top_k, int next_tile_start, int next_tile_end,
    CanonicalAtomConfig atom_cfg
) {
    if (blockIdx.x != 0 || threadIdx.x >= 256) return;
    if (dir_meta[0] == 0 || dir_meta[12] != 0) return;

    const int64_t bypass_base = dir_meta[5];
    const int64_t bypass_cap = dir_meta[6];
    if (bypass_cap <= 0 || next_tile_start < 0 || next_tile_start >= E) return;

    const int tid = threadIdx.x;
    const int e_hi = min(E, next_tile_end);
    __shared__ uint8_t s_active[SMEM_CAP];
    __shared__ int32_t s_n_tok;
    if (tid == 0) {
        s_n_tok = (num_valid_ptr != nullptr) ? min(T_cap, max(0, *num_valid_ptr)) : T_cap;
    }
    for (int e = next_tile_start + tid; e < e_hi; e += 256) {
        s_active[e] = 0;
    }
    __syncthreads();

    const int valid_rk = s_n_tok * top_k;
    for (int i = tid; i < valid_rk; i += 256) {
        int e = route_ids[i];
        if (e >= next_tile_start && e < e_hi) {
            s_active[e] = 1;
        }
    }
    __syncthreads();

    if (tid != 0) return;

    auto* hdr = reinterpret_cast<ControlHeader*>(control_raw);
    const bool is_dev = is_dev_completions(hdr, dev_comp);
    uint64_t* comp = is_dev ? dev_comp : completions_ptr(hdr, dev_comp);
    const uint64_t ring_cap = static_cast<uint64_t>(hdr->ring_capacity);
    const uint32_t comp_slots = hdr->completion_slots;
    const int64_t slab_bytes = dir_meta[2];
    const uint64_t cur_step = static_cast<uint64_t>(dir_meta[7]);
    const uint64_t next_step = cur_step + 1;
    const uint64_t epoch = static_cast<uint64_t>(dir_meta[10]);

    uint64_t start_tail = hdr->cmd_tail;
    uint64_t tail = start_tail;
    uint64_t cached_head = ld_acquire_sys_u64(&hdr->cmd_head);
    const int64_t disk_cmds = static_cast<int64_t>(canonical_disk_cmds(atom_cfg));
    const int64_t max_sub = min(
        bypass_cap,
        min(static_cast<int64_t>(ring_cap / static_cast<uint64_t>(2 * disk_cmds)),
            static_cast<int64_t>(static_cast<uint64_t>(comp_slots) / static_cast<uint64_t>(2 * disk_cmds))));
    int64_t submitted = 0;

    for (int e = next_tile_start; e < e_hi && submitted < max_sub; ++e) {
        if (s_active[e] == 0) continue;
        const int idx = layer * E + e;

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
        if (vram_slot[idx] >= 0 || inflight_slot[idx] >= 0) continue;

        int32_t rslot = ram_slot[idx];
        const uint64_t need_cmds = (rslot >= 0) ? uint64_t{1} : static_cast<uint64_t>(disk_cmds);
        if (!ring_ensure_space(hdr, ring_cap, tail, cached_head, need_cmds, false)) break;

        int32_t dst_vram = -1;
        for (int64_t try_i = 0; try_i < bypass_cap; ++try_i) {
            int32_t cand = static_cast<int32_t>(bypass_base + (dir_meta[8]++ % bypass_cap));
            if (vram_pin_step[cand] > cur_step) continue;
            int32_t cs = vram_slot_comp[cand];
            if (cs >= 0) {
                if (!slot_group_done(
                        comp, comp_slots, cs,
                        read_n_cmds(vram_slot_n_cmds, cand), vram_slot_cookie[cand], is_dev)) {
                    continue;
                }
                vram_slot_comp[cand] = -1;
                if (vram_slot_n_cmds != nullptr) vram_slot_n_cmds[cand] = 0;
            }
            dst_vram = cand;
            break;
        }
        if (dst_vram < 0) break;

        uint32_t cslot = 0;
        uint64_t cookie = 0;
        uint8_t n_cmds = 1;
        bool staged = false;
        if (rslot >= 0) {
            staged = submit_expert_host_to_dev(
                hdr, ring_cap, comp, comp_slots, is_dev, comp_slot_expected,
                tail, cached_head, dir_meta, atom_cfg,
                idx, rslot, dst_vram, slab_bytes, PRIO_PREFETCH, epoch, false,
                ram_slot_format, vram_slot_needs_unpack, cslot, cookie, n_cmds);
        } else {
            staged = submit_expert_disk_to_dev(
                hdr, ring_cap, comp, comp_slots, is_dev, comp_slot_expected,
                tail, cached_head, dir_meta, atom_cfg,
                idx, dst_vram, -1, slab_bytes, PRIO_PREFETCH, epoch, false,
                vram_slot_needs_unpack, ram_slot_format, cslot, cookie, n_cmds);
        }
        if (!staged) break;

        int32_t old_idx = vram_owner[dst_vram];
        if (old_idx >= 0) {
            if (inflight_slot[old_idx] == dst_vram && inflight_is_bypass[old_idx] == 1) {
                inflight_slot[old_idx] = -1;
                inflight_is_bypass[old_idx] = 0;
                if (inflight_n_cmds != nullptr) inflight_n_cmds[old_idx] = 0;
            }
        }
        vram_owner[dst_vram] = idx;
        vram_pin_step[dst_vram] = next_step;
        vram_last_use[dst_vram] = next_step;

        if (rslot >= 0) {
            ram_last_use[rslot] = next_step;
            ram_slot_comp[rslot] = static_cast<int32_t>(cslot);
            ram_slot_cookie[rslot] = cookie;
            if (ram_slot_n_cmds != nullptr) ram_slot_n_cmds[rslot] = n_cmds;
        }

        vram_slot_comp[dst_vram] = static_cast<int32_t>(cslot);
        vram_slot_cookie[dst_vram] = cookie;
        if (vram_slot_n_cmds != nullptr) vram_slot_n_cmds[dst_vram] = n_cmds;
        inflight_slot[idx] = dst_vram;
        inflight_is_bypass[idx] = 1;
        inflight_comp[idx] = static_cast<int32_t>(cslot);
        inflight_cookie[idx] = cookie;
        if (inflight_n_cmds != nullptr) inflight_n_cmds[idx] = n_cmds;

        ++submitted;
    }

    if (tail > start_tail) {
        commit_ring_tail(hdr, ring_cap, tail);
    }
}

void tiered_moe_prefill_plan(
    torch::Tensor control, torch::Tensor dev_comp, torch::Tensor dir_meta,
    torch::Tensor vram_slot, torch::Tensor ram_slot,
    torch::Tensor inflight_slot, torch::Tensor inflight_is_bypass,
    torch::Tensor inflight_comp, torch::Tensor inflight_cookie,
    torch::Tensor ram_inflight_slot, torch::Tensor ram_inflight_comp, torch::Tensor ram_inflight_cookie,
    torch::Tensor vram_owner, torch::Tensor vram_last_use, torch::Tensor vram_pin_step,
    torch::Tensor vram_slot_comp, torch::Tensor vram_slot_cookie,
    torch::Tensor ram_owner, torch::Tensor ram_last_use,
    torch::Tensor ram_slot_comp, torch::Tensor ram_slot_cookie,
    torch::Tensor expert_tile_base,
    torch::Tensor slot_map, torch::Tensor active_flag,
    torch::Tensor cold_experts, torch::Tensor cold_count,
    torch::Tensor wave_slots, torch::Tensor wave_comp, torch::Tensor wave_cookies, torch::Tensor wave_rslots,
    int layer, int E, int wave_cap,
    c10::optional<torch::Tensor> vram_slot_n_cmds,
    c10::optional<torch::Tensor> ram_slot_n_cmds,
    c10::optional<torch::Tensor> inflight_n_cmds,
    c10::optional<torch::Tensor> ram_inflight_n_cmds,
    c10::optional<torch::Tensor> ram_slot_format,
    c10::optional<torch::Tensor> vram_slot_needs_unpack,
    c10::optional<torch::Tensor> wave_n_cmds,
    int atoms_per_expert, int64_t atom_bytes, int64_t sfb_bytes,
    c10::optional<torch::Tensor> comp_slot_expected
) {
    CanonicalAtomConfig atom_cfg = make_validated_canonical_atom_config(
        atoms_per_expert, atom_bytes, sfb_bytes, "tiered_moe_prefill_plan");
    uint64_t* comp_expected_ptr = extract_comp_slot_expected_ptr(
        comp_slot_expected, dev_comp, "tiered_moe_prefill_plan");
    auto stream = c10::cuda::getCurrentCUDAStream();
    tiered_moe_prefill_plan_kernel<<<1, 256, 0, stream>>>(
        control.data_ptr<uint8_t>(),
        reinterpret_cast<uint64_t*>(dev_comp.data_ptr<int64_t>()),
        dir_meta.data_ptr<int64_t>(),
        vram_slot.data_ptr<int32_t>(), ram_slot.data_ptr<int32_t>(),
        inflight_slot.data_ptr<int32_t>(), inflight_is_bypass.data_ptr<int32_t>(),
        inflight_comp.data_ptr<int32_t>(), reinterpret_cast<uint64_t*>(inflight_cookie.data_ptr<int64_t>()),
        ram_inflight_slot.data_ptr<int32_t>(), ram_inflight_comp.data_ptr<int32_t>(),
        reinterpret_cast<uint64_t*>(ram_inflight_cookie.data_ptr<int64_t>()),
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
        expert_tile_base.data_ptr<int32_t>(),
        slot_map.data_ptr<int32_t>(), active_flag.data_ptr<int32_t>(),
        cold_experts.data_ptr<int32_t>(), cold_count.data_ptr<int32_t>(),
        wave_slots.data_ptr<int32_t>(), wave_comp.data_ptr<int32_t>(),
        reinterpret_cast<uint64_t*>(wave_cookies.data_ptr<int64_t>()),
        wave_rslots.data_ptr<int32_t>(),
        wave_n_cmds.has_value() ? wave_n_cmds->data_ptr<uint8_t>() : nullptr,
        layer, E, wave_cap, atom_cfg);
}

void tiered_moe_prefill_wave_prepare(
    torch::Tensor control, torch::Tensor dev_comp, torch::Tensor dir_meta,
    torch::Tensor ram_slot,
    torch::Tensor inflight_slot, torch::Tensor inflight_is_bypass,
    torch::Tensor vram_owner, torch::Tensor vram_last_use, torch::Tensor vram_pin_step,
    torch::Tensor vram_slot_comp, torch::Tensor vram_slot_cookie,
    torch::Tensor ram_last_use, torch::Tensor ram_slot_comp, torch::Tensor ram_slot_cookie,
    torch::Tensor slot_map, torch::Tensor active_flag,
    torch::Tensor cold_experts, torch::Tensor cold_count,
    torch::Tensor wave_slots, torch::Tensor wave_comp, torch::Tensor wave_cookies, torch::Tensor wave_rslots,
    int layer, int E, int wave_idx, int wave_cap,
    c10::optional<torch::Tensor> vram_slot_n_cmds,
    c10::optional<torch::Tensor> ram_slot_n_cmds,
    c10::optional<torch::Tensor> inflight_n_cmds,
    c10::optional<torch::Tensor> ram_slot_format,
    c10::optional<torch::Tensor> vram_slot_needs_unpack,
    c10::optional<torch::Tensor> wave_n_cmds,
    int atoms_per_expert, int64_t atom_bytes, int64_t sfb_bytes,
    c10::optional<torch::Tensor> comp_slot_expected
) {
    CanonicalAtomConfig atom_cfg = make_validated_canonical_atom_config(
        atoms_per_expert, atom_bytes, sfb_bytes, "tiered_moe_prefill_wave_prepare");
    uint64_t* comp_expected_ptr = extract_comp_slot_expected_ptr(
        comp_slot_expected, dev_comp, "tiered_moe_prefill_wave_prepare");
    auto stream = c10::cuda::getCurrentCUDAStream();
    tiered_moe_prefill_wave_prepare_kernel<<<1, 256, 0, stream>>>(
        control.data_ptr<uint8_t>(),
        reinterpret_cast<uint64_t*>(dev_comp.data_ptr<int64_t>()),
        dir_meta.data_ptr<int64_t>(),
        ram_slot.data_ptr<int32_t>(),
        inflight_slot.data_ptr<int32_t>(), inflight_is_bypass.data_ptr<int32_t>(),
        vram_owner.data_ptr<int32_t>(), reinterpret_cast<uint64_t*>(vram_last_use.data_ptr<int64_t>()),
        reinterpret_cast<uint64_t*>(vram_pin_step.data_ptr<int64_t>()),
        vram_slot_comp.data_ptr<int32_t>(), reinterpret_cast<uint64_t*>(vram_slot_cookie.data_ptr<int64_t>()),
        reinterpret_cast<uint64_t*>(ram_last_use.data_ptr<int64_t>()),
        ram_slot_comp.data_ptr<int32_t>(), reinterpret_cast<uint64_t*>(ram_slot_cookie.data_ptr<int64_t>()),
        vram_slot_n_cmds.has_value() ? vram_slot_n_cmds->data_ptr<uint8_t>() : nullptr,
        ram_slot_n_cmds.has_value() ? ram_slot_n_cmds->data_ptr<uint8_t>() : nullptr,
        inflight_n_cmds.has_value() ? inflight_n_cmds->data_ptr<uint8_t>() : nullptr,
        ram_slot_format.has_value() ? ram_slot_format->data_ptr<uint8_t>() : nullptr,
        vram_slot_needs_unpack.has_value() ? vram_slot_needs_unpack->data_ptr<uint8_t>() : nullptr,
        comp_expected_ptr,
        slot_map.data_ptr<int32_t>(), active_flag.data_ptr<int32_t>(),
        cold_experts.data_ptr<int32_t>(), cold_count.data_ptr<int32_t>(),
        wave_slots.data_ptr<int32_t>(), wave_comp.data_ptr<int32_t>(),
        reinterpret_cast<uint64_t*>(wave_cookies.data_ptr<int64_t>()),
        wave_rslots.data_ptr<int32_t>(),
        wave_n_cmds.has_value() ? wave_n_cmds->data_ptr<uint8_t>() : nullptr,
        layer, E, wave_idx, wave_cap, atom_cfg);
}

void tiered_moe_prefill_prefetch_tile(
    torch::Tensor control, torch::Tensor dev_comp, torch::Tensor dir_meta,
    torch::Tensor vram_slot, torch::Tensor ram_slot,
    torch::Tensor inflight_slot, torch::Tensor inflight_is_bypass,
    torch::Tensor inflight_comp, torch::Tensor inflight_cookie,
    torch::Tensor ram_inflight_slot, torch::Tensor ram_inflight_comp, torch::Tensor ram_inflight_cookie,
    torch::Tensor vram_owner, torch::Tensor vram_last_use, torch::Tensor vram_pin_step,
    torch::Tensor vram_slot_comp, torch::Tensor vram_slot_cookie,
    torch::Tensor ram_owner, torch::Tensor ram_last_use,
    torch::Tensor ram_slot_comp, torch::Tensor ram_slot_cookie,
    torch::Tensor route_ids, c10::optional<torch::Tensor> num_valid_tokens,
    int layer, int E, int next_tile_start, int next_tile_end,
    c10::optional<torch::Tensor> vram_slot_n_cmds,
    c10::optional<torch::Tensor> ram_slot_n_cmds,
    c10::optional<torch::Tensor> inflight_n_cmds,
    c10::optional<torch::Tensor> ram_inflight_n_cmds,
    c10::optional<torch::Tensor> ram_slot_format,
    c10::optional<torch::Tensor> vram_slot_needs_unpack,
    int atoms_per_expert, int64_t atom_bytes, int64_t sfb_bytes,
    c10::optional<torch::Tensor> comp_slot_expected
) {
    CanonicalAtomConfig atom_cfg = make_validated_canonical_atom_config(
        atoms_per_expert, atom_bytes, sfb_bytes, "tiered_moe_prefill_prefetch_tile");
    uint64_t* comp_expected_ptr = extract_comp_slot_expected_ptr(
        comp_slot_expected, dev_comp, "tiered_moe_prefill_prefetch_tile");
    auto stream = c10::cuda::getCurrentCUDAStream();
    int T_cap = static_cast<int>(route_ids.size(0));
    int top_k = static_cast<int>(route_ids.size(1));
    const int32_t* nv_ptr = num_valid_tokens.has_value() ? num_valid_tokens->data_ptr<int32_t>() : nullptr;
    tiered_moe_prefill_prefetch_tile_kernel<<<1, 256, 0, stream>>>(
        control.data_ptr<uint8_t>(),
        reinterpret_cast<uint64_t*>(dev_comp.data_ptr<int64_t>()),
        dir_meta.data_ptr<int64_t>(),
        vram_slot.data_ptr<int32_t>(), ram_slot.data_ptr<int32_t>(),
        inflight_slot.data_ptr<int32_t>(), inflight_is_bypass.data_ptr<int32_t>(),
        inflight_comp.data_ptr<int32_t>(), reinterpret_cast<uint64_t*>(inflight_cookie.data_ptr<int64_t>()),
        ram_inflight_slot.data_ptr<int32_t>(), ram_inflight_comp.data_ptr<int32_t>(),
        reinterpret_cast<uint64_t*>(ram_inflight_cookie.data_ptr<int64_t>()),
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
        route_ids.data_ptr<int32_t>(), nv_ptr,
        layer, E, T_cap, top_k, next_tile_start, next_tile_end, atom_cfg);
}

// ==================== TrellisMX P8 Resident-First Overlapped Tiled Execution ====================

__device__ __forceinline__ void issue_trellis_wave_dma(
    ControlHeader* hdr,
    uint64_t* comp,
    bool is_dev,
    int64_t* dir_meta,
    const int32_t* vram_slot,
    const int32_t* ram_slot,
    int32_t* inflight_slot,
    int32_t* inflight_is_bypass,
    int32_t* vram_owner,
    uint64_t* vram_last_use,
    uint64_t* vram_pin_step,
    int32_t* vram_slot_comp,
    uint64_t* vram_slot_cookie,
    uint64_t* ram_last_use,
    int32_t* ram_slot_comp,
    uint64_t* ram_slot_cookie,
    uint8_t* vram_slot_n_cmds,
    uint8_t* ram_slot_n_cmds,
    uint8_t* inflight_n_cmds,
    uint8_t* ram_slot_format,
    uint8_t* vram_slot_needs_unpack,
    uint64_t* comp_slot_expected,
    const int64_t* vram_slot_byte_off,
    const int64_t* ram_slot_byte_off,
    const int32_t* expert_rate_all,
    const int64_t* rate_bytes,
    const int32_t* cold_experts,
    int32_t* wave_slots,
    int32_t* wave_comp,
    uint64_t* wave_cookies,
    int32_t* wave_rslots,
    uint8_t* wave_n_cmds,
    int layer, int E, int w_start, int w_cnt, int buf_idx, int wave_cap, uint64_t step_clock,
    CanonicalAtomConfig atom_cfg
) {
    if (w_cnt <= 0) return;
    const int64_t bypass_base = dir_meta[5];
    const int64_t bypass_cap = dir_meta[6];
    const int64_t slab_bytes = dir_meta[2];
    const uint64_t epoch = static_cast<uint64_t>(dir_meta[10]);
    const uint64_t ring_cap = static_cast<uint64_t>(hdr->ring_capacity);
    const uint32_t comp_slots = hdr->completion_slots;
    const int base_off = buf_idx * wave_cap;
    const int64_t slot_off = (bypass_cap >= static_cast<int64_t>(2 * wave_cap))
        ? static_cast<int64_t>(base_off)
        : int64_t{0};

    uint64_t start_tail = hdr->cmd_tail;
    uint64_t tail = start_tail;
    uint64_t cached_head = ld_acquire_sys_u64(&hdr->cmd_head);

    for (int i = 0; i < w_cnt; ++i) {
        const int e = cold_experts[w_start + i];
        const int idx = layer * E + e;

        // Rare multi-atom TP=1 case: expert is already in persistent VRAM but needs in-place unpack.
        const int32_t existing_vs = vram_slot[idx];
        if (existing_vs >= 0) {
            vram_pin_step[existing_vs] = step_clock;
            vram_last_use[existing_vs] = step_clock;
            wave_slots[base_off + i] = existing_vs;
            wave_comp[base_off + i] = -1;
            wave_cookies[base_off + i] = 0;
            wave_rslots[base_off + i] = -1;
            if (wave_n_cmds != nullptr) wave_n_cmds[base_off + i] = 0;
            continue;
        }

        if (bypass_cap <= 0) {
            wave_slots[base_off + i] = -1;
            wave_comp[base_off + i] = -1;
            wave_cookies[base_off + i] = 0;
            wave_rslots[base_off + i] = -1;
            if (wave_n_cmds != nullptr) wave_n_cmds[base_off + i] = 0;
            continue;
        }

        const int32_t dst_slot = static_cast<int32_t>(bypass_base + slot_off + (i % bypass_cap));
        int32_t prev_cs = vram_slot_comp[dst_slot];
        if (prev_cs >= 0) {
            if (tail > start_tail) {
                commit_ring_tail(hdr, ring_cap, tail);
                start_tail = tail;
            }
            if (!wait_cookie_group(
                    hdr, comp, comp_slots, static_cast<uint32_t>(prev_cs),
                    read_n_cmds(vram_slot_n_cmds, dst_slot), vram_slot_cookie[dst_slot], is_dev)) {
                wave_slots[base_off + i] = -1;
                wave_comp[base_off + i] = -1;
                wave_cookies[base_off + i] = 0;
                wave_rslots[base_off + i] = -1;
                if (wave_n_cmds != nullptr) wave_n_cmds[base_off + i] = 0;
                continue;
            }
            vram_slot_comp[dst_slot] = -1;
            if (vram_slot_n_cmds != nullptr) vram_slot_n_cmds[dst_slot] = 0;
        }

        uint32_t cslot = 0;
        uint64_t cookie = 0;
        uint8_t n_cmds = 1;
        int32_t rslot = ram_slot[idx];
        bool submitted = false;
        if (rslot >= 0) {
            submitted = submit_expert_host_to_dev(
                hdr, ring_cap, comp, comp_slots, is_dev, comp_slot_expected,
                tail, cached_head, dir_meta, atom_cfg,
                idx, rslot, dst_slot, slab_bytes, PRIO_DEMAND, epoch, true,
                ram_slot_format, vram_slot_needs_unpack, cslot, cookie, n_cmds,
                vram_slot_byte_off, ram_slot_byte_off, expert_rate_all, rate_bytes);
        } else {
            submitted = submit_expert_disk_to_dev(
                hdr, ring_cap, comp, comp_slots, is_dev, comp_slot_expected,
                tail, cached_head, dir_meta, atom_cfg,
                idx, dst_slot, -1, slab_bytes, PRIO_DEMAND, epoch, true,
                vram_slot_needs_unpack, ram_slot_format, cslot, cookie, n_cmds,
                vram_slot_byte_off, ram_slot_byte_off, expert_rate_all, rate_bytes);
        }
        if (!submitted) {
            wave_slots[base_off + i] = -1;
            wave_comp[base_off + i] = -1;
            wave_cookies[base_off + i] = 0;
            wave_rslots[base_off + i] = -1;
            if (wave_n_cmds != nullptr) wave_n_cmds[base_off + i] = 0;
            continue;
        }

        int32_t old_idx = vram_owner[dst_slot];
        if (old_idx >= 0 && inflight_slot[old_idx] == dst_slot && inflight_is_bypass[old_idx] == 1) {
            inflight_slot[old_idx] = -1;
            inflight_is_bypass[old_idx] = 0;
            if (inflight_n_cmds != nullptr) inflight_n_cmds[old_idx] = 0;
        }
        vram_owner[dst_slot] = -1;
        vram_pin_step[dst_slot] = step_clock;
        vram_last_use[dst_slot] = step_clock;

        if (rslot >= 0) {
            ram_last_use[rslot] = step_clock;
            ram_slot_comp[rslot] = static_cast<int32_t>(cslot);
            ram_slot_cookie[rslot] = cookie;
            if (ram_slot_n_cmds != nullptr) ram_slot_n_cmds[rslot] = n_cmds;
            dir_meta[14] += 1;
        } else {
            dir_meta[15] += 1;
        }

        vram_slot_comp[dst_slot] = static_cast<int32_t>(cslot);
        vram_slot_cookie[dst_slot] = cookie;
        if (vram_slot_n_cmds != nullptr) vram_slot_n_cmds[dst_slot] = n_cmds;
        wave_slots[base_off + i] = dst_slot;
        wave_comp[base_off + i] = static_cast<int32_t>(cslot);
        wave_cookies[base_off + i] = cookie;
        wave_rslots[base_off + i] = rslot;
        if (wave_n_cmds != nullptr) wave_n_cmds[base_off + i] = n_cmds;
    }

    if (tail > start_tail) {
        commit_ring_tail(hdr, ring_cap, tail);
    }
}

template <bool IS_BVT33>
__global__ void tiered_moe_trellis_tiled_plan_kernel(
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
    int32_t* admit_score,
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
    int32_t* out_pass0_ids,
    float* out_pass0_weights,
    int32_t* cold_experts,
    int32_t* cold_count,
    int32_t* wave_slots,
    int32_t* wave_comp,
    uint64_t* wave_cookies,
    int32_t* wave_rslots,
    uint8_t* wave_n_cmds,
    const int64_t* vram_slot_byte_off,
    const int64_t* ram_slot_byte_off,
    const int32_t* expert_rate_all,
    const int64_t* rate_bytes,
    int64_t* layer_w13_base_upload,
    int64_t* layer_w2_base,
    const int64_t* rate_w1_bytes,
    const int64_t* rate_atom_bytes,
    int64_t* w1_offsets_1,
    int64_t* w2_offsets_1,
    int layer, int E, int T_cap, int top_k, int wave_cap,
    CanonicalAtomConfig atom_cfg
) {
    if (blockIdx.x != 0) return;
    const int tid = threadIdx.x;
    const int n_tok = (num_valid_tokens_ptr != nullptr)
        ? min(T_cap, max(0, *num_valid_tokens_ptr))
        : T_cap;
    const int total_rk = T_cap * top_k;
    const int valid_rk = n_tok * top_k;

    if (dir_meta[0] <= 0) {
        for (int e = tid; e < E; e += 256) {
            if constexpr (IS_BVT33) {
                const int32_t cls = expert_rate_all[layer * E + e];
                bind_bvt33_expert_offsets(
                    e, 0LL, rate_w1_bytes[cls], rate_atom_bytes[cls],
                    layer_w13_base_upload, layer_w2_base, w1_offsets_1, w2_offsets_1);
            } else {
                layer_w13_base_upload[2 * e + 0] = 0;
                layer_w13_base_upload[2 * e + 1] = 0;
                layer_w2_base[e] = 0;
            }
        }
        for (int i = tid; i < total_rk; i += 256) {
            int e = (i < valid_rk) ? route_ids[i] : -1;
            if (e >= 0 && e < E) {
                out_pass0_ids[i] = e;
                out_pass0_weights[i] = route_weights[i];
            } else {
                out_pass0_ids[i] = -1;
                out_pass0_weights[i] = 0.0f;
            }
        }
        if (tid == 0) *cold_count = 0;
        return;
    }

    __shared__ uint8_t s_active[SMEM_CAP];
    __shared__ uint8_t s_is_hit[SMEM_CAP];
    __shared__ uint64_t s_step_clock;
    __shared__ int32_t s_is_dev;
    __shared__ uint64_t* s_comp;
    __shared__ uint32_t s_comp_slots;

    const bool full_res = (dir_meta[12] != 0);
    const int64_t slab_bytes = dir_meta[2];

    for (int e = tid; e < E; e += 256) {
        s_active[e] = 0;
        s_is_hit[e] = 0;
    }
    if (tid == 0 && !full_res) {
        auto* hdr = reinterpret_cast<ControlHeader*>(control_raw);
        s_step_clock = static_cast<uint64_t>(++dir_meta[7]);
        bool dev_c = is_dev_completions(hdr, dev_comp);
        s_is_dev = dev_c ? 1 : 0;
        s_comp = dev_c ? dev_comp : completions_ptr(hdr, dev_comp);
        s_comp_slots = hdr->completion_slots;
    }
    __syncthreads();

    for (int i = tid; i < valid_rk; i += 256) {
        int e = route_ids[i];
        if (e >= 0 && e < E) {
            s_active[e] = 1;
        }
    }
    __syncthreads();

    if (full_res) {
        for (int e = tid; e < E; e += 256) {
            if (s_active[e] == 0) continue;
            const int idx = layer * E + e;
            const int32_t vs = vram_slot[idx];
            if (vs >= 0) {
                const int64_t byte_off = static_cast<int64_t>(slot_byte_off(vs, slab_bytes, vram_slot_byte_off));
                if constexpr (IS_BVT33) {
                    const int32_t cls = expert_rate_all[idx];
                    bind_bvt33_expert_offsets(
                        e, byte_off, rate_w1_bytes[cls], rate_atom_bytes[cls],
                        layer_w13_base_upload, layer_w2_base, w1_offsets_1, w2_offsets_1);
                } else {
                    const int64_t nbytes = static_cast<int64_t>(expert_extent_bytes(idx, slab_bytes, expert_rate_all, rate_bytes));
                    const int64_t base_u32 = byte_off >> 2;
                    const int64_t proj_u32 = nbytes / 12;
                    layer_w13_base_upload[2 * e + 0] = base_u32;
                    layer_w13_base_upload[2 * e + 1] = base_u32 + proj_u32;
                    layer_w2_base[e] = base_u32 + 2 * proj_u32;
                }
            }
        }
        for (int i = tid; i < total_rk; i += 256) {
            int e = (i < valid_rk) ? route_ids[i] : -1;
            if (e >= 0 && e < E) {
                out_pass0_ids[i] = e;
                out_pass0_weights[i] = route_weights[i];
            } else {
                out_pass0_ids[i] = -1;
                out_pass0_weights[i] = 0.0f;
            }
        }
        if (tid == 0) *cold_count = 0;
        return;
    }

    auto* hdr = reinterpret_cast<ControlHeader*>(control_raw);
    const uint64_t step_clock = s_step_clock;
    const bool is_dev = (s_is_dev != 0);
    uint64_t* comp = s_comp;
    const uint32_t comp_slots = s_comp_slots;

    for (int e = tid; e < E; e += 256) {
        if (s_active[e] == 0) continue;
        const int idx = layer * E + e;
        int32_t r_inf = ram_inflight_slot[idx];
        if (r_inf >= 0 && slot_group_done(
                comp, comp_slots, ram_inflight_comp[idx],
                read_n_cmds(ram_inflight_n_cmds, idx), ram_inflight_cookie[idx], is_dev)) {
            ram_slot[idx] = r_inf;
            ram_owner[r_inf] = e;
            if (ram_slot_comp[r_inf] == ram_inflight_comp[idx]) {
                ram_slot_comp[r_inf] = -1;
                if (ram_slot_n_cmds != nullptr) ram_slot_n_cmds[r_inf] = 0;
            }
            ram_inflight_slot[idx] = -1;
            if (ram_inflight_n_cmds != nullptr) ram_inflight_n_cmds[idx] = 0;
        }
        int32_t v_inf = inflight_slot[idx];
        if (v_inf >= 0) {
            bool done = slot_group_done(
                comp, comp_slots, inflight_comp[idx],
                read_n_cmds(inflight_n_cmds, idx), inflight_cookie[idx], is_dev);
            if (!done) {
                done = wait_cookie_group(
                    hdr, comp, comp_slots, static_cast<uint32_t>(inflight_comp[idx]),
                    read_n_cmds(inflight_n_cmds, idx), inflight_cookie[idx], is_dev);
            }
            if (done) {
                if (inflight_is_bypass[idx] == 0) {
                    vram_slot[idx] = v_inf;
                    vram_owner[v_inf] = e;
                } else if (vram_owner[v_inf] == idx) {
                    vram_owner[v_inf] = -1;
                }
                if (vram_slot_comp[v_inf] == inflight_comp[idx]) {
                    vram_slot_comp[v_inf] = -1;
                    if (vram_slot_n_cmds != nullptr) vram_slot_n_cmds[v_inf] = 0;
                }
                inflight_slot[idx] = -1;
                inflight_is_bypass[idx] = 0;
                if (inflight_n_cmds != nullptr) inflight_n_cmds[idx] = 0;
            } else {
                if (vram_owner[v_inf] == e || vram_owner[v_inf] == idx) vram_owner[v_inf] = -1;
                if (vram_slot_comp[v_inf] == inflight_comp[idx]) {
                    vram_slot_comp[v_inf] = -1;
                    if (vram_slot_n_cmds != nullptr) vram_slot_n_cmds[v_inf] = 0;
                }
                inflight_slot[idx] = -1;
                inflight_is_bypass[idx] = 0;
                if (inflight_n_cmds != nullptr) inflight_n_cmds[idx] = 0;
            }
        }
        if (admit_score[idx] < ADMIT_MAX_FREQ) admit_score[idx] += 1;
        const int32_t vs = vram_slot[idx];
        const bool ready_hit = (vs >= 0)
            && (IS_BVT33 || vram_slot_needs_unpack == nullptr || vram_slot_needs_unpack[vs] == 0);
        if (ready_hit) {
            vram_pin_step[vs] = step_clock;
            vram_last_use[vs] = step_clock;
            int32_t rs_hit = ram_slot[idx];
            if (rs_hit >= 0) ram_last_use[rs_hit] = step_clock;
            const int64_t byte_off = static_cast<int64_t>(slot_byte_off(vs, slab_bytes, vram_slot_byte_off));
            if constexpr (IS_BVT33) {
                const int32_t cls = expert_rate_all[idx];
                bind_bvt33_expert_offsets(
                    e, byte_off, rate_w1_bytes[cls], rate_atom_bytes[cls],
                    layer_w13_base_upload, layer_w2_base, w1_offsets_1, w2_offsets_1);
            } else {
                const int64_t nbytes = static_cast<int64_t>(expert_extent_bytes(idx, slab_bytes, expert_rate_all, rate_bytes));
                const int64_t base_u32 = byte_off >> 2;
                const int64_t proj_u32 = nbytes / 12;
                layer_w13_base_upload[2 * e + 0] = base_u32;
                layer_w13_base_upload[2 * e + 1] = base_u32 + proj_u32;
                layer_w2_base[e] = base_u32 + 2 * proj_u32;
            }
            s_is_hit[e] = 1;
        }
    }
    __syncthreads();

    if (tid == 0) {
        int n_cold = 0;
        int n_hits = 0;
        for (int e = 0; e < E; ++e) {
            if (s_active[e] == 0) continue;
            if (s_is_hit[e] != 0) {
                ++n_hits;
            } else {
                cold_experts[n_cold++] = e;
            }
        }
        dir_meta[13] += n_hits;
        *cold_count = n_cold;
        const int w0_cnt = min(n_cold, wave_cap);
        if (w0_cnt > 0) {
            issue_trellis_wave_dma(
                hdr, comp, is_dev, dir_meta, vram_slot, ram_slot,
                inflight_slot, inflight_is_bypass,
                vram_owner, vram_last_use, vram_pin_step, vram_slot_comp, vram_slot_cookie,
                ram_last_use, ram_slot_comp, ram_slot_cookie,
                vram_slot_n_cmds, ram_slot_n_cmds, inflight_n_cmds, ram_slot_format, vram_slot_needs_unpack,
                comp_slot_expected,
                vram_slot_byte_off, ram_slot_byte_off, expert_rate_all, rate_bytes,
                cold_experts, wave_slots, wave_comp, wave_cookies, wave_rslots, wave_n_cmds,
                layer, E, 0, w0_cnt, 0, wave_cap, step_clock, atom_cfg);
        }
    }
    __syncthreads();

    for (int i = tid; i < total_rk; i += 256) {
        if (i < valid_rk) {
            int e = route_ids[i];
            if (e >= 0 && e < E && s_is_hit[e] != 0) {
                out_pass0_ids[i] = e;
                out_pass0_weights[i] = route_weights[i];
                continue;
            }
        }
        out_pass0_ids[i] = -1;
        out_pass0_weights[i] = 0.0f;
    }
}

template <bool IS_BVT33>
__global__ void tiered_moe_trellis_tiled_wave_prepare_kernel(
    uint8_t* control_raw,
    uint64_t* dev_comp,
    int64_t* dir_meta,
    const int32_t* vram_slot,
    const int32_t* ram_slot,
    int32_t* inflight_slot,
    int32_t* inflight_is_bypass,
    int32_t* vram_owner,
    uint64_t* vram_last_use,
    uint64_t* vram_pin_step,
    int32_t* vram_slot_comp,
    uint64_t* vram_slot_cookie,
    uint64_t* ram_last_use,
    int32_t* ram_slot_comp,
    uint64_t* ram_slot_cookie,
    uint8_t* vram_slot_n_cmds,
    uint8_t* ram_slot_n_cmds,
    uint8_t* inflight_n_cmds,
    uint8_t* ram_slot_format,
    uint8_t* vram_slot_needs_unpack,
    uint64_t* comp_slot_expected,
    const int32_t* route_ids,
    const float* route_weights,
    const int32_t* num_valid_tokens_ptr,
    int32_t* out_wave_ids,
    float* out_wave_weights,
    int32_t* active_flag,
    int32_t* active_count,
    int32_t* active_expert_ids,
    int32_t* gather_src_slots,
    const int32_t* cold_experts,
    const int32_t* cold_count,
    int32_t* wave_slots,
    int32_t* wave_comp,
    uint64_t* wave_cookies,
    int32_t* wave_rslots,
    uint8_t* wave_n_cmds,
    const int64_t* vram_slot_byte_off,
    const int64_t* ram_slot_byte_off,
    const int32_t* expert_rate_all,
    const int64_t* rate_bytes,
    int64_t* layer_w13_base_upload,
    int64_t* layer_w2_base,
    const int64_t* rate_w1_bytes,
    const int64_t* rate_atom_bytes,
    int64_t* w1_offsets_1,
    int64_t* w2_offsets_1,
    int layer, int E, int T_cap, int top_k, int wave_idx, int wave_cap,
    CanonicalAtomConfig atom_cfg
) {
    if (blockIdx.x != 0) return;
    const int tid = threadIdx.x;
    const int n_tok = (num_valid_tokens_ptr != nullptr)
        ? min(T_cap, max(0, *num_valid_tokens_ptr))
        : T_cap;
    const int total_rk = T_cap * top_k;
    const int valid_rk = n_tok * top_k;

    const int n_cold = (dir_meta[0] <= 0 || dir_meta[12] != 0) ? 0 : *cold_count;
    const int w_start = wave_idx * wave_cap;
    const int w_cnt = min(wave_cap, max(0, n_cold - w_start));
    if (w_cnt <= 0) {
        if (tid == 0) {
            *active_flag = 0;
            *active_count = 0;
        }
        for (int i = tid; i < total_rk; i += 256) {
            out_wave_ids[i] = -1;
            out_wave_weights[i] = 0.0f;
        }
        return;
    }

    __shared__ uint8_t s_in_wave[SMEM_CAP];
    __shared__ int32_t s_is_dev;
    __shared__ uint64_t* s_comp;
    __shared__ uint32_t s_comp_slots;
    __shared__ uint64_t s_step_clock;
    __shared__ int32_t s_double_buf;
    __shared__ int32_t s_any_valid;

    for (int e = tid; e < E; e += 256) s_in_wave[e] = 0;
    auto* hdr = reinterpret_cast<ControlHeader*>(control_raw);
    if (tid == 0) {
        s_any_valid = 0;
        bool dev_c = is_dev_completions(hdr, dev_comp);
        s_is_dev = dev_c ? 1 : 0;
        s_comp = dev_c ? dev_comp : completions_ptr(hdr, dev_comp);
        s_comp_slots = hdr->completion_slots;
        s_step_clock = static_cast<uint64_t>(dir_meta[7]);
        s_double_buf = (dir_meta[6] >= static_cast<int64_t>(2 * wave_cap)) ? 1 : 0;
        if (wave_idx > 0 && s_double_buf == 0) {
            issue_trellis_wave_dma(
                hdr, s_comp, dev_c, dir_meta, vram_slot, ram_slot,
                inflight_slot, inflight_is_bypass,
                vram_owner, vram_last_use, vram_pin_step, vram_slot_comp, vram_slot_cookie,
                ram_last_use, ram_slot_comp, ram_slot_cookie,
                vram_slot_n_cmds, ram_slot_n_cmds, inflight_n_cmds, ram_slot_format, vram_slot_needs_unpack,
                comp_slot_expected,
                vram_slot_byte_off, ram_slot_byte_off, expert_rate_all, rate_bytes,
                cold_experts, wave_slots, wave_comp, wave_cookies, wave_rslots, wave_n_cmds,
                layer, E, w_start, w_cnt, 0, wave_cap, s_step_clock, atom_cfg);
        }
    }
    __syncthreads();

    const bool is_dev = (s_is_dev != 0);
    uint64_t* comp = s_comp;
    const uint32_t comp_slots = s_comp_slots;
    const int64_t slab_bytes = dir_meta[2];
    const int buf_idx = (s_double_buf != 0) ? (wave_idx & 1) : 0;
    const int base_off = buf_idx * wave_cap;

    for (int u = tid; u < w_cnt; u += 256) {
        const int e = cold_experts[w_start + u];
        const int idx = layer * E + e;
        const int32_t s = wave_slots[base_off + u];
        const int32_t cs = wave_comp[base_off + u];
        const uint64_t ck = wave_cookies[base_off + u];
        const int32_t rs = wave_rslots[base_off + u];
        bool ok = (s >= 0);
        if (ok && cs >= 0) {
            ok = wait_cookie_group(
                hdr, comp, comp_slots, static_cast<uint32_t>(cs),
                read_n_cmds(wave_n_cmds, base_off + u), ck, is_dev);
            if (ok) {
                vram_slot_comp[s] = -1;
                if (vram_slot_n_cmds != nullptr) vram_slot_n_cmds[s] = 0;
                if (rs >= 0 && ram_slot_comp[rs] == cs) {
                    ram_slot_comp[rs] = -1;
                    if (ram_slot_n_cmds != nullptr) ram_slot_n_cmds[rs] = 0;
                }
            } else {
                wave_slots[base_off + u] = -1;
                if (vram_slot_comp[s] == cs) {
                    vram_slot_comp[s] = -1;
                    if (vram_slot_n_cmds != nullptr) vram_slot_n_cmds[s] = 0;
                }
                if (rs >= 0 && ram_slot_comp[rs] == cs) {
                    ram_slot_comp[rs] = -1;
                    if (ram_slot_n_cmds != nullptr) ram_slot_n_cmds[rs] = 0;
                }
            }
        }
        if (ok) {
            active_expert_ids[u] = e;
            gather_src_slots[u] = s;
            const int64_t byte_off = static_cast<int64_t>(slot_byte_off(s, slab_bytes, vram_slot_byte_off));
            if constexpr (IS_BVT33) {
                const int32_t cls = expert_rate_all[idx];
                bind_bvt33_expert_offsets(
                    e, byte_off, rate_w1_bytes[cls], rate_atom_bytes[cls],
                    layer_w13_base_upload, layer_w2_base, w1_offsets_1, w2_offsets_1);
            } else {
                const int64_t nbytes = static_cast<int64_t>(expert_extent_bytes(idx, slab_bytes, expert_rate_all, rate_bytes));
                const int64_t base_u32 = byte_off >> 2;
                const int64_t proj_u32 = nbytes / 12;
                layer_w13_base_upload[2 * e + 0] = base_u32;
                layer_w13_base_upload[2 * e + 1] = base_u32 + proj_u32;
                layer_w2_base[e] = base_u32 + 2 * proj_u32;
            }
            s_in_wave[e] = 1;
            atomicOr(&s_any_valid, 1);
        } else {
            active_expert_ids[u] = e;
            gather_src_slots[u] = -1;
        }
    }
    __syncthreads();

    if (tid == 0) {
        *active_flag = s_any_valid;
        *active_count = (s_any_valid != 0) ? w_cnt : 0;
        if (s_double_buf != 0) {
            const int next_start = (wave_idx + 1) * wave_cap;
            const int next_cnt = min(wave_cap, max(0, n_cold - next_start));
            if (next_cnt > 0) {
                issue_trellis_wave_dma(
                    hdr, comp, is_dev, dir_meta, vram_slot, ram_slot,
                    inflight_slot, inflight_is_bypass,
                    vram_owner, vram_last_use, vram_pin_step, vram_slot_comp, vram_slot_cookie,
                    ram_last_use, ram_slot_comp, ram_slot_cookie,
                    vram_slot_n_cmds, ram_slot_n_cmds, inflight_n_cmds, ram_slot_format, vram_slot_needs_unpack,
                    comp_slot_expected,
                    vram_slot_byte_off, ram_slot_byte_off, expert_rate_all, rate_bytes,
                    cold_experts, wave_slots, wave_comp, wave_cookies, wave_rslots, wave_n_cmds,
                    layer, E, next_start, next_cnt, (wave_idx + 1) & 1, wave_cap, s_step_clock, atom_cfg);
            }
        }
    }

    for (int i = tid; i < total_rk; i += 256) {
        if (i < valid_rk) {
            int e = route_ids[i];
            if (e >= 0 && e < E && s_in_wave[e] != 0) {
                out_wave_ids[i] = e;
                out_wave_weights[i] = route_weights[i];
                continue;
            }
        }
        out_wave_ids[i] = -1;
        out_wave_weights[i] = 0.0f;
    }
}

__global__ void tiered_moe_add_bf16_if_active_kernel(
    __nv_bfloat16* __restrict__ dst,
    const __nv_bfloat16* __restrict__ src,
    const int32_t* __restrict__ active_flag,
    int64_t numel
) {
    if (*active_flag == 0) return;
    const int64_t vec_n = numel >> 3;
    uint4* d4 = reinterpret_cast<uint4*>(dst);
    const uint4* s4 = reinterpret_cast<const uint4*>(src);
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < vec_n; i += stride) {
        uint4 vd = d4[i];
        uint4 vs = s4[i];
        __nv_bfloat162* pd = reinterpret_cast<__nv_bfloat162*>(&vd);
        const __nv_bfloat162* ps = reinterpret_cast<const __nv_bfloat162*>(&vs);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float2 fd = __bfloat1622float2(pd[k]);
            float2 fs = __bfloat1622float2(ps[k]);
            pd[k] = __float22bfloat162_rn(make_float2(fd.x + fs.x, fd.y + fs.y));
        }
        d4[i] = vd;
    }
    const int64_t tail_base = vec_n << 3;
    const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (tail_base + tid < numel) {
        dst[tail_base + tid] = __float2bfloat16(
            __bfloat162float(dst[tail_base + tid]) + __bfloat162float(src[tail_base + tid]));
    }
}

void tiered_moe_trellis_tiled_plan(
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
    torch::Tensor out_pass0_ids, torch::Tensor out_pass0_weights,
    torch::Tensor cold_experts, torch::Tensor cold_count,
    torch::Tensor wave_slots, torch::Tensor wave_comp, torch::Tensor wave_cookies, torch::Tensor wave_rslots,
    torch::Tensor vram_slot_byte_off, torch::Tensor ram_slot_byte_off,
    torch::Tensor expert_rate_all, torch::Tensor rate_bytes,
    torch::Tensor layer_w13_base_upload, torch::Tensor layer_w2_base,
    int layer, int E, int wave_cap,
    c10::optional<torch::Tensor> vram_slot_n_cmds,
    c10::optional<torch::Tensor> ram_slot_n_cmds,
    c10::optional<torch::Tensor> inflight_n_cmds,
    c10::optional<torch::Tensor> ram_inflight_n_cmds,
    c10::optional<torch::Tensor> ram_slot_format,
    c10::optional<torch::Tensor> vram_slot_needs_unpack,
    c10::optional<torch::Tensor> wave_n_cmds,
    int atoms_per_expert,
    c10::optional<torch::Tensor> comp_slot_expected
) {
    CanonicalAtomConfig atom_cfg = make_validated_canonical_atom_config(
        atoms_per_expert, 0, 0, "tiered_moe_trellis_tiled_plan", true);
    uint64_t* comp_expected_ptr = extract_comp_slot_expected_ptr(
        comp_slot_expected, dev_comp, "tiered_moe_trellis_tiled_plan");
    auto stream = c10::cuda::getCurrentCUDAStream();
    int T_cap = static_cast<int>(route_ids.size(0));
    int top_k = static_cast<int>(route_ids.size(1));
    const int32_t* nv_ptr = num_valid_tokens.has_value() ? num_valid_tokens->data_ptr<int32_t>() : nullptr;
    tiered_moe_trellis_tiled_plan_kernel<false><<<1, 256, 0, stream>>>(
        control.data_ptr<uint8_t>(),
        reinterpret_cast<uint64_t*>(dev_comp.data_ptr<int64_t>()),
        dir_meta.data_ptr<int64_t>(),
        vram_slot.data_ptr<int32_t>(), ram_slot.data_ptr<int32_t>(),
        inflight_slot.data_ptr<int32_t>(), inflight_is_bypass.data_ptr<int32_t>(),
        inflight_comp.data_ptr<int32_t>(), reinterpret_cast<uint64_t*>(inflight_cookie.data_ptr<int64_t>()),
        ram_inflight_slot.data_ptr<int32_t>(), ram_inflight_comp.data_ptr<int32_t>(),
        reinterpret_cast<uint64_t*>(ram_inflight_cookie.data_ptr<int64_t>()),
        admit_score.data_ptr<int32_t>(),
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
        out_pass0_ids.data_ptr<int32_t>(), out_pass0_weights.data_ptr<float>(),
        cold_experts.data_ptr<int32_t>(), cold_count.data_ptr<int32_t>(),
        wave_slots.data_ptr<int32_t>(), wave_comp.data_ptr<int32_t>(),
        reinterpret_cast<uint64_t*>(wave_cookies.data_ptr<int64_t>()),
        wave_rslots.data_ptr<int32_t>(),
        wave_n_cmds.has_value() ? wave_n_cmds->data_ptr<uint8_t>() : nullptr,
        vram_slot_byte_off.data_ptr<int64_t>(), ram_slot_byte_off.data_ptr<int64_t>(),
        expert_rate_all.data_ptr<int32_t>(), rate_bytes.data_ptr<int64_t>(),
        layer_w13_base_upload.data_ptr<int64_t>(), layer_w2_base.data_ptr<int64_t>(),
        nullptr, nullptr, nullptr, nullptr,
        layer, E, T_cap, top_k, wave_cap, atom_cfg);
}

void tiered_moe_trellis_tiled_wave_prepare(
    torch::Tensor control, torch::Tensor dev_comp, torch::Tensor dir_meta,
    torch::Tensor vram_slot, torch::Tensor ram_slot,
    torch::Tensor inflight_slot, torch::Tensor inflight_is_bypass,
    torch::Tensor vram_owner, torch::Tensor vram_last_use, torch::Tensor vram_pin_step,
    torch::Tensor vram_slot_comp, torch::Tensor vram_slot_cookie,
    torch::Tensor ram_owner, torch::Tensor ram_last_use,
    torch::Tensor ram_slot_comp, torch::Tensor ram_slot_cookie,
    torch::Tensor route_ids, torch::Tensor route_weights,
    c10::optional<torch::Tensor> num_valid_tokens,
    torch::Tensor out_wave_ids, torch::Tensor out_wave_weights,
    torch::Tensor active_flag,
    torch::Tensor active_count, torch::Tensor active_expert_ids, torch::Tensor gather_src_slots,
    torch::Tensor cold_experts, torch::Tensor cold_count,
    torch::Tensor wave_slots, torch::Tensor wave_comp, torch::Tensor wave_cookies, torch::Tensor wave_rslots,
    torch::Tensor vram_slot_byte_off, torch::Tensor ram_slot_byte_off,
    torch::Tensor expert_rate_all, torch::Tensor rate_bytes,
    torch::Tensor layer_w13_base_upload, torch::Tensor layer_w2_base,
    int layer, int E, int wave_idx, int wave_cap,
    c10::optional<torch::Tensor> vram_slot_n_cmds,
    c10::optional<torch::Tensor> ram_slot_n_cmds,
    c10::optional<torch::Tensor> inflight_n_cmds,
    c10::optional<torch::Tensor> ram_slot_format,
    c10::optional<torch::Tensor> vram_slot_needs_unpack,
    c10::optional<torch::Tensor> wave_n_cmds,
    c10::optional<torch::Tensor> device_pool,
    c10::optional<torch::Tensor> unpack_scratch,
    int atoms_per_expert,
    int hidden_size,
    int enable_ram_writeback,
    c10::optional<torch::Tensor> comp_slot_expected
) {
    CanonicalAtomConfig atom_cfg = make_validated_canonical_atom_config(
        atoms_per_expert, 0, 0, "tiered_moe_trellis_tiled_wave_prepare", true);
    uint64_t* comp_expected_ptr = extract_comp_slot_expected_ptr(
        comp_slot_expected, dev_comp, "tiered_moe_trellis_tiled_wave_prepare");
    if (atoms_per_expert > 1) {
        // Pre-materialize post-wait unpack kernels before launching the blocking wait kernel
        // so CUDA lazy module loading cannot deadlock against the concurrent host DMA stream.
        prematerialize_trellis_unpack_kernels();
    }
    auto stream = c10::cuda::getCurrentCUDAStream();
    int T_cap = static_cast<int>(route_ids.size(0));
    int top_k = static_cast<int>(route_ids.size(1));
    const int32_t* nv_ptr = num_valid_tokens.has_value() ? num_valid_tokens->data_ptr<int32_t>() : nullptr;
    tiered_moe_trellis_tiled_wave_prepare_kernel<false><<<1, 256, 0, stream>>>(
        control.data_ptr<uint8_t>(),
        reinterpret_cast<uint64_t*>(dev_comp.data_ptr<int64_t>()),
        dir_meta.data_ptr<int64_t>(),
        vram_slot.data_ptr<int32_t>(), ram_slot.data_ptr<int32_t>(),
        inflight_slot.data_ptr<int32_t>(), inflight_is_bypass.data_ptr<int32_t>(),
        vram_owner.data_ptr<int32_t>(), reinterpret_cast<uint64_t*>(vram_last_use.data_ptr<int64_t>()),
        reinterpret_cast<uint64_t*>(vram_pin_step.data_ptr<int64_t>()),
        vram_slot_comp.data_ptr<int32_t>(), reinterpret_cast<uint64_t*>(vram_slot_cookie.data_ptr<int64_t>()),
        reinterpret_cast<uint64_t*>(ram_last_use.data_ptr<int64_t>()),
        ram_slot_comp.data_ptr<int32_t>(), reinterpret_cast<uint64_t*>(ram_slot_cookie.data_ptr<int64_t>()),
        vram_slot_n_cmds.has_value() ? vram_slot_n_cmds->data_ptr<uint8_t>() : nullptr,
        ram_slot_n_cmds.has_value() ? ram_slot_n_cmds->data_ptr<uint8_t>() : nullptr,
        inflight_n_cmds.has_value() ? inflight_n_cmds->data_ptr<uint8_t>() : nullptr,
        ram_slot_format.has_value() ? ram_slot_format->data_ptr<uint8_t>() : nullptr,
        vram_slot_needs_unpack.has_value() ? vram_slot_needs_unpack->data_ptr<uint8_t>() : nullptr,
        comp_expected_ptr,
        route_ids.data_ptr<int32_t>(), route_weights.data_ptr<float>(), nv_ptr,
        out_wave_ids.data_ptr<int32_t>(), out_wave_weights.data_ptr<float>(),
        active_flag.data_ptr<int32_t>(),
        active_count.data_ptr<int32_t>(), active_expert_ids.data_ptr<int32_t>(), gather_src_slots.data_ptr<int32_t>(),
        cold_experts.data_ptr<int32_t>(), cold_count.data_ptr<int32_t>(),
        wave_slots.data_ptr<int32_t>(), wave_comp.data_ptr<int32_t>(),
        reinterpret_cast<uint64_t*>(wave_cookies.data_ptr<int64_t>()),
        wave_rslots.data_ptr<int32_t>(),
        wave_n_cmds.has_value() ? wave_n_cmds->data_ptr<uint8_t>() : nullptr,
        vram_slot_byte_off.data_ptr<int64_t>(), ram_slot_byte_off.data_ptr<int64_t>(),
        expert_rate_all.data_ptr<int32_t>(), rate_bytes.data_ptr<int64_t>(),
        layer_w13_base_upload.data_ptr<int64_t>(), layer_w2_base.data_ptr<int64_t>(),
        nullptr, nullptr, nullptr, nullptr,
        layer, E, T_cap, top_k, wave_idx, wave_cap, atom_cfg);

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

void tiered_moe_add_bf16_if_active(
    torch::Tensor dst,
    torch::Tensor src,
    torch::Tensor active_flag
) {
    TORCH_CHECK(dst.is_contiguous() && src.is_contiguous(), "dst and src must be contiguous");
    TORCH_CHECK(dst.scalar_type() == torch::kBFloat16 && src.scalar_type() == torch::kBFloat16,
                "tiered_moe_add_bf16_if_active requires bfloat16 tensors");
    const int64_t numel = dst.numel();
    TORCH_CHECK(src.numel() == numel, "dst and src numel mismatch");
    if (numel <= 0) return;
    const int64_t vec_n = (numel + 7) >> 3;
    const int grid = static_cast<int>(min(int64_t{512}, max(int64_t{1}, (vec_n + 255) / 256)));
    auto stream = c10::cuda::getCurrentCUDAStream();
    tiered_moe_add_bf16_if_active_kernel<<<grid, 256, 0, stream>>>(
        reinterpret_cast<__nv_bfloat16*>(dst.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(src.data_ptr()),
        active_flag.data_ptr<int32_t>(),
        numel);
}

void tiered_moe_bvt33_tiled_plan(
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
    torch::Tensor out_pass0_ids, torch::Tensor out_pass0_weights,
    torch::Tensor cold_experts, torch::Tensor cold_count,
    torch::Tensor wave_slots, torch::Tensor wave_comp, torch::Tensor wave_cookies, torch::Tensor wave_rslots,
    torch::Tensor vram_slot_byte_off, torch::Tensor ram_slot_byte_off,
    torch::Tensor expert_rate_all, torch::Tensor rate_bytes,
    torch::Tensor rate_w1_bytes, torch::Tensor rate_atom_bytes,
    torch::Tensor w1_offsets_0, torch::Tensor w2_offsets_0,
    int layer, int E, int wave_cap,
    c10::optional<torch::Tensor> w1_offsets_1,
    c10::optional<torch::Tensor> w2_offsets_1,
    c10::optional<torch::Tensor> vram_slot_n_cmds,
    c10::optional<torch::Tensor> ram_slot_n_cmds,
    c10::optional<torch::Tensor> inflight_n_cmds,
    c10::optional<torch::Tensor> ram_inflight_n_cmds,
    c10::optional<torch::Tensor> wave_n_cmds,
    int atoms_per_expert,
    c10::optional<torch::Tensor> comp_slot_expected
) {
    TORCH_CHECK(
        w1_offsets_1.has_value() == w2_offsets_1.has_value(),
        "tiered_moe_bvt33_tiled_plan: w1_offsets_1 and w2_offsets_1 must either both be set or both be None");
    CanonicalAtomConfig atom_cfg = make_validated_canonical_atom_config(
        atoms_per_expert, 0, 0, "tiered_moe_bvt33_tiled_plan", true);
    uint64_t* comp_expected_ptr = extract_comp_slot_expected_ptr(
        comp_slot_expected, dev_comp, "tiered_moe_bvt33_tiled_plan");
    auto stream = c10::cuda::getCurrentCUDAStream();
    int T_cap = static_cast<int>(route_ids.size(0));
    int top_k = static_cast<int>(route_ids.size(1));
    const int32_t* nv_ptr = num_valid_tokens.has_value() ? num_valid_tokens->data_ptr<int32_t>() : nullptr;
    tiered_moe_trellis_tiled_plan_kernel<true><<<1, 256, 0, stream>>>(
        control.data_ptr<uint8_t>(),
        reinterpret_cast<uint64_t*>(dev_comp.data_ptr<int64_t>()),
        dir_meta.data_ptr<int64_t>(),
        vram_slot.data_ptr<int32_t>(), ram_slot.data_ptr<int32_t>(),
        inflight_slot.data_ptr<int32_t>(), inflight_is_bypass.data_ptr<int32_t>(),
        inflight_comp.data_ptr<int32_t>(), reinterpret_cast<uint64_t*>(inflight_cookie.data_ptr<int64_t>()),
        ram_inflight_slot.data_ptr<int32_t>(), ram_inflight_comp.data_ptr<int32_t>(),
        reinterpret_cast<uint64_t*>(ram_inflight_cookie.data_ptr<int64_t>()),
        admit_score.data_ptr<int32_t>(),
        vram_owner.data_ptr<int32_t>(), reinterpret_cast<uint64_t*>(vram_last_use.data_ptr<int64_t>()),
        reinterpret_cast<uint64_t*>(vram_pin_step.data_ptr<int64_t>()),
        vram_slot_comp.data_ptr<int32_t>(), reinterpret_cast<uint64_t*>(vram_slot_cookie.data_ptr<int64_t>()),
        ram_owner.data_ptr<int32_t>(), reinterpret_cast<uint64_t*>(ram_last_use.data_ptr<int64_t>()),
        ram_slot_comp.data_ptr<int32_t>(), reinterpret_cast<uint64_t*>(ram_slot_cookie.data_ptr<int64_t>()),
        vram_slot_n_cmds.has_value() ? vram_slot_n_cmds->data_ptr<uint8_t>() : nullptr,
        ram_slot_n_cmds.has_value() ? ram_slot_n_cmds->data_ptr<uint8_t>() : nullptr,
        inflight_n_cmds.has_value() ? inflight_n_cmds->data_ptr<uint8_t>() : nullptr,
        ram_inflight_n_cmds.has_value() ? ram_inflight_n_cmds->data_ptr<uint8_t>() : nullptr,
        nullptr,
        nullptr,
        comp_expected_ptr,
        route_ids.data_ptr<int32_t>(), route_weights.data_ptr<float>(), nv_ptr,
        out_pass0_ids.data_ptr<int32_t>(), out_pass0_weights.data_ptr<float>(),
        cold_experts.data_ptr<int32_t>(), cold_count.data_ptr<int32_t>(),
        wave_slots.data_ptr<int32_t>(), wave_comp.data_ptr<int32_t>(),
        reinterpret_cast<uint64_t*>(wave_cookies.data_ptr<int64_t>()),
        wave_rslots.data_ptr<int32_t>(),
        wave_n_cmds.has_value() ? wave_n_cmds->data_ptr<uint8_t>() : nullptr,
        vram_slot_byte_off.data_ptr<int64_t>(), ram_slot_byte_off.data_ptr<int64_t>(),
        expert_rate_all.data_ptr<int32_t>(), rate_bytes.data_ptr<int64_t>(),
        w1_offsets_0.data_ptr<int64_t>(), w2_offsets_0.data_ptr<int64_t>(),
        rate_w1_bytes.data_ptr<int64_t>(), rate_atom_bytes.data_ptr<int64_t>(),
        w1_offsets_1.has_value() ? w1_offsets_1->data_ptr<int64_t>() : nullptr,
        w2_offsets_1.has_value() ? w2_offsets_1->data_ptr<int64_t>() : nullptr,
        layer, E, T_cap, top_k, wave_cap, atom_cfg);
}

void tiered_moe_bvt33_tiled_wave_prepare(
    torch::Tensor control, torch::Tensor dev_comp, torch::Tensor dir_meta,
    torch::Tensor vram_slot, torch::Tensor ram_slot,
    torch::Tensor inflight_slot, torch::Tensor inflight_is_bypass,
    torch::Tensor vram_owner, torch::Tensor vram_last_use, torch::Tensor vram_pin_step,
    torch::Tensor vram_slot_comp, torch::Tensor vram_slot_cookie,
    torch::Tensor ram_owner, torch::Tensor ram_last_use,
    torch::Tensor ram_slot_comp, torch::Tensor ram_slot_cookie,
    torch::Tensor route_ids, torch::Tensor route_weights,
    c10::optional<torch::Tensor> num_valid_tokens,
    torch::Tensor out_wave_ids, torch::Tensor out_wave_weights,
    torch::Tensor active_flag,
    torch::Tensor active_count, torch::Tensor active_expert_ids, torch::Tensor gather_src_slots,
    torch::Tensor cold_experts, torch::Tensor cold_count,
    torch::Tensor wave_slots, torch::Tensor wave_comp, torch::Tensor wave_cookies, torch::Tensor wave_rslots,
    torch::Tensor vram_slot_byte_off, torch::Tensor ram_slot_byte_off,
    torch::Tensor expert_rate_all, torch::Tensor rate_bytes,
    torch::Tensor rate_w1_bytes, torch::Tensor rate_atom_bytes,
    torch::Tensor w1_offsets_0, torch::Tensor w2_offsets_0,
    int layer, int E, int wave_idx, int wave_cap,
    c10::optional<torch::Tensor> w1_offsets_1,
    c10::optional<torch::Tensor> w2_offsets_1,
    c10::optional<torch::Tensor> vram_slot_n_cmds,
    c10::optional<torch::Tensor> ram_slot_n_cmds,
    c10::optional<torch::Tensor> inflight_n_cmds,
    c10::optional<torch::Tensor> wave_n_cmds,
    int atoms_per_expert,
    c10::optional<torch::Tensor> comp_slot_expected
) {
    (void)ram_owner;
    TORCH_CHECK(
        w1_offsets_1.has_value() == w2_offsets_1.has_value(),
        "tiered_moe_bvt33_tiled_wave_prepare: w1_offsets_1 and w2_offsets_1 must either both be set or both be None");
    CanonicalAtomConfig atom_cfg = make_validated_canonical_atom_config(
        atoms_per_expert, 0, 0, "tiered_moe_bvt33_tiled_wave_prepare", true);
    uint64_t* comp_expected_ptr = extract_comp_slot_expected_ptr(
        comp_slot_expected, dev_comp, "tiered_moe_bvt33_tiled_wave_prepare");
    auto stream = c10::cuda::getCurrentCUDAStream();
    int T_cap = static_cast<int>(route_ids.size(0));
    int top_k = static_cast<int>(route_ids.size(1));
    const int32_t* nv_ptr = num_valid_tokens.has_value() ? num_valid_tokens->data_ptr<int32_t>() : nullptr;
    tiered_moe_trellis_tiled_wave_prepare_kernel<true><<<1, 256, 0, stream>>>(
        control.data_ptr<uint8_t>(),
        reinterpret_cast<uint64_t*>(dev_comp.data_ptr<int64_t>()),
        dir_meta.data_ptr<int64_t>(),
        vram_slot.data_ptr<int32_t>(), ram_slot.data_ptr<int32_t>(),
        inflight_slot.data_ptr<int32_t>(), inflight_is_bypass.data_ptr<int32_t>(),
        vram_owner.data_ptr<int32_t>(), reinterpret_cast<uint64_t*>(vram_last_use.data_ptr<int64_t>()),
        reinterpret_cast<uint64_t*>(vram_pin_step.data_ptr<int64_t>()),
        vram_slot_comp.data_ptr<int32_t>(), reinterpret_cast<uint64_t*>(vram_slot_cookie.data_ptr<int64_t>()),
        reinterpret_cast<uint64_t*>(ram_last_use.data_ptr<int64_t>()),
        ram_slot_comp.data_ptr<int32_t>(), reinterpret_cast<uint64_t*>(ram_slot_cookie.data_ptr<int64_t>()),
        vram_slot_n_cmds.has_value() ? vram_slot_n_cmds->data_ptr<uint8_t>() : nullptr,
        ram_slot_n_cmds.has_value() ? ram_slot_n_cmds->data_ptr<uint8_t>() : nullptr,
        inflight_n_cmds.has_value() ? inflight_n_cmds->data_ptr<uint8_t>() : nullptr,
        nullptr,
        nullptr,
        comp_expected_ptr,
        route_ids.data_ptr<int32_t>(), route_weights.data_ptr<float>(), nv_ptr,
        out_wave_ids.data_ptr<int32_t>(), out_wave_weights.data_ptr<float>(),
        active_flag.data_ptr<int32_t>(),
        active_count.data_ptr<int32_t>(), active_expert_ids.data_ptr<int32_t>(), gather_src_slots.data_ptr<int32_t>(),
        cold_experts.data_ptr<int32_t>(), cold_count.data_ptr<int32_t>(),
        wave_slots.data_ptr<int32_t>(), wave_comp.data_ptr<int32_t>(),
        reinterpret_cast<uint64_t*>(wave_cookies.data_ptr<int64_t>()),
        wave_rslots.data_ptr<int32_t>(),
        wave_n_cmds.has_value() ? wave_n_cmds->data_ptr<uint8_t>() : nullptr,
        vram_slot_byte_off.data_ptr<int64_t>(), ram_slot_byte_off.data_ptr<int64_t>(),
        expert_rate_all.data_ptr<int32_t>(), rate_bytes.data_ptr<int64_t>(),
        w1_offsets_0.data_ptr<int64_t>(), w2_offsets_0.data_ptr<int64_t>(),
        rate_w1_bytes.data_ptr<int64_t>(), rate_atom_bytes.data_ptr<int64_t>(),
        w1_offsets_1.has_value() ? w1_offsets_1->data_ptr<int64_t>() : nullptr,
        w2_offsets_1.has_value() ? w2_offsets_1->data_ptr<int64_t>() : nullptr,
        layer, E, T_cap, top_k, wave_idx, wave_cap, atom_cfg);
}

}  // namespace tiered_moe
