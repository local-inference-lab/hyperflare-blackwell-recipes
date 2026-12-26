// SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
// SPDX-License-Identifier: Apache-2.0

#include "stream_ring.cuh"

#include "abi_ring.cuh"
#include "kernels_decl.cuh"
#include "prefill_workspace.cuh"
#include "rate_slabs.cuh"
#include "trellis_residency.cuh"
#include "unpack_trellismx.cuh"
#include "unpack_w4a8.cuh"
#include "vram_candidate.cuh"

namespace tiered_moe {

// ==================== Kernel 1: Startup Tuning Graph Initialization & Pre-Warm ====================

__global__ void tiered_moe_init_kernel(
    uint8_t* control_raw,
    uint64_t* dev_comp,
    int64_t* dir_meta,
    const float* layer_weights,
    const int32_t* priority_order,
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
    int64_t comp_slot_expected_len,
    int32_t* status_out,
    int L, int E, int64_t slab_bytes, int max_vram_slots, int max_ram_slots, int min_bypass, int s_active_max,
    CanonicalAtomConfig atom_cfg
) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;

    auto* hdr = reinterpret_cast<ControlHeader*>(control_raw);
    const uint32_t state = ld_acquire_sys_u32(&hdr->worker_state);
    const uint32_t abi = ld_acquire_sys_u32(&hdr->abi_version);
    if (abi == 0 && state == 0) {
        // Warmup/capture outside Helios runs against a zeroed control region.
        *status_out = 0;
        return;
    }
    if (abi != ABI_VERSION || state != STATE_RUNNING) {
        // Non-zero control header with non-running worker or incompatible ABI must fail startup.
        *status_out = 1;
        return;
    }

    const uint32_t comp_slots = hdr->completion_slots;
    if (!canonical_atom_config_valid(atom_cfg)) {
        *status_out = 1;
        return;
    }
    if (comp_slot_expected != nullptr && comp_slot_expected_len < static_cast<int64_t>(comp_slots)) {
        *status_out = 1;
        return;
    }
    const int disk_cmds = static_cast<int>(canonical_disk_cmds(atom_cfg));
    if (L <= 0 || E <= 0 || E > SMEM_CAP || slab_bytes <= 0
        || hdr->ring_capacity < static_cast<uint32_t>(2 * disk_cmds)
        || comp_slots < static_cast<uint32_t>(2 * disk_cmds)) {
        *status_out = 1;
        return;
    }
    if (atom_cfg.atoms_per_expert > 0) {
        const int64_t expected_slab =
            static_cast<int64_t>(atom_cfg.atoms_per_expert) * static_cast<int64_t>(atom_cfg.atom_bytes)
            + static_cast<int64_t>(atom_cfg.sfb_bytes);
        if (expected_slab != slab_bytes) {
            *status_out = 1;
            return;
        }
    }

    const bool is_dev = is_dev_completions(hdr, dev_comp);
    uint64_t* comp = completions_ptr(hdr, dev_comp);
    const uint64_t ring_cap = static_cast<uint64_t>(hdr->ring_capacity);
    int64_t total_vram = static_cast<int64_t>(hdr->device_pool_bytes / static_cast<uint64_t>(slab_bytes));
    int64_t total_ram = static_cast<int64_t>(hdr->host_pool_bytes / static_cast<uint64_t>(slab_bytes));
    if (total_vram > max_vram_slots) total_vram = max_vram_slots;
    if (total_ram > max_ram_slots) total_ram = max_ram_slots;

    const int64_t total_exp = static_cast<int64_t>(L) * static_cast<int64_t>(E);
    const int64_t min_step_slots = min(static_cast<int64_t>(E), static_cast<int64_t>(min(s_active_max, MAX_STAGING_SLOTS)));
    if (total_vram < min_step_slots) {
        *status_out = 1;
        return;
    }

    const bool full_resident = (total_vram >= total_exp);
    int64_t bypass_cap = 0;
    if (!full_resident) {
        // Guarantee bypass_cap >= min_step_slots so a single step's active experts can always
        // be pinned simultaneously even when a layer receives zero persistent VRAM slots.
        bypass_cap = max(static_cast<int64_t>(min_bypass), min_step_slots);
        if (bypass_cap > total_vram / 4) {
            bypass_cap = max(min_step_slots, total_vram / 4);
        }
        if (bypass_cap > total_vram) bypass_cap = total_vram;
    }
    const int64_t persist_vram = total_vram - bypass_cap;

    // Advance the 23-bit init generation tag in bits [40..62] of dir_meta[9] (keeping bit 63 clear
    // so cookies stay positive int64 values and never collide with UINT64_MAX). Stale entries in
    // comp_slot_expected from an earlier init generation are ignored even if re-init omits that buffer.
    const uint64_t prev_cookie_gen = (static_cast<uint64_t>(dir_meta[9]) >> 40) & 0x7fffffULL;
    const uint64_t next_cookie_gen = (prev_cookie_gen == 0x7fffffULL) ? 1ULL : (prev_cookie_gen + 1ULL);

    dir_meta[0] = L;
    dir_meta[1] = E;
    dir_meta[2] = slab_bytes;
    dir_meta[3] = total_vram;
    dir_meta[4] = total_ram;
    dir_meta[5] = persist_vram;  // bypass_base
    dir_meta[6] = bypass_cap;
    dir_meta[7] = 1;  // step_clock
    dir_meta[8] = 0;  // bypass_cursor
    dir_meta[9] = static_cast<int64_t>(next_cookie_gen << 40);  // next_cookie (hi23=init_gen, lo40=seq)
    dir_meta[10] = 1; // current_epoch
    dir_meta[11] = 0; // comp_cursor
    dir_meta[12] = full_resident ? 1 : 0;
    dir_meta[13] = 0;
    dir_meta[14] = 0;
    dir_meta[15] = 0;

    // Reset tables and completion slots so re-initialization starts from clean cookie state.
    for (uint32_t i = 0; i < comp_slots; ++i) {
        comp[i] = 0;
        if (comp_slot_expected != nullptr) {
            comp_slot_expected[i] = 0;
        }
    }
    for (int i = 0; i < L * E; ++i) {
        vram_slot[i] = -1;
        ram_slot[i] = -1;
        inflight_slot[i] = -1;
        inflight_is_bypass[i] = 0;
        inflight_comp[i] = -1;
        inflight_cookie[i] = 0;
        ram_inflight_slot[i] = -1;
        ram_inflight_comp[i] = -1;
        ram_inflight_cookie[i] = 0;
        VramEviction::reset(admit_score, history_size, i);
        if (inflight_n_cmds != nullptr) inflight_n_cmds[i] = 0;
        if (ram_inflight_n_cmds != nullptr) ram_inflight_n_cmds[i] = 0;
    }
    for (int64_t s = 0; s < total_vram; ++s) {
        vram_owner[s] = -1;
        vram_last_use[s] = 0;
        vram_pin_step[s] = 0;
        vram_slot_comp[s] = -1;
        vram_slot_cookie[s] = 0;
        if (vram_slot_n_cmds != nullptr) vram_slot_n_cmds[s] = 0;
        if (vram_slot_needs_unpack != nullptr) vram_slot_needs_unpack[s] = 0;
    }
    for (int64_t s = 0; s < total_ram; ++s) {
        ram_owner[s] = -1;
        ram_last_use[s] = 0;
        ram_slot_comp[s] = -1;
        ram_slot_cookie[s] = 0;
        if (ram_slot_n_cmds != nullptr) ram_slot_n_cmds[s] = 0;
        if (ram_slot_format != nullptr) ram_slot_format[s] = RAM_FMT_RAW;
    }

    // Partition persistent VRAM slots non-uniformly by layer_weights[L]
    float w_sum = 0.0f;
    for (int l = 0; l < L; ++l) w_sum += (layer_weights[l] > 0.0f ? layer_weights[l] : (1.0f / static_cast<float>(L)));
    int64_t v_assigned = 0;
    for (int l = 0; l < L; ++l) {
        float wl = (layer_weights[l] > 0.0f ? layer_weights[l] : (1.0f / static_cast<float>(L)));
        int64_t cap = full_resident
            ? E
            : static_cast<int64_t>(floorf((wl / w_sum) * static_cast<float>(persist_vram)));
        if (cap > E) cap = E;
        if (cap < 0) cap = 0;
        m_vram_cap(dir_meta, l) = cap;
        v_assigned += cap;
    }
    // Distribute remainder round-robin to layers below E
    for (int pass = 0; pass < E && v_assigned < persist_vram; ++pass) {
        bool added = false;
        for (int l = 0; l < L && v_assigned < persist_vram; ++l) {
            if (m_vram_cap(dir_meta, l) < E) {
                m_vram_cap(dir_meta, l) += 1;
                v_assigned += 1;
                added = true;
            }
        }
        if (!added) break;
    }
    int64_t v_cur = 0;
    for (int l = 0; l < L; ++l) {
        m_vram_base(dir_meta, l) = v_cur;
        v_cur += m_vram_cap(dir_meta, l);
    }

    // Partition RAM slots across layers.
    int64_t r_assigned = 0;
    if (!full_resident && total_ram > 0) {
        if (total_ram >= total_exp) {
            for (int l = 0; l < L; ++l) {
                m_ram_cap(dir_meta, l) = E;
                r_assigned += E;
            }
        } else {
            int64_t rem_exp_total = 0;
            float rem_w_sum = 0.0f;
            for (int l = 0; l < L; ++l) {
                const int64_t vcap_l = m_vram_cap(dir_meta, l);
                const int64_t v_warm_l = vcap_l - ((vcap_l > 0) ? excl_clean_ring(vcap_l) : int64_t{0});
                const int64_t need = E - v_warm_l;
                if (need > 0) {
                    rem_exp_total += need;
                    rem_w_sum += (layer_weights[l] > 0.0f ? layer_weights[l] : (1.0f / static_cast<float>(L)));
                }
                m_ram_cap(dir_meta, l) = 0;
            }
            const int64_t r_target = min(total_ram, rem_exp_total);
            if (rem_w_sum > 0.0f && r_target > 0) {
                for (int l = 0; l < L; ++l) {
                    const int64_t vcap_l = m_vram_cap(dir_meta, l);
                    const int64_t v_warm_l = vcap_l - ((vcap_l > 0) ? excl_clean_ring(vcap_l) : int64_t{0});
                    const int64_t need = E - v_warm_l;
                    if (need <= 0) continue;
                    float wl = (layer_weights[l] > 0.0f ? layer_weights[l] : (1.0f / static_cast<float>(L)));
                    int64_t cap = static_cast<int64_t>(floorf((wl / rem_w_sum) * static_cast<float>(r_target)));
                    if (cap > need) cap = need;
                    if (cap < 0) cap = 0;
                    m_ram_cap(dir_meta, l) = cap;
                    r_assigned += cap;
                }
                while (r_assigned < r_target) {
                    int64_t prev = r_assigned;
                    for (int l = 0; l < L && r_assigned < r_target; ++l) {
                        const int64_t vcap_l = m_vram_cap(dir_meta, l);
                        const int64_t v_warm_l = vcap_l - ((vcap_l > 0) ? excl_clean_ring(vcap_l) : int64_t{0});
                        if (m_ram_cap(dir_meta, l) < E - v_warm_l) {
                            m_ram_cap(dir_meta, l) += 1;
                            r_assigned += 1;
                        }
                    }
                    if (r_assigned == prev) break;
                }
            }
        }
    } else {
        for (int l = 0; l < L; ++l) m_ram_cap(dir_meta, l) = 0;
    }
    int64_t r_cur = 0;
    for (int l = 0; l < L; ++l) {
        m_ram_base(dir_meta, l) = r_cur;
        r_cur += m_ram_cap(dir_meta, l);
    }

    // Pre-warm VRAM + RAM experts in pipelined batches, scaling batch size by `disk_cmds` so
    // multi-extent experts never exceed half the ring or completion table before flushing.
    constexpr int MAX_INIT_BATCH = 256;
    __shared__ uint32_t batch_cslots[MAX_INIT_BATCH];
    __shared__ uint64_t batch_cookies[MAX_INIT_BATCH];
    __shared__ uint8_t batch_ncmds[MAX_INIT_BATCH];
    int batch_cnt = 0;
    const int batch_limit = max(1, min(MAX_INIT_BATCH, min(
        static_cast<int>(hdr->ring_capacity / static_cast<uint32_t>(2 * disk_cmds)),
        static_cast<int>(comp_slots / static_cast<uint32_t>(2 * disk_cmds)))));

    uint64_t start_tail = hdr->cmd_tail;
    uint64_t tail = start_tail;
    uint64_t cached_head = ld_acquire_sys_u64(&hdr->cmd_head);

    auto flush_init_batch = [&]() -> bool {
        if (tail > start_tail) {
            commit_ring_tail(hdr, ring_cap, tail);
            start_tail = tail;
        }
        for (int b = 0; b < batch_cnt; ++b) {
            if (!wait_cookie_group(hdr, comp, comp_slots, batch_cslots[b], batch_ncmds[b], batch_cookies[b], is_dev)) {
                return false;
            }
        }
        batch_cnt = 0;
        return true;
    };

    for (int l = 0; l < L; ++l) {
        const int64_t vbase = m_vram_base(dir_meta, l);
        const int64_t vcap = m_vram_cap(dir_meta, l);
        const int64_t rbase = m_ram_base(dir_meta, l);
        const int64_t rcap = m_ram_cap(dir_meta, l);
        const bool inclusive = (!full_resident && rcap >= E);

        if (inclusive) {
            // 1. Stream top rcap experts [0 .. rcap) from NVMe into Host RAM
            for (int64_t i = 0; i < rcap; ++i) {
                int e = priority_order[l * E + i];
                int32_t rs = static_cast<int32_t>(rbase + i);
                uint32_t cslot = 0;
                uint64_t cookie = 0;
                uint8_t n_cmds = 1;
                if (!submit_expert_disk_to_host(
                        hdr, ring_cap, comp, comp_slots, is_dev, comp_slot_expected,
                        tail, cached_head, dir_meta, atom_cfg,
                        l * E + e, rs, slab_bytes, PRIO_DEMAND, 1, true,
                        ram_slot_format, cslot, cookie, n_cmds)) {
                    *status_out = 4;
                    return;
                }
                ram_slot[l * E + e] = rs;
                ram_owner[rs] = e;
                ram_last_use[rs] = static_cast<uint64_t>(rcap - i);
                batch_cslots[batch_cnt] = cslot;
                batch_cookies[batch_cnt] = cookie;
                batch_ncmds[batch_cnt] = n_cmds;
                if (++batch_cnt >= batch_limit) {
                    if (!flush_init_batch()) { *status_out = 5; return; }
                }
            }
            if (!flush_init_batch()) { *status_out = 5; return; }

            // 2. Copy top vcap experts [0 .. vcap) from Host RAM -> VRAM over PCIe
            for (int64_t i = 0; i < vcap; ++i) {
                int e = priority_order[l * E + i];
                int32_t rs = static_cast<int32_t>(rbase + i);
                int32_t vs = static_cast<int32_t>(vbase + i);
                uint32_t cslot = 0;
                uint64_t cookie = 0;
                uint8_t n_cmds = 1;
                if (!submit_expert_host_to_dev(
                        hdr, ring_cap, comp, comp_slots, is_dev, comp_slot_expected,
                        tail, cached_head, dir_meta, atom_cfg,
                        l * E + e, rs, vs, slab_bytes, PRIO_DEMAND, 1, true,
                        ram_slot_format, vram_slot_needs_unpack, cslot, cookie, n_cmds)) {
                    *status_out = 2;
                    return;
                }
                vram_slot[l * E + e] = vs;
                vram_owner[vs] = e;
                vram_last_use[vs] = 2ULL + static_cast<uint64_t>(vcap - i);
                admit_score[l * E + e] = ADMIT_THRESHOLD;
                batch_cslots[batch_cnt] = cslot;
                batch_cookies[batch_cnt] = cookie;
                batch_ncmds[batch_cnt] = n_cmds;
                if (++batch_cnt >= batch_limit) {
                    if (!flush_init_batch()) { *status_out = 3; return; }
                }
            }
            continue;
        }

        const bool exclusive_ram_l = (!full_resident && is_exclusive_ram_layer(vcap, rcap, E));
        const int64_t clean_ring = exclusive_ram_l ? excl_clean_ring(vcap) : int64_t{0};
        const int64_t v_warm = vcap - clean_ring;

        for (int64_t i = 0; i < v_warm; ++i) {
            int e = priority_order[l * E + i];
            int32_t s = static_cast<int32_t>(vbase + i);
            uint32_t cslot = 0;
            uint64_t cookie = 0;
            uint8_t n_cmds = 1;
            if (!submit_expert_disk_to_dev(
                    hdr, ring_cap, comp, comp_slots, is_dev, comp_slot_expected,
                    tail, cached_head, dir_meta, atom_cfg,
                    l * E + e, s, -1, slab_bytes, PRIO_DEMAND, 1, true,
                    vram_slot_needs_unpack, ram_slot_format, cslot, cookie, n_cmds)) {
                *status_out = 2;
                return;
            }
            vram_slot[l * E + e] = s;
            vram_owner[s] = e;
            vram_last_use[s] = 2ULL + static_cast<uint64_t>(v_warm - i);
            admit_score[l * E + e] = ADMIT_THRESHOLD;
            batch_cslots[batch_cnt] = cslot;
            batch_cookies[batch_cnt] = cookie;
            batch_ncmds[batch_cnt] = n_cmds;
            if (++batch_cnt >= batch_limit) {
                if (!flush_init_batch()) { *status_out = 3; return; }
            }
        }

        for (int64_t i = 0; i < rcap && (v_warm + i) < E; ++i) {
            int e = priority_order[l * E + v_warm + i];
            int32_t s = static_cast<int32_t>(rbase + i);
            uint32_t cslot = 0;
            uint64_t cookie = 0;
            uint8_t n_cmds = 1;
            if (!submit_expert_disk_to_host(
                    hdr, ring_cap, comp, comp_slots, is_dev, comp_slot_expected,
                    tail, cached_head, dir_meta, atom_cfg,
                    l * E + e, s, slab_bytes, PRIO_DEMAND, 1, true,
                    ram_slot_format, cslot, cookie, n_cmds)) {
                *status_out = 4;
                return;
            }
            ram_slot[l * E + e] = s;
            ram_owner[s] = e;
            ram_last_use[s] = static_cast<uint64_t>(rcap - i);
            batch_cslots[batch_cnt] = cslot;
            batch_cookies[batch_cnt] = cookie;
            batch_ncmds[batch_cnt] = n_cmds;
            if (++batch_cnt >= batch_limit) {
                if (!flush_init_batch()) { *status_out = 5; return; }
            }
        }
    }

    if (!flush_init_batch()) { *status_out = 6; return; }
    // Advance step_clock past initial priority timestamps so runtime touches strictly dominate startup order.
    dir_meta[7] = static_cast<int64_t>(E) + 3;

    *status_out = 0;
}

// Fixed-grid CUDA-graph-safe startup unpacker: each block `b < s_active_max` owns staging slot `b`
// exclusively (`stg_w1[b]`, `stg_w2[b]`) and converts every preloaded VRAM slot `slot = b + k * gridDim.x`
// from raw canonical MXFP4 atoms into canonical b12x W4A8 layout in place, clearing `vram_slot_needs_unpack`.
__global__ void tiered_moe_init_unpack_w4a8_kernel(
    const int64_t* __restrict__ dir_meta,
    const int32_t* __restrict__ status_out,
    uint8_t* __restrict__ device_pool,
    uint8_t* __restrict__ stg_w1,
    uint8_t* __restrict__ stg_w2,
    uint8_t* __restrict__ vram_slot_needs_unpack,
    int64_t slab_bytes,
    int64_t b_w1,
    int64_t b_w2,
    CanonicalAtomConfig atom_cfg,
    int32_t hidden_size,
    int32_t i_atom,
    int32_t n64_repack,
    int32_t canonical_presplit
) {
    if (dir_meta[0] <= 0 || *status_out != 0) return;
    const int64_t total_vram = dir_meta[3];
    const int b = static_cast<int>(blockIdx.x);
    uint8_t* scratch_w1 = stg_w1 + static_cast<int64_t>(b) * b_w1;
    uint8_t* scratch_w2 = stg_w2 + static_cast<int64_t>(b) * b_w2;
    const uint4* s1_u4 = reinterpret_cast<const uint4*>(scratch_w1);
    const uint4* s2_u4 = reinterpret_cast<const uint4*>(scratch_w2);
    const int64_t v_w1 = b_w1 >> 4;
    const int64_t v_w2 = b_w2 >> 4;

    for (int64_t slot = b; slot < total_vram; slot += gridDim.x) {
        if (vram_slot_needs_unpack[slot] == 0) continue;
        uint8_t* slot_ptr = device_pool + slot * slab_bytes;
        unpack_canonical_w4a8_slot_range(
            slot_ptr, scratch_w1, scratch_w2,
            static_cast<int64_t>(threadIdx.x), static_cast<int64_t>(blockDim.x),
            atom_cfg.atoms_per_expert, atom_cfg.atom_bytes,
            hidden_size, i_atom, n64_repack, b_w1, b_w2, canonical_presplit);
        __syncthreads();
        uint4* dst_w1 = reinterpret_cast<uint4*>(slot_ptr);
        uint4* dst_w2 = reinterpret_cast<uint4*>(slot_ptr + b_w1);
        for (int64_t i = threadIdx.x; i < v_w1; i += blockDim.x) dst_w1[i] = s1_u4[i];
        for (int64_t i = threadIdx.x; i < v_w2; i += blockDim.x) dst_w2[i] = s2_u4[i];
        __syncthreads();
        if (threadIdx.x == 0) {
            vram_slot_needs_unpack[slot] = 0;
        }
    }
}

void tiered_moe_init(
    torch::Tensor control, torch::Tensor dev_comp, torch::Tensor dir_meta,
    torch::Tensor layer_weights, torch::Tensor priority_order,
    torch::Tensor vram_slot, torch::Tensor ram_slot,
    torch::Tensor inflight_slot, torch::Tensor inflight_is_bypass,
    torch::Tensor inflight_comp, torch::Tensor inflight_cookie,
    torch::Tensor ram_inflight_slot, torch::Tensor ram_inflight_comp, torch::Tensor ram_inflight_cookie,
    torch::Tensor admit_score,
    torch::Tensor vram_owner, torch::Tensor vram_last_use, torch::Tensor vram_pin_step,
    torch::Tensor vram_slot_comp, torch::Tensor vram_slot_cookie,
    torch::Tensor ram_owner, torch::Tensor ram_last_use,
    torch::Tensor ram_slot_comp, torch::Tensor ram_slot_cookie,
    torch::Tensor status_out,
    int L, int E, int64_t slab_bytes, int max_vram_slots, int max_ram_slots, int min_bypass, int s_active_max,
    c10::optional<torch::Tensor> vram_slot_n_cmds,
    c10::optional<torch::Tensor> ram_slot_n_cmds,
    c10::optional<torch::Tensor> inflight_n_cmds,
    c10::optional<torch::Tensor> ram_inflight_n_cmds,
    c10::optional<torch::Tensor> ram_slot_format,
    c10::optional<torch::Tensor> vram_slot_needs_unpack,
    c10::optional<torch::Tensor> device_pool,
    c10::optional<torch::Tensor> stg_w1,
    c10::optional<torch::Tensor> stg_w2,
    int atoms_per_expert, int64_t atom_bytes, int64_t sfb_bytes,
    int64_t b_w1, int64_t b_w2, int hidden_size, int i_atom, int n64_repack,
    c10::optional<torch::Tensor> comp_slot_expected,
    int canonical_presplit
) {
    CanonicalAtomConfig atom_cfg = make_validated_canonical_atom_config(
        atoms_per_expert, atom_bytes, sfb_bytes, "tiered_moe_init");
    uint64_t* comp_expected_ptr = extract_comp_slot_expected_ptr(
        comp_slot_expected, dev_comp, "tiered_moe_init");
    int64_t comp_expected_len = comp_slot_expected.has_value() ? comp_slot_expected->numel() : 0;
    auto stream = c10::cuda::getCurrentCUDAStream();
    uint8_t* v_ncmds_ptr = vram_slot_n_cmds.has_value() ? vram_slot_n_cmds->data_ptr<uint8_t>() : nullptr;
    uint8_t* r_ncmds_ptr = ram_slot_n_cmds.has_value() ? ram_slot_n_cmds->data_ptr<uint8_t>() : nullptr;
    uint8_t* inf_ncmds_ptr = inflight_n_cmds.has_value() ? inflight_n_cmds->data_ptr<uint8_t>() : nullptr;
    uint8_t* rinf_ncmds_ptr = ram_inflight_n_cmds.has_value() ? ram_inflight_n_cmds->data_ptr<uint8_t>() : nullptr;
    uint8_t* r_fmt_ptr = ram_slot_format.has_value() ? ram_slot_format->data_ptr<uint8_t>() : nullptr;
    uint8_t* v_unpk_ptr = vram_slot_needs_unpack.has_value() ? vram_slot_needs_unpack->data_ptr<uint8_t>() : nullptr;

    if (atoms_per_expert > 0) {
        TORCH_CHECK(
            device_pool.has_value() && stg_w1.has_value() && stg_w2.has_value() && v_unpk_ptr != nullptr,
            "canonical multi-extent init requires device_pool, stg_w1, stg_w2, and vram_slot_needs_unpack");
        TORCH_CHECK(s_active_max > 0, "canonical init unpack requires positive s_active_max");
        validate_canonical_unpack_geometry(
            atoms_per_expert, atom_bytes, sfb_bytes, hidden_size, i_atom, n64_repack, b_w1, b_w2,
            "tiered_moe_init", /*require_inplace_fit=*/true);
        const int64_t expected_slab =
            static_cast<int64_t>(atoms_per_expert) * atom_bytes + sfb_bytes;
        TORCH_CHECK(
            slab_bytes == expected_slab,
            "tiered_moe_init: canonical slab_bytes (", slab_bytes,
            ") != atoms_per_expert * atom_bytes + sfb_bytes (", expected_slab, ")");
        // Materialize tiered_moe_init_unpack_w4a8_kernel before tiered_moe_init_kernel launches so
        // CUDA lazy module loading cannot deadlock against the concurrent host DMA worker.
        static uint64_t init_unpack_loaded_mask = 0;
        int cur_dev = 0;
        if (cudaGetDevice(&cur_dev) == cudaSuccess && cur_dev >= 0 && cur_dev < 64) {
            const uint64_t bit = uint64_t{1} << cur_dev;
            if ((init_unpack_loaded_mask & bit) == 0) {
                cudaFuncAttributes attr{};
                if (cudaFuncGetAttributes(&attr, tiered_moe_init_unpack_w4a8_kernel) == cudaSuccess) {
                    init_unpack_loaded_mask |= bit;
                }
            }
        }
    }

    tiered_moe_init_kernel<<<1, 1, 0, stream>>>(
        control.data_ptr<uint8_t>(),
        reinterpret_cast<uint64_t*>(dev_comp.data_ptr<int64_t>()),
        dir_meta.data_ptr<int64_t>(),
        layer_weights.data_ptr<float>(),
        priority_order.data_ptr<int32_t>(),
        vram_slot.data_ptr<int32_t>(), ram_slot.data_ptr<int32_t>(),
        inflight_slot.data_ptr<int32_t>(), inflight_is_bypass.data_ptr<int32_t>(),
        inflight_comp.data_ptr<int32_t>(), reinterpret_cast<uint64_t*>(inflight_cookie.data_ptr<int64_t>()),
        ram_inflight_slot.data_ptr<int32_t>(), ram_inflight_comp.data_ptr<int32_t>(),
        reinterpret_cast<uint64_t*>(ram_inflight_cookie.data_ptr<int64_t>()),
        admit_score.data_ptr<int32_t>(), history_stride(admit_score, L * E),
        vram_owner.data_ptr<int32_t>(), reinterpret_cast<uint64_t*>(vram_last_use.data_ptr<int64_t>()),
        reinterpret_cast<uint64_t*>(vram_pin_step.data_ptr<int64_t>()),
        vram_slot_comp.data_ptr<int32_t>(), reinterpret_cast<uint64_t*>(vram_slot_cookie.data_ptr<int64_t>()),
        ram_owner.data_ptr<int32_t>(), reinterpret_cast<uint64_t*>(ram_last_use.data_ptr<int64_t>()),
        ram_slot_comp.data_ptr<int32_t>(), reinterpret_cast<uint64_t*>(ram_slot_cookie.data_ptr<int64_t>()),
        v_ncmds_ptr, r_ncmds_ptr, inf_ncmds_ptr, rinf_ncmds_ptr, r_fmt_ptr, v_unpk_ptr,
        comp_expected_ptr, comp_expected_len,
        status_out.data_ptr<int32_t>(),
        L, E, slab_bytes, max_vram_slots, max_ram_slots, min_bypass, s_active_max,
        atom_cfg);

    if (atoms_per_expert > 0) {
        tiered_moe_init_unpack_w4a8_kernel<<<s_active_max, 256, 0, stream>>>(
            dir_meta.data_ptr<int64_t>(),
            status_out.data_ptr<int32_t>(),
            device_pool->data_ptr<uint8_t>(),
            reinterpret_cast<uint8_t*>(stg_w1->data_ptr()),
            reinterpret_cast<uint8_t*>(stg_w2->data_ptr()),
            v_unpk_ptr,
            slab_bytes, b_w1, b_w2, atom_cfg, hidden_size, i_atom, n64_repack, canonical_presplit);
    }
}

// ==================== Kernel 1b: Variable-Rate Per-(Layer, Rate) Startup Init & Pre-Warm ====================
// Partitions DEVICE_POOL and HOST_POOL into exact zero-waste per-(layer, rate) sub-pools plus
// a max-rate bypass ring, pre-warming in knapsack priority order with zero padding waste.
// Supports both standalone single-extent TrellisMX (atoms_per_expert <= 1) and canonical multi-atom
// TrellisMX (atoms_per_expert > 1, C extents per expert, followed by GDDR7 in-place de-interleave).

constexpr int PINNED_DRAFT_COUNT = 200;

__global__ void tiered_moe_init_varrate_kernel(
    int first_idle, int64_t lease_end,
    uint8_t* control_raw,
    uint64_t* dev_comp,
    int64_t* dir_meta,
    const float* layer_weights,
    const int32_t* priority_order,
    const int32_t* expert_rate_all,
    const int64_t* rate_bytes,
    int64_t* vram_slot_byte_off,
    int64_t* ram_slot_byte_off,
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
    int32_t* status_out,
    int L, int E, int num_rates, int max_vram_slots, int max_ram_slots, int min_bypass, int s_active_max,
    int draft_refs, const int32_t* pinned_draft_ids,
    CanonicalAtomConfig atom_cfg,
    int hidden_size, int64_t* pool_bytes_out, const int32_t* residency_plan, int64_t plan_words,
    RateSlabs slabs, int64_t workspace_end
) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;

    auto* hdr = reinterpret_cast<ControlHeader*>(control_raw);
    const uint32_t state = ld_acquire_sys_u32(&hdr->worker_state);
    const uint32_t abi = ld_acquire_sys_u32(&hdr->abi_version);
    if (abi == 0 && state == 0) {
        *status_out = 0;
        return;
    }
    if (abi != ABI_VERSION || state != STATE_RUNNING) {
        *status_out = 1;
        return;
    }
    const int disk_cmds = static_cast<int>(canonical_disk_cmds(atom_cfg));
    if (L <= 0 || E <= 0 || E > SMEM_CAP || num_rates < 1 || num_rates > MAX_RATES
        || (slabs.begin && !is_dev_completions(hdr, dev_comp))
        || hdr->ring_capacity < static_cast<uint32_t>(2 * disk_cmds)
        || hdr->completion_slots < static_cast<uint32_t>(2 * disk_cmds)) {
        *status_out = 1;
        return;
    }

    int64_t max_slab = 0;
    const bool trellis_multi = canonical_is_trellismx_multi(atom_cfg);
    if (trellis_multi && (hidden_size <= 0 || (hidden_size % 16) != 0)) {
        *status_out = 1;
        return;
    }
    const int64_t k_tiles = trellis_multi ? static_cast<int64_t>(hidden_size >> 4) : 1LL;
    for (int r = 0; r < num_rates; ++r) {
        if (rate_bytes[r] <= 0 || (rate_bytes[r] % 4096) != 0) {
            *status_out = 1;
            return;
        }
        if (trellis_multi) {
            const int64_t C = static_cast<int64_t>(atom_cfg.atoms_per_expert);
            if ((rate_bytes[r] % (C * 4096LL)) != 0 || (rate_bytes[r] % (3LL * C * k_tiles * 4LL)) != 0) {
                *status_out = 1;
                return;
            }
        }
        if (rate_bytes[r] > max_slab) max_slab = rate_bytes[r];
    }

    const int targets = L - (draft_refs != 0);
    const int64_t total_exp = static_cast<int64_t>(L) * static_cast<int64_t>(E);
    uint64_t total_model_bytes = 0;
    for (int64_t i = 0; i < total_exp; ++i) {
        int r = expert_rate_all[i];
        if (r < 0 || r >= num_rates) { *status_out = 1; return; }
        if (i >= targets * E && (rate_bytes[r] != max_slab || r != expert_rate_all[targets * E])) {
            *status_out = 1;
            return;
        }
        total_model_bytes += static_cast<uint64_t>(rate_bytes[r]);
    }
    const int64_t avg_slab = static_cast<int64_t>(total_model_bytes / static_cast<uint64_t>(total_exp));

    const uint64_t dev_pool_bytes = hdr->device_pool_bytes;
    if (pool_bytes_out) *pool_bytes_out = static_cast<int64_t>(dev_pool_bytes);
    const uint64_t host_pool_bytes = hdr->host_pool_bytes;
    const int64_t min_step_slots = min(static_cast<int64_t>(E), static_cast<int64_t>(min(s_active_max, MAX_STAGING_SLOTS)));
    if (dev_pool_bytes < static_cast<uint64_t>(min_step_slots) * static_cast<uint64_t>(max_slab)) {
        *status_out = 1;
        return;
    }

    const bool full_resident = !draft_refs && (dev_pool_bytes >= total_model_bytes) && (total_exp <= max_vram_slots);
    if (slabs.begin && !full_resident && (host_pool_bytes < total_model_bytes || max_ram_slots < total_exp)) {
        *status_out = 14;
        return;
    }
    int64_t bypass_cap = 0;
    if (!full_resident) {
        bypass_cap = max(static_cast<int64_t>(min_bypass), min_step_slots);
        int64_t quarter_max = static_cast<int64_t>(dev_pool_bytes / (4ULL * static_cast<uint64_t>(max_slab)));
        if (bypass_cap > quarter_max) bypass_cap = max(min_step_slots, quarter_max);
        int64_t max_possible = static_cast<int64_t>(dev_pool_bytes / static_cast<uint64_t>(max_slab));
        if (bypass_cap > max_possible) bypass_cap = max_possible;
        if (bypass_cap > max_vram_slots) bypass_cap = max_vram_slots;
    }
    if (lease_end && !stream_ring::fits(
            bypass_cap, min_bypass, first_idle, targets, lease_end, dev_pool_bytes, full_resident)) {
        *status_out = 8;
        return;
    }
    const uint64_t bypass_bytes = static_cast<uint64_t>(bypass_cap) * static_cast<uint64_t>(max_slab);
    // A changed KV loan replays this graph. Reserve bytes and directory entries
    // before target selection, even when no target K4 slots would be admitted.
    const int pin_count = pinned_draft_ids ? PINNED_DRAFT_COUNT : 0;
    const uint64_t available = dev_pool_bytes - bypass_bytes;
    if (pinned_draft_ids) {
        if (pin_count > max_vram_slots - bypass_cap || pin_count > available / max_slab) {
            *status_out = 15;
            return;
        }
        int prev = -1;
        for (int i = 0; i < pin_count; ++i) {
            const int e = pinned_draft_ids[i];
            const int layer = i < 100 ? 0 : (i < 164 ? 1 : 2);
            if (e <= prev || e / 128 != layer) { *status_out = 15; return; }
            prev = e;
        }
    }
    const uint64_t persist_vram_bytes = available - pin_count * static_cast<uint64_t>(max_slab);

    // Reset tables (temporarily use admit_score[idx] as startup placement mask: bit0=RAM, bit1=VRAM)
    for (int64_t i = 0; i < total_exp; ++i) {
        vram_slot[i] = -1;
        ram_slot[i] = -1;
        inflight_slot[i] = -1;
        inflight_is_bypass[i] = 0;
        inflight_comp[i] = -1;
        inflight_cookie[i] = 0;
        ram_inflight_slot[i] = -1;
        ram_inflight_comp[i] = -1;
        ram_inflight_cookie[i] = 0;
        VramEviction::reset(admit_score, history_size, i);
        if (inflight_n_cmds != nullptr) inflight_n_cmds[i] = 0;
        if (ram_inflight_n_cmds != nullptr) ram_inflight_n_cmds[i] = 0;
    }
    for (int l = 0; l < L; ++l) {
        m_vram_base(dir_meta, l) = 0;
        m_vram_cap(dir_meta, l) = 0;
        m_ram_base(dir_meta, l) = 0;
        m_ram_cap(dir_meta, l) = 0;
        for (int r = 0; r < num_rates; ++r) {
            m_r_vram_base(dir_meta, L, num_rates, l, r) = 0;
            m_r_vram_cap(dir_meta, L, num_rates, l, r) = 0;
            m_r_ram_base(dir_meta, L, num_rates, l, r) = 0;
            m_r_ram_cap(dir_meta, L, num_rates, l, r) = 0;
        }
    }

    // 1. Select VRAM-resident experts per layer using knapsack priority_order & layer_weights byte budgets
    float w_sum = 0.0f;
    for (int l = 0; l < targets; ++l) {
        w_sum += layer_weights[l] > 0.0f ? layer_weights[l] : 1.0f / static_cast<float>(targets);
    }

    int64_t total_persist_vram_slots = 0;
    uint64_t vram_used_bytes = 0;
    const int64_t persist_slot_limit = max_vram_slots - bypass_cap - pin_count;
    const bool fixed = residency_plan != nullptr && !full_resident;

    if (full_resident) {
        for (int l = 0; l < targets; ++l) {
            for (int e = 0; e < E; ++e) {
                int idx = l * E + e;
                int r = expert_rate_all[idx];
                admit_score[idx] |= 2;
                m_r_vram_cap(dir_meta, L, num_rates, l, r) += 1;
                total_persist_vram_slots += 1;
                vram_used_bytes += static_cast<uint64_t>(rate_bytes[r]);
            }
        }
    } else if (residency_plan != nullptr) {
        if (!select_trellis_residency(
                residency_plan, plan_words, expert_rate_all, rate_bytes, total_exp, num_rates,
                persist_vram_bytes, host_pool_bytes, persist_slot_limit, max_ram_slots,
                admit_score, total_persist_vram_slots, vram_used_bytes)) {
            *status_out = 7;
            return;
        }
        for (int64_t i = 0; i < total_exp; ++i) {
            if (admit_score[i] & 2) m_r_vram_cap(dir_meta, L, num_rates, i / E, expert_rate_all[i]) += 1;
        }
    } else {
        for (int l = 0; l < targets; ++l) {
            float wl = (layer_weights[l] > 0.0f ? layer_weights[l] : (1.0f / static_cast<float>(targets)));
            uint64_t budget_l = static_cast<uint64_t>(
                floor(static_cast<double>(wl / w_sum) * static_cast<double>(persist_vram_bytes)));
            uint64_t used_l = 0;
            for (int i = 0; i < E; ++i) {
                if (total_persist_vram_slots >= persist_slot_limit) break;
                int e = priority_order[l * E + i];
                int idx = l * E + e;
                int r = expert_rate_all[idx];
                uint64_t sz = static_cast<uint64_t>(rate_bytes[r]);
                if (used_l + sz <= budget_l && vram_used_bytes + sz <= persist_vram_bytes) {
                    used_l += sz;
                    vram_used_bytes += sz;
                    admit_score[idx] |= 2;
                    m_r_vram_cap(dir_meta, L, num_rates, l, r) += 1;
                    total_persist_vram_slots += 1;
                }
            }
        }
        // Greedy slack distribution pass across layers so utilization stays ~99.8%
        for (int pass = 0; pass < E; ++pass) {
            bool added = false;
            for (int l = 0; l < targets; ++l) {
                if (total_persist_vram_slots >= persist_slot_limit) break;
                for (int i = 0; i < E; ++i) {
                    int e = priority_order[l * E + i];
                    int idx = l * E + e;
                    if ((admit_score[idx] & 2) != 0) continue;
                    int r = expert_rate_all[idx];
                    uint64_t sz = static_cast<uint64_t>(rate_bytes[r]);
                    if (vram_used_bytes + sz <= persist_vram_bytes) {
                        vram_used_bytes += sz;
                        admit_score[idx] |= 2;
                        m_r_vram_cap(dir_meta, L, num_rates, l, r) += 1;
                        total_persist_vram_slots += 1;
                        added = true;
                        break;
                    }
                }
            }
            if (!added) break;
        }
    }

    // Assign contiguous VRAM slot IDs and exact 4 KiB-aligned byte offsets
    int64_t v_slot_cur = 0;
    uint64_t v_byte_cur = draft_refs ? bypass_bytes : 0;
    for (int i = 0; i < targets; ++i) {
        const int l = (i + first_idle) % targets;
        if (l == 0 && v_byte_cur < static_cast<uint64_t>(lease_end)) {
            *status_out = 8;
            return;
        }
        m_vram_base(dir_meta, l) = v_slot_cur;
        int64_t l_tot = 0;
        for (int r = 0; r < num_rates; ++r) {
            int64_t cap = m_r_vram_cap(dir_meta, L, num_rates, l, r);
            m_r_vram_base(dir_meta, L, num_rates, l, r) = v_slot_cur;
            uint64_t sz = static_cast<uint64_t>(rate_bytes[r]);
            for (int64_t k = 0; k < cap; ++k) {
                vram_slot_byte_off[v_slot_cur + k] = static_cast<int64_t>(v_byte_cur);
                v_byte_cur += sz;
            }
            v_slot_cur += cap;
            l_tot += cap;
        }
        m_vram_cap(dir_meta, l) = l_tot;
    }
    if (workspace_end) {
        const uint64_t placed = spread_prefix(
            workspace_end, targets, E, num_rates, priority_order, expert_rate_all, admit_score, rate_bytes,
            &m_r_vram_base(dir_meta, L, num_rates, 0, 0), vram_slot_byte_off);
        if (placed != v_byte_cur) { *status_out = 16; return; }
    }
    // The draft slots belong to no target rate span or saved victim list.
    const int64_t draft_base = v_slot_cur;
    for (int i = 0; i < pin_count; ++i) {
        vram_slot_byte_off[v_slot_cur++] = static_cast<int64_t>(v_byte_cur);
        v_byte_cur += static_cast<uint64_t>(max_slab);
    }
    const int64_t bypass_base = v_slot_cur;
    if (draft_refs) v_byte_cur = 0;
    // Shared slabs require an inclusive host copy. Disjoint pools, pinned
    // draft rows and stationary prefill keep their existing address layout.
    if (slabs.begin && !draft_refs && !pin_count && !lease_end && bypass_cap) {
        v_byte_cur = insert_staging_ring(workspace_end, bypass_base, v_byte_cur, bypass_bytes,
                                         vram_slot_byte_off);
    }
    for (int64_t b = 0; b < bypass_cap; ++b) {
        vram_slot_byte_off[bypass_base + b] = static_cast<int64_t>(v_byte_cur);
        v_byte_cur += static_cast<uint64_t>(max_slab);
    }
    const int64_t total_vram = bypass_base + bypass_cap;

    if (fixed && (total_model_bytes - vram_used_bytes > host_pool_bytes ||
                  total_exp - total_persist_vram_slots > max_ram_slots)) {
        *status_out = 7;
        return;
    }

    // 2. Partition HOST_POOL (RAM) into exact per-(layer, rate) sub-pools
    int64_t total_ram_slots = 0;
    uint64_t ram_used_bytes = 0;
    const bool ram_inclusive = (
        !full_resident && !fixed
        && host_pool_bytes >= vram_used_bytes
        && host_pool_bytes > 0
        && max_ram_slots >= bypass_base
    );
    if (draft_refs) {
        if (!ram_inclusive || host_pool_bytes < vram_used_bytes + E * static_cast<uint64_t>(max_slab)
                || max_ram_slots < draft_base + E || bypass_cap != s_active_max) {
            *status_out = 7;
            return;
        }
        // Shared pools reserve the K4 tail exclusively for draft demand.
        const int rate = expert_rate_all[targets * E];
        // A negative base keeps the draft staging fence. Zero candidates
        // prevent even an unselected demand from replacing a pinned expert.
        const int limit = pinned_draft_ids ? 0 : (slabs.begin ? RateSlabs::draft_slots : SMEM_CAP);
        int count = 0;
        for (int depth = 1; depth <= E && count < limit; ++depth) {
            const int before = count;
            for (int l = 0; l < targets && count < limit; ++l) {
                const int64_t cap = m_r_vram_cap(dir_meta, L, num_rates, l, rate);
                if (cap < depth) continue;
                const int64_t slot = m_r_vram_base(dir_meta, L, num_rates, l, rate) + cap - depth;
                dir_meta[draft_refs + count++] = draft_candidate(static_cast<int>(slot), (slabs.begin ? targets : l) * E);
            }
            if (before == count) break;
        }
        if (!count && !pinned_draft_ids) { *status_out = 7; return; }
        m_vram_base(dir_meta, targets) = m_r_vram_base(dir_meta, L, num_rates, targets, rate) = -draft_refs;
        m_vram_cap(dir_meta, targets) = m_r_vram_cap(dir_meta, L, num_rates, targets, rate) = count;
    }
    if (slabs.begin) {
        for (int i = 0; i < total_exp; ++i) {
            slabs.owner_base[i] = -1;
            slabs.generation[i] = 0;
            slabs.copies[i] = {};
        }
        // Mark loans before walking the physical spans in slot order.
        if (draft_refs) {
            for (int i = 0; i < m_vram_cap(dir_meta, targets); ++i) {
                slabs.generation[static_cast<int>(dir_meta[draft_refs + i])] = UINT64_MAX;
            }
        }
        int next = 0;
        for (int r = 0; r < num_rates; ++r) {
            slabs.begin[r] = next;
            for (int l = 0; l < targets; ++l) {
                int base = m_r_vram_base(dir_meta, L, num_rates, l, r);
                int cap = m_r_vram_cap(dir_meta, L, num_rates, l, r);
                const int first = next;
                for (int s = base; s < base + cap; ++s) {
                    if (!slabs.generation[s]) slabs.slot_id[next++] = s;
                }
                if (slabs.saved) {
                    auto& group = slabs.saved[l * RateSlabs::max_rates + r];
                    group.first = first;
                    group.end = next;
                    for (auto& choice : group.choices) choice = {-1, -1, 0};
                }
            }
        }
        slabs.begin[num_rates] = next;
        for (int l = 0; l < slabs.forecast_count; ++l) slabs.pending(l) = -1;
    }
    if (!full_resident && host_pool_bytes > 0) {
        auto fill_all_ram = [&](int skip_mask) {
            for (int l = 0; l < L; ++l) {
                for (int e = 0; e < E; ++e) {
                    int idx = l * E + e;
                    if (skip_mask != 0 && (admit_score[idx] & skip_mask) != 0) continue;
                    int r = expert_rate_all[idx];
                    admit_score[idx] |= 1;
                    m_r_ram_cap(dir_meta, L, num_rates, l, r) += 1;
                    total_ram_slots += 1;
                    ram_used_bytes += static_cast<uint64_t>(rate_bytes[r]);
                }
            }
        };
        auto slack_fill_ram = [&](int skip_mask) {
            for (int pass = 0; pass < 4; ++pass) {
                bool added = false;
                for (int l = 0; l < L; ++l) {
                    if (total_ram_slots >= max_ram_slots) break;
                    for (int i = 0; i < E; ++i) {
                        int e = priority_order[l * E + i];
                        int idx = l * E + e;
                        if ((admit_score[idx] & skip_mask) != 0) continue;
                        int r = expert_rate_all[idx];
                        uint64_t sz = static_cast<uint64_t>(rate_bytes[r]);
                        if (ram_used_bytes + sz <= host_pool_bytes) {
                            ram_used_bytes += sz;
                            admit_score[idx] |= 1;
                            m_r_ram_cap(dir_meta, L, num_rates, l, r) += 1;
                            total_ram_slots += 1;
                            added = true;
                            break;
                        }
                    }
                }
                if (!added) break;
            }
        };

        if (fixed) {
            fill_all_ram(2);
        } else if (host_pool_bytes >= total_model_bytes && total_exp <= max_ram_slots) {
            // 100% RAM-resident backing tier: zero NVMe misses ever!
            fill_all_ram(0);
        } else if (ram_inclusive) {
            // Inclusive partial RAM tier: back all VRAM experts first so hot VRAM victims never drop to NVMe,
            // then fill remaining RAM proportionally by layer_weights in priority_order.
            for (int l = 0; l < L; ++l) {
                for (int e = 0; e < E; ++e) {
                    int idx = l * E + e;
                    if ((l == targets || (admit_score[idx] & 2) != 0) && total_ram_slots < max_ram_slots) {
                        int r = expert_rate_all[idx];
                        admit_score[idx] |= 1;
                        m_r_ram_cap(dir_meta, L, num_rates, l, r) += 1;
                        total_ram_slots += 1;
                        ram_used_bytes += static_cast<uint64_t>(rate_bytes[r]);
                    }
                }
            }
            uint64_t extra_ram = (host_pool_bytes > ram_used_bytes) ? (host_pool_bytes - ram_used_bytes) : 0ULL;
            for (int l = 0; l < targets; ++l) {
                float wl = (layer_weights[l] > 0.0f ? layer_weights[l] : (1.0f / static_cast<float>(targets)));
                uint64_t budget_l = static_cast<uint64_t>(
                    floor(static_cast<double>(wl / w_sum) * static_cast<double>(extra_ram)));
                uint64_t used_l = 0;
                for (int i = 0; i < E; ++i) {
                    if (total_ram_slots >= max_ram_slots) break;
                    int e = priority_order[l * E + i];
                    int idx = l * E + e;
                    if ((admit_score[idx] & 1) != 0) continue;
                    int r = expert_rate_all[idx];
                    uint64_t sz = static_cast<uint64_t>(rate_bytes[r]);
                    if (used_l + sz <= budget_l && ram_used_bytes + sz <= host_pool_bytes) {
                        used_l += sz;
                        ram_used_bytes += sz;
                        admit_score[idx] |= 1;
                        m_r_ram_cap(dir_meta, L, num_rates, l, r) += 1;
                        total_ram_slots += 1;
                    }
                }
            }
            slack_fill_ram(1);
        } else {
            // Disjoint small RAM extension: hold cold experts not in VRAM, reserving per-(layer, rate)
            // clean-ring swap slots when headroom exists so hot cold experts dynamically promote into
            // persistent VRAM via DEV_TO_HOST demotion without evicting victims to NVMe.
            uint64_t rem_bytes_total = (total_model_bytes > vram_used_bytes) ? (total_model_bytes - vram_used_bytes) : 0ULL;
            int64_t rem_exp_total = total_exp - total_persist_vram_slots;
            if (rem_bytes_total > 0) {
                int64_t full_clean_slots = 0, min_clean_slots = 0;
                uint64_t full_clean_bytes = 0, min_clean_bytes = 0;
                auto count_layer_rates = [&](int l, int64_t (&rate_tot)[MAX_RATES]) {
                    for (int r = 0; r < num_rates; ++r) rate_tot[r] = 0;
                    for (int e = 0; e < E; ++e) rate_tot[expert_rate_all[l * E + e]] += 1;
                };
                for (int l = 0; l < L; ++l) {
                    __shared__ int64_t rate_tot[MAX_RATES];
                    count_layer_rates(l, rate_tot);
                    for (int r = 0; r < num_rates; ++r) {
                        int64_t vc = m_r_vram_cap(dir_meta, L, num_rates, l, r);
                        if (rate_tot[r] <= vc) continue;
                        int64_t cl_full = varrate_clean_ring(vc, false);
                        int64_t cl_min = varrate_clean_ring(vc, true);
                        uint64_t sz = static_cast<uint64_t>(rate_bytes[r]);
                        full_clean_slots += cl_full;
                        full_clean_bytes += static_cast<uint64_t>(cl_full) * sz;
                        min_clean_slots += cl_min;
                        min_clean_bytes += static_cast<uint64_t>(cl_min) * sz;
                    }
                }

                const bool fit_full_clean = (full_clean_slots > 0)
                    && (host_pool_bytes >= rem_bytes_total + 2ULL * full_clean_bytes)
                    && (rem_exp_total + 2 * full_clean_slots <= max_ram_slots);
                const bool fit_min_clean = (!fit_full_clean)
                    && (min_clean_slots > 0)
                    && (host_pool_bytes >= rem_bytes_total + 2ULL * min_clean_bytes)
                    && (rem_exp_total + 2 * min_clean_slots <= max_ram_slots);

                if (fit_full_clean || fit_min_clean) {
                    // Full-fit exclusive 2-level disjoint tier:
                    // 1) Demote lowest-priority `cl` VRAM experts per active (l, r) so `cl` VRAM slots
                    //    start empty as DEV_TO_HOST swap targets, and reserve `cl` extra empty Host RAM
                    //    clean-ring slots so every DEV_TO_HOST demotion lands in an empty RAM slot.
                    // 2) Pre-warm 100% of non-VRAM experts into Host RAM (zero NVMe misses ever).
                    const bool use_min_clean = !fit_full_clean;
                    for (int l = 0; l < L; ++l) {
                        __shared__ int64_t rate_tot[MAX_RATES];
                        __shared__ int64_t to_demote[MAX_RATES];
                        count_layer_rates(l, rate_tot);
                        for (int r = 0; r < num_rates; ++r) {
                            int64_t vc = m_r_vram_cap(dir_meta, L, num_rates, l, r);
                            int64_t cl = (rate_tot[r] > vc) ? varrate_clean_ring(vc, use_min_clean) : int64_t{0};
                            to_demote[r] = cl;
                            if (cl > 0) {
                                m_r_ram_cap(dir_meta, L, num_rates, l, r) += cl;
                                total_ram_slots += cl;
                                ram_used_bytes += static_cast<uint64_t>(cl) * static_cast<uint64_t>(rate_bytes[r]);
                            }
                        }
                        for (int i = E - 1; i >= 0; --i) {
                            int e = priority_order[l * E + i];
                            int idx = l * E + e;
                            if ((admit_score[idx] & 2) == 0) continue;
                            int r = expert_rate_all[idx];
                            if (to_demote[r] > 0) {
                                admit_score[idx] &= ~2;
                                to_demote[r] -= 1;
                            }
                        }
                    }
                    fill_all_ram(2);
                } else if (host_pool_bytes >= rem_bytes_total && rem_exp_total <= max_ram_slots) {
                    // Tight full-fit without clean-ring headroom: 100% of non-VRAM cold experts fit in Host RAM.
                    fill_all_ram(2);
                } else {
                    for (int l = 0; l < L; ++l) {
                        uint64_t need_l = 0;
                        for (int e = 0; e < E; ++e) {
                            int idx = l * E + e;
                            if ((admit_score[idx] & 2) == 0) need_l += static_cast<uint64_t>(rate_bytes[expert_rate_all[idx]]);
                        }
                        uint64_t budget_l = static_cast<uint64_t>(
                            floor((static_cast<double>(need_l) / static_cast<double>(rem_bytes_total))
                                  * static_cast<double>(host_pool_bytes)));
                        uint64_t used_l = 0;
                        for (int i = 0; i < E; ++i) {
                            if (total_ram_slots >= max_ram_slots) break;
                            int e = priority_order[l * E + i];
                            int idx = l * E + e;
                            if ((admit_score[idx] & 2) != 0) continue;
                            int r = expert_rate_all[idx];
                            uint64_t sz = static_cast<uint64_t>(rate_bytes[r]);
                            if (used_l + sz <= budget_l && ram_used_bytes + sz <= host_pool_bytes) {
                                used_l += sz;
                                ram_used_bytes += sz;
                                admit_score[idx] |= 1;
                                m_r_ram_cap(dir_meta, L, num_rates, l, r) += 1;
                                total_ram_slots += 1;
                            }
                        }
                    }
                    // Greedy slack pass so floor() rounding never leaves usable disjoint RAM idle.
                    slack_fill_ram(3);
                    // Reserve per-(layer, rate) empty VRAM clean-ring swap slots for partial disjoint
                    // RAM too (re-selecting top `rc` non-VRAM experts into RAM so demoted VRAM experts
                    // stay in Host RAM rather than inverting priority to NVMe).
                    for (int l = 0; l < L; ++l) {
                        __shared__ int64_t v_dem[MAX_RATES];
                        __shared__ int64_t r_want[MAX_RATES];
                        bool any_dem = false;
                        for (int r = 0; r < num_rates; ++r) {
                            int64_t vc = m_r_vram_cap(dir_meta, L, num_rates, l, r);
                            int64_t rc = m_r_ram_cap(dir_meta, L, num_rates, l, r);
                            int64_t cl = (vc >= 4 && rc >= 2) ? min(varrate_excl_clean_ring(vc), rc / 2) : int64_t{0};
                            v_dem[r] = cl;
                            r_want[r] = (cl > 0) ? rc : int64_t{0};
                            if (cl > 0) any_dem = true;
                        }
                        if (!any_dem) continue;
                        for (int i = E - 1; i >= 0; --i) {
                            int e = priority_order[l * E + i];
                            int idx = l * E + e;
                            int r = expert_rate_all[idx];
                            if (r_want[r] > 0) admit_score[idx] &= ~1;
                            if ((admit_score[idx] & 2) != 0 && v_dem[r] > 0) {
                                admit_score[idx] &= ~2;
                                v_dem[r] -= 1;
                            }
                        }
                        for (int i = 0; i < E; ++i) {
                            int e = priority_order[l * E + i];
                            int idx = l * E + e;
                            if ((admit_score[idx] & 2) != 0) continue;
                            int r = expert_rate_all[idx];
                            if (r_want[r] > 0) {
                                admit_score[idx] |= 1;
                                r_want[r] -= 1;
                            }
                        }
                    }
                }
            }
        }
    }

    int64_t r_slot_cur = 0;
    uint64_t r_byte_cur = 0;
    for (int l = 0; l < L; ++l) {
        m_ram_base(dir_meta, l) = r_slot_cur;
        int64_t l_tot = 0;
        for (int r = 0; r < num_rates; ++r) {
            int64_t cap = m_r_ram_cap(dir_meta, L, num_rates, l, r);
            m_r_ram_base(dir_meta, L, num_rates, l, r) = r_slot_cur;
            uint64_t sz = static_cast<uint64_t>(rate_bytes[r]);
            for (int64_t k = 0; k < cap; ++k) {
                ram_slot_byte_off[r_slot_cur + k] = static_cast<int64_t>(r_byte_cur);
                r_byte_cur += sz;
            }
            r_slot_cur += cap;
            l_tot += cap;
        }
        m_ram_cap(dir_meta, l) = l_tot;
    }

    const uint64_t prev_cookie_gen = (static_cast<uint64_t>(dir_meta[9]) >> 40) & 0x7fffffULL;
    const uint64_t next_cookie_gen = (prev_cookie_gen == 0x7fffffULL) ? 1ULL : (prev_cookie_gen + 1ULL);

    dir_meta[0] = L;
    dir_meta[1] = E;
    dir_meta[2] = avg_slab;
    dir_meta[3] = total_vram;
    dir_meta[4] = total_ram_slots;
    dir_meta[5] = bypass_base;
    dir_meta[6] = bypass_cap;
    dir_meta[7] = 1;
    dir_meta[8] = 0;
    dir_meta[9] = static_cast<int64_t>(next_cookie_gen << 40);  // next_cookie (hi23=init_gen, lo40=seq)
    dir_meta[10] = 1;
    dir_meta[11] = 0;
    dir_meta[12] = full_resident ? 1 : 0;
    dir_meta[13] = 0;
    dir_meta[14] = 0;
    dir_meta[15] = 0;

    for (int64_t s = 0; s < total_vram; ++s) {
        vram_owner[s] = -1;
        vram_last_use[s] = 0;
        vram_pin_step[s] = 0;
        vram_slot_comp[s] = -1;
        vram_slot_cookie[s] = 0;
        if (vram_slot_n_cmds != nullptr) vram_slot_n_cmds[s] = 0;
        if (vram_slot_needs_unpack != nullptr) vram_slot_needs_unpack[s] = 0;
    }
    for (int64_t s = 0; s < total_ram_slots; ++s) {
        ram_owner[s] = -1;
        ram_last_use[s] = 0;
        ram_slot_comp[s] = -1;
        ram_slot_cookie[s] = 0;
        if (ram_slot_n_cmds != nullptr) ram_slot_n_cmds[s] = 0;
        if (ram_slot_format != nullptr) ram_slot_format[s] = RAM_FMT_RAW;
    }

    // 3. Pre-warm RAM + VRAM in pipelined batches (multi-extent aware)
    const bool is_dev = is_dev_completions(hdr, dev_comp);
    uint64_t* comp = completions_ptr(hdr, dev_comp);
    const uint32_t comp_slots = hdr->completion_slots;
    const uint64_t ring_cap = static_cast<uint64_t>(hdr->ring_capacity);
    for (uint32_t i = 0; i < comp_slots; ++i) {
        comp[i] = 0;
        if (comp_slot_expected != nullptr) {
            comp_slot_expected[i] = 0;
        }
    }
    constexpr int MAX_INIT_BATCH = 256;
    __shared__ uint32_t batch_cslots[MAX_INIT_BATCH];
    __shared__ uint64_t batch_cookies[MAX_INIT_BATCH];
    __shared__ uint8_t batch_ncmds[MAX_INIT_BATCH];
    int batch_cnt = 0;
    const int batch_limit = max(1, min(MAX_INIT_BATCH, min(
        static_cast<int>(hdr->ring_capacity / static_cast<uint32_t>(2 * disk_cmds)),
        static_cast<int>(comp_slots / static_cast<uint32_t>(2 * disk_cmds)))));

    uint64_t start_tail = hdr->cmd_tail;
    uint64_t tail = start_tail;
    uint64_t cached_head = ld_acquire_sys_u64(&hdr->cmd_head);

    auto flush_init_batch = [&]() -> bool {
        if (tail > start_tail) {
            commit_ring_tail(hdr, ring_cap, tail);
            start_tail = tail;
        }
        for (int b = 0; b < batch_cnt; ++b) {
            if (!wait_cookie_group(hdr, comp, comp_slots, batch_cslots[b], batch_ncmds[b], batch_cookies[b], is_dev)) {
                return false;
            }
        }
        batch_cnt = 0;
        return true;
    };

    __shared__ int64_t v_pos[MAX_RATES];
    __shared__ int64_t r_pos[MAX_RATES];
    for (int l = 0; l < L; ++l) {
        for (int r = 0; r < num_rates; ++r) {
            v_pos[r] = 0;
            r_pos[r] = 0;
        }

        if (ram_inclusive) {
            // Pass A: stream all RAM-selected experts from NVMe -> Host RAM in one sequential pass
            for (int i = 0; i < E; ++i) {
                int e = priority_order[l * E + i];
                int idx = l * E + e;
                if ((admit_score[idx] & 1) == 0) continue;
                int r = expert_rate_all[idx];
                int32_t rs = static_cast<int32_t>(m_r_ram_base(dir_meta, L, num_rates, l, r) + r_pos[r]++);
                uint32_t cslot = 0;
                uint64_t cookie = 0;
                uint8_t n_cmds = 1;
                if (!submit_expert_disk_to_host(
                        hdr, ring_cap, comp, comp_slots, is_dev, comp_slot_expected,
                        tail, cached_head, dir_meta, atom_cfg,
                        idx, rs, avg_slab, PRIO_DEMAND, 1, true,
                        ram_slot_format, cslot, cookie, n_cmds,
                        ram_slot_byte_off, expert_rate_all, rate_bytes)) {
                    *status_out = 4;
                    return;
                }
                ram_slot[idx] = rs;
                ram_owner[rs] = e;
                ram_last_use[rs] = static_cast<uint64_t>(E - i);
                batch_cslots[batch_cnt] = cslot;
                batch_cookies[batch_cnt] = cookie;
                batch_ncmds[batch_cnt] = n_cmds;
                if (++batch_cnt >= batch_limit) {
                    if (!flush_init_batch()) { *status_out = 5; return; }
                }
            }
            if (!flush_init_batch()) { *status_out = 5; return; }

            // Pass B: copy from the completed RAM row. Each pinned ID names
            // one row-relative owner; its slot number can change on rebuild.
            const bool pinned = pinned_draft_ids && l == targets;
            for (int i = 0; i < (pinned ? pin_count : E); ++i) {
                int e = pinned ? pinned_draft_ids[i] : priority_order[l * E + i];
                int idx = l * E + e;
                if (!pinned && (admit_score[idx] & 2) == 0) continue;
                int r = expert_rate_all[idx];
                int32_t rs = ram_slot[idx];
                if (pinned && (rs < 0 || ram_owner[rs] != e)) { *status_out = 15; return; }
                int32_t vs = static_cast<int32_t>(pinned ? draft_base + i
                    : m_r_vram_base(dir_meta, L, num_rates, l, r) + v_pos[r]++);
                if (slabs.begin && slabs.generation[vs]) {
                    slabs.generation[vs] = 0;
                    continue;
                }
                uint32_t cslot = 0;
                uint64_t cookie = 0;
                uint8_t n_cmds = 1;
                if (!submit_expert_host_to_dev(
                        hdr, ring_cap, comp, comp_slots, is_dev, comp_slot_expected,
                        tail, cached_head, dir_meta, atom_cfg,
                        idx, rs, vs, avg_slab, PRIO_DEMAND, 1, true,
                        ram_slot_format, vram_slot_needs_unpack, cslot, cookie, n_cmds,
                        vram_slot_byte_off, ram_slot_byte_off, expert_rate_all, rate_bytes)) {
                    *status_out = 2;
                    return;
                }
                vram_slot[idx] = vs;
                vram_owner[vs] = e;
                if (pinned) vram_pin_step[vs] = UINT64_MAX;
                vram_last_use[vs] = 2ULL + static_cast<uint64_t>(E - i);
                batch_cslots[batch_cnt] = cslot;
                batch_cookies[batch_cnt] = cookie;
                batch_ncmds[batch_cnt] = n_cmds;
                if (++batch_cnt >= batch_limit) {
                    if (!flush_init_batch()) { *status_out = 3; return; }
                }
            }
        } else {
            for (int i = 0; i < E; ++i) {
                int e = priority_order[l * E + i];
                int idx = l * E + e;
                int r = expert_rate_all[idx];
                if ((admit_score[idx] & 2) != 0) {
                    int32_t vs = static_cast<int32_t>(m_r_vram_base(dir_meta, L, num_rates, l, r) + v_pos[r]++);
                    uint32_t cslot = 0;
                    uint64_t cookie = 0;
                    uint8_t n_cmds = 1;
                    if (!submit_expert_disk_to_dev(
                            hdr, ring_cap, comp, comp_slots, is_dev, comp_slot_expected,
                            tail, cached_head, dir_meta, atom_cfg,
                            idx, vs, -1, avg_slab, PRIO_DEMAND, 1, true,
                            vram_slot_needs_unpack, ram_slot_format, cslot, cookie, n_cmds,
                            vram_slot_byte_off, ram_slot_byte_off, expert_rate_all, rate_bytes)) {
                        *status_out = 2;
                        return;
                    }
                    vram_slot[idx] = vs;
                    vram_owner[vs] = e;
                    vram_last_use[vs] = 2ULL + static_cast<uint64_t>(E - i);
                    batch_cslots[batch_cnt] = cslot;
                    batch_cookies[batch_cnt] = cookie;
                    batch_ncmds[batch_cnt] = n_cmds;
                    if (++batch_cnt >= batch_limit) {
                        if (!flush_init_batch()) { *status_out = 3; return; }
                    }
                } else if ((admit_score[idx] & 1) != 0) {
                    int32_t rs = static_cast<int32_t>(m_r_ram_base(dir_meta, L, num_rates, l, r) + r_pos[r]++);
                    uint32_t cslot = 0;
                    uint64_t cookie = 0;
                    uint8_t n_cmds = 1;
                    if (!submit_expert_disk_to_host(
                            hdr, ring_cap, comp, comp_slots, is_dev, comp_slot_expected,
                            tail, cached_head, dir_meta, atom_cfg,
                            idx, rs, avg_slab, PRIO_DEMAND, 1, true,
                            ram_slot_format, cslot, cookie, n_cmds,
                            ram_slot_byte_off, expert_rate_all, rate_bytes)) {
                        *status_out = 4;
                        return;
                    }
                    ram_slot[idx] = rs;
                    ram_owner[rs] = e;
                    ram_last_use[rs] = static_cast<uint64_t>(E - i);
                    batch_cslots[batch_cnt] = cslot;
                    batch_cookies[batch_cnt] = cookie;
                    batch_ncmds[batch_cnt] = n_cmds;
                    if (++batch_cnt >= batch_limit) {
                        if (!flush_init_batch()) { *status_out = 5; return; }
                    }
                }
            }
        }
    }

    if (!flush_init_batch()) { *status_out = 6; return; }
    if (fixed) {
        // Fixed plans expose hits through vram_slot but have no eviction candidates.
        for (int l = 0; l < L; ++l) {
            m_vram_base(dir_meta, l) = NO_VRAM_VICTIMS;
            m_vram_cap(dir_meta, l) = 0;
            for (int r = 0; r < num_rates; ++r) {
                m_r_vram_base(dir_meta, L, num_rates, l, r) = NO_VRAM_VICTIMS;
                m_r_vram_cap(dir_meta, L, num_rates, l, r) = 0;
            }
        }
    }
    for (int64_t i = 0; i < total_exp; ++i) {
        if (fixed && vram_slot[i] < 0 && ram_slot[i] < 0) { *status_out = 9; return; }
        admit_score[i] = (vram_slot[i] >= 0) ? ADMIT_THRESHOLD : 0;
        if (slabs.begin && vram_slot[i] >= 0) slabs.owner_base[vram_slot[i]] = i;
    }
    dir_meta[7] = static_cast<int64_t>(E) + 3;
    *status_out = 0;
}

// Fixed-grid CUDA-graph-safe startup unpacker for canonical multi-atom TrellisMX:
// each block `b < scratch_slots` owns `unpack_scratch[b]` exclusively and converts every
// preloaded persistent VRAM slot with `vram_slot_needs_unpack[slot] != 0` in place into
// canonical P8 direct-pool layout `[G_interleaved | U_interleaved | D_concat]`.
__global__ void tiered_moe_init_unpack_trellismx_kernel(
    const int64_t* __restrict__ dir_meta,
    const int32_t* __restrict__ status_out,
    uint8_t* __restrict__ device_pool,
    uint8_t* __restrict__ unpack_scratch,
    const int64_t* __restrict__ vram_slot_byte_off,
    const int64_t* __restrict__ rate_bytes,
    uint8_t* __restrict__ vram_slot_needs_unpack,
    int L,
    int num_rates,
    int64_t scratch_stride_bytes,
    int atoms_per_expert,
    int hidden_size
) {
    if (dir_meta[0] <= 0 || *status_out != 0) return;
    const int b = static_cast<int>(blockIdx.x);
    uint8_t* scratch_b = unpack_scratch + static_cast<int64_t>(b) * scratch_stride_bytes;
    int64_t* meta_mut = const_cast<int64_t*>(dir_meta);

    for (int l = 0; l < L; ++l) {
        for (int r = 0; r < num_rates; ++r) {
            const int64_t base = m_r_vram_base(meta_mut, L, num_rates, l, r);
            const int64_t cap = m_r_vram_cap(meta_mut, L, num_rates, l, r);
            const int64_t nbytes = rate_bytes[r];
            for (int64_t k = b; k < cap; k += gridDim.x) {
                const int64_t slot = base + k;
                if (vram_slot_needs_unpack[slot] == 0) continue;
                uint8_t* slot_ptr = device_pool + vram_slot_byte_off[slot];
                unpack_canonical_trellismx_slot_range(
                    slot_ptr, scratch_b,
                    static_cast<int64_t>(threadIdx.x), static_cast<int64_t>(blockDim.x),
                    atoms_per_expert, hidden_size, nbytes);
                __syncthreads();
                copy_trellismx_slot_range(
                    slot_ptr, scratch_b, nbytes,
                    static_cast<int64_t>(threadIdx.x), static_cast<int64_t>(blockDim.x));
                __syncthreads();
                if (threadIdx.x == 0) {
                    vram_slot_needs_unpack[slot] = 0;
                }
            }
        }
    }
}

// Startup RAM canonicalization for multi-atom TrellisMX (`atoms_per_expert > 1`):
// Converts 100% of preloaded Host RAM slots from `RAM_FMT_RAW` to `RAM_FMT_CANONICAL` once at
// startup inside a single CUDA-graph-safe kernel launch, eliminating steady-state runtime unpack
// overhead and PCIe D2H writeback contention on both TP=1 and multi-atom LCM TP=2.
__global__ void tiered_moe_init_canonicalize_ram_trellismx_kernel(
    uint8_t* control_raw,
    uint64_t* dev_comp,
    int64_t* dir_meta,
    const int32_t* expert_rate_all,
    const int64_t* rate_bytes,
    const int64_t* vram_slot_byte_off,
    const int64_t* ram_slot_byte_off,
    const int32_t* vram_slot,
    const int32_t* ram_slot,
    uint8_t* ram_slot_format,
    uint8_t* vram_slot_needs_unpack,
    uint64_t* comp_slot_expected,
    uint8_t* device_pool,
    uint8_t* unpack_scratch,
    int32_t* status_out,
    int L,
    int E,
    CanonicalAtomConfig atom_cfg,
    int hidden_size
) {
    if (blockIdx.x != 0) return;
    const int tid = static_cast<int>(threadIdx.x);
    const int nthreads = static_cast<int>(blockDim.x);

    __shared__ int32_t s_run;
    __shared__ int32_t s_err;
    __shared__ int32_t s_cnt;
    constexpr int MAX_CANON_BATCH = 32;
    __shared__ int32_t s_idx[MAX_CANON_BATCH];
    __shared__ int32_t s_rs[MAX_CANON_BATCH];
    __shared__ int64_t s_nbytes[MAX_CANON_BATCH];

    auto* hdr = reinterpret_cast<ControlHeader*>(control_raw);
    if (tid == 0) {
        const bool ok = (dir_meta[0] > 0)
            && (dir_meta[12] == 0)
            && (*status_out == 0)
            && (ram_slot_format != nullptr)
            && (dir_meta[4] > 0)
            && (ld_acquire_sys_u32(&hdr->worker_state) == STATE_RUNNING);
        s_run = ok ? 1 : 0;
        s_err = 0;
        s_cnt = 0;
    }
    __syncthreads();
    if (s_run == 0) return;

    const int64_t total_exp = static_cast<int64_t>(L) * static_cast<int64_t>(E);
    const int64_t avg_slab = dir_meta[2];
    const int64_t bypass_base = dir_meta[5];
    const int64_t bypass_cap = dir_meta[6];
    const bool is_dev = is_dev_completions(hdr, dev_comp);
    uint64_t* comp = completions_ptr(hdr, dev_comp);
    const uint32_t comp_slots = hdr->completion_slots;
    const uint64_t ring_cap = static_cast<uint64_t>(hdr->ring_capacity);
    const int batch_limit = max(1, min(64, min(
        static_cast<int>(hdr->ring_capacity / 2u),
        static_cast<int>(comp_slots / 2u))));

    uint64_t start_tail = 0ULL;
    uint64_t tail = 0ULL;
    uint64_t cached_head = 0ULL;
    __shared__ uint32_t cslots[64];
    __shared__ uint64_t cookies[64];
    __shared__ uint8_t ncmds[64];

    // Pass 1: Directly mirror already-unpacked persistent VRAM experts into their RAM slots (D2H only).
    if (tid == 0) {
        start_tail = hdr->cmd_tail;
        tail = start_tail;
        cached_head = ld_acquire_sys_u64(&hdr->cmd_head);
        int bcnt = 0;
        auto flush_d2h = [&]() -> bool {
            if (tail > start_tail) {
                commit_ring_tail(hdr, ring_cap, tail);
                start_tail = tail;
            }
            for (int b = 0; b < bcnt; ++b) {
                if (!wait_cookie_group(hdr, comp, comp_slots, cslots[b], ncmds[b], cookies[b], is_dev)) {
                    return false;
                }
            }
            bcnt = 0;
            return true;
        };
        for (int64_t idx = 0; idx < total_exp; ++idx) {
            const int32_t vs = vram_slot[idx];
            const int32_t rs = ram_slot[idx];
            if (vs < 0 || rs < 0 || ram_slot_format[rs] != RAM_FMT_RAW) continue;
            uint32_t cs = 0;
            uint64_t ck = 0;
            uint8_t nc = 1;
            if (!submit_expert_dev_to_host(
                    hdr, ring_cap, comp, comp_slots, is_dev, comp_slot_expected,
                    tail, cached_head, dir_meta, atom_cfg,
                    static_cast<int32_t>(idx), vs, rs, avg_slab, PRIO_DEMAND, 1, true,
                    vram_slot_needs_unpack, ram_slot_format, cs, ck, nc,
                    vram_slot_byte_off, ram_slot_byte_off, expert_rate_all, rate_bytes)) {
                s_err = 7;
                break;
            }
            cslots[bcnt] = cs;
            cookies[bcnt] = ck;
            ncmds[bcnt] = nc;
            if (++bcnt >= batch_limit) {
                if (!flush_d2h()) { s_err = 8; break; }
            }
        }
        if (s_err == 0 && !flush_d2h()) {
            s_err = 8;
        }
        if (s_err != 0) {
            *status_out = s_err;
        }
    }
    __syncthreads();
    if (s_err != 0 || bypass_cap <= 0) return;

    // Pass 2: Stream remaining RAM-only raw experts through bypass VRAM slots -> 1024-thread unpack -> D2H.
    const int canon_batch = max(1, min(MAX_CANON_BATCH, min(static_cast<int>(bypass_cap), batch_limit)));
    int64_t cursor = 0;
    while (true) {
        if (tid == 0) {
            int cnt = 0;
            start_tail = hdr->cmd_tail;
            tail = start_tail;
            cached_head = ld_acquire_sys_u64(&hdr->cmd_head);
            while (cursor < total_exp && cnt < canon_batch) {
                const int64_t idx = cursor++;
                const int32_t rs = ram_slot[idx];
                if (rs < 0 || ram_slot_format[rs] != RAM_FMT_RAW) continue;
                const int32_t bslot = static_cast<int32_t>(bypass_base + cnt);
                uint32_t cs = 0;
                uint64_t ck = 0;
                uint8_t nc = 1;
                if (!submit_expert_host_to_dev(
                        hdr, ring_cap, comp, comp_slots, is_dev, comp_slot_expected,
                        tail, cached_head, dir_meta, atom_cfg,
                        static_cast<int32_t>(idx), rs, bslot, avg_slab, PRIO_DEMAND, 1, true,
                        ram_slot_format, vram_slot_needs_unpack, cs, ck, nc,
                        vram_slot_byte_off, ram_slot_byte_off, expert_rate_all, rate_bytes)) {
                    s_err = 9;
                    break;
                }
                s_idx[cnt] = static_cast<int32_t>(idx);
                s_rs[cnt] = rs;
                s_nbytes[cnt] = static_cast<int64_t>(rate_bytes[expert_rate_all[idx]]);
                cslots[cnt] = cs;
                cookies[cnt] = ck;
                ncmds[cnt] = nc;
                ++cnt;
            }
            if (s_err == 0 && cnt > 0) {
                if (tail > start_tail) {
                    commit_ring_tail(hdr, ring_cap, tail);
                    start_tail = tail;
                }
                for (int b = 0; b < cnt; ++b) {
                    if (!wait_cookie_group(hdr, comp, comp_slots, cslots[b], ncmds[b], cookies[b], is_dev)) {
                        s_err = 10;
                        break;
                    }
                }
            }
            s_cnt = cnt;
            if (s_err != 0) *status_out = s_err;
        }
        __syncthreads();
        if (s_err != 0 || s_cnt <= 0) break;

        for (int b = 0; b < s_cnt; ++b) {
            const int32_t bslot = static_cast<int32_t>(bypass_base + b);
            uint8_t* slot_ptr = device_pool + vram_slot_byte_off[bslot];
            const int64_t nbytes = s_nbytes[b];
            unpack_canonical_trellismx_slot_range(
                slot_ptr, unpack_scratch,
                static_cast<int64_t>(tid), static_cast<int64_t>(nthreads),
                atom_cfg.atoms_per_expert, hidden_size, nbytes);
            __syncthreads();
            copy_trellismx_slot_range(
                slot_ptr, unpack_scratch, nbytes,
                static_cast<int64_t>(tid), static_cast<int64_t>(nthreads));
            __syncthreads();
            if (tid == 0) {
                vram_slot_needs_unpack[bslot] = 0;
            }
        }
        __syncthreads();

        if (tid == 0) {
            start_tail = hdr->cmd_tail;
            tail = start_tail;
            cached_head = ld_acquire_sys_u64(&hdr->cmd_head);
            for (int b = 0; b < s_cnt; ++b) {
                const int32_t bslot = static_cast<int32_t>(bypass_base + b);
                uint32_t cs = 0;
                uint64_t ck = 0;
                uint8_t nc = 1;
                if (!submit_expert_dev_to_host(
                        hdr, ring_cap, comp, comp_slots, is_dev, comp_slot_expected,
                        tail, cached_head, dir_meta, atom_cfg,
                        s_idx[b], bslot, s_rs[b], avg_slab, PRIO_DEMAND, 1, true,
                        vram_slot_needs_unpack, ram_slot_format, cs, ck, nc,
                        vram_slot_byte_off, ram_slot_byte_off, expert_rate_all, rate_bytes)) {
                    s_err = 11;
                    break;
                }
                cslots[b] = cs;
                cookies[b] = ck;
                ncmds[b] = nc;
            }
            if (s_err == 0) {
                if (tail > start_tail) {
                    commit_ring_tail(hdr, ring_cap, tail);
                    start_tail = tail;
                }
                for (int b = 0; b < s_cnt; ++b) {
                    if (!wait_cookie_group(hdr, comp, comp_slots, cslots[b], ncmds[b], cookies[b], is_dev)) {
                        s_err = 12;
                        break;
                    }
                }
            }
            if (s_err != 0) *status_out = s_err;
        }
        __syncthreads();
        if (s_err != 0) break;
    }
}

void tiered_moe_init_varrate(
    torch::Tensor control, torch::Tensor dev_comp, torch::Tensor dir_meta,
    torch::Tensor layer_weights, torch::Tensor priority_order,
    torch::Tensor expert_rate_all, torch::Tensor rate_bytes,
    torch::Tensor vram_slot_byte_off, torch::Tensor ram_slot_byte_off,
    torch::Tensor vram_slot, torch::Tensor ram_slot,
    torch::Tensor inflight_slot, torch::Tensor inflight_is_bypass,
    torch::Tensor inflight_comp, torch::Tensor inflight_cookie,
    torch::Tensor ram_inflight_slot, torch::Tensor ram_inflight_comp, torch::Tensor ram_inflight_cookie,
    torch::Tensor admit_score,
    torch::Tensor vram_owner, torch::Tensor vram_last_use, torch::Tensor vram_pin_step,
    torch::Tensor vram_slot_comp, torch::Tensor vram_slot_cookie,
    torch::Tensor ram_owner, torch::Tensor ram_last_use,
    torch::Tensor ram_slot_comp, torch::Tensor ram_slot_cookie,
    torch::Tensor status_out,
    int L, int E, int num_rates, int max_vram_slots, int max_ram_slots, TrellisBypass bypass, int s_active_max,
    c10::optional<torch::Tensor> vram_slot_n_cmds,
    c10::optional<torch::Tensor> ram_slot_n_cmds,
    c10::optional<torch::Tensor> inflight_n_cmds,
    c10::optional<torch::Tensor> ram_inflight_n_cmds,
    c10::optional<torch::Tensor> ram_slot_format,
    c10::optional<torch::Tensor> vram_slot_needs_unpack,
    c10::optional<torch::Tensor> device_pool,
    c10::optional<torch::Tensor> unpack_scratch,
    int atoms_per_expert, int hidden_size, int canonicalize_ram,
    c10::optional<torch::Tensor> comp_slot_expected, c10::optional<torch::Tensor> pool_bytes_out,
    c10::optional<torch::Tensor> residency_plan, c10::optional<torch::Tensor> rate_slabs,
    c10::optional<torch::Tensor> pinned_draft_ids, int64_t workspace_end
) {
    static_assert(MAX_RATES == RateSlabs::max_rates);
    if (rate_slabs) {
        TORCH_CHECK(E == 384 || !RateSlabs::bind(rate_slabs, vram_slot).saved,
                    "saved victims require 384 experts per layer");
        TORCH_CHECK(!residency_plan && atoms_per_expert <= 1
                    && std::holds_alternative<int>(bypass) && max_vram_slots == int64_t(L) * E
                    && vram_slot.numel() == max_vram_slots && history_stride(admit_score, max_vram_slots),
                    "cross-layer slabs require mutable single-extent size classes and demand history without a lease");
    }
    TORCH_CHECK(!workspace_end || (workspace_end > 0 && rate_slabs && layer_weights.numel() == L && !residency_plan),
                "a prefill workspace requires shared target slabs without tiered draft experts");
    if (residency_plan.has_value()) {
        TORCH_CHECK(atoms_per_expert <= 1 && residency_plan->is_cuda() && residency_plan->is_contiguous()
                    && residency_plan->device() == control.device() && residency_plan->dim() == 1
                    && residency_plan->scalar_type() == torch::kInt32,
                    "expected a contiguous int32 placement plan on the single-extent pool device");
    }
    TORCH_CHECK(num_rates >= 1 && num_rates <= MAX_RATES, "num_rates out of range: ", num_rates);
    const int64_t meta_words = META_HEADER + 4LL * L * (1 + num_rates);
    const bool draft = layer_weights.numel() == L - 1;
    TORCH_CHECK(L > 0 && E > 0 && (layer_weights.numel() == L || (draft && L > 1 && !atoms_per_expert))
                && priority_order.numel() == static_cast<int64_t>(L) * E, "invalid varrate placement tables");
    TORCH_CHECK(!draft || !residency_plan, "tiered draft experts require mutable TrellisMX residency");
    if (pinned_draft_ids) {
        TORCH_CHECK(draft && rate_slabs && E == 384 && pinned_draft_ids->dim() == 1
                    && pinned_draft_ids->numel() == PINNED_DRAFT_COUNT
                    && pinned_draft_ids->is_contiguous() && pinned_draft_ids->is_cuda()
                    && pinned_draft_ids->device() == control.device()
                    && pinned_draft_ids->scalar_type() == torch::kInt32,
                    "pinned DSpark requires 200 int32 IDs on the shared draft directory device");
    }
    TORCH_CHECK(dir_meta.numel() >= meta_words + (draft ? SMEM_CAP : 0), "dir_meta too small for varrate");
    TORCH_CHECK(expert_rate_all.numel() >= static_cast<int64_t>(L) * E, "expert_rate_all too small");
    TORCH_CHECK(rate_bytes.numel() >= num_rates, "rate_bytes too small");
    TORCH_CHECK(vram_slot_byte_off.numel() >= max_vram_slots, "vram_slot_byte_off too small");
    TORCH_CHECK(ram_slot_byte_off.numel() >= max_ram_slots, "ram_slot_byte_off too small");

    if (pool_bytes_out) {
        TORCH_CHECK(pool_bytes_out->is_cuda() && pool_bytes_out->device() == dir_meta.device() &&
                    pool_bytes_out->scalar_type() == at::kLong && pool_bytes_out->numel() == 1,
                    "pool_bytes_out must be one int64 on the directory device");
    }

    CanonicalAtomConfig atom_cfg = make_validated_canonical_atom_config(
        atoms_per_expert, 0, 0, "tiered_moe_init_varrate", true);
    uint64_t* comp_expected_ptr = extract_comp_slot_expected_ptr(
        comp_slot_expected, dev_comp, "tiered_moe_init_varrate");
    uint8_t* v_ncmds_ptr = vram_slot_n_cmds.has_value() ? vram_slot_n_cmds->data_ptr<uint8_t>() : nullptr;
    uint8_t* r_ncmds_ptr = ram_slot_n_cmds.has_value() ? ram_slot_n_cmds->data_ptr<uint8_t>() : nullptr;
    uint8_t* inf_ncmds_ptr = inflight_n_cmds.has_value() ? inflight_n_cmds->data_ptr<uint8_t>() : nullptr;
    uint8_t* rinf_ncmds_ptr = ram_inflight_n_cmds.has_value() ? ram_inflight_n_cmds->data_ptr<uint8_t>() : nullptr;
    uint8_t* r_fmt_ptr = ram_slot_format.has_value() ? ram_slot_format->data_ptr<uint8_t>() : nullptr;
    uint8_t* v_unpk_ptr = vram_slot_needs_unpack.has_value() ? vram_slot_needs_unpack->data_ptr<uint8_t>() : nullptr;

    int scratch_slots = 0;
    int64_t scratch_stride = 0;
    if (atoms_per_expert > 1) {
        TORCH_CHECK(
            device_pool.has_value() && unpack_scratch.has_value() && v_unpk_ptr != nullptr,
            "canonical multi-atom TrellisMX init requires device_pool, unpack_scratch, and vram_slot_needs_unpack");
        TORCH_CHECK(hidden_size > 0 && (hidden_size % 16) == 0, "hidden_size must be positive multiple of 16");
        TORCH_CHECK(
            unpack_scratch->is_contiguous() && unpack_scratch->dim() == 2 && unpack_scratch->size(0) > 0,
            "unpack_scratch must be a contiguous 2D [scratch_slots, max_slab_bytes] uint8 CUDA tensor");
        scratch_slots = static_cast<int>(unpack_scratch->size(0));
        scratch_stride = static_cast<int64_t>(unpack_scratch->size(1)) * unpack_scratch->element_size();
        // Pre-materialize unpack kernels before init kernel launches to prevent lazy module load deadlock.
        static std::atomic<uint64_t> trellis_init_unpack_loaded_mask{0};
        prematerialize_kernels_once(
            trellis_init_unpack_loaded_mask,
            tiered_moe_init_unpack_trellismx_kernel,
            tiered_moe_init_canonicalize_ram_trellismx_kernel);
    }

    auto stream = c10::cuda::getCurrentCUDAStream();
    int min_bypass, first_idle = 0;
    int64_t lease_end = 0;
    if (const auto* slots = std::get_if<int>(&bypass)) {
        min_bypass = *slots;
    } else {
        std::tie(min_bypass, first_idle, lease_end) = std::get<1>(bypass);
        TORCH_CHECK(lease_end > 0 && first_idle > 0 && first_idle < L - draft && atoms_per_expert <= 1,
                    "invalid single-extent TrellisMX prefill lease");
    }
    tiered_moe_init_varrate_kernel<<<1, 1, 0, stream>>>(
        first_idle, lease_end,
        control.data_ptr<uint8_t>(),
        reinterpret_cast<uint64_t*>(dev_comp.data_ptr<int64_t>()),
        dir_meta.data_ptr<int64_t>(),
        layer_weights.data_ptr<float>(),
        priority_order.data_ptr<int32_t>(),
        expert_rate_all.data_ptr<int32_t>(),
        rate_bytes.data_ptr<int64_t>(),
        vram_slot_byte_off.data_ptr<int64_t>(),
        ram_slot_byte_off.data_ptr<int64_t>(),
        vram_slot.data_ptr<int32_t>(), ram_slot.data_ptr<int32_t>(),
        inflight_slot.data_ptr<int32_t>(), inflight_is_bypass.data_ptr<int32_t>(),
        inflight_comp.data_ptr<int32_t>(), reinterpret_cast<uint64_t*>(inflight_cookie.data_ptr<int64_t>()),
        ram_inflight_slot.data_ptr<int32_t>(), ram_inflight_comp.data_ptr<int32_t>(),
        reinterpret_cast<uint64_t*>(ram_inflight_cookie.data_ptr<int64_t>()),
        admit_score.data_ptr<int32_t>(), history_stride(admit_score, L * E),
        vram_owner.data_ptr<int32_t>(), reinterpret_cast<uint64_t*>(vram_last_use.data_ptr<int64_t>()),
        reinterpret_cast<uint64_t*>(vram_pin_step.data_ptr<int64_t>()),
        vram_slot_comp.data_ptr<int32_t>(), reinterpret_cast<uint64_t*>(vram_slot_cookie.data_ptr<int64_t>()),
        ram_owner.data_ptr<int32_t>(), reinterpret_cast<uint64_t*>(ram_last_use.data_ptr<int64_t>()),
        ram_slot_comp.data_ptr<int32_t>(), reinterpret_cast<uint64_t*>(ram_slot_cookie.data_ptr<int64_t>()),
        v_ncmds_ptr, r_ncmds_ptr, inf_ncmds_ptr, rinf_ncmds_ptr, r_fmt_ptr, v_unpk_ptr,
        comp_expected_ptr,
        status_out.data_ptr<int32_t>(),
        L, E, num_rates, max_vram_slots, max_ram_slots, min_bypass, s_active_max,
        draft ? static_cast<int>(meta_words) : 0,
        pinned_draft_ids ? pinned_draft_ids->data_ptr<int32_t>() : nullptr,
        atom_cfg, hidden_size, pool_bytes_out ? pool_bytes_out->data_ptr<int64_t>() : nullptr,
        residency_plan.has_value() ? residency_plan->data_ptr<int32_t>() : nullptr,
        residency_plan.has_value() ? residency_plan->numel() : 0, RateSlabs::bind(rate_slabs, vram_slot), workspace_end);

    if (atoms_per_expert > 1) {
        tiered_moe_init_unpack_trellismx_kernel<<<scratch_slots, 1024, 0, stream>>>(
            dir_meta.data_ptr<int64_t>(),
            status_out.data_ptr<int32_t>(),
            device_pool->data_ptr<uint8_t>(),
            reinterpret_cast<uint8_t*>(unpack_scratch->data_ptr()),
            vram_slot_byte_off.data_ptr<int64_t>(),
            rate_bytes.data_ptr<int64_t>(),
            v_unpk_ptr,
            L, num_rates, scratch_stride, atoms_per_expert, hidden_size);

        if (canonicalize_ram != 0 && r_fmt_ptr != nullptr) {
            tiered_moe_init_canonicalize_ram_trellismx_kernel<<<1, 1024, 0, stream>>>(
                control.data_ptr<uint8_t>(),
                reinterpret_cast<uint64_t*>(dev_comp.data_ptr<int64_t>()),
                dir_meta.data_ptr<int64_t>(),
                expert_rate_all.data_ptr<int32_t>(),
                rate_bytes.data_ptr<int64_t>(),
                vram_slot_byte_off.data_ptr<int64_t>(),
                ram_slot_byte_off.data_ptr<int64_t>(),
                vram_slot.data_ptr<int32_t>(),
                ram_slot.data_ptr<int32_t>(),
                r_fmt_ptr,
                v_unpk_ptr,
                comp_expected_ptr,
                device_pool->data_ptr<uint8_t>(),
                reinterpret_cast<uint8_t*>(unpack_scratch->data_ptr()),
                status_out.data_ptr<int32_t>(),
                L, E, atom_cfg, hidden_size);
        }
    }
}

}  // namespace tiered_moe
