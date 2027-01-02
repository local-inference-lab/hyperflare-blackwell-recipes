// SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
// SPDX-License-Identifier: Apache-2.0

// Host entry-point declarations shared across tiered MoE CUDA translation units.
#pragma once

#include <torch/extension.h>
#include <cuda_runtime.h>
#include <atomic>
#include <cstdint>
#include <vector>

namespace tiered_moe {

template <typename... Kernels>
inline void prematerialize_kernels_once(std::atomic<uint64_t>& loaded_mask, Kernels... kernels) {
    int cur_dev = 0;
    if (cudaGetDevice(&cur_dev) == cudaSuccess && cur_dev >= 0 && cur_dev < 64) {
        const uint64_t bit = uint64_t{1} << cur_dev;
        if ((loaded_mask.load(std::memory_order_acquire) & bit) == 0) {
            cudaFuncAttributes attr{};
            bool ok = ((cudaFuncGetAttributes(&attr, kernels) == cudaSuccess) && ...);
            if (ok) {
                loaded_mask.fetch_or(bit, std::memory_order_release);
            }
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
    c10::optional<torch::Tensor> vram_slot_n_cmds = c10::nullopt,
    c10::optional<torch::Tensor> ram_slot_n_cmds = c10::nullopt,
    c10::optional<torch::Tensor> inflight_n_cmds = c10::nullopt,
    c10::optional<torch::Tensor> ram_inflight_n_cmds = c10::nullopt,
    c10::optional<torch::Tensor> ram_slot_format = c10::nullopt,
    c10::optional<torch::Tensor> vram_slot_needs_unpack = c10::nullopt,
    c10::optional<torch::Tensor> device_pool = c10::nullopt,
    c10::optional<torch::Tensor> stg_w1 = c10::nullopt,
    c10::optional<torch::Tensor> stg_w2 = c10::nullopt,
    int atoms_per_expert = 0, int64_t atom_bytes = 0, int64_t sfb_bytes = 0,
    int64_t b_w1 = 0, int64_t b_w2 = 0, int hidden_size = 0, int i_atom = 0, int n64_repack = 0,
    c10::optional<torch::Tensor> comp_slot_expected = c10::nullopt,
    int canonical_presplit = 0
);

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
    int L, int E, int num_rates, int max_vram_slots, int max_ram_slots, int min_bypass, int s_active_max,
    c10::optional<torch::Tensor> vram_slot_n_cmds = c10::nullopt,
    c10::optional<torch::Tensor> ram_slot_n_cmds = c10::nullopt,
    c10::optional<torch::Tensor> inflight_n_cmds = c10::nullopt,
    c10::optional<torch::Tensor> ram_inflight_n_cmds = c10::nullopt,
    c10::optional<torch::Tensor> ram_slot_format = c10::nullopt,
    c10::optional<torch::Tensor> vram_slot_needs_unpack = c10::nullopt,
    c10::optional<torch::Tensor> device_pool = c10::nullopt,
    c10::optional<torch::Tensor> unpack_scratch = c10::nullopt,
    int atoms_per_expert = 0, int hidden_size = 0, int canonicalize_ram = 0,
    c10::optional<torch::Tensor> comp_slot_expected = c10::nullopt,
    int needs_unpack = 1
);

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
    c10::optional<torch::Tensor> vram_slot_n_cmds = c10::nullopt,
    c10::optional<torch::Tensor> ram_slot_n_cmds = c10::nullopt,
    c10::optional<torch::Tensor> inflight_n_cmds = c10::nullopt,
    c10::optional<torch::Tensor> ram_inflight_n_cmds = c10::nullopt,
    c10::optional<torch::Tensor> ram_slot_format = c10::nullopt,
    c10::optional<torch::Tensor> vram_slot_needs_unpack = c10::nullopt,
    c10::optional<torch::Tensor> wait_n_cmds = c10::nullopt,
    int atoms_per_expert = 0, int64_t atom_bytes = 0, int64_t sfb_bytes = 0,
    c10::optional<torch::Tensor> comp_slot_expected = c10::nullopt,
    c10::optional<torch::Tensor> vram_slot_byte_off = c10::nullopt,
    c10::optional<torch::Tensor> ram_slot_byte_off = c10::nullopt,
    c10::optional<torch::Tensor> expert_rate_all = c10::nullopt,
    c10::optional<torch::Tensor> rate_bytes = c10::nullopt,
    int num_rates = 1,
    int direct_p8_mode = 0
);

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
    c10::optional<torch::Tensor> vram_slot_n_cmds = c10::nullopt,
    c10::optional<torch::Tensor> ram_slot_n_cmds = c10::nullopt,
    c10::optional<torch::Tensor> inflight_n_cmds = c10::nullopt,
    c10::optional<torch::Tensor> ram_inflight_n_cmds = c10::nullopt,
    c10::optional<torch::Tensor> ram_slot_format = c10::nullopt,
    c10::optional<torch::Tensor> vram_slot_needs_unpack = c10::nullopt,
    c10::optional<torch::Tensor> wait_n_cmds = c10::nullopt,
    int atoms_per_expert = 0, int64_t atom_bytes = 0, int64_t sfb_bytes = 0,
    c10::optional<torch::Tensor> comp_slot_expected = c10::nullopt
);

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
    c10::optional<torch::Tensor> vram_slot_n_cmds = c10::nullopt,
    c10::optional<torch::Tensor> ram_slot_n_cmds = c10::nullopt,
    c10::optional<torch::Tensor> inflight_n_cmds = c10::nullopt,
    c10::optional<torch::Tensor> ram_inflight_n_cmds = c10::nullopt,
    c10::optional<torch::Tensor> vram_slot_needs_unpack = c10::nullopt,
    c10::optional<torch::Tensor> wait_n_cmds = c10::nullopt,
    int atoms_per_expert = 0, int64_t atom_bytes = 0, int64_t sfb_bytes = 0,
    int hidden_size = 0, int i_atom = 0, int n64_repack = 0, int canonical_presplit = 0
);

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
    c10::optional<torch::Tensor> vram_slot_n_cmds = c10::nullopt,
    c10::optional<torch::Tensor> ram_slot_n_cmds = c10::nullopt,
    c10::optional<torch::Tensor> inflight_n_cmds = c10::nullopt,
    c10::optional<torch::Tensor> ram_inflight_n_cmds = c10::nullopt,
    c10::optional<torch::Tensor> wait_n_cmds = c10::nullopt,
    c10::optional<torch::Tensor> gather_src_slots = c10::nullopt
);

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
    c10::optional<torch::Tensor> vram_slot_n_cmds = c10::nullopt,
    c10::optional<torch::Tensor> ram_slot_n_cmds = c10::nullopt,
    c10::optional<torch::Tensor> inflight_n_cmds = c10::nullopt,
    c10::optional<torch::Tensor> ram_inflight_n_cmds = c10::nullopt,
    c10::optional<torch::Tensor> ram_slot_format = c10::nullopt,
    c10::optional<torch::Tensor> vram_slot_needs_unpack = c10::nullopt,
    c10::optional<torch::Tensor> wait_n_cmds = c10::nullopt,
    c10::optional<torch::Tensor> device_pool = c10::nullopt,
    c10::optional<torch::Tensor> unpack_scratch = c10::nullopt,
    c10::optional<torch::Tensor> vram_slot_cookie = c10::nullopt,
    c10::optional<torch::Tensor> ram_slot_byte_off = c10::nullopt,
    c10::optional<torch::Tensor> ram_slot_cookie = c10::nullopt,
    int atoms_per_expert = 0,
    int hidden_size = 0,
    int enable_ram_writeback = 1,
    c10::optional<torch::Tensor> comp_slot_expected = c10::nullopt
);

void tiered_moe_bind_bvt33_hits(
    torch::Tensor dir_meta,
    torch::Tensor active_count, torch::Tensor active_expert_ids,
    torch::Tensor gather_src_slots, torch::Tensor wait_comp_slots,
    torch::Tensor vram_slot_byte_off, torch::Tensor expert_rate_all,
    torch::Tensor rate_w1_bytes, torch::Tensor rate_atom_bytes,
    torch::Tensor w1_offsets_0, torch::Tensor w2_offsets_0,
    int layer, int E,
    c10::optional<torch::Tensor> w1_offsets_1 = c10::nullopt,
    c10::optional<torch::Tensor> w2_offsets_1 = c10::nullopt
);

void tiered_moe_wait_and_bind_bvt33(
    torch::Tensor control, torch::Tensor dev_comp, torch::Tensor dir_meta,
    torch::Tensor vram_slot, torch::Tensor ram_slot,
    torch::Tensor inflight_slot, torch::Tensor inflight_is_bypass,
    torch::Tensor ram_inflight_slot, torch::Tensor ram_inflight_comp,
    torch::Tensor vram_owner, torch::Tensor vram_slot_comp,
    torch::Tensor ram_owner, torch::Tensor ram_slot_comp,
    torch::Tensor active_count, torch::Tensor active_expert_ids,
    torch::Tensor gather_src_slots, torch::Tensor wait_comp_slots, torch::Tensor wait_cookies,
    torch::Tensor vram_slot_byte_off, torch::Tensor expert_rate_all,
    torch::Tensor rate_w1_bytes, torch::Tensor rate_atom_bytes,
    torch::Tensor w1_offsets_0, torch::Tensor w2_offsets_0,
    int layer, int E,
    c10::optional<torch::Tensor> w1_offsets_1 = c10::nullopt,
    c10::optional<torch::Tensor> w2_offsets_1 = c10::nullopt,
    c10::optional<torch::Tensor> vram_slot_n_cmds = c10::nullopt,
    c10::optional<torch::Tensor> ram_slot_n_cmds = c10::nullopt,
    c10::optional<torch::Tensor> inflight_n_cmds = c10::nullopt,
    c10::optional<torch::Tensor> ram_inflight_n_cmds = c10::nullopt,
    c10::optional<torch::Tensor> wait_n_cmds = c10::nullopt,
    int misses_only = 0
);

void prematerialize_trellis_unpack_kernels();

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
    c10::optional<torch::Tensor> comp_slot_expected = c10::nullopt
);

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
    c10::optional<torch::Tensor> vram_slot_n_cmds = c10::nullopt,
    c10::optional<torch::Tensor> ram_slot_n_cmds = c10::nullopt,
    c10::optional<torch::Tensor> inflight_n_cmds = c10::nullopt,
    c10::optional<torch::Tensor> ram_inflight_n_cmds = c10::nullopt,
    c10::optional<torch::Tensor> ram_slot_format = c10::nullopt,
    c10::optional<torch::Tensor> vram_slot_needs_unpack = c10::nullopt,
    c10::optional<torch::Tensor> wave_n_cmds = c10::nullopt,
    int atoms_per_expert = 0,
    c10::optional<torch::Tensor> comp_slot_expected = c10::nullopt
);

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
    c10::optional<torch::Tensor> vram_slot_n_cmds = c10::nullopt,
    c10::optional<torch::Tensor> ram_slot_n_cmds = c10::nullopt,
    c10::optional<torch::Tensor> inflight_n_cmds = c10::nullopt,
    c10::optional<torch::Tensor> ram_slot_format = c10::nullopt,
    c10::optional<torch::Tensor> vram_slot_needs_unpack = c10::nullopt,
    c10::optional<torch::Tensor> wave_n_cmds = c10::nullopt,
    c10::optional<torch::Tensor> device_pool = c10::nullopt,
    c10::optional<torch::Tensor> unpack_scratch = c10::nullopt,
    int atoms_per_expert = 0,
    int hidden_size = 0,
    int enable_ram_writeback = 1,
    c10::optional<torch::Tensor> comp_slot_expected = c10::nullopt
);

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
    c10::optional<torch::Tensor> w1_offsets_1 = c10::nullopt,
    c10::optional<torch::Tensor> w2_offsets_1 = c10::nullopt,
    c10::optional<torch::Tensor> vram_slot_n_cmds = c10::nullopt,
    c10::optional<torch::Tensor> ram_slot_n_cmds = c10::nullopt,
    c10::optional<torch::Tensor> inflight_n_cmds = c10::nullopt,
    c10::optional<torch::Tensor> ram_inflight_n_cmds = c10::nullopt,
    c10::optional<torch::Tensor> wave_n_cmds = c10::nullopt,
    int atoms_per_expert = 0,
    c10::optional<torch::Tensor> comp_slot_expected = c10::nullopt
);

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
    c10::optional<torch::Tensor> w1_offsets_1 = c10::nullopt,
    c10::optional<torch::Tensor> w2_offsets_1 = c10::nullopt,
    c10::optional<torch::Tensor> vram_slot_n_cmds = c10::nullopt,
    c10::optional<torch::Tensor> ram_slot_n_cmds = c10::nullopt,
    c10::optional<torch::Tensor> inflight_n_cmds = c10::nullopt,
    c10::optional<torch::Tensor> wave_n_cmds = c10::nullopt,
    int atoms_per_expert = 0,
    c10::optional<torch::Tensor> comp_slot_expected = c10::nullopt
);

void tiered_moe_add_bf16_if_active(
    torch::Tensor dst,
    torch::Tensor src,
    torch::Tensor active_flag
);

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
    c10::optional<torch::Tensor> vram_slot_n_cmds = c10::nullopt,
    c10::optional<torch::Tensor> ram_slot_n_cmds = c10::nullopt,
    c10::optional<torch::Tensor> inflight_n_cmds = c10::nullopt,
    c10::optional<torch::Tensor> ram_inflight_n_cmds = c10::nullopt,
    c10::optional<torch::Tensor> ram_slot_format = c10::nullopt,
    c10::optional<torch::Tensor> vram_slot_needs_unpack = c10::nullopt,
    c10::optional<torch::Tensor> wave_n_cmds = c10::nullopt,
    int atoms_per_expert = 0, int64_t atom_bytes = 0, int64_t sfb_bytes = 0,
    c10::optional<torch::Tensor> comp_slot_expected = c10::nullopt
);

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
    c10::optional<torch::Tensor> vram_slot_n_cmds = c10::nullopt,
    c10::optional<torch::Tensor> ram_slot_n_cmds = c10::nullopt,
    c10::optional<torch::Tensor> inflight_n_cmds = c10::nullopt,
    c10::optional<torch::Tensor> ram_slot_format = c10::nullopt,
    c10::optional<torch::Tensor> vram_slot_needs_unpack = c10::nullopt,
    c10::optional<torch::Tensor> wave_n_cmds = c10::nullopt,
    int atoms_per_expert = 0, int64_t atom_bytes = 0, int64_t sfb_bytes = 0,
    c10::optional<torch::Tensor> comp_slot_expected = c10::nullopt
);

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
    c10::optional<torch::Tensor> vram_slot_n_cmds = c10::nullopt,
    c10::optional<torch::Tensor> ram_slot_n_cmds = c10::nullopt,
    c10::optional<torch::Tensor> inflight_n_cmds = c10::nullopt,
    c10::optional<torch::Tensor> ram_inflight_n_cmds = c10::nullopt,
    c10::optional<torch::Tensor> ram_slot_format = c10::nullopt,
    c10::optional<torch::Tensor> vram_slot_needs_unpack = c10::nullopt,
    int atoms_per_expert = 0, int64_t atom_bytes = 0, int64_t sfb_bytes = 0,
    c10::optional<torch::Tensor> comp_slot_expected = c10::nullopt
);

void tiered_moe_direct_prefetch(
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
    torch::Tensor h_in,
    c10::optional<torch::Tensor> num_valid_tokens,
    torch::Tensor logits_scratch,
    torch::Tensor w_router_dma, c10::optional<torch::Tensor> bias_dma,
    int tl_dma, int m_dma,
    c10::optional<torch::Tensor> w_router_nvme, c10::optional<torch::Tensor> bias_nvme,
    int tl_nvme, int m_nvme,
    int spec_width, int is_sigmoid, int max_bg_inflight,
    c10::optional<torch::Tensor> vram_slot_n_cmds = c10::nullopt,
    c10::optional<torch::Tensor> ram_slot_n_cmds = c10::nullopt,
    c10::optional<torch::Tensor> inflight_n_cmds = c10::nullopt,
    c10::optional<torch::Tensor> ram_inflight_n_cmds = c10::nullopt,
    c10::optional<torch::Tensor> ram_slot_format = c10::nullopt,
    c10::optional<torch::Tensor> vram_slot_needs_unpack = c10::nullopt,
    int atoms_per_expert = 0, int64_t atom_bytes = 0, int64_t sfb_bytes = 0,
    c10::optional<torch::Tensor> comp_slot_expected = c10::nullopt,
    c10::optional<torch::Tensor> vram_slot_byte_off = c10::nullopt,
    c10::optional<torch::Tensor> ram_slot_byte_off = c10::nullopt,
    c10::optional<torch::Tensor> expert_rate_all = c10::nullopt,
    c10::optional<torch::Tensor> rate_bytes = c10::nullopt,
    int num_rates = 1,
    c10::optional<torch::Tensor> tok_surv = c10::nullopt
);

void tiered_moe_set_tok_surv(
    torch::Tensor dir_meta,
    torch::Tensor tok_surv_out,
    c10::optional<torch::Tensor> tok_surv_in = c10::nullopt,
    c10::optional<torch::Tensor> num_valid_tokens = c10::nullopt
);

void tiered_moe_shadow_init_ctx(
    torch::Tensor control, torch::Tensor dir_meta,
    c10::optional<torch::Tensor> ctx_in,
    c10::optional<torch::Tensor> num_valid_tokens,
    torch::Tensor logits_scratch,
    torch::Tensor shadow_state,
    torch::Tensor shadow_kv_cache,
    torch::Tensor ctx_norm_w,
    torch::Tensor ctx_fc1_w,
    torch::Tensor ctx_fc1_b,
    torch::Tensor ctx_fc2_w,
    torch::Tensor ctx_fc2_b,
    c10::optional<torch::Tensor> ctx_h0_gate,
    c10::optional<torch::Tensor> ctx_h0_null,
    torch::Tensor da_nw,
    torch::Tensor da_kvw,
    int ctx_mode,
    int T_cap
);

void tiered_moe_predict_shadow_recur_and_issue(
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
    torch::Tensor h_in, torch::Tensor route_ids, torch::Tensor route_weights,
    c10::optional<torch::Tensor> num_valid_tokens,
    torch::Tensor feat_scratch, torch::Tensor logits_scratch,
    torch::Tensor shadow_state, torch::Tensor shadow_kv_cache,
    std::vector<torch::Tensor> shared_w,
    torch::Tensor lora_a, torch::Tensor lora_b, torch::Tensor p_in_b,
    torch::Tensor e_emb, torch::Tensor film_g, torch::Tensor film_b,
    torch::Tensor w_router_dma, c10::optional<torch::Tensor> bias_dma,
    torch::Tensor q_dma_w, torch::Tensor q_dma_b,
    int layer, int tl_dma, int m_dma,
    c10::optional<torch::Tensor> nv_film_g, c10::optional<torch::Tensor> nv_film_b,
    c10::optional<torch::Tensor> w_router_nvme, c10::optional<torch::Tensor> bias_nvme,
    c10::optional<torch::Tensor> q_nvme_w, c10::optional<torch::Tensor> q_nvme_b,
    int tl_nvme, int m_nvme,
    int spec_width, int is_sigmoid, int max_bg_inflight,
    double inv_h_scale, double gamma_dma, double gamma_nvme,
    double cal_alpha_dma, double cal_beta_dma,
    double cal_alpha_nvme, double cal_beta_nvme,
    int use_calibrated, int top_k_margin,
    c10::optional<torch::Tensor> vram_slot_n_cmds = c10::nullopt,
    c10::optional<torch::Tensor> ram_slot_n_cmds = c10::nullopt,
    c10::optional<torch::Tensor> inflight_n_cmds = c10::nullopt,
    c10::optional<torch::Tensor> ram_inflight_n_cmds = c10::nullopt,
    c10::optional<torch::Tensor> ram_slot_format = c10::nullopt,
    c10::optional<torch::Tensor> vram_slot_needs_unpack = c10::nullopt,
    int atoms_per_expert = 0, int64_t atom_bytes = 0, int64_t sfb_bytes = 0,
    c10::optional<torch::Tensor> comp_slot_expected = c10::nullopt,
    int kv_slot_offset = 0, int start_slot = 0,
    int run_l0_gru = 0, int l0_add_ctx = 0,
    c10::optional<torch::Tensor> vram_slot_byte_off = c10::nullopt,
    c10::optional<torch::Tensor> ram_slot_byte_off = c10::nullopt,
    c10::optional<torch::Tensor> expert_rate_all = c10::nullopt,
    c10::optional<torch::Tensor> rate_bytes = c10::nullopt,
    int num_rates = 1,
    c10::optional<torch::Tensor> tok_surv = c10::nullopt
);

void tiered_moe_embed_prefetch(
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
    torch::Tensor emb_in, c10::optional<torch::Tensor> num_valid_tokens,
    torch::Tensor feat_scratch, torch::Tensor logits_scratch,
    torch::Tensor fc1_w, torch::Tensor fc1_b, torch::Tensor fc2_w, torch::Tensor fc2_b,
    torch::Tensor w_router_tgt, c10::optional<torch::Tensor> bias_tgt,
    int target_layer, int m_dma, int m_nvme, int spec_width, int is_sigmoid, int max_bg_inflight,
    double gamma_e, double cal_alpha, double cal_beta, int use_calibrated, int top_k_margin,
    c10::optional<torch::Tensor> vram_slot_n_cmds = c10::nullopt,
    c10::optional<torch::Tensor> ram_slot_n_cmds = c10::nullopt,
    c10::optional<torch::Tensor> inflight_n_cmds = c10::nullopt,
    c10::optional<torch::Tensor> ram_inflight_n_cmds = c10::nullopt,
    c10::optional<torch::Tensor> ram_slot_format = c10::nullopt,
    c10::optional<torch::Tensor> vram_slot_needs_unpack = c10::nullopt,
    int atoms_per_expert = 0, int64_t atom_bytes = 0, int64_t sfb_bytes = 0,
    c10::optional<torch::Tensor> comp_slot_expected = c10::nullopt,
    c10::optional<torch::Tensor> ctx_in = c10::nullopt,
    c10::optional<torch::Tensor> fc1_ctx_w = c10::nullopt,
    double gamma_ctx = 0.0,
    c10::optional<torch::Tensor> vram_slot_byte_off = c10::nullopt,
    c10::optional<torch::Tensor> ram_slot_byte_off = c10::nullopt,
    c10::optional<torch::Tensor> expert_rate_all = c10::nullopt,
    c10::optional<torch::Tensor> rate_bytes = c10::nullopt,
    int num_rates = 1,
    c10::optional<torch::Tensor> tok_surv = c10::nullopt
);

void tiered_moe_unpack_w4a8_from_atoms(
    torch::Tensor raw_slabs,
    torch::Tensor dst_w1,
    torch::Tensor dst_w2,
    int64_t slab_bytes,
    int atoms_per_expert,
    int64_t atom_bytes,
    int hidden_size,
    int i_atom,
    int n64_repack,
    int canonical_presplit = 0
);

void tiered_moe_repack_w4a8_resident(
    torch::Tensor w13_rp,
    torch::Tensor w2_rp,
    torch::Tensor scratch_w13,
    torch::Tensor scratch_w2,
    int hidden_size,
    int intermediate_size,
    int n64_repack,
    c10::optional<torch::Tensor> repack_needed = c10::nullopt,
    int canonical_presplit = 0
);

void tiered_moe_finish_w4a8_repack(
    torch::Tensor repack_needed,
    torch::Tensor repack_ready,
    torch::Tensor repack_status
);

void tiered_moe_unpack_trellismx_from_atoms(
    torch::Tensor raw_slabs,
    torch::Tensor dst_slabs,
    int atoms_per_expert,
    int hidden_size
);

void tiered_moe_mask_csf_active_ids(
    torch::Tensor active_count,
    torch::Tensor active_expert_ids,
    torch::Tensor gather_src_slots,
    torch::Tensor out_ids,
    int s_active
);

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
);

}  // namespace tiered_moe
