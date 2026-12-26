// SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
// SPDX-License-Identifier: Apache-2.0

#include "kernels_decl.cuh"
#include "prefill_workspace.cuh"

namespace {
thread_local tiered_moe::CaptureWindow workspace;

void begin_workspace(const torch::Tensor& storage, int64_t used) {
    TORCH_CHECK(!workspace.base && storage.is_cuda() && storage.is_contiguous()
                && storage.scalar_type() == torch::kUInt8 && storage.dim() == 1
                && storage.numel() > 0 && used >= 0 && used <= storage.numel()
                && !(used % 512) && !(reinterpret_cast<uintptr_t>(storage.data_ptr()) % 512),
                "invalid or nested prefill workspace");
    workspace = {reinterpret_cast<uintptr_t>(storage.data_ptr()), static_cast<size_t>(storage.numel()),
                 static_cast<size_t>(used), storage.get_device(), false};
}

int64_t end_workspace() {
    const auto previous = workspace;
    workspace = {};
    TORCH_CHECK(previous.base && !previous.failed, "prefill capture exceeded the expert workspace");
    return static_cast<int64_t>(previous.used);
}
}  // namespace

// Only the private prefill MemPool uses this allocator. The external device
// region owns the storage for the entire lifetime of the exported graphs.
extern "C" C10_EXPORT void* flare_prefill_allocate(size_t bytes, int device, void*) {
    return workspace.take(bytes, device);
}
extern "C" C10_EXPORT void flare_prefill_free(void*, size_t, int, void*) {}


PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("tiered_moe_idle_refill", &tiered_moe::tiered_moe_idle_refill,
          py::arg("state"), py::arg("active"), py::arg("refill"), py::arg("vram_offsets"),
          py::arg("ram_offsets"), py::arg("rates"), py::arg("sizes"), py::arg("layer"),
          py::arg("experts"), py::arg("rows"), py::arg("window_us"), py::arg("atoms_per_expert"),
          py::arg("rate_slabs") = c10::nullopt);
    m.def("tiered_moe_arrivals", &tiered_moe::tiered_moe_arrivals,
          py::arg("meta"), py::arg("control"), py::arg("completions"), py::arg("count"),
          py::arg("active"), py::arg("slots"), py::arg("first"), py::arg("cookies"), py::arg("commands"),
          py::arg("unpack"), py::arg("offsets"), py::arg("rates"), py::arg("sizes"), py::arg("pool_bytes"),
          py::arg("w13"), py::arg("w2"), py::arg("table"), py::arg("layer"), py::arg("resident") = c10::nullopt);
    m.def("tiered_moe_check_backing", &tiered_moe::tiered_moe_check_backing);
    m.def("split_p8_routes", &tiered_moe::split_p8_routes);
    m.def("begin_workspace", &begin_workspace);
    m.def("end_workspace", &end_workspace);
    m.def("stream_release_prefix", &tiered_moe::stream_release_prefix);
    m.def("stream_drain", &tiered_moe::stream_drain);
    m.def("stream_copy", &tiered_moe::stream_copy);
    m.def("stream_groups", &tiered_moe::stream_groups);
    m.def("stream_collect", &tiered_moe::stream_collect);
    m.def("stream_reduce", &tiered_moe::stream_reduce);
    m.def(
        "tiered_moe_init", &tiered_moe::tiered_moe_init,
        py::arg("control"), py::arg("dev_comp"), py::arg("dir_meta"),
        py::arg("layer_weights"), py::arg("priority_order"),
        py::arg("vram_slot"), py::arg("ram_slot"),
        py::arg("inflight_slot"), py::arg("inflight_is_bypass"),
        py::arg("inflight_comp"), py::arg("inflight_cookie"),
        py::arg("ram_inflight_slot"), py::arg("ram_inflight_comp"), py::arg("ram_inflight_cookie"),
        py::arg("admit_score"),
        py::arg("vram_owner"), py::arg("vram_last_use"), py::arg("vram_pin_step"),
        py::arg("vram_slot_comp"), py::arg("vram_slot_cookie"),
        py::arg("ram_owner"), py::arg("ram_last_use"),
        py::arg("ram_slot_comp"), py::arg("ram_slot_cookie"),
        py::arg("status_out"),
        py::arg("L"), py::arg("E"), py::arg("slab_bytes"),
        py::arg("max_vram_slots"), py::arg("max_ram_slots"), py::arg("min_bypass"), py::arg("s_active_max"),
        py::arg("vram_slot_n_cmds") = c10::nullopt,
        py::arg("ram_slot_n_cmds") = c10::nullopt,
        py::arg("inflight_n_cmds") = c10::nullopt,
        py::arg("ram_inflight_n_cmds") = c10::nullopt,
        py::arg("ram_slot_format") = c10::nullopt,
        py::arg("vram_slot_needs_unpack") = c10::nullopt,
        py::arg("device_pool") = c10::nullopt,
        py::arg("stg_w1") = c10::nullopt,
        py::arg("stg_w2") = c10::nullopt,
        py::arg("atoms_per_expert") = 0, py::arg("atom_bytes") = int64_t{0}, py::arg("sfb_bytes") = int64_t{0},
        py::arg("b_w1") = int64_t{0}, py::arg("b_w2") = int64_t{0},
        py::arg("hidden_size") = 0, py::arg("i_atom") = 0, py::arg("n64_repack") = 0,
        py::arg("comp_slot_expected") = c10::nullopt,
        py::arg("canonical_presplit") = 0);

    m.def(
        "tiered_moe_init_varrate", &tiered_moe::tiered_moe_init_varrate,
        py::arg("control"), py::arg("dev_comp"), py::arg("dir_meta"),
        py::arg("layer_weights"), py::arg("priority_order"),
        py::arg("expert_rate_all"), py::arg("rate_bytes"),
        py::arg("vram_slot_byte_off"), py::arg("ram_slot_byte_off"),
        py::arg("vram_slot"), py::arg("ram_slot"),
        py::arg("inflight_slot"), py::arg("inflight_is_bypass"),
        py::arg("inflight_comp"), py::arg("inflight_cookie"),
        py::arg("ram_inflight_slot"), py::arg("ram_inflight_comp"), py::arg("ram_inflight_cookie"),
        py::arg("admit_score"),
        py::arg("vram_owner"), py::arg("vram_last_use"), py::arg("vram_pin_step"),
        py::arg("vram_slot_comp"), py::arg("vram_slot_cookie"),
        py::arg("ram_owner"), py::arg("ram_last_use"),
        py::arg("ram_slot_comp"), py::arg("ram_slot_cookie"),
        py::arg("status_out"),
        py::arg("L"), py::arg("E"), py::arg("num_rates"),
        py::arg("max_vram_slots"), py::arg("max_ram_slots"), py::arg("min_bypass"), py::arg("s_active_max"),
        py::arg("vram_slot_n_cmds") = c10::nullopt,
        py::arg("ram_slot_n_cmds") = c10::nullopt,
        py::arg("inflight_n_cmds") = c10::nullopt,
        py::arg("ram_inflight_n_cmds") = c10::nullopt,
        py::arg("ram_slot_format") = c10::nullopt,
        py::arg("vram_slot_needs_unpack") = c10::nullopt,
        py::arg("device_pool") = c10::nullopt,
        py::arg("unpack_scratch") = c10::nullopt,
        py::arg("atoms_per_expert") = 0, py::arg("hidden_size") = 0, py::arg("canonicalize_ram") = 0,
        py::arg("comp_slot_expected") = c10::nullopt,
        py::arg("pool_bytes_out") = c10::nullopt,
        py::arg("residency_plan") = c10::nullopt,
        py::arg("rate_slabs") = c10::nullopt,
        py::arg("pinned_draft_ids") = c10::nullopt, py::arg("workspace_end") = 0);

    m.def(
        "tiered_moe_demand_and_remap", &tiered_moe::tiered_moe_demand_and_remap,
        py::arg("control"), py::arg("dev_comp"), py::arg("dir_meta"),
        py::arg("vram_slot"), py::arg("ram_slot"),
        py::arg("inflight_slot"), py::arg("inflight_is_bypass"),
        py::arg("inflight_comp"), py::arg("inflight_cookie"),
        py::arg("ram_inflight_slot"), py::arg("ram_inflight_comp"), py::arg("ram_inflight_cookie"),
        py::arg("admit_score"),
        py::arg("vram_owner"), py::arg("vram_last_use"), py::arg("vram_pin_step"),
        py::arg("vram_slot_comp"), py::arg("vram_slot_cookie"),
        py::arg("ram_owner"), py::arg("ram_last_use"),
        py::arg("ram_slot_comp"), py::arg("ram_slot_cookie"),
        py::arg("route_ids"), py::arg("route_weights"),
        py::arg("num_valid_tokens"),
        py::arg("out_local_ids"), py::arg("out_weights"),
        py::arg("active_count"), py::arg("active_expert_ids"),
        py::arg("gather_src_slots"), py::arg("wait_comp_slots"), py::arg("wait_cookies"),
        py::arg("layer"), py::arg("E"), py::arg("S_active"), py::arg("tile_start"), py::arg("tile_end"),
        py::arg("vram_slot_n_cmds") = c10::nullopt,
        py::arg("ram_slot_n_cmds") = c10::nullopt,
        py::arg("inflight_n_cmds") = c10::nullopt,
        py::arg("ram_inflight_n_cmds") = c10::nullopt,
        py::arg("ram_slot_format") = c10::nullopt,
        py::arg("vram_slot_needs_unpack") = c10::nullopt,
        py::arg("wait_n_cmds") = c10::nullopt,
        py::arg("atoms_per_expert") = 0, py::arg("atom_bytes") = int64_t{0}, py::arg("sfb_bytes") = int64_t{0},
        py::arg("comp_slot_expected") = c10::nullopt,
        py::arg("vram_slot_byte_off") = c10::nullopt,
        py::arg("ram_slot_byte_off") = c10::nullopt,
        py::arg("expert_rate_all") = c10::nullopt,
        py::arg("rate_bytes") = c10::nullopt,
        py::arg("num_rates") = 1,
        // Keep the public keyword. Direct demand preserves expert IDs for any size-class pool.
        py::arg("direct_p8_mode") = 0, py::arg("decayed_admission") = false,
        py::arg("demand_window") = c10::nullopt, py::arg("refill") = c10::nullopt,
        py::arg("rate_slabs") = c10::nullopt, py::arg("groups") = c10::nullopt, py::arg("wave") = 0,
        py::arg("reuse_bypass_slots") = false, py::arg("l2_misses") = c10::nullopt);

    m.def(
        "tiered_moe_demand_and_wait", &tiered_moe::tiered_moe_demand_and_wait,
        py::arg("control"), py::arg("dev_comp"), py::arg("dir_meta"),
        py::arg("vram_slot"), py::arg("ram_slot"),
        py::arg("inflight_slot"), py::arg("inflight_is_bypass"),
        py::arg("inflight_comp"), py::arg("inflight_cookie"),
        py::arg("ram_inflight_slot"), py::arg("ram_inflight_comp"), py::arg("ram_inflight_cookie"),
        py::arg("admit_score"),
        py::arg("vram_owner"), py::arg("vram_last_use"), py::arg("vram_pin_step"),
        py::arg("vram_slot_comp"), py::arg("vram_slot_cookie"),
        py::arg("ram_owner"), py::arg("ram_last_use"),
        py::arg("ram_slot_comp"), py::arg("ram_slot_cookie"),
        py::arg("route_ids"), py::arg("route_weights"),
        py::arg("num_valid_tokens"),
        py::arg("out_local_ids"), py::arg("out_weights"),
        py::arg("active_count"), py::arg("active_expert_ids"),
        py::arg("gather_src_slots"), py::arg("wait_comp_slots"), py::arg("wait_cookies"),
        py::arg("layer"), py::arg("E"), py::arg("S_active"), py::arg("tile_start"), py::arg("tile_end"),
        py::arg("vram_slot_n_cmds") = c10::nullopt,
        py::arg("ram_slot_n_cmds") = c10::nullopt,
        py::arg("inflight_n_cmds") = c10::nullopt,
        py::arg("ram_inflight_n_cmds") = c10::nullopt,
        py::arg("ram_slot_format") = c10::nullopt,
        py::arg("vram_slot_needs_unpack") = c10::nullopt,
        py::arg("wait_n_cmds") = c10::nullopt,
        py::arg("atoms_per_expert") = 0, py::arg("atom_bytes") = int64_t{0}, py::arg("sfb_bytes") = int64_t{0},
        py::arg("comp_slot_expected") = c10::nullopt, py::arg("decayed_admission") = false);

    m.def("tiered_moe_router_mix", &tiered_moe::tiered_moe_router_mix);
    m.def(
        "tiered_moe_direct_prefetch", &tiered_moe::tiered_moe_direct_prefetch,
        py::arg("control"), py::arg("dev_comp"), py::arg("dir_meta"),
        py::arg("vram_slot"), py::arg("ram_slot"),
        py::arg("inflight_slot"), py::arg("inflight_is_bypass"),
        py::arg("inflight_comp"), py::arg("inflight_cookie"),
        py::arg("ram_inflight_slot"), py::arg("ram_inflight_comp"), py::arg("ram_inflight_cookie"),
        py::arg("admit_score"),
        py::arg("vram_owner"), py::arg("vram_last_use"), py::arg("vram_pin_step"),
        py::arg("vram_slot_comp"), py::arg("vram_slot_cookie"),
        py::arg("ram_owner"), py::arg("ram_last_use"),
        py::arg("ram_slot_comp"), py::arg("ram_slot_cookie"),
        py::arg("h_in"), py::arg("num_valid_tokens"), py::arg("logits_scratch"),
        py::arg("w_router_dma"), py::arg("bias_dma"), py::arg("tl_dma"), py::arg("m_dma"),
        py::arg("w_router_nvme"), py::arg("bias_nvme"), py::arg("tl_nvme"), py::arg("m_nvme"),
        py::arg("spec_width"), py::arg("is_sigmoid"), py::arg("max_bg_inflight"),
        py::arg("vram_slot_n_cmds") = c10::nullopt,
        py::arg("ram_slot_n_cmds") = c10::nullopt,
        py::arg("inflight_n_cmds") = c10::nullopt,
        py::arg("ram_inflight_n_cmds") = c10::nullopt,
        py::arg("ram_slot_format") = c10::nullopt,
        py::arg("vram_slot_needs_unpack") = c10::nullopt,
        py::arg("atoms_per_expert") = 0, py::arg("atom_bytes") = int64_t{0}, py::arg("sfb_bytes") = int64_t{0},
        py::arg("comp_slot_expected") = c10::nullopt,
        py::arg("vram_slot_byte_off") = c10::nullopt,
        py::arg("ram_slot_byte_off") = c10::nullopt,
        py::arg("expert_rate_all") = c10::nullopt,
        py::arg("rate_bytes") = c10::nullopt,
        py::arg("num_rates") = 1,
        py::arg("tok_surv") = c10::nullopt,
        py::arg("router_kind") = -1, py::arg("router_threshold") = 1.1, py::arg("router_top_k") = 0,
        py::arg("rate_slabs") = c10::nullopt,
        py::arg("early_norm") = c10::nullopt);

    m.def(
        "tiered_moe_set_tok_surv", &tiered_moe::tiered_moe_set_tok_surv,
        py::arg("dir_meta"), py::arg("tok_surv_out"),
        py::arg("tok_surv_in") = c10::nullopt,
        py::arg("num_valid_tokens") = c10::nullopt);

    m.def(
        "tiered_moe_shadow_init_ctx", &tiered_moe::tiered_moe_shadow_init_ctx,
        py::arg("control"), py::arg("dir_meta"),
        py::arg("ctx_in"), py::arg("num_valid_tokens"),
        py::arg("logits_scratch"), py::arg("shadow_state"), py::arg("shadow_kv_cache"),
        py::arg("ctx_norm_w"), py::arg("ctx_fc1_w"), py::arg("ctx_fc1_b"),
        py::arg("ctx_fc2_w"), py::arg("ctx_fc2_b"),
        py::arg("ctx_h0_gate"), py::arg("ctx_h0_null"),
        py::arg("da_nw"), py::arg("da_kvw"),
        py::arg("ctx_mode"), py::arg("T_cap"));

    m.def(
        "tiered_moe_predict_shadow_recur_and_issue", &tiered_moe::tiered_moe_predict_shadow_recur_and_issue,
        py::arg("control"), py::arg("dev_comp"), py::arg("dir_meta"),
        py::arg("vram_slot"), py::arg("ram_slot"),
        py::arg("inflight_slot"), py::arg("inflight_is_bypass"),
        py::arg("inflight_comp"), py::arg("inflight_cookie"),
        py::arg("ram_inflight_slot"), py::arg("ram_inflight_comp"), py::arg("ram_inflight_cookie"),
        py::arg("admit_score"),
        py::arg("vram_owner"), py::arg("vram_last_use"), py::arg("vram_pin_step"),
        py::arg("vram_slot_comp"), py::arg("vram_slot_cookie"),
        py::arg("ram_owner"), py::arg("ram_last_use"),
        py::arg("ram_slot_comp"), py::arg("ram_slot_cookie"),
        py::arg("h_in"), py::arg("route_ids"), py::arg("route_weights"),
        py::arg("num_valid_tokens"),
        py::arg("feat_scratch"), py::arg("logits_scratch"),
        py::arg("shadow_state"), py::arg("shadow_kv_cache"),
        py::arg("shared_w"),
        py::arg("lora_a"), py::arg("lora_b"), py::arg("p_in_b"),
        py::arg("e_emb"), py::arg("film_g"), py::arg("film_b"),
        py::arg("w_router_dma"), py::arg("bias_dma"),
        py::arg("q_dma_w"), py::arg("q_dma_b"),
        py::arg("layer"), py::arg("tl_dma"), py::arg("m_dma"),
        py::arg("nv_film_g"), py::arg("nv_film_b"),
        py::arg("w_router_nvme"), py::arg("bias_nvme"),
        py::arg("q_nvme_w"), py::arg("q_nvme_b"),
        py::arg("tl_nvme"), py::arg("m_nvme"),
        py::arg("spec_width"), py::arg("is_sigmoid"), py::arg("max_bg_inflight"),
        py::arg("inv_h_scale"), py::arg("gamma_dma"), py::arg("gamma_nvme"),
        py::arg("cal_alpha_dma"), py::arg("cal_beta_dma"),
        py::arg("cal_alpha_nvme"), py::arg("cal_beta_nvme"),
        py::arg("use_calibrated"), py::arg("top_k_margin"),
        py::arg("vram_slot_n_cmds") = c10::nullopt,
        py::arg("ram_slot_n_cmds") = c10::nullopt,
        py::arg("inflight_n_cmds") = c10::nullopt,
        py::arg("ram_inflight_n_cmds") = c10::nullopt,
        py::arg("ram_slot_format") = c10::nullopt,
        py::arg("vram_slot_needs_unpack") = c10::nullopt,
        py::arg("atoms_per_expert") = 0, py::arg("atom_bytes") = int64_t{0}, py::arg("sfb_bytes") = int64_t{0},
        py::arg("comp_slot_expected") = c10::nullopt,
        py::arg("kv_slot_offset") = 0, py::arg("start_slot") = 0,
        py::arg("run_l0_gru") = 0, py::arg("l0_add_ctx") = 0,
        py::arg("vram_slot_byte_off") = c10::nullopt,
        py::arg("ram_slot_byte_off") = c10::nullopt,
        py::arg("expert_rate_all") = c10::nullopt,
        py::arg("rate_bytes") = c10::nullopt,
        py::arg("num_rates") = 1,
        py::arg("tok_surv") = c10::nullopt,
        py::arg("rate_slabs") = c10::nullopt);

    m.def(
        "tiered_moe_embed_prefetch", &tiered_moe::tiered_moe_embed_prefetch,
        py::arg("control"), py::arg("dev_comp"), py::arg("dir_meta"),
        py::arg("vram_slot"), py::arg("ram_slot"),
        py::arg("inflight_slot"), py::arg("inflight_is_bypass"),
        py::arg("inflight_comp"), py::arg("inflight_cookie"),
        py::arg("ram_inflight_slot"), py::arg("ram_inflight_comp"), py::arg("ram_inflight_cookie"),
        py::arg("admit_score"),
        py::arg("vram_owner"), py::arg("vram_last_use"), py::arg("vram_pin_step"),
        py::arg("vram_slot_comp"), py::arg("vram_slot_cookie"),
        py::arg("ram_owner"), py::arg("ram_last_use"),
        py::arg("ram_slot_comp"), py::arg("ram_slot_cookie"),
        py::arg("emb_in"), py::arg("num_valid_tokens"),
        py::arg("feat_scratch"), py::arg("logits_scratch"),
        py::arg("fc1_w"), py::arg("fc1_b"), py::arg("fc2_w"), py::arg("fc2_b"),
        py::arg("w_router_tgt"), py::arg("bias_tgt"),
        py::arg("target_layer"), py::arg("m_dma"), py::arg("m_nvme"),
        py::arg("spec_width"), py::arg("is_sigmoid"), py::arg("max_bg_inflight"),
        py::arg("gamma_e"), py::arg("cal_alpha"), py::arg("cal_beta"),
        py::arg("use_calibrated"), py::arg("top_k_margin"),
        py::arg("vram_slot_n_cmds") = c10::nullopt,
        py::arg("ram_slot_n_cmds") = c10::nullopt,
        py::arg("inflight_n_cmds") = c10::nullopt,
        py::arg("ram_inflight_n_cmds") = c10::nullopt,
        py::arg("ram_slot_format") = c10::nullopt,
        py::arg("vram_slot_needs_unpack") = c10::nullopt,
        py::arg("atoms_per_expert") = 0, py::arg("atom_bytes") = int64_t{0}, py::arg("sfb_bytes") = int64_t{0},
        py::arg("comp_slot_expected") = c10::nullopt,
        py::arg("ctx_in") = c10::nullopt,
        py::arg("fc1_ctx_w") = c10::nullopt,
        py::arg("gamma_ctx") = 0.0,
        py::arg("vram_slot_byte_off") = c10::nullopt,
        py::arg("ram_slot_byte_off") = c10::nullopt,
        py::arg("expert_rate_all") = c10::nullopt,
        py::arg("rate_bytes") = c10::nullopt,
        py::arg("num_rates") = 1,
        py::arg("tok_surv") = c10::nullopt);

    m.def(
        "tiered_moe_wait_and_gather", &tiered_moe::tiered_moe_wait_and_gather,
        py::arg("control"), py::arg("dev_comp"), py::arg("dir_meta"), py::arg("device_pool"),
        py::arg("vram_slot"), py::arg("ram_slot"),
        py::arg("inflight_slot"), py::arg("inflight_is_bypass"),
        py::arg("ram_inflight_slot"), py::arg("ram_inflight_comp"),
        py::arg("vram_owner"), py::arg("vram_slot_comp"),
        py::arg("ram_owner"), py::arg("ram_slot_comp"),
        py::arg("active_count"), py::arg("active_expert_ids"),
        py::arg("gather_src_slots"), py::arg("wait_comp_slots"), py::arg("wait_cookies"),
        py::arg("stg_w1"), py::arg("stg_w2"), py::arg("stg_w1s"), py::arg("stg_w2s"),
        py::arg("stg_a1g"), py::arg("stg_w1a"), py::arg("stg_a2g"), py::arg("stg_w2a"),
        py::arg("layer_a1g"), py::arg("layer_w1a"), py::arg("layer_a2g"), py::arg("layer_w2a"),
        py::arg("layer"), py::arg("E"), py::arg("slab_bytes"),
        py::arg("b_w1"), py::arg("b_w2"), py::arg("b_w1s"), py::arg("b_w2s"),
        py::arg("vram_slot_n_cmds") = c10::nullopt,
        py::arg("ram_slot_n_cmds") = c10::nullopt,
        py::arg("inflight_n_cmds") = c10::nullopt,
        py::arg("ram_inflight_n_cmds") = c10::nullopt,
        py::arg("vram_slot_needs_unpack") = c10::nullopt,
        py::arg("wait_n_cmds") = c10::nullopt,
        py::arg("atoms_per_expert") = 0, py::arg("atom_bytes") = int64_t{0}, py::arg("sfb_bytes") = int64_t{0},
        py::arg("hidden_size") = 0, py::arg("i_atom") = 0, py::arg("n64_repack") = 0,
        py::arg("canonical_presplit") = 0,
        py::arg("slot_offsets") = c10::nullopt,
        py::arg("scales1") = c10::nullopt,
        py::arg("scales2") = c10::nullopt,
        py::arg("rate_slabs") = c10::nullopt);

    m.def(
        "tiered_moe_wait_only", &tiered_moe::tiered_moe_wait_only,
        py::arg("control"), py::arg("dev_comp"), py::arg("dir_meta"),
        py::arg("vram_slot"), py::arg("ram_slot"),
        py::arg("inflight_slot"), py::arg("inflight_is_bypass"),
        py::arg("ram_inflight_slot"), py::arg("ram_inflight_comp"),
        py::arg("vram_owner"), py::arg("vram_slot_comp"),
        py::arg("ram_owner"), py::arg("ram_slot_comp"),
        py::arg("active_count"), py::arg("active_expert_ids"),
        py::arg("wait_comp_slots"), py::arg("wait_cookies"),
        py::arg("layer"), py::arg("E"),
        py::arg("vram_slot_n_cmds") = c10::nullopt,
        py::arg("ram_slot_n_cmds") = c10::nullopt,
        py::arg("inflight_n_cmds") = c10::nullopt,
        py::arg("ram_inflight_n_cmds") = c10::nullopt,
        py::arg("wait_n_cmds") = c10::nullopt,
        py::arg("gather_src_slots") = c10::nullopt);

    m.def(
        "tiered_moe_wait_and_bind_p8", &tiered_moe::tiered_moe_wait_and_bind_p8,
        py::arg("control"), py::arg("dev_comp"), py::arg("dir_meta"),
        py::arg("vram_slot"), py::arg("ram_slot"),
        py::arg("inflight_slot"), py::arg("inflight_is_bypass"),
        py::arg("ram_inflight_slot"), py::arg("ram_inflight_comp"),
        py::arg("vram_owner"), py::arg("vram_slot_comp"),
        py::arg("ram_owner"), py::arg("ram_slot_comp"),
        py::arg("active_count"), py::arg("active_expert_ids"),
        py::arg("gather_src_slots"), py::arg("wait_comp_slots"), py::arg("wait_cookies"),
        py::arg("vram_slot_byte_off"), py::arg("expert_rate_all"), py::arg("rate_bytes"),
        py::arg("layer_w13_base_upload"), py::arg("layer_w2_base"),
        py::arg("layer"), py::arg("E"),
        py::arg("vram_slot_n_cmds") = c10::nullopt,
        py::arg("ram_slot_n_cmds") = c10::nullopt,
        py::arg("inflight_n_cmds") = c10::nullopt,
        py::arg("ram_inflight_n_cmds") = c10::nullopt,
        py::arg("ram_slot_format") = c10::nullopt,
        py::arg("vram_slot_needs_unpack") = c10::nullopt,
        py::arg("wait_n_cmds") = c10::nullopt,
        py::arg("device_pool") = c10::nullopt,
        py::arg("unpack_scratch") = c10::nullopt,
        py::arg("vram_slot_cookie") = c10::nullopt,
        py::arg("ram_slot_byte_off") = c10::nullopt,
        py::arg("ram_slot_cookie") = c10::nullopt,
        py::arg("atoms_per_expert") = 0,
        py::arg("hidden_size") = 0,
        py::arg("enable_ram_writeback") = 1,
        py::arg("comp_slot_expected") = c10::nullopt,
        py::arg("rate_slabs") = c10::nullopt);

    m.def(
        "tiered_moe_prefill_plan", &tiered_moe::tiered_moe_prefill_plan,
        py::arg("control"), py::arg("dev_comp"), py::arg("dir_meta"),
        py::arg("vram_slot"), py::arg("ram_slot"),
        py::arg("inflight_slot"), py::arg("inflight_is_bypass"),
        py::arg("inflight_comp"), py::arg("inflight_cookie"),
        py::arg("ram_inflight_slot"), py::arg("ram_inflight_comp"), py::arg("ram_inflight_cookie"),
        py::arg("vram_owner"), py::arg("vram_last_use"), py::arg("vram_pin_step"),
        py::arg("vram_slot_comp"), py::arg("vram_slot_cookie"),
        py::arg("ram_owner"), py::arg("ram_last_use"),
        py::arg("ram_slot_comp"), py::arg("ram_slot_cookie"),
        py::arg("expert_tile_base"),
        py::arg("slot_map"), py::arg("active_flag"),
        py::arg("cold_experts"), py::arg("cold_count"),
        py::arg("wave_slots"), py::arg("wave_comp"), py::arg("wave_cookies"), py::arg("wave_rslots"),
        py::arg("layer"), py::arg("E"), py::arg("wave_cap"),
        py::arg("vram_slot_n_cmds") = c10::nullopt,
        py::arg("ram_slot_n_cmds") = c10::nullopt,
        py::arg("inflight_n_cmds") = c10::nullopt,
        py::arg("ram_inflight_n_cmds") = c10::nullopt,
        py::arg("ram_slot_format") = c10::nullopt,
        py::arg("vram_slot_needs_unpack") = c10::nullopt,
        py::arg("wave_n_cmds") = c10::nullopt,
        py::arg("atoms_per_expert") = 0, py::arg("atom_bytes") = int64_t{0}, py::arg("sfb_bytes") = int64_t{0},
        py::arg("comp_slot_expected") = c10::nullopt);

    m.def(
        "tiered_moe_prefill_wave_prepare", &tiered_moe::tiered_moe_prefill_wave_prepare,
        py::arg("control"), py::arg("dev_comp"), py::arg("dir_meta"),
        py::arg("ram_slot"),
        py::arg("inflight_slot"), py::arg("inflight_is_bypass"),
        py::arg("vram_owner"), py::arg("vram_last_use"), py::arg("vram_pin_step"),
        py::arg("vram_slot_comp"), py::arg("vram_slot_cookie"),
        py::arg("ram_last_use"), py::arg("ram_slot_comp"), py::arg("ram_slot_cookie"),
        py::arg("slot_map"), py::arg("active_flag"),
        py::arg("cold_experts"), py::arg("cold_count"),
        py::arg("wave_slots"), py::arg("wave_comp"), py::arg("wave_cookies"), py::arg("wave_rslots"),
        py::arg("layer"), py::arg("E"), py::arg("wave_idx"), py::arg("wave_cap"),
        py::arg("vram_slot_n_cmds") = c10::nullopt,
        py::arg("ram_slot_n_cmds") = c10::nullopt,
        py::arg("inflight_n_cmds") = c10::nullopt,
        py::arg("ram_slot_format") = c10::nullopt,
        py::arg("vram_slot_needs_unpack") = c10::nullopt,
        py::arg("wave_n_cmds") = c10::nullopt,
        py::arg("atoms_per_expert") = 0, py::arg("atom_bytes") = int64_t{0}, py::arg("sfb_bytes") = int64_t{0},
        py::arg("comp_slot_expected") = c10::nullopt);

    m.def(
        "tiered_moe_prefill_prefetch_tile", &tiered_moe::tiered_moe_prefill_prefetch_tile,
        py::arg("control"), py::arg("dev_comp"), py::arg("dir_meta"),
        py::arg("vram_slot"), py::arg("ram_slot"),
        py::arg("inflight_slot"), py::arg("inflight_is_bypass"),
        py::arg("inflight_comp"), py::arg("inflight_cookie"),
        py::arg("ram_inflight_slot"), py::arg("ram_inflight_comp"), py::arg("ram_inflight_cookie"),
        py::arg("vram_owner"), py::arg("vram_last_use"), py::arg("vram_pin_step"),
        py::arg("vram_slot_comp"), py::arg("vram_slot_cookie"),
        py::arg("ram_owner"), py::arg("ram_last_use"),
        py::arg("ram_slot_comp"), py::arg("ram_slot_cookie"),
        py::arg("route_ids"), py::arg("num_valid_tokens"),
        py::arg("layer"), py::arg("E"), py::arg("next_tile_start"), py::arg("next_tile_end"),
        py::arg("vram_slot_n_cmds") = c10::nullopt,
        py::arg("ram_slot_n_cmds") = c10::nullopt,
        py::arg("inflight_n_cmds") = c10::nullopt,
        py::arg("ram_inflight_n_cmds") = c10::nullopt,
        py::arg("ram_slot_format") = c10::nullopt,
        py::arg("vram_slot_needs_unpack") = c10::nullopt,
        py::arg("atoms_per_expert") = 0, py::arg("atom_bytes") = int64_t{0}, py::arg("sfb_bytes") = int64_t{0},
        py::arg("comp_slot_expected") = c10::nullopt);

    m.def(
        "tiered_moe_unpack_w4a8_from_atoms", &tiered_moe::tiered_moe_unpack_w4a8_from_atoms,
        py::arg("raw_slabs"), py::arg("dst_w1"), py::arg("dst_w2"),
        py::arg("slab_bytes"), py::arg("atoms_per_expert"), py::arg("atom_bytes"),
        py::arg("hidden_size"), py::arg("i_atom"), py::arg("n64_repack"),
        py::arg("canonical_presplit") = 0);

    m.def(
        "tiered_moe_repack_w4a8_resident", &tiered_moe::tiered_moe_repack_w4a8_resident,
        py::arg("w13_rp"), py::arg("w2_rp"), py::arg("scratch_w13"), py::arg("scratch_w2"),
        py::arg("hidden_size"), py::arg("intermediate_size"), py::arg("n64_repack"),
        py::arg("repack_needed") = c10::nullopt,
        py::arg("canonical_presplit") = 0);

    m.def(
        "tiered_moe_finish_w4a8_repack", &tiered_moe::tiered_moe_finish_w4a8_repack,
        py::arg("repack_needed"), py::arg("repack_ready"), py::arg("repack_status"));

    m.def(
        "tiered_moe_unpack_trellismx_from_atoms", &tiered_moe::tiered_moe_unpack_trellismx_from_atoms,
        py::arg("raw_slabs"), py::arg("dst_slabs"),
        py::arg("atoms_per_expert"), py::arg("hidden_size"));

    m.def(
        "tiered_moe_trellis_tiled_plan", &tiered_moe::tiered_moe_trellis_tiled_plan,
        py::arg("control"), py::arg("dev_comp"), py::arg("dir_meta"),
        py::arg("vram_slot"), py::arg("ram_slot"),
        py::arg("inflight_slot"), py::arg("inflight_is_bypass"),
        py::arg("inflight_comp"), py::arg("inflight_cookie"),
        py::arg("ram_inflight_slot"), py::arg("ram_inflight_comp"), py::arg("ram_inflight_cookie"),
        py::arg("admit_score"),
        py::arg("vram_owner"), py::arg("vram_last_use"), py::arg("vram_pin_step"),
        py::arg("vram_slot_comp"), py::arg("vram_slot_cookie"),
        py::arg("ram_owner"), py::arg("ram_last_use"),
        py::arg("ram_slot_comp"), py::arg("ram_slot_cookie"),
        py::arg("route_ids"), py::arg("route_weights"),
        py::arg("num_valid_tokens"),
        py::arg("out_pass0_ids"), py::arg("out_pass0_weights"),
        py::arg("cold_experts"), py::arg("cold_count"),
        py::arg("wave_slots"), py::arg("wave_comp"), py::arg("wave_cookies"), py::arg("wave_rslots"),
        py::arg("vram_slot_byte_off"), py::arg("ram_slot_byte_off"),
        py::arg("expert_rate_all"), py::arg("rate_bytes"),
        py::arg("layer_w13_base_upload"), py::arg("layer_w2_base"),
        py::arg("layer"), py::arg("E"), py::arg("wave_cap"),
        py::arg("vram_slot_n_cmds") = c10::nullopt,
        py::arg("ram_slot_n_cmds") = c10::nullopt,
        py::arg("inflight_n_cmds") = c10::nullopt,
        py::arg("ram_inflight_n_cmds") = c10::nullopt,
        py::arg("ram_slot_format") = c10::nullopt,
        py::arg("vram_slot_needs_unpack") = c10::nullopt,
        py::arg("wave_n_cmds") = c10::nullopt,
        py::arg("atoms_per_expert") = 0,
        py::arg("comp_slot_expected") = c10::nullopt);

    m.def(
        "tiered_moe_trellis_tiled_wave_prepare", &tiered_moe::tiered_moe_trellis_tiled_wave_prepare,
        py::arg("control"), py::arg("dev_comp"), py::arg("dir_meta"),
        py::arg("vram_slot"), py::arg("ram_slot"),
        py::arg("inflight_slot"), py::arg("inflight_is_bypass"),
        py::arg("vram_owner"), py::arg("vram_last_use"), py::arg("vram_pin_step"),
        py::arg("vram_slot_comp"), py::arg("vram_slot_cookie"),
        py::arg("ram_owner"), py::arg("ram_last_use"),
        py::arg("ram_slot_comp"), py::arg("ram_slot_cookie"),
        py::arg("route_ids"), py::arg("route_weights"),
        py::arg("num_valid_tokens"),
        py::arg("out_wave_ids"), py::arg("out_wave_weights"),
        py::arg("active_flag"),
        py::arg("active_count"), py::arg("active_expert_ids"), py::arg("gather_src_slots"),
        py::arg("cold_experts"), py::arg("cold_count"),
        py::arg("wave_slots"), py::arg("wave_comp"), py::arg("wave_cookies"), py::arg("wave_rslots"),
        py::arg("vram_slot_byte_off"), py::arg("ram_slot_byte_off"),
        py::arg("expert_rate_all"), py::arg("rate_bytes"),
        py::arg("layer_w13_base_upload"), py::arg("layer_w2_base"),
        py::arg("layer"), py::arg("E"), py::arg("wave_idx"), py::arg("wave_cap"),
        py::arg("vram_slot_n_cmds") = c10::nullopt,
        py::arg("ram_slot_n_cmds") = c10::nullopt,
        py::arg("inflight_n_cmds") = c10::nullopt,
        py::arg("ram_slot_format") = c10::nullopt,
        py::arg("vram_slot_needs_unpack") = c10::nullopt,
        py::arg("wave_n_cmds") = c10::nullopt,
        py::arg("device_pool") = c10::nullopt,
        py::arg("unpack_scratch") = c10::nullopt,
        py::arg("atoms_per_expert") = 0,
        py::arg("hidden_size") = 0,
        py::arg("enable_ram_writeback") = 1,
        py::arg("comp_slot_expected") = c10::nullopt);

    m.def(
        "tiered_moe_add_bf16_if_active", &tiered_moe::tiered_moe_add_bf16_if_active,
        py::arg("dst"), py::arg("src"), py::arg("active_flag"));

    m.def("restrict_draft_routes", &tiered_moe::restrict_draft_routes);

    m.def(
        "tiered_moe_mask_csf_active_ids", &tiered_moe::tiered_moe_mask_csf_active_ids,
        py::arg("active_count"), py::arg("active_expert_ids"), py::arg("gather_src_slots"),
        py::arg("out_ids"), py::arg("s_active"));

    m.def(
        "tiered_moe_gather_csf_scales", &tiered_moe::tiered_moe_gather_csf_scales,
        py::arg("active_count"), py::arg("active_expert_ids"), py::arg("gather_src_slots"),
        py::arg("exp_w1s"), py::arg("exp_w2s"), py::arg("stg_w1s"), py::arg("stg_w2s"),
        py::arg("num_experts"), py::arg("s_active"));
}
