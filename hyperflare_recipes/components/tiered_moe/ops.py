# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Dynamo and AOTInductor-safe custom operators for 3-tier MoE weight offloading."""

from __future__ import annotations

from contextlib import contextmanager
import itertools
from pathlib import Path
from typing import Any

import torch

from hyperflare_recipes.components.tiered_moe_kernel import initialize as init_tiered_kernel
from ignition.preparation.persistent import _ACTIVE_STORAGE

_PRED_PARAMS: dict[int, tuple[float, float, float, float, float, float, float, int]] = {}
_PRED_PARAM_HANDLES = itertools.count(1)


def register_pred_params(
    inv_h_scale: float,
    gamma_dma: float,
    gamma_nvme: float,
    cal_alpha_dma: float,
    cal_beta_dma: float,
    cal_alpha_nvme: float,
    cal_beta_nvme: float,
    use_calibrated: int,
) -> int:
    """Register per-layer learned predictor calibration scalars behind an unbacked integer handle."""
    handle = next(_PRED_PARAM_HANDLES)
    _PRED_PARAMS[handle] = (
        float(inv_h_scale),
        float(gamma_dma),
        float(gamma_nvme),
        float(cal_alpha_dma),
        float(cal_beta_dma),
        float(cal_alpha_nvme),
        float(cal_beta_nvme),
        int(use_calibrated),
    )
    return handle


@contextmanager
def temporary_expert_loading():
    """Temporarily detach active CoreStorage so streamed expert weights stay out of persistent arenas."""
    token = _ACTIVE_STORAGE.set(None)
    try:
        yield
    finally:
        _ACTIVE_STORAGE.reset(token)


def _kernel_mod(cache_dir: str):
    return init_tiered_kernel(Path(cache_dir))


# State list layout (29 tensors, all persistent on CUDA):
#   [0] control, [1] dev_comp, [2] dir_meta,
#   [3] vram_slot, [4] ram_slot,
#   [5] inflight_slot, [6] inflight_is_bypass, [7] inflight_comp, [8] inflight_cookie,
#   [9] ram_inflight_slot, [10] ram_inflight_comp, [11] ram_inflight_cookie,
#   [12] admit_score,
#   [13] vram_owner, [14] vram_last_use, [15] vram_pin_step, [16] vram_slot_comp, [17] vram_slot_cookie,
#   [18] ram_owner, [19] ram_last_use, [20] ram_slot_comp, [21] ram_slot_cookie,
#   [22] vram_slot_n_cmds, [23] ram_slot_n_cmds, [24] inflight_n_cmds, [25] ram_inflight_n_cmds,
#   [26] ram_slot_format, [27] vram_slot_needs_unpack, [28] comp_slot_expected
#
# state_reads removes index [2] (dir_meta), yielding 28 tensors indexed [0..27]
# (or 21 tensors indexed [0..20] for legacy single-extent callers).
#
# Active scratch list layout (6 tensors):
#   [0] active_count, [1] active_expert_ids, [2] gather_src_slots,
#   [3] wait_comp_slots, [4] wait_cookies, [5] wait_n_cmds
#
# Staging list layout (8 tensors):
#   [0] stg_w1, [1] stg_w2, [2] stg_w1s, [3] stg_w2s, [4] stg_a1g, [5] stg_w1a, [6] stg_a2g, [7] stg_w2a


def _canonical_state_reads(
    state_reads: list[torch.Tensor],
) -> tuple[
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor | None,
]:
    comp_expected = state_reads[27] if len(state_reads) >= 28 else None
    if len(state_reads) >= 27:
        return (
            state_reads[21],
            state_reads[22],
            state_reads[23],
            state_reads[24],
            state_reads[25],
            state_reads[26],
            comp_expected,
        )
    return (None, None, None, None, None, None, comp_expected)


def _wait_n_cmds_read(active_reads: list[torch.Tensor]) -> torch.Tensor | None:
    return active_reads[4] if len(active_reads) >= 5 else None


@torch.library.custom_op(
    "flare::tiered_moe_demand_and_remap",
    mutates_args=("dir_meta", "active_count", "out_local_ids", "out_weights"),
)
def _op_demand_and_remap(
    dir_meta: torch.Tensor,
    state_reads: list[torch.Tensor],
    active_count: torch.Tensor,
    active_reads: list[torch.Tensor],
    route_ids: torch.Tensor,
    route_weights: torch.Tensor,
    num_valid_tokens: torch.Tensor | None,
    out_local_ids: torch.Tensor,
    out_weights: torch.Tensor,
    layer: int,
    num_experts: int,
    s_active: int,
    tile_start: int,
    tile_end: int,
    cache_dir: str,
    atoms_per_expert: int = 0,
    atom_bytes: int = 0,
    sfb_bytes: int = 0,
    vram_slot_byte_off: torch.Tensor | None = None,
    ram_slot_byte_off: torch.Tensor | None = None,
    expert_rate_all: torch.Tensor | None = None,
    rate_bytes: torch.Tensor | None = None,
    num_rates: int = 1,
    direct_p8_mode: int = 0,
) -> None:
    v_ncmds, r_ncmds, inf_ncmds, rinf_ncmds, r_fmt, v_unpk, comp_expected = _canonical_state_reads(state_reads)
    _kernel_mod(cache_dir).tiered_moe_demand_and_remap(
        state_reads[0], state_reads[1], dir_meta,
        state_reads[2], state_reads[3],
        state_reads[4], state_reads[5], state_reads[6], state_reads[7],
        state_reads[8], state_reads[9], state_reads[10],
        state_reads[11],
        state_reads[12], state_reads[13], state_reads[14], state_reads[15], state_reads[16],
        state_reads[17], state_reads[18], state_reads[19], state_reads[20],
        route_ids, route_weights, num_valid_tokens,
        out_local_ids, out_weights,
        active_count, active_reads[0], active_reads[1], active_reads[2], active_reads[3],
        layer, num_experts, s_active, tile_start, tile_end,
        v_ncmds, r_ncmds, inf_ncmds, rinf_ncmds, r_fmt, v_unpk, _wait_n_cmds_read(active_reads),
        atoms_per_expert, atom_bytes, sfb_bytes, comp_expected,
        vram_slot_byte_off, ram_slot_byte_off, expert_rate_all, rate_bytes,
        num_rates, direct_p8_mode,
    )


@_op_demand_and_remap.register_fake
def _fake_demand_and_remap(
    dir_meta, state_reads, active_count, active_reads, route_ids, route_weights, num_valid_tokens,
    out_local_ids, out_weights, layer, num_experts, s_active, tile_start, tile_end, cache_dir,
    atoms_per_expert=0, atom_bytes=0, sfb_bytes=0,
    vram_slot_byte_off=None, ram_slot_byte_off=None, expert_rate_all=None, rate_bytes=None,
    num_rates=1, direct_p8_mode=0,
) -> None:
    pass


@torch.library.custom_op(
    "flare::tiered_moe_set_tok_surv",
    mutates_args=("pred_tok",),
)
def _op_set_tok_surv(
    dir_meta: torch.Tensor,
    pred_tok: torch.Tensor,
    pred_reads: list[torch.Tensor],
    tok_surv_in: torch.Tensor | None,
    num_valid_tokens: torch.Tensor | None,
    cache_dir: str,
) -> None:
    del pred_tok
    if len(pred_reads) < 5:
        return
    _kernel_mod(cache_dir).tiered_moe_set_tok_surv(
        dir_meta,
        pred_reads[4],
        tok_surv_in.contiguous() if tok_surv_in is not None else None,
        num_valid_tokens,
    )


@_op_set_tok_surv.register_fake
def _fake_set_tok_surv(
    dir_meta, pred_tok, pred_reads, tok_surv_in, num_valid_tokens, cache_dir,
) -> None:
    pass


@torch.library.custom_op(
    "flare::tiered_moe_demand_and_wait",
    mutates_args=("dir_meta", "active_count", "out_local_ids", "out_weights"),
)
def _op_demand_and_wait(
    dir_meta: torch.Tensor,
    state_reads: list[torch.Tensor],
    active_count: torch.Tensor,
    active_reads: list[torch.Tensor],
    route_ids: torch.Tensor,
    route_weights: torch.Tensor,
    num_valid_tokens: torch.Tensor | None,
    out_local_ids: torch.Tensor,
    out_weights: torch.Tensor,
    layer: int,
    num_experts: int,
    s_active: int,
    tile_start: int,
    tile_end: int,
    cache_dir: str,
    atoms_per_expert: int = 0,
    atom_bytes: int = 0,
    sfb_bytes: int = 0,
) -> None:
    v_ncmds, r_ncmds, inf_ncmds, rinf_ncmds, r_fmt, v_unpk, comp_expected = _canonical_state_reads(state_reads)
    _kernel_mod(cache_dir).tiered_moe_demand_and_wait(
        state_reads[0], state_reads[1], dir_meta,
        state_reads[2], state_reads[3],
        state_reads[4], state_reads[5], state_reads[6], state_reads[7],
        state_reads[8], state_reads[9], state_reads[10],
        state_reads[11],
        state_reads[12], state_reads[13], state_reads[14], state_reads[15], state_reads[16],
        state_reads[17], state_reads[18], state_reads[19], state_reads[20],
        route_ids, route_weights, num_valid_tokens,
        out_local_ids, out_weights,
        active_count, active_reads[0], active_reads[1], active_reads[2], active_reads[3],
        layer, num_experts, s_active, tile_start, tile_end,
        v_ncmds, r_ncmds, inf_ncmds, rinf_ncmds, r_fmt, v_unpk, _wait_n_cmds_read(active_reads),
        atoms_per_expert, atom_bytes, sfb_bytes, comp_expected,
    )


@_op_demand_and_wait.register_fake
def _fake_demand_and_wait(
    dir_meta, state_reads, active_count, active_reads, route_ids, route_weights, num_valid_tokens,
    out_local_ids, out_weights, layer, num_experts, s_active, tile_start, tile_end, cache_dir,
    atoms_per_expert=0, atom_bytes=0, sfb_bytes=0,
) -> None:
    pass


@torch.library.custom_op(
    "flare::tiered_moe_tile_prepare",
    mutates_args=("dir_meta", "device_pool", "active_count", "staging", "out_local_ids", "out_weights"),
)
def _op_tile_prepare(
    dir_meta: torch.Tensor,
    state_reads: list[torch.Tensor],
    device_pool: torch.Tensor,
    active_count: torch.Tensor,
    active_reads: list[torch.Tensor],
    staging: list[torch.Tensor],
    layer_scales: list[torch.Tensor],
    route_ids: torch.Tensor,
    route_weights: torch.Tensor,
    num_valid_tokens: torch.Tensor | None,
    out_local_ids: torch.Tensor,
    out_weights: torch.Tensor,
    layer: int,
    num_experts: int,
    s_active: int,
    tile_start: int,
    tile_end: int,
    slab_bytes: int,
    b_w1: int,
    b_w2: int,
    b_w1s: int,
    b_w2s: int,
    cache_dir: str,
    atoms_per_expert: int = 0,
    atom_bytes: int = 0,
    sfb_bytes: int = 0,
    hidden_size: int = 0,
    i_atom: int = 0,
    n64_repack: int = 0,
    canonical_presplit: int = 0,
) -> None:
    v_ncmds, r_ncmds, inf_ncmds, rinf_ncmds, r_fmt, v_unpk, comp_expected = _canonical_state_reads(state_reads)
    wait_n_cmds = _wait_n_cmds_read(active_reads)
    mod = _kernel_mod(cache_dir)
    mod.tiered_moe_demand_and_remap(
        state_reads[0], state_reads[1], dir_meta,
        state_reads[2], state_reads[3],
        state_reads[4], state_reads[5], state_reads[6], state_reads[7],
        state_reads[8], state_reads[9], state_reads[10],
        state_reads[11],
        state_reads[12], state_reads[13], state_reads[14], state_reads[15], state_reads[16],
        state_reads[17], state_reads[18], state_reads[19], state_reads[20],
        route_ids, route_weights, num_valid_tokens,
        out_local_ids, out_weights,
        active_count, active_reads[0], active_reads[1], active_reads[2], active_reads[3],
        layer, num_experts, s_active, tile_start, tile_end,
        v_ncmds, r_ncmds, inf_ncmds, rinf_ncmds, r_fmt, v_unpk, wait_n_cmds,
        atoms_per_expert, atom_bytes, sfb_bytes, comp_expected,
    )
    mod.tiered_moe_wait_and_gather(
        state_reads[0], state_reads[1], dir_meta, device_pool,
        state_reads[2], state_reads[3], state_reads[4], state_reads[5],
        state_reads[8], state_reads[9],
        state_reads[12], state_reads[15], state_reads[17], state_reads[19],
        active_count, active_reads[0], active_reads[1], active_reads[2], active_reads[3],
        staging[0], staging[1], staging[2], staging[3],
        staging[4], staging[5], staging[6], staging[7],
        layer_scales[0], layer_scales[1], layer_scales[2], layer_scales[3],
        layer, num_experts, slab_bytes, b_w1, b_w2, b_w1s, b_w2s,
        v_ncmds, r_ncmds, inf_ncmds, rinf_ncmds, v_unpk, wait_n_cmds,
        atoms_per_expert, atom_bytes, sfb_bytes, hidden_size, i_atom, n64_repack, canonical_presplit,
    )


@_op_tile_prepare.register_fake
def _fake_tile_prepare(
    dir_meta, state_reads, device_pool, active_count, active_reads, staging, layer_scales,
    route_ids, route_weights, num_valid_tokens, out_local_ids, out_weights,
    layer, num_experts, s_active, tile_start, tile_end,
    slab_bytes, b_w1, b_w2, b_w1s, b_w2s, cache_dir,
    atoms_per_expert=0, atom_bytes=0, sfb_bytes=0, hidden_size=0, i_atom=0, n64_repack=0,
    canonical_presplit=0,
) -> None:
    pass


@torch.library.custom_op(
    "flare::tiered_moe_fork_direct_prefetch",
    mutates_args=("dir_meta", "pred_tok"),
)
def _op_fork_direct_prefetch(
    dir_meta: torch.Tensor,
    state_reads: list[torch.Tensor],
    pred_tok: torch.Tensor,
    pred_reads: list[torch.Tensor],
    source: torch.Tensor,
    num_valid_tokens: torch.Tensor | None,
    order_dep: torch.Tensor,
    w_router_dma: torch.Tensor,
    bias_dma: torch.Tensor | None,
    w_router_nvme: torch.Tensor | None,
    bias_nvme: torch.Tensor | None,
    tl_dma: int,
    m_dma: int,
    tl_nvme: int,
    m_nvme: int,
    spec_width: int,
    is_sigmoid: int,
    max_bg_inflight: int,
    auxiliary_stream: int,
    cache_dir: str,
    atoms_per_expert: int = 0,
    atom_bytes: int = 0,
    sfb_bytes: int = 0,
    vram_slot_byte_off: torch.Tensor | None = None,
    ram_slot_byte_off: torch.Tensor | None = None,
    expert_rate_all: torch.Tensor | None = None,
    rate_bytes: torch.Tensor | None = None,
    num_rates: int = 1,
) -> None:
    del pred_tok, order_dep
    v_ncmds, r_ncmds, inf_ncmds, rinf_ncmds, r_fmt, v_unpk, comp_expected = _canonical_state_reads(state_reads)
    main = torch.cuda.current_stream(source.device)
    pred_nv: torch.Tensor | None = None
    if num_valid_tokens is not None:
        # Copy transient num_valid_tokens into a persistent 4-byte slot on the main stream before
        # forking so main-stream transient arena reuse cannot clobber it while auxiliary kernels run.
        pred_nv = pred_reads[3]
        pred_nv.copy_(num_valid_tokens.reshape(1), non_blocking=True)
    auxiliary = torch.cuda.ExternalStream(auxiliary_stream, device=source.device)
    auxiliary.wait_stream(main)
    with torch.cuda.stream(auxiliary):
        _kernel_mod(cache_dir).tiered_moe_direct_prefetch(
            state_reads[0], state_reads[1], dir_meta,
            state_reads[2], state_reads[3],
            state_reads[4], state_reads[5], state_reads[6], state_reads[7],
            state_reads[8], state_reads[9], state_reads[10],
            state_reads[11],
            state_reads[12], state_reads[13], state_reads[14], state_reads[15], state_reads[16],
            state_reads[17], state_reads[18], state_reads[19], state_reads[20],
            source, pred_nv, pred_reads[0],
            w_router_dma, bias_dma,
            tl_dma, m_dma,
            w_router_nvme, bias_nvme,
            tl_nvme if w_router_nvme is not None else -1, m_nvme,
            spec_width, is_sigmoid, max_bg_inflight,
            v_ncmds, r_ncmds, inf_ncmds, rinf_ncmds, r_fmt, v_unpk,
            atoms_per_expert, atom_bytes, sfb_bytes, comp_expected,
            vram_slot_byte_off, ram_slot_byte_off, expert_rate_all, rate_bytes, num_rates,
            pred_reads[4] if len(pred_reads) >= 5 else None,
        )


@_op_fork_direct_prefetch.register_fake
def _fake_fork_direct_prefetch(
    dir_meta, state_reads, pred_tok, pred_reads, source, num_valid_tokens, order_dep,
    w_router_dma, bias_dma, w_router_nvme, bias_nvme,
    tl_dma, m_dma, tl_nvme, m_nvme, spec_width, is_sigmoid, max_bg_inflight,
    auxiliary_stream, cache_dir,
    atoms_per_expert=0, atom_bytes=0, sfb_bytes=0,
    vram_slot_byte_off=None, ram_slot_byte_off=None, expert_rate_all=None, rate_bytes=None,
    num_rates=1,
) -> None:
    pass


@torch.library.custom_op(
    "flare::tiered_moe_shadow_init_ctx",
    mutates_args=("pred_tok",),
)
def _op_shadow_init_ctx(
    dir_meta: torch.Tensor,
    state_reads: list[torch.Tensor],
    pred_tok: torch.Tensor,
    pred_reads: list[torch.Tensor],
    draft_ctx: torch.Tensor | None,
    num_valid_tokens: torch.Tensor | None,
    ctx_weights: list[torch.Tensor | None],
    da_nw: torch.Tensor,
    da_kvw: torch.Tensor,
    ctx_mode: int,
    t_cap: int,
    cache_dir: str,
) -> None:
    del pred_tok
    _kernel_mod(cache_dir).tiered_moe_shadow_init_ctx(
        state_reads[0], dir_meta,
        draft_ctx.contiguous() if draft_ctx is not None else None,
        num_valid_tokens,
        pred_reads[0], pred_reads[1], pred_reads[2],
        ctx_weights[0], ctx_weights[1], ctx_weights[2], ctx_weights[3], ctx_weights[4],
        ctx_weights[5], ctx_weights[6],
        da_nw, da_kvw,
        ctx_mode, t_cap,
    )


@_op_shadow_init_ctx.register_fake
def _fake_shadow_init_ctx(
    dir_meta, state_reads, pred_tok, pred_reads, draft_ctx, num_valid_tokens,
    ctx_weights, da_nw, da_kvw, ctx_mode, t_cap, cache_dir,
) -> None:
    pass


@torch.library.custom_op(
    "flare::tiered_moe_fork_predict_shadow_recur",
    mutates_args=("dir_meta", "pred_tok"),
)
def _op_fork_predict_shadow_recur(
    dir_meta: torch.Tensor,
    state_reads: list[torch.Tensor],
    pred_tok: torch.Tensor,
    pred_reads: list[torch.Tensor],
    source: torch.Tensor,
    route_ids: torch.Tensor,
    route_weights: torch.Tensor,
    num_valid_tokens: torch.Tensor | None,
    order_dep: torch.Tensor,
    shared_weights: list[torch.Tensor],
    layer_weights: list[torch.Tensor | None],
    w_router_dma: torch.Tensor,
    bias_dma: torch.Tensor | None,
    w_router_nvme: torch.Tensor | None,
    bias_nvme: torch.Tensor | None,
    layer: int,
    tl_dma: int,
    m_dma: int,
    tl_nvme: int,
    m_nvme: int,
    spec_width: int,
    is_sigmoid: int,
    max_bg_inflight: int,
    inv_h_scale: float,
    gamma_dma: float,
    gamma_nvme: float,
    cal_alpha_dma: float,
    cal_beta_dma: float,
    cal_alpha_nvme: float,
    cal_beta_nvme: float,
    use_calibrated: int,
    top_k_margin: int,
    auxiliary_stream: int,
    cache_dir: str,
    atoms_per_expert: int = 0,
    atom_bytes: int = 0,
    sfb_bytes: int = 0,
    kv_slot_offset: int = 0,
    start_slot: int = 0,
    run_l0_gru: int = 0,
    l0_add_ctx: int = 0,
    vram_slot_byte_off: torch.Tensor | None = None,
    ram_slot_byte_off: torch.Tensor | None = None,
    expert_rate_all: torch.Tensor | None = None,
    rate_bytes: torch.Tensor | None = None,
    num_rates: int = 1,
) -> None:
    del order_dep
    v_ncmds, r_ncmds, inf_ncmds, rinf_ncmds, r_fmt, v_unpk, comp_expected = _canonical_state_reads(state_reads)
    main = torch.cuda.current_stream(source.device)
    pred_nv: torch.Tensor | None = None
    if num_valid_tokens is not None:
        # Copy transient num_valid_tokens into a persistent 4-byte slot on the main stream before
        # forking so main-stream transient arena reuse cannot clobber it while auxiliary kernels run.
        pred_nv = pred_reads[3]
        pred_nv.copy_(num_valid_tokens.reshape(1), non_blocking=True)
    auxiliary = torch.cuda.ExternalStream(auxiliary_stream, device=source.device)
    auxiliary.wait_stream(main)
    with torch.cuda.stream(auxiliary):
        _kernel_mod(cache_dir).tiered_moe_predict_shadow_recur_and_issue(
            state_reads[0], state_reads[1], dir_meta,
            state_reads[2], state_reads[3],
            state_reads[4], state_reads[5], state_reads[6], state_reads[7],
            state_reads[8], state_reads[9], state_reads[10],
            state_reads[11],
            state_reads[12], state_reads[13], state_reads[14], state_reads[15], state_reads[16],
            state_reads[17], state_reads[18], state_reads[19], state_reads[20],
            source, route_ids, route_weights, pred_nv,
            pred_tok, pred_reads[0], pred_reads[1], pred_reads[2],
            shared_weights,
            layer_weights[0], layer_weights[1], layer_weights[2], layer_weights[3],
            layer_weights[4], layer_weights[5],
            w_router_dma, bias_dma,
            layer_weights[6], layer_weights[7],
            layer, tl_dma, m_dma,
            layer_weights[8], layer_weights[9],
            w_router_nvme, bias_nvme,
            layer_weights[10], layer_weights[11],
            tl_nvme if w_router_nvme is not None else -1, m_nvme,
            spec_width, is_sigmoid, max_bg_inflight,
            inv_h_scale, gamma_dma, gamma_nvme,
            cal_alpha_dma, cal_beta_dma,
            cal_alpha_nvme, cal_beta_nvme,
            use_calibrated, top_k_margin,
            v_ncmds, r_ncmds, inf_ncmds, rinf_ncmds, r_fmt, v_unpk,
            atoms_per_expert, atom_bytes, sfb_bytes, comp_expected,
            kv_slot_offset, start_slot, run_l0_gru, l0_add_ctx,
            vram_slot_byte_off, ram_slot_byte_off, expert_rate_all, rate_bytes, num_rates,
            pred_reads[4] if len(pred_reads) >= 5 else None,
        )


@_op_fork_predict_shadow_recur.register_fake
def _fake_fork_predict_shadow_recur(
    dir_meta, state_reads, pred_tok, pred_reads, source, route_ids, route_weights, num_valid_tokens,
    order_dep, shared_weights, layer_weights, w_router_dma, bias_dma, w_router_nvme, bias_nvme,
    layer, tl_dma, m_dma, tl_nvme, m_nvme, spec_width, is_sigmoid, max_bg_inflight,
    inv_h_scale, gamma_dma, gamma_nvme, cal_alpha_dma, cal_beta_dma, cal_alpha_nvme, cal_beta_nvme,
    use_calibrated, top_k_margin, auxiliary_stream, cache_dir,
    atoms_per_expert=0, atom_bytes=0, sfb_bytes=0,
    kv_slot_offset=0, start_slot=0, run_l0_gru=0, l0_add_ctx=0,
    vram_slot_byte_off=None, ram_slot_byte_off=None, expert_rate_all=None, rate_bytes=None,
    num_rates=1,
) -> None:
    pass


@torch.library.custom_op(
    "flare::tiered_moe_fork_predict_shadow_recur_handle",
    mutates_args=("dir_meta", "pred_tok"),
)
def _op_fork_predict_shadow_recur_handle(
    dir_meta: torch.Tensor,
    state_reads: list[torch.Tensor],
    pred_tok: torch.Tensor,
    pred_reads: list[torch.Tensor],
    source: torch.Tensor,
    route_ids: torch.Tensor,
    route_weights: torch.Tensor,
    num_valid_tokens: torch.Tensor | None,
    order_dep: torch.Tensor,
    shared_weights: list[torch.Tensor],
    layer_weights: list[torch.Tensor | None],
    w_router_dma: torch.Tensor,
    bias_dma: torch.Tensor | None,
    w_router_nvme: torch.Tensor | None,
    bias_nvme: torch.Tensor | None,
    layer: int,
    tl_dma: int,
    m_dma: int,
    tl_nvme: int,
    m_nvme: int,
    spec_width: int,
    is_sigmoid: int,
    max_bg_inflight: int,
    pred_params_handle: int,
    top_k_margin: int,
    auxiliary_stream: int,
    cache_dir: str,
    atoms_per_expert: int = 0,
    atom_bytes: int = 0,
    sfb_bytes: int = 0,
    kv_slot_offset: int = 0,
    start_slot: int = 0,
    run_l0_gru: int = 0,
    l0_add_ctx: int = 0,
    vram_slot_byte_off: torch.Tensor | None = None,
    ram_slot_byte_off: torch.Tensor | None = None,
    expert_rate_all: torch.Tensor | None = None,
    rate_bytes: torch.Tensor | None = None,
    num_rates: int = 1,
) -> None:
    (
        inv_h_scale,
        gamma_dma,
        gamma_nvme,
        cal_alpha_dma,
        cal_beta_dma,
        cal_alpha_nvme,
        cal_beta_nvme,
        use_calibrated,
    ) = _PRED_PARAMS[int(pred_params_handle)]
    del order_dep
    v_ncmds, r_ncmds, inf_ncmds, rinf_ncmds, r_fmt, v_unpk, comp_expected = _canonical_state_reads(state_reads)
    main = torch.cuda.current_stream(source.device)
    pred_nv: torch.Tensor | None = None
    if num_valid_tokens is not None:
        pred_nv = pred_reads[3]
        pred_nv.copy_(num_valid_tokens.reshape(1), non_blocking=True)
    auxiliary = torch.cuda.ExternalStream(auxiliary_stream, device=source.device)
    auxiliary.wait_stream(main)
    with torch.cuda.stream(auxiliary):
        _kernel_mod(cache_dir).tiered_moe_predict_shadow_recur_and_issue(
            state_reads[0], state_reads[1], dir_meta,
            state_reads[2], state_reads[3],
            state_reads[4], state_reads[5], state_reads[6], state_reads[7],
            state_reads[8], state_reads[9], state_reads[10],
            state_reads[11],
            state_reads[12], state_reads[13], state_reads[14], state_reads[15], state_reads[16],
            state_reads[17], state_reads[18], state_reads[19], state_reads[20],
            source, route_ids, route_weights, pred_nv,
            pred_tok, pred_reads[0], pred_reads[1], pred_reads[2],
            shared_weights,
            layer_weights[0], layer_weights[1], layer_weights[2], layer_weights[3],
            layer_weights[4], layer_weights[5],
            w_router_dma, bias_dma,
            layer_weights[6], layer_weights[7],
            layer, tl_dma, m_dma,
            layer_weights[8], layer_weights[9],
            w_router_nvme, bias_nvme,
            layer_weights[10], layer_weights[11],
            tl_nvme if w_router_nvme is not None else -1, m_nvme,
            spec_width, is_sigmoid, max_bg_inflight,
            inv_h_scale, gamma_dma, gamma_nvme,
            cal_alpha_dma, cal_beta_dma,
            cal_alpha_nvme, cal_beta_nvme,
            use_calibrated, top_k_margin,
            v_ncmds, r_ncmds, inf_ncmds, rinf_ncmds, r_fmt, v_unpk,
            atoms_per_expert, atom_bytes, sfb_bytes, comp_expected,
            kv_slot_offset, start_slot, run_l0_gru, l0_add_ctx,
            vram_slot_byte_off, ram_slot_byte_off, expert_rate_all, rate_bytes, num_rates,
            pred_reads[4] if len(pred_reads) >= 5 else None,
        )


@_op_fork_predict_shadow_recur_handle.register_fake
def _fake_fork_predict_shadow_recur_handle(
    dir_meta, state_reads, pred_tok, pred_reads, source, route_ids, route_weights, num_valid_tokens,
    order_dep, shared_weights, layer_weights, w_router_dma, bias_dma, w_router_nvme, bias_nvme,
    layer, tl_dma, m_dma, tl_nvme, m_nvme, spec_width, is_sigmoid, max_bg_inflight,
    pred_params_handle, top_k_margin, auxiliary_stream, cache_dir,
    atoms_per_expert=0, atom_bytes=0, sfb_bytes=0,
    kv_slot_offset=0, start_slot=0, run_l0_gru=0, l0_add_ctx=0,
    vram_slot_byte_off=None, ram_slot_byte_off=None, expert_rate_all=None, rate_bytes=None,
    num_rates=1,
) -> None:
    pass


@torch.library.custom_op(
    "flare::tiered_moe_join_predict",
    mutates_args=("dir_meta", "pred_tok"),
)
def _op_join_predict(
    dir_meta: torch.Tensor,
    pred_tok: torch.Tensor,
    source: torch.Tensor,
    route_ids: torch.Tensor,
    route_weights: torch.Tensor,
    num_valid_tokens: torch.Tensor | None,
    routed_out: torch.Tensor,
    auxiliary_stream: int,
) -> None:
    del dir_meta, pred_tok, source, route_ids, route_weights, num_valid_tokens
    main = torch.cuda.current_stream(routed_out.device)
    auxiliary = torch.cuda.ExternalStream(auxiliary_stream, device=routed_out.device)
    main.wait_stream(auxiliary)


@_op_join_predict.register_fake
def _fake_join_predict(
    dir_meta, pred_tok, source, route_ids, route_weights, num_valid_tokens,
    routed_out, auxiliary_stream,
) -> None:
    pass


@torch.library.custom_op(
    "flare::tiered_moe_wait_and_gather",
    mutates_args=("dir_meta", "device_pool", "staging", "local_ids_dep"),
)
def _op_wait_and_gather(
    dir_meta: torch.Tensor,
    state_reads: list[torch.Tensor],
    device_pool: torch.Tensor,
    active_count: torch.Tensor,
    active_reads: list[torch.Tensor],
    staging: list[torch.Tensor],
    layer_scales: list[torch.Tensor],
    local_ids_dep: torch.Tensor,
    pred_order_dep: torch.Tensor,
    layer: int,
    num_experts: int,
    slab_bytes: int,
    b_w1: int,
    b_w2: int,
    b_w1s: int,
    b_w2s: int,
    cache_dir: str,
    atoms_per_expert: int = 0,
    atom_bytes: int = 0,
    sfb_bytes: int = 0,
    hidden_size: int = 0,
    i_atom: int = 0,
    n64_repack: int = 0,
    canonical_presplit: int = 0,
) -> None:
    del local_ids_dep, pred_order_dep
    v_ncmds, r_ncmds, inf_ncmds, rinf_ncmds, _r_fmt, v_unpk, _comp_expected = _canonical_state_reads(state_reads)
    _kernel_mod(cache_dir).tiered_moe_wait_and_gather(
        state_reads[0], state_reads[1], dir_meta, device_pool,
        state_reads[2], state_reads[3], state_reads[4], state_reads[5],
        state_reads[8], state_reads[9],
        state_reads[12], state_reads[15], state_reads[17], state_reads[19],
        active_count, active_reads[0], active_reads[1], active_reads[2], active_reads[3],
        staging[0], staging[1], staging[2], staging[3],
        staging[4], staging[5], staging[6], staging[7],
        layer_scales[0], layer_scales[1], layer_scales[2], layer_scales[3],
        layer, num_experts, slab_bytes, b_w1, b_w2, b_w1s, b_w2s,
        v_ncmds, r_ncmds, inf_ncmds, rinf_ncmds, v_unpk, _wait_n_cmds_read(active_reads),
        atoms_per_expert, atom_bytes, sfb_bytes, hidden_size, i_atom, n64_repack, canonical_presplit,
    )


@_op_wait_and_gather.register_fake
def _fake_wait_and_gather(
    dir_meta, state_reads, device_pool, active_count, active_reads, staging, layer_scales, local_ids_dep, pred_order_dep,
    layer, num_experts, slab_bytes, b_w1, b_w2, b_w1s, b_w2s, cache_dir,
    atoms_per_expert=0, atom_bytes=0, sfb_bytes=0, hidden_size=0, i_atom=0, n64_repack=0,
    canonical_presplit=0,
) -> None:
    pass


@torch.library.custom_op(
    "flare::tiered_moe_wait_only",
    mutates_args=("dir_meta", "gather_src_slots", "local_ids_dep"),
)
def _op_wait_only(
    dir_meta: torch.Tensor,
    state_reads: list[torch.Tensor],
    active_count: torch.Tensor,
    wait_reads: list[torch.Tensor],
    gather_src_slots: torch.Tensor,
    local_ids_dep: torch.Tensor,
    pred_order_dep: torch.Tensor,
    layer: int,
    num_experts: int,
    cache_dir: str,
) -> None:
    del local_ids_dep, pred_order_dep
    v_ncmds, r_ncmds, inf_ncmds, rinf_ncmds, _r_fmt, _v_unpk, _comp_expected = _canonical_state_reads(state_reads)
    wait_n_cmds = wait_reads[3] if len(wait_reads) >= 4 else None
    _kernel_mod(cache_dir).tiered_moe_wait_only(
        state_reads[0], state_reads[1], dir_meta,
        state_reads[2], state_reads[3], state_reads[4], state_reads[5],
        state_reads[8], state_reads[9],
        state_reads[12], state_reads[15], state_reads[17], state_reads[19],
        active_count, wait_reads[0], wait_reads[1], wait_reads[2],
        layer, num_experts,
        v_ncmds, r_ncmds, inf_ncmds, rinf_ncmds, wait_n_cmds,
        gather_src_slots,
    )


@_op_wait_only.register_fake
def _fake_wait_only(
    dir_meta, state_reads, active_count, wait_reads, gather_src_slots, local_ids_dep, pred_order_dep,
    layer, num_experts, cache_dir,
) -> None:
    pass


@torch.library.custom_op(
    "flare::tiered_moe_prefill_plan",
    mutates_args=("dir_meta", "slot_map", "active_flag", "cold_count"),
)
def _op_prefill_plan(
    dir_meta: torch.Tensor,
    state_reads: list[torch.Tensor],
    expert_tile_base: torch.Tensor,
    order_dep: torch.Tensor,
    slot_map: torch.Tensor,
    active_flag: torch.Tensor,
    cold_experts: torch.Tensor,
    cold_count: torch.Tensor,
    wave_slots: torch.Tensor,
    wave_comp: torch.Tensor,
    wave_cookies: torch.Tensor,
    wave_rslots: torch.Tensor,
    layer: int,
    num_experts: int,
    wave_cap: int,
    cache_dir: str,
    wave_n_cmds: torch.Tensor | None = None,
    atoms_per_expert: int = 0,
    atom_bytes: int = 0,
    sfb_bytes: int = 0,
) -> None:
    del order_dep
    v_ncmds, r_ncmds, inf_ncmds, rinf_ncmds, r_fmt, v_unpk, comp_expected = _canonical_state_reads(state_reads)
    _kernel_mod(cache_dir).tiered_moe_prefill_plan(
        state_reads[0], state_reads[1], dir_meta,
        state_reads[2], state_reads[3],
        state_reads[4], state_reads[5], state_reads[6], state_reads[7],
        state_reads[8], state_reads[9], state_reads[10],
        state_reads[12], state_reads[13], state_reads[14], state_reads[15], state_reads[16],
        state_reads[17], state_reads[18], state_reads[19], state_reads[20],
        expert_tile_base,
        slot_map, active_flag,
        cold_experts, cold_count,
        wave_slots, wave_comp, wave_cookies, wave_rslots,
        layer, num_experts, wave_cap,
        v_ncmds, r_ncmds, inf_ncmds, rinf_ncmds, r_fmt, v_unpk, wave_n_cmds,
        atoms_per_expert, atom_bytes, sfb_bytes, comp_expected,
    )


@_op_prefill_plan.register_fake
def _fake_prefill_plan(
    dir_meta, state_reads, expert_tile_base, order_dep,
    slot_map, active_flag, cold_experts, cold_count,
    wave_slots, wave_comp, wave_cookies, wave_rslots,
    layer, num_experts, wave_cap, cache_dir,
    wave_n_cmds=None, atoms_per_expert=0, atom_bytes=0, sfb_bytes=0,
) -> None:
    pass


@torch.library.custom_op(
    "flare::tiered_moe_prefill_wave_prepare",
    mutates_args=("dir_meta", "slot_map", "active_flag"),
)
def _op_prefill_wave_prepare(
    dir_meta: torch.Tensor,
    state_reads: list[torch.Tensor],
    order_dep: torch.Tensor,
    slot_map: torch.Tensor,
    active_flag: torch.Tensor,
    cold_experts: torch.Tensor,
    cold_count: torch.Tensor,
    wave_slots: torch.Tensor,
    wave_comp: torch.Tensor,
    wave_cookies: torch.Tensor,
    wave_rslots: torch.Tensor,
    layer: int,
    num_experts: int,
    wave_idx: int,
    wave_cap: int,
    cache_dir: str,
    wave_n_cmds: torch.Tensor | None = None,
    atoms_per_expert: int = 0,
    atom_bytes: int = 0,
    sfb_bytes: int = 0,
) -> None:
    del order_dep
    v_ncmds, r_ncmds, inf_ncmds, _rinf_ncmds, r_fmt, v_unpk, comp_expected = _canonical_state_reads(state_reads)
    _kernel_mod(cache_dir).tiered_moe_prefill_wave_prepare(
        state_reads[0], state_reads[1], dir_meta,
        state_reads[3],
        state_reads[4], state_reads[5],
        state_reads[12], state_reads[13], state_reads[14], state_reads[15], state_reads[16],
        state_reads[18], state_reads[19], state_reads[20],
        slot_map, active_flag,
        cold_experts, cold_count,
        wave_slots, wave_comp, wave_cookies, wave_rslots,
        layer, num_experts, wave_idx, wave_cap,
        v_ncmds, r_ncmds, inf_ncmds, r_fmt, v_unpk, wave_n_cmds,
        atoms_per_expert, atom_bytes, sfb_bytes, comp_expected,
    )


@_op_prefill_wave_prepare.register_fake
def _fake_prefill_wave_prepare(
    dir_meta, state_reads, order_dep,
    slot_map, active_flag, cold_experts, cold_count,
    wave_slots, wave_comp, wave_cookies, wave_rslots,
    layer, num_experts, wave_idx, wave_cap, cache_dir,
    wave_n_cmds=None, atoms_per_expert=0, atom_bytes=0, sfb_bytes=0,
) -> None:
    pass


@torch.library.custom_op(
    "flare::tiered_moe_prefill_prefetch_tile",
    mutates_args=("dir_meta", "local_ids_dep"),
)
def _op_prefill_prefetch_tile(
    dir_meta: torch.Tensor,
    state_reads: list[torch.Tensor],
    staging_dep: torch.Tensor,
    local_ids_dep: torch.Tensor,
    route_ids: torch.Tensor,
    num_valid_tokens: torch.Tensor | None,
    layer: int,
    num_experts: int,
    next_tile_start: int,
    next_tile_end: int,
    cache_dir: str,
    atoms_per_expert: int = 0,
    atom_bytes: int = 0,
    sfb_bytes: int = 0,
) -> None:
    del staging_dep, local_ids_dep
    v_ncmds, r_ncmds, inf_ncmds, rinf_ncmds, r_fmt, v_unpk, comp_expected = _canonical_state_reads(state_reads)
    _kernel_mod(cache_dir).tiered_moe_prefill_prefetch_tile(
        state_reads[0], state_reads[1], dir_meta,
        state_reads[2], state_reads[3],
        state_reads[4], state_reads[5], state_reads[6], state_reads[7],
        state_reads[8], state_reads[9], state_reads[10],
        state_reads[12], state_reads[13], state_reads[14], state_reads[15], state_reads[16],
        state_reads[17], state_reads[18], state_reads[19], state_reads[20],
        route_ids, num_valid_tokens,
        layer, num_experts, next_tile_start, next_tile_end,
        v_ncmds, r_ncmds, inf_ncmds, rinf_ncmds, r_fmt, v_unpk,
        atoms_per_expert, atom_bytes, sfb_bytes, comp_expected,
    )


@_op_prefill_prefetch_tile.register_fake
def _fake_prefill_prefetch_tile(
    dir_meta, state_reads, staging_dep, local_ids_dep, route_ids, num_valid_tokens,
    layer, num_experts, next_tile_start, next_tile_end, cache_dir,
    atoms_per_expert=0, atom_bytes=0, sfb_bytes=0,
) -> None:
    pass


@torch.library.custom_op(
    "flare::tiered_moe_embed_prefetch",
    mutates_args=("dir_meta", "pred_tok"),
)
def _op_embed_prefetch(
    dir_meta: torch.Tensor,
    state_reads: list[torch.Tensor],
    pred_tok: torch.Tensor,
    pred_reads: list[torch.Tensor],
    embedding: torch.Tensor,
    num_valid_tokens: torch.Tensor | None,
    fc1_w: torch.Tensor,
    fc1_b: torch.Tensor,
    fc2_w: torch.Tensor,
    fc2_b: torch.Tensor,
    w_router_tgt: torch.Tensor,
    bias_tgt: torch.Tensor | None,
    target_layer: int,
    m_dma: int,
    m_nvme: int,
    spec_width: int,
    is_sigmoid: int,
    max_bg_inflight: int,
    gamma_e: float,
    cal_alpha: float,
    cal_beta: float,
    use_calibrated: int,
    top_k_margin: int,
    cache_dir: str,
    atoms_per_expert: int = 0,
    atom_bytes: int = 0,
    sfb_bytes: int = 0,
    draft_ctx: torch.Tensor | None = None,
    fc1_ctx_w: torch.Tensor | None = None,
    gamma_ctx: float = 0.0,
    vram_slot_byte_off: torch.Tensor | None = None,
    ram_slot_byte_off: torch.Tensor | None = None,
    expert_rate_all: torch.Tensor | None = None,
    rate_bytes: torch.Tensor | None = None,
    num_rates: int = 1,
) -> None:
    v_ncmds, r_ncmds, inf_ncmds, rinf_ncmds, r_fmt, v_unpk, comp_expected = _canonical_state_reads(state_reads)
    _kernel_mod(cache_dir).tiered_moe_embed_prefetch(
        state_reads[0], state_reads[1], dir_meta,
        state_reads[2], state_reads[3],
        state_reads[4], state_reads[5], state_reads[6], state_reads[7],
        state_reads[8], state_reads[9], state_reads[10],
        state_reads[11],
        state_reads[12], state_reads[13], state_reads[14], state_reads[15], state_reads[16],
        state_reads[17], state_reads[18], state_reads[19], state_reads[20],
        embedding, num_valid_tokens, pred_tok, pred_reads[0],
        fc1_w, fc1_b, fc2_w, fc2_b,
        w_router_tgt, bias_tgt,
        target_layer, m_dma, m_nvme, spec_width, is_sigmoid, max_bg_inflight,
        gamma_e, cal_alpha, cal_beta, use_calibrated, top_k_margin,
        v_ncmds, r_ncmds, inf_ncmds, rinf_ncmds, r_fmt, v_unpk,
        atoms_per_expert, atom_bytes, sfb_bytes, comp_expected,
        draft_ctx.contiguous() if draft_ctx is not None else None,
        fc1_ctx_w,
        gamma_ctx,
        vram_slot_byte_off, ram_slot_byte_off, expert_rate_all, rate_bytes, num_rates,
        pred_reads[4] if len(pred_reads) >= 5 else None,
    )


@_op_embed_prefetch.register_fake
def _fake_embed_prefetch(
    dir_meta, state_reads, pred_tok, pred_reads, embedding, num_valid_tokens,
    fc1_w, fc1_b, fc2_w, fc2_b, w_router_tgt, bias_tgt,
    target_layer, m_dma, m_nvme, spec_width, is_sigmoid, max_bg_inflight,
    gamma_e, cal_alpha, cal_beta, use_calibrated, top_k_margin, cache_dir,
    atoms_per_expert=0, atom_bytes=0, sfb_bytes=0,
    draft_ctx=None, fc1_ctx_w=None, gamma_ctx=0.0,
    vram_slot_byte_off=None, ram_slot_byte_off=None, expert_rate_all=None, rate_bytes=None,
    num_rates=1,
) -> None:
    pass


@torch.library.custom_op(
    "flare::tiered_moe_wait_and_bind_p8",
    mutates_args=("dir_meta", "layer_w13_base_upload", "layer_w2_base", "local_ids_dep"),
)
def _op_wait_and_bind_p8(
    dir_meta: torch.Tensor,
    state_reads: list[torch.Tensor],
    active_count: torch.Tensor,
    active_reads: list[torch.Tensor],
    vram_slot_byte_off: torch.Tensor,
    expert_rate_all: torch.Tensor,
    rate_bytes: torch.Tensor,
    layer_w13_base_upload: torch.Tensor,
    layer_w2_base: torch.Tensor,
    local_ids_dep: torch.Tensor,
    pred_order_dep: torch.Tensor,
    layer: int,
    num_experts: int,
    cache_dir: str,
    device_pool: torch.Tensor | None = None,
    unpack_scratch: torch.Tensor | None = None,
    ram_slot_byte_off: torch.Tensor | None = None,
    atoms_per_expert: int = 0,
    hidden_size: int = 0,
    enable_ram_writeback: int = 1,
) -> None:
    del local_ids_dep, pred_order_dep
    v_ncmds, r_ncmds, inf_ncmds, rinf_ncmds, r_fmt, v_unpk, comp_expected = _canonical_state_reads(state_reads)
    _kernel_mod(cache_dir).tiered_moe_wait_and_bind_p8(
        state_reads[0], state_reads[1], dir_meta,
        state_reads[2], state_reads[3], state_reads[4], state_reads[5],
        state_reads[8], state_reads[9],
        state_reads[12], state_reads[15], state_reads[17], state_reads[19],
        active_count, active_reads[0], active_reads[1], active_reads[2], active_reads[3],
        vram_slot_byte_off, expert_rate_all, rate_bytes,
        layer_w13_base_upload, layer_w2_base,
        layer, num_experts,
        v_ncmds, r_ncmds, inf_ncmds, rinf_ncmds, r_fmt, v_unpk, _wait_n_cmds_read(active_reads),
        device_pool, unpack_scratch,
        state_reads[16], ram_slot_byte_off, state_reads[20],
        atoms_per_expert, hidden_size, enable_ram_writeback,
        comp_expected,
    )


@_op_wait_and_bind_p8.register_fake
def _fake_wait_and_bind_p8(
    dir_meta, state_reads, active_count, active_reads, vram_slot_byte_off, expert_rate_all, rate_bytes,
    layer_w13_base_upload, layer_w2_base, local_ids_dep, pred_order_dep,
    layer, num_experts, cache_dir,
    device_pool=None, unpack_scratch=None, ram_slot_byte_off=None,
    atoms_per_expert=0, hidden_size=0, enable_ram_writeback=1,
) -> None:
    pass


@torch.library.custom_op(
    "flare::tiered_moe_trellis_tiled_plan",
    mutates_args=(
        "dir_meta",
        "out_pass0_ids",
        "out_pass0_weights",
        "cold_count",
        "layer_w13_base_upload",
        "layer_w2_base",
    ),
)
def _op_trellis_tiled_plan(
    dir_meta: torch.Tensor,
    state_reads: list[torch.Tensor],
    route_ids: torch.Tensor,
    route_weights: torch.Tensor,
    num_valid_tokens: torch.Tensor | None,
    out_pass0_ids: torch.Tensor,
    out_pass0_weights: torch.Tensor,
    cold_experts: torch.Tensor,
    cold_count: torch.Tensor,
    wave_slots: torch.Tensor,
    wave_comp: torch.Tensor,
    wave_cookies: torch.Tensor,
    wave_rslots: torch.Tensor,
    vram_slot_byte_off: torch.Tensor,
    ram_slot_byte_off: torch.Tensor,
    expert_rate_all: torch.Tensor,
    rate_bytes: torch.Tensor,
    layer_w13_base_upload: torch.Tensor,
    layer_w2_base: torch.Tensor,
    layer: int,
    num_experts: int,
    wave_cap: int,
    cache_dir: str,
    wave_n_cmds: torch.Tensor | None = None,
    atoms_per_expert: int = 0,
) -> None:
    v_ncmds, r_ncmds, inf_ncmds, rinf_ncmds, r_fmt, v_unpk, comp_expected = _canonical_state_reads(state_reads)
    _kernel_mod(cache_dir).tiered_moe_trellis_tiled_plan(
        state_reads[0], state_reads[1], dir_meta,
        state_reads[2], state_reads[3],
        state_reads[4], state_reads[5], state_reads[6], state_reads[7],
        state_reads[8], state_reads[9], state_reads[10],
        state_reads[11],
        state_reads[12], state_reads[13], state_reads[14], state_reads[15], state_reads[16],
        state_reads[17], state_reads[18], state_reads[19], state_reads[20],
        route_ids, route_weights, num_valid_tokens,
        out_pass0_ids, out_pass0_weights,
        cold_experts, cold_count,
        wave_slots, wave_comp, wave_cookies, wave_rslots,
        vram_slot_byte_off, ram_slot_byte_off,
        expert_rate_all, rate_bytes,
        layer_w13_base_upload, layer_w2_base,
        layer, num_experts, wave_cap,
        v_ncmds, r_ncmds, inf_ncmds, rinf_ncmds, r_fmt, v_unpk, wave_n_cmds,
        atoms_per_expert,
        comp_expected,
    )


@_op_trellis_tiled_plan.register_fake
def _fake_trellis_tiled_plan(
    dir_meta, state_reads, route_ids, route_weights, num_valid_tokens,
    out_pass0_ids, out_pass0_weights, cold_experts, cold_count,
    wave_slots, wave_comp, wave_cookies, wave_rslots,
    vram_slot_byte_off, ram_slot_byte_off, expert_rate_all, rate_bytes,
    layer_w13_base_upload, layer_w2_base,
    layer, num_experts, wave_cap, cache_dir,
    wave_n_cmds=None, atoms_per_expert=0,
) -> None:
    pass


@torch.library.custom_op(
    "flare::tiered_moe_trellis_tiled_wave_prepare",
    mutates_args=(
        "dir_meta",
        "out_wave_ids",
        "out_wave_weights",
        "active_flag",
        "active_count",
        "layer_w13_base_upload",
        "layer_w2_base",
    ),
)
def _op_trellis_tiled_wave_prepare(
    dir_meta: torch.Tensor,
    state_reads: list[torch.Tensor],
    order_dep: torch.Tensor,
    route_ids: torch.Tensor,
    route_weights: torch.Tensor,
    num_valid_tokens: torch.Tensor | None,
    out_wave_ids: torch.Tensor,
    out_wave_weights: torch.Tensor,
    active_flag: torch.Tensor,
    active_count: torch.Tensor,
    active_reads: list[torch.Tensor],
    cold_experts: torch.Tensor,
    cold_count: torch.Tensor,
    wave_slots: torch.Tensor,
    wave_comp: torch.Tensor,
    wave_cookies: torch.Tensor,
    wave_rslots: torch.Tensor,
    vram_slot_byte_off: torch.Tensor,
    ram_slot_byte_off: torch.Tensor,
    expert_rate_all: torch.Tensor,
    rate_bytes: torch.Tensor,
    layer_w13_base_upload: torch.Tensor,
    layer_w2_base: torch.Tensor,
    layer: int,
    num_experts: int,
    wave_idx: int,
    wave_cap: int,
    cache_dir: str,
    wave_n_cmds: torch.Tensor | None = None,
    device_pool: torch.Tensor | None = None,
    unpack_scratch: torch.Tensor | None = None,
    atoms_per_expert: int = 0,
    hidden_size: int = 0,
    enable_ram_writeback: int = 1,
) -> None:
    del order_dep
    v_ncmds, r_ncmds, inf_ncmds, _rinf_ncmds, r_fmt, v_unpk, comp_expected = _canonical_state_reads(state_reads)
    _kernel_mod(cache_dir).tiered_moe_trellis_tiled_wave_prepare(
        state_reads[0], state_reads[1], dir_meta,
        state_reads[2], state_reads[3],
        state_reads[4], state_reads[5],
        state_reads[12], state_reads[13], state_reads[14], state_reads[15], state_reads[16],
        state_reads[17], state_reads[18], state_reads[19], state_reads[20],
        route_ids, route_weights, num_valid_tokens,
        out_wave_ids, out_wave_weights,
        active_flag,
        active_count, active_reads[0], active_reads[1],
        cold_experts, cold_count,
        wave_slots, wave_comp, wave_cookies, wave_rslots,
        vram_slot_byte_off, ram_slot_byte_off,
        expert_rate_all, rate_bytes,
        layer_w13_base_upload, layer_w2_base,
        layer, num_experts, wave_idx, wave_cap,
        v_ncmds, r_ncmds, inf_ncmds, r_fmt, v_unpk, wave_n_cmds,
        device_pool, unpack_scratch,
        atoms_per_expert, hidden_size, enable_ram_writeback,
        comp_expected,
    )


@_op_trellis_tiled_wave_prepare.register_fake
def _fake_trellis_tiled_wave_prepare(
    dir_meta, state_reads, order_dep, route_ids, route_weights, num_valid_tokens,
    out_wave_ids, out_wave_weights, active_flag, active_count, active_reads,
    cold_experts, cold_count, wave_slots, wave_comp, wave_cookies, wave_rslots,
    vram_slot_byte_off, ram_slot_byte_off, expert_rate_all, rate_bytes,
    layer_w13_base_upload, layer_w2_base,
    layer, num_experts, wave_idx, wave_cap, cache_dir,
    wave_n_cmds=None, device_pool=None, unpack_scratch=None,
    atoms_per_expert=0, hidden_size=0, enable_ram_writeback=1,
) -> None:
    pass


@torch.library.custom_op(
    "flare::tiered_moe_add_bf16_if_active",
    mutates_args=("dst",),
)
def _op_add_bf16_if_active(
    dst: torch.Tensor,
    src: torch.Tensor,
    active_flag: torch.Tensor,
    cache_dir: str,
) -> None:
    _kernel_mod(cache_dir).tiered_moe_add_bf16_if_active(dst, src, active_flag)


@_op_add_bf16_if_active.register_fake
def _fake_add_bf16_if_active(dst, src, active_flag, cache_dir) -> None:
    pass


@torch.library.custom_op(
    "flare::tiered_moe_bind_bvt33_hits",
    mutates_args=("w1_offsets_0", "w2_offsets_0", "w1_offsets_1", "w2_offsets_1", "local_ids_dep"),
)
def _op_bind_bvt33_hits(
    dir_meta: torch.Tensor,
    active_count: torch.Tensor,
    active_reads: list[torch.Tensor],
    vram_slot_byte_off: torch.Tensor,
    expert_rate_all: torch.Tensor,
    rate_w1_bytes: torch.Tensor,
    rate_atom_bytes: torch.Tensor,
    w1_offsets_0: torch.Tensor,
    w2_offsets_0: torch.Tensor,
    local_ids_dep: torch.Tensor,
    layer: int,
    num_experts: int,
    cache_dir: str,
    w1_offsets_1: torch.Tensor | None = None,
    w2_offsets_1: torch.Tensor | None = None,
) -> None:
    del local_ids_dep
    _kernel_mod(cache_dir).tiered_moe_bind_bvt33_hits(
        dir_meta,
        active_count,
        active_reads[0],
        active_reads[1],
        active_reads[2],
        vram_slot_byte_off,
        expert_rate_all,
        rate_w1_bytes,
        rate_atom_bytes,
        w1_offsets_0,
        w2_offsets_0,
        layer,
        num_experts,
        w1_offsets_1,
        w2_offsets_1,
    )


@_op_bind_bvt33_hits.register_fake
def _fake_bind_bvt33_hits(
    dir_meta,
    active_count,
    active_reads,
    vram_slot_byte_off,
    expert_rate_all,
    rate_w1_bytes,
    rate_atom_bytes,
    w1_offsets_0,
    w2_offsets_0,
    local_ids_dep,
    layer,
    num_experts,
    cache_dir,
    w1_offsets_1=None,
    w2_offsets_1=None,
) -> None:
    pass


@torch.library.custom_op(
    "flare::tiered_moe_wait_and_bind_bvt33",
    mutates_args=(
        "dir_meta",
        "w1_offsets_0",
        "w2_offsets_0",
        "w1_offsets_1",
        "w2_offsets_1",
        "local_ids_dep",
    ),
)
def _op_wait_and_bind_bvt33(
    dir_meta: torch.Tensor,
    state_reads: list[torch.Tensor],
    active_count: torch.Tensor,
    active_reads: list[torch.Tensor],
    vram_slot_byte_off: torch.Tensor,
    expert_rate_all: torch.Tensor,
    rate_w1_bytes: torch.Tensor,
    rate_atom_bytes: torch.Tensor,
    w1_offsets_0: torch.Tensor,
    w2_offsets_0: torch.Tensor,
    local_ids_dep: torch.Tensor,
    pred_order_dep: torch.Tensor,
    layer: int,
    num_experts: int,
    cache_dir: str,
    w1_offsets_1: torch.Tensor | None = None,
    w2_offsets_1: torch.Tensor | None = None,
    misses_only: int = 0,
) -> None:
    del local_ids_dep, pred_order_dep
    v_ncmds, r_ncmds, inf_ncmds, rinf_ncmds, _r_fmt, _v_unpk, _comp_expected = _canonical_state_reads(state_reads)
    _kernel_mod(cache_dir).tiered_moe_wait_and_bind_bvt33(
        state_reads[0], state_reads[1], dir_meta,
        state_reads[2], state_reads[3], state_reads[4], state_reads[5],
        state_reads[8], state_reads[9],
        state_reads[12], state_reads[15], state_reads[17], state_reads[19],
        active_count, active_reads[0], active_reads[1], active_reads[2], active_reads[3],
        vram_slot_byte_off, expert_rate_all, rate_w1_bytes, rate_atom_bytes,
        w1_offsets_0, w2_offsets_0,
        layer, num_experts,
        w1_offsets_1, w2_offsets_1,
        v_ncmds, r_ncmds, inf_ncmds, rinf_ncmds, _wait_n_cmds_read(active_reads),
        misses_only,
    )


@_op_wait_and_bind_bvt33.register_fake
def _fake_wait_and_bind_bvt33(
    dir_meta,
    state_reads,
    active_count,
    active_reads,
    vram_slot_byte_off,
    expert_rate_all,
    rate_w1_bytes,
    rate_atom_bytes,
    w1_offsets_0,
    w2_offsets_0,
    local_ids_dep,
    pred_order_dep,
    layer,
    num_experts,
    cache_dir,
    w1_offsets_1=None,
    w2_offsets_1=None,
    misses_only=0,
) -> None:
    pass


@torch.library.custom_op(
    "flare::tiered_moe_bvt33_tiled_plan",
    mutates_args=(
        "dir_meta",
        "out_pass0_ids",
        "out_pass0_weights",
        "cold_count",
        "w1_offsets_0",
        "w2_offsets_0",
        "w1_offsets_1",
        "w2_offsets_1",
    ),
)
def _op_bvt33_tiled_plan(
    dir_meta: torch.Tensor,
    state_reads: list[torch.Tensor],
    route_ids: torch.Tensor,
    route_weights: torch.Tensor,
    num_valid_tokens: torch.Tensor | None,
    out_pass0_ids: torch.Tensor,
    out_pass0_weights: torch.Tensor,
    cold_experts: torch.Tensor,
    cold_count: torch.Tensor,
    wave_slots: torch.Tensor,
    wave_comp: torch.Tensor,
    wave_cookies: torch.Tensor,
    wave_rslots: torch.Tensor,
    vram_slot_byte_off: torch.Tensor,
    ram_slot_byte_off: torch.Tensor,
    expert_rate_all: torch.Tensor,
    rate_bytes: torch.Tensor,
    rate_w1_bytes: torch.Tensor,
    rate_atom_bytes: torch.Tensor,
    w1_offsets_0: torch.Tensor,
    w2_offsets_0: torch.Tensor,
    layer: int,
    num_experts: int,
    wave_cap: int,
    cache_dir: str,
    w1_offsets_1: torch.Tensor | None = None,
    w2_offsets_1: torch.Tensor | None = None,
    wave_n_cmds: torch.Tensor | None = None,
    atoms_per_expert: int = 0,
) -> None:
    v_ncmds, r_ncmds, inf_ncmds, rinf_ncmds, _r_fmt, _v_unpk, comp_expected = _canonical_state_reads(state_reads)
    _kernel_mod(cache_dir).tiered_moe_bvt33_tiled_plan(
        state_reads[0], state_reads[1], dir_meta,
        state_reads[2], state_reads[3],
        state_reads[4], state_reads[5], state_reads[6], state_reads[7],
        state_reads[8], state_reads[9], state_reads[10],
        state_reads[11],
        state_reads[12], state_reads[13], state_reads[14], state_reads[15], state_reads[16],
        state_reads[17], state_reads[18], state_reads[19], state_reads[20],
        route_ids, route_weights, num_valid_tokens,
        out_pass0_ids, out_pass0_weights,
        cold_experts, cold_count,
        wave_slots, wave_comp, wave_cookies, wave_rslots,
        vram_slot_byte_off, ram_slot_byte_off, expert_rate_all, rate_bytes,
        rate_w1_bytes, rate_atom_bytes,
        w1_offsets_0, w2_offsets_0,
        layer, num_experts, wave_cap,
        w1_offsets_1, w2_offsets_1,
        v_ncmds, r_ncmds, inf_ncmds, rinf_ncmds, wave_n_cmds,
        atoms_per_expert, comp_expected,
    )


@_op_bvt33_tiled_plan.register_fake
def _fake_bvt33_tiled_plan(
    dir_meta, state_reads, route_ids, route_weights, num_valid_tokens,
    out_pass0_ids, out_pass0_weights,
    cold_experts, cold_count, wave_slots, wave_comp, wave_cookies, wave_rslots,
    vram_slot_byte_off, ram_slot_byte_off, expert_rate_all, rate_bytes,
    rate_w1_bytes, rate_atom_bytes, w1_offsets_0, w2_offsets_0,
    layer, num_experts, wave_cap, cache_dir,
    w1_offsets_1=None, w2_offsets_1=None, wave_n_cmds=None, atoms_per_expert=0,
) -> None:
    pass


@torch.library.custom_op(
    "flare::tiered_moe_bvt33_tiled_wave_prepare",
    mutates_args=(
        "dir_meta",
        "out_wave_ids",
        "out_wave_weights",
        "active_flag",
        "active_count",
        "w1_offsets_0",
        "w2_offsets_0",
        "w1_offsets_1",
        "w2_offsets_1",
    ),
)
def _op_bvt33_tiled_wave_prepare(
    dir_meta: torch.Tensor,
    state_reads: list[torch.Tensor],
    order_dep: torch.Tensor,
    route_ids: torch.Tensor,
    route_weights: torch.Tensor,
    num_valid_tokens: torch.Tensor | None,
    out_wave_ids: torch.Tensor,
    out_wave_weights: torch.Tensor,
    active_flag: torch.Tensor,
    active_count: torch.Tensor,
    active_reads: list[torch.Tensor],
    cold_experts: torch.Tensor,
    cold_count: torch.Tensor,
    wave_slots: torch.Tensor,
    wave_comp: torch.Tensor,
    wave_cookies: torch.Tensor,
    wave_rslots: torch.Tensor,
    vram_slot_byte_off: torch.Tensor,
    ram_slot_byte_off: torch.Tensor,
    expert_rate_all: torch.Tensor,
    rate_bytes: torch.Tensor,
    rate_w1_bytes: torch.Tensor,
    rate_atom_bytes: torch.Tensor,
    w1_offsets_0: torch.Tensor,
    w2_offsets_0: torch.Tensor,
    layer: int,
    num_experts: int,
    wave_idx: int,
    wave_cap: int,
    cache_dir: str,
    w1_offsets_1: torch.Tensor | None = None,
    w2_offsets_1: torch.Tensor | None = None,
    wave_n_cmds: torch.Tensor | None = None,
    atoms_per_expert: int = 0,
) -> None:
    del order_dep
    v_ncmds, r_ncmds, inf_ncmds, _rinf_ncmds, _r_fmt, _v_unpk, comp_expected = _canonical_state_reads(state_reads)
    _kernel_mod(cache_dir).tiered_moe_bvt33_tiled_wave_prepare(
        state_reads[0], state_reads[1], dir_meta,
        state_reads[2], state_reads[3],
        state_reads[4], state_reads[5],
        state_reads[12], state_reads[13], state_reads[14], state_reads[15], state_reads[16],
        state_reads[17], state_reads[18], state_reads[19], state_reads[20],
        route_ids, route_weights, num_valid_tokens,
        out_wave_ids, out_wave_weights,
        active_flag, active_count, active_reads[0], active_reads[1],
        cold_experts, cold_count,
        wave_slots, wave_comp, wave_cookies, wave_rslots,
        vram_slot_byte_off, ram_slot_byte_off, expert_rate_all, rate_bytes,
        rate_w1_bytes, rate_atom_bytes,
        w1_offsets_0, w2_offsets_0,
        layer, num_experts, wave_idx, wave_cap,
        w1_offsets_1, w2_offsets_1,
        v_ncmds, r_ncmds, inf_ncmds, wave_n_cmds,
        atoms_per_expert, comp_expected,
    )


@_op_bvt33_tiled_wave_prepare.register_fake
def _fake_bvt33_tiled_wave_prepare(
    dir_meta, state_reads, order_dep, route_ids, route_weights, num_valid_tokens,
    out_wave_ids, out_wave_weights, active_flag, active_count, active_reads,
    cold_experts, cold_count, wave_slots, wave_comp, wave_cookies, wave_rslots,
    vram_slot_byte_off, ram_slot_byte_off, expert_rate_all, rate_bytes,
    rate_w1_bytes, rate_atom_bytes, w1_offsets_0, w2_offsets_0,
    layer, num_experts, wave_idx, wave_cap, cache_dir,
    w1_offsets_1=None, w2_offsets_1=None, wave_n_cmds=None, atoms_per_expert=0,
) -> None:
    pass


def _validate_csf_destination(csf_destination: int) -> int:
    if csf_destination not in (0, 1):
        raise ValueError(f"unsupported resident CSF destination {csf_destination!r}; expected 0 or 1")
    return int(csf_destination)


def _nvfp4_csf_plane(
    data: torch.Tensor,
    *,
    rows: int,
    columns: int,
    num_experts: int,
    csf_destination: int,
    payload_cls: Any,
    plane_cls: Any,
):
    dest = _validate_csf_destination(csf_destination)
    payload = payload_cls(
        data,
        rows=rows,
        columns=columns,
        num_experts=num_experts,
        quantization="nvfp4",
        native_codes=True,
        group_record_bytes=3,
        destination=dest,
        sections=1,
    )
    return plane_cls(payload, layout=1) if dest == 1 else plane_cls(payload)


@torch.library.custom_op(
    "flare::tiered_moe_expand_csf_scales",
    mutates_args=("valid_active_ids", "stg_w1s", "stg_w2s", "exp_w1s", "exp_w2s"),
)
def _op_expand_csf_scales(
    csf_w1s_view: torch.Tensor,
    csf_w2s_view: torch.Tensor,
    active_count: torch.Tensor,
    active_expert_ids: torch.Tensor,
    gather_src_slots: torch.Tensor,
    valid_active_ids: torch.Tensor,
    stg_w1s: torch.Tensor,
    stg_w2s: torch.Tensor,
    exp_w1s: torch.Tensor,
    exp_w2s: torch.Tensor,
    num_experts: int,
    hidden_size: int,
    intermediate_size: int,
    w1_rows: int,
    s_active: int,
    cache_dir: str,
    csf_destination: int = 0,
) -> None:
    from b12x._lib.quant.csf_blocks import (
        BlockStorageLayout,
        CsfBlockPayload,
        Nvfp4CompactBlockPlane,
    )
    from b12x._lib.quant.nvfp4_csf import compile_nvfp4_csf_pair, decode_nvfp4_csf_pair

    dest = _validate_csf_destination(csf_destination)

    def _full_plane(view: torch.Tensor, rows: int, cols: int):
        layout = BlockStorageLayout(rows, cols, num_experts, "nvfp4", group_records=True)
        storage = view.untyped_storage()
        avail = storage.nbytes() - view.storage_offset()
        # Expose the full exception tail beyond the uniform prefix view and fail closed above 1 GiB.
        max_len = min(avail, layout.source_records + num_experts * rows * cols * 3)
        if max_len > (1 << 30):
            raise ValueError(f"CSF scale plane byte length {max_len} exceeds 1 GiB limit ({1 << 30})")
        full = torch.empty(0, dtype=torch.uint8, device=view.device).set_(
            storage, view.storage_offset(), (max_len,)
        )
        return _nvfp4_csf_plane(
            full,
            rows=rows,
            columns=cols,
            num_experts=num_experts,
            csf_destination=dest,
            payload_cls=CsfBlockPayload,
            plane_cls=Nvfp4CompactBlockPlane,
        )

    mod = _kernel_mod(cache_dir)
    mod.tiered_moe_mask_csf_active_ids(
        active_count, active_expert_ids, gather_src_slots, valid_active_ids, s_active
    )
    w1_cols = hidden_size // 16
    if csf_destination == 1:
        expected_exp_w1s_numel = num_experts * w1_rows * w1_cols
    else:
        expected_exp_w1s_numel = (
            num_experts * (((w1_rows + 127) // 128) * 128) * (((w1_cols + 3) // 4) * 4)
        )
    if w1_rows not in (intermediate_size, 2 * intermediate_size) or (
        int(exp_w1s.numel()) != expected_exp_w1s_numel
    ):
        layout_desc = "MMA-packed W4A16" if csf_destination == 1 else "padded F8_128x4"
        raise ValueError(
            f"exp_w1s element count {exp_w1s.numel()} does not match {layout_desc} "
            f"NVFP4 scales ({expected_exp_w1s_numel}) for "
            f"(num_experts={num_experts}, w1_rows={w1_rows}, inter={intermediate_size}, hidden={hidden_size})"
        )
    p1 = _full_plane(csf_w1s_view, w1_rows, w1_cols)
    p2 = _full_plane(csf_w2s_view, hidden_size, intermediate_size // 16)
    prog = compile_nvfp4_csf_pair(p1.geometry, p2.geometry, False)
    decode_nvfp4_csf_pair(p1, p2, valid_active_ids[:s_active], exp_w1s, exp_w2s, mode=1, program=prog)
    mod.tiered_moe_gather_csf_scales(
        active_count,
        active_expert_ids,
        gather_src_slots,
        exp_w1s,
        exp_w2s,
        stg_w1s,
        stg_w2s,
        num_experts,
        s_active,
    )


@_op_expand_csf_scales.register_fake
def _fake_expand_csf_scales(
    csf_w1s_view,
    csf_w2s_view,
    active_count,
    active_expert_ids,
    gather_src_slots,
    valid_active_ids,
    stg_w1s,
    stg_w2s,
    exp_w1s,
    exp_w2s,
    num_experts,
    hidden_size,
    intermediate_size,
    w1_rows,
    s_active,
    cache_dir,
    csf_destination=0,
) -> None:
    pass


class _RetainedProgramHandle:
    """Picklable wrapper holding retained compiled programs for staged CSF expansion."""

    def __init__(self, retained: Any) -> None:
        self._retained = retained

    def __getstate__(self) -> dict[str, Any]:
        return {"_retained": None}


_UNGATED_MOE_ACTIVATIONS = frozenset({"relu2", "clamped_relu2"})
_GATED_MOE_ACTIVATIONS = frozenset({"silu", "situ", "geglu", "swigluoai_uninterleave"})


def nvfp4_w1_rows(activation: str, inter: int) -> int | None:
    """Return logical FC1 weight row count for a supported MoE activation, or None when unknown."""
    act = str(activation)
    if act in _UNGATED_MOE_ACTIVATIONS:
        return int(inter)
    if act in _GATED_MOE_ACTIVATIONS:
        return 2 * int(inter)
    return None


def require_nvfp4_w1_rows(activation: str, inter: int) -> int:
    """Return logical FC1 weight row count for a supported MoE activation, raising on unknown values."""
    rows = nvfp4_w1_rows(activation, inter)
    if rows is None:
        raise ValueError(f"unsupported MoE activation for resident CSF scales: {activation!r}")
    return rows


def validate_and_slice_resident_csf(
    w1_csf: torch.Tensor,
    w2_csf: torch.Tensor,
    *,
    hidden: int,
    inter: int,
    num_experts: int,
    device: torch.device,
    activation: str = "silu",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Validate resident CSF scale allocations and return uniform-shape prefix views."""
    from b12x._lib.quant.csf_blocks import BlockStorageLayout
    from b12x.moe._shared.kernels.nvfp4_decode_tc import validate_nvfp4_decode_tc_csf_storage

    w1_rows = require_nvfp4_w1_rows(activation, inter)
    validate_nvfp4_decode_tc_csf_storage(
        w1_csf,
        rows=w1_rows,
        columns=hidden // 16,
        num_experts=num_experts,
        device=device,
        name="w1_csf",
    )
    validate_nvfp4_decode_tc_csf_storage(
        w2_csf,
        rows=hidden,
        columns=inter // 16,
        num_experts=num_experts,
        device=device,
        name="w2_csf",
    )
    csf1_layout = BlockStorageLayout(
        w1_rows, hidden // 16, num_experts, "nvfp4", group_records=True
    )
    csf2_layout = BlockStorageLayout(
        hidden, inter // 16, num_experts, "nvfp4", group_records=True
    )
    return w1_csf[: csf1_layout.source_records], w2_csf[: csf2_layout.source_records]


def precompile_staged_csf_scales(
    w1_csf: torch.Tensor,
    w2_csf: torch.Tensor,
    *,
    hidden: int,
    inter: int,
    num_experts: int,
    activation: str = "silu",
    csf_destination: int = 0,
) -> _RetainedProgramHandle:
    """Precompile and retain the staged CSF pair decompression kernel outside CUDA graph capture."""
    from b12x._lib.compile_plan import retain_compiled_programs
    from b12x._lib.quant.csf_blocks import CsfBlockPayload, Nvfp4CompactBlockPlane
    from b12x._lib.quant.nvfp4_csf import compile_nvfp4_csf_pair

    dest = _validate_csf_destination(csf_destination)
    w1_rows = require_nvfp4_w1_rows(activation, inter)
    p1 = _nvfp4_csf_plane(
        w1_csf,
        rows=w1_rows,
        columns=hidden // 16,
        num_experts=num_experts,
        csf_destination=dest,
        payload_cls=CsfBlockPayload,
        plane_cls=Nvfp4CompactBlockPlane,
    )
    p2 = _nvfp4_csf_plane(
        w2_csf,
        rows=hidden,
        columns=inter // 16,
        num_experts=num_experts,
        csf_destination=dest,
        payload_cls=CsfBlockPayload,
        plane_cls=Nvfp4CompactBlockPlane,
    )
    with retain_compiled_programs() as retained:
        prog = compile_nvfp4_csf_pair(p1.geometry, p2.geometry, False)
        retained.owners[id(prog)] = prog
    return _RetainedProgramHandle(retained)
