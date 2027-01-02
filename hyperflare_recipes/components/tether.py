# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Native Zero-KV Tether block proposals with fused zero-copy QSA KV & GDN state readouts."""

from __future__ import annotations

from dataclasses import dataclass, fields, replace
from types import SimpleNamespace

import torch
import triton
import triton.language as tl

from b12x.gemm.blockscaled import NVFP4LinearWeight
from b12x.preparation import (
    AutotuneEffort,
    CompileJob,
    FrozenMapping,
    Knob,
    ParameterSpace,
    PreparedCall,
    TuningContract,
    attach_programs,
    compile_only_launches,
    launch_triton,
    load_programs,
    program_cache,
    scratch_buffer_spec,
)
from b12x.preparation.types import DeviceIdentity, plan_from_handle, require_prepared
from hyperflare_recipes.components.candidate_selector import PreparedCandidateSelector
from hyperflare_recipes.components.embedding import PreparedShardedEmbedding
from hyperflare_recipes.components.linear import UnquantizedProjection, prepare_projection
from hyperflare_recipes.components.mlp import PreparedMLP
from hyperflare_recipes.components.native_operator import NativeConfig, native_plan
from hyperflare_recipes.components.shortlist_topk import (
    can_shortlist_topk,
    shortlist_topk,
)
from hyperflare_recipes.components.tether_geometry import TetherConfig
from hyperflare_recipes.components.vocabulary import PreparedVocabularyProjection
from ignition.components.state import gather_rows, save_hidden
from ignition.preparation.examples import declaration_tensor
from ignition.preparation.persistent import persistent_copy
from ignition.preparation.scratch import planned_scratch, prime_owners
from ignition.preparation.tuning import benchmark_resource, declare, register_finalizer


def _tether_activation_mode(*weights) -> str:
    # Tether packs BF16 weights without calibration data for quantizing activations.
    if any(isinstance(w, NVFP4LinearWeight) and getattr(w, "activation_global_scale", None) is None for w in weights):
        return "a16"
    return "auto"


def _tether_projection(source, weight, output, *, session, name, workspace):
    return prepare_projection(
        source, weight, output, session=session, name=name, workspace=workspace,
        activation_mode=_tether_activation_mode(weight),
    ).functional(session=session)


def _norm_launch_cfg(dim: int) -> tuple[int, int]:
    block_d = max(64, triton.next_power_of_2(dim))
    if block_d <= 256:
        return block_d, 2
    if block_d <= 1024:
        return block_d, 4
    if block_d <= 2048:
        return block_d, 8
    return block_d, 16


@triton.jit
def _tether_zc_rmsnorm_kernel(
    x_ptr,
    w_ptr,
    y_ptr,
    eps,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK_D)
    m = cols < D
    x = tl.load(x_ptr + row * D + cols, mask=m, other=0.0).to(tl.float32)
    w = tl.load(w_ptr + cols, mask=m, other=0.0).to(tl.float32)
    rrms = tl.rsqrt(tl.sum(x * x, axis=0) / D + eps)
    y = (x * rrms) * (1.0 + w)
    tl.store(y_ptr + row * D + cols, y.to(tl.bfloat16), mask=m)


@triton.jit
def _tether_per_stream_zc_rmsnorm_kernel(
    x_ptr,
    w_ptr,
    y_ptr,
    eps,
    HC: tl.constexpr,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    hc_idx = pid % HC
    cols = tl.arange(0, BLOCK_D)
    m = cols < D
    x = tl.load(x_ptr + pid * D + cols, mask=m, other=0.0).to(tl.float32)
    w = tl.load(w_ptr + hc_idx * D + cols, mask=m, other=0.0).to(tl.float32)
    rrms = tl.rsqrt(tl.sum(x * x, axis=0) / D + eps)
    y = (x * rrms) * (1.0 + w)
    tl.store(y_ptr + pid * D + cols, y.to(tl.bfloat16), mask=m)


@triton.jit
def _tether_slot_encode_norm_kernel(
    hc_4k_ptr,
    b_feat_ptr,
    p_feat_ptr,
    slot_hc_gate_ptr,
    slot_ctx_bias_ptr,
    slot_ctx_scale_ptr,
    slot_bonus_gate_ptr,
    slot_emb_ptr,
    slot_ple_gate_ptr,
    norm0_w_ptr,
    h_out_ptr,
    normed_out_ptr,
    eps,
    K_BLK: tl.constexpr,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
    HAS_PLE: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    b = pid // K_BLK
    s = pid % K_BLK
    cols = tl.arange(0, BLOCK_D)
    m = cols < D

    hc_base = b * (2 * D)
    hc_val = tl.load(hc_4k_ptr + hc_base + cols, mask=m, other=0.0).to(tl.float32)
    hc_ctx = tl.load(hc_4k_ptr + hc_base + D + cols, mask=m, other=0.0).to(tl.float32)
    b_feat = tl.load(b_feat_ptr + b * D + cols, mask=m, other=0.0).to(tl.float32)

    s_off = s * D + cols
    g_hc = tl.load(slot_hc_gate_ptr + s_off, mask=m, other=0.0).to(tl.bfloat16).to(tl.float32)
    b_ctx = tl.load(slot_ctx_bias_ptr + s_off, mask=m, other=0.0).to(tl.bfloat16).to(tl.float32)
    s_ctx = tl.load(slot_ctx_scale_ptr + s_off, mask=m, other=0.0).to(tl.bfloat16).to(tl.float32)
    g_bon = tl.load(slot_bonus_gate_ptr + s_off, mask=m, other=0.0).to(tl.bfloat16).to(tl.float32)
    s_emb = tl.load(slot_emb_ptr + s_off, mask=m, other=0.0).to(tl.bfloat16).to(tl.float32)

    ctx_sum = (hc_ctx + b_ctx).to(tl.bfloat16).to(tl.float32)
    ctx_silu = (ctx_sum * tl.sigmoid(ctx_sum)).to(tl.bfloat16).to(tl.float32)
    t1 = (hc_val * g_hc).to(tl.bfloat16).to(tl.float32)
    t2 = (ctx_silu * s_ctx).to(tl.bfloat16).to(tl.float32)
    acc = (t1 + t2).to(tl.bfloat16).to(tl.float32)
    t3 = (b_feat * g_bon).to(tl.bfloat16).to(tl.float32)
    acc = (acc + t3).to(tl.bfloat16).to(tl.float32)
    h_bf16 = (acc + s_emb).to(tl.bfloat16)

    if HAS_PLE:
        p_feat = tl.load(p_feat_ptr + b * D + cols, mask=m, other=0.0).to(tl.float32)
        g_ple = tl.load(slot_ple_gate_ptr + s_off, mask=m, other=0.0).to(tl.bfloat16).to(tl.float32)
        p_term = (p_feat * g_ple).to(tl.bfloat16).to(tl.float32)
        h_bf16 = (h_bf16.to(tl.float32) + p_term).to(tl.bfloat16)

    tl.store(h_out_ptr + pid * D + cols, h_bf16, mask=m)
    hf = tl.where(m, h_bf16.to(tl.float32), 0.0)
    w0 = tl.load(norm0_w_ptr + cols, mask=m, other=0.0).to(tl.float32)
    rrms = tl.rsqrt(tl.sum(hf * hf, axis=0) / D + eps)
    normed = (hf * rrms) * (1.0 + w0)
    tl.store(normed_out_ptr + pid * D + cols, normed.to(tl.bfloat16), mask=m)


@triton.jit
def _tether_gated_add_zc_rmsnorm_kernel(
    h_ptr,
    delta_ptr,
    tanh_gate_ptr,
    norm_w_ptr,
    h_out_ptr,
    normed_out_ptr,
    eps,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
    HAS_GATE: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK_D)
    m = cols < D
    h_old = tl.load(h_ptr + row * D + cols, mask=m, other=0.0).to(tl.float32)
    delta = tl.load(delta_ptr + row * D + cols, mask=m, other=0.0).to(tl.float32)
    if HAS_GATE:
        gate = tl.load(tanh_gate_ptr + cols, mask=m, other=0.0).to(tl.float32)
        delta = (delta * gate).to(tl.bfloat16).to(tl.float32)
    h_bf16 = (h_old + delta).to(tl.bfloat16)
    tl.store(h_out_ptr + row * D + cols, h_bf16, mask=m)
    hf = tl.where(m, h_bf16.to(tl.float32), 0.0)
    w = tl.load(norm_w_ptr + cols, mask=m, other=0.0).to(tl.float32)
    rrms = tl.rsqrt(tl.sum(hf * hf, axis=0) / D + eps)
    normed = (hf * rrms) * (1.0 + w)
    tl.store(normed_out_ptr + row * D + cols, normed.to(tl.bfloat16), mask=m)


@triton.jit
def _tether_q_norm_partial_rope_kernel(
    q_raw_ptr,
    q_norm_w_ptr,
    inv_freq_ptr,
    before_ptr,
    rotary_off_ptr,
    q_g_out_ptr,
    eps,
    K_BLK: tl.constexpr,
    Q_HEADS: tl.constexpr,
    KV_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    ROT_HALF: tl.constexpr,
    HAS_ROT_OFF: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    qh = tl.program_id(1).to(tl.int64)
    b = row // K_BLK
    s = row % K_BLK

    cols = tl.arange(0, HEAD_DIM)
    q_base = q_raw_ptr + (row * Q_HEADS + qh) * HEAD_DIM
    q_f = tl.load(q_base + cols).to(tl.float32)
    w_f = tl.load(q_norm_w_ptr + cols).to(tl.float32)
    rrms = tl.rsqrt(tl.sum(q_f * q_f, axis=0) / HEAD_DIM + eps)
    qn_bf16 = ((q_f * rrms) * (1.0 + w_f)).to(tl.bfloat16)

    GROUP: tl.constexpr = Q_HEADS // KV_HEADS
    M_Q: tl.constexpr = GROUP * K_BLK
    kv_h = qh // GROUP
    g = qh % GROUP
    dst_base = q_g_out_ptr + ((b * KV_HEADS + kv_h) * M_Q + (g * K_BLK + s)) * HEAD_DIM
    # The rotated prefix and unrotated tail have disjoint writers.
    tl.store(dst_base + cols, qn_bf16, mask=cols >= 2 * ROT_HALF)

    # Training anchors slot zero at the last consumed token. The pending token
    # at "before" supplies an embedding, while slot s uses anchor + s for RoPE.
    anc = tl.maximum(tl.load(before_ptr + b).to(tl.int64) - 1, 0)
    if HAS_ROT_OFF:
        anc = tl.maximum(anc + tl.load(rotary_off_ptr + b).to(tl.int64), 0)
    pos_f = (anc + s).to(tl.float32)

    r_offs = tl.arange(0, ROT_HALF)
    inv_f = tl.load(inv_freq_ptr + r_offs).to(tl.float32)
    ang = pos_f * inv_f
    cos_b = tl.cos(ang).to(tl.bfloat16).to(tl.float32)
    sin_b = tl.sin(ang).to(tl.bfloat16).to(tl.float32)

    # Re-load qn_bf16 slices from q_f/w_f directly via register slice arithmetic on r_offs:
    q0_raw = tl.load(q_base + r_offs).to(tl.float32)
    q1_raw = tl.load(q_base + ROT_HALF + r_offs).to(tl.float32)
    w0 = tl.load(q_norm_w_ptr + r_offs).to(tl.float32)
    w1 = tl.load(q_norm_w_ptr + ROT_HALF + r_offs).to(tl.float32)
    x0 = ((q0_raw * rrms) * (1.0 + w0)).to(tl.bfloat16).to(tl.float32)
    x1 = ((q1_raw * rrms) * (1.0 + w1)).to(tl.bfloat16).to(tl.float32)

    rot0 = ((x0 * cos_b).to(tl.bfloat16).to(tl.float32) - (x1 * sin_b).to(tl.bfloat16).to(tl.float32)).to(tl.bfloat16)
    rot1 = ((x1 * cos_b).to(tl.bfloat16).to(tl.float32) + (x0 * sin_b).to(tl.bfloat16).to(tl.float32)).to(tl.bfloat16)
    tl.store(dst_base + r_offs, rot0)
    tl.store(dst_base + ROT_HALF + r_offs, rot1)


@triton.jit(
    do_not_specialize=["bt_stride_b", "bt_cols", "num_kv_pages"],
    do_not_specialize_on_alignment=["bt_stride_b", "bt_cols", "num_kv_pages"],
)
def _tether_paged_kv_cross_attn_split_kernel(
    q_ptr,
    k_cache_ptr,
    v_cache_ptr,
    bt_ptr,
    before_ptr,
    active_ptr,
    k_scale_ptr,
    v_scale_ptr,
    partial_out_ptr,
    partial_lse_ptr,
    merged_out_ptr,
    k_stride_page,
    k_stride_tok,
    k_stride_h,
    v_stride_page,
    v_stride_tok,
    v_stride_h,
    bt_stride_b,
    bt_cols,
    num_kv_pages,
    QK_SCALE: tl.constexpr,
    K_BLK: tl.constexpr,
    Q_HEADS: tl.constexpr,
    HKV: tl.constexpr,
    M_Q: tl.constexpr,
    M_PAD: tl.constexpr,
    D_HALF: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    WIN: tl.constexpr,
    SINK: tl.constexpr,
    BLOCK_N: tl.constexpr,
    SPLITS: tl.constexpr,
):
    b = tl.program_id(0).to(tl.int64)
    kv_h = tl.program_id(1).to(tl.int64)
    sp = tl.program_id(2).to(tl.int64)

    D_FULL: tl.constexpr = 2 * D_HALF
    GROUP: tl.constexpr = Q_HEADS // HKV
    m_offs = tl.arange(0, M_PAD)
    m_mask = m_offs < M_Q
    d_lo = tl.arange(0, D_HALF)
    d_hi = D_HALF + tl.arange(0, D_HALF)

    is_active = tl.load(active_ptr + b) != 0
    anc = tl.maximum(tl.load(before_ptr + b).to(tl.int64) - 1, 0)
    actual_len = tl.where(is_active, tl.minimum(tl.cast(WIN, tl.int64), anc + 1), 0)

    SPAN: tl.constexpr = WIN // SPLITS
    sp_start = sp * SPAN
    sp_end = tl.minimum(actual_len, sp_start + SPAN)

    q_base = q_ptr + (b * HKV + kv_h) * (M_Q * D_FULL)
    q_lo = tl.load(q_base + m_offs[:, None] * D_FULL + d_lo[None, :], mask=m_mask[:, None], other=0.0).to(tl.bfloat16)
    q_hi = tl.load(q_base + m_offs[:, None] * D_FULL + d_hi[None, :], mask=m_mask[:, None], other=0.0).to(tl.bfloat16)

    m_i = tl.full([M_PAD], float("-inf"), dtype=tl.float32)
    l_i = tl.zeros([M_PAD], dtype=tl.float32)
    acc_lo = tl.zeros([M_PAD, D_HALF], dtype=tl.float32)
    acc_hi = tl.zeros([M_PAD, D_HALF], dtype=tl.float32)

    k_scale = tl.load(k_scale_ptr).to(tl.float32)
    v_scale = tl.load(v_scale_ptr).to(tl.float32)
    eff_qk_scale = QK_SCALE * k_scale

    for start_n in range(sp_start, sp_end, BLOCK_N):
        offs_n = (start_n + tl.arange(0, BLOCK_N)).to(tl.int64)
        in_win = offs_n < sp_end
        if SINK > 0:
            seq_pos = tl.where(
                (anc >= WIN) & (offs_n >= SINK),
                anc - (WIN - 1) + offs_n,
                offs_n,
            )
        else:
            seq_pos = tl.where(
                anc >= WIN,
                anc - (WIN - 1) + offs_n,
                offs_n,
            )
        safe_pos = tl.maximum(seq_pos, 0)
        blk_num = tl.minimum(safe_pos // PAGE_SIZE, bt_cols - 1)
        blk_off = safe_pos % PAGE_SIZE

        phys_blk = tl.load(
            bt_ptr + b * bt_stride_b + blk_num,
            mask=in_win,
            other=-1,
        ).to(tl.int64)
        # In Flare/Helios, page 0 is a valid physical KV page and -1 is the invalid sentinel.
        load_kv = in_win & (phys_blk >= 0) & (phys_blk < num_kv_pages)
        valid_kv = load_kv
        phys_safe = tl.where(load_kv, phys_blk, 0)

        k_ptrs = (
            k_cache_ptr
            + phys_safe[:, None] * k_stride_page
            + blk_off[:, None] * k_stride_tok
            + kv_h * k_stride_h
        )
        k_lo = tl.load(k_ptrs + d_lo[None, :], mask=load_kv[:, None], other=0.0, eviction_policy="evict_first").to(tl.bfloat16)
        k_hi = tl.load(k_ptrs + d_hi[None, :], mask=load_kv[:, None], other=0.0, eviction_policy="evict_first").to(tl.bfloat16)

        qk = (tl.dot(q_lo, tl.trans(k_lo)) + tl.dot(q_hi, tl.trans(k_hi))) * eff_qk_scale
        qk = tl.where(valid_kv[None, :], qk.to(tl.bfloat16).to(tl.float32), float("-inf"))

        m_ij = tl.max(qk, axis=1)
        m_new = tl.maximum(m_i, m_ij)
        alpha = tl.where(m_new == float("-inf"), 0.0, tl.exp(m_i - m_new))
        p = tl.where(valid_kv[None, :] & (m_new[:, None] > float("-inf")), tl.exp(qk - m_new[:, None]), 0.0)
        l_i = l_i * alpha + tl.sum(p, axis=1)

        v_ptrs = (
            v_cache_ptr
            + phys_safe[:, None] * v_stride_page
            + blk_off[:, None] * v_stride_tok
            + kv_h * v_stride_h
        )
        v_lo = tl.load(v_ptrs + d_lo[None, :], mask=load_kv[:, None], other=0.0, eviction_policy="evict_first").to(tl.bfloat16)
        v_hi = tl.load(v_ptrs + d_hi[None, :], mask=load_kv[:, None], other=0.0, eviction_policy="evict_first").to(tl.bfloat16)
        p_bf16 = p.to(tl.bfloat16)
        acc_lo = acc_lo * alpha[:, None] + tl.dot(p_bf16, v_lo)
        acc_hi = acc_hi * alpha[:, None] + tl.dot(p_bf16, v_hi)
        m_i = m_new

    if SPLITS == 1:
        inv_l = tl.where(is_active & (l_i > 0.0), (1.0 / tl.maximum(l_i, 1e-12)) * v_scale, 0.0)
        out_lo = (acc_lo * inv_l[:, None]).to(tl.bfloat16)
        out_hi = (acc_hi * inv_l[:, None]).to(tl.bfloat16)
        # Fused transpose directly into [B * K_BLK, Q_HEADS * D_FULL]:
        # m_offs encodes (g * K_BLK + s) -> target row is (b * K_BLK + s), head is (kv_h * GROUP + g).
        g_idx = m_offs // K_BLK
        s_idx = m_offs % K_BLK
        qh_idx = kv_h * GROUP + g_idx
        dst_ptrs = merged_out_ptr + ((b * K_BLK + s_idx) * Q_HEADS + qh_idx)[:, None] * D_FULL
        tl.store(dst_ptrs + d_lo[None, :], out_lo, mask=m_mask[:, None])
        tl.store(dst_ptrs + d_hi[None, :], out_hi, mask=m_mask[:, None])
    else:
        has_rows = l_i > 0.0
        inv_l = tl.where(has_rows, (1.0 / tl.maximum(l_i, 1e-12)) * v_scale, 0.0)
        lse = tl.where(has_rows, m_i + tl.log(tl.maximum(l_i, 1e-12)), float("-inf"))
        p_base = partial_out_ptr + ((b * HKV + kv_h) * SPLITS + sp) * (M_Q * D_FULL)
        l_base = partial_lse_ptr + ((b * HKV + kv_h) * SPLITS + sp) * M_Q
        tl.store(p_base + m_offs[:, None] * D_FULL + d_lo[None, :], acc_lo * inv_l[:, None], mask=m_mask[:, None])
        tl.store(p_base + m_offs[:, None] * D_FULL + d_hi[None, :], acc_hi * inv_l[:, None], mask=m_mask[:, None])
        tl.store(l_base + m_offs, lse, mask=m_mask)


@triton.jit
def _tether_paged_kv_merge_kernel(
    partial_out_ptr,
    partial_lse_ptr,
    active_ptr,
    merged_out_ptr,
    K_BLK: tl.constexpr,
    Q_HEADS: tl.constexpr,
    HKV: tl.constexpr,
    M_Q: tl.constexpr,
    D_FULL: tl.constexpr,
    SPLITS: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    kv_h = tl.program_id(1).to(tl.int64)
    b = pid // M_Q
    m = pid % M_Q

    GROUP: tl.constexpr = Q_HEADS // HKV
    g = m // K_BLK
    s = m % K_BLK
    qh = kv_h * GROUP + g
    d_offs = tl.arange(0, D_FULL)
    dst = merged_out_ptr + ((b * K_BLK + s) * Q_HEADS + qh) * D_FULL + d_offs

    is_active = tl.load(active_ptr + b) != 0
    if not is_active:
        tl.store(dst, tl.zeros([D_FULL], dtype=tl.bfloat16))
        return

    l_base = partial_lse_ptr + (b * HKV + kv_h) * (SPLITS * M_Q) + m
    p_base = partial_out_ptr + (b * HKV + kv_h) * (SPLITS * M_Q * D_FULL) + m * D_FULL

    m_max = float("-inf")
    for sp in tl.static_range(SPLITS):
        lse_s = tl.load(l_base + sp * M_Q).to(tl.float32)
        m_max = tl.maximum(m_max, lse_s)

    acc = tl.zeros([D_FULL], dtype=tl.float32)
    denom = 0.0
    for sp in tl.static_range(SPLITS):
        lse_s = tl.load(l_base + sp * M_Q).to(tl.float32)
        w = tl.where(m_max > float("-inf"), tl.exp(lse_s - m_max), 0.0)
        val = tl.load(
            p_base + sp * (M_Q * D_FULL) + d_offs, eviction_policy="evict_first"
        ).to(tl.float32)
        acc += w * val
        denom += w

    out = tl.where(denom > 0.0, acc / denom, 0.0).to(tl.bfloat16)
    tl.store(dst, out)


@triton.jit
def _tether_indexed_gdn_readout_kernel(
    q_ptr,
    ssm_pool_ptr,
    state_rows_ptr,
    active_ptr,
    y_ptr,
    ssm_stride_slot,
    ssm_stride_hv,
    ssm_stride_dv,
    num_slots,
    SCALE: tl.constexpr,
    K_BLK: tl.constexpr,
    HK: tl.constexpr,
    HV: tl.constexpr,
    DV: tl.constexpr,
    DK: tl.constexpr,
    BLOCK_V: tl.constexpr,
):
    b = tl.program_id(0).to(tl.int64)
    hv = tl.program_id(1).to(tl.int64)
    v_blk = tl.program_id(2).to(tl.int64)
    v_offs = v_blk * BLOCK_V + tl.arange(0, BLOCK_V)
    v_mask = v_offs < DV

    is_active = tl.load(active_ptr + b) != 0
    slot_id = tl.load(state_rows_ptr + b).to(tl.int64)
    valid = is_active & (slot_id > 0) & (slot_id < num_slots)
    if not valid:
        z = tl.zeros([BLOCK_V], dtype=tl.bfloat16)
        for k_i in tl.static_range(K_BLK):
            y_off = ((b * K_BLK + k_i) * HV + hv) * DV + v_offs
            tl.store(y_ptr + y_off, z, mask=v_mask)
        return

    kh = hv // (HV // HK)
    dk_offs = tl.arange(0, DK)
    s_ptrs = (
        ssm_pool_ptr
        + slot_id * ssm_stride_slot
        + hv * ssm_stride_hv
        + v_offs[:, None].to(tl.int64) * ssm_stride_dv
        + dk_offs[None, :].to(tl.int64)
    )
    s_tile = tl.load(s_ptrs, mask=v_mask[:, None], other=0.0, eviction_policy="evict_first").to(tl.bfloat16).to(tl.float32)

    for k_i in tl.static_range(K_BLK):
        q_off = ((b * K_BLK + k_i) * HK + kh) * DK + dk_offs
        qk = tl.load(q_ptr + q_off).to(tl.float32)
        q_scale = tl.rsqrt(tl.sum(qk * qk, axis=0) + 1e-6) * SCALE
        q_norm = (qk * q_scale).to(tl.bfloat16).to(tl.float32)
        yk = tl.sum(s_tile * q_norm[None, :], axis=1)
        y_off = ((b * K_BLK + k_i) * HV + hv) * DV + v_offs
        tl.store(y_ptr + y_off, yk.to(tl.bfloat16), mask=v_mask)


@triton.jit
def _tether_gdn_head_norm_zgate_kernel(
    y_ptr,
    head_norm_w_ptr,
    z_proj_ptr,
    z_bias_ptr,
    merged_out_ptr,
    eps,
    HV: tl.constexpr,
    DV: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    hv = tl.program_id(1).to(tl.int64)
    cols = tl.arange(0, DV)
    off = (row * HV + hv) * DV + cols
    y = tl.load(y_ptr + off).to(tl.float32)
    w = tl.load(head_norm_w_ptr + cols).to(tl.float32)
    rrms = tl.rsqrt(tl.sum(y * y, axis=0) / DV + eps)
    yn_bf16 = ((y * rrms) * (1.0 + w)).to(tl.bfloat16).to(tl.float32)
    z = tl.load(z_proj_ptr + row * HV + hv).to(tl.float32) + tl.load(z_bias_ptr + hv).to(tl.float32)
    z_gate = (z * tl.sigmoid(z)).to(tl.bfloat16).to(tl.float32)
    tl.store(merged_out_ptr + off, (yn_bf16 * z_gate).to(tl.bfloat16))


@triton.jit
def _tether_dyn_conv_k2_prepare_kernel(
    x_ptr,
    dyn_ptr,
    base_ptr,
    y_ptr,
    prev_slot_ptr,
    K_BLK: tl.constexpr,
    H: tl.constexpr,
    G: tl.constexpr,
    GS: tl.constexpr,
    EMIT_PREV: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    t = pid % K_BLK
    g_offs = tl.arange(0, G)[:, None]
    s_offs = tl.arange(0, GS)[None, :]
    c_offs = g_offs * GS + s_offs

    x0 = tl.load(x_ptr + pid * H + c_offs).to(tl.float32)
    b0 = tl.load(base_ptr + 0 * H + c_offs).to(tl.float32)
    d0 = tl.load(dyn_ptr + (pid * 4 + 0) * G + g_offs).to(tl.float32)
    acc = (b0 + d0) * x0

    if t > 0:
        x1 = tl.load(x_ptr + (pid - 1) * H + c_offs).to(tl.float32)
        b1 = tl.load(base_ptr + 1 * H + c_offs).to(tl.float32)
        d1 = tl.load(dyn_ptr + (pid * 4 + 1) * G + g_offs).to(tl.float32)
        acc += (b1 + d1) * x1

    y_bf16 = acc.to(tl.bfloat16)
    tl.store(y_ptr + pid * H + c_offs, y_bf16)
    if EMIT_PREV:
        if t == 0:
            tl.store(prev_slot_ptr + pid * H + c_offs, tl.zeros([G, GS], dtype=tl.bfloat16))
        if t + 1 < K_BLK:
            tl.store(prev_slot_ptr + (pid + 1) * H + c_offs, y_bf16)


@triton.jit
def _tether_dyn_conv_k2_finish_add_norm_kernel(
    sub_ptr,
    adj_ptr,
    tanh_adj_gate_ptr,
    dyn_ptr,
    base_ptr,
    h_ptr,
    norm_w_ptr,
    h_out_ptr,
    normed_out_ptr,
    eps,
    K_BLK: tl.constexpr,
    H: tl.constexpr,
    G: tl.constexpr,
    GS: tl.constexpr,
    HAS_ADJ: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    t = pid % K_BLK
    g_offs = tl.arange(0, G)[:, None]
    s_offs = tl.arange(0, GS)[None, :]
    c_offs = g_offs * GS + s_offs

    x0 = tl.load(sub_ptr + pid * H + c_offs).to(tl.float32)
    if HAS_ADJ:
        adj0 = tl.load(adj_ptr + pid * H + c_offs).to(tl.float32)
        ag = tl.load(tanh_adj_gate_ptr + c_offs).to(tl.float32)
        x0 = (x0 + (adj0 * ag).to(tl.bfloat16).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
    b0 = tl.load(base_ptr + 2 * H + c_offs).to(tl.float32)
    d0 = tl.load(dyn_ptr + (pid * 4 + 2) * G + g_offs).to(tl.float32)
    acc = (b0 + d0) * x0

    if t > 0:
        x1 = tl.load(sub_ptr + (pid - 1) * H + c_offs).to(tl.float32)
        if HAS_ADJ:
            adj1 = tl.load(adj_ptr + (pid - 1) * H + c_offs).to(tl.float32)
            x1 = (x1 + (adj1 * ag).to(tl.bfloat16).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
        b1 = tl.load(base_ptr + 3 * H + c_offs).to(tl.float32)
        d1 = tl.load(dyn_ptr + (pid * 4 + 3) * G + g_offs).to(tl.float32)
        acc += (b1 + d1) * x1

    conv_bf16 = acc.to(tl.bfloat16).to(tl.float32)
    h_old = tl.load(h_ptr + pid * H + c_offs).to(tl.float32)
    h_bf16 = (h_old + conv_bf16).to(tl.bfloat16)
    tl.store(h_out_ptr + pid * H + c_offs, h_bf16)

    hf = h_bf16.to(tl.float32)
    w = tl.load(norm_w_ptr + c_offs).to(tl.float32)
    rrms = tl.rsqrt(tl.sum(tl.sum(hf * hf, axis=1), axis=0) / H + eps)
    normed = (hf * rrms) * (1.0 + w)
    tl.store(normed_out_ptr + pid * H + c_offs, normed.to(tl.bfloat16))


@triton.jit
def _tether_causal_block_self_attn_kernel(
    qkv_ptr,
    out_ptr,
    SCALE: tl.constexpr,
    K_BLK: tl.constexpr,
    K_PAD: tl.constexpr,
    H_SELF: tl.constexpr,
    D_SELF: tl.constexpr,
):
    b = tl.program_id(0).to(tl.int64)
    h = tl.program_id(1).to(tl.int64)

    D_ALL: tl.constexpr = H_SELF * D_SELF
    QKV_STRIDE: tl.constexpr = 3 * D_ALL
    k_offs = tl.arange(0, K_PAD)
    k_mask = k_offs < K_BLK
    d_offs = tl.arange(0, D_SELF)

    row_base = qkv_ptr + (b * K_BLK + k_offs[:, None]) * QKV_STRIDE + h * D_SELF + d_offs[None, :]
    q = tl.load(row_base, mask=k_mask[:, None], other=0.0).to(tl.bfloat16)
    k = tl.load(row_base + D_ALL, mask=k_mask[:, None], other=0.0).to(tl.bfloat16)
    v = tl.load(row_base + 2 * D_ALL, mask=k_mask[:, None], other=0.0).to(tl.bfloat16)

    scores = tl.dot(q, tl.trans(k)) * SCALE
    valid_pair = (k_offs[:, None] >= k_offs[None, :]) & (k_offs[:, None] < K_BLK) & (k_offs[None, :] < K_BLK)
    dummy_guard = (k_offs[:, None] >= K_BLK) & (k_offs[None, :] == 0)
    mask_2d = valid_pair | dummy_guard
    scores = tl.where(mask_2d, scores, float("-inf"))

    m = tl.max(scores, axis=1)[:, None]
    p = tl.where(mask_2d, tl.exp(scores - m), 0.0)
    denom = tl.sum(p, axis=1)[:, None]
    p_bf16 = (p / tl.maximum(denom, 1e-12)).to(tl.bfloat16)
    out = tl.dot(p_bf16, v).to(tl.bfloat16)

    dst_base = out_ptr + (b * K_BLK + k_offs[:, None]) * D_ALL + h * D_SELF + d_offs[None, :]
    tl.store(dst_base, out, mask=k_mask[:, None])


def tether_zc_rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    rows, dim = x.shape
    block_d, warps = _norm_launch_cfg(dim)
    out = torch.empty_like(x)
    torch.library.wrap_triton(_tether_zc_rmsnorm_kernel)[(rows,)](
        x, weight, out, float(eps), dim, block_d, num_warps=warps,
    )
    return out


def tether_per_stream_zc_rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    hc_count, dim = weight.shape
    rows = x.shape[0]
    block_d, warps = _norm_launch_cfg(dim)
    out = torch.empty_like(x)
    torch.library.wrap_triton(_tether_per_stream_zc_rmsnorm_kernel)[(rows * hc_count,)](
        x, weight, out, float(eps), hc_count, dim, block_d, num_warps=warps,
    )
    return out


@dataclass(frozen=True)
class TetherScratch:
    tokens: int
    hidden_size: int
    d_draft: int
    local_vocabulary_size: int
    vocabulary_size: int
    block_size: int

    @classmethod
    def allocate(cls, config: TetherConfig, shard, tokens: int, device=None, *, block_size: int | None = None):
        block_size = config.block_size if block_size is None else block_size
        if tokens <= 0 or tokens % block_size:
            raise ValueError("Tether scratch requires complete proposal blocks")
        vocab_width = ((config.vocab_size + shard.world_size - 1) // shard.world_size + 63) // 64 * 64
        return cls(tokens, config.hidden_size, config.d_draft, vocab_width, config.vocab_size, block_size)

    def rows(self, tokens: int, samples: int):
        if not 0 < tokens <= self.tokens or samples != tokens or tokens % self.block_size:
            raise ValueError("Tether scratch requires complete proposal blocks")
        return type(self)(
            tokens, self.hidden_size, self.d_draft, self.local_vocabulary_size, self.vocabulary_size, self.block_size
        )

    @property
    def logit_shape(self):
        return self.tokens, self.vocabulary_size

    def scratch_tensors(self):
        return ()


class PreparedTetherContext:
    """Save the accepted bonus-producing 4-stream target Hyper-Connection residual in O(1) (0 B draft KV)."""

    def __init__(self, pool):
        # A restored request can occupy a row backed after capture.
        self.target_residual = pool.reserved_region("target_residual")

    def functional(self):
        return self

    def __call__(self, residual: torch.Tensor, counts: torch.Tensor, metadata) -> None:
        idx = (metadata.query_start_loc[:-1].long() + (counts.long() - 1).clamp_min(0)).clamp(
            0, residual.shape[0] - 1
        )
        active = counts > 0
        save_hidden(residual[idx], self.target_residual, metadata.state_rows, active)


_TETHER_KV_BLOCK_N = 32
_TETHER_KV_SPLIT_CANDIDATES = (1, 2, 4, 8, 16)
_TETHER_KV_MAX_SCRATCH_BYTES = 256 << 20
_TETHER_KV_LSE_ALIGN_FLOATS = 64
_TETHER_BENCH_MAX_PAGES = 256


def _tether_kv_splits(batch: int, window: int, k_blk: int, capability: tuple[int, int]) -> int:
    # Default split schedule used when autotuning is off. Each split spans whole 32-token tiles.
    if capability == (12, 1) and window == 1024 and k_blk == 7:
        if batch in (1, 2):
            return 16
        if batch in (4, 6, 8):
            return 8
    return 4 if batch <= 4 and window >= 128 and window % 128 == 0 else 1


def _tether_legal_kv_splits(window: int) -> tuple[int, ...]:
    """Return legal KV split counts dividing ``window // 32`` from ``(1, 2, 4, 8, 16)``."""
    if (
        isinstance(window, bool)
        or not isinstance(window, int)
        or window < _TETHER_KV_BLOCK_N
        or window % _TETHER_KV_BLOCK_N != 0
    ):
        raise ValueError("Tether kv_window_size must be a multiple of 32 >= 32")
    tiles = window // _TETHER_KV_BLOCK_N
    return tuple(splits for splits in _TETHER_KV_SPLIT_CANDIDATES if tiles % splits == 0)


def _session_tether_autotune_effort(session) -> str:
    if session is None:
        return AutotuneEffort.OFF.value
    autotune = getattr(session, "autotune", None)
    if isinstance(autotune, bool) and not autotune:
        return AutotuneEffort.OFF.value
    for attr in ("autotune_effort", "_autotune_effort"):
        effort = getattr(session, attr, None)
        if effort is not None:
            return AutotuneEffort(getattr(effort, "value", effort)).value
    return AutotuneEffort.DEFAULT.value if autotune is True else AutotuneEffort.OFF.value


def _unwrap_tether_device_identity(device) -> DeviceIdentity | None:
    if device is None:
        return None
    if isinstance(device, DeviceIdentity):
        return device
    identity = getattr(device, "identity", None)
    if isinstance(identity, DeviceIdentity):
        return identity
    if hasattr(device, "compute_capability") and hasattr(device, "sm_count"):
        return device
    return None


@dataclass(frozen=True)
class TetherCrossAttentionQuery:
    """Problem geometry and cache stride signature for Tether paged KV cross-attention."""

    batch: int
    k_blk: int
    q_heads: int
    kv_heads: int
    head_dim: int
    page_size: int
    window: int
    sink: int
    kv_dtype: str
    k_strides: tuple[int, int, int]
    v_strides: tuple[int, int, int]
    autotune_effort: str = "default"

    def __post_init__(self):
        if isinstance(self.k_strides, list):
            object.__setattr__(self, "k_strides", tuple(self.k_strides))
        if isinstance(self.v_strides, list):
            object.__setattr__(self, "v_strides", tuple(self.v_strides))

    @property
    def group(self) -> int:
        return self.q_heads // self.kv_heads

    @property
    def m_q(self) -> int:
        return self.group * self.k_blk

    @property
    def m_pad(self) -> int:
        return max(16, triton.next_power_of_2(self.m_q))

    @property
    def rows(self) -> int:
        return self.batch * self.k_blk

    def scratch_bytes(self, splits: int) -> int:
        if splits == 1:
            return 0
        po_elems = self.batch * self.kv_heads * splits * self.m_q * self.head_dim
        lse_offset = triton.cdiv(po_elems, _TETHER_KV_LSE_ALIGN_FLOATS) * _TETHER_KV_LSE_ALIGN_FLOATS
        lse_elems = self.batch * self.kv_heads * splits * self.m_q
        return (lse_offset + lse_elems) * 4


def _tether_cross_attn_splits(query: TetherCrossAttentionQuery) -> tuple[int, ...]:
    return tuple(
        splits
        for splits in _tether_legal_kv_splits(query.window)
        if splits == 1 or query.scratch_bytes(splits) <= _TETHER_KV_MAX_SCRATCH_BYTES
    )


def _tether_default_kv_splits(query: TetherCrossAttentionQuery, device) -> int:
    identity = _unwrap_tether_device_identity(device)
    capability = (0, 0) if identity is None else tuple(identity.compute_capability)
    legal = _tether_cross_attn_splits(query)
    preferred = _tether_kv_splits(query.batch, query.window, query.k_blk, capability)
    if preferred in legal:
        return preferred
    return max((splits for splits in legal if splits <= preferred), default=legal[0])


def _tether_cross_attn_tactics(query: TetherCrossAttentionQuery, device) -> tuple[int, ...]:
    legal = _tether_cross_attn_splits(query)
    default = _tether_default_kv_splits(query, device)
    return (default, *(splits for splits in legal if splits != default))


def _tether_cross_attn_parameter_space(query: TetherCrossAttentionQuery, device) -> ParameterSpace:
    _validate_tether_cross_attn_query(query, device)
    identity = _unwrap_tether_device_identity(device)
    cap = None if identity is None else tuple(identity.compute_capability)
    legal = _tether_cross_attn_splits(query)
    default = _tether_default_kv_splits(query, identity)
    ordered = (default, *(splits for splits in legal if splits != default))
    raw_sms = None if identity is None else getattr(identity, "sm_count", None)
    sms = raw_sms if (type(raw_sms) is int and raw_sms > 0) else None
    max_legal = max(legal)
    base_ctas = query.batch * query.kv_heads

    if cap == (12, 1) and sms is not None:
        def _is_default_efficient(assignment) -> bool:
            splits = int(assignment["tactic"])
            if splits == default:
                return True
            total_ctas = base_ctas * splits
            min_ctas = max(1, sms // 2)
            max_ctas = 4 * sms
            if min_ctas <= total_ctas <= max_ctas:
                return True
            if splits == max_legal and base_ctas * max_legal < min_ctas:
                return True
            if splits == 1 and base_ctas > max_ctas:
                return True
            return False

        predicates = (_is_default_efficient,)
    else:
        predicates = ()
    return ParameterSpace.create(
        _TETHER_CROSS_ATTN_KNOBS,
        values={"tactic": ordered},
        efficiency_predicates=predicates,
        autotune_effort=query.autotune_effort,
    )


def _validate_tether_cross_attn_query(query, device) -> None:
    del device
    if not isinstance(query, TetherCrossAttentionQuery):
        raise TypeError("flare.tether_cross_attention queries must be TetherCrossAttentionQuery")
    for name in ("batch", "k_blk", "q_heads", "kv_heads", "head_dim", "page_size", "window"):
        value = getattr(query, name)
        if type(value) is not int or value <= 0:
            raise ValueError(f"Tether cross-attention {name} must be a positive integer")
    if query.q_heads % query.kv_heads != 0:
        raise ValueError("Tether cross-attention q_heads must be divisible by kv_heads")
    if query.head_dim < 32 or (query.head_dim & (query.head_dim - 1)) != 0:
        raise ValueError("Tether cross-attention head_dim must be a power of two >= 32")
    if query.window < _TETHER_KV_BLOCK_N or query.window % _TETHER_KV_BLOCK_N != 0:
        raise ValueError("Tether kv_window_size must be a multiple of 32 >= 32")
    if type(query.sink) is not int or not 0 <= query.sink < query.window:
        raise ValueError("Tether cross-attention sink must be in [0, window)")
    if query.kv_dtype not in ("float8_e4m3fn", "bfloat16"):
        raise ValueError(f"unsupported Tether cross-attention KV dtype {query.kv_dtype!r}")
    for name in ("k_strides", "v_strides"):
        strides = getattr(query, name)
        if (
            not isinstance(strides, tuple)
            or len(strides) != 3
            or any(type(s) is not int or s <= 0 for s in strides)
        ):
            raise ValueError(f"Tether cross-attention {name} must be a 3-tuple of positive integers")
    if type(query.autotune_effort) is not str or query.autotune_effort not in ("off", "default", "audit"):
        raise ValueError(
            "Tether cross-attention autotune_effort must be one of "
            f"'off', 'default', 'audit', got {query.autotune_effort!r}"
        )


def _validate_tether_cross_attn_config(query, config, device) -> None:
    del device
    if not isinstance(config, NativeConfig):
        raise TypeError("flare.tether_cross_attention configs must be NativeConfig")
    if type(config.tactic) is not int or config.tactic not in _tether_cross_attn_splits(query):
        raise ValueError(f"{config.tactic!r} is not a legal flare.tether_cross_attention kv_splits value")


_TETHER_CROSS_ATTN_KNOBS = (Knob(name="tactic", values=None),)
_TETHER_CROSS_ATTN_QUERY_FIELDS = frozenset(field.name for field in fields(TetherCrossAttentionQuery))

TETHER_CROSS_ATTN_CONTRACT = TuningContract(
    component_id="flare.tether_cross_attention",
    query_schema_version=2,
    config_schema_version=1,
    query_fields=_TETHER_CROSS_ATTN_QUERY_FIELDS,
    config_fields=frozenset({"tactic"}),
    encode_query=lambda query: {name: getattr(query, name) for name in _TETHER_CROSS_ATTN_QUERY_FIELDS},
    encode_config=NativeConfig.to_dict,
    decode_config=NativeConfig.from_config,
    validate_query=_validate_tether_cross_attn_query,
    validate_config=_validate_tether_cross_attn_config,
    default_config=lambda query, device: NativeConfig(_tether_default_kv_splits(query, device)),
    knobs=_TETHER_CROSS_ATTN_KNOBS,
    parameters=_tether_cross_attn_parameter_space,
    candidate_contract_version=2,
    semantic_version=2,
)


def _tether_compile_payload(query: TetherCrossAttentionQuery) -> FrozenMapping:
    """Canonicalize runtime-only ``batch`` and ``autotune_effort`` for Triton cubin reuse.

    Neither ``_tether_paged_kv_cross_attn_split_kernel`` nor
    ``_tether_paged_kv_merge_kernel`` takes ``batch`` as a ``tl.constexpr``, and
    every tensor stride in ``compile_cross_attention`` is invariant to ``batch``.
    Canonicalizing ``batch=1`` shares compiled cubins across all Tether decode
    batch buckets.
    """
    canonical_query = replace(
        query,
        batch=1,
        autotune_effort=AutotuneEffort.DEFAULT.value,
    )
    return FrozenMapping(TETHER_CROSS_ATTN_CONTRACT.encode_query(canonical_query))


def _tether_split_views(
    scratch: torch.Tensor,
    query: TetherCrossAttentionQuery,
    splits: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    values = scratch.view(torch.float32)
    po_elems = query.batch * query.kv_heads * splits * query.m_q * query.head_dim
    lse_offset = triton.cdiv(po_elems, _TETHER_KV_LSE_ALIGN_FLOATS) * _TETHER_KV_LSE_ALIGN_FLOATS
    lse_elems = query.batch * query.kv_heads * splits * query.m_q
    partial_out = values[:po_elems].view(query.batch, query.kv_heads, splits, query.m_q, query.head_dim)
    partial_lse = values[lse_offset : lse_offset + lse_elems].view(query.batch, query.kv_heads, splits, query.m_q)
    return partial_out, partial_lse


def _tether_cross_attn_split_args(
    q_g: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    page_table: torch.Tensor,
    before: torch.Tensor,
    active: torch.Tensor,
    k_descale: torch.Tensor,
    v_descale: torch.Tensor,
    partial_out: torch.Tensor,
    partial_lse: torch.Tensor,
    merged: torch.Tensor,
    num_kv_pages: int,
    query: TetherCrossAttentionQuery,
    splits: int,
):
    args = (
        q_g,
        k_cache,
        v_cache,
        page_table,
        before,
        active,
        k_descale,
        v_descale,
        partial_out,
        partial_lse,
        merged,
        int(k_cache.stride(0)),
        int(k_cache.stride(1)),
        int(k_cache.stride(2)),
        int(v_cache.stride(0)),
        int(v_cache.stride(1)),
        int(v_cache.stride(2)),
        int(page_table.stride(0)),
        int(page_table.shape[1]),
        int(num_kv_pages),
    )
    constexprs = dict(
        QK_SCALE=float(query.head_dim ** -0.5),
        K_BLK=query.k_blk,
        Q_HEADS=query.q_heads,
        HKV=query.kv_heads,
        M_Q=query.m_q,
        M_PAD=query.m_pad,
        D_HALF=query.head_dim // 2,
        PAGE_SIZE=query.page_size,
        WIN=query.window,
        SINK=query.sink,
        BLOCK_N=_TETHER_KV_BLOCK_N,
        SPLITS=splits,
    )
    grid = (query.batch, query.kv_heads, splits)
    return grid, args, constexprs


def _tether_cross_attn_merge_args(
    partial_out: torch.Tensor,
    partial_lse: torch.Tensor,
    active: torch.Tensor,
    merged: torch.Tensor,
    query: TetherCrossAttentionQuery,
    splits: int,
):
    args = (partial_out, partial_lse, active, merged)
    constexprs = dict(
        K_BLK=query.k_blk,
        Q_HEADS=query.q_heads,
        HKV=query.kv_heads,
        M_Q=query.m_q,
        D_FULL=query.head_dim,
        SPLITS=splits,
    )
    grid = (query.batch * query.m_q, query.kv_heads, 1)
    return grid, args, constexprs


@program_cache(scope="preparation")
def compile_cross_attention(payload, tactic, ordinal):
    query = TetherCrossAttentionQuery(**dict(payload))
    _validate_tether_cross_attn_query(query, None)
    splits = int(tactic)
    kv_dtype = getattr(torch, query.kv_dtype)
    q_g = torch.empty((query.batch, query.kv_heads, query.m_q, query.head_dim), dtype=torch.bfloat16, device="meta")
    k_cache = torch.empty_strided(
        (1, query.page_size, query.kv_heads, query.head_dim),
        (*query.k_strides, 1),
        dtype=kv_dtype,
        device="meta",
    )
    v_cache = torch.empty_strided(
        (1, query.page_size, query.kv_heads, query.head_dim),
        (*query.v_strides, 1),
        dtype=kv_dtype,
        device="meta",
    )
    page_table = torch.empty((query.batch, 1), dtype=torch.int32, device="meta")
    before = torch.empty((query.batch,), dtype=torch.int64, device="meta")
    active = torch.empty((query.batch,), dtype=torch.bool, device="meta")
    k_descale = torch.empty((1,), dtype=torch.float32, device="meta")
    v_descale = torch.empty((1,), dtype=torch.float32, device="meta")
    merged = torch.empty((query.rows, query.q_heads * query.head_dim), dtype=torch.bfloat16, device="meta")
    if splits > 1:
        scratch = torch.empty((query.scratch_bytes(splits),), dtype=torch.uint8, device="meta")
        partial_out, partial_lse = _tether_split_views(scratch, query, splits)
    else:
        partial_out, partial_lse = merged, merged
    with torch.cuda.device(ordinal), compile_only_launches():
        s_grid, s_args, s_const = _tether_cross_attn_split_args(
            q_g,
            k_cache,
            v_cache,
            page_table,
            before,
            active,
            k_descale,
            v_descale,
            partial_out,
            partial_lse,
            merged,
            1,
            query,
            splits,
        )
        split_prog = launch_triton(
            _tether_paged_kv_cross_attn_split_kernel,
            s_grid,
            *s_args,
            **s_const,
            num_warps=4,
            num_stages=2,
        )
        programs = {"split": split_prog}
        if splits > 1:
            m_grid, m_args, m_const = _tether_cross_attn_merge_args(
                partial_out,
                partial_lse,
                active,
                merged,
                query,
                splits,
            )
            programs["merge"] = launch_triton(
                _tether_paged_kv_merge_kernel,
                m_grid,
                *m_args,
                **m_const,
                num_warps=4,
            )
        return programs


@dataclass(frozen=True)
class TetherCrossAttentionState:
    query: TetherCrossAttentionQuery
    splits: int
    programs: dict

    def run(
        self,
        q_g: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        page_table: torch.Tensor,
        before: torch.Tensor,
        active: torch.Tensor,
        k_descale: torch.Tensor,
        v_descale: torch.Tensor,
        merged: torch.Tensor,
        scratch: torch.Tensor,
        num_kv_pages: int,
    ) -> None:
        if self.splits > 1:
            partial_out, partial_lse = _tether_split_views(scratch, self.query, self.splits)
        else:
            partial_out, partial_lse = merged, merged
        s_grid, s_args, _ = _tether_cross_attn_split_args(
            q_g,
            k_cache,
            v_cache,
            page_table,
            before,
            active,
            k_descale,
            v_descale,
            partial_out,
            partial_lse,
            merged,
            num_kv_pages,
            self.query,
            self.splits,
        )
        self.programs["split"][s_grid](*s_args)
        if self.splits > 1:
            m_grid, m_args, _ = _tether_cross_attn_merge_args(
                partial_out,
                partial_lse,
                active,
                merged,
                self.query,
                self.splits,
            )
            self.programs["merge"][m_grid](*m_args)


@torch.library.custom_op("flare::tether_cross_attention", mutates_args=("output", "scratch"))
def _execute_tether_cross_attention(
    q_g: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    page_table: torch.Tensor,
    before: torch.Tensor,
    active: torch.Tensor,
    k_descale: torch.Tensor,
    v_descale: torch.Tensor,
    output: torch.Tensor,
    scratch: torch.Tensor,
    num_kv_pages: int,
    handle: int,
) -> None:
    plan = plan_from_handle(handle)
    state = require_prepared(plan, plan.component_id, q_g.device)
    state.run(
        q_g,
        k_cache,
        v_cache,
        page_table,
        before,
        active,
        k_descale,
        v_descale,
        output,
        scratch,
        num_kv_pages,
    )


@_execute_tether_cross_attention.register_fake
def _fake_tether_cross_attention(
    q_g,
    k_cache,
    v_cache,
    page_table,
    before,
    active,
    k_descale,
    v_descale,
    output,
    scratch,
    num_kv_pages,
    handle,
):
    pass


def _fill_tether_benchmark_kv(tensor: torch.Tensor) -> None:
    if tensor.dtype == torch.float8_e4m3fn:
        if tensor.is_contiguous():
            # Bytes 0x30..0x3f span finite normal FP8 E4M3FN values in [0.5, 1.875].
            tensor.view(torch.uint8).random_(0x30, 0x40)
        else:
            tensor.fill_(1.0)
    else:
        tensor.normal_(std=0.2)


class PreparedTetherCrossAttention:
    """Zero-copy split-KV cross-attention reading directly from Flare's QSA FP8 paged KV cache."""

    def __init__(
        self,
        layer_weights,
        qsa_state,
        k_descale: torch.Tensor,
        v_descale: torch.Tensor,
        config: TetherConfig,
        *,
        batch: int,
        k_blk: int,
        inv_freq: torch.Tensor,
        max_cache_pages: int | None,
        examples: dict,
        session,
        name: str,
        workspace,
    ):
        device = inv_freq.device
        k_cache = qsa_state.main_k_cache
        v_cache = qsa_state.main_v_cache
        if (
            k_cache.ndim != 4
            or v_cache.ndim != 4
            or k_cache.shape[1:] != v_cache.shape[1:]
            or k_cache.shape[1] <= 0
            or k_cache.shape[2] != config.target_num_kv_heads
            or k_cache.shape[3] != config.target_head_dim
            or k_cache.dtype not in (torch.float8_e4m3fn, torch.bfloat16)
            or v_cache.dtype != k_cache.dtype
            or k_cache.stride(3) != 1
            or v_cache.stride(3) != 1
            or k_cache.device != device
            or v_cache.device != device
        ):
            raise ValueError(
                "Tether cross-attention requires matching FP8/BF16 paged K/V caches on the query device"
            )
        if (
            k_descale.dtype != torch.float32
            or k_descale.numel() != 1
            or k_descale.device != device
            or v_descale.dtype != torch.float32
            or v_descale.numel() != 1
            or v_descale.device != device
        ):
            raise ValueError("Tether cross-attention requires float32 scalar KV descales on the query device")

        self.config = config
        self.state = qsa_state
        self.max_cache_pages = max_cache_pages
        self.k_descale = k_descale
        self.v_descale = v_descale
        self.q_norm_w = layer_weights.ctx_q_norm
        self.inv_freq = inv_freq
        self.batch = batch
        self.k_blk = k_blk
        self.rows = batch * k_blk
        self.splits: int | None = None
        self.scratch_layout: tuple[tuple[tuple[int, ...], torch.dtype], ...] | None = None
        self.cache_abi = (
            tuple(k_cache.shape[1:]),
            tuple(int(s) for s in k_cache.stride()),
            tuple(int(s) for s in v_cache.stride()),
            k_cache.dtype,
            device,
        )

        sink = min(config.kv_sink_tokens, max(0, config.kv_window_size - 1))
        query = TetherCrossAttentionQuery(
            batch=int(batch),
            k_blk=int(k_blk),
            q_heads=int(config.cross_num_q_heads),
            kv_heads=int(config.target_num_kv_heads),
            head_dim=int(config.target_head_dim),
            page_size=int(k_cache.shape[1]),
            window=int(config.kv_window_size),
            sink=int(sink),
            kv_dtype=str(k_cache.dtype).removeprefix("torch."),
            k_strides=tuple(int(s) for s in k_cache.stride()[:3]),
            v_strides=tuple(int(s) for s in v_cache.stride()[:3]),
            autotune_effort=_session_tether_autotune_effort(session),
        )
        _validate_tether_cross_attn_query(query, None)
        self.query = query
        compile_payload = _tether_compile_payload(query)

        def materialize(splits):
            ordinal = torch.cuda.current_device() if device.index is None else device.index
            programs = compile_cross_attention(compile_payload, splits, ordinal)
            load_programs(programs)
            return attach_programs(TetherCrossAttentionState(query, splits, programs), *programs.values())

        self.plan = native_plan(
            contract=TETHER_CROSS_ATTN_CONTRACT,
            query=query,
            device=device,
            scratch_bytes=query.scratch_bytes,
            materialize=materialize,
            compile_jobs=lambda splits, detected: (
                CompileJob.create(
                    "hyperflare_recipes.components.tether:compile_cross_attention",
                    compile_payload,
                    splits,
                    CompileJob.DEVICE_ORDINAL,
                ),
            ),
        )

        def call(state: TetherCrossAttentionState, benchmark: bool = False):
            def inputs():
                window_pages = triton.cdiv(query.window, query.page_size)
                bench_pages = min(query.batch * window_pages, max(window_pages, _TETHER_BENCH_MAX_PAGES))
                if k_cache.shape[0] >= bench_pages and v_cache.shape[0] >= bench_pages:
                    bk, bv = k_cache, v_cache
                else:
                    bk = torch.empty_strided(
                        (bench_pages, query.page_size, query.kv_heads, query.head_dim),
                        (*query.k_strides, 1),
                        dtype=k_cache.dtype,
                        device=device,
                    )
                    bv = torch.empty_strided(
                        (bench_pages, query.page_size, query.kv_heads, query.head_dim),
                        (*query.v_strides, 1),
                        dtype=v_cache.dtype,
                        device=device,
                    )
                    _fill_tether_benchmark_kv(bk)
                    _fill_tether_benchmark_kv(bv)
                bq = torch.empty(
                    (query.batch, query.kv_heads, query.m_q, query.head_dim),
                    dtype=torch.bfloat16,
                    device=device,
                ).normal_(std=0.2)
                page_ids = (
                    torch.arange(query.batch, device=device, dtype=torch.int64)[:, None] * window_pages
                    + torch.arange(window_pages, device=device, dtype=torch.int64)[None, :]
                )
                bpt = (page_ids % bk.shape[0]).to(torch.int32).contiguous()
                bbefore = torch.full((query.batch,), query.window, dtype=torch.int64, device=device)
                bactive = torch.ones((query.batch,), dtype=torch.bool, device=device)
                bscale = torch.ones((1,), dtype=torch.float32, device=device)
                bout = torch.zeros(
                    (query.rows, query.q_heads * query.head_dim), dtype=torch.bfloat16, device=device
                )
                return (bq, bk, bv, bpt, bbefore, bactive, bscale, bscale, bout, int(bk.shape[0])), bq.clone()

            args, seed = benchmark_resource(session, ("tether_cross_attention", query, device), inputs)
            produce = (lambda: args[0].copy_(seed)) if benchmark else None
            nbytes = query.scratch_bytes(state.splits)
            scratch = planned_scratch(
                (scratch_buffer_spec(TETHER_CROSS_ATTN_CONTRACT.component_id, nbytes=nbytes, device=device),),
                workspace,
            )
            return PreparedCall(
                run=lambda: state.run(*args[:-1], scratch, args[-1]),
                output=args[-2],
                produce=produce,
                owners=prime_owners(workspace, scratch, (args, seed)),
            )

        declare(
            session,
            (
                self.plan.request(
                    name=name,
                    prepare_call=lambda state: replace(call(state, False), owners=()),
                    benchmark_call=lambda state: call(state, True),
                ),
            ),
        )
        register_finalizer(session, self._finalize_cross_attention)

        q_width = config.cross_num_q_heads * config.target_head_dim
        src_ex = declaration_tensor(examples, f"{name}.src", (self.rows, config.d_draft), torch.bfloat16, device)
        q_ex = declaration_tensor(examples, f"{name}.q", (self.rows, q_width), torch.bfloat16, device)
        merged_ex = declaration_tensor(examples, f"{name}.merged", (self.rows, q_width), torch.bfloat16, device)
        out_ex = declaration_tensor(examples, f"{name}.out", (self.rows, config.d_draft), torch.bfloat16, device)

        self.q_proj = _tether_projection(
            src_ex, layer_weights.ctx_q_proj, q_ex, session=session, name=name + ".q_proj", workspace=workspace
        )
        self.o_proj = _tether_projection(
            merged_ex, layer_weights.ctx_o_proj, out_ex, session=session, name=name + ".o_proj", workspace=workspace
        )

    def _finalize_cross_attention(self) -> None:
        prepared = getattr(self.plan, "prepared", None)
        if prepared is not None:
            self.splits = int(prepared.selection.config.tactic)
        self.scratch_layout = tuple((tuple(spec.shape), spec.dtype) for spec in self.plan.scratch_specs())

    def rebind_pages_for_preparation(self, qsa_state) -> None:
        shape_tail, k_stride, v_stride, kv_dtype, device = self.cache_abi
        for tensor, expected_stride in (
            (qsa_state.main_k_cache, k_stride),
            (qsa_state.main_v_cache, v_stride),
        ):
            if (
                tuple(tensor.shape[1:]) != shape_tail
                or tuple(int(s) for s in tensor.stride()) != expected_stride
                or tensor.dtype != kv_dtype
                or tensor.device != device
            ):
                raise ValueError("Tether page rebinding must preserve the prepared KV cache ABI")
        self.state = qsa_state

    def __call__(
        self,
        normed: torch.Tensor,
        *,
        page_table: torch.Tensor,
        before: torch.Tensor,
        active: torch.Tensor,
        rotary_offsets: torch.Tensor | None,
    ) -> torch.Tensor:
        if self.scratch_layout is None:
            raise RuntimeError("PreparedTetherCrossAttention requires finalized preparation")
        if normed.device != self.cache_abi[4]:
            raise ValueError("Tether cross-attention input device differs from prepared device")
        cfg = self.config
        q_raw = self.q_proj(normed)
        hkv = cfg.target_num_kv_heads
        q_heads = cfg.cross_num_q_heads
        head_dim = cfg.target_head_dim
        group = q_heads // hkv
        m_q = group * self.k_blk

        k_cache = self.state.main_k_cache
        v_cache = self.state.main_v_cache
        shape_tail, k_stride, v_stride, kv_dtype, device = self.cache_abi
        if (
            tuple(k_cache.shape[1:]) != shape_tail
            or tuple(v_cache.shape[1:]) != shape_tail
            or tuple(int(s) for s in k_cache.stride()) != k_stride
            or tuple(int(s) for s in v_cache.stride()) != v_stride
            or k_cache.dtype != kv_dtype
            or v_cache.dtype != kv_dtype
            or k_cache.device != device
            or v_cache.device != device
        ):
            raise ValueError("Tether cross-attention KV caches differ from prepared ABI")
        if (
            page_table.ndim != 2
            or page_table.shape[0] != self.batch
            or page_table.shape[1] <= 0
            or page_table.dtype != torch.int32
            or page_table.stride(1) != 1
            or page_table.device != device
            or before.shape != (self.batch,)
            or before.dtype != torch.int64
            or before.stride(0) != 1
            or before.device != device
            or active.shape != (self.batch,)
            or active.dtype != torch.bool
            or active.stride(0) != 1
            or active.device != device
        ):
            raise ValueError("Tether cross-attention metadata differs from prepared layout")

        q_g = torch.empty((self.batch, hkv, m_q, head_dim), dtype=torch.bfloat16, device=normed.device)
        has_rot_off = rotary_offsets is not None
        rot_arg = rotary_offsets if has_rot_off else before
        torch.library.wrap_triton(_tether_q_norm_partial_rope_kernel)[(self.rows, q_heads)](
            q_raw,
            self.q_norm_w,
            self.inv_freq,
            before,
            rot_arg,
            q_g,
            float(cfg.rms_norm_eps),
            self.k_blk,
            q_heads,
            hkv,
            head_dim,
            cfg.rotary_dim // 2,
            has_rot_off,
            num_warps=4,
        )

        merged = torch.empty((self.rows, q_heads * head_dim), dtype=torch.bfloat16, device=normed.device)
        scratch, = (torch.empty(shape, dtype=dtype, device=normed.device) for shape, dtype in self.scratch_layout)
        num_kv_pages = self.max_cache_pages or int(k_cache.shape[0])
        _execute_tether_cross_attention(
            q_g,
            k_cache,
            v_cache,
            page_table,
            before,
            active,
            self.k_descale,
            self.v_descale,
            merged,
            scratch,
            num_kv_pages,
            self.plan.handle,
        )
        return self.o_proj(merged)


class PreparedTetherGdnReadout:
    """Zero-copy O(1) fast-weight readout directly over Flare's committed GDN recurrent state pool."""

    def __init__(
        self,
        layer_weights,
        ssm_pool: torch.Tensor,
        config: TetherConfig,
        *,
        batch: int,
        k_blk: int,
        examples: dict,
        session,
        name: str,
        workspace,
    ):
        self.config = config
        self.ssm_pool = ssm_pool
        self.head_norm_w = layer_weights.gdn_head_norm
        self.z_bias = layer_weights.gdn_z_bias
        self.batch = batch
        self.k_blk = k_blk
        self.rows = batch * k_blk

        device = ssm_pool.device
        q_width = config.target_gdn_num_k_heads * config.target_gdn_head_k_dim
        v_width = config.target_gdn_num_v_heads * config.target_gdn_head_v_dim
        src_ex = declaration_tensor(examples, f"{name}.src", (self.rows, config.d_draft), torch.bfloat16, device)
        q_ex = declaration_tensor(examples, f"{name}.q", (self.rows, q_width), torch.bfloat16, device)
        z_ex = declaration_tensor(
            examples, f"{name}.z", (self.rows, config.target_gdn_num_v_heads), torch.bfloat16, device
        )
        merged_ex = declaration_tensor(examples, f"{name}.merged", (self.rows, v_width), torch.bfloat16, device)
        out_ex = declaration_tensor(examples, f"{name}.out", (self.rows, config.d_draft), torch.bfloat16, device)

        self.q_proj = _tether_projection(
            src_ex, layer_weights.gdn_q_proj, q_ex, session=session, name=name + ".q_proj", workspace=workspace
        )
        self.z_proj = UnquantizedProjection(
            src_ex, layer_weights.gdn_z_proj, z_ex, session=session, name=name + ".z_proj"
        ).functional(session=session)
        self.o_proj = _tether_projection(
            merged_ex, layer_weights.gdn_o_proj, out_ex, session=session, name=name + ".o_proj", workspace=workspace
        )

    def __call__(self, normed: torch.Tensor, *, state_rows: torch.Tensor, active: torch.Tensor) -> torch.Tensor:
        cfg = self.config
        hk = cfg.target_gdn_num_k_heads
        hv = cfg.target_gdn_num_v_heads
        dk = cfg.target_gdn_head_k_dim
        dv = cfg.target_gdn_head_v_dim
        block_v = 32

        q = self.q_proj(normed)
        z = self.z_proj(normed)
        y_raw = torch.empty((self.rows, hv * dv), dtype=torch.bfloat16, device=normed.device)
        torch.library.wrap_triton(_tether_indexed_gdn_readout_kernel)[(self.batch, hv, dv // block_v)](
            q,
            self.ssm_pool,
            state_rows,
            active,
            y_raw,
            int(self.ssm_pool.stride(0)),
            int(self.ssm_pool.stride(1)),
            int(self.ssm_pool.stride(2)),
            int(self.ssm_pool.shape[0]),
            float(dk ** -0.5),
            self.k_blk,
            hk,
            hv,
            dv,
            dk,
            block_v,
            num_warps=4,
        )
        merged = torch.empty((self.rows, hv * dv), dtype=torch.bfloat16, device=normed.device)
        torch.library.wrap_triton(_tether_gdn_head_norm_zgate_kernel)[(self.rows, hv)](
            y_raw,
            self.head_norm_w,
            z,
            self.z_bias,
            merged,
            float(cfg.rms_norm_eps),
            hv,
            dv,
            num_warps=2,
        )
        return self.o_proj(merged)


class PreparedTetherDraft:
    """Fused 5-layer Zero-KV Tether parallel draft proposal module conforming to PreparedParallelDraftRound."""

    logit_slice = None
    logit_pre_sliced = True
    selector_pre_sliced = True

    def __init__(
        self,
        weights,
        scratch: TetherScratch,
        metadata,
        pool,
        *,
        qsa_cache: dict,
        target_weights,
        request_history=None,
        row_slots=None,
        max_cache_pages=None,
        ple_lookup=None,
        runtime=None,
        vocabulary_runtime=None,
        embedding_runtime=None,
        coordinator=None,
        session,
        name: str,
        workspace,
        embedding: torch.Tensor,
        head,
        examples: dict | None = None,
        shortlist_only: bool = True,
        shortlist_runtime=None,
        logit_slice: tuple[int, int] | None = None,
        valid_vocabulary: int | None = None,
        head_activation_mode: str = "a16",
    ):
        del runtime
        cfg: TetherConfig = weights.config.draft
        tw = weights.draft
        self.config = cfg
        self.tw = tw
        self.pool = pool
        self.target_residual = pool.reserved_region("target_residual")
        self.ple_history = request_history
        self.row_slots = row_slots
        self.ple_lookup = ple_lookup

        batch = metadata.starts.numel()
        if logit_slice is not None:
            start, stop = logit_slice
            k_blk = stop - start
        else:
            k_blk = scratch.block_size - 1
        if not 1 <= k_blk <= cfg.block_size:
            raise ValueError(f"Tether draft width k_blk={k_blk} outside [1, {cfg.block_size}]")
        self.batch = batch
        self.k_blk = k_blk
        self.rows = batch * k_blk
        self.block_size = scratch.block_size
        self.hidden_size = cfg.hidden_size
        self.d_draft = cfg.d_draft
        valid_vocab = scratch.vocabulary_size if valid_vocabulary is None else valid_vocabulary
        self.vocabulary_size = valid_vocab
        self.logit_shape = (self.rows, valid_vocab)
        self.logit_dtype, self.local_logit_dtype = torch.float32, torch.bfloat16
        self.local_logit_shape = (self.rows, scratch.local_vocabulary_size)
        self.world_size = weights.shard.world_size
        self.shortlist_output = bool(shortlist_only)
        self.top_k = cfg.selector_top_k

        device = embedding.device
        examples = {} if examples is None else examples
        self.inv_freq = persistent_copy(
            1.0 / (cfg.rope_theta ** (torch.arange(0, cfg.rotary_dim, 2, dtype=torch.float32, device=device) / cfg.rotary_dim))
        )

        # Input stem declarations (B rows, not B*K rows!)
        tok_ids_ex = torch.zeros((batch,), dtype=torch.int64, device=device)
        live_1_ex = torch.zeros((1,), dtype=torch.int32, device=device)
        loc_emb_ex = declaration_tensor(examples, f"{name}.loc_emb", (batch, cfg.hidden_size), torch.bfloat16, device)
        emb_ex = declaration_tensor(examples, f"{name}.emb", (batch, cfg.hidden_size), torch.bfloat16, device)
        self.embedding = PreparedShardedEmbedding(
            embedding,
            tok_ids_ex,
            loc_emb_ex,
            emb_ex,
            runtime=embedding_runtime,
            coordinator=coordinator,
            session=session,
            name=name + ".embedding",
            num_rows=live_1_ex,
        ).functional(session=session, dynamic_inputs=True)

        hc_in_ex = declaration_tensor(
            examples, f"{name}.hc_in", (batch, cfg.hc_count * cfg.hidden_size), torch.bfloat16, device
        )
        hc_out_ex = declaration_tensor(examples, f"{name}.hc_out", (batch, 2 * cfg.d_draft), torch.bfloat16, device)
        self.hc_proj = _tether_projection(
            hc_in_ex, tw.hc_proj, hc_out_ex, session=session, name=name + ".hc_proj", workspace=workspace
        )

        tok_in_ex = declaration_tensor(examples, f"{name}.tok_in", (batch, cfg.hidden_size), torch.bfloat16, device)
        tok_out_ex = declaration_tensor(examples, f"{name}.tok_out", (batch, cfg.d_draft), torch.bfloat16, device)
        self.tok_in_proj = _tether_projection(
            tok_in_ex, tw.tok_in_proj, tok_out_ex, session=session, name=name + ".tok_in_proj", workspace=workspace
        )

        if tw.ple_in_proj is not None and ple_lookup is not None:
            ple_in_ex = declaration_tensor(examples, f"{name}.ple_in", (batch, cfg.ple_embed_dim), torch.bfloat16, device)
            ple_out_ex = declaration_tensor(examples, f"{name}.ple_out", (batch, cfg.d_draft), torch.bfloat16, device)
            self.ple_in_proj = _tether_projection(
                ple_in_ex, tw.ple_in_proj, ple_out_ex, session=session, name=name + ".ple_in_proj", workspace=workspace
            )
        else:
            self.ple_in_proj = None

        unit_scale = persistent_copy(torch.ones(1, dtype=torch.float32, device=device))
        self.cross_attns: list[PreparedTetherCrossAttention] = []
        self.layers = []

        row_src_ex = declaration_tensor(examples, f"{name}.row_src", (self.rows, cfg.d_draft), torch.bfloat16, device)
        qkv_ex = declaration_tensor(examples, f"{name}.blk_qkv", (self.rows, 3 * cfg.d_draft), torch.bfloat16, device)
        blk_out_ex = declaration_tensor(examples, f"{name}.blk_out", (self.rows, cfg.d_draft), torch.bfloat16, device)
        adj_out_ex = declaration_tensor(examples, f"{name}.adj_out", (self.rows, cfg.d_draft), torch.bfloat16, device)
        mlp_gu_ex = declaration_tensor(
            examples, f"{name}.mlp_gu", (self.rows, 2 * cfg.intermediate_size), torch.bfloat16, device
        )
        mlp_inter_ex = declaration_tensor(
            examples, f"{name}.mlp_inter", (self.rows, cfg.intermediate_size), torch.bfloat16, device
        )
        mlp_out_ex = declaration_tensor(examples, f"{name}.mlp_out", (self.rows, cfg.d_draft), torch.bfloat16, device)

        for idx, lw in enumerate(tw.layers):
            lprefix = f"{name}.layer{idx}"
            kv_lid = cfg.target_kv_layer_ids[idx]
            tgt_attn_w = target_weights.layers[kv_lid].attention
            k_sc = tgt_attn_w["k_scale"] if "k_scale" in tgt_attn_w else unit_scale
            v_sc = tgt_attn_w["v_scale"] if "v_scale" in tgt_attn_w else unit_scale
            cross = PreparedTetherCrossAttention(
                lw,
                qsa_cache[kv_lid],
                k_sc,
                v_sc,
                cfg,
                batch=batch,
                k_blk=k_blk,
                inv_freq=self.inv_freq,
                max_cache_pages=max_cache_pages,
                examples=examples,
                session=session,
                name=lprefix + ".ctx_attn",
                workspace=workspace,
            )
            self.cross_attns.append(cross)

            if cfg.use_gdn_state_readout:
                gdn_lid = cfg.target_gdn_layer_ids[idx]
                gdn = PreparedTetherGdnReadout(
                    lw,
                    pool.reserved_region(f"gdn.{gdn_lid}.recurrent"),
                    cfg,
                    batch=batch,
                    k_blk=k_blk,
                    examples=examples,
                    session=session,
                    name=lprefix + ".gdn_attn",
                    workspace=workspace,
                )
            else:
                gdn = None

            if cfg.use_dynamic_conv:
                c_ex_a = declaration_tensor(
                    examples, f"{lprefix}.conv_a", (self.rows, cfg.conv_channels), torch.bfloat16, device
                )
                c_ex_m = declaration_tensor(
                    examples, f"{lprefix}.conv_m", (self.rows, cfg.conv_channels), torch.bfloat16, device
                )
                conv_a_proj = UnquantizedProjection(
                    row_src_ex, lw.attention_conv["projection"], c_ex_a, session=session, name=lprefix + ".attn_conv"
                ).functional(session=session)
                conv_m_proj = UnquantizedProjection(
                    row_src_ex, lw.mlp_conv["projection"], c_ex_m, session=session, name=lprefix + ".mlp_conv"
                ).functional(session=session)
            else:
                conv_a_proj = conv_m_proj = None

            blk_qkv = _tether_projection(
                row_src_ex, lw.blk_qkv_proj, qkv_ex, session=session, name=lprefix + ".blk_qkv", workspace=workspace
            )
            blk_o = _tether_projection(
                row_src_ex, lw.blk_o_proj, blk_out_ex, session=session, name=lprefix + ".blk_o", workspace=workspace
            )
            blk_adj = (
                _tether_projection(
                    row_src_ex, lw.blk_adj_proj, adj_out_ex, session=session, name=lprefix + ".blk_adj", workspace=workspace
                )
                if k_blk > 1
                else None
            )
            mlp = PreparedMLP(
                row_src_ex,
                lw.mlp,
                mlp_gu_ex,
                mlp_inter_ex,
                mlp_out_ex,
                session=session,
                name=lprefix + ".mlp",
                activation_mode=_tether_activation_mode(lw.mlp.gate_up, lw.mlp.down),
                workspace=workspace,
            ).functional(session=session)

            self.layers.append(SimpleNamespace(
                weights=lw,
                cross=cross,
                gdn=gdn,
                conv_a_proj=conv_a_proj,
                conv_m_proj=conv_m_proj,
                blk_qkv=blk_qkv,
                blk_o=blk_o,
                blk_adj=blk_adj,
                mlp=mlp,
            ))

        out_hid_ex = declaration_tensor(
            examples, f"{name}.out_hid", (self.rows, cfg.hidden_size), torch.bfloat16, device
        )
        self.out_proj = _tether_projection(
            row_src_ex, tw.out_proj, out_hid_ex, session=session, name=name + ".out_proj", workspace=workspace
        )

        head_local_ex = declaration_tensor(
            examples, f"{name}.local_logits", (self.rows, scratch.local_vocabulary_size), torch.bfloat16, device
        )
        if self.shortlist_output:
            self.head = PreparedVocabularyProjection(
                out_hid_ex,
                head,
                head_local_ex,
                head_local_ex,
                runtime=None,
                coordinator=coordinator,
                session=session,
                name=name + ".head",
                activation_mode=head_activation_mode,
                workspace=workspace,
                gather=False,
            ).functional(session=session)
            self.vocab_offset = persistent_copy(
                torch.tensor(weights.shard.rank * scratch.local_vocabulary_size, dtype=torch.int32, device=device)
            )
        else:
            head_gath_ex = declaration_tensor(
                examples,
                f"{name}.gathered_logits",
                (self.rows, scratch.local_vocabulary_size * self.world_size),
                torch.bfloat16,
                device,
            )
            self.head = PreparedVocabularyProjection(
                out_hid_ex,
                head,
                head_local_ex,
                head_gath_ex,
                runtime=vocabulary_runtime,
                coordinator=coordinator,
                session=session,
                name=name + ".head",
                activation_mode=head_activation_mode,
                workspace=workspace,
            ).functional(session=session)
            self.vocab_offset = None
        del shortlist_runtime

        sel_in_ex = declaration_tensor(
            examples, f"{name}.sel_in", (batch, k_blk, cfg.d_draft), torch.bfloat16, device
        )
        self.selector = PreparedCandidateSelector(
            sel_in_ex,
            tw.selector,
            top_k=self.top_k,
            session=session,
            name=name + ".selector",
            valid_vocabulary=valid_vocab,
        ).functional(session=session)

    def rebind_pages_for_preparation(self, qsa_cache: dict) -> None:
        for idx, cross in enumerate(self.cross_attns):
            cross.rebind_pages_for_preparation(qsa_cache[self.config.target_kv_layer_ids[idx]])

    def release_outputs(self):
        return self

    def _shortlist_from_local_logits(self, local_logits: torch.Tensor):
        local_vocab = local_logits.shape[-1]
        padded = local_vocab * self.world_size != self.vocabulary_size
        if can_shortlist_topk(
            local_logits,
            self.vocab_offset,
            top_k=self.top_k,
            vocabulary_size=self.vocabulary_size,
            world_size=1,
            shortlist_cols=0,
        ):
            unary, ids = shortlist_topk(
                local_logits,
                self.vocab_offset,
                top_k=self.top_k,
                vocabulary_size=self.vocabulary_size,
                multiplier=1.0,
                softcap=None,
                padded=padded,
            )
            return unary.view(self.batch, self.k_blk, self.top_k), ids.long().view(self.batch, self.k_blk, self.top_k)
        if padded:
            col_ids = torch.arange(local_vocab, device=local_logits.device, dtype=torch.int32) + self.vocab_offset
            local_logits = torch.where((col_ids < self.vocabulary_size)[None, :], local_logits, -torch.inf)
        vals, pos = local_logits.topk(self.top_k, dim=-1, sorted=False)
        ids = (pos.to(torch.int32) + self.vocab_offset).long()
        return vals.float().view(self.batch, self.k_blk, self.top_k), ids.view(self.batch, self.k_blk, self.top_k)

    def forward(self, metadata):
        cfg = self.config
        tw = self.tw
        b = self.batch
        k_blk = self.k_blk
        rows = self.rows
        d = cfg.d_draft
        eps = float(cfg.rms_norm_eps)
        device = metadata.token_ids.device

        active = metadata.lengths > 0
        before = metadata.starts
        state_rows = metadata.state_rows
        # Bonus token for each batch row sits at column 0 of each block_size-strided draft_inputs row.
        # Packed rows with zero length occupy no token storage.
        first = metadata.query_start_loc[:-1].long().clamp(0, metadata.token_ids.numel() - 1)
        bonus_ids = metadata.token_ids[first]

        # 1. If live Helios PLE lookup is wired for Tether, publish the B*16 row requests FIRST so
        #    host/NVMe gathering overlaps hc_norm + hc_proj + embedding + tok_in_proj on GPU!
        if self.ple_in_proj is not None and self.ple_lookup is not None:
            # Active histories advance in request slots. Hybrid rows hold snapshots.
            slots = self.row_slots[:b].long().clamp(0, self.ple_history.shape[0] - 1)
            hist = self.ple_history[slots]
            self.ple_lookup.publish_tether(bonus_ids, hist, active)
        else:
            hist = None

        # 2. Gather committed 4-stream pre-final-mixer target residual [B, 4*H] and project [B, 2*d_draft].
        anchor_hidden = torch.empty((b, cfg.hc_count * cfg.hidden_size), dtype=torch.bfloat16, device=device)
        gather_rows(self.target_residual, state_rows, anchor_hidden)
        hc_normed = tether_per_stream_zc_rmsnorm(anchor_hidden, tw.hc_norm, eps)
        hc_4k = self.hc_proj(hc_normed)

        # 3. Embed bonus token [B, H] -> enorm -> tok_in_proj [B, d_draft].
        b_count = torch.full((1,), b, dtype=torch.int32, device=device)
        bonus_emb = self.embedding(token_ids=bonus_ids, num_rows=b_count)
        b_feat = self.tok_in_proj(tether_zc_rmsnorm(bonus_emb, tw.enorm, eps))

        # 4. Consume live PLE embedding if enabled, then fuse slot broadcast + Layer 0 ctx_pre_norm!
        has_ple = self.ple_in_proj is not None and self.ple_lookup is not None
        if has_ple:
            bonus_ple = self.ple_lookup.lookup_tether(b_feat, b_count)
            p_feat = self.ple_in_proj(tether_zc_rmsnorm(bonus_ple, tw.ple_in_norm, eps))
            p_gate = tw.slot_ple_gate
        else:
            p_feat = b_feat
            p_gate = tw.slot_bonus_gate

        block_d, warps_d = _norm_launch_cfg(d)
        h = torch.empty((rows, d), dtype=torch.bfloat16, device=device)
        normed = torch.empty((rows, d), dtype=torch.bfloat16, device=device)
        torch.library.wrap_triton(_tether_slot_encode_norm_kernel)[(rows,)](
            hc_4k,
            b_feat,
            p_feat,
            tw.slot_hc_gate,
            tw.slot_ctx_bias,
            tw.slot_ctx_scale,
            tw.slot_bonus_gate,
            tw.slot_embeddings,
            p_gate,
            tw.layers[0].ctx_pre_norm,
            h,
            normed,
            eps,
            k_blk,
            d,
            block_d,
            has_ple,
            num_warps=warps_d,
        )

        # Rotary offset per sequence if multimodal rope_delta is active.
        rot_off = None
        if getattr(metadata, "rotary_positions", None) is not None:
            rp0 = metadata.rotary_positions[first, 0]
            pos0 = metadata.positions[first]
            rot_off = torch.where(active, rp0 - pos0, 0)

        num_layers = len(self.layers)
        groups = d // cfg.conv_group_size if cfg.use_dynamic_conv else 1
        gs = cfg.conv_group_size
        k_pad_self = max(16, triton.next_power_of_2(k_blk))

        for idx, layer in enumerate(self.layers):
            lw = layer.weights

            # A. Zero-copy QSA FP8 paged KV cross-attention
            ctx_out = layer.cross(
                normed,
                page_table=metadata.page_table,
                before=before,
                active=active,
                rotary_offsets=rot_off,
            )
            next_after_ctx = lw.gdn_pre_norm if layer.gdn is not None else lw.blk_pre_norm
            h_next = torch.empty_like(h)
            normed_next = torch.empty_like(normed)
            torch.library.wrap_triton(_tether_gated_add_zc_rmsnorm_kernel)[(rows,)](
                h, ctx_out, lw.ctx_tanh_gate, next_after_ctx, h_next, normed_next,
                eps, d, block_d, True, num_warps=warps_d,
            )
            h, normed = h_next, normed_next

            # B. Zero-copy GDN recurrent fast-weight readout
            if layer.gdn is not None:
                gdn_out = layer.gdn(normed, state_rows=state_rows, active=active)
                h_next = torch.empty_like(h)
                normed_next = torch.empty_like(normed)
                torch.library.wrap_triton(_tether_gated_add_zc_rmsnorm_kernel)[(rows,)](
                    h, gdn_out, lw.gdn_tanh_gate, lw.blk_pre_norm, h_next, normed_next,
                    eps, d, block_d, True, num_warps=warps_d,
                )
                h, normed = h_next, normed_next

            # C. Intra-block causal self-attention + adjacent-slot highway (+ dynamic causal conv)
            has_adj = layer.blk_adj is not None
            if layer.conv_a_proj is not None:
                dyn_a = layer.conv_a_proj(normed)
                x_a = torch.empty_like(normed)
                prev_slot = (
                    torch.empty_like(normed)
                    if has_adj
                    else torch.empty((1,), dtype=x_a.dtype, device=x_a.device)
                )
                torch.library.wrap_triton(_tether_dyn_conv_k2_prepare_kernel)[(rows,)](
                    normed, dyn_a, lw.attention_conv["base"], x_a, prev_slot,
                    k_blk, d, groups, gs, has_adj, num_warps=warps_d,
                )
            else:
                dyn_a = None
                x_a = normed
                if has_adj:
                    prev_slot = torch.nn.functional.pad(
                        x_a.view(b, k_blk, d)[:, :-1, :], (0, 0, 1, 0)
                    ).reshape(rows, d)
                else:
                    prev_slot = x_a

            qkv = layer.blk_qkv(x_a)
            attn_out = torch.empty((rows, d), dtype=torch.bfloat16, device=device)
            torch.library.wrap_triton(_tether_causal_block_self_attn_kernel)[(b, cfg.self_num_heads)](
                qkv,
                attn_out,
                float(cfg.self_head_dim ** -0.5),
                k_blk,
                k_pad_self,
                cfg.self_num_heads,
                cfg.self_head_dim,
                num_warps=4,
            )
            blk_o = layer.blk_o(attn_out)
            adj_o = layer.blk_adj(prev_slot) if has_adj else blk_o

            h_next = torch.empty_like(h)
            normed_next = torch.empty_like(normed)
            if dyn_a is not None:
                torch.library.wrap_triton(_tether_dyn_conv_k2_finish_add_norm_kernel)[(rows,)](
                    blk_o, adj_o, lw.blk_tanh_adj_gate, dyn_a, lw.attention_conv["base"],
                    h, lw.mlp_pre_norm, h_next, normed_next,
                    eps, k_blk, d, groups, gs, has_adj, num_warps=warps_d,
                )
            else:
                sub = blk_o + adj_o * lw.blk_tanh_adj_gate if has_adj else blk_o
                torch.library.wrap_triton(_tether_gated_add_zc_rmsnorm_kernel)[(rows,)](
                    h, sub, lw.blk_tanh_adj_gate, lw.mlp_pre_norm, h_next, normed_next,
                    eps, d, block_d, False, num_warps=warps_d,
                )
            h, normed = h_next, normed_next

            # D. Split-SwiGLU MLP (+ dynamic causal conv) + next layer norm or final_norm
            next_norm_w = tw.layers[idx + 1].ctx_pre_norm if (idx + 1 < num_layers) else tw.final_norm
            if layer.conv_m_proj is not None:
                dyn_m = layer.conv_m_proj(normed)
                x_m = torch.empty_like(normed)
                prev_slot_m = torch.empty((1,), dtype=x_m.dtype, device=x_m.device)
                torch.library.wrap_triton(_tether_dyn_conv_k2_prepare_kernel)[(rows,)](
                    normed, dyn_m, lw.mlp_conv["base"], x_m, prev_slot_m,
                    k_blk, d, groups, gs, False, num_warps=warps_d,
                )
                mlp_out = layer.mlp(x_m)
                h_next = torch.empty_like(h)
                normed_next = torch.empty_like(normed)
                torch.library.wrap_triton(_tether_dyn_conv_k2_finish_add_norm_kernel)[(rows,)](
                    mlp_out, mlp_out, lw.ctx_tanh_gate, dyn_m, lw.mlp_conv["base"],
                    h, next_norm_w, h_next, normed_next,
                    eps, k_blk, d, groups, gs, False, num_warps=warps_d,
                )
            else:
                mlp_out = layer.mlp(normed)
                h_next = torch.empty_like(h)
                normed_next = torch.empty_like(normed)
                torch.library.wrap_triton(_tether_gated_add_zc_rmsnorm_kernel)[(rows,)](
                    h, mlp_out, lw.ctx_tanh_gate, next_norm_w, h_next, normed_next,
                    eps, d, block_d, False, num_warps=warps_d,
                )
            h, normed = h_next, normed_next

        u_normed = normed
        projected = self.out_proj(u_normed)
        base_hidden = tether_zc_rmsnorm(projected, tw.pre_head_norm, eps)

        if self.shortlist_output:
            local_logits = self.head(base_hidden)
            shortlist = self._shortlist_from_local_logits(local_logits)
            selector_features = self.selector.prepare_features(u_normed.view(b, k_blk, d))
            return base_hidden, shortlist, selector_features
        logits = self.head(base_hidden)[:, : self.vocabulary_size].float()
        selector_features = self.selector.prepare_features(u_normed.view(b, k_blk, d))
        return base_hidden, logits, selector_features

    def __call__(self, metadata):
        base_hidden, logits_or_shortlist, selector_features = self.forward(metadata)
        return (
            logits_or_shortlist,
            selector_features,
            {"head_hidden": base_hidden.view(self.batch, self.k_blk, self.hidden_size)},
        )

    def scratch_tensors(self):
        return ()
