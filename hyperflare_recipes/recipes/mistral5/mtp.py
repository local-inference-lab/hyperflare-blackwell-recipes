# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Prepared 1-layer depth-3 MTP drafter for Mistral 5.

Implements Mistral 5's native Multi-Token Prediction (MTP) drafter:

1. Target-hidden handoff from the backbone's post-``wide_residual_readout``,
   post-``norm`` BF16 hidden state (``target_activation_layers="-1"``).
2. Megatron fusion (``rms_norm(embed, mtp_norm_e)`` concatenated with
   ``rms_norm(hidden, mtp_norm_h)``) projected through ``mtp_linear`` (MXFP8 or BF16).
3. Single-stream transformer layer supporting both shortcut (``shortcut_moe=True``)
   and sequential (``shortcut_moe=False``) Latent MoE:
   - Sparse MQA (``n_heads // tp`` Q heads, 1 replicated BF16 KV head, ``head_dim=256``,
     NoPE) backed by ``b12x.attention.qsa`` with ``selection_width=2048`` and
     the FP8 DSA lightning indexer (``n_heads``, ``head_dim=128``, ``topk=2048``,
     ``amax_floor=1e-10``).
   - Latent MoE (512 MXFP4 routed experts via ``b12x.moe.fused_moe`` with
     ``clamped_relu2`` clamp scale 16.0, ``top_k=10``, ``NORMALIZED_SIGMOID``
     with score-space or logit-space load-balancing bias, ``routed_scale=3.16``,
     latent width ``expert_latent_dim``, intermediate ``expert_hidden_dim // tp``)
     plus MXFP8 or BF16 shared expert (``PreparedUngatedMLP``).
4. Post-layer ``mtp_norm`` readout and shared FP32 ``output.weight`` logits.

Supports bulk prompt prefill, fast cache-only absorption, batched accepted-token
alignment, single-token decode stepping, CUDA-graph-capturable depth-3
autoregressive rollout with zero dynamic allocations, and TP1/TP2/TP4/TP8 sharding.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
import inspect
import math
from typing import TYPE_CHECKING

import torch
import triton
import triton.language as tl
from b12x.preparation import get_active_sm_count
from b12x.attention import dsa_indexer, qsa
from b12x.attention.qsa import split_row_limit, write_fp8_block128_kv
from b12x.decode import M5_ACTIVE_POSITIONS_I64, M5_EPILOGUE_MTP_1STREAM
from b12x.moe import fused_moe
from b12x.preparation import PreparationSession, PreparedCall, compile_only_launches

from hyperflare_recipes.components import side_streams
from hyperflare_recipes.components.collectives import PreparedAllGather, _collective_reserve_sms
from hyperflare_recipes.components.embedding import PreparedEmbedding
from hyperflare_recipes.components.dense_epilogues import uses_quantized_dense_activation
from hyperflare_recipes.components.head_exchange import PreparedLseReduceScatter, pack_width
from hyperflare_recipes.components.indexer import PreparedSparseIndexer
from hyperflare_recipes.components.tiered_moe_offload import OffloadedLayerScales
from hyperflare_recipes.components.linear import (
    QuantizedProjection,
    UnquantizedProjection,
    prepare_projection,
    slice_linear_weight_rows,
)
from hyperflare_recipes.components.moe import PreparedRoutedExperts
from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.components.vocabulary import WidenedQuantizedProjection
from hyperflare_recipes.components.weights import prepare_experts_weights
from ignition.preparation.scratch import ScratchArena
from ignition.preparation.triton import launch_triton, prepare_triton
from ignition.preparation.tuning import declare

from .attention import _fp8_kv_write_plan, launch_layer_norm_mxfp8, prepare_layer_norm_mxfp8
from .config import DSAConfig, Mistral5Config, MTPConfig
from .dcp import (
    GROUP_TOKENS,
    SLICE_ROWS,
    ContextParallel,
    ContextShards,
    compute_merge_gate,
    merge_owned_topk,
    pack_scores,
    prepare_compute_merge_gate,
    prepare_merge_owned_topk,
    prepare_pack_scores,
)
from .localspark import (
    LocalMTPPool,
    MAX_LOCAL_DRAFT_DEPTH,
    PreparedMistral5GlobalKVTap,
    _local_window_mqa_bf16_kernel,
    _pack_absorb_local_batch_kernel,
    _write_local_ring_kv_kernel,
)
from .mlp import PreparedUngatedMLP, UngatedMLPScratch
from .moe import _rms_norm_slice_kernel
from .persistent_finish import PreparedMistral5Finish, inspect_mistral5_finish
from .persistent_routed import (
    PreparedMistral5CompactPrefillExperts,
    PreparedMistral5RoutedLocal,
    inspect_mistral5_routed_local,
)
from .pool import KV_SCALE_BLOCK_SIZE, SparseMQACacheView, effective_mtp_dsa
from .weights import LatentMoEWeights, MTPWeights, RoutedMXFP4Weights
from .wide_residual import MXFP8Activation, allocate_mxfp8_activation, weight_supports_fused_mxfp8
from ignition.preparation.tensor_metadata import record_numeric_tensor

if TYPE_CHECKING:
    from b12x.moe.fused_moe import PreparedExperts

MTP_PAGE_SIZE = 64
MTP_INDEX_HEAD_DIM = 128
MTP_INDEX_ROW_BYTES = MTP_INDEX_HEAD_DIM + 4
MTP_INDEX_PAGE_BYTES = MTP_PAGE_SIZE * MTP_INDEX_ROW_BYTES
MTP_DEFAULT_DEPTH = 3
MTP_DSA_AMAX_FLOOR = 1e-10
_FP8_E4M3_MAX = 448.0


# ---------------------------------------------------------------------------
# Triton kernels for zero-allocation CUDA-graph-safe MTP execution
# ---------------------------------------------------------------------------


@triton.jit
def _megatron_norm_concat_kernel(
    embed_ptr,
    hidden_ptr,
    norm_e_ptr,
    norm_h_ptr,
    out_ptr,
    embed_stride,
    hidden_stride,
    out_stride,
    DIM: tl.constexpr,
    COL_START: tl.constexpr,
    COL_END: tl.constexpr,
    EPS: tl.constexpr,
    APPLY_NORM: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Apply Megatron RMSNorm to embed and hidden and store the rank-local slice."""
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    mask = cols < DIM

    e = tl.load(embed_ptr + row * embed_stride + cols, mask=mask, other=0.0).to(tl.float32)
    h = tl.load(hidden_ptr + row * hidden_stride + cols, mask=mask, other=0.0).to(tl.float32)

    if APPLY_NORM:
        we = tl.load(norm_e_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        wh = tl.load(norm_h_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        e_var = tl.sum(e * e, axis=0) / DIM
        h_var = tl.sum(h * h, axis=0) / DIM
        e_out = (e * tl.rsqrt(e_var + EPS) * we).to(tl.bfloat16)
        h_out = (h * tl.rsqrt(h_var + EPS) * wh).to(tl.bfloat16)
    else:
        e_out = e.to(tl.bfloat16)
        h_out = h.to(tl.bfloat16)

    # First half [0, DIM) is e_out; second half [DIM, 2 * DIM) is h_out.
    e_in_shard = mask & (cols >= COL_START) & (cols < COL_END)
    tl.store(out_ptr + row * out_stride + (cols - COL_START), e_out, mask=e_in_shard)

    h_col = cols + DIM
    h_in_shard = mask & (h_col >= COL_START) & (h_col < COL_END)
    tl.store(out_ptr + row * out_stride + (h_col - COL_START), h_out, mask=h_in_shard)


@triton.jit
def _rms_norm_kernel(
    x_ptr,
    w_ptr,
    out_ptr,
    x_stride,
    out_stride,
    DIM: tl.constexpr,
    EPS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """FP32-variance RMSNorm downcasting to BF16."""
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    mask = cols < DIM
    x = tl.load(x_ptr + row * x_stride + cols, mask=mask, other=0.0).to(tl.float32)
    w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    var = tl.sum(x * x, axis=0) / DIM
    out = (x * tl.rsqrt(var + EPS) * w).to(tl.bfloat16)
    tl.store(out_ptr + row * out_stride + cols, out, mask=mask)


@triton.jit
def _residual_add_rms_norm_kernel(
    residual_ptr,
    delta_ptr,
    w_ptr,
    out_ptr,
    res_stride,
    delta_stride,
    out_stride,
    DIM: tl.constexpr,
    EPS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Update residual in place (FP32 add -> BF16) and emit RMSNorm(residual)."""
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    mask = cols < DIM
    r = tl.load(residual_ptr + row * res_stride + cols, mask=mask, other=0.0).to(tl.float32)
    d = tl.load(delta_ptr + row * delta_stride + cols, mask=mask, other=0.0).to(tl.float32)
    updated_bf16 = (r + d).to(tl.bfloat16)
    tl.store(residual_ptr + row * res_stride + cols, updated_bf16, mask=mask)
    x = updated_bf16.to(tl.float32)
    w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    var = tl.sum(x * x, axis=0) / DIM
    out = (x * tl.rsqrt(var + EPS) * w).to(tl.bfloat16)
    tl.store(out_ptr + row * out_stride + cols, out, mask=mask)


@triton.jit
def _residual_add_two_rms_norm_kernel(
    residual_ptr,
    routed_ptr,
    shared_ptr,
    w_ptr,
    out_ptr,
    res_stride,
    routed_stride,
    shared_stride,
    out_stride,
    DIM: tl.constexpr,
    EPS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Fuse ffn_out = bf16(routed + shared), residual = bf16(residual + ffn_out), and RMSNorm."""
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    mask = cols < DIM
    r = tl.load(residual_ptr + row * res_stride + cols, mask=mask, other=0.0).to(tl.float32)
    a = tl.load(routed_ptr + row * routed_stride + cols, mask=mask, other=0.0).to(tl.float32)
    b = tl.load(shared_ptr + row * shared_stride + cols, mask=mask, other=0.0).to(tl.float32)
    ffn_out = (a + b).to(tl.bfloat16).to(tl.float32)
    updated_bf16 = (r + ffn_out).to(tl.bfloat16)
    tl.store(residual_ptr + row * res_stride + cols, updated_bf16, mask=mask)
    x = updated_bf16.to(tl.float32)
    w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    var = tl.sum(x * x, axis=0) / DIM
    out = (x * tl.rsqrt(var + EPS) * w).to(tl.bfloat16)
    tl.store(out_ptr + row * out_stride + cols, out, mask=mask)


@triton.jit
def _layer_norm_kernel(
    x_ptr,
    w_ptr,
    b_ptr,
    out_ptr,
    x_stride,
    out_stride,
    DIM: tl.constexpr,
    EPS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """FP32 LayerNorm matching Mistral 5 DSA q_input_norm."""
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    mask = cols < DIM
    x = tl.load(x_ptr + row * x_stride + cols, mask=mask, other=0.0).to(tl.float32)
    mean = tl.sum(x, axis=0) / DIM
    diff = tl.where(mask, x - mean, 0.0)
    var = tl.sum(diff * diff, axis=0) / DIM
    w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    b = tl.load(b_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    out = (diff * tl.rsqrt(var + EPS) * w + b).to(tl.bfloat16)
    tl.store(out_ptr + row * out_stride + cols, out, mask=mask)


@triton.jit(do_not_specialize=["total_slots"])
def _write_bf16_kv_kernel(
    qkv_ptr,
    slot_mapping_ptr,
    key_cache_ptr,
    value_cache_ptr,
    qkv_stride,
    total_slots,
    Q_SIZE: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """Write replicated single-head BF16 K and V slices into paged MTP KV caches."""
    row = tl.program_id(0).to(tl.int64)
    slot = tl.load(slot_mapping_ptr + row).to(tl.int64)
    if slot < 0 or slot >= total_slots.to(tl.int64):
        return
    page = slot // PAGE_SIZE
    offset = slot % PAGE_SIZE
    d = tl.arange(0, BLOCK_D)
    mask = d < HEAD_DIM
    dst_offset = (page * PAGE_SIZE + offset) * HEAD_DIM + d
    k = tl.load(qkv_ptr + row * qkv_stride + Q_SIZE + d, mask=mask, other=0.0)
    v = tl.load(qkv_ptr + row * qkv_stride + Q_SIZE + HEAD_DIM + d, mask=mask, other=0.0)
    tl.store(key_cache_ptr + dst_offset, k, mask=mask)
    tl.store(value_cache_ptr + dst_offset, v, mask=mask)


@triton.jit
def _extract_q_contiguous_kernel(
    qkv_ptr,
    q_out_ptr,
    qkv_stride,
    Q_SIZE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Copy the leading Q columns from fused QKV output into contiguous Q buffer."""
    row = tl.program_id(0).to(tl.int64)
    tile = tl.program_id(1).to(tl.int64)
    cols = tile * BLOCK + tl.arange(0, BLOCK)
    mask = cols < Q_SIZE
    val = tl.load(qkv_ptr + row * qkv_stride + cols, mask=mask, other=0.0)
    tl.store(q_out_ptr + row * Q_SIZE + cols, val, mask=mask)


@triton.jit
def _dsa_q_quant_scale_kernel(
    q_ptr,
    kw_ptr,
    q_fp8_ptr,
    query_weights_ptr,
    q_stride,
    kw_stride,
    INDEX_HEADS: tl.constexpr,
    INDEX_DIM: tl.constexpr,
    WEIGHTS_SCALE: tl.constexpr,
    AMAX_FLOOR: tl.constexpr,
    FP8_MAX: tl.constexpr,
):
    """Quantize DSA Q heads to FP8 E4M3FN with upward power-of-two scale and fold scale into weights."""
    pid = tl.program_id(0).to(tl.int64)
    row = pid // INDEX_HEADS
    head = pid % INDEX_HEADS
    d = tl.arange(0, INDEX_DIM)
    q = tl.load(q_ptr + row * q_stride + head * INDEX_DIM + d).to(tl.float32)
    amax = tl.maximum(tl.max(tl.abs(q), axis=0), AMAX_FLOOR)
    raw_scale = amax / FP8_MAX
    bits = raw_scale.to(tl.int32, bitcast=True)
    scale = ((bits + 0x007FFFFF) & 0x7F800000).to(tl.float32, bitcast=True)
    inv_scale = tl.where(scale > 0.0, 1.0 / scale, 0.0)
    q_q = tl.clamp(q * inv_scale, -FP8_MAX, FP8_MAX).to(tl.float8e4nv)
    tl.store(q_fp8_ptr + pid * INDEX_DIM + d, q_q)
    w = tl.load(kw_ptr + row * kw_stride + INDEX_DIM + head).to(tl.float32)
    tl.store(query_weights_ptr + pid, w * WEIGHTS_SCALE * scale)


@triton.jit(do_not_specialize=["total_slots"])
def _dsa_k_norm_quant_write_kernel(
    kw_ptr,
    k_norm_w_ptr,
    k_norm_b_ptr,
    slot_mapping_ptr,
    index_k_fp8_ptr,
    index_k_f32_ptr,
    kw_stride,
    total_slots,
    INDEX_DIM: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    NORM_EPS: tl.constexpr,
    AMAX_FLOOR: tl.constexpr,
    FP8_MAX: tl.constexpr,
):
    """Apply k_norm LayerNorm, quantize to FP8 with power-of-two FP32 scale, and write planar index page."""
    row = tl.program_id(0).to(tl.int64)
    slot = tl.load(slot_mapping_ptr + row).to(tl.int64)
    if slot < 0 or slot >= total_slots.to(tl.int64):
        return
    d = tl.arange(0, INDEX_DIM)
    k = tl.load(kw_ptr + row * kw_stride + d).to(tl.float32)
    mean = tl.sum(k, axis=0) / INDEX_DIM
    diff = k - mean
    var = tl.sum(diff * diff, axis=0) / INDEX_DIM
    w = tl.load(k_norm_w_ptr + d).to(tl.float32)
    b = tl.load(k_norm_b_ptr + d).to(tl.float32)
    # Match layer_norm_ref's BF16 rounding before FP8 quantization.
    k_norm = (diff * tl.rsqrt(var + NORM_EPS) * w + b).to(tl.bfloat16).to(tl.float32)

    amax = tl.maximum(tl.max(tl.abs(k_norm), axis=0), AMAX_FLOOR)
    raw_scale = amax / FP8_MAX
    bits = raw_scale.to(tl.int32, bitcast=True)
    scale = ((bits + 0x007FFFFF) & 0x7F800000).to(tl.float32, bitcast=True)
    inv_scale = tl.where(scale > 0.0, 1.0 / scale, 0.0)
    k_fp8 = tl.clamp(k_norm * inv_scale, -FP8_MAX, FP8_MAX).to(tl.float8e4nv)

    page = slot // PAGE_SIZE
    offset = slot % PAGE_SIZE
    page_bytes: tl.constexpr = PAGE_SIZE * (INDEX_DIM + 4)
    page_f32_words: tl.constexpr = page_bytes // 4
    scale_word_offset: tl.constexpr = (PAGE_SIZE * INDEX_DIM) // 4
    tl.store(index_k_fp8_ptr + page * page_bytes + offset * INDEX_DIM + d, k_fp8)
    tl.store(index_k_f32_ptr + page * page_f32_words + scale_word_offset + offset, scale)


@triton.jit
def _sigmoid_bias_topk_kernel(
    logits_ptr,
    bias_ptr,
    positions_ptr,
    topk_ids_ptr,
    topk_weights_ptr,
    logits_stride,
    NUM_EXPERTS: tl.constexpr,
    TOP_K: tl.constexpr,
    ROUTED_SCALE: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    BIAS_IN_LOGIT_SPACE: tl.constexpr,
    MASK_INACTIVE: tl.constexpr,
    BLOCK_E: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """Normalized sigmoid routing with load-balancing bias and optional inactive-row masking."""
    row = tl.program_id(0).to(tl.int64)
    if MASK_INACTIVE:
        pos = tl.load(positions_ptr + row)
        if pos < 0:
            k_idx = tl.arange(0, BLOCK_K)
            k_mask = k_idx < TOP_K
            tl.store(topk_ids_ptr + row * TOP_K + k_idx, -1, mask=k_mask)
            tl.store(topk_weights_ptr + row * TOP_K + k_idx, 0.0, mask=k_mask)
            return

    cols = tl.arange(0, BLOCK_E)
    mask = cols < NUM_EXPERTS
    logits = tl.load(logits_ptr + row * logits_stride + cols, mask=mask, other=-float("inf")).to(tl.float32)
    scores = tl.sigmoid(logits)
    if HAS_BIAS:
        bias = tl.load(bias_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        keys = (logits + bias) if BIAS_IN_LOGIT_SPACE else (scores + bias)
    else:
        keys = scores
    keys = tl.where(mask, keys, -float("inf"))

    weight_sum = tl.zeros((), dtype=tl.float32)
    for j in tl.static_range(TOP_K):
        best_idx = tl.argmax(keys, axis=0)
        best_score = tl.sum(tl.where(cols == best_idx, scores, 0.0), axis=0)
        tl.store(topk_ids_ptr + row * TOP_K + j, best_idx.to(tl.int32))
        tl.store(topk_weights_ptr + row * TOP_K + j, best_score)
        weight_sum += best_score
        keys = tl.where(cols == best_idx, -float("inf"), keys)

    inv_sum = tl.where(weight_sum > 0.0, ROUTED_SCALE / weight_sum, 0.0)
    for j in tl.static_range(TOP_K):
        w = tl.load(topk_weights_ptr + row * TOP_K + j)
        tl.store(topk_weights_ptr + row * TOP_K + j, w * inv_sum)


@triton.jit
def _init_rollout_state_kernel(
    src_tokens_ptr,
    src_hidden_ptr,
    src_positions_ptr,
    src_page_table_ptr,
    work_tokens_ptr,
    work_hidden_ptr,
    work_positions_ptr,
    work_slots_ptr,
    work_cache_lens_ptr,
    work_page_table_ptr,
    rank_ptr,
    src_hidden_stride,
    src_pt_stride,
    work_pt_stride,
    SRC_BATCH: tl.constexpr,
    MAX_BATCH: tl.constexpr,
    DIM: tl.constexpr,
    SRC_PAGES: tl.constexpr,
    MAX_PAGES: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    WORLD: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BLOCK_P: tl.constexpr,
):
    """Initialize device-resident rollout buffers from caller inputs with zero host syncs."""
    row = tl.program_id(0).to(tl.int64)
    if row >= MAX_BATCH:
        return
    in_src = row < SRC_BATCH
    pos = tl.load(src_positions_ptr + row, mask=in_src, other=-1).to(tl.int64)
    active = in_src & (pos >= 0)

    tok = tl.load(src_tokens_ptr + row, mask=active, other=0).to(tl.int64)
    tl.store(work_tokens_ptr + row, tl.where(active, tok, 0))
    tl.store(work_positions_ptr + row, tl.where(active, pos, -1))
    if WORLD > 1:
        rank = tl.load(rank_ptr).to(tl.int64)
        length = pos + 1
        span = 16 * WORLD
        full_c = length // span
        rem = length - full_c * span
        tail = tl.minimum(tl.maximum(rem - rank * 16, 0), 16)
        local_len = full_c * 16 + tail
        grp = pos // 16
        local_pos = (grp // WORLD) * 16 + (pos - grp * 16)
        owned = active & ((grp % WORLD) == rank)
    else:
        local_len = pos + 1
        local_pos = pos
        owned = active
    tl.store(work_cache_lens_ptr + row, tl.where(active, local_len.to(tl.int32), 0))

    # Copy page table row into fixed work_page_table.
    for p0 in tl.range(0, MAX_PAGES, BLOCK_P):
        p = p0 + tl.arange(0, BLOCK_P)
        p_in_dst = p < MAX_PAGES
        p_in_src = active & (p < SRC_PAGES)
        page_val = tl.load(src_page_table_ptr + row * src_pt_stride + p, mask=p_in_src, other=-1)
        tl.store(work_page_table_ptr + row * work_pt_stride + p, tl.where(p_in_src, page_val, -1), mask=p_in_dst)

    page_col = local_pos // PAGE_SIZE
    valid_page_col = owned & (page_col >= 0) & (page_col < SRC_PAGES)
    phys_page = tl.load(src_page_table_ptr + row * src_pt_stride + page_col, mask=valid_page_col, other=-1).to(tl.int64)
    slot = tl.where(valid_page_col & (phys_page >= 0), phys_page * PAGE_SIZE + (local_pos % PAGE_SIZE), -1)
    tl.store(work_slots_ptr + row, slot)

    cols = tl.arange(0, BLOCK_D)
    d_mask = cols < DIM
    h = tl.load(src_hidden_ptr + row * src_hidden_stride + cols, mask=active & d_mask, other=0.0)
    tl.store(work_hidden_ptr + row * DIM + cols, tl.where(active, h, 0.0).to(tl.bfloat16), mask=d_mask)


@triton.jit
def _advance_rollout_step_kernel(
    step_tokens_ptr,
    step_hidden_ptr,
    work_tokens_ptr,
    work_hidden_ptr,
    work_positions_ptr,
    work_slots_ptr,
    work_cache_lens_ptr,
    work_page_table_ptr,
    out_tokens_ptr,
    out_hidden_ptr,
    rank_ptr,
    out_tokens_row_stride,
    out_hidden_row_stride,
    out_hidden_step_stride,
    work_pt_stride,
    step_idx,
    SRC_BATCH: tl.constexpr,
    MAX_BATCH: tl.constexpr,
    DIM: tl.constexpr,
    MAX_PAGES: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    WORLD: tl.constexpr,
    ADVANCE: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """Record step output and optionally advance rollout state to step_idx + 1 on GPU."""
    row = tl.program_id(0).to(tl.int64)
    if row >= MAX_BATCH:
        return
    pos = tl.load(work_positions_ptr + row).to(tl.int64)
    active = pos >= 0
    tok = tl.load(step_tokens_ptr + row).to(tl.int64)

    cols = tl.arange(0, BLOCK_D)
    d_mask = cols < DIM
    h = tl.load(step_hidden_ptr + row * DIM + cols, mask=d_mask, other=0.0)

    if row < SRC_BATCH:
        tl.store(out_tokens_ptr + row * out_tokens_row_stride + step_idx, tl.where(active, tok, 0))
        tl.store(
            out_hidden_ptr + row * out_hidden_row_stride + step_idx * out_hidden_step_stride + cols,
            tl.where(active, h, 0.0).to(tl.bfloat16),
            mask=d_mask,
        )

    if ADVANCE:
        next_pos = tl.where(active, pos + 1, -1)
        tl.store(work_positions_ptr + row, next_pos)
        if WORLD > 1:
            rank = tl.load(rank_ptr).to(tl.int64)
            next_len = next_pos + 1
            span = 16 * WORLD
            full_c = next_len // span
            rem = next_len - full_c * span
            tail = tl.minimum(tl.maximum(rem - rank * 16, 0), 16)
            local_len = full_c * 16 + tail
            grp = next_pos // 16
            local_pos = (grp // WORLD) * 16 + (next_pos - grp * 16)
            owned = active & ((grp % WORLD) == rank)
        else:
            local_len = next_pos + 1
            local_pos = next_pos
            owned = active
        tl.store(work_cache_lens_ptr + row, tl.where(active, local_len.to(tl.int32), 0))
        tl.store(work_tokens_ptr + row, tl.where(active, tok, 0))
        tl.store(work_hidden_ptr + row * DIM + cols, tl.where(active, h, 0.0).to(tl.bfloat16), mask=d_mask)

        page_col = local_pos // PAGE_SIZE
        valid_col = owned & (page_col >= 0) & (page_col < MAX_PAGES)
        phys_page = tl.load(work_page_table_ptr + row * work_pt_stride + page_col, mask=valid_col, other=-1).to(
            tl.int64
        )
        slot = tl.where(valid_col & (phys_page >= 0), phys_page * PAGE_SIZE + (local_pos % PAGE_SIZE), -1)
        tl.store(work_slots_ptr + row, slot)


@triton.jit
def _pack_absorb_batch_kernel(
    src_tokens_ptr,
    src_hidden_ptr,
    start_positions_ptr,
    counts_ptr,
    page_tables_ptr,
    dst_tokens_ptr,
    dst_hidden_ptr,
    dst_slots_ptr,
    rank_ptr,
    src_tok_row_stride,
    src_tok_col_stride,
    src_hid_row_stride,
    src_hid_col_stride,
    pt_row_stride,
    BATCH: tl.constexpr,
    WIDTH: tl.constexpr,
    MAX_TOKENS: tl.constexpr,
    DIM: tl.constexpr,
    MAX_PAGES: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    WORLD: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """Flatten batched accepted (token, target_hidden) pairs and compute physical KV/index slots."""
    flat = tl.program_id(0).to(tl.int64)
    if flat >= MAX_TOKENS:
        return
    b = flat // WIDTH
    j = flat % WIDTH
    in_bounds = b < BATCH
    cnt = tl.load(counts_ptr + b, mask=in_bounds, other=0).to(tl.int64)
    start_pos = tl.load(start_positions_ptr + b, mask=in_bounds, other=-1).to(tl.int64)
    active = in_bounds & (j < cnt) & (start_pos >= 0)
    pos = start_pos + j

    tok = tl.load(src_tokens_ptr + b * src_tok_row_stride + j * src_tok_col_stride, mask=active, other=0).to(tl.int64)
    tl.store(dst_tokens_ptr + flat, tl.where(active, tok, 0))

    if WORLD > 1:
        rank = tl.load(rank_ptr).to(tl.int64)
        grp = pos // 16
        owned = active & ((grp % WORLD) == rank)
        local_pos = (grp // WORLD) * 16 + (pos - grp * 16)
    else:
        owned = active
        local_pos = pos
    page_col = local_pos // PAGE_SIZE
    valid_col = owned & (page_col >= 0) & (page_col < MAX_PAGES)
    phys_page = tl.load(page_tables_ptr + b * pt_row_stride + page_col, mask=valid_col, other=-1).to(tl.int64)
    slot = tl.where(valid_col & (phys_page >= 0), phys_page * PAGE_SIZE + (local_pos % PAGE_SIZE), -1)
    tl.store(dst_slots_ptr + flat, slot)

    cols = tl.arange(0, BLOCK_D)
    d_mask = cols < DIM
    h = tl.load(
        src_hidden_ptr + b * src_hid_row_stride + j * src_hid_col_stride + cols,
        mask=active & d_mask,
        other=0.0,
    )
    tl.store(dst_hidden_ptr + flat * DIM + cols, tl.where(active, h, 0.0).to(tl.bfloat16), mask=d_mask)


@triton.jit
def _pack_absorb_packed_kernel(
    src_tokens_ptr,
    src_hidden_ptr,
    prev_hidden_ptr,
    row_ids_ptr,
    row_starts_ptr,
    start_positions_ptr,
    active_ptr,
    page_tables_ptr,
    dst_tokens_ptr,
    dst_hidden_ptr,
    dst_slots_ptr,
    rank_ptr,
    src_hid_row_stride,
    prev_hid_row_stride,
    pt_row_stride,
    BATCH: tl.constexpr,
    PACKED_TOKENS: tl.constexpr,
    MAX_TOKENS: tl.constexpr,
    DIM: tl.constexpr,
    MAX_PAGES: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    WORLD: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """Pack ragged multi-request lag-1 ``(token[t], hidden[t-1])`` pairs for MTP cache absorption."""
    t = tl.program_id(0).to(tl.int64)
    if t >= MAX_TOKENS:
        return
    in_packed = t < PACKED_TOKENS
    b = tl.load(row_ids_ptr + t, mask=in_packed, other=-1).to(tl.int64)
    valid_b = in_packed & (b >= 0) & (b < BATCH)
    safe_b = tl.where(valid_b, b, 0)
    lane_active = tl.load(active_ptr + safe_b, mask=valid_b, other=0) != 0
    row_start = tl.load(row_starts_ptr + safe_b, mask=valid_b, other=0).to(tl.int64)
    start_pos = tl.load(start_positions_ptr + safe_b, mask=valid_b, other=-1).to(tl.int64)
    local = t - row_start
    # Fresh prompts (start_pos == 0) have no predecessor at local == 0; continuing prompts pair with previous_hidden[b].
    emit = valid_b & lane_active & (start_pos >= 0) & (local >= 0) & ((local > 0) | (start_pos > 0))
    draft_pos = start_pos + local - 1

    tok = tl.load(src_tokens_ptr + t, mask=emit, other=0).to(tl.int64)
    tl.store(dst_tokens_ptr + t, tl.where(emit, tok, 0))

    if WORLD > 1:
        rank = tl.load(rank_ptr).to(tl.int64)
        grp = draft_pos // 16
        owned = emit & ((grp % WORLD) == rank)
        local_pos = (grp // WORLD) * 16 + (draft_pos - grp * 16)
    else:
        owned = emit
        local_pos = draft_pos
    page_col = local_pos // PAGE_SIZE
    valid_col = owned & (page_col >= 0) & (page_col < MAX_PAGES)
    safe_col = tl.where(valid_col, page_col, 0)
    phys_page = tl.load(page_tables_ptr + safe_b * pt_row_stride + safe_col, mask=valid_col, other=-1).to(tl.int64)
    slot = tl.where(valid_col & (phys_page >= 0), phys_page * PAGE_SIZE + (local_pos % PAGE_SIZE), -1)
    tl.store(dst_slots_ptr + t, slot)

    cols = tl.arange(0, BLOCK_D)
    d_mask = cols < DIM
    use_prev = emit & (local == 0)
    use_curr = emit & (local > 0)
    prev_h = tl.load(prev_hidden_ptr + safe_b * prev_hid_row_stride + cols, mask=use_prev & d_mask, other=0.0)
    curr_row = tl.where(use_curr, t - 1, 0)
    curr_h = tl.load(src_hidden_ptr + curr_row * src_hid_row_stride + cols, mask=use_curr & d_mask, other=0.0)
    h = tl.where(use_prev, prev_h, curr_h)
    tl.store(dst_hidden_ptr + t * DIM + cols, tl.where(emit, h, 0.0).to(tl.bfloat16), mask=d_mask)


# ---------------------------------------------------------------------------
# Cache pool and metadata containers
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class MTPPool:
    """Paged BF16 or block-128 FP8 KV cache and planar FP8 DSA index K cache for Mistral 5's MTP layer.

    Mistral 5's MTP drafter uses a single replicated KV head (``head_dim = 256``,
    ``page_size = 64``) and an FP8 DSA lightning indexer (``head_dim = 128``,
    planar 132 bytes per token: 128 FP8 bytes followed by a 4-byte FP32 upward
    power-of-two scale, 8,448 B per 64-token page). Total 64-token MTP draft
    page storage defaults to 73,984 B (65,536 B BF16 KV + 8,448 B DSA index)
    and supports opt-in block-128 E4M3FN KV with per-128 FP32 scales at
    42,240 B/page (33,792 B FP8 KV + scales + 8,448 B DSA index).
    """

    key_cache: torch.Tensor
    value_cache: torch.Tensor
    index_k_cache: torch.Tensor
    key_scales: torch.Tensor | None = None
    value_scales: torch.Tensor | None = None

    def __post_init__(self) -> None:
        if (
            self.key_cache.ndim != 4
            or self.value_cache.shape != self.key_cache.shape
            or self.key_cache.dtype not in (torch.bfloat16, torch.float8_e4m3fn)
            or self.value_cache.dtype != self.key_cache.dtype
            or not self.key_cache.is_contiguous()
            or not self.value_cache.is_contiguous()
        ):
            raise ValueError(
                "MTPPool requires contiguous BF16 or FP8 E4M3FN key_cache and value_cache "
                "with shape [num_pages, page_size, kv_heads, head_dim]"
            )
        num_pages, page_size, kv_heads, head_dim = self.key_cache.shape
        if kv_heads != 1:
            raise ValueError(f"Mistral 5 MTP Sparse MQA requires kv_heads=1, got {kv_heads}")
        if page_size != MTP_PAGE_SIZE:
            raise ValueError(f"MTPPool requires page_size={MTP_PAGE_SIZE}, got {page_size}")
        if (self.key_scales is None) != (self.value_scales is None):
            raise ValueError("MTPPool key_scales and value_scales must be provided together")
        if self.key_cache.dtype == torch.float8_e4m3fn:
            if self.key_scales is None or self.value_scales is None:
                raise ValueError("FP8 MTPPool requires contiguous float32 key_scales and value_scales")
            if head_dim % KV_SCALE_BLOCK_SIZE != 0:
                raise ValueError(
                    f"FP8 MTPPool requires head_dim divisible by {KV_SCALE_BLOCK_SIZE}, got {head_dim}"
                )
            expected_scale_shape = (num_pages, page_size, kv_heads, head_dim // KV_SCALE_BLOCK_SIZE)
            for scales, label in ((self.key_scales, "key_scales"), (self.value_scales, "value_scales")):
                if (
                    tuple(scales.shape) != expected_scale_shape
                    or scales.dtype != torch.float32
                    or not scales.is_contiguous()
                ):
                    raise ValueError(
                        f"MTPPool {label} must be contiguous float32 {expected_scale_shape}, "
                        f"got {scales.dtype} {tuple(scales.shape)}"
                    )
                if scales.device != self.key_cache.device:
                    raise ValueError("MTPPool tensors must reside on the same device")
        elif self.key_scales is not None or self.value_scales is not None:
            raise ValueError("BF16 MTPPool does not accept key_scales or value_scales")
        expected_idx_shape = (num_pages, page_size * MTP_INDEX_ROW_BYTES)
        if (
            tuple(self.index_k_cache.shape) != expected_idx_shape
            or self.index_k_cache.dtype != torch.uint8
            or not self.index_k_cache.is_contiguous()
        ):
            raise ValueError(
                f"MTPPool index_k_cache must be contiguous uint8 {expected_idx_shape}, "
                f"got {self.index_k_cache.dtype} {tuple(self.index_k_cache.shape)}"
            )
        if self.key_cache.device != self.value_cache.device or self.key_cache.device != self.index_k_cache.device:
            raise ValueError("MTPPool tensors must reside on the same device")

    @property
    def fp8_kv_cache(self) -> bool:
        return self.key_cache.dtype == torch.float8_e4m3fn

    @classmethod
    def bytes_per_page(
        cls,
        *,
        head_dim: int = 256,
        kv_heads: int = 1,
        page_size: int = MTP_PAGE_SIZE,
        index_head_dim: int = MTP_INDEX_HEAD_DIM,
        fp8_kv_cache: bool = False,
    ) -> int:
        """Return total KV + DSA index bytes per physical page."""
        if type(fp8_kv_cache) is not bool:
            raise TypeError(f"fp8_kv_cache must be a bool, got {fp8_kv_cache!r}")
        if fp8_kv_cache:
            if head_dim % KV_SCALE_BLOCK_SIZE != 0:
                raise ValueError(
                    f"FP8 MTPPool requires head_dim divisible by {KV_SCALE_BLOCK_SIZE}, got {head_dim}"
                )
            kv_bytes = 2 * page_size * kv_heads * head_dim
            scale_bytes = 2 * page_size * kv_heads * (head_dim // KV_SCALE_BLOCK_SIZE) * 4
        else:
            kv_bytes = 2 * page_size * kv_heads * head_dim * 2
            scale_bytes = 0
        idx_bytes = page_size * (index_head_dim + 4)
        return kv_bytes + scale_bytes + idx_bytes

    @classmethod
    def allocate(
        cls,
        num_pages: int,
        device: torch.device | str,
        *,
        head_dim: int = 256,
        kv_heads: int = 1,
        page_size: int = MTP_PAGE_SIZE,
        fp8_kv_cache: bool = False,
    ) -> MTPPool:
        """Allocate zero-initialized paged BF16 or block-128 FP8 KV and FP8 DSA index caches."""
        if type(num_pages) is not int or num_pages <= 0:
            raise ValueError(f"MTPPool requires positive integer num_pages, got {num_pages!r}")
        if type(fp8_kv_cache) is not bool:
            raise TypeError(f"fp8_kv_cache must be a bool, got {fp8_kv_cache!r}")
        dev = torch.device(device)
        if fp8_kv_cache:
            if head_dim % KV_SCALE_BLOCK_SIZE != 0:
                raise ValueError(
                    f"FP8 MTPPool requires head_dim divisible by {KV_SCALE_BLOCK_SIZE}, got {head_dim}"
                )
            key_cache = torch.zeros(
                (num_pages, page_size, kv_heads, head_dim), dtype=torch.float8_e4m3fn, device=dev
            )
            value_cache = torch.zeros(
                (num_pages, page_size, kv_heads, head_dim), dtype=torch.float8_e4m3fn, device=dev
            )
            scale_groups = head_dim // KV_SCALE_BLOCK_SIZE
            key_scales: torch.Tensor | None = torch.zeros(
                (num_pages, page_size, kv_heads, scale_groups), dtype=torch.float32, device=dev
            )
            value_scales: torch.Tensor | None = torch.zeros(
                (num_pages, page_size, kv_heads, scale_groups), dtype=torch.float32, device=dev
            )
        else:
            key_cache = torch.zeros((num_pages, page_size, kv_heads, head_dim), dtype=torch.bfloat16, device=dev)
            value_cache = torch.zeros((num_pages, page_size, kv_heads, head_dim), dtype=torch.bfloat16, device=dev)
            key_scales = None
            value_scales = None
        index_k_cache = torch.zeros((num_pages, page_size * MTP_INDEX_ROW_BYTES), dtype=torch.uint8, device=dev)
        return cls(
            key_cache=key_cache,
            value_cache=value_cache,
            index_k_cache=index_k_cache,
            key_scales=key_scales,
            value_scales=value_scales,
        )

    @classmethod
    def from_views(
        cls,
        key_cache: torch.Tensor,
        value_cache: torch.Tensor,
        index_k_cache: torch.Tensor,
        *,
        key_scales: torch.Tensor | None = None,
        value_scales: torch.Tensor | None = None,
    ) -> MTPPool:
        """Bind zero-copy MTP cache views owned by an external unified pool."""
        return cls(
            key_cache=key_cache,
            value_cache=value_cache,
            index_k_cache=index_k_cache,
            key_scales=key_scales,
            value_scales=value_scales,
        )

    @property
    def num_pages(self) -> int:
        return int(self.key_cache.shape[0])

    @property
    def page_size(self) -> int:
        return int(self.key_cache.shape[1])

    @property
    def head_dim(self) -> int:
        return int(self.key_cache.shape[3])

    @property
    def device(self) -> torch.device:
        return self.key_cache.device

    @property
    def nbytes(self) -> int:
        scale_bytes = (
            0
            if self.key_scales is None or self.value_scales is None
            else self.key_scales.nbytes + self.value_scales.nbytes
        )
        return self.key_cache.nbytes + self.value_cache.nbytes + scale_bytes + self.index_k_cache.nbytes

    def zero_(self) -> None:
        """Clear all KV, optional scale, and DSA index cache pages in place."""
        self.key_cache.zero_()
        self.value_cache.zero_()
        if self.key_scales is not None:
            self.key_scales.zero_()
        if self.value_scales is not None:
            self.value_scales.zero_()
        self.index_k_cache.zero_()


@dataclass(frozen=True)
class MTPMetadata:
    """Device-resident fixed-shape attention and indexer metadata for MTP calls."""

    positions: torch.Tensor
    slot_mapping: torch.Tensor
    page_table: torch.Tensor
    indexer_page_table: torch.Tensor
    cache_lengths: torch.Tensor
    request_ids: torch.Tensor

    @classmethod
    def allocate(
        cls,
        rows: int,
        max_pages: int,
        device: torch.device | str,
        *,
        batch: int | None = None,
    ) -> MTPMetadata:
        if rows <= 0 or max_pages <= 0:
            raise ValueError("MTPMetadata requires positive rows and max_pages")
        dev = torch.device(device)
        batch_rows = rows if batch is None else int(batch)
        page_table = torch.full((batch_rows, max_pages), -1, dtype=torch.int32, device=dev)
        indexer_page_table = (
            page_table
            if batch_rows == rows
            else (
                page_table[:1].expand(rows, max_pages)
                if batch_rows == 1
                else torch.full((rows, max_pages), -1, dtype=torch.int32, device=dev)
            )
        )
        request_ids = (
            torch.arange(rows, dtype=torch.int32, device=dev)
            if batch_rows == rows
            else torch.zeros((rows,), dtype=torch.int32, device=dev)
        )
        return cls(
            positions=torch.full((rows,), -1, dtype=torch.int64, device=dev),
            slot_mapping=torch.full((rows,), -1, dtype=torch.int64, device=dev),
            page_table=page_table,
            indexer_page_table=indexer_page_table,
            cache_lengths=torch.zeros((rows,), dtype=torch.int32, device=dev),
            request_ids=request_ids,
        )

    @property
    def shared_page_table(self) -> bool:
        return self.indexer_page_table.stride(0) == 0

    @classmethod
    def for_decode_batch(
        cls,
        positions: torch.Tensor,
        page_tables: torch.Tensor,
        *,
        active_mask: torch.Tensor | None = None,
        shards: ContextShards | None = None,
    ) -> MTPMetadata:
        """Construct decode metadata for a batch of single-token MTP queries."""
        if positions.ndim != 1 or page_tables.ndim != 2 or positions.shape[0] != page_tables.shape[0]:
            raise ValueError("positions [B] and page_tables [B, P] must share batch dimension")
        dev = positions.device
        batch, max_pages = (int(d) for d in page_tables.shape)
        pos = positions.to(dtype=torch.int64, device=dev).contiguous()
        if active_mask is not None:
            pos = torch.where(active_mask.to(device=dev, dtype=torch.bool), pos, torch.full_like(pos, -1))
        pt = page_tables.to(dtype=torch.int32, device=dev).contiguous()
        active = pos >= 0
        if shards is None:
            page_col = (pos // MTP_PAGE_SIZE).clamp(0, max_pages - 1)
            phys_page = pt.gather(1, page_col.unsqueeze(1)).squeeze(1).to(torch.int64)
            valid = active & (pos // MTP_PAGE_SIZE < max_pages) & (phys_page >= 0)
            slot_mapping = torch.where(
                valid, phys_page * MTP_PAGE_SIZE + (pos % MTP_PAGE_SIZE), torch.full_like(pos, -1)
            )
            cache_lengths = torch.where(
                valid, (pos + 1).to(torch.int32), torch.zeros(batch, dtype=torch.int32, device=dev)
            )
        else:
            page_col_raw = torch.div(pos.clamp(min=0), shards.page_tokens, rounding_mode="trunc")
            page_col = page_col_raw.clamp(0, max_pages - 1)
            phys_page = pt.gather(1, page_col.unsqueeze(1)).squeeze(1).to(torch.int64)
            valid = active & (page_col_raw < max_pages) & (phys_page >= 0)
            slot_mapping = shards.token_slots(torch.where(valid, pos, -1), pt)
            cache_lengths = torch.where(
                valid,
                shards.local_tokens(pos + 1).to(torch.int32),
                torch.zeros(batch, dtype=torch.int32, device=dev),
            )
        request_ids = torch.arange(batch, dtype=torch.int32, device=dev)
        return cls(
            positions=pos,
            slot_mapping=slot_mapping,
            page_table=pt,
            indexer_page_table=pt,
            cache_lengths=cache_lengths,
            request_ids=request_ids,
        )


@dataclass(frozen=True)
class MTPRolloutOutputs:
    """Outputs of a multi-step (default depth-3) MTP autoregressive rollout."""

    draft_tokens: torch.Tensor
    hidden_states: torch.Tensor
    logits: torch.Tensor | None = None


# ---------------------------------------------------------------------------
# Internal prepared execution lane (decode or prefill chunk)
# ---------------------------------------------------------------------------


def _select_qsa_splits(rows: int, kv_heads: int, selection_width: int) -> int:
    """Choose a legal power-of-two split count for BF16 QSA sparse MQA."""
    if rows > split_row_limit(kv_heads):
        return 1
    max_tiles = math.ceil(selection_width / 16)
    if rows <= 2:
        target = 32
    elif rows <= 32:
        target = 16
    else:
        target = 8
    splits = 1
    while splits * 2 <= target and splits * 2 <= max_tiles:
        splits *= 2
    return splits


def _ensure_clamped_relu2_experts(
    experts: PreparedExperts | RoutedMXFP4Weights | OffloadedLayerScales,
    config: Mistral5Config,
) -> PreparedExperts | OffloadedLayerScales:
    """Ensure routed experts are prepared with Mistral 5's clamped_relu2 activation."""
    from b12x.decode import Mistral5CompactMoEWeights

    if bool(getattr(experts, "_is_offloaded_layer_scales", False)) or isinstance(experts, Mistral5CompactMoEWeights):
        return experts
    clamp_scale = float(config.squared_relu_tanh_clamp_scale)
    if isinstance(experts, RoutedMXFP4Weights):
        count, local, half_latent = (int(d) for d in experts.w1_weight.shape)
        latent = half_latent * 2
        activation = fused_moe.ActivationSpec(
            mode=fused_moe.ActivationMode.A8,
            nonlinearity="clamped_relu2",
            io_dtype=torch.bfloat16,
            relu2_clamp_scale=clamp_scale,
        )
        plan = fused_moe.plan_weights(
            source=fused_moe.PackedSource(format="fp4_e8m0_k32", w13_layout="w13"),
            activation=activation,
            geometry=fused_moe.MoEGeometry(num_experts=count, hidden_size=latent, intermediate_size=local),
        )
        ones = torch.ones((count,), dtype=torch.float32, device=experts.w1_weight.device)
        packed = fused_moe.PackedWeights(
            w13=experts.w1_weight,
            w2=experts.w2_weight,
            w13_block_scales=experts.w1_scale,
            w2_block_scales=experts.w2_scale,
            w13_global_scales=ones,
            w2_global_scales=ones,
        )
        return prepare_experts_weights(plan=plan, weights=packed)

    act = experts.plan.activation
    if act.nonlinearity != "clamped_relu2" or not math.isclose(
        float(act.relu2_clamp_scale or 0.0), clamp_scale, rel_tol=0.0, abs_tol=1e-6
    ):
        raise ValueError(
            f"Mistral 5 MTP routed experts require nonlinearity='clamped_relu2' with "
            f"relu2_clamp_scale={clamp_scale}, got nonlinearity={act.nonlinearity!r}, "
            f"relu2_clamp_scale={act.relu2_clamp_scale!r}"
        )
    return experts


def _accepts_out_keyword(fn: Callable[..., object] | None) -> bool:
    """Return True when ``fn`` accepts an explicit ``out`` keyword argument."""
    if not callable(fn):
        return False
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False
    out_param = params.get("out")
    if out_param is not None and out_param.kind in (
        inspect.Parameter.POSITIONAL_OR_KEYWORD,
        inspect.Parameter.KEYWORD_ONLY,
    ):
        return True
    return any(param.kind is inspect.Parameter.VAR_KEYWORD for param in params.values())


def _slice_kv_proj_weight(qkv_proj, q_size: int, kv_size: int):
    """Return a zero-copy ``[K; V]`` row slice of ``qkv_proj``, or ``None`` if unsupported."""
    if q_size < 0 or kv_size <= 0:
        return None
    return slice_linear_weight_rows(qkv_proj, q_size, q_size + 2 * kv_size)


def _contiguous_kv_view(buf: torch.Tensor, rows: int, width: int) -> torch.Tensor:
    """Return an offset-zero contiguous ``[rows, width]`` view aliasing ``buf``."""
    if buf.ndim != 2 or int(buf.shape[0]) != rows or not buf.is_contiguous():
        raise ValueError(
            f"MTP cache-write qkv buffer must be contiguous [{rows}, >= {width}], "
            f"got shape={tuple(buf.shape)} contiguous={buf.is_contiguous()}"
        )
    if int(buf.shape[1]) < width:
        raise ValueError(
            f"MTP cache-write qkv buffer width {int(buf.shape[1])} is smaller than required width {width}"
        )
    if int(buf.shape[1]) == width:
        return buf
    return buf.view(-1)[: rows * width].view(rows, width)


@dataclass(frozen=True)
class _MTPCacheWriteBuffers:
    """Contiguous scratch tensors backing one or more serialized MTP cache-write lanes."""

    token_ids: torch.Tensor
    input_hidden: torch.Tensor
    embedded: torch.Tensor
    fused_in: torch.Tensor
    local_residual: torch.Tensor
    residual: torch.Tensor
    normed: torch.Tensor
    qkv: torch.Tensor
    kw_idx: torch.Tensor | None
    slot_mapping: torch.Tensor | None
    local_state_rows: torch.Tensor | None = None
    local_positions: torch.Tensor | None = None

    def rows(self, count: int) -> _MTPCacheWriteBuffers:
        """Return offset-zero contiguous prefix views covering ``count`` token rows."""
        capacity = int(self.token_ids.shape[0])
        if type(count) is not int or not 0 < count <= capacity:
            raise ValueError(f"MTP cache-write slice count {count!r} must lie in [1, {capacity}]")
        residual = self.residual[:count]
        local_residual = residual if self.local_residual is self.residual else self.local_residual[:count]
        return _MTPCacheWriteBuffers(
            token_ids=self.token_ids[:count],
            input_hidden=self.input_hidden[:count],
            embedded=self.embedded[:count],
            fused_in=self.fused_in[:count],
            local_residual=local_residual,
            residual=residual,
            normed=self.normed[:count],
            qkv=self.qkv[:count],
            kw_idx=None if self.kw_idx is None else self.kw_idx[:count],
            slot_mapping=None if self.slot_mapping is None else self.slot_mapping[:count],
            local_state_rows=None if self.local_state_rows is None else self.local_state_rows[:count],
            local_positions=None if self.local_positions is None else self.local_positions[:count],
        )


class _MTPCacheWriteLane:
    """Fixed-capacity cache-write MTP lane for paged KV+DSA or local ring-buffer absorption."""

    def __init__(
        self,
        *,
        rows: int,
        config: Mistral5Config,
        mtp_cfg: MTPConfig,
        dsa_cfg: DSAConfig,
        weights: MTPWeights,
        tok_embeddings: torch.Tensor,
        pool: MTPPool | LocalMTPPool,
        shard: TensorParallelShard,
        session: PreparationSession,
        workspace: ScratchArena,
        all_reduce: Callable[..., torch.Tensor] | None,
        activation_mode: str,
        name: str,
        slot_mapping: torch.Tensor | None = None,
        buffers: _MTPCacheWriteBuffers | None = None,
        kv_only: bool = True,
    ) -> None:
        is_local = isinstance(pool, LocalMTPPool)
        if is_local:
            if dsa_cfg.fp8_kv_cache:
                raise ValueError(
                    "_MTPCacheWriteLane does not support FP8 MTP KV caching with LocalMTPPool"
                )
            fp8_kv_cache = False
        else:
            if not isinstance(pool, MTPPool):
                raise TypeError(
                    f"_MTPCacheWriteLane requires MTPPool or LocalMTPPool, got {type(pool).__name__}"
                )
            if pool.fp8_kv_cache != dsa_cfg.fp8_kv_cache:
                raise ValueError(
                    f"_MTPCacheWriteLane pool fp8_kv_cache={pool.fp8_kv_cache} does not match "
                    f"DSA config fp8_kv_cache={dsa_cfg.fp8_kv_cache}"
                )
            fp8_kv_cache = pool.fp8_kv_cache
        self.rows = rows
        self.config = config
        self.mtp_cfg = mtp_cfg
        self.dsa_cfg = dsa_cfg
        self.weights = weights
        self.pool = pool
        self.is_local = is_local
        self.fp8_kv_cache = fp8_kv_cache
        self.shard = shard
        self.all_reduce = all_reduce
        self._reduce_accepts_out = all_reduce is not None and _accepts_out_keyword(all_reduce)
        self._use_disjoint_reduce = shard.world_size > 1 and self._reduce_accepts_out

        device = pool.device
        dim = config.dim
        head_dim = config.head_dim
        local_q_heads = weights.attention.local_q_heads
        q_size = weights.attention.q_size
        kv_size = weights.attention.kv_size
        kv_width = 2 * kv_size
        qkv_width = q_size + kv_width
        sliced_kv = _slice_kv_proj_weight(weights.attention.qkv_proj, q_size, kv_size) if kv_only else None
        self._kv_only_proj = sliced_kv is not None
        proj_weight = sliced_kv if self._kv_only_proj else weights.attention.qkv_proj
        proj_width = kv_width if self._kv_only_proj else qkv_width
        write_kv_q_offset = 0 if self._kv_only_proj else q_size
        col_start, col_end = shard.partition(2 * dim, alignment=32)
        local_fused_dim = col_end - col_start
        idx_heads = dsa_cfg.n_heads
        idx_dim = dsa_cfg.head_dim
        if not self.is_local:
            assert weights.attention.indexer is not None

        self.dim = dim
        self.head_dim = head_dim
        self.local_q_heads = local_q_heads
        self.q_size = q_size
        self.kv_size = kv_size
        self.col_start = col_start
        self.col_end = col_end
        self.apply_megatron_norm = mtp_cfg.norm_strategy == "megatron"

        if buffers is None:
            residual = torch.zeros((rows, dim), dtype=torch.bfloat16, device=device)
            local_residual = (
                torch.zeros((rows, dim), dtype=torch.bfloat16, device=device)
                if self._use_disjoint_reduce
                else residual
            )
            buffers = _MTPCacheWriteBuffers(
                token_ids=torch.zeros((rows,), dtype=torch.int64, device=device),
                input_hidden=torch.zeros((rows, dim), dtype=torch.bfloat16, device=device),
                embedded=torch.zeros((rows, dim), dtype=torch.bfloat16, device=device),
                fused_in=torch.zeros((rows, local_fused_dim), dtype=torch.bfloat16, device=device),
                local_residual=local_residual,
                residual=residual,
                normed=torch.zeros((rows, dim), dtype=torch.bfloat16, device=device),
                qkv=torch.zeros((rows, proj_width), dtype=torch.bfloat16, device=device),
                kw_idx=None if self.is_local else torch.zeros((rows, idx_dim + idx_heads), dtype=torch.bfloat16, device=device),
                slot_mapping=(
                    None
                    if self.is_local
                    else (
                        torch.full((rows,), -1, dtype=torch.int64, device=device)
                        if slot_mapping is None
                        else slot_mapping
                    )
                ),
                local_state_rows=torch.zeros((rows,), dtype=torch.int64, device=device) if self.is_local else None,
                local_positions=torch.full((rows,), -1, dtype=torch.int64, device=device) if self.is_local else None,
            )
            qkv_buf = buffers.qkv
        else:
            if int(buffers.token_ids.shape[0]) != rows:
                raise ValueError(
                    f"MTP cache-write buffers have {int(buffers.token_ids.shape[0])} rows, expected {rows}"
                )
            if self._use_disjoint_reduce and buffers.local_residual.data_ptr() == buffers.residual.data_ptr():
                raise ValueError("disjoint TP all-reduce requires distinct local_residual and residual storage")
            if self._kv_only_proj:
                qkv_buf = _contiguous_kv_view(buffers.qkv, rows, proj_width)
            else:
                if tuple(buffers.qkv.shape) != (rows, proj_width) or not buffers.qkv.is_contiguous():
                    raise ValueError(
                        f"MTP cache-write qkv buffer must be contiguous {(rows, proj_width)}, "
                        f"got {tuple(buffers.qkv.shape)}"
                    )
                qkv_buf = buffers.qkv

        self._cache_write_buffers = buffers
        self.token_ids = buffers.token_ids
        self.input_hidden = buffers.input_hidden
        self.embedded = buffers.embedded
        self.fused_in = buffers.fused_in
        self.local_residual = buffers.local_residual
        self.residual = buffers.residual
        self.normed = buffers.normed
        self.qkv = qkv_buf
        self.kw_idx = buffers.kw_idx
        self.slot_mapping = buffers.slot_mapping
        self.local_state_rows = buffers.local_state_rows
        self.local_positions = buffers.local_positions
        if not self.is_local:
            assert isinstance(pool, MTPPool)
            self._index_k_fp8: torch.Tensor | None = pool.index_k_cache.view(torch.float8_e4m3fn)
            self._index_k_f32: torch.Tensor | None = pool.index_k_cache.view(torch.float32)
        else:
            self._index_k_fp8 = None
            self._index_k_f32 = None

        self.embedding = PreparedEmbedding(
            tok_embeddings, self.token_ids, self.embedded, session=session, name=f"{name}.embed"
        )
        self.mtp_linear = prepare_projection(
            self.fused_in,
            weights.linear,
            self.local_residual,
            session=session,
            name=f"{name}.mtp_linear",
            workspace=workspace,
            activation_mode=activation_mode,
        )
        self.qkv_proj = prepare_projection(
            self.normed,
            proj_weight,
            self.qkv,
            session=session,
            name=f"{name}.kv" if self._kv_only_proj else f"{name}.qkv",
            workspace=workspace,
            activation_mode=activation_mode,
        )
        if not self.is_local:
            assert weights.attention.indexer is not None and self.kw_idx is not None
            self.idx_wk_weights: UnquantizedProjection | None = UnquantizedProjection(
                self.normed,
                weights.attention.indexer.wk_weights_proj,
                self.kw_idx,
                session=session,
                name=f"{name}.idx_wk_weights",
            )
        else:
            self.idx_wk_weights = None

        dim_block = triton.next_power_of_2(dim)
        head_block = triton.next_power_of_2(head_dim)
        self._head_block = head_block
        dummy_norm = weights.norm_e if weights.norm_e is not None else weights.norm
        dummy_norm_h = weights.norm_h if weights.norm_h is not None else weights.norm
        self._dummy_norm_e = dummy_norm
        self._dummy_norm_h = dummy_norm_h

        self._megatron_opts = dict(
            DIM=dim,
            COL_START=col_start,
            COL_END=col_end,
            EPS=config.norm_eps,
            APPLY_NORM=self.apply_megatron_norm,
            BLOCK=dim_block,
            num_warps=8,
        )
        self._megatron_prog = prepare_triton(
            _megatron_norm_concat_kernel,
            (
                self.embedded,
                self.input_hidden,
                dummy_norm,
                dummy_norm_h,
                self.fused_in,
                self.embedded.stride(0),
                self.input_hidden.stride(0),
                self.fused_in.stride(0),
            ),
            (rows, 1, 1),
            **self._megatron_opts,
        ).compiled

        self._rms_dim_opts = dict(DIM=dim, EPS=config.norm_eps, BLOCK=dim_block, num_warps=8)
        self._rms_dim_prog = prepare_triton(
            _rms_norm_kernel,
            (self.residual, weights.attention_norm, self.normed, self.residual.stride(0), self.normed.stride(0)),
            (rows, 1, 1),
            **self._rms_dim_opts,
        ).compiled

        self._write_kv_q_offset = write_kv_q_offset
        if self.is_local:
            assert isinstance(pool, LocalMTPPool)
            assert self.local_state_rows is not None and self.local_positions is not None
            self._write_local_ring_opts, self._write_local_ring_prog = self._prepare_kv_write(
                self.qkv, write_kv_q_offset, session=session, name=f"{name}.fp8_kv_write"
            )
            self._write_kv_opts = None
            self._write_kv_prog = None
            self._dsa_k_prog = None
        else:
            assert isinstance(pool, MTPPool)
            assert self.slot_mapping is not None and self.kw_idx is not None
            assert weights.attention.indexer is not None
            assert self._index_k_fp8 is not None and self._index_k_f32 is not None
            total_slots = int(pool.num_pages * MTP_PAGE_SIZE)
            self._write_kv_opts, self._write_kv_prog = self._prepare_kv_write(
                self.qkv, write_kv_q_offset, session=session, name=f"{name}.fp8_kv_write"
            )

            self._dsa_k_opts = dict(
                INDEX_DIM=idx_dim,
                PAGE_SIZE=MTP_PAGE_SIZE,
                NORM_EPS=dsa_cfg.norm_eps,
                AMAX_FLOOR=MTP_DSA_AMAX_FLOOR,
                FP8_MAX=_FP8_E4M3_MAX,
                num_warps=4,
            )
            self._dsa_k_prog = prepare_triton(
                _dsa_k_norm_quant_write_kernel,
                (
                    self.kw_idx,
                    weights.attention.indexer.k_norm_weight,
                    weights.attention.indexer.k_norm_bias,
                    self.slot_mapping,
                    self._index_k_fp8,
                    self._index_k_f32,
                    self.kw_idx.stride(0),
                    total_slots,
                ),
                (rows, 1, 1),
                **self._dsa_k_opts,
            ).compiled
            self._write_local_ring_opts = None
            self._write_local_ring_prog = None

    def cache_write_buffers(self) -> _MTPCacheWriteBuffers:
        """Return the cache-write scratch buffers backing this lane."""
        return self._cache_write_buffers

    def rebind_pool(self, pool: MTPPool | LocalMTPPool) -> None:
        """Bind replacement paged KV+DSA or local ring-buffer pool views."""
        if not isinstance(pool, (MTPPool, LocalMTPPool)) or isinstance(pool, LocalMTPPool) != self.is_local:
            expected = "LocalMTPPool" if self.is_local else "MTPPool"
            raise TypeError(f"rebind_pool requires {expected}, got {type(pool).__name__}")
        if pool.device != self.pool.device:
            raise ValueError(f"rebind_pool device {pool.device} != lane device {self.pool.device}")
        if self.is_local:
            assert isinstance(pool, LocalMTPPool) and isinstance(self.pool, LocalMTPPool)
            if pool.window_size != self.pool.window_size:
                raise ValueError(
                    f"rebind_pool window_size {pool.window_size} != prepared window_size {self.pool.window_size}"
                )
        else:
            assert isinstance(pool, MTPPool)
            if pool.fp8_kv_cache != self.fp8_kv_cache:
                raise ValueError(
                    f"Cannot rebind MTP lane prepared for fp8_kv_cache={self.fp8_kv_cache} "
                    f"to a pool with fp8_kv_cache={pool.fp8_kv_cache}"
                )
            if pool.head_dim != self.head_dim:
                raise ValueError("Replacement MTPPool must match lane head_dim")
        self.pool = pool
        if isinstance(pool, MTPPool):
            self._index_k_fp8 = pool.index_k_cache.view(torch.float8_e4m3fn)
            self._index_k_f32 = pool.index_k_cache.view(torch.float32)

    def _reduce(self, src: torch.Tensor, dst: torch.Tensor) -> None:
        if self.shard.world_size > 1:
            assert self.all_reduce is not None
            if self._reduce_accepts_out:
                reduced = self.all_reduce(src, out=dst)
            else:
                reduced = self.all_reduce(src)
            if reduced is not dst:
                dst.copy_(reduced)

    def disposable_tensors(self) -> list[torch.Tensor]:
        """Return disposable CUDA scratch buffers overwritten on every cache-write call."""
        tensors = (
            self.token_ids,
            self.input_hidden,
            self.embedded,
            self.fused_in,
            self.local_residual,
            self.residual,
            self.normed,
            self.qkv,
            self.kw_idx,
            self.slot_mapping,
            self.local_state_rows,
            self.local_positions,
        )
        seen: set[int] = set()
        result: list[torch.Tensor] = []
        for t in tensors:
            if isinstance(t, torch.Tensor) and t.is_cuda and id(t) not in seen:
                seen.add(id(t))
                result.append(t)
        return result

    def _run_prologue_to_residual(self) -> None:
        """Compute embedding + Megatron norm/concat + mtp_linear + TP AllReduce into ``self.residual``."""
        self.embedding(self.token_ids)
        launch_triton(
            _megatron_norm_concat_kernel,
            self._megatron_prog,
            (
                self.embedded,
                self.input_hidden,
                self._dummy_norm_e,
                self._dummy_norm_h,
                self.fused_in,
                self.embedded.stride(0),
                self.input_hidden.stride(0),
                self.fused_in.stride(0),
            ),
            (self.rows, 1, 1),
            **self._megatron_opts,
        )
        self.mtp_linear(self.fused_in)
        self._reduce(self.local_residual, self.residual)

    def _prepare_kv_write(
        self,
        qkv_buf: torch.Tensor,
        q_size_offset: int,
        *,
        session: PreparationSession | None = None,
        name: str | None = None,
    ) -> tuple[dict[str, object], object]:
        if self.is_local:
            assert isinstance(self.pool, LocalMTPPool)
            assert self.local_state_rows is not None and self.local_positions is not None
            opts = dict(
                Q_SIZE=q_size_offset,
                HEAD_DIM=self.head_dim,
                WINDOW_SIZE=self.pool.window_size,
                BLOCK_D=self._head_block,
                num_warps=4,
            )
            prog = prepare_triton(
                _write_local_ring_kv_kernel,
                (
                    qkv_buf,
                    self.local_state_rows,
                    self.local_positions,
                    self.pool.local_k,
                    self.pool.local_v,
                    qkv_buf.stride(0),
                    self.pool.local_k.stride(0),
                    self.pool.local_k.stride(1),
                ),
                (self.rows, 1, 1),
                **opts,
            ).compiled
            return opts, prog

        assert isinstance(self.pool, MTPPool)
        assert self.slot_mapping is not None
        if self.fp8_kv_cache:
            k_view = qkv_buf[:, q_size_offset : q_size_offset + self.kv_size].view(self.rows, 1, self.head_dim)
            v_view = qkv_buf[:, q_size_offset + self.kv_size : q_size_offset + 2 * self.kv_size].view(
                self.rows, 1, self.head_dim
            )
            if session is not None:
                fp8_kv_plan = _fp8_kv_write_plan(
                    k_view, v_view, self.pool, self.slot_mapping, device=self.pool.device
                )
                declare(
                    session,
                    (
                        fp8_kv_plan.request(
                            name=name or "mtp.fp8_kv_write",
                            prepare_call=lambda _st: PreparedCall(run=lambda: None, output=self.pool.key_cache),
                        ),
                    ),
                )
            return dict(Q_SIZE=q_size_offset), None

        opts = dict(
            Q_SIZE=q_size_offset,
            HEAD_DIM=self.head_dim,
            PAGE_SIZE=MTP_PAGE_SIZE,
            BLOCK_D=self._head_block,
            num_warps=4,
        )
        prog = prepare_triton(
            _write_bf16_kv_kernel,
            (
                qkv_buf,
                self.slot_mapping,
                self.pool.key_cache,
                self.pool.value_cache,
                qkv_buf.stride(0),
                int(self.pool.num_pages * MTP_PAGE_SIZE),
            ),
            (self.rows, 1, 1),
            **opts,
        ).compiled
        return opts, prog

    def _run_cache_write_with(
        self,
        proj: Callable[[torch.Tensor], object],
        qkv_buf: torch.Tensor,
        write_kv_prog: object,
        write_kv_opts: dict[str, object],
    ) -> None:
        self._run_prologue_to_residual()

        # Pre-attention RMSNorm.
        launch_triton(
            _rms_norm_kernel,
            self._rms_dim_prog,
            (
                self.residual,
                self.weights.attention_norm,
                self.normed,
                self.residual.stride(0),
                self.normed.stride(0),
            ),
            (self.rows, 1, 1),
            **self._rms_dim_opts,
        )

        # QKV (or sliced [K; V]) projection and KV cache write (local ring, paged BF16, or paged block-128 FP8).
        proj(self.normed)
        if self.is_local:
            assert isinstance(self.pool, LocalMTPPool)
            assert self.local_state_rows is not None and self.local_positions is not None
            launch_triton(
                _write_local_ring_kv_kernel,
                write_kv_prog,
                (
                    qkv_buf,
                    self.local_state_rows,
                    self.local_positions,
                    self.pool.local_k,
                    self.pool.local_v,
                    qkv_buf.stride(0),
                    self.pool.local_k.stride(0),
                    self.pool.local_k.stride(1),
                ),
                (self.rows, 1, 1),
                **write_kv_opts,
            )
            return

        self._write_paged_kv_and_index_k(qkv_buf, write_kv_prog, write_kv_opts)

    def _write_paged_kv_and_index_k(
        self,
        qkv_buf: torch.Tensor | None = None,
        write_kv_prog: object | None = None,
        write_kv_opts: dict[str, object] | None = None,
    ) -> None:
        """Write projected KV and the DSA index key to the same paged slots."""
        assert isinstance(self.pool, MTPPool)
        assert self.slot_mapping is not None and self.kw_idx is not None and self.idx_wk_weights is not None
        assert self._index_k_fp8 is not None and self._index_k_f32 is not None
        buf = self.qkv if qkv_buf is None else qkv_buf
        opts = self._write_kv_opts if write_kv_opts is None else write_kv_opts
        prog = self._write_kv_prog if write_kv_prog is None else write_kv_prog
        total_slots = int(self.pool.num_pages * MTP_PAGE_SIZE)
        if self.fp8_kv_cache:
            assert self.pool.key_scales is not None and self.pool.value_scales is not None
            q_offset = int(opts["Q_SIZE"]) if opts is not None and "Q_SIZE" in opts else self._write_kv_q_offset
            k_view = buf[:, q_offset : q_offset + self.kv_size].view(self.rows, 1, self.head_dim)
            v_view = buf[:, q_offset + self.kv_size : q_offset + 2 * self.kv_size].view(self.rows, 1, self.head_dim)
            write_fp8_block128_kv(
                k_view,
                v_view,
                self.pool.key_cache,
                self.pool.value_cache,
                self.pool.key_scales,
                self.pool.value_scales,
                self.slot_mapping,
            )
        else:
            assert opts is not None
            launch_triton(
                _write_bf16_kv_kernel,
                prog,
                (
                    buf,
                    self.slot_mapping,
                    self.pool.key_cache,
                    self.pool.value_cache,
                    buf.stride(0),
                    total_slots,
                ),
                (self.rows, 1, 1),
                **opts,
            )

        # Indexer K + weights projection and planar FP8 index K write.
        self.idx_wk_weights(self.normed)
        assert self.weights.attention.indexer is not None
        launch_triton(
            _dsa_k_norm_quant_write_kernel,
            self._dsa_k_prog,
            (
                self.kw_idx,
                self.weights.attention.indexer.k_norm_weight,
                self.weights.attention.indexer.k_norm_bias,
                self.slot_mapping,
                self._index_k_fp8,
                self._index_k_f32,
                self.kw_idx.stride(0),
                total_slots,
            ),
            (self.rows, 1, 1),
            **self._dsa_k_opts,
        )

    def run_cache_write(self) -> None:
        """Populate MTP KV (and DSA index K for paged mode) for the bound lane inputs (no GlobalKVTap)."""
        if self.is_local:
            assert self._write_local_ring_prog is not None and self._write_local_ring_opts is not None
            self._run_cache_write_with(
                self.qkv_proj, self.qkv, self._write_local_ring_prog, self._write_local_ring_opts
            )
        else:
            assert self._write_kv_opts is not None and (self.fp8_kv_cache or self._write_kv_prog is not None)
            self._run_cache_write_with(self.qkv_proj, self.qkv, self._write_kv_prog, self._write_kv_opts)


def _lm_head_out_features(lm_head: object) -> int:
    """Return local vocabulary row count for a BF16 tensor or packed b12x vocabulary head."""
    if isinstance(lm_head, torch.Tensor):
        return int(lm_head.shape[0])
    out_features = getattr(lm_head, "out_features", None)
    if isinstance(out_features, int):
        return out_features
    raise TypeError(f"unsupported MTP lm_head weight type: {type(lm_head).__name__}")


def _lm_head_device(lm_head: object) -> torch.device:
    """Return device for a BF16 tensor or packed b12x vocabulary head."""
    if isinstance(lm_head, torch.Tensor):
        return lm_head.device
    packed_dense = getattr(lm_head, "packed_dense", None)
    if isinstance(packed_dense, torch.Tensor):
        return packed_dense.device
    values = getattr(lm_head, "values", None)
    if isinstance(values, torch.Tensor):
        return values.device
    inner = getattr(lm_head, "weight", None)
    inner_values = None if inner is None else getattr(inner, "values", None)
    if isinstance(inner_values, torch.Tensor):
        return inner_values.device
    raise TypeError(f"unsupported MTP lm_head weight type: {type(lm_head).__name__}")


class _MTPLane(_MTPCacheWriteLane):
    """Fixed-capacity prepared MTP execution lane (decode batch or prefill chunk)."""

    def __init__(
        self,
        *,
        rows: int,
        mode: str,
        max_pages: int,
        config: Mistral5Config,
        mtp_cfg: MTPConfig,
        dsa_cfg: DSAConfig,
        weights: MTPWeights,
        prepared_experts: PreparedExperts,
        tok_embeddings: torch.Tensor,
        lm_head: object | None,
        pool: MTPPool | LocalMTPPool,
        donor_kv: SparseMQACacheView | None = None,
        shard: TensorParallelShard,
        session: PreparationSession,
        workspace: ScratchArena,
        all_reduce: Callable[..., torch.Tensor] | None,
        activation_mode: str,
        name: str,
        context: ContextParallel | None = None,
        fuse_moe_all_reduce: bool = False,
        moe_workspace: ScratchArena | None = None,
        runtime=None,
        local_sync_pool: dict[tuple, torch.Tensor] | None = None,
    ) -> None:
        self.mode = mode
        self.max_pages = max_pages
        self.context = context
        device = pool.device
        self.is_local = isinstance(pool, LocalMTPPool)
        self.metadata: MTPMetadata | None = (
            None
            if self.is_local
            else MTPMetadata.allocate(rows, max_pages, device, batch=rows if mode == "decode" else 1)
        )
        super().__init__(
            rows=rows,
            config=config,
            mtp_cfg=mtp_cfg,
            dsa_cfg=dsa_cfg,
            weights=weights,
            tok_embeddings=tok_embeddings,
            pool=pool,
            shard=shard,
            session=session,
            workspace=workspace,
            all_reduce=all_reduce,
            activation_mode=activation_mode,
            name=name,
            slot_mapping=None if self.metadata is None else self.metadata.slot_mapping,
            kv_only=False,
        )

        # Prefill _MTPLane also serves cache-only absorb calls when no smaller absorb lane matches.
        # Alias the leading [rows, 2 * kv_size] elements of self.qkv so cache-only writes skip Q
        # without allocating additional weight or scratch storage; decode lanes only call run_full().
        sliced_kv = (
            _slice_kv_proj_weight(weights.attention.qkv_proj, weights.attention.q_size, weights.attention.kv_size)
            if mode == "prefill"
            else None
        )
        if sliced_kv is not None:
            kv_width = 2 * weights.attention.kv_size
            self._kv_only_buf: torch.Tensor | None = _contiguous_kv_view(self.qkv, rows, kv_width)
            self._kv_only_cache_proj: object | None = prepare_projection(
                self.normed,
                sliced_kv,
                self._kv_only_buf,
                session=session,
                name=f"{name}.kv",
                workspace=workspace,
                activation_mode=activation_mode,
            )
            self._write_kv_only_opts, self._write_kv_only_prog = self._prepare_kv_write(
                self._kv_only_buf, 0, session=session, name=f"{name}.kv.fp8_kv_write"
            )
        else:
            self._kv_only_buf = None
            self._kv_only_cache_proj = None
            self._write_kv_only_opts = None
            self._write_kv_only_prog = None

        dim = config.dim
        head_dim = config.head_dim
        local_q_heads = weights.attention.local_q_heads
        q_size = weights.attention.q_size
        moe_cfg = config.moe
        latent_dim = moe_cfg.expert_latent_dim
        shared_inter = weights.ffn.shared_experts.w1.shape[0] if isinstance(
            weights.ffn.shared_experts.w1, torch.Tensor
        ) else int(weights.ffn.shared_experts.w1.out_features)
        idx_heads = dsa_cfg.n_heads
        idx_dim = dsa_cfg.head_dim
        topk = dsa_cfg.topk
        if not self.is_local:
            assert weights.attention.indexer is not None
        assert isinstance(weights.ffn, LatentMoEWeights)

        self.softmax_scale = head_dim**-0.5
        self.direct_kv_warps = 2
        total_q_heads = config.n_heads

        self.shortcut_in = (
            torch.zeros((rows, dim), dtype=torch.bfloat16, device=device)
            if mtp_cfg.shortcut_moe
            else self.normed
        )
        self.attn_heads_out = torch.zeros((rows, local_q_heads, head_dim), dtype=torch.bfloat16, device=device)
        self.attn_out = torch.zeros((rows, dim), dtype=torch.bfloat16, device=device)
        self.local_attn_out = (
            torch.zeros((rows, dim), dtype=torch.bfloat16, device=device)
            if self._use_disjoint_reduce
            else self.attn_out
        )

        gkv_weights = getattr(weights, "global_kv_tap", None)
        if gkv_weights is not None:
            if not mtp_cfg.shortcut_moe:
                raise ValueError("GlobalKVTap requires shortcut_moe=True MTP architecture")
            if context is not None:
                raise ValueError("GlobalKVTap requires replicated KV caches (context_parallel must be disabled)")
            if donor_kv is None:
                raise ValueError("GlobalKVTap weights require Block 22 donor_kv cache view")
            self.global_kv_tap: PreparedMistral5GlobalKVTap | None = PreparedMistral5GlobalKVTap(
                rows=rows,
                max_pages=max_pages,
                weights=gkv_weights,
                donor_kv=donor_kv,
                norm_eps=config.norm_eps,
                session=session,
                name=f"{name}.global_kv_tap",
            )
        else:
            self.global_kv_tap = None

        if self.is_local:
            self._fuse_idx_wq_b_mxfp8 = False
            self.q_contig: torch.Tensor | None = None
            self.q_idx_in: torch.Tensor | None = None
            self.q_idx_mx: MXFP8Activation | None = None
            self.q_idx: torch.Tensor | None = None
            self.q_idx_fp8: torch.Tensor | None = None
            self.query_weights: torch.Tensor | None = None
            self.selected_positions: torch.Tensor | None = None
            self.splits = 1
            self.partial_output: torch.Tensor | None = None
            self.partial_lse: torch.Tensor | None = None
            self.selected_scores: torch.Tensor | None = None
            self.packed_scores: torch.Tensor | None = None
            self.gathered_scores: torch.Tensor | None = None
            self.merge_gate: torch.Tensor | None = None
            self.q_gathered: torch.Tensor | None = None
            self.attn_partial_out: torch.Tensor | None = None
            self.attn_lse: torch.Tensor | None = None
            self.local_query_positions: torch.Tensor | None = None
            self.exchange_send: torch.Tensor | None = None
            self.exchange_received: torch.Tensor | None = None
            self.draft_k: torch.Tensor | None = torch.zeros(
                (rows, MAX_LOCAL_DRAFT_DEPTH, head_dim), dtype=torch.bfloat16, device=device
            )
            self.draft_v: torch.Tensor | None = torch.zeros(
                (rows, MAX_LOCAL_DRAFT_DEPTH, head_dim), dtype=torch.bfloat16, device=device
            )
            self.local_decode_state_rows: torch.Tensor | None = torch.zeros((rows,), dtype=torch.int64, device=device)
            self.local_decode_committed_lens: torch.Tensor | None = torch.zeros((rows,), dtype=torch.int32, device=device)
            self.local_decode_positions: torch.Tensor | None = torch.full((rows,), -1, dtype=torch.int64, device=device)
        else:
            assert weights.attention.indexer is not None
            self._fuse_idx_wq_b_mxfp8 = (
                workspace is not None
                and weight_supports_fused_mxfp8(weights.attention.indexer.wq_b, device, dim)
                and uses_quantized_dense_activation(
                    rows,
                    activation_mode=activation_mode,
                    session=session,
                    device=device,
                )
            )
            self.q_contig = torch.zeros((rows, local_q_heads, head_dim), dtype=torch.bfloat16, device=device)
            self.q_idx_in = (
                None if self._fuse_idx_wq_b_mxfp8 else torch.zeros((rows, dim), dtype=torch.bfloat16, device=device)
            )
            self.q_idx_mx = (
                allocate_mxfp8_activation(rows, dim, device) if self._fuse_idx_wq_b_mxfp8 else None
            )
            self.q_idx = torch.zeros((rows, idx_heads * idx_dim), dtype=torch.bfloat16, device=device)
            self.q_idx_fp8 = torch.zeros((rows, idx_heads, idx_dim), dtype=torch.float8_e4m3fn, device=device)
            self.query_weights = torch.zeros((rows, idx_heads), dtype=torch.float32, device=device)
            self.selected_positions = torch.full((rows, topk), -1, dtype=torch.int32, device=device)
            self.draft_k = None
            self.draft_v = None
            self.local_decode_state_rows = None
            self.local_decode_committed_lens = None
            self.local_decode_positions = None
            if context is None:
                self.splits = _select_qsa_splits(rows, kv_heads=1, selection_width=topk)
                self.partial_output = (
                    torch.zeros((rows, self.splits, local_q_heads, head_dim), dtype=torch.float32, device=device)
                    if self.splits > 1
                    else None
                )
                self.partial_lse = (
                    torch.zeros((rows, self.splits, local_q_heads), dtype=torch.float32, device=device)
                    if self.splits > 1
                    else None
                )
                self.selected_scores = None
                self.packed_scores = None
                self.gathered_scores = None
                self.merge_gate = None
                self.q_gathered = None
                self.attn_partial_out = None
                self.attn_lse = None
                self.local_query_positions = None
                self.exchange_send = None
                self.exchange_received = None
            else:
                dcp_q_heads = local_q_heads * context.shards.world
                slice_cap = min(rows, SLICE_ROWS)
                slice_counts = sorted({end - start for start, end in context.slices(rows)})
                max_splits = max(_select_qsa_splits(c, kv_heads=1, selection_width=topk) for c in slice_counts)
                self.splits = max_splits
                self.partial_output = (
                    torch.zeros((slice_cap, max_splits, dcp_q_heads, head_dim), dtype=torch.float32, device=device)
                    if max_splits > 1
                    else None
                )
                self.partial_lse = (
                    torch.zeros((slice_cap, max_splits, dcp_q_heads), dtype=torch.float32, device=device)
                    if max_splits > 1
                    else None
                )
                self.selected_scores = torch.zeros((rows, topk), dtype=torch.float32, device=device)
                self.packed_scores = torch.zeros((slice_cap, topk), dtype=torch.float32, device=device)
                self.gathered_scores = torch.zeros(
                    (slice_cap, context.shards.world * topk), dtype=torch.float32, device=device
                )
                self.merge_gate = torch.zeros((1,), dtype=torch.int32, device=device)
                self.q_gathered = torch.zeros((slice_cap, dcp_q_heads, head_dim), dtype=torch.bfloat16, device=device)
                self.attn_partial_out = torch.zeros(
                    (slice_cap, dcp_q_heads, head_dim), dtype=torch.bfloat16, device=device
                )
                self.attn_lse = torch.zeros((slice_cap, dcp_q_heads), dtype=torch.float32, device=device)
                self.local_query_positions = torch.full((rows,), -1, dtype=torch.int64, device=device)
                if context.remote:
                    width = pack_width(context.shards.world, dcp_q_heads, head_dim)
                    self.exchange_send = torch.zeros((slice_cap, width), dtype=torch.bfloat16, device=device)
                    self.exchange_received = torch.zeros(
                        (slice_cap, context.shards.world * width), dtype=torch.bfloat16, device=device
                    )
                else:
                    self.exchange_send = None
                    self.exchange_received = None

        self.router_logits = torch.zeros((rows, moe_cfg.num_experts), dtype=torch.float32, device=device)
        self.topk_ids = torch.zeros((rows, moe_cfg.num_experts_per_tok), dtype=torch.int32, device=device)
        self.topk_weights = torch.full(
            (rows, moe_cfg.num_experts_per_tok),
            moe_cfg.routed_scale / moe_cfg.num_experts_per_tok,
            dtype=torch.float32,
            device=device,
        )
        self.latent_in = torch.zeros((rows, latent_dim), dtype=torch.bfloat16, device=device)
        up_w = weights.ffn.routed_expert_up_proj
        up_cols = int(up_w.shape[1]) if isinstance(up_w, torch.Tensor) else int(up_w.weight.values.shape[1])
        self._k_sharded_up = up_cols < latent_dim
        self._up_col_start = 0
        self._up_col_end = latent_dim
        self._fused_addmm_up = False
        self._up_weight_t: torch.Tensor | None = None
        if self._k_sharded_up:
            col_start, col_end = shard.partition(latent_dim, alignment=32)
            if up_cols != col_end - col_start:
                raise ValueError(
                    f"MTP K-sharded routed_expert_up_proj has {up_cols} cols, expected {col_end - col_start}"
                )
            self._up_col_start = col_start
            self._up_col_end = col_end
        use_fused_moe_ar = bool(
            fuse_moe_all_reduce
            and not self._k_sharded_up
            and shard.world_size > 1
            and (rows * latent_dim * 2) % 16 == 0
            and (rows * dim * 2) % 16 == 0
        )
        shared_w2_mx = (
            workspace is not None
            and weight_supports_fused_mxfp8(weights.ffn.shared_experts.w2, device, shared_inter)
            and uses_quantized_dense_activation(
                rows,
                activation_mode=activation_mode,
                session=session,
                device=device,
            )
        )
        if use_fused_moe_ar:
            self.fused_moe_ar_in: torch.Tensor | None = torch.zeros(
                (rows * (latent_dim + dim),), dtype=torch.bfloat16, device=device
            )
            self.fused_moe_ar_out: torch.Tensor | None = (
                torch.zeros((rows * (latent_dim + dim),), dtype=torch.bfloat16, device=device)
                if self._use_disjoint_reduce
                else self.fused_moe_ar_in
            )
            self.local_routed_latent = self.fused_moe_ar_in[: rows * latent_dim].view(rows, latent_dim)
            shared_output_view = self.fused_moe_ar_in[rows * latent_dim :].view(rows, dim)
            self.routed_latent = self.fused_moe_ar_out[: rows * latent_dim].view(rows, latent_dim)
            self.reduced_shared_out = self.fused_moe_ar_out[rows * latent_dim :].view(rows, dim)
            self.shared_scratch = UngatedMLPScratch.allocate(
                rows,
                dim,
                shared_inter,
                device,
                allocate_w2_mx=shared_w2_mx,
                output=shared_output_view,
            )
        else:
            self.fused_moe_ar_in = None
            self.fused_moe_ar_out = None
            self.routed_latent = torch.zeros((rows, latent_dim), dtype=torch.bfloat16, device=device)
            self.local_routed_latent = (
                torch.zeros((rows, latent_dim), dtype=torch.bfloat16, device=device)
                if self._use_disjoint_reduce
                else self.routed_latent
            )
            self.shared_scratch = UngatedMLPScratch.allocate(
                rows,
                dim,
                shared_inter,
                device,
                allocate_w2_mx=shared_w2_mx,
            )
            self.reduced_shared_out = (
                torch.zeros((rows, dim), dtype=torch.bfloat16, device=device)
                if self._use_disjoint_reduce
                else self.shared_scratch.output
            )
        self.routed_normed = (
            torch.zeros((rows, up_cols), dtype=torch.bfloat16, device=device)
            if self._k_sharded_up
            else torch.zeros((rows, latent_dim), dtype=torch.bfloat16, device=device)
        )
        self.routed_out = torch.zeros((rows, dim), dtype=torch.bfloat16, device=device)
        self.output_hidden = torch.zeros((rows, dim), dtype=torch.bfloat16, device=device)

        self.wo_proj = prepare_projection(
            self.attn_heads_out.view(rows, q_size),
            weights.attention.wo,
            self.local_attn_out,
            session=session,
            name=f"{name}.wo",
            workspace=workspace,
            activation_mode=activation_mode,
        )
        if not self.is_local:
            assert weights.attention.indexer is not None and self.q_idx is not None
            if self._fuse_idx_wq_b_mxfp8:
                assert self.q_idx_mx is not None
                self.idx_wq_b: QuantizedProjection | UnquantizedProjection | None = QuantizedProjection(
                    self.normed,
                    weights.attention.indexer.wq_b,
                    self.q_idx,
                    session=session,
                    name=f"{name}.idx_wq_b",
                    workspace=workspace,
                    activation_mode="quantized",
                    encoded=self.q_idx_mx.as_mxfp8_rows(),
                )
            else:
                assert self.q_idx_in is not None
                self.idx_wq_b = prepare_projection(
                    self.q_idx_in,
                    weights.attention.indexer.wq_b,
                    self.q_idx,
                    session=session,
                    name=f"{name}.idx_wq_b",
                    workspace=workspace,
                    activation_mode=activation_mode,
                )
        else:
            self.idx_wq_b = None
        self.router_proj = UnquantizedProjection(
            self.shortcut_in,
            weights.ffn.gate,
            self.router_logits,
            session=session,
            name=f"{name}.router_gate",
        )
        self.down_proj = prepare_projection(
            self.shortcut_in,
            weights.ffn.routed_expert_down_proj,
            self.latent_in,
            session=session,
            name=f"{name}.routed_down",
            workspace=workspace,
            activation_mode=activation_mode,
        )
        from b12x.decode import Mistral5CompactMoEWeights

        is_offloaded_experts = bool(getattr(prepared_experts, "_is_offloaded_layer_scales", False))
        is_compact_experts = isinstance(prepared_experts, Mistral5CompactMoEWeights)
        self.tiered_local_ids = (
            torch.zeros((rows, moe_cfg.num_experts_per_tok), dtype=torch.int32, device=device)
            if is_offloaded_experts
            else None
        )
        self.tiered_local_weights = (
            torch.zeros((rows, moe_cfg.num_experts_per_tok), dtype=torch.float32, device=device)
            if is_offloaded_experts
            else None
        )
        tiered_kwargs = (
            {"local_ids": self.tiered_local_ids, "local_weights": self.tiered_local_weights}
            if is_offloaded_experts
            else {}
        )
        self.routed_experts = None
        if not is_compact_experts:
            self.routed_experts = PreparedRoutedExperts(
                self.latent_in,
                prepared_experts,
                self.topk_ids,
                self.topk_weights,
                self.local_routed_latent,
                session=session,
                name=f"{name}.routed_experts",
                workspace=workspace,
                **tiered_kwargs,
            )
        self._is_tiered_experts = bool(getattr(self.routed_experts, "_is_tiered_routed_experts", False))
        self.tiered_prefill_acc = (
            torch.zeros((rows, moe_cfg.expert_latent_dim), dtype=torch.float32, device=device)
            if self._is_tiered_experts and getattr(self.routed_experts, "is_tiled_prefill", False)
            else None
        )
        if self._k_sharded_up and isinstance(up_w, torch.Tensor) and up_w.dtype == torch.bfloat16:
            record_numeric_tensor(up_w)
            self._fused_addmm_up = True
            self._up_weight_t = up_w.t()
            self.up_proj = None
        else:
            self.up_proj = prepare_projection(
                self.routed_normed,
                weights.ffn.routed_expert_up_proj,
                self.routed_out,
                session=session,
                name=f"{name}.routed_up",
                workspace=workspace,
                activation_mode=activation_mode,
            )
        self.shared_mlp = PreparedUngatedMLP(
            self.normed,
            weights.ffn.shared_experts.w1,
            weights.ffn.shared_experts.w2,
            self.shared_scratch.projected,
            self.shared_scratch.intermediate,
            self.shared_scratch.output,
            session=session,
            name=f"{name}.shared_mlp",
            workspace=workspace,
            clamp_scale=config.squared_relu_tanh_clamp_scale,
            activation_mode=activation_mode,
            w2_mx=self.shared_scratch.w2_mx,
        )

        self._persistent_routed: PreparedMistral5RoutedLocal | None = None
        self._persistent_finish: PreparedMistral5Finish | None = None
        self._routed_task: side_streams.Task | None = None
        self._moe_overlap_workspace: ScratchArena | None = None
        if (
            mode == "decode"
            and (not is_offloaded_experts)
            and (self._k_sharded_up or shard.world_size == 1)
            and (runtime is not None or shard.world_size == 1)
        ):
            ffn_with_prepared = replace(weights.ffn, experts=prepared_experts)
            can_overlap_base = (moe_workspace is not None) and (moe_workspace is not workspace)
            mtp_collective_sms = (
                _collective_reserve_sms(runtime) if (can_overlap_base and runtime is not None and shard.world_size > 1) else 0
            )
            if can_overlap_base and context is not None:
                mtp_collective_sms = max(
                    mtp_collective_sms,
                    _collective_reserve_sms(context.heads),
                    _collective_reserve_sms(context.candidates),
                )
            if can_overlap_base and device.type == "cuda":
                mtp_reserve_sms = max(mtp_collective_sms, max(4, int(get_active_sm_count(device)) // 4))
            else:
                mtp_reserve_sms = mtp_collective_sms
            r_insp = inspect_mistral5_routed_local(
                ffn_with_prepared,
                moe_cfg,
                tokens=rows,
                mode="decode",
                device=device,
                active_mode=M5_ACTIVE_POSITIONS_I64,
                bias_in_logit_space=(moe_cfg.router_bias_space == "logit"),
                ascending_tie_break=True,
                clamp_scale=config.squared_relu_tanh_clamp_scale,
                reserve_sms=mtp_reserve_sms if can_overlap_base else 0,
            )
            f_insp = inspect_mistral5_finish(
                weights.ffn,
                moe_cfg,
                tokens=rows,
                mode="decode",
                shard=shard,
                runtime=runtime,
                device=device,
                epilogue_mode=M5_EPILOGUE_MTP_1STREAM,
                store_streams=True,
                has_read2=False,
                emit_next_mxfp8=False,
                active_mode=M5_ACTIVE_POSITIONS_I64,
                allow_fuse_shared=True,
                clamp_scale=config.squared_relu_tanh_clamp_scale,
                max_forget=0.0,
                norm_eps=config.norm_eps,
            )
            if r_insp is not None and f_insp is not None:
                r_spec, r_tensors = r_insp
                f_spec, f_tensors = f_insp
                can_overlap = (
                    can_overlap_base
                    and (mtp_cfg.shortcut_moe or not f_spec.fuse_shared)
                )
                if can_overlap and mtp_collective_sms > 0 and isinstance(moe_workspace, ScratchArena):
                    moe_workspace.require_reserve_sms(mtp_collective_sms)
                self._persistent_routed = PreparedMistral5RoutedLocal(
                    r_spec,
                    r_tensors,
                    session=session,
                    workspace=moe_workspace if can_overlap else workspace,
                    name=f"{name}.routed_local",
                    reserve_sms=mtp_reserve_sms if can_overlap else 0,
                    local_sync_pool=local_sync_pool,
                )
                self._persistent_finish = PreparedMistral5Finish(
                    f_spec,
                    f_tensors,
                    norm_w1=weights.norm,
                    runtime=runtime,
                    session=session,
                    workspace=workspace,
                    name=f"{name}.finish",
                    local_sync_pool=local_sync_pool,
                )
                if can_overlap:
                    self._moe_overlap_workspace = moe_workspace
                    if isinstance(moe_workspace, ScratchArena):
                        wo_plan = getattr(self.wo_proj, "plan", None)
                        tp_sms = _collective_reserve_sms(runtime) if (runtime is not None and shard.world_size > 1) else 0
                        if wo_plan is not None:
                            moe_workspace.register_parallel(
                                wo_plan,
                                self._persistent_routed.plan,
                                reserve_sms=tp_sms,
                            )
                        ar_owner = getattr(all_reduce, "__self__", None)
                        dim_ar_getter = getattr(ar_owner, "dim_all_reduce_plan", None)
                        if callable(dim_ar_getter):
                            dim_ar_info = dim_ar_getter(rows)
                            if dim_ar_info is not None:
                                dim_ar_plan, dim_ar_rt = dim_ar_info
                                moe_workspace.register_parallel(
                                    dim_ar_plan,
                                    self._persistent_routed.plan,
                                    reserve_sms=_collective_reserve_sms(dim_ar_rt),
                                )
                        if not f_spec.fuse_shared:
                            for sh_member in (
                                getattr(self.shared_mlp, "proj_w1", None),
                                getattr(self.shared_mlp, "proj_w2", None),
                            ):
                                sh_plan = None if sh_member is None else getattr(sh_member, "plan", None)
                                if sh_plan is not None:
                                    moe_workspace.register_parallel(
                                        sh_plan,
                                        self._persistent_routed.plan,
                                        reserve_sms=0,
                                    )
                    pr_ref = self._persistent_routed
                    def _run_mtp_side(inputs, outputs, _pr=pr_ref):
                        _pr.run_eager(
                            shortcut_in=inputs[0],
                            valid_or_pos=inputs[1],
                            out_latent=outputs[0],
                        )
                    self._routed_task = side_streams.register(
                        _run_mtp_side,
                        "mistral5-mtp-moe",
                        device,
                        low_priority=True,
                    )
        if is_compact_experts and (self._persistent_routed is None or self._persistent_finish is None):
            self.routed_experts = PreparedMistral5CompactPrefillExperts(
                self.latent_in,
                prepared_experts,
                self.topk_ids,
                self.topk_weights,
                self.local_routed_latent,
                session=session,
                name=f"{name}.routed_experts",
                workspace=workspace,
                clamp_scale=config.squared_relu_tanh_clamp_scale,
            )

        # Optional FP32 lm_head projection (decode lane always prepares it when lm_head is given).
        self.logits_rounded: torch.Tensor | None = None
        if lm_head is not None:
            local_vocab = _lm_head_out_features(lm_head)
            logits_dtype = torch.float32 if config.unemb_logits_in_fp32 else torch.bfloat16
            self.logits = torch.zeros((rows, local_vocab), dtype=logits_dtype, device=device)
            from hyperflare_recipes.components.bf12_csr import (
                BF12CSRProjection,
                is_bf12_csr_weight,
            )

            if isinstance(lm_head, torch.Tensor):
                self.lm_head_proj: (
                    UnquantizedProjection
                    | BF12CSRProjection
                    | QuantizedProjection
                    | WidenedQuantizedProjection
                    | None
                ) = UnquantizedProjection(
                    self.output_hidden,
                    lm_head,
                    self.logits,
                    session=session,
                    name=f"{name}.lm_head",
                )
            elif is_bf12_csr_weight(lm_head):
                self.lm_head_proj = BF12CSRProjection(
                    self.output_hidden,
                    lm_head,
                    self.logits,
                    session=session,
                    name=f"{name}.lm_head",
                )
            elif logits_dtype == torch.float32:
                self.logits_rounded = torch.zeros((rows, local_vocab), dtype=torch.bfloat16, device=device)
                self.lm_head_proj = WidenedQuantizedProjection(
                    self.output_hidden,
                    lm_head,
                    self.logits,
                    session=session,
                    name=f"{name}.lm_head",
                    activation_mode="a16",
                    workspace=workspace,
                    rounded=self.logits_rounded,
                )
            else:
                self.lm_head_proj = QuantizedProjection(
                    self.output_hidden,
                    lm_head,
                    self.logits,
                    session=session,
                    name=f"{name}.lm_head",
                    activation_mode="a16",
                    workspace=workspace,
                )
            self.draft_tokens_step: torch.Tensor | None = torch.zeros((rows,), dtype=torch.int64, device=device)
        else:
            self.logits = None
            self.lm_head_proj = None
            self.draft_tokens_step = None

        self._dcp_cand_gathers: tuple[tuple[int, int, PreparedAllGather], ...] = ()
        self._dcp_attn_slices: tuple[tuple[int, int, PreparedAllGather, int, dict, PreparedLseReduceScatter], ...] = ()
        self._dcp_use_gate = False
        self._dcp_gate_compiled = None
        self._dcp_gate_opts = None
        self._dcp_pack_compiled = None
        self._dcp_pack_opts = None
        self._dcp_merge_compiled = None
        self._dcp_merge_opts = None
        self._qsa_programs = None
        self._local_mqa_prog = None

        if self.is_local:
            assert isinstance(pool, LocalMTPPool)
            assert self.draft_k is not None and self.draft_v is not None
            assert self.local_decode_state_rows is not None and self.local_decode_committed_lens is not None
            assert self.local_decode_positions is not None
            self.dsa: PreparedSparseIndexer | None = None
            self._local_mqa_opts = dict(
                Q_SIZE=q_size,
                SOFTMAX_SCALE=self.softmax_scale,
                H_LOCAL=local_q_heads,
                BLOCK_H=max(16, triton.next_power_of_2(local_q_heads)),
                WINDOW_SIZE=pool.window_size,
                MAX_DEPTH=MAX_LOCAL_DRAFT_DEPTH,
                BLOCK_K=32,
                num_warps=4,
                num_stages=3,
            )
            self._local_mqa_prog = prepare_triton(
                _local_window_mqa_bf16_kernel,
                (
                    self.qkv,
                    pool.local_k,
                    pool.local_v,
                    self.draft_k,
                    self.draft_v,
                    self.local_decode_state_rows,
                    self.local_decode_committed_lens,
                    self.local_decode_positions,
                    self.attn_heads_out,
                    self.qkv.stride(0),
                    pool.local_k.stride(0),
                    pool.local_k.stride(1),
                    0,
                ),
                (rows, 1, 1),
                **self._local_mqa_opts,
            ).compiled
        else:
            key_scales = value_scales = None
            if getattr(self, "fp8_kv_cache", False):
                assert isinstance(pool, MTPPool)
                assert pool.key_scales is not None and pool.value_scales is not None
                key_scales = pool.key_scales
                value_scales = pool.value_scales
            assert self.metadata is not None
            assert self.q_idx_fp8 is not None and self.query_weights is not None and self.selected_positions is not None
            assert self.q_contig is not None
            dsa_caps = dsa_indexer.Caps(
                device=device,
                num_q_heads=idx_heads,
                max_q_rows=rows,
                max_page_table_width=max_pages,
                topk=topk,
                mode=mode,
                output_index_space="logical",
            )
            self.dsa = PreparedSparseIndexer(
                self.q_idx_fp8,
                self.query_weights,
                pool.index_k_cache,
                self.metadata.indexer_page_table,
                self.metadata.cache_lengths,
                None,
                self.selected_positions,
                caps=dsa_caps,
                session=session,
                name=f"{name}.dsa",
                workspace=workspace,
                scores=self.selected_scores,
            )

            if context is None:
                # Precompile QSA sparse MQA kernels (BF16 or block-128 FP8) into frozen raw carriers.
                with compile_only_launches():
                    self._qsa_programs = qsa.compile_sparse_paged_gqa(
                        query=self.q_contig,
                        key_cache=pool.key_cache,
                        value_cache=pool.value_cache,
                        request_ids=self.metadata.request_ids,
                        selected_positions=self.selected_positions,
                        direct_kv_warps=self.direct_kv_warps,
                        key_scales=key_scales,
                        value_scales=value_scales,
                    )
            else:
                assert self.selected_scores is not None
                assert self.packed_scores is not None and self.gathered_scores is not None and self.merge_gate is not None
                assert self.q_gathered is not None and self.attn_partial_out is not None and self.attn_lse is not None
                world = context.shards.world
                self._dcp_rank_major = bool(getattr(context, "candidates_rank_major", False))
                cand_gathers = []
                attn_slices = []
                compiled_qsa_by_count: dict[int, dict] = {}
                for start, end in context.slices(rows):
                    count = end - start
                    if self._dcp_rank_major:
                        packed_in = self.packed_scores[:count]
                        gathered_out = self.gathered_scores[:count].reshape(world, count, topk)
                    else:
                        packed_in = self.packed_scores[:count].view(torch.bfloat16).view(count, 2 * topk)
                        gathered_out = self.gathered_scores[:count].view(torch.bfloat16).view(count, 2 * topk * world)
                    cand_g = PreparedAllGather(
                        packed_in,
                        gathered_out,
                        runtime=context.candidates,
                        session=session,
                        coordinator=context.coordinator,
                        name=f"{name}.dcp_candidates{start}",
                        has_gate=True,
                    )
                    cand_gathers.append((start, end, cand_g))

                    q_g = PreparedAllGather(
                        self.q_contig[start:end].view(count, -1),
                        self.q_gathered[:count].view(count, -1),
                        runtime=context.heads,
                        session=session,
                        coordinator=context.coordinator,
                        name=f"{name}.dcp_gather_q{start}",
                    )
                    if count not in compiled_qsa_by_count:
                        with compile_only_launches():
                            compiled_qsa_by_count[count] = qsa.compile_sparse_paged_gqa(
                                query=self.q_gathered[:count],
                                key_cache=pool.key_cache,
                                value_cache=pool.value_cache,
                                request_ids=self.metadata.request_ids[start:end],
                                selected_positions=self.selected_positions[start:end],
                                direct_kv_warps=self.direct_kv_warps,
                                return_lse=True,
                                key_scales=key_scales,
                                value_scales=value_scales,
                            )
                    remote_kwargs = (
                        {}
                        if not context.remote
                        else {
                            "rank": context.shards.index,
                            "staging": (self.exchange_send[:count], self.exchange_received[:count]),
                        }
                    )
                    combine = PreparedLseReduceScatter(
                        self.attn_partial_out[:count],
                        self.attn_lse[:count],
                        self.attn_heads_out[start:end],
                        runtime=context.heads,
                        session=session,
                        coordinator=context.coordinator,
                        name=f"{name}.dcp_combine{start}",
                        **remote_kwargs,
                    )
                    slice_splits = _select_qsa_splits(count, kv_heads=1, selection_width=topk)
                    attn_slices.append((start, end, q_g, slice_splits, compiled_qsa_by_count[count], combine))
                self._dcp_cand_gathers = tuple(cand_gathers)
                self._dcp_attn_slices = tuple(attn_slices)
                if (
                    self._persistent_routed is not None
                    and isinstance(self._moe_overlap_workspace, ScratchArena)
                ):
                    for _, _, cand_g in self._dcp_cand_gathers:
                        if not cand_g.single and cand_g.plan is not None:
                            self._moe_overlap_workspace.register_parallel(
                                cand_g.plan,
                                self._persistent_routed.plan,
                                reserve_sms=_collective_reserve_sms(cand_g.runtime),
                            )
                    for _, _, q_g, _, _, combine in self._dcp_attn_slices:
                        if not q_g.single and q_g.plan is not None:
                            self._moe_overlap_workspace.register_parallel(
                                q_g.plan,
                                self._persistent_routed.plan,
                                reserve_sms=_collective_reserve_sms(q_g.runtime),
                            )
                        if not combine.single and combine.plan is not None:
                            self._moe_overlap_workspace.register_parallel(
                                combine.plan,
                                self._persistent_routed.plan,
                                reserve_sms=_collective_reserve_sms(combine.runtime),
                            )
                self._dcp_use_gate = bool(cand_gathers and cand_gathers[0][2].gated)
                gate_tensor = self.merge_gate if self._dcp_use_gate else None
                if self._dcp_use_gate:
                    self._dcp_gate_compiled, self._dcp_gate_opts = prepare_compute_merge_gate(
                        self.metadata.positions,
                        self.merge_gate,
                        topk=topk,
                    )
                first_end = min(rows, int(self.packed_scores.shape[0]))
                self._dcp_pack_compiled, self._dcp_pack_opts = prepare_pack_scores(
                    self.selected_positions[:first_end],
                    self.selected_scores[:first_end],
                    self.metadata.cache_lengths[:first_end],
                    self.packed_scores[:first_end],
                    gate=gate_tensor,
                )
                first_gathered = (
                    self.gathered_scores[:first_end].reshape(world, first_end, topk)
                    if self._dcp_rank_major
                    else self.gathered_scores[:first_end]
                )
                self._dcp_merge_compiled, self._dcp_merge_opts = prepare_merge_owned_topk(
                    first_gathered,
                    self.selected_positions[:first_end],
                    self.metadata.cache_lengths[:first_end],
                    self.selected_positions[:first_end],
                    context.shards,
                    gate=gate_tensor,
                )

        dim_block = triton.next_power_of_2(dim)
        latent_block = triton.next_power_of_2(latent_dim)
        expert_block = triton.next_power_of_2(moe_cfg.num_experts)
        topk_block = triton.next_power_of_2(moe_cfg.num_experts_per_tok)
        dummy_bias = (
            weights.ffn.router_biases
            if weights.ffn.router_biases is not None
            else self.router_logits[0]
        )

        if self._k_sharded_up:
            self._rms_latent_opts = dict(
                DIM=latent_dim,
                COL_START=self._up_col_start,
                COL_END=self._up_col_end,
                EPS=config.norm_eps,
                BLOCK=latent_block,
                num_warps=4,
                enable_fp_fusion=False,
            )
            self._rms_latent_prog = prepare_triton(
                _rms_norm_slice_kernel,
                (
                    self.routed_latent,
                    weights.ffn.routed_expert_norm,
                    self.routed_normed,
                    self.routed_latent.stride(0),
                    self.routed_normed.stride(0),
                ),
                (rows, 1, 1),
                **self._rms_latent_opts,
            ).compiled
        else:
            self._rms_latent_opts = dict(DIM=latent_dim, EPS=config.norm_eps, BLOCK=latent_block, num_warps=4)
            self._rms_latent_prog = prepare_triton(
                _rms_norm_kernel,
                (
                    self.routed_latent,
                    weights.ffn.routed_expert_norm,
                    self.routed_normed,
                    self.routed_latent.stride(0),
                    self.routed_normed.stride(0),
                ),
                (rows, 1, 1),
                **self._rms_latent_opts,
            ).compiled

        self._res_add_rms_opts = dict(DIM=dim, EPS=config.norm_eps, BLOCK=dim_block, num_warps=8)
        self._res_add_rms_prog = prepare_triton(
            _residual_add_rms_norm_kernel,
            (
                self.residual,
                self.attn_out,
                weights.ffn_norm,
                self.normed,
                self.residual.stride(0),
                self.attn_out.stride(0),
                self.normed.stride(0),
            ),
            (rows, 1, 1),
            **self._res_add_rms_opts,
        ).compiled

        self._res_add2_rms_opts = dict(DIM=dim, EPS=config.norm_eps, BLOCK=dim_block, num_warps=8)
        if self._k_sharded_up:
            self._res_add2_rms_prog = prepare_triton(
                _residual_add_rms_norm_kernel,
                (
                    self.residual,
                    self.reduced_shared_out,
                    weights.norm,
                    self.output_hidden,
                    self.residual.stride(0),
                    self.reduced_shared_out.stride(0),
                    self.output_hidden.stride(0),
                ),
                (rows, 1, 1),
                **self._res_add2_rms_opts,
            ).compiled
        else:
            self._res_add2_rms_prog = prepare_triton(
                _residual_add_two_rms_norm_kernel,
                (
                    self.residual,
                    self.routed_out,
                    self.reduced_shared_out,
                    weights.norm,
                    self.output_hidden,
                    self.residual.stride(0),
                    self.routed_out.stride(0),
                    self.reduced_shared_out.stride(0),
                    self.output_hidden.stride(0),
                ),
                (rows, 1, 1),
                **self._res_add2_rms_opts,
            ).compiled

        if not self.is_local:
            assert weights.attention.indexer is not None
            assert self.q_contig is not None
            assert self.q_idx is not None and self.kw_idx is not None
            assert self.q_idx_fp8 is not None and self.query_weights is not None
            if self._fuse_idx_wq_b_mxfp8:
                assert self.q_idx_mx is not None
                self._ln_q_prog, self._ln_q_grid, self._ln_q_opts = prepare_layer_norm_mxfp8(
                    self.normed,
                    weights.attention.indexer.q_input_norm_weight,
                    weights.attention.indexer.q_input_norm_bias,
                    self.q_idx_mx,
                    rows,
                    eps=dsa_cfg.norm_eps,
                    dim_block=dim_block,
                )
            else:
                assert self.q_idx_in is not None
                self._ln_q_grid = (rows, 1, 1)
                self._ln_q_opts = dict(DIM=dim, EPS=dsa_cfg.norm_eps, BLOCK=dim_block, num_warps=8)
                self._ln_q_prog = prepare_triton(
                    _layer_norm_kernel,
                    (
                        self.normed,
                        weights.attention.indexer.q_input_norm_weight,
                        weights.attention.indexer.q_input_norm_bias,
                        self.q_idx_in,
                        self.normed.stride(0),
                        self.q_idx_in.stride(0),
                    ),
                    self._ln_q_grid,
                    **self._ln_q_opts,
                ).compiled

            q_copy_block = 256
            self._extract_q_grid = (rows, triton.cdiv(q_size, q_copy_block), 1)
            self._extract_q_opts = dict(Q_SIZE=q_size, BLOCK=q_copy_block, num_warps=4)
            self._extract_q_prog = prepare_triton(
                _extract_q_contiguous_kernel,
                (self.qkv, self.q_contig.view(rows, q_size), self.qkv.stride(0)),
                self._extract_q_grid,
                **self._extract_q_opts,
            ).compiled

            self._dsa_q_opts = dict(
                INDEX_HEADS=idx_heads,
                INDEX_DIM=idx_dim,
                WEIGHTS_SCALE=dsa_cfg.weights_scale,
                AMAX_FLOOR=MTP_DSA_AMAX_FLOOR,
                FP8_MAX=_FP8_E4M3_MAX,
                num_warps=4,
            )
            self._dsa_q_prog = prepare_triton(
                _dsa_q_quant_scale_kernel,
                (
                    self.q_idx,
                    self.kw_idx,
                    self.q_idx_fp8,
                    self.query_weights,
                    self.q_idx.stride(0),
                    self.kw_idx.stride(0),
                ),
                (rows * idx_heads, 1, 1),
                **self._dsa_q_opts,
            ).compiled
        else:
            self._ln_q_prog = None
            self._extract_q_prog = None
            self._dsa_q_prog = None

        pos_for_router = self.local_decode_positions if self.is_local else self.metadata.positions
        assert pos_for_router is not None
        self._router_opts = dict(
            NUM_EXPERTS=moe_cfg.num_experts,
            TOP_K=moe_cfg.num_experts_per_tok,
            ROUTED_SCALE=moe_cfg.routed_scale,
            HAS_BIAS=weights.ffn.router_biases is not None,
            BIAS_IN_LOGIT_SPACE=(moe_cfg.router_bias_space == "logit"),
            MASK_INACTIVE=True,
            BLOCK_E=expert_block,
            BLOCK_K=topk_block,
            num_warps=4,
        )
        self._router_prog = prepare_triton(
            _sigmoid_bias_topk_kernel,
            (
                self.router_logits,
                dummy_bias,
                pos_for_router,
                self.topk_ids,
                self.topk_weights,
                self.router_logits.stride(0),
            ),
            (rows, 1, 1),
            **self._router_opts,
        ).compiled

        self._dummy_bias = dummy_bias

    def close(self) -> None:
        """Deregister side-stream routed task if active."""
        if self._routed_task is not None:
            self._routed_task.close()
            self._routed_task = None

    def rebind_pool(self, pool: MTPPool | LocalMTPPool) -> None:
        """Bind replacement paged KV+DSA or local ring-buffer pool views."""
        super().rebind_pool(pool)
        if self.dsa is not None and isinstance(pool, MTPPool):
            self.dsa.rebind_cache(pool.index_k_cache)

    def rebind_donor_kv(self, donor_kv: SparseMQACacheView) -> None:
        """Bind a replacement Block 22 FP8 donor KV view on this lane's GlobalKVTap."""
        if self.global_kv_tap is not None:
            self.global_kv_tap.rebind_donor_kv(donor_kv)

    def disposable_tensors(self) -> list[torch.Tensor]:
        """Return disposable CUDA scratch buffers, excluding persistent constant ``request_ids``."""
        tensors = super().disposable_tensors()
        seen = {id(t) for t in tensors}
        meta_extra = (
            (
                self.metadata.positions,
                self.metadata.page_table,
                self.metadata.indexer_page_table,
                self.metadata.cache_lengths,
            )
            if self.metadata is not None
            else (
                self.draft_k,
                self.draft_v,
                self.local_decode_state_rows,
                self.local_decode_committed_lens,
                self.local_decode_positions,
            )
        )
        gkv_extra = tuple(self.global_kv_tap.disposable_tensors()) if self.global_kv_tap is not None else ()
        extra = (
            self.shortcut_in,
            self.q_contig,
            self.attn_heads_out,
            self.local_attn_out,
            self.attn_out,
            *((self.q_idx_in,) if self.q_idx_in is not None else ()),
            *(
                (self.q_idx_mx.values, self.q_idx_mx.scale_rows, self.q_idx_mx.scale_mma)
                if self.q_idx_mx is not None
                else ()
            ),
            self.q_idx,
            self.q_idx_fp8,
            self.query_weights,
            self.selected_positions,
            self.selected_scores,
            self.packed_scores,
            self.gathered_scores,
            self.merge_gate,
            self.q_gathered,
            self.attn_partial_out,
            self.attn_lse,
            self.local_query_positions,
            self.exchange_send,
            self.exchange_received,
            self.partial_output,
            self.partial_lse,
            self.router_logits,
            self.topk_ids,
            self.topk_weights,
            *((self.tiered_local_ids,) if self.tiered_local_ids is not None else ()),
            *((self.tiered_local_weights,) if self.tiered_local_weights is not None else ()),
            *((self.tiered_prefill_acc,) if self.tiered_prefill_acc is not None else ()),
            self.latent_in,
            *((self.fused_moe_ar_in,) if self.fused_moe_ar_in is not None else ()),
            *((self.fused_moe_ar_out,) if self.fused_moe_ar_out is not None else ()),
            self.local_routed_latent,
            self.routed_latent,
            self.routed_normed,
            self.routed_out,
            self.shared_scratch.projected,
            *(
                (self.shared_mlp.intermediate,)
                if getattr(self.shared_mlp, "intermediate", None) is not None
                else ()
            ),
            self.shared_scratch.output,
            *(
                (
                    self.shared_mlp.w2_mx.values,
                    self.shared_mlp.w2_mx.scale_rows,
                    self.shared_mlp.w2_mx.scale_mma,
                )
                if getattr(self.shared_mlp, "w2_mx", None) is not None
                else ()
            ),
            self.reduced_shared_out,
            self.output_hidden,
            self.logits_rounded,
            self.logits,
            self.draft_tokens_step,
            *meta_extra,
            *gkv_extra,
        )
        for item in extra:
            if isinstance(item, torch.Tensor) and item.is_cuda and id(item) not in seen:
                seen.add(id(item))
                tensors.append(item)
        return tensors

    def _run_shortcut_router(self) -> None:
        pos_buf = self.local_decode_positions if self.is_local else self.metadata.positions
        assert pos_buf is not None
        self.router_proj(self.shortcut_in)
        launch_triton(
            _sigmoid_bias_topk_kernel,
            self._router_prog,
            (
                self.router_logits,
                self._dummy_bias,
                pos_buf,
                self.topk_ids,
                self.topk_weights,
                self.router_logits.stride(0),
            ),
            (self.rows, 1, 1),
            **self._router_opts,
        )

    def run_cache_write(self) -> None:
        """Populate MTP caches, using the zero-copy ``[K; V]`` projection when prepared."""
        if self._kv_only_cache_proj is not None:
            assert self._kv_only_buf is not None
            assert self._write_kv_only_opts is not None and (
                self.fp8_kv_cache or self._write_kv_only_prog is not None
            )
            self._run_cache_write_with(
                self._kv_only_cache_proj,
                self._kv_only_buf,
                self._write_kv_only_prog,
                self._write_kv_only_opts,
            )
            return
        super().run_cache_write()

    def run_full(self, *, compute_logits: bool = True, local_step_idx: int = 0) -> None:
        """Run the complete 1-layer MTP forward pass into fixed lane output buffers."""
        if self.is_local and (
            type(local_step_idx) is not int or not (0 <= local_step_idx < MAX_LOCAL_DRAFT_DEPTH)
        ):
            raise ValueError(
                f"local_step_idx must be an integer in [0, {MAX_LOCAL_DRAFT_DEPTH}), got {local_step_idx!r}"
            )
        assert isinstance(self.weights.ffn, LatentMoEWeights)
        pos_buf = self.local_decode_positions if self.is_local else self.metadata.positions
        assert pos_buf is not None

        early_tiered_demand: tuple[torch.Tensor, torch.Tensor] | None = None
        side_ins: list[torch.Tensor] | None = None
        side_outs: list[torch.Tensor] | None = None
        if not self.is_local and self.global_kv_tap is None:
            # Standard paged MTP path: reuse base full-QKV run_cache_write() for prologue,
            # attention_norm, QKV/KV write, and DSA index-K write.
            super().run_cache_write()
            if self.mtp_cfg.shortcut_moe:
                assert self.weights.ffn.shortcut_norm is not None
                launch_triton(
                    _rms_norm_kernel,
                    self._rms_dim_prog,
                    (
                        self.residual,
                        self.weights.ffn.shortcut_norm,
                        self.shortcut_in,
                        self.residual.stride(0),
                        self.shortcut_in.stride(0),
                    ),
                    (self.rows, 1, 1),
                    **self._rms_dim_opts,
                )
                if self._routed_task is not None:
                    side_ins = [self.shortcut_in, pos_buf]
                    side_outs = [self.local_routed_latent]
                    self._routed_task.launch(self.residual, side_ins, side_outs)
                elif self._is_tiered_experts and self.routed_experts.can_split_demand:
                    # Launch MTP router + demand DMA BEFORE DSA indexer, Sparse MQA, wo_proj,
                    # shared_mlp, and down_proj so cold MTP expert H2D overlaps with the entire layer.
                    self._run_shortcut_router()
                    early_tiered_demand = self.routed_experts.launch_demand(self.topk_ids, self.topk_weights)
        else:
            # 1. Embedding -> Megatron norm/concat -> mtp_linear -> TP AllReduce -> self.residual.
            self._run_prologue_to_residual()

            # 2. Pre-attention GlobalKVTap (fused with attention_norm and shortcut_moe_pre_norm)
            #    or standalone RMSNorms (shortcut_moe=True computes shortcut_in before attention).
            if self.global_kv_tap is not None:
                assert self.mtp_cfg.shortcut_moe and self.weights.ffn.shortcut_norm is not None
                self.global_kv_tap.run_and_dual_norm(
                    self.residual,
                    pos_buf,
                    self.weights.attention_norm,
                    self.weights.ffn.shortcut_norm,
                    self.normed,
                    self.shortcut_in,
                )
            else:
                launch_triton(
                    _rms_norm_kernel,
                    self._rms_dim_prog,
                    (
                        self.residual,
                        self.weights.attention_norm,
                        self.normed,
                        self.residual.stride(0),
                        self.normed.stride(0),
                    ),
                    (self.rows, 1, 1),
                    **self._rms_dim_opts,
                )
                if self.mtp_cfg.shortcut_moe:
                    assert self.weights.ffn.shortcut_norm is not None
                    launch_triton(
                        _rms_norm_kernel,
                        self._rms_dim_prog,
                        (
                            self.residual,
                            self.weights.ffn.shortcut_norm,
                            self.shortcut_in,
                            self.residual.stride(0),
                            self.shortcut_in.stride(0),
                        ),
                        (self.rows, 1, 1),
                        **self._rms_dim_opts,
                    )

            if self.mtp_cfg.shortcut_moe and self._routed_task is not None:
                side_ins = [self.shortcut_in, pos_buf]
                side_outs = [self.local_routed_latent]
                self._routed_task.launch(self.residual, side_ins, side_outs)
            elif self.mtp_cfg.shortcut_moe and self._is_tiered_experts and self.routed_experts.can_split_demand:
                self._run_shortcut_router()
                early_tiered_demand = self.routed_experts.launch_demand(self.topk_ids, self.topk_weights)

            # 3. QKV projection and (when paged + GlobalKVTap) KV + DSA index-K writes.
            self.qkv_proj(self.normed)
            if not self.is_local:
                self._write_paged_kv_and_index_k()

        if self.is_local:
            assert isinstance(self.pool, LocalMTPPool)
            assert self.draft_k is not None and self.draft_v is not None
            assert self.local_decode_state_rows is not None and self.local_decode_committed_lens is not None
            launch_triton(
                _local_window_mqa_bf16_kernel,
                self._local_mqa_prog,
                (
                    self.qkv,
                    self.pool.local_k,
                    self.pool.local_v,
                    self.draft_k,
                    self.draft_v,
                    self.local_decode_state_rows,
                    self.local_decode_committed_lens,
                    pos_buf,
                    self.attn_heads_out,
                    self.qkv.stride(0),
                    self.pool.local_k.stride(0),
                    self.pool.local_k.stride(1),
                    local_step_idx,
                ),
                (self.rows, 1, 1),
                **self._local_mqa_opts,
            )
        else:
            assert self.metadata is not None
            assert self.weights.attention.indexer is not None
            assert self.kw_idx is not None
            assert self.q_idx is not None and self.idx_wq_b is not None
            assert self.q_idx_fp8 is not None and self.query_weights is not None and self.selected_positions is not None
            assert self.q_contig is not None and self.dsa is not None
            if self._fuse_idx_wq_b_mxfp8:
                assert self.q_idx_mx is not None
                launch_layer_norm_mxfp8(
                    self._ln_q_prog,
                    self.normed,
                    self.weights.attention.indexer.q_input_norm_weight,
                    self.weights.attention.indexer.q_input_norm_bias,
                    self.q_idx_mx,
                    self.rows,
                    self._ln_q_grid,
                    self._ln_q_opts,
                )
                self.idx_wq_b(self.normed, encoded_bases=self.q_idx_mx.bases, prequantized=True)
            else:
                assert self.q_idx_in is not None
                launch_triton(
                    _layer_norm_kernel,
                    self._ln_q_prog,
                    (
                        self.normed,
                        self.weights.attention.indexer.q_input_norm_weight,
                        self.weights.attention.indexer.q_input_norm_bias,
                        self.q_idx_in,
                        self.normed.stride(0),
                        self.q_idx_in.stride(0),
                    ),
                    self._ln_q_grid,
                    **self._ln_q_opts,
                )
                self.idx_wq_b(self.q_idx_in)
            launch_triton(
                _dsa_q_quant_scale_kernel,
                self._dsa_q_prog,
                (
                    self.q_idx,
                    self.kw_idx,
                    self.q_idx_fp8,
                    self.query_weights,
                    self.q_idx.stride(0),
                    self.kw_idx.stride(0),
                ),
                (self.rows * self.dsa_cfg.n_heads, 1, 1),
                **self._dsa_q_opts,
            )
            self.dsa()
            if self.context is not None:
                assert self.selected_scores is not None
                assert self.packed_scores is not None and self.gathered_scores is not None
                topk = self.dsa_cfg.topk
                gate = self.merge_gate if self._dcp_use_gate else None
                if gate is not None:
                    compute_merge_gate(
                        self.metadata.positions,
                        gate,
                        topk=topk,
                        compiled=self._dcp_gate_compiled,
                        options=self._dcp_gate_opts,
                    )
                for start, end, cand_g in self._dcp_cand_gathers:
                    count = end - start
                    packed = self.packed_scores[:count]
                    pack_scores(
                        self.selected_positions[start:end],
                        self.selected_scores[start:end],
                        self.metadata.cache_lengths[start:end],
                        packed,
                        gate=gate,
                        compiled=self._dcp_pack_compiled,
                        options=self._dcp_pack_opts,
                    )
                    if self._dcp_rank_major:
                        cand_g(packed, gate=gate)
                        gathered_in = self.gathered_scores[:count].reshape(self.context.shards.world, count, topk)
                    else:
                        cand_g(packed.view(torch.bfloat16).view(count, 2 * topk), gate=gate)
                        gathered_in = self.gathered_scores[:count]
                    merge_owned_topk(
                        gathered_in,
                        self.selected_positions[start:end],
                        self.metadata.cache_lengths[start:end],
                        self.selected_positions[start:end],
                        self.context.shards,
                        gate=gate,
                        compiled=self._dcp_merge_compiled,
                        options=self._dcp_merge_opts,
                    )

            launch_triton(
                _extract_q_contiguous_kernel,
                self._extract_q_prog,
                (self.qkv, self.q_contig.view(self.rows, self.q_size), self.qkv.stride(0)),
                self._extract_q_grid,
                **self._extract_q_opts,
            )
            key_scales = value_scales = None
            if getattr(self, "fp8_kv_cache", False):
                assert isinstance(self.pool, MTPPool)
                assert self.pool.key_scales is not None and self.pool.value_scales is not None
                key_scales = self.pool.key_scales
                value_scales = self.pool.value_scales
            if self.context is None:
                qsa.launch_sparse_paged_gqa(
                    query=self.q_contig,
                    key_cache=self.pool.key_cache,
                    value_cache=self.pool.value_cache,
                    block_table=self.metadata.page_table,
                    request_ids=self.metadata.request_ids,
                    selected_positions=self.selected_positions,
                    query_positions=self.metadata.positions,
                    output=self.attn_heads_out,
                    partial_output=self.partial_output,
                    partial_lse=self.partial_lse,
                    softmax_scale=self.softmax_scale,
                    block_n=16,
                    splits=self.splits,
                    direct_kv_warps=self.direct_kv_warps,
                    key_scales=key_scales,
                    value_scales=value_scales,
                    _prepared=self._qsa_programs,
                )
            else:
                assert (
                    self.q_gathered is not None
                    and self.attn_partial_out is not None
                    and self.attn_lse is not None
                    and self.local_query_positions is not None
                )
                self.local_query_positions.copy_(self.metadata.cache_lengths.to(torch.int64) - 1)
                for start, end, q_g, slice_splits, qsa_progs, combine in self._dcp_attn_slices:
                    count = end - start
                    q_g(self.q_contig[start:end].view(count, -1))
                    if slice_splits <= 1:
                        p_out = None
                        p_lse = None
                    else:
                        assert self.partial_output is not None and self.partial_lse is not None
                        total_q_heads = int(self.q_gathered.shape[1])
                        p_out = self.partial_output.reshape(-1)[
                            : count * slice_splits * total_q_heads * self.head_dim
                        ].view(count, slice_splits, total_q_heads, self.head_dim)
                        p_lse = self.partial_lse.reshape(-1)[
                            : count * slice_splits * total_q_heads
                        ].view(count, slice_splits, total_q_heads)
                    qsa.launch_sparse_paged_gqa(
                        query=self.q_gathered[:count],
                        key_cache=self.pool.key_cache,
                        value_cache=self.pool.value_cache,
                        block_table=self.metadata.page_table,
                        request_ids=self.metadata.request_ids[start:end],
                        selected_positions=self.selected_positions[start:end],
                        query_positions=self.local_query_positions[start:end],
                        output=self.attn_partial_out[:count],
                        output_lse=self.attn_lse[:count],
                        partial_output=p_out,
                        partial_lse=p_lse,
                        softmax_scale=self.softmax_scale,
                        block_n=16,
                        splits=slice_splits,
                        direct_kv_warps=self.direct_kv_warps,
                        key_scales=key_scales,
                        value_scales=value_scales,
                        _prepared=qsa_progs,
                    )
                    combine(self.attn_partial_out[:count], self.attn_lse[:count])
        self.wo_proj(self.attn_heads_out.view(self.rows, self.q_size))
        self._reduce(self.local_attn_out, self.attn_out)

        # Residual update + FFN RMSNorm.
        launch_triton(
            _residual_add_rms_norm_kernel,
            self._res_add_rms_prog,
            (
                self.residual,
                self.attn_out,
                self.weights.ffn_norm,
                self.normed,
                self.residual.stride(0),
                self.attn_out.stride(0),
                self.normed.stride(0),
            ),
            (self.rows, 1, 1),
            **self._res_add_rms_opts,
        )

        # Shortcut / Sequential Latent MoE (routed MXFP4 experts + shared expert).
        if self._persistent_routed is not None and self._persistent_finish is not None:
            if self._persistent_finish.fuse_shared:
                if side_ins is not None and side_outs is not None:
                    assert self._routed_task is not None
                    self._routed_task.join(self.normed, side_ins, side_outs)
                    local_lat = side_outs[0]
                else:
                    local_lat = self._persistent_routed(
                        shortcut_in=self.shortcut_in,
                        valid_or_pos=pos_buf,
                        out_latent=self.local_routed_latent,
                    )
                self._persistent_finish(
                    local_latent=local_lat,
                    shared_local=None,
                    ffn_in=self.normed,
                    valid_or_pos=pos_buf,
                    streams_or_resid=self.residual,
                    out1=self.output_hidden,
                )
            else:
                if side_ins is None and self._routed_task is not None:
                    side_ins = [self.shortcut_in, pos_buf]
                    side_outs = [self.local_routed_latent]
                    self._routed_task.launch(self.residual, side_ins, side_outs)
                self.shared_mlp(self.normed)
                if side_ins is not None and side_outs is not None:
                    assert self._routed_task is not None
                    self._routed_task.join(self.shared_scratch.output, side_ins, side_outs)
                    local_lat = side_outs[0]
                else:
                    local_lat = self._persistent_routed(
                        shortcut_in=self.shortcut_in,
                        valid_or_pos=pos_buf,
                        out_latent=self.local_routed_latent,
                    )
                self._persistent_finish(
                    local_latent=local_lat,
                    shared_local=self.shared_scratch.output,
                    ffn_in=None,
                    valid_or_pos=pos_buf,
                    streams_or_resid=self.residual,
                    out1=self.output_hidden,
                )
        else:
            if early_tiered_demand is not None:
                # Overlap shared_mlp and down_proj with any remaining cold MTP expert H2D DMA.
                self.shared_mlp(self.normed)
                if not self._k_sharded_up and self.fused_moe_ar_in is None:
                    self._reduce(self.shared_scratch.output, self.reduced_shared_out)
                self.down_proj(self.shortcut_in)
                local_ids, local_weights = early_tiered_demand
                self.routed_experts.finish_staged(self.latent_in, local_ids, local_weights)
            else:
                self._run_shortcut_router()
                self.down_proj(self.shortcut_in)
                if self._is_tiered_experts:
                    self.routed_experts(
                        self.latent_in,
                        self.topk_ids,
                        self.topk_weights,
                        prefill_acc=self.tiered_prefill_acc,
                    )
                else:
                    self.routed_experts(self.latent_in, self.topk_ids, self.topk_weights)
                if self.fused_moe_ar_in is not None:
                    self.shared_mlp(self.normed)
            if self.fused_moe_ar_in is not None:
                assert self.fused_moe_ar_out is not None
                fused_cols = int(self.local_routed_latent.shape[1]) + self.dim
                self._reduce(
                    self.fused_moe_ar_in.view(self.rows, fused_cols),
                    self.fused_moe_ar_out.view(self.rows, fused_cols),
                )
            else:
                self._reduce(self.local_routed_latent, self.routed_latent)
            if self._k_sharded_up:
                launch_triton(
                    _rms_norm_slice_kernel,
                    self._rms_latent_prog,
                    (
                        self.routed_latent,
                        self.weights.ffn.routed_expert_norm,
                        self.routed_normed,
                        self.routed_latent.stride(0),
                        self.routed_normed.stride(0),
                    ),
                    (self.rows, 1, 1),
                    **self._rms_latent_opts,
                )
                if early_tiered_demand is None:
                    self.shared_mlp(self.normed)
                if self._fused_addmm_up:
                    assert self._up_weight_t is not None
                    torch.addmm(
                        self.shared_scratch.output,
                        self.routed_normed,
                        self._up_weight_t,
                        out=self.shared_scratch.output,
                    )
                else:
                    assert self.up_proj is not None
                    self.up_proj(self.routed_normed)
                    self.shared_scratch.output.add_(self.routed_out)
                self._reduce(self.shared_scratch.output, self.reduced_shared_out)

                # Final residual add + mtp_norm readout (combined routed+shared update).
                launch_triton(
                    _residual_add_rms_norm_kernel,
                    self._res_add2_rms_prog,
                    (
                        self.residual,
                        self.reduced_shared_out,
                        self.weights.norm,
                        self.output_hidden,
                        self.residual.stride(0),
                        self.reduced_shared_out.stride(0),
                        self.output_hidden.stride(0),
                    ),
                    (self.rows, 1, 1),
                    **self._res_add2_rms_opts,
                )
            else:
                launch_triton(
                    _rms_norm_kernel,
                    self._rms_latent_prog,
                    (
                        self.routed_latent,
                        self.weights.ffn.routed_expert_norm,
                        self.routed_normed,
                        self.routed_latent.stride(0),
                        self.routed_normed.stride(0),
                    ),
                    (self.rows, 1, 1),
                    **self._rms_latent_opts,
                )
                assert self.up_proj is not None
                self.up_proj(self.routed_normed)

                if early_tiered_demand is None and self.fused_moe_ar_in is None:
                    self.shared_mlp(self.normed)
                    self._reduce(self.shared_scratch.output, self.reduced_shared_out)

                # Final residual add + mtp_norm readout.
                launch_triton(
                    _residual_add_two_rms_norm_kernel,
                    self._res_add2_rms_prog,
                    (
                        self.residual,
                        self.routed_out,
                        self.reduced_shared_out,
                        self.weights.norm,
                        self.output_hidden,
                        self.residual.stride(0),
                        self.routed_out.stride(0),
                        self.reduced_shared_out.stride(0),
                        self.output_hidden.stride(0),
                    ),
                    (self.rows, 1, 1),
                    **self._res_add2_rms_opts,
                )

        if compute_logits and self.lm_head_proj is not None:
            self.lm_head_proj(self.output_hidden)


# ---------------------------------------------------------------------------
# Public PreparedMistral5MTP drafter
# ---------------------------------------------------------------------------


class PreparedMistral5MTP:
    """Prepared 1-layer depth-3 MTP drafter for Mistral 5.

    Supports:
    - ``prefill`` / ``absorb``: bulk prompt prefill or fast cache-only
      absorption of ``(token_ids, target_hidden)`` into ``MTPPool`` in fixed
      chunks (arbitrary sequence lengths up to ``max_pages_per_seq * 64``).
    - ``absorb_batch``: GPU-resident batched absorption of accepted draft
      ``(token_ids, target_hidden)`` pairs after speculative verification.
    - ``step``: single-token MTP decode advancing ``MTPPool`` and returning
      post-``mtp_norm`` hidden states, FP32 logits, and greedy draft tokens.
    - ``rollout``: CUDA-graph-capturable depth-3 autoregressive draft proposal
      with zero host syncs and zero dynamic allocations.
    """

    is_local: bool = False

    def __init__(
        self,
        config: Mistral5Config,
        weights: MTPWeights,
        tok_embeddings: torch.Tensor,
        lm_head: object | None,
        pool: MTPPool | LocalMTPPool,
        *,
        donor_kv: SparseMQACacheView | None = None,
        max_batch_size: int = 8,
        max_prefill_tokens: int = 256,
        max_absorb_tokens: int | None = None,
        decode_batch_capacities: Sequence[int] | None = None,
        absorb_capacities: Sequence[int] | None = None,
        prefill_cache_only: bool = False,
        max_pages_per_seq: int = 64,
        default_depth: int = MTP_DEFAULT_DEPTH,
        shard: TensorParallelShard | None = None,
        session: PreparationSession | None = None,
        workspace: ScratchArena | None = None,
        all_reduce: Callable[..., torch.Tensor] | None = None,
        vocab_all_gather: Callable[[torch.Tensor, torch.Tensor], torch.Tensor] | None = None,
        sample_fn: Callable[[torch.Tensor, torch.Tensor], None] | None = None,
        activation_mode: str = "auto",
        prefill_compute_logits: bool = True,
        name: str = "mistral5.mtp",
        context: ContextParallel | None = None,
        fuse_moe_all_reduce: bool = False,
        moe_workspace: ScratchArena | None = None,
        runtime=None,
        mtp_fp8_kv_cache: bool | None = None,
    ) -> None:
        if config.mtp is None:
            raise ValueError("Mistral5Config does not declare an MTP drafter")
        mtp_cfg = config.mtp
        if mtp_cfg.n_layers != 1:
            raise ValueError(f"PreparedMistral5MTP requires n_layers=1, got {mtp_cfg.n_layers}")
        if not mtp_cfg.is_moe:
            raise ValueError("PreparedMistral5MTP requires Latent MoE (is_moe=True)")
        if mtp_cfg.shortcut_moe and (
            not isinstance(weights.ffn, LatentMoEWeights) or weights.ffn.shortcut_norm is None
        ):
            raise ValueError("PreparedMistral5MTP with shortcut_moe=True requires shortcut_norm weights")
        if not isinstance(weights.ffn, LatentMoEWeights):
            raise TypeError("PreparedMistral5MTP requires LatentMoEWeights")
        self.is_local = isinstance(pool, LocalMTPPool)
        if self.is_local:
            if mtp_fp8_kv_cache is True:
                raise ValueError("PreparedMistral5MTP with LocalMTPPool does not support mtp_fp8_kv_cache=True")
            dsa_cfg = effective_mtp_dsa(config, mtp_fp8_kv_cache=False)
        else:
            if not isinstance(pool, MTPPool):
                raise TypeError(f"PreparedMistral5MTP requires MTPPool or LocalMTPPool, got {type(pool).__name__}")
            dsa_cfg = effective_mtp_dsa(config, mtp_fp8_kv_cache=mtp_fp8_kv_cache)
            if pool.fp8_kv_cache != dsa_cfg.fp8_kv_cache:
                raise ValueError(
                    f"PreparedMistral5MTP pool fp8_kv_cache={pool.fp8_kv_cache} does not match "
                    f"resolved MTP DSA fp8_kv_cache={dsa_cfg.fp8_kv_cache}"
                )
            if pool.head_dim != config.head_dim:
                raise ValueError(
                    f"PreparedMistral5MTP pool head_dim={pool.head_dim} does not match "
                    f"config head_dim={config.head_dim}"
                )
        if not self.is_local and weights.attention.indexer is None:
            raise ValueError("PreparedMistral5MTP requires DSA indexer weights when not using LocalMTPPool")
        if weights.global_kv_tap is not None:
            if not mtp_cfg.shortcut_moe:
                raise ValueError("PreparedMistral5MTP with GlobalKVTap requires shortcut_moe=True")
            if context is not None:
                raise ValueError(
                    "PreparedMistral5MTP with GlobalKVTap requires replicated KV caches (context=None)"
                )
            if donor_kv is None:
                raise ValueError("PreparedMistral5MTP with GlobalKVTap weights requires Block 22 donor_kv")
        if max_batch_size <= 0 or max_prefill_tokens <= 0 or max_pages_per_seq <= 0 or default_depth <= 0:
            raise ValueError("MTP capacities and depth must be positive integers")
        if self.is_local and default_depth > MAX_LOCAL_DRAFT_DEPTH:
            raise ValueError(
                f"default_depth {default_depth} exceeds MAX_LOCAL_DRAFT_DEPTH={MAX_LOCAL_DRAFT_DEPTH} "
                "for LocalMTPPool"
            )
        if max_absorb_tokens is not None and (type(max_absorb_tokens) is not int or max_absorb_tokens <= 0):
            raise ValueError("max_absorb_tokens must be a positive integer or None")
        if type(prefill_cache_only) is not bool:
            raise TypeError("prefill_cache_only must be a boolean")

        if decode_batch_capacities is None:
            decode_caps = (int(max_batch_size),)
        else:
            raw_decode = tuple(decode_batch_capacities)
            if not raw_decode or any(type(c) is not int or not 0 < c <= max_batch_size for c in raw_decode):
                raise ValueError(
                    f"decode_batch_capacities must be nonempty integers in [1, {max_batch_size}], "
                    f"got {decode_batch_capacities!r}"
                )
            decode_caps = tuple(sorted(set(raw_decode)))

        absorb_cap_set: set[int] = set()
        if absorb_capacities is not None:
            raw_absorb = tuple(absorb_capacities)
            if not raw_absorb or any(type(c) is not int or not 0 < c <= max_prefill_tokens for c in raw_absorb):
                raise ValueError(
                    f"absorb_capacities must be nonempty integers in [1, {max_prefill_tokens}], "
                    f"got {absorb_capacities!r}"
                )
            absorb_cap_set.update(c for c in raw_absorb if c < max_prefill_tokens)
        if max_absorb_tokens is not None and max_absorb_tokens < max_prefill_tokens:
            absorb_cap_set.add(max_absorb_tokens)
        absorb_caps = tuple(sorted(absorb_cap_set))

        tp_shard = TensorParallelShard(0, 1) if shard is None else shard
        if tp_shard.world_size > 1 and all_reduce is None:
            raise ValueError("TP > 1 PreparedMistral5MTP requires an explicit all_reduce callback")
        if tok_embeddings.device != pool.device:
            raise ValueError("tok_embeddings must reside on the MTPPool device")
        if lm_head is not None and _lm_head_device(lm_head) != pool.device:
            raise ValueError("lm_head must reside on the MTPPool device")

        self.config = config
        self.mtp_cfg = mtp_cfg
        self.dsa_cfg = dsa_cfg
        self.weights = weights
        self.tok_embeddings = tok_embeddings
        self.lm_head = lm_head
        self.pool = pool
        self.max_batch_size = int(max_batch_size)
        self.max_prefill_tokens = int(max_prefill_tokens)
        self.max_pages_per_seq = int(max_pages_per_seq)
        self.default_depth = int(default_depth)
        self.prefill_cache_only = prefill_cache_only
        self.shard = tp_shard
        self.all_reduce = all_reduce
        self.vocab_all_gather = vocab_all_gather
        self.sample_fn = sample_fn
        self.device = pool.device
        self.context = context
        self._dcp_world = 1 if context is None else context.shards.world
        self._dcp_rank_index = (
            torch.zeros((1,), dtype=torch.int64, device=self.device)
            if context is None
            else context.shards.index
        )

        prepared_experts = _ensure_clamped_relu2_experts(weights.ffn.experts, config)
        self._prepared_experts = prepared_experts

        self._owned_session: PreparationSession | None = None
        if session is None:
            self._owned_session = PreparationSession(device=self.device, autotune=False)
            active_session = self._owned_session
        else:
            active_session = session

        self.workspace = ScratchArena(self.device) if workspace is None else workspace

        self._decode_capacities: tuple[int, ...] = decode_caps
        self._decode_lanes: dict[int, _MTPLane] = {}
        mtp_sync_pool: dict[tuple, torch.Tensor] = {}
        for cap in reversed(decode_caps):
            lane_name = f"{name}.decode" if decode_batch_capacities is None else f"{name}.decode{cap}"
            self._decode_lanes[cap] = _MTPLane(
                rows=cap,
                mode="decode",
                max_pages=self.max_pages_per_seq,
                config=config,
                mtp_cfg=mtp_cfg,
                dsa_cfg=dsa_cfg,
                weights=weights,
                prepared_experts=prepared_experts,
                tok_embeddings=tok_embeddings,
                lm_head=lm_head,
                pool=pool,
                donor_kv=donor_kv,
                shard=tp_shard,
                session=active_session,
                workspace=self.workspace,
                all_reduce=all_reduce,
                activation_mode=activation_mode,
                name=lane_name,
                context=context,
                fuse_moe_all_reduce=fuse_moe_all_reduce,
                moe_workspace=moe_workspace,
                runtime=runtime,
                local_sync_pool=mtp_sync_pool,
            )
        self._decode = self._decode_lanes[decode_caps[-1]]

        self._prefill: _MTPCacheWriteLane | _MTPLane
        if prefill_cache_only:
            self._prefill = _MTPCacheWriteLane(
                rows=self.max_prefill_tokens,
                config=config,
                mtp_cfg=mtp_cfg,
                dsa_cfg=dsa_cfg,
                weights=weights,
                tok_embeddings=tok_embeddings,
                pool=pool,
                shard=tp_shard,
                session=active_session,
                workspace=self.workspace,
                all_reduce=all_reduce,
                activation_mode=activation_mode,
                name=f"{name}.prefill",
            )
        else:
            self._prefill = _MTPLane(
                rows=self.max_prefill_tokens,
                mode="prefill",
                max_pages=self.max_pages_per_seq,
                config=config,
                mtp_cfg=mtp_cfg,
                dsa_cfg=dsa_cfg,
                weights=weights,
                prepared_experts=prepared_experts,
                tok_embeddings=tok_embeddings,
                lm_head=lm_head if prefill_compute_logits else None,
                pool=pool,
                donor_kv=donor_kv,
                shard=tp_shard,
                session=active_session,
                workspace=self.workspace,
                all_reduce=all_reduce,
                activation_mode=activation_mode,
                name=f"{name}.prefill",
                context=context,
                fuse_moe_all_reduce=fuse_moe_all_reduce,
            )

        shared_absorb_buffers = self._prefill.cache_write_buffers()
        self._absorb_lanes: dict[int, _MTPCacheWriteLane] = {}
        for cap in reversed(absorb_caps):
            lane_name = f"{name}.absorb" if absorb_capacities is None else f"{name}.absorb{cap}"
            self._absorb_lanes[cap] = _MTPCacheWriteLane(
                rows=cap,
                config=config,
                mtp_cfg=mtp_cfg,
                dsa_cfg=dsa_cfg,
                weights=weights,
                tok_embeddings=tok_embeddings,
                pool=pool,
                shard=tp_shard,
                session=active_session,
                workspace=self.workspace,
                all_reduce=all_reduce,
                activation_mode=activation_mode,
                name=lane_name,
                buffers=shared_absorb_buffers.rows(cap),
            )
        self._absorb_capacities: tuple[int, ...] = (*absorb_caps, self.max_prefill_tokens)
        if max_absorb_tokens is not None and max_absorb_tokens in self._absorb_lanes:
            self._absorb: _MTPCacheWriteLane | None = self._absorb_lanes[max_absorb_tokens]
        elif absorb_caps:
            self._absorb = self._absorb_lanes[absorb_caps[-1]]
        else:
            self._absorb = None

        # Full-vocab staging buffer when vocab_all_gather is used on TP > 1; smaller decode lanes slice [:rows].
        self._full_logits: torch.Tensor | None = None
        if lm_head is not None and vocab_all_gather is not None:
            logits_dtype = torch.float32 if config.unemb_logits_in_fp32 else torch.bfloat16
            self._full_logits = torch.zeros(
                (self.max_batch_size, config.vocab_size), dtype=logits_dtype, device=self.device
            )

        # Fixed rollout output buffers for zero-allocation CUDA graph capture.
        self._rollout_draft_tokens = torch.zeros(
            (self.max_batch_size, self.default_depth), dtype=torch.int64, device=self.device
        )
        self._rollout_hidden = torch.zeros(
            (self.max_batch_size, self.default_depth, config.dim), dtype=torch.bfloat16, device=self.device
        )

        # Prepare rollout and batch-absorption helper Triton kernels.
        self._init_rollout_cache: dict[tuple[int, int, int], object] = {}
        self._advance_rollout_cache: dict[tuple[int, int, bool], object] = {}
        self._pack_absorb_cache: dict[tuple[int, int, int, int], object] = {}
        self._pack_absorb_packed_cache: dict[
            tuple[
                int,
                int,
                int,
                int,
                torch.dtype,
                torch.dtype,
                torch.dtype,
                torch.dtype,
                torch.dtype,
                torch.dtype,
                torch.dtype,
            ],
            object,
        ] = {}
        # Pre-warm canonical rollout kernels immediately so CUDA graph capture never compiles.
        if not self.is_local:
            for cap, lane in self._decode_lanes.items():
                self._get_init_rollout_prog(lane, cap, self.max_pages_per_seq)
                self._get_advance_rollout_prog(lane, cap, True)
                self._get_advance_rollout_prog(lane, cap, False)
            if 1 not in self._decode_lanes:
                lane_1 = self.decode_lane(1)
                self._get_init_rollout_prog(lane_1, 1, self.max_pages_per_seq)
                self._get_advance_rollout_prog(lane_1, 1, True)
                self._get_advance_rollout_prog(lane_1, 1, False)

    @property
    def decode_capacities(self) -> tuple[int, ...]:
        """Sorted batch capacities prepared as full MTP decode lanes."""
        return self._decode_capacities

    @property
    def absorb_capacities(self) -> tuple[int, ...]:
        """Sorted token capacities prepared for MTP cache-write absorption."""
        return self._absorb_capacities

    def decode_lane(self, batch: int) -> _MTPLane:
        """Return the smallest prepared MTP decode lane covering ``batch`` sequences."""
        if type(batch) is not int or batch <= 0:
            raise ValueError(f"MTP decode batch must be a positive integer, got {batch!r}")
        for cap in self._decode_capacities:
            if batch <= cap:
                return self._decode_lanes[cap]
        raise ValueError(f"MTP decode batch {batch} exceeds max prepared capacity {self._decode_capacities[-1]}")

    def absorb_lane(self, tokens: int) -> _MTPCacheWriteLane:
        """Return the smallest prepared MTP cache-write lane covering ``tokens`` entries."""
        if type(tokens) is not int or tokens <= 0:
            raise ValueError(f"MTP absorb token count must be a positive integer, got {tokens!r}")
        for cap in self._absorb_capacities:
            if tokens <= cap:
                return self._prefill if cap == self.max_prefill_tokens else self._absorb_lanes[cap]
        raise ValueError(f"MTP absorb tokens {tokens} exceed max_prefill_tokens {self.max_prefill_tokens}")

    def full_logits_buffer(self, rows: int) -> torch.Tensor:
        """Return a contiguous offset-zero full-vocabulary logit buffer for ``rows`` sequences."""
        if self._full_logits is None:
            raise RuntimeError("full_logits_buffer requires lm_head and vocab_all_gather")
        capacity = int(self._full_logits.shape[0])
        if type(rows) is not int or not 0 < rows <= capacity:
            raise ValueError(f"MTP full_logits rows {rows!r} must lie in [1, {capacity}]")
        return self._full_logits[:rows]

    def close(self) -> None:
        """Release side-stream tasks and any internally owned PreparationSession."""
        for lane in self._decode_lanes.values():
            lane.close()
        if self._owned_session is not None:
            self._owned_session.close()
            self._owned_session = None

    def __enter__(self) -> PreparedMistral5MTP:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def rebind_pool(self, pool: MTPPool | LocalMTPPool) -> None:
        """Bind replacement paged KV+DSA or local ring-buffer cache views across all lanes."""
        if not isinstance(pool, (MTPPool, LocalMTPPool)) or isinstance(pool, LocalMTPPool) != self.is_local:
            expected = "LocalMTPPool" if self.is_local else "MTPPool"
            raise TypeError(f"rebind_pool requires {expected}, got {type(pool).__name__}")
        if pool.device != self.device:
            raise ValueError(f"rebind_pool device {pool.device} != MTP device {self.device}")
        if self.is_local:
            assert isinstance(pool, LocalMTPPool) and isinstance(self.pool, LocalMTPPool)
            if pool.window_size != self.pool.window_size:
                raise ValueError(
                    f"rebind_pool window_size {pool.window_size} != prepared window_size {self.pool.window_size}"
                )
        else:
            assert isinstance(pool, MTPPool) and isinstance(self.pool, MTPPool)
            if pool.fp8_kv_cache != self.pool.fp8_kv_cache:
                raise ValueError(
                    f"Cannot rebind PreparedMistral5MTP prepared for fp8_kv_cache={self.pool.fp8_kv_cache} "
                    f"to a pool with fp8_kv_cache={pool.fp8_kv_cache}"
                )
            if pool.head_dim != self.pool.head_dim:
                raise ValueError("Replacement MTPPool must match prepared head_dim")
        self.pool = pool
        for lane in self._decode_lanes.values():
            lane.rebind_pool(pool)
        self._prefill.rebind_pool(pool)
        for lane in self._absorb_lanes.values():
            lane.rebind_pool(pool)

    def rebind_donor_kv(self, donor_kv: SparseMQACacheView) -> None:
        """Bind a replacement Block 22 FP8 donor KV view across all GlobalKVTap lanes."""
        if self.weights.global_kv_tap is None:
            raise RuntimeError("PreparedMistral5MTP.rebind_donor_kv requires GlobalKVTap weights")
        for lane in self._decode_lanes.values():
            lane.rebind_donor_kv(donor_kv)
        if isinstance(self._prefill, _MTPLane):
            self._prefill.rebind_donor_kv(donor_kv)

    def disposable_tensors(self) -> list[torch.Tensor]:
        """Return disposable CUDA scratch buffers owned by this MTP drafter for export zero-ranging."""
        tensors: list[torch.Tensor] = []
        seen: set[int] = set()
        lanes: tuple[_MTPCacheWriteLane, ...] = (
            *self._decode_lanes.values(),
            self._prefill,
            *self._absorb_lanes.values(),
        )
        for lane in lanes:
            for item in lane.disposable_tensors():
                if id(item) not in seen:
                    seen.add(id(item))
                    tensors.append(item)
        for item in (self._full_logits, self._rollout_draft_tokens, self._rollout_hidden):
            if isinstance(item, torch.Tensor) and item.is_cuda and id(item) not in seen:
                seen.add(id(item))
                tensors.append(item)
        return tensors

    def _get_init_rollout_prog(self, lane: _MTPLane, src_batch: int, src_pages: int):
        key = (lane.rows, src_batch, src_pages)
        entry = self._init_rollout_cache.get(key)
        if entry is None:
            block_d = triton.next_power_of_2(self.config.dim)
            block_p = min(256, triton.next_power_of_2(self.max_pages_per_seq))
            opts = dict(
                SRC_BATCH=src_batch,
                MAX_BATCH=lane.rows,
                DIM=self.config.dim,
                SRC_PAGES=src_pages,
                MAX_PAGES=self.max_pages_per_seq,
                PAGE_SIZE=MTP_PAGE_SIZE,
                WORLD=self._dcp_world,
                BLOCK_D=block_d,
                BLOCK_P=block_p,
                num_warps=4,
            )
            prog = prepare_triton(
                _init_rollout_state_kernel,
                (
                    lane.token_ids[:src_batch],
                    lane.input_hidden[:src_batch],
                    lane.metadata.positions[:src_batch],
                    lane.metadata.page_table[:src_batch, :src_pages],
                    lane.token_ids,
                    lane.input_hidden,
                    lane.metadata.positions,
                    lane.metadata.slot_mapping,
                    lane.metadata.cache_lengths,
                    lane.metadata.page_table,
                    self._dcp_rank_index,
                    lane.input_hidden.stride(0),
                    lane.metadata.page_table.stride(0),
                    lane.metadata.page_table.stride(0),
                ),
                (lane.rows, 1, 1),
                **opts,
            ).compiled
            entry = (prog, opts)
            self._init_rollout_cache[key] = entry
        return entry

    def _get_advance_rollout_prog(self, lane: _MTPLane, src_batch: int, advance: bool):
        key = (lane.rows, src_batch, advance)
        entry = self._advance_rollout_cache.get(key)
        if entry is None:
            block_d = triton.next_power_of_2(self.config.dim)
            opts = dict(
                SRC_BATCH=src_batch,
                MAX_BATCH=lane.rows,
                DIM=self.config.dim,
                MAX_PAGES=self.max_pages_per_seq,
                PAGE_SIZE=MTP_PAGE_SIZE,
                WORLD=self._dcp_world,
                ADVANCE=advance,
                BLOCK_D=block_d,
                num_warps=4,
            )
            dummy_step_tok = lane.draft_tokens_step if lane.draft_tokens_step is not None else lane.token_ids
            prog = prepare_triton(
                _advance_rollout_step_kernel,
                (
                    dummy_step_tok,
                    lane.output_hidden,
                    lane.token_ids,
                    lane.input_hidden,
                    lane.metadata.positions,
                    lane.metadata.slot_mapping,
                    lane.metadata.cache_lengths,
                    lane.metadata.page_table,
                    self._rollout_draft_tokens,
                    self._rollout_hidden,
                    self._dcp_rank_index,
                    self._rollout_draft_tokens.stride(0),
                    self._rollout_hidden.stride(0),
                    self._rollout_hidden.stride(1),
                    lane.metadata.page_table.stride(0),
                    0,
                ),
                (lane.rows, 1, 1),
                **opts,
            ).compiled
            entry = (prog, opts)
            self._advance_rollout_cache[key] = entry
        return entry

    def _sample_decode_tokens(self, lane: _MTPLane, out_tokens: torch.Tensor) -> torch.Tensor:
        """Select draft tokens from ``lane``'s logits without host syncs."""
        assert lane.logits is not None
        if self.sample_fn is not None:
            self.sample_fn(lane.logits, out_tokens)
            return lane.logits
        if self.vocab_all_gather is not None:
            full_logits = self.vocab_all_gather(lane.logits, self.full_logits_buffer(lane.rows))
            torch.argmax(full_logits, dim=-1, out=out_tokens)
            return full_logits
        torch.argmax(lane.logits, dim=-1, out=out_tokens)
        return lane.logits

    @torch.no_grad()
    def prefill(
        self,
        token_ids: torch.Tensor,
        hidden_states: torch.Tensor,
        *,
        page_table: torch.Tensor,
        start_position: int = 0,
        cache_only: bool = False,
        compute_logits: bool = False,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        """Run bulk prefill or cache-only absorption for a single sequence in fixed chunks.

        ``token_ids`` has shape ``[T]`` (int64) and ``hidden_states`` has shape
        ``[T, dim]`` (BF16, the target backbone's post-readout, post-norm output).
        ``page_table`` has shape ``[P]`` or ``[1, P]`` (int32).

        When ``cache_only=True``, only BF16 KV and FP8 DSA index K entries are
        written into ``self.pool`` (skipping DSA scoring, Sparse MQA, MoE, and
        readout). Otherwise returns ``(output_hidden [T, dim], logits_or_None)``.
        Standalone callers with ``GlobalKVTap`` attached and ``cache_only=False``
        must invoke ``self._prefill.global_kv_tap.prepare_round_slots(...)``
        beforehand (otherwise ``k_limit`` stays 0 and only the virtual sink contributes).
        """
        if self.is_local:
            raise RuntimeError(
                "PreparedMistral5MTP.prefill requires a paged MTPPool; "
                "use absorb_batch(..., state_rows=...) with LocalMTPPool"
            )
        if not cache_only and not isinstance(self._prefill, _MTPLane):
            raise RuntimeError(
                "PreparedMistral5MTP.prefill(cache_only=False) requires prefill_cache_only=False"
            )
        if token_ids.ndim != 1:
            raise ValueError(f"prefill expects 1D token_ids [T], got {tuple(token_ids.shape)}")
        seq_len = int(token_ids.shape[0])
        if tuple(hidden_states.shape) != (seq_len, self.config.dim):
            raise ValueError(
                f"hidden_states must have shape {(seq_len, self.config.dim)}, got {tuple(hidden_states.shape)}"
            )
        if seq_len == 0:
            return (None, None)
        if start_position < 0:
            raise ValueError(f"start_position must be non-negative, got {start_position}")

        pt_1d = page_table.reshape(-1).to(device=self.device, dtype=torch.int32).contiguous()
        pages_avail = int(pt_1d.shape[0])
        if pages_avail > self.max_pages_per_seq:
            raise ValueError(
                f"page_table width {pages_avail} exceeds max_pages_per_seq {self.max_pages_per_seq}"
            )
        page_tokens = MTP_PAGE_SIZE if self.context is None else self.context.shards.page_tokens
        if start_position + seq_len > pages_avail * page_tokens:
            raise ValueError(
                f"Sequence extent {start_position + seq_len} exceeds page_table capacity {pages_avail * page_tokens}"
            )

        chunk_cap = self.max_prefill_tokens
        tok_dev = token_ids.to(device=self.device, dtype=torch.int64).contiguous()
        hid_dev = hidden_states.to(device=self.device, dtype=torch.bfloat16).contiguous()

        if cache_only:
            for offset in range(0, seq_len, chunk_cap):
                count = min(chunk_cap, seq_len - offset)
                pos_start = start_position + offset
                pos_vec = torch.arange(pos_start, pos_start + count, dtype=torch.int64, device=self.device)
                if self.context is None:
                    page_cols = pos_vec // MTP_PAGE_SIZE
                    phys_pages = pt_1d[page_cols].to(torch.int64)
                    slots = phys_pages * MTP_PAGE_SIZE + (pos_vec % MTP_PAGE_SIZE)
                else:
                    slots = self.context.shards.token_slots(pos_vec, pt_1d.unsqueeze(0))

                write_lane = self.absorb_lane(count)
                write_lane.token_ids[:count].copy_(tok_dev[offset : offset + count])
                write_lane.input_hidden[:count].copy_(hid_dev[offset : offset + count])
                write_lane.slot_mapping[:count].copy_(slots)
                if count < write_lane.rows:
                    write_lane.token_ids[count:].zero_()
                    write_lane.input_hidden[count:].zero_()
                    write_lane.slot_mapping[count:].fill_(-1)
                write_lane.run_cache_write()
            return (None, None)

        lane = self._prefill
        assert isinstance(lane, _MTPLane)

        # Broadcast single-sequence page table into prefill lane metadata.
        lane.metadata.page_table.fill_(-1)
        lane.metadata.page_table[0, :pages_avail].copy_(pt_1d)
        if not lane.metadata.shared_page_table:
            lane.metadata.indexer_page_table.fill_(-1)
            lane.metadata.indexer_page_table[:, :pages_avail].copy_(pt_1d.unsqueeze(0))
        lane.metadata.request_ids.zero_()

        out_hidden = torch.empty((seq_len, self.config.dim), dtype=torch.bfloat16, device=self.device)
        out_logits = (
            None
            if (not compute_logits or lane.logits is None)
            else torch.empty((seq_len, lane.logits.shape[1]), dtype=lane.logits.dtype, device=self.device)
        )

        for offset in range(0, seq_len, chunk_cap):
            count = min(chunk_cap, seq_len - offset)
            pos_start = start_position + offset
            pos_vec = torch.arange(pos_start, pos_start + count, dtype=torch.int64, device=self.device)
            if self.context is None:
                page_cols = pos_vec // MTP_PAGE_SIZE
                phys_pages = pt_1d[page_cols].to(torch.int64)
                slots = phys_pages * MTP_PAGE_SIZE + (pos_vec % MTP_PAGE_SIZE)
                cache_lens = (pos_vec + 1).to(torch.int32)
            else:
                slots = self.context.shards.token_slots(pos_vec, lane.metadata.page_table[:1])
                cache_lens = self.context.shards.local_tokens(pos_vec + 1).to(torch.int32)

            lane.token_ids[:count].copy_(tok_dev[offset : offset + count])
            lane.input_hidden[:count].copy_(hid_dev[offset : offset + count])
            lane.metadata.positions[:count].copy_(pos_vec)
            lane.metadata.slot_mapping[:count].copy_(slots)
            lane.metadata.cache_lengths[:count].copy_(cache_lens)
            if count < chunk_cap:
                lane.token_ids[count:].zero_()
                lane.input_hidden[count:].zero_()
                lane.metadata.positions[count:].fill_(-1)
                lane.metadata.slot_mapping[count:].fill_(-1)
                lane.metadata.cache_lengths[count:].zero_()

            lane.run_full(compute_logits=compute_logits)
            out_hidden[offset : offset + count].copy_(lane.output_hidden[:count])
            if out_logits is not None and lane.logits is not None:
                out_logits[offset : offset + count].copy_(lane.logits[:count])

        return out_hidden, out_logits

    @torch.no_grad()
    def absorb(
        self,
        token_ids: torch.Tensor,
        hidden_states: torch.Tensor,
        *,
        page_table: torch.Tensor,
        start_position: int = 0,
    ) -> None:
        """Absorb ``(token_ids, target_hidden)`` pairs into MTP BF16 KV and DSA index caches."""
        if self.is_local:
            raise RuntimeError(
                "PreparedMistral5MTP.absorb requires a paged MTPPool; "
                "use absorb_batch(..., state_rows=...) with LocalMTPPool"
            )
        self.prefill(
            token_ids,
            hidden_states,
            page_table=page_table,
            start_position=start_position,
            cache_only=True,
            compute_logits=False,
        )

    @torch.no_grad()
    def absorb_batch(
        self,
        token_ids: torch.Tensor,
        hidden_states: torch.Tensor,
        *,
        start_positions: torch.Tensor,
        counts: torch.Tensor,
        page_tables: torch.Tensor | None = None,
        state_rows: torch.Tensor | None = None,
    ) -> None:
        """Absorb variable-count accepted ``(token_ids, target_hidden)`` pairs across a batch.

        Standalone callers capturing ``absorb_batch`` inside a ``torch.cuda.CUDAGraph`` must run
        one eager warmup call for each ``(batch, width)`` specialization beforehand so the
        on-demand pack kernel (``_pack_absorb_local_batch_kernel`` or
        ``_pack_absorb_batch_kernel``) is compiled into ``_pack_absorb_cache`` before capture.
        """
        if token_ids.ndim != 2 or hidden_states.ndim != 3:
            raise ValueError("absorb_batch expects token_ids [B, W] and hidden_states [B, W, dim]")
        batch, width = (int(d) for d in token_ids.shape)
        if tuple(hidden_states.shape) != (batch, width, self.config.dim):
            raise ValueError("absorb_batch hidden_states shape mismatch")
        if batch <= 0 or width <= 0:
            raise ValueError("absorb_batch requires positive batch and width")
        if batch * width > self.max_prefill_tokens:
            raise ValueError(
                f"absorb_batch tokens {batch * width} exceed max_prefill_tokens {self.max_prefill_tokens}"
            )

        total_tokens = batch * width
        lane = self.absorb_lane(total_tokens)
        lane_rows = lane.rows

        if self.is_local:
            assert isinstance(self.pool, LocalMTPPool)
            if state_rows is None or int(state_rows.shape[0]) != batch:
                raise ValueError("local-window absorb_batch requires state_rows [B]")
            assert lane.local_state_rows is not None and lane.local_positions is not None
            key = (-lane_rows, batch, width, self.pool.window_size)
            entry = self._pack_absorb_cache.get(key)
            if entry is None:
                opts = dict(
                    BATCH=batch,
                    WIDTH=width,
                    MAX_TOKENS=lane_rows,
                    WINDOW_SIZE=self.pool.window_size,
                    DIM=self.config.dim,
                    BLOCK_D=triton.next_power_of_2(self.config.dim),
                    num_warps=4,
                )
                prog = prepare_triton(
                    _pack_absorb_local_batch_kernel,
                    (
                        token_ids,
                        hidden_states,
                        start_positions,
                        counts,
                        state_rows,
                        lane.token_ids,
                        lane.input_hidden,
                        lane.local_state_rows,
                        lane.local_positions,
                        token_ids.stride(0),
                        token_ids.stride(1),
                        hidden_states.stride(0),
                        hidden_states.stride(1),
                    ),
                    (lane_rows, 1, 1),
                    **opts,
                ).compiled
                entry = (prog, opts)
                self._pack_absorb_cache[key] = entry
            prog, opts = entry
            launch_triton(
                _pack_absorb_local_batch_kernel,
                prog,
                (
                    token_ids,
                    hidden_states,
                    start_positions,
                    counts,
                    state_rows,
                    lane.token_ids,
                    lane.input_hidden,
                    lane.local_state_rows,
                    lane.local_positions,
                    token_ids.stride(0),
                    token_ids.stride(1),
                    hidden_states.stride(0),
                    hidden_states.stride(1),
                ),
                (lane_rows, 1, 1),
                **opts,
            )
            lane.run_cache_write()
            return

        assert page_tables is not None and lane.slot_mapping is not None
        src_pages = int(page_tables.shape[1])
        if int(page_tables.shape[0]) != batch or src_pages > self.max_pages_per_seq:
            raise ValueError("absorb_batch page_tables shape mismatch")

        key = (lane_rows, batch, width, src_pages)
        entry = self._pack_absorb_cache.get(key)
        if entry is None:
            opts = dict(
                BATCH=batch,
                WIDTH=width,
                MAX_TOKENS=lane_rows,
                DIM=self.config.dim,
                MAX_PAGES=src_pages,
                PAGE_SIZE=MTP_PAGE_SIZE,
                WORLD=self._dcp_world,
                BLOCK_D=triton.next_power_of_2(self.config.dim),
                num_warps=4,
            )
            prog = prepare_triton(
                _pack_absorb_batch_kernel,
                (
                    token_ids,
                    hidden_states,
                    start_positions,
                    counts,
                    page_tables,
                    lane.token_ids,
                    lane.input_hidden,
                    lane.slot_mapping,
                    self._dcp_rank_index,
                    token_ids.stride(0),
                    token_ids.stride(1),
                    hidden_states.stride(0),
                    hidden_states.stride(1),
                    page_tables.stride(0),
                ),
                (lane_rows, 1, 1),
                **opts,
            ).compiled
            entry = (prog, opts)
            self._pack_absorb_cache[key] = entry
        prog, opts = entry
        launch_triton(
            _pack_absorb_batch_kernel,
            prog,
            (
                token_ids,
                hidden_states,
                start_positions,
                counts,
                page_tables,
                lane.token_ids,
                lane.input_hidden,
                lane.slot_mapping,
                self._dcp_rank_index,
                token_ids.stride(0),
                token_ids.stride(1),
                hidden_states.stride(0),
                hidden_states.stride(1),
                page_tables.stride(0),
            ),
            (lane_rows, 1, 1),
            **opts,
        )
        lane.run_cache_write()

    @torch.no_grad()
    def absorb_packed(
        self,
        token_ids: torch.Tensor,
        hidden_states: torch.Tensor,
        previous_hidden: torch.Tensor,
        *,
        row_ids: torch.Tensor,
        row_starts: torch.Tensor,
        start_positions: torch.Tensor,
        active: torch.Tensor,
        page_tables: torch.Tensor,
    ) -> None:
        """Absorb ragged packed multi-request prefill ``(token[t], hidden[t-1])`` pairs into MTP caches.

        Operates directly on ``P`` packed rows (avoiding rectangular ``[B, W_req]`` expansion when
        ``B * W_req > P``) with zero host syncs. Fresh prompts (``start_positions[b] == 0``) skip
        their leading token ``local == 0``; continuing prompts (``start_positions[b] > 0``) pair
        ``local == 0`` with ``previous_hidden[b]``. Padded tail positions (``row_ids[t] < 0``) and
        inactive lanes emit ``slot = -1`` without mutating MTP caches.
        """
        if self.is_local:
            raise RuntimeError(
                "PreparedMistral5MTP.absorb_packed requires a paged MTPPool "
                "and is not supported with --mtp-local-window"
            )
        if token_ids.ndim != 1 or hidden_states.ndim != 2 or previous_hidden.ndim != 2:
            raise ValueError(
                "absorb_packed expects token_ids [P], hidden_states [P, dim], and previous_hidden [B, dim]"
            )
        packed_tokens = int(token_ids.shape[0])
        batch = int(previous_hidden.shape[0])
        if packed_tokens <= 0 or batch <= 0:
            raise ValueError("absorb_packed requires positive packed_tokens and batch")
        if packed_tokens > self.max_prefill_tokens:
            raise ValueError(
                f"absorb_packed tokens {packed_tokens} exceed max_prefill_tokens {self.max_prefill_tokens}"
            )
        if tuple(hidden_states.shape) != (packed_tokens, self.config.dim):
            raise ValueError("absorb_packed hidden_states shape mismatch")
        if int(previous_hidden.shape[1]) != self.config.dim:
            raise ValueError("absorb_packed previous_hidden dim mismatch")
        if tuple(row_ids.shape) != (packed_tokens,):
            raise ValueError("absorb_packed row_ids shape mismatch")
        if tuple(row_starts.shape) != (batch,) or tuple(start_positions.shape) != (batch,) or tuple(active.shape) != (batch,):
            raise ValueError("absorb_packed per-row metadata shape mismatch")
        src_pages = int(page_tables.shape[1])
        if int(page_tables.shape[0]) != batch or src_pages > self.max_pages_per_seq:
            raise ValueError("absorb_packed page_tables shape mismatch")
        if (
            not token_ids.is_contiguous()
            or not row_ids.is_contiguous()
            or not row_starts.is_contiguous()
            or not start_positions.is_contiguous()
            or not active.is_contiguous()
            or hidden_states.stride(1) != 1
            or previous_hidden.stride(1) != 1
            or page_tables.stride(1) != 1
        ):
            raise ValueError(
                "absorb_packed requires contiguous 1D metadata/tokens and unit inner stride on 2D inputs"
            )

        lane = self.absorb_lane(packed_tokens)
        assert lane.slot_mapping is not None
        lane_rows = lane.rows
        active_i32 = active if active.dtype == torch.int32 else active.to(torch.int32)
        key = (
            lane_rows,
            batch,
            packed_tokens,
            src_pages,
            token_ids.dtype,
            hidden_states.dtype,
            previous_hidden.dtype,
            row_ids.dtype,
            row_starts.dtype,
            start_positions.dtype,
            page_tables.dtype,
        )
        entry = self._pack_absorb_packed_cache.get(key)
        if entry is None:
            opts = dict(
                BATCH=batch,
                PACKED_TOKENS=packed_tokens,
                MAX_TOKENS=lane_rows,
                DIM=self.config.dim,
                MAX_PAGES=src_pages,
                PAGE_SIZE=MTP_PAGE_SIZE,
                WORLD=self._dcp_world,
                BLOCK_D=triton.next_power_of_2(self.config.dim),
                num_warps=4,
            )
            prog = prepare_triton(
                _pack_absorb_packed_kernel,
                (
                    token_ids,
                    hidden_states,
                    previous_hidden,
                    row_ids,
                    row_starts,
                    start_positions,
                    active_i32,
                    page_tables,
                    lane.token_ids,
                    lane.input_hidden,
                    lane.slot_mapping,
                    self._dcp_rank_index,
                    hidden_states.stride(0),
                    previous_hidden.stride(0),
                    page_tables.stride(0),
                ),
                (lane_rows, 1, 1),
                **opts,
            ).compiled
            entry = (prog, opts)
            self._pack_absorb_packed_cache[key] = entry
        prog, opts = entry
        launch_triton(
            _pack_absorb_packed_kernel,
            prog,
            (
                token_ids,
                hidden_states,
                previous_hidden,
                row_ids,
                row_starts,
                start_positions,
                active_i32,
                page_tables,
                lane.token_ids,
                lane.input_hidden,
                lane.slot_mapping,
                self._dcp_rank_index,
                hidden_states.stride(0),
                previous_hidden.stride(0),
                page_tables.stride(0),
            ),
            (lane_rows, 1, 1),
            **opts,
        )
        lane.run_cache_write()

    @torch.no_grad()
    def step(
        self,
        token_ids: torch.Tensor,
        hidden_states: torch.Tensor,
        metadata: MTPMetadata,
        *,
        compute_logits: bool = True,
        out_hidden: torch.Tensor | None = None,
        out_logits: torch.Tensor | None = None,
        out_tokens: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        """Execute one single-token MTP decode step for ``B <= max_batch_size`` requests.

        Advances ``self.pool`` at ``metadata.slot_mapping`` and returns
        ``(next_hidden [B, dim], logits_or_None, draft_tokens_or_None)``.
        When called with fixed device buffers and ``out_*`` destinations, performs
        zero allocations and zero host syncs. Standalone callers with
        ``GlobalKVTap`` attached must invoke
        ``self.decode_lane(batch).global_kv_tap.prepare_round_slots(...)``
        beforehand (otherwise ``k_limit`` stays 0 and only the virtual sink contributes).
        """
        if self.is_local:
            raise RuntimeError(
                "PreparedMistral5MTP.step requires a paged MTPPool; "
                "use decode_lane(batch).run_full(local_step_idx=...) with LocalMTPPool"
            )
        if token_ids.ndim != 1 or hidden_states.ndim != 2:
            raise ValueError("step expects token_ids [B] and hidden_states [B, dim]")
        batch = int(token_ids.shape[0])
        if not 0 < batch <= self._decode_capacities[-1]:
            raise ValueError(f"step batch {batch} must lie in [1, {self._decode_capacities[-1]}]")
        if tuple(hidden_states.shape) != (batch, self.config.dim):
            raise ValueError("step hidden_states shape mismatch")
        src_pages = int(metadata.page_table.shape[1])
        if int(metadata.page_table.shape[0]) != batch or src_pages > self.max_pages_per_seq:
            raise ValueError("step metadata page_table shape mismatch")

        d = self.decode_lane(batch)
        d.token_ids[:batch].copy_(token_ids)
        d.input_hidden[:batch].copy_(hidden_states)
        d.metadata.positions[:batch].copy_(metadata.positions)
        d.metadata.slot_mapping[:batch].copy_(metadata.slot_mapping)
        d.metadata.cache_lengths[:batch].copy_(metadata.cache_lengths)
        d.metadata.page_table[:batch, :src_pages].copy_(metadata.page_table)
        if src_pages < self.max_pages_per_seq:
            d.metadata.page_table[:batch, src_pages:].fill_(-1)
        if batch < d.rows:
            d.token_ids[batch:].zero_()
            d.input_hidden[batch:].zero_()
            d.metadata.positions[batch:].fill_(-1)
            d.metadata.slot_mapping[batch:].fill_(-1)
            d.metadata.cache_lengths[batch:].zero_()
            d.metadata.page_table[batch:].fill_(-1)

        d.run_full(compute_logits=compute_logits)

        if out_hidden is not None:
            out_hidden.copy_(d.output_hidden[:batch])
            hidden_res = out_hidden
        else:
            hidden_res = d.output_hidden[:batch]

        if not compute_logits or d.logits is None:
            return hidden_res, None, None

        assert d.draft_tokens_step is not None
        logits_full = self._sample_decode_tokens(d, d.draft_tokens_step)
        if out_logits is not None:
            out_logits.copy_(logits_full[:batch])
            logits_res = out_logits
        else:
            logits_res = logits_full[:batch]

        if out_tokens is not None:
            out_tokens.copy_(d.draft_tokens_step[:batch])
            tokens_res = out_tokens
        else:
            tokens_res = d.draft_tokens_step[:batch]

        return hidden_res, logits_res, tokens_res

    @torch.no_grad()
    def rollout(
        self,
        token_ids: torch.Tensor,
        hidden_states: torch.Tensor,
        *,
        positions: torch.Tensor,
        page_table: torch.Tensor,
        depth: int | None = None,
        out_draft_tokens: torch.Tensor | None = None,
        out_hidden: torch.Tensor | None = None,
        out_logits: torch.Tensor | None = None,
    ) -> MTPRolloutOutputs:
        """Run ``depth`` (default 3) chained autoregressive MTP steps completely on GPU.

        Capturable inside a single ``torch.cuda.CUDAGraph`` with zero host syncs
        and zero dynamic allocations. Does not mutate caller ``token_ids``,
        ``hidden_states``, ``positions``, or ``page_table``. Standalone callers
        with ``GlobalKVTap`` attached must invoke
        ``self.decode_lane(batch).global_kv_tap.prepare_round_slots(...)``
        beforehand (otherwise ``k_limit`` stays 0 and only the virtual sink contributes).
        """
        if self.is_local:
            raise RuntimeError(
                "PreparedMistral5MTP.rollout requires a paged MTPPool; "
                "local-window drafting executes per-step via decode_lane(batch).run_full(local_step_idx=...)"
            )
        steps = self.default_depth if depth is None else int(depth)
        if steps <= 0:
            raise ValueError(f"rollout depth must be positive, got {steps}")
        if self._decode.logits is None or self._decode.draft_tokens_step is None:
            raise ValueError("rollout requires lm_head weights to propose draft tokens")
        if token_ids.ndim != 1 or hidden_states.ndim != 2 or positions.ndim != 1 or page_table.ndim != 2:
            raise ValueError(
                "rollout expects token_ids [B], hidden_states [B, dim], positions [B], page_table [B, P]"
            )
        batch = int(token_ids.shape[0])
        src_pages = int(page_table.shape[1])
        if not 0 < batch <= self._decode_capacities[-1]:
            raise ValueError(f"rollout batch {batch} exceeds max prepared capacity {self._decode_capacities[-1]}")
        if (
            tuple(hidden_states.shape) != (batch, self.config.dim)
            or tuple(positions.shape) != (batch,)
            or int(page_table.shape[0]) != batch
            or src_pages > self.max_pages_per_seq
        ):
            raise ValueError("rollout input tensor shapes do not match")

        if out_draft_tokens is None:
            if steps > self.default_depth:
                raise ValueError(
                    f"rollout depth {steps} exceeds preallocated default_depth {self.default_depth}; "
                    "pass caller-owned out_draft_tokens and out_hidden"
                )
            draft_dst = self._rollout_draft_tokens[:batch, :steps]
        else:
            if tuple(out_draft_tokens.shape) != (batch, steps) or out_draft_tokens.dtype != torch.int64:
                raise ValueError(f"out_draft_tokens must be int64 {(batch, steps)}")
            draft_dst = out_draft_tokens

        if out_hidden is None:
            if steps > self.default_depth:
                raise ValueError(
                    f"rollout depth {steps} exceeds preallocated default_depth {self.default_depth}; "
                    "pass caller-owned out_draft_tokens and out_hidden"
                )
            hidden_dst = self._rollout_hidden[:batch, :steps]
        else:
            if tuple(out_hidden.shape) != (batch, steps, self.config.dim) or out_hidden.dtype != torch.bfloat16:
                raise ValueError(f"out_hidden must be BF16 {(batch, steps, self.config.dim)}")
            hidden_dst = out_hidden

        d = self.decode_lane(batch)
        init_prog, init_opts = self._get_init_rollout_prog(d, batch, src_pages)
        launch_triton(
            _init_rollout_state_kernel,
            init_prog,
            (
                token_ids,
                hidden_states,
                positions,
                page_table,
                d.token_ids,
                d.input_hidden,
                d.metadata.positions,
                d.metadata.slot_mapping,
                d.metadata.cache_lengths,
                d.metadata.page_table,
                self._dcp_rank_index,
                hidden_states.stride(0),
                page_table.stride(0),
                d.metadata.page_table.stride(0),
            ),
            (d.rows, 1, 1),
            **init_opts,
        )

        adv_true_prog, adv_true_opts = self._get_advance_rollout_prog(d, batch, True)
        adv_false_prog, adv_false_opts = self._get_advance_rollout_prog(d, batch, False)

        for step_idx in range(steps):
            d.run_full(compute_logits=True)
            assert d.draft_tokens_step is not None
            logits_full = self._sample_decode_tokens(d, d.draft_tokens_step)
            if out_logits is not None:
                out_logits[:, step_idx, :].copy_(logits_full[:batch])

            advance = step_idx + 1 < steps
            prog, opts = (adv_true_prog, adv_true_opts) if advance else (adv_false_prog, adv_false_opts)
            launch_triton(
                _advance_rollout_step_kernel,
                prog,
                (
                    d.draft_tokens_step,
                    d.output_hidden,
                    d.token_ids,
                    d.input_hidden,
                    d.metadata.positions,
                    d.metadata.slot_mapping,
                    d.metadata.cache_lengths,
                    d.metadata.page_table,
                    draft_dst,
                    hidden_dst,
                    self._dcp_rank_index,
                    draft_dst.stride(0),
                    hidden_dst.stride(0),
                    hidden_dst.stride(1),
                    d.metadata.page_table.stride(0),
                    step_idx,
                ),
                (d.rows, 1, 1),
                **opts,
            )

        return MTPRolloutOutputs(
            draft_tokens=draft_dst,
            hidden_states=hidden_dst,
            logits=out_logits,
        )


__all__ = [
    "MTP_DEFAULT_DEPTH",
    "MTP_DSA_AMAX_FLOOR",
    "MTP_INDEX_HEAD_DIM",
    "MTP_INDEX_PAGE_BYTES",
    "MTP_INDEX_ROW_BYTES",
    "MTP_PAGE_SIZE",
    "MTPMetadata",
    "MTPPool",
    "MTPRolloutOutputs",
    "PreparedMistral5MTP",
]
