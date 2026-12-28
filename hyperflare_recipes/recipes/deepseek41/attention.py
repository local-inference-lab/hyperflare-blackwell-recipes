# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Windowed MLA, source-shared compression, and two-level sparse selection."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
import inspect
import itertools
import os
import weakref

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice
from b12x.attention import mla_compress
from b12x.gemm import wo_projection
from b12x.preparation import PreparedCall
from b12x.quantization import mla_norm_mxfp8, mxfp8

from hyperflare_recipes.components import sm103_projection
from hyperflare_recipes.components.attention_output import (
    PreparedGroupedOutputProjection,
    supports_wo_prequantized_out,
)
from hyperflare_recipes.components.collectives import (
    ConcurrentGatherShards,
    PreparedChunkedGatherShards,
    PreparedGatherShards,
    order_barrier,
)
from hyperflare_recipes.components.compressed_mla import (
    PreparedCompressedCacheWriter,
    PreparedCompressedMLA,
    supports_fused_mxfp8_wo,
    supports_prefill_mg_mxfp8_inv_rope_out,
    supports_prefill_mg_q_angles,
    supports_request_ids as _compressed_mla_supports_request_ids,
    supports_split_swa_h24,
)
from hyperflare_recipes.components.dense_epilogues import (
    register_dense_gemm_rope,
    run_encoded_dense_rope,
    run_encoded_projection_rope,
)
from hyperflare_recipes.components.linear import (
    BatchedUnquantizedProjection,
    QuantizedProjection,
    UnquantizedProjection,
    ensure_persistent_flags,
)
from hyperflare_recipes.components.mla_norm_quant import (
    PreparedMLANormQuant,
    dense_bases_with_pads,
    padded_mma_layout,
)
from hyperflare_recipes.components.mxfp4_indexer import (
    PreparedMXFP4Indexer,
    _quantize as _index_quantize,
    _quantize_with_rope as _index_quantize_rope,
    _write as _index_cache_write,
    quantize_q_mxfp4_with_rope,
    supports_mxfp4_request_ids,
    supports_wide_mxfp4_indexer,
)
from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.components.projection_overlap import (
    ConcurrentAttentionAux,
    _run_encoded_with_rope,
    _run_mxfp8_with_rope,
    register_tc_gemv_rope,
    run_mxfp8_projection_rope,
)
from hyperflare_recipes.components.rms_norm import PreparedRMSNorm
from hyperflare_recipes.components.rotary import CompressedRotary as Rotary, PreparedRotaryAngles  # noqa: F401
from hyperflare_recipes.components.dual_bf16_gemv import (
    PreparedDualBf16Projection,
    dual_bf16_gemv_supported,
)
from hyperflare_recipes.components.tree_ancestor_selection import (
    TreeGlobalKVGeometry,
    _build_tree_global_kv_geometry,
    _gather_tree_ratio2_pairs_kernel,
    _merge_tree_ancestors_into_selected,
    _pin_tree_candidates,
    _run_selector_with_scores,
)
from hyperflare_recipes.components.tree_kv_commit import (
    _TreeStageRecord,
    _commit_tree_global_kv_kernel,
)
from hyperflare_recipes.components.window_indices import (
    PreparedWindowIndices,
    WindowIndices,
)
from ignition.components.state import gather_rows, gather_rows_three, save_hidden
from ignition.preparation.aot import rebase_view
from ignition.preparation.examples import declaration_tensor
from ignition.preparation.persistent import persistent_copy
from ignition.preparation.scratch import ScratchArena
from ignition.preparation.tensor_metadata import record_numeric_tensor
from ignition.preparation.tuning import declare, register_finalizer

from .dcp import (
    DCP_BLOCK_SIZE,
    DCP_GATHER_INDEXED_PAGE_SIZE,
    DCP_GROUP_BLOCKS,
    DCP_PREFILL_TILE_ROWS,
    DCP_RECON_MIN_TOKENS,
    DCP_RSA_TILE_ROWS,
    DCP_TOPK,
    GROUP_TOKENS,
    INDEX_RECORD_BYTES,
    LOCAL_PAGE_TOKENS,
    NVFP4_LATENT_RECORD_BYTES,
    PreparedDCPKVGather,
    PreparedDCPKVReconstruct,
    PreparedDCPTopK,
    as_compressed_mla_kv_view,
    dcp_force_newest_rows,
    dcp_global_record_counts,
    dcp_local_record_counts,
    dcp_local_slots,
    dcp_recon_index_pages,
    dcp_recon_latent_pages,
    dcp_recon_r1_max_superpages,
    dcp_tile_rows,
    filter_expand_dcp_blocks_tensor,
    group_records_for_ratio,
    warmup_filter_expand_dcp_blocks_triton,
)
from .pool import PAGE_TOKENS
from .tp3_policy import DeepSeek41TP3Policy, PIN_MID_QKV_ROWS, PIN_SMALL_ROWS

_TRITON_INTERPRET = tl.constexpr(os.environ.get("TRITON_INTERPRET", "0").strip() == "1")


def _is_quantized_projection(obj) -> bool:
    return isinstance(QuantizedProjection, type) and isinstance(obj, QuantizedProjection)


def indexer_query_rows() -> int:
    """Return the safe default MXFP4 selector batch row limit for the installed b12x pin."""
    return 2048 if supports_wide_mxfp4_indexer() else 512


# Bound indexer workspace while amortizing prefill selection launches.
# Dense encoder layers (< candidate_source) use tiny partial scratch and widen
# to 2048/3072 rows when supported; hierarchical layers (>= candidate_source)
# stay capped at 512 rows so scored prefill never bloats permanent scratch.
INDEXER_QUERY_ROWS = indexer_query_rows()
HIERARCHICAL_INDEXER_QUERY_ROWS = 512


def indexer_query_rows_for_layer(
    layer: int,
    candidate_source: int,
    *,
    default_rows: int | None = None,
) -> int:
    """Return the per-selector query row bound for ``layer``."""
    if layer >= candidate_source:
        return HIERARCHICAL_INDEXER_QUERY_ROWS
    if default_rows is not None:
        return int(default_rows)
    return indexer_query_rows()


def _ratio2_supports_skip_commit() -> bool:
    """Return True when ``b12x.attention.mla_compress._impl._run_ratio2`` accepts ``skip_commit``."""
    try:
        from b12x.attention.mla_compress._impl import _run_ratio2

        fn = getattr(_run_ratio2, "_init_fn", _run_ratio2)
        return "skip_commit" in inspect.signature(fn).parameters
    except Exception:
        return False


def _mla_norm_supports_swa_mxfp8() -> bool:
    try:
        from b12x.quantization.mla_norm_mxfp8 import _kernels

        arg_names = getattr(_kernels.mla_norm_mxfp8_kernel, "arg_names", ())
        return "KV_SWA_OUT" in arg_names and "QUANTIZE_SWA_KV" in arg_names
    except Exception:
        return False


def _b12x_has_map_indexed_pages() -> bool:
    try:
        from b12x.attention.compressed_sparse_mla._metadata import map_indexed_pages

        return callable(map_indexed_pages)
    except Exception:
        return False


@triton.jit
def _scatter_swa_mxfp8_kernel(
    SRC_U32,
    SLOTS,
    CACHE_U32,
    BLOCK_STRIDE_U32,
    SLOT_CAPACITY,
    BLOCK_SIZE: tl.constexpr,
):
    """Scatter pre-quantized 528-byte (132 x u32) DSV4.1 SWA MXFP8 records into paged window_cache."""
    tok = tl.program_id(0).to(tl.int64)
    slot = tl.load(SLOTS + tok).to(tl.int64)
    if slot >= 0 and slot < SLOT_CAPACITY:
        page = slot // BLOCK_SIZE
        entry = slot - page * BLOCK_SIZE
        offs = tl.arange(0, 256)
        mask = offs < 132
        vals = tl.load(SRC_U32 + tok * 132 + offs, mask=mask, other=0)
        tl.store(
            CACHE_U32 + page * BLOCK_STRIDE_U32 + entry * 132 + offs,
            vals,
            mask=mask,
        )


def scatter_swa_mxfp8(
    records_u8: torch.Tensor,
    slots: torch.Tensor,
    window_cache: torch.Tensor,
    block_size: int,
) -> torch.Tensor:
    """Write pre-quantized ``[rows, 528]`` uint8 (or ``[rows, 264]`` bf16 view) SWA MXFP8 rows into ``window_cache``."""
    if records_u8.dtype == torch.bfloat16 and records_u8.ndim == 2 and records_u8.shape[1] == 264:
        records_u8 = records_u8.contiguous().view(torch.uint8)
    if records_u8.dtype != torch.uint8 or records_u8.ndim != 2 or records_u8.shape[1] != 528:
        raise ValueError(
            f"scatter_swa_mxfp8 expects uint8 [rows, 528] (or bf16 [rows, 264]), "
            f"got {records_u8.dtype} {tuple(records_u8.shape)}"
        )
    rows = int(records_u8.shape[0])
    if rows == 0:
        return window_cache
    if records_u8.is_cuda:
        src_u32 = records_u8.contiguous().view(torch.int32)
        cache_u32 = window_cache.view(torch.int32)
        block_stride_u32 = int(window_cache.stride(0)) // 4
        slot_capacity = int(window_cache.shape[0]) * int(block_size)
        torch.library.wrap_triton(_scatter_swa_mxfp8_kernel)[(rows,)](
            src_u32,
            slots.contiguous(),
            cache_u32,
            block_stride_u32,
            slot_capacity,
            BLOCK_SIZE=int(block_size),
            num_warps=4,
        )
        return window_cache
    slot_cap = int(window_cache.shape[0]) * int(block_size)
    slots_i64 = slots.to(torch.int64)
    for tok in range(rows):
        slot = int(slots_i64[tok].item())
        if 0 <= slot < slot_cap:
            page = slot // int(block_size)
            entry = slot - page * int(block_size)
            window_cache[page, entry * 528 : (entry + 1) * 528].copy_(records_u8[tok])
    return window_cache


def mla_norm_quantize_swa_mxfp8(
    projected: torch.Tensor,
    q_norm_weight: torch.Tensor,
    kv_norm_weight: torch.Tensor,
    angles: torch.Tensor | None,
    *,
    eps: float,
    min_amax: float = 1e-4,
    q_features: int = 1280,
    kv_features: int = 512,
    write_qbf: bool = False,
    write_scale_rows: bool = False,
    split_angles: bool = True,
):
    """Fused Q MXFP8 + SWA KV RoPE + block-32 SWA MXFP8 quantization (528 B/row)."""
    from b12x.quantization.mla_norm_mxfp8._kernels import mla_norm_mxfp8_kernel

    rows = int(projected.shape[0])
    device = projected.device
    values_shape, rows_shape, mma_shape = mxfp8.dense_rows_storage_shapes(rows, q_features)
    query_low = (
        torch.empty((rows, q_features), dtype=torch.bfloat16, device=device)
        if write_qbf
        else projected[:1, :1]
    )
    values_base = torch.empty(values_shape, dtype=torch.float8_e4m3fn, device=device)
    scale_rows_base = (
        torch.empty(rows_shape, dtype=torch.uint8, device=device)
        if write_scale_rows
        else torch.empty((1,), dtype=torch.uint8, device=device)
    )
    scale_mma_base = torch.empty(mma_shape, dtype=torch.uint8, device=device)
    swa_mxfp8_u8 = torch.empty((rows, 528), dtype=torch.uint8, device=device)
    fuse_kv_rope = angles is not None
    angles_arg = angles.contiguous() if fuse_kv_rope else projected[:1, :1]
    torch.library.wrap_triton(mla_norm_mxfp8_kernel)[(rows, 2, 1)](
        projected.contiguous(),
        q_norm_weight,
        kv_norm_weight,
        query_low,
        projected,
        values_base,
        scale_rows_base,
        scale_mma_base,
        Q_FEATURES=int(q_features),
        KV_FEATURES=int(kv_features),
        EPSILON=float(eps),
        MIN_AMAX=float(min_amax),
        INCOMING_PDL=False,
        RELEASE_DEPENDENTS=False,
        ANGLES=angles_arg,
        FUSE_KV_ROPE=bool(fuse_kv_rope),
        SPLIT_ANGLES=bool(split_angles),
        WRITE_QBF=bool(write_qbf),
        WRITE_SCALE_ROWS=bool(write_scale_rows),
        KV_SWA_OUT=swa_mxfp8_u8,
        QUANTIZE_SWA_KV=True,
        WRITE_KV_BF16=False,
        num_warps=8,
        enable_fp_fusion=False,
    )
    encoded_bases = (values_base, scale_rows_base, scale_mma_base)
    return query_low, swa_mxfp8_u8, encoded_bases


@torch.library.custom_op("flare::map_indexed_pages", mutates_args=("output",))
def _map_indexed_pages_op(
    indices: torch.Tensor,
    lengths: torch.Tensor,
    page_table: torch.Tensor,
    output: torch.Tensor,
    mla_handle: int,
    page_size: int,
    num_pages: int,
    request_ids: torch.Tensor | None = None,
) -> None:
    """Map logical indexed positions once per indexer group via the prepared native mapper."""
    from b12x.attention.compressed_sparse_mla._metadata import map_indexed_pages
    from b12x.preparation.types import plan_from_handle, require_prepared

    launcher = None
    if mla_handle >= 0:
        state = require_prepared(
            plan_from_handle(mla_handle),
            "attention.compressed_sparse_mla",
            indices.device,
        )
        launcher = getattr(state, "mapper", None)
    map_indexed_pages(
        indices,
        lengths,
        page_table,
        output,
        page_size=int(page_size),
        num_pages=int(num_pages),
        request_ids=request_ids,
        launcher=launcher,
    )


@_map_indexed_pages_op.register_fake
def _map_indexed_pages_op_fake(
    indices, lengths, page_table, output, mla_handle, page_size, num_pages, request_ids=None
):
    pass


@dataclass(frozen=True)
class ShardAttentionInputs:
    """Rank-local slices of shared encoder attention geometry across microbatch halves or a RoCE shard."""

    window_indices: tuple[torch.Tensor, torch.Tensor] | torch.Tensor
    window_lengths: tuple[torch.Tensor, torch.Tensor] | torch.Tensor
    angles: dict[tuple[bool, int], tuple[torch.Tensor, torch.Tensor] | torch.Tensor]
    index_lengths: tuple[torch.Tensor, torch.Tensor] | dict[int, torch.Tensor] | torch.Tensor | None = None
    compressed_lengths: tuple[torch.Tensor, torch.Tensor] | dict[int, torch.Tensor] | torch.Tensor | None = None
    page_table: tuple[torch.Tensor, torch.Tensor] | torch.Tensor | None = None
    request_ids: tuple[torch.Tensor, torch.Tensor] | None = None
    active_width_a: torch.Tensor | None = None
    requests: torch.Tensor | None = None


@dataclass(frozen=True)
class CompressionGeometry:
    slots: torch.Tensor
    lengths: torch.Tensor
    index_lengths: torch.Tensor
    active_width: torch.Tensor
    position: torch.Tensor


@dataclass(frozen=True)
class AttentionGeometry(WindowIndices):
    position: torch.Tensor
    ratios: dict
    angles: dict = None
    angles_realized: bool = False
    image_mask: torch.Tensor | None = None
    pre_mix: torch.Tensor | None = None
    raw_positions: torch.Tensor | None = None
    force_newest_rows: torch.Tensor | None = None
    tree_parents: torch.Tensor | None = None
    tree_plans: dict | None = None

    def compressed(self, ratio):
        return self.ratios[ratio]

    def tree_plan(self, ratio):
        if self.tree_plans is None:
            return None
        return self.tree_plans[ratio]


@triton.jit
def _decode_prologue_fused_all_kernel(
    Positions,
    Requests,
    StateRows,
    Starts,
    ReqLengths,
    PageTable,
    TokenIds,
    WindowSlots,
    WindowLengths,
    WindowIndicesOut,
    PositionOut,
    R1Lengths,
    R1IndexLengths,
    R1ActiveWidth,
    R1Slots,
    R1Position,
    R2Lengths,
    R2IndexLengths,
    R2ActiveWidth,
    R2Slots,
    R2Position,
    ImageMaskOut,
    PreMixOut,
    RawPosOut,
    FreqUncomp,
    FreqComp,
    OutUncomp,
    OutComp0,
    OutComp2,
    DcpRank,
    R1ForceNewest,
    page_table_stride,
    N: tl.constexpr,
    N_PAD: tl.constexpr,
    MODE: tl.constexpr,
    IS_DRAFT: tl.constexpr,
    WIDTH: tl.constexpr,
    W_PAD: tl.constexpr,
    WINDOW_PAGE_SIZE: tl.constexpr,
    PAGE_TABLE_COLS: tl.constexpr,
    HAS_R1: tl.constexpr,
    HAS_R2: tl.constexpr,
    EMIT_IMAGE_MASK: tl.constexpr,
    EMIT_PRE_MIX: tl.constexpr,
    EMIT_RAW_POS: tl.constexpr,
    ANGLE_MODE: tl.constexpr,
    DCP_DEGREE: tl.constexpr = 1,
    DCP_LOCAL_PAGE_TOKENS: tl.constexpr = LOCAL_PAGE_TOKENS,
    DCP_GROUP_TOKENS: tl.constexpr = GROUP_TOKENS,
):
    """Single-launch fused decode/verify/draft prologue (window, ratios, optional masks, and rotary angles)."""
    pid = tl.program_id(0)
    if pid == N:
        t = tl.arange(0, N_PAD)
        t_ok = t < N
        m_pos = tl.load(Positions + t, mask=t_ok, other=-1)
        m_live = t_ok & (m_pos >= 0)
        m_p = tl.maximum(m_pos, 0)
        m_p64 = m_p.to(tl.int64)
        m_req = tl.load(Requests + t, mask=t_ok, other=0).to(tl.int64)
        m_safe_req = tl.maximum(m_req, 0)
        if MODE == 0:
            m_s_row = tl.load(StateRows + m_safe_req, mask=t_ok, other=0).to(tl.int64)
            m_raw_slot = m_s_row * 128 + (m_p64 % 128)
            m_left = tl.maximum(m_p64 - 127, 0)
            m_w_len = tl.where(m_live, m_p64 - m_left + 1, 0).to(tl.int32)
        else:
            m_start = tl.load(Starts + m_safe_req, mask=t_ok, other=0).to(tl.int64)
            if MODE == 1:
                m_raw_slot = m_req * WINDOW_PAGE_SIZE + 128 + m_p64 - m_start
            else:
                m_raw_slot = m_req * (WINDOW_PAGE_SIZE - 128) + m_p64 - m_start
            if IS_DRAFT:
                m_ctx = tl.minimum(m_start, 128)
                m_rlen = tl.load(ReqLengths + m_safe_req, mask=t_ok, other=0).to(tl.int64)
                m_w_len = tl.where(m_live, m_ctx + m_rlen, 0).to(tl.int32)
            else:
                m_left = tl.maximum(m_p64 - 127, 0)
                m_w_len = tl.where(m_live, m_p64 - m_left + 1, 0).to(tl.int32)
        m_w_slot = tl.where(m_live, m_raw_slot, -1)
        tl.store(WindowSlots + t, m_w_slot, mask=t_ok)
        tl.store(WindowLengths + t, m_w_len, mask=t_ok)
        tl.store(PositionOut + t, m_p.to(PositionOut.dtype.element_ty), mask=t_ok)

        if DCP_DEGREE == 1:
            if HAS_R1 or HAS_R2:
                m_page_col = tl.minimum(m_p64 // 128, PAGE_TABLE_COLS - 1)
                m_page = tl.load(
                    PageTable + m_safe_req * page_table_stride + m_page_col,
                    mask=t_ok,
                    other=0,
                ).to(tl.int64)
                if HAS_R1:
                    l1 = tl.where(m_live, m_p64 + 1, 0).to(tl.int32)
                    il1 = tl.minimum(l1, 512)
                    aw1 = tl.max(tl.where(t_ok, l1, 0), 0)
                    s1 = tl.where(m_live, m_page * 128 + (m_p64 % 128), -1)
                    tl.store(R1Lengths + t, l1, mask=t_ok)
                    tl.store(R1IndexLengths + t, il1, mask=t_ok)
                    tl.store(R1ActiveWidth, aw1)
                    tl.store(R1Slots + t, s1, mask=t_ok)
                    tl.store(R1Position + t, m_p.to(R1Position.dtype.element_ty), mask=t_ok)
                if HAS_R2:
                    l2 = tl.where(m_live, (m_p64 + 1) // 2, 0).to(tl.int32)
                    il2 = tl.minimum(l2, 512)
                    aw2 = tl.max(tl.where(t_ok, l2, 0), 0)
                    s2 = tl.where(m_live, m_page * 64 + (m_p64 % 128) // 2, -1)
                    p2 = ((m_p64 + 1) // 2) * 2 - 2
                    tl.store(R2Lengths + t, l2, mask=t_ok)
                    tl.store(R2IndexLengths + t, il2, mask=t_ok)
                    tl.store(R2ActiveWidth, aw2)
                    tl.store(R2Slots + t, s2, mask=t_ok)
                    tl.store(R2Position + t, p2.to(R2Position.dtype.element_ty), mask=t_ok)
        else:
            if HAS_R1 or HAS_R2:
                m_dcp_rank = tl.load(DcpRank).to(tl.int64)
                m_super_toks: tl.constexpr = DCP_LOCAL_PAGE_TOKENS * DCP_DEGREE
                m_page_col = tl.minimum(m_p64 // m_super_toks, PAGE_TABLE_COLS - 1)
                m_page = tl.load(
                    PageTable + m_safe_req * page_table_stride + m_page_col,
                    mask=t_ok,
                    other=-1,
                ).to(tl.int64)
                m_within = m_p64 % m_super_toks
                m_grp = m_within // DCP_GROUP_TOKENS
                m_owner = m_grp % DCP_DEGREE
                m_local_grp = m_grp // DCP_DEGREE
                m_off_in_grp = m_within % DCP_GROUP_TOKENS
                m_local_tok = m_local_grp * DCP_GROUP_TOKENS + m_off_in_grp
                m_owned = m_live & (m_owner == m_dcp_rank) & (m_page >= 0)
                if HAS_R1:
                    fn1 = tl.where(
                        m_live & ((m_p64 // DCP_GROUP_TOKENS) % DCP_DEGREE == m_dcp_rank), 1, 0
                    ).to(tl.int32)
                    tl.store(R1ForceNewest + t, fn1, mask=t_ok)
                    g_l1 = tl.where(m_live, m_p64 + 1, 0)
                    il1 = tl.minimum(g_l1, 512).to(tl.int32)
                    span1: tl.constexpr = DCP_GROUP_TOKENS * DCP_DEGREE
                    rem1 = g_l1 % span1
                    l1 = (
                        (g_l1 // span1) * DCP_GROUP_TOKENS
                        + tl.minimum(tl.maximum(rem1 - m_dcp_rank * DCP_GROUP_TOKENS, 0), DCP_GROUP_TOKENS)
                    ).to(tl.int32)
                    aw1 = tl.max(tl.where(t_ok, l1, 0), 0)
                    s1 = tl.where(m_owned, m_page * DCP_LOCAL_PAGE_TOKENS + m_local_tok, -1)
                    tl.store(R1Lengths + t, l1, mask=t_ok)
                    tl.store(R1IndexLengths + t, il1, mask=t_ok)
                    tl.store(R1ActiveWidth, aw1)
                    tl.store(R1Slots + t, s1, mask=t_ok)
                    tl.store(R1Position + t, m_p.to(R1Position.dtype.element_ty), mask=t_ok)
                if HAS_R2:
                    r2_grp: tl.constexpr = DCP_GROUP_TOKENS // 2
                    r2_page_recs: tl.constexpr = DCP_LOCAL_PAGE_TOKENS // 2
                    g_l2 = tl.where(m_live, (m_p64 + 1) // 2, 0)
                    il2 = tl.minimum(g_l2, 512).to(tl.int32)
                    span2: tl.constexpr = r2_grp * DCP_DEGREE
                    rem2 = g_l2 % span2
                    l2 = (
                        (g_l2 // span2) * r2_grp
                        + tl.minimum(tl.maximum(rem2 - m_dcp_rank * r2_grp, 0), r2_grp)
                    ).to(tl.int32)
                    aw2 = tl.max(tl.where(t_ok, l2, 0), 0)
                    s2 = tl.where(m_owned, m_page * r2_page_recs + (m_local_tok // 2), -1)
                    p2 = ((m_p64 + 1) // 2) * 2 - 2
                    tl.store(R2Lengths + t, l2, mask=t_ok)
                    tl.store(R2IndexLengths + t, il2, mask=t_ok)
                    tl.store(R2ActiveWidth, aw2)
                    tl.store(R2Slots + t, s2, mask=t_ok)
                    tl.store(R2Position + t, p2.to(R2Position.dtype.element_ty), mask=t_ok)

        if EMIT_IMAGE_MASK:
            m_tok = tl.load(TokenIds + t, mask=t_ok, other=0)
            tl.store(ImageMaskOut + t, m_tok >= 129280, mask=t_ok)
        if EMIT_RAW_POS:
            tl.store(RawPosOut + t, m_pos.to(RawPosOut.dtype.element_ty), mask=t_ok)
        if EMIT_PRE_MIX:
            base4 = t * 4
            ones = tl.full((N_PAD,), 1.0, dtype=tl.float32)
            zeros = tl.zeros((N_PAD,), dtype=tl.float32)
            tl.store(PreMixOut + base4 + 0, ones, mask=t_ok)
            tl.store(PreMixOut + base4 + 1, zeros, mask=t_ok)
            tl.store(PreMixOut + base4 + 2, zeros, mask=t_ok)
            tl.store(PreMixOut + base4 + 3, zeros, mask=t_ok)
    else:
        row = pid.to(tl.int64)
        r_pos = tl.load(Positions + row).to(tl.int64)
        r_live = r_pos >= 0
        r_p = tl.maximum(r_pos, 0)
        r_req = tl.load(Requests + row).to(tl.int64)
        r_safe_req = tl.maximum(r_req, 0)
        off = tl.arange(0, W_PAD).to(tl.int64)
        w_mask = off < WIDTH
        if MODE == 0:
            r_left = tl.maximum(r_p - 127, 0)
            r_w_len = tl.where(r_live, r_p - r_left + 1, 0)
            r_s_row = tl.load(StateRows + r_safe_req).to(tl.int64)
            r_idx = r_s_row * 128 + ((r_left + off) % 128)
        elif IS_DRAFT:
            r_start = tl.load(Starts + r_safe_req).to(tl.int64)
            r_ctx = tl.minimum(r_start, 128)
            r_rlen = tl.load(ReqLengths + r_safe_req).to(tl.int64)
            r_w_len = tl.where(r_live, r_ctx + r_rlen, 0)
            r_base = r_req * WINDOW_PAGE_SIZE
            r_idx = r_base + tl.where(off < r_ctx, off, 128 + off - r_ctx)
        else:
            r_left = tl.maximum(r_p - 127, 0)
            r_w_len = tl.where(r_live, r_p - r_left + 1, 0)
            r_start = tl.load(Starts + r_safe_req).to(tl.int64)
            r_base = r_req * WINDOW_PAGE_SIZE
            r_positions = r_left + off
            r_idx = r_base + tl.where(r_positions < r_start, r_positions % 128, 128 + r_positions - r_start)
        r_out_idx = tl.where(off < r_w_len, r_idx, -1).to(tl.int32)
        tl.store(WindowIndicesOut + row * WIDTH + off, r_out_idx, mask=w_mask)

        if ANGLE_MODE > 0:
            pair = tl.arange(0, 32)
            pos_f = r_p.to(tl.float32)
            f_u = tl.load(FreqUncomp + pair)
            a_u = pos_f * f_u
            abase = row * 64
            tl.store(OutUncomp + abase + pair, tl.cos(a_u))
            tl.store(OutUncomp + abase + 32 + pair, tl.sin(a_u))
            if ANGLE_MODE == 2:
                pos2_f = tl.maximum(((r_p + 1) // 2) * 2 - 2, 0).to(tl.float32)
                f_c = tl.load(FreqComp + pair)
                a_c0 = pos_f * f_c
                a_c2 = pos2_f * f_c
                tl.store(OutComp0 + abase + pair, tl.cos(a_c0))
                tl.store(OutComp0 + abase + 32 + pair, tl.sin(a_c0))
                tl.store(OutComp2 + abase + pair, tl.cos(a_c2))
                tl.store(OutComp2 + abase + 32 + pair, tl.sin(a_c2))


@triton.jit
def _trig_zero_stack_f32(x_f32):
    """Exact 4-part Cody-Waite FP64 range reduction + Horner sin/cos -> FP32 (0 B CUDA stack)."""
    x = x_f32.to(tl.float64)
    q = tl.floor(x * 0.6366197723675814 + 0.5)
    r = (
        ((x - q * 1.5707963705062866) - q * (-4.371138828673793e-08))
        - q * (-1.7151245100058819e-15)
    ) - q * 1.0562999066987428e-23
    r2 = r * r
    s = r * (
        1.0
        + r2
        * (
            -1.0 / 6.0
            + r2
            * (
                1.0 / 120.0
                + r2
                * (
                    -1.0 / 5040.0
                    + r2
                    * (
                        1.0 / 362880.0
                        + r2 * (-1.0 / 39916800.0 + r2 * (1.0 / 6227020800.0))
                    )
                )
            )
        )
    )
    c = 1.0 + r2 * (
        -0.5
        + r2
        * (
            1.0 / 24.0
            + r2
            * (
                -1.0 / 720.0
                + r2
                * (
                    1.0 / 40320.0
                    + r2 * (-1.0 / 3628800.0 + r2 * (1.0 / 479001600.0))
                )
            )
        )
    )
    qi = q.to(tl.int64) & 3
    cos_v = tl.where(qi == 0, c, tl.where(qi == 1, -s, tl.where(qi == 2, -c, s)))
    sin_v = tl.where(qi == 0, s, tl.where(qi == 1, c, tl.where(qi == 2, -s, -c)))
    return cos_v.to(tl.float32), sin_v.to(tl.float32)


@triton.jit
def _angles_3_split_kernel(
    Positions, FreqUncomp, FreqComp, OutUncomp, OutComp0, OutComp2,
    ZERO_STACK: tl.constexpr = True,
):
    row = tl.program_id(0)
    pair = tl.arange(0, 32)
    pos = tl.maximum(tl.load(Positions + row), 0)
    pos_f = pos.to(tl.float32)
    base = row.to(tl.int64) * 64
    if ZERO_STACK:
        a_u = pos_f * tl.load(FreqUncomp + pair)
        cu, su = _trig_zero_stack_f32(a_u)
        tl.store(OutUncomp + base + pair, cu)
        tl.store(OutUncomp + base + 32 + pair, su)

        f_c = tl.load(FreqComp + pair)
        c0, s0 = _trig_zero_stack_f32(pos_f * f_c)
        tl.store(OutComp0 + base + pair, c0)
        tl.store(OutComp0 + base + 32 + pair, s0)

        pos2_f = tl.maximum((pos + 1) // 2 * 2 - 2, 0).to(tl.float32)
        c2, s2 = _trig_zero_stack_f32(pos2_f * f_c)
        tl.store(OutComp2 + base + pair, c2)
        tl.store(OutComp2 + base + 32 + pair, s2)
    else:
        pos2_f = tl.maximum((pos + 1) // 2 * 2 - 2, 0).to(tl.float32)
        f_u = tl.load(FreqUncomp + pair)
        f_c = tl.load(FreqComp + pair)
        a_u = pos_f * f_u
        a_c0 = pos_f * f_c
        a_c2 = pos2_f * f_c
        tl.store(OutUncomp + base + pair, tl.cos(a_u))
        tl.store(OutUncomp + base + 32 + pair, tl.sin(a_u))
        tl.store(OutComp0 + base + pair, tl.cos(a_c0))
        tl.store(OutComp0 + base + 32 + pair, tl.sin(a_c0))
        tl.store(OutComp2 + base + pair, tl.cos(a_c2))
        tl.store(OutComp2 + base + 32 + pair, tl.sin(a_c2))


class AttentionIndices(PreparedWindowIndices):
    """Window, compression, and shared rotary angles for layers with identical metadata."""

    def __init__(self, metadata, *, mode, tokens, page_size, width, ratios=(), visible=None,
                 replay_start=None, compact_slots: bool = False,
                 fuse_decode_prologue: bool = True, angles3_zero_stack: bool = True,
                 dcp_degree: int = 1, dcp_rank: torch.Tensor | int | None = None):
        super().__init__(metadata, mode=mode, tokens=tokens, page_size=page_size, width=width,
                         visible=visible, replay_start=replay_start, compact_slots=compact_slots)
        self.ratio_ids = tuple(sorted(set(ratios)))
        if any(type(ratio) is not int or ratio not in (1, 2) for ratio in self.ratio_ids):
            raise ValueError("DeepSeek V4.1 compression ratios must be one or two")
        self.dcp_degree = int(dcp_degree)
        if self.dcp_degree not in (1, 2, 3, 4):
            raise ValueError(f"DeepSeek V4.1 DCP degree must be 1, 2, 3, or 4, got {dcp_degree!r}")
        if self.dcp_degree > 1:
            if dcp_rank is None:
                raise ValueError("AttentionIndices with dcp_degree > 1 requires dcp_rank")
            if isinstance(dcp_rank, torch.Tensor):
                self.dcp_rank = dcp_rank
            else:
                self.dcp_rank = torch.tensor([int(dcp_rank)], dtype=torch.int64, device=metadata.positions.device)
        else:
            self.dcp_rank = None
        self.fuse_decode_prologue = bool(fuse_decode_prologue)
        self.angles3_zero_stack = bool(angles3_zero_stack)
        self.position = torch.zeros_like(metadata.positions)
        self.ratios = {ratio: CompressionGeometry(
            slots=torch.full_like(metadata.positions, -1),
            lengths=torch.zeros(tokens, dtype=torch.int32, device=metadata.positions.device),
            index_lengths=torch.zeros(tokens, dtype=torch.int32, device=metadata.positions.device),
            active_width=torch.zeros(1, dtype=torch.int32, device=metadata.positions.device),
            position=torch.zeros_like(metadata.positions)) for ratio in self.ratio_ids}
        self.force_newest_rows = (
            torch.zeros(tokens, dtype=torch.int32, device=metadata.positions.device)
            if (self.dcp_degree > 1 and 1 in self.ratio_ids)
            else None
        )
        self.angles = {}
        self.token_offsets = persistent_copy(torch.arange(tokens, dtype=torch.int64, device=metadata.positions.device))
        record_numeric_tensor(self.token_offsets)

    def rotary_angles(self, rotary, *, compressed, ratio=0):
        if rotary is None:
            return None
        key = (bool(compressed), int(ratio))
        if key not in self.angles:
            positions = self.position if ratio == 0 else self.compressed(ratio).position
            self.angles[key] = PreparedRotaryAngles(positions, rotary.frequencies[bool(compressed)], split=True)
        return self.angles[key]

    def compressed(self, ratio):
        if ratio not in self.ratios:
            raise ValueError("compression geometry must be declared before preparing attention")
        return self.ratios[ratio]

    def functional(self):
        super().functional()
        self.position = self.ratios = self.force_newest_rows = None
        for operation in self.angles.values():
            operation.functional()
        return self

    def __call__(self, metadata, visible=None, replay_start=None, *,
                 emit_image_mask: bool = False, emit_pre_mix: bool = False,
                 emit_raw_positions: bool = False,
                 tree_parents=None, scratch_page_id: int = -1):
        m = metadata
        n = int(m.positions.numel())
        keys = set(self.angles)
        can_fuse_angles = (
            keys <= {(False, 0), (True, 0), (True, 1), (True, 2)}
            and {(False, 0), (True, 0), (True, 2)} <= keys
            and all(op.split and op.values is None for op in self.angles.values())
        )
        can_fuse_uncomp_only = (
            not can_fuse_angles
            and keys == {(False, 0)}
            and self.angles[(False, 0)].split
            and self.angles[(False, 0)].values is None
        )
        angle_mode = 2 if can_fuse_angles else (1 if can_fuse_uncomp_only else 0)
        is_draft = self.mode == "draft"
        can_fuse_prologue = (
            self.fuse_decode_prologue
            and self.mode in ("decode", "verify", "draft")
            and visible is None
            and replay_start is None
            and tree_parents is None
            and 0 < n <= 512
            and self.width <= 512
            and m.positions.is_cuda
            and m.positions.is_contiguous()
            and m.requests.is_contiguous()
            and m.state_rows.is_contiguous()
            and m.starts.is_contiguous()
            and (not is_draft or m.lengths.is_contiguous())
            and (not self.ratio_ids or (m.page_table.ndim == 2 and m.page_table.stride(1) == 1))
            and (not emit_image_mask or m.token_ids.is_contiguous())
        )
        if can_fuse_prologue:
            dev = m.positions.device
            pos_dtype = m.positions.dtype
            has_r1 = 1 in self.ratio_ids
            has_r2 = 2 in self.ratio_ids
            mode_id = 0 if self.mode == "decode" else (2 if getattr(self, "compact_slots", False) else 1)
            n_pad = max(16, triton.next_power_of_2(n))
            w_pad = max(16, triton.next_power_of_2(self.width))

            w_slots = torch.empty((n,), dtype=torch.int64, device=dev)
            w_lengths = torch.empty((n,), dtype=torch.int32, device=dev)
            w_indices = torch.empty((n, self.width), dtype=torch.int32, device=dev)
            position = torch.empty((n,), dtype=pos_dtype, device=dev)
            r1_len = torch.empty((n,), dtype=torch.int32, device=dev) if has_r1 else None
            r1_ilen = torch.empty((n,), dtype=torch.int32, device=dev) if has_r1 else None
            r1_aw = torch.empty((1,), dtype=torch.int32, device=dev) if has_r1 else None
            r1_slots = torch.empty((n,), dtype=torch.int64, device=dev) if has_r1 else None
            r1_pos = torch.empty((n,), dtype=pos_dtype, device=dev) if has_r1 else None
            r1_fn = (
                torch.empty((n,), dtype=torch.int32, device=dev)
                if (self.dcp_degree > 1 and has_r1)
                else None
            )
            r2_len = torch.empty((n,), dtype=torch.int32, device=dev) if has_r2 else None
            r2_ilen = torch.empty((n,), dtype=torch.int32, device=dev) if has_r2 else None
            r2_aw = torch.empty((1,), dtype=torch.int32, device=dev) if has_r2 else None
            r2_slots = torch.empty((n,), dtype=torch.int64, device=dev) if has_r2 else None
            r2_pos = torch.empty((n,), dtype=pos_dtype, device=dev) if has_r2 else None
            img_mask = torch.empty((n,), dtype=torch.bool, device=dev) if emit_image_mask else None
            pre_mix = torch.empty((n, 4), dtype=torch.float32, device=dev) if emit_pre_mix else None
            raw_pos = torch.empty((n,), dtype=pos_dtype, device=dev) if emit_raw_positions else None
            o_u = torch.empty((n, 64), dtype=torch.float32, device=dev) if angle_mode > 0 else None
            o_c0 = torch.empty((n, 64), dtype=torch.float32, device=dev) if angle_mode == 2 else None
            o_c2 = torch.empty((n, 64), dtype=torch.float32, device=dev) if angle_mode == 2 else None

            pt = m.page_table if (has_r1 or has_r2) else None
            pt_stride = int(pt.stride(0)) if pt is not None else 0
            pt_cols = int(pt.shape[1]) if pt is not None else 1
            torch.library.wrap_triton(_decode_prologue_fused_all_kernel)[(n + 1,)](
                m.positions, m.requests, m.state_rows, m.starts,
                m.lengths if is_draft else None,
                pt,
                m.token_ids if emit_image_mask else None,
                w_slots, w_lengths, w_indices, position,
                r1_len, r1_ilen, r1_aw, r1_slots, r1_pos,
                r2_len, r2_ilen, r2_aw, r2_slots, r2_pos,
                img_mask, pre_mix, raw_pos,
                self.angles[(False, 0)].frequencies if angle_mode > 0 else None,
                self.angles[(True, 0)].frequencies if angle_mode == 2 else None,
                o_u, o_c0, o_c2,
                self.dcp_rank, r1_fn,
                pt_stride,
                N=n, N_PAD=n_pad, MODE=mode_id, IS_DRAFT=is_draft,
                WIDTH=self.width, W_PAD=w_pad, WINDOW_PAGE_SIZE=self.window_page_size,
                PAGE_TABLE_COLS=pt_cols, HAS_R1=has_r1, HAS_R2=has_r2,
                EMIT_IMAGE_MASK=emit_image_mask, EMIT_PRE_MIX=emit_pre_mix,
                EMIT_RAW_POS=emit_raw_positions, ANGLE_MODE=angle_mode,
                DCP_DEGREE=self.dcp_degree,
                DCP_LOCAL_PAGE_TOKENS=LOCAL_PAGE_TOKENS,
                DCP_GROUP_TOKENS=GROUP_TOKENS,
                num_warps=4,
            )

            ratios = {}
            if has_r1:
                ratios[1] = CompressionGeometry(
                    slots=r1_slots, lengths=r1_len, index_lengths=r1_ilen,
                    active_width=r1_aw, position=r1_pos,
                )
            if has_r2:
                ratios[2] = CompressionGeometry(
                    slots=r2_slots, lengths=r2_len, index_lengths=r2_ilen,
                    active_width=r2_aw, position=r2_pos,
                )
            if angle_mode == 2:
                angles = {(False, 0): o_u, (True, 0): o_c0, (True, 2): o_c2}
                if (True, 1) in keys:
                    angles[(True, 1)] = o_c0
                angles_realized = True
            elif angle_mode == 1:
                angles = {(False, 0): o_u}
                angles_realized = True
            else:
                angles = {key: operation(position if key[1] == 0 else ratios[key[1]].position)
                          for key, operation in self.angles.items()}
                angles_realized = False
            return AttentionGeometry(
                w_slots, w_indices, w_lengths, self.window_page_size,
                position, ratios, angles, angles_realized=angles_realized,
                image_mask=img_mask, pre_mix=pre_mix, raw_positions=raw_pos,
                force_newest_rows=r1_fn,
            )

        window = super().__call__(
            metadata,
            visible=visible,
            replay_start=replay_start,
            tree_parents=tree_parents,
        )
        live, position = m.positions >= 0, m.positions.clamp_min(0)
        ratios = {}
        tree_plans = None
        force_newest = None
        snapshot = getattr(torch.ops.flare, "snapshot", None)
        snap = snapshot if snapshot is not None else (lambda t: t)
        if tree_parents is not None and self.ratio_ids:
            if self.dcp_degree > 1:
                raise ValueError(
                    f"tree verification global-KV geometry requires dcp_degree == 1, got {self.dcp_degree}"
                )
            tree_plans = {
                ratio: _build_tree_global_kv_geometry(
                    m,
                    ratio=ratio,
                    tree_parents=tree_parents,
                    scratch_page_id=scratch_page_id,
                )
                for ratio in self.ratio_ids
            }
            for ratio, plan in tree_plans.items():
                ratios[ratio] = CompressionGeometry(
                    lengths=plan.committed_lengths,
                    index_lengths=plan.merged_index_lengths,
                    active_width=plan.active_width,
                    slots=plan.physical_slots,
                    position=plan.comp_pos,
                )
            slots, lengths, position = window.window_slots, window.window_lengths, position
            angles = {
                key: operation(position if key[1] == 0 else tree_plans[key[1]].comp_pos)
                for key, operation in self.angles.items()
            }
            tree_plans = {
                ratio: replace(plan, comp_angles=angles.get((True, ratio)))
                for ratio, plan in tree_plans.items()
            }
            angles_realized = False
        else:
            super_page_tokens = LOCAL_PAGE_TOKENS * self.dcp_degree
            if self.ratio_ids:
                pages = m.page_table[m.requests, (position // super_page_tokens).clamp(max=m.page_table.shape[1] - 1)]
            force_newest = (
                snap(dcp_force_newest_rows(m.positions, self.dcp_rank, self.dcp_degree))
                if (self.dcp_degree > 1 and 1 in self.ratio_ids)
                else None
            )
            for ratio in self.ratio_ids:
                global_lengths = torch.where(live, (position + 1) // ratio, 0).to(torch.int32)
                if self.dcp_degree > 1:
                    local_lengths = dcp_local_record_counts(
                        global_lengths, self.dcp_rank, self.dcp_degree, group_records_for_ratio(ratio),
                    )
                    comp_slots = dcp_local_slots(m.positions, pages, self.dcp_rank, self.dcp_degree, ratio)
                else:
                    local_lengths = global_lengths
                    comp_slots = torch.where(
                        live, pages.long() * (PAGE_TOKENS // ratio) + (position % PAGE_TOKENS) // ratio, -1,
                    )
                ratios[ratio] = CompressionGeometry(
                    lengths=snap(local_lengths),
                    index_lengths=snap(global_lengths.clamp(max=512)),
                    active_width=snap(local_lengths.amax().view(1)),
                    slots=snap(comp_slots),
                    position=snap((position + 1) // ratio * ratio - ratio),
                )
            slots, lengths, position = snap(window.window_slots), snap(window.window_lengths), snap(position)
            if can_fuse_angles and position.is_cuda:
                o_u = torch.empty((n, 64), dtype=torch.float32, device=position.device)
                o_c0 = torch.empty((n, 64), dtype=torch.float32, device=position.device)
                o_c2 = torch.empty((n, 64), dtype=torch.float32, device=position.device)
                torch.library.wrap_triton(_angles_3_split_kernel)[(n,)](
                    position, self.angles[(False, 0)].frequencies, self.angles[(True, 0)].frequencies,
                    o_u, o_c0, o_c2, ZERO_STACK=self.angles3_zero_stack, num_warps=1)
                angles = {(False, 0): o_u, (True, 0): o_c0, (True, 2): o_c2}
                if (True, 1) in keys:
                    angles[(True, 1)] = o_c0
                angles_realized = True
            else:
                angles = {key: operation(position if key[1] == 0 else ratios[key[1]].position)
                          for key, operation in self.angles.items()}
                angles_realized = False
        return AttentionGeometry(
            slots, window.window_indices, lengths,
            window.window_page_size, position, ratios, angles,
            angles_realized=angles_realized,
            force_newest_rows=force_newest,
            tree_parents=tree_parents,
            tree_plans=tree_plans,
        )


@triton.jit
def _rms_norm_kernel(X, W, Out, STRIDE_X, STRIDE_OUT,
                     WIDTH: tl.constexpr, BLOCK: tl.constexpr, EPS: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    x_row = X + row * STRIDE_X
    o_row = Out + row * STRIDE_OUT
    if WIDTH <= BLOCK:
        cols = tl.arange(0, BLOCK)
        mask = cols < WIDTH
        x = tl.load(x_row + cols, mask=mask, other=0.0).to(tl.float32)
        w = tl.load(W + cols, mask=mask, other=0.0).to(tl.float32)
        inv = tl.extra.cuda.libdevice.rsqrt(tl.sum(x * x, 0) / WIDTH + EPS)
        tl.store(o_row + cols, (x * inv * w).to(Out.dtype.element_ty), mask=mask)
    else:
        sq = tl.zeros((BLOCK,), dtype=tl.float32)
        for start in tl.static_range(0, WIDTH, BLOCK):
            cols = start + tl.arange(0, BLOCK)
            mask = cols < WIDTH
            x = tl.load(x_row + cols, mask=mask, other=0.0).to(tl.float32)
            sq += x * x
        inv = tl.extra.cuda.libdevice.rsqrt(tl.sum(sq, 0) / WIDTH + EPS)
        for start in tl.static_range(0, WIDTH, BLOCK):
            cols = start + tl.arange(0, BLOCK)
            mask = cols < WIDTH
            x = tl.load(x_row + cols, mask=mask, other=0.0).to(tl.float32)
            w = tl.load(W + cols, mask=mask, other=0.0).to(tl.float32)
            tl.store(o_row + cols, (x * inv * w).to(Out.dtype.element_ty), mask=mask)


def normalize(source, weight, out, eps):
    if (source.is_cuda and source.ndim == 2 and out.shape == source.shape
            and source.stride(-1) == 1 and out.stride(-1) == 1 and weight.is_contiguous()):
        rows, width = source.shape
        if rows == 0:
            return
        block = min(1024, triton.next_power_of_2(width))
        torch.library.wrap_triton(_rms_norm_kernel)[(rows,)](
            source, weight, out, source.stride(0), out.stride(0),
            WIDTH=width, BLOCK=block, EPS=float(eps), num_warps=4)
        return
    value = source.float()
    out.copy_((value * torch.rsqrt(value.square().mean(-1, keepdim=True) + eps)) * weight.float())


@triton.jit
def _collapse_rmsnorm_kernel(
    RESIDUAL,
    PRE_MIX,
    INDICES,
    WEIGHT,
    HEAD_HIDDEN,
    OUT,
    EPS: tl.constexpr,
    HIDDEN: tl.constexpr,
    BLOCK: tl.constexpr,
    SLICE_START: tl.constexpr,
    SLICE_STOP: tl.constexpr,
    BLOCK_WIDTH: tl.constexpr,
    WRITE_UNNORMED: tl.constexpr,
    HAS_INDICES: tl.constexpr,
):
    """Fused 4-stream mHC collapse + BF16 seam + RMSNorm in a single launch."""
    row = tl.program_id(0).to(tl.int64)
    src = tl.load(INDICES + row).to(tl.int64) if HAS_INDICES else row
    m0 = tl.load(PRE_MIX + src * 4 + 0)
    m1 = tl.load(PRE_MIX + src * 4 + 1)
    m2 = tl.load(PRE_MIX + src * 4 + 2)
    m3 = tl.load(PRE_MIX + src * 4 + 3)
    cols = tl.arange(0, BLOCK)
    mask = cols < HIDDEN
    base = src * (4 * HIDDEN) + cols
    r0 = tl.load(RESIDUAL + base + 0 * HIDDEN, mask=mask, other=0.0).to(tl.float32)
    r1 = tl.load(RESIDUAL + base + 1 * HIDDEN, mask=mask, other=0.0).to(tl.float32)
    r2 = tl.load(RESIDUAL + base + 2 * HIDDEN, mask=mask, other=0.0).to(tl.float32)
    r3 = tl.load(RESIDUAL + base + 3 * HIDDEN, mask=mask, other=0.0).to(tl.float32)
    collapsed_bf16 = ((r0 * m0 + r1 * m1) + (r2 * m2 + r3 * m3)).to(tl.bfloat16)
    if WRITE_UNNORMED:
        tl.store(HEAD_HIDDEN + row * HIDDEN + cols, collapsed_bf16, mask=mask)
    pos = row % BLOCK_WIDTH
    if (pos >= SLICE_START) & (pos < SLICE_STOP):
        out_row = (row // BLOCK_WIDTH) * (SLICE_STOP - SLICE_START) + (pos - SLICE_START)
        h = collapsed_bf16.to(tl.float32)
        inv = libdevice.rsqrt(tl.sum(h * h, 0) / float(HIDDEN) + EPS)
        w = tl.load(WEIGHT + cols, mask=mask, other=0.0).to(tl.float32)
        tl.store(OUT + out_row * HIDDEN + cols, (h * inv * w).to(tl.bfloat16), mask=mask)


def collapse_rmsnorm(
    residual: torch.Tensor,
    pre_mix: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    *,
    indices: torch.Tensor | None = None,
    write_unnormed: bool = False,
    slice_range: tuple[int, int, int] | None = None,
):
    """Collapse 4 residual streams and apply RMSNorm in one Triton launch on CUDA.

    Falls back to the canonical PyTorch path on CPU or non-4-stream layouts so
    CPU unit stubs preserve exact reference behavior.
    """
    rows = residual.shape[0] if indices is None else int(indices.numel())
    hidden = residual.shape[-1]
    if slice_range is not None:
        slice_start, slice_stop, block_width = slice_range
        if (
            block_width <= 0
            or rows % block_width != 0
            or not (0 <= slice_start <= slice_stop <= block_width)
        ):
            raise ValueError(
                f"invalid collapse_rmsnorm slice_range={slice_range!r} for rows={rows}"
            )
        out_rows = (rows // block_width) * (slice_stop - slice_start)
    else:
        slice_start, slice_stop, block_width = 0, max(rows, 1), max(rows, 1)
        out_rows = rows
    if (
        residual.is_cuda
        and rows > 0
        and hidden <= 8192
        and residual.ndim == 3
        and residual.shape[1] == 4
        and residual.is_contiguous()
        and pre_mix.ndim == 2
        and pre_mix.shape[1] == 4
        and pre_mix.is_contiguous()
        and pre_mix.dtype == torch.float32
        and weight.is_contiguous()
        and (
            indices is None
            or (indices.is_contiguous() and indices.dtype in (torch.int32, torch.int64))
        )
    ):
        out = torch.empty((out_rows, hidden), dtype=torch.bfloat16, device=residual.device)
        unnormed = (
            torch.empty((rows, hidden), dtype=torch.bfloat16, device=residual.device)
            if write_unnormed
            else out
        )
        idx_arg = pre_mix if indices is None else indices
        torch.library.wrap_triton(_collapse_rmsnorm_kernel)[(rows,)](
            residual,
            pre_mix,
            idx_arg,
            weight,
            unnormed,
            out,
            EPS=float(eps),
            HIDDEN=hidden,
            BLOCK=triton.next_power_of_2(hidden),
            SLICE_START=slice_start,
            SLICE_STOP=slice_stop,
            BLOCK_WIDTH=block_width,
            WRITE_UNNORMED=write_unnormed,
            HAS_INDICES=indices is not None,
            num_warps=8,
            enable_fp_fusion=False,
        )
        return (unnormed, out) if write_unnormed else out
    sel_res = residual if indices is None else residual[indices]
    sel_mix = pre_mix if indices is None else pre_mix[indices]
    collapsed = (sel_res.float() * sel_mix[:, :, None]).sum(1).bfloat16()
    if slice_range is not None:
        head_in = collapsed.view(-1, block_width, hidden)[:, slice_start:slice_stop].reshape(-1, hidden)
    else:
        head_in = collapsed
    out = torch.empty_like(head_in)
    normalize(head_in, weight, out, eps)
    return (collapsed, out) if write_unnormed else out


def _slice_shard_page_table(
    table: torch.Tensor,
    shard_tokens: int,
    shard_rows: torch.Tensor,
) -> torch.Tensor:
    """Return a zero-copy prefix view for broadcast (0, 1)-stride page tables; gather otherwise."""
    if table.stride() == (0, 1) and table.shape[0] >= shard_tokens:
        return table[:shard_tokens]
    return torch.index_select(table, 0, shard_rows)


@triton.jit
def _q_kv_norm_rope_kernel(X, QW, KW, ANGLES, Q_OUT, KV_OUT, EPS: tl.constexpr):
    """Fused Q RMSNorm (1280) + KV RMSNorm (512) + KV RoPE (last 64), bit-exact BF16 seam."""
    row = tl.program_id(0).to(tl.int64)
    task = tl.program_id(1)
    if task == 0:
        qc = tl.arange(0, 2048)
        qm = qc < 1280
        qx = tl.load(X + row * 1792 + qc, mask=qm, other=0.0).to(tl.float32)
        qw = tl.load(QW + qc, mask=qm, other=0.0).to(tl.float32)
        qinv = tl.rsqrt(tl.sum(qx * qx, 0) / 1280.0 + EPS)
        tl.store(Q_OUT + row * 1280 + qc, (qx * qinv * qw).to(tl.bfloat16), mask=qm)
    else:
        kc = tl.arange(0, 512)
        kx = tl.load(X + row * 1792 + 1280 + kc).to(tl.float32)
        kw = tl.load(KW + kc).to(tl.float32)
        kinv = tl.rsqrt(tl.sum(kx * kx, 0) / 512.0 + EPS)
        ky = (kx * kinv * kw).to(tl.bfloat16)
        tl.store(KV_OUT + row * 512 + kc, ky, mask=kc < 448)
        pair = tl.arange(0, 32)
        ky_bits = tl.reshape(ky.to(tl.float32).to(tl.uint32, bitcast=True), (8, 32, 2))
        even_bits, odd_bits = tl.split(ky_bits)
        blk = tl.arange(0, 8)[:, None]
        a = tl.sum(tl.where(blk == 7, even_bits, 0), axis=0).to(tl.float32, bitcast=True)
        b = tl.sum(tl.where(blk == 7, odd_bits, 0), axis=0).to(tl.float32, bitcast=True)
        cos = tl.load(ANGLES + row * 64 + pair)
        sin = tl.load(ANGLES + row * 64 + 32 + pair)
        tl.store(KV_OUT + row * 512 + 448 + 2 * pair, (a * cos - b * sin).to(tl.bfloat16))
        tl.store(KV_OUT + row * 512 + 448 + 2 * pair + 1, (a * sin + b * cos).to(tl.bfloat16))


def _q_kv_norm_rope(projected, qw, kw, angles, eps):
    rows = projected.shape[0]
    query_low = torch.empty((rows, 1280), dtype=torch.bfloat16, device=projected.device)
    window_values = torch.empty((rows, 512), dtype=torch.bfloat16, device=projected.device)
    torch.library.wrap_triton(_q_kv_norm_rope_kernel)[(rows, 2)](
        projected, qw, kw, angles, query_low, window_values, eps, num_warps=4)
    return query_low, window_values


@triton.jit
def _split_kv_pack_r2_kernel(PACKED, WIN_OUT, VAL_OUT, GATE_OUT):
    """Single-pass split of contiguous [rows, 2560] BF16 KV pack into (512, 1024, 1024) outputs."""
    row = tl.program_id(0).to(tl.int64)
    w_col = tl.arange(0, 512)
    vg_col = tl.arange(0, 1024)
    base = PACKED + row * 2560
    tl.store(WIN_OUT + row * 512 + w_col, tl.load(base + w_col))
    tl.store(VAL_OUT + row * 1024 + vg_col, tl.load(base + 512 + vg_col))
    tl.store(GATE_OUT + row * 1024 + vg_col, tl.load(base + 1536 + vg_col))


def _split_kv_pack_r2(kv_pack_full: torch.Tensor):
    if kv_pack_full.is_cuda and kv_pack_full.is_contiguous() and kv_pack_full.shape[1] == 2560:
        rows = kv_pack_full.shape[0]
        dev = kv_pack_full.device
        dt = kv_pack_full.dtype
        win = torch.empty((rows, 512), dtype=dt, device=dev)
        val = torch.empty((rows, 1024), dtype=dt, device=dev)
        gate = torch.empty((rows, 1024), dtype=dt, device=dev)
        torch.library.wrap_triton(_split_kv_pack_r2_kernel)[(rows,)](kv_pack_full, win, val, gate, num_warps=8)
        return win, val.view(torch.float32), gate.view(torch.float32)
    return (
        kv_pack_full[:, :512].contiguous(),
        kv_pack_full[:, 512:1536].contiguous().view(torch.float32),
        kv_pack_full[:, 1536:2560].contiguous().view(torch.float32),
    )


@triton.jit
def _split_kv_pack_r2_views3_kernel(
    V0, V1, V2, WIN_OUT, VAL_OUT, GATE_OUT,
    R0: tl.constexpr,
    R1: tl.constexpr,
    R2: tl.constexpr,
):
    """Single-pass split of 3 non-adjacent DMA scratch views [p_st, 2560] BF16 directly into (win, val, gate)."""
    lrow = tl.program_id(0).to(tl.int64)
    rank = tl.program_id(1)
    r_split = tl.where(rank == 0, R0, tl.where(rank == 1, R1, R2))
    if lrow >= r_split:
        return
    out_row = tl.where(rank == 0, 0, tl.where(rank == 1, R0, R0 + R1)) + lrow
    src_base = lrow * 2560
    w_col = tl.arange(0, 512)
    vg_col = tl.arange(0, 1024)
    if rank == 0:
        w = tl.load(V0 + src_base + w_col)
        v = tl.load(V0 + src_base + 512 + vg_col)
        g = tl.load(V0 + src_base + 1536 + vg_col)
    elif rank == 1:
        w = tl.load(V1 + src_base + w_col)
        v = tl.load(V1 + src_base + 512 + vg_col)
        g = tl.load(V1 + src_base + 1536 + vg_col)
    else:
        w = tl.load(V2 + src_base + w_col)
        v = tl.load(V2 + src_base + 512 + vg_col)
        g = tl.load(V2 + src_base + 1536 + vg_col)
    tl.store(WIN_OUT + out_row * 512 + w_col, w)
    tl.store(VAL_OUT + out_row * 1024 + vg_col, v)
    tl.store(GATE_OUT + out_row * 1024 + vg_col, g)


def _split_kv_pack_r2_views3(
    rank_views: tuple[torch.Tensor, ...],
    win: torch.Tensor | None = None,
    val: torch.Tensor | None = None,
    gate: torch.Tensor | None = None,
    *,
    rank_splits: tuple[int, ...] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Unpack rank-ordered ``[st, 2560]`` BF16 DMA scratch views directly into ``(win, val, gate)``."""
    world = len(rank_views)
    splits = tuple(int(v.shape[0]) for v in rank_views) if rank_splits is None else tuple(int(s) for s in rank_splits)
    rows = sum(splits)
    max_st = max(splits)
    dev = rank_views[0].device
    dt = rank_views[0].dtype
    if win is None:
        win = torch.empty((rows, 512), dtype=dt, device=dev)
    if val is None:
        val = torch.empty((rows, 1024), dtype=dt, device=dev)
    if gate is None:
        gate = torch.empty((rows, 1024), dtype=dt, device=dev)
    if (
        win.is_cuda
        and world == 3
        and all(v.is_contiguous() and v.ndim == 2 and v.shape[1] == 2560 and v.shape[0] >= s
                for v, s in zip(rank_views, splits, strict=True))
    ):
        _split_kv_pack_r2_views3_kernel[(max_st, 3)](
            rank_views[0], rank_views[1], rank_views[2], win, val, gate,
            R0=splits[0], R1=splits[1], R2=splits[2], num_warps=8,
        )
        return win, val, gate
    cur = 0
    for view, s in zip(rank_views, splits, strict=True):
        win[cur : cur + s].copy_(view[:s, :512])
        val[cur : cur + s].copy_(view[:s, 512:1536])
        gate[cur : cur + s].copy_(view[:s, 1536:2560])
        cur += s
    return win, val, gate


@triton.jit
def _split_kv_pack_r1_views3_kernel(
    V0, V1, V2, WIN_OUT, VAL_OUT,
    R0: tl.constexpr,
    R1: tl.constexpr,
    R2: tl.constexpr,
):
    """Single-pass split of 3 non-adjacent DMA scratch views [p_st, 1024] BF16 into (512, 512)."""
    lrow = tl.program_id(0).to(tl.int64)
    rank = tl.program_id(1)
    r_split = tl.where(rank == 0, R0, tl.where(rank == 1, R1, R2))
    if lrow >= r_split:
        return
    out_row = tl.where(rank == 0, 0, tl.where(rank == 1, R0, R0 + R1)) + lrow
    src_base = lrow * 1024
    w_col = tl.arange(0, 512)
    if rank == 0:
        w = tl.load(V0 + src_base + w_col)
        v = tl.load(V0 + src_base + 512 + w_col)
    elif rank == 1:
        w = tl.load(V1 + src_base + w_col)
        v = tl.load(V1 + src_base + 512 + w_col)
    else:
        w = tl.load(V2 + src_base + w_col)
        v = tl.load(V2 + src_base + 512 + w_col)
    tl.store(WIN_OUT + out_row * 512 + w_col, w)
    tl.store(VAL_OUT + out_row * 512 + w_col, v)


def _split_kv_pack_r1_views3(
    rank_views: tuple[torch.Tensor, ...],
    win: torch.Tensor | None = None,
    val: torch.Tensor | None = None,
    *,
    rank_splits: tuple[int, ...] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Unpack rank-ordered ``[st, 1024]`` BF16 DMA scratch views directly into ``(win, val)``."""
    world = len(rank_views)
    splits = tuple(int(v.shape[0]) for v in rank_views) if rank_splits is None else tuple(int(s) for s in rank_splits)
    rows = sum(splits)
    max_st = max(splits)
    dev = rank_views[0].device
    dt = rank_views[0].dtype
    if win is None:
        win = torch.empty((rows, 512), dtype=dt, device=dev)
    if val is None:
        val = torch.empty((rows, 512), dtype=dt, device=dev)
    if (
        win.is_cuda
        and world == 3
        and all(v.is_contiguous() and v.ndim == 2 and v.shape[1] == 1024 and v.shape[0] >= s
                for v, s in zip(rank_views, splits, strict=True))
    ):
        _split_kv_pack_r1_views3_kernel[(max_st, 3)](
            rank_views[0], rank_views[1], rank_views[2], win, val,
            R0=splits[0], R1=splits[1], R2=splits[2], num_warps=4,
        )
        return win, val
    cur = 0
    for view, s in zip(rank_views, splits, strict=True):
        win[cur : cur + s].copy_(view[:s, :512])
        val[cur : cur + s].copy_(view[:s, 512:1024])
        cur += s
    return win, val


@triton.jit
def _index_norm_and_rotate_kernel(KEYS_IN, KW, ANGLES, KEYS_OUT, LATENT, EPS: tl.constexpr):
    """Fused index_k RMSNorm (128) + index_k RoPE (last 64) + latent RoPE (last 64)."""
    row = tl.program_id(0).to(tl.int64)
    task = tl.program_id(1)
    pair = tl.arange(0, 32)
    cos = tl.load(ANGLES + row * 64 + pair)
    sin = tl.load(ANGLES + row * 64 + 32 + pair)
    if task == 0:
        kc = tl.arange(0, 128)
        kx = tl.load(KEYS_IN + row * 128 + kc).to(tl.float32)
        kw = tl.load(KW + kc).to(tl.float32)
        kinv = tl.rsqrt(tl.sum(kx * kx, 0) / 128.0 + EPS)
        tl.store(KEYS_OUT + row * 128 + kc, (kx * kinv * kw).to(tl.bfloat16), mask=kc < 64)
        xa = tl.load(KEYS_IN + row * 128 + 64 + 2 * pair).to(tl.float32)
        xb = tl.load(KEYS_IN + row * 128 + 64 + 2 * pair + 1).to(tl.float32)
        wa = tl.load(KW + 64 + 2 * pair).to(tl.float32)
        wb = tl.load(KW + 64 + 2 * pair + 1).to(tl.float32)
        ka = (xa * kinv * wa).to(tl.bfloat16).to(tl.float32)
        kb = (xb * kinv * wb).to(tl.bfloat16).to(tl.float32)
        tl.store(KEYS_OUT + row * 128 + 64 + 2 * pair, (ka * cos - kb * sin).to(tl.bfloat16))
        tl.store(KEYS_OUT + row * 128 + 64 + 2 * pair + 1, (ka * sin + kb * cos).to(tl.bfloat16))
    else:
        base = LATENT + row * 512 + 448 + 2 * pair
        la = tl.load(base).to(tl.float32)
        lb = tl.load(base + 1).to(tl.float32)
        tl.store(base, (la * cos - lb * sin).to(tl.bfloat16))
        tl.store(base + 1, (la * sin + lb * cos).to(tl.bfloat16))


def _index_norm_and_rotate(keys_raw, kw, latent, angles, eps):
    rows = keys_raw.shape[0]
    keys = torch.empty((rows, 128), dtype=torch.bfloat16, device=keys_raw.device)
    torch.library.wrap_triton(_index_norm_and_rotate_kernel)[(rows, 2)](
        keys_raw, kw, angles, keys, latent, eps, num_warps=4)
    return keys


@triton.jit
def _f32_to_e2m1_nibble_emulated(x):
    """Exact IEEE-754 RNE + satfinite FP32 -> E2M1 4-bit nibble (TRITON_INTERPRET=1 CPU testing only)."""
    sign = ((x.to(tl.uint32, bitcast=True) >> 31) & 1).to(tl.uint8) << 3
    mag = tl.minimum(tl.abs(x), 6.0)
    code = tl.zeros_like(sign)
    code = tl.where(mag > 0.25, 1, code)
    code = tl.where(mag >= 0.75, 2, code)
    code = tl.where(mag > 1.25, 3, code)
    code = tl.where(mag >= 1.75, 4, code)
    code = tl.where(mag > 2.5, 5, code)
    code = tl.where(mag >= 3.5, 6, code)
    code = tl.where(mag > 5.0, 7, code)
    return sign | code


@triton.jit
def _index_norm_rotate_quant_kernel(
    KEYS_IN, KW, ANGLES, LATENT, CACHE, SLOTS,
    pool_pages, page_stride,
    EPS: tl.constexpr, PAGE_SIZE: tl.constexpr,
):
    """Fused index_k RMSNorm (128) + tail-64 split RoPE + paged MXFP4 K-quant (task 0) and latent RoPE (task 1)."""
    row = tl.program_id(0).to(tl.int64)
    task = tl.program_id(1)
    if task == 0:
        slot = tl.load(SLOTS + row).to(tl.int64)
        page = slot // PAGE_SIZE
        if (slot >= 0) & (page < pool_pages):
            kc = tl.arange(0, 128)
            kx = tl.load(KEYS_IN + row * 128 + kc).to(tl.float32)
            kw = tl.load(KW + kc).to(tl.float32)
            kinv = tl.rsqrt(tl.sum(kx * kx, 0) / 128.0 + EPS)
            ky = (kx * kinv * kw).to(tl.bfloat16)
            ky_pairs = tl.reshape(ky.to(tl.float32).to(tl.uint32, bitcast=True), (4, 16, 2))
            even_bits, odd_bits = tl.split(ky_pairs)
            v_even = even_bits.to(tl.float32, bitcast=True)
            v_odd = odd_bits.to(tl.float32, bitcast=True)
            g_idx = tl.arange(0, 4)[:, None]
            p_idx = tl.arange(0, 16)[None, :]
            ang_off = tl.maximum(g_idx - 2, 0) * 16 + p_idx
            cos = tl.load(ANGLES + row * 64 + ang_off, mask=g_idx >= 2, other=1.0)
            sin = tl.load(ANGLES + row * 64 + 32 + ang_off, mask=g_idx >= 2, other=0.0)
            rot_even = (v_even * cos - v_odd * sin).to(tl.bfloat16).to(tl.float32)
            rot_odd = (v_even * sin + v_odd * cos).to(tl.bfloat16).to(tl.float32)
            v_even = tl.where(g_idx >= 2, rot_even, v_even)
            v_odd = tl.where(g_idx >= 2, rot_odd, v_odd)
            min_amax = tl.full([1], 6.0 * (2.0 ** -126), tl.float32)
            inv_six = tl.full([1], 1.0 / 6.0, tl.float32)
            amax = tl.maximum(tl.max(tl.maximum(tl.abs(v_even), tl.abs(v_odd)), axis=1), min_amax)
            scale = amax * inv_six
            bits = scale.to(tl.uint32, bitcast=True)
            has_mant = (bits & 0x007FFFFF) != 0
            bits = tl.where(has_mant, (bits + 0x00800000) & 0x7F800000, bits)
            ue8m0 = (bits >> 23) & 0xFF
            inv_sf = tl.where(ue8m0 == 0, 0.0, ((254 - ue8m0) << 23).to(tl.float32, bitcast=True))
            s_even = v_even * inv_sf[:, None]
            s_odd = v_odd * inv_sf[:, None]
            if not _TRITON_INTERPRET:
                packed_u16 = tl.inline_asm_elementwise(
                    asm="{ .reg .b8 b; cvt.rn.satfinite.e2m1x2.f32 b, $2, $1; cvt.u16.u8 $0, b; }",
                    constraints="=h,f,f",
                    args=[s_even, s_odd],
                    dtype=tl.uint16,
                    is_pure=True,
                    pack=1,
                )
                packed_u8 = packed_u16.to(tl.uint8)
            else:
                packed_u8 = _f32_to_e2m1_nibble_emulated(s_even) | (_f32_to_e2m1_nibble_emulated(s_odd) << 4)
            token = slot % PAGE_SIZE
            page_base = page * page_stride
            data_base = page_base + token * 64
            scale_base = page_base + PAGE_SIZE * 64 + token * 4
            tl.store(CACHE + data_base + g_idx * 16 + p_idx, packed_u8)
            tl.store(CACHE + scale_base + tl.arange(0, 4), ue8m0.to(tl.uint8))
    else:
        pair = tl.arange(0, 32)
        cos = tl.load(ANGLES + row * 64 + pair)
        sin = tl.load(ANGLES + row * 64 + 32 + pair)
        base = LATENT + row * 512 + 448 + 2 * pair
        la = tl.load(base).to(tl.float32)
        lb = tl.load(base + 1).to(tl.float32)
        tl.store(base, (la * cos - lb * sin).to(tl.bfloat16))
        tl.store(base + 1, (la * sin + lb * cos).to(tl.bfloat16))


def _quantize_paged_index_k_mxfp4_cpu(
    keys: torch.Tensor, cache: torch.Tensor, slots: torch.Tensor
) -> None:
    """Bit-exact CPU reference matching ``b12x.attention.dsa_indexer.mxfp4._Quantize``."""
    rows = keys.shape[0]
    if rows == 0:
        return
    page_size = cache.shape[1] // 68
    pool_pages = cache.shape[0]
    k_grp = keys.to(torch.float32).view(rows, 4, 32)
    amax = k_grp.abs().amax(dim=-1).clamp_min(6.0 * (2.0 ** -126))
    scale = (amax * torch.tensor(1.0 / 6.0, dtype=torch.float32, device=keys.device)).to(torch.float32)
    bits = scale.view(torch.int32)
    has_mant = (bits & 0x007FFFFF) != 0
    bits = torch.where(has_mant, (bits + 0x00800000) & 0x7F800000, bits)
    ue8m0 = ((bits >> 23) & 0xFF).to(torch.int32)
    inv_sf = torch.where(
        ue8m0 == 0,
        torch.zeros((), dtype=torch.float32, device=keys.device),
        ((254 - ue8m0) << 23).to(torch.int32).view(torch.float32),
    )
    scaled = k_grp * inv_sf.unsqueeze(-1)
    sign = ((scaled.view(torch.int32) < 0).to(torch.uint8)) << 3
    mag = scaled.abs().clamp(max=6.0)
    mids = (0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0)
    code = torch.zeros_like(sign)
    for idx, mid in enumerate(mids):
        above = (mag > mid) if (idx % 2 == 0) else (mag >= mid)
        code = torch.where(above, torch.full_like(code, idx + 1), code)
    nibbles = sign | code
    packed = (nibbles[..., 0::2] | (nibbles[..., 1::2] << 4)).view(rows, 64)
    scales_u8 = ue8m0.to(torch.uint8)
    slots_i64 = slots.to(torch.int64)
    for r in range(rows):
        slot = int(slots_i64[r].item())
        if slot < 0:
            continue
        page = slot // page_size
        if page >= pool_pages:
            continue
        token = slot % page_size
        cache[page, token * 64 : (token + 1) * 64].copy_(packed[r])
        cache[page, page_size * 64 + token * 4 : page_size * 64 + (token + 1) * 4].copy_(scales_u8[r])


def _index_norm_rotate_and_quantize_cpu(
    keys_raw: torch.Tensor,
    kw: torch.Tensor,
    latent: torch.Tensor,
    angles: torch.Tensor,
    cache: torch.Tensor,
    slots: torch.Tensor,
    eps: float,
) -> None:
    """Bit-exact CPU reference for ``_index_norm_rotate_and_quantize``."""
    kx = keys_raw.to(torch.float32)
    kinv = torch.rsqrt((kx * kx).sum(dim=-1, keepdim=True) / 128.0 + float(eps))
    ky = (kx * kinv * kw.to(torch.float32)).to(torch.bfloat16)
    cos = angles[:, :32]
    sin = angles[:, 32:64]
    ka = ky[:, 64::2].to(torch.float32)
    kb = ky[:, 65::2].to(torch.float32)
    keys = ky.clone()
    keys[:, 64::2] = (ka * cos - kb * sin).to(torch.bfloat16)
    keys[:, 65::2] = (ka * sin + kb * cos).to(torch.bfloat16)
    _quantize_paged_index_k_mxfp4_cpu(keys, cache, slots)
    la = latent[:, 448::2].to(torch.float32)
    lb = latent[:, 449::2].to(torch.float32)
    latent[:, 448::2] = (la * cos - lb * sin).to(torch.bfloat16)
    latent[:, 449::2] = (la * sin + lb * cos).to(torch.bfloat16)


def _can_fuse_index_k_quant(indexer, keys_raw: torch.Tensor, slots: torch.Tensor) -> bool:
    if not isinstance(indexer, PreparedMXFP4Indexer):
        return False
    cache = getattr(indexer, "cache", None)
    return bool(
        keys_raw.is_cuda
        and keys_raw.ndim == 2
        and keys_raw.shape[1] == 128
        and keys_raw.dtype == torch.bfloat16
        and keys_raw.is_contiguous()
        and slots.ndim == 1
        and slots.shape[0] == keys_raw.shape[0]
        and slots.dtype == torch.int64
        and slots.is_contiguous()
        and isinstance(cache, torch.Tensor)
        and cache.is_cuda
        and cache.ndim == 2
        and cache.dtype == torch.uint8
        and cache.stride(1) == 1
        and cache.shape[1] > 0
        and cache.shape[1] % 68 == 0
        and (cache.shape[1] // 68) % 8 == 0
    )


def _index_norm_rotate_and_quantize(keys_raw, kw, latent, angles, cache, slots, eps):
    rows = keys_raw.shape[0]
    if rows == 0:
        return
    if keys_raw.is_cuda:
        page_size = cache.shape[1] // 68
        torch.library.wrap_triton(_index_norm_rotate_quant_kernel)[(rows, 2)](
            keys_raw, kw, angles, latent, cache, slots,
            cache.shape[0], cache.stride(0),
            EPS=float(eps), PAGE_SIZE=page_size, num_warps=2,
        )
        return
    _index_norm_rotate_and_quantize_cpu(keys_raw, kw, latent, angles, cache, slots, eps)


@triton.jit
def _index_norm_rotate_quant_cache_kernel(
    KEYS_IN, KW, ANGLES, LATENT, CACHE, LATENT_CACHE, SLOTS,
    pool_pages, page_stride,
    latent_stride, latent_pages, latent_page_stride,
    EPS: tl.constexpr, PAGE_SIZE: tl.constexpr, LATENT_PAGE_SIZE: tl.constexpr,
):
    """Fused index_k RMSNorm+RoPE+MXFP4 K-quant (task 0) and latent tail-64 RoPE + DS41 NVFP4 ConcatAndCache (task 1)."""
    row = tl.program_id(0).to(tl.int64)
    task = tl.program_id(1)
    if task == 0:
        slot = tl.load(SLOTS + row).to(tl.int64)
        page = slot // PAGE_SIZE
        if (slot >= 0) & (page < pool_pages):
            kc = tl.arange(0, 128)
            kx = tl.load(KEYS_IN + row * 128 + kc).to(tl.float32)
            kw = tl.load(KW + kc).to(tl.float32)
            kinv = tl.rsqrt(tl.sum(kx * kx, 0) / 128.0 + EPS)
            ky = (kx * kinv * kw).to(tl.bfloat16)
            ky_pairs = tl.reshape(ky.to(tl.float32).to(tl.uint32, bitcast=True), (4, 16, 2))
            even_bits, odd_bits = tl.split(ky_pairs)
            v_even = even_bits.to(tl.float32, bitcast=True)
            v_odd = odd_bits.to(tl.float32, bitcast=True)
            g_idx = tl.arange(0, 4)[:, None]
            p_idx = tl.arange(0, 16)[None, :]
            ang_off = tl.maximum(g_idx - 2, 0) * 16 + p_idx
            cos = tl.load(ANGLES + row * 64 + ang_off, mask=g_idx >= 2, other=1.0)
            sin = tl.load(ANGLES + row * 64 + 32 + ang_off, mask=g_idx >= 2, other=0.0)
            rot_even = (v_even * cos - v_odd * sin).to(tl.bfloat16).to(tl.float32)
            rot_odd = (v_even * sin + v_odd * cos).to(tl.bfloat16).to(tl.float32)
            v_even = tl.where(g_idx >= 2, rot_even, v_even)
            v_odd = tl.where(g_idx >= 2, rot_odd, v_odd)
            min_amax = tl.full([1], 6.0 * (2.0 ** -126), tl.float32)
            inv_six = tl.full([1], 1.0 / 6.0, tl.float32)
            amax = tl.maximum(tl.max(tl.maximum(tl.abs(v_even), tl.abs(v_odd)), axis=1), min_amax)
            scale = amax * inv_six
            bits = scale.to(tl.uint32, bitcast=True)
            has_mant = (bits & 0x007FFFFF) != 0
            bits = tl.where(has_mant, (bits + 0x00800000) & 0x7F800000, bits)
            ue8m0 = (bits >> 23) & 0xFF
            inv_sf = tl.where(ue8m0 == 0, 0.0, ((254 - ue8m0) << 23).to(tl.float32, bitcast=True))
            s_even = v_even * inv_sf[:, None]
            s_odd = v_odd * inv_sf[:, None]
            if not _TRITON_INTERPRET:
                packed_u16 = tl.inline_asm_elementwise(
                    asm="{ .reg .b8 b; cvt.rn.satfinite.e2m1x2.f32 b, $2, $1; cvt.u16.u8 $0, b; }",
                    constraints="=h,f,f",
                    args=[s_even, s_odd],
                    dtype=tl.uint16,
                    is_pure=True,
                    pack=1,
                )
                packed_u8 = packed_u16.to(tl.uint8)
            else:
                packed_u8 = _f32_to_e2m1_nibble_emulated(s_even) | (_f32_to_e2m1_nibble_emulated(s_odd) << 4)
            token = slot % PAGE_SIZE
            page_base = page * page_stride
            data_base = page_base + token * 64
            scale_base = page_base + PAGE_SIZE * 64 + token * 4
            tl.store(CACHE + data_base + g_idx * 16 + p_idx, packed_u8)
            tl.store(CACHE + scale_base + tl.arange(0, 4), ue8m0.to(tl.uint8))
    else:
        slot = tl.load(SLOTS + row).to(tl.int64)
        latent_slot_cap = latent_pages.to(tl.int64) * LATENT_PAGE_SIZE
        if (slot >= 0) & (slot < latent_slot_cap):
            lc = tl.arange(0, 512)
            lx = tl.load(LATENT + row * latent_stride + lc).to(tl.float32)
            lx_pairs = tl.reshape(lx.to(tl.uint32, bitcast=True), (32, 8, 2))
            le_bits, lo_bits = tl.split(lx_pairs)
            v_even = le_bits.to(tl.float32, bitcast=True)
            v_odd = lo_bits.to(tl.float32, bitcast=True)
            g_idx = tl.arange(0, 32)[:, None]
            p_idx = tl.arange(0, 8)[None, :]
            ang_off = tl.maximum(g_idx - 28, 0) * 8 + p_idx
            cos = tl.load(ANGLES + row * 64 + ang_off, mask=g_idx >= 28, other=1.0)
            sin = tl.load(ANGLES + row * 64 + 32 + ang_off, mask=g_idx >= 28, other=0.0)
            rot_even = (v_even * cos - v_odd * sin).to(tl.bfloat16).to(tl.float32)
            rot_odd = (v_even * sin + v_odd * cos).to(tl.bfloat16).to(tl.float32)
            v_even = tl.where(g_idx >= 28, rot_even, v_even)
            v_odd = tl.where(g_idx >= 28, rot_odd, v_odd)

            min_amax = tl.full([1], 6.0 * (2.0 ** -9), tl.float32)
            group_amax = tl.maximum(
                tl.max(tl.maximum(tl.abs(v_even), tl.abs(v_odd)), axis=1),
                min_amax,
            )
            scale_f32 = tl.div_rn(group_amax, 6.0)
            if not _TRITON_INTERPRET:
                scale_u16 = tl.inline_asm_elementwise(
                    asm="{ .reg .b16 fp8_pair; .reg .f32 z; mov.f32 z, 0f00000000; cvt.rn.satfinite.e4m3x2.f32 fp8_pair, z, $1; mov.b16 $0, fp8_pair; }",
                    constraints="=h,f",
                    args=[scale_f32],
                    dtype=tl.uint16,
                    is_pure=True,
                    pack=1,
                )
                scale_u8 = scale_u16.to(tl.uint8)
                decoded_scale = tl.inline_asm_elementwise(
                    asm="{ .reg .b16 lo, hi; .reg .b32 pair; cvt.rn.f16x2.e4m3x2 pair, $1; mov.b32 {lo, hi}, pair; cvt.f32.f16 $0, lo; }",
                    constraints="=f,h",
                    args=[scale_u16],
                    dtype=tl.float32,
                    is_pure=True,
                    pack=1,
                )
            else:
                sf_clamped = tl.minimum(scale_f32, 448.0)
                sb = sf_clamped.to(tl.uint32, bitcast=True)
                se = (sb >> 23) & 0xFF
                sm = sb & 0x7FFFFF
                norm_e = se - 120
                norm_m = sm >> 20
                norm_rem = sm & 0xFFFFF
                norm_up = (norm_rem > 0x80000) | ((norm_rem == 0x80000) & ((norm_m & 1) != 0))
                u8_norm = tl.minimum(((norm_e << 3) | norm_m) + norm_up.to(tl.uint32), 0x7E)
                sub_q = sf_clamped * 512.0
                sub_fl = tl.floor(sub_q)
                sub_fr = sub_q - sub_fl
                sub_i = sub_fl.to(tl.uint32)
                sub_up = (sub_fr > 0.5) | ((sub_fr == 0.5) & ((sub_i & 1) != 0))
                u8_sub = sub_i + sub_up.to(tl.uint32)
                u8_u32 = tl.where(se >= 121, u8_norm, u8_sub)
                scale_u8 = u8_u32.to(tl.uint8)
                de = (u8_u32 >> 3) & 0xF
                dm = u8_u32 & 7
                decoded_scale = tl.where(
                    de == 0,
                    dm.to(tl.float32) * (2.0 ** -9),
                    (((de + 120) << 23) | (dm << 20)).to(tl.float32, bitcast=True),
                )
            nz = decoded_scale[:, None] != 0.0
            safe_ds = tl.where(nz, decoded_scale[:, None], 1.0)
            q_even = tl.where(nz, tl.div_rn(v_even, safe_ds), 0.0)
            q_odd = tl.where(nz, tl.div_rn(v_odd, safe_ds), 0.0)
            if not _TRITON_INTERPRET:
                packed_u16 = tl.inline_asm_elementwise(
                    asm="{ .reg .b8 b; cvt.rn.satfinite.e2m1x2.f32 b, $2, $1; cvt.u16.u8 $0, b; }",
                    constraints="=h,f,f",
                    args=[q_even, q_odd],
                    dtype=tl.uint16,
                    is_pure=True,
                    pack=1,
                )
                packed_u8 = packed_u16.to(tl.uint8)
            else:
                packed_u8 = _f32_to_e2m1_nibble_emulated(q_even) | (_f32_to_e2m1_nibble_emulated(q_odd) << 4)
            l_page = slot // LATENT_PAGE_SIZE
            l_tok = slot % LATENT_PAGE_SIZE
            dst_base = l_page * latent_page_stride + l_tok * 288
            tl.store(LATENT_CACHE + dst_base + g_idx * 8 + p_idx, packed_u8)
            tl.store(LATENT_CACHE + dst_base + 256 + tl.arange(0, 32), scale_u8)


def _quantize_paged_latent_nvfp4_cpu(
    latent: torch.Tensor, latent_cache: torch.Tensor, slots: torch.Tensor, page_size: int
) -> None:
    """Bit-exact CPU reference matching ``ConcatAndCacheNvfp4MlaFp8RopeKernel(dsv41=True, has_rope=False)``."""
    rows = latent.shape[0]
    if rows == 0:
        return
    slot_cap = latent_cache.shape[0] * page_size
    vals = latent.to(torch.float32).view(rows, 32, 16)
    amax = vals.abs().amax(dim=-1).clamp_min(6.0 * (2.0 ** -9))
    scale_f32 = amax / 6.0
    scale_fp8 = scale_f32.to(torch.float8_e4m3fn)
    scale_u8 = scale_fp8.view(torch.uint8)
    decoded = scale_fp8.to(torch.float32)
    nz = decoded != 0.0
    safe_ds = torch.where(nz, decoded, torch.ones_like(decoded))
    q = torch.where(nz.unsqueeze(-1), vals / safe_ds.unsqueeze(-1), torch.zeros_like(vals))
    sign = ((q.view(torch.int32) < 0).to(torch.uint8)) << 3
    mag = q.abs().clamp(max=6.0)
    mids = (0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0)
    code = torch.zeros_like(sign)
    for idx, mid in enumerate(mids):
        above = (mag > mid) if (idx % 2 == 0) else (mag >= mid)
        code = torch.where(above, torch.full_like(code, idx + 1), code)
    nibbles = sign | code
    packed = (nibbles[..., 0::2] | (nibbles[..., 1::2] << 4)).view(rows, 256)
    slots_i64 = slots.to(torch.int64)
    for r in range(rows):
        slot = int(slots_i64[r].item())
        if slot < 0 or slot >= slot_cap:
            continue
        page = slot // page_size
        token = slot % page_size
        base = token * 288
        latent_cache[page, base : base + 256].copy_(packed[r])
        latent_cache[page, base + 256 : base + 288].copy_(scale_u8[r])


def _can_fuse_index_latent_cache(writer, latent: torch.Tensor, slots: torch.Tensor, page_size: int) -> bool:
    if writer is None or getattr(writer, "history", None) is not None:
        return False
    lcache = getattr(writer, "cache", None)
    return bool(
        latent.is_cuda
        and latent.ndim == 2
        and latent.shape[1] == 512
        and latent.dtype == torch.bfloat16
        and latent.stride(1) == 1
        and slots.ndim == 1
        and slots.shape[0] == latent.shape[0]
        and slots.dtype == torch.int64
        and slots.is_contiguous()
        and isinstance(lcache, torch.Tensor)
        and lcache.is_cuda
        and lcache.ndim == 2
        and lcache.dtype == torch.uint8
        and lcache.stride(1) == 1
        and lcache.shape[1] == page_size * 288
    )


def _index_norm_rotate_quant_and_cache(
    keys_raw, kw, latent, angles, index_cache, latent_cache, slots, eps, latent_page_size: int
):
    rows = keys_raw.shape[0]
    if rows == 0:
        return
    if keys_raw.is_cuda:
        page_size = index_cache.shape[1] // 68
        torch.library.wrap_triton(_index_norm_rotate_quant_cache_kernel)[(rows, 2)](
            keys_raw, kw, angles, latent, index_cache, latent_cache, slots,
            index_cache.shape[0], index_cache.stride(0),
            latent.stride(0), latent_cache.shape[0], latent_cache.stride(0),
            EPS=float(eps), PAGE_SIZE=page_size, LATENT_PAGE_SIZE=int(latent_page_size),
            num_warps=4,
        )
        return
    latent_rot = latent.clone()
    _index_norm_rotate_and_quantize_cpu(keys_raw, kw, latent_rot, angles, index_cache, slots, eps)
    _quantize_paged_latent_nvfp4_cpu(latent_rot, latent_cache, slots, int(latent_page_size))


@dataclass(frozen=True)
class AttentionScratch:
    projected: torch.Tensor
    query_low: torch.Tensor
    query: torch.Tensor
    window_values: torch.Tensor
    attended: torch.Tensor
    output: torch.Tensor
    selected: torch.Tensor
    candidates: torch.Tensor
    candidate_counts: torch.Tensor
    index_query: torch.Tensor
    index_weights: torch.Tensor
    index_keys: torch.Tensor
    normalized_keys: torch.Tensor

    @classmethod
    def allocate(cls, tokens, world, device, *, candidate_tokens=None, shard_rows=None,
                 examples=None, candidates_pool=None):
        candidate_tokens = tokens if candidate_tokens is None else candidate_tokens
        if type(candidate_tokens) is not int or not 0 < candidate_tokens <= tokens:
            raise ValueError("candidate row capacity must fit the attention token capacity")

        def alloc(role, shape, dtype=torch.bfloat16):
            if examples is not None:
                return declaration_tensor(examples, role, shape, dtype, device)
            return torch.zeros(shape, dtype=dtype, device=device)

        first, last = TensorParallelShard(0, world).padded_partition(8)
        if shard_rows is not None:
            rows, candidates_cap, heads = shard_rows, min(candidate_tokens, shard_rows), 64
        else:
            rows, candidates_cap, heads = tokens, candidate_tokens, (last - first) * 8

        projected = alloc("attn.projected", (rows, 1792))
        query_low = alloc("attn.query_low", (rows, 1280))
        query = alloc("attn.query", (rows, heads, 512))
        window_values = alloc("attn.window_values", (rows, 512))
        attended = alloc("attn.attended", (rows, heads, 512))
        output = alloc("attn.output", (rows, 5120))
        selected = alloc("attn.selected", (rows, 512), torch.int32).fill_(-1)
        index_query = alloc("attn.index_query", (rows, 32, 128))
        index_weights = alloc("attn.index_weights", (rows, 32))
        index_keys = alloc("attn.index_keys", (tokens, 128))
        normalized_keys = alloc("attn.normalized_keys", (tokens, 128))

        if candidates_pool is not None and examples is None:
            with candidates_pool:
                candidates = torch.zeros((candidates_cap, 16384), dtype=torch.int32, device=device).fill_(-1)
                candidate_counts = torch.zeros((candidates_cap,), dtype=torch.int32, device=device)
            candidates_pool.release_backing()
        else:
            candidates = alloc("attn.candidates", (candidates_cap, 16384), torch.int32).fill_(-1)
            candidate_counts = alloc("attn.candidate_counts", (candidates_cap,), torch.int32)

        return cls(
            projected, query_low, query, window_values, attended, output, selected,
            candidates, candidate_counts, index_query, index_weights, index_keys, normalized_keys,
        )


@triton.jit
def _commit_compressor_pending(Values, Gates, DstValues, DstGates, DstPosition,
                               Rows, Starts, QueryOffsets, Counts,
                               TOKENS: tl.constexpr, WIDTH: tl.constexpr, BLOCK: tl.constexpr,
                               VALUES_ROW: tl.constexpr, VALUES_COL: tl.constexpr,
                               GATES_ROW: tl.constexpr, GATES_COL: tl.constexpr,
                               DST_VALUES_ROW: tl.constexpr, DST_GATES_ROW: tl.constexpr,
                               DST_POSITION_ROW: tl.constexpr,
                               ROWS_STRIDE: tl.constexpr,
                               STARTS_STRIDE: tl.constexpr, OFFSETS_STRIDE: tl.constexpr,
                               COUNTS_STRIDE: tl.constexpr):
    request = tl.program_id(0)
    columns = tl.arange(0, BLOCK)
    count = tl.load(Counts + request * COUNTS_STRIDE)
    row = tl.load(Rows + request * ROWS_STRIDE).to(tl.int64)
    position = tl.load(Starts + request * STARTS_STRIDE).to(tl.int64) + count - 1
    source = tl.load(QueryOffsets + request * OFFSETS_STRIDE).to(tl.int64) + count - 1
    source = tl.minimum(tl.maximum(source, 0), TOKENS - 1)
    even = position % 2 == 0
    active = (count > 0) & (row > 0)
    copy = active & even & (columns < WIDTH)
    values = tl.load(Values + source * VALUES_ROW + columns * VALUES_COL, copy, other=0)
    gates = tl.load(Gates + source * GATES_ROW + columns * GATES_COL, copy, other=0)
    tl.store(DstValues + row * DST_VALUES_ROW + columns, values, copy)
    tl.store(DstGates + row * DST_GATES_ROW + columns, gates, copy)
    tl.store(DstPosition + row * DST_POSITION_ROW, tl.where(even, position, -1), active)


@triton.jit
def _commit_compressor_pending_3l(
    Values0, Gates0, DstValues0, DstGates0, DstPosition0,
    Values1, Gates1, DstValues1, DstGates1, DstPosition1,
    Values2, Gates2, DstValues2, DstGates2, DstPosition2,
    Rows, Starts, QueryOffsets, Counts,
    TOKENS: tl.constexpr, WIDTH: tl.constexpr, BLOCK: tl.constexpr,
    VALUES_ROW: tl.constexpr, VALUES_COL: tl.constexpr,
    GATES_ROW: tl.constexpr, GATES_COL: tl.constexpr,
    DST_VALUES_ROW: tl.constexpr, DST_GATES_ROW: tl.constexpr,
    DST_POSITION_ROW: tl.constexpr,
    ROWS_STRIDE: tl.constexpr, STARTS_STRIDE: tl.constexpr,
    OFFSETS_STRIDE: tl.constexpr, COUNTS_STRIDE: tl.constexpr,
):
    request = tl.program_id(0)
    idx = tl.program_id(1)
    columns = tl.arange(0, BLOCK)
    count = tl.load(Counts + request * COUNTS_STRIDE)
    row = tl.load(Rows + request * ROWS_STRIDE).to(tl.int64)
    position = tl.load(Starts + request * STARTS_STRIDE).to(tl.int64) + count - 1
    source = tl.load(QueryOffsets + request * OFFSETS_STRIDE).to(tl.int64) + count - 1
    source = tl.minimum(tl.maximum(source, 0), TOKENS - 1)
    even = position % 2 == 0
    active = (count > 0) & (row > 0)
    copy = active & even & (columns < WIDTH)
    pos_val = tl.where(even, position, -1)
    if idx == 0:
        values = tl.load(Values0 + source * VALUES_ROW + columns * VALUES_COL, copy, other=0)
        gates = tl.load(Gates0 + source * GATES_ROW + columns * GATES_COL, copy, other=0)
        tl.store(DstValues0 + row * DST_VALUES_ROW + columns, values, copy)
        tl.store(DstGates0 + row * DST_GATES_ROW + columns, gates, copy)
        tl.store(DstPosition0 + row * DST_POSITION_ROW, pos_val, active)
    elif idx == 1:
        values = tl.load(Values1 + source * VALUES_ROW + columns * VALUES_COL, copy, other=0)
        gates = tl.load(Gates1 + source * GATES_ROW + columns * GATES_COL, copy, other=0)
        tl.store(DstValues1 + row * DST_VALUES_ROW + columns, values, copy)
        tl.store(DstGates1 + row * DST_GATES_ROW + columns, gates, copy)
        tl.store(DstPosition1 + row * DST_POSITION_ROW, pos_val, active)
    else:
        values = tl.load(Values2 + source * VALUES_ROW + columns * VALUES_COL, copy, other=0)
        gates = tl.load(Gates2 + source * GATES_ROW + columns * GATES_COL, copy, other=0)
        tl.store(DstValues2 + row * DST_VALUES_ROW + columns, values, copy)
        tl.store(DstGates2 + row * DST_GATES_ROW + columns, gates, copy)
        tl.store(DstPosition2 + row * DST_POSITION_ROW, pos_val, active)


def commit_compressor_pending_3l(compressors, records_list, counts, metadata):
    """Fused 3-layer ratio-2 compressor pending commit in a single (B, 3) Triton launch."""
    c0, c1, c2 = compressors
    (v0, g0), (v1, g1), (v2, g2) = records_list
    dv0, dg0, dp0 = c0._resolve_pending_views()
    dv1, dg1, dp1 = c1._resolve_pending_views()
    dv2, dg2, dp2 = c2._resolve_pending_views()
    m = metadata
    torch.library.wrap_triton(_commit_compressor_pending_3l)[(counts.numel(), 3)](
        v0, g0, dv0, dg0, dp0,
        v1, g1, dv1, dg1, dp1,
        v2, g2, dv2, dg2, dp2,
        m.state_rows, m.starts, m.query_start_loc, counts,
        v0.shape[0], v0.shape[1], triton.next_power_of_2(v0.shape[1]),
        v0.stride(0), v0.stride(1), g0.stride(0), g0.stride(1),
        dv0.stride(0), dg0.stride(0), dp0.stride(0),
        m.state_rows.stride(0), m.starts.stride(0), m.query_start_loc.stride(0), counts.stride(0),
    )


@triton.jit
def _save_compressor_pending(Values, Gates, Position, DstValues, DstGates, DstPosition,
                             Rows, Lengths,
                             WIDTH: tl.constexpr, BLOCK: tl.constexpr,
                             VALUES_ROW: tl.constexpr, GATES_ROW: tl.constexpr,
                             DST_VALUES_ROW: tl.constexpr, DST_GATES_ROW: tl.constexpr,
                             DST_POSITION_ROW: tl.constexpr,
                             ROWS_STRIDE: tl.constexpr, LENGTHS_STRIDE: tl.constexpr):
    request = tl.program_id(0)
    columns = tl.arange(0, BLOCK)
    row = tl.load(Rows + request * ROWS_STRIDE).to(tl.int64)
    active = (tl.load(Lengths + request * LENGTHS_STRIDE) > 0) & (row > 0)
    copy = active & (columns < WIDTH)
    values = tl.load(Values + request * VALUES_ROW + columns, copy, other=0)
    gates = tl.load(Gates + request * GATES_ROW + columns, copy, other=0)
    pos = tl.load(Position + request, active, other=0)
    tl.store(DstValues + row * DST_VALUES_ROW + columns, values, copy)
    tl.store(DstGates + row * DST_GATES_ROW + columns, gates, copy)
    tl.store(DstPosition + row * DST_POSITION_ROW, pos, active)


class PreparedCompressor:
    pending_values_view = None
    pending_gates_view = None
    pending_position_view = None
    _pending_views = ()

    def __init__(self, layer, weights, source, metadata, pool, slots, *, session, name,
                 deferred=False, examples=None, proj_tokens=None, compress_tokens=None,
                 row_shard=False, runtime=None, coordinator=None, workspace=None,
                 gate_plan_override=None, skip_deferred_commit=True, tree_verify=False):
        self.pool, self.layer = pool, layer
        self.weight = weights["norm"]
        self.deferred = deferred
        self.tree_verify = bool(tree_verify)
        ratio = pool.config.text["compress_ratios"][layer]
        self.ratio = ratio
        if ratio == 2:
            self.pending_values_view = rebase_view(pool.region(f"layer{layer}.pending_values"))
            self.pending_gates_view = rebase_view(pool.region(f"layer{layer}.pending_gates"))
            self.pending_position_view = rebase_view(pool.region(f"layer{layer}.pending_position"))
            self._pending_views = (
                self.pending_values_view,
                self.pending_gates_view,
                self.pending_position_view,
            )
        else:
            self.pending_values_view = self.pending_gates_view = self.pending_position_view = None
            self._pending_views = ()
        self.skip_deferred_commit = bool(
            ratio == 2
            and deferred
            and skip_deferred_commit
            and _ratio2_supports_skip_commit()
        )
        total_tokens, rows = source.shape[0], metadata.starts.numel()
        if row_shard:
            if proj_tokens is not None or compress_tokens is not None:
                raise ValueError("row-sharded compressor cannot combine with half-chunk projection capacities")
            c_tokens = metadata.positions.numel()
            p_tokens = total_tokens
        else:
            c_tokens = total_tokens if compress_tokens is None else compress_tokens
            p_tokens = c_tokens if proj_tokens is None else proj_tokens
            if not 0 < p_tokens <= c_tokens <= total_tokens:
                raise ValueError("compressor projection and compression capacities must fit the source rows")
        self.total = c_tokens
        device = source.device

        def alloc(shape, dtype, role):
            return declaration_tensor(examples, "compressor." + role, shape, dtype, device)

        values_dtype = torch.float32 if ratio == 2 else torch.bfloat16
        self.values = alloc((c_tokens, 512), values_dtype, f"values.r{ratio}")
        self.local_values = (
            alloc((p_tokens, 512), values_dtype, f"local_values.r{ratio}")
            if row_shard else self.values[:p_tokens]
        )
        self.values_gather = (
            PreparedGatherShards(
                self.local_values.view(torch.bfloat16), self.values.view(torch.bfloat16),
                runtime=runtime, session=session, coordinator=coordinator, name=f"{name}.values_gather",
            )
            if row_shard else None
        )
        self._dual_proj = None
        self._dual_program = None
        use_dual_proj = (
            ratio == 2
            and not row_shard
            and gate_plan_override is None
            and dual_bf16_gemv_supported(
                device,
                p_tokens,
                int(source.shape[1]),
                weights["values"],
                weights["gates"],
                source_dtype=source.dtype,
                out_a_fp32=True,
            )
        )
        if use_dual_proj:
            dual_proj = PreparedDualBf16Projection(
                weights["values"],
                weights["gates"],
                max_rows=p_tokens,
                out_a_fp32=True,
            )
            self._dual_program = dual_proj.program
            self._dual_proj = dual_proj.as_tuple()
            self.project_values = None
        else:
            self.project_values = UnquantizedProjection(
                source[:p_tokens], weights["values"], self.local_values,
                session=session, name=f"{name}.values",
            ).functional(session=session)
        self.output = alloc((c_tokens, 512), torch.bfloat16, "output")
        self.emitted = alloc((c_tokens,), torch.bool, "emitted")
        self.slots = alloc((c_tokens,), torch.int64, "slots")
        if examples is None:
            self.slots.fill_(-1)
        self.state_ids = persistent_copy(torch.arange(rows, dtype=torch.int64, device=device))
        record_numeric_tensor(self.state_ids)
        self.num_requests_i32 = persistent_copy(torch.tensor([rows], dtype=torch.int32, device=device))
        record_numeric_tensor(self.num_requests_i32)
        self.token_iota = persistent_copy(torch.arange(c_tokens, dtype=torch.int32, device=device))
        record_numeric_tensor(self.token_iota)
        self.arguments = dict(
            values=self.values, weight=weights["norm"], query_start_loc=metadata.query_start_loc,
            positions=metadata.starts, state_ids=self.state_ids, destination_slots=slots[:c_tokens],
            live_counts=metadata.live_counts, out=self.output, emitted=self.emitted, emitted_slots=self.slots,
        )
        self.gates_gather = None
        self.cr_gates_gather = None
        self.tree_stage_plan = None
        self.tree_stage_skip_commit = False
        self.tree_pair_qsl = None
        self.tree_pair_state_ids = None
        self.tree_pair_live = None
        if ratio == 2:
            self.gates = alloc(self.values.shape, self.values.dtype, "gates")
            self.local_gates = (
                alloc(self.local_values.shape, values_dtype, "local_gates")
                if row_shard else self.gates[:p_tokens]
            )
            self.gates_gather = (
                PreparedGatherShards(
                    self.local_gates.view(torch.bfloat16), self.gates.view(torch.bfloat16),
                    runtime=runtime, session=session, coordinator=coordinator, name=f"{name}.gates_gather",
                )
                if row_shard else None
            )
            if use_dual_proj:
                self.project_gates = None
            else:
                self.project_gates = UnquantizedProjection(
                    source[:p_tokens], weights["gates"], self.local_gates,
                    session=session, name=f"{name}.gates", plan_override=gate_plan_override,
                ).functional(session=session)
            if (self.gates_gather is not None
                    and isinstance(workspace, ScratchArena) and workspace.overlap
                    and not self.gates_gather.single
                    and self.project_values is not None
                    and self.project_values.plan is not None):
                self.cr_gates_gather = ConcurrentGatherShards(
                    self.gates_gather, workspace=workspace, session=session,
                    parallel_plans=(self.project_values.plan,),
                )
            self.pending = {
                key: alloc(
                    (rows, 512) if key != "pending_position" else (rows,),
                    torch.float32 if key != "pending_position" else torch.int64,
                    key,
                )
                for key in ("pending_values", "pending_gates", "pending_position")
            }
            self.arguments.update(gates=self.gates, **self.pending)
        self.plan = mla_compress.plan(mla_compress.Caps(
            device=device, max_tokens=c_tokens, max_requests=rows, max_states=rows, ratio=ratio,
        ))

        declaration = self.arguments

        def prepare(state):
            arguments = {
                key: value if key in ("weight", "state_ids") else torch.zeros_like(value)
                for key, value in declaration.items()
            }
            arguments["query_start_loc"].copy_(torch.arange(rows + 1, device=device) * c_tokens // rows)
            arguments["live_counts"].copy_(torch.tensor([c_tokens, rows], dtype=torch.int32, device=device))
            arguments["destination_slots"].copy_(torch.arange(c_tokens, device=device))
            if ratio == 2:
                arguments["pending_position"].fill_(-1)
            binding = state.bind(**arguments)
            return PreparedCall(run=lambda: state.run(binding))

        declare(session, (self.plan.request(name=name, prepare_call=prepare),))
        if self.tree_verify and ratio == 2:
            self.tree_stage_skip_commit = bool(_ratio2_supports_skip_commit())
            pair_tokens = 2 * c_tokens
            self.tree_pair_qsl = persistent_copy(
                torch.arange(0, pair_tokens + 1, 2, dtype=torch.int32, device=device)
            )
            self.tree_pair_state_ids = persistent_copy(
                torch.arange(c_tokens, dtype=torch.int64, device=device)
            )
            self.tree_pair_live = persistent_copy(
                torch.tensor([pair_tokens, c_tokens], dtype=torch.int32, device=device)
            )
            record_numeric_tensor(self.tree_pair_qsl)
            record_numeric_tensor(self.tree_pair_state_ids)
            record_numeric_tensor(self.tree_pair_live)
            self.tree_stage_plan = mla_compress.plan(
                mla_compress.Caps(
                    device=device,
                    max_tokens=pair_tokens,
                    max_requests=c_tokens,
                    max_states=c_tokens,
                    ratio=2,
                )
            )

            def prepare_tree_stage(state):
                p_vals = torch.zeros((pair_tokens, 512), dtype=torch.float32, device=device)
                p_gates = torch.zeros((pair_tokens, 512), dtype=torch.float32, device=device)
                p_pos = torch.zeros((c_tokens,), dtype=torch.int64, device=device)
                p_slots = torch.full((pair_tokens,), -1, dtype=torch.int64, device=device)
                p_pv = torch.zeros((c_tokens, 512), dtype=torch.float32, device=device)
                p_pg = torch.zeros((c_tokens, 512), dtype=torch.float32, device=device)
                p_pp = torch.full((c_tokens,), -1, dtype=torch.int64, device=device)
                p_out = torch.zeros((pair_tokens, 512), dtype=torch.bfloat16, device=device)
                p_emit = torch.zeros((pair_tokens,), dtype=torch.bool, device=device)
                p_eslots = torch.full((pair_tokens,), -1, dtype=torch.int64, device=device)
                binding = state.bind(
                    values=p_vals,
                    gates=p_gates,
                    weight=self.weight,
                    query_start_loc=self.tree_pair_qsl,
                    positions=p_pos,
                    state_ids=self.tree_pair_state_ids,
                    destination_slots=p_slots,
                    live_counts=self.tree_pair_live,
                    pending_values=p_pv,
                    pending_gates=p_pg,
                    pending_position=p_pp,
                    out=p_out,
                    emitted=p_emit,
                    emitted_slots=p_eslots,
                )
                return PreparedCall(run=lambda: state.run(binding))

            declare(session, (self.tree_stage_plan.request(name=f"{name}.tree_stage", prepare_call=prepare_tree_stage),))

    def functional(self, *, session):
        register_finalizer(session, self.release_examples)
        if self.values_gather is not None:
            self.values_gather.functional(session=session)
        if getattr(self, "cr_gates_gather", None) is not None:
            self.cr_gates_gather.functional(session=session)
        elif self.gates_gather is not None:
            self.gates_gather.functional(session=session)
        return self

    def release_examples(self):
        self.values = self.local_values = self.output = self.emitted = self.slots = self.arguments = None
        if self.ratio == 2:
            self.gates = self.local_gates = self.pending = None

    def _run_dual_proj(self, source):
        from b12x.gemm.bf16_gemv import bf16_dual_gemv_out

        w_values, w_gates, flags, n_a, n_b, max_rows, split_k, scratch_numel = self._dual_proj
        if source.shape[0] > max_rows:
            raise ValueError(
                f"dual compressor projection received {source.shape[0]} rows, exceeding prepared max_rows={max_rows}"
            )
        values = torch.empty((source.shape[0], n_a), dtype=torch.float32, device=source.device)
        gates = torch.empty((source.shape[0], n_b), dtype=torch.float32, device=source.device)
        scratch = torch.empty((scratch_numel,), dtype=torch.float32, device=source.device)
        bf16_dual_gemv_out(source, w_values, w_gates, values, gates, scratch, flags, max_rows, split_k)
        return values, gates

    def project_shard(self, source_shard):
        if getattr(self, "_dual_proj", None) is not None:
            return self._run_dual_proj(source_shard)
        values = self.project_values(source_shard)
        gates = self.project_gates(source_shard) if self.ratio == 2 else None
        return values, gates

    def _resolve_pending_views(self):
        if self._pending_views:
            return self._pending_views
        return tuple(
            self.pool.region(f"layer{self.layer}.{key}")
            for key in ("pending_values", "pending_gates", "pending_position")
        )

    def init_pending(self, metadata, device):
        if self.ratio != 2:
            return None
        rows = metadata.starts.numel()
        pending = {
            key: torch.empty(
                (rows, 512) if key != "pending_position" else (rows,),
                dtype=torch.float32 if key != "pending_position" else torch.int64,
                device=device,
            )
            for key in ("pending_values", "pending_gates", "pending_position")
        }
        gather_rows_three(self._resolve_pending_views(), metadata.state_rows, tuple(pending.values()))
        return pending

    def compress_half(self, values_half, gates_half, metadata, slots_half, *, half_idx, pending=None):
        from b12x.attention.mla_compress import run_ratio1 as _run_ratio1, run_ratio2 as _run_ratio2

        m = metadata
        h = values_half.shape[0]
        offset = 0 if half_idx == 0 else h
        nt = (m.live_counts[:1] - offset).clamp(0, h).to(torch.int32)
        qsl = torch.cat((m.query_start_loc[:1], nt), dim=0)
        counts = torch.cat((nt, m.live_counts[1:2]), dim=0)
        starts = m.starts if half_idx == 0 else m.starts + h
        output = torch.empty((h, 512), dtype=torch.bfloat16, device=values_half.device)
        emitted = torch.empty(h, dtype=torch.bool, device=values_half.device)
        emitted_slots = torch.empty((h,), dtype=torch.int64, device=values_half.device)
        if self.ratio == 2:
            if pending is None:
                raise ValueError("ratio 2 half-chunk compression requires pending carry tensors")
            if half_idx == 1 and getattr(self, "skip_deferred_commit", False):
                _run_ratio2(
                    self.plan.handle, values_half, gates_half, self.weight, qsl, starts,
                    self.state_ids, slots_half, counts, *pending.values(), output, emitted, emitted_slots,
                    skip_commit=True,
                )
            else:
                _run_ratio2(
                    self.plan.handle, values_half, gates_half, self.weight, qsl, starts,
                    self.state_ids, slots_half, counts, *pending.values(), output, emitted, emitted_slots,
                )
            if half_idx == 1 and not self.deferred:
                active = m.lengths > 0
                has_carry = active & (pending["pending_position"] >= 0)
                dst_values, dst_gates, dst_position = self._resolve_pending_views()
                save_hidden(pending["pending_values"].view(pending["pending_values"].shape[0], -1),
                            dst_values, m.state_rows, has_carry)
                save_hidden(pending["pending_gates"].view(pending["pending_gates"].shape[0], -1),
                            dst_gates, m.state_rows, has_carry)
                save_hidden(pending["pending_position"].view(pending["pending_position"].shape[0], -1),
                            dst_position, m.state_rows, active)
        else:
            _run_ratio1(
                self.plan.handle, values_half, self.weight, qsl, starts,
                self.state_ids, slots_half, counts, output, emitted, emitted_slots,
            )
        return output, emitted_slots

    def __call__(self, source, metadata, slots, *, gates=None):
        from b12x.attention.mla_compress import run_ratio1 as _run_ratio1, run_ratio2 as _run_ratio2

        m = metadata
        total = self.total if self.values_gather is not None else source.shape[0]
        output = torch.empty((total, 512), dtype=torch.bfloat16, device=source.device)
        emitted = torch.empty(total, dtype=torch.bool, device=source.device)
        emitted_slots = torch.empty((total,), dtype=torch.int64, device=source.device)
        state_ids = self.state_ids
        side_gates, gates = gates, None
        if self.ratio == 2:
            pending = {
                key: torch.empty(
                    (m.starts.numel(), 512) if key != "pending_position" else (m.starts.numel(),),
                    dtype=torch.float32 if key != "pending_position" else torch.int64,
                    device=source.device,
                )
                for key in ("pending_values", "pending_gates", "pending_position")
            }
            dst_values, dst_gates, dst_position = self._resolve_pending_views()
            gather_rows_three((dst_values, dst_gates, dst_position), m.state_rows, tuple(pending.values()))
            if side_gates is not None:
                values = self.project_values(source)
                gates = side_gates(values)
            elif getattr(self, "_dual_proj", None) is not None:
                values, gates = self._run_dual_proj(source)
            else:
                gates = self.project_gates(source)
                if getattr(self, "cr_gates_gather", None) is not None:
                    p_gates = self.cr_gates_gather.start(gates.view(torch.bfloat16), anchors=(source,))
                    values = self.project_values(source)
                    gates = self.cr_gates_gather.finish(p_gates, values).view(torch.float32)
                else:
                    if self.gates_gather is not None:
                        gates = self.gates_gather(gates.view(torch.bfloat16)).view(torch.float32)
                    values = self.project_values(source)
            if self.values_gather is not None:
                values = self.values_gather(values.view(torch.bfloat16)).view(torch.float32)
            if getattr(self, "skip_deferred_commit", False):
                _run_ratio2(
                    self.plan.handle, values, gates, self.weight, m.query_start_loc, m.starts,
                    state_ids, slots, m.live_counts, *pending.values(), output, emitted, emitted_slots,
                    skip_commit=True,
                )
            else:
                _run_ratio2(
                    self.plan.handle, values, gates, self.weight, m.query_start_loc, m.starts,
                    state_ids, slots, m.live_counts, *pending.values(), output, emitted, emitted_slots,
                )
            if not self.deferred:
                if source.is_cuda:
                    p_vals = pending["pending_values"]
                    p_gates = pending["pending_gates"]
                    p_pos = pending["pending_position"]
                    torch.library.wrap_triton(_save_compressor_pending)[(m.starts.numel(),)](
                        p_vals, p_gates, p_pos, dst_values, dst_gates, dst_position,
                        m.state_rows, m.lengths,
                        p_vals.shape[1], triton.next_power_of_2(p_vals.shape[1]),
                        p_vals.stride(0), p_gates.stride(0),
                        dst_values.stride(0), dst_gates.stride(0), dst_position.stride(0),
                        m.state_rows.stride(0), m.lengths.stride(0),
                    )
                else:
                    for value, dst in (
                        (pending["pending_values"], dst_values),
                        (pending["pending_gates"], dst_gates),
                        (pending["pending_position"], dst_position),
                    ):
                        save_hidden(value.view(value.shape[0], -1), dst, m.state_rows, m.lengths > 0)
        else:
            if side_gates is not None:
                raise ValueError("only ratio-2 compressors project gates")
            values = self.project_values(source)
            if self.values_gather is not None:
                values = self.values_gather(values.view(torch.bfloat16))
            _run_ratio1(
                self.plan.handle, values, self.weight, m.query_start_loc, m.starts,
                state_ids, slots, m.live_counts, output, emitted, emitted_slots,
            )
        return output, emitted_slots, (values, gates)

    def commit(self, counts, records, metadata):
        if self.ratio != 2:
            return
        m = metadata
        values, gates = records
        dst_values, dst_gates, dst_position = self._resolve_pending_views()
        if values.is_cuda:
            torch.library.wrap_triton(_commit_compressor_pending)[(counts.numel(),)](
                values, gates, dst_values, dst_gates, dst_position,
                m.state_rows, m.starts, m.query_start_loc, counts,
                values.shape[0], values.shape[1], triton.next_power_of_2(values.shape[1]),
                values.stride(0), values.stride(1), gates.stride(0), gates.stride(1),
                dst_values.stride(0), dst_gates.stride(0), dst_position.stride(0),
                m.state_rows.stride(0), m.starts.stride(0), m.query_start_loc.stride(0), counts.stride(0),
            )
            return
        last = (m.query_start_loc[:-1] + counts - 1).long().clamp(0, values.shape[0] - 1)
        position = m.starts + counts - 1
        pending = (counts > 0) & (position % 2 == 0)
        save_hidden(values[last], dst_values, m.state_rows, pending)
        save_hidden(gates[last], dst_gates, m.state_rows, pending)
        tags = torch.where(position % 2 == 0, position, -1).view(-1, 1)
        save_hidden(tags, dst_position, m.state_rows, counts > 0)

    def stage_tree(self, source, metadata, tree_plan: TreeGlobalKVGeometry):
        """Project source rows and stage collision-free tree compressed latents without mutating committed state."""
        from b12x.attention.mla_compress import run_ratio1 as _run_ratio1, run_ratio2 as _run_ratio2

        m = metadata
        total = source.shape[0]
        device = source.device
        if self.ratio == 2:
            if self.tree_stage_plan is None:
                raise RuntimeError("tree global KV staging requires PreparedCompressor(..., tree_verify=True)")
            if getattr(self, "_dual_proj", None) is not None:
                values, gates = self._run_dual_proj(source)
            else:
                gates = self.project_gates(source)
                values = self.project_values(source)
            pool_pv, pool_pg, _ = self._resolve_pending_views()
            pair_values = torch.empty((2 * total, 512), dtype=torch.float32, device=device)
            pair_gates = torch.empty((2 * total, 512), dtype=torch.float32, device=device)
            pair_slots = torch.empty((2 * total,), dtype=torch.int64, device=device)
            pair_starts = torch.empty((total,), dtype=torch.int64, device=device)
            torch.library.wrap_triton(_gather_tree_ratio2_pairs_kernel)[(total,)](
                values,
                gates,
                pool_pv,
                pool_pg,
                m.requests.contiguous(),
                m.state_rows.contiguous(),
                tree_plan.physical_slots.contiguous(),
                tree_plan.pair_even_tok.contiguous(),
                tree_plan.pair_use_pending.contiguous(),
                tree_plan.comp_pos.contiguous(),
                pair_values,
                pair_gates,
                pair_slots,
                pair_starts,
                VAL_STRIDE=values.stride(0),
                GATE_STRIDE=gates.stride(0),
                PV_STRIDE=pool_pv.stride(0),
                PG_STRIDE=pool_pg.stride(0),
                OUT_V_STRIDE=pair_values.stride(0),
                OUT_G_STRIDE=pair_gates.stride(0),
                DIM=512,
                num_warps=4,
            )
            dummy_pv = torch.empty((total, 512), dtype=torch.float32, device=device)
            dummy_pg = torch.empty((total, 512), dtype=torch.float32, device=device)
            dummy_pp = torch.empty((total,), dtype=torch.int64, device=device)
            out_pairs = torch.empty((2 * total, 512), dtype=torch.bfloat16, device=device)
            emitted_pairs = torch.empty((2 * total,), dtype=torch.bool, device=device)
            emitted_slots_pairs = torch.empty((2 * total,), dtype=torch.int64, device=device)
            r2_kwargs = {"skip_commit": True} if getattr(self, "tree_stage_skip_commit", False) else {}
            _run_ratio2(
                self.tree_stage_plan.handle,
                pair_values,
                pair_gates,
                self.weight,
                self.tree_pair_qsl,
                pair_starts,
                self.tree_pair_state_ids,
                pair_slots,
                self.tree_pair_live,
                dummy_pv,
                dummy_pg,
                dummy_pp,
                out_pairs,
                emitted_pairs,
                emitted_slots_pairs,
                **r2_kwargs,
            )
            latent = out_pairs[1::2].contiguous()
            return latent, tree_plan.physical_slots, tree_plan.comp_pos, (values, gates)

        values = self.project_values(source)
        output = torch.empty((total, 512), dtype=torch.bfloat16, device=device)
        emitted = torch.empty((total,), dtype=torch.bool, device=device)
        emitted_slots = torch.empty((total,), dtype=torch.int64, device=device)
        _run_ratio1(
            self.plan.handle,
            values,
            self.weight,
            m.query_start_loc,
            m.starts,
            self.state_ids,
            tree_plan.physical_slots,
            m.live_counts,
            output,
            emitted,
            emitted_slots,
        )
        return output, emitted_slots, tree_plan.comp_pos, (values, None)

    def commit_tree_pending(self, counts, values, gates, metadata, accepted_path):
        """Commit ratio=2 terminal even-node pending state for an accepted tree path."""
        if self.ratio != 2:
            return
        m = metadata
        dest_values, dest_gates, dest_position = self._resolve_pending_views()
        last_step = (counts.long() - 1).clamp(0, accepted_path.shape[1] - 1)
        last_node = accepted_path.gather(1, last_step[:, None]).squeeze(1).long()
        last = (m.query_start_loc[:-1].long() + last_node).clamp(0, values.shape[0] - 1)
        position = m.starts.long() + counts.long() - 1
        active = (counts > 0) & (m.state_rows > 0)
        pending = active & ((position & 1) == 0)
        for source, destination in ((values, dest_values), (gates, dest_gates)):
            save_hidden(source[last], destination, m.state_rows, pending)
        tags = torch.where((position & 1) == 0, position, -1).view(-1, 1)
        save_hidden(tags, dest_position, m.state_rows, active)


_TREE_STAGE_STREAMS: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()


def _get_tree_stage_stream(workspace: ScratchArena, session) -> torch.cuda.ExternalStream:
    """Return a shared high-priority non-blocking side stream for tree global-KV staging."""
    stream = _TREE_STAGE_STREAMS.get(workspace)
    if stream is None:
        from cuda.bindings import driver as cuda

        with torch.cuda.device(workspace.device):
            pstatus, _least, greatest = cuda.cuCtxGetStreamPriorityRange()
            if pstatus == cuda.CUresult.CUDA_SUCCESS and greatest < 0:
                status, handle = cuda.cuStreamCreateWithPriority(
                    cuda.CUstream_flags.CU_STREAM_NON_BLOCKING, greatest
                )
            else:
                status, handle = cuda.cuStreamCreate(cuda.CUstream_flags.CU_STREAM_NON_BLOCKING)
            if status != cuda.CUresult.CUDA_SUCCESS:
                raise RuntimeError(f"cannot create tree-stage overlap stream: {status}")
            stream = torch.cuda.ExternalStream(int(handle), device=workspace.device)
        weakref.finalize(stream, cuda.cuStreamDestroy, handle).atexit = False
        _TREE_STAGE_STREAMS[workspace] = stream
    add_streams = getattr(session, "add_auxiliary_streams", None)
    if callable(add_streams):
        add_streams(stream)
    return stream


def _supports_bf16_gemv_side_stream(proj) -> bool:
    return (
        isinstance(proj, UnquantizedProjection)
        and proj.plan is not None
        and not getattr(proj, "dense", False)
        and not getattr(proj, "fused", False)
        and proj.bias is None
        and getattr(proj, "alpha", 1.0) == 1.0
    )


def _run_bf16_gemv_on_current_stream(source, weight, out, flags, plan_handle):
    from b12x.preparation.types import plan_from_handle, require_prepared

    require_prepared(plan_from_handle(plan_handle), "gemm.bf16_gemv", source.device).run(
        source, weight, out=out, bias=None, flags=flags
    )


@torch.library.custom_op(
    "flare::start_tree_stage_r2",
    mutates_args=(
        "values",
        "gates",
        "pair_values",
        "pair_gates",
        "pair_slots",
        "pair_starts",
        "dummy_pv",
        "dummy_pg",
        "dummy_pp",
        "out_pairs",
        "emitted_pairs",
        "emitted_slots_pairs",
        "latent",
        "keys_raw",
        "keys",
        "gate_flags",
        "val_flags",
        "ik_flags",
        "index_cache",
        "latent_cache",
    ),
)
def _start_tree_stage_r2(
    source: torch.Tensor,
    pool_pv: torch.Tensor,
    pool_pg: torch.Tensor,
    requests: torch.Tensor,
    state_rows: torch.Tensor,
    physical_slots: torch.Tensor,
    pair_even_tok: torch.Tensor,
    pair_use_pending: torch.Tensor,
    comp_pos: torch.Tensor,
    comp_angles: torch.Tensor,
    tree_pair_qsl: torch.Tensor,
    tree_pair_state_ids: torch.Tensor,
    tree_pair_live: torch.Tensor,
    gate_w: torch.Tensor,
    val_w: torch.Tensor,
    comp_norm_w: torch.Tensor,
    ik_w: torch.Tensor,
    index_norm_w: torch.Tensor,
    gate_flags: torch.Tensor | None,
    val_flags: torch.Tensor | None,
    ik_flags: torch.Tensor | None,
    values: torch.Tensor,
    gates: torch.Tensor,
    pair_values: torch.Tensor,
    pair_gates: torch.Tensor,
    pair_slots: torch.Tensor,
    pair_starts: torch.Tensor,
    dummy_pv: torch.Tensor,
    dummy_pg: torch.Tensor,
    dummy_pp: torch.Tensor,
    out_pairs: torch.Tensor,
    emitted_pairs: torch.Tensor,
    emitted_slots_pairs: torch.Tensor,
    latent: torch.Tensor,
    keys_raw: torch.Tensor,
    keys: torch.Tensor,
    index_cache: torch.Tensor,
    latent_cache: torch.Tensor,
    gate_plan: int,
    val_plan: int,
    compress_plan: int,
    ik_plan: int,
    indexer_plan: int,
    writer_plan: int,
    eps: float,
    write_index_cache: bool,
    skip_commit: bool,
    stream: int,
) -> None:
    from b12x.attention import compressed_sparse_mla as mla
    from b12x.attention import dsa_indexer as dsa
    from b12x.preparation.types import plan_from_handle

    stage = torch.cuda.ExternalStream(stream, device=source.device)
    stage.wait_stream(torch.cuda.current_stream(source.device))
    with torch.cuda.stream(stage):
        _run_bf16_gemv_on_current_stream(source, gate_w, gates, gate_flags, gate_plan)
        _run_bf16_gemv_on_current_stream(source, val_w, values, val_flags, val_plan)
        total = source.shape[0]
        _gather_tree_ratio2_pairs_kernel[(total,)](
            values,
            gates,
            pool_pv,
            pool_pg,
            requests,
            state_rows,
            physical_slots,
            pair_even_tok,
            pair_use_pending,
            comp_pos,
            pair_values,
            pair_gates,
            pair_slots,
            pair_starts,
            VAL_STRIDE=values.stride(0),
            GATE_STRIDE=gates.stride(0),
            PV_STRIDE=pool_pv.stride(0),
            PG_STRIDE=pool_pg.stride(0),
            OUT_V_STRIDE=pair_values.stride(0),
            OUT_G_STRIDE=pair_gates.stride(0),
            DIM=512,
            num_warps=4,
        )
        binding = mla_compress.bind(
            plan_from_handle(compress_plan),
            values=pair_values,
            gates=pair_gates,
            weight=comp_norm_w,
            query_start_loc=tree_pair_qsl,
            positions=pair_starts,
            state_ids=tree_pair_state_ids,
            destination_slots=pair_slots,
            live_counts=tree_pair_live,
            pending_values=dummy_pv,
            pending_gates=dummy_pg,
            pending_position=dummy_pp,
            out=out_pairs,
            emitted=emitted_pairs,
            emitted_slots=emitted_slots_pairs,
        )
        if skip_commit:
            binding._state.run(binding, skip_commit=True)
        else:
            binding._state.run(binding)
        latent.copy_(out_pairs[1::2])
        _run_bf16_gemv_on_current_stream(latent, ik_w, keys_raw, ik_flags, ik_plan)
        _index_norm_and_rotate_kernel[(total, 2)](
            keys_raw, index_norm_w, comp_angles, keys, latent, eps, num_warps=4
        )
        if write_index_cache:
            dsa.quantize_write_index_k_mxfp4(
                plan_from_handle(indexer_plan),
                keys,
                index_k_cache=index_cache,
                slot_mapping=physical_slots,
            )
        mla.write_cache(latent, latent_cache, physical_slots, plan=plan_from_handle(writer_plan))


@_start_tree_stage_r2.register_fake
def _fake_start_tree_stage_r2(
    source, pool_pv, pool_pg, requests, state_rows, physical_slots, pair_even_tok, pair_use_pending,
    comp_pos, comp_angles, tree_pair_qsl, tree_pair_state_ids, tree_pair_live,
    gate_w, val_w, comp_norm_w, ik_w, index_norm_w, gate_flags, val_flags, ik_flags,
    values, gates, pair_values, pair_gates, pair_slots, pair_starts,
    dummy_pv, dummy_pg, dummy_pp, out_pairs, emitted_pairs, emitted_slots_pairs,
    latent, keys_raw, keys, index_cache, latent_cache,
    gate_plan, val_plan, compress_plan, ik_plan, indexer_plan, writer_plan, eps,
    write_index_cache, skip_commit, stream,
):
    pass


@torch.library.custom_op(
    "flare::start_tree_stage_r2_dual",
    mutates_args=(
        "values",
        "gates",
        "dual_scratch",
        "dual_flags",
        "pair_values",
        "pair_gates",
        "pair_slots",
        "pair_starts",
        "dummy_pv",
        "dummy_pg",
        "dummy_pp",
        "out_pairs",
        "emitted_pairs",
        "emitted_slots_pairs",
        "latent",
        "keys_raw",
        "keys",
        "ik_flags",
        "index_cache",
        "latent_cache",
    ),
)
def _start_tree_stage_r2_dual(
    source: torch.Tensor,
    pool_pv: torch.Tensor,
    pool_pg: torch.Tensor,
    requests: torch.Tensor,
    state_rows: torch.Tensor,
    physical_slots: torch.Tensor,
    pair_even_tok: torch.Tensor,
    pair_use_pending: torch.Tensor,
    comp_pos: torch.Tensor,
    comp_angles: torch.Tensor,
    tree_pair_qsl: torch.Tensor,
    tree_pair_state_ids: torch.Tensor,
    tree_pair_live: torch.Tensor,
    val_w: torch.Tensor,
    gate_w: torch.Tensor,
    comp_norm_w: torch.Tensor,
    ik_w: torch.Tensor,
    index_norm_w: torch.Tensor,
    dual_scratch: torch.Tensor,
    dual_flags: torch.Tensor,
    ik_flags: torch.Tensor | None,
    values: torch.Tensor,
    gates: torch.Tensor,
    pair_values: torch.Tensor,
    pair_gates: torch.Tensor,
    pair_slots: torch.Tensor,
    pair_starts: torch.Tensor,
    dummy_pv: torch.Tensor,
    dummy_pg: torch.Tensor,
    dummy_pp: torch.Tensor,
    out_pairs: torch.Tensor,
    emitted_pairs: torch.Tensor,
    emitted_slots_pairs: torch.Tensor,
    latent: torch.Tensor,
    keys_raw: torch.Tensor,
    keys: torch.Tensor,
    index_cache: torch.Tensor,
    latent_cache: torch.Tensor,
    dual_max_rows: int,
    dual_split_k: int,
    compress_plan: int,
    ik_plan: int,
    indexer_plan: int,
    writer_plan: int,
    eps: float,
    write_index_cache: bool,
    skip_commit: bool,
    stream: int,
) -> None:
    from b12x.attention import compressed_sparse_mla as mla
    from b12x.attention import dsa_indexer as dsa
    from b12x.gemm.bf16_gemv import bf16_dual_gemv_out
    from b12x.preparation.types import plan_from_handle

    stage = torch.cuda.ExternalStream(stream, device=source.device)
    stage.wait_stream(torch.cuda.current_stream(source.device))
    with torch.cuda.stream(stage):
        bf16_dual_gemv_out(
            source, val_w, gate_w, values, gates, dual_scratch, dual_flags, dual_max_rows, dual_split_k
        )
        total = source.shape[0]
        _gather_tree_ratio2_pairs_kernel[(total,)](
            values,
            gates,
            pool_pv,
            pool_pg,
            requests,
            state_rows,
            physical_slots,
            pair_even_tok,
            pair_use_pending,
            comp_pos,
            pair_values,
            pair_gates,
            pair_slots,
            pair_starts,
            VAL_STRIDE=values.stride(0),
            GATE_STRIDE=gates.stride(0),
            PV_STRIDE=pool_pv.stride(0),
            PG_STRIDE=pool_pg.stride(0),
            OUT_V_STRIDE=pair_values.stride(0),
            OUT_G_STRIDE=pair_gates.stride(0),
            DIM=512,
            num_warps=4,
        )
        binding = mla_compress.bind(
            plan_from_handle(compress_plan),
            values=pair_values,
            gates=pair_gates,
            weight=comp_norm_w,
            query_start_loc=tree_pair_qsl,
            positions=pair_starts,
            state_ids=tree_pair_state_ids,
            destination_slots=pair_slots,
            live_counts=tree_pair_live,
            pending_values=dummy_pv,
            pending_gates=dummy_pg,
            pending_position=dummy_pp,
            out=out_pairs,
            emitted=emitted_pairs,
            emitted_slots=emitted_slots_pairs,
        )
        if skip_commit:
            binding._state.run(binding, skip_commit=True)
        else:
            binding._state.run(binding)
        latent.copy_(out_pairs[1::2])
        _run_bf16_gemv_on_current_stream(latent, ik_w, keys_raw, ik_flags, ik_plan)
        _index_norm_and_rotate_kernel[(total, 2)](
            keys_raw, index_norm_w, comp_angles, keys, latent, eps, num_warps=4
        )
        if write_index_cache:
            dsa.quantize_write_index_k_mxfp4(
                plan_from_handle(indexer_plan),
                keys,
                index_k_cache=index_cache,
                slot_mapping=physical_slots,
            )
        mla.write_cache(latent, latent_cache, physical_slots, plan=plan_from_handle(writer_plan))


@_start_tree_stage_r2_dual.register_fake
def _fake_start_tree_stage_r2_dual(
    source, pool_pv, pool_pg, requests, state_rows, physical_slots, pair_even_tok, pair_use_pending,
    comp_pos, comp_angles, tree_pair_qsl, tree_pair_state_ids, tree_pair_live,
    val_w, gate_w, comp_norm_w, ik_w, index_norm_w, dual_scratch, dual_flags, ik_flags,
    values, gates, pair_values, pair_gates, pair_slots, pair_starts,
    dummy_pv, dummy_pg, dummy_pp, out_pairs, emitted_pairs, emitted_slots_pairs,
    latent, keys_raw, keys, index_cache, latent_cache,
    dual_max_rows, dual_split_k, compress_plan, ik_plan, indexer_plan, writer_plan, eps,
    write_index_cache, skip_commit, stream,
):
    pass


@torch.library.custom_op(
    "flare::start_tree_stage_r1",
    mutates_args=(
        "values",
        "latent",
        "emitted",
        "emitted_slots",
        "keys_raw",
        "keys",
        "val_flags",
        "ik_flags",
        "index_cache",
        "latent_cache",
    ),
)
def _start_tree_stage_r1(
    source: torch.Tensor,
    query_start_loc: torch.Tensor,
    starts: torch.Tensor,
    state_ids: torch.Tensor,
    physical_slots: torch.Tensor,
    live_counts: torch.Tensor,
    comp_angles: torch.Tensor,
    val_w: torch.Tensor,
    comp_norm_w: torch.Tensor,
    ik_w: torch.Tensor,
    index_norm_w: torch.Tensor,
    val_flags: torch.Tensor | None,
    ik_flags: torch.Tensor | None,
    values: torch.Tensor,
    latent: torch.Tensor,
    emitted: torch.Tensor,
    emitted_slots: torch.Tensor,
    keys_raw: torch.Tensor,
    keys: torch.Tensor,
    index_cache: torch.Tensor,
    latent_cache: torch.Tensor,
    val_plan: int,
    compress_plan: int,
    ik_plan: int,
    indexer_plan: int,
    writer_plan: int,
    eps: float,
    write_index_cache: bool,
    stream: int,
) -> None:
    from b12x.attention import compressed_sparse_mla as mla
    from b12x.attention import dsa_indexer as dsa
    from b12x.preparation.types import plan_from_handle

    stage = torch.cuda.ExternalStream(stream, device=source.device)
    stage.wait_stream(torch.cuda.current_stream(source.device))
    with torch.cuda.stream(stage):
        _run_bf16_gemv_on_current_stream(source, val_w, values, val_flags, val_plan)
        binding = mla_compress.bind(
            plan_from_handle(compress_plan),
            values=values,
            weight=comp_norm_w,
            query_start_loc=query_start_loc,
            positions=starts,
            state_ids=state_ids,
            destination_slots=physical_slots,
            live_counts=live_counts,
            out=latent,
            emitted=emitted,
            emitted_slots=emitted_slots,
        )
        binding._state.run(binding)
        _run_bf16_gemv_on_current_stream(latent, ik_w, keys_raw, ik_flags, ik_plan)
        _index_norm_and_rotate_kernel[(source.shape[0], 2)](
            keys_raw, index_norm_w, comp_angles, keys, latent, eps, num_warps=4
        )
        if write_index_cache:
            dsa.quantize_write_index_k_mxfp4(
                plan_from_handle(indexer_plan),
                keys,
                index_k_cache=index_cache,
                slot_mapping=emitted_slots,
            )
        mla.write_cache(latent, latent_cache, emitted_slots, plan=plan_from_handle(writer_plan))


@_start_tree_stage_r1.register_fake
def _fake_start_tree_stage_r1(
    source, query_start_loc, starts, state_ids, physical_slots, live_counts, comp_angles,
    val_w, comp_norm_w, ik_w, index_norm_w, val_flags, ik_flags,
    values, latent, emitted, emitted_slots, keys_raw, keys, index_cache, latent_cache,
    val_plan, compress_plan, ik_plan, indexer_plan, writer_plan, eps,
    write_index_cache, stream,
):
    pass


@torch.library.custom_op(
    "flare::join_tree_stage",
    mutates_args=("live_bufs", "index_cache", "latent_cache"),
)
def _join_tree_stage(
    source: torch.Tensor,
    dependency: torch.Tensor,
    live_bufs: list[torch.Tensor],
    read_bufs: list[torch.Tensor],
    index_cache: torch.Tensor,
    latent_cache: torch.Tensor,
    stream: int,
) -> None:
    torch.cuda.current_stream(source.device).wait_stream(
        torch.cuda.ExternalStream(stream, device=source.device)
    )


@_join_tree_stage.register_fake
def _fake_join_tree_stage(
    source, dependency, live_bufs, read_bufs, index_cache, latent_cache, stream
):
    pass


class PreparedGlobalKV:
    """Project and store every source row before decoder queries are packed."""

    def __init__(self, layer, weights, source, scratch, metadata, pool, rotary, *,
                 session, name, indices, deferred=False, examples=None,
                 proj_tokens=None, compress_tokens=None,
                 row_shard=False, runtime=None, coordinator=None, workspace=None,
                 gate_plan_override=None,
                 fuse_index_k_quant: bool = True, fuse_index_latent_cache: bool = True,
                 tree_verify=False):
        self.rotary = rotary
        self.ratio = pool.config.text["compress_ratios"][layer]
        self.fuse_index_k_quant = bool(fuse_index_k_quant)
        self.fuse_index_latent_cache = bool(fuse_index_latent_cache)
        total = metadata.positions.numel() if row_shard else source.shape[0]
        if indices.metadata is not metadata or indices.position.shape != (total,):
            raise ValueError("global KV indices must describe every source row")
        c_tokens = total if compress_tokens is None else compress_tokens
        slots = indices.compressed(self.ratio).slots
        self.angles = indices.rotary_angles(rotary, compressed=True, ratio=self.ratio)
        self.compressor = PreparedCompressor(
            layer, weights["compressor"], source, metadata, pool, slots,
            session=session, name=f"{name}.compress", deferred=deferred,
            examples=examples, proj_tokens=proj_tokens, compress_tokens=compress_tokens,
            row_shard=row_shard, runtime=runtime, coordinator=coordinator, workspace=workspace,
            gate_plan_override=gate_plan_override, tree_verify=tree_verify,
        )
        self.index_key = UnquantizedProjection(
            self.compressor.output, weights["index_k"],
            scratch.index_keys[:c_tokens], session=session, name=f"{name}.index_key",
        ).functional(session=session)
        self.eps = pool.config.text["rms_norm_eps"]
        self.index_norm_weight = weights["index_norm"]
        record_numeric_tensor(self.index_norm_weight)
        self.index_norm = (None if self.angles.split else PreparedRMSNorm(
            scratch.index_keys[:c_tokens], weights["index_norm"], scratch.normalized_keys[:c_tokens],
            eps=self.eps, session=session, name=name + ".index_norm",
        ).functional())
        self.writer = PreparedCompressedCacheWriter(
            self.compressor.output, pool.pages[f"layer{layer}.latent_page"], self.compressor.slots,
            page_size=PAGE_TOKENS // self.ratio, kind="indexed", session=session,
            name=f"{name}.compressed_write",
        ).functional(session=session)
        self.compressor.functional(session=session)

    def plans(self):
        result = [self.compressor.plan, self.index_key.plan, self.writer.plan]
        if getattr(self.compressor, "project_values", None) is not None:
            result.insert(0, self.compressor.project_values.plan)
        if getattr(self.compressor, "tree_stage_plan", None) is not None:
            result.append(self.compressor.tree_stage_plan)
        if self.index_norm is not None:
            result.append(self.index_norm.plan)
        if getattr(self.compressor, "project_gates", None) is not None:
            result.append(self.compressor.project_gates.plan)
        return tuple(p for p in result if p is not None)

    def supports_side_stream_tree_stage(self) -> bool:
        """Return True when ``stage_tree`` can execute asynchronously via ``start_stage_tree``."""
        comp = self.compressor
        if not comp.tree_verify or self.angles is None or not self.angles.split or self.index_norm is not None:
            return False
        if not _supports_bf16_gemv_side_stream(self.index_key):
            return False
        if self.ratio == 2:
            if comp.tree_stage_plan is None:
                return False
            if getattr(comp, "_dual_proj", None) is not None:
                return True
            return _supports_bf16_gemv_side_stream(comp.project_values) and _supports_bf16_gemv_side_stream(comp.project_gates)
        return comp.plan is not None and _supports_bf16_gemv_side_stream(comp.project_values)

    def _rotate_and_write(self, latent, slots, comp_pos, indexer, *, comp_angles=None):
        keys_raw = self.index_key(latent)
        if self.angles is not None and self.angles.split:
            if comp_angles is None:
                comp_angles = self.angles(comp_pos)
            keys = _index_norm_and_rotate(keys_raw, self.index_norm_weight, latent, comp_angles, self.eps)
            if indexer is not None:
                indexer.write_keys(keys, slots)
        elif self.angles is not None:
            if comp_angles is None:
                comp_angles = self.angles(comp_pos)
            keys = self.index_norm(keys_raw)
            self.angles.apply(keys, comp_angles)
            if indexer is not None:
                indexer.write_keys(keys, slots)
            self.angles.apply(latent, comp_angles)
        else:
            keys = torch.empty_like(keys_raw) if self.index_norm is None else self.index_norm(keys_raw)
            if self.index_norm is None:
                normalize(keys_raw, self.index_norm_weight, keys, self.eps)
            self.rotary.apply(keys, comp_pos, compressed=True)
            if indexer is not None:
                indexer.write_keys(keys, slots)
            self.rotary.apply(latent, comp_pos, compressed=True)
        self.writer(latent, slots)

    def stage_tree(self, source, indexer, metadata, tree_plan: TreeGlobalKVGeometry) -> _TreeStageRecord:
        """Stage read-only tree global KV into free staging slots without mutating committed pages."""
        latent, slots, comp_pos, (values, gates) = self.compressor.stage_tree(source, metadata, tree_plan)
        self._rotate_and_write(latent, slots, comp_pos, indexer, comp_angles=tree_plan.comp_angles)
        return _TreeStageRecord(values=values, gates=gates, stage_physical_slots=slots)

    def start_stage_tree(
        self,
        source: torch.Tensor,
        indexer: PreparedMXFP4Indexer,
        metadata,
        tree_plan: TreeGlobalKVGeometry,
        *,
        stream_handle: int,
        anchors: tuple[torch.Tensor, ...] = (),
    ):
        """Launch read-only tree global-KV staging on an auxiliary stream to overlap with primary selection."""
        comp = self.compressor
        m = metadata
        total = source.shape[0]
        device = source.device
        comp_angles = tree_plan.comp_angles if tree_plan.comp_angles is not None else self.angles(tree_plan.comp_pos)
        phys_slots = tree_plan.physical_slots.contiguous()
        keys_raw = self.index_key.allocate(device)
        keys = torch.empty((total, 128), dtype=torch.bfloat16, device=device)
        val_flags = getattr(comp.project_values, "persistent_flags", None)
        ik_flags = getattr(self.index_key, "persistent_flags", None)
        write_index_cache = bool(tree_plan.uses_scratch_page)

        if self.ratio == 2:
            pool_pv, pool_pg, _ = comp._resolve_pending_views()
            pair_values = torch.empty((2 * total, 512), dtype=torch.float32, device=device)
            pair_gates = torch.empty((2 * total, 512), dtype=torch.float32, device=device)
            pair_slots = torch.empty((2 * total,), dtype=torch.int64, device=device)
            pair_starts = torch.empty((total,), dtype=torch.int64, device=device)
            dummy_pv = torch.empty((total, 512), dtype=torch.float32, device=device)
            dummy_pg = torch.empty((total, 512), dtype=torch.float32, device=device)
            dummy_pp = torch.empty((total,), dtype=torch.int64, device=device)
            out_pairs = torch.empty((2 * total, 512), dtype=torch.bfloat16, device=device)
            emitted_pairs = torch.empty((2 * total,), dtype=torch.bool, device=device)
            emitted_slots_pairs = torch.empty((2 * total,), dtype=torch.int64, device=device)
            latent = torch.empty((total, 512), dtype=torch.bfloat16, device=device)
            req_c = m.requests.contiguous()
            srow_c = m.state_rows.contiguous()
            pe_c = tree_plan.pair_even_tok.contiguous()
            pup_c = tree_plan.pair_use_pending.contiguous()
            cp_c = tree_plan.comp_pos.contiguous()
            skip_commit = bool(getattr(comp, "tree_stage_skip_commit", False))
            dual_proj = getattr(comp, "_dual_proj", None)
            if dual_proj is not None:
                w_values, w_gates, dual_flags, n_a, n_b, dual_max_rows, dual_split_k, dual_scratch_numel = dual_proj
                if total > dual_max_rows:
                    raise ValueError(
                        f"dual tree compressor projection received {total} rows, exceeding prepared max_rows={dual_max_rows}"
                    )
                values = torch.empty((total, n_a), dtype=torch.float32, device=device)
                gates = torch.empty((total, n_b), dtype=torch.float32, device=device)
                dual_scratch = torch.empty((dual_scratch_numel,), dtype=torch.float32, device=device)
                _start_tree_stage_r2_dual(
                    source,
                    pool_pv,
                    pool_pg,
                    req_c,
                    srow_c,
                    phys_slots,
                    pe_c,
                    pup_c,
                    cp_c,
                    comp_angles,
                    comp.tree_pair_qsl,
                    comp.tree_pair_state_ids,
                    comp.tree_pair_live,
                    w_values,
                    w_gates,
                    comp.weight,
                    self.index_key.weight,
                    self.index_norm_weight,
                    dual_scratch,
                    dual_flags,
                    ik_flags,
                    values,
                    gates,
                    pair_values,
                    pair_gates,
                    pair_slots,
                    pair_starts,
                    dummy_pv,
                    dummy_pg,
                    dummy_pp,
                    out_pairs,
                    emitted_pairs,
                    emitted_slots_pairs,
                    latent,
                    keys_raw,
                    keys,
                    indexer.cache,
                    self.writer.cache,
                    dual_max_rows,
                    dual_split_k,
                    comp.tree_stage_plan.handle,
                    self.index_key.plan.handle,
                    indexer.plan.handle,
                    self.writer.plan.handle,
                    float(self.eps),
                    write_index_cache,
                    skip_commit,
                    stream_handle,
                )
                live_bufs = [
                    values, gates, dual_scratch, pair_values, pair_gates, pair_slots, pair_starts,
                    dummy_pv, dummy_pg, dummy_pp, out_pairs, emitted_pairs, emitted_slots_pairs,
                    latent, keys_raw, keys,
                ]
                for flag_buf in (dual_flags, ik_flags):
                    if flag_buf is not None and all(flag_buf is not b for b in live_bufs):
                        live_bufs.append(flag_buf)
            else:
                gates = comp.project_gates.allocate(device)
                values = comp.project_values.allocate(device)
                gate_flags = getattr(comp.project_gates, "persistent_flags", None)
                _start_tree_stage_r2(
                    source,
                    pool_pv,
                    pool_pg,
                    req_c,
                    srow_c,
                    phys_slots,
                    pe_c,
                    pup_c,
                    cp_c,
                    comp_angles,
                    comp.tree_pair_qsl,
                    comp.tree_pair_state_ids,
                    comp.tree_pair_live,
                    comp.project_gates.weight,
                    comp.project_values.weight,
                    comp.weight,
                    self.index_key.weight,
                    self.index_norm_weight,
                    gate_flags,
                    val_flags,
                    ik_flags,
                    values,
                    gates,
                    pair_values,
                    pair_gates,
                    pair_slots,
                    pair_starts,
                    dummy_pv,
                    dummy_pg,
                    dummy_pp,
                    out_pairs,
                    emitted_pairs,
                    emitted_slots_pairs,
                    latent,
                    keys_raw,
                    keys,
                    indexer.cache,
                    self.writer.cache,
                    comp.project_gates.plan.handle,
                    comp.project_values.plan.handle,
                    comp.tree_stage_plan.handle,
                    self.index_key.plan.handle,
                    indexer.plan.handle,
                    self.writer.plan.handle,
                    float(self.eps),
                    write_index_cache,
                    skip_commit,
                    stream_handle,
                )
                live_bufs = [
                    values, gates, pair_values, pair_gates, pair_slots, pair_starts,
                    dummy_pv, dummy_pg, dummy_pp, out_pairs, emitted_pairs, emitted_slots_pairs,
                    latent, keys_raw, keys,
                ]
                for flag_buf in (gate_flags, val_flags, ik_flags):
                    if flag_buf is not None and all(flag_buf is not b for b in live_bufs):
                        live_bufs.append(flag_buf)
            stage_slots = phys_slots
            read_bufs = [phys_slots, req_c, srow_c, pe_c, pup_c, cp_c, comp_angles]
        else:
            values = comp.project_values.allocate(device)
            gates = None
            latent = torch.empty((total, 512), dtype=torch.bfloat16, device=device)
            emitted = torch.empty((total,), dtype=torch.bool, device=device)
            emitted_slots = torch.empty((total,), dtype=torch.int64, device=device)
            qsl_c = m.query_start_loc.contiguous()
            starts_c = m.starts.contiguous()
            live_c = m.live_counts.contiguous()
            _start_tree_stage_r1(
                source,
                qsl_c,
                starts_c,
                comp.state_ids,
                phys_slots,
                live_c,
                comp_angles,
                comp.project_values.weight,
                comp.weight,
                self.index_key.weight,
                self.index_norm_weight,
                val_flags,
                ik_flags,
                values,
                latent,
                emitted,
                emitted_slots,
                keys_raw,
                keys,
                indexer.cache,
                self.writer.cache,
                comp.project_values.plan.handle,
                comp.plan.handle,
                self.index_key.plan.handle,
                indexer.plan.handle,
                self.writer.plan.handle,
                float(self.eps),
                write_index_cache,
                stream_handle,
            )
            stage_slots = emitted_slots
            live_bufs = [values, latent, emitted, emitted_slots, keys_raw, keys]
            for flag_buf in (val_flags, ik_flags):
                if flag_buf is not None and all(flag_buf is not b for b in live_bufs):
                    live_bufs.append(flag_buf)
            read_bufs = [phys_slots, qsl_c, starts_c, live_c, comp_angles]
        order_barrier(source, [values])
        for anchor in anchors:
            order_barrier(anchor, [values])
        return (
            source, values, gates, stage_slots, live_bufs, read_bufs,
            indexer.cache, self.writer.cache, stream_handle,
            write_index_cache, keys, indexer.plan.handle,
        )

    def finish_stage_tree(self, pending, dependency: torch.Tensor) -> _TreeStageRecord:
        """Join auxiliary tree global-KV staging back to the main stream before ancestor merge."""
        (
            source, values, gates, stage_slots, live_bufs, read_bufs,
            index_cache, latent_cache, stream_handle,
            write_index_cache, keys, indexer_plan_handle,
        ) = pending
        _join_tree_stage(source, dependency, live_bufs, read_bufs, index_cache, latent_cache, stream_handle)
        if not write_index_cache:
            _index_cache_write(keys, index_cache, stage_slots, indexer_plan_handle)
        return _TreeStageRecord(values=values, gates=gates, stage_physical_slots=stage_slots)

    def commit_tree_path(self, counts, records, indexer, metadata, accepted_path):
        """Commit accepted tree-path records directly from staged pages and update ratio=2 carry."""
        m = metadata
        if not isinstance(records, _TreeStageRecord):
            raise TypeError("commit_tree_path requires a staged record produced by stage_tree")
        values = records.values
        gates = records.gates
        stage_slots = records.stage_physical_slots
        latent_cache = self.writer.cache
        has_indexer = indexer is not None
        index_cache = indexer.cache if has_indexer else latent_cache
        comp = self.compressor
        rows = int(m.starts.numel())
        max_path = int(accepted_path.shape[1])

        if latent_cache.is_cuda:
            if latent_cache.stride(-1) != 1 or latent_cache.stride(0) % 4 != 0:
                raise ValueError("latent_page cache must be 4-byte aligned along page stride")
            if has_indexer and (index_cache.stride(-1) != 1 or index_cache.stride(0) % 4 != 0):
                raise ValueError("index_page cache must be 4-byte aligned along page stride")
            if has_indexer and int(index_cache.shape[0]) != int(latent_cache.shape[0]):
                raise ValueError(
                    f"index_page cache pages ({int(index_cache.shape[0])}) must match "
                    f"latent_page cache pages ({int(latent_cache.shape[0])})"
                )
            lat_i32 = latent_cache.view(torch.int32)
            idx_i32 = (
                index_cache.view(torch.int32)
                if has_indexer
                else torch.empty((1,), dtype=torch.int32, device=latent_cache.device)
            )
            path_c = accepted_path.contiguous()
            pt = m.page_table.contiguous()
            has_pending = self.ratio == 2 and gates is not None
            if has_pending:
                dpv, dpg, dpp = comp._resolve_pending_views()
                g_tensor = gates
                pending_width = int(values.shape[1])
                pending_block = min(512, max(16, triton.next_power_of_2(pending_width)))
            else:
                g_tensor = torch.empty((1,), dtype=values.dtype, device=latent_cache.device)
                dpv = torch.empty((1,), dtype=values.dtype, device=latent_cache.device)
                dpg = torch.empty((1,), dtype=values.dtype, device=latent_cache.device)
                dpp = torch.empty((1,), dtype=torch.int64, device=latent_cache.device)
                pending_width = 512
                pending_block = 512
            max_tok = min(int(stage_slots.numel()), int(values.shape[0])) - 1
            torch.library.wrap_triton(_commit_tree_global_kv_kernel)[(rows,)](
                lat_i32,
                idx_i32,
                stage_slots.contiguous(),
                m.query_start_loc.contiguous(),
                m.starts.contiguous(),
                m.state_rows.contiguous(),
                counts.contiguous(),
                path_c,
                pt,
                values,
                g_tensor,
                dpv,
                dpg,
                dpp,
                int(latent_cache.shape[0]),
                LAT_STRIDE_I32=lat_i32.stride(0),
                IDX_STRIDE_I32=idx_i32.stride(0),
                PATH_STRIDE=path_c.stride(0),
                PT_STRIDE=pt.stride(0),
                VAL_STRIDE=values.stride(0),
                GATE_STRIDE=g_tensor.stride(0),
                DPV_STRIDE=dpv.stride(0),
                DPG_STRIDE=dpg.stride(0),
                DPP_STRIDE=dpp.stride(0),
                MAX_PATH=max_path,
                MAX_BLOCKS=int(pt.shape[1]),
                MAX_TOK=max_tok,
                RATIO=int(self.ratio),
                HAS_INDEXER=has_indexer,
                HAS_PENDING=has_pending,
                PENDING_WIDTH=pending_width,
                PENDING_BLOCK=pending_block,
                num_warps=4,
            )
            return

        rec_per_page = PAGE_TOKENS // int(self.ratio)
        max_blocks = int(m.page_table.shape[1])
        counts_l = counts.detach().cpu().tolist()
        srows_l = m.state_rows.detach().cpu().tolist()
        qsl_l = m.query_start_loc.detach().cpu().tolist()
        starts_l = m.starts.detach().cpu().tolist()
        path_l = accepted_path.detach().cpu().tolist()
        pt_l = m.page_table.detach().cpu().tolist()
        sslots_l = stage_slots.detach().cpu().tolist()
        for req in range(rows):
            cnt = int(counts_l[req])
            srow = int(srows_l[req])
            if cnt <= 0 or srow <= 0:
                continue
            q_beg = int(qsl_l[req])
            start = int(starts_l[req])
            for step in range(cnt):
                pos = start + step
                if self.ratio == 2 and (pos & 1) == 0:
                    continue
                src_tok = q_beg + int(path_l[req][step])
                src_slot = int(sslots_l[src_tok])
                dst_page = int(pt_l[req][min(pos // PAGE_TOKENS, max_blocks - 1)])
                dst_slot = dst_page * rec_per_page + (pos % PAGE_TOKENS) // int(self.ratio) if dst_page >= 0 else -1
                if src_slot >= 0 and dst_slot >= 0 and src_slot != dst_slot:
                    sp, so = divmod(src_slot, rec_per_page)
                    dp, do = divmod(dst_slot, rec_per_page)
                    latent_cache[dp, do * 288 : (do + 1) * 288].copy_(latent_cache[sp, so * 288 : (so + 1) * 288])
                    if has_indexer:
                        index_cache[dp, do * 64 : (do + 1) * 64].copy_(index_cache[sp, so * 64 : (so + 1) * 64])
                        s_base = rec_per_page * 64
                        index_cache[dp, s_base + do * 4 : s_base + (do + 1) * 4].copy_(
                            index_cache[sp, s_base + so * 4 : s_base + (so + 1) * 4]
                        )
        comp.commit_tree_pending(counts, values, gates, m, accepted_path)

    def run_half(self, values_half, gates_half, indexer, metadata, geometry, *,
                 half_idx, pending=None, angles=None):
        h = values_half.shape[0]
        sl = slice(0, h) if half_idx == 0 else slice(h, 2 * h)
        latent, slots = self.compressor.compress_half(
            values_half, gates_half, metadata, geometry.slots[sl],
            half_idx=half_idx, pending=pending,
        )
        keys_raw = self.index_key(latent)
        half_angles = None if angles is None else angles[sl]
        latent_cached = False
        if half_angles is not None and self.angles.split:
            if self.fuse_index_k_quant and _can_fuse_index_k_quant(indexer, keys_raw, slots):
                l_page_size = PAGE_TOKENS // self.ratio
                if (
                    self.fuse_index_latent_cache
                    and _can_fuse_index_latent_cache(self.writer, latent, slots, l_page_size)
                ):
                    _index_norm_rotate_quant_and_cache(
                        keys_raw, self.index_norm_weight, latent, half_angles,
                        indexer.cache, self.writer.cache, slots, self.eps, l_page_size,
                    )
                    latent_cached = True
                else:
                    _index_norm_rotate_and_quantize(
                        keys_raw, self.index_norm_weight, latent, half_angles,
                        indexer.cache, slots, self.eps,
                    )
            else:
                keys = _index_norm_and_rotate(keys_raw, self.index_norm_weight, latent, half_angles, self.eps)
                indexer.write_keys(keys, slots)
        elif half_angles is not None:
            keys = self.index_norm(keys_raw)
            self.angles.apply(keys, half_angles)
            indexer.write_keys(keys, slots)
            self.angles.apply(latent, half_angles)
        else:
            keys = torch.empty_like(keys_raw) if self.index_norm is None else self.index_norm(keys_raw)
            if self.index_norm is None:
                normalize(keys_raw, self.index_norm_weight, keys, self.eps)
            self.rotary.apply(keys, geometry.position[sl], compressed=True)
            indexer.write_keys(keys, slots)
            self.rotary.apply(latent, geometry.position[sl], compressed=True)
        if not latent_cached:
            self.writer(latent, slots)
        return latent

    def __call__(self, source, indexer, metadata, geometry, *, gates=None, angles=None):
        latent, slots, records = self.compressor(source, metadata, geometry.slots, gates=gates)
        keys_raw = self.index_key(latent)
        latent_cached = False
        if angles is not None and self.angles.split:
            if self.fuse_index_k_quant and _can_fuse_index_k_quant(indexer, keys_raw, slots):
                l_page_size = PAGE_TOKENS // self.ratio
                if (
                    self.fuse_index_latent_cache
                    and _can_fuse_index_latent_cache(self.writer, latent, slots, l_page_size)
                ):
                    _index_norm_rotate_quant_and_cache(
                        keys_raw, self.index_norm_weight, latent, angles,
                        indexer.cache, self.writer.cache, slots, self.eps, l_page_size,
                    )
                    latent_cached = True
                else:
                    _index_norm_rotate_and_quantize(
                        keys_raw, self.index_norm_weight, latent, angles,
                        indexer.cache, slots, self.eps,
                    )
            else:
                keys = _index_norm_and_rotate(keys_raw, self.index_norm_weight, latent, angles, self.eps)
                indexer.write_keys(keys, slots)
        elif angles is not None:
            keys = self.index_norm(keys_raw)
            self.angles.apply(keys, angles)
            indexer.write_keys(keys, slots)
            self.angles.apply(latent, angles)
        else:
            keys = torch.empty_like(keys_raw) if self.index_norm is None else self.index_norm(keys_raw)
            if self.index_norm is None:
                normalize(keys_raw, self.index_norm_weight, keys, self.eps)
            self.rotary.apply(keys, geometry.position, compressed=True)
            indexer.write_keys(keys, slots)
            self.rotary.apply(latent, geometry.position, compressed=True)
        if not latent_cached:
            self.writer(latent, slots)
        return records


class IndexSideChain:
    """Run indexer query chain (and ratio-2 gates / L24+ selectors) on dedicated side stream ``ds41-index``."""

    PURPOSE = "ds41-index"

    def __init__(
        self,
        attention,
        device,
        *,
        run_selector_on_side: bool = True,
        capture_scores: bool = False,
    ):
        from hyperflare_recipes.components.side_streams import register

        self.attention = attention
        self.capture_scores = bool(capture_scores)
        self.emit_scores = bool(
            (getattr(attention, "dcp_enabled", False) and not getattr(attention, "dcp_prefill_recon", False))
            or self.capture_scores
        )
        compressor = None if attention.global_kv is None else attention.global_kv.compressor
        self.compressor = (
            compressor
            if compressor is not None
            and compressor.ratio == 2
            and getattr(compressor, "project_gates", None) is not None
            else None
        )
        self.gates_task = None if self.compressor is None else register(self._run_gates, self.PURPOSE, device)
        self.query_task = register(self._run_query, self.PURPOSE, device)
        self.runs_selector = bool(
            run_selector_on_side
            and attention.selectors
            and attention.layer > attention.candidate_source
            and attention.global_kv is None
            and attention.concurrent_query is None
            and not getattr(attention, "row_shard_attention", False)
            and not getattr(attention, "dcp_prefill_recon", False)
            and getattr(attention, "shard_rows", None) is None
        )
        self.selector_query_task = (
            register(self._run_query_with_selector, self.PURPOSE, device) if self.runs_selector else None
        )

    def _run_gates(self, inputs, outputs):
        source, = inputs
        gates, = outputs
        self.compressor.project_gates.run_into(source, gates)

    def _run_query_core(
        self, query_low, source, angles, shared_bases,
        index_query, workspace, index_weights, q_mxfp4_all, q_scales_all, bases,
    ):
        attention = self.attention
        single_quant = q_mxfp4_all is not None and q_scales_all is not None
        iq_rows = query_low.shape[0]
        fuse_rope_quant = False
        if attention.index_query_fused_rope or (
            attention.index_query_dense_rope and attention.index_query.encoded_layout is None
        ):
            from b12x.gemm.blockscaled import weight_parts as _weight_parts
            from hyperflare_recipes.components.projection_overlap import _run_mxfp8_with_rope

            vals, sc, gain, fp4 = _weight_parts(attention.index_query.weight)
            if sc.dtype == torch.float8_e8m0fnu:
                sc = sc.view(torch.uint8)
            kind = ("none", "multiplier", "reciprocal").index(
                attention.index_query.weight.global_scale_kind if fp4 else "none"
            )
            _run_mxfp8_with_rope(
                query_low, vals, sc, gain, attention.index_query.activation_scale, kind,
                index_query, workspace, attention.index_query.plan.handle, angles,
                128, 64, torch.cuda.current_stream(source.device),
                flags=getattr(attention.index_query, "persistent_flags", None),
            )
        else:
            iq_bases = tuple(shared_bases) if shared_bases else (tuple(bases) if bases else None)
            ran_dense_rope = False
            if attention.index_query_dense_rope and iq_bases is not None:
                if not shared_bases and attention.index_query.quantizer_plan is not None:
                    mxfp8.quantize_dense_rows(query_low, *iq_bases, plan=attention.index_query.quantizer_plan)
                ran_dense_rope = run_encoded_dense_rope(
                    iq_bases[0], iq_bases[2], attention.index_query.parts[0], attention.index_query.parts[1],
                    index_query, attention.index_query.plan.handle, angles, 128, 64,
                    rope_split=True, stream=torch.cuda.current_stream(source.device),
                )
            fuse_rope_quant = bool(
                single_quant
                and not ran_dense_rope
                and attention.index_angles is not None
                and attention.index_angles.split
            )
            if not ran_dense_rope:
                attention.index_query.run_into(query_low, index_query, workspace, encoded_bases=iq_bases)
                if not fuse_rope_quant:
                    attention.index_angles.apply(index_query.view(iq_rows, 32, 128), angles)
        attention.index_weight.run_into(source, index_weights)
        if single_quant:
            iq_view = index_query.view(iq_rows, 32, 128)
            if fuse_rope_quant:
                quantize_q_mxfp4_with_rope(
                    iq_view, angles, q_mxfp4_all, q_scales_all,
                    plan=attention.selectors[0].plan,
                )
            else:
                from b12x.attention import dsa_indexer as dsa

                dsa.quantize_q_mxfp4(
                    attention.selectors[0].plan, iq_view,
                    q_mxfp4=q_mxfp4_all, q_scales=q_scales_all,
                )
        return iq_rows

    def _run_query(self, inputs, outputs):
        attention = self.attention
        query_low, source, angles, *shared_bases = inputs
        index_query, workspace, index_weights = outputs[:3]
        single_quant = bool(attention.selectors)
        if single_quant:
            q_mxfp4_all, q_scales_all = outputs[3], outputs[4]
            bases = outputs[5:]
        else:
            q_mxfp4_all = q_scales_all = None
            bases = outputs[3:]
        self._run_query_core(
            query_low, source, angles, shared_bases,
            index_query, workspace, index_weights, q_mxfp4_all, q_scales_all, bases,
        )

    def _run_query_with_selector(self, inputs, outputs):
        from b12x.attention import dsa_indexer as dsa
        from b12x.preparation.types import plan_from_handle
        from hyperflare_recipes.components.mxfp4_indexer import _bind_mxfp4_plan

        attention = self.attention
        (
            query_low, source, angles, pages, lengths, active_width,
            candidates, candidate_counts, req_pages, query_start_loc, *shared_bases
        ) = inputs
        n_sel = len(attention.selectors)
        if self.emit_scores:
            index_query, workspace, index_weights, q_mxfp4_all, q_scales_all, selected, output_scores = outputs[:7]
            selector_scratches = outputs[7 : 7 + n_sel]
            bases = outputs[7 + n_sel :]
        else:
            index_query, workspace, index_weights, q_mxfp4_all, q_scales_all, selected = outputs[:6]
            output_scores = None
            selector_scratches = outputs[6 : 6 + n_sel]
            bases = outputs[6 + n_sel :]
        iq_rows = self._run_query_core(
            query_low, source, angles, shared_bases,
            index_query, workspace, index_weights, q_mxfp4_all, q_scales_all, bases,
        )
        step = getattr(attention, "indexer_query_rows", None)
        if step is None:
            step = indexer_query_rows_for_layer(attention.layer, attention.candidate_source)
        use_request_pt = getattr(attention, "use_request_page_table", False)
        for ordinal, selector in enumerate(attention.selectors):
            first = ordinal * step
            last = min(iq_rows, first + step)
            use_req = use_request_pt and getattr(selector, "uses_multiquery", False)
            sel_pages = req_pages if use_req else pages[first:last]
            binding = _bind_mxfp4_plan(
                plan_from_handle(selector.plan.handle),
                scratch=selector_scratches[ordinal],
                q_mxfp4=q_mxfp4_all[first:last],
                q_scales=q_scales_all[first:last],
                query_weights=index_weights[first:last],
                index_k_cache=selector.cache,
                page_table=sel_pages,
                cache_lengths=lengths[first:last],
                active_width=active_width,
                output_indices=selected[first:last],
                output_scores=None if output_scores is None else output_scores[first:last],
                candidate_indices=candidates[first:last],
                candidate_lengths=candidate_counts[first:last],
                candidate_output=None,
                candidate_output_lengths=None,
                request_ids=None,
                query_start_loc=query_start_loc if use_req else None,
                persistent_merge_state=getattr(selector, "merge_state", None),
            )
            dsa.run(binding)

    def start(self, source, query_low, angles, *, encoded_bases=None, selector_inputs=None):
        device = source.device
        gates = None
        if self.gates_task is not None:
            gates = self.compressor.project_gates.allocate(device)
            self.gates_task.launch(query_low, [source], [gates])
        index_query, workspace, bases = self.attention.index_query.allocate(device)
        index_weights = self.attention.index_weight.allocate(device)
        quant_outputs = []
        if self.attention.selectors:
            iq_rows = index_query.shape[0]
            quant_outputs.append(torch.empty((iq_rows, 32, 64), dtype=torch.uint8, device=device))
            quant_outputs.append(torch.empty((iq_rows, 32, 4), dtype=torch.uint8, device=device))
        shared = tuple(encoded_bases) if (encoded_bases is not None and self.attention.index_query_uses_norm_quant) else ()
        if self.selector_query_task is not None and selector_inputs is not None:
            pages, lengths, active_width, candidates, candidate_counts, req_pages, query_start_loc = selector_inputs
            selected = torch.empty((index_query.shape[0], 512), dtype=torch.int32, device=device)
            score_outputs = (
                [torch.empty((index_query.shape[0], 512), dtype=torch.float32, device=device)]
                if self.emit_scores
                else []
            )
            selector_scratches = [
                torch.empty(shape, dtype=dtype, device=device)
                for sel in self.attention.selectors
                for shape, dtype in sel.scratch_layout
            ]
            inputs = [
                query_low, source, angles, pages, lengths, active_width,
                candidates, candidate_counts,
                pages if req_pages is None else req_pages,
                lengths if query_start_loc is None else query_start_loc,
                *shared,
            ]
            outputs = [
                index_query, workspace, index_weights, *quant_outputs,
                selected, *score_outputs, *selector_scratches, *(bases or ()),
            ]
            self.selector_query_task.launch(query_low, inputs, outputs)
            return source, gates, inputs, outputs
        inputs = [query_low, source, angles, *shared]
        outputs = [index_query, workspace, index_weights, *quant_outputs, *(bases or ())]
        self.query_task.launch(query_low, inputs, outputs)
        return source, gates, inputs, outputs

    def gates(self, pending):
        source, gates, _, _ = pending
        if gates is None:
            return None

        def join(values):
            self.gates_task.join(values, [source], [gates])
            return gates

        return join

    def finish_selected(self, pending, dependency):
        _, _, inputs, outputs = pending
        self.selector_query_task.join(dependency, inputs, outputs)
        if self.emit_scores:
            return outputs[5], outputs[6]
        return outputs[5]

    def finish(self, pending, dependency):
        _, _, inputs, outputs = pending
        self.query_task.join(dependency, inputs, outputs)
        index_query, _, index_weights = outputs[:3]
        iq_rows = index_query.shape[0]
        if self.attention.selectors:
            q_mxfp4_all, q_scales_all = outputs[3], outputs[4]
            step = getattr(self.attention, "indexer_query_rows", None)
            if step is None:
                step = indexer_query_rows_for_layer(self.attention.layer, self.attention.candidate_source)
            quantized = tuple(
                (
                    q_mxfp4_all[i * step : min(iq_rows, (i + 1) * step)],
                    q_scales_all[i * step : min(iq_rows, (i + 1) * step)],
                )
                for i in range(len(self.attention.selectors))
            )
        else:
            quantized = ()
        return index_query.view(iq_rows, 32, 128), index_weights, quantized


@triton.jit
def _commit_window(Staged, Window, State, Starts, Lengths, STRIDE: tl.constexpr,
                   STAGED_STRIDE: tl.constexpr, BLOCK: tl.constexpr):
    item = tl.program_id(0)
    request = tl.program_id(1)
    length, start, row = tl.load(Lengths + request), tl.load(Starts + request), tl.load(State + request)
    token = tl.maximum(0, length - 128) + item
    offset = tl.arange(0, BLOCK)
    valid = (token < length) & (row > 0) & (offset < 528)
    value = tl.load(
        Staged + request.to(tl.int64) * STAGED_STRIDE + (128 + token) * 528 + offset,
        valid,
        other=0,
    )
    tl.store(Window + row.to(tl.int64) * STRIDE + ((start + token) % 128) * 528 + offset, value, valid)


@triton.jit
def _commit_window_path(
    Staged,
    Window,
    State,
    Starts,
    Lengths,
    AcceptedPath,
    STRIDE: tl.constexpr,
    STAGED_STRIDE: tl.constexpr,
    PATH_STRIDE: tl.constexpr,
    PATH_WIDTH: tl.constexpr,
    TOKEN_CAPACITY: tl.constexpr,
    NUM_ROWS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Commit accepted non-contiguous tree staging slots into one layer's SWA ring."""
    item = tl.program_id(0)
    request = tl.program_id(1).to(tl.int64)
    length = tl.load(Lengths + request).to(tl.int64)
    start = tl.load(Starts + request).to(tl.int64)
    row = tl.load(State + request).to(tl.int64)
    step = tl.maximum(0, length - 128) + item
    valid_step = (step < length) & (step < PATH_WIDTH) & (row > 0) & (row < NUM_ROWS)
    safe_step = tl.where(valid_step, step, 0)
    src_local = tl.load(
        AcceptedPath + request * PATH_STRIDE + safe_step,
        mask=valid_step,
        other=-1,
    ).to(tl.int64)
    src_in_bounds = (src_local >= 0) & (src_local < TOKEN_CAPACITY)
    safe_src = tl.where(src_in_bounds, src_local, 0)
    offset = tl.arange(0, BLOCK)
    valid = valid_step & src_in_bounds & (offset < 528)
    value = tl.load(
        Staged + request * STAGED_STRIDE + (128 + safe_src) * 528 + offset,
        valid,
        other=0,
    )
    tl.store(
        Window + row * STRIDE + ((start + step) % 128) * 528 + offset,
        value,
        valid,
    )


_ATTN_AUX_INDEX_OWNERS: weakref.WeakValueDictionary[int, "_ConcurrentAttentionAuxIndexed"] = (
    weakref.WeakValueDictionary()
)
_ATTN_AUX_INDEX_HANDLES = itertools.count(1)
_ATTN_AUX_INDEX_EVENTS: dict[int, object] = {}


@torch.library.custom_op(
    "flare::start_attention_aux_indexed_fast",
    mutates_args=("q_out", "iq_out", "iw_out", "packed_list", "scales_list", "iw_flags", "workspace"),
)
def _start_attn_aux_indexed_fast(
    query_low: torch.Tensor, source: torch.Tensor,
    layer_angles: torch.Tensor | None, index_angles: torch.Tensor,
    q_w: torch.Tensor, q_s: torch.Tensor, q_gain: torch.Tensor | None,
    q_act_scale: torch.Tensor | None, q_scale_kind: int, q_plan: int,
    q_values_base: torch.Tensor | None, q_mma_base: torch.Tensor | None,
    iq_w: torch.Tensor, iq_s: torch.Tensor, iq_gain: torch.Tensor | None,
    iq_act_scale: torch.Tensor | None, iq_scale_kind: int, iq_plan: int,
    iw_w: torch.Tensor, iw_flags: torch.Tensor | None, iw_plan: int, iw_dense: bool, iw_alpha: float,
    q_out: torch.Tensor, iq_out: torch.Tensor, iw_out: torch.Tensor,
    packed_list: list[torch.Tensor], scales_list: list[torch.Tensor],
    selector_handles: list[int], selector_starts: list[int], selector_ends: list[int],
    workspace: torch.Tensor, q_head_dim: int, iq_head_dim: int, rope_dim: int,
    iw_scale: float, stream: int, handle: int,
) -> None:
    from b12x.attention import dsa_indexer as dsa
    from b12x.preparation.types import plan_from_handle, require_prepared
    from hyperflare_recipes.components.sm103_projection import bf16_out

    _ATTN_AUX_INDEX_EVENTS.pop(handle, None)
    auxiliary = torch.cuda.ExternalStream(stream, device=query_low.device)
    auxiliary.wait_stream(torch.cuda.current_stream(query_low.device))
    with torch.cuda.stream(auxiliary):
        _run_mxfp8_with_rope(
            query_low, iq_w, iq_s, iq_gain, iq_act_scale, iq_scale_kind,
            iq_out, workspace, iq_plan, index_angles, iq_head_dim, rope_dim, auxiliary,
        )
        if iw_dense:
            bf16_out(source, iw_w, iw_out, iw_plan)
            iw_out.mul_(iw_scale)
        else:
            iw_ws = workspace if workspace.numel() > 0 else None
            require_prepared(plan_from_handle(iw_plan), "gemm.bf16_gemv", source.device).run(
                source, iw_w, out=iw_out, bias=None, alpha=iw_alpha, workspace=iw_ws, flags=iw_flags,
            )
            if iw_alpha != iw_scale:
                iw_out.mul_(iw_scale / iw_alpha)
        iq_view = iq_out.view(query_low.shape[0], 32, iq_head_dim)
        for sel_handle, first, last, packed, scales in zip(
            selector_handles, selector_starts, selector_ends, packed_list, scales_list, strict=True
        ):
            dsa.quantize_q_mxfp4(
                plan_from_handle(sel_handle), iq_view[first:last], q_mxfp4=packed, q_scales=scales,
            )
        owner = _ATTN_AUX_INDEX_OWNERS.get(handle)
        event = None if owner is None else owner.index_ready_event
        if event is None and query_low.device.type == "cuda":
            with torch.cuda.device(query_low.device):
                event = torch.cuda.Event()
        if event is not None:
            event.record(auxiliary)
            _ATTN_AUX_INDEX_EVENTS[handle] = event
        try:
            if q_values_base is not None:
                _run_encoded_with_rope(
                    q_values_base, q_mma_base, q_w, q_s, q_out, workspace,
                    q_plan, layer_angles, q_head_dim, rope_dim, stream=auxiliary,
                )
            else:
                _run_mxfp8_with_rope(
                    query_low, q_w, q_s, q_gain, q_act_scale, q_scale_kind,
                    q_out, workspace, q_plan, layer_angles, q_head_dim, rope_dim, auxiliary,
                )
        except Exception:
            _ATTN_AUX_INDEX_EVENTS.pop(handle, None)
            raise


@_start_attn_aux_indexed_fast.register_fake
def _fake_start_attn_aux_indexed_fast(
    query_low, source, layer_angles, index_angles,
    q_w, q_s, q_gain, q_act_scale, q_scale_kind, q_plan, q_values_base, q_mma_base,
    iq_w, iq_s, iq_gain, iq_act_scale, iq_scale_kind, iq_plan,
    iw_w, iw_flags, iw_plan, iw_dense, iw_alpha,
    q_out, iq_out, iw_out, packed_list, scales_list,
    selector_handles, selector_starts, selector_ends, workspace,
    q_head_dim, iq_head_dim, rope_dim, iw_scale, stream, handle,
):
    pass


@torch.library.custom_op(
    "flare::join_attention_aux_indexer_fast",
    mutates_args=("iq_out", "iw_out", "packed_list", "scales_list"),
)
def _join_attn_aux_indexer_fast(
    query_low: torch.Tensor, source: torch.Tensor, index_angles: torch.Tensor,
    dep_window: torch.Tensor, dep_global: torch.Tensor,
    iq_out: torch.Tensor, iw_out: torch.Tensor,
    packed_list: list[torch.Tensor], scales_list: list[torch.Tensor],
    stream: int, handle: int,
) -> None:
    current = torch.cuda.current_stream(query_low.device)
    event = _ATTN_AUX_INDEX_EVENTS.pop(handle, None)
    if event is not None:
        current.wait_event(event)
    else:
        current.wait_stream(torch.cuda.ExternalStream(stream, device=query_low.device))


@_join_attn_aux_indexer_fast.register_fake
def _fake_join_attn_aux_indexer_fast(
    query_low, source, index_angles, dep_window, dep_global,
    iq_out, iw_out, packed_list, scales_list, stream, handle,
):
    pass


@torch.library.custom_op(
    "flare::join_attention_aux_indexed_fast",
    mutates_args=("q_out", "workspace"),
)
def _join_attn_aux_indexed_fast(
    query_low: torch.Tensor, layer_angles: torch.Tensor | None,
    dependency: torch.Tensor,
    q_values_base: torch.Tensor | None, q_row_base: torch.Tensor | None, q_mma_base: torch.Tensor | None,
    q_out: torch.Tensor, workspace: torch.Tensor, stream: int, handle: int,
) -> None:
    _ATTN_AUX_INDEX_EVENTS.pop(handle, None)
    torch.cuda.current_stream(query_low.device).wait_stream(
        torch.cuda.ExternalStream(stream, device=query_low.device)
    )


@_join_attn_aux_indexed_fast.register_fake
def _fake_join_attn_aux_indexed_fast(
    query_low, layer_angles, dependency,
    q_values_base, q_row_base, q_mma_base, q_out, workspace, stream, handle,
):
    pass


class _ConcurrentAttentionAuxIndexed(ConcurrentAttentionAux):
    """Auxiliary-stream attention overlap passing persistent flags and fused alpha to ``index_weight``."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._fast_handle = next(_ATTN_AUX_INDEX_HANDLES)
        _ATTN_AUX_INDEX_OWNERS[self._fast_handle] = self
        weakref.finalize(self, _ATTN_AUX_INDEX_EVENTS.pop, self._fast_handle, None)
        self.iw_flags: torch.Tensor | None = None
        self.iw_dense: bool = False
        self.iw_alpha: float = 1.0

    def _finalize_functional(self):
        super()._finalize_functional()
        if self.has_indexer:
            self.iw_owner._finalize_persistent_flags()
            self.iw_flags = getattr(self.iw_owner, "persistent_flags", None)
            self.iw_dense = bool(getattr(self.iw_owner, "dense", False))
            self.iw_alpha = float(getattr(self.iw_owner, "alpha", 1.0))
            if not self.iw_dense and self.iw_owner._device.type == "cuda":
                from b12x.preparation.types import require_prepared

                iw_state = require_prepared(self.iw_owner.plan, "gemm.bf16_gemv", self.iw_owner._device)
                self.workspace_nbytes = max(
                    self.workspace_nbytes, int(getattr(iw_state, "required_workspace", 0))
                )

    def start(self, query_low, source, layer_angles, *, index_angles=None, encoded_bases=None, anchors=()):
        if not self.has_indexer:
            return super().start(
                query_low, source, layer_angles,
                index_angles=index_angles, encoded_bases=encoded_bases, anchors=anchors,
            )
        device = query_low.device
        q_out = torch.empty_strided(self.q_layout[0], self.q_layout[1], dtype=self.q_layout[2], device=device)
        workspace = torch.empty(self.workspace_nbytes, dtype=torch.uint8, device=device)
        iq_out = torch.empty_strided(self.iq_layout[0], self.iq_layout[1], dtype=self.iq_layout[2], device=device)
        iw_out = torch.empty_strided(self.iw_layout[0], self.iw_layout[1], dtype=self.iw_layout[2], device=device)
        packed_list = [torch.empty_strided(pl[0], pl[1], dtype=pl[2], device=device) for pl, _ in self.quant_layouts]
        scales_list = [torch.empty_strided(sl[0], sl[1], dtype=sl[2], device=device) for _, sl in self.quant_layouts]
        q_vb = None if encoded_bases is None else encoded_bases[0]
        q_mb = None if encoded_bases is None else encoded_bases[2]
        _start_attn_aux_indexed_fast(
            query_low, source, layer_angles, index_angles,
            self.q_weights[0], self.q_weights[1], self.q_gain, self.q_act_scale,
            self.q_scale_kind, self.q_handle, q_vb, q_mb,
            self.iq_weights[0], self.iq_weights[1], self.iq_gain, self.iq_act_scale,
            self.iq_scale_kind, self.iq_handle,
            self.iw_weight, self.iw_flags, self.iw_handle, self.iw_dense, self.iw_alpha,
            q_out, iq_out, iw_out, packed_list, scales_list,
            self.selector_handles, self.selector_starts, self.selector_ends,
            workspace, self.q_head_dim, self.iq_head_dim, self.rope_dim,
            float(128 ** -.5 * 32 ** -.5), self.stream_handle, self._fast_handle,
        )
        order_barrier(query_low, [q_out])
        if source is not None:
            order_barrier(source, [q_out])
        for anchor in anchors:
            order_barrier(anchor, [q_out])
        return (
            query_low, source, layer_angles, index_angles, encoded_bases,
            q_out, iq_out, iw_out, packed_list, scales_list, workspace,
        )

    def finish_indexer(self, pending, dependency, *, global_dependency=None):
        if not self.has_indexer:
            raise RuntimeError("finish_indexer requires an overlapped indexer branch")
        (
            query_low, source, _layer_angles, index_angles, _encoded_bases,
            _q_out, iq_out, iw_out, packed_list, scales_list, _workspace,
        ) = pending
        _join_attn_aux_indexer_fast(
            query_low, source, index_angles,
            dependency, dependency if global_dependency is None else global_dependency,
            iq_out, iw_out, packed_list, scales_list, self.stream_handle, self._fast_handle,
        )
        return iq_out, iw_out, tuple(zip(packed_list, scales_list, strict=True))

    def finish(self, pending, dependency, *, global_dependency=None):
        if not self.has_indexer:
            return super().finish(pending, dependency, global_dependency=global_dependency)
        (
            query_low, _source, layer_angles, _index_angles, encoded_bases,
            q_out, _iq_out, _iw_out, _packed_list, _scales_list, workspace,
        ) = pending
        q_vb = None if encoded_bases is None else encoded_bases[0]
        q_rb = None if encoded_bases is None else encoded_bases[1]
        q_mb = None if encoded_bases is None else encoded_bases[2]
        _join_attn_aux_indexed_fast(
            query_low, layer_angles, dependency,
            q_vb, q_rb, q_mb, q_out, workspace, self.stream_handle, self._fast_handle,
        )
        return q_out


class PreparedBF16GroupedOutputProjection:
    """BF16 grouped low-rank attention output projection with inverse RoPE."""

    def __init__(self, source, weights, output, *, session, name, angles=None):
        self.groups = int(weights["groups"])
        self.angles = angles
        tokens, _, head_dim = source.shape
        group_width = source.shape[1] * head_dim // self.groups
        rank = weights["wo_a"].shape[0] // self.groups
        wo_a_g = weights["wo_a"].view(self.groups, rank, group_width).transpose(1, 2).contiguous()
        self.mid_shape = (self.groups, tokens, rank)
        mid = torch.zeros(self.mid_shape, dtype=torch.bfloat16, device=source.device)
        flat = torch.zeros((tokens, self.groups * rank), dtype=torch.bfloat16, device=source.device)
        self.wo_a = BatchedUnquantizedProjection(
            torch.zeros((self.groups, tokens, group_width), dtype=torch.bfloat16, device=source.device),
            wo_a_g, mid, major="n", session=session, name=name + ".wo_a",
        )
        self.wo_b = UnquantizedProjection(flat, weights["wo_b"], output, session=session, name=name + ".wo_b")
        self.plan = self.wo_b.plan

    def functional(self, *, session, release_weight=False):
        self.wo_a.functional(session=session, release_weight=release_weight)
        self.wo_b.functional(session=session)
        return self

    def supports_prequantized(self) -> bool:
        return False

    def supports_split_wo_ab(self, *, prequantized: bool = False) -> bool:
        del prequantized
        return False

    def __call__(self, source, *, positions=None, cos_sin_cache=None, pad_rows=None, weights=None):
        del positions, pad_rows, weights
        x = source.clone() if self.angles is not None else source
        if self.angles is not None:
            self.angles.apply(x, cos_sin_cache, inverse=True)
        tokens = x.shape[0]
        grouped = x.reshape(tokens, self.groups, -1).transpose(0, 1).contiguous()
        mid = self.wo_a(grouped).transpose(0, 1).contiguous().reshape(tokens, -1)
        return self.wo_b(mid)


def _should_use_request_page_table(
    *,
    mode: str,
    row_shard_attention: bool,
    layer: int,
    candidate_source: int,
    idx_tokens: int,
    num_requests: int,
    width_cap: int,
    page_table_stride0: int = 1,
    indexer_query_rows_limit: int | None = None,
) -> bool:
    """Return True when verify/draft indexing should pass [B, blocks] pages with request_ids."""
    max_query_rows = (
        indexer_query_rows_for_layer(layer, candidate_source)
        if indexer_query_rows_limit is None
        else int(indexer_query_rows_limit)
    )
    return (
        mode in ("verify", "draft")
        and not row_shard_attention
        and supports_mxfp4_request_ids()
        and layer <= candidate_source
        and 16 <= idx_tokens <= max_query_rows
        and 2 <= num_requests < idx_tokens
        and page_table_stride0 != 0
        and width_cap > 512
        and (layer < candidate_source or (width_cap + 7) // 8 <= 32768)
    )


def resolve_split_swa_h24(
    *,
    scratch=None,
    num_q_heads: int | None = None,
    tokens: int,
    mode: str,
    max_query_tokens: int,
    mla_compute_mode: str,
    device: torch.device,
    pipelined_mode: str | None = None,
    window_metadata=None,
    window_staging=None,
    rows: int | None = None,
) -> bool:
    """Single source of truth for split-SWA H24 eligibility across attention and draft modules."""
    if num_q_heads is None:
        attn_scratch = getattr(scratch, "attention", scratch)
        query_buf = None if attn_scratch is None else getattr(attn_scratch, "query", None)
        num_q_heads = int(query_buf.shape[1]) if query_buf is not None else 0
    if not (
        supports_split_swa_h24()
        and mode in ("verify", "draft")
        and pipelined_mode is None
        and 0 < int(max_query_tokens) < 128
        and int(num_q_heads) == 24
        and mla_compute_mode == "bf16"
        and int(tokens) > 0
        and device.type == "cuda"
        and torch.cuda.get_device_capability(device) in ((12, 0), (12, 1))
    ):
        return False
    has_legacy_meta = window_metadata is not None and not getattr(window_metadata, "compact_slots", False)
    if window_staging is not None and rows is not None:
        has_compact_staging = window_staging.shape == (rows, max_query_tokens * 528)
        has_legacy_staging = window_staging.shape == (rows, (128 + max_query_tokens) * 528)
    else:
        has_compact_staging = False
        has_legacy_staging = False
    if has_legacy_meta and not has_compact_staging:
        return False
    if window_metadata is None and has_legacy_staging:
        return False
    return True


def _supports_fused_mxfp8_wo(*, mode, mla_tokens, heads, output_weight, angles, device):
    """Return True when SM120/SM121 prefill can fuse inv-RoPE MXFP8 WO into the MLA epilogue."""
    return (
        mode == "prefill"
        and mla_tokens > 32
        and heads % 8 == 0
        and angles is not None
        and angles.split
        and isinstance(output_weight, wo_projection.Weights)
        and output_weight.group_width % 512 == 0
        and output_weight.groups * (output_weight.group_width // 512) == heads
        and device.type == "cuda"
        and torch.cuda.get_device_capability(device) in ((12, 0), (12, 1))
        and supports_fused_mxfp8_wo()
    )


def query_dep_tensor(query):
    """Return the underlying tensor dependency for a query tensor."""
    return query


def _dcp_follower_mla_kv_view(kv_gather, rows: int, *, slot: int, device):
    """Build a follower layer's compressed-MLA KV view via the same scratch_view contract as PreparedDCPKVGather."""
    if kv_gather.device.type == "cuda":
        return as_compressed_mla_kv_view(
            kv_gather.scratch_view(rows, slot=slot),
            indexed_page_size=DCP_GATHER_INDEXED_PAGE_SIZE,
        )
    return torch.empty(
        (
            rows * (DCP_TOPK // DCP_GATHER_INDEXED_PAGE_SIZE),
            DCP_GATHER_INDEXED_PAGE_SIZE * NVFP4_LATENT_RECORD_BYTES,
        ),
        dtype=torch.uint8,
        device=device,
    )


class PreparedAttention:
    q_b_fused_rope = False
    q_b_dense_rope = False
    index_query_fused_rope = False
    index_query_dense_rope = False
    mla_fused_q_rope = False
    mla_fuses_mxfp8_wo = False
    fused_mxfp8_wo = False
    split_swa_h24 = False
    use_request_page_table = False
    external_tail = False
    index_side = None
    glue_pass2 = False
    split_k_norm = False
    fuse_window_writer = False
    pinned_qproj = False
    pinned_mid_qkv = False
    dedup_map_indexed = False
    dsa_mhc_early_start = True
    swa_pre_ag_mxfp8 = True
    _indexed_num_pages = 0
    is_candidate_producer: bool | None = None
    uses_candidates: bool | None = None
    indexer_query_rows = INDEXER_QUERY_ROWS
    index_query_uses_norm_quant = False
    use_compressed_rope = False
    cr_window_gather = None
    window_gather = None
    shard_rows = None
    dcp_context = None
    dcp_enabled = False
    dcp_prefill_recon = False
    dcp_tiled_mla = False
    dcp_tiled_persist_indices = False
    dcp_tiled_follower_reuse = False
    dcp_tile_scratch_indices = None
    dcp_mla_tile_rows = 0
    dcp_gather_rows = 0
    dcp_gather_slot = 0
    dcp_latent_cache = None
    dcp_latent_recon = None
    dcp_index_recon = None
    dcp_recon_latent_pages = 0
    dcp_recon_index_pages = 0
    _dcp_identity_page_table = None
    dcp_topk_512 = None
    dcp_topk_2048 = None
    dcp_kv_gather = None
    dcp_kv_gather_tiles = ()
    dcp_consumer_kv_view = None
    dcp_iq_gather = None
    _dcp_rank_offsets = ()
    tree_verify = False
    capture_output_scores = False

    def __init__(self, layer, weights, source, scratch, metadata, pool, rotary, *, mode,
                 world, session, name, workspace, replay_start=None, window_staging=None,
                 mla_compute_mode="auto", window_metadata=None, examples=None, pipelined_mode=None,
                 qkv_encoded=None, shard_tokens=None, replicated_weights=None, dfly_target_layer=None,
                 shard_rows=None, window_target=None, runtime=None, coordinator=None,
                 rank_row_splits=None, runtime_weights=False, policy: DeepSeek41TP3Policy | None = None,
                 index_side_stream=None, index_side_prefill=None, row_shard_index_overlap=None,
                 glue_pass2=None, pin_small_qproj=None, pin_mid_qkv_norm=None, a16_qkv=None,
                 external_tail=False, staged_rebase_window=None,
                 dcp_context=None, dcp_gather_slot: int = 0,
                 tree_verify=False,
                 preserve_logical_selection: bool = False,
                 capture_output_scores: bool = False):
        self.layer, self.weights, self.scratch, self.metadata = layer, weights, scratch, metadata
        self.pool, self.rotary, self.mode = pool, rotary, mode
        self.replay_start = replay_start
        self.dfly_target_layer = dfly_target_layer
        self.runtime_weights = bool(runtime_weights)
        self.external_tail = bool(external_tail)
        self.policy = policy
        self.tree_verify = bool(tree_verify)
        self.capture_output_scores = bool(capture_output_scores)
        if self.tree_verify and mode != "verify":
            raise ValueError("tree verification attention requires mode='verify'")

        dec = None if policy is None else policy.decode
        pf = None if policy is None else policy.prefill
        if index_side_stream is None:
            index_side_stream = False if dec is None else dec.index_side_stream
        if index_side_prefill is None:
            index_side_prefill = False if pf is None else pf.index_side_prefill
        if row_shard_index_overlap is None:
            row_shard_index_overlap = True if pf is None else pf.row_shard_index_overlap
        if glue_pass2 is None:
            glue_pass2 = False if dec is None else dec.glue_pass2
        if pin_small_qproj is None:
            pin_small_qproj = False if dec is None else dec.pin_small_qproj
        if pin_mid_qkv_norm is None:
            pin_mid_qkv_norm = False if dec is None else dec.pin_mid_qkv_norm
        if a16_qkv is None:
            a16_qkv = True if dec is None else dec.a16_qkv
        self.glue_pass2 = bool(glue_pass2)
        self._want_fuse_window_writer = False if dec is None else bool(dec.fuse_window_writer)
        self.dsa_mhc_early_start = True
        self.swa_pre_ag_mxfp8 = _mla_norm_supports_swa_mxfp8()

        if dfly_target_layer is not None and mode != "draft":
            raise ValueError("dfly_target_layer is only valid in draft attention mode")
        if pipelined_mode not in (None, "full", "mla_wo"):
            raise ValueError(f"unsupported pipelined attention mode: {pipelined_mode!r}")
        if qkv_encoded is not None and (
            (mode == "prefill" and pipelined_mode != "full")
            or (mode != "prefill" and pipelined_mode is not None)
        ):
            raise ValueError("preencoded qkv_a requires full pipelined attention")
        if pipelined_mode == "full" and ("compressor" in weights or "index_q" in weights):
            raise ValueError("full pipelined attention requires a non-source, non-indexer layer")
        if pipelined_mode == "mla_wo" and "compressor" not in weights and "index_q" not in weights:
            raise ValueError("mla_wo pipelined attention requires a source or indexer layer")
        sharded = shard_rows is not None
        if sharded and pipelined_mode is not None:
            raise ValueError("row-sharded attention cannot be combined with half-chunk pipelined attention")
        if sharded and shard_tokens is not None:
            raise ValueError("row-sharded attention cannot combine DMA shard_tokens and RoCE shard_rows")
        if not sharded and (shard_tokens is None) != (replicated_weights is None):
            raise ValueError("row-sharded attention requires both shard_tokens and replicated_weights")
        self.row_shard_attention = shard_tokens is not None
        if self.row_shard_attention:
            if mode != "prefill" or pipelined_mode not in ("full", "mla_wo"):
                raise ValueError("row-sharded attention requires prefill mode with pipelined attention")
            if qkv_encoded is not None:
                raise ValueError("row-sharded attention owns shard-local qkv_a quantization and rejects preencoded qkv_a")
            if "index_q" in weights and layer >= pool.config.text["candidate_source_layer_id"]:
                raise ValueError("row-sharded attention indexer requires an encoder layer before candidate selection")
        self.pipelined_mode = pipelined_mode
        config = pool.config
        draft = mode == "draft"
        self.ratio = 0 if draft else config.text["compress_ratios"][layer]
        self.source = (
            config.source(dfly_target_layer) if dfly_target_layer is not None
            else (None if draft else config.source(layer))
        )
        self.dfly_indexed = dfly_target_layer is not None
        self.use_compressed_rope = bool(self.ratio) or self.dfly_indexed
        if dcp_context is not None and self.dfly_indexed:
            raise ValueError(
                "DeepSeek V4.1 DCP supports Target + DSpark only; DFly2 is unsupported"
            )
        self.dcp_context = dcp_context if (dcp_context is not None and not draft and self.ratio > 0) else None
        self.dcp_enabled = self.dcp_context is not None
        self.dcp_shards = None if self.dcp_context is None else self.dcp_context.shards
        self.dcp_degree = 1 if self.dcp_context is None else self.dcp_context.degree
        if isinstance(dcp_gather_slot, bool) or dcp_gather_slot not in (0, 1):
            raise ValueError(f"dcp_gather_slot must be 0 or 1, got {dcp_gather_slot!r}")
        self.dcp_gather_slot = int(dcp_gather_slot)
        self.dcp_latent_cache = (
            pool.pages[f"layer{self.source.layer}.latent_page"] if self.dcp_enabled else None
        )
        self.eps = config.text["rms_norm_eps"]
        tokens, device = source.shape[0], source.device
        total = metadata.positions.numel() if sharded else tokens
        self.shard_rows = shard_rows
        self.total = total
        if pipelined_mode is not None and (tokens < 2 or tokens % 2 != 0):
            raise ValueError("pipelined attention requires an even token capacity >= 2")
        self.half_tokens = tokens // 2
        if self.row_shard_attention:
            if self.dcp_enabled and rank_row_splits is not None and len(set(rank_row_splits)) > 1:
                raise ValueError(
                    "DeepSeek V4.1 DCP with row-sharded attention requires uniform rank_row_splits, "
                    f"got {tuple(rank_row_splits)}"
                )
            asym_ok = (
                rank_row_splits is not None
                and sum(rank_row_splits) == self.half_tokens
                and shard_tokens in rank_row_splits
            )
            if type(shard_tokens) is not int or shard_tokens <= 0 or (self.half_tokens % shard_tokens != 0 and not asym_ok):
                raise ValueError("row-sharded attention shard_tokens must be a positive divisor of half_tokens")
            if (not isinstance(replicated_weights, Mapping)
                    or any(replicated_weights.get(k) is None for k in ("q_b_full", "output_full", "sink_full"))):
                raise ValueError("row-sharded attention requires q_b_full, output_full, and sink_full weights")
            num_heads = config.text.get("num_attention_heads", 64)
            head_dim = config.text.get("head_dim", 512)
            o_groups = config.text.get("o_groups", 8)
            q_b_weight = replicated_weights["q_b_full"]
            output_weight = replicated_weights["output_full"]
            sink_weight = replicated_weights["sink_full"]
            q_b_out = getattr(q_b_weight, "out_features", None)
            out_groups = getattr(output_weight, "groups", None)
            if ((q_b_out is not None and q_b_out != num_heads * head_dim)
                    or (out_groups is not None and out_groups != o_groups)
                    or not isinstance(sink_weight, torch.Tensor)
                    or sink_weight.shape != (num_heads,)
                    or sink_weight.dtype != torch.float32
                    or sink_weight.device != device):
                raise ValueError("row-sharded attention replicated weights must span all heads and output groups")
            self.shard_tokens = shard_tokens
            prefix_tokens = shard_tokens
            mla_tokens = shard_tokens
            window_tokens = self.half_tokens
        else:
            self.shard_tokens = 0
            prefix_tokens = self.half_tokens if pipelined_mode == "full" else tokens
            mla_tokens = self.half_tokens if pipelined_mode in ("full", "mla_wo") else tokens
            window_tokens = prefix_tokens
        max_superpages = int(metadata.page_table.shape[1]) if self.dcp_enabled else 0
        self.dcp_prefill_recon = bool(
            self.dcp_enabled
            and mode == "prefill"
            and int(metadata.page_table.shape[0]) == 1
            and tokens >= DCP_RECON_MIN_TOKENS
            and getattr(self.dcp_context, "recon_runtime", None) is not None
            and (self.ratio == 2 or max_superpages <= dcp_recon_r1_max_superpages(self.dcp_degree))
        )
        if self.dcp_prefill_recon:
            self.dcp_tiled_mla = False
            self.dcp_mla_tile_rows = mla_tokens
            self.dcp_gather_rows = 0
            self.dcp_recon_latent_pages = dcp_recon_latent_pages(max_superpages, self.ratio, self.dcp_degree)
            self.dcp_recon_index_pages = dcp_recon_index_pages(max_superpages, self.dcp_degree)
            id_pt = getattr(self.dcp_context, "identity_page_table", None)
            if id_pt is not None and int(id_pt.shape[1]) >= self.dcp_recon_index_pages:
                self._dcp_identity_page_table = id_pt[:, : self.dcp_recon_index_pages]
            else:
                self._dcp_identity_page_table = persistent_copy(
                    torch.arange(self.dcp_recon_index_pages, dtype=torch.int32, device=device).view(
                        1, self.dcp_recon_index_pages
                    )
                )
                record_numeric_tensor(self._dcp_identity_page_table)
        elif self.dcp_enabled:
            if self.row_shard_attention:
                self.dcp_tiled_mla = True
                self.dcp_mla_tile_rows = dcp_tile_rows(self.shard_tokens, DCP_RSA_TILE_ROWS)
                self.dcp_gather_rows = self.dcp_mla_tile_rows * self.dcp_context.degree
                if self.dcp_gather_rows > self.dcp_context.max_gather_rows:
                    raise ValueError(
                        f"DCP row-shard gather rows ({self.dcp_gather_rows}) exceed "
                        f"PCIeDCPKVGather max_rows ({self.dcp_context.max_gather_rows})"
                    )
                tp_world_rs = self.half_tokens // self.shard_tokens if self.shard_tokens > 0 else self.dcp_context.degree
                splits = rank_row_splits if rank_row_splits is not None else (self.shard_tokens,) * tp_world_rs
                offs = []
                cur = 0
                for sp in splits:
                    offs.append(cur)
                    cur += int(sp)
                self._dcp_rank_offsets = tuple(offs)
            elif tokens > self.dcp_context.max_gather_rows or pipelined_mode in ("full", "mla_wo"):
                self.dcp_tiled_mla = True
                self.dcp_mla_tile_rows = dcp_tile_rows(
                    mla_tokens, min(DCP_PREFILL_TILE_ROWS, self.dcp_context.max_gather_rows)
                )
                self.dcp_gather_rows = self.dcp_mla_tile_rows
            else:
                self.dcp_tiled_mla = False
                self.dcp_mla_tile_rows = mla_tokens
                self.dcp_gather_rows = mla_tokens
        else:
            self.dcp_tiled_mla = False
            self.dcp_mla_tile_rows = mla_tokens
            self.dcp_gather_rows = 0
        rows = metadata.starts.numel()

        def zeros(shape, dtype):
            return torch.zeros(shape, dtype=dtype, device=device)
        query_heads = (
            num_heads
            if self.row_shard_attention
            else (0 if scratch is None or getattr(scratch, "query", None) is None else int(scratch.query.shape[1]))
        )
        self.window_page_size = 128 if mode == "decode" else 128 + metadata.max_query_tokens
        self.split_swa_h24 = (
            False
            if (self.dcp_tiled_mla or self.tree_verify)
            else resolve_split_swa_h24(
                num_q_heads=query_heads,
                tokens=tokens,
                mode=mode,
                max_query_tokens=metadata.max_query_tokens,
                mla_compute_mode=mla_compute_mode,
                device=device,
                pipelined_mode=pipelined_mode,
                window_metadata=window_metadata,
                window_staging=window_staging,
                rows=rows,
            )
        )
        self.staging_page_size = metadata.max_query_tokens if self.split_swa_h24 else self.window_page_size
        raw_window = (
            pool.window(dfly_target_layer, draft=False) if dfly_target_layer is not None
            else pool.window(layer, draft=draft)
        )
        if staged_rebase_window is None:
            staged_rebase_window = bool(
                pf is not None and pf.staged_compile
                and (not self.row_shard_attention or tokens <= pf.staged_row_shard_max_tokens)
            )
        self.window = rebase_view(raw_window) if staged_rebase_window else raw_window
        if window_staging is not None:
            if (mode != "verify" or window_staging.shape != (rows, self.staging_page_size * 528)
                    or window_staging.dtype != torch.uint8 or window_staging.device != device
                    or not window_staging.is_contiguous()):
                raise ValueError("verification window staging must match the contiguous cache geometry")
            self.window_cache = window_staging
        else:
            self.window_cache = self.window if mode == "decode" else declaration_tensor(
                examples, "attention.window_cache", (rows, self.staging_page_size * 528), torch.uint8, device,
            )
        window_width = self.window_page_size if draft else 128
        self.owns_window_metadata = window_metadata is None
        expected_wm_ctx = dcp_context if (dcp_context is not None and not draft) else None
        expected_wm_degree = 1 if expected_wm_ctx is None else expected_wm_ctx.degree
        if window_metadata is None:
            window_metadata = AttentionIndices(
                metadata, mode=mode, tokens=total,
                page_size=self.window_page_size, width=window_width, replay_start=replay_start,
                ratios=(self.ratio,) if self.ratio else (),
                compact_slots=self.split_swa_h24,
                fuse_decode_prologue=True if dec is None else dec.fuse_decode_prologue,
                dcp_degree=1 if not self.dcp_enabled else self.dcp_context.degree,
                dcp_rank=None if not self.dcp_enabled else self.dcp_context.shards.index,
            )
        elif (window_metadata.metadata is not metadata or window_metadata.mode != mode
                or window_metadata.window_page_size != self.window_page_size
                or getattr(window_metadata, "compact_slots", False) != self.split_swa_h24
                or getattr(window_metadata, "dcp_degree", 1) != expected_wm_degree
                or (
                    expected_wm_ctx is not None
                    and getattr(window_metadata, "dcp_rank", None) is not expected_wm_ctx.shards.index
                    and not (
                        isinstance(getattr(window_metadata, "dcp_rank", None), torch.Tensor)
                        and window_metadata.dcp_rank.device.type == "cpu"
                        and expected_wm_ctx.shards.index.device.type == "cpu"
                        and window_metadata.dcp_rank.numel() == 1
                        and int(window_metadata.dcp_rank.item()) == expected_wm_ctx.shards.rank
                    )
                )
                or window_metadata.window_indices.shape != (total, window_width)
                or window_metadata.replay_start is not replay_start or window_metadata.visible is not None
                or not isinstance(window_metadata, AttentionIndices)):
            raise ValueError("shared window indices must match the attention metadata and cache geometry")
        self.window_metadata = window_metadata
        self.window_slots = window_metadata.window_slots
        self._window_slot_dtype = self.window_slots.dtype
        self.window_indices = window_metadata.window_indices[:tokens] if sharded else window_metadata.window_indices
        self.window_lengths = window_metadata.window_lengths[:tokens] if sharded else window_metadata.window_lengths
        self.token_offsets = window_metadata.token_offsets[:tokens] if sharded else window_metadata.token_offsets
        self.angles = window_metadata.rotary_angles(rotary, compressed=self.use_compressed_rope, ratio=0)
        self.index_angles = (
            window_metadata.rotary_angles(rotary, compressed=True, ratio=0)
            if "index_q" in weights else None
        )
        geometry = window_metadata.compressed(self.ratio) if self.ratio else None
        if (
            self.dcp_enabled
            and not self.dcp_prefill_recon
            and not draft
            and "index_q" in weights
            and layer == pool.config.text.get("candidate_source_layer_id")
        ):
            if self.ratio != 1:
                raise ValueError(
                    f"DeepSeek V4.1 DCP candidate-producer layer {layer} requires ratio == 1, got {self.ratio}"
                )
            if getattr(window_metadata, "force_newest_rows", None) is None:
                raise ValueError(
                    f"DeepSeek V4.1 DCP candidate-producer layer {layer} requires window_metadata.force_newest_rows"
                )
        self.lengths = (
            zeros(tokens, torch.int32) if geometry is None
            else (geometry.lengths[:tokens] if sharded else geometry.lengths)
        )
        self.active_width = zeros(1, torch.int32) if geometry is None else geometry.active_width
        self.index_lengths = (
            zeros(tokens, torch.int32) if geometry is None
            else (geometry.index_lengths[:tokens] if sharded else geometry.index_lengths)
        )
        self.page_table = metadata.token_page_table[:tokens] if sharded else metadata.token_page_table
        self.projections = {}
        if self.row_shard_attention:
            query_buf = declaration_tensor(
                examples, "row_shard.attn_query", (prefix_tokens, num_heads, head_dim), torch.bfloat16, device,
            )
            attended_buf = None
        elif sharded:
            rep = replicated_weights if replicated_weights is not None else weights
            if (not isinstance(rep, Mapping)
                    or any(rep.get(k) is None for k in ("q_b_full", "output_full", "sink_full"))):
                raise ValueError("row-sharded attention requires replicated attention weights")
            q_b_weight = rep["q_b_full"]
            output_weight = rep["output_full"]
            sink_weight = rep["sink_full"]
            query_buf = scratch.query[:prefix_tokens]
            attended_buf = scratch.attended[:mla_tokens]
        else:
            q_b_weight = weights["q_b"]
            output_weight = weights["output"]
            sink_weight = weights["sink"]
            query_buf = scratch.query[:prefix_tokens]
            attended_buf = scratch.attended[:mla_tokens]
        mla_mode = "decode" if mode in ("decode", "verify", "draft") else "extend"
        has_valid_output_weight = not (
            self.external_tail
            or (hasattr(output_weight, "wo_a") and getattr(output_weight.wo_a, "scale_mma", None) is None)
        )
        local_heads = int(query_buf.shape[1])
        if self.split_swa_h24 and local_heads != 24:
            raise ValueError(f"split-SWA H24 requires 24 local query heads, got {local_heads}")
        wo_groups = int(getattr(output_weight, "groups", 0) or 0)
        wo_group_width = int(getattr(output_weight, "group_width", 0) or 0)
        wo_hpg = local_heads // wo_groups if (query_buf.ndim == 3 and wo_groups > 0) else 0
        self._want_mxfp8_wo = bool(
            not self.dcp_tiled_mla
            and has_valid_output_weight
            and not isinstance(output_weight, dict)
            and supports_prefill_mg_mxfp8_inv_rope_out()
            and supports_wo_prequantized_out()
            and mla_mode == "extend"
            and mode == "prefill"
            and mla_compute_mode == "bf16"
            and mla_tokens > 32
            and self.angles is not None
            and bool(getattr(self.angles, "split", False))
            and getattr(self.angles.values, "dtype", None) == torch.float32
            and wo_groups > 0
            and 0 < wo_hpg <= 32
            and query_buf.ndim == 3
            and local_heads == wo_groups * wo_hpg
            and wo_hpg * 512 == wo_group_width
            and int(query_buf.shape[2]) == 512
        )
        self.fused_mxfp8_wo = bool(
            not self.dcp_tiled_mla
            and not self._want_mxfp8_wo
            and has_valid_output_weight
            and _supports_fused_mxfp8_wo(
                mode=mode, mla_tokens=mla_tokens, heads=local_heads,
                output_weight=output_weight, angles=self.angles, device=device,
            )
        )
        attended_mxfp8_bases = None
        if self.fused_mxfp8_wo:
            val_shape, sr_shape, sm_shape = wo_projection.input_storage_shapes(
                mla_tokens, output_weight.groups, output_weight.group_width)
            prefix = "row_shard.attn_attended_mxfp8" if self.row_shard_attention else "attn.attended_mxfp8"
            def alloc_mxfp8(suffix, shape, dtype):
                if examples is not None:
                    return declaration_tensor(examples, prefix + suffix, shape, dtype, device)
                return torch.zeros(shape, dtype=dtype, device=device)
            attended_mxfp8_bases = (
                alloc_mxfp8(".values", val_shape, torch.float8_e4m3fn),
                alloc_mxfp8(".scale_rows", sr_shape, torch.uint8),
                alloc_mxfp8(".scale_mma", sm_shape, torch.uint8),
            )
        elif self.row_shard_attention:
            attended_buf = declaration_tensor(
                examples, "row_shard.attn_attended", (mla_tokens, num_heads, head_dim), torch.bfloat16, device,
            )
        use_b12x_mxfp8 = not sm103_projection.is_sm103(device)
        paired_mxfp8 = use_b12x_mxfp8 and all(
            isinstance(getattr(w, "weight", None), mxfp8.MXFP8Rows)
            for w in (weights["qkv_a"], q_b_weight)
        )
        use_a16_qkv = (
            paired_mxfp8 and bool(a16_qkv) and prefix_tokens <= 28
            and not getattr(session, "native_dense_activations", False)
        )
        self.pinned_qproj = bool(
            pin_small_qproj and paired_mxfp8 and not use_a16_qkv and prefix_tokens <= PIN_SMALL_ROWS
        )
        self.pinned_mid_qkv = bool(
            pin_mid_qkv_norm and paired_mxfp8 and not use_a16_qkv and not self.pinned_qproj
            and PIN_SMALL_ROWS < prefix_tokens <= PIN_MID_QKV_ROWS
        )
        pins: dict = {}
        if self.pinned_qproj:
            pins = (
                dec.pin_small_qproj_plans()
                if dec is not None
                else DeepSeek41TP3Policy().decode.pin_small_qproj_plans()
            )
        elif self.pinned_mid_qkv:
            pins = (
                dec.pin_mid_qkv_norm_plans(prefix_tokens)
                if dec is not None
                else DeepSeek41TP3Policy().decode.pin_mid_qkv_norm_plans(prefix_tokens)
            )

        idx_tokens = self.shard_tokens if self.row_shard_attention else tokens
        index_q_will_use_norm_quant = bool(
            "index_q" in weights
            and use_b12x_mxfp8
            and isinstance(getattr(weights["index_q"], "weight", None), mxfp8.MXFP8Rows)
            and idx_tokens > 28
        )
        norm_write_qbf = bool("index_q" in weights and not index_q_will_use_norm_quant)
        norm_supports_fuse = getattr(PreparedMLANormQuant, "supports_fuse_kv_rope", lambda: False)()
        if norm_supports_fuse:
            norm_quant_rope_kwargs = {
                "fuse_kv_rope": self.angles is not None,
                "split_angles": bool(self.angles is not None and self.angles.split),
            }
        elif (self.angles is not None and self.angles.split
                and getattr(PreparedMLANormQuant, "supports_kv_rope", lambda: False)()):
            norm_quant_rope_kwargs = {
                "kv_rope_dim": 64,
                "angles": self.angles.values[:prefix_tokens],
            }
        else:
            norm_quant_rope_kwargs = {}
        self.norm_quant = (
            PreparedMLANormQuant(
                scratch.projected[:prefix_tokens],
                (weights["q_norm"], weights["kv_norm"]),
                scratch.query_low[:prefix_tokens],
                scratch.window_values[:prefix_tokens],
                eps=self.eps, session=session, name=name + ".qkv_norm",
                release_dependents=True, examples=examples,
                plan_override=pins.get("norm"),
                write_qbf=norm_write_qbf, write_scale_rows=False,
                **norm_quant_rope_kwargs,
            )
            if paired_mxfp8 and not use_a16_qkv and self.eps == 1e-20 and mla_norm_mxfp8.is_supported(device)
            else None
        )
        self.norm_quant_fused_kv_rope = (
            self.norm_quant is not None and getattr(self.norm_quant, "kv_rope_dim", 0) > 0
        )
        if (self.pinned_qproj or self.pinned_mid_qkv) and self.norm_quant is None:
            pins = {}
            self.pinned_qproj = self.pinned_mid_qkv = False

        for key, w, values, out in (
            ("qkv_a", weights["qkv_a"], source[:prefix_tokens], scratch.projected[:prefix_tokens]),
            ("q_b", q_b_weight, scratch.query_low[:prefix_tokens], query_buf.view(prefix_tokens, -1)),
        ):
            if isinstance(w, torch.Tensor):
                self.projections[key] = UnquantizedProjection(values, w, out, session=session, name=f"{name}.{key}")
                continue
            packed_mxfp8 = use_b12x_mxfp8 and isinstance(getattr(w, "weight", None), mxfp8.MXFP8Rows)
            use_quantized_seam = packed_mxfp8 and not use_a16_qkv
            qkv_preencoded = key == "qkv_a" and qkv_encoded is not None
            if qkv_preencoded and not use_quantized_seam:
                raise ValueError("preencoded qkv_a requires an MXFP8 quantized attention seam")
            self.projections[key] = QuantizedProjection(
                values, w, out,
                session=session, name=f"{name}.{key}", workspace=workspace, activation_mode="auto",
                mxfp8_min_amax=(
                    1e-4 if use_quantized_seam and not qkv_preencoded
                    and (key != "q_b" or self.norm_quant is None) else None
                ),
                encoded=(
                    qkv_encoded if qkv_preencoded else
                    (self.norm_quant.encoded if key == "q_b" and use_quantized_seam and self.norm_quant is not None else None)
                ),
                rhs_prefetch_ready=use_quantized_seam,
                allow_bf16_atomic_reduction=not packed_mxfp8,
                examples=examples, example_role="attention." + key,
                plan_override=pins.get(key) if use_quantized_seam else None,
            )

        self.fused_qkv_norm_rope = self.norm_quant is None and self.angles is not None and self.angles.split
        if self.fused_qkv_norm_rope:
            self.q_norm_weight = weights["q_norm"]
            self.kv_norm_weight = weights["kv_norm"]
            record_numeric_tensor(self.q_norm_weight)
            record_numeric_tensor(self.kv_norm_weight)
            self.query_norm = self.window_norm = None
        elif self.norm_quant is not None:
            self.q_norm_weight, self.kv_norm_weight = getattr(
                self.norm_quant, "weights", (weights["q_norm"], weights["kv_norm"])
            )
            self.query_norm = self.window_norm = None
        else:
            self.q_norm_weight = self.kv_norm_weight = None
            self.query_norm = PreparedRMSNorm(
                scratch.projected[:prefix_tokens, :1280], weights["q_norm"],
                scratch.query_low[:prefix_tokens], eps=self.eps, session=session, name=name + ".q_norm",
            )
            self.window_norm = PreparedRMSNorm(
                scratch.projected[:prefix_tokens, 1280:], weights["kv_norm"],
                scratch.window_values[:prefix_tokens], eps=self.eps, session=session, name=name + ".kv_norm",
            )

        wo_micro_chunk = True if pf is None else bool(pf.wo_micro_chunk)
        if not has_valid_output_weight:
            self.output_projection = None
            for packed in (getattr(output_weight, "wo_a", None), getattr(output_weight, "wo_b", None)):
                if packed is not None and getattr(packed, "values", None) is not None:
                    record_numeric_tensor(packed.values)
        elif isinstance(output_weight, dict):
            self.output_projection = PreparedBF16GroupedOutputProjection(
                attended_buf, output_weight, scratch.output[:mla_tokens],
                session=session, name=name + ".output", angles=self.angles,
            )
            self._want_mxfp8_wo = False
        elif self.fused_mxfp8_wo:
            self.output_projection = PreparedGroupedOutputProjection(
                attended_mxfp8_bases, output_weight, scratch.output[:mla_tokens],
                session=session, name=name + ".output", workspace=workspace,
                prequantized=True,
            )
        else:
            self.output_projection = PreparedGroupedOutputProjection(
                attended_buf, output_weight, scratch.output[:mla_tokens],
                session=session, name=name + ".output", workspace=workspace,
                inv_rope=self.angles is not None,
                heads_per_group=attended_buf.shape[1] // getattr(output_weight, "groups", 1),
                nope_dim=448, rope_dim=64, positions=self.token_offsets[:mla_tokens],
                cos_sin_cache=None if self.angles is None else self.angles.values[:mla_tokens],
                prequantized_input=self._want_mxfp8_wo,
                wo_micro_chunk=wo_micro_chunk,
            )
            if self._want_mxfp8_wo and not getattr(self.output_projection, "_fused_inv_rope", False):
                self._want_mxfp8_wo = False

        if sharded:
            if window_target is None or window_target.shape != (total, 512):
                raise ValueError("row-sharded attention gathers its KV latent into a full-row buffer")
            self.window_gather = PreparedGatherShards(
                scratch.window_values[:prefix_tokens], window_target,
                runtime=runtime, session=session, coordinator=coordinator, name=name + ".window_gather",
            )
            writer_values = window_target
            writer_slots = self.window_slots
        else:
            if window_target is not None:
                raise ValueError("a full-row attention writes its own KV latent")
            self.window_gather = None
            writer_values = scratch.window_values[:window_tokens]
            writer_slots = self.window_slots[:window_tokens]
        use_snapshot_writer = mode in ("verify", "draft") and not self.split_swa_h24
        self.window_writer = PreparedCompressedCacheWriter(
            writer_values, self.window_cache, writer_slots,
            page_size=self.staging_page_size, kind="swa", session=session,
            name=f"{name}.window_write",
            history=self.window if use_snapshot_writer else None,
            history_rows=metadata.state_rows if use_snapshot_writer else None,
            snapshot_tokens=128 if use_snapshot_writer else 0,
        )
        self.global_kv = None
        self.selectors = []
        if "compressor" in weights:
            self.global_kv = PreparedGlobalKV(
                layer, weights, source, scratch, metadata, pool, rotary,
                session=session, name=name, indices=window_metadata, deferred=mode == "verify",
                examples=examples,
                proj_tokens=self.shard_tokens if self.row_shard_attention else None,
                compress_tokens=self.half_tokens if self.row_shard_attention else None,
                row_shard=sharded, runtime=runtime, coordinator=coordinator, workspace=workspace,
                tree_verify=self.tree_verify,
            )
        self.kv_pack_cols = 512 + (0 if self.global_kv is None else (2048 if self.ratio == 2 else 512))
        self.candidate_source = config.text["candidate_source_layer_id"]
        self.is_candidate_producer = bool(not draft and layer == self.candidate_source)
        self.uses_candidates = bool(not draft and layer > self.candidate_source)
        default_iq_rows = None if pf is None else pf.indexer_query_rows
        self.indexer_query_rows = indexer_query_rows_for_layer(
            layer, self.candidate_source, default_rows=default_iq_rows,
        )
        self.use_request_page_table = False
        self.index_query_uses_norm_quant = False
        if "index_q" in weights:
            candidate_source = self.candidate_source
            if layer >= candidate_source and scratch.candidates.shape[0] < idx_tokens:
                raise ValueError("hierarchical selection exceeds candidate row capacity")
            rsa_dcp = bool(self.dcp_enabled and self.row_shard_attention and not self.dcp_prefill_recon)
            dcp_local_merge = bool(self.dcp_enabled and not self.dcp_prefill_recon)
            selector_rows = self.half_tokens if rsa_dcp else idx_tokens
            index_page_size = 128 // self.ratio
            width_cap = (
                self.dcp_recon_index_pages * index_page_size
                if self.dcp_prefill_recon
                else metadata.page_table.shape[1] * index_page_size
            )
            num_requests = metadata.page_table.shape[0]
            self.use_request_page_table = (
                False
                if self.dcp_prefill_recon
                else _should_use_request_page_table(
                    mode=mode,
                    row_shard_attention=self.row_shard_attention,
                    layer=layer,
                    candidate_source=candidate_source,
                    idx_tokens=selector_rows,
                    num_requests=num_requests,
                    width_cap=width_cap,
                    page_table_stride0=metadata.page_table.stride(0),
                    indexer_query_rows_limit=self.indexer_query_rows,
                )
            )
            self.index_query_uses_norm_quant = bool(
                use_b12x_mxfp8 and self.norm_quant is not None
                and isinstance(getattr(weights["index_q"], "weight", None), mxfp8.MXFP8Rows)
                and idx_tokens > 28
            )
            iq_encoded = self.norm_quant.encoded if self.index_query_uses_norm_quant else None
            self.index_query = QuantizedProjection(
                scratch.query_low[:idx_tokens], weights["index_q"],
                scratch.index_query[:idx_tokens].view(idx_tokens, -1),
                session=session, name=f"{name}.index_query", workspace=workspace, activation_mode="auto",
                encoded=iq_encoded,
                rhs_prefetch_ready=self.index_query_uses_norm_quant,
                allow_bf16_atomic_reduction=not self.index_query_uses_norm_quant,
                examples=examples, example_role="attention.index_query",
            )
            self.index_weight = UnquantizedProjection(
                source[:idx_tokens], weights["index_weights"],
                scratch.index_weights[:idx_tokens],
                session=session, name=f"{name}.index_weight",
                alpha=128 ** -.5 * 32 ** -.5,
            )
            if rsa_dcp:
                iq_pack_in = declaration_tensor(
                    examples, "dcp.rsa_iq_pack_in", (self.shard_tokens, 1152), torch.bfloat16, device,
                )
                iq_pack_out = declaration_tensor(
                    examples, "dcp.rsa_iq_pack_out", (self.half_tokens, 1152), torch.bfloat16, device,
                )
                iq_gather_rt = (
                    self.dcp_context.iq_gather_runtime
                    if self.dcp_context.iq_gather_runtime is not None
                    else (runtime if runtime is not None else self.dcp_context.reduction_runtime)
                )
                iq_gather_coord = coordinator if coordinator is not None else self.dcp_context.coordinator
                self.dcp_iq_gather = PreparedChunkedGatherShards(
                    iq_pack_in, iq_pack_out,
                    runtime=iq_gather_rt, session=session, coordinator=iq_gather_coord,
                    name=f"{name}.dcp_iq_gather", examples=examples,
                ).functional(session=session)
            decl_request_ids = (
                metadata.requests[:selector_rows].clamp(0, num_requests - 1).to(torch.int32).contiguous()
                if self.use_request_page_table
                else None
            )
            sel_iq_buf = (
                declaration_tensor(examples, "dcp.rsa_iq_full", (selector_rows, 32, 128), torch.bfloat16, device)
                if rsa_dcp
                else scratch.index_query
            )
            sel_iw_buf = (
                declaration_tensor(examples, "dcp.rsa_iw_full", (selector_rows, 32), torch.bfloat16, device)
                if rsa_dcp
                else scratch.index_weights
            )
            sel_out_buf = (
                declaration_tensor(examples, "dcp.rsa_sel_full", (selector_rows, 512), torch.int32, device)
                if rsa_dcp
                else scratch.selected
            )
            recon_index_example = (
                declaration_tensor(
                    examples,
                    "attention.dcp_recon_index",
                    (self.dcp_recon_index_pages, index_page_size * INDEX_RECORD_BYTES),
                    torch.uint8,
                    device,
                )
                if self.dcp_prefill_recon
                else None
            )
            wm_fnr = None
            if dcp_local_merge and layer == candidate_source:
                if self.ratio != 1:
                    raise ValueError(
                        f"DeepSeek V4.1 DCP candidate-producer layer {layer} requires ratio == 1, got {self.ratio}"
                    )
                wm_fnr = getattr(window_metadata, "force_newest_rows", None)
                if wm_fnr is None:
                    raise ValueError(
                        f"DeepSeek V4.1 DCP candidate-producer layer {layer} requires window_metadata.force_newest_rows"
                    )
            for first in range(0, selector_rows, self.indexer_query_rows):
                last = min(selector_rows, first + self.indexer_query_rows)
                chunk_rows = last - first
                candidates = {}
                if layer == candidate_source:
                    candidates = dict(
                        candidates_out=scratch.candidates[first:last],
                        counts_out=scratch.candidate_counts[first:last],
                    )
                elif layer > candidate_source:
                    candidates = dict(
                        candidates=scratch.candidates[first:last],
                        counts=scratch.candidate_counts[first:last],
                    )
                dcp_sel_kwargs = {}
                if dcp_local_merge:
                    dcp_sel_kwargs["output_scores"] = declaration_tensor(
                        examples, "attention.dcp_scores", (chunk_rows, 512), torch.float32, device,
                    )
                    if layer == candidate_source:
                        dcp_sel_kwargs["emit_block_outputs"] = True
                        dcp_sel_kwargs["dynamic_force_newest"] = True
                        dcp_sel_kwargs["output_block_indices"] = declaration_tensor(
                            examples, "attention.dcp_blk_idx", (chunk_rows, 2048), torch.int32, device,
                        )
                        dcp_sel_kwargs["output_block_scores"] = declaration_tensor(
                            examples, "attention.dcp_blk_sc", (chunk_rows, 2048), torch.float32, device,
                        )
                        dcp_sel_kwargs["force_newest_rows"] = wm_fnr[first:last]
                elif self.dcp_prefill_recon:
                    dcp_sel_kwargs["select_cache"] = recon_index_example
                decl_pages = (
                    self._dcp_identity_page_table.expand(chunk_rows, -1)
                    if self.dcp_prefill_recon
                    else (metadata.page_table if self.use_request_page_table else self.page_table[first:last])
                )
                selector = PreparedMXFP4Indexer(
                    sel_iq_buf[first:last], sel_iw_buf[first:last],
                    pool.pages[f"layer{self.source.layer}.index_page"],
                    decl_pages,
                    self.lengths[first:last], self.active_width, sel_out_buf[first:last],
                    page_size=index_page_size, session=session, name=f"{name}.index{first}", workspace=workspace,
                    mode="prefill" if mode == "prefill" else "decode",
                    request_ids=None if decl_request_ids is None else decl_request_ids[first:last],
                    token_pages=self.page_table[first:last] if self.use_request_page_table else None,
                    examples=examples, example_role="attention.mxfp4_indexer",
                    **candidates,
                    **dcp_sel_kwargs,
                )
                self.selectors.append(selector)
            if dcp_local_merge:
                dcp_topk_ag = getattr(self.dcp_context, "topk_allgather", None)
                self.dcp_topk_512 = PreparedDCPTopK(
                    selector_rows,
                    512,
                    group_records=group_records_for_ratio(self.ratio),
                    shards=self.dcp_context.shards,
                    owner_runtime=self.dcp_context.topk_512,
                    reduction_runtime=self.dcp_context.reduction_runtime,
                    allgather_runtime=dcp_topk_ag,
                    session=session,
                    coordinator=self.dcp_context.coordinator,
                    name=f"{name}.dcp_topk512",
                    device=device,
                    examples=examples,
                )
                if layer == candidate_source:
                    self.dcp_topk_2048 = PreparedDCPTopK(
                        selector_rows,
                        2048,
                        group_records=DCP_GROUP_BLOCKS,
                        shards=self.dcp_context.shards,
                        owner_runtime=self.dcp_context.topk_2048,
                        reduction_runtime=self.dcp_context.reduction_runtime,
                        allgather_runtime=dcp_topk_ag,
                        session=session,
                        coordinator=self.dcp_context.coordinator,
                        name=f"{name}.dcp_topk2048",
                        device=device,
                        examples=examples,
                    )
                    self._dcp_compiled_triton = []
                    if torch.device(device).type == "cuda":
                        _fe_dev = device
                        _fe_world = self.dcp_degree

                        def _warmup_filter_expand(_d=_fe_dev, _w=_fe_world):
                            compiled = warmup_filter_expand_dcp_blocks_triton(_d, _w, has_local_len=True)
                            if compiled is not None:
                                self._dcp_compiled_triton.append(compiled)

                        register_finalizer(session, _warmup_filter_expand)

        if self.dcp_prefill_recon:
            if self.global_kv is not None:
                recon_half = self.half_tokens if self.row_shard_attention else 0
                self.dcp_latent_recon = PreparedDCPKVReconstruct(
                    max_superpages=max_superpages,
                    ratio=self.ratio,
                    record_bytes=NVFP4_LATENT_RECORD_BYTES,
                    world_size=self.dcp_degree,
                    runtime=self.dcp_context.recon_runtime,
                    session=session,
                    coordinator=self.dcp_context.coordinator,
                    name=f"{name}.dcp_latent_recon",
                    device=device,
                    half_tokens=recon_half,
                    examples=examples,
                )
                if self.selectors:
                    self.dcp_index_recon = PreparedDCPKVReconstruct(
                        max_superpages=max_superpages,
                        ratio=self.ratio,
                        record_bytes=INDEX_RECORD_BYTES,
                        world_size=self.dcp_degree,
                        runtime=self.dcp_context.recon_runtime,
                        session=session,
                        coordinator=self.dcp_context.coordinator,
                        name=f"{name}.dcp_index_recon",
                        device=device,
                        half_tokens=recon_half,
                        examples=examples,
                    )
        elif self.dcp_enabled:
            shared_tile_indices = getattr(self.dcp_context, "tile_scratch_indices", None)
            can_persist_tile_indices = bool(
                self.dcp_tiled_mla
                and not self.row_shard_attention
                and self.dcp_mla_tile_rows > 0
                and tokens <= 2 * self.dcp_mla_tile_rows
                and shared_tile_indices is not None
                and shared_tile_indices.ndim == 3
                and int(shared_tile_indices.shape[0]) >= 2
                and int(shared_tile_indices.shape[1]) >= self.dcp_mla_tile_rows
                and int(shared_tile_indices.shape[2]) == 512
            )
            self.dcp_tiled_persist_indices = bool(can_persist_tile_indices and bool(self.selectors))
            self.dcp_tiled_follower_reuse = bool(can_persist_tile_indices and not self.selectors)
            if can_persist_tile_indices:
                self.dcp_tile_scratch_indices = (
                    shared_tile_indices[0, : self.dcp_mla_tile_rows],
                    shared_tile_indices[1, : self.dcp_mla_tile_rows],
                )
            if self.dcp_tiled_mla:
                if self.dcp_tiled_follower_reuse:
                    self.dcp_kv_gather_tiles = ()
                    self.dcp_consumer_kv_views = tuple(
                        _dcp_follower_mla_kv_view(
                            self.dcp_context.kv_gather,
                            self.dcp_mla_tile_rows,
                            slot=slot,
                            device=device,
                        )
                        for slot in (0, 1)
                    )
                else:
                    self.dcp_kv_gather_tiles = (
                        PreparedDCPKVGather(
                            runtime=self.dcp_context.kv_gather,
                            rows=self.dcp_gather_rows,
                            ratio=self.ratio,
                            slot=0,
                            session=session,
                            coordinator=self.dcp_context.coordinator,
                            name=f"{name}.dcp_kv_gather.s0",
                            examples=examples,
                        ),
                        PreparedDCPKVGather(
                            runtime=self.dcp_context.kv_gather,
                            rows=self.dcp_gather_rows,
                            ratio=self.ratio,
                            slot=1,
                            session=session,
                            coordinator=self.dcp_context.coordinator,
                            name=f"{name}.dcp_kv_gather.s1",
                            examples=examples,
                        ),
                    )
            elif self.selectors:
                self.dcp_kv_gather = PreparedDCPKVGather(
                    runtime=self.dcp_context.kv_gather,
                    rows=self.dcp_gather_rows,
                    ratio=self.ratio,
                    slot=self.dcp_gather_slot,
                    session=session,
                    coordinator=self.dcp_context.coordinator,
                    name=f"{name}.dcp_kv_gather",
                    examples=examples,
                )
                self.dcp_consumer_kv_view = self.dcp_kv_gather.mla_kv_view
            else:
                self.dcp_consumer_kv_view = _dcp_follower_mla_kv_view(
                    self.dcp_context.kv_gather,
                    self.dcp_mla_tile_rows,
                    slot=self.dcp_gather_slot,
                    device=device,
                )

        self.mla_uses_request_page_table = bool(
            not self.dcp_enabled
            and self.ratio
            and not self.dfly_indexed
            and mla_mode == "extend"
            and isinstance(PreparedCompressedMLA, type)
            and _compressed_mla_supports_request_ids()
            and "request_ids" in inspect.signature(PreparedCompressedMLA.__call__).parameters
        )
        dcp_mla_rows = self.dcp_mla_tile_rows
        if self.dcp_prefill_recon:
            dcp_kv_example = declaration_tensor(
                examples,
                "attention.dcp_recon_kv",
                (self.dcp_recon_latent_pages, DCP_GATHER_INDEXED_PAGE_SIZE * NVFP4_LATENT_RECORD_BYTES),
                torch.uint8,
                device,
            )
            dcp_idx_example = declaration_tensor(
                examples,
                "attention.dcp_recon_idx",
                (dcp_mla_rows, 512),
                torch.int32,
                device,
            )
            indexed = dict(
                indexed=dcp_kv_example,
                indexed_indices=dcp_idx_example,
                indexed_lengths=self.index_lengths[:dcp_mla_rows],
                page_table=None,
                indexed_page_size=DCP_GATHER_INDEXED_PAGE_SIZE,
            )
        elif self.dcp_enabled:
            dcp_kv_example = declaration_tensor(
                examples,
                "attention.dcp_gathered_kv",
                (self.dcp_gather_rows * 8, DCP_GATHER_INDEXED_PAGE_SIZE * NVFP4_LATENT_RECORD_BYTES),
                torch.uint8,
                device,
            )
            dcp_idx_example = declaration_tensor(
                examples,
                "attention.dcp_scratch_idx",
                (dcp_mla_rows, 512),
                torch.int32,
                device,
            )
            indexed = dict(
                indexed=dcp_kv_example,
                indexed_indices=dcp_idx_example,
                indexed_lengths=self.index_lengths[:dcp_mla_rows],
                page_table=None,
                indexed_page_size=DCP_GATHER_INDEXED_PAGE_SIZE,
            )
        else:
            indexed = (
                {} if (not self.ratio and not self.dfly_indexed) else dict(
                    indexed=pool.pages[f"layer{self.source.layer}.latent_page"],
                    indexed_indices=scratch.selected[:mla_tokens],
                    indexed_lengths=self.index_lengths[:mla_tokens],
                    page_table=(
                        metadata.page_table if self.mla_uses_request_page_table else self.page_table[:mla_tokens]
                    ),
                    **(
                        {"request_ids": metadata.requests[:mla_tokens].to(torch.int32).contiguous()}
                        if self.mla_uses_request_page_table else {}
                    ),
                    indexed_page_size=128 // (1 if self.dfly_indexed else self.ratio),
                )
            )
        mg_q_angles = bool(
            not self.fused_mxfp8_wo
            and mla_mode == "extend"
            and query_buf.shape[1] == 64
            and self.angles is not None
            and supports_prefill_mg_q_angles()
        )
        mla_fused_kwargs = (
            dict(
                mxfp8_wo_bases=attended_mxfp8_bases,
                positions=self.token_offsets[:dcp_mla_rows],
                cos_sin_cache=self.angles.values[:dcp_mla_rows],
                mxfp8_heads_per_group=output_weight.group_width // 512,
            )
            if self.fused_mxfp8_wo
            else {}
        )
        self.attention = PreparedCompressedMLA(
            query_buf[:dcp_mla_rows], self.window_cache,
            self.window_indices[:dcp_mla_rows], self.window_lengths[:dcp_mla_rows], sink_weight,
            None if (self.fused_mxfp8_wo or self._want_mxfp8_wo) else attended_buf[:dcp_mla_rows],
            window_page_size=self.staging_page_size,
            # Speculative rows use explicit indices into staged caches. Their
            # prepared row bound belongs to the decode contract, including
            # multi-request verification and noncausal draft blocks.
            mode=mla_mode,
            decode_row_capacity=tokens if mode in ("decode", "verify", "draft") else None,
            session=session, name=f"{name}.attention",
            workspace=workspace, compute_mode=mla_compute_mode,
            swa_history_present=self.split_swa_h24,
            q_angles_present=mg_q_angles,
            mxfp8_inv_rope_heads_per_group=(wo_hpg if self._want_mxfp8_wo else 0),
            **mla_fused_kwargs,
            **indexed,
        )
        indexed_pages_tensor = indexed.get("indexed") if indexed else None
        self._indexed_num_pages = int(indexed_pages_tensor.shape[0]) if indexed_pages_tensor is not None else 0
        self.dedup_map_indexed = bool(
            not self.dcp_enabled
            and _b12x_has_map_indexed_pages()
            and not preserve_logical_selection
            and mode == "prefill"
            and self.ratio
            and not self.dfly_indexed
            and mla_mode == "extend"
            and getattr(self.attention, "plan", None) is not None
            and indexed_pages_tensor is not None
            and getattr(device, "type", None) == "cuda"
        )
        self.concurrent_query = None
        overlap_indexer = False
        if (mode in ("decode", "verify", "draft") and not (mode == "decode" and tokens == 1)
                and isinstance(workspace, ScratchArena) and workspace.overlap
                and self.angles is not None and self.angles.split
                and _is_quantized_projection(self.projections["q_b"])
                and not (self.projections["q_b"].encoded is not None
                         and self.projections["q_b"].quantizer_plan is not None)):
            overlap_indexer = (
                not self.dcp_enabled
                and (not index_side_stream or self.tree_verify)
                and self.global_kv is not None and bool(self.selectors)
                and self.index_angles is not None and self.index_angles.split
                and self.index_query.encoded is None
            )
            parallel_plans = [self.window_writer.plan]
            if self.window_norm is not None:
                parallel_plans.append(self.window_norm.plan)
            if self.global_kv is not None:
                parallel_plans.extend(self.global_kv.plans())
            if self.selectors and not overlap_indexer:
                parallel_plans.extend((self.index_query.plan, self.index_weight.plan))
                parallel_plans.extend(selector.plan for selector in self.selectors)
            aux_cls = _ConcurrentAttentionAuxIndexed if overlap_indexer else ConcurrentAttentionAux
            self.concurrent_query = aux_cls(
                self.projections["q_b"], parallel_plans=parallel_plans, session=session,
                workspace=workspace,
                index_query=self.index_query if overlap_indexer else None,
                index_weight=self.index_weight if overlap_indexer else None,
                selectors=self.selectors if overlap_indexer else (),
                selector_rows=self.indexer_query_rows,
            )

        index_side_row_shard_ok = (
            not self.row_shard_attention
            or (bool(row_shard_index_overlap) and torch.device(device).type == "cuda")
        )
        index_side_modes = ("decode", "verify", "prefill") if index_side_prefill else ("decode", "verify")
        self.index_side = (
            IndexSideChain(self, device, capture_scores=self.capture_output_scores)
            if index_side_stream and not self.tree_verify and self.selectors and mode in index_side_modes
            and not overlap_indexer and not sharded and index_side_row_shard_ok
            else None
        )
        self.overlap_tree_stage = False
        self._tree_stage_stream = None
        self._tree_stage_stream_handle = 0
        if (self.tree_verify and self.global_kv is not None and bool(self.selectors)
                and isinstance(workspace, ScratchArena) and workspace.overlap
                and device.type == "cuda"
                and self.global_kv.supports_side_stream_tree_stage()):
            self._tree_stage_stream = _get_tree_stage_stream(workspace, session)
            self._tree_stage_stream_handle = int(self._tree_stage_stream.cuda_stream)
            self.overlap_tree_stage = True
            stage_plans = self.global_kv.plans()
            main_concurrent = [self.window_writer.plan]
            main_concurrent.extend(selector.plan for selector in self.selectors)
            if self.concurrent_query is None:
                main_concurrent.extend((self.index_query.plan, self.index_weight.plan))
                if getattr(self.index_query, "quantizer_plan", None) is not None:
                    main_concurrent.append(self.index_query.quantizer_plan)
            for sp in stage_plans:
                for mp in main_concurrent:
                    if mp is not None and sp is not mp:
                        workspace.register_parallel(mp, sp)
        self.query_shape = (prefix_tokens, query_buf.shape[1], query_buf.shape[2])
        self.q_b_fused_rope = False
        self.q_b_dense_rope = False
        self.index_query_fused_rope = False
        self.index_query_dense_rope = False
        self.mla_fused_q_rope = False
        self.mla_fuses_mxfp8_wo = False
        self.projections["qkv_a"].functional(session=session)
        release_rw = self.row_shard_attention and self.runtime_weights
        rw_kw = {"release_weight": True} if release_rw else {}
        if self.concurrent_query is None:
            if isinstance(QuantizedProjection, type) and isinstance(self.projections["q_b"], QuantizedProjection):
                self.projections["q_b"].functional(session=session, **rw_kw)
            else:
                self.projections["q_b"].functional(session=session)
        else:
            self.concurrent_query.functional(session=session)
        if self.norm_quant is not None:
            self.norm_quant.functional(session=session)
        elif not self.fused_qkv_norm_rope:
            self.query_norm = self.query_norm.functional()
            self.window_norm = self.window_norm.functional()
        if self.output_projection is not None:
            self.output_projection.functional(session=session, **rw_kw)
        self.cr_window_gather = None
        if self.window_gather is not None:
            q_b_plans = tuple(
                p for p in (self.projections["q_b"].plan, getattr(self.projections["q_b"], "quantizer_plan", None))
                if p is not None
            )
            if (self.concurrent_query is None and isinstance(workspace, ScratchArena)
                    and workspace.overlap and not self.window_gather.single and q_b_plans):
                self.cr_window_gather = ConcurrentGatherShards(
                    self.window_gather, workspace=workspace, session=session, parallel_plans=q_b_plans,
                ).functional(session=session)
            else:
                self.window_gather.functional(session=session)
        self.window_writer.functional(session=session, cache=None)
        if self.dcp_enabled:
            self.attention.functional(session=session, window=None, indexed=None)
        else:
            self.attention.functional(session=session, window=None)
        if self.selectors and not overlap_indexer:
            self.index_query.functional(session=session)
            self.index_weight.functional(session=session)
            for selector in self.selectors:
                selector.functional(session=session)
        self.wo_l2_prefetch = None
        if (
            dec is not None
            and getattr(dec, "roce_l2_prefetch", False)
            and mode in ("decode", "verify", "draft")
            and 1 <= tokens <= 16
            and not sharded
            and not self.row_shard_attention
            and device.type == "cuda"
        ):
            from hyperflare_recipes.components._l2_prefetch_cute import (
                PreparedL2Prefetch,
                extract_wo_prefetch_tensors,
            )

            if self.output_projection is not None and not self.external_tail:
                wo_pf = PreparedL2Prefetch(
                    extract_wo_prefetch_tensors(output_weight),
                    device=device,
                    max_ns=10_000,
                    purpose="ds41-l2-prefetch",
                    session=session,
                )
                if wo_pf.active:
                    self.wo_l2_prefetch = wo_pf
        if self.owns_window_metadata:
            self.window_metadata.functional()
        if (self.pinned_qproj or self.pinned_mid_qkv) and mode in ("decode", "verify", "draft"):
            register_finalizer(session, self.prepare_projection_norm)
        register_finalizer(session, self._finalize_standalone_rope)
        register_finalizer(session, self.release_examples)

    def prepare_projection_norm(self):
        qkv = self.projections["qkv_a"]
        if not _is_quantized_projection(qkv) or self.norm_quant is None:
            self.split_k_norm = False
            self.fuse_window_writer = False
            return
        want_fuse_swa = (
            self.mode in ("decode", "verify", "draft")
            and not self.tree_verify
            and self.window_writer.history is None
            and self._want_fuse_window_writer
        )
        write_kv = not want_fuse_swa
        write_qbf = bool(self.selectors and not self.index_query_uses_norm_quant)
        self.split_k_norm = bool(self.norm_quant.prepare_split_k_projection(
            qkv, write_projected=False, write_qbf=write_qbf,
            fuse_kv_rope=self.angles is not None,
            split_angles=bool(self.angles is not None and self.angles.split),
            fuse_swa_write=want_fuse_swa,
            swa_page_size=self.staging_page_size,
            swa_slot_dtype=self._window_slot_dtype,
            write_kv=write_kv,
        ))
        self.fuse_window_writer = bool(self.split_k_norm and want_fuse_swa)

    def _finalize_standalone_rope(self):
        attention = getattr(self, "attention", None)
        if attention is not None and hasattr(attention, "uses_split_swa"):
            actual_split_swa = attention.uses_split_swa()
            if actual_split_swa != self.split_swa_h24:
                raise RuntimeError(
                    f"layer {self.layer} ({self.mode}) split-SWA H24 contract mismatch: "
                    f"expected uses_split_swa={self.split_swa_h24}, got {actual_split_swa}"
                )
        self.mla_fused_q_rope = bool(
            self.angles is not None and attention is not None and getattr(attention, "uses_q_rope", lambda: False)()
        )
        want_mxfp8 = bool(getattr(self, "_want_mxfp8_wo", False))
        self.mla_fuses_mxfp8_wo = bool(
            want_mxfp8
            and attention is not None
            and self.output_projection is not None
            and getattr(attention, "uses_mxfp8_inv_rope_out", lambda: False)()
            and self.output_projection.supports_prequantized()
        )
        q_b = self.projections["q_b"]
        if (not self.row_shard_attention and self.shard_rows is None and not self.mla_fused_q_rope
                and self.concurrent_query is None
                and self.angles is not None and self.angles.split
                and _is_quantized_projection(q_b)
                and q_b.encoded is None and q_b.encoded_layout is None):
            ensure_persistent_flags(q_b)
            self.q_b_fused_rope = register_tc_gemv_rope(
                q_b.plan, head_dim=512, rope_dim=64
            )
        if (not self.q_b_fused_rope and not self.mla_fused_q_rope
                and self.concurrent_query is None and self.angles is not None and self.angles.split
                and _is_quantized_projection(q_b)):
            self.q_b_dense_rope = register_dense_gemm_rope(
                q_b.plan, head_dim=512, rope_dim=64, rope_split=True,
            )
        if (not self.row_shard_attention and self.shard_rows is None and self.selectors
                and (self.concurrent_query is None or not self.concurrent_query.has_indexer)
                and self.index_angles is not None and self.index_angles.split
                and self.index_query.encoded is None and self.index_query.encoded_layout is None):
            ensure_persistent_flags(self.index_query)
            self.index_query_fused_rope = register_tc_gemv_rope(
                self.index_query.plan,
                head_dim=128,
                rope_dim=64,
            )
        if (not self.index_query_fused_rope and self.selectors
                and (self.concurrent_query is None or not self.concurrent_query.has_indexer)
                and self.index_angles is not None and self.index_angles.split):
            self.index_query_dense_rope = register_dense_gemm_rope(
                self.index_query.plan, head_dim=128, rope_dim=64, rope_split=True,
            )

    def _project_q_b_with_rope(self, query_low, layer_angles, *, encoded_bases=None, weight=None):
        q_b = self.projections["q_b"]
        w_kw = {} if weight is None else {"weight": weight}
        if self.q_b_fused_rope:
            return run_mxfp8_projection_rope(q_b, query_low, layer_angles, head_dim=512, **w_kw).view(self.query_shape)
        if self.q_b_dense_rope:
            if q_b.encoded_layout is not None:
                if encoded_bases is None and q_b.quantizer_plan is not None:
                    encoded_bases = tuple(
                        torch.empty(shape, dtype=dtype, device=query_low.device)
                        for shape, dtype in q_b.encoded_layout
                    )
                    mxfp8.quantize_dense_rows(query_low, *encoded_bases, plan=q_b.quantizer_plan)
                if encoded_bases is not None:
                    return run_encoded_projection_rope(
                        q_b, encoded_bases[0], encoded_bases[2], layer_angles,
                        head_dim=512, rope_dim=64, rope_split=True, **w_kw,
                    ).view(self.query_shape)
            else:
                return run_mxfp8_projection_rope(q_b, query_low, layer_angles, head_dim=512, **w_kw).view(self.query_shape)
        if _is_quantized_projection(q_b):
            qb_bases = None if getattr(q_b, "encoded_layout", None) is None else encoded_bases
            query_flat = q_b(query_low, encoded_bases=qb_bases, **w_kw)
        else:
            query_flat = q_b(query_low, **w_kw)
        query = query_flat.view(self.query_shape)
        if not self.mla_fused_q_rope:
            self.angles.apply(query, layer_angles)
        return query

    def _project_index_q_with_rope(self, query_low, index_angles, rows, *, encoded_bases=None):
        if self.index_query_fused_rope or self.index_query_dense_rope:
            if self.index_query.encoded_layout is not None:
                if encoded_bases is None and self.index_query.quantizer_plan is not None:
                    encoded_bases = tuple(
                        torch.empty(shape, dtype=dtype, device=query_low.device)
                        for shape, dtype in self.index_query.encoded_layout
                    )
                    mxfp8.quantize_dense_rows(query_low, *encoded_bases, plan=self.index_query.quantizer_plan)
                if encoded_bases is not None:
                    return run_encoded_projection_rope(
                        self.index_query, encoded_bases[0], encoded_bases[2], index_angles,
                        head_dim=128, rope_dim=64, rope_split=True,
                    ).view(rows, 32, 128)
            else:
                return run_mxfp8_projection_rope(
                    self.index_query, query_low, index_angles, head_dim=128,
                ).view(rows, 32, 128)
        index_query = self.index_query(query_low, encoded_bases=encoded_bases).view(rows, 32, 128)
        self.index_angles.apply(index_query, index_angles)
        return index_query

    def padded_mma_layouts(self):
        qkv = self.projections["qkv_a"]
        layouts = []
        if _is_quantized_projection(qkv) and qkv.encoded_layout is not None and qkv.quantizer_plan is not None:
            layouts.append(padded_mma_layout(qkv.encoded_layout))
        if self.norm_quant is not None:
            layouts.append(self.norm_quant.padded_mma_layout)
        return tuple(layout for layout in layouts if layout is not None)

    def plans(self):
        result = []
        for proj in self.projections.values():
            result.append(proj.plan)
            if getattr(proj, "quantizer_plan", None) is not None:
                result.append(proj.quantizer_plan)
        if self.norm_quant is not None:
            result.append(self.norm_quant.plan)
        else:
            if self.query_norm is not None:
                result.append(self.query_norm.plan)
            if self.window_norm is not None:
                result.append(self.window_norm.plan)
        result.append(self.window_writer.plan)
        if self.global_kv is not None:
            result.extend(self.global_kv.plans())
        if self.selectors:
            result.extend((self.index_query.plan, self.index_weight.plan))
            if getattr(self.index_query, "quantizer_plan", None) is not None:
                result.append(self.index_query.quantizer_plan)
            result.extend(selector.plan for selector in self.selectors)
        result.append(self.attention.plan)
        if self.output_projection is not None:
            result.append(self.output_projection.plan)
        return tuple(plan for plan in result if plan is not None)

    def release_examples(self):
        self.scratch = self.metadata = self.replay_start = self.window_cache = None
        self.window_slots = self.window_indices = self.window_lengths = None
        self.lengths = self.active_width = self.index_lengths = self.page_table = None

    def init_window_cache(self, metadata, device):
        staging_page_size = getattr(self, "staging_page_size", self.window_page_size)
        window_cache = torch.empty(
            (metadata.starts.numel(), staging_page_size * 528), dtype=torch.uint8, device=device,
        )
        if self.mode == "prefill":
            gather_rows(self.window, metadata.state_rows, window_cache[:, : 128 * 528])
        return window_cache

    def _write_window_values(self, window_values_full, slots, *, cache):
        """Write BF16 [rows, 512] via window_writer or pre-quantized MXFP8 [rows, 528] uint8 / [rows, 264] bf16."""
        if (
            (window_values_full.dtype == torch.uint8 and window_values_full.ndim == 2 and window_values_full.shape[1] == 528)
            or (window_values_full.dtype == torch.bfloat16 and window_values_full.ndim == 2 and window_values_full.shape[1] == 264)
        ):
            return scatter_swa_mxfp8(
                window_values_full, slots, cache, getattr(self, "staging_page_size", self.window_page_size)
            )
        return self.window_writer(window_values_full, slots, cache=cache)

    def _run_shard_qkv_norm(self, source_shard, *, indices, shard_rows, half_idx=None, shard_inputs=None,
                            quantize_swa_kv: bool = False, qkv_encoded=None):
        qkv = self.projections["qkv_a"]
        if _is_quantized_projection(qkv):
            if qkv_encoded is not None and qkv.encoded_layout is not None:
                projected = qkv(qkv_encoded[0], encoded_bases=qkv_encoded, prequantized=True)
            else:
                qkv_encoded_bases = (None if qkv.encoded_layout is None else tuple(
                    torch.empty(shape, dtype=dtype, device=source_shard.device) for shape, dtype in qkv.encoded_layout
                ))
                projected = qkv(source_shard, encoded_bases=qkv_encoded_bases)
        else:
            projected = qkv(source_shard)
        encoded_bases = None
        angle_key = (bool(self.ratio), 0)
        layer_angles = (
            shard_inputs.angles[angle_key][half_idx]
            if shard_inputs is not None and half_idx is not None and angle_key in shard_inputs.angles
            else torch.index_select(indices.angles[angle_key], 0, shard_rows)
        )
        use_pre_ag_swa = (
            bool(quantize_swa_kv)
            and self.swa_pre_ag_mxfp8
            and projected.is_cuda
            and self.norm_quant is not None
            and not self.fused_qkv_norm_rope
        )
        if use_pre_ag_swa:
            write_qbf = bool(getattr(self.norm_quant, "write_qbf", True))
            write_scale_rows = bool(getattr(self.norm_quant, "write_scale_rows", False))
            query_low, window_values, encoded_bases = mla_norm_quantize_swa_mxfp8(
                projected,
                self.q_norm_weight,
                self.kv_norm_weight,
                layer_angles,
                eps=self.eps,
                write_qbf=write_qbf,
                write_scale_rows=write_scale_rows,
                split_angles=True,
            )
        elif self.fused_qkv_norm_rope:
            query_low, window_values = _q_kv_norm_rope(
                projected, self.q_norm_weight, self.kv_norm_weight, layer_angles, self.eps,
            )
        elif self.norm_quant is None:
            query_low = self.query_norm(projected[:, :1280])
            window_values = self.window_norm(projected[:, 1280:])
            self.angles.apply(window_values, layer_angles)
        elif getattr(self, "norm_quant_fused_kv_rope", False):
            query_low, window_values, encoded_bases = self.norm_quant(
                projected, cos=layer_angles[:, :32], sin=layer_angles[:, 32:],
            )
        else:
            fuse_kv = bool(getattr(self.norm_quant, "fuse_kv_rope", False))
            query_low, window_values, encoded_bases = (
                self.norm_quant(projected, angles=layer_angles)
                if fuse_kv
                else self.norm_quant(projected)
            )
            if not fuse_kv:
                self.angles.apply(window_values, layer_angles)
        return query_low, window_values, layer_angles, encoded_bases

    def _run_shard_qkv_core(self, source_shard, *, indices, shard_rows, half_idx=None, shard_inputs=None,
                            on_norm_ready=None, on_kv_ready=None, before_q_b=None, q_b_weight=None,
                            quantize_swa_kv: bool = False, qkv_encoded=None):
        query_low, window_values, layer_angles, encoded_bases = self._run_shard_qkv_norm(
            source_shard, indices=indices, shard_rows=shard_rows, half_idx=half_idx, shard_inputs=shard_inputs,
            quantize_swa_kv=quantize_swa_kv, qkv_encoded=qkv_encoded,
        )
        if on_norm_ready is not None:
            on_norm_ready(query_low, encoded_bases)
        if on_kv_ready is not None:
            on_kv_ready(query_low, window_values)
        if before_q_b is not None:
            before_q_b(query_low, window_values)
        query = self._project_q_b_with_rope(query_low, layer_angles, encoded_bases=encoded_bases, weight=q_b_weight)
        return query, query_low, window_values, layer_angles, encoded_bases

    def run_shard_qkv_q(self, source_shard, *, indices, shard_rows, half_idx=None, shard_inputs=None,
                        on_kv_ready=None, q_b_weight=None, quantize_swa_kv: bool = False, qkv_encoded=None):
        """Run rank-local [st, 5120] through qkv_a, norm_quant, KV RoPE, q_b_full, and Q RoPE."""
        if not getattr(self, "row_shard_attention", False):
            raise ValueError("run_shard_qkv_q requires row-sharded attention")
        query, _, window_values, layer_angles, _ = self._run_shard_qkv_core(
            source_shard, indices=indices, shard_rows=shard_rows, half_idx=half_idx, shard_inputs=shard_inputs,
            on_kv_ready=on_kv_ready, q_b_weight=q_b_weight, quantize_swa_kv=quantize_swa_kv,
            qkv_encoded=qkv_encoded,
        )
        return query, window_values, layer_angles

    def run_shard_mla_wo_local(self, source_shard, *, indices, shard_rows, half_idx=None, shard_inputs=None,
                               on_kv_ready=None, on_qb_ready=None, q_b_weight=None, return_quantized=False,
                               pack_kv=True, hoist_kva=True, quantize_swa_kv: bool = False, qkv_encoded=None):
        """Run rank-local QKV, compressor projections, and indexer query/weight projections."""
        if not getattr(self, "row_shard_attention", False):
            raise ValueError("run_shard_mla_wo_local requires row-sharded attention")
        idx_angles = None
        if self.selectors:
            idx_angles = (
                shard_inputs.angles[(True, 0)][half_idx]
                if shard_inputs is not None and half_idx is not None and (True, 0) in shard_inputs.angles
                else torch.index_select(indices.angles[(True, 0)], 0, shard_rows)
            )
        index_side = self.index_side if (self.index_side is not None and self.selectors) else None
        side = None

        def _start_index_side(query_low, encoded_bases):
            nonlocal side
            side = index_side.start(source_shard, query_low, idx_angles, encoded_bases=encoded_bases)

        def _build_kv_pack(window_values):
            if self.global_kv is not None:
                if side is not None and self.ratio == 2:
                    gates_fn = index_side.gates(side)
                    if gates_fn is not None:
                        values_sh = self.global_kv.compressor.project_values(source_shard)
                        gates_sh = gates_fn(values_sh)
                    else:
                        values_sh, gates_sh = self.global_kv.compressor.project_shard(source_shard)
                else:
                    values_sh, gates_sh = self.global_kv.compressor.project_shard(source_shard)
                if not pack_kv:
                    if self.ratio == 2:
                        return (window_values, values_sh.view(torch.bfloat16), gates_sh.view(torch.bfloat16)), gates_sh
                    return (window_values, values_sh), values_sh
                if self.ratio == 2:
                    packed = torch.cat((window_values, values_sh.view(torch.bfloat16), gates_sh.view(torch.bfloat16)), dim=1)
                    return packed, packed
                packed = torch.cat((window_values, values_sh), dim=1)
                return packed, packed
            return window_values, window_values

        do_hoist_kva = bool(hoist_kva and self.global_kv is not None and self.ratio == 2)
        hoisted_kv = []

        def _before_q_b(query_low, window_values):
            kv_pack_sh, side_dep = _build_kv_pack(window_values)
            hoisted_kv.append((kv_pack_sh, side_dep))
            if on_kv_ready is not None:
                on_kv_ready(query_low, kv_pack_sh)

        query, query_low, window_values, layer_angles, encoded_bases = self._run_shard_qkv_core(
            source_shard, indices=indices, shard_rows=shard_rows, half_idx=half_idx, shard_inputs=shard_inputs,
            on_norm_ready=_start_index_side if index_side is not None else None,
            before_q_b=_before_q_b if do_hoist_kva else None,
            q_b_weight=q_b_weight, quantize_swa_kv=quantize_swa_kv, qkv_encoded=qkv_encoded,
        )
        if hoisted_kv:
            kv_pack_sh, side_dep = hoisted_kv[0]
            side_dep = query
            if on_qb_ready is not None:
                on_qb_ready(side_dep, kv_pack_sh)
        else:
            kv_pack_sh, side_dep = _build_kv_pack(window_values)
            if on_kv_ready is not None:
                on_kv_ready(query, kv_pack_sh)

        iq_quant = None
        if self.selectors:
            if side is not None:
                iq_sh, iw_sh, iq_quant = index_side.finish(side, side_dep)
            else:
                iq_bases = encoded_bases if self.index_query_uses_norm_quant else None
                if (return_quantized and not self.index_query_fused_rope and not self.index_query_dense_rope
                        and self.index_angles is not None and self.index_angles.split):
                    iq_sh = self.index_query(query_low, encoded_bases=iq_bases).view(self.shard_tokens, 32, 128)
                    q_mxfp4_all = torch.empty((self.shard_tokens, 32, 64), dtype=torch.uint8, device=iq_sh.device)
                    q_scales_all = torch.empty((self.shard_tokens, 32, 4), dtype=torch.uint8, device=iq_sh.device)
                    sel_plan = getattr(self.selectors[0], "plan", None)
                    sel_handle = -1 if sel_plan is None else sel_plan.handle
                    _index_quantize_rope(iq_sh, idx_angles, q_mxfp4_all, q_scales_all, sel_handle)
                    step = self.indexer_query_rows
                    iq_quant = tuple(
                        (
                            q_mxfp4_all[i * step : min(self.shard_tokens, (i + 1) * step)],
                            q_scales_all[i * step : min(self.shard_tokens, (i + 1) * step)],
                        )
                        for i in range(len(self.selectors))
                    )
                else:
                    iq_sh = self._project_index_q_with_rope(
                        query_low, idx_angles, self.shard_tokens, encoded_bases=iq_bases,
                    )
                iw_sh = self.index_weight(source_shard)
        else:
            iq_sh = iw_sh = None
        if return_quantized:
            return query, kv_pack_sh, iq_sh, iw_sh, layer_angles, iq_quant
        return query, kv_pack_sh, iq_sh, iw_sh, layer_angles

    def _attend_and_project(self, query, window_indices, window_lengths, *,
                            indexed_indices, indexed_lengths, page_table, window,
                            positions, layer_angles, swa_history=None, swa_history_rows=None,
                            indexed=None):
        if self.fused_mxfp8_wo:
            attended = self.attention(
                query, window_indices, window_lengths,
                indexed=indexed,
                indexed_indices=indexed_indices, indexed_lengths=indexed_lengths,
                page_table=page_table, window=window,
                positions=positions, cos_sin_cache=layer_angles,
            )
            return attended, self.output_projection(attended)
        extra_kw: dict[str, object] = {}
        if swa_history is not None or swa_history_rows is not None:
            extra_kw["swa_history"] = swa_history
            extra_kw["swa_history_rows"] = swa_history_rows
        attended = self.attention(
            query, window_indices, window_lengths,
            indexed=indexed,
            indexed_indices=indexed_indices, indexed_lengths=indexed_lengths,
            page_table=page_table, window=window, **extra_kw,
        )
        return attended, self.output_projection(attended, positions=positions, cos_sin_cache=layer_angles)

    def run_shard_mla_wo_local_pre_qb(self, source_shard, *, indices, shard_rows, half_idx=None, shard_inputs=None,
                                      return_quantized=False, pack_kv=True, quantize_swa_kv: bool = False,
                                      qkv_encoded=None):
        """Run Half-B QKV/norm/compressor/indexer BEFORE ``q_b(B)`` to hide L2/L8 ``p_kv_a`` DMA.

        Consumes and frees ``source_shard`` before Half-A MLA+Wo starts while never allocating
        192 MiB ``q_b(B)`` or retaining 24 MiB ``iq_sh`` across Half A.
        """
        if not getattr(self, "row_shard_attention", False):
            raise ValueError("run_shard_mla_wo_local_pre_qb requires row-sharded attention")
        idx_angles = None
        if self.selectors:
            idx_angles = (
                shard_inputs.angles[(True, 0)][half_idx]
                if shard_inputs is not None and half_idx is not None and (True, 0) in shard_inputs.angles
                else torch.index_select(indices.angles[(True, 0)], 0, shard_rows)
            )
        query_low, window_values, layer_angles, encoded_bases = self._run_shard_qkv_norm(
            source_shard, indices=indices, shard_rows=shard_rows, half_idx=half_idx, shard_inputs=shard_inputs,
            quantize_swa_kv=quantize_swa_kv, qkv_encoded=qkv_encoded,
        )
        if self.global_kv is not None:
            values_sh, gates_sh = self.global_kv.compressor.project_shard(source_shard)
            if not pack_kv:
                kv_pack_sh = (
                    (window_values, values_sh.view(torch.bfloat16), gates_sh.view(torch.bfloat16))
                    if self.ratio == 2 else (window_values, values_sh)
                )
            elif self.ratio == 2:
                kv_pack_sh = torch.cat(
                    (window_values, values_sh.view(torch.bfloat16), gates_sh.view(torch.bfloat16)), dim=1,
                )
            else:
                kv_pack_sh = torch.cat((window_values, values_sh), dim=1)
        else:
            kv_pack_sh = window_values
        iq_sh = iw_sh = iq_quant = None
        if self.selectors:
            iw_sh = self.index_weight(source_shard)
            iq_bases = encoded_bases if self.index_query_uses_norm_quant else None
            if (return_quantized and not self.index_query_fused_rope and not self.index_query_dense_rope
                    and self.index_angles is not None and self.index_angles.split):
                iq_tmp = self.index_query(query_low, encoded_bases=iq_bases).view(self.shard_tokens, 32, 128)
                q_mxfp4_all = torch.empty((self.shard_tokens, 32, 64), dtype=torch.uint8, device=iq_tmp.device)
                q_scales_all = torch.empty((self.shard_tokens, 32, 4), dtype=torch.uint8, device=iq_tmp.device)
                sel_plan = getattr(self.selectors[0], "plan", None)
                sel_handle = -1 if sel_plan is None else sel_plan.handle
                _index_quantize_rope(iq_tmp, idx_angles, q_mxfp4_all, q_scales_all, sel_handle)
                step = self.indexer_query_rows
                iq_quant = tuple(
                    (
                        q_mxfp4_all[i * step : min(self.shard_tokens, (i + 1) * step)],
                        q_scales_all[i * step : min(self.shard_tokens, (i + 1) * step)],
                    )
                    for i in range(len(self.selectors))
                )
                iq_tmp = None
        return query_low, encoded_bases, kv_pack_sh, iq_sh, iw_sh, layer_angles, idx_angles, iq_quant

    def finish_shard_mla_wo_local_qb(self, pre_qb_state, *, q_b_weight=None, return_quantized=False):
        """Complete deferred Half-B ``q_b`` (+ fallback ``index_q``) after Half-A MLA+Wo finishes."""
        query_low, encoded_bases, kv_pack_sh, iq_sh, iw_sh, layer_angles, idx_angles, iq_quant = pre_qb_state
        query = self._project_q_b_with_rope(query_low, layer_angles, encoded_bases=encoded_bases, weight=q_b_weight)
        if self.selectors and iq_sh is None and iq_quant is None:
            iq_bases = encoded_bases if self.index_query_uses_norm_quant else None
            iq_sh = self._project_index_q_with_rope(query_low, idx_angles, self.shard_tokens, encoded_bases=iq_bases)
        if return_quantized:
            return query, kv_pack_sh, iq_sh, iw_sh, layer_angles, iq_quant
        return query, kv_pack_sh, iq_sh, iw_sh, layer_angles

    def _map_indexed_once(self, selected, idx_len, page_table, request_ids=None):
        mapped = torch.empty_like(selected)
        _map_indexed_pages_op(
            selected,
            idx_len,
            page_table,
            mapped,
            self.attention.plan.handle,
            128 // self.ratio,
            self._indexed_num_pages,
            request_ids,
        )
        return mapped

    def _resolve_shard_mla_inputs(self, metadata, selection, *, indices, half_idx, shard_rows, shard_inputs=None):
        m = metadata
        selected, _, _ = selection
        geometry = indices.compressed(self.ratio) if self.ratio else None
        if shard_inputs is not None:
            win_idx = shard_inputs.window_indices[half_idx]
            win_len = shard_inputs.window_lengths[half_idx]
        else:
            win_idx = torch.index_select(indices.window_indices, 0, shard_rows)
            win_len = torch.index_select(indices.window_lengths, 0, shard_rows)
        if self.ratio:
            if self.dcp_enabled and not self.dcp_prefill_recon:
                if isinstance(selected, tuple):
                    idx_sel = selected[half_idx]
                elif selected.shape[0] == self.half_tokens:
                    idx_sel = selected
                else:
                    idx_sel = selected[: self.half_tokens] if half_idx == 0 else selected[self.half_tokens :]
            elif isinstance(selected, tuple):
                idx_sel = selected[half_idx]
            elif selected.shape[0] == self.shard_tokens:
                idx_sel = selected
            elif selected.shape[0] == 2 * self.shard_tokens:
                idx_sel = selected[: self.shard_tokens] if half_idx == 0 else selected[self.shard_tokens :]
            else:
                idx_sel = torch.index_select(selected, 0, shard_rows)
            idx_len = (
                shard_inputs.index_lengths[half_idx]
                if shard_inputs is not None and shard_inputs.index_lengths is not None
                else torch.index_select(geometry.index_lengths, 0, shard_rows)
            )
            if getattr(self, "dedup_map_indexed", False) and idx_sel is not None and idx_sel.is_cuda:
                pt_sh = None
                req_sh = None
            elif getattr(self, "mla_uses_request_page_table", False):
                pt_sh = m.page_table
                req_sh = (
                    shard_inputs.request_ids[half_idx]
                    if shard_inputs is not None and shard_inputs.request_ids is not None
                    else torch.index_select(m.requests, 0, shard_rows).to(torch.int32).contiguous()
                )
            else:
                pt_sh = (
                    shard_inputs.page_table[half_idx]
                    if shard_inputs is not None and shard_inputs.page_table is not None
                    else _slice_shard_page_table(m.token_page_table, self.shard_tokens, shard_rows)
                )
                req_sh = None
        else:
            idx_sel = idx_len = pt_sh = req_sh = None
        return win_idx, win_len, idx_sel, idx_len, pt_sh, req_sh

    def _run_mla_block(self, query_block, win_idx, win_len, *, idx_sel, idx_len, pt_sh, req_sh,
                       window_cache, layer_angles, positions=None, indexed=None):
        idx_kw = {} if indexed is None else {"indexed": indexed}
        if getattr(self, "fused_mxfp8_wo", False):
            pos = self.token_offsets[: query_block.shape[0]] if positions is None else positions
            return self.attention(
                query_block, win_idx, win_len,
                indexed_indices=idx_sel,
                indexed_lengths=idx_len,
                page_table=pt_sh,
                window=window_cache,
                positions=pos,
                cos_sin_cache=layer_angles,
                **idx_kw,
            )
        if getattr(self, "mla_fuses_mxfp8_wo", False):
            wo_scratch = self.output_projection.allocate_scratch(query_block.device)
            return self.attention(
                query_block, win_idx, win_len,
                indexed_indices=idx_sel,
                indexed_lengths=idx_len,
                page_table=pt_sh,
                window=window_cache,
                **idx_kw,
                **({"request_ids": req_sh} if req_sh is not None else {}),
                **({"q_angles": layer_angles} if self.mla_fused_q_rope else {}),
                wo_scratch=wo_scratch,
                wo_handle=self.output_projection.plan.handle,
                inv_rope_angles=layer_angles,
            )
        return self.attention(
            query_block, win_idx, win_len,
            indexed_indices=idx_sel,
            indexed_lengths=idx_len,
            page_table=pt_sh,
            window=window_cache,
            **idx_kw,
            **({"request_ids": req_sh} if req_sh is not None else {}),
            **({"q_angles": layer_angles} if self.mla_fused_q_rope else {}),
        )

    def _dcp_gather_rsa_index_queries(self, iq_sh, iw_sh, iq_quant, *, dependencies=()):
        """Pack rank-local quantized index queries + weights, AllGather across ranks, and unpack."""
        st = self.shard_tokens
        dev = iw_sh.device
        if iq_quant is not None:
            q_mxfp4 = torch.cat([q for q, _ in iq_quant], dim=0)
            q_scales = torch.cat([s for _, s in iq_quant], dim=0)
        else:
            q_mxfp4 = torch.empty((st, 32, 64), dtype=torch.uint8, device=dev)
            q_scales = torch.empty((st, 32, 4), dtype=torch.uint8, device=dev)
            _index_quantize(iq_sh, q_mxfp4, q_scales, self.selectors[0].plan.handle)
        iq_bytes = 2048  # 32 heads * 64 uint8 MXFP4 query bytes
        scale_bytes = 128  # 32 heads * 4 uint8 UE8M0 scale bytes
        iw_bytes = 64  # 32 heads * 2 BF16 query-weight bytes
        scale_end = iq_bytes + scale_bytes
        payload_bytes = scale_end + iw_bytes  # 2240 bytes payload
        row_bytes = 2304  # 1152 BF16 columns = 2304 bytes (64-byte aligned row stride)
        pack_u8 = torch.empty((st, row_bytes), dtype=torch.uint8, device=dev)
        pack_u8[:, :iq_bytes].copy_(q_mxfp4.reshape(st, iq_bytes))
        pack_u8[:, iq_bytes:scale_end].copy_(q_scales.reshape(st, scale_bytes))
        pack_u8[:, scale_end:payload_bytes].copy_(iw_sh.contiguous().view(torch.uint8).reshape(st, iw_bytes))
        pack_u8[:, payload_bytes:].zero_()
        gathered_u8 = self.dcp_iq_gather(pack_u8.view(torch.bfloat16), dependencies=dependencies).view(torch.uint8)
        ht = self.half_tokens
        q_mxfp4_full = gathered_u8[:, :iq_bytes].contiguous().view(ht, 32, 64)
        q_scales_full = gathered_u8[:, iq_bytes:scale_end].contiguous().view(ht, 32, 4)
        iw_full = gathered_u8[:, scale_end:payload_bytes].contiguous().view(torch.bfloat16).view(ht, 32)
        step = self.indexer_query_rows
        quant_full = tuple(
            (q_mxfp4_full[i * step : min(ht, (i + 1) * step)], q_scales_full[i * step : min(ht, (i + 1) * step)])
            for i in range(len(self.selectors))
        )
        return quant_full, iw_full

    def _dcp_merge_and_gather(
        self,
        local_selected,
        local_scores,
        *,
        metadata,
        local_lengths,
        active_rows,
        is_producer: bool,
        local_block_indices=None,
        local_block_scores=None,
        candidates=None,
        candidate_counts=None,
        gather_request_ids=None,
        selected_out=None,
        dependencies=(),
    ):
        """Run main-stream DCP top-k merge (K=512 + optional L20 K=2048) and optional KV gather."""
        rows_sel = int(local_selected.shape[0])
        valid_sel_out = (
            isinstance(selected_out, torch.Tensor)
            and selected_out.is_contiguous()
            and selected_out.dtype == torch.int32
            and tuple(selected_out.shape) == (rows_sel, 512)
        )
        topk_out = selected_out if (self.dcp_tiled_mla and valid_sel_out) else None
        if topk_out is not None:
            global_selected = self.dcp_topk_512(
                local_selected, local_scores, active_rows, out=topk_out, dependencies=dependencies,
            )
        else:
            global_selected = self.dcp_topk_512(
                local_selected, local_scores, active_rows, dependencies=dependencies,
            )
        global_blocks = None
        if is_producer:
            global_blocks = self.dcp_topk_2048(
                local_block_indices, local_block_scores, active_rows, dependencies=(global_selected,),
            )
            shards = self.dcp_shards
            candidates, candidate_counts = filter_expand_dcp_blocks_tensor(
                global_blocks,
                shards.index,
                shards.world,
                group_blocks=DCP_GROUP_BLOCKS,
                block_size=DCP_BLOCK_SIZE,
                local_lengths=local_lengths,
            )
        if self.dcp_tiled_mla:
            return global_selected, candidates, candidate_counts, None
        req_ids = (
            gather_request_ids.clamp(0, metadata.page_table.shape[0] - 1)
            if (gather_request_ids is not None and metadata.page_table.shape[0] > 1)
            else None
        )
        # Anchor L20 dcp_topk_2048 before dcp_kv_gather so Inductor cannot reorder
        # topk_2048 broadcast past L20's MLA and attention AllReduce differently across ranks.
        gather_deps = (
            (global_selected, global_blocks, candidates, candidate_counts)
            if is_producer
            else (global_selected,)
        )
        gather_kw = (
            {"scratch_indices": selected_out}
            if (valid_sel_out and selected_out is not global_selected)
            else {}
        )
        gathered_kv_view, scratch_indices = self.dcp_kv_gather(
            global_selected,
            self.dcp_latent_cache,
            metadata.page_table,
            request_ids=req_ids,
            dependencies=gather_deps,
            **gather_kw,
        )
        return scratch_indices, candidates, candidate_counts, gathered_kv_view

    def _dcp_run_tiled_mla(
        self,
        query_block,
        win_idx,
        win_len,
        *,
        global_selected,
        idx_len,
        metadata,
        window_cache,
        layer_angles,
        half_idx=None,
        row_slice=None,
        extra_deps=(),
    ):
        """Run tiled Sender-Push NVFP4 KV gather + PreparedCompressedMLA for large prefill chunks."""
        rows = int(query_block.shape[0])
        tile = self.dcp_mla_tile_rows
        out = torch.empty_like(query_block)
        multi_req = int(metadata.page_table.shape[0]) > 1
        if self.row_shard_attention:
            h = self.half_tokens
            sl = slice(0, h) if half_idx == 0 else slice(h, 2 * h)
            req_half = (
                metadata.requests[sl].clamp(0, metadata.page_table.shape[0] - 1).to(torch.int32).contiguous()
                if multi_req
                else None
            )
            rank_idx = self.dcp_shards.index
            group_ranks = getattr(self.dcp_shards, "group_ranks", None)
            world = self.dcp_degree
            tp_world = len(self._dcp_rank_offsets) if self._dcp_rank_offsets else world
            tiles_per_half = rows // tile
            half_offset = tiles_per_half if half_idx == 1 else 0
            prev_dep: torch.Tensor | None = None
            for tile_idx, t in enumerate(range(0, rows, tile)):
                if group_ranks is not None and tp_world > world:
                    # Sub-group DCP (e.g. DCP=2 on TP=4): rank-agnostic slice of this subgroup's
                    # `world` RSA shards out of `tp_world` total shards.
                    tile_gidx = (
                        global_selected.view(tp_world, rows, 512)[:, t : t + tile]
                        .index_select(0, group_ranks)
                        .reshape(world * tile, 512)
                        .contiguous()
                    )
                    if req_half is not None:
                        tile_req = (
                            req_half.view(tp_world, rows)[:, t : t + tile]
                            .index_select(0, group_ranks)
                            .reshape(world * tile)
                            .contiguous()
                        )
                    else:
                        tile_req = None
                else:
                    g_parts = [global_selected[off + t : off + t + tile] for off in self._dcp_rank_offsets]
                    tile_gidx = torch.cat(g_parts, dim=0).contiguous()
                    if req_half is not None:
                        r_parts = [req_half[off + t : off + t + tile] for off in self._dcp_rank_offsets]
                        tile_req = torch.cat(r_parts, dim=0).contiguous()
                    else:
                        tile_req = None
                gather_op = self.dcp_kv_gather_tiles[(self.dcp_gather_slot + half_offset + tile_idx) & 1]
                gathered_view, tile_scratch_idx = gather_op(
                    tile_gidx,
                    self.dcp_latent_cache,
                    metadata.page_table,
                    request_ids=tile_req,
                    dependencies=extra_deps if prev_dep is None else (prev_dep,),
                )
                my_scratch_idx = (
                    torch.index_select(tile_scratch_idx.view(world, tile, 512), 0, rank_idx)
                    .squeeze(0)
                    .contiguous()
                )
                tile_out = self.attention(
                    query_block[t : t + tile],
                    win_idx[t : t + tile],
                    win_len[t : t + tile],
                    indexed=gathered_view,
                    indexed_indices=my_scratch_idx,
                    indexed_lengths=idx_len[t : t + tile],
                    page_table=None,
                    window=window_cache,
                    **({"q_angles": layer_angles[t : t + tile]} if self.mla_fused_q_rope else {}),
                )
                out[t : t + tile].copy_(tile_out)
                prev_dep = tile_out
            return out
        req_base = (
            (metadata.requests[row_slice] if row_slice is not None else metadata.requests)
            .clamp(0, metadata.page_table.shape[0] - 1)
            .to(torch.int32)
            .contiguous()
            if multi_req
            else None
        )
        tiles_per_half = rows // tile
        is_second_half = half_idx == 1 or (row_slice is not None and row_slice.start not in (None, 0))
        half_offset = tiles_per_half if is_second_half else 0
        prev_dep = None
        tile_persist = getattr(self, "dcp_tile_scratch_indices", None)
        for tile_idx, t in enumerate(range(0, rows, tile)):
            slot = (self.dcp_gather_slot + half_offset + tile_idx) & 1
            if getattr(self, "dcp_tiled_follower_reuse", False):
                tile_kv_view = self.dcp_consumer_kv_views[slot]
                tile_scratch_idx = tile_persist[slot]
            else:
                gather_op = self.dcp_kv_gather_tiles[slot]
                tile_req = None if req_base is None else req_base[t : t + tile].contiguous()
                gather_kw = {"scratch_indices": tile_persist[slot]} if tile_persist is not None else {}
                tile_kv_view, tile_scratch_idx = gather_op(
                    global_selected[t : t + tile].contiguous(),
                    self.dcp_latent_cache,
                    metadata.page_table,
                    request_ids=tile_req,
                    dependencies=extra_deps if prev_dep is None else (prev_dep,),
                    **gather_kw,
                )
            tile_out = self.attention(
                query_block[t : t + tile],
                win_idx[t : t + tile],
                win_len[t : t + tile],
                indexed=tile_kv_view,
                indexed_indices=tile_scratch_idx,
                indexed_lengths=idx_len[t : t + tile],
                page_table=None,
                window=window_cache,
                **({"q_angles": layer_angles[t : t + tile]} if self.mla_fused_q_rope else {}),
            )
            out[t : t + tile].copy_(tile_out)
            prev_dep = tile_out
        return out

    def run_shard_mla_only(self, query_shard, window_values_full, metadata, selection, *,
                           indices, window_cache, half_idx, shard_rows, layer_angles, shard_inputs=None,
                           extra_deps=(), dcp_recon_kv=None):
        """Write full half-chunk SWA KV cache [h, 512], then run rank-local [st, 64, 512] MLA without Wo."""
        if not getattr(self, "row_shard_attention", False):
            raise ValueError("run_shard_mla_only requires row-sharded attention")
        h = self.half_tokens
        sl = slice(0, h) if half_idx == 0 else slice(h, 2 * h)
        self._write_window_values(window_values_full, indices.window_slots[sl], cache=window_cache)
        win_idx, win_len, idx_sel, idx_len, pt_sh, req_sh = self._resolve_shard_mla_inputs(
            metadata, selection, indices=indices, half_idx=half_idx, shard_rows=shard_rows, shard_inputs=shard_inputs,
        )
        if self.dcp_prefill_recon:
            if dcp_recon_kv is None:
                raise ValueError("dcp_recon_kv must be provided when active-KV prefill reconstruction is enabled")
            return self._run_mla_block(
                query_shard, win_idx, win_len,
                idx_sel=idx_sel, idx_len=idx_len, pt_sh=None, req_sh=None,
                window_cache=window_cache, layer_angles=layer_angles,
                positions=self.token_offsets[: self.shard_tokens],
                indexed=dcp_recon_kv,
            )
        if self.dcp_enabled:
            return self._dcp_run_tiled_mla(
                query_shard,
                win_idx,
                win_len,
                global_selected=idx_sel,
                idx_len=idx_len,
                metadata=metadata,
                window_cache=window_cache,
                layer_angles=layer_angles,
                half_idx=half_idx,
                extra_deps=(window_values_full, *extra_deps),
            )
        return self._run_mla_block(
            query_shard, win_idx, win_len,
            idx_sel=idx_sel, idx_len=idx_len, pt_sh=pt_sh, req_sh=req_sh,
            window_cache=window_cache, layer_angles=layer_angles,
            positions=self.token_offsets[: self.shard_tokens],
        )

    def supports_split_wo_wait(self) -> bool:
        """Return True when split wo_a / wo_b execution is supported on this layer."""
        if self.output_projection is None or getattr(self, "fused_mxfp8_wo", False):
            return False
        return bool(
            self.output_projection.supports_split_wo_ab(
                prequantized=bool(getattr(self, "mla_fuses_mxfp8_wo", False)),
            )
        )

    def run_output_projection_split(self, attended_or_scratch, *, wo_a, finish_wo_b_fn,
                                    positions=None, cos_sin_cache=None, pad_rows=None):
        """Run WO-A, join ``wo_b`` via ``finish_wo_b_fn(wo_a_dep)``, then run WO-B."""
        if getattr(self, "mla_fuses_mxfp8_wo", False):
            return self.output_projection.run_prequantized_split(
                attended_or_scratch, wo_a=wo_a, finish_wo_b_fn=finish_wo_b_fn, pad_rows=pad_rows,
            )
        return self.output_projection.run_split(
            attended_or_scratch, wo_a=wo_a, finish_wo_b_fn=finish_wo_b_fn,
            positions=positions, cos_sin_cache=cos_sin_cache, pad_rows=pad_rows,
        )

    def run_output_projection(self, attended_or_scratch, *, positions=None, cos_sin_cache=None,
                              pad_rows=None, weights=None):
        """Run WO from BF16 ``attended`` or fused prequantized ``wo_scratch`` / MXFP8 bases."""
        if getattr(self, "fused_mxfp8_wo", False):
            return self.output_projection(
                attended_or_scratch,
                **({} if weights is None else {"weights": weights}),
            )
        if getattr(self, "mla_fuses_mxfp8_wo", False):
            return self.output_projection.run_prequantized(
                attended_or_scratch, pad_rows=pad_rows, weights=weights,
            )
        return self.output_projection(
            attended_or_scratch, positions=positions, cos_sin_cache=cos_sin_cache,
            **({} if pad_rows is None else {"pad_rows": pad_rows}),
            **({} if weights is None else {"weights": weights}),
        )

    def run_shard_mla_wo(self, query_shard, window_values_full, metadata, selection, *,
                         indices, window_cache, half_idx, shard_rows, layer_angles, shard_inputs=None,
                         output_weight=None, output_weight_fn=None, split_output_weight_fns=None,
                         extra_deps=(), dcp_recon_kv=None):
        """Write full half-chunk SWA KV cache [h, 512], then run rank-local [st, 64, 512] MLA + Wo."""
        if not getattr(self, "row_shard_attention", False):
            raise ValueError("run_shard_mla_wo requires row-sharded attention")
        attended = self.run_shard_mla_only(
            query_shard, window_values_full, metadata, selection,
            indices=indices, window_cache=window_cache, half_idx=half_idx,
            shard_rows=shard_rows, layer_angles=layer_angles, shard_inputs=shard_inputs,
            extra_deps=extra_deps, dcp_recon_kv=dcp_recon_kv,
        )
        if output_weight is None and split_output_weight_fns is not None and self.supports_split_wo_wait():
            finish_wo_a_fn, finish_wo_b_fn = split_output_weight_fns[:2]
            wo_a = finish_wo_a_fn(attended)
            return self.run_output_projection_split(
                attended, wo_a=wo_a, finish_wo_b_fn=finish_wo_b_fn,
                positions=self.token_offsets[: self.shard_tokens], cos_sin_cache=layer_angles,
            )
        if output_weight is None and output_weight_fn is not None:
            output_weight = output_weight_fn(attended)
        return self.run_output_projection(
            attended, positions=self.token_offsets[: self.shard_tokens],
            cos_sin_cache=layer_angles, weights=output_weight,
        )

    def run_shard_mla_wo_source(self, query_shard, kv_pack_full, iq_sh, iw_sh, metadata, selection, *,
                                indices, window_cache, half_idx, shard_rows, layer_angles,
                                pending_compress=None, shard_inputs=None, iq_quant=None,
                                output_weight=None, output_weight_fn=None, split_output_weight_fns=None,
                                dcp_recon_kv=None, dcp_recon_index=None, after_recon_fn=None, recon_deps=()):
        """Compress half-chunk global KV, run rank-local MXFP4 selection, then run MLA + Wo."""
        if not getattr(self, "row_shard_attention", False):
            raise ValueError("run_shard_mla_wo_source requires row-sharded attention")
        kv_commit_dep = None
        if self.global_kv is not None:
            geometry = indices.compressed(self.ratio)
            if isinstance(kv_pack_full, tuple):
                if self.ratio == 2:
                    window_values_full, values_half_bf16, gates_half_bf16 = kv_pack_full
                    values_half = values_half_bf16.view(torch.float32)
                    gates_half = gates_half_bf16.view(torch.float32)
                else:
                    window_values_full, values_half = kv_pack_full
                    gates_half = None
            elif self.ratio == 2:
                window_values_full, values_half, gates_half = _split_kv_pack_r2(kv_pack_full)
            else:
                window_values_full = kv_pack_full[:, :512].contiguous()
                values_half = kv_pack_full[:, 512:1024].contiguous()
                gates_half = None
            kv_commit_dep = self.global_kv.run_half(
                values_half, gates_half, self.selectors[0], metadata, geometry,
                half_idx=half_idx, pending=pending_compress, angles=indices.angles[(True, self.ratio)],
            )
        else:
            window_values_full = kv_pack_full[0] if isinstance(kv_pack_full, tuple) else kv_pack_full
        if self.dcp_prefill_recon and self.dcp_latent_recon is not None:
            if dcp_recon_kv is None:
                raise ValueError("dcp_recon_kv must be provided when active-KV prefill reconstruction is enabled")
            if self.dcp_index_recon is not None and dcp_recon_index is None:
                raise ValueError("dcp_recon_index must be provided when active-index prefill reconstruction is enabled")
            h = self.half_tokens
            sl = slice(0, h) if half_idx == 0 else slice(h, 2 * h)
            base_deps = tuple(d for d in (kv_commit_dep, window_values_full, self.dcp_latent_cache, *recon_deps) if d is not None)
            if half_idx == 0:
                recon_dep = self.dcp_latent_recon.reconstruct_full(
                    self.dcp_latent_cache,
                    metadata.page_table,
                    metadata.positions[:h],
                    dcp_recon_kv,
                    dependencies=base_deps,
                )
                if self.dcp_index_recon is not None:
                    recon_dep = self.dcp_index_recon.reconstruct_full(
                        self.selectors[0].cache,
                        metadata.page_table,
                        metadata.positions[:h],
                        dcp_recon_index,
                        dependencies=(recon_dep, self.selectors[0].cache),
                    )
            else:
                recon_dep = self.dcp_latent_recon.reconstruct_half_b(
                    self.dcp_latent_cache,
                    metadata.page_table,
                    metadata.positions[sl],
                    dcp_recon_kv,
                    dependencies=(*base_deps, dcp_recon_kv),
                )
                if self.dcp_index_recon is not None:
                    recon_dep = self.dcp_index_recon.reconstruct_half_b(
                        self.selectors[0].cache,
                        metadata.page_table,
                        metadata.positions[sl],
                        dcp_recon_index,
                        dependencies=(recon_dep, self.selectors[0].cache, dcp_recon_index),
                    )
            if after_recon_fn is not None:
                after_recon_fn(recon_dep)
        elif after_recon_fn is not None:
            after_recon_fn(window_values_full)
        if self.selectors:
            geometry = indices.compressed(self.ratio)
            if self.dcp_prefill_recon:
                h = self.half_tokens
                pos_sh = torch.index_select(metadata.positions, 0, shard_rows)
                len_sh = dcp_global_record_counts(pos_sh, self.ratio)
                active_pos = metadata.positions[:h] if half_idx == 0 else metadata.positions
                active = dcp_global_record_counts(active_pos, self.ratio).amax().view(1)
                step = self.indexer_query_rows
                quantized_list = iq_quant
                if quantized_list is None and len(self.selectors) > 1 and iq_sh is not None and iq_sh.is_cuda:
                    iq_rows = iq_sh.shape[0]
                    q_mxfp4_all = torch.empty((iq_rows, 32, 64), dtype=torch.uint8, device=iq_sh.device)
                    q_scales_all = torch.empty((iq_rows, 32, 4), dtype=torch.uint8, device=iq_sh.device)
                    _index_quantize(iq_sh, q_mxfp4_all, q_scales_all, self.selectors[0].plan.handle)
                    quantized_list = tuple(
                        (
                            q_mxfp4_all[i * step : min(iq_rows, (i + 1) * step)],
                            q_scales_all[i * step : min(iq_rows, (i + 1) * step)],
                        )
                        for i in range(len(self.selectors))
                    )
                sel_dev = iw_sh.device if iq_sh is None else iq_sh.device
                sel_rows = self.shard_tokens if iq_sh is None else iq_sh.shape[0]
                sel_sh = torch.empty((sel_rows, 512), dtype=torch.int32, device=sel_dev)
                for ordinal, selector in enumerate(self.selectors):
                    first = ordinal * step
                    last = min(self.shard_tokens, first + step)
                    selector_pages = self._dcp_identity_page_table.expand(last - first, -1)
                    selector(
                        None if iq_sh is None else iq_sh[first:last],
                        iw_sh[first:last],
                        selector_pages,
                        len_sh[first:last],
                        active,
                        quantized=None if quantized_list is None else quantized_list[ordinal],
                        output=sel_sh[first:last],
                        cache=dcp_recon_index,
                    )
                half_selection = (sel_sh, selection[1], selection[2])
            elif self.dcp_enabled:
                h = self.half_tokens
                sl = slice(0, h) if half_idx == 0 else slice(h, 2 * h)
                quantized_list, iw_full = self._dcp_gather_rsa_index_queries(
                    iq_sh, iw_sh, iq_quant, dependencies=(window_values_full,),
                )
                len_half = geometry.lengths[sl]
                active = (
                    geometry.lengths[: self.half_tokens].amax().view(1)
                    if half_idx == 0
                    else geometry.active_width
                )
                step = self.indexer_query_rows
                sel_dev = iw_full.device
                local_sel = torch.empty((h, 512), dtype=torch.int32, device=sel_dev)
                local_sc = torch.empty((h, 512), dtype=torch.float32, device=sel_dev)
                for ordinal, selector in enumerate(self.selectors):
                    first = ordinal * step
                    last = min(h, first + step)
                    if metadata.page_table.shape[0] == 1:
                        selector_pages = metadata.page_table.expand(last - first, -1)
                    else:
                        selector_pages = metadata.token_page_table[sl][first:last]
                    selector(
                        None,
                        iw_full[first:last],
                        selector_pages,
                        len_half[first:last],
                        active,
                        quantized=quantized_list[ordinal],
                        output=local_sel[first:last],
                        output_scores=local_sc[first:last],
                    )
                active_rows = (metadata.positions[sl] >= 0).contiguous()
                sel_sh = self.dcp_topk_512(local_sel, local_sc, active_rows)
                half_selection = (sel_sh, selection[1], selection[2])
            else:
                if shard_inputs is not None and shard_inputs.page_table is not None:
                    pt_sh = shard_inputs.page_table[half_idx]
                    req_sh = None
                elif (
                    not getattr(self, "use_request_page_table", False)
                    and getattr(metadata, "token_page_table", None) is not None
                ):
                    pt_sh = _slice_shard_page_table(metadata.token_page_table, self.shard_tokens, shard_rows)
                    req_sh = None
                elif metadata.page_table.shape[0] == 1:
                    pt_sh = None
                    req_sh = None
                else:
                    pt_sh = None
                    req_sh = (
                        shard_inputs.request_ids[half_idx]
                        if shard_inputs is not None and shard_inputs.request_ids is not None
                        else torch.index_select(metadata.requests, 0, shard_rows).to(torch.int32).contiguous()
                    )
                len_sh = (
                    shard_inputs.compressed_lengths[half_idx]
                    if shard_inputs is not None and shard_inputs.compressed_lengths is not None
                    else torch.index_select(geometry.lengths, 0, shard_rows)
                )
                if half_idx == 0:
                    active = (
                        shard_inputs.active_width_a
                        if shard_inputs is not None and shard_inputs.active_width_a is not None
                        else geometry.lengths[: self.half_tokens].amax().view(1)
                    )
                else:
                    active = geometry.active_width
                step = self.indexer_query_rows
                quantized_list = iq_quant
                if quantized_list is None and len(self.selectors) > 1 and iq_sh is not None and iq_sh.is_cuda:
                    iq_rows = iq_sh.shape[0]
                    q_mxfp4_all = torch.empty((iq_rows, 32, 64), dtype=torch.uint8, device=iq_sh.device)
                    q_scales_all = torch.empty((iq_rows, 32, 4), dtype=torch.uint8, device=iq_sh.device)
                    _index_quantize(iq_sh, q_mxfp4_all, q_scales_all, self.selectors[0].plan.handle)
                    quantized_list = tuple(
                        (
                            q_mxfp4_all[i * step : min(iq_rows, (i + 1) * step)],
                            q_scales_all[i * step : min(iq_rows, (i + 1) * step)],
                        )
                        for i in range(len(self.selectors))
                    )
                sel_dev = iw_sh.device if iq_sh is None else iq_sh.device
                sel_rows = self.shard_tokens if iq_sh is None else iq_sh.shape[0]
                sel_sh = torch.empty((sel_rows, 512), dtype=torch.int32, device=sel_dev)
                for ordinal, selector in enumerate(self.selectors):
                    first = ordinal * step
                    last = min(self.shard_tokens, first + step)
                    if pt_sh is not None:
                        selector_pages = pt_sh[first:last]
                    elif metadata.page_table.shape[0] == 1:
                        selector_pages = metadata.page_table.expand(last - first, -1)
                    else:
                        selector_pages = metadata.page_table
                    selector_req_kw = {} if req_sh is None else {"request_ids": req_sh[first:last]}
                    selector(
                        None if iq_sh is None else iq_sh[first:last], iw_sh[first:last],
                        selector_pages, len_sh[first:last], active,
                        quantized=None if quantized_list is None else quantized_list[ordinal],
                        output=sel_sh[first:last], **selector_req_kw,
                    )
                if getattr(self, "dedup_map_indexed", False) and sel_sh.is_cuda:
                    idx_len_map = (
                        shard_inputs.index_lengths[half_idx]
                        if shard_inputs is not None and shard_inputs.index_lengths is not None
                        else torch.index_select(geometry.index_lengths, 0, shard_rows)
                    )
                    if getattr(self, "mla_uses_request_page_table", False):
                        map_pt = metadata.page_table
                        map_req = (
                            shard_inputs.request_ids[half_idx]
                            if shard_inputs is not None and shard_inputs.request_ids is not None
                            else torch.index_select(metadata.requests, 0, shard_rows).to(torch.int32).contiguous()
                        )
                    else:
                        map_pt = (
                            shard_inputs.page_table[half_idx]
                            if shard_inputs is not None and shard_inputs.page_table is not None
                            else torch.index_select(metadata.token_page_table, 0, shard_rows)
                        )
                        map_req = None
                    sel_sh = self._map_indexed_once(sel_sh, idx_len_map, map_pt, map_req)
                half_selection = (sel_sh, selection[1], selection[2])
        else:
            sel_sh = None
            half_selection = selection
        att_sh = self.run_shard_mla_wo(
            query_shard, window_values_full, metadata, half_selection,
            indices=indices, window_cache=window_cache, half_idx=half_idx,
            shard_rows=shard_rows, layer_angles=layer_angles, shard_inputs=shard_inputs,
            dcp_recon_kv=dcp_recon_kv,
            **({} if output_weight is None else {"output_weight": output_weight}),
            **({} if output_weight_fn is None else {"output_weight_fn": output_weight_fn}),
            **({} if split_output_weight_fns is None else {"split_output_weight_fns": split_output_weight_fns}),
        )
        return att_sh, sel_sh

    def run_half(self, source_half, metadata, selection, *, indices, window_cache, half_idx,
                 pad_rows=None, qkv_encoded_bases=None, extra_deps=(), dcp_recon_kv=None):
        """Run one half-chunk [h, 5120] through QKV, SWA cache write, MLA, and Wo."""
        if self.dcp_prefill_recon and dcp_recon_kv is None:
            raise ValueError("dcp_recon_kv must be provided when active-KV prefill reconstruction is enabled")
        m = metadata
        h = self.half_tokens
        sl = slice(0, h) if half_idx == 0 else slice(h, 2 * h)
        qkv = self.projections["qkv_a"]
        if _is_quantized_projection(qkv) or qkv_encoded_bases is not None or getattr(qkv, "encoded_layout", None) is not None:
            if (
                qkv_encoded_bases is None
                and getattr(qkv, "quantizer_plan", None) is not None
                and getattr(qkv, "encoded_layout", None) is not None
            ):
                qkv_encoded_bases = tuple(
                    torch.empty(shape, dtype=dtype, device=source_half.device) for shape, dtype in qkv.encoded_layout
                )
            projected = qkv(source_half, encoded_bases=qkv_encoded_bases)
        else:
            projected = qkv(source_half)
        encoded_bases = None
        layer_angles = indices.angles[(bool(self.ratio), 0)][sl]
        if self.fused_qkv_norm_rope:
            query_low, window_values = _q_kv_norm_rope(
                projected, self.q_norm_weight, self.kv_norm_weight, layer_angles, self.eps,
            )
        elif self.norm_quant is None:
            query_low = self.query_norm(projected[:, :1280])
            window_values = self.window_norm(projected[:, 1280:])
            self.angles.apply(window_values, layer_angles)
        elif getattr(self, "norm_quant_fused_kv_rope", False):
            query_low, window_values, encoded_bases = self.norm_quant(
                projected, cos=layer_angles[:, :32], sin=layer_angles[:, 32:],
            )
        else:
            fuse_kv = bool(getattr(self.norm_quant, "fuse_kv_rope", False))
            query_low, window_values, encoded_bases = (
                self.norm_quant(projected, angles=layer_angles)
                if fuse_kv
                else self.norm_quant(projected)
            )
            if not fuse_kv:
                self.angles.apply(window_values, layer_angles)
        query = self._project_q_b_with_rope(query_low, layer_angles, encoded_bases=encoded_bases)
        self.window_writer(window_values, indices.window_slots[sl], cache=window_cache)
        selected, sel_cands, sel_counts = selection
        geometry = indices.compressed(self.ratio) if self.ratio else None
        already_mapped = bool(
            getattr(self, "dedup_map_indexed", False) and self.ratio and selected is not None and selected.is_cuda
        )
        if self.dcp_enabled and self.dcp_tiled_mla:
            tiled_deps = (sel_cands, sel_counts) if (sel_cands is not None and sel_counts is not None) else ()
            attended = self._dcp_run_tiled_mla(
                query,
                indices.window_indices[sl],
                indices.window_lengths[sl],
                global_selected=selected[sl],
                idx_len=geometry.index_lengths[sl],
                metadata=m,
                window_cache=window_cache,
                layer_angles=layer_angles,
                row_slice=sl,
                extra_deps=(*tiled_deps, *extra_deps),
            )
            return self.output_projection(
                attended, positions=self.token_offsets[:h], cos_sin_cache=layer_angles,
                **({} if pad_rows is None else {"pad_rows": pad_rows}),
            )
        dcp_kv = (dcp_recon_kv if self.dcp_prefill_recon else self.dcp_consumer_kv_view) if self.dcp_enabled else None
        if getattr(self, "fused_mxfp8_wo", False):
            _, output = self._attend_and_project(
                query, indices.window_indices[sl], indices.window_lengths[sl],
                indexed=dcp_kv,
                indexed_indices=selected[sl] if self.ratio else None,
                indexed_lengths=geometry.index_lengths[sl] if self.ratio else None,
                page_table=None if (self.dcp_enabled or already_mapped) else (m.token_page_table[sl] if self.ratio else None),
                window=window_cache,
                positions=self.token_offsets[:h],
                layer_angles=layer_angles,
            )
            return output
        use_req_pt = getattr(self, "mla_uses_request_page_table", False)
        if getattr(self, "mla_fuses_mxfp8_wo", False):
            wo_scratch = self.output_projection.allocate_scratch(query.device)
            self.attention(
                query, indices.window_indices[sl], indices.window_lengths[sl],
                indexed=dcp_kv,
                indexed_indices=selected[sl] if self.ratio else None,
                indexed_lengths=geometry.index_lengths[sl] if self.ratio else None,
                page_table=None if (self.dcp_enabled or already_mapped) else ((m.page_table if use_req_pt else m.token_page_table[sl]) if self.ratio else None),
                window=window_cache,
                **({"request_ids": m.requests[sl].to(torch.int32).contiguous()} if (not self.dcp_enabled and self.ratio and use_req_pt and not already_mapped) else {}),
                **({"q_angles": layer_angles} if self.mla_fused_q_rope else {}),
                wo_scratch=wo_scratch,
                wo_handle=self.output_projection.plan.handle,
                inv_rope_angles=layer_angles,
            )
            return self.output_projection.run_prequantized(wo_scratch, pad_rows=pad_rows)
        attended = self.attention(
            query, indices.window_indices[sl], indices.window_lengths[sl],
            indexed=dcp_kv,
            indexed_indices=selected[sl] if self.ratio else None,
            indexed_lengths=geometry.index_lengths[sl] if self.ratio else None,
            page_table=None if (self.dcp_enabled or already_mapped) else ((m.page_table if use_req_pt else m.token_page_table[sl]) if self.ratio else None),
            window=window_cache,
            **({"request_ids": m.requests[sl].to(torch.int32).contiguous()} if (not self.dcp_enabled and self.ratio and use_req_pt and not already_mapped) else {}),
            **({"q_angles": layer_angles} if self.mla_fused_q_rope else {}),
        )
        return self.output_projection(
            attended, positions=self.token_offsets[:h], cos_sin_cache=layer_angles,
            **({} if pad_rows is None else {"pad_rows": pad_rows}),
        )

    def run_prefix(
        self,
        source,
        metadata,
        selection,
        *,
        indices,
        window_cache=None,
        dcp_recon_kv=None,
        dcp_recon_index=None,
        committed_scores_out=None,
        committed_scores_capture=None,
    ):
        """Run full-chunk QKV, window write, global KV compression, and indexer before half-MLA."""
        if self.dcp_prefill_recon and self.dcp_latent_recon is not None:
            if dcp_recon_kv is None:
                raise ValueError("dcp_recon_kv must be provided when active-KV prefill reconstruction is enabled")
            if self.dcp_index_recon is not None and dcp_recon_index is None:
                raise ValueError("dcp_recon_index must be provided when active-index prefill reconstruction is enabled")
        m = metadata
        if window_cache is None:
            window_cache = self.init_window_cache(m, source.device)
        qkv = self.projections["qkv_a"]
        if _is_quantized_projection(qkv):
            qkv_encoded_bases = (None if qkv.encoded_layout is None else tuple(
                torch.empty(shape, dtype=dtype, device=source.device) for shape, dtype in qkv.encoded_layout
            ))
            projected = qkv(source, encoded_bases=qkv_encoded_bases)
        else:
            projected = qkv(source)
        encoded_bases = None
        layer_angles = indices.angles[(bool(self.ratio), 0)]
        if self.fused_qkv_norm_rope:
            query_low, window_values = _q_kv_norm_rope(
                projected, self.q_norm_weight, self.kv_norm_weight, layer_angles, self.eps,
            )
        elif self.norm_quant is None:
            query_low = self.query_norm(projected[:, :1280])
            window_values = self.window_norm(projected[:, 1280:])
            self.angles.apply(window_values, layer_angles)
        elif getattr(self, "norm_quant_fused_kv_rope", False):
            query_low, window_values, encoded_bases = self.norm_quant(
                projected, cos=layer_angles[:, :32], sin=layer_angles[:, 32:],
            )
        else:
            fuse_kv = bool(getattr(self.norm_quant, "fuse_kv_rope", False))
            query_low, window_values, encoded_bases = (
                self.norm_quant(projected, angles=layer_angles)
                if fuse_kv
                else self.norm_quant(projected)
            )
            if not fuse_kv:
                self.angles.apply(window_values, layer_angles)
        side = None if self.index_side is None else self.index_side.start(
            source, query_low, indices.angles[(True, 0)], encoded_bases=encoded_bases,
        )
        query = self._project_q_b_with_rope(query_low, layer_angles, encoded_bases=encoded_bases)
        defer_window_write = side is not None and bool(self.ratio)
        if not defer_window_write:
            self.window_writer(window_values, indices.window_slots, cache=window_cache)
        selected, candidates, candidate_counts = selection
        records = None
        geometry = None
        if self.ratio:
            geometry = indices.compressed(self.ratio)
            if self.global_kv is not None:
                kv_gates = None if side is None else self.index_side.gates(side)
                records = self.global_kv(
                    source, self.selectors[0], m, geometry,
                    **({} if kv_gates is None else {"gates": kv_gates}),
                    angles=indices.angles[(True, self.ratio)],
                )
            if self.dcp_prefill_recon and self.dcp_latent_recon is not None:
                base_deps = tuple(
                    d for d in (self.dcp_latent_cache, self.selectors[0].cache if self.selectors else None, query)
                    if d is not None
                )
                recon_dep = self.dcp_latent_recon.reconstruct_full(
                    self.dcp_latent_cache,
                    m.page_table,
                    m.positions,
                    dcp_recon_kv,
                    dependencies=base_deps,
                )
                if self.dcp_index_recon is not None:
                    self.dcp_index_recon.reconstruct_full(
                        self.selectors[0].cache,
                        m.page_table,
                        m.positions,
                        dcp_recon_index,
                        dependencies=(recon_dep, self.selectors[0].cache),
                    )
            if self.selectors:
                quantized_list = None
                if side is None:
                    iq_bases = encoded_bases if self.index_query_uses_norm_quant else None
                    index_query = self._project_index_q_with_rope(
                        query_low, indices.angles[(True, 0)], query_low.shape[0], encoded_bases=iq_bases,
                    )
                    index_weights = self.index_weight(source)
                else:
                    index_dep = query if records is None else (records[1] if records[1] is not None else records[0])
                    index_query, index_weights, quantized_list = self.index_side.finish(side, index_dep)
                candidate_outputs, count_outputs = [], []
                if self.dcp_prefill_recon:
                    pages = self._dcp_identity_page_table
                    lengths = dcp_global_record_counts(m.positions, self.ratio)
                    active_w = lengths.amax().view(1)
                else:
                    pages, lengths = m.token_page_table, geometry.lengths
                    active_w = geometry.active_width
                step = self.indexer_query_rows
                if quantized_list is None and len(self.selectors) > 1 and index_query.is_cuda:
                    iq_rows = index_query.shape[0]
                    q_mxfp4_all = torch.empty((iq_rows, 32, 64), dtype=torch.uint8, device=source.device)
                    q_scales_all = torch.empty((iq_rows, 32, 4), dtype=torch.uint8, device=source.device)
                    _index_quantize(index_query, q_mxfp4_all, q_scales_all, self.selectors[0].plan.handle)
                    quantized_list = tuple(
                        (
                            q_mxfp4_all[i * step : min(iq_rows, (i + 1) * step)],
                            q_scales_all[i * step : min(iq_rows, (i + 1) * step)],
                        )
                        for i in range(len(self.selectors))
                    )
                sel_dst_prefix = selected
                selected = torch.empty((index_query.shape[0], 512), dtype=torch.int32, device=source.device)
                dcp_local_merge = bool(self.dcp_enabled and not self.dcp_prefill_recon)
                need_gkv_scores = bool(
                    (
                        getattr(self, "capture_output_scores", False)
                        or committed_scores_capture is not None
                        or committed_scores_out is not None
                    )
                    and source.is_cuda
                )
                output_scores = (
                    torch.empty((index_query.shape[0], 512), dtype=torch.float32, device=source.device)
                    if (dcp_local_merge or need_gkv_scores)
                    else None
                )
                use_request_pt = getattr(self, "use_request_page_table", False)
                is_producer = (
                    self.is_candidate_producer
                    if self.is_candidate_producer is not None
                    else (self.layer == self.candidate_source)
                )
                uses_cands = (
                    self.uses_candidates
                    if self.uses_candidates is not None
                    else (self.layer > self.candidate_source)
                )
                if dcp_local_merge and is_producer and indices.force_newest_rows is None:
                    raise ValueError(
                        f"DeepSeek V4.1 DCP candidate-producer layer {self.layer} requires indices.force_newest_rows"
                    )
                blk_idx_outputs, blk_sc_outputs = [], []
                for ordinal, selector in enumerate(self.selectors):
                    first = ordinal * step
                    last = min(index_query.shape[0], first + step)
                    use_req = use_request_pt and getattr(selector, "uses_multiquery", False)
                    if self.dcp_prefill_recon:
                        selector_pages = pages.expand(last - first, -1)
                        request_mapping = {}
                    else:
                        selector_pages = m.page_table if use_req else pages[first:last]
                        request_mapping = {"query_start_loc": m.query_start_loc} if use_req else {}
                    call_kw = {}
                    if output_scores is not None:
                        call_kw["output_scores"] = output_scores[first:last]
                    if dcp_local_merge and is_producer:
                        call_kw["force_newest_rows"] = indices.force_newest_rows[first:last]
                    elif self.dcp_prefill_recon:
                        call_kw["cache"] = dcp_recon_index
                    result = selector(
                        index_query[first:last], index_weights[first:last],
                        selector_pages, lengths[first:last], active_w,
                        candidates=candidates[first:last] if uses_cands else None,
                        counts=candidate_counts[first:last] if uses_cands else None,
                        quantized=None if quantized_list is None else quantized_list[ordinal],
                        output=selected[first:last], **request_mapping, **call_kw,
                    )
                    if dcp_local_merge and is_producer:
                        _, _, next_candidates, next_counts, blk_idx, blk_sc = result
                        candidate_outputs.append(next_candidates)
                        count_outputs.append(next_counts)
                        blk_idx_outputs.append(blk_idx)
                        blk_sc_outputs.append(blk_sc)
                    elif output_scores is not None and not dcp_local_merge:
                        if is_producer:
                            _, _, next_candidates, next_counts = result
                            candidate_outputs.append(next_candidates)
                            count_outputs.append(next_counts)
                    elif is_producer:
                        result, next_candidates, next_counts = result
                        candidate_outputs.append(next_candidates)
                        count_outputs.append(next_counts)
                if dcp_local_merge:
                    local_blk_idx = (
                        (blk_idx_outputs[0] if len(blk_idx_outputs) == 1 else torch.cat(blk_idx_outputs, dim=0))
                        if is_producer else None
                    )
                    local_blk_sc = (
                        (blk_sc_outputs[0] if len(blk_sc_outputs) == 1 else torch.cat(blk_sc_outputs, dim=0))
                        if is_producer else None
                    )
                    selected, candidates, candidate_counts, _ = self._dcp_merge_and_gather(
                        selected,
                        output_scores,
                        metadata=m,
                        local_lengths=lengths,
                        active_rows=(m.positions >= 0).contiguous(),
                        is_producer=is_producer,
                        local_block_indices=local_blk_idx,
                        local_block_scores=local_blk_sc,
                        candidates=candidates,
                        candidate_counts=candidate_counts,
                        gather_request_ids=m.requests.clamp(0, m.page_table.shape[0] - 1).to(torch.int32).contiguous(),
                        selected_out=sel_dst_prefix,
                    )
                else:
                    if output_scores is not None:
                        if committed_scores_capture is not None:
                            committed_scores_capture.append(output_scores)
                        if committed_scores_out is not None:
                            committed_scores_out.copy_(output_scores)
                    if is_producer:
                        candidates = candidate_outputs[0] if len(candidate_outputs) == 1 else torch.cat(candidate_outputs, dim=0)
                        candidate_counts = count_outputs[0] if len(count_outputs) == 1 else torch.cat(count_outputs, dim=0)
                if getattr(self, "dedup_map_indexed", False) and selected.is_cuda:
                    use_req_pt = getattr(self, "mla_uses_request_page_table", False)
                    map_pt = m.page_table if use_req_pt else m.token_page_table
                    map_req = m.requests.to(torch.int32).contiguous() if use_req_pt else None
                    selected = self._map_indexed_once(selected, geometry.index_lengths, map_pt, map_req)
        if defer_window_write:
            self.window_writer(window_values, indices.window_slots, cache=window_cache)
        return (query, window_cache, records, (selected, candidates, candidate_counts), geometry, layer_angles)

    def run_mla_wo_half(self, prefix_state, metadata, *, indices, half_idx, pad_rows=None, extra_deps=(),
                        dcp_recon_kv=None):
        """Run one half-chunk [h, ...] of MLA + Wo using state produced by ``run_prefix``."""
        query, window_cache, _, selection, geometry, layer_angles = prefix_state
        selected, sel_cands, sel_counts = selection
        h = self.half_tokens
        sl = slice(0, h) if half_idx == 0 else slice(h, 2 * h)
        already_mapped = bool(
            getattr(self, "dedup_map_indexed", False) and self.ratio and selected is not None and selected.is_cuda
        )
        if self.dcp_enabled and self.dcp_tiled_mla:
            tiled_deps = (sel_cands, sel_counts) if (sel_cands is not None and sel_counts is not None) else ()
            attended = self._dcp_run_tiled_mla(
                query[sl],
                indices.window_indices[sl],
                indices.window_lengths[sl],
                global_selected=selected[sl],
                idx_len=geometry.index_lengths[sl],
                metadata=metadata,
                window_cache=window_cache,
                layer_angles=layer_angles[sl],
                row_slice=sl,
                extra_deps=(*tiled_deps, *extra_deps),
            )
            return self.output_projection(
                attended, positions=self.token_offsets[:h], cos_sin_cache=layer_angles[sl],
                **({} if pad_rows is None else {"pad_rows": pad_rows}),
            )
        if self.dcp_prefill_recon and dcp_recon_kv is None:
            raise ValueError("dcp_recon_kv must be provided when active-KV prefill reconstruction is enabled")
        dcp_kv = (dcp_recon_kv if self.dcp_prefill_recon else self.dcp_consumer_kv_view) if self.dcp_enabled else None
        if getattr(self, "fused_mxfp8_wo", False):
            _, output = self._attend_and_project(
                query[sl], indices.window_indices[sl], indices.window_lengths[sl],
                indexed=dcp_kv,
                indexed_indices=selected[sl] if self.ratio else None,
                indexed_lengths=geometry.index_lengths[sl] if self.ratio else None,
                page_table=None if (self.dcp_enabled or already_mapped) else (metadata.token_page_table[sl] if self.ratio else None),
                window=window_cache,
                positions=self.token_offsets[:h],
                layer_angles=layer_angles[sl],
            )
            return output
        use_req_pt = getattr(self, "mla_uses_request_page_table", False)
        if getattr(self, "mla_fuses_mxfp8_wo", False):
            wo_scratch = self.output_projection.allocate_scratch(query.device)
            self.attention(
                query[sl], indices.window_indices[sl], indices.window_lengths[sl],
                indexed=dcp_kv,
                indexed_indices=selected[sl] if self.ratio else None,
                indexed_lengths=geometry.index_lengths[sl] if self.ratio else None,
                page_table=None if (self.dcp_enabled or already_mapped) else ((metadata.page_table if use_req_pt else metadata.token_page_table[sl]) if self.ratio else None),
                window=window_cache,
                **({"request_ids": metadata.requests[sl].to(torch.int32).contiguous()} if (not self.dcp_enabled and self.ratio and use_req_pt and not already_mapped) else {}),
                **({"q_angles": layer_angles[sl]} if self.mla_fused_q_rope else {}),
                wo_scratch=wo_scratch,
                wo_handle=self.output_projection.plan.handle,
                inv_rope_angles=layer_angles[sl],
            )
            return self.output_projection.run_prequantized(wo_scratch, pad_rows=pad_rows)
        attended = self.attention(
            query[sl], indices.window_indices[sl], indices.window_lengths[sl],
            indexed=dcp_kv,
            indexed_indices=selected[sl] if self.ratio else None,
            indexed_lengths=geometry.index_lengths[sl] if self.ratio else None,
            page_table=None if (self.dcp_enabled or already_mapped) else ((metadata.page_table if use_req_pt else metadata.token_page_table[sl]) if self.ratio else None),
            window=window_cache,
            **({"request_ids": metadata.requests[sl].to(torch.int32).contiguous()} if (not self.dcp_enabled and self.ratio and use_req_pt and not already_mapped) else {}),
            **({"q_angles": layer_angles[sl]} if self.mla_fused_q_rope else {}),
        )
        return self.output_projection(
            attended, positions=self.token_offsets[:h], cos_sin_cache=layer_angles[sl],
            **({} if pad_rows is None else {"pad_rows": pad_rows}),
        )

    def __call__(self, source, metadata, selection, *, indices=None, replay_start=None, window_cache=None,
                 mma_pads=None, pad_rows=None, after_q_b=None, qkv_encoded_bases=None,
                 prequant_qkv_bases=None, shard_inputs=None, dcp_recon_kv=None, dcp_recon_index=None,
                 committed_selected_out=None, committed_selected_capture=None,
                 committed_scores_out=None, committed_scores_capture=None):
        enc_bases = qkv_encoded_bases if qkv_encoded_bases is not None else prequant_qkv_bases
        output, records, selection, _ = self._run(
            source, metadata, selection, indices=indices, replay_start=replay_start,
            window_cache=window_cache, mma_pads=mma_pads, pad_rows=pad_rows,
            after_q_b=after_q_b, qkv_encoded_bases=enc_bases, shard_inputs=shard_inputs,
            dcp_recon_kv=dcp_recon_kv, dcp_recon_index=dcp_recon_index,
            committed_selected_out=committed_selected_out,
            committed_selected_capture=committed_selected_capture,
            committed_scores_out=committed_scores_out,
            committed_scores_capture=committed_scores_capture,
        )
        return output, records, selection

    def _run(self, source, metadata, selection, *, indices=None, replay_start=None, window_cache=None,
             mma_pads=None, pad_rows=None, after_q_b=None, qkv_encoded_bases=None,
             prequant_qkv_bases=None, shard_inputs=None, dcp_recon_kv=None, dcp_recon_index=None,
             committed_selected_out=None, committed_selected_capture=None,
             committed_scores_out=None, committed_scores_capture=None):
        if self.dcp_prefill_recon and dcp_recon_kv is None:
            raise ValueError("dcp_recon_kv must be provided when active-KV prefill reconstruction is enabled")
        if self.dcp_prefill_recon and self.dcp_index_recon is not None and dcp_recon_index is None:
            raise ValueError("dcp_recon_index must be provided when active-index prefill reconstruction is enabled")
        if prequant_qkv_bases is None:
            prequant_qkv_bases = qkv_encoded_bases
        m = metadata
        indices = (
            self.window_metadata(m, replay_start=replay_start)
            if self.owns_window_metadata else indices
        )
        if window_cache is None:
            if self.mode == "decode":
                window_cache = self.window
            else:
                staging_page_size = getattr(self, "staging_page_size", self.window_page_size)
                window_cache = torch.empty(
                    (m.starts.numel(), staging_page_size * 528), dtype=torch.uint8, device=source.device,
                )
        if self.mode == "prefill":
            gather_rows(self.window, m.state_rows, window_cache[:, : 128 * 528])

        def rank_rows(tensor):
            shard_rows = getattr(self, "shard_rows", None)
            if shard_rows is None:
                return tensor
            return torch.index_select(tensor, 0, shard_rows)

        def rank_page_table(table):
            shard_rows = getattr(self, "shard_rows", None)
            if shard_rows is None:
                return table
            return _slice_shard_page_table(table, shard_rows.shape[0], shard_rows)

        qkv = self.projections["qkv_a"]
        _is_qp = isinstance(QuantizedProjection, type) and isinstance(qkv, QuantizedProjection)
        qkv_prequantized = (
            prequant_qkv_bases is not None
            and _is_qp
            and getattr(qkv, "encoded_layout", None) is not None
        )
        if qkv_prequantized:
            qkv_encoded_bases = prequant_qkv_bases
        elif (
            _is_quantized_projection(qkv)
            and getattr(qkv, "encoded_layout", None) is not None
            and getattr(qkv, "quantizer_plan", None) is not None
        ):
            qkv_encoded_bases = dense_bases_with_pads(qkv.encoded_layout, source.device, mma_pads)
        else:
            qkv_encoded_bases = None
        encoded_bases = None
        angle_key = (bool(self.use_compressed_rope), 0)
        layer_angles = (
            shard_inputs.angles[angle_key]
            if shard_inputs is not None and angle_key in shard_inputs.angles
            else rank_rows(indices.angles[angle_key])
        )
        window_indices = (
            shard_inputs.window_indices
            if shard_inputs is not None
            else rank_rows(indices.window_indices)
        )
        window_lengths = (
            shard_inputs.window_lengths
            if shard_inputs is not None
            else rank_rows(indices.window_lengths)
        )
        page_table = (
            None
            if (not self.ratio and not self.dfly_indexed)
            else (
                shard_inputs.page_table
                if shard_inputs is not None and shard_inputs.page_table is not None
                else rank_page_table(m.token_page_table)
            )
        )
        kv_rotated = False
        swa_written = False
        if self.split_k_norm:
            write_qbf = bool(self.selectors and not self.index_query_uses_norm_quant)
            if self.fuse_window_writer and window_cache is not None:
                projected, query_low, window_values, encoded_bases = self.norm_quant.project_and_normalize(
                    qkv, source, qkv_encoded_bases, mma_pads=mma_pads,
                    angles=layer_angles, write_projected=False,
                    write_qbf=write_qbf, prequantized=qkv_prequantized,
                    swa_cache=window_cache, swa_slots=indices.window_slots,
                    swa_page_size=getattr(self, "staging_page_size", self.window_page_size), write_kv=False,
                )
                swa_written = True
            else:
                projected, query_low, window_values, encoded_bases = self.norm_quant.project_and_normalize(
                    qkv, source, qkv_encoded_bases, mma_pads=mma_pads,
                    angles=layer_angles, write_projected=False,
                    write_qbf=write_qbf, prequantized=qkv_prequantized,
                )
            kv_rotated = True
        else:
            if _is_quantized_projection(qkv):
                if qkv_prequantized and getattr(qkv, "quantizer_plan", None) is not None:
                    projected = qkv(source, encoded_bases=qkv_encoded_bases, prequantized=True)
                else:
                    projected = qkv(source, encoded_bases=qkv_encoded_bases)
            else:
                projected = qkv(source)
            if self.fused_qkv_norm_rope:
                query_low, window_values = _q_kv_norm_rope(
                    projected, self.q_norm_weight, self.kv_norm_weight, layer_angles, self.eps,
                )
                kv_rotated = True
            elif self.norm_quant is None:
                query_low = self.query_norm(projected[:, :1280])
                window_values = None
            elif getattr(self, "norm_quant_fused_kv_rope", False):
                query_low, window_values, encoded_bases = (
                    self.norm_quant(projected, cos=layer_angles[:, :32], sin=layer_angles[:, 32:])
                    if mma_pads is None
                    else self.norm_quant(projected, mma_pads=mma_pads,
                                         cos=layer_angles[:, :32], sin=layer_angles[:, 32:])
                )
                kv_rotated = True
            else:
                fuse_kv = bool(getattr(self.norm_quant, "fuse_kv_rope", False))
                if fuse_kv:
                    query_low, window_values, encoded_bases = (
                        self.norm_quant(projected, angles=layer_angles)
                        if mma_pads is None
                        else self.norm_quant(projected, mma_pads=mma_pads, angles=layer_angles)
                    )
                else:
                    query_low, window_values, encoded_bases = (
                        self.norm_quant(projected)
                        if mma_pads is None
                        else self.norm_quant(projected, mma_pads=mma_pads)
                    )
                kv_rotated = fuse_kv

        pending = None
        if self.concurrent_query is not None:
            aux_anchor = (
                projected
                if (not self.split_k_norm and not self.fused_qkv_norm_rope and self.norm_quant is None)
                else (window_cache if swa_written else window_values)
            )
            pending = self.concurrent_query.start(
                query_low, source, None if self.mla_fused_q_rope else layer_angles,
                index_angles=indices.angles[(True, 0)] if self.concurrent_query.has_indexer else None,
                encoded_bases=encoded_bases,
                anchors=(aux_anchor,),
            )

        side_runs_selector = bool(
            self.index_side is not None
            and getattr(self.index_side, "runs_selector", False)
            and self.ratio
            and selection[1] is not None
            and selection[2] is not None
        )
        side_selector_inputs = None
        if side_runs_selector:
            sel_geom = indices.compressed(self.ratio)
            side_selector_inputs = (
                m.token_page_table, sel_geom.lengths, sel_geom.active_width,
                selection[1], selection[2], m.page_table, m.query_start_loc,
            )
        side = None if self.index_side is None else self.index_side.start(
            source, query_low, indices.angles[(True, 0)],
            encoded_bases=encoded_bases,
            **({} if side_selector_inputs is None else {"selector_inputs": side_selector_inputs}),
        )

        if not kv_rotated:
            if self.window_norm is not None:
                window_values = self.window_norm(projected[:, 1280:])
            self.angles.apply(window_values, layer_angles)

        cr_window_gather = getattr(self, "cr_window_gather", None)
        if cr_window_gather is not None:
            win_anchors = (encoded_bases[0],) if encoded_bases is not None else (query_low,)
            pending_window = cr_window_gather.start(window_values, anchors=win_anchors)
            query = self._project_q_b_with_rope(query_low, layer_angles, encoded_bases=encoded_bases)
            window_values_full = cr_window_gather.finish(pending_window, query)
            if after_q_b is not None:
                after_q_b(query)
                after_q_b = None
        else:
            if self.concurrent_query is None:
                query = self._project_q_b_with_rope(query_low, layer_angles, encoded_bases=encoded_bases)
                if after_q_b is not None:
                    after_q_b(query)
                    after_q_b = None
            window_gather = getattr(self, "window_gather", None)
            window_values_full = window_values if window_gather is None else window_gather(window_values)

        tree_plan = (
            indices.tree_plan(self.ratio)
            if (self.ratio and getattr(indices, "tree_parents", None) is not None)
            else None
        )
        pending_tree_stage = None
        if (
            self.ratio
            and tree_plan is not None
            and self.global_kv is not None
            and getattr(self, "overlap_tree_stage", False)
            and bool(self.selectors)
        ):
            pending_tree_stage = self.global_kv.start_stage_tree(
                source,
                self.selectors[0],
                m,
                tree_plan,
                stream_handle=self._tree_stage_stream_handle,
                anchors=(window_cache if swa_written else window_values_full,),
            )

        defer_window_write = (
            not swa_written
            and not side_runs_selector
            and self.concurrent_query is None
            and side is not None
            and bool(self.ratio)
        )
        writer_has_history = (
            getattr(self.window_writer, "history", None) is not None
            if hasattr(self.window_writer, "history")
            else self.mode in ("verify", "draft")
        )
        if not swa_written and not defer_window_write:
            self.window_writer(
                window_values_full, indices.window_slots,
                history_rows=m.state_rows if writer_has_history else None,
                cache=window_cache,
            )

        dependency = query if (swa_written and side_runs_selector) else window_cache
        selected, candidates, candidate_counts = selection
        dcp_gathered_kv = (
            dcp_recon_kv
            if self.dcp_prefill_recon
            else (self.dcp_consumer_kv_view if (self.dcp_enabled and not self.dcp_tiled_mla) else None)
        )
        obs_selected = selected
        records = None
        joined_query = False
        index_lengths = None
        if self.ratio:
            geometry = indices.compressed(self.ratio)
            if tree_plan is not None:
                lengths = rank_rows(tree_plan.committed_lengths)
                index_lengths = rank_rows(tree_plan.merged_index_lengths)
            else:
                if (shard_inputs is not None
                        and isinstance(shard_inputs.compressed_lengths, dict)
                        and self.ratio in shard_inputs.compressed_lengths):
                    lengths = shard_inputs.compressed_lengths[self.ratio]
                elif shard_inputs is not None and isinstance(shard_inputs.compressed_lengths, torch.Tensor):
                    lengths = shard_inputs.compressed_lengths
                else:
                    lengths = rank_rows(geometry.lengths)
                if (shard_inputs is not None
                        and isinstance(shard_inputs.index_lengths, dict)
                        and self.ratio in shard_inputs.index_lengths):
                    index_lengths = shard_inputs.index_lengths[self.ratio]
                elif shard_inputs is not None and isinstance(shard_inputs.index_lengths, torch.Tensor):
                    index_lengths = shard_inputs.index_lengths
                else:
                    index_lengths = rank_rows(geometry.index_lengths)
            global_dep = None
            if self.global_kv is not None and pending_tree_stage is None:
                primary_selector = self.selectors[0] if self.selectors else None
                if tree_plan is not None:
                    records = self.global_kv.stage_tree(source, primary_selector, m, tree_plan)
                else:
                    kv_gates = None if side is None else self.index_side.gates(side)
                    records = self.global_kv(
                        source, primary_selector, m, geometry,
                        **({} if kv_gates is None else {"gates": kv_gates}),
                        angles=indices.angles[(True, self.ratio)],
                    )
                    if primary_selector is not None:
                        global_dep = primary_selector.cache
            if self.dcp_prefill_recon and self.dcp_latent_recon is not None:
                base_deps = tuple(d for d in (self.dcp_latent_cache, global_dep, dependency) if d is not None)
                recon_dep = self.dcp_latent_recon.reconstruct_full(
                    self.dcp_latent_cache,
                    m.page_table,
                    m.positions,
                    dcp_recon_kv,
                    dependencies=base_deps,
                )
                if self.dcp_index_recon is not None:
                    recon_dep = self.dcp_index_recon.reconstruct_full(
                        self.selectors[0].cache,
                        m.page_table,
                        m.positions,
                        dcp_recon_index,
                        dependencies=(recon_dep, self.selectors[0].cache),
                    )
                global_dep = recon_dep
            if self.selectors:
                is_producer = (
                    self.is_candidate_producer
                    if self.is_candidate_producer is not None
                    else (self.layer == self.candidate_source)
                )
                if side_runs_selector:
                    if (
                        after_q_b is not None
                        and self.concurrent_query is not None
                        and getattr(self, "dsa_mhc_early_start", False)
                        and getattr(after_q_b, "__name__", "") != "_finish_attn_hc_before_mla"
                    ):
                        after_q_b(query_low)
                        after_q_b = None
                    if self.dcp_enabled:
                        # Join ds41-index back to the main stream before DCP collectives.
                        local_sel, local_scores = self.index_side.finish_selected(side, dependency)
                        selected, candidates, candidate_counts, dcp_gathered_kv = self._dcp_merge_and_gather(
                            local_sel,
                            local_scores,
                            metadata=m,
                            local_lengths=lengths,
                            active_rows=(rank_rows(m.positions) >= 0).contiguous(),
                            is_producer=False,
                            candidates=candidates,
                            candidate_counts=candidate_counts,
                            gather_request_ids=rank_rows(m.requests).clamp(0, m.page_table.shape[0] - 1).to(torch.int32).contiguous(),
                            selected_out=selected,
                            dependencies=(local_sel,),
                        )
                        committed_scores = None
                    elif getattr(self.index_side, "emit_scores", False):
                        selected, committed_scores = self.index_side.finish_selected(side, dependency)
                    else:
                        selected = self.index_side.finish_selected(side, dependency)
                        committed_scores = None
                    if committed_selected_capture is not None:
                        committed_selected_capture.append(selected)
                    if committed_selected_out is not None:
                        committed_selected_out.copy_(selected)
                    if committed_scores is not None:
                        if committed_scores_capture is not None:
                            committed_scores_capture.append(committed_scores)
                        if committed_scores_out is not None:
                            committed_scores_out.copy_(committed_scores)
                    dependency = selected
                else:
                    quantized_list = None
                    if self.concurrent_query is not None and self.concurrent_query.has_indexer:
                        iq_flat, index_weights, quantized_list = self.concurrent_query.finish_indexer(
                            pending, window_cache, global_dependency=global_dep,
                        )
                        index_query = iq_flat.view(source.shape[0], 32, 128)
                    elif side is not None:
                        index_dep = (
                            (query if defer_window_write else window_cache)
                            if records is None
                            else (records[1] if records[1] is not None else records[0])
                        )
                        index_query, index_weights, quantized_list = self.index_side.finish(side, index_dep)
                    else:
                        index_layer_angles = (
                            shard_inputs.angles[(True, 0)]
                            if shard_inputs is not None and (True, 0) in shard_inputs.angles
                            else rank_rows(indices.angles[(True, 0)])
                        )
                        iq_bases = encoded_bases if self.index_query_uses_norm_quant else None
                        index_query = self._project_index_q_with_rope(
                            query_low, index_layer_angles, query_low.shape[0],
                            **({} if iq_bases is None else {"encoded_bases": iq_bases}),
                        )
                        index_weights = self.index_weight(source)

                    use_req_table = getattr(self, "use_request_page_table", False)
                    use_req_any = use_req_table and any(
                        getattr(sel, "uses_multiquery", False) for sel in self.selectors
                    )
                    selector_req_ids = (
                        (
                            shard_inputs.requests
                            if shard_inputs is not None and shard_inputs.requests is not None
                            else rank_rows(m.requests)
                        )[: source.shape[0]].clamp(0, m.page_table.shape[0] - 1).to(torch.int32).contiguous()
                        if use_req_any else None
                    )
                    if self.dcp_prefill_recon:
                        pages_sel = self._dcp_identity_page_table
                        lengths_sel = dcp_global_record_counts(rank_rows(m.positions), self.ratio)
                        active_sel = dcp_global_record_counts(m.positions, self.ratio).amax().view(1)
                    else:
                        pages_sel, lengths_sel = page_table, lengths
                        active_sel = geometry.active_width
                    step = self.indexer_query_rows
                    if quantized_list is None and len(self.selectors) > 1 and index_query.is_cuda:
                        iq_rows = index_query.shape[0]
                        q_mxfp4_all = torch.empty((iq_rows, 32, 64), dtype=torch.uint8, device=source.device)
                        q_scales_all = torch.empty((iq_rows, 32, 4), dtype=torch.uint8, device=source.device)
                        _index_quantize(index_query, q_mxfp4_all, q_scales_all, self.selectors[0].plan.handle)
                        quantized_list = tuple(
                            (
                                q_mxfp4_all[i * step : min(iq_rows, (i + 1) * step)],
                                q_scales_all[i * step : min(iq_rows, (i + 1) * step)],
                            )
                            for i in range(len(self.selectors))
                        )
                    if (
                        after_q_b is not None
                        and self.concurrent_query is not None
                        and getattr(self, "dsa_mhc_early_start", False)
                        and getattr(after_q_b, "__name__", "") != "_finish_attn_hc_before_mla"
                    ):
                        early_anchor = query if joined_query else index_query
                        after_q_b(early_anchor)
                        after_q_b = None

                    uses_cands = (
                        self.uses_candidates
                        if self.uses_candidates is not None
                        else (self.layer > self.candidate_source)
                    )
                    dcp_local_merge = bool(self.dcp_enabled and not self.dcp_prefill_recon)
                    if dcp_local_merge and is_producer and indices.force_newest_rows is None:
                        raise ValueError(
                            f"DeepSeek V4.1 DCP candidate-producer layer {self.layer} requires indices.force_newest_rows"
                        )
                    outputs, candidate_outputs, count_outputs = [], [], []
                    blk_idx_outputs, blk_sc_outputs = [], []
                    need_gkv_scores = bool(
                        (
                            tree_plan is not None
                            or getattr(self, "capture_output_scores", False)
                            or committed_scores_capture is not None
                            or committed_scores_out is not None
                        )
                        and source.is_cuda
                    )
                    score_outputs = [] if (dcp_local_merge or need_gkv_scores) else None
                    scratch_outputs = [] if (tree_plan is not None and source.is_cuda) else None
                    used_quantized = [] if tree_plan is not None else None
                    for ordinal, selector in enumerate(self.selectors):
                        first = ordinal * step
                        last = min(index_query.shape[0], first + step)
                        use_req = use_req_table and getattr(selector, "uses_multiquery", False)
                        sel_quant = None if quantized_list is None else quantized_list[ordinal]
                        if tree_plan is not None and source.is_cuda:
                            (
                                res_sel, res_scores, res_scratch, res_quant, res_cands, res_counts
                            ) = _run_selector_with_scores(
                                selector,
                                index_query[first:last],
                                index_weights[first:last],
                                m.page_table if use_req else pages_sel[first:last],
                                lengths_sel[first:last],
                                active_sel,
                                candidates=candidates[first:last] if uses_cands else None,
                                counts=candidate_counts[first:last] if uses_cands else None,
                                quantized=sel_quant,
                                request_ids=None if not use_req else selector_req_ids[first:last],
                                token_pages=pages_sel[first:last] if use_req else None,
                            )
                            outputs.append(res_sel)
                            score_outputs.append(res_scores)
                            scratch_outputs.append(res_scratch)
                            used_quantized.append(res_quant)
                            if is_producer:
                                candidate_outputs.append(res_cands)
                                count_outputs.append(res_counts)
                            continue
                        call_kw = {}
                        if dcp_local_merge and is_producer:
                            call_kw["force_newest_rows"] = rank_rows(indices.force_newest_rows)[first:last]
                        elif self.dcp_prefill_recon:
                            call_kw["cache"] = dcp_recon_index
                        if not dcp_local_merge and need_gkv_scores:
                            call_kw["output_scores"] = torch.empty(
                                (last - first, 512), dtype=torch.float32, device=source.device
                            )
                        sel_pages_chunk = (
                            pages_sel.expand(last - first, -1)
                            if self.dcp_prefill_recon
                            else (m.page_table if use_req else pages_sel[first:last])
                        )
                        result = selector(
                            index_query[first:last], index_weights[first:last],
                            sel_pages_chunk,
                            lengths_sel[first:last], active_sel,
                            candidates=candidates[first:last] if uses_cands else None,
                            counts=candidate_counts[first:last] if uses_cands else None,
                            quantized=sel_quant,
                            request_ids=None if (not use_req or self.dcp_prefill_recon) else selector_req_ids[first:last],
                            **call_kw,
                        )
                        if used_quantized is not None:
                            if sel_quant is not None:
                                used_quantized.append(sel_quant)
                            elif selector.arguments is not None:
                                used_quantized.append((selector.packed, selector.scales))
                        if dcp_local_merge and is_producer:
                            out_idx, out_sc, next_candidates, next_counts, blk_idx, blk_sc = result
                            outputs.append(out_idx)
                            score_outputs.append(out_sc)
                            candidate_outputs.append(next_candidates)
                            count_outputs.append(next_counts)
                            blk_idx_outputs.append(blk_idx)
                            blk_sc_outputs.append(blk_sc)
                        elif dcp_local_merge:
                            out_idx, out_sc = result
                            outputs.append(out_idx)
                            score_outputs.append(out_sc)
                        elif need_gkv_scores:
                            if is_producer:
                                result, res_scores, next_candidates, next_counts = result
                                candidate_outputs.append(next_candidates)
                                count_outputs.append(next_counts)
                            else:
                                result, res_scores = result
                            outputs.append(result)
                            score_outputs.append(res_scores)
                        elif is_producer:
                            result, next_candidates, next_counts = result
                            candidate_outputs.append(next_candidates)
                            count_outputs.append(next_counts)
                            outputs.append(result)
                        else:
                            outputs.append(result)
                    sel_dst_run = selected
                    selected = outputs[0] if len(outputs) == 1 else torch.cat(outputs, dim=0)
                    committed_scores = (
                        (score_outputs[0] if len(score_outputs) == 1 else torch.cat(score_outputs, dim=0))
                        if score_outputs
                        else None
                    )
                    if dcp_local_merge:
                        local_blk_idx = (
                            (blk_idx_outputs[0] if len(blk_idx_outputs) == 1 else torch.cat(blk_idx_outputs, dim=0))
                            if is_producer else None
                        )
                        local_blk_sc = (
                            (blk_sc_outputs[0] if len(blk_sc_outputs) == 1 else torch.cat(blk_sc_outputs, dim=0))
                            if is_producer else None
                        )
                        selected, candidates, candidate_counts, dcp_gathered_kv = self._dcp_merge_and_gather(
                            selected,
                            committed_scores,
                            metadata=m,
                            local_lengths=lengths_sel,
                            active_rows=(rank_rows(m.positions) >= 0).contiguous(),
                            is_producer=is_producer,
                            local_block_indices=local_blk_idx,
                            local_block_scores=local_blk_sc,
                            candidates=candidates,
                            candidate_counts=candidate_counts,
                            gather_request_ids=rank_rows(m.requests).clamp(0, m.page_table.shape[0] - 1).to(torch.int32).contiguous(),
                            selected_out=sel_dst_run,
                            dependencies=(selected,),
                        )
                    else:
                        if pending_tree_stage is not None:
                            records = self.global_kv.finish_stage_tree(pending_tree_stage, selected)
                            pending_tree_stage = None
                        if committed_selected_capture is not None:
                            is_functional = all(sel.arguments is None for sel in self.selectors)
                            committed_selected_capture.append(selected if is_functional else selected.clone())
                        if committed_selected_out is not None:
                            committed_selected_out.copy_(selected)
                        if committed_scores is not None:
                            if committed_scores_capture is not None:
                                is_functional = all(sel.arguments is None for sel in self.selectors)
                                committed_scores_capture.append(
                                    committed_scores if is_functional else committed_scores.clone()
                                )
                            if committed_scores_out is not None:
                                committed_scores_out.copy_(committed_scores)
                        anc_scores_ord = None
                        if tree_plan is not None:
                            merge_kw = {}
                            if used_quantized and len(used_quantized) == len(self.selectors):
                                q_mxfp4_all = (
                                    used_quantized[0][0]
                                    if len(used_quantized) == 1
                                    else torch.cat([q for q, _ in used_quantized], dim=0)
                                )
                                q_scales_all = (
                                    used_quantized[0][1]
                                    if len(used_quantized) == 1
                                    else torch.cat([s for _, s in used_quantized], dim=0)
                                )
                                if is_producer and committed_scores is not None:
                                    anc_scores_ord = torch.empty(
                                        (source.shape[0], int(tree_plan.max_anc)),
                                        dtype=torch.uint16,
                                        device=source.device,
                                    )
                                merge_kw = dict(
                                    q_mxfp4=q_mxfp4_all,
                                    q_scales=q_scales_all,
                                    index_weights=index_weights,
                                    index_k_cache=self.selectors[0].cache,
                                    committed_scores=committed_scores,
                                    anc_scores_ord_out=anc_scores_ord,
                                )
                            selected = _merge_tree_ancestors_into_selected(
                                selected,
                                m,
                                tree_parents=indices.tree_parents,
                                tree_plan=tree_plan,
                                **merge_kw,
                            )
                        if is_producer:
                            if (
                                tree_plan is not None
                                and source.is_cuda
                                and anc_scores_ord is not None
                                and scratch_outputs
                                and len(scratch_outputs) == len(self.selectors)
                            ):
                                pos_rows = rank_rows(m.positions).contiguous()
                                req_rows = rank_rows(m.requests).contiguous()
                                anc_cnt_rows = rank_rows(tree_plan.anc_counts).contiguous()
                                clen_rows = lengths.contiguous()
                                pt_c = m.page_table.contiguous()
                                iw_c = index_weights.contiguous()
                                page_size = PAGE_TOKENS // self.ratio
                                max_anc = int(tree_plan.max_anc)
                                for ordinal, selector in enumerate(self.selectors):
                                    first = ordinal * step
                                    last = min(source.shape[0], first + step)
                                    _pin_tree_candidates(
                                        candidate_outputs[ordinal],
                                        count_outputs[ordinal],
                                        scratch_outputs[ordinal],
                                        anc_scores_ord[first:last],
                                        pos_rows[first:last],
                                        req_rows[first:last],
                                        pt_c,
                                        clen_rows[first:last],
                                        anc_cnt_rows[first:last],
                                        used_quantized[ordinal][0],
                                        used_quantized[ordinal][1],
                                        iw_c[first:last],
                                        selector.cache,
                                        page_size,
                                        max_anc,
                                        selector.plan.handle,
                                    )
                            candidates = candidate_outputs[0] if len(candidate_outputs) == 1 else torch.cat(candidate_outputs, dim=0)
                            candidate_counts = count_outputs[0] if len(count_outputs) == 1 else torch.cat(count_outputs, dim=0)
                    dependency = selected
                obs_selected = selected
                if getattr(self, "dedup_map_indexed", False) and selected is not None and selected.is_cuda:
                    use_req_pt_r = getattr(self, "mla_uses_request_page_table", False)
                    map_pt_r = m.page_table if use_req_pt_r else page_table
                    map_req_r = (
                        (
                            shard_inputs.requests
                            if shard_inputs is not None and shard_inputs.requests is not None
                            else rank_rows(m.requests)
                        ).to(torch.int32).contiguous()
                        if use_req_pt_r else None
                    )
                    selected = self._map_indexed_once(selected, index_lengths, map_pt_r, map_req_r)
                    dependency = selected
            elif pending_tree_stage is not None:
                records = self.global_kv.finish_stage_tree(pending_tree_stage, window_cache)
                pending_tree_stage = None

        if self.concurrent_query is not None and not joined_query:
            query = self.concurrent_query.finish(pending, dependency).view(self.query_shape)
        if after_q_b is not None:
            after_q_b(query)
            after_q_b = None
        if defer_window_write:
            self.window_writer(
                window_values_full, indices.window_slots,
                history_rows=m.state_rows if writer_has_history else None,
                cache=window_cache,
            )

        use_req_pt = getattr(self, "mla_uses_request_page_table", False)
        already_mapped = bool(
            getattr(self, "dedup_map_indexed", False) and self.ratio and selected is not None and selected.is_cuda
        )
        split_swa_kw = (
            {"swa_history": self.window, "swa_history_rows": m.state_rows}
            if self.split_swa_h24
            else {}
        )
        wo_pf = getattr(self, "wo_l2_prefetch", None)
        if self.dfly_indexed:
            wo_pf_token = None if wo_pf is None else wo_pf.start(query)
            attended = self.attention(
                query, window_indices, window_lengths,
                indexed_indices=selected, indexed_lengths=candidates,
                page_table=page_table, window=window_cache,
                **({"q_angles": layer_angles} if self.mla_fused_q_rope else {}),
                **split_swa_kw,
            )
            if wo_pf_token is not None:
                wo_pf.finish(wo_pf_token, query, (attended,))
            output = self.output_projection(
                attended, positions=self.token_offsets, cos_sin_cache=layer_angles,
                **({} if pad_rows is None else {"pad_rows": pad_rows}),
            )
        elif getattr(self, "fused_mxfp8_wo", False) and not self.external_tail:
            attended, output = self._attend_and_project(
                query, window_indices, window_lengths,
                indexed=dcp_gathered_kv if self.dcp_enabled else None,
                indexed_indices=selected if self.ratio else None,
                indexed_lengths=index_lengths if self.ratio else None,
                page_table=None if (self.dcp_enabled or already_mapped) else (page_table if self.ratio else None),
                window=window_cache,
                positions=self.token_offsets,
                layer_angles=layer_angles,
            )
        elif getattr(self, "mla_fuses_mxfp8_wo", False) and not self.external_tail:
            wo_scratch = self.output_projection.allocate_scratch(query.device)
            wo_pf_token = None if wo_pf is None else wo_pf.start(query)
            self.attention(
                query, window_indices, window_lengths,
                indexed=dcp_gathered_kv if self.dcp_enabled else None,
                indexed_indices=selected if self.ratio else None,
                indexed_lengths=index_lengths if self.ratio else None,
                page_table=None if (self.dcp_enabled or already_mapped) else ((m.page_table if use_req_pt else page_table) if self.ratio else None),
                window=window_cache,
                **({"request_ids": m.requests.to(torch.int32).contiguous()} if (not self.dcp_enabled and self.ratio and use_req_pt and not already_mapped) else {}),
                **({"q_angles": layer_angles} if self.mla_fused_q_rope else {}),
                wo_scratch=wo_scratch,
                wo_handle=self.output_projection.plan.handle,
                inv_rope_angles=layer_angles,
            )
            if wo_pf_token is not None:
                wo_pf.finish(wo_pf_token, query, (wo_scratch,))
            attended = None
            output = self.output_projection.run_prequantized(wo_scratch, pad_rows=pad_rows)
        else:
            wo_pf_token = None if (wo_pf is None or self.external_tail) else wo_pf.start(query)
            if self.dcp_enabled and self.dcp_tiled_mla:
                tiled_deps = (candidates, candidate_counts) if (candidates is not None and candidate_counts is not None) else ()
                attended = self._dcp_run_tiled_mla(
                    query,
                    window_indices,
                    window_lengths,
                    global_selected=selected,
                    idx_len=index_lengths,
                    metadata=m,
                    window_cache=window_cache,
                    layer_angles=layer_angles,
                    extra_deps=tiled_deps,
                )
            elif self.dcp_enabled:
                attended = self.attention(
                    query, window_indices, window_lengths,
                    indexed=dcp_gathered_kv,
                    indexed_indices=selected,
                    indexed_lengths=index_lengths,
                    page_table=None,
                    window=window_cache,
                    **({"q_angles": layer_angles} if self.mla_fused_q_rope else {}),
                    **split_swa_kw,
                )
            else:
                attended = self.attention(
                    query, window_indices, window_lengths,
                    indexed_indices=selected if self.ratio else None,
                    indexed_lengths=index_lengths if self.ratio else None,
                    page_table=None if already_mapped else ((m.page_table if use_req_pt else page_table) if self.ratio else None),
                    window=window_cache,
                    **({"request_ids": m.requests.to(torch.int32).contiguous()} if (self.ratio and use_req_pt and not already_mapped) else {}),
                    **({"q_angles": layer_angles} if self.mla_fused_q_rope else {}),
                    **split_swa_kw,
                )
            if self.external_tail:
                record = window_cache, records
                if self.mode == "prefill":
                    self.commit(m.lengths, record, m)
                observations = dict(
                    projected=projected, query_low=query_low, query=query,
                    window_values=window_values, qkv_encoded_bases=qkv_encoded_bases,
                    query_encoded_bases=encoded_bases, selected=obs_selected, attended=attended,
                )
                return attended, record, (selected, candidates, candidate_counts), observations
            if wo_pf_token is not None:
                wo_pf.finish(wo_pf_token, query, (attended,))
            output = self.output_projection(
                attended, positions=self.token_offsets, cos_sin_cache=layer_angles,
                **({} if pad_rows is None else {"pad_rows": pad_rows}),
            )
        record = window_cache, records
        if self.mode == "prefill":
            self.commit(m.lengths, record, m)
        observations = dict(
            projected=projected, query_low=query_low, query=query,
            window_values=window_values, qkv_encoded_bases=qkv_encoded_bases,
            query_encoded_bases=encoded_bases, selected=obs_selected, attended=attended, output=output,
        )
        return output, record, (selected, candidates, candidate_counts), observations

    def commit(self, counts, records, metadata, *, accepted_path=None):
        window_cache, _ = records
        if accepted_path is not None:
            if (
                accepted_path.ndim != 2
                or accepted_path.shape[0] != metadata.starts.numel()
                or accepted_path.shape[1] <= 0
            ):
                raise ValueError(
                    f"accepted_path must have shape [{metadata.starts.numel()}, path_width] "
                    f"with path_width > 0, got {tuple(accepted_path.shape)}"
                )
            if window_cache.ndim != 2 or int(window_cache.shape[1]) % 528 != 0:
                raise ValueError(
                    f"window_cache must have shape [rows, slots * 528], got {tuple(window_cache.shape)}"
                )
            token_capacity = int(window_cache.shape[1]) // 528 - 128
            if token_capacity <= 0:
                raise ValueError(
                    "window_cache must hold a 128-token history prefix plus at least one staged token "
                    f"(528 bytes/token), got shape {tuple(window_cache.shape)}"
                )
            path_c = accepted_path.contiguous()
            path_width = int(path_c.shape[1])
            grid = (min(path_width, 128), metadata.starts.numel())
            torch.library.wrap_triton(_commit_window_path)[grid](
                window_cache, self.window, metadata.state_rows, metadata.starts, counts, path_c,
                self.window.stride(0), window_cache.stride(0), path_c.stride(0),
                path_width, token_capacity, int(self.window.shape[0]), 1024,
            )
        else:
            torch.library.wrap_triton(_commit_window)[(128, metadata.starts.numel())](
                window_cache, self.window, metadata.state_rows, metadata.starts, counts,
                self.window.stride(0), window_cache.stride(0), 1024,
            )
        self.commit_pending(counts, records, metadata, accepted_path=accepted_path)

    def commit_pending(self, counts, records, metadata, *, accepted_path=None):
        if self.mode == "verify" and self.global_kv is not None:
            if accepted_path is not None:
                primary_selector = self.selectors[0] if self.selectors else None
                self.global_kv.commit_tree_path(counts, records[1], primary_selector, metadata, accepted_path)
            else:
                self.global_kv.compressor.commit(counts, records[1], metadata)
