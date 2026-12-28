# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Batched multi-layer and single-layer tree global-KV commit kernels."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import triton
import triton.language as tl

_PAGE_TOKENS = 128
_LATENT_RECORD_BYTES = 288
_INDEX_RECORD_BYTES = 68


@dataclass(frozen=True)
class _TreeStageRecord:
    """Transient tensors retained from tree global-KV staging for deferred path commit."""

    values: torch.Tensor
    gates: torch.Tensor | None
    stage_physical_slots: torch.Tensor


def _validate_layer_inputs(
    latent_cache: torch.Tensor,
    stage_physical_slots: torch.Tensor,
    *,
    ratio: int,
    indexer_cache: torch.Tensor | None,
    has_pending: bool,
    values: torch.Tensor | None,
    gates: torch.Tensor | None,
    pending_views: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None,
) -> tuple[str | None, int, int]:
    """Validate layout, inner strides, and ratio geometry for one tree global-KV layer.

    Returns ``(error_message_or_None, max_tok, pending_width)``.
    """
    if isinstance(ratio, bool) or not isinstance(ratio, int) or ratio not in (1, 2):
        return f"tree global-KV commit requires ratio in (1, 2), got {ratio!r}", 0, 0
    rec_per_page = _PAGE_TOKENS // ratio
    expected_lat_bytes = rec_per_page * _LATENT_RECORD_BYTES
    expected_idx_bytes = rec_per_page * _INDEX_RECORD_BYTES
    if (
        not isinstance(latent_cache, torch.Tensor)
        or not latent_cache.is_cuda
        or latent_cache.ndim != 2
        or latent_cache.dtype != torch.uint8
        or int(latent_cache.shape[1]) != expected_lat_bytes
        or int(latent_cache.stride(1)) != 1
        or int(latent_cache.stride(0)) % 4 != 0
    ):
        return (
            f"latent_cache must be CUDA 2D uint8 with width {expected_lat_bytes}, "
            f"unit inner stride, and 4-byte aligned row stride",
            0,
            0,
        )
    dev = latent_cache.device
    if indexer_cache is not None:
        if (
            not isinstance(indexer_cache, torch.Tensor)
            or not indexer_cache.is_cuda
            or indexer_cache.device != dev
            or indexer_cache.ndim != 2
            or indexer_cache.dtype != torch.uint8
            or int(indexer_cache.shape[0]) != int(latent_cache.shape[0])
            or int(indexer_cache.shape[1]) != expected_idx_bytes
            or int(indexer_cache.stride(1)) != 1
            or int(indexer_cache.stride(0)) % 4 != 0
        ):
            return (
                f"indexer_cache must be CUDA 2D uint8 matching latent_cache pages with width {expected_idx_bytes}, "
                f"unit inner stride, and 4-byte aligned row stride",
                0,
                0,
            )
    if (
        not isinstance(stage_physical_slots, torch.Tensor)
        or not stage_physical_slots.is_cuda
        or stage_physical_slots.device != dev
        or stage_physical_slots.ndim != 1
        or int(stage_physical_slots.numel()) <= 0
    ):
        return "stage_physical_slots must be a non-empty 1D CUDA tensor on the cache device", 0, 0
    stage_tokens = int(stage_physical_slots.numel())
    if not has_pending:
        return None, stage_tokens - 1, 0
    if values is None or gates is None or pending_views is None or len(pending_views) != 3:
        return "ratio=2 pending commit requires values, gates, and (dpv, dpg, dpp) pending_views", 0, 0
    dpv, dpg, dpp = pending_views
    for name, tensor in (("values", values), ("gates", gates), ("dpv", dpv), ("dpg", dpg)):
        if (
            not isinstance(tensor, torch.Tensor)
            or not tensor.is_cuda
            or tensor.device != dev
            or tensor.ndim != 2
            or int(tensor.stride(1)) != 1
        ):
            return f"{name} must be a 2D CUDA tensor with unit inner stride on the cache device", 0, 0
    if tuple(values.shape) != tuple(gates.shape):
        return f"values {tuple(values.shape)} and gates {tuple(gates.shape)} shapes must match", 0, 0
    val_tokens = int(values.shape[0])
    pending_width = int(values.shape[1])
    if val_tokens <= 0 or pending_width <= 0:
        return f"values and gates must be non-empty, got {tuple(values.shape)}", 0, 0
    if int(dpv.shape[1]) != pending_width or int(dpg.shape[1]) != pending_width:
        return (
            f"pending destination widths ({int(dpv.shape[1])}, {int(dpg.shape[1])}) "
            f"must match values width ({pending_width})",
            0,
            0,
        )
    if int(dpv.shape[0]) != int(dpg.shape[0]):
        return f"dpv rows ({int(dpv.shape[0])}) must match dpg rows ({int(dpg.shape[0])})", 0, 0
    if (
        not isinstance(dpp, torch.Tensor)
        or not dpp.is_cuda
        or dpp.device != dev
        or dpp.ndim not in (1, 2)
        or (dpp.ndim == 2 and int(dpp.shape[1]) != 1)
        or int(dpp.shape[0]) != int(dpv.shape[0])
    ):
        return "pending position tensor must be 1D or [slots, 1] CUDA tensor matching dpv rows", 0, 0
    return None, min(stage_tokens, val_tokens) - 1, pending_width


@triton.jit
def _commit_tree_global_kv_one_layer(
    req,
    count,
    state_row,
    q_beg,
    start,
    LatentCacheI32,
    IndexCacheI32,
    StagePhysSlots,
    AcceptedPath,
    PageTable,
    Values,
    Gates,
    DestPendingValues,
    DestPendingGates,
    DestPendingPosition,
    NUM_PAGES,
    LAT_STRIDE_I32: tl.constexpr,
    IDX_STRIDE_I32: tl.constexpr,
    PATH_STRIDE: tl.constexpr,
    PT_STRIDE: tl.constexpr,
    VAL_STRIDE: tl.constexpr,
    GATE_STRIDE: tl.constexpr,
    DPV_STRIDE: tl.constexpr,
    DPG_STRIDE: tl.constexpr,
    DPP_STRIDE: tl.constexpr,
    MAX_PATH: tl.constexpr,
    MAX_BLOCKS: tl.constexpr,
    MAX_TOK: tl.constexpr,
    RATIO: tl.constexpr,
    HAS_INDEXER: tl.constexpr,
    HAS_PENDING: tl.constexpr,
    PENDING_WIDTH: tl.constexpr = 512,
    PENDING_BLOCK: tl.constexpr = 512,
):
    rec_per_page: tl.constexpr = 128 // RATIO
    idx_scale_off_i32: tl.constexpr = rec_per_page * 16

    lat_offs = tl.arange(0, 128)
    lat_mask = lat_offs < 72
    idx_offs = tl.arange(0, 16)

    for step in tl.range(0, MAX_PATH, num_stages=1):
        if step < count:
            pos = start + step
            emits = (RATIO == 1) | ((pos & 1) == 1)
            if emits:
                local_node = tl.load(AcceptedPath + req * PATH_STRIDE + step).to(tl.int64)
                src_tok = q_beg + local_node
                valid_src = (local_node >= 0) & (src_tok >= 0) & (src_tok <= MAX_TOK)
                safe_src_tok = tl.where(valid_src, src_tok, 0)
                src_slot = tl.load(StagePhysSlots + safe_src_tok, mask=valid_src, other=-1).to(tl.int64)
                logical_page = pos // 128
                valid_page = (pos >= 0) & (logical_page < MAX_BLOCKS)
                safe_page = tl.where(valid_page, logical_page, 0)
                dst_page = tl.load(PageTable + req * PT_STRIDE + safe_page, mask=valid_page, other=-1).to(tl.int64)
                dst_off = (pos % 128) // RATIO
                dst_valid = valid_page & (dst_page >= 0) & (dst_page < NUM_PAGES)
                dst_slot = tl.where(dst_valid, dst_page * rec_per_page + dst_off, -1)
                src_page = src_slot // rec_per_page
                src_valid = (src_slot >= 0) & (src_page >= 0) & (src_page < NUM_PAGES)
                if src_valid & (dst_slot >= 0) & (src_slot != dst_slot):
                    src_off = src_slot - src_page * rec_per_page
                    lat_vals = tl.load(
                        LatentCacheI32 + src_page * LAT_STRIDE_I32 + src_off * 72 + lat_offs,
                        mask=lat_mask,
                        other=0,
                    )
                    tl.store(
                        LatentCacheI32 + dst_page * LAT_STRIDE_I32 + dst_off * 72 + lat_offs,
                        lat_vals,
                        mask=lat_mask,
                    )
                    if HAS_INDEXER:
                        idx_vals = tl.load(
                            IndexCacheI32 + src_page * IDX_STRIDE_I32 + src_off * 16 + idx_offs
                        )
                        tl.store(
                            IndexCacheI32 + dst_page * IDX_STRIDE_I32 + dst_off * 16 + idx_offs,
                            idx_vals,
                        )
                        idx_scale = tl.load(
                            IndexCacheI32 + src_page * IDX_STRIDE_I32 + idx_scale_off_i32 + src_off
                        )
                        tl.store(
                            IndexCacheI32 + dst_page * IDX_STRIDE_I32 + idx_scale_off_i32 + dst_off,
                            idx_scale,
                        )

    if HAS_PENDING:
        last_step = tl.minimum(tl.maximum(count - 1, 0), MAX_PATH - 1)
        last_pos = start + last_step
        is_even = (last_pos & 1) == 0
        last_node = tl.load(AcceptedPath + req * PATH_STRIDE + last_step).to(tl.int64)
        src_tok = q_beg + last_node
        valid_last = (last_pos >= 0) & is_even & (last_node >= 0) & (src_tok >= 0) & (src_tok <= MAX_TOK)
        tl.store(DestPendingPosition + state_row * DPP_STRIDE, tl.where(valid_last, last_pos, -1))
        if valid_last:
            for col_off in tl.static_range(0, PENDING_WIDTH, PENDING_BLOCK):
                cols = col_off + tl.arange(0, PENDING_BLOCK)
                cm = cols < PENDING_WIDTH
                tl.store(
                    DestPendingValues + state_row * DPV_STRIDE + cols,
                    tl.load(Values + src_tok * VAL_STRIDE + cols, mask=cm, other=0.0),
                    mask=cm,
                )
                tl.store(
                    DestPendingGates + state_row * DPG_STRIDE + cols,
                    tl.load(Gates + src_tok * GATE_STRIDE + cols, mask=cm, other=0.0),
                    mask=cm,
                )


@triton.jit
def _commit_tree_global_kv_kernel(
    LatentCacheI32,
    IndexCacheI32,
    StagePhysSlots,
    QueryStartLoc,
    Starts,
    StateRows,
    Counts,
    AcceptedPath,
    PageTable,
    Values,
    Gates,
    DestPendingValues,
    DestPendingGates,
    DestPendingPosition,
    NUM_PAGES,
    LAT_STRIDE_I32: tl.constexpr,
    IDX_STRIDE_I32: tl.constexpr,
    PATH_STRIDE: tl.constexpr,
    PT_STRIDE: tl.constexpr,
    VAL_STRIDE: tl.constexpr,
    GATE_STRIDE: tl.constexpr,
    DPV_STRIDE: tl.constexpr,
    DPG_STRIDE: tl.constexpr,
    DPP_STRIDE: tl.constexpr,
    MAX_PATH: tl.constexpr,
    MAX_BLOCKS: tl.constexpr,
    MAX_TOK: tl.constexpr,
    RATIO: tl.constexpr,
    HAS_INDEXER: tl.constexpr,
    HAS_PENDING: tl.constexpr,
    PENDING_WIDTH: tl.constexpr = 512,
    PENDING_BLOCK: tl.constexpr = 512,
):
    """Copy accepted emitting records from staged slots to canonical pages and update ratio=2 carry."""
    req = tl.program_id(0).to(tl.int64)
    count = tl.load(Counts + req).to(tl.int64)
    state_row = tl.load(StateRows + req).to(tl.int64)
    if (count <= 0) | (state_row <= 0):
        return
    q_beg = tl.load(QueryStartLoc + req).to(tl.int64)
    start = tl.load(Starts + req).to(tl.int64)
    _commit_tree_global_kv_one_layer(
        req,
        count,
        state_row,
        q_beg,
        start,
        LatentCacheI32,
        IndexCacheI32,
        StagePhysSlots,
        AcceptedPath,
        PageTable,
        Values,
        Gates,
        DestPendingValues,
        DestPendingGates,
        DestPendingPosition,
        NUM_PAGES,
        LAT_STRIDE_I32,
        IDX_STRIDE_I32,
        PATH_STRIDE,
        PT_STRIDE,
        VAL_STRIDE,
        GATE_STRIDE,
        DPV_STRIDE,
        DPG_STRIDE,
        DPP_STRIDE,
        MAX_PATH,
        MAX_BLOCKS,
        MAX_TOK,
        RATIO,
        HAS_INDEXER,
        HAS_PENDING,
        PENDING_WIDTH,
        PENDING_BLOCK,
    )


@triton.jit
def _commit_tree_global_kv_batched6_kernel(
    Lat0, Idx0, Slots0, Val0, Gate0, Dpv0, Dpg0, Dpp0,
    Lat1, Idx1, Slots1, Val1, Gate1, Dpv1, Dpg1, Dpp1,
    Lat2, Idx2, Slots2, Val2, Gate2, Dpv2, Dpg2, Dpp2,
    Lat3, Idx3, Slots3,
    Lat4, Idx4, Slots4,
    Lat5, Idx5, Slots5,
    QueryStartLoc,
    Starts,
    StateRows,
    Counts,
    AcceptedPath,
    PageTable,
    NUM_PAGES_R2,
    NUM_PAGES_R1,
    LAT_STRIDE_R2: tl.constexpr,
    IDX_STRIDE_R2: tl.constexpr,
    LAT_STRIDE_R1: tl.constexpr,
    IDX_STRIDE_R1: tl.constexpr,
    PATH_STRIDE: tl.constexpr,
    PT_STRIDE: tl.constexpr,
    VAL_STRIDE: tl.constexpr,
    GATE_STRIDE: tl.constexpr,
    DPV_STRIDE: tl.constexpr,
    DPG_STRIDE: tl.constexpr,
    DPP_STRIDE: tl.constexpr,
    MAX_PATH: tl.constexpr,
    MAX_BLOCKS: tl.constexpr,
    MAX_TOK: tl.constexpr,
    HAS_IDX0: tl.constexpr,
    HAS_IDX1: tl.constexpr,
    HAS_IDX2: tl.constexpr,
    HAS_IDX3: tl.constexpr,
    HAS_IDX4: tl.constexpr,
    HAS_IDX5: tl.constexpr,
    PENDING_WIDTH: tl.constexpr = 512,
    PENDING_BLOCK: tl.constexpr = 512,
):
    """Batched 6-layer tree global KV commit (3 ratio-2 layers + 3 ratio-1 layers in one (B, 6) launch)."""
    req = tl.program_id(0).to(tl.int64)
    layer_idx = tl.program_id(1)
    count = tl.load(Counts + req).to(tl.int64)
    state_row = tl.load(StateRows + req).to(tl.int64)
    if (count <= 0) | (state_row <= 0):
        return
    q_beg = tl.load(QueryStartLoc + req).to(tl.int64)
    start = tl.load(Starts + req).to(tl.int64)
    if layer_idx == 0:
        _commit_tree_global_kv_one_layer(
            req, count, state_row, q_beg, start,
            Lat0, Idx0, Slots0, AcceptedPath, PageTable, Val0, Gate0, Dpv0, Dpg0, Dpp0,
            NUM_PAGES_R2,
            LAT_STRIDE_R2, IDX_STRIDE_R2, PATH_STRIDE, PT_STRIDE,
            VAL_STRIDE, GATE_STRIDE, DPV_STRIDE, DPG_STRIDE, DPP_STRIDE,
            MAX_PATH, MAX_BLOCKS, MAX_TOK, 2, HAS_IDX0, True,
            PENDING_WIDTH, PENDING_BLOCK,
        )
    elif layer_idx == 1:
        _commit_tree_global_kv_one_layer(
            req, count, state_row, q_beg, start,
            Lat1, Idx1, Slots1, AcceptedPath, PageTable, Val1, Gate1, Dpv1, Dpg1, Dpp1,
            NUM_PAGES_R2,
            LAT_STRIDE_R2, IDX_STRIDE_R2, PATH_STRIDE, PT_STRIDE,
            VAL_STRIDE, GATE_STRIDE, DPV_STRIDE, DPG_STRIDE, DPP_STRIDE,
            MAX_PATH, MAX_BLOCKS, MAX_TOK, 2, HAS_IDX1, True,
            PENDING_WIDTH, PENDING_BLOCK,
        )
    elif layer_idx == 2:
        _commit_tree_global_kv_one_layer(
            req, count, state_row, q_beg, start,
            Lat2, Idx2, Slots2, AcceptedPath, PageTable, Val2, Gate2, Dpv2, Dpg2, Dpp2,
            NUM_PAGES_R2,
            LAT_STRIDE_R2, IDX_STRIDE_R2, PATH_STRIDE, PT_STRIDE,
            VAL_STRIDE, GATE_STRIDE, DPV_STRIDE, DPG_STRIDE, DPP_STRIDE,
            MAX_PATH, MAX_BLOCKS, MAX_TOK, 2, HAS_IDX2, True,
            PENDING_WIDTH, PENDING_BLOCK,
        )
    elif layer_idx == 3:
        _commit_tree_global_kv_one_layer(
            req, count, state_row, q_beg, start,
            Lat3, Idx3, Slots3, AcceptedPath, PageTable, Val0, Gate0, Dpv0, Dpg0, Dpp0,
            NUM_PAGES_R1,
            LAT_STRIDE_R1, IDX_STRIDE_R1, PATH_STRIDE, PT_STRIDE,
            VAL_STRIDE, GATE_STRIDE, DPV_STRIDE, DPG_STRIDE, DPP_STRIDE,
            MAX_PATH, MAX_BLOCKS, MAX_TOK, 1, HAS_IDX3, False,
            PENDING_WIDTH, PENDING_BLOCK,
        )
    elif layer_idx == 4:
        _commit_tree_global_kv_one_layer(
            req, count, state_row, q_beg, start,
            Lat4, Idx4, Slots4, AcceptedPath, PageTable, Val0, Gate0, Dpv0, Dpg0, Dpp0,
            NUM_PAGES_R1,
            LAT_STRIDE_R1, IDX_STRIDE_R1, PATH_STRIDE, PT_STRIDE,
            VAL_STRIDE, GATE_STRIDE, DPV_STRIDE, DPG_STRIDE, DPP_STRIDE,
            MAX_PATH, MAX_BLOCKS, MAX_TOK, 1, HAS_IDX4, False,
            PENDING_WIDTH, PENDING_BLOCK,
        )
    else:
        _commit_tree_global_kv_one_layer(
            req, count, state_row, q_beg, start,
            Lat5, Idx5, Slots5, AcceptedPath, PageTable, Val0, Gate0, Dpv0, Dpg0, Dpp0,
            NUM_PAGES_R1,
            LAT_STRIDE_R1, IDX_STRIDE_R1, PATH_STRIDE, PT_STRIDE,
            VAL_STRIDE, GATE_STRIDE, DPV_STRIDE, DPG_STRIDE, DPP_STRIDE,
            MAX_PATH, MAX_BLOCKS, MAX_TOK, 1, HAS_IDX5, False,
            PENDING_WIDTH, PENDING_BLOCK,
        )


def commit_tree_global_kv_batched6(r2_entries, r1_entries, counts, metadata, accepted_path) -> bool:
    """Commit 3 ratio-2 and 3 ratio-1 staged tree global KV layers in one (B, 6) Triton launch.

    Returns True when all 6 layers satisfied batched preconditions and launched, or False to
    let the caller fall back to per-layer ``commit_tree_path`` calls.
    """
    if (
        len(r2_entries) != 3
        or len(r1_entries) != 3
        or metadata is None
        or accepted_path is None
        or not isinstance(counts, torch.Tensor)
        or not counts.is_cuda
        or not isinstance(accepted_path, torch.Tensor)
        or not accepted_path.is_cuda
        or accepted_path.ndim != 2
        or int(accepted_path.shape[1]) <= 0
    ):
        return False
    pt_raw = getattr(metadata, "page_table", None)
    if not isinstance(pt_raw, torch.Tensor) or not pt_raw.is_cuda or pt_raw.ndim != 2 or int(pt_raw.shape[1]) <= 0:
        return False

    r2_args = []
    r2_num_pages = None
    r2_lat_stride = None
    r2_idx_stride = None
    r2_val_stride = None
    r2_gate_stride = None
    r2_dpv_stride = None
    r2_dpg_stride = None
    r2_dpp_stride = None
    r2_max_tok = None
    r2_pending_width = None
    r2_has_idx = []

    for gkv, record, indexer in r2_entries:
        if not isinstance(record, _TreeStageRecord) or getattr(gkv, "ratio", None) != 2 or record.gates is None:
            return False
        lat_cache = gkv.writer.cache
        has_idx = indexer is not None
        idx_cache = indexer.cache if has_idx else None
        pviews = gkv.compressor._resolve_pending_views()
        err, max_tok, pending_width = _validate_layer_inputs(
            lat_cache,
            record.stage_physical_slots,
            ratio=2,
            indexer_cache=idx_cache,
            has_pending=True,
            values=record.values,
            gates=record.gates,
            pending_views=pviews,
        )
        if err is not None:
            return False
        lat_i32 = lat_cache.view(torch.int32)
        idx_i32 = (
            idx_cache.view(torch.int32)
            if has_idx
            else torch.empty((1,), dtype=torch.int32, device=lat_cache.device)
        )
        dpv, dpg, dpp = pviews
        vals = record.values
        gates = record.gates
        num_pages = int(lat_cache.shape[0])
        if r2_lat_stride is None:
            r2_num_pages = num_pages
            r2_lat_stride = lat_i32.stride(0)
            r2_val_stride = vals.stride(0)
            r2_gate_stride = gates.stride(0)
            r2_dpv_stride = dpv.stride(0)
            r2_dpg_stride = dpg.stride(0)
            r2_dpp_stride = dpp.stride(0)
            r2_max_tok = max_tok
            r2_pending_width = pending_width
        elif (
            num_pages != r2_num_pages
            or lat_i32.stride(0) != r2_lat_stride
            or vals.stride(0) != r2_val_stride
            or gates.stride(0) != r2_gate_stride
            or dpv.stride(0) != r2_dpv_stride
            or dpg.stride(0) != r2_dpg_stride
            or dpp.stride(0) != r2_dpp_stride
            or max_tok != r2_max_tok
            or pending_width != r2_pending_width
        ):
            return False
        if has_idx:
            if r2_idx_stride is None:
                r2_idx_stride = idx_i32.stride(0)
            elif idx_i32.stride(0) != r2_idx_stride:
                return False
        r2_has_idx.append(has_idx)
        r2_args.extend((lat_i32, idx_i32, record.stage_physical_slots.contiguous(), vals, gates, dpv, dpg, dpp))

    r1_args = []
    r1_num_pages = None
    r1_lat_stride = None
    r1_idx_stride = None
    r1_has_idx = []
    for gkv, record, indexer in r1_entries:
        if not isinstance(record, _TreeStageRecord) or getattr(gkv, "ratio", None) != 1:
            return False
        lat_cache = gkv.writer.cache
        has_idx = indexer is not None
        idx_cache = indexer.cache if has_idx else None
        err, max_tok, _ = _validate_layer_inputs(
            lat_cache,
            record.stage_physical_slots,
            ratio=1,
            indexer_cache=idx_cache,
            has_pending=False,
            values=None,
            gates=None,
            pending_views=None,
        )
        if err is not None or max_tok != r2_max_tok:
            return False
        lat_i32 = lat_cache.view(torch.int32)
        idx_i32 = (
            idx_cache.view(torch.int32)
            if has_idx
            else torch.empty((1,), dtype=torch.int32, device=lat_cache.device)
        )
        num_pages = int(lat_cache.shape[0])
        if r1_lat_stride is None:
            r1_num_pages = num_pages
            r1_lat_stride = lat_i32.stride(0)
        elif num_pages != r1_num_pages or lat_i32.stride(0) != r1_lat_stride:
            return False
        if has_idx:
            if r1_idx_stride is None:
                r1_idx_stride = idx_i32.stride(0)
            elif idx_i32.stride(0) != r1_idx_stride:
                return False
        r1_has_idx.append(has_idx)
        r1_args.extend((lat_i32, idx_i32, record.stage_physical_slots.contiguous()))

    m = metadata
    path_c = accepted_path.contiguous()
    pt = pt_raw.contiguous()
    rows = int(m.starts.numel())
    max_path = int(path_c.shape[1])
    pending_block = min(512, max(16, triton.next_power_of_2(r2_pending_width)))
    torch.library.wrap_triton(_commit_tree_global_kv_batched6_kernel)[(rows, 6)](
        *r2_args,
        *r1_args,
        m.query_start_loc.contiguous(),
        m.starts.contiguous(),
        m.state_rows.contiguous(),
        counts.contiguous(),
        path_c,
        pt,
        r2_num_pages,
        r1_num_pages,
        LAT_STRIDE_R2=r2_lat_stride,
        IDX_STRIDE_R2=r2_lat_stride if r2_idx_stride is None else r2_idx_stride,
        LAT_STRIDE_R1=r1_lat_stride,
        IDX_STRIDE_R1=r1_lat_stride if r1_idx_stride is None else r1_idx_stride,
        PATH_STRIDE=path_c.stride(0),
        PT_STRIDE=pt.stride(0),
        VAL_STRIDE=r2_val_stride,
        GATE_STRIDE=r2_gate_stride,
        DPV_STRIDE=r2_dpv_stride,
        DPG_STRIDE=r2_dpg_stride,
        DPP_STRIDE=r2_dpp_stride,
        MAX_PATH=max_path,
        MAX_BLOCKS=int(pt.shape[1]),
        MAX_TOK=r2_max_tok,
        HAS_IDX0=r2_has_idx[0],
        HAS_IDX1=r2_has_idx[1],
        HAS_IDX2=r2_has_idx[2],
        HAS_IDX3=r1_has_idx[0],
        HAS_IDX4=r1_has_idx[1],
        HAS_IDX5=r1_has_idx[2],
        PENDING_WIDTH=r2_pending_width,
        PENDING_BLOCK=pending_block,
        num_warps=4,
    )
    return True


def commit_tree_global_kv_layer(
    latent_cache: torch.Tensor,
    stage_physical_slots: torch.Tensor,
    counts: torch.Tensor,
    metadata,
    accepted_path: torch.Tensor,
    *,
    ratio: int,
    indexer_cache: torch.Tensor | None = None,
    values: torch.Tensor | None = None,
    gates: torch.Tensor | None = None,
    pending_views: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
) -> None:
    """Commit one layer's staged tree global-KV slots (and optional ratio-2 pending state) along ``accepted_path``."""
    has_pending = (
        not isinstance(ratio, bool)
        and isinstance(ratio, int)
        and ratio == 2
        and pending_views is not None
        and values is not None
        and gates is not None
    )
    err, max_tok, pending_width = _validate_layer_inputs(
        latent_cache,
        stage_physical_slots,
        ratio=ratio,
        indexer_cache=indexer_cache,
        has_pending=has_pending,
        values=values,
        gates=gates,
        pending_views=pending_views,
    )
    if err is not None:
        raise ValueError(err)
    if not isinstance(accepted_path, torch.Tensor) or accepted_path.ndim != 2 or int(accepted_path.shape[1]) <= 0:
        raise ValueError("accepted_path must be a non-empty 2D tensor")
    m = metadata
    pt_raw = m.page_table
    if not isinstance(pt_raw, torch.Tensor) or pt_raw.ndim != 2 or int(pt_raw.shape[1]) <= 0:
        raise ValueError("metadata.page_table must be a non-empty 2D tensor")

    lat_i32 = latent_cache.view(torch.int32)
    has_idx = indexer_cache is not None
    idx_i32 = (
        indexer_cache.view(torch.int32)
        if has_idx
        else torch.empty((1,), dtype=torch.int32, device=latent_cache.device)
    )
    if has_pending:
        dpv, dpg, dpp = pending_views
        vals = values
        g_t = gates
        pending_block = min(512, max(16, triton.next_power_of_2(pending_width)))
    else:
        vals = torch.empty((1,), dtype=torch.bfloat16, device=latent_cache.device)
        g_t = torch.empty((1,), dtype=torch.bfloat16, device=latent_cache.device)
        dpv = torch.empty((1,), dtype=torch.bfloat16, device=latent_cache.device)
        dpg = torch.empty((1,), dtype=torch.bfloat16, device=latent_cache.device)
        dpp = torch.empty((1,), dtype=torch.int64, device=latent_cache.device)
        pending_width = 512
        pending_block = 512
    path_c = accepted_path.contiguous()
    pt = pt_raw.contiguous()
    rows = int(m.starts.numel())
    torch.library.wrap_triton(_commit_tree_global_kv_kernel)[(rows,)](
        lat_i32,
        idx_i32,
        stage_physical_slots.contiguous(),
        m.query_start_loc.contiguous(),
        m.starts.contiguous(),
        m.state_rows.contiguous(),
        counts.contiguous(),
        path_c,
        pt,
        vals,
        g_t,
        dpv,
        dpg,
        dpp,
        int(latent_cache.shape[0]),
        LAT_STRIDE_I32=lat_i32.stride(0),
        IDX_STRIDE_I32=idx_i32.stride(0),
        PATH_STRIDE=path_c.stride(0),
        PT_STRIDE=pt.stride(0),
        VAL_STRIDE=vals.stride(0) if has_pending else 1,
        GATE_STRIDE=g_t.stride(0) if has_pending else 1,
        DPV_STRIDE=dpv.stride(0) if has_pending else 1,
        DPG_STRIDE=dpg.stride(0) if has_pending else 1,
        DPP_STRIDE=dpp.stride(0) if has_pending else 1,
        MAX_PATH=int(path_c.shape[1]),
        MAX_BLOCKS=int(pt.shape[1]),
        MAX_TOK=max_tok,
        RATIO=int(ratio),
        HAS_INDEXER=has_idx,
        HAS_PENDING=has_pending,
        PENDING_WIDTH=pending_width,
        PENDING_BLOCK=pending_block,
        num_warps=4,
    )


TreeKVStageRecord = _TreeStageRecord
commit_tree_global_kv_batched = commit_tree_global_kv_batched6

__all__ = [
    "TreeKVStageRecord",
    "_TreeStageRecord",
    "_commit_tree_global_kv_batched6_kernel",
    "_commit_tree_global_kv_kernel",
    "_commit_tree_global_kv_one_layer",
    "commit_tree_global_kv_batched",
    "commit_tree_global_kv_batched6",
    "commit_tree_global_kv_layer",
]
