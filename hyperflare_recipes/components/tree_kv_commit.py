# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Batched multi-layer and single-layer tree global-KV commit kernels."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import triton
import triton.language as tl


@dataclass(frozen=True)
class _TreeStageRecord:
    """Transient tensors retained from tree global-KV staging for deferred path commit."""

    values: torch.Tensor
    gates: torch.Tensor | None
    stage_physical_slots: torch.Tensor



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
                src_slot = tl.load(StagePhysSlots + src_tok).to(tl.int64)
                page_idx = tl.minimum(pos // 128, MAX_BLOCKS - 1)
                dst_page = tl.load(PageTable + req * PT_STRIDE + page_idx).to(tl.int64)
                dst_slot = tl.where(dst_page >= 0, dst_page * rec_per_page + (pos % 128) // RATIO, -1)
                if (src_slot >= 0) & (dst_slot >= 0) & (src_slot != dst_slot):
                    src_page = src_slot // rec_per_page
                    src_off = src_slot % rec_per_page
                    dst_off = dst_slot % rec_per_page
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
        last_step = count - 1
        last_pos = start + last_step
        is_even = (last_pos & 1) == 0
        tl.store(DestPendingPosition + state_row * DPP_STRIDE, tl.where(is_even, last_pos, -1))
        if is_even:
            last_node = tl.load(AcceptedPath + req * PATH_STRIDE + last_step).to(tl.int64)
            src_tok = tl.minimum(tl.maximum(q_beg + last_node, 0), MAX_TOK)
            cols = tl.arange(0, 512)
            tl.store(
                DestPendingValues + state_row * DPV_STRIDE + cols,
                tl.load(Values + src_tok * VAL_STRIDE + cols),
            )
            tl.store(
                DestPendingGates + state_row * DPG_STRIDE + cols,
                tl.load(Gates + src_tok * GATE_STRIDE + cols),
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
            LAT_STRIDE_R2, IDX_STRIDE_R2, PATH_STRIDE, PT_STRIDE,
            VAL_STRIDE, GATE_STRIDE, DPV_STRIDE, DPG_STRIDE, DPP_STRIDE,
            MAX_PATH, MAX_BLOCKS, MAX_TOK, 2, HAS_IDX0, True,
        )
    elif layer_idx == 1:
        _commit_tree_global_kv_one_layer(
            req, count, state_row, q_beg, start,
            Lat1, Idx1, Slots1, AcceptedPath, PageTable, Val1, Gate1, Dpv1, Dpg1, Dpp1,
            LAT_STRIDE_R2, IDX_STRIDE_R2, PATH_STRIDE, PT_STRIDE,
            VAL_STRIDE, GATE_STRIDE, DPV_STRIDE, DPG_STRIDE, DPP_STRIDE,
            MAX_PATH, MAX_BLOCKS, MAX_TOK, 2, HAS_IDX1, True,
        )
    elif layer_idx == 2:
        _commit_tree_global_kv_one_layer(
            req, count, state_row, q_beg, start,
            Lat2, Idx2, Slots2, AcceptedPath, PageTable, Val2, Gate2, Dpv2, Dpg2, Dpp2,
            LAT_STRIDE_R2, IDX_STRIDE_R2, PATH_STRIDE, PT_STRIDE,
            VAL_STRIDE, GATE_STRIDE, DPV_STRIDE, DPG_STRIDE, DPP_STRIDE,
            MAX_PATH, MAX_BLOCKS, MAX_TOK, 2, HAS_IDX2, True,
        )
    elif layer_idx == 3:
        _commit_tree_global_kv_one_layer(
            req, count, state_row, q_beg, start,
            Lat3, Idx3, Slots3, AcceptedPath, PageTable, Val0, Gate0, Dpv0, Dpg0, Dpp0,
            LAT_STRIDE_R1, IDX_STRIDE_R1, PATH_STRIDE, PT_STRIDE,
            VAL_STRIDE, GATE_STRIDE, DPV_STRIDE, DPG_STRIDE, DPP_STRIDE,
            MAX_PATH, MAX_BLOCKS, MAX_TOK, 1, HAS_IDX3, False,
        )
    elif layer_idx == 4:
        _commit_tree_global_kv_one_layer(
            req, count, state_row, q_beg, start,
            Lat4, Idx4, Slots4, AcceptedPath, PageTable, Val0, Gate0, Dpv0, Dpg0, Dpp0,
            LAT_STRIDE_R1, IDX_STRIDE_R1, PATH_STRIDE, PT_STRIDE,
            VAL_STRIDE, GATE_STRIDE, DPV_STRIDE, DPG_STRIDE, DPP_STRIDE,
            MAX_PATH, MAX_BLOCKS, MAX_TOK, 1, HAS_IDX4, False,
        )
    else:
        _commit_tree_global_kv_one_layer(
            req, count, state_row, q_beg, start,
            Lat5, Idx5, Slots5, AcceptedPath, PageTable, Val0, Gate0, Dpv0, Dpg0, Dpp0,
            LAT_STRIDE_R1, IDX_STRIDE_R1, PATH_STRIDE, PT_STRIDE,
            VAL_STRIDE, GATE_STRIDE, DPV_STRIDE, DPG_STRIDE, DPP_STRIDE,
            MAX_PATH, MAX_BLOCKS, MAX_TOK, 1, HAS_IDX5, False,
        )



def commit_tree_global_kv_batched6(r2_entries, r1_entries, counts, metadata, accepted_path) -> bool:
    """Commit 3 ratio-2 and 3 ratio-1 staged tree global KV layers in one (B, 6) Triton launch.

    Returns True when all 6 layers satisfied batched preconditions and launched, or False to
    let the caller fall back to per-layer ``commit_tree_path`` calls.
    """
    if len(r2_entries) != 3 or len(r1_entries) != 3 or not counts.is_cuda:
        return False

    r2_args = []
    r2_lat_stride = None
    r2_idx_stride = None
    r2_val_stride = None
    r2_gate_stride = None
    r2_dpv_stride = None
    r2_dpg_stride = None
    r2_dpp_stride = None
    r2_max_tok = None
    r2_has_idx = []

    for gkv, record, indexer in r2_entries:
        if not isinstance(record, _TreeStageRecord) or gkv.ratio != 2 or record.gates is None:
            return False
        lat_cache = gkv.writer.cache
        if not lat_cache.is_cuda or lat_cache.stride(-1) != 1 or lat_cache.stride(0) % 4 != 0:
            return False
        has_idx = indexer is not None
        idx_cache = indexer.cache if has_idx else lat_cache
        if has_idx and (not idx_cache.is_cuda or idx_cache.stride(-1) != 1 or idx_cache.stride(0) % 4 != 0):
            return False
        lat_i32 = lat_cache.view(torch.int32)
        idx_i32 = idx_cache.view(torch.int32) if has_idx else lat_i32
        dpv, dpg, dpp = gkv.compressor._resolve_pending_views()
        vals = record.values
        gates = record.gates
        max_tok = max(int(vals.shape[0]) - 1, 0)
        if r2_lat_stride is None:
            r2_lat_stride = lat_i32.stride(0)
            r2_idx_stride = idx_i32.stride(0)
            r2_val_stride = vals.stride(0)
            r2_gate_stride = gates.stride(0)
            r2_dpv_stride = dpv.stride(0)
            r2_dpg_stride = dpg.stride(0)
            r2_dpp_stride = dpp.stride(0)
            r2_max_tok = max_tok
        elif (
            lat_i32.stride(0) != r2_lat_stride
            or (has_idx and idx_i32.stride(0) != r2_idx_stride)
            or vals.stride(0) != r2_val_stride
            or gates.stride(0) != r2_gate_stride
            or dpv.stride(0) != r2_dpv_stride
            or dpg.stride(0) != r2_dpg_stride
            or dpp.stride(0) != r2_dpp_stride
            or max_tok != r2_max_tok
        ):
            return False
        r2_has_idx.append(has_idx)
        r2_args.extend((lat_i32, idx_i32, record.stage_physical_slots.contiguous(), vals, gates, dpv, dpg, dpp))

    r1_args = []
    r1_lat_stride = None
    r1_idx_stride = None
    r1_has_idx = []
    for gkv, record, indexer in r1_entries:
        if not isinstance(record, _TreeStageRecord) or gkv.ratio != 1:
            return False
        lat_cache = gkv.writer.cache
        if not lat_cache.is_cuda or lat_cache.stride(-1) != 1 or lat_cache.stride(0) % 4 != 0:
            return False
        has_idx = indexer is not None
        idx_cache = indexer.cache if has_idx else lat_cache
        if has_idx and (not idx_cache.is_cuda or idx_cache.stride(-1) != 1 or idx_cache.stride(0) % 4 != 0):
            return False
        lat_i32 = lat_cache.view(torch.int32)
        idx_i32 = idx_cache.view(torch.int32) if has_idx else lat_i32
        if r1_lat_stride is None:
            r1_lat_stride = lat_i32.stride(0)
            r1_idx_stride = idx_i32.stride(0)
        elif lat_i32.stride(0) != r1_lat_stride or (has_idx and idx_i32.stride(0) != r1_idx_stride):
            return False
        r1_has_idx.append(has_idx)
        r1_args.extend((lat_i32, idx_i32, record.stage_physical_slots.contiguous()))

    m = metadata
    path_c = accepted_path.contiguous()
    pt = m.page_table.contiguous()
    rows = int(m.starts.numel())
    max_path = int(path_c.shape[1])
    torch.library.wrap_triton(_commit_tree_global_kv_batched6_kernel)[(rows, 6)](
        *r2_args,
        *r1_args,
        m.query_start_loc.contiguous(),
        m.starts.contiguous(),
        m.state_rows.contiguous(),
        counts.contiguous(),
        path_c,
        pt,
        LAT_STRIDE_R2=r2_lat_stride,
        IDX_STRIDE_R2=r2_idx_stride,
        LAT_STRIDE_R1=r1_lat_stride,
        IDX_STRIDE_R1=r1_idx_stride,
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
    m = metadata
    lat_i32 = latent_cache.view(torch.int32)
    has_idx = indexer_cache is not None
    idx_i32 = indexer_cache.view(torch.int32) if has_idx else lat_i32
    has_pending = int(ratio) == 2 and pending_views is not None and values is not None and gates is not None
    if has_pending:
        dpv, dpg, dpp = pending_views
        vals = values
        g_t = gates
        max_tok = max(int(vals.shape[0]) - 1, 0)
    else:
        dpv = dpg = dpp = vals = g_t = lat_i32
        max_tok = 0
    path_c = accepted_path.contiguous()
    pt = m.page_table.contiguous()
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
