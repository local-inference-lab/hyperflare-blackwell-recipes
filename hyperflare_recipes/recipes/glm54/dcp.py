# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Interleaved TP=4 Pure Decode Context Parallelism (DCP=4) for GLM-5.4.

All rank-dependent addresses, ranks, and pointers remain strictly inside opaque
weak-referenced owner handles or persistent 1-element device tensors so
single-graph rank broadcast produces 100% identical traced graphs across all 4
ranks:

  - Interleaved token ownership: ``owner = pos % 4``, ``local = pos // 4``.
  - Superpages: ``page_tokens = 64 * 4 = 256`` (exact divisor of 1,048,576;
    ``4,096`` superpages cover full 1M context with zero truncation).
  - Exact 16 local heads/rank (``64 / 4 = 16``, zero head padding):
    ``Glm54DcpHeadExchange`` runs ``AllGatherHeads`` (16 -> 64) over
    ``DcpAllToAll``, followed by standard ``PreparedSparseMLA(return_lse=True)``
    and base-2 ``DcpAllToAll.lse_reduce_scatter`` (matching ``SparseMLA`` native
    base-2 LSE).
  - Cycle-1 SWA: every rank retains active ring slots (preserving speculative
    rollback), while ``build_dcp_swa_indices`` strictly filters
    ``p % 4 == dcp_rank`` (``DCP_SWA_EXTRA_WIDTH = 32``) so each SWA token is
    attended by exactly one rank.
  - Dynamic prefill history reconstruction: ``PreparedGlm54DcpReconstruct``
    uses stock ``PCIeDCPKVReconstruct(planar_index=False)`` for both 656 B AoS
    latent pages (``group_bytes = 656``) and 132 B planar FP8 index pages
    (``group_bytes = 8448`` followed by a single-launch Triton interleave
    repack), executing 0 PCIe iterations when ``end_sp == 0``.
"""

from __future__ import annotations

from contextlib import suppress
from dataclasses import dataclass
import itertools
import weakref

import torch
import torch.distributed as dist
import triton
import triton.language as tl

from hyperflare_recipes.components.collectives import (
    PreparedDynamicDcpReconstruct,
    _capture_accepts_stream,
    _runtime_in_capture_context,
    enter_runtime_capture,
)
from ignition.preparation.examples import declaration_tensor
from ignition.preparation.persistent import persistent_copy
from ignition.preparation.tensor_metadata import record_numeric_tensor
from ignition.preparation.triton import warmup_triton

from .contract import (
    INDEX_RECORD_BYTES,
    LATENT_RECORD_BYTES,
    LOOP_SWA_WINDOW,
    PAGE_RECORDS,
)
from .dcp_topology import DCP_DEGREE, dcp_topology_error
from .indexer import INDEX_TOPK

DCP_PAGE_TOKENS = PAGE_RECORDS * DCP_DEGREE  # 256
DCP_SWA_EXTRA_WIDTH = LOOP_SWA_WINDOW // DCP_DEGREE  # 32
_INDEX_DATA_BYTES = 128
_INDEX_PAGE_DATA_BYTES = PAGE_RECORDS * _INDEX_DATA_BYTES  # 8,192
_INDEX_PAGE_BYTES = PAGE_RECORDS * INDEX_RECORD_BYTES  # 8,448

_HEAD_EX_OWNERS: weakref.WeakValueDictionary = weakref.WeakValueDictionary()
_HEAD_EX_HANDLES = itertools.count(1)
_RECON_OWNERS: weakref.WeakValueDictionary = weakref.WeakValueDictionary()
_RECON_HANDLES = itertools.count(1)


def _init_triton_handles(compiled) -> None:
    init_handles = getattr(compiled, "_init_handles", None)
    if callable(init_handles):
        init_handles()


def dcp_page_tokens(dcp_size: int) -> int:
    """Return logical tokens per superpage for a GLM-5.4 DCP degree."""
    if dcp_size == 1:
        return PAGE_RECORDS
    if dcp_size == DCP_DEGREE:
        return DCP_PAGE_TOKENS
    raise ValueError(f"GLM-5.4 DCP supports dcp_size in (1, {DCP_DEGREE}), got {dcp_size!r}")


def validate_dcp_topology(
    *,
    world_size: int,
    multi_host: bool = False,
    gpus=(),
    paged_swa: bool = False,
) -> None:
    """Validate single-host PCIe TP=4 Pure DCP=4 deployment constraints."""
    error = dcp_topology_error(
        world_size=world_size,
        multi_host=multi_host,
        gpus=gpus,
        paged_swa=paged_swa,
    )
    if error is not None:
        raise ValueError(error)


def compute_dcp_token_slots(
    positions: torch.Tensor,
    block_table: torch.Tensor,
    requests: torch.Tensor,
    *,
    dcp_rank: int | torch.Tensor,
    dcp_size: int = DCP_DEGREE,
    page_tokens: int = DCP_PAGE_TOKENS,
) -> torch.Tensor:
    """Map logical positions to int64 flat local 64-record slots (``-1`` if unowned/inactive)."""
    if dcp_size != DCP_DEGREE:
        raise ValueError(f"GLM-5.4 DCP requires dcp_size={DCP_DEGREE}, got {dcp_size!r}")
    if page_tokens != PAGE_RECORDS * dcp_size:
        raise ValueError(
            f"GLM-5.4 DCP={dcp_size} requires page_tokens={PAGE_RECORDS * dcp_size}, got {page_tokens!r}"
        )
    live = positions >= 0
    safe_pos = positions.clamp_min(0).to(torch.int64)
    rank_val = (
        dcp_rank.to(torch.int64).reshape(())
        if isinstance(dcp_rank, torch.Tensor)
        else int(dcp_rank)
    )
    owned = (safe_pos % dcp_size) == rank_val
    sp_idx = safe_pos // page_tokens
    local_off = (safe_pos - sp_idx * page_tokens) // dcp_size
    max_blocks = block_table.shape[1]
    num_reqs = block_table.shape[0]
    req_i64 = requests.to(torch.int64)
    in_bounds = live & owned & (sp_idx < max_blocks) & (req_i64 >= 0) & (req_i64 < num_reqs)
    safe_req = req_i64.clamp(0, max(0, num_reqs - 1))
    safe_col = sp_idx.clamp_max(max(0, max_blocks - 1))
    physical_page = block_table[safe_req, safe_col].to(torch.int64)
    slot = physical_page * PAGE_RECORDS + local_off
    return torch.where(in_bounds & (physical_page >= 0), slot, -1).to(torch.int64)


def compute_dcp_local_visible(
    positions: torch.Tensor,
    *,
    dcp_rank: int | torch.Tensor,
    dcp_size: int = DCP_DEGREE,
) -> torch.Tensor:
    """Return per-query rank-local visible KV token count ``ceil((pos + 1 - rank) / dcp_size)``."""
    rank_val = (
        dcp_rank.to(torch.int64).reshape(())
        if isinstance(dcp_rank, torch.Tensor)
        else int(dcp_rank)
    )
    pos = positions.to(torch.int64)
    vis = ((pos - rank_val) // dcp_size) + 1
    return torch.where((positions >= 0) & (pos >= rank_val), vis, 0).to(torch.int32)


@triton.jit(
    do_not_specialize=("num_reqs", "out_idx_stride"),
    do_not_specialize_on_alignment=[
        "pos_ptr",
        "req_ptr",
        "state_slots_ptr",
        "rank_ptr",
        "out_idx_ptr",
        "out_len_ptr",
    ],
)
def _build_dcp_swa_ring_indices_kernel(
    pos_ptr,
    req_ptr,
    state_slots_ptr,
    rank_ptr,
    out_idx_ptr,
    out_len_ptr,
    num_reqs,
    out_idx_stride,
    ring_capacity: tl.constexpr,
    window_size: tl.constexpr,
    dcp_size: tl.constexpr,
    max_extra_width: tl.constexpr,
    BLOCK_W: tl.constexpr,
):
    """Build rank-filtered ring-SWA slots ``p % dcp_size == rank`` for one decode query."""
    row = tl.program_id(0).to(tl.int64)
    pos = tl.load(pos_ptr + row).to(tl.int64)
    req = tl.load(req_ptr + row).to(tl.int64)
    rank = tl.load(rank_ptr).to(tl.int64)

    offs = tl.arange(0, BLOCK_W).to(tl.int64)
    out_row = out_idx_ptr + row * out_idx_stride.to(tl.int64)
    in_cols = offs < max_extra_width

    if pos < 0 or req < 0 or req >= num_reqs:
        tl.store(out_row + offs, tl.full([BLOCK_W], -1, tl.int32), mask=in_cols)
        tl.store(out_len_ptr + row, tl.full([], 0, tl.int32))
        return

    state_slot = tl.load(state_slots_ptr + req).to(tl.int64)
    if state_slot < 0:
        tl.store(out_row + offs, tl.full([BLOCK_W], -1, tl.int32), mask=in_cols)
        tl.store(out_len_ptr + row, tl.full([], 0, tl.int32))
        return

    win_start = tl.maximum(pos - (window_size - 1), 0)
    rem = (rank - (win_start % dcp_size) + dcp_size) % dcp_size
    first_owned = win_start + rem
    cand_pos = first_owned + offs * dcp_size
    valid = in_cols & (cand_pos <= pos)
    ring_slot = state_slot * ring_capacity + (cand_pos % ring_capacity)
    tl.store(
        out_row + offs,
        tl.where(valid, ring_slot.to(tl.int32), -1),
        mask=in_cols,
    )
    count = tl.where(
        first_owned <= pos,
        ((pos - first_owned) // dcp_size) + 1,
        0,
    )
    count = tl.minimum(count, max_extra_width)
    tl.store(out_len_ptr + row, count.to(tl.int32))


@torch.library.custom_op(
    "flare::glm54_build_dcp_swa_ring_indices",
    mutates_args=("out_indices", "out_lengths"),
)
def _build_dcp_swa_ring_indices_op(
    positions: torch.Tensor,
    requests: torch.Tensor,
    state_slots: torch.Tensor,
    rank_tensor: torch.Tensor,
    out_indices: torch.Tensor,
    out_lengths: torch.Tensor,
    ring_capacity: int,
    window_size: int,
    dcp_size: int,
) -> None:
    rows = int(positions.shape[0])
    if rows == 0:
        return
    max_w = int(out_indices.shape[1])
    block_w = triton.next_power_of_2(max(1, max_w))
    with torch.cuda.device(positions.device):
        _build_dcp_swa_ring_indices_kernel[(rows,)](
            positions,
            requests,
            state_slots,
            rank_tensor,
            out_indices,
            out_lengths,
            int(state_slots.shape[0]),
            int(out_indices.stride(0)),
            ring_capacity=int(ring_capacity),
            window_size=int(window_size),
            dcp_size=int(dcp_size),
            max_extra_width=max_w,
            BLOCK_W=block_w,
        )


@_build_dcp_swa_ring_indices_op.register_fake
def _build_dcp_swa_ring_indices_fake(
    positions,
    requests,
    state_slots,
    rank_tensor,
    out_indices,
    out_lengths,
    ring_capacity,
    window_size,
    dcp_size,
) -> None:
    return None


def build_dcp_swa_indices(
    positions: torch.Tensor,
    requests: torch.Tensor,
    state_slots: torch.Tensor,
    *,
    dcp_rank: torch.Tensor,
    dcp_size: int = DCP_DEGREE,
    window_size: int = LOOP_SWA_WINDOW,
    ring_capacity: int = LOOP_SWA_WINDOW,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build rank-owned cycle-1 ring-SWA slots ``[rows, window_size // dcp_size]``."""
    max_extra_width = window_size // dcp_size
    rows = int(positions.shape[0])
    out_indices = torch.empty((rows, max_extra_width), dtype=torch.int32, device=positions.device)
    out_lengths = torch.empty((rows,), dtype=torch.int32, device=positions.device)
    _build_dcp_swa_ring_indices_op(
        positions.contiguous(),
        requests.contiguous(),
        state_slots.contiguous(),
        dcp_rank,
        out_indices,
        out_lengths,
        int(ring_capacity),
        int(window_size),
        int(dcp_size),
    )
    return out_indices, out_lengths


@triton.jit(
    do_not_specialize=("num_seqs", "total_tokens", "out_indices_stride"),
    do_not_specialize_on_alignment=[
        "positions_ptr",
        "requests_ptr",
        "query_start_loc_ptr",
        "dcp_rank_ptr",
        "out_slots_ptr",
        "out_indices_ptr",
        "out_lengths_ptr",
    ],
)
def _build_dcp_chunk_swa_slots_kernel(
    positions_ptr,
    requests_ptr,
    query_start_loc_ptr,
    dcp_rank_ptr,
    out_slots_ptr,
    out_indices_ptr,
    out_lengths_ptr,
    num_seqs,
    total_tokens,
    out_indices_stride,
    DCP_SIZE: tl.constexpr,
    WINDOW: tl.constexpr,
    MAX_OWNED: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """Build transient chunk-SWA write slots (all active tokens) + DCP-filtered causal window indices."""
    t = tl.program_id(0).to(tl.int64)
    k = tl.arange(0, BLOCK_K)
    out_mask = k < MAX_OWNED
    idx_row = out_indices_ptr + t * out_indices_stride.to(tl.int64)

    pos = tl.load(positions_ptr + t).to(tl.int64)
    req = tl.load(requests_ptr + t).to(tl.int64)
    active = (pos >= 0) & (req >= 0) & (req < num_seqs)
    if not active:
        tl.store(out_slots_ptr + t, tl.full((), -1, dtype=tl.int64))
        tl.store(out_lengths_ptr + t, tl.zeros((), dtype=tl.int32))
        tl.store(idx_row + k, tl.full((BLOCK_K,), -1, dtype=tl.int32), mask=out_mask)
        return

    q_start = tl.load(query_start_loc_ptr + req).to(tl.int64)
    q_end = tl.load(query_start_loc_ptr + req + 1).to(tl.int64)
    in_seq = (t >= q_start) & (t < q_end) & (q_start >= 0) & (q_start < total_tokens)
    if not in_seq:
        tl.store(out_slots_ptr + t, tl.full((), -1, dtype=tl.int64))
        tl.store(out_lengths_ptr + t, tl.zeros((), dtype=tl.int32))
        tl.store(idx_row + k, tl.full((BLOCK_K,), -1, dtype=tl.int32), mask=out_mask)
        return

    start_pos = tl.load(positions_ptr + q_start).to(tl.int64)
    prior_base = req * WINDOW
    chunk_base = num_seqs * WINDOW
    prior_start_pos = tl.maximum(start_pos - WINDOW, 0)

    tl.store(out_slots_ptr + t, chunk_base + t)

    dcp_rank = tl.load(dcp_rank_ptr).to(tl.int64)
    win_start = tl.maximum(pos - WINDOW + 1, 0)
    rem = (dcp_rank - (win_start % DCP_SIZE) + DCP_SIZE) % DCP_SIZE
    first_owned = win_start + rem
    if first_owned > pos:
        tl.store(out_lengths_ptr + t, tl.zeros((), dtype=tl.int32))
        tl.store(idx_row + k, tl.full((BLOCK_K,), -1, dtype=tl.int32), mask=out_mask)
        return

    count = tl.minimum(((pos - first_owned) // DCP_SIZE + 1).to(tl.int32), MAX_OWNED)
    p = first_owned + k.to(tl.int64) * DCP_SIZE
    valid_k = k < count
    is_prior = p < start_pos
    prior_slot = prior_base + (p - prior_start_pos)
    chunk_slot = chunk_base + q_start + (p - start_pos)
    slot = tl.where(valid_k, tl.where(is_prior, prior_slot, chunk_slot), -1).to(tl.int32)

    tl.store(idx_row + k, slot, mask=out_mask)
    tl.store(out_lengths_ptr + t, count)


@torch.library.custom_op(
    "flare::glm54_build_dcp_chunk_swa_slots",
    mutates_args=("out_slots", "out_indices", "out_lengths"),
)
def build_dcp_chunk_swa_slots_op(
    positions: torch.Tensor,
    requests: torch.Tensor,
    query_start_loc: torch.Tensor,
    dcp_rank: torch.Tensor,
    out_slots: torch.Tensor,
    out_indices: torch.Tensor,
    out_lengths: torch.Tensor,
    dcp_size: int,
    window: int,
) -> None:
    rows = int(positions.numel())
    num_seqs = int(query_start_loc.numel()) - 1
    if rows <= 0 or num_seqs <= 0:
        return
    max_owned = int(out_indices.shape[1])
    block_k = triton.next_power_of_2(max(1, max_owned))
    with torch.cuda.device(positions.device):
        _build_dcp_chunk_swa_slots_kernel[(rows,)](
            positions,
            requests,
            query_start_loc,
            dcp_rank,
            out_slots,
            out_indices,
            out_lengths,
            num_seqs,
            rows,
            int(out_indices.stride(0)),
            DCP_SIZE=int(dcp_size),
            WINDOW=int(window),
            MAX_OWNED=max_owned,
            BLOCK_K=block_k,
        )


@build_dcp_chunk_swa_slots_op.register_fake
def _build_dcp_chunk_swa_slots_fake(
    positions,
    requests,
    query_start_loc,
    dcp_rank,
    out_slots,
    out_indices,
    out_lengths,
    dcp_size,
    window,
) -> None:
    return None


@triton.jit(
    do_not_specialize=(
        "num_reqs",
        "global_topk_stride",
        "block_table_stride",
        "out_phys_stride",
    ),
    do_not_specialize_on_alignment=[
        "global_topk_ptr",
        "pos_ptr",
        "req_ptr",
        "block_table_ptr",
        "rank_ptr",
        "out_phys_ptr",
        "out_len_ptr",
    ],
)
def _dcp_filter_global_topk_kernel(
    global_topk_ptr,
    pos_ptr,
    req_ptr,
    block_table_ptr,
    rank_ptr,
    out_phys_ptr,
    out_len_ptr,
    num_reqs,
    global_topk_stride,
    block_table_stride,
    out_phys_stride,
    max_blocks: tl.constexpr,
    topk_width: tl.constexpr,
    dcp_size: tl.constexpr,
    page_tokens: tl.constexpr,
    page_records: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """Compact global top-K logical indices to rank-owned physical 64-record slots."""
    row = tl.program_id(0).to(tl.int64)
    pos = tl.load(pos_ptr + row).to(tl.int64)
    req = tl.load(req_ptr + row).to(tl.int64)
    rank = tl.load(rank_ptr).to(tl.int64)

    in_row = global_topk_ptr + row * global_topk_stride.to(tl.int64)
    out_row = out_phys_ptr + row * out_phys_stride.to(tl.int64)
    offs = tl.arange(0, BLOCK_K).to(tl.int64)
    in_bounds = offs < topk_width

    if pos < 0 or req < 0 or req >= num_reqs:
        tl.store(out_row + offs, tl.full([BLOCK_K], -1, tl.int32), mask=in_bounds)
        tl.store(out_len_ptr + row, tl.full([], 0, tl.int32))
        return

    g_idx = tl.load(in_row + offs, mask=in_bounds, other=-1).to(tl.int64)
    owned = in_bounds & (g_idx >= 0) & (g_idx <= pos) & ((g_idx % dcp_size) == rank)
    safe_g = tl.where(owned, g_idx, 0)
    sp = safe_g // page_tokens
    local_off = (safe_g - sp * page_tokens) // dcp_size
    in_table = owned & (sp < max_blocks)
    safe_sp = tl.minimum(sp, max_blocks - 1)
    phys_page = tl.load(
        block_table_ptr + req * block_table_stride.to(tl.int64) + safe_sp,
        mask=in_table,
        other=-1,
    ).to(tl.int64)
    valid = in_table & (phys_page >= 0)
    phys_slot = (phys_page * page_records + local_off).to(tl.int32)

    valid_i32 = valid.to(tl.int32)
    dst_col = tl.cumsum(valid_i32, axis=0) - 1
    total_valid = tl.sum(valid_i32, axis=0)

    # Disjoint prefix [0, total_valid) and suffix [total_valid, topk_width) stores.
    tl.store(out_row + dst_col.to(tl.int64), phys_slot, mask=valid)
    tl.store(
        out_row + offs,
        tl.full([BLOCK_K], -1, tl.int32),
        mask=in_bounds & (offs >= total_valid.to(tl.int64)),
    )
    tl.store(out_len_ptr + row, total_valid.to(tl.int32))


@torch.library.custom_op(
    "flare::glm54_dcp_filter_global_topk",
    mutates_args=("out_phys", "out_lengths"),
)
def dcp_filter_global_topk_op(
    global_topk: torch.Tensor,
    positions: torch.Tensor,
    requests: torch.Tensor,
    block_table: torch.Tensor,
    rank_tensor: torch.Tensor,
    out_phys: torch.Tensor,
    out_lengths: torch.Tensor,
    dcp_size: int = DCP_DEGREE,
) -> None:
    rows = int(global_topk.shape[0])
    if rows == 0:
        return
    topk_width = int(global_topk.shape[1])
    max_blocks = int(block_table.shape[1])
    block_k = triton.next_power_of_2(max(1, topk_width))
    with torch.cuda.device(global_topk.device):
        _dcp_filter_global_topk_kernel[(rows,)](
            global_topk,
            positions,
            requests,
            block_table,
            rank_tensor,
            out_phys,
            out_lengths,
            int(block_table.shape[0]),
            int(global_topk.stride(0)),
            int(block_table.stride(0)),
            int(out_phys.stride(0)),
            max_blocks=max_blocks,
            topk_width=topk_width,
            dcp_size=int(dcp_size),
            page_tokens=PAGE_RECORDS * int(dcp_size),
            page_records=PAGE_RECORDS,
            BLOCK_K=block_k,
        )


@dcp_filter_global_topk_op.register_fake
def _dcp_filter_global_topk_fake(
    global_topk,
    positions,
    requests,
    block_table,
    rank_tensor,
    out_phys,
    out_lengths,
    dcp_size=DCP_DEGREE,
) -> None:
    return None


_REPACK_MAX_CTAS = 4096
_INDEX_DATA_WORDS = _INDEX_DATA_BYTES // 4  # 32 int32 words per 128B key
_INDEX_PAGE_DATA_WORDS = _INDEX_PAGE_DATA_BYTES // 4  # 2,048 int32 words
_INDEX_PAGE_WORDS = _INDEX_PAGE_BYTES // 4  # 2,112 int32 words
_LATENT_RECORD_U64 = LATENT_RECORD_BYTES // 8  # 82 int64 words per 656B latent record
_LATENT_BLOCK_U64 = 128


@triton.jit(
    do_not_specialize=("total_linear_slots",),
    do_not_specialize_on_alignment=["linear_u64_ptr", "positions_ptr", "buf_u64_ptr"],
)
def _gather_current_latents_kernel(
    linear_u64_ptr,
    positions_ptr,
    buf_u64_ptr,
    total_linear_slots,
    RECORD_U64: tl.constexpr,
    BLOCK_U64: tl.constexpr,
):
    """Copy current-chunk latent records from linear slab[positions[t]] into contiguous buf[t]."""
    t = tl.program_id(0).to(tl.int64)
    pos = tl.load(positions_ptr + t).to(tl.int64)
    if pos < 0 or pos >= total_linear_slots:
        return
    offs = tl.arange(0, BLOCK_U64)
    mask = offs < RECORD_U64
    vals = tl.load(linear_u64_ptr + pos * RECORD_U64 + offs, mask=mask, other=0)
    tl.store(
        buf_u64_ptr + t * RECORD_U64 + offs,
        vals,
        mask=mask,
        eviction_policy="evict_first",
    )


@triton.jit(
    do_not_specialize=("total_linear_slots",),
    do_not_specialize_on_alignment=["buf_u64_ptr", "positions_ptr", "linear_u64_ptr"],
)
def _scatter_current_latents_kernel(
    buf_u64_ptr,
    positions_ptr,
    linear_u64_ptr,
    total_linear_slots,
    RECORD_U64: tl.constexpr,
    BLOCK_U64: tl.constexpr,
):
    """Copy cached current-chunk latent records from buf[t] into linear slab[positions[t]]."""
    t = tl.program_id(0).to(tl.int64)
    pos = tl.load(positions_ptr + t).to(tl.int64)
    if pos < 0 or pos >= total_linear_slots:
        return
    offs = tl.arange(0, BLOCK_U64)
    mask = offs < RECORD_U64
    vals = tl.load(
        buf_u64_ptr + t * RECORD_U64 + offs,
        mask=mask,
        other=0,
        eviction_policy="evict_first",
    )
    tl.store(linear_u64_ptr + pos * RECORD_U64 + offs, vals, mask=mask)


@torch.library.custom_op(
    "flare::glm54_gather_current_latents",
    mutates_args=("dst_buf",),
)
def gather_current_latents_op(
    linear_latent_slab: torch.Tensor,
    positions: torch.Tensor,
    dst_buf: torch.Tensor,
    dependencies: list[torch.Tensor],
) -> None:
    del dependencies
    tokens = int(positions.shape[0])
    if tokens <= 0:
        return
    total_linear_slots = int(linear_latent_slab.numel()) // LATENT_RECORD_BYTES
    if not linear_latent_slab.is_cuda:
        flat_lin = linear_latent_slab.view(-1, LATENT_RECORD_BYTES)
        flat_dst = dst_buf.view(-1, LATENT_RECORD_BYTES)
        valid = (positions >= 0) & (positions < total_linear_slots)
        idx = torch.nonzero(valid, as_tuple=False).flatten()
        if idx.numel() > 0:
            flat_dst[idx] = flat_lin[positions[idx]]
        return
    with torch.cuda.device(linear_latent_slab.device):
        _gather_current_latents_kernel[(tokens,)](
            linear_latent_slab.view(torch.int64),
            positions,
            dst_buf.view(torch.int64),
            total_linear_slots,
            RECORD_U64=_LATENT_RECORD_U64,
            BLOCK_U64=_LATENT_BLOCK_U64,
            num_warps=4,
        )


@gather_current_latents_op.register_fake
def _gather_current_latents_fake(
    linear_latent_slab, positions, dst_buf, dependencies
) -> None:
    return None


@torch.library.custom_op(
    "flare::glm54_scatter_current_latents",
    mutates_args=("linear_latent_slab",),
)
def scatter_current_latents_op(
    src_buf: torch.Tensor,
    positions: torch.Tensor,
    linear_latent_slab: torch.Tensor,
    dependencies: list[torch.Tensor],
) -> None:
    del dependencies
    tokens = int(positions.shape[0])
    if tokens <= 0:
        return
    total_linear_slots = int(linear_latent_slab.numel()) // LATENT_RECORD_BYTES
    if not linear_latent_slab.is_cuda:
        flat_lin = linear_latent_slab.view(-1, LATENT_RECORD_BYTES)
        flat_src = src_buf.view(-1, LATENT_RECORD_BYTES)
        valid = (positions >= 0) & (positions < total_linear_slots)
        idx = torch.nonzero(valid, as_tuple=False).flatten()
        if idx.numel() > 0:
            flat_lin[positions[idx]] = flat_src[idx]
        return
    with torch.cuda.device(linear_latent_slab.device):
        _scatter_current_latents_kernel[(tokens,)](
            src_buf.view(torch.int64),
            positions,
            linear_latent_slab.view(torch.int64),
            total_linear_slots,
            RECORD_U64=_LATENT_RECORD_U64,
            BLOCK_U64=_LATENT_BLOCK_U64,
            num_warps=4,
        )


@scatter_current_latents_op.register_fake
def _scatter_current_latents_fake(
    src_buf, positions, linear_latent_slab, dependencies
) -> None:
    return None


@triton.jit(
    do_not_specialize_on_alignment=["raw_i32_ptr", "dst_i32_ptr", "end_sp_ptr"]
)
def _repack_dcp_index_pages_kernel(
    raw_i32_ptr,
    dst_i32_ptr,
    end_sp_ptr,
    dcp_size: tl.constexpr,
    page_records: tl.constexpr,
    data_words: tl.constexpr,
    page_data_words: tl.constexpr,
    page_words: tl.constexpr,
    recs_per_rank: tl.constexpr,
):
    """Vectorized int32 repack of rank-major planar FP8 index pages into global planar pages.

    Each output global page ``(sp, gp)`` receives ``recs_per_rank = page_records // dcp_size``
    (16) contiguous 128-byte keys (512 int32 words = 2 KiB) and 16 contiguous FP32 scales from
    each rank ``r`` in ``0..dcp_size-1``, writing them interleaved at ``j * dcp_size + r``.
    """
    end_sp = tl.load(end_sp_ptr).to(tl.int64)
    total_pages = end_sp * dcp_size
    pid = tl.program_id(0).to(tl.int64)
    if pid >= total_pages:
        return
    stride = tl.num_programs(0).to(tl.int64)
    j_offs = tl.arange(0, recs_per_rank).to(tl.int64)
    w_offs = tl.arange(0, data_words).to(tl.int64)
    out_idx = pid
    while out_idx < total_pages:
        sp = out_idx // dcp_size
        gp = out_idx - sp * dcp_size
        dst_base = dst_i32_ptr + out_idx * page_words
        src_rec_base = gp * recs_per_rank
        for r in tl.static_range(dcp_size):
            raw_base = raw_i32_ptr + (sp * dcp_size + r) * page_words
            k_vals = tl.load(
                raw_base + (src_rec_base + j_offs[:, None]) * data_words + w_offs[None, :]
            )
            tl.store(
                dst_base + (j_offs[:, None] * dcp_size + r) * data_words + w_offs[None, :],
                k_vals,
            )
            s_vals = tl.load(raw_base + page_data_words + src_rec_base + j_offs)
            tl.store(dst_base + page_data_words + j_offs * dcp_size + r, s_vals)
        out_idx += stride


@torch.library.custom_op(
    "flare::glm54_repack_dcp_index_pages",
    mutates_args=("dst",),
)
def _repack_dcp_index_pages_op(
    raw: torch.Tensor,
    dst: torch.Tensor,
    end_sp: torch.Tensor,
    max_superpages: int,
    dcp_size: int = DCP_DEGREE,
) -> None:
    if max_superpages <= 0:
        return
    dcp_i = int(dcp_size)
    if PAGE_RECORDS % dcp_i != 0:
        raise ValueError(f"PAGE_RECORDS={PAGE_RECORDS} must be divisible by dcp_size={dcp_i}")
    grid_ctas = min(int(max_superpages) * dcp_i, _REPACK_MAX_CTAS)
    raw_i32 = raw.view(torch.int32)
    dst_i32 = dst.view(torch.int32)
    with torch.cuda.device(raw.device):
        _repack_dcp_index_pages_kernel[(grid_ctas,)](
            raw_i32,
            dst_i32,
            end_sp,
            dcp_size=dcp_i,
            page_records=PAGE_RECORDS,
            data_words=_INDEX_DATA_WORDS,
            page_data_words=_INDEX_PAGE_DATA_WORDS,
            page_words=_INDEX_PAGE_WORDS,
            recs_per_rank=PAGE_RECORDS // dcp_i,
            num_warps=4,
        )


@_repack_dcp_index_pages_op.register_fake
def _repack_dcp_index_pages_fake(
    raw, dst, end_sp, max_superpages, dcp_size=DCP_DEGREE
) -> None:
    return None


@torch.library.custom_op("flare::glm54_dcp_q_ag", mutates_args=("out_q",))
def _dcp_q_ag_op(
    local_q: torch.Tensor,
    out_q: torch.Tensor,
    dependencies: list[torch.Tensor],
    handle: int,
) -> None:
    del dependencies
    _HEAD_EX_OWNERS[handle]._run_q_ag(local_q, out_q)


@_dcp_q_ag_op.register_fake
def _dcp_q_ag_fake(local_q, out_q, dependencies, handle) -> None:
    return None


class Glm54DcpHeadExchange:
    """TP=4 64-head Query AllGather + LSE Reduce-Scatter over ``DcpAllToAll`` (0 head padding)."""

    def __init__(
        self,
        *,
        group: dist.ProcessGroup,
        device: torch.device,
        max_rows: int,
        ipc=None,
    ) -> None:
        self.device = torch.device(device)
        self.world_size = dist.get_world_size(group=group)
        if self.world_size != DCP_DEGREE:
            raise ValueError(
                f"Glm54DcpHeadExchange requires world_size={DCP_DEGREE}, got {self.world_size}"
            )
        self.rank = dist.get_rank(group=group)
        self.local_heads = 64 // self.world_size  # 16
        self.max_rows = max(8, int(max_rows))
        from hyperflare_recipes.components.head_exchange import create_head_exchange

        self.runtime = create_head_exchange(
            group,
            self.device,
            max_rows=self.max_rows,
            heads=64,
            head_dim=512,
            query_head_dim=576,
            ipc=ipc,
        )
        self._ag_plans: dict[int, object] = {}
        self._lse_exchanges: dict[tuple[int, bool], object] = {}
        cap_fn = getattr(self.runtime, "capture", None)
        self._accepts_stream = _capture_accepts_stream(cap_fn) if callable(cap_fn) else False
        self.handle = next(_HEAD_EX_HANDLES)
        _HEAD_EX_OWNERS[self.handle] = self

    def close(self) -> None:
        with suppress(Exception):
            self.runtime.close()

    def declare_rows(
        self,
        rows: int,
        *,
        session,
        coordinator,
        examples: dict | None = None,
        natural_log: bool = False,
        name: str = "glm54.dcp_head_exchange",
    ) -> None:
        """Declare ``all_gather_heads`` and ``lse_reduce_scatter`` plans for ``rows`` to ``session``."""
        from b12x.comm import pcie
        from b12x.preparation import CollectiveRequirement, PreparedCall
        from ignition.preparation.tuning import declare

        rows_i = int(rows)
        if not 0 < rows_i <= self.max_rows:
            raise ValueError(
                f"Glm54DcpHeadExchange rows ({rows_i}) out of bounds [1, {self.max_rows}]"
            )
        nat = bool(natural_log)
        ranks = tuple(dist.get_process_group_ranks(self.runtime.exchange_group))
        ex_map = examples if examples is not None else {}

        if rows_i not in self._ag_plans:
            local_q = declaration_tensor(
                ex_map,
                f"dcp_head_ex.q_local.{rows_i}",
                (rows_i, self.local_heads, 576),
                torch.bfloat16,
                self.device,
            )
            out_q = declaration_tensor(
                ex_map,
                f"dcp_head_ex.q_all.{rows_i}",
                (rows_i, 64, 576),
                torch.bfloat16,
                self.device,
            )
            ag_call = {"local_input": local_q, "out": out_q}
            ag_query = pcie.query_from_runtime(
                self.runtime, surface="DcpAllToAll.all_gather_heads", call=ag_call
            )
            ag_plan = pcie.plan(ag_query, runtime=self.runtime)
            self._ag_plans[rows_i] = ag_plan
            if session is not None:
                ag_name = f"{name}.q_ag.{rows_i}"
                declare(
                    session,
                    (
                        ag_plan.request(
                            name=ag_name,
                            prepare_call=lambda state, c=ag_call, o=out_q, rt=self.runtime: PreparedCall(
                                run=lambda: state.run(**c),
                                output=o,
                                owners=(rt, c["local_input"], o),
                            ),
                            collective=CollectiveRequirement(key=ag_name, ranks=ranks),
                        ),
                    ),
                    coordinator=coordinator,
                )

        lse_key = (rows_i, nat)
        if lse_key not in self._lse_exchanges:
            from hyperflare_recipes.components.head_exchange import PreparedLseReduceScatter

            p_out = declaration_tensor(
                ex_map,
                f"dcp_head_ex.p_out.{rows_i}",
                (rows_i, 64, 512),
                torch.bfloat16,
                self.device,
            )
            p_lse = declaration_tensor(
                ex_map,
                f"dcp_head_ex.p_lse.{rows_i}",
                (rows_i, 64),
                torch.float32,
                self.device,
            )
            out_att = declaration_tensor(
                ex_map,
                f"dcp_head_ex.out_att.{rows_i}",
                (rows_i, self.local_heads, 512),
                torch.bfloat16,
                self.device,
            )
            lse_ex = PreparedLseReduceScatter(
                p_out,
                p_lse,
                out_att,
                runtime=self.runtime,
                session=session,
                coordinator=coordinator,
                name=f"{name}.lse_rs.{rows_i}.nat{int(nat)}",
                is_lse_base_on_e=nat,
            ).functional(session=session)
            self._lse_exchanges[lse_key] = lse_ex

    def _run_q_ag(self, local_q: torch.Tensor, out_q: torch.Tensor) -> None:
        rows = int(local_q.shape[0])
        if not 0 < rows <= self.max_rows:
            raise ValueError(
                f"Glm54DcpHeadExchange Q_AG rows ({rows}) out of bounds [1, {self.max_rows}]"
            )
        plan = self._ag_plans.get(rows)
        if plan is None:
            if local_q.is_cuda and torch.cuda.is_current_stream_capturing():
                raise RuntimeError(
                    f"Glm54DcpHeadExchange Q_AG rows={rows} must be declared via declare_rows() before capture"
                )
            from b12x.comm import pcie

            q = pcie.query_from_runtime(
                self.runtime,
                surface="DcpAllToAll.all_gather_heads",
                call={"local_input": local_q, "out": out_q},
            )
            plan = pcie.plan(q, runtime=self.runtime)
            self._ag_plans[rows] = plan
        cap = getattr(self.runtime, "capture", None)
        if (
            local_q.is_cuda
            and torch.cuda.is_current_stream_capturing()
            and callable(cap)
            and not _runtime_in_capture_context(self.runtime)
        ):
            with enter_runtime_capture(
                self.runtime,
                stream=torch.cuda.current_stream(local_q.device),
                accepts_stream=self._accepts_stream,
            ):
                self.runtime.all_gather_heads(local_q, out=out_q, plan=plan)
        else:
            self.runtime.all_gather_heads(local_q, out=out_q, plan=plan)

    def q_ag(
        self,
        local_q: torch.Tensor,
        *,
        dependencies: tuple[torch.Tensor, ...] = (),
    ) -> torch.Tensor:
        rows = int(local_q.shape[0])
        out_q = torch.empty((rows, 64, 576), dtype=local_q.dtype, device=local_q.device)
        _dcp_q_ag_op(local_q, out_q, [*dependencies, local_q], self.handle)
        return out_q

    def lse_reduce_scatter(
        self,
        partial_out: torch.Tensor,
        partial_lse: torch.Tensor,
        *,
        natural_log: bool = False,
    ) -> torch.Tensor:
        rows = int(partial_out.shape[0])
        if not 0 < rows <= self.max_rows:
            raise ValueError(
                f"Glm54DcpHeadExchange LseRS rows ({rows}) out of bounds [1, {self.max_rows}]"
            )
        key = (rows, bool(natural_log))
        lse_ex = self._lse_exchanges.get(key)
        if lse_ex is None:
            if partial_out.is_cuda and torch.cuda.is_current_stream_capturing():
                raise RuntimeError(
                    f"Glm54DcpHeadExchange LseRS rows={rows} must be declared via declare_rows() before capture"
                )
            self.declare_rows(rows, session=None, coordinator=None, natural_log=bool(natural_log))
            lse_ex = self._lse_exchanges[key]
        return lse_ex(partial_out, partial_lse)

class PreparedGlm54DcpReconstruct:
    """Dynamic ``[0, end_sp)`` SM-P2P prefill slab reconstructor over ``PreparedDynamicDcpReconstruct``."""

    def __init__(
        self,
        *,
        runtime,
        max_superpages: int,
        device: torch.device,
        session=None,
        coordinator=None,
        examples: dict | None = None,
        name: str = "glm54.dcp_kv_reconstruct",
    ) -> None:
        self.runtime = runtime
        self.world_size = int(runtime.world_size)
        self.max_superpages = int(max_superpages)
        self.device = torch.device(device)
        self._zero_i32 = persistent_copy(
            torch.zeros((1,), dtype=torch.int32, device=self.device)
        )
        record_numeric_tensor(self._zero_i32)
        self._latent_page_bytes = PAGE_RECORDS * LATENT_RECORD_BYTES  # 41,984
        self._latent_op = PreparedDynamicDcpReconstruct(
            max_superpages=self.max_superpages,
            local_page_bytes=self._latent_page_bytes,
            group_bytes=LATENT_RECORD_BYTES,
            planar_index=False,
            runtime=runtime,
            session=session,
            device=self.device,
            dst_shape=(self.max_superpages * self.world_size, self._latent_page_bytes),
            coordinator=coordinator,
            name=f"{name}.latent",
            examples=examples,
            example_label="latent",
            require_session_on_cuda=False,
        )
        self._index_op = PreparedDynamicDcpReconstruct(
            max_superpages=self.max_superpages,
            local_page_bytes=_INDEX_PAGE_BYTES,
            group_bytes=_INDEX_PAGE_BYTES,
            planar_index=False,
            runtime=runtime,
            session=session,
            device=self.device,
            dst_shape=(self.max_superpages * self.world_size, _INDEX_PAGE_BYTES),
            coordinator=coordinator,
            name=f"{name}.index",
            examples=examples,
            example_label="index",
            require_session_on_cuda=False,
        )

    def declare(
        self,
        *,
        session,
        coordinator,
        examples: dict | None = None,
        name: str = "glm54.dcp_kv_reconstruct",
    ) -> None:
        """Declare latent (656 B) and index (8448 B) reconstruction plans to ``session``."""
        self._latent_op.declare(
            session=session,
            coordinator=coordinator,
            examples=examples,
            name=f"{name}.latent",
        )
        self._index_op.declare(
            session=session,
            coordinator=coordinator,
            examples=examples,
            name=f"{name}.index",
        )

    def reconstruct_latent(
        self,
        cache: torch.Tensor,
        page_table: torch.Tensor,
        end_sp: torch.Tensor,
        dst: torch.Tensor,
        *,
        dependencies: tuple[torch.Tensor, ...] = (),
    ) -> torch.Tensor:
        self._latent_op(
            cache.view(cache.shape[0], self._latent_page_bytes),
            page_table[:1].contiguous(),
            dst.view(self.max_superpages * self.world_size, self._latent_page_bytes),
            self._zero_i32,
            end_sp.to(torch.int32).view(1).contiguous(),
            dependencies=dependencies,
        )
        return dst

    def reconstruct_index(
        self,
        cache: torch.Tensor,
        page_table: torch.Tensor,
        end_sp: torch.Tensor,
        raw_scratch: torch.Tensor,
        dst: torch.Tensor,
        *,
        dependencies: tuple[torch.Tensor, ...] = (),
    ) -> torch.Tensor:
        end_i32 = end_sp.to(torch.int32).view(1).contiguous()
        self._index_op(
            cache.view(cache.shape[0], _INDEX_PAGE_BYTES),
            page_table[:1].contiguous(),
            raw_scratch.view(self.max_superpages * self.world_size, _INDEX_PAGE_BYTES),
            self._zero_i32,
            end_i32,
            dependencies=dependencies,
        )
        _repack_dcp_index_pages_op(
            raw_scratch.view(-1),
            dst.view(-1),
            end_i32,
            self.max_superpages,
            self.world_size,
        )
        return dst


def warmup_dcp_kernels(
    device: torch.device,
    *,
    dcp_size: int = DCP_DEGREE,
    max_blocks: int = 4,
) -> None:
    """Warm up GLM-5.4 DCP Triton kernels once before graph capture."""
    if device.type != "cuda":
        return
    max_w = LOOP_SWA_WINDOW // dcp_size
    block_w = triton.next_power_of_2(max(1, max_w))
    block_k = triton.next_power_of_2(max(1, INDEX_TOPK))
    with torch.cuda.device(device):
        pos = torch.zeros((1,), dtype=torch.int64, device=device)
        req = torch.zeros((1,), dtype=torch.int32, device=device)
        slots = torch.zeros((1,), dtype=torch.int64, device=device)
        rank_t = torch.zeros((1,), dtype=torch.int64, device=device)
        swa_idx = torch.empty((1, max_w), dtype=torch.int32, device=device)
        swa_len = torch.empty((1,), dtype=torch.int32, device=device)
        _init_triton_handles(
            warmup_triton(
                _build_dcp_swa_ring_indices_kernel,
                (pos, req, slots, rank_t, swa_idx, swa_len, 1, max_w),
                (1,),
                ring_capacity=LOOP_SWA_WINDOW,
                window_size=LOOP_SWA_WINDOW,
                dcp_size=int(dcp_size),
                max_extra_width=max_w,
                BLOCK_W=block_w,
            )
        )
        g_topk = torch.zeros((1, INDEX_TOPK), dtype=torch.int32, device=device)
        bt = torch.zeros((1, max(1, int(max_blocks))), dtype=torch.int32, device=device)
        out_p = torch.empty((1, INDEX_TOPK), dtype=torch.int32, device=device)
        out_l = torch.empty((1,), dtype=torch.int32, device=device)
        _init_triton_handles(
            warmup_triton(
                _dcp_filter_global_topk_kernel,
                (
                    g_topk,
                    pos,
                    req,
                    bt,
                    rank_t,
                    out_p,
                    out_l,
                    1,
                    INDEX_TOPK,
                    max(1, int(max_blocks)),
                    INDEX_TOPK,
                ),
                (1,),
                max_blocks=max(1, int(max_blocks)),
                topk_width=INDEX_TOPK,
                dcp_size=int(dcp_size),
                page_tokens=PAGE_RECORDS * int(dcp_size),
                page_records=PAGE_RECORDS,
                BLOCK_K=block_k,
            )
        )
        raw_idx = torch.zeros((dcp_size * _INDEX_PAGE_BYTES,), dtype=torch.uint8, device=device)
        dst_idx = torch.zeros_like(raw_idx)
        end_sp = torch.ones((1,), dtype=torch.int32, device=device)
        qsl = torch.tensor([0, 1], dtype=torch.int32, device=device)
        c_slots = torch.empty((1,), dtype=torch.int64, device=device)
        _init_triton_handles(
            warmup_triton(
                _build_dcp_chunk_swa_slots_kernel,
                (pos, req, qsl, rank_t, c_slots, swa_idx, swa_len, 1, 1, max_w),
                (1,),
                DCP_SIZE=int(dcp_size),
                WINDOW=LOOP_SWA_WINDOW,
                MAX_OWNED=max_w,
                BLOCK_K=block_w,
            )
        )
        _init_triton_handles(
            warmup_triton(
                _repack_dcp_index_pages_kernel,
                (raw_idx.view(torch.int32), dst_idx.view(torch.int32), end_sp),
                (1,),
                dcp_size=int(dcp_size),
                page_records=PAGE_RECORDS,
                data_words=_INDEX_DATA_WORDS,
                page_data_words=_INDEX_PAGE_DATA_WORDS,
                page_words=_INDEX_PAGE_WORDS,
                recs_per_rank=PAGE_RECORDS // int(dcp_size),
                num_warps=4,
            )
        )
        lin_u64 = torch.zeros((1, _LATENT_RECORD_U64), dtype=torch.int64, device=device)
        buf_u64 = torch.zeros((1, _LATENT_RECORD_U64), dtype=torch.int64, device=device)
        _init_triton_handles(
            warmup_triton(
                _gather_current_latents_kernel,
                (lin_u64, pos, buf_u64, 1),
                (1,),
                RECORD_U64=_LATENT_RECORD_U64,
                BLOCK_U64=_LATENT_BLOCK_U64,
                num_warps=4,
            )
        )
        _init_triton_handles(
            warmup_triton(
                _scatter_current_latents_kernel,
                (buf_u64, pos, lin_u64, 1),
                (1,),
                RECORD_U64=_LATENT_RECORD_U64,
                BLOCK_U64=_LATENT_BLOCK_U64,
                num_warps=4,
            )
        )


@dataclass(frozen=True)
class Glm54DcpContext:
    """Shared TP=4 Pure Interleaved DCP=4 runtime resources for one GLM-5.4 rank."""

    dcp_size: int
    rank: int
    rank_tensor: torch.Tensor  # persistent_copy int64 [1]
    max_superpages: int
    head_exchange: Glm54DcpHeadExchange
    topk_owner: object  # PCIeDCPTopKOwnerExchange(topk=2048)
    topk_allgather: object  # PCIeSmP2PAllGather for raw int32 owner top-2048 broadcast
    kv_reconstruct_runtime: object  # PCIeDCPKVReconstruct
    kv_reconstruct: PreparedGlm54DcpReconstruct
    identity_page_table: torch.Tensor  # persistent_copy int32 [1, max_superpages * 4]
    coordinator: object
    examples: dict

    @classmethod
    def create(
        cls,
        *,
        group: dist.ProcessGroup,
        device: torch.device,
        max_decode_rows: int,
        max_superpages: int,
        coordinator,
        ipc=None,
    ) -> Glm54DcpContext:
        from b12x.comm.pcie.pcie_dcp_kv_reconstruct import PCIeDCPKVReconstruct
        from b12x.comm.pcie.pcie_dcp_topk import PCIeDCPTopKOwnerExchange
        from hyperflare_recipes.components.collectives import create_sm_all_gather_runtime

        rank = dist.get_rank(group=group)
        world_size = dist.get_world_size(group=group)
        if world_size != DCP_DEGREE:
            raise ValueError(
                f"GLM-5.4 Pure DCP requires world_size={DCP_DEGREE}, got {world_size}"
            )

        created: list[object] = []
        try:
            rank_t = persistent_copy(torch.tensor([rank], dtype=torch.int64, device=device))
            record_numeric_tensor(rank_t)
            id_pt = persistent_copy(
                torch.arange(max_superpages * world_size, dtype=torch.int32, device=device).unsqueeze(0)
            )
            record_numeric_tensor(id_pt)
            head_ex = Glm54DcpHeadExchange(
                group=group,
                device=device,
                max_rows=max(8, int(max_decode_rows)),
                ipc=ipc,
            )
            created.append(head_ex)
            topk_owner = PCIeDCPTopKOwnerExchange.from_exchange_group(
                exchange_group=group,
                device=device,
                max_rows=max(8, int(max_decode_rows)),
                topk=INDEX_TOPK,
                stream_affine=False,
                ipc=ipc,
            )
            created.append(topk_owner)
            max_owner_rows = -(-max(8, int(max_decode_rows)) // world_size)
            topk_ag_bytes = max_owner_rows * INDEX_TOPK * 4 * world_size
            topk_allgather = create_sm_all_gather_runtime(
                group,
                device,
                max_bytes=topk_ag_bytes,
                ipc=ipc,
                block_limit=16,
                stream_affine=False,
            )
            created.append(topk_allgather)
            kv_recon_rt = PCIeDCPKVReconstruct.from_exchange_group(
                exchange_group=group,
                device=device,
                max_shard_bytes=8 << 20,
                ipc=ipc,
                stream_affine=False,
            )
            created.append(kv_recon_rt)
            kv_recon = PreparedGlm54DcpReconstruct(
                runtime=kv_recon_rt,
                max_superpages=max_superpages,
                device=device,
            )
            warmup_dcp_kernels(device, dcp_size=world_size, max_blocks=max_superpages)
            return cls(
                dcp_size=world_size,
                rank=rank,
                rank_tensor=rank_t,
                max_superpages=int(max_superpages),
                head_exchange=head_ex,
                topk_owner=topk_owner,
                topk_allgather=topk_allgather,
                kv_reconstruct_runtime=kv_recon_rt,
                kv_reconstruct=kv_recon,
                identity_page_table=id_pt,
                coordinator=coordinator,
                examples={},
            )
        except Exception:
            for resource in reversed(created):
                close = getattr(resource, "close", None)
                if callable(close):
                    with suppress(Exception):
                        close()
            raise

    def release_declaration_examples(self) -> None:
        """Drop cached declaration tensors (e.g., 788 MiB/rank recon examples) after tuning."""
        self.examples.clear()

    def close(self) -> None:
        """Release IPC runtimes owned by this DCP context."""
        self.examples.clear()
        for resource in (
            self.kv_reconstruct_runtime,
            self.topk_allgather,
            self.topk_owner,
            self.head_exchange,
        ):
            close = getattr(resource, "close", None)
            if callable(close):
                with suppress(Exception):
                    close()

    def capture_collectives(self) -> tuple[object, ...]:
        return (
            self.head_exchange.runtime,
            self.topk_allgather,
            self.kv_reconstruct_runtime,
        )

    def close_resources(self) -> tuple[object, ...]:
        return (
            self.head_exchange,
            self.topk_owner,
            self.topk_allgather,
            self.kv_reconstruct_runtime,
        )


__all__ = [
    "DCP_DEGREE",
    "DCP_PAGE_TOKENS",
    "DCP_SWA_EXTRA_WIDTH",
    "Glm54DcpContext",
    "Glm54DcpHeadExchange",
    "PreparedGlm54DcpReconstruct",
    "build_dcp_chunk_swa_slots_op",
    "build_dcp_swa_indices",
    "compute_dcp_local_visible",
    "compute_dcp_token_slots",
    "dcp_filter_global_topk_op",
    "dcp_page_tokens",
    "dcp_topology_error",
    "gather_current_latents_op",
    "scatter_current_latents_op",
    "validate_dcp_topology",
    "warmup_dcp_kernels",
]
