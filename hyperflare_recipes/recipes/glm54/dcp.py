# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Near-zero-tax Interleaved Decode Context Parallelism (DCP=9) for GLM-5.4 1M context.

Design invariants (0-ULP lossless precision contract):
  1. **Interleaved KV ownership:** Global token ``pos`` belongs exclusively to
     rank ``owner = pos % dcp_size`` at rank-local index ``local = pos // dcp_size``.
  2. **Superpage geometry & Helios alignment:** Each logical superpage spans
     ``page_tokens = 64 * dcp_size`` global tokens (``576`` for DCP=9), backed by
     ``64`` local records per rank (``3.29 MiB/page``). Because Helios enforces
     ``max_sequence_tokens % page_tokens == 0``, DCP=9 aligned 1M context is
     ``1,048,320 = 1,820 * 576`` (99.976% of ``1,048,576``, ``5.85 GiB/GPU``).
  3. **Cycle-1 SWA 9-way filter (both direct ring AND speculative/prefill chunk staging):**
     Every rank writes active chunk slots cleanly (preserving ring durability and
     speculative rollback), while ``out_indices`` strictly filters to rank-owned
     positions ``p % 9 == dcp_rank`` padded to 16-byte aligned width ``16``
     (matching ``SparseMLA`` ``caps.max_extra_width = 16``), preventing 9x SWA
     over-counting across ``LseReduceScatter``.
  4. **Exact 64-head (8 + 8*7) wire compaction:** On TP=9, Rank 0 owns 8 real heads
     and Ranks 1..8 own 7 real heads (slot 7 zero-padded), cutting both
     ``AllGatherHeads`` and ``LseReduceScatter`` wire payloads by 12.5% with 0-ULP
     exact parity and uniform rank-agnostic tensor shapes for Ignition AOT.
  5. **Real SM120 PTX / 1D Bulk TMA L2 weight prefetch (``evict_normal``):**
     Uses non-eliminable ``is_pure=False`` PTX ``cp.async.bulk.prefetch.L2.global``
     (``UBLKPF.L2``, 12-16 CTAs x 1 warp, 0 regs, 0 SMEM, 100% 32B sectors) and
     ``prefetch.global.L2`` (``CCTL.E.PF2``), plus a strided-head variant for
     ``kv_b_v`` (8 contiguous 256 KiB slices) and a lightweight execution-order
     anchor so TorchInductor never reorders or CSE-eliminates prefetches.
"""

from __future__ import annotations

import math

import torch
import triton
import triton.language as tl

from ignition.preparation.triton import warmup_triton

from .contract import LOOP_SWA_WINDOW, PAGE_RECORDS

DCP_MAX_CONTEXT = 1_048_576
DCP9_PAGE_TOKENS = PAGE_RECORDS * 9  # 576
# Largest multiple of 576 <= 1,048,576 (satisfies Helios catalog.rs exact divisibility).
DCP9_ALIGNED_MAX_CONTEXT = (DCP_MAX_CONTEXT // DCP9_PAGE_TOKENS) * DCP9_PAGE_TOKENS  # 1,048,320
SUPPORTED_DCP_DEGREES = (1, 9)
# 16-byte aligned extra_selected_indices width covering ceil(128 / 9) == 15 owned SWA tokens.
DCP_SWA_EXTRA_WIDTH = 16


def dcp_page_tokens(dcp_size: int) -> int:
    """Logical global tokens covered by one rank-local 64-record KV page."""
    if type(dcp_size) is not int or dcp_size not in SUPPORTED_DCP_DEGREES:
        raise ValueError(f"GLM-5.4 DCP size must be in {SUPPORTED_DCP_DEGREES}, got {dcp_size!r}")
    return PAGE_RECORDS * dcp_size


def dcp_aligned_context(context: int, dcp_size: int) -> int:
    """Round ``context`` down to the nearest ``dcp_page_tokens(dcp_size)`` multiple."""
    pt = dcp_page_tokens(dcp_size)
    if type(context) is not int or context < pt or context > DCP_MAX_CONTEXT:
        raise ValueError(f"GLM-5.4 context must be in [{pt}, {DCP_MAX_CONTEXT}], got {context!r}")
    return (context // pt) * pt


def dcp_pages_for_context(context: int, dcp_size: int) -> int:
    """Physical superpage count covering ``context`` logical tokens."""
    if type(context) is not int or not 1 <= context <= DCP_MAX_CONTEXT:
        raise ValueError(f"GLM-5.4 context must be in [1, {DCP_MAX_CONTEXT}], got {context!r}")
    return math.ceil(context / dcp_page_tokens(dcp_size))


def dcp_head_span(rank: int, world_size: int = 9, total_heads: int = 64) -> tuple[int, int, int]:
    """Return ``(head_start, head_end, real_heads)`` for exact 64H (8 + 8*7) compaction."""
    if world_size == 9 and total_heads == 64:
        if rank == 0:
            return 0, 8, 8
        start = 8 + 7 * (rank - 1)
        return start, start + 7, 7
    if total_heads % world_size != 0:
        raise ValueError(f"unsupported head count {total_heads} for world_size={world_size}")
    width = total_heads // world_size
    return rank * width, (rank + 1) * width, width


def compute_dcp_token_slots(
    positions: torch.Tensor,
    block_table: torch.Tensor,
    requests: torch.Tensor,
    *,
    dcp_rank: int | torch.Tensor,
    dcp_size: int,
    page_tokens: int | None = None,
    max_context: int | None = None,
) -> torch.Tensor:
    """Map global token positions to rank-local interleaved KV slots (``-1`` if unowned/invalid).

    Masks invalid ``positions`` (``< 0`` or ``>= max_context``) AND invalid ``requests``
    (``< 0`` or ``>= block_table.shape[0]``) before indexing ``block_table``.
    """
    resolved_page_tokens = dcp_page_tokens(dcp_size) if page_tokens is None else page_tokens
    if resolved_page_tokens != PAGE_RECORDS * dcp_size:
        raise ValueError(
            f"DCP page_tokens ({resolved_page_tokens}) must equal {PAGE_RECORDS} * dcp_size ({dcp_size})"
        )
    cap = (DCP9_ALIGNED_MAX_CONTEXT if dcp_size == 9 else DCP_MAX_CONTEXT) if max_context is None else int(max_context)
    req_i64 = requests.to(torch.int64)
    num_seqs = block_table.shape[0]
    live = (positions >= 0) & (positions < cap) & (req_i64 >= 0) & (req_i64 < num_seqs)
    safe_pos = positions.clamp(0, cap - 1).to(torch.int64)
    if dcp_size == 1:
        owned = live
        local_pos = safe_pos
    else:
        rank_i64 = (
            dcp_rank.to(torch.int64)
            if isinstance(dcp_rank, torch.Tensor)
            else int(dcp_rank)
        )
        owned = live & ((safe_pos % dcp_size) == rank_i64)
        local_pos = safe_pos // dcp_size
    page_idx = local_pos // PAGE_RECORDS
    page_off = local_pos - page_idx * PAGE_RECORDS
    max_blocks = block_table.shape[1]
    in_bounds = owned & (page_idx < max_blocks)
    safe_req = req_i64.clamp(0, max(0, num_seqs - 1))
    safe_col = page_idx.clamp_max(max(0, max_blocks - 1))
    physical_page = block_table[safe_req, safe_col].to(torch.int64)
    return torch.where(
        in_bounds & (physical_page >= 0),
        physical_page * PAGE_RECORDS + page_off,
        -1,
    )


def compute_dcp_local_visible(
    positions: torch.Tensor,
    *,
    dcp_rank: int | torch.Tensor,
    dcp_size: int,
    max_context: int | None = None,
) -> torch.Tensor:
    """Return per-token count of rank-owned visible KV records in ``[0, pos]`` (int32)."""
    cap = (DCP9_ALIGNED_MAX_CONTEXT if dcp_size == 9 else DCP_MAX_CONTEXT) if max_context is None else int(max_context)
    live = positions >= 0
    clamped = positions.clamp(0, cap - 1).to(torch.int64)
    if dcp_size == 1:
        return torch.where(live, clamped + 1, 0).to(torch.int32)
    rank_i64 = (
        dcp_rank.to(torch.int64)
        if isinstance(dcp_rank, torch.Tensor)
        else int(dcp_rank)
    )
    # Count of p in [0, clamped] with p % dcp_size == rank:
    # floor((clamped - rank) / dcp_size) + 1 when clamped >= rank, else 0.
    count = torch.where(
        live & (clamped >= rank_i64),
        (clamped - rank_i64) // dcp_size + 1,
        0,
    )
    return count.to(torch.int32)


@triton.jit(do_not_specialize=("num_seqs", "out_stride"))
def _build_dcp_swa_indices_kernel(
    positions_ptr,
    requests_ptr,
    state_slots_ptr,
    memory_capacity_ptr,
    dcp_rank_ptr,
    out_indices_ptr,
    out_lengths_ptr,
    num_seqs,
    out_stride,
    DCP_SIZE: tl.constexpr,
    WINDOW: tl.constexpr,
    RING_CAP: tl.constexpr,
    MAX_OWNED: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """Build rank-owned Cycle-1 SWA direct-ring slots (``p % DCP_SIZE == dcp_rank``) per token."""
    t = tl.program_id(0).to(tl.int64)
    k = tl.arange(0, BLOCK_K)
    out_mask = k < MAX_OWNED
    row_out = out_indices_ptr + t * out_stride

    pos = tl.load(positions_ptr + t).to(tl.int64)
    req = tl.load(requests_ptr + t).to(tl.int64)
    valid_row = (pos >= 0) & (req >= 0) & (req < num_seqs)
    if not valid_row:
        tl.store(row_out + k, tl.full((BLOCK_K,), -1, dtype=tl.int32), mask=out_mask)
        tl.store(out_lengths_ptr + t, tl.zeros((), dtype=tl.int32))
        return

    state_slot = tl.load(state_slots_ptr + req).to(tl.int64)
    mem_cap = tl.load(memory_capacity_ptr).to(tl.int64)
    if (state_slot <= 0) | (state_slot >= mem_cap):
        tl.store(row_out + k, tl.full((BLOCK_K,), -1, dtype=tl.int32), mask=out_mask)
        tl.store(out_lengths_ptr + t, tl.zeros((), dtype=tl.int32))
        return

    dcp_rank = tl.load(dcp_rank_ptr).to(tl.int64)
    win_start = tl.maximum(pos - WINDOW + 1, 0)
    rem = (dcp_rank - (win_start % DCP_SIZE) + DCP_SIZE) % DCP_SIZE
    first_owned = win_start + rem
    if first_owned > pos:
        tl.store(row_out + k, tl.full((BLOCK_K,), -1, dtype=tl.int32), mask=out_mask)
        tl.store(out_lengths_ptr + t, tl.zeros((), dtype=tl.int32))
        return

    count = ((pos - first_owned) // DCP_SIZE + 1).to(tl.int32)
    p = first_owned + k.to(tl.int64) * DCP_SIZE
    valid = k < count
    slot = tl.where(valid, state_slot * RING_CAP + (p % RING_CAP), -1).to(tl.int32)
    tl.store(row_out + k, slot, mask=out_mask)
    tl.store(out_lengths_ptr + t, count)


@torch.library.custom_op(
    "flare::glm54_build_dcp_swa_indices",
    mutates_args=("out_indices", "out_lengths"),
)
def build_dcp_swa_indices_op(
    positions: torch.Tensor,
    requests: torch.Tensor,
    state_slots: torch.Tensor,
    memory_capacity: torch.Tensor,
    dcp_rank: torch.Tensor,
    out_indices: torch.Tensor,
    out_lengths: torch.Tensor,
    dcp_size: int,
    window: int,
    ring_cap: int,
) -> None:
    rows = int(positions.numel())
    if rows <= 0:
        return
    num_seqs = int(state_slots.numel())
    max_owned = int(out_indices.shape[1])
    min_owned = math.ceil(int(window) / int(dcp_size))
    if max_owned < min_owned:
        raise ValueError(
            f"DCP SWA out_indices width ({max_owned}) must be >= ceil({window}/{dcp_size}) = {min_owned}"
        )
    block_k = max(16, triton.next_power_of_2(max_owned))
    _build_dcp_swa_indices_kernel[(rows,)](
        positions,
        requests,
        state_slots,
        memory_capacity,
        dcp_rank,
        out_indices,
        out_lengths,
        num_seqs,
        out_indices.stride(0),
        DCP_SIZE=int(dcp_size),
        WINDOW=int(window),
        RING_CAP=int(ring_cap),
        MAX_OWNED=max_owned,
        BLOCK_K=block_k,
        num_warps=2,
    )


@build_dcp_swa_indices_op.register_fake
def _build_dcp_swa_indices_fake(
    positions,
    requests,
    state_slots,
    memory_capacity,
    dcp_rank,
    out_indices,
    out_lengths,
    dcp_size,
    window,
    ring_cap,
) -> None:
    return None


@triton.jit(do_not_specialize=("num_seqs", "total_tokens", "out_indices_stride"))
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
    """Build transient chunk-SWA write slots (all active tokens) + DCP-filtered causal window indices.

    Exact match to ``stack.py::_build_chunk_swa_slots_kernel`` slot addressing:
      - ``out_slots[t] = num_seqs * WINDOW + t`` for every active token so ring staging,
        speculative commit/rollback, and snapshots remain bit-identical across ranks.
      - ``out_indices[t, :MAX_OWNED]`` contains ONLY positions ``p in [win_start, pos]``
        satisfying ``p % DCP_SIZE == dcp_rank``, mapping ``p < start_pos`` into
        ``req * WINDOW + (p - prior_start_pos)`` and ``p >= start_pos`` into
        ``num_seqs * WINDOW + q_start + (p - start_pos)``.
    """
    t = tl.program_id(0).to(tl.int64)
    k = tl.arange(0, BLOCK_K)
    out_mask = k < MAX_OWNED
    idx_row = out_indices_ptr + t * out_indices_stride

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

    count = ((pos - first_owned) // DCP_SIZE + 1).to(tl.int32)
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
    if rows <= 0:
        return
    num_seqs = int(query_start_loc.numel()) - 1
    max_owned = int(out_indices.shape[1])
    min_owned = math.ceil(int(window) / int(dcp_size))
    if max_owned < min_owned:
        raise ValueError(
            f"DCP chunk SWA out_indices width ({max_owned}) must be >= ceil({window}/{dcp_size}) = {min_owned}"
        )
    block_k = max(16, triton.next_power_of_2(max_owned))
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
        out_indices.stride(0),
        DCP_SIZE=int(dcp_size),
        WINDOW=int(window),
        MAX_OWNED=max_owned,
        BLOCK_K=block_k,
        num_warps=2,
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


@triton.jit
def _l2_prefetch_tma_kernel(
    base_ptr_u8,
    nbytes,
    NUM_CTAS: tl.constexpr,
    CHUNK_BYTES: tl.constexpr,
):
    """SM120 1D Bulk TMA L2 prefetch (``cp.async.bulk.prefetch.L2.global`` -> ``UBLKPF.L2``).

    Runs ``NUM_CTAS`` (12-16) single-warp CTAs where lane 0 issues 1D bulk TMA L2
    prefetches of ``CHUNK_BYTES`` (4 KiB or 16 KiB) with ``evict_normal`` semantics:
    0 register pressure, 0 SMEM, 0 L1 pollution, 100% 32B sector coverage, non-DCE-able
    (``is_pure=False``).
    """
    pid = tl.program_id(0).to(tl.int64)
    lane = tl.arange(0, 32).to(tl.uint32)
    base_addr = base_ptr_u8.to(tl.int64)
    aligned_end = (nbytes // 16) * 16
    total_chunks = (aligned_end + CHUNK_BYTES - 1) // CHUNK_BYTES
    num_iters = (total_chunks + NUM_CTAS - 1) // NUM_CTAS
    for i in range(num_iters):
        chunk_idx = pid + i * NUM_CTAS
        off = chunk_idx * CHUNK_BYTES
        rem = aligned_end - off
        if rem > 0:
            sz = tl.minimum(rem, CHUNK_BYTES).to(tl.uint32)
            addr = base_addr + off
            # Broadcast scalar addr/sz across the 32-lane warp; only lane 0 fires UBLKPF.L2.
            addr_v = tl.full((32,), addr, dtype=tl.int64)
            sz_v = tl.full((32,), sz, dtype=tl.uint32)
            _ = tl.inline_asm_elementwise(
                asm=(
                    "{\n"
                    "  .reg .pred %p0;\n"
                    "  setp.eq.u32 %p0, $3, 0;\n"
                    "  @%p0 cp.async.bulk.prefetch.L2.global [$1], $2;\n"
                    "  mov.u32 $0, 0;\n"
                    "}"
                ),
                constraints="=r,l,r,r",
                args=[addr_v, sz_v, lane],
                dtype=tl.uint32,
                is_pure=False,
                pack=1,
            )


@triton.jit
def _l2_prefetch_cctl_kernel(
    base_ptr_u8,
    nbytes,
    NUM_CTAS: tl.constexpr,
    BLOCK_LINES: tl.constexpr,
    LINE_STRIDE: tl.constexpr,
):
    """SM120 PTX ``prefetch.global.L2`` (``CCTL.E.PF2``) read-only L2 prefetcher."""
    pid = tl.program_id(0).to(tl.int64)
    base_addr = base_ptr_u8.to(tl.int64)
    total_lines = (nbytes + LINE_STRIDE - 1) // LINE_STRIDE
    lanes = tl.arange(0, BLOCK_LINES).to(tl.int64)
    step = NUM_CTAS * BLOCK_LINES
    base = pid * BLOCK_LINES + lanes
    num_iters = (total_lines + step - 1) // step
    for i in range(num_iters):
        line_idx = base + i * step
        off = line_idx * LINE_STRIDE
        valid = (off < nbytes).to(tl.uint32)
        addr = base_addr + tl.where(off < nbytes, off, 0)
        _ = tl.inline_asm_elementwise(
            asm=(
                "{\n"
                "  .reg .pred %p0;\n"
                "  setp.ne.u32 %p0, $2, 0;\n"
                "  @%p0 prefetch.global.L2 [$1];\n"
                "  mov.u32 $0, 0;\n"
                "}"
            ),
            constraints="=r,l,r",
            args=[addr, valid],
            dtype=tl.uint32,
            is_pure=False,
            pack=1,
        )


@triton.jit
def _l2_prefetch_strided_tma_kernel(
    base_ptr_u8,
    slice_stride_bytes,
    slice_bytes,
    num_slices,
    CHUNK_BYTES: tl.constexpr,
):
    """SM120 1D Bulk TMA L2 prefetch over ``num_slices`` contiguous strided head slices (e.g., ``kv_b_v``)."""
    s_idx = tl.program_id(0).to(tl.int64)
    if s_idx >= num_slices:
        return
    lane = tl.arange(0, 32).to(tl.uint32)
    slice_base = base_ptr_u8.to(tl.int64) + s_idx * slice_stride_bytes
    aligned_len = (slice_bytes // 16) * 16
    num_chunks = (aligned_len + CHUNK_BYTES - 1) // CHUNK_BYTES
    for c in range(num_chunks):
        off = c * CHUNK_BYTES
        rem = aligned_len - off
        if rem > 0:
            sz = tl.minimum(rem, CHUNK_BYTES).to(tl.uint32)
            addr_v = tl.full((32,), slice_base + off, dtype=tl.int64)
            sz_v = tl.full((32,), sz, dtype=tl.uint32)
            _ = tl.inline_asm_elementwise(
                asm=(
                    "{\n"
                    "  .reg .pred %p0;\n"
                    "  setp.eq.u32 %p0, $3, 0;\n"
                    "  @%p0 cp.async.bulk.prefetch.L2.global [$1], $2;\n"
                    "  mov.u32 $0, 0;\n"
                    "}"
                ),
                constraints="=r,l,r,r",
                args=[addr_v, sz_v, lane],
                dtype=tl.uint32,
                is_pure=False,
                pack=1,
            )


@torch.library.custom_op(
    "flare::glm54_l2_prefetch_tma",
    mutates_args=("order_token",),
)
def l2_prefetch_tma_op(
    weight_u8: torch.Tensor,
    order_token: torch.Tensor,
    max_bytes: int = 0,
    num_ctas: int = 16,
    chunk_bytes: int = 16384,
) -> None:
    """Warm SM120 L2 with up to ``max_bytes`` of a contiguous 1D uint8 weight view via 1D Bulk TMA."""
    del order_token
    nbytes = int(weight_u8.numel())
    if max_bytes > 0 and max_bytes < nbytes:
        nbytes = int(max_bytes)
    nbytes = (nbytes // 16) * 16
    if nbytes <= 0:
        return
    ctas = max(1, min(int(num_ctas), 32))
    cbytes = 4096 if chunk_bytes <= 4096 else 16384
    _l2_prefetch_tma_kernel[(ctas,)](
        weight_u8,
        nbytes,
        NUM_CTAS=ctas,
        CHUNK_BYTES=cbytes,
        num_warps=1,
    )


@l2_prefetch_tma_op.register_fake
def _l2_prefetch_tma_fake(weight_u8, order_token, max_bytes=0, num_ctas=16, chunk_bytes=16384) -> None:
    return None


@torch.library.custom_op(
    "flare::glm54_l2_prefetch_cctl",
    mutates_args=("order_token",),
)
def l2_prefetch_cctl_op(
    weight_u8: torch.Tensor,
    order_token: torch.Tensor,
    max_bytes: int = 0,
    num_ctas: int = 16,
    line_stride: int = 128,
) -> None:
    """Warm SM120 L2 via ``prefetch.global.L2`` (``CCTL.E.PF2``) at ``line_stride`` (32 or 128B)."""
    del order_token
    nbytes = int(weight_u8.numel())
    if max_bytes > 0 and max_bytes < nbytes:
        nbytes = int(max_bytes)
    if nbytes <= 0:
        return
    ctas = max(1, min(int(num_ctas), 64))
    stride = 32 if line_stride <= 32 else 128
    _l2_prefetch_cctl_kernel[(ctas,)](
        weight_u8,
        nbytes,
        NUM_CTAS=ctas,
        BLOCK_LINES=256,
        LINE_STRIDE=stride,
        num_warps=4,
    )


@l2_prefetch_cctl_op.register_fake
def _l2_prefetch_cctl_fake(weight_u8, order_token, max_bytes=0, num_ctas=16, line_stride=128) -> None:
    return None


@torch.library.custom_op(
    "flare::glm54_l2_prefetch_strided_tma",
    mutates_args=("order_token",),
)
def l2_prefetch_strided_tma_op(
    base_u8: torch.Tensor,
    order_token: torch.Tensor,
    slice_stride_bytes: int,
    slice_bytes: int,
    num_slices: int,
    chunk_bytes: int = 16384,
) -> None:
    """Warm SM120 L2 for strided head views (e.g., ``kv_b_v`` = 8 slices x 256 KiB)."""
    del order_token
    if num_slices <= 0 or slice_bytes < 16:
        return
    cbytes = 4096 if chunk_bytes <= 4096 else 16384
    _l2_prefetch_strided_tma_kernel[(int(num_slices),)](
        base_u8,
        int(slice_stride_bytes),
        int(slice_bytes),
        int(num_slices),
        CHUNK_BYTES=cbytes,
        num_warps=1,
    )


@l2_prefetch_strided_tma_op.register_fake
def _l2_prefetch_strided_tma_fake(
    base_u8, order_token, slice_stride_bytes, slice_bytes, num_slices, chunk_bytes=16384
) -> None:
    return None


def warmup_dcp_kernels(
    device: torch.device,
    *,
    dcp_size: int = 9,
    window: int = LOOP_SWA_WINDOW,
    extra_width: int = DCP_SWA_EXTRA_WIDTH,
) -> None:
    block_k = max(16, triton.next_power_of_2(extra_width))
    pos = torch.zeros((1,), dtype=torch.int64, device=device)
    req = torch.zeros((1,), dtype=torch.int32, device=device)
    qsl = torch.tensor([0, 1], dtype=torch.int32, device=device)
    st = torch.ones((1,), dtype=torch.int64, device=device)
    mcap = torch.tensor([2], dtype=torch.int64, device=device)
    rk = torch.zeros((1,), dtype=torch.int32, device=device)
    oslots = torch.full((1,), -1, dtype=torch.int64, device=device)
    oi = torch.full((1, extra_width), -1, dtype=torch.int32, device=device)
    ol = torch.zeros((1,), dtype=torch.int32, device=device)
    warmup_triton(
        _build_dcp_swa_indices_kernel,
        (pos, req, st, mcap, rk, oi, ol, 1, extra_width),
        (1,),
        DCP_SIZE=dcp_size,
        WINDOW=window,
        RING_CAP=window,
        MAX_OWNED=extra_width,
        BLOCK_K=block_k,
        num_warps=2,
    )
    warmup_triton(
        _build_dcp_chunk_swa_slots_kernel,
        (pos, req, qsl, rk, oslots, oi, ol, 1, 1, extra_width),
        (1,),
        DCP_SIZE=dcp_size,
        WINDOW=window,
        MAX_OWNED=extra_width,
        BLOCK_K=block_k,
        num_warps=2,
    )


__all__ = [
    "DCP9_ALIGNED_MAX_CONTEXT",
    "DCP9_PAGE_TOKENS",
    "DCP_MAX_CONTEXT",
    "DCP_SWA_EXTRA_WIDTH",
    "SUPPORTED_DCP_DEGREES",
    "build_dcp_chunk_swa_slots_op",
    "build_dcp_swa_indices_op",
    "compute_dcp_local_visible",
    "compute_dcp_token_slots",
    "dcp_aligned_context",
    "dcp_head_span",
    "dcp_page_tokens",
    "dcp_pages_for_context",
    "l2_prefetch_cctl_op",
    "l2_prefetch_strided_tma_op",
    "l2_prefetch_tma_op",
    "warmup_dcp_kernels",
]
