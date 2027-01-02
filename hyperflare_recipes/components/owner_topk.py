# SPDX-License-Identifier: Apache-2.0
"""Distribute exact candidate selection by query row and replicate final IDs."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from hyperflare_recipes.components._cuda_device import (
    concrete_data_ptr,
    is_fake_or_meta_tensor,
    unwrap_functional_tensor,
)

from hyperflare_recipes.components.candidate_rows import PreparedCandidateRows
from hyperflare_recipes.components.ordered_row_topk import PreparedOrderedRowTopK, _ordered_key
from hyperflare_recipes.components.row_ownership import (
    PreparedCandidateOwnerStage,
    PreparedOwnedRowAllGather,
    PreparedOwnedRowBroadcast,
    _is_concrete_tensor,
    _validate_owned_row_allgather_runtime,
)
from ignition.preparation.tuning import register_finalizer


def _fused_launch_config(width: int) -> tuple[int, int]:
    """Select ``(block_size, num_warps)`` scaled with candidate width."""
    if width >= 4096:
        return 1024, 8
    return 512, 4


@triton.jit
def _owner_candidates(Indices, ScoreBits, Active, Rank, Packed, OwnerActive,
                      ROWS: tl.constexpr, OWNER_ROWS: tl.constexpr,
                      WIDTH: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    column = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    global_row = tl.load(Rank) * OWNER_ROWS + row
    live = tl.load(Active + global_row, global_row < ROWS, other=0) != 0
    ids = tl.load(Indices + row * WIDTH + column, live & (column < WIDTH), other=-1)
    bits = tl.load(ScoreBits + row * WIDTH + column, live & (column < WIDTH), other=-8388608)
    tl.store(Packed + (row * WIDTH + column) * 2, bits, column < WIDTH)
    tl.store(Packed + (row * WIDTH + column) * 2 + 1, ids, column < WIDTH)
    if tl.program_id(1) == 0:
        tl.store(OwnerActive + row, live)


@triton.jit
def _owner_candidates_counted(Indices, ScoreBits, Counts, Active, Rank, Packed, OwnerActive,
                              ROWS: tl.constexpr, OWNER_ROWS: tl.constexpr, WORLD: tl.constexpr,
                              TOPK: tl.constexpr, WIDTH: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    column = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    global_row = tl.load(Rank) * OWNER_ROWS + row
    active = tl.load(Active + global_row, global_row < ROWS, other=0) != 0
    peer = column // TOPK
    offset = column % TOPK
    count = tl.load(Counts + row * WORLD + peer, mask=column < WIDTH, other=0)
    count = tl.maximum(0, tl.minimum(count, TOPK))
    live = active & (offset < count)
    ids = tl.load(Indices + row * WIDTH + column, live, other=-1)
    bits = tl.load(ScoreBits + row * WIDTH + column, live, other=-8388608)
    tl.store(Packed + (row * WIDTH + column) * 2, bits, column < WIDTH)
    tl.store(Packed + (row * WIDTH + column) * 2 + 1, ids, column < WIDTH)
    if tl.program_id(1) == 0:
        tl.store(OwnerActive + row, active)


@triton.jit
def _emit_ids(Out, out_row_base, dst_slot, out_id, mask, ENCODE_BF16: tl.constexpr):
    """Store selected int32 IDs either raw or byte-encoded as BF16 in [0, 255]."""
    if ENCODE_BF16:
        u = out_id.to(tl.uint32, bitcast=True)
        base = out_row_base + dst_slot.to(tl.int64) * 4
        tl.store(Out + base + 0, (u & 0xFF).to(tl.float32).to(tl.bfloat16), mask=mask)
        tl.store(Out + base + 1, ((u >> 8) & 0xFF).to(tl.float32).to(tl.bfloat16), mask=mask)
        tl.store(Out + base + 2, ((u >> 16) & 0xFF).to(tl.float32).to(tl.bfloat16), mask=mask)
        tl.store(Out + base + 3, ((u >> 24) & 0xFF).to(tl.float32).to(tl.bfloat16), mask=mask)
    else:
        tl.store(Out + out_row_base + dst_slot.to(tl.int64), out_id, mask=mask)


@triton.jit
def _maybe_l2g(
    id_c,
    col,
    WORLD: tl.constexpr,
    LOCAL_TOPK: tl.constexpr,
    CONVERT_L2G: tl.constexpr,
    GROUP_RECS: tl.constexpr,
):
    """Optionally map rank-local DCP index to global ID using source rank ``col // LOCAL_TOPK``."""
    if CONVERT_L2G:
        valid = id_c >= 0
        safe = tl.where(valid, id_c.to(tl.int64), 0)
        peer = (col // LOCAL_TOPK).to(tl.int64)
        group = safe // GROUP_RECS
        rem = safe - group * GROUP_RECS
        gidx = ((group * WORLD + peer) * GROUP_RECS + rem).to(tl.int32)
        return tl.where(valid, gidx, -1)
    return tl.where(id_c >= 0, id_c, -1)


@triton.jit
def _fill_pad_neg1(Out, out_row_base, start_slot, K: tl.constexpr,
                   ENCODE_BF16: tl.constexpr, BLOCK_SIZE: tl.constexpr):
    """Fill trailing slots ``[start_slot, K)`` with ``-1`` (or 4 x 255.0 BF16 bytes)."""
    offs = tl.arange(0, BLOCK_SIZE)
    if ENCODE_BF16:
        total_bytes = K * 4
        b_start = start_slot.to(tl.int64) * 4
        fill_val = tl.full((BLOCK_SIZE,), 255.0, dtype=tl.bfloat16)
        pos = b_start
        while pos < total_bytes:
            c = pos + offs.to(tl.int64)
            tl.store(Out + out_row_base + c, fill_val, mask=c < total_bytes)
            pos = pos + BLOCK_SIZE
    else:
        fill_val = tl.full((BLOCK_SIZE,), -1, dtype=tl.int32)
        pos = start_slot
        while pos < K:
            c = pos + offs
            tl.store(Out + out_row_base + c.to(tl.int64), fill_val, mask=c < K)
            pos = pos + BLOCK_SIZE


@triton.jit
def _entry_live_mask(
    Counts,
    cnt_row_base,
    col,
    in_bounds,
    LOCAL_TOPK: tl.constexpr,
    HAS_COUNTS: tl.constexpr,
):
    """Return per-column liveness mask clamping optional per-peer counts to ``[0, LOCAL_TOPK]``."""
    if HAS_COUNTS:
        peer = col // LOCAL_TOPK
        offset = col % LOCAL_TOPK
        cnt = tl.load(Counts + cnt_row_base + peer.to(tl.int64), mask=in_bounds, other=0)
        cnt = tl.maximum(0, tl.minimum(cnt, LOCAL_TOPK))
        return in_bounds & (offset < cnt)
    return in_bounds


@triton.jit
def _load_candidate_id_and_bits(
    Indices,
    ScoreBits,
    row_in_base,
    col,
    entry_live,
    CONVERT_L2G: tl.constexpr,
):
    """Load masked candidate ID and IEEE-754 float score bits (canonicalizing negative IDs under L2G)."""
    id_c = tl.load(Indices + row_in_base + col.to(tl.int64), mask=entry_live, other=-1)
    if CONVERT_L2G:
        score_live = entry_live & (id_c >= 0)
    else:
        score_live = entry_live
    bits_i32 = tl.load(ScoreBits + row_in_base + col.to(tl.int64), mask=score_live, other=-8388608)
    return id_c, bits_i32.to(tl.uint32, bitcast=True)


@triton.jit
def _load_candidate_key(
    Indices,
    ScoreBits,
    row_in_base,
    col,
    entry_live,
    CONVERT_L2G: tl.constexpr,
):
    """Load order-preserving uint32 score key (skipping ``Indices`` load when ``CONVERT_L2G=False``)."""
    if CONVERT_L2G:
        id_c = tl.load(Indices + row_in_base + col.to(tl.int64), mask=entry_live, other=-1)
        score_live = entry_live & (id_c >= 0)
    else:
        score_live = entry_live
    bits_i32 = tl.load(ScoreBits + row_in_base + col.to(tl.int64), mask=score_live, other=-8388608)
    return _ordered_key(bits_i32.to(tl.uint32, bitcast=True))


@triton.jit
def _radix_select_bin(hist, bins, remaining):
    """Select the highest radix bin whose suffix count covers ``remaining``."""
    at_least = tl.cumsum(hist, 0, reverse=True)
    packed = tl.max(
        tl.where(
            at_least >= remaining,
            (bins << 40) | ((at_least - hist).to(tl.int64) << 20) | hist.to(tl.int64),
            -1,
        ),
        0,
    )
    above = ((packed >> 20) & 0xFFFFF).to(tl.int32)
    bin_count = (packed & 0xFFFFF).to(tl.int32)
    return (packed >> 40).to(tl.uint32), remaining - above, bin_count


@triton.jit(do_not_specialize_on_alignment=["Active", "Rank"])
def _fused_owner_topk_kernel(
    Indices,
    ScoreBits,
    Counts,
    Active,
    Rank,
    Out,
    ROWS: tl.constexpr,
    OWNER_ROWS: tl.constexpr,
    WORLD: tl.constexpr,
    LOCAL_TOPK: tl.constexpr,
    WIDTH: tl.constexpr,
    K: tl.constexpr,
    HAS_COUNTS: tl.constexpr,
    ENCODE_BF16: tl.constexpr,
    CONVERT_L2G: tl.constexpr,
    GROUP_RECS: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    CUTOFF_LAST: tl.constexpr = False,
):
    """Single-launch bit-exact owner candidate prep + 4-pass 8-bit MSB radix top-K + optional L2G & BF16 encode.

    Preserves 100% bit-exact semantics of ``[local_to_global + score mask ->] _owner_candidates(_counted) ->
    PreparedCandidateRows -> PreparedOrderedRowTopK [-> _encode_owned_rows]``:
    - Inactive rows emit ``-1`` across all ``K`` slots.
    - When ``CONVERT_L2G=True``, negative local IDs are canonicalized to ``(-1, -inf)`` and valid
      local IDs are mapped via ``((id // GROUP_RECS) * WORLD + (col // LOCAL_TOPK)) * GROUP_RECS + (id % GROUP_RECS)``.
    - Ordinary underfull rows (``total_valid <= K`` and zero nonfinite valid scores
      and zero malformed negative-ID padding) compact valid entries in input order
      and pad with ``-1``.
    - Overfull or exceptional rows select the exact ``K`` largest IEEE-754 bit-order
      keys via a 4-pass 8-bit MSB radix histogram in ``<= 1 KiB`` SMEM (exiting early
      once ``hist[best_bin] == remaining``), resolving cutoff ties by ascending input
      column and emitting all accepted entries in strict ascending input-column order
      (mapping any selected negative ID to ``-1``).
    - When ``ENCODE_BF16=True``, grid is ``(ROWS,)``: non-owner rows zero ``Out``
      and owner rows directly encode little-endian uint8 bytes as BF16 integers
      in ``[0, 255]`` into ``Out[global_row, 0:K*4]``.
    - When ``ENCODE_BF16=False``, grid is ``(OWNER_ROWS,)``: writes raw ``int32`` IDs
      directly into ``Out[local_row, 0:K]`` for ``SmP2PAllGather``.
    """
    pid = tl.program_id(0).to(tl.int64)
    my_rank = tl.load(Rank).to(tl.int64)
    offs = tl.arange(0, BLOCK_SIZE)

    if ENCODE_BF16:
        g_row = pid
        local_row = g_row - my_rank * OWNER_ROWS
        out_row_base = g_row * (K * 4)
        if (local_row < 0) | (local_row >= OWNER_ROWS):
            zeros = tl.zeros((BLOCK_SIZE,), dtype=tl.bfloat16)
            total_bytes = K * 4
            for base in range(0, total_bytes, BLOCK_SIZE):
                c = base + offs
                tl.store(Out + out_row_base + c.to(tl.int64), zeros, mask=c < total_bytes)
            return
    else:
        local_row = pid
        g_row = my_rank * OWNER_ROWS + local_row
        out_row_base = local_row * K

    active_row = tl.load(Active + g_row, mask=g_row < ROWS, other=0) != 0
    if not active_row:
        _fill_pad_neg1(Out, out_row_base, tl.zeros((), dtype=tl.int32), K, ENCODE_BF16, BLOCK_SIZE)
        return

    row_in_base = local_row * WIDTH
    cnt_row_base = local_row * WORLD

    # Pass 0: count valid/exceptional entries AND accumulate the MSB (bits 31..24) histogram.
    total_valid = tl.zeros((), dtype=tl.int32)
    total_exc = tl.zeros((), dtype=tl.int32)
    hist0 = tl.zeros((256,), dtype=tl.int32)
    for base in range(0, WIDTH, BLOCK_SIZE):
        col = base + offs
        in_bounds = col < WIDTH
        entry_live = _entry_live_mask(Counts, cnt_row_base, col, in_bounds, LOCAL_TOPK, HAS_COUNTS)
        id_c, bits_u32 = _load_candidate_id_and_bits(Indices, ScoreBits, row_in_base, col, entry_live, CONVERT_L2G)
        valid_c = in_bounds & (id_c >= 0)

        nonfinite_c = (bits_u32 & 0x7FFFFFFF) >= 0x7F800000
        if CONVERT_L2G:
            exc_c = valid_c & nonfinite_c
        else:
            malformed_c = in_bounds & (id_c < 0) & ((id_c != -1) | (bits_u32 != 0xFF800000))
            exc_c = (valid_c & nonfinite_c) | malformed_c
        total_valid = total_valid + tl.sum(valid_c.to(tl.int32), 0)
        total_exc = total_exc + tl.sum(exc_c.to(tl.int32), 0)

        key = _ordered_key(bits_u32)
        digit0 = ((key >> 24) & 0xFF).to(tl.int32)
        hist0 = hist0 + tl.histogram(digit0, 256, mask=in_bounds)

    # Case 1: ordinary underfull row -> compact valid entries in input order and pad with -1.
    if (total_valid <= K) & (total_exc == 0):
        emitted = tl.zeros((), dtype=tl.int32)
        for base in range(0, WIDTH, BLOCK_SIZE):
            col = base + offs
            in_bounds = col < WIDTH
            entry_live = _entry_live_mask(Counts, cnt_row_base, col, in_bounds, LOCAL_TOPK, HAS_COUNTS)
            id_c = tl.load(Indices + row_in_base + col.to(tl.int64), mask=entry_live, other=-1)
            valid_c = in_bounds & (id_c >= 0)
            dst_slot = emitted + tl.cumsum(valid_c.to(tl.int32), 0) - 1
            out_id = _maybe_l2g(id_c, col, WORLD, LOCAL_TOPK, CONVERT_L2G, GROUP_RECS)
            _emit_ids(Out, out_row_base, dst_slot, out_id, valid_c & (dst_slot < K), ENCODE_BF16)
            emitted = emitted + tl.sum(valid_c.to(tl.int32), 0)
        _fill_pad_neg1(Out, out_row_base, emitted, K, ENCODE_BF16, BLOCK_SIZE)
        return

    # Case 2a: width <= K (non-compact) -> copy input order with negative IDs mapped to -1.
    if WIDTH <= K:
        for base in range(0, WIDTH, BLOCK_SIZE):
            col = base + offs
            in_bounds = col < WIDTH
            entry_live = _entry_live_mask(Counts, cnt_row_base, col, in_bounds, LOCAL_TOPK, HAS_COUNTS)
            id_c = tl.load(Indices + row_in_base + col.to(tl.int64), mask=entry_live, other=-1)
            out_id = _maybe_l2g(id_c, col, WORLD, LOCAL_TOPK, CONVERT_L2G, GROUP_RECS)
            _emit_ids(Out, out_row_base, col, out_id, in_bounds, ENCODE_BF16)
        _fill_pad_neg1(Out, out_row_base, tl.full((), WIDTH, dtype=tl.int32), K, ENCODE_BF16, BLOCK_SIZE)
        return

    # Case 2b: width > K -> 4-pass 8-bit MSB radix cutoff search with early exit once bin_count == remaining.
    bins = tl.arange(0, 256).to(tl.int64)
    remaining = tl.full((), K, dtype=tl.int32)
    digit0, remaining, bin_count0 = _radix_select_bin(hist0, bins, remaining)
    prefix = digit0
    resolved_shift = tl.where((bin_count0 == remaining) & ((not CUTOFF_LAST) | (remaining == 1)), 24, -1).to(tl.int32)

    for p in tl.static_range(1, 4):
        if resolved_shift < 0:
            shift_prefix = 32 - p * 8
            shift_digit = 32 - (p + 1) * 8
            hist = tl.zeros((256,), dtype=tl.int32)
            for base in range(0, WIDTH, BLOCK_SIZE):
                col = base + offs
                in_bounds = col < WIDTH
                entry_live = _entry_live_mask(Counts, cnt_row_base, col, in_bounds, LOCAL_TOPK, HAS_COUNTS)
                key = _load_candidate_key(Indices, ScoreBits, row_in_base, col, entry_live, CONVERT_L2G)
                match = in_bounds & ((key >> shift_prefix) == prefix)
                digit = ((key >> shift_digit) & 0xFF).to(tl.int32)
                hist = hist + tl.histogram(digit, 256, mask=match)
            digit_p, remaining, bin_count_p = _radix_select_bin(hist, bins, remaining)
            prefix = (prefix << 8) | digit_p
            resolved_shift = tl.where((bin_count_p == remaining) & ((not CUTOFF_LAST) | (remaining == 1)), shift_digit, -1).to(tl.int32)

    early_done = resolved_shift >= 0
    shift_u32 = tl.where(early_done, resolved_shift, 0).to(tl.uint32)
    cutoff = prefix << shift_u32
    needed_ties = tl.where(early_done, tl.full((), K, dtype=tl.int32), remaining)

    # Final pass: emit accepted entries (> cutoff OR == cutoff within needed_ties).
    # When CUTOFF_LAST=True, place strictly greater keys in [0 .. K-remaining-1] and
    # cutoff-bin keys in [K-remaining .. K-1] so tail eviction drops the minimum-scoring key.
    emitted = tl.zeros((), dtype=tl.int32)
    ties_seen = tl.zeros((), dtype=tl.int32)
    n_gt_target = K - remaining
    for base in range(0, WIDTH, BLOCK_SIZE):
        col = base + offs
        in_bounds = col < WIDTH
        entry_live = _entry_live_mask(Counts, cnt_row_base, col, in_bounds, LOCAL_TOPK, HAS_COUNTS)
        id_c, bits_u32 = _load_candidate_id_and_bits(Indices, ScoreBits, row_in_base, col, entry_live, CONVERT_L2G)
        key = _ordered_key(bits_u32)
        out_id = _maybe_l2g(id_c, col, WORLD, LOCAL_TOPK, CONVERT_L2G, GROUP_RECS)
        if CUTOFF_LAST:
            strict_gt = in_bounds & ((key >> shift_u32) > prefix)
            in_bin = in_bounds & ((key >> shift_u32) == prefix)
            gt_slot = emitted + tl.cumsum(strict_gt.to(tl.int32), 0) - 1
            tie_rank = ties_seen + tl.cumsum(in_bin.to(tl.int32), 0)
            eq_ok = in_bin & (tie_rank <= remaining)
            eq_slot = n_gt_target + tie_rank - 1
            dst_slot = tl.where(strict_gt, gt_slot, eq_slot)
            accepted = strict_gt | eq_ok
            _emit_ids(Out, out_row_base, dst_slot, out_id, accepted & (dst_slot >= 0) & (dst_slot < K), ENCODE_BF16)
            emitted = emitted + tl.sum(strict_gt.to(tl.int32), 0)
            ties_seen = ties_seen + tl.sum(in_bin.to(tl.int32), 0)
        else:
            gt = in_bounds & (key > cutoff)
            eq = in_bounds & (key == cutoff)
            tie_rank = ties_seen + tl.cumsum(eq.to(tl.int32), 0)
            accepted = gt | (eq & (tie_rank <= needed_ties))
            dst_slot = emitted + tl.cumsum(accepted.to(tl.int32), 0) - 1
            _emit_ids(Out, out_row_base, dst_slot, out_id, accepted & (dst_slot >= 0) & (dst_slot < K), ENCODE_BF16)
            emitted = emitted + tl.sum(accepted.to(tl.int32), 0)
            ties_seen = ties_seen + tl.sum(eq.to(tl.int32), 0)


def _ordered_key_cpu(bits_u64: torch.Tensor) -> torch.Tensor:
    """Order-preserving 32-bit IEEE-754 float bit key in int64 (matches ``_ordered_key``)."""
    neg = (bits_u64 & 0x80000000) != 0
    return torch.where(neg, (~bits_u64) & 0xFFFFFFFF, bits_u64 | 0x80000000)


def _owner_topk_fused_cpu(
    indices: torch.Tensor,
    scores: torch.Tensor,
    counts: torch.Tensor | None,
    active: torch.Tensor,
    rank: torch.Tensor,
    out: torch.Tensor,
    *,
    rows: int,
    owner_rows: int,
    world: int,
    local_topk: int,
    topk: int,
    encode_bf16: bool,
    group_records: int = 0,
    cutoff_last: bool = False,
) -> None:
    """Pure-PyTorch CPU implementation mirroring ``_fused_owner_topk_kernel`` bit-for-bit."""
    width = world * local_topk
    my_rank = int(rank.item())
    score_bits_all = scores.contiguous().view(torch.int32).to(torch.int64) & 0xFFFFFFFF
    indices_c = indices.contiguous()
    active_c = active.contiguous()
    counts_c = None if counts is None else counts.contiguous()
    convert_l2g = int(group_records) > 0
    g_recs = int(group_records)

    if encode_bf16:
        out.zero_()

    selected_owner = torch.full((owner_rows, topk), -1, dtype=torch.int32, device=indices.device)
    cols = torch.arange(width, dtype=torch.int64, device=indices.device)
    peers = cols // local_topk
    offsets = cols % local_topk

    for local_row in range(owner_rows):
        g_row = my_rank * owner_rows + local_row
        if g_row >= rows or not bool(active_c[g_row].item()):
            continue
        if counts_c is not None:
            peer_cnt = counts_c[local_row][peers].clamp(0, local_topk)
            entry_live = offsets < peer_cnt
        else:
            entry_live = torch.ones((width,), dtype=torch.bool, device=indices.device)

        row_ids = torch.where(entry_live, indices_c[local_row], torch.tensor(-1, dtype=torch.int32))
        row_bits = torch.where(entry_live, score_bits_all[local_row], torch.tensor(0xFF800000, dtype=torch.int64))
        if convert_l2g:
            raw_valid = row_ids >= 0
            safe = torch.where(raw_valid, row_ids.to(torch.int64), torch.zeros_like(row_ids, dtype=torch.int64))
            grp = torch.div(safe, g_recs, rounding_mode="trunc")
            rem = safe - grp * g_recs
            gidx = ((grp * world + peers) * g_recs + rem).to(torch.int32)
            row_ids = torch.where(raw_valid, gidx, torch.tensor(-1, dtype=torch.int32))
            row_bits = torch.where(raw_valid, row_bits, torch.tensor(0xFF800000, dtype=torch.int64))

        valid = row_ids >= 0
        nonfinite = (row_bits & 0x7FFFFFFF) >= 0x7F800000
        malformed = (row_ids < 0) & ((row_ids != -1) | (row_bits != 0xFF800000))
        total_valid = int(valid.sum().item())
        total_exc = int(((valid & nonfinite) | malformed).sum().item())

        if total_valid <= topk and total_exc == 0:
            compacted = row_ids[valid]
            if total_valid > 0:
                selected_owner[local_row, :total_valid] = compacted
            continue

        if width <= topk:
            selected_owner[local_row, :width] = torch.where(row_ids >= 0, row_ids, -1)
            continue

        # 4-pass 8-bit MSB radix cutoff search with early exit (mirrors Triton kernel exactly).
        keys = _ordered_key_cpu(row_bits)
        remaining = int(topk)
        prefix = 0
        resolved_shift = -1
        for p in range(4):
            shift_prefix = 32 - p * 8
            shift_digit = 32 - (p + 1) * 8
            if p == 0:
                match = torch.ones((width,), dtype=torch.bool, device=indices.device)
            else:
                match = (keys >> shift_prefix) == prefix
            digits = ((keys >> shift_digit) & 0xFF).to(torch.int64)
            hist = torch.bincount(digits[match], minlength=256)
            at_least = torch.flip(torch.cumsum(torch.flip(hist, dims=(0,)), dim=0), dims=(0,))
            best_bin = int(torch.nonzero(at_least >= remaining, as_tuple=False)[-1].item())
            bin_count = int(hist[best_bin].item())
            above = int((at_least[best_bin] - hist[best_bin]).item())
            remaining -= above
            prefix = (prefix << 8) | best_bin
            if bin_count == remaining and (not cutoff_last or remaining == 1):
                resolved_shift = shift_digit
                break

        early_done = resolved_shift >= 0
        shift_i = resolved_shift if early_done else 0
        if cutoff_last:
            strict_gt = (keys >> shift_i) > prefix
            in_bin = (keys >> shift_i) == prefix
            tie_rank = torch.cumsum(in_bin.to(torch.int32), dim=0)
            eq_ok = in_bin & (tie_rank <= remaining)
            chosen_gt = torch.where(row_ids[strict_gt] >= 0, row_ids[strict_gt], -1)
            chosen_eq = torch.where(row_ids[eq_ok] >= 0, row_ids[eq_ok], -1)
            chosen = torch.cat((chosen_gt, chosen_eq), dim=0)
            selected_owner[local_row, : int(chosen.numel())] = chosen[:topk]
        else:
            cutoff = prefix << shift_i
            needed_ties = int(topk) if early_done else remaining
            gt = keys > cutoff
            eq = keys == cutoff
            tie_rank = torch.cumsum(eq.to(torch.int32), dim=0)
            accepted = gt | (eq & (tie_rank <= needed_ties))
            chosen = row_ids[accepted]
            chosen = torch.where(chosen >= 0, chosen, -1)
            selected_owner[local_row, : int(chosen.numel())] = chosen[:topk]

    if encode_bf16:
        row_bytes = topk * 4
        start = my_rank * owner_rows
        end = min(rows, start + owner_rows)
        if end > start:
            src_u8 = selected_owner[: end - start].view(torch.uint8).reshape(end - start, row_bytes)
            out[start:end].copy_(src_u8.to(torch.float32).to(torch.bfloat16))
    else:
        out.copy_(selected_owner)


def owner_topk_fused(
    indices: torch.Tensor,
    scores: torch.Tensor,
    counts: torch.Tensor | None,
    active: torch.Tensor,
    rank: torch.Tensor,
    out: torch.Tensor,
    rows: int,
    owner_rows: int,
    world: int,
    local_topk: int,
    topk: int,
    encode_bf16: bool = True,
    group_records: int = 0,
    cutoff_last: bool = False,
    *,
    compiled=None,
) -> None:
    """Launch ``_fused_owner_topk_kernel`` via ``wrap_triton`` on CUDA (or CPU mirror on CPU)."""
    rows_i = int(rows)
    owner_rows_i = int(owner_rows)
    world_i = int(world)
    local_topk_i = int(local_topk)
    topk_i = int(topk)
    group_records_i = int(group_records)
    if rows_i <= 0 or owner_rows_i <= 0 or world_i <= 0 or local_topk_i <= 0 or topk_i <= 0:
        raise ValueError(
            f"owner_topk_fused dimensions must be positive, got rows={rows_i}, "
            f"owner_rows={owner_rows_i}, world={world_i}, local_topk={local_topk_i}, topk={topk_i}"
        )
    if group_records_i < 0:
        raise ValueError(f"group_records must be non-negative, got {group_records_i}")
    width = world_i * local_topk_i
    if width >= (1 << 20):
        raise ValueError(
            f"owner_topk_fused width={width} exceeds 20-bit packed histogram counter limit ({(1 << 20) - 1})"
        )
    dev = indices.device
    if (
        indices.dtype != torch.int32
        or tuple(indices.shape) != (owner_rows_i, width)
        or not indices.is_contiguous()
    ):
        raise ValueError(
            f"indices must be contiguous int32 {(owner_rows_i, width)}, "
            f"got {indices.dtype} {tuple(indices.shape)} contiguous={indices.is_contiguous()}"
        )
    if (
        scores.dtype != torch.float32
        or tuple(scores.shape) != (owner_rows_i, width)
        or not scores.is_contiguous()
        or scores.device != dev
    ):
        raise ValueError(
            f"scores must be contiguous float32 {(owner_rows_i, width)} on {dev}, "
            f"got {scores.dtype} {tuple(scores.shape)} on {scores.device}"
        )
    if counts is not None and (
        counts.dtype != torch.int32
        or tuple(counts.shape) != (owner_rows_i, world_i)
        or not counts.is_contiguous()
        or counts.device != dev
    ):
        raise ValueError(
            f"counts must be contiguous int32 {(owner_rows_i, world_i)} on {dev}, "
            f"got {counts.dtype} {tuple(counts.shape)} on {counts.device}"
        )
    if (
        active.dtype != torch.bool
        or tuple(active.shape) != (rows_i,)
        or not active.is_contiguous()
        or active.device != dev
    ):
        raise ValueError(
            f"active must be contiguous bool {(rows_i,)} on {dev}, "
            f"got {active.dtype} {tuple(active.shape)} on {active.device}"
        )
    if rank.dtype != torch.int64 or rank.numel() != 1 or rank.device != dev:
        raise ValueError(
            f"rank must be 1-element int64 on {dev}, got {rank.dtype} {tuple(rank.shape)} on {rank.device}"
        )
    exp_out_shape = (rows_i, topk_i * 4) if encode_bf16 else (owner_rows_i, topk_i)
    exp_out_dtype = torch.bfloat16 if encode_bf16 else torch.int32
    if (
        out.dtype != exp_out_dtype
        or tuple(out.shape) != exp_out_shape
        or not out.is_contiguous()
        or out.device != dev
    ):
        raise ValueError(
            f"out must be contiguous {exp_out_dtype} {exp_out_shape} on {dev}, "
            f"got {out.dtype} {tuple(out.shape)} on {out.device}"
        )
    convert_l2g = group_records_i > 0
    group_recs_const = group_records_i if convert_l2g else 1
    if indices.is_cuda:
        # Match _warmup_fused_triton's 16-byte row-stride and base-pointer alignment.
        if (width * 4) % 16 != 0 or (topk_i * 4) % 16 != 0:
            raise ValueError(
                f"CUDA owner_topk_fused requires 16-byte-aligned row strides (width={width}, topk={topk_i})"
            )
        concrete = _is_concrete_tensor(indices)
        if concrete:
            check_tensors = (
                ("indices", indices),
                ("scores", scores),
                ("out", out),
                *((("counts", counts),) if counts is not None else ()),
            )
            for label, tensor in check_tensors:
                ptr = concrete_data_ptr(tensor)
                if ptr is not None and (ptr % 16) != 0:
                    raise ValueError(
                        f"CUDA owner_topk_fused requires 16-byte-aligned {label} pointer"
                    )
        has_counts = counts is not None
        counts_arg = counts if has_counts else indices
        block_size, num_warps = _fused_launch_config(width)
        grid = (rows_i,) if encode_bf16 else (owner_rows_i,)
        args = (indices, scores.view(torch.int32), counts_arg, active, rank, out)
        if concrete and unwrap_functional_tensor(indices) is indices and compiled is not None:
            compiled[(grid[0], 1, 1)](*args)
        else:
            torch.library.wrap_triton(_fused_owner_topk_kernel)[grid](
                *args,
                ROWS=rows_i,
                OWNER_ROWS=owner_rows_i,
                WORLD=world_i,
                LOCAL_TOPK=local_topk_i,
                WIDTH=width,
                K=topk_i,
                HAS_COUNTS=has_counts,
                ENCODE_BF16=bool(encode_bf16),
                CONVERT_L2G=convert_l2g,
                GROUP_RECS=group_recs_const,
                BLOCK_SIZE=block_size,
                CUTOFF_LAST=bool(cutoff_last),
                num_warps=num_warps,
            )
    elif is_fake_or_meta_tensor(indices):
        return
    else:
        _owner_topk_fused_cpu(
            indices,
            scores,
            counts,
            active,
            rank,
            out,
            rows=rows_i,
            owner_rows=owner_rows_i,
            world=world_i,
            local_topk=local_topk_i,
            topk=topk_i,
            encode_bf16=bool(encode_bf16),
            group_records=group_records_i,
            cutoff_last=bool(cutoff_last),
        )


def _candidate_transport_counts(indices, scores, output):
    """Find the last position that is not canonical padding on every row.

    A nonprefix valid ID, malformed entry or nonfinite score extends the
    transported prefix. Only a canonical (-1, -inf) suffix is elided.
    """
    columns = torch.arange(1, indices.shape[1] + 1, dtype=torch.int32, device=indices.device)
    noncanonical = (indices != -1) | (scores != -torch.inf)
    output.copy_(torch.where(noncanonical, columns, 0).amax(dim=1))


class PreparedOwnerTopK:
    """Select the same rank-major candidates on one owner per query.

    By default (``fused=False``, ``group_records=0``), input labels are already
    global int32 IDs and score words are FP32, executed through the multi-kernel
    ``PreparedCandidateRows`` + ``PreparedOrderedRowTopK`` pipeline. Passing
    ``fused=True`` opts into the single-kernel ``_fused_owner_topk_kernel`` Triton
    radix merge via ``torch.library.wrap_triton`` (requiring ``0 < width < (1 << 20)``
    and 16-byte-aligned row strides ``width % 4 == 0`` and ``topk % 4 == 0`` plus
    16-byte-aligned base pointers on CUDA). When ``group_records > 0`` (requires
    ``fused=True``), rank-local DCP indices are mapped to global IDs inside
    ``owner_topk_fused`` (``converts_l2g=True``) and negative local IDs are
    canonicalized to ``(-1, -inf)``.

    Candidate preprocessing and ordered cutoff selection match the replicated
    composition, including underfull rows, exceptional values and cutoff ties.
    Only selected IDs are replicated: passing an explicit ``allgather_runtime``
    selects ``PreparedOwnedRowAllGather`` (failing closed if the runtime cannot
    carry the shard; callers selecting per-capacity transports should check
    ``PreparedOwnedRowAllGather.fits(...)``); omitting ``allgather_runtime`` uses
    ``PreparedOwnedRowBroadcast`` over ``reduction_runtime``. No scores are
    reduced or requantized.
    """

    _cutoff_last: bool = False

    def __init__(self, local_indices, local_scores, active, rank, output, *,
                 owner_runtime, reduction_runtime=None, session, coordinator, name, buffers,
                 dependencies=(), local_counts=None, fused: bool = False,
                 allgather_runtime=None, group_records: int = 0, cutoff_last: bool = False):
        rows, local_topk = local_indices.shape
        world = owner_runtime.world_size
        if (rows <= 0 or local_topk <= 0 or world <= 0
                or output.ndim != 2 or output.shape[0] != rows or output.shape[1] <= 0
                or output.dtype != torch.int32
                or active.shape != (rows,) or active.dtype != torch.bool
                or rank.shape != (1,) or rank.dtype != torch.int64
                or local_scores.shape != local_indices.shape
                or local_indices.dtype != torch.int32 or local_scores.dtype != torch.float32
                or any(t.device != local_indices.device or not t.is_contiguous()
                       for t in (local_indices, local_scores, active, rank, output))):
            raise ValueError("owner selection requires matching candidate rows and communication ranks")
        if (local_counts is not None and (local_counts.shape != (rows,) or local_counts.dtype != torch.int32
                or local_counts.device != local_indices.device or not local_counts.is_contiguous())):
            raise ValueError("owner selection requires contiguous int32 candidate counts per row")
        local_counts_ptr = concrete_data_ptr(local_counts) if local_counts is not None else None
        if local_counts_ptr is not None:
            start, end = local_counts_ptr, local_counts_ptr + local_counts.nbytes
            for tensor in (local_indices, local_scores, active, rank, output):
                ptr = concrete_data_ptr(tensor)
                if ptr is not None and start < ptr + tensor.nbytes and ptr < end:
                    raise ValueError("candidate count scratch must not overlap inputs or output")
        owner_rows, width, topk = -(-rows // world), local_topk * world, output.shape[1]
        use_allgather = allgather_runtime is not None
        if use_allgather:
            _validate_owned_row_allgather_runtime(
                allgather_runtime,
                shard_bytes=owner_rows * topk * output.element_size(),
                expected_world=world,
                expected_rank=owner_runtime.rank,
            )
        else:
            if (
                reduction_runtime is None
                or reduction_runtime.world_size != world
                or reduction_runtime.rank != owner_runtime.rank
            ):
                raise ValueError("owner selection requires matching candidate rows and communication ranks")
        self.rows, self.owner_rows, self.width = rows, owner_rows, width
        self.world, self.local_topk, self.topk = world, local_topk, topk
        self.rank, self.active, self.output = rank, active, output
        if isinstance(group_records, bool) or not isinstance(group_records, int) or group_records < 0:
            raise ValueError(f"group_records must be a non-negative integer, got {group_records!r}")
        self.group_records = int(group_records)
        self.use_fused = bool(fused)
        if self.group_records > 0 and not self.use_fused:
            raise ValueError("group_records > 0 requires fused=True")
        self._device = local_indices.device
        if self.use_fused:
            if width >= (1 << 20):
                raise ValueError(
                    f"fused PreparedOwnerTopK width={width} exceeds 20-bit packed histogram "
                    f"counter limit ({(1 << 20) - 1})"
                )
            if torch.device(self._device).type == "cuda":
                if width % 4 != 0 or topk % 4 != 0:
                    raise ValueError(
                        f"CUDA fused PreparedOwnerTopK requires 16-byte-aligned row strides "
                        f"(width={width}, topk={topk} must be multiples of 4)"
                    )
                output_ptr = concrete_data_ptr(output)
                if output_ptr is not None and (output_ptr % 16) != 0:
                    raise ValueError("CUDA fused PreparedOwnerTopK requires 16-byte-aligned output pointer")
        self._cutoff_last = bool(cutoff_last)
        if self._cutoff_last and not self.use_fused:
            raise ValueError("cutoff_last=True requires fused=True")
        self._has_counts = local_counts is not None
        self._encode_bf16 = not use_allgather
        self._compiled_fused = None
        self.transport = PreparedCandidateOwnerStage(local_indices, local_scores,
            runtime=owner_runtime, session=session, coordinator=coordinator, name=name + ".stage",
            dependencies=dependencies, local_counts=local_counts)
        self.selected_ids = buffers.zeros((owner_rows, topk), torch.int32)
        if self.use_fused:
            self.packed = self.owner_active = self.global_scores = self.global_ids = None
            self.lengths = self.selected_scores = self.candidates = self.fold = None
        else:
            self.packed = buffers.zeros((owner_rows, width, 2), torch.float32)
            self.owner_active = buffers.zeros((owner_rows,), torch.bool)
            self.global_scores = buffers.zeros((owner_rows, width), torch.float32)
            self.global_ids = buffers.zeros((owner_rows, width), torch.int32)
            self.lengths = buffers.zeros((owner_rows,), torch.int32)
            self.selected_scores = buffers.zeros((owner_rows, topk), torch.float32)
            self.candidates = PreparedCandidateRows(self.packed, self.owner_active,
                self.global_scores, self.global_ids, self.lengths, topk=topk, buffers=buffers)
            self.fold = PreparedOrderedRowTopK(self.global_scores, self.lengths, self.global_ids,
                self.selected_scores, self.selected_ids, session=session, name=name + ".fold", buffers=buffers)
        if use_allgather:
            self.allgather = PreparedOwnedRowAllGather(
                self.selected_ids,
                output,
                runtime=allgather_runtime,
                session=session,
                coordinator=coordinator,
                name=name + ".selected",
                buffers=buffers,
            )
            self.broadcast = None
        else:
            self.allgather = None
            self.broadcast = PreparedOwnedRowBroadcast(self.selected_ids, output, rank,
                runtime=reduction_runtime, session=session, coordinator=coordinator,
                name=name + ".selected", buffers=buffers)
        if self.use_fused and torch.device(self._device).type == "cuda":
            register_finalizer(session, self._warmup_fused_triton)

    def plans(self):
        """Return prepared ``(stage, plan)`` pairs for the active owner-selection composition."""
        result = [("transport", self.transport.plan)]
        if self.fold is not None:
            result.append(("selection", self.fold.plan))
        if self.allgather is not None:
            result.append(("replication", self.allgather.plan))
        elif self.broadcast is not None:
            result.append(("replication", self.broadcast.reduction.plan))
        return tuple(result)

    @property
    def converts_l2g(self) -> bool:
        """Whether ``owner_topk_fused`` performs rank-local -> global DCP conversion internally."""
        return bool(self.use_fused and self.group_records > 0)

    def _warmup_fused_triton(self) -> None:
        """Pre-compile and load ``_fused_owner_topk_kernel`` before CUDA graph capture.

        Warmup tensors use contiguous 16-byte-aligned base pointers and row strides
        (``width`` and ``topk`` multiples of 4 int32 elements) matching steady-state
        runtime buffers and ``torch.library.wrap_triton``'s specialization key.
        """
        from ignition.preparation.triton import warmup_triton

        dev = torch.device(self._device)
        if dev.type != "cuda":
            return
        indices = torch.empty((self.owner_rows, self.width), dtype=torch.int32, device=dev)
        score_bits = torch.empty((self.owner_rows, self.width), dtype=torch.int32, device=dev)
        counts = (
            torch.empty((self.owner_rows, self.world), dtype=torch.int32, device=dev)
            if self._has_counts
            else indices
        )
        active = torch.empty((self.rows,), dtype=torch.bool, device=dev)
        rank = torch.empty((1,), dtype=torch.int64, device=dev)
        if self._encode_bf16:
            out = torch.empty((self.rows, self.topk * 4), dtype=torch.bfloat16, device=dev)
            grid = (self.rows,)
        else:
            out = torch.empty((self.owner_rows, self.topk), dtype=torch.int32, device=dev)
            grid = (self.owner_rows,)
        block_size, num_warps = _fused_launch_config(self.width)
        compiled = warmup_triton(
            _fused_owner_topk_kernel,
            (indices, score_bits, counts, active, rank, out),
            grid,
            ROWS=self.rows,
            OWNER_ROWS=self.owner_rows,
            WORLD=self.world,
            LOCAL_TOPK=self.local_topk,
            WIDTH=self.width,
            K=self.topk,
            HAS_COUNTS=self._has_counts,
            ENCODE_BF16=self._encode_bf16,
            CONVERT_L2G=self.converts_l2g,
            GROUP_RECS=self.group_records if self.converts_l2g else 1,
            BLOCK_SIZE=block_size,
            CUTOFF_LAST=self._cutoff_last,
            num_warps=num_warps,
        )
        init_handles = getattr(compiled, "_init_handles", None)
        if callable(init_handles):
            init_handles()
        self._compiled_fused = compiled

    def __getstate__(self):
        state = dict(self.__dict__)
        state["_compiled_fused"] = None
        return state

    def functional(self, *, session):
        self.transport.functional(session=session)
        if self.candidates is not None:
            self.candidates.functional()
        if self.fold is not None:
            self.fold.functional(session=session)
        if self.allgather is not None:
            self.allgather.functional(session=session)
        if self.broadcast is not None:
            self.broadcast.functional(session=session)
        for name in ("active", "output", "packed", "owner_active", "global_scores", "global_ids",
                     "lengths", "selected_scores", "selected_ids"):
            setattr(self, name, None)
        return self

    def __call__(self, local_indices=None, local_scores=None, active=None, *, out=None, dependencies=()):
        local_indices = self.transport.local_indices if local_indices is None else local_indices
        local_scores = self.transport.local_scores if local_scores is None else local_scores
        dev = local_indices.device
        if out is not None and (
            out.dtype != torch.int32
            or tuple(out.shape) != (self.rows, self.topk)
            or not out.is_contiguous()
            or out.device != dev
        ):
            raise ValueError(
                f"out must be contiguous int32 {(self.rows, self.topk)} on {dev}, "
                f"got {out.dtype} {tuple(out.shape)} on {out.device} contiguous={out.is_contiguous()}"
            )
        active_t = self.active if active is None else active
        if (
            active_t is None
            or active_t.dtype != torch.bool
            or tuple(active_t.shape) != (self.rows,)
            or not active_t.is_contiguous()
            or active_t.device != dev
        ):
            raise ValueError(f"active must be contiguous bool {(self.rows,)} on {dev}")
        if self.transport.counts is None:
            indices, scores = self.transport(local_indices, local_scores, dependencies=dependencies)
            counts = None
        else:
            local_counts = (self.transport.local_counts if active is None else
                            torch.empty((self.rows,), dtype=torch.int32, device=dev))
            _candidate_transport_counts(local_indices, local_scores, local_counts)
            indices, scores, counts = self.transport(local_indices, local_scores, local_counts,
                                                     dependencies=dependencies)
        if self.use_fused:
            out_dst = self.output if (out is None and self.output is not None) else out
            l2g_recs = self.group_records if self.converts_l2g else 0
            # Never read self._compiled_fused during Dynamo/AOT tracing: a process-local
            # Triton CompiledKernel cannot be pickled or serialized into AOT guards.
            compiled_fused = (
                self._compiled_fused
                if (_is_concrete_tensor(indices) and unwrap_functional_tensor(indices) is indices)
                else None
            )
            if self.allgather is not None:
                owner_out = (
                    self.selected_ids
                    if self.selected_ids is not None
                    else torch.empty((self.owner_rows, self.topk), dtype=torch.int32, device=indices.device)
                )
                owner_topk_fused(
                    indices,
                    scores,
                    counts,
                    active_t,
                    self.rank,
                    owner_out,
                    rows=self.rows,
                    owner_rows=self.owner_rows,
                    world=self.world,
                    local_topk=self.local_topk,
                    topk=self.topk,
                    encode_bf16=False,
                    group_records=l2g_recs,
                    cutoff_last=self._cutoff_last,
                    compiled=compiled_fused,
                )
                return self.allgather(owner_out, output=out_dst, dependencies=())
            if self.broadcast.send is not None:
                send = self.broadcast.send
            else:
                send = torch.empty(
                    (self.rows, self.topk * 4), dtype=torch.bfloat16, device=indices.device
                )
            owner_topk_fused(
                indices,
                scores,
                counts,
                active_t,
                self.rank,
                send,
                rows=self.rows,
                owner_rows=self.owner_rows,
                world=self.world,
                local_topk=self.local_topk,
                topk=self.topk,
                encode_bf16=True,
                group_records=l2g_recs,
                cutoff_last=self._cutoff_last,
                compiled=compiled_fused,
            )
            return self.broadcast.reduce_and_decode(send, output=out_dst)
        if active is None:
            packed, owner_active = self.packed, self.owner_active
        else:
            packed = torch.empty((self.owner_rows, self.width, 2), dtype=torch.float32, device=indices.device)
            owner_active = torch.empty((self.owner_rows,), dtype=torch.bool, device=indices.device)
        if counts is None:
            torch.library.wrap_triton(_owner_candidates)[(self.owner_rows, triton.cdiv(self.width, 1024))](
                indices, scores.view(torch.int32), active_t, self.rank, packed.view(torch.int32), owner_active,
                ROWS=self.rows, OWNER_ROWS=self.owner_rows, WIDTH=self.width, BLOCK=1024, num_warps=4)
        else:
            torch.library.wrap_triton(_owner_candidates_counted)[(self.owner_rows, triton.cdiv(self.width, 1024))](
                indices, scores.view(torch.int32), counts, active_t, self.rank, packed.view(torch.int32), owner_active,
                ROWS=self.rows, OWNER_ROWS=self.owner_rows, WORLD=self.world,
                TOPK=self.local_topk, WIDTH=self.width, BLOCK=1024, num_warps=4)
        if self.packed is not None:
            self.candidates()
            self.fold()
            if self.allgather is not None:
                return self.allgather(self.selected_ids, output=out)
            return self.broadcast(output=out)
        values, ids, lengths = self.candidates(packed, owner_active)
        selected = self.fold(values, lengths, ids)
        if self.allgather is not None:
            return self.allgather(selected, output=out)
        return self.broadcast(selected, output=out)
