# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Captured Hy4.1-flash decoder over continuation rows and paged latent/index state.

Every query token is its own ``dense_mla`` request (``page_size=1`` selected
slot table, ``cu_seqlens_q = arange(tokens + 1)``): sparse layers read the
indexer's 2048 selected latent records, sliding layers read the 512-token
window ring through a per-token slot table. Latent records are written as BF16
(1152 bytes) into ``layer{L}.latent_page`` (sparse) or the request's
``layer{L}.window`` ring (sliding). In prefill graphs a sliding layer instead
attends over a linear staging slab (512 rotated history slots from the ring +
the chunk's records) with a per-query causal window table, then updates the ring;
the ring is the decode-time structure. The compressed indexer computes BF16 token
keys, writes pooled FP16 group keys into ``layer{L}.index_page``, and a Triton
split-K row kernel selects the 511 best prior groups for every query token.
Engram layers read/write the 2-token rolling history in ``engram_history``.
"""

from __future__ import annotations

import os
from types import SimpleNamespace

import torch
import triton
import triton.language as tl

from hyperflare_recipes.components.embedding import PreparedEmbedding
from hyperflare_recipes.components.ihc import PreparedIHC, PreparedIHCHead
from hyperflare_recipes.components.linear import prepare_projection
from hyperflare_recipes.components.rms_norm import PreparedTorchRMSNorm
from hyperflare_recipes.components.paged_batch import rotary_offset_region, rotary_positions
from hyperflare_recipes.components.vocabulary import PreparedVocabularyProjection
from ignition.preparation.examples import declaration_tensor
from ignition.preparation.persistent import persistent_copy

from .config import (
    ENGRAM_TABLE_HEAD_DIM,
    TEXT_GEOMETRY,
    VISION_TOKEN_IDS,
    INDEX_HEAD_DIM,
    INDEX_KPOOL,
    PAGE_TOKENS,
    ROPE_SECTIONS,
    SPARSE_LAYER_IDS,
    SWA_WINDOW,
)
from .decoder import (
    KV_LORA_RANK,
    QK_NOPE_DIM,
    QK_ROPE_DIM,
    RECORD_WIDTH,
    SM_SCALE,
    VALUE_DIM,
    PreparedHy41LayerAttention,
    _round_bf16,
    rope_axes_for,
)
from .decoder_layer import (
    PreparedHy41DenseMLP,
    PreparedHy41Engram,
    PreparedHy41LatentMoE,
    ihc_collapse_norm,
    ihc_scatter,
)
from .indexer import (
    INDEX_GROUP_TOPK,
    INDEX_TOPK,
    POOLED_PER_PAGE,
    ROPE_DIM,
    indexer_inv_freq,
    indexer_rope_cos_sin,
    rotate_indexer_query_into,
    rotate_indexer_tail,
    scale_head_weights,
)

__all__ = [
    "Hy41ModelWeights",
    "Hy41DecoderScratch",
    "PreparedHy41Decoder",
    "PreparedHy41Layer",
    "prepare_layer_weights",
    "prefill_start",
    "prefill_window_table",
    "ring_window_table",
    "sparse_slot_table",
    "stage_prefill_window",
    "stage_verify_window",
    "commit_verify_window",
    "verify_window_table",
    "write_window_ring",
    "INDEX_KERNEL",
]

WINDOW = SWA_WINDOW
MAX_INDEX_GROUPS = INDEX_GROUP_TOPK - 1
KERNEL_TOPK = INDEX_GROUP_TOPK  # tl.topk requires a power of two


# --------------------------------------------------------------------------
# Slot tables (static shapes)
# --------------------------------------------------------------------------
def ring_window_table(state_rows: torch.Tensor, requests: torch.Tensor,
                      positions: torch.Tensor, *, pages: int = 2048) -> tuple[torch.Tensor, torch.Tensor]:
    """Window page table (page_size=512) and per-token lengths over the ring.

    Logical token index is the absolute position, so logical page
    ``pos // 512`` always resolves to the request's own continuation row and
    in-page index ``pos % 512`` selects the ring slot. ``pages`` covers the
    1,048,576-token context (2048 pages of 512 tokens). Decode-time only: a
    prefill chunk writes every row's record before attention and would overwrite
    the head of the ring, so prefill uses :func:`prefill_window_table`.
    """
    rows = state_rows.long()[requests.long()]
    table = rows[:, None].expand(-1, pages).to(torch.int32).contiguous()
    lengths = torch.clamp(positions.long() + 1, min=0, max=1048576).to(torch.int32).contiguous()
    return table, lengths


def prefill_start(positions: torch.Tensor) -> torch.Tensor:
    """Absolute position of a single-request packed prefill chunk's first live row.

    ``metadata.starts`` holds each row's *absolute* start position (the same value
    ``Metadata.set`` uses to derive ``positions = starts[request] + column``); for a
    single-row prefill chunk ``starts[0] == positions[0]``.  ``prefill_start`` derives
    that start from the token positions so the shared staging helper needs no row
    metadata; single-row prefill packs live rows first, so ``positions[0]`` is the
    chunk's absolute start (0 when the batch is empty).
    """
    if positions.numel() == 0:
        return torch.zeros((), dtype=torch.int64, device=positions.device)
    return positions[0].clamp_min(0)


def prefill_window_table(positions: torch.Tensor, start, tokens: int, *,
                         window: int = WINDOW) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-query sliding-window ``page_size=1`` table and lengths for a prefill chunk.

    ``start`` is the chunk's absolute first position (:func:`prefill_start`). The
    staging slab holds the 512-token history at slots ``[0, window)`` and the
    chunk's records at ``[window, window + tokens)``. For a live query row at
    absolute position ``p`` its causal window is ``[max(0, p - window + 1), p]``;
    entry ``j`` maps window offset ``j`` to slab slot
    ``(p - L + 1 + j) - start + window`` with ``L = min(p + 1, window)``, so every
    live row's visible slots are contiguous in causal order and ``lengths <= window``.
    """
    device = positions.device
    p = positions.clamp_min(0).long()
    live = positions >= 0
    lengths = torch.where(live, torch.minimum(p + 1, torch.full_like(p, window)),
                          torch.zeros_like(p)).to(torch.int32)
    start_long = torch.as_tensor(start, dtype=torch.long, device=device)
    offsets = torch.arange(window, dtype=torch.long, device=device)
    first = p - lengths.long() + 1 - start_long
    table = (first[:, None] + offsets[None, :] + window).clamp(0, window + int(tokens) - 1)
    return table.to(torch.int32).contiguous(), lengths.contiguous()


def verify_window_table(positions: torch.Tensor, requests: torch.Tensor, starts: torch.Tensor,
                        *, window: int = WINDOW, tokens_per_row: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-query causal ``page_size=1`` table into the per-request verification slabs.

    Each request row owns a ``[window + tokens_per_row, RECORD_WIDTH]`` slab:
    slots ``[0, window)`` hold the ring history rotated chronologically for the
    row's first candidate position ``starts[row]``, and slots ``[window, ...)``
    hold this forward's candidate records. Query token ``t`` at absolute
    position ``p`` sees its causal window over history + candidate prefix; the
    returned indices are flat slab slots (row offset included) and ``lengths``
    are capped at the 512-token window. Padded rows (``positions < 0``) get
    zero length and a valid slot index.
    """
    device = positions.device
    width = int(window) + int(tokens_per_row)
    p = positions.clamp_min(0).long()
    live = positions >= 0
    lengths = torch.where(live, torch.minimum(p + 1, torch.full_like(p, window)),
                          torch.zeros_like(p)).to(torch.int32)
    req = requests.long()
    start = starts.long()[req]
    offsets = torch.arange(window, dtype=torch.long, device=device)
    first = p - lengths.long() + 1 - start
    local = (first[:, None] + offsets[None, :] + int(window)).clamp(0, width - 1)
    table = (req[:, None] * width + local).to(torch.int32).contiguous()
    return table, lengths.contiguous()


def stage_verify_window(ring: torch.Tensor, slab: torch.Tensor, records: torch.Tensor,
                        positions: torch.Tensor, requests: torch.Tensor, starts: torch.Tensor,
                        state_rows: torch.Tensor, *, window: int = WINDOW) -> torch.Tensor:
    """Snapshot each row's ring history into ``slab[:, :window]`` and stage candidates.

    Leaves the committed ring untouched. History is copied in chronological
    order for the positions ``[start - window, start)``. Candidate records are
    written at ``slab[row, window + (position - start)]``; padded rows are
    redirected to an anchor candidate slot and duplicate identical bytes so the
    scatter stays deterministic inside a captured graph.
    """
    rows = int(starts.numel())
    rec_width = int(slab.shape[-1])
    tokens_per_row = int(slab.shape[0]) // rows - int(window)
    slab3 = slab.view(rows, int(window) + tokens_per_row, rec_width)
    device = slab.device
    offsets = torch.arange(window, dtype=torch.long, device=device)
    ring_rows = state_rows.long().clamp(0, int(ring.shape[0]) - 1)
    hist_idx = torch.remainder(starts.long()[:, None] - int(window) + offsets[None, :], int(window))
    hist = ring.index_select(0, ring_rows).gather(
        1, hist_idx[:, :, None].expand(-1, -1, rec_width))
    slab3[:, :int(window)].copy_(hist.to(slab.dtype))
    pos = positions.long()
    req = requests.long()
    col = pos - starts.long()[req]
    valid = (positions >= 0) & (col >= 0) & (col < tokens_per_row)
    flat = slab3.view(rows * (int(window) + tokens_per_row), rec_width)
    slots = req * (int(window) + tokens_per_row) + int(window) + col.clamp(0, max(tokens_per_row - 1, 0))
    has_any = valid.any()
    anchor = valid.to(torch.int8).argmax().view(1)
    anchor_slot = slots.index_select(0, anchor).squeeze(0)
    anchor_val = torch.where(has_any, records.index_select(0, anchor).squeeze(0).to(slab3.dtype),
                             flat.index_select(0, anchor_slot.view(1)).squeeze(0))
    dst = torch.where(valid, slots, anchor_slot)
    src = torch.where(valid[:, None], records.to(slab3.dtype), anchor_val.unsqueeze(0))
    flat[dst] = src
    return slab


def commit_verify_window(ring: torch.Tensor, slab: torch.Tensor, counts: torch.Tensor,
                         metadata, *, window: int = WINDOW) -> torch.Tensor:
    """Commit the accepted candidate prefix from a verification slab into the ring.

    Branchless and static-shape so it is legal inside a captured/compiled verify
    forward. Only tokens with ``0 <= position - starts[row] < counts[row]`` are
    written; unaccepted tokens repeat the anchor accepted token's ``(slot,
    value)`` (identical bytes, or the slot's current content when nothing was
    accepted) so the scatter stays deterministic. The ring is ``[rows, window,
    width]`` (possibly strided).
    """
    rows = int(metadata.starts.numel())
    rec_width = int(slab.shape[-1])
    tokens_per_row = int(slab.shape[0]) // rows - int(window)
    slab3 = slab.view(rows, int(window) + tokens_per_row, rec_width)
    pos = metadata.positions.long()
    req = metadata.requests.long()
    starts = metadata.starts.long()
    col = pos - starts[req]
    limit = counts.long()[req]
    ok = (metadata.positions >= 0) & (col >= 0) & (col < tokens_per_row) & (col < limit)
    has_any = ok.any()
    anchor = ok.to(torch.int8).argmax().view(1)
    src = slab3[req, int(window) + col.clamp(0, max(tokens_per_row - 1, 0))]
    dest_row = metadata.state_rows.long()[req].clamp(0, int(ring.shape[0]) - 1)
    dest_slot = pos.remainder(int(window))
    anchor_row = dest_row.index_select(0, anchor).squeeze(0)
    anchor_slot = dest_slot.index_select(0, anchor).squeeze(0)
    anchor_current = ring.index_select(0, anchor_row.view(1)).squeeze(0).index_select(
        0, anchor_slot.view(1)).squeeze(0)
    anchor_value = torch.where(has_any, src.index_select(0, anchor).squeeze(0).to(ring.dtype),
                               anchor_current)
    dst_row = torch.where(ok, dest_row, anchor_row.expand_as(dest_row))
    dst_slot = torch.where(ok, dest_slot, anchor_slot.expand_as(dest_slot))
    values = torch.where(ok[:, None], src.to(ring.dtype),
                         anchor_value.to(ring.dtype).unsqueeze(0).expand_as(src))
    ring[dst_row, dst_slot] = values
    return ring


def stage_prefill_window(ring: torch.Tensor, slab: torch.Tensor, records: torch.Tensor,
                         positions: torch.Tensor, start, row: torch.Tensor, *,
                         window: int = WINDOW) -> torch.Tensor:
    """Copy the ring's rotated 512-token history into ``slab`` and append chunk records.

    ``start`` is the chunk's absolute first position (:func:`prefill_start`), so
    chunk ``k`` at absolute position 2048 reads history positions 1536..2047 from
    ``ring[row, pos % window]`` and writes its own records at ``slab[512 + pos-2048]``.
    ``ring`` is ``[rows, window, RECORD_WIDTH]`` at slot ``pos % window``; ``slab``
    is ``[window + tokens, RECORD_WIDTH]``. The history copy must run before the
    chunk overwrites the ring. Padding rows (position < 0) leave the slab unchanged.
    """
    device = slab.device
    offsets = torch.arange(window, dtype=torch.long, device=device)
    start_long = torch.as_tensor(start, dtype=torch.long, device=device)
    hist_idx = torch.remainder(start_long - window + offsets, window)
    row_long = torch.as_tensor(row, dtype=torch.long, device=device).reshape(())
    hist = ring.index_select(0, row_long.view(1)).squeeze(0).index_select(0, hist_idx)
    slab[:window].copy_(hist.to(slab.dtype))
    tokens = int(slab.shape[0]) - window
    valid = positions >= 0
    local = positions.long() - start_long
    ok = valid & (local >= 0) & (local < tokens)
    slot = torch.where(ok, local + window, torch.zeros_like(local))
    slab.index_copy_(0, slot, torch.where(ok[:, None], records.to(slab.dtype), slab.index_select(0, slot)))
    return slab


@triton.jit
def _ring_write_kernel(
    RING, RECORD, POS, ROWS, n_rows,
    ROW_STRIDE: tl.constexpr, RING_ROWS: tl.constexpr, WINDOW: tl.constexpr,
    RECORD_WIDTH: tl.constexpr, BLOCK: tl.constexpr,
):
    """One program per decode row: ``ring[row, pos % window] = record``.

    Padded rows (``pos < 0``) are no-ops: the torch reference duplicates the last
    live row's bytes into that row's own slot, which leaves the ring unchanged.
    ``ROW_STRIDE`` is the continuation-row stride in BF16 elements (the ring is a
    strided reserved-region view, not a contiguous ``[rows, window, width]`` block).
    """
    row = tl.program_id(0)
    if row >= n_rows:
        return
    pos = tl.load(POS + row).to(tl.int64)
    if pos < 0:
        return
    r = tl.load(ROWS + row).to(tl.int64)
    r = tl.minimum(tl.maximum(r, 0), RING_ROWS - 1)
    dst = RING + r * ROW_STRIDE + (pos % WINDOW) * RECORD_WIDTH
    cols = tl.arange(0, BLOCK)
    mask = cols < RECORD_WIDTH
    value = tl.load(RECORD + row * RECORD_WIDTH + cols, mask=mask, other=0.0)
    tl.store(dst + cols, value, mask=mask)


def _write_window_ring_triton(ring: torch.Tensor, records: torch.Tensor, positions: torch.Tensor,
                              rows: torch.Tensor, *, window: int = WINDOW) -> None:
    """Triton ring writer for one-token-per-request (decode) rows; no wrap handling.

    Equivalent to :func:`write_window_ring` when every request in the batch has at
    most one live token (decode graphs); prefill keeps the torch path.
    """
    n_rows = int(records.shape[0])
    if n_rows:
        width = int(records.shape[1])
        torch.library.wrap_triton(_ring_write_kernel)[(n_rows,)](
            ring, records.to(ring.dtype), positions, rows, n_rows,
            ROW_STRIDE=int(ring.stride(0)), RING_ROWS=int(ring.shape[0]), WINDOW=int(window),
            RECORD_WIDTH=width, BLOCK=triton.next_power_of_2(width), num_warps=4)


@triton.jit
def _select_slots_glue_kernel(
    QUERY_RAW, HEAD_RAW, TPT, POS, INV_FREQ, QUERY, HEAD_WEIGHTS, PAGE_TABLE,
    D: tl.constexpr, HEADS: tl.constexpr,
    TPT_STRIDE: tl.constexpr, PAGE_BLOCKS: tl.constexpr, BLOCK_PT: tl.constexpr,
    HEAD_SCALE: tl.constexpr, DIM_SCALE: tl.constexpr,
):
    """Decode token glue for the sparse indexer query: RoPE, head scale, page table.

    Program ``(row, 0)`` applies interleaved RoPE to the trailing 64 channels of
    every head's query (``apply_indexer_rope`` on ``query_raw.float()``), scales
    the 16 raw head weights, and program ``(row, 1+c)`` copies page-table chunk
    ``c`` (int32). Equivalent to the torch glue pipeline in ``select_slots``.
    """
    row = tl.program_id(0).to(tl.int64)
    part = tl.program_id(1)
    if part == 0:
        d = tl.arange(0, HEADS * D)
        x = tl.load(QUERY_RAW + row * (HEADS * D) + d).to(tl.float32)
        pos = tl.load(POS + row).to(tl.float32)
        dim = d % D
        tail = dim >= 64
        pair = (dim - 64) // 2
        invf = tl.load(INV_FREQ + tl.where(tail, pair, 0))
        ang = pos * invf
        c = tl.cos(ang)
        s = tl.sin(ang)
        xp = tl.load(QUERY_RAW + row * (HEADS * D) + (d ^ 1)).to(tl.float32)
        rot = tl.where(((dim - 64) % 2) == 0, x * c - xp * s, xp * s + x * c)
        tl.store(QUERY + row * (HEADS * D) + d, tl.where(tail, rot, x))
        h = tl.arange(0, HEADS)
        hw = tl.load(HEAD_RAW + row * HEADS + h).to(tl.float32)
        # Two sequential fp32 multiplies like scale_head_weights (no fusion).
        hw = (hw * HEAD_SCALE) * DIM_SCALE
        tl.store(HEAD_WEIGHTS + row * HEADS + h, hw)
    else:
        j = (part - 1) * BLOCK_PT + tl.arange(0, BLOCK_PT)
        mask = j < PAGE_BLOCKS
        value = tl.load(TPT + row * TPT_STRIDE + j, mask=mask, other=0)
        tl.store(PAGE_TABLE + row * PAGE_BLOCKS + j, value.to(tl.int32), mask=mask)


@triton.jit
def _sparse_write_records_kernel(
    RECORD, POS, TPT, PLANE,
    WIDTH: tl.constexpr, BLOCK: tl.constexpr, PAGE_TOKENS: tl.constexpr,
    TABLE_COLS: tl.constexpr, TPT_STRIDE: tl.constexpr,
):
    """One program per decode row: scatter the latent record into its page slot.

    Padded rows (``pos < 0``) and rows whose physical page is ``-1`` are no-ops,
    matching the torch reference's identity write for invalid rows.
    """
    row = tl.program_id(0)
    pos = tl.load(POS + row).to(tl.int64)
    if pos < 0:
        return
    logical = tl.minimum(pos // PAGE_TOKENS, TABLE_COLS - 1)
    page = tl.load(TPT + row * TPT_STRIDE + logical).to(tl.int64)
    if page < 0:
        return
    slot = page * PAGE_TOKENS + (pos % PAGE_TOKENS)
    cols = tl.arange(0, BLOCK)
    mask = cols < WIDTH
    value = tl.load(RECORD + row * WIDTH + cols, mask=mask, other=0.0)
    tl.store(PLANE + slot * WIDTH + cols, value, mask=mask)


@triton.jit
def _engram_history_tokens_kernel(
    TOKEN_IDS, QSL, REQ, STATE_ROWS, POS, HIST, OUT, PAD,
    T: tl.constexpr, HIST_ROWS: tl.constexpr,
):
    """One program per token: the (prev2, prev1) engram history pair.

    ``prev1`` is the previous token in the same request chunk (``offset >= 1``),
    else the state row's history slot 1 when ``position >= 1``, else ``PAD``.
    ``prev2`` is two tokens back in the chunk when ``offset >= 2``; at
    ``offset == 1`` (the chunk's first token) its predecessor is the request's
    last committed token, so ``prev2`` reads history slot 1; otherwise it reads
    history slot 0 when ``position >= 2``, else ``PAD``.
    """
    t = tl.program_id(0).to(tl.int64)
    if t >= T:
        return
    req = tl.load(REQ + t).to(tl.int64)
    q0 = tl.load(QSL + req).to(tl.int64)
    offset = t - q0
    sr = tl.load(STATE_ROWS + req).to(tl.int64)
    sr = tl.minimum(tl.maximum(sr, 0), HIST_ROWS - 1)
    pos = tl.load(POS + t).to(tl.int64)
    i1 = tl.minimum(tl.maximum(t - 1, 0), T - 1)
    i2 = tl.minimum(tl.maximum(t - 2, 0), T - 1)
    tok1 = tl.load(TOKEN_IDS + i1).to(tl.int64)
    tok2 = tl.load(TOKEN_IDS + i2).to(tl.int64)
    h0 = tl.load(HIST + sr * 2 + 0).to(tl.int64)
    h1 = tl.load(HIST + sr * 2 + 1).to(tl.int64)
    pad = tl.full((), PAD, tl.int64)
    prev1 = tl.where(offset >= 1, tok1, tl.where(pos >= 1, h1, pad))
    hist_prev2 = tl.where(offset == 1, h1, h0)
    prev2 = tl.where(offset >= 2, tok2, tl.where(pos >= 2, hist_prev2, pad))
    tl.store(OUT + t * 2 + 0, prev2)
    tl.store(OUT + t * 2 + 1, prev1)


@triton.jit
def _commit_history_kernel(
    TOKEN_IDS, QSL, LENGTHS, STATE_ROWS, HIST,
    T: tl.constexpr, HIST_ROWS: tl.constexpr,
):
    """One program per request row: commit the request's last two tokens to history.

    Rows with ``lengths < 1`` (padded graph rows) are no-ops, so padded rows that
    share ``state_rows[0] == 0`` never clobber a live request's history.
    """
    r = tl.program_id(0)
    length = tl.load(LENGTHS + r).to(tl.int64)
    if length < 1:
        return
    end = tl.load(QSL + r + 1).to(tl.int64)
    sr = tl.load(STATE_ROWS + r).to(tl.int64)
    sr = tl.minimum(tl.maximum(sr, 0), HIST_ROWS - 1)
    last = tl.load(TOKEN_IDS + tl.minimum(tl.maximum(end - 1, 0), T - 1)).to(tl.int64)
    prev_tok = tl.load(TOKEN_IDS + tl.minimum(tl.maximum(end - 2, 0), T - 1)).to(tl.int64)
    hist1 = tl.load(HIST + sr * 2 + 1).to(tl.int64)
    prev = tl.where(length >= 2, prev_tok, hist1)
    tl.store(HIST + sr * 2 + 0, prev)
    tl.store(HIST + sr * 2 + 1, last)


def _sparse_write_records_triton(plane: torch.Tensor, record: torch.Tensor, positions: torch.Tensor,
                                 token_page_table: torch.Tensor) -> None:
    """One-kernel scatter for the sparse layer's latent record write (any mode)."""
    rows = int(positions.numel())
    if rows:
        width = int(record.shape[1])
        torch.library.wrap_triton(_sparse_write_records_kernel)[(rows,)](
            record, positions, token_page_table, plane,
            WIDTH=width, BLOCK=triton.next_power_of_2(width), PAGE_TOKENS=PAGE_TOKENS,
            TABLE_COLS=int(token_page_table.shape[1]),
            TPT_STRIDE=int(token_page_table.stride(0)), num_warps=4)


def _write_window_ring_torch(ring: torch.Tensor, records: torch.Tensor, positions: torch.Tensor,
                             rows: torch.Tensor, *, window: int = WINDOW) -> None:
    """Pure-torch reference for :func:`write_window_ring` (prefill and test oracle)."""
    width = int(ring.shape[1])
    rows = rows.long().clamp(0, int(ring.shape[0]) - 1)
    valid = positions >= 0
    safe_pos = positions.clamp_min(0)
    # A chunk longer than the window wraps: keep only each request's newest
    # ``window`` positions so every surviving (row, slot) is unique (a raw
    # scatter would race on the overwritten slots). Per-request max via
    # scatter_reduce is deterministic and host-sync free.
    max_pos = torch.full((int(ring.shape[0]),), -1, dtype=torch.long, device=ring.device)
    max_pos.scatter_reduce_(0, rows, torch.where(valid, safe_pos, torch.full_like(safe_pos, -1)),
                            reduce="amax", include_self=True)
    newest = max_pos.index_select(0, rows)
    keep = valid & (safe_pos + window > newest)
    # Padded rows repeat the last live row's slot and its new value (or, for an
    # all-padding batch, each slot's current value): every duplicate index in the
    # index_copy_ below writes identical bytes, so the scatter stays deterministic.
    live = valid.sum()
    last = (live - 1).clamp_min(0).long()
    pad_row = rows.index_select(0, last.view(1)).squeeze(0)
    pad_dest = torch.where(live > 0,
                           pad_row * width + safe_pos.index_select(0, last.view(1)).squeeze(0).remainder(window),
                           torch.zeros((), dtype=torch.long, device=ring.device))
    live_dest = rows * width + safe_pos.remainder(window)
    # Dropped older wrapped rows reuse the padded no-op destination/value.
    dest_live = torch.where(keep, live_dest, pad_dest.expand_as(live_dest))
    values = records.to(ring.dtype)
    dest = torch.where(valid, dest_live, pad_dest.expand_as(rows))
    dest_row, dest_col = dest // width, dest % width
    # Ring is a strided reserved-region view; gather current bytes at padded
    # destinations for the all-padding case, else duplicate the last live value.
    padded = torch.where(live > 0, values.index_select(0, last.view(1)).expand_as(values),
                         ring[dest_row, dest_col])
    ring[dest_row, dest_col] = torch.where(keep[:, None], values, padded)


def write_window_ring(ring: torch.Tensor, records: torch.Tensor, positions: torch.Tensor,
                      rows: torch.Tensor, *, window: int = WINDOW, decode: bool = False) -> None:
    """Write chunk/decode records into the per-request sliding ring at ``pos % window``.

    Padded rows (``positions < 0``) duplicate the last live row's ``(row, slot, value)``
    instead of targeting slot zero, so duplicate-index scatter is deterministic and
    cannot overwrite a live token (or an empty batch cannot clobber the ring).

    ``decode=True`` (one token per request row, no wrapped chunk) uses the
    single-kernel Triton writer on CUDA or under the Triton interpreter; the
    default keeps the pure-torch path used by prefill and as the test oracle.
    """
    if decode and (ring.is_cuda or os.environ.get("TRITON_INTERPRET") == "1"):
        _write_window_ring_triton(ring, records, positions, rows, window=window)
        return
    _write_window_ring_torch(ring, records, positions, rows, window=window)


@triton.jit
def _wk_norm_keys4(
    KEY_RAW, K_NORM, POS, ROPE_POS, QSL, REQ, STATE_ROWS, TAIL, KEYS4, INV_FREQ, TAIL_ROPE,
    D: tl.constexpr, KPOOL: tl.constexpr, EPS: tl.constexpr, T: tl.constexpr,
    NTAIL_ROWS: tl.constexpr, TAIL_ROW: tl.constexpr, TAIL_SLOT: tl.constexpr,
    ROPE_DIM: tl.constexpr, TAIL_ROPE_ROW: tl.constexpr, TAIL_ROPE_SLOT: tl.constexpr,
):
    """One program per token: normalize the token key, fill the 4 pool slots, update the tail.

    ``KEYS4[row, j]`` is the chunk key for token ``pos - (KPOOL-1-j)`` when that
    token lives in the same request chunk, else the tail key at slot ``j``.
    ``TAIL`` is the strided continuation-region key view (row stride
    ``TAIL_ROW``, 384-bf16 slot stride ``TAIL_SLOT``); ``TAIL_ROPE`` is the FP32
    cos/sin half of the same slots (row stride ``TAIL_ROPE_ROW``, slot stride
    ``TAIL_ROPE_SLOT``) and receives the token's doubled rotary angles so a
    later decode step (or a chunk-straddling group) can rotate the pooled key
    with the group's first token's three-axis angles. Decode axes are equal, so
    the token's rotary angle is its absolute position ``pos``.
    """
    row = tl.program_id(0)
    d = tl.arange(0, D)
    pos = tl.load(POS + row).to(tl.int64)
    live = pos >= 0
    req = tl.load(REQ + row).to(tl.int64)
    q0 = tl.load(QSL + req).to(tl.int64)
    q1 = tl.load(QSL + req + 1).to(tl.int64)
    base = tl.load(POS + tl.minimum(tl.maximum(q0, 0), T - 1)).to(tl.int64)
    length = q1 - q0
    sr = tl.minimum(tl.maximum(tl.load(STATE_ROWS + req).to(tl.int64), 0), NTAIL_ROWS - 1)
    k_norm = tl.load(K_NORM + d).to(tl.float32)
    for j in tl.static_range(KPOOL):
        pos_j = pos - (KPOOL - 1 - j)
        in_chunk = live & (pos_j >= base) & ((pos_j - base) < length)
        src = tl.minimum(tl.maximum(q0 + (pos_j - base), 0), T - 1)
        ks = tl.load(KEY_RAW + src * D + d).to(tl.float32)
        key_s = ks * tl.rsqrt(tl.sum(ks * ks) / D + EPS) * k_norm
        old = tl.load(TAIL + sr * TAIL_ROW + j * TAIL_SLOT + d).to(tl.float32)
        tl.store(KEYS4 + (row * KPOOL + j) * D + d, tl.where(in_chunk, key_s, old))
    k0 = tl.load(KEY_RAW + row * D + d).to(tl.float32)
    key0 = _round_bf16(k0 * tl.rsqrt(tl.sum(k0 * k0) / D + EPS) * k_norm)
    # Decode (one token per request): this token's key wins its slot. Padded
    # rows leave the tail untouched.
    tl.store(TAIL + sr * TAIL_ROW + (pos % KPOOL) * TAIL_SLOT + d, key0, mask=live)
    rc = tl.arange(0, ROPE_DIM)
    invf = tl.load(INV_FREQ + rc // 2)
    rpos = tl.load(ROPE_POS + row).to(tl.int64)
    ang = tl.maximum(rpos, 0).to(tl.float32) * invf
    slot = (pos % KPOOL) * TAIL_ROPE_SLOT
    tl.store(TAIL_ROPE + sr * TAIL_ROPE_ROW + slot + rc, tl.cos(ang), mask=live)
    tl.store(TAIL_ROPE + sr * TAIL_ROPE_ROW + slot + ROPE_DIM + rc, tl.sin(ang), mask=live)


@triton.jit
def _wk_pool(
    KEYS4, VALUES, GATES, APE, KEY_NORM, POOLED_F32,
    D: tl.constexpr, KPOOL: tl.constexpr, EPS: tl.constexpr,
):
    """One program per token: gated softmax over the 4 slots, weighted sum, RMSNorm 128."""
    row = tl.program_id(0)
    d = tl.arange(0, D)
    g0 = tl.load(GATES + (row * KPOOL + 0) * D + d) + tl.load(APE + 0 * D + d)
    g1 = tl.load(GATES + (row * KPOOL + 1) * D + d) + tl.load(APE + 1 * D + d)
    g2 = tl.load(GATES + (row * KPOOL + 2) * D + d) + tl.load(APE + 2 * D + d)
    g3 = tl.load(GATES + (row * KPOOL + 3) * D + d) + tl.load(APE + 3 * D + d)
    m = tl.maximum(tl.maximum(g0, g1), tl.maximum(g2, g3))
    e0 = tl.exp(g0 - m)
    e1 = tl.exp(g1 - m)
    e2 = tl.exp(g2 - m)
    e3 = tl.exp(g3 - m)
    s = e0 + e1 + e2 + e3
    p0, p1, p2, p3 = e0 / s, e1 / s, e2 / s, e3 / s
    v0 = tl.load(VALUES + (row * KPOOL + 0) * D + d)
    v1 = tl.load(VALUES + (row * KPOOL + 1) * D + d)
    v2 = tl.load(VALUES + (row * KPOOL + 2) * D + d)
    v3 = tl.load(VALUES + (row * KPOOL + 3) * D + d)
    acc = v0 * p0 + v1 * p1 + v2 * p2 + v3 * p3
    inv = tl.rsqrt(tl.sum(acc * acc) / D + EPS)
    y = acc * inv * tl.load(KEY_NORM + d).to(tl.float32)
    tl.store(POOLED_F32 + row * D + d, y)


@triton.jit
def _wk_rope_scatter(
    POOLED_F32, POS, TPT, PLANE, TAIL_ROPE, STATE_ROWS, REQ,
    D: tl.constexpr, KPOOL: tl.constexpr, POOLED: tl.constexpr,
    TABLE_COLS: tl.constexpr, TPT_STRIDE: tl.constexpr, PLANE_GROUPS: tl.constexpr,
    ROPE_DIM: tl.constexpr, TAIL_ROPE_ROW: tl.constexpr, TAIL_ROPE_SLOT: tl.constexpr,
    NTAIL_ROWS: tl.constexpr,
):
    """One program per token: interleaved RoPE on trailing 64; anchor-safe plane scatter.

    Single-row decode: a completing row writes its rotated FP16 pooled key to its
    physical slot; a non-completing row writes the slot's current bytes back
    (identical value), matching the torch reference's static-shape scatter.
    The rotation uses the group's first token's stored three-axis cos/sin (tail
    slot 0), matching HF's ``cos_groups[:, :, 0]`` and the torch reference.
    """
    row = tl.program_id(0)
    d = tl.arange(0, D)
    pos = tl.load(POS + row).to(tl.int64)
    live = pos >= 0
    req = tl.load(REQ + row).to(tl.int64)
    sr = tl.minimum(tl.maximum(tl.load(STATE_ROWS + req).to(tl.int64), 0), NTAIL_ROWS - 1)
    y = tl.load(POOLED_F32 + row * D + d)
    pair = (d - 64) // 2
    even = ((d - 64) % 2) == 0
    rotor = tl.where(d >= 64, 2 * ((d - 64) // 2), 0)
    c = tl.load(TAIL_ROPE + sr * TAIL_ROPE_ROW + rotor)
    s = tl.load(TAIL_ROPE + sr * TAIL_ROPE_ROW + ROPE_DIM + rotor)
    yp = tl.load(POOLED_F32 + row * D + tl.where(d >= 64, d ^ 1, d))
    rot = tl.where(even, y * c - yp * s, yp * s + y * c)
    out = tl.where(d >= 64, rot, y)
    pooled = out.to(tl.float16)
    lg = tl.maximum(pos, 0) // KPOOL
    logical_page = lg // POOLED
    trow = tl.load(
        TPT + row * TPT_STRIDE + tl.minimum(tl.maximum(logical_page, 0), TABLE_COLS - 1)
    ).to(tl.int64)
    slot = tl.minimum(tl.maximum(trow * POOLED + (lg % POOLED), 0), PLANE_GROUPS - 1)
    complete = live & ((pos % KPOOL) == KPOOL - 1) & (trow >= 0)
    cur = tl.load(PLANE + slot * D + d)
    tl.store(PLANE + slot * D + d, tl.where(complete, pooled, cur))


@triton.jit
def _sparse_slot_table_kernel(
    SELECTED, PAGE_TABLE, OUT, LENGTHS,
    PAGE_TOKENS: tl.constexpr, WIDTH: tl.constexpr, TABLE_COLS: tl.constexpr,
    TPT_STRIDE: tl.constexpr,
):
    """One program per query token: map 2048 selected positions to physical latent slots."""
    row = tl.program_id(0).to(tl.int64)
    j = tl.arange(0, WIDTH)
    sel = tl.load(SELECTED + row * WIDTH + j).to(tl.int64)
    valid = sel >= 0
    pos = tl.maximum(sel, 0)
    logical = tl.minimum(pos // PAGE_TOKENS, TABLE_COLS - 1)
    physical = tl.load(PAGE_TABLE + row * TPT_STRIDE + logical).to(tl.int64)
    slot = physical * PAGE_TOKENS + (pos % PAGE_TOKENS)
    ok = valid & (physical >= 0)
    value = tl.where(ok, slot, -1).to(tl.int32)
    tl.store(OUT + row * WIDTH + j, value)
    tl.store(LENGTHS + row, tl.sum(ok.to(tl.int32), axis=0))


def sparse_slot_table(selected_positions: torch.Tensor, token_page_table: torch.Tensor, *,
                      out: torch.Tensor | None = None, lengths: torch.Tensor | None = None
                      ) -> tuple[torch.Tensor, torch.Tensor]:
    """Map compact selected logical token positions to physical latent record slots.

    ``selected_positions`` is ``[tokens, 2048]`` with a valid prefix and ``-1``
    padding; returns an int32 ``[tokens, 2048]`` page-size-1 slot table whose
    valid entries are a contiguous prefix and int32 ``[tokens]`` lengths.
    Passing ``out``/``lengths`` writes those caller-owned buffers in place.
    """
    rows, width = int(selected_positions.shape[0]), int(selected_positions.shape[1])
    if out is None:
        out = torch.empty((rows, width), dtype=torch.int32, device=selected_positions.device)
    if lengths is None:
        lengths = torch.empty((rows,), dtype=torch.int32, device=selected_positions.device)
    if not (selected_positions.is_cuda or os.environ.get("TRITON_INTERPRET") == "1"):
        table, computed = _sparse_slot_table_torch(selected_positions, token_page_table)
        out.copy_(table)
        lengths.copy_(computed)
        return out, lengths
    if rows:
        # Metadata.allocate makes token_page_table a stride-0 expand when rows==1;
        # pass the row stride in so the kernel reads the expanded view directly
        # instead of materialising a 12x64 MiB contiguous copy per prefill forward.
        torch.library.wrap_triton(_sparse_slot_table_kernel)[(rows,)](
            selected_positions, token_page_table, out, lengths,
            PAGE_TOKENS=PAGE_TOKENS, WIDTH=width, TABLE_COLS=int(token_page_table.shape[1]),
            TPT_STRIDE=int(token_page_table.stride(0)), num_warps=4)
    return out, lengths


def _sparse_slot_table_torch(selected_positions: torch.Tensor, token_page_table: torch.Tensor
                             ) -> tuple[torch.Tensor, torch.Tensor]:
    """Pure-torch reference for :func:`sparse_slot_table` (CPU and test oracle)."""
    valid = selected_positions >= 0
    pos = selected_positions.clamp_min(0).long()
    width = int(token_page_table.shape[1])
    logical_page = (pos // PAGE_TOKENS).clamp_max(max(width - 1, 0))
    physical_page = torch.gather(token_page_table.long(), 1, logical_page)
    slots = physical_page * PAGE_TOKENS + pos.remainder(PAGE_TOKENS)
    table = torch.where(valid & (physical_page >= 0), slots, torch.full_like(slots, -1)).to(torch.int32).contiguous()
    lengths = (table >= 0).sum(dim=1).to(torch.int32).contiguous()
    return table, lengths


# --------------------------------------------------------------------------
# Indexer selection kernel: top-511 prior groups per query token
# --------------------------------------------------------------------------
# Split factor for the indexer scan: visible pages are split across this many
# programs per query token, then merged deterministically from local top-Ks.
# Decode graphs (few query tokens) use it to remove the O(depth) page-walk slope.
# Prefill graphs run many query tokens but still walk every visible page in one
# program per token: at 10k depth prefill collapses to ~268 tok/s (from ~3.8k
# at shallow depth) because the page walk is O(depth) per token. They therefore
# use a smaller split factor when the scratch budget allows.
# Parts scratch is int64 [tokens, splits, KERNEL_TOPK] = 4 KiB per token/split,
# shared across layers via declaration_tensor (one copy per graph). At the
# largest prefill capacity (2048 tokens) splits=8 costs 2048*8*512*8 B = 64 MiB;
# splits=16 would be 128 MiB, too much for the graph budget. When tokens grow
# past 2048 the split count is capped so parts stays within the same 64 MiB;
# splits=1 (a single scan with no merge) is the floor, reached at 16384 tokens.
INDEX_SPLITS = 16
INDEX_SPLIT_MAX_TOKENS = 64
INDEX_PREFILL_SPLITS = 8
INDEX_PREFILL_PARTS_MAX_BYTES = 64 << 20


def _index_select_splits(tokens: int) -> int:
    """Split factor for a graph over ``tokens`` query rows (see the comment above)."""
    if tokens <= INDEX_SPLIT_MAX_TOKENS:
        return INDEX_SPLITS
    per_split_bytes = tokens * KERNEL_TOPK * 8
    if per_split_bytes <= 0:
        return 1
    affordable = INDEX_PREFILL_PARTS_MAX_BYTES // per_split_bytes
    return max(1, min(INDEX_PREFILL_SPLITS, affordable))


@triton.jit
def _index_select_kernel(
    QUERY, WEIGHTS, PAGE_TABLE, INDEX_PLANE, POSITIONS, PART,
    tokens, table_width, plane_groups,
    K: tl.constexpr, HEADS: tl.constexpr, DIM: tl.constexpr, GPP: tl.constexpr,
    PPC: tl.constexpr, SPLITS: tl.constexpr,
):
    """Split-K scan: ``SPLITS`` programs per query token, each scoring its page range.

    Visible pages are divided into ``SPLITS`` disjoint contiguous ranges; each program
    scores its range ``PPC`` pages at a time and writes its local top-K packed keys
    to ``PART``. The depth slope comes from one program walking every page, so
    spreading the walk across programs removes it; ``_index_select_merge_kernel``
    then merges the local top-Ks. Same arithmetic (IEEE FP32 dot, identical packed
    keys) as the single-program scan, so the selected set is identical.
    """
    row = tl.program_id(0).to(tl.int64)
    split = tl.program_id(1)
    if row >= tokens:
        return
    pos = tl.load(POSITIONS + row).to(tl.int64)
    d = tl.arange(0, DIM)
    h = tl.arange(0, HEADS)
    g_arr = tl.arange(0, GPP)
    k_arr = tl.arange(0, K)
    prior = pos // 4
    pages_visible = tl.minimum((prior + GPP - 1) // GPP, table_width)
    per = (pages_visible + SPLITS - 1) // SPLITS
    p0 = split * per
    p1 = tl.minimum(p0 + per, pages_visible)
    q = tl.load(QUERY + (row * HEADS + h[:, None]) * DIM + d[None, :]).to(tl.float32)
    w = tl.load(WEIGHTS + row * HEADS + h).to(tl.float32)
    best = tl.full((K,), -1, dtype=tl.int64)
    CH: tl.constexpr = PPC * GPP
    g_chunk = tl.arange(0, CH)
    if p1 > p0:
        for chunk_start in range(p0, p1, PPC):
            scores = tl.zeros((CH,), dtype=tl.float32)
            for pi in tl.static_range(PPC):
                page_idx = chunk_start + pi
                if page_idx < p1:
                    page = tl.load(PAGE_TABLE + row * table_width + page_idx).to(tl.int64)
                    valid_page = (page >= 0) & (page < plane_groups // GPP)
                    key = tl.load(INDEX_PLANE + page * (GPP * DIM) + g_arr[:, None] * DIM + d[None, :],
                                  mask=valid_page, other=0.0).to(tl.float32)
                    dots = tl.maximum(tl.dot(q, tl.trans(key), input_precision="ieee"), 0.0)
                    sc = tl.sum(dots * w[:, None], axis=0)
                    scores = tl.where((g_chunk // GPP) == pi,
                                      tl.broadcast_to(sc[None, :], (PPC, GPP)).reshape((CH,)), scores)
            gid = chunk_start * GPP + g_chunk
            live = gid < tl.minimum(prior, p1 * GPP)
            # Map FP32 scores to order-preserving unsigned keys so negative head-weighted
            # scores (the selector weights are signed) still rank below -1 padding.
            u = scores.to(tl.uint32, bitcast=True)
            key = tl.where((u & 0x80000000) != 0, u ^ 0xFFFFFFFF, u | 0x80000000)
            packed = tl.where(live, (key.to(tl.int64) << 20) | (0x3FFFF - gid), -1)
            chunk_cand = tl.topk(packed, K)
            best = tl.topk(tl.cat(best, chunk_cand, can_reorder=True), K)
    tl.store(PART + (row * SPLITS + split) * K + k_arr, best)


@triton.jit
def _index_select_merge_kernel(PART, OUT, K: tl.constexpr, SPLITS: tl.constexpr):
    """Deterministic merge of per-split top-K packed keys -> top-K group ids."""
    row = tl.program_id(0).to(tl.int64)
    k_arr = tl.arange(0, K)
    # Split 0 always covers the first visible pages, so its largest packed key is
    # -1 exactly when the row has no prior groups (padded prefill rows, pos < 4).
    # Short-circuit those rows instead of merging SPLITS all -1 parts.
    if tl.load(PART + (row * SPLITS) * K) < 0:
        tl.store(OUT + row * K + k_arr, tl.full((K,), -1, dtype=tl.int32))
        return
    best = tl.full((K,), -1, dtype=tl.int64)
    for split in tl.range(0, SPLITS, loop_unroll_factor=1):
        part = tl.load(PART + (row * SPLITS + split) * K + k_arr)
        best = tl.topk(tl.cat(best, part, can_reorder=True), K)
    ids = (0x3FFFF - (best & 0x3FFFF)).to(tl.int32)
    ids = tl.where(best >= 0, ids, -1)
    tl.store(OUT + row * K + k_arr, ids)


def index_select_groups(query: torch.Tensor, head_weights: torch.Tensor, page_table: torch.Tensor,
                        index_plane: torch.Tensor, positions: torch.Tensor,
                        out: torch.Tensor, parts: torch.Tensor) -> torch.Tensor:
    """Write ``[tokens, K]`` top prior group ids (``-1`` padded) into ``out``.

    ``parts`` is an int64 ``[tokens, splits, K]`` scratch buffer receiving the
    per-split packed top-K keys; ``splits`` comes from :func:`_index_select_splits`
    (``INDEX_SPLITS`` for decode-sized token counts, a budget-bounded prefill
    factor otherwise) and matches ``parts.shape[1]``.
    """
    tokens = int(query.shape[0])
    splits = int(parts.shape[1])
    if tokens:
        torch.library.wrap_triton(_index_select_kernel)[(tokens, splits)](
            query.float().contiguous(), head_weights.float().contiguous(), page_table,
            index_plane, positions.to(torch.int64).contiguous(), parts,
            tokens, int(page_table.shape[1]), int(index_plane.shape[0]),
            K=KERNEL_TOPK, HEADS=16, DIM=INDEX_HEAD_DIM, GPP=POOLED_PER_PAGE,
            PPC=KERNEL_TOPK // POOLED_PER_PAGE, SPLITS=splits, num_warps=4,
        )
        torch.library.wrap_triton(_index_select_merge_kernel)[(tokens,)](
            parts, out, K=KERNEL_TOPK, SPLITS=splits, num_warps=4,
        )
    return out


INDEX_KERNEL = _index_select_kernel


@triton.jit
def _expand_selected_slots_kernel(
    GROUPS, POSITIONS, OUT,
    WIDTH: tl.constexpr, GROUPS_K: tl.constexpr, PRIOR_GROUPS: tl.constexpr, KPOOL: tl.constexpr,
):
    """One program per query token: expand selected group ids + own group, compacted.

    Equivalent to the stable-sort torch version: valid slots keep their original
    order (prior groups in slot order, then the own causal group) and land in a
    contiguous prefix; the tail is ``-1``.
    """
    row = tl.program_id(0).to(tl.int64)
    j = tl.arange(0, WIDTH)
    is_prior = j < PRIOR_GROUPS * KPOOL
    group = j // KPOOL
    offset = j - group * KPOOL
    gid = tl.load(GROUPS + row * GROUPS_K + group, mask=is_prior, other=-1).to(tl.int64)
    pos = tl.load(POSITIONS + row).to(tl.int64)
    live_pos = pos >= 0
    own_count = tl.where(live_pos, pos % KPOOL + 1, 0)
    own_offset = j - PRIOR_GROUPS * KPOOL
    valid = tl.where(is_prior, gid >= 0, live_pos & (own_offset < own_count))
    prior_value = tl.where(gid >= 0, gid * KPOOL + offset, -1)
    own_value = tl.where(valid, (pos // KPOOL) * KPOOL + own_offset, -1)
    value = tl.where(is_prior, prior_value, own_value)
    valid_i = valid.to(tl.int32)
    rank = (tl.cumsum(valid_i, axis=0) - 1).to(tl.int64)
    n_valid = tl.sum(valid_i, axis=0)
    tl.store(OUT + row * WIDTH + rank, value, mask=valid)
    tl.store(OUT + row * WIDTH + j, tl.full((WIDTH,), -1, dtype=OUT.dtype.element_ty), mask=j >= n_valid)


def _expand_selected_slots_torch(groups: torch.Tensor, positions: torch.Tensor,
                                 out: torch.Tensor) -> torch.Tensor:
    """Pure-torch reference for :func:`expand_selected_slots` (CPU and test oracle)."""
    tokens = int(groups.shape[0])
    device = groups.device
    offsets = torch.arange(INDEX_KPOOL, device=device)
    prior_ids = groups[:, :MAX_INDEX_GROUPS]
    valid = prior_ids >= 0
    expanded = prior_ids.clamp_min(0)[:, :, None] * INDEX_KPOOL + offsets[None, None, :]
    expanded = torch.where(valid[:, :, None], expanded, torch.full_like(expanded, -1))
    prior_width = MAX_INDEX_GROUPS * INDEX_KPOOL  # 2044
    out[:, :prior_width] = expanded.reshape(tokens, prior_width)
    own_count = torch.where(positions >= 0, positions.long() % INDEX_KPOOL + 1,
                            torch.zeros_like(positions, dtype=torch.long))
    own = (positions.clamp_min(0).long() // INDEX_KPOOL)[:, None] * INDEX_KPOOL + offsets[None, :]
    own = torch.where((positions[:, None] >= 0) & (offsets[None, :] < own_count[:, None]),
                      own, torch.full_like(own, -1))
    out[:, prior_width:] = own
    # Compact valid slots to a contiguous prefix (dense_mla reads 0..length-1):
    # stable sort puts the invalid (>= width) entries after the valid ones.
    invalid = torch.where(out >= 0, torch.zeros_like(out), torch.ones_like(out))
    order = torch.argsort(invalid, dim=1, stable=True)
    out.copy_(torch.gather(out, 1, order))
    return out


def expand_selected_slots(groups: torch.Tensor, positions: torch.Tensor,
                          out: torch.Tensor) -> torch.Tensor:
    """Expand prior group ids + own causal group into a ``[tokens, 2048]`` slot table.

    ``groups`` is ``[tokens, 512]`` from the selection kernel: valid prior
    group ids first (at most 511), ``-1`` padding after. ``out`` receives the
    2044 prior token positions (4 per group, ``-1`` padded after the last valid
    group) followed by the query's own causal group tokens, compacted into a
    contiguous valid prefix.
    """
    tokens = int(groups.shape[0])
    if tokens == 0:
        return out
    if not (groups.is_cuda or os.environ.get("TRITON_INTERPRET") == "1"):
        return _expand_selected_slots_torch(groups, positions, out)
    width = int(out.shape[1])
    torch.library.wrap_triton(_expand_selected_slots_kernel)[(tokens,)](
        groups, positions, out,
        WIDTH=width, GROUPS_K=int(groups.shape[1]), PRIOR_GROUPS=MAX_INDEX_GROUPS, KPOOL=INDEX_KPOOL,
        num_warps=8)
    return out


# --------------------------------------------------------------------------
# Weights / scratch containers
# --------------------------------------------------------------------------
class Hy41ModelWeights:
    """Prepared checkpoint weights shared by every captured graph."""

    def __init__(self, config, embed_tokens, norm, hc_head, lm_head, layers_raw, layers_static=None):
        self.config = config
        self.config_hidden = int(config.hidden)
        self.embed_tokens = embed_tokens
        self.norm = norm
        self.hc_head = hc_head
        self.lm_head = lm_head
        # ``layers_raw`` exists only for the loader-time prep path; the static
        # bundles carry everything the graphs read, so keeping the loader dicts
        # alive after ``static_layer_weights`` would retain a second copy.
        self.layers_raw = tuple(layers_raw)
        self.layers_static = tuple(layers_static) if layers_static is not None else ()
        self.shard = SimpleNamespace(world_size=1, rank=0)
        self.head = lm_head
        self.draft = None


class Hy41DecoderScratch:
    def __init__(self, examples: dict, *, local_logits: torch.Tensor | None = None):
        self.examples = examples
        # Vocabulary-parallel proposals read scratch.local_logits.shape[-1] as the
        # local vocabulary width (TP=1: == full vocabulary).  None for text-only.
        self.local_logits = local_logits

    def rows(self, tokens: int, samples: int):
        """Draft/verify scratch view (``PreparedParallelDraftRound`` calls ``rows(tokens, samples)``)."""
        del tokens, samples
        return self


def _split_kv_b(kv_b_proj: torch.Tensor, heads: int):
    part = kv_b_proj.view(heads, QK_NOPE_DIM + VALUE_DIM, KV_LORA_RANK)
    return part[:, :QK_NOPE_DIM].contiguous(), part[:, QK_NOPE_DIM:].transpose(1, 2).contiguous()


def static_layer_weights(index: int, loaded, model_weights: Hy41ModelWeights, pool):
    """Build one layer's shared weight bundle from the loader's layer dict (once per export)."""
    from .byte_levers import is_packed_mxfp8_weight
    from .decoder import Hy41AttentionWeights
    from .decoder_layer import (
        Hy41DenseMLPWeights, Hy41EngramWeights, Hy41IHCWeights, Hy41MoEWeights,
    )
    from .weights import Hy41StaticLayerWeights
    from hyperflare_recipes.components.ngram_embedding import PreparedNgramTable

    from .config import engram_head_offsets

    text = model_weights.config.text
    sparse = index in SPARSE_LAYER_IDS
    heads = 32 if sparse else 64

    a = loaded.attention["weights"]
    key_half, value_half = _split_kv_b(a.kv_b_proj, heads)
    # BF16 kv_b_proj path: the graphs read the split key/value halves, so the
    # unfused source matrix is dropped (otherwise it is retained and declared
    # alongside the halves). The packed MXFP8 lever keeps its packed weight,
    # which *is* what the graphs read.
    attention = Hy41AttentionWeights(
        heads=heads, q_a_proj=a.q_a_proj, q_a_layernorm=a.q_a_layernorm, q_b_proj=a.q_b_proj,
        kv_a_proj_with_mqa=a.kv_a_proj_with_mqa, kv_a_layernorm=a.kv_a_layernorm,
        kv_b_proj=a.kv_b_proj if is_packed_mxfp8_weight(a.kv_b_proj) else None,
        linear_gate=a.linear_gate, o_proj=a.o_proj, sink=a.sink,
    )

    r = loaded.residual
    attn_hc = Hy41IHCWeights(r["attn_fn"].float(), r["attn_scale"].float(), r["attn_base"].float())
    ffn_hc = Hy41IHCWeights(r["ffn_fn"].float(), r["ffn_scale"].float(), r["ffn_base"].float())

    dense_mlp = None
    moe = None
    if loaded.mlp["kind"] == "dense":
        m = loaded.mlp
        dense_mlp = Hy41DenseMLPWeights(
            gate=None, up=None, down=m["down"],
            post_fc2_norm=m["post_fc2_norm"].to(torch.bfloat16).contiguous(),
            gate_up=m["gate_up"],
            )
    else:
        m = loaded.mlp
        moe = {
            "weights": Hy41MoEWeights(
                router_weight=m["router_weight"].to(torch.bfloat16).contiguous(),
                correction_bias=m["correction_bias"].float().contiguous(),
                pre_expert=m["pre_expert"], post_expert=m["post_expert"],
                shared=(None, None, m["shared_down"]),
                shared_gate_up=m["shared_gate_up"],
                combine_output_norm=m["combine_output_norm"].to(torch.bfloat16).contiguous(),
                top_k=int(m["top_k"]), routed_scaling_factor=float(m["routed_scaling_factor"]),
                swiglu_limit=float(m["swiglu_limit"]),
            ),
            "experts": m["experts"],
            "top_k": int(m["top_k"]),
        }

    indexer = None
    if sparse:
        idx = loaded.attention["indexer"]
        indexer = {
            "wk": idx["token_key_projection"].to(torch.bfloat16).contiguous(),
            "k_norm": idx["token_key_norm"].float().contiguous(),
            "wq_b": idx["query_projection"],
            "w_proj": idx["head_weight_projection"].to(torch.bfloat16).contiguous(),
            "value_proj": idx["key_value_projection"].float().contiguous(),
            "gate_proj": idx["key_gate_projection"].float().contiguous(),
            "ape": idx["intra_group_ape"].float().contiguous(),
            "key_norm": idx["key_norm"].float().contiguous(),
        }

    engram = None
    if loaded.engram is not None:
        e = loaded.engram
        offsets, total_rows = engram_head_offsets(model_weights.config, index)
        table_raw = e["table"]
        table_dev = table_raw["trellis"].device
        # Cross-check the checkpoint sidecar against the config-derived layout:
        # recomputed offsets index the trellis rows, so a padded or reordered shard
        # would otherwise silently read the wrong rows.
        for key in ("head_bias", "head_offsets", "head_vocab_sizes", "layer_multipliers"):
            if key not in table_raw:
                raise ValueError(f"layer {index}: Engram table sidecar is missing {key!r}")
        expected_sizes = [int(size) for order in
                          text["engram_layer_head_vocab_sizes"][str(index + 1)] for size in order]
        ckpt_sizes = [int(v) for v in table_raw["head_vocab_sizes"].tolist()]
        if ckpt_sizes != expected_sizes:
            raise ValueError(
                f"layer {index}: checkpoint head_vocab_sizes {ckpt_sizes} do not match "
                f"config {expected_sizes}")
        ckpt_offsets = [int(v) for v in table_raw["head_offsets"].tolist()]
        if ckpt_offsets != list(offsets) or total_rows != sum(expected_sizes):
            raise ValueError(
                f"layer {index}: checkpoint head_offsets {ckpt_offsets} (total {total_rows}) "
                f"do not match config {list(offsets)}")
        if int(table_raw["trellis"].shape[0]) < total_rows:
            raise ValueError(
                f"layer {index}: Engram trellis has {table_raw['trellis'].shape[0]} rows, "
                f"config layout needs {total_rows}")
        table = PreparedNgramTable(
            table=table_raw["trellis"],
            bias=table_raw["head_bias"].to(dtype=torch.float16, device=table_dev),
            multipliers=table_raw["layer_multipliers"].to(dtype=torch.int64, device=table_dev),
            offsets=torch.tensor(offsets, dtype=torch.int64, device=table_dev),
            sizes=table_raw["head_vocab_sizes"].to(dtype=torch.int64, device=table_dev),
            lookup_table=(e["lookup_table"].to(dtype=torch.int64, device=table_dev)
                          if "lookup_table" in e else None),
            row_start=0, row_end=total_rows, pad_id=int(text["engram_pad_id"]),
        )
        engram = Hy41EngramWeights(
            table=table, key_proj=e["key_proj"], key_bias=e["key_bias"],
            value_proj=e["value_proj"], value_bias=e["value_bias"],
            head_norm=e["head_norm"], norm_key=e["norm_key"], norm_query=e["norm_query"],
            unified_pre_gamma=e["unified_pre_gamma"], branch_scales=e["branch_scales"],
        )
    return Hy41StaticLayerWeights(
        layer=index, sparse=sparse, attention=attention, key_half=key_half, value_half=value_half,
        indexer=indexer, attn_hc=attn_hc, ffn_hc=ffn_hc,
        input_layernorm=r["input_layernorm"], post_attention_layernorm=r["post_attention_layernorm"],
        post_proj_norm=r["post_proj_norm"], dense_mlp=dense_mlp, moe=moe, engram=engram,
    )


class Hy41LayerCaches:
    """Per-graph cache views and slot tables for one decoder layer."""

    def __init__(self, *, sparse: bool, cache, page_table, lengths, starts, latent_flat=None, window_flat=None,
                 stage_flat=None):
        self.sparse, self.cache, self.page_table = sparse, cache, page_table
        self.lengths, self.starts = lengths, starts
        self.latent_flat, self.window_flat = latent_flat, window_flat
        self.stage_flat = stage_flat


def build_layer_caches(index: int, pool, metadata, tokens: int, examples: dict, device,
                       window_table: torch.Tensor, window_lengths: torch.Tensor, *,
                       mode: str = "decode") -> Hy41LayerCaches:
    """Allocate one graph's static slot tables and pool views for ``index``."""
    sparse = index in SPARSE_LAYER_IDS

    def ex(role, shape, dtype):
        return declaration_tensor(examples, f"hy41.cache.{role}", shape, dtype, device)

    starts = torch.arange(tokens + 1, dtype=torch.int32, device=device)
    if sparse:
        latent = pool.pages[f"layer{index}.latent_page"]
        flat = latent.view(torch.bfloat16).reshape(-1, RECORD_WIDTH)
        cache = flat.view(-1, 1, RECORD_WIDTH)
        return Hy41LayerCaches(
            sparse=True, cache=cache,
            page_table=ex(f"slots.layer{index}", (tokens, INDEX_TOPK), torch.int32),
            lengths=ex(f"lens.layer{index}", (tokens,), torch.int32),
            starts=starts, latent_flat=flat)
    window = pool.window(index).view(torch.bfloat16).reshape(-1, WINDOW, RECORD_WIDTH)
    if mode == "prefill":
        # Linear staging slab: the request's 512-slot rotated ring history followed
        # by this graph's chunk records (page_size=1). Layers run sequentially in
        # one forward, so one slab per graph/layer role is reused via declaration
        # storage (each layer rewrites it before attending).
        slab = declaration_tensor(examples, "hy41.cache.window_slab",
                                  (WINDOW + tokens, RECORD_WIDTH), torch.bfloat16, device)
        return Hy41LayerCaches(
            sparse=False, cache=slab.view(-1, 1, RECORD_WIDTH),
            page_table=window_table, lengths=window_lengths, starts=starts,
            window_flat=window, stage_flat=slab)
    if mode == "verify":
        # Speculative verification: each sliding layer owns a per-request slab
        # [rows, window + max_query_tokens, width] holding ring history rotated
        # to the request's first candidate position followed by this forward's
        # candidate records. The committed ring is only written on commit of the
        # accepted prefix (PreparedHy41Decoder.commit), so rejected drafts and
        # pre-attention overwrites never touch committed history.
        rows = int(metadata.starts.numel())
        width = WINDOW + int(metadata.max_query_tokens)
        slab = declaration_tensor(examples, f"hy41.cache.verify_window.layer{index}",
                                  (rows * width, RECORD_WIDTH), torch.bfloat16, device)
        return Hy41LayerCaches(
            sparse=False, cache=slab.view(-1, 1, RECORD_WIDTH),
            page_table=window_table, lengths=window_lengths, starts=starts,
            window_flat=window, stage_flat=slab)
    return Hy41LayerCaches(
        sparse=False, cache=window,
        page_table=window_table, lengths=window_lengths, starts=starts, window_flat=window)


class PreparedHy41Indexer:
    """Token-key projection, pooled-key page write, and top-2048 selection (sparse layer)."""

    def __init__(self, index, w, decoder, metadata, pool, *, session, name, workspace, eps=1e-5):
        self.index, self.decoder, self.metadata = index, decoder, metadata
        self.tokens, self.rows = decoder.tokens, decoder.rows
        self.eps, self.device, self.examples = float(eps), decoder.device, decoder.examples
        self.w = w
        tokens = self.tokens
        device = self.device

        def ex(role, *args):
            *shape, dtype = args
            return declaration_tensor(self.examples, f"hy41.indexer.{role}", tuple(shape), dtype, device)

        self.token_key = ex("token_key", tokens, INDEX_HEAD_DIM, torch.bfloat16)
        self.query_raw = ex("query_raw", tokens, 16 * INDEX_HEAD_DIM, torch.bfloat16)
        self.head_weight_raw = ex("head_weights_raw", tokens, 16, torch.bfloat16)
        self.query = ex("query", tokens, 16, INDEX_HEAD_DIM, torch.float32)
        self.head_weights = ex("head_weights", tokens, 16, torch.float32)
        self.groups = ex("groups", tokens, KERNEL_TOPK, torch.int32)
        self.splits = _index_select_splits(tokens)
        self.parts = ex("parts", tokens, self.splits, KERNEL_TOPK, torch.int64)
        # Per-layer: the DFly2.1 draft reads the 5 anchor layers' `selected`
        # tensors after every layer has run, so these must not alias one buffer.
        self.selected = ex(f"selected.layer{index}", tokens, INDEX_TOPK, torch.int64)
        self.page_table = ex("page_table", tokens, decoder.page_blocks, torch.int32)
        self.plane = pool.pages[f"layer{index}.index_page"].view(torch.float16).reshape(
            -1, POOLED_PER_PAGE, INDEX_HEAD_DIM)
        self.plane_flat = self.plane.view(-1, INDEX_HEAD_DIM)
        # Per-request 4-token token-key tail (continuation region): slot = absolute
        # position % kpool, so a chunk restored at a non-kpool-aligned prefix
        # (e.g. a 14-token cached system preamble) still pools complete logical groups.
        # The region row is 4 slots x (128 key BF16 + 128 cos/sin BF16), i.e. a
        # 384-bf16 slot stride — NOT a contiguous 4x128 key block. Take the strided
        # key view so reads and in-place writes hit slot s's first 128 BF16.
        tail = pool.indexer_tail(index).view(torch.bfloat16)
        self.tail_keys = tail.view(tail.shape[0], INDEX_KPOOL, -1)[:, :, :INDEX_HEAD_DIM]
        # Each 384-bf16 slot keeps the token key (first 128) followed by the
        # token's doubled rotary cos/sin (64 + 64 FP32); the group's first token's
        # angles (slot 0) rotate the pooled key at group close, matching HF's
        # ``cos_groups[:, :, 0]`` even for a three-axis image group that straddles
        # a chunk boundary.
        self.tail_rope = tail.view(torch.float32).view(tail.shape[0], INDEX_KPOOL, -1)[:, :, 64:192]
        self.theta = decoder.rope_theta(index)
        self.inv_freq = persistent_copy(indexer_inv_freq(self.theta, device))
        # Persistent three-axis table: building it per call is an unpinned
        # CPU->CUDA copy and illegal during CUDA graph capture.
        self.rope_axes = None
        if rotary_offset_region(pool) is not None:
            self.rope_axes = persistent_copy(
                rope_axes_for(ROPE_SECTIONS, ROPE_DIM // 2).to(device))
        # Decode (tokens == 1) scratch: declared buffers so the Triton write_keys
        # allocates nothing transient inside the captured graph.
        self._wk_scratch = None
        if tokens == 1:
            self._wk_scratch = tuple(ex(role, tokens, *shape, dtype) for role, shape, dtype in (
                ("keys4", (INDEX_KPOOL, INDEX_HEAD_DIM), torch.float32),
                ("values", (INDEX_KPOOL, INDEX_HEAD_DIM), torch.float32),
                ("gates", (INDEX_KPOOL, INDEX_HEAD_DIM), torch.float32),
                ("pooled_f32", (INDEX_HEAD_DIM,), torch.float32),
            ))
        # Prefill (tokens > 1) torch write_keys scratch: declared buffers shared
        # across the sparse layers of one graph so the captured forward allocates
        # neither the pooled-key slab nor the tail scatter table per layer.
        self._prefill_scratch = None
        if tokens > 1:
            self._prefill_scratch = (
                ex("prefill_keys4", tokens, INDEX_KPOOL, INDEX_HEAD_DIM, torch.float32),
                ex("prefill_best_all", int(self.tail_keys.shape[0]) * INDEX_KPOOL, torch.int64),
            )
        # Query/group cos-sin table [tokens, cos(64) | sin(64)] FP32, written once
        # per forward by the decoder (same table every sparse layer of the graph).
        self._rope_table = getattr(decoder, "_indexer_rope", None)
        # Speculative verification saves the normalized token keys so commit()
        # can rebuild the accepted prefix's indexer tail without mutating the
        # committed tail before attention.
        self._verify_keys = None
        self._verify_pooled = None
        self._verify_slot = None
        self._verify_complete = None
        if tokens > 1 and getattr(decoder, "mode", None) == "verify":
            self._verify_keys = ex(f"verify_token_keys.layer{index}", tokens, INDEX_HEAD_DIM,
                                   torch.bfloat16)
            self._verify_pooled = ex(f"verify_pooled.layer{index}", tokens, INDEX_HEAD_DIM,
                                     torch.float16)
            self._verify_slot = ex(f"verify_slot.layer{index}", tokens, torch.int64)
            self._verify_complete = ex(f"verify_complete.layer{index}", tokens, torch.bool)
            self._verify_old = ex(f"verify_plane_old.layer{index}", tokens, INDEX_HEAD_DIM,
                                  torch.float16)
        self.wk = prepare_projection(decoder._hidden_src, w["wk"], self.token_key, session=session,
                                     name=name + ".wk", workspace=workspace)
        self.wq = prepare_projection(decoder._q_resid_src, w["wq_b"], self.query_raw, session=session,
                                     name=name + ".wq_b", workspace=workspace)
        self.wp = prepare_projection(decoder._hidden_src, w["w_proj"], self.head_weight_raw, session=session,
                                     name=name + ".w_proj", workspace=workspace)

    def write_keys(self, hidden: torch.Tensor, metadata) -> None:
        self.wk(hidden)
        if (getattr(self, "_wk_scratch", None) is not None
                and (hidden.is_cuda or os.environ.get("TRITON_INTERPRET") == "1")):
            self._write_keys_triton(metadata)
            return
        self._write_keys_torch(metadata, hidden.device)

    def _write_keys_triton(self, metadata) -> None:
        """Single-token (decode) write_keys: 3 Triton kernels + 2 FP32 matmuls."""
        tokens = self.tokens
        keys4, values, gates, pooled_f32 = self._wk_scratch
        rope_pos = rotary_positions(metadata)
        rope_pos = rope_pos[:, 0] if rope_pos.ndim == 2 else rope_pos
        torch.library.wrap_triton(_wk_norm_keys4)[(tokens,)](
            self.token_key, self.w["k_norm"], metadata.positions, rope_pos, metadata.query_start_loc,
            metadata.requests, metadata.state_rows, self.tail_keys, keys4, self.inv_freq, self.tail_rope,
            D=INDEX_HEAD_DIM, KPOOL=INDEX_KPOOL, EPS=self.eps, T=tokens,
            NTAIL_ROWS=int(self.tail_keys.shape[0]),
            TAIL_ROW=int(self.tail_keys.stride(0)), TAIL_SLOT=int(self.tail_keys.stride(1)),
            ROPE_DIM=ROPE_DIM, TAIL_ROPE_ROW=int(self.tail_rope.stride(0)),
            TAIL_ROPE_SLOT=int(self.tail_rope.stride(1)), num_warps=4)
        torch.matmul(keys4, self.w["value_proj"].t(), out=values)
        torch.matmul(keys4, self.w["gate_proj"].t(), out=gates)
        torch.library.wrap_triton(_wk_pool)[(tokens,)](
            keys4, values, gates, self.w["ape"], self.w["key_norm"], pooled_f32,
            D=INDEX_HEAD_DIM, KPOOL=INDEX_KPOOL, EPS=self.eps, num_warps=4)
        torch.library.wrap_triton(_wk_rope_scatter)[(tokens,)](
            pooled_f32, metadata.positions, metadata.token_page_table, self.plane_flat,
            self.tail_rope, metadata.state_rows, metadata.requests,
            D=INDEX_HEAD_DIM, KPOOL=INDEX_KPOOL, POOLED=POOLED_PER_PAGE,
            TABLE_COLS=int(metadata.token_page_table.shape[1]),
            TPT_STRIDE=int(metadata.token_page_table.stride(0)),
            PLANE_GROUPS=int(self.plane_flat.shape[0]), ROPE_DIM=ROPE_DIM,
            TAIL_ROPE_ROW=int(self.tail_rope.stride(0)),
            TAIL_ROPE_SLOT=int(self.tail_rope.stride(1)),
            NTAIL_ROWS=int(self.tail_rope.shape[0]), num_warps=4)

    def _write_keys_torch(self, metadata, device=None) -> None:
        tokens = self.tokens
        device = self.token_key.device if device is None else device
        keys = self.token_key.float()
        keys = keys * torch.rsqrt(keys.pow(2).mean(-1, keepdim=True) + self.eps) * self.w["k_norm"]
        positions = metadata.positions.long()
        live = positions >= 0
        # Three-axis M-RoPE per token (1-D / one-column metadata collapses to the
        # same angles as the text path). The decoder fills the shared table once
        # per forward; the local build is the standalone (test) fallback.
        chunk_rope = getattr(self, "_rope_table", None)
        if chunk_rope is None:
            rope_cos, rope_sin = indexer_rope_cos_sin(rotary_positions(metadata), self.theta,
                                                      getattr(self, "rope_axes", None),
                                                      inverse_frequency=getattr(self, "inv_freq", None))
            chunk_rope = torch.cat((rope_cos, rope_sin), dim=-1)
        request_ids = metadata.requests.long()
        qsl = metadata.query_start_loc.long()
        row_start = qsl[request_ids]
        row_end = qsl[request_ids + 1]
        base = positions[row_start.clamp(0, tokens - 1)]
        length = row_end - row_start
        state_rows = metadata.state_rows.long()[request_ids].clamp(0, self.tail_keys.shape[0] - 1)
        old_tail = self.tail_keys.index_select(0, state_rows.reshape(-1)).reshape(
            tokens, INDEX_KPOOL, INDEX_HEAD_DIM)

        # Logical groups are absolute-position aligned: a group completes only at a
        # token whose absolute position is ``kpool - 1`` mod kpool, reading the
        # missing earlier members from the same chunk (when present) or the
        # per-request tail written by the chunk/step that produced them.
        scratch = getattr(self, "_prefill_scratch", None)
        keys4 = (scratch[0] if scratch is not None
                 else torch.empty((tokens, INDEX_KPOOL, INDEX_HEAD_DIM), dtype=torch.float32, device=device))
        for j in range(INDEX_KPOOL):
            pos_j = positions - (INDEX_KPOOL - 1 - j)
            in_chunk = live & (pos_j >= base) & ((pos_j - base) < length)
            source_row = (row_start + (pos_j - base)).clamp(0, tokens - 1)
            keys4[:, j] = torch.where(in_chunk[:, None], keys[source_row], old_tail[:, j].float())
        values = keys4 @ self.w["value_proj"].t()
        gates = keys4 @ self.w["gate_proj"].t() + self.w["ape"].unsqueeze(0)
        pooled = (values * gates.softmax(dim=1)).sum(dim=1)
        pooled = (pooled * torch.rsqrt(pooled.square().mean(-1, keepdim=True) + self.eps)
                  * self.w["key_norm"])
        complete = live & (positions.remainder(INDEX_KPOOL) == INDEX_KPOOL - 1)
        logical_group = positions.clamp_min(0) // INDEX_KPOOL
        # HF rotates the compressed group key with the group's first token's
        # interleaved 3-axis RoPE. That token is in-chunk for an aligned chunk, so
        # take its angles from the chunk; otherwise (chunk-straddling group) read
        # slot 0 of the request's pre-update tail.
        first_pos = positions - (INDEX_KPOOL - 1)
        first_in_chunk = live & (first_pos >= base) & ((first_pos - base) < length)
        first_source = (row_start + (first_pos - base)).clamp(0, tokens - 1)
        old_tail_rope = self.tail_rope.index_select(0, state_rows.reshape(-1))
        group_rope = torch.where(first_in_chunk[:, None], chunk_rope[first_source],
                                 old_tail_rope[:, 0, :])
        pooled = rotate_indexer_tail(pooled.float(), group_rope[:, :ROPE_DIM], group_rope[:, ROPE_DIM:])
        pooled = pooled.to(torch.float16)
        logical_page = logical_group // POOLED_PER_PAGE
        table_rows = metadata.token_page_table.long()
        page_id = torch.gather(table_rows, 1,
                               logical_page.clamp_max(table_rows.shape[1] - 1).unsqueeze(1)
                               ).squeeze(1)
        slot = (page_id * POOLED_PER_PAGE + logical_group.remainder(POOLED_PER_PAGE)).clamp_min(0).clamp_max(
            self.plane_flat.shape[0] - 1)
        complete = complete & (page_id >= 0)
        # Static-shape, race-free scatter: non-complete rows write the anchor row's
        # value to the anchor slot (identical bytes when they collide, or the slot's
        # current content when nothing completed this call). Everything stays on
        # device — indexing with a 0-d GPU tensor (slot[anchor]) would sync the host
        # and is forbidden inside CUDA-graph capture.
        verify_mode = (getattr(self.decoder, "mode", None) == "verify"
                       and getattr(self, "_verify_keys", None) is not None)
        has_any = complete.any()
        anchor = complete.to(torch.int8).argmax().view(1)
        anchor_slot = slot.index_select(0, anchor).squeeze(0)
        anchor_value = torch.where(has_any,
                                   pooled.index_select(0, anchor).squeeze(0),
                                   self.plane_flat.index_select(0, anchor_slot.view(1)).squeeze(0))
        dst = torch.where(complete, slot, anchor_slot)
        src = torch.where(complete[:, None], pooled, anchor_value.unsqueeze(0))
        if verify_mode:
            # Speculative verification writes completed candidate groups into
            # their (uncommitted) plane slots so later candidates in the same
            # block can select them, while saving the previous bytes so commit()
            # can roll back rejected candidates.
            safe_slot = dst.clamp(0, int(self.plane_flat.shape[0]) - 1)
            self._verify_old.copy_(self.plane_flat.index_select(0, safe_slot))
            self._verify_pooled.copy_(pooled)
            self._verify_slot.copy_(dst)
            self._verify_complete.copy_(complete)
            self.plane_flat[safe_slot] = src
        else:
            self.plane_flat[dst] = src

        # Speculative verification: save the normalized token keys for the
        # accepted-prefix tail commit and leave the committed tail untouched.
        # Draft tokens attend over in-chunk keys + the committed old tail, so
        # nothing reads a candidate tail before commit.
        if verify_mode:
            self._verify_keys.copy_(keys.to(torch.bfloat16))
            return
        # Update the per-request tail: newest token per (request, slot) wins.
        # tail_keys spans EVERY continuation row, but the VMM backing commits only
        # the first 1 + 2*slots rows: a full-tensor copy_/read over tail_keys would
        # fault on uncommitted pages. Restrict reads and writes to this batch's
        # state rows (rows_now), static-shape.
        encoded = torch.where(live, positions * tokens + torch.arange(tokens, device=device),
                              torch.full_like(positions, -1))
        flat_slot = state_rows * INDEX_KPOOL + positions.remainder(INDEX_KPOOL)
        slots = torch.arange(INDEX_KPOOL, device=device)
        nrows = int(self.tail_keys.shape[0])
        rows_now = metadata.state_rows.long().clamp(0, nrows - 1).reshape(-1)
        flat_ids = (rows_now[:, None] * INDEX_KPOOL + slots[None, :]).reshape(-1)
        if scratch is not None:
            best_all = scratch[1]
            best_all.fill_(-1)
        else:
            best_all = torch.full((nrows * INDEX_KPOOL,), -1, dtype=torch.long, device=device)
        best_all.scatter_reduce_(0, flat_slot, encoded, reduce="amax", include_self=True)
        nr = int(rows_now.numel())
        best = best_all.index_select(0, flat_ids).view(nr, INDEX_KPOOL)
        winner = torch.where(best >= 0, best.remainder(tokens), torch.zeros_like(best)).clamp(0, tokens - 1)
        fresh = keys[winner].reshape(nr, INDEX_KPOOL, INDEX_HEAD_DIM).to(torch.bfloat16)
        current = self.tail_keys.index_select(0, rows_now)
        self.tail_keys[rows_now] = torch.where((best >= 0)[:, :, None], fresh, current)
        # Store each surviving token's doubled 3-axis cos/sin in its tail slot.
        fresh_rope = chunk_rope[winner].reshape(nr, INDEX_KPOOL, 2 * ROPE_DIM)
        current_rope = self.tail_rope.index_select(0, rows_now)
        self.tail_rope[rows_now] = torch.where((best >= 0)[:, :, None], fresh_rope, current_rope)

    def select_slots(self, hidden: torch.Tensor, q_resid: torch.Tensor, metadata, *,
                     decode: bool = False) -> torch.Tensor:
        tokens = self.tokens
        self.wq(q_resid)
        self.wp(hidden)
        block = self.decoder.page_blocks
        # The indexer query rotates at the token's absolute M-RoPE position (the
        # pooled keys were rotated at the group's first token's three-axis position
        # during prefill), while logical ``positions`` still index groups and pages.
        # Decode axes are equal, so the first rotary column is exact there.
        rope = rotary_positions(metadata)
        if decode and (self.query_raw.is_cuda or os.environ.get("TRITON_INTERPRET") == "1"):
            rope_pos = rope[:, 0] if rope.ndim == 2 else rope
            pages = int(block)
            block_pt = 1024
            chunks = max(1, triton.cdiv(pages, block_pt))
            torch.library.wrap_triton(_select_slots_glue_kernel)[(tokens, 1 + chunks)](
                self.query_raw, self.head_weight_raw, metadata.token_page_table,
                rope_pos, self.inv_freq, self.query, self.head_weights, self.page_table,
                D=INDEX_HEAD_DIM, HEADS=16, HEAD_SCALE=16 ** -0.5, DIM_SCALE=INDEX_HEAD_DIM ** -0.5,
                TPT_STRIDE=int(metadata.token_page_table.stride(0)), PAGE_BLOCKS=pages,
                BLOCK_PT=block_pt, num_warps=4, enable_fp_fusion=False)
        else:
            table = getattr(self, "_rope_table", None)
            if table is None:
                rope_cos, rope_sin = indexer_rope_cos_sin(
                    rope, self.theta, getattr(self, "rope_axes", None),
                    inverse_frequency=getattr(self, "inv_freq", None))
                table = torch.cat((rope_cos, rope_sin), dim=-1)
            rotate_indexer_query_into(
                self.query_raw.view(tokens, 16, INDEX_HEAD_DIM), table, self.query)
            self.head_weights.copy_(scale_head_weights(self.head_weight_raw.float()))
            self.page_table.copy_(metadata.token_page_table[:, :block].to(torch.int32))
        index_select_groups(self.query, self.head_weights, self.page_table, self.plane_flat,
                            metadata.positions, self.groups, self.parts)
        expand_selected_slots(self.groups, metadata.positions, self.selected)
        return self.selected


class PreparedHy41Layer:
    """One captured decoder layer over ``tokens`` query rows (all decode-style)."""

    def __init__(self, index, lw, caches, decoder, metadata, pool, *, mode, session, name,
                 workspace, eps=1e-5, shared_expert_overlap: bool = False):
        self.index, self.lw, self.caches, self.decoder = index, lw, caches, decoder
        self.metadata, self.pool, self.mode = metadata, pool, mode
        self.eps = float(eps)
        self.device = decoder.device
        self.tokens, self.rows = decoder.tokens, decoder.rows
        self.sparse = caches.sparse
        examples = decoder.examples
        hidden = int(lw.attention.o_proj.out_features)
        self.hidden_dim = hidden

        def buf(role, *shape, dtype=torch.bfloat16):
            return declaration_tensor(examples, f"hy41.layer.{role}", (self.tokens, *shape), dtype, self.device)

        self.hidden = buf("hidden", 4, hidden)
        self.collapsed = buf("collapsed", hidden)
        self.normed = buf("normed", hidden)
        # Declaration-only buffer: attention.o_proj allocates its output inside the
        # traced forward and post_proj_norm consumes that return value, so no
        # persistent attribute is needed past construction.
        attn_out_decl = buf("attn_out", hidden)
        self.post_norm = buf("post_norm", hidden)
        self.ffn_branch = buf("ffn_branch", hidden)
        self.ffn_normed = buf("ffn_normed", hidden)
        self.attn_hc = PreparedIHC(lw.attn_hc.fn, lw.attn_hc.scale, lw.attn_hc.base, rms_eps=eps)
        self.ffn_hc = PreparedIHC(lw.ffn_hc.fn, lw.ffn_hc.scale, lw.ffn_hc.base, rms_eps=eps)
        # The two iHC collapses fuse into their following RMSNorm (one launch each,
        # bit-equal to the separate collapse + PreparedTorchRMSNorm pair).
        self.input_layernorm_weight = lw.input_layernorm.to(torch.bfloat16).contiguous()
        self.post_attention_layernorm_weight = lw.post_attention_layernorm.to(torch.bfloat16).contiguous()
        self.post_proj_norm = PreparedTorchRMSNorm(
            attn_out_decl, lw.post_proj_norm.to(torch.bfloat16).contiguous(), self.post_norm,
            eps=eps, session=session, name=name + ".post_proj_norm")
        self.engram = None
        self.engram_history = None
        if lw.engram is not None:
            self.engram = PreparedHy41Engram(
                lw.engram, self.tokens, session=session, name=name, workspace=workspace,
                examples=examples, eps=eps)
        # Sliding prefill layers attend over the staging slab in extend mode; sparse
        # layers keep the per-row decode contract over selected slots; decode graphs
        # keep the ring page_size=512 contract.
        attn_mode = "extend" if (self.mode == "prefill" and not self.sparse) else "decode"
        self.attention = PreparedHy41LayerAttention(
            lw.attention, self.normed, caches.cache, attn_out_decl, caches.page_table,
            caches.lengths, caches.starts, layer=index, mode=attn_mode, session=session,
            name=name + ".attention", workspace=workspace, buffers=examples, attention_sink=True,
            window_size=None if self.sparse else WINDOW, eps=eps,
            record_writer=self._record_writer, key_half=lw.key_half, value_half=lw.value_half,
            rope_axes=getattr(decoder, "rope_axes", None),
        )
        self.indexer = None
        if self.sparse:
            self.indexer = PreparedHy41Indexer(
                index, lw.indexer, decoder, metadata, pool, session=session,
                name=name + ".indexer", workspace=workspace, eps=eps)
        self.dense_mlp = None
        self.moe = None
        if lw.dense_mlp is not None:
            self.dense_mlp = PreparedHy41DenseMLP(
                lw.dense_mlp, self.ffn_normed, session=session, name=name,
                workspace=workspace, examples=examples, eps=eps)
        else:
            self.moe = PreparedHy41LatentMoE(
                lw.moe["weights"], self.ffn_normed, experts_weights=lw.moe["experts"],
                session=session, name=name, workspace=workspace, examples=examples, eps=eps,
                top_k=lw.moe["top_k"], overlap=shared_expert_overlap)

    def _record_writer(self, record: torch.Tensor, metadata=None) -> None:
        """Attention record callback; decode single-token graphs take the Triton path."""
        self._write_records(record, metadata,
                            decode=self.mode == "decode" and self.tokens == 1)

    def _write_records(self, record: torch.Tensor, metadata=None, *, decode: bool = False) -> None:
        m = self.metadata if metadata is None else metadata
        positions = m.positions
        if getattr(self, "mode", None) == "verify":
            self._write_records_verify(record, m)
            return
        if self.sparse:
            pages = m.token_page_table
            plane = self.caches.latent_flat
            if plane.is_cuda or os.environ.get("TRITON_INTERPRET") == "1":
                _sparse_write_records_triton(plane, record, positions, pages)
                return
            valid = positions >= 0
            safe_pos = positions.clamp_min(0)
            logical = (safe_pos // PAGE_TOKENS).clamp_max(max(pages.shape[1] - 1, 0))
            page = torch.gather(pages.long(), 1, logical[:, None]).squeeze(1)
            slot = page * PAGE_TOKENS + safe_pos.remainder(PAGE_TOKENS)
            ok = valid & (page >= 0)
            # Static-shape, race-free scatter: padded/invalid rows write the anchor
            # row's value to the anchor slot (identical bytes when they collide, or
            # the slot's current content when nothing is live this call), so the
            # scatter can never clobber a live row that targets slot 0.
            has_any = ok.any()
            anchor = ok.to(torch.int8).argmax().view(1)
            anchor_slot = slot.index_select(0, anchor).squeeze(0).clamp(0, plane.shape[0] - 1)
            anchor_value = torch.where(has_any,
                                       record.index_select(0, anchor).squeeze(0),
                                       plane.index_select(0, anchor_slot.view(1)).squeeze(0))
            dst = torch.where(ok, slot, anchor_slot)
            src = torch.where(ok[:, None], record, anchor_value.unsqueeze(0))
            plane[dst] = src
        else:
            valid = positions >= 0
            safe_pos = positions.clamp_min(0)
            ring_rows = m.state_rows.long()[m.requests.long()]
            ring = self.caches.window_flat
            if self.caches.stage_flat is not None:
                # Prefill: copy the ring history into the slab before the chunk
                # overwrites the ring, then append the chunk records to the slab.
                # Single-row prefill: positions[0] is the chunk's absolute prompt
                # start (2048 for chunk 2), which is also m.starts[0].
                row = ring_rows[0].clamp(0, ring.shape[0] - 1)
                stage_prefill_window(ring, self.caches.stage_flat, record,
                                     m.positions, prefill_start(m.positions), row)
                write_window_ring(ring, record, positions, ring_rows)
            else:
                # Decode graphs: one record per query row, no per-request wrap
                # filter needed, so the ring writer's decode kernel applies.
                write_window_ring(ring, record, positions, ring_rows, decode=True)

    def _write_records_verify(self, record: torch.Tensor, m) -> None:
        """Stage speculative records: sliding slabs only, sparse plane at uncommitted slots.

        Sliding layers copy the committed ring history into their per-layer slab
        and append candidate records there; the ring is not touched until commit.
        Sparse layers write candidate latent records into the plane at their
        (uncommitted) candidate positions — later candidates in the same block
        attend through them causally, and the next round rewrites those positions
        — using a branchless anchor-slot dedup so padded rows cannot clobber
        physical slot zero.
        """
        positions = m.positions
        if self.sparse:
            pages = m.token_page_table
            plane = self.caches.latent_flat
            if plane.is_cuda or os.environ.get("TRITON_INTERPRET") == "1":
                _sparse_write_records_triton(plane, record, positions, pages)
                return
            valid = positions >= 0
            safe_pos = positions.clamp_min(0)
            logical = (safe_pos // PAGE_TOKENS).clamp_max(max(pages.shape[1] - 1, 0))
            page = torch.gather(pages.long(), 1, logical[:, None]).squeeze(1)
            ok = valid & (page >= 0)
            slot = page * PAGE_TOKENS + safe_pos.remainder(PAGE_TOKENS)
            has_any = ok.any()
            anchor = ok.to(torch.int8).argmax().view(1)
            anchor_slot = slot.index_select(0, anchor).squeeze(0).clamp(0, plane.shape[0] - 1)
            anchor_value = torch.where(
                has_any, record.index_select(0, anchor).squeeze(0).to(plane.dtype),
                plane.index_select(0, anchor_slot.view(1)).squeeze(0))
            dst = torch.where(ok, slot, anchor_slot)
            src = torch.where(ok[:, None], record.to(plane.dtype), anchor_value.unsqueeze(0))
            plane[dst] = src
            return
        ring = self.caches.window_flat
        slab = self.caches.stage_flat
        if slab is None:
            raise RuntimeError("Hy4.1 verify sliding layer requires a verification staging slab")
        stage_verify_window(ring, slab, record, positions, m.requests, m.starts, m.state_rows)

    def __call__(self, hidden, positions, *, token_ids, metadata):
        if self.engram is not None:
            history = self.decoder.engram_history_tokens(
                metadata, decode=self.mode == "decode" and self.tokens == 1)
            mask_positions = positions if positions.ndim == 1 else positions[:, 0]
            # HF masks the Engram/PLE n-gram by token id: image pad (120120),
            # video pad (120124) and the PLE pad (120002) own no n-gram. With
            # the HY4 image layout every expanded image slot (feature and row
            # newline, 120120/120121) also sits at a non-negative position, so
            # masking on position alone would fire Engram over image features.
            position_mask = mask_positions >= 0
            for masked_id in (
                int(TEXT_GEOMETRY["engram_pad_id"]),
                VISION_TOKEN_IDS["image_token_id"],
                VISION_TOKEN_IDS["image_newline_token_id"],
                VISION_TOKEN_IDS["video_token_id"],
            ):
                position_mask = position_mask & (token_ids != masked_id)
            hidden = self.engram(hidden, token_ids, history=history,
                                 position_mask=position_mask)
        # Gates/collapse read the incoming streams directly when they are already
        # contiguous BF16 (the embedding expand and every prior layer's scatter
        # result are); only a non-contiguous/non-BF16 input is copied in.
        if hidden.is_contiguous() and hidden.dtype == torch.bfloat16:
            residual = hidden
        else:
            self.hidden.copy_(hidden)
            residual = self.hidden
        gates = self.attn_hc.gates(residual)
        ihc_collapse_norm(residual, gates, self.input_layernorm_weight, self.normed,
                          collapsed=self.collapsed, eps=self.eps)
        q_resid = None
        if self.indexer is not None:
            self.indexer.write_keys(self.normed, metadata)
            # Compute the normalized q_a projection once; the indexer query
            # projection and q_b share it.
            q_resid = self.attention.q_a_resid(self.normed)
            selected = self.indexer.select_slots(
                self.normed, q_resid, metadata,
                decode=self.mode == "decode" and self.tokens == 1)
            sparse_slot_table(selected, metadata.token_page_table,
                              out=self.caches.page_table, lengths=self.caches.lengths)
        # ``PreparedHy41LayerAttention.functional()`` allocates the o_proj result inside
        # the traced forward, so consume its return value: the bound ``self.attn_out``
        # buffer is no longer written by the functional output projection, and the
        # post-projection norm reads that result directly instead of a copy of it.
        attn_out = self.attention(
            self.normed, positions, cache=self.caches.cache,
            page_table=self.caches.page_table, lengths=self.caches.lengths,
            starts=self.caches.starts, record_metadata=metadata, q_resid=q_resid)
        self.post_proj_norm(attn_out)
        hidden = ihc_scatter(residual, gates, self.post_norm, out=self.hidden)
        gates = self.ffn_hc.gates(self.hidden)
        ihc_collapse_norm(self.hidden, gates, self.post_attention_layernorm_weight, self.ffn_normed,
                          collapsed=self.ffn_branch, eps=self.eps)
        branch = self.dense_mlp(self.ffn_normed) if self.moe is None else self.moe(self.ffn_normed)
        return ihc_scatter(self.hidden, gates, branch)


class PreparedHy41Decoder:
    """One captured Hy4.1 decoder graph over ``metadata`` (row-wise query tokens)."""

    def __init__(self, weights: Hy41ModelWeights, scratch, metadata, pool, *, mode: str,
                 session, name: str, workspace, sample: bool = True, scoring=None,
                 eps: float = 1e-5, shared_expert_overlap: bool = False, vision_state=None):
        self.weights, self.pool, self.metadata = weights, pool, metadata
        self.vision_state = vision_state if mode == "prefill" else None
        self.mode, self.sample = mode, bool(sample)
        self.shared_expert_overlap = bool(shared_expert_overlap)
        self.examples = scratch.examples if scratch is not None else {}
        self.device = metadata.token_ids.device
        self.eps = float(eps)
        self.tokens = tokens = int(metadata.token_ids.numel())
        self.rows = rows = int(metadata.starts.numel())
        if mode == "prefill" and rows != 1:
            raise ValueError("Hy4.1 prefill sliding-window staging requires a single request row")
        self.shard = SimpleNamespace(world_size=1, rank=0)
        self.head = SimpleNamespace(gather=SimpleNamespace(runtime=None))
        self.page_blocks = int(metadata.token_page_table.shape[1])
        hidden_width = weights.config_hidden
        device = self.device
        # Always declare the M-RoPE axis table at init: a lazy persistent_copy
        # inside rotary_angles would allocate during CUDA graph capture if a
        # 2-D (per-axis) position ever reached a text-only pool.
        self.rope_axes = persistent_copy(
            rope_axes_for(ROPE_SECTIONS, QK_ROPE_DIM // 2).to(device))
        self.position_axes = (
            len(ROPE_SECTIONS) if rotary_offset_region(pool) is not None else None)

        def ex(role, shape, dtype):
            return declaration_tensor(self.examples, role, shape, dtype, device)

        self._hidden_src = ex("hy41.src.hidden", (tokens, hidden_width), torch.bfloat16)
        # Four-stream input to the first iHC collapse: the embedding is one stream,
        # replicated across the 4 streams. A declared buffer with ``copy_`` avoids a
        # per-forward ``expand(...).contiguous()`` allocation (~48 MiB at a 2048-token
        # prefill chunk), and the capturer sees a stable address.
        self._hidden_streams = ex("hy41.src.hidden_streams", (tokens, 4, hidden_width),
                                  torch.bfloat16)
        self._q_resid_src = ex("hy41.src.q_resid", (tokens, 1024), torch.bfloat16)
        # Prefill graphs share one indexer cos/sin table, filled once per forward
        # and read by every sparse layer's write_keys/select_slots instead of
        # rebuilding it per layer. Decode graphs keep their Triton glue kernels.
        self._indexer_rope = (
            ex("hy41.indexer.rope", (tokens, 2 * ROPE_DIM), torch.float32)
            if tokens > 1 else None)
        # Prefill sliding layers use the window-width page_size=1 table over the
        # staging slab; decode graphs keep the 2048-page ring table.
        self._window_table = ex("hy41.window.slots",
                                (tokens, WINDOW if mode in ("prefill", "verify") else 2048), torch.int32)
        self._window_lengths = ex("hy41.window.lens", (tokens,), torch.int32)
        # --host-embedding parks the BF16 table in device-visible host memory
        # (~708 MiB VRAM saved); rows are gathered by a host-table kernel that
        # zeroes inactive rows, matching PreparedEmbedding's contract.
        from .byte_levers import is_host_embedded
        if is_host_embedded(weights.embed_tokens):
            from hyperflare_recipes.components.host_embedding import HostRowGather
            self.embedding = HostRowGather(weights.embed_tokens, rows=tokens)
        else:
            self.embedding = PreparedEmbedding(
                weights.embed_tokens, metadata.token_ids, ex("hy41.out.embed", (tokens, hidden_width), torch.bfloat16),
                num_rows=metadata.live_counts[:1], session=session, name=name + ".embedding",
            ).functional(session=session, dynamic_inputs=True)
        self.layers = tuple(
            PreparedHy41Layer(
                index, lw,
                build_layer_caches(index, pool, metadata, tokens, self.examples, device,
                                   self._window_table, self._window_lengths, mode=mode),
                self, metadata, pool, mode=mode, session=session,
                name=f"{name}.layer{index}", workspace=workspace, eps=eps,
                shared_expert_overlap=self.shared_expert_overlap)
            for index, lw in enumerate(weights.layers_static))
        first_indexer = next((layer.indexer for layer in self.layers if layer.indexer is not None), None)
        self._indexer_inv_freq = None if first_indexer is None else first_indexer.inv_freq
        self._indexer_theta = None if first_indexer is None else first_indexer.theta
        # Head rows cover every sample position (b*w in a verification graph, b when
        # speculation is off so the default catalog stays byte-identical).
        self.sample_rows = sample_rows = int(metadata.sample_indices.numel())
        self.collapsed = ex("hy41.out.collapsed", (sample_rows, hidden_width), torch.bfloat16)
        self.head_normed = ex("hy41.out.normed", (sample_rows, hidden_width), torch.bfloat16)
        self.logits = ex("hy41.out.logits", (sample_rows, int(weights.lm_head.out_features)), torch.float32)
        self.head_collapse = PreparedIHCHead(
            weights.hc_head["fn"], weights.hc_head["scale"], weights.hc_head["base"], rms_eps=eps)
        self.head_norm = PreparedTorchRMSNorm(
            self.collapsed, weights.norm.to(torch.bfloat16).contiguous(), self.head_normed,
            eps=eps, session=session, name=name + ".norm")
        self.scratch = SimpleNamespace(logits=self.logits, hidden=self.head_normed)
        # Draft-only aliases read by PreparedParallelDraftRound's target round.
        self.local_logits = self.logits
        self.auxiliary = None
        self.head_proj = None
        if sample:
            self.head_proj = PreparedVocabularyProjection(
                self.head_normed, weights.lm_head, self.logits, self.logits,
                runtime=None, session=session, coordinator=None, name=name + ".head",
                workspace=workspace,
            ).functional(session=session)
        self.history = pool.reserved_region("engram_history")
        self._history_out = ex("hy41.engram.history_tokens", (tokens, 2), torch.int64)

    def rope_theta(self, layer: int) -> float:
        from .config import ROPE_THETA_SLIDING, ROPE_THETA_SPARSE
        return ROPE_THETA_SPARSE if layer in SPARSE_LAYER_IDS else ROPE_THETA_SLIDING

    def engram_history_tokens(self, metadata, *, tokens=None, decode: bool = False) -> torch.Tensor:
        tokens = self.tokens if tokens is None else tokens
        device = metadata.positions.device
        if (decode and tokens == self.tokens and tokens
                and (device.type == "cuda" or os.environ.get("TRITON_INTERPRET") == "1")):
            out = self._history_out
            pad_id = int(self.weights.config.text["engram_pad_id"])
            torch.library.wrap_triton(_engram_history_tokens_kernel)[(tokens,)](
                metadata.token_ids, metadata.query_start_loc, metadata.requests,
                metadata.state_rows, metadata.positions, self.history, out, pad_id,
                T=tokens, HIST_ROWS=int(self.history.shape[0]), num_warps=1)
            return out
        idx = torch.arange(tokens, device=device)
        q0 = metadata.query_start_loc[:-1].long()[metadata.requests.long()]
        offset = idx - q0
        hist = self.history
        rows = metadata.state_rows.long()[metadata.requests.long()].clamp_min(0).clamp_max(hist.shape[0] - 1)
        positions = metadata.positions.long()
        pad_id = int(self.weights.config.text["engram_pad_id"])
        pad = torch.full_like(positions, pad_id)
        prev1 = torch.where(offset >= 1, metadata.token_ids[(idx - 1).clamp_min(0)],
                            torch.where(positions >= 1, hist[rows, 1], pad))
        hist_prev2 = torch.where(offset == 1, hist[rows, 1], hist[rows, 0])
        prev2 = torch.where(offset >= 2, metadata.token_ids[(idx - 2).clamp_min(0)],
                            torch.where(positions >= 2, hist_prev2, pad))
        return torch.stack((prev2, prev1), dim=1).contiguous()

    def commit_history(self, metadata, *, decode: bool = False) -> None:
        hist = self.history
        if (decode and (hist.is_cuda or os.environ.get("TRITON_INTERPRET") == "1")):
            rows = int(metadata.state_rows.numel())
            if rows:
                torch.library.wrap_triton(_commit_history_kernel)[(rows,)](
                    metadata.token_ids, metadata.query_start_loc, metadata.lengths,
                    metadata.state_rows, hist,
                    T=int(metadata.token_ids.numel()), HIST_ROWS=int(hist.shape[0]),
                    num_warps=1)
            return
        lengths = metadata.lengths.long()
        ends = metadata.query_start_loc[1:].long()
        token_ids = metadata.token_ids
        rows = metadata.state_rows.long().clamp_min(0).clamp_max(hist.shape[0] - 1)
        last = token_ids[(ends - 1).clamp_min(0)]
        prev = torch.where(lengths >= 2, token_ids[(ends - 2).clamp_min(0)], hist[rows, 1])
        # Padded graph rows are forced to state_rows == 0 by Metadata.set and alias the
        # live request on row 0. A scatter with duplicate indices is order-nondeterministic,
        # so every padded row writes exactly the bytes the live row it aliases writes (or
        # its current value when the destination has no live row): duplicate indices then
        # write identical values and the scatter is deterministic. Branchless on purpose —
        # a Python `if` on tensor data is a dynamo guard break inside the compiled forward.
        live = lengths >= 1
        index = torch.arange(rows.numel(), dtype=torch.long, device=rows.device)
        dummy = torch.full_like(rows, int(hist.shape[0]))
        owner = torch.full((int(hist.shape[0]) + 1,), -1, dtype=torch.long, device=rows.device)
        owner.scatter_(0, torch.where(live, rows, dummy), index)
        source = owner.index_select(0, rows)
        source = torch.where(source >= 0, source, index)
        noop = ~live & (source == index)
        hist[rows, 0] = torch.where(noop, hist[rows, 0], prev.index_select(0, source))
        hist[rows, 1] = torch.where(noop, hist[rows, 1], last.index_select(0, source))

    def release_outputs(self):
        self.scratch = None

    def __call__(self, metadata=None):
        m = self.metadata if metadata is None else metadata
        tokens = self.tokens
        if isinstance(self.embedding, PreparedEmbedding):
            hidden = self.embedding(token_ids=m.token_ids, num_rows=m.live_counts[:1])
        else:
            hidden = self.embedding(m.token_ids, m.live_counts[:1])
        if self.vision_state is not None and self.mode == "prefill":
            self.vision_state.inject(m, hidden)
        self._hidden_streams.copy_(hidden[:, None, :].expand(tokens, 4, hidden.shape[-1]))
        hidden = self._hidden_streams
        positions = m.positions
        rotary = rotary_positions(m)
        if self.mode == "prefill":
            table, lengths = prefill_window_table(positions, prefill_start(positions), tokens)
            self._window_table.copy_(table)
            self._window_lengths.copy_(lengths)
        elif self.mode == "verify":
            table, lengths = verify_window_table(positions, m.requests, m.starts,
                                                 tokens_per_row=int(m.max_query_tokens))
            self._window_table.copy_(table)
            self._window_lengths.copy_(lengths)
        else:
            rows = m.state_rows.long()[m.requests.long()].clamp_max(self.pool.memory_capacity[0] - 1)
            self._window_table.copy_(rows[:, None].expand(-1, self._window_table.shape[1]).to(torch.int32))
            self._window_lengths.copy_(
                torch.where(positions >= 0, positions.long() + 1, torch.zeros_like(positions, dtype=torch.long))
                .clamp(max=1048576).to(torch.int32))
        if self._indexer_rope is not None and self._indexer_inv_freq is not None:
            rope_cos, rope_sin = indexer_rope_cos_sin(
                rotary, self._indexer_theta, self.rope_axes,
                inverse_frequency=self._indexer_inv_freq)
            self._indexer_rope[:, :ROPE_DIM].copy_(rope_cos)
            self._indexer_rope[:, ROPE_DIM:].copy_(rope_sin)
        for layer in self.layers:
            hidden = layer(hidden, rotary, token_ids=m.token_ids, metadata=m)
        sel = m.sample_indices.long()
        streams = hidden[sel]
        gates = self.head_collapse.gates(streams)
        self.head_collapse.apply(streams, gates, out=self.collapsed)
        normed = self.head_norm(self.collapsed)
        logits = self.head_proj(self.head_normed) if self.head_proj is not None else None
        if self.mode != "verify":
            self.commit_history(m, decode=self.mode == "decode" and self.tokens == 1)
        # DFly2.1 draft: expose the 5 anchor layers' per-token top-2048 selections
        # (declaration buffers, no copy) so the speculative context can save the
        # endpoint rows into the continuation draft_index regions. Default (no
        # draft) keeps the historical None auxiliary so its graph is unchanged.
        auxiliary = self._draft_auxiliary()
        if self.mode == "verify":
            return normed, logits, auxiliary, self._verify_records()
        return normed, logits, auxiliary, ()

    def _draft_auxiliary(self):
        """DFly2.1 draft: the 5 anchor layers' per-token top-2048 selections (no copy)."""
        if getattr(self.weights, "draft", None) is None:
            return None
        from .config import DFLY_TARGET_KV_LAYERS

        return tuple(self.layers[layer].indexer.selected
                     for layer in DFLY_TARGET_KV_LAYERS
                     if self.layers[layer].indexer is not None)

    def _verify_records(self):
        """Staging tensors returned to the caller and consumed by :meth:`commit`.

        ``(window_slabs, sparse_stages, rope_table)``: per sliding layer its
        verification slab; per sparse layer its indexer's staged token keys,
        pooled keys, destination slots, completion mask, and prior plane bytes;
        and the shared indexer rotary table. Everything is a returned graph
        tensor so the commit is capture-legal and sees the forward's writes.
        """
        window_slabs = tuple(layer.caches.stage_flat for layer in self.layers
                             if layer.caches.stage_flat is not None)
        sparse_stages = tuple(
            (layer.index, layer.indexer._verify_keys, layer.indexer._verify_pooled,
             layer.indexer._verify_slot, layer.indexer._verify_complete, layer.indexer._verify_old)
            for layer in self.layers
            if layer.indexer is not None and layer.indexer._verify_keys is not None)
        return window_slabs, sparse_stages, self._indexer_rope

    def _commit_verify_history(self, counts, metadata) -> None:
        """Commit the last two accepted tokens of each request to the Engram history."""
        hist = self.history
        lengths = counts.long()
        qsl = metadata.query_start_loc.long()
        token_ids = metadata.token_ids
        total = int(token_ids.numel())
        starts_row = qsl[:-1]
        ends = (starts_row + lengths).clamp(min=1, max=total)
        rows = metadata.state_rows.long().clamp_min(0).clamp_max(int(hist.shape[0]) - 1)
        last = token_ids[(ends - 1).clamp(0, total - 1)]
        prev = torch.where(lengths >= 2, token_ids[(ends - 2).clamp(0, total - 1)], hist[rows, 1])
        live = lengths >= 1
        index = torch.arange(int(rows.numel()), dtype=torch.long, device=rows.device)
        dummy = torch.full_like(rows, int(hist.shape[0]))
        owner = torch.full((int(hist.shape[0]) + 1,), -1, dtype=torch.long, device=rows.device)
        owner.scatter_(0, torch.where(live, rows, dummy), index)
        source = owner.index_select(0, rows)
        source = torch.where(source >= 0, source, index)
        noop = ~live & (source == index)
        hist[rows, 0] = torch.where(noop, hist[rows, 0], prev.index_select(0, source))
        hist[rows, 1] = torch.where(noop, hist[rows, 1], last.index_select(0, source))

    def _commit_verify_indexer_tail(self, counts, metadata, sparse_stages, rope_table) -> None:
        """Commit accepted candidates' indexer tail and completed pooled groups.

        Branchless and static-shape (capture-legal). Each sparse layer wrote
        candidate completed groups into their (uncommitted) plane slots and kept
        the previous bytes in the stage; accepted rows stay, rejected completed
        rows restore the previous bytes, and the tail takes the newest accepted
        token per (row, slot).
        """
        positions = metadata.positions.long()
        qsl = metadata.query_start_loc.long()
        lengths = counts.long()
        total = int(positions.numel())
        req = metadata.requests.long()
        col = torch.arange(total, device=positions.device) - qsl[:-1][req]
        ok = (positions >= 0) & (col >= 0) & (col < lengths[req])
        rows = metadata.state_rows.long()[req]
        slot_mod = positions.clamp_min(0).remainder(INDEX_KPOOL)
        idxr_by_index = {layer.index: layer.indexer for layer in self.layers
                         if layer.indexer is not None}
        for index, keys, pooled, slot, complete, old in sparse_stages:
            idxr = idxr_by_index[index]
            plane_rows = int(idxr.plane_flat.shape[0])
            safe_slot = slot.clamp(0, plane_rows - 1)
            value = torch.where(ok[:, None], pooled, old).to(idxr.plane_flat.dtype)
            has_any = complete.any()
            anchor = complete.to(torch.int8).argmax().view(1)
            anchor_slot = safe_slot.index_select(0, anchor).squeeze(0)
            anchor_val = torch.where(has_any, value.index_select(0, anchor).squeeze(0),
                                     idxr.plane_flat.index_select(0, anchor_slot.view(1)).squeeze(0))
            dst = torch.where(complete, safe_slot, anchor_slot.expand_as(safe_slot))
            src = torch.where(complete[:, None], value, anchor_val.unsqueeze(0))
            idxr.plane_flat[dst] = src

            # Newest accepted token per (state row, slot) wins in the tail.
            tail_rows = int(idxr.tail_keys.shape[0])
            r = rows.clamp(0, tail_rows - 1)
            encoded = torch.where(ok, positions.clamp_min(0) * total
                                  + torch.arange(total, device=positions.device),
                                  torch.full_like(positions, -1))
            slots = torch.arange(INDEX_KPOOL, device=positions.device)
            scratch = getattr(idxr, "_prefill_scratch", None)
            if scratch is not None and scratch[1].numel() == tail_rows * INDEX_KPOOL:
                best_all = scratch[1]
                best_all.fill_(-1)
            else:
                best_all = torch.full((tail_rows * INDEX_KPOOL,), -1, dtype=torch.long,
                                      device=positions.device)
            best_all.scatter_reduce_(0, r * INDEX_KPOOL + slot_mod, encoded,
                                     reduce="amax", include_self=True)
            best = best_all.index_select(
                0, (r[:, None] * INDEX_KPOOL + slots[None, :]).reshape(-1)).view(total, INDEX_KPOOL)
            winner = torch.where(best >= 0, best.remainder(total),
                                 torch.zeros_like(best)).clamp(0, total - 1)
            fresh = keys[winner].to(idxr.tail_keys.dtype)
            current = idxr.tail_keys[r]
            idxr.tail_keys[r] = torch.where((best >= 0)[:, :, None], fresh, current)
            if rope_table is not None:
                fresh_rope = rope_table[winner].view(total, INDEX_KPOOL, 2 * ROPE_DIM)
                current_rope = idxr.tail_rope[r]
                idxr.tail_rope[r] = torch.where((best >= 0)[:, :, None], fresh_rope, current_rope)

    def commit(self, counts, records=None, metadata=None):
        """Commit only the accepted verification prefix into persistent state."""
        if self.mode != "verify":
            return counts
        if records is None or metadata is None:
            raise ValueError("Hy4.1 verification commit requires staged records and metadata")
        window_slabs, sparse_stages, rope_table = records
        sliding = [layer for layer in self.layers if layer.caches.stage_flat is not None]
        if len(window_slabs) != len(sliding):
            raise ValueError("Hy4.1 verification commit records do not match the decoder's staging slabs")
        for layer, slab in zip(sliding, window_slabs):
            commit_verify_window(layer.caches.window_flat, slab, counts, metadata)
        self._commit_verify_indexer_tail(counts, metadata, sparse_stages, rope_table)
        self._commit_verify_history(counts, metadata)
        return counts


