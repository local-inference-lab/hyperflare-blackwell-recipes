# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Decode context parallel (DCP) placement and sparse top-k candidate exchange for Mistral 5.

Tokens are interleaved across tensor-parallel ranks with GROUP=1: global position ``t``
belongs to rank ``t % W`` at local index ``t // W``. Each rank stores ``PAGE_TOKENS = 64``
local records per physical KV/index page, so one shared logical page covers ``64 * W``
global positions across the rank group (128 tokens at TP2, 256 at TP4, 512 at TP8).

During Sparse MQA and MTP attention, every rank scores its local index cache, sanitizes
its top-2048 float32 scores (4 bytes/candidate), all-gathers scores across ranks (skipping
the exchange completely via a device gate when all rows have ``global_pos < topk``),
finds its exact owned prefix in the global top-2048 under the deterministic total order
``(score, -rank, -local_idx)`` via one local sort and a rank-local cutoff binary search,
and writes its owned indices front-compacted in descending ``(score, -local_idx)`` order
with ``-1`` padding. Downstream selected-position attention accepts arbitrary index order.
Queries are all-gathered across head shards, attended locally with ``output_lse`` (base e),
and combined back to each rank's head shard via ``PreparedLseReduceScatter``.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import triton
import triton.language as tl

from ignition.preparation.triton import launch_triton, prepare_triton

from .pool import PAGE_TOKENS

# Rows per collective slice: bounds head-exchange and candidate-gather scratch during chunked prefill.
SLICE_ROWS = 256
_SUPPORTED_MERGE_WORLDS = (2, 4, 8)
_EMPTY_KEY = tl.constexpr(-9223372036854775808)
_INVALID_ORD = tl.constexpr(-2147483648)  # INT32_MIN < ord(-FLT_MAX) - 1 = -2139095041
_LOCAL_IDX_MASK = tl.constexpr(0x3FFFFFFF)  # 30 bits -> supports >1B local tokens (2B-8B global context)


@dataclass(frozen=True)
class ContextShards:
    """One rank's share of the interleaved global context (GROUP=1).

    Compiled forwards are shared by every rank, so ``index`` holds this rank as a
    one-element int64 device tensor rather than a traced Python constant.
    """

    rank: int = 0
    world: int = 1
    index: torch.Tensor | None = None

    def __post_init__(self) -> None:
        if self.world < 1 or not 0 <= self.rank < self.world:
            raise ValueError("Mistral 5 context shards require a rank within a positive world")
        if self.world > 1 and (
            self.index is None or self.index.shape != (1,) or self.index.dtype != torch.int64
        ):
            raise ValueError("Mistral 5 context shards require the rank as a one-element int64 device tensor")

    @classmethod
    def on(cls, rank: int, world: int, device: torch.device | str) -> ContextShards:
        return cls(rank, world, torch.tensor([rank], dtype=torch.int64, device=device))

    @property
    def owner(self) -> int | torch.Tensor:
        return 0 if self.index is None else self.index

    @property
    def page_tokens(self) -> int:
        return PAGE_TOKENS * self.world

    def token_slots(self, positions: torch.Tensor, tables: torch.Tensor) -> torch.Tensor:
        """Return local physical KV/index slot per global position, or -1 if inactive/peer-owned."""
        local = positions.clamp(min=0) // self.world
        column = (local // PAGE_TOKENS).clamp(0, tables.shape[-1] - 1)
        if tables.ndim == 2 and tables.shape[0] == 1 and positions.ndim == 1:
            page = tables[0].index_select(0, column.long()).long()
        else:
            page = tables.gather(-1, column[..., None].long()).squeeze(-1).long()
        live = (positions >= 0) & (positions % self.world == self.owner) & (page >= 0)
        return torch.where(live, page * PAGE_TOKENS + local % PAGE_TOKENS, -1)

    def local_tokens(self, lengths: torch.Tensor) -> torch.Tensor:
        """Return this rank's count of owned positions in ``[0, lengths)``."""
        safe = lengths.clamp(min=0)
        return safe // self.world + (safe % self.world > self.owner).to(lengths.dtype)


@triton.jit
def _orderable(scores):
    """Map non-NaN float32 scores to order-preserving signed int32 keys (``-0.0`` canonicalized to ``+0.0``)."""
    bits = scores.to(tl.int32, bitcast=True)
    ord_s = tl.where(bits < 0, bits ^ 2147483647, bits)
    return tl.where(scores == 0.0, 0, ord_s)


@triton.jit
def _compute_merge_gate_kernel(
    positions_ptr,
    gate_ptr,
    ROWS: tl.constexpr,
    TOPK: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Set ``gate[0] = 1`` iff any row has ``global_pos >= TOPK`` (needs cross-rank top-k merge)."""
    need = tl.zeros((), dtype=tl.int32)
    offs = tl.arange(0, BLOCK)
    for start in range(0, ROWS, BLOCK):
        idx = start + offs
        mask = idx < ROWS
        pos = tl.load(positions_ptr + idx, mask=mask, other=-1).to(tl.int64)
        if tl.max((pos >= TOPK).to(tl.int32), axis=0) > 0:
            need = 1
    tl.store(gate_ptr, need)


@triton.jit
def _pack_scores_kernel(
    indices_ptr,
    scores_ptr,
    local_lens_ptr,
    packed_ptr,
    gate_ptr,
    idx_stride,
    score_stride,
    packed_stride,
    TOPK: tl.constexpr,
    HAS_GATE: tl.constexpr,
):
    """Sanitize local top-k float32 scores into ``packed_ptr`` (invalid/out-of-range -> ``-inf``)."""
    if HAS_GATE:
        if tl.load(gate_ptr) == 0:
            return
    row = tl.program_id(0).to(tl.int64)
    local_len = tl.load(local_lens_ptr + row).to(tl.int32)
    cols = tl.arange(0, TOPK)
    idx = tl.load(indices_ptr + row * idx_stride + cols).to(tl.int32)
    score = tl.load(scores_ptr + row * score_stride + cols).to(tl.float32)
    valid = (idx >= 0) & (idx < local_len) & (score == score)
    out = tl.where(valid, score, -float("inf"))
    tl.store(packed_ptr + row * packed_stride + cols, out)


@triton.jit
def _merge_owned_topk_kernel(
    gathered_scores_ptr,
    own_indices_ptr,
    local_lens_ptr,
    out_indices_ptr,
    rank_ptr,
    gate_ptr,
    gathered_stride,
    own_stride,
    out_stride,
    WORLD: tl.constexpr,
    TOPK: tl.constexpr,
    ITERS: tl.constexpr,
    HAS_GATE: tl.constexpr,
):
    """Select this rank's exact owned entries in the global top-``TOPK`` and write them front-compacted.

    All ranks agree on the deterministic descending total order ``(score, -rank, -local_idx)``
    over valid candidates (``0 <= local_idx < local_len``, non-NaN, ``score > -inf``). Each rank
    sorts only its own ``TOPK`` candidates once, then binary-searches over ``[0, num_own_valid]``
    for the largest prefix ``lo`` whose element ``lo - 1`` has global rank ``<= TOPK`` across all
    ``WORLD`` ranks. Valid owned indices are written front-compacted in descending
    ``(score, -local_idx)`` order followed by ``-1`` padding.
    """
    if HAS_GATE:
        if tl.load(gate_ptr) == 0:
            return
    row = tl.program_id(0).to(tl.int64)
    rank = tl.load(rank_ptr).to(tl.int32)
    local_len = tl.load(local_lens_ptr + row).to(tl.int32)
    cols = tl.arange(0, TOPK)
    base_g = gathered_scores_ptr + row * gathered_stride

    own_idx = tl.load(own_indices_ptr + row * own_stride + cols).to(tl.int32)
    s_own = tl.load(base_g + rank.to(tl.int64) * TOPK + cols).to(tl.float32)
    own_valid = (own_idx >= 0) & (own_idx < local_len) & (s_own > -float("inf")) & (s_own == s_own)
    # _LOCAL_IDX_MASK is (1 << 30) - 1, so XOR reverses valid 30-bit local_idx order without underflow.
    own_enc = tl.where(own_valid, own_idx ^ _LOCAL_IDX_MASK, 0).to(tl.int64)
    own_key = tl.where(own_valid, (_orderable(s_own).to(tl.int64) << 32) | own_enc, _EMPTY_KEY)

    k_own = tl.sort(own_key, descending=True)
    ord_own_sorted = (k_own >> 32).to(tl.int32)
    idx_own_sorted = (k_own & _LOCAL_IDX_MASK).to(tl.int32) ^ _LOCAL_IDX_MASK
    num_own_valid = tl.sum((k_own != _EMPTY_KEY).to(tl.int32), axis=0)

    if WORLD == 2:
        peer = 1 - rank
        s_peer = tl.load(base_g + peer.to(tl.int64) * TOPK + cols).to(tl.float32)
        peer_valid = (s_peer > -float("inf")) & (s_peer == s_peer)
        # Sentinelize invalid peer slots to INT32_MIN so peer_valid does not stay live across ITERS.
        ord_peer = tl.where(peer_valid, _orderable(s_peer), _INVALID_ORD)
        peer_higher = (peer < rank).to(tl.int32)

    lo = tl.zeros((), dtype=tl.int32)
    hi = num_own_valid
    for _ in range(ITERS):
        if lo < hi:
            mid = (lo + hi + 1) >> 1
            pivot = tl.sum(tl.where(cols == (mid - 1), ord_own_sorted, 0), axis=0)
            if WORLD == 2:
                # Lower ranks win cross-rank score ties: ord_peer >= pivot iff ord_peer > pivot - 1.
                # Valid scores (> -inf) satisfy ord >= -2139095040, so pivot - 1 >= -2139095041 > _INVALID_ORD.
                thresh = pivot - peer_higher
                global_rank = mid + tl.sum((ord_peer > thresh).to(tl.int32), axis=0)
            else:
                global_rank = mid
                for p in range(WORLD):
                    if p != rank:
                        s_p = tl.load(base_g + p * TOPK + cols).to(tl.float32)
                        v_p = (s_p > -float("inf")) & (s_p == s_p)
                        thresh = pivot - (p < rank).to(tl.int32)
                        global_rank += tl.sum((v_p & (_orderable(s_p) > thresh)).to(tl.int32), axis=0)
            fits = global_rank <= TOPK
            lo = tl.where(fits, mid, lo)
            hi = tl.where(fits, hi, mid - 1)

    out_idx = tl.where(cols < lo, idx_own_sorted, -1)
    tl.store(out_indices_ptr + row * out_stride + cols, out_idx)


def _launch(kernel, grid, args, **meta):
    from torch.fx.experimental.proxy_tensor import get_proxy_mode

    if torch.compiler.is_compiling() or get_proxy_mode() is not None:
        torch.library.wrap_triton(kernel)[grid](*args, **meta)
    else:
        kernel[grid](*args, **meta)


def prepare_compute_merge_gate(positions: torch.Tensor, gate: torch.Tensor, *, topk: int):
    rows = int(positions.shape[0])
    block = min(1024, triton.next_power_of_2(max(rows, 32)))
    options = dict(ROWS=rows, TOPK=int(topk), BLOCK=block, num_warps=4)
    compiled = prepare_triton(_compute_merge_gate_kernel, (positions, gate), (1, 1, 1), **options).compiled
    return compiled, options


def compute_merge_gate(
    positions: torch.Tensor,
    gate: torch.Tensor,
    *,
    topk: int,
    compiled=None,
    options: dict | None = None,
) -> None:
    if compiled is not None:
        assert options is not None
        launch_triton(_compute_merge_gate_kernel, compiled, (positions, gate), (1, 1, 1), **options)
    else:
        rows = int(positions.shape[0])
        block = min(1024, triton.next_power_of_2(max(rows, 32)))
        _launch(_compute_merge_gate_kernel, (1,), (positions, gate), ROWS=rows, TOPK=int(topk), BLOCK=block, num_warps=4)


def _validate_topk(topk: int) -> None:
    if topk < 1 or (topk & (topk - 1)) != 0:
        raise ValueError(f"Mistral 5 DCP requires a positive power-of-two topk, got {topk}")


def prepare_pack_scores(
    indices: torch.Tensor,
    scores: torch.Tensor,
    local_lens: torch.Tensor,
    packed: torch.Tensor,
    *,
    gate: torch.Tensor | None = None,
):
    rows, topk = int(indices.shape[0]), int(indices.shape[1])
    _validate_topk(topk)
    gate_arg = local_lens if gate is None else gate
    has_gate = gate is not None
    options = dict(TOPK=topk, HAS_GATE=has_gate, num_warps=4)
    compiled = prepare_triton(
        _pack_scores_kernel,
        (
            indices,
            scores,
            local_lens,
            packed,
            gate_arg,
            int(indices.stride(0)),
            int(scores.stride(0)),
            int(packed.stride(0)),
        ),
        (rows, 1, 1),
        **options,
    ).compiled
    return compiled, options


def pack_scores(
    indices: torch.Tensor,
    scores: torch.Tensor,
    local_lens: torch.Tensor,
    packed: torch.Tensor,
    *,
    gate: torch.Tensor | None = None,
    compiled=None,
    options: dict | None = None,
) -> None:
    rows, topk = int(indices.shape[0]), int(indices.shape[1])
    gate_arg = local_lens if gate is None else gate
    args = (
        indices,
        scores,
        local_lens,
        packed,
        gate_arg,
        int(indices.stride(0)),
        int(scores.stride(0)),
        int(packed.stride(0)),
    )
    if compiled is not None:
        assert options is not None
        launch_triton(_pack_scores_kernel, compiled, args, (rows, 1, 1), **options)
    else:
        _validate_topk(topk)
        _launch(_pack_scores_kernel, (rows,), args, TOPK=topk, HAS_GATE=gate is not None, num_warps=4)


def _validate_merge_args(shards: ContextShards, topk: int) -> int:
    if shards.world not in _SUPPORTED_MERGE_WORLDS:
        raise ValueError(f"Mistral 5 DCP merge supports world sizes 2, 4, and 8, got {shards.world}")
    _validate_topk(topk)
    # Range [0, topk] has topk + 1 outcomes; bit_length() == ceil(log2(topk + 1)) guarantees lo == hi.
    return topk.bit_length()


def prepare_merge_owned_topk(
    gathered_scores: torch.Tensor,
    own_indices: torch.Tensor,
    local_lens: torch.Tensor,
    out_indices: torch.Tensor,
    shards: ContextShards,
    *,
    gate: torch.Tensor | None = None,
):
    rows, topk = int(out_indices.shape[0]), int(out_indices.shape[1])
    iters = _validate_merge_args(shards, topk)
    assert shards.index is not None
    num_warps = 8
    gate_arg = local_lens if gate is None else gate
    options = dict(
        WORLD=shards.world,
        TOPK=topk,
        ITERS=iters,
        HAS_GATE=gate is not None,
        num_warps=num_warps,
    )
    compiled = prepare_triton(
        _merge_owned_topk_kernel,
        (
            gathered_scores,
            own_indices,
            local_lens,
            out_indices,
            shards.index,
            gate_arg,
            int(gathered_scores.stride(0)),
            int(own_indices.stride(0)),
            int(out_indices.stride(0)),
        ),
        (rows, 1, 1),
        **options,
    ).compiled
    return compiled, options


def merge_owned_topk(
    gathered_scores: torch.Tensor,
    own_indices: torch.Tensor,
    local_lens: torch.Tensor,
    out_indices: torch.Tensor,
    shards: ContextShards,
    *,
    gate: torch.Tensor | None = None,
    compiled=None,
    options: dict | None = None,
) -> None:
    rows, topk = int(out_indices.shape[0]), int(out_indices.shape[1])
    if compiled is None:
        iters = _validate_merge_args(shards, topk)
    assert shards.index is not None
    gate_arg = local_lens if gate is None else gate
    args = (
        gathered_scores,
        own_indices,
        local_lens,
        out_indices,
        shards.index,
        gate_arg,
        int(gathered_scores.stride(0)),
        int(own_indices.stride(0)),
        int(out_indices.stride(0)),
    )
    if compiled is not None:
        assert options is not None
        launch_triton(_merge_owned_topk_kernel, compiled, args, (rows, 1, 1), **options)
    else:
        _launch(
            _merge_owned_topk_kernel,
            (rows,),
            args,
            WORLD=shards.world,
            TOPK=topk,
            ITERS=iters,
            HAS_GATE=gate is not None,
            num_warps=8,
        )


@dataclass(frozen=True)
class ContextParallel:
    """Decode context parallel resources shared by all Sparse MQA and MTP layers of one rank."""

    shards: ContextShards
    heads: object
    candidates: object
    coordinator: object
    remote: bool = False

    def slices(self, rows: int) -> list[tuple[int, int]]:
        return [(start, min(start + SLICE_ROWS, rows)) for start in range(0, rows, SLICE_ROWS)]


__all__ = [
    "ContextParallel",
    "ContextShards",
    "SLICE_ROWS",
    "compute_merge_gate",
    "merge_owned_topk",
    "pack_scores",
    "prepare_compute_merge_gate",
    "prepare_merge_owned_topk",
    "prepare_pack_scores",
]
