# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Decode context parallel (DCP) placement and sparse top-k candidate exchange for Mistral 5.

Tokens are interleaved across tensor-parallel ranks with GROUP=1: global position ``t``
belongs to rank ``t % W`` at local index ``t // W``. Each rank stores ``PAGE_TOKENS = 64``
local records per physical KV/index page, so one shared logical page covers ``64 * W``
global positions across the rank group (128 tokens at TP2, 256 at TP4).

During Sparse MQA and MTP attention, every rank scores its local index cache, packs
descending ``(orderable_score, global_pos)`` 64-bit keys, all-gathers across ranks, merges
the exact global top-2048 via a bitonic split, and filters/compacts the indices it owns.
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
_EMPTY_KEY = -9223372036854775808
_POS_BIAS = 2147483647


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
    bits = scores.to(tl.int32, bitcast=True)
    return tl.where(bits < 0, bits ^ 2147483647, bits)


@triton.jit
def _pack_candidates_kernel(
    indices_ptr,
    scores_ptr,
    local_lens_ptr,
    packed_ptr,
    rank_ptr,
    idx_stride,
    score_stride,
    packed_stride,
    WORLD: tl.constexpr,
    TOPK: tl.constexpr,
):
    """Pack valid local (score, global_pos) candidates into descending int64 sort keys."""
    row = tl.program_id(0).to(tl.int64)
    rank = tl.load(rank_ptr).to(tl.int64)
    local_len = tl.load(local_lens_ptr + row).to(tl.int32)
    col = tl.arange(0, TOPK)
    local_idx = tl.load(indices_ptr + row * idx_stride + col)
    score = tl.load(scores_ptr + row * score_stride + col)
    valid = (local_idx >= 0) & (local_idx < local_len) & (score == score)
    global_pos = local_idx.to(tl.int64) * WORLD + rank
    keys = tl.where(
        valid,
        (_orderable(score).to(tl.int64) << 32) | (2147483647 - global_pos),
        -9223372036854775808,
    )
    keys = tl.sort(keys, descending=True)
    tl.store(packed_ptr + row * packed_stride + col, keys)


@triton.jit
def _merge_owned_topk_kernel(
    gathered_ptr,
    out_ptr,
    rank_ptr,
    gathered_stride,
    out_stride,
    WORLD: tl.constexpr,
    TOPK: tl.constexpr,
):
    """Exact bitonic top-K merge across W ranks, filtering and compacting this rank's local indices."""
    row = tl.program_id(0).to(tl.int64)
    rank = tl.load(rank_ptr).to(tl.int64)
    col = tl.arange(0, TOPK)
    base = gathered_ptr + row * gathered_stride
    if WORLD == 2:
        a = tl.load(base + col)
        b = tl.load(base + (2 * TOPK - 1) - col)
        keys = tl.maximum(a, b)
    elif WORLD == 4:
        a0 = tl.load(base + col)
        a1 = tl.load(base + (2 * TOPK - 1) - col)
        m01 = tl.sort(tl.maximum(a0, a1), descending=True)
        b0 = tl.load(base + 2 * TOPK + col)
        b1 = tl.load(base + (4 * TOPK - 1) - col)
        m23 = tl.sort(tl.maximum(b0, b1), descending=False)
        keys = tl.maximum(m01, m23)
    else:
        keys = tl.load(base + col)

    present = keys != -9223372036854775808
    global_pos = 2147483647 - (keys & 4294967295)
    owned = present & ((global_pos % WORLD) == rank)
    local_idx = (global_pos // WORLD).to(tl.int32)
    slot = tl.cumsum(owned.to(tl.int32), 0) - 1
    tl.store(out_ptr + row * out_stride + col, tl.full((TOPK,), -1, tl.int32))
    tl.debug_barrier()
    tl.store(out_ptr + row * out_stride + slot, local_idx, mask=owned)


def _launch(kernel, grid, args, **meta):
    from torch.fx.experimental.proxy_tensor import get_proxy_mode

    if torch.compiler.is_compiling() or get_proxy_mode() is not None:
        torch.library.wrap_triton(kernel)[grid](*args, **meta)
    else:
        kernel[grid](*args, **meta)


def prepare_pack_candidates(
    indices: torch.Tensor,
    scores: torch.Tensor,
    local_lens: torch.Tensor,
    packed: torch.Tensor,
    shards: ContextShards,
    *,
    num_warps: int = 8,
):
    """Precompile ``_pack_candidates_kernel`` so CUDA graph capture performs zero JIT work."""
    topk = int(indices.shape[1])
    opts = dict(WORLD=shards.world, TOPK=topk, num_warps=num_warps)
    compiled = prepare_triton(
        _pack_candidates_kernel,
        (
            indices,
            scores,
            local_lens,
            packed,
            shards.index,
            int(indices.stride(0)),
            int(scores.stride(0)),
            int(packed.stride(0)),
        ),
        (int(indices.shape[0]), 1, 1),
        **opts,
    ).compiled
    return compiled, opts


def pack_candidates(
    indices: torch.Tensor,
    scores: torch.Tensor,
    local_lens: torch.Tensor,
    packed: torch.Tensor,
    shards: ContextShards,
    *,
    compiled=None,
    options: dict | None = None,
    num_warps: int = 8,
) -> None:
    """Pack valid local (score, global_pos) candidates into descending int64 keys in ``packed``."""
    rows, topk = int(indices.shape[0]), int(indices.shape[1])
    args = (
        indices,
        scores,
        local_lens,
        packed,
        shards.index,
        int(indices.stride(0)),
        int(scores.stride(0)),
        int(packed.stride(0)),
    )
    if compiled is not None:
        assert options is not None
        launch_triton(_pack_candidates_kernel, compiled, args, (rows, 1, 1), **options)
    else:
        _launch(_pack_candidates_kernel, (rows,), args, WORLD=shards.world, TOPK=topk, num_warps=num_warps)


def prepare_merge_owned_topk(
    gathered: torch.Tensor,
    out: torch.Tensor,
    shards: ContextShards,
    *,
    num_warps: int = 8,
):
    """Precompile ``_merge_owned_topk_kernel`` so CUDA graph capture performs zero JIT work."""
    topk = int(out.shape[1])
    opts = dict(WORLD=shards.world, TOPK=topk, num_warps=num_warps)
    compiled = prepare_triton(
        _merge_owned_topk_kernel,
        (
            gathered,
            out,
            shards.index,
            int(gathered.stride(0)),
            int(out.stride(0)),
        ),
        (int(out.shape[0]), 1, 1),
        **opts,
    ).compiled
    return compiled, opts


def merge_owned_topk(
    gathered: torch.Tensor,
    out: torch.Tensor,
    shards: ContextShards,
    *,
    compiled=None,
    options: dict | None = None,
    num_warps: int = 8,
) -> None:
    """Merge gathered candidates across ranks and compact this rank's owned local indices into ``out``."""
    rows, topk = int(out.shape[0]), int(out.shape[1])
    args = (
        gathered,
        out,
        shards.index,
        int(gathered.stride(0)),
        int(out.stride(0)),
    )
    if compiled is not None:
        assert options is not None
        launch_triton(_merge_owned_topk_kernel, compiled, args, (rows, 1, 1), **options)
    else:
        _launch(_merge_owned_topk_kernel, (rows,), args, WORLD=shards.world, TOPK=topk, num_warps=num_warps)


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
    "merge_owned_topk",
    "pack_candidates",
    "prepare_merge_owned_topk",
    "prepare_pack_candidates",
]
