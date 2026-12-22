# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Decode context parallel (DCP) placement and sparse top-k candidate exchange for Mistral 5.

Tokens are interleaved across tensor-parallel ranks with GROUP=1: global position ``t``
belongs to rank ``t % W`` at local index ``t // W``. Each rank stores ``PAGE_TOKENS = 64``
local records per physical KV/index page, so one shared logical page covers ``64 * W``
global positions across the rank group (128 tokens at TP2, 256 at TP4).

During Sparse MQA and MTP attention, every rank scores its local index cache, sanitizes
its top-2048 float32 scores (4 bytes/candidate), all-gathers scores across ranks (skipping
the exchange completely via a device gate when all rows have ``global_pos < topk``),
merges the exact global top-2048 via a deterministic total-order bitonic split, and
filters/compacts the local indices it owns. Queries are all-gathered across head shards,
attended locally with ``output_lse`` (base e), and combined back to each rank's head shard
via ``PreparedLseReduceScatter``.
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
_EMPTY_KEY = tl.constexpr(-9223372036854775808)
_LOCAL_IDX_MASK = tl.constexpr(0x3FFFFFFF)  # 30 bits -> supports >1B local tokens (2B-4B global context)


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
def _score_to_key(score, rank_tag: tl.constexpr, own_idx_enc, is_valid):
    """Build monotonic descending int64 key: ``(orderable_f32 << 32) | (rank_tag << 30) | own_idx_enc``."""
    ord_s = _orderable(score).to(tl.int64)
    key = (ord_s << 32) | (tl.full((), rank_tag, dtype=tl.int64) << 30) | own_idx_enc.to(tl.int64)
    return tl.where(is_valid, key, _EMPTY_KEY)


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
    HAS_GATE: tl.constexpr,
):
    """Merge ``WORLD`` rank score lists into the exact global top-``TOPK`` and compact this rank's owned indices.

    Uses a deterministic total order across all ranks: ``(orderable_f32(score), 3 - rank, -local_idx)``.
    Because distinct ranks have distinct ``3 - rank`` tags in bits ``[31:30]``, peer indices never
    affect cross-rank comparisons, so every rank agrees on the exact same global top-``TOPK`` partition
    while only exchanging 4-byte float32 scores over the interconnect.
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
    own_valid = (own_idx >= 0) & (own_idx < local_len)
    own_enc = tl.where(own_valid, _LOCAL_IDX_MASK - own_idx, 0)

    s0 = tl.load(base_g + cols).to(tl.float32)
    s1 = tl.load(base_g + TOPK + cols).to(tl.float32)
    is_r0 = rank == 0
    is_r1 = rank == 1
    v0 = (s0 > -float("inf")) & (s0 == s0) & tl.where(is_r0, own_valid, True)
    v1 = (s1 > -float("inf")) & (s1 == s1) & tl.where(is_r1, own_valid, True)
    k0 = tl.sort(_score_to_key(s0, 3, tl.where(is_r0, own_enc, 0), v0), descending=True)
    k1 = tl.sort(_score_to_key(s1, 2, tl.where(is_r1, own_enc, 0), v1), descending=False)
    top = tl.maximum(k0, k1)

    if WORLD == 4:
        s2 = tl.load(base_g + 2 * TOPK + cols).to(tl.float32)
        s3 = tl.load(base_g + 3 * TOPK + cols).to(tl.float32)
        is_r2 = rank == 2
        is_r3 = rank == 3
        v2 = (s2 > -float("inf")) & (s2 == s2) & tl.where(is_r2, own_valid, True)
        v3 = (s3 > -float("inf")) & (s3 == s3) & tl.where(is_r3, own_valid, True)
        k2 = tl.sort(_score_to_key(s2, 1, tl.where(is_r2, own_enc, 0), v2), descending=True)
        k3 = tl.sort(_score_to_key(s3, 0, tl.where(is_r3, own_enc, 0), v3), descending=False)
        top23 = tl.maximum(k2, k3)
        top = tl.maximum(tl.sort(top, descending=True), tl.sort(top23, descending=False))

    own_tag = 3 - rank
    valid = top != _EMPTY_KEY
    owner_tag = ((top >> 30) & 3).to(tl.int32)
    owned = valid & (owner_tag == own_tag)
    local_idx = (_LOCAL_IDX_MASK - (top & _LOCAL_IDX_MASK)).to(tl.int32)

    # Compact owned indices to the front via descending sort on validity bit.
    compact_keys = (owned.to(tl.int64) << 32) | tl.where(owned, (_LOCAL_IDX_MASK - local_idx).to(tl.int64), 0)
    compacted = tl.sort(compact_keys, descending=True)
    keep = (compacted >> 32) != 0
    out_idx = tl.where(keep, (_LOCAL_IDX_MASK - (compacted & _LOCAL_IDX_MASK)).to(tl.int32), -1)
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


def prepare_pack_scores(
    indices: torch.Tensor,
    scores: torch.Tensor,
    local_lens: torch.Tensor,
    packed: torch.Tensor,
    *,
    gate: torch.Tensor | None = None,
):
    rows, topk = int(indices.shape[0]), int(indices.shape[1])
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
        _launch(_pack_scores_kernel, (rows,), args, TOPK=topk, HAS_GATE=gate is not None, num_warps=4)


def prepare_merge_owned_topk(
    gathered_scores: torch.Tensor,
    own_indices: torch.Tensor,
    local_lens: torch.Tensor,
    out_indices: torch.Tensor,
    shards: ContextShards,
    *,
    gate: torch.Tensor | None = None,
):
    if shards.world not in (2, 4):
        raise ValueError(f"Mistral 5 DCP merge supports world sizes 2 and 4, got {shards.world}")
    assert shards.index is not None
    rows, topk = int(out_indices.shape[0]), int(out_indices.shape[1])
    num_warps = 8 if shards.world == 2 else 16
    gate_arg = local_lens if gate is None else gate
    options = dict(WORLD=shards.world, TOPK=topk, HAS_GATE=gate is not None, num_warps=num_warps)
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
    if shards.world not in (2, 4):
        raise ValueError(f"Mistral 5 DCP merge supports world sizes 2 and 4, got {shards.world}")
    assert shards.index is not None
    rows, topk = int(out_indices.shape[0]), int(out_indices.shape[1])
    num_warps = 8 if shards.world == 2 else 16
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
            HAS_GATE=gate is not None,
            num_warps=num_warps,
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
