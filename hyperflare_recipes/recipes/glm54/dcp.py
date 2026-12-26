# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Token-striped GLM-5.4 attention over shared logical page tables."""

from __future__ import annotations

from dataclasses import dataclass, field

import torch
import triton
import triton.language as tl
from ignition.preparation.disposable import storage_ranges
from ignition.preparation.examples import declaration_tensor
from ignition.preparation.persistent import persistent_empty
from ignition.preparation.tensor_metadata import record_numeric_tensor

from hyperflare_recipes.components.collectives import (
    PreparedAllGather,
    PreparedVarlenGather,
)
from hyperflare_recipes.components.head_exchange import PreparedLseReduceScatter

from .contract import INDEX_TOPK, LATENT_RECORD_BYTES, PAGE_RECORDS
from .recipe import context_window_records


@dataclass(frozen=True)
class Glm54ContextShards:
    """The rank is a device binding, not a constant in the shared TP forward."""

    rank: int = 0
    world: int = 1
    index: torch.Tensor | None = None

    def __post_init__(self):
        if self.world not in (1, 4, 8) or not 0 <= self.rank < self.world:
            raise ValueError(
                "GLM-5.4 requires a rank within a context group of 1, 4 or 8"
            )
        if self.world > 1 and (
            self.index is None
            or self.index.shape != (1,)
            or self.index.dtype != torch.int64
        ):
            raise ValueError(
                "GLM-5.4 context shards require a one-element int64 rank tensor"
            )

    @classmethod
    def on(cls, rank, world, device):
        index = persistent_empty((1,), torch.int64, device).fill_(rank)
        record_numeric_tensor(index)
        return cls(rank, world, index)

    @property
    def page_tokens(self):
        return PAGE_RECORDS * self.world

    @property
    def owner(self):
        return 0 if self.index is None else self.index

    def local_tokens(self, lengths):
        """Count records owned by this rank strictly below each global endpoint."""
        lengths = lengths.clamp_min(0)
        return lengths // self.world + (lengths % self.world > self.owner).to(
            lengths.dtype
        )

    def token_slots(self, positions, tables, requests=None):
        """Translate active owned positions to slots without expanding the request table per token."""
        local = positions.clamp_min(0).long() // self.world
        column = local // PAGE_RECORDS
        safe = column.clamp_max(tables.shape[-1] - 1)
        if requests is not None:
            page = tables[requests.long(), safe]
        elif tables.shape[0] == 1:
            page = tables[0, safe]
        else:
            page = tables.gather(-1, safe.unsqueeze(-1)).squeeze(-1)
        live = (positions >= 0) & (positions % self.world == self.owner)
        live = live & (column < tables.shape[-1]) & (page >= 0)
        return torch.where(live, page.long() * PAGE_RECORDS + local % PAGE_RECORDS, -1)

    def swa_lengths(self, positions, lengths):
        # Every rank writes the ring. Including it only on the query token's owner makes
        # the partial softmax domains disjoint, even when the global selection is empty.
        return torch.where(
            (positions >= 0) & (positions % self.world == self.owner), lengths, 0
        )

    def decode_selection(self, selection, metadata, *, anchor, draft):
        """Return the physical attention pair and the pair carried to the next layer or draft step."""
        if not anchor:
            # IndexShare and loop cycle 1 already hold the anchor's physical slots.
            return selection, selection
        physical = self.filter_local_selected_indices(
            *selection, metadata.block_table, metadata.requests
        )
        # Draft iteration appends and evicts in the global top-k before partitioning it again.
        return physical, selection if draft else physical

    def filter_local_selected_indices(self, indices, counts, tables, requests=None):
        """Compact an anchor's selection in order, with one table per request or query."""
        physical = torch.empty_like(indices, memory_format=torch.contiguous_format)
        lengths = torch.empty_like(counts, memory_format=torch.contiguous_format)
        _filter_local(
            indices, counts, tables, requests, self.index, self.world, physical, lengths
        )
        return physical, lengths


@triton.jit
def _filter_local_kernel(
    Selected,
    Counts,
    Tables,
    Requests,
    Rank,
    Output,
    Lengths,
    selected_stride,
    selected_col,
    count_stride,
    req_stride,
    table_stride,
    table_col,
    tables,
    columns,
    WORLD: tl.constexpr,
    PAGE: tl.constexpr,
    WIDTH: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    rank = 0 if Rank is None else tl.load(Rank)
    if Requests is None:
        req = tl.where(tables == 1, 0, row)
    else:
        req = tl.load(Requests + row * req_stride)
    i = tl.arange(0, BLOCK)
    token = tl.load(
        Selected + row * selected_stride + i * selected_col, mask=i < WIDTH, other=-1
    )
    live = (
        (i < tl.load(Counts + row * count_stride))
        & (token >= 0)
        & (token % WORLD == rank)
    )
    local = token // WORLD
    col = local // PAGE
    valid = live & (req >= 0) & (req < tables) & (col < columns)
    page = tl.load(
        Tables + req.to(tl.int64) * table_stride + col * table_col, mask=valid, other=-1
    )
    keep = (page >= 0).to(tl.int32)
    slot = tl.cumsum(keep, axis=0) - 1
    count = tl.sum(keep, axis=0)
    tl.store(Output + row * WIDTH + slot, page * PAGE + local % PAGE, mask=keep != 0)
    tl.store(Output + row * WIDTH + i, -1, mask=(i >= count) & (i < WIDTH))
    tl.store(Lengths + row, count)


@torch.library.custom_op(
    "flare::glm54_filter_local", mutates_args=("output", "lengths")
)
def _filter_local(
    indices: torch.Tensor,
    counts: torch.Tensor,
    tables: torch.Tensor,
    requests: torch.Tensor | None,
    rank: torch.Tensor | None,
    world: int,
    output: torch.Tensor,
    lengths: torch.Tensor,
) -> None:
    rows, width = indices.shape
    _filter_local_kernel[(rows,)](
        indices,
        counts,
        tables,
        requests,
        rank,
        output,
        lengths,
        *indices.stride(),
        counts.stride(0),
        0 if requests is None else requests.stride(0),
        *tables.stride(),
        *tables.shape,
        WORLD=world,
        PAGE=PAGE_RECORDS,
        WIDTH=width,
        BLOCK=triton.next_power_of_2(width),
        num_warps=8,
    )


@_filter_local.register_fake
def _fake_filter_local(indices, counts, tables, requests, rank, world, output, lengths):
    pass


@triton.jit
def _pack_candidates_kernel(
    Indices,
    Scores,
    Lengths,
    Rank,
    Packed,
    index_row,
    index_col,
    score_row,
    score_col,
    length_stride,
    WORLD: tl.constexpr,
    TOPK: tl.constexpr,
):
    row = tl.program_id(0)
    col = tl.arange(0, TOPK)
    local = tl.load(Indices + row * index_row + col * index_col)
    score = tl.load(Scores + row * score_row + col * score_col)
    length = tl.load(Lengths + row * length_stride)
    valid = (local >= 0) & (local < length) & (tl.abs(score) < float("inf"))
    token = local * WORLD + tl.load(Rank).to(tl.int32)
    dst = Packed + (row * TOPK + col) * 2
    # GLM-5.4's 2^20-token context fits exactly in the integer range of FP32.
    tl.store(dst, tl.where(valid, score, -float("inf")))
    tl.store(dst + 1, tl.where(valid, token, -1).to(tl.float32))


@torch.library.custom_op("flare::glm54_pack_candidates", mutates_args=("packed",))
def _pack_candidates(
    indices: torch.Tensor,
    scores: torch.Tensor,
    lengths: torch.Tensor,
    rank: torch.Tensor,
    world: int,
    packed: torch.Tensor,
) -> None:
    _pack_candidates_kernel[(indices.shape[0],)](
        indices,
        scores,
        lengths,
        rank,
        packed,
        *indices.stride(),
        *scores.stride(),
        lengths.stride(0),
        WORLD=world,
        TOPK=INDEX_TOPK,
        num_warps=4,
    )


@_pack_candidates.register_fake
def _fake_pack_candidates(indices, scores, lengths, rank, world, packed):
    pass


def pack_candidates(indices, scores, lengths, rank, world):
    """Pack each rank's unpooled local indices as FP32 (score, global token) pairs."""
    rows = indices.shape[0]
    if (
        world not in (4, 8)
        or indices.shape != (rows, INDEX_TOPK)
        or scores.shape != indices.shape
        or lengths.shape != (rows,)
        or rank.shape != (1,)
        or rank.dtype != torch.int64
        or scores.dtype != torch.float32
    ):
        raise ValueError(
            "GLM-5.4 candidate packing requires TP4/TP8, 2048 indices and FP32 scores per row, "
            "local lengths and an int64 device rank"
        )
    packed = torch.empty(
        (rows, INDEX_TOPK, 2), device=indices.device, dtype=torch.float32
    )
    _pack_candidates(indices, scores, lengths, rank, world, packed)
    return packed


@triton.jit
def _pair_topk_kernel(Gathered, Pairs, TOPK: tl.constexpr):
    # Rank-local selection need not return candidates in score order. Sort two ranks
    # per CTA and retain only their best half, independently of the TP width.
    pair = tl.program_id(0)
    offset = pair * (2 * TOPK) + tl.arange(0, 2 * TOPK)
    score = tl.load(Gathered + offset * 2)
    raw = tl.load(Gathered + offset * 2 + 1)
    token = tl.where((raw >= 0) & (raw < 16777216), raw, -1.0).to(tl.int32)
    valid = (
        (token >= 0) & (raw == token.to(tl.float32)) & (tl.abs(score) < float("inf"))
    )
    # Canonicalize signed zero and order all FP32 bits before the inverted token ID.
    bits = score.to(tl.int32, bitcast=True)
    bits = tl.where((bits & 0x7FFFFFFF) == 0, 0, bits)
    ordered = tl.where(bits < 0, bits ^ 0x7FFFFFFF, bits)
    keys = (ordered.to(tl.int64) << 32) | (0x7FFFFFFF - token).to(tl.int64)
    best = tl.topk(tl.where(valid, keys, -9223372036854775808), TOPK, descending=True)
    tl.store(Pairs + pair * TOPK + tl.arange(0, TOPK), best)


@triton.jit
def _merge_candidates_kernel(
    Pairs, Indices, Counts, PAIRS: tl.constexpr, TOPK: tl.constexpr
):
    row = tl.program_id(0)
    col = tl.arange(0, TOPK)
    base = Pairs + row * PAIRS * TOPK
    keys = tl.load(base + col)
    for pair in tl.range(1, PAIRS):
        # Oppositely ordered lists form a bitonic sequence. The upper half after
        # one comparison contains every winner; only its 11 merge steps remain.
        reverse = tl.load(base + (pair + 1) * TOPK - 1 - col)
        keys = tl.bitonic_merge(tl.maximum(keys, reverse), descending=True)
    present = keys != -9223372036854775808
    token = 0x7FFFFFFF - keys.to(tl.int32)
    tl.store(Indices + row * TOPK + col, tl.where(present, token, -1))
    tl.store(Counts + row, tl.sum(present.to(tl.int32), axis=0))


@torch.library.custom_op(
    "flare::glm54_merge_candidates", mutates_args=("pairs", "indices", "counts")
)
def _merge_candidates(
    gathered: torch.Tensor,
    pairs: torch.Tensor,
    indices: torch.Tensor,
    counts: torch.Tensor,
) -> None:
    rows, num_pairs, topk = pairs.shape
    _pair_topk_kernel[(rows * num_pairs,)](gathered, pairs, TOPK=topk, num_warps=16)
    _merge_candidates_kernel[(rows,)](
        pairs, indices, counts, PAIRS=num_pairs, TOPK=topk, num_warps=8
    )


@_merge_candidates.register_fake
def _fake_merge_candidates(gathered, pairs, indices, counts):
    pass


def merge_candidates(gathered):
    """Return global logical positions by descending score then ascending ID, padded with -1, and live counts."""
    rows, width, fields = gathered.shape
    if (
        width not in (4 * INDEX_TOPK, 8 * INDEX_TOPK)
        or fields != 2
        or gathered.dtype != torch.float32
        or not gathered.is_contiguous()
    ):
        raise ValueError(
            "GLM-5.4 candidate merge requires contiguous FP32 [rows, (4 or 8) * 2048, 2] pairs"
        )
    pairs = torch.empty(
        (rows, width // (2 * INDEX_TOPK), INDEX_TOPK),
        dtype=torch.int64,
        device=gathered.device,
    )
    indices = torch.empty((rows, INDEX_TOPK), dtype=torch.int32, device=gathered.device)
    counts = torch.empty((rows,), dtype=torch.int32, device=gathered.device)
    _merge_candidates(gathered, pairs, indices, counts)
    return indices, counts


@triton.jit
def _pack_records_kernel(
    Cache,
    Table,
    End,
    Rank,
    Records,
    Counts,
    first,
    columns,
    page_stride,
    WORLD: tl.constexpr,
    PAGE: tl.constexpr,
    WINDOW: tl.constexpr,
    WORDS: tl.constexpr,
    IN_PLACE: tl.constexpr,
):
    rank = tl.load(Rank)
    end = tl.minimum(tl.maximum(tl.load(End).to(tl.int64), 0), columns * PAGE * WORLD)
    if tl.program_id(0) == 0:
        owners = tl.arange(0, WORLD)
        owned = (end + WORLD - 1 - owners) // WORLD
        tl.store(
            Counts + owners,
            tl.minimum(tl.maximum(owned - first, 0), WINDOW) * (4 * WORDS),
        )
    limit = tl.minimum((end + WORLD - 1 - rank) // WORLD - first, WINDOW)
    # The gated fixed-width transport also reads the suffix of a partial window.
    stop = limit if IN_PLACE else tl.where(end > first * WORLD, WINDOW, 0)
    dst = rank * WINDOW if IN_PLACE else 0
    i = tl.program_id(0)
    word = tl.arange(0, 256)
    while i < stop:
        local = first + i
        page = tl.load(Table + local // PAGE, mask=i < limit, other=-1).to(tl.int64)
        offset = page * page_stride + (local % PAGE) * WORDS
        data = tl.load(
            Cache + offset + word, mask=(page >= 0) & (word < WORDS), other=0
        )
        tl.store(Records + (dst + i) * WORDS + word, data, mask=word < WORDS)
        i += tl.num_programs(0)


@torch.library.custom_op(
    "flare::glm54_pack_records", mutates_args=("records", "counts")
)
def pack_records(
    cache: torch.Tensor,
    table: torch.Tensor,
    end: torch.Tensor,
    rank: torch.Tensor,
    first: int,
    records: torch.Tensor,
    counts: torch.Tensor,
) -> None:
    """Pack one local window and publish identical live byte counts on every rank."""
    window = records.shape[1] // LATENT_RECORD_BYTES
    _pack_records_kernel[(min(512, window),)](
        cache.view(torch.int32),
        table,
        end,
        rank,
        records.view(torch.int32),
        counts,
        first,
        table.numel(),
        cache.stride(0) // 4,
        WORLD=counts.numel(),
        PAGE=PAGE_RECORDS,
        WINDOW=window,
        WORDS=LATENT_RECORD_BYTES // 4,
        IN_PLACE=records.shape[0] > 1,
    )


@pack_records.register_fake
def _fake_pack_records(cache, table, end, rank, first, records, counts):
    pass


@triton.jit
def _scatter_records_kernel(
    Records,
    Counts,
    Slab,
    first,
    WORLD: tl.constexpr,
    WINDOW: tl.constexpr,
    WORDS: tl.constexpr,
):
    owner = tl.program_id(1)
    limit = tl.load(Counts + owner) // (4 * WORDS)
    i = tl.program_id(0)
    word = tl.arange(0, 256)
    while i < limit:
        token = (first + i) * WORLD + owner
        data = tl.load(
            Records + (owner * WINDOW + i) * WORDS + word, mask=word < WORDS, other=0
        )
        tl.store(Slab + token * WORDS + word, data, mask=word < WORDS)
        i += tl.num_programs(0)


@torch.library.custom_op("flare::glm54_scatter_records", mutates_args=("slab",))
def scatter_records(
    records: torch.Tensor, counts: torch.Tensor, first: int, slab: torch.Tensor
) -> None:
    """Place live rank prefixes at global token offsets, leaving the unused suffix untouched."""
    world = counts.numel()
    window = records.shape[1] // LATENT_RECORD_BYTES
    _scatter_records_kernel[(min(128, window), world)](
        records.view(torch.int32),
        counts,
        slab.view(torch.int32),
        first,
        WORLD=world,
        WINDOW=window,
        WORDS=LATENT_RECORD_BYTES // 4,
    )


@scatter_records.register_fake
def _fake_scatter_records(records, counts, first, slab):
    pass


class PreparedGlm54ContextGather:
    """Gather a single prefill sequence into one slab reused by all serialized layers and graphs."""

    def __init__(self, shards, tokens, *, runtime, session, coordinator):
        if shards.world not in (4, 8) or tokens <= 0 or tokens % shards.page_tokens:
            raise ValueError(
                "GLM-5.4 context gather requires complete TP4 or TP8 pages"
            )
        self.shards = shards
        world = shards.world
        device = shards.index.device
        self.window = min(context_window_records(world), tokens // world)
        self.slab = torch.zeros(
            (tokens // PAGE_RECORDS, PAGE_RECORDS, LATENT_RECORD_BYTES),
            dtype=torch.uint8,
            device=device,
        )
        self.records = torch.empty(
            (world, self.window * LATENT_RECORD_BYTES), dtype=torch.uint8, device=device
        )
        self.counts = torch.zeros(world, dtype=torch.int64, device=device)
        args = {
            "runtime": runtime,
            "session": session,
            "coordinator": coordinator,
            "name": "glm54.prefill.records",
        }
        if world == 4:
            self.source = None
            self.gather = PreparedVarlenGather(
                self.records, self.counts, **args
            ).functional(session=session)
        else:
            # PCIe all_gather_varlen admits only TP2/4. A single BF16 transport row preserves
            # the rank-major byte layout at TP8. Rank zero owns the first token of every window.
            self.source = torch.zeros_like(self.records[:1])
            self.gather = PreparedAllGather(
                self.source.view(torch.bfloat16),
                self.records.view(torch.bfloat16).view(1, -1),
                has_gate=True,
                **args,
            ).functional(session=session)

    def zero_ranges(self):
        return storage_ranges((self.slab, self.records, self.counts, self.source))

    def __call__(self, cache, table, end):
        world = self.shards.world
        if (
            table.shape != (self.slab.shape[0] // world,)
            or not table.is_contiguous()
            or end.shape != (1,)
        ):
            raise ValueError(
                "GLM-5.4 context gather requires one full request page table and endpoint"
            )
        for first in range(0, table.numel() * PAGE_RECORDS, self.window):
            source = self.records if self.source is None else self.source
            pack_records(
                cache, table, end, self.shards.index, first, source, self.counts
            )
            if self.source is None:
                self.gather(output=self.records, counts=self.counts)
            else:
                self.gather(
                    source.view(torch.bfloat16),
                    output=self.records.view(torch.bfloat16).view(1, -1),
                    gate=self.counts.view(torch.int32)[:1],
                )
            scatter_records(self.records, self.counts, first, self.slab)
        return self.slab


@dataclass(frozen=True)
class ContextParallel:
    """Shared TP transports and declaration operands for target and draft attention."""

    shards: Glm54ContextShards
    heads: object
    candidates: object
    coordinator: object
    gather: PreparedGlm54ContextGather
    examples: dict = field(default_factory=dict, compare=False, repr=False)


class PreparedGlm54DecodeHeadExchange:
    """Gather absorbed queries before sparse decode and reduce partial values by natural-log LSE."""

    def __init__(self, context, query, output, *, session, name):
        rows, local_heads, dim = query.shape
        heads = local_heads * context.shards.world
        self.query = declaration_tensor(
            context.examples,
            "glm54.query",
            (rows, heads, dim),
            query.dtype,
            query.device,
        )
        self.partial = declaration_tensor(
            context.examples,
            "glm54.partial",
            (rows, heads, output.shape[-1]),
            output.dtype,
            output.device,
        )
        self.lse = declaration_tensor(
            context.examples, "glm54.lse", (rows, heads), torch.float32, query.device
        )
        args = {
            "runtime": context.heads,
            "session": session,
            "coordinator": context.coordinator,
        }
        self.gather = PreparedAllGather(
            query.view(rows, -1),
            self.query.view(rows, -1),
            name=f"{name}.gather_heads",
            **args,
        )
        self.combine = PreparedLseReduceScatter(
            self.partial, self.lse, output, name=f"{name}.combine", **args
        )
        self.shape = self.query.shape

    def functional(self, *, session):
        self.gather.functional(session=session)
        self.combine.functional(session=session)
        self.query = self.partial = self.lse = None

    def gather_query(self, query):
        return self.gather(query.contiguous().view(query.shape[0], -1)).view(self.shape)
