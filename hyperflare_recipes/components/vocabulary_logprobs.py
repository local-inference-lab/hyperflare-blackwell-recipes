# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Raw generation logprobs from vocabulary shards and bounded statistic exchanges."""

import torch
import triton
import triton.language as tl

from ignition.preparation.triton import launch_triton, prepare_triton
from ignition.preparation.persistent import persistent_copy

from hyperflare_recipes.components.collectives import PreparedAllGather
from ignition.components.completion import (
    LOGPROB_FIELDS, LOGPROB_PAIR_FIELDS, MAX_LOGPROB_TOKEN_IDS,
    MAX_TOP_LOGPROBS, validate_completion_buffers,
)
from ignition.components.logprobs import _position, _sort_key, _sort_pair

_STAT_TILE = 4096
_CANDIDATE_TILE = 512
_CANDIDATES = 32
_CANDIDATE_STEP = _CANDIDATE_TILE - _CANDIDATES
_TARGET_CTAS = 512
_MAX_CHUNKS = 32
_MERGE_BLOCK = 512
_SUMMARY = 256  # FP32 words; the first 64 words also carry 32 uint64 sort keys.
_CHOSEN = 64
_REQUESTED = 65


@triton.jit
def _row_requested(Requested, Slots, Live, row, SLOTS: tl.constexpr):
    live = tl.load(Live)
    in_bounds = row < live
    slot = tl.load(Slots + row, in_bounds, other=-1)
    valid = in_bounds & (slot >= 0) & (slot < SLOTS)
    return tl.load(Requested + slot, valid, other=0) != 0


@triton.jit
def _merge_chunk_keys(Keys, index, CHUNKS: tl.constexpr, CANDIDATES: tl.constexpr, BLOCK: tl.constexpr):
    k = tl.arange(0, BLOCK)
    total: tl.constexpr = CHUNKS * CANDIDATES
    base = index.to(tl.int64) * total
    keys = tl.load(Keys + base + k, k < total, other=0)
    keys = tl.sort(keys, descending=True)
    if total > BLOCK:
        step: tl.constexpr = BLOCK - CANDIDATES
        for start in range(BLOCK, total, step):
            idx = start + (k - CANDIDATES)
            incoming = tl.load(Keys + base + idx, (k >= CANDIDATES) & (idx < total), other=0)
            keys = tl.where(k < CANDIDATES, keys, incoming)
            keys = tl.sort(keys, descending=True)
    return keys


@triton.jit
def _raw_tile_statistics(x):
    maximum = tl.max(x, 0)
    mass = tl.sum(tl.exp(x - tl.where(maximum == -float("inf"), 0., maximum)), 0)
    return maximum, mass


@triton.jit
def _raw_local_statistics(Stats, distribution, TILES: tl.constexpr, BLOCK: tl.constexpr):
    tiles = tl.arange(0, BLOCK)
    base = (distribution * TILES + tiles) * 2
    maxima = tl.load(Stats + base, tiles < TILES, other=-float("inf"))
    masses = tl.load(Stats + base + 1, tiles < TILES, other=0.)
    maximum = tl.max(maxima, 0)
    mass = tl.sum(masses * tl.exp(maxima - tl.where(maximum == -float("inf"), 0., maximum)), 0)
    return maximum, mass


@triton.jit
def _raw_global_lse(Gathered, distribution, WORLD: tl.constexpr, BLOCK: tl.constexpr,
                    WORDS: tl.constexpr, AT: tl.constexpr):
    ranks = tl.arange(0, BLOCK)
    base = (distribution * WORLD + ranks) * WORDS + AT
    maxima = tl.load(Gathered + base, ranks < WORLD, other=-float("inf"))
    masses = tl.load(Gathered + base + 1, ranks < WORLD, other=0.)
    maximum = tl.max(maxima, 0)
    return maximum + tl.log(tl.sum(masses * tl.exp(maxima - maximum), 0))


@triton.jit
def _check_requested(Requested, Slots, Live, Gate,
                     BATCH: tl.constexpr, SLOTS: tl.constexpr, PAD: tl.constexpr):
    live = tl.load(Live)
    rows = tl.arange(0, PAD)
    in_bounds = (rows < BATCH) & (rows < live)
    slot = tl.load(Slots + rows, in_bounds, other=-1)
    valid = in_bounds & (slot >= 0) & (slot < SLOTS)
    req = tl.load(Requested + slot, valid, other=0) != 0
    any_req = tl.sum(req.to(tl.int32), 0) > 0
    tl.store(Gate, any_req.to(tl.int32))


@triton.jit
def _statistics(
    Logits, Records, Frame, Requested, Slots, Epochs, Live, Stats, Gate, SampleIndices,
    LOCAL: tl.constexpr, V: tl.constexpr, Offset,
    WIDTH: tl.constexpr, TILES: tl.constexpr, CHUNKS: tl.constexpr, SLOTS: tl.constexpr,
    FIELDS: tl.constexpr, BLOCK: tl.constexpr,
    HAS_INDICES: tl.constexpr = False, HAS_GATE: tl.constexpr = True,
):
    row = tl.program_id(0)
    if HAS_GATE:
        if tl.load(Gate) == 0:
            return
    elif not _row_requested(Requested, Slots, Live, row, SLOTS):
        return
    col = tl.program_id(1)
    chunk = tl.program_id(2)
    offset = tl.load(Offset)
    _, _, valid = _position(Records, Frame, Requested, Slots, Epochs, Live, row, col, SLOTS, FIELDS)
    if valid:
        index = row * WIDTH + col
        logit_row = tl.load(SampleIndices + index).to(tl.int64) if HAS_INDICES else index.to(tl.int64)
        k = tl.arange(0, BLOCK)
        chunk_max = tl.full((), -float("inf"), dtype=tl.float32)
        chunk_mass = tl.full((), 0.0, dtype=tl.float32)
        for tile in range(chunk, TILES, CHUNKS):
            ids = tile * BLOCK + k
            x = tl.load(
                Logits + logit_row * LOCAL + ids,
                (ids < LOCAL) & (ids + offset < V),
                other=-float("inf"),
            ).to(tl.float32)
            tile_max = tl.max(x, 0)
            tile_safe = tl.where(tile_max == -float("inf"), 0.0, tile_max)
            tile_mass = tl.sum(tl.exp(x - tile_safe), 0)
            new_max = tl.maximum(chunk_max, tile_max)
            new_safe = tl.where(new_max == -float("inf"), 0.0, new_max)
            chunk_mass = (
                chunk_mass * tl.exp(chunk_max - new_safe)
                + tile_mass * tl.exp(tile_max - new_safe)
            )
            chunk_max = new_max
        out_index = index * CHUNKS + chunk
        tl.store(Stats + out_index * 2, chunk_max)
        tl.store(Stats + out_index * 2 + 1, chunk_mass)


@triton.jit
def _local_normalization(
    Records, Frame, Requested, Slots, Epochs, Live, Stats, Output, Gate,
    WIDTH: tl.constexpr, CHUNKS: tl.constexpr, SLOTS: tl.constexpr,
    FIELDS: tl.constexpr, BLOCK: tl.constexpr, WORDS: tl.constexpr,
    SINGLE_RANK: tl.constexpr = False, HAS_GATE: tl.constexpr = True,
):
    row = tl.program_id(0)
    if HAS_GATE:
        if tl.load(Gate) == 0:
            return
    elif not _row_requested(Requested, Slots, Live, row, SLOTS):
        return
    col = tl.program_id(1)
    _, _, valid = _position(Records, Frame, Requested, Slots, Epochs, Live, row, col, SLOTS, FIELDS)
    maximum = tl.full((), -float("inf"), dtype=tl.float32)
    mass = tl.full((), 0.0, dtype=tl.float32)
    if valid:
        chunks = tl.arange(0, BLOCK)
        base = ((row * WIDTH + col) * CHUNKS + chunks) * 2
        maxima = tl.load(Stats + base, chunks < CHUNKS, other=-float("inf"))
        masses = tl.load(Stats + base + 1, chunks < CHUNKS, other=0.0)
        maximum = tl.max(maxima, 0)
        safe = tl.where(maximum == -float("inf"), 0.0, maximum)
        mass = tl.sum(masses * tl.exp(maxima - safe), 0)
    if SINGLE_RANK:
        if valid:
            tl.store(Output + row * WIDTH + col, maximum + tl.log(mass))
    else:
        tl.store(Output + (row * WIDTH + col) * WORDS, maximum)
        tl.store(Output + (row * WIDTH + col) * WORDS + 1, mass)


@triton.jit
def _global_normalization(Records, Frame, Requested, Slots, Epochs, Live, Gathered, Lse, Gate,
                          WIDTH: tl.constexpr, SLOTS: tl.constexpr, FIELDS: tl.constexpr,
                          WORLD: tl.constexpr, BLOCK: tl.constexpr, WORDS: tl.constexpr):
    if tl.load(Gate) == 0:
        return
    row, col = tl.program_id(0), tl.program_id(1)
    _, _, valid = _position(Records, Frame, Requested, Slots, Epochs, Live, row, col, SLOTS, FIELDS)
    if valid:
        ranks = tl.arange(0, BLOCK)
        base = ((row * WIDTH + col) * WORLD + ranks) * WORDS
        maxima = tl.load(Gathered + base, ranks < WORLD, other=-float("inf"))
        masses = tl.load(Gathered + base + 1, ranks < WORLD, other=0.)
        maximum = tl.max(maxima, 0)
        lse = maximum + tl.log(tl.sum(masses * tl.exp(maxima - maximum), 0))
        tl.store(Lse + row * WIDTH + col, lse)


@triton.jit
def _candidates(
    Logits, Records, Frame, Requested, Slots, Epochs, Live, Counts, Lse, Keys, Gate, SampleIndices,
    LOCAL: tl.constexpr, V: tl.constexpr, Offset,
    WIDTH: tl.constexpr, TILES: tl.constexpr, CHUNKS: tl.constexpr, SLOTS: tl.constexpr,
    FIELDS: tl.constexpr, BLOCK: tl.constexpr, CANDIDATES: tl.constexpr,
    HAS_INDICES: tl.constexpr = False, HAS_GATE: tl.constexpr = True,
):
    row = tl.program_id(0)
    if HAS_GATE:
        if tl.load(Gate) == 0:
            return
    elif not _row_requested(Requested, Slots, Live, row, SLOTS):
        return
    col = tl.program_id(1)
    chunk = tl.program_id(2)
    offset = tl.load(Offset)
    slot, _, valid = _position(Records, Frame, Requested, Slots, Epochs, Live, row, col, SLOTS, FIELDS)
    if valid:
        if tl.load(Counts + slot) == 0:
            index = row * WIDTH + col
            logit_row = tl.load(SampleIndices + index).to(tl.int64) if HAS_INDICES else index.to(tl.int64)
            lse = tl.load(Lse + index)
            k = tl.arange(0, BLOCK)
            if TILES == 1:
                inside = (k < LOCAL) & (k + offset < V)
                x = tl.load(Logits + logit_row * LOCAL + k, inside, other=-float("inf")).to(tl.float32)
                x -= lse
                # Sort the reported FP32 values, including ties created by subtraction.
                best = tl.sort(tl.where(inside, _sort_key(x, k + offset), 0), descending=True)
            else:
                step: tl.constexpr = BLOCK - CANDIDATES
                best = tl.zeros((BLOCK,), dtype=tl.uint64)
                min_top = tl.full((), 0, dtype=tl.uint64)
                for tile in range(chunk, TILES, CHUNKS):
                    ids = tile * step + (k - CANDIDATES)
                    inside = (k >= CANDIDATES) & (ids < LOCAL) & (ids + offset < V)
                    x = tl.load(
                        Logits + logit_row * LOCAL + ids,
                        inside,
                        other=-float("inf"),
                    ).to(tl.float32)
                    x -= lse
                    # Sort the reported FP32 values, including ties created by subtraction.
                    incoming = tl.where(inside, _sort_key(x, ids + offset), 0)
                    if tl.max(incoming, 0) > min_top:
                        best = tl.where(k < CANDIDATES, best, incoming)
                        best = tl.sort(best, descending=True)
                        min_top = tl.sum(tl.where(k == CANDIDATES - 1, best, 0), 0)
            out_index = index * CHUNKS + chunk
            tl.store(Keys + out_index * CANDIDATES + k, best, k < CANDIDATES)


@triton.jit
def _pack(
    Logits, Records, Frame, Requested, Slots, Epochs, Live, Counts, TokenIds, Keys, Summary, Gate, SampleIndices,
    LOCAL: tl.constexpr, V: tl.constexpr, Offset, WIDTH: tl.constexpr,
    CHUNKS: tl.constexpr, SLOTS: tl.constexpr, FIELDS: tl.constexpr,
    BLOCK: tl.constexpr, CANDIDATES: tl.constexpr, IDS: tl.constexpr,
    WORDS: tl.constexpr, CHOSEN: tl.constexpr, REQUESTED: tl.constexpr,
    HAS_INDICES: tl.constexpr = False,
):
    if tl.load(Gate) == 0:
        return
    row, col = tl.program_id(0), tl.program_id(1)
    offset = tl.load(Offset)
    slot, token, valid = _position(Records, Frame, Requested, Slots, Epochs, Live, row, col, SLOTS, FIELDS)
    if valid:
        index = row * WIDTH + col
        logit_row = tl.load(SampleIndices + index).to(tl.int64) if HAS_INDICES else index.to(tl.int64)
        owned = (token >= offset) & (token < offset + LOCAL) & (token < V)
        chosen = tl.load(Logits + logit_row * LOCAL + token - offset, owned, other=0.).to(tl.float32)
        tl.store(Summary + index * WORDS + CHOSEN, chosen)
        count = tl.load(Counts + slot)
        if count > 0:
            requested_lane = tl.arange(0, IDS)
            ids = tl.load(TokenIds + slot * IDS + requested_lane, requested_lane < count, other=-1)
            requested_owned = ((requested_lane < count) & (ids >= offset)
                               & (ids < offset + LOCAL) & (ids < V))
            values = tl.load(Logits + logit_row * LOCAL + ids - offset, requested_owned, other=0.).to(tl.float32)
            tl.store(Summary + index * WORDS + REQUESTED + requested_lane, values, requested_lane < count)
        else:
            k = tl.arange(0, BLOCK)
            keys = _merge_chunk_keys(Keys, index, CHUNKS, CANDIDATES, BLOCK)
            packed = Summary.to(tl.pointer_type(tl.uint64)) + index * (WORDS // 2)
            tl.store(packed + k, keys, k < CANDIDATES)


@triton.jit
def _finish_single(
    Logits, Records, Frame, Requested, Slots, Epochs, Live, Counts, TokenIds, Keys, Lse, Output, SampleIndices,
    LOCAL: tl.constexpr, V: tl.constexpr, Offset,
    WIDTH: tl.constexpr, CHUNKS: tl.constexpr, SLOTS: tl.constexpr, FIELDS: tl.constexpr,
    BLOCK: tl.constexpr, CANDIDATES: tl.constexpr, TOP: tl.constexpr, IDS: tl.constexpr,
    OUTPUT_TOKENS: tl.constexpr, OUTPUT_FIELDS: tl.constexpr, PAIR_FIELDS: tl.constexpr,
    HAS_INDICES: tl.constexpr = False,
):
    row = tl.program_id(0)
    if not _row_requested(Requested, Slots, Live, row, SLOTS):
        return
    col = tl.program_id(1)
    offset = tl.load(Offset)
    slot, token, valid = _position(Records, Frame, Requested, Slots, Epochs, Live, row, col, SLOTS, FIELDS)
    if valid:
        index = row * WIDTH + col
        logit_row = tl.load(SampleIndices + index).to(tl.int64) if HAS_INDICES else index.to(tl.int64)
        lse = tl.load(Lse + index)
        owned = (token >= offset) & (token < offset + LOCAL) & (token < V)
        chosen = tl.load(Logits + logit_row * LOCAL + token - offset, owned, other=0.0).to(tl.float32)
        out = Output + ((tl.load(Frame) * SLOTS + slot) * OUTPUT_TOKENS + col) * OUTPUT_FIELDS
        tl.store(out, token.to(tl.int32))
        tl.store(out + 1, (chosen - lse).to(tl.int32, bitcast=True))
        count = tl.load(Counts + slot)
        if count > 0:
            requested_lane = tl.arange(0, IDS)
            queried_ids = tl.load(TokenIds + slot * IDS + requested_lane, requested_lane < count, other=-1)
            queried_valid = (
                (requested_lane < count)
                & (queried_ids >= offset)
                & (queried_ids < offset + LOCAL)
                & (queried_ids < V)
            )
            queried_values = tl.load(
                Logits + logit_row * LOCAL + queried_ids - offset,
                queried_valid,
                other=float("nan"),
            ).to(tl.float32)
            tl.store(out + (1 + requested_lane) * PAIR_FIELDS, queried_ids, requested_lane < count)
            tl.store(
                out + (1 + requested_lane) * PAIR_FIELDS + 1,
                (queried_values - lse).to(tl.int32, bitcast=True),
                requested_lane < count,
            )
        else:
            k = tl.arange(0, BLOCK)
            keys = _merge_chunk_keys(Keys, index, CHUNKS, CANDIDATES, BLOCK)
            ids, values = _sort_pair(keys)
            tl.store(out + (1 + k) * PAIR_FIELDS, ids, k < TOP)
            tl.store(out + (1 + k) * PAIR_FIELDS + 1, values.to(tl.int32, bitcast=True), k < TOP)


@triton.jit
def _finish(Records, Frame, Requested, Slots, Epochs, Live, Counts, TokenIds, Gathered, Lse, Output, Gate,
            LOCAL: tl.constexpr, V: tl.constexpr, WIDTH: tl.constexpr, SLOTS: tl.constexpr,
            FIELDS: tl.constexpr, WORLD: tl.constexpr, WORDS: tl.constexpr,
            CANDIDATES: tl.constexpr, BLOCK: tl.constexpr, TOP: tl.constexpr, IDS: tl.constexpr,
            CHOSEN: tl.constexpr, REQUESTED: tl.constexpr, OUTPUT_TOKENS: tl.constexpr,
            OUTPUT_FIELDS: tl.constexpr, PAIR_FIELDS: tl.constexpr):
    if tl.load(Gate) == 0:
        return
    row, col = tl.program_id(0), tl.program_id(1)
    slot, token, valid = _position(Records, Frame, Requested, Slots, Epochs, Live, row, col, SLOTS, FIELDS)
    if valid:
        index = row * WIDTH + col
        lse = tl.load(Lse + index)
        owner = token // LOCAL
        chosen = tl.load(Gathered + (index * WORLD + owner) * WORDS + CHOSEN)
        out = Output + ((tl.load(Frame) * SLOTS + slot) * OUTPUT_TOKENS + col) * OUTPUT_FIELDS
        tl.store(out, token.to(tl.int32))
        tl.store(out + 1, (chosen - lse).to(tl.int32, bitcast=True))
        count = tl.load(Counts + slot)
        if count > 0:
            requested_lane = tl.arange(0, IDS)
            queried_ids = tl.load(TokenIds + slot * IDS + requested_lane, requested_lane < count, other=-1)
            owners = queried_ids // LOCAL
            queried_values = tl.load(Gathered + (index * WORLD + owners) * WORDS + REQUESTED + requested_lane,
                (requested_lane < count) & (queried_ids >= 0) & (queried_ids < V), other=float("nan"))
            tl.store(out + (1 + requested_lane) * PAIR_FIELDS, queried_ids, requested_lane < count)
            tl.store(out + (1 + requested_lane) * PAIR_FIELDS + 1,
                     (queried_values - lse).to(tl.int32, bitcast=True), requested_lane < count)
        else:
            k = tl.arange(0, BLOCK)
            rank, local = k // CANDIDATES, k % CANDIDATES
            packed = Gathered.to(tl.pointer_type(tl.uint64))
            keys = tl.load(packed + (index * WORLD + rank) * (WORDS // 2) + local,
                           rank < WORLD, other=0)
            keys = tl.sort(keys, descending=True)
            ids, values = _sort_pair(keys)
            tl.store(out + (1 + k) * PAIR_FIELDS, ids, k < TOP)
            tl.store(out + (1 + k) * PAIR_FIELDS + 1, values.to(tl.int32, bitcast=True), k < TOP)


def _validate_raw_lse(raw_lse, batch, width, device):
    if (not isinstance(raw_lse, torch.Tensor) or raw_lse.shape != (batch, width)
            or raw_lse.dtype != torch.float32 or raw_lse.device != device or not raw_lse.is_contiguous()):
        raise ValueError("raw log normalizers require contiguous FP32 [batch, width] on the logits device")


class PreparedVocabularyParallelLogprobs:
    """Exchange raw normalizers and requested scores while retaining vocabulary shards."""

    def __init__(self, logits, completion, slots, epochs, live, frame, *, vocabulary,
                 offset, runtime, session, coordinator, name, raw_lse=None,
                 sample_indices=None, batch=None, width=None):
        self.external_normalization = raw_lse is not None
        self.has_indices = sample_indices is not None
        self.inert = completion.logprobs is None
        self.operations = ()
        if self.inert:
            self._preparation = ()
            return
        validate_completion_buffers(completion.buffers(), completion.records.shape[1])
        if self.has_indices:
            if (logits.ndim != 2 or not logits.is_contiguous()
                    or logits.dtype not in (torch.bfloat16, torch.float32)):
                raise ValueError("indexed vocabulary-sharded raw logits require contiguous 2D BF16 or FP32 rows")
            if type(batch) is not int or type(width) is not int or batch <= 0 or width <= 0:
                raise ValueError("indexed vocabulary logprobs require positive batch and width dimensions")
            if (sample_indices.shape != (batch * width,) or sample_indices.dtype != torch.int64
                    or sample_indices.device != logits.device or not sample_indices.is_contiguous()):
                raise ValueError("indexed vocabulary logprobs require contiguous int64 sample_indices of shape (batch * width,)")
            local = logits.shape[1]
        else:
            if logits.ndim == 2:
                logits = logits[:, None, :]
            if logits.ndim != 3 or not logits.is_contiguous() or logits.dtype not in (torch.bfloat16, torch.float32):
                raise ValueError("vocabulary-sharded raw logits require contiguous BF16 or FP32 rows")
            batch, width, local = logits.shape
        self.batch, self.width = batch, width
        world = 1 if runtime is None else runtime.world_size
        if (min(batch, width, local, vocabulary) <= 0 or width > completion.token_capacity
                or offset < 0 or offset % local
                or offset >= world * local or vocabulary > world * local
                or (world - 1) * local >= vocabulary):
            raise ValueError("raw logprob shards require equal partitions with padding on the final rank")
        stat_tiles = triton.cdiv(local, _STAT_TILE)
        candidate_tiles = triton.cdiv(local, _CANDIDATE_STEP)
        # Bound per-row chunk launches so unrequested rounds exit in one to two SM waves
        # while active logprob reductions keep full device occupancy.
        chunks = min(stat_tiles, _MAX_CHUNKS, max(1, _TARGET_CTAS // (batch * width)))
        merge_block = min(triton.next_power_of_2(chunks * _CANDIDATES), _MERGE_BLOCK)
        self.single = world == 1
        self.offset = persistent_copy(torch.tensor([offset], dtype=torch.int32, device=logits.device))
        if self.external_normalization:
            _validate_raw_lse(raw_lse, batch, width, logits.device)
            self.stats = None
            self.lse = raw_lse
        else:
            self.stats = torch.zeros((batch, width, chunks, 2), dtype=torch.float32, device=logits.device)
            self.lse = torch.zeros((batch, width), dtype=torch.float32, device=logits.device)
        self.keys = torch.zeros((batch, width, chunks, _CANDIDATES), dtype=torch.uint64, device=logits.device)
        if self.single:
            self.summary = self.gathered = self.gate = None
            self.summary_bits = self.gathered_bits = self.exchange = None
        else:
            self.summary = torch.zeros((batch * width, _SUMMARY), dtype=torch.float32, device=logits.device)
            self.gathered = torch.zeros((batch * width, world * _SUMMARY), dtype=torch.float32, device=logits.device)
            self.gate = torch.ones((1,), dtype=torch.int32, device=logits.device)
            self.summary_bits = self.summary.view(torch.bfloat16)
            self.gathered_bits = self.gathered.view(torch.bfloat16)
            self.exchange = PreparedAllGather(self.summary_bits, self.gathered_bits,
                runtime=runtime, session=session, coordinator=coordinator, name=name + ".exchange",
                has_gate=True)
        self.logits = logits
        self.sample_indices = sample_indices
        self.row_inputs = dict(slots=slots, generations=epochs, live_rows=live)
        common = (logits, completion.records, frame, completion.requested, slots, epochs, live)
        slots_cap, record_fields = completion.records.shape[1], completion.records.shape[2]
        rows = (batch, width, 1)
        chunk_grid = (batch, width, chunks)
        chunk_block = triton.next_power_of_2(chunks)
        has_gate = not self.single
        stats_op = (
            _statistics,
            (*common, self.stats, self.gate, self.sample_indices, local, vocabulary,
             self.offset, width, stat_tiles, chunks, slots_cap, record_fields, _STAT_TILE,
             self.has_indices, has_gate),
            chunk_grid, 8,
        )
        norm_op = (
            _local_normalization,
            (*common[1:], self.stats, self.lse if self.single else self.summary, self.gate,
             width, chunks, slots_cap, record_fields, chunk_block, _SUMMARY, self.single, has_gate),
            rows, 1,
        )
        cand_op = (
            _candidates,
            (*common, completion.token_id_counts, self.lse, self.keys, self.gate,
             self.sample_indices, local, vocabulary, self.offset, width, candidate_tiles,
             chunks, slots_cap, record_fields, _CANDIDATE_TILE, _CANDIDATES,
             self.has_indices, has_gate),
            chunk_grid, 2,
        )
        if self.single:
            finish_op = (
                _finish_single,
                (*common, completion.token_id_counts, completion.token_ids, self.keys, self.lse,
                 completion.logprobs, self.sample_indices, local, vocabulary, self.offset, width,
                 chunks, slots_cap, record_fields, merge_block, _CANDIDATES, MAX_TOP_LOGPROBS,
                 MAX_LOGPROB_TOKEN_IDS, completion.token_capacity, LOGPROB_FIELDS,
                 LOGPROB_PAIR_FIELDS, self.has_indices),
                rows, 4,
            )
            norm_ops = () if self.external_normalization else (stats_op, norm_op)
            self._preparation = (*norm_ops, cand_op, finish_op)
        else:
            check_op = (
                _check_requested,
                (completion.requested, slots, live, self.gate, batch,
                 slots_cap, max(16, triton.next_power_of_2(batch))),
                (1, 1, 1), 1,
            )
            global_op = (
                _global_normalization,
                (*common[1:], self.gathered, self.lse, self.gate, width,
                 slots_cap, record_fields, world, triton.next_power_of_2(world), _SUMMARY),
                rows, 1,
            )
            pack_op = (
                _pack,
                (*common, completion.token_id_counts, completion.token_ids, self.keys,
                 self.summary, self.gate, self.sample_indices, local, vocabulary, self.offset,
                 width, chunks, slots_cap, record_fields, merge_block, _CANDIDATES,
                 MAX_LOGPROB_TOKEN_IDS, _SUMMARY, _CHOSEN, _REQUESTED, self.has_indices),
                rows, 4,
            )
            finish_op = (
                _finish,
                (*common[1:], completion.token_id_counts, completion.token_ids, self.gathered,
                 self.lse, completion.logprobs, self.gate, local, vocabulary, width, slots_cap,
                 record_fields, world, _SUMMARY, _CANDIDATES,
                 triton.next_power_of_2(world * _CANDIDATES), MAX_TOP_LOGPROBS,
                 MAX_LOGPROB_TOKEN_IDS, _CHOSEN, _REQUESTED, completion.token_capacity,
                 LOGPROB_FIELDS, LOGPROB_PAIR_FIELDS),
                rows, 4,
            )
            norm_ops = () if self.external_normalization else (stats_op, norm_op, global_op)
            self._preparation = (check_op, *norm_ops, cand_op, pack_op, finish_op)
        self.operations = ()

    @property
    def _exchange_before(self):
        if self.single:
            return ()
        return (3,) if self.external_normalization else (3, 6)

    def prepare(self):
        if self.inert:
            return
        if not self.operations:
            self.operations = tuple(prepare_triton(kernel, args, grid, num_warps=warps)
                                    for kernel, args, grid, warps in self._preparation)
            self._preparation = ()

    def functional(self, *, session, dynamic_inputs=False):
        if self.inert:
            return self
        if not self.operations:
            raise RuntimeError("vocabulary logprobs require preparation before functional conversion")
        values = {
            name: value
            for name in ("logits", "sample_indices", "stats", "lse", "keys", "summary", "gathered", "gate")
            if (value := getattr(self, name)) is not None
        }
        self.local_layout = {name: (tuple(value.shape), value.dtype) for name, value in values.items()}
        names = {id(value): name for name, value in {**values, **self.row_inputs}.items()}
        for operation in self.operations:
            operation.local_slots = tuple((index, names[id(value)]) for index, value in enumerate(operation.args)
                                          if id(value) in names)
            operation.args = tuple(None if id(value) in names else value for value in operation.args)
        if self.exchange is not None:
            self.exchange.functional(session=session)
        if dynamic_inputs:
            self.row_inputs = dict.fromkeys(self.row_inputs)
        for name in (*values, "summary_bits", "gathered_bits"):
            setattr(self, name, None)
        return self

    def run(self, logits, *, slots=None, generations=None, live_rows=None, raw_lse=None, sample_indices=None):
        if self.inert:
            return
        if (sample_indices is not None) != self.has_indices:
            raise ValueError("vocabulary logprobs sample_indices must match the prepared contract")
        if self.has_indices:
            if (logits.ndim != 2 or not logits.is_contiguous()
                    or logits.dtype not in (torch.bfloat16, torch.float32)):
                raise ValueError("indexed vocabulary-sharded raw logits require contiguous 2D BF16 or FP32 rows")
            if (sample_indices.shape != (self.batch * self.width,) or sample_indices.dtype != torch.int64
                    or sample_indices.device != logits.device or not sample_indices.is_contiguous()):
                raise ValueError("indexed vocabulary logprobs require contiguous int64 sample_indices of shape (batch * width,)")
        elif logits.ndim == 2:
            logits = logits[:, None, :]
        supplied = {"logits": logits}
        if self.has_indices:
            supplied["sample_indices"] = sample_indices
        if self.external_normalization:
            _validate_raw_lse(raw_lse, self.batch, self.width, logits.device)
            supplied["lse"] = raw_lse
        elif raw_lse is not None:
            raise ValueError("raw log normalizers require preparation with an example normalizer")
        local = {name: torch.empty(shape, dtype=dtype, device=logits.device)
                 for name, (shape, dtype) in self.local_layout.items() if name not in supplied}
        local.update(supplied)
        for name, value in (("slots", slots), ("generations", generations), ("live_rows", live_rows)):
            local[name] = self.row_inputs[name] if value is None else value
            if local[name] is None:
                raise ValueError("vocabulary logprobs require runtime row operands")
        for index, operation in enumerate(self.operations):
            if index in self._exchange_before:
                local["gathered"] = self.exchange(local["summary"].view(torch.bfloat16), gate=local["gate"]).view(torch.float32)
            args = list(operation.args)
            for slot, name in operation.local_slots:
                args[slot] = local[name]
            launch_triton(operation.kernel, operation.compiled, tuple(args), operation.grid, **operation.options)

    def __call__(self):
        if self.inert:
            return
        if not self.operations:
            raise RuntimeError("vocabulary-parallel logprob preparation must finish before capture")
        for index, operation in enumerate(self.operations):
            if index in self._exchange_before:
                self.exchange(self.summary_bits, gate=self.gate)
            operation()
