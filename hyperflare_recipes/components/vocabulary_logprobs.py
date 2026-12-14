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


class PreparedVocabularyParallelLogprobs:
    """Exchange raw normalizers and requested scores while retaining vocabulary shards."""

    def __init__(self, logits, completion, slots, epochs, live, frame, *, vocabulary,
                 offset, runtime, session, coordinator, name, sample_indices=None, batch=None, width=None):
        validate_completion_buffers(completion.buffers(), completion.records.shape[1])
        self.has_indices = sample_indices is not None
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
            self._preparation = (stats_op, norm_op, cand_op, finish_op)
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
            self._preparation = (check_op, stats_op, norm_op, global_op, cand_op, pack_op, finish_op)
        self.operations = ()

    def prepare(self):
        if not self.operations:
            self.operations = tuple(prepare_triton(kernel, args, grid, num_warps=warps)
                                    for kernel, args, grid, warps in self._preparation)
            self._preparation = ()

    def functional(self, *, session, dynamic_inputs=False):
        if not self.operations:
            raise RuntimeError("vocabulary logprobs require preparation before functional conversion")
        tracked = ("logits", "stats", "lse", "keys")
        if not self.single:
            tracked += ("summary", "gathered", "gate")
        values = {name: getattr(self, name) for name in tracked}
        if self.has_indices:
            values["sample_indices"] = self.sample_indices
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

    def run(self, logits, *, slots=None, generations=None, live_rows=None, sample_indices=None):
        if (sample_indices is not None) != self.has_indices:
            raise ValueError("vocabulary logprobs sample_indices must match the prepared contract")
        if not self.has_indices and logits.ndim == 2:
            logits = logits[:, None, :]
        local = {name: torch.empty(shape, dtype=dtype, device=logits.device)
                 for name, (shape, dtype) in self.local_layout.items() if name not in ("logits", "sample_indices")}
        local["logits"] = logits
        if self.has_indices:
            local["sample_indices"] = sample_indices
        for name, value in (("slots", slots), ("generations", generations), ("live_rows", live_rows)):
            local[name] = self.row_inputs[name] if value is None else value
            if local[name] is None:
                raise ValueError("vocabulary logprobs require runtime row operands")
        for index, operation in enumerate(self.operations):
            if not self.single and index in (3, 6):
                local["gathered"] = self.exchange(local["summary"].view(torch.bfloat16), gate=local["gate"]).view(torch.float32)
            args = list(operation.args)
            for slot, name in operation.local_slots:
                args[slot] = local[name]
            launch_triton(operation.kernel, operation.compiled, tuple(args), operation.grid, **operation.options)

    def __call__(self):
        if not self.operations:
            raise RuntimeError("vocabulary-parallel logprob preparation must finish before capture")
        if self.single:
            for operation in self.operations:
                operation()
            return
        check, stats, local, global_lse, candidates, pack, finish = self.operations
        check()
        stats()
        local()
        self.exchange(self.summary_bits, gate=self.gate)
        global_lse()
        candidates()
        pack()
        self.exchange(self.summary_bits, gate=self.gate)
        finish()


@triton.jit
def _check_requested_slice(
    Requested, Slots, Live, Gate, row_offset,
    CHUNK_BATCH: tl.constexpr, SLOTS: tl.constexpr, PAD: tl.constexpr,
):
    live = tl.load(Live)
    rows = tl.arange(0, PAD)
    global_row = rows + row_offset
    in_bounds = (rows < CHUNK_BATCH) & (global_row < live)
    slot = tl.load(Slots + global_row, in_bounds, other=-1)
    valid = in_bounds & (slot >= 0) & (slot < SLOTS)
    req = tl.load(Requested + slot, valid, other=0) != 0
    any_req = tl.sum(req.to(tl.int32), 0) > 0
    tl.store(Gate, any_req.to(tl.int32))


@triton.jit
def _stage_statistics(
    Logits, Requested, Slots, Live, Stats, Gate, SampleIndices, row_offset,
    V: tl.constexpr, WIDTH: tl.constexpr, TILES: tl.constexpr, CHUNKS: tl.constexpr,
    SLOTS: tl.constexpr, BLOCK: tl.constexpr, COMPACT_ROWS: tl.constexpr,
    HAS_INDICES: tl.constexpr,
):
    if tl.load(Gate) == 0:
        return
    local_row = tl.program_id(0)
    global_row = local_row + row_offset
    if not _row_requested(Requested, Slots, Live, global_row, SLOTS):
        return
    col = tl.program_id(1)
    chunk = tl.program_id(2)
    local_index = local_row * WIDTH + col
    global_index = global_row * WIDTH + col
    if HAS_INDICES:
        raw_lr = tl.load(SampleIndices + global_index).to(tl.int64)
        lr_ok = (raw_lr >= 0) & (raw_lr < COMPACT_ROWS)
        logit_row = tl.where(lr_ok, raw_lr, 0)
    else:
        lr_ok = True
        logit_row = local_index.to(tl.int64)
    chunk_max = tl.full((), -float("inf"), dtype=tl.float32)
    chunk_mass = tl.full((), 0.0, dtype=tl.float32)
    if lr_ok:
        k = tl.arange(0, BLOCK)
        for tile in range(chunk, TILES, CHUNKS):
            ids = tile * BLOCK + k
            x = tl.load(
                Logits + logit_row * V + ids,
                ids < V,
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
    out_index = local_index * CHUNKS + chunk
    tl.store(Stats + out_index * 2, chunk_max)
    tl.store(Stats + out_index * 2 + 1, chunk_mass)


@triton.jit
def _stage_normalization(
    Requested, Slots, Live, Stats, Lse, Gate, row_offset,
    WIDTH: tl.constexpr, CHUNKS: tl.constexpr, SLOTS: tl.constexpr, BLOCK: tl.constexpr,
):
    if tl.load(Gate) == 0:
        return
    local_row = tl.program_id(0)
    global_row = local_row + row_offset
    if not _row_requested(Requested, Slots, Live, global_row, SLOTS):
        return
    col = tl.program_id(1)
    local_index = local_row * WIDTH + col
    chunks = tl.arange(0, BLOCK)
    base = (local_index * CHUNKS + chunks) * 2
    maxima = tl.load(Stats + base, chunks < CHUNKS, other=-float("inf"))
    masses = tl.load(Stats + base + 1, chunks < CHUNKS, other=0.0)
    maximum = tl.max(maxima, 0)
    safe = tl.where(maximum == -float("inf"), 0.0, maximum)
    mass = tl.sum(masses * tl.exp(maxima - safe), 0)
    tl.store(Lse + local_index, maximum + tl.log(mass))


@triton.jit
def _stage_candidates(
    Logits, Requested, Slots, Live, Counts, Lse, Keys, Gate, SampleIndices, row_offset,
    V: tl.constexpr, WIDTH: tl.constexpr, TILES: tl.constexpr, CHUNKS: tl.constexpr,
    SLOTS: tl.constexpr, BLOCK: tl.constexpr, CANDIDATES: tl.constexpr,
    COMPACT_ROWS: tl.constexpr, HAS_INDICES: tl.constexpr,
):
    if tl.load(Gate) == 0:
        return
    local_row = tl.program_id(0)
    global_row = local_row + row_offset
    live = tl.load(Live)
    in_bounds = global_row < live
    slot = tl.load(Slots + global_row, in_bounds, other=-1)
    valid = in_bounds & (slot >= 0) & (slot < SLOTS)
    if tl.load(Requested + slot, valid, other=0) == 0:
        return
    if tl.load(Counts + slot, valid, other=0) != 0:
        return
    col = tl.program_id(1)
    chunk = tl.program_id(2)
    local_index = local_row * WIDTH + col
    global_index = global_row * WIDTH + col
    if HAS_INDICES:
        raw_lr = tl.load(SampleIndices + global_index).to(tl.int64)
        lr_ok = (raw_lr >= 0) & (raw_lr < COMPACT_ROWS)
        logit_row = tl.where(lr_ok, raw_lr, 0)
    else:
        lr_ok = True
        logit_row = local_index.to(tl.int64)
    lse = tl.load(Lse + local_index)
    k = tl.arange(0, BLOCK)
    best = tl.zeros((BLOCK,), dtype=tl.uint64)
    if lr_ok:
        if TILES == 1:
            inside = k < V
            x = tl.load(Logits + logit_row * V + k, inside, other=-float("inf")).to(tl.float32)
            x -= lse
            best = tl.sort(tl.where(inside, _sort_key(x, k), 0), descending=True)
        else:
            step: tl.constexpr = BLOCK - CANDIDATES
            min_top = tl.full((), 0, dtype=tl.uint64)
            for tile in range(chunk, TILES, CHUNKS):
                ids = tile * step + (k - CANDIDATES)
                inside = (k >= CANDIDATES) & (ids < V)
                x = tl.load(Logits + logit_row * V + ids, inside, other=-float("inf")).to(tl.float32)
                x -= lse
                incoming = tl.where(inside, _sort_key(x, ids), 0)
                if tl.max(incoming, 0) > min_top:
                    best = tl.where(k < CANDIDATES, best, incoming)
                    best = tl.sort(best, descending=True)
                    min_top = tl.sum(tl.where(k == CANDIDATES - 1, best, 0), 0)
    out_index = local_index * CHUNKS + chunk
    tl.store(Keys + out_index * CANDIDATES + k, best, k < CANDIDATES)


@triton.jit
def _stage_pack(
    Logits, Requested, Slots, Live, Counts, TokenIds, Keys, Lse,
    Staged, LseOut, DraftsOrChosen, DraftLogitsOut, Gate, SampleIndices, row_offset,
    V: tl.constexpr, WIDTH: tl.constexpr, CHUNKS: tl.constexpr, SLOTS: tl.constexpr,
    BLOCK: tl.constexpr, CANDIDATES: tl.constexpr, TOP: tl.constexpr, IDS: tl.constexpr,
    OUTPUT_FIELDS: tl.constexpr, PAIR_FIELDS: tl.constexpr, COMPACT_ROWS: tl.constexpr,
    HAS_INDICES: tl.constexpr, HAS_CHOSEN: tl.constexpr, HAS_DRAFTS: tl.constexpr,
):
    if tl.load(Gate) == 0:
        return
    local_row = tl.program_id(0)
    global_row = local_row + row_offset
    live = tl.load(Live)
    in_bounds = global_row < live
    slot = tl.load(Slots + global_row, in_bounds, other=-1)
    valid = in_bounds & (slot >= 0) & (slot < SLOTS)
    if tl.load(Requested + slot, valid, other=0) == 0:
        return
    col = tl.program_id(1)
    local_index = local_row * WIDTH + col
    global_index = global_row * WIDTH + col
    if HAS_INDICES:
        raw_lr = tl.load(SampleIndices + global_index).to(tl.int64)
        lr_ok = (raw_lr >= 0) & (raw_lr < COMPACT_ROWS)
        logit_row = tl.where(lr_ok, raw_lr, 0)
    else:
        lr_ok = True
        logit_row = local_index.to(tl.int64)
    lse = tl.load(Lse + local_index)
    out = Staged + global_index.to(tl.int64) * OUTPUT_FIELDS
    if HAS_CHOSEN:
        tok = tl.load(DraftsOrChosen + local_index).to(tl.int64)
        tok_ok = lr_ok & (tok >= 0) & (tok < V)
        chosen = tl.load(Logits + logit_row * V + tok, tok_ok, other=0.0).to(tl.float32)
        tl.store(out, tok.to(tl.int32))
        tl.store(out + 1, (chosen - lse).to(tl.int32, bitcast=True))
    if HAS_DRAFTS:
        tl.store(LseOut + global_index, lse)
        if col < WIDTH - 1:
            d_tok = tl.load(DraftsOrChosen + global_row * (WIDTH - 1) + col).to(tl.int64)
            d_ok = lr_ok & (d_tok >= 0) & (d_tok < V)
            d_val = tl.load(Logits + logit_row * V + d_tok, d_ok, other=0.0).to(tl.float32)
            tl.store(DraftLogitsOut + global_row * (WIDTH - 1) + col, d_val)
    count = tl.load(Counts + slot)
    if count > 0:
        selected = tl.arange(0, IDS)
        queried_ids = tl.load(TokenIds + slot * IDS + selected, selected < count, other=-1)
        queried_valid = lr_ok & (selected < count) & (queried_ids >= 0) & (queried_ids < V)
        queried_values = tl.load(
            Logits + logit_row * V + queried_ids, queried_valid, other=float("nan"),
        ).to(tl.float32)
        tl.store(out + (1 + selected) * PAIR_FIELDS, queried_ids, selected < count)
        tl.store(
            out + (1 + selected) * PAIR_FIELDS + 1,
            (queried_values - lse).to(tl.int32, bitcast=True),
            selected < count,
        )
    else:
        k = tl.arange(0, BLOCK)
        keys = _merge_chunk_keys(Keys, local_index, CHUNKS, CANDIDATES, BLOCK)
        ids, values = _sort_pair(keys)
        tl.store(out + (1 + k) * PAIR_FIELDS, ids, k < TOP)
        tl.store(out + (1 + k) * PAIR_FIELDS + 1, values.to(tl.int32, bitcast=True), k < TOP)


@triton.jit
def _finalize_staged_logprobs(
    Records, Frame, Requested, Slots, Epochs, Live, Counts,
    Staged, Output, Gate,
    LseOut, Drafts, DraftLogitsOut, Hidden, HeadWeight, SampleIndices,
    WIDTH: tl.constexpr, SLOTS: tl.constexpr, FIELDS: tl.constexpr,
    TOP: tl.constexpr, IDS: tl.constexpr,
    OUTPUT_TOKENS: tl.constexpr, OUTPUT_FIELDS: tl.constexpr, PAIR_FIELDS: tl.constexpr,
    HIDDEN_DIM: tl.constexpr, COMPACT_ROWS: tl.constexpr,
    HAS_PRECOMPUTED_CHOSEN: tl.constexpr,
):
    if tl.load(Gate) == 0:
        return
    row = tl.program_id(0)
    col = tl.program_id(1)
    slot, token, valid = _position(Records, Frame, Requested, Slots, Epochs, Live, row, col, SLOTS, FIELDS)
    if not valid:
        return
    global_index = row * WIDTH + col
    src = Staged + global_index.to(tl.int64) * OUTPUT_FIELDS
    dst = Output + ((tl.load(Frame) * SLOTS + slot) * OUTPUT_TOKENS + col) * OUTPUT_FIELDS
    count = tl.load(Counts + slot)
    if HAS_PRECOMPUTED_CHOSEN:
        tl.store(dst, token.to(tl.int32))
        tl.store(dst + 1, tl.load(src + 1))
    else:
        lse = tl.load(LseOut + global_index)
        chosen_lp = float("nan")
        found = False
        if col < WIDTH - 1:
            d_tok = tl.load(Drafts + row * (WIDTH - 1) + col)
            if d_tok == token:
                chosen_lp = tl.load(DraftLogitsOut + row * (WIDTH - 1) + col) - lse
                found = True
        if not found:
            n_cached = tl.where(count > 0, tl.minimum(count, IDS), TOP)
            lane = tl.arange(0, IDS)
            in_c = lane < n_cached
            c_ids = tl.load(src + (1 + lane) * PAIR_FIELDS, in_c, other=-1)
            c_vals = tl.load(src + (1 + lane) * PAIR_FIELDS + 1, in_c, other=0).to(tl.float32, bitcast=True)
            hit = in_c & (c_ids == token.to(tl.int32))
            if tl.max(hit.to(tl.int32), 0) != 0:
                first_lane = tl.min(tl.where(hit, lane, IDS), 0)
                chosen_lp = tl.sum(tl.where(lane == first_lane, c_vals, 0.0), 0)
                found = True
        if not found:
            raw_lr = tl.load(SampleIndices + global_index).to(tl.int64)
            if (raw_lr >= 0) & (raw_lr < COMPACT_ROWS):
                acc = tl.full((), 0.0, dtype=tl.float32)
                k_tile = tl.arange(0, 256)
                for k0 in range(0, HIDDEN_DIM, 256):
                    offs = k0 + k_tile
                    m = offs < HIDDEN_DIM
                    h_val = tl.load(Hidden + raw_lr * HIDDEN_DIM + offs, m, other=0.0).to(tl.float32)
                    w_val = tl.load(HeadWeight + token.to(tl.int64) * HIDDEN_DIM + offs, m, other=0.0).to(tl.float32)
                    acc += tl.sum(h_val * w_val, 0)
                chosen_lp = acc - lse
        tl.store(dst, token.to(tl.int32))
        tl.store(dst + 1, chosen_lp.to(tl.int32, bitcast=True))
    n_pairs = tl.where(count > 0, tl.minimum(count, IDS), TOP)
    lane = tl.arange(0, IDS)
    in_p = lane < n_pairs
    pair_ids = tl.load(src + (1 + lane) * PAIR_FIELDS, in_p, other=0)
    pair_vals = tl.load(src + (1 + lane) * PAIR_FIELDS + 1, in_p, other=0)
    tl.store(dst + (1 + lane) * PAIR_FIELDS, pair_ids, in_p)
    tl.store(dst + (1 + lane) * PAIR_FIELDS + 1, pair_vals, in_p)


class PreparedStagedLogprobs:
    """Single-rank pre-commit staged logprobs supporting chunked dense and in-place compact verify."""

    def __init__(
        self,
        completion,
        slots,
        epochs,
        live,
        frame,
        *,
        batch: int,
        width: int,
        vocabulary: int,
        chunk_batch: int | None = None,
        compact_rows: int | None = None,
        hidden_dim: int = 0,
    ):
        validate_completion_buffers(completion.buffers(), completion.records.shape[1])
        if not 1 <= width <= completion.token_capacity:
            raise ValueError("staged logprob width exceeds completion token capacity")
        cb = batch if chunk_batch is None else int(chunk_batch)
        if cb < 1 or cb > batch or batch % cb != 0:
            raise ValueError("staged logprobs chunk_batch must divide batch")
        self.completion = completion
        self.frame = frame
        self.batch = int(batch)
        self.chunk_batch = cb
        self.width = int(width)
        self.vocabulary = int(vocabulary)
        self.compact_rows = None if compact_rows is None else int(compact_rows)
        self.has_indices = compact_rows is not None
        self.hidden_dim = int(hidden_dim)
        self.row_inputs = {"slots": slots, "generations": epochs, "live_rows": live}
        self.stat_tiles = triton.cdiv(self.vocabulary, _STAT_TILE)
        self.cand_tiles = (
            1 if self.vocabulary <= _CANDIDATE_TILE
            else triton.cdiv(self.vocabulary - _CANDIDATES, _CANDIDATE_STEP)
        )
        self.chunks = min(_MAX_CHUNKS, max(1, triton.cdiv(_TARGET_CTAS, cb * self.width)))
        self.stat_chunks = min(self.chunks, self.stat_tiles)
        self.cand_chunks = min(self.chunks, self.cand_tiles)
        self.merge_block = min(triton.next_power_of_2(self.cand_chunks * _CANDIDATES), _MERGE_BLOCK)
        self.norm_block = triton.next_power_of_2(self.stat_chunks)
        self.check_pad_chunk = max(16, triton.next_power_of_2(cb))
        self.check_pad_full = max(16, triton.next_power_of_2(self.batch))
        self.slots_cap = int(completion.records.shape[1])
        self.record_fields = int(completion.records.shape[2])
        self.output_tokens = int(completion.token_capacity)

    def functional(self, *, session=None, dynamic_inputs=False):
        if dynamic_inputs:
            self.row_inputs = dict.fromkeys(self.row_inputs)
        return self

    def allocate_staging(self, device):
        staged = torch.empty((self.batch, self.width, LOGPROB_FIELDS), dtype=torch.int32, device=device)
        if self.has_indices:
            lse_out = torch.empty((self.batch, self.width), dtype=torch.float32, device=device)
            draft_logits = torch.empty((self.batch, max(1, self.width - 1)), dtype=torch.float32, device=device)
            return staged, lse_out, draft_logits
        return staged

    def allocate_chunk_scratch(self, device):
        return (
            torch.empty((self.chunk_batch, self.width, self.stat_chunks, 2), dtype=torch.float32, device=device),
            torch.empty((self.chunk_batch, self.width), dtype=torch.float32, device=device),
            torch.empty((self.chunk_batch, self.width, self.cand_chunks, _CANDIDATES), dtype=torch.uint64, device=device),
            torch.empty((1,), dtype=torch.int32, device=device),
        )

    def _resolve_rows(self, slots, generations, live_rows):
        s = self.row_inputs["slots"] if slots is None else slots
        g = self.row_inputs["generations"] if generations is None else generations
        lv = self.row_inputs["live_rows"] if live_rows is None else live_rows
        return s, g, lv

    def stage_chunk(
        self,
        chunk_logits,
        chosen_tokens_chunk,
        row_offset: int,
        staged,
        scratch,
        *,
        slots=None,
        live_rows=None,
    ):
        slots, _, live_rows = self._resolve_rows(slots, None, live_rows)
        stats, lse, keys, gate = scratch
        comp = self.completion
        torch.library.wrap_triton(_check_requested_slice)[(1,)](
            comp.requested, slots, live_rows, gate, row_offset,
            CHUNK_BATCH=self.chunk_batch, SLOTS=self.slots_cap, PAD=self.check_pad_chunk,
        )
        torch.library.wrap_triton(_stage_statistics)[(self.chunk_batch, self.width, self.stat_chunks)](
            chunk_logits, comp.requested, slots, live_rows, stats, gate, slots, row_offset,
            V=self.vocabulary, WIDTH=self.width, TILES=self.stat_tiles, CHUNKS=self.stat_chunks,
            SLOTS=self.slots_cap, BLOCK=_STAT_TILE, COMPACT_ROWS=1, HAS_INDICES=False,
            num_warps=4,
        )
        torch.library.wrap_triton(_stage_normalization)[(self.chunk_batch, self.width)](
            comp.requested, slots, live_rows, stats, lse, gate, row_offset,
            WIDTH=self.width, CHUNKS=self.stat_chunks, SLOTS=self.slots_cap, BLOCK=self.norm_block,
            num_warps=4,
        )
        torch.library.wrap_triton(_stage_candidates)[(self.chunk_batch, self.width, self.cand_chunks)](
            chunk_logits, comp.requested, slots, live_rows, comp.token_id_counts, lse, keys, gate, slots, row_offset,
            V=self.vocabulary, WIDTH=self.width, TILES=self.cand_tiles, CHUNKS=self.cand_chunks,
            SLOTS=self.slots_cap, BLOCK=_CANDIDATE_TILE, CANDIDATES=_CANDIDATES,
            COMPACT_ROWS=1, HAS_INDICES=False, num_warps=4,
        )
        torch.library.wrap_triton(_stage_pack)[(self.chunk_batch, self.width)](
            chunk_logits, comp.requested, slots, live_rows, comp.token_id_counts, comp.token_ids,
            keys, lse, staged, lse, chosen_tokens_chunk, lse, gate, slots, row_offset,
            V=self.vocabulary, WIDTH=self.width, CHUNKS=self.cand_chunks, SLOTS=self.slots_cap,
            BLOCK=self.merge_block, CANDIDATES=_CANDIDATES, TOP=MAX_TOP_LOGPROBS,
            IDS=MAX_LOGPROB_TOKEN_IDS, OUTPUT_FIELDS=LOGPROB_FIELDS, PAIR_FIELDS=LOGPROB_PAIR_FIELDS,
            COMPACT_ROWS=1, HAS_INDICES=False, HAS_CHOSEN=True, HAS_DRAFTS=False,
            num_warps=4,
        )

    def stage_compact(
        self,
        logits,
        drafts,
        sample_indices,
        staged,
        lse_out,
        draft_logits_out,
        scratch,
        *,
        slots=None,
        live_rows=None,
    ):
        slots, _, live_rows = self._resolve_rows(slots, None, live_rows)
        stats, lse, keys, gate = scratch
        comp = self.completion
        torch.library.wrap_triton(_check_requested_slice)[(1,)](
            comp.requested, slots, live_rows, gate, 0,
            CHUNK_BATCH=self.batch, SLOTS=self.slots_cap, PAD=self.check_pad_full,
        )
        torch.library.wrap_triton(_stage_statistics)[(self.batch, self.width, self.stat_chunks)](
            logits, comp.requested, slots, live_rows, stats, gate, sample_indices, 0,
            V=self.vocabulary, WIDTH=self.width, TILES=self.stat_tiles, CHUNKS=self.stat_chunks,
            SLOTS=self.slots_cap, BLOCK=_STAT_TILE, COMPACT_ROWS=self.compact_rows, HAS_INDICES=True,
            num_warps=4,
        )
        torch.library.wrap_triton(_stage_normalization)[(self.batch, self.width)](
            comp.requested, slots, live_rows, stats, lse, gate, 0,
            WIDTH=self.width, CHUNKS=self.stat_chunks, SLOTS=self.slots_cap, BLOCK=self.norm_block,
            num_warps=4,
        )
        torch.library.wrap_triton(_stage_candidates)[(self.batch, self.width, self.cand_chunks)](
            logits, comp.requested, slots, live_rows, comp.token_id_counts, lse, keys, gate, sample_indices, 0,
            V=self.vocabulary, WIDTH=self.width, TILES=self.cand_tiles, CHUNKS=self.cand_chunks,
            SLOTS=self.slots_cap, BLOCK=_CANDIDATE_TILE, CANDIDATES=_CANDIDATES,
            COMPACT_ROWS=self.compact_rows, HAS_INDICES=True, num_warps=4,
        )
        torch.library.wrap_triton(_stage_pack)[(self.batch, self.width)](
            logits, comp.requested, slots, live_rows, comp.token_id_counts, comp.token_ids,
            keys, lse, staged, lse_out, drafts, draft_logits_out, gate, sample_indices, 0,
            V=self.vocabulary, WIDTH=self.width, CHUNKS=self.cand_chunks, SLOTS=self.slots_cap,
            BLOCK=self.merge_block, CANDIDATES=_CANDIDATES, TOP=MAX_TOP_LOGPROBS,
            IDS=MAX_LOGPROB_TOKEN_IDS, OUTPUT_FIELDS=LOGPROB_FIELDS, PAIR_FIELDS=LOGPROB_PAIR_FIELDS,
            COMPACT_ROWS=self.compact_rows, HAS_INDICES=True, HAS_CHOSEN=False, HAS_DRAFTS=True,
            num_warps=4,
        )

    def finalize(
        self,
        staged,
        *,
        gate=None,
        lse_out=None,
        drafts=None,
        draft_logits_out=None,
        hidden=None,
        head_weight=None,
        sample_indices=None,
        slots=None,
        generations=None,
        live_rows=None,
    ):
        slots, generations, live_rows = self._resolve_rows(slots, generations, live_rows)
        comp = self.completion
        if gate is None:
            gate = torch.empty((1,), dtype=torch.int32, device=staged.device)
        torch.library.wrap_triton(_check_requested_slice)[(1,)](
            comp.requested, slots, live_rows, gate, 0,
            CHUNK_BATCH=self.batch, SLOTS=self.slots_cap, PAD=self.check_pad_full,
        )
        dummy = staged
        precomputed = not self.has_indices
        torch.library.wrap_triton(_finalize_staged_logprobs)[(self.batch, self.width)](
            comp.records, self.frame, comp.requested, slots, generations, live_rows, comp.token_id_counts,
            staged, comp.logprobs, gate,
            dummy if lse_out is None else lse_out,
            dummy if drafts is None else drafts,
            dummy if draft_logits_out is None else draft_logits_out,
            dummy if hidden is None else hidden,
            dummy if head_weight is None else head_weight,
            dummy if sample_indices is None else sample_indices,
            WIDTH=self.width, SLOTS=self.slots_cap, FIELDS=self.record_fields,
            TOP=MAX_TOP_LOGPROBS, IDS=MAX_LOGPROB_TOKEN_IDS,
            OUTPUT_TOKENS=self.output_tokens, OUTPUT_FIELDS=LOGPROB_FIELDS, PAIR_FIELDS=LOGPROB_PAIR_FIELDS,
            HIDDEN_DIM=max(1, self.hidden_dim),
            COMPACT_ROWS=1 if self.compact_rows is None else self.compact_rows,
            HAS_PRECOMPUTED_CHOSEN=precomputed,
            num_warps=4,
        )
