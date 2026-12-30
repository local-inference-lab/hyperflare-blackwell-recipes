# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Fixed native uploads and captured request metadata for GLM-5.4 text forwards."""

from __future__ import annotations

from dataclasses import dataclass, field

import torch

from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.components.steering import gather_token_steering_scale
from hyperflare_recipes.components.token_state import PreparedTokenState
from ignition.components.sampling import ERROR, RUNNING, DeviceRequestState
from ignition.components.state import gather_rows, scatter_rows

from .contract import LOOP_SWA_WINDOW, PAGE_RECORDS, VOCABULARY
from .dcp import compute_dcp_token_slots
from .indexer import IndexMetadata, compute_active_width
from .state import (
    DEFAULT_PAGE_TOKENS,
    MROPE_DELTA_REGION,
    DecoderMetadata,
    resolve_page_geometry,
)


@dataclass(frozen=True)
class BatchInputs:
    """Fixed host-upload buffers matching Helios text forward graph bindings."""

    request_state_rows: torch.Tensor
    row_slot_ids: torch.Tensor
    row_generations: torch.Tensor
    live_rows: torch.Tensor
    query_lengths: torch.Tensor
    token_ids: torch.Tensor
    page_tables: torch.Tensor
    sample_enabled: torch.Tensor
    prefill_positions: torch.Tensor | None = field(default=None, kw_only=True)
    steering_scales: torch.Tensor | None = field(default=None, kw_only=True)

    @classmethod
    def allocate(
        cls,
        tokens: int,
        blocks: int,
        device,
        *,
        capacity: int = 4,
        prefill_positions: bool = False,
        steering: bool = False,
        persistent: bool = False,
    ) -> BatchInputs:
        if any(type(value) is not int or value <= 0 for value in (tokens, blocks, capacity)):
            raise ValueError("GLM-5.4 upload capacities require positive integer token, page, and slot counts")
        if persistent:
            from ignition.preparation.persistent import persistent_zeros

            def zeros(shape, dtype=torch.int32):
                return persistent_zeros(shape, dtype, device)
        else:
            def zeros(shape, dtype=torch.int32):
                return torch.zeros(shape, dtype=dtype, device=device)

        return cls(
            request_state_rows=zeros((capacity, 8), torch.int64),
            row_slot_ids=zeros((capacity,), torch.int32).fill_(-1),
            row_generations=zeros((capacity,), torch.int64),
            live_rows=zeros((1,), torch.int32),
            query_lengths=zeros((capacity,), torch.int32),
            token_ids=zeros((tokens,), torch.int64),
            page_tables=zeros((capacity, blocks), torch.int32).fill_(-1),
            sample_enabled=zeros((capacity,), torch.int32),
            prefill_positions=zeros((tokens, 3), torch.int64).fill_(-1) if prefill_positions else None,
            steering_scales=zeros((capacity,), torch.float32) if steering else None,
        )

    def buffers(self) -> dict[str, torch.Tensor]:
        return {
            name: getattr(self, name)
            for name in self.__dataclass_fields__
            if getattr(self, name) is not None
        }


def _normalize_mrope_delta_table(mrope_delta: torch.Tensor) -> torch.Tensor:
    if not isinstance(mrope_delta, torch.Tensor) or mrope_delta.dtype != torch.int64:
        raise ValueError("mrope_delta table must be an int64 tensor")
    if mrope_delta.ndim == 1:
        return mrope_delta.unsqueeze(-1)
    if mrope_delta.ndim == 2 and mrope_delta.shape[1] == 1:
        return mrope_delta
    raise ValueError(
        f"mrope_delta table must have shape (slots, 1) or (slots,), got {tuple(mrope_delta.shape)}"
    )


def gather_mrope_delta(mrope_delta: torch.Tensor, state_slots: torch.Tensor) -> torch.Tensor:
    """Gather one int64 MRoPE delta per request row from continuation storage.

    Nonpositive state slots map to reserved null row 0 (delta 0).
    """
    table = _normalize_mrope_delta_table(mrope_delta)
    safe_rows = state_slots.to(torch.int64).clamp(0, table.shape[0] - 1)
    gathered = table.new_empty((safe_rows.numel(), 1))
    gather_rows(table, safe_rows, gathered)
    return torch.where(state_slots > 0, gathered.view(-1), 0)


def commit_mrope_delta(
    mrope_delta: torch.Tensor,
    metadata: DecoderMetadata,
    *,
    memory_capacity: torch.Tensor | None = None,
) -> torch.Tensor:
    """Update each active request's continuation ``mrope_delta`` from packed 3D prompt positions.

    Preserves the running maximum rotary index across chunked prefill boundaries
    and leaves inactive rows and reserved null row 0 untouched.
    """
    table = _normalize_mrope_delta_table(mrope_delta)
    indexed = metadata.indexed
    device = indexed.positions.device
    tokens = indexed.positions.numel()
    rows = indexed.state_slots.numel()
    lengths = indexed.query_start_loc[1:] - indexed.query_start_loc[:-1]
    first = indexed.query_start_loc[:-1].to(torch.int64).clamp(0, tokens - 1)
    starts = torch.where(lengths > 0, indexed.positions[first], 0)
    endpoint = starts + lengths.to(torch.int64)
    offsets = torch.arange(tokens, device=device)
    live = offsets < indexed.num_tokens[0]
    if rows == 1:
        maximum = torch.where(live[None, :], indexed.mrope_positions, -1).max().reshape(1)
    else:
        token_max = torch.where(live[None, :], indexed.mrope_positions, -1).amax(dim=0)
        row_ids = torch.arange(rows, device=device)
        maximum = torch.where(
            live[:, None] & (indexed.requests[:, None].to(torch.int64) == row_ids[None, :]),
            token_max[:, None],
            -1,
        ).amax(dim=0)
    previous = gather_mrope_delta(table, indexed.state_slots)
    delta = torch.maximum(starts + previous, maximum + 1) - endpoint
    scatter_rows(
        delta[:, None],
        indexed.state_slots,
        table,
        (lengths > 0).to(torch.int32),
        memory_capacity=memory_capacity,
    )
    return delta


def compute_token_slots(
    positions: torch.Tensor,
    block_table: torch.Tensor,
    requests: torch.Tensor,
    *,
    page_tokens: int = DEFAULT_PAGE_TOKENS,
    dcp_rank: int | torch.Tensor | None = None,
    dcp_size: int = 1,
) -> torch.Tensor:
    """Map logical positions to flat physical full-bank cache slots, with -1 for inactive rows."""
    if dcp_size > 1:
        if dcp_rank is None:
            raise ValueError("GLM-5.4 DCP token slot mapping requires dcp_rank")
        return compute_dcp_token_slots(
            positions,
            block_table,
            requests,
            dcp_rank=dcp_rank,
            dcp_size=dcp_size,
            page_tokens=page_tokens,
        )
    if type(page_tokens) is not int or page_tokens <= 0 or page_tokens % PAGE_RECORDS != 0:
        raise ValueError(f"GLM-5.4 page_tokens must be a positive multiple of {PAGE_RECORDS}, got {page_tokens!r}")
    live = positions >= 0
    safe_pos = positions.clamp_min(0).to(torch.int64)
    page_idx = safe_pos // page_tokens
    page_off = safe_pos - page_idx * page_tokens
    max_blocks = block_table.shape[1]
    in_bounds = live & (page_idx < max_blocks)
    safe_req = requests.to(torch.int64).clamp(0, block_table.shape[0] - 1)
    safe_col = page_idx.clamp_max(max_blocks - 1)
    physical_page = block_table[safe_req, safe_col].to(torch.int64)
    return torch.where(in_bounds & (physical_page >= 0), physical_page * page_tokens + page_off, -1)


def compute_swa_token_slots(
    positions: torch.Tensor,
    requests: torch.Tensor,
    state_slots: torch.Tensor,
    *,
    loop_swa_window: int = LOOP_SWA_WINDOW,
) -> torch.Tensor:
    """Map active tokens to per-slot ring addresses in ``LoopMLAState.cache``.

    Each continuation ``state_slot`` owns one ``loop_swa_window``-record ring
    inside ``state_pool`` (or standalone ring cache of shape
    ``(slots, loop_swa_window, 656)``). Logical position ``pos`` writes to
    ``state_slot * loop_swa_window + (pos % loop_swa_window)``, matching
    ``PreparedSwaSlotBuilder(page_size=loop_swa_window, window_size=loop_swa_window,
    ring_capacity=loop_swa_window)``. Inactive tokens produce ``-1``.
    """
    if type(loop_swa_window) is not int or loop_swa_window <= 0:
        raise ValueError(f"GLM-5.4 loop_swa_window must be a positive integer, got {loop_swa_window!r}")
    safe_req = requests.to(torch.int64).clamp(0, state_slots.shape[0] - 1)
    token_state = state_slots[safe_req].to(torch.int64)
    live = (positions >= 0) & (token_state > 0)
    safe_pos = positions.clamp_min(0).to(torch.int64)
    return torch.where(live, token_state * loop_swa_window + (safe_pos % loop_swa_window), -1)


def compute_swa_block_table(
    state_slots: torch.Tensor,
    *,
    swa_blocks_per_slot: int = 1,
) -> torch.Tensor:
    """Build per-request int32 ring block tables ``[rows, swa_blocks_per_slot]`` for SWA slot lookup.

    With ``swa_blocks_per_slot=1`` (the default for ring-mode caches of page
    size ``loop_swa_window``), active row ``r`` maps to ``[state_slots[r]]``
    and inactive rows hold ``[-1]``.
    """
    if type(swa_blocks_per_slot) is not int or swa_blocks_per_slot <= 0:
        raise ValueError(f"swa_blocks_per_slot must be a positive integer, got {swa_blocks_per_slot!r}")
    active = state_slots > 0
    if swa_blocks_per_slot == 1:
        return torch.where(active, state_slots.to(torch.int64), -1).to(torch.int32)[:, None]
    offsets = torch.arange(swa_blocks_per_slot, dtype=torch.int64, device=state_slots.device)
    blocks = state_slots.to(torch.int64)[:, None] * swa_blocks_per_slot + offsets[None, :]
    return torch.where(active[:, None], blocks, -1).to(torch.int32)


def expand_paged_block_table(
    block_table: torch.Tensor,
    *,
    blocks_per_page: int,
) -> torch.Tensor:
    """Expand logical page-table entries to 64-record physical block indices, preserving -1 entries."""
    if type(blocks_per_page) is not int or blocks_per_page <= 0:
        raise ValueError(f"blocks_per_page must be a positive integer, got {blocks_per_page!r}")
    if blocks_per_page == 1:
        return block_table.to(torch.int32)
    offsets = torch.arange(blocks_per_page, dtype=torch.int32, device=block_table.device)
    expanded = torch.where(
        block_table[..., None] >= 0,
        block_table[..., None] * blocks_per_page + offsets,
        -1,
    )
    return expanded.reshape(block_table.shape[0], block_table.shape[1] * blocks_per_page).to(torch.int32)


def _resolve_paged_swa_block_table(
    block_table: torch.Tensor,
    *,
    swa_blocks: int,
    blocks_per_page: int,
) -> torch.Tensor:
    blocks = block_table.shape[1]
    if swa_blocks == blocks:
        return block_table.to(torch.int32)
    if swa_blocks == blocks * blocks_per_page:
        return expand_paged_block_table(block_table, blocks_per_page=blocks_per_page)
    raise ValueError(
        f"paged SWA swa_blocks ({swa_blocks}) must match logical blocks ({blocks}) "
        f"or expanded 64-record blocks ({blocks * blocks_per_page})"
    )


def pack_speculative_metadata(
    slots: torch.Tensor,
    limits: torch.Tensor,
    active: torch.Tensor,
    before: torch.Tensor,
    candidates: torch.Tensor,
    inputs: BatchInputs,
    *,
    mrope_delta: torch.Tensor | None = None,
    page_tokens: int = DEFAULT_PAGE_TOKENS,
    loop_swa_window: int = LOOP_SWA_WINDOW,
    paged_swa: bool = False,
    swa_blocks: int | None = None,
    dcp_rank: int | torch.Tensor | None = None,
    dcp_size: int = 1,
) -> DecoderMetadata:
    """Pack speculative target verification metadata for ``[batch, width]`` candidate tokens.

    Packs active candidate prefixes tightly into ``batch * width`` token rows,
    maps each token's MRoPE position by adding its continuation ``mrope_delta``,
    and fills full-bank and cycle-1 SWA slot mappings and block tables.
    """
    if candidates.ndim != 2:
        raise ValueError(f"speculative candidates must be 2D [batch, width], got {tuple(candidates.shape)}")
    batch, width = int(candidates.shape[0]), int(candidates.shape[1])
    if batch <= 0 or width <= 0:
        raise ValueError("speculative batch and verification width must be positive")
    tokens = batch * width
    device = candidates.device
    blocks_per_page, _, _ = resolve_page_geometry(
        page_tokens,
        loop_swa_window=loop_swa_window,
        dcp_size=dcp_size,
    )
    capacity = inputs.request_state_rows.shape[0]
    active_bool = active.to(torch.bool)
    lengths = torch.where(active_bool, limits.to(torch.int32).clamp(0, width), 0)
    ends = lengths.cumsum(0, dtype=torch.int32)
    starts = ends - lengths
    query_start_loc = torch.cat((torch.zeros((1,), dtype=torch.int32, device=device), ends))

    safe_slots = slots.to(torch.int64).clamp(0, capacity - 1)
    state = inputs.request_state_rows[safe_slots, 0].to(torch.int64)
    state_slots = torch.where(active_bool, state, -1)
    pages = torch.where(active_bool[:, None], inputs.page_tables[safe_slots], -1).to(torch.int32)

    offsets = torch.arange(tokens, device=device)
    row = (offsets[:, None] >= ends[None, :]).sum(1).clamp_max(batch - 1)
    column = offsets - starts[row]
    live = offsets < ends[-1]
    pos = before[row].to(torch.int64) + column
    positions = torch.where(live, pos, -1)
    if mrope_delta is None:
        mrope_1d = positions
    else:
        delta = gather_mrope_delta(mrope_delta, state_slots)
        mrope_1d = torch.where(live, pos + delta[row], -1)
    mrope_positions = mrope_1d.unsqueeze(0).expand(3, tokens).contiguous()
    requests = torch.where(live, row, 0).to(torch.int32)
    token_slots = compute_token_slots(
        positions,
        pages,
        requests,
        page_tokens=page_tokens,
        dcp_rank=dcp_rank,
        dcp_size=dcp_size,
    )

    if paged_swa:
        resolved_swa_blocks = pages.shape[1] if swa_blocks is None else swa_blocks
        swa_token_slots = token_slots
        swa_block_table = _resolve_paged_swa_block_table(
            pages,
            swa_blocks=resolved_swa_blocks,
            blocks_per_page=blocks_per_page,
        )
    else:
        if swa_blocks is not None and swa_blocks != 1:
            raise ValueError(
                f"ring SWA swa_blocks ({swa_blocks}) must equal 1 (one {loop_swa_window}-record ring per state slot)"
            )
        swa_token_slots = compute_swa_token_slots(
            positions,
            requests,
            state_slots,
            loop_swa_window=loop_swa_window,
        )
        swa_block_table = compute_swa_block_table(state_slots, swa_blocks_per_slot=1)

    source = (row * width + column).clamp(0, tokens - 1)
    token_ids = torch.where(live, candidates.reshape(-1)[source].to(torch.int64), 0)
    columns = torch.arange(width, dtype=torch.int64, device=device)
    sample_indices = (starts[:, None].to(torch.int64) + columns[None, :]).clamp(0, tokens - 1).reshape(-1)
    num_tokens = ends[-1:].to(torch.int32)
    num_seqs = inputs.live_rows.clamp(0, batch).to(torch.int32)
    steering_scale = (
        gather_token_steering_scale(inputs.steering_scales[:batch], row, valid_mask=live)
        if inputs.steering_scales is not None
        else None
    )
    return DecoderMetadata(
        token_ids=token_ids,
        sample_indices=sample_indices,
        indexed=IndexMetadata(
            positions=positions,
            mrope_positions=mrope_positions,
            token_slots=token_slots,
            swa_token_slots=swa_token_slots,
            requests=requests,
            state_slots=state_slots,
            query_start_loc=query_start_loc,
            block_table=pages,
            swa_block_table=swa_block_table,
            num_tokens=num_tokens,
            num_seqs=num_seqs,
        ),
        steering_scale=steering_scale,
    )


class PreparedBatch:
    """Validate native request uploads and pack GLM-5.4 MRoPE, paged MLA, and cycle-1 SWA metadata.

    Rust uploads prefill spans to every rank. Decode and speculative graphs
    gather pending tokens and consumed positions from replicated GPU request
    state. Validation precedes all persistent state writes; rejected or stale
    rows emit inactive sentinels (``-1`` positions and slots, ``0`` token IDs)
    and perform zero cache writes.
    """

    def __init__(
        self,
        inputs: BatchInputs,
        requests: DeviceRequestState,
        metadata: DecoderMetadata,
        *,
        mode: str,
        shard: TensorParallelShard,
        pages: torch.Tensor | None = None,
        pool=None,
        mrope_delta: torch.Tensor | None = None,
        state_capacity: torch.Tensor | None = None,
        page_tokens: int | None = None,
        loop_swa_window: int | None = None,
        paged_swa: bool | None = None,
        dcp_rank: int | torch.Tensor | None = None,
        dcp_size: int | None = None,
        verification_width: int = 1,
        validate_prefill=None,
    ):
        rows = metadata.indexed.state_slots.numel()
        tokens = metadata.token_ids.numel()
        sample_count = metadata.sample_indices.numel()
        self.capacity = requests.capacity
        if mode not in ("prefill", "decode", "speculative") or not 1 <= rows <= self.capacity:
            raise ValueError("GLM-5.4 batches require prefill/decode/speculative and rows within request capacity")
        if type(verification_width) is not int or verification_width <= 0:
            raise ValueError(f"GLM-5.4 verification_width must be a positive integer, got {verification_width!r}")
        if mode == "prefill" and (tokens < rows or sample_count != rows):
            raise ValueError("GLM-5.4 prefill requires token capacity >= rows and one sample index per row")
        if mode == "decode" and (tokens != rows or sample_count != rows):
            raise ValueError("GLM-5.4 decode requires one token and one sample index per row")
        if mode == "speculative" and (tokens != rows * verification_width or sample_count != tokens):
            raise ValueError("GLM-5.4 speculative batches require tokens == sample_indices == rows * verification_width")
        if tokens > inputs.token_ids.numel() or inputs.page_tables.shape[1] != metadata.indexed.block_table.shape[1]:
            raise ValueError("GLM-5.4 upload and metadata capacities differ")

        resolved_pages = (
            pool.memory_capacity[1:] if (pages is None and pool is not None) else pages
        )
        if (
            not isinstance(resolved_pages, torch.Tensor)
            or resolved_pages.shape != (1,)
            or resolved_pages.dtype != torch.int64
            or requests.vocab_size != VOCABULARY
        ):
            raise ValueError(f"GLM-5.4 batches require int64 [1] page capacity and a {VOCABULARY}-token vocabulary")

        resolved_page_tokens = (
            pool.page_tokens if (page_tokens is None and pool is not None)
            else (DEFAULT_PAGE_TOKENS if page_tokens is None else page_tokens)
        )
        if pool is not None and resolved_page_tokens != pool.page_tokens:
            raise ValueError(
                f"GLM-5.4 batch page_tokens ({resolved_page_tokens}) disagrees with pool ({pool.page_tokens})"
            )
        resolved_paged_swa = (
            pool.paged_swa if (paged_swa is None and pool is not None)
            else (False if paged_swa is None else bool(paged_swa))
        )
        if pool is not None and resolved_paged_swa != pool.paged_swa:
            raise ValueError("GLM-5.4 batch paged_swa disagrees with continuation pool")

        first_loop = next(iter(pool.decoder.loop_layers.values()), None) if pool is not None else None
        resolved_window = (
            first_loop.window_tokens if (loop_swa_window is None and first_loop is not None)
            else (LOOP_SWA_WINDOW if loop_swa_window is None else loop_swa_window)
        )
        resolved_dcp_size = (
            pool.dcp_size
            if (dcp_size is None and pool is not None)
            else (1 if dcp_size is None else int(dcp_size))
        )
        if pool is not None and resolved_dcp_size != pool.dcp_size:
            raise ValueError("GLM-5.4 batch dcp_size disagrees with continuation pool")
        blocks_per_page, _, _ = resolve_page_geometry(
            resolved_page_tokens,
            loop_swa_window=resolved_window,
            dcp_size=resolved_dcp_size,
        )
        blocks = inputs.page_tables.shape[1]
        swa_blocks = metadata.indexed.swa_block_table.shape[1]
        if resolved_paged_swa:
            if swa_blocks not in (blocks, blocks * blocks_per_page):
                raise ValueError(
                    f"GLM-5.4 paged SWA metadata swa_blocks ({swa_blocks}) must equal "
                    f"blocks ({blocks}) or blocks * blocks_per_page ({blocks * blocks_per_page})"
                )
        elif swa_blocks != 1:
            raise ValueError(
                f"GLM-5.4 ring SWA metadata swa_blocks ({swa_blocks}) must equal 1"
            )

        if mrope_delta is None and pool is not None:
            mrope_delta = pool.reserved_region(MROPE_DELTA_REGION)
        self.mrope_delta = None if mrope_delta is None else _normalize_mrope_delta_table(mrope_delta)

        if state_capacity is None and pool is not None:
            state_capacity = pool.memory_capacity[:1]
        if state_capacity is not None and (
            not isinstance(state_capacity, torch.Tensor)
            or state_capacity.shape != (1,)
            or state_capacity.dtype != torch.int64
        ):
            raise ValueError("GLM-5.4 state_capacity must be an int64 [1] tensor")
        self.state_capacity = state_capacity

        self.inputs = inputs
        self.requests = requests
        self.metadata: DecoderMetadata | None = metadata
        self.pool = pool
        self.rows = rows
        self.tokens = tokens
        self.blocks = blocks
        self.sample_count = sample_count
        self.pages = resolved_pages
        self.mode = mode
        self.shard = shard
        self.page_tokens = resolved_page_tokens
        self.blocks_per_page = blocks_per_page
        self.loop_swa_window = resolved_window
        self.paged_swa = resolved_paged_swa
        if resolved_dcp_size > 1 and dcp_rank is None:
            raise ValueError("GLM-5.4 PreparedBatch requires dcp_rank when dcp_size > 1")
        self.dcp_rank = dcp_rank
        self.dcp_size = resolved_dcp_size
        self.swa_blocks = swa_blocks
        self.verification_width = verification_width
        self._has_steering = metadata.steering_scale is not None
        self.validate_prefill = validate_prefill
        self.token_state = PreparedTokenState(
            requests,
            metadata.token_ids,
            metadata.indexed.query_start_loc,
            inputs.row_slot_ids[:rows],
            inputs.row_generations[:rows],
            inputs.live_rows,
        )
        self.token_state.prepare()

    def functional(self) -> PreparedBatch:
        self.token_state.functional()
        self.metadata = None
        return self

    def rebind_pages(
        self,
        pages: torch.Tensor | None = None,
    ) -> None:
        """Refresh page capacity binding after KV pool replacement."""
        if pages is not None:
            self.pages = pages
        elif self.pool is not None:
            self.pages = self.pool.memory_capacity[1:]

    def validate(self) -> tuple[torch.Tensor, torch.Tensor]:
        b, r = self.inputs, self.requests
        device = r.generation.device
        slots = b.row_slot_ids[: self.rows].to(torch.int64)
        safe_slots = slots.clamp(0, self.capacity - 1)
        row_ids = torch.arange(self.rows, device=device)
        slot_ids = torch.arange(self.capacity, device=device)
        block_ids = torch.arange(b.page_tables.shape[1], device=device)
        submitted = row_ids < b.live_rows
        resident = submitted & (slots >= 0) & (slots < self.capacity)
        resident = resident & (b.row_generations[: self.rows] == r.generation[safe_slots])
        duplicate = ((slots[:, None] == slots[None, :]) & resident[:, None] & resident[None, :]).sum(1) > 1
        lengths = (
            b.query_lengths[: self.rows]
            if self.mode in ("prefill", "speculative")
            else torch.ones((self.rows,), dtype=torch.int32, device=device)
        )
        lengths_i64 = lengths.to(torch.int64)
        nonneg_lengths = lengths_i64.clamp_min(0)
        positions = r.consumed_tokens[safe_slots]
        ends = positions + lengths_i64
        max_row_tokens = self.verification_width if self.mode == "speculative" else self.tokens
        live_rows_valid = (b.live_rows >= 0) & (b.live_rows <= self.rows)
        valid = ~duplicate & live_rows_valid & (lengths_i64 > 0) & (lengths_i64 <= max_row_tokens)
        if self.mode == "prefill" and self.rows > 1:
            source_lengths = torch.where(submitted, nonneg_lengths, 0)
            source_ends = source_lengths.cumsum(0)
            source_starts = source_ends - source_lengths
            framing_ok = (
                live_rows_valid
                & ~(submitted & (lengths_i64 < 0)).any()
                & (source_ends[-1] <= self.tokens)
            )
            valid = valid & framing_ok
        elif self.mode == "speculative":
            offered = torch.where(resident & (r.status[safe_slots] == RUNNING), nonneg_lengths, 0)
            valid = valid & (offered.sum() <= self.tokens)
        valid = valid & (positions >= 0) & (ends <= b.page_tables.shape[1] * self.page_tokens)
        pages = b.page_tables[safe_slots]
        required_pages = (ends[:, None] + self.page_tokens - 1) // self.page_tokens
        valid = valid & (
            ((pages >= 0) & (pages < self.pages)) | (block_ids >= required_pages)
        ).all(1)
        state = b.request_state_rows[safe_slots, 0].to(torch.int64)
        duplicate_state = ((state[:, None] == state[None, :]) & resident[:, None] & resident[None, :]).sum(1) > 1
        valid = valid & (state > 0) & ~duplicate_state
        if self.state_capacity is not None:
            valid = valid & (state < self.state_capacity)
        pending = r.pending_token[safe_slots]
        if self.mode == "prefill":
            uploaded = b.token_ids[: self.tokens]
            token_invalid = (uploaded < 0) | (uploaded >= r.vocab_size)
            if self.rows > 1:
                bad_prefix = torch.cat(
                    (
                        torch.zeros(1, dtype=torch.int32, device=device),
                        token_invalid.to(torch.int32).cumsum(0),
                    )
                )
                s_clamped = source_starts.clamp(0, self.tokens)
                e_clamped = source_ends.clamp(0, self.tokens)
                lane_invalid = bad_prefix[e_clamped] > bad_prefix[s_clamped]
                valid = valid & (pending < 0) & ~lane_invalid
            else:
                token_offsets = torch.arange(self.tokens, device=device)
                invalid_tokens = token_invalid & (token_offsets < nonneg_lengths[0])
                valid = valid & (pending < 0) & ~invalid_tokens.any()
            if self.validate_prefill is not None:
                valid = valid & self.validate_prefill(uploaded, lengths)
        else:
            valid = valid & (pending >= 0) & (pending < r.vocab_size)
        present = resident & (r.status[safe_slots] == RUNNING)
        bad = present & ~valid
        bad_slots = ((slot_ids[:, None] == slots[None, :]) & bad[None, :]).any(1)
        present_slots = ((slot_ids[:, None] == slots[None, :]) & present[None, :]).any(1)
        validation_input = torch.zeros(
            (1, max(8, 2 * self.capacity)),
            dtype=torch.bfloat16,
            device=device,
        )
        validation_input[0, : self.capacity].copy_(bad_slots)
        validation_input[0, self.capacity : 2 * self.capacity].copy_(present_slots)
        return validation_input, present_slots

    def begin(
        self,
        validation_sum: torch.Tensor,
        present: torch.Tensor,
        *,
        candidates: torch.Tensor | None = None,
        mrope_positions: torch.Tensor | None = None,
    ) -> DecoderMetadata:
        participants = validation_sum[0, self.capacity : 2 * self.capacity]
        mismatch = (participants > 0) & (participants < self.shard.world_size)
        bad_slots = present & ((validation_sum[0, : self.capacity] > 0) | mismatch)
        self.requests.status.copy_(torch.where(bad_slots, ERROR, self.requests.status))
        self.requests.error_code.copy_(torch.where(bad_slots, 32, self.requests.error_code))
        pending_tokens, positions, _, active_rows = self.token_state.gather()
        b = self.inputs
        device = positions.device
        slots = b.row_slot_ids[: self.rows].to(torch.int64)
        safe_slots = slots.clamp(0, self.capacity - 1)
        active = active_rows.bool()

        if self.mode == "speculative":
            spec_candidates = (
                b.token_ids[: self.tokens].view(self.rows, self.verification_width)
                if candidates is None
                else candidates
            )
            return pack_speculative_metadata(
                slots,
                b.query_lengths[: self.rows],
                active,
                positions,
                spec_candidates,
                b,
                mrope_delta=self.mrope_delta,
                page_tokens=self.page_tokens,
                loop_swa_window=self.loop_swa_window,
                paged_swa=self.paged_swa,
                swa_blocks=self.swa_blocks,
                dcp_rank=self.dcp_rank,
                dcp_size=self.dcp_size,
            )

        raw_lengths = (
            b.query_lengths[: self.rows]
            if self.mode == "prefill"
            else torch.ones((self.rows,), dtype=torch.int32, device=device)
        )
        lengths = torch.where(active, raw_lengths.to(torch.int32), 0)
        ends = lengths.cumsum(0, dtype=torch.int32)
        starts = ends - lengths
        token_offsets = torch.arange(self.tokens, device=device)
        request = (token_offsets[:, None] >= ends[None, :]).sum(1).clamp(max=self.rows - 1)
        live_token = token_offsets < ends[-1]
        within = token_offsets - starts[request]
        position = positions[request].to(torch.int64) + within

        source_offsets = None
        if self.mode == "prefill":
            if self.rows > 1:
                row_ids = torch.arange(self.rows, device=device)
                source_lengths = torch.where(row_ids < b.live_rows, raw_lengths.to(torch.int64).clamp_min(0), 0)
                source_starts = source_lengths.cumsum(0) - source_lengths
                source_offsets = (source_starts[request] + within).clamp(0, self.tokens - 1)
                tokens = b.token_ids[source_offsets]
            else:
                tokens = b.token_ids[: self.tokens]
        else:
            tokens = pending_tokens[request]

        query_start_loc = torch.cat((torch.zeros((1,), dtype=torch.int32, device=device), ends))
        state = b.request_state_rows[safe_slots, 0].to(torch.int64)
        state_slots = torch.where(active, state, -1)
        pages = torch.where(active[:, None], b.page_tables[safe_slots], -1).to(torch.int32)
        packed_positions = torch.where(live_token, position, -1)
        packed_requests = torch.where(live_token, request, 0).to(torch.int32)

        if self.mrope_delta is None:
            fallback_1d = packed_positions
        else:
            delta = gather_mrope_delta(self.mrope_delta, state_slots)
            fallback_1d = torch.where(live_token, position + delta[request], -1)
        fallback_3d = fallback_1d.unsqueeze(0).expand(3, self.tokens)

        if self.mode == "prefill" and mrope_positions is not None:
            if mrope_positions.shape != (3, self.tokens) or mrope_positions.dtype != torch.int64:
                raise ValueError(
                    f"explicit mrope_positions must be int64 (3, {self.tokens}), got "
                    f"{tuple(mrope_positions.shape)} {mrope_positions.dtype}"
                )
            resolved_mrope = torch.where(
                live_token[None, :],
                torch.where(mrope_positions >= 0, mrope_positions, fallback_3d),
                -1,
            ).contiguous()
        elif self.mode == "prefill" and b.prefill_positions is not None:
            uploaded_pos = (
                b.prefill_positions[: self.tokens]
                if source_offsets is None
                else b.prefill_positions[source_offsets]
            )
            uploaded_3d = uploaded_pos.transpose(0, 1)
            resolved_mrope = torch.where(
                live_token[None, :],
                torch.where(uploaded_3d >= 0, uploaded_3d, fallback_3d),
                -1,
            ).contiguous()
        else:
            resolved_mrope = fallback_3d.contiguous()

        token_slots = compute_token_slots(
            packed_positions,
            pages,
            packed_requests,
            page_tokens=self.page_tokens,
            dcp_rank=self.dcp_rank,
            dcp_size=self.dcp_size,
        )
        if self.paged_swa:
            swa_token_slots = token_slots
            swa_block_table = _resolve_paged_swa_block_table(
                pages,
                swa_blocks=self.swa_blocks,
                blocks_per_page=self.blocks_per_page,
            )
        else:
            swa_token_slots = compute_swa_token_slots(
                packed_positions,
                packed_requests,
                state_slots,
                loop_swa_window=self.loop_swa_window,
            )
            swa_block_table = compute_swa_block_table(
                state_slots,
                swa_blocks_per_slot=1,
            )

        steering_scale = None
        if self._has_steering:
            if b.steering_scales is None:
                raise ValueError("steering metadata requires submission-row steering scales")
            steering_scale = gather_token_steering_scale(
                b.steering_scales[: self.rows],
                request,
                valid_mask=live_token,
            )

        active_width = compute_active_width(packed_positions) if self.mode == "prefill" else None
        return DecoderMetadata(
            token_ids=torch.where(live_token, tokens.to(torch.int64), 0),
            sample_indices=(ends - 1).clamp(min=0).to(torch.int64),
            indexed=IndexMetadata(
                positions=packed_positions,
                mrope_positions=resolved_mrope,
                token_slots=token_slots,
                swa_token_slots=swa_token_slots,
                requests=packed_requests,
                state_slots=state_slots,
                query_start_loc=query_start_loc,
                block_table=pages,
                swa_block_table=swa_block_table,
                num_tokens=ends[-1:].to(torch.int32),
                num_seqs=b.live_rows.clamp(0, self.rows).to(torch.int32),
                active_width=active_width,
            ),
            steering_scale=steering_scale,
        )

    def commit_mrope_delta(self, metadata: DecoderMetadata) -> torch.Tensor | None:
        """Commit updated per-request MRoPE deltas to continuation storage after multimodal prefill."""
        if self.mrope_delta is None:
            return None
        return commit_mrope_delta(
            self.mrope_delta,
            metadata,
            memory_capacity=self.state_capacity,
        )

    def finish(self, metadata: DecoderMetadata) -> None:
        if self.mode == "prefill" and self.mrope_delta is not None and self.inputs.prefill_positions is not None:
            self.commit_mrope_delta(metadata)
        self.token_state.consume(metadata.token_ids, metadata.indexed.query_start_loc)


__all__ = [
    "BatchInputs",
    "PreparedBatch",
    "commit_mrope_delta",
    "compute_swa_block_table",
    "compute_swa_token_slots",
    "compute_token_slots",
    "expand_paged_block_table",
    "gather_mrope_delta",
    "pack_speculative_metadata",
]
