# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Packed request metadata for windowed and compressed-history attention."""

from dataclasses import dataclass, field, replace

import torch

from ignition.components.sampling import ERROR, RUNNING
from ignition.components.state import gather_rows, scatter_rows
from hyperflare_recipes.components.steering import gather_token_steering_scale
from hyperflare_recipes.components.token_state import PreparedTokenState

PAGE_TOKENS = 128
ROTARY_OFFSET = "rotary_offset"


def rotary_offset_region(pool):
    """Continuation region holding each row's rotary offset, or None for token indices.

    A pool declares the region by naming it in its state layout's ``rotary_region``.
    A layout that names none, and a storage object without a state layout, hold no
    offsets: their batches and draft rounds rotate at token indices.
    """
    declared = getattr(getattr(pool, "layout", None), "rotary_region", None)
    if declared is None:
        return None
    return getattr(pool, "reserved_region", pool.region)(declared)


def gather_rotary_offset(region, state_rows):
    """Read each request's rotary offset from its continuation row."""
    offset = region.new_empty((state_rows.numel(), 1))
    return gather_rows(region, state_rows, offset).view(-1)


def rotary_positions(metadata):
    """Per-token rotary positions in one column per declared axis, or token indices."""
    positions = getattr(metadata, "rotary_positions", None)
    return metadata.positions if positions is None else positions


def row_rotary_offsets(metadata):
    """Each row's rotary offset in the decode metadata of a `RotaryBatch`, or None."""
    positions = getattr(metadata, "rotary_positions", None)
    if positions is None:
        return None
    first = metadata.query_start_loc[:-1].long().clamp(max=metadata.positions.numel() - 1)
    return torch.where(metadata.lengths > 0, positions[first, 0] - metadata.starts, 0)


@dataclass(frozen=True)
class BatchInputs:
    request_state_rows: torch.Tensor
    row_slot_ids: torch.Tensor
    row_generations: torch.Tensor
    live_rows: torch.Tensor
    query_lengths: torch.Tensor
    token_ids: torch.Tensor
    page_tables: torch.Tensor
    sample_enabled: torch.Tensor
    prefill_row: torch.Tensor | None = field(default=None, kw_only=True)
    steering_scales: torch.Tensor | None = field(default=None, kw_only=True)

    @classmethod
    def allocate(cls, tokens, blocks, device, *, capacity, steering=False, mixed=False, persistent=False):
        # Recipes whose graph inputs survive the preparation transient pool into
        # capture and serving back their uploads with persistent storage.
        if persistent:
            from ignition.preparation.persistent import persistent_zeros

            def zeros(shape, dtype=torch.int32):
                return persistent_zeros(shape, dtype, device)
        else:
            def zeros(shape, dtype=torch.int32):
                return torch.zeros(shape, dtype=dtype, device=device)

        return cls(
            zeros((capacity, 8), torch.int64),
            zeros(capacity).fill_(-1),
            zeros(capacity, torch.int64),
            zeros(1),
            zeros(capacity),
            zeros(tokens, torch.int64),
            zeros((capacity, blocks)).fill_(-1),
            zeros(capacity),
            prefill_row=zeros(1).fill_(-1) if mixed else None,
            steering_scales=zeros(capacity, torch.float32) if steering else None,
        )

    def buffers(self):
        return {
            name: getattr(self, name)
            for name in self.__dataclass_fields__
            if getattr(self, name) is not None
        }


@dataclass(frozen=True)
class RotaryBatchInputs(BatchInputs):
    """Uploads of a three-axis frontend: per-axis prompt positions for each prefill token."""
    prefill_positions: torch.Tensor

    @classmethod
    def allocate(cls, tokens, blocks, device, *, capacity, mixed=False, persistent=False):
        inputs = BatchInputs.allocate(tokens, blocks, device, capacity=capacity, mixed=mixed, persistent=persistent)
        if persistent:
            from ignition.preparation.persistent import persistent_zeros

            positions = persistent_zeros((tokens, 3), torch.int64, device)
        else:
            positions = torch.zeros((tokens, 3), dtype=torch.int64, device=device)
        return cls(**inputs.buffers(), prefill_positions=positions)

    def buffers(self):
        """Upload buffers in graph input order: prompt positions follow the token ids."""
        buffers = {}
        for name, value in super().buffers().items():
            if name != "prefill_positions":
                buffers[name] = value
            if name == "token_ids":
                buffers["prefill_positions"] = self.prefill_positions
        return buffers


@dataclass(frozen=True)
class Metadata:
    token_ids: torch.Tensor
    sample_indices: torch.Tensor
    query_start_loc: torch.Tensor
    state_rows: torch.Tensor
    starts: torch.Tensor
    lengths: torch.Tensor
    requests: torch.Tensor
    positions: torch.Tensor
    page_table: torch.Tensor
    token_page_table: torch.Tensor
    live_counts: torch.Tensor
    max_query_tokens: int
    rotary_positions: torch.Tensor | None = None
    steering_scale: torch.Tensor | None = field(default=None, kw_only=True)

    @classmethod
    def allocate(cls, tokens, rows, blocks, device, *, samples=None, buffers=None, max_query_tokens=None,
                 steering=False, examples=None):
        query_capacity = (tokens + rows - 1) // rows if max_query_tokens is None else max_query_tokens
        if type(query_capacity) is not int or query_capacity < 1:
            raise ValueError("per-request query capacity must be a positive integer")
        def zeros(shape, dtype=torch.int32):
            return torch.zeros(shape, dtype=dtype, device=device) if buffers is None else buffers.zeros(shape, dtype)

        if buffers is None and examples is not None:
            from ignition.preparation.examples import declaration_tensor
            pages = declaration_tensor(examples, "metadata.page_table", (rows, blocks), torch.int32, device).fill_(-1)
            per_token = (
                pages.expand(tokens, -1)
                if rows == 1
                else declaration_tensor(examples, "metadata.token_page_table", (tokens, blocks), torch.int32, device).fill_(-1)
            )
        else:
            pages = zeros((rows, blocks)).fill_(-1)
            per_token = pages.expand(tokens, -1) if rows == 1 else zeros((tokens, blocks)).fill_(-1)
        return cls(
            zeros(tokens, torch.int64),
            zeros(rows if samples is None else samples, torch.int64),
            zeros(rows + 1),
            zeros(rows, torch.int64),
            zeros(rows, torch.int64),
            zeros(rows),
            zeros(tokens, torch.int64),
            zeros(tokens, torch.int64).fill_(-1),
            pages,
            per_token,
            zeros(2),
            query_capacity,
            steering_scale=zeros((tokens, 1), torch.float32) if steering else None,
        )

    def set(self, starts, lengths, state_rows, pages, tokens, live_rows, *, steering_scales=None):
        rows, width = tokens.shape
        offsets = torch.arange(self.token_ids.numel(), device=tokens.device)
        ends = lengths.cumsum(0)
        begins = ends - lengths
        request = (offsets[:, None] >= ends[None, :]).sum(1).clamp(max=rows - 1)
        column = offsets - begins[request]
        live = offsets < ends[-1]
        self.query_start_loc[0].zero_()
        self.query_start_loc[1:].copy_(ends)
        self.lengths.copy_(lengths)
        self.starts.copy_(starts)
        self.state_rows.copy_(torch.where(lengths > 0, state_rows, 0))
        self.page_table.copy_(pages)
        if rows > 1:
            self.token_page_table.copy_(pages[request])
        self.live_counts[0:1].copy_(ends[-1:])
        self.live_counts[1:].copy_(live_rows.clamp(0, rows))
        self.requests.copy_(request)
        self.positions.copy_(torch.where(live, starts[request] + column, -1))
        indices = (request * width + column).clamp(0, tokens.numel() - 1)
        self.token_ids.copy_(torch.where(live, tokens.reshape(-1)[indices], 0))
        columns = torch.arange(self.sample_indices.numel() // rows, device=tokens.device)
        self.sample_indices.copy_(
            (begins[:, None] + columns).clamp(0, self.token_ids.numel() - 1).reshape(-1)
        )
        if self.steering_scale is not None:
            if steering_scales is None:
                raise ValueError("steering metadata requires submission-row steering scales")
            self.steering_scale.copy_(
                gather_token_steering_scale(steering_scales, request, self.positions >= 0)
            )

    @classmethod
    def pack(cls, starts, lengths, state_rows, pages, tokens, live_rows, *, token_capacity,
             sample_count=None, max_query_tokens=None, rotary_offset=None, steering_scales=None):
        """Return packed metadata with forward-local destinations.

        ``rotary_offset`` supplies each row's rotary offset from its token index,
        which three-axis models keep in continuation state.
        """
        rows, width = tokens.shape
        if rows < 1 or width < 1 or type(token_capacity) is not int or token_capacity < 1:
            raise ValueError("packed metadata requires positive row, token, and input capacities")
        if rotary_offset is not None and tuple(rotary_offset.shape) != (rows,):
            raise ValueError("packed rotary offsets require one value per row")
        sample_count = rows if sample_count is None else sample_count
        if type(sample_count) is not int or sample_count < 0 or sample_count % rows:
            raise ValueError("packed sample capacity must contain an equal number of columns per row")
        query_capacity = ((token_capacity + rows - 1) // rows
                          if max_query_tokens is None else max_query_tokens)
        if type(query_capacity) is not int or query_capacity < 1:
            raise ValueError("per-request query capacity must be a positive integer")
        if (
            tokens.is_cuda
            and rows <= 64
            and starts.dtype == torch.int64
            and state_rows.dtype == torch.int64
            and pages.dtype == torch.int32
            and tokens.dtype == torch.int64
            and lengths.dtype in (torch.int32, torch.int64)
            and live_rows.dtype in (torch.int32, torch.int64)
            and (rotary_offset is None or rotary_offset.dtype == torch.int64)
        ):
            from hyperflare_recipes.components.sm103_inkling2_seams_kernel import loaded_if_ready

            seams = loaded_if_ready(tokens.device)
            if seams is not None:
                device = tokens.device
                blocks = int(pages.shape[1])
                out_token_ids = torch.empty((token_capacity,), dtype=torch.int64, device=device)
                out_sample_indices = torch.empty((sample_count,), dtype=torch.int64, device=device)
                out_query_start_loc = torch.empty((rows + 1,), dtype=torch.int32, device=device)
                out_state_rows = torch.empty((rows,), dtype=torch.int64, device=device)
                out_starts = torch.empty((rows,), dtype=torch.int64, device=device)
                out_lengths = torch.empty((rows,), dtype=torch.int32, device=device)
                out_requests = torch.empty((token_capacity,), dtype=torch.int64, device=device)
                out_positions = torch.empty((token_capacity,), dtype=torch.int64, device=device)
                out_page_table = torch.empty((rows, blocks), dtype=torch.int32, device=device)
                out_token_page_table = (
                    None if rows == 1 else torch.empty((token_capacity, blocks), dtype=torch.int32, device=device)
                )
                out_live_counts = torch.empty((2,), dtype=torch.int32, device=device)
                out_rotary_positions = (
                    None if rotary_offset is None else torch.empty((token_capacity, 1), dtype=torch.int64, device=device)
                )
                seams.launch_fused_metadata_pack_pdl(
                    starts.contiguous(),
                    lengths.contiguous(),
                    state_rows.contiguous(),
                    pages if pages.stride(1) == 1 else pages.contiguous(),
                    tokens.contiguous(),
                    live_rows.contiguous(),
                    None if rotary_offset is None else rotary_offset.contiguous(),
                    out_token_ids,
                    out_sample_indices,
                    out_query_start_loc,
                    out_state_rows,
                    out_starts,
                    out_lengths,
                    out_requests,
                    out_positions,
                    out_page_table,
                    out_token_page_table,
                    out_live_counts,
                    out_rotary_positions,
                )
                packed = cls(
                    out_token_ids,
                    out_sample_indices,
                    out_query_start_loc,
                    out_state_rows,
                    out_starts,
                    out_lengths,
                    out_requests,
                    out_positions,
                    out_page_table,
                    out_page_table.expand(token_capacity, -1) if rows == 1 else out_token_page_table,
                    out_live_counts,
                    query_capacity,
                    rotary_positions=out_rotary_positions,
                )
                return cls._with_steering_scale(packed, steering_scales)
        offsets = torch.arange(token_capacity, device=tokens.device)
        ends = lengths.cumsum(0)
        begins = ends - lengths
        request = (offsets[:, None] >= ends[None, :]).sum(1).clamp(max=rows - 1)
        column = offsets - begins[request]
        live = offsets < ends[-1]
        indices = (request * width + column).clamp(0, tokens.numel() - 1)
        columns = torch.arange(sample_count // rows, device=tokens.device)
        packed_pages = pages.to(dtype=torch.int32, copy=True)
        packed = cls(
            torch.where(live, tokens.reshape(-1)[indices], 0).to(torch.int64),
            (begins[:, None] + columns).clamp(0, token_capacity - 1).reshape(-1).to(torch.int64),
            torch.cat((torch.zeros(1, dtype=torch.int32, device=tokens.device), ends.to(torch.int32))),
            torch.where(lengths > 0, state_rows, 0).to(torch.int64),
            starts.to(dtype=torch.int64, copy=True),
            lengths.to(dtype=torch.int32, copy=True),
            request,
            torch.where(live, starts[request] + column, -1).to(torch.int64),
            packed_pages,
            packed_pages.expand(token_capacity, -1) if rows == 1 else packed_pages[request],
            torch.cat((ends[-1:].to(torch.int32), live_rows.clamp(0, rows).reshape(1).to(torch.int32))),
            query_capacity,
        )
        packed = cls._with_steering_scale(packed, steering_scales)
        if rotary_offset is None:
            return packed
        positions = packed.positions
        return replace(packed, rotary_positions=torch.where(
            positions >= 0, positions + rotary_offset[request], -1)[:, None])

    @staticmethod
    def _with_steering_scale(packed: "Metadata", steering_scales: torch.Tensor | None) -> "Metadata":
        if steering_scales is None:
            return packed
        return replace(
            packed,
            steering_scale=gather_token_steering_scale(steering_scales, packed.requests, packed.positions >= 0),
        )


class PreparedBatch:
    _has_steering: bool = False

    def __init__(
        self,
        inputs,
        requests,
        metadata,
        *,
        mode,
        shard,
        pool,
        verification_width=1,
        target_token_capacity=None,
        input_vocabulary=None,
        validate_prefill=None,
        page_tokens=PAGE_TOKENS,
        buffers=None,
    ):
        self.inputs, self.requests, self.metadata, self.shard = inputs, requests, metadata, shard
        self.rows, self.tokens, self.mode = metadata.starts.numel(), metadata.token_ids.numel(), mode
        self.sample_count = metadata.sample_indices.numel()
        self.max_query_tokens = metadata.max_query_tokens
        self._has_steering = getattr(metadata, "steering_scale", None) is not None
        if mode not in ("prefill", "decode"):
            raise ValueError("Paged batch requires prefill or decode mode")
        if mode == "prefill" and self.rows != 1:
            if validate_prefill is not None:
                raise ValueError("Packed multi-request prefill does not support vision prefill validation")
            if self.sample_count != self.rows:
                raise ValueError("Packed multi-request prefill requires one sample index per request row")
        self.pool = pool
        self.page_tokens = page_tokens
        self.verification_width = verification_width
        self.target_token_capacity = self.rows * verification_width if target_token_capacity is None else target_token_capacity
        if not self.rows <= self.target_token_capacity <= self.rows * verification_width:
            raise ValueError("target token capacity must fit the request rows and verification width")
        self.input_vocabulary = requests.vocab_size if input_vocabulary is None else input_vocabulary
        self.validate_prefill = validate_prefill
        device, capacity = metadata.token_ids.device, requests.capacity
        def zeros(shape, dtype):
            return torch.zeros(shape, dtype=dtype, device=device) if buffers is None else buffers.zeros(shape, dtype)
        self.validation_input = zeros((1, max(8, 2 * capacity)), torch.bfloat16)
        self.validation_sum = zeros(self.validation_input.shape, torch.bfloat16)
        self.token_state = PreparedTokenState(
            requests,
            metadata.token_ids,
            metadata.query_start_loc,
            inputs.row_slot_ids[: self.rows],
            inputs.row_generations[: self.rows],
            inputs.live_rows,
            buffers=buffers,
        )
        self.token_state.prepare()
        self.token_state.functional()

    def functional(self, *, dynamic_inputs: bool = False):
        """Return validation and packed metadata as local forward values."""
        if self.metadata is not None:
            self.metadata = self.validation_input = self.validation_sum = None
        if dynamic_inputs:
            self.token_state.functional(dynamic_inputs=True)
            self.inputs = None
        return self

    def validate(self, inputs=None):
        b = self.inputs if inputs is None else inputs
        if b is None:
            raise ValueError("dynamic prepared batch requires runtime inputs")
        r = self.requests
        device = r.generation.device
        row_ids = torch.arange(self.rows, device=device)
        slot_ids = torch.arange(r.capacity, device=device)
        block_ids = torch.arange(b.page_tables.shape[1], device=device)
        slots = b.row_slot_ids[: self.rows].long()
        safe = slots.clamp(0, r.capacity - 1)
        submitted = row_ids < b.live_rows
        resident = submitted & (slots >= 0) & (slots < r.capacity)
        resident &= b.row_generations[: self.rows] == r.generation[safe]
        duplicate = ((slots[:, None] == slots[None, :]) & resident[:, None] & resident[None, :]).sum(1) > 1
        lengths = (
            b.query_lengths[: self.rows]
            if self.mode == "prefill" or self.verification_width > 1
            else torch.ones_like(safe)
        )
        lengths_i64 = lengths.long()
        nonneg_lengths = lengths_i64.clamp_min(0)
        position = r.consumed_tokens[safe]
        end = position + lengths_i64
        capacity = (
            self.max_query_tokens
            if self.mode == "prefill" and self.rows > 1
            else (self.tokens if self.mode == "prefill" else self.verification_width)
        )
        live_rows_valid = (b.live_rows >= 0) & (b.live_rows <= self.rows)
        valid = ~duplicate & live_rows_valid & (lengths_i64 > 0) & (lengths_i64 <= capacity)
        if self.mode == "decode":
            offered = torch.where(resident & (r.status[safe] == RUNNING), nonneg_lengths, 0)
            valid &= offered.sum() <= self.target_token_capacity
        elif self.rows > 1:
            source_lengths = torch.where(submitted, nonneg_lengths, 0)
            source_ends = source_lengths.cumsum(0)
            source_starts = source_ends - source_lengths
            framing_ok = (
                live_rows_valid
                & ~(submitted & (lengths_i64 < 0)).any()
                & (source_ends[-1] <= self.tokens)
            )
            valid &= framing_ok
        valid &= (position >= 0) & (end <= b.page_tables.shape[1] * self.page_tokens)
        pages = b.page_tables[safe]
        valid &= (
            ((pages >= 0) & (pages < self.pool.memory_capacity[1]))
            | (block_ids >= (end[:, None] + self.page_tokens - 1) // self.page_tokens)
        ).all(1)
        state = b.request_state_rows[safe, 0]
        valid &= (state > 0) & (state < self.pool.memory_capacity[0])
        pending, tokens = r.pending_token[safe], b.token_ids[: self.tokens]
        if self.mode == "prefill":
            token_invalid = (tokens < 0) | (tokens >= self.input_vocabulary)
            if self.rows > 1:
                bad_prefix = torch.cat(
                    (torch.zeros(1, dtype=torch.int32, device=device), token_invalid.to(torch.int32).cumsum(0))
                )
                s_clamped = source_starts.clamp(0, self.tokens)
                e_clamped = source_ends.clamp(0, self.tokens)
                lane_invalid = bad_prefix[e_clamped] > bad_prefix[s_clamped]
                valid &= (pending < 0) & ~lane_invalid
            else:
                offsets = torch.arange(self.tokens, device=device)
                invalid = token_invalid & (offsets < nonneg_lengths[0])
                valid &= (pending < 0) & ~invalid.any()
            if self.validate_prefill is not None:
                valid &= self.validate_prefill(tokens, lengths)
        else:
            valid &= (pending >= 0) & (pending < r.vocab_size)
        present = resident & (r.status[safe] == RUNNING)
        bad = present & ~valid
        bad_slots = ((slot_ids[:, None] == slots[None, :]) & bad[None, :]).any(1)
        present_slots = ((slot_ids[:, None] == slots[None, :]) & present[None, :]).any(1)
        validation = torch.zeros((1, max(8, 2 * r.capacity)), dtype=torch.bfloat16, device=device)
        validation[0, :r.capacity].copy_(bad_slots)
        validation[0, r.capacity:2 * r.capacity].copy_(present_slots)
        return validation, present_slots

    def _begin(self, totals, *, present, inputs=None):
        b = self.inputs if inputs is None else inputs
        if b is None:
            raise ValueError("dynamic prepared batch requires runtime inputs")
        r, t = self.requests, self.token_state
        device = r.generation.device
        participants = totals[0, r.capacity : 2 * r.capacity]
        bad = present & (
            (totals[0, : r.capacity] > 0) | ((participants > 0) & (participants < self.shard.world_size))
        )
        r.status.copy_(torch.where(bad, ERROR, r.status))
        r.error_code.copy_(torch.where(bad, 32, r.error_code))
        if inputs is None:
            pending_tokens, positions, _, active = t.gather()
        else:
            pending_tokens, positions, _, active = t.gather(
                b.row_slot_ids[: self.rows],
                b.row_generations[: self.rows],
                b.live_rows,
            )
        active = active.bool()
        slots = b.row_slot_ids[: self.rows].long().clamp(0, r.capacity - 1)
        raw_lengths = (
            b.query_lengths[: self.rows]
            if self.mode == "prefill"
            else torch.ones((self.rows,), dtype=torch.int32, device=device)
        )
        lengths = torch.where(active, raw_lengths, 0)
        ends = lengths.cumsum(0, dtype=torch.int32)
        starts = ends - lengths
        offsets = torch.arange(self.tokens, device=device)
        request = (offsets[:, None] >= ends[None, :]).sum(1).clamp(max=self.rows - 1)
        live = offsets < ends[-1]
        pages = torch.where(active[:, None], b.page_tables[slots], -1)
        within = offsets - starts[request]
        source_offsets = None
        if self.mode == "prefill":
            if self.rows > 1:
                row_ids = torch.arange(self.rows, device=device)
                source_lengths = torch.where(row_ids < b.live_rows, raw_lengths.long().clamp_min(0), 0)
                source_starts = source_lengths.cumsum(0) - source_lengths
                source_offsets = (source_starts[request] + within).clamp(0, self.tokens - 1)
                tokens = b.token_ids[source_offsets]
            else:
                tokens = b.token_ids[: self.tokens]
        else:
            tokens = pending_tokens[request]
        token_positions = torch.where(live, positions[request] + within, -1)
        steering_scales = getattr(b, "steering_scales", None)
        if self._has_steering:
            if steering_scales is None:
                raise ValueError("steering metadata requires submission-row steering scales")
            steering_scale = gather_token_steering_scale(steering_scales, request, token_positions >= 0)
        else:
            steering_scale = None
        metadata = Metadata(
            torch.where(live, tokens, 0),
            (ends - 1).clamp(0, self.tokens - 1).to(torch.int64).expand(self.sample_count),
            torch.cat((torch.zeros(1, dtype=torch.int32, device=ends.device), ends)),
            torch.where(active, b.request_state_rows[slots, 0], 0),
            positions,
            lengths,
            request,
            token_positions,
            pages,
            pages.expand(self.tokens, -1) if self.rows == 1 else pages[request],
            torch.cat((ends[-1:], b.live_rows.clamp(0, self.rows))),
            self.max_query_tokens,
            steering_scale=steering_scale,
        )
        return metadata, source_offsets

    def begin(self, totals, *, present, inputs=None):
        return self._begin(totals, present=present, inputs=inputs)[0]

    def finish(self, metadata, *, inputs=None):
        if inputs is None:
            self.token_state.consume(metadata.token_ids, metadata.query_start_loc)
        else:
            self.token_state.consume(
                metadata.token_ids,
                metadata.query_start_loc,
                row_slot_ids=inputs.row_slot_ids[: self.rows],
                row_generations=inputs.row_generations[: self.rows],
                live_rows=inputs.live_rows,
            )


class RotaryBatch(PreparedBatch):
    """Packed metadata for a pool whose layout declares a rotary offset region.

    Prefill takes per-axis rotary positions from the uploaded prompt positions and
    commits each request's offset to its continuation row. Decode rotates at the
    token index plus that offset.
    """

    def __init__(self, inputs, requests, metadata, *, pool, **options):
        super().__init__(inputs, requests, metadata, pool=pool, **options)
        self.rotary_offset = rotary_offset_region(pool)
        if (self.rotary_offset is None or self.rotary_offset.shape[1:] != (1,)
                or self.rotary_offset.dtype != torch.int64):
            raise ValueError("three-axis batches require one int64 rotary offset per continuation row")
        if self.mode == "prefill" and not isinstance(inputs, RotaryBatchInputs):
            raise ValueError("three-axis prefill requires uploaded prompt positions")

    def begin(self, totals, *, present, inputs=None):
        b = self.inputs if inputs is None else inputs
        if b is None:
            raise ValueError("dynamic rotary batch requires runtime inputs")
        metadata, source_offsets = self._begin(totals, present=present, inputs=inputs)
        if self.mode == "prefill":
            live = torch.arange(self.tokens, device=metadata.positions.device) < metadata.live_counts[0]
            uploaded = (
                b.prefill_positions[: self.tokens]
                if source_offsets is None
                else b.prefill_positions[source_offsets]
            )
            rope = torch.where(live[:, None], uploaded, -1)
        else:
            # `state_rows` is zero for rows that are inactive or failed validation.
            offset = gather_rotary_offset(self.rotary_offset, metadata.state_rows)
            logical = metadata.positions
            rope = torch.where(logical >= 0, logical + offset[metadata.requests], -1)[:, None]
        return replace(metadata, rotary_positions=rope)

    def finish(self, metadata, *, inputs=None):
        if self.mode == "prefill":
            self.commit_rotary(metadata)
        super().finish(metadata, inputs=inputs)

    def commit_rotary(self, metadata):
        """Continue each request's rotary positions past the prompt's largest axis.

        Text continues at the token index, so its offset stays zero. Image
        positions occupy a rectangular grid; the next token continues from the
        largest axis position plus one.
        """
        if metadata.rotary_positions is None:
            raise ValueError("committing rotary offsets requires per-axis prompt positions")
        offsets = torch.arange(metadata.token_ids.numel(), device=metadata.starts.device)
        live = offsets < metadata.live_counts[0]
        if metadata.starts.numel() == 1:
            maximum = torch.where(live[:, None], metadata.rotary_positions, -1).max()
        else:
            row_max = torch.where(live[:, None], metadata.rotary_positions, -1).amax(dim=1)
            row_ids = torch.arange(metadata.starts.numel(), device=metadata.starts.device)
            maximum = torch.where(
                live[:, None] & (metadata.requests[:, None] == row_ids[None, :]),
                row_max[:, None],
                -1,
            ).amax(dim=0)
        previous = gather_rotary_offset(self.rotary_offset, metadata.state_rows)
        endpoint = metadata.starts + metadata.lengths
        delta = torch.maximum(metadata.starts + previous, maximum + 1) - endpoint
        scatter_rows(
            delta[:, None], metadata.state_rows, self.rotary_offset, metadata.lengths > 0,
            memory_capacity=self.pool.memory_capacity,
        )


def prepare_batch(inputs, requests, metadata, *, pool, **options):
    """The batch for ``pool``: a `RotaryBatch` when its layout declares a rotary offset region."""
    batch = RotaryBatch if rotary_offset_region(pool) is not None else PreparedBatch
    return batch(inputs, requests, metadata, pool=pool, **options)
