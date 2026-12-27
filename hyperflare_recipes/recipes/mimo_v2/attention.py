# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""MiMo partial RoPE, paged global attention and circular sliding histories."""

from dataclasses import dataclass, replace
import math

import torch

from hyperflare_recipes.components.block_fp8 import BlockFP8Projection, BlockFP8Weight
from hyperflare_recipes.components.collectives import PreparedAllReduce
from hyperflare_recipes.components.linear import UnquantizedProjection
from hyperflare_recipes.components.paged_attention import (
    PreparedFusedRoPEFP8KVWriter,
    PreparedPagedAttention,
    PreparedPagedKVWriter,
    build_rope_cos_sin_cache,
    supports_fused_rope_fp8_kv_write,
)
from hyperflare_recipes.components.window_attention import stage_windows, commit_window
from ignition.preparation.persistent import persistent_copy

from .pool import PAGE_TOKENS


@dataclass(frozen=True)
class AttentionScratch:
    window_key: torch.Tensor
    window_value: torch.Tensor
    query: torch.Tensor
    kernel_output: torch.Tensor
    partial: torch.Tensor
    reduced: torch.Tensor
    staged_key: torch.Tensor
    staged_value: torch.Tensor
    record_key: torch.Tensor
    record_value: torch.Tensor
    slots: torch.Tensor
    lengths: torch.Tensor
    pages: torch.Tensor | None

    @classmethod
    def allocate(cls, config, shard, tokens, device, *, requests=1, buffers=None):
        """Size the sliding-window staging and the shared declaration examples.

        Query, key, value, attended, and reduction temporaries are allocated inside
        each forward and planned by the compiler, so only the window staging, whose
        lifetime crosses the staged-attention and cache-write calls, stays explicit.
        The declaration examples carry one row per token of the widest layer kind's
        geometry: the kernel and projections read their shapes from them at
        preparation, and every layer and graph views its own prefix, so a rank
        holds one copy of each shape instead of one per layer per graph.
        """
        geometries = [config.attention(i) for i in range(config.layers)]
        if len({(a.heads, a.key_dim, a.value_dim) for a in geometries}) != 1:
            raise ValueError("MiMo attention scratch requires matching query head counts and head dimensions")
        geometry = geometries[0]
        kv_heads = max(a.local(shard)[1] for a in geometries)
        heads = geometry.local(shard)[0]
        def zeros(*shape, dtype=torch.bfloat16):
            return (torch.zeros(shape, dtype=dtype, device=device) if buffers is None
                    else buffers.zeros(shape, dtype))
        window = max(a.window for a in geometries)
        pages = max((tokens + max(window, 0) + PAGE_TOKENS - 1) // PAGE_TOKENS,
                    requests * ((max(window, 0) + 8 + PAGE_TOKENS - 1) // PAGE_TOKENS))
        # The cache-write slots are per token (one destination row per projected
        # token, absent rows marked -1) and the kernel lengths are per request;
        # their declaration examples carry the widest token count and request
        # count. The staged and record rows are cache-write sources, so their
        # declaration examples are bfloat16 like the forwards' projected rows and
        # the writers' priming runs warm the bfloat16-to-fp8 conversion the
        # runtime actually executes. Windowed layers write circular pages through
        # an arange page table whose width is the prepared staging page count;
        # full layers pass the request's own per-call table, so no pages example
        # exists there.
        rows = max(requests, 1)
        return cls(zeros(pages, PAGE_TOKENS, kv_heads, geometry.key_dim, dtype=torch.float8_e4m3fn),
                   zeros(pages, PAGE_TOKENS, kv_heads, geometry.value_dim, dtype=torch.float8_e4m3fn),
                   zeros(tokens, heads, geometry.key_dim),
                   zeros(tokens, heads, geometry.value_dim),
                   zeros(tokens, config.text["hidden_size"]),
                   zeros(tokens, config.text["hidden_size"]),
                   zeros(tokens, kv_heads, geometry.key_dim),
                   zeros(tokens, kv_heads, geometry.value_dim),
                   zeros(tokens, kv_heads, geometry.key_dim),
                   zeros(tokens, kv_heads, geometry.value_dim),
                   zeros(tokens, dtype=torch.int64).fill_(-1),
                   zeros(rows, dtype=torch.int32),
                   zeros(pages, dtype=torch.int32) if pages else None)

    def for_kv_heads(self, kv_heads):
        """View the window staging at one layer's local head count over the leading bytes of each buffer.

        Layers run serially on one stream, so a narrower layer reuses the wider layer's storage.
        """
        if not 0 < kv_heads <= self.window_key.shape[2]:
            raise ValueError("a layer's KV heads must fit the allocated attention scratch")

        def narrow(tensor, *leading):
            count = math.prod(leading) * kv_heads * tensor.shape[-1]
            return tensor.flatten()[:count].view(*leading, kv_heads, tensor.shape[-1])

        return replace(self, window_key=narrow(self.window_key, *self.window_key.shape[:2]),
                       window_value=narrow(self.window_value, *self.window_value.shape[:2]))


def stage_window(history, values, output, row, start, length):
    """Linearize a circular prefix and append a single request's prefill chunk."""
    window = history.shape[1]
    indices = torch.arange(output.shape[0] * output.shape[1], device=values.device)
    prefix = start.clamp(max=window)
    previous = history[row.expand_as(indices), (start - prefix + indices).remainder(window)].to(values.dtype)
    current = values[(indices - prefix).clamp(0, values.shape[0] - 1)]
    valid = indices < prefix + length
    staged = torch.where(valid[:, None, None],
        torch.where((indices < prefix)[:, None, None], previous, current), 0)
    if output.dtype == torch.float8_e4m3fn:
        staged = staged.clamp(-448, 448)
    output.view(-1, *values.shape[1:]).copy_(staged)


def partial_rotary(values, positions, inverse):
    dimension = inverse.numel() * 2
    frequencies = positions.clamp_min(0).float()[:, None] * inverse[None]
    angles = torch.cat((frequencies, frequencies), -1)
    cos, sin = angles.cos().bfloat16(), angles.sin().bfloat16()
    rotary, tail = values.split((dimension, values.shape[-1] - dimension), -1)
    left, right = rotary.chunk(2, -1)
    return torch.cat((rotary * cos[:, None] + torch.cat((-right, left), -1) * sin[:, None], tail), -1)


def narrow_rows(tensor, tokens, kv_heads):
    """View a shared example's leading tokens and heads as one contiguous block."""
    count = tokens * kv_heads * tensor.shape[-1]
    return tensor.flatten()[:count].view(tokens, kv_heads, tensor.shape[-1])


class PreparedAttention(torch.nn.Module):
    def __init__(self, layer, weights, config, shard, source, scratch, metadata, pool, *, mode,
                 runtime, coordinator, session, name, workspace, reduce_output=True):
        super().__init__()
        self.geometry = config.attention(layer)
        self.heads, self.kv_heads = self.geometry.local(shard)
        scratch = self.scratch = scratch.for_kv_heads(self.kv_heads)
        if mode not in ("prefill", "decode", "verify"):
            raise ValueError(f"unsupported MiMo attention mode: {mode}")
        self.mode, self.pool, self.layer = mode, pool, layer
        self.chunks = config.qkv_chunks(layer, shard)
        self.tokens = source.shape[0]
        # Declaration examples: the kernel and projections read their shapes from
        # these shared tensors at preparation, and every forward allocates its own
        # temporaries with the same shapes. One rank holds one copy of each shape
        # instead of one per layer per graph, and every layer views its prefix.
        # They retain no per-forward values.
        self.projection = BlockFP8Projection(source, weights.qkv, session=session, name=name + ".qkv")
        attended = scratch.kernel_output[:self.tokens]
        partial = scratch.partial[:self.tokens]
        if isinstance(weights.output, BlockFP8Weight):
            self.output_projection = BlockFP8Projection(attended.flatten(1), weights.output, partial,
                                                        session=session, name=name + ".output")
        else:
            self.output_projection = UnquantizedProjection(attended.flatten(1), weights.output, partial,
                                                           session=session, name=name + ".output")
        reduced = scratch.reduced[:self.tokens]
        self.reduction = (PreparedAllReduce(partial, reduced, runtime=runtime,
                                            coordinator=coordinator, session=session, name=name + ".reduce")
                          if reduce_output else None)
        geometry = self.geometry
        # The rotary table is static across every call; persistent backing keeps
        # it out of the transient pool's retained segments.
        self.inverse = persistent_copy(1.0 / (geometry.theta ** (torch.arange(0, geometry.rotary_dim, 2,
                                   dtype=torch.float32, device=source.device) / geometry.rotary_dim)))
        self.value_scale = config.text.get("attention_value_scale")
        self.key_cache, self.value_cache = pool.cache(layer, "key"), pool.cache(layer, "value")
        self.commit_writer = None
        window = -1
        pages = None
        if geometry.window > 0:
            if mode in ("prefill", "verify"):
                key, value = scratch.window_key, scratch.window_value
                rows = metadata.lengths.numel()
                if mode == "verify":
                    width = metadata.max_query_tokens
                    staging_pages = (geometry.window + width + PAGE_TOKENS - 1) // PAGE_TOKENS
                    key, value = key[:rows * staging_pages], value[:rows * staging_pages]
                    # Declaration examples for the commit writer's row geometry;
                    # the commit writes the invocation's record rows per call. The
                    # priming slots cover the record rows: one entry per token.
                    record_key = narrow_rows(scratch.record_key, self.tokens, self.kv_heads)
                    record_value = narrow_rows(scratch.record_value, self.tokens, self.kv_heads)
                    self.commit_writer = PreparedPagedKVWriter(record_key, record_value,
                        self.key_cache, self.value_cache, scratch.slots[:self.tokens],
                        session=session, name=name + ".commit").functional()
                self.staged_key, self.staged_value = key, value
                # Declaration example for the windowed page table: one staged
                # page per column, grouped by request. Verification slices each
                # request's window plus its draft width; prefill stages one
                # request's whole window.
                if scratch.pages is not None:
                    staging_pages = key.shape[0] // rows
                    pages = scratch.pages[:rows * staging_pages].view(rows, staging_pages)
                window = geometry.window - 1
            else:
                key, value = self.key_cache, self.value_cache
                if scratch.pages is not None:
                    pages = scratch.pages[:metadata.lengths.numel()].view(metadata.lengths.numel(), 1)
        else:
            key, value = self.key_cache, self.value_cache
            # The kernel's declaration binds one page table's shape; every forward
            # supplies its own per-request table through the functional unbinding.
            pages = metadata.page_table
        self.writer = None
        self.fused_writer = None
        if geometry.window < 0 or mode == "decode":
            # Declaration examples carry the projected rows' geometry: one row per
            # token with the layer's local KV heads and head dimensions. The staged
            # rows and their cache-write slots are per-call operands; the writer
            # retains only its cache bindings and prepared plan.
            staged_key = narrow_rows(scratch.staged_key, self.tokens, self.kv_heads)
            staged_value = narrow_rows(scratch.staged_value, self.tokens, self.kv_heads)
            max_pos = int(
                getattr(
                    config,
                    "context",
                    config.text.get("max_position_embeddings", 0),
                )
            )
            if (
                self.value_scale is None
                and max_pos > 0
                and supports_fused_rope_fp8_kv_write(
                    source.device,
                    num_q_heads=int(self.heads),
                    num_kv_heads=int(self.kv_heads),
                    head_dim_k=int(geometry.key_dim),
                    head_dim_v=int(geometry.value_dim),
                    page_size=int(self.key_cache.shape[1]),
                    rotary_dim=int(geometry.rotary_dim),
                    rope_style="neox",
                    kv_dtype=self.key_cache.dtype,
                )
            ):
                q_ex = scratch.query[:self.tokens]
                cos_sin_cache = build_rope_cos_sin_cache(self.inverse, max_pos)
                self.fused_writer = PreparedFusedRoPEFP8KVWriter(
                    q_ex,
                    staged_key,
                    staged_value,
                    self.key_cache,
                    self.value_cache,
                    scratch.slots[:metadata.positions.numel()],
                    session=session,
                    name=name + ".fused_rope_kv_write",
                    q_out=q_ex,
                    cos_sin_cache=cos_sin_cache,
                    positions=metadata.positions,
                    rotary_dim=int(geometry.rotary_dim),
                    rope_style="neox",
                ).functional()
            else:
                self.writer = PreparedPagedKVWriter(staged_key, staged_value, self.key_cache, self.value_cache,
                                                    scratch.slots[:metadata.positions.numel()],
                                                    session=session, name=name + ".cache_write").functional()
        if geometry.window > 0:
            tuning_page_count = (key.shape[0] if mode in ("prefill", "verify") else
                                 int(pool.memory_capacity[0].item()))
        else:
            tuning_page_count = int(pool.memory_capacity[1].item())
        query = scratch.query[:self.tokens, :self.heads]
        kernel_output = scratch.kernel_output[:self.tokens]
        self.attention = PreparedPagedAttention(query, key, value, pages, scratch.lengths[:metadata.lengths.numel()],
            metadata.query_start_loc, kernel_output, sink=weights.sink, mode=mode, window=window,
            tuning_page_count=tuning_page_count,
            width=1 if mode == "prefill" else metadata.max_query_tokens,
            session=session, workspace=workspace, name=name + ".attention")
        # Page tables and packed query offsets are per-call request metadata: every
        # forward supplies them from its own packed span, and the prepared bindings
        # keep only the declaration shapes.
        self.attention = self.attention.functional(session=session, page_table=None, cu_seqlens_q=None)

    def _rotary(self, values, cos, sin):
        rotary, tail = values.split((self.geometry.rotary_dim, values.shape[-1] - self.geometry.rotary_dim), -1)
        left, right = rotary.chunk(2, -1)
        rotated = torch.cat((-right, left), -1)
        return torch.cat((rotary * cos[:, None] + rotated * sin[:, None], tail), -1)

    def forward(self, hidden_states, metadata, **kwargs):
        s, m, a = self.scratch, metadata, self.geometry
        record = None
        tokens = hidden_states.shape[0]
        device = hidden_states.device
        projected = self.projection(hidden_states.reshape(-1, hidden_states.shape[-1]))
        chunks_q, chunks_k, chunks_v, offset = [], [], [], 0
        for chunk in self.chunks:
            q_end, k_end = offset + chunk.query_rows, offset + chunk.query_rows + chunk.key_rows
            chunks_q.append(projected[:, offset:q_end])
            chunks_k.append(projected[:, q_end:k_end])
            chunks_v.append(projected[:, k_end:k_end + chunk.value_rows])
            offset += chunk.padded_rows
        # Staging destinations are invocation-local values: the kernel and writers
        # take them per call, and only the prepared declarations retain shapes.
        slots = torch.full_like(m.positions, -1)
        lengths = torch.empty_like(m.lengths)
        if self.fused_writer is not None:
            q_raw = torch.cat(chunks_q, -1).view(tokens, self.heads, a.key_dim)
            k_raw = torch.cat(chunks_k, -1).view(tokens, self.kv_heads, a.key_dim)
            v_raw = torch.cat(chunks_v, -1).view(tokens, self.kv_heads, a.value_dim)
            if a.window < 0:
                columns = (m.positions.clamp_min(0) // PAGE_TOKENS).clamp(max=m.token_page_table.shape[1] - 1)
                rows = torch.arange(m.positions.numel(), device=m.positions.device)
                token_pages = m.token_page_table[rows, columns]
                slots.copy_(torch.where((m.positions >= 0) & (token_pages >= 0),
                    token_pages.long() * PAGE_TOKENS + m.positions.remainder(PAGE_TOKENS), -1))
                lengths.copy_((m.starts + m.lengths).int())
                pages, query_start_loc = m.page_table, m.query_start_loc
            else:
                pages = torch.empty((m.lengths.numel(), 1), dtype=torch.int32, device=device)
                pages[:, 0].copy_(m.state_rows)
                lengths.copy_((m.starts + m.lengths).clamp(max=a.window).int())
                slots.copy_(torch.where(m.positions >= 0,
                    m.state_rows[m.requests] * a.window + m.positions.remainder(a.window), -1))
                query_start_loc = m.query_start_loc
            query = self.fused_writer(q_raw, k_raw, v_raw, slots, m.positions)
        else:
            # Compiler-planned temporaries: their dependencies give Inductor the reuse
            # order, replacing the prepared scratch this layer copied into before.
            query = torch.empty((tokens, self.heads, a.key_dim), dtype=torch.bfloat16, device=device)
            key = torch.empty((tokens, self.kv_heads, a.key_dim), dtype=torch.bfloat16, device=device)
            value = torch.empty((tokens, self.kv_heads, a.value_dim), dtype=torch.bfloat16, device=device)
            cos, sin = self._angles(m)
            query.copy_(self._rotary(torch.cat(chunks_q, -1).view_as(query), cos, sin))
            key.copy_(self._rotary(torch.cat(chunks_k, -1).view_as(key), cos, sin))
            projected_value = torch.cat(chunks_v, -1).view_as(value)
            value.copy_(projected_value if self.value_scale is None else projected_value * self.value_scale)
            if a.window < 0:
                columns = (m.positions.clamp_min(0) // PAGE_TOKENS).clamp(max=m.token_page_table.shape[1] - 1)
                rows = torch.arange(m.positions.numel(), device=m.positions.device)
                token_pages = m.token_page_table[rows, columns]
                slots.copy_(torch.where((m.positions >= 0) & (token_pages >= 0),
                    token_pages.long() * PAGE_TOKENS + m.positions.remainder(PAGE_TOKENS), -1))
                lengths.copy_((m.starts + m.lengths).int())
                pages, query_start_loc = m.page_table, m.query_start_loc
            elif self.mode == "decode":
                pages = torch.empty((m.lengths.numel(), 1), dtype=torch.int32, device=device)
                pages[:, 0].copy_(m.state_rows)
                lengths.copy_((m.starts + m.lengths).clamp(max=a.window).int())
                slots.copy_(torch.where(m.positions >= 0,
                    m.state_rows[m.requests] * a.window + m.positions.remainder(a.window), -1))
                query_start_loc = m.query_start_loc
            elif self.mode == "prefill":
                row, start, length = m.state_rows[0], m.starts[0], m.lengths[0]
                stage_window(self.key_cache, key, s.window_key, row, start, length)
                stage_window(self.value_cache, value, s.window_value, row, start, length)
                lengths.copy_(m.starts.clamp(max=a.window).int() + m.lengths)
                count = s.window_key.shape[0]
                pages = torch.arange(count, dtype=torch.int32, device=device).view(1, -1)
                query_start_loc = m.query_start_loc
            else:
                # Verification stages into the bound staging rows: __init__ sliced
                # window_key to one staging page set per request and the kernel reads
                # that same buffer, so staging into the unbounded scratch would write
                # past the declared page table and stage many extra positions.
                stage_windows(self.key_cache, key, self.staged_key, m)
                stage_windows(self.value_cache, value, self.staged_value, m)
                lengths.copy_(m.starts.clamp(max=a.window).int() + m.lengths)
                rows = m.lengths.numel()
                staging = self.staged_key.shape[0] // rows
                pages = torch.arange(rows * staging, dtype=torch.int32, device=device).view(rows, staging)
                query_start_loc = m.query_start_loc
                # Verification records this layer's projected rows so accepting a
                # prefix can write them into the request's circular history.
                record = (key, value)
            if self.writer is not None:
                self.writer(key, value, slots)
        attended = self.attention(query, cache_seqlens=lengths, page_table=pages, cu_seqlens_q=query_start_loc)
        if a.window > 0 and self.mode == "prefill":
            commit_window(self.key_cache, key, m.state_rows[0], m.starts[0], m.lengths[0])
            commit_window(self.value_cache, value, m.state_rows[0], m.starts[0], m.lengths[0])
        partial = self.output_projection(attended.flatten(1))
        reduced = self.reduction(partial).view_as(hidden_states) if self.reduction is not None else partial
        return reduced, record

    def commit(self, counts, records, metadata):
        if self.commit_writer is not None:
            m, window = metadata, self.geometry.window
            key, value = records
            offset = m.positions - m.starts[m.requests]
            slots = torch.where((m.positions >= 0) & (offset < counts[m.requests]),
                m.state_rows[m.requests] * window + m.positions.remainder(window), -1)
            self.commit_writer(key, value, slots)

    def scratch_tensors(self):
        return ()

    def functional(self, *, session):
        """Return attention whose per-forward temporaries are invocation-local.

        The window staging and cache-write slots stay explicit: their lifetimes
        cross the staged-attention, cache-write, and commit calls within one
        forward. The scratch reference stays bound — the forward reads the
        shared window staging from it — and only the projections' outputs unbind
        to invocation-local values.
        """
        self.projection.functional(session=session)
        self.output_projection.functional(session=session)
        if self.reduction is not None:
            self.reduction.functional(session=session)
        return self

    release_outputs = functional

    def _angles(self, metadata):
        frequencies = metadata.positions.clamp_min(0).float()[:, None] * self.inverse[None]
        angles = torch.cat((frequencies, frequencies), -1)
        return angles.cos().bfloat16(), angles.sin().bfloat16()
