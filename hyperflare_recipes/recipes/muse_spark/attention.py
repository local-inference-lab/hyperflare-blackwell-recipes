# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Normalized gated attention with paged FP8 and accepted circular histories."""

from dataclasses import dataclass

import torch

from hyperflare_recipes.components.collectives import PreparedAllReduce
from hyperflare_recipes.components.linear import UnquantizedProjection
from hyperflare_recipes.components.paged_attention import PreparedPagedAttention, PreparedPagedKVWriter
from hyperflare_recipes.components.window_attention import stage_windows, commit_window
from ignition.preparation.persistent import persistent_copy

from .pool import KV_DTYPE, PAGE_TOKENS


@dataclass(frozen=True)
class AttentionScratch:
    projected: torch.Tensor
    query: torch.Tensor
    key: torch.Tensor
    value: torch.Tensor
    attended: torch.Tensor
    gated: torch.Tensor
    partial: torch.Tensor
    output: torch.Tensor
    window_key: torch.Tensor
    window_value: torch.Tensor

    @classmethod
    def allocate(cls, config, shard, tokens, device, *, requests=1):
        geometries = [config.attention(i) for i in range(config.layers)]
        if len({(a.heads, a.kv_heads, a.key_dim, a.value_dim) for a in geometries}) != 1:
            raise ValueError("Muse Spark attention scratch requires matching global and sliding head geometry")
        geometry = geometries[0]
        heads, kv_heads = geometry.local(shard)
        width = (heads + kv_heads) * geometry.key_dim + (kv_heads + heads) * geometry.value_dim

        def zeros(*shape, dtype=torch.bfloat16):
            return torch.zeros(shape, dtype=dtype, device=device)

        windows = [a.window for a in geometries if a.window > 0]
        if windows:
            step = (tokens + requests - 1) // requests
            pages = requests * ((max(windows) + step + PAGE_TOKENS - 1) // PAGE_TOKENS)
        else:
            pages = 1
        return cls(
            zeros(tokens, width), zeros(tokens, heads, geometry.key_dim),
            zeros(tokens, kv_heads, geometry.key_dim), zeros(tokens, kv_heads, geometry.value_dim),
            zeros(tokens, heads, geometry.value_dim), zeros(tokens, heads, geometry.value_dim),
            zeros(tokens, config.text["hidden_size"]), zeros(tokens, config.text["hidden_size"]),
            zeros(pages, PAGE_TOKENS, kv_heads, geometry.key_dim, dtype=KV_DTYPE),
            zeros(pages, PAGE_TOKENS, kv_heads, geometry.value_dim, dtype=KV_DTYPE),
        )

    def rows(self, tokens):
        return type(self)(*(getattr(self, name) if name.startswith("window_") else getattr(self, name)[:tokens]
                            for name in self.__dataclass_fields__))


def head_norm(values, eps):
    value = values.float()
    return (value * torch.pow(value.square().mean(-1, keepdim=True) + eps, -0.5)).to(values.dtype)


class PreparedAttention(torch.nn.Module):
    def __init__(self, layer, weights, config, shard, source, scratch, metadata, pool, *, mode,
                 runtime, coordinator, session, name, workspace):
        super().__init__()
        self.geometry = config.attention(layer)
        if mode not in ("prefill", "decode", "verify"):
            raise ValueError(f"unsupported Muse Spark attention mode: {mode}")
        self.mode, self.pool, self.layer = mode, pool, layer
        self.heads, self.kv_heads = scratch.query.shape[1], scratch.key.shape[1]
        self.query_shape = tuple(scratch.query.shape)
        self.key_shape = tuple(scratch.key.shape)
        self.value_shape = tuple(scratch.value.shape)
        self.gated_shape = tuple(scratch.gated.shape)
        self.projection = UnquantizedProjection(
            source, weights.qkv, scratch.projected, session=session, name=name + ".qkv_gate"
        ).functional(session=session)
        self.output_projection = UnquantizedProjection(
            scratch.gated.flatten(1), weights.output, scratch.partial, session=session, name=name + ".output"
        ).functional(session=session)
        self.reduction = PreparedAllReduce(
            scratch.partial, scratch.output, runtime=runtime,
            coordinator=coordinator, session=session, name=name + ".reduce"
        ).functional(session=session)
        geometry = self.geometry
        self.inverse = persistent_copy(
            1.0 / (geometry.theta ** (torch.arange(0, geometry.rotary_dim, 2,
                dtype=torch.float32, device=source.device) / geometry.rotary_dim))
            if geometry.rotary_dim else torch.empty(0, dtype=torch.float32, device=source.device)
        )
        self.eps = config.text["rms_norm_eps"]
        self.query_factor = config.text["qk_scale_factor"]
        lengths = torch.zeros_like(metadata.lengths)
        slots = torch.full_like(metadata.positions, -1)
        self.key_cache, self.value_cache = pool.cache(layer, "key"), pool.cache(layer, "value")
        self.commit_writer = None
        self.staged_key_shape = self.staged_key_dtype = None
        self.staged_value_shape = self.staged_value_dtype = None
        window = -1
        if geometry.window > 0:
            if mode in ("prefill", "verify"):
                key, value = scratch.window_key, scratch.window_value
                rows = metadata.lengths.numel()
                step_tokens = source.shape[0] if mode == "prefill" else metadata.max_query_tokens
                pages_per_row = (geometry.window + step_tokens + PAGE_TOKENS - 1) // PAGE_TOKENS
                if rows * pages_per_row > key.shape[0]:
                    raise ValueError("Muse Spark window staging scratch does not cover requested rows and pages")
                key, value = key[:rows * pages_per_row], value[:rows * pages_per_row]
                if mode == "verify":
                    self.commit_writer = PreparedPagedKVWriter(
                        scratch.key, scratch.value, self.key_cache, self.value_cache, slots,
                        session=session, name=name + ".commit"
                    ).functional()
                self.staged_key_shape, self.staged_key_dtype = tuple(key.shape), key.dtype
                self.staged_value_shape, self.staged_value_dtype = tuple(value.shape), value.dtype
                pages = torch.arange(key.shape[0], dtype=torch.int32, device=source.device).view(rows, -1)
                window = geometry.window - 1
            else:
                key, value = pool.window_pages(layer, "key"), pool.window_pages(layer, "value")
                self.window_row_stride = pool.window_page_stride(layer)
                self.window_columns = persistent_copy(
                    torch.arange(geometry.window // PAGE_TOKENS, dtype=torch.int32, device=source.device)
                )
                pages = torch.zeros((metadata.lengths.numel(), self.window_columns.numel()),
                    dtype=torch.int32, device=source.device)
        else:
            key, value, pages = self.key_cache, self.value_cache, metadata.page_table
        self.writer = None
        if geometry.window < 0 or mode == "decode":
            self.writer = PreparedPagedKVWriter(
                scratch.key, scratch.value, self.key_cache, self.value_cache, slots,
                session=session, name=name + ".cache_write"
            ).functional()
        if geometry.window > 0:
            tuning_page_count = (
                key.shape[0] if mode in ("prefill", "verify") else
                (int(pool.memory_capacity[0].item()) - 1) * self.window_row_stride + geometry.window // PAGE_TOKENS
            )
        else:
            tuning_page_count = int(pool.memory_capacity[1].item())
        unbind_kv = geometry.window > 0 and mode in ("prefill", "verify")
        extra_unbind = dict(k_cache=None, v_cache=None) if unbind_kv else {}
        self.attention = PreparedPagedAttention(
            scratch.query, key, value, pages, lengths,
            metadata.query_start_loc, scratch.attended, mode=mode, window=window,
            tuning_page_count=tuning_page_count,
            width=1 if mode == "prefill" else metadata.max_query_tokens,
            session=session, workspace=workspace, name=name + ".attention"
        ).functional(session=session, cache_seqlens=None, page_table=None, cu_seqlens_q=None, **extra_unbind)

    def _rotary(self, values, cos, sin):
        rotary, tail = values.split((self.geometry.rotary_dim, values.shape[-1] - self.geometry.rotary_dim), -1)
        left, right = rotary.chunk(2, -1)
        rotated = torch.cat((-right, left), -1)
        return torch.cat((rotary * cos[:, None] + rotated * sin[:, None], tail), -1)

    def forward(self, hidden_states, metadata, **kwargs):
        del kwargs
        m, a = metadata, self.geometry
        device = hidden_states.device
        record = None
        projected = self.projection(hidden_states.reshape(-1, hidden_states.shape[-1]))
        q, k, v, gate = projected.split(
            (self.heads * a.key_dim, self.kv_heads * a.key_dim,
             self.kv_heads * a.value_dim, self.heads * a.value_dim), -1
        )
        q = head_norm(q.view(self.query_shape), self.eps) * self.query_factor
        k = head_norm(k.view(self.key_shape), self.eps)
        if a.rotary_dim:
            frequencies = m.positions.clamp_min(0).float()[:, None] * self.inverse[None]
            angles = torch.cat((frequencies, frequencies), -1)
            cos, sin = angles.cos().bfloat16(), angles.sin().bfloat16()
            q, k = self._rotary(q, cos, sin), self._rotary(k, cos, sin)
        q = q.contiguous()
        k = k.contiguous()
        v = v.view(self.value_shape).contiguous()
        slots = None
        staged_key = staged_value = None
        if a.window < 0:
            columns = (m.positions.clamp_min(0) // PAGE_TOKENS).clamp(max=m.token_page_table.shape[1] - 1)
            rows = torch.arange(m.positions.numel(), device=m.positions.device)
            token_pages = m.token_page_table[rows, columns]
            slots = torch.where(
                m.positions >= 0,
                token_pages.long() * PAGE_TOKENS + m.positions.remainder(PAGE_TOKENS), -1,
            )
            lengths = (m.starts + m.lengths).int()
            pages = m.page_table
        elif self.mode == "decode":
            pages = (m.state_rows[:, None] * self.window_row_stride + self.window_columns[None]).to(torch.int32)
            lengths = (m.starts + m.lengths).clamp(max=a.window).int()
            slots = torch.where(
                m.positions >= 0,
                m.state_rows[m.requests] * a.window + m.positions.remainder(a.window), -1,
            )
        else:
            staged_key = torch.empty(self.staged_key_shape, dtype=self.staged_key_dtype, device=device)
            staged_value = torch.empty(self.staged_value_shape, dtype=self.staged_value_dtype, device=device)
            stage_windows(self.key_cache, k, staged_key, m)
            stage_windows(self.value_cache, v, staged_value, m)
            lengths = m.starts.clamp(max=a.window).int() + m.lengths
            rows = m.lengths.numel()
            pages = torch.arange(staged_key.shape[0], dtype=torch.int32, device=device).view(rows, -1)
            if self.mode == "verify":
                record = (k, v)
        if self.writer is not None:
            self.writer(k, v, slots)
        if staged_key is not None:
            attended = self.attention(
                q, k_cache=staged_key, v_cache=staged_value,
                cache_seqlens=lengths, page_table=pages, cu_seqlens_q=m.query_start_loc,
            )
        else:
            attended = self.attention(
                q, cache_seqlens=lengths, page_table=pages, cu_seqlens_q=m.query_start_loc,
            )
        if a.window > 0 and self.mode == "prefill":
            commit_window(self.key_cache, k, m.state_rows[0], m.starts[0], m.lengths[0])
            commit_window(self.value_cache, v, m.state_rows[0], m.starts[0], m.lengths[0])
        gated = (head_norm(attended, self.eps) * torch.sigmoid(gate.view(self.gated_shape))).contiguous()
        partial = self.output_projection(gated.flatten(1))
        return self.reduction(partial).view_as(hidden_states), record

    def commit(self, counts, records, metadata):
        if self.commit_writer is not None:
            m, window = metadata, self.geometry.window
            key, value = records
            offset = m.positions - m.starts[m.requests]
            slots = torch.where(
                (m.positions >= 0) & (offset >= 0) & (offset < counts[m.requests]),
                m.state_rows[m.requests] * window + m.positions.remainder(window), -1,
            )
            self.commit_writer(key, value, slots)

    def scratch_tensors(self):
        return ()
