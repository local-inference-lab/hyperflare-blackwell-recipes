# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Muse-Glimmer gated GQA-16:1 attention (39 SWA-2048 RoPE + 13 Global NoPE, no post-attn head_norm)."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from hyperflare_recipes.components.collectives import PreparedAllReduce
from hyperflare_recipes.components.linear import prepare_projection
from hyperflare_recipes.components.paged_attention import PreparedPagedAttention, PreparedPagedKVWriter
from hyperflare_recipes.components.window_attention import commit_window, stage_windows
from ignition.preparation.persistent import persistent_copy

from .config import PAGE_TOKENS
from .pool import resolve_kv_dtype
from .model import norm
from .qk_norm_rope import (
    can_muse_glimmer_qk_norm_rope,
    muse_glimmer_qk_norm_rope_kv_scatter,
    muse_glimmer_qk_norm_rope_qkv,
    muse_glimmer_qk_norm_rope_window_scatter,
)


def projection_activation_mode(weight) -> str:
    """Use A16 for uncalibrated W4A16_NVFP4 weights and auto for MXFP8 / calibrated blockscaled weights."""
    from b12x.gemm.blockscaled import NVFP4LinearWeight

    if isinstance(weight, NVFP4LinearWeight) and weight.activation_global_scale is None:
        return "a16"
    return "auto"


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
    def allocate(
        cls,
        config,
        shard,
        tokens: int,
        device,
        *,
        requests: int = 1,
        kv_dtype: torch.dtype | str = torch.float8_e4m3fn,
        max_draft_tokens: int = 16,
        buffers=None,
    ) -> AttentionScratch:
        resolved_kv = resolve_kv_dtype(kv_dtype)
        geometries = [config.attention(i) for i in range(config.layers)]
        if len({(a.heads, a.kv_heads, a.key_dim, a.value_dim) for a in geometries}) != 1:
            raise ValueError("Muse-Glimmer attention scratch requires matching global and sliding head geometry")
        geometry = geometries[0]
        heads, kv_heads = geometry.local(shard)
        q_width = heads * geometry.key_dim
        kv_width = kv_heads * geometry.key_dim
        v_width = kv_heads * geometry.value_dim
        g_width = heads * geometry.value_dim

        def zeros(*shape, dtype=torch.bfloat16):
            return (
                torch.zeros(shape, dtype=dtype, device=device)
                if buffers is None
                else buffers.zeros(shape, dtype)
            )

        window = max(a.window for a in geometries)
        pages = max(
            (tokens + max(window, 0) + PAGE_TOKENS - 1) // PAGE_TOKENS,
            requests * ((max(window, 0) + max_draft_tokens + PAGE_TOKENS - 1) // PAGE_TOKENS),
        )
        return cls(
            projected=zeros(tokens, q_width + kv_width + v_width + g_width),
            query=zeros(tokens, heads, geometry.key_dim),
            key=zeros(tokens, kv_heads, geometry.key_dim),
            value=zeros(tokens, kv_heads, geometry.value_dim),
            attended=zeros(tokens, heads, geometry.value_dim),
            gated=zeros(tokens, heads, geometry.value_dim),
            partial=zeros(tokens, config.hidden),
            output=zeros(tokens, config.hidden),
            window_key=zeros(pages, PAGE_TOKENS, kv_heads, geometry.key_dim, dtype=resolved_kv),
            window_value=zeros(pages, PAGE_TOKENS, kv_heads, geometry.value_dim, dtype=resolved_kv),
        )

    def rows(self, tokens: int) -> AttentionScratch:
        return type(self)(
            *(
                getattr(self, name) if name.startswith("window_") else getattr(self, name)[:tokens]
                for name in self.__dataclass_fields__
            )
        )


class PreparedAttention(torch.nn.Module):
    """Gated attention with local rotary positions and global position-free layers."""

    def __init__(
        self,
        layer: int,
        weights,
        config,
        shard,
        source: torch.Tensor,
        scratch: AttentionScratch,
        metadata,
        pool,
        *,
        mode: str,
        runtime,
        coordinator,
        session,
        name: str,
        workspace,
        buffers=None,
    ) -> None:
        super().__init__()
        del buffers
        self.geometry = config.attention(layer)
        self.mode = mode
        self.layer = layer
        if mode not in ("prefill", "decode", "verify"):
            raise ValueError(f"unsupported Muse-Glimmer attention mode: {mode}")
        self.heads, self.kv_heads = self.geometry.local(shard)
        if mode in ("prefill", "verify") and self.geometry.window > 0:
            self.kv_dtype = pool.kv_dtype
        self._active_metadata = None
        self._active_records = None

        self.projection = prepare_projection(
            source,
            weights.qkv,
            scratch.projected,
            session=session,
            name=name + ".qkv_gate",
            workspace=workspace,
            activation_mode=projection_activation_mode(weights.qkv),
        ).functional(session=session)
        self.output_projection = prepare_projection(
            scratch.gated.flatten(1),
            weights.output,
            scratch.partial,
            session=session,
            name=name + ".o_proj",
            workspace=workspace,
            activation_mode=projection_activation_mode(weights.output),
        ).functional(session=session)
        self.reduction = (
            None
            if runtime is None
            else PreparedAllReduce(
                scratch.partial,
                scratch.output,
                runtime=runtime,
                coordinator=coordinator,
                session=session,
                name=name + ".reduce",
            ).functional(session=session)
        )
        geometry = self.geometry
        self.inverse = persistent_copy(
            1.0
            / (
                geometry.theta
                ** (
                    torch.arange(0, geometry.rotary_dim, 2, dtype=torch.float32, device=source.device)
                    / geometry.rotary_dim
                )
            )
            if geometry.rotary_dim
            else torch.empty(0, dtype=torch.float32, device=source.device)
        )
        self.rms_norm_eps = float(config.text["rms_norm_eps"])
        self.qk_norm = norm("rms", dimension=geometry.key_dim, eps=self.rms_norm_eps, with_scale=False)
        self.query_factor = float(config.text["qk_scale_factor"])
        self._use_fused_qk_norm_rope = (
            geometry.key_dim == geometry.value_dim
            and can_muse_glimmer_qk_norm_rope(
                scratch.projected,
                num_q_heads=self.heads,
                num_kv_heads=self.kv_heads,
                head_dim=geometry.key_dim,
                rotary_dim=geometry.rotary_dim,
            )
        )
        key_cache = pool.cache(layer, "key")
        value_cache = pool.cache(layer, "value")
        use_fp8_scales = pool.kv_dtype == torch.float8_e4m3fn
        self.k_scale = getattr(weights, "k_scale", None) if use_fp8_scales else None
        self.v_scale = getattr(weights, "v_scale", None) if use_fp8_scales else None
        if mode in ("prefill", "verify") and geometry.window > 0:
            self.key_cache = key_cache
            self.value_cache = value_cache
        self.commit_writer = None
        self.staged_pages = None
        self.staged_shape = None
        self.window_row_stride = 0
        self.window_columns = None
        lengths_example = torch.zeros_like(metadata.lengths)
        slots_example = torch.full_like(metadata.positions, -1)
        window = -1
        if geometry.window > 0:
            if mode in ("prefill", "verify"):
                key, value = scratch.window_key, scratch.window_value
                rows = metadata.lengths.numel()
                if mode == "verify":
                    pages = (geometry.window + metadata.max_query_tokens + PAGE_TOKENS - 1) // PAGE_TOKENS
                    key, value = key[: rows * pages], value[: rows * pages]
                    self.commit_writer = PreparedPagedKVWriter(
                        scratch.key,
                        scratch.value,
                        key_cache,
                        value_cache,
                        slots_example,
                        k_scale=self.k_scale,
                        v_scale=self.v_scale,
                        session=session,
                        name=name + ".commit",
                    ).functional()
                self.staged_shape = tuple(key.shape)
                self.staged_pages = persistent_copy(
                    torch.arange(key.shape[0], dtype=torch.int32, device=source.device).view(rows, -1)
                )
                pages_example = self.staged_pages
                window = geometry.window - 1
            else:
                key = pool.window_pages(layer, "key")
                value = pool.window_pages(layer, "value")
                self.window_row_stride = pool.window_page_stride(layer)
                self.window_columns = persistent_copy(
                    torch.arange(
                        geometry.window // PAGE_TOKENS,
                        dtype=torch.int32,
                        device=source.device,
                    )
                )
                pages_example = torch.zeros(
                    (metadata.lengths.numel(), self.window_columns.numel()),
                    dtype=torch.int32,
                    device=source.device,
                )
        else:
            key, value, pages_example = key_cache, value_cache, metadata.page_table
        self.scatter_key_cache = None
        self.scatter_value_cache = None
        self.scatter_backing = None
        self.scatter_k_offset = 0
        self.scatter_v_offset = 0
        self.writer = None
        if geometry.window < 0:
            self.scatter_key_cache = key
            self.scatter_value_cache = value
        elif mode == "decode":
            self.scatter_backing = pool.reserved_backing.view(pool.kv_dtype)
            self.scatter_k_offset = pool.layout.region(f"layer{layer}.key").offset // pool.kv_dtype.itemsize
            self.scatter_v_offset = pool.layout.region(f"layer{layer}.value").offset // pool.kv_dtype.itemsize
        if (geometry.window < 0 or mode == "decode") and not self._use_fused_qk_norm_rope:
            self.writer = PreparedPagedKVWriter(
                scratch.key,
                scratch.value,
                key,
                value,
                slots_example,
                k_scale=self.k_scale,
                v_scale=self.v_scale,
                session=session,
                name=name + ".cache_write",
            ).functional()
        if geometry.window > 0:
            tuning_page_count = (
                key.shape[0]
                if mode in ("prefill", "verify")
                else (int(pool.memory_capacity[0].item()) - 1) * self.window_row_stride
                + geometry.window // PAGE_TOKENS
            )
        else:
            tuning_page_count = int(pool.memory_capacity[1].item())
        self.attention = PreparedPagedAttention(
            scratch.query,
            key,
            value,
            pages_example,
            lengths_example,
            metadata.query_start_loc,
            scratch.attended,
            mode=mode,
            window=window,
            k_descale=self.k_scale,
            v_descale=self.v_scale,
            tuning_page_count=tuning_page_count,
            width=1 if mode == "prefill" else metadata.max_query_tokens,
            session=session,
            workspace=workspace,
            name=name + ".attention",
        ).functional(
            session=session,
            k_cache=None if (geometry.window > 0 and mode in ("prefill", "verify")) else key,
            v_cache=None if (geometry.window > 0 and mode in ("prefill", "verify")) else value,
            cache_seqlens=None,
            page_table=None,
            cu_seqlens_q=None,
        )

    def _rotary(self, values: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        rotary, tail = values.split(
            (self.geometry.rotary_dim, values.shape[-1] - self.geometry.rotary_dim), -1
        )
        left, right = rotary.chunk(2, -1)
        rotated = torch.cat((-right, left), -1)
        return torch.cat((rotary * cos[:, None] + rotated * sin[:, None], tail), -1)

    def _attend_from_qkvg(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        gate: torch.Tensor,
        tokens: int,
        device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        m = self._active_metadata
        a = self.geometry
        q3 = q.view(tokens, self.heads, a.key_dim)
        k3 = k.view(tokens, self.kv_heads, a.key_dim)
        v = v.view(tokens, self.kv_heads, a.value_dim).contiguous()
        q = self.qk_norm(q3) * self.query_factor
        k = self.qk_norm(k3)
        if a.rotary_dim:
            frequencies = m.positions.clamp_min(0).float()[:, None] * self.inverse[None]
            angles = torch.cat((frequencies, frequencies), -1)
            cos, sin = angles.cos().bfloat16(), angles.sin().bfloat16()
            q, k = self._rotary(q, cos, sin), self._rotary(k, cos, sin)
        q = q.contiguous()
        k = k.contiguous()

        k_cache = v_cache = None
        if a.window < 0:
            columns = (m.positions.clamp_min(0) // PAGE_TOKENS).clamp(max=m.token_page_table.shape[1] - 1)
            rows = torch.arange(m.positions.numel(), device=m.positions.device)
            pages_tok = m.token_page_table[rows, columns]
            slots = torch.where(
                m.positions >= 0,
                pages_tok.long() * PAGE_TOKENS + m.positions.remainder(PAGE_TOKENS),
                -1,
            )
            lengths = torch.where(m.lengths > 0, m.starts + m.lengths, 0).int()
            pages = m.page_table
            self.writer(k, v, slots)
        elif self.mode == "decode":
            pages = (m.state_rows[:, None] * self.window_row_stride + self.window_columns[None]).int()
            lengths = torch.where(m.lengths > 0, m.starts + m.lengths, 0).clamp(max=a.window).int()
            slots = torch.where(
                m.positions >= 0,
                m.state_rows[m.requests] * self.window_row_stride * PAGE_TOKENS
                + m.positions.remainder(a.window),
                -1,
            )
            self.writer(k, v, slots)
        elif self.mode == "prefill":
            k_cache = torch.empty(self.staged_shape, dtype=self.kv_dtype, device=device)
            v_cache = torch.empty(self.staged_shape, dtype=self.kv_dtype, device=device)
            stage_windows(self.key_cache, k, k_cache, m, scale=self.k_scale)
            stage_windows(self.value_cache, v, v_cache, m, scale=self.v_scale)
            lengths = torch.where(m.lengths > 0, m.starts.clamp(max=a.window) + m.lengths, 0).int()
            pages = self.staged_pages
        else:
            k_cache = torch.empty(self.staged_shape, dtype=self.kv_dtype, device=device)
            v_cache = torch.empty(self.staged_shape, dtype=self.kv_dtype, device=device)
            stage_windows(self.key_cache, k, k_cache, m, scale=self.k_scale)
            stage_windows(self.value_cache, v, v_cache, m, scale=self.v_scale)
            lengths = torch.where(m.lengths > 0, m.starts.clamp(max=a.window) + m.lengths, 0).int()
            pages = self.staged_pages
            if self._active_records is not None:
                self._active_records.append((k, v))

        attended = self.attention(
            q,
            k_cache=k_cache,
            v_cache=v_cache,
            cache_seqlens=lengths,
            page_table=pages,
            cu_seqlens_q=m.query_start_loc,
        )
        if a.window > 0 and self.mode == "prefill":
            commit_window(self.key_cache, k, m.state_rows[0], m.starts[0], m.lengths[0], scale=self.k_scale)
            commit_window(self.value_cache, v, m.state_rows[0], m.starts[0], m.lengths[0], scale=self.v_scale)
        return attended, gate

    def _attend_from_projected(
        self,
        projected: torch.Tensor,
        tokens: int,
        device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        m = self._active_metadata
        a = self.geometry
        q_width = self.heads * a.key_dim
        gate_offset = q_width + 2 * self.kv_heads * a.key_dim
        gate = projected[:, gate_offset : gate_offset + q_width]
        inv_freq = self.inverse if a.rotary_dim else None

        k_cache = v_cache = None
        if a.window < 0:
            q = muse_glimmer_qk_norm_rope_kv_scatter(
                projected,
                num_q_heads=self.heads,
                num_kv_heads=self.kv_heads,
                head_dim=a.key_dim,
                eps=self.rms_norm_eps,
                query_factor=self.query_factor,
                positions=m.positions,
                inv_freq=inv_freq,
                k_cache=self.scatter_key_cache,
                v_cache=self.scatter_value_cache,
                k_scale=self.k_scale,
                v_scale=self.v_scale,
                token_page_table=m.token_page_table,
            )
            lengths = torch.where(m.lengths > 0, m.starts + m.lengths, 0).int()
            pages = m.page_table
        elif self.mode == "decode":
            q = muse_glimmer_qk_norm_rope_window_scatter(
                projected,
                num_q_heads=self.heads,
                num_kv_heads=self.kv_heads,
                head_dim=a.key_dim,
                eps=self.rms_norm_eps,
                query_factor=self.query_factor,
                positions=m.positions,
                inv_freq=inv_freq,
                backing=self.scatter_backing,
                k_elem_offset=self.scatter_k_offset,
                v_elem_offset=self.scatter_v_offset,
                k_scale=self.k_scale,
                v_scale=self.v_scale,
                requests=m.requests,
                state_rows=m.state_rows,
                window=a.window,
            )
            pages = (m.state_rows[:, None] * self.window_row_stride + self.window_columns[None]).int()
            lengths = torch.where(m.lengths > 0, m.starts + m.lengths, 0).clamp(max=a.window).int()
        else:
            q, k, v = muse_glimmer_qk_norm_rope_qkv(
                projected,
                num_q_heads=self.heads,
                num_kv_heads=self.kv_heads,
                head_dim=a.key_dim,
                eps=self.rms_norm_eps,
                query_factor=self.query_factor,
                positions=m.positions,
                inv_freq=inv_freq,
            )
            k_cache = torch.empty(self.staged_shape, dtype=self.kv_dtype, device=device)
            v_cache = torch.empty(self.staged_shape, dtype=self.kv_dtype, device=device)
            stage_windows(self.key_cache, k, k_cache, m, scale=self.k_scale)
            stage_windows(self.value_cache, v, v_cache, m, scale=self.v_scale)
            lengths = torch.where(m.lengths > 0, m.starts.clamp(max=a.window) + m.lengths, 0).int()
            pages = self.staged_pages
            if self.mode != "prefill" and self._active_records is not None:
                self._active_records.append((k, v))

        attended = self.attention(
            q,
            k_cache=k_cache,
            v_cache=v_cache,
            cache_seqlens=lengths,
            page_table=pages,
            cu_seqlens_q=m.query_start_loc,
        )
        if a.window > 0 and self.mode == "prefill":
            commit_window(self.key_cache, k, m.state_rows[0], m.starts[0], m.lengths[0], scale=self.k_scale)
            commit_window(self.value_cache, v, m.state_rows[0], m.starts[0], m.lengths[0], scale=self.v_scale)
        return attended, gate

    def _forward_gated(self, hidden_states: torch.Tensor) -> torch.Tensor:
        m = self._active_metadata
        if m is None:
            raise RuntimeError("Muse-Glimmer PreparedAttention requires active metadata during forward")
        a = self.geometry
        flat = hidden_states.reshape(-1, hidden_states.shape[-1])
        tokens = flat.shape[0]
        projected = self.projection(flat)
        if self._use_fused_qk_norm_rope:
            attended, gate = self._attend_from_projected(
                projected if projected.stride(1) == 1 else projected.contiguous(),
                tokens,
                flat.device,
            )
        else:
            q, k, v, gate = projected.split(
                (
                    self.heads * a.key_dim,
                    self.kv_heads * a.key_dim,
                    self.kv_heads * a.value_dim,
                    self.heads * a.value_dim,
                ),
                -1,
            )
            attended, gate = self._attend_from_qkvg(q, k, v, gate, tokens, flat.device)
        # Muse-Glimmer applies sigmoid gating directly to attended output (no post-attention head_norm).
        return (attended * torch.sigmoid(gate.view_as(attended))).flatten(1).contiguous()

    def forward(self, hidden_states: torch.Tensor, **kwargs):
        del kwargs
        gated = self._forward_gated(hidden_states)
        out = self.output_projection(gated)
        if self.reduction is not None:
            out = self.reduction(out)
        return out.view_as(hidden_states), None

    def commit(self, counts: torch.Tensor, record, metadata=None) -> None:
        if self.commit_writer is not None and record is not None:
            m = metadata
            window = self.geometry.window
            k, v = record
            offset = m.positions - m.starts[m.requests]
            slots = torch.where(
                (m.positions >= 0) & (offset >= 0) & (offset < counts[m.requests]),
                m.state_rows[m.requests] * window + m.positions.remainder(window),
                -1,
            )
            self.commit_writer(k, v, slots)

    def scratch_tensors(self):
        return ()
