# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Muse-Glimmer gated GQA-16:1 attention (39 SWA-2048 RoPE + 13 Global NoPE, no post-attn head_norm)."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from hyperflare_recipes.components.collectives import PreparedAllReduce
from hyperflare_recipes.components.linear import prepare_projection
from hyperflare_recipes.components.muse_glimmer_kernels import (
    is_muse_glimmer_kernels_supported,
    op_exl3_kv_pair_2stage_into,
    op_exl3_kv_pair_bf16_into,
    op_exl3_sigmoid_gate_pre_had128,
    op_muse_head_norm_rope_qk,
)
from hyperflare_recipes.components.paged_attention import PreparedPagedAttention, PreparedPagedKVWriter
from hyperflare_recipes.components.trellis_linear import PreparedTrellisProjection
from hyperflare_recipes.components.window_attention import commit_window, stage_windows
from ignition.preparation.persistent import persistent_copy

from .config import PAGE_TOKENS
from .pool import resolve_kv_dtype


@dataclass(frozen=True)
class AttentionScratch:
    projected: torch.Tensor
    q_proj: torch.Tensor
    k_proj: torch.Tensor
    v_proj: torch.Tensor
    gate_proj: torch.Tensor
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
        partial = zeros(tokens, config.hidden)
        output = partial if shard.world_size == 1 else zeros(tokens, config.hidden)
        return cls(
            projected=zeros(0, 0) if config.is_exl3 else zeros(tokens, q_width + kv_width + v_width + g_width),
            q_proj=zeros(tokens, q_width),
            k_proj=zeros(tokens, kv_width),
            v_proj=zeros(tokens, v_width),
            gate_proj=zeros(tokens, g_width),
            query=zeros(tokens, heads, geometry.key_dim),
            key=zeros(tokens, kv_heads, geometry.key_dim),
            value=zeros(tokens, kv_heads, geometry.value_dim),
            attended=zeros(tokens, heads, geometry.value_dim),
            gated=zeros(tokens, heads, geometry.value_dim),
            partial=partial,
            output=output,
            window_key=zeros(pages, PAGE_TOKENS, kv_heads, geometry.key_dim, dtype=resolved_kv),
            window_value=zeros(pages, PAGE_TOKENS, kv_heads, geometry.value_dim, dtype=resolved_kv),
        )

    def rows(self, tokens: int) -> AttentionScratch:
        return type(self)(
            *(
                getattr(self, name)
                if name.startswith("window_") or getattr(self, name).shape[0] == 0
                else getattr(self, name)[:tokens]
                for name in self.__dataclass_fields__
            )
        )


def head_norm(values: torch.Tensor, eps: float) -> torch.Tensor:
    """Weightless per-head RMSNorm matching ``MuseGlimmerRMSNorm(with_scale=False)``."""
    return torch.nn.functional.rms_norm(values, (values.shape[-1],), eps=eps)


class PreparedAttention(torch.nn.Module):
    """Functional Muse-Glimmer attention supporting EXL3 separate linears and BF16 fused QKV."""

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
        trellis_staging=None,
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

        if weights.qkv is not None:
            self.projection = prepare_projection(
                source,
                weights.qkv,
                scratch.projected,
                session=session,
                name=name + ".qkv_gate",
                workspace=workspace,
                staging=trellis_staging,
            ).functional(session=session)
            self.q_proj = self.k_proj = self.v_proj = self.gate_proj = None
        else:
            self.projection = None
            self.q_proj = prepare_projection(
                source,
                weights.q_proj,
                scratch.q_proj,
                session=session,
                name=name + ".q_proj",
                workspace=workspace,
                staging=trellis_staging,
            ).functional(session=session)
            self.k_proj = prepare_projection(
                source,
                weights.k_proj,
                scratch.k_proj,
                session=session,
                name=name + ".k_proj",
                workspace=workspace,
                staging=trellis_staging,
            ).functional(session=session)
            self.v_proj = prepare_projection(
                source,
                weights.v_proj,
                scratch.v_proj,
                session=session,
                name=name + ".v_proj",
                workspace=workspace,
                staging=trellis_staging,
            ).functional(session=session)
            self.gate_proj = prepare_projection(
                source,
                weights.gate_proj,
                scratch.gate_proj,
                session=session,
                name=name + ".gate_proj",
                workspace=workspace,
                staging=trellis_staging,
            ).functional(session=session)

        self.output_projection = prepare_projection(
            scratch.gated.flatten(1),
            weights.output,
            scratch.partial,
            session=session,
            name=name + ".o_proj",
            workspace=workspace,
            staging=trellis_staging,
        ).functional(session=session)
        self._suh_o = (
            weights.output.suh
            if isinstance(self.output_projection, PreparedTrellisProjection)
            else None
        )
        self._use_fused_rope = (
            self.geometry.key_dim == 128
            and self.geometry.value_dim == 128
            and (self.geometry.rotary_dim == 0 or (0 < self.geometry.rotary_dim <= 128 and self.geometry.rotary_dim % 2 == 0))
            and scratch.query.dtype == torch.bfloat16
            and is_muse_glimmer_kernels_supported(source.device)
        )
        self._use_fused_kv_pair = False
        self._kv_dims = None
        self._kv_half_bits = 8
        self._kv_weights = None

        def _mul1_half_bits(w) -> int | None:
            if not (hasattr(w, "trellis") and hasattr(w, "trellis_codebook")):
                return None
            if str(w.trellis_codebook).lower() != "mul1":
                return None
            k_in = int(w.in_features)
            n_out = int(w.out_features)
            if k_in <= 0 or n_out <= 0 or (k_in % 16) != 0 or (n_out % 128) != 0:
                return None
            t = w.trellis
            if not t.is_contiguous():
                return None
            tiles = (k_in // 16) * (n_out // 16)
            nbytes = t.numel() * t.element_size()
            if nbytes % (tiles * 16) != 0:
                return None
            hb = nbytes // (tiles * 16)
            return hb if hb in (6, 7, 8, 10, 12) else None

        k_hb = _mul1_half_bits(weights.k_proj) if self.projection is None else None
        v_hb = _mul1_half_bits(weights.v_proj) if self.projection is None else None
        # Atomic-free 2-stage fused K+V EXL3 MUL1 projection (3.0-6.0 bpw, SM120 only:
        # cuts narrow N=256 b12x launches on 82/188-SM GPUs by ~2.5-3.1x; SM121 stays on b12x).
        if (
            self.projection is None
            and mode in ("decode", "verify")
            and source.device.type == "cuda"
            and torch.cuda.get_device_capability(source.device) == (12, 0)
            and k_hb is not None
            and k_hb == v_hb
            and int(weights.k_proj.out_features) == int(weights.v_proj.out_features)
            and int(source.shape[0]) <= 128
        ):
            self._kv_dims = (int(weights.k_proj.in_features), int(weights.k_proj.out_features))
            self._kv_half_bits = int(k_hb)
            self._kv_weights = (
                weights.k_proj.suh,
                weights.v_proj.suh,
                weights.k_proj.trellis,
                weights.v_proj.trellis,
                weights.k_proj.svh,
                weights.v_proj.svh,
            )
            self._use_fused_kv_pair = True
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
        self.eps = float(config.text["rms_norm_eps"])
        self.query_factor = float(config.text["qk_scale_factor"])
        key_cache = pool.cache(layer, "key")
        value_cache = pool.cache(layer, "value")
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
        self.writer = None
        if geometry.window < 0 or mode == "decode":
            self.writer = PreparedPagedKVWriter(
                scratch.key,
                scratch.value,
                key,
                value,
                slots_example,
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
        if (
            self._use_fused_rope
            and q3.dtype == torch.bfloat16
            and k3.dtype == torch.bfloat16
            and q3.stride(1) == 128
            and q3.stride(2) == 1
            and k3.stride(1) == 128
            and k3.stride(2) == 1
            and (q3.stride(0) & 3) == 0
            and (k3.stride(0) & 3) == 0
        ):
            pos = m.positions if a.rotary_dim else torch.empty(0, dtype=torch.int64, device=device)
            q, k = op_muse_head_norm_rope_qk(
                q3,
                k3,
                pos,
                self.inverse,
                rotary_dim=a.rotary_dim,
                eps=self.eps,
                q_scale=self.query_factor,
            )
        else:
            q = head_norm(q3, self.eps) * self.query_factor
            k = head_norm(k3, self.eps)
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
            lengths = (m.starts + m.lengths).int()
            pages = m.page_table
            self.writer(k, v, slots)
        elif self.mode == "decode":
            pages = (m.state_rows[:, None] * self.window_row_stride + self.window_columns[None]).int()
            lengths = (m.starts + m.lengths).clamp(max=a.window).int()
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
            stage_windows(self.key_cache, k, k_cache, m)
            stage_windows(self.value_cache, v, v_cache, m)
            lengths = (m.starts.clamp(max=a.window) + m.lengths).int()
            pages = self.staged_pages
        else:
            k_cache = torch.empty(self.staged_shape, dtype=self.kv_dtype, device=device)
            v_cache = torch.empty(self.staged_shape, dtype=self.kv_dtype, device=device)
            stage_windows(self.key_cache, k, k_cache, m)
            stage_windows(self.value_cache, v, v_cache, m)
            lengths = (m.starts.clamp(max=a.window) + m.lengths).int()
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
            commit_window(self.key_cache, k, m.state_rows[0], m.starts[0], m.lengths[0])
            commit_window(self.value_cache, v, m.state_rows[0], m.starts[0], m.lengths[0])
        return attended, gate

    def _forward_gated(self, hidden_states: torch.Tensor) -> torch.Tensor:
        m = self._active_metadata
        if m is None:
            raise RuntimeError("Muse-Glimmer PreparedAttention requires active metadata during forward")
        a = self.geometry
        flat = hidden_states.reshape(-1, hidden_states.shape[-1])
        tokens = flat.shape[0]
        if self.projection is not None:
            projected = self.projection(flat)
            q, k, v, gate = projected.split(
                (
                    self.heads * a.key_dim,
                    self.kv_heads * a.key_dim,
                    self.kv_heads * a.value_dim,
                    self.heads * a.value_dim,
                ),
                -1,
            )
        else:
            q = self.q_proj(flat)
            if self._use_fused_kv_pair and tokens <= 128:
                k_suh, v_suh, k_t, v_t, k_svh, v_svh = self._kv_weights
                k_in, n_kv = self._kv_dims
                sk = 32 if tokens <= 16 else (16 if tokens <= 48 else 8)
                m_blks = (tokens + 15) >> 4
                total_groups = (n_kv >> 7) * 2
                # Fresh per-call temporaries match PreparedTrellisProjection.functional() so
                # Inductor owns arena reuse with zero persistent aliasing inside Helios graphs.
                x_rot_k = torch.empty((tokens, k_in), dtype=torch.float16, device=flat.device)
                x_rot_v = torch.empty((tokens, k_in), dtype=torch.float16, device=flat.device)
                c_tmp = torch.empty(
                    (m_blks * total_groups * sk * 16 * 128,),
                    dtype=torch.float32,
                    device=flat.device,
                )
                k = torch.empty((tokens, n_kv), dtype=flat.dtype, device=flat.device)
                v = torch.empty((tokens, n_kv), dtype=flat.dtype, device=flat.device)
                op_exl3_kv_pair_bf16_into(
                    flat,
                    k_suh,
                    v_suh,
                    k_t,
                    v_t,
                    k_svh,
                    v_svh,
                    x_rot_k,
                    x_rot_v,
                    c_tmp,
                    k,
                    v,
                    half_bits=self._kv_half_bits,
                    split_k=sk,
                )
            else:
                k = self.k_proj(flat)
                v = self.v_proj(flat)
            gate = self.gate_proj(flat)
        attended, gate = self._attend_from_qkvg(q, k, v, gate, tokens, flat.device)
        # Muse-Glimmer applies sigmoid gating directly to attended output (no post-attention head_norm).
        return (attended * torch.sigmoid(gate.view_as(attended))).flatten(1).contiguous()

    def forward_raw_from_rotated(
        self,
        q_in: torch.Tensor,
        k_in: torch.Tensor,
        v_in: torch.Tensor,
        g_in: torch.Tensor,
    ) -> torch.Tensor:
        """Run EXL3 Q/K/V/Gate from pre-rotated FP16 inputs through fused attention, sigmoid gate, pre-Had128, and raw o_proj."""
        if self._active_metadata is None:
            raise RuntimeError("Muse-Glimmer PreparedAttention requires active metadata during forward")
        tokens = q_in.shape[0]
        q = self.q_proj.run_from_rotated(q_in)
        if self._use_fused_kv_pair and tokens <= 128:
            _k_suh, _v_suh, k_t, v_t, k_svh, v_svh = self._kv_weights
            _k_in, n_kv = self._kv_dims
            sk = 32 if tokens <= 16 else (16 if tokens <= 48 else 8)
            m_blks = (tokens + 15) >> 4
            total_groups = (n_kv >> 7) * 2
            c_tmp = torch.empty(
                (m_blks * total_groups * sk * 16 * 128,),
                dtype=torch.float32,
                device=q_in.device,
            )
            k = torch.empty((tokens, n_kv), dtype=q.dtype, device=q_in.device)
            v = torch.empty((tokens, n_kv), dtype=q.dtype, device=q_in.device)
            op_exl3_kv_pair_2stage_into(
                k_in,
                v_in,
                k_t,
                v_t,
                k_svh,
                v_svh,
                c_tmp,
                k,
                v,
                half_bits=self._kv_half_bits,
                split_k=sk,
            )
        else:
            k = self.k_proj.run_from_rotated(k_in)
            v = self.v_proj.run_from_rotated(v_in)
        gate = self.gate_proj.run_from_rotated(g_in)
        attended, gate = self._attend_from_qkvg(q, k, v, gate, tokens, q_in.device)
        attended_flat = attended.flatten(1).contiguous()
        gate_flat = gate.contiguous()
        if self._suh_o is not None and is_muse_glimmer_kernels_supported(attended_flat.device):
            o_in = op_exl3_sigmoid_gate_pre_had128(attended_flat, gate_flat, self._suh_o)
            return self.output_projection.run_from_rotated_raw(o_in)
        gated = (attended * torch.sigmoid(gate.view_as(attended))).flatten(1).contiguous()
        return self.output_projection.run_raw(gated)

    def forward_raw(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Run attention + sigmoid gate + o_proj raw Trellis GEMM (skipping post-Had128) -> FP16 [M, H]."""
        gated = self._forward_gated(hidden_states)
        return self.output_projection.run_raw(gated)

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
