# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Qwen3.5 Gated GQA (16Q/2KV, head_dim=256, partial RoPE 0.25, zero-centered QK RMSNorm)."""

from __future__ import annotations

import torch

from hyperflare_recipes.components.collectives import PreparedAllReduce
from hyperflare_recipes.components.linear import prepare_projection
from hyperflare_recipes.components.paged_attention import (
    PreparedPagedAttention,
    PreparedPagedKVWriter,
)
from ignition.preparation.examples import declaration_tensor

from .config import FishOmniConfig
from .weights import QSALayerWeights


def _zero_centered_rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.float()
    inv = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (xf * inv * (1.0 + weight.float())).to(x.dtype)


def _apply_partial_rope(x: torch.Tensor, positions: torch.Tensor, *, rotary_dim: int, theta: float) -> torch.Tensor:
    """Apply NeoX half-split partial RoPE on the first rotary_dim channels of [T, H, D]."""
    x_rot = x[..., :rotary_dim].float()
    x_pass = x[..., rotary_dim:]
    half = rotary_dim // 2
    inv_freq = 1.0 / (theta ** (torch.arange(0, rotary_dim, 2, device=x.device, dtype=torch.float32) / rotary_dim))
    pos = positions.clamp_min(0).float()
    freqs = torch.outer(pos, inv_freq)  # [T, half]
    cos = torch.cos(freqs).unsqueeze(1)  # [T, 1, half]
    sin = torch.sin(freqs).unsqueeze(1)
    x1, x2 = x_rot[..., :half], x_rot[..., half:]
    out_rot = torch.cat((x1 * cos - x2 * sin, x2 * cos + x1 * sin), dim=-1).to(x.dtype)
    return torch.cat((out_rot, x_pass), dim=-1)


class PreparedFishAttention:
    """Gated GQA full-attention layer for FishOmni (10 of 40 layers)."""

    def __init__(self, weights: QSALayerWeights, source: torch.Tensor, metadata, key_cache, value_cache,
                 config: FishOmniConfig, *, mode: str, session, name: str, workspace,
                 shard=None, runtime=None, coordinator=None,
                 key_scale=None, value_scale=None, key_scales=None, value_scales=None,
                 tuning_page_count=None, examples=None):
        self.weights = weights
        self.config = config
        self.mode = mode
        self.q_heads = config.local_attention_heads(shard)
        self.kv_heads = config.local_kv_heads(shard)
        self.head_dim = config.head_dim
        self.rotary_dim = config.rotary_dim
        self.rope_theta = config.rope_theta
        self.eps = config.rms_norm_eps

        tokens, device = source.shape[0], source.device
        q_out = declaration_tensor(examples, f"{name}.q_out", (tokens, self.q_heads * self.head_dim * 2), torch.bfloat16, device)
        k_out = declaration_tensor(examples, f"{name}.k_out", (tokens, self.kv_heads * self.head_dim), torch.bfloat16, device)
        v_out = declaration_tensor(examples, f"{name}.v_out", (tokens, self.kv_heads * self.head_dim), torch.bfloat16, device)
        q_buf = declaration_tensor(examples, f"{name}.q_buf", (tokens, self.q_heads * self.head_dim), torch.bfloat16, device)
        attended_buf = declaration_tensor(examples, f"{name}.attended", (tokens, self.q_heads * self.head_dim), torch.bfloat16, device)
        o_out = declaration_tensor(examples, f"{name}.o_out", (tokens, config.hidden), torch.bfloat16, device)

        self.q_proj = prepare_projection(source, weights.q_proj, q_out, session=session, name=f"{name}.q_proj", workspace=workspace)
        self.k_proj = prepare_projection(source, weights.k_proj, k_out, session=session, name=f"{name}.k_proj", workspace=workspace)
        self.v_proj = prepare_projection(source, weights.v_proj, v_out, session=session, name=f"{name}.v_proj", workspace=workspace)
        self.o_proj = prepare_projection(attended_buf, weights.o_proj, o_out, session=session, name=f"{name}.o_proj", workspace=workspace)

        q_view = q_buf.view(tokens, self.q_heads, self.head_dim)
        attended_view = attended_buf.view(tokens, self.q_heads, self.head_dim)
        k_view = k_out.view(tokens, self.kv_heads, self.head_dim)
        v_view = v_out.view(tokens, self.kv_heads, self.head_dim)
        slots_placeholder = torch.full((tokens,), -1, dtype=torch.int64, device=device)
        lengths_placeholder = torch.zeros_like(metadata.lengths, dtype=torch.int32)
        self.kv_writer = PreparedPagedKVWriter(
            k_view, v_view, key_cache, value_cache, slots_placeholder,
            k_scale=key_scale, v_scale=value_scale,
            k_scales=key_scales, v_scales=value_scales,
            caller_owned_placeholders=True,
            session=session, name=f"{name}.kv_write",
        ).functional()
        self.paged_attn = PreparedPagedAttention(
            q_view, key_cache, value_cache, metadata.page_table, lengths_placeholder,
            metadata.query_start_loc, attended_view,
            mode=mode,
            k_descale=key_scale, v_descale=value_scale,
            k_scales=key_scales, v_scales=value_scales,
            tuning_page_count=tuning_page_count,
            caller_owned_placeholders=True,
            session=session, name=f"{name}.paged_attn", workspace=workspace,
        ).functional(session=session, cache_seqlens=None, page_table=None, cu_seqlens_q=None)
        self.reduce = None if runtime is None else PreparedAllReduce(
            o_out, o_out, runtime=runtime, coordinator=coordinator, session=session, name=f"{name}.reduce"
        )
        self._q_out, self._k_out, self._v_out, self._q_buf, self._attended_buf, self._o_out = (
            q_out, k_out, v_out, q_buf, attended_buf, o_out,
        )

    def __call__(self, x: torch.Tensor, metadata, key_cache, value_cache, *, slots, lengths):
        tokens = x.shape[0]
        q_raw = self.q_proj(x).view(tokens, self.q_heads, self.head_dim * 2)
        q, gate = q_raw.chunk(2, dim=-1)
        k = self.k_proj(x).view(tokens, self.kv_heads, self.head_dim)
        v = self.v_proj(x).view(tokens, self.kv_heads, self.head_dim)
        q = _apply_partial_rope(_zero_centered_rmsnorm(q, self.weights.q_norm, self.eps), metadata.positions,
                                rotary_dim=self.rotary_dim, theta=self.rope_theta)
        k = _apply_partial_rope(_zero_centered_rmsnorm(k, self.weights.k_norm, self.eps), metadata.positions,
                                rotary_dim=self.rotary_dim, theta=self.rope_theta)
        self.kv_writer(k.contiguous(), v.contiguous(), slots)
        attended = self.paged_attn(
            q.contiguous(),
            page_table=metadata.page_table,
            cu_seqlens_q=metadata.query_start_loc,
            cache_seqlens=lengths,
        )
        gated = (attended * torch.sigmoid(gate)).reshape(tokens, self.q_heads * self.head_dim)
        out = self.o_proj(gated)
        if self.reduce is not None:
            out = self.reduce(out)
        return out
