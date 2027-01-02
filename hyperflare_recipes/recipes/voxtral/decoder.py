# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Prepared BF16 and online-MXFP8 Llama GQA decoder for Voxtral Mini 3B and Small 24B (TP1/TP2/TP4)."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from hyperflare_recipes.components.collectives import PreparedAllReduce
from hyperflare_recipes.components.embedding import PreparedEmbedding
from hyperflare_recipes.components.linear import prepare_projection
from hyperflare_recipes.components.mlp import MLPScratch, PreparedMLP
from hyperflare_recipes.components.paged_attention import PreparedPagedAttention, PreparedPagedKVWriter
from hyperflare_recipes.components.paged_schedule import PreparedPagedSchedules
from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.components.rms_norm import PreparedIndexedRMSNorm, PreparedRMSNorm
from hyperflare_recipes.components.vocabulary import PreparedVocabularyProjection
from ignition.preparation.persistent import persistent_copy
from ignition.preparation.tensor_metadata import record_numeric_tensor

from .config import PAGE_TOKENS, VoxtralConfig


def apply_rotary_pos_emb(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Apply Llama half-split RoPE to ``[tokens, heads, head_dim]`` using ``[tokens, head_dim]`` cos/sin."""
    left, right = x.chunk(2, dim=-1)
    rotated = torch.cat((-right, left), dim=-1)
    return (x * cos[:, None, :]) + (rotated * sin[:, None, :])


@dataclass(frozen=True)
class DecoderScratch:
    """Preparation and tuning declaration buffers released before forward compilation."""

    residual: torch.Tensor
    normalized: torch.Tensor
    qkv: torch.Tensor
    query: torch.Tensor
    key: torch.Tensor
    value: torch.Tensor
    attended: torch.Tensor
    attn_partial: torch.Tensor
    attn_out: torch.Tensor
    mlp: MLPScratch
    mlp_out: torch.Tensor
    hidden: torch.Tensor
    local_logits: torch.Tensor
    logits: torch.Tensor

    @classmethod
    def allocate(
        cls,
        config: VoxtralConfig,
        tokens: int,
        samples: int,
        device: torch.device,
        *,
        shard: TensorParallelShard = TensorParallelShard(0, 1),
    ) -> DecoderScratch:
        def zeros(*shape: int) -> torch.Tensor:
            return torch.zeros(shape, dtype=torch.bfloat16, device=device)

        h = config.local_heads(shard)
        kv = config.local_kv_heads(shard)
        d = config.head_dim
        i0, i1 = config.intermediate_range(shard)
        local_inter = i1 - i0
        local_vocab = config.vocabulary_partition(shard)[2]
        return cls(
            residual=zeros(tokens, config.hidden),
            normalized=zeros(tokens, config.hidden),
            qkv=zeros(tokens, (h + 2 * kv) * d),
            query=zeros(tokens, h, d),
            key=zeros(tokens, kv, d),
            value=zeros(tokens, kv, d),
            attended=zeros(tokens, h, d),
            attn_partial=zeros(tokens, config.hidden),
            attn_out=zeros(tokens, config.hidden),
            mlp=MLPScratch.allocate(tokens, config.hidden, local_inter, device),
            mlp_out=zeros(tokens, config.hidden),
            hidden=zeros(samples, config.hidden),
            local_logits=zeros(samples, local_vocab),
            logits=zeros(samples, config.vocabulary),
        )

    def rows(self, tokens: int, samples: int) -> DecoderScratch:
        return DecoderScratch(
            residual=self.residual[:tokens],
            normalized=self.normalized[:tokens],
            qkv=self.qkv[:tokens],
            query=self.query[:tokens],
            key=self.key[:tokens],
            value=self.value[:tokens],
            attended=self.attended[:tokens],
            attn_partial=self.attn_partial[:tokens],
            attn_out=self.attn_out[:tokens],
            mlp=self.mlp.rows(tokens),
            mlp_out=self.mlp_out[:tokens],
            hidden=self.hidden[:samples],
            local_logits=self.local_logits[:samples],
            logits=self.logits[:samples],
        )


class PreparedDecoderLayer:
    """One BF16 or online-MXFP8 Llama GQA + SwiGLU decoder layer with paged KV write/attention and TP reductions."""

    def __init__(
        self,
        index: int,
        weights,
        config: VoxtralConfig,
        scratch: DecoderScratch,
        metadata,
        pool,
        *,
        shard: TensorParallelShard,
        mode: str,
        lengths: torch.Tensor,
        slots: torch.Tensor,
        schedules: PreparedPagedSchedules | None,
        runtime=None,
        coordinator=None,
        session,
        workspace,
        name: str,
        activation_mode: str = "auto",
        kv_only: bool = False,
    ):
        if activation_mode not in ("auto", "a16", "quantized"):
            raise ValueError(
                f"Voxtral decoder activation_mode must be 'auto', 'a16', or 'quantized', got {activation_mode!r}"
            )
        self.index = index
        self.kv_only = bool(kv_only)
        self.heads = config.local_heads(shard)
        self.kv_heads = config.local_kv_heads(shard)
        self.dim = config.head_dim
        self.q_width = self.heads * self.dim
        self.kv_width = self.kv_heads * self.dim
        self.key_cache, self.value_cache = pool.attention(index, config, shard=shard)
        eps = config.rms_norm_eps
        s = scratch

        if index == 0:
            self.input_norm = PreparedRMSNorm(
                s.residual, weights.input_norm, s.normalized, eps=eps, session=session, name=f"{name}.input_norm"
            ).functional()
        else:
            self.input_norm = PreparedRMSNorm(
                s.residual,
                weights.input_norm,
                s.normalized,
                residual=s.mlp_out,
                eps=eps,
                session=session,
                name=f"{name}.input_norm",
            ).functional()

        self.qkv = prepare_projection(
            s.normalized,
            weights.qkv,
            s.qkv,
            session=session,
            name=f"{name}.qkv",
            workspace=workspace,
            activation_mode=activation_mode,
        ).functional(session=session)

        self.writer = PreparedPagedKVWriter(
            s.key,
            s.value,
            self.key_cache,
            self.value_cache,
            slots,
            session=session,
            name=f"{name}.cache_write",
            caller_owned_placeholders=True,
        ).functional()

        if self.kv_only:
            self.attention = self.o_proj = self.attn_reduce = None
            self.post_norm = self.mlp = self.mlp_reduce = None
            return

        self.attention = PreparedPagedAttention(
            s.query,
            self.key_cache,
            self.value_cache,
            metadata.page_table,
            lengths,
            metadata.query_start_loc,
            s.attended,
            mode=mode,
            tuning_page_count=int(pool.memory_capacity[1].item()),
            width=1,
            session=session,
            workspace=workspace,
            name=f"{name}.attn",
            schedules=schedules,
            caller_owned_placeholders=True,
        ).functional(session=session, cache_seqlens=None, page_table=None, cu_seqlens_q=None, schedule_storage=None)

        self.o_proj = prepare_projection(
            s.attended.flatten(1),
            weights.output,
            s.attn_partial,
            session=session,
            name=f"{name}.o_proj",
            workspace=workspace,
            activation_mode=activation_mode,
        ).functional(session=session)
        self.attn_reduce = PreparedAllReduce(
            s.attn_partial,
            s.attn_out,
            runtime=runtime,
            coordinator=coordinator,
            session=session,
            name=f"{name}.attn_reduce",
        ).functional(session=session)

        self.post_norm = PreparedRMSNorm(
            s.residual,
            weights.post_attention_norm,
            s.normalized,
            residual=s.attn_out,
            eps=eps,
            session=session,
            name=f"{name}.post_norm",
        ).functional()
        self.mlp = PreparedMLP(
            s.normalized,
            weights.mlp,
            s.mlp.gate_up,
            s.mlp.intermediate,
            s.mlp.output,
            session=session,
            name=f"{name}.mlp",
            workspace=workspace,
            activation_mode=activation_mode,
        ).functional(session=session)
        self.mlp_reduce = PreparedAllReduce(
            s.mlp.output,
            s.mlp_out,
            runtime=runtime,
            coordinator=coordinator,
            session=session,
            name=f"{name}.mlp_reduce",
        ).functional(session=session)

    def __call__(
        self,
        residual: torch.Tensor,
        prev_mlp: torch.Tensor | None,
        *,
        metadata,
        slots: torch.Tensor,
        lengths: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        schedule_storage,
    ) -> torch.Tensor | None:
        tokens = residual.shape[0]
        normalized = self.input_norm(residual) if self.index == 0 else self.input_norm(residual, prev_mlp)
        qkv = self.qkv(normalized)
        q_raw, k_raw, v_raw = qkv.split((self.q_width, self.kv_width, self.kv_width), dim=-1)
        key = apply_rotary_pos_emb(k_raw.view(tokens, self.kv_heads, self.dim), cos, sin)
        value = v_raw.view(tokens, self.kv_heads, self.dim).contiguous()
        self.writer(key, value, slots)
        if self.kv_only:
            return None
        query = apply_rotary_pos_emb(q_raw.view(tokens, self.heads, self.dim), cos, sin)
        attended = self.attention(
            query,
            page_table=metadata.page_table,
            cache_seqlens=lengths,
            cu_seqlens_q=metadata.query_start_loc,
            schedule_storage=schedule_storage,
        )
        attn_out = self.attn_reduce(self.o_proj(attended.flatten(1)))
        normalized = self.post_norm(residual, attn_out)
        return self.mlp_reduce(self.mlp(normalized))


class PreparedDecoder:
    """Prepared Voxtral Llama GQA decoder with optional prefill audio-feature injection."""

    def __init__(
        self,
        weights,
        scratch: DecoderScratch,
        metadata,
        pool,
        *,
        mode: str,
        runtime=None,
        vocabulary_runtime=None,
        coordinator=None,
        session,
        workspace,
        name: str,
        audio_state=None,
        activation_mode: str = "auto",
        sample: bool = True,
    ):
        if not sample and mode != "prefill":
            raise ValueError("Voxtral non-sampling decoder requires prefill mode")
        if activation_mode not in ("auto", "a16", "quantized"):
            raise ValueError(
                f"Voxtral decoder activation_mode must be 'auto', 'a16', or 'quantized', got {activation_mode!r}"
            )
        self.weights = weights
        self.scratch = scratch
        self.metadata = metadata
        self.pool = pool
        self.mode = mode
        self.sample = bool(sample)
        self.audio = audio_state if mode == "prefill" else None
        self.auxiliary = None

        config = weights.config
        device = scratch.residual.device
        inv_freq = 1.0 / (
            config.rope_theta ** (torch.arange(0, config.head_dim, 2, dtype=torch.float32, device=device) / config.head_dim)
        )
        self.inv_freq = persistent_copy(inv_freq)
        record_numeric_tensor(self.inv_freq)

        self.embedding = PreparedEmbedding(
            weights.embedding,
            metadata.token_ids,
            scratch.residual,
            num_rows=metadata.live_counts[:1],
            session=session,
            name=f"{name}.embedding",
        ).functional(session=session, dynamic_inputs=True)

        self.cache_lengths = torch.zeros_like(metadata.lengths)
        self.cache_slots = torch.full((scratch.residual.shape[0],), -1, dtype=torch.int64, device=device)
        last_index = config.num_layers - 1
        attn_layers = config.num_layers if self.sample else max(config.num_layers - 1, 0)
        self.schedules = (
            PreparedPagedSchedules(self.cache_lengths, metadata.query_start_loc, attn_layers)
            if attn_layers > 0
            else None
        )
        self.layers = [
            PreparedDecoderLayer(
                index,
                layer_weights,
                config,
                scratch,
                metadata,
                pool,
                shard=weights.shard,
                mode=mode,
                lengths=self.cache_lengths,
                slots=self.cache_slots,
                schedules=self.schedules,
                runtime=runtime,
                coordinator=coordinator,
                session=session,
                workspace=workspace,
                name=f"{name}.l{index}",
                activation_mode=activation_mode,
                kv_only=(not self.sample and index == last_index),
            )
            for index, layer_weights in enumerate(weights.layers)
        ]
        if self.schedules is not None:
            self.schedules.finalize(session)
            self.schedules.functional(session=session)

        if self.sample:
            self.norm = PreparedIndexedRMSNorm(
                scratch.residual,
                metadata.sample_indices,
                weights.norm,
                scratch.hidden,
                eps=config.rms_norm_eps,
                session=session,
                name=f"{name}.norm",
            ).functional()
            self.head = PreparedVocabularyProjection(
                scratch.hidden,
                weights.head,
                scratch.local_logits,
                scratch.logits,
                runtime=vocabulary_runtime,
                coordinator=coordinator,
                session=session,
                name=f"{name}.head",
                activation_mode="auto",
                workspace=workspace,
            ).functional(session=session)
        else:
            self.norm = self.head = None

    def __call__(self, metadata):
        lengths = torch.where(metadata.lengths > 0, (metadata.starts + metadata.lengths).int(), 0)
        columns = (metadata.positions.clamp(min=0) // PAGE_TOKENS).clamp(max=metadata.token_page_table.shape[1] - 1)
        page = metadata.token_page_table.gather(1, columns[:, None]).squeeze(1)
        slots = torch.where(
            (metadata.positions >= 0) & (page >= 0),
            page.long() * PAGE_TOKENS + metadata.positions.remainder(PAGE_TOKENS),
            -1,
        )

        pos = metadata.positions.clamp_min(0).float()[:, None]
        freqs = pos * self.inv_freq[None, :]
        emb = torch.cat((freqs, freqs), dim=-1)
        cos = emb.cos().bfloat16()
        sin = emb.sin().bfloat16()

        residual = self.embedding(token_ids=metadata.token_ids, num_rows=metadata.live_counts[:1])
        if self.audio is not None:
            self.audio.inject(metadata, residual)

        schedule_storage = None if self.schedules is None else self.schedules(lengths, metadata.query_start_loc)
        mlp_out = None
        for layer in self.layers:
            mlp_out = layer(
                residual,
                mlp_out,
                metadata=metadata,
                slots=slots,
                lengths=lengths,
                cos=cos,
                sin=sin,
                schedule_storage=schedule_storage,
            )
        if not self.sample:
            return None, None, None, None
        assert mlp_out is not None
        residual.add_(mlp_out)
        sampled = self.norm(residual, metadata.sample_indices)
        return sampled, self.head(sampled), None, None

    def release_outputs(self) -> None:
        self.scratch = self.metadata = self.cache_lengths = self.cache_slots = None

    def scratch_tensors(self):
        return ()
