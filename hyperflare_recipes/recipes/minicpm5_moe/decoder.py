# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Prepared MiniCPM5-15B-A2.5B gated full-attention, dense layer-0 MLP, and sparse MoE decoder layers."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from hyperflare_recipes.components.embedding import PreparedEmbedding
from hyperflare_recipes.components.head_gate import PreparedHeadGate
from hyperflare_recipes.components.linear import prepare_projection
from hyperflare_recipes.components.mlp import PreparedMLP
from hyperflare_recipes.components.paged_attention import PreparedPagedAttention, PreparedPagedKVWriter
from hyperflare_recipes.components.rms_norm import PreparedRMSNorm
from hyperflare_recipes.components.vocabulary import PreparedVocabularyProjection
from hyperflare_recipes.components.weights import MLPWeights
from ignition.preparation.persistent import persistent_copy

from .config import ModelConfig, PAGE_TOKENS
from .moe import MiniCPM5MoeScratch, MiniCPM5MoeWeights, PreparedMiniCPM5Moe


@dataclass(frozen=True)
class Scratch:
    """Preparation and tuning scratch buffers released before forward compilation."""

    activations: torch.Tensor
    hidden: torch.Tensor
    logits: torch.Tensor
    moe: MiniCPM5MoeScratch

    @classmethod
    def allocate(cls, tokens: int, rows: int, config: ModelConfig, device) -> Scratch:
        def zeros(shape: tuple[int, ...]) -> torch.Tensor:
            return torch.zeros(shape, dtype=torch.bfloat16, device=device)

        return cls(
            activations=zeros((tokens, config.hidden)),
            hidden=zeros((rows, config.hidden)),
            logits=zeros((rows, config.vocabulary)),
            moe=MiniCPM5MoeScratch.allocate(tokens, config, device),
        )

    def rows(self, tokens: int, rows: int) -> Scratch:
        return Scratch(
            activations=self.activations[:tokens],
            hidden=self.hidden[:rows],
            logits=self.logits[:rows],
            moe=self.moe.rows(tokens),
        )


def rotary_embeddings(positions: torch.Tensor, inverse_frequency: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """128-dim NeoX cosine and sine rotary tables matching ``MiniCPM5MoeRotaryEmbedding``."""
    frequency = positions.clamp_min(0).float()[:, None] * inverse_frequency[None, :]
    embedding = torch.cat((frequency, frequency), dim=-1)
    return embedding.cos().bfloat16(), embedding.sin().bfloat16()


def apply_neox_rotary(
    query: torch.Tensor | None,
    key: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> tuple[torch.Tensor | None, torch.Tensor]:
    """Apply NeoX half-rotation in BF16 matching ``apply_rotary_pos_emb``."""
    c = cos.unsqueeze(1)
    s = sin.unsqueeze(1)
    half = key.shape[-1] // 2
    k1, k2 = key[..., :half], key[..., half:]
    k_rot = (key * c) + (torch.cat((-k2, k1), dim=-1) * s)
    if query is None:
        return None, k_rot.contiguous()
    q1, q2 = query[..., :half], query[..., half:]
    q_rot = (query * c) + (torch.cat((-q2, q1), dim=-1) * s)
    return q_rot.contiguous(), k_rot.contiguous()


class RMSNorm(torch.nn.Module):
    def __init__(self, weight: torch.Tensor, eps: float, source, output, *, session, name: str, residual=None):
        super().__init__()
        self.operation = PreparedRMSNorm(
            source,
            weight,
            output,
            eps=eps,
            zero_centered=False,
            session=session,
            name=name,
            residual=residual,
        ).functional()

    def forward(self, source, residual=None):
        return self.operation(source, residual)


class GatedFullAttention(torch.nn.Module):
    """Execute ``MiniCPM5MoeAttention`` with 128-dim NeoX RoPE, paged KV cache, and sigmoid head output gate."""

    def __init__(
        self,
        weights,
        source: torch.Tensor,
        metadata,
        pool,
        layer: int,
        *,
        mode: str,
        session,
        workspace,
        name: str,
        buffers: dict[str, torch.Tensor],
        cache_only: bool = False,
        dense_activation_mode: str = "auto",
    ) -> None:
        super().__init__()
        self.cache_only = bool(cache_only)
        config = weights.config
        self.heads = config.num_attention_heads
        self.kv_heads = config.num_kv_heads
        self.dim = config.head_dim
        tokens, device = int(source.shape[0]), source.device
        self.tokens = tokens

        def empty(field: str, width: int, dtype=torch.bfloat16):
            if field not in buffers:
                buffers[field] = torch.zeros((tokens, width), dtype=dtype, device=device)
            return buffers[field][:tokens]

        prefix = f"layers.{layer}.self_attn."
        packed = prefix + "qgkv_proj" in weights.projections
        self.packed = packed
        if packed:
            q_width, kv_width = self.heads * self.dim, self.kv_heads * self.dim
            qgkv = empty("qgkv", 2 * q_width + 2 * kv_width)
            query, gate, key, value = qgkv.split((q_width, q_width, kv_width, kv_width), dim=-1)
            query = query.view(tokens, self.heads, self.dim)
            gate = gate.view(tokens, self.heads, self.dim)
            inputs = (("qgkv_proj", source, qgkv),)
        else:
            key = empty("k", self.kv_heads * self.dim)
            value = empty("v", self.kv_heads * self.dim)
            inputs = (("k_proj", source, key), ("v_proj", source, value))
            if not self.cache_only:
                qg = empty("qg", 2 * self.heads * self.dim)
                query, gate = qg.view(tokens, self.heads, 2 * self.dim).chunk(2, dim=-1)
                inputs = (("q_proj", source, qg), *inputs)
            else:
                query = gate = None

        def projection(field: str, proj_in, proj_out):
            return prepare_projection(
                proj_in,
                weights.projections[prefix + field],
                proj_out,
                activation_mode=dense_activation_mode,
                session=session,
                name=f"{name}.{field}",
                workspace=workspace,
            ).functional(session=session)

        key_cache, value_cache = pool.attention(layer, config)
        self.key_cache, self.value_cache = key_cache, value_cache

        slots_example = torch.zeros((tokens,), dtype=torch.int64, device=device)
        k_view = empty("k_rot", self.kv_heads * self.dim).view(tokens, self.kv_heads, self.dim)
        v_view = value.view(tokens, self.kv_heads, self.dim)
        self.writer = PreparedPagedKVWriter(
            k_view,
            v_view,
            key_cache,
            value_cache,
            slots_example,
            session=session,
            name=f"{name}.kv_write",
            caller_owned_placeholders=True,
        ).functional(k_cache=None, v_cache=None)

        if self.cache_only:
            self.input_projections = tuple(field for field, _, _ in inputs)
            self.projections = {field: projection(field, proj_in, proj_out) for field, proj_in, proj_out in inputs}
            self.attention = None
            self.output_gate = None
            return

        q_rot_ex = empty("q_rot", self.heads * self.dim).view(tokens, self.heads, self.dim)
        attended = empty("attended", self.heads * self.dim)
        output = empty("output", config.hidden)
        operands = (*inputs, ("o_proj", attended, output))
        self.input_projections = tuple(field for field, _, _ in operands[:-1])
        self.projections = {field: projection(field, proj_in, proj_out) for field, proj_in, proj_out in operands}
        lengths_example = torch.zeros_like(metadata.lengths)
        attention = PreparedPagedAttention(
            q_rot_ex,
            key_cache,
            value_cache,
            metadata.page_table,
            lengths_example,
            metadata.query_start_loc,
            attended.view(tokens, self.heads, self.dim),
            output_gate=gate if mode == "prefill" else None,
            tuning_page_count=int(pool.memory_capacity[1].item()),
            mode=mode,
            width=1,
            session=session,
            workspace=workspace,
            name=f"{name}.attention",
            caller_owned_placeholders=True,
        )
        self.attention = attention.functional(
            session=session,
            k_cache=None,
            v_cache=None,
            cache_seqlens=None,
            page_table=None,
            cu_seqlens_q=None,
        )
        self.output_gate = None
        if not self.attention.gated:
            values = (
                attended.view(tokens, self.heads * self.dim, 1)
                if packed
                else attended.view(tokens * self.heads, self.dim, 1)
            )
            gates = (
                gate.view(tokens, self.heads * self.dim)
                if packed
                else gate.view(tokens * self.heads, self.dim)
            )
            self.output_gate = PreparedHeadGate(
                values,
                gates,
                session=session,
                name=f"{name}.output_gate",
            ).functional(session=session)

    def write_cache(self, hidden_states, position_embeddings, metadata, *, slots=None, lengths=None):
        projected = {field: self.projections[field](hidden_states) for field in self.input_projections}
        tokens, heads, kv_heads, dim = self.tokens, self.heads, self.kv_heads, self.dim
        if self.packed:
            query, gate, key, value = projected["qgkv_proj"].split(
                (heads * dim, heads * dim, kv_heads * dim, kv_heads * dim),
                dim=-1,
            )
            query = None if self.cache_only else query.view(tokens, heads, dim)
            gate = None if self.cache_only else gate.view(tokens, heads, dim)
        else:
            if not self.cache_only:
                query, gate = projected["q_proj"].view(tokens, heads, 2 * dim).chunk(2, dim=-1)
            else:
                query = gate = None
            key, value = projected["k_proj"], projected["v_proj"]

        m = metadata
        if slots is None:
            page = m.token_page_table.gather(1, (m.positions.clamp(min=0) // PAGE_TOKENS)[:, None]).squeeze(1)
            valid_pos = (m.positions >= 0).to(torch.int64)
            raw_slots = page.long() * PAGE_TOKENS + m.positions.clamp_min(0) % PAGE_TOKENS
            slots = raw_slots * valid_pos + (valid_pos - 1)
        cos, sin = position_embeddings
        key_v = key.view(tokens, kv_heads, dim)
        val_v = value.view(tokens, kv_heads, dim)
        q_rot, k_rot = apply_neox_rotary(query, key_v, cos, sin)
        self.writer(k_rot, val_v, slots, k_cache=self.key_cache, v_cache=self.value_cache)
        if self.cache_only:
            return None, None, None
        if lengths is None:
            lengths = ((m.starts + m.lengths) * (m.lengths > 0).to(m.starts.dtype)).to(m.lengths.dtype)
        return q_rot, gate, lengths

    def forward(self, hidden_states, position_embeddings, *, metadata, slots=None, lengths=None):
        if self.cache_only:
            self.write_cache(hidden_states, position_embeddings, metadata, slots=slots, lengths=lengths)
            return None
        query, gate, lengths = self.write_cache(
            hidden_states,
            position_embeddings,
            metadata,
            slots=slots,
            lengths=lengths,
        )
        attended = self.attention(
            query,
            k_cache=self.key_cache,
            v_cache=self.value_cache,
            output_gate=gate if self.attention.gated else None,
            page_table=metadata.page_table,
            cu_seqlens_q=metadata.query_start_loc,
            cache_seqlens=lengths,
        )
        if not self.attention.gated:
            values = (
                attended.view(self.tokens, self.heads * self.dim, 1)
                if self.packed
                else attended.view(self.tokens * self.heads, self.dim, 1)
            )
            gates = (
                gate.view(self.tokens, self.heads * self.dim)
                if self.packed
                else gate.view(self.tokens * self.heads, self.dim)
            )
            attended = self.output_gate(values, gates)
        return self.projections["o_proj"](attended.view(self.tokens, -1))


class ResidualNormalizedLayer(torch.nn.Module):
    def __init__(self, attn: GatedFullAttention, post_norm: RMSNorm | None, ffn: torch.nn.Module | None, *, cache_only: bool):
        super().__init__()
        self.self_attn = attn
        self.post_attention_layernorm = post_norm
        self.ffn = ffn
        self.next_input_layernorm: RMSNorm | None = None
        self.cache_only = bool(cache_only)
        self._is_sparse = isinstance(ffn, PreparedMiniCPM5Moe)

    def forward(self, hidden_states, normalized, position_embeddings, *, metadata, slots=None, lengths=None):
        if self.cache_only:
            self.self_attn.write_cache(
                normalized,
                position_embeddings=position_embeddings,
                metadata=metadata,
                slots=slots,
                lengths=lengths,
            )
            return hidden_states, None
        attended = self.self_attn(
            normalized,
            position_embeddings=position_embeddings,
            metadata=metadata,
            slots=slots,
            lengths=lengths,
        )
        normalized = self.post_attention_layernorm(attended, hidden_states)
        if self._is_sparse:
            projected = self.ffn(normalized, num_valid_tokens=metadata.live_counts[:1])
        else:
            projected = self.ffn(normalized)
        if self.next_input_layernorm is None:
            return attended + projected, None
        return projected, self.next_input_layernorm(projected, attended)


class PreparedDecoder(torch.nn.Module):
    """Execute the 28-layer MiniCPM5-15B-A2.5B gated-attention MoE decoder."""

    def __init__(
        self,
        weights,
        scratch: Scratch,
        metadata,
        pool,
        *,
        mode: str,
        scoring=None,
        vocabulary_runtime=None,
        coordinator=None,
        session,
        name: str,
        workspace,
        sample: bool = True,
        native_dense_activations: bool = False,
    ) -> None:
        super().__init__()
        if mode not in ("prefill", "decode"):
            raise ValueError(f"unsupported MiniCPM5-MoE decoder mode {mode!r}")
        if not sample and (mode != "prefill" or scoring is not None):
            raise ValueError("non-sampling MiniCPM5-MoE decoders require unscored prefill mode")

        config = weights.config
        self.config = config
        self.weights = weights
        self.scratch: Scratch | None = scratch
        self.mode = mode
        self.pool = pool
        self.sample = bool(sample)
        self.auxiliary = None
        dense_activation_mode = "quantized" if native_dense_activations else "auto"
        device = scratch.activations.device
        eps = config.rms_norm_eps

        self.embedding = PreparedEmbedding(
            weights.embed_tokens.weight,
            metadata.token_ids,
            scratch.activations,
            num_rows=metadata.live_counts[:1],
            session=session,
            name=f"{name}.embedding",
        ).functional(session=session, dynamic_inputs=True)
        inv_freq = 1.0 / (
            config.rope_theta ** (torch.arange(0, config.head_dim, 2, device=device, dtype=torch.float32) / config.head_dim)
        )
        self.inverse_frequency = persistent_copy(inv_freq)

        attention_buffers: dict[str, torch.Tensor] = {}
        last_idx = config.num_layers - 1
        self.first_input_layernorm = RMSNorm(
            weights.layer_norms[0].input_norm,
            eps,
            scratch.activations,
            scratch.activations,
            session=session,
            name=f"{name}.layer0.input_norm",
        )
        residual_example = torch.zeros_like(scratch.activations)
        prepared_layers: list[ResidualNormalizedLayer] = []

        for idx in range(config.num_layers):
            cache_only_last = (not self.sample) and (idx == last_idx)
            attn = GatedFullAttention(
                weights,
                scratch.activations,
                metadata,
                pool,
                idx,
                mode=mode,
                session=session,
                workspace=workspace,
                name=f"{name}.layer{idx}.attn",
                buffers=attention_buffers,
                cache_only=cache_only_last,
                dense_activation_mode=dense_activation_mode,
            )
            if cache_only_last:
                post_norm = None
                ffn = None
            else:
                post_norm = RMSNorm(
                    weights.layer_norms[idx].post_attention_norm,
                    eps,
                    scratch.activations,
                    scratch.activations,
                    session=session,
                    name=f"{name}.layer{idx}.post_norm",
                    residual=residual_example,
                )
                ffn_w = weights.ffn_layers[idx]
                if isinstance(ffn_w, MLPWeights):
                    ffn = PreparedMLP(
                        scratch.activations,
                        ffn_w,
                        scratch.moe.dense.gate_up,
                        scratch.moe.dense.intermediate,
                        scratch.moe.dense.output,
                        session=session,
                        name=f"{name}.layer{idx}.dense_mlp",
                        workspace=workspace,
                        activation_mode=dense_activation_mode,
                    ).functional(session=session)
                elif isinstance(ffn_w, MiniCPM5MoeWeights):
                    ffn = PreparedMiniCPM5Moe(
                        scratch.activations,
                        ffn_w,
                        config,
                        scratch.moe,
                        session=session,
                        name=f"{name}.layer{idx}.moe",
                        workspace=workspace,
                        num_valid_tokens=metadata.live_counts[:1],
                        dense_activation_mode=dense_activation_mode,
                    ).functional(session=session)
                else:
                    raise TypeError(f"unexpected MiniCPM5-MoE FFN weight payload: {type(ffn_w)!r}")

            block = ResidualNormalizedLayer(attn, post_norm, ffn, cache_only=cache_only_last)
            if idx > 0:
                in_norm = RMSNorm(
                    weights.layer_norms[idx].input_norm,
                    eps,
                    scratch.activations,
                    scratch.activations,
                    session=session,
                    name=f"{name}.layer{idx}.input_norm",
                    residual=residual_example,
                )
                prepared_layers[-1].next_input_layernorm = in_norm
            prepared_layers.append(block)

        self.layers = torch.nn.ModuleList(prepared_layers)
        self.scoring_norm = (
            None
            if scoring is None
            else RMSNorm(
                weights.norm,
                eps,
                scratch.activations,
                scratch.activations,
                session=session,
                name=f"{name}.scoring_norm",
            )
        )
        self.scoring = (
            None
            if scoring is None
            else scoring.prepare(
                scratch.activations,
                weights.head,
                vocabulary=config.vocabulary,
                session=session,
                coordinator=coordinator,
                name=f"{name}.prompt",
                workspace=workspace,
            )
        )
        self.final_norm = (
            RMSNorm(
                weights.norm,
                eps,
                scratch.hidden,
                scratch.hidden,
                session=session,
                name=f"{name}.final_norm",
            )
            if self.sample and scoring is None
            else None
        )
        self.head = (
            PreparedVocabularyProjection(
                scratch.hidden,
                weights.head,
                scratch.logits,
                scratch.logits,
                runtime=vocabulary_runtime,
                coordinator=coordinator,
                session=session,
                name=f"{name}.head",
                activation_mode=dense_activation_mode,
                workspace=workspace,
            ).functional(session=session)
            if self.sample
            else None
        )

    def release_outputs(self) -> PreparedDecoder:
        self.scratch = None
        self.auxiliary = None
        return self

    def forward(self, metadata, *, token_ids=None, input_embeddings=None):
        tokens = self.embedding(
            token_ids=metadata.token_ids if token_ids is None else token_ids,
            num_rows=metadata.live_counts[:1],
        )
        if input_embeddings is not None:
            tokens = input_embeddings
        hidden_states = tokens
        position_embeddings = rotary_embeddings(metadata.positions, self.inverse_frequency)
        page = metadata.token_page_table.gather(1, (metadata.positions.clamp(min=0) // PAGE_TOKENS)[:, None]).squeeze(1)
        valid_pos = (metadata.positions >= 0).to(torch.int64)
        raw_slots = page.long() * PAGE_TOKENS + metadata.positions.clamp_min(0) % PAGE_TOKENS
        slots = raw_slots * valid_pos + (valid_pos - 1)
        lengths = ((metadata.starts + metadata.lengths) * (metadata.lengths > 0).to(metadata.starts.dtype)).to(
            metadata.lengths.dtype
        )
        normalized = self.first_input_layernorm(hidden_states)
        for layer in self.layers:
            hidden_states, normalized = layer(
                hidden_states,
                normalized,
                position_embeddings,
                metadata=metadata,
                slots=slots,
                lengths=lengths,
            )
        if not self.sample:
            return None, None, None, None
        sample_rows = metadata.sample_indices.clamp(min=0)
        if self.scoring is not None:
            normalized_hidden = self.scoring_norm(hidden_states)
            self.scoring(normalized_hidden)
            sampled_hidden = normalized_hidden[sample_rows]
        else:
            sampled_hidden = self.final_norm(hidden_states[sample_rows])
        return sampled_hidden, self.head(sampled_hidden), None, None
