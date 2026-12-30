# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Prepared MiniCPM-o 5.5 hybrid GDN, full-attention, and sparse MoE decoder layers."""

from __future__ import annotations

from copy import copy
from dataclasses import dataclass

import torch

from hyperflare_recipes.components.embedding import PreparedEmbedding
from hyperflare_recipes.components.gated_delta import GDNScratch, PreparedGDN
from hyperflare_recipes.components.head_gate import PreparedHeadGate
from hyperflare_recipes.components.head_norm_rope import qk_head_norm_rope_kv_write
from hyperflare_recipes.components.linear import prepare_projection
from hyperflare_recipes.components.paged_attention import PreparedPagedAttention
from hyperflare_recipes.components.paged_batch import rotary_offset_region, rotary_positions
from hyperflare_recipes.components.recurrent import DeltaMetadata
from hyperflare_recipes.components.rms_norm import PreparedRMSNorm
from hyperflare_recipes.components.tensor_fp8 import TensorFP8Projection, TensorFP8Weight
from hyperflare_recipes.components.vocabulary import PreparedVocabularyProjection
from ignition.preparation.persistent import persistent_copy
from ignition.preparation.quantization import linear_format

from .config import ModelConfig, PAGE_TOKENS, rotary_axes, rotary_sections
from .moe import MiniCPMMoeScratch, PreparedMiniCPMMoe


@dataclass(frozen=True)
class Scratch:
    """Preparation and tuning scratch buffers released before forward compilation."""

    activations: torch.Tensor
    hidden: torch.Tensor
    logits: torch.Tensor
    gdn: GDNScratch
    moe: MiniCPMMoeScratch
    quantized: torch.Tensor

    @classmethod
    def allocate(cls, tokens: int, rows: int, config: ModelConfig, device) -> Scratch:
        def zeros(shape: tuple[int, ...]) -> torch.Tensor:
            return torch.zeros(shape, dtype=torch.bfloat16, device=device)

        has_tensor_fp8 = any(
            linear_format(config.quantization, name) == "tensor_fp8" for name in config.quantization
        )
        quantized_width = (
            max(
                config.hidden,
                config.text["num_attention_heads"] * config.text["head_dim"],
                config.gdn_value_dim,
                config.shared_intermediate,
            )
            if has_tensor_fp8
            else 0
        )
        quantized = torch.zeros((tokens * quantized_width,), dtype=torch.uint8, device=device)
        return cls(
            activations=zeros((tokens, config.hidden)),
            hidden=zeros((rows, config.hidden)),
            logits=zeros((rows, config.vocabulary)),
            gdn=GDNScratch.allocate(
                tokens,
                device,
                hidden_size=config.hidden,
                key_heads=config.gdn_key_heads,
                value_heads=config.gdn_value_heads,
                pack_ba=config.pack_gdn_inputs,
            ),
            moe=MiniCPMMoeScratch.allocate(tokens, config, device),
            quantized=quantized,
        )

    def rows(self, tokens: int, rows: int) -> Scratch:
        return Scratch(
            activations=self.activations[:tokens],
            hidden=self.hidden[:rows],
            logits=self.logits[:rows],
            gdn=self.gdn.rows(tokens),
            moe=self.moe.rows(tokens),
            quantized=self.quantized,
        )


def rotary_embeddings(positions, inverse_frequency, axes=None, position_axes=None):
    """Cosine and sine rotary tables for 1D token indices or 3-axis M-RoPE positions."""
    if positions.ndim == 1:
        frequency = positions.float()[:, None] * inverse_frequency[None, :]
    else:
        columns = positions.expand(-1, position_axes) if positions.shape[1] == 1 else positions
        frequency = columns[:, axes].float() * inverse_frequency[None, :]
    embedding = torch.cat((frequency, frequency), dim=-1)
    return embedding.cos().bfloat16(), embedding.sin().bfloat16()


class RMSNorm(torch.nn.Module):
    def __init__(self, canonical, source, output, *, session, name, residual=None):
        super().__init__()
        self.operation = PreparedRMSNorm(
            source,
            canonical.weight,
            output,
            eps=canonical.eps,
            zero_centered=True,
            session=session,
            name=name,
            residual=residual,
        ).functional()

    def forward(self, source, residual=None):
        return self.operation(source, residual)


class ResidualNormalizedLayer(torch.nn.Module):
    """Execute one GDN or full-attention branch followed by sparse MoE with residual fusion."""

    def __init__(self, layer, *, cache_only: bool = False):
        super().__init__()
        self.layer = layer
        self.next_input_layernorm = None
        self.cache_only = bool(cache_only)

    def forward(
        self,
        hidden_states,
        normalized,
        position_embeddings,
        *,
        metadata,
        delta,
        slots=None,
        lengths=None,
        partitions=None,
    ):
        layer = self.layer
        if self.cache_only:
            layer.self_attn.write_cache(
                normalized,
                position_embeddings=position_embeddings,
                metadata=metadata,
                slots=slots,
                lengths=lengths,
            )
            return hidden_states, None
        if layer.block_type == "linear_attention":
            attended = layer.linear_attn(normalized, metadata=delta, partitions=partitions)
        else:
            attended, _ = layer.self_attn(
                normalized,
                position_embeddings=position_embeddings,
                metadata=metadata,
                slots=slots,
                lengths=lengths,
            )
        normalized = layer.post_attention_layernorm(attended, hidden_states)
        projected = layer.mlp(normalized, num_valid_tokens=metadata.live_counts[:1])
        if self.next_input_layernorm is None:
            return attended + projected, None
        return projected, self.next_input_layernorm(projected, attended)


def _module_copy(module):
    result = copy(module)
    result._modules = module._modules.copy()
    return result


class RecurrentAttention(torch.nn.Module):
    def __init__(self, operation):
        super().__init__()
        self.operation = operation

    def forward(self, hidden_states, *, metadata, partitions=None, **kwargs):
        return self.operation(hidden_states, records=None, metadata=metadata, partitions=partitions)


def _attention_query_dtype(source, metadata, mode: str, head_dim: int, kv_cache_dtype: str = "fp8"):
    if (
        kv_cache_dtype == "fp8"
        and mode == "prefill"
        and source.shape[0] >= 128
        and head_dim == 256
        and metadata.page_table.shape[0] == 1
        and torch.cuda.get_device_capability(source.device) in ((12, 0), (12, 1))
    ):
        return torch.float8_e4m3fn
    return torch.bfloat16


class FullAttention(torch.nn.Module):
    def __init__(
        self,
        module,
        weights,
        source,
        metadata,
        pool,
        layer: int,
        *,
        mode: str,
        session,
        workspace,
        name: str,
        buffers: dict[str, torch.Tensor],
        projection_staging=None,
        cache_only: bool = False,
        dense_activation_mode: str = "auto",
    ):
        super().__init__()
        from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5RMSNorm
        from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import Qwen3_5MoeRMSNorm

        self.canonical = module
        self.cache_only = bool(cache_only)
        config = weights.config
        self.heads = config.text["num_attention_heads"]
        self.kv_heads = config.text["num_key_value_heads"]
        self.dim = config.text["head_dim"]
        q_norm, k_norm = module.q_norm, module.k_norm
        zero_centered_types = (Qwen3_5MoeRMSNorm, Qwen3_5RMSNorm)
        if (
            not isinstance(q_norm, (*zero_centered_types, torch.nn.RMSNorm))
            or type(q_norm) is not type(k_norm)
            or type(q_norm.eps) not in (int, float)
            or not (q_norm.eps >= 0)
            or q_norm.eps != k_norm.eps
            or q_norm.weight.shape != (self.dim,)
            or k_norm.weight.shape != (self.dim,)
            or not q_norm.weight.is_contiguous()
            or not k_norm.weight.is_contiguous()
        ):
            raise ValueError(
                "FullAttention fused Q/K RMSNorm requires matching Qwen3_5MoeRMSNorm, Qwen3_5RMSNorm, "
                "or torch.nn.RMSNorm modules with contiguous head_dim weights and nonnegative eps"
            )
        self._qk_norm_zero_centered = isinstance(q_norm, zero_centered_types)
        tokens, device = source.shape[0], source.device
        self.tokens = tokens

        def empty(field: str, width: int, dtype=torch.bfloat16):
            if field not in buffers:
                buffers[field] = torch.zeros((tokens, width), dtype=dtype, device=device)
            elif buffers[field].dtype != dtype:
                raise ValueError(
                    f"shared attention buffer {field!r} has dtype {buffers[field].dtype}, expected {dtype}"
                )
            return buffers[field][:tokens]

        prefix = f"layers.{layer}.self_attn."
        packed = prefix + "qgkv_proj" in weights.projections
        self.packed = packed
        if packed:
            q_width, kv_width = self.heads * self.dim, self.kv_heads * self.dim
            qgkv = empty("qgkv", 2 * q_width + 2 * kv_width)
            query, gate, key, value = qgkv.split((q_width, q_width, kv_width, kv_width), dim=-1)
            query, gate = (part.view(tokens, self.heads, self.dim) for part in (query, gate))
            inputs = (("qgkv_proj", source, qgkv),)
        else:
            if not self.cache_only:
                qg = empty("qg", 2 * self.heads * self.dim)
                query, gate = qg.view(tokens, self.heads, 2 * self.dim).chunk(2, dim=-1)
            if prefix + "kv_proj" in weights.projections:
                kv = empty("kv", 2 * self.kv_heads * self.dim)
                key, value = kv.chunk(2, dim=-1)
                inputs = (("kv_proj", source, kv),)
            else:
                key, value = (empty(field, self.kv_heads * self.dim) for field in ("k", "v"))
                inputs = (("k_proj", source, key), ("v_proj", source, value))
            if not self.cache_only:
                inputs = (("q_proj", source, qg), *inputs)

        query_dtype = _attention_query_dtype(source, metadata, mode, self.dim, config.kv_cache_dtype)
        self.query_dtype = query_dtype

        def projection(field: str, proj_in, proj_out):
            weight = weights.projections[prefix + field]
            if isinstance(weight, TensorFP8Weight):
                return TensorFP8Projection(
                    proj_in,
                    weight,
                    proj_out,
                    session=session,
                    name=f"{name}.{field}",
                    staging=projection_staging,
                ).functional(session=session)
            return prepare_projection(
                proj_in,
                weight,
                proj_out,
                activation_mode=dense_activation_mode,
                session=session,
                name=f"{name}.{field}",
                workspace=workspace,
            ).functional(session=session)

        key_cache, value_cache = pool.attention(layer, config)
        if (
            key_cache.ndim != 4
            or value_cache.shape != key_cache.shape
            or value_cache.stride() != key_cache.stride()
            or value_cache.dtype != key_cache.dtype
            or key_cache.shape[1] != PAGE_TOKENS
            or key_cache.shape[2:] != (self.kv_heads, self.dim)
            or key_cache.stride(3) != 1
            or key_cache.dtype not in (torch.float8_e4m3fn, torch.bfloat16)
        ):
            raise ValueError(
                "FullAttention requires matching 4D [pages, PAGE_TOKENS, kv_heads, head_dim] FP8/BF16 KV caches"
            )
        self.key_cache, self.value_cache = key_cache, value_cache

        if self.cache_only:
            self.input_projections = tuple(field for field, _, _ in inputs)
            self.projections = {field: projection(field, proj_in, proj_out) for field, proj_in, proj_out in inputs}
            self.attention = None
            self.output_gate = None
            return

        q = empty("q", self.heads * self.dim, query_dtype).view(tokens, self.heads, self.dim)
        attended = empty("attended", self.heads * self.dim)
        output = empty("output", config.hidden)
        operands = (*inputs, ("o_proj", attended, output))
        self.input_projections = tuple(field for field, _, _ in operands[:-1])
        self.projections = {field: projection(field, proj_in, proj_out) for field, proj_in, proj_out in operands}
        lengths_example = torch.zeros_like(metadata.lengths)
        attention = PreparedPagedAttention(
            q,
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
        if query_dtype == torch.float8_e4m3fn and attention.tma is None:
            raise ValueError("FP8 MiniCPM-o prefill queries require the prepared TMA attention path")
        self.attention = attention.functional(
            session=session,
            cache_seqlens=None,
            page_table=None,
            cu_seqlens_q=None,
        )
        self.output_gate = None
        if mode != "prefill":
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
            if not self.cache_only:
                query, gate = (part.view(tokens, heads, dim) for part in (query, gate))
        else:
            if not self.cache_only:
                query, gate = projected["q_proj"].view(tokens, heads, 2 * dim).chunk(2, dim=-1)
            if "kv_proj" in projected:
                key, value = projected["kv_proj"].chunk(2, dim=-1)
            else:
                key, value = projected["k_proj"], projected["v_proj"]

        m = metadata
        if slots is None:
            page = m.token_page_table.gather(1, (m.positions.clamp(min=0) // PAGE_TOKENS)[:, None]).squeeze(1)
            slots = torch.where(m.positions >= 0, page.long() * PAGE_TOKENS + m.positions % PAGE_TOKENS, -1)
        cosine, sine = position_embeddings
        key, value = key.view(tokens, kv_heads, dim), value.view(tokens, kv_heads, dim)
        q = None if self.cache_only else torch.empty((tokens, heads, dim), dtype=self.query_dtype, device=hidden_states.device)
        qk_head_norm_rope_kv_write(
            None if self.cache_only else query,
            key,
            value,
            None if self.cache_only else self.canonical.q_norm.weight,
            self.canonical.k_norm.weight,
            cosine,
            sine,
            slots,
            q,
            self.key_cache,
            self.value_cache,
            eps=self.canonical.k_norm.eps,
            zero_centered=self._qk_norm_zero_centered,
        )
        if self.cache_only:
            return None, None, None
        if lengths is None:
            lengths = torch.where(m.lengths > 0, m.starts + m.lengths, 0).to(m.lengths.dtype)
        return q, gate, lengths

    def forward(self, hidden_states, position_embeddings, *, metadata, slots=None, lengths=None, **kwargs):
        if self.cache_only:
            self.write_cache(hidden_states, position_embeddings, metadata, slots=slots, lengths=lengths)
            return None, None
        query, gate, lengths = self.write_cache(
            hidden_states,
            position_embeddings,
            metadata,
            slots=slots,
            lengths=lengths,
        )
        attended = self.attention(
            query,
            output_gate=gate if self.attention.gated else None,
            page_table=metadata.page_table,
            cu_seqlens_q=metadata.query_start_loc,
            cache_seqlens=lengths,
        )
        if not self.attention.gated:
            if self.output_gate is None:
                attended.mul_(gate.reshape_as(attended).sigmoid())
            else:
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
                self.output_gate(values, gates)
        return self.projections["o_proj"](attended.flatten(1)), None


class PreparedDecoder:
    def __init__(
        self,
        weights,
        scratch: Scratch,
        metadata,
        pool,
        *,
        mode: str,
        vocabulary_runtime,
        coordinator,
        session,
        name: str,
        workspace,
        scoring=None,
        sample: bool = True,
        partitions=None,
        native_dense_activations: bool = False,
        audio=None,
        vision=None,
    ):
        if not sample and (mode != "prefill" or scoring is not None):
            raise ValueError("non-sampling decoders require unscored prefill mode")
        if mode == "extend" and partitions is None:
            raise ValueError("MiniCPM-o extend decoder requires role partitions for recurrent layers")
        self.mode = mode
        self.sample = bool(sample)
        self.weights = weights
        self.scratch: Scratch | None = scratch
        self.metadata = metadata
        self.pool = pool
        self.audio = audio
        self.vision = vision
        dense_activation_mode = "quantized" if native_dense_activations else "auto"

        self.embedding = PreparedEmbedding(
            weights.tree.embed_tokens.weight,
            metadata.token_ids,
            scratch.activations,
            num_rows=metadata.live_counts[:1],
            session=session,
            name=f"{name}.embedding",
        ).functional(session=session, dynamic_inputs=True)
        delta_example = DeltaMetadata.allocate(
            metadata.starts.numel(),
            scratch.activations.device,
            verification_columns=1,
        )

        config, source = weights.config, scratch.activations

        def zeros(shape: tuple[int, ...], dtype=None):
            resolved = source.dtype if dtype is None else dtype
            return torch.zeros(shape, dtype=resolved, device=source.device)

        query_dtype = _attention_query_dtype(source, metadata, mode, config.text["head_dim"], config.kv_cache_dtype)
        q_width = config.text["num_attention_heads"] * config.text["head_dim"]
        kv_width = config.text["num_key_value_heads"] * config.text["head_dim"]
        attention_buffers = {
            "q": zeros((source.shape[0], q_width), query_dtype),
            "attended": zeros((source.shape[0], q_width)),
            "output": zeros((source.shape[0], config.hidden)),
        }
        attention_prefixes = tuple(
            f"layers.{i}.self_attn." for i, kind in enumerate(config.layers) if kind == "full_attention"
        )
        packed = tuple(prefix + "qgkv_proj" in weights.projections for prefix in attention_prefixes)
        if any(packed):
            attention_buffers["qgkv"] = zeros((source.shape[0], 2 * q_width + 2 * kv_width))
        if not all(packed):
            attention_buffers["qg"] = zeros((source.shape[0], 2 * q_width))
        separate = tuple(
            prefix for prefix, is_packed in zip(attention_prefixes, packed, strict=True) if not is_packed
        )
        if any(prefix + "kv_proj" in weights.projections for prefix in separate):
            attention_buffers["kv"] = zeros((source.shape[0], 2 * kv_width))
        if any(prefix + "kv_proj" not in weights.projections for prefix in separate):
            for field in ("k", "v"):
                attention_buffers[field] = zeros((source.shape[0], kv_width))

        normalized = torch.empty((source.shape[0], config.hidden), dtype=torch.bfloat16, device=source.device)
        last_index = len(weights.tree.layers) - 1
        cache_only_last = (
            not self.sample
            and last_index >= 0
            and weights.tree.layers[last_index].block_type == "full_attention"
        )

        self.layers: list[ResidualNormalizedLayer] = []
        previous_attended = None
        for index, original in enumerate(weights.tree.layers):
            layer = _module_copy(original)
            prefix = f"layers.{index}."
            is_cache_only = cache_only_last and index == last_index
            layer.input_layernorm = RMSNorm(
                original.input_layernorm,
                scratch.moe.output if index else source,
                normalized,
                session=session,
                name=f"{name}.{prefix}input_layernorm",
                residual=previous_attended if index else None,
            )
            if original.block_type == "linear_attention":
                inputs = (
                    ("in_proj_qkvzba",)
                    if prefix + "linear_attn.in_proj_qkvzba" in weights.projections
                    else ("in_proj_qkvz", "in_proj_ba")
                    if prefix + "linear_attn.in_proj_qkvz" in weights.projections
                    else ("in_proj_qkv", "in_proj_z", "in_proj_ba")
                )
                projections = {
                    field: weights.projections[prefix + "linear_attn." + field]
                    for field in (*inputs, "out_proj")
                }
                gdn_mode = "prefill" if mode == "extend" else mode
                layer.linear_attn = RecurrentAttention(
                    PreparedGDN(
                        original.linear_attn,
                        projections,
                        source,
                        scratch.gdn,
                        pool.recurrent(index),
                        delta_example,
                        mode=gdn_mode,
                        session=session,
                        records=None,
                        partitions=partitions,
                        name=f"{name}.{prefix}gdn",
                        workspace=workspace,
                        projection_workspace=workspace,
                        projection_staging=scratch.quantized,
                        dense_activation_mode=dense_activation_mode,
                        gdn_buffers=None,
                    ).functional(session=session, dynamic_metadata=True)
                )
            else:
                layer.self_attn = FullAttention(
                    original.self_attn,
                    weights,
                    source,
                    metadata,
                    pool,
                    index,
                    mode=mode,
                    session=session,
                    workspace=workspace,
                    name=f"{name}.{prefix}attention",
                    buffers=attention_buffers,
                    projection_staging=scratch.quantized,
                    cache_only=is_cache_only,
                    dense_activation_mode=dense_activation_mode,
                )
            if is_cache_only:
                self.layers.append(ResidualNormalizedLayer(layer, cache_only=True))
                continue
            attended = (
                scratch.gdn.output
                if original.block_type == "linear_attention"
                else attention_buffers["output"]
            )
            layer.post_attention_layernorm = RMSNorm(
                original.post_attention_layernorm,
                attended,
                normalized,
                session=session,
                name=f"{name}.{prefix}post_attention_layernorm",
                residual=source,
            )
            layer.mlp = PreparedMiniCPMMoe(
                source,
                weights.moe_layers[index],
                config,
                scratch.moe,
                session=session,
                name=f"{name}.{prefix}mlp",
                workspace=workspace,
                num_valid_tokens=metadata.live_counts[:1],
                dense_activation_mode=dense_activation_mode,
            ).functional(session=session)
            self.layers.append(ResidualNormalizedLayer(layer))
            previous_attended = attended

        for left, right in zip(self.layers, self.layers[1:]):
            left.next_input_layernorm = right.layer.input_layernorm

        rotary = config.text["rope_parameters"]
        dim = int(config.text["head_dim"] * rotary["partial_rotary_factor"])
        self.inverse_frequency = persistent_copy(
            1.0
            / (
                rotary["rope_theta"]
                ** (torch.arange(0, dim, 2, device=source.device, dtype=torch.float32) / dim)
            )
        )
        self.rope_axes = None
        self.position_axes = None
        if rotary_offset_region(pool) is not None:
            self.rope_axes = persistent_copy(rotary_axes(rotary, dim // 2).to(source.device))
            self.position_axes = len(rotary_sections(rotary))

        self.final_norm = RMSNorm(
            weights.tree.norm,
            scratch.hidden,
            scratch.hidden,
            session=session,
            name=f"{name}.final_norm",
        )
        self.scoring_norm = (
            None
            if scoring is None
            else RMSNorm(
                weights.tree.norm,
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
            )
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
        self.auxiliary = None
        self.record_layers = ()
        self.metadata = None

    def release_outputs(self) -> None:
        self.scratch = None
        self.auxiliary = None

    def _delta_metadata(self, metadata) -> DeltaMetadata:
        sequences = metadata.starts.numel()
        active = metadata.lengths > 0
        state_indices = torch.zeros((sequences, 1), dtype=torch.int64, device=metadata.starts.device)
        state_indices[:, 0].copy_(metadata.state_rows)
        return DeltaMetadata(
            metadata.query_start_loc,
            torch.where(active, metadata.state_rows, -1),
            metadata.starts == 0,
            torch.ones((sequences,), dtype=torch.int32, device=metadata.starts.device),
            state_indices,
            torch.where(metadata.starts > 0, metadata.state_rows, 0),
            metadata.state_rows,
            torch.zeros((sequences,), dtype=torch.int64, device=metadata.starts.device),
            torch.zeros((sequences,), dtype=torch.int32, device=metadata.starts.device),
            metadata.live_counts[1:],
            metadata.live_counts[:1],
        )

    def __call__(self, metadata=None, *, partitions=None):
        if metadata is None:
            raise ValueError("MiniCPM-o decoder requires metadata")
        m = metadata
        d = self._delta_metadata(metadata)
        position_embeddings = rotary_embeddings(
            rotary_positions(m),
            self.inverse_frequency,
            self.rope_axes,
            self.position_axes,
        )
        page = m.token_page_table.gather(1, (m.positions.clamp(min=0) // PAGE_TOKENS)[:, None]).squeeze(1)
        slots = torch.where(m.positions >= 0, page.long() * PAGE_TOKENS + m.positions % PAGE_TOKENS, -1)
        lengths = torch.where(m.lengths > 0, m.starts + m.lengths, 0).to(m.lengths.dtype)
        hidden = self.embedding(token_ids=m.token_ids, num_rows=m.live_counts[:1])
        if self.vision is not None:
            self.vision.inject(m, hidden)
        if self.audio is not None:
            self.audio.inject(m, hidden)
        normalized = self.layers[0].layer.input_layernorm(hidden)
        for layer in self.layers:
            hidden, normalized = layer(
                hidden,
                normalized,
                position_embeddings=position_embeddings,
                metadata=m,
                delta=d,
                slots=slots,
                lengths=lengths,
                partitions=partitions,
            )
        if not self.sample:
            return None, None, None, None
        if self.scoring is not None:
            normalized_hidden = self.scoring_norm(hidden)
            self.scoring(normalized_hidden)
            sampled_hidden = normalized_hidden[m.sample_indices]
        else:
            sampled_hidden = self.final_norm(hidden[m.sample_indices])
        return sampled_hidden, self.head(sampled_hidden), None, None
