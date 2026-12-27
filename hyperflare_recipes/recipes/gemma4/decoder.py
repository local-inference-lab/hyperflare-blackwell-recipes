# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Prepared Gemma 4 decoder layers, PLE, MoE, and softcapped vocabulary projection."""

from dataclasses import dataclass
import math
import torch

from hyperflare_recipes.components.collectives import PreparedAllReduce
from hyperflare_recipes.components.embedding import PreparedEmbedding
from hyperflare_recipes.components.image_sliding_attention import compute_image_sliding_spans
from hyperflare_recipes.components.paged_resume import PreparedResume
from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.components.vocabulary import PreparedVocabularyProjection
from hyperflare_recipes.components.window_attention import commit_circular_kv

from .attention import PreparedAttention, attention_descales, cache_bindings, declaration_tensor, prepare_projection, rms_norm
from ignition.preparation.persistent import persistent_copy
from .moe import PreparedMoE


def softcap_logits(logits: torch.Tensor, softcap: float | None) -> None:
    if softcap is not None:
        logits.copy_((torch.tanh(logits.float() / softcap) * softcap).to(logits.dtype))


@dataclass(frozen=True)
class Scratch:
    activations: torch.Tensor
    normalized: torch.Tensor
    hidden: torch.Tensor
    local_logits: torch.Tensor
    logits: torch.Tensor

    @classmethod
    def allocate(
        cls,
        tokens,
        rows,
        config,
        *,
        shard: TensorParallelShard = TensorParallelShard(0, 1),
        device=None,
        examples,
    ):
        def zeros(role, shape):
            return declaration_tensor(examples, "target." + role, shape, torch.bfloat16, device)

        local_vocab = config.vocabulary_partition(shard)[2]
        return cls(
            activations=zeros("activations", (tokens, config.hidden)),
            normalized=zeros("normalized", (tokens, config.hidden)),
            hidden=zeros("hidden", (rows, config.hidden)),
            local_logits=zeros("local_logits", (rows, local_vocab)),
            logits=zeros("logits", (rows, config.vocabulary)),
        )

    def rows(self, tokens, rows):
        return Scratch(
            activations=self.activations[:tokens],
            normalized=self.normalized[:tokens],
            hidden=self.hidden[:rows],
            local_logits=self.local_logits[:rows],
            logits=self.logits[:rows],
        )


class PreparedLayer:
    def __init__(
        self,
        index: int,
        weights: dict,
        config,
        source: torch.Tensor,
        metadata,
        pool,
        *,
        shard: TensorParallelShard = TensorParallelShard(0, 1),
        runtime=None,
        coordinator=None,
        mode: str,
        session,
        name: str,
        workspace,
        examples,
        cache_metadata,
        unit_scale: torch.Tensor,
        k_descale: torch.Tensor,
        frozen_kv: bool = False,
        image_token: int | None = None,
    ):
        self.index = index
        self.config = config
        self.eps = config.rms_norm_eps
        self.is_sliding = config.is_sliding(index)
        self.input_layernorm = weights["input_layernorm"]
        self.post_attention_layernorm = weights["post_attention_layernorm"]
        self.pre_feedforward_layernorm = weights["pre_feedforward_layernorm"]
        self.post_feedforward_layernorm = weights["post_feedforward_layernorm"]
        self.layer_scalar = weights["layer_scalar"]

        tokens = source.shape[0]
        start, end = config.intermediate_range(index, shard)
        inter = end - start

        def zeros(role, shape, dtype=torch.bfloat16):
            return declaration_tensor(examples, "layer." + role, shape, dtype, source.device)

        self.normed = source
        self.self_attn = PreparedAttention(
            index,
            weights,
            config,
            self.normed,
            metadata,
            pool,
            shard=shard,
            runtime=runtime,
            coordinator=coordinator,
            mode=mode,
            session=session,
            name=name + ".self_attn",
            workspace=workspace,
            examples=examples,
            cache_metadata=cache_metadata,
            unit_scale=unit_scale,
            k_descale=k_descale,
            frozen_kv=frozen_kv,
            image_token=image_token,
        )

        self.gate_out = zeros("gate_out", (tokens, inter))
        self.up_out = zeros("up_out", (tokens, inter))
        self.mlp_act = zeros("mlp_act", (tokens, inter))
        self.mlp_partial = zeros("mlp_partial", (tokens, config.hidden))
        self.mlp_out = zeros("mlp_out", (tokens, config.hidden))
        self.gate_proj = prepare_projection(
            self.normed, weights["gate_proj"], self.gate_out, session=session, name=name + ".gate_proj", workspace=workspace
        )
        self.up_proj = prepare_projection(
            self.normed, weights["up_proj"], self.up_out, session=session, name=name + ".up_proj", workspace=workspace
        )
        self.down_proj = prepare_projection(
            self.mlp_act,
            weights["down_proj"],
            self.mlp_partial,
            session=session,
            name=name + ".down_proj",
            workspace=workspace,
        )
        self.mlp_reduce = PreparedAllReduce(
            self.mlp_partial,
            self.mlp_out,
            runtime=runtime,
            session=session,
            coordinator=coordinator,
            name=name + ".mlp_reduce",
        )

        self.moe = None
        if config.enable_moe:
            self.post_feedforward_layernorm_1 = weights["post_feedforward_layernorm_1"]
            self.moe = PreparedMoE(
                weights,
                config,
                self.normed,
                metadata.live_counts[:1],
                shard=shard,
                runtime=runtime,
                coordinator=coordinator,
                session=session,
                name=name + ".moe",
                workspace=workspace,
                examples=examples,
                )

        self.ple_gate = None
        if config.ple_dim > 0:
            self.post_per_layer_input_norm = weights["post_per_layer_input_norm"]
            self.ple_gate_out = zeros("ple_gate_out", (tokens, config.ple_dim))
            self.ple_act = zeros("ple_act", (tokens, config.ple_dim))
            self.ple_out = zeros("ple_out", (tokens, config.hidden))
            self.ple_gate = prepare_projection(
                self.normed,
                weights["per_layer_input_gate"],
                self.ple_gate_out,
                session=session,
                name=name + ".ple_gate",
                workspace=workspace,
            )
            self.ple_proj = prepare_projection(
                self.ple_act,
                weights["per_layer_projection"],
                self.ple_out,
                session=session,
                name=name + ".ple_proj",
                workspace=workspace,
            )

        for projection in (self.gate_proj, self.up_proj, self.down_proj, self.ple_gate,
                           getattr(self, "ple_proj", None)):
            if projection is not None:
                projection.functional(session=session)
        self.mlp_reduce.functional(session=session)
        if self.moe is not None:
            self.moe.functional(session=session)
        for field in ("normed", "gate_out", "up_out", "mlp_act", "mlp_partial", "mlp_out",
                      "ple_gate_out", "ple_act", "ple_out"):
            if hasattr(self, field):
                setattr(self, field, None)

    def __call__(
        self,
        hidden_states,
        cos,
        sin,
        ple_input=None,
        *,
        metadata,
        cache_metadata,
        sliding_donor=None,
        deferred_sliding=None,
        staged_positions=None,
        image_span_end=None,
        row_request=None,
    ):
        residual = hidden_states
        normalized = rms_norm(residual, self.input_layernorm, self.eps)
        attn_out = self.self_attn(
            normalized,
            cos,
            sin,
            metadata=metadata,
            cache_metadata=cache_metadata,
            sliding_donor=sliding_donor,
            deferred_sliding=deferred_sliding,
            staged_positions=staged_positions,
            image_span_end=image_span_end,
            row_request=row_request,
        )
        hidden_states = residual + rms_norm(attn_out, self.post_attention_layernorm, self.eps)
        residual = hidden_states
        normalized = rms_norm(residual, self.pre_feedforward_layernorm, self.eps)
        gate, up = self.gate_proj(normalized), self.up_proj(normalized)
        activation = torch.nn.functional.gelu(gate, approximate="tanh") * up
        mlp_out = self.mlp_reduce(self.down_proj(activation))
        if self.moe is not None:
            h_1 = rms_norm(mlp_out, self.post_feedforward_layernorm_1, self.eps)
            h_2 = self.moe(residual, num_valid_tokens=metadata.live_counts[:1])
            mlp_out = h_1 + h_2
        hidden_states = residual + rms_norm(mlp_out, self.post_feedforward_layernorm, self.eps)
        if self.ple_gate is not None and ple_input is not None:
            residual = hidden_states
            activation = torch.nn.functional.gelu(self.ple_gate(residual), approximate="tanh") * ple_input
            ple_out = self.ple_proj(activation)
            hidden_states = residual + rms_norm(ple_out, self.post_per_layer_input_norm, self.eps)
        return hidden_states * self.layer_scalar.to(hidden_states.dtype)


class _SoftcappedProjection:
    def __init__(self, projection, softcap: float | None):
        self.projection, self.softcap = projection, softcap

    def __call__(self, source):
        logits = self.projection(source)
        softcap_logits(logits, self.softcap)
        return logits


class SoftcappedResume(PreparedResume):
    def __init__(self, *args, softcap: float | None = None, **kwargs):
        super().__init__(*args, **kwargs)
        self.softcap = softcap
        self.projection = _SoftcappedProjection(self.projection, softcap)


def staged_image_sliding_spans(
    token_ids: torch.Tensor,
    positions: torch.Tensor,
    starts: torch.Tensor,
    query_start_loc: torch.Tensor,
    image_token: int,
    sliding_window: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute circular-window-rebased positions, image span ends, and request IDs."""
    image_span_end, row_request = compute_image_sliding_spans(
        token_ids, positions, query_start_loc, image_token
    )
    first = (starts - sliding_window).clamp_min(0)
    row_first = first[row_request.clamp_min(0).long()]
    staged_positions = torch.where(row_request >= 0, positions - row_first, positions)
    staged_image_span_end = torch.where(
        image_span_end >= 0, (image_span_end.long() - row_first).to(torch.int32), -1
    )
    return staged_positions, staged_image_span_end, row_request


class PreparedDecoder:
    sample: bool = True
    defer_sliding: bool = False
    mode: str = "prefill"
    audio = None

    def __init__(
        self,
        weights,
        scratch: Scratch,
        metadata,
        pool,
        *,
        mode: str,
        session,
        name: str,
        workspace,
        examples,
        runtime=None,
        coordinator=None,
        vocabulary_runtime=None,
        scoring=None,
        sample: bool = True,
        vision=None,
        audio=None,
        defer_sliding: bool | None = None,
    ):
        if not sample and mode != "prefill":
            raise ValueError("Gemma 4 non-sampling decoder requires prefill mode")
        self.defer_sliding = mode == "verify" if defer_sliding is None else bool(defer_sliding)
        if self.defer_sliding and mode not in ("verify", "extend"):
            raise ValueError("deferred circular sliding KV commits require verify or extend mode")
        if mode == "verify" and not self.defer_sliding:
            raise ValueError("verify mode requires deferred circular sliding KV commits")
        self.weights = weights
        self.scratch = scratch
        self.metadata = metadata
        self.pool = pool
        self.sample = bool(sample)
        self.mode = mode
        self.auxiliary = None
        self.vision = vision if mode == "prefill" else None
        self.audio = audio if mode == "prefill" else None
        config = weights.config
        self.config = config
        self.eps = config.rms_norm_eps
        self.softcap = config.final_logit_softcapping
        device = scratch.activations.device
        tokens = scratch.activations.shape[0]

        self.cache_metadata = cache_bindings(metadata)
        self.embedding = PreparedEmbedding(
            weights.embedding,
            metadata.token_ids,
            scratch.activations,
            num_rows=metadata.live_counts[:1],
            session=session,
            name=name + ".embedding",
        )
        self.embedding.functional(session=session, dynamic_inputs=True)
        self.embed_scale = persistent_copy(torch.tensor(config.hidden**0.5, dtype=torch.bfloat16, device=device))

        self.ple_embedding = None
        if weights.ple is not None:
            total_ple = config.num_layers * config.ple_dim
            self.ple_token_ids = torch.zeros_like(metadata.token_ids)
            self.ple_tok_raw = declaration_tensor(examples, "target.ple_embedding", (tokens, total_ple), torch.bfloat16, device)
            self.ple_proj_raw = declaration_tensor(examples, "target.ple_projection", (tokens, total_ple), torch.bfloat16, device)
            self.ple_embedding = PreparedEmbedding(
                weights.ple.embedding,
                self.ple_token_ids,
                self.ple_tok_raw,
                num_rows=metadata.live_counts[:1],
                session=session,
                name=name + ".ple_embedding",
            )
            self.ple_model_proj = prepare_projection(
                scratch.activations,
                weights.ple.projection,
                self.ple_proj_raw,
                session=session,
                name=name + ".ple_model_proj",
                workspace=workspace,
            )
            self.ple_embed_scale = persistent_copy(torch.tensor(config.ple_dim**0.5, dtype=torch.bfloat16, device=device))
            self.ple_input_scale = persistent_copy(torch.tensor(config.hidden**-0.5, dtype=torch.bfloat16, device=device))
            self.ple_combine_scale = persistent_copy(torch.tensor(math.sqrt(2.0) ** -1, dtype=torch.bfloat16, device=device))

        self.sliding_inv_freq = persistent_copy(config.rotary_inverse("sliding_attention", device))
        self.full_inv_freq = persistent_copy(config.rotary_inverse("full_attention", device))
        unit_scale, sliding_descale, full_descale = attention_descales(config, device)

        self.layers = []
        for index, layer_weights in enumerate(weights.layers):
            descale = sliding_descale if config.is_sliding(index) else full_descale
            self.layers.append(
                PreparedLayer(
                    index,
                    layer_weights,
                    config,
                    scratch.normalized,
                    metadata,
                    pool,
                    shard=weights.shard,
                    runtime=runtime,
                    coordinator=coordinator,
                    mode=mode,
                    session=session,
                    name=f"{name}.layer{index}",
                    workspace=workspace,
                    examples=examples,
                    cache_metadata=self.cache_metadata,
                    unit_scale=unit_scale,
                    k_descale=descale,
                    image_token=self.image_attention_token,
                )
            )

        self.scoring = (
            None
            if scoring is None
            else scoring.prepare(
                scratch.normalized,
                weights.head,
                vocabulary=config.vocabulary,
                session=session,
                coordinator=coordinator,
                name=name + ".prompt",
            )
        )
        if self.sample:
            self.head = PreparedVocabularyProjection(
                scratch.hidden,
                weights.head,
                scratch.local_logits,
                scratch.logits,
                runtime=vocabulary_runtime,
                coordinator=coordinator,
                session=session,
                name=name + ".head",
                activation_mode="auto",
                workspace=workspace,
            )
            self.head.functional(session=session)
        else:
            self.head = None
        if self.ple_embedding is not None:
            self.ple_embedding.functional(session=session, dynamic_inputs=True)
            self.ple_model_proj.functional(session=session)
        self.metadata = self.cache_metadata = None
        self.ple_token_ids = self.ple_tok_raw = self.ple_proj_raw = None

    @property
    def image_attention_token(self) -> int | None:
        if self.vision is not None and self.config.text.get("use_bidirectional_attention") == "vision":
            return self.vision.image_token
        return None

    def release_outputs(self):
        self.scratch = None

    def __call__(self, metadata):
        m = metadata
        cache_metadata = cache_bindings(m)
        tokens = m.token_ids.numel()
        pos = m.positions.clamp_min(0).float()[:, None]

        s_freq = pos * self.sliding_inv_freq[None, :]
        s_emb = torch.cat((s_freq, s_freq), dim=-1)
        sliding_cos, sliding_sin = s_emb.cos().bfloat16(), s_emb.sin().bfloat16()

        f_freq = pos * self.full_inv_freq[None, :]
        f_emb = torch.cat((f_freq, f_freq), dim=-1)
        full_cos, full_sin = f_emb.cos().bfloat16(), f_emb.sin().bfloat16()

        hidden = self.embedding(token_ids=m.token_ids, num_rows=m.live_counts[:1]) * self.embed_scale
        staged_positions = staged_image_span_end = row_request = None
        vision = self.vision
        if vision is not None:
            vision.inject(m, hidden)
        if self.image_attention_token is not None:
            staged_positions, staged_image_span_end, row_request = staged_image_sliding_spans(
                m.token_ids, m.positions, m.starts, m.query_start_loc,
                self.image_attention_token, self.config.sliding_window,
            )
        audio = self.audio
        if audio is not None:
            audio.inject(m, hidden)

        ple_inputs = None
        if self.ple_embedding is not None:
            ple_ids = m.token_ids
            if vision is not None or audio is not None:
                # Image and audio rows project injected features and use pad_token_id for PLE identity.
                raw_pad = self.config.text.get("pad_token_id")
                pad_token_id = 0 if raw_pad is None else raw_pad
                if vision is not None:
                    ple_ids = torch.where(ple_ids == vision.image_token, pad_token_id, ple_ids)
                if audio is not None:
                    ple_ids = torch.where(ple_ids == audio.audio_token_id, pad_token_id, ple_ids)
            valid_ple = (ple_ids >= 0) & (ple_ids < self.config.ple_vocabulary)
            ple_ids = torch.where(valid_ple, ple_ids, 0)
            ple_tok = (self.ple_embedding(token_ids=ple_ids, num_rows=m.live_counts[:1]) * self.ple_embed_scale).view(
                tokens, self.config.num_layers, self.config.ple_dim
            )
            ple_proj = (self.ple_model_proj(hidden) * self.ple_input_scale).view(
                tokens, self.config.num_layers, self.config.ple_dim
            )
            ple_proj = rms_norm(ple_proj, self.weights.ple.norm, self.eps)
            ple_inputs = (ple_proj + ple_tok) * self.ple_combine_scale

        sliding_donor = []
        deferred_sliding = [] if self.defer_sliding else None
        for index, layer in enumerate(self.layers):
            cos, sin = (sliding_cos, sliding_sin) if layer.is_sliding else (full_cos, full_sin)
            ple_layer = None if ple_inputs is None else ple_inputs[:, index, :]
            hidden = layer(
                hidden,
                cos,
                sin,
                ple_layer,
                metadata=m,
                cache_metadata=cache_metadata,
                sliding_donor=sliding_donor,
                deferred_sliding=deferred_sliding,
                staged_positions=staged_positions,
                image_span_end=staged_image_span_end,
                row_request=row_request,
            )

        if not self.sample and self.scoring is None:
            return None, None, None, None
        normalized = rms_norm(hidden, self.weights.norm, self.eps)
        if self.scoring is not None:
            for start, count, projection, reduction in self.scoring.parts:
                scores = projection(normalized[start:start + count])
                softcap_logits(scores, self.softcap)
                reduction(scores)
        if not self.sample:
            return None, None, None, None
        sampled = normalized[m.sample_indices]
        logits = self.head(sampled)
        softcap_logits(logits, self.softcap)
        return sampled, logits, deferred_sliding, None

    @staticmethod
    def commit_sliding(deferred_sliding, metadata, counts):
        for history_key, history_value, key, value in deferred_sliding:
            commit_circular_kv(key, value, history_key, history_value, metadata, counts)
