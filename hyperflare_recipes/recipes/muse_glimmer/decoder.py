# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Prepared Muse-Glimmer dense decoder (52 layers, fused RMSNorm sandwich, PreparedMLP, head + softcap)."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from ignition.preparation.persistent import persistent_copy

from hyperflare_recipes.components.collectives import PreparedAllReduce
from hyperflare_recipes.components.embedding import PreparedEmbedding, PreparedShardedEmbedding
from hyperflare_recipes.components.mlp import MLPWeights, PreparedMLP
from hyperflare_recipes.components.paged_resume import PreparedResume as _PreparedResume
from hyperflare_recipes.components.rms_norm import PreparedIndexedRMSNorm, PreparedRMSNorm
from hyperflare_recipes.components.sandwich_rms_norm import (
    post_rms_norm_residual_add,
    sandwich_rms_norm,
)
from hyperflare_recipes.components.steering import project_subspace_steering
from hyperflare_recipes.components.vocabulary import PreparedVocabularyProjection

from .attention import AttentionScratch, PreparedAttention, projection_activation_mode


@dataclass(frozen=True)
class Scratch:
    embedding: torch.Tensor
    local_embedding: torch.Tensor
    normalized: torch.Tensor
    attention: AttentionScratch
    mlp_gate_up: torch.Tensor
    mlp_act: torch.Tensor
    mlp_partial: torch.Tensor
    mlp_output: torch.Tensor
    hidden: torch.Tensor
    local_logits: torch.Tensor
    logits: torch.Tensor

    @classmethod
    def allocate(
        cls,
        config,
        shard,
        tokens: int,
        samples: int,
        device,
        *,
        kv_dtype: torch.dtype | str = torch.float8_e4m3fn,
        buffers=None,
    ) -> Scratch:
        from ignition.preparation.scratch import GraphBufferPool

        if buffers is None:
            buffers = GraphBufferPool(device, chunk_bytes=2 << 20).cursor()

        def zeros(shape, dtype=torch.bfloat16):
            return buffers.zeros(shape, dtype)

        local_hidden = config.hidden // shard.world_size
        local_inter = config.intermediate // shard.world_size
        _, _, vocab_width = config.vocabulary_partition(shard)

        embedding = zeros((tokens, config.hidden))
        local_embedding = embedding if shard.world_size == 1 else zeros((tokens, local_hidden))
        normalized = zeros((tokens, config.hidden))

        root_buffers = buffers
        attention_cursor = buffers.fork()
        attention = AttentionScratch.allocate(
            config,
            shard,
            tokens,
            device,
            requests=samples,
            kv_dtype=kv_dtype,
            buffers=attention_cursor,
        )
        feedforward_cursor = buffers.fork()
        mlp_gate_up = feedforward_cursor.zeros((tokens, 2 * local_inter), torch.bfloat16)
        mlp_act = feedforward_cursor.zeros((tokens, local_inter), torch.bfloat16)
        mlp_partial = feedforward_cursor.zeros((tokens, config.hidden), torch.bfloat16)
        mlp_output = feedforward_cursor.zeros((tokens, config.hidden), torch.bfloat16)
        root_buffers.join(attention_cursor, feedforward_cursor)

        return cls(
            embedding=embedding,
            local_embedding=local_embedding,
            normalized=normalized,
            attention=attention,
            mlp_gate_up=mlp_gate_up,
            mlp_act=mlp_act,
            mlp_partial=mlp_partial,
            mlp_output=mlp_output,
            hidden=root_buffers.zeros((samples, config.hidden), torch.bfloat16),
            local_logits=root_buffers.zeros((samples, vocab_width), torch.bfloat16),
            logits=root_buffers.zeros((samples, config.vocabulary), torch.bfloat16),
        )

    def rows(self, tokens: int, samples: int) -> Scratch:
        return type(self)(
            embedding=self.embedding[:tokens],
            local_embedding=self.local_embedding[:tokens],
            normalized=self.normalized[:tokens],
            attention=self.attention.rows(tokens),
            mlp_gate_up=self.mlp_gate_up[:tokens],
            mlp_act=self.mlp_act[:tokens],
            mlp_partial=self.mlp_partial[:tokens],
            mlp_output=self.mlp_output[:tokens],
            hidden=self.hidden[:samples],
            local_logits=self.local_logits[:samples],
            logits=self.logits[:samples],
        )


# Measured cold-DRAM NVFP4 MLP activation crossovers on Muse-Glimmer (H=6656, I=19968 / 9984):
# A16 TC-GEMV + rounded SwiGLU beats W4A4 quantized execution through M=64 on SM120
# and through M=32 on SM121, while W4A4 wins at higher batches and prefill.
_MLP_AUTO_MAX_TOKENS_SM120 = 64
_MLP_AUTO_MAX_TOKENS_SM121 = 32


def mlp_activation_ladder(device: torch.device) -> str:
    """Return the architecture MLP activation threshold ladder for ``device``."""
    if device.type == "cuda" and torch.cuda.get_device_capability(device) == (12, 1):
        return "sm121"
    return "sm120"


def _mlp_activation_mode(tokens: int, device: torch.device) -> str:
    """Select A16-admitting auto mode on low-token decode and quantized W4A4 on larger batches."""
    max_auto = (
        _MLP_AUTO_MAX_TOKENS_SM121
        if mlp_activation_ladder(device) == "sm121"
        else _MLP_AUTO_MAX_TOKENS_SM120
    )
    return "auto" if int(tokens) <= max_auto else "quantized"


class PreparedFeedForward(torch.nn.Module):
    """SwiGLU MLP backed by PreparedMLP (auto A16/SwiGLU on low-token decode, W4A4 on prefill)."""

    def __init__(
        self,
        weights,
        scratch: Scratch,
        *,
        runtime,
        coordinator,
        session,
        name: str,
        workspace,
    ) -> None:
        super().__init__()
        mlp_weights = MLPWeights(weights.mlp_gate_up, weights.mlp_down)
        self.activation_mode = _mlp_activation_mode(
            int(scratch.normalized.shape[0]),
            scratch.normalized.device,
        )
        self.mlp = PreparedMLP(
            scratch.normalized,
            mlp_weights,
            scratch.mlp_gate_up,
            scratch.mlp_act,
            scratch.mlp_partial,
            session=session,
            name=name,
            workspace=workspace,
            activation_mode=self.activation_mode,
        ).functional(session=session)
        self.reduction = (
            None
            if runtime is None
            else PreparedAllReduce(
                scratch.mlp_partial,
                scratch.mlp_output,
                runtime=runtime,
                coordinator=coordinator,
                session=session,
                name=name + ".reduce",
            ).functional(session=session)
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        flat = hidden_states.reshape(-1, hidden_states.shape[-1]).contiguous()
        out = self.mlp(flat)
        if self.reduction is not None:
            out = self.reduction(out)
        return out.view_as(hidden_states)


class PreparedDecoderLayer:
    """Prepared 4-norm centered sandwich decoder layer with fused two-stage sandwich RMSNorm."""

    def __init__(
        self,
        weights,
        scratch: Scratch,
        attention: PreparedAttention,
        mlp: PreparedFeedForward,
        *,
        rms_norm_eps: float,
        post_norm_eps: float,
        next_input_norm_weight: torch.Tensor | None = None,
        has_pre_normalized_input: bool = False,
        session,
        name: str,
    ) -> None:
        self.self_attn = attention
        self.mlp = mlp
        self.rms_norm_eps = float(rms_norm_eps)
        self.post_norm_eps = float(post_norm_eps)
        self.post_attention_norm_weight = weights.post_attention_norm
        self.pre_feedforward_norm_weight = weights.pre_feedforward_norm
        self.post_feedforward_norm_weight = weights.post_feedforward_norm
        self.next_input_norm_weight = next_input_norm_weight
        self.has_pre_normalized_input = bool(has_pre_normalized_input)
        self.input_norm = (
            None
            if self.has_pre_normalized_input
            else PreparedRMSNorm(
                scratch.embedding,
                weights.input_norm,
                scratch.normalized,
                eps=self.rms_norm_eps,
                session=session,
                name=name + ".input_norm",
                zero_centered=True,
            ).functional()
        )

    def __call__(self, hidden: torch.Tensor, incoming_normed: torch.Tensor | None = None):
        if self.has_pre_normalized_input:
            if incoming_normed is None:
                raise ValueError("pre-normalized Muse-Glimmer layer requires incoming normalized activations")
            normed = incoming_normed
        else:
            normed = self.input_norm(hidden)
        attn_out, _ = self.self_attn(normed)
        hidden, mlp_in = sandwich_rms_norm(
            attn_out,
            hidden,
            self.post_attention_norm_weight,
            self.pre_feedforward_norm_weight,
            post_eps=self.post_norm_eps,
            pre_eps=self.rms_norm_eps,
            zero_centered=True,
        )
        mlp_out = self.mlp(mlp_in)
        if self.next_input_norm_weight is not None:
            return sandwich_rms_norm(
                mlp_out,
                hidden,
                self.post_feedforward_norm_weight,
                self.next_input_norm_weight,
                post_eps=self.post_norm_eps,
                pre_eps=self.rms_norm_eps,
                zero_centered=True,
            )
        hidden = post_rms_norm_residual_add(
            mlp_out,
            hidden,
            self.post_feedforward_norm_weight,
            eps=self.post_norm_eps,
            zero_centered=True,
        )
        return hidden, None


class PreparedDecoder:
    compact_logits: bool = False
    indexed_norm: bool = False

    def __init__(
        self,
        weights,
        scratch: Scratch,
        metadata,
        pool,
        *,
        mode: str,
        runtime,
        embedding_runtime,
        vocabulary_runtime,
        coordinator,
        session,
        name: str,
        workspace,
        buffers=None,
        scoring=None,
        vocabulary_parallel: bool = False,
        compact_logits: bool = False,
        vision=None,
    ) -> None:
        self.vocabulary_parallel = bool(vocabulary_parallel)
        self.compact_logits = bool(compact_logits and vocabulary_parallel)
        self.weights = weights
        self.scratch = scratch
        self.metadata = metadata
        self.pool = pool
        self.mode = mode
        self.vision = vision if mode == "prefill" else None
        if weights.steering is not None:
            self._validate_steering_metadata(metadata, scratch.embedding.device)
        c = weights.config.text
        rms_eps = float(c["rms_norm_eps"])
        post_eps = float(c["post_norm_eps"])
        if weights.shard.world_size == 1:
            self.embedding = PreparedEmbedding(
                weights.embedding,
                metadata.token_ids,
                scratch.embedding,
                session=session,
                name=name + ".embedding",
                num_rows=metadata.live_counts[:1],
            ).functional(session=session, dynamic_inputs=True)
        else:
            self.embedding = PreparedShardedEmbedding(
                weights.embedding,
                metadata.token_ids,
                scratch.local_embedding,
                scratch.embedding,
                runtime=embedding_runtime,
                coordinator=coordinator,
                session=session,
                name=name + ".embedding",
                num_rows=metadata.live_counts[:1],
            ).functional(session=session, dynamic_inputs=True)
        unit_weight = persistent_copy(
            torch.ones((c["hidden_size"],), dtype=torch.bfloat16, device=scratch.embedding.device)
        )
        self.embedding_norm = PreparedRMSNorm(
            scratch.embedding,
            unit_weight,
            scratch.normalized,
            eps=rms_eps,
            session=session,
            name=name + ".embedding_norm",
            zero_centered=False,
        ).functional()
        self.layer_steering = tuple(
            None if weights.steering is None else weights.steering.layers.get(index)
            for index in range(len(weights.layers))
        )
        self.target_layers = () if weights.draft is None else weights.config.draft.target_layers
        num_layers = len(weights.layers)
        self.layers = []
        for index, w in enumerate(weights.layers):
            prefix = f"{name}.layer{index}"
            attention = PreparedAttention(
                index,
                w,
                weights.config,
                weights.shard,
                scratch.normalized,
                scratch.attention,
                metadata,
                pool,
                mode=mode,
                runtime=runtime,
                coordinator=coordinator,
                session=session,
                name=prefix + ".attention",
                workspace=workspace,
                buffers=buffers,
            )
            feedforward = PreparedFeedForward(
                w,
                scratch,
                runtime=runtime,
                coordinator=coordinator,
                session=session,
                name=prefix + ".mlp",
                workspace=workspace,
            )
            prev_fused = index > 0 and self.layer_steering[index - 1] is None
            fuse_with_next = index < num_layers - 1 and self.layer_steering[index] is None
            self.layers.append(
                PreparedDecoderLayer(
                    w,
                    scratch,
                    attention,
                    feedforward,
                    rms_norm_eps=rms_eps,
                    post_norm_eps=post_eps,
                    next_input_norm_weight=(
                        weights.layers[index + 1].input_norm if fuse_with_next else None
                    ),
                    has_pre_normalized_input=prev_fused,
                    session=session,
                    name=prefix,
                )
            )
        self.context_capture = None
        if self.target_layers:
            from hyperflare_recipes.components.dflash2 import PreparedContextCapture

            self.context_capture = PreparedContextCapture(
                metadata,
                len(self.target_layers) * c["hidden_size"],
                weights.config.draft.attention.window,
                compact_prefill=mode == "prefill",
            ).functional()
        self.auxiliary_shape = (
            (scratch.embedding.shape[0], 0)
            if self.context_capture is None
            else self.context_capture.shape
        )
        self.auxiliary = (
            None
            if self.context_capture is None
            else torch.zeros(self.auxiliary_shape, dtype=torch.bfloat16, device=scratch.embedding.device)
        )
        self.scoring = (
            None
            if scoring is None
            else scoring.prepare(
                scratch.embedding,
                weights.head,
                vocabulary=weights.config.vocabulary,
                session=session,
                coordinator=coordinator,
                name=name + ".prompt",
            )
        )
        if self.scoring is not None:
            self.scoring.parts = [
                (
                    start,
                    count,
                    SoftcappedProjection(projection, c["output_multiplier"], c["final_logit_softcapping"]),
                    reduction,
                )
                for start, count, projection, reduction in self.scoring.parts
            ]
        if self.scoring is not None or self.compact_logits:
            self.indexed_norm = False
            self.norm = PreparedRMSNorm(
                scratch.embedding,
                weights.norm,
                scratch.normalized,
                eps=rms_eps,
                session=session,
                name=name + ".norm",
                zero_centered=False,
            ).functional()
        else:
            self.indexed_norm = True
            self.norm = PreparedIndexedRMSNorm(
                scratch.embedding,
                metadata.sample_indices,
                weights.norm,
                scratch.hidden,
                eps=rms_eps,
                session=session,
                name=name + ".norm",
                zero_centered=False,
            ).functional()
        tokens = scratch.embedding.shape[0]
        if self.compact_logits:
            if tokens > scratch.local_logits.shape[0]:
                raise ValueError("compact_logits requires local_logits capacity covering token rows")
            head_source = scratch.normalized
            head_local = scratch.local_logits[:tokens]
            head_out = head_local
        else:
            head_source = scratch.hidden
            head_local = scratch.local_logits
            head_out = scratch.local_logits if self.vocabulary_parallel else scratch.logits
        self.head = PreparedVocabularyProjection(
            head_source,
            weights.head,
            head_local,
            head_out,
            runtime=vocabulary_runtime,
            coordinator=coordinator,
            session=session,
            name=name + ".head",
            activation_mode=projection_activation_mode(weights.head),
            gather=not self.vocabulary_parallel,
            buffers=buffers,
            workspace=workspace,
        ).functional(session=session)
        self.local_logits = (
            head_local
            if (self.vocabulary_parallel or weights.shard.world_size > 1)
            else scratch.logits
        )
        self.output_multiplier = float(c["output_multiplier"])
        self.softcap = float(c["final_logit_softcapping"])

    @staticmethod
    def _validate_steering_metadata(metadata, device: torch.device) -> None:
        tokens = int(metadata.token_ids.numel())
        scale = getattr(metadata, "steering_scale", None)
        if scale is None:
            raise ValueError("steering-enabled Muse-Glimmer decoder requires metadata.steering_scale")
        if scale.shape != (tokens, 1) or scale.dtype != torch.float32 or scale.device != device:
            raise ValueError(
                f"metadata.steering_scale must be FP32 {(tokens, 1)} on {device}, "
                f"got {scale.dtype} {tuple(scale.shape)} on {scale.device}"
            )

    @staticmethod
    def _apply_layer_steering(hidden: torch.Tensor, steering, token_scale: torch.Tensor) -> torch.Tensor:
        return project_subspace_steering(
            hidden,
            steering.basis,
            steering.strength,
            token_scale,
            read_input=hidden if steering.read_basis is not None else None,
            read_basis=steering.read_basis,
            inplace=True,
        )

    def release_outputs(self) -> None:
        self.scratch = None
        self.auxiliary = None
        self.metadata = None
        self.local_logits = None

    def __call__(self, metadata=None):
        m = self.metadata if metadata is None else metadata
        if self.weights.steering is not None:
            self._validate_steering_metadata(m, m.token_ids.device)
        hidden = self.embedding_norm(
            self.embedding(token_ids=m.token_ids, num_rows=m.live_counts[:1])
        )
        if self.vision is not None:
            self.vision.inject(m, hidden)
        capture = None if self.context_capture is None else self.context_capture.begin(m)
        records = [] if self.mode == "verify" else None
        pending_input = None
        for index, layer in enumerate(self.layers):
            layer_records = [] if records is not None else None
            layer.self_attn._active_metadata = m
            layer.self_attn._active_records = layer_records
            try:
                if isinstance(layer, PreparedDecoderLayer):
                    hidden, pending_input = layer(hidden, pending_input)
                else:
                    hidden = layer(hidden)
            finally:
                layer.self_attn._active_metadata = None
                layer.self_attn._active_records = None
            steering = self.layer_steering[index]
            if steering is not None:
                hidden = self._apply_layer_steering(hidden, steering, m.steering_scale)
            if records is not None:
                records.append(layer_records[0] if layer_records else None)
            if capture is not None and index in self.target_layers:
                column = self.target_layers.index(index) * hidden.shape[-1]
                capture = self.context_capture(capture, hidden, column)
        if pending_input is not None:
            raise RuntimeError("Muse-Glimmer decoder ended with an unconsumed pre-normalized input")
        auxiliary = None if capture is None else capture[0]
        if self.scoring is not None:
            normalized = self.norm(hidden)
            self.scoring(normalized)
            sampled = normalized[m.sample_indices].contiguous()
        elif self.compact_logits:
            sampled = self.norm(hidden)
        elif self.indexed_norm:
            sampled = self.norm(hidden, m.sample_indices)
        else:
            sampled = self.norm(hidden[m.sample_indices]).contiguous()
        logits = self.head(sampled)
        logits = torch.tanh(logits * self.output_multiplier / self.softcap) * self.softcap
        return sampled, logits, auxiliary, records

    def commit(self, counts: torch.Tensor, records=None, metadata=None) -> None:
        if records is None:
            return
        for layer, record in zip(self.layers, records, strict=True):
            if record is not None:
                layer.self_attn.commit(counts, record, metadata=metadata)

    def scratch_tensors(self):
        return tuple(layer.self_attn.scratch_tensors() for layer in self.layers)


class SoftcappedProjection:
    def __init__(self, projection, multiplier: float, softcap: float) -> None:
        self.projection = projection
        self.multiplier = float(multiplier)
        self.softcap = float(softcap)

    def __call__(self, source: torch.Tensor) -> torch.Tensor:
        value = self.projection(source)
        return torch.tanh(value * self.multiplier / self.softcap) * self.softcap


class PreparedResume(_PreparedResume):
    def __init__(self, weights, *args, **kwargs) -> None:
        kwargs.setdefault("activation_mode", projection_activation_mode(weights.head))
        super().__init__(weights, *args, **kwargs)
        c = weights.config.text
        self.projection = SoftcappedProjection(
            self.projection, c["output_multiplier"], c["final_logit_softcapping"]
        )
