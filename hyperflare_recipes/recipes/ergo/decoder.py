# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Prepared functional Ergo decoder with FP32 residual stream and TP-sharded FP32 logits."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from hyperflare_recipes.components.collectives import ConcurrentAllReduce
from hyperflare_recipes.components.embedding import PreparedShardedEmbedding
from hyperflare_recipes.components.linear import QuantizedProjection, UnquantizedProjection
from hyperflare_recipes.components.vocabulary import PreparedVocabularyProjection
from ignition.preparation.examples import declaration_tensor
from ignition.preparation.persistent import persistent_copy, persistent_empty
from ignition.preparation.tensor_metadata import record_numeric_tensor

from .attention import PreparedAttention, rotary_inv_freq
from .moe import PreparedDenseMLP, PreparedMoE
from .residual import PreparedInitialRMSNorm, PreparedResidualBoundary


@dataclass(frozen=True)
class Scratch:
    logits: torch.Tensor
    local_logits: torch.Tensor
    tokens: int

    @classmethod
    def allocate(cls, config, shard, tokens: int, samples: int, device, *, examples):
        width = config.vocabulary_partition(shard)[2]
        return cls(
            logits=declaration_tensor(examples, "ergo.decoder.logits", (samples, config.vocabulary), torch.float32, device),
            local_logits=declaration_tensor(examples, "ergo.decoder.local_logits", (samples, width), torch.float32, device),
            tokens=tokens,
        )

    def rows(self, tokens: int, samples: int) -> Scratch:
        return Scratch(self.logits[:samples], self.local_logits[:samples], tokens)


class PreparedLayer(torch.nn.Module):
    def __init__(
        self,
        index: int,
        weights,
        next_norm_weight: torch.Tensor,
        config,
        shard,
        source: torch.Tensor,
        residual: torch.Tensor,
        metadata,
        pool,
        *,
        mode: str,
        runtime,
        route_runtime,
        coordinator,
        session,
        name: str,
        workspace,
        examples,
        inv_freq: torch.Tensor,
        unit_scale: torch.Tensor,
        overlap: bool = True,
        expert_parallel: bool = False,
        expert_offset: torch.Tensor | None = None,
    ):
        super().__init__()
        self.index = index
        self.is_moe = config.is_moe_layer(index)
        self.attention = PreparedAttention(
            index,
            weights.attention,
            config,
            shard,
            source,
            metadata,
            pool,
            mode=mode,
            runtime=runtime,
            coordinator=coordinator,
            session=session,
            name=name + ".attention",
            workspace=workspace,
            examples=examples,
            inv_freq=inv_freq,
            unit_scale=unit_scale,
            pipeline_prefill=bool(mode == "prefill" and self.is_moe and expert_parallel and overlap),
        )
        if self.is_moe:
            self.feed_forward = PreparedMoE(
                weights.feed_forward,
                config,
                shard,
                source,
                metadata,
                runtime=runtime,
                route_runtime=route_runtime,
                coordinator=coordinator,
                session=session,
                name=name + ".feed_forward",
                workspace=workspace,
                examples=examples,
                overlap=overlap,
                expert_parallel=expert_parallel,
                expert_offset=expert_offset,
                overlap_attn_prefill=self.attention.can_pipeline_prefill,
            )
            shared_scale = weights.feed_forward.shared_output_norm
        else:
            self.feed_forward = PreparedDenseMLP(
                weights.feed_forward,
                config,
                shard,
                source,
                runtime=runtime,
                coordinator=coordinator,
                session=session,
                name=name + ".feed_forward",
                workspace=workspace,
                examples=examples,
            )
            shared_scale = None
        self.pipelined_attn_moe = bool(
            self.is_moe and self.attention.can_pipeline_prefill and self.feed_forward.can_overlap_attn
        )
        if self.pipelined_attn_moe:
            half = self.attention.half_tokens
            self.concurrent_attn_reduce_1 = ConcurrentAllReduce(
                self.attention.reduce_part_1,
                workspace=workspace,
                session=session,
                parallel_plans=self.feed_forward.attn_overlap_plans,
            ).functional(session=session)
            self.post_attention = PreparedResidualBoundary(
                source[:half],
                residual[:half],
                post_weight=weights.post_attention_norm,
                branch_coef=weights.post_attention_branch_coef,
                residual_coef=weights.post_attention_residual_coef,
                next_weight=weights.ffn_norm,
                eps=config.eps,
                examples=examples,
            )
        else:
            self.concurrent_attn_reduce_1 = None
            self.post_attention = PreparedResidualBoundary(
                source,
                residual,
                post_weight=weights.post_attention_norm,
                branch_coef=weights.post_attention_branch_coef,
                residual_coef=weights.post_attention_residual_coef,
                next_weight=weights.ffn_norm,
                eps=config.eps,
                examples=examples,
            )
        self.post_ffn = PreparedResidualBoundary(
            source,
            residual,
            post_weight=weights.post_ffn_norm,
            branch_coef=weights.post_ffn_branch_coef,
            residual_coef=weights.post_ffn_residual_coef,
            next_weight=next_norm_weight,
            eps=config.eps,
            shared_scale=shared_scale,
            examples=examples,
        )

    def forward(
        self,
        residual: torch.Tensor,
        hidden: torch.Tensor,
        metadata,
    ) -> tuple[torch.Tensor, torch.Tensor, tuple[torch.Tensor, torch.Tensor] | None]:
        if self.pipelined_attn_moe:
            half = self.attention.half_tokens
            attn_out_0, pending_attn_1, retained = self.attention.forward_pipelined_start(
                hidden, metadata, self.concurrent_attn_reduce_1
            )
            res_0, ffn_in_0 = self.post_attention(attn_out_0, residual[:half])
            routed, shared, res_1 = self.feed_forward.forward_pipelined_with_attn(
                ffn_in_0,
                pending_attn_1,
                self.concurrent_attn_reduce_1,
                self.post_attention,
                residual[half:],
                metadata,
            )
            residual = torch.cat((res_0, res_1), dim=0)
            residual, next_input = self.post_ffn(routed, residual, shared=shared)
            return residual, next_input, retained
        attn_out, retained = self.attention(hidden, metadata)
        residual, ffn_input = self.post_attention(attn_out, residual)
        if self.is_moe:
            routed, shared = self.feed_forward(ffn_input, metadata)
            residual, next_input = self.post_ffn(routed, residual, shared=shared)
        else:
            dense_out = self.feed_forward(ffn_input)
            residual, next_input = self.post_ffn(dense_out, residual)
        return residual, next_input, retained

    def commit(self, retained, counts, metadata):
        self.attention.commit(retained, counts, metadata)


class PreparedDecoder:
    """Functional Ergo decoder returning sampled normalized BF16 hidden state and FP32 logits."""

    sample: bool = True

    def __init__(
        self,
        weights,
        scratch: Scratch,
        metadata,
        pool,
        *,
        mode: str,
        runtime,
        route_runtime,
        embedding_runtime,
        vocabulary_runtime,
        coordinator,
        session,
        name: str,
        workspace,
        examples=None,
        overlap: bool = True,
        scoring=None,
        vocabulary_parallel: bool = False,
        compact_logits: bool = False,
        sample: bool = True,
    ):
        if compact_logits and not vocabulary_parallel:
            raise ValueError("Ergo compact_logits requires vocabulary_parallel=True")
        if not sample and mode != "prefill":
            raise ValueError("Ergo non-sampling decoder requires prefill mode")
        self.weights = weights
        self.scratch = scratch
        self.pool = pool
        self.mode = mode
        self.sample = bool(sample)
        self.vocabulary_parallel = bool(vocabulary_parallel)
        self.compact_logits = bool(compact_logits)
        config = weights.config
        shard = weights.shard
        tokens = scratch.tokens
        samples = scratch.logits.shape[0]
        device = weights.embedding.device
        examples = {} if examples is None else examples

        def example(role, shape, dtype=torch.bfloat16):
            return declaration_tensor(examples, "ergo.decoder." + role, shape, dtype, device)

        local_emb_ex = example("local_embedding", (tokens, config.hidden // shard.world_size), torch.float32)
        residual_ex = example("residual", (tokens, config.hidden), torch.float32)
        hidden_ex = example("hidden", (tokens, config.hidden), torch.bfloat16)
        sampled_ex = example("sampled_hidden", (samples, config.hidden), torch.bfloat16)

        self.auxiliary_layers = () if weights.draft is None else config.draft.auxiliary_layers
        local_hidden = config.hidden // shard.world_size
        self.auxiliary = (
            example("auxiliary", (tokens, local_hidden), torch.bfloat16)
            if self.auxiliary_layers
            else None
        )
        self.auxiliary_projections = {}
        if self.auxiliary_layers:
            aux_part_ex = example("auxiliary_part", (tokens, local_hidden), torch.bfloat16)
            for slot, layer_index in enumerate(self.auxiliary_layers):
                proj_weight = weights.draft.projection[slot]
                if isinstance(proj_weight, torch.Tensor):
                    proj_op = UnquantizedProjection(
                        hidden_ex, proj_weight, aux_part_ex, session=session, name=f"{name}.aux_fc{slot}"
                    )
                else:
                    proj_op = QuantizedProjection(
                        hidden_ex,
                        proj_weight,
                        aux_part_ex,
                        session=session,
                        name=f"{name}.aux_fc{slot}",
                        activation_mode="a16",
                        workspace=workspace,
                    )
                self.auxiliary_projections[layer_index] = proj_op.functional(session=session)

        self.embedding = PreparedShardedEmbedding(
            weights.embedding,
            metadata.token_ids,
            local_emb_ex,
            residual_ex,
            runtime=embedding_runtime,
            coordinator=coordinator,
            session=session,
            name=name + ".embedding",
            num_rows=metadata.live_counts[:1],
        ).functional(session=session, dynamic_inputs=True)
        self.initial_norm = PreparedInitialRMSNorm(
            residual_ex,
            weights.layers[0].attention_norm,
            eps=config.eps,
            examples=examples,
        )

        inv_freq = rotary_inv_freq(config.head_dim, config.rope_theta, device)
        unit_scale = persistent_empty((1,), torch.float32, device).fill_(1.0)
        record_numeric_tensor(inv_freq)
        record_numeric_tensor(unit_scale)
        expert_offset = None
        if weights.expert_parallel:
            e0, _ = shard.partition(config.num_experts)
            expert_offset = persistent_copy(torch.tensor([e0], dtype=torch.int32, device=device))
            record_numeric_tensor(expert_offset)

        self.layers = []
        for index, layer_weights in enumerate(weights.layers):
            next_norm = weights.layers[index + 1].attention_norm if index + 1 < config.layers else weights.norm
            self.layers.append(
                PreparedLayer(
                    index,
                    layer_weights,
                    next_norm,
                    config,
                    shard,
                    hidden_ex,
                    residual_ex,
                    metadata,
                    pool,
                    mode=mode,
                    runtime=runtime,
                    route_runtime=route_runtime,
                    coordinator=coordinator,
                    session=session,
                    name=f"{name}.layer{index}",
                    workspace=workspace,
                    examples=examples,
                    inv_freq=inv_freq,
                    unit_scale=unit_scale,
                    overlap=overlap,
                    expert_parallel=weights.expert_parallel,
                    expert_offset=expert_offset,
                )
            )

        self.scoring = (
            None
            if scoring is None
            else scoring.prepare(
                hidden_ex,
                weights.head,
                vocabulary=config.vocabulary,
                session=session,
                coordinator=coordinator,
                name=name + ".prompt",
                logits_dtype=torch.float32,
            )
        )
        if self.sample:
            head_source = hidden_ex if self.compact_logits else sampled_ex
            head_local = scratch.local_logits[:tokens] if self.compact_logits else scratch.local_logits
            head_output = head_local if self.vocabulary_parallel else scratch.logits
            self.local_logits = head_local
            self.head = PreparedVocabularyProjection(
                head_source,
                weights.head,
                head_local,
                head_output,
                runtime=vocabulary_runtime,
                coordinator=coordinator,
                session=session,
                name=name + ".head",
                workspace=workspace,
                gather=not self.vocabulary_parallel,
            ).functional(session=session)
        else:
            self.local_logits = None
            self.head = None

    def release_outputs(self):
        self.scratch = self.local_logits = self.auxiliary = None

    def __call__(self, metadata):
        residual = self.embedding(token_ids=metadata.token_ids, num_rows=metadata.live_counts[:1])
        hidden = self.initial_norm(residual)
        records = []
        auxiliary_accum = None
        for index, layer in enumerate(self.layers):
            residual, hidden, retained = layer(residual, hidden, metadata)
            if self.mode == "verify":
                records.append(retained)
            proj = self.auxiliary_projections.get(index)
            if proj is not None:
                part = proj(residual.to(torch.bfloat16)).float()
                auxiliary_accum = part if auxiliary_accum is None else auxiliary_accum + part
        auxiliary = None if auxiliary_accum is None else auxiliary_accum.to(torch.bfloat16)
        # After the final layer, post_ffn has already applied the final `norm` into BF16 `hidden`.
        if self.scoring is not None:
            self.scoring(hidden)
        if not self.sample:
            return None, None, auxiliary, tuple(records)
        if self.compact_logits:
            logits = self.head(hidden)
            return hidden, logits, auxiliary, tuple(records)
        sampled_hidden = hidden[metadata.sample_indices].contiguous()
        logits = self.head(sampled_hidden)
        return sampled_hidden, logits, auxiliary, tuple(records)

    def commit(self, counts, records, metadata):
        for layer, retained in zip(self.layers, records, strict=True):
            layer.commit(retained, counts, metadata)
