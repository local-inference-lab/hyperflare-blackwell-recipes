# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Prepared 72-layer 7:1 hybrid KDA + CSA Sparse MLA decoder stack with TP & DCP collectives."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from hyperflare_recipes.components.collectives import PreparedAllReduce
from hyperflare_recipes.components.linear import UnquantizedProjection
from hyperflare_recipes.components.vocabulary import PreparedVocabularyProjection
from ignition.preparation.scratch import ScratchArena

from .dcp import ContextParallel, ContextShards
from .indexer import StepMetadata
from .kda import KDAMetadata, PreparedLingKDA
from .mla import PreparedLingMLA
from .moe import (
    DenseMLPWeights,
    MoELayerWeights,
    PreparedLingDenseMLP,
    PreparedLingMoE,
)
from .rotary import BailingRotary
from .state import DecoderState, MLAState, shared_decl
from .weights import Ling33LayerWeights, Ling33Weights


class PreparedLingDecoderLayer:
    """One prepared Ling-3.3-flash decoder block (KDA or CSA MLA + Dense MLP or MoE + TP AllReduce)."""

    def __init__(
        self,
        layer_idx: int,
        weights: Ling33LayerWeights,
        source: torch.Tensor,
        state,
        kda_metadata: KDAMetadata,
        step_metadata: StepMetadata,
        rotary: BailingRotary,
        *,
        mode: str,
        shards: ContextShards,
        dcp: ContextParallel | None = None,
        collective=None,
        coordinator=None,
        eps: float,
        index_k_norm_eps: float | None = None,
        kda_lower_bound: float,
        pool_topk: int,
        num_experts_per_tok: int,
        n_group: int,
        topk_group: int,
        routed_scaling_factor: float,
        norm_topk_prob: bool,
        expert_swiglu_limit: float | None,
        shared_swiglu_limit: float | None,
        session,
        name: str,
        workspace: ScratchArena | None = None,
    ) -> None:
        self.layer_idx = layer_idx
        self.kind = weights.kind
        self.weights = weights
        self.eps = float(eps)

        if weights.kind == "kda":
            self.attention: PreparedLingKDA | PreparedLingMLA = PreparedLingKDA(
                weights.attention,
                source,
                state,
                kda_metadata,
                mode=mode,
                eps=eps,
                lower_bound=kda_lower_bound,
                session=session,
                name=f"{name}.kda",
                workspace=workspace,
            )
        else:
            assert isinstance(state, MLAState)
            self.attention = PreparedLingMLA(
                weights.attention,
                source,
                state,
                step_metadata,
                rotary,
                mode=mode,
                shards=shards,
                dcp=dcp,
                pool_topk=pool_topk,
                eps=eps,
                index_k_norm_eps=index_k_norm_eps,
                session=session,
                name=f"{name}.mla",
                workspace=workspace,
            )

        if isinstance(weights.mlp, DenseMLPWeights):
            self.mlp: PreparedLingDenseMLP | PreparedLingMoE = PreparedLingDenseMLP(
                weights.mlp,
                source,
                swiglu_limit=shared_swiglu_limit,
                session=session,
                name=f"{name}.mlp",
                workspace=workspace,
            )
        else:
            assert isinstance(weights.mlp, MoELayerWeights)
            self.mlp = PreparedLingMoE(
                weights.mlp,
                source,
                num_experts_per_tok=num_experts_per_tok,
                n_group=n_group,
                topk_group=topk_group,
                routed_scaling_factor=routed_scaling_factor,
                norm_topk_prob=norm_topk_prob,
                expert_swiglu_limit=expert_swiglu_limit,
                shared_swiglu_limit=shared_swiglu_limit,
                session=session,
                name=f"{name}.moe",
                workspace=workspace,
            )

        self.attn_reduce = None
        self.mlp_reduce = None
        if collective is not None and getattr(collective, "world_size", 1) > 1:
            rows, hidden = source.shape
            reduce_decl = shared_decl(
                session, "decoder.0", (rows, hidden), torch.bfloat16, source.device
            )
            self.attn_reduce = PreparedAllReduce(
                reduce_decl,
                reduce_decl,
                runtime=collective,
                session=session,
                coordinator=coordinator,
                name=f"{name}.attn_reduce",
            ).functional(session=session)
            self.mlp_reduce = PreparedAllReduce(
                reduce_decl,
                reduce_decl,
                runtime=collective,
                session=session,
                coordinator=coordinator,
                name=f"{name}.mlp_reduce",
            ).functional(session=session)

    def __call__(
        self,
        hidden_states: torch.Tensor,
        kda_metadata: KDAMetadata,
        step_metadata: StepMetadata,
    ) -> torch.Tensor:
        normed = F.rms_norm(
            hidden_states,
            (self.weights.input_layernorm.numel(),),
            self.weights.input_layernorm,
            self.eps,
        )
        if self.kind == "kda":
            attn_out = self.attention(normed, kda_metadata)
        else:
            attn_out = self.attention(normed, step_metadata)
        if self.attn_reduce is not None:
            attn_out = self.attn_reduce(attn_out)
        hidden_states = hidden_states + attn_out

        post_normed = F.rms_norm(
            hidden_states,
            (self.weights.post_attention_layernorm.numel(),),
            self.weights.post_attention_layernorm,
            self.eps,
        )
        mlp_out = self.mlp(post_normed)
        if self.mlp_reduce is not None:
            mlp_out = self.mlp_reduce(mlp_out)
        return hidden_states + mlp_out


class PreparedLingDecoder:
    """Prepared full Ling-3.3-flash decoder stack supporting TP and general DCP."""

    def __init__(
        self,
        weights: Ling33Weights,
        source: torch.Tensor,
        state: DecoderState,
        kda_metadata: KDAMetadata,
        step_metadata: StepMetadata,
        *,
        mode: str,
        shards: ContextShards,
        dcp: ContextParallel | None = None,
        collective=None,
        vocabulary_collective=None,
        coordinator=None,
        session,
        name: str = "decoder",
        workspace: ScratchArena | None = None,
        sample_rows: int | None = None,
        sample: bool = True,
    ) -> None:
        cfg = weights.config
        device = source.device
        rows = source.shape[0]
        self.weights = weights
        self.config = cfg
        self.mode = mode
        self.shards = shards
        self.dcp = dcp
        self.eps = float(cfg.rms_norm_eps)
        self.rotary = BailingRotary(
            cfg.qk_rope_head_dim,
            cfg.rope_theta,
            device,
        )

        self.layers = tuple(
            PreparedLingDecoderLayer(
                idx,
                layer_w,
                source,
                state.layers[idx],
                kda_metadata,
                step_metadata,
                self.rotary,
                mode=mode,
                shards=shards,
                dcp=dcp,
                collective=collective,
                coordinator=coordinator,
                eps=cfg.rms_norm_eps,
                index_k_norm_eps=cfg.index_k_norm_eps,
                kda_lower_bound=cfg.kda_lower_bound,
                pool_topk=cfg.index_topk // cfg.index_compress_ratio,
                num_experts_per_tok=cfg.num_experts_per_tok,
                n_group=cfg.n_group,
                topk_group=cfg.topk_group,
                routed_scaling_factor=cfg.routed_scaling_factor,
                norm_topk_prob=cfg.norm_topk_prob,
                expert_swiglu_limit=cfg.expert_swiglu_limits[idx],
                shared_swiglu_limit=cfg.shared_swiglu_limits[idx],
                session=session,
                name=f"{name}.layer{idx}",
                workspace=workspace,
            )
            for idx, layer_w in enumerate(weights.layers)
        )

        self.sample_rows = rows if sample_rows is None else int(sample_rows)
        self.head = None
        if sample:
            head_source = (
                source
                if self.sample_rows == rows
                else shared_decl(
                    session,
                    "decoder.head_in",
                    (self.sample_rows, cfg.hidden_size),
                    torch.bfloat16,
                    device,
                )
            )
            local_vocab = int(weights.head.shape[0])
            world = (
                1
                if vocabulary_collective is None
                else getattr(vocabulary_collective, "world_size", 1)
            )
            local_logits_decl = shared_decl(
                session,
                "decoder.1",
                (self.sample_rows, local_vocab),
                torch.bfloat16,
                device,
            )
            if vocabulary_collective is not None and world > 1:
                # Pass exact unpadded vocab_size so PreparedVocabularyProjection sets
                # padded=True when local_vocab * world > vocab_size (e.g. TP=16) and
                # returns a contiguous (sample_rows, vocab_size) tensor.
                full_logits_decl = shared_decl(
                    session,
                    "decoder.2",
                    (self.sample_rows, cfg.vocab_size),
                    torch.bfloat16,
                    device,
                )
                self.head = PreparedVocabularyProjection(
                    head_source,
                    weights.head,
                    local_logits_decl,
                    full_logits_decl,
                    runtime=vocabulary_collective,
                    session=session,
                    coordinator=coordinator,
                    name=f"{name}.lm_head",
                ).functional(session=session)
            else:
                self.head = UnquantizedProjection(
                    head_source,
                    weights.head,
                    local_logits_decl,
                    session=session,
                    name=f"{name}.lm_head",
                ).functional(session=session)

    def forward_hidden(
        self,
        inputs_embeds: torch.Tensor,
        kda_metadata: KDAMetadata,
        step_metadata: StepMetadata,
    ) -> torch.Tensor:
        """Run all decoder layers and return final RMS-normed hidden states."""
        x = inputs_embeds
        for layer in self.layers:
            x = layer(x, kda_metadata, step_metadata)
        return F.rms_norm(
            x,
            (self.weights.norm.numel(),),
            self.weights.norm,
            self.eps,
        )

    def __call__(
        self,
        input_ids: torch.Tensor,
        kda_metadata: KDAMetadata,
        step_metadata: StepMetadata,
        *,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Run embedding (unless ``inputs_embeds`` is supplied), decoder stack, and vocabulary-sharded ``lm_head``."""
        if self.head is None:
            raise RuntimeError(
                "PreparedLingDecoder.__call__ called on a non-sampling decoder (sample=False); "
                "use forward_hidden() instead"
            )
        x = (
            F.embedding(input_ids.long(), self.weights.embedding)
            if inputs_embeds is None
            else inputs_embeds
        )
        normed = self.forward_hidden(x, kda_metadata, step_metadata)
        return self.project_logits(normed)

    def project_logits(self, normed_rows: torch.Tensor) -> torch.Tensor:
        """Project sampled post-norm hidden rows ``[sample_rows, H]`` through vocabulary-sharded ``lm_head``."""
        if self.head is None:
            raise RuntimeError(
                "project_logits called on a non-sampling decoder (sample=False)"
            )
        logits = self.head(normed_rows)
        if logits.shape[1] != self.config.vocab_size:
            return logits[:, : self.config.vocab_size].contiguous()
        return logits
