# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Prepared 24-layer hybrid KDA + Dense MLA + 128-expert Top-8 MoE decoder for LLaDA3.0-Live."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from hyperflare_recipes.components.linear import prepare_projection
from ignition.preparation.scratch import ScratchArena
from ignition.preparation.tensor_metadata import record_numeric_tensor

from .kda import KDAMetadata, PreparedLLaDA3LiveKDA
from .mla import PreparedLLaDA3LiveMLA
from .moe import (
    DenseMLPWeights,
    MoELayerWeights,
    PreparedLLaDA3LiveDenseMLP,
    PreparedLLaDA3LiveMoE,
)
from .rotary import LLaDA3LiveRotary
from .state import DecoderState, MLAState, StepMetadata, shared_decl
from .weights import LLaDA3LiveLayerWeights, LLaDA3LiveWeights


class PreparedLLaDA3LiveDecoderLayer:
    """One prepared LLaDA3.0-Live decoder block (KDA or Dense MLA + Dense SwiGLU or MoE)."""

    def __init__(
        self,
        layer_idx: int,
        weights: LLaDA3LiveLayerWeights,
        source: torch.Tensor,
        state,
        kda_metadata: KDAMetadata,
        step_metadata: StepMetadata,
        rotary: LLaDA3LiveRotary,
        *,
        mode: str,
        eps: float,
        kda_lower_bound: float,
        qk_nope_head_dim: int,
        qk_rope_head_dim: int,
        v_head_dim: int,
        kv_lora_rank: int,
        num_experts_per_tok: int,
        n_group: int,
        topk_group: int,
        routed_scaling_factor: float,
        norm_topk_prob: bool,
        session,
        name: str,
        workspace: ScratchArena | None = None,
    ) -> None:
        self.layer_idx = layer_idx
        self.kind = weights.kind
        self.weights = weights
        self.eps = float(eps)
        record_numeric_tensor(weights.input_layernorm)
        record_numeric_tensor(weights.post_attention_layernorm)

        if weights.kind == "kda":
            self.attention: PreparedLLaDA3LiveKDA | PreparedLLaDA3LiveMLA = PreparedLLaDA3LiveKDA(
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
            self.attention = PreparedLLaDA3LiveMLA(
                weights.attention,
                source,
                state,
                step_metadata,
                rotary,
                mode=mode,
                qk_nope_head_dim=qk_nope_head_dim,
                qk_rope_head_dim=qk_rope_head_dim,
                v_head_dim=v_head_dim,
                kv_lora_rank=kv_lora_rank,
                eps=eps,
                session=session,
                name=f"{name}.mla",
                workspace=workspace,
            )

        if isinstance(weights.mlp, DenseMLPWeights):
            self._is_moe = False
            self.mlp: PreparedLLaDA3LiveDenseMLP | PreparedLLaDA3LiveMoE = PreparedLLaDA3LiveDenseMLP(
                weights.mlp,
                source,
                session=session,
                name=f"{name}.mlp",
                workspace=workspace,
            )
        else:
            assert isinstance(weights.mlp, MoELayerWeights)
            self._is_moe = True
            self.mlp = PreparedLLaDA3LiveMoE(
                weights.mlp,
                source,
                step_metadata.live_tokens,
                num_experts_per_tok=num_experts_per_tok,
                n_group=n_group,
                topk_group=topk_group,
                routed_scaling_factor=routed_scaling_factor,
                norm_topk_prob=norm_topk_prob,
                session=session,
                name=f"{name}.moe",
                workspace=workspace,
            )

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
        hidden_states = hidden_states + attn_out

        post_normed = F.rms_norm(
            hidden_states,
            (self.weights.post_attention_layernorm.numel(),),
            self.weights.post_attention_layernorm,
            self.eps,
        )
        if self._is_moe:
            mlp_out = self.mlp(post_normed, step_metadata.live_tokens)
        else:
            mlp_out = self.mlp(post_normed)
        return hidden_states + mlp_out


class PreparedLLaDA3LiveDecoder:
    """Prepared full LLaDA3.0-Live Thinker language backbone and untied vocabulary head."""

    def __init__(
        self,
        weights: LLaDA3LiveWeights,
        source: torch.Tensor,
        state: DecoderState,
        kda_metadata: KDAMetadata,
        step_metadata: StepMetadata,
        *,
        mode: str,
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
        self.eps = float(cfg.rms_norm_eps)
        record_numeric_tensor(weights.embedding)
        record_numeric_tensor(weights.norm)

        self.rotary = LLaDA3LiveRotary(cfg.qk_rope_head_dim, cfg.rope_theta, device)
        self.layers = tuple(
            PreparedLLaDA3LiveDecoderLayer(
                idx,
                layer_w,
                source,
                state.layers[idx],
                kda_metadata,
                step_metadata,
                self.rotary,
                mode=mode,
                eps=cfg.rms_norm_eps,
                kda_lower_bound=cfg.kda_lower_bound,
                qk_nope_head_dim=cfg.qk_nope_head_dim,
                qk_rope_head_dim=cfg.qk_rope_head_dim,
                v_head_dim=cfg.v_head_dim,
                kv_lora_rank=cfg.kv_lora_rank,
                num_experts_per_tok=cfg.num_experts_per_tok,
                n_group=cfg.n_group,
                topk_group=cfg.topk_group,
                routed_scaling_factor=cfg.routed_scaling_factor,
                norm_topk_prob=cfg.norm_topk_prob,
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
            head_out_rows = (
                weights.head.shape[0]
                if isinstance(weights.head, torch.Tensor)
                else weights.head.out_features
            )
            logits_decl = shared_decl(
                session,
                "decoder.logits",
                (self.sample_rows, head_out_rows),
                torch.bfloat16,
                device,
            )
            self.head = prepare_projection(
                head_source,
                weights.head,
                logits_decl,
                session=session,
                name=f"{name}.lm_head",
                workspace=workspace,
            ).functional(session=session)

    def forward_hidden(
        self,
        inputs_embeds: torch.Tensor,
        kda_metadata: KDAMetadata,
        step_metadata: StepMetadata,
    ) -> torch.Tensor:
        """Execute all 24 hybrid layers and return final RMS-normed hidden states."""
        x = inputs_embeds
        for layer in self.layers:
            x = layer(x, kda_metadata, step_metadata)
        return F.rms_norm(x, (self.weights.norm.numel(),), self.weights.norm, self.eps)

    def apply_vocabulary_mask(self, logits: torch.Tensor) -> torch.Tensor:
        """Mask ``mask_token_id`` (156894) and padded rows ``>= valid_vocab_size`` (157215) to ``-inf``."""
        mask_id = self.config.mask_token_id
        if mask_id is not None and 0 <= mask_id < logits.shape[-1]:
            logits[:, mask_id] = float("-inf")
        valid_vocab = self.config.valid_vocab_size
        if 0 < valid_vocab < logits.shape[-1]:
            logits[:, valid_vocab:] = float("-inf")
        return logits

    def project_logits(self, normed_rows: torch.Tensor) -> torch.Tensor:
        """Project sampled post-norm hidden rows through ``lm_head`` and mask invalid token rows."""
        if self.head is None:
            raise RuntimeError("project_logits called on a non-sampling decoder (sample=False)")
        logits = self.head(normed_rows)
        if logits.shape[1] != self.config.vocab_size:
            logits = logits[:, : self.config.vocab_size].contiguous()
        return self.apply_vocabulary_mask(logits)
