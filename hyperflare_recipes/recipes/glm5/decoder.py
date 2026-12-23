# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Prepared GlmMoeDsa 78-layer SM103 Parallax decoder."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from flashinfer.triton.norm import rms_norm, rms_norm_add_residual

from hyperflare_recipes.components.dflash2 import PreparedContextCapture
from hyperflare_recipes.components.embedding import PreparedEmbedding
from hyperflare_recipes.components.mlp import MLPScratch, PreparedMLP
from hyperflare_recipes.components.moe_sm103 import TrtllmNvfp4Experts
from hyperflare_recipes.components.three_tier_moe import (
    DECODE_DIRECT_C2C_MAX_TOKENS,
    ParallaxPrefillStager,
    PreparedThreeTierMoE,
    PreparedTrtllmTierRunner,
    get_or_create_trtllm_runner,
)
from hyperflare_recipes.components.vocabulary import PreparedVocabularyProjection
from hyperflare_recipes.components.weights import MLPWeights
from ignition.preparation.examples import declaration_tensor
from ignition.preparation.tuning import register_finalizer

from .attention import PreparedGlm5Attention, token_slots_from_pages
from .config import Glm5Config
from .pool import ContinuationPool
from .weights import Glm5LayerWeights, Rank0ModelWeights, ThreeTierMoEWeights


@dataclass(frozen=True)
class Glm5Scratch:
    """Rank-0 decoder output logits container consumed by ``PreparedGeneration``."""

    logits: torch.Tensor

    @classmethod
    def allocate(
        cls,
        sample_rows: int,
        vocab_size: int,
        device: torch.device,
        *,
        logits_dtype: torch.dtype = torch.float32,
    ) -> Glm5Scratch:
        return cls(logits=torch.zeros((sample_rows, vocab_size), dtype=logits_dtype, device=device))

    def rows(self, tokens: int, samples: int) -> Glm5Scratch:
        del tokens
        return Glm5Scratch(logits=self.logits[:samples])


class PreparedGlm5Layer:
    """One ``GlmMoeDsaDecoderLayer`` (656B Sparse MLA + dense SwiGLU or 3-tier NVFP4 MoE)."""

    def __init__(
        self,
        layer_idx: int,
        weights: Glm5LayerWeights,
        source: torch.Tensor,
        pool: ContinuationPool,
        page_table: torch.Tensor,
        inv_freq: torch.Tensor,
        *,
        config: Glm5Config,
        mode: str,
        is_full_indexer: bool,
        moe_step_idx: int | None,
        parallax_stager: ParallaxPrefillStager | None = None,
        mega_runtime=None,
        mega_lane_clusters: int = 4,
        mega_steal: bool = False,
        trtllm_hbm_runner: PreparedTrtllmTierRunner | None = None,
        trtllm_cold_runner: PreparedTrtllmTierRunner | None = None,
        trtllm_grace_direct_runner: PreparedTrtllmTierRunner | None = None,
        session,
        name: str,
        workspace,
        examples=None,
    ):
        tokens, hidden = source.shape
        device = source.device
        self.layer_idx = int(layer_idx)
        self.eps = float(config.rms_norm_eps)
        self.input_norm_w = weights.residual["input_layernorm.weight"]
        self.post_norm_w = weights.residual["post_attention_layernorm.weight"]

        self.norm_ex = declaration_tensor(examples, "glm5.layer.norm_ex", (tokens, hidden), torch.bfloat16, device)
        self.attention = PreparedGlm5Attention(
            layer_idx,
            weights.attention,
            self.norm_ex,
            pool,
            page_table,
            inv_freq,
            config=config,
            mode=mode,
            is_full_indexer=is_full_indexer,
            cache_only=False,
            session=session,
            name=f"{name}.attn",
            workspace=workspace,
            examples=examples,
        )

        if isinstance(weights.mlp, MLPWeights):
            self.is_moe = False
            if examples is not None:
                mlp_scratch = MLPScratch(
                    gate_up=declaration_tensor(examples, "glm5.dense.gu", (tokens, 2 * config.intermediate_size), torch.bfloat16, device),
                    intermediate=declaration_tensor(examples, "glm5.dense.int", (tokens, config.intermediate_size), torch.bfloat16, device),
                    output=declaration_tensor(examples, "glm5.dense.out", (tokens, hidden), torch.bfloat16, device),
                )
            else:
                mlp_scratch = MLPScratch.allocate(tokens, hidden, config.intermediate_size, device)
            self.mlp = PreparedMLP(
                self.norm_ex,
                weights.mlp,
                mlp_scratch.gate_up,
                mlp_scratch.intermediate,
                mlp_scratch.output,
                session=session,
                name=f"{name}.mlp",
                workspace=workspace,
                swiglu_limit=float("inf"),
                round_silu=False,
                activation_mode="auto",
            ).functional(session=session)
        elif isinstance(weights.mlp, ThreeTierMoEWeights):
            if moe_step_idx is None:
                raise ValueError(f"layer {layer_idx}: sparse MoE layer requires explicit moe_step_idx")
            self.is_moe = True
            self.mlp = PreparedThreeTierMoE(
                layer_idx=layer_idx,
                moe_step_idx=moe_step_idx,
                source=self.norm_ex,
                weights=weights.mlp,
                parallax_stager=parallax_stager,
                mega_runtime=mega_runtime,
                mega_lane_clusters=mega_lane_clusters,
                mega_steal=mega_steal,
                trtllm_hbm_runner=trtllm_hbm_runner,
                trtllm_cold_runner=trtllm_cold_runner,
                trtllm_grace_direct_runner=trtllm_grace_direct_runner,
                routed_scaling_factor=config.routed_scaling_factor,
                top_k=config.num_experts_per_tok,
                num_experts=config.n_routed_experts,
                session=session,
                name=f"{name}.moe",
                workspace=workspace,
                examples=examples,
            )
        else:
            raise TypeError(f"layer {layer_idx}: unexpected MLP weights {type(weights.mlp)!r}")

        register_finalizer(session, self._release_examples)

    def _release_examples(self):
        self.norm_ex = None

    def __call__(
        self,
        residual: torch.Tensor,
        positions: torch.Tensor,
        token_slots: torch.Tensor,
        page_table: torch.Tensor,
        visible_lengths: torch.Tensor,
        *,
        shared_selection: tuple[torch.Tensor, torch.Tensor] | None,
        prefill_end: torch.Tensor | None,
        valid_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        norm_in = torch.empty_like(residual)
        rms_norm(residual, self.input_norm_w, norm_in, self.eps, round_before_weight=True)

        if self.is_moe:
            # TP1 Parallax: overlap pre-attention selective 8-SM 1D TMA prefetch during MLA!
            self.mlp.prefetch_pre_attn(residual, self.post_norm_w, self.eps)

        attn_out, selection = self.attention(
            norm_in,
            positions,
            token_slots,
            page_table,
            visible_lengths,
            shared_selection=shared_selection,
            prefill_end=prefill_end,
        )

        ffn_in = torch.empty_like(residual)
        rms_norm_add_residual(attn_out, residual, self.post_norm_w, self.eps, x_out=ffn_in)

        if self.is_moe:
            mlp_out = self.mlp(ffn_in, valid_mask=valid_mask)
        else:
            mlp_out = self.mlp(ffn_in)
        return residual + mlp_out, selection


class PreparedGlm5Decoder:
    """Rank-0 78-layer GlmMoeDsa target decoder (3 dense + 75 three-tier MoE layers)."""

    def __init__(
        self,
        weights: Rank0ModelWeights,
        scratch: Glm5Scratch,
        pool: ContinuationPool,
        metadata,
        inv_freq: torch.Tensor,
        *,
        mode: str,
        parallax_stager: ParallaxPrefillStager | None = None,
        mega_runtime=None,
        mega_lane_clusters: int = 4,
        mega_steal: bool = False,
        body_arena: torch.Tensor | None = None,
        trtllm_runner_cache: dict[tuple, PreparedTrtllmTierRunner] | None = None,
        scoring=None,
        feedback: torch.Tensor | None = None,
        moe_step_offset: int = 0,
        sample: bool = True,
        session,
        name: str,
        workspace,
        examples=None,
    ):
        config = weights.config
        tokens = metadata.token_ids.numel()
        sample_rows = metadata.sample_indices.numel()
        device = metadata.token_ids.device

        self.weights = weights
        self.scratch = scratch
        self.pool = pool
        self.mode = mode
        self.sample = bool(sample)
        self.eps = float(config.rms_norm_eps)
        self.norm_w = weights.norm
        self.feedback = feedback
        self.scoring_fn = None

        self.context_capture = (
            PreparedContextCapture(
                metadata,
                config.hidden_size * len(config.draft.target_layers),
                config.draft.attention.window,
                compact_prefill=(mode == "prefill"),
            ).functional()
            if weights.draft is not None
            else None
        )
        self.auxiliary = (
            torch.empty(self.context_capture.shape, dtype=torch.bfloat16, device=device)
            if self.context_capture is not None
            else feedback
        )

        embed_ex = declaration_tensor(examples, "glm5.dec.embed_ex", (tokens, config.hidden_size), torch.bfloat16, device)
        self.embedding = PreparedEmbedding(
            weights.embedding,
            metadata.token_ids,
            embed_ex,
            num_rows=metadata.live_counts[:1],
            session=session,
            name=f"{name}.embed",
        ).functional(session=session, dynamic_inputs=True)

        schedule = config.schedule_for(
            mtp=pool.mtp,
            index_share_for_mtp_iteration=pool.index_share_for_mtp_iteration,
        )
        sparse_indices = list(config.target_moe_layers)
        sparse_pos = {idx: pos for pos, idx in enumerate(sparse_indices)}

        runner_cache = {} if trtllm_runner_cache is None else trtllm_runner_cache
        self.trtllm_runner_cache = runner_cache

        layers: list[PreparedGlm5Layer] = []
        for idx in range(config.num_hidden_layers):
            is_sparse = idx in sparse_pos
            step_idx = (moe_step_offset + sparse_pos[idx]) if is_sparse else None
            hbm_runner = None
            cold_runner = None
            grace_direct_runner = None
            lw_mlp = weights.layers[idx].mlp
            if isinstance(lw_mlp, ThreeTierMoEWeights):
                is_preformatted = bool(
                    lw_mlp.tier3_grace is not None
                    and getattr(lw_mlp.tier3_grace, "grace_preformatted_trtllm", False)
                )
                uses_mega_decode = bool(
                    mega_runtime is not None
                    and lw_mlp.dynamic_tier is not None
                    and is_preformatted
                    and tokens <= DECODE_DIRECT_C2C_MAX_TOKENS
                )
                if is_preformatted and not uses_mega_decode and isinstance(lw_mlp.tier1_hbm, TrtllmNvfp4Experts):
                    hbm_w = lw_mlp.tier1_hbm
                    hbm_runner = get_or_create_trtllm_runner(
                        runner_cache,
                        role="hbm",
                        num_tokens=tokens,
                        num_local_experts=hbm_w.num_experts,
                        hidden_size=config.hidden_size,
                        intermediate_size=config.moe_intermediate_size,
                        top_k=config.num_experts_per_tok,
                        device=device,
                        template_weights=(hbm_w.w13, hbm_w.w13_scale, hbm_w.w2, hbm_w.w2_scale, hbm_w.output1_scale),
                        body_arena=body_arena,
                    )
                    if tokens > DECODE_DIRECT_C2C_MAX_TOKENS and parallax_stager is not None:
                        cold_runner = get_or_create_trtllm_runner(
                            runner_cache,
                            role="cold_staged",
                            num_tokens=tokens,
                            num_local_experts=parallax_stager.max_staged_rows,
                            hidden_size=config.hidden_size,
                            intermediate_size=config.moe_intermediate_size,
                            top_k=config.num_experts_per_tok,
                            device=device,
                            template_weights=parallax_stager.template_weights(),
                            body_arena=body_arena,
                        )
                    elif lw_mlp.tier3_grace is not None and lw_mlp.tier3_grace.trtllm is not None:
                        t3_w = lw_mlp.tier3_grace.trtllm
                        grace_direct_runner = get_or_create_trtllm_runner(
                            runner_cache,
                            role="cold_direct",
                            num_tokens=tokens,
                            num_local_experts=t3_w.num_experts,
                            hidden_size=config.hidden_size,
                            intermediate_size=config.moe_intermediate_size,
                            top_k=config.num_experts_per_tok,
                            device=device,
                            template_weights=(t3_w.w13, t3_w.w13_scale, t3_w.w2, t3_w.w2_scale, t3_w.output1_scale),
                            body_arena=body_arena,
                        )
            layers.append(
                PreparedGlm5Layer(
                    idx,
                    weights.layers[idx],
                    embed_ex,
                    pool,
                    metadata.token_page_table,
                    inv_freq,
                    config=config,
                    mode=mode,
                    is_full_indexer=(schedule.target_types[idx] == "full"),
                    moe_step_idx=step_idx,
                    parallax_stager=parallax_stager,
                    mega_runtime=mega_runtime,
                    mega_lane_clusters=mega_lane_clusters,
                    mega_steal=mega_steal,
                    trtllm_hbm_runner=hbm_runner,
                    trtllm_cold_runner=cold_runner,
                    trtllm_grace_direct_runner=grace_direct_runner,
                    session=session,
                    name=f"{name}.layer{idx}",
                    workspace=workspace,
                    examples=examples,
                )
            )
        self.layers = tuple(layers)

        head_activation_mode = "a16" if isinstance(weights.head, torch.Tensor) else "auto"
        if self.sample:
            sampled_ex = declaration_tensor(examples, "glm5.dec.sampled_ex", (sample_rows, config.hidden_size), torch.bfloat16, device)
            local_logits_ex = declaration_tensor(examples, "glm5.dec.local_logits_ex", (sample_rows, config.vocab_size), scratch.logits.dtype, device)
            # Keep non-functional until PreparedGeneration inspects decoder.head.gather.runtime, then release_outputs()
            # converts head to functional!
            self.head = PreparedVocabularyProjection(
                sampled_ex,
                weights.head,
                local_logits_ex,
                scratch.logits,
                runtime=None,
                coordinator=None,
                session=session,
                name=f"{name}.lm_head",
                activation_mode=head_activation_mode,
                workspace=workspace,
            )
        else:
            self.head = None
        self._session = session
        if scoring is not None:
            norm_full_ex = declaration_tensor(examples, "glm5.dec.norm_full_ex", (tokens, config.hidden_size), torch.bfloat16, device)
            self.scoring_fn = scoring.prepare(
                norm_full_ex,
                weights.head,
                vocabulary=config.vocab_size,
                session=session,
                coordinator=None,
                name=f"{name}.prompt_scoring",
                logits_dtype=scratch.logits.dtype,
            )

    def release_outputs(self):
        if self.head is not None:
            self.head.functional(session=self._session)
        if self.context_capture is not None:
            self.auxiliary = None
        return self

    def functional(self, *, session):
        if self.head is not None:
            self.head.functional(session=session)
        return self

    def commit(self, counts, records, metadata=None):
        """Pure paged MLA has no recurrent state to roll back on partial speculative acceptance."""
        del records, metadata
        return counts

    def __call__(self, metadata):
        positions = metadata.positions
        valid_mask = positions >= 0
        safe_tokens = torch.where(valid_mask, metadata.token_ids, 0).clamp(0, self.weights.config.vocab_size - 1)
        hidden = self.embedding(token_ids=safe_tokens, num_rows=metadata.live_counts[:1].clamp(0, metadata.token_ids.numel()))
        token_slots = token_slots_from_pages(positions, metadata.token_page_table)
        visible_lengths = torch.where(valid_mask, positions + 1, 0).to(torch.int32)
        prefill_end = (
            (metadata.starts[:1] + metadata.lengths[:1].to(torch.int64)).clamp_min(0)
            if self.mode == "prefill"
            else None
        )

        capture = self.context_capture.begin(metadata) if self.context_capture is not None else None
        taps = () if self.context_capture is None else self.weights.config.draft.target_layers

        selection: tuple[torch.Tensor, torch.Tensor] | None = None
        for index, layer in enumerate(self.layers):
            hidden, selection = layer(
                hidden,
                positions,
                token_slots,
                metadata.token_page_table,
                visible_lengths,
                shared_selection=selection,
                prefill_end=prefill_end,
                valid_mask=valid_mask,
            )
            if index in taps:
                column = taps.index(index) * hidden.shape[-1]
                self.context_capture(capture, hidden, column)

        if not self.sample and self.scoring_fn is None:
            return None, None, (capture[0] if capture is not None else selection), None

        normed_all = torch.empty_like(hidden)
        rms_norm(hidden, self.norm_w, normed_all, self.eps, round_before_weight=True)

        if self.feedback is not None:
            self.feedback.copy_(normed_all)
        if self.scoring_fn is not None:
            self.scoring_fn(normed_all)
        if not self.sample:
            return None, None, (capture[0] if capture is not None else selection), None

        sampled_hidden = normed_all.index_select(0, metadata.sample_indices)
        logits = self.head(sampled_hidden)
        if capture is not None:
            return sampled_hidden, logits, capture[0], None
        return sampled_hidden, logits, selection, normed_all
