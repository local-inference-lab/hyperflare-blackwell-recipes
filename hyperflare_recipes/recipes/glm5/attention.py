# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Prepared GlmMoeDsa 656-byte interleaved-RoPE Sparse MLA + selective 21-full / 57-shared FP8 DSA Indexer."""

from __future__ import annotations

import torch
from flashinfer.triton.norm import rms_norm

from hyperflare_recipes.components.fp8_indexer import PreparedGlmDsaFP8Indexer
from hyperflare_recipes.components.glm_nsa_mla_sm103 import (
    GLM_NSA_HEADS,
    GLM_NSA_NOPE_DIM,
    GLM_NSA_PAGE_TOKENS,
    GLM_NSA_ROPE_DIM,
    Sm103GlmNsaPrefillSparseMLA,
    Sm103GlmNsaSparseMLA,
    apply_interleaved_rope_qk,
    compute_glm_dsa_inv_freq,
    write_glm_nsa_mla_cache,
)
from hyperflare_recipes.components.linear import BatchedUnquantizedProjection, prepare_projection
from ignition.preparation.examples import declaration_tensor
from ignition.preparation.persistent import persistent_copy
from ignition.preparation.tensor_metadata import record_numeric_tensor
from ignition.preparation.tuning import register_finalizer

from .config import Glm5Config
from .pool import ContinuationPool


def token_slots_from_pages(positions: torch.Tensor, token_page_table: torch.Tensor) -> torch.Tensor:
    """Compute physical 64-token record indices ``page * 64 + (pos % 64)`` (-1 for inactive or OOB rows)."""
    max_tokens = token_page_table.shape[1] * GLM_NSA_PAGE_TOKENS
    safe_pos = positions.clamp_min(0)
    in_bounds = (positions >= 0) & (safe_pos < max_tokens)
    max_col = max(0, token_page_table.shape[1] - 1)
    page_col = (safe_pos // GLM_NSA_PAGE_TOKENS).clamp(0, max_col)
    row_ids = torch.arange(positions.shape[0], device=positions.device)
    pages = token_page_table[row_ids, page_col].to(torch.int64)
    valid = in_bounds & (pages >= 0)
    return torch.where(valid, pages * GLM_NSA_PAGE_TOKENS + (safe_pos % GLM_NSA_PAGE_TOKENS), -1).to(torch.int32)


def build_rotary_inv_freq(config: Glm5Config, device: torch.device) -> torch.Tensor:
    """Persistent 32-element FP32 inverse-frequency vector derived strictly from ``qk_rope_head_dim=64``."""
    inv = compute_glm_dsa_inv_freq(
        qk_rope_head_dim=config.qk_rope_head_dim,
        rope_theta=config.rope_theta,
        device=device,
    )
    persisted = persistent_copy(inv)
    record_numeric_tensor(persisted)
    return persisted


class PreparedGlm5Attention:
    """Single-rank 64-head GLM_NSA Sparse MLA layer on SM103.

    * Always writes this layer's 656-byte latent + BF16 interleaved-RoPE ``k_rope`` record.
    * When ``is_full_indexer=True``, runs ``PreparedGlmDsaFP8Indexer`` (``LayerNorm(128, eps=1e-6)``
      before 64-dim interleaved RoPE on ``[:64]``) and returns new ``(selected_indices, selected_lengths)``.
    * When ``is_full_indexer=False``, consumes the caller-threaded ``(selected_indices, selected_lengths)``
      without allocating or touching an index cache.
    """

    def __init__(
        self,
        layer_idx: int,
        weights: dict[str, object],
        source: torch.Tensor,
        pool: ContinuationPool,
        page_table: torch.Tensor,
        inv_freq: torch.Tensor,
        *,
        config: Glm5Config,
        mode: str,
        is_full_indexer: bool,
        cache_only: bool = False,
        session,
        name: str,
        workspace,
        examples=None,
    ):
        rows, hidden = source.shape
        device = source.device
        self.layer_idx = int(layer_idx)
        self.mode = mode
        self.is_full_indexer = bool(is_full_indexer)
        self.cache_only = bool(cache_only)
        self.eps = float(config.rms_norm_eps)
        self.attention_scaling = float(config.attention_scaling)
        self.softmax_scale = float(config.softmax_scale)
        self.topk = int(config.index_topk)
        self.inv_freq = inv_freq

        self.q_a_norm_w = weights.get("q_a_layernorm.weight") if self.cache_only else weights["q_a_layernorm.weight"]
        self.kv_a_norm_w = weights["kv_a_layernorm.weight"]
        self.latent_cache = pool.latent_cache(layer_idx)
        self.index_cache = pool.index_cache(layer_idx) if self.is_full_indexer else None

        self.kv_a_buf = declaration_tensor(examples, "glm5.attn.kv_a", (rows, GLM_NSA_NOPE_DIM + GLM_NSA_ROPE_DIM), torch.bfloat16, device)
        self.kv_a_proj = prepare_projection(
            source,
            weights["kv_a_proj_with_mqa"],
            self.kv_a_buf,
            session=session,
            name=f"{name}.kv_a_proj",
            workspace=workspace,
            activation_mode="auto",
        ).functional(session=session)

        self.q_a_buf = None
        self.q_a_proj = None
        if not self.cache_only:
            self.q_a_buf = declaration_tensor(examples, "glm5.attn.q_a", (rows, config.q_lora_rank), torch.bfloat16, device)
            self.q_a_proj = prepare_projection(
                source,
                weights["q_a_proj"],
                self.q_a_buf,
                session=session,
                name=f"{name}.q_a_proj",
                workspace=workspace,
                activation_mode="auto",
            ).functional(session=session)

        self.indexer = None
        if self.is_full_indexer:
            if self.index_cache is None:
                raise ValueError(f"layer {layer_idx}: full DSA indexer requires an allocated [pages, 64, 132] index cache")
            lengths_ex = (
                None
                if self.cache_only
                else declaration_tensor(examples, "glm5.attn.idx_len", (rows,), torch.int32, device)
            )
            self.indexer = PreparedGlmDsaFP8Indexer(
                weights,
                source,
                self.q_a_buf,
                self.index_cache,
                None if self.cache_only else page_table,
                lengths_ex,
                inv_freq,
                mode="prefill" if mode == "prefill" else "decode",
                eps=config.index_norm_eps,
                topk=config.index_topk,
                attention_scaling=config.attention_scaling,
                keys_only=self.cache_only,
                session=session,
                name=f"{name}.indexer",
                workspace=workspace,
                examples=examples,
            )

        if self.cache_only:
            register_finalizer(session, self._release_examples)
            return

        qk_head_dim = config.qk_nope_head_dim + config.qk_rope_head_dim  # 256
        self.q_b_buf = declaration_tensor(examples, "glm5.attn.q_b", (rows, GLM_NSA_HEADS * qk_head_dim), torch.bfloat16, device)
        self.q_b_proj = prepare_projection(
            self.q_a_buf,
            weights["q_b_proj"],
            self.q_b_buf,
            session=session,
            name=f"{name}.q_b_proj",
            workspace=workspace,
            activation_mode="auto",
        ).functional(session=session)

        q_view = self.q_b_buf.view(rows, GLM_NSA_HEADS, qk_head_dim)
        self.q_nope_ex = q_view[:, :, : config.qk_nope_head_dim]  # [rows, 64, 192]
        self.q_absorbed_ex = declaration_tensor(examples, "glm5.attn.q_abs", (rows, GLM_NSA_HEADS, GLM_NSA_NOPE_DIM), torch.bfloat16, device)
        self.q_rope_ex = declaration_tensor(examples, "glm5.attn.q_rope", (rows, GLM_NSA_HEADS, GLM_NSA_ROPE_DIM), torch.bfloat16, device)
        self.attended_ex = declaration_tensor(examples, "glm5.attn.attended", (rows, GLM_NSA_HEADS, GLM_NSA_NOPE_DIM), torch.bfloat16, device)
        self.expanded_ex = declaration_tensor(examples, "glm5.attn.expanded", (rows, GLM_NSA_HEADS, config.v_head_dim), torch.bfloat16, device)
        self.out_ex = declaration_tensor(examples, "glm5.attn.out", (rows, hidden), torch.bfloat16, device)

        self.query_absorption = BatchedUnquantizedProjection(
            self.q_nope_ex.transpose(0, 1),
            weights["kv_b_absorb"],
            self.q_absorbed_ex.transpose(0, 1),
            major="n",
            session=session,
            name=f"{name}.absorb_query",
        ).functional(session=session)

        self.value_expansion = BatchedUnquantizedProjection(
            self.attended_ex.transpose(0, 1),
            weights["kv_b_expand"],
            self.expanded_ex.transpose(0, 1),
            major="k",
            session=session,
            name=f"{name}.expand_value",
        ).functional(session=session)

        self.o_proj = prepare_projection(
            self.expanded_ex.view(rows, -1),
            weights["o_proj"],
            self.out_ex,
            session=session,
            name=f"{name}.o_proj",
            workspace=workspace,
            activation_mode="auto",
        ).functional(session=session)

        sel_ex = declaration_tensor(examples, "glm5.attn.sel", (rows, self.topk), torch.int32, device)
        len_ex = declaration_tensor(examples, "glm5.attn.len", (rows,), torch.int32, device)
        if mode == "prefill":
            end_ex = declaration_tensor(examples, "glm5.attn.end", (1,), torch.int64, device)
            self.mla = Sm103GlmNsaPrefillSparseMLA(
                self.q_absorbed_ex,
                self.q_rope_ex,
                self.latent_cache,
                sel_ex,
                len_ex,
                page_table[0],
                end_ex,
                self.attended_ex,
                softmax_scale=self.softmax_scale,
                session=session,
                name=f"{name}.mla",
                workspace=workspace,
            ).functional(session=session)
        else:
            self.mla = Sm103GlmNsaSparseMLA(
                self.q_absorbed_ex,
                self.q_rope_ex,
                self.latent_cache,
                sel_ex,
                len_ex,
                len_ex,
                self.attended_ex,
                softmax_scale=self.softmax_scale,
                page_table=page_table,
                session=session,
                name=f"{name}.mla",
                workspace=workspace,
                examples=examples,
            ).functional(session=session)

        register_finalizer(session, self._release_examples)

    def _release_examples(self):
        self.kv_a_buf = self.q_a_buf = None
        if not self.cache_only:
            self.q_b_buf = self.q_nope_ex = self.q_absorbed_ex = None
            self.q_rope_ex = self.attended_ex = self.expanded_ex = self.out_ex = None

    def write_cache_only(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        token_slots: torch.Tensor,
        page_table: torch.Tensor,
        visible_lengths: torch.Tensor,
    ) -> None:
        """Absorb KV (and optional dedicated MTP index keys) without running attention or O-proj."""
        rows = hidden_states.shape[0]
        kv_a = self.kv_a_proj(hidden_states)
        kv_nope = torch.empty((rows, GLM_NSA_NOPE_DIM), dtype=torch.bfloat16, device=hidden_states.device)
        rms_norm(kv_a[:, :GLM_NSA_NOPE_DIM], self.kv_a_norm_w, kv_nope, self.eps, round_before_weight=True)
        dummy_q = kv_a[:, GLM_NSA_NOPE_DIM:].unsqueeze(1)  # [rows, 1, 64]
        _, k_rope = apply_interleaved_rope_qk(
            dummy_q,
            kv_a[:, GLM_NSA_NOPE_DIM:],
            positions,
            self.inv_freq,
            attention_scaling=self.attention_scaling,
        )
        write_glm_nsa_mla_cache(kv_nope, k_rope, token_slots, self.latent_cache)

        del page_table, visible_lengths
        if self.indexer is not None:
            self.indexer.write_keys_only(hidden_states, positions, token_slots)

    def __call__(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        token_slots: torch.Tensor,
        page_table: torch.Tensor,
        visible_lengths: torch.Tensor,
        *,
        shared_selection: tuple[torch.Tensor, torch.Tensor] | None = None,
        prefill_end: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        if self.cache_only:
            raise RuntimeError(
                f"layer {self.layer_idx}: PreparedGlm5Attention(cache_only=True) only supports write_cache_only()"
            )
        rows = hidden_states.shape[0]
        q_a = self.q_a_proj(hidden_states)
        q_resid = torch.empty_like(q_a)
        rms_norm(q_a, self.q_a_norm_w, q_resid, self.eps, round_before_weight=True)

        kv_a = self.kv_a_proj(hidden_states)
        kv_nope = torch.empty((rows, GLM_NSA_NOPE_DIM), dtype=torch.bfloat16, device=hidden_states.device)
        rms_norm(kv_a[:, :GLM_NSA_NOPE_DIM], self.kv_a_norm_w, kv_nope, self.eps, round_before_weight=True)

        q_full = self.q_b_proj(q_resid).view(rows, GLM_NSA_HEADS, 256)
        q_nope = q_full[:, :, :192]
        q_pe_raw = q_full[:, :, 192:]
        q_rope, k_rope = apply_interleaved_rope_qk(
            q_pe_raw,
            kv_a[:, GLM_NSA_NOPE_DIM:],
            positions,
            self.inv_freq,
            attention_scaling=self.attention_scaling,
        )
        write_glm_nsa_mla_cache(kv_nope, k_rope, token_slots, self.latent_cache)

        if self.indexer is not None:
            selection = self.indexer(hidden_states, q_resid, positions, token_slots, page_table, visible_lengths)
        else:
            if shared_selection is None:
                raise ValueError(f"layer {self.layer_idx}: shared DSA layer requires preceding full-layer selection")
            selection = shared_selection
        selected_indices, selected_lengths = selection

        q_absorbed = self.query_absorption(q_nope.transpose(0, 1)).transpose(0, 1)
        if self.mode == "prefill":
            if prefill_end is None:
                prefill_end = (positions.max() + 1).clamp_min(0).reshape(1).to(torch.int64)
            attended = self.mla(
                q_absorbed,
                q_rope,
                selected_indices,
                selected_lengths,
                page_table[0],
                prefill_end,
                cache=self.latent_cache,
            )
        else:
            attended = self.mla(
                q_absorbed,
                q_rope,
                selected_indices,
                visible_lengths,
                selected_lengths,
                page_table=page_table,
                cache=self.latent_cache,
            )
        expanded = self.value_expansion(attended.transpose(0, 1)).transpose(0, 1).contiguous()
        out = self.o_proj(expanded.view(rows, -1))
        return out, selection
