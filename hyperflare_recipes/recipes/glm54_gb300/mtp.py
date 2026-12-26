# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""SM103 GLM-5.4 Layer-78 Multi-Token Prediction (MTP) drafter with 100% HBM inline-4-bit-CSF MoE."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch

from hyperflare_recipes.components.sm103_cutedsl_moe import (
    PreparedSm103CuteDslMoE,
    allocate_cutedsl_moe_scratch,
)

from .config import Glm54Config
from .decoder import Glm54DecoderScratch, run_swiglu_into
from .linear import run_linear_into
from .mla import Glm54MlaScratch, PreparedGlm54MlaEngine, glm54_rms_norm_into
from .pool import ContinuationPool
from .weights import Glm54ModelWeights, Glm54MtpWeights


@dataclass(frozen=True)
class Glm54MtpScratch:
    """Preallocated zero-allocation scratch for GLM-5.4 Layer-78 MTP draft & cache absorption."""

    num_tokens: int
    tok_idx: torch.Tensor  # [M] int64
    embedded: torch.Tensor  # [M, 6144] bf16
    enormed: torch.Tensor  # [M, 6144] bf16
    hnormed: torch.Tensor  # [M, 6144] bf16
    concat_eh: torch.Tensor  # [M, 12288] bf16
    hidden: torch.Tensor  # [M, 6144] bf16
    normed: torch.Tensor  # [M, 6144] bf16
    branch_out: torch.Tensor  # [M, 6144] bf16
    shared_gu: torch.Tensor  # [M, 4096] bf16
    shared_act: torch.Tensor  # [M, 2048] bf16
    shared_out: torch.Tensor  # [M, 6144] bf16
    head_normed: torch.Tensor  # [M, 6144] bf16
    router_logits_bf16: torch.Tensor  # [M, 256] bf16
    router_logits_fp32: torch.Tensor  # [M, 256] fp32
    mla: Glm54MlaScratch
    moe_shared_scratch: dict[str, torch.Tensor] | None

    @classmethod
    def allocate(
        cls,
        num_tokens: int,
        max_seq_len: int,
        config: Glm54Config,
        device: torch.device,
        *,
        batch_size: int = 1,
        is_prefill: bool = False,
        cache_only: bool = False,
        mla_scratch: Glm54MlaScratch | None = None,
        moe_shared_scratch: dict[str, torch.Tensor] | None = None,
        gemm_workspace: torch.Tensor | None = None,
        idx_gvr2_ws: torch.Tensor | None = None,
        idx_logits: torch.Tensor | None = None,
        moe_quant_format: str = "nvfp4_static",
    ) -> Glm54MtpScratch:
        m = int(num_tokens)
        h = config.hidden_size
        mla = (
            mla_scratch
            if mla_scratch is not None
            else Glm54MlaScratch.allocate(
                m,
                max_seq_len,
                config,
                device,
                batch_size=batch_size,
                is_prefill=is_prefill,
                gemm_workspace=gemm_workspace,
                idx_gvr2_ws=idx_gvr2_ws,
                idx_logits=idx_logits,
            )
        )
        moe_scratch = (
            None
            if cache_only
            else (
                moe_shared_scratch
                if moe_shared_scratch is not None
                else allocate_cutedsl_moe_scratch(
                    max_tokens=m,
                    num_experts=config.n_routed_experts,
                    max_hbm_slots=config.n_routed_experts,
                    hidden_size=h,
                    intermediate_size=config.moe_intermediate_size,
                    top_k=config.num_experts_per_tok,
                    device=device,
                    quant_format=moe_quant_format,
                )
            )
        )
        concat_eh = torch.empty((m, 2 * h), dtype=torch.bfloat16, device=device)
        return cls(
            num_tokens=m,
            tok_idx=torch.empty((m,), dtype=torch.int64, device=device),
            embedded=torch.empty((m, h), dtype=torch.bfloat16, device=device),
            enormed=concat_eh[:, :h],
            hnormed=concat_eh[:, h:],
            concat_eh=concat_eh,
            hidden=torch.empty((m, h), dtype=torch.bfloat16, device=device),
            normed=torch.empty((m, h), dtype=torch.bfloat16, device=device),
            branch_out=torch.empty((m, h), dtype=torch.bfloat16, device=device),
            shared_gu=torch.empty((1 if cache_only else m, 2 * config.moe_intermediate_size), dtype=torch.bfloat16, device=device),
            shared_act=torch.empty((1 if cache_only else m, config.moe_intermediate_size), dtype=torch.bfloat16, device=device),
            shared_out=torch.empty((1 if cache_only else m, h), dtype=torch.bfloat16, device=device),
            head_normed=torch.empty((1 if cache_only else m, h), dtype=torch.bfloat16, device=device),
            router_logits_bf16=torch.empty((1 if cache_only else m, config.n_routed_experts), dtype=torch.bfloat16, device=device),
            router_logits_fp32=torch.empty((1 if cache_only else m, config.n_routed_experts), dtype=torch.float32, device=device),
            mla=mla,
            moe_shared_scratch=moe_scratch,
        )

    def slice(
        self,
        num_tokens: int,
        config: Glm54Config,
        *,
        batch_size: int = 1,
        is_prefill: bool = False,
        cache_only: bool = False,
    ) -> Glm54MtpScratch:
        """Return a zero-copy capacity-``num_tokens`` view sharing backing buffers across graph buckets."""
        m = int(num_tokens)
        if m <= 0 or m > self.num_tokens:
            raise ValueError(f"Requested MTP slice num_tokens={m} exceeds allocated capacity {self.num_tokens}")
        h = config.hidden_size
        concat_eh = self.concat_eh[:m]
        return Glm54MtpScratch(
            num_tokens=m,
            tok_idx=self.tok_idx[:m],
            embedded=self.embedded[:m],
            enormed=concat_eh[:, :h],
            hnormed=concat_eh[:, h:],
            concat_eh=concat_eh,
            hidden=self.hidden[:m],
            normed=self.normed[:m],
            branch_out=self.branch_out[:m],
            shared_gu=self.shared_gu if cache_only else self.shared_gu[:m],
            shared_act=self.shared_act if cache_only else self.shared_act[:m],
            shared_out=self.shared_out if cache_only else self.shared_out[:m],
            head_normed=self.head_normed if cache_only else self.head_normed[:m],
            router_logits_bf16=self.router_logits_bf16 if cache_only else self.router_logits_bf16[:m],
            router_logits_fp32=self.router_logits_fp32 if cache_only else self.router_logits_fp32[:m],
            mla=self.mla.slice(m, config, batch_size=batch_size, is_prefill=is_prefill),
            moe_shared_scratch=None if cache_only else self.moe_shared_scratch,
        )


class PreparedGlm54Mtp:
    """CUDA-graph-capturable GLM-5.4 Layer-78 MTP drafter and cache-absorption engine.

    Exact Layer-78 MTP equation:
        ``x = eh_proj(cat([RMSNorm(embed(tok), enorm), RMSNorm(prev_hidden, hnorm)]))``
        ``x = x + MLA_78(RMSNorm(x, input_layernorm))``
        ``x = x + MoE_78(RMSNorm(x, post_attention_layernorm)) + SharedExpert_78(...)``
        ``logits = lm_head(RMSNorm(x, shared_head.norm))``
    """

    def __init__(
        self,
        weights: Glm54ModelWeights,
        scratch: Glm54MtpScratch,
        *,
        kernel_cache: Path,
        is_prefill: bool = False,
        cache_only: bool = False,
        shared_stream: torch.cuda.Stream | None = None,
        compute_sms: int | None = None,
        mla_workspace: torch.Tensor | None = None,
    ) -> None:
        if weights.mtp is None:
            raise ValueError("PreparedGlm54Mtp requires weights.mtp (Layer 78)")
        self.weights = weights
        self.mtp: Glm54MtpWeights = weights.mtp
        self.config = weights.config
        self.scratch = scratch
        self.device = weights.final_norm.device
        self.cache_only = bool(cache_only)

        self.mla = PreparedGlm54MlaEngine(
            self.config,
            scratch.num_tokens,
            self.device,
            inv_freq=weights.inv_freq,
            mrope_axes=weights.mrope_axes,
            hadamard_128=weights.hadamard_128,
            is_prefill=is_prefill,
            cache_only=self.cache_only,
            workspace_buffer=mla_workspace,
        )
        # MTP Layer 78 is 100% HBM-resident inline-4-bit-CSF (4.79 GiB).
        self.moe = (
            None
            if self.cache_only
            else PreparedSm103CuteDslMoE(
                num_tokens=scratch.num_tokens,
                num_experts=self.config.n_routed_experts,
                hbm_slots=self.config.n_routed_experts,
                hidden_size=self.config.hidden_size,
                intermediate_size=self.config.moe_intermediate_size,
                top_k=self.config.num_experts_per_tok,
                scaling_factor=self.config.routed_scaling_factor,
                quant_format=weights.parallax.moe_quant_format,
                kernel_cache=kernel_cache,
                device=self.device,
                full_hbm_only=True,
                shared_scratch=scratch.moe_shared_scratch,
                shared_stream=shared_stream,
                compute_sms=compute_sms,
                situ_beta=None,
                situ_linear_beta=None,
            )
        )

    def forward(
        self,
        token_ids: torch.Tensor,
        prev_hidden: torch.Tensor,
        pool: ContinuationPool,
        *,
        positions: torch.Tensor,
        seq_positions: torch.Tensor,
        slot_mapping: torch.Tensor,
        block_table: torch.Tensor,
        requests: torch.Tensor,
        state_slots: torch.Tensor,
        seq_lens: torch.Tensor,
        cache_only: bool = False,
        out_hidden: torch.Tensor | None = None,
        out_head_normed: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run one MTP Layer-78 step; returns ``(post_layer_hidden, shared_head_normed)``."""
        c = self.config
        s = self.scratch
        m = self.mtp
        layer = m.layer

        # 1. Embed token + enorm / hnorm into contiguous concat_eh [M, 12288] -> eh_proj -> [M, 6144]
        s.tok_idx.copy_(token_ids)
        s.tok_idx.clamp_(0, c.vocab_size - 1)
        torch.index_select(self.weights.embedding, 0, s.tok_idx, out=s.embedded)
        glm54_rms_norm_into(s.embedded, m.enorm, s.enormed, eps=c.rms_norm_eps)
        glm54_rms_norm_into(prev_hidden, m.hnorm, s.hnormed, eps=c.rms_norm_eps)
        run_linear_into(
            s.concat_eh,
            m.eh_proj,
            s.hidden,
            act_q=s.mla.mxfp8_act_q,
            act_sf=s.mla.mxfp8_act_sf,
            out_pad_buf=s.mla.mxfp8_out_pad,
            workspace=s.mla.gemm_workspace,
        )

        # 2. Layer-78 MLA (or cache-only KV + indexer write during target absorption)
        glm54_rms_norm_into(s.hidden, layer.input_norm, s.normed, eps=c.rms_norm_eps)
        self.mla.run_layer(
            s.normed,
            layer.attention,
            s.mla,
            positions=positions,
            seq_positions=seq_positions,
            slot_mapping=slot_mapping,
            block_table=block_table,
            requests=requests,
            state_slots=state_slots,
            seq_lens=seq_lens,
            kv_cache=pool.draft_kv_cache(),
            index_cache=pool.draft_index_cache(),
            topk_buf=s.mla.cur_topk,
            run_indexer=True,
            is_cycle1=False,
            cache_only=cache_only,
            out=s.branch_out,
        )
        if cache_only:
            return s.hidden, s.head_normed

        s.hidden.add_(s.branch_out)

        # 3. Layer-78 100% HBM inline-4-bit-CSF MoE + shared expert
        glm54_rms_norm_into(s.hidden, layer.post_attn_norm, s.normed, eps=c.rms_norm_eps)
        assert layer.experts is not None and layer.router is not None and layer.correction is not None
        shared_mlp = layer.shared_mlp

        def _shared_fn(x_in: torch.Tensor) -> torch.Tensor:
            assert shared_mlp is not None
            return run_swiglu_into(
                x_in,
                shared_mlp,
                s.shared_gu,
                s.shared_act,
                s.shared_out,
                act_q=s.mla.mxfp8_act_q,
                act_sf=s.mla.mxfp8_act_sf,
                out_pad_buf=s.mla.mxfp8_out_pad,
                workspace=s.mla.gemm_workspace,
            )

        assert self.moe is not None
        router_logits = None
        if not self.moe.supports_fused_bf16_router(layer.router):
            torch.matmul(s.normed, layer.router.T, out=s.router_logits_bf16)
            s.router_logits_fp32.copy_(s.router_logits_bf16)
            router_logits = s.router_logits_fp32
        self.moe.forward_layer(
            s.normed,
            router_logits,
            layer.correction,
            layer.experts,
            _shared_fn if shared_mlp is not None else None,
            s.branch_out,
            use_dekker=False,
            router_weight=layer.router,
        )
        s.hidden.add_(s.branch_out)

        h_dst = s.hidden if out_hidden is None else out_hidden
        if out_hidden is not None:
            out_hidden.copy_(s.hidden)
        hn_dst = s.head_normed if out_head_normed is None else out_head_normed
        glm54_rms_norm_into(s.hidden, m.shared_head_norm, hn_dst, eps=c.rms_norm_eps)
        return h_dst, hn_dst
