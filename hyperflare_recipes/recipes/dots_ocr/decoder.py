# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Single-GPU 28-layer Qwen2.5-1.5B dense decoder for Dots.OCR (BF16 / MXFP8, BF16 / FP8 KV)."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from hyperflare_recipes.components.embedding import PreparedEmbedding
from hyperflare_recipes.components.linear import QuantizedProjection, UnquantizedProjection
from hyperflare_recipes.components.mlp import MLPScratch, PreparedMLP
from hyperflare_recipes.components.paged_attention import PreparedPagedAttention
from hyperflare_recipes.components.paged_schedule import PreparedPagedSchedules
from hyperflare_recipes.components.rms_norm import PreparedIndexedRMSNorm, PreparedRMSNorm
from hyperflare_recipes.components.vocabulary import PreparedVocabularyProjection
from ignition.preparation.persistent import persistent_copy

from b12x.gemm.blockscaled import MXFP8LinearWeight
from b12x.quantization import mxfp8

from .config import PAGE_TOKENS
from .cute_decode_megakernel import MEGAKERNEL_MAX_BATCH, cute_decode_megakernel_28l
from .cute_kernels import (
    cute_llm_qkv_bias_rope_kv_write,
    cute_residual_rmsnorm_mxfp8,
    supports_sm12x_fused_mxfp8,
)


def _linear(source, weight, output, *, session, name, workspace, encoded=None):
    if isinstance(weight, torch.Tensor):
        return UnquantizedProjection(source, weight, output, session=session, name=name).functional(session=session)
    return QuantizedProjection(
        source,
        weight,
        output,
        session=session,
        name=name,
        workspace=workspace,
        activation_mode="auto",
        encoded=encoded,
    ).functional(session=session)


@dataclass(frozen=True)
class DecoderScratch:
    residual: torch.Tensor
    normalized: torch.Tensor
    qkv: torch.Tensor
    query: torch.Tensor
    attended: torch.Tensor
    attn_out: torch.Tensor
    mlp: MLPScratch
    hidden: torch.Tensor
    local_logits: torch.Tensor
    logits: torch.Tensor

    @classmethod
    def allocate(cls, config, tokens: int, samples: int, device: torch.device) -> DecoderScratch:
        def zeros(*shape, dtype=torch.bfloat16):
            return torch.zeros(shape, dtype=dtype, device=device)

        h, d = config.num_heads, config.head_dim
        kv = config.num_kv_heads
        return cls(
            residual=zeros(tokens, config.hidden),
            normalized=zeros(tokens, config.hidden),
            qkv=zeros(tokens, (h + 2 * kv) * d),
            query=zeros(tokens, h, d),
            attended=zeros(tokens, h, d),
            attn_out=zeros(tokens, config.hidden),
            mlp=MLPScratch.allocate(tokens, config.hidden, config.intermediate, device),
            hidden=zeros(samples, config.hidden),
            local_logits=zeros(samples, config.vocabulary),
            logits=zeros(samples, config.vocabulary),
        )

    def rows(self, tokens: int, samples: int) -> DecoderScratch:
        return DecoderScratch(
            residual=self.residual[:tokens],
            normalized=self.normalized[:tokens],
            qkv=self.qkv[:tokens],
            query=self.query[:tokens],
            attended=self.attended[:tokens],
            attn_out=self.attn_out[:tokens],
            mlp=self.mlp.rows(tokens),
            hidden=self.hidden[:samples],
            local_logits=self.local_logits[:samples],
            logits=self.logits[:samples],
        )


def build_rope_tables(context: int, head_dim: int, theta: float, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32, device=device) / head_dim))
    pos = torch.arange(context, dtype=torch.float32, device=device)
    freqs = torch.outer(pos, inv_freq)
    return persistent_copy(freqs.cos().contiguous()), persistent_copy(freqs.sin().contiguous())


class PreparedDecoderLayer:
    def __init__(
        self,
        index: int,
        weights,
        config,
        scratch: DecoderScratch,
        metadata,
        pool,
        *,
        mode: str,
        lengths: torch.Tensor,
        schedules: PreparedPagedSchedules,
        session,
        workspace,
        name: str,
    ):
        self.index = index
        self.qkv_bias = weights.qkv_bias
        self.key_cache, self.value_cache = pool.attention(index, config)
        eps = config.rms_norm_eps
        self._eps = eps
        s = scratch
        tokens = s.residual.shape[0]
        # Fuse Residual+RMSNorm+MXFP8 for SM120/SM121 W8A8 TMA GEMM shapes (prefill M>=128);
        # decode shapes (M<=64) use A16W8 MXFP8_TC_GEMV, and SM103 uses QuantizedProjection's
        # native activation path.
        self._fused_mxfp8 = (
            tokens >= 128
            and isinstance(weights.qkv, MXFP8LinearWeight)
            and supports_sm12x_fused_mxfp8(s.residual.device)
        )
        enc_template = None
        if self._fused_mxfp8:
            self._enc_v_sh, self._enc_sr_sh, self._enc_sm_sh = mxfp8.dense_rows_storage_shapes(tokens, config.hidden)
            enc_template = mxfp8.dense_rows_from_bases(
                torch.zeros(self._enc_v_sh, dtype=torch.float8_e4m3fn, device=s.residual.device),
                torch.zeros(self._enc_sr_sh, dtype=torch.uint8, device=s.residual.device),
                torch.zeros(self._enc_sm_sh, dtype=torch.uint8, device=s.residual.device),
            )
            self.input_norm_w = weights.input_norm
            self.post_norm_w = weights.post_attention_norm
            self.input_norm = self.post_norm = None
        else:
            self._enc_v_sh = self._enc_sr_sh = self._enc_sm_sh = None
            self.input_norm_w = self.post_norm_w = None
            if index == 0:
                self.input_norm = PreparedRMSNorm(
                    s.residual, weights.input_norm, s.normalized, eps=eps, session=session, name=f"{name}.input_norm"
                ).functional()
            else:
                self.input_norm = PreparedRMSNorm(
                    s.residual,
                    weights.input_norm,
                    s.normalized,
                    residual=s.mlp.output,
                    eps=eps,
                    session=session,
                    name=f"{name}.input_norm",
                ).functional()
            self.post_norm = PreparedRMSNorm(
                s.residual,
                weights.post_attention_norm,
                s.normalized,
                residual=s.attn_out,
                eps=eps,
                session=session,
                name=f"{name}.post_norm",
            ).functional()

        self.qkv = _linear(
            s.normalized,
            weights.qkv,
            s.qkv,
            session=session,
            name=f"{name}.qkv",
            workspace=workspace,
            encoded=enc_template,
        )
        self.attention = PreparedPagedAttention(
            s.query,
            self.key_cache,
            self.value_cache,
            metadata.page_table,
            lengths,
            metadata.query_start_loc,
            s.attended,
            mode=mode,
            tuning_page_count=int(pool.memory_capacity[1].item()),
            width=1,
            session=session,
            workspace=workspace,
            name=f"{name}.attn",
            schedules=schedules,
        ).functional(session=session, cache_seqlens=None, page_table=None, cu_seqlens_q=None, schedule_storage=None)
        self.o_proj = _linear(
            s.attended.flatten(1), weights.output, s.attn_out, session=session, name=f"{name}.o_proj", workspace=workspace
        )
        self.mlp = PreparedMLP(
            s.normalized,
            weights.mlp,
            s.mlp.gate_up,
            s.mlp.intermediate,
            s.mlp.output,
            session=session,
            name=f"{name}.mlp",
            workspace=workspace,
            activation_mode="auto",
            encoded=enc_template,
        ).functional(session=session)
        self.q_shape = tuple(s.query.shape)

    def __call__(
        self,
        residual,
        prev_mlp,
        *,
        metadata,
        slots,
        lengths,
        cos_table,
        sin_table,
        schedule_storage,
        kv_only: bool = False,
    ):
        dev = residual.device
        if self._fused_mxfp8:
            q_act = torch.empty(self._enc_v_sh, dtype=torch.float8_e4m3fn, device=dev)
            sr_act = torch.empty(self._enc_sr_sh, dtype=torch.uint8, device=dev)
            sm_act = torch.empty(self._enc_sm_sh, dtype=torch.uint8, device=dev)
            cute_residual_rmsnorm_mxfp8(
                residual, None if self.index == 0 else prev_mlp, self.input_norm_w, q_act, sr_act, sm_act, eps=self._eps
            )
            qkv = self.qkv(residual, encoded_bases=(q_act, sr_act, sm_act))
        else:
            normalized = self.input_norm(residual) if self.index == 0 else self.input_norm(residual, prev_mlp)
            qkv = self.qkv(normalized)
        query = torch.empty(self.q_shape, dtype=torch.bfloat16, device=dev)
        cute_llm_qkv_bias_rope_kv_write(
            qkv,
            self.qkv_bias,
            metadata.positions,
            slots,
            cos_table,
            sin_table,
            query,
            self.key_cache,
            self.value_cache,
        )
        if kv_only:
            return None
        attended = self.attention(
            query,
            page_table=metadata.page_table,
            cache_seqlens=lengths,
            cu_seqlens_q=metadata.query_start_loc,
            schedule_storage=schedule_storage,
        )
        attn_out = self.o_proj(attended.flatten(1))
        if self._fused_mxfp8:
            q_act2 = torch.empty(self._enc_v_sh, dtype=torch.float8_e4m3fn, device=dev)
            sr_act2 = torch.empty(self._enc_sr_sh, dtype=torch.uint8, device=dev)
            sm_act2 = torch.empty(self._enc_sm_sh, dtype=torch.uint8, device=dev)
            cute_residual_rmsnorm_mxfp8(residual, attn_out, self.post_norm_w, q_act2, sr_act2, sm_act2, eps=self._eps)
            return self.mlp(residual, encoded_bases=(q_act2, sr_act2, sm_act2))
        normalized = self.post_norm(residual, attn_out)
        return self.mlp(normalized)


class PreparedDecoder:
    def __init__(
        self,
        weights,
        scratch: DecoderScratch,
        metadata,
        pool,
        *,
        cos_table: torch.Tensor,
        sin_table: torch.Tensor,
        mode: str,
        session,
        workspace,
        name: str,
        vision_state=None,
        sample: bool = True,
        megakernel_scratch: torch.Tensor | None = None,
    ):
        self.weights = weights
        self.scratch = scratch
        self.metadata = metadata
        self.pool = pool
        self.cos_table = cos_table
        self.sin_table = sin_table
        self.mode = mode
        self.sample = bool(sample)
        self.vision = vision_state if mode == "prefill" else None
        self.auxiliary = None
        self.megakernel_scratch = megakernel_scratch

        config = weights.config
        tokens = int(scratch.residual.shape[0])
        self._use_megakernel = (
            mode == "decode"
            and megakernel_scratch is not None
            and getattr(weights, "stacked_mxfp8", None) is not None
            and 1 <= tokens <= MEGAKERNEL_MAX_BATCH
        )

        self.embedding = PreparedEmbedding(
            weights.embedding,
            metadata.token_ids,
            scratch.residual,
            num_rows=metadata.live_counts[:1],
            session=session,
            name=f"{name}.embedding",
        ).functional(session=session, dynamic_inputs=True)

        if self._use_megakernel:
            self.cache_lengths = None
            self.schedules = None
            self.layers = ()
            k_list, v_list = [], []
            for i in range(config.layers):
                kc, vc = pool.attention(i, config)
                k_list.append(kc)
                v_list.append(vc)
            self._k_caches = k_list
            self._v_caches = v_list
        else:
            self._k_caches = self._v_caches = ()
            self.cache_lengths = torch.zeros_like(metadata.lengths)
            self.schedules = PreparedPagedSchedules(self.cache_lengths, metadata.query_start_loc, config.layers)
            self.layers = [
                PreparedDecoderLayer(
                    i,
                    lw,
                    config,
                    scratch,
                    metadata,
                    pool,
                    mode=mode,
                    lengths=self.cache_lengths,
                    schedules=self.schedules,
                    session=session,
                    workspace=workspace,
                    name=f"{name}.l{i}",
                )
                for i, lw in enumerate(weights.layers)
            ]
            self.schedules.finalize(session)
            self.schedules.functional(session=session)

        if self.sample:
            self.norm = PreparedIndexedRMSNorm(
                scratch.residual,
                metadata.sample_indices,
                weights.norm,
                scratch.hidden,
                eps=config.rms_norm_eps,
                session=session,
                name=f"{name}.norm",
            ).functional()
            self.head = PreparedVocabularyProjection(
                scratch.hidden,
                weights.head,
                scratch.local_logits,
                scratch.logits,
                runtime=None,
                coordinator=None,
                session=session,
                name=f"{name}.head",
                activation_mode="auto",
                workspace=workspace,
            ).functional(session=session)
        else:
            self.norm = self.head = None

    def __call__(self, metadata):
        lengths = torch.where(metadata.lengths > 0, (metadata.starts + metadata.lengths).int(), 0)
        columns = (metadata.positions.clamp(min=0) // PAGE_TOKENS).clamp(max=metadata.token_page_table.shape[1] - 1)
        page = metadata.token_page_table.gather(1, columns[:, None]).squeeze(1)
        slots = torch.where(
            (metadata.positions >= 0) & (page >= 0),
            page.long() * PAGE_TOKENS + metadata.positions.remainder(PAGE_TOKENS),
            -1,
        )

        residual = self.embedding(token_ids=metadata.token_ids, num_rows=metadata.live_counts[:1])
        if self._use_megakernel:
            cute_decode_megakernel_28l(
                residual,
                metadata.positions,
                slots,
                metadata.page_table,
                lengths,
                self.cos_table,
                self.sin_table,
                self.weights.stacked_mxfp8,
                self.megakernel_scratch,
                self._k_caches,
                self._v_caches,
                live_counts=metadata.live_counts,
            )
        else:
            schedule_storage = self.schedules(lengths, metadata.query_start_loc)
            if self.vision is not None:
                self.vision.inject(metadata, residual)

            mlp_out = None
            last_index = len(self.layers) - 1
            for index, layer in enumerate(self.layers):
                mlp_out = layer(
                    residual,
                    mlp_out,
                    metadata=metadata,
                    slots=slots,
                    lengths=lengths,
                    cos_table=self.cos_table,
                    sin_table=self.sin_table,
                    schedule_storage=schedule_storage,
                    kv_only=not self.sample and index == last_index,
                )
            if self.sample:
                assert mlp_out is not None
                residual.add_(mlp_out)

        if not self.sample:
            return None, None, None, None
        sampled = self.norm(residual, metadata.sample_indices)
        return sampled, self.head(sampled), None, None

    def release_outputs(self):
        self.scratch = self.metadata = self.cache_lengths = None

    def scratch_tensors(self):
        return ()
