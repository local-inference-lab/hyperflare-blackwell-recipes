# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Single-GPU 18-layer PaddleOCR-VL Ernie4_5 GQA decoder (Megakernel, b12x Batched, and Prefill).

Three SM120 execution regimes sharing one paged KV layout:
  1. Low-batch BF16 decode (`B <= 4`, `width == 1`, no tap capture): single-launch 18-layer
     persistent cooperative decode megakernel (`cute_decode_megakernel_18l`).
  2. Batched decode and speculative verify: `cute_paddle_llm_qkv_mrope_kv_write` +
     `PreparedPagedAttention` + `b12x` BF16/MXFP8 projections + `PreparedMLP`.
  3. Prefill (`128..8192` tokens): 3D contiguous MRoPE `[16, 24, 24]` + `PreparedPagedAttention`
     (with optional SM120 TMA FP8 query path when FP8 KV is enabled) +
     `cute_paddle_residual_rmsnorm_1024_mxfp8` + optional `tap_layers` hidden-state capture.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from b12x.gemm.blockscaled import MXFP8LinearWeight
from b12x.quantization import mxfp8

from hyperflare_recipes.components.dflash2 import PreparedContextCapture
from hyperflare_recipes.components.embedding import PreparedEmbedding
from hyperflare_recipes.components.linear import QuantizedProjection, UnquantizedProjection
from hyperflare_recipes.components.mlp import MLPScratch, PreparedMLP
from hyperflare_recipes.components.paged_attention import PreparedPagedAttention
from hyperflare_recipes.components.paged_batch import rotary_positions
from hyperflare_recipes.components.rms_norm import PreparedIndexedRMSNorm, PreparedRMSNorm
from hyperflare_recipes.components.vocabulary import PreparedVocabularyProjection
from ignition.preparation.persistent import persistent_copy

from .config import (
    HEAD_DIM,
    HIDDEN,
    INTER,
    PAGE_TOKENS,
    Q_HEADS,
    QKV_OUT,
    VOCABULARY,
)
from .cute_decode_megakernel import (
    DEFAULT_DOWN_SPLIT_K,
    MEGAKERNEL_SERVE_MAX_BATCH,
    cute_decode_megakernel_18l,
)
from .cute_kernels import (
    cute_paddle_llm_qkv_mrope_kv_write,
    cute_paddle_residual_rmsnorm_1024_mxfp8,
)
from .weights import DecoderLayerWeights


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


def _attention_query_dtype(source: torch.Tensor, metadata, mode: str, kv_dtype: str) -> torch.dtype:
    if (
        mode == "prefill"
        and kv_dtype == "float8_e4m3fn"
        and source.shape[0] >= 128
        and metadata.page_table.shape[0] >= 1
        and torch.cuda.get_device_capability(source.device) in ((12, 0), (12, 1))
    ):
        return torch.float8_e4m3fn
    return torch.bfloat16


@dataclass(frozen=True)
class DecoderScratch:
    residual: torch.Tensor
    normalized: torch.Tensor
    qkv: torch.Tensor
    query_bf16: torch.Tensor
    query_fp8: torch.Tensor
    attended: torch.Tensor
    attn_out: torch.Tensor
    mlp: MLPScratch
    hidden: torch.Tensor
    local_logits: torch.Tensor
    logits: torch.Tensor

    @classmethod
    def allocate(cls, tokens: int, samples: int, device: torch.device) -> DecoderScratch:
        def zeros(*shape, dtype=torch.bfloat16):
            return torch.zeros(shape, dtype=dtype, device=device)

        return cls(
            residual=zeros(tokens, HIDDEN),
            normalized=zeros(tokens, HIDDEN),
            qkv=zeros(tokens, QKV_OUT),
            query_bf16=zeros(tokens, Q_HEADS, HEAD_DIM, dtype=torch.bfloat16),
            query_fp8=zeros(tokens, Q_HEADS, HEAD_DIM, dtype=torch.float8_e4m3fn),
            attended=zeros(tokens, Q_HEADS, HEAD_DIM),
            attn_out=zeros(tokens, HIDDEN),
            mlp=MLPScratch.allocate(tokens, HIDDEN, INTER, device),
            hidden=zeros(samples, HIDDEN),
            local_logits=zeros(samples, VOCABULARY),
            logits=zeros(samples, VOCABULARY),
        )

    def rows(self, tokens: int, samples: int) -> DecoderScratch:
        return DecoderScratch(
            residual=self.residual[:tokens],
            normalized=self.normalized[:tokens],
            qkv=self.qkv[:tokens],
            query_bf16=self.query_bf16[:tokens],
            query_fp8=self.query_fp8[:tokens],
            attended=self.attended[:tokens],
            attn_out=self.attn_out[:tokens],
            mlp=self.mlp.rows(tokens),
            hidden=self.hidden[:samples],
            local_logits=self.local_logits[:samples],
            logits=self.logits[:samples],
        )


def build_inv_freq(rope_theta: float, device: torch.device) -> torch.Tensor:
    """Persistent 64-element FP32 inverse frequencies for full D=128 3D MRoPE."""
    inv = 1.0 / (rope_theta ** (torch.arange(0, HEAD_DIM, 2, dtype=torch.float32, device=device) / HEAD_DIM))
    return persistent_copy(inv.contiguous())


class PreparedDecoderLayer:
    """One prepared Ernie4_5 GQA (16Q/2KV, D=128) + SwiGLU (I=3072) layer."""

    def __init__(
        self,
        index: int,
        weights: DecoderLayerWeights,
        config,
        scratch: DecoderScratch,
        metadata,
        pool,
        *,
        mode: str,
        width: int = 1,
        session,
        workspace,
        name: str,
        cache_only: bool = False,
        record_tap: bool = False,
    ):
        self.index = index
        self.mode = mode
        self.weights = weights
        self.cache_only = bool(cache_only)
        self.record_tap = bool(record_tap)
        self.key_cache, self.value_cache = pool.attention(index, config)
        self.tokens = int(scratch.residual.shape[0])
        self._eps = config.rms_norm_eps

        s = scratch
        dev = s.residual.device
        self._fused_mxfp8 = isinstance(weights.qkv, MXFP8LinearWeight)
        enc_1024 = None
        if self._fused_mxfp8:
            self._e1024_v, self._e1024_sr, self._e1024_sm = mxfp8.dense_rows_storage_shapes(self.tokens, HIDDEN)
            enc_1024 = mxfp8.dense_rows_from_bases(
                torch.zeros(self._e1024_v, dtype=torch.float8_e4m3fn, device=dev),
                torch.zeros(self._e1024_sr, dtype=torch.uint8, device=dev),
                torch.zeros(self._e1024_sm, dtype=torch.uint8, device=dev),
            )
            self.input_norm = self.post_norm = None
        else:
            self._e1024_v = self._e1024_sr = self._e1024_sm = None
            self.input_norm = PreparedRMSNorm(
                s.residual,
                weights.input_norm,
                s.normalized,
                residual=s.mlp.output if index > 0 else None,
                eps=self._eps,
                zero_centered=False,
                session=session,
                name=f"{name}.input_norm",
            ).functional()
            self.post_norm = (
                None
                if self.cache_only
                else PreparedRMSNorm(
                    s.residual,
                    weights.post_attention_norm,
                    s.normalized,
                    residual=s.attn_out,
                    eps=self._eps,
                    zero_centered=False,
                    session=session,
                    name=f"{name}.post_norm",
                ).functional()
            )

        self.qkv_proj = _linear(
            s.normalized,
            weights.qkv,
            s.qkv,
            session=session,
            name=f"{name}.qkv_proj",
            workspace=workspace,
            encoded=enc_1024,
        )

        self.query_dtype = _attention_query_dtype(s.residual, metadata, mode, config.kv_dtype)
        q_example = s.query_fp8 if self.query_dtype == torch.float8_e4m3fn else s.query_bf16
        self.q_shape = tuple(q_example.shape)

        if self.cache_only:
            self.attention = None
            self.o_proj = None
            self.mlp = None
            return

        lengths_example = torch.zeros_like(metadata.lengths)
        attn_width = metadata.max_query_tokens if mode == "verify" else width
        attn_prep = PreparedPagedAttention(
            q_example,
            self.key_cache,
            self.value_cache,
            metadata.page_table,
            lengths_example,
            metadata.query_start_loc,
            s.attended,
            tuning_page_count=int(pool.memory_capacity[1].item()),
            mode=mode,
            width=attn_width,
            session=session,
            workspace=workspace,
            name=f"{name}.attention",
            caller_owned_placeholders=True,
        )
        if self.query_dtype == torch.float8_e4m3fn and attn_prep.tma is None:
            raise ValueError("FP8 PaddleOCR-VL prefill queries require the prepared SM120 TMA attention path")
        self.attention = attn_prep.functional(session=session, cache_seqlens=None, page_table=None, cu_seqlens_q=None)

        self.o_proj = _linear(
            s.attended.flatten(1),
            weights.output,
            s.attn_out,
            session=session,
            name=f"{name}.o_proj",
            workspace=workspace,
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
            encoded=enc_1024,
        ).functional(session=session)

    def __call__(
        self,
        residual: torch.Tensor,
        prev_mlp: torch.Tensor | None,
        *,
        metadata,
        rope_pos: torch.Tensor,
        inv_freq: torch.Tensor,
        slots: torch.Tensor,
        lengths: torch.Tensor,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        dev = residual.device
        w = self.weights
        if self._fused_mxfp8:
            q_a = torch.empty(self._e1024_v, dtype=torch.float8_e4m3fn, device=dev)
            sr_a = torch.empty(self._e1024_sr, dtype=torch.uint8, device=dev)
            sm_a = torch.empty(self._e1024_sm, dtype=torch.uint8, device=dev)
            cute_paddle_residual_rmsnorm_1024_mxfp8(
                residual, None if self.index == 0 else prev_mlp, w.input_norm, q_a, sr_a, sm_a, eps=self._eps
            )
            qkv = self.qkv_proj(residual, encoded_bases=(q_a, sr_a, sm_a))
        else:
            normalized = self.input_norm(residual) if self.index == 0 else self.input_norm(residual, prev_mlp)
            qkv = self.qkv_proj(normalized)

        query = torch.empty(self.q_shape, dtype=self.query_dtype, device=dev)
        cute_paddle_llm_qkv_mrope_kv_write(
            qkv,
            rope_pos,
            inv_freq,
            slots,
            query,
            self.key_cache,
            self.value_cache,
        )
        if self.cache_only:
            return None, None

        attended = self.attention(
            query,
            page_table=metadata.page_table,
            cu_seqlens_q=metadata.query_start_loc,
            cache_seqlens=lengths,
        )
        attn_out = self.o_proj(attended.flatten(1))

        if self._fused_mxfp8:
            q_a2 = torch.empty(self._e1024_v, dtype=torch.float8_e4m3fn, device=dev)
            sr_a2 = torch.empty(self._e1024_sr, dtype=torch.uint8, device=dev)
            sm_a2 = torch.empty(self._e1024_sm, dtype=torch.uint8, device=dev)
            cute_paddle_residual_rmsnorm_1024_mxfp8(
                residual, attn_out, w.post_attention_norm, q_a2, sr_a2, sm_a2, eps=self._eps
            )
            mlp_out = self.mlp(residual, encoded_bases=(q_a2, sr_a2, sm_a2))
        else:
            normalized = self.post_norm(residual, attn_out)
            mlp_out = self.mlp(normalized)

        tapped = (residual + mlp_out) if self.record_tap else None
        return mlp_out, tapped


class PreparedDecoder:
    def __init__(
        self,
        weights,
        scratch: DecoderScratch,
        metadata,
        pool,
        *,
        inv_freq: torch.Tensor,
        mode: str,
        width: int = 1,
        session,
        workspace,
        name: str,
        vision_state=None,
        sample: bool = True,
        megakernel_scratch: torch.Tensor | None = None,
        megakernel_barrier: torch.Tensor | None = None,
        tap_layers: tuple[int, ...] = (),
        down_split_k: int = DEFAULT_DOWN_SPLIT_K,
        vocabulary_parallel: bool = False,
    ):
        self.weights = weights
        self.scratch = scratch
        self.local_logits = scratch.local_logits
        self.metadata = metadata
        self.pool = pool
        self.inv_freq = inv_freq
        self.mode = mode
        self.sample = bool(sample)
        self.vision = vision_state if mode == "prefill" else None
        self.megakernel_scratch = megakernel_scratch
        self.megakernel_barrier = megakernel_barrier
        self.down_split_k = int(down_split_k)

        config = weights.config
        has_draft = getattr(weights, "draft", None) is not None and config.draft is not None
        self.tap_layers = tuple(tap_layers) if tap_layers else (config.draft.target_layers if has_draft else ())
        self.context_capture = (
            PreparedContextCapture(
                metadata,
                config.hidden * len(self.tap_layers),
                config.draft.attention.window,
                compact_prefill=(mode == "prefill" and metadata.starts.numel() == 1),
            ).functional()
            if (has_draft and self.tap_layers)
            else None
        )
        self.auxiliary = (
            None
            if self.context_capture is None
            else torch.empty(self.context_capture.shape, dtype=torch.bfloat16, device=scratch.residual.device)
        )

        tokens = int(scratch.residual.shape[0])
        num_seqs = int(metadata.starts.numel())
        self._use_megakernel = (
            mode == "decode"
            and width == 1
            and not self.tap_layers
            and megakernel_scratch is not None
            and megakernel_barrier is not None
            and getattr(weights, "stacked_llm", None) is not None
            and 1 <= tokens <= MEGAKERNEL_SERVE_MAX_BATCH
            and 1 <= num_seqs <= MEGAKERNEL_SERVE_MAX_BATCH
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
            self.layers = ()
            self._cache_only_last = False
            k_list, v_list = [], []
            for layer_i in range(config.layers):
                kc, vc = pool.attention(layer_i, config)
                k_list.append(kc)
                v_list.append(vc)
            self._k_caches = tuple(k_list)
            self._v_caches = tuple(v_list)
        else:
            self._k_caches = self._v_caches = ()
            last_idx = len(weights.layers) - 1
            tap_set = set(self.tap_layers)
            # Skip layer 17's attention and MLP only when neither sampling nor tapping layer 17.
            self._cache_only_last = (not self.sample) and (last_idx not in tap_set)
            self.layers = tuple(
                PreparedDecoderLayer(
                    i,
                    lw,
                    config,
                    scratch,
                    metadata,
                    pool,
                    mode=mode,
                    width=width,
                    session=session,
                    workspace=workspace,
                    name=f"{name}.l{i}",
                    cache_only=(self._cache_only_last and i == last_idx),
                    record_tap=(i in tap_set),
                )
                for i, lw in enumerate(weights.layers)
            )

        if self.sample:
            self.norm = PreparedIndexedRMSNorm(
                scratch.residual,
                metadata.sample_indices,
                weights.norm,
                scratch.hidden,
                eps=config.rms_norm_eps,
                zero_centered=False,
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
                gather=not vocabulary_parallel,
            ).functional(session=session)
        else:
            self.norm = self.head = None

    def __call__(self, metadata):
        lengths = torch.where(metadata.lengths > 0, (metadata.starts + metadata.lengths).int(), 0)
        page = metadata.token_page_table.gather(1, (metadata.positions.clamp(min=0) // PAGE_TOKENS)[:, None]).squeeze(1)
        slots = torch.where(metadata.positions >= 0, page.long() * PAGE_TOKENS + metadata.positions % PAGE_TOKENS, -1)
        rope_pos = rotary_positions(metadata)

        residual = self.embedding(token_ids=metadata.token_ids, num_rows=metadata.live_counts[:1])
        capture = self.context_capture.begin(metadata) if self.context_capture is not None else None
        tapped: list[torch.Tensor] = []
        if self._use_megakernel:
            cute_decode_megakernel_18l(
                residual,
                rope_pos,
                slots,
                metadata.page_table,
                lengths,
                metadata.query_start_loc,
                metadata.live_counts,
                self.inv_freq,
                self.weights.stacked_llm,
                self.megakernel_scratch,
                self.megakernel_barrier,
                self._k_caches,
                self._v_caches,
                down_split_k=self.down_split_k,
            )
        else:
            if self.vision is not None:
                if metadata.starts.numel() > 1:
                    self.vision.inject_packed(metadata, residual)
                else:
                    self.vision.inject(metadata, residual)
            mlp_out = None
            for layer in self.layers:
                mlp_out, layer_tap = layer(
                    residual,
                    mlp_out,
                    metadata=metadata,
                    rope_pos=rope_pos,
                    inv_freq=self.inv_freq,
                    slots=slots,
                    lengths=lengths,
                )
                if layer_tap is not None:
                    if capture is not None:
                        col = self.tap_layers.index(layer.index) * HIDDEN
                        self.context_capture(capture, layer_tap, col)
                    else:
                        tapped.append(layer_tap)
            if not self._cache_only_last and mlp_out is not None:
                residual.add_(mlp_out)

        aux = capture[0] if capture is not None else (torch.cat(tapped, dim=-1) if tapped else None)
        if not self.sample:
            return None, None, aux, None
        sampled = self.norm(residual, metadata.sample_indices)
        return sampled, self.head(sampled), aux, None

    def commit(self, counts, records, metadata=None):
        """Pure dense-GQA decoder has no recurrent state to commit or roll back."""
        del records, metadata
        return counts

    def release_outputs(self):
        self.scratch = self.metadata = self.local_logits = self.auxiliary = None

    def scratch_tensors(self):
        return ()
