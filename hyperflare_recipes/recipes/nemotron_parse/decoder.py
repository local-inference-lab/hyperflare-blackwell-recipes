# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Single-GPU 10-layer NoPE GQA decoder for Nemotron-3.5-Parse.

Three SM120 execution paths sharing one paged KV cache layout:
  1. Low-latency decode (``W=1, B=1..8``) and 1-step MTP verification (``W=2, B=1,2,4``):
     single-launch 10-layer persistent SM120 cooperative decode megakernel
     (``cute_decode_megakernel_10l``) fusing ``embed*32 -> layernorm_embedding -> 10 layers
     (direct BF16/FP8 KV scatter + 4-warp shared-KV causal Split-KV GQA + exact GELU MLP)
     -> final layer_norm -> sample_indices gather``, followed by ``lm_head``.
  2. High-concurrency batched decode / verify (``T = B * W > MEGAKERNEL_SERVE_MAX_TOKENS``,
     up to ``B=64, W=2 -> T=128``):
     ``PreparedEmbedding * 32`` -> ``cute_res_layernorm`` -> 10 layers using ``b12x`` MXFP8 / BF16
     GEMM + ``cute_decoder_kv_write`` + ``PreparedPagedAttention(16Q/8KV, d=64, BF16/FP8 KV)`` +
     exact GELU / ``cute_gelu_exact_mxfp8(4096)`` -> final ``layer_norm`` -> ``lm_head``.
  3. Prefill (``256..4096`` tokens):
     ``PreparedEmbedding * 32`` -> ``vision.inject`` (replaces ``<pad>`` tokens with RADIO vision
     prefix before ``layernorm_embedding``, matching Hugging Face ``NemotronParseDecoder``) ->
     ``cute_res_layernorm`` (``layernorm_embedding``) -> 10 layers -> final ``layer_norm`` -> ``lm_head``.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from b12x.gemm.blockscaled import MXFP8LinearWeight
from b12x.quantization import mxfp8

from hyperflare_recipes.components.embedding import PreparedEmbedding
from hyperflare_recipes.components.linear import QuantizedProjection, UnquantizedProjection
from hyperflare_recipes.components.paged_attention import PreparedPagedAttention
from hyperflare_recipes.components.vocabulary import PreparedVocabularyProjection

from .config import (
    EMBED_SCALE,
    HEAD_DIM,
    HIDDEN,
    INTERMEDIATE,
    LN_EPS,
    PAGE_TOKENS,
    Q_HEADS,
    QKV_DIM,
    VOCABULARY,
)
from .cute_decode_megakernel import MEGAKERNEL_SERVE_MAX_TOKENS, cute_decode_megakernel_10l
from .cute_kernels import (
    cute_decoder_kv_write,
    cute_gelu_exact_mxfp8,
    cute_res_layernorm,
    cute_res_layernorm_mxfp8,
)
from .weights import DecoderLayerWeights


def _linear(source, weight, output, *, session, name, workspace, bias=None, encoded=None):
    if isinstance(weight, torch.Tensor):
        return UnquantizedProjection(source, weight, output, bias=bias, session=session, name=name).functional(
            session=session
        )
    return QuantizedProjection(
        source,
        weight,
        output,
        bias=bias,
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
    mlp_mid: torch.Tensor
    mlp_out: torch.Tensor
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
            qkv=zeros(tokens, QKV_DIM),
            query=zeros(tokens, Q_HEADS, HEAD_DIM),
            attended=zeros(tokens, Q_HEADS, HEAD_DIM),
            attn_out=zeros(tokens, HIDDEN),
            mlp_mid=zeros(tokens, INTERMEDIATE),
            mlp_out=zeros(tokens, HIDDEN),
            hidden=zeros(samples, HIDDEN),
            local_logits=zeros(samples, VOCABULARY),
            logits=zeros(samples, VOCABULARY),
        )

    def rows(self, tokens: int, samples: int) -> DecoderScratch:
        return DecoderScratch(
            residual=self.residual[:tokens],
            normalized=self.normalized[:tokens],
            qkv=self.qkv[:tokens],
            query=self.query[:tokens],
            attended=self.attended[:tokens],
            attn_out=self.attn_out[:tokens],
            mlp_mid=self.mlp_mid[:tokens],
            mlp_out=self.mlp_out[:tokens],
            hidden=self.hidden[:samples],
            local_logits=self.local_logits[:samples],
            logits=self.logits[:samples],
        )


class PreparedDecoderLayer:
    """One prepared 10L Nemotron NoPE GQA + exact erf-GELU MLP layer (prefill / batched decode / verify)."""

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
    ):
        self.index = index
        self.weights = weights
        self.cache_only = bool(cache_only)
        self.tokens = int(scratch.residual.shape[0])
        self._eps = LN_EPS

        s = scratch
        dev = s.residual.device
        self.k_cache, self.v_cache = pool.attention(index, config)

        # Fused LayerNorm->MXFP8 and GELU->MXFP8 fast paths when MXFP8 weights are active & T >= 128
        self._fused_mxfp8 = self.tokens >= 128 and isinstance(weights.qkv_proj, MXFP8LinearWeight)
        enc_1024 = enc_4096 = None
        if self._fused_mxfp8:
            self._e1024_v, self._e1024_sr, self._e1024_sm = mxfp8.dense_rows_storage_shapes(self.tokens, HIDDEN)
            enc_1024 = mxfp8.dense_rows_from_bases(
                torch.zeros(self._e1024_v, dtype=torch.float8_e4m3fn, device=dev),
                torch.zeros(self._e1024_sr, dtype=torch.uint8, device=dev),
                torch.zeros(self._e1024_sm, dtype=torch.uint8, device=dev),
            )
            self._e4096_v, self._e4096_sr, self._e4096_sm = mxfp8.dense_rows_storage_shapes(self.tokens, INTERMEDIATE)
            enc_4096 = mxfp8.dense_rows_from_bases(
                torch.zeros(self._e4096_v, dtype=torch.float8_e4m3fn, device=dev),
                torch.zeros(self._e4096_sr, dtype=torch.uint8, device=dev),
                torch.zeros(self._e4096_sm, dtype=torch.uint8, device=dev),
            )
        else:
            self._e1024_v = self._e1024_sr = self._e1024_sm = None
            self._e4096_v = self._e4096_sr = self._e4096_sm = None

        # QKV bias is fused inside cute_decoder_kv_write (0 extra launches!)
        self.qkv_proj = _linear(
            s.normalized,
            weights.qkv_proj,
            s.qkv,
            bias=None,
            session=session,
            name=f"{name}.qkv",
            workspace=workspace,
            encoded=enc_1024,
        )
        if not self.cache_only:
            lengths_example = torch.zeros_like(metadata.lengths)
            self.attention = PreparedPagedAttention(
                s.query,
                self.k_cache,
                self.v_cache,
                metadata.page_table,
                lengths_example,
                metadata.query_start_loc,
                s.attended,
                tuning_page_count=int(pool.memory_capacity[1].item()),
                mode=mode,
                width=width,
                causal=True,
                session=session,
                workspace=workspace,
                name=f"{name}.attn",
                caller_owned_placeholders=True,
            ).functional(session=session, cache_seqlens=None, page_table=None, cu_seqlens_q=None)
            self.out_proj = _linear(
                s.attended.flatten(1),
                weights.out_proj,
                s.attn_out,
                bias=weights.out_bias,
                session=session,
                name=f"{name}.out",
                workspace=workspace,
            )
            self.fc1_proj = _linear(
                s.normalized,
                weights.fc1,
                s.mlp_mid,
                bias=None if self._fused_mxfp8 else weights.fc1_bias,
                session=session,
                name=f"{name}.fc1",
                workspace=workspace,
                encoded=enc_1024,
            )
            self.fc2_proj = _linear(
                s.mlp_mid,
                weights.fc2,
                s.mlp_out,
                bias=None if self._fused_mxfp8 else weights.fc2_bias,
                session=session,
                name=f"{name}.fc2",
                workspace=workspace,
                encoded=enc_4096,
            )
        else:
            self.attention = self.out_proj = self.fc1_proj = self.fc2_proj = None

    def __call__(
        self,
        residual: torch.Tensor,
        prev_mlp_out: torch.Tensor | None,
        *,
        metadata,
        slots: torch.Tensor,
        lengths: torch.Tensor,
    ) -> torch.Tensor | None:
        w = self.weights
        dev = residual.device
        if self._fused_mxfp8:
            q1 = torch.empty(self._e1024_v, dtype=torch.float8_e4m3fn, device=dev)
            sr1 = torch.empty(self._e1024_sr, dtype=torch.uint8, device=dev)
            sm1 = torch.empty(self._e1024_sm, dtype=torch.uint8, device=dev)
            cute_res_layernorm_mxfp8(
                residual, prev_mlp_out, w.self_attn_ln_w, w.self_attn_ln_b, q1, sr1, sm1, eps=self._eps
            )
            qkv = self.qkv_proj(residual, encoded_bases=(q1, sr1, sm1))
        else:
            norm_buf = torch.empty_like(residual)
            cute_res_layernorm(
                residual, prev_mlp_out, w.self_attn_ln_w, w.self_attn_ln_b, norm_buf, eps=self._eps
            )
            qkv = self.qkv_proj(norm_buf)

        q = torch.empty((self.tokens, Q_HEADS, HEAD_DIM), dtype=torch.bfloat16, device=dev)
        cute_decoder_kv_write(qkv, w.qkv_bias, slots, q, self.k_cache, self.v_cache)
        if self.cache_only:
            return None

        attended = self.attention(
            q,
            page_table=metadata.page_table,
            cu_seqlens_q=metadata.query_start_loc,
            cache_seqlens=lengths,
        )
        attn_out = self.out_proj(attended.flatten(1))

        if self._fused_mxfp8:
            q2 = torch.empty(self._e1024_v, dtype=torch.float8_e4m3fn, device=dev)
            sr2 = torch.empty(self._e1024_sr, dtype=torch.uint8, device=dev)
            sm2 = torch.empty(self._e1024_sm, dtype=torch.uint8, device=dev)
            cute_res_layernorm_mxfp8(
                residual, attn_out, w.final_ln_w, w.final_ln_b, q2, sr2, sm2, eps=self._eps
            )
            mid = self.fc1_proj(residual, encoded_bases=(q2, sr2, sm2))
            qm = torch.empty(self._e4096_v, dtype=torch.float8_e4m3fn, device=dev)
            srm = torch.empty(self._e4096_sr, dtype=torch.uint8, device=dev)
            smm = torch.empty(self._e4096_sm, dtype=torch.uint8, device=dev)
            cute_gelu_exact_mxfp8(mid, w.fc1_bias, qm, srm, smm, real_dim=INTERMEDIATE)
            return self.fc2_proj(mid, encoded_bases=(qm, srm, smm)) + w.fc2_bias

        norm_buf2 = torch.empty_like(residual)
        cute_res_layernorm(residual, attn_out, w.final_ln_w, w.final_ln_b, norm_buf2, eps=self._eps)
        mid = self.fc1_proj(norm_buf2)
        return self.fc2_proj(F.gelu(mid, approximate="none"))


class PreparedDecoder:
    """Single-GPU 10L Nemotron-3.5-Parse decoder supporting prefill, decode, and W=2 verify."""

    def __init__(
        self,
        weights,
        scratch: DecoderScratch,
        metadata,
        pool,
        *,
        mode: str,
        width: int = 1,
        session,
        workspace,
        name: str,
        vision_state=None,
        sample: bool = True,
        megakernel_scratch: torch.Tensor | None = None,
        overlap: bool = False,
        **extra_collectives,
    ):
        del overlap, extra_collectives
        self.weights = weights
        self.scratch = scratch
        self.metadata = metadata
        self.pool = pool
        self.mode = mode
        self.width = int(width)
        self.batch_size = int(metadata.starts.numel())
        self.tokens = int(scratch.residual.shape[0])
        self.vision = vision_state if mode == "prefill" else None
        self.sample = bool(sample)
        self.megakernel_scratch = megakernel_scratch
        self.auxiliary = None

        config = weights.config
        self._use_megakernel = (
            mode in ("decode", "verify")
            and self.sample
            and megakernel_scratch is not None
            and getattr(weights, "stacked_llm", None) is not None
            and 1 <= self.tokens <= MEGAKERNEL_SERVE_MAX_TOKENS
            and self.width in (1, 2)
            and self.tokens == self.batch_size * self.width
        )

        if self._use_megakernel:
            self.embedding = None
            self.layers = ()
            self._cache_only_last = False
            k_list, v_list = [], []
            for li in range(config.num_layers):
                kc, vc = pool.attention(li, config)
                k_list.append(kc)
                v_list.append(vc)
            self._k_caches = tuple(k_list)
            self._v_caches = tuple(v_list)
        else:
            self._k_caches = self._v_caches = ()
            self.embedding = PreparedEmbedding(
                weights.embedding,
                metadata.token_ids,
                scratch.residual,
                num_rows=metadata.live_counts[:1],
                session=session,
                name=f"{name}.embedding",
            ).functional(session=session, dynamic_inputs=True)
            last_idx = len(weights.layers) - 1
            self._cache_only_last = not self.sample
            self.layers = tuple(
                PreparedDecoderLayer(
                    i,
                    lw,
                    config,
                    scratch,
                    metadata,
                    pool,
                    mode=mode,
                    width=self.width,
                    session=session,
                    workspace=workspace,
                    name=f"{name}.l{i}",
                    cache_only=(self._cache_only_last and i == last_idx),
                )
                for i, lw in enumerate(weights.layers)
            )

        if self.sample:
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
            self.head = None

    def commit(self, counts, records, metadata):
        """Pure paged KV cache needs no rollback on rejected drafts (next step overwrites slot)."""
        del counts, records, metadata

    def __call__(self, metadata):
        lengths = torch.where(metadata.lengths > 0, (metadata.starts + metadata.lengths).int(), 0)
        page = metadata.token_page_table.gather(1, (metadata.positions.clamp(min=0) // PAGE_TOKENS)[:, None]).squeeze(1)
        slots = torch.where(metadata.positions >= 0, page.long() * PAGE_TOKENS + metadata.positions % PAGE_TOKENS, -1)

        if self._use_megakernel:
            sampled = torch.empty((self.tokens, HIDDEN), dtype=torch.bfloat16, device=metadata.token_ids.device)
            cute_decode_megakernel_10l(
                metadata.token_ids,
                metadata.sample_indices,
                sampled,
                slots,
                metadata.page_table,
                lengths,
                metadata.query_start_loc,
                metadata.live_counts,
                self.weights.embedding,
                self.weights.stacked_llm,
                self.megakernel_scratch,
                self._k_caches,
                self._v_caches,
                batch_size=self.batch_size,
                width=self.width,
            )
            return sampled, self.head(sampled), None, None

        # Batched decode / verify / prefill path:
        # 1) embed_tokens * sqrt(1024)
        residual = self.embedding(token_ids=metadata.token_ids, num_rows=metadata.live_counts[:1])
        residual = (residual.float() * EMBED_SCALE).to(torch.bfloat16)
        # 2) Inject vision prefix features BEFORE layernorm_embedding (matches HF bit-for-bit!)
        if self.vision is not None:
            self.vision.inject(metadata, residual)
        # 3) layernorm_embedding(eps=1e-5) applies to BOTH vision prefix and text tokens!
        ln_emb_out = torch.empty_like(residual)
        cute_res_layernorm(residual, None, self.weights.ln_emb_w, self.weights.ln_emb_b, ln_emb_out, eps=LN_EPS)
        residual = ln_emb_out

        # 4) 10 NoPE GQA decoder layers
        mlp_out = None
        for layer in self.layers:
            mlp_out = layer(residual, mlp_out, metadata=metadata, slots=slots, lengths=lengths)

        if not self.sample:
            return None, None, None, None

        if not self._cache_only_last and mlp_out is not None:
            residual = residual + mlp_out

        # 5) Gather sample_indices & apply final layer_norm(eps=1e-5) -> lm_head
        gathered = residual.index_select(0, metadata.sample_indices.reshape(-1).long()).contiguous()
        sampled = torch.empty_like(gathered)
        cute_res_layernorm(gathered, None, self.weights.norm, self.weights.norm_bias, sampled, eps=LN_EPS)
        return sampled, self.head(sampled), None, None

    def release_outputs(self):
        self.scratch = self.metadata = None

    def scratch_tensors(self):
        return ()
