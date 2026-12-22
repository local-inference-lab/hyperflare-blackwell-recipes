# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Single-GPU 24-layer hybrid OvisOCR3 (Qwen3.5-0.8B) decoder (18 GDN + 6 Full GQA).

Three optimized SM120 execution regimes with state compatibility across capacities:
  1. Single-request decode (`B = 1`, `MEGAKERNEL_SERVE_MAX_BATCH = 1`): Single-launch
     Persistent 24L SM120 Cooperative Decode Megakernel (`cute_decode_megakernel_24l`,
     supporting `B = 1..8` in direct tests, both MXFP8 and BF16 weights, and both BF16
     and FP8 KV caches).
  2. Batched decode (`B = 2..64`): Single-launch `cute_gdn_decode_fused` per GDN layer
     + zero-SMEM `cute_qk_norm_mrope_kv_write` + `PreparedPagedAttention` +
     `cute_attn_output_gate` + b12x MXFP8 TC-GEMV / TMA-GEMM.
  3. Prefill (`128..4096` tokens): Fused `cute_residual_rmsnorm_mxfp8_1024` (with optional
     zero-overhead BF16 side-output for lossless `in_proj_ba`) + `b12x.sequence.short_conv` +
     `b12x.sequence.gdn_prefill` (16K/16V `head_ratio=1`) + `PreparedGatedRMSNorm` (fused MXFP8) +
     3-axis interleaved partial mRoPE + SM120 paged attention (with FP8 Q TMA gated fast path
     when FP8 KV is enabled) + `PreparedMLP` (fused SwiGLU+MXFP8 down).
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from b12x.gemm.blockscaled import MXFP8LinearWeight
from b12x.quantization import mxfp8
from b12x.sequence import gdn_prefill, short_conv
from b12x.sequence.gdn_prefill import gdn_prefill_out
from b12x.sequence.short_conv import short_conv_out

from hyperflare_recipes.components.embedding import PreparedEmbedding
from hyperflare_recipes.components.gated_delta import GDNScratch
from hyperflare_recipes.components.gated_norm import PreparedGatedRMSNorm
from hyperflare_recipes.components.linear import QuantizedProjection, UnquantizedProjection
from hyperflare_recipes.components.mlp import MLPScratch, PreparedMLP
from hyperflare_recipes.components.paged_attention import PreparedPagedAttention
from hyperflare_recipes.components.paged_batch import rotary_positions
from hyperflare_recipes.components.recurrent import DeltaMetadata, prepare_sequence_binding
from hyperflare_recipes.components.rms_norm import PreparedIndexedRMSNorm, PreparedRMSNorm
from hyperflare_recipes.components.vocabulary import PreparedVocabularyProjection
from ignition.preparation.persistent import persistent_copy
from ignition.preparation.tuning import register_finalizer

from .config import (
    FULL_ATTENTION_LAYERS,
    GDN_CONV_DIM,
    GDN_HEAD_DIM,
    GDN_K_HEADS,
    GDN_V_DIM,
    GDN_V_HEADS,
    HEAD_DIM,
    HIDDEN,
    INTERMEDIATE,
    LAYER_TYPES,
    PAGE_TOKENS,
    Q_DIM,
    Q_HEADS,
    QGKV_DIM,
    ROTARY_DIM,
    VOCABULARY,
)
from .cute_decode_megakernel import MEGAKERNEL_SERVE_MAX_BATCH, cute_decode_megakernel_24l
from .cute_kernels import (
    cute_attn_output_gate,
    cute_attn_output_gate_mxfp8,
    cute_gdn_decode_fused,
    cute_qk_norm_mrope_kv_write,
    cute_residual_rmsnorm_mxfp8_1024,
)
from .weights import FullAttnLayerWeights, GDNLayerWeights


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
        and metadata.page_table.shape[0] == 1
        and torch.cuda.get_device_capability(source.device) in ((12, 0), (12, 1))
    ):
        return torch.float8_e4m3fn
    return torch.bfloat16


@dataclass(frozen=True)
class DecoderScratch:
    residual: torch.Tensor
    normalized: torch.Tensor
    gdn: GDNScratch
    qgkv: torch.Tensor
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
            gdn=GDNScratch.allocate(
                tokens,
                device,
                hidden_size=HIDDEN,
                key_heads=GDN_K_HEADS,
                value_heads=GDN_V_HEADS,
                pack_ba=False,
            ),
            qgkv=zeros(tokens, QGKV_DIM),
            query_bf16=zeros(tokens, Q_HEADS, HEAD_DIM, dtype=torch.bfloat16),
            query_fp8=zeros(tokens, Q_HEADS, HEAD_DIM, dtype=torch.float8_e4m3fn),
            attended=zeros(tokens, Q_HEADS, HEAD_DIM),
            attn_out=zeros(tokens, HIDDEN),
            mlp=MLPScratch.allocate(tokens, HIDDEN, INTERMEDIATE, device),
            hidden=zeros(samples, HIDDEN),
            local_logits=zeros(samples, VOCABULARY),
            logits=zeros(samples, VOCABULARY),
        )

    def rows(self, tokens: int, samples: int) -> DecoderScratch:
        return DecoderScratch(
            residual=self.residual[:tokens],
            normalized=self.normalized[:tokens],
            gdn=self.gdn.rows(tokens),
            qgkv=self.qgkv[:tokens],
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
    """Persistent 32-element FP32 inverse frequencies for partial 64/256 RoPE."""
    inv = 1.0 / (rope_theta ** (torch.arange(0, ROTARY_DIM, 2, dtype=torch.float32, device=device) / ROTARY_DIM))
    return persistent_copy(inv.contiguous())


def build_gdn_state_offsets(pool) -> torch.Tensor:
    """Persistent 36-element int64 byte offsets ([0..17]=conv, [18..35]=rec) inside `pool.backing`."""
    conv_offs = []
    rec_offs = []
    for i, kind in enumerate(LAYER_TYPES):
        if kind == "linear_attention":
            conv_offs.append(int(pool.layout.region(f"layer{i}.convolution").offset))
            rec_offs.append(int(pool.layout.region(f"layer{i}.recurrent").offset))
    return persistent_copy(torch.tensor(conv_offs + rec_offs, dtype=torch.int64, device=pool.backing.device))


class PreparedGDNLayer:
    """One prepared GatedDeltaNet (16K/16V, D=128) + SwiGLU MLP layer for prefill or batched decode."""

    def __init__(
        self,
        index: int,
        weights: GDNLayerWeights,
        config,
        scratch: DecoderScratch,
        delta: DeltaMetadata,
        pool,
        *,
        mode: str,
        session,
        workspace,
        name: str,
    ):
        self.index = index
        self.mode = mode
        self.weights = weights
        self.state = pool.recurrent(index)
        self.tokens = int(scratch.residual.shape[0])
        self._eps = config.rms_norm_eps
        self._binding_workspace = workspace

        s = scratch
        dev = s.residual.device
        self._fused_mxfp8 = self.tokens >= 128 and isinstance(weights.in_proj_qkvz, MXFP8LinearWeight)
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
            if index == 0:
                self.input_norm = PreparedRMSNorm(
                    s.residual,
                    weights.input_norm,
                    s.normalized,
                    eps=self._eps,
                    zero_centered=True,
                    session=session,
                    name=f"{name}.input_norm",
                ).functional()
            else:
                self.input_norm = PreparedRMSNorm(
                    s.residual,
                    weights.input_norm,
                    s.normalized,
                    residual=s.mlp.output,
                    eps=self._eps,
                    zero_centered=True,
                    session=session,
                    name=f"{name}.input_norm",
                ).functional()
            self.post_norm = PreparedRMSNorm(
                s.residual,
                weights.post_attention_norm,
                s.normalized,
                residual=s.gdn.output,
                eps=self._eps,
                zero_centered=True,
                session=session,
                name=f"{name}.post_norm",
            ).functional()

        self.in_proj_qkvz = _linear(
            s.normalized,
            weights.in_proj_qkvz,
            s.gdn.projected_qkvz,
            session=session,
            name=f"{name}.in_proj_qkvz",
            workspace=workspace,
            encoded=enc_1024,
        )
        # Always lossless BF16 for the 32-row decay/beta gates!
        self.in_proj_ba = _linear(
            s.normalized,
            weights.in_proj_ba,
            s.gdn.projected_ba,
            session=session,
            name=f"{name}.in_proj_ba",
            workspace=workspace,
        )

        # Output encoding from PreparedGatedRMSNorm directly into MXFP8 out_proj on prefill.
        self._out_enc_layout = ()
        out_enc = None
        if mode == "prefill" and isinstance(weights.out_proj, MXFP8LinearWeight):
            out_enc = s.gdn.mxfp8_output
            self._out_enc_layout = (
                (tuple(out_enc.values.shape), out_enc.values.dtype),
                (tuple(out_enc.scale_rows.shape), torch.uint8),
                (tuple(mxfp8.dense_scale_storage(out_enc.scale_mma).shape), torch.uint8),
            )
        self.out_proj = _linear(
            s.gdn.gated,
            weights.out_proj,
            s.gdn.output,
            session=session,
            name=f"{name}.out_proj",
            workspace=workspace,
            encoded=out_enc,
        )

        self.conv_plan = self.conv_binding = None
        self.recurrent_plan = self.recurrent_binding = None
        self.output_norm = None
        self.convolution_scratch = ()
        self.recurrence_scratch = None

        if mode == "prefill":
            sequences = int(delta.query_start_loc.numel()) - 1
            conv_args = {
                "x": s.gdn.projected_qkv,
                "conv_weight": weights.conv1d_weight,
                "query_start_loc": delta.query_start_loc,
                "state_slot_ids": delta.convolution_slots,
                "state_is_fresh": delta.fresh,
                "num_accepted_tokens": delta.accepted_tokens,
                "num_seqs": delta.num_seqs,
                "num_tokens": delta.num_tokens,
                "conv_state": self.state.convolution,
                "out": s.gdn.convolved_qkv,
            }
            conv_caps = short_conv.Caps(
                device=dev,
                mode="prefill",
                channels=GDN_CONV_DIM,
                kernel_size=4,
                max_tokens=self.tokens,
                max_seqs=sequences,
                max_state_slots=int(self.state.convolution.shape[0]),
                max_speculative_tokens=0,
            )
            self.conv_plan = short_conv.plan(conv_caps, invocation=short_conv.invocation_from_tensors(**conv_args))
            self.conv_binding = prepare_sequence_binding(
                self.conv_plan,
                conv_args,
                session=session,
                name=f"{name}.short_conv",
                public_bind=short_conv.bind,
                bind_plan=True,
                workspace=workspace,
                mode="prefill",
                set_binding=lambda b: setattr(self, "conv_binding", b),
            )

            rec_caps = gdn_prefill.Caps(
                device=dev,
                max_tokens=self.tokens,
                max_seqs=sequences,
                max_state_slots=int(self.state.recurrent.shape[0]),
                key_heads=GDN_K_HEADS,
                value_heads=GDN_V_HEADS,
                checkpoint_export=False,
                null_state_index=0,
                recurrence_policy="sequential_k1",
            )
            q, k, v = s.gdn.convolved_qkv.split((GDN_K_HEADS * 128, GDN_K_HEADS * 128, GDN_V_DIM), dim=-1)
            rec_args = {
                "q": q.view(self.tokens, GDN_K_HEADS, GDN_HEAD_DIM),
                "k": k.view(self.tokens, GDN_K_HEADS, GDN_HEAD_DIM),
                "v": v.view(self.tokens, GDN_V_HEADS, GDN_HEAD_DIM),
                "a": s.gdn.a,
                "b": s.gdn.b,
                "A_log": weights.a_log,
                "dt_bias": weights.dt_bias,
                "recurrent_state": self.state.recurrent,
                "cu_seqlens": delta.query_start_loc,
                "initial_state_indices": delta.initial_state_indices,
                "final_state_indices": delta.final_state_indices,
                "checkpoint_state_indices": delta.checkpoint_state_indices,
                "checkpoint_offsets": delta.checkpoint_offsets,
                "num_seqs": delta.num_seqs,
                "num_tokens": delta.num_tokens,
                "output": s.gdn.recurrence.view(self.tokens, GDN_V_HEADS, GDN_HEAD_DIM),
            }
            self.recurrent_plan = gdn_prefill.plan(rec_caps, invocation=gdn_prefill.invocation_from_tensors(**rec_args))
            self.recurrent_binding = prepare_sequence_binding(
                self.recurrent_plan,
                rec_args,
                session=session,
                name=f"{name}.gdn_prefill",
                public_bind=gdn_prefill.bind,
                workspace=workspace,
                mode="prefill",
                set_binding=lambda b: setattr(self, "recurrent_binding", b),
            )
            self.output_norm = PreparedGatedRMSNorm(
                s.gdn.recurrence.view(self.tokens, GDN_V_HEADS, GDN_HEAD_DIM),
                s.gdn.z.view(self.tokens, GDN_V_HEADS, GDN_HEAD_DIM),
                weights.gdn_norm,
                None if out_enc is not None else s.gdn.gated.view(self.tokens, GDN_V_HEADS, GDN_HEAD_DIM),
                delta.num_tokens,
                eps=self._eps,
                round_normalized=True,
                activation="silu",
                encoded=out_enc,
            ).functional(session=session, dynamic_live=True)
            register_finalizer(session, self._finalize_functional, workspace=workspace)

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

    def _finalize_functional(self):
        if self.conv_binding is not None:
            self.convolution_scratch = tuple(
                (tuple(t.shape), tuple(t.stride()), t.dtype)
                for t in (self.conv_binding.gathered_state, self.conv_binding.request_ids)
            )
            self.conv_binding = None
        if self.recurrent_binding is not None:
            scr = self.recurrent_binding.scratch
            self.recurrence_scratch = (tuple(scr.shape), tuple(scr.stride()), scr.dtype)
            self.recurrent_binding = None
        self._binding_workspace = None

    def __call__(self, residual: torch.Tensor, prev_mlp: torch.Tensor | None, *, delta: DeltaMetadata) -> torch.Tensor:
        dev = residual.device
        w = self.weights
        if self._fused_mxfp8:
            q_a = torch.empty(self._e1024_v, dtype=torch.float8_e4m3fn, device=dev)
            sr_a = torch.empty(self._e1024_sr, dtype=torch.uint8, device=dev)
            sm_a = torch.empty(self._e1024_sm, dtype=torch.uint8, device=dev)
            norm_bf16 = torch.empty((self.tokens, HIDDEN), dtype=torch.bfloat16, device=dev)
            cute_residual_rmsnorm_mxfp8_1024(
                residual, None if self.index == 0 else prev_mlp, w.input_norm,
                q_a, sr_a, sm_a, bf16_out=norm_bf16, eps=self._eps,
            )
            qkvz = self.in_proj_qkvz(residual, encoded_bases=(q_a, sr_a, sm_a))
            ba = self.in_proj_ba(norm_bf16)
        else:
            normalized = self.input_norm(residual) if self.index == 0 else self.input_norm(residual, prev_mlp)
            qkvz = self.in_proj_qkvz(normalized)
            ba = self.in_proj_ba(normalized)

        if self.mode == "decode":
            gated = torch.empty((self.tokens, GDN_V_DIM), dtype=torch.bfloat16, device=dev)
            cute_gdn_decode_fused(
                qkvz,
                ba,
                w.conv1d_weight,
                w.a_log,
                w.dt_bias,
                w.gdn_norm,
                self.state.convolution,
                self.state.recurrent,
                delta.query_start_loc,
                delta.final_state_indices,
                delta.fresh.to(torch.uint8),
                delta.num_seqs,
                delta.num_tokens,
                gated,
            )
            gdn_out = self.out_proj(gated)
        else:
            projected, z = qkvz.split((GDN_CONV_DIM, GDN_V_DIM), dim=-1)
            b, a = ba.chunk(2, dim=-1)
            convolved = torch.empty((self.tokens, GDN_CONV_DIM), dtype=torch.bfloat16, device=dev)
            gathered, request_ids = (
                torch.empty_strided(shape, stride, dtype=dtype, device=dev)
                for shape, stride, dtype in self.convolution_scratch
            )
            short_conv_out(
                projected,
                w.conv1d_weight,
                delta.query_start_loc,
                delta.convolution_slots,
                delta.fresh,
                delta.accepted_tokens,
                delta.fresh,
                delta.num_seqs,
                delta.num_tokens,
                self.state.convolution,
                convolved,
                gathered,
                request_ids,
                None,
                self.conv_plan.handle,
            )
            recurrence = torch.empty((self.tokens, GDN_V_HEADS, GDN_HEAD_DIM), dtype=torch.bfloat16, device=dev)
            q, k, v = convolved.split((GDN_K_HEADS * 128, GDN_K_HEADS * 128, GDN_V_DIM), dim=-1)
            r_shape, r_stride, r_dtype = self.recurrence_scratch
            rec_ws = torch.empty_strided(r_shape, r_stride, dtype=r_dtype, device=dev)
            gdn_prefill_out(
                rec_ws,
                q.view(self.tokens, GDN_K_HEADS, GDN_HEAD_DIM),
                k.view(self.tokens, GDN_K_HEADS, GDN_HEAD_DIM),
                v.view(self.tokens, GDN_V_HEADS, GDN_HEAD_DIM),
                a,
                b,
                w.a_log,
                w.dt_bias,
                self.state.recurrent,
                delta.query_start_loc,
                delta.initial_state_indices,
                delta.final_state_indices,
                delta.checkpoint_state_indices,
                delta.checkpoint_offsets,
                delta.num_seqs,
                delta.num_tokens,
                recurrence,
                self.recurrent_plan.handle,
                GDN_HEAD_DIM ** -0.5,
                1e-6,
                None,
                None,
            )
            if self._out_enc_layout:
                mma_unpadded = self.tokens % 128 == 0
                enc_bases = tuple(
                    torch.empty(shape, dtype=dtype, device=dev)
                    if idx < 2 or mma_unpadded
                    else torch.full(shape, 127, dtype=dtype, device=dev)
                    for idx, (shape, dtype) in enumerate(self._out_enc_layout)
                )
                self.output_norm(recurrence, z.view_as(recurrence), encoded_bases=enc_bases, live=delta.num_tokens)
                gdn_out = self.out_proj(recurrence.view(self.tokens, GDN_V_DIM), encoded_bases=enc_bases)
            else:
                gated = self.output_norm(recurrence, z.view_as(recurrence), live=delta.num_tokens)
                gdn_out = self.out_proj(gated.view(self.tokens, GDN_V_DIM))

        if self._fused_mxfp8:
            q_a2 = torch.empty(self._e1024_v, dtype=torch.float8_e4m3fn, device=dev)
            sr_a2 = torch.empty(self._e1024_sr, dtype=torch.uint8, device=dev)
            sm_a2 = torch.empty(self._e1024_sm, dtype=torch.uint8, device=dev)
            cute_residual_rmsnorm_mxfp8_1024(
                residual, gdn_out, w.post_attention_norm, q_a2, sr_a2, sm_a2, eps=self._eps
            )
            return self.mlp(residual, encoded_bases=(q_a2, sr_a2, sm_a2))
        normalized = self.post_norm(residual, gdn_out)
        return self.mlp(normalized)


class PreparedFullAttnLayer:
    """One prepared Full GQA (8Q/2KV, D=256, output-gated, 3D mRoPE) + SwiGLU MLP layer."""

    def __init__(
        self,
        index: int,
        weights: FullAttnLayerWeights,
        config,
        scratch: DecoderScratch,
        metadata,
        pool,
        *,
        mode: str,
        session,
        workspace,
        name: str,
        cache_only: bool = False,
    ):
        self.index = index
        self.mode = mode
        self.weights = weights
        self.cache_only = bool(cache_only)
        self.key_cache, self.value_cache = pool.attention(index, config)
        self.tokens = int(scratch.residual.shape[0])
        self._eps = config.rms_norm_eps

        s = scratch
        dev = s.residual.device
        self._fused_mxfp8 = self.tokens >= 128 and isinstance(weights.qgkv_proj, MXFP8LinearWeight)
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
                zero_centered=True,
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
                    zero_centered=True,
                    session=session,
                    name=f"{name}.post_norm",
                ).functional()
            )

        self.qgkv_proj = _linear(
            s.normalized,
            weights.qgkv_proj,
            s.qgkv,
            session=session,
            name=f"{name}.qgkv_proj",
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
            self._gate_mxfp8 = False
            self._e2048_v = self._e2048_sr = self._e2048_sm = None
            return

        gate_view = s.qgkv[:, Q_DIM : 2 * Q_DIM].view(self.tokens, Q_HEADS, HEAD_DIM)
        lengths_example = torch.zeros_like(metadata.lengths)
        attn_prep = PreparedPagedAttention(
            q_example,
            self.key_cache,
            self.value_cache,
            metadata.page_table,
            lengths_example,
            metadata.query_start_loc,
            s.attended,
            output_gate=gate_view if mode == "prefill" else None,
            tuning_page_count=int(pool.memory_capacity[1].item()),
            mode=mode,
            width=1,
            session=session,
            workspace=workspace,
            name=f"{name}.attention",
            caller_owned_placeholders=True,
        )
        if self.query_dtype == torch.float8_e4m3fn and attn_prep.tma is None:
            raise ValueError("FP8 OvisOCR3 prefill queries require the prepared SM120 TMA attention path")
        self.attention = attn_prep.functional(session=session, cache_seqlens=None, page_table=None, cu_seqlens_q=None)

        self._gate_mxfp8 = (
            not self.attention.gated
            and self.tokens >= 128
            and isinstance(weights.o_proj, MXFP8LinearWeight)
        )
        enc_2048 = None
        if self._gate_mxfp8:
            self._e2048_v, self._e2048_sr, self._e2048_sm = mxfp8.dense_rows_storage_shapes(self.tokens, Q_DIM)
            enc_2048 = mxfp8.dense_rows_from_bases(
                torch.zeros(self._e2048_v, dtype=torch.float8_e4m3fn, device=dev),
                torch.zeros(self._e2048_sr, dtype=torch.uint8, device=dev),
                torch.zeros(self._e2048_sm, dtype=torch.uint8, device=dev),
            )
        else:
            self._e2048_v = self._e2048_sr = self._e2048_sm = None

        self.o_proj = _linear(
            s.attended.flatten(1),
            weights.o_proj,
            s.attn_out,
            session=session,
            name=f"{name}.o_proj",
            workspace=workspace,
            encoded=enc_2048,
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
    ) -> torch.Tensor | None:
        dev = residual.device
        w = self.weights
        if self._fused_mxfp8:
            q_a = torch.empty(self._e1024_v, dtype=torch.float8_e4m3fn, device=dev)
            sr_a = torch.empty(self._e1024_sr, dtype=torch.uint8, device=dev)
            sm_a = torch.empty(self._e1024_sm, dtype=torch.uint8, device=dev)
            cute_residual_rmsnorm_mxfp8_1024(
                residual, None if self.index == 0 else prev_mlp, w.input_norm, q_a, sr_a, sm_a, eps=self._eps
            )
            qgkv = self.qgkv_proj(residual, encoded_bases=(q_a, sr_a, sm_a))
        else:
            normalized = self.input_norm(residual) if self.index == 0 else self.input_norm(residual, prev_mlp)
            qgkv = self.qgkv_proj(normalized)

        query = torch.empty(self.q_shape, dtype=self.query_dtype, device=dev)
        cute_qk_norm_mrope_kv_write(
            qgkv,
            w.q_norm,
            w.k_norm,
            rope_pos,
            inv_freq,
            slots,
            query,
            self.key_cache,
            self.value_cache,
            eps=self._eps,
        )
        if self.cache_only:
            return None

        gate = qgkv[:, Q_DIM : 2 * Q_DIM].view(self.tokens, Q_HEADS, HEAD_DIM)
        attended = self.attention(
            query,
            output_gate=gate if self.attention.gated else None,
            page_table=metadata.page_table,
            cu_seqlens_q=metadata.query_start_loc,
            cache_seqlens=lengths,
        )
        att_flat = attended.flatten(1)
        if self.attention.gated:
            attn_out = self.o_proj(att_flat)
        elif self._gate_mxfp8:
            q_o = torch.empty(self._e2048_v, dtype=torch.float8_e4m3fn, device=dev)
            sr_o = torch.empty(self._e2048_sr, dtype=torch.uint8, device=dev)
            sm_o = torch.empty(self._e2048_sm, dtype=torch.uint8, device=dev)
            cute_attn_output_gate_mxfp8(att_flat, qgkv, q_o, sr_o, sm_o)
            attn_out = self.o_proj(att_flat, encoded_bases=(q_o, sr_o, sm_o))
        else:
            cute_attn_output_gate(att_flat, qgkv)
            attn_out = self.o_proj(att_flat)

        if self._fused_mxfp8:
            q_a2 = torch.empty(self._e1024_v, dtype=torch.float8_e4m3fn, device=dev)
            sr_a2 = torch.empty(self._e1024_sr, dtype=torch.uint8, device=dev)
            sm_a2 = torch.empty(self._e1024_sm, dtype=torch.uint8, device=dev)
            cute_residual_rmsnorm_mxfp8_1024(
                residual, attn_out, w.post_attention_norm, q_a2, sr_a2, sm_a2, eps=self._eps
            )
            return self.mlp(residual, encoded_bases=(q_a2, sr_a2, sm_a2))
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
        inv_freq: torch.Tensor,
        gdn_offsets: torch.Tensor,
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
        self.inv_freq = inv_freq
        self.gdn_offsets = gdn_offsets
        self.mode = mode
        self.sample = bool(sample)
        self.vision = vision_state if mode == "prefill" else None
        self.auxiliary = None
        self.megakernel_scratch = megakernel_scratch

        config = weights.config
        device = scratch.residual.device
        tokens = int(scratch.residual.shape[0])
        self._use_megakernel = (
            mode == "decode"
            and megakernel_scratch is not None
            and getattr(weights, "stacked_llm", None) is not None
            and 1 <= tokens <= MEGAKERNEL_SERVE_MAX_BATCH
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
            for layer_i in FULL_ATTENTION_LAYERS:
                kc, vc = pool.attention(layer_i, config)
                k_list.append(kc)
                v_list.append(vc)
            self._k_caches = tuple(k_list)
            self._v_caches = tuple(v_list)
        else:
            self._k_caches = self._v_caches = ()
            delta_example = DeltaMetadata.allocate(int(metadata.starts.numel()), device, verification_columns=1)
            last_idx = len(weights.layers) - 1
            self._cache_only_last = (not self.sample) and (LAYER_TYPES[last_idx] == "full_attention")
            layers = []
            for i, lw in enumerate(weights.layers):
                if isinstance(lw, GDNLayerWeights):
                    layers.append(
                        PreparedGDNLayer(
                            i,
                            lw,
                            config,
                            scratch,
                            delta_example,
                            pool,
                            mode=mode,
                            session=session,
                            workspace=workspace,
                            name=f"{name}.l{i}",
                        )
                    )
                else:
                    layers.append(
                        PreparedFullAttnLayer(
                            i,
                            lw,
                            config,
                            scratch,
                            metadata,
                            pool,
                            mode=mode,
                            session=session,
                            workspace=workspace,
                            name=f"{name}.l{i}",
                            cache_only=(self._cache_only_last and i == last_idx),
                        )
                    )
            self.layers = tuple(layers)

        if self.sample:
            self.norm = PreparedIndexedRMSNorm(
                scratch.residual,
                metadata.sample_indices,
                weights.norm,
                scratch.hidden,
                eps=config.rms_norm_eps,
                zero_centered=True,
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

    def _delta_metadata(self, metadata) -> DeltaMetadata:
        sequences = metadata.starts.numel()
        active = metadata.lengths > 0
        state_indices = metadata.state_rows[:, None]
        return DeltaMetadata(
            metadata.query_start_loc,
            torch.where(active, metadata.state_rows, -1),
            metadata.starts == 0,
            torch.ones((sequences,), dtype=torch.int32, device=metadata.starts.device),
            state_indices,
            torch.where(metadata.starts > 0, metadata.state_rows, 0),
            metadata.state_rows,
            torch.zeros((sequences,), dtype=torch.int64, device=metadata.starts.device),
            torch.zeros((sequences,), dtype=torch.int32, device=metadata.starts.device),
            metadata.live_counts[1:],
            metadata.live_counts[:1],
        )

    def __call__(self, metadata):
        lengths = torch.where(metadata.lengths > 0, (metadata.starts + metadata.lengths).int(), 0)
        page = metadata.token_page_table.gather(1, (metadata.positions.clamp(min=0) // PAGE_TOKENS)[:, None]).squeeze(1)
        slots = torch.where(metadata.positions >= 0, page.long() * PAGE_TOKENS + metadata.positions % PAGE_TOKENS, -1)
        rope_pos = rotary_positions(metadata)

        residual = self.embedding(token_ids=metadata.token_ids, num_rows=metadata.live_counts[:1])
        if self._use_megakernel:
            cute_decode_megakernel_24l(
                residual,
                rope_pos,
                slots,
                metadata.page_table,
                lengths,
                metadata.query_start_loc,
                metadata.state_rows,
                metadata.starts == 0,
                metadata.live_counts,
                self.inv_freq,
                self.pool.reserved_backing,
                self.gdn_offsets,
                self.pool.layout.row_bytes,
                self.weights.stacked_llm,
                self.megakernel_scratch,
                self._k_caches,
                self._v_caches,
            )
        else:
            if self.vision is not None:
                self.vision.inject(metadata, residual)
            delta = self._delta_metadata(metadata)
            mlp_out = None
            for layer in self.layers:
                if isinstance(layer, PreparedGDNLayer):
                    mlp_out = layer(residual, mlp_out, delta=delta)
                else:
                    mlp_out = layer(
                        residual,
                        mlp_out,
                        metadata=metadata,
                        rope_pos=rope_pos,
                        inv_freq=self.inv_freq,
                        slots=slots,
                        lengths=lengths,
                    )
            if not self._cache_only_last and mlp_out is not None:
                residual.add_(mlp_out)

        if not self.sample:
            return None, None, None, None
        sampled = self.norm(residual, metadata.sample_indices)
        return sampled, self.head(sampled), None, None

    def release_outputs(self):
        self.scratch = self.metadata = None

    def scratch_tensors(self):
        return ()
