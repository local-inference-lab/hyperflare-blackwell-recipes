# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""SM120 graph builder for XLM-RoBERTa-Large Embedder & Reranker (BF16 default and --online-mxfp8)."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from cutlass import BFloat16, Float32, Int32, Int64, Uint8

from b12x._lib.compiler import run_compiled
from b12x._lib.utils.device import current_cuda_stream
from b12x.gemm import blockscaled
from b12x.preparation import PreparedCall
from b12x.quantization import mxfp8

from hyperflare_recipes.components.linear import UnquantizedProjection
from hyperflare_recipes.components.varlen_attention import PreparedVarlenAttention

from .config import ENCODE_BUCKETS, MAX_BATCH, MAX_TOKENS, XlmrEncoderConfig
from .cute_kernels import LOG2E, compile_xlmr_kernels, dummy_ptr, ptr_for
from .weights import XlmrModelWeights


@dataclass
class EncodeIOBuffers:
    """Fixed persistent input/output GPU buffers shared across all ENCODE graph buckets."""

    token_ids: torch.Tensor            # [MAX_TOKENS] int32
    position_ids: torch.Tensor         # [MAX_TOKENS] int32 (XLM-R positions starting at pad_id + 1 = 2)
    query_lengths: torch.Tensor        # [MAX_BATCH] int32 (uploaded by Helios EncodeInputs)
    row_generations: torch.Tensor      # [MAX_BATCH] int64 (uploaded by Helios EncodeInputs)
    live_rows: torch.Tensor            # [1] int32 (uploaded by Helios EncodeInputs)
    frame_index: torch.Tensor          # [1] int32 (owned by Helios transport)
    submission_sequence: torch.Tensor  # [1] int64 (owned by Helios transport)
    completion_records: torch.Tensor   # [2, max_active, 17] int64 (read back by Helios transport)
    cu_seqlens: torch.Tensor           # [MAX_BATCH + 1] int32 (computed on GPU via lengths_to_cu)
    output: torch.Tensor               # [MAX_BATCH, 1024] f32 (embed) or [MAX_BATCH, 1] f32 (rerank)
    bucket_outputs: dict[int, torch.Tensor]  # batch_cap -> [batch_cap, D] f32 view/buffer
    max_active: int = MAX_BATCH


@dataclass
class EncodeScratch:
    """Single shared activation scratch allocated once for MAX_TOKENS and sliced per bucket."""

    residual: torch.Tensor           # [MAX_TOKENS, 1024] bf16
    qkv: torch.Tensor                # [MAX_TOKENS, 3072] bf16
    q_attn: torch.Tensor             # [MAX_TOKENS, 16, 64] fp8 or bf16
    k_attn: torch.Tensor             # [MAX_TOKENS, 16, 64] fp8 or bf16
    v_attn: torch.Tensor             # [MAX_TOKENS, 16, 64] fp8 or bf16
    att_out: torch.Tensor            # [MAX_TOKENS, 16, 64] bf16
    o_out: torch.Tensor              # [MAX_TOKENS, 1024] bf16
    fc1_out: torch.Tensor            # [MAX_TOKENS, 4096] bf16
    fc2_out: torch.Tensor            # [MAX_TOKENS, 1024] bf16
    q1024_base: torch.Tensor | None  # backing for max mxfp8 1024 values (when online_mxfp8)
    s1024_m_base: torch.Tensor | None
    q4096_base: torch.Tensor | None  # backing for max mxfp8 4096 values (when online_mxfp8)
    s4096_m_base: torch.Tensor | None

    @classmethod
    def allocate(
        cls,
        device: torch.device,
        max_tokens: int = MAX_TOKENS,
        *,
        online_mxfp8: bool = False,
        fp8_attn: bool = False,
    ) -> EncodeScratch:
        attn_dtype = torch.float8_e4m3fn if fp8_attn else torch.bfloat16
        if online_mxfp8:
            v1024, _, sm1024 = mxfp8.dense_rows_storage_shapes(max_tokens, 1024)
            v4096, _, sm4096 = mxfp8.dense_rows_storage_shapes(max_tokens, 4096)
            q1024_base = torch.empty(v1024, dtype=torch.float8_e4m3fn, device=device)
            s1024_m_base = torch.empty(sm1024, dtype=torch.uint8, device=device)
            q4096_base = torch.empty(v4096, dtype=torch.float8_e4m3fn, device=device)
            s4096_m_base = torch.empty(sm4096, dtype=torch.uint8, device=device)
        else:
            q1024_base = s1024_m_base = q4096_base = s4096_m_base = None
        return cls(
            residual=torch.empty((max_tokens, 1024), dtype=torch.bfloat16, device=device),
            qkv=torch.empty((max_tokens, 3072), dtype=torch.bfloat16, device=device),
            q_attn=torch.empty((max_tokens, 16, 64), dtype=attn_dtype, device=device),
            k_attn=torch.empty((max_tokens, 16, 64), dtype=attn_dtype, device=device),
            v_attn=torch.empty((max_tokens, 16, 64), dtype=attn_dtype, device=device),
            att_out=torch.empty((max_tokens, 16, 64), dtype=torch.bfloat16, device=device),
            o_out=torch.empty((max_tokens, 1024), dtype=torch.bfloat16, device=device),
            fc1_out=torch.empty((max_tokens, 4096), dtype=torch.bfloat16, device=device),
            fc2_out=torch.empty((max_tokens, 1024), dtype=torch.bfloat16, device=device),
            q1024_base=q1024_base,
            s1024_m_base=s1024_m_base,
            q4096_base=q4096_base,
            s4096_m_base=s4096_m_base,
        )

    def all_tensors(self) -> list[torch.Tensor]:
        out = [
            self.residual, self.qkv, self.q_attn, self.k_attn, self.v_attn,
            self.att_out, self.o_out, self.fc1_out, self.fc2_out,
        ]
        for extra in (self.q1024_base, self.s1024_m_base, self.q4096_base, self.s4096_m_base):
            if extra is not None:
                out.append(extra)
        return out


def _slice_mxfp8_views(q_base: torch.Tensor, sm_base: torch.Tensor, m: int, k: int):
    v_shape, sr_shape, sm_shape = mxfp8.dense_rows_storage_shapes(m, k)
    v_numel = 1
    for d in v_shape:
        v_numel *= d
    sm_numel = 1
    for d in sm_shape:
        sm_numel *= d
    q_slice = q_base.reshape(-1)[:v_numel].view(v_shape)
    sm_slice = sm_base.reshape(-1)[:sm_numel].view(sm_shape)
    sr_dummy = torch.empty(sr_shape, dtype=torch.uint8, device=q_base.device)
    enc = mxfp8.dense_rows_from_bases(q_slice, sr_dummy, sm_slice)
    return q_slice, sm_slice, (enc.values.view(m, k, 1), enc.scale_mma)


class PreparedXlmrEncoder:
    """Autotuned XLM-RoBERTa-Large encoder/reranker ready for Helios CUDA-graph capture."""

    def __init__(
        self,
        cfg: XlmrEncoderConfig,
        weights: XlmrModelWeights,
        io: EncodeIOBuffers,
        scratch: EncodeScratch,
        device: torch.device,
        *,
        session,
        workspace=None,
        buckets: tuple[tuple[int, int, int], ...] = ENCODE_BUCKETS,
        online_mxfp8: bool = False,
        fp8_attn: bool = False,
    ):
        self.cfg = cfg
        self.weights = weights
        self.io = io
        self.scratch = scratch
        self.device = device
        self.buckets = buckets
        self.online_mxfp8 = bool(online_mxfp8)
        self.fp8_attn = bool(fp8_attn)

        self.kernels = compile_xlmr_kernels(
            eps=cfg.layer_norm_eps,
            mode=cfg.mode,
            online_mxfp8=self.online_mxfp8,
            fp8_attn=self.fp8_attn,
        )
        self.fmha_fp8 = None
        self.varlen_attn: dict[tuple[int, int, int], PreparedVarlenAttention] = {}
        if self.fp8_attn:
            from flashinfer.cute_dsl.attention.fmha.sm120 import compile_sm120_fmha_fp8_ragged_kernel

            self.fmha_fp8 = compile_sm120_fmha_fp8_ragged_kernel(
                torch.float8_e4m3fn, torch.bfloat16, 16, 16, 64, False, 128, 128, device=device,
            )
        else:
            if workspace is None:
                raise ValueError("BF16 varlen attention requires a ScratchArena workspace")
            for token_cap, batch_cap, seq_cap in buckets:
                max_sl = min(seq_cap, token_cap, cfg.max_seq_len)
                key = (token_cap, batch_cap, max_sl)
                if key in self.varlen_attn:
                    continue
                self.varlen_attn[key] = PreparedVarlenAttention(
                    scratch.q_attn[:token_cap],
                    scratch.k_attn[:token_cap],
                    scratch.v_attn[:token_cap],
                    io.cu_seqlens[: batch_cap + 1],
                    scratch.att_out[:token_cap],
                    max_seqlen=max_sl,
                    session=session,
                    workspace=workspace,
                    name=f"xlmr.varlen.m{token_cap}_b{batch_cap}_s{max_sl}",
                )

        self.bucket_plans: dict[int, dict[str, object]] = {}
        self.bucket_views: dict[int, dict[str, object]] = {}
        self.bucket_states: dict[int, dict[str, object]] = {}
        self.bf16_projs: dict[int, dict[str, UnquantizedProjection]] = {}

        l0 = weights.layers[0]
        if self.online_mxfp8:
            assert scratch.q1024_base is not None and scratch.s1024_m_base is not None
            assert scratch.q4096_base is not None and scratch.s4096_m_base is not None
            reqs = []
            for token_cap, _, _ in buckets:
                if token_cap in self.bucket_views:
                    continue
                q1024, s1024_m, raw_s1024 = _slice_mxfp8_views(scratch.q1024_base, scratch.s1024_m_base, token_cap, 1024)
                q4096, s4096_m, raw_s4096 = _slice_mxfp8_views(scratch.q4096_base, scratch.s4096_m_base, token_cap, 4096)
                raw_qkv = scratch.qkv[:token_cap].view(token_cap, 3072, 1)
                raw_o = scratch.o_out[:token_cap].view(token_cap, 1024, 1)
                raw_fc1 = scratch.fc1_out[:token_cap].view(token_cap, 4096, 1)
                raw_fc2 = scratch.fc2_out[:token_cap].view(token_cap, 1024, 1)
                self.bucket_views[token_cap] = {
                    "q1024": q1024, "s1024_m": s1024_m, "raw_s1024": raw_s1024,
                    "q4096": q4096, "s4096_m": s4096_m, "raw_s4096": raw_s4096,
                    "raw_qkv": raw_qkv, "raw_o": raw_o, "raw_fc1": raw_fc1, "raw_fc2": raw_fc2,
                }
                plans = {}
                for pname, rs, rw, ro in (
                    ("QKV", raw_s1024, l0.w_qkv.raw_pair, raw_qkv),
                    ("O", raw_s1024, l0.w_o.raw_pair, raw_o),
                    ("FC1", raw_s1024, l0.w_fc1.raw_pair, raw_fc1),
                    ("FC2", raw_s4096, l0.w_fc2.raw_pair, raw_fc2),
                ):
                    q = blockscaled.query_from_call(
                        rs, rw, out=ro,
                        ab_dtype="float8_e4m3fn", sf_dtype="float8_e8m0fnu", sf_vec_size=32,
                        expected_m=token_cap, allow_bf16_atomic_reduction=True,
                    )
                    p = blockscaled.plan(q)

                    def _mk(a=rs, b=rw, c=ro):
                        return lambda s: PreparedCall(
                            run=lambda: s.run(*a, *b, None, c, None, torch.bfloat16, None),
                            produce=lambda: None,
                            output=c,
                            owners=(a[0], a[1], b[0], b[1], c),
                        )

                    reqs.append(p.request(name=f"xlmr.m{token_cap}.{pname}", prepare_call=_mk(), benchmark_call=_mk()))
                    plans[pname] = p
                self.bucket_plans[token_cap] = plans
            session.declare(reqs)
            session.register_finalizer(self._bind_tuned_states)
        else:
            for token_cap, _, _ in buckets:
                if token_cap in self.bf16_projs:
                    continue
                res_m = scratch.residual[:token_cap]
                att_m = scratch.att_out[:token_cap].view(token_cap, 1024)
                qkv_m = scratch.qkv[:token_cap]
                o_m = scratch.o_out[:token_cap]
                fc1_m = scratch.fc1_out[:token_cap]
                fc2_m = scratch.fc2_out[:token_cap]
                self.bf16_projs[token_cap] = {
                    "QKV": UnquantizedProjection(res_m, l0.w_qkv, qkv_m, session=session, name=f"xlmr.bf16.m{token_cap}.QKV"),
                    "O": UnquantizedProjection(att_m, l0.w_o, o_m, session=session, name=f"xlmr.bf16.m{token_cap}.O"),
                    "FC1": UnquantizedProjection(res_m, l0.w_fc1, fc1_m, session=session, name=f"xlmr.bf16.m{token_cap}.FC1"),
                    "FC2": UnquantizedProjection(fc1_m, l0.w_fc2, fc2_m, session=session, name=f"xlmr.bf16.m{token_cap}.FC2"),
                }

    def _bind_tuned_states(self) -> None:
        self.bucket_states = {
            m: {k: p.prepared.state for k, p in plans.items()}
            for m, plans in self.bucket_plans.items()
        }

    def forward_bucket(self, token_cap: int, batch_cap: int, seq_cap: int) -> None:
        """Execute one full 24-layer XLM-RoBERTa-Large forward inside a CUDA graph capture."""
        cs = current_cuda_stream()
        pad_m = ((token_cap + 127) // 128) * 128
        max_sl = min(seq_cap, token_cap, self.cfg.max_seq_len)

        s = self.scratch
        w = self.weights
        ks = self.kernels
        cu_t = self.io.cu_seqlens[: batch_cap + 1]
        out_t = self.io.bucket_outputs[batch_cap]
        q_a = s.q_attn[:token_cap]
        k_a = s.k_attn[:token_cap]
        v_a = s.v_attn[:token_cap]
        att_out = s.att_out[:token_cap]
        att_2d = att_out.view(token_cap, 1024)
        res_m = s.residual[:token_cap]
        qkv_m = s.qkv[:token_cap]
        o_m = s.o_out[:token_cap]
        fc1_m = s.fc1_out[:token_cap]
        fc2_m = s.fc2_out[:token_cap]
        dummy_u8 = dummy_ptr(Uint8, 16)

        run_compiled(ks["lengths_to_cu"], (
            ptr_for(self.io.query_lengths, Int32, 4),
            ptr_for(self.io.cu_seqlens, Int32, 4),
            Int32(batch_cap),
            cs,
        ))

        if self.online_mxfp8:
            v = self.bucket_views[token_cap]
            st_m = self.bucket_states[token_cap]
            st_qkv, st_o, st_fc1, st_fc2 = st_m["QKV"], st_m["O"], st_m["FC1"], st_m["FC2"]
            raw_s1024, raw_s4096 = v["raw_s1024"], v["raw_s4096"]
            raw_qkv, raw_o, raw_fc1, raw_fc2 = v["raw_qkv"], v["raw_o"], v["raw_fc1"], v["raw_fc2"]
            q1024_p, s1024_p = ptr_for(v["q1024"], Uint8, 16), ptr_for(v["s1024_m"], Uint8, 16)
            q4096_p, s4096_p = ptr_for(v["q4096"], Uint8, 16), ptr_for(v["s4096_m"], Uint8, 16)
            run_compiled(ks["embed_ln"], (
                ptr_for(self.io.token_ids, Int32, 4),
                ptr_for(self.io.position_ids, Int32, 4),
                ptr_for(w.word_emb, BFloat16, 16),
                ptr_for(w.pos_emb, BFloat16, 16),
                ptr_for(w.emb_ln_w, BFloat16, 16),
                ptr_for(w.emb_ln_b, BFloat16, 16),
                ptr_for(s.residual, BFloat16, 16),
                q1024_p,
                s1024_p,
                Int32(token_cap),
                Int32(pad_m),
                cs,
            ))
        else:
            projs = self.bf16_projs[token_cap]
            q1024_p = s1024_p = dummy_u8
            run_compiled(ks["embed_ln_bf16"], (
                ptr_for(self.io.token_ids, Int32, 4),
                ptr_for(self.io.position_ids, Int32, 4),
                ptr_for(w.word_emb, BFloat16, 16),
                ptr_for(w.pos_emb, BFloat16, 16),
                ptr_for(w.emb_ln_w, BFloat16, 16),
                ptr_for(w.emb_ln_b, BFloat16, 16),
                ptr_for(s.residual, BFloat16, 16),
                dummy_u8,
                dummy_u8,
                Int32(token_cap),
                Int32(pad_m),
                cs,
            ))

        varlen_op = None if self.fp8_attn else self.varlen_attn[(token_cap, batch_cap, max_sl)]
        last_li = len(w.layers) - 1
        for li, lw in enumerate(w.layers):
            if self.online_mxfp8:
                st_qkv.run(*raw_s1024, *lw.w_qkv.raw_pair, None, raw_qkv, None, torch.bfloat16, None)
            else:
                projs["QKV"].run_into(res_m, qkv_m, weight=lw.w_qkv)

            if self.fp8_attn:
                assert lw.qkv_scales is not None and self.fmha_fp8 is not None
                sq, sk, sv = lw.qkv_scales
                run_compiled(ks["qkv_split_fp8"], (
                    ptr_for(s.qkv, BFloat16, 16),
                    ptr_for(lw.b_qkv, BFloat16, 16),
                    ptr_for(q_a, Uint8, 16),
                    ptr_for(k_a, Uint8, 16),
                    ptr_for(v_a, Uint8, 16),
                    Float32(1.0 / sq),
                    Float32(1.0 / sk),
                    Float32(1.0 / sv),
                    Int32(token_cap),
                    cs,
                ))
                self.fmha_fp8(
                    q_a, k_a, v_a, att_out, None,
                    Float32((sq * sk) * LOG2E / 8.0), Float32(sv),
                    None, None, cu_t, None, cu_t, Int32(max_sl), True, None,
                )
            else:
                assert varlen_op is not None
                run_compiled(ks["qkv_split_bf16"], (
                    ptr_for(s.qkv, BFloat16, 16),
                    ptr_for(lw.b_qkv, BFloat16, 16),
                    ptr_for(q_a, BFloat16, 16),
                    ptr_for(k_a, BFloat16, 16),
                    ptr_for(v_a, BFloat16, 16),
                    Int32(token_cap),
                    cs,
                ))
                varlen_op()

            if self.online_mxfp8:
                run_compiled(ks["quant_1024"], (
                    ptr_for(att_out, BFloat16, 16),
                    q1024_p,
                    s1024_p,
                    Int32(token_cap),
                    Int32(pad_m),
                    cs,
                ))
                st_o.run(*raw_s1024, *lw.w_o.raw_pair, None, raw_o, None, torch.bfloat16, None)
                run_compiled(ks["res_ln_mxfp8"], (
                    ptr_for(s.residual, BFloat16, 16),
                    ptr_for(s.o_out, BFloat16, 16),
                    ptr_for(lw.b_o, BFloat16, 16),
                    ptr_for(lw.ln1_w, BFloat16, 16),
                    ptr_for(lw.ln1_b, BFloat16, 16),
                    q1024_p,
                    s1024_p,
                    Int32(token_cap),
                    Int32(pad_m),
                    cs,
                ))
                st_fc1.run(*raw_s1024, *lw.w_fc1.raw_pair, None, raw_fc1, None, torch.bfloat16, None)
                run_compiled(ks["bias_gelu_4096"], (
                    ptr_for(s.fc1_out, BFloat16, 16),
                    ptr_for(lw.b_fc1, BFloat16, 16),
                    q4096_p,
                    s4096_p,
                    Int32(token_cap),
                    Int32(pad_m),
                    cs,
                ))
                st_fc2.run(*raw_s4096, *lw.w_fc2.raw_pair, None, raw_fc2, None, torch.bfloat16, None)
                run_compiled(ks["res_ln_bf16"] if li == last_li else ks["res_ln_mxfp8"], (
                    ptr_for(s.residual, BFloat16, 16),
                    ptr_for(s.fc2_out, BFloat16, 16),
                    ptr_for(lw.b_fc2, BFloat16, 16),
                    ptr_for(lw.ln2_w, BFloat16, 16),
                    ptr_for(lw.ln2_b, BFloat16, 16),
                    q1024_p,
                    s1024_p,
                    Int32(token_cap),
                    Int32(pad_m),
                    cs,
                ))
            else:
                projs["O"].run_into(att_2d, o_m, weight=lw.w_o)
                run_compiled(ks["res_ln_bf16"], (
                    ptr_for(s.residual, BFloat16, 16),
                    ptr_for(s.o_out, BFloat16, 16),
                    ptr_for(lw.b_o, BFloat16, 16),
                    ptr_for(lw.ln1_w, BFloat16, 16),
                    ptr_for(lw.ln1_b, BFloat16, 16),
                    dummy_u8,
                    dummy_u8,
                    Int32(token_cap),
                    Int32(pad_m),
                    cs,
                ))
                projs["FC1"].run_into(res_m, fc1_m, weight=lw.w_fc1)
                run_compiled(ks["bias_gelu_4096_bf16"], (
                    ptr_for(s.fc1_out, BFloat16, 16),
                    ptr_for(lw.b_fc1, BFloat16, 16),
                    Int32(token_cap),
                    cs,
                ))
                projs["FC2"].run_into(fc1_m, fc2_m, weight=lw.w_fc2)
                run_compiled(ks["res_ln_bf16"], (
                    ptr_for(s.residual, BFloat16, 16),
                    ptr_for(s.fc2_out, BFloat16, 16),
                    ptr_for(lw.b_fc2, BFloat16, 16),
                    ptr_for(lw.ln2_w, BFloat16, 16),
                    ptr_for(lw.ln2_b, BFloat16, 16),
                    dummy_u8,
                    dummy_u8,
                    Int32(token_cap),
                    Int32(pad_m),
                    cs,
                ))

        if self.cfg.mode == "embed":
            run_compiled(ks["cls_l2"], (
                ptr_for(s.residual, BFloat16, 16),
                ptr_for(cu_t, Int32, 4),
                ptr_for(out_t, Float32, 16),
                Int32(batch_cap),
                cs,
            ))
        else:
            rh = w.rerank_head
            assert rh is not None
            run_compiled(ks["cls_rerank"], (
                ptr_for(s.residual, BFloat16, 16),
                ptr_for(cu_t, Int32, 4),
                ptr_for(rh.dense_w, BFloat16, 16),
                ptr_for(rh.dense_b, Float32, 16),
                ptr_for(rh.out_w, Float32, 16),
                ptr_for(rh.out_b, Float32, 4),
                ptr_for(out_t, Float32, 16),
                Int32(batch_cap),
                cs,
            ))

        run_compiled(ks["publish_completion"], (
            ptr_for(self.io.frame_index, Int32, 4),
            ptr_for(self.io.submission_sequence, Int64, 8),
            ptr_for(self.io.live_rows, Int32, 4),
            ptr_for(self.io.row_generations, Int64, 8),
            ptr_for(self.io.query_lengths, Int32, 4),
            ptr_for(self.io.completion_records, Int64, 8),
            Int32(batch_cap),
            Int32(self.io.max_active),
            cs,
        ))
