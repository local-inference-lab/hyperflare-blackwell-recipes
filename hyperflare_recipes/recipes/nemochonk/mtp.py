# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""SM103 CUDA-graph-capturable single-layer NemoChonk MTP drafter (depth 3).

Implements ``mtp_layers.0`` for both Nano (``shortcut_moe=True``, 4 DSA heads,
MXFP8 dense projections) and Flash (``shortcut_moe=True``, 8 DSA heads, BF16
dense projections) over 528-byte FP8 paged MQA KV caches (``PreparedFp8SparseMqa``),
132-byte planar FP8 DSA index pages (``Sm103NemochonkIndexer``), and 512-expert
MXFP4-CSF routed MoE with:

- Side-stream overlap of ``routed_moe`` with ``attention + shared_ffn`` during
  autoregressive draft steps when ``shortcut_moe=True``.
- Zero-copy ``wkv_cache_only`` projection slicing during ``cache_only=True``
  (14x-17x smaller GEMM than full ``wqkv``).
- Single-launch fused ``PreparedFp8MqaAndIndexerPrep`` (KV write + indexer K
  LayerNorm + indexer Q/W prep), fused MXFP8 norms/outputs on Nano, and fused
  ``x + routed_out + shared_out + final_norm`` exit kernel.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from hyperflare_recipes.components.sparse_mqa_sm103 import (
    PreparedFp8MqaAndIndexerPrep,
    PreparedFp8SparseMqa,
    Sm103NemochonkIndexer,
)
from hyperflare_recipes.components.wide_residual import PreparedClampedReLU2
from ignition.preparation.triton import launch_triton, warmup_triton

from .config import PAGE_TOKENS
from .decoder import (
    DecoderScratch,
    PreparedLayerNorm,
    PreparedRmsNorm,
    _PreparedLatentMoE,
    run_linear_into,
)
from .pool import ContinuationPool
from .weights import ModelWeights, MtpWeights


@triton.jit
def _mtp_post_add_norm_kernel(
    x_ptr,
    routed_ptr,
    shared_ptr,
    w_ptr,
    h_out_ptr,
    x_stride,
    r_stride,
    s_stride,
    h_stride,
    eps,
    WIDTH: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Fused ``x = x + routed + shared; h_out = RMSNorm(x, w)`` in 1 launch."""
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    mask = cols < WIDTH
    x = tl.load(x_ptr + row * x_stride + cols, mask=mask, other=0.0).to(tl.float32)
    r = tl.load(routed_ptr + row * r_stride + cols, mask=mask, other=0.0).to(tl.float32)
    s = tl.load(shared_ptr + row * s_stride + cols, mask=mask, other=0.0).to(tl.float32)
    summed = (x + r + s).to(x_ptr.dtype.element_ty)
    tl.store(x_ptr + row * x_stride + cols, summed, mask=mask)
    xf = summed.to(tl.float32)
    w = tl.load(w_ptr + cols, mask=mask, other=0.0)
    var = libdevice.div_rn(tl.sum(xf * xf, axis=0), tl.full([], WIDTH, tl.float32))
    out = (xf * libdevice.rsqrt(var + eps) * w.to(tl.float32)).to(w.dtype)
    tl.store(h_out_ptr + row * h_stride + cols, out, mask=mask)


@triton.jit
def _mtp_attn_add_ffn_norm_kernel(
    x_ptr,
    mix_out_ptr,
    w_ptr,
    ffn_out_ptr,
    x_stride,
    m_stride,
    f_stride,
    eps,
    WIDTH: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Fused ``x = x + mix_out; ffn_in = RMSNorm(x, w)`` in 1 launch."""
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    mask = cols < WIDTH
    x = tl.load(x_ptr + row * x_stride + cols, mask=mask, other=0.0).to(tl.float32)
    m = tl.load(mix_out_ptr + row * m_stride + cols, mask=mask, other=0.0).to(tl.float32)
    summed = (x + m).to(x_ptr.dtype.element_ty)
    tl.store(x_ptr + row * x_stride + cols, summed, mask=mask)
    xf = summed.to(tl.float32)
    w = tl.load(w_ptr + cols, mask=mask, other=0.0)
    var = libdevice.div_rn(tl.sum(xf * xf, axis=0), tl.full([], WIDTH, tl.float32))
    out = (xf * libdevice.rsqrt(var + eps) * w.to(tl.float32)).to(w.dtype)
    tl.store(ffn_out_ptr + row * f_stride + cols, out, mask=mask)


@triton.jit
def _mtp_attn_add_ffn_norm_mxfp8_kernel(
    x_ptr,
    mix_out_ptr,
    w_ptr,
    ffn_out_ptr,
    q_ptr,
    scale_ptr,
    x_stride,
    m_stride,
    f_stride,
    num_tokens,
    eps,
    WIDTH: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Fused ``x = x + mix_out; ffn_in, q, sf = RMSNormMxfp8(x, w)`` in 1 launch."""
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    valid = row < num_tokens
    mask = (cols < WIDTH) & valid
    x = tl.load(x_ptr + row * x_stride + cols, mask=mask, other=0.0).to(tl.float32)
    m = tl.load(mix_out_ptr + row * m_stride + cols, mask=mask, other=0.0).to(tl.float32)
    summed = (x + m).to(x_ptr.dtype.element_ty)
    tl.store(x_ptr + row * x_stride + cols, summed, mask=mask)
    xf = summed.to(tl.float32)
    w = tl.load(w_ptr + cols, mask=cols < WIDTH, other=0.0)
    var = libdevice.div_rn(tl.sum(xf * xf, axis=0), tl.full([], WIDTH, tl.float32))
    normed = (xf * libdevice.rsqrt(var + eps) * w.to(tl.float32)).to(w.dtype)
    tl.store(ffn_out_ptr + row * f_stride + cols, normed, mask=mask)
    groups = tl.arange(0, BLOCK // 32)
    offs = groups[:, None] * 32 + tl.arange(0, 32)[None, :]
    y = tl.reshape(normed.to(tl.float32), (BLOCK // 32, 32))
    bits = (tl.max(tl.abs(y), axis=1) * (1.0 / 448.0)).to(tl.int32, bitcast=True)
    exponent = (bits >> 23) & 0xFF
    mantissa = bits & 0x7FFFFF
    round_up = (mantissa != 0) & ((exponent != 0) | (mantissa > 0x400000))
    e8m0 = tl.minimum(exponent + round_up.to(tl.int32), 254)
    inv_scale = tl.where(e8m0 == 0, 0.0, ((254 - e8m0) << 23).to(tl.float32, bitcast=True))
    quant = tl.maximum(tl.minimum(y * inv_scale[:, None], 448.0), -448.0)
    tl.store(
        q_ptr + row * WIDTH + offs,
        quant.to(tl.float8e4nv, fp_downcast_rounding="rtne"),
        mask=(offs < WIDTH) & valid,
    )
    sf_offs = (
        (groups % 4)
        + (groups // 4) * 512
        + (row % 32) * 16
        + ((row % 128) // 32) * 4
        + (row // 128) * 128 * (WIDTH // 32)
    )
    e8m0 = tl.where(valid, e8m0, 0)
    tl.store(scale_ptr + sf_offs, e8m0.to(tl.uint8), mask=groups < (WIDTH // 32))


@triton.jit
def _mtp_dual_rms_norm_eh_kernel(
    concat_eh_ptr,
    w_e_ptr,
    w_h_ptr,
    eh_stride,
    eps,
    DIM: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Fused in-place ``[RMSNorm(e, w_e), RMSNorm(h, w_h)]`` on ``concat_eh [rows, 2*DIM]``."""
    row = tl.program_id(0).to(tl.int64)
    role = tl.program_id(1)
    cols = tl.arange(0, BLOCK)
    mask = cols < DIM
    base = concat_eh_ptr + row * eh_stride + (0 if role == 0 else DIM)
    w_ptr = w_e_ptr if role == 0 else w_h_ptr
    x = tl.load(base + cols, mask=mask, other=0.0).to(tl.float32)
    w = tl.load(w_ptr + cols, mask=mask, other=0.0)
    var = libdevice.div_rn(tl.sum(x * x, axis=0), tl.full([], DIM, tl.float32))
    out = (x * libdevice.rsqrt(var + eps) * w.to(tl.float32)).to(w.dtype)
    tl.store(base + cols, out, mask=mask)


@dataclass
class MtpScratch:
    """Reusable scratch buffers for one NemoChonk MTP layer."""

    concat_eh: torch.Tensor  # [rows, 2 * dim] bf16
    x: torch.Tensor  # [rows, dim] bf16
    h_out: torch.Tensor  # [rows, dim] bf16

    @classmethod
    def allocate(cls, rows: int, dim: int, device: torch.device) -> MtpScratch:
        return cls(
            concat_eh=torch.empty((rows, 2 * dim), dtype=torch.bfloat16, device=device),
            x=torch.empty((rows, dim), dtype=torch.bfloat16, device=device),
            h_out=torch.empty((rows, dim), dtype=torch.bfloat16, device=device),
        )


class PreparedNemoChonkMtp:
    """Prepared CUDA-graph-capturable single-layer NemoChonk MTP drafter."""

    def __init__(
        self,
        weights: ModelWeights,
        pool: ContinuationPool,
        decoder_scratch: DecoderScratch,
        mtp_scratch: MtpScratch,
        *,
        slot_mapping: torch.Tensor,
        block_table: torch.Tensor,
        requests: torch.Tensor,
        positions: torch.Tensor,
        seq_lens: torch.Tensor,
        is_padding: torch.Tensor | None = None,
        next_n: int = 1,
        max_seq_len: int = 8192,
        use_inline_csf: bool = True,
        use_fused_finalize: bool = True,
        stream_overlap: bool = False,
        side_stream: torch.cuda.Stream | None = None,
        cache_only: bool = False,
    ) -> None:
        if weights.mtp is None:
            raise ValueError("ModelWeights was loaded with mtp=False")
        self.weights = weights
        self.mtp_w: MtpWeights = weights.mtp
        self.config = weights.config
        self.pool = pool
        self.ds = decoder_scratch
        self.ms = mtp_scratch
        self.shortcut_moe = weights.config.mtp_shortcut_moe
        self._cache_only_mode = cache_only

        cfg = weights.config
        dim = cfg.dim
        rows = mtp_scratch.x.shape[0]
        q_dim = cfg.n_heads * cfg.head_dim
        attn_w = self.mtp_w.attention
        moe_w = self.mtp_w.moe
        device = mtp_scratch.x.device

        # Side-stream overlap for autoregressive draft steps (routed MoE || attention + shared FFN).
        self._stream_overlap = bool(
            stream_overlap
            and not cache_only
            and self.shortcut_moe
            and moe_w.shortcut_pre_norm is not None
        )
        self._side_stream = (
            (side_stream if side_stream is not None else torch.cuda.Stream(device=device))
            if self._stream_overlap
            else None
        )
        self._fork_event = torch.cuda.Event() if self._stream_overlap else None
        self._join_event = torch.cuda.Event() if self._stream_overlap else None

        # Input fusion: [RMSNorm(embed, mtp_norm_e), RMSNorm(h_trunk, mtp_norm_h)] -> mtp_linear.
        self._e_slice = mtp_scratch.concat_eh[:, :dim]
        self._h_slice = mtp_scratch.concat_eh[:, dim:]
        block_dim = triton.next_power_of_2(dim)
        num_warps_dim = 4 if block_dim <= 4096 else 8
        self._eh_norm_grid = (rows, 2, 1)
        self._eh_norm_warps = num_warps_dim
        self._eh_norm_opts = {"DIM": dim, "BLOCK": block_dim}
        self._eh_norm_args = (
            mtp_scratch.concat_eh,
            self.mtp_w.norm_e,
            self.mtp_w.norm_h,
            mtp_scratch.concat_eh.stride(0),
            float(cfg.norm_eps),
        )
        self._eh_norm_compiled = warmup_triton(
            _mtp_dual_rms_norm_eh_kernel,
            self._eh_norm_args,
            self._eh_norm_grid,
            num_warps=self._eh_norm_warps,
            **self._eh_norm_opts,
        )

        # Attention norm (with fused MXFP8 quant when wqkv/wkv is MXFP8 on Nano)
        wqkv_mxfp8 = attn_w.wqkv.is_mxfp8 and decoder_scratch.mix_in_q is not None and decoder_scratch.mix_in_sf is not None
        self._wqkv_mxfp8 = wqkv_mxfp8
        self.attn_norm = PreparedRmsNorm(
            mtp_scratch.x,
            attn_w.norm,
            decoder_scratch.mix_in,
            q_out=decoder_scratch.mix_in_q if wqkv_mxfp8 else None,
            scale_out=decoder_scratch.mix_in_sf if wqkv_mxfp8 else None,
            eps=cfg.norm_eps,
        )
        self.shortcut_norm = (
            PreparedRmsNorm(
                mtp_scratch.x,
                moe_w.shortcut_pre_norm,
                decoder_scratch.shortcut_in,
                eps=cfg.norm_eps,
            )
            if (not cache_only) and self.shortcut_moe and moe_w.shortcut_pre_norm is not None
            else None
        )

        # 528B FP8 paged MQA KV + 132B planar FP8 DSA indexer
        kv_cache, idx_cache = pool.draft_cache()
        self.kv_cache = kv_cache

        # Fast cache_only slice ([K; V; idx_k] on BF16 Flash, [K; V] on MXFP8 Nano) -> 14x-17x smaller GEMM.
        self._use_wkv_cache_only = attn_w.wkv_cache_only is not None
        self._wkv_includes_idx_k = bool(attn_w.wkv_includes_idx_k and self._use_wkv_cache_only)
        if self._use_wkv_cache_only:
            assert attn_w.wkv_cache_only is not None
            wkv_cols = int(attn_w.wkv_cache_only.weight.shape[0])
            self._wkv_buf = decoder_scratch.mqa_qkv.reshape(-1)[: rows * wkv_cols].view(
                rows, wkv_cols
            )
            k_co = self._wkv_buf[:, :256]
            v_co = self._wkv_buf[:, 256:512]
            idx_k_co = self._wkv_buf[:, 512:640] if self._wkv_includes_idx_k else decoder_scratch.idx_wk_w[:, :128]
        else:
            self._wkv_buf = decoder_scratch.mqa_qkv
            k_co = decoder_scratch.mqa_qkv[:, q_dim : q_dim + 256]
            v_co = decoder_scratch.mqa_qkv[:, q_dim + 256 :]
            idx_k_co = decoder_scratch.idx_wk_w[:, :128]

        self.mqa_idx_prep_cache_only = PreparedFp8MqaAndIndexerPrep(
            k_co,
            v_co,
            kv_cache,
            idx_k_co,
            attn_w.indexer_k_norm_w,
            attn_w.indexer_k_norm_b,
            idx_cache,
            slot_mapping,
            next_n=next_n,
            max_seq_len=max_seq_len,
            page_size=PAGE_TOKENS,
            k_norm_eps=cfg.dsa_norm_eps,
            cache_only=True,
        )

        # Full draft path (skipped if instantiated strictly for cache_only prefill absorb)
        self._use_packed_qkv = False
        self.q_in_ln = None
        self.indexer = None
        self.mqa_idx_prep = None
        self.sparse_attn = None
        self.shared_act = None
        self.routed_moe = None
        self._wo_mxfp8 = False
        self._wq_b_mxfp8 = False
        self._shared_w1_mxfp8 = False
        if not cache_only:
            use_packed_qkv = (
                attn_w.wqkv_idx_wk is not None
                and decoder_scratch.mqa_qkv_packed is not None
                and int(decoder_scratch.mqa_qkv_packed.shape[1]) == int(attn_w.wqkv_idx_wk.weight.shape[0])
            )
            self._use_packed_qkv = use_packed_qkv
            if use_packed_qkv:
                assert decoder_scratch.mqa_qkv_packed is not None
                q_view = decoder_scratch.mqa_qkv_packed[:, :q_dim].view(rows, cfg.n_heads, 256)
                k_view = decoder_scratch.mqa_qkv_packed[:, q_dim : q_dim + 256]
                v_view = decoder_scratch.mqa_qkv_packed[:, q_dim + 256 : q_dim + 512]
                idx_k_raw = decoder_scratch.mqa_qkv_packed[:, q_dim + 512 : q_dim + 512 + 128]
                idx_w_raw = decoder_scratch.mqa_qkv_packed[
                    :, q_dim + 512 + 128 : q_dim + 512 + 128 + cfg.mtp_dsa_n_heads
                ]
            else:
                q_view = decoder_scratch.mqa_qkv[:, :q_dim].view(rows, cfg.n_heads, 256)
                k_view = decoder_scratch.mqa_qkv[:, q_dim : q_dim + 256]
                v_view = decoder_scratch.mqa_qkv[:, q_dim + 256 :]
                idx_k_raw = decoder_scratch.idx_wk_w[:, :128]
                idx_w_raw = decoder_scratch.idx_wk_w[:, 128:]

            wq_b_mxfp8 = (
                attn_w.indexer_wq_b.is_mxfp8
                and decoder_scratch.idx_q_in_q is not None
                and decoder_scratch.idx_q_in_sf is not None
            )
            self._wq_b_mxfp8 = wq_b_mxfp8
            self.q_in_ln = PreparedLayerNorm(
                decoder_scratch.mix_in,
                attn_w.indexer_q_input_norm_w,
                attn_w.indexer_q_input_norm_b,
                decoder_scratch.idx_q_in,
                q_out=decoder_scratch.idx_q_in_q if wq_b_mxfp8 else None,
                scale_out=decoder_scratch.idx_q_in_sf if wq_b_mxfp8 else None,
                eps=cfg.dsa_norm_eps,
            )
            self.indexer = Sm103NemochonkIndexer(
                decoder_scratch.idx_q_proj.view(rows, cfg.mtp_dsa_n_heads, 128),
                idx_w_raw,
                decoder_scratch.idx_k_norm,
                idx_cache,
                slot_mapping,
                block_table,
                seq_lens,
                decoder_scratch.idx_selected,
                next_n=next_n,
                max_seq_len=max_seq_len,
                page_size=PAGE_TOKENS,
                positions=positions,
                requests=requests,
                logits_scratch=decoder_scratch.idx_logits,
                topk_workspace=decoder_scratch.idx_topk_workspace,
                q_fp8_scratch=decoder_scratch.idx_q_fp8,
                weights_fp32_scratch=decoder_scratch.idx_weights_fp32,
                row_lengths_scratch=decoder_scratch.idx_row_lengths,
            )
            self.mqa_idx_prep = PreparedFp8MqaAndIndexerPrep(
                k_view,
                v_view,
                kv_cache,
                idx_k_raw,
                attn_w.indexer_k_norm_w,
                attn_w.indexer_k_norm_b,
                idx_cache,
                slot_mapping,
                idx_q=decoder_scratch.idx_q_proj.view(rows, cfg.mtp_dsa_n_heads, 128),
                idx_w=idx_w_raw,
                q_fp8_out=self.indexer.q_fp8,
                weights_fp32_out=self.indexer.weights_fp32,
                row_lengths_out=self.indexer.row_lengths,
                positions=positions,
                requests=requests,
                next_n=next_n,
                max_seq_len=max_seq_len,
                page_size=PAGE_TOKENS,
                k_norm_eps=cfg.dsa_norm_eps,
            )
            wo_mxfp8 = (
                attn_w.wo.is_mxfp8
                and decoder_scratch.mqa_attn_out_q is not None
                and decoder_scratch.mqa_attn_out_sf is not None
            )
            self._wo_mxfp8 = wo_mxfp8
            self.sparse_attn = PreparedFp8SparseMqa(
                q_view,
                kv_cache,
                decoder_scratch.idx_selected,
                block_table,
                requests,
                positions,
                decoder_scratch.mqa_attn_out,
                partial=decoder_scratch.mqa_partial,
                partial_lse=decoder_scratch.mqa_partial_lse,
                out_fp8=decoder_scratch.mqa_attn_out_q if wo_mxfp8 else None,
                out_sf=decoder_scratch.mqa_attn_out_sf if wo_mxfp8 else None,
            )

            # Fused attn residual add + FFN RMSNorm (+ optional MXFP8 quant for Nano shared_w1)
            shared_w1_mxfp8 = (
                moe_w.shared_w1.is_mxfp8
                and decoder_scratch.ffn_in_q is not None
                and decoder_scratch.ffn_in_sf is not None
            )
            self._shared_w1_mxfp8 = shared_w1_mxfp8
            if shared_w1_mxfp8:
                assert decoder_scratch.ffn_in_q is not None and decoder_scratch.ffn_in_sf is not None
                pad_rows = ((rows + 127) // 128) * 128
                self._ffn_grid = (pad_rows, 1, 1)
                self._ffn_opts = {"WIDTH": dim, "BLOCK": block_dim}
                self._ffn_args = (
                    mtp_scratch.x,
                    decoder_scratch.mix_out,
                    moe_w.ffn_norm,
                    decoder_scratch.ffn_in,
                    decoder_scratch.ffn_in_q,
                    decoder_scratch.ffn_in_sf.view(-1),
                    mtp_scratch.x.stride(0),
                    decoder_scratch.mix_out.stride(0),
                    decoder_scratch.ffn_in.stride(0),
                    rows,
                    float(cfg.norm_eps),
                )
                self._ffn_compiled = warmup_triton(
                    _mtp_attn_add_ffn_norm_mxfp8_kernel,
                    self._ffn_args,
                    self._ffn_grid,
                    num_warps=num_warps_dim,
                    **self._ffn_opts,
                )
            else:
                self._ffn_grid = (rows, 1, 1)
                self._ffn_opts = {"WIDTH": dim, "BLOCK": block_dim}
                self._ffn_args = (
                    mtp_scratch.x,
                    decoder_scratch.mix_out,
                    moe_w.ffn_norm,
                    decoder_scratch.ffn_in,
                    mtp_scratch.x.stride(0),
                    decoder_scratch.mix_out.stride(0),
                    decoder_scratch.ffn_in.stride(0),
                    float(cfg.norm_eps),
                )
                self._ffn_compiled = warmup_triton(
                    _mtp_attn_add_ffn_norm_kernel,
                    self._ffn_args,
                    self._ffn_grid,
                    num_warps=num_warps_dim,
                    **self._ffn_opts,
                )

            self._fuse_shared_w1_act = False
            if (
                not moe_w.shared_w1.is_mxfp8
                and not moe_w.shared_w2.is_mxfp8
                and 1 <= rows <= 8
                and decoder_scratch.ffn_in.dtype == torch.bfloat16
            ):
                from hyperflare_recipes.components.sm103_fused_epilogue_gemm import (
                    can_use_fused_clamped_relu2_gemm,
                    warmup_bf16_gemm_clamped_relu2,
                )

                inter_n, in_k = int(moe_w.shared_w1.weight.shape[0]), int(moe_w.shared_w1.weight.shape[1])
                dev_idx = decoder_scratch.ffn_in.device.index or 0
                major, _ = torch.cuda.get_device_capability(dev_idx)
                if major >= 10 and can_use_fused_clamped_relu2_gemm(rows, inter_n, in_k):
                    warmup_bf16_gemm_clamped_relu2(
                        rows,
                        inter_n,
                        in_k,
                        device_index=dev_idx,
                        clamp_scale=cfg.clamp_scale,
                    )
                    self._fuse_shared_w1_act = True
            self.shared_act = PreparedClampedReLU2(
                decoder_scratch.shared_mid,
                clamp_scale=cfg.clamp_scale,
                out=None if moe_w.shared_w2.is_mxfp8 else decoder_scratch.shared_mid,
                q_out=decoder_scratch.shared_mid_q if moe_w.shared_w2.is_mxfp8 else None,
                scale_out=decoder_scratch.shared_mid_sf if moe_w.shared_w2.is_mxfp8 else None,
            )
            self.routed_moe = _PreparedLatentMoE(
                moe_w,
                weights,
                decoder_scratch,
                is_padding,
                use_inline_csf=use_inline_csf,
                use_fused_finalize=use_fused_finalize,
            )

            # Fused exit kernel: x = x + routed_out + shared_out; h_out = RMSNorm(x, mtp_norm)
            self._post_grid = (rows, 1, 1)
            self._post_opts = {"WIDTH": dim, "BLOCK": block_dim}
            self._post_args = (
                mtp_scratch.x,
                decoder_scratch.routed_out,
                decoder_scratch.shared_out,
                self.mtp_w.norm,
                mtp_scratch.h_out,
                mtp_scratch.x.stride(0),
                decoder_scratch.routed_out.stride(0),
                decoder_scratch.shared_out.stride(0),
                mtp_scratch.h_out.stride(0),
                float(cfg.norm_eps),
            )
            self._post_compiled = warmup_triton(
                _mtp_post_add_norm_kernel,
                self._post_args,
                self._post_grid,
                num_warps=num_warps_dim,
                **self._post_opts,
            )

    def __call__(
        self,
        token_embeddings: torch.Tensor,
        trunk_hidden: torch.Tensor,
        *,
        cache_only: bool = False,
        pre_normalized_eh: bool = False,
    ) -> torch.Tensor:
        """Run one MTP step on ``(token_embeddings, trunk_hidden)`` -> ``h_out`` for ``output.weight``."""
        ds = self.ds
        ms = self.ms
        rows = ms.x.shape[0]
        attn_w = self.mtp_w.attention
        moe_w = self.mtp_w.moe
        ws = ds.gemm_workspace

        if not pre_normalized_eh:
            if token_embeddings is not self._e_slice:
                self._e_slice.copy_(token_embeddings)
            if trunk_hidden is not self._h_slice:
                self._h_slice.copy_(trunk_hidden)
            launch_triton(
                _mtp_dual_rms_norm_eh_kernel,
                self._eh_norm_compiled,
                self._eh_norm_args,
                self._eh_norm_grid,
                num_warps=self._eh_norm_warps,
                **self._eh_norm_opts,
            )

        run_linear_into(ms.concat_eh, self.mtp_w.linear, ms.x, workspace=ws)
        self.attn_norm()

        if cache_only:
            if self._use_wkv_cache_only:
                assert attn_w.wkv_cache_only is not None
                run_linear_into(
                    ds.mix_in,
                    attn_w.wkv_cache_only,
                    self._wkv_buf,
                    x_fp8=ds.mix_in_q if self._wqkv_mxfp8 else None,
                    x_sf=ds.mix_in_sf if self._wqkv_mxfp8 else None,
                    workspace=ws,
                )
                if not self._wkv_includes_idx_k:
                    run_linear_into(ds.mix_in, attn_w.indexer_wk_weights, ds.idx_wk_w, workspace=ws)
            else:
                run_linear_into(
                    ds.mix_in,
                    attn_w.wqkv,
                    ds.mqa_qkv,
                    x_fp8=ds.mix_in_q if self._wqkv_mxfp8 else None,
                    x_sf=ds.mix_in_sf if self._wqkv_mxfp8 else None,
                    workspace=ws,
                )
                run_linear_into(ds.mix_in, attn_w.indexer_wk_weights, ds.idx_wk_w, workspace=ws)
            self.mqa_idx_prep_cache_only(cache_only=True)
            return ms.h_out

        assert (
            self.q_in_ln is not None
            and self.indexer is not None
            and self.mqa_idx_prep is not None
            and self.sparse_attn is not None
            and self.shared_act is not None
            and self.routed_moe is not None
        )

        if self.shortcut_norm is not None:
            self.shortcut_norm()

        main_stream = torch.cuda.current_stream()
        if self._stream_overlap:
            assert (
                self._side_stream is not None
                and self._fork_event is not None
                and self._join_event is not None
            )
            self._fork_event.record(main_stream)
            self._side_stream.wait_event(self._fork_event)
            with torch.cuda.stream(self._side_stream):
                self.routed_moe(ds.shortcut_in, workspace=ds.side_gemm_workspace)
            self._join_event.record(self._side_stream)

        if self._use_packed_qkv:
            assert attn_w.wqkv_idx_wk is not None and ds.mqa_qkv_packed is not None
            run_linear_into(ds.mix_in, attn_w.wqkv_idx_wk, ds.mqa_qkv_packed, workspace=ws)
        else:
            run_linear_into(
                ds.mix_in,
                attn_w.wqkv,
                ds.mqa_qkv,
                x_fp8=ds.mix_in_q if self._wqkv_mxfp8 else None,
                x_sf=ds.mix_in_sf if self._wqkv_mxfp8 else None,
                workspace=ws,
            )
            run_linear_into(ds.mix_in, attn_w.indexer_wk_weights, ds.idx_wk_w, workspace=ws)

        self.q_in_ln()
        run_linear_into(
            ds.idx_q_in,
            attn_w.indexer_wq_b,
            ds.idx_q_proj,
            x_fp8=ds.idx_q_in_q if self._wq_b_mxfp8 else None,
            x_sf=ds.idx_q_in_sf if self._wq_b_mxfp8 else None,
            workspace=ws,
        )
        self.mqa_idx_prep(cache_only=False)
        self.indexer.score_and_topk()
        self.sparse_attn()
        run_linear_into(
            ds.mqa_attn_out.view(rows, self.config.n_heads * 256),
            attn_w.wo,
            ds.mix_out,
            x_fp8=ds.mqa_attn_out_q if self._wo_mxfp8 else None,
            x_sf=ds.mqa_attn_out_sf if self._wo_mxfp8 else None,
            workspace=ws,
        )

        # Fused residual add + post-attention FFN RMSNorm (+ optional MXFP8 quant)
        ffn_kernel = (
            _mtp_attn_add_ffn_norm_mxfp8_kernel
            if self._shared_w1_mxfp8
            else _mtp_attn_add_ffn_norm_kernel
        )
        launch_triton(
            ffn_kernel,
            self._ffn_compiled,
            self._ffn_args,
            self._ffn_grid,
            num_warps=self._eh_norm_warps,
            **self._ffn_opts,
        )

        if not self._stream_overlap:
            routed_src = ds.shortcut_in if self.shortcut_norm is not None else ds.ffn_in
            self.routed_moe(routed_src, workspace=ws)

        if self._fuse_shared_w1_act:
            from hyperflare_recipes.components.sm103_fused_epilogue_gemm import (
                run_bf16_gemm_clamped_relu2_into,
            )

            run_bf16_gemm_clamped_relu2_into(
                ds.ffn_in,
                moe_w.shared_w1.weight,
                ds.shared_mid,
                clamp_scale=self.config.clamp_scale,
            )
        else:
            run_linear_into(
                ds.ffn_in,
                moe_w.shared_w1,
                ds.shared_mid,
                x_fp8=ds.ffn_in_q if self._shared_w1_mxfp8 else None,
                x_sf=ds.ffn_in_sf if self._shared_w1_mxfp8 else None,
                workspace=ws,
            )
            self.shared_act()
        run_linear_into(
            ds.shared_mid,
            moe_w.shared_w2,
            ds.shared_out,
            x_fp8=ds.shared_mid_q if moe_w.shared_w2.is_mxfp8 else None,
            x_sf=ds.shared_mid_sf if moe_w.shared_w2.is_mxfp8 else None,
            workspace=ws,
        )
        if self._stream_overlap:
            assert self._join_event is not None
            main_stream.wait_event(self._join_event)

        # Fused x = x + routed_out + shared_out; h_out = RMSNorm(x, mtp_norm)
        launch_triton(
            _mtp_post_add_norm_kernel,
            self._post_compiled,
            self._post_args,
            self._post_grid,
            num_warps=self._eh_norm_warps,
            **self._post_opts,
        )
        return ms.h_out
