# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""SM103 CUDA-graph-capturable NemoChonk decoder stack with shortcut-MoE side-stream overlap.

Implements all four NemoChonk block kinds (``M``, ``-``, ``ME``, ``*E``) for both
Nano (MXFP8 quantized dense projections, unbounded GDP decay, score-space router
bias) and Flash (pure BF16 dense projections, ``-20.0`` bounded GDP log-decay,
logit-space router bias) over a single shared caller-owned ``DecoderScratch``.

Hardware optimizations built into graph capture:
- Cross-block wide-residual fusion: each block's final stream write fuses with
  the next block's single/dual stream reads (and on the final block with
  ``wide_residual_readout`` + ``final_norm``).
- Projection packing: GDP ``[wq; wk; wv; wo_gate]`` and ``[w_decay; w_beta]``,
  Sparse MQA ``[wq; wk; wv]``, indexer ``[wk; weights_proj]``, and latent MoE
  ``[routed_expert_down_proj; gate]``.
- Shortcut-MoE side-stream overlap: on ``ME`` and ``*E`` blocks, the routed
  latent MoE path executes on an auxiliary CUDA stream concurrently with the
  mixer and post-mixer shared expert on the main stream, joined by CUDA events
  before the fused ``update + extra_update`` wide-residual write.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from flashinfer import mxfp8_quantize
from flashinfer.gemm import gemm_base, mm_bf16, mm_mxfp8
from triton.language.extra.cuda import libdevice

from hyperflare_recipes.components.gdp_sm103 import (
    PreparedFusedGdpDecode,
    PreparedGatedRmsNorm,
    PreparedGdpDecodePrep,
    PreparedGdpPrefillPrep,
    Sm103GdpDecodeMtp,
    Sm103GdpPrefill,
)
from hyperflare_recipes.components.sm103_fused_epilogue_gemm import (
    EPILOGUE_WORK_FLOATS,
    can_use_fused_clamped_relu2_gemm,
    can_use_fused_wide_res_gemm,
    run_bf16_gemm_clamped_relu2_into,
    run_bf16_gemm_wide_res_into,
    warmup_bf16_gemm_clamped_relu2,
    warmup_bf16_gemm_wide_res,
)
from hyperflare_recipes.components.sm103_indexer_prefill import Sm103PrefillIndexer
from hyperflare_recipes.components.sm103_mxfp4_csf import PreparedSm103Mxfp4CsfExpand
from hyperflare_recipes.components.sm103_sparse_mqa_prefill import PreparedSm103SparseMqaPrefill
from hyperflare_recipes.components.sm103_mxfp4_moe import (
    PreparedLatentMoEPrologue,
    Sm103Mxfp4ClampedRelu2Experts,
)
from hyperflare_recipes.components.sparse_mqa_sm103 import (
    PreparedFp8MqaAndIndexerPrep,
    PreparedFp8MqaKvWrite,
    PreparedFp8SparseMqa,
    Sm103NemochonkIndexer,
)
from hyperflare_recipes.components.wide_residual import (
    PreparedClampedReLU2,
    PreparedWideResidualStep,
    swizzled_mxfp8_scale_shape,
)
from ignition.preparation.triton import launch_triton, warmup_triton

from .config import ModelConfig, PAGE_TOKENS
from .linear_dispatch import (
    _cd_mxfp8_runner,
    _ll_mxfp8_runner,
    run_bf16_linear_into,
    run_linear_into,
)
from .pool import ContinuationPool
from .weights import BlockWeights, LatentMoEWeights, LinearWeight, ModelWeights


@triton.jit
def _rms_norm_kernel(
    x_ptr,
    w_ptr,
    out_ptr,
    x_stride,
    out_stride,
    eps,
    WIDTH: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    mask = cols < WIDTH
    x = tl.load(x_ptr + row * x_stride + cols, mask=mask, other=0.0).to(tl.float32)
    w = tl.load(w_ptr + cols, mask=mask, other=0.0)
    var = libdevice.div_rn(tl.sum(x * x, axis=0), tl.full([], WIDTH, tl.float32))
    out = (x * libdevice.rsqrt(var + eps) * w.to(tl.float32)).to(w.dtype)
    tl.store(out_ptr + row * out_stride + cols, out, mask=mask)


@triton.jit
def _layer_norm_kernel(
    x_ptr,
    w_ptr,
    b_ptr,
    out_ptr,
    x_stride,
    out_stride,
    eps,
    WIDTH: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    mask = cols < WIDTH
    x = tl.load(x_ptr + row * x_stride + cols, mask=mask, other=0.0).to(tl.float32)
    w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    b = tl.load(b_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    mean = libdevice.div_rn(tl.sum(x, axis=0), tl.full([], WIDTH, tl.float32))
    centered = tl.where(mask, x - mean, 0.0)
    var = libdevice.div_rn(tl.sum(centered * centered, axis=0), tl.full([], WIDTH, tl.float32))
    out = (centered * libdevice.rsqrt(var + eps) * w + b).to(out_ptr.dtype.element_ty)
    tl.store(out_ptr + row * out_stride + cols, out, mask=mask)


@triton.jit
def _rms_norm_mxfp8_kernel(
    x_ptr,
    w_ptr,
    out_ptr,
    q_ptr,
    scale_ptr,
    x_stride,
    out_stride,
    num_tokens,
    eps,
    WIDTH: tl.constexpr,
    BLOCK: tl.constexpr,
    STORE_BF16: tl.constexpr,
):
    """Fused RMSNorm + Blackwell 128x4 swizzled MXFP8 quantization (for MTP MXFP8 projections)."""
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    valid = row < num_tokens
    mask = (cols < WIDTH) & valid
    x = tl.load(x_ptr + row * x_stride + cols, mask=mask, other=0.0).to(tl.float32)
    w = tl.load(w_ptr + cols, mask=cols < WIDTH, other=0.0)
    var = libdevice.div_rn(tl.sum(x * x, axis=0), tl.full([], WIDTH, tl.float32))
    normed = (x * libdevice.rsqrt(var + eps) * w.to(tl.float32)).to(w.dtype)
    if STORE_BF16:
        tl.store(out_ptr + row * out_stride + cols, normed, mask=mask)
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


class PreparedRmsNorm:
    """Zero-allocation CUDA-graph RMSNorm with optional fused Blackwell 128x4 MXFP8 quantization."""

    def __init__(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        out: torch.Tensor,
        *,
        q_out: torch.Tensor | None = None,
        scale_out: torch.Tensor | None = None,
        store_bf16: bool = True,
        eps: float = 1e-5,
    ) -> None:
        rows, width = x.shape
        block = triton.next_power_of_2(width)
        self.num_warps = 4 if block <= 4096 else 8
        self._quant = q_out is not None and scale_out is not None
        if self._quant:
            pad_rows = ((rows + 127) // 128) * 128
            self.grid = (pad_rows, 1, 1)
            self.options = {"WIDTH": width, "BLOCK": block, "STORE_BF16": store_bf16}
            self._args = (
                x,
                weight,
                out,
                q_out,
                scale_out.view(-1),
                x.stride(0),
                out.stride(0),
                rows,
                float(eps),
            )
            self.compiled = warmup_triton(
                _rms_norm_mxfp8_kernel, self._args, self.grid, num_warps=self.num_warps, **self.options
            )
        else:
            self.grid = (rows, 1, 1)
            self.options = {"WIDTH": width, "BLOCK": block}
            self._args = (x, weight, out, x.stride(0), out.stride(0), float(eps))
            self.compiled = warmup_triton(
                _rms_norm_kernel, self._args, self.grid, num_warps=self.num_warps, **self.options
            )

    def __call__(self) -> None:
        kernel = _rms_norm_mxfp8_kernel if self._quant else _rms_norm_kernel
        launch_triton(kernel, self.compiled, self._args, self.grid, num_warps=self.num_warps, **self.options)


@triton.jit
def _layer_norm_mxfp8_kernel(
    x_ptr,
    w_ptr,
    b_ptr,
    out_ptr,
    q_ptr,
    scale_ptr,
    x_stride,
    out_stride,
    num_tokens,
    eps,
    WIDTH: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Fused LayerNorm + Blackwell 128x4 swizzled MXFP8 quantization (for MTP indexer q_in_ln)."""
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    valid = row < num_tokens
    mask = (cols < WIDTH) & valid
    x = tl.load(x_ptr + row * x_stride + cols, mask=mask, other=0.0).to(tl.float32)
    w = tl.load(w_ptr + cols, mask=cols < WIDTH, other=0.0).to(tl.float32)
    b = tl.load(b_ptr + cols, mask=cols < WIDTH, other=0.0).to(tl.float32)
    mean = libdevice.div_rn(tl.sum(x, axis=0), tl.full([], WIDTH, tl.float32))
    centered = tl.where(cols < WIDTH, x - mean, 0.0)
    var = libdevice.div_rn(tl.sum(centered * centered, axis=0), tl.full([], WIDTH, tl.float32))
    normed = (centered * libdevice.rsqrt(var + eps) * w + b).to(out_ptr.dtype.element_ty)
    tl.store(out_ptr + row * out_stride + cols, normed, mask=mask)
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


class PreparedLayerNorm:
    """Zero-allocation CUDA-graph LayerNorm with optional fused Blackwell 128x4 MXFP8 quant."""

    def __init__(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor,
        out: torch.Tensor,
        *,
        q_out: torch.Tensor | None = None,
        scale_out: torch.Tensor | None = None,
        eps: float = 1e-6,
    ) -> None:
        rows, width = x.shape
        block = triton.next_power_of_2(width)
        self.num_warps = 2 if block <= 256 else (4 if block <= 4096 else 8)
        self._quant = q_out is not None and scale_out is not None
        if self._quant:
            pad_rows = ((rows + 127) // 128) * 128
            self.grid = (pad_rows, 1, 1)
            self.options = {"WIDTH": width, "BLOCK": block}
            self._args = (
                x,
                weight,
                bias,
                out,
                q_out,
                scale_out.view(-1),
                x.stride(0),
                out.stride(0),
                rows,
                float(eps),
            )
            self.compiled = warmup_triton(
                _layer_norm_mxfp8_kernel, self._args, self.grid, num_warps=self.num_warps, **self.options
            )
        else:
            self.grid = (rows, 1, 1)
            self.options = {"WIDTH": width, "BLOCK": block}
            self._args = (x, weight, bias, out, x.stride(0), out.stride(0), float(eps))
            self.compiled = warmup_triton(
                _layer_norm_kernel, self._args, self.grid, num_warps=self.num_warps, **self.options
            )

    def __call__(self) -> None:
        kernel = _layer_norm_mxfp8_kernel if self._quant else _layer_norm_kernel
        launch_triton(kernel, self.compiled, self._args, self.grid, num_warps=self.num_warps, **self.options)


@dataclass
class DecoderScratch:
    """Reusable zero-allocation scratch arena shared across all NemoChonk blocks.

    Disjoint ``main`` and ``side`` buffers allow routed shortcut MoE to execute
    concurrently on an auxiliary stream with zero aliasing against the mixer and
    shared expert on the main stream.
    """

    streams_a: torch.Tensor
    streams_b: torch.Tensor
    mix_in: torch.Tensor
    mix_in_q: torch.Tensor | None
    mix_in_sf: torch.Tensor | None
    shortcut_in: torch.Tensor
    ffn_in: torch.Tensor
    ffn_in_q: torch.Tensor | None
    ffn_in_sf: torch.Tensor | None
    mix_out: torch.Tensor
    shared_mid: torch.Tensor
    shared_mid_q: torch.Tensor | None
    shared_mid_sf: torch.Tensor | None
    shared_out: torch.Tensor
    dense_mid: torch.Tensor
    dense_mid_q: torch.Tensor | None
    dense_mid_sf: torch.Tensor | None
    # GDP main-stream scratch (single fused [Q+K+V+Gate+Decay+Beta] projection output)
    gdp_in_proj: torch.Tensor
    gdp_q: torch.Tensor
    gdp_k: torch.Tensor
    gdp_v: torch.Tensor
    gdp_beta_u: torch.Tensor
    gdp_raw_out: torch.Tensor
    gdp_norm_out: torch.Tensor
    # Sparse MQA + DSA indexer main-stream scratch
    mqa_qkv: torch.Tensor
    mqa_attn_out: torch.Tensor
    mqa_partial: torch.Tensor | None
    mqa_partial_lse: torch.Tensor | None
    idx_q_in: torch.Tensor
    idx_q_proj: torch.Tensor
    idx_wk_w: torch.Tensor
    idx_k_norm: torch.Tensor
    idx_selected: torch.Tensor
    # Routed MoE side-stream scratch (disjoint from main stream)
    moe_packed: torch.Tensor
    moe_q: torch.Tensor
    moe_sf: torch.Tensor
    moe_topk_ids: torch.Tensor
    moe_topk_w: torch.Tensor
    moe_active_ids: torch.Tensor
    moe_active_count: torch.Tensor
    moe_normed: torch.Tensor
    routed_out: torch.Tensor
    # Output readout and disjoint FlashInfer GEMM / indexer / MoE / GDP workspaces
    final_hidden: torch.Tensor
    gemm_workspace: torch.Tensor
    side_gemm_workspace: torch.Tensor
    idx_logits: torch.Tensor | None = None
    idx_topk_workspace: torch.Tensor | None = None
    moe_scratch: object | None = None
    gdp_prefill_workspace_box: list[torch.Tensor | None] | None = None
    gdp_log_decay: torch.Tensor | None = None
    idx_q_fp8: torch.Tensor | None = None
    idx_weights_fp32: torch.Tensor | None = None
    idx_row_lengths: torch.Tensor | None = None
    # Packed BF16 [Q; K; V; idx_k; idx_w] output buffer (Flash) and fused MXFP8 quant buffers (Nano)
    mqa_qkv_packed: torch.Tensor | None = None
    mqa_attn_out_q: torch.Tensor | None = None
    mqa_attn_out_sf: torch.Tensor | None = None
    idx_q_in_q: torch.Tensor | None = None
    idx_q_in_sf: torch.Tensor | None = None
    # Compact per-layer GDP read-only verify tuples (enabling verification_rows=0)
    gdp_verify_raw_qkv: torch.Tensor | None = None
    gdp_verify_decay: torch.Tensor | None = None
    gdp_verify_beta: torch.Tensor | None = None
    # Contiguous [rows, 4 * H_v] BF16 decay+beta buffer when GDP in_proj is MXFP8-split
    gdp_in_db: torch.Tensor | None = None
    # Fused inline MXFP8 output buffers for GDP gated RMSNorm -> MXFP8 wo
    gdp_norm_out_q: torch.Tensor | None = None
    gdp_norm_out_sf: torch.Tensor | None = None

    def zeroable_tensors(self) -> tuple[torch.Tensor, ...]:
        """Return mutable scratch tensors safe for ``export_zero_ranges`` (excluding persistent constants)."""
        skip = {"moe_scratch", "idx_topk_workspace", "gdp_prefill_workspace_box"}
        out: list[torch.Tensor] = []
        for field_name in self.__dataclass_fields__:
            if field_name in skip:
                continue
            val = getattr(self, field_name)
            if isinstance(val, torch.Tensor):
                out.append(val)
        return tuple(out)

    @classmethod
    def allocate(
        cls,
        config: ModelConfig,
        rows: int,
        device: torch.device,
        *,
        decode_batch: int = 1,
        decode_steps: int = 1,
        is_prefill: bool = False,
        gemm_workspace: torch.Tensor | None = None,
        side_gemm_workspace: torch.Tensor | None = None,
        idx_logits: torch.Tensor | None = None,
        idx_topk_workspace: torch.Tensor | None = None,
        moe_scratch: object | None = None,
        gdp_prefill_workspace_box: list[torch.Tensor | None] | None = None,
        gdp_log_decay: torch.Tensor | None = None,
    ) -> DecoderScratch:
        dim = config.dim
        inter = config.expert_hidden_dim
        latent = config.expert_latent_dim
        conv_dim = config.conv_dim
        gate_dim = config.gdp_n_v_heads * config.gdp_v_head_dim
        q_dim = config.n_heads * config.head_dim
        mxfp8 = config.has_mxfp8_dense

        def opt_q(w: int) -> tuple[torch.Tensor | None, torch.Tensor | None]:
            if not mxfp8:
                return None, None
            return (
                torch.empty((rows, w), dtype=torch.float8_e4m3fn, device=device),
                torch.empty(swizzled_mxfp8_scale_shape(rows, w), dtype=torch.uint8, device=device),
            )

        mix_in_q, mix_in_sf = opt_q(dim)
        ffn_in_q, ffn_in_sf = opt_q(dim)
        shared_mid_q, shared_mid_sf = opt_q(inter)
        dense_mid_q, dense_mid_sf = opt_q(config.hidden_dim)

        if is_prefill:
            gdp_q = torch.empty((rows, config.gdp_n_qk_heads, 128), dtype=torch.bfloat16, device=device)
            gdp_k = torch.empty((rows, 3, config.gdp_n_qk_heads, 128), dtype=torch.bfloat16, device=device)
            gdp_v = torch.empty((rows, 3, config.gdp_n_v_heads, 64), dtype=torch.bfloat16, device=device)
            gdp_beta_u = torch.empty((rows, 3, config.gdp_n_v_heads), dtype=torch.float32, device=device)
            gdp_raw_out = torch.empty((rows, config.gdp_n_v_heads, 64), dtype=torch.bfloat16, device=device)
        else:
            gdp_q = torch.empty(
                (decode_batch, decode_steps, config.gdp_n_qk_heads, 128), dtype=torch.bfloat16, device=device
            )
            gdp_k = torch.empty(
                (decode_batch, decode_steps, 3, config.gdp_n_qk_heads, 128), dtype=torch.bfloat16, device=device
            )
            gdp_v = torch.empty(
                (decode_batch, decode_steps, 3, config.gdp_n_v_heads, 64), dtype=torch.bfloat16, device=device
            )
            gdp_beta_u = torch.empty(
                (decode_batch, decode_steps, 3, config.gdp_n_v_heads), dtype=torch.bfloat16, device=device
            )
            gdp_raw_out = torch.empty(
                (decode_batch, decode_steps, config.gdp_n_v_heads, 64), dtype=torch.bfloat16, device=device
            )

        from hyperflare_recipes.components.sparse_mqa_sm103 import mqa_splits_for

        splits = mqa_splits_for(rows)
        mqa_partial = (
            torch.empty((splits * rows, config.n_heads, 256), dtype=torch.float32, device=device)
            if splits > 1
            else None
        )
        mqa_partial_lse = (
            torch.empty((splits * rows, config.n_heads), dtype=torch.float32, device=device)
            if splits > 1
            else None
        )

        return cls(
            streams_a=torch.empty((rows, 3 * dim), dtype=torch.bfloat16, device=device),
            streams_b=torch.empty((rows, 3 * dim), dtype=torch.bfloat16, device=device),
            mix_in=torch.empty((rows, dim), dtype=torch.bfloat16, device=device),
            mix_in_q=mix_in_q,
            mix_in_sf=mix_in_sf,
            shortcut_in=torch.empty((rows, dim), dtype=torch.bfloat16, device=device),
            ffn_in=torch.empty((rows, dim), dtype=torch.bfloat16, device=device),
            ffn_in_q=ffn_in_q,
            ffn_in_sf=ffn_in_sf,
            mix_out=torch.empty((rows, dim), dtype=torch.bfloat16, device=device),
            shared_mid=torch.empty((rows, inter), dtype=torch.bfloat16, device=device),
            shared_mid_q=shared_mid_q,
            shared_mid_sf=shared_mid_sf,
            shared_out=torch.empty((rows, dim), dtype=torch.bfloat16, device=device),
            dense_mid=torch.empty((rows, config.hidden_dim), dtype=torch.bfloat16, device=device),
            dense_mid_q=dense_mid_q,
            dense_mid_sf=dense_mid_sf,
            gdp_in_proj=torch.empty(
                (rows, conv_dim + gate_dim + 4 * config.gdp_n_v_heads), dtype=torch.bfloat16, device=device
            ),
            gdp_in_db=(
                torch.empty((rows, 4 * config.gdp_n_v_heads), dtype=torch.bfloat16, device=device)
                if mxfp8
                else None
            ),
            gdp_q=gdp_q,
            gdp_k=gdp_k,
            gdp_v=gdp_v,
            gdp_beta_u=gdp_beta_u,
            gdp_raw_out=gdp_raw_out,
            gdp_norm_out=torch.empty((rows, gate_dim), dtype=torch.bfloat16, device=device),
            gdp_norm_out_q=(
                torch.empty((rows, gate_dim), dtype=torch.float8_e4m3fn, device=device)
                if mxfp8
                else None
            ),
            gdp_norm_out_sf=(
                torch.empty(swizzled_mxfp8_scale_shape(rows, gate_dim), dtype=torch.uint8, device=device)
                if mxfp8
                else None
            ),
            mqa_qkv=torch.empty((rows, q_dim + 512), dtype=torch.bfloat16, device=device),
            mqa_attn_out=torch.empty((rows, config.n_heads, 256), dtype=torch.bfloat16, device=device),
            mqa_partial=mqa_partial,
            mqa_partial_lse=mqa_partial_lse,
            idx_q_in=torch.empty((rows, dim), dtype=torch.bfloat16, device=device),
            idx_q_proj=torch.empty((rows, config.dsa_n_heads * 128), dtype=torch.bfloat16, device=device),
            idx_wk_w=torch.empty((rows, 128 + config.dsa_n_heads), dtype=torch.bfloat16, device=device),
            idx_k_norm=torch.empty((rows, 128), dtype=torch.bfloat16, device=device),
            idx_selected=torch.empty((rows, config.dsa_topk), dtype=torch.int32, device=device),
            moe_packed=torch.empty((rows, latent + config.num_experts), dtype=torch.bfloat16, device=device),
            moe_q=torch.empty((rows, latent), dtype=torch.float8_e4m3fn, device=device),
            moe_sf=torch.empty((rows, latent // 32), dtype=torch.uint8, device=device),
            moe_topk_ids=torch.empty((rows, config.num_experts_per_tok), dtype=torch.int32, device=device),
            moe_topk_w=torch.empty((rows, config.num_experts_per_tok), dtype=torch.float32, device=device),
            moe_active_ids=torch.empty(config.num_experts, dtype=torch.int32, device=device),
            moe_active_count=torch.empty(1, dtype=torch.int32, device=device),
            moe_normed=torch.empty((rows, latent), dtype=torch.bfloat16, device=device),
            routed_out=torch.empty((rows, dim), dtype=torch.bfloat16, device=device),
            final_hidden=torch.empty((rows, dim), dtype=torch.bfloat16, device=device),
            gemm_workspace=(
                torch.empty(gemm_base.DEFAULT_WORKSPACE_SIZE, dtype=torch.uint8, device=device)
                if gemm_workspace is None
                else gemm_workspace
            ),
            side_gemm_workspace=(
                torch.empty(gemm_base.DEFAULT_WORKSPACE_SIZE, dtype=torch.uint8, device=device)
                if side_gemm_workspace is None
                else side_gemm_workspace
            ),
            idx_logits=idx_logits,
            idx_topk_workspace=idx_topk_workspace,
            moe_scratch=moe_scratch,
            gdp_prefill_workspace_box=gdp_prefill_workspace_box,
            gdp_log_decay=(
                gdp_log_decay
                if gdp_log_decay is not None
                else (
                    torch.empty((rows, config.gdp_n_v_heads), dtype=torch.float32, device=device)
                    if is_prefill and config.gdp_decay_lower_bound is not None
                    else None
                )
            ),
            mqa_qkv_packed=(
                torch.empty(
                    (rows, ((q_dim + 512 + 128 + config.dsa_n_heads + 15) // 16) * 16),
                    dtype=torch.bfloat16,
                    device=device,
                )
                if not mxfp8
                else None
            ),
            mqa_attn_out_q=(
                torch.empty((rows, q_dim), dtype=torch.float8_e4m3fn, device=device)
                if mxfp8
                else None
            ),
            mqa_attn_out_sf=(
                torch.empty(swizzled_mxfp8_scale_shape(rows, q_dim), dtype=torch.uint8, device=device)
                if mxfp8
                else None
            ),
            idx_q_in_q=(
                torch.empty((rows, dim), dtype=torch.float8_e4m3fn, device=device)
                if mxfp8
                else None
            ),
            idx_q_in_sf=(
                torch.empty(swizzled_mxfp8_scale_shape(rows, dim), dtype=torch.uint8, device=device)
                if mxfp8
                else None
            ),
        )


@dataclass(frozen=True)
class StepMetadata:
    """Caller-owned CUDA metadata buffers bound into a prepared NemoChonk decoder graph."""

    slot_mapping: torch.Tensor  # int32 [rows]
    block_table: torch.Tensor  # int32 [batch, max_pages]
    requests: torch.Tensor  # int32 [rows] (negative for padding rows)
    positions: torch.Tensor  # int32 [rows]
    seq_lens: torch.Tensor  # int32 [batch]
    # GDP state indexing
    gdp_init_indices: torch.Tensor  # int32 [batch]
    gdp_out_indices: torch.Tensor | None = None  # int32 [batch]
    gdp_step_indices: torch.Tensor | None = None  # int32 [batch, steps] for MTP rollback
    gdp_cu_seqlens: torch.Tensor | None = None  # int32 [batch + 1] (prefill only)
    gdp_has_initial_state: torch.Tensor | None = None  # bool [batch] (prefill only)
    is_padding: torch.Tensor | None = None  # bool [rows]


class _PreparedLatentMoE:
    """Prepared 512-expert MXFP4-CSF routed MoE (supports inline CuTe-DSL CSF or CUDA expander)."""

    def __init__(
        self,
        moe_w: LatentMoEWeights,
        weights: ModelWeights,
        scratch: DecoderScratch,
        is_padding: torch.Tensor | None,
        *,
        use_inline_csf: bool = True,
        use_fused_finalize: bool = True,
    ) -> None:
        cfg = weights.config
        rows = scratch.shortcut_in.shape[0]
        self.moe_w = moe_w
        self.scratch = scratch
        self.prologue = PreparedLatentMoEPrologue(
            scratch.moe_packed,
            moe_w.router_biases,
            scratch.moe_q,
            scratch.moe_sf,
            scratch.moe_topk_ids,
            scratch.moe_topk_w,
            latent_dim=cfg.expert_latent_dim,
            num_experts=cfg.num_experts,
            top_k=cfg.num_experts_per_tok,
            routed_scale=cfg.routed_scale,
            bias_space=cfg.router_bias_space,
            norm_weight=None,
            is_padding=is_padding,
        )
        self.post_norm = PreparedRmsNorm(
            scratch.moe_normed, moe_w.routed_expert_norm, scratch.moe_normed, eps=cfg.norm_eps
        )
        self.inline_experts = None
        self.csf_expand = None
        self.dense_experts = None

        if weights.scale_compression == "csf":
            assert moe_w.w1_csf is not None and moe_w.w2_csf is not None
            if use_inline_csf:
                try:
                    from hyperflare_recipes.components.sm103_mxfp4_csf_moe_kernel import (
                        Sm103InlineCsfMxfp4Experts,
                    )

                    # Measured GB300 (152 SMs) optimal FC2 split-K & async-memset schedule:
                    # split_k=2 fills 120/152 SMs on Nano M=1 and balances M=4/6 waves;
                    # sync memset at M=1 keeps the FC1->FC2 PDL chain uninterrupted.
                    fc2_split_k = (
                        2
                        if use_fused_finalize
                        and (
                            (cfg.expert_latent_dim <= 768 and rows in (1, 6, 8))
                            or (cfg.expert_latent_dim >= 1536 and rows in (4, 6, 8))
                        )
                        else 1
                    )
                    self.inline_experts = Sm103InlineCsfMxfp4Experts(
                        moe_w.w1_weight,
                        moe_w.w1_csf,
                        moe_w.w2_weight,
                        moe_w.w2_csf,
                        num_experts=cfg.num_experts,
                        top_k=cfg.num_experts_per_tok,
                        max_num_tokens=rows,
                        clamp_scale=cfg.clamp_scale,
                        use_fused_finalize=use_fused_finalize,
                        enable_pdl=True,
                        fc2_split_k=fc2_split_k,
                        use_async_memset=rows > 1,
                        scratch=scratch.moe_scratch,
                        post_norm_weight=moe_w.routed_expert_norm,
                        post_norm_eps=cfg.norm_eps,
                    )
                except ImportError:
                    self.inline_experts = None

            if self.inline_experts is None:
                assert weights.shared_w1_scale_phys is not None and weights.shared_w1_scale_view is not None
                assert weights.shared_w2_scale_phys is not None and weights.shared_w2_scale_view is not None
                self.csf_expand = PreparedSm103Mxfp4CsfExpand(
                    scratch.moe_topk_ids,
                    moe_w.w1_csf,
                    moe_w.w2_csf,
                    weights.shared_w1_scale_phys,
                    weights.shared_w2_scale_phys,
                    active_ids_scratch=scratch.moe_active_ids,
                    active_count_scratch=scratch.moe_active_count,
                    num_ctas=608,
                )
                self.dense_experts = Sm103Mxfp4ClampedRelu2Experts(
                    moe_w.w1_weight,
                    weights.shared_w1_scale_view,
                    moe_w.w2_weight,
                    weights.shared_w2_scale_view,
                    num_experts=cfg.num_experts,
                    top_k=cfg.num_experts_per_tok,
                    max_num_tokens=rows,
                    clamp_scale=cfg.clamp_scale,
                    use_fused_finalize=use_fused_finalize,
                )
        else:
            assert moe_w.w1_scale_mma is not None and moe_w.w2_scale_mma is not None
            self.dense_experts = Sm103Mxfp4ClampedRelu2Experts(
                moe_w.w1_weight,
                moe_w.w1_scale_mma,
                moe_w.w2_weight,
                moe_w.w2_scale_mma,
                num_experts=cfg.num_experts,
                top_k=cfg.num_experts_per_tok,
                max_num_tokens=rows,
                clamp_scale=cfg.clamp_scale,
                use_fused_finalize=use_fused_finalize,
            )

    def __call__(self, shortcut_input: torch.Tensor, *, workspace: torch.Tensor | None = None) -> None:
        s = self.scratch
        ws = s.side_gemm_workspace if workspace is None else workspace
        run_linear_into(shortcut_input, self.moe_w.down_gate, s.moe_packed, workspace=ws)
        self.prologue()
        if self.inline_experts is not None:
            # post_norm_weight (routed_expert_norm) is applied inside run_mxfp8 (fused into
            # low-M finalize, prefill moe_unpermute_rmsnorm, or PDL rmsnorm_bf16_inplace).
            self.inline_experts.run_mxfp8(
                s.moe_q, s.moe_sf, s.moe_topk_ids, s.moe_topk_w, out=s.moe_normed
            )
        else:
            if self.csf_expand is not None:
                self.csf_expand()
            assert self.dense_experts is not None
            routed_lat = self.dense_experts.run_mxfp8(s.moe_q, s.moe_sf, s.moe_topk_ids, s.moe_topk_w)
            s.moe_normed.copy_(routed_lat)
            self.post_norm()
        run_linear_into(s.moe_normed, self.moe_w.routed_expert_up_proj, s.routed_out, workspace=ws)


class PreparedNemoChonkDecoder:
    """Prepared CUDA-graph-capturable NemoChonk trunk decoder (prefill, decode, or MTP verify)."""

    def __init__(
        self,
        weights: ModelWeights,
        pool: ContinuationPool,
        scratch: DecoderScratch,
        metadata: StepMetadata,
        *,
        is_prefill: bool,
        batch_size: int = 1,
        steps_per_req: int = 1,
        max_seq_len: int = 8192,
        stream_overlap: bool = True,
        side_stream: torch.cuda.Stream | None = None,
        use_inline_csf: bool = True,
        use_fused_finalize: bool = True,
        entry_embeddings: torch.Tensor | None = None,
    ) -> None:
        self.weights = weights
        self.config = weights.config
        self.pool = pool
        self.scratch = scratch
        self.metadata = metadata
        self.is_prefill = is_prefill
        self.batch_size = batch_size
        self.steps_per_req = steps_per_req
        self.stream_overlap = stream_overlap
        self.side_stream = (
            (side_stream if side_stream is not None else torch.cuda.Stream(device=scratch.streams_a.device))
            if stream_overlap
            else None
        )
        self.fork_event = torch.cuda.Event() if stream_overlap else None
        self.join_event = torch.cuda.Event() if stream_overlap else None
        self._entry_embeddings = entry_embeddings

        cfg = weights.config
        rows = scratch.streams_a.shape[0]
        dim = cfg.dim
        conv_dim = cfg.conv_dim
        gate_dim = cfg.gdp_n_v_heads * cfg.gdp_v_head_dim
        q_dim = cfg.n_heads * cfg.head_dim

        # Ping-pong streams_a / streams_b across wide-residual writes so no step aliases in-place.
        cur_s = scratch.streams_a
        nxt_s = scratch.streams_b

        def flip() -> tuple[torch.Tensor, torch.Tensor]:
            nonlocal cur_s, nxt_s
            cur_s, nxt_s = nxt_s, cur_s
            return cur_s, nxt_s

        def _block_entry_reads(blk: BlockWeights):
            if blk.spec.is_dense_ffn:
                assert blk.dense_ffn is not None
                return dict(
                    read_logit1=blk.dense_ffn.connection.read_logit,
                    weight1=blk.dense_ffn.norm,
                    out1=scratch.ffn_in,
                    q1=scratch.ffn_in_q if blk.dense_ffn.w1.is_mxfp8 else None,
                    scale1=scratch.ffn_in_sf if blk.dense_ffn.w1.is_mxfp8 else None,
                )
            conn = blk.gdp.connection if blk.gdp is not None else blk.attention.connection
            norm = blk.gdp.norm if blk.gdp is not None else blk.attention.norm
            quant1 = (blk.attention is not None and blk.attention.wqkv.is_mxfp8) or (
                blk.gdp is not None and blk.gdp.in_proj.is_mxfp8
            )
            reads = dict(
                read_logit1=conn.read_logit,
                weight1=norm,
                out1=scratch.mix_in,
                q1=scratch.mix_in_q if quant1 else None,
                scale1=scratch.mix_in_sf if quant1 else None,
            )
            if blk.attention is not None:
                attn_w = blk.attention
                reads.update(
                    ln1_weight=attn_w.indexer_q_input_norm_w,
                    ln1_bias=attn_w.indexer_q_input_norm_b,
                    ln1_out=scratch.idx_q_in,
                    ln1_q_out=scratch.idx_q_in_q if attn_w.indexer_wq_b.is_mxfp8 else None,
                    ln1_scale_out=scratch.idx_q_in_sf if attn_w.indexer_wq_b.is_mxfp8 else None,
                    ln1_eps=cfg.dsa_norm_eps,
                )
            if blk.moe is not None:
                reads.update(
                    read_logit2=blk.moe.shortcut_read_logit,
                    weight2=blk.moe.shortcut_pre_norm,
                    out2=scratch.shortcut_in,
                )
            return reads

        # Initial wide-residual read for block 0 (optionally fused with 3-stream embedding broadcast).
        self._fused_entry_read = None
        if entry_embeddings is not None:
            self._fused_entry_read = PreparedWideResidualStep(
                cur_s,
                num_streams=cfg.num_residual_streams,
                hidden_size=dim,
                max_forget=cfg.wide_residual_max_forget,
                new_streams=cur_s,
                init_from_embeddings=entry_embeddings,
                eps1=cfg.norm_eps,
                eps2=cfg.norm_eps,
                **_block_entry_reads(weights.blocks[0]),
            )
        self.entry_read = PreparedWideResidualStep(
            cur_s,
            num_streams=cfg.num_residual_streams,
            hidden_size=dim,
            max_forget=cfg.wide_residual_max_forget,
            eps1=cfg.norm_eps,
            eps2=cfg.norm_eps,
            **_block_entry_reads(weights.blocks[0]),
        )

        # Share a single bounded indexer logits buffer across all attention layers in this decoder.
        idx_next_n = rows if is_prefill else steps_per_req
        idx_batch = 1 if is_prefill else batch_size
        idx_tile_n, _ = Sm103NemochonkIndexer.tile_rows_for(
            idx_batch, idx_next_n, cfg.dsa_n_heads, max_seq_len
        )
        shared_idx_logits = scratch.idx_logits
        if shared_idx_logits is None:
            shared_idx_logits = torch.empty(
                (idx_batch * idx_tile_n, max_seq_len), dtype=torch.float32, device=scratch.streams_a.device
            )
        self._shared_idx_logits = shared_idx_logits
        if scratch.idx_topk_workspace is None:
            from flashinfer.topk_varlen.kernels.gvr2_topk_host import workspace_bytes
            from ignition.preparation.persistent import persistent_zeros

            shared_topk_ws = persistent_zeros(
                (workspace_bytes(),), dtype=torch.uint8, device=scratch.streams_a.device
            )
        else:
            shared_topk_ws = scratch.idx_topk_workspace
        self._shared_topk_ws = shared_topk_ws

        # For large prefill chunks (rows >= 1024), deterministic unfused finalize + fused post-RMSNorm
        # eliminates BF16 atomic contention (2.87x faster on Flash M=8192).
        moe_use_fused_finalize = (
            False
            if is_prefill
            and rows >= 1024
            and use_inline_csf
            and weights.scale_compression == "csf"
            and (scratch.moe_scratch is None or getattr(scratch.moe_scratch, "gemm2_unfused", None) is not None)
            else use_fused_finalize
        )

        # Share one InlineCsfMoeScratch and one cuDNN GDP prefill workspace across all blocks in this decoder.
        if use_inline_csf and weights.scale_compression == "csf" and scratch.moe_scratch is None:
            from hyperflare_recipes.components.sm103_mxfp4_csf_moe_kernel import InlineCsfMoeScratch

            self._owned_moe_scratch = InlineCsfMoeScratch(
                num_experts=cfg.num_experts,
                num_local_experts=cfg.num_experts,
                top_k=cfg.num_experts_per_tok,
                hidden_size=cfg.expert_latent_dim,
                intermediate_size=cfg.expert_hidden_dim,
                max_num_tokens=rows,
                clamp_scale=cfg.clamp_scale,
                device=scratch.streams_a.device,
                use_fused_finalize=moe_use_fused_finalize,
            )
            scratch.moe_scratch = self._owned_moe_scratch
        else:
            self._owned_moe_scratch = None
        gdp_ws_box = (
            scratch.gdp_prefill_workspace_box
            if scratch.gdp_prefill_workspace_box is not None
            else ([None] if is_prefill else None)
        )
        self._gdp_ws_box = gdp_ws_box

        # Build per-block prepared operators in order.
        dev = scratch.streams_a.device
        dev_idx = dev.index or 0
        major, _ = torch.cuda.get_device_capability(dev_idx)
        is_sm10x_low_m = (
            major >= 10
            and not is_prefill
            and 1 <= rows <= 8
            and scratch.streams_a.dtype == torch.bfloat16
        )
        self._epilogue_work_f32: torch.Tensor | None = None
        if is_sm10x_low_m and cfg.num_residual_streams == 3:
            from ignition.preparation.persistent import persistent_zeros

            self._epilogue_work_f32 = persistent_zeros(
                (EPILOGUE_WORK_FLOATS,), dtype=torch.float32, device=dev
            )

        def _make_fused_wide_res(
            x_tensor: torch.Tensor,
            weight_lw: LinearWeight,
            streams_in: torch.Tensor,
            streams_out: torch.Tensor,
            write_logit: torch.Tensor,
            retention_logit: torch.Tensor,
            reads: dict,
            mix1_buf: torch.Tensor,
            mix2_buf: torch.Tensor | None,
        ):
            if (
                self._epilogue_work_f32 is None
                or weight_lw.is_mxfp8
                or weight_lw.weight.dtype != torch.bfloat16
                or x_tensor.dtype != torch.bfloat16
                or reads.get("q1") is not None
                or reads.get("q2") is not None
                or reads.get("ln1_q_out") is not None
                or reads.get("read_logit1") is None
                or reads.get("weight1") is None
                or reads.get("out1") is None
            ):
                return None
            k_in = int(weight_lw.weight.shape[1])
            if int(weight_lw.weight.shape[0]) != dim or not can_use_fused_wide_res_gemm(rows, dim, k_in):
                return None
            has_read2 = (
                reads.get("read_logit2") is not None
                and reads.get("weight2") is not None
                and reads.get("out2") is not None
            )
            if has_read2 and mix2_buf is None:
                return None
            has_ln1 = reads.get("ln1_weight") is not None and reads.get("ln1_out") is not None
            ln1_has_bias = has_ln1 and reads.get("ln1_bias") is not None
            ln1_eps = float(reads.get("ln1_eps", cfg.dsa_norm_eps))
            warmup_bf16_gemm_wide_res(
                rows,
                dim,
                k_in,
                device_index=dev_idx,
                has_extra=False,
                has_read2=has_read2,
                has_ln1=has_ln1,
                ln1_has_bias=ln1_has_bias,
                max_forget=cfg.wide_residual_max_forget,
                eps1=cfg.norm_eps,
                eps2=cfg.norm_eps,
                ln1_eps=ln1_eps,
            )
            work_f32 = self._epilogue_work_f32
            w_t = weight_lw.weight
            r1_l = reads["read_logit1"]
            w1_t = reads["weight1"]
            o1_t = reads["out1"]
            r2_l = reads.get("read_logit2")
            w2_t = reads.get("weight2")
            o2_t = reads.get("out2")
            ln1_w = reads.get("ln1_weight")
            ln1_b = reads.get("ln1_bias")
            ln1_o = reads.get("ln1_out")

            def _run() -> None:
                run_bf16_gemm_wide_res_into(
                    x_tensor,
                    w_t,
                    streams_in,
                    streams_out,
                    write_logit,
                    retention_logit,
                    r1_l,
                    w1_t,
                    o1_t,
                    mix1_buf,
                    work_f32,
                    read_logit2=r2_l,
                    weight2=w2_t,
                    out2=o2_t,
                    mix2_buf=mix2_buf,
                    ln1_weight=ln1_w,
                    ln1_bias=ln1_b,
                    ln1_out=ln1_o,
                    max_forget=cfg.wide_residual_max_forget,
                    eps1=cfg.norm_eps,
                    eps2=cfg.norm_eps,
                    ln1_eps=ln1_eps,
                )

            return _run

        self._block_ops: list[dict] = []
        n_blocks = len(weights.blocks)
        gdp_layer_idx = 0
        shared_idx_schedule: object | None = None
        use_prefill_indexer = bool(
            is_prefill
            and Sm103PrefillIndexer.supports(1, rows, cfg.dsa_topk, cfg.dsa_n_heads, PAGE_TOKENS)
        )
        self.uses_read_only_gdp_verify = bool(
            (not is_prefill) and steps_per_req > 1 and scratch.gdp_verify_raw_qkv is not None
        )
        for bi, blk in enumerate(weights.blocks):
            is_last = bi == n_blocks - 1
            next_reads = (
                dict(
                    read_logit1=weights.readout_logit,
                    weight1=weights.final_norm,
                    out1=scratch.final_hidden,
                )
                if is_last
                else _block_entry_reads(weights.blocks[bi + 1])
            )

            if blk.spec.is_dense_ffn:
                assert blk.dense_ffn is not None
                fuse_w1_act = False
                if (
                    is_sm10x_low_m
                    and not blk.dense_ffn.w1.is_mxfp8
                    and not blk.dense_ffn.w2.is_mxfp8
                    and can_use_fused_clamped_relu2_gemm(
                        rows, int(blk.dense_ffn.w1.weight.shape[0]), int(blk.dense_ffn.w1.weight.shape[1])
                    )
                ):
                    warmup_bf16_gemm_clamped_relu2(
                        rows,
                        int(blk.dense_ffn.w1.weight.shape[0]),
                        int(blk.dense_ffn.w1.weight.shape[1]),
                        device_index=dev_idx,
                        clamp_scale=cfg.clamp_scale,
                    )
                    fuse_w1_act = True
                act = PreparedClampedReLU2(
                    scratch.dense_mid,
                    clamp_scale=cfg.clamp_scale,
                    out=None if blk.dense_ffn.w2.is_mxfp8 else scratch.dense_mid,
                    q_out=scratch.dense_mid_q if blk.dense_ffn.w2.is_mxfp8 else None,
                    scale_out=scratch.dense_mid_sf if blk.dense_ffn.w2.is_mxfp8 else None,
                )
                fused_w2_post = (
                    _make_fused_wide_res(
                        scratch.dense_mid,
                        blk.dense_ffn.w2,
                        cur_s,
                        nxt_s,
                        blk.dense_ffn.connection.write_logit,
                        blk.dense_ffn.connection.retention_logit,
                        next_reads,
                        scratch.mix_out,
                        scratch.shared_out,
                    )
                    if rows <= 4
                    else None
                )
                post_step = PreparedWideResidualStep(
                    cur_s,
                    num_streams=cfg.num_residual_streams,
                    hidden_size=dim,
                    max_forget=cfg.wide_residual_max_forget,
                    new_streams=nxt_s,
                    update=scratch.mix_out,
                    write_logit=blk.dense_ffn.connection.write_logit,
                    retention_logit=blk.dense_ffn.connection.retention_logit,
                    eps1=cfg.norm_eps,
                    eps2=cfg.norm_eps,
                    **next_reads,
                )
                flip()
                self._block_ops.append(
                    {
                        "kind": "-",
                        "weights": blk.dense_ffn,
                        "fuse_w1_act": fuse_w1_act,
                        "act": act,
                        "fused_w2_post": fused_w2_post,
                        "post_step": post_step,
                    }
                )
                continue

            # Mixer preparation (GDP or Sparse MQA)
            if blk.gdp is not None:
                gdp_w = blk.gdp
                gstate = pool.gdp_state(blk.spec.checkpoint_index)
                split_gdp_in = gdp_w.in_proj_db is not None
                if split_gdp_in:
                    if scratch.gdp_in_db is None:
                        raise ValueError("Split MXFP8 GDP in_proj requires DecoderScratch.gdp_in_db")
                    gdp_main_cols = conv_dim + gate_dim
                    gdp_main_buf = scratch.gdp_in_proj.reshape(-1)[: rows * gdp_main_cols].view(
                        rows, gdp_main_cols
                    )
                    qkv_slice = gdp_main_buf[:, :conv_dim]
                    gate_slice = gdp_main_buf[:, conv_dim:]
                    decay_slice = scratch.gdp_in_db[:, : cfg.gdp_n_v_heads]
                    beta_raw = scratch.gdp_in_db[:, cfg.gdp_n_v_heads :]
                else:
                    gdp_main_buf = scratch.gdp_in_proj
                    qkv_slice = scratch.gdp_in_proj[:, :conv_dim]
                    gate_slice = scratch.gdp_in_proj[:, conv_dim : conv_dim + gate_dim]
                    decay_start = conv_dim + gate_dim
                    decay_slice = scratch.gdp_in_proj[:, decay_start : decay_start + cfg.gdp_n_v_heads]
                    beta_raw = scratch.gdp_in_proj[:, decay_start + cfg.gdp_n_v_heads :]
                gdp_wo_mxfp8 = (
                    gdp_w.wo.is_mxfp8
                    and scratch.gdp_norm_out_q is not None
                    and scratch.gdp_norm_out_sf is not None
                )
                if is_prefill:
                    assert metadata.gdp_cu_seqlens is not None
                    has_lb = cfg.gdp_decay_lower_bound is not None
                    gdp_prep = PreparedGdpPrefillPrep(
                        qkv_slice,
                        gdp_w.conv_weight,
                        gstate.convolution,
                        metadata.gdp_cu_seqlens,
                        metadata.gdp_init_indices,
                        scratch.gdp_q,
                        scratch.gdp_k,
                        scratch.gdp_v,
                        has_initial_state=metadata.gdp_has_initial_state,
                        beta_in=beta_raw,
                        beta_out=scratch.gdp_beta_u,
                        decay_in=decay_slice if has_lb else None,
                        a_log=gdp_w.a_log if has_lb else None,
                        dt_bias=gdp_w.dt_bias if has_lb else None,
                        log_decay_out=scratch.gdp_log_decay if has_lb else None,
                        lower_bound=cfg.gdp_decay_lower_bound,
                    )
                    gdp_core = Sm103GdpPrefill(
                        scratch.gdp_q,
                        scratch.gdp_k,
                        scratch.gdp_v,
                        decay_slice,
                        scratch.gdp_beta_u,
                        gdp_w.a_log,
                        gdp_w.dt_bias,
                        gstate.recurrent,
                        metadata.gdp_init_indices,
                        metadata.gdp_cu_seqlens,
                        scratch.gdp_raw_out,
                        lower_bound=cfg.gdp_decay_lower_bound,
                        workspace_box=gdp_ws_box,
                        log_decay_buf=scratch.gdp_log_decay,
                        precomputed_log_decay=has_lb,
                    )
                    gated_norm = PreparedGatedRmsNorm(
                        scratch.gdp_raw_out.view(rows, gate_dim),
                        gate_slice,
                        gdp_w.o_norm,
                        scratch.gdp_norm_out,
                        group_size=cfg.gdp_v_head_dim,
                        eps=cfg.norm_eps,
                        norm_before_gate=False,
                        q_out=scratch.gdp_norm_out_q if gdp_wo_mxfp8 else None,
                        scale_out=scratch.gdp_norm_out_sf if gdp_wo_mxfp8 else None,
                        store_bf16=not gdp_wo_mxfp8,
                    )
                    mixer_op = {
                        "type": "gdp",
                        "weights": gdp_w,
                        "gdp_main_buf": gdp_main_buf,
                        "wo_mxfp8": gdp_wo_mxfp8,
                        "fused_decode": None,
                        "prep": gdp_prep,
                        "core": gdp_core,
                        "gated_norm": gated_norm,
                    }
                elif steps_per_req == 1 or self.uses_read_only_gdp_verify:
                    # 4-in-1 fused per-head decode kernel (conv1d + SiLU + Householder + gated RMSNorm).
                    # In speculative verify (steps_per_req > 1), reads live state strictly read-only
                    # and writes compact raw tuples for post-verify PreparedGdpStateAdvance.
                    ro = steps_per_req > 1
                    fused_gdp = PreparedFusedGdpDecode(
                        gdp_main_buf.view(batch_size, steps_per_req, -1),
                        gdp_w.conv_weight,
                        gdp_w.a_log,
                        gdp_w.dt_bias,
                        gdp_w.o_norm,
                        gstate.convolution,
                        gstate.recurrent,
                        metadata.gdp_init_indices,
                        scratch.gdp_norm_out,
                        decay_beta_in=(
                            scratch.gdp_in_db.view(batch_size, steps_per_req, -1)
                            if split_gdp_in
                            else None
                        ),
                        out_indices=metadata.gdp_out_indices if not ro else None,
                        read_only_state=ro,
                        verify_raw_qkv=(
                            scratch.gdp_verify_raw_qkv[gdp_layer_idx] if ro else None
                        ),
                        verify_decay=(
                            scratch.gdp_verify_decay[gdp_layer_idx] if ro else None
                        ),
                        verify_beta=(
                            scratch.gdp_verify_beta[gdp_layer_idx] if ro else None
                        ),
                        lower_bound=cfg.gdp_decay_lower_bound,
                        eps=cfg.norm_eps,
                        norm_before_gate=False,
                        q_out=scratch.gdp_norm_out_q if gdp_wo_mxfp8 else None,
                        scale_out=scratch.gdp_norm_out_sf if gdp_wo_mxfp8 else None,
                        store_bf16=not gdp_wo_mxfp8,
                    )
                    mixer_op = {
                        "type": "gdp",
                        "weights": gdp_w,
                        "gdp_main_buf": gdp_main_buf,
                        "wo_mxfp8": gdp_wo_mxfp8,
                        "fused_decode": fused_gdp,
                    }
                else:
                    gdp_prep = PreparedGdpDecodePrep(
                        qkv_slice.view(batch_size, steps_per_req, conv_dim),
                        gdp_w.conv_weight,
                        gstate.convolution,
                        metadata.gdp_init_indices,
                        scratch.gdp_q,
                        scratch.gdp_k,
                        scratch.gdp_v,
                        out_indices=metadata.gdp_out_indices,
                        conv_step_indices=metadata.gdp_step_indices,
                        beta_in=beta_raw.view(batch_size, steps_per_req, 3 * cfg.gdp_n_v_heads),
                        beta_out=scratch.gdp_beta_u,
                    )
                    gdp_core = Sm103GdpDecodeMtp(
                        scratch.gdp_q,
                        scratch.gdp_k,
                        scratch.gdp_v,
                        gstate.recurrent,
                        metadata.gdp_init_indices,
                        gdp_w.a_log,
                        decay_slice.view(batch_size, steps_per_req, cfg.gdp_n_v_heads),
                        gdp_w.dt_bias,
                        scratch.gdp_beta_u,
                        scratch.gdp_raw_out,
                        output_state_indices=metadata.gdp_out_indices,
                        ssm_state_indices=metadata.gdp_step_indices,
                        lower_bound=cfg.gdp_decay_lower_bound,
                    )
                    gated_norm = PreparedGatedRmsNorm(
                        scratch.gdp_raw_out.view(rows, gate_dim),
                        gate_slice,
                        gdp_w.o_norm,
                        scratch.gdp_norm_out,
                        group_size=cfg.gdp_v_head_dim,
                        eps=cfg.norm_eps,
                        norm_before_gate=False,
                        q_out=scratch.gdp_norm_out_q if gdp_wo_mxfp8 else None,
                        scale_out=scratch.gdp_norm_out_sf if gdp_wo_mxfp8 else None,
                        store_bf16=not gdp_wo_mxfp8,
                    )
                    mixer_op = {
                        "type": "gdp",
                        "weights": gdp_w,
                        "gdp_main_buf": gdp_main_buf,
                        "wo_mxfp8": gdp_wo_mxfp8,
                        "fused_decode": None,
                        "prep": gdp_prep,
                        "core": gdp_core,
                        "gated_norm": gated_norm,
                    }
                gdp_layer_idx += 1
                mixer_conn = gdp_w.connection
            else:
                assert blk.attention is not None
                attn_w = blk.attention
                kv_cache, idx_cache = pool.sparse_mqa_cache(blk.spec.checkpoint_index)
                use_packed_qkv = (
                    attn_w.wqkv_idx_wk is not None
                    and scratch.mqa_qkv_packed is not None
                    and int(scratch.mqa_qkv_packed.shape[1]) == int(attn_w.wqkv_idx_wk.weight.shape[0])
                )
                if use_packed_qkv:
                    assert scratch.mqa_qkv_packed is not None
                    q_view = scratch.mqa_qkv_packed[:, :q_dim].view(rows, cfg.n_heads, 256)
                    k_view = scratch.mqa_qkv_packed[:, q_dim : q_dim + 256]
                    v_view = scratch.mqa_qkv_packed[:, q_dim + 256 : q_dim + 512]
                    idx_k_raw = scratch.mqa_qkv_packed[:, q_dim + 512 : q_dim + 512 + 128]
                    idx_w_raw = scratch.mqa_qkv_packed[
                        :, q_dim + 512 + 128 : q_dim + 512 + 128 + cfg.dsa_n_heads
                    ]
                else:
                    q_view = scratch.mqa_qkv[:, :q_dim].view(rows, cfg.n_heads, 256)
                    k_view = scratch.mqa_qkv[:, q_dim : q_dim + 256]
                    v_view = scratch.mqa_qkv[:, q_dim + 256 :]
                    idx_k_raw = scratch.idx_wk_w[:, :128]
                    idx_w_raw = scratch.idx_wk_w[:, 128:]
                indexer_cls = Sm103PrefillIndexer if use_prefill_indexer else Sm103NemochonkIndexer
                indexer = indexer_cls(
                    scratch.idx_q_proj.view(rows, cfg.dsa_n_heads, 128),
                    idx_w_raw,
                    scratch.idx_k_norm,
                    idx_cache,
                    metadata.slot_mapping,
                    metadata.block_table,
                    metadata.seq_lens,
                    scratch.idx_selected,
                    next_n=steps_per_req if not is_prefill else rows,
                    max_seq_len=max_seq_len,
                    page_size=PAGE_TOKENS,
                    positions=metadata.positions,
                    requests=metadata.requests,
                    logits_scratch=shared_idx_logits,
                    topk_workspace=shared_topk_ws,
                    q_fp8_scratch=scratch.idx_q_fp8,
                    weights_fp32_scratch=scratch.idx_weights_fp32,
                    row_lengths_scratch=scratch.idx_row_lengths,
                    shared_schedule=shared_idx_schedule,
                    compute_shared_schedule=(shared_idx_schedule is None),
                )
                if shared_idx_schedule is None and hasattr(indexer, "schedule"):
                    shared_idx_schedule = indexer.schedule
                mqa_idx_prep = PreparedFp8MqaAndIndexerPrep(
                    k_view,
                    v_view,
                    kv_cache,
                    idx_k_raw,
                    attn_w.indexer_k_norm_w,
                    attn_w.indexer_k_norm_b,
                    idx_cache,
                    metadata.slot_mapping,
                    idx_q=scratch.idx_q_proj.view(rows, cfg.dsa_n_heads, 128),
                    idx_w=idx_w_raw,
                    q_fp8_out=indexer.q_fp8,
                    weights_fp32_out=indexer.weights_fp32,
                    row_lengths_out=indexer.row_lengths,
                    positions=metadata.positions,
                    requests=metadata.requests,
                    next_n=steps_per_req if not is_prefill else rows,
                    max_seq_len=max_seq_len,
                    page_size=PAGE_TOKENS,
                    k_norm_eps=cfg.dsa_norm_eps,
                )
                wo_mxfp8 = attn_w.wo.is_mxfp8 and scratch.mqa_attn_out_q is not None and scratch.mqa_attn_out_sf is not None
                sparse_mqa_cls = (
                    PreparedSm103SparseMqaPrefill
                    if (is_prefill and rows > 128 and major >= 10 and cfg.n_heads <= 32)
                    else PreparedFp8SparseMqa
                )
                sparse_mqa = sparse_mqa_cls(
                    q_view,
                    kv_cache,
                    scratch.idx_selected,
                    metadata.block_table,
                    metadata.requests,
                    metadata.positions,
                    scratch.mqa_attn_out,
                    partial=scratch.mqa_partial,
                    partial_lse=scratch.mqa_partial_lse,
                    out_fp8=scratch.mqa_attn_out_q if wo_mxfp8 else None,
                    out_sf=scratch.mqa_attn_out_sf if wo_mxfp8 else None,
                )
                mixer_op = {
                    "type": "mqa",
                    "weights": attn_w,
                    "use_packed_qkv": use_packed_qkv,
                    "mqa_idx_prep": mqa_idx_prep,
                    "indexer": indexer,
                    "sparse_mqa": sparse_mqa,
                    "wo_mxfp8": wo_mxfp8,
                }
                mixer_conn = attn_w.connection

            if blk.moe is None:
                # Standalone GDP block: fuse mixer write with next block's read(s), and at M=1
                # fuse wo + wide-residual step directly into one CuTe-DSL launch.
                fused_wo_post = (
                    _make_fused_wide_res(
                        scratch.gdp_norm_out
                        if mixer_op["type"] == "gdp"
                        else scratch.mqa_attn_out.view(rows, cfg.n_heads * 256),
                        mixer_op["weights"].wo,
                        cur_s,
                        nxt_s,
                        mixer_conn.write_logit,
                        mixer_conn.retention_logit,
                        next_reads,
                        scratch.mix_out,
                        scratch.shared_out,
                    )
                    if rows == 1
                    else None
                )
                post_step = PreparedWideResidualStep(
                    cur_s,
                    num_streams=cfg.num_residual_streams,
                    hidden_size=dim,
                    max_forget=cfg.wide_residual_max_forget,
                    new_streams=nxt_s,
                    update=scratch.mix_out,
                    write_logit=mixer_conn.write_logit,
                    retention_logit=mixer_conn.retention_logit,
                    eps1=cfg.norm_eps,
                    eps2=cfg.norm_eps,
                    **next_reads,
                )
                flip()
                self._block_ops.append(
                    {
                        "kind": "M",
                        "mixer": mixer_op,
                        "fused_wo_post": fused_wo_post,
                        "post_step": post_step,
                    }
                )
            else:
                moe_w = blk.moe
                assert moe_w.ffn_connection is not None
                mid_reads = dict(
                    read_logit1=moe_w.ffn_connection.read_logit,
                    weight1=moe_w.ffn_norm,
                    out1=scratch.ffn_in,
                    q1=scratch.ffn_in_q if moe_w.shared_w1.is_mxfp8 else None,
                    scale1=scratch.ffn_in_sf if moe_w.shared_w1.is_mxfp8 else None,
                )
                fused_wo_mid = (
                    _make_fused_wide_res(
                        scratch.gdp_norm_out
                        if mixer_op["type"] == "gdp"
                        else scratch.mqa_attn_out.view(rows, cfg.n_heads * 256),
                        mixer_op["weights"].wo,
                        cur_s,
                        nxt_s,
                        mixer_conn.write_logit,
                        mixer_conn.retention_logit,
                        mid_reads,
                        scratch.mix_out,
                        None,
                    )
                    if rows == 1 and self.side_stream is None
                    else None
                )
                # Mid-block step: write mixer update + read post-mixer shared expert input (with optional MXFP8 quant).
                mid_step = PreparedWideResidualStep(
                    cur_s,
                    num_streams=cfg.num_residual_streams,
                    hidden_size=dim,
                    max_forget=cfg.wide_residual_max_forget,
                    new_streams=nxt_s,
                    update=scratch.mix_out,
                    write_logit=mixer_conn.write_logit,
                    retention_logit=mixer_conn.retention_logit,
                    eps1=cfg.norm_eps,
                    **mid_reads,
                )
                flip()
                fuse_shared_w1_act = False
                if (
                    is_sm10x_low_m
                    and not moe_w.shared_w1.is_mxfp8
                    and not moe_w.shared_w2.is_mxfp8
                    and can_use_fused_clamped_relu2_gemm(
                        rows, int(moe_w.shared_w1.weight.shape[0]), int(moe_w.shared_w1.weight.shape[1])
                    )
                ):
                    warmup_bf16_gemm_clamped_relu2(
                        rows,
                        int(moe_w.shared_w1.weight.shape[0]),
                        int(moe_w.shared_w1.weight.shape[1]),
                        device_index=dev_idx,
                        clamp_scale=cfg.clamp_scale,
                    )
                    fuse_shared_w1_act = True
                shared_act = PreparedClampedReLU2(
                    scratch.shared_mid,
                    clamp_scale=cfg.clamp_scale,
                    out=None if moe_w.shared_w2.is_mxfp8 else scratch.shared_mid,
                    q_out=scratch.shared_mid_q if moe_w.shared_w2.is_mxfp8 else None,
                    scale_out=scratch.shared_mid_sf if moe_w.shared_w2.is_mxfp8 else None,
                )
                routed_moe = _PreparedLatentMoE(
                    moe_w,
                    weights,
                    scratch,
                    metadata.is_padding,
                    use_inline_csf=use_inline_csf,
                    use_fused_finalize=moe_use_fused_finalize,
                )
                post_step = PreparedWideResidualStep(
                    cur_s,
                    num_streams=cfg.num_residual_streams,
                    hidden_size=dim,
                    max_forget=cfg.wide_residual_max_forget,
                    new_streams=nxt_s,
                    update=scratch.shared_out,
                    extra_update=scratch.routed_out,
                    write_logit=moe_w.ffn_connection.write_logit,
                    retention_logit=moe_w.ffn_connection.retention_logit,
                    eps1=cfg.norm_eps,
                    eps2=cfg.norm_eps,
                    **next_reads,
                )
                flip()
                self._block_ops.append(
                    {
                        "kind": blk.spec.kind,
                        "mixer": mixer_op,
                        "fused_wo_mid": fused_wo_mid,
                        "mid_step": mid_step,
                        "moe_w": moe_w,
                        "fuse_shared_w1_act": fuse_shared_w1_act,
                        "shared_act": shared_act,
                        "routed_moe": routed_moe,
                        "post_step": post_step,
                    }
                )

    def _run_mixer(self, op: dict, *, fused_wo_step=None) -> None:
        s = self.scratch
        cfg = self.config
        rows = s.mix_in.shape[0]
        ws = s.gemm_workspace
        if op["type"] == "gdp":
            w = op["weights"]
            if w.in_proj_db is not None:
                assert s.gdp_in_db is not None
                run_linear_into(
                    s.mix_in,
                    w.in_proj,
                    op["gdp_main_buf"],
                    x_fp8=s.mix_in_q if w.in_proj.is_mxfp8 else None,
                    x_sf=s.mix_in_sf if w.in_proj.is_mxfp8 else None,
                    workspace=ws,
                )
                run_linear_into(s.mix_in, w.in_proj_db, s.gdp_in_db, workspace=ws)
            else:
                run_linear_into(s.mix_in, w.in_proj, s.gdp_in_proj, workspace=ws)
            if op["fused_decode"] is not None:
                op["fused_decode"]()
            else:
                op["prep"]()
                op["core"]()
                op["gated_norm"]()
            if fused_wo_step is not None:
                fused_wo_step()
            else:
                run_linear_into(
                    s.gdp_norm_out,
                    w.wo,
                    s.mix_out,
                    x_fp8=s.gdp_norm_out_q if op["wo_mxfp8"] else None,
                    x_sf=s.gdp_norm_out_sf if op["wo_mxfp8"] else None,
                    workspace=ws,
                )
        else:
            w = op["weights"]
            if op["use_packed_qkv"]:
                assert w.wqkv_idx_wk is not None and s.mqa_qkv_packed is not None
                run_linear_into(s.mix_in, w.wqkv_idx_wk, s.mqa_qkv_packed, workspace=ws)
            else:
                run_linear_into(s.mix_in, w.wqkv, s.mqa_qkv, x_fp8=s.mix_in_q, x_sf=s.mix_in_sf, workspace=ws)
                run_linear_into(s.mix_in, w.indexer_wk_weights, s.idx_wk_w, workspace=ws)
            # q_in_ln (+ optional MXFP8 quant) was fused into the preceding PreparedWideResidualStep.
            run_linear_into(
                s.idx_q_in,
                w.indexer_wq_b,
                s.idx_q_proj,
                x_fp8=s.idx_q_in_q if w.indexer_wq_b.is_mxfp8 else None,
                x_sf=s.idx_q_in_sf if w.indexer_wq_b.is_mxfp8 else None,
                workspace=ws,
            )
            op["mqa_idx_prep"](cache_only=False)
            op["indexer"].score_and_topk()
            op["sparse_mqa"]()
            if fused_wo_step is not None:
                fused_wo_step()
            else:
                run_linear_into(
                    s.mqa_attn_out.view(rows, cfg.n_heads * 256),
                    w.wo,
                    s.mix_out,
                    x_fp8=s.mqa_attn_out_q if op["wo_mxfp8"] else None,
                    x_sf=s.mqa_attn_out_sf if op["wo_mxfp8"] else None,
                    workspace=ws,
                )

    def forward_embeddings(self, embeddings: torch.Tensor) -> torch.Tensor:
        """Execute full 72/92-block NemoChonk trunk on ``embeddings [rows, dim]`` -> ``final_hidden``."""
        s = self.scratch
        dim = self.config.dim
        ws = s.gemm_workspace
        if self._fused_entry_read is not None and embeddings is self._entry_embeddings:
            self._fused_entry_read()
        else:
            # Fallback when caller supplies an unbound embeddings tensor.
            s.streams_a[:, 0:dim].copy_(embeddings)
            s.streams_a[:, dim : 2 * dim].copy_(embeddings)
            s.streams_a[:, 2 * dim : 3 * dim].copy_(embeddings)
            self.entry_read()

        main_stream = torch.cuda.current_stream()
        for op in self._block_ops:
            kind = op["kind"]
            if kind == "-":
                w = op["weights"]
                if op["fuse_w1_act"]:
                    run_bf16_gemm_clamped_relu2_into(
                        s.ffn_in, w.w1.weight, s.dense_mid, clamp_scale=self.config.clamp_scale
                    )
                else:
                    run_linear_into(s.ffn_in, w.w1, s.dense_mid, x_fp8=s.ffn_in_q, x_sf=s.ffn_in_sf, workspace=ws)
                    op["act"]()
                if op["fused_w2_post"] is not None:
                    op["fused_w2_post"]()
                else:
                    run_linear_into(s.dense_mid, w.w2, s.mix_out, x_fp8=s.dense_mid_q, x_sf=s.dense_mid_sf, workspace=ws)
                    op["post_step"]()
            elif kind == "M":
                if op["fused_wo_post"] is not None:
                    self._run_mixer(op["mixer"], fused_wo_step=op["fused_wo_post"])
                else:
                    self._run_mixer(op["mixer"])
                    op["post_step"]()
            else:
                moe_w: LatentMoEWeights = op["moe_w"]
                if self.side_stream is not None:
                    assert self.fork_event is not None and self.join_event is not None
                    self.fork_event.record(main_stream)
                    self.side_stream.wait_event(self.fork_event)
                    with torch.cuda.stream(self.side_stream):
                        op["routed_moe"](s.shortcut_in, workspace=s.side_gemm_workspace)
                    self.join_event.record(self.side_stream)

                    if op["fused_wo_mid"] is not None:
                        self._run_mixer(op["mixer"], fused_wo_step=op["fused_wo_mid"])
                    else:
                        self._run_mixer(op["mixer"])
                        op["mid_step"]()
                    if op["fuse_shared_w1_act"]:
                        run_bf16_gemm_clamped_relu2_into(
                            s.ffn_in, moe_w.shared_w1.weight, s.shared_mid, clamp_scale=self.config.clamp_scale
                        )
                    else:
                        run_linear_into(
                            s.ffn_in, moe_w.shared_w1, s.shared_mid, x_fp8=s.ffn_in_q, x_sf=s.ffn_in_sf, workspace=ws
                        )
                        op["shared_act"]()
                    run_linear_into(
                        s.shared_mid,
                        moe_w.shared_w2,
                        s.shared_out,
                        x_fp8=s.shared_mid_q,
                        x_sf=s.shared_mid_sf,
                        workspace=ws,
                    )
                    main_stream.wait_event(self.join_event)
                else:
                    if op["fused_wo_mid"] is not None:
                        self._run_mixer(op["mixer"], fused_wo_step=op["fused_wo_mid"])
                    else:
                        self._run_mixer(op["mixer"])
                        op["mid_step"]()
                    # Run shared expert before routed MoE in sequential prefill so shared_mid
                    # and ffn_in are consumed before routed_moe reuses the shared sub-phase arena.
                    if op["fuse_shared_w1_act"]:
                        run_bf16_gemm_clamped_relu2_into(
                            s.ffn_in, moe_w.shared_w1.weight, s.shared_mid, clamp_scale=self.config.clamp_scale
                        )
                    else:
                        run_linear_into(
                            s.ffn_in, moe_w.shared_w1, s.shared_mid, x_fp8=s.ffn_in_q, x_sf=s.ffn_in_sf, workspace=ws
                        )
                        op["shared_act"]()
                    run_linear_into(
                        s.shared_mid,
                        moe_w.shared_w2,
                        s.shared_out,
                        x_fp8=s.shared_mid_q,
                        x_sf=s.shared_mid_sf,
                        workspace=ws,
                    )
                    op["routed_moe"](s.shortcut_in, workspace=ws)
                op["post_step"]()

        return s.final_hidden
