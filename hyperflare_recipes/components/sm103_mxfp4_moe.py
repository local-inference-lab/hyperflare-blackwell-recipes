# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""SM103 routed MXFP4 x MXFP8 ClampedReLU2 MoE and sigmoid-bias top-k router.

NemoChonk (Mistral 5) routes 512 latent-space experts (top-10) using normalized
sigmoid weights scaled by ``routed_scale`` with per-expert FP32 load-balancing biases
applied either in score space (Nano: ``sigmoid(logits) + bias``) or logit space
(Flash: ``logits + bias``). Routed experts store packed MXFP4 weights
``[E, N, K // 2]`` (``uint8``) with UE8M0 block-32 scales ``[E, N, K // 32]`` and use
non-gated tanh-clamped squared ReLU ``relu(L * tanh(x / L))^2`` (``L = 16.0``).

On SM103 (GB300), execution uses FlashInfer's CuTe-DSL ``w4a8`` (MXFP8 activation x
MXFP4 weight) fused MoE kernel with ``ActivationType.ClampedRelu2`` through
``CuteDslMoEWrapper`` for zero-allocation CUDA graph capture. On FlashInfer versions
earlier than 0.7.7, Programmatic Dependent Launch (PDL) is disabled automatically to
avoid missing memory clobbers on swap-AB PDL waits.
"""

from __future__ import annotations

from typing import Literal

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from ignition.preparation.triton import launch_triton, warmup_triton

RouterBiasSpace = Literal["logit", "score"]

_INT64_MIN = tl.constexpr(-(1 << 63))


def _swap_ab_pdl_safe() -> bool:
    from packaging.version import Version
    import flashinfer

    return Version(getattr(flashinfer, "__version__", "0.0.0")) >= Version("0.7.7")


@triton.jit
def _sigmoid_bias_topk_kernel(
    logits_ptr,
    bias_ptr,
    topk_weights_ptr,
    topk_ids_ptr,
    is_padding_ptr,
    logits_stride,
    routed_scale,
    NUM_EXPERTS: tl.constexpr,
    TOPK: tl.constexpr,
    BIAS_ON_LOGITS: tl.constexpr,
    BLOCK_E: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BITONIC: tl.constexpr,
    HAS_PADDING: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    row_ptr = logits_ptr + row * logits_stride
    cols = tl.arange(0, BLOCK_E)
    col_mask = cols < NUM_EXPERTS
    logits = tl.load(row_ptr + cols, mask=col_mask, other=0.0).to(tl.float32)
    bias = tl.load(bias_ptr + cols, mask=col_mask, other=0.0).to(tl.float32)
    keys = logits + bias if BIAS_ON_LOGITS else tl.sigmoid(logits) + bias
    keys = tl.where(keys != keys, float("inf"), keys)
    bits = keys.to(tl.int32, bitcast=True)
    ordered = tl.where(bits < 0, bits ^ 0x7FFFFFFF, bits)
    # Break ties in favor of the lower expert index.
    packed = (ordered.to(tl.int64) << 32) | (BLOCK_E - 1 - cols).to(tl.int64)
    packed = tl.where(col_mask, packed, _INT64_MIN)

    k_cols = tl.arange(0, BLOCK_K)
    k_mask = k_cols < TOPK
    if BITONIC:
        top = tl.topk(packed, BLOCK_K)
        topk_ids = (BLOCK_E - 1 - (top & 0x7FFFFFFF)).to(tl.int32)
    else:
        topk_ids = tl.zeros((BLOCK_K,), dtype=tl.int32)
        for k in tl.static_range(TOPK):
            best = tl.max(packed, axis=0)
            packed = tl.where(packed == best, _INT64_MIN, packed)
            best_id = (BLOCK_E - 1 - (best & 0x7FFFFFFF)).to(tl.int32)
            topk_ids = tl.where(k_cols == k, best_id, topk_ids)

    selected_logits = tl.load(row_ptr + topk_ids, mask=k_mask, other=0.0).to(tl.float32)
    weights = tl.where(k_mask, tl.sigmoid(selected_logits), 0.0)
    denom = tl.sum(weights, axis=0)
    weights = tl.where(denom > 0.0, weights / denom * routed_scale, 0.0)
    if HAS_PADDING:
        is_pad = tl.load(is_padding_ptr + row)
        topk_ids = tl.where(is_pad, -1, topk_ids)
        weights = tl.where(is_pad, 0.0, weights)
    tl.store(topk_ids_ptr + row * TOPK + k_cols, topk_ids, mask=k_mask)
    tl.store(topk_weights_ptr + row * TOPK + k_cols, weights, mask=k_mask)


@triton.jit
def _row_major_mxfp8_quantize_kernel(
    x_ptr,
    q_ptr,
    sf_ptr,
    x_row_stride,
    K: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    groups = tl.arange(0, BLOCK_K // 32)
    offs = groups[:, None] * 32 + tl.arange(0, 32)[None, :]
    mask = offs < K
    y = tl.load(x_ptr + row * x_row_stride + offs, mask=mask, other=0.0).to(tl.float32)
    bits = (tl.max(tl.abs(y), axis=1) * (1.0 / 448.0)).to(tl.int32, bitcast=True)
    exponent = (bits >> 23) & 0xFF
    mantissa = bits & 0x7FFFFF
    round_up = (mantissa != 0) & ((exponent != 0) | (mantissa > 0x400000))
    e8m0 = tl.minimum(exponent + round_up.to(tl.int32), 254)
    inv_scale = tl.where(
        e8m0 == 0, 0.0, ((254 - e8m0) << 23).to(tl.float32, bitcast=True)
    )
    quant = tl.maximum(tl.minimum(y * inv_scale[:, None], 448.0), -448.0)
    tl.store(
        q_ptr + row * K + offs,
        quant.to(tl.float8e4nv, fp_downcast_rounding="rtne"),
        mask=mask,
    )
    tl.store(sf_ptr + row * (K // 32) + groups, e8m0.to(tl.uint8), mask=groups < (K // 32))


class PreparedSigmoidBiasRouter:
    """Prepared fused sigmoid + load-balancing bias top-k router for CUDA graph capture."""

    def __init__(
        self,
        logits: torch.Tensor,
        bias: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        *,
        top_k: int,
        routed_scale: float,
        bias_space: RouterBiasSpace,
        is_padding: torch.Tensor | None = None,
    ) -> None:
        if logits.ndim != 2 or logits.dtype != torch.float32 or logits.stride(1) != 1:
            raise ValueError("Router logits must be 2D float32 with contiguous rows")
        rows, num_experts = logits.shape
        if bias.shape != (num_experts,) or bias.dtype != torch.float32 or not bias.is_contiguous():
            raise ValueError(f"Router bias must be contiguous float32 [{num_experts}]")
        if topk_ids.shape != (rows, top_k) or topk_ids.dtype != torch.int32 or not topk_ids.is_contiguous():
            raise ValueError(f"topk_ids must be contiguous int32 [{rows}, {top_k}]")
        if (
            topk_weights.shape != (rows, top_k)
            or topk_weights.dtype != torch.float32
            or not topk_weights.is_contiguous()
        ):
            raise ValueError(f"topk_weights must be contiguous float32 [{rows}, {top_k}]")
        if bias_space not in ("logit", "score"):
            raise ValueError(f"Unsupported bias_space {bias_space!r}")
        if is_padding is not None and (is_padding.shape != (rows,) or is_padding.dtype != torch.bool):
            raise ValueError(f"is_padding must be bool [{rows}]")

        bitonic = rows <= 256
        self.num_warps = 4 if bitonic else 1
        self.grid = (rows, 1, 1)
        self.options = {
            "NUM_EXPERTS": num_experts,
            "TOPK": top_k,
            "BIAS_ON_LOGITS": bias_space == "logit",
            "BLOCK_E": triton.next_power_of_2(num_experts),
            "BLOCK_K": max(triton.next_power_of_2(top_k), 2),
            "BITONIC": bitonic,
            "HAS_PADDING": is_padding is not None,
        }
        dummy = logits
        self._args = (
            logits,
            bias,
            topk_weights,
            topk_ids,
            dummy if is_padding is None else is_padding,
            logits.stride(0),
            float(routed_scale),
        )
        self.compiled = warmup_triton(
            _sigmoid_bias_topk_kernel,
            self._args,
            self.grid,
            num_warps=self.num_warps,
            **self.options,
        )

    def __call__(self) -> None:
        launch_triton(
            _sigmoid_bias_topk_kernel,
            self.compiled,
            self._args,
            self.grid,
            num_warps=self.num_warps,
            **self.options,
        )


class PreparedRowMajorMxfp8Quantize:
    """Prepared row-major dynamic MXFP8 quantizer feeding FlashInfer CuTe-DSL W4A8 MoE."""

    def __init__(
        self,
        x: torch.Tensor,
        q_out: torch.Tensor,
        sf_out: torch.Tensor,
    ) -> None:
        if x.ndim != 2 or x.shape[1] % 32 != 0:
            raise ValueError(f"Expected 2D input with K divisible by 32, got {tuple(x.shape)}")
        rows, width = x.shape
        if q_out.shape != (rows, width) or q_out.dtype != torch.float8_e4m3fn or not q_out.is_contiguous():
            raise ValueError("q_out must be contiguous float8_e4m3fn matching x")
        if sf_out.shape != (rows, width // 32) or sf_out.dtype != torch.uint8 or not sf_out.is_contiguous():
            raise ValueError("sf_out must be contiguous uint8 [rows, K // 32]")

        block_k = triton.next_power_of_2(width)
        self.num_warps = 4 if block_k <= 4096 else 8
        self.grid = (rows, 1, 1)
        self.options = {"K": width, "BLOCK_K": block_k}
        self._args = (x, q_out, sf_out, x.stride(0))
        self.compiled = warmup_triton(
            _row_major_mxfp8_quantize_kernel,
            self._args,
            self.grid,
            num_warps=self.num_warps,
            **self.options,
        )

    def __call__(self) -> None:
        launch_triton(
            _row_major_mxfp8_quantize_kernel,
            self.compiled,
            self._args,
            self.grid,
            num_warps=self.num_warps,
            **self.options,
        )


def pack_mxfp4_scales_to_mma(scales: torch.Tensor) -> torch.Tensor:
    """Convert linear UE8M0 expert scales ``[E, N, K // 32]`` to CuTe MMA 6D layout.

    CuTe-DSL's block-scaled Blackwell grouped GEMM indexes expert weight scales as a
    permuted view ``[32, 4, N // 128, 4, K // 128, E]`` over contiguous physical storage
    ``[E, N // 128, K // 128, 32, 4, 4]`` (``uint8``).
    """
    if scales.ndim != 3 or scales.dtype != torch.uint8:
        raise ValueError(f"Expected uint8 [E, N, K//32] scales, got {scales.dtype} {tuple(scales.shape)}")
    experts, rows, blocks = scales.shape
    if rows % 128 != 0 or blocks % 4 != 0:
        raise ValueError(
            f"CuTe MXFP4 scale packing requires N % 128 == 0 and (K // 32) % 4 == 0, got {(rows, blocks)}"
        )
    physical = scales.new_empty((experts, rows // 128, blocks // 4, 32, 4, 4))
    view = physical.permute(3, 4, 1, 5, 2, 0)
    view.permute(5, 2, 1, 0, 4, 3).copy_(
        scales.reshape(experts, rows // 128, 4, 32, blocks // 4, 4)
    )
    return view


@triton.jit
def _latent_moe_prologue_kernel(
    packed_ptr,
    norm_weight_ptr,
    bias_ptr,
    q_out_ptr,
    sf_out_ptr,
    topk_weights_ptr,
    topk_ids_ptr,
    is_padding_ptr,
    packed_row_stride,
    routed_scale,
    norm_eps,
    LATENT_DIM: tl.constexpr,
    BLOCK_LATENT: tl.constexpr,
    NUM_EXPERTS: tl.constexpr,
    TOPK: tl.constexpr,
    BIAS_ON_LOGITS: tl.constexpr,
    BLOCK_E: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BITONIC: tl.constexpr,
    HAS_NORM: tl.constexpr,
    HAS_PADDING: tl.constexpr,
):
    """Fused Latent MoE prologue: optional latent RMSNorm + MXFP8 quant + sigmoid-bias top-k route.

    Reads the single packed GEMM output ``[rows, LATENT_DIM + NUM_EXPERTS]`` produced
    by concatenating ``[routed_expert_down_proj; gate]``. Program ``pid_1 == 0``
    applies optional ``routed_expert_norm`` RMSNorm and quantizes ``[0 : LATENT_DIM]``
    to row-major MXFP8 (E4M3 + UE8M0); program ``pid_1 == 1`` executes FP32
    sigmoid-bias top-k routing on ``[LATENT_DIM : LATENT_DIM + NUM_EXPERTS]``
    concurrently in the same launch.
    """
    row = tl.program_id(0).to(tl.int64)
    role = tl.program_id(1)
    row_base = packed_ptr + row * packed_row_stride

    if role == 0:
        groups = tl.arange(0, BLOCK_LATENT // 32)
        offs = groups[:, None] * 32 + tl.arange(0, 32)[None, :]
        mask = offs < LATENT_DIM
        y = tl.load(row_base + offs, mask=mask, other=0.0).to(tl.float32)
        if HAS_NORM:
            w = tl.load(norm_weight_ptr + offs, mask=mask, other=0.0)
            variance = libdevice.div_rn(
                tl.sum(y * y), tl.full([], LATENT_DIM, tl.float32)
            )
            # Match checkpoint BF16 intermediate rounding after latent RMSNorm.
            y = (
                (y * libdevice.rsqrt(variance + norm_eps) * w.to(tl.float32))
                .to(w.dtype)
                .to(tl.float32)
            )
        bits = (tl.max(tl.abs(y), axis=1) * (1.0 / 448.0)).to(tl.int32, bitcast=True)
        exponent = (bits >> 23) & 0xFF
        mantissa = bits & 0x7FFFFF
        round_up = (mantissa != 0) & ((exponent != 0) | (mantissa > 0x400000))
        e8m0 = tl.minimum(exponent + round_up.to(tl.int32), 254)
        inv_scale = tl.where(
            e8m0 == 0, 0.0, ((254 - e8m0) << 23).to(tl.float32, bitcast=True)
        )
        quant = tl.maximum(tl.minimum(y * inv_scale[:, None], 448.0), -448.0)
        tl.store(
            q_out_ptr + row * LATENT_DIM + offs,
            quant.to(tl.float8e4nv, fp_downcast_rounding="rtne"),
            mask=mask,
        )
        tl.store(
            sf_out_ptr + row * (LATENT_DIM // 32) + groups,
            e8m0.to(tl.uint8),
            mask=groups < (LATENT_DIM // 32),
        )
        return

    # role == 1: sigmoid-bias top-k routing on the trailing [LATENT_DIM : LATENT_DIM + NUM_EXPERTS] slice.
    logit_base = row_base + LATENT_DIM
    cols = tl.arange(0, BLOCK_E)
    col_mask = cols < NUM_EXPERTS
    logits = tl.load(logit_base + cols, mask=col_mask, other=0.0).to(tl.float32)
    bias = tl.load(bias_ptr + cols, mask=col_mask, other=0.0).to(tl.float32)
    keys = logits + bias if BIAS_ON_LOGITS else tl.sigmoid(logits) + bias
    keys = tl.where(keys != keys, float("inf"), keys)
    bits = keys.to(tl.int32, bitcast=True)
    ordered = tl.where(bits < 0, bits ^ 0x7FFFFFFF, bits)
    packed = (ordered.to(tl.int64) << 32) | (BLOCK_E - 1 - cols).to(tl.int64)
    packed = tl.where(col_mask, packed, _INT64_MIN)

    k_cols = tl.arange(0, BLOCK_K)
    k_mask = k_cols < TOPK
    if BITONIC:
        top = tl.topk(packed, BLOCK_K)
        topk_ids = (BLOCK_E - 1 - (top & 0x7FFFFFFF)).to(tl.int32)
    else:
        topk_ids = tl.zeros((BLOCK_K,), dtype=tl.int32)
        for k in tl.static_range(TOPK):
            best = tl.max(packed, axis=0)
            packed = tl.where(packed == best, _INT64_MIN, packed)
            best_id = (BLOCK_E - 1 - (best & 0x7FFFFFFF)).to(tl.int32)
            topk_ids = tl.where(k_cols == k, best_id, topk_ids)

    selected_logits = tl.load(logit_base + topk_ids, mask=k_mask, other=0.0).to(tl.float32)
    weights = tl.where(k_mask, tl.sigmoid(selected_logits), 0.0)
    denom = tl.sum(weights, axis=0)
    weights = tl.where(denom > 0.0, weights / denom * routed_scale, 0.0)
    if HAS_PADDING:
        is_pad = tl.load(is_padding_ptr + row)
        topk_ids = tl.where(is_pad, -1, topk_ids)
        weights = tl.where(is_pad, 0.0, weights)
    tl.store(topk_ids_ptr + row * TOPK + k_cols, topk_ids, mask=k_mask)
    tl.store(topk_weights_ptr + row * TOPK + k_cols, weights, mask=k_mask)


class PreparedLatentMoEPrologue:
    """Fused split + optional latent RMSNorm + MXFP8 quant + sigmoid-bias top-k routing."""

    def __init__(
        self,
        packed_down_and_logits: torch.Tensor,
        bias: torch.Tensor,
        q_out: torch.Tensor,
        sf_out: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        *,
        latent_dim: int,
        num_experts: int,
        top_k: int,
        routed_scale: float,
        bias_space: RouterBiasSpace,
        norm_weight: torch.Tensor | None = None,
        norm_eps: float = 1e-5,
        is_padding: torch.Tensor | None = None,
    ) -> None:
        if packed_down_and_logits.ndim != 2 or packed_down_and_logits.shape[1] != latent_dim + num_experts:
            raise ValueError(
                f"Expected packed [rows, {latent_dim + num_experts}], got {tuple(packed_down_and_logits.shape)}"
            )
        rows = packed_down_and_logits.shape[0]
        if latent_dim % 32 != 0:
            raise ValueError(f"latent_dim must be divisible by 32, got {latent_dim}")
        if norm_weight is not None and (norm_weight.shape != (latent_dim,) or not norm_weight.is_contiguous()):
            raise ValueError(f"norm_weight must be contiguous [{latent_dim}]")
        if q_out.shape != (rows, latent_dim) or q_out.dtype != torch.float8_e4m3fn or not q_out.is_contiguous():
            raise ValueError("q_out must be contiguous float8_e4m3fn [rows, latent_dim]")
        if sf_out.shape != (rows, latent_dim // 32) or sf_out.dtype != torch.uint8 or not sf_out.is_contiguous():
            raise ValueError("sf_out must be contiguous uint8 [rows, latent_dim // 32]")
        if bias.shape != (num_experts,) or bias.dtype != torch.float32 or not bias.is_contiguous():
            raise ValueError(f"bias must be contiguous float32 [{num_experts}]")
        if bias_space not in ("logit", "score"):
            raise ValueError(f"Unsupported bias_space {bias_space!r}")

        bitonic = rows <= 256
        self.num_warps = 4
        self.grid = (rows, 2, 1)
        self.options = {
            "LATENT_DIM": latent_dim,
            "BLOCK_LATENT": triton.next_power_of_2(latent_dim),
            "NUM_EXPERTS": num_experts,
            "TOPK": top_k,
            "BIAS_ON_LOGITS": bias_space == "logit",
            "BLOCK_E": triton.next_power_of_2(num_experts),
            "BLOCK_K": max(triton.next_power_of_2(top_k), 2),
            "BITONIC": bitonic,
            "HAS_NORM": norm_weight is not None,
            "HAS_PADDING": is_padding is not None,
        }
        dummy = packed_down_and_logits
        self._args = (
            packed_down_and_logits,
            dummy if norm_weight is None else norm_weight,
            bias,
            q_out,
            sf_out,
            topk_weights,
            topk_ids,
            dummy if is_padding is None else is_padding,
            packed_down_and_logits.stride(0),
            float(routed_scale),
            float(norm_eps),
        )
        self.compiled = warmup_triton(
            _latent_moe_prologue_kernel,
            self._args,
            self.grid,
            num_warps=self.num_warps,
            **self.options,
        )

    def __call__(self) -> None:
        launch_triton(
            _latent_moe_prologue_kernel,
            self.compiled,
            self._args,
            self.grid,
            num_warps=self.num_warps,
            **self.options,
        )


def default_sm103_mxfp4_tactic(
    hidden_size: int,
    intermediate_size: int,
    max_num_tokens: int,
) -> tuple[int, tuple]:
    """Return GB300 (SM103) cold-DRAM measured ``(tile_size, tactic)`` for W4A8 MoE.

    Tactics follow FlashInfer's CuTe-DSL swap-AB tuple format:
    ``(tile_size, (gemm1_tile, gemm1_cluster, gemm1_swap), (gemm2_tile, gemm2_cluster, gemm2_swap), k_steps_pair, use_clc)``.
    Using ``tile_size=16`` at decode/MTP token counts eliminates 87.5% of empty-row
    MMA padding compared to ``tile_size=128`` (1.9x-2.7x faster cold-DRAM on GB300).
    At prefill sizes (``max_num_tokens >= 1024``), ``k_steps=(8, 8)`` amortizes
    inline-CSF barrier synchronization across 256-K stages and pairs with
    deterministic finalize (``use_fused_finalize=False``).
    """
    is_flash_shape = hidden_size >= 1536 and intermediate_size >= 7168
    if max_num_tokens <= 512:
        tile = 16
        if is_flash_shape:
            return tile, (tile, ((256, tile), (2, 1), False), ((128, tile), (1, 1), False), (8, 4), True)
        if max_num_tokens >= 8:
            return tile, (tile, ((512, tile), (2, 1), False), ((128, tile), (1, 1), False), (8, 4), True)
        return tile, (tile, ((128, tile), (1, 1), False), ((128, tile), (1, 1), False), (8, 4), True)
    if max_num_tokens <= 1536:
        if is_flash_shape:
            tile = 64
            return tile, (tile, ((256, tile), (2, 1), False), ((256, tile), (2, 1), False), (8, 8), False)
        tile = 32
        return tile, (tile, ((512, tile), (2, 1), False), ((256, tile), (2, 1), False), (4, 8), False)
    if max_num_tokens <= 3072:
        tile = 64
        if not is_flash_shape and max_num_tokens <= 2048:
            return tile, (tile, ((256, tile), (2, 1), False), ((256, tile), (2, 1), False), (8, 8), False)
        return tile, (tile, ((512, tile), (2, 1), False), ((256, tile), (2, 1), False), (8, 8), False)
    if not is_flash_shape and max_num_tokens >= 6144:
        tile = 64
        return tile, (tile, ((128, tile), (1, 1), False), ((256, tile), (2, 1), False), (8, 8), False)
    tile = 128
    return tile, (tile, ((256, tile), (2, 1), False), ((256, tile), (2, 1), False), (8, 8), False)


class Sm103Mxfp4ClampedRelu2Experts:
    """Prepared SM103 MXFP4 x MXFP8 routed experts with non-gated ClampedReLU2.

    Wraps FlashInfer's ``CuteDslMoEWrapper(quant_mode="w4a8", sf_vec_size=32,
    activation_type=ActivationType.ClampedRelu2)`` with pre-swizzled expert weights,
    GB300-tuned swap-AB tactics, and fixed CUDA-graph-capturable execution for
    NemoChonk Nano (512E, latent 768, inter 4096) and Flash (512E, latent 1536, inter 7168).
    """

    def __init__(
        self,
        w1_weight: torch.Tensor,
        w1_scale_linear: torch.Tensor,
        w2_weight: torch.Tensor,
        w2_scale_linear: torch.Tensor,
        *,
        num_experts: int,
        top_k: int,
        max_num_tokens: int,
        clamp_scale: float = 16.0,
        local_expert_offset: int = 0,
        swap_ab: bool = True,
        tile_size: int | None = None,
        default_tactic: tuple | None = None,
        use_fused_finalize: bool = True,
        enable_pdl: bool | None = None,
    ) -> None:
        from flashinfer.fused_moe import ActivationType, CuteDslMoEWrapper

        if w1_weight.ndim != 3 or w2_weight.ndim != 3:
            raise ValueError("Expected 3D packed MXFP4 weights [E_local, N, K // 2]")
        if w1_weight.dtype != torch.uint8 or w2_weight.dtype != torch.uint8:
            raise ValueError("Expected uint8 packed MXFP4 expert weights")
        num_local_experts, intermediate_size, half_hidden = w1_weight.shape
        hidden_size = half_hidden * 2
        if w2_weight.shape != (num_local_experts, hidden_size, intermediate_size // 2):
            raise ValueError(
                f"w2_weight shape {tuple(w2_weight.shape)} does not match "
                f"({num_local_experts}, {hidden_size}, {intermediate_size // 2})"
            )
        if hidden_size % 128 != 0 or intermediate_size % 128 != 0:
            raise ValueError(
                f"SM103 CuTe-DSL MXFP4 MoE requires hidden ({hidden_size}) and "
                f"intermediate ({intermediate_size}) divisible by 128"
            )
        if clamp_scale <= 0.0:
            raise ValueError(f"clamp_scale must be positive, got {clamp_scale}")

        resolved_tile, resolved_tactic = default_sm103_mxfp4_tactic(
            hidden_size, intermediate_size, max_num_tokens
        )
        if tile_size is not None:
            resolved_tile = tile_size
            if default_tactic is None:
                resolved_tactic = None
        if default_tactic is not None:
            resolved_tactic = default_tactic

        device = w1_weight.device
        self.device = device
        self.num_experts = num_experts
        self.num_local_experts = num_local_experts
        self.local_expert_offset = local_expert_offset
        self.top_k = top_k
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.max_num_tokens = max_num_tokens
        self.tile_size = resolved_tile
        self.default_tactic = resolved_tactic if swap_ab else None

        # Keep weights contiguous in uint8; accept either linear [E, N, K//32] scales
        # (swizzled once at prep time) or pre-packed 6D CuTe MMA views (e.g. CSF scratch).
        self.w1_weight = w1_weight.contiguous()
        self.w2_weight = w2_weight.contiguous()
        self.w1_weight_sf = (
            w1_scale_linear
            if w1_scale_linear.ndim == 6
            else pack_mxfp4_scales_to_mma(w1_scale_linear.contiguous())
        )
        self.w2_weight_sf = (
            w2_scale_linear
            if w2_scale_linear.ndim == 6
            else pack_mxfp4_scales_to_mma(w2_scale_linear.contiguous())
        )
        self.alpha = torch.ones(num_local_experts, dtype=torch.float32, device=device)
        self.clamped_relu2_limit = torch.tensor([clamp_scale], dtype=torch.float32, device=device)

        pdl = _swap_ab_pdl_safe() if enable_pdl is None else enable_pdl
        if swap_ab and pdl and not _swap_ab_pdl_safe():
            pdl = False
        self.enable_pdl = pdl
        self.swap_ab = swap_ab

        self.wrapper = CuteDslMoEWrapper(
            num_experts=num_experts,
            top_k=top_k,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            use_cuda_graph=True,
            max_num_tokens=max_num_tokens,
            num_local_experts=num_local_experts,
            local_expert_offset=local_expert_offset,
            tile_size=self.tile_size,
            sf_vec_size=32,
            output_dtype=torch.bfloat16,
            device=str(device),
            enable_pdl=pdl,
            activation_type=ActivationType.ClampedRelu2.value,
            use_fused_finalize=use_fused_finalize,
            quant_mode="w4a8",
            clamped_relu2_limit=self.clamped_relu2_limit,
            swap_ab=swap_ab,
        )

    def run_mxfp8(
        self,
        x_fp8: torch.Tensor,
        x_sf: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        *,
        tactic: tuple | None = None,
    ) -> torch.Tensor:
        """Execute CuTe-DSL W4A8 MoE on pre-quantized row-major MXFP8 activations."""
        return self.wrapper.run(
            x=x_fp8,
            x_sf=x_sf,
            token_selected_experts=topk_ids,
            token_final_scales=topk_weights,
            w1_weight=self.w1_weight,
            w1_weight_sf=self.w1_weight_sf,
            w1_alpha=self.alpha,
            fc2_input_scale=None,
            w2_weight=self.w2_weight,
            w2_weight_sf=self.w2_weight_sf,
            w2_alpha=self.alpha,
            tactic=self.default_tactic if tactic is None else tactic,
        )
