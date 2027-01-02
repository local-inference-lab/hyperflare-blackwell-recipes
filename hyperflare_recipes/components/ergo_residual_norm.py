# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Fused FP32 sandwich RMSNorm and gated residual boundary for Ergo."""

import torch
import triton
import triton.language as tl

from hyperflare_recipes.components._cuda_device import cuda_device_context, same_operand_device


def precompute_residual_coefficients(scale: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute FP32 ``(branch_coef, residual_coef)`` for ``sigmoid(s) * branch + sqrt(1 - sigmoid(s)^2) * residual``.

    Uses ``sigmoid(s) * sqrt(2 * exp(-s) + exp(-2 * s))`` when ``s >= 1`` to avoid
    catastrophic cancellation in ``1 - sigmoid(s)^2``.
    """
    s = scale.float()
    sig = torch.sigmoid(s)
    residual_coef = torch.where(
        s < 1.0,
        torch.sqrt(1.0 - sig * sig),
        sig * torch.sqrt(2.0 * torch.exp(-s) + torch.exp(-2.0 * s)),
    )
    return sig.contiguous(), residual_coef.contiguous()


@triton.jit
def _ergo_residual_norm_kernel(
    branch_ptr,
    shared_ptr,
    shared_scale_ptr,
    post_weight_ptr,
    branch_coef_ptr,
    residual_coef_ptr,
    residual_ptr,
    next_weight_ptr,
    residual_out_ptr,
    next_input_ptr,
    branch_stride,
    shared_stride,
    residual_stride,
    residual_out_stride,
    next_input_stride,
    hidden_size: tl.constexpr,
    eps: tl.constexpr,
    HAS_SHARED: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    mask = cols < hidden_size

    branch = tl.load(
        branch_ptr + row * branch_stride + cols,
        mask=mask,
        other=0.0,
        eviction_policy="evict_first",
    ).to(tl.float32)
    if HAS_SHARED:
        shared = tl.load(
            shared_ptr + row * shared_stride + cols,
            mask=mask,
            other=0.0,
            eviction_policy="evict_first",
        ).to(tl.float32)
        shared_scale = tl.load(shared_scale_ptr + cols, mask=mask, other=0.0)
        shared_rstd = tl.rsqrt(tl.sum(shared * shared, axis=0) / hidden_size + eps)
        shared_normed = (shared * shared_rstd * shared_scale).to(tl.bfloat16).to(tl.float32)
        branch = (branch + shared_normed).to(tl.bfloat16).to(tl.float32)

    post_weight = tl.load(post_weight_ptr + cols, mask=mask, other=0.0)
    branch_rstd = tl.rsqrt(tl.sum(branch * branch, axis=0) / hidden_size + eps)
    branch_normed = branch * branch_rstd * post_weight

    residual = tl.load(residual_ptr + row * residual_stride + cols, mask=mask, other=0.0)
    branch_coef = tl.load(branch_coef_ptr + cols, mask=mask, other=0.0)
    residual_coef = tl.load(residual_coef_ptr + cols, mask=mask, other=0.0)
    residual_new = branch_coef * branch_normed + residual_coef * residual
    tl.store(residual_out_ptr + row * residual_out_stride + cols, residual_new, mask=mask)

    next_weight = tl.load(next_weight_ptr + cols, mask=mask, other=0.0)
    next_rstd = tl.rsqrt(tl.sum(residual_new * residual_new, axis=0) / hidden_size + eps)
    tl.store(
        next_input_ptr + row * next_input_stride + cols,
        (residual_new * next_rstd * next_weight).to(next_input_ptr.dtype.element_ty),
        mask=mask,
    )


@triton.jit
def _ergo_residual_norm_mxfp8_kernel(
    branch_ptr,
    shared_ptr,
    shared_scale_ptr,
    post_weight_ptr,
    branch_coef_ptr,
    residual_coef_ptr,
    residual_ptr,
    next_weight_ptr,
    residual_out_ptr,
    next_input_ptr,
    x_fp8_ptr,
    x_sf_ptr,
    shared_sf_ptr,
    branch_stride,
    shared_stride,
    residual_stride,
    residual_out_stride,
    next_input_stride,
    x_fp8_stride_m,
    x_sf_stride_m,
    x_sf_stride_k,
    shared_sf_stride_m,
    shared_sf_stride_k,
    hidden_size: tl.constexpr,
    eps: tl.constexpr,
    HAS_SHARED: tl.constexpr,
    WRITE_SHARED_SF: tl.constexpr,
    SHARED_BLOCK_M: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    mask = cols < hidden_size

    branch = tl.load(branch_ptr + row * branch_stride + cols, mask=mask, other=0.0).to(tl.float32)
    if HAS_SHARED:
        shared = tl.load(shared_ptr + row * shared_stride + cols, mask=mask, other=0.0).to(tl.float32)
        shared_scale = tl.load(shared_scale_ptr + cols, mask=mask, other=0.0)
        shared_rstd = tl.rsqrt(tl.sum(shared * shared, axis=0) / hidden_size + eps)
        shared_normed = (shared * shared_rstd * shared_scale).to(tl.bfloat16).to(tl.float32)
        branch = (branch + shared_normed).to(tl.bfloat16).to(tl.float32)

    post_weight = tl.load(post_weight_ptr + cols, mask=mask, other=0.0)
    branch_rstd = tl.rsqrt(tl.sum(branch * branch, axis=0) / hidden_size + eps)
    branch_normed = branch * branch_rstd * post_weight

    residual = tl.load(residual_ptr + row * residual_stride + cols, mask=mask, other=0.0)
    branch_coef = tl.load(branch_coef_ptr + cols, mask=mask, other=0.0)
    residual_coef = tl.load(residual_coef_ptr + cols, mask=mask, other=0.0)
    residual_new = branch_coef * branch_normed + residual_coef * residual
    tl.store(residual_out_ptr + row * residual_out_stride + cols, residual_new, mask=mask)

    next_weight = tl.load(next_weight_ptr + cols, mask=mask, other=0.0)
    next_rstd = tl.rsqrt(tl.sum(residual_new * residual_new, axis=0) / hidden_size + eps)
    next_bf16 = (residual_new * next_rstd * next_weight).to(next_input_ptr.dtype.element_ty)
    tl.store(next_input_ptr + row * next_input_stride + cols, next_bf16, mask=mask)

    # Quantize next_bf16 in registers to MXFP8 E4M3 + packed UE8M0 scales matching MegaMoE input staging.
    num_k_blocks: tl.constexpr = BLOCK // 128
    grouped = tl.reshape(next_bf16.to(tl.float32), [num_k_blocks, 4, 32])
    amax = tl.maximum(tl.max(tl.abs(grouped), axis=2), 1.0e-4)
    scale = amax / 448.0
    scale_bits = scale.to(tl.uint32, bitcast=True)
    scale_exp = ((scale_bits >> 23) & 0xFF) + ((scale_bits & 0x7FFFFF) != 0).to(tl.uint32)
    scale_exp = tl.minimum(tl.maximum(scale_exp, 1), 254)
    quant_scale = (scale_exp << 23).to(tl.float32, bitcast=True)

    fp8 = tl.reshape(grouped * (1.0 / quant_scale)[:, :, None], [BLOCK]).to(tl.float8e4nv)
    tl.store(x_fp8_ptr + row * x_fp8_stride_m + cols, fp8, mask=mask)

    k_blocks = tl.arange(0, num_k_blocks)
    packed_sf = tl.sum(scale_exp << (tl.arange(0, 4)[None, :] * 8), axis=1).to(tl.int32)
    tl.store(x_sf_ptr + row * x_sf_stride_m + k_blocks * x_sf_stride_k, packed_sf)

    if WRITE_SHARED_SF:
        m_block_id = row // SHARED_BLOCK_M
        m_in_block = row % SHARED_BLOCK_M
        aligned_block_m: tl.constexpr = triton.cdiv(SHARED_BLOCK_M, 128) * 128
        transposed_m = (m_in_block // 128) * 128 + (m_in_block % 32) * 4 + (m_in_block % 128) // 32
        shared_row = m_block_id * aligned_block_m + transposed_m
        tl.store(shared_sf_ptr + shared_row * shared_sf_stride_m + k_blocks * shared_sf_stride_k, packed_sf)


def ergo_residual_norm(
    branch: torch.Tensor,
    residual: torch.Tensor,
    *,
    post_weight: torch.Tensor,
    branch_coef: torch.Tensor,
    residual_coef: torch.Tensor,
    next_weight: torch.Tensor,
    eps: float = 1e-12,
    shared: torch.Tensor | None = None,
    shared_scale: torch.Tensor | None = None,
    residual_out: torch.Tensor | None = None,
    next_input: torch.Tensor | None = None,
    x_fp8: torch.Tensor | None = None,
    x_sf: torch.Tensor | None = None,
    shared_sf: torch.Tensor | None = None,
    shared_block_m: int = 1,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply Ergo's sublayer boundary in FP32 and produce the next sublayer's BF16 (and optional MXFP8) input.

    Supports in-place ``residual_out is residual`` because each CTA processes one full row.
    """
    if branch.ndim != 2 or residual.shape != branch.shape:
        raise ValueError("Ergo residual norm requires equal-shaped 2D branch and residual tensors")
    if branch.dtype != torch.bfloat16 or residual.dtype != torch.float32:
        raise ValueError("Ergo residual norm requires BF16 branch and FP32 residual")
    rows, hidden = branch.shape
    if branch.stride(1) != 1 or residual.stride(1) != 1:
        raise ValueError("Ergo residual norm requires unit inner stride")
    has_shared = shared is not None
    if has_shared != (shared_scale is not None):
        raise ValueError("Ergo residual norm requires shared output and shared_scale together")
    if has_shared and (shared.shape != branch.shape or shared.dtype != torch.bfloat16 or shared.stride(1) != 1):
        raise ValueError("Ergo residual norm shared output must match BF16 branch shape with unit inner stride")

    fp32_vectors = (post_weight, branch_coef, residual_coef, next_weight) + ((shared_scale,) if has_shared else ())
    if any(t.shape != (hidden,) or t.dtype != torch.float32 or not t.is_contiguous() for t in fp32_vectors):
        raise ValueError("Ergo residual norm weights and coefficients must be contiguous 1D FP32 vectors")

    if (x_fp8 is None) != (x_sf is None):
        raise ValueError("Ergo residual norm fused MXFP8 quantization requires both x_fp8 and x_sf")

    target_device, first_tensor = same_operand_device(
        branch,
        residual,
        post_weight,
        branch_coef,
        residual_coef,
        next_weight,
        shared,
        shared_scale,
        residual_out,
        next_input,
        x_fp8,
        x_sf,
        shared_sf,
        op_name="ergo_residual_norm",
    )

    if residual_out is None:
        residual_out = torch.empty_like(residual)
    if next_input is None:
        next_input = torch.empty_like(branch)
    if rows == 0:
        return residual_out, next_input

    block = triton.next_power_of_2(hidden)
    num_warps = max(min(triton.next_power_of_2(triton.cdiv(hidden, 256)), 16), 4)
    if x_fp8 is not None:
        if hidden != block or hidden % 128 != 0:
            raise ValueError("Ergo residual norm fused MXFP8 quantization requires 128-aligned power-of-two hidden_size")
        if x_fp8.shape != (rows, hidden) or x_fp8.dtype != torch.float8_e4m3fn or x_fp8.stride(1) != 1:
            raise ValueError("Ergo residual norm x_fp8 must be [rows, hidden] float8_e4m3fn with unit inner stride")
        if x_sf.shape != (rows, hidden // 128) or x_sf.dtype != torch.int32:
            raise ValueError("Ergo residual norm x_sf must be [rows, hidden // 128] int32")
        write_shared_sf = shared_sf is not None
        shared_sf_arg = (
            shared_sf if write_shared_sf else torch.empty((1,), dtype=x_sf.dtype, device=x_sf.device)
        )
        with cuda_device_context(target_device, tensor=first_tensor):
            torch.library.wrap_triton(_ergo_residual_norm_mxfp8_kernel)[(rows,)](
                branch,
                shared if has_shared else branch,
                shared_scale if has_shared else post_weight,
                post_weight,
                branch_coef,
                residual_coef,
                residual,
                next_weight,
                residual_out,
                next_input,
                x_fp8,
                x_sf,
                shared_sf_arg,
                branch.stride(0),
                shared.stride(0) if has_shared else branch.stride(0),
                residual.stride(0),
                residual_out.stride(0),
                next_input.stride(0),
                x_fp8.stride(0),
                x_sf.stride(0),
                x_sf.stride(1),
                shared_sf.stride(0) if write_shared_sf else 0,
                shared_sf.stride(1) if write_shared_sf else 0,
                hidden_size=hidden,
                eps=float(eps),
                HAS_SHARED=has_shared,
                WRITE_SHARED_SF=write_shared_sf,
                SHARED_BLOCK_M=int(shared_block_m),
                BLOCK=block,
                num_warps=num_warps,
                enable_fp_fusion=False,
            )
        return residual_out, next_input

    with cuda_device_context(target_device, tensor=first_tensor):
        torch.library.wrap_triton(_ergo_residual_norm_kernel)[(rows,)](
            branch,
            shared if has_shared else branch,
            shared_scale if has_shared else post_weight,
            post_weight,
            branch_coef,
            residual_coef,
            residual,
            next_weight,
            residual_out,
            next_input,
            branch.stride(0),
            shared.stride(0) if has_shared else branch.stride(0),
            residual.stride(0),
            residual_out.stride(0),
            next_input.stride(0),
            hidden_size=hidden,
            eps=float(eps),
            HAS_SHARED=has_shared,
            BLOCK=block,
            num_warps=num_warps,
            enable_fp_fusion=False,
        )
    return residual_out, next_input


class PreparedErgoResidualNorm:
    """Caller-owned Ergo sandwich-norm + gated-residual boundary."""

    def __init__(
        self,
        *,
        post_weight: torch.Tensor,
        branch_coef: torch.Tensor,
        residual_coef: torch.Tensor,
        next_weight: torch.Tensor,
        eps: float = 1e-12,
        shared_scale: torch.Tensor | None = None,
    ):
        self.post_weight = post_weight
        self.branch_coef = branch_coef
        self.residual_coef = residual_coef
        self.next_weight = next_weight
        self.eps = float(eps)
        self.shared_scale = shared_scale

    def __call__(
        self,
        branch: torch.Tensor,
        residual: torch.Tensor,
        *,
        shared: torch.Tensor | None = None,
        residual_out: torch.Tensor | None = None,
        next_input: torch.Tensor | None = None,
        x_fp8: torch.Tensor | None = None,
        x_sf: torch.Tensor | None = None,
        shared_sf: torch.Tensor | None = None,
        shared_block_m: int = 1,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return ergo_residual_norm(
            branch,
            residual,
            post_weight=self.post_weight,
            branch_coef=self.branch_coef,
            residual_coef=self.residual_coef,
            next_weight=self.next_weight,
            eps=self.eps,
            shared=shared,
            shared_scale=self.shared_scale,
            residual_out=residual_out,
            next_input=next_input,
            x_fp8=x_fp8,
            x_sf=x_sf,
            shared_sf=shared_sf,
            shared_block_m=shared_block_m,
        )
