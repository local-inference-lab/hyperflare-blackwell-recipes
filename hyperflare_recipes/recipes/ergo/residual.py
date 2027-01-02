# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Prepared FP32 sandwich-norm and static gated-residual kernels for Ergo."""

from __future__ import annotations

from contextlib import nullcontext

import torch
from torch.fx.experimental.proxy_tensor import get_proxy_mode
import triton
import triton.language as tl

from hyperflare_recipes.components._cuda_device import cuda_device_context
from ignition.preparation.examples import declaration_tensor
from ignition.preparation.tensor_metadata import record_numeric_tensor
from ignition.preparation.triton import launch_triton, prepare_triton


def _launch_device_context(device, tensor):
    if torch.compiler.is_compiling() or get_proxy_mode() is not None:
        return nullcontext()
    return cuda_device_context(device, tensor=tensor)


def residual_coefficients(scale: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Precompute static FP32 branch and residual gate coefficients from checkpoint `.scale`.

    Computes ``branch = sigmoid(scale)`` and ``residual = sqrt(1 - sigmoid(scale)^2)`` using
    the cancellation-free large-scale form matching Transformers ``ErgoResidualGate`` and vLLM.
    """
    if scale.ndim != 1 or not scale.is_contiguous():
        raise ValueError("Ergo residual gate scale must be a contiguous 1D tensor")
    s = scale.float()
    branch = torch.sigmoid(s)
    residual = torch.where(
        s < 1.0,
        torch.sqrt(1.0 - branch * branch),
        branch * torch.sqrt(2.0 * torch.exp(-s) + torch.exp(-2.0 * s)),
    )
    return branch.contiguous(), residual.contiguous()


@triton.jit
def _initial_rms_norm_kernel(
    source_ptr,
    weight_ptr,
    output_ptr,
    HIDDEN: tl.constexpr,
    EPS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    mask = cols < HIDDEN
    offs = row * HIDDEN + cols
    x = tl.load(source_ptr + offs, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
    w = tl.load(weight_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    rstd = tl.rsqrt(tl.sum(x * x, axis=0) / HIDDEN + EPS)
    tl.store(output_ptr + offs, (x * rstd * w).to(tl.bfloat16), mask=mask)


@triton.jit
def _residual_boundary_kernel(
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
    HIDDEN: tl.constexpr,
    EPS: tl.constexpr,
    HAS_SHARED: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Apply optional shared-expert norm + BF16 add, post-norm, FP32 gated residual, and next pre-norm."""
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    mask = cols < HIDDEN
    offs = row * HIDDEN + cols
    branch = tl.load(branch_ptr + offs, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
    if HAS_SHARED:
        shared = tl.load(shared_ptr + offs, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
        shared_scale = tl.load(shared_scale_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        shared_rstd = tl.rsqrt(tl.sum(shared * shared, axis=0) / HIDDEN + EPS)
        shared_normed = (shared * shared_rstd * shared_scale).to(tl.bfloat16).to(tl.float32)
        branch = (branch + shared_normed).to(tl.bfloat16).to(tl.float32)
    post_weight = tl.load(post_weight_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    post_rstd = tl.rsqrt(tl.sum(branch * branch, axis=0) / HIDDEN + EPS)
    post_normed = branch * post_rstd * post_weight
    residual = tl.load(residual_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    branch_coef = tl.load(branch_coef_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    residual_coef = tl.load(residual_coef_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    updated = branch_coef * post_normed + residual_coef * residual
    tl.store(residual_out_ptr + offs, updated, mask=mask)
    next_weight = tl.load(next_weight_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    next_rstd = tl.rsqrt(tl.sum(updated * updated, axis=0) / HIDDEN + EPS)
    tl.store(next_input_ptr + offs, (updated * next_rstd * next_weight).to(tl.bfloat16), mask=mask)


class PreparedInitialRMSNorm:
    """Normalize FP32 token embeddings into the layer-0 BF16 attention input."""

    def __init__(self, source: torch.Tensor, weight: torch.Tensor, *, eps: float, examples=None):
        if (
            source.ndim != 2
            or source.dtype != torch.float32
            or not source.is_contiguous()
            or weight.shape != (source.shape[1],)
            or weight.dtype != torch.float32
            or not weight.is_contiguous()
            or weight.device != source.device
        ):
            raise ValueError("initial Ergo RMSNorm requires contiguous FP32 [tokens, hidden] input and FP32 weight")
        record_numeric_tensor(weight)
        self.weight = weight
        self.tokens, self.hidden = source.shape
        self.options = dict(
            HIDDEN=self.hidden,
            EPS=float(eps),
            BLOCK=triton.next_power_of_2(self.hidden),
            num_warps=16 if self.hidden >= 4096 else 8,
            enable_fp_fusion=False,
        )
        declarations = {} if examples is None else examples
        out = declaration_tensor(declarations, "ergo.initial_norm.out", (self.tokens, self.hidden), torch.bfloat16, source.device)
        with _launch_device_context(source.device, source):
            self.compiled = prepare_triton(
                _initial_rms_norm_kernel,
                (source, weight, out),
                (self.tokens, 1, 1),
                **self.options,
            ).compiled

    def __call__(self, source: torch.Tensor) -> torch.Tensor:
        out = torch.empty((self.tokens, self.hidden), dtype=torch.bfloat16, device=source.device)
        with _launch_device_context(source.device, source):
            launch_triton(
                _initial_rms_norm_kernel,
                self.compiled,
                (source, self.weight, out),
                (self.tokens, 1, 1),
                **self.options,
            )
        return out


class PreparedResidualBoundary:
    """Fused Ergo sublayer boundary outputting updated FP32 residual and next BF16 input."""

    def __init__(
        self,
        branch: torch.Tensor,
        residual: torch.Tensor,
        *,
        post_weight: torch.Tensor,
        branch_coef: torch.Tensor,
        residual_coef: torch.Tensor,
        next_weight: torch.Tensor,
        eps: float,
        shared_scale: torch.Tensor | None = None,
        examples=None,
    ):
        if (
            branch.ndim != 2
            or branch.dtype != torch.bfloat16
            or not branch.is_contiguous()
            or residual.shape != branch.shape
            or residual.dtype != torch.float32
            or not residual.is_contiguous()
            or residual.device != branch.device
        ):
            raise ValueError("Ergo residual boundary requires contiguous BF16 branch and FP32 residual of equal shape")
        hidden = branch.shape[1]
        for tensor, label in (
            (post_weight, "post_weight"),
            (branch_coef, "branch_coef"),
            (residual_coef, "residual_coef"),
            (next_weight, "next_weight"),
            *((() if shared_scale is None else ((shared_scale, "shared_scale"),))),
        ):
            if tensor.shape != (hidden,) or tensor.dtype != torch.float32 or not tensor.is_contiguous() or tensor.device != branch.device:
                raise ValueError(f"Ergo residual boundary {label} must be contiguous FP32 [{hidden}] on branch device")
            record_numeric_tensor(tensor)

        self.post_weight = post_weight
        self.branch_coef = branch_coef
        self.residual_coef = residual_coef
        self.next_weight = next_weight
        self.shared_scale = shared_scale
        self.has_shared = shared_scale is not None
        self.tokens, self.hidden = branch.shape
        self.options = dict(
            HIDDEN=self.hidden,
            EPS=float(eps),
            HAS_SHARED=self.has_shared,
            BLOCK=triton.next_power_of_2(self.hidden),
            num_warps=16 if self.hidden >= 4096 else 8,
            enable_fp_fusion=False,
        )
        declarations = {} if examples is None else examples
        shared_ex = (
            declaration_tensor(declarations, "ergo.boundary.shared", (self.tokens, self.hidden), torch.bfloat16, branch.device)
            if self.has_shared
            else branch
        )
        shared_scale_ex = shared_scale if self.has_shared else post_weight
        res_out = declaration_tensor(declarations, "ergo.boundary.residual_out", (self.tokens, self.hidden), torch.float32, branch.device)
        next_in = declaration_tensor(declarations, "ergo.boundary.next_in", (self.tokens, self.hidden), torch.bfloat16, branch.device)
        with _launch_device_context(branch.device, branch):
            self.compiled = prepare_triton(
                _residual_boundary_kernel,
                (
                    branch,
                    shared_ex,
                    shared_scale_ex,
                    post_weight,
                    branch_coef,
                    residual_coef,
                    residual,
                    next_weight,
                    res_out,
                    next_in,
                ),
                (self.tokens, 1, 1),
                **self.options,
            ).compiled

    def __call__(
        self,
        branch: torch.Tensor,
        residual: torch.Tensor,
        *,
        shared: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.has_shared != (shared is not None):
            raise ValueError("Ergo residual boundary shared argument must match its prepared specialization")
        residual_out = torch.empty((self.tokens, self.hidden), dtype=torch.float32, device=branch.device)
        next_input = torch.empty((self.tokens, self.hidden), dtype=torch.bfloat16, device=branch.device)
        with _launch_device_context(branch.device, branch):
            launch_triton(
                _residual_boundary_kernel,
                self.compiled,
                (
                    branch,
                    shared if self.has_shared else branch,
                    self.shared_scale if self.has_shared else self.post_weight,
                    self.post_weight,
                    self.branch_coef,
                    self.residual_coef,
                    residual,
                    self.next_weight,
                    residual_out,
                    next_input,
                ),
                (self.tokens, 1, 1),
                **self.options,
            )
        return residual_out, next_input
