# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Route normalization and weighted expert accumulation kernels."""

import math

import torch
import triton
import triton.language as tl

from ignition.preparation.tensor_metadata import record_numeric_tensor
from ignition.preparation.triton import launch_triton, prepare_triton


@triton.jit
def _normalize_weight_sum(routes, gain, weights, ids, valid_tokens, output,
                          HIDDEN: tl.constexpr, TOP_K: tl.constexpr, EXPERTS: tl.constexpr, EPS: tl.constexpr,
                          BLOCK: tl.constexpr):
    token = tl.program_id(0)
    columns = tl.arange(0, BLOCK)
    slots = tl.arange(0, TOP_K)
    valid = token < tl.load(valid_tokens)
    expert_ids = tl.load(ids + token * TOP_K + slots)
    route_valid = valid & (expert_ids >= 0) & (expert_ids < EXPERTS)
    x = tl.load(routes + (token * TOP_K + slots[:, None]) * HIDDEN + columns[None, :],
                mask=route_valid[:, None] & (columns[None, :] < HIDDEN), other=0).to(tl.float32)
    scale = tl.load(gain + columns, mask=columns < HIDDEN, other=0).to(tl.float32)
    # The centered gain addition and the scaled input each round to BF16.
    scale = (1.0 + scale).to(tl.bfloat16).to(tl.float32)
    x = (x * scale[None, :]).to(tl.bfloat16).to(tl.float32)
    variance = tl.sum(x * x, axis=1) / HIDDEN
    normalized = (x * tl.rsqrt(variance[:, None] + EPS)).to(tl.bfloat16).to(tl.float32)
    weight = tl.load(weights + token * TOP_K + slots)
    weighted = (normalized * weight[:, None]).to(tl.bfloat16).to(tl.float32)
    remaining = tl.where(route_valid, expert_ids, 2147483647)
    total = tl.full((BLOCK,), 0, tl.float32)
    # Canonical expert traversal accumulates one BF16 contribution per expert ID.
    for _ in range(TOP_K):
        first = tl.min(remaining, axis=0)
        selected = (remaining == first) & (remaining < EXPERTS) & route_valid
        contribution = tl.sum(tl.where(selected[:, None], weighted, 0.), axis=0)
        total = (total + contribution).to(tl.bfloat16).to(tl.float32)
        remaining = tl.where(selected, 2147483647, remaining)
    tl.store(output + token * HIDDEN + columns, total, mask=columns < HIDDEN)


class PreparedRouteFinalizer:
    """Normalize replicated raw routes before applying FP32 routing weights."""

    def __init__(self, routes, gain, weights, ids, valid_tokens, output, *, eps, num_experts):
        if (routes.ndim != 3 or routes.dtype != torch.bfloat16 or gain.dtype != torch.bfloat16
                or weights.dtype != torch.float32 or weights.shape != routes.shape[:2]
                or ids.shape != weights.shape or gain.shape != routes.shape[2:]
                or output.shape != (routes.shape[0], routes.shape[2]) or output.dtype != routes.dtype
                or ids.dtype != torch.int32 or valid_tokens.dtype != torch.int32 or valid_tokens.numel() != 1
                or type(num_experts) is not int or num_experts <= 0
                or not routes.shape[1] or routes.shape[1] & (routes.shape[1] - 1)
                or any(t.device != routes.device or not t.is_contiguous()
                       for t in (routes, gain, weights, ids, valid_tokens, output))):
            raise ValueError("route finalization requires BF16 routes/gain/output and FP32 routing weights")
        self.output = output
        self.kernel = prepare_triton(_normalize_weight_sum,
            (routes, gain, weights, ids, valid_tokens, output, routes.shape[2], routes.shape[1],
             num_experts, eps, triton.next_power_of_2(routes.shape[2])), (routes.shape[0], 1, 1), num_warps=8,
            enable_fp_fusion=False)

    def functional(self):
        self.output_shape = tuple(self.output.shape)
        self.output = None
        self.kernel.args = tuple(None if index in (0, 2, 3, 4, 5) else value
                                 for index, value in enumerate(self.kernel.args))
        return self

    def run(self, routes, weights, ids, num_valid_tokens):
        output = torch.empty(self.output_shape, dtype=routes.dtype, device=routes.device)
        args = list(self.kernel.args)
        args[0], args[2], args[3], args[4], args[5] = routes, weights, ids, num_valid_tokens, output
        operation = self.kernel
        launch_triton(operation.kernel, operation.compiled, tuple(args), operation.grid, **operation.options)
        return output

    def __call__(self):
        self.kernel()
        return self.output


@triton.jit
def _per_expert_norm_weight_sum(routes, scales, weights, ids, valid_tokens, output,
                                HIDDEN: tl.constexpr, TOP_K: tl.constexpr, EXPERTS: tl.constexpr,
                                EPS: tl.constexpr, BLOCK: tl.constexpr):
    token = tl.program_id(0).to(tl.int64)
    columns = tl.arange(0, BLOCK)
    in_bounds = columns < HIDDEN
    acc = tl.full((BLOCK,), 0.0, tl.float32)
    if token < tl.load(valid_tokens).to(tl.int64):
        for slot in tl.static_range(TOP_K):
            route_index = token * TOP_K + slot
            expert = tl.load(ids + route_index).to(tl.int64)
            if (expert >= 0) & (expert < EXPERTS):
                x = tl.load(routes + route_index * HIDDEN + columns, mask=in_bounds, other=0.0).to(tl.float32)
                rstd = tl.rsqrt(tl.sum(x * x, axis=0) / HIDDEN + EPS)
                scale = tl.load(scales + expert * HIDDEN + columns, mask=in_bounds, other=0.0).to(tl.float32)
                # Round each normalized route to BF16 before FP32 route weighting to match canonical per-expert RMSNorm.
                normed = (x * rstd * scale).to(tl.bfloat16).to(tl.float32)
                weight = tl.load(weights + route_index)
                acc += normed * weight
    tl.store(output + token * HIDDEN + columns, acc.to(tl.bfloat16), mask=in_bounds)


class PreparedPerExpertRouteFinalizer:
    """Apply per-expert FP32 RMSNorm to reduced routes and accumulate weighted outputs in FP32."""

    def __init__(self, routes, scales, weights, ids, valid_tokens, output, *, eps, num_experts=None):
        expected_experts = scales.shape[0] if (num_experts is None and scales.ndim == 2) else num_experts
        if (routes.ndim != 3 or routes.shape[0] <= 0 or routes.shape[1] <= 0 or routes.shape[2] <= 0
                or routes.dtype != torch.bfloat16
                or scales.ndim != 2 or scales.dtype != torch.float32
                or type(expected_experts) is not int or expected_experts <= 0
                or scales.shape != (expected_experts, routes.shape[2])
                or weights.dtype != torch.float32 or weights.shape != routes.shape[:2]
                or ids.dtype != torch.int32 or ids.shape != routes.shape[:2]
                or valid_tokens.dtype != torch.int32 or valid_tokens.numel() != 1
                or output.dtype != routes.dtype or output.shape != (routes.shape[0], routes.shape[2])
                or not isinstance(eps, (int, float)) or isinstance(eps, bool)
                or not math.isfinite(eps) or eps <= 0
                or any(t.device != routes.device or not t.is_contiguous()
                       for t in (routes, scales, weights, ids, valid_tokens, output))):
            raise ValueError(
                "per-expert route finalization requires contiguous BF16 routes/output, "
                "FP32 scales and routing weights, Int32 route ids and valid_tokens, and positive eps"
            )
        record_numeric_tensor(scales)
        self.output = output
        self.output_shape = tuple(output.shape)
        self.kernel = prepare_triton(
            _per_expert_norm_weight_sum,
            (routes, scales, weights, ids, valid_tokens, output, routes.shape[2], routes.shape[1],
             expected_experts, float(eps), triton.next_power_of_2(routes.shape[2])),
            (routes.shape[0], 1, 1),
            num_warps=8,
            enable_fp_fusion=False,
        )

    def functional(self):
        if self.output is not None:
            self.output_shape = tuple(self.output.shape)
            self.output = None
        self.kernel.args = tuple(None if index in (0, 2, 3, 4, 5) else value
                                 for index, value in enumerate(self.kernel.args))
        return self

    def run(self, routes, weights, ids, valid_tokens, output=None):
        if output is None:
            output = torch.empty(self.output_shape, dtype=routes.dtype, device=routes.device)
        elif (
            tuple(output.shape) != self.output_shape
            or output.dtype != routes.dtype
            or output.device != routes.device
            or not output.is_contiguous()
        ):
            raise ValueError("route finalizer output must match the declared contiguous BF16 output")
        args = list(self.kernel.args)
        args[0], args[2], args[3], args[4], args[5] = routes, weights, ids, valid_tokens, output
        operation = self.kernel
        launch_triton(operation.kernel, operation.compiled, tuple(args), operation.grid, **operation.options)
        return output

    def __call__(self, routes=None, weights=None, ids=None, valid_tokens=None):
        operands = (routes, weights, ids, valid_tokens)
        if all(value is None for value in operands):
            if self.output is None:
                raise ValueError("functional per-expert route finalizer requires runtime route operands")
            self.kernel()
            return self.output
        if any(value is None for value in operands):
            raise TypeError("per-expert route finalizer requires either no arguments or all four runtime operands")
        return self.run(routes, weights, ids, valid_tokens)
