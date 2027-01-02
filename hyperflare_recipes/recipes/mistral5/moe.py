# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Prepared Shortcut Latent MoE layers for Mistral 5 (routed W4A8 + shared MXFP8 or BF16)."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice
from b12x.decode import Mistral5CompactMoEWeights
from b12x.preparation import PreparationSession

from hyperflare_recipes.components.collectives import PreparedAllReduce
from hyperflare_recipes.components.linear import UnquantizedProjection, prepare_projection
from hyperflare_recipes.components.moe import PreparedRoutedExperts, PreparedRouter, RouterScratch
from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.components.rms_norm import PreparedRMSNorm
from ignition.preparation.scratch import ScratchArena
from ignition.preparation.tensor_metadata import record_numeric_tensor
from ignition.preparation.triton import launch_triton, prepare_triton

from .config import MoEConfig
from .mlp import PreparedUngatedMLP, UngatedMLPScratch
from .persistent_routed import PreparedMistral5CompactPrefillExperts
from .weights import LatentMoEWeights

_INT64_MIN = tl.constexpr(-(2**63))


def can_pack_fused_moe_all_reduce(latent_dim: int, hidden: int) -> bool:
    """Return True when BF16 routed latent and shared widths satisfy 16-byte slice alignment."""
    return latent_dim % 8 == 0 and hidden % 8 == 0


def collective_runtime_max_bytes(runtime) -> int | None:
    """Return the maximum payload bytes supported by ``runtime``, or None when unbounded/untyped."""
    if runtime is None:
        return None
    caps: list[int] = []
    for attr in ("max_size", "pipe_bytes", "max_bytes"):
        val = getattr(runtime, attr, None)
        if isinstance(val, int) and not isinstance(val, bool) and val > 0:
            caps.append(val)
    if caps:
        return max(caps)
    for_stream = getattr(runtime, "for_stream", None)
    if callable(for_stream):
        try:
            channel = for_stream()
        except Exception:
            channel = None
        if channel is not None:
            for attr in ("max_size", "eager_buffer_bytes"):
                val = getattr(channel, attr, None)
                if isinstance(val, int) and not isinstance(val, bool) and val > 0:
                    caps.append(val)
    return min(caps) if caps else None


def can_fuse_moe_all_reduce(
    *,
    world_size: int,
    tokens: int,
    latent_dim: int,
    hidden: int,
    runtime,
) -> bool:
    """Return True when TP > 1 routed and shared MoE BF16 payloads fit one aligned all-reduce."""
    if world_size <= 1 or runtime is None or not can_pack_fused_moe_all_reduce(latent_dim, hidden):
        return False
    max_bytes = collective_runtime_max_bytes(runtime)
    fused_bytes = tokens * (latent_dim + hidden) * 2
    return max_bytes is None or fused_bytes <= max_bytes


def _aliases_slice(tensor: torch.Tensor, base: torch.Tensor, byte_offset: int = 0) -> bool:
    """Return True when ``tensor`` starts at ``base + byte_offset``, safe under FakeTensor and make_fx."""
    from torch._subclasses.fake_tensor import FakeTensor
    from torch.fx.experimental.proxy_tensor import get_proxy_mode

    if tensor.device != base.device:
        return False
    if (
        isinstance(tensor, FakeTensor)
        or isinstance(base, FakeTensor)
        or tensor.is_meta
        or base.is_meta
        or torch.compiler.is_compiling()
        or get_proxy_mode() is not None
    ):
        return (
            tensor.untyped_storage()._cdata == base.untyped_storage()._cdata
            and tensor.storage_offset() * tensor.element_size()
            == base.storage_offset() * base.element_size() + byte_offset
        )
    return tensor.data_ptr() == base.data_ptr() + byte_offset


@triton.jit
def _rms_norm_slice_kernel(
    x_ptr,
    w_ptr,
    out_ptr,
    x_stride,
    out_stride,
    DIM: tl.constexpr,
    COL_START: tl.constexpr,
    COL_END: tl.constexpr,
    EPS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Exact full-row FP32 RMSNorm writing only the rank-local [COL_START, COL_END) slice."""
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    mask = cols < DIM
    x = tl.load(x_ptr + row * x_stride + cols, mask=mask, other=0.0).to(tl.float32)
    w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    var = libdevice.div_rn(tl.sum(x * x, axis=0), tl.full([], DIM, tl.float32))
    out = (x * libdevice.rsqrt(var + EPS) * w).to(tl.bfloat16)
    in_shard = mask & (cols >= COL_START) & (cols < COL_END)
    tl.store(out_ptr + row * out_stride + (cols - COL_START), out, mask=in_shard)


class _PreparedRMSNormSlice:
    """Prepared rank-local RMSNorm slice for K-sharded routed_expert_up_proj."""

    def __init__(
        self,
        source: torch.Tensor,
        weight: torch.Tensor,
        output: torch.Tensor,
        *,
        col_start: int,
        col_end: int,
        eps: float,
    ) -> None:
        self.source: torch.Tensor | None = source
        self.weight = weight.contiguous()
        self.output: torch.Tensor | None = output
        self.device = source.device
        self.tokens = int(source.shape[0])
        self.dim = int(source.shape[1])
        self.col_start = int(col_start)
        self.col_end = int(col_end)
        self.slice_cols = self.col_end - self.col_start
        self._output_layout: tuple[tuple[int, ...], tuple[int, ...], torch.dtype] | None = None
        self._grid = (self.tokens, 1, 1)
        self._options = dict(
            DIM=self.dim,
            COL_START=self.col_start,
            COL_END=self.col_end,
            EPS=float(eps),
            BLOCK=triton.next_power_of_2(self.dim),
            num_warps=4,
            enable_fp_fusion=False,
        )
        self._compiled = prepare_triton(
            _rms_norm_slice_kernel,
            (
                source,
                self.weight,
                output,
                int(source.stride(0)),
                int(output.stride(0)),
            ),
            self._grid,
            **self._options,
        ).compiled

    def functional(self, *, session: PreparationSession | None = None) -> _PreparedRMSNormSlice:
        del session
        if self.output is not None:
            self._output_layout = (tuple(self.output.shape), tuple(self.output.stride()), self.output.dtype)
            self.source = None
            self.output = None
        return self

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        out = self.output
        if out is None:
            assert self._output_layout is not None
            shape, stride, dtype = self._output_layout
            out = torch.empty_strided(shape, stride, dtype=dtype, device=self.device)
        launch_triton(
            _rms_norm_slice_kernel,
            self._compiled,
            (x, self.weight, out, int(x.stride(0)), int(out.stride(0))),
            self._grid,
            **self._options,
        )
        return out


@triton.jit
def _logit_bias_sigmoid_topk_kernel(
    logits_ptr,
    bias_ptr,
    valid_tokens_ptr,
    selected_logits_ptr,
    topk_ids_ptr,
    topk_weights_ptr,
    LOGITS_STRIDE: tl.constexpr,
    SELECTED_LOGITS_STRIDE: tl.constexpr,
    TOPK_IDS_STRIDE: tl.constexpr,
    TOPK_WEIGHTS_STRIDE: tl.constexpr,
    NUM_EXPERTS: tl.constexpr,
    TOP_K: tl.constexpr,
    ROUTED_SCALE: tl.constexpr,
    HAS_VALID_TOKENS: tl.constexpr,
    BLOCK_E: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """Normalized sigmoid routing with logit-space load-balancing bias and smallest-ID tie breaking."""
    row = tl.program_id(0).to(tl.int64)
    k_cols = tl.arange(0, BLOCK_K)
    k_mask = k_cols < TOP_K
    if HAS_VALID_TOKENS:
        valid_tokens = tl.load(valid_tokens_ptr).to(tl.int64)
        if row >= valid_tokens:
            tl.store(selected_logits_ptr + row * SELECTED_LOGITS_STRIDE + k_cols, 0.0, mask=k_mask)
            tl.store(topk_ids_ptr + row * TOPK_IDS_STRIDE + k_cols, -1, mask=k_mask)
            tl.store(topk_weights_ptr + row * TOPK_WEIGHTS_STRIDE + k_cols, 0.0, mask=k_mask)
            return

    row_ptr = logits_ptr + row * LOGITS_STRIDE
    cols = tl.arange(0, BLOCK_E)
    col_mask = cols < NUM_EXPERTS
    logits = tl.load(row_ptr + cols, mask=col_mask, other=0.0).to(tl.float32)
    bias = tl.load(bias_ptr + cols, mask=col_mask, other=0.0).to(tl.float32)
    keys = logits + bias
    valid_key = col_mask & (keys == keys)
    safe_keys = tl.where(valid_key, keys, float("-inf"))
    bits = safe_keys.to(tl.int32, bitcast=True)
    ordered = tl.where(bits < 0, bits ^ 0x7FFFFFFF, bits)
    packed = (ordered.to(tl.int64) << 32) | (BLOCK_E - 1 - cols).to(tl.int64)
    packed = tl.where(valid_key, packed, _INT64_MIN)

    topk_ids = tl.full((BLOCK_K,), -1, dtype=tl.int32)
    for k in tl.static_range(TOP_K):
        best = tl.max(packed, axis=0)
        best_valid = best != _INT64_MIN
        packed = tl.where(best_valid & (packed == best), _INT64_MIN, packed)
        best_id = tl.where(best_valid, (BLOCK_E - 1 - (best & 0x7FFFFFFF)).to(tl.int32), -1)
        topk_ids = tl.where(k_cols == k, best_id, topk_ids)

    valid_sel = k_mask & (topk_ids >= 0) & (topk_ids < NUM_EXPERTS)
    safe_ids = tl.where(valid_sel, topk_ids, 0)
    sel_logits = tl.load(row_ptr + safe_ids, mask=valid_sel, other=0.0).to(tl.float32)
    raw_weights = tl.where(valid_sel, tl.sigmoid(sel_logits), 0.0)
    weight_sum = tl.sum(raw_weights, axis=0)
    weights = tl.where(valid_sel & (weight_sum > 0.0), raw_weights / weight_sum * ROUTED_SCALE, 0.0)

    tl.store(selected_logits_ptr + row * SELECTED_LOGITS_STRIDE + k_cols, sel_logits, mask=k_mask)
    tl.store(topk_ids_ptr + row * TOPK_IDS_STRIDE + k_cols, topk_ids, mask=k_mask)
    tl.store(topk_weights_ptr + row * TOPK_WEIGHTS_STRIDE + k_cols, weights, mask=k_mask)


class _PreparedLogitBiasRouter:
    """Prepared normalized-sigmoid top-k router selecting by ``logits + correction_bias``.

    Weights are normalized unbiased ``sigmoid(logits) * routed_scaling_factor``;
    padded rows at or beyond ``num_valid_tokens`` receive expert ID ``-1`` and
    zero weights.
    """

    def __init__(
        self,
        logits: torch.Tensor,
        scratch: RouterScratch,
        *,
        routed_scaling_factor: float,
        correction_bias: torch.Tensor,
        num_valid_tokens: torch.Tensor | None = None,
    ) -> None:
        if logits.ndim != 2 or logits.dtype not in (torch.bfloat16, torch.float32) or logits.stride(1) != 1:
            raise ValueError("router logits must be BF16 or FP32 [tokens, experts] with contiguous expert columns")
        tokens, experts = (int(d) for d in logits.shape)
        shape = scratch.ids.shape
        if len(shape) != 2 or shape[0] != tokens or not 0 < shape[1] <= experts <= 1024:
            raise ValueError("router output geometry must match tokens and top_k <= experts <= 1024")
        top_k = int(shape[1])
        for tensor, dtype in (
            (scratch.selected_logits, torch.float32),
            (scratch.ids, torch.int32),
            (scratch.weights, torch.float32),
        ):
            if (
                tensor.shape != shape
                or tensor.dtype != dtype
                or tensor.device != logits.device
                or tensor.stride(1) != 1
            ):
                raise ValueError("router outputs require matched shapes, native dtypes/device, and contiguous columns")
        if (
            correction_bias.ndim != 1
            or int(correction_bias.shape[0]) != experts
            or correction_bias.dtype not in (torch.bfloat16, torch.float32)
            or not correction_bias.is_contiguous()
            or correction_bias.device != logits.device
        ):
            raise ValueError("logit-space router correction_bias must be contiguous 1D BF16/FP32 [experts] on device")
        if num_valid_tokens is not None and (
            num_valid_tokens.numel() != 1
            or num_valid_tokens.dtype not in (torch.int32, torch.int64)
            or num_valid_tokens.device != logits.device
        ):
            raise ValueError("router num_valid_tokens must be a 1-element int32/int64 tensor on the logits device")

        self.logits: torch.Tensor | None = logits
        self.scratch: RouterScratch | None = scratch
        self.device = logits.device
        self.dtype = logits.dtype
        self.shape = tuple(logits.shape)
        self.stride = tuple(logits.stride())
        self.correction_bias = correction_bias
        self._has_valid_tokens = num_valid_tokens is not None
        self._valid_tokens_dtype = None if num_valid_tokens is None else num_valid_tokens.dtype
        self._bound_valid_tokens = num_valid_tokens
        self._dummy_valid_tokens = (
            correction_bias.view(torch.int32)[:1]
            if correction_bias.dtype == torch.float32
            else torch.zeros((1,), dtype=torch.int32, device=logits.device)
        )
        self._output_layouts: tuple[tuple[tuple[int, ...], tuple[int, ...], torch.dtype], ...] | None = None

        self._grid = (tokens, 1, 1)
        self._options = dict(
            LOGITS_STRIDE=int(logits.stride(0)),
            SELECTED_LOGITS_STRIDE=int(scratch.selected_logits.stride(0)),
            TOPK_IDS_STRIDE=int(scratch.ids.stride(0)),
            TOPK_WEIGHTS_STRIDE=int(scratch.weights.stride(0)),
            NUM_EXPERTS=experts,
            TOP_K=top_k,
            ROUTED_SCALE=float(routed_scaling_factor),
            HAS_VALID_TOKENS=self._has_valid_tokens,
            BLOCK_E=triton.next_power_of_2(experts),
            BLOCK_K=max(triton.next_power_of_2(top_k), 2),
            num_warps=4,
        )
        valid_arg = self._dummy_valid_tokens if num_valid_tokens is None else num_valid_tokens
        self._compiled = prepare_triton(
            _logit_bias_sigmoid_topk_kernel,
            (
                logits,
                correction_bias,
                valid_arg,
                scratch.selected_logits,
                scratch.ids,
                scratch.weights,
            ),
            self._grid,
            **self._options,
        ).compiled

    def functional(self, *, session: PreparationSession) -> _PreparedLogitBiasRouter:
        """Return route destinations allocated within the traced forward."""
        del session
        if self.scratch is not None:
            self._output_layouts = tuple(
                (tuple(t.shape), tuple(t.stride()), t.dtype)
                for t in (self.scratch.selected_logits, self.scratch.ids, self.scratch.weights)
            )
            self._bound_valid_tokens = None
            self.logits = None
            self.scratch = None
        return self

    def __call__(
        self,
        logits: torch.Tensor,
        *,
        num_valid_tokens: torch.Tensor | None = None,
    ) -> RouterScratch | None:
        if (
            logits.dtype != self.dtype
            or tuple(logits.shape) != self.shape
            or tuple(logits.stride()) != self.stride
            or logits.device != self.device
        ):
            raise ValueError("router logits must preserve the prepared dtype, shape, strides, and device")
        scratch = self.scratch
        if scratch is None:
            assert self._output_layouts is not None
            scratch = RouterScratch(
                *(
                    torch.empty_strided(shape, stride, dtype=dtype, device=self.device)
                    for shape, stride, dtype in self._output_layouts
                )
            )
            if self._has_valid_tokens:
                if num_valid_tokens is None:
                    raise ValueError("functional router requires num_valid_tokens")
                if (
                    num_valid_tokens.numel() != 1
                    or num_valid_tokens.dtype != self._valid_tokens_dtype
                    or num_valid_tokens.device != self.device
                ):
                    raise ValueError("functional router num_valid_tokens must preserve prepared dtype and device")
                valid_arg = num_valid_tokens
            else:
                if num_valid_tokens is not None:
                    raise ValueError("router was prepared without num_valid_tokens")
                valid_arg = self._dummy_valid_tokens
        else:
            if num_valid_tokens is not None and num_valid_tokens is not self._bound_valid_tokens:
                raise ValueError("Runtime num_valid_tokens override requires functional router")
            valid_arg = self._dummy_valid_tokens if self._bound_valid_tokens is None else self._bound_valid_tokens

        launch_triton(
            _logit_bias_sigmoid_topk_kernel,
            self._compiled,
            (
                logits,
                self.correction_bias,
                valid_arg,
                scratch.selected_logits,
                scratch.ids,
                scratch.weights,
            ),
            self._grid,
            **self._options,
        )
        if self.scratch is None:
            return scratch
        return None


@dataclass(frozen=True)
class LatentMoEScratch:
    """Caller-owned graph scratch reusable across serialized Shortcut Latent MoE layers."""

    router_logits: torch.Tensor
    routes: RouterScratch
    latent: torch.Tensor
    expert_out: torch.Tensor
    reduced_expert_out: torch.Tensor
    normed_latent: torch.Tensor
    routed_output: torch.Tensor
    shared: UngatedMLPScratch
    reduced_shared_output: torch.Tensor
    fused_ar_in: torch.Tensor | None = None
    fused_ar_out: torch.Tensor | None = None
    tiered_local_ids: torch.Tensor | None = None
    tiered_local_weights: torch.Tensor | None = None
    tiered_prefill_acc: torch.Tensor | None = None

    @classmethod
    def allocate(
        cls,
        tokens: int,
        hidden: int,
        moe: MoEConfig,
        device: torch.device | str,
        *,
        world_size: int = 1,
        routed_buffers=None,
        shared_buffers=None,
        allocate_w2_mx: bool = False,
        allocate_intermediate: bool | None = None,
        allocate_tiered_scratch: bool = False,
        allocate_tiered_prefill_acc: bool = False,
    ) -> LatentMoEScratch:
        if type(tokens) is not int or tokens <= 0:
            raise ValueError("LatentMoEScratch token capacity must be a positive integer")
        if world_size <= 0 or moe.shared_intermediate_dim % world_size:
            raise ValueError(
                f"shared_intermediate_dim={moe.shared_intermediate_dim} must be divisible by world_size={world_size}"
            )

        def make_routed(shape: tuple[int, ...], dtype: torch.dtype) -> torch.Tensor:
            if routed_buffers is None:
                return torch.zeros(shape, dtype=dtype, device=device)
            return routed_buffers.zeros(shape, dtype)

        def make_shared(shape: tuple[int, ...], dtype: torch.dtype) -> torch.Tensor:
            if shared_buffers is None:
                return torch.zeros(shape, dtype=dtype, device=device)
            return shared_buffers.zeros(shape, dtype)

        d_lat = moe.expert_latent_dim
        pack_fused_ar = (
            world_size > 1
            and routed_buffers is shared_buffers
            and can_pack_fused_moe_all_reduce(d_lat, hidden)
        )
        if pack_fused_ar:
            # Pack routed latent output and shared expert output into disjoint, contiguous
            # slices of one flat BF16 buffer so TP > 1 can reduce both in one all-reduce.
            fused_ar_in: torch.Tensor | None = make_routed((tokens * (d_lat + hidden),), torch.bfloat16)
            fused_ar_out: torch.Tensor | None = make_routed((tokens * (d_lat + hidden),), torch.bfloat16)
            expert_out = fused_ar_in[: tokens * d_lat].view(tokens, d_lat)
            shared_output_view = fused_ar_in[tokens * d_lat :].view(tokens, hidden)
            reduced_expert_out = fused_ar_out[: tokens * d_lat].view(tokens, d_lat)
            reduced_shared_output = fused_ar_out[tokens * d_lat :].view(tokens, hidden)
            shared = UngatedMLPScratch.allocate(
                tokens,
                hidden,
                moe.shared_intermediate_dim // world_size,
                device,
                buffers=shared_buffers,
                allocate_w2_mx=allocate_w2_mx,
                allocate_intermediate=allocate_intermediate,
                output=shared_output_view,
            )
        else:
            fused_ar_in = None
            fused_ar_out = None
            expert_out = make_routed((tokens, d_lat), torch.bfloat16)
            reduced_expert_out = (
                expert_out if world_size == 1 else make_routed((tokens, d_lat), torch.bfloat16)
            )
            shared = UngatedMLPScratch.allocate(
                tokens,
                hidden,
                moe.shared_intermediate_dim // world_size,
                device,
                buffers=shared_buffers,
                allocate_w2_mx=allocate_w2_mx,
                allocate_intermediate=allocate_intermediate,
            )
            reduced_shared_output = shared.output if world_size == 1 else make_shared((tokens, hidden), torch.bfloat16)
        return cls(
            router_logits=make_routed((tokens, moe.num_experts), torch.float32),
            routes=RouterScratch.allocate(
                tokens,
                device,
                experts=moe.num_experts,
                top_k=moe.num_experts_per_tok,
                buffers=routed_buffers,
            ),
            latent=make_routed((tokens, d_lat), torch.bfloat16),
            expert_out=expert_out,
            reduced_expert_out=reduced_expert_out,
            normed_latent=make_routed((tokens, d_lat), torch.bfloat16),
            routed_output=make_routed((tokens, hidden), torch.bfloat16),
            shared=shared,
            reduced_shared_output=reduced_shared_output,
            fused_ar_in=fused_ar_in,
            fused_ar_out=fused_ar_out,
            tiered_local_ids=(
                make_routed((tokens, moe.num_experts_per_tok), torch.int32) if allocate_tiered_scratch else None
            ),
            tiered_local_weights=(
                make_routed((tokens, moe.num_experts_per_tok), torch.float32) if allocate_tiered_scratch else None
            ),
            tiered_prefill_acc=(
                make_routed((tokens, d_lat), torch.float32) if allocate_tiered_prefill_acc else None
            ),
        )

    def rows(self, tokens: int) -> LatentMoEScratch:
        if type(tokens) is not int or not 0 < tokens <= self.router_logits.shape[0]:
            raise ValueError("LatentMoEScratch rows exceed allocated capacity")
        if self.fused_ar_in is not None and self.fused_ar_out is not None:
            d_lat = int(self.expert_out.shape[1])
            hidden = int(self.shared.output.shape[1])
            total_elems = tokens * (d_lat + hidden)
            fused_ar_in: torch.Tensor | None = self.fused_ar_in[:total_elems]
            fused_ar_out: torch.Tensor | None = self.fused_ar_out[:total_elems]
            expert_out = fused_ar_in[: tokens * d_lat].view(tokens, d_lat)
            shared_output = fused_ar_in[tokens * d_lat :].view(tokens, hidden)
            reduced_expert_out = fused_ar_out[: tokens * d_lat].view(tokens, d_lat)
            reduced_shared_output = fused_ar_out[tokens * d_lat :].view(tokens, hidden)
            shared = UngatedMLPScratch(
                self.shared.projected[:tokens],
                None if self.shared.intermediate is None else self.shared.intermediate[:tokens],
                shared_output,
                w2_mx=None if self.shared.w2_mx is None else self.shared.w2_mx.rows(tokens),
            )
        else:
            fused_ar_in = None
            fused_ar_out = None
            expert_out = self.expert_out[:tokens]
            reduced_expert_out = self.reduced_expert_out[:tokens]
            shared = self.shared.rows(tokens)
            reduced_shared_output = self.reduced_shared_output[:tokens]
        return LatentMoEScratch(
            router_logits=self.router_logits[:tokens],
            routes=self.routes.rows(tokens),
            latent=self.latent[:tokens],
            expert_out=expert_out,
            reduced_expert_out=reduced_expert_out,
            normed_latent=self.normed_latent[:tokens],
            routed_output=self.routed_output[:tokens],
            shared=shared,
            reduced_shared_output=reduced_shared_output,
            fused_ar_in=fused_ar_in,
            fused_ar_out=fused_ar_out,
            tiered_local_ids=None if self.tiered_local_ids is None else self.tiered_local_ids[:tokens],
            tiered_local_weights=None if self.tiered_local_weights is None else self.tiered_local_weights[:tokens],
            tiered_prefill_acc=None if self.tiered_prefill_acc is None else self.tiered_prefill_acc[:tokens],
        )

    def slice_rows(self, start: int, end: int) -> LatentMoEScratch:
        """Return a contiguous ``[start, end)`` row slice."""
        return LatentMoEScratch(
            router_logits=self.router_logits[start:end],
            routes=RouterScratch(
                self.routes.selected_logits[start:end],
                self.routes.ids[start:end],
                self.routes.weights[start:end],
            ),
            latent=self.latent[start:end],
            expert_out=self.expert_out[start:end],
            reduced_expert_out=self.reduced_expert_out[start:end],
            normed_latent=self.normed_latent[start:end],
            routed_output=self.routed_output[start:end],
            shared=self.shared.slice_rows(start, end),
            reduced_shared_output=self.reduced_shared_output[start:end],
            tiered_local_ids=None if self.tiered_local_ids is None else self.tiered_local_ids[start:end],
            tiered_local_weights=None if self.tiered_local_weights is None else self.tiered_local_weights[start:end],
            tiered_prefill_acc=None if self.tiered_prefill_acc is None else self.tiered_prefill_acc[start:end],
        )


class PreparedLatentMoE:
    """Prepared Mistral 5 Shortcut Latent MoE with decoupled routed and shared execution.

    With ``shortcut_moe_pos1=True``, the routed branch consumes the pre-mixer
    shortcut wide-residual read and can execute concurrently with the mixer on a
    side stream, while the shared expert consumes the post-mixer FFN read.

    Routed path:
      ``gate [num_experts, dim]`` (FP32 logits) -> normalized sigmoid with
      score-space or logit-space ``router_biases`` (``top_k``, ``routed_scale``);
      ``routed_expert_down_proj [d_lat, dim]`` -> ``b12x.moe.fused_moe`` W4A8
      ``clamped_relu2`` -> TP all-reduce (``d_lat``-wide when TP > 1)
      -> ``routed_expert_norm`` RMSNorm(``d_lat``) -> ``routed_expert_up_proj [dim, d_lat]``.

    Shared path:
      ``PreparedUngatedMLP`` (``shared_intermediate_dim // tp``, MXFP8 or BF16,
      ``clamped_relu2``) -> TP all-reduce (when TP > 1).
    """

    def __init__(
        self,
        weights: LatentMoEWeights,
        moe: MoEConfig,
        shortcut_source: torch.Tensor,
        ffn_source: torch.Tensor,
        scratch: LatentMoEScratch,
        *,
        session: PreparationSession,
        name: str,
        routed_workspace: ScratchArena | torch.Tensor | None,
        shared_workspace: ScratchArena | torch.Tensor | None = None,
        clamp_scale: float = 16.0,
        norm_eps: float = 1e-5,
        num_valid_tokens: torch.Tensor | None = None,
        shared_encoded=None,
        activation_mode: str = "auto",
        reserve_sms: int = 0,
        runtime=None,
        coordinator=None,
        fuse_all_reduce: bool = False,
        shard: TensorParallelShard | None = None,
    ) -> None:
        if moe.renorm_strategy != "NORMALIZED_SIGMOID":
            raise ValueError(f"Unsupported MoE renorm_strategy: {moe.renorm_strategy!r}")
        if moe.router_bias_space not in ("score", "logit"):
            raise ValueError(
                f"PreparedLatentMoE requires 'score' or 'logit' router bias space, got {moe.router_bias_space!r}"
            )
        if shortcut_source.ndim != 2 or ffn_source.ndim != 2:
            raise ValueError("PreparedLatentMoE sources must be 2D [tokens, dim] tensors")
        if shortcut_source.shape != ffn_source.shape or shortcut_source.dtype != torch.bfloat16:
            raise ValueError("PreparedLatentMoE requires matching BF16 shortcut and FFN sources")
        is_offloaded = bool(getattr(weights.experts, "_is_offloaded_layer_scales", False))
        is_compact = isinstance(weights.experts, Mistral5CompactMoEWeights)
        if not is_offloaded and not is_compact and not hasattr(weights.experts, "plan"):
            raise TypeError(
                "PreparedLatentMoE requires b12x-prepared experts (load with prepare_b12x=True), "
                "Mistral5CompactMoEWeights, or OffloadedLayerScales"
            )

        self.weights = weights
        self.moe = moe
        self.device = shortcut_source.device
        self.tokens = int(shortcut_source.shape[0])
        self.hidden = int(shortcut_source.shape[1])
        self.scratch = scratch
        self.num_valid_tokens = num_valid_tokens
        shared_ws = routed_workspace if shared_workspace is None else shared_workspace
        has_tp = runtime is not None and getattr(runtime, "world_size", 1) > 1

        if weights.router_biases is not None:
            record_numeric_tensor(weights.router_biases)
        if weights.routed_expert_norm is not None:
            record_numeric_tensor(weights.routed_expert_norm)

        self.proj_gate = UnquantizedProjection(
            shortcut_source,
            weights.gate,
            scratch.router_logits,
            session=session,
            name=f"{name}.gate",
        )
        if moe.router_bias_space == "logit" and weights.router_biases is not None:
            self.router: PreparedRouter | _PreparedLogitBiasRouter = _PreparedLogitBiasRouter(
                scratch.router_logits,
                scratch.routes,
                routed_scaling_factor=float(moe.routed_scale),
                correction_bias=weights.router_biases,
                num_valid_tokens=num_valid_tokens,
            )
        else:
            self.router = PreparedRouter(
                scratch.router_logits,
                scratch.routes,
                session=session,
                name=f"{name}.router",
                score_func="sigmoid",
                renormalize=True,
                routed_scaling_factor=float(moe.routed_scale),
                correction_bias=weights.router_biases,
                num_valid_tokens=num_valid_tokens,
            )
        self.proj_down = prepare_projection(
            shortcut_source,
            weights.routed_expert_down_proj,
            scratch.latent,
            session=session,
            name=f"{name}.routed_down",
            workspace=routed_workspace,
            activation_mode=activation_mode,
        )
        tiered_kwargs = (
            {
                "local_ids": scratch.tiered_local_ids,
                "local_weights": scratch.tiered_local_weights,
            }
            if is_offloaded
            else {}
        )
        if is_compact:
            self.experts = PreparedMistral5CompactPrefillExperts(
                scratch.latent,
                weights.experts,
                scratch.routes.ids,
                scratch.routes.weights,
                scratch.expert_out,
                session=session,
                name=f"{name}.experts",
                workspace=routed_workspace,
                clamp_scale=clamp_scale,
                reserve_sms=reserve_sms,
            )
        else:
            self.experts = PreparedRoutedExperts(
                scratch.latent,
                weights.experts,
                scratch.routes.ids,
                scratch.routes.weights,
                scratch.expert_out,
                session=session,
                name=f"{name}.experts",
                workspace=routed_workspace,
                reserve_sms=reserve_sms,
                **tiered_kwargs,
            )
        self._is_tiered_experts = bool(getattr(self.experts, "_is_tiered_routed_experts", False))
        d_lat = int(moe.expert_latent_dim)
        self._latent_dim = d_lat
        up_w = weights.routed_expert_up_proj
        up_cols = int(up_w.shape[1]) if isinstance(up_w, torch.Tensor) else int(up_w.weight.values.shape[1])
        self.k_sharded_up = up_cols < moe.expert_latent_dim
        self._up_col_start = 0
        self._up_col_end = moe.expert_latent_dim
        self._fused_addmm_up = False
        self._up_weight_t: torch.Tensor | None = None
        use_fused_ar = bool(
            has_tp
            and fuse_all_reduce
            and not self.k_sharded_up
            and scratch.fused_ar_in is not None
            and scratch.fused_ar_out is not None
        )
        if use_fused_ar:
            assert scratch.fused_ar_in is not None and scratch.fused_ar_out is not None
            expected_elems = self.tokens * (d_lat + self.hidden)
            if (
                scratch.fused_ar_in.dtype != torch.bfloat16
                or scratch.fused_ar_out.dtype != torch.bfloat16
                or not scratch.fused_ar_in.is_contiguous()
                or not scratch.fused_ar_out.is_contiguous()
                or scratch.fused_ar_in.numel() != expected_elems
                or scratch.fused_ar_out.numel() != expected_elems
            ):
                raise ValueError("fused MoE all-reduce requires contiguous BF16 [tokens * (d_lat + hidden)] scratch")
            shared_off = self.tokens * d_lat * 2
            if not (
                _aliases_slice(scratch.expert_out, scratch.fused_ar_in, 0)
                and _aliases_slice(scratch.shared.output, scratch.fused_ar_in, shared_off)
                and _aliases_slice(scratch.reduced_expert_out, scratch.fused_ar_out, 0)
                and _aliases_slice(scratch.reduced_shared_output, scratch.fused_ar_out, shared_off)
            ):
                raise ValueError(
                    "fused MoE all-reduce requires expert_out/shared.output and their reduced views "
                    "to alias disjoint contiguous slices of fused_ar_in/fused_ar_out"
                )
            self.fused_all_reduce: PreparedAllReduce | None = PreparedAllReduce(
                scratch.fused_ar_in.view(self.tokens, d_lat + self.hidden),
                scratch.fused_ar_out.view(self.tokens, d_lat + self.hidden),
                runtime=runtime,
                coordinator=coordinator,
                session=session,
                name=f"{name}.moe_all_reduce",
            )
            self.routed_all_reduce: PreparedAllReduce | None = None
        else:
            self.fused_all_reduce = None
            self.routed_all_reduce = (
                PreparedAllReduce(
                    scratch.expert_out,
                    scratch.reduced_expert_out,
                    runtime=runtime,
                    coordinator=coordinator,
                    session=session,
                    name=f"{name}.routed_all_reduce",
                )
                if has_tp
                else None
            )
        if self.k_sharded_up:
            if not has_tp:
                raise ValueError("K-sharded routed_expert_up_proj requires TP runtime (world_size > 1)")
            if shard is None:
                rank = getattr(runtime, "rank", None)
                ws = int(getattr(runtime, "world_size", 1))
                if rank is None:
                    raise ValueError("K-sharded routed_expert_up_proj requires shard=TensorParallelShard(...)")
                shard = TensorParallelShard(int(rank), ws)
            col_start, col_end = shard.partition(moe.expert_latent_dim, alignment=32)
            if up_cols != col_end - col_start:
                raise ValueError(
                    f"K-sharded routed_expert_up_proj has {up_cols} cols, expected {col_end - col_start}"
                )
            self._up_col_start = col_start
            self._up_col_end = col_end
            normed_slice = scratch.normed_latent.view(-1)[: self.tokens * up_cols].view(self.tokens, up_cols)
            self._normed_slice = normed_slice
            self.routed_norm: PreparedRMSNorm | _PreparedRMSNormSlice | None = (
                _PreparedRMSNormSlice(
                    scratch.reduced_expert_out,
                    weights.routed_expert_norm,
                    normed_slice,
                    col_start=col_start,
                    col_end=col_end,
                    eps=norm_eps,
                )
                if moe.expert_latent_rms_norm
                else None
            )
            if isinstance(up_w, torch.Tensor) and up_w.dtype == torch.bfloat16:
                record_numeric_tensor(up_w)
                self._fused_addmm_up = True
                self._up_weight_t = up_w.t()
                self.proj_up = None
            else:
                self.proj_up = prepare_projection(
                    normed_slice,
                    up_w,
                    scratch.routed_output,
                    session=session,
                    name=f"{name}.routed_up",
                    workspace=routed_workspace,
                    activation_mode=activation_mode,
                )
        else:
            self._normed_slice = None
            self.routed_norm = (
                PreparedRMSNorm(
                    scratch.reduced_expert_out,
                    weights.routed_expert_norm,
                    scratch.normed_latent,
                    eps=norm_eps,
                    session=session,
                    name=f"{name}.routed_norm",
                )
                if moe.expert_latent_rms_norm
                else None
            )
            up_source = scratch.normed_latent if self.routed_norm is not None else scratch.reduced_expert_out
            self.proj_up = prepare_projection(
                up_source,
                up_w,
                scratch.routed_output,
                session=session,
                name=f"{name}.routed_up",
                workspace=routed_workspace,
                activation_mode=activation_mode,
            )

        self.shared_mlp = PreparedUngatedMLP(
            ffn_source,
            weights.shared_experts.w1,
            weights.shared_experts.w2,
            scratch.shared.projected,
            scratch.shared.intermediate,
            scratch.shared.output,
            session=session,
            name=f"{name}.shared",
            workspace=shared_ws,
            clamp_scale=clamp_scale,
            activation_mode=activation_mode,
            encoded=shared_encoded,
            w2_mx=scratch.shared.w2_mx,
            enable_pdl=(shared_workspace is None or shared_workspace is routed_workspace),
        )
        self.shared_all_reduce: PreparedAllReduce | None = (
            PreparedAllReduce(
                scratch.shared.output,
                scratch.reduced_shared_output,
                runtime=runtime,
                coordinator=coordinator,
                session=session,
                name=f"{name}.shared_all_reduce",
            )
            if has_tp and not use_fused_ar
            else None
        )
        self._routed_functional = False
        self._shared_functional = False
        self._fused_ar_functional = False

    @property
    def has_routed_collective(self) -> bool:
        return self.routed_all_reduce is not None or self.fused_all_reduce is not None

    @property
    def has_fused_collective(self) -> bool:
        return self.fused_all_reduce is not None

    def functional(
        self,
        *,
        session: PreparationSession,
        routed: bool = True,
        shared: bool = True,
    ) -> PreparedLatentMoE:
        """Convert routed and/or shared subgraphs to functional invocation-local storage."""
        if routed and not self._routed_functional:
            self._routed_functional = True
            self.proj_gate.functional(session=session)
            self.router.functional(session=session)
            self.proj_down.functional(session=session)
            self.experts.functional(session=session)
            if self.routed_all_reduce is not None:
                self.routed_all_reduce.functional(session=session)
            if self.routed_norm is not None:
                self.routed_norm = self.routed_norm.functional()
            if self.proj_up is not None:
                self.proj_up.functional(session=session)
        if shared and not self._shared_functional:
            self._shared_functional = True
            self.shared_mlp.functional(session=session)
            if self.shared_all_reduce is not None:
                self.shared_all_reduce.functional(session=session)
        if (
            self.fused_all_reduce is not None
            and not self._fused_ar_functional
            and (self._routed_functional or self._shared_functional)
        ):
            self.fused_all_reduce.functional(session=session)
            self._fused_ar_functional = True
        if self._routed_functional and self._shared_functional:
            self.scratch = None
        return self

    def run_routed_local(
        self,
        shortcut_source: torch.Tensor,
        *,
        num_valid_tokens: torch.Tensor | None = None,
        output: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Execute rank-local routed MoE up to latent reduction (zero collectives)."""
        if self._routed_functional:
            logits = self.proj_gate(shortcut_source)
            valid = self.num_valid_tokens if num_valid_tokens is None else num_valid_tokens
            routes = self.router(logits, num_valid_tokens=valid)
            if self._is_tiered_experts:
                if self.experts.can_split_demand:
                    local_ids, local_weights = self.experts.launch_demand(
                        routes.ids, routes.weights, num_valid_tokens=valid
                    )
                    latent = self.proj_down(shortcut_source)
                    local = self.experts.finish_staged(latent, local_ids, local_weights)
                else:
                    latent = self.proj_down(shortcut_source)
                    local = self.experts(latent, routes.ids, routes.weights, num_valid_tokens=valid)
                if output is not None and output is not local:
                    output.copy_(local)
                    return output
                return local
            latent = self.proj_down(shortcut_source)
            return self.experts(latent, routes.ids, routes.weights, output=output)

        if num_valid_tokens is not None and num_valid_tokens is not self.num_valid_tokens:
            raise ValueError("Runtime num_valid_tokens override requires functional routed MoE")
        logits = self.proj_gate(shortcut_source)
        self.router(logits)
        if self._is_tiered_experts:
            assert self.scratch is not None
            valid = self.num_valid_tokens
            if self.experts.can_split_demand:
                # Exact pre-mixer demand fetch launched before proj_down overlaps PCIe H2D DMA
                # with latent down-projection as well as the concurrent main-stream mixer.
                local_ids, local_weights = self.experts.launch_demand(
                    self.scratch.routes.ids,
                    self.scratch.routes.weights,
                    num_valid_tokens=valid,
                )
                latent = self.proj_down(shortcut_source)
                local = self.experts.finish_staged(latent, local_ids, local_weights)
            else:
                latent = self.proj_down(shortcut_source)
                local = self.experts(
                    latent,
                    self.scratch.routes.ids,
                    self.scratch.routes.weights,
                    num_valid_tokens=valid,
                    prefill_acc=self.scratch.tiered_prefill_acc,
                )
        else:
            self.proj_down(shortcut_source)
            local = self.experts()
        if output is not None and output is not local:
            output.copy_(local)
            return output
        return local

    def finish_routed(
        self,
        local_latent: torch.Tensor,
        *,
        output: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """All-reduce (if TP > 1), normalize, and up-project routed latent outputs."""
        if self.fused_all_reduce is not None:
            raise RuntimeError("finish_routed cannot be called when fuse_all_reduce=True; use finish_fused")
        reduced = local_latent if self.routed_all_reduce is None else self.routed_all_reduce(local_latent)
        normed = reduced if self.routed_norm is None else self.routed_norm(reduced)
        if self.proj_up is None:
            assert self._up_weight_t is not None
            dst = output if output is not None else (
                torch.empty((self.tokens, self.hidden), dtype=torch.bfloat16, device=self.device)
                if self.scratch is None
                else self.scratch.routed_output
            )
            torch.mm(normed, self._up_weight_t, out=dst)
            return dst
        return self.proj_up(normed) if output is None else self.proj_up(normed, output=output)

    def run_norm_and_addmm(
        self,
        reduced_latent: torch.Tensor,
        shared_local: torch.Tensor,
    ) -> torch.Tensor:
        """Norm rank-local latent slice and accumulate K-sharded up_proj into ``shared_local`` (no AR)."""
        assert self.k_sharded_up
        if self.routed_norm is not None:
            normed = self.routed_norm(reduced_latent)
        else:
            normed = reduced_latent[:, self._up_col_start : self._up_col_end].contiguous()
        if self._fused_addmm_up:
            assert self._up_weight_t is not None
            torch.addmm(shared_local, normed, self._up_weight_t, out=shared_local)
        else:
            assert self.proj_up is not None
            routed_part = self.proj_up(normed)
            shared_local.add_(routed_part)
        return shared_local

    def finish_routed_and_combine(
        self,
        local_latent: torch.Tensor,
        shared_local: torch.Tensor,
    ) -> torch.Tensor:
        """All-reduce latent, norm local slice, fuse K-sharded up_proj + shared_local, and all-reduce once."""
        assert self.k_sharded_up and self.shared_all_reduce is not None
        reduced = local_latent if self.routed_all_reduce is None else self.routed_all_reduce(local_latent)
        combined = self.run_norm_and_addmm(reduced, shared_local)
        return self.shared_all_reduce(combined)

    def run_routed(
        self,
        shortcut_source: torch.Tensor,
        *,
        num_valid_tokens: torch.Tensor | None = None,
        output: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Execute the full routed branch (router -> latent down -> experts -> norm -> up)."""
        local = self.run_routed_local(shortcut_source, num_valid_tokens=num_valid_tokens)
        return self.finish_routed(local, output=output)

    def run_shared_local(
        self,
        ffn_source: torch.Tensor,
        *,
        encoded_bases=None,
        output: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Execute the rank-local post-mixer shared expert MLP without a collective."""
        return self.shared_mlp(ffn_source, encoded_bases=encoded_bases, output=output)

    def finish_fused(
        self,
        local_latent: torch.Tensor,
        local_shared: torch.Tensor,
        *,
        routed_output: torch.Tensor | None = None,
        shared_output: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """All-reduce routed latent and shared outputs together, then normalize and up-project routed."""
        if self.fused_all_reduce is None:
            raise RuntimeError("finish_fused requires PreparedLatentMoE prepared with fuse_all_reduce=True")
        d_lat = self._latent_dim
        split = self.tokens * d_lat
        if (
            not self._routed_functional
            and not self._shared_functional
            and self.scratch is not None
            and self.scratch.fused_ar_in is not None
            and self.scratch.fused_ar_out is not None
        ):
            if (
                not local_latent.is_contiguous()
                or local_latent.numel() != split
                or not _aliases_slice(local_latent, self.scratch.expert_out)
            ):
                raise ValueError(
                    "finish_fused in bound mode requires local_latent to alias scratch.expert_out; "
                    "pass output=None to run_routed_local or convert the module with functional()"
                )
            if (
                not local_shared.is_contiguous()
                or local_shared.numel() != self.tokens * self.hidden
                or not _aliases_slice(local_shared, self.scratch.shared.output)
            ):
                raise ValueError(
                    "finish_fused in bound mode requires local_shared to alias scratch.shared.output; "
                    "pass output=None to run_shared_local or convert the module with functional()"
                )
            fused_in = self.scratch.fused_ar_in.view(self.tokens, d_lat + self.hidden)
            fused_out = self.scratch.fused_ar_out.view(self.tokens, d_lat + self.hidden)
            reduced = self.fused_all_reduce(
                fused_in,
                fused_out,
                dependencies=(local_latent, local_shared),
            )
            reduced_flat = reduced.reshape(-1)
            same_out = reduced is fused_out or _aliases_slice(reduced, fused_out)
            reduced_latent = (
                self.scratch.reduced_expert_out
                if same_out
                else reduced_flat[:split].view(self.tokens, d_lat)
            )
            reduced_shared = (
                self.scratch.reduced_shared_output
                if same_out
                else reduced_flat[split:].view(self.tokens, self.hidden)
            )
        else:
            packed = torch.cat((local_latent.reshape(-1), local_shared.reshape(-1))).view(
                self.tokens, d_lat + self.hidden
            )
            reduced_flat = self.fused_all_reduce(packed).reshape(-1)
            reduced_latent = reduced_flat[:split].view(self.tokens, d_lat)
            reduced_shared = reduced_flat[split:].view(self.tokens, self.hidden)

        normed = reduced_latent if self.routed_norm is None else self.routed_norm(reduced_latent)
        routed = self.proj_up(normed) if routed_output is None else self.proj_up(normed, output=routed_output)
        if shared_output is not None and shared_output is not reduced_shared:
            shared_output.copy_(reduced_shared)
            reduced_shared = shared_output
        return routed, reduced_shared

    def run_shared(
        self,
        ffn_source: torch.Tensor,
        *,
        encoded_bases=None,
        output: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Execute the post-mixer shared expert MLP and optional TP all-reduce."""
        if self.fused_all_reduce is not None:
            raise RuntimeError("run_shared cannot be called when fuse_all_reduce=True; use run_shared_local + finish_fused")
        if self.shared_all_reduce is None:
            return self.shared_mlp(ffn_source, encoded_bases=encoded_bases, output=output)
        local = self.shared_mlp(ffn_source, encoded_bases=encoded_bases)
        reduced = self.shared_all_reduce(local)
        if output is not None and output is not reduced:
            output.copy_(reduced)
            return output
        return reduced

    def __call__(
        self,
        shortcut_source: torch.Tensor,
        ffn_source: torch.Tensor,
        *,
        num_valid_tokens: torch.Tensor | None = None,
        shared_encoded_bases=None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run both routed and shared branches serially and return ``(routed_out, shared_out)``."""
        if self.fused_all_reduce is not None:
            local_routed = self.run_routed_local(shortcut_source, num_valid_tokens=num_valid_tokens)
            local_shared = self.run_shared_local(ffn_source, encoded_bases=shared_encoded_bases)
            return self.finish_fused(local_routed, local_shared)
        routed = self.run_routed(shortcut_source, num_valid_tokens=num_valid_tokens)
        shared = self.run_shared(ffn_source, encoded_bases=shared_encoded_bases)
        return routed, shared


__all__ = [
    "LatentMoEScratch",
    "PreparedLatentMoE",
    "can_fuse_moe_all_reduce",
    "can_pack_fused_moe_all_reduce",
    "collective_runtime_max_bytes",
]
