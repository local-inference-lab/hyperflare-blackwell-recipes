# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Prepared GLM-5.4 pre-norm decoder layer with shared-weight cycle-1 loop views."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import triton
import triton.language as tl
from b12x.gemm.blockscaled import NVFP4LinearWeight
from b12x.preparation import Plan
from flashinfer.triton.norm import rms_norm

from hyperflare_recipes.components.collectives import (
    ConcurrentAllReduce,
    PreparedAllReduce,
    PreparedAllReduceAdd,
    PreparedAllReduceRMSNorm,
    _collective_reserve_sms,
)
from hyperflare_recipes.components.mlp import MLPScratch, PreparedMLP
from hyperflare_recipes.components.steering import LayerSteeringV2, project_subspace_steering
from hyperflare_recipes.components.swa_slot_builder import PreparedSwaSlotBuilder
from hyperflare_recipes.components.weights import MLPWeights
from ignition.preparation.tensor_metadata import record_numeric_tensor
from ignition.preparation.triton import warmup_triton

from .contract import LOOP_SWA_WINDOW, PAGE_RECORDS
from .indexer import IndexMetadata
from .mla import HIDDEN_SIZE, NUM_HEADS, MLAScratch, PreparedGlm54MLA
from .moe import SUPPORTED_WORLD_SIZES, MoeScratch, PreparedGlm54Moe
from .state import MLAState
from .weights import LayerWeights, MoEWeights

DEFAULT_DENSE_INTERMEDIATE_SIZE = 12288
_ADD_RMS_NORM_WARPS = 16


@triton.jit(do_not_specialize=("n",))
def _fused_add_rms_norm_kernel(
    residual_ptr,
    delta_ptr,
    weight_ptr,
    res_out_ptr,
    norm_out_ptr,
    n,
    eps,
    BLOCK_SIZE: tl.constexpr,
    ROUND_BEFORE_WEIGHT: tl.constexpr,
):
    """Single-pass residual add + RMSNorm matching BF16 round_before_weight=True."""
    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < n
    base = row * n + offs
    r = tl.load(residual_ptr + base, mask=mask, other=0.0)
    d = tl.load(delta_ptr + base, mask=mask, other=0.0)
    res = (r.to(tl.float32) + d.to(tl.float32)).to(res_out_ptr.dtype.element_ty)
    tl.store(res_out_ptr + base, res, mask=mask)
    res_f32 = res.to(tl.float32)
    rms = tl.rsqrt(tl.sum(res_f32 * res_f32) / n + eps)
    w = tl.load(weight_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    normed = res_f32 * rms
    if ROUND_BEFORE_WEIGHT:
        normed = normed.to(res_out_ptr.dtype.element_ty).to(tl.float32)
    tl.store(norm_out_ptr + base, (normed * w).to(norm_out_ptr.dtype.element_ty), mask=mask)


@torch.library.custom_op(
    "flare::glm54_add_rms_norm",
    mutates_args=("res_out", "norm_out"),
)
def _glm54_add_rms_norm_op(
    residual: torch.Tensor,
    delta: torch.Tensor,
    weight: torch.Tensor,
    res_out: torch.Tensor,
    norm_out: torch.Tensor,
    eps: float,
) -> None:
    if (
        residual.ndim != 2
        or delta.shape != residual.shape
        or res_out.shape != residual.shape
        or norm_out.shape != residual.shape
    ):
        raise ValueError(
            "glm54_add_rms_norm requires matching 2D tensors, got "
            f"residual={tuple(residual.shape)}, delta={tuple(delta.shape)}, "
            f"res_out={tuple(res_out.shape)}, norm_out={tuple(norm_out.shape)}"
        )
    rows, n = int(residual.shape[0]), int(residual.shape[1])
    if weight.ndim != 1 or int(weight.numel()) != n:
        raise ValueError(
            f"glm54_add_rms_norm requires a 1D weight of length {n}, got {tuple(weight.shape)}"
        )
    tensors = (residual, delta, weight, res_out, norm_out)
    if any(t.device != residual.device for t in tensors[1:]):
        raise ValueError(
            f"glm54_add_rms_norm requires all tensors on the same device ({residual.device})"
        )
    if any(t.dtype != torch.bfloat16 for t in tensors):
        raise ValueError(
            "glm54_add_rms_norm requires bfloat16 tensors, got "
            f"residual={residual.dtype}, delta={delta.dtype}, weight={weight.dtype}, "
            f"res_out={res_out.dtype}, norm_out={norm_out.dtype}"
        )
    if any(not t.is_contiguous() for t in tensors):
        raise ValueError("glm54_add_rms_norm requires contiguous tensors")
    if rows == 0:
        return
    if not residual.is_cuda:
        res = (residual.float() + delta.float()).to(res_out.dtype)
        res_out.copy_(res)
        res_f32 = res.float()
        rms = torch.rsqrt((res_f32 * res_f32).mean(dim=-1, keepdim=True) + float(eps))
        normed = (res_f32 * rms).to(res_out.dtype).float()
        norm_out.copy_((normed * weight.float()).to(norm_out.dtype))
        return
    block = int(triton.next_power_of_2(n))
    with torch.cuda.device(residual.device):
        _fused_add_rms_norm_kernel[(rows,)](
            residual,
            delta,
            weight,
            res_out,
            norm_out,
            n,
            eps,
            BLOCK_SIZE=block,
            ROUND_BEFORE_WEIGHT=True,
            num_warps=_ADD_RMS_NORM_WARPS,
        )


@_glm54_add_rms_norm_op.register_fake
def _glm54_add_rms_norm_fake(
    residual: torch.Tensor,
    delta: torch.Tensor,
    weight: torch.Tensor,
    res_out: torch.Tensor,
    norm_out: torch.Tensor,
    eps: float,
) -> None:
    pass


def fused_add_rms_norm(
    residual: torch.Tensor,
    delta: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute ``res = residual + delta`` and ``norm = rms_norm(res, weight, eps)`` in one pass."""
    res_out = torch.empty_like(residual)
    norm_out = torch.empty_like(residual)
    _glm54_add_rms_norm_op(residual, delta, weight, res_out, norm_out, float(eps))
    return res_out, norm_out


def warmup_glm54_add_rms_norm(device: torch.device, *, hidden_size: int = HIDDEN_SIZE) -> None:
    """Pre-compile the single-pass fused add+RMSNorm kernel before CUDA graph capture."""
    if torch.device(device).type != "cuda":
        return
    buf = torch.zeros((1, hidden_size), dtype=torch.bfloat16, device=device)
    w = torch.ones((hidden_size,), dtype=torch.bfloat16, device=device)
    block = int(triton.next_power_of_2(hidden_size))
    with torch.cuda.device(device):
        warmup_triton(
            _fused_add_rms_norm_kernel,
            (buf, buf, w, buf, buf, hidden_size, 1e-5),
            (1,),
            BLOCK_SIZE=block,
            ROUND_BEFORE_WEIGHT=True,
            num_warps=_ADD_RMS_NORM_WARPS,
        )


def _projection_plans(proj) -> list[Plan]:
    if proj is None:
        return []
    plans: list[Plan] = []
    if hasattr(proj, "plans") and proj.plans is not None:
        plans.extend(p for p in proj.plans if isinstance(p, Plan))
    elif isinstance(getattr(proj, "plan", None), Plan):
        plans.append(proj.plan)
    for attr in ("quantizer_plan", "act_plan"):
        extra = getattr(proj, attr, None)
        if isinstance(extra, Plan):
            plans.append(extra)
    return plans


def collect_attention_plans(attn: PreparedGlm54MLA) -> tuple[Plan, ...]:
    """Collect every b12x Plan invoked during ``PreparedGlm54MLA`` execution."""
    plans: list[Plan] = []
    for proj in attn.projections.values():
        plans.extend(_projection_plans(proj))
    plans.extend(_projection_plans(getattr(attn, "query_absorption", None)))
    plans.extend(_projection_plans(getattr(attn, "value_expansion", None)))
    if isinstance(getattr(attn, "mrope_plan", None), Plan):
        plans.append(attn.mrope_plan)
    writer = getattr(attn, "writer", None)
    if isinstance(getattr(writer, "plan", None), Plan):
        plans.append(writer.plan)
    sparse = getattr(attn, "attention", None)
    if isinstance(getattr(sparse, "plan", None), Plan):
        plans.append(sparse.plan)
    indexer = getattr(attn, "indexer", None)
    if indexer is not None:
        for attr in ("query_projection", "key_projection", "weight_projection"):
            plans.extend(_projection_plans(getattr(indexer, attr, None)))
        for attr in ("key_plan", "query_plan"):
            p = getattr(indexer, attr, None)
            if isinstance(p, Plan):
                plans.append(p)
        for p in getattr(indexer, "scratch_plans", ()):
            if isinstance(p, Plan):
                plans.append(p)
        for sel in getattr(indexer, "selectors", ()):
            if isinstance(getattr(sel, "plan", None), Plan):
                plans.append(sel.plan)
    return tuple(dict.fromkeys(plans))


def collect_mlp_plans(mlp) -> tuple[Plan, ...]:
    """Collect every b12x Plan invoked during ``PreparedGlm54Moe`` or ``PreparedMLP``."""
    if mlp is None:
        return ()
    plans: list[Plan] = []
    if isinstance(mlp, PreparedMLP):
        plans.extend(_projection_plans(getattr(mlp, "up_projection", None)))
        if isinstance(getattr(mlp, "activation_plan", None), Plan):
            plans.append(mlp.activation_plan)
        plans.extend(_projection_plans(getattr(mlp, "down_projection", None)))
    elif isinstance(mlp, PreparedGlm54Moe):
        plans.extend(_projection_plans(getattr(mlp, "router_projection", None)))
        routing = getattr(mlp, "routing", None)
        if isinstance(getattr(routing, "plan", None), Plan):
            plans.append(routing.plan)
        experts = getattr(mlp, "experts", None)
        if isinstance(getattr(experts, "plan", None), Plan):
            plans.append(experts.plan)
        if isinstance(getattr(experts, "scale_plan", None), Plan):
            plans.append(experts.scale_plan)
        plans.extend(collect_mlp_plans(getattr(mlp, "shared", None)))
    return tuple(dict.fromkeys(plans))


def _dense_mlp_activation_mode(weights: MLPWeights) -> str:
    """Select A16 activations for uncalibrated NVFP4 dense MLP weights and auto otherwise."""
    for weight in (weights.gate_up, weights.down):
        parts = getattr(weight, "parts", (weight,))
        for part in parts:
            if isinstance(part, NVFP4LinearWeight) and getattr(part, "activation_global_scale", None) is None:
                return "a16"
    return "auto"


@dataclass(frozen=True)
class LayerScratch:
    """Caller-owned intermediate buffers for one GLM-5.4 pre-norm decoder layer."""

    residual: torch.Tensor
    normalized: torch.Tensor
    attention: MLAScratch
    attention_output: torch.Tensor
    mlp: MLPScratch | MoeScratch
    mlp_output: torch.Tensor

    @classmethod
    def allocate(
        cls,
        tokens: int,
        world_size: int,
        device,
        *,
        sparse: bool,
        blocks: int,
        mode: str,
        page_tokens: int = PAGE_RECORDS,
        intermediate_size: int = DEFAULT_DENSE_INTERMEDIATE_SIZE,
        loop_swa_window: int = LOOP_SWA_WINDOW,
        has_indexer: bool = True,
        has_swa: bool = True,
        empty: bool = False,
        dcp_size: int = 1,
    ) -> LayerScratch:
        if world_size not in SUPPORTED_WORLD_SIZES:
            raise ValueError(
                f"GLM-5.4 decoder layer scratch requires world_size in {SUPPORTED_WORLD_SIZES}, "
                f"got {world_size!r}"
            )
        if type(tokens) is not int or tokens <= 0:
            raise ValueError(f"GLM-5.4 decoder layer scratch requires positive token capacity, got {tokens!r}")
        if not sparse and (intermediate_size <= 0 or intermediate_size % world_size != 0):
            raise ValueError(
                f"GLM-5.4 dense intermediate_size ({intermediate_size}) must be divisible by world_size ({world_size})"
            )
        alloc = torch.empty if empty else torch.zeros

        def buf() -> torch.Tensor:
            return alloc((tokens, HIDDEN_SIZE), dtype=torch.bfloat16, device=device)

        attention = MLAScratch.allocate(
            tokens,
            NUM_HEADS // world_size,
            blocks,
            mode,
            device,
            page_tokens=page_tokens,
            loop_swa_window=loop_swa_window,
            has_indexer=has_indexer,
            has_swa=has_swa,
            empty=empty,
            dcp_size=dcp_size,
        )
        mlp: MLPScratch | MoeScratch = (
            MoeScratch.allocate(tokens, world_size, device)
            if sparse
            else MLPScratch.allocate(tokens, HIDDEN_SIZE, intermediate_size // world_size, device)
        )
        return cls(
            residual=buf(),
            normalized=buf(),
            attention=attention,
            attention_output=buf(),
            mlp=mlp,
            mlp_output=buf(),
        )

    def rows(self, tokens: int, mode: str) -> LayerScratch:
        if type(tokens) is not int or not 0 < tokens <= self.residual.shape[0]:
            raise ValueError("GLM-5.4 layer rows exceed scratch capacity")
        return LayerScratch(
            residual=self.residual[:tokens],
            normalized=self.normalized[:tokens],
            attention=self.attention.rows(tokens, mode),
            attention_output=self.attention_output[:tokens],
            mlp=self.mlp.rows(tokens),
            mlp_output=self.mlp_output[:tokens],
        )


def _apply_steering(
    output: torch.Tensor,
    steering: LayerSteeringV2,
    token_scale: torch.Tensor | None,
) -> torch.Tensor:
    if token_scale is None:
        raise ValueError("steering-enabled GLM-5.4 decoder layer requires per-token steering_scale metadata")
    read_input = output if steering.read_basis is not None else None
    return project_subspace_steering(
        output,
        steering.basis,
        steering.strength,
        token_scale,
        read_input=read_input,
        read_basis=steering.read_basis,
        inplace=False,
    )


class PreparedGlm54DecoderLayer:
    """One GLM-5.4 standard pre-norm residual transformer layer (attention + dense/MoE MLP).

    Executes:
      1. ``norm_in = rms_norm(hidden, input_layernorm, eps=1e-5, round_before_weight=True)``
      2. ``attn_partial, topk, sel_len = attention(norm_in, metadata, ...)``
      3. Tensor-parallel reduction, residual addition, and ``post_attention_layernorm``
         (fused via ``PreparedAllReduceRMSNorm`` on single-channel PCIe one-shot TP when
         post-attention steering is absent; otherwise reduced via ``PreparedAllReduce``,
         residual-added, and normalized via ``rms_norm(..., round_before_weight=True)``).
      4. Dense ``PreparedMLP`` (layers 0..2) or ``PreparedGlm54Moe`` (layers 3..77),
         followed by tensor-parallel reduction and residual addition (fused via
         ``PreparedAllReduceAdd`` on single-channel PCIe one-shot TP).

    Physical loop layers (26..53) share every MLP, norm, collective, and MLA projection
    weight between loop cycle 0 and loop cycle 1 by building cycle 1 through
    ``prepare_cycle1(...)``.
    """

    def __init__(
        self,
        module,
        layer_weights: LayerWeights,
        source: torch.Tensor,
        scratch: LayerScratch,
        state: MLAState,
        metadata: IndexMetadata,
        *,
        mode: str,
        runtime,
        coordinator,
        session,
        name: str,
        workspace,
        page_tokens: int = PAGE_RECORDS,
        max_cache_pages: int | None = None,
        dual_bank: bool = False,
        swa_slot_builder: PreparedSwaSlotBuilder | None = None,
        position_axes: int = 3,
        inv_freq: torch.Tensor | None = None,
        num_valid_tokens: torch.Tensor | None = None,
        reserve_sms: int = 0,
        steering: LayerSteeringV2 | None = None,
        dcp=None,
        pipelined: bool = False,
    ) -> None:
        if mode not in ("decode", "prefill"):
            raise ValueError(f"GLM-5.4 decoder layer mode must be 'decode' or 'prefill', got {mode!r}")
        if pipelined and (mode != "prefill" or steering is not None):
            raise ValueError("pipelined GLM-5.4 decoder layer requires prefill mode without steering")
        if (
            source.ndim != 2
            or source.shape != scratch.residual.shape
            or source.shape[1] != HIDDEN_SIZE
            or source.dtype != torch.bfloat16
        ):
            raise ValueError(f"GLM-5.4 decoder layer requires BF16 [tokens, {HIDDEN_SIZE}] source matching scratch")

        in_norm = layer_weights.input_layernorm
        post_norm = layer_weights.post_attention_layernorm
        if not isinstance(in_norm, torch.Tensor) or not isinstance(post_norm, torch.Tensor):
            raise TypeError("input_layernorm and post_attention_layernorm weights must be tensors")
        record_numeric_tensor(in_norm)
        record_numeric_tensor(post_norm)
        module.input_layernorm.weight = torch.nn.Parameter(in_norm, requires_grad=False)
        module.post_attention_layernorm.weight = torch.nn.Parameter(post_norm, requires_grad=False)

        self.module = module
        self.mode = mode
        self.dual_bank = bool(dual_bank)
        self.pipelined = bool(pipelined)
        self.eps = float(module.input_layernorm.variance_epsilon)
        self.post_eps = float(module.post_attention_layernorm.variance_epsilon)
        self.input_layernorm_weight = in_norm
        self.post_attention_layernorm_weight = post_norm
        self.scratch: LayerScratch | None = scratch
        self.steering: LayerSteeringV2 | None = steering
        self._functional = False
        self._shared_functional = False
        self._shared_owner: PreparedGlm54DecoderLayer = self

        self.attention = PreparedGlm54MLA(
            module.self_attn,
            layer_weights.attention,
            scratch.normalized,
            scratch.attention,
            state,
            metadata,
            mode=mode,
            session=session,
            name=f"{name}.mla",
            workspace=workspace,
            page_tokens=page_tokens,
            max_cache_pages=max_cache_pages,
            dual_bank=dual_bank,
            swa_slot_builder=swa_slot_builder,
            position_axes=position_axes,
            inv_freq=inv_freq,
            dcp=dcp,
        )

        self.cr_attn_0: ConcurrentAllReduce | None = None
        self.cr_attn_1: ConcurrentAllReduce | None = None
        self.cr_mlp_0: ConcurrentAllReduce | None = None
        self.cr_mlp_1: ConcurrentAllReduce | None = None

        self.fused_attention_reduce = (
            not self.pipelined
            and steering is None
            and PreparedAllReduceRMSNorm.fits(runtime, scratch.attention.output)
        )
        if self.pipelined:
            self.attention_reduce: PreparedAllReduceRMSNorm | PreparedAllReduce | None = None
        elif self.fused_attention_reduce:
            self.attention_reduce = PreparedAllReduceRMSNorm(
                scratch.attention.output,
                scratch.residual,
                post_norm,
                scratch.normalized,
                eps=self.post_eps,
                runtime=runtime,
                coordinator=coordinator,
                session=session,
                name=f"{name}.attention_reduce_norm",
            )
        else:
            self.attention_reduce = PreparedAllReduce(
                scratch.attention.output,
                scratch.attention_output,
                runtime=runtime,
                coordinator=coordinator,
                session=session,
                name=f"{name}.attention_reduce",
            )

        self.is_moe = isinstance(layer_weights.mlp, MoEWeights)
        if self.is_moe:
            if not isinstance(scratch.mlp, MoeScratch):
                raise TypeError("sparse GLM-5.4 decoder layer requires MoeScratch")
            self.mlp: PreparedGlm54Moe | PreparedMLP = PreparedGlm54Moe(
                module.mlp,
                scratch.normalized,
                layer_weights.mlp,
                scratch.mlp,
                session=session,
                name=f"{name}.moe",
                workspace=workspace,
                prefill=mode == "prefill",
                reserve_sms=reserve_sms,
                num_valid_tokens=num_valid_tokens,
            )
            self.fused_mlp_reduce = (
                not self.pipelined and PreparedAllReduceAdd.fits(runtime, scratch.mlp.routed)
            )
            if self.pipelined:
                self.mlp_reduce: PreparedAllReduceAdd | PreparedAllReduce | None = None
            elif self.fused_mlp_reduce:
                self.mlp_reduce = PreparedAllReduceAdd(
                    scratch.mlp.routed,
                    scratch.residual,
                    runtime=runtime,
                    coordinator=coordinator,
                    session=session,
                    name=f"{name}.mlp_reduce_add",
                    input_addend=scratch.mlp.shared.output,
                )
            else:
                self.mlp_reduce = PreparedAllReduce(
                    scratch.mlp.routed,
                    scratch.mlp_output,
                    runtime=runtime,
                    coordinator=coordinator,
                    session=session,
                    name=f"{name}.mlp_reduce",
                    has_addend=True,
                )
            if hasattr(self.mlp, "set_schedule_combine_output"):
                self.mlp.set_schedule_combine_output(
                    session,
                    combine_output=self.pipelined
                    or not (
                        self.fused_mlp_reduce or getattr(self.mlp_reduce, "fused_addend", False)
                    ),
                )
        else:
            if not isinstance(layer_weights.mlp, MLPWeights) or not isinstance(scratch.mlp, MLPScratch):
                raise TypeError("dense GLM-5.4 decoder layer requires MLPWeights and MLPScratch")
            self.mlp = PreparedMLP(
                scratch.normalized,
                layer_weights.mlp,
                scratch.mlp.gate_up,
                scratch.mlp.intermediate,
                scratch.mlp.output,
                session=session,
                name=f"{name}.mlp",
                workspace=workspace,
                activation_mode=_dense_mlp_activation_mode(layer_weights.mlp),
            )
            self.fused_mlp_reduce = (
                not self.pipelined and PreparedAllReduceAdd.fits(runtime, scratch.mlp.output)
            )
            if self.pipelined:
                self.mlp_reduce = None
            elif self.fused_mlp_reduce:
                self.mlp_reduce = PreparedAllReduceAdd(
                    scratch.mlp.output,
                    scratch.residual,
                    runtime=runtime,
                    coordinator=coordinator,
                    session=session,
                    name=f"{name}.mlp_reduce_add",
                )
            else:
                self.mlp_reduce = PreparedAllReduce(
                    scratch.mlp.output,
                    scratch.mlp_output,
                    runtime=runtime,
                    coordinator=coordinator,
                    session=session,
                    name=f"{name}.mlp_reduce",
                )

        if self.pipelined:
            mlp_src = scratch.mlp.output
            att_reduce_0 = PreparedAllReduce(
                scratch.attention.output,
                scratch.attention_output,
                runtime=runtime,
                coordinator=coordinator,
                session=session,
                name=f"{name}.attention_reduce.0",
            )
            att_reduce_1 = PreparedAllReduce(
                scratch.attention.output,
                scratch.attention_output,
                runtime=runtime,
                coordinator=coordinator,
                session=session,
                name=f"{name}.attention_reduce.1",
            )
            mlp_reduce_0 = PreparedAllReduce(
                mlp_src,
                scratch.mlp_output,
                runtime=runtime,
                coordinator=coordinator,
                session=session,
                name=f"{name}.mlp_reduce.0",
            )
            mlp_reduce_1 = PreparedAllReduce(
                mlp_src,
                scratch.mlp_output,
                runtime=runtime,
                coordinator=coordinator,
                session=session,
                name=f"{name}.mlp_reduce.1",
            )
            attn_plans = collect_attention_plans(self.attention)
            mlp_plans = collect_mlp_plans(self.mlp)
            # GLM-5.4 prefill schedules no other consumer on workspace.auxiliary_stream, so
            # routing DMA reductions onto the high-priority side stream preserves ordering while
            # letting compressed-ring codec CTAs preempt multi-wave compute GEMMs.
            self.cr_attn_0 = ConcurrentAllReduce(
                att_reduce_0,
                workspace=workspace,
                session=session,
                parallel_plans=attn_plans,
                high_priority_stream=True,
            )
            self.cr_attn_1 = ConcurrentAllReduce(
                att_reduce_1,
                workspace=workspace,
                session=session,
                parallel_plans=mlp_plans,
                high_priority_stream=True,
            )
            self.cr_mlp_0 = ConcurrentAllReduce(
                mlp_reduce_0,
                workspace=workspace,
                session=session,
                parallel_plans=mlp_plans,
                high_priority_stream=True,
            )
            self.cr_mlp_1 = ConcurrentAllReduce(
                mlp_reduce_1,
                workspace=workspace,
                session=session,
                parallel_plans=attn_plans,
                high_priority_stream=True,
            )

    def prepare_cycle1(
        self,
        *,
        session,
        name: str,
        workspace,
        scratch: LayerScratch | None = None,
        metadata: IndexMetadata | None = None,
        swa_slot_builder: PreparedSwaSlotBuilder | None = None,
        max_cache_pages: int | None = None,
    ) -> PreparedGlm54DecoderLayer:
        """Create a loop cycle-1 view sharing MLP, norms, collectives, and MLA projection weights.

        Only the dual-bank ``PreparedSparseMLA`` plan and cycle-1 SWA cache writer
        are declared; physical layer weights and feed-forward plans are reused
        without duplication.
        """
        if self.dual_bank:
            raise RuntimeError("prepare_cycle1 requires a single-bank cycle-0 PreparedGlm54DecoderLayer")
        if self._functional:
            raise RuntimeError("prepare_cycle1 must be called before functional()")

        cycle1_scratch = self.scratch if scratch is None else scratch
        view = object.__new__(PreparedGlm54DecoderLayer)
        view.module = self.module
        view.mode = self.mode
        view.dual_bank = True
        view.pipelined = self.pipelined
        view.eps = self.eps
        view.post_eps = self.post_eps
        view.input_layernorm_weight = self.input_layernorm_weight
        view.post_attention_layernorm_weight = self.post_attention_layernorm_weight
        view.scratch = cycle1_scratch
        view.steering = self.steering
        view._functional = False
        view._shared_functional = False
        view._shared_owner = self._shared_owner

        view.attention = self.attention.prepare_cycle1(
            session=session,
            name=f"{name}.mla",
            workspace=workspace,
            scratch=None if cycle1_scratch is None else cycle1_scratch.attention,
            metadata=metadata,
            swa_slot_builder=swa_slot_builder,
            max_cache_pages=max_cache_pages,
        )
        view.fused_attention_reduce = self.fused_attention_reduce
        view.attention_reduce = self.attention_reduce
        view.is_moe = self.is_moe
        view.mlp = self.mlp
        view.fused_mlp_reduce = self.fused_mlp_reduce
        view.mlp_reduce = self.mlp_reduce
        view.cr_attn_0 = self.cr_attn_0
        view.cr_attn_1 = self.cr_attn_1
        view.cr_mlp_0 = self.cr_mlp_0
        view.cr_mlp_1 = self.cr_mlp_1
        if self.pipelined and self.cr_attn_0 is not None:
            required_sms = _collective_reserve_sms(self.cr_attn_0.reduce.runtime)
            for plan in collect_attention_plans(view.attention):
                workspace.register_parallel(
                    self.cr_attn_0.reduce.plan, plan, reserve_sms=required_sms
                )
        return view

    def _functionalize_shared(self, *, session) -> None:
        if self._shared_functional:
            return
        if self.pipelined:
            assert (
                self.cr_attn_0 is not None
                and self.cr_attn_1 is not None
                and self.cr_mlp_0 is not None
                and self.cr_mlp_1 is not None
            )
            self.cr_attn_0.functional(session=session)
            self.cr_attn_1.functional(session=session)
            self.cr_mlp_0.functional(session=session)
            self.cr_mlp_1.functional(session=session)
            self.mlp.functional(session=session)
        else:
            assert self.attention_reduce is not None and self.mlp_reduce is not None
            self.attention_reduce.functional(session=session)
            self.mlp.functional(session=session)
            self.mlp_reduce.functional(session=session)
        self._shared_functional = True

    def run_mlp_partial(
        self,
        norm_mlp: torch.Tensor,
        *,
        num_valid_tokens: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Execute this layer's dense or MoE MLP without TP all-reduce."""
        assert self.mlp is not None
        if self.is_moe:
            return self.mlp(norm_mlp, num_valid_tokens=num_valid_tokens)
        return self.mlp(norm_mlp)

    def functional(self, *, session) -> PreparedGlm54DecoderLayer:
        """Release declaration scratch; idempotent across shared cycle-0 and cycle-1 views."""
        if self._functional:
            return self
        self.attention.functional(session=session)
        self._shared_owner._functionalize_shared(session=session)
        self.scratch = None
        self._functional = True
        return self

    def rebind_pages(self) -> None:
        """Rebind attention caches and indexer selectors after a KV pool replacement."""
        self.attention.rebind_pages()

    def __call__(
        self,
        hidden: torch.Tensor,
        metadata: IndexMetadata,
        *,
        prev_topk_indices: torch.Tensor | None = None,
        prev_selected_lengths: torch.Tensor | None = None,
        swa_selected_indices: torch.Tensor | None = None,
        swa_selected_lengths: torch.Tensor | None = None,
        reuse_topk: tuple[torch.Tensor, torch.Tensor] | None = None,
        extra_cache: torch.Tensor | None = None,
        extra_slots: torch.Tensor | None = None,
        num_valid_tokens: torch.Tensor | None = None,
        token_scale: torch.Tensor | None = None,
        linear_latent_cache: torch.Tensor | None = None,
        linear_index_cache: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.forward(
            hidden,
            metadata,
            prev_topk_indices=prev_topk_indices,
            prev_selected_lengths=prev_selected_lengths,
            swa_selected_indices=swa_selected_indices,
            swa_selected_lengths=swa_selected_lengths,
            reuse_topk=reuse_topk,
            extra_cache=extra_cache,
            extra_slots=extra_slots,
            num_valid_tokens=num_valid_tokens,
            token_scale=token_scale,
            linear_latent_cache=linear_latent_cache,
            linear_index_cache=linear_index_cache,
        )

    def forward(
        self,
        hidden: torch.Tensor,
        metadata: IndexMetadata,
        *,
        prev_topk_indices: torch.Tensor | None = None,
        prev_selected_lengths: torch.Tensor | None = None,
        swa_selected_indices: torch.Tensor | None = None,
        swa_selected_lengths: torch.Tensor | None = None,
        reuse_topk: tuple[torch.Tensor, torch.Tensor] | None = None,
        extra_cache: torch.Tensor | None = None,
        extra_slots: torch.Tensor | None = None,
        num_valid_tokens: torch.Tensor | None = None,
        token_scale: torch.Tensor | None = None,
        linear_latent_cache: torch.Tensor | None = None,
        linear_index_cache: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run one pre-norm attention + MLP residual step and return ``(hidden, topk, selected_lengths)``."""
        if self._functional:
            norm_in = torch.empty_like(hidden)
            rms_norm(hidden, self.input_layernorm_weight, norm_in, self.eps, round_before_weight=True)
            attn_partial, topk_indices, selected_lengths = self.attention(
                norm_in,
                metadata,
                prev_topk_indices=prev_topk_indices,
                prev_selected_lengths=prev_selected_lengths,
                swa_selected_indices=swa_selected_indices,
                swa_selected_lengths=swa_selected_lengths,
                reuse_topk=reuse_topk,
                extra_cache=extra_cache,
                extra_slots=extra_slots,
                linear_latent_cache=linear_latent_cache,
                linear_index_cache=linear_index_cache,
            )

            if self.fused_attention_reduce:
                residual = hidden
                norm_mlp = self.attention_reduce(attn_partial, residual)
            else:
                attended = (
                    attn_partial
                    if getattr(self.attention_reduce, "single", False)
                    else self.attention_reduce(attn_partial)
                )
                if self.steering is not None:
                    attended = _apply_steering(attended, self.steering, token_scale)
                residual, norm_mlp = fused_add_rms_norm(
                    hidden,
                    attended,
                    self.post_attention_layernorm_weight,
                    self.post_eps,
                )

            if self.is_moe:
                if self.fused_mlp_reduce:
                    routed, shared = self.mlp(
                        norm_mlp,
                        num_valid_tokens=num_valid_tokens,
                        combine_output=False,
                    )
                    out = self.mlp_reduce(routed, residual, input_addend=shared)
                elif getattr(self.mlp_reduce, "fused_addend", False):
                    routed, shared = self.mlp(
                        norm_mlp,
                        num_valid_tokens=num_valid_tokens,
                        combine_output=False,
                    )
                    mlp_out = self.mlp_reduce(routed, addend=shared)
                    out = residual + mlp_out
                else:
                    mlp_partial = self.mlp(norm_mlp, num_valid_tokens=num_valid_tokens)
                    mlp_out = (
                        mlp_partial
                        if getattr(self.mlp_reduce, "single", False)
                        else self.mlp_reduce(mlp_partial)
                    )
                    out = residual + mlp_out
            else:
                mlp_partial = self.mlp(norm_mlp)
                if self.fused_mlp_reduce:
                    out = self.mlp_reduce(mlp_partial, residual)
                else:
                    mlp_out = (
                        mlp_partial
                        if getattr(self.mlp_reduce, "single", False)
                        else self.mlp_reduce(mlp_partial)
                    )
                    out = residual + mlp_out
            return out, topk_indices, selected_lengths

        s = self.scratch
        if s is None:
            raise RuntimeError("bound PreparedGlm54DecoderLayer requires active LayerScratch")
        if hidden is not s.residual:
            s.residual.copy_(hidden)
        rms_norm(s.residual, self.input_layernorm_weight, s.normalized, self.eps, round_before_weight=True)
        attn_partial, topk_indices, selected_lengths = self.attention(
            s.normalized,
            metadata,
            prev_topk_indices=prev_topk_indices,
            prev_selected_lengths=prev_selected_lengths,
            swa_selected_indices=swa_selected_indices,
            swa_selected_lengths=swa_selected_lengths,
            reuse_topk=reuse_topk,
            extra_cache=extra_cache,
            extra_slots=extra_slots,
        )

        if self.fused_attention_reduce:
            norm_mlp = self.attention_reduce(attn_partial, s.residual)
        else:
            attended = self.attention_reduce(attn_partial)
            if self.steering is not None:
                attended = _apply_steering(attended, self.steering, token_scale)
            s.residual.add_(attended)
            rms_norm(
                s.residual,
                self.post_attention_layernorm_weight,
                s.normalized,
                self.post_eps,
                round_before_weight=True,
            )
            norm_mlp = s.normalized

        if self.is_moe:
            if self.fused_mlp_reduce:
                routed, shared = self.mlp(
                    norm_mlp,
                    num_valid_tokens=num_valid_tokens,
                    combine_output=False,
                )
                self.mlp_reduce(routed, s.residual, input_addend=shared)
            elif getattr(self.mlp_reduce, "fused_addend", False):
                routed, shared = self.mlp(
                    norm_mlp,
                    num_valid_tokens=num_valid_tokens,
                    combine_output=False,
                )
                mlp_out = self.mlp_reduce(routed, addend=shared)
                s.residual.add_(mlp_out)
            else:
                mlp_out = self.mlp_reduce(self.mlp(norm_mlp, num_valid_tokens=num_valid_tokens))
                s.residual.add_(mlp_out)
        else:
            mlp_partial = self.mlp(norm_mlp)
            if self.fused_mlp_reduce:
                self.mlp_reduce(mlp_partial, s.residual)
            else:
                mlp_out = self.mlp_reduce(mlp_partial)
                s.residual.add_(mlp_out)

        return s.residual, topk_indices, selected_lengths


__all__ = [
    "DEFAULT_DENSE_INTERMEDIATE_SIZE",
    "LayerScratch",
    "PreparedGlm54DecoderLayer",
    "collect_attention_plans",
    "collect_mlp_plans",
    "fused_add_rms_norm",
    "warmup_glm54_add_rms_norm",
]
