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
from b12x.moe._fused_router_topk import FUSED_ROUTER_TOPK_MAX_ROWS
from flashinfer.triton.norm import rms_norm

from hyperflare_recipes.components.collectives import (
    PreparedAllReduce,
    PreparedAllReduceAdd,
    PreparedAllReduceRMSNorm,
)
from hyperflare_recipes.components.mlp import MLPScratch, PreparedMLP
from hyperflare_recipes.components.steering import LayerSteeringV2, project_subspace_steering
from hyperflare_recipes.components.swa_slot_builder import PreparedSwaSlotBuilder
from hyperflare_recipes.components.weights import MLPWeights
from ignition.preparation.tensor_metadata import record_numeric_tensor

from .contract import LOOP_SWA_WINDOW, PAGE_RECORDS
from .dcp_ops import pdl_l2_fill
from .indexer import IndexMetadata
from .mla import HIDDEN_SIZE, MLAScratch, PreparedGlm54MLA
from .moe import SUPPORTED_WORLD_SIZES, MoeScratch, PreparedGlm54Moe
from .parallel import local_attention_heads, local_dense_intermediate
from .state import MLAState
from .weights import BF16ExpertWeights, LayerWeights, MoEWeights

DEFAULT_DENSE_INTERMEDIATE_SIZE = 12288


@triton.jit
def _glm54_add_rms_norm_kernel(
    h_ptr,
    a_ptr,
    w_ptr,
    r_out_ptr,
    y_out_ptr,
    h_stride,
    a_stride,
    r_stride,
    y_stride,
    N: tl.constexpr,
    EPS: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    """Single-pass fused BF16 residual add + RMSNorm with exact round_before_weight=True.

    Matches `r = (h + a).to(bf16); y = rms_norm(r, w, eps, round_before_weight=True)` to 0 ULP.
    """
    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    h = tl.load(h_ptr + row * h_stride + offs, mask=mask, other=0.0).to(tl.float32)
    a = tl.load(a_ptr + row * a_stride + offs, mask=mask, other=0.0).to(tl.float32)
    r_bf16 = (h + a).to(tl.bfloat16)
    tl.store(r_out_ptr + row * r_stride + offs, r_bf16, mask=mask)
    x = r_bf16.to(tl.float32)
    inv_rms = tl.rsqrt(tl.sum(x * x) / N + EPS)
    w = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    normed = (x * inv_rms).to(tl.bfloat16).to(tl.float32)
    y = (normed * w).to(tl.bfloat16)
    tl.store(y_out_ptr + row * y_stride + offs, y, mask=mask)


@torch.library.custom_op(
    "flare::glm54_add_rms_norm",
    mutates_args=("residual_out", "norm_out"),
)
def _glm54_add_rms_norm_op(
    hidden: torch.Tensor,
    attended: torch.Tensor,
    weight: torch.Tensor,
    residual_out: torch.Tensor,
    norm_out: torch.Tensor,
    eps: float,
) -> None:
    rows, n = hidden.shape
    block_size = triton.next_power_of_2(n)
    num_warps = max(8, min(32, block_size // 256))
    with torch.cuda.device(hidden.device):
        _glm54_add_rms_norm_kernel[(rows,)](
            hidden,
            attended,
            weight,
            residual_out,
            norm_out,
            hidden.stride(0),
            attended.stride(0),
            residual_out.stride(0),
            norm_out.stride(0),
            N=n,
            EPS=eps,
            BLOCK_SIZE=block_size,
            num_warps=num_warps,
        )


@_glm54_add_rms_norm_op.register_fake
def _glm54_add_rms_norm_fake(
    hidden: torch.Tensor,
    attended: torch.Tensor,
    weight: torch.Tensor,
    residual_out: torch.Tensor,
    norm_out: torch.Tensor,
    eps: float,
) -> None:
    pass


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
        dcp_size: int = 1,
        has_indexer: bool = True,
        has_swa: bool = True,
        empty: bool = False,
    ) -> LayerScratch:
        if world_size not in SUPPORTED_WORLD_SIZES:
            raise ValueError(
                f"GLM-5.4 decoder layer scratch requires world_size in {SUPPORTED_WORLD_SIZES}, "
                f"got {world_size!r}"
            )
        if type(tokens) is not int or tokens <= 0:
            raise ValueError(f"GLM-5.4 decoder layer scratch requires positive token capacity, got {tokens!r}")
        local_dense = (
            local_dense_intermediate(world_size, intermediate_size)
            if not sparse
            else 0
        )
        alloc = torch.empty if empty else torch.zeros

        def buf() -> torch.Tensor:
            return alloc((tokens, HIDDEN_SIZE), dtype=torch.bfloat16, device=device)

        attention = MLAScratch.allocate(
            tokens,
            local_attention_heads(world_size),
            blocks,
            mode,
            device,
            page_tokens=page_tokens,
            loop_swa_window=loop_swa_window,
            dcp_size=dcp_size,
            has_indexer=has_indexer,
            has_swa=has_swa,
            empty=empty,
        )
        mlp: MLPScratch | MoeScratch = (
            MoeScratch.allocate(tokens, world_size, device)
            if sparse
            else MLPScratch.allocate(tokens, HIDDEN_SIZE, local_dense, device)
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
        world_size: int | None = None,
        steering: LayerSteeringV2 | None = None,
        next_input_layernorm: torch.Tensor | None = None,
        next_input_eps: float | None = None,
        next_prefetch_qkv_a: object | None = None,
        dcp=None,
    ) -> None:
        if mode not in ("decode", "prefill"):
            raise ValueError(f"GLM-5.4 decoder layer mode must be 'decode' or 'prefill', got {mode!r}")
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
        self.eps = float(module.input_layernorm.variance_epsilon)
        self.post_eps = float(module.post_attention_layernorm.variance_epsilon)
        self.input_layernorm_weight = in_norm
        self.post_attention_layernorm_weight = post_norm
        self.scratch: LayerScratch | None = scratch
        self.steering: LayerSteeringV2 | None = steering
        self._functional = False
        self._shared_functional = False
        self._shared_owner: PreparedGlm54DecoderLayer = self

        extra_prefetch: tuple[object, ...] = ()
        if dcp is not None and mode == "decode":
            if isinstance(layer_weights.mlp, MoEWeights):
                extra_prefetch = tuple(
                    w
                    for w in (
                        layer_weights.mlp.shared.gate_up,
                        layer_weights.mlp.shared.down,
                        layer_weights.mlp.router,
                    )
                    if w is not None
                )
            elif isinstance(layer_weights.mlp, MLPWeights):
                extra_prefetch = (
                    (layer_weights.mlp.gate_up,) if layer_weights.mlp.gate_up is not None else ()
                )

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
            extra_prefetch_weights=extra_prefetch,
        )

        self.is_moe = isinstance(layer_weights.mlp, MoEWeights)
        rows = int(scratch.residual.shape[0])

        will_use_fused_router = bool(
            self.is_moe
            and mode == "decode"
            and not isinstance(layer_weights.mlp.experts, BF16ExpertWeights)
            and rows <= FUSED_ROUTER_TOPK_MAX_ROWS
            and layer_weights.mlp.router.dtype == torch.bfloat16
            and layer_weights.mlp.correction.dtype in (torch.float32, torch.bfloat16)
        )
        self.fused_attention_reduce = (
            steering is None and PreparedAllReduceRMSNorm.fits(runtime, scratch.attention.output)
        )
        self._attn_l2_pf0: torch.Tensor | None = None
        self._attn_l2_pf1: torch.Tensor | None = None
        self._attn_l2_pf2: torch.Tensor | None = None
        self._attn_l2_max_b0: int = 0
        self._attn_l2_max_b1: int = 0
        self._attn_l2_max_b2: int = 0
        if self.fused_attention_reduce:
            attn_use_pdl = bool(will_use_fused_router)
            self.attention_reduce: PreparedAllReduceRMSNorm | PreparedAllReduce = PreparedAllReduceRMSNorm(
                scratch.attention.output,
                scratch.residual,
                post_norm,
                scratch.normalized,
                eps=self.post_eps,
                runtime=runtime,
                coordinator=coordinator,
                session=session,
                name=f"{name}.attention_reduce_norm",
                round_before_weight=True,
                use_pdl=attn_use_pdl,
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

        self._mlp_l2_pf0: torch.Tensor | None = None
        self._mlp_l2_max_b0: int = 0
        next_norm_pdl = False

        self.fused_mlp_next_norm = False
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
                world_size=world_size,
                num_valid_tokens=num_valid_tokens,
            )
            can_fuse_next_norm = (
                next_input_layernorm is not None
                and next_input_eps is not None
                and PreparedAllReduceRMSNorm.fits(runtime, scratch.mlp.routed)
            )
            if can_fuse_next_norm:
                record_numeric_tensor(next_input_layernorm)
                self.fused_mlp_reduce = True
                self.fused_mlp_next_norm = True
                self.mlp_reduce: PreparedAllReduceRMSNorm | PreparedAllReduceAdd | PreparedAllReduce = (
                    PreparedAllReduceRMSNorm(
                        scratch.mlp.routed,
                        scratch.residual,
                        next_input_layernorm,
                        scratch.normalized,
                        eps=float(next_input_eps),
                        runtime=runtime,
                        coordinator=coordinator,
                        session=session,
                        name=f"{name}.mlp_reduce_next_norm",
                        round_before_weight=True,
                        input_addend=scratch.mlp.shared.output,
                        use_pdl=next_norm_pdl,
                    )
                )
            else:
                self.fused_mlp_reduce = PreparedAllReduceAdd.fits(runtime, scratch.mlp.routed)
                if self.fused_mlp_reduce:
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
                    combine_output=not (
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
            can_fuse_next_norm = (
                next_input_layernorm is not None
                and next_input_eps is not None
                and PreparedAllReduceRMSNorm.fits(runtime, scratch.mlp.output)
            )
            if can_fuse_next_norm:
                record_numeric_tensor(next_input_layernorm)
                self.fused_mlp_reduce = True
                self.fused_mlp_next_norm = True
                self.mlp_reduce = PreparedAllReduceRMSNorm(
                    scratch.mlp.output,
                    scratch.residual,
                    next_input_layernorm,
                    scratch.normalized,
                    eps=float(next_input_eps),
                    runtime=runtime,
                    coordinator=coordinator,
                    session=session,
                    name=f"{name}.mlp_reduce_next_norm",
                    round_before_weight=True,
                    use_pdl=next_norm_pdl,
                )
            else:
                self.fused_mlp_reduce = PreparedAllReduceAdd.fits(runtime, scratch.mlp.output)
                if self.fused_mlp_reduce:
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
        view._attn_l2_pf0 = self._attn_l2_pf0
        view._attn_l2_pf1 = self._attn_l2_pf1
        view._attn_l2_pf2 = self._attn_l2_pf2
        view._attn_l2_max_b0 = self._attn_l2_max_b0
        view._attn_l2_max_b1 = self._attn_l2_max_b1
        view._attn_l2_max_b2 = self._attn_l2_max_b2
        view.is_moe = self.is_moe
        view.mlp = self.mlp
        view.fused_mlp_reduce = self.fused_mlp_reduce
        view.fused_mlp_next_norm = self.fused_mlp_next_norm
        view.mlp_reduce = self.mlp_reduce
        view._mlp_l2_pf0 = self._mlp_l2_pf0
        view._mlp_l2_max_b0 = self._mlp_l2_max_b0
        return view

    def _functionalize_shared(self, *, session) -> None:
        if self._shared_functional:
            return
        self.attention_reduce.functional(session=session)
        self.mlp.functional(session=session)
        self.mlp_reduce.functional(session=session)
        self._shared_functional = True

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
        linear_latent_cache: torch.Tensor | None = None,
        linear_index_cache: torch.Tensor | None = None,
        dcp_visible: torch.Tensor | None = None,
        num_valid_tokens: torch.Tensor | None = None,
        token_scale: torch.Tensor | None = None,
        pre_normed: torch.Tensor | None = None,
        return_next_norm: bool = False,
    ):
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
            linear_latent_cache=linear_latent_cache,
            linear_index_cache=linear_index_cache,
            dcp_visible=dcp_visible,
            num_valid_tokens=num_valid_tokens,
            token_scale=token_scale,
            pre_normed=pre_normed,
            return_next_norm=return_next_norm,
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
        linear_latent_cache: torch.Tensor | None = None,
        linear_index_cache: torch.Tensor | None = None,
        dcp_visible: torch.Tensor | None = None,
        num_valid_tokens: torch.Tensor | None = None,
        token_scale: torch.Tensor | None = None,
        pre_normed: torch.Tensor | None = None,
        return_next_norm: bool = False,
    ):
        """Run one pre-norm attention + MLP residual step and return ``(hidden, topk, selected_lengths[, next_norm])``."""
        next_norm: torch.Tensor | None = None
        if self._functional:
            if pre_normed is not None:
                norm_in = pre_normed
            else:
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
                dcp_visible=dcp_visible,
            )

            if self.fused_attention_reduce:
                residual = hidden
                norm_mlp = self.attention_reduce(attn_partial, residual)
                if (
                    self._attn_l2_pf0 is not None
                    or self._attn_l2_pf1 is not None
                    or self._attn_l2_pf2 is not None
                ):
                    pdl_l2_fill(
                        self._attn_l2_pf0,
                        self._attn_l2_pf1,
                        [norm_mlp, residual],
                        t2=self._attn_l2_pf2,
                        max_b0=self._attn_l2_max_b0,
                        max_b1=self._attn_l2_max_b1,
                        max_b2=self._attn_l2_max_b2,
                        ctas=96,
                    )
            else:
                attended = (
                    attn_partial
                    if getattr(self.attention_reduce, "single", False)
                    else self.attention_reduce(attn_partial)
                )
                if self.steering is not None:
                    attended = _apply_steering(attended, self.steering, token_scale)
                    residual = hidden + attended
                    norm_mlp = torch.empty_like(residual)
                    rms_norm(
                        residual,
                        self.post_attention_layernorm_weight,
                        norm_mlp,
                        self.post_eps,
                        round_before_weight=True,
                    )
                else:
                    residual = torch.empty_like(hidden)
                    norm_mlp = torch.empty_like(hidden)
                    _glm54_add_rms_norm_op(
                        hidden,
                        attended,
                        self.post_attention_layernorm_weight,
                        residual,
                        norm_mlp,
                        self.post_eps,
                    )

            if self.is_moe:
                if self.fused_mlp_next_norm:
                    routed, shared = self.mlp(
                        norm_mlp,
                        num_valid_tokens=num_valid_tokens,
                        combine_output=False,
                    )
                    next_norm = self.mlp_reduce(routed, residual, input_addend=shared)
                    if self._mlp_l2_pf0 is not None:
                        pdl_l2_fill(
                            self._mlp_l2_pf0,
                            None,
                            [next_norm, residual],
                            max_b0=self._mlp_l2_max_b0,
                            max_b1=0,
                            max_b2=0,
                            ctas=96,
                        )
                    out = residual
                elif self.fused_mlp_reduce:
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
                if self.fused_mlp_next_norm:
                    next_norm = self.mlp_reduce(mlp_partial, residual)
                    if self._mlp_l2_pf0 is not None:
                        pdl_l2_fill(
                            self._mlp_l2_pf0,
                            None,
                            [next_norm, residual],
                            max_b0=self._mlp_l2_max_b0,
                            max_b1=0,
                            max_b2=0,
                            ctas=96,
                        )
                    out = residual
                elif self.fused_mlp_reduce:
                    out = self.mlp_reduce(mlp_partial, residual)
                else:
                    mlp_out = (
                        mlp_partial
                        if getattr(self.mlp_reduce, "single", False)
                        else self.mlp_reduce(mlp_partial)
                    )
                    out = residual + mlp_out
            if return_next_norm:
                return out, topk_indices, selected_lengths, next_norm
            return out, topk_indices, selected_lengths

        s = self.scratch
        if s is None:
            raise RuntimeError("bound PreparedGlm54DecoderLayer requires active LayerScratch")
        if hidden is not s.residual:
            s.residual.copy_(hidden)
        if pre_normed is not None:
            if pre_normed is not s.normalized:
                s.normalized.copy_(pre_normed)
        else:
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
            else:
                _glm54_add_rms_norm_op(
                    s.residual,
                    attended,
                    self.post_attention_layernorm_weight,
                    s.residual,
                    s.normalized,
                    self.post_eps,
                )
            norm_mlp = s.normalized

        if self.is_moe:
            if self.fused_mlp_next_norm:
                routed, shared = self.mlp(
                    norm_mlp,
                    num_valid_tokens=num_valid_tokens,
                    combine_output=False,
                )
                next_norm = self.mlp_reduce(routed, s.residual, input_addend=shared)
            elif self.fused_mlp_reduce:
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
            if self.fused_mlp_next_norm:
                next_norm = self.mlp_reduce(mlp_partial, s.residual)
            elif self.fused_mlp_reduce:
                self.mlp_reduce(mlp_partial, s.residual)
            else:
                mlp_out = self.mlp_reduce(mlp_partial)
                s.residual.add_(mlp_out)

        if return_next_norm:
            return s.residual, topk_indices, selected_lengths, next_norm
        return s.residual, topk_indices, selected_lengths


__all__ = [
    "DEFAULT_DENSE_INTERMEDIATE_SIZE",
    "LayerScratch",
    "PreparedGlm54DecoderLayer",
]
