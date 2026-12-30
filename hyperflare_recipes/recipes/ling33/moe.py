# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Dense MLP, group-limited sigmoid MoE router, SwiGLU clamp, and SM12x Block-FP8 / BF16 experts for Ling-3.3-flash."""

from __future__ import annotations

from dataclasses import dataclass
import importlib
import weakref

import torch
import torch.nn.functional as F

from hyperflare_recipes.components.block_fp8 import BlockFP8Weight
from hyperflare_recipes.components.linear import prepare_projection
from ignition.preparation.persistent import persistent_copy
from ignition.preparation.rebuild_manifest import weight_container
from ignition.preparation.scratch import ScratchArena
from ignition.preparation.tuning import register_finalizer

from .state import shared_decl

_SESSION_MOE_WARMUP_KEYS: weakref.WeakKeyDictionary[object, set[tuple]] = (
    weakref.WeakKeyDictionary()
)


def swiglu_with_optional_limit(
    gate: torch.Tensor,
    up: torch.Tensor,
    *,
    swiglu_limit: float | None = None,
) -> torch.Tensor:
    """Compute SwiGLU ``silu(gate) * up`` with optional Ling-3.3 clamping (layers 64..71: limit=10.0).

    Matches ``BailingMoeV3MLP.forward`` in ``modeling_bailing_moe_v3_3.py``:
      - ``gate`` is activated via SiLU and clamped above at ``limit`` (``max=limit``).
      - ``up`` is clamped to ``[-limit, limit]``.
    """
    activated = F.silu(gate.float())
    up_f = up.float()
    if swiglu_limit is not None and swiglu_limit > 0.0:
        limit = float(swiglu_limit)
        activated = activated.clamp(max=limit)
        up_f = up_f.clamp(min=-limit, max=limit)
    return (activated * up_f).to(gate.dtype)


def route_group_limited_sigmoid(
    router_logits: torch.Tensor,
    expert_bias: torch.Tensor | None,
    *,
    num_experts_per_tok: int,
    n_group: int,
    topk_group: int,
    routed_scaling_factor: float,
    norm_topk_prob: bool = True,
    eps: float = 1e-20,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact ``BailingMoeV3Gate`` group-limited sigmoid routing.

    Returns ``(topk_idx [T, top_k] int32, topk_weight [T, top_k] float32)``.
    """
    tokens, num_experts = router_logits.shape
    scores = torch.sigmoid(router_logits.float())
    scores_for_choice = (
        scores + expert_bias.float().unsqueeze(0) if expert_bias is not None else scores
    )
    if n_group > 1 and topk_group < n_group:
        per_group = num_experts // n_group
        grouped = scores_for_choice.view(tokens, n_group, per_group)
        group_scores = grouped.topk(2, dim=-1).values.sum(dim=-1)
        group_idx = torch.topk(group_scores, k=topk_group, dim=-1, sorted=False).indices
        group_mask = torch.zeros_like(group_scores)
        group_mask.scatter_(1, group_idx, 1.0)
        score_mask = (
            group_mask.unsqueeze(-1)
            .expand(tokens, n_group, per_group)
            .reshape(tokens, num_experts)
        )
        scores_for_choice = scores_for_choice.masked_fill(
            ~score_mask.bool(), float("-inf")
        )
    topk_idx = torch.topk(
        scores_for_choice, k=num_experts_per_tok, dim=-1, sorted=False
    ).indices
    topk_weight = scores.gather(1, topk_idx)
    if norm_topk_prob and num_experts_per_tok > 1:
        topk_weight = topk_weight / (topk_weight.sum(dim=-1, keepdim=True) + eps)
    topk_weight = topk_weight * float(routed_scaling_factor)
    return topk_idx.to(torch.int32), topk_weight


@weight_container(("gate_up_proj", "down_proj"))
@dataclass(frozen=True)
class DenseMLPWeights:
    """SwiGLU MLP weights (used for layers 0..3 dense MLPs and TP-sharded shared experts)."""

    gate_up_proj: BlockFP8Weight | torch.Tensor  # [2 * I_padded, H] ([gate, up])
    down_proj: BlockFP8Weight | torch.Tensor  # [H, I_padded]
    valid_intermediate: int | None = None


@weight_container(("w1_weight", "w1_weight_sf", "w2_weight", "w2_weight_sf"))
@dataclass(frozen=True)
class BlockFP8ExpertsWeights:
    """Stacked Block-FP8 routed expert weights for native Blackwell SM12x MoE kernels.

    ``w1_weight`` stores ``[E_local, 2 * I, H]`` with ``[:I] = up_proj`` and
    ``[I:2*I] = gate_proj`` (matching FlashInfer SM12x FC1 SwiGLU convention).
    Scales are K-major ``[E_local, K // 128, N // 128]`` FP32.
    """

    w1_weight: torch.Tensor
    w1_weight_sf: torch.Tensor
    w2_weight: torch.Tensor
    w2_weight_sf: torch.Tensor
    expert_offset: int = 0
    total_experts: int | None = None


@weight_container(("router_weight", "expert_bias", "experts", "shared_expert"))
@dataclass(frozen=True)
class MoELayerWeights:
    """Complete MoE layer weights (router + optional bias + routed experts + optional shared expert)."""

    router_weight: torch.Tensor  # [E_total, H] FP32 (native router_dtype="fp32")
    expert_bias: torch.Tensor | None  # [E_total] FP32
    experts: BlockFP8ExpertsWeights
    shared_expert: DenseMLPWeights | None = None


class PreparedLingDenseMLP:
    """Prepared dense SwiGLU MLP with optional SwiGLU clamping and padded-shard masking."""

    def __init__(
        self,
        weights: DenseMLPWeights,
        source: torch.Tensor,
        *,
        swiglu_limit: float | None = None,
        valid_intermediate: int | None = None,
        session,
        name: str,
        workspace: ScratchArena | None = None,
    ) -> None:
        rows, hidden = source.shape
        device = source.device
        out_gu = (
            weights.gate_up_proj.shape[0]
            if isinstance(weights.gate_up_proj, torch.Tensor)
            else weights.gate_up_proj.out_features
        )
        self.half = out_gu // 2
        self.swiglu_limit = swiglu_limit
        eff_valid = (
            valid_intermediate
            if valid_intermediate is not None
            else weights.valid_intermediate
        )
        self.valid_intermediate = (
            eff_valid if (eff_valid is not None and eff_valid < self.half) else None
        )
        self._valid_mask: torch.Tensor | None = (
            persistent_copy(
                torch.arange(self.half, device=device) < self.valid_intermediate
            )
            if self.valid_intermediate is not None
            else None
        )

        gu_decl = shared_decl(session, "moe.0", (rows, out_gu), torch.bfloat16, device)
        mid_decl = shared_decl(
            session, "moe.1", (rows, self.half), torch.bfloat16, device
        )
        out_decl = shared_decl(session, "moe.2", (rows, hidden), torch.bfloat16, device)

        self.gate_up = prepare_projection(
            source,
            weights.gate_up_proj,
            gu_decl,
            session=session,
            name=f"{name}.gate_up",
            workspace=workspace,
        ).functional(session=session)
        self.down = prepare_projection(
            mid_decl,
            weights.down_proj,
            out_decl,
            session=session,
            name=f"{name}.down",
            workspace=workspace,
        ).functional(session=session)

    def __call__(self, source: torch.Tensor) -> torch.Tensor:
        gu = self.gate_up(source)
        gate, up = gu.split(self.half, dim=-1)
        mid = swiglu_with_optional_limit(gate, up, swiglu_limit=self.swiglu_limit)
        if self._valid_mask is not None:
            mid = torch.where(self._valid_mask, mid, 0)
        return self.down(mid)


def _sm12x_moe_scratch_shapes(
    tokens: int,
    top_k: int,
    hidden: int,
    intermediate: int,
    num_experts: int,
) -> tuple[tuple[int, ...], tuple[int, ...], tuple[int, int], tuple[int, int]]:
    """Return explicit graph-local scratch tensor shapes for the SM12x Block-FP8 MoE op."""
    from flashinfer.fused_moe.cute_dsl.blackwell_sm12x.moe_fp8_fc1_act_q1 import (
        out_sf_shape,
    )
    from flashinfer.fused_moe.cute_dsl.blackwell_sm12x.moe_fp8_q0_route_triton import (
        fp8_q0_route_workspace_shapes,
    )

    total_pairs = int(tokens) * int(top_k)
    shape13, shape2 = fp8_q0_route_workspace_shapes(
        int(tokens), int(hidden), int(top_k), int(num_experts)
    )
    q1_shape = (total_pairs, int(intermediate))
    sf1_shape = tuple(
        int(d) for d in out_sf_shape(total_pairs, int(intermediate), int(num_experts))
    )
    return tuple(shape13), tuple(shape2), q1_shape, sf1_shape


def _supports_predicated_fc2_scatter() -> bool:
    """True when FlashInfer SM12x FP8 FC2 finalize predicates scatter on local < m_valid."""
    try:
        mod = importlib.import_module(
            "flashinfer.fused_moe.cute_dsl.blackwell_sm12x.moe_fp8_fc2_finalize"
        )
    except ImportError:
        return False
    return bool(getattr(mod, "SUPPORTS_PREDICATED_FC2_SCATTER", False))


@torch.library.custom_op(
    "flare::ling33_sm12x_block_fp8_moe",
    mutates_args=("output", "workspace13", "workspace2", "q1", "sf1"),
)
def _sm12x_block_fp8_moe_op(
    x: torch.Tensor,
    route_idx: torch.Tensor,
    route_w: torch.Tensor,
    w1_weight: torch.Tensor,
    w1_weight_sf: torch.Tensor,
    w2_weight: torch.Tensor,
    w2_weight_sf: torch.Tensor,
    workspace13: torch.Tensor,
    workspace2: torch.Tensor,
    q1: torch.Tensor,
    sf1: torch.Tensor,
    output: torch.Tensor,
    swiglu_limit: float,
) -> None:
    from flashinfer.fused_moe.cute_dsl.blackwell_sm12x.moe_fp8_fc1_act_q1 import (
        cute_dsl_sm12x_fc1_act_q1_fp8,
    )
    from flashinfer.fused_moe.cute_dsl.blackwell_sm12x.moe_fp8_fc2_finalize import (
        cute_dsl_sm12x_fc2_finalize_fp8,
    )
    from flashinfer.fused_moe.cute_dsl.blackwell_sm12x.moe_fp8_q0_route_triton import (
        fp8_q0_route_triton,
    )
    from flashinfer.tllm_enums import ActivationType

    tokens = int(x.shape[0])
    num_experts = int(w1_weight.shape[0])
    limit_arg = None if swiglu_limit <= 0.0 else float(swiglu_limit)

    offsets, token_map, route_weights, a_q, a_scale = fp8_q0_route_triton(
        x,
        route_idx,
        route_w,
        num_experts,
        workspace13=workspace13,
        workspace2=workspace2,
    )
    # FC1 writes every routed row (< m_boundary) in q1. Skip q1.zero_() when
    # FlashInfer advertises predicated FC2 scatter (local < m_valid), and fall
    # back to zeroing q1 on older installs so unwritten tail rows stay harmless.
    # sf1 and output still require zeroing for padded scale columns and atomic scatter.
    if not _supports_predicated_fc2_scatter():
        q1.zero_()
    sf1.zero_()
    cute_dsl_sm12x_fc1_act_q1_fp8(
        a_q,
        a_scale,
        w1_weight,
        w1_weight_sf,
        offsets,
        activation=ActivationType.Swiglu,
        swiglu_limit=limit_arg,
        out_q=q1,
        out_sf=sf1,
    )
    output.zero_()
    cute_dsl_sm12x_fc2_finalize_fp8(
        q1,
        sf1,
        w2_weight,
        w2_weight_sf,
        offsets,
        token_map,
        route_weights,
        tokens,
        out=output,
    )


@_sm12x_block_fp8_moe_op.register_fake
def _fake_sm12x_block_fp8_moe_op(
    x: torch.Tensor,
    route_idx: torch.Tensor,
    route_w: torch.Tensor,
    w1_weight: torch.Tensor,
    w1_weight_sf: torch.Tensor,
    w2_weight: torch.Tensor,
    w2_weight_sf: torch.Tensor,
    workspace13: torch.Tensor,
    workspace2: torch.Tensor,
    q1: torch.Tensor,
    sf1: torch.Tensor,
    output: torch.Tensor,
    swiglu_limit: float,
) -> None:
    pass


def _mask_ep_routes(
    topk_idx: torch.Tensor,
    topk_weight: torch.Tensor,
    *,
    expert_offset: int,
    num_experts: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Shift global expert IDs by ``expert_offset`` and mask peer EP IDs to ``-1`` (fusable under Inductor)."""
    local_idx = topk_idx.to(torch.int32) - int(expert_offset)
    in_range = (local_idx >= 0) & (local_idx < int(num_experts))
    route_idx = torch.where(in_range, local_idx, -1).contiguous()
    route_w = torch.where(in_range, topk_weight.float(), 0.0).contiguous()
    return route_idx, route_w


class PreparedLingMoE:
    """Prepared Ling-3.3-flash MoE block (group-limited sigmoid router + routed + TP-sharded shared expert)."""

    def __init__(
        self,
        weights: MoELayerWeights,
        source: torch.Tensor,
        *,
        num_experts_per_tok: int = 8,
        n_group: int = 8,
        topk_group: int = 4,
        routed_scaling_factor: float = 2.5,
        norm_topk_prob: bool = True,
        expert_swiglu_limit: float | None = None,
        shared_swiglu_limit: float | None = None,
        shared_valid_intermediate: int | None = None,
        session,
        name: str,
        workspace: ScratchArena | None = None,
    ) -> None:
        rows, hidden = source.shape
        device = source.device
        if weights.router_weight.dtype != torch.float32:
            raise ValueError(
                "PreparedLingMoE expects float32 router_weight (converted at load time), "
                f"got {weights.router_weight.dtype}"
            )

        self.weights = weights
        self.num_experts_per_tok = int(num_experts_per_tok)
        self.n_group = int(n_group)
        self.topk_group = int(topk_group)
        self.routed_scaling_factor = float(routed_scaling_factor)
        self.norm_topk_prob = bool(norm_topk_prob)
        self.expert_swiglu_limit = expert_swiglu_limit
        self.shared_swiglu_limit = shared_swiglu_limit
        exp = weights.experts
        intermediate = int(exp.w2_weight.shape[2])
        num_experts = int(exp.w1_weight.shape[0])
        self._fp8_scratch_shapes = _sm12x_moe_scratch_shapes(
            rows, self.num_experts_per_tok, hidden, intermediate, num_experts
        )
        if session is not None and device.type == "cuda":
            self._register_sm12x_warmup(
                session,
                rows=rows,
                hidden=hidden,
                intermediate=intermediate,
                num_experts=num_experts,
                device=device,
            )

        # Ling-3.3-flash specifies router_dtype="fp32"; run router GEMM directly in FP32.
        self.shared_expert = (
            PreparedLingDenseMLP(
                weights.shared_expert,
                source,
                swiglu_limit=shared_swiglu_limit,
                valid_intermediate=shared_valid_intermediate,
                session=session,
                name=f"{name}.shared",
                workspace=workspace,
            )
            if weights.shared_expert is not None
            else None
        )

    def _register_sm12x_warmup(
        self,
        session,
        *,
        rows: int,
        hidden: int,
        intermediate: int,
        num_experts: int,
        device: torch.device,
    ) -> None:
        """Warm Triton + CuTeDSL SM12x MoE kernels once per shape before CUDA graph capture."""
        exp = self.weights.experts
        offset = int(exp.expert_offset)
        limit_val = (
            0.0 if self.expert_swiglu_limit is None else float(self.expert_swiglu_limit)
        )
        key = (
            int(rows),
            self.num_experts_per_tok,
            int(hidden),
            int(intermediate),
            int(num_experts),
            offset,
            limit_val,
            str(device),
        )
        seen = _SESSION_MOE_WARMUP_KEYS.setdefault(session, set())
        if key in seen:
            return
        seen.add(key)

        shape13, shape2, q1_shape, sf1_shape = self._fp8_scratch_shapes

        def _warmup() -> None:
            x = torch.zeros((rows, hidden), dtype=torch.bfloat16, device=device)
            # Include local expert IDs at the rank's real offset and, under EP, a peer
            # expert ID so both local routing and the -1 non-local skip branch warm up.
            base_ids = (
                torch.arange(self.num_experts_per_tok, dtype=torch.int32, device=device)
                .remainder(num_experts)
                .add(offset)
            )
            total = (
                int(exp.total_experts)
                if exp.total_experts is not None
                else int(self.weights.router_weight.shape[0])
            )
            if total > num_experts and self.num_experts_per_tok > 1:
                base_ids[-1] = (offset + num_experts) % total
            topk_idx = base_ids.unsqueeze(0).expand(rows, -1).contiguous()
            topk_w = torch.full(
                (rows, self.num_experts_per_tok),
                1.0 / max(self.num_experts_per_tok, 1),
                dtype=torch.float32,
                device=device,
            )
            route_idx, route_w = _mask_ep_routes(
                topk_idx, topk_w, expert_offset=offset, num_experts=num_experts
            )
            ws13 = torch.empty(shape13, dtype=torch.bfloat16, device=device)
            ws2 = torch.empty(shape2, dtype=torch.bfloat16, device=device)
            q1 = torch.empty(q1_shape, dtype=torch.float8_e4m3fn, device=device)
            sf1 = torch.empty(sf1_shape, dtype=torch.float32, device=device)
            out = torch.empty_like(x)
            _sm12x_block_fp8_moe_op(
                x,
                route_idx,
                route_w,
                exp.w1_weight,
                exp.w1_weight_sf,
                exp.w2_weight,
                exp.w2_weight_sf,
                ws13,
                ws2,
                q1,
                sf1,
                out,
                limit_val,
            )

        register_finalizer(session, _warmup)

    def __call__(self, source: torch.Tensor) -> torch.Tensor:
        router_logits = F.linear(source.float(), self.weights.router_weight)
        topk_idx, topk_weight = route_group_limited_sigmoid(
            router_logits,
            self.weights.expert_bias,
            num_experts_per_tok=self.num_experts_per_tok,
            n_group=self.n_group,
            topk_group=self.topk_group,
            routed_scaling_factor=self.routed_scaling_factor,
            norm_topk_prob=self.norm_topk_prob,
        )
        exp = self.weights.experts
        tokens, hidden = int(source.shape[0]), int(source.shape[1])
        num_experts = int(exp.w1_weight.shape[0])
        intermediate = int(exp.w2_weight.shape[2])
        if self._fp8_scratch_shapes[2][0] == tokens * self.num_experts_per_tok:
            shape13, shape2, q1_shape, sf1_shape = self._fp8_scratch_shapes
        else:
            shape13, shape2, q1_shape, sf1_shape = _sm12x_moe_scratch_shapes(
                tokens, self.num_experts_per_tok, hidden, intermediate, num_experts
            )
        route_idx, route_w = _mask_ep_routes(
            topk_idx,
            topk_weight,
            expert_offset=int(exp.expert_offset),
            num_experts=num_experts,
        )
        ws13 = torch.empty(shape13, dtype=torch.bfloat16, device=source.device)
        ws2 = torch.empty(shape2, dtype=torch.bfloat16, device=source.device)
        q1 = torch.empty(q1_shape, dtype=torch.float8_e4m3fn, device=source.device)
        sf1 = torch.empty(sf1_shape, dtype=torch.float32, device=source.device)
        routed = torch.empty_like(source)
        _sm12x_block_fp8_moe_op(
            source.contiguous(),
            route_idx,
            route_w,
            exp.w1_weight,
            exp.w1_weight_sf,
            exp.w2_weight,
            exp.w2_weight_sf,
            ws13,
            ws2,
            q1,
            sf1,
            routed,
            0.0
            if self.expert_swiglu_limit is None
            else float(self.expert_swiglu_limit),
        )
        if self.shared_expert is not None:
            routed = routed + self.shared_expert(source)
        return routed
