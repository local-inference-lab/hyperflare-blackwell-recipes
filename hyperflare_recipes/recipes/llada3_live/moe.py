# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Dense SwiGLU MLP and 128-expert Top-8 grouped-sigmoid MoE (BF16 and b12x MXFP8) for LLaDA3.0-Live."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from hyperflare_recipes.components.bf16_experts import PreparedBF16Experts
from hyperflare_recipes.components.linear import prepare_projection
from hyperflare_recipes.components.moe import PreparedRoutedExperts
from ignition.preparation.persistent import persistent_copy
from ignition.preparation.rebuild_manifest import weight_container
from ignition.preparation.scratch import ScratchArena
from ignition.preparation.tensor_metadata import record_numeric_tensor

from .state import shared_decl


def route_group_limited_sigmoid(
    router_logits: torch.Tensor,
    expert_bias: torch.Tensor | None,
    *,
    num_experts_per_tok: int = 8,
    n_group: int = 8,
    topk_group: int = 4,
    routed_scaling_factor: float = 2.5,
    norm_topk_prob: bool = True,
    eps: float = 1e-20,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact ``LLaDA3LiveGate`` group-limited sigmoid Top-K routing.

    ``expert_bias`` shifts group/expert selection only; mixture weights gather
    unbiased sigmoid scores, normalize when ``norm_topk_prob=True``, and scale
    by ``routed_scaling_factor``.
    """
    tokens, num_experts = router_logits.shape
    scores = torch.sigmoid(router_logits.float())
    scores_for_choice = (
        scores + expert_bias.float().unsqueeze(0) if expert_bias is not None else scores
    )
    if n_group > 1 and topk_group < n_group:
        per_group = num_experts // n_group
        grouped = scores_for_choice.view(tokens, n_group, per_group)
        group_k = min(2, per_group)
        group_scores = grouped.topk(group_k, dim=-1).values.sum(dim=-1)
        group_idx = torch.topk(group_scores, k=topk_group, dim=-1, sorted=False).indices
        group_mask = torch.zeros_like(group_scores, dtype=torch.bool).scatter_(1, group_idx, True)
        score_mask = group_mask.unsqueeze(-1).expand(tokens, n_group, per_group).reshape(tokens, num_experts)
        scores_for_choice = scores_for_choice.masked_fill(~score_mask, float("-inf"))
    topk_idx = torch.topk(scores_for_choice, k=num_experts_per_tok, dim=-1, sorted=False).indices
    topk_weight = scores.gather(1, topk_idx)
    if norm_topk_prob and num_experts_per_tok > 1:
        topk_weight = topk_weight / topk_weight.sum(dim=-1, keepdim=True).clamp_min(eps)
    topk_weight = topk_weight * float(routed_scaling_factor)
    return topk_idx.to(torch.int32), topk_weight


@weight_container(("gate_up_proj", "down_proj"))
@dataclass(frozen=True)
class DenseMLPWeights:
    """SwiGLU MLP weights (Layer 0 dense MLP and Layers 1..23 shared experts)."""

    gate_up_proj: object  # BF16 Tensor or MXFP8LinearWeight [2 * I, H] ([gate, up])
    down_proj: object  # BF16 Tensor or MXFP8LinearWeight [H, I]


@weight_container(("gate_up_proj", "down_proj"))
@dataclass(frozen=True)
class BF16RoutedExpertsWeights:
    """Stacked BF16 routed expert weights for ``PreparedBF16Experts`` (``SILU=True``)."""

    gate_up_proj: torch.Tensor  # [E, 2 * I, H] ([gate, up])
    down_proj: torch.Tensor  # [E, H, I]


@weight_container(("router_weight", "expert_bias", "experts", "shared_expert"))
@dataclass(frozen=True)
class MoELayerWeights:
    """Complete MoE layer weights (FP32 router + bias + BF16 or MXFP8 routed experts + shared expert)."""

    router_weight: torch.Tensor  # [E, H] FP32
    expert_bias: torch.Tensor | None  # [E] FP32
    experts: object  # BF16RoutedExpertsWeights or b12x PreparedExperts (mxfp8_e8m0_k32)
    shared_expert: DenseMLPWeights | None = None


class PreparedLLaDA3LiveDenseMLP:
    """Prepared dense SwiGLU MLP supporting BF16 and b12x MXFP8 weights."""

    def __init__(
        self,
        weights: DenseMLPWeights,
        source: torch.Tensor,
        *,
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

        gu_decl = shared_decl(session, "mlp.0", (rows, out_gu), torch.bfloat16, device)
        mid_decl = shared_decl(session, "mlp.1", (rows, self.half), torch.bfloat16, device)
        out_decl = shared_decl(session, "mlp.2", (rows, hidden), torch.bfloat16, device)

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
        gate, up = self.gate_up(source).split(self.half, dim=-1)
        mid = (F.silu(gate.float()) * up.float()).to(source.dtype)
        return self.down(mid)


class PreparedLLaDA3LiveMoE:
    """Prepared LLaDA3.0-Live MoE block (128 routed experts Top-8 + 1 shared expert)."""

    def __init__(
        self,
        weights: MoELayerWeights,
        source: torch.Tensor,
        live_tokens: torch.Tensor,
        *,
        num_experts_per_tok: int = 8,
        n_group: int = 8,
        topk_group: int = 4,
        routed_scaling_factor: float = 2.5,
        norm_topk_prob: bool = True,
        session,
        name: str,
        workspace: ScratchArena | None = None,
    ) -> None:
        if weights.router_weight.dtype != torch.float32:
            raise ValueError(f"MoE router_weight must be float32, got {weights.router_weight.dtype}")
        record_numeric_tensor(weights.router_weight)
        if weights.expert_bias is not None:
            record_numeric_tensor(weights.expert_bias)

        rows, hidden = source.shape
        device = source.device
        self.weights = weights
        self.rows = rows
        self.num_experts_per_tok = int(num_experts_per_tok)
        self.n_group = int(n_group)
        self.topk_group = int(topk_group)
        self.routed_scaling_factor = float(routed_scaling_factor)
        self.norm_topk_prob = bool(norm_topk_prob)
        self._row_idx = persistent_copy(torch.arange(rows, dtype=torch.int32, device=device))
        record_numeric_tensor(self._row_idx)

        ids_decl = shared_decl(session, "moe.ids", (rows, self.num_experts_per_tok), torch.int32, device)
        w_decl = shared_decl(session, "moe.w", (rows, self.num_experts_per_tok), torch.float32, device)

        if isinstance(weights.experts, BF16RoutedExpertsWeights):
            record_numeric_tensor(weights.experts.gate_up_proj)
            record_numeric_tensor(weights.experts.down_proj)
            self._is_bf16_experts = True
            raw_routes_decl = shared_decl(
                session,
                "moe.bf16_routes",
                (rows, self.num_experts_per_tok, hidden),
                torch.bfloat16,
                device,
            )
            self.routed_experts = PreparedBF16Experts(
                source,
                weights.experts.gate_up_proj,
                weights.experts.down_proj,
                ids_decl,
                w_decl,
                raw_routes_decl,
                live_tokens,
            ).functional(session=session)
        else:
            self._is_bf16_experts = False
            routed_out_decl = shared_decl(session, "moe.mxfp8_out", (rows, hidden), torch.bfloat16, device)
            self.routed_experts = PreparedRoutedExperts(
                source,
                weights.experts,
                ids_decl,
                w_decl,
                routed_out_decl,
                session=session,
                name=f"{name}.experts",
                workspace=workspace,
            ).functional(session=session)

        self.shared_expert = (
            PreparedLLaDA3LiveDenseMLP(
                weights.shared_expert,
                source,
                session=session,
                name=f"{name}.shared",
                workspace=workspace,
            )
            if weights.shared_expert is not None
            else None
        )

    def __call__(self, source: torch.Tensor, live_tokens: torch.Tensor) -> torch.Tensor:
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
        valid_row = (self._row_idx < live_tokens.reshape(1))[:, None]
        masked_idx = torch.where(valid_row, topk_idx, -1).contiguous()
        masked_w = torch.where(valid_row, topk_weight, 0.0).contiguous()

        if self._is_bf16_experts:
            raw_routes = self.routed_experts.run(
                source.contiguous(),
                masked_idx,
                masked_w,
                live_tokens,
            )
            routed = (raw_routes.float() * masked_w.unsqueeze(-1)).sum(dim=1).to(source.dtype)
        else:
            routed = self.routed_experts(source.contiguous(), masked_idx, masked_w)

        if self.shared_expert is not None:
            routed = routed + self.shared_expert(source)
        return routed
