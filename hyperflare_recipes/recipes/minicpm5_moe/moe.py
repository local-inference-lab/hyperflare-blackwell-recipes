# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Prepared MiniCPM5-MoE sigmoid top-k routing, BF16 or NVFP4 SwiGLU routed experts, and ungated shared expert."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from hyperflare_recipes.components.bf16_experts import BF16ExpertScratch, PreparedBF16Experts
from hyperflare_recipes.components.mlp import MLPScratch, PreparedMLP
from hyperflare_recipes.components.moe import PreparedRoutedExperts, PreparedRouter, RouterScratch
from hyperflare_recipes.components.weights import MLPWeights
from ignition.preparation.persistent import persistent_copy
from ignition.preparation.rebuild_manifest import weight_container
from ignition.preparation.tensor_metadata import record_numeric_tensor

from .config import ModelConfig


@weight_container(("gate_up", "down"))
@dataclass(frozen=True)
class BF16ExpertWeights:
    """Contiguous BF16 routed-expert weights in ``[gate, up]`` layout for ``PreparedBF16Experts``."""

    gate_up: torch.Tensor
    down: torch.Tensor


@weight_container(("router", "correction", "shared", "experts"))
@dataclass(frozen=True)
class MiniCPM5MoeWeights:
    """Per-layer router, FP32 score correction bias, ungated shared SwiGLU MLP, and BF16 or NVFP4 routed experts."""

    router: torch.Tensor
    correction: torch.Tensor
    shared: MLPWeights
    experts: BF16ExpertWeights | object


@dataclass(frozen=True)
class MiniCPM5MoeScratch:
    """Caller-owned preparation scratch buffers for one MiniCPM5-MoE sparse or dense block."""

    router_logits: torch.Tensor
    router: RouterScratch
    shared: MLPScratch
    dense: MLPScratch
    routes: torch.Tensor
    routed: torch.Tensor
    bf16: BF16ExpertScratch
    output: torch.Tensor

    @classmethod
    def allocate(cls, tokens: int, config: ModelConfig, device) -> MiniCPM5MoeScratch:
        if type(tokens) is not int or tokens <= 0:
            raise ValueError("MiniCPM5-MoE scratch requires positive token capacity")
        hidden = config.hidden
        experts = config.num_experts
        top_k = config.top_k
        moe_inter = config.moe_intermediate
        shared_inter = config.shared_intermediate
        dense_inter = config.intermediate_size

        return cls(
            router_logits=torch.zeros((tokens, experts), dtype=torch.float32, device=device),
            router=RouterScratch.allocate(tokens, device, experts=experts, top_k=top_k),
            shared=MLPScratch.allocate(tokens, hidden, shared_inter, device),
            dense=MLPScratch.allocate(tokens, hidden, dense_inter, device),
            routes=torch.zeros((tokens, top_k, hidden), dtype=torch.bfloat16, device=device),
            routed=torch.zeros((tokens, hidden), dtype=torch.bfloat16, device=device),
            bf16=BF16ExpertScratch.allocate(tokens, top_k, experts, moe_inter, device=device),
            output=torch.zeros((tokens, hidden), dtype=torch.bfloat16, device=device),
        )

    def rows(self, tokens: int) -> MiniCPM5MoeScratch:
        if type(tokens) is not int or not 0 < tokens <= self.output.shape[0]:
            raise ValueError("MiniCPM5-MoE rows exceed scratch capacity")
        top_k = int(self.router.ids.shape[1])
        return MiniCPM5MoeScratch(
            router_logits=self.router_logits[:tokens],
            router=self.router.rows(tokens),
            shared=self.shared.rows(tokens),
            dense=self.dense.rows(tokens),
            routes=self.routes[:tokens],
            routed=self.routed[:tokens],
            bf16=self.bf16.rows(tokens, top_k),
            output=self.output[:tokens],
        )


def _linear_geometry(weight) -> tuple[int, int]:
    if isinstance(weight, torch.Tensor):
        if weight.ndim != 2:
            raise ValueError("expected rank-2 linear weight tensor")
        return int(weight.shape[0]), int(weight.shape[1])
    return int(weight.out_features), int(weight.in_features)


class PreparedMiniCPM5Moe(torch.nn.Module):
    """Execute ``MiniCPM5MoeMoE`` with FP32 sigmoid + correction-bias routing and BF16 or NVFP4 routed experts."""

    def __init__(
        self,
        source: torch.Tensor,
        weights: MiniCPM5MoeWeights,
        config: ModelConfig,
        scratch: MiniCPM5MoeScratch,
        *,
        session,
        name: str,
        workspace,
        num_valid_tokens: torch.Tensor | None = None,
        dense_activation_mode: str = "auto",
    ) -> None:
        super().__init__()
        hidden = config.hidden
        num_experts = config.num_experts
        moe_inter = config.moe_intermediate
        shared_inter = config.shared_intermediate

        if source.ndim != 2 or source.dtype != torch.bfloat16 or source.shape[1] != hidden:
            raise ValueError(f"MiniCPM5-MoE input must be BF16 [tokens, {hidden}]")
        tokens = int(source.shape[0])
        if scratch.output.shape != (tokens, hidden):
            raise ValueError("MiniCPM5-MoE scratch capacity must match source rows")
        if tuple(weights.router.shape) != (num_experts, hidden):
            raise ValueError(f"MiniCPM5-MoE router weight must have shape ({num_experts}, {hidden})")
        if tuple(weights.correction.shape) != (num_experts,) or weights.correction.dtype != torch.float32:
            raise ValueError(f"MiniCPM5-MoE correction bias must be FP32 ({num_experts},)")
        if _linear_geometry(weights.shared.gate_up) != (2 * shared_inter, hidden):
            raise ValueError("MiniCPM5-MoE shared gate_up geometry disagrees with config")
        if _linear_geometry(weights.shared.down) != (hidden, shared_inter):
            raise ValueError("MiniCPM5-MoE shared down geometry disagrees with config")

        self._is_bf16_experts = isinstance(weights.experts, BF16ExpertWeights)
        self._default_valid_tokens: torch.Tensor | None = None
        if self._is_bf16_experts:
            if tuple(weights.experts.gate_up.shape) != (num_experts, 2 * moe_inter, hidden):
                raise ValueError("MiniCPM5-MoE routed gate_up geometry disagrees with config")
            if tuple(weights.experts.down.shape) != (num_experts, hidden, moe_inter):
                raise ValueError("MiniCPM5-MoE routed down geometry disagrees with config")
            record_numeric_tensor(weights.experts.gate_up)
            record_numeric_tensor(weights.experts.down)
            if num_valid_tokens is None:
                self._default_valid_tokens = persistent_copy(
                    torch.tensor([tokens], dtype=torch.int32, device=source.device)
                )
                bound_valid = self._default_valid_tokens
            else:
                bound_valid = num_valid_tokens
        else:
            padded_inter = (moe_inter + 127) // 128 * 128
            if (
                getattr(weights.experts, "num_experts", None) != num_experts
                or getattr(weights.experts, "hidden_size", None) != hidden
                or getattr(weights.experts, "intermediate_size", None) != padded_inter
            ):
                raise ValueError("MiniCPM5-MoE NVFP4 routed expert geometry disagrees with config")
            bound_valid = None

        router_fp32 = (
            weights.router
            if weights.router.dtype == torch.float32
            else persistent_copy(weights.router.float())
        )
        record_numeric_tensor(router_fp32)
        record_numeric_tensor(weights.correction)
        self.router_weight = router_fp32
        self.router_weight_t = router_fp32.t()
        self.source: torch.Tensor | None = source
        self.scratch: MiniCPM5MoeScratch | None = scratch

        self.routing = PreparedRouter(
            scratch.router_logits,
            scratch.router,
            session=session,
            name=f"{name}.route_topk",
            score_func="sigmoid",
            renormalize=config.norm_topk_prob,
            routed_scaling_factor=config.routed_scaling_factor,
            correction_bias=weights.correction,
            num_valid_tokens=num_valid_tokens,
        )
        if self._is_bf16_experts:
            self.experts = PreparedBF16Experts(
                source,
                weights.experts.gate_up,
                weights.experts.down,
                scratch.router.ids,
                scratch.router.weights,
                scratch.routes,
                bound_valid,
                scratch=scratch.bf16,
            )
        else:
            self.experts = PreparedRoutedExperts(
                source,
                weights.experts,
                scratch.router.ids,
                scratch.router.weights,
                scratch.routed,
                session=session,
                name=f"{name}.experts",
                workspace=workspace,
                router_plan=self.routing.plan,
            )
        self.shared = PreparedMLP(
            source,
            weights.shared,
            scratch.shared.gate_up,
            scratch.shared.intermediate,
            scratch.shared.output,
            session=session,
            name=f"{name}.shared",
            workspace=workspace,
            activation_mode=dense_activation_mode,
        )

    def functional(self, *, session) -> PreparedMiniCPM5Moe:
        self.routing.functional(session=session)
        self.experts.functional(session=session)
        self.shared.functional(session=session)
        self.source = None
        self.scratch = None
        return self

    def forward(
        self,
        source: torch.Tensor,
        *,
        num_valid_tokens: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self.scratch is not None:
            if source is not self.source:
                self.source.copy_(source)
            torch.matmul(self.source.float(), self.router_weight_t, out=self.scratch.router_logits)
            self.routing(self.scratch.router_logits)
            if self._is_bf16_experts:
                raw_routes = self.experts()
                routed = (raw_routes.float() * self.scratch.router.weights.unsqueeze(-1)).sum(dim=1).to(torch.bfloat16)
            else:
                routed = self.experts()
            shared = self.shared(self.source)
            torch.add(routed, shared, out=self.scratch.output)
            return self.scratch.output

        logits = F.linear(source.float(), self.router_weight)
        routes = (
            self.routing(logits)
            if num_valid_tokens is None
            else self.routing(logits, num_valid_tokens=num_valid_tokens)
        )
        if self._is_bf16_experts:
            valid = self._default_valid_tokens if num_valid_tokens is None else num_valid_tokens
            raw_routes = self.experts.run(source, routes.ids, routes.weights, valid)
            routed = (raw_routes.float() * routes.weights.unsqueeze(-1)).sum(dim=1).to(torch.bfloat16)
        else:
            routed = self.experts(source, routes.ids, routes.weights, num_valid_tokens=num_valid_tokens)
        shared = self.shared(source)
        return routed + shared
