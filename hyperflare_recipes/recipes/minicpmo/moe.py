# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Prepared Qwen3.5-MoE softmax top-k routing, BF16 SwiGLU routed experts, and sigmoid-gated shared expert."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from hyperflare_recipes.components.bf16_experts import BF16ExpertScratch, PreparedBF16Experts
from hyperflare_recipes.components.linear import UnquantizedProjection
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


@weight_container(("router", "shared_gate", "shared", "experts"))
@dataclass(frozen=True)
class MiniCPMMoeWeights:
    """Per-layer router, sigmoid-gated shared SwiGLU expert, and BF16 or NVFP4 routed SwiGLU experts."""

    router: torch.Tensor
    shared_gate: torch.Tensor
    shared: MLPWeights
    experts: BF16ExpertWeights | object


@dataclass(frozen=True)
class MiniCPMMoeScratch:
    """Caller-owned preparation scratch buffers for one MiniCPM-o sparse MoE block."""

    router_logits: torch.Tensor
    router: RouterScratch
    shared: MLPScratch
    shared_gate_logits: torch.Tensor
    routes: torch.Tensor
    routed: torch.Tensor
    bf16: BF16ExpertScratch
    output: torch.Tensor

    @classmethod
    def allocate(cls, tokens: int, config: ModelConfig, device) -> MiniCPMMoeScratch:
        if type(tokens) is not int or tokens <= 0:
            raise ValueError("MiniCPM-o MoE scratch requires positive token capacity")
        hidden = config.hidden
        experts = config.num_experts
        top_k = config.top_k
        moe_inter = config.moe_intermediate
        shared_inter = config.shared_intermediate

        def zeros(shape: tuple[int, ...], dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
            return torch.zeros(shape, dtype=dtype, device=device)

        return cls(
            router_logits=zeros((tokens, experts)),
            router=RouterScratch.allocate(tokens, device, experts=experts, top_k=top_k),
            shared=MLPScratch.allocate(tokens, hidden, shared_inter, device),
            shared_gate_logits=zeros((tokens, 1)),
            routes=zeros((tokens, top_k, hidden)),
            routed=zeros((tokens, hidden)),
            bf16=BF16ExpertScratch.allocate(tokens, top_k, experts, moe_inter, device=device),
            output=zeros((tokens, hidden)),
        )

    def rows(self, tokens: int) -> MiniCPMMoeScratch:
        if type(tokens) is not int or not 0 < tokens <= self.output.shape[0]:
            raise ValueError("MiniCPM-o MoE rows exceed scratch capacity")
        top_k = int(self.router.ids.shape[1])
        return MiniCPMMoeScratch(
            router_logits=self.router_logits[:tokens],
            router=self.router.rows(tokens),
            shared=self.shared.rows(tokens),
            shared_gate_logits=self.shared_gate_logits[:tokens],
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


class PreparedMiniCPMMoe(torch.nn.Module):
    """Execute ``Qwen3_5MoeSparseMoeBlock`` with FP32 softmax routing and BF16 Triton experts."""

    def __init__(
        self,
        source: torch.Tensor,
        weights: MiniCPMMoeWeights,
        config: ModelConfig,
        scratch: MiniCPMMoeScratch,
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
        top_k = config.top_k
        moe_inter = config.moe_intermediate
        shared_inter = config.shared_intermediate

        if source.ndim != 2 or source.dtype != torch.bfloat16 or source.shape[1] != hidden:
            raise ValueError(f"MiniCPM-o MoE input must be BF16 [tokens, {hidden}]")
        tokens = int(source.shape[0])
        if scratch.output.shape != (tokens, hidden):
            raise ValueError("MiniCPM-o MoE scratch capacity must match source rows")
        if tuple(weights.router.shape) != (num_experts, hidden):
            raise ValueError(f"MiniCPM-o router weight must have shape ({num_experts}, {hidden})")
        if tuple(weights.shared_gate.shape) != (1, hidden):
            raise ValueError(f"MiniCPM-o shared_expert_gate weight must have shape (1, {hidden})")
        if _linear_geometry(weights.shared.gate_up) != (2 * shared_inter, hidden):
            raise ValueError("MiniCPM-o shared gate_up geometry disagrees with config")
        if _linear_geometry(weights.shared.down) != (hidden, shared_inter):
            raise ValueError("MiniCPM-o shared down geometry disagrees with config")
        self._is_bf16_experts = isinstance(weights.experts, BF16ExpertWeights)
        if self._is_bf16_experts:
            if tuple(weights.experts.gate_up.shape) != (num_experts, 2 * moe_inter, hidden):
                raise ValueError("MiniCPM-o routed gate_up_proj geometry disagrees with config")
            if tuple(weights.experts.down.shape) != (num_experts, hidden, moe_inter):
                raise ValueError("MiniCPM-o routed down_proj geometry disagrees with config")
            record_numeric_tensor(weights.experts.gate_up)
            record_numeric_tensor(weights.experts.down)
        else:
            padded_inter = (moe_inter + 127) // 128 * 128
            if (
                getattr(weights.experts, "num_experts", None) != num_experts
                or getattr(weights.experts, "hidden_size", None) != hidden
                or getattr(weights.experts, "intermediate_size", None) != padded_inter
            ):
                raise ValueError("MiniCPM-o NVFP4 routed expert geometry disagrees with config")

        self._tokens = tokens
        self._device = source.device
        self._default_valid_tokens: torch.Tensor | None = None
        if self._is_bf16_experts:
            if num_valid_tokens is None:
                self._default_valid_tokens = persistent_copy(
                    torch.tensor([tokens], dtype=torch.int32, device=source.device)
                )
                bound_valid = self._default_valid_tokens
            else:
                bound_valid = num_valid_tokens
        else:
            bound_valid = None

        self.source: torch.Tensor | None = source
        self.scratch: MiniCPMMoeScratch | None = scratch
        self.router_projection = UnquantizedProjection(
            source,
            weights.router,
            scratch.router_logits,
            session=session,
            name=f"{name}.router",
        )
        self.routing = PreparedRouter(
            scratch.router_logits,
            scratch.router,
            session=session,
            name=f"{name}.route_topk",
            score_func="softmax",
            renormalize=True,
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
        self.shared_gate = UnquantizedProjection(
            source,
            weights.shared_gate,
            scratch.shared_gate_logits,
            session=session,
            name=f"{name}.shared_gate",
        )

    def functional(self, *, session) -> PreparedMiniCPMMoe:
        self.router_projection.functional(session=session)
        self.routing.functional(session=session)
        self.experts.functional(session=session)
        self.shared.functional(session=session)
        self.shared_gate.functional(session=session)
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
            logits = self.router_projection(self.source)
            self.routing(logits)
            if self._is_bf16_experts:
                raw_routes = self.experts()
                # Match Qwen3_5MoeSparseMoeBlock.forward, which casts normalized softmax
                # routing weights to hidden_states.dtype (BF16) before expert reduction.
                route_weights = self.scratch.router.weights.to(torch.bfloat16).float()
                routed = (raw_routes.float() * route_weights.unsqueeze(-1)).sum(dim=1).to(torch.bfloat16)
            else:
                routed = self.experts()
            shared = self.shared(self.source) * torch.sigmoid(self.shared_gate(self.source))
            torch.add(routed, shared, out=self.scratch.output)
            return self.scratch.output

        logits = self.router_projection(source)
        routes = (
            self.routing(logits)
            if num_valid_tokens is None
            else self.routing(logits, num_valid_tokens=num_valid_tokens)
        )
        if self._is_bf16_experts:
            valid = self._default_valid_tokens if num_valid_tokens is None else num_valid_tokens
            raw_routes = self.experts.run(source, routes.ids, routes.weights, valid)
            # Match Qwen3_5MoeSparseMoeBlock.forward BF16 routing-weight rounding.
            route_weights = routes.weights.to(torch.bfloat16).float()
            routed = (raw_routes.float() * route_weights.unsqueeze(-1)).sum(dim=1).to(torch.bfloat16)
        else:
            routed = self.experts(source, routes.ids, routes.weights, num_valid_tokens=num_valid_tokens)
        shared = self.shared(source) * torch.sigmoid(self.shared_gate(source))
        return routed + shared
