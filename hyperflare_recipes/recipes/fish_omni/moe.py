# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""256-expert top-8 NVFP4 MoE + gated NVFP4 shared expert for FishOmni."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from hyperflare_recipes.components.collectives import PreparedAllReduce
from hyperflare_recipes.components.linear import prepare_projection
from hyperflare_recipes.components.moe import PreparedRoutedExperts, PreparedRouter, RouterScratch
from ignition.preparation.examples import declaration_tensor

from .config import FishOmniConfig
from .weights import MoELayerWeights


class PreparedFishMoE:
    """Routed top-8 NVFP4 MoE + sigmoid-gated NVFP4 shared expert with TP2 AllReduce."""

    def __init__(self, weights: MoELayerWeights, source: torch.Tensor, config: FishOmniConfig, *,
                 mode: str, session, name: str, workspace, num_valid_tokens=None,
                 shard=None, runtime=None, coordinator=None, examples=None):
        self.weights = weights
        self.config = config
        tokens, device = source.shape[0], source.device
        local_shared = config.local_shared_intermediate(shard)

        self.router_logits = declaration_tensor(examples, f"{name}.router_logits", (tokens, config.num_experts), torch.float32, device)
        self.router_scratch = RouterScratch.allocate(tokens, device, experts=config.num_experts, top_k=config.top_k)
        self.routed_out = declaration_tensor(examples, f"{name}.routed_out", (tokens, config.hidden), torch.bfloat16, device)

        self.routing = PreparedRouter(
            self.router_logits, self.router_scratch.rows(tokens),
            session=session, name=f"{name}.route_topk", num_valid_tokens=num_valid_tokens,
        )
        self.experts = PreparedRoutedExperts(
            source, weights.experts, self.router_scratch.ids, self.router_scratch.weights,
            self.routed_out, session=session, name=f"{name}.experts", workspace=workspace,
            router_plan=self.routing.plan, a4_prefill=(mode == "prefill"),
        )

        s_gate_out = declaration_tensor(examples, f"{name}.s_gate", (tokens, local_shared), torch.bfloat16, device)
        s_up_out = declaration_tensor(examples, f"{name}.s_up", (tokens, local_shared), torch.bfloat16, device)
        s_down_out = declaration_tensor(examples, f"{name}.s_down", (tokens, config.hidden), torch.bfloat16, device)
        self.shared_gate = prepare_projection(source, weights.shared_gate, s_gate_out, session=session, name=f"{name}.shared_gate", workspace=workspace)
        self.shared_up = prepare_projection(source, weights.shared_up, s_up_out, session=session, name=f"{name}.shared_up", workspace=workspace)
        self.shared_down = prepare_projection(s_gate_out, weights.shared_down, s_down_out, session=session, name=f"{name}.shared_down", workspace=workspace)

        self.reduce = None if runtime is None else PreparedAllReduce(
            self.routed_out, self.routed_out, runtime=runtime, coordinator=coordinator, session=session, name=f"{name}.reduce"
        )

    def __call__(self, x: torch.Tensor):
        logits = F.linear(x.float(), self.weights.router.float())
        self.router_logits.copy_(logits)
        self.routing(self.router_logits)
        routed = self.experts(x)
        sg = F.silu(self.shared_gate(x)) * self.shared_up(x)
        shared = self.shared_down(sg)
        # Sigmoid gate on shared expert output (Qwen3.5 shared_expert_gate [1, 2048])
        gate_scale = torch.sigmoid(F.linear(x, self.weights.shared_expert_gate))
        combined = routed + shared * gate_scale
        if self.reduce is not None:
            combined = self.reduce(combined)
        return combined
