# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Pure-TP Ergo feed-forward layers: dense ReLU² MLP and routed + shared ReLU² MoE."""

from __future__ import annotations

import math

import torch

from hyperflare_recipes.components.collectives import PreparedChunkedAllReduce
from hyperflare_recipes.components.expert_overlap import (
    SHARED_EXPERT_SCHEDULE_SERIAL,
    ConcurrentSharedExpert,
    SharedExpertScheduleTrial,
    bind_shared_expert_schedule,
    build_moe_schedule_trial,
    child_plans_digest,
    collect_shared_expert_schedule_plans,
    default_shared_expert_schedule,
    make_shared_expert_schedule_key,
    register_shared_expert_schedule_target,
    schedule_launch_order,
    session_autotune_enabled,
    weight_format_signature,
)
from hyperflare_recipes.components.linear import UnquantizedProjection
from hyperflare_recipes.components.mlp import PreparedUngatedMLP
from hyperflare_recipes.components.moe import PreparedRoutedExperts, PreparedRouter, RouterScratch
from hyperflare_recipes.components.route_finalizer import PreparedPerExpertRouteFinalizer
from ignition.preparation.examples import declaration_tensor


class PreparedDenseMLP(torch.nn.Module):
    """Layer-0 TP-sharded ungated ReLU² dense MLP."""

    def __init__(
        self,
        weights,
        config,
        shard,
        source: torch.Tensor,
        *,
        runtime,
        coordinator,
        session,
        name: str,
        workspace,
        examples,
    ):
        super().__init__()
        tokens, device = source.shape[0], source.device
        first, last = shard.partition(config.first_dense_intermediate_size, alignment=64)
        local_inter = last - first

        def example(role, shape, dtype=torch.bfloat16):
            return declaration_tensor(examples, "ergo.dense." + role, shape, dtype, device)

        projected_ex = example("projected", (tokens, local_inter))
        intermediate_ex = example("intermediate", (tokens, local_inter))
        partial_ex = example("partial", (tokens, config.hidden))
        reduced_ex = example("reduced", (tokens, config.hidden))

        self.mlp = PreparedUngatedMLP(
            source,
            weights.up,
            weights.down,
            projected_ex,
            intermediate_ex,
            partial_ex,
            activation="relu2",
            session=session,
            name=name + ".mlp",
            workspace=workspace,
        ).functional(session=session)
        self.reduce = PreparedChunkedAllReduce(
            partial_ex,
            reduced_ex,
            runtime=runtime,
            coordinator=coordinator,
            session=session,
            name=name + ".reduce",
        ).functional(session=session)

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        return self.reduce(self.mlp(hidden))


# Bound per-call MoE token rows during large prefill so b12x's FP32 raw-route workspace
# and [T, top_k, hidden] route buffers stay small instead of scaling with full prefill_chunk_size.
MOE_MAX_CHUNK_TOKENS = 512


class PreparedMoE(torch.nn.Module):
    """Pure-TP Ergo MoE: sigmoid router, raw-route experts, route AllReduce, per-expert RMSNorm, and shared expert."""

    def __init__(
        self,
        weights,
        config,
        shard,
        source: torch.Tensor,
        metadata,
        *,
        runtime,
        route_runtime,
        coordinator,
        session,
        name: str,
        workspace,
        examples,
        overlap: bool = True,
        prefill: bool = False,
        tune_overlap: bool = True,
    ):
        super().__init__()
        tokens, device = source.shape[0], source.device
        chunk = tokens if tokens <= MOE_MAX_CHUNK_TOKENS else math.gcd(tokens, MOE_MAX_CHUNK_TOKENS)
        chunk_source = source if chunk == tokens else source[:chunk]
        hidden = config.hidden
        top_k = config.top_k
        num_experts = config.num_experts
        shared_first, shared_last = shard.partition(config.shared_intermediate_size, alignment=64)
        local_shared = shared_last - shared_first
        self._tokens = int(tokens)
        self._hidden = int(hidden)
        self._device = device
        self._prefill = bool(prefill)
        self._overlap_owner = None
        self.concurrent_shared = None
        self.shared_expert_schedule = SHARED_EXPERT_SCHEDULE_SERIAL

        def example(role, shape, dtype=torch.bfloat16):
            return declaration_tensor(examples, "ergo.moe." + role, shape, dtype, device)

        router_logits_ex = example("router_logits", (chunk, num_experts), torch.float32)
        routes_scratch = RouterScratch.allocate(chunk, device, experts=num_experts, top_k=top_k)
        raw_routes_ex = example("raw_routes", (chunk, top_k, hidden))
        reduced_routes_ex = example("reduced_routes", (chunk, top_k, hidden))
        routed_out_ex = example("routed_out", (chunk, hidden))

        self.router_proj = UnquantizedProjection(
            chunk_source,
            weights.router,
            router_logits_ex,
            session=session,
            name=name + ".router",
        ).functional(session=session)
        self.router = PreparedRouter(
            router_logits_ex,
            routes_scratch,
            session=session,
            name=name + ".routing",
            score_func="sigmoid",
            renormalize=True,
            routed_scaling_factor=config.routed_scaling_factor,
            correction_bias=weights.router_bias,
            num_valid_tokens=metadata.live_counts[:1],
        ).functional(session=session)
        self.experts = PreparedRoutedExperts(
            chunk_source,
            weights.experts,
            routes_scratch.ids,
            routes_scratch.weights,
            raw_routes_ex,
            session=session,
            name=name + ".experts",
            workspace=workspace,
            router_plan=self.router.plan,
        ).functional(session=session)

        route_width = top_k * hidden
        self.route_reduce = PreparedChunkedAllReduce(
            raw_routes_ex.view(chunk, route_width),
            reduced_routes_ex.view(chunk, route_width),
            runtime=route_runtime,
            coordinator=coordinator,
            session=session,
            name=name + ".route_reduce",
        ).functional(session=session)
        self.finalize = PreparedPerExpertRouteFinalizer(
            reduced_routes_ex,
            weights.expert_output_norm,
            routes_scratch.weights,
            routes_scratch.ids,
            metadata.live_counts[:1],
            routed_out_ex,
            eps=config.eps,
            num_experts=num_experts,
        ).functional()

        shared_up_ex = example("shared_up", (tokens, local_shared))
        shared_act_ex = example("shared_act", (tokens, local_shared))
        shared_partial_ex = example("shared_partial", (tokens, hidden))
        shared_reduced_ex = example("shared_reduced", (tokens, hidden))
        shared_mlp = PreparedUngatedMLP(
            source,
            weights.shared_up,
            weights.shared_down,
            shared_up_ex,
            shared_act_ex,
            shared_partial_ex,
            activation="relu2",
            session=session,
            name=name + ".shared",
            workspace=workspace,
        )
        # Larger batches keep the GPU busy without reserving parallel scratch.
        if overlap and tokens <= 256:
            self._overlap_owner = ConcurrentSharedExpert(
                shared_mlp,
                parallel_plans=(self.router_proj.plan, self.experts.plan),
                session=session,
                workspace=workspace,
            ).functional(session=session)
        self.shared_mlp = shared_mlp.functional(session=session)
        if self._overlap_owner is not None:
            is_offloaded = (
                getattr(weights.experts, "_is_offloaded_layer_scales", False)
                or getattr(self.experts, "_is_offloaded_layer_scales", False)
                or getattr(self.experts, "_is_tiered_routed_experts", False)
            )
            default_schedule = default_shared_expert_schedule(overlap=True, defer_launch=False)
            register_schedule = bool(tune_overlap and session_autotune_enabled(session) and not is_offloaded)
            bind_shared_expert_schedule(self, default_schedule, release_unused_owner=not register_schedule)
            if register_schedule:
                schedule_key = make_shared_expert_schedule_key(
                    hidden=self._hidden,
                    sh_intermediate=int(local_shared),
                    rows=self._tokens,
                    device=self._device,
                    routed_signature={
                        "recipe": "ergo",
                        "cls": "PreparedMoE",
                        "prefill": self._prefill,
                        "num_experts": int(num_experts),
                        "top_k": int(top_k),
                        "routed_intermediate": int(weights.experts.intermediate_size),
                        "world_size": int(shard.world_size),
                        "routed_scaling_factor": float(config.routed_scaling_factor),
                        "eps": float(config.eps),
                        "experts_format": weight_format_signature(weights.experts),
                        "shared_up_format": weight_format_signature(weights.shared_up),
                        "shared_down_format": weight_format_signature(weights.shared_down),
                        "router_dtype": str(weights.router.dtype),
                        "router_bias_dtype": None if weights.router_bias is None else str(weights.router_bias.dtype),
                    },
                )
                register_shared_expert_schedule_target(
                    session,
                    key=schedule_key,
                    default_schedule=default_schedule,
                    make_trial=self._build_schedule_trial,
                    apply_schedule=self.apply_shared_expert_schedule,
                    plan_signature=self._schedule_plan_digest,
                )

        self.shared_reduce = PreparedChunkedAllReduce(
            shared_partial_ex,
            shared_reduced_ex,
            runtime=runtime,
            coordinator=coordinator,
            session=session,
            name=name + ".shared_reduce",
        ).functional(session=session)

        self.tokens = tokens
        self.chunk = chunk
        self.top_k = top_k
        self.hidden = hidden

    @property
    def shared_overlap(self):
        return self.concurrent_shared

    def apply_shared_expert_schedule(self, schedule: str) -> None:
        bind_shared_expert_schedule(self, schedule)

    def _schedule_plans(self):
        return collect_shared_expert_schedule_plans(
            router_projection=self.router_proj,
            router_role="router",
            router=self.router,
            experts=self.experts,
            shared=self.shared_mlp,
        )

    def _schedule_plan_digest(self) -> str:
        return child_plans_digest(self._schedule_plans())

    def _build_schedule_trial(self) -> SharedExpertScheduleTrial:
        return build_moe_schedule_trial(
            self,
            tokens=self._tokens,
            hidden=self._hidden,
            device=self._device,
            plans=self._schedule_plans(),
            has_num_valid_tokens=True,
            live_arg_name="num_valid_tokens",
            signature_kind="prefill" if self._prefill else "decode",
        )

    def _run_local(self, hidden: torch.Tensor, *, overlap, launch_order, live: torch.Tensor):
        pending_shared = None if overlap is None else overlap.start(hidden, launch_order=launch_order)
        router_logits = self.router_proj(hidden)
        routes = self.router(router_logits, num_valid_tokens=live)
        partial_routes = self.experts(hidden, routes.ids, routes.weights)
        if pending_shared is not None:
            shared_partial = overlap.finish(pending_shared, partial_routes, launch_order=launch_order)
        else:
            shared_partial = self.shared_mlp(hidden)
        return routes, partial_routes, shared_partial

    def _run_schedule(self, source: torch.Tensor, *, schedule: str, num_valid_tokens: torch.Tensor):
        """Compare rank-local branches without invoking tensor-parallel collectives."""
        if num_valid_tokens is None:
            raise ValueError("PreparedMoE._run_schedule requires num_valid_tokens")
        if self.chunk != self.tokens:
            raise ValueError("PreparedMoE._run_schedule requires an unchunked MoE site")
        launch_order = schedule_launch_order(schedule)
        overlap = None if launch_order is None else self._overlap_owner
        if launch_order is not None and overlap is None:
            raise ValueError(f"cannot run overlapped shared-expert schedule {schedule!r} without an active overlap owner")
        routes, partial_routes, shared_partial = self._run_local(
            source, overlap=overlap, launch_order=launch_order, live=num_valid_tokens
        )
        routed = self.finalize.run(partial_routes, routes.weights, routes.ids, num_valid_tokens)
        return routed, shared_partial

    def _forward_routed_chunk(self, hidden: torch.Tensor, live_count: torch.Tensor) -> torch.Tensor:
        router_logits = self.router_proj(hidden)
        routes = self.router(router_logits, num_valid_tokens=live_count)
        partial_routes = self.experts(hidden, routes.ids, routes.weights)
        reduced_routes = self.route_reduce(partial_routes.view(self.chunk, self.top_k * self.hidden)).view(
            self.chunk, self.top_k, self.hidden
        )
        return self.finalize.run(reduced_routes, routes.weights, routes.ids, live_count)

    def forward(self, hidden: torch.Tensor, metadata) -> tuple[torch.Tensor, torch.Tensor]:
        live = metadata.live_counts[:1]
        if self.chunk == self.tokens:
            routes, partial_routes, shared_partial = self._run_local(
                hidden, overlap=self.concurrent_shared, launch_order=None, live=live
            )
            reduced_routes = self.route_reduce(partial_routes.view(self.chunk, self.top_k * self.hidden)).view(
                self.chunk, self.top_k, self.hidden
            )
            routed = self.finalize.run(reduced_routes, routes.weights, routes.ids, live)
            shared = self.shared_reduce(shared_partial)
            return routed, shared
        routed_parts = []
        for start in range(0, self.tokens, self.chunk):
            slice_live = (live - start).clamp(0, self.chunk).to(live.dtype)
            routed_parts.append(self._forward_routed_chunk(hidden[start : start + self.chunk], slice_live))
        routed = torch.cat(routed_parts, dim=0)
        shared = self.shared_reduce(self.shared_mlp(hidden))
        return routed, shared
