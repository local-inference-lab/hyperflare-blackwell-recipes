# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Ergo feed-forward layers: dense ReLU² MLP and Pure-TP or replicated-input EP routed + shared ReLU² MoE."""

from __future__ import annotations

import math

import torch

from hyperflare_recipes.components.collectives import (
    ConcurrentAllReduce,
    PreparedChunkedAllReduce,
    _roce,
    order_barrier,
)
from hyperflare_recipes.components.expert_overlap import ConcurrentSharedExpert
from hyperflare_recipes.components.linear import UnquantizedProjection
from hyperflare_recipes.components.mlp import PreparedUngatedMLP
from hyperflare_recipes.components.moe import PreparedRoutedExperts, PreparedRouter, RouterScratch
from hyperflare_recipes.components.route_finalizer import PreparedPerExpertRouteFinalizer
from ignition.preparation.examples import declaration_tensor
from ignition.preparation.persistent import persistent_copy
from ignition.preparation.scratch import ScratchArena
from ignition.preparation.tensor_metadata import record_numeric_tensor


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


# Bound per-call MoE token rows during large Pure-TP prefill so b12x's FP32 raw-route workspace
# and [T, top_k, hidden] route buffers stay small instead of scaling with full prefill_chunk_size.
MOE_MAX_CHUNK_TOKENS = 512


def _localize_route_ids(ids: torch.Tensor, offset: torch.Tensor, local_experts: int) -> torch.Tensor:
    """Map global expert IDs to this rank's [0, local_experts) range, masking non-local slots to -1."""
    shifted = ids - offset
    return shifted.masked_fill((shifted < 0) | (shifted >= local_experts), -1)


class PreparedMoE(torch.nn.Module):
    """Ergo MoE: sigmoid router, raw-route experts, per-expert RMSNorm (Pure-TP or replicated-input EP), and shared expert."""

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
        expert_parallel: bool = False,
        expert_offset: torch.Tensor | None = None,
        overlap_attn_prefill: bool = False,
    ):
        super().__init__()
        tokens, device = source.shape[0], source.device
        hidden = config.hidden
        top_k = config.top_k
        num_experts = config.num_experts
        self.expert_parallel = bool(expert_parallel and shard.world_size > 1)
        if self.expert_parallel:
            e0, e1 = shard.partition(num_experts)
            local_experts = e1 - e0
            if expert_offset is None:
                expert_offset = persistent_copy(torch.tensor([e0], dtype=torch.int32, device=device))
                record_numeric_tensor(expert_offset)
            self.expert_offset = expert_offset
        else:
            local_experts = num_experts
            self.expert_offset = None
        self.local_experts = local_experts
        shared_first, shared_last = shard.partition(config.shared_intermediate_size, alignment=64)
        local_shared = shared_last - shared_first

        def example(role, shape, dtype=torch.bfloat16):
            return declaration_tensor(examples, "ergo.moe." + role, shape, dtype, device)

        if self.expert_parallel:
            combined_width = 2 * hidden
            combined_partial_ex = example("ep_combined_partial", (tokens, combined_width))
            combined_reduced_ex = example("ep_combined_reduced", (tokens, combined_width))
            route_reduce_op = PreparedChunkedAllReduce(
                combined_partial_ex,
                combined_reduced_ex,
                runtime=route_runtime,
                coordinator=coordinator,
                session=session,
                name=name + ".ep_combined_reduce",
            )
            bounds = tuple(route_reduce_op.bounds)
            step = bounds[0][1] - bounds[0][0] if bounds else 0
            self.pipelined = bool(
                overlap
                and isinstance(workspace, ScratchArena)
                and workspace.overlap
                and route_runtime is not None
                and not _roce(route_runtime)
                and len(route_reduce_op.parts) > 1
                and not route_reduce_op.parts[0].single
                and step > 0
                and all(end - begin == step for begin, end in bounds)
            )
            self.pipeline_bounds = bounds
            self.chunk = (
                step
                if self.pipelined
                else (tokens if tokens <= MOE_MAX_CHUNK_TOKENS else math.gcd(tokens, MOE_MAX_CHUNK_TOKENS))
            )
            self.can_overlap_attn = bool(
                overlap_attn_prefill
                and self.pipelined
                and tokens % 2 == 0
                and len(bounds) >= 2
                and len(bounds) % 2 == 0
                and bounds[len(bounds) // 2][0] == tokens // 2
            )
            router_tokens = tokens // 2 if self.can_overlap_attn else tokens
            router_source_ex = (
                example("router_source_half", (router_tokens, hidden)) if self.can_overlap_attn else source
            )
            router_logits_ex = example("router_logits", (router_tokens, num_experts), torch.float32)
            routes_scratch = RouterScratch.allocate(router_tokens, device, experts=num_experts, top_k=top_k)
            self.router_proj = UnquantizedProjection(
                router_source_ex,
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

            if self.pipelined:
                chunk_source_ex = example("chunk_source", (step, hidden))
                chunk_raw_routes_ex = example("chunk_raw_routes", (step, top_k, hidden))
                chunk_routed_out_ex = example("chunk_routed_out", (step, hidden))
                shared_up_ex = example("chunk_shared_up", (step, local_shared))
                shared_act_ex = example("chunk_shared_act", (step, local_shared))
                shared_partial_ex = example("chunk_shared_partial", (step, hidden))
                shared_mlp = PreparedUngatedMLP(
                    chunk_source_ex,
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
                self.experts = PreparedRoutedExperts(
                    chunk_source_ex,
                    weights.experts,
                    routes_scratch.ids[:step],
                    routes_scratch.weights[:step],
                    chunk_raw_routes_ex,
                    session=session,
                    name=name + ".experts",
                    workspace=workspace,
                    reserve_sms=4,
                    tuning_route_experts=num_experts,
                ).functional(session=session)
                parallel_plans = (
                    self.router_proj.plan,
                    self.router.plan,
                    self.experts.plan,
                    shared_mlp.up_projection.plan,
                    shared_mlp.down_projection.plan,
                    shared_mlp.activation_plan,
                )
                self.attn_overlap_plans = parallel_plans
                self.concurrent_route_reduce = tuple(
                    ConcurrentAllReduce(
                        part,
                        workspace=workspace,
                        session=session,
                        parallel_plans=parallel_plans,
                    )
                    for part in route_reduce_op.parts
                )
                self.route_reduce = route_reduce_op.functional(session=session)
                for cr in self.concurrent_route_reduce:
                    cr.functional(session=session)
                self.finalize = PreparedPerExpertRouteFinalizer(
                    chunk_raw_routes_ex,
                    weights.expert_output_norm,
                    routes_scratch.weights[:step],
                    routes_scratch.ids[:step],
                    metadata.live_counts[:1],
                    chunk_routed_out_ex,
                    eps=config.eps,
                    num_experts=local_experts,
                ).functional()
                self.shared_overlap = None
                self.shared_mlp = shared_mlp.functional(session=session)
            else:
                ep_chunk = self.chunk
                chunk_source_ex = source if ep_chunk == tokens else example("ep_chunk_source", (ep_chunk, hidden))
                raw_routes_ex = example("raw_routes", (ep_chunk, top_k, hidden))
                routed_out_ex = example("routed_out", (ep_chunk, hidden))
                shared_up_ex = example("shared_up", (tokens, local_shared))
                shared_act_ex = example("shared_act", (tokens, local_shared))
                shared_partial_ex = example("shared_partial", (tokens, hidden))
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
                self.experts = PreparedRoutedExperts(
                    chunk_source_ex,
                    weights.experts,
                    routes_scratch.ids[:ep_chunk],
                    routes_scratch.weights[:ep_chunk],
                    raw_routes_ex,
                    session=session,
                    name=name + ".experts",
                    workspace=workspace,
                    router_plan=self.router.plan if ep_chunk == tokens else None,
                    tuning_route_experts=num_experts,
                ).functional(session=session)
                self.attn_overlap_plans = ()
                self.concurrent_route_reduce = None
                self.route_reduce = route_reduce_op.functional(session=session)
                self.finalize = PreparedPerExpertRouteFinalizer(
                    raw_routes_ex,
                    weights.expert_output_norm,
                    routes_scratch.weights[:ep_chunk],
                    routes_scratch.ids[:ep_chunk],
                    metadata.live_counts[:1],
                    routed_out_ex,
                    eps=config.eps,
                    num_experts=local_experts,
                ).functional()
                if overlap and ep_chunk == tokens and tokens <= 256:
                    self.shared_overlap = ConcurrentSharedExpert(
                        shared_mlp,
                        parallel_plans=(self.router_proj.plan, self.experts.plan),
                        session=session,
                        workspace=workspace,
                    ).functional(session=session)
                    self.shared_mlp = None
                else:
                    self.shared_overlap = None
                    self.shared_mlp = shared_mlp.functional(session=session)
            self.shared_reduce = None
        else:
            self.pipelined = False
            self.can_overlap_attn = False
            self.attn_overlap_plans = ()
            self.pipeline_bounds = ()
            self.concurrent_route_reduce = None
            chunk = tokens if tokens <= MOE_MAX_CHUNK_TOKENS else math.gcd(tokens, MOE_MAX_CHUNK_TOKENS)
            chunk_source = source if chunk == tokens else source[:chunk]
            self.chunk = chunk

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
            if overlap and tokens <= 256:
                self.shared_overlap = ConcurrentSharedExpert(
                    shared_mlp,
                    parallel_plans=(self.router_proj.plan, self.experts.plan),
                    session=session,
                    workspace=workspace,
                ).functional(session=session)
                self.shared_mlp = None
            else:
                self.shared_overlap = None
                self.shared_mlp = shared_mlp.functional(session=session)

            self.shared_reduce = PreparedChunkedAllReduce(
                shared_partial_ex,
                shared_reduced_ex,
                runtime=runtime,
                coordinator=coordinator,
                session=session,
                name=name + ".shared_reduce",
            ).functional(session=session)

        self.tokens = tokens
        self.top_k = top_k
        self.hidden = hidden

    def _forward_routed_chunk(self, hidden: torch.Tensor, live_count: torch.Tensor) -> torch.Tensor:
        router_logits = self.router_proj(hidden)
        routes = self.router(router_logits, num_valid_tokens=live_count)
        partial_routes = self.experts(hidden, routes.ids, routes.weights)
        reduced_routes = self.route_reduce(partial_routes.view(self.chunk, self.top_k * self.hidden)).view(
            self.chunk, self.top_k, self.hidden
        )
        return self.finalize.run(reduced_routes, routes.weights, routes.ids, live_count)

    def forward_pipelined_with_attn(
        self,
        ffn_in_0: torch.Tensor,
        pending_attn_1,
        concurrent_attn_reduce_1,
        post_attention_half,
        residual_1: torch.Tensor,
        metadata,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Overlap MoE chunk 0 compute with pending attention reduce[1], then pipeline remaining chunks."""
        live = metadata.live_counts[:1]
        bounds = self.pipeline_bounds
        step = bounds[0][1] - bounds[0][0]
        half = self.tokens // 2
        half_chunks = len(bounds) // 2
        combined_width = 2 * self.hidden

        live_0 = live.clamp(max=half).to(live.dtype)
        routes_0 = self.router(self.router_proj(ffn_in_0), num_valid_tokens=live_0)
        local_ids_0 = _localize_route_ids(routes_0.ids, self.expert_offset, self.local_experts)

        def _chunk_partial(src_half, ids_half, w_half, rel_lo: int, abs_lo: int) -> torch.Tensor:
            rel_hi = rel_lo + step
            chunk_hidden = src_half[rel_lo:rel_hi]
            chunk_ids = ids_half[rel_lo:rel_hi]
            chunk_weights = w_half[rel_lo:rel_hi]
            raw_local = self.experts(chunk_hidden, chunk_ids, chunk_weights)
            valid_chunk = (live - abs_lo).clamp(min=0).to(live.dtype)
            routed_part = self.finalize.run(raw_local, chunk_weights, chunk_ids, valid_chunk)
            shared_part = self.shared_mlp(chunk_hidden)
            return torch.cat((routed_part, shared_part), dim=0).view(step, combined_width)

        # Chunk 0 runs completely in parallel with attention.reduce[1] on the DMA stream.
        order_barrier(local_ids_0, [pending_attn_1.output])
        partial_0 = _chunk_partial(ffn_in_0, local_ids_0, routes_0.weights, 0, 0)
        attn_out_1 = concurrent_attn_reduce_1.finish(pending_attn_1, partial_0)
        pending = self.concurrent_route_reduce[0].start(partial_0, dependencies=(attn_out_1,))

        # Prepare second half (post_attention + router) while chunk 0's MoE DMA runs on the aux stream.
        order_barrier(attn_out_1, [pending.output])
        res_1, ffn_in_1 = post_attention_half(attn_out_1, residual_1)
        live_1 = (live - half).clamp(min=0).to(live.dtype)
        routes_1 = self.router(self.router_proj(ffn_in_1), num_valid_tokens=live_1)
        local_ids_1 = _localize_route_ids(routes_1.ids, self.expert_offset, self.local_experts)

        routed_chunks = []
        shared_chunks = []
        for idx in range(1, len(bounds)):
            abs_lo = bounds[idx][0]
            if idx < half_chunks:
                partial_next = _chunk_partial(ffn_in_0, local_ids_0, routes_0.weights, abs_lo, abs_lo)
            else:
                partial_next = _chunk_partial(ffn_in_1, local_ids_1, routes_1.weights, abs_lo - half, abs_lo)
            reduced_prev = self.concurrent_route_reduce[idx - 1].finish(pending, partial_next).view(
                2 * step, self.hidden
            )
            pending = self.concurrent_route_reduce[idx].start(partial_next, dependencies=(reduced_prev,))
            routed_chunks.append(reduced_prev[:step])
            shared_chunks.append(reduced_prev[step:])
        reduced_last = self.concurrent_route_reduce[-1].finish(pending, routed_chunks[-1]).view(
            2 * step, self.hidden
        )
        routed_chunks.append(reduced_last[:step])
        shared_chunks.append(reduced_last[step:])
        return torch.cat(routed_chunks, dim=0), torch.cat(shared_chunks, dim=0), res_1

    def forward(self, hidden: torch.Tensor, metadata) -> tuple[torch.Tensor, torch.Tensor]:
        live = metadata.live_counts[:1]
        if self.expert_parallel:
            if self.pipelined:
                router_logits = self.router_proj(hidden)
                routes = self.router(router_logits, num_valid_tokens=live)
                local_ids = _localize_route_ids(routes.ids, self.expert_offset, self.local_experts)
                bounds = self.pipeline_bounds
                step = bounds[0][1] - bounds[0][0]
                combined_width = 2 * self.hidden

                def _chunk_partial(lo: int, hi: int) -> torch.Tensor:
                    chunk_hidden = hidden[lo:hi]
                    chunk_ids = local_ids[lo:hi]
                    chunk_weights = routes.weights[lo:hi]
                    raw_local = self.experts(chunk_hidden, chunk_ids, chunk_weights)
                    valid_chunk = (live - lo).clamp(min=0).to(live.dtype)
                    routed_part = self.finalize.run(raw_local, chunk_weights, chunk_ids, valid_chunk)
                    shared_part = self.shared_mlp(chunk_hidden)
                    return torch.cat((routed_part, shared_part), dim=0).view(step, combined_width)

                lo0, hi0 = bounds[0]
                pending = self.concurrent_route_reduce[0].start(_chunk_partial(lo0, hi0))
                routed_chunks = []
                shared_chunks = []
                for idx in range(1, len(bounds)):
                    lo, hi = bounds[idx]
                    order_barrier(local_ids, [pending.output])
                    partial_next = _chunk_partial(lo, hi)
                    reduced_prev = self.concurrent_route_reduce[idx - 1].finish(pending, partial_next).view(
                        2 * step, self.hidden
                    )
                    pending = self.concurrent_route_reduce[idx].start(partial_next, dependencies=(reduced_prev,))
                    routed_chunks.append(reduced_prev[:step])
                    shared_chunks.append(reduced_prev[step:])
                reduced_last = self.concurrent_route_reduce[-1].finish(pending, routed_chunks[-1]).view(
                    2 * step, self.hidden
                )
                routed_chunks.append(reduced_last[:step])
                shared_chunks.append(reduced_last[step:])
                return torch.cat(routed_chunks, dim=0), torch.cat(shared_chunks, dim=0)

            pending_shared = self.shared_overlap.start(hidden) if self.shared_overlap is not None else None
            router_logits = self.router_proj(hidden)
            routes = self.router(router_logits, num_valid_tokens=live)
            local_ids = _localize_route_ids(routes.ids, self.expert_offset, self.local_experts)
            if self.chunk == self.tokens:
                local_routes = self.experts(hidden, local_ids, routes.weights)
                if pending_shared is not None:
                    shared_partial = self.shared_overlap.finish(pending_shared, local_routes)
                else:
                    shared_partial = self.shared_mlp(hidden)
                routed_partial = self.finalize.run(local_routes, routes.weights, local_ids, live)
            else:
                routed_parts = []
                for start in range(0, self.tokens, self.chunk):
                    end = start + self.chunk
                    chunk_ids = local_ids[start:end]
                    chunk_weights = routes.weights[start:end]
                    local_routes = self.experts(hidden[start:end], chunk_ids, chunk_weights)
                    slice_live = (live - start).clamp(0, self.chunk).to(live.dtype)
                    routed_parts.append(self.finalize.run(local_routes, chunk_weights, chunk_ids, slice_live))
                routed_partial = torch.cat(routed_parts, dim=0)
                shared_partial = self.shared_mlp(hidden)
            combined_partial = torch.cat((routed_partial, shared_partial), dim=0).view(
                self.tokens, 2 * self.hidden
            )
            combined_reduced = self.route_reduce(combined_partial).view(2 * self.tokens, self.hidden)
            return combined_reduced[: self.tokens], combined_reduced[self.tokens :]

        if self.chunk == self.tokens:
            pending_shared = self.shared_overlap.start(hidden) if self.shared_overlap is not None else None
            router_logits = self.router_proj(hidden)
            routes = self.router(router_logits, num_valid_tokens=live)
            partial_routes = self.experts(hidden, routes.ids, routes.weights)
            if pending_shared is not None:
                shared_partial = self.shared_overlap.finish(pending_shared, partial_routes)
            else:
                shared_partial = self.shared_mlp(hidden)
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
