# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Pure-TP Ergo feed-forward layers: dense ReLU² MLP and routed + shared ReLU² MoE."""

from __future__ import annotations

import math

import torch

from hyperflare_recipes.components.collectives import (
    PreparedChunkedAllReduce,
    PreparedGatherShards,
    PreparedReduceScatter,
)
from hyperflare_recipes.components.expert_overlap import ConcurrentSharedExpert
from hyperflare_recipes.components.linear import UnquantizedProjection
from hyperflare_recipes.components.mlp import PreparedUngatedMLP
from hyperflare_recipes.components.moe import PreparedRoutedExperts, PreparedRouter, RouterScratch
from hyperflare_recipes.components.route_finalizer import PreparedPerExpertRouteFinalizer
from ignition.preparation.examples import declaration_tensor
from ignition.preparation.persistent import persistent_copy
from ignition.preparation.tensor_metadata import record_numeric_tensor


class _RingAllReduce(torch.nn.Module):
    """Rank-invariant ReduceScatter followed by GatherShards for large prefill reductions."""

    def __init__(self, reduce_scatter, gather):
        super().__init__()
        self.reduce_scatter = reduce_scatter
        self.gather = gather

    def forward(self, source: torch.Tensor) -> torch.Tensor:
        return self.gather(self.reduce_scatter(source))


def prepare_ring_or_chunked_all_reduce(
    source: torch.Tensor,
    output: torch.Tensor,
    *,
    shard,
    runtime,
    coordinator,
    session,
    name: str,
    examples,
    role: str,
):
    """Use closed-ring RS+AG for >=512-row prefill reductions when supported, else chunked AllReduce."""
    if shard.world_size > 1 and source.shape[0] >= 512 and source.shape[0] % shard.world_size == 0:
        local_rows = source.shape[0] // shard.world_size
        local_ex = declaration_tensor(
            examples, role + ".rs_local", (local_rows, source.shape[1]), source.dtype, source.device
        )
        if PreparedReduceScatter.fits(runtime, source, local_ex) and PreparedGatherShards.fits(
            runtime, local_ex, output
        ):
            rs = PreparedReduceScatter(
                source, local_ex, runtime=runtime, coordinator=coordinator, session=session, name=name + ".rs"
            ).functional(session=session)
            ag = PreparedGatherShards(
                local_ex, output, runtime=runtime, coordinator=coordinator, session=session, name=name + ".ag"
            ).functional(session=session)
            return _RingAllReduce(rs, ag)
    return PreparedChunkedAllReduce(
        source, output, runtime=runtime, coordinator=coordinator, session=session, name=name
    ).functional(session=session)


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
        self.reduce = prepare_ring_or_chunked_all_reduce(
            partial_ex,
            reduced_ex,
            shard=shard,
            runtime=runtime,
            coordinator=coordinator,
            session=session,
            name=name + ".reduce",
            examples=examples,
            role="ergo.dense.reduce",
        )

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        return self.reduce(self.mlp(hidden))


# Run routed MoE GEMMs over 4096-token chunks so expert weights stream once per 4096-token prefill,
# while keeping RoCE route collectives bounded to 512-token (64 MiB) slices.
MOE_EXPERT_CHUNK_TOKENS = 4096
MOE_REDUCE_CHUNK_TOKENS = 512
MOE_MAX_CHUNK_TOKENS = MOE_REDUCE_CHUNK_TOKENS


def _moe_chunk_sizes(tokens: int) -> tuple[int, int]:
    """Return (expert_chunk, reduce_chunk) token counts dividing ``tokens``."""
    expert_chunk = tokens if tokens <= MOE_EXPERT_CHUNK_TOKENS else math.gcd(tokens, MOE_EXPERT_CHUNK_TOKENS)
    reduce_chunk = expert_chunk if expert_chunk <= MOE_REDUCE_CHUNK_TOKENS else math.gcd(expert_chunk, MOE_REDUCE_CHUNK_TOKENS)
    return expert_chunk, reduce_chunk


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
    ):
        super().__init__()
        tokens, device = source.shape[0], source.device
        expert_chunk, reduce_chunk = _moe_chunk_sizes(tokens)
        chunk_source = source if expert_chunk == tokens else source[:expert_chunk]
        hidden = config.hidden
        top_k = config.top_k
        num_experts = config.num_experts
        shared_first, shared_last = shard.partition(config.shared_intermediate_size, alignment=64)
        local_shared = shared_last - shared_first

        def example(role, shape, dtype=torch.bfloat16):
            return declaration_tensor(examples, "ergo.moe." + role, shape, dtype, device)

        router_logits_ex = example("router_logits", (expert_chunk, num_experts), torch.float32)
        routes_scratch = RouterScratch.allocate(expert_chunk, device, experts=num_experts, top_k=top_k)
        raw_routes_ex = example("raw_routes", (expert_chunk, top_k, hidden))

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
        raw_reduce_2d = raw_routes_ex[:reduce_chunk].view(reduce_chunk, route_width)
        routed_slice_ex = example("routed_out", (reduce_chunk, hidden))
        use_rs = False
        if shard.world_size > 1 and reduce_chunk >= 64 and reduce_chunk % shard.world_size == 0:
            local_reduce_chunk = reduce_chunk // shard.world_size
            reduced_local_ex = example("reduced_routes_local", (local_reduce_chunk, top_k, hidden))
            routed_local_ex = example("routed_out_local", (local_reduce_chunk, hidden))
            use_rs = PreparedReduceScatter.fits(
                route_runtime, raw_reduce_2d, reduced_local_ex.view(local_reduce_chunk, route_width)
            ) and PreparedGatherShards.fits(route_runtime, routed_local_ex, routed_slice_ex)
        self.use_reduce_scatter = use_rs
        if use_rs:
            self.route_reduce_scatter = PreparedReduceScatter(
                raw_reduce_2d,
                reduced_local_ex.view(local_reduce_chunk, route_width),
                runtime=route_runtime,
                coordinator=coordinator,
                session=session,
                name=name + ".route_rs",
            ).functional(session=session)
            self.route_reduce = None
            self.finalize = PreparedPerExpertRouteFinalizer(
                reduced_local_ex,
                weights.expert_output_norm,
                routes_scratch.weights[:local_reduce_chunk],
                routes_scratch.ids[:local_reduce_chunk],
                metadata.live_counts[:1],
                routed_local_ex,
                eps=config.eps,
                num_experts=num_experts,
            ).functional()
            self.route_gather = PreparedGatherShards(
                routed_local_ex,
                routed_slice_ex,
                runtime=route_runtime,
                coordinator=coordinator,
                session=session,
                name=name + ".route_ag",
            ).functional(session=session)
        else:
            local_reduce_chunk = reduce_chunk
            reduced_routes_ex = example("reduced_routes", (reduce_chunk, top_k, hidden))
            self.route_reduce_scatter = None
            self.route_gather = None
            self.route_reduce = PreparedChunkedAllReduce(
                raw_reduce_2d,
                reduced_routes_ex.view(reduce_chunk, route_width),
                runtime=route_runtime,
                coordinator=coordinator,
                session=session,
                name=name + ".route_reduce",
            ).functional(session=session)
            self.finalize = PreparedPerExpertRouteFinalizer(
                reduced_routes_ex,
                weights.expert_output_norm,
                routes_scratch.weights[:reduce_chunk],
                routes_scratch.ids[:reduce_chunk],
                metadata.live_counts[:1],
                routed_slice_ex,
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
        from hyperflare_recipes.components.weights import TrellisLinearWeight

        # Overlap shared and routed experts only at <= 256 rows; larger chunks already fill the GPU
        # and skipping parallel branch registration avoids reserving extra scratch beside MoE.
        # EXL3 trellis shared experts run sequentially to avoid duplicating cooperative SM/scratch usage.
        can_overlap = (
            overlap
            and tokens <= 256
            and not isinstance(weights.shared_up, TrellisLinearWeight)
            and not isinstance(weights.shared_down, TrellisLinearWeight)
        )
        if can_overlap:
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

        self.shared_reduce = prepare_ring_or_chunked_all_reduce(
            shared_partial_ex,
            shared_reduced_ex,
            shard=shard,
            runtime=runtime,
            coordinator=coordinator,
            session=session,
            name=name + ".shared_reduce",
            examples=examples,
            role="ergo.moe.shared_reduce",
        )

        self.tokens = tokens
        self.expert_chunk = expert_chunk
        self.reduce_chunk = reduce_chunk
        self.local_reduce_chunk = local_reduce_chunk
        if use_rs:
            row_start = shard.rank * local_reduce_chunk
            # Store rank-local row offsets as persistent tensors so torch.compile guards do not
            # specialize on Python ``shard.rank`` across TP ranks.
            self.local_row_offset = persistent_copy(
                torch.tensor([row_start], dtype=torch.int32, device=device)
            )
            self.local_row_indices = persistent_copy(
                torch.arange(row_start, row_start + local_reduce_chunk, dtype=torch.int64, device=device)
            )
            record_numeric_tensor(self.local_row_offset)
            record_numeric_tensor(self.local_row_indices)
        else:
            self.local_row_offset = None
            self.local_row_indices = None
        self.chunk = expert_chunk
        self.top_k = top_k
        self.hidden = hidden

    def _reduce_and_finalize(
        self,
        partial_routes: torch.Tensor,
        routes_weights: torch.Tensor,
        routes_ids: torch.Tensor,
        chunk_live: torch.Tensor,
    ) -> torch.Tensor:
        route_width = self.top_k * self.hidden
        if self.reduce_chunk == self.expert_chunk:
            r_partial = partial_routes.view(self.reduce_chunk, route_width)
            if self.use_reduce_scatter:
                reduced_local = self.route_reduce_scatter(r_partial).view(
                    self.local_reduce_chunk, self.top_k, self.hidden
                )
                l_live = (chunk_live - self.local_row_offset).clamp(0, self.local_reduce_chunk).to(chunk_live.dtype)
                routed_local = self.finalize.run(
                    reduced_local,
                    routes_weights.index_select(0, self.local_row_indices),
                    routes_ids.index_select(0, self.local_row_indices),
                    l_live,
                )
                return self.route_gather(routed_local)
            reduced = self.route_reduce(r_partial).view(self.reduce_chunk, self.top_k, self.hidden)
            return self.finalize.run(reduced, routes_weights, routes_ids, chunk_live)
        parts = []
        for r_start in range(0, self.expert_chunk, self.reduce_chunk):
            r_end = r_start + self.reduce_chunk
            r_partial = partial_routes[r_start:r_end].contiguous().view(self.reduce_chunk, route_width)
            if self.use_reduce_scatter:
                reduced_local = self.route_reduce_scatter(r_partial).view(
                    self.local_reduce_chunk, self.top_k, self.hidden
                )
                indices = self.local_row_indices + r_start
                l_live = (chunk_live - (self.local_row_offset + r_start)).clamp(0, self.local_reduce_chunk).to(chunk_live.dtype)
                routed_local = self.finalize.run(
                    reduced_local,
                    routes_weights.index_select(0, indices),
                    routes_ids.index_select(0, indices),
                    l_live,
                )
                parts.append(self.route_gather(routed_local))
            else:
                reduced = self.route_reduce(r_partial).view(self.reduce_chunk, self.top_k, self.hidden)
                r_live = (chunk_live - r_start).clamp(0, self.reduce_chunk).to(chunk_live.dtype)
                parts.append(
                    self.finalize.run(
                        reduced,
                        routes_weights[r_start:r_end].contiguous(),
                        routes_ids[r_start:r_end].contiguous(),
                        r_live,
                    )
                )
        return torch.cat(parts, dim=0)

    def _forward_routed_chunk(self, hidden: torch.Tensor, live_count: torch.Tensor) -> torch.Tensor:
        router_logits = self.router_proj(hidden)
        routes = self.router(router_logits, num_valid_tokens=live_count)
        partial_routes = self.experts(hidden, routes.ids, routes.weights)
        return self._reduce_and_finalize(partial_routes, routes.weights, routes.ids, live_count)

    def forward(self, hidden: torch.Tensor, metadata) -> tuple[torch.Tensor, torch.Tensor]:
        live = metadata.live_counts[:1]
        if self.expert_chunk == self.tokens:
            pending_shared = self.shared_overlap.start(hidden) if self.shared_overlap is not None else None
            router_logits = self.router_proj(hidden)
            routes = self.router(router_logits, num_valid_tokens=live)
            partial_routes = self.experts(hidden, routes.ids, routes.weights)
            if pending_shared is not None:
                shared_partial = self.shared_overlap.finish(pending_shared, partial_routes)
            else:
                shared_partial = self.shared_mlp(hidden)
            routed = self._reduce_and_finalize(partial_routes, routes.weights, routes.ids, live)
            shared = self.shared_reduce(shared_partial)
            return routed, shared
        routed_parts = []
        for start in range(0, self.tokens, self.expert_chunk):
            slice_live = (live - start).clamp(0, self.expert_chunk).to(live.dtype)
            routed_parts.append(self._forward_routed_chunk(hidden[start : start + self.expert_chunk], slice_live))
        routed = torch.cat(routed_parts, dim=0)
        shared = self.shared_reduce(self.shared_mlp(hidden))
        return routed, shared
