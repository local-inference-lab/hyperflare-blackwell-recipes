# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Private activation and routing trials for prepared fused expert execution."""

from functools import partial

import torch
from b12x.preparation import PreparedCall

from ignition.preparation.scratch import planned_scratch
from ignition.preparation.tuning import benchmark_resource


def supports_live_tokens_mxfp8() -> bool:
    """True when installed b12x fused_moe exports prepared_moe_mxfp8_live_out."""
    from b12x.moe import fused_moe

    return callable(getattr(fused_moe, "prepared_moe_mxfp8_live_out", None))


def normalize_benchmark_live_tokens(benchmark_live_tokens: int | None, tokens: int) -> int | None:
    """Validate benchmark_live_tokens in [1, tokens], returning None when omitted or equal to tokens."""
    if benchmark_live_tokens is None:
        return None
    if (
        isinstance(benchmark_live_tokens, bool)
        or not isinstance(benchmark_live_tokens, int)
        or benchmark_live_tokens < 1
    ):
        raise ValueError("benchmark_live_tokens must be a positive integer")
    if benchmark_live_tokens > tokens:
        raise ValueError(
            f"benchmark_live_tokens ({benchmark_live_tokens}) must not exceed token capacity ({tokens})"
        )
    return benchmark_live_tokens if benchmark_live_tokens < tokens else None


class ExpertBenchmarkInputs:
    """Deterministic activation and routing cases outside serving storage."""

    def __init__(self, source, *, experts, top_k, allocate_router, router_plan=None, integrated_query=None,
                 output_template=None, a_scales=None, ep_local_world_size: int = 1,
                 ep_expert_layout: str = "interleaved", benchmark_live_tokens: int | None = None):
        from b12x.moe.fused_moe.workloads import make_tuning_routes

        if (
            isinstance(ep_local_world_size, bool)
            or not isinstance(ep_local_world_size, int)
            or ep_local_world_size < 1
        ):
            raise ValueError("ep_local_world_size must be a positive integer")
        if ep_expert_layout not in ("interleaved", "contiguous"):
            raise ValueError(
                f"EP expert layout must be 'interleaved' or 'contiguous', got {ep_expert_layout!r}"
            )
        self.ep_local_world_size = ep_local_world_size
        self.ep_expert_layout = ep_expert_layout
        tokens, hidden = source.shape
        live_n = normalize_benchmark_live_tokens(benchmark_live_tokens, int(tokens))
        self.benchmark_live_tokens = live_n
        self.live_tokens = (
            torch.tensor([live_n], dtype=torch.int32, device=source.device)
            if live_n is not None
            else None
        )
        route_tokens = tokens if live_n is None else live_n
        generator = torch.Generator(device="cpu").manual_seed(7919)
        fixture = torch.randn((tokens, hidden), generator=generator)
        fixture /= fixture.square().mean(-1, keepdim=True).sqrt().clamp_min(1e-6)
        self.fixture = fixture.to(device=source.device, dtype=source.dtype)
        self.source = torch.empty_like(source)
        self.a_scales_fixture = None if a_scales is None else torch.full_like(a_scales, 127)
        self.a_scales = None if a_scales is None else torch.empty_like(a_scales)
        self.output = torch.empty_like(source if output_template is None else output_template)
        if ep_local_world_size > 1:
            # Mirror narrow TP-Attn + EP-local-MoE serving density: sample global
            # routes over experts * W and mask non-local entries to -1 across ranks
            # deterministically so tuning sees realistic ~(W-1)/W sparse local loads.
            total_experts = experts * ep_local_world_size
            global_routes = make_tuning_routes(route_tokens, top_k, total_experts, device=source.device)
            filtered = []
            for sample_idx in range(global_routes.shape[0]):
                rank = sample_idx % ep_local_world_size
                sample_ids = global_routes[sample_idx]
                if ep_expert_layout == "interleaved":
                    owned = (sample_ids >= 0) & ((sample_ids % ep_local_world_size) == rank)
                    mapped = torch.div(sample_ids, ep_local_world_size, rounding_mode="trunc")
                else:
                    lo = rank * experts
                    hi = lo + experts
                    owned = (sample_ids >= lo) & (sample_ids < hi)
                    mapped = sample_ids - lo
                filtered.append(torch.where(owned, mapped, -1).to(sample_ids.dtype))
            active_routes = torch.stack(filtered, dim=0)
        else:
            active_routes = make_tuning_routes(route_tokens, top_k, experts, device=source.device)
        if live_n is not None:
            padded = torch.full(
                (active_routes.shape[0], tokens, top_k),
                -1,
                dtype=active_routes.dtype,
                device=source.device,
            )
            padded[:, :live_n].copy_(active_routes)
            self.routes = padded
        else:
            self.routes = active_routes
        self.router = allocate_router(tokens, source.device, experts=experts, top_k=top_k)
        base_weights = torch.softmax(torch.arange(top_k, dtype=torch.float32) / 8, -1)
        base_weights = base_weights.to(torch.bfloat16).float().to(source.device)
        if router_plan is not None:
            base_weights.mul_(router_plan.query.routed_scaling_factor)
        if live_n is not None:
            self.route_weights = torch.zeros((tokens, top_k), dtype=torch.float32, device=source.device)
            self.route_weights[:live_n].copy_(base_weights.expand(live_n, top_k))
        else:
            self.route_weights = base_weights
        self.route_inputs = {}
        if integrated_query is not None:
            query = integrated_query
            self.route_inputs = {
                "router_logits": torch.empty((tokens, experts), device=source.device,
                    dtype=getattr(torch, query.logits_dtype)),
                "selected_logits": self.router.selected_logits,
            }
            for name, enabled, shape, dtype in (
                ("correction_bias", query.has_correction_bias, (experts,), torch.float32),
                ("image_correction_bias", query.has_image_correction_bias, (experts,), torch.float32),
                ("image_mask", query.has_image_mask, (tokens,), torch.bool),
                ("num_valid_tokens", query.has_valid_tokens, (1,), torch.int32),
            ):
                if enabled:
                    value = route_tokens if name == "num_valid_tokens" else 0
                    self.route_inputs[name] = torch.full(shape, value, device=source.device, dtype=dtype)
        self.route_scores, self.long_routes = None, ()
        if self.route_inputs:
            # Router-logit scores and int64 routes are constant per workload.
            top_k = self.router.ids.shape[1]
            self.route_scores = (torch.arange(top_k, device=source.device,
                dtype=self.route_inputs["router_logits"].dtype).neg().add_(top_k + 1)
                .expand_as(self.router.ids).contiguous())
            self.long_routes = tuple(route.clamp_min(0).long() for route in self.routes)

    @property
    def producers(self):
        # Bound methods belong to the trial calls. Storing them on this owner
        # would keep its GPU tensors alive in a reference cycle after retirement.
        return tuple(partial(self._synthetic_routes, index) for index in range(len(self.routes)))

    @property
    def nbytes(self):
        tensors = (self.fixture, self.source, self.a_scales_fixture, self.a_scales, self.output, self.routes,
            *(getattr(self.router, field) for field in self.router.__dataclass_fields__),
            self.route_weights, self.live_tokens, *self.route_inputs.values(), self.route_scores, *self.long_routes)
        storage = {value.untyped_storage().data_ptr(): value.untyped_storage().nbytes()
                   for value in tensors if value is not None}
        return sum(storage.values())

    def _synthetic_routes(self, index):
        self.source.copy_(self.fixture)
        if self.a_scales is not None:
            self.a_scales.copy_(self.a_scales_fixture)
        self.router.ids.copy_(self.routes[index])
        self.router.weights.copy_(self.route_weights.expand_as(self.router.weights))
        if self.ep_local_world_size > 1:
            self.router.weights.masked_fill_(self.router.ids < 0, 0.0)
        if self.route_inputs:
            logits = self.route_inputs["router_logits"]
            logits.fill_(-8)
            logits.scatter_(1, self.long_routes[index], self.route_scores)


def benchmark_call(state, *, source, experts, top_k, session, name, workspace,
                   allocate_router, router_plan, precision=None, integrated_query=None, output_template=None,
                   a_scales=None, ep_local_world_size: int = 1, ep_expert_layout: str = "interleaved",
                   benchmark_live_tokens: int | None = None):
    operands = benchmark_resource(session, ("moe_inputs", name),
        lambda: ExpertBenchmarkInputs(source, experts=experts.num_experts,
            top_k=top_k, allocate_router=allocate_router, router_plan=router_plan,
            integrated_query=integrated_query, output_template=output_template, a_scales=a_scales,
            ep_local_world_size=ep_local_world_size, ep_expert_layout=ep_expert_layout,
            benchmark_live_tokens=benchmark_live_tokens))
    scratch = planned_scratch(state.scratch.scratch_specs(), workspace)
    scale_kwargs = {"a_scales": operands.a_scales} if operands.a_scales is not None else {}
    live_kwargs = (
        {"live_tokens": operands.live_tokens}
        if (
            operands.live_tokens is not None
            and operands.a_scales is not None
            and supports_live_tokens_mxfp8()
        )
        else {}
    )
    binding = state.bind(a=operands.source, topk_ids=operands.router.ids,
        topk_weights=operands.router.weights, output=operands.output,
        scratch=scratch, input_scales_static=True, **(precision or {}), **operands.route_inputs, **scale_kwargs,
        **live_kwargs)
    producers = operands.producers
    call = PreparedCall(run=lambda: state.run(binding), output=operands.output,
        produce=producers[0], benchmark_producers=producers,
        owners=(operands, scratch, binding, experts))
    if experts.has_csf_blocks:
        from b12x.preparation import capture_benchmark_call

        call = capture_benchmark_call(call)
    return call


def scale_expansion_call(state, *, ids, experts):
    active = torch.empty(experts.num_experts, dtype=torch.int32, device=ids.device)
    binding = state.bind(ids=ids, out13=experts.w1_blockscale,
        out2=experts.w2_blockscale, scratch=active)
    return PreparedCall(run=binding.run, owners=(binding, active, experts))


def scale_expansion_benchmark_call(state, *, source, experts, top_k, session, name,
                                 allocate_router, router_plan, integrated_query=None, output_template=None,
                                 a_scales=None, ep_local_world_size: int = 1,
                                 ep_expert_layout: str = "interleaved",
                                 benchmark_live_tokens: int | None = None):
    from dataclasses import replace
    from b12x.preparation import capture_benchmark_call

    operands = benchmark_resource(session, ("moe_inputs", name),
        lambda: ExpertBenchmarkInputs(source, experts=experts.num_experts,
            top_k=top_k, allocate_router=allocate_router, router_plan=router_plan,
            integrated_query=integrated_query, output_template=output_template, a_scales=a_scales,
            ep_local_world_size=ep_local_world_size, ep_expert_layout=ep_expert_layout,
            benchmark_live_tokens=benchmark_live_tokens))
    call = scale_expansion_call(state, ids=operands.router.ids, experts=experts)
    producers = operands.producers
    return capture_benchmark_call(replace(call,
        produce=producers[0], benchmark_producers=producers,
        owners=(*call.owners, operands)))
