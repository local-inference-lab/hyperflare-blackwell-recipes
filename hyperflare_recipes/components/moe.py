# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Prepared expert routing and packed expert execution with caller-owned storage."""

from __future__ import annotations

from dataclasses import dataclass, replace
from functools import lru_cache, partial
import inspect

import torch
from b12x.moe import fused_moe
from b12x.moe.fused_moe.workloads import TUNING_WORKLOAD_VERSION
from b12x.preparation import FrozenMapping, PreparationSession, PreparedCall

from hyperflare_recipes.fixtures import fused_moe as moe_fixtures
from ignition.preparation.scratch import ScratchArena, planned_scratch, prime_owners
from ignition.preparation.tensor_metadata import record_numeric_tensor
from ignition.preparation.tuning import declare, register_finalizer


@lru_cache(maxsize=16)
def _cached_has_parameter(target, parameter: str) -> bool:
    try:
        return parameter in inspect.signature(target).parameters
    except (TypeError, ValueError):
        return False


def _callable_has_parameter(target, parameter: str) -> bool:
    """Return whether target's signature declares parameter, caching per hashable callable."""
    try:
        return _cached_has_parameter(target, parameter)
    except TypeError:
        try:
            return parameter in inspect.signature(target).parameters
        except (TypeError, ValueError):
            return False


def supports_route_topk_ep_local() -> bool:
    """True when installed b12x fused_moe.RouteTopKInvocation accepts ep_world_size."""
    return _callable_has_parameter(fused_moe.RouteTopKInvocation, "ep_world_size")


supports_live_tokens_mxfp8 = moe_fixtures.supports_live_tokens_mxfp8


def supports_execution_ep_local() -> bool:
    """True when installed b12x fused_moe.ExecutionCapacity accepts ep_local_world_size."""
    return _callable_has_parameter(fused_moe.ExecutionCapacity, "ep_local_world_size")


def _prepare_scale_expansion(state, *, ids, experts, workspace):
    call = moe_fixtures.scale_expansion_call(state, ids=torch.zeros_like(ids), experts=experts)
    return replace(call, owners=prime_owners(workspace, *call.owners))


@dataclass(frozen=True)
class RouterScratch:
    """Caller-owned selected logits, expert IDs, and FP32 route weights."""

    selected_logits: torch.Tensor
    ids: torch.Tensor
    weights: torch.Tensor

    @classmethod
    def allocate(cls, tokens: int, device, *, experts: int, top_k: int, buffers=None) -> RouterScratch:
        if (any(type(value) is not int or value <= 0 for value in (tokens, experts, top_k))
                or top_k > experts or experts > 1024):
            raise ValueError("router requires positive integer dimensions and top_k <= experts <= 1024")
        def zeros(dtype):
            return (torch.zeros((tokens, top_k), dtype=dtype, device=device) if buffers is None
                    else buffers.zeros((tokens, top_k), dtype))
        return cls(zeros(torch.float32), zeros(torch.int32), zeros(torch.float32).fill_(1 / top_k))

    def rows(self, tokens: int) -> RouterScratch:
        if type(tokens) is not int or not 0 < tokens <= self.ids.shape[0]:
            raise ValueError("router rows exceed scratch capacity")
        return RouterScratch(*(getattr(self, field)[:tokens] for field in self.__dataclass_fields__))


ROUTE_PACK_BYTES = 16


@dataclass(frozen=True)
class RouteRecord:
    """One row-interleaved record of selected expert IDs and FP32 route-weight bits."""

    words: torch.Tensor

    @classmethod
    def _validate_geometry(cls, rows: int, top_k: int) -> None:
        if type(rows) is not int or type(top_k) is not int or rows <= 0 or top_k <= 0 or 8 * top_k % ROUTE_PACK_BYTES:
            raise ValueError("a route record needs positive rows and a row of whole 16-byte packs")

    @classmethod
    def allocate(cls, rows: int, top_k: int, device, *, buffers=None) -> RouteRecord:
        cls._validate_geometry(rows, top_k)
        def zeros():
            return (torch.zeros((rows, 2 * top_k), dtype=torch.int32, device=device) if buffers is None
                    else buffers.zeros((rows, 2 * top_k), torch.int32))
        return cls(zeros())

    @classmethod
    def empty(cls, rows: int, top_k: int, device) -> RouteRecord:
        cls._validate_geometry(rows, top_k)
        return cls(torch.empty((rows, 2 * top_k), dtype=torch.int32, device=device))

    @property
    def top_k(self) -> int:
        return self.words.shape[1] // 2

    @property
    def packed(self) -> torch.Tensor:
        """The records as the contiguous BF16 rows a shard gather moves."""
        return self.words.view(torch.bfloat16)

    def router_scratch(self, selected_logits: torch.Tensor) -> RouterScratch:
        """The router outputs over this record's ID and weight words."""
        return RouterScratch(selected_logits, self.words[:, :self.top_k],
                             self.words[:, self.top_k:].view(torch.float32))

    def rows(self, count: int) -> RouteRecord:
        if type(count) is not int or not 0 < count <= self.words.shape[0]:
            raise ValueError("route record rows exceed capacity")
        return RouteRecord(self.words[:count])

    def read(self, ids: torch.Tensor, weights: torch.Tensor) -> None:
        """Copy the records into the contiguous route buffers a consumer reads."""
        ids.copy_(self.words[:, :self.top_k])
        weights.copy_(self.words[:, self.top_k:].view(torch.float32))

    def write(self, ids: torch.Tensor, weights: torch.Tensor) -> None:
        """Copy the routes a router produced into the records a gather sends."""
        self.words[:, :self.top_k].copy_(ids)
        self.words[:, self.top_k:].view(torch.float32).copy_(weights)


class PreparedRouter:
    """Native top-k routing, FP32 weights, and descending-ID ties.

    Route weights retain the library's FP32 precision without a BF16 roundtrip.
    The fixed route plan has no opaque scratch or mutable binding.
    A prepared image mask can select an image-specific correction bias per row
    within the same routing operation.
    A device-side valid-token count excludes the padded suffix of packed input;
    those rows receive expert ID -1 and zero weights.
    """

    def __init__(self, logits: torch.Tensor, scratch: RouterScratch, *,
                 session: PreparationSession, name: str, score_func="softmax",
                 renormalize=True, routed_scaling_factor=1.0, correction_bias=None,
                 image_correction_bias=None, image_mask=None, num_valid_tokens=None,
                 ep_world_size: int = 1, ep_layout: str = "interleaved",
                 ep_rank: torch.Tensor | None = None):
        if logits.ndim != 2 or logits.dtype not in (torch.bfloat16, torch.float32) or logits.stride(1) != 1:
            raise ValueError("router logits must be BF16 or FP32 [tokens, experts] with contiguous expert columns")
        tokens, experts = logits.shape
        shape = scratch.ids.shape
        if len(shape) != 2 or shape[0] != tokens or not 0 < shape[1] <= experts <= 1024:
            raise ValueError("router output geometry must match tokens and top_k <= experts <= 1024")
        for tensor, dtype in ((scratch.selected_logits, torch.float32),
                              (scratch.ids, torch.int32), (scratch.weights, torch.float32)):
            if tensor.shape != shape or tensor.dtype != dtype or tensor.device != logits.device or tensor.stride(1) != 1:
                raise ValueError("router outputs require matched shapes, native dtypes/device, and contiguous top-k columns")
        if (
            isinstance(ep_world_size, bool)
            or not isinstance(ep_world_size, int)
            or ep_world_size < 1
        ):
            raise ValueError("ep_world_size must be a positive integer")
        if ep_layout not in ("interleaved", "contiguous"):
            raise ValueError(f"EP expert layout must be 'interleaved' or 'contiguous', got {ep_layout!r}")
        self.logits = logits
        self.scratch, self.device = scratch, logits.device
        self.dtype = logits.dtype
        self.ep_local_fused = False
        ep_inv_kwargs = {}
        fused_ep_rank = None
        if ep_world_size > 1:
            if experts % ep_world_size != 0:
                raise ValueError(
                    f"ep_world_size ({ep_world_size}) must divide num_experts ({experts})"
                )
            if (
                ep_rank is None
                or ep_rank.shape != (1,)
                or ep_rank.dtype != torch.int32
                or ep_rank.device != logits.device
            ):
                raise ValueError("fused EP routing requires int32 [1] ep_rank on the logits device")
            if supports_route_topk_ep_local():
                self.ep_local_fused = True
                ep_inv_kwargs = {"ep_world_size": ep_world_size, "ep_layout": ep_layout}
                fused_ep_rank = ep_rank
        self.options = {key: value for key, value in (
            ("correction_bias", correction_bias), ("image_correction_bias", image_correction_bias),
            ("image_mask", image_mask), ("num_valid_tokens", num_valid_tokens),
            ("ep_rank", fused_ep_rank)) if value is not None}
        self.shape, self.stride = logits.shape, logits.stride()
        self.plan = fused_moe.plan_route_topk(fused_moe.RouteTopKInvocation(
            num_tokens=tokens, num_experts=experts, top_k=shape[1], logits_dtype=str(logits.dtype).removeprefix("torch."),
            score_func=score_func, renormalize=renormalize, routed_scaling_factor=routed_scaling_factor,
            has_correction_bias=correction_bias is not None,
            has_image_correction_bias=image_correction_bias is not None,
            has_image_mask=image_mask is not None,
            has_valid_tokens=num_valid_tokens is not None,
            logits_row_stride=logits.stride(0), topk_row_stride=scratch.selected_logits.stride(0),
            ids_row_stride=scratch.ids.stride(0), weights_row_stride=scratch.weights.stride(0),
            **ep_inv_kwargs))
        options = dict(self.options)
        owners = (logits, scratch) + ((fused_ep_rank,) if fused_ep_rank is not None else ())
        declare(session, (self.plan.request(name=name, prepare_call=lambda state: PreparedCall(
            run=lambda: state.run(logits, scratch.selected_logits, scratch.ids, scratch.weights, **options),
            owners=owners)),))

    def functional(self, *, session):
        """Return route destinations allocated within the traced forward."""
        del session
        if self.scratch is not None:
            self.output_layouts = tuple((tuple(t.shape), t.stride(), t.dtype)
                                       for t in (self.scratch.selected_logits, self.scratch.ids, self.scratch.weights))
            self.dynamic_options = tuple(name for name in ("image_mask", "num_valid_tokens") if name in self.options)
            self.options = {name: value for name, value in self.options.items() if name not in self.dynamic_options}
            self.logits = self.scratch = None
        return self

    def empty_routes(self):
        return RouterScratch(*(torch.empty_strided(shape, stride, dtype=dtype, device=self.device)
                               for shape, stride, dtype in self.output_layouts))

    def runtime_options(self, *, image_mask=None, num_valid_tokens=None):
        options = dict(self.options)
        for name, value in (("image_mask", image_mask), ("num_valid_tokens", num_valid_tokens)):
            if name in self.dynamic_options:
                if value is None:
                    raise ValueError(f"functional router requires {name}")
                options[name] = value
            elif value is not None:
                raise ValueError(f"router was prepared without {name}")
        return options

    def __call__(self, logits: torch.Tensor, *, image_mask=None, num_valid_tokens=None):
        if (logits.dtype != self.dtype or logits.shape != self.shape
                or logits.stride() != self.stride or logits.device != self.device):
            raise ValueError("router logits must preserve the prepared dtype, shape, strides, and device")
        scratch = self.scratch
        options = self.options
        if scratch is None:
            scratch = self.empty_routes()
            options = self.runtime_options(image_mask=image_mask, num_valid_tokens=num_valid_tokens)
        fused_moe.route_topk(self.plan, logits, scratch.selected_logits,
                             scratch.ids, scratch.weights, **options)
        if self.scratch is None:
            return scratch


def validate_a4_prefill_terms(a4_prefill_terms: int | None, *, a4_prefill: bool) -> None:
    """Validate optional two-term A4 activation quantization count for routed prefill."""
    if a4_prefill_terms is None:
        return
    if type(a4_prefill_terms) is not int:
        raise TypeError("a4_prefill_terms must be an integer (1 or 2)")
    if a4_prefill_terms not in (1, 2):
        raise ValueError("a4_prefill_terms must be 1 or 2")
    if not a4_prefill:
        raise ValueError("a4_prefill_terms requires a4_prefill=True")


def _strip_unsupported_ep_local_kwargs(kwargs: dict, backend_label: str) -> dict:
    """Reject unsupported EP-local or nominal live-token tuning kwargs on alternate backends."""
    ep_local_world_size = kwargs.get("ep_local_world_size", 1)
    if type(ep_local_world_size) is not int or ep_local_world_size != 1:
        raise ValueError(
            f"{backend_label} does not support ep_local_world_size={ep_local_world_size!r}"
        )
    benchmark_live_tokens = kwargs.get("benchmark_live_tokens")
    if benchmark_live_tokens is not None:
        raise ValueError(
            f"{backend_label} does not support benchmark_live_tokens={benchmark_live_tokens!r}"
        )
    return {
        k: v for k, v in kwargs.items()
        if k not in ("ep_local_world_size", "ep_expert_layout", "benchmark_live_tokens")
    }


class PreparedRoutedExperts:
    """Prepared native expert execution with fixed source and route storage.

    Recipes supply expert geometry and enforce their complete model contract.
    Reduction order follows the execution plan selected by b12x.
    """

    def __new__(cls, source=None, experts=None, *args, **kwargs):
        # Experts loaded for SM103 execute through FlashInfer's native kernels, and
        # offloaded NVFP4 scales execute through the shared tiered staging runtime.
        # Unpickling, as compiler workers do with a forward's metadata, creates the
        # instance without arguments.
        from hyperflare_recipes.components.moe_sm103 import Sm103Experts, Sm103RoutedExperts

        if isinstance(experts, Sm103Experts):
            sm103_kwargs = _strip_unsupported_ep_local_kwargs(kwargs, "Sm103RoutedExperts")
            return Sm103RoutedExperts(source, experts, *args, **sm103_kwargs)
        if getattr(experts, "_is_offloaded_layer_scales", False):
            from hyperflare_recipes.components.tiered_moe_offload import (
                OffloadedLayerScales,
                OffloadedTrellisLayer,
                PreparedTieredRoutedExperts,
            )

            if isinstance(experts, (OffloadedLayerScales, OffloadedTrellisLayer)):
                tiered_kwargs = _strip_unsupported_ep_local_kwargs(kwargs, "PreparedTieredRoutedExperts")
                return PreparedTieredRoutedExperts.from_offloaded_scales(
                    source, experts, *args, **tiered_kwargs,
                )
        return super().__new__(cls)

    def __init__(self, source, experts, ids, weights, output, *, session: PreparationSession, name: str,
                 workspace: ScratchArena | torch.Tensor | None = None, router_plan=None,
                 a4_prefill=False, a4_prefill_terms: int | None = None, routing=None, router=None,
                 route_output=None, activation_mode=None, a_scales=None, reserve_sms: int = 0,
                 ep_local_world_size: int = 1, ep_expert_layout: str = "interleaved",
                 benchmark_live_tokens: int | None = None):
        from b12x.moe.fused_moe import materialize_scale_templates

        if isinstance(reserve_sms, bool) or not isinstance(reserve_sms, int) or reserve_sms < 0:
            raise ValueError("reserve_sms must be a non-negative integer")
        # A16 experts prepared with A4 capability run large prefill calls with quantized activations.
        precision = {} if experts.plan.activation.outer_scale == "token" else {"a4_prefill": a4_prefill}
        validate_a4_prefill_terms(a4_prefill_terms, a4_prefill=bool(precision.get("a4_prefill")))
        if isinstance(workspace, ScratchArena):
            reserve_sms = workspace.resolve_reserve_sms(reserve_sms)

        materialize_scale_templates(experts)
        # b12x owns the final weight/scale planes after repacking. Classify those
        # exact tensors, not opaque execution scratch or the discarded source.
        for field in ("w1_fp4", "w2_fp4", "w1_blockscale", "w2_blockscale",
                      "w1_alphas", "w2_alphas", "a1_gscale", "a2_gscale"):
            record_numeric_tensor(getattr(experts, field))
        representation = experts.representation
        if representation is not None:
            # A plan can keep alternate scale layouts beside its canonical planes.
            for field in ("w13_scale", "w2_scale", "w13_sfb", "w2_sfb",
                          "w13_global_scale", "w2_global_scale", "w13_prefill_global", "w2_prefill_global",
                          "micro_w13_scale", "micro_w2_scale",
                          "micro_w13_global_scale", "micro_w2_global_scale", "gate_suh", "up_suh",
                          "intermediate_rotations", "intermediate_sign_table",
                          "intermediate_sign_patterns", "down_svh", "fc1_trellis_pair_modes",
                          "fc2_trellis_pair_modes"):
                tensor = getattr(representation.value, field, None)
                if tensor is not None:
                    record_numeric_tensor(tensor)
            if getattr(representation.value, "trellis", None) is not None:
                from b12x.quantization import (
                    lut_e4m3_direct_table_resident,
                    lut_e4m3_value_table_resident,
                )

                for lut in (
                    lut_e4m3_direct_table_resident(experts.device),
                    lut_e4m3_value_table_resident(experts.device),
                ):
                    if lut is not None:
                        record_numeric_tensor(lut)
        decoder = experts.nvfp4_csf
        if decoder is not None:
            # Compressed records contain numeric offsets, not device pointers.
            for plane in (decoder.first, decoder.second):
                for tensor in (plane.fixed, plane.exceptions, plane.task_offsets, plane.value_lut):
                    if tensor is not None:
                        record_numeric_tensor(tensor)
            record_numeric_tensor(decoder.active)
            for plane in decoder.indexed_scales or ():
                record_numeric_tensor(plane.storage)
        self.source = source
        self.a_scales = a_scales
        self.prequantized_input = a_scales is not None
        self.experts = experts
        self.preparation_arena = workspace
        self.num_experts = experts.num_experts
        self.top_k = int(ids.shape[1])
        self.precision = precision
        self.output = output
        self.output_source = output
        self.grouped_output = False
        a16_max_tokens = getattr(experts.plan.activation, "a16_max_tokens", 0)
        if activation_mode is None and a16_max_tokens:
            activation_mode = "a16" if source.shape[0] <= a16_max_tokens else experts.plan.activation.mode.value
        apply_weight_on_input = bool(routing is not None and routing.apply_router_weight_on_input)
        if route_output is not None and fused_moe.supports_route_output(
            experts,
            apply_router_weight_on_input=apply_weight_on_input,
            activation_mode=activation_mode,
        ):
            from hyperflare_recipes.components.collectives import WeightedGroupSource

            output = route_output
            self.output = output
            self.output_source = WeightedGroupSource(output, weights, ids, experts.num_experts)
            self.grouped_output = True
        self.scratch = None
        self.router = router
        self.route_inputs = {}
        if router is not None and not self.prequantized_input:
            if getattr(router, "ep_local_fused", False):
                raise ValueError("integrated expert routing does not support fused EP-local routers")
            query = router.plan.query
            routing = replace(routing or fused_moe.RoutingSpec(),
                logits_dtype=router.dtype, score_func=query.score_func,
                renormalize=query.renormalize, routed_scaling_factor=query.routed_scaling_factor,
                has_correction_bias=query.has_correction_bias,
                has_image_correction_bias=query.has_image_correction_bias,
                has_image_mask=query.has_image_mask, has_valid_tokens=query.has_valid_tokens)
            self.route_inputs = dict(router_logits=router.logits,
                selected_logits=router.scratch.selected_logits, **router.options)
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
        resolved_bench_live = moe_fixtures.normalize_benchmark_live_tokens(
            benchmark_live_tokens, int(source.shape[0])
        )
        integrated_query = router.plan.query if self.route_inputs else None
        ep_invocation = {
            **(
                {
                    "tuning_ep_local_world_size": ep_local_world_size,
                    "tuning_ep_local_layout": ep_expert_layout,
                }
                if ep_local_world_size > 1
                else {}
            ),
            **({"tuning_live_tokens": resolved_bench_live} if resolved_bench_live is not None else {}),
        }
        scale_invocation = FrozenMapping({**precision, "tuning_route_pattern": TUNING_WORKLOAD_VERSION,
            "tuning_route_source": "b12x",
            **({"tuning_execution": "cuda_graph"} if experts.has_csf_blocks else {}),
            **ep_invocation})
        self.scale_plan = fused_moe.plan_scale_expansion(
            experts, routes=ids.numel(), ids_dtype=ids.dtype, invocation=scale_invocation,
        ) if experts.has_csf_blocks else None
        live_binding_extras = (
            {"tuning_live_tokens_binding": bool(self.prequantized_input and supports_live_tokens_mxfp8())}
            if resolved_bench_live is not None
            else {}
        )
        invocation = (
            scale_invocation
            if (a4_prefill_terms is None and not live_binding_extras)
            else FrozenMapping({
                **scale_invocation,
                **({"a4_prefill_terms": a4_prefill_terms} if a4_prefill_terms is not None else {}),
                **live_binding_extras,
            })
        )
        ep_capacity_kwargs = (
            {"ep_local_world_size": ep_local_world_size}
            if (ep_local_world_size > 1 and supports_execution_ep_local())
            else {}
        )
        self.plan = fused_moe.plan_execution(
            experts=experts,
            capacity=fused_moe.ExecutionCapacity(
                max_tokens=source.shape[0], top_k=ids.shape[1],
                route_num_experts=experts.num_experts if self.route_inputs else 0,
                output_layout="routes" if output.ndim == 3 else "token",
                input_format="mxfp8" if self.prequantized_input else "bf16",
                reserve_sms=reserve_sms,
                **ep_capacity_kwargs),
            scale_expansion=self.scale_plan, invocation=invocation, routing=routing,
            activation_mode=activation_mode,
        )
        self.supports_a4_prequant = bool(
            isinstance(experts, fused_moe.PreparedExperts)
            and self.precision.get("a4_prefill")
            and not self.grouped_output
            and not self.route_inputs
            and not self.prequantized_input
            and experts.hidden_size % 64 == 0
            and fused_moe.supports_prequant_a4(self.plan, source.shape[0], experts=experts)
        )
        if isinstance(workspace, ScratchArena):
            workspace.register_cooperative_plan(self.plan, reserve_sms=reserve_sms)
        route_input_templates = dict(self.route_inputs)
        scale_input_kwargs = {"a_scales": a_scales} if self.prequantized_input else {}

        def prepare_call(state):
            scratch = planned_scratch(state.scratch.scratch_specs(), workspace)
            route_inputs = dict(route_input_templates)
            if route_inputs:
                route_inputs["router_logits"] = torch.zeros_like(route_inputs["router_logits"])
                route_inputs["selected_logits"] = torch.zeros_like(route_inputs["selected_logits"])
                if "num_valid_tokens" in route_inputs:
                    route_inputs["num_valid_tokens"] = torch.full_like(route_inputs["num_valid_tokens"], source.shape[0])
            binding = state.bind(a=source, topk_ids=torch.zeros_like(ids), topk_weights=torch.full_like(weights, 1 / ids.shape[1]),
                output=output, scratch=scratch, input_scales_static=True, **precision, **route_inputs, **scale_input_kwargs)
            return PreparedCall(run=lambda: state.run(binding), owners=prime_owners(workspace, scratch, binding))

        scale_requests = () if self.scale_plan is None else (self.scale_plan.request(
            name=f"{name}/scales",
            prepare_call=partial(_prepare_scale_expansion, ids=ids, experts=experts, workspace=workspace),
            benchmark_call=partial(moe_fixtures.scale_expansion_benchmark_call,
                source=source, experts=experts, top_k=ids.shape[1], session=session, name=name,
                allocate_router=RouterScratch.allocate, router_plan=router_plan,
                integrated_query=integrated_query, output_template=output, a_scales=a_scales,
                ep_local_world_size=ep_local_world_size, ep_expert_layout=ep_expert_layout,
                benchmark_live_tokens=resolved_bench_live)),)
        declare(session, (*scale_requests, self.plan.request(name=name, prepare_call=prepare_call,
            dependencies=tuple(request.name for request in scale_requests),
            benchmark_call=partial(moe_fixtures.benchmark_call, source=source, experts=experts,
                top_k=ids.shape[1], session=session, name=name, workspace=workspace,
                allocate_router=RouterScratch.allocate, router_plan=router_plan, precision=precision,
                integrated_query=integrated_query, output_template=output, a_scales=a_scales,
                ep_local_world_size=ep_local_world_size, ep_expert_layout=ep_expert_layout,
                benchmark_live_tokens=resolved_bench_live)),))

        def finalize():
            self.scratch = planned_scratch(self.plan.scratch_specs(), workspace)
            self.binding = fused_moe.bind(self.plan, a=source, topk_ids=ids, topk_weights=weights,
                output=output, scratch=self.scratch, input_scales_static=True, **precision,
                **route_input_templates, **scale_input_kwargs)

        register_finalizer(session, finalize, workspace=workspace)

    def functional(self, *, session):
        """Keep prepared kernels and allocate routed outputs and scratch in the forward."""
        if self.output is not None:
            if self.experts.has_csf_blocks and not isinstance(self.preparation_arena, ScratchArena):
                raise ValueError("functional compressed experts require an arena preparation-release boundary")
            self.output_layout = (tuple(self.output.shape), self.output.stride(), self.output.dtype)
            self.integrated_routing = bool(self.route_inputs)
            self.output = self.output_source = self.source = self.a_scales = None
            if self.router is not None:
                self.router.functional(session=session)
            register_finalizer(session, self._finalize_functional, workspace=self.preparation_arena)
        return self

    def _finalize_functional(self):
        from b12x.moe.fused_moe import (
            release_scale_templates, scale_buffers, supports_prequant_a4, supports_prequant_mxfp8,
        )

        specs = self.plan.scratch_specs()
        if len(specs) != 1 or specs[0].dtype != torch.uint8:
            raise ValueError("functional experts require one prepared byte workspace")
        self.workspace_nbytes = specs[0].nbytes
        self.scale_inputs, storage = scale_buffers(self.binding)
        self.scale_layouts = tuple((tuple(t.shape), t.stride(), t.dtype) for t in storage)
        self.hidden_size = int(self.output_layout[0][1])
        self.accepts_prequant_mxfp8 = (
            not self.integrated_routing and supports_prequant_mxfp8(self.plan, self.output_layout[0][0])
        )
        self.accepts_prequant_a4 = (
            not self.integrated_routing
            and not self.grouped_output
            and self.hidden_size % 64 == 0
            and bool(supports_prequant_a4(self.plan, self.output_layout[0][0]))
        )
        self.experts.release_weight_views()
        if self.experts.has_csf_blocks and self.preparation_arena is not None:
            self.preparation_arena.register_preparation_release(
                partial(release_scale_templates, self.experts, self.plan))
        self.scratch = self.binding = None
        self.route_inputs = {}
        self.preparation_arena = None

    def a4_quant_shard(self, source: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Quantize a BF16 row shard [shard_rows, K] into A4-packed (x_q, x_sf)."""
        from b12x.moe.fused_moe import prepared_moe_a4_quant_out

        if self.output is not None or not getattr(self, "accepts_prequant_a4", False):
            raise RuntimeError("functional experts were not prepared for prequantized A4 prefill")
        if (
            source.ndim != 2
            or source.shape[1] != self.hidden_size
            or source.dtype is not torch.bfloat16
            or not source.is_contiguous()
        ):
            raise ValueError(f"a4_quant_shard requires contiguous BF16 [rows, {self.hidden_size}]")
        rows = int(source.shape[0])
        x_q = torch.empty((rows, self.hidden_size // 8), dtype=torch.int32, device=source.device)
        x_sf = torch.empty((rows, self.hidden_size // 64), dtype=torch.int32, device=source.device)
        prepared_moe_a4_quant_out(source, x_q, x_sf, self.plan.handle)
        return x_q, x_sf

    def call_a4_prequant(
        self,
        x_q: torch.Tensor,
        x_sf: torch.Tensor,
        ids: torch.Tensor,
        weights: torch.Tensor,
    ) -> torch.Tensor:
        """Execute A4 prefill routed experts from pre-quantized (x_q, x_sf)."""
        from b12x.moe.fused_moe import prepared_moe_a4_prequant_out

        if self.output is not None or not getattr(self, "accepts_prequant_a4", False):
            raise RuntimeError("call_a4_prequant requires functional experts prepared for A4 prefill")
        shape, stride, dtype = self.output_layout
        expected_q = (shape[0], self.hidden_size // 8)
        expected_sf = (shape[0], self.hidden_size // 64)
        if x_q.shape != expected_q or x_q.dtype is not torch.int32 or not x_q.is_contiguous():
            raise ValueError(f"call_a4_prequant requires contiguous int32 x_q of shape {expected_q}")
        if (
            x_sf.shape != expected_sf
            or x_sf.dtype is not torch.int32
            or not x_sf.is_contiguous()
            or x_sf.device != x_q.device
        ):
            raise ValueError(
                f"call_a4_prequant requires contiguous int32 x_sf of shape {expected_sf} on {x_q.device}"
            )
        expected_k = getattr(self, "top_k", None)
        if (
            ids.ndim != 2
            or ids.shape[0] != shape[0]
            or (expected_k is not None and ids.shape[1] != expected_k)
            or (expected_k is None and ids.shape[1] <= 0)
            or ids.dtype is not torch.int32
            or not ids.is_contiguous()
            or ids.device != x_q.device
        ):
            raise ValueError(
                f"call_a4_prequant requires contiguous int32 ids of shape ({shape[0]}, "
                f"{expected_k if expected_k is not None else 'top_k'}) on {x_q.device}"
            )
        if (
            weights.shape != ids.shape
            or weights.dtype is not torch.float32
            or not weights.is_contiguous()
            or weights.device != x_q.device
        ):
            raise ValueError(
                f"call_a4_prequant requires contiguous float32 weights of shape {tuple(ids.shape)} on {x_q.device}"
            )
        output = torch.empty_strided(shape, stride, dtype=dtype, device=x_q.device)
        scratch = torch.empty(self.workspace_nbytes, dtype=torch.uint8, device=x_q.device)
        storage = [
            torch.empty_strided(s_shape, s_stride, dtype=s_dtype, device=x_q.device)
            for s_shape, s_stride, s_dtype in self.scale_layouts
        ]
        prepared_moe_a4_prequant_out(
            x_q, x_sf, weights, ids, output, scratch, self.scale_inputs, storage,
            self.plan.handle, True, None, None, None, None, None, False,
        )
        return output

    def route(self, logits: torch.Tensor, *, image_mask=None, num_valid_tokens=None):
        if self.output is None:
            if self.integrated_routing:
                return self.router.empty_routes()
            return self.router(logits, image_mask=image_mask, num_valid_tokens=num_valid_tokens)
        if self.route_inputs:
            if logits is not self.router.logits:
                raise ValueError("integrated expert routing requires the prepared logit storage")
        else:
            self.router(logits)

    def __call__(self, source=None, ids=None, weights=None, *, router_logits=None, selected_logits=None,
                 image_mask=None, num_valid_tokens=None, prequant_a_values=None, prequant_a_scales=None,
                 a_scales=None, live_tokens=None):
        if self.output is None:
            from b12x.moe.fused_moe import (
                prepared_moe_mxfp8_out, prepared_moe_out, prepared_moe_prequant_out, prepared_routed_moe_out,
            )

            if source is None or ids is None or weights is None:
                raise ValueError("functional experts require source, expert IDs, and route weights")
            shape, stride, dtype = self.output_layout
            output = torch.empty_strided(shape, stride, dtype=dtype, device=source.device)
            scratch = torch.empty(self.workspace_nbytes, dtype=torch.uint8, device=source.device)
            storage = [torch.empty_strided(shape, stride, dtype=dtype, device=source.device)
                       for shape, stride, dtype in self.scale_layouts]
            if self.integrated_routing:
                if live_tokens is not None:
                    raise ValueError("live_tokens requires functional prequantized MXFP8 expert preparation")
                if router_logits is None or selected_logits is None:
                    raise ValueError("integrated experts require router logits and selected-logit destinations")
                options = self.router.runtime_options(image_mask=image_mask, num_valid_tokens=num_valid_tokens)
                prepared_routed_moe_out(source, router_logits, selected_logits, weights, ids, output,
                    scratch, self.scale_inputs, storage, self.plan.handle,
                    options.get("correction_bias"), options.get("image_correction_bias"),
                    options.get("image_mask"), options.get("num_valid_tokens"), False)
            elif getattr(self, "prequantized_input", False):
                if a_scales is None:
                    raise ValueError("prequantized functional experts require a_scales")
                if live_tokens is not None and supports_live_tokens_mxfp8():
                    fused_moe.prepared_moe_mxfp8_live_out(
                        source, a_scales, weights, ids, output, scratch, self.scale_inputs, storage,
                        self.plan.handle, True, None, None, None, None, None, False,
                        self.precision.get("a4_prefill"), live_tokens,
                    )
                else:
                    prepared_moe_mxfp8_out(source, a_scales, weights, ids, output, scratch, self.scale_inputs, storage,
                        self.plan.handle, True, None, None, None, None, None, False,
                        self.precision.get("a4_prefill"))
            elif a_scales is not None:
                raise ValueError("a_scales requires prequantized MXFP8 expert preparation")
            elif live_tokens is not None:
                raise ValueError("live_tokens requires functional prequantized MXFP8 expert preparation")
            elif prequant_a_values is not None and prequant_a_scales is not None:
                prepared_moe_prequant_out(source, prequant_a_values, prequant_a_scales, weights, ids, output,
                    scratch, self.scale_inputs, storage, self.plan.handle, True, None, None, None, None, None,
                    False, self.precision.get("a4_prefill"))
            else:
                prepared_moe_out(source, weights, ids, output, scratch, self.scale_inputs, storage,
                    self.plan.handle, True, None, None, None, None, None, False,
                    self.precision.get("a4_prefill"))
            if self.grouped_output:
                from hyperflare_recipes.components.collectives import WeightedGroupSource

                return WeightedGroupSource(output, weights, ids, self.num_experts)
            return output
        if live_tokens is not None:
            raise ValueError("live_tokens requires functional prequantized MXFP8 expert preparation")
        fused_moe.run(binding=self.binding)
        return self.output


