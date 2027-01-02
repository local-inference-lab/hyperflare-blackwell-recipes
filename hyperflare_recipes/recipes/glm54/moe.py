# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""GLM-5.4 sigmoid routing, routed NVFP4/offloaded/BF16 experts, and shared SwiGLU expert."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from hyperflare_recipes.components.bf16_experts import BF16ExpertScratch, PreparedBF16Experts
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
    update_shared_expert_schedule_target_key,
    weight_format_signature,
)
from hyperflare_recipes.components.linear import UnquantizedProjection
from hyperflare_recipes.components.mlp import MLPScratch, PreparedMLP
from hyperflare_recipes.components.moe import (
    PreparedRoutedExperts,
    PreparedRouter,
    RouterScratch,
    _b12x_p8_supports_skip_zero_scatter,
    _is_trellismx_p8_experts,
)
from ignition.preparation.persistent import persistent_copy
from ignition.preparation.tensor_metadata import record_numeric_tensor

from .weights import BF16ExpertWeights, MoEWeights

HIDDEN_SIZE = 6144
NUM_EXPERTS = 256
TOP_K = 8
MOE_INTERMEDIATE_SIZE = 2048
ROUTED_SCALING_FACTOR = 2.5
SUPPORTED_WORLD_SIZES = (1, 2, 4, 8)
SUPPORTED_LOCAL_INTERMEDIATES = tuple(MOE_INTERMEDIATE_SIZE // w for w in SUPPORTED_WORLD_SIZES)


def _expert_geometry(experts) -> tuple[int, int, int]:
    """Extract ``(num_experts, hidden_size, local_intermediate_size)`` across all expert backends."""
    if isinstance(experts, BF16ExpertWeights):
        if experts.gate_up.ndim != 3 or experts.down.ndim != 3:
            raise ValueError("BF16ExpertWeights requires rank-3 gate_up and down tensors")
        count, twice_inter, hidden = (int(v) for v in experts.gate_up.shape)
        if twice_inter % 2 != 0:
            raise ValueError(f"BF16ExpertWeights gate_up width must be even, got {twice_inter}")
        inter = twice_inter // 2
        if tuple(experts.down.shape) != (count, hidden, inter):
            raise ValueError(
                f"BF16ExpertWeights down shape {tuple(experts.down.shape)} does not match "
                f"expected ({count}, {hidden}, {inter})"
            )
        return count, hidden, inter
    return int(experts.num_experts), int(experts.hidden_size), int(experts.intermediate_size)


def _shared_activation_mode(shared_weights) -> str:
    """Select A16 activations when draft NVFP4 shared-expert projections lack activation scales."""
    from b12x.gemm.blockscaled import NVFP4LinearWeight

    for weight in (shared_weights.gate_up, shared_weights.down):
        if isinstance(weight, NVFP4LinearWeight) and getattr(weight, "activation_global_scale", None) is None:
            return "a16"
    return "auto"


@dataclass(frozen=True)
class MoeScratch:
    """Caller-owned router, shared-expert, and routed-expert buffers for one GLM-5.4 MoE layer."""

    router_logits: torch.Tensor
    router: RouterScratch
    shared: MLPScratch
    routed: torch.Tensor
    output: torch.Tensor

    @classmethod
    def allocate(cls, tokens: int, world_size: int, device, *, buffers=None) -> MoeScratch:
        if world_size not in SUPPORTED_WORLD_SIZES:
            raise ValueError("GLM-5.4 experts require one, two, four, or eight tensor-parallel ranks")
        if type(tokens) is not int or tokens <= 0:
            raise ValueError("GLM-5.4 MoE scratch requires positive token capacity")

        def zeros(shape: tuple[int, ...], dtype: torch.dtype) -> torch.Tensor:
            return (
                torch.zeros(shape, dtype=dtype, device=device)
                if buffers is None
                else buffers.zeros(shape, dtype)
            )

        return cls(
            router_logits=zeros((tokens, NUM_EXPERTS), torch.float32),
            router=RouterScratch.allocate(tokens, device, experts=NUM_EXPERTS, top_k=TOP_K, buffers=buffers),
            shared=MLPScratch.allocate(
                tokens,
                HIDDEN_SIZE,
                MOE_INTERMEDIATE_SIZE // world_size,
                device,
                buffers=buffers,
            ),
            routed=zeros((tokens, HIDDEN_SIZE), torch.bfloat16),
            output=zeros((tokens, HIDDEN_SIZE), torch.bfloat16),
        )

    def rows(self, tokens: int) -> MoeScratch:
        if type(tokens) is not int or not 0 < tokens <= self.output.shape[0]:
            raise ValueError("GLM-5.4 MoE rows exceed scratch capacity")
        return MoeScratch(
            router_logits=self.router_logits[:tokens],
            router=self.router.rows(tokens),
            shared=self.shared.rows(tokens),
            routed=self.routed[:tokens],
            output=self.output[:tokens],
        )


class PreparedGlm54Moe:
    """One rank's intermediate-sharded GLM-5.4 MoE contribution before all-reduce.

    Supports all three routed-expert backends produced by ``glm54/weights.py``:
      1. ``b12x.moe.fused_moe.PreparedExperts`` (target NVFP4 W4A4/W4A16 with
         CSF online scale expansion and MTP NVFP4 W4A16+CSF).
      2. ``OffloadedLayerScales`` (tiered MoE offload for TP4 SM120 serving).
      3. ``BF16ExpertWeights`` (unquantized BF16 Triton expert fallback for MTP).
    """

    def __init__(
        self,
        module,
        source: torch.Tensor,
        weights: MoEWeights,
        scratch: MoeScratch,
        *,
        session,
        name: str,
        workspace,
        prefill: bool = False,
        reserve_sms: int = 0,
        num_valid_tokens: torch.Tensor | None = None,
        combine_output: bool = True,
    ) -> None:
        gate = module.gate
        if (
            gate.num_experts != NUM_EXPERTS
            or gate.top_k != TOP_K
            or float(gate.routed_scaling_factor) != ROUTED_SCALING_FACTOR
        ):
            raise ValueError(
                f"GLM-5.4 routing requires sigmoid top-{TOP_K} of {NUM_EXPERTS} "
                f"with routed_scaling_factor={ROUTED_SCALING_FACTOR}"
            )
        if getattr(gate, "num_group", 1) != 1 or getattr(gate, "topk_group", 1) != 1:
            raise ValueError("GLM-5.4 routing requires n_group=1 and topk_group=1")
        if not getattr(gate, "norm_topk_prob", True):
            raise ValueError("GLM-5.4 routing requires norm_topk_prob=True")

        num_experts, hidden_size, local_intermediate = _expert_geometry(weights.experts)
        if (
            num_experts != NUM_EXPERTS
            or hidden_size != HIDDEN_SIZE
            or local_intermediate not in SUPPORTED_LOCAL_INTERMEDIATES
        ):
            raise ValueError(
                f"GLM-5.4 MoE requires {NUM_EXPERTS} experts, hidden_size={HIDDEN_SIZE}, "
                f"and TP1/TP2/TP4/TP8 intermediate partition in {SUPPORTED_LOCAL_INTERMEDIATES}, "
                f"got ({num_experts}, {hidden_size}, {local_intermediate})"
            )
        if (
            source.ndim != 2
            or source.dtype != torch.bfloat16
            or source.shape != scratch.output.shape
            or source.shape[1] != HIDDEN_SIZE
        ):
            raise ValueError(f"GLM-5.4 MoE input must match BF16 [tokens, {HIDDEN_SIZE}] scratch")
        if scratch.shared.intermediate.shape[1] != local_intermediate:
            raise ValueError(
                f"GLM-5.4 shared-expert intermediate width ({scratch.shared.intermediate.shape[1]}) "
                f"must match routed-expert partition ({local_intermediate})"
            )

        self.source: torch.Tensor | None = source
        self.scratch: MoeScratch | None = scratch
        self.output: torch.Tensor | None = scratch.output
        gate.weight = torch.nn.Parameter(weights.router, requires_grad=False)
        gate.e_score_correction_bias = weights.correction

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
            score_func="sigmoid",
            renormalize=True,
            routed_scaling_factor=ROUTED_SCALING_FACTOR,
            correction_bias=weights.correction,
            num_valid_tokens=num_valid_tokens,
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
            activation_mode=_shared_activation_mode(weights.shared),
        )

        self._tokens = int(source.shape[0])
        self._device = source.device
        self._has_num_valid_tokens = num_valid_tokens is not None
        self._prefill = bool(prefill)
        self._trial_combine_output = bool(combine_output)
        self._sh_intermediate = int(scratch.shared.intermediate.shape[1])
        self._schedule_handle = None
        self._schedule_base_sig = None
        self._overlap_owner = None
        self.concurrent_shared = None
        self.shared_expert_schedule = SHARED_EXPERT_SCHEDULE_SERIAL

        self._is_bf16_experts = isinstance(weights.experts, BF16ExpertWeights)
        self._default_valid_tokens: torch.Tensor | None = None
        self._bf16_routes: torch.Tensor | None = None
        if self._is_bf16_experts:
            record_numeric_tensor(weights.experts.gate_up)
            record_numeric_tensor(weights.experts.down)
            if num_valid_tokens is None:
                self._default_valid_tokens = persistent_copy(
                    torch.tensor([self._tokens], dtype=torch.int32, device=self._device)
                )
                bound_valid = self._default_valid_tokens
            else:
                bound_valid = num_valid_tokens
            self._bf16_routes = torch.zeros(
                (self._tokens, TOP_K, HIDDEN_SIZE),
                dtype=torch.bfloat16,
                device=self._device,
            )
            bf16_scratch = BF16ExpertScratch.allocate(
                self._tokens,
                TOP_K,
                NUM_EXPERTS,
                local_intermediate,
                device=self._device,
            )
            self.experts = PreparedBF16Experts(
                source,
                weights.experts.gate_up,
                weights.experts.down,
                scratch.router.ids,
                scratch.router.weights,
                self._bf16_routes,
                bound_valid,
                scratch=bf16_scratch,
            )
            return

        use_a4_prefill = bool(prefill and weights.experts_a4_prefill)
        use_p8_skip_zero_scatter = bool(
            prefill
            and _is_trellismx_p8_experts(weights.experts)
            and _b12x_p8_supports_skip_zero_scatter()
        )
        # Two-term residual FP4 activation quantization keeps A4 prefill accuracy
        # close to W4A16 across all routed layers.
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
            a4_prefill=use_a4_prefill,
            a4_prefill_terms=2 if use_a4_prefill else None,
            reserve_sms=reserve_sms,
            skip_zero_scatter=use_p8_skip_zero_scatter,
        )
        is_offloaded = (
            getattr(weights.experts, "_is_offloaded_layer_scales", False)
            or getattr(self.experts, "_is_offloaded_layer_scales", False)
            or getattr(self.experts, "_is_tiered_routed_experts", False)
        )
        if self._tokens <= 256 and workspace is not None and getattr(workspace, "overlap", False):
            default_schedule = default_shared_expert_schedule(
                overlap=True,
                defer_launch=self._tokens == 1,
            )
            self._overlap_owner = ConcurrentSharedExpert(
                self.shared,
                parallel_plans=(self.routing.plan, self.experts.plan),
                session=session,
                workspace=workspace,
                defer_launch=self._tokens == 1,
            )
            self.concurrent_shared = self._overlap_owner
            self.shared_expert_schedule = default_schedule
            if session_autotune_enabled(session) and not is_offloaded:
                world_size = MOE_INTERMEDIATE_SIZE // local_intermediate
                self._schedule_base_sig = {
                    "recipe": "glm54",
                    "cls": "PreparedGlm54Moe",
                    "num_experts": NUM_EXPERTS,
                    "top_k": TOP_K,
                    "routed_intermediate": local_intermediate,
                    "world_size": world_size,
                    "prefill": bool(prefill),
                    "a4_prefill": bool(use_a4_prefill),
                    "reserve_sms": int(reserve_sms),
                    "has_num_valid_tokens": num_valid_tokens is not None,
                    "offloaded": False,
                    "shared_supports_residual": bool(getattr(self.shared, "supports_residual", False)),
                    "swiglu_limit": None,
                    "experts_format": weight_format_signature(weights.experts),
                    "shared_gate_up_format": weight_format_signature(
                        getattr(weights.shared, "gate_up", None)
                    ),
                    "shared_down_format": weight_format_signature(
                        getattr(weights.shared, "down", None)
                    ),
                    "router_dtype": str(weights.router.dtype),
                }
                self._schedule_handle = register_shared_expert_schedule_target(
                    session,
                    key=self._make_schedule_key(combine_output=self._trial_combine_output),
                    default_schedule=default_schedule,
                    make_trial=self._build_schedule_trial,
                    apply_schedule=self.apply_shared_expert_schedule,
                    plan_signature=self._schedule_plan_digest,
                )

    def _make_schedule_key(self, *, combine_output: bool):
        sig = dict(self._schedule_base_sig)
        sig["combine_output"] = bool(combine_output)
        return make_shared_expert_schedule_key(
            hidden=HIDDEN_SIZE,
            sh_intermediate=self._sh_intermediate,
            routed_signature=sig,
            rows=self._tokens,
            device=self._device,
        )

    def set_schedule_combine_output(self, session, *, combine_output: bool) -> None:
        """Align the schedule-race trial with the caller's ``combine_output`` serving path."""
        self._trial_combine_output = bool(combine_output)
        if self._schedule_handle is not None and self._schedule_base_sig is not None:
            update_shared_expert_schedule_target_key(
                session,
                self._schedule_handle,
                key=self._make_schedule_key(combine_output=self._trial_combine_output),
            )

    def functional(self, *, session) -> PreparedGlm54Moe:
        self.router_projection.functional(session=session)
        self.routing.functional(session=session)
        self.shared.functional(session=session)
        self.experts.functional(session=session)
        if self._overlap_owner is not None:
            self._overlap_owner.functional(session=session)
        elif self.concurrent_shared is not None:
            self.concurrent_shared.functional(session=session)
        self.source = None
        self.scratch = None
        self.output = None
        self._bf16_routes = None
        return self

    def __call__(
        self,
        source: torch.Tensor,
        *,
        num_valid_tokens: torch.Tensor | None = None,
        combine_output: bool = True,
    ):
        if self.scratch is not None:
            if source is not self.source:
                self.source.copy_(source)
            logits = self.router_projection(self.source)
            pending = (
                None
                if self.concurrent_shared is None
                else self.concurrent_shared.start(self.source, anchors=(logits,))
            )
            self.routing(logits)
            if self._is_bf16_experts:
                raw_routes = self.experts()
                routed = (
                    raw_routes.float() * self.scratch.router.weights.unsqueeze(-1)
                ).sum(dim=1).to(torch.bfloat16)
                self.scratch.routed.copy_(routed)
                routed = self.scratch.routed
            else:
                routed = self.experts()
            if combine_output and pending is None and getattr(self.shared, "supports_residual", False):
                result = self.shared(self.source, residual=routed)
                self.scratch.output.copy_(result)
                return self.scratch.output
            shared = (
                self.shared(self.source)
                if pending is None
                else self.concurrent_shared.finish(pending, routed)
            )
            if not combine_output:
                return routed, shared
            torch.add(routed, shared, out=self.scratch.output)
            return self.scratch.output

        logits = self.router_projection(source)
        pending = (
            None
            if self.concurrent_shared is None
            else self.concurrent_shared.start(source, anchors=(logits,))
        )
        routes = (
            self.routing(logits)
            if num_valid_tokens is None
            else self.routing(logits, num_valid_tokens=num_valid_tokens)
        )
        if (
            combine_output
            and pending is None
            and not self._is_bf16_experts
            and getattr(self.experts, "supports_preinit_scatter", False)
        ):
            shared = self.shared(source)
            return self.experts(
                source,
                routes.ids,
                routes.weights,
                num_valid_tokens=num_valid_tokens,
                output=shared,
                skip_zero_scatter=True,
            )
        if self._is_bf16_experts:
            valid = self._default_valid_tokens if num_valid_tokens is None else num_valid_tokens
            raw_routes = self.experts.run(source, routes.ids, routes.weights, valid)
            routed = (raw_routes.float() * routes.weights.unsqueeze(-1)).sum(dim=1).to(torch.bfloat16)
        else:
            routed = self.experts(source, routes.ids, routes.weights, num_valid_tokens=num_valid_tokens)
        if combine_output and pending is None and getattr(self.shared, "supports_residual", False):
            return self.shared(source, residual=routed)
        shared = (
            self.shared(source)
            if pending is None
            else self.concurrent_shared.finish(pending, routed)
        )
        if not combine_output:
            return routed, shared
        return torch.add(routed, shared)

    def apply_shared_expert_schedule(self, schedule: str) -> None:
        """Bind the selected shared-expert schedule before forward compilation."""
        bind_shared_expert_schedule(self, schedule)

    def _run_schedule(
        self,
        source: torch.Tensor,
        *,
        schedule: str,
        num_valid_tokens: torch.Tensor | None = None,
        combine_output: bool = True,
    ):
        launch_order = schedule_launch_order(schedule)
        if launch_order is None:
            overlap = None
        else:
            overlap = self._overlap_owner
            if overlap is None:
                raise ValueError(
                    f"cannot run overlapped shared-expert schedule {schedule!r} without an active overlap owner"
                )
        logits = self.router_projection(source)
        pending = (
            None
            if overlap is None
            else overlap.start(source, anchors=(logits,), launch_order=launch_order)
        )
        routes = (
            self.routing(logits)
            if num_valid_tokens is None
            else self.routing(logits, num_valid_tokens=num_valid_tokens)
        )
        if (
            combine_output
            and pending is None
            and not self._is_bf16_experts
            and getattr(self.experts, "supports_preinit_scatter", False)
        ):
            shared = self.shared(source)
            return self.experts(
                source,
                routes.ids,
                routes.weights,
                num_valid_tokens=num_valid_tokens,
                output=shared,
                skip_zero_scatter=True,
            )
        if self._is_bf16_experts:
            valid = self._default_valid_tokens if num_valid_tokens is None else num_valid_tokens
            raw_routes = self.experts.run(source, routes.ids, routes.weights, valid)
            routed = (raw_routes.float() * routes.weights.unsqueeze(-1)).sum(dim=1).to(torch.bfloat16)
        else:
            routed = self.experts(source, routes.ids, routes.weights, num_valid_tokens=num_valid_tokens)
        if combine_output and pending is None and getattr(self.shared, "supports_residual", False):
            return self.shared(source, residual=routed)
        shared = (
            self.shared(source)
            if pending is None
            else overlap.finish(pending, routed, launch_order=launch_order)
        )
        if not combine_output:
            return routed, shared
        return torch.add(routed, shared)

    def _schedule_plans(self) -> tuple[tuple[str, object], ...]:
        return collect_shared_expert_schedule_plans(
            router_projection=self.router_projection,
            router_role="routing",
            router=self.routing,
            experts=self.experts,
            shared=self.shared,
        )

    def _schedule_plan_digest(self) -> str:
        return child_plans_digest(self._schedule_plans())

    def _build_schedule_trial(self) -> SharedExpertScheduleTrial:
        return build_moe_schedule_trial(
            self,
            tokens=self._tokens,
            hidden=HIDDEN_SIZE,
            device=self._device,
            plans=self._schedule_plans(),
            has_num_valid_tokens=self._has_num_valid_tokens,
            live_arg_name="num_valid_tokens",
            signature_kind="prefill" if self._prefill else "decode",
            run_kwargs={"combine_output": self._trial_combine_output},
        )


__all__ = [
    "HIDDEN_SIZE",
    "MOE_INTERMEDIATE_SIZE",
    "NUM_EXPERTS",
    "ROUTED_SCALING_FACTOR",
    "SUPPORTED_LOCAL_INTERMEDIATES",
    "SUPPORTED_WORLD_SIZES",
    "TOP_K",
    "MoeScratch",
    "PreparedGlm54Moe",
]
