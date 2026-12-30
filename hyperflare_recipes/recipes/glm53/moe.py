# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""GLM sigmoid routing, NVFP4 experts, and the MXFP8 shared expert."""

from dataclasses import dataclass

import torch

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
from hyperflare_recipes.components.moe import PreparedRoutedExperts, PreparedRouter, RouterScratch


@dataclass(frozen=True)
class MoeScratch:
    router_logits: torch.Tensor
    router: RouterScratch
    shared: MLPScratch
    routed: torch.Tensor
    output: torch.Tensor

    @classmethod
    def allocate(cls, tokens, world_size, device):
        if world_size not in (1, 2, 4):
            raise ValueError("GLM experts require one, two or four ranks")
        return cls(torch.zeros((tokens, 288), dtype=torch.float32, device=device),
                   RouterScratch.allocate(tokens, device, experts=288, top_k=8),
                   MLPScratch.allocate(tokens, 4096, 2048 // world_size, device),
                   torch.zeros((tokens, 4096), dtype=torch.bfloat16, device=device),
                   torch.zeros((tokens, 4096), dtype=torch.bfloat16, device=device))

    def rows(self, tokens):
        if type(tokens) is not int or not 0 < tokens <= self.output.shape[0]:
            raise ValueError("GLM MoE rows exceed scratch capacity")
        return MoeScratch(self.router_logits[:tokens], self.router.rows(tokens), self.shared.rows(tokens),
                          self.routed[:tokens], self.output[:tokens])


class PreparedGlmMoe:
    """One rank's intermediate-sharded expert contribution before all-reduce."""

    def __init__(self, module, source, weights, scratch: MoeScratch, *, session, name, workspace, prefill=False,
                 reserve_sms: int = 0, num_valid_tokens: torch.Tensor | None = None,
                 combine_output: bool = True):
        gate = module.gate
        if (gate.num_group != 1 or gate.topk_group != 1 or gate.top_k != 8 or gate.num_experts != 288
                or not gate.norm_topk_prob or gate.routed_scaling_factor != 2.5):
            raise ValueError("GLM routing requires one group, sigmoid top-8 of 288, normalization and scale 2.5")
        if (weights.experts.num_experts != 288 or weights.experts.hidden_size != 4096
                or weights.experts.intermediate_size not in (512, 1024, 2048)):
            raise ValueError("GLM MoE requires all 288 experts with a TP1/TP2/TP4 intermediate partition")
        if getattr(weights, "trellismx_release", None) is not None and (
                weights.experts_a4_prefill
                or weights.experts.intermediate_size != scratch.shared.intermediate.shape[1]):
            # A TrellisMX sidecar is one rank's contiguous slice of the checkpoint-global
            # intermediate axis, so it must cover this rank's whole routed slice in BF16.
            raise ValueError("GLM TrellisMX experts must cover this rank's intermediate slice with BF16"
                             " activations")
        if source.dtype != torch.bfloat16 or source.shape != scratch.output.shape or source.shape[1] != 4096:
            raise ValueError("GLM MoE input must match BF16 [tokens,4096] scratch")
        self.source, self.scratch, self.output = source, scratch, scratch.output
        gate.weight = torch.nn.Parameter(weights.router, requires_grad=False)
        gate.e_score_correction_bias = weights.correction
        self.router_projection = UnquantizedProjection(source, weights.router, scratch.router_logits,
            session=session, name=f"{name}.router")
        self.routing = PreparedRouter(scratch.router_logits, scratch.router, session=session,
            name=f"{name}.route_topk", score_func="sigmoid", renormalize=True,
            routed_scaling_factor=2.5, correction_bias=weights.correction,
            num_valid_tokens=num_valid_tokens)
        self.shared = PreparedMLP(source, weights.shared, scratch.shared.gate_up, scratch.shared.intermediate,
            scratch.shared.output, session=session, name=f"{name}.shared", workspace=workspace,
            swiglu_limit=module.config.swiglu_limit)
        use_a4_prefill = prefill and weights.experts_a4_prefill
        # Two-term residual FP4 activation quantization keeps A4 prefill accuracy
        # close to W4A16 across all routed layers.
        self.experts = PreparedRoutedExperts(source, weights.experts, scratch.router.ids,
            scratch.router.weights, scratch.routed, session=session, name=f"{name}.experts", workspace=workspace,
            router_plan=self.routing.plan,
            a4_prefill=use_a4_prefill,
            a4_prefill_terms=2 if use_a4_prefill else None,
            reserve_sms=reserve_sms)
        self._tokens = int(source.shape[0])
        self._device = source.device
        self._has_num_valid_tokens = num_valid_tokens is not None
        self._prefill = bool(prefill)
        self._trial_combine_output = bool(combine_output)
        self._sh_intermediate = int(scratch.shared.intermediate.shape[-1])
        self._schedule_handle = None
        self._schedule_base_sig = None
        self._overlap_owner = None
        self.concurrent_shared = None
        self.shared_expert_schedule = SHARED_EXPERT_SCHEDULE_SERIAL
        is_offloaded = (
            getattr(weights.experts, "_is_offloaded_layer_scales", False)
            or getattr(self.experts, "_is_offloaded_layer_scales", False)
            or getattr(self.experts, "_is_tiered_routed_experts", False)
        )
        if source.shape[0] <= 256 and workspace.overlap:
            default_schedule = default_shared_expert_schedule(
                overlap=True,
                defer_launch=source.shape[0] == 1,
            )
            self._overlap_owner = ConcurrentSharedExpert(self.shared,
                parallel_plans=(self.routing.plan, self.experts.plan),
                session=session, workspace=workspace, defer_launch=source.shape[0] == 1)
            self.concurrent_shared = self._overlap_owner
            self.shared_expert_schedule = default_schedule
            if session_autotune_enabled(session) and not is_offloaded:
                world_size = 2048 // int(weights.experts.intermediate_size)
                self._schedule_base_sig = {
                    "recipe": "glm53",
                    "cls": "PreparedGlmMoe",
                    "num_experts": 288,
                    "top_k": 8,
                    "routed_intermediate": int(weights.experts.intermediate_size),
                    "world_size": world_size,
                    "prefill": bool(prefill),
                    "a4_prefill": bool(use_a4_prefill),
                    "reserve_sms": int(reserve_sms),
                    "has_num_valid_tokens": num_valid_tokens is not None,
                    "offloaded": False,
                    "shared_supports_residual": bool(getattr(self.shared, "supports_residual", False)),
                    "swiglu_limit": (
                        None if module.config.swiglu_limit is None else float(module.config.swiglu_limit)
                    ),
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
            hidden=4096,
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

    def functional(self, *, session):
        self.router_projection.functional(session=session)
        self.routing.functional(session=session)
        self.shared.functional(session=session)
        self.experts.functional(session=session)
        if self._overlap_owner is not None:
            self._overlap_owner.functional(session=session)
        elif self.concurrent_shared is not None:
            self.concurrent_shared.functional(session=session)
        self.source = self.scratch = self.output = None
        return self

    def __call__(self, source, *, num_valid_tokens=None, combine_output=True):
        logits = self.router_projection(source)
        pending = (
            None if self.concurrent_shared is None
            else self.concurrent_shared.start(source, anchors=(logits,))
        )
        routes = (self.routing(logits) if num_valid_tokens is None
                  else self.routing(logits, num_valid_tokens=num_valid_tokens))
        routed = self.experts(source, routes.ids, routes.weights, num_valid_tokens=num_valid_tokens)
        if combine_output and pending is None and getattr(self.shared, "supports_residual", False):
            return self.shared(source, residual=routed)
        shared = self.shared(source) if pending is None else self.concurrent_shared.finish(pending, routed)
        if not combine_output:
            return routed, shared
        return torch.add(routed, shared)

    def apply_shared_expert_schedule(self, schedule: str) -> None:
        """Bind the selected shared-expert schedule before forward compilation."""
        bind_shared_expert_schedule(self, schedule)

    def _run_schedule(self, source, *, schedule: str, num_valid_tokens=None, combine_output: bool = True):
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
            hidden=4096,
            device=self._device,
            plans=self._schedule_plans(),
            has_num_valid_tokens=self._has_num_valid_tokens,
            live_arg_name="num_valid_tokens",
            signature_kind="prefill" if self._prefill else "decode",
            run_kwargs={"combine_output": self._trial_combine_output},
        )
