# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Prepared Qwen routed NVFP4 experts and the shared MXFP8 expert."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from b12x.gemm import blockscaled
from b12x.moe import fused_moe
from b12x.preparation import PreparationSession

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
from hyperflare_recipes.components.mlp import PreparedMLP
from hyperflare_recipes.components.moe import PreparedRoutedExperts, PreparedRouter, RouterScratch
from hyperflare_recipes.components.weights import MLPWeights
from .checkpoint_schema import TEXT_PREFIX
from ignition.preparation.persistent import persistent_cat, persistent_copy
from ignition.preparation.scratch import ScratchArena
from ignition.preparation.tuning import register_finalizer

from .weights import QwenWeightLoader
from ignition.preparation.rebuild_manifest import weight_container


def _load_shared_projections(
    loader: QwenWeightLoader, prefix: str, extent: tuple[int, int]
) -> tuple[blockscaled.Weight | torch.Tensor, blockscaled.Weight | torch.Tensor]:
    gu_names = tuple(f"{prefix}.shared_expert.{name}" for name in ("gate_proj", "up_proj"))
    down_name = f"{prefix}.shared_expert.down_proj"
    use_online_mxfp8 = getattr(loader, "online_mxfp8", False)
    if use_online_mxfp8 and all(loader.linear_format(n) == "bfloat16" for n in gu_names):
        from hyperflare_recipes.components.weights import quantize_bf16_linear_as_mxfp8

        gate_up = quantize_bf16_linear_as_mxfp8(
            loader.load_linear_group(gu_names, row_ranges=(extent, extent), temporary=True)
        )
    else:
        gate_up = loader.load_linear_group(gu_names, row_ranges=(extent, extent))
    if use_online_mxfp8 and loader.linear_format(down_name) == "bfloat16":
        from hyperflare_recipes.components.weights import quantize_bf16_linear_as_mxfp8

        down = quantize_bf16_linear_as_mxfp8(
            loader.load_linear(down_name, columns=extent, temporary=True)
        )
    else:
        down = loader.load_linear(down_name, columns=extent)
    return gate_up, down


@weight_container(('gate_up', 'down', 'gate'))
@dataclass(frozen=True)
class SharedExpertWeights:
    gate_up: blockscaled.Weight | torch.Tensor
    down: blockscaled.Weight | torch.Tensor
    gate: torch.Tensor

    @classmethod
    def load(
        cls,
        loader: QwenWeightLoader,
        layer: int,
        *,
        gate: torch.Tensor | None = None,
    ) -> SharedExpertWeights:
        g = loader.geometry
        if type(layer) is not int or not 0 <= layer < g.num_hidden_layers:
            raise ValueError(f"decoder layer must be an integer in [0, {g.num_hidden_layers})")
        prefix = f"{TEXT_PREFIX}.layers.{layer}.mlp"
        extent = loader.shard.partition(g.shared_expert_intermediate_size, alignment=32)
        gate_up, down = _load_shared_projections(loader, prefix, extent)
        return cls(
            gate_up,
            down,
            loader.load_tensor(f"{prefix}.shared_expert_gate.weight") if gate is None else gate,
        )

    @classmethod
    def load_replicated(
        cls,
        loader: QwenWeightLoader,
        layer: int,
        *,
        gate: torch.Tensor | None = None,
    ) -> SharedExpertWeights:
        """Load full unsharded shared expert weights for row-local prefill execution."""
        g = loader.geometry
        if type(layer) is not int or not 0 <= layer < g.num_hidden_layers:
            raise ValueError(f"decoder layer must be an integer in [0, {g.num_hidden_layers})")
        prefix = f"{TEXT_PREFIX}.layers.{layer}.mlp"
        full = (0, g.shared_expert_intermediate_size)
        gate_up, down = _load_shared_projections(loader, prefix, full)
        return cls(
            gate_up,
            down,
            loader.load_tensor(f"{prefix}.shared_expert_gate.weight") if gate is None else gate,
        )


@weight_container(('router', 'experts', 'shared', 'shared_replicated', 'router_and_gate'))
@dataclass(frozen=True)
class QwenMoeWeights:
    router: torch.Tensor
    experts: fused_moe.PreparedExperts | object
    shared: SharedExpertWeights
    experts_a4_prefill: bool = False
    experts_a4_prefill_terms: int | None = None
    shared_replicated: SharedExpertWeights | None = None
    router_and_gate: torch.Tensor | None = None

    @classmethod
    def load(
        cls,
        loader: QwenWeightLoader,
        layer: int,
        *,
        scale_scratch=None,
        tiered_packer=None,
        include_replicated_shared: bool = True,
    ) -> QwenMoeWeights:
        prefix = f"{TEXT_PREFIX}.layers.{layer}.mlp"
        router_name = f"{prefix}.gate.weight"
        gate_name = f"{prefix}.shared_expert_gate.weight"
        sources = getattr(loader, "_sources", None)
        can_try_pack = True
        if sources is not None and router_name in sources and gate_name in sources:
            r_meta, g_meta = sources[router_name], sources[gate_name]
            can_try_pack = (
                r_meta.dtype == torch.bfloat16
                and g_meta.dtype == torch.bfloat16
                and len(r_meta.shape) == 2
                and r_meta.shape[0] % 16 == 0
                and tuple(g_meta.shape) == (1, r_meta.shape[1])
            )
        router_and_gate = None
        if can_try_pack:
            router_tmp = loader.load_tensor(router_name, temporary=True)
            gate_tmp = loader.load_tensor(gate_name, temporary=True)
            if (
                isinstance(router_tmp, torch.Tensor)
                and isinstance(gate_tmp, torch.Tensor)
                and router_tmp.dtype == torch.bfloat16
                and gate_tmp.dtype == torch.bfloat16
                and router_tmp.ndim == 2
                and router_tmp.shape[0] % 16 == 0
                and gate_tmp.shape == (1, router_tmp.shape[1])
                and router_tmp.device == gate_tmp.device
            ):
                num_experts = router_tmp.shape[0]
                # Pad E + 1 rows (router + shared_expert_gate) by 15 zero rows to a multiple of 16
                # (528 for Qwen3.8, 272 for Qwen4-35B) for tensor-core GEMM alignment.
                pad = torch.zeros((15, router_tmp.shape[1]), dtype=router_tmp.dtype, device=router_tmp.device)
                router_and_gate = persistent_cat((router_tmp, gate_tmp, pad), dim=0)
                del router_tmp, gate_tmp, pad
                router = router_and_gate[:num_experts]
                shared_gate = router_and_gate[num_experts:num_experts + 1]
            else:
                router = persistent_copy(router_tmp) if isinstance(router_tmp, torch.Tensor) else router_tmp
                shared_gate = persistent_copy(gate_tmp) if isinstance(gate_tmp, torch.Tensor) else gate_tmp
                del router_tmp, gate_tmp
        else:
            router = loader.load_tensor(router_name)
            shared_gate = loader.load_tensor(gate_name)
        shared = SharedExpertWeights.load(loader, layer, gate=shared_gate)
        experts = (
            tiered_packer.load_or_ingest(
                layer, lambda: loader.load_experts(layer, scale_scratch=scale_scratch), device=loader.device,
            )
            if tiered_packer is not None
            else loader.load_experts(layer, scale_scratch=scale_scratch)
        )
        activation = getattr(getattr(experts, "plan", None), "activation", None)
        experts_a4_prefill = (
            bool(activation.a4_prefill)
            if activation is not None and hasattr(activation, "a4_prefill")
            else QwenWeightLoader.layer_uses_a4_prefill(loader, layer)
        )
        device = torch.device(loader.device)
        is_sm120 = device.type == "cuda" and torch.cuda.get_device_capability(device) == (12, 0)
        prefill_mode = getattr(loader, "moe_prefill_activation", None)
        a4_prefill_terms = 2 if (experts_a4_prefill and prefill_mode == "a4-2term") else None
        shared_replicated = (
            SharedExpertWeights.load_replicated(loader, layer, gate=shared.gate)
            if (
                include_replicated_shared
                and is_sm120
                and tiered_packer is None
                and layer >= 1
                and loader.shard.world_size > 1
                and experts_a4_prefill
                and a4_prefill_terms is None
            )
            else None
        )
        return cls(
            router,
            experts,
            shared,
            experts_a4_prefill=experts_a4_prefill,
            experts_a4_prefill_terms=a4_prefill_terms,
            shared_replicated=shared_replicated,
            router_and_gate=router_and_gate,
        )


@dataclass(frozen=True)
class SharedExpertScratch:
    gate_up: torch.Tensor
    intermediate: torch.Tensor
    projected: torch.Tensor
    gate_logits: torch.Tensor
    output: torch.Tensor

    @classmethod
    def allocate(cls, tokens: int, device, *, intermediate=640, hidden_size=2560, buffers=None) -> SharedExpertScratch:
        if tokens <= 0:
            raise ValueError("shared expert capacity must be positive")
        def zeros(width: int) -> torch.Tensor:
            if buffers is not None:
                return buffers.zeros((tokens, width), torch.bfloat16)
            return torch.zeros((tokens, width), dtype=torch.bfloat16, device=device)
        return cls(*(zeros(width)
                     for width in (2 * intermediate, intermediate, hidden_size, 1, hidden_size)))

    def rows(self, tokens: int) -> SharedExpertScratch:
        if not 0 < tokens <= self.gate_up.shape[0]:
            raise ValueError("shared expert rows exceed scratch capacity")
        return SharedExpertScratch(*(getattr(self, field)[:tokens] for field in self.__dataclass_fields__))


@dataclass(frozen=True)
class QwenMoeScratch:
    """Tensor examples for routed and shared expert preparation."""

    router_logits: torch.Tensor
    router: RouterScratch
    routed_output: torch.Tensor
    output: torch.Tensor
    shared: SharedExpertScratch
    combined_router_logits: torch.Tensor | None = None

    @classmethod
    def allocate(
        cls,
        tokens: int,
        device,
        *,
        intermediate=640,
        hidden_size=2560,
        num_experts=512,
        top_k=10,
        output=None,
        pack_router_and_gate: bool = False,
        buffers=None,
    ) -> QwenMoeScratch:
        if tokens <= 0:
            raise ValueError("MoE capacity must be positive")
        def zeros(width):
            if buffers is not None:
                return buffers.zeros((tokens, width), torch.bfloat16)
            return torch.zeros((tokens, width), dtype=torch.bfloat16, device=device)
        if pack_router_and_gate:
            # Share one backing buffer between router_logits [tokens, E] and
            # combined_router_logits [tokens, E + 16] (mutually exclusive per layer).
            logits_backing = (
                buffers.zeros((tokens * (num_experts + 16),), torch.bfloat16)
                if buffers is not None
                else torch.zeros((tokens * (num_experts + 16),), dtype=torch.bfloat16, device=device)
            )
            router_logits = logits_backing[:tokens * num_experts].view(tokens, num_experts)
            combined_router_logits = logits_backing.view(tokens, num_experts + 16)
        else:
            router_logits = zeros(num_experts)
            combined_router_logits = None
        return cls(
            router_logits,
            RouterScratch.allocate(tokens, device, experts=num_experts, top_k=top_k, buffers=buffers),
            zeros(hidden_size),
            zeros(hidden_size) if output is None else output,
            SharedExpertScratch.allocate(
                tokens, device, intermediate=intermediate, hidden_size=hidden_size, buffers=buffers
            ),
            combined_router_logits,
        )

    def rows(self, tokens: int) -> QwenMoeScratch:
        if not 0 < tokens <= self.router_logits.shape[0]:
            raise ValueError("MoE rows exceed scratch capacity")
        return QwenMoeScratch(
            self.router_logits[:tokens],
            self.router.rows(tokens),
            self.routed_output[:tokens],
            self.output[:tokens],
            self.shared.rows(tokens),
            None if self.combined_router_logits is None else self.combined_router_logits[:tokens],
        )


class PreparedSharedExpert(PreparedMLP):
    """MXFP8 or stored BF16 SwiGLU with BF16 SiLU and sigmoid boundaries."""

    def __init__(self, source, weights: SharedExpertWeights, *, session: PreparationSession, name: str,
                 scratch: SharedExpertScratch | None = None, projection_workspace: ScratchArena | torch.Tensor | None = None,
                 gate_source: torch.Tensor | None = None, encoded=None, include_gate: bool = True,
                 dense_activation_mode: str = "auto"):
        if dense_activation_mode not in ("auto", "a16", "quantized"):
            raise ValueError("shared expert dense_activation_mode must be 'auto', 'a16', or 'quantized'")
        if source.ndim != 2 or source.shape[1] not in (2048, 2560) or source.dtype != torch.bfloat16:
            raise ValueError("shared expert input must be BF16 [tokens, hidden_size]")
        hidden_size = source.shape[1]
        def geometry(weight):
            return tuple(reversed(weight.shape)) if isinstance(weight, torch.Tensor) else (weight.in_features, weight.out_features)

        intermediate = geometry(weights.down)[0]
        if geometry(weights.gate_up) != (hidden_size, 2 * intermediate):
            raise ValueError(f"shared gate/up projection must have geometry [2*intermediate,{hidden_size}]")
        if geometry(weights.down) != (intermediate, hidden_size):
            raise ValueError(f"shared down projection must have geometry [{hidden_size},intermediate]")
        if tuple(weights.gate.shape) != (1, hidden_size):
            raise ValueError(f"shared expert gate must have geometry [1, {hidden_size}]")
        tokens, device = source.shape[0], source.device
        scratch = SharedExpertScratch.allocate(tokens, device, intermediate=intermediate, hidden_size=hidden_size) if scratch is None else scratch.rows(tokens)
        for field, width in zip(scratch.__dataclass_fields__, (2 * intermediate, intermediate, hidden_size, 1, hidden_size), strict=True):
            tensor = getattr(scratch, field)
            if tensor.shape != (tokens, width) or tensor.dtype != torch.bfloat16 or tensor.device != device or not tensor.is_contiguous():
                raise ValueError(f"shared expert {field} requires contiguous BF16 [{tokens}, {width}] on {device}")
            setattr(self, field, tensor)
        self.scratch = scratch
        super().__init__(source, MLPWeights(weights.gate_up, weights.down), self.gate_up,
            self.intermediate, self.projected, session=session, name=name,
            workspace=projection_workspace, activation_mode=dense_activation_mode,
            encoded=None if dense_activation_mode == "a16" else encoded)
        self.output = scratch.output
        gate_input = source if gate_source is None else gate_source
        if (gate_input.ndim != 2 or gate_input.shape[1] != hidden_size or gate_input.dtype != torch.bfloat16
                or gate_input.device != device or not gate_input.is_contiguous()
                or not 0 < gate_input.shape[0] <= tokens):
            raise ValueError(f"shared expert gate input must be contiguous BF16 [<=tokens, {hidden_size}]")
        self.gate_projection = (
            UnquantizedProjection(gate_input, weights.gate, self.gate_logits[:gate_input.shape[0]],
                session=session, name=f"{name}.shared_gate")
            if include_gate
            else None
        )

    def functional(self, *, session):
        super().functional(session=session)
        if self.gate_projection is not None:
            self.gate_projection.functional(session=session)
        self.scratch = self.gate_logits = self.projected = None
        return self

    def project_mlp_runtime(self, source, *, encoded_bases=None):
        return super().__call__(source, encoded_bases=encoded_bases)

    def project_runtime(self, source, *, encoded_bases=None):
        if self.gate_projection is None:
            raise RuntimeError("PreparedSharedExpert.project_runtime requires include_gate=True")
        return super().__call__(source, encoded_bases=encoded_bases), self.gate_projection(source)

    @staticmethod
    def finish_runtime(projected, gate, routed=None):
        shared = projected * torch.sigmoid(gate)
        return shared if routed is None else routed + shared


class PreparedQwenMoe:
    """Native FP32 routing and shared-expert composition around routed experts.

    Preparation retains selected plans, weights, and tensor layouts. Calls
    allocate local outputs and workspaces before CUDA graph capture. Native
    replay executes the captured nodes without calling this Python object.
    """

    _packed_router_gate: bool = False

    def __init__(self, source, weights: QwenMoeWeights, *, session: PreparationSession, name: str,
                 scratch: QwenMoeScratch | None = None, workspace: ScratchArena | torch.Tensor | None = None,
                 projection_workspace: ScratchArena | torch.Tensor | None = None, prefill: bool = False,
                 num_valid_tokens: torch.Tensor | None = None, reserve_sms: int = 0,
                 shard_source: torch.Tensor | None = None, allow_row_shard_a4: bool = False,
                 local_shared_scratch: SharedExpertScratch | None = None,
                 shared_encoding=None, dense_activation_mode: str = "auto"):
        num_experts, hidden_size = weights.experts.num_experts, weights.experts.hidden_size
        if (num_experts, hidden_size) not in ((512, 2560), (256, 2048)):
            raise ValueError("Qwen MoE requires all 512 experts (hidden 2560) or all 256 experts (hidden 2048)")
        top_k = 10 if num_experts == 512 else 8
        if tuple(weights.router.shape) != (num_experts, hidden_size):
            raise ValueError(f"Qwen router weight must have geometry [{num_experts}, {hidden_size}]")
        if source.ndim != 2 or source.shape[1] != hidden_size or source.dtype != torch.bfloat16:
            raise ValueError(f"Qwen MoE source must be BF16 [tokens, {hidden_size}]")
        self.hidden_size = hidden_size
        self.top_k = top_k
        self.source = source
        scratch = (
            QwenMoeScratch.allocate(
                source.shape[0], source.device, intermediate=weights.experts.intermediate_size,
                hidden_size=hidden_size, num_experts=num_experts, top_k=top_k,
                pack_router_and_gate=getattr(weights, "router_and_gate", None) is not None,
            )
            if scratch is None else scratch.rows(source.shape[0])
        )
        for tensor, width in ((scratch.router_logits, num_experts), (scratch.routed_output, hidden_size), (scratch.output, hidden_size)):
            if tensor.shape != (source.shape[0], width) or tensor.dtype != torch.bfloat16 or tensor.device != source.device or not tensor.is_contiguous():
                raise ValueError("MoE scratch geometry, BF16 dtype and device must match source")
        self.scratch = scratch
        self.router_logits, self.router = scratch.router_logits, scratch.router
        self.routed_output, self.output = scratch.routed_output, scratch.output
        route_in = source if shard_source is None else shard_source
        if (route_in.ndim != 2 or route_in.shape[1] != hidden_size or route_in.dtype != torch.bfloat16
                or route_in.device != source.device or not route_in.is_contiguous()
                or not 0 < route_in.shape[0] <= source.shape[0]):
            raise ValueError(f"Qwen MoE shard source must be contiguous BF16 [<=tokens, {hidden_size}]")
        route_tokens = route_in.shape[0]
        self.num_experts = num_experts
        router_and_gate = getattr(weights, "router_and_gate", None)
        self._packed_router_gate = (
            router_and_gate is not None
            and tuple(router_and_gate.shape) == (num_experts + 16, hidden_size)
        )
        if self._packed_router_gate:
            if scratch.combined_router_logits is not None:
                combined = scratch.combined_router_logits
                if (
                    combined.ndim != 2
                    or combined.shape[0] < route_tokens
                    or combined.shape[1] != num_experts + 16
                    or combined.dtype != torch.bfloat16
                    or combined.device != source.device
                    or not combined.is_contiguous()
                ):
                    raise ValueError(
                        f"MoE combined_router_logits scratch must be contiguous BF16 "
                        f"[>={route_tokens}, {num_experts + 16}] on {source.device}"
                    )
                combined_logits = combined[:route_tokens]
            else:
                combined_logits = torch.zeros(
                    (route_tokens, num_experts + 16), dtype=torch.bfloat16, device=source.device
                )
            self.router_projection = UnquantizedProjection(route_in, weights.router_and_gate, combined_logits,
                session=session, name=f"{name}.router_and_gate")
            routing_logits = combined_logits[:, :num_experts]
            self.router_logits = routing_logits
        else:
            self.router_projection = UnquantizedProjection(route_in, weights.router, self.router_logits[:route_tokens],
                session=session, name=f"{name}.router")
            routing_logits = self.router_logits[:route_tokens]
        self.routing = PreparedRouter(routing_logits, self.router.rows(route_tokens),
            session=session, name=f"{name}.route_topk", num_valid_tokens=num_valid_tokens)
        self.shared = PreparedSharedExpert(source, weights.shared, session=session, name=f"{name}.shared",
            scratch=scratch.shared, projection_workspace=projection_workspace, gate_source=shard_source,
            encoded=None if dense_activation_mode == "a16" else shared_encoding,
            include_gate=not self._packed_router_gate, dense_activation_mode=dense_activation_mode)
        use_a4_prefill = bool(prefill and weights.experts_a4_prefill)
        a4_prefill_terms = weights.experts_a4_prefill_terms if use_a4_prefill else None
        self.experts = PreparedRoutedExperts(source, weights.experts, self.router.ids,
            self.router.weights, self.routed_output, session=session, name=f"{name}.experts", workspace=workspace,
            router_plan=self.routing.plan, a4_prefill=use_a4_prefill,
            a4_prefill_terms=a4_prefill_terms, reserve_sms=reserve_sms)
        tokens = int(source.shape[0])
        self.supports_row_shard_a4 = bool(
            allow_row_shard_a4
            and prefill
            and weights.shared_replicated is not None
            and route_tokens < tokens
            and getattr(self.experts, "supports_a4_prequant", False)
        )
        self.local_shared = (
            PreparedSharedExpert(
                route_in,
                weights.shared_replicated,
                session=session,
                name=f"{name}.local_shared",
                scratch=local_shared_scratch,
                projection_workspace=projection_workspace,
                include_gate=not self._packed_router_gate,
                dense_activation_mode=dense_activation_mode,
            )
            if self.supports_row_shard_a4
            else None
        )
        if self.supports_row_shard_a4:
            def verify_prequant_a4():
                from b12x.moe.fused_moe import supports_prequant_a4

                if not supports_prequant_a4(self.experts.plan, tokens):
                    raise RuntimeError(
                        f"{name}: row-sharded A4 prefill prepared without prequant A4 expert support"
                    )

            register_finalizer(session, verify_prequant_a4)
        self._tokens = tokens
        self._device = source.device
        self._prefill = bool(prefill)
        self._has_num_valid_tokens = num_valid_tokens is not None
        self._overlap_owner = None
        self._schedule_eligible = False
        self._schedule_handle = None
        self.shared_expert_schedule = SHARED_EXPERT_SCHEDULE_SERIAL
        self.concurrent_shared = None
        if (shard_source is None and shared_encoding is None and tokens <= 256
                and isinstance(workspace, ScratchArena)
                and workspace is projection_workspace and workspace.overlap):
            self._overlap_owner = ConcurrentSharedExpert(self.shared,
                parallel_plans=(self.router_projection.plan, self.routing.plan, self.experts.plan),
                gate_projection=self.shared.gate_projection, session=session, workspace=workspace)
            self.concurrent_shared = self._overlap_owner
            self._schedule_eligible = not any(
                getattr(owner, "_is_offloaded_layer_scales", False)
                or getattr(owner, "_is_tiered_routed_experts", False)
                for owner in (weights.experts, self.experts)
            )
            sh_intermediate = int(scratch.shared.intermediate.shape[-1])

            def finalize_overlap():
                # The routed binding exists after plan selection and before functional cleanup.
                default_defer = (
                    tokens <= 2
                    and getattr(self.experts.binding, "implementation", None) == "micro"
                    and getattr(self.experts.binding, "nvfp4_decode_tc_launches", None) is None
                    and not getattr(self.experts, "_use_direct_pool_decode", False)
                )
                default_schedule = default_shared_expert_schedule(overlap=True, defer_launch=default_defer)
                self._overlap_owner.set_schedule(default_schedule)
                self.shared_expert_schedule = default_schedule
                # TP scratch reconciliation can repeat arena finalizers for the same plans.
                if (self._schedule_handle is not None or not self._schedule_eligible
                        or not session_autotune_enabled(session)):
                    return
                key = make_shared_expert_schedule_key(
                    hidden=self.hidden_size,
                    sh_intermediate=sh_intermediate,
                    rows=tokens,
                    device=self._device,
                    routed_signature={
                        "recipe": "qwen38",
                        "cls": "PreparedQwenMoe",
                        "num_experts": self.num_experts,
                        "top_k": self.top_k,
                        "routed_intermediate": int(weights.experts.intermediate_size),
                        "prefill": self._prefill,
                        "a4_prefill": use_a4_prefill,
                        "a4_prefill_terms": a4_prefill_terms,
                        "reserve_sms": int(reserve_sms),
                        "has_num_valid_tokens": self._has_num_valid_tokens,
                        "packed_router_gate": self._packed_router_gate,
                        "reduces_into_shared": bool(getattr(self.experts, "reduces_into_shared", False)),
                        "default_defer": default_defer,
                        "dense_activation_mode": dense_activation_mode,
                        "experts_format": weight_format_signature(weights.experts),
                        "shared_gate_up_format": weight_format_signature(weights.shared.gate_up),
                        "shared_down_format": weight_format_signature(weights.shared.down),
                        "router_dtype": str(weights.router.dtype),
                        "gate_dtype": str(weights.shared.gate.dtype),
                    },
                )
                self._schedule_handle = register_shared_expert_schedule_target(
                    session, key=key, default_schedule=default_schedule,
                    make_trial=self._build_schedule_trial,
                    apply_schedule=self.apply_shared_expert_schedule,
                    plan_signature=self._schedule_plan_digest,
                )

            register_finalizer(session, finalize_overlap, workspace=workspace)

    def functional(self, *, session):
        self.router_projection.functional(session=session)
        self.routing.functional(session=session)
        self.experts.functional(session=session)
        if self.concurrent_shared is None:
            self.shared.functional(session=session)
        else:
            self.concurrent_shared.functional(session=session)
        if self.local_shared is not None:
            self.local_shared.functional(session=session)
        self.source = self.scratch = self.router_logits = self.router = None
        self.routed_output = self.output = None
        return self

    def apply_shared_expert_schedule(self, schedule: str) -> None:
        """Bind the selected schedule before compiling serving forwards."""
        bind_shared_expert_schedule(self, schedule)

    def _schedule_plans(self) -> tuple[tuple[str, object], ...]:
        gate = self.shared.gate_projection
        return collect_shared_expert_schedule_plans(
            router_projection=self.router_projection,
            router_role="routing",
            router=self.routing,
            experts=self.experts,
            shared=self.shared,
            extra_projections=(("shared_gate", gate),) if gate is not None else (),
        )

    def _schedule_plan_digest(self) -> str:
        return child_plans_digest(self._schedule_plans())

    def _build_schedule_trial(self) -> SharedExpertScheduleTrial:
        return build_moe_schedule_trial(
            self, tokens=self._tokens, hidden=self.hidden_size, device=self._device,
            plans=self._schedule_plans(), has_num_valid_tokens=self._has_num_valid_tokens,
            signature_kind="prefill" if self._prefill else "decode",
        )

    def _run_schedule(self, source, *, schedule: str, num_valid_tokens=None):
        """Run a candidate without changing the schedule bound to the serving forward."""
        return self._functional(
            source, schedule=schedule,
            num_valid_tokens=num_valid_tokens if self._has_num_valid_tokens else None,
        )

    def _project_router_logits(
        self,
        source: torch.Tensor,
        *,
        include_shared_gate: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        if self._packed_router_gate:
            combined = self.router_projection(source)
            logits = combined[:, :self.num_experts]
            gate = (
                combined[:, self.num_experts:self.num_experts + 1]
                if include_shared_gate
                else None
            )
            return logits, gate
        return self.router_projection(source), None

    def route_shard_runtime(
        self,
        shard_source: torch.Tensor,
        *,
        include_shared_gate: bool = True,
        num_valid_tokens: torch.Tensor | None = None,
    ):
        logits, gate = self._project_router_logits(shard_source, include_shared_gate=include_shared_gate)
        routes = (
            self.routing(logits)
            if num_valid_tokens is None
            else self.routing(logits, num_valid_tokens=num_valid_tokens)
        )
        if not self._packed_router_gate and include_shared_gate:
            gate = self.shared.gate_projection(shard_source)
        return routes.ids, routes.weights, gate

    def a4_quant_shard_runtime(self, source: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Quantize a row-sharded BF16 token slice into A4-packed (x_q, x_sf)."""
        return self.experts.a4_quant_shard(source)

    def local_shared_runtime(
        self,
        source: torch.Tensor,
        *,
        gate: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Run the replicated full-width shared expert on a row-sharded token slice."""
        if self.local_shared is None:
            raise RuntimeError("local_shared_runtime requires prepared replicated shared expert")
        if gate is not None:
            projected = self.local_shared.project_mlp_runtime(source)
            return self.local_shared.finish_runtime(projected, gate)
        projected, gate = self.local_shared.project_runtime(source)
        return self.local_shared.finish_runtime(projected, gate)

    def run_gathered_a4_runtime(
        self,
        x_q: torch.Tensor,
        x_sf: torch.Tensor,
        route_ids: torch.Tensor,
        route_weights: torch.Tensor,
    ) -> torch.Tensor:
        """Execute routed experts from gathered A4-packed (x_q, x_sf) and routes (no shared expert)."""
        return self.experts.call_a4_prequant(x_q, x_sf, route_ids, route_weights)

    def run_gathered_runtime(self, source: torch.Tensor, route_ids: torch.Tensor,
                             route_weights: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        projected = self.shared.project_mlp_runtime(source)
        if getattr(self.experts, "reduces_into_shared", False):
            staged = self.experts.stage_rows(source, route_ids, route_weights)
            shared = self.shared.finish_runtime(projected, gate)
            return self.experts.reduce(shared, staged=staged)
        routed = self.experts(source, route_ids, route_weights)
        return self.shared.finish_runtime(projected, gate, routed)

    def parts_runtime(
        self,
        source: torch.Tensor,
        *,
        num_valid_tokens: torch.Tensor | None = None,
        pending_pred_out: list | None = None,
        shared_encoded_bases=None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return ``(routed, shared_projected, shared_gate)`` before gated addition."""
        if getattr(self.experts, "reduces_into_shared", False):
            raise ValueError("parts_runtime requires separate routed and shared expert outputs")
        return self._functional(
            source, num_valid_tokens=num_valid_tokens, pending_pred_out=pending_pred_out,
            shared_encoded_bases=shared_encoded_bases, return_parts=True,
        )

    def _functional(self, source, *, num_valid_tokens=None, combine_output=True, pending_pred_out=None,
                    shared_encoded_bases=None, return_parts=False, schedule=None):
        overlap = self.concurrent_shared
        launch = {}
        if schedule is not None:
            order = schedule_launch_order(schedule)
            if order is None:
                overlap = None
            else:
                overlap = self._overlap_owner
                if overlap is None:
                    raise ValueError(f"cannot run shared-expert schedule {schedule!r} without an overlap owner")
                launch = {"launch_order": order}

        projected = gate = pending = None
        if overlap is None:
            if self._packed_router_gate:
                projected = (
                    self.shared.project_mlp_runtime(source)
                    if shared_encoded_bases is None
                    else self.shared.project_mlp_runtime(source, encoded_bases=shared_encoded_bases)
                )
            else:
                projected, gate = (
                    self.shared.project_runtime(source)
                    if shared_encoded_bases is None
                    else self.shared.project_runtime(source, encoded_bases=shared_encoded_bases)
                )
        else:
            pending = overlap.start(source, **launch)
        logits, packed_gate = self._project_router_logits(source)
        if self._packed_router_gate:
            gate = packed_gate
        valid = {} if num_valid_tokens is None else {"num_valid_tokens": num_valid_tokens}
        routes = self.routing(logits, **valid)
        staged = None
        if getattr(self.experts, "reduces_into_shared", False):
            staged = self.experts.stage_rows(source, routes.ids, routes.weights)
            routed = staged.rows
        elif pending_pred_out is not None and getattr(self.experts, "_supports_defer_join", False):
            routed, pending_pred_out[0] = self.experts(
                source, routes.ids, routes.weights, defer_join=True, **valid,
            )
        else:
            routed = self.experts(source, routes.ids, routes.weights, **valid)
        if pending is not None:
            projected = overlap.finish(pending, routed, **launch)
            if not self._packed_router_gate:
                gate = pending.gate
        if staged is not None:
            shared = self.shared.finish_runtime(projected, gate)
            return self.experts.reduce(shared, staged=staged)
        if return_parts:
            return routed, projected, gate
        if not combine_output:
            return routed, self.shared.finish_runtime(projected, gate)
        return self.shared.finish_runtime(projected, gate, routed)

    def __call__(self, source: torch.Tensor, *, num_valid_tokens=None, combine_output=True, pending_pred_out=None, shared_encoded_bases=None) -> torch.Tensor:
        return self._functional(
            source, num_valid_tokens=num_valid_tokens, combine_output=combine_output,
            pending_pred_out=pending_pred_out, shared_encoded_bases=shared_encoded_bases,
        )
