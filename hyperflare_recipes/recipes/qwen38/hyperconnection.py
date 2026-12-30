# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Prepared Qwen hyperconnection mixing and residual injection."""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial

import torch
from b12x.norm.hyperconnection import api as hc
from b12x.preparation import FrozenMapping, Plan, PreparationSession, PreparedCall

from hyperflare_recipes.components.hyperconnection_combine import (
    CombineNormBenchmarkInputs,
    CombineNormQuery,
    TiledCombineDownBenchmarkInputs,
    TiledCombineDownQuery,
    _combine_norm_default_tactic,
    _combine_norm_scratch_bytes,
    _device_identity_for_combine,
    _tiled_combine_down_default_tactic,
    _tiled_combine_down_scratch_bytes,
    launch_combine_norm,
    launch_combine_norm_plan,
    launch_combine_only_mlp,
    launch_embed_broadcast_down_weff,
    launch_tiled_combine_down,
    launch_tiled_combine_down_no_norm,
    launch_tiled_combine_down_plan,
    plan_combine_norm,
    plan_tiled_combine_down,
    supports_tiled_combine_down,
    supports_triton_combine_norm,
    supports_tunable_combine_norm,
    warmup_combine_norm,
    warmup_combine_only_mlp,
    warmup_embed_broadcast_down_weff,
    warmup_tiled_combine_down,
    warmup_tiled_combine_down_no_norm,
)
from hyperflare_recipes.components.hyperconnection_decode_pdl import (
    DecodeCombineMixPdlBenchmarkInputs,
    launch_decode_combine_mix_pdl,
    launch_decode_combine_mix_pdl_plan,
    make_decode_combine_mix_pdl_query,
    plan_decode_combine_mix_pdl,
    prepare_decode_combine_mix_pdl_call,
    supports_decode_combine_mix_pdl,
    warmup_decode_combine_mix_pdl,
)
from hyperflare_recipes.components.hyperconnection_gate import PreparedHyperconnectionGate, PreparedShardedHyperconnectionGate
from hyperflare_recipes.components.linear import UnquantizedProjection
from hyperflare_recipes.fixtures import hyperconnection as hc_fixtures
from ignition.preparation.tuning import benchmark_resource, declare, register_finalizer
from ignition.preparation.persistent import persistent_copy, persistent_zeros


def hyperconnection_extents(shard, sharded: bool, *, full_lowrank: int = 320):
    """Partition the lowrank axis while retaining normalization and injection weights."""
    if not sharded:
        return {}
    if shard.world_size < 2:
        raise ValueError("hyperconnection sharding requires tensor parallelism")
    lowrank = slice(*shard.partition(full_lowrank, alignment=16))
    return {"input_mix_weight_down.weight": lowrank,
            "input_mix_weight_up.weight": (slice(None), lowrank)}


def normalization_gain(module):
    """Retain one FP32 gain for every prepared use of an immutable mixer."""
    gain = getattr(module, "_flare_norm_gain", None)
    if gain is None:
        gain = persistent_copy((1.0 + module.hc_norm.weight.detach().float()).contiguous())
        module._flare_norm_gain = gain
    return gain


def packed_down_projection(module: torch.nn.Module) -> torch.Tensor:
    if module.block_inject_weight is None:
        return module.input_mix_weight_down.weight
    packed = getattr(module, "packed_down_injection", None)
    if packed is None:
        down = module.input_mix_weight_down.weight
        injection = module.block_inject_weight.weight
        rows = down.shape[0] + injection.shape[0]
        packed = persistent_zeros(((rows + 15) // 16 * 16, down.shape[1]), dtype=down.dtype, device=down.device)
        with torch.no_grad():
            packed[:down.shape[0]].copy_(down)
            packed[down.shape[0]:rows].copy_(injection)
        module.input_mix_weight_down.weight = torch.nn.Parameter(packed[:down.shape[0]], requires_grad=False)
        module.block_inject_weight.weight = torch.nn.Parameter(packed[down.shape[0]:rows], requires_grad=False)
        module.register_buffer("packed_down_injection", packed, persistent=False)
    return packed


def supports_sm121_hc_mxfp8_layer01(
    tokens: int,
    hidden_size: int,
    lowrank: int,
    device: torch.device,
) -> bool:
    """Return True when Layer 0/1 SM121 HC-MXFP8 fusion geometry matches measured win bounds."""
    from hyperflare_recipes.components.hyperconnection_gate import _is_sm121

    if not _is_sm121(device) or tokens % 128 != 0:
        return False
    if (hidden_size, lowrank) == (2048, 256):
        return tokens >= 512
    if (hidden_size, lowrank) == (2560, 320):
        return tokens >= 2048
    return False


def embed_down_weff(module: torch.nn.Module) -> torch.Tensor:
    """Retain one persistent BF16 folded [lowrank + 4, H] W_eff per immutable layer-0 mixer."""
    gain = normalization_gain(module)
    down_weight = packed_down_projection(module)
    device = gain.device
    cached = getattr(module, "_flare_embed_down_weff", None)
    if cached is None or cached.device != device:
        hidden_size = module.hidden_size
        lowrank = int(module.input_mix_weight_down.weight.shape[0])
        down_rows = lowrank + 4
        weff = (
            down_weight[:down_rows].float().view(down_rows, 4, hidden_size)
            * gain.view(1, 4, hidden_size)
        ).sum(dim=1).to(torch.bfloat16).contiguous()
        cached = persistent_copy(weff)
        module._flare_embed_down_weff = cached
    return cached


@dataclass(frozen=True)
class HyperconnectionScratch:
    """Shared activations and transient storage for serialized mixers.

    Gate workspace holds local partial logits for sharded mixers and private
    scratch for fused replicated mixers. Reduced logits have separate storage.
    """

    normalized: torch.Tensor
    projected_down: torch.Tensor
    bottleneck: torch.Tensor
    gate_workspace: torch.Tensor
    injection_logits: torch.Tensor
    block_input: torch.Tensor
    down_and_injection: torch.Tensor
    gate_logits: torch.Tensor | None = None

    @classmethod
    def allocate(cls, tokens: int, device: torch.device, *, projected=None,
                 block_input=None, lowrank: int = 320, hidden_size: int = 2560,
                 full_lowrank: int | None = None, buffers=None) -> HyperconnectionScratch:
        if tokens <= 0:
            raise ValueError("hyperconnection token capacity must be positive")
        if hidden_size not in (2048, 2560):
            raise ValueError("Qwen hyperconnection hidden_size must be 2048 or 2560")
        if full_lowrank is None:
            full_lowrank = 320 if hidden_size == 2560 else 256
        valid_lowranks = tuple(full_lowrank // ws for ws in (4, 2, 1))
        if lowrank not in valid_lowranks:
            raise ValueError(f"Qwen hyperconnection lowrank must be in {valid_lowranks}")
        residual_width = 4 * hidden_size
        def zeros(width):
            if buffers is not None:
                return buffers.zeros((tokens, width), torch.bfloat16)
            return torch.zeros((tokens, width), device=device, dtype=torch.bfloat16)
        normalized = zeros(residual_width)
        projected = zeros((lowrank + 4 + 15) // 16 * 16) if projected is None else projected
        bottleneck, gate_workspace = zeros(lowrank), zeros(residual_width)
        block_input = zeros(hidden_size) if block_input is None else block_input
        return cls(normalized, projected[:, :lowrank], bottleneck, gate_workspace,
                   projected[:, lowrank:lowrank + 4], block_input, projected,
                   zeros(residual_width) if lowrank < full_lowrank else None)

    def rows(self, tokens: int) -> HyperconnectionScratch:
        if not 0 < tokens <= self.normalized.shape[0]:
            raise ValueError("hyperconnection rows exceed scratch capacity")
        return HyperconnectionScratch(*(None if (value := getattr(self, field)) is None else value[:tokens]
                                       for field in self.__dataclass_fields__))

    def priming_arguments(self, source: torch.Tensor, norm_gain: torch.Tensor):
        """Borrow a zero-initialized source kept unchanged until preparation ends."""
        if (source.shape != self.normalized.shape or source.stride() != self.normalized.stride()
                or source.dtype != torch.bfloat16 or source.device != self.normalized.device
                or not source.is_contiguous()):
            raise ValueError("hyperconnection priming source must match normalized shape, stride, dtype and device")
        start, end = source.data_ptr(), source.data_ptr() + source.nbytes
        def overlaps(tensor):
            if tensor is None:
                return False
            extent = (1 + sum((n - 1) * stride for n, stride in zip(tensor.shape, tensor.stride()))) * tensor.element_size()
            return tensor.numel() > 0 and start < tensor.data_ptr() + extent and tensor.data_ptr() < end
        if any(overlaps(getattr(self, field)) for field in self.__dataclass_fields__):
            raise ValueError("hyperconnection priming source requires storage separate from scratch outputs")
        return {
            "grouped_rmsnorm": (source, norm_gain, self.normalized),
            "scaled_silu": (self.projected_down, self.bottleneck),
            "combine": (source, self.block_input, self.injection_logits, self.normalized),
        }


class PreparedHyperconnection:
    """Use one shared scratch region during serialized decoder execution.

    ``mix`` returns the next block's input. Its injection logits remain live
    until ``combine``; another mixer must not overwrite the scratch in between.
    The final model mixer has no residual injection projection.
    """

    def __init__(
        self,
        module: torch.nn.Module,
        scratch: HyperconnectionScratch,
        *,
        priming_state: torch.Tensor,
        session: PreparationSession,
        name: str,
        runtime=None,
        coordinator=None,
        allow_triton_gate: bool = False,
        emit_mxfp8: bool = False,
        mxfp8_pack_bf16_cols: int = 0,
        emit_bf16_with_mxfp8: bool = False,
        mxfp8_output_mode: str | None = None,
        emit_mxfp8_scale_rows: bool = True,
    ) -> None:
        if module.hc_count != 4 or module.hidden_size not in (2048, 2560):
            raise ValueError("Qwen hyperconnection requires four streams of width 2048 or 2560")
        self._module = module
        self.hidden_size = module.hidden_size
        self.residual_width = 4 * self.hidden_size
        self.full_lowrank = 320 if self.hidden_size == 2560 else 256
        self.scratch = scratch
        self.eps = module.hc_norm.eps
        self.norm_gain = normalization_gain(module)
        device = scratch.normalized.device
        if self.norm_gain.device != device or device.type != "cuda":
            raise ValueError("hyperconnection weights and scratch must share a CUDA device")
        if tuple(self.norm_gain.shape) != (self.residual_width,):
            raise ValueError(f"hyperconnection norm weight must have {self.residual_width} elements")
        self.tokens = scratch.normalized.shape[0]
        self.lowrank = module.input_mix_weight_down.weight.shape[0]
        if scratch.bottleneck.shape[1] != self.lowrank:
            raise ValueError("hyperconnection weights and scratch have different lowrank widths")
        sharded = self.lowrank < self.full_lowrank
        if sharded and (runtime is None or self.lowrank * runtime.world_size != self.full_lowrank):
            raise ValueError("sharded hyperconnections require a matching TP collective")
        if sharded != (scratch.gate_logits is not None):
            raise ValueError("sharded hyperconnections require separate reduced-logit storage")
        if emit_mxfp8 and sharded:
            raise ValueError("sharded hyperconnections do not support MXFP8-packed gate output")
        self.emit_mxfp8 = bool(emit_mxfp8)
        caps = hc.Caps(device=device, max_tokens=self.tokens, hidden_size=self.hidden_size, streams=4, lowrank=self.lowrank)
        self.plans = {}
        self.bindings = {}
        priming_arguments = scratch.priming_arguments(priming_state, self.norm_gain)
        invocations = {
            "grouped_rmsnorm": {"eps": self.eps, "zero_centered": False, "weight_dtype": "float32"},
            "scaled_silu": {},
        }
        if module.block_inject_weight is not None:
            invocations["combine"] = {"output_mode": "provided"}
        for operation, options in invocations.items():
            plan = hc.plan(caps, invocation=FrozenMapping({"operation": operation, **options}))
            arguments = priming_arguments[operation]
            kwargs = {"eps": self.eps} if operation == "grouped_rmsnorm" else {}
            declare(session, (plan.request(
                name=f"{name}.{operation}",
                prepare_call=lambda state, args=arguments, kw=kwargs: PreparedCall(run=lambda: state.launch(*args, **kw)),
                benchmark_call=partial(hc_fixtures.benchmark_call, operation=operation,
                                       arguments=arguments, kwargs=kwargs),
            ),))
            self.plans[operation] = plan
            if operation == "combine":
                continue

            def finalize(op=operation, selected_plan=plan):
                self.bindings[op] = hc.bind(selected_plan, tokens=self.tokens,
                    normalized=scratch.normalized, bottleneck=scratch.bottleneck, block_input=scratch.block_input)

            register_finalizer(session, finalize)

        self.injection = None if module.block_inject_weight is None else scratch.injection_logits
        down_output = scratch.projected_down if self.injection is None else scratch.down_and_injection
        self.down = UnquantizedProjection(scratch.normalized, packed_down_projection(module),
            down_output, session=session, name=f"{name}.down")
        if sharded:
            self.gate = PreparedShardedHyperconnectionGate(scratch.bottleneck, module.input_mix_weight_up.weight,
                scratch.normalized, scratch.block_input, scratch.gate_workspace, scratch.gate_logits,
                runtime=runtime, coordinator=coordinator, session=session, name=f"{name}.gate")
        else:
            self.gate = PreparedHyperconnectionGate(scratch.bottleneck, module.input_mix_weight_up.weight,
                scratch.normalized, scratch.block_input, scratch.gate_workspace,
                session=session, name=f"{name}.gate", allow_triton_gate=allow_triton_gate,
                emit_mxfp8=self.emit_mxfp8, mxfp8_pack_bf16_cols=mxfp8_pack_bf16_cols,
                emit_bf16_with_mxfp8=emit_bf16_with_mxfp8,
                mxfp8_output_mode=mxfp8_output_mode,
                emit_mxfp8_scale_rows=emit_mxfp8_scale_rows)

    @staticmethod
    def _session_autotune_effort(session) -> str:
        if session is None:
            return "off"
        effort = getattr(session, "autotune_effort", None)
        if effort is not None:
            return str(getattr(effort, "value", effort))
        return "default" if getattr(session, "autotune", False) else "off"

    @staticmethod
    def _declare_combine_contract(
        session: PreparationSession,
        plan,
        *,
        name: str,
        entry: dict,
        default_tactic: tuple,
        prepare_run_factory,
        benchmark_call,
        on_finalize=None,
    ) -> None:
        """Register a hyperconnection combine TuningContract with owner-free priming."""
        # Priming drains before publication; never retain private benchmark fixtures as plan owners.
        declare(
            session,
            (
                plan.request(
                    name=name,
                    prepare_call=lambda state: PreparedCall(run=prepare_run_factory(state), owners=()),
                    benchmark_call=benchmark_call,
                ),
            ),
        )

        def finalize() -> None:
            prepared = getattr(plan, "prepared", None)
            tactic = default_tactic if prepared is None else prepared.selection.config.tactic
            entry["tactic"] = tactic
            entry["scratch_layout"] = tuple(
                (tuple(spec.shape), spec.dtype) for spec in plan.scratch_specs()
            )
            if on_finalize is not None:
                on_finalize(tactic)

        register_finalizer(session, finalize)

    def prepare_combine_norm(self, following: PreparedHyperconnection, *,
                             priming_state: torch.Tensor, session: PreparationSession | None,
                             name: str, fuse_mlp: bool = False,
                             allow_triton_combine_norm: bool = False,
                             allow_combine_mix: bool = False,
                             steer_rank: int = 0,
                             steer_oblique: bool = False) -> None:
        if self.injection is None:
            raise ValueError("the final hyperconnection mixer has no residual injection")
        self.following = following
        combine_tokens = min(self.tokens, following.tokens)
        device = self.scratch.normalized.device
        self._triton_combine_norm = None
        self._triton_combine_norm_mlp = None
        self._combine_norm_tuned = None
        self._combine_norm_mlp_tuned = None
        self._triton_tiled_combine_down = None
        self._triton_tiled_combine_down_mlp = None
        self._triton_tiled_combine_down_no_norm = None
        self._triton_tiled_combine_down_no_norm_mlp = None
        self._pdl_decode_combine_mix = None
        self._pdl_decode_combine_mix_mlp = None
        self._fused_steering_rank = 0
        eff_steer_rank = steer_rank if (not fuse_mlp and type(steer_rank) is int and steer_rank in (1, 2, 3)) else 0
        eff_steer_oblique = bool(steer_oblique) if eff_steer_rank > 0 else False
        if (
            allow_combine_mix
            and isinstance(following.gate, PreparedHyperconnectionGate)
            and supports_decode_combine_mix_pdl(
                self.tokens,
                following.tokens,
                self.hidden_size,
                following.lowrank,
                following.down.weight,
                following.gate.weight,
                device,
                has_next_injection=following.injection is not None,
            )
        ):
            pdl_args = {
                "tokens": combine_tokens,
                "hidden_size": self.hidden_size,
                "lowrank": following.lowrank,
                "has_next_injection": following.injection is not None,
                "fuse_mlp": fuse_mlp,
                "device": device,
                "steer_rank": eff_steer_rank,
                "steer_oblique": eff_steer_oblique,
            }
            if session is None:
                target = warmup_decode_combine_mix_pdl(**pdl_args, eps=following.eps)
            else:
                query = make_decode_combine_mix_pdl_query(
                    **pdl_args, autotune_effort=self._session_autotune_effort(session),
                )
                target = plan_decode_combine_mix_pdl(query, device=device, eps=following.eps)
                weights = {
                    "norm_gain": following.norm_gain,
                    "w_down": following.down.weight,
                    "w_up": following.gate.weight,
                }

                def benchmark_pdl(state):
                    inputs = benchmark_resource(
                        session, ("hc_decode_combine_mix_pdl", str(device), query),
                        lambda: DecodeCombineMixPdlBenchmarkInputs(query, device, **weights),
                    )
                    # Layers share the fixture's activations, not its projection weights.
                    return inputs.call(state, **weights)

                declare(session, (target.request(
                    name=name,
                    prepare_call=partial(
                        prepare_decode_combine_mix_pdl_call,
                        residual=priming_state[:combine_tokens],
                        block_out=self.scratch.block_input[:combine_tokens],
                        injection=self.scratch.injection_logits[:combine_tokens],
                        **weights,
                    ),
                    benchmark_call=benchmark_pdl,
                ),))
            if fuse_mlp:
                self._pdl_decode_combine_mix_mlp = target
            else:
                self._pdl_decode_combine_mix = target
                self._fused_steering_rank = eff_steer_rank
            return
        autotune_active = self._session_autotune_effort(session) != "off"
        state_arg = priming_state[:combine_tokens]
        block_arg = self.scratch.block_input[:combine_tokens]
        inj_arg = self.scratch.injection_logits[:combine_tokens]
        combined_arg = self.scratch.gate_workspace[:combine_tokens]
        normalized_arg = following.scratch.normalized[:combine_tokens]
        norm_gain = following.norm_gain

        if (
            allow_combine_mix
            and supports_tiled_combine_down(
                self.tokens,
                following.tokens,
                following.lowrank,
                following.down.weight,
                device,
                has_next_injection=following.injection is not None,
                hidden=self.hidden_size,
            )
        ):
            from hyperflare_recipes.components.hyperconnection_gate import _is_sm121

            no_norm = (
                _is_sm121(device)
                and isinstance(following.gate, PreparedHyperconnectionGate)
                and following.gate.supports_from_combined
            )
            if session is None:
                if no_norm:
                    spec = warmup_tiled_combine_down_no_norm(
                        state_arg,
                        block_arg,
                        inj_arg,
                        norm_gain,
                        following.down.weight,
                        combined_arg,
                        following.scratch.bottleneck[:combine_tokens],
                        eps=following.eps,
                        has_next_injection=following.injection is not None,
                        fuse_mlp=fuse_mlp,
                    )
                    if fuse_mlp:
                        self._triton_tiled_combine_down_no_norm_mlp = spec
                    else:
                        self._triton_tiled_combine_down_no_norm = spec
                    return
                spec = warmup_tiled_combine_down(
                    state_arg,
                    block_arg,
                    inj_arg,
                    norm_gain,
                    following.down.weight,
                    combined_arg,
                    normalized_arg,
                    following.scratch.bottleneck[:combine_tokens],
                    eps=following.eps,
                    has_next_injection=following.injection is not None,
                    fuse_mlp=fuse_mlp,
                )
                if fuse_mlp:
                    self._triton_tiled_combine_down_mlp = spec
                else:
                    self._triton_tiled_combine_down = spec
                return

            query = TiledCombineDownQuery(
                tokens=combine_tokens,
                hidden=self.hidden_size,
                lowrank=following.lowrank,
                down_rows=int(following.down.weight.shape[0]),
                streams=4,
                has_next_injection=following.injection is not None,
                fuse_mlp=bool(fuse_mlp),
                write_normalized=not no_norm,
                eps=float(following.eps),
            )
            plan = plan_tiled_combine_down(query, device=device)
            default_tactic = _tiled_combine_down_default_tactic(query, _device_identity_for_combine(device))
            entry = {
                "plan": plan,
                "query": query,
                "tactic": default_tactic,
                "scratch_layout": (),
                "write_normalized": not no_norm,
            }
            if no_norm:
                if fuse_mlp:
                    self._triton_tiled_combine_down_no_norm_mlp = entry
                else:
                    self._triton_tiled_combine_down_no_norm = entry
            else:
                if fuse_mlp:
                    self._triton_tiled_combine_down_mlp = entry
                else:
                    self._triton_tiled_combine_down = entry

            down_weight = following.down.weight
            bottleneck_arg = following.scratch.bottleneck[:combine_tokens]

            def benchmark_tiled(state):
                inputs = benchmark_resource(
                    session,
                    (
                        "hc_tiled_combine_down",
                        str(device),
                        combine_tokens,
                        self.hidden_size,
                        following.lowrank,
                        query.down_rows,
                        query.has_next_injection,
                        query.fuse_mlp,
                        query.write_normalized,
                    ),
                    lambda: TiledCombineDownBenchmarkInputs(query, device),
                )
                return inputs.call(state, norm_gain, down_weight)

            def prepare_tiled_run(state):
                def run() -> None:
                    is_pc = state.tactic[0] == "pc"
                    scratch_bytes = max(1, _tiled_combine_down_scratch_bytes(query, state.tactic))
                    scratch_buf = torch.empty((scratch_bytes,), dtype=torch.uint8, device=device)
                    aux_arg = (
                        normalized_arg
                        if query.write_normalized
                        else torch.zeros((combine_tokens, query.streams), dtype=torch.float32, device=device)
                    )
                    next_inj_arg = (
                        torch.empty((combine_tokens, query.streams), dtype=torch.bfloat16, device=device)
                        if query.has_next_injection
                        else torch.empty((1,), dtype=torch.bfloat16, device=device)
                    )
                    flags_buf = torch.zeros(
                        (int(state.tactic[4]) if is_pc else 1,),
                        dtype=torch.int32,
                        device=device,
                    )
                    shared_gate_arg = inj_arg[:, :1] if fuse_mlp else inj_arg
                    state.run(
                        state_arg,
                        block_arg,
                        block_arg,
                        shared_gate_arg,
                        inj_arg,
                        norm_gain,
                        down_weight,
                        combined_arg,
                        aux_arg,
                        bottleneck_arg,
                        next_inj_arg,
                        scratch_buf,
                        flags_buf,
                    )

                return run

            self._declare_combine_contract(
                session,
                plan,
                name=name,
                entry=entry,
                default_tactic=default_tactic,
                prepare_run_factory=prepare_tiled_run,
                benchmark_call=benchmark_tiled,
            )
            return

        if session is None:
            if allow_triton_combine_norm and supports_triton_combine_norm(
                combine_tokens, device, hidden=self.hidden_size, fuse_mlp=fuse_mlp
            ):
                spec = warmup_combine_norm(
                    state_arg,
                    block_arg,
                    inj_arg,
                    norm_gain,
                    combined_arg,
                    normalized_arg,
                    eps=following.eps,
                    fuse_mlp=fuse_mlp,
                )
                if fuse_mlp:
                    self._triton_combine_norm_mlp = spec
                else:
                    self._triton_combine_norm = spec
                return
        elif allow_triton_combine_norm and supports_tunable_combine_norm(
            combine_tokens, device, hidden=self.hidden_size
        ):
            query = CombineNormQuery(
                tokens=combine_tokens,
                hidden=self.hidden_size,
                streams=4,
                fuse_mlp=bool(fuse_mlp),
                eps=float(following.eps),
            )
            default_tactic = _combine_norm_default_tactic(query, _device_identity_for_combine(device))
            if autotune_active or default_tactic[0] == "triton":
                plan = plan_combine_norm(query, device=device)
                entry = {
                    "plan": plan,
                    "query": query,
                    "tactic": default_tactic,
                    "scratch_layout": (),
                }
                if fuse_mlp:
                    self._combine_norm_mlp_tuned = entry
                else:
                    self._combine_norm_tuned = entry
                if default_tactic[0] == "triton":
                    if fuse_mlp:
                        self._triton_combine_norm_mlp = entry
                    else:
                        self._triton_combine_norm = entry

                def benchmark_cn(state):
                    inputs = benchmark_resource(
                        session,
                        (
                            "hc_combine_norm",
                            str(device),
                            combine_tokens,
                            self.hidden_size,
                            query.fuse_mlp,
                        ),
                        lambda: CombineNormBenchmarkInputs(query, device),
                    )
                    return inputs.call(state, norm_gain)

                def prepare_cn_run(state):
                    def run() -> None:
                        scratch_bytes = max(1, _combine_norm_scratch_bytes(query, state.tactic))
                        scratch_buf = torch.empty((scratch_bytes,), dtype=torch.uint8, device=device)
                        shared_gate_arg = inj_arg[:, :1] if fuse_mlp else inj_arg
                        state.run(
                            state_arg,
                            block_arg,
                            block_arg,
                            shared_gate_arg,
                            inj_arg,
                            norm_gain,
                            combined_arg,
                            normalized_arg,
                            scratch_buf,
                            query.fuse_mlp,
                        )

                    return run

                def on_finalize_cn(tactic: tuple) -> None:
                    triton_entry = entry if tactic[0] == "triton" else None
                    if fuse_mlp:
                        self._triton_combine_norm_mlp = triton_entry
                    else:
                        self._triton_combine_norm = triton_entry

                self._declare_combine_contract(
                    session,
                    plan,
                    name=name,
                    entry=entry,
                    default_tactic=default_tactic,
                    prepare_run_factory=prepare_cn_run,
                    benchmark_call=benchmark_cn,
                    on_finalize=on_finalize_cn,
                )
                return

        caps = hc.Caps(device=device, max_tokens=combine_tokens,
                       hidden_size=self.hidden_size, streams=4, lowrank=self.lowrank)
        plan = hc.plan(caps, invocation=FrozenMapping({"operation": "combine_norm",
            "eps": following.eps, "zero_centered": False, "weight_dtype": "float32",
            "output_mode": "provided"}))
        arguments = (priming_state[:combine_tokens], self.scratch.block_input[:combine_tokens],
                     self.scratch.injection_logits[:combine_tokens],
                     following.norm_gain, self.scratch.gate_workspace[:combine_tokens],
                     following.scratch.normalized[:combine_tokens])
        kwargs = {"eps": following.eps}
        declare(session, (plan.request(name=name,
            prepare_call=lambda state: PreparedCall(run=lambda: state.launch(*arguments, **kwargs)),
            benchmark_call=partial(hc_fixtures.benchmark_call, operation="combine_norm",
                                   arguments=arguments, kwargs=kwargs)),))
        self.plans["combine_norm"] = plan

    def functional(self, *, session):
        self.has_injection = self.injection is not None
        self.down.functional(session=session)
        self.gate.functional(session=session)
        register_finalizer(session, self._finalize_functional)
        return self

    def prepare_embed_init(self) -> bool:
        """Warm up single-pass Layer 0 embedding broadcast + factored down + MXFP8 gate."""
        device = self.norm_gain.device
        if (
            not supports_sm121_hc_mxfp8_layer01(self.tokens, self.hidden_size, self.lowrank, device)
            or self.injection is None
            or not isinstance(self.gate, PreparedHyperconnectionGate)
            or not self.gate.outputs_mxfp8
            or self.down.weight.ndim != 2
            or self.down.weight.shape[0] < self.lowrank + 4
            or self.down.weight.shape[1] != 4 * self.hidden_size
            or self.down.weight.dtype != torch.bfloat16
            or not self.down.weight.is_contiguous()
        ):
            self._embed_init_spec = None
            self._embed_down_weff = None
            return False
        self._embed_down_weff = embed_down_weff(self._module)
        self._embed_init_spec = warmup_embed_broadcast_down_weff(
            self.tokens, self.hidden_size, self._embed_down_weff, eps=self.eps, device=device,
        )
        self.gate.warmup_broadcast_embed_mxfp8()
        return True

    @property
    def has_embed_init(self) -> bool:
        return getattr(self, "_embed_init_spec", None) is not None

    def mix_embed_init_runtime(self, embedding: torch.Tensor):
        residual, inv_rms, bottleneck, injection = launch_embed_broadcast_down_weff(
            embedding, self._embed_down_weff, spec=self._embed_init_spec,
        )
        mixed, encoded = self.gate.call_from_embed_mxfp8(bottleneck, embedding, inv_rms, self.norm_gain)
        return residual, mixed, encoded, injection

    def prepare_combine_only_mlp(self) -> bool:
        """Warm up fused routed + sigmoid(gate)*shared residual injection without following norm."""
        from hyperflare_recipes.components.hyperconnection_gate import _is_sm121

        device = self.norm_gain.device
        if (
            not _is_sm121(device)
            or self.tokens < 512
            or self.hidden_size % 512 != 0
            or self.injection is None
        ):
            self._combine_only_mlp_spec = None
            return False
        self._combine_only_mlp_spec = warmup_combine_only_mlp(self.tokens, self.hidden_size, device=device)
        return True

    @property
    def has_combine_only_mlp(self) -> bool:
        return getattr(self, "_combine_only_mlp_spec", None) is not None

    def combine_only_mlp_runtime(self, residual, routed, shared_projected, shared_gate, injection):
        return launch_combine_only_mlp(
            residual, routed, shared_projected, shared_gate, injection,
            spec=self._combine_only_mlp_spec,
        )

    def _finalize_functional(self):
        self.bindings.clear()
        self.scratch = self.injection = self._module = None

    def mix_runtime(self, residual, normalized=None):
        if normalized is None:
            normalized = torch.empty((self.tokens, self.residual_width), dtype=torch.bfloat16, device=residual.device)
            torch.ops.b12x.hyperconnection_grouped_rmsnorm(
                residual, self.norm_gain, normalized, float(self.eps),
                self.plans["grouped_rmsnorm"].handle, False)
        projected = self.down(normalized)
        injection = projected[:, self.lowrank:self.lowrank + 4] if self.has_injection else None
        bottleneck = torch.empty((self.tokens, self.lowrank), dtype=torch.bfloat16, device=residual.device)
        torch.ops.b12x.hyperconnection_scaled_silu(projected[:, :self.lowrank], bottleneck,
                                                  self.plans["scaled_silu"].handle)
        return self.gate(bottleneck, normalized), injection

    def enable_bf16_with_mxfp8(self) -> None:
        if not self.emit_mxfp8:
            raise ValueError("PreparedHyperconnection was not prepared with emit_mxfp8=True")
        self.gate.enable_bf16_with_mxfp8()

    def mix_runtime_mxfp8_packed(self, residual, normalized=None, *, pack_bf16_cols: int):
        if not self.emit_mxfp8:
            raise ValueError("PreparedHyperconnection was not prepared with emit_mxfp8=True")
        if normalized is None:
            normalized = torch.empty((self.tokens, self.residual_width), dtype=torch.bfloat16, device=residual.device)
            torch.ops.b12x.hyperconnection_grouped_rmsnorm(
                residual, self.norm_gain, normalized, float(self.eps),
                self.plans["grouped_rmsnorm"].handle, False)
        projected = self.down(normalized)
        injection = projected[:, self.lowrank:self.lowrank + 4] if self.has_injection else None
        bottleneck = torch.empty((self.tokens, self.lowrank), dtype=torch.bfloat16, device=residual.device)
        torch.ops.b12x.hyperconnection_scaled_silu(projected[:, :self.lowrank], bottleneck,
                                                  self.plans["scaled_silu"].handle)
        mixed, packed = self.gate.call_mxfp8_packed(
            bottleneck, normalized, pack_bf16_cols=pack_bf16_cols
        )
        return mixed, injection, packed

    def combine_runtime(self, residual, block_output, injection):
        combined = torch.empty_like(residual)
        return hc.run_combine(residual, block_output, injection, plan=self.plans["combine"], out=combined)

    def combine_norm_runtime(self, residual, block_output, injection, *,
                             out_combined=None, out_normalized=None):
        tuned_cn = getattr(self, "_combine_norm_tuned", None) or getattr(self, "_combine_norm_mlp_tuned", None)
        if tuned_cn is not None:
            return launch_combine_norm_plan(
                residual,
                block_output,
                injection,
                self.following.norm_gain,
                plan=tuned_cn["plan"],
                query=tuned_cn["query"],
                scratch_layout=tuned_cn["scratch_layout"],
                out_combined=out_combined,
                out_normalized=out_normalized,
            )
        triton_cn = getattr(self, "_triton_combine_norm", None)
        if triton_cn is not None:
            grid, options = triton_cn
            return launch_combine_norm(
                residual, block_output, injection, self.following.norm_gain,
                grid=grid, options=options,
                out_combined=out_combined, out_normalized=out_normalized,
            )
        combined = torch.empty_like(residual) if out_combined is None else out_combined
        normalized = torch.empty_like(residual) if out_normalized is None else out_normalized
        return hc.run_combine_norm(residual, block_output, injection, self.following.norm_gain,
            eps=self.following.eps, zero_centered=False, plan=self.plans["combine_norm"],
            out=(combined, normalized))

    def combine_norm_mlp_runtime(self, residual, routed, shared_projected, shared_gate, injection, *,
                                 out_combined=None, out_normalized=None):
        tuned_cn = getattr(self, "_combine_norm_mlp_tuned", None)
        if tuned_cn is not None:
            return launch_combine_norm_plan(
                residual,
                routed,
                injection,
                self.following.norm_gain,
                plan=tuned_cn["plan"],
                query=tuned_cn["query"],
                scratch_layout=tuned_cn["scratch_layout"],
                shared_projected=shared_projected,
                shared_gate=shared_gate,
                out_combined=out_combined,
                out_normalized=out_normalized,
            )
        grid, options = self._triton_combine_norm_mlp
        return launch_combine_norm(
            residual, routed, injection, self.following.norm_gain,
            grid=grid, options=options,
            shared_projected=shared_projected, shared_gate=shared_gate,
            out_combined=out_combined, out_normalized=out_normalized,
        )

    @property
    def has_combine_mix(self) -> bool:
        return (
            getattr(self, "_triton_tiled_combine_down_no_norm", None) is not None
            or getattr(self, "_triton_tiled_combine_down", None) is not None
            or getattr(self, "_pdl_decode_combine_mix", None) is not None
        )

    @property
    def has_combine_mix_mlp(self) -> bool:
        return (
            getattr(self, "_triton_tiled_combine_down_no_norm_mlp", None) is not None
            or getattr(self, "_triton_tiled_combine_down_mlp", None) is not None
            or getattr(self, "_pdl_decode_combine_mix_mlp", None) is not None
        )

    @property
    def produces_mxfp8_mix(self) -> bool:
        following = getattr(self, "following", None)
        return (
            following is not None
            and getattr(self, "_triton_tiled_combine_down_no_norm", None) is not None
            and getattr(following.gate, "outputs_mxfp8", False)
        )

    @property
    def produces_mxfp8_mix_mlp(self) -> bool:
        following = getattr(self, "following", None)
        return (
            following is not None
            and getattr(self, "_triton_tiled_combine_down_no_norm_mlp", None) is not None
            and getattr(following.gate, "outputs_mxfp8", False)
        )

    def _launch_tiled_spec(
        self,
        residual,
        block_output,
        injection,
        *,
        spec,
        no_norm: bool,
        shared_projected=None,
        shared_gate=None,
    ):
        if isinstance(spec, dict):
            return launch_tiled_combine_down_plan(
                residual,
                block_output,
                injection,
                self.following.norm_gain,
                self.following.down.weight,
                plan=spec["plan"],
                query=spec["query"],
                scratch_layout=spec["scratch_layout"],
                tactic=spec["tactic"],
                shared_projected=shared_projected,
                shared_gate=shared_gate,
            )
        launcher = launch_tiled_combine_down_no_norm if no_norm else launch_tiled_combine_down
        return launcher(
            residual,
            block_output,
            injection,
            self.following.norm_gain,
            self.following.down.weight,
            spec=spec,
            shared_projected=shared_projected,
            shared_gate=shared_gate,
        )

    def _launch_no_norm_combine_mix(
        self,
        residual,
        block_output,
        injection,
        *,
        spec,
        shared_projected=None,
        shared_gate=None,
        mxfp8: bool = False,
    ):
        combined, inv_rms, bottleneck, next_injection = self._launch_tiled_spec(
            residual,
            block_output,
            injection,
            spec=spec,
            no_norm=True,
            shared_projected=shared_projected,
            shared_gate=shared_gate,
        )
        if mxfp8:
            mixed, encoded = self.following.gate.call_from_combined_mxfp8(
                bottleneck, combined, inv_rms, self.following.norm_gain
            )
            return combined, mixed, encoded, next_injection
        mixed = self.following.gate.call_from_combined(
            bottleneck, combined, inv_rms, self.following.norm_gain
        )
        return combined, mixed, next_injection

    @property
    def has_fused_steering(self) -> bool:
        return bool(getattr(self, "_fused_steering_rank", 0))

    def _launch_pdl_combine_mix(self, target, residual, block_output, injection, **kwargs):
        args = (residual, block_output, injection, self.following.norm_gain,
                self.following.down.weight, self.following.gate.weight)
        if isinstance(target, Plan):
            return launch_decode_combine_mix_pdl_plan(*args, plan=target, **kwargs)
        return launch_decode_combine_mix_pdl(*args, spec=target, **kwargs)

    def combine_mix_runtime(self, residual, block_output, injection, *, steering_tensors=None):
        pdl_target = getattr(self, "_pdl_decode_combine_mix", None)
        if pdl_target is not None:
            sb, srb, svec, ts = (
                steering_tensors if steering_tensors is not None else (None, None, None, None)
            )
            return self._launch_pdl_combine_mix(
                pdl_target, residual, block_output, injection,
                steer_basis=sb,
                steer_read_basis=srb,
                steer_strength=svec,
                steer_token_scale=ts,
            )
        if steering_tensors is not None:
            raise ValueError("inline steering requires prepared PDL decode combine_mix")
        nn_spec = getattr(self, "_triton_tiled_combine_down_no_norm", None)
        if nn_spec is not None:
            return self._launch_no_norm_combine_mix(residual, block_output, injection, spec=nn_spec)
        combined, normalized, bottleneck, next_injection = self._launch_tiled_spec(
            residual,
            block_output,
            injection,
            spec=self._triton_tiled_combine_down,
            no_norm=False,
        )
        return combined, self.following.gate(bottleneck, normalized), next_injection

    def combine_mix_mxfp8_runtime(self, residual, block_output, injection):
        spec = getattr(self, "_triton_tiled_combine_down_no_norm", None)
        if spec is None:
            raise RuntimeError("combine_mix_mxfp8_runtime requires prepared no-norm tiled combine-down")
        return self._launch_no_norm_combine_mix(
            residual,
            block_output,
            injection,
            spec=spec,
            mxfp8=True,
        )

    def combine_mix_mlp_runtime(self, residual, routed, shared_projected, shared_gate, injection):
        pdl_target = getattr(self, "_pdl_decode_combine_mix_mlp", None)
        if pdl_target is not None:
            return self._launch_pdl_combine_mix(
                pdl_target, residual, routed, injection,
                shared_projected=shared_projected,
                shared_gate=shared_gate,
            )
        nn_spec = getattr(self, "_triton_tiled_combine_down_no_norm_mlp", None)
        if nn_spec is not None:
            return self._launch_no_norm_combine_mix(
                residual,
                routed,
                injection,
                spec=nn_spec,
                shared_projected=shared_projected,
                shared_gate=shared_gate,
            )
        combined, normalized, bottleneck, next_injection = self._launch_tiled_spec(
            residual,
            routed,
            injection,
            spec=self._triton_tiled_combine_down_mlp,
            no_norm=False,
            shared_projected=shared_projected,
            shared_gate=shared_gate,
        )
        return combined, self.following.gate(bottleneck, normalized), next_injection

    def combine_mix_mlp_mxfp8_runtime(self, residual, routed, shared_projected, shared_gate, injection):
        spec = getattr(self, "_triton_tiled_combine_down_no_norm_mlp", None)
        if spec is None:
            raise RuntimeError("combine_mix_mlp_mxfp8_runtime requires prepared no-norm tiled MLP combine-down")
        return self._launch_no_norm_combine_mix(
            residual,
            routed,
            injection,
            spec=spec,
            shared_projected=shared_projected,
            shared_gate=shared_gate,
            mxfp8=True,
        )
