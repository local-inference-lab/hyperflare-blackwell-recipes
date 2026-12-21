# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Capture shared-expert MLPs beside routing and routed-expert execution."""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial

import torch

from hyperflare_recipes.components.collectives import order_barrier
from hyperflare_recipes.components.dense_epilogues import (
    PreparedFusedSwiGLUDown,
    _align_streamk_nbytes,
    allocate_mxfp8_activation_bases,
    is_fused_swiglu_down_plan,
    mxfp8_bases_from_byte_buffer,
    run_fused_swiglu_down,
    supports_swiglu_quant_mtail_127,
)
from hyperflare_recipes.components.linear import (
    QuantizedProjection,
    ensure_persistent_flags,
    pack_persistent_flags,
)
from ignition.preparation.scratch import ScratchArena
from ignition.preparation.tuning import register_finalizer


def _fused_swiglu_down_scratch_layout(projection) -> tuple[int, int]:
    """Return ``(bases_nbytes, streamk_nbytes)`` for a prepared fused SwiGLU-down projection."""
    return PreparedFusedSwiGLUDown.scratch_layout_of(projection)


def _carve_streamk_workspace(
    workspace: torch.Tensor, offset: int, nbytes: int
) -> torch.Tensor | None:
    """Slice disjoint float32 Stream-K scratch at ``[offset, offset + aligned_nbytes)``."""
    aligned_nbytes = _align_streamk_nbytes(nbytes)
    if aligned_nbytes <= 0:
        return None
    if offset < 0 or offset % 4 != 0:
        raise ValueError(f"Stream-K workspace offset must be a non-negative multiple of 4, got {offset}")
    if workspace.nbytes < offset + aligned_nbytes:
        raise ValueError(
            f"shared-expert workspace ({workspace.nbytes} B) is smaller than "
            f"bases ({offset} B) + Stream-K scratch ({aligned_nbytes} B)"
        )
    return workspace.narrow(0, offset, aligned_nbytes).view(torch.float32)


def _run_shared_expert(
    source,
    weights,
    scales,
    gains,
    activation_scales,
    scale_kinds,
    outputs,
    workspace,
    plans,
    activation,
    limit,
    round_silu,
    auxiliary,
    encoded,
    encoding_offsets,
    quantizers,
    external_encoded=(),
    streamk_offset: int = 0,
    streamk_nbytes: int = 0,
    swiglu_alpha: float = 1.0,
    swiglu_beta: float = 0.0,
    flags=(),
    flag_indices=None,
    phase: int = 0,
):
    from hyperflare_recipes.components.sm103_projection import bf16_out, packed_out_workspace

    def project(value, index, output):
        bases = encoded[encoding_offsets[index] : encoding_offsets[index + 1]]
        step_flags = None if not flag_indices or flag_indices[index] < 0 else flags[flag_indices[index]]
        if index == 0 and external_encoded and not quantizers[0]:
            from b12x import gemm
            from b12x.preparation.types import plan_from_handle

            if len(external_encoded) < 3:
                raise ValueError(
                    "shared-expert external_encoded must provide (values, scale_rows, scale_mma) "
                    f"tensors, got {len(external_encoded)}"
                )
            a_values = external_encoded[0]
            if not a_values.is_contiguous() and not getattr(gemm, "MXFP8_MM_BASES_SUPPORTS_STRIDED_A", False):
                if not bases:
                    raise ValueError(
                        "strided external MXFP8 activation requires a contiguous staging buffer in encoded"
                    )
                bases[0].view(torch.uint8).copy_(a_values.view(torch.uint8))
                a_values = bases[0]
            gemm.mxfp8_mm_bases(
                a_values,
                external_encoded[2],
                weights[index],
                scales[index],
                output,
                workspace,
                plan=plan_from_handle(plans[index]),
            )
            return
        if quantizers[index]:
            from b12x import gemm
            from b12x.preparation.types import plan_from_handle
            from b12x.quantization import mxfp8

            mxfp8.quantize_dense_rows(value, *bases, plan=plan_from_handle(quantizers[index]))
            gemm.mxfp8_mm_bases(
                bases[0],
                bases[2],
                weights[index],
                scales[index],
                output,
                workspace,
                plan=plan_from_handle(plans[index]),
            )
            return
        if scales[index] is None:
            from b12x.preparation.types import plan_from_handle
            from flashinfer.gemm.gemm_base import DEFAULT_WORKSPACE_SIZE
            from hyperflare_recipes.components.sm103_projection import DENSE_COMPONENT, _dense_out_workspace

            if (
                plan_from_handle(plans[index]).component_id == DENSE_COMPONENT
                and workspace.numel() >= DEFAULT_WORKSPACE_SIZE
            ):
                _dense_out_workspace(value, weights[index], output, workspace, plans[index])
            else:
                bf16_extra = {} if step_flags is None else {"flags": step_flags, "workspace": workspace}
                bf16_out(value, weights[index], output, plans[index], **bf16_extra)
        elif scale_kinds[index] == 3 and bases:
            from hyperflare_recipes.components.block_fp8 import _project_out, _quantize_out

            _quantize_out(value, bases[0], bases[1])
            activation_scales_local = bases[1]
            weight_scales = scales[index]
            if len(bases) == 4:
                bases[2].copy_(activation_scales_local.T)
                bases[3].copy_(weight_scales.T)
                activation_scales_local = bases[2]
                weight_scales = bases[3]
            _project_out(
                bases[0], activation_scales_local, weights[index], weight_scales, output, workspace, plans[index]
            )
        elif scale_kinds[index] == 3:
            from b12x.preparation.types import plan_from_handle
            from hyperflare_recipes.components.block_fp8 import _project

            output.copy_(_project(value, weights[index], scales[index], plan_from_handle(plans[index])))
        else:
            packed_extra = {} if step_flags is None else {"flags": step_flags}
            packed_out_workspace(
                value,
                weights[index],
                scales[index],
                gains[index],
                activation_scales[index],
                output,
                workspace,
                ("none", "multiplier", "reciprocal")[scale_kinds[index]],
                None,
                plans[index],
                "any",
                **packed_extra,
            )

    gate_up, intermediate, projected = outputs[:3]
    fused_down = is_fused_swiglu_down_plan(plans[1])
    fused_act_down = scale_kinds[1] in (4, 5)
    if not fused_down and not fused_act_down and plans[-1] == 0:
        raise ValueError("missing shared-expert activation plan")
    with torch.cuda.stream(auxiliary):
        if phase in (0, 1):
            project(source, 0, gate_up)
            if not fused_down and not fused_act_down:
                if activation == "relu2":
                    torch.ops.b12x.hyperconnection_relu2(gate_up, intermediate, plans[-1])
                else:
                    torch.ops.b12x.hyperconnection_swiglu(gate_up, intermediate, limit, round_silu, plans[-1])
            if len(weights) == 3:
                project(source, 2, outputs[3])
        if phase in (0, 2):
            if fused_down:
                bases = encoded[encoding_offsets[1] : encoding_offsets[2]]
                sk_ws = _carve_streamk_workspace(workspace, streamk_offset, streamk_nbytes)
                run_fused_swiglu_down(
                    gate_up,
                    bases[0],
                    bases[1],
                    bases[2],
                    weights[1],
                    scales[1],
                    projected,
                    plans[1],
                    stream=auxiliary,
                    streamk_workspace=sk_ws,
                )
            elif fused_act_down:
                from b12x import gemm
                from b12x.preparation.types import plan_from_handle

                bases = encoded[encoding_offsets[1] : encoding_offsets[2]]
                oai_kwargs = (
                    {
                        "swiglu_limit": limit,
                        "swiglu_alpha": swiglu_alpha,
                        "swiglu_beta": swiglu_beta,
                    }
                    if (activation != "relu2" and limit != float("inf"))
                    else {}
                )
                if scale_kinds[1] == 4:
                    from b12x.quantization import nvfp4

                    nvfp4.run_fused_act(
                        plan=plan_from_handle(quantizers[1]),
                        x=gate_up,
                        fp4_out=bases[0],
                        scale_out=bases[1],
                        global_scale=activation_scales[1],
                        **oai_kwargs,
                    )
                    gemm.nvfp4_mm_bases(
                        bases[0],
                        bases[1],
                        weights[1],
                        scales[1],
                        gains[1],
                        projected,
                        workspace,
                        plan=plan_from_handle(plans[1]),
                    )
                else:
                    from b12x.quantization import mxfp8

                    mxfp8.run_fused_act(
                        plan=plan_from_handle(quantizers[1]),
                        x=gate_up,
                        q_out=bases[0],
                        scale_out=bases[1],
                        **oai_kwargs,
                    )
                    gemm.mxfp8_mm_bases(
                        bases[0],
                        bases[1],
                        weights[1],
                        scales[1],
                        projected,
                        workspace,
                        plan=plan_from_handle(plans[1]),
                    )
            else:
                project(intermediate, 1, projected)


@torch.library.custom_op("flare::start_shared_expert", mutates_args=("outputs", "workspace", "encoded"))
def _start_shared_expert(
    source: torch.Tensor,
    weights: list[torch.Tensor],
    scales: list[torch.Tensor | None],
    gains: list[torch.Tensor | None],
    activation_scales: list[torch.Tensor | None],
    scale_kinds: list[int],
    outputs: list[torch.Tensor],
    workspace: torch.Tensor,
    plans: list[int],
    activation: str,
    limit: float,
    round_silu: bool,
    auxiliary_stream: int,
    launch_order: int,
    encoded: list[torch.Tensor],
    encoding_offsets: list[int],
    quantizers: list[int],
    dependencies: list[torch.Tensor],
    streamk_offset: int = 0,
    streamk_nbytes: int = 0,
    swiglu_alpha: float = 1.0,
    swiglu_beta: float = 0.0,
) -> None:
    del dependencies
    main = torch.cuda.current_stream(source.device)
    auxiliary = torch.cuda.ExternalStream(auxiliary_stream, device=source.device)
    auxiliary.wait_stream(main)
    if launch_order in (0, 2):
        _run_shared_expert(
            source,
            weights,
            scales,
            gains,
            activation_scales,
            scale_kinds,
            outputs,
            workspace,
            plans,
            activation,
            limit,
            round_silu,
            auxiliary,
            encoded,
            encoding_offsets,
            quantizers,
            streamk_offset=streamk_offset,
            streamk_nbytes=streamk_nbytes,
            swiglu_alpha=swiglu_alpha,
            swiglu_beta=swiglu_beta,
            phase=1 if launch_order == 2 else 0,
        )


@_start_shared_expert.register_fake
def _fake_start_shared_expert(
    source,
    weights,
    scales,
    gains,
    activation_scales,
    scale_kinds,
    outputs,
    workspace,
    plans,
    activation,
    limit,
    round_silu,
    auxiliary_stream,
    launch_order,
    encoded,
    encoding_offsets,
    quantizers,
    dependencies,
    streamk_offset=0,
    streamk_nbytes=0,
    swiglu_alpha=1.0,
    swiglu_beta=0.0,
):
    pass


@torch.library.custom_op("flare::join_shared_expert", mutates_args=("outputs", "workspace", "encoded"))
def _join_shared_expert(
    source: torch.Tensor,
    routed: torch.Tensor,
    weights: list[torch.Tensor],
    scales: list[torch.Tensor | None],
    gains: list[torch.Tensor | None],
    activation_scales: list[torch.Tensor | None],
    scale_kinds: list[int],
    outputs: list[torch.Tensor],
    workspace: torch.Tensor,
    plans: list[int],
    activation: str,
    limit: float,
    round_silu: bool,
    auxiliary_stream: int,
    launch_order: int,
    encoded: list[torch.Tensor],
    encoding_offsets: list[int],
    quantizers: list[int],
    streamk_offset: int = 0,
    streamk_nbytes: int = 0,
    swiglu_alpha: float = 1.0,
    swiglu_beta: float = 0.0,
) -> None:
    main = torch.cuda.current_stream(source.device)
    auxiliary = torch.cuda.ExternalStream(auxiliary_stream, device=source.device)
    if launch_order in (1, 2):
        _run_shared_expert(
            source,
            weights,
            scales,
            gains,
            activation_scales,
            scale_kinds,
            outputs,
            workspace,
            plans,
            activation,
            limit,
            round_silu,
            auxiliary,
            encoded,
            encoding_offsets,
            quantizers,
            streamk_offset=streamk_offset,
            streamk_nbytes=streamk_nbytes,
            swiglu_alpha=swiglu_alpha,
            swiglu_beta=swiglu_beta,
            phase=2 if launch_order == 2 else 0,
        )
    main.wait_stream(auxiliary)


@_join_shared_expert.register_fake
def _fake_join_shared_expert(
    source,
    routed,
    weights,
    scales,
    gains,
    activation_scales,
    scale_kinds,
    outputs,
    workspace,
    plans,
    activation,
    limit,
    round_silu,
    auxiliary_stream,
    launch_order,
    encoded,
    encoding_offsets,
    quantizers,
    streamk_offset=0,
    streamk_nbytes=0,
    swiglu_alpha=1.0,
    swiglu_beta=0.0,
):
    pass


@torch.library.custom_op(
    "flare::start_shared_expert_preencoded",
    mutates_args=("outputs", "workspace", "encoded", "flags"),
)
def _start_shared_expert_preencoded(
    source: torch.Tensor,
    external_encoded: list[torch.Tensor],
    weights: list[torch.Tensor],
    scales: list[torch.Tensor | None],
    gains: list[torch.Tensor | None],
    activation_scales: list[torch.Tensor | None],
    scale_kinds: list[int],
    outputs: list[torch.Tensor],
    workspace: torch.Tensor,
    flags: list[torch.Tensor],
    flag_indices: list[int],
    plans: list[int],
    activation: str,
    limit: float,
    round_silu: bool,
    auxiliary_stream: int,
    launch_order: int,
    encoded: list[torch.Tensor],
    encoding_offsets: list[int],
    quantizers: list[int],
    dependencies: list[torch.Tensor],
    streamk_offset: int = 0,
    streamk_nbytes: int = 0,
    swiglu_alpha: float = 1.0,
    swiglu_beta: float = 0.0,
) -> None:
    del dependencies
    main = torch.cuda.current_stream(source.device)
    auxiliary = torch.cuda.ExternalStream(auxiliary_stream, device=source.device)
    auxiliary.wait_stream(main)
    if launch_order in (0, 2):
        _run_shared_expert(
            source,
            weights,
            scales,
            gains,
            activation_scales,
            scale_kinds,
            outputs,
            workspace,
            plans,
            activation,
            limit,
            round_silu,
            auxiliary,
            encoded,
            encoding_offsets,
            quantizers,
            external_encoded=external_encoded,
            streamk_offset=streamk_offset,
            streamk_nbytes=streamk_nbytes,
            swiglu_alpha=swiglu_alpha,
            swiglu_beta=swiglu_beta,
            flags=flags,
            flag_indices=flag_indices,
            phase=1 if launch_order == 2 else 0,
        )


@_start_shared_expert_preencoded.register_fake
def _fake_start_shared_expert_preencoded(
    source,
    external_encoded,
    weights,
    scales,
    gains,
    activation_scales,
    scale_kinds,
    outputs,
    workspace,
    flags,
    flag_indices,
    plans,
    activation,
    limit,
    round_silu,
    auxiliary_stream,
    launch_order,
    encoded,
    encoding_offsets,
    quantizers,
    dependencies,
    streamk_offset=0,
    streamk_nbytes=0,
    swiglu_alpha=1.0,
    swiglu_beta=0.0,
):
    pass


@torch.library.custom_op(
    "flare::join_shared_expert_preencoded",
    mutates_args=("outputs", "workspace", "encoded", "flags"),
)
def _join_shared_expert_preencoded(
    source: torch.Tensor,
    external_encoded: list[torch.Tensor],
    routed: torch.Tensor,
    weights: list[torch.Tensor],
    scales: list[torch.Tensor | None],
    gains: list[torch.Tensor | None],
    activation_scales: list[torch.Tensor | None],
    scale_kinds: list[int],
    outputs: list[torch.Tensor],
    workspace: torch.Tensor,
    flags: list[torch.Tensor],
    flag_indices: list[int],
    plans: list[int],
    activation: str,
    limit: float,
    round_silu: bool,
    auxiliary_stream: int,
    launch_order: int,
    encoded: list[torch.Tensor],
    encoding_offsets: list[int],
    quantizers: list[int],
    streamk_offset: int = 0,
    streamk_nbytes: int = 0,
    swiglu_alpha: float = 1.0,
    swiglu_beta: float = 0.0,
) -> None:
    main = torch.cuda.current_stream(source.device)
    auxiliary = torch.cuda.ExternalStream(auxiliary_stream, device=source.device)
    if launch_order in (1, 2):
        _run_shared_expert(
            source,
            weights,
            scales,
            gains,
            activation_scales,
            scale_kinds,
            outputs,
            workspace,
            plans,
            activation,
            limit,
            round_silu,
            auxiliary,
            encoded,
            encoding_offsets,
            quantizers,
            external_encoded=external_encoded,
            streamk_offset=streamk_offset,
            streamk_nbytes=streamk_nbytes,
            swiglu_alpha=swiglu_alpha,
            swiglu_beta=swiglu_beta,
            flags=flags,
            flag_indices=flag_indices,
            phase=2 if launch_order == 2 else 0,
        )
    main.wait_stream(auxiliary)


@_join_shared_expert_preencoded.register_fake
def _fake_join_shared_expert_preencoded(
    source,
    external_encoded,
    routed,
    weights,
    scales,
    gains,
    activation_scales,
    scale_kinds,
    outputs,
    workspace,
    flags,
    flag_indices,
    plans,
    activation,
    limit,
    round_silu,
    auxiliary_stream,
    launch_order,
    encoded,
    encoding_offsets,
    quantizers,
    streamk_offset=0,
    streamk_nbytes=0,
    swiglu_alpha=1.0,
    swiglu_beta=0.0,
):
    pass


@torch.library.custom_op(
    "flare::release_shared_expert_preinit",
    mutates_args=("routed", "scratch_outputs", "workspace", "encoded"),
)
def _release_shared_expert_preinit(
    source: torch.Tensor,
    external_encoded: list[torch.Tensor],
    routed: torch.Tensor,
    scratch_outputs: list[torch.Tensor],
    workspace: torch.Tensor,
    encoded: list[torch.Tensor],
) -> None:
    return


@_release_shared_expert_preinit.register_fake
def _fake_release_shared_expert_preinit(
    source, external_encoded, routed, scratch_outputs, workspace, encoded
):
    pass


@torch.library.custom_op("flare::start_shared_expert_flags", mutates_args=("outputs", "workspace", "encoded", "flags"))
def _start_shared_expert_flags(
    source: torch.Tensor, weights: list[torch.Tensor],
    scales: list[torch.Tensor | None], gains: list[torch.Tensor | None],
    activation_scales: list[torch.Tensor | None],
    scale_kinds: list[int], outputs: list[torch.Tensor], workspace: torch.Tensor,
    flags: list[torch.Tensor], flag_indices: list[int],
    plans: list[int], activation: str, limit: float, round_silu: bool, auxiliary_stream: int,
    launch_order: int,
    encoded: list[torch.Tensor], encoding_offsets: list[int], quantizers: list[int],
    dependencies: list[torch.Tensor],
    streamk_offset: int = 0,
    streamk_nbytes: int = 0,
    swiglu_alpha: float = 1.0,
    swiglu_beta: float = 0.0,
) -> None:
    del dependencies
    main = torch.cuda.current_stream(source.device)
    auxiliary = torch.cuda.ExternalStream(auxiliary_stream, device=source.device)
    auxiliary.wait_stream(main)
    if not launch_order:
        _run_shared_expert(source, weights, scales, gains, activation_scales, scale_kinds, outputs,
                           workspace, plans, activation, limit, round_silu, auxiliary,
                           encoded, encoding_offsets, quantizers,
                           streamk_offset=streamk_offset, streamk_nbytes=streamk_nbytes,
                           swiglu_alpha=swiglu_alpha, swiglu_beta=swiglu_beta,
                           flags=flags, flag_indices=flag_indices)


@_start_shared_expert_flags.register_fake
def _fake_start_shared_expert_flags(
    source, weights, scales, gains, activation_scales, scale_kinds, outputs,
    workspace, flags, flag_indices, plans, activation, limit, round_silu, auxiliary_stream, launch_order,
    encoded, encoding_offsets, quantizers, dependencies,
    streamk_offset=0, streamk_nbytes=0, swiglu_alpha=1.0, swiglu_beta=0.0,
):
    pass


@torch.library.custom_op("flare::join_shared_expert_flags", mutates_args=("outputs", "workspace", "encoded", "flags"))
def _join_shared_expert_flags(
    source: torch.Tensor, routed: torch.Tensor, weights: list[torch.Tensor],
    scales: list[torch.Tensor | None], gains: list[torch.Tensor | None],
    activation_scales: list[torch.Tensor | None],
    scale_kinds: list[int], outputs: list[torch.Tensor], workspace: torch.Tensor,
    flags: list[torch.Tensor], flag_indices: list[int],
    plans: list[int], activation: str, limit: float, round_silu: bool, auxiliary_stream: int,
    launch_order: int,
    encoded: list[torch.Tensor], encoding_offsets: list[int], quantizers: list[int],
    streamk_offset: int = 0,
    streamk_nbytes: int = 0,
    swiglu_alpha: float = 1.0,
    swiglu_beta: float = 0.0,
) -> None:
    main = torch.cuda.current_stream(source.device)
    auxiliary = torch.cuda.ExternalStream(auxiliary_stream, device=source.device)
    if launch_order:
        _run_shared_expert(source, weights, scales, gains, activation_scales, scale_kinds, outputs,
                           workspace, plans, activation, limit, round_silu, auxiliary,
                           encoded, encoding_offsets, quantizers,
                           streamk_offset=streamk_offset, streamk_nbytes=streamk_nbytes,
                           swiglu_alpha=swiglu_alpha, swiglu_beta=swiglu_beta,
                           flags=flags, flag_indices=flag_indices)
    main.wait_stream(auxiliary)


@_join_shared_expert_flags.register_fake
def _fake_join_shared_expert_flags(
    source, routed, weights, scales, gains, activation_scales, scale_kinds, outputs,
    workspace, flags, flag_indices, plans, activation, limit, round_silu, auxiliary_stream, launch_order,
    encoded, encoding_offsets, quantizers,
    streamk_offset=0, streamk_nbytes=0, swiglu_alpha=1.0, swiglu_beta=0.0,
):
    pass


@dataclass(frozen=True)
class PendingSharedExpert:
    source: torch.Tensor
    outputs: list[torch.Tensor]
    workspace: torch.Tensor
    encoded: list[torch.Tensor]
    external_encoded: list[torch.Tensor] = ()

    @property
    def gate(self):
        return self.outputs[3] if len(self.outputs) > 3 else None


class ConcurrentSharedExpert:
    """Fork a prepared SwiGLU or ReLU-squared MLP and join before consumption."""

    streamk_offset: int = 0
    streamk_nbytes: int = 0
    swiglu_alpha: float = 1.0
    swiglu_beta: float = 0.0

    def __init__(
        self,
        mlp,
        *,
        parallel_plans,
        session,
        workspace: ScratchArena,
        gate_projection=None,
        defer_launch=False,
        split_down: bool = False,
        stream=None,
        accept_external_encoded: bool = False,
        stage_strided_external_a: bool = False,
    ):
        from b12x.gemm.blockscaled import weight_parts as _weight_parts
        from hyperflare_recipes.components.block_fp8 import BlockFP8Projection

        if not isinstance(workspace, ScratchArena) or not parallel_plans:
            raise ValueError("shared-expert overlap requires an arena and concurrent main-stream plans")
        self.activation = getattr(mlp, "activation", "swiglu")
        if self.activation not in ("swiglu", "relu2"):
            raise ValueError("shared-expert overlap requires SwiGLU or ReLU-squared activation")
        self.limit = getattr(mlp, "swiglu_limit", float("inf"))
        self.round_silu = getattr(mlp, "round_silu", True)
        self.swiglu_alpha = 1.0
        self.swiglu_beta = 0.0
        self.mlp, self.parallel_plans, self.arena = mlp, tuple(parallel_plans), workspace
        self.defer_launch = bool(defer_launch)
        if split_down:
            if defer_launch:
                raise ValueError("ConcurrentSharedExpert split_down and defer_launch are mutually exclusive")
            self.launch_order = 2
        self.accept_external_encoded = bool(accept_external_encoded)
        self.stage_strided_external_a = bool(stage_strided_external_a and accept_external_encoded)
        self.projections = (mlp.up_projection, mlp.down_projection)
        self.outputs = [mlp.up_projection.output, mlp.intermediate, mlp.down_projection.output]
        if gate_projection is not None:
            self.projections += (gate_projection,)
            self.outputs.append(gate_projection.output)
        self.weights, self.scales, self.gains, self.activation_scales, self.scale_kinds = [], [], [], [], []
        self.bound_encoded = []
        self.encoding_offsets = [0]
        self.quantizers = [0] * len(self.projections)
        for index, projection in enumerate(self.projections):
            if projection.bias is not None:
                raise ValueError("shared-expert overlap requires unbiased projections")
            if getattr(projection, "is_fused_swiglu_down", False):
                values, scales = projection.parts[:2]
                gain, activation_scale, kind = None, None, "none"
                self.bound_encoded.extend(projection.encoded_bases)
            elif getattr(projection, "is_fused_act_down", False):
                if projection.activation == "swigluoai":
                    if not self.round_silu:
                        raise ValueError(
                            "shared-expert overlap fused swigluoai requires round_silu=True"
                        )
                    self.swiglu_alpha = (
                        1.702
                        if projection.swiglu_alpha is None
                        else float(projection.swiglu_alpha)
                    )
                    self.swiglu_beta = (
                        1.0
                        if projection.swiglu_beta is None
                        else float(projection.swiglu_beta)
                    )
                    if projection.swiglu_limit is not None:
                        self.limit = float(projection.swiglu_limit)
                values, scales = projection.parts[:2]
                gain = projection.alpha
                activation_scale = projection.activation_scale
                kind = "fused_act_nvfp4" if projection.recipe == "nvfp4" else "fused_act_mxfp8"
                self.bound_encoded.extend(projection.encoded_bases)
                self.quantizers[index] = projection.act_plan.handle
            elif isinstance(projection, QuantizedProjection):
                values, scales, gain, fp4 = _weight_parts(projection.weight)
                if scales.dtype == torch.float8_e8m0fnu:
                    scales = scales.view(torch.uint8)
                kind = projection.weight.global_scale_kind if fp4 else (
                    getattr(projection.weight, "global_scale_kind", "multiplier")
                    if gain is not None else "none"
                )
                activation_scale = projection.activation_scale
            elif isinstance(projection, BlockFP8Projection):
                values, scales = projection.weight.values, projection.weight.scales
                gain, activation_scale, kind = None, None, "block_fp8"
            else:
                values, scales, gain, activation_scale, kind = projection.weight, None, None, None, "none"
            self.weights.append(values)
            self.scales.append(scales)
            self.gains.append(gain)
            self.activation_scales.append(activation_scale)
            self.scale_kinds.append(
                ("none", "multiplier", "reciprocal", "block_fp8", "fused_act_nvfp4", "fused_act_mxfp8").index(kind)
            )
            self.encoding_offsets.append(len(self.bound_encoded))
            for main_plan in self.parallel_plans:
                workspace.register_parallel(main_plan, projection.plan)
        activation_handle = 0 if mlp.activation_plan is None else mlp.activation_plan.handle
        self.plans = [projection.plan.handle for projection in self.projections] + [activation_handle]
        self.stream = workspace.auxiliary_stream if stream is None else stream
        self.stream_handle = self.stream.cuda_stream
        self.fused_down_layout = None
        self.streamk_offset = 0
        self.streamk_nbytes = 0
        self.flag_tensors: list[torch.Tensor] = []
        self.flag_indices: list[int] = []
        register_finalizer(session, partial(self.refresh, self.parallel_plans, workspace), workspace=workspace)

    def functional(self, *, session):
        """Carry the private branch's local storage explicitly through its join."""
        if self.outputs is not None:
            self.output_layouts = tuple((tuple(t.shape), t.stride(), t.dtype) for t in self.outputs)
            self.outputs = None
            self.bound_encoded = []
            self.mlp.functional(session=session)
            for projection in self.projections:
                projection.functional(session=session)
            register_finalizer(session, self._finalize_functional, workspace=self.arena)
        return self

    def _finalize_functional(self):
        from hyperflare_recipes.components.block_fp8 import BlockFP8Projection, _workspace_bytes

        self.encoded_layouts = []
        self.encoding_offsets = [0]
        self.streamk_offset = 0
        self.streamk_nbytes = 0
        sizes = []
        for index, projection in enumerate(self.projections):
            if isinstance(projection, BlockFP8Projection):
                shape = self.output_layouts[1 if index == 1 else 0][0]
                rows = shape[0]
                columns = projection.weight.in_features
                self.encoded_layouts.extend(
                    (((rows, columns), torch.float8_e4m3fn), ((rows, columns // 128), torch.float32))
                )
                if projection.sm103 and rows <= 32:
                    self.encoded_layouts.append(((columns // 128, rows), torch.float32))
                    self.encoded_layouts.append((tuple(projection.weight.scales.T.shape), torch.float32))
                sizes.append(_workspace_bytes(projection.plan))
            elif getattr(projection, "is_fused_swiglu_down", False):
                self.fused_down_layout = (len(self.encoded_layouts), projection.encoded_layout)
                self.encoded_layouts.extend(projection.encoded_layout)
                self.weights[index], self.scales[index] = projection.parts[:2]
                _, sk_nbytes = _fused_swiglu_down_scratch_layout(projection)
                self.streamk_offset = 0
                self.streamk_nbytes = sk_nbytes
                sizes.append(sk_nbytes)
            elif getattr(projection, "is_fused_act_down", False):
                self.encoded_layouts.extend(projection.encoded_layout)
                self.quantizers[index] = projection.act_plan.handle
                self.weights[index], self.scales[index] = projection.parts[:2]
                self.gains[index] = projection.alpha
                self.activation_scales[index] = projection.activation_scale
                sizes.append(projection.plan.memory_requirements().scratch_nbytes)
            else:
                layout = getattr(projection, "encoded_layout", None)
                if layout is not None:
                    if projection.quantizer_plan is None:
                        if index == 0 and getattr(self, "accept_external_encoded", False):
                            self.quantizers[index] = 0
                            self.weights[index], self.scales[index] = projection.parts[:2]
                            if getattr(self, "stage_strided_external_a", False):
                                self.encoded_layouts.append(layout[0])
                        else:
                            raise ValueError("shared expert overlap requires projection-owned activation encoding")
                    else:
                        self.encoded_layouts.extend(layout)
                        self.quantizers[index] = projection.quantizer_plan.handle
                        self.weights[index], self.scales[index] = projection.parts[:2]
                if getattr(projection, "dense", False):
                    from flashinfer.gemm.gemm_base import DEFAULT_WORKSPACE_SIZE

                    sizes.append(DEFAULT_WORKSPACE_SIZE)
                else:
                    sizes.append(projection.plan.memory_requirements().scratch_nbytes)
            self.encoding_offsets.append(len(self.encoded_layouts))
        self.workspace_nbytes = max(sizes, default=0)
        self.flag_tensors, self.flag_indices = pack_persistent_flags(
            [ensure_persistent_flags(projection) for projection in self.projections]
        )
        self.bound_encoded = []
        self.workspace = self.arena = self.mlp = self.parallel_plans = None

    @property
    def defer_launch(self):
        return bool(getattr(self, "_defer_launch", self.launch_order == 1))

    @defer_launch.setter
    def defer_launch(self, value):
        self._defer_launch = bool(value)
        self.launch_order = int(self._defer_launch)

    def refresh(self, parallel_plans, arena):
        main_bytes = max(plan.memory_requirements().scratch_nbytes for plan in parallel_plans)
        shared_bytes = max(projection.plan.memory_requirements().scratch_nbytes for projection in self.projections)
        bases_nbytes = 0
        sk_nbytes = 0
        for projection in self.projections:
            if getattr(projection, "is_fused_swiglu_down", False):
                proj_bases, proj_sk = _fused_swiglu_down_scratch_layout(projection)
                bases_nbytes = proj_bases
                sk_nbytes = proj_sk
                shared_bytes = max(shared_bytes, proj_bases + proj_sk)
        _, self.workspace = arena.views(((main_bytes,), torch.uint8), ((shared_bytes,), torch.uint8))
        if self.outputs is not None:
            self.flag_tensors, self.flag_indices = pack_persistent_flags(
                [ensure_persistent_flags(projection) for projection in self.projections]
            )
            self.streamk_offset = bases_nbytes if sk_nbytes > 0 else 0
            self.streamk_nbytes = sk_nbytes
            if sk_nbytes > 0 and self.workspace.nbytes < bases_nbytes + sk_nbytes:
                raise ValueError(
                    f"shared-expert workspace ({self.workspace.nbytes} B) is smaller than "
                    f"bases ({bases_nbytes} B) + Stream-K scratch ({sk_nbytes} B)"
                )
            refreshed = []
            for projection in self.projections:
                if getattr(projection, "is_fused_swiglu_down", False):
                    refreshed.extend(
                        mxfp8_bases_from_byte_buffer(
                            self.workspace,
                            projection.encoded_layout,
                            projection.rows,
                            fill_mtail=not supports_swiglu_quant_mtail_127(),
                        )
                    )
                elif getattr(projection, "is_fused_act_down", False):
                    refreshed.extend(projection.encoded_bases)
            if refreshed:
                self.bound_encoded = refreshed

    def start(self, source, *, encoded_bases=None, anchors=(), out_projected=None):
        seen: set[int] = set()
        dep_list = [
            tensor for tensor in anchors
            if id(tensor) not in seen and not seen.add(id(tensor))
        ]
        if self.outputs is None:
            if encoded_bases is not None:
                ext_enc = list(encoded_bases)
                if len(ext_enc) < 3:
                    raise ValueError(
                        "shared-expert encoded_bases must provide (values, scale_rows, scale_mma) "
                        f"tensors, got {len(ext_enc)}"
                    )
            else:
                ext_enc = []
            outputs = [
                out_projected
                if (idx == 2 and out_projected is not None)
                else torch.empty_strided(shape, stride, dtype=dtype, device=source.device)
                for idx, (shape, stride, dtype) in enumerate(self.output_layouts)
            ]
            workspace = torch.empty(self.workspace_nbytes, dtype=torch.uint8, device=source.device)
            fused_down_layout = getattr(self, "fused_down_layout", None)
            if fused_down_layout is not None and not supports_swiglu_quant_mtail_127():
                offset, layout = fused_down_layout
                prefix = [torch.empty(shape, dtype=dtype, device=source.device)
                          for shape, dtype in self.encoded_layouts[:offset]]
                middle = list(
                    allocate_mxfp8_activation_bases(
                        layout,
                        int(source.shape[0]),
                        source.device,
                        fill_mtail=True,
                    )
                )
                suffix = [torch.empty(shape, dtype=dtype, device=source.device)
                          for shape, dtype in self.encoded_layouts[offset + 3:]]
                encoded = prefix + middle + suffix
            else:
                encoded = [torch.empty(shape, dtype=dtype, device=source.device) for shape, dtype in self.encoded_layouts]
            pending = PendingSharedExpert(source, outputs, workspace, encoded, ext_enc)
            sk_offset = int(getattr(self, "streamk_offset", 0))
            sk_nbytes = int(getattr(self, "streamk_nbytes", 0))
            swiglu_alpha = float(getattr(self, "swiglu_alpha", 1.0))
            swiglu_beta = float(getattr(self, "swiglu_beta", 0.0))
            flag_tensors = getattr(self, "flag_tensors", None)
            if ext_enc:
                _start_shared_expert_preencoded(
                    source,
                    ext_enc,
                    self.weights,
                    self.scales,
                    self.gains,
                    self.activation_scales,
                    self.scale_kinds,
                    outputs,
                    workspace,
                    list(flag_tensors or ()),
                    list(getattr(self, "flag_indices", ())) if flag_tensors else [],
                    self.plans,
                    self.activation,
                    self.limit,
                    self.round_silu,
                    self.stream_handle,
                    self.launch_order,
                    encoded,
                    self.encoding_offsets,
                    self.quantizers,
                    dep_list,
                    sk_offset,
                    sk_nbytes,
                    swiglu_alpha,
                    swiglu_beta,
                )
            elif flag_tensors:
                _start_shared_expert_flags(
                    source,
                    self.weights,
                    self.scales,
                    self.gains,
                    self.activation_scales,
                    self.scale_kinds,
                    outputs,
                    workspace,
                    flag_tensors,
                    self.flag_indices,
                    self.plans,
                    self.activation,
                    self.limit,
                    self.round_silu,
                    self.stream_handle,
                    self.launch_order,
                    encoded,
                    self.encoding_offsets,
                    self.quantizers,
                    dep_list,
                    sk_offset,
                    sk_nbytes,
                    swiglu_alpha,
                    swiglu_beta,
                )
            else:
                _start_shared_expert(
                    source,
                    self.weights,
                    self.scales,
                    self.gains,
                    self.activation_scales,
                    self.scale_kinds,
                    outputs,
                    workspace,
                    self.plans,
                    self.activation,
                    self.limit,
                    self.round_silu,
                    self.stream_handle,
                    self.launch_order,
                    encoded,
                    self.encoding_offsets,
                    self.quantizers,
                    dep_list,
                    sk_offset,
                    sk_nbytes,
                    swiglu_alpha,
                    swiglu_beta,
                )
            order_barrier(source, [outputs[2]])
            for anchor in anchors:
                order_barrier(anchor, [outputs[2]])
            return pending
        if encoded_bases is not None:
            raise ValueError("shared-expert encoded_bases is only supported in functional mode")
        sk_offset = int(getattr(self, "streamk_offset", 0))
        sk_nbytes = int(getattr(self, "streamk_nbytes", 0))
        swiglu_alpha = float(getattr(self, "swiglu_alpha", 1.0))
        swiglu_beta = float(getattr(self, "swiglu_beta", 0.0))
        flag_tensors = getattr(self, "flag_tensors", None)
        if flag_tensors:
            _start_shared_expert_flags(
                source,
                self.weights,
                self.scales,
                self.gains,
                self.activation_scales,
                self.scale_kinds,
                self.outputs,
                self.workspace,
                flag_tensors,
                self.flag_indices,
                self.plans,
                self.activation,
                self.limit,
                self.round_silu,
                self.stream_handle,
                self.launch_order,
                self.bound_encoded,
                self.encoding_offsets,
                self.quantizers,
                dep_list,
                sk_offset,
                sk_nbytes,
                swiglu_alpha,
                swiglu_beta,
            )
        else:
            _start_shared_expert(
                source,
                self.weights,
                self.scales,
                self.gains,
                self.activation_scales,
                self.scale_kinds,
                self.outputs,
                self.workspace,
                self.plans,
                self.activation,
                self.limit,
                self.round_silu,
                self.stream_handle,
                self.launch_order,
                self.bound_encoded,
                self.encoding_offsets,
                self.quantizers,
                dep_list,
                sk_offset,
                sk_nbytes,
                swiglu_alpha,
                swiglu_beta,
            )
        order_barrier(source, [self.outputs[2]])
        for anchor in anchors:
            order_barrier(anchor, [self.outputs[2]])

    def finish(self, source, routed):
        from hyperflare_recipes.components.collectives import WeightedGroupSource

        if isinstance(routed, WeightedGroupSource):
            routed = routed.values
        sk_offset = int(getattr(self, "streamk_offset", 0))
        sk_nbytes = int(getattr(self, "streamk_nbytes", 0))
        swiglu_alpha = float(getattr(self, "swiglu_alpha", 1.0))
        swiglu_beta = float(getattr(self, "swiglu_beta", 0.0))
        flag_tensors = getattr(self, "flag_tensors", None)
        if self.outputs is None:
            pending = source
            if pending.external_encoded:
                _join_shared_expert_preencoded(
                    pending.source,
                    pending.external_encoded,
                    routed,
                    self.weights,
                    self.scales,
                    self.gains,
                    self.activation_scales,
                    self.scale_kinds,
                    pending.outputs,
                    pending.workspace,
                    list(flag_tensors or ()),
                    list(getattr(self, "flag_indices", ())) if flag_tensors else [],
                    self.plans,
                    self.activation,
                    self.limit,
                    self.round_silu,
                    self.stream_handle,
                    self.launch_order,
                    pending.encoded,
                    self.encoding_offsets,
                    self.quantizers,
                    sk_offset,
                    sk_nbytes,
                    swiglu_alpha,
                    swiglu_beta,
                )
            elif flag_tensors:
                _join_shared_expert_flags(
                    pending.source,
                    routed,
                    self.weights,
                    self.scales,
                    self.gains,
                    self.activation_scales,
                    self.scale_kinds,
                    pending.outputs,
                    pending.workspace,
                    flag_tensors,
                    self.flag_indices,
                    self.plans,
                    self.activation,
                    self.limit,
                    self.round_silu,
                    self.stream_handle,
                    self.launch_order,
                    pending.encoded,
                    self.encoding_offsets,
                    self.quantizers,
                    sk_offset,
                    sk_nbytes,
                    swiglu_alpha,
                    swiglu_beta,
                )
            else:
                _join_shared_expert(
                    pending.source,
                    routed,
                    self.weights,
                    self.scales,
                    self.gains,
                    self.activation_scales,
                    self.scale_kinds,
                    pending.outputs,
                    pending.workspace,
                    self.plans,
                    self.activation,
                    self.limit,
                    self.round_silu,
                    self.stream_handle,
                    self.launch_order,
                    pending.encoded,
                    self.encoding_offsets,
                    self.quantizers,
                    sk_offset,
                    sk_nbytes,
                    swiglu_alpha,
                    swiglu_beta,
                )
            return pending.outputs[2]
        if flag_tensors:
            _join_shared_expert_flags(
                source,
                routed,
                self.weights,
                self.scales,
                self.gains,
                self.activation_scales,
                self.scale_kinds,
                self.outputs,
                self.workspace,
                flag_tensors,
                self.flag_indices,
                self.plans,
                self.activation,
                self.limit,
                self.round_silu,
                self.stream_handle,
                self.launch_order,
                self.bound_encoded,
                self.encoding_offsets,
                self.quantizers,
                sk_offset,
                sk_nbytes,
                swiglu_alpha,
                swiglu_beta,
            )
        else:
            _join_shared_expert(
                source,
                routed,
                self.weights,
                self.scales,
                self.gains,
                self.activation_scales,
                self.scale_kinds,
                self.outputs,
                self.workspace,
                self.plans,
                self.activation,
                self.limit,
                self.round_silu,
                self.stream_handle,
                self.launch_order,
                self.bound_encoded,
                self.encoding_offsets,
                self.quantizers,
                sk_offset,
                sk_nbytes,
                swiglu_alpha,
                swiglu_beta,
            )
        return self.mlp.down_projection.output

    def release_preinit(self, pending: PendingSharedExpert, routed: torch.Tensor) -> torch.Tensor:
        """Pin shared-expert scratch lifetimes after MoE pre-initialized scatter completes."""
        if self.outputs is not None:
            raise ValueError("release_preinit requires functional ConcurrentSharedExpert")
        if getattr(self, "launch_order", 0) != 0:
            raise ValueError(
                "release_preinit cannot be used with defer_launch=True or split_down=True"
            )
        if routed is not pending.outputs[2]:
            raise ValueError("release_preinit expects routed to be the pre-initialized shared output tensor")
        scratch_outputs = [tensor for idx, tensor in enumerate(pending.outputs) if idx != 2]
        _release_shared_expert_preinit(
            pending.source,
            list(pending.external_encoded),
            routed,
            scratch_outputs,
            pending.workspace,
            pending.encoded,
        )
        return routed
