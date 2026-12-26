# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Capture a chain of dense projections alongside independent main-stream work."""

import itertools
import weakref

import torch
from b12x.gemm import blockscaled

from hyperflare_recipes.components.dense_epilogues import (
    register_dense_gemm_rope,
    run_encoded_dense_rope,
    run_quantized_dense_rope,
)
from hyperflare_recipes.components.collectives import order_barrier
from hyperflare_recipes.components.linear import (
    QuantizedProjection,
    UnquantizedProjection,
    ensure_persistent_flags,
    pack_persistent_flags,
)
from hyperflare_recipes.components.rotary import _rotate_grouped
from ignition.preparation.scratch import ScratchArena
from ignition.preparation.tuning import register_finalizer


_TC_GEMV_ROPE_RUNNERS: dict[tuple[int, int, int], blockscaled.TcGemvRopeRunner] = {}


def register_tc_gemv_rope(plan, *, head_dim: int, rope_dim: int = 64) -> bool:
    """Precompile a flagless fused-RoPE MXFP8 TC-GEMV runner if `plan` selected tc_gemv."""
    runner = blockscaled.prepare_tc_gemv_rope(
        plan, head_dim=int(head_dim), rope_dim=int(rope_dim)
    )
    if runner is None:
        return False
    _TC_GEMV_ROPE_RUNNERS[(plan.handle, int(head_dim), int(rope_dim))] = runner
    return True


def _run_mxfp8_with_rope(source, values, scales, gain, activation_scale, scale_kind,
                         output, workspace, plan_handle, angles, head_dim, rope_dim, stream,
                         flags=None):
    if angles is None:
        from hyperflare_recipes.components.sm103_projection import packed_out_workspace

        packed_extra = {} if flags is None else {"flags": flags}
        packed_out_workspace(source, values, scales, gain, activation_scale, output, workspace,
                             ("none", "multiplier", "reciprocal")[scale_kind], None, plan_handle, "any",
                             **packed_extra)
        return
    entry = _TC_GEMV_ROPE_RUNNERS.get((plan_handle, head_dim, rope_dim))
    if entry is None:
        from b12x.preparation.types import plan_from_handle

        try:
            plan = plan_from_handle(plan_handle)
        except Exception:
            plan = None
        if plan is not None and register_tc_gemv_rope(
            plan, head_dim=head_dim, rope_dim=rope_dim
        ):
            entry = _TC_GEMV_ROPE_RUNNERS.get((plan_handle, head_dim, rope_dim))
    if (entry is not None and source.stride(-1) == 1 and output.is_contiguous()
            and angles.dtype == torch.float32 and angles.is_contiguous() and angles.shape[-1] == 64):
        rope_extra = (
            {"flags": flags}
            if flags is not None and hasattr(blockscaled, "allocate_persistent_flags")
            else {}
        )
        blockscaled.run_tc_gemv_rope(
            entry, source, values, scales, output, angles, workspace, stream=stream, **rope_extra
        )
        return
    if run_quantized_dense_rope(
        source, values, scales, output, workspace, plan_handle,
        angles, head_dim, rope_dim, rope_split=True, stream=stream,
    ):
        return
    from hyperflare_recipes.components.sm103_projection import packed_out_workspace

    packed_extra = {} if flags is None else {"flags": flags}
    packed_out_workspace(source, values, scales, gain, activation_scale, output, workspace,
                         ("none", "multiplier", "reciprocal")[scale_kind], None, plan_handle, "any",
                         **packed_extra)
    heads = output.shape[-1] // head_dim
    view = output.view(output.shape[0], heads, head_dim)
    per_cta = 8 if heads % 8 == 0 else 4
    _rotate_grouped[(view.shape[0], (heads + per_cta - 1) // per_cta)](
        view, angles, view.stride(0), view.stride(1), head_dim - rope_dim, heads,
        1, True, per_cta, num_warps=1)


@torch.library.custom_op("flare::mxfp8_projection_rope", mutates_args=("output", "workspace"))
def _mxfp8_projection_rope(source: torch.Tensor, values: torch.Tensor, scales: torch.Tensor,
                           gain: torch.Tensor | None, activation_scale: torch.Tensor | None,
                           scale_kind: int, output: torch.Tensor, workspace: torch.Tensor,
                           plan_handle: int, angles: torch.Tensor | None, head_dim: int, rope_dim: int) -> None:
    _run_mxfp8_with_rope(source, values, scales, gain, activation_scale, scale_kind,
                         output, workspace, plan_handle, angles, head_dim, rope_dim,
                         torch.cuda.current_stream(source.device))


@_mxfp8_projection_rope.register_fake
def _fake_mxfp8_projection_rope(source, values, scales, gain, activation_scale, scale_kind,
                                output, workspace, plan_handle, angles, head_dim, rope_dim):
    pass


@torch.library.custom_op("flare::mxfp8_projection_rope_flags", mutates_args=("output", "workspace", "flags"))
def _mxfp8_projection_rope_flags(
    source: torch.Tensor, values: torch.Tensor, scales: torch.Tensor,
    gain: torch.Tensor | None, activation_scale: torch.Tensor | None,
    scale_kind: int, output: torch.Tensor, workspace: torch.Tensor, flags: torch.Tensor,
    plan_handle: int, angles: torch.Tensor | None, head_dim: int, rope_dim: int,
) -> None:
    _run_mxfp8_with_rope(source, values, scales, gain, activation_scale, scale_kind,
                         output, workspace, plan_handle, angles, head_dim, rope_dim,
                         torch.cuda.current_stream(source.device), flags=flags)


@_mxfp8_projection_rope_flags.register_fake
def _fake_mxfp8_projection_rope_flags(
    source, values, scales, gain, activation_scale, scale_kind,
    output, workspace, flags, plan_handle, angles, head_dim, rope_dim,
):
    pass


def run_mxfp8_projection_rope(projection: QuantizedProjection, source: torch.Tensor,
                              angles: torch.Tensor, *, head_dim: int, rope_dim: int = 64,
                              weight=None) -> torch.Tensor:
    """Run a functional QuantizedProjection with fused RoPE when tc_gemv was selected."""
    from b12x.gemm.blockscaled import weight_parts as _weight_parts

    active_weight = projection.weight if weight is None else weight
    values, scales, gain, fp4 = _weight_parts(active_weight)
    if scales.dtype == torch.float8_e8m0fnu:
        scales = scales.view(torch.uint8)
    kind = ("none", "multiplier", "reciprocal").index(
        active_weight.global_scale_kind if fp4 else (
            getattr(active_weight, "global_scale_kind", "multiplier") if gain is not None else "none"
        )
    )
    shape, stride, dtype = projection.output_layout
    output = torch.empty_strided(shape, stride, dtype=dtype, device=source.device)
    workspace = torch.empty(projection.workspace_nbytes, dtype=torch.uint8, device=source.device)
    flags = getattr(projection, "persistent_flags", None)
    if flags is not None:
        _mxfp8_projection_rope_flags(
            source, values, scales, gain, projection.activation_scale, kind,
            output, workspace, flags, projection.plan.handle, angles, head_dim, rope_dim,
        )
    else:
        _mxfp8_projection_rope(source, values, scales, gain, projection.activation_scale, kind,
                               output, workspace, projection.plan.handle, angles, head_dim, rope_dim)
    return output


def _run_projection_chain(
    source, weights, scales, gains, activation_scales, scale_kinds,
    input_indices, slice_starts, outputs, workspace, plans, stream,
    flags=(), flag_indices=None,
) -> None:
    from hyperflare_recipes.components.sm103_projection import bf16_out, packed_out_workspace

    auxiliary = torch.cuda.ExternalStream(stream, device=source.device)
    auxiliary.wait_stream(torch.cuda.current_stream(source.device))
    with torch.cuda.stream(auxiliary):
        for step_idx, (weight, scale, gain, activation_scale, kind, input_idx, slice_start, output, plan) in enumerate(
            zip(
                weights, scales, gains, activation_scales, scale_kinds,
                input_indices, slice_starts, outputs, plans, strict=True,
            )
        ):
            value = source if input_idx < 0 else (
                outputs[input_idx] if slice_start == 0 else outputs[input_idx][:, slice_start:].contiguous()
            )
            step_flags = None if not flag_indices or flag_indices[step_idx] < 0 else flags[flag_indices[step_idx]]
            if scale is None:
                bf16_extra = {} if step_flags is None else {"flags": step_flags, "workspace": workspace}
                bf16_out(value, weight, output, plan, **bf16_extra)
            else:
                packed_extra = {} if step_flags is None else {"flags": step_flags}
                packed_out_workspace(value, weight, scale, gain, activation_scale, output, workspace,
                                      ("none", "multiplier", "reciprocal")[kind], None, plan, "any",
                                      **packed_extra)


@torch.library.custom_op("flare::start_projection_chain", mutates_args=("outputs", "workspace"))
def _start(source: torch.Tensor, weights: list[torch.Tensor], scales: list[torch.Tensor | None],
           gains: list[torch.Tensor | None], activation_scales: list[torch.Tensor | None], scale_kinds: list[int],
           input_indices: list[int], slice_starts: list[int],
           outputs: list[torch.Tensor], workspace: torch.Tensor, plans: list[int], stream: int) -> None:
    _run_projection_chain(
        source, weights, scales, gains, activation_scales, scale_kinds,
        input_indices, slice_starts, outputs, workspace, plans, stream,
    )


@_start.register_fake
def _fake_start(source, weights, scales, gains, activation_scales, scale_kinds,
                input_indices, slice_starts, outputs, workspace, plans, stream):
    pass


@torch.library.custom_op("flare::start_projection_chain_flags", mutates_args=("outputs", "workspace", "flags"))
def _start_flags(
    source: torch.Tensor, weights: list[torch.Tensor], scales: list[torch.Tensor | None],
    gains: list[torch.Tensor | None], activation_scales: list[torch.Tensor | None], scale_kinds: list[int],
    input_indices: list[int], slice_starts: list[int],
    outputs: list[torch.Tensor], workspace: torch.Tensor, flags: list[torch.Tensor],
    flag_indices: list[int], plans: list[int], stream: int,
) -> None:
    _run_projection_chain(
        source, weights, scales, gains, activation_scales, scale_kinds,
        input_indices, slice_starts, outputs, workspace, plans, stream,
        flags=flags, flag_indices=flag_indices,
    )


@_start_flags.register_fake
def _fake_start_flags(
    source, weights, scales, gains, activation_scales, scale_kinds,
    input_indices, slice_starts, outputs, workspace, flags, flag_indices, plans, stream,
):
    pass


@torch.library.custom_op("flare::join_projection_chain", mutates_args=("outputs", "workspace"))
def _join(source: torch.Tensor, dependency: torch.Tensor, outputs: list[torch.Tensor],
          workspace: torch.Tensor, stream: int) -> None:
    torch.cuda.current_stream(source.device).wait_stream(torch.cuda.ExternalStream(stream, device=source.device))


@_join.register_fake
def _fake_join(source, dependency, outputs, workspace, stream):
    pass


@torch.library.custom_op("flare::join_projection_chain_flags", mutates_args=("outputs", "workspace", "flags"))
def _join_flags(
    source: torch.Tensor, dependency: torch.Tensor, outputs: list[torch.Tensor],
    workspace: torch.Tensor, flags: list[torch.Tensor], stream: int,
) -> None:
    torch.cuda.current_stream(source.device).wait_stream(torch.cuda.ExternalStream(stream, device=source.device))


@_join_flags.register_fake
def _fake_join_flags(source, dependency, outputs, workspace, flags, stream):
    pass


@torch.library.custom_op("flare::start_encoded_projection", mutates_args=(
    "output", "workspace", "values_base", "row_base", "mma_base"))
def _start_encoded(source: torch.Tensor, weight_values: torch.Tensor, weight_mma_base: torch.Tensor,
                   output: torch.Tensor, values_base: torch.Tensor, row_base: torch.Tensor,
                   mma_base: torch.Tensor, workspace: torch.Tensor, quantizer: int, dense: int,
                   stream: int) -> None:
    from b12x import gemm
    from b12x.preparation.types import plan_from_handle
    from b12x.quantization import mxfp8

    auxiliary = torch.cuda.ExternalStream(stream, device=source.device)
    auxiliary.wait_stream(torch.cuda.current_stream(source.device))
    with torch.cuda.stream(auxiliary):
        mxfp8.quantize_dense_rows(source, values_base, row_base, mma_base,
                                  plan=plan_from_handle(quantizer))
        gemm.mxfp8_mm_bases(values_base, mma_base, weight_values, weight_mma_base,
                            output, workspace, plan=plan_from_handle(dense))


@_start_encoded.register_fake
def _fake_start_encoded(source, weight_values, weight_mma_base, output, values_base, row_base,
                        mma_base, workspace, quantizer, dense, stream):
    pass


@torch.library.custom_op("flare::start_preencoded_projection", mutates_args=("output", "workspace"))
def _start_preencoded(source: torch.Tensor, weight_values: torch.Tensor, weight_mma_base: torch.Tensor,
                      output: torch.Tensor, values_base: torch.Tensor, row_base: torch.Tensor,
                      mma_base: torch.Tensor, workspace: torch.Tensor, dense: int, stream: int) -> None:
    from b12x import gemm
    from b12x.preparation.types import plan_from_handle

    auxiliary = torch.cuda.ExternalStream(stream, device=source.device)
    auxiliary.wait_stream(torch.cuda.current_stream(source.device))
    with torch.cuda.stream(auxiliary):
        gemm.mxfp8_mm_bases(values_base, mma_base, weight_values, weight_mma_base,
                            output, workspace, plan=plan_from_handle(dense))


@_start_preencoded.register_fake
def _fake_start_preencoded(source, weight_values, weight_mma_base, output, values_base,
                           row_base, mma_base, workspace, dense, stream):
    pass


@torch.library.custom_op("flare::join_encoded_projection", mutates_args=("output", "workspace"))
def _join_encoded(source: torch.Tensor, dependency: torch.Tensor, output: torch.Tensor,
                  values_base: torch.Tensor, row_base: torch.Tensor, mma_base: torch.Tensor,
                  workspace: torch.Tensor, stream: int) -> None:
    torch.cuda.current_stream(source.device).wait_stream(torch.cuda.ExternalStream(stream, device=source.device))


@_join_encoded.register_fake
def _fake_join_encoded(source, dependency, output, values_base, row_base, mma_base, workspace, stream):
    pass


class ConcurrentProjectionChain:
    """Run dependent or branching projections on an auxiliary stream with one scratch suffix.

    By default each projection consumes its predecessor's complete output. When
    ``edges`` is provided as ``(input_idx, slice_start)`` pairs (with ``-1``
    selecting ``source``, which requires ``slice_start == 0``), multiple chains
    or sliced stages execute under one fork before the main-stream work and one
    join after it.
    """

    return_all: bool = False

    def __init__(self, projections, *, parallel_plans, session, workspace: ScratchArena,
                 edges=None, return_all: bool = False):
        from b12x.gemm.blockscaled import weight_parts as _weight_parts

        self.projections, self.parallel_plans = tuple(projections), tuple(parallel_plans)
        if not isinstance(workspace, ScratchArena) or not self.projections or not self.parallel_plans:
            raise ValueError("projection overlap requires an arena, a projection chain, and concurrent plans")
        if edges is None:
            self.input_indices = list(range(-1, len(self.projections) - 1))
            self.slice_starts = [0] * len(self.projections)
        else:
            edge_list = tuple(edges)
            if len(edge_list) != len(self.projections):
                raise ValueError("projection overlap edges must match projections length")
            self.input_indices = [int(edge[0]) for edge in edge_list]
            self.slice_starts = [int(edge[1]) for edge in edge_list]
        self.return_all = bool(return_all)
        self.arena = workspace
        self.encoded_projection = (self.projections[0] if len(self.projections) == 1
            and edges is None and not self.return_all
            and isinstance(self.projections[0], QuantizedProjection)
            and self.projections[0].encoded is not None else None)
        if self.encoded_projection is not None:
            projection = self.encoded_projection
            if projection.bias is not None:
                raise ValueError("overlapped MXFP8 projection cannot add bias")
            for main in self.parallel_plans:
                if projection.quantizer_plan is not None:
                    workspace.register_parallel(main, projection.quantizer_plan)
                workspace.register_parallel(main, projection.plan)
            self.stream = workspace.auxiliary_stream
            self.stream_handle = self.stream.cuda_stream
            register_finalizer(session, self.refresh, workspace=workspace)
            return
        self.weights, self.scales, self.outputs, self.plans = [], [], [], []
        self.gains, self.activation_scales, self.scale_kinds = [], [], []
        for idx, (projection, input_idx, slice_start) in enumerate(zip(
                self.projections, self.input_indices, self.slice_starts, strict=True)):
            if not isinstance(projection, (QuantizedProjection, UnquantizedProjection)) or projection.bias is not None:
                raise ValueError("projection overlap requires unbiased BF16 or blockscaled projections")
            if input_idx < -1 or input_idx >= idx or slice_start < 0:
                raise ValueError("projection overlap input index must refer to source or an earlier step")
            if input_idx < 0 and slice_start != 0:
                raise ValueError("projection overlap source input does not support a non-zero slice_start")
            if isinstance(projection, QuantizedProjection):
                values, scales, gain, fp4 = _weight_parts(projection.weight)
                if scales.dtype == torch.float8_e8m0fnu:
                    scales = scales.view(torch.uint8)
                width = projection.weight.in_features
                activation_scale = projection.activation_scale
                kind = projection.weight.global_scale_kind if fp4 else (
                    getattr(projection.weight, "global_scale_kind", "multiplier")
                    if gain is not None else "none"
                )
            else:
                values, scales, gain = projection.weight, None, None
                width, activation_scale, kind = values.shape[1], None, "none"
            if input_idx >= 0 and self.outputs[input_idx].shape[1] - slice_start != width:
                raise ValueError("projection chain output width must match the following input width")
            self.weights.append(values)
            self.scales.append(scales)
            self.gains.append(gain)
            self.activation_scales.append(activation_scale)
            self.scale_kinds.append(("none", "multiplier", "reciprocal").index(kind))
            self.outputs.append(projection.output)
            self.plans.append(projection.plan.handle)
            for main in self.parallel_plans:
                workspace.register_parallel(main, projection.plan)
        self.stream = workspace.auxiliary_stream
        self.stream_handle = self.stream.cuda_stream
        self.flag_tensors: list[torch.Tensor] = []
        self.flag_indices: list[int] = []
        register_finalizer(session, self.refresh, workspace=workspace)

    def refresh(self):
        if self.arena is None:
            return
        main_bytes = max(plan.memory_requirements().scratch_nbytes for plan in self.parallel_plans)
        if self.encoded_projection is not None:
            projection = self.encoded_projection
            side_plans = ((projection.quantizer_plan, projection.plan)
                          if projection.quantizer_plan is not None else (projection.plan,))
            side_bytes = max(plan.memory_requirements().scratch_nbytes for plan in side_plans)
        else:
            side_bytes = max(p.plan.memory_requirements().scratch_nbytes for p in self.projections)
            self.flag_tensors, self.flag_indices = pack_persistent_flags(
                [ensure_persistent_flags(p) for p in self.projections]
            )
        _, self.workspace = self.arena.views(((main_bytes,), torch.uint8), ((side_bytes,), torch.uint8))

    def functional(self, *, session):
        self.output_layouts = tuple((tuple(p.output.shape), tuple(p.output.stride()), p.output.dtype)
                                   for p in self.projections)
        projection = self.encoded_projection
        self.encoded_layouts = None
        if projection is not None:
            self.encoded_layouts = tuple((tuple(t.shape), t.dtype) for t in projection.encoded_bases)
            self.encoded_weights = projection.parts[:2]
            self.quantizer_handle = None if projection.quantizer_plan is None else projection.quantizer_plan.handle
            self.dense_handle = projection.plan.handle
        self.side_plans = tuple(p.plan for p in self.projections)
        if projection is not None and projection.quantizer_plan is not None:
            self.side_plans += (projection.quantizer_plan,)
        self.plan_owners = tuple(p.functional(session=session) for p in self.projections)
        register_finalizer(session, self._finalize_functional)
        return self

    def _finalize_functional(self):
        self.side_plans = tuple(p.plan for p in self.plan_owners)
        if self.encoded_layouts is not None:
            projection = self.plan_owners[0]
            self.dense_handle = projection.plan.handle
            self.quantizer_handle = None if projection.quantizer_plan is None else projection.quantizer_plan.handle
            if projection.quantizer_plan is not None:
                self.side_plans += (projection.quantizer_plan,)
        else:
            self.plans = [p.plan.handle for p in self.plan_owners]
            self.flag_tensors, self.flag_indices = pack_persistent_flags(
                [ensure_persistent_flags(p) for p in self.plan_owners]
            )
            if not hasattr(self, "input_indices"):
                self.input_indices = list(range(-1, len(self.plan_owners) - 1))
                self.slice_starts = [0] * len(self.plan_owners)
        self.workspace_nbytes = max(plan.memory_requirements().scratch_nbytes for plan in self.side_plans)
        self.projections = self.parallel_plans = self.encoded_projection = self.arena = self.workspace = None
        self.outputs = None

    def start(self, source, *, encoded_bases=None, anchors=()):
        if self.projections is None:
            outputs = [torch.empty_strided(shape, stride, dtype=dtype, device=source.device)
                       for shape, stride, dtype in self.output_layouts]
            workspace = torch.empty(self.workspace_nbytes, dtype=torch.uint8, device=source.device)
            if self.encoded_layouts is not None:
                if self.quantizer_handle is None:
                    if encoded_bases is None:
                        raise ValueError("preencoded projection overlap requires runtime encoded bases")
                    _start_preencoded(source, *self.encoded_weights, outputs[0], *encoded_bases,
                                      workspace, self.dense_handle, self.stream_handle)
                else:
                    encoded_bases = tuple(torch.empty(shape, dtype=dtype, device=source.device)
                                          for shape, dtype in self.encoded_layouts)
                    _start_encoded(source, *self.encoded_weights, outputs[0], *encoded_bases, workspace,
                                   self.quantizer_handle, self.dense_handle, self.stream_handle)
            else:
                flag_tensors = getattr(self, "flag_tensors", None)
                if flag_tensors:
                    _start_flags(source, self.weights, self.scales, self.gains, self.activation_scales,
                                 self.scale_kinds, self.input_indices, self.slice_starts,
                                 outputs, workspace, flag_tensors, self.flag_indices,
                                 self.plans, self.stream_handle)
                else:
                    _start(source, self.weights, self.scales, self.gains, self.activation_scales,
                           self.scale_kinds, self.input_indices, self.slice_starts,
                           outputs, workspace, self.plans, self.stream_handle)
            order_barrier(source, [outputs[-1]])
            for anchor in anchors:
                order_barrier(anchor, [outputs[-1]])
            return source, outputs, workspace, encoded_bases
        if self.encoded_projection is not None:
            projection = self.encoded_projection
            if projection.quantizer_plan is None:
                _start_preencoded(source, projection.parts[0], projection.parts[1], projection.output,
                    *projection.encoded_bases, self.workspace, projection.plan.handle, self.stream_handle)
            else:
                _start_encoded(source, projection.parts[0], projection.parts[1], projection.output,
                    *projection.encoded_bases, self.workspace, projection.quantizer_plan.handle,
                    projection.plan.handle, self.stream_handle)
            order_barrier(source, [projection.output])
            for anchor in anchors:
                order_barrier(anchor, [projection.output])
            return source
        flag_tensors = getattr(self, "flag_tensors", None)
        if flag_tensors:
            _start_flags(source, self.weights, self.scales, self.gains, self.activation_scales,
                         self.scale_kinds, self.input_indices, self.slice_starts,
                         self.outputs, self.workspace, flag_tensors, self.flag_indices,
                         self.plans, self.stream_handle)
        else:
            _start(source, self.weights, self.scales, self.gains, self.activation_scales, self.scale_kinds,
                   self.input_indices, self.slice_starts, self.outputs, self.workspace, self.plans, self.stream_handle)
        order_barrier(source, [self.outputs[-1]])
        for anchor in anchors:
            order_barrier(anchor, [self.outputs[-1]])
        return source

    def finish(self, source, dependency):
        flag_tensors = getattr(self, "flag_tensors", None)
        if self.projections is None:
            source, outputs, workspace, bases = source
            if bases is not None:
                _join_encoded(source, dependency, outputs[0], *bases, workspace, self.stream_handle)
                return outputs[0]
            if flag_tensors:
                _join_flags(source, dependency, outputs, workspace, flag_tensors, self.stream_handle)
            else:
                _join(source, dependency, outputs, workspace, self.stream_handle)
            return tuple(outputs) if self.return_all else outputs[-1]
        if self.encoded_projection is not None:
            projection = self.encoded_projection
            _join_encoded(source, dependency, projection.output, *projection.encoded_bases,
                          self.workspace, self.stream_handle)
            return projection.output
        if flag_tensors:
            _join_flags(dependency if source is None else source, dependency,
                        self.outputs, self.workspace, flag_tensors, self.stream_handle)
        else:
            _join(dependency if source is None else source, dependency, self.outputs, self.workspace, self.stream_handle)
        return tuple(self.outputs) if self.return_all else self.outputs[-1]


def _run_encoded_with_rope(values_base, mma_base, weight_values, weight_mma_base,
                           output, workspace, dense_handle, angles, head_dim, rope_dim, *, stream=None,
                           short_rows=False):
    # The scale plane is part of the packed tensor. Stay on the caller's auxiliary stream.
    if weight_mma_base is None:
        if head_dim != 512 or rope_dim != 64:
            raise ValueError("packed query requires 512-wide heads and 64 rotary coordinates")
        torch.ops.flare.packed_query_out(values_base, mma_base, weight_values, angles, output, short_rows)
        return
    if angles is not None and run_encoded_dense_rope(
        values_base, mma_base, weight_values, weight_mma_base, output,
        dense_handle, angles, head_dim, rope_dim, rope_split=True, stream=stream,
    ):
        return
    from b12x import gemm
    from b12x.preparation.types import plan_from_handle

    gemm.mxfp8_mm_bases(values_base, mma_base, weight_values, weight_mma_base,
                        output, workspace, plan=plan_from_handle(dense_handle))
    if angles is None:
        return
    heads = output.shape[-1] // head_dim
    view = output.view(output.shape[0], heads, head_dim)
    per_cta = 8 if heads % 8 == 0 else 4
    _rotate_grouped[(view.shape[0], (heads + per_cta - 1) // per_cta)](
        view, angles, view.stride(0), view.stride(1), head_dim - rope_dim, heads,
        1, True, per_cta, num_warps=1)


@torch.library.custom_op("flare::start_attention_query_rope", mutates_args=("q_out", "workspace"))
def _start_attn_q_rope(query_low: torch.Tensor, q_w: torch.Tensor, q_s: torch.Tensor,
                       q_gain: torch.Tensor | None, q_act_scale: torch.Tensor | None,
                       q_scale_kind: int, q_out: torch.Tensor, layer_angles: torch.Tensor | None,
                       workspace: torch.Tensor, q_plan: int, head_dim: int, rope_dim: int,
                       stream: int) -> None:
    auxiliary = torch.cuda.ExternalStream(stream, device=query_low.device)
    auxiliary.wait_stream(torch.cuda.current_stream(query_low.device))
    with torch.cuda.stream(auxiliary):
        _run_mxfp8_with_rope(query_low, q_w, q_s, q_gain, q_act_scale, q_scale_kind,
                             q_out, workspace, q_plan, layer_angles, head_dim, rope_dim, auxiliary)


@_start_attn_q_rope.register_fake
def _fake_start_attn_q_rope(query_low, q_w, q_s, q_gain, q_act_scale, q_scale_kind,
                            q_out, layer_angles, workspace, q_plan, head_dim, rope_dim, stream):
    pass


@torch.library.custom_op("flare::start_attention_query_rope_flags", mutates_args=("q_out", "workspace", "q_flags"))
def _start_attn_q_rope_flags(
    query_low: torch.Tensor, q_w: torch.Tensor, q_s: torch.Tensor,
    q_gain: torch.Tensor | None, q_act_scale: torch.Tensor | None,
    q_scale_kind: int, q_out: torch.Tensor, layer_angles: torch.Tensor | None,
    workspace: torch.Tensor, q_flags: torch.Tensor, q_plan: int, head_dim: int, rope_dim: int,
    stream: int,
) -> None:
    auxiliary = torch.cuda.ExternalStream(stream, device=query_low.device)
    auxiliary.wait_stream(torch.cuda.current_stream(query_low.device))
    with torch.cuda.stream(auxiliary):
        _run_mxfp8_with_rope(query_low, q_w, q_s, q_gain, q_act_scale, q_scale_kind,
                             q_out, workspace, q_plan, layer_angles, head_dim, rope_dim, auxiliary,
                             flags=q_flags)


@_start_attn_q_rope_flags.register_fake
def _fake_start_attn_q_rope_flags(
    query_low, q_w, q_s, q_gain, q_act_scale, q_scale_kind,
    q_out, layer_angles, workspace, q_flags, q_plan, head_dim, rope_dim, stream,
):
    pass


@torch.library.custom_op("flare::start_attention_preencoded_rope", mutates_args=("q_out", "workspace"))
def _start_attn_preencoded_rope(query_low: torch.Tensor, q_w: torch.Tensor, q_s: torch.Tensor | None,
                                q_out: torch.Tensor, values_base: torch.Tensor, row_base: torch.Tensor,
                                mma_base: torch.Tensor, layer_angles: torch.Tensor | None,
                                workspace: torch.Tensor, q_plan: int, head_dim: int, rope_dim: int,
                                stream: int, short_rows: bool = False) -> None:
    auxiliary = torch.cuda.ExternalStream(stream, device=query_low.device)
    auxiliary.wait_stream(torch.cuda.current_stream(query_low.device))
    with torch.cuda.stream(auxiliary):
        _run_encoded_with_rope(values_base, mma_base, q_w, q_s, q_out, workspace,
                               q_plan, layer_angles, head_dim, rope_dim, stream=auxiliary, short_rows=short_rows)


@_start_attn_preencoded_rope.register_fake
def _fake_start_attn_preencoded_rope(query_low, q_w, q_s, q_out, values_base, row_base, mma_base,
                                     layer_angles, workspace, q_plan, head_dim, rope_dim, stream, short_rows=False):
    pass


@torch.library.custom_op("flare::join_attention_query_rope", mutates_args=("q_out", "workspace"))
def _join_attn_q_rope(query_low: torch.Tensor, layer_angles: torch.Tensor | None,
                      dependency: torch.Tensor, q_out: torch.Tensor,
                      workspace: torch.Tensor, stream: int) -> None:
    torch.cuda.current_stream(query_low.device).wait_stream(
        torch.cuda.ExternalStream(stream, device=query_low.device))


@_join_attn_q_rope.register_fake
def _fake_join_attn_q_rope(query_low, layer_angles, dependency, q_out, workspace, stream):
    pass


@torch.library.custom_op("flare::join_attention_query_rope_flags", mutates_args=("q_out", "workspace", "q_flags"))
def _join_attn_q_rope_flags(
    query_low: torch.Tensor, layer_angles: torch.Tensor | None,
    dependency: torch.Tensor, q_out: torch.Tensor,
    workspace: torch.Tensor, q_flags: torch.Tensor, stream: int,
) -> None:
    torch.cuda.current_stream(query_low.device).wait_stream(
        torch.cuda.ExternalStream(stream, device=query_low.device))


@_join_attn_q_rope_flags.register_fake
def _fake_join_attn_q_rope_flags(query_low, layer_angles, dependency, q_out, workspace, q_flags, stream):
    pass


@torch.library.custom_op("flare::join_attention_preencoded_rope", mutates_args=("q_out", "workspace"))
def _join_attn_preencoded_rope(query_low: torch.Tensor, layer_angles: torch.Tensor | None,
                               dependency: torch.Tensor, q_out: torch.Tensor,
                               values_base: torch.Tensor, row_base: torch.Tensor,
                               mma_base: torch.Tensor, workspace: torch.Tensor, stream: int) -> None:
    torch.cuda.current_stream(query_low.device).wait_stream(
        torch.cuda.ExternalStream(stream, device=query_low.device))


@_join_attn_preencoded_rope.register_fake
def _fake_join_attn_preencoded_rope(query_low, layer_angles, dependency, q_out,
                                    values_base, row_base, mma_base, workspace, stream):
    pass


_AUX_INDEXED_OWNERS: weakref.WeakValueDictionary[int, "ConcurrentAttentionAux"] = (
    weakref.WeakValueDictionary()
)
_AUX_INDEXED_HANDLES = itertools.count(1)
_PENDING_INDEX_EVENTS: dict[int, object] = {}


def _run_attn_aux_indexed(
    query_low, source, layer_angles, index_angles,
    q_w, q_s, q_gain, q_act_scale, q_scale_kind, q_plan, q_values_base, q_mma_base,
    iq_w, iq_s, iq_gain, iq_act_scale, iq_scale_kind, iq_plan, iw_w, iw_plan,
    q_out, iq_out, iw_out, packed_list, scales_list,
    selector_handles, selector_starts, selector_ends,
    workspace, q_head_dim, iq_head_dim, rope_dim, iw_scale, stream, handle,
    flags=(), flag_indices=None, short_rows=False,
) -> None:
    from b12x.attention import dsa_indexer as dsa
    from b12x.preparation.types import plan_from_handle
    from hyperflare_recipes.components.sm103_projection import bf16_out

    q_flags = None if not flag_indices or flag_indices[0] < 0 else flags[flag_indices[0]]
    iq_flags = None if not flag_indices or flag_indices[1] < 0 else flags[flag_indices[1]]
    iw_flags = None if not flag_indices or flag_indices[2] < 0 else flags[flag_indices[2]]
    _PENDING_INDEX_EVENTS.pop(handle, None)
    auxiliary = torch.cuda.ExternalStream(stream, device=query_low.device)
    auxiliary.wait_stream(torch.cuda.current_stream(query_low.device))
    with torch.cuda.stream(auxiliary):
        # Run indexer preparation first and record an internal event before q_b so the
        # main stream can overlap MXFP4 selection with q_b (+ RoPE) on the auxiliary stream.
        _run_mxfp8_with_rope(query_low, iq_w, iq_s, iq_gain, iq_act_scale, iq_scale_kind,
                             iq_out, workspace, iq_plan, index_angles, iq_head_dim, rope_dim, auxiliary,
                             flags=iq_flags)
        bf16_extra = {} if iw_flags is None else {"flags": iw_flags, "workspace": workspace}
        bf16_out(source, iw_w, iw_out, iw_plan, **bf16_extra)
        iw_out.mul_(iw_scale)
        iq_view = iq_out.view(query_low.shape[0], 32, iq_head_dim)
        for sel_handle, first, last, packed, scales in zip(
                selector_handles, selector_starts, selector_ends, packed_list, scales_list, strict=True):
            dsa.quantize_q_mxfp4(plan_from_handle(sel_handle), iq_view[first:last],
                                 q_mxfp4=packed, q_scales=scales)
        owner = _AUX_INDEXED_OWNERS.get(handle)
        event = None if owner is None else owner.index_ready_event
        if event is None and query_low.device.type == "cuda":
            with torch.cuda.device(query_low.device):
                event = torch.cuda.Event()
        if event is not None:
            event.record(auxiliary)
            _PENDING_INDEX_EVENTS[handle] = event
        try:
            if q_values_base is not None:
                _run_encoded_with_rope(q_values_base, q_mma_base, q_w, q_s, q_out, workspace,
                                       q_plan, layer_angles, q_head_dim, rope_dim, stream=auxiliary,
                                       short_rows=short_rows)
            else:
                _run_mxfp8_with_rope(query_low, q_w, q_s, q_gain, q_act_scale, q_scale_kind,
                                     q_out, workspace, q_plan, layer_angles, q_head_dim, rope_dim, auxiliary,
                                     flags=q_flags)
        except Exception:
            _PENDING_INDEX_EVENTS.pop(handle, None)
            raise


@torch.library.custom_op(
    "flare::start_attention_aux_indexed",
    mutates_args=("q_out", "iq_out", "iw_out", "packed_list", "scales_list", "workspace"),
)
def _start_attn_aux_indexed(
    query_low: torch.Tensor, source: torch.Tensor,
    layer_angles: torch.Tensor | None, index_angles: torch.Tensor,
    q_w: torch.Tensor, q_s: torch.Tensor | None, q_gain: torch.Tensor | None,
    q_act_scale: torch.Tensor | None, q_scale_kind: int, q_plan: int,
    q_values_base: torch.Tensor | None, q_mma_base: torch.Tensor | None,
    iq_w: torch.Tensor, iq_s: torch.Tensor, iq_gain: torch.Tensor | None,
    iq_act_scale: torch.Tensor | None, iq_scale_kind: int, iq_plan: int,
    iw_w: torch.Tensor, iw_plan: int,
    q_out: torch.Tensor, iq_out: torch.Tensor, iw_out: torch.Tensor,
    packed_list: list[torch.Tensor], scales_list: list[torch.Tensor],
    selector_handles: list[int], selector_starts: list[int], selector_ends: list[int],
    workspace: torch.Tensor, q_head_dim: int, iq_head_dim: int, rope_dim: int,
    iw_scale: float, stream: int, handle: int, short_rows: bool = False,
) -> None:
    _run_attn_aux_indexed(
        query_low, source, layer_angles, index_angles,
        q_w, q_s, q_gain, q_act_scale, q_scale_kind, q_plan, q_values_base, q_mma_base,
        iq_w, iq_s, iq_gain, iq_act_scale, iq_scale_kind, iq_plan, iw_w, iw_plan,
        q_out, iq_out, iw_out, packed_list, scales_list,
        selector_handles, selector_starts, selector_ends,
        workspace, q_head_dim, iq_head_dim, rope_dim, iw_scale, stream, handle,
        short_rows=short_rows,
    )


@_start_attn_aux_indexed.register_fake
def _fake_start_attn_aux_indexed(
    query_low, source, layer_angles, index_angles,
    q_w, q_s, q_gain, q_act_scale, q_scale_kind, q_plan, q_values_base, q_mma_base,
    iq_w, iq_s, iq_gain, iq_act_scale, iq_scale_kind, iq_plan, iw_w, iw_plan,
    q_out, iq_out, iw_out, packed_list, scales_list,
    selector_handles, selector_starts, selector_ends, workspace,
    q_head_dim, iq_head_dim, rope_dim, iw_scale, stream, handle, short_rows=False,
):
    pass


@torch.library.custom_op(
    "flare::start_attention_aux_indexed_flags",
    mutates_args=("q_out", "iq_out", "iw_out", "packed_list", "scales_list", "workspace", "flags"),
)
def _start_attn_aux_indexed_flags(
    query_low: torch.Tensor, source: torch.Tensor,
    layer_angles: torch.Tensor | None, index_angles: torch.Tensor,
    q_w: torch.Tensor, q_s: torch.Tensor | None, q_gain: torch.Tensor | None,
    q_act_scale: torch.Tensor | None, q_scale_kind: int, q_plan: int,
    q_values_base: torch.Tensor | None, q_mma_base: torch.Tensor | None,
    iq_w: torch.Tensor, iq_s: torch.Tensor, iq_gain: torch.Tensor | None,
    iq_act_scale: torch.Tensor | None, iq_scale_kind: int, iq_plan: int,
    iw_w: torch.Tensor, iw_plan: int,
    q_out: torch.Tensor, iq_out: torch.Tensor, iw_out: torch.Tensor,
    packed_list: list[torch.Tensor], scales_list: list[torch.Tensor],
    selector_handles: list[int], selector_starts: list[int], selector_ends: list[int],
    workspace: torch.Tensor, flags: list[torch.Tensor], flag_indices: list[int],
    q_head_dim: int, iq_head_dim: int, rope_dim: int,
    iw_scale: float, stream: int, handle: int, short_rows: bool = False,
) -> None:
    _run_attn_aux_indexed(
        query_low, source, layer_angles, index_angles,
        q_w, q_s, q_gain, q_act_scale, q_scale_kind, q_plan, q_values_base, q_mma_base,
        iq_w, iq_s, iq_gain, iq_act_scale, iq_scale_kind, iq_plan, iw_w, iw_plan,
        q_out, iq_out, iw_out, packed_list, scales_list,
        selector_handles, selector_starts, selector_ends,
        workspace, q_head_dim, iq_head_dim, rope_dim, iw_scale, stream, handle,
        short_rows=short_rows,
        flags=flags, flag_indices=flag_indices,
    )


@_start_attn_aux_indexed_flags.register_fake
def _fake_start_attn_aux_indexed_flags(
    query_low, source, layer_angles, index_angles,
    q_w, q_s, q_gain, q_act_scale, q_scale_kind, q_plan, q_values_base, q_mma_base,
    iq_w, iq_s, iq_gain, iq_act_scale, iq_scale_kind, iq_plan, iw_w, iw_plan,
    q_out, iq_out, iw_out, packed_list, scales_list,
    selector_handles, selector_starts, selector_ends, workspace, flags, flag_indices,
    q_head_dim, iq_head_dim, rope_dim, iw_scale, stream, handle, short_rows=False,
):
    pass


@torch.library.custom_op(
    "flare::join_attention_aux_indexer",
    mutates_args=("iq_out", "iw_out", "packed_list", "scales_list"),
)
def _join_attn_aux_indexer(
    query_low: torch.Tensor, source: torch.Tensor, index_angles: torch.Tensor,
    dep_window: torch.Tensor, dep_global: torch.Tensor,
    iq_out: torch.Tensor, iw_out: torch.Tensor,
    packed_list: list[torch.Tensor], scales_list: list[torch.Tensor],
    stream: int, handle: int,
) -> None:
    current = torch.cuda.current_stream(query_low.device)
    event = _PENDING_INDEX_EVENTS.pop(handle, None)
    if event is not None:
        current.wait_event(event)
    else:
        current.wait_stream(torch.cuda.ExternalStream(stream, device=query_low.device))


@_join_attn_aux_indexer.register_fake
def _fake_join_attn_aux_indexer(
    query_low, source, index_angles, dep_window, dep_global,
    iq_out, iw_out, packed_list, scales_list, stream, handle,
):
    pass


@torch.library.custom_op(
    "flare::join_attention_aux_indexed",
    mutates_args=("q_out", "workspace"),
)
def _join_attn_aux_indexed(
    query_low: torch.Tensor, layer_angles: torch.Tensor | None,
    dependency: torch.Tensor,
    q_values_base: torch.Tensor | None, q_row_base: torch.Tensor | None, q_mma_base: torch.Tensor | None,
    q_out: torch.Tensor, workspace: torch.Tensor, stream: int, handle: int,
) -> None:
    _PENDING_INDEX_EVENTS.pop(handle, None)
    torch.cuda.current_stream(query_low.device).wait_stream(
        torch.cuda.ExternalStream(stream, device=query_low.device))


@_join_attn_aux_indexed.register_fake
def _fake_join_attn_aux_indexed(
    query_low, layer_angles, dependency,
    q_values_base, q_row_base, q_mma_base, q_out, workspace, stream, handle,
):
    pass


@torch.library.custom_op(
    "flare::join_attention_aux_indexed_flags",
    mutates_args=("q_out", "workspace", "flags"),
)
def _join_attn_aux_indexed_flags(
    query_low: torch.Tensor, layer_angles: torch.Tensor | None,
    dependency: torch.Tensor,
    q_values_base: torch.Tensor | None, q_row_base: torch.Tensor | None, q_mma_base: torch.Tensor | None,
    q_out: torch.Tensor, workspace: torch.Tensor, flags: list[torch.Tensor], stream: int, handle: int,
) -> None:
    _PENDING_INDEX_EVENTS.pop(handle, None)
    torch.cuda.current_stream(query_low.device).wait_stream(
        torch.cuda.ExternalStream(stream, device=query_low.device))


@_join_attn_aux_indexed_flags.register_fake
def _fake_join_attn_aux_indexed_flags(
    query_low, layer_angles, dependency,
    q_values_base, q_row_base, q_mma_base, q_out, workspace, flags, stream, handle,
):
    pass


class ConcurrentAttentionAux:
    """Overlap indexer preparation and q_b (+ fused RoPE) on an auxiliary stream."""

    def __init__(self, q_b: QuantizedProjection, *, parallel_plans, session, workspace: ScratchArena,
                 index_query: QuantizedProjection | None = None,
                 index_weight: UnquantizedProjection | None = None,
                 selectors=(), selector_rows: int = 128,
                 q_head_dim: int = 512, iq_head_dim: int = 128, rope_dim: int = 64):
        from b12x.gemm.blockscaled import weight_parts as _weight_parts

        if not isinstance(workspace, ScratchArena) or not parallel_plans:
            raise ValueError("ConcurrentAttentionAux requires a ScratchArena and parallel plans")
        if q_b.bias is not None:
            raise ValueError("overlapped q_b cannot add bias")
        self.arena = workspace
        self.stream = workspace.auxiliary_stream
        self.stream_handle = self.stream.cuda_stream
        self.parallel_plans = tuple(parallel_plans)
        self.q_head_dim = int(q_head_dim)
        self.iq_head_dim = int(iq_head_dim)
        self.rope_dim = int(rope_dim)
        self.q_b = q_b
        self.short_rows = getattr(q_b, "short_attention", False)
        self.q_preencoded = q_b.encoded is not None and q_b.quantizer_plan is None
        if q_b.encoded is not None and q_b.quantizer_plan is not None:
            raise ValueError("ConcurrentAttentionAux expects preencoded or a16 q_b")
        if self.q_preencoded:
            self.q_weights = q_b.parts[:2]
            self.q_gain = self.q_act_scale = None
            self.q_scale_kind = 0
        else:
            vals, sc, gain, fp4 = _weight_parts(q_b.weight)
            if sc.dtype == torch.float8_e8m0fnu:
                sc = sc.view(torch.uint8)
            self.q_weights = (vals, sc)
            self.q_gain = gain
            self.q_act_scale = q_b.activation_scale
            self.q_scale_kind = ("none", "multiplier", "reciprocal").index(
                q_b.weight.global_scale_kind if fp4 else (
                    getattr(q_b.weight, "global_scale_kind", "multiplier") if gain is not None else "none"
                ))
        self.has_indexer = index_query is not None
        self.index_query = index_query
        self.index_weight = index_weight
        self.selectors = tuple(selectors)
        self.selector_plans = ()
        self.selector_rows = int(selector_rows)
        self.handle = None
        self.index_ready_event = None
        self._functional = False
        self.workspace = None
        self.q_workspace = None
        self.q_flags: torch.Tensor | None = None
        self.flag_tensors: list[torch.Tensor] = []
        self.flag_indices: list[int] = []
        side_plans = [q_b.plan]
        if self.has_indexer:
            if index_query.encoded is not None or index_query.bias is not None or index_weight.bias is not None:
                raise ValueError("overlapped indexer requires unbiased a16 index_query and index_weight")
            vals, sc, gain, fp4 = _weight_parts(index_query.weight)
            if sc.dtype == torch.float8_e8m0fnu:
                sc = sc.view(torch.uint8)
            self.iq_weights = (vals, sc)
            self.iq_gain = gain
            self.iq_act_scale = index_query.activation_scale
            self.iq_scale_kind = ("none", "multiplier", "reciprocal").index(
                index_query.weight.global_scale_kind if fp4 else (
                    getattr(index_query.weight, "global_scale_kind", "multiplier") if gain is not None else "none"
                ))
            self.iw_weight = index_weight.weight
            side_plans.extend((index_query.plan, index_weight.plan))
            self.handle = next(_AUX_INDEXED_HANDLES)
            _AUX_INDEXED_OWNERS[self.handle] = self
            weakref.finalize(self, _PENDING_INDEX_EVENTS.pop, self.handle, None)
            if q_b.output.device.type == "cuda":
                with torch.cuda.device(q_b.output.device):
                    self.index_ready_event = torch.cuda.Event()
                    self.index_ready_event.record(self.stream)
            self.selector_plans = tuple(selector.plan for selector in self.selectors)
            for selector_plan in self.selector_plans:
                workspace.register_parallel(selector_plan, q_b.plan)
        for main in parallel_plans:
            for side in side_plans:
                workspace.register_parallel(main, side)
        self.side_plans = tuple(side_plans)
        register_finalizer(session, self._refresh, workspace=workspace)

    def _refresh(self):
        if self.arena is None or self._functional:
            return
        main_bytes = max(plan.memory_requirements().scratch_nbytes for plan in self.parallel_plans)
        side_bytes = max(plan.memory_requirements().scratch_nbytes for plan in self.side_plans)
        _, self.workspace = self.arena.views(((main_bytes,), torch.uint8), ((side_bytes,), torch.uint8))
        if self.selector_plans:
            sel_bytes = max(plan.memory_requirements().scratch_nbytes for plan in self.selector_plans)
            q_bytes = self.q_b.plan.memory_requirements().scratch_nbytes
            _, self.q_workspace = self.arena.views(((sel_bytes,), torch.uint8), ((q_bytes,), torch.uint8))

    def functional(self, *, session):
        self._functional = True
        self.q_layout = (tuple(self.q_b.output.shape), tuple(self.q_b.output.stride()), self.q_b.output.dtype)
        self.q_owner = self.q_b.functional(session=session)
        if self.has_indexer:
            self.iq_layout = (tuple(self.index_query.output.shape),
                              tuple(self.index_query.output.stride()), self.index_query.output.dtype)
            self.iw_layout = (tuple(self.index_weight.output.shape),
                              tuple(self.index_weight.output.stride()), self.index_weight.output.dtype)
            self.iq_owner = self.index_query.functional(session=session)
            self.iw_owner = self.index_weight.functional(session=session)
            total_rows = self.iq_layout[0][0]
            self.selector_slices = tuple(
                (i * self.selector_rows, min(total_rows, (i + 1) * self.selector_rows))
                for i in range(len(self.selectors)))
            self.selector_owners = tuple(sel.functional(session=session) for sel in self.selectors)
        register_finalizer(session, self._finalize_functional)
        return self

    def _finalize_functional(self):
        self.q_handle = self.q_owner.plan.handle
        self.q_flags = ensure_persistent_flags(self.q_owner)
        side_plans = [self.q_owner.plan]
        if self.q_preencoded:
            register_dense_gemm_rope(
                self.q_owner.plan, head_dim=self.q_head_dim, rope_dim=self.rope_dim, rope_split=True
            )
        elif not register_tc_gemv_rope(
            self.q_owner.plan, head_dim=self.q_head_dim, rope_dim=self.rope_dim
        ):
            register_dense_gemm_rope(
                self.q_owner.plan, head_dim=self.q_head_dim, rope_dim=self.rope_dim, rope_split=True
            )
        if self.has_indexer:
            self.iq_handle = self.iq_owner.plan.handle
            self.iw_handle = self.iw_owner.plan.handle
            iq_flags = ensure_persistent_flags(self.iq_owner)
            iw_flags = ensure_persistent_flags(self.iw_owner)
            self.flag_tensors, self.flag_indices = pack_persistent_flags((self.q_flags, iq_flags, iw_flags))
            if not register_tc_gemv_rope(
                self.iq_owner.plan, head_dim=self.iq_head_dim, rope_dim=self.rope_dim
            ):
                register_dense_gemm_rope(
                    self.iq_owner.plan, head_dim=self.iq_head_dim, rope_dim=self.rope_dim, rope_split=True
                )
            side_plans.extend((self.iq_owner.plan, self.iw_owner.plan))
            self.selector_handles = [sel.plan.handle for sel in self.selector_owners]
            self.selector_starts = [a for a, _ in self.selector_slices]
            self.selector_ends = [b for _, b in self.selector_slices]
            self.quant_layouts = tuple(
                (sel.layouts["q_mxfp4"], sel.layouts["q_scales"]) for sel in self.selector_owners)
        self.side_plans = tuple(side_plans)
        self.workspace_nbytes = max(plan.memory_requirements().scratch_nbytes for plan in self.side_plans)
        self.q_b = self.index_query = self.index_weight = self.selectors = None
        self.parallel_plans = self.selector_plans = self.arena = self.workspace = self.q_workspace = None

    def start(self, query_low, source, layer_angles, *, index_angles=None, encoded_bases=None, anchors=()):
        device = query_low.device
        q_out = torch.empty_strided(self.q_layout[0], self.q_layout[1], dtype=self.q_layout[2], device=device)
        workspace = torch.empty(self.workspace_nbytes, dtype=torch.uint8, device=device)
        if self.has_indexer:
            iq_out = torch.empty_strided(self.iq_layout[0], self.iq_layout[1], dtype=self.iq_layout[2], device=device)
            iw_out = torch.empty_strided(self.iw_layout[0], self.iw_layout[1], dtype=self.iw_layout[2], device=device)
            packed_list = [torch.empty_strided(pl[0], pl[1], dtype=pl[2], device=device) for pl, _ in self.quant_layouts]
            scales_list = [torch.empty_strided(sl[0], sl[1], dtype=sl[2], device=device) for _, sl in self.quant_layouts]
            q_vb = None if encoded_bases is None else encoded_bases[0]
            q_mb = None if encoded_bases is None else encoded_bases[2]
            flag_tensors = getattr(self, "flag_tensors", None)
            if flag_tensors:
                _start_attn_aux_indexed_flags(
                    query_low, source, layer_angles, index_angles,
                    self.q_weights[0], self.q_weights[1], self.q_gain, self.q_act_scale,
                    self.q_scale_kind, self.q_handle, q_vb, q_mb,
                    self.iq_weights[0], self.iq_weights[1], self.iq_gain, self.iq_act_scale,
                    self.iq_scale_kind, self.iq_handle,
                    self.iw_weight, self.iw_handle,
                    q_out, iq_out, iw_out, packed_list, scales_list,
                    self.selector_handles, self.selector_starts, self.selector_ends,
                    workspace, flag_tensors, self.flag_indices,
                    self.q_head_dim, self.iq_head_dim, self.rope_dim,
                    float(128 ** -.5 * 32 ** -.5), self.stream_handle, self.handle, self.short_rows)
            else:
                _start_attn_aux_indexed(
                    query_low, source, layer_angles, index_angles,
                    self.q_weights[0], self.q_weights[1], self.q_gain, self.q_act_scale,
                    self.q_scale_kind, self.q_handle, q_vb, q_mb,
                    self.iq_weights[0], self.iq_weights[1], self.iq_gain, self.iq_act_scale,
                    self.iq_scale_kind, self.iq_handle,
                    self.iw_weight, self.iw_handle,
                    q_out, iq_out, iw_out, packed_list, scales_list,
                    self.selector_handles, self.selector_starts, self.selector_ends,
                    workspace, self.q_head_dim, self.iq_head_dim, self.rope_dim,
                    float(128 ** -.5 * 32 ** -.5), self.stream_handle, self.handle, self.short_rows)
            order_barrier(query_low, [q_out])
            if source is not None:
                order_barrier(source, [q_out])
            for anchor in anchors:
                order_barrier(anchor, [q_out])
            return (query_low, source, layer_angles, index_angles, encoded_bases,
                    q_out, iq_out, iw_out, packed_list, scales_list, workspace)
        if self.q_preencoded:
            if encoded_bases is None:
                raise ValueError("preencoded attention overlap requires runtime encoded bases")
            _start_attn_preencoded_rope(query_low, self.q_weights[0], self.q_weights[1], q_out,
                                        *encoded_bases, layer_angles, workspace, self.q_handle,
                                        self.q_head_dim, self.rope_dim, self.stream_handle, self.short_rows)
        else:
            q_flags = getattr(self, "q_flags", None)
            if q_flags is not None:
                _start_attn_q_rope_flags(
                    query_low, self.q_weights[0], self.q_weights[1], self.q_gain,
                    self.q_act_scale, self.q_scale_kind, q_out, layer_angles,
                    workspace, q_flags, self.q_handle, self.q_head_dim, self.rope_dim, self.stream_handle)
            else:
                _start_attn_q_rope(query_low, self.q_weights[0], self.q_weights[1], self.q_gain,
                                   self.q_act_scale, self.q_scale_kind, q_out, layer_angles,
                                   workspace, self.q_handle, self.q_head_dim, self.rope_dim, self.stream_handle)
        order_barrier(query_low, [q_out])
        if source is not None:
            order_barrier(source, [q_out])
        for anchor in anchors:
            order_barrier(anchor, [q_out])
        return (query_low, layer_angles, encoded_bases, q_out, workspace)

    def finish_indexer(self, pending, dependency, *, global_dependency=None):
        """Wait for auxiliary indexer preparation while q_b (+ RoPE) continues overlapping."""
        if not self.has_indexer:
            raise RuntimeError("finish_indexer requires an overlapped indexer branch")
        (query_low, source, _layer_angles, index_angles, _encoded_bases,
         _q_out, iq_out, iw_out, packed_list, scales_list, _workspace) = pending
        _join_attn_aux_indexer(
            query_low, source, index_angles,
            dependency, dependency if global_dependency is None else global_dependency,
            iq_out, iw_out, packed_list, scales_list, self.stream_handle, self.handle)
        return iq_out, iw_out, tuple(zip(packed_list, scales_list, strict=True))

    def finish(self, pending, dependency, *, global_dependency=None):
        if self.has_indexer:
            (query_low, _source, layer_angles, _index_angles, encoded_bases,
             q_out, _iq_out, _iw_out, _packed_list, _scales_list, workspace) = pending
            q_vb = None if encoded_bases is None else encoded_bases[0]
            q_rb = None if encoded_bases is None else encoded_bases[1]
            q_mb = None if encoded_bases is None else encoded_bases[2]
            flag_tensors = getattr(self, "flag_tensors", None)
            if flag_tensors:
                _join_attn_aux_indexed_flags(
                    query_low, layer_angles, dependency,
                    q_vb, q_rb, q_mb, q_out, workspace, flag_tensors, self.stream_handle, self.handle)
            else:
                _join_attn_aux_indexed(
                    query_low, layer_angles, dependency,
                    q_vb, q_rb, q_mb, q_out, workspace, self.stream_handle, self.handle)
            return q_out
        query_low, layer_angles, encoded_bases, q_out, workspace = pending
        if self.q_preencoded:
            _join_attn_preencoded_rope(query_low, layer_angles, dependency, q_out,
                                       *encoded_bases, workspace, self.stream_handle)
        else:
            q_flags = getattr(self, "q_flags", None)
            if q_flags is not None:
                _join_attn_q_rope_flags(
                    query_low, layer_angles, dependency, q_out, workspace, q_flags, self.stream_handle)
            else:
                _join_attn_q_rope(query_low, layer_angles, dependency, q_out, workspace, self.stream_handle)
        return q_out
