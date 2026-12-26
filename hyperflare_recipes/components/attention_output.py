# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Prepared grouped low-rank attention output projection through b12x."""

from __future__ import annotations

import torch
from b12x.gemm import wo_projection
from b12x.preparation import PreparedCall, plan_from_handle

from hyperflare_recipes.components import packed_output
from hyperflare_recipes.fixtures.resources import candidate_inputs, restore_seed
from ignition.preparation.scratch import planned_scratch, prime_owners
from ignition.preparation.tensor_metadata import record_numeric_tensor
from ignition.preparation.tuning import declare, register_finalizer

_WO_MICRO_CHUNK_MIN_ROWS = 3072


class _BenchmarkFixture:
    __slots__ = ("items", "__weakref__")

    def __init__(self, *items):
        self.items = items


def _make_seeded_operand(source_like):
    generator = torch.Generator(device=source_like.device).manual_seed(4121)
    raw = torch.randn(
        source_like.shape, dtype=source_like.dtype, device=source_like.device, generator=generator
    ).mul_(0.125)
    values = raw if source_like.is_contiguous() else torch.empty_like(source_like).copy_(raw)
    seed = torch.empty_strided(
        values.shape,
        values.stride(),
        dtype=values.dtype,
        device="cpu",
        pin_memory=values.is_cuda,
    )
    seed.copy_(values)
    return values, seed


def supports_wo_prequantized_out() -> bool:
    """Return True when b12x wo_projection exposes prequantized MXFP8 WO handoff."""
    return bool(
        getattr(wo_projection, "WO_PROJECTION_SUPPORTS_PREQUANTIZED_OUT", False)
        and hasattr(wo_projection, "run_prequantized_out")
        and hasattr(wo_projection, "run_prequantized_out_op")
        and hasattr(wo_projection, "prequantized_x_q_views")
        and hasattr(wo_projection, "supports_prequantized")
    )


def supports_wo_split_ab() -> bool:
    """Return True when b12x wo_projection exposes split wo_a / wo_b execution."""
    return bool(
        hasattr(wo_projection, "run_prequantized_wo_a")
        and hasattr(wo_projection, "run_prequantized_wo_b")
        and hasattr(wo_projection, "prequantized_x_q_views")
    )


def _wo_matrix_from_parts(
    values: torch.Tensor,
    scale_mma: torch.Tensor,
    scale_rows: torch.Tensor | None,
    tiled: torch.Tensor | None,
) -> wo_projection.MXFP8Rows:
    return wo_projection.MXFP8Rows(
        values,
        None if scale_rows is None else scale_rows.view(torch.float8_e8m0fnu),
        scale_mma.view(torch.float8_e8m0fnu),
        tiled,
    )


def _wo_weights_from_parts(
    weights: list[torch.Tensor],
    scale_rows_a: torch.Tensor | None,
    scale_rows_b: torch.Tensor | None,
    tiled_a: torch.Tensor | None,
    tiled_b: torch.Tensor | None,
    plan,
) -> wo_projection.Weights:
    q = plan.query
    return wo_projection.Weights(
        _wo_matrix_from_parts(weights[0], weights[1], scale_rows_a, tiled_a),
        _wo_matrix_from_parts(weights[2], weights[3], scale_rows_b, tiled_b),
        q.groups,
        q.group_width,
        q.rank,
        q.hidden,
        q.sfb_k_replicated,
    )


@torch.library.custom_op("flare::wo_projection_inv_rope_padded_out", mutates_args=("out", "scratch", "flags"))
def _wo_inv_rope_padded_out(
    o: torch.Tensor,
    positions: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    weights: list[torch.Tensor],
    scale_rows_a: torch.Tensor | None,
    scale_rows_b: torch.Tensor | None,
    tiled_a: torch.Tensor | None,
    tiled_b: torch.Tensor | None,
    out: torch.Tensor,
    scratch: torch.Tensor,
    flags: list[torch.Tensor],
    has_woa_flags: bool,
    has_wob_flags: bool,
    handle: int,
) -> None:
    plan = plan_from_handle(handle)
    packed = _wo_weights_from_parts(weights, scale_rows_a, scale_rows_b, tiled_a, tiled_b, plan)
    rows = o.shape[0]
    flag_kwargs = {}
    idx = 0
    if has_woa_flags:
        flag_kwargs["woa_flags"] = flags[idx]
        idx += 1
    if has_wob_flags:
        flag_kwargs["wob_flags"] = flags[idx]
        idx += 1
    if idx != len(flags):
        raise ValueError("WO persistent flags list length differs from flag indicators")
    wo_projection.run_inv_rope_out(
        o,
        positions,
        cos_sin_cache,
        packed,
        out=out[:rows],
        scratch=scratch,
        plan=plan,
        **flag_kwargs,
    )


@_wo_inv_rope_padded_out.register_fake
def _wo_inv_rope_padded_out_fake(
    o, positions, cos_sin_cache, weights, scale_rows_a, scale_rows_b, tiled_a, tiled_b, out, scratch,
    flags, has_woa_flags, has_wob_flags, handle,
) -> None:
    pass


def _run_inv_rope_padded_out(
    o, positions, cos_sin_cache, weights, *, out, scratch, plan, woa_flags=None, wob_flags=None
):
    operands = [
        tensor
        for packed in (weights.wo_a, weights.wo_b)
        for tensor in (packed.values, packed.scale_mma.view(torch.uint8))
    ]
    scale_rows_a = None if weights.wo_a.scale_rows is None else weights.wo_a.scale_rows.view(torch.uint8)
    scale_rows_b = None if weights.wo_b.scale_rows is None else weights.wo_b.scale_rows.view(torch.uint8)
    flags: list[torch.Tensor] = []
    has_woa_flags = woa_flags is not None
    has_wob_flags = wob_flags is not None
    if has_woa_flags:
        flags.append(woa_flags)
    if has_wob_flags:
        flags.append(wob_flags)
    _wo_inv_rope_padded_out(
        o,
        positions,
        cos_sin_cache,
        operands,
        scale_rows_a,
        scale_rows_b,
        weights.wo_a.values_tiled,
        weights.wo_b.values_tiled,
        out,
        scratch,
        flags,
        has_woa_flags,
        has_wob_flags,
        plan.handle,
    )
    return out


@torch.library.custom_op("flare::wo_projection_prequantized_scratch_out", mutates_args=("out", "scratch"))
def _wo_prequantized_scratch_out(
    weights: list[torch.Tensor],
    scale_rows_a: torch.Tensor | None,
    scale_rows_b: torch.Tensor | None,
    tiled_a: torch.Tensor | None,
    tiled_b: torch.Tensor | None,
    out: torch.Tensor,
    scratch: torch.Tensor,
    rows: int,
    handle: int,
) -> None:
    plan = plan_from_handle(handle)
    x_q_values, x_q_scale_mma = wo_projection.prequantized_x_q_views(plan, scratch=scratch, tokens=int(rows))
    dst = out[:rows] if out.shape[0] > rows else out
    wo_projection.run_prequantized_out_op(
        x_q_values,
        None,
        x_q_scale_mma.view(torch.uint8),
        weights,
        scale_rows_a,
        scale_rows_b,
        tiled_a,
        tiled_b,
        dst,
        scratch,
        handle,
        False,
    )


@_wo_prequantized_scratch_out.register_fake
def _wo_prequantized_scratch_out_fake(
    weights, scale_rows_a, scale_rows_b, tiled_a, tiled_b, out, scratch, rows, handle
) -> None:
    pass


def _run_prequantized_scratch_out(weights, *, out, scratch, rows: int, plan):
    operands = [
        tensor
        for packed in (weights.wo_a, weights.wo_b)
        for tensor in (packed.values, packed.scale_mma.view(torch.uint8))
    ]
    scale_rows_a = None if weights.wo_a.scale_rows is None else weights.wo_a.scale_rows.view(torch.uint8)
    scale_rows_b = None if weights.wo_b.scale_rows is None else weights.wo_b.scale_rows.view(torch.uint8)
    _wo_prequantized_scratch_out(
        operands,
        scale_rows_a,
        scale_rows_b,
        weights.wo_a.values_tiled,
        weights.wo_b.values_tiled,
        out,
        scratch,
        int(rows),
        plan.handle,
    )
    return out


@torch.library.custom_op("flare::wo_projection_prequantized_scratch_wo_a", mutates_args=("scratch",))
def _wo_prequantized_scratch_wo_a(
    wo_a_values: torch.Tensor,
    wo_a_scale_mma: torch.Tensor,
    scale_rows_a: torch.Tensor | None,
    tiled_a: torch.Tensor | None,
    scratch: torch.Tensor,
    rows: int,
    handle: int,
) -> None:
    plan = plan_from_handle(handle)
    x_q_values, x_q_scale_mma = wo_projection.prequantized_x_q_views(plan, scratch=scratch, tokens=int(rows))
    wo_a = _wo_matrix_from_parts(wo_a_values, wo_a_scale_mma, scale_rows_a, tiled_a)
    wo_projection.run_prequantized_wo_a(
        x_q_values,
        x_q_scale_mma,
        wo_a,
        scratch=scratch,
        plan=plan,
    )


@_wo_prequantized_scratch_wo_a.register_fake
def _wo_prequantized_scratch_wo_a_fake(
    wo_a_values, wo_a_scale_mma, scale_rows_a, tiled_a, scratch, rows, handle
) -> None:
    pass


def _run_prequantized_scratch_wo_a(wo_a, *, scratch, rows: int, plan) -> torch.Tensor:
    scale_rows_a = None if wo_a.scale_rows is None else wo_a.scale_rows.view(torch.uint8)
    _wo_prequantized_scratch_wo_a(
        wo_a.values,
        wo_a.scale_mma.view(torch.uint8),
        scale_rows_a,
        wo_a.values_tiled,
        scratch,
        int(rows),
        plan.handle,
    )
    return scratch[:1]


@torch.library.custom_op("flare::wo_projection_prequantized_scratch_wo_b", mutates_args=("out",))
def _wo_prequantized_scratch_wo_b(
    wo_a_dep: torch.Tensor,
    wo_b_values: torch.Tensor,
    wo_b_scale_mma: torch.Tensor,
    scale_rows_b: torch.Tensor | None,
    tiled_b: torch.Tensor | None,
    out: torch.Tensor,
    scratch: torch.Tensor,
    rows: int,
    handle: int,
) -> None:
    plan = plan_from_handle(handle)
    wo_b = _wo_matrix_from_parts(wo_b_values, wo_b_scale_mma, scale_rows_b, tiled_b)
    dst = out[:rows] if out.shape[0] > rows else out
    wo_projection.run_prequantized_wo_b(
        wo_a_dep,
        wo_b,
        out=dst,
        scratch=scratch,
        plan=plan,
    )


@_wo_prequantized_scratch_wo_b.register_fake
def _wo_prequantized_scratch_wo_b_fake(
    wo_a_dep, wo_b_values, wo_b_scale_mma, scale_rows_b, tiled_b, out, scratch, rows, handle
) -> None:
    pass


def _run_prequantized_scratch_wo_b(wo_a_dep, wo_b, *, out, scratch, rows: int, plan) -> torch.Tensor:
    scale_rows_b = None if wo_b.scale_rows is None else wo_b.scale_rows.view(torch.uint8)
    _wo_prequantized_scratch_wo_b(
        wo_a_dep,
        wo_b.values,
        wo_b.scale_mma.view(torch.uint8),
        scale_rows_b,
        wo_b.values_tiled,
        out,
        scratch,
        int(rows),
        plan.handle,
    )
    return out


class PreparedGroupedOutputProjection:
    def __init__(
        self,
        source,
        weights,
        output,
        *,
        session,
        name,
        workspace,
        inv_rope=False,
        heads_per_group=None,
        nope_dim=448,
        rope_dim=64,
        positions=None,
        cos_sin_cache=None,
        prequantized=False,
        prequantized_input=False,
        wo_micro_chunk: bool = False,
    ):
        self.weights, self.output, self.workspace = weights, output, workspace
        self.prequantized = bool(prequantized)
        self.prequantized_input = bool(prequantized_input)
        self.inv_rope = bool(inv_rope)
        if self.prequantized and self.inv_rope:
            raise ValueError("prequantized grouped output projection cannot combine with inv_rope=True")
        self._fused_inv_rope = self.inv_rope and hasattr(wo_projection, "run_inv_rope_out")
        if self.prequantized:
            if not (
                hasattr(wo_projection, "run_prequantized_out")
                and hasattr(wo_projection, "input_rows_from_bases")
                and hasattr(wo_projection, "input_storage_shapes")
            ):
                raise ValueError(
                    "installed b12x wo_projection does not support prequantized grouped output projection"
                )
            if isinstance(source, tuple):
                x_q = wo_projection.input_rows_from_bases(*source, groups=weights.groups)
            else:
                x_q = source
            tokens = int(x_q.values.shape[0])
            device = x_q.values.device
            if int(x_q.values.shape[1]) != int(weights.group_width) or tokens != int(output.shape[0]):
                raise ValueError("prequantized attention output geometry does not match packed WO weights")
            invocation = {"operation": "prequantized"}
        elif self.inv_rope:
            if (
                heads_per_group is None
                or positions is None
                or cos_sin_cache is None
                or source.ndim != 3
                or source.shape[1:] != (weights.groups * heads_per_group, nope_dim + rope_dim)
                or heads_per_group * (nope_dim + rope_dim) != weights.group_width
            ):
                raise ValueError("inverse-RoPE attention output geometry does not match packed WO weights")
            tokens, device = source.shape[0], source.device
            self.positions = positions
            self.cos_sin_cache = cos_sin_cache
            self.heads_per_group = int(heads_per_group)
            self.nope_dim = int(nope_dim)
            self.rope_dim = int(rope_dim)
            if not self._fused_inv_rope and self.rope_dim != 64:
                raise ValueError("unfused inverse-RoPE fallback requires rope_dim == 64")
            if self._fused_inv_rope:
                invocation = {
                    "operation": "inv_rope",
                    "heads_per_group": int(heads_per_group),
                    "nope_dim": int(nope_dim),
                    "rope_dim": int(rope_dim),
                    "positions_dtype": str(positions.dtype).removeprefix("torch."),
                    "cos_sin_dtype": str(cos_sin_cache.dtype).removeprefix("torch."),
                }
            else:
                invocation = {}
        else:
            if source.shape[1:] != (weights.groups, weights.group_width):
                raise ValueError("attention output must match the packed projection groups and head width")
            tokens, device = source.shape[0], source.device
            invocation = {}
        self.device = device
        self.woa_persistent_flags: torch.Tensor | None = None
        self.wob_persistent_flags: torch.Tensor | None = None
        self._persistent_flags_finalized: bool = False
        self.micro_chunks = (
            2
            if (
                not self.prequantized
                and not self.prequantized_input
                and bool(wo_micro_chunk)
                and tokens >= _WO_MICRO_CHUNK_MIN_ROWS
                and tokens % 2 == 0
                and (self._fused_inv_rope or not self.inv_rope)
            )
            else 1
        )
        self.micro_rows = tokens // self.micro_chunks
        plan_source = source[: self.micro_rows] if self.micro_chunks > 1 else source
        plan_output = output[: self.micro_rows] if self.micro_chunks > 1 else output
        plan_positions = positions[: self.micro_rows] if (self.inv_rope and self.micro_chunks > 1) else positions
        self.plan = wo_projection.plan(
            wo_projection.Caps(
                device=device,
                max_tokens=self.micro_rows,
                groups=weights.groups,
                group_width=weights.group_width,
                rank=weights.rank,
                hidden=weights.hidden,
            ),
            invocation=invocation,
        )
        self.operands = [
            tensor
            for packed in (weights.wo_a, weights.wo_b)
            for tensor in (
                packed.values,
                *((packed.scale_rows.view(torch.uint8),) if packed.scale_rows is not None else ()),
                packed.scale_mma.view(torch.uint8),
            )
        ]
        for tensor in self.operands:
            record_numeric_tensor(tensor)

        if self.prequantized:
            def call(state, rows, out, *, produce=None, owners=(), prime=()):
                scratch = planned_scratch(state.scratch_specs(), workspace)
                return PreparedCall(
                    run=lambda: state.run_prequantized(x_q=rows, weights=weights, scratch=scratch, out=out),
                    output=out, produce=produce,
                    owners=(*owners, weights, *prime_owners(workspace, scratch, *prime)))

            def _make_prequant_fixture():
                generator = torch.Generator(device=device).manual_seed(4121)
                val_shape, sr_shape, sm_shape = wo_projection.input_storage_shapes(
                    tokens, weights.groups, weights.group_width)
                seed_vals = (
                    torch.randn(val_shape, dtype=torch.bfloat16, device=device, generator=generator) * 16
                ).to(torch.float8_e4m3fn)
                vals = torch.empty_like(seed_vals)
                sr = torch.full(sr_shape, 120, dtype=torch.uint8, device=device)
                sm = torch.full(sm_shape, 120, dtype=torch.uint8, device=device)
                rows = wo_projection.input_rows_from_bases(vals, sr, sm, groups=weights.groups)
                out = torch.empty_like(output)
                return _BenchmarkFixture(vals, sr, sm, seed_vals, rows, out)

            prequant_fixture = candidate_inputs(_make_prequant_fixture, session=session)

            def benchmark(state):
                holder = prequant_fixture()
                vals, sr, sm, seed_vals, rows, out = holder.items
                return call(state, rows, out, produce=lambda: vals.copy_(seed_vals),
                    owners=(holder,))

            declare(session, (self.plan.request(name=name,
                prepare_call=lambda state: call(state, x_q, output, prime=(x_q,)),
                benchmark_call=benchmark),))
        elif self._fused_inv_rope:
            def call(state, values, pos, cs, out, *, produce=None, owners=(), persistent_flags=True):
                scratch = planned_scratch(state.scratch_specs(), workspace)
                bind_extra = (
                    {"persistent_flags": persistent_flags}
                    if hasattr(wo_projection, "allocate_persistent_flags")
                    else {}
                )
                binding = state.bind_inv_rope(
                    o=values,
                    positions=pos,
                    cos_sin_cache=cs,
                    weights=weights,
                    heads_per_group=self.heads_per_group,
                    nope_dim=self.nope_dim,
                    rope_dim=self.rope_dim,
                    scratch=scratch,
                    out=out,
                    **bind_extra,
                )
                return PreparedCall(
                    run=lambda: state.run_inv_rope(binding),
                    output=out,
                    produce=produce,
                    owners=(*owners, weights, *prime_owners(workspace, scratch, binding)),
                )

            def _make_inv_rope_fixture():
                values, seed = _make_seeded_operand(plan_source)
                out = torch.empty_like(plan_output)
                pos = torch.arange(plan_source.shape[0], dtype=positions.dtype, device=plan_source.device)
                cs = torch.zeros(cos_sin_cache.shape, dtype=cos_sin_cache.dtype, device=plan_source.device)
                cs[:, : self.rope_dim // 2].fill_(1.0)
                return _BenchmarkFixture(values, out, seed, pos, cs)

            inv_rope_fixture = candidate_inputs(_make_inv_rope_fixture, session=session)

            def benchmark(state):
                holder = inv_rope_fixture()
                values, out, seed, pos, cs = holder.items
                return call(state, values, pos, cs, out, produce=lambda: restore_seed(values, seed), owners=(holder,))

            declare(
                session,
                (
                    self.plan.request(
                        name=name,
                        prepare_call=lambda state: call(
                            state, plan_source, plan_positions, cos_sin_cache, plan_output,
                            persistent_flags=False,
                        ),
                        benchmark_call=benchmark,
                    ),
                ),
            )
        else:
            plain_source = (
                plan_source.view(plan_source.shape[0], weights.groups, weights.group_width)
                if self.inv_rope
                else plan_source
            )

            def call(state, values, out, *, produce=None, owners=(), persistent_flags=True):
                scratch = planned_scratch(state.scratch_specs(), workspace)
                bind_extra = (
                    {"persistent_flags": persistent_flags}
                    if hasattr(wo_projection, "allocate_persistent_flags")
                    else {}
                )
                binding = state.bind(
                    source_tgd=values, weights=weights, scratch=scratch, out=out, **bind_extra
                )
                return PreparedCall(
                    run=lambda: state.run(binding),
                    output=out,
                    produce=produce,
                    owners=(*owners, weights, *prime_owners(workspace, scratch, binding)),
                )

            def _make_plain_fixture():
                values, seed = _make_seeded_operand(plain_source)
                out = torch.empty_like(plan_output)
                return _BenchmarkFixture(values, out, seed)

            plain_fixture = candidate_inputs(_make_plain_fixture, session=session)

            def benchmark(state):
                holder = plain_fixture()
                values, out, seed = holder.items
                return call(state, values, out, produce=lambda: restore_seed(values, seed), owners=(holder,))

            declare(
                session,
                (
                    self.plan.request(
                        name=name,
                        prepare_call=lambda state: call(state, plain_source, plan_output, persistent_flags=False),
                        benchmark_call=benchmark,
                    ),
                ),
            )
        register_finalizer(session, self.rebind, workspace=workspace)
        register_finalizer(session, self._finalize_persistent_flags)

    def _finalize_persistent_flags(self) -> None:
        """Allocate dedicated per-instance pre-zeroed persistent flags for split-K A16 WO TC-GEMV."""
        if (
            getattr(self, "_persistent_flags_finalized", False)
            or getattr(self, "prequantized", False)
            or getattr(self, "woa_persistent_flags", None) is not None
            or getattr(self, "wob_persistent_flags", None) is not None
        ):
            return
        device = getattr(self, "device", None)
        if device is None or device.type != "cuda":
            return
        if not hasattr(wo_projection, "allocate_persistent_flags"):
            self._persistent_flags_finalized = True
            return
        from ignition.preparation.persistent import persistent_zeros

        woa_probe, wob_probe = wo_projection.allocate_persistent_flags(self.plan, device=device)
        if woa_probe is not None:
            self.woa_persistent_flags = persistent_zeros(woa_probe.shape, woa_probe.dtype, device)
        if wob_probe is not None:
            self.wob_persistent_flags = persistent_zeros(wob_probe.shape, wob_probe.dtype, device)
        del woa_probe, wob_probe
        self._persistent_flags_finalized = True

    def rebind(self):
        self.scratch = planned_scratch(self.plan.scratch_specs(), self.workspace)

    def supports_prequantized(self) -> bool:
        if not supports_wo_prequantized_out():
            return False
        return bool(wo_projection.supports_prequantized(self.plan, self.device))

    def allocate_scratch(self, device) -> torch.Tensor:
        if self.scratch is not None:
            return self.scratch
        scratch, = (torch.empty(shape, dtype=dtype, device=device) for shape, dtype in self.scratch_layout)
        return scratch

    def supports_split_wo_ab(self, *, prequantized: bool | None = None) -> bool:
        use_preq = self.prequantized_input if prequantized is None else bool(prequantized)
        if getattr(self, "micro_chunks", 1) != 1:
            return False
        if not supports_wo_split_ab():
            return False
        if use_preq:
            return True
        if not hasattr(wo_projection, "run_wo_b"):
            return False
        if self._fused_inv_rope:
            return hasattr(wo_projection, "run_inv_rope_wo_a")
        if self.inv_rope:
            return False
        return hasattr(wo_projection, "run_wo_a")

    def run_prequantized_split(self, scratch, *, wo_a, finish_wo_b_fn, pad_rows=None):
        if getattr(self, "micro_chunks", 1) != 1:
            raise ValueError(
                f"run_prequantized_split requires micro_chunks == 1 (wo_micro_chunk=False), "
                f"got micro_chunks={self.micro_chunks}"
            )
        output = self.output
        if output is None:
            shape, stride, dtype = self.output_layout
            rows = int(shape[0])
        else:
            rows = int(output.shape[0])
        wo_a_dep = _run_prequantized_scratch_wo_a(wo_a, scratch=scratch, rows=rows, plan=self.plan)
        wo_b = finish_wo_b_fn(wo_a_dep)
        if output is None:
            shape, stride, dtype = self.output_layout
            if pad_rows is not None and pad_rows > rows and len(shape) == 2:
                output = torch.empty((pad_rows, shape[1]), dtype=dtype, device=scratch.device)
            else:
                output = torch.empty_strided(shape, stride, dtype=dtype, device=scratch.device)
        return _run_prequantized_scratch_wo_b(wo_a_dep, wo_b, out=output, scratch=scratch, rows=rows, plan=self.plan)

    def run_split(self, source, *, wo_a, finish_wo_b_fn, positions=None, cos_sin_cache=None, pad_rows=None):
        if getattr(self, "micro_chunks", 1) != 1:
            raise ValueError(
                f"run_split requires micro_chunks == 1 (wo_micro_chunk=False), "
                f"got micro_chunks={self.micro_chunks}"
            )
        output, scratch = self.output, self.scratch
        if scratch is None:
            scratch, = (torch.empty(shape, dtype=dtype, device=source.device) for shape, dtype in self.scratch_layout)
        woa_flags = getattr(self, "woa_persistent_flags", None)
        wob_flags = getattr(self, "wob_persistent_flags", None)
        woa_extra = {} if woa_flags is None else {"flags": woa_flags}
        wob_extra = {} if wob_flags is None else {"flags": wob_flags}
        if self._fused_inv_rope:
            pos = self.positions if positions is None else positions
            cs = self.cos_sin_cache if cos_sin_cache is None else cos_sin_cache
            wo_a_dep = wo_projection.run_inv_rope_wo_a(
                source, pos, cs, wo_a, scratch=scratch, plan=self.plan, **woa_extra
            )
        else:
            wo_a_dep = wo_projection.run_wo_a(source, wo_a, scratch=scratch, plan=self.plan, **woa_extra)
        wo_b = finish_wo_b_fn(wo_a_dep)
        if output is None:
            shape, stride, dtype = self.output_layout
            rows = int(shape[0])
            if pad_rows is not None and pad_rows > rows and len(shape) == 2:
                output = torch.empty((pad_rows, shape[1]), dtype=dtype, device=source.device)
            else:
                output = torch.empty_strided(shape, stride, dtype=dtype, device=source.device)
        else:
            rows = int(output.shape[0])
        dst = output[:rows] if output.shape[0] > rows else output
        wo_projection.run_wo_b(wo_a_dep, wo_b, out=dst, scratch=scratch, plan=self.plan, **wob_extra)
        return output

    def run_prequantized(self, scratch, *, pad_rows=None, weights=None):
        if getattr(self, "micro_chunks", 1) != 1:
            raise ValueError(
                f"run_prequantized requires micro_chunks == 1 (wo_micro_chunk=False), "
                f"got micro_chunks={self.micro_chunks}"
            )
        w = self.weights if weights is None else weights
        if getattr(self, "packed_output", False):
            w = packed_output.restore(w)
        output = self.output
        if output is None:
            shape, stride, dtype = self.output_layout
            rows = int(shape[0])
            if pad_rows is not None and pad_rows > rows and len(shape) == 2:
                output = torch.empty((pad_rows, shape[1]), dtype=dtype, device=scratch.device)
            else:
                output = torch.empty_strided(shape, stride, dtype=dtype, device=scratch.device)
        else:
            rows = int(output.shape[0])
        return _run_prequantized_scratch_out(w, out=output, scratch=scratch, rows=rows, plan=self.plan)

    def functional(self, *, session, release_weight=False):
        self._release_weight = bool(release_weight)
        self.output_layout = (tuple(self.output.shape), tuple(self.output.stride()), self.output.dtype)
        register_finalizer(session, self._finalize_functional)
        return self

    def _finalize_functional(self):
        if getattr(self, "packed_output", False):
            self.packed_bf16 = packed_output.supports_bf16(self)
        self.scratch_layout = tuple((tuple(spec.shape), spec.dtype) for spec in self.plan.scratch_specs())
        self.output = self.workspace = self.scratch = None
        if self.inv_rope:
            self.positions = self.cos_sin_cache = None
        if getattr(self, "_release_weight", False):
            self.weights = None
            self.operands = None

    def __call__(self, source, *, positions=None, cos_sin_cache=None, pad_rows=None, weights=None):
        w = self.weights if weights is None else weights
        output, scratch = self.output, self.scratch
        padded = False
        if output is None:
            device = (
                source.device
                if isinstance(source, torch.Tensor)
                else (source[0].device if isinstance(source, tuple) else source.values.device)
            )
            shape, stride, dtype = self.output_layout
            if pad_rows is not None and pad_rows > shape[0] and self._fused_inv_rope and len(shape) == 2:
                output = torch.empty((pad_rows, shape[1]), dtype=dtype, device=device)
                padded = True
            else:
                output = torch.empty_strided(shape, stride, dtype=dtype, device=device)
            scratch, = (torch.empty(shape, dtype=dtype, device=device) for shape, dtype in self.scratch_layout)
        if getattr(self, "packed_output", False):
            if (self.packed_bf16 and cos_sin_cache is not None and cos_sin_cache.dtype == torch.float32
                    and positions is not None and cos_sin_cache.shape[1] == 64):
                return packed_output.run_bf16(self, source, w, positions, cos_sin_cache, output, scratch)
            w = packed_output.restore(w)
        if self.prequantized:
            wo_projection.run_prequantized_out(source, w, out=output, scratch=scratch, plan=self.plan)
            return output
        flag_kwargs = {}
        woa_flags = getattr(self, "woa_persistent_flags", None)
        wob_flags = getattr(self, "wob_persistent_flags", None)
        if woa_flags is not None:
            flag_kwargs["woa_flags"] = woa_flags
        if wob_flags is not None:
            flag_kwargs["wob_flags"] = wob_flags
        chunks = getattr(self, "micro_chunks", 1)
        if chunks > 1:
            if source.shape[0] % chunks == 0:
                step = source.shape[0] // chunks
                if step > self.micro_rows:
                    raise ValueError(
                        f"micro-chunked WO projection chunk rows ({step}) exceed planned micro_rows ({self.micro_rows})"
                    )
                if self._fused_inv_rope:
                    pos = self.positions if positions is None else positions
                    cs = self.cos_sin_cache if cos_sin_cache is None else cos_sin_cache
                    for chunk_idx in range(chunks):
                        begin = chunk_idx * step
                        end = begin + step
                        wo_projection.run_inv_rope_out(
                            source[begin:end],
                            pos[begin:end],
                            cs,
                            w,
                            out=output[begin:end],
                            scratch=scratch,
                            plan=self.plan,
                            **flag_kwargs,
                        )
                else:
                    for chunk_idx in range(chunks):
                        begin = chunk_idx * step
                        end = begin + step
                        wo_projection.run_out(
                            source[begin:end],
                            w,
                            out=output[begin:end],
                            scratch=scratch,
                            plan=self.plan,
                            **flag_kwargs,
                        )
                return output
            if source.shape[0] > self.micro_rows:
                raise ValueError(
                    f"micro-chunked WO projection (micro_chunks={chunks}, micro_rows={self.micro_rows}) "
                    f"cannot execute {source.shape[0]} rows without divisibility by {chunks}"
                )
        if self._fused_inv_rope:
            pos = self.positions if positions is None else positions
            cs = self.cos_sin_cache if cos_sin_cache is None else cos_sin_cache
            if padded:
                _run_inv_rope_padded_out(
                    source, pos, cs, w, out=output, scratch=scratch, plan=self.plan, **flag_kwargs
                )
            else:
                wo_projection.run_inv_rope_out(
                    source, pos, cs, w, out=output, scratch=scratch, plan=self.plan, **flag_kwargs
                )
        elif self.inv_rope:
            from hyperflare_recipes.components.rotary import _rotate_grouped

            pos = self.positions if positions is None else positions
            cs = self.cos_sin_cache if cos_sin_cache is None else cos_sin_cache
            angles = cs if pos is None else cs.index_select(0, pos.long())
            rotated = source.clone()
            heads = rotated.shape[1]
            per_cta = 8 if heads % 8 == 0 else 4
            torch.library.wrap_triton(_rotate_grouped)[(rotated.shape[0], (heads + per_cta - 1) // per_cta)](
                rotated,
                angles,
                rotated.stride(0),
                rotated.stride(1),
                self.nope_dim,
                heads,
                -1,
                angles.ndim == 2,
                per_cta,
                num_warps=1,
            )
            wo_projection.run_out(
                rotated.view(rotated.shape[0], w.groups, w.group_width),
                w,
                out=output,
                scratch=scratch,
                plan=self.plan,
                **flag_kwargs,
            )
        else:
            wo_projection.run_out(
                source, w, out=output, scratch=scratch, plan=self.plan, **flag_kwargs
            )
        return output
