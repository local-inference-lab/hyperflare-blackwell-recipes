# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Prepared grouped low-rank attention output projection through b12x."""

from __future__ import annotations

import torch
from b12x.gemm import wo_projection
from b12x.preparation import PreparedCall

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
        wo_micro_chunk: bool = False,
    ):
        self.weights, self.output, self.workspace = weights, output, workspace
        self.prequantized = bool(prequantized)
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
        self.micro_chunks = (
            2
            if (
                not self.prequantized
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
            def call(state, values, pos, cs, out, *, produce=None, owners=()):
                scratch = planned_scratch(state.scratch_specs(), workspace)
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
                        prepare_call=lambda state: call(state, plan_source, plan_positions, cos_sin_cache, plan_output),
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

            def call(state, values, out, *, produce=None, owners=()):
                scratch = planned_scratch(state.scratch_specs(), workspace)
                binding = state.bind(source_tgd=values, weights=weights, scratch=scratch, out=out)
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
                        prepare_call=lambda state: call(state, plain_source, plan_output),
                        benchmark_call=benchmark,
                    ),
                ),
            )
        register_finalizer(session, self.rebind, workspace=workspace)

    def rebind(self):
        self.scratch = planned_scratch(self.plan.scratch_specs(), self.workspace)

    def functional(self, *, session, release_weight=False):
        self._release_weight = bool(release_weight)
        self.output_layout = (tuple(self.output.shape), tuple(self.output.stride()), self.output.dtype)
        register_finalizer(session, self._finalize_functional)
        return self

    def _finalize_functional(self):
        self.scratch_layout = tuple((tuple(spec.shape), spec.dtype) for spec in self.plan.scratch_specs())
        self.output = self.workspace = self.scratch = None
        if self.inv_rope:
            self.positions = self.cos_sin_cache = None
        if getattr(self, "_release_weight", False):
            self.weights = None
            self.operands = None

    def __call__(self, source, *, positions=None, cos_sin_cache=None, weights=None):
        w = self.weights if weights is None else weights
        output, scratch = self.output, self.scratch
        if output is None:
            device = (
                source.device
                if isinstance(source, torch.Tensor)
                else (source[0].device if isinstance(source, tuple) else source.values.device)
            )
            shape, stride, dtype = self.output_layout
            output = torch.empty_strided(shape, stride, dtype=dtype, device=device)
            scratch, = (torch.empty(shape, dtype=dtype, device=device) for shape, dtype in self.scratch_layout)
        if self.prequantized:
            wo_projection.run_prequantized_out(source, w, out=output, scratch=scratch, plan=self.plan)
            return output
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
            wo_projection.run_inv_rope_out(source, pos, cs, w, out=output, scratch=scratch, plan=self.plan)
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
            )
        else:
            wo_projection.run_out(source, w, out=output, scratch=scratch, plan=self.plan)
        return output
