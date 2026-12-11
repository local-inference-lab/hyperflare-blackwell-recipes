# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# SPDX-License-Identifier: Apache-2.0

"""Prepared block-scaled experts with route-weighted SiTU intermediates.

The route weight precedes the intermediate BF16 rounding and quantization.
NVFP4 uses the four-or-six MAE rule with a per-row amax/1536 outer scale;
MXFP8 uses nearest E4M3 values and upward-rounded UE8M0 block scales.

SiTU, scale rounding, and SM120 expert arithmetic are adapted from vLLM
PR #69028 at b3c0ff75424ea9393ce2dbfd2e912bb19f7323f0:
https://github.com/vllm-project/vllm/blob/b3c0ff75424ea9393ce2dbfd2e912bb19f7323f0/vllm/models/inkling2/nvidia/ops/activation.py
https://github.com/vllm-project/vllm/blob/b3c0ff75424ea9393ce2dbfd2e912bb19f7323f0/vllm/models/inkling2/nvidia/ops/mxfp8.py
https://github.com/vllm-project/vllm/blob/b3c0ff75424ea9393ce2dbfd2e912bb19f7323f0/vllm/models/inkling2/nvidia/ops/moe_sm120.py
Flare prepares persistent buffers and captures these operations through b12x.
"""

import weakref

import torch
from torch.fx.experimental.proxy_tensor import get_proxy_mode
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice
from triton.runtime.jit import MockTensor
from b12x.moe import situ_moe
from b12x.moe.fused_moe import (
    token_outer_clear as _clear,
    token_outer_pack as _pack,
    token_outer_tasks as _tasks,
)
from b12x.preparation import PreparationSession, PreparedCall, plan_from_handle

from ignition.preparation.scratch import planned_scratch, prime_owners
from ignition.preparation.tensor_metadata import record_numeric_tensor
from ignition.preparation.triton import prepare_triton, launch_triton
from ignition.preparation.tuning import benchmark_resource, declare, register_finalizer
from hyperflare_recipes.components.four_six_quantization import _quantize_block

_PREPARED_SCALES: weakref.WeakKeyDictionary[
    object, dict[tuple[int, int], tuple[object, object]]
] = weakref.WeakKeyDictionary()


def _register_prepared_scales(plan, s13: torch.Tensor, s2: torch.Tensor, s13_scale, s2_scale) -> None:
    entries = _PREPARED_SCALES.get(plan)
    if entries is None:
        entries = {}
        _PREPARED_SCALES[plan] = entries
    entries[(s13.data_ptr(), s2.data_ptr())] = (s13_scale, s2_scale)


def _prepare_scale_operand(existing, scale, exc, slab_offsets, *, has_csf: bool, is_mxfp8: bool,
                           num_experts: int, rows: int, k: int):
    if has_csf:
        if exc is None or slab_offsets is None:
            raise ValueError("CSF situ_moe requires both exception records and slab offsets")
        record_numeric_tensor(scale)
        record_numeric_tensor(exc)
        record_numeric_tensor(slab_offsets)
        if (
            isinstance(existing, situ_moe.PreparedCsfScales)
            and existing.fixed.data_ptr() == scale.data_ptr()
            and existing.exceptions.data_ptr() == exc.data_ptr()
            and existing.slab_offsets.data_ptr() == slab_offsets.data_ptr()
            and (existing.num_experts, existing.rows, existing.cols) == (num_experts, rows, k // 16)
        ):
            return existing
        return situ_moe.PreparedCsfScales(
            fixed=scale,
            exceptions=exc,
            slab_offsets=slab_offsets,
            num_experts=num_experts,
            rows=rows,
            cols=k // 16,
        )
    if is_mxfp8:
        if (
            isinstance(existing, situ_moe.PreparedMxfp8Scale)
            and existing.scales.data_ptr() == scale.data_ptr()
            and (existing.num_experts, existing.rows, existing.k) == (num_experts, rows, k)
        ):
            return existing
        return situ_moe.prepare_mxfp8_scale(scale, num_experts=num_experts, rows=rows, k=k)
    return scale


def _resolve_runtime_scale(prepared, scale, exc, slab_offsets, *, has_csf: bool, is_mxfp8: bool):
    if has_csf:
        if exc is None or slab_offsets is None:
            raise RuntimeError("CSF flare::situ_moe requires both exception records and slab offsets")
        if (
            isinstance(prepared, situ_moe.PreparedCsfScales)
            and prepared.fixed.data_ptr() == scale.data_ptr()
            and prepared.exceptions.data_ptr() == exc.data_ptr()
            and prepared.slab_offsets.data_ptr() == slab_offsets.data_ptr()
        ):
            return prepared
        raise RuntimeError(
            "flare::situ_moe CSF scale tensors do not match any registered PreparedCsfScales descriptor"
        )
    if is_mxfp8:
        if (
            isinstance(prepared, situ_moe.PreparedMxfp8Scale)
            and prepared.scales.data_ptr() == scale.data_ptr()
        ):
            return prepared
        raise RuntimeError(
            "flare::situ_moe MXFP8 scale tensor does not match any registered PreparedMxfp8Scale descriptor"
        )
    return scale


@torch.library.custom_op("flare::situ_moe", mutates_args=("output", "scratch"))
def _situ_moe_op(x: torch.Tensor, ids: torch.Tensor, weights: torch.Tensor,
                 w13: torch.Tensor, s13: torch.Tensor, w2: torch.Tensor, s2: torch.Tensor,
                 g13: torch.Tensor | None, g2: torch.Tensor | None,
                 s13_exc: torch.Tensor | None, s13_slab_offsets: torch.Tensor | None,
                 s2_exc: torch.Tensor | None, s2_slab_offsets: torch.Tensor | None,
                 output: torch.Tensor, scratch: list[torch.Tensor], handle: int) -> None:
    plan = plan_from_handle(handle)
    has_csf = any(t is not None for t in (s13_exc, s13_slab_offsets, s2_exc, s2_slab_offsets))
    is_mxfp8 = g13 is None
    if has_csf or is_mxfp8:
        entries = _PREPARED_SCALES.get(plan)
        prepared_pair = None if entries is None else entries.get((s13.data_ptr(), s2.data_ptr()))
        if prepared_pair is None:
            raise RuntimeError(
                "flare::situ_moe requires scale descriptors prepared and registered before execution"
            )
        s13_op = _resolve_runtime_scale(
            prepared_pair[0], s13, s13_exc, s13_slab_offsets,
            has_csf=has_csf, is_mxfp8=is_mxfp8,
        )
        s2_op = _resolve_runtime_scale(
            prepared_pair[1], s2, s2_exc, s2_slab_offsets,
            has_csf=has_csf, is_mxfp8=is_mxfp8,
        )
    else:
        s13_op, s2_op = s13, s2
    situ_moe.run(situ_moe.bind(
        plan, scratch=scratch, x=x, ids=ids, weights=weights,
        w13=w13, s13=s13_op, w2=w2, s2=s2_op, output=output,
        g13=g13, g2=g2))


@_situ_moe_op.register_fake
def _fake_situ_moe_op(x, ids, weights, w13, s13, w2, s2, g13, g2,
                      s13_exc, s13_slab_offsets, s2_exc, s2_slab_offsets,
                      output, scratch, handle):
    pass


@triton.jit
def _quantize(X, Q, S, Outer, K: tl.constexpr, FP4: tl.constexpr, B: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, B)
    x = tl.load(X + row * K + cols, cols < K, 0).to(tl.float32)
    if FP4:
        amax = tl.max(tl.abs(x), 0)
        encode = tl.minimum(tl.div_rn(1536., amax), 3.4028234663852886e38)
        outer = amax * (1. / 1536.)
        q, s = _quantize_block(x, encode, tl.div_rn(1., encode), outer, B)
        tl.store(Q + row * (K // 2) + tl.arange(0, B // 2), q, tl.arange(0, B // 2) < K // 2)
        tl.store(S + row * (K // 16) + tl.arange(0, B // 16), s, tl.arange(0, B // 16) < K // 16)
    else:
        x = tl.reshape(x, (B // 32, 32))
        raw = tl.max(tl.abs(x), 1) * (1. / 448.)
        minimum = tl.full((), 2. ** -127, tl.float32)
        exponent = ((raw.to(tl.int32, bitcast=True) + 0x007FFFFF) & 0x7F800000) >> 23
        exponent = tl.where(raw <= minimum, 0, tl.minimum(exponent, 254))
        scale = tl.maximum((exponent << 23).to(tl.float32, bitcast=True), minimum)
        inverse = tl.where(exponent == 0, 2. ** 127, libdevice.rcp_rn(scale))
        q = tl.minimum(tl.maximum(x * inverse[:, None], -448.), 448.).to(tl.float8e4nv)
        tl.store(Q + row * K + cols, tl.reshape(q, (B,)), cols < K)
        groups = tl.arange(0, B // 32)
        tl.store(S + row * (K // 32) + groups, exponent, groups < K // 32)
        outer = 1.
    tl.store(Outer + row, amax if FP4 else outer)


@triton.jit
def _expand(scales):
    r: tl.constexpr = scales.shape[0]
    g: tl.constexpr = scales.shape[1]
    exponents = scales.to(tl.uint32)
    bits = tl.where(exponents == 0, 0x00400000, exponents << 23)
    return tl.reshape(tl.broadcast_to(bits.to(tl.float32, bitcast=True)[:, :, None], (r, g, 32)), (r, g * 32))


@triton.jit
def _gemm(A, AS, AO, W, WS, WG, Rows, Counts, TaskExpert, TaskBegin, Y,
          K: tl.constexpr, N: tl.constexpr, TopK: tl.constexpr, Capacity: tl.constexpr,
          FIRST: tl.constexpr, FP4: tl.constexpr, E: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    task = tl.program_id(0)
    expert = tl.load(TaskExpert + task).to(tl.int64)
    if expert >= 0:
        r = tl.load(TaskBegin + task) + tl.arange(0, BM)
        live = r < tl.load(Counts + expert)
        route = tl.load(Rows + expert * Capacity + r, live, 0).to(tl.int64)
        ar = route // TopK if FIRST else route
        n = tl.program_id(1) * BN + tl.arange(0, BN)
        acc = tl.zeros((BM, BN), tl.float32)
        if FP4:
            for base in range(tl.cdiv(K, BK)):
                k = base * (BK // 2) + tl.arange(0, BK // 2)
                g = base * (BK // 16) + tl.arange(0, BK // 16)
                a = tl.load(A + ar[:, None] * (K // 2) + k[None, :], live[:, None] & (k[None, :] < K // 2), 0)
                sa = tl.load(AS + ar[:, None] * (K // 16) + g[None, :], live[:, None] & (g[None, :] < K // 16), 0.0)
                w = tl.load(W + (expert * N + n[None, :]) * (K // 2) + k[:, None], (n[None, :] < N) & (k[:, None] < K // 2), 0)
                sw = tl.load(WS + (expert * N + n[:, None]) * (K // 16) + g[None, :], (n[:, None] < N) & (g[None, :] < K // 16), 0.0)
                acc = tl.dot_scaled(a, sa, "e2m1", w, sw, "e2m1", acc)
        else:
            for base in range(tl.cdiv(K, BK)):
                k = base * BK + tl.arange(0, BK)
                g = base * (BK // 32) + tl.arange(0, BK // 32)
                a = tl.load(A + ar[:, None] * K + k[None, :], live[:, None] & (k[None, :] < K), 0.0)
                sa = tl.load(AS + ar[:, None] * (K // 32) + g[None, :], live[:, None] & (g[None, :] < K // 32), 0)
                w = tl.load(W + (expert * N + n[:, None]) * K + k[None, :], (n[:, None] < N) & (k[None, :] < K), 0.0)
                sw = tl.load(WS + (expert * N + n[:, None]) * (K // 32) + g[None, :], (n[:, None] < N) & (g[None, :] < K // 32), 0)
                a = (a.to(tl.float32) * _expand(sa)).to(tl.bfloat16)
                w = (w.to(tl.float32) * _expand(sw)).to(tl.bfloat16)
                acc = tl.dot(a, tl.trans(w), acc)
        if FP4:
            gain = (tl.load(AO + ar, live, 0) * tl.load(WG + expert)) * libdevice.rcp_rn(1536. * tl.load(WG + E + expert))
            acc *= gain[:, None]
        tl.store(Y + route[:, None] * N + n[None, :], acc, live[:, None] & (n[None, :] < N))


@triton.jit
def _activate(Pair, Weights, Ids, Y, I: tl.constexpr, B: tl.constexpr):
    route = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, B)
    live = (cols < I) & (tl.load(Ids + route) >= 0)
    gate = tl.load(Pair + route * (2 * I) + 2 * cols, live, 0).to(tl.float32)
    up = tl.load(Pair + route * (2 * I) + 2 * cols + 1, live, 0).to(tl.float32)
    sigmoid = tl.inline_asm_elementwise(
        "{ .reg .f32 t; mul.rn.f32 t, $1, 0fBFB8AA3B; ex2.approx.ftz.f32 t, t; "
        "add.rn.f32 t, t, 0f3F800000; rcp.approx.ftz.f32 $0, t; }",
        "=f,f", [gate], dtype=tl.float32, is_pure=True, pack=1)
    gate = 4. * tl.inline_asm_elementwise("tanh.approx.f32 $0, $1;", "=f,f",
        [tl.div_rn(gate, 4.)], dtype=tl.float32, is_pure=True, pack=1)
    up = 25. * tl.inline_asm_elementwise("tanh.approx.f32 $0, $1;", "=f,f",
        [tl.div_rn(up, 25.)], dtype=tl.float32, is_pure=True, pack=1)
    value = (gate * sigmoid) * up
    value *= tl.load(Weights + route)
    tl.store(Y + route * I + cols, value, cols < I)


def _gemm_tile(tokens, nvfp4):
    """Select bit-exact GEMM tile geometry (BM, BN, BK, num_warps) for token count and format."""
    if nvfp4:
        if tokens >= 64:
            return 64, 128, 256, 8
        if tokens >= 4:
            return 16, 128, 256, 4
        return 16, 64, 256, 2
    if tokens >= 4096:
        return 64, 128, 128, 8
    if tokens >= 4:
        return 16, 128, 256, 4
    return 16, 64, 256, 4


def task_grid(rows: int, bm: int, experts: int) -> int:
    """The largest task-table entry count a routing of ``rows`` routes can produce.

    The preparation compacts the task table: it holds one entry per prepared
    (expert, row tile) pair, every tile holds at least one routed row, and one
    expert needs at most ``ceil(rows / BM)`` tiles. The three bounds that follow
    from that - one slot per expert plus the row tiles, the routed rows
    themselves, and every expert filling its row tiles - each cover every
    routing, and their minimum is what the projection grid dispatches. A grid of
    that bound retires the slots no routing fills instead of starting a program
    that loads a task id only to exit.
    """
    return min(triton.cdiv(rows, bm) + experts, rows, experts * triton.cdiv(rows, bm))


class PreparedSiTUExperts:
    def __init__(self, weights, *, tokens, top_k, session=None, workspace=None, name=None):
        if (session is None) != (workspace is None):
            raise ValueError("PreparedSiTUExperts requires both session and workspace, or neither")
        self.weights, self.tokens, self.top_k = weights, tokens, top_k
        self.hidden, self.intermediate = weights.w2.shape[1], weights.w13.shape[1] // 2
        self.experts, self.rows = weights.w2.shape[0], tokens * top_k
        s13_exc = getattr(weights, "s13_exc", None)
        s13_slab_offsets = getattr(weights, "s13_slab_offsets", None)
        s2_exc = getattr(weights, "s2_exc", None)
        s2_slab_offsets = getattr(weights, "s2_slab_offsets", None)
        csf_fields = (s13_exc, s13_slab_offsets, s2_exc, s2_slab_offsets)
        if any(t is not None for t in csf_fields) and not all(t is not None for t in csf_fields):
            raise ValueError("CSF situ_moe requires s13 and s2 exception records and slab offsets")
        self.has_csf = s13_exc is not None
        self.plan = None
        self._scratch_layout = None
        fmt = "nvfp4" if weights.nvfp4 else "mxfp8"
        device = weights.w13.device
        can_b12x = (
            situ_moe.is_supported(device)
            and situ_moe.supports(
                weight_format=fmt,
                hidden=self.hidden,
                intermediate=self.intermediate,
                num_experts=self.experts,
                top_k=top_k,
                max_tokens=tokens,
                has_csf=self.has_csf,
            )
        )
        if can_b12x and (session is not None or self.has_csf):
            caps = situ_moe.Caps(
                device=device,
                weight_format=fmt,
                hidden=self.hidden,
                intermediate=self.intermediate,
                num_experts=self.experts,
                top_k=top_k,
                max_tokens=tokens,
                has_csf=self.has_csf,
            )
            plan = situ_moe.plan(caps)
            self.plan = plan
            w = self.weights
            s13_scale = _prepare_scale_operand(
                getattr(w, "s13_prepared", None), w.s13,
                s13_exc, s13_slab_offsets,
                has_csf=self.has_csf, is_mxfp8=not w.nvfp4,
                num_experts=self.experts, rows=2 * self.intermediate, k=self.hidden,
            )
            s2_scale = _prepare_scale_operand(
                getattr(w, "s2_prepared", None), w.s2,
                s2_exc, s2_slab_offsets,
                has_csf=self.has_csf, is_mxfp8=not w.nvfp4,
                num_experts=self.experts, rows=self.hidden, k=self.intermediate,
            )
            self._s13_scale = s13_scale
            self._s2_scale = s2_scale
            if self.has_csf or not w.nvfp4:
                _register_prepared_scales(plan, w.s13, w.s2, s13_scale, s2_scale)
            hidden = self.hidden
            num_experts = self.experts
            op_name = name or "situ_moe"

            def _alloc_scratch(state):
                specs = state.scratch_specs()
                if workspace is not None:
                    scratch = planned_scratch(specs, workspace)
                    return list(scratch) if isinstance(scratch, tuple) else [scratch]
                return [torch.empty(tuple(spec.shape), dtype=spec.dtype, device=device) for spec in specs]

            def prepare_call(state):
                scratch = _alloc_scratch(state)
                x_ex = torch.zeros((tokens, hidden), dtype=torch.bfloat16, device=device)
                ids_ex = torch.full((tokens, top_k), -1, dtype=torch.int32, device=device)
                rw_ex = torch.zeros((tokens, top_k), dtype=torch.float32, device=device)
                out_ex = torch.empty_like(x_ex)
                binding = state.bind(
                    plan=plan, scratch=scratch, x=x_ex, ids=ids_ex, weights=rw_ex,
                    w13=w.w13, s13=s13_scale, w2=w.w2, s2=s2_scale, output=out_ex,
                    g13=w.g13 if w.nvfp4 else None, g2=w.g2 if w.nvfp4 else None,
                )
                return PreparedCall(
                    run=lambda: state.run(binding),
                    owners=prime_owners(workspace, scratch, binding, x_ex, ids_ex, rw_ex, out_ex),
                )

            def benchmark_call(state):
                from hyperflare_recipes.components.moe import RouterScratch
                from hyperflare_recipes.fixtures.fused_moe import ExpertBenchmarkInputs

                operands = benchmark_resource(
                    active_session,
                    ("situ_moe_inputs", op_name),
                    lambda: ExpertBenchmarkInputs(
                        torch.empty((tokens, hidden), dtype=torch.bfloat16, device=device),
                        experts=num_experts,
                        top_k=top_k,
                        allocate_router=RouterScratch.allocate,
                    ),
                )
                scratch = _alloc_scratch(state)
                binding = state.bind(
                    plan=plan, scratch=scratch, x=operands.source, ids=operands.router.ids,
                    weights=operands.router.weights, w13=w.w13, s13=s13_scale, w2=w.w2,
                    s2=s2_scale, output=operands.output,
                    g13=w.g13 if w.nvfp4 else None, g2=w.g2 if w.nvfp4 else None,
                )
                producers = operands.producers
                return PreparedCall(
                    run=lambda: state.run(binding),
                    output=operands.output,
                    produce=producers[0],
                    benchmark_producers=producers,
                    owners=(operands, binding, *prime_owners(workspace, scratch)),
                )

            if session is not None:
                active_session = session
                declare(
                    session,
                    (plan.request(name=op_name, prepare_call=prepare_call, benchmark_call=benchmark_call),),
                )
                register_finalizer(session, self._bind_scratch)
            else:
                local_session = PreparationSession(device=device, autotune=False, compile_workers=0)
                active_session = local_session
                local_session.__enter__()
                try:
                    local_session.prepare((
                        plan.request(name=op_name, prepare_call=prepare_call, benchmark_call=benchmark_call),
                    ))
                    self._bind_scratch()
                except BaseException:
                    local_session.close()
                    raise
                self._local_session = local_session
                weakref.finalize(self, local_session.close)
            return
        if self.has_csf:
            raise RuntimeError("CSF expert scale compression requires SM120/SM121 b12x.moe.situ_moe support")
        self.bm, self.bn, self.bk, self.num_warps = _gemm_tile(tokens, weights.nvfp4)
        self.tasks = task_grid(self.rows, self.bm, self.experts)
        self.programs = {}
        self._declare()

    def _bind_scratch(self):
        self._scratch_layout = tuple((tuple(spec.shape), spec.dtype) for spec in self.plan.scratch_specs())

    def _call(self, name, kernel, args, grid, **options):
        grid = (*grid, *((1,) * (3 - len(grid))))
        # Compiled forwards trace the kernel, never the process-local launch handle.
        if torch.compiler.is_compiling() or get_proxy_mode() is not None:
            launch_triton(kernel, None, args, grid, **options)
        elif name not in self.programs:
            self.programs[name] = prepare_triton(kernel, args, grid, **options).compiled
        else:
            launch_triton(kernel, self.programs[name], args, grid, **options)

    def _declare(self):
        # Mock tensors compile each specialization without retaining example storage.
        mock = lambda dtype: MockTensor(dtype, (1,))
        self._execute(mock(torch.bfloat16), mock(torch.int32), mock(torch.float32), mock=mock)

    def _execute(self, source, ids, weights, mock=None):
        w, h, i, r = self.weights, self.hidden, self.intermediate, self.rows
        fp4 = w.nvfp4
        def empty(shape, dtype):
            return mock(dtype) if mock else torch.empty(shape, dtype=dtype, device=source.device)
        counts = empty((self.experts,), torch.int32)
        rows = empty((self.experts, r), torch.int32)
        valid = empty((r,), torch.uint8)
        te, tb = (empty((self.tasks,), torch.int32) for _ in range(2))
        self._call("clear", _clear, (counts, te), (triton.cdiv(max(self.experts, self.tasks), 256),),
                   E=self.experts, Tasks=self.tasks, B=256)
        self._call("pack", _pack, (ids, counts, rows, valid, r), (triton.cdiv(r, 256),),
                   E=self.experts, Capacity=r, B=256)
        self._call("tasks", _tasks, (counts, te, tb), (self.experts,), E=self.experts, BM=self.bm,
                   BE=triton.next_power_of_2(self.experts), BT=triton.next_power_of_2(triton.cdiv(r, self.bm)))
        value = source
        for first, n, k, matrix, scales, gain in ((True, 2*i, h, w.w13, w.s13, w.g13),
                                                 (False, h, i, w.w2, w.s2, w.g2)):
            label = "first" if first else "second"
            m = self.tokens if first else r
            q = empty((m, k // 2 if fp4 else k), torch.uint8 if fp4 else torch.float8_e4m3fn)
            s = empty((m, k // (16 if fp4 else 32)), torch.float8_e4m3fn if fp4 else torch.uint8)
            outer = empty((m,), torch.float32)
            self._call(label + "_quant", _quantize, (value, q, s, outer), (m,),
                       K=k, FP4=fp4, B=triton.next_power_of_2(k), enable_fp_fusion=False)
            output = empty((r, n), torch.bfloat16)
            self._call(label + "_gemm", _gemm,
                       (q, s, outer, matrix, scales, gain, rows, counts, te, tb, output),
                       (self.tasks, triton.cdiv(n, self.bn)), K=k, N=n, TopK=self.top_k, Capacity=r,
                       FIRST=first, FP4=fp4, E=self.experts, BM=self.bm, BN=self.bn, BK=self.bk,
                       num_warps=self.num_warps, enable_fp_fusion=False)
            if first:
                value = empty((r, i), torch.bfloat16)
                self._call("activate", _activate, (output, weights, ids, value), (r,),
                           I=i, B=triton.next_power_of_2(i), enable_fp_fusion=False)
        if mock:
            return None
        output = output.view(self.tokens, self.top_k, h).float()
        return torch.where((ids >= 0)[:, :, None], output, 0).sum(1).to(torch.bfloat16)

    def __call__(self, source, ids, weights):
        if self.plan is not None:
            if self._scratch_layout is None:
                raise RuntimeError("prepared b12x situ_moe requires finalized preparation")
            w = self.weights
            output = torch.empty_like(source)
            scratch = [torch.empty(shape, dtype=dtype, device=source.device) for shape, dtype in self._scratch_layout]
            _situ_moe_op(
                source, ids, weights,
                w.w13, w.s13, w.w2, w.s2,
                w.g13 if w.nvfp4 else None, w.g2 if w.nvfp4 else None,
                getattr(w, "s13_exc", None), getattr(w, "s13_slab_offsets", None),
                getattr(w, "s2_exc", None), getattr(w, "s2_slab_offsets", None),
                output, scratch, self.plan.handle,
            )
            return output
        return self._execute(source, ids, weights)
