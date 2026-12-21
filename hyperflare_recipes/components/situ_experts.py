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
from hyperflare_recipes.components.moe_glue import (
    _ROUTE_BLOCK, _prepare_experts, _reduce_routes, expert_step_names,
    glue_supported, prepare_chunks, reduce_blocks)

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


@triton.jit
def _activate_quantize(Pair, Weights, Ids, Q, S, Outer, I: tl.constexpr, B: tl.constexpr,
                       FP4: tl.constexpr, CHUNK: tl.constexpr):
    """SiTU epilogue followed by the activation quantization of the FC2 operand.

    Numerically identical to `_activate` (BF16 intermediate) followed by
    `_quantize`: the intermediate is rounded to BF16, then the same full-row
    amax and the same per-block rule quantize it, either the four-or-six FP4
    blocks with the amax/1536 outer scale or nearest E4M3 values with
    upward-rounded UE8M0 block scales. One launch replaces two, and the BF16
    intermediate never reaches memory.

    Every live route's bytes are the bytes `_activate` followed by `_quantize`
    writes. A padding route (``Ids[route] < 0``) stores nothing, so the slots of
    the ``torch.empty`` buffers it owns stay untouched and no launch reads them.

    Program ``(route, sub)`` owns the ``CHUNK`` quantizer columns that start at
    ``sub * CHUNK``. The rule needs the full-row amax and the row amax supplies
    the scalar scales, so every program evaluates the SiTU epilogue of its whole
    row and the quantizer of its chunk only: the arithmetic of a column does not
    depend on the columns next to it, so the bytes written are the bytes one
    program per row writes. A decode visit launches one program per route, which
    leaves the row's quantizer work serialized behind one SM; the chunk grid
    spreads it over the SMs the producer already freed.
    """
    route = tl.program_id(0).to(tl.int64)
    sub = tl.program_id(1)
    cols = tl.arange(0, B)
    live = cols < I
    weight = tl.load(Weights + route)
    padding = tl.load(Ids + route) < 0
    if not padding:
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
        value *= weight
        value = tl.where(live, value, 0.0).to(tl.bfloat16).to(tl.float32)
        # A chunk is a whole number of quantizer blocks, so its bytes depend on
        # its own columns and the row scalars only.
        if CHUNK < B:
            flat = tl.reshape(value, (B,))
            chunk_columns = sub * CHUNK + tl.arange(0, CHUNK)
            picked = tl.gather(flat, tl.minimum(chunk_columns, B - 1), 0)
        else:
            chunk_columns = tl.arange(0, CHUNK)
            picked = value
        if FP4:
            amax = tl.max(tl.abs(value), 0)
            encode = tl.minimum(tl.div_rn(1536., amax), 3.4028234663852886e38)
            outer = amax * (1. / 1536.)
            q, s = _quantize_block(picked, encode, tl.div_rn(1., encode), outer, CHUNK)
            quantized = q
            scales = s
            # The expert GEMM applies the 1/1536 outer scale, so this value is the
            # row amax, exactly as the separate `_quantize` launch leaves it.
            outer_scale = amax
            q_columns = sub * (CHUNK // 2) + tl.arange(0, CHUNK // 2)
            s_columns = sub * (CHUNK // 16) + tl.arange(0, CHUNK // 16)
            q_live = q_columns < I // 2
            s_live = s_columns < I // 16
        else:
            blocks = tl.reshape(picked, (CHUNK // 32, 32))
            raw = tl.max(tl.abs(blocks), 1) * (1. / 448.)
            minimum = tl.full((), 2. ** -127, tl.float32)
            exponent = ((raw.to(tl.int32, bitcast=True) + 0x007FFFFF) & 0x7F800000) >> 23
            exponent = tl.where(raw <= minimum, 0, tl.minimum(exponent, 254))
            scale = tl.maximum((exponent << 23).to(tl.float32, bitcast=True), minimum)
            inverse = tl.where(exponent == 0, 2. ** 127, libdevice.rcp_rn(scale))
            e4m3 = tl.minimum(tl.maximum(blocks * inverse[:, None], -448.), 448.).to(tl.float8e4nv)
            quantized = tl.reshape(e4m3, (CHUNK,))
            scales = exponent
            # E4M3 values carry the row and every block scale is an exponent, so
            # the outer scale the GEMM applies is one.
            outer_scale = 1.
            q_columns = chunk_columns
            s_columns = sub * (CHUNK // 32) + tl.arange(0, CHUNK // 32)
            q_live = q_columns < I
            s_live = s_columns < I // 32
        if FP4:
            tl.store(Q + route * (I // 2) + q_columns, quantized, q_live)
            tl.store(S + route * (I // 16) + s_columns, scales, s_live)
        else:
            tl.store(Q + route * I + q_columns, quantized, q_live)
            tl.store(S + route * (I // 32) + s_columns, scales, s_live)
        if sub == 0:
            tl.store(Outer + route, outer_scale)


# One quantization program per route row leaves the FC2 quantizer serialized on
# one SM: the four-or-six rule of a 1152-wide row costs about 3.3 us there while
# a decode visit asks for eight rows. The chunk keeps every program's quantizer
# work to whole blocks of its own columns; the row amax stays exact because each
# program evaluates the whole row's epilogue.
ACTIVATE_CHUNK = 128
ACTIVATE_CHUNK_MAX_ROWS = 128


def activate_chunks(intermediate: int, rows: int = 1) -> tuple[int, int]:
    """Return the quantizer chunk width and the column grid for one route row.

    At small decode/verify row counts (`rows <= ACTIVATE_CHUNK_MAX_ROWS`), split
    columns into 128-wide chunks to spread across SMs. At prefill widths where
    `rows` already saturates the device, keep `subs = 1` so each route reads and
    computes its SiTU activation once.
    """
    if type(intermediate) is not int or intermediate < 32:
        raise ValueError("the activation quantizer requires an intermediate width >= 32")
    if rows > ACTIVATE_CHUNK_MAX_ROWS:
        return triton.next_power_of_2(intermediate), 1
    chunk = min(ACTIVATE_CHUNK, max(32, triton.next_power_of_2(intermediate)))
    return chunk, triton.cdiv(intermediate, chunk)


def _gemm_tile(tokens, nvfp4):
    """Select bit-exact GEMM tile geometry (BM, BN, BK, num_warps) for token count and format."""
    if nvfp4:
        if tokens >= 64:
            return 64, 128, 256, 8
        if tokens >= 4:
            return 16, 128, 256, 4
        return 16, 64, 256, 4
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
    """Prepared W4A4/W8A8 routed experts for one prepared token count.

    ``fuse_glue`` selects the one-launch task preparation of
    :mod:`~hyperflare_recipes.components.moe_glue` in place of b12x's
    ``token_outer_clear``/``token_outer_pack``/``token_outer_tasks`` plus the
    separate FC1 quantizer; ``fuse_activate`` merges the SiTU epilogue with the
    FC2 quantizer. Both are offered where they are defined, which is every
    checkpoint precision this path packages and the decode-width row counts of
    `glue_supported`, and both produce bit-identical expert output. The route
    reduction is one launch in both plans.

    ``launches`` records the launch names of the last eager execution in order,
    so a caller or test can assert the executed plan.
    """

    def __init__(self, weights, *, tokens, top_k, session=None, workspace=None, name=None,
                 fuse_glue=True, fuse_activate=True):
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
        self.fuse_activate = bool(fuse_activate)
        self.fuse_glue = bool(fuse_glue) and glue_supported(self.rows, self.experts)
        self.steps = expert_step_names(fused=self.fuse_glue, fuse_activate=self.fuse_activate)
        self.launches = []
        self.programs = {}
        self._declare()
        self.launches.clear()

    def _record_plan(self):
        """Whether this execution records the launch plan.

        The record is an attribute of the prepared object, so appending to it inside
        a traced forward becomes a guard on the list length; the warm phase then
        re-checks that guard against an object whose last eager run left the list
        full. A traced execution therefore leaves the record untouched, and eager
        executions keep asserting the plan.
        """
        return not (torch.compiler.is_compiling() or get_proxy_mode() is not None)

    def _bind_scratch(self):
        self._scratch_layout = tuple((tuple(spec.shape), spec.dtype) for spec in self.plan.scratch_specs())

    def _call(self, name, kernel, args, grid, **options):
        grid = (*grid, *((1,) * (3 - len(grid))))
        if self._record_plan():
            self.launches.append(name)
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
        self._execute(mock(torch.bfloat16), mock(torch.int32), mock(torch.float32), mock=True)

    def _execute(self, source, ids, weights, mock=None):
        w, h, i, r = self.weights, self.hidden, self.intermediate, self.rows
        fp4 = w.nvfp4
        def empty(shape, dtype):
            # The shape keeps the mock strides of the real launch's operands.
            return (MockTensor(dtype, tuple(shape)) if mock
                    else torch.empty(shape, dtype=dtype, device=source.device))
        counts = empty((self.experts,), torch.int32)
        rows = empty((self.experts, r), torch.int32)
        valid = empty((r,), torch.uint8)
        te, tb = (empty((self.tasks,), torch.int32) for _ in range(2))
        be, bt = (triton.next_power_of_2(value) for value in (self.experts, triton.cdiv(r, self.bm)))
        first_q = empty((self.tokens, h // 2 if fp4 else h),
                        torch.uint8 if fp4 else torch.float8_e4m3fn)
        first_s = empty((self.tokens, h // (16 if fp4 else 32)),
                        torch.float8_e4m3fn if fp4 else torch.uint8)
        first_outer = empty((self.tokens,), torch.float32)
        chunk, subs = prepare_chunks(h)
        if self.fuse_glue:
            # Row windows, task table, and the FC1 activation quantizer are
            # independent, so one grid carries all three and the launches that a
            # four-stage preparation spent on the task table and the quantizer
            # disappear.
            self._call("prepare_experts", _prepare_experts,
                       (source, first_q, first_s, first_outer, ids, counts, rows, valid, te, tb),
                       (self.tokens * subs + self.experts + 1,), T=self.tokens, R=r, K=h,
                       B=triton.next_power_of_2(h), E=self.experts, Capacity=r, BM=self.bm,
                       BE=be, BT=bt, TASKS=self.tasks,
                       RB=min(_ROUTE_BLOCK, triton.next_power_of_2(r)), TASK_BLOCK=256,
                       FP4=fp4, CHUNK=chunk, SUBS=subs, enable_fp_fusion=False)
        else:
            self._call("clear", _clear, (counts, te), (triton.cdiv(max(self.experts, self.tasks), 256),),
                       E=self.experts, Tasks=self.tasks, B=256)
            self._call("pack", _pack, (ids, counts, rows, valid, r), (triton.cdiv(r, 256),),
                       E=self.experts, Capacity=r, B=256)
            self._call("tasks", _tasks, (counts, te, tb), (self.experts,), E=self.experts, BM=self.bm,
                       BE=be, BT=bt)
        if not self.fuse_glue:
            self._call("quantize_first", _quantize, (source, first_q, first_s, first_outer), (self.tokens,),
                       K=h, FP4=fp4, B=triton.next_power_of_2(h), enable_fp_fusion=False)
        value, value_q, value_s, value_outer = source, first_q, first_s, first_outer
        for first, n, k in ((True, 2*i, h), (False, h, i)):
            matrix, scales, gain = (w.w13, w.s13, w.g13) if first else (w.w2, w.s2, w.g2)
            output = empty((r, n), torch.bfloat16)
            self._call("gemm_first" if first else "gemm_second",
                       _gemm, (value_q, value_s, value_outer, matrix, scales, gain, rows, counts, te, tb, output),
                       (self.tasks, triton.cdiv(n, self.bn)), K=k, N=n, TopK=self.top_k, Capacity=r,
                       FIRST=first, FP4=fp4, E=self.experts, BM=self.bm, BN=self.bn, BK=self.bk,
                       num_warps=self.num_warps, enable_fp_fusion=False)
            if first:
                # The second projection's activation buffers are allocated here,
                # before the epilogue writes them, so the FC2 GEMM reads what the
                # epilogue produced rather than fresh storage.
                value_q = empty((r, i // 2 if fp4 else i), torch.uint8 if fp4 else torch.float8_e4m3fn)
                value_s = empty((r, i // (16 if fp4 else 32)), torch.float8_e4m3fn if fp4 else torch.uint8)
                value_outer = empty((r,), torch.float32)
                if self.fuse_activate:
                    chunk, subs = activate_chunks(i, r)
                    self._call("activate_quantize", _activate_quantize,
                               (output, weights, ids, value_q, value_s, value_outer), (r, subs),
                               I=i, B=triton.next_power_of_2(i), FP4=fp4, CHUNK=chunk,
                               enable_fp_fusion=False)
                else:
                    value = empty((r, i), torch.bfloat16)
                    self._call("activate", _activate, (output, weights, ids, value), (r,),
                               I=i, B=triton.next_power_of_2(i), enable_fp_fusion=False)
                    self._call("quantize_second", _quantize, (value, value_q, value_s, value_outer), (r,),
                               K=i, FP4=fp4, B=triton.next_power_of_2(i), enable_fp_fusion=False)
        reduced = empty((self.tokens, h), torch.bfloat16)
        block, subs = reduce_blocks(h)
        self._call("reduce_routes", _reduce_routes, (output, ids, reduced),
                   (self.tokens, subs), N=h, TopK=self.top_k,
                   B=block, num_warps=4, enable_fp_fusion=False)
        if mock:
            return None
        return reduced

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
        record = self._record_plan()
        if record:
            del self.launches[:]
        result = self._execute(source, ids, weights)
        # The plan is asserted, not assumed: a launch added or dropped without
        # updating `expert_step_names` fails here instead of in the ledger.
        if record and tuple(self.launches) != self.steps:
            raise RuntimeError(f"expert launch plan changed: executed {tuple(self.launches)}, "
                               f"declared {self.steps}")
        return result
