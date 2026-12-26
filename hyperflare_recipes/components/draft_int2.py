# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Two-bit routed proposals from row-major MXFP4 draft experts."""

from dataclasses import dataclass

import torch
import triton
import triton.language as tl

from ignition.preparation.rebuild_manifest import weight_container


_GROUP_SIZE = 4
_MAX_GROUPED_ROUTES = 512


@weight_container(("values", "groups", "steps"))
@dataclass(frozen=True)
class Int2Projection:
    values: torch.Tensor
    groups: torch.Tensor
    steps: torch.Tensor


@weight_container(("gate_up", "down"))
@dataclass(frozen=True)
class Int2Experts:
    gate_up: Int2Projection
    down: Int2Projection
    limit: float


def pack_int2(weight: torch.Tensor, scale: torch.Tensor) -> tuple[torch.Tensor, ...]:
    """Fit signed or zero-preserving codes by row. A negative row step marks ternary rows."""
    if (weight.dtype != torch.uint8 or scale.dtype != torch.uint8 or weight.ndim != 2
            or weight.shape[1] % 32 or scale.shape != (weight.shape[0], weight.shape[1] // 16)):
        raise ValueError("expected packed E2M1 rows and one E8M0 scale per 32 values, in pairs")
    rows = weight.shape[0]
    lut = weight.new_tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6], dtype=torch.float32)
    nibbles = torch.stack((weight & 15, weight >> 4), dim=-1).reshape(rows, -1, 32)
    mag = lut[(nibbles & 7).long()]
    # For a fixed split between inner and outer codes, fit the scalar by
    # least squares. Only seven distinct positive E2M1 magnitudes can split.
    total = mag.sum(-1)
    best = total.square() / 32
    fit = total / 32
    sparse_best = torch.zeros_like(best)
    sparse_fit = torch.zeros_like(fit)
    for threshold in range(1, 8):
        outer = (nibbles & 7) >= threshold
        selected = (mag * outer).sum(-1)
        count = outer.sum(-1, dtype=torch.float32)
        dot = total + 2 * selected
        norm = 32 + 8 * count
        score = dot.square() / norm
        fit = torch.where(score > best, dot / norm, fit)
        best = torch.maximum(best, score)
        count = count.clamp_min(1)
        score = selected.square() / count
        sparse_fit = torch.where(score > sparse_best, selected / count, sparse_fit)
        sparse_best = torch.maximum(sparse_best, score)
    relative = scale.int() - scale.amax(-1, keepdim=True).int()
    sparse = torch.ldexp(sparse_best - best, 2 * relative).sum(-1) > 0
    fit = torch.where(sparse[:, None], sparse_fit, fit)
    block_scale = torch.ldexp(fit, scale.int() - 127)
    step = block_scale.amax(-1) / 15
    if not torch.isfinite(step).all() or (scale == 255).any():
        raise ValueError("non-finite MXFP4 draft scale")
    group = (block_scale / torch.where(step > 0, step, 1)[:, None]).round().to(torch.uint8)
    # Reassign magnitudes against the stored scale, including zero blocks.
    split = torch.ldexp(torch.where(sparse, 0.5, 2.0)[:, None] * step[:, None] * group, 127 - scale.int())
    positive = 2 + (mag > split[..., None]).to(torch.uint8)
    codes = torch.where(nibbles < 8, positive, 3 - positive).reshape(rows, -1, 4)
    values = codes[..., 0] | (codes[..., 1] << 2) | (codes[..., 2] << 4) | (codes[..., 3] << 6)
    return values, group[:, ::2] | (group[:, 1::2] << 4), torch.where(sparse, -step, step)


@triton.jit
def _decode_int2(v, ternary):
    # Each half has a zero low byte (source byte 4) and a table high byte.
    table = tl.where(ternary[:, None], 0x3c0000bc, 0x423cbcc2)
    lo = 0x0404 | ((v & 3) << 4) | ((v & 12) << 10)
    hi = 0x0404 | (v & 48) | ((v & 192) << 6)
    return tl.inline_asm_elementwise(
        """
        {
            .reg .b32 a, b;
            .reg .b16 h<4>;
            prmt.b32 a, $4, 0, $5;
            prmt.b32 b, $4, 0, $6;
            mov.b32 {h0, h1}, a;
            mov.b32 {h2, h3}, b;
            cvt.f32.f16 $0, h0;
            cvt.f32.f16 $1, h1;
            cvt.f32.f16 $2, h2;
            cvt.f32.f16 $3, h3;
        }
        """,
        constraints="=f,=f,=f,=f,r,r,r",
        args=[table, lo, hi], dtype=(tl.float32, tl.float32, tl.float32, tl.float32),
        is_pure=True, pack=1,
    )


@triton.jit
def _unpack_bf16x4(w):
    # Unpack four contiguous BF16 values from one 64-bit integer load into FP32.
    return tl.inline_asm_elementwise(
        """
        {
            .reg .b32 lo, hi;
            .reg .b16 h<4>;
            mov.b64 {lo, hi}, $4;
            mov.b32 {h0, h1}, lo;
            mov.b32 {h2, h3}, hi;
            cvt.f32.bf16 $0, h0;
            cvt.f32.bf16 $1, h1;
            cvt.f32.bf16 $2, h2;
            cvt.f32.bf16 $3, h3;
        }
        """,
        constraints="=f,=f,=f,=f,l",
        args=[w], dtype=(tl.float32, tl.float32, tl.float32, tl.float32),
        is_pure=True, pack=1,
    )


@triton.jit
def _routed_gate_up(
    x, values, groups, steps, ids, live, out,
    E: tl.constexpr, TOP_K: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
    LIMIT: tl.constexpr, M: tl.constexpr, BP: tl.constexpr,
):
    route = tl.program_id(1)
    token = route // TOP_K
    expert = tl.load(ids + route).to(tl.int32)
    valid = (expert >= 0) & (expert < E)
    if live is not None:
        valid = valid & (token < tl.load(live))
    n = tl.program_id(0) * M + tl.arange(0, M)
    dest = out + route * N + n
    if not valid:
        tl.store(dest, tl.zeros((M,), dtype=tl.float32))
        return
    rows = expert * (2 * N) + n
    acc_g = tl.zeros((M, BP), dtype=tl.float32)
    acc_u = tl.zeros((M, BP), dtype=tl.float32)
    step_g = tl.load(steps + rows)
    step_u = tl.load(steps + rows + N)
    tern_g = step_g < 0
    tern_u = step_u < 0
    kp_base = tl.arange(0, BP)
    g_shift = 4 * ((kp_base // 8) & 1)
    g_col = kp_base // 16
    x_ptr = x + token * K
    val_stride = K // 4
    grp_stride = K // 64
    for start in range(0, K // 4, BP):
        kp = start + kp_base
        xv = tl.load(x_ptr + start * 4 + tl.arange(0, BP * 4)).to(tl.float32)
        x02, x13 = tl.split(tl.reshape(xv, (BP, 2, 2)))
        x0, x2 = tl.split(x02)
        x1, x3 = tl.split(x13)

        vg = tl.load(values + rows[:, None] * val_stride + kp[None, :], eviction_policy="evict_first").to(tl.int32)
        gg = tl.load(groups + rows[:, None] * grp_stride + (start // 16 + g_col)[None, :], eviction_policy="evict_first").to(tl.int32)
        fg = ((gg >> g_shift[None, :]) & 15).to(tl.float32)
        c0, c1, c2, c3 = _decode_int2(vg, tern_g)
        acc_g += fg * (
            c0 * x0[None, :]
            + c1 * x1[None, :]
            + c2 * x2[None, :]
            + c3 * x3[None, :]
        )

        vu = tl.load(values + (rows + N)[:, None] * val_stride + kp[None, :], eviction_policy="evict_first").to(tl.int32)
        gu = tl.load(groups + (rows + N)[:, None] * grp_stride + (start // 16 + g_col)[None, :], eviction_policy="evict_first").to(tl.int32)
        fu = ((gu >> g_shift[None, :]) & 15).to(tl.float32)
        c0, c1, c2, c3 = _decode_int2(vu, tern_u)
        acc_u += fu * (
            c0 * x0[None, :]
            + c1 * x1[None, :]
            + c2 * x2[None, :]
            + c3 * x3[None, :]
        )
    gate = tl.sum(acc_g, axis=1) * tl.abs(step_g)
    up = tl.sum(acc_u, axis=1) * tl.abs(step_u)
    gate = tl.minimum(gate, LIMIT)
    up = tl.maximum(-LIMIT, tl.minimum(LIMIT, up))
    tl.store(dest, (gate * tl.sigmoid(gate)) * up)


@triton.jit
def _routed_down_reduce(
    x, values, groups, steps, ids, weights, live, out,
    E: tl.constexpr, TOP_K: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
    M: tl.constexpr, BP: tl.constexpr,
):
    token = tl.program_id(1)
    n = tl.program_id(0) * M + tl.arange(0, M)
    dest = out + token * N + n
    if live is not None:
        if token >= tl.load(live):
            tl.store(dest, tl.zeros((M,), dtype=tl.bfloat16))
            return
    kp_base = tl.arange(0, BP)
    g_shift = 4 * ((kp_base // 8) & 1)
    g_col = kp_base // 16
    val_stride = K // 4
    grp_stride = K // 64
    total = tl.zeros((M,), dtype=tl.float32)
    for r in tl.static_range(0, TOP_K):
        route = token * TOP_K + r
        expert = tl.load(ids + route).to(tl.int32)
        if (expert >= 0) & (expert < E):
            rows = expert * N + n
            step = tl.load(steps + rows)
            is_tern = step < 0
            acc = tl.zeros((M, BP), dtype=tl.float32)
            x_ptr = x + route * K
            for start in range(0, K // 4, BP):
                kp = start + kp_base
                xv = tl.load(x_ptr + start * 4 + tl.arange(0, BP * 4)).to(tl.float32)
                x02, x13 = tl.split(tl.reshape(xv, (BP, 2, 2)))
                x0, x2 = tl.split(x02)
                x1, x3 = tl.split(x13)
                v = tl.load(values + rows[:, None] * val_stride + kp[None, :], eviction_policy="evict_first").to(tl.int32)
                g = tl.load(groups + rows[:, None] * grp_stride + (start // 16 + g_col)[None, :], eviction_policy="evict_first").to(tl.int32)
                factor = ((g >> g_shift[None, :]) & 15).to(tl.float32)
                c0, c1, c2, c3 = _decode_int2(v, is_tern)
                acc += factor * (
                    c0 * x0[None, :]
                    + c1 * x1[None, :]
                    + c2 * x2[None, :]
                    + c3 * x3[None, :]
                )
            total += (tl.sum(acc, axis=1) * tl.abs(step)) * tl.load(weights + route).to(tl.float32)
    tl.store(dest, total.to(tl.bfloat16))


@triton.jit
def _group_routes(
    ids_ptr, live, members,
    E: tl.constexpr, TOP_K: tl.constexpr, R: tl.constexpr,
    BLOCK: tl.constexpr, G: tl.constexpr,
):
    """Partition live routes sharing an expert into fixed-size groups of at most G."""
    slot = tl.program_id(0)
    i = tl.arange(0, BLOCK)
    ids = tl.load(ids_ptr + i, i < R, other=-1).to(tl.int32)
    is_live = (ids >= 0) & (ids < E)
    if live is not None:
        is_live = is_live & ((i // TOP_K) < tl.load(live))
    expert = tl.max(tl.where(is_live & (i == slot), ids, -1), 0)
    same = is_live & (ids == expert)
    rank = tl.cumsum(same.to(tl.int32), 0) - 1
    first = tl.max(tl.where(same & (i == slot), rank, -1), 0)
    owner = (first >= 0) & (first % G == 0)
    j = tl.arange(0, G)
    hit = same[None, :] & (rank[None, :] == (first + j)[:, None])
    member = tl.max(tl.where(hit, i[None, :], -1), 1)
    tl.store(members + slot * G + j, tl.where(owner, member, -1))


@triton.jit
def _grouped_gate_up(
    x_i64, values, groups_u16, steps, ids, members, out_planar,
    TOP_K: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
    LIMIT: tl.constexpr, M: tl.constexpr, BP: tl.constexpr,
):
    """Evaluate up to four routes per expert and store planar outputs (R, 4, N // 4)."""
    base = members + tl.program_id(1) * 4
    r0 = tl.load(base)
    if r0 < 0:
        return
    r1 = tl.load(base + 1)
    r2 = tl.load(base + 2)
    r3 = tl.load(base + 3)

    expert = tl.load(ids + r0).to(tl.int32)
    n = tl.program_id(0) * M + tl.arange(0, M)
    rows = expert * (2 * N) + n
    step_g = tl.load(steps + rows)
    step_u = tl.load(steps + rows + N)
    tern_g = step_g < 0
    tern_u = step_u < 0
    abs_g = tl.abs(step_g)
    abs_u = tl.abs(step_u)

    kp_base = tl.arange(0, BP)
    g_shift = 4 * (kp_base // 8)
    val_stride = K // 4
    grp_stride = K // 128
    # Store each output element n into plane (n % 4) at column (n // 4) so
    # _grouped_down reads four contiguous FP32 vectors without reshaping.
    dest_off = (n & 3) * (N // 4) + (n >> 2)

    t0 = r0 // TOP_K
    x0_ptr = x_i64 + t0 * val_stride

    if r1 < 0:
        acc_g0 = tl.zeros((M, BP), dtype=tl.float32)
        acc_u0 = tl.zeros((M, BP), dtype=tl.float32)
        for start in range(0, K // 4, BP):
            kp = start + kp_base
            x0, x1, x2, x3 = _unpack_bf16x4(tl.load(x0_ptr + kp))
            vg = tl.load(values + rows[:, None] * val_stride + kp[None, :]).to(tl.int32)
            gg = tl.load(groups_u16 + rows * grp_stride + (start // BP)).to(tl.int32)
            fg = ((gg[:, None] >> g_shift[None, :]) & 15).to(tl.float32)
            c0, c1, c2, c3 = _decode_int2(vg, tern_g)
            acc_g0 += fg * (c0 * x0[None, :] + c1 * x1[None, :] + c2 * x2[None, :] + c3 * x3[None, :])
            vu = tl.load(values + (rows + N)[:, None] * val_stride + kp[None, :]).to(tl.int32)
            gu = tl.load(groups_u16 + (rows + N) * grp_stride + (start // BP)).to(tl.int32)
            fu = ((gu[:, None] >> g_shift[None, :]) & 15).to(tl.float32)
            c0, c1, c2, c3 = _decode_int2(vu, tern_u)
            acc_u0 += fu * (c0 * x0[None, :] + c1 * x1[None, :] + c2 * x2[None, :] + c3 * x3[None, :])
        g0 = tl.minimum(tl.sum(acc_g0, axis=1) * abs_g, LIMIT)
        u0 = tl.maximum(-LIMIT, tl.minimum(LIMIT, tl.sum(acc_u0, axis=1) * abs_u))
        tl.store(out_planar + r0 * N + dest_off, (g0 * tl.sigmoid(g0)) * u0)
    elif r2 < 0:
        x1_ptr = x_i64 + (r1 // TOP_K) * val_stride
        acc_g0 = tl.zeros((M, BP), dtype=tl.float32)
        acc_u0 = tl.zeros((M, BP), dtype=tl.float32)
        acc_g1 = tl.zeros((M, BP), dtype=tl.float32)
        acc_u1 = tl.zeros((M, BP), dtype=tl.float32)
        for start in range(0, K // 4, BP):
            kp = start + kp_base
            a0, a1, a2, a3 = _unpack_bf16x4(tl.load(x0_ptr + kp))
            b0, b1, b2, b3 = _unpack_bf16x4(tl.load(x1_ptr + kp))
            vg = tl.load(values + rows[:, None] * val_stride + kp[None, :]).to(tl.int32)
            gg = tl.load(groups_u16 + rows * grp_stride + (start // BP)).to(tl.int32)
            fg = ((gg[:, None] >> g_shift[None, :]) & 15).to(tl.float32)
            c0, c1, c2, c3 = _decode_int2(vg, tern_g)
            acc_g0 += fg * (c0 * a0[None, :] + c1 * a1[None, :] + c2 * a2[None, :] + c3 * a3[None, :])
            acc_g1 += fg * (c0 * b0[None, :] + c1 * b1[None, :] + c2 * b2[None, :] + c3 * b3[None, :])
            vu = tl.load(values + (rows + N)[:, None] * val_stride + kp[None, :]).to(tl.int32)
            gu = tl.load(groups_u16 + (rows + N) * grp_stride + (start // BP)).to(tl.int32)
            fu = ((gu[:, None] >> g_shift[None, :]) & 15).to(tl.float32)
            c0, c1, c2, c3 = _decode_int2(vu, tern_u)
            acc_u0 += fu * (c0 * a0[None, :] + c1 * a1[None, :] + c2 * a2[None, :] + c3 * a3[None, :])
            acc_u1 += fu * (c0 * b0[None, :] + c1 * b1[None, :] + c2 * b2[None, :] + c3 * b3[None, :])
        g0 = tl.minimum(tl.sum(acc_g0, axis=1) * abs_g, LIMIT)
        u0 = tl.maximum(-LIMIT, tl.minimum(LIMIT, tl.sum(acc_u0, axis=1) * abs_u))
        tl.store(out_planar + r0 * N + dest_off, (g0 * tl.sigmoid(g0)) * u0)
        g1 = tl.minimum(tl.sum(acc_g1, axis=1) * abs_g, LIMIT)
        u1 = tl.maximum(-LIMIT, tl.minimum(LIMIT, tl.sum(acc_u1, axis=1) * abs_u))
        tl.store(out_planar + r1 * N + dest_off, (g1 * tl.sigmoid(g1)) * u1)
    else:
        x1_ptr = x_i64 + (r1 // TOP_K) * val_stride
        x2_ptr = x_i64 + (r2 // TOP_K) * val_stride
        has3 = r3 >= 0
        x3_ptr = x_i64 + tl.where(has3, r3 // TOP_K, t0) * val_stride
        acc_g0 = tl.zeros((M, BP), dtype=tl.float32)
        acc_u0 = tl.zeros((M, BP), dtype=tl.float32)
        acc_g1 = tl.zeros((M, BP), dtype=tl.float32)
        acc_u1 = tl.zeros((M, BP), dtype=tl.float32)
        acc_g2 = tl.zeros((M, BP), dtype=tl.float32)
        acc_u2 = tl.zeros((M, BP), dtype=tl.float32)
        acc_g3 = tl.zeros((M, BP), dtype=tl.float32)
        acc_u3 = tl.zeros((M, BP), dtype=tl.float32)
        for start in range(0, K // 4, BP):
            kp = start + kp_base
            a0, a1, a2, a3 = _unpack_bf16x4(tl.load(x0_ptr + kp))
            b0, b1, b2, b3 = _unpack_bf16x4(tl.load(x1_ptr + kp))
            d0, d1, d2, d3 = _unpack_bf16x4(tl.load(x2_ptr + kp))
            e0, e1, e2, e3 = _unpack_bf16x4(tl.load(x3_ptr + kp))
            vg = tl.load(values + rows[:, None] * val_stride + kp[None, :]).to(tl.int32)
            gg = tl.load(groups_u16 + rows * grp_stride + (start // BP)).to(tl.int32)
            fg = ((gg[:, None] >> g_shift[None, :]) & 15).to(tl.float32)
            c0, c1, c2, c3 = _decode_int2(vg, tern_g)
            acc_g0 += fg * (c0 * a0[None, :] + c1 * a1[None, :] + c2 * a2[None, :] + c3 * a3[None, :])
            acc_g1 += fg * (c0 * b0[None, :] + c1 * b1[None, :] + c2 * b2[None, :] + c3 * b3[None, :])
            acc_g2 += fg * (c0 * d0[None, :] + c1 * d1[None, :] + c2 * d2[None, :] + c3 * d3[None, :])
            acc_g3 += fg * (c0 * e0[None, :] + c1 * e1[None, :] + c2 * e2[None, :] + c3 * e3[None, :])
            vu = tl.load(values + (rows + N)[:, None] * val_stride + kp[None, :]).to(tl.int32)
            gu = tl.load(groups_u16 + (rows + N) * grp_stride + (start // BP)).to(tl.int32)
            fu = ((gu[:, None] >> g_shift[None, :]) & 15).to(tl.float32)
            c0, c1, c2, c3 = _decode_int2(vu, tern_u)
            acc_u0 += fu * (c0 * a0[None, :] + c1 * a1[None, :] + c2 * a2[None, :] + c3 * a3[None, :])
            acc_u1 += fu * (c0 * b0[None, :] + c1 * b1[None, :] + c2 * b2[None, :] + c3 * b3[None, :])
            acc_u2 += fu * (c0 * d0[None, :] + c1 * d1[None, :] + c2 * d2[None, :] + c3 * d3[None, :])
            acc_u3 += fu * (c0 * e0[None, :] + c1 * e1[None, :] + c2 * e2[None, :] + c3 * e3[None, :])
        g0 = tl.minimum(tl.sum(acc_g0, axis=1) * abs_g, LIMIT)
        u0 = tl.maximum(-LIMIT, tl.minimum(LIMIT, tl.sum(acc_u0, axis=1) * abs_u))
        tl.store(out_planar + r0 * N + dest_off, (g0 * tl.sigmoid(g0)) * u0)
        g1 = tl.minimum(tl.sum(acc_g1, axis=1) * abs_g, LIMIT)
        u1 = tl.maximum(-LIMIT, tl.minimum(LIMIT, tl.sum(acc_u1, axis=1) * abs_u))
        tl.store(out_planar + r1 * N + dest_off, (g1 * tl.sigmoid(g1)) * u1)
        g2 = tl.minimum(tl.sum(acc_g2, axis=1) * abs_g, LIMIT)
        u2 = tl.maximum(-LIMIT, tl.minimum(LIMIT, tl.sum(acc_u2, axis=1) * abs_u))
        tl.store(out_planar + r2 * N + dest_off, (g2 * tl.sigmoid(g2)) * u2)
        if has3:
            g3 = tl.minimum(tl.sum(acc_g3, axis=1) * abs_g, LIMIT)
            u3 = tl.maximum(-LIMIT, tl.minimum(LIMIT, tl.sum(acc_u3, axis=1) * abs_u))
            tl.store(out_planar + r3 * N + dest_off, (g3 * tl.sigmoid(g3)) * u3)


@triton.jit
def _grouped_down(
    x_planar, values, groups_u16, steps, ids, members, parts,
    N: tl.constexpr, K: tl.constexpr, M: tl.constexpr, BP: tl.constexpr,
):
    """Evaluate down projections for up to four routes per expert from planar inputs."""
    base = members + tl.program_id(1) * 4
    r0 = tl.load(base)
    if r0 < 0:
        return
    r1 = tl.load(base + 1)
    r2 = tl.load(base + 2)
    r3 = tl.load(base + 3)

    expert = tl.load(ids + r0).to(tl.int32)
    n = tl.program_id(0) * M + tl.arange(0, M)
    rows = expert * N + n
    step = tl.load(steps + rows)
    is_tern = step < 0
    abs_s = tl.abs(step)

    kp_base = tl.arange(0, BP)
    g_shift = 4 * (kp_base // 8)
    val_stride = K // 4
    grp_stride = K // 128

    x0_ptr = x_planar + r0 * K
    if r1 < 0:
        acc0 = tl.zeros((M, BP), dtype=tl.float32)
        for start in range(0, K // 4, BP):
            kp = start + kp_base
            x0 = tl.load(x0_ptr + kp)
            x1 = tl.load(x0_ptr + val_stride + kp)
            x2 = tl.load(x0_ptr + 2 * val_stride + kp)
            x3 = tl.load(x0_ptr + 3 * val_stride + kp)
            v = tl.load(values + rows[:, None] * val_stride + kp[None, :], eviction_policy="evict_first").to(tl.int32)
            g = tl.load(groups_u16 + rows * grp_stride + (start // BP), eviction_policy="evict_first").to(tl.int32)
            f = ((g[:, None] >> g_shift[None, :]) & 15).to(tl.float32)
            c0, c1, c2, c3 = _decode_int2(v, is_tern)
            acc0 += f * (c0 * x0[None, :] + c1 * x1[None, :] + c2 * x2[None, :] + c3 * x3[None, :])
        tl.store(parts + r0 * N + n, tl.sum(acc0, axis=1) * abs_s)
    elif r2 < 0:
        x1_ptr = x_planar + r1 * K
        acc0 = tl.zeros((M, BP), dtype=tl.float32)
        acc1 = tl.zeros((M, BP), dtype=tl.float32)
        for start in range(0, K // 4, BP):
            kp = start + kp_base
            v = tl.load(values + rows[:, None] * val_stride + kp[None, :], eviction_policy="evict_first").to(tl.int32)
            g = tl.load(groups_u16 + rows * grp_stride + (start // BP), eviction_policy="evict_first").to(tl.int32)
            f = ((g[:, None] >> g_shift[None, :]) & 15).to(tl.float32)
            c0, c1, c2, c3 = _decode_int2(v, is_tern)
            a0 = tl.load(x0_ptr + kp)
            a1 = tl.load(x0_ptr + val_stride + kp)
            a2 = tl.load(x0_ptr + 2 * val_stride + kp)
            a3 = tl.load(x0_ptr + 3 * val_stride + kp)
            acc0 += f * (c0 * a0[None, :] + c1 * a1[None, :] + c2 * a2[None, :] + c3 * a3[None, :])
            a0 = tl.load(x1_ptr + kp)
            a1 = tl.load(x1_ptr + val_stride + kp)
            a2 = tl.load(x1_ptr + 2 * val_stride + kp)
            a3 = tl.load(x1_ptr + 3 * val_stride + kp)
            acc1 += f * (c0 * a0[None, :] + c1 * a1[None, :] + c2 * a2[None, :] + c3 * a3[None, :])
        tl.store(parts + r0 * N + n, tl.sum(acc0, axis=1) * abs_s)
        tl.store(parts + r1 * N + n, tl.sum(acc1, axis=1) * abs_s)
    else:
        x1_ptr = x_planar + r1 * K
        x2_ptr = x_planar + r2 * K
        has3 = r3 >= 0
        x3_ptr = x_planar + tl.where(has3, r3, r0) * K
        acc0 = tl.zeros((M, BP), dtype=tl.float32)
        acc1 = tl.zeros((M, BP), dtype=tl.float32)
        acc2 = tl.zeros((M, BP), dtype=tl.float32)
        acc3 = tl.zeros((M, BP), dtype=tl.float32)
        for start in range(0, K // 4, BP):
            kp = start + kp_base
            v = tl.load(values + rows[:, None] * val_stride + kp[None, :], eviction_policy="evict_first").to(tl.int32)
            g = tl.load(groups_u16 + rows * grp_stride + (start // BP), eviction_policy="evict_first").to(tl.int32)
            f = ((g[:, None] >> g_shift[None, :]) & 15).to(tl.float32)
            c0, c1, c2, c3 = _decode_int2(v, is_tern)
            a0 = tl.load(x0_ptr + kp)
            a1 = tl.load(x0_ptr + val_stride + kp)
            a2 = tl.load(x0_ptr + 2 * val_stride + kp)
            a3 = tl.load(x0_ptr + 3 * val_stride + kp)
            acc0 += f * (c0 * a0[None, :] + c1 * a1[None, :] + c2 * a2[None, :] + c3 * a3[None, :])
            a0 = tl.load(x1_ptr + kp)
            a1 = tl.load(x1_ptr + val_stride + kp)
            a2 = tl.load(x1_ptr + 2 * val_stride + kp)
            a3 = tl.load(x1_ptr + 3 * val_stride + kp)
            acc1 += f * (c0 * a0[None, :] + c1 * a1[None, :] + c2 * a2[None, :] + c3 * a3[None, :])
            a0 = tl.load(x2_ptr + kp)
            a1 = tl.load(x2_ptr + val_stride + kp)
            a2 = tl.load(x2_ptr + 2 * val_stride + kp)
            a3 = tl.load(x2_ptr + 3 * val_stride + kp)
            acc2 += f * (c0 * a0[None, :] + c1 * a1[None, :] + c2 * a2[None, :] + c3 * a3[None, :])
            a0 = tl.load(x3_ptr + kp)
            a1 = tl.load(x3_ptr + val_stride + kp)
            a2 = tl.load(x3_ptr + 2 * val_stride + kp)
            a3 = tl.load(x3_ptr + 3 * val_stride + kp)
            acc3 += f * (c0 * a0[None, :] + c1 * a1[None, :] + c2 * a2[None, :] + c3 * a3[None, :])
        tl.store(parts + r0 * N + n, tl.sum(acc0, axis=1) * abs_s)
        tl.store(parts + r1 * N + n, tl.sum(acc1, axis=1) * abs_s)
        tl.store(parts + r2 * N + n, tl.sum(acc2, axis=1) * abs_s)
        if has3:
            tl.store(parts + r3 * N + n, tl.sum(acc3, axis=1) * abs_s)


@triton.jit
def _reduce_weighted(
    parts, ids, weights, live, out,
    E: tl.constexpr, TOP_K: tl.constexpr, N: tl.constexpr, BN: tl.constexpr,
):
    """Accumulate per-route down projections in fixed route order and cast to BF16."""
    token = tl.program_id(1)
    n = tl.program_id(0) * BN + tl.arange(0, BN)
    acc = tl.zeros((BN,), dtype=tl.float32)
    active = True if live is None else (token < tl.load(live))
    if active:
        for r in tl.static_range(0, TOP_K):
            route = token * TOP_K + r
            expert = tl.load(ids + route).to(tl.int32)
            if (expert >= 0) & (expert < E):
                acc += tl.load(parts + route * N + n) * tl.load(weights + route).to(tl.float32)
    tl.store(out + token * N + n, acc.to(tl.bfloat16))


class PreparedInt2Experts:
    """Project three routes per proposal. Only the router needs arena scratch."""

    mask_draft_padding = True
    plan = None

    def __init__(self, source, experts, ids, weights, output, *, tensor_cores=False):
        self.experts, self.tensor_cores = experts, tensor_cores
        count, hidden, packed = experts.down.values.shape
        intermediate = packed * 4
        if (source.ndim != 2 or source.dtype != torch.bfloat16 or source.shape != output.shape
                or source.shape[1] != hidden or ids.shape != (source.shape[0], 3) or weights.shape != ids.shape
                or ids.numel() > 65535 or hidden % 128 or intermediate % 128 or count < 1):
            raise ValueError("INT2 proposals require three routes and 128-aligned BF16 expert dimensions")
        for p, n, k in ((experts.gate_up, 2 * intermediate, hidden), (experts.down, hidden, intermediate)):
            for t, shape, dtype in (
                (p.values, (count, n, k // 4), torch.uint8),
                (p.groups, (count, n, k // 64), torch.uint8),
                (p.steps, (count, n), torch.float32),
            ):
                if (t.shape != shape or t.dtype != dtype or not t.is_contiguous()
                        or t.device != source.device or t.numel() >= 2**31):
                    raise ValueError("invalid INT2 expert storage")

    def functional(self, *, session):
        return self

    def __call__(
        self, source, ids, weights, *, router_logits=None, selected_logits=None, image_mask=None, num_valid_tokens=None,
    ):
        experts = self.experts
        count, hidden, packed = experts.down.values.shape
        intermediate = packed * 4
        ids, weights = ids.contiguous(), weights.contiguous()
        x = source.contiguous()
        gu = experts.gate_up
        dn = experts.down
        routes = ids.numel()
        top_k = ids.shape[1]
        out = torch.empty((source.shape[0], hidden), dtype=torch.bfloat16, device=x.device)
        if self.tensor_cores and routes <= _MAX_GROUPED_ROUTES:
            from .draft_int2_dot import project_routes

            return project_routes(x, experts, ids, weights, num_valid_tokens, out)
        if routes <= _MAX_GROUPED_ROUTES:
            block = triton.next_power_of_2(routes)
            members = torch.empty((routes, _GROUP_SIZE), dtype=torch.int32, device=x.device)
            torch.library.wrap_triton(_group_routes)[(routes,)](
                ids, num_valid_tokens, members,
                count, top_k, routes, block, _GROUP_SIZE, num_warps=2,
            )
            mid = torch.empty((routes, 4, intermediate // 4), dtype=torch.float32, device=x.device)
            torch.library.wrap_triton(_grouped_gate_up)[(intermediate // 16, routes)](
                x.view(torch.int64), gu.values, gu.groups.view(torch.uint16), gu.steps,
                ids, members, mid,
                top_k, intermediate, hidden, experts.limit, 16, 32, num_warps=4,
            )
            parts = torch.empty((routes, hidden), dtype=torch.float32, device=x.device)
            torch.library.wrap_triton(_grouped_down)[(hidden // 16, routes)](
                mid, dn.values, dn.groups.view(torch.uint16), dn.steps,
                ids, members, parts,
                hidden, intermediate, 16, 32, num_warps=4,
            )
            torch.library.wrap_triton(_reduce_weighted)[(hidden // 128, source.shape[0])](
                parts, ids, weights, num_valid_tokens, out,
                count, top_k, hidden, 128, num_warps=4,
            )
            return out
        mid = torch.empty((routes, intermediate), dtype=torch.float32, device=x.device)
        torch.library.wrap_triton(_routed_gate_up)[(intermediate // 16, routes)](
            x, gu.values, gu.groups, gu.steps, ids, num_valid_tokens, mid,
            count, top_k, intermediate, hidden, experts.limit, 16, 32, num_warps=4,
        )
        torch.library.wrap_triton(_routed_down_reduce)[(hidden // 16, source.shape[0])](
            mid, dn.values, dn.groups, dn.steps, ids, weights, num_valid_tokens, out,
            count, top_k, hidden, intermediate, 16, 32, num_warps=4,
        )
        return out
