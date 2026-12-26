# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Tensor-core projection of INT2 draft experts.

Up to eight routes that select the same expert share one read and one decode of
its weights. Each product of a two-bit code and its four-bit block level is an
integer of magnitude at most 45, so BF16 weights represent it exactly. The row
step is applied after the FP32 accumulation. The scalar kernels in
``draft_int2`` add the same products in another order and keep FP32 hidden
values, where these kernels keep two BF16 terms. Proposals can differ in the
last bits.
"""

import torch
import triton
import triton.language as tl

GROUP = 8
ROWS = 32
SPAN = 128
WARPS = 2


@triton.jit
def _select_pair(codes, positive, negative):
    # Two codes select from four BF16 values: byte pairs 0 and 1 of positive
    # hold the inner and outer magnitudes, negative holds their negations.
    return tl.inline_asm_elementwise(
        """
        {
            .reg .b32 s, r;
            prmt.b32 s, 0x32105476, 0, $2;
            prmt.b32 r, $3, $4, s;
            mov.b32 {$0, $1}, r;
        }
        """,
        constraints="=h,=h,r,r,r", args=[codes, positive, negative],
        dtype=(tl.bfloat16, tl.bfloat16), is_pure=True, pack=1,
    )


@triton.jit
def _decode_span(words, levels, ternary, M: tl.constexpr, S: tl.constexpr):
    # words: 16 codes each. levels: four block levels each, low nibble first.
    k = tl.arange(0, S // 32)
    level = ((levels[:, None] >> (4 * k)[None, :]) & 15).to(tl.float32)
    inner = tl.where(ternary[:, None], 0., level)
    outer = tl.where(ternary[:, None], level, 3. * level)
    positive = ((inner.to(tl.int32, bitcast=True) >> 16)
                | (outer.to(tl.int32, bitcast=True) & -65536))
    positive = tl.reshape(tl.broadcast_to(positive[:, :, None], (M, S // 32, 16)), (M, S // 2))
    pair = tl.arange(0, S // 2)
    word = tl.reshape(tl.broadcast_to(words[:, :, None], (M, S // 16, 8)), (M, S // 2))
    word = word >> (4 * (pair & 7))[None, :]
    codes = (word & 3) | ((word << 2) & 48)
    low, high = _select_pair(codes, positive, positive ^ -2147450880)
    return tl.reshape(tl.join(low, high), (M, S))


@triton.jit
def _load_span(values, levels, rows, span, WORDS: tl.constexpr, SPANS: tl.constexpr, S: tl.constexpr):
    word = tl.load(values + (rows * WORDS + span * (S // 16))[:, None] + tl.arange(0, S // 16)[None, :])
    level = tl.load(levels + rows * SPANS + span).to(tl.int32)
    return word, level


@triton.jit
def _dot_gate_up(X, Values, Levels, Steps, Ids, Members, Out,
                     TOP_K: tl.constexpr, N: tl.constexpr, K: tl.constexpr, LIMIT: tl.constexpr,
                     PLANE: tl.constexpr, M: tl.constexpr, S: tl.constexpr, G: tl.constexpr):
    members = Members + tl.program_id(1) * G
    head = tl.load(members)
    if head < 0:
        return
    route = tl.load(members + tl.arange(0, G))
    live = route >= 0
    token = tl.where(live, route // TOP_K, 0)
    n = tl.program_id(0) * M + tl.arange(0, M)
    gate_rows = tl.load(Ids + head).to(tl.int32) * (2 * N) + n
    up_rows = gate_rows + N
    gate_step, up_step = tl.load(Steps + gate_rows), tl.load(Steps + up_rows)
    k = tl.arange(0, S)
    source = X + (token * K)[:, None] + k[None, :]
    # Issue the reads of one span ahead of its arithmetic.
    x = tl.load(source, live[:, None], other=0.)
    gate_word, gate_level = _load_span(Values, Levels, gate_rows, 0, K // 16, K // S, S)
    up_word, up_level = _load_span(Values, Levels, up_rows, 0, K // 16, K // S, S)
    gate = tl.zeros((M, G), dtype=tl.float32)
    up = tl.zeros((M, G), dtype=tl.float32)
    for span in range(1, K // S + 1):
        ahead = tl.minimum(span, K // S - 1)
        next_x = tl.load(source + ahead * S, live[:, None], other=0.)
        next_gate_word, next_gate_level = _load_span(Values, Levels, gate_rows, ahead, K // 16, K // S, S)
        next_up_word, next_up_level = _load_span(Values, Levels, up_rows, ahead, K // 16, K // S, S)
        gate = tl.dot(_decode_span(gate_word, gate_level, gate_step < 0, M, S), tl.trans(x), gate)
        up = tl.dot(_decode_span(up_word, up_level, up_step < 0, M, S), tl.trans(x), up)
        x, gate_word, gate_level = next_x, next_gate_word, next_gate_level
        up_word, up_level = next_up_word, next_up_level
    gate = tl.minimum(gate * tl.abs(gate_step)[:, None], LIMIT)
    up = tl.maximum(-LIMIT, tl.minimum(LIMIT, up * tl.abs(up_step)[:, None]))
    hidden = gate * tl.sigmoid(gate) * up
    # Two BF16 terms keep 16 significand bits for the second projection.
    high = hidden.to(tl.bfloat16)
    dest = Out + n[:, None] + (route * N)[None, :]
    tl.store(dest, high, live[None, :])
    tl.store(dest + PLANE, (hidden - high.to(tl.float32)).to(tl.bfloat16), live[None, :])


@triton.jit
def _dot_down(X, Values, Levels, Steps, Ids, Members, Out,
                  N: tl.constexpr, K: tl.constexpr, PLANE: tl.constexpr,
                  M: tl.constexpr, S: tl.constexpr, G: tl.constexpr):
    members = Members + tl.program_id(1) * G
    head = tl.load(members)
    if head < 0:
        return
    # Columns 0..G-1 read the high terms of the members, the next G the low terms.
    column = tl.arange(0, 2 * G)
    route = tl.load(members + column % G)
    live = route >= 0
    n = tl.program_id(0) * M + tl.arange(0, M)
    rows = tl.load(Ids + head).to(tl.int32) * N + n
    step = tl.load(Steps + rows)
    source = (X + (tl.where(live, route, 0) * K + column // G * PLANE)[:, None]
              + tl.arange(0, S)[None, :])
    x = tl.load(source, live[:, None], other=0.)
    word, level = _load_span(Values, Levels, rows, 0, K // 16, K // S, S)
    total = tl.zeros((M, 2 * G), dtype=tl.float32)
    for span in range(1, K // S + 1):
        ahead = tl.minimum(span, K // S - 1)
        next_x = tl.load(source + ahead * S, live[:, None], other=0.)
        next_word, next_level = _load_span(Values, Levels, rows, ahead, K // 16, K // S, S)
        total = tl.dot(_decode_span(word, level, step < 0, M, S), tl.trans(x), total)
        x, word, level = next_x, next_word, next_level
    total = tl.sum(tl.reshape(total, (M, 2, G)), 1) * tl.abs(step)[:, None]
    route = tl.load(members + tl.arange(0, G))
    tl.store(Out + n[:, None] + (route * N)[None, :], total, (route >= 0)[None, :])


def project_routes(x, experts, ids, weights, live, out):
    """Write the weighted sum of the selected experts for contiguous BF16 rows ``x``."""
    from .draft_int2 import _group_routes, _reduce_weighted

    count, hidden, packed = experts.down.values.shape
    intermediate, routes, top_k = packed * 4, ids.numel(), ids.shape[1]
    members = torch.empty((routes, GROUP), dtype=torch.int32, device=x.device)
    torch.library.wrap_triton(_group_routes)[(routes,)](
        ids, live, members, count, top_k, routes, triton.next_power_of_2(routes), GROUP, num_warps=2)
    gu, dn = experts.gate_up, experts.down
    middle = torch.empty((2, routes, intermediate), dtype=torch.bfloat16, device=x.device)
    torch.library.wrap_triton(_dot_gate_up)[(intermediate // ROWS, routes)](
        x, gu.values.view(torch.int32), gu.groups.view(torch.int16), gu.steps, ids, members, middle,
        top_k, intermediate, hidden, experts.limit, routes * intermediate, ROWS, SPAN, GROUP, num_warps=WARPS)
    parts = torch.empty((routes, hidden), dtype=torch.float32, device=x.device)
    torch.library.wrap_triton(_dot_down)[(hidden // ROWS, routes)](
        middle, dn.values.view(torch.int32), dn.groups.view(torch.int16), dn.steps, ids, members, parts,
        hidden, intermediate, routes * intermediate, ROWS, SPAN, GROUP, num_warps=WARPS)
    torch.library.wrap_triton(_reduce_weighted)[(hidden // 128, x.shape[0])](
        parts, ids, weights, live, out, count, top_k, hidden, 128, num_warps=4)
    return out
