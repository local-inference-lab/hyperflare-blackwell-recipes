# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Fused expert-task preparation and route reduction for the shipped SiTU path.

One layer visit of the shipped routed-expert path (`situ_experts.py`) performs
four launches of bookkeeping and activation quantization before the first expert
GEMM: b12x's ``token_outer_clear`` (zero the per-expert route counts, invalidate
the task table), ``token_outer_pack`` (bucket every routed row into its expert's
row window), ``token_outer_tasks`` (build the per-expert task list), and the FC1
activation quantizer. This module produces the same buffers with one launch, and
reduces the per-route expert output afterwards with one launch as well.

``_prepare_experts``
    Three roles in one grid. Programs below the quantizer grid quantize that
    activation row's column chunk. The next ``experts`` programs bucket one
    expert's routed rows by scanning the route ids without atomics and store them
    in ascending route order, so the count array does not need to be zeroed first
    and the clear launch disappears. One final program builds the complete
    per-expert task table from a histogram of the ids, which is independent of the
    row windows and the quantizer, and invalidates the task-table tail past the
    last task. ``FP4`` selects the four-or-six FP4 quantizer of the W4A4 experts
    or the nearest-E4M3/UE8M0 quantizer of the W8A8 experts, so both checkpoint
    precisions of the path fuse their preparation.
    The scan costs ``experts x rows`` reads, so the fused plan is offered only for
    the decode-width row counts this component is prepared for
    (:func:`glue_supported`), which is where launches per token are measured.
    Wide (prefill) row counts keep b12x's atomic pack.

``_reduce_routes``
    One launch that sums the ``top_k`` per-route expert rows of one token into
    its weighted output row, skipping padding routes (``-1``), in ascending slot
    order. It replaces the ``where``/``sum``/``cast`` chain the recipe used to run
    on the per-route buffer. Each program owns a column block, and every slot's
    row load is issued under the padding mask instead of behind a branch, so the
    ``top_k`` loads of a block overlap.

The packed row order within one expert is the only difference from the b12x
sequence: the expert GEMM reads the route index it finds in the window, so the
per-route results and their summation order are unchanged. The buffers are
bit-identical for every live route, which
``tests/components/test_situ_expert_chain.py`` checks on the device against the
b12x kernels; a padding route enters no row window, its valid entry is false,
and it stores no activation bytes, and the reduction skips it.
"""

from __future__ import annotations

import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from .four_six_quantization import _quantize_block

# The fused pack reads every route once per expert; above this many
# route-expert visits the atomic pack from b12x is cheaper and keeps
# single-CTA task-table register tensors small (<= 16 tokens at 128 experts).
GLUE_ROW_BUDGET = 16384

_ROUTE_BLOCK = 256
_REDUCE_BLOCK = 256
PREPARE_CHUNK = 128


def glue_supported(rows: int, experts: int) -> bool:
    """Whether the fused glue plan is defined for this expert geometry."""
    return type(rows) is int and type(experts) is int and 0 < rows and 0 < experts \
        and rows * experts <= GLUE_ROW_BUDGET


def expert_step_names(*, fused: bool, fuse_activate: bool) -> tuple[str, ...]:
    """The launches one layer visit of the shipped expert path performs.

    ``fused`` is the plan this module implements and ``fuse_activate`` merges the
    SiTU epilogue with the FC2 activation quantizer. The names are what
    :class:`~hyperflare_recipes.components.situ_experts.PreparedSiTUExperts`
    records while it launches, so tests assert the executed plan.
    """
    prefix = ("prepare_experts",) if fused else ("clear", "pack", "tasks", "quantize_first")
    epilogue = ("activate_quantize",) if fuse_activate else ("activate", "quantize_second")
    return (*prefix, "gemm_first", *epilogue, "gemm_second", "reduce_routes")


def prepare_chunks(hidden: int) -> tuple[int, int]:
    """Return the FC1 quantizer chunk width and the column grid of one route row.

    A chunk covers whole 16-value four-or-six blocks as well as whole 32-value
    E4M3 blocks, so its bytes depend on its own columns and the row scalars only.
    """
    if type(hidden) is not int or hidden < 32:
        raise ValueError("the FC1 activation quantizer requires a hidden width >= 32")
    chunk = min(PREPARE_CHUNK, max(32, triton.next_power_of_2(hidden)))
    return chunk, triton.cdiv(hidden, chunk)


def reduce_blocks(hidden: int) -> tuple[int, int]:
    """Return the column block and the column grid of the route reduction."""
    if type(hidden) is not int or hidden <= 0:
        raise ValueError("the route reduction requires a positive hidden width")
    block = min(_REDUCE_BLOCK, triton.next_power_of_2(hidden))
    return block, triton.cdiv(hidden, block)


@triton.jit
def _quantize_row(X, Q, S, Outer, row, sub, K: tl.constexpr, B: tl.constexpr,
                  FP4: tl.constexpr, CHUNK: tl.constexpr):
    """Write one activation row's FC1 quantizer chunk and its outer scale.

    Program ``sub`` of a row owns the ``CHUNK`` columns that start at
    ``sub * CHUNK``. The four-or-six rule takes its scalar scales from the row
    amax, so every program evaluates the amax of the whole row and quantizes its
    own columns only; the E4M3 path derives every block scale from its own block.
    The bytes are the bytes one program per row writes.
    """
    cols = tl.arange(0, B)
    x = tl.load(X + row * K + cols, cols < K, 0).to(tl.float32)
    if CHUNK < B:
        chunk_columns = sub * CHUNK + tl.arange(0, CHUNK)
        picked = tl.gather(x, tl.minimum(chunk_columns, B - 1), 0)
    else:
        # One program covers the whole row, so its columns are the whole row.
        chunk_columns = tl.arange(0, CHUNK)
        picked = x
    if FP4:
        amax = tl.max(tl.abs(x), 0)
        encode = tl.minimum(tl.div_rn(1536., amax), 3.4028234663852886e38)
        outer = amax * (1. / 1536.)
        quantized, scales = _quantize_block(picked, encode, tl.div_rn(1., encode), outer, CHUNK)
        q_columns = sub * (CHUNK // 2) + tl.arange(0, CHUNK // 2)
        s_columns = sub * (CHUNK // 16) + tl.arange(0, CHUNK // 16)
        q_live, s_live = q_columns < K // 2, s_columns < K // 16
        if sub == 0:
            # The expert GEMM takes the row amax from this buffer and applies the
            # 1/1536 outer scale itself, exactly as the separate quantizer does.
            tl.store(Outer + row, amax)
    else:
        blocks = tl.reshape(picked, (CHUNK // 32, 32))
        raw = tl.max(tl.abs(blocks), 1) * (1. / 448.)
        minimum = tl.full((), 2. ** -127, tl.float32)
        exponent = ((raw.to(tl.int32, bitcast=True) + 0x007FFFFF) & 0x7F800000) >> 23
        exponent = tl.where(raw <= minimum, 0, tl.minimum(exponent, 254))
        scale = tl.maximum((exponent << 23).to(tl.float32, bitcast=True), minimum)
        inverse = tl.where(exponent == 0, 2. ** 127, libdevice.rcp_rn(scale))
        e4m3 = tl.minimum(tl.maximum(blocks * inverse[:, None], -448.), 448.).to(tl.float8e4nv)
        quantized, scales = tl.reshape(e4m3, (CHUNK,)), exponent
        q_columns = chunk_columns
        s_columns = sub * (CHUNK // 32) + tl.arange(0, CHUNK // 32)
        q_live, s_live = q_columns < K, s_columns < K // 32
        if sub == 0:
            # Every MXFP8 value carries its block scale, so the outer scale is one.
            tl.store(Outer + row, 1.)
    if FP4:
        tl.store(Q + row * (K // 2) + q_columns, quantized, q_live)
        tl.store(S + row * (K // 16) + s_columns, scales, s_live)
    else:
        tl.store(Q + row * K + q_columns, quantized, q_live)
        tl.store(S + row * (K // 32) + s_columns, scales, s_live)


@triton.jit
def _bucket_expert(Ids, Rows, Counts, Valid, expert, R: tl.constexpr, E: tl.constexpr,
                   Capacity: tl.constexpr, RB: tl.constexpr):
    """Store the flat route indices whose expert id is ``expert``, in route order."""
    total = tl.zeros((), tl.int32)
    for base in range(0, R, RB):
        r = base + tl.arange(0, RB)
        inside = r < R
        ids = tl.load(Ids + r, inside, -1).to(tl.int32)
        hit = inside & (ids == expert)
        position = tl.cumsum(hit.to(tl.int32), 0) - 1
        tl.store(Rows + expert * Capacity + total + position, r, hit)
        total += tl.sum(hit.to(tl.int32), 0)
        if expert == 0:
            valid = inside & (ids >= 0) & (ids < E)
            tl.store(Valid + r, valid.to(tl.uint8), inside)
    tl.store(Counts + expert, total)


@triton.jit
def _task_table(Ids, TaskExpert, TaskBegin, R: tl.constexpr, E: tl.constexpr,
                BM: tl.constexpr, BE: tl.constexpr, BT: tl.constexpr,
                TASKS: tl.constexpr, RB: tl.constexpr, TASK_BLOCK: tl.constexpr):
    """Build the per-expert task table from a histogram of the route ids."""
    experts = tl.arange(0, BE)
    counts = tl.zeros((BE,), tl.int32)
    for base in range(0, R, RB):
        r = base + tl.arange(0, RB)
        ids = tl.load(Ids + r, r < R, -1).to(tl.int32)
        # Padding slots (``-1``) and out-of-range ids enter no bin, so they count
        # for no expert and receive no task.
        valid = (ids >= 0) & (ids < E)
        counts += tl.histogram(tl.where(valid, ids, 0), BE, mask=valid)
    tiles = tl.cdiv(counts, BM)
    before = tl.cumsum(tiles, 0) - tiles
    total = tl.sum(tiles, 0)
    t = tl.arange(0, BT)
    live = (experts[:, None] < E) & (t[None, :] < tiles[:, None])
    tl.store(TaskExpert + before[:, None] + t[None, :], experts[:, None], live)
    tl.store(TaskBegin + before[:, None] + t[None, :], t[None, :] * BM, live)
    for base in range(0, TASKS, TASK_BLOCK):
        index = base + tl.arange(0, TASK_BLOCK)
        tl.store(TaskExpert + index, -1, (index < TASKS) & (index >= total))


@triton.jit
def _prepare_experts(X, Q, S, Outer, Ids, Counts, Rows, Valid, TaskExpert, TaskBegin,
                     T: tl.constexpr, R: tl.constexpr, K: tl.constexpr, B: tl.constexpr,
                     E: tl.constexpr, Capacity: tl.constexpr, BM: tl.constexpr,
                     BE: tl.constexpr, BT: tl.constexpr, TASKS: tl.constexpr,
                     RB: tl.constexpr, TASK_BLOCK: tl.constexpr, FP4: tl.constexpr,
                     CHUNK: tl.constexpr, SUBS: tl.constexpr):
    """Quantize the FC1 operand, bucket every route, and build the task table.

    Program ``p < T * SUBS`` quantizes chunk ``p % SUBS`` of activation row
    ``p // SUBS``; ``T * SUBS <= p < T * SUBS + E`` buckets the routes of expert
    ``p - T * SUBS``; the last program writes the task table. The three roles share
    no written buffer, so one launch replaces the four the previous plan used
    without adding an ordering requirement between them.
    """
    program = tl.program_id(0)
    quantizers = T * SUBS
    if program < quantizers:
        _quantize_row(X, Q, S, Outer, (program // SUBS).to(tl.int64), program % SUBS,
                      K=K, B=B, FP4=FP4, CHUNK=CHUNK)
    elif program < quantizers + E:
        _bucket_expert(Ids, Rows, Counts, Valid, program - quantizers, R=R, E=E,
                       Capacity=Capacity, RB=RB)
    else:
        _task_table(Ids, TaskExpert, TaskBegin, R=R, E=E, BM=BM, BE=BE, BT=BT,
                    TASKS=TASKS, RB=RB, TASK_BLOCK=TASK_BLOCK)


@triton.jit
def _reduce_routes(Y, Ids, Out, N: tl.constexpr, TopK: tl.constexpr, B: tl.constexpr):
    """Sum one token's per-route expert rows into its weighted output row.

    Routes are accumulated in ascending slot order, and a padding route (a
    negative id) contributes nothing, which is the arithmetic the recipe's
    ``where``/``sum`` chain performed in FP32 before the BF16 cast. Every slot's
    row load is issued under the padding mask instead of behind a branch, so the
    ``top_k`` loads of a column block overlap instead of waiting for one another.
    """
    token = tl.program_id(0).to(tl.int64)
    cols = tl.program_id(1) * B + tl.arange(0, B)
    live = cols < N
    acc = tl.zeros((B,), tl.float32)
    for slot in tl.static_range(TopK):
        route = token * TopK + slot
        present = tl.load(Ids + route) >= 0
        value = tl.load(Y + route * N + cols, live & present, 0).to(tl.float32)
        acc = tl.where(present, acc + value, acc)
    tl.store(Out + token * N + cols, acc.to(tl.bfloat16), live)
