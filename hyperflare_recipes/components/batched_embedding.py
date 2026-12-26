# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Gather a mapped BF16 embedding row in five groups of 1,024 values."""

import triton
import triton.language as tl


@triton.jit
def gather_batched_rows(
    table, ids, count, noise_row, out, capacity, table_rows, noise_token,
    WIDTH: tl.constexpr, STRIDE: tl.constexpr, BLOCK: tl.constexpr,
    HAS_COUNT: tl.constexpr, HAS_NOISE: tl.constexpr,
):
    tl.static_assert(WIDTH == 5 * BLOCK)
    row = tl.program_id(0)
    live = capacity
    if HAS_COUNT:
        live = tl.minimum(tl.maximum(tl.load(count).to(tl.int32), 0), capacity)
    active = row < live
    token = tl.minimum(tl.maximum(tl.load(ids + row).to(tl.int64), 0), table_rows - 1)
    src = table + token * STRIDE
    if HAS_NOISE:
        src = tl.where(token == noise_token, noise_row, src)
    dst = out + row.to(tl.int64) * WIDTH
    # Issue independent reads before any dependent store. With four warps,
    # each aligned group supplies eight BF16 values per thread.
    cols = tl.arange(0, BLOCK)
    a = tl.load(src + cols, mask=active, other=0.0)
    b = tl.load(src + BLOCK + cols, mask=active, other=0.0)
    c = tl.load(src + 2 * BLOCK + cols, mask=active, other=0.0)
    d = tl.load(src + 3 * BLOCK + cols, mask=active, other=0.0)
    e = tl.load(src + 4 * BLOCK + cols, mask=active, other=0.0)
    tl.store(dst + cols, a)
    tl.store(dst + BLOCK + cols, b)
    tl.store(dst + 2 * BLOCK + cols, c)
    tl.store(dst + 3 * BLOCK + cols, d)
    tl.store(dst + 4 * BLOCK + cols, e)
