# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Unbranched Triton draft-score reference kernel without neutral/grammar fast-path skips."""

import triton
import triton.language as tl


@triton.jit
def draft_scores_reference(
    Logits, Histogram, Candidates, Slots, Params, GrammarMask, GrammarEnabled, Scores, BlockMax,
    hist_stride, mask_stride, candidate_stride, GrammarMaskCount, mask_pos_stride,
    CAPACITY: tl.constexpr, V: tl.constexpr, PREFIX: tl.constexpr, BLOCK: tl.constexpr,
    BLOCKS: tl.constexpr, HAS_3D_GRAMMAR: tl.constexpr = False, GRAMMAR_ROWS: tl.constexpr = 0,
):
    """Score one vocabulary block unconditionally with IEEE division and NaN-preserving maxima."""
    row, block = tl.program_id(0), tl.program_id(1)
    safe = tl.minimum(tl.maximum(tl.load(Slots + row).to(tl.int64), 0), CAPACITY - 1)
    token = block * BLOCK + tl.arange(0, BLOCK)
    inside = token < V
    score = tl.load(Logits + row * V + token, mask=inside, other=0.).to(tl.float32)
    count = tl.load(Histogram + safe * hist_stride + token, mask=inside, other=0)
    for index in tl.static_range(PREFIX):
        draft = tl.load(Candidates + row * candidate_stride + index)
        count += ((token == draft) & (draft >= 0) & (draft < V)).to(tl.int32)
    temperature = tl.load(Params + safe * 6)
    repetition = tl.load(Params + safe * 6 + 3)
    presence = tl.load(Params + safe * 6 + 4)
    frequency = tl.load(Params + safe * 6 + 5)
    # IEEE division and no FMA contraction (via enable_fp_fusion=False) reproduce the unfused arithmetic.
    adjusted = tl.where(score > 0, tl.math.div_rn(score, repetition), score * repetition)
    score = tl.where(count > 0, adjusted, score)
    score = score - (count > 0).to(tl.float32) * presence - count.to(tl.float32) * frequency
    score = tl.math.div_rn(score, tl.where(temperature > 0, temperature, 1.))
    enabled = tl.load(GrammarEnabled + safe) != 0
    if HAS_3D_GRAMMAR:
        cnt = tl.load(GrammarMaskCount + safe)
        mask_active = (PREFIX < cnt) & (cnt <= GRAMMAR_ROWS)
        word = tl.load(
            GrammarMask + safe * mask_stride + tl.full((), PREFIX, dtype=tl.int64) * mask_pos_stride + token // 32,
            mask=inside & enabled & mask_active,
            other=0,
        )
        allowed = (~enabled) | (((word >> (token % 32)) & 1) != 0)
        score = tl.where(allowed, score, -float("inf"))
    else:
        word = tl.load(GrammarMask + safe * mask_stride + token // 32, mask=inside & enabled, other=0)
        allowed = (((word >> (token % 32)) & 1) != 0) | (~enabled)
        score = tl.where(allowed, score, -float("inf"))
    tl.store(Scores + row * V + token, score, mask=inside)
    has_nan = tl.max((inside & (score != score)).to(tl.int32), 0)
    maximum = tl.where(has_nan != 0, float("nan"), tl.max(tl.where(inside, score, -float("inf")), 0))
    tl.store(BlockMax + row * BLOCKS + block, maximum)
