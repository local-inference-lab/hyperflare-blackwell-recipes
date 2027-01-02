# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Vocabulary-parallel softmax, Markov Gumbel-Max proposals, and block verification.

Implements distributed online softmax and Philox4x32-10 Gumbel-Max sampling over
contiguous vocabulary shards, exact distributed top-k/top-p/min-p filtering via
``vocabulary_filter.filter_scores``, SM120-tuned Tensor-Core Markov proposal
scoring with two-stage parallel atomic reduction, and multi-step speculative
block verification following Sun et al. (2024, "Block Verification Accelerates
Speculative Decoding", arXiv:2403.10444).
"""

from __future__ import annotations

import torch
from torch.fx.experimental.proxy_tensor import get_proxy_mode
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from ignition.components.sampling import RUNNING
from ignition.preparation.persistent import persistent_copy, persistent_zeros
from ignition.preparation.scratch import bind_scratch
from ignition.preparation.triton import launch_triton, prepare_triton

from .collectives import PreparedAllGather
from .markov_sampling import RowScaledFP8MarkovWeight
from .speculation import SpeculativeAcceptance, TARGET_RNG_DOMAIN
from .vocabulary_filter import filter_scores

SUMMARY_WORDS = 32
NORM_STATS_WORDS = 4
ALLOWED_MARKOV_BATCHED_OPTS = (0, 1, 2, 3)
DEFAULT_MARKOV_BATCHED_OPT = 3
DEFAULT_VERIFY_SCORE_BLOCK = 2048
ALLOWED_VERIFY_SCORE_BLOCKS = (256, 512, 1024, 2048)
DEFAULT_VERIFY_CORRECTION_BLOCK = 1024
ALLOWED_VERIFY_CORRECTION_BLOCKS = (256, 512, 1024, 2048)

_TARGET_DOMAIN = tl.constexpr(TARGET_RNG_DOMAIN)
_GUMBEL_COUNTER_DOMAIN = tl.constexpr(0x47554D42)
_DEFAULT_BLOCK = 256
_BATCHED_MARKOV_BLOCK = 128


def _pad_pow2(n: int, minimum: int = 2) -> int:
    return max(minimum, triton.next_power_of_2(max(1, int(n))))


def _launch_op(op, args: tuple) -> None:
    """Launch a prepared Triton op safely under eager, CUDA graph, torch.compile, and interpreter."""
    compiling = torch.compiler.is_compiling() or get_proxy_mode() is not None
    if not compiling and op.compiled is None:
        if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "vocabulary_sampling cannot lazily compile during CUDA graph capture; "
                "prepare the sampling op before capture"
            )
        op.kernel[op.grid](*args, **op.options)
        return
    compiled = None if compiling else op.compiled
    launch_triton(op.kernel, compiled, args, op.grid, **op.options)


def verification_summary_words(width: int) -> int:
    """Return the per-rank FP32 word count for verification summary exchanges."""
    if type(width) is not int or width < 1:
        raise ValueError(f"verification width must be positive, got {width}")
    return max(SUMMARY_WORDS, 4 * (1 << (width - 1).bit_length()))


def sampling_policy_uses_filters(defaults) -> bool:
    """Return True when sampling defaults or declared ranges permit token filtering."""
    if defaults is None:
        return False
    if float(getattr(defaults, "top_p", 1.0)) < 1.0:
        return True
    if int(getattr(defaults, "top_k", -1)) > 0:
        return True
    if float(getattr(defaults, "min_p", 0.0)) > 0.0:
        return True
    ranges = getattr(defaults, "ranges", None)
    if ranges:
        top_p_range = ranges.get("top_p")
        if top_p_range is not None and float(top_p_range.min) < 1.0:
            return True
        min_p_range = ranges.get("min_p")
        if min_p_range is not None and float(min_p_range.max) > 0.0:
            return True
        top_k_range = ranges.get("top_k")
        if top_k_range is not None and int(top_k_range.max) > 0:
            return True
    return False


def _draw_reservation(width: int) -> int:
    """Return the per-round Philox counter reservation for target verification."""
    return max(4, ((int(width) + 3) // 4) * 4)


# ---------------------------------------------------------------------------
# Shared Triton Device Helpers (Zero Non-Constexpr Globals)
# ---------------------------------------------------------------------------


@triton.jit
def _philox_uniform_f32(seed, c0_u32, c1_u32, c2_u32, c3_u32):
    """Return a uniform FP32 draw in (0, 1] from Philox4x32-10."""
    bits, _, _, _ = tl.philox(seed, c0_u32, c1_u32, c2_u32, c3_u32)
    return (
        (bits >> 16).to(tl.float32) * 65536.0 + (bits & 65535).to(tl.float32) + 0.5
    ) * 2.3283064365386963e-10


@triton.jit
def _philox_gumbel_f32(seed, c0_u32, c1_u32, c2_u32, c3_u32):
    """Return a finite Gumbel(0, 1) draw -log(-log1p(-u)) from Philox4x32-10."""
    u = tl.minimum(_philox_uniform_f32(seed, c0_u32, c1_u32, c2_u32, c3_u32), 0.9999999403953552)
    return -tl.log(-libdevice.log1p(-u))


@triton.jit
def _gpu_release_fence(EMIT_GPU_FENCE: tl.constexpr = True):
    """Emit a GPU-scope acquire-release memory fence before atomic arrival."""
    if EMIT_GPU_FENCE:
        tl.debug_barrier()
        tl.inline_asm_elementwise(
            "fence.acq_rel.gpu; // $0", "=r", [], dtype=tl.int32, is_pure=False, pack=1
        )


@triton.jit
def _gpu_acquire_fence(EMIT_GPU_FENCE: tl.constexpr = True):
    """Emit a GPU-scope acquire-release memory fence after final atomic arrival."""
    if EMIT_GPU_FENCE:
        tl.inline_asm_elementwise(
            "fence.acq_rel.gpu; // $0", "=r", [], dtype=tl.int32, is_pure=False, pack=1
        )


@triton.jit
def _row_live_state(
    Slots,
    Generations,
    LiveRows,
    Generation,
    Status,
    row,
    CAPACITY: tl.constexpr,
    BATCH: tl.constexpr,
    RUNNING_STATE: tl.constexpr,
):
    """Return (is_live, safe_slot) with vectorized O(1)-register duplicate-slot exclusion."""
    live_cnt = tl.load(LiveRows)
    slot = tl.load(Slots + row).to(tl.int64)
    safe = tl.minimum(tl.maximum(slot, 0), CAPACITY - 1)
    selected = (
        (row < live_cnt)
        & (live_cnt >= 0)
        & (live_cnt <= BATCH)
        & (slot >= 0)
        & (slot < CAPACITY)
        & (tl.load(Generation + safe) == tl.load(Generations + row))
    )
    if BATCH == 1:
        is_live = selected & (tl.load(Status + safe) == RUNNING_STATE)
        return is_live, safe

    CHUNK: tl.constexpr = 64 if BATCH > 64 else (32 if BATCH > 32 else (16 if BATCH > 16 else (8 if BATCH > 8 else (4 if BATCH > 4 else 2))))
    sharing = tl.full((), 0, tl.int32)
    c_off = tl.arange(0, CHUNK)
    if BATCH <= CHUNK:
        o_in = c_off < BATCH
        o_slot = tl.load(Slots + c_off, mask=o_in, other=-1).to(tl.int64)
        o_safe = tl.minimum(tl.maximum(o_slot, 0), CAPACITY - 1)
        o_sel = (
            o_in
            & (c_off < live_cnt)
            & (live_cnt >= 0)
            & (live_cnt <= BATCH)
            & (o_slot >= 0)
            & (o_slot < CAPACITY)
            & (tl.load(Generation + o_safe, mask=o_in, other=0) == tl.load(Generations + c_off, mask=o_in, other=-1))
        )
        sharing = tl.sum((o_sel & (o_slot == slot)).to(tl.int32), axis=0)
    else:
        for base in range(0, BATCH, CHUNK):
            other = base + c_off
            o_in = other < BATCH
            o_slot = tl.load(Slots + other, mask=o_in, other=-1).to(tl.int64)
            o_safe = tl.minimum(tl.maximum(o_slot, 0), CAPACITY - 1)
            o_sel = (
                o_in
                & (other < live_cnt)
                & (live_cnt >= 0)
                & (live_cnt <= BATCH)
                & (o_slot >= 0)
                & (o_slot < CAPACITY)
                & (tl.load(Generation + o_safe, mask=o_in, other=0) == tl.load(Generations + other, mask=o_in, other=-1))
            )
            sharing += tl.sum((o_sel & (o_slot == slot)).to(tl.int32), axis=0)

    is_live = selected & (sharing <= 1) & (tl.load(Status + safe) == RUNNING_STATE)
    return is_live, safe


@triton.jit
def _batch_liveness_fast(
    Slots,
    Generations,
    LiveRows,
    Generation,
    Status,
    rows,
    in_b,
    CAPACITY: tl.constexpr,
    BATCH: tl.constexpr,
    RUNNING_STATE: tl.constexpr,
):
    """O(1) per-row liveness for high-CTA scoring kernels (exact duplicate check enforced in finalizers)."""
    live_cnt = tl.load(LiveRows)
    slot = tl.load(Slots + rows, mask=in_b, other=-1).to(tl.int64)
    safe = tl.minimum(tl.maximum(slot, 0), CAPACITY - 1)
    selected = (
        in_b
        & (rows < live_cnt)
        & (live_cnt >= 0)
        & (live_cnt <= BATCH)
        & (slot >= 0)
        & (slot < CAPACITY)
        & (tl.load(Generation + safe, mask=in_b, other=0) == tl.load(Generations + rows, mask=in_b, other=-1))
    )
    is_live = selected & (tl.load(Status + safe, mask=in_b, other=-1) == RUNNING_STATE)
    return is_live, safe


@triton.jit
def _batch_liveness_vec(
    Slots,
    Generations,
    LiveRows,
    Generation,
    Status,
    rows,
    in_b,
    CAPACITY: tl.constexpr,
    BATCH: tl.constexpr,
    BATCH_PAD: tl.constexpr,
    RUNNING_STATE: tl.constexpr,
):
    """Vectorized exact liveness with strict duplicate-slot exclusion across the full batch."""
    live_cnt = tl.load(LiveRows)
    slot = tl.load(Slots + rows, mask=in_b, other=-1).to(tl.int64)
    safe = tl.minimum(tl.maximum(slot, 0), CAPACITY - 1)
    selected = (
        in_b
        & (rows < live_cnt)
        & (live_cnt >= 0)
        & (live_cnt <= BATCH)
        & (slot >= 0)
        & (slot < CAPACITY)
        & (tl.load(Generation + safe, mask=in_b, other=0) == tl.load(Generations + rows, mask=in_b, other=-1))
    )
    all_r = tl.arange(0, BATCH_PAD)
    all_in = all_r < BATCH
    all_slot = tl.load(Slots + all_r, mask=all_in, other=-1).to(tl.int64)
    all_safe = tl.minimum(tl.maximum(all_slot, 0), CAPACITY - 1)
    all_sel = (
        all_in
        & (all_r < live_cnt)
        & (live_cnt >= 0)
        & (live_cnt <= BATCH)
        & (all_slot >= 0)
        & (all_slot < CAPACITY)
        & (tl.load(Generation + all_safe, mask=all_in, other=0) == tl.load(Generations + all_r, mask=all_in, other=-1))
    )
    dup = tl.sum((all_sel[None, :] & (all_slot[None, :] == slot[:, None])).to(tl.int32), axis=1) > 1
    is_live = selected & (~dup) & (tl.load(Status + safe, mask=in_b, other=-1) == RUNNING_STATE)
    return is_live, safe


@triton.jit
def _check_filter_policy(
    Params,
    TopK,
    safe,
    VOCAB: tl.constexpr,
    PARAMETERS: tl.constexpr,
    REJECT_FILTERS: tl.constexpr,
):
    """Validate sampling filter parameters and optionally reject unprepared filters."""
    top_p = tl.load(Params + safe * PARAMETERS + 1)
    min_p = tl.load(Params + safe * PARAMETERS + 2)
    ok = (top_p >= 0.0) & (top_p <= 1.0) & (min_p >= 0.0) & (min_p <= 1.0)
    if REJECT_FILTERS:
        ok = ok & (top_p == 1.0) & (min_p == 0.0)
        if TopK is not None:
            k = tl.load(TopK + safe)
            ok = ok & ((k <= 0) | (k >= VOCAB))
    return ok


@triton.jit
def _reduce_softmax_partials_to_summary(
    Partials,
    Summary,
    out_idx,
    BLOCKS: tl.constexpr,
    PAD: tl.constexpr,
    HAS_CONFIDENCE: tl.constexpr,
    COHERENT: tl.constexpr = False,
):
    """Chunk-safe deterministic reduction of per-tile softmax partials into a 32-word rank summary."""
    partial_words: tl.constexpr = 6 if HAS_CONFIDENCE else 5
    CHUNK: tl.constexpr = 512 if PAD > 512 else PAD
    pbase = out_idx.to(tl.int64) * partial_words * BLOCKS
    c_off = tl.arange(0, CHUNK)

    if BLOCKS <= CHUNK:
        in_t = c_off < BLOCKS
        if COHERENT:
            t_max = tl.load(Partials + pbase + c_off, mask=in_t, other=-float("inf"), cache_modifier=".cg")
            t_sum = tl.load(Partials + pbase + BLOCKS + c_off, mask=in_t, other=0.0, cache_modifier=".cg")
            t_key = tl.load(Partials + pbase + 2 * BLOCKS + c_off, mask=in_t, other=-float("inf"), cache_modifier=".cg")
            t_tok = tl.load(Partials + pbase + 3 * BLOCKS + c_off, mask=in_t, other=0.0, cache_modifier=".cg")
            t_bad = tl.load(Partials + pbase + 4 * BLOCKS + c_off, mask=in_t, other=0.0, cache_modifier=".cg")
        else:
            t_max = tl.load(Partials + pbase + c_off, mask=in_t, other=-float("inf"))
            t_sum = tl.load(Partials + pbase + BLOCKS + c_off, mask=in_t, other=0.0)
            t_key = tl.load(Partials + pbase + 2 * BLOCKS + c_off, mask=in_t, other=-float("inf"))
            t_tok = tl.load(Partials + pbase + 3 * BLOCKS + c_off, mask=in_t, other=0.0)
            t_bad = tl.load(Partials + pbase + 4 * BLOCKS + c_off, mask=in_t, other=0.0)

        r_max = tl.max(t_max, axis=0)
        safe_max = tl.where((r_max == r_max) & (r_max > -float("inf")) & (r_max < float("inf")), r_max, 0.0)
        valid_tile = in_t & (t_max > -float("inf")) & (t_max == t_max)
        scale = tl.where(r_max < float("inf"), tl.where(valid_tile, tl.exp(t_max - safe_max), 0.0), 0.0)
        r_sum = tl.sum(t_sum * scale, axis=0)

        r_key, k_idx = tl.max(t_key, axis=0, return_indices=True, return_indices_tie_break_left=True)
        has_key = (r_key == r_key) & (r_key > -float("inf"))
        r_tok = tl.where(has_key, tl.sum(tl.where(c_off == k_idx, t_tok, 0.0), axis=0), 0.0)
        r_bad = tl.where(tl.sum(tl.where(in_t & (t_bad != 0.0), 1.0, 0.0), axis=0) != 0.0, 1.0, 0.0)

        r_sum2 = tl.full((), 0.0, tl.float32)
        if HAS_CONFIDENCE:
            if COHERENT:
                t_sum2 = tl.load(Partials + pbase + 5 * BLOCKS + c_off, mask=in_t, other=0.0, cache_modifier=".cg")
            else:
                t_sum2 = tl.load(Partials + pbase + 5 * BLOCKS + c_off, mask=in_t, other=0.0)
            r_sum2 = tl.sum(t_sum2 * scale * scale, axis=0)
    else:
        r_max = tl.full((), -float("inf"), tl.float32)
        r_sum = tl.full((), 0.0, tl.float32)
        r_sum2 = tl.full((), 0.0, tl.float32)
        r_key = tl.full((), -float("inf"), tl.float32)
        r_tok = tl.full((), 0.0, tl.float32)
        r_bad = tl.full((), 0.0, tl.float32)
        for t0 in range(0, BLOCKS, CHUNK):
            t = t0 + c_off
            in_t = t < BLOCKS
            if COHERENT:
                t_max = tl.load(Partials + pbase + t, mask=in_t, other=-float("inf"), cache_modifier=".cg")
                t_sum = tl.load(Partials + pbase + BLOCKS + t, mask=in_t, other=0.0, cache_modifier=".cg")
                t_key = tl.load(Partials + pbase + 2 * BLOCKS + t, mask=in_t, other=-float("inf"), cache_modifier=".cg")
                t_tok = tl.load(Partials + pbase + 3 * BLOCKS + t, mask=in_t, other=0.0, cache_modifier=".cg")
                t_bad = tl.load(Partials + pbase + 4 * BLOCKS + t, mask=in_t, other=0.0, cache_modifier=".cg")
            else:
                t_max = tl.load(Partials + pbase + t, mask=in_t, other=-float("inf"))
                t_sum = tl.load(Partials + pbase + BLOCKS + t, mask=in_t, other=0.0)
                t_key = tl.load(Partials + pbase + 2 * BLOCKS + t, mask=in_t, other=-float("inf"))
                t_tok = tl.load(Partials + pbase + 3 * BLOCKS + t, mask=in_t, other=0.0)
                t_bad = tl.load(Partials + pbase + 4 * BLOCKS + t, mask=in_t, other=0.0)
            c_max = tl.max(t_max, axis=0)
            c_safe = tl.where((c_max == c_max) & (c_max > -float("inf")) & (c_max < float("inf")), c_max, 0.0)
            c_valid = in_t & (t_max > -float("inf")) & (t_max == t_max)
            c_scale = tl.where(c_max < float("inf"), tl.where(c_valid, tl.exp(t_max - c_safe), 0.0), 0.0)
            c_sum = tl.sum(t_sum * c_scale, axis=0)
            m_new = tl.maximum(r_max, c_max)
            m_safe = tl.where((m_new == m_new) & (m_new > -float("inf")) & (m_new < float("inf")), m_new, 0.0)
            a_prev = tl.where((r_max > -float("inf")) & (m_new < float("inf")), tl.exp(r_max - m_safe), 0.0)
            a_cur = tl.where((c_max > -float("inf")) & (m_new < float("inf")), tl.exp(c_max - m_safe), 0.0)
            r_sum = r_sum * a_prev + c_sum * a_cur
            if HAS_CONFIDENCE:
                if COHERENT:
                    t_sum2 = tl.load(Partials + pbase + 5 * BLOCKS + t, mask=in_t, other=0.0, cache_modifier=".cg")
                else:
                    t_sum2 = tl.load(Partials + pbase + 5 * BLOCKS + t, mask=in_t, other=0.0)
                c_sum2 = tl.sum(t_sum2 * c_scale * c_scale, axis=0)
                r_sum2 = r_sum2 * (a_prev * a_prev) + c_sum2 * (a_cur * a_cur)
            r_max = m_new
            c_key, k_idx = tl.max(t_key, axis=0, return_indices=True, return_indices_tie_break_left=True)
            c_tok = tl.sum(tl.where(c_off == k_idx, t_tok, 0.0), axis=0)
            take = c_key > r_key
            r_tok = tl.where(take, c_tok, r_tok)
            r_key = tl.where(take, c_key, r_key)
            r_bad = tl.where(tl.sum(tl.where(in_t & (t_bad != 0.0), 1.0, 0.0), axis=0) != 0.0, 1.0, r_bad)
        r_tok = tl.where((r_key == r_key) & (r_key > -float("inf")), r_tok, 0.0)

    sbase = out_idx.to(tl.int64) * 32
    tl.store(Summary + sbase + 0, r_max)
    tl.store(Summary + sbase + 1, r_sum)
    tl.store(Summary + sbase + 2, r_key)
    tl.store(Summary + sbase + 3, r_tok)
    tl.store(Summary + sbase + 4, r_bad)
    if HAS_CONFIDENCE:
        tl.store(Summary + sbase + 5, r_sum2)


@triton.jit
def _reduce_raw_lse_partials_to_summary(
    RawPartials,
    Summary,
    out_idx,
    want_raw,
    BLOCKS: tl.constexpr,
    PAD: tl.constexpr,
    COHERENT: tl.constexpr = False,
):
    """Reduce per-tile ``RawPartials`` (raw max, raw sum) into ``Summary[sbase+6..7]``."""
    sbase = out_idx.to(tl.int64) * 32
    if want_raw:
        CHUNK: tl.constexpr = 512 if PAD > 512 else PAD
        c_off = tl.arange(0, CHUNK)
        rbase = out_idx.to(tl.int64) * 2 * BLOCKS
        if BLOCKS <= CHUNK:
            in_t = c_off < BLOCKS
            if COHERENT:
                rmax_t = tl.load(RawPartials + rbase + c_off, mask=in_t, other=-float("inf"), cache_modifier=".cg")
                rsum_t = tl.load(RawPartials + rbase + BLOCKS + c_off, mask=in_t, other=0.0, cache_modifier=".cg")
            else:
                rmax_t = tl.load(RawPartials + rbase + c_off, mask=in_t, other=-float("inf"))
                rsum_t = tl.load(RawPartials + rbase + BLOCKS + c_off, mask=in_t, other=0.0)
            r_max = tl.max(rmax_t, axis=0)
            r_safe = tl.where((r_max == r_max) & (r_max > -float("inf")) & (r_max < float("inf")), r_max, 0.0)
            r_sum = tl.sum(
                tl.where(
                    r_max < float("inf"),
                    tl.where(in_t & (rmax_t > -float("inf")), rsum_t * tl.exp(rmax_t - r_safe), 0.0),
                    0.0,
                ),
                axis=0,
            )
        else:
            r_max = tl.full((), -float("inf"), tl.float32)
            r_sum = tl.full((), 0.0, tl.float32)
            for t0 in range(0, BLOCKS, CHUNK):
                t = t0 + c_off
                in_t = t < BLOCKS
                if COHERENT:
                    rmax_t = tl.load(RawPartials + rbase + t, mask=in_t, other=-float("inf"), cache_modifier=".cg")
                    rsum_t = tl.load(RawPartials + rbase + BLOCKS + t, mask=in_t, other=0.0, cache_modifier=".cg")
                else:
                    rmax_t = tl.load(RawPartials + rbase + t, mask=in_t, other=-float("inf"))
                    rsum_t = tl.load(RawPartials + rbase + BLOCKS + t, mask=in_t, other=0.0)
                cm = tl.max(rmax_t, axis=0)
                cs = tl.where((cm == cm) & (cm > -float("inf")) & (cm < float("inf")), cm, 0.0)
                c_sum = tl.sum(
                    tl.where(
                        cm < float("inf"),
                        tl.where(in_t & (rmax_t > -float("inf")), rsum_t * tl.exp(rmax_t - cs), 0.0),
                        0.0,
                    ),
                    axis=0,
                )
                mn = tl.maximum(r_max, cm)
                mns = tl.where((mn == mn) & (mn > -float("inf")) & (mn < float("inf")), mn, 0.0)
                ap = tl.where((r_max > -float("inf")) & (mn < float("inf")), tl.exp(r_max - mns), 0.0)
                ac = tl.where((cm > -float("inf")) & (mn < float("inf")), tl.exp(cm - mns), 0.0)
                r_sum = r_sum * ap + c_sum * ac
                r_max = mn
        tl.store(Summary + sbase + 6, r_max)
        tl.store(Summary + sbase + 7, r_sum)
    else:
        tl.store(Summary + sbase + 6, -float("inf"))
        tl.store(Summary + sbase + 7, 0.0)


@triton.jit
def _reduce_gathered_softmax_record(
    Records,
    out_idx,
    WORLD: tl.constexpr,
    RANK_PAD: tl.constexpr,
    HAS_CONFIDENCE: tl.constexpr,
    HAS_RAW_LSE: tl.constexpr,
):
    """Reduce gathered 32-word rank summaries into global softmax statistics."""
    ranks = tl.arange(0, RANK_PAD)
    in_r = ranks < WORLD
    base = (out_idx.to(tl.int64) * WORLD + ranks) * 32

    r_max = tl.load(Records + base + 0, mask=in_r, other=-float("inf"))
    r_sum = tl.load(Records + base + 1, mask=in_r, other=0.0)
    r_key = tl.load(Records + base + 2, mask=in_r, other=-float("inf"))
    r_tok = tl.load(Records + base + 3, mask=in_r, other=0.0)
    r_bad = tl.load(Records + base + 4, mask=in_r, other=0.0)

    g_max = tl.max(r_max, axis=0)
    safe_gmax = tl.where((g_max == g_max) & (g_max > -float("inf")) & (g_max < float("inf")), g_max, 0.0)
    valid_r = in_r & (r_max > -float("inf")) & (r_max == r_max)
    scale = tl.where(g_max < float("inf"), tl.where(valid_r, tl.exp(r_max - safe_gmax), 0.0), 0.0)
    g_sum = tl.sum(r_sum * scale, axis=0)

    g_sum2 = tl.full((), 0.0, tl.float32)
    if HAS_CONFIDENCE:
        r_sum2 = tl.load(Records + base + 5, mask=in_r, other=0.0)
        g_sum2 = tl.sum(r_sum2 * scale * scale, axis=0)

    g_key = tl.max(r_key, axis=0)
    has_key = (g_key == g_key) & (g_key > -float("inf"))
    tie_tok = tl.where(in_r & (r_key == g_key), r_tok, float("inf"))
    g_tok = tl.where(has_key, tl.min(tie_tok, axis=0), 0.0)
    any_bad = tl.sum(tl.where(in_r & (r_bad != 0.0), 1.0, 0.0), axis=0) != 0.0

    raw_lse = tl.full((), 0.0, tl.float32)
    if HAS_RAW_LSE:
        raw_m = tl.load(Records + base + 6, mask=in_r, other=-float("inf"))
        raw_s = tl.load(Records + base + 7, mask=in_r, other=0.0)
        raw_gm = tl.max(raw_m, axis=0)
        raw_safe = tl.where((raw_gm == raw_gm) & (raw_gm > -float("inf")) & (raw_gm < float("inf")), raw_gm, 0.0)
        raw_gs = tl.sum(
            tl.where(raw_gm < float("inf"), tl.where(in_r & (raw_m > -float("inf")), raw_s * tl.exp(raw_m - raw_safe), 0.0), 0.0),
            axis=0,
        )
        raw_lse = tl.where(
            (raw_gm > -float("inf")) & (raw_gm < float("inf")) & (raw_gs > 0.0),
            raw_gm + tl.log(raw_gs),
            0.0,
        )

    return g_max, g_sum, g_sum2, g_tok, any_bad, raw_lse


# ---------------------------------------------------------------------------
# Step Gate Preparation Kernel
# ---------------------------------------------------------------------------


@triton.jit
def _prepare_proposal_step_gates(
    Limits,
    Valid,
    Tokens,
    Confidence,
    Gates,
    Slots,
    Generations,
    LiveRows,
    Generation,
    Status,
    BATCH: tl.constexpr,
    WIDTH: tl.constexpr,
    ACTIVE_STEPS: tl.constexpr,
    BATCH_PAD: tl.constexpr,
    STEP_PAD: tl.constexpr,
    CAPACITY: tl.constexpr = 1,
    RUNNING: tl.constexpr = 1,
    HAS_CONFIDENCE: tl.constexpr = False,
    HAS_LIVENESS: tl.constexpr = False,
):
    """Build per-step proposal execution gates and clear unexecuted draft slots."""
    rows = tl.arange(0, BATCH_PAD)
    steps = tl.arange(0, STEP_PAD)
    in_b = rows < BATCH
    in_w = steps < WIDTH
    lim = tl.load(Limits + rows, mask=in_b, other=0)

    if HAS_LIVENESS:
        live_cnt = tl.load(LiveRows)
        slot = tl.load(Slots + rows, mask=in_b, other=-1).to(tl.int64)
        safe = tl.minimum(tl.maximum(slot, 0), CAPACITY - 1)
        selected = (
            in_b
            & (rows < live_cnt)
            & (live_cnt >= 0)
            & (live_cnt <= BATCH)
            & (slot >= 0)
            & (slot < CAPACITY)
            & (tl.load(Generation + safe, mask=in_b, other=0) == tl.load(Generations + rows, mask=in_b, other=0))
        )
        same = selected[:, None] & selected[None, :] & (slot[:, None] == slot[None, :])
        dup = tl.sum(same.to(tl.int32), axis=1) > 1
        row_live = selected & (~dup) & (tl.load(Status + safe, mask=in_b, other=0) == RUNNING)
        lim = tl.where(row_live, lim, 0)

    drafts_allowed = tl.minimum(tl.maximum(lim - 1, 0), ACTIVE_STEPS)
    keep = in_b[:, None] & in_w[None, :] & (steps[None, :] < drafts_allowed[:, None])
    clear = in_b[:, None] & in_w[None, :] & (~keep)

    idx = rows[:, None] * WIDTH + steps[None, :]
    tl.store(Valid + idx, tl.zeros((BATCH_PAD, STEP_PAD), dtype=tl.int1), mask=clear)
    tl.store(Tokens + idx, tl.zeros((BATCH_PAD, STEP_PAD), dtype=tl.int64), mask=clear)
    if HAS_CONFIDENCE:
        tl.store(Confidence + idx, tl.zeros((BATCH_PAD, STEP_PAD), dtype=tl.float32), mask=clear)

    any_active = tl.max(keep.to(tl.int32), axis=0)
    tl.store(Gates + steps * 4, any_active, mask=steps < ACTIVE_STEPS)


# ---------------------------------------------------------------------------
# Target & Scalar-Markov Scoring, Reduction, and Finalization Kernels
# ---------------------------------------------------------------------------


@triton.jit
def _write_tp1_direct_scalar(
    Offset,
    NormStats,
    Valid,
    Tokens,
    Confidence,
    Params,
    TopK,
    Slots,
    Generations,
    LiveRows,
    Generation,
    Status,
    TokenLimits,
    row,
    col,
    r_max,
    r_sum,
    r_sum2,
    r_tok,
    r_bad,
    LOCAL: tl.constexpr,
    VOCAB: tl.constexpr,
    WIDTH: tl.constexpr,
    CAPACITY: tl.constexpr,
    BATCH: tl.constexpr,
    RUNNING_STATE: tl.constexpr,
    SAMPLE: tl.constexpr,
    HAS_LIMITS: tl.constexpr,
    HAS_CONFIDENCE: tl.constexpr,
    PARAMETERS: tl.constexpr,
    REJECT_FILTERS: tl.constexpr,
):
    """Single-launch TP1 deferred finalizer executed directly by the last-arriving CTA."""
    logical_idx = row.to(tl.int64) * WIDTH + col
    is_live, safe = _row_live_state(
        Slots, Generations, LiveRows, Generation, Status, row,
        CAPACITY=CAPACITY, BATCH=BATCH, RUNNING_STATE=RUNNING_STATE,
    )
    in_limit = tl.full((), 1, tl.int1)
    if HAS_LIMITS:
        lim = tl.load(TokenLimits + row)
        if SAMPLE:
            in_limit = col < (lim - 1)
        else:
            in_limit = col < lim
    filter_ok = _check_filter_policy(
        Params, TopK, safe, VOCAB=VOCAB, PARAMETERS=PARAMETERS, REJECT_FILTERS=REJECT_FILTERS,
    )
    temp = tl.load(Params + safe * PARAMETERS + 0)
    temp_ok = (temp == temp) & (tl.abs(temp) < float("inf"))
    finite = (
        (r_max == r_max)
        & (tl.abs(r_max) < float("inf"))
        & (r_sum == r_sum)
        & (r_sum > 0.0)
        & (r_sum < float("inf"))
    )
    row_valid = is_live & in_limit & filter_ok & temp_ok & (r_bad == 0.0) & finite
    vocab_offset = tl.load(Offset).to(tl.int32)
    local_end = tl.minimum(VOCAB, vocab_offset + LOCAL)
    if row_valid:
        if temp <= 0.0:
            best_i32 = r_tok.to(tl.int32)
            local_mass = tl.where((best_i32 >= vocab_offset) & (best_i32 < local_end), 1.0, 0.0)
            ns3 = r_tok
        else:
            local_mass = tl.full((), 1.0, tl.float32)
            ns3 = tl.full((), -1.0, tl.float32)
        ns0, ns1, ns2 = r_max, r_sum, local_mass
    else:
        ns0 = tl.full((), 0.0, tl.float32)
        ns1 = tl.full((), 1.0, tl.float32)
        ns2 = tl.where(vocab_offset == 0, 1.0, 0.0)
        ns3 = tl.full((), 0.0, tl.float32)

    nbase = logical_idx * 4
    tl.store(NormStats + nbase + 0, ns0)
    tl.store(NormStats + nbase + 1, ns1)
    tl.store(NormStats + nbase + 2, ns2)
    tl.store(NormStats + nbase + 3, ns3)
    tl.store(Valid + logical_idx, row_valid)
    if SAMPLE and (Tokens is not None):
        tl.store(Tokens + logical_idx, tl.where(row_valid, r_tok.to(tl.int64), 0))
    if HAS_CONFIDENCE and (Confidence is not None):
        tl.store(Confidence + logical_idx, tl.where(row_valid, tl.math.div_rn(r_sum2, r_sum * r_sum), 0.0))


@triton.jit
def _score_tiles(
    Offset,
    Logits,
    Scores,
    Partials,
    Embedding,
    Head,
    Scale,
    Pending,
    Drafts,
    Histogram,
    Slots,
    Generations,
    LiveRows,
    Generation,
    Status,
    Params,
    TopK,
    GrammarMask,
    GrammarEnabled,
    Seeds,
    Offsets,
    TokenLimits,
    StepGate,
    SampleIndices,
    SampleLimits,
    logit_row_stride,
    logit_step_stride,
    hist_stride,
    grammar_stride,
    RawPartials=None,
    LogprobRequested=None,
    Summary=None,
    ArrivalCounts=None,
    RowOffsets=None,
    RowMaskIndex=None,
    CompactMasks=None,
    compact_mask_stride=1,
    NormStats=None,
    Valid=None,
    Tokens=None,
    Confidence=None,
    LOCAL: tl.constexpr = 256,
    VOCAB: tl.constexpr = 256,
    WIDTH: tl.constexpr = 1,
    DRAFTS: tl.constexpr = 0,
    PREFIX: tl.constexpr = 0,
    BLOCKS: tl.constexpr = 1,
    CAPACITY: tl.constexpr = 1,
    BATCH: tl.constexpr = 1,
    RUNNING: tl.constexpr = 1,
    MARKOV: tl.constexpr = False,
    RANK: tl.constexpr = 64,
    FP8: tl.constexpr = False,
    SAMPLE: tl.constexpr = False,
    STEP: tl.constexpr = 0,
    BLOCK: tl.constexpr = 256,
    HAS_LIMITS: tl.constexpr = False,
    STAGED: tl.constexpr = False,
    PARAMETERS: tl.constexpr = 6,
    HAS_GATE: tl.constexpr = False,
    MARKOV_CHUNK: tl.constexpr = 32,
    FUSE_SUMMARY: tl.constexpr = False,
    SUMMARY_PAD: tl.constexpr = 1,
    HAS_CONFIDENCE: tl.constexpr = False,
    HAS_INDICES: tl.constexpr = False,
    HAS_RAW_LSE: tl.constexpr = False,
    HAS_ASYNC_GRAMMAR: tl.constexpr = False,
    HAS_ROW_OFFSETS: tl.constexpr = False,
    MAX_PACKED_ROWS: tl.constexpr = 1,
    ASYNC_MASK_WORDS: tl.constexpr = 1,
    MAX_MASK_ROWS: tl.constexpr = 1,
    EMIT_GPU_FENCE: tl.constexpr = True,
    DIRECT_TP1_FINALIZE: tl.constexpr = False,
    REJECT_FILTERS: tl.constexpr = False,
    PACKED_ROWS: tl.constexpr = 0,
):
    """Score local vocabulary tiles with optional Markov bias, penalties, grammar, and Gumbel keys."""
    if HAS_GATE:
        if tl.load(StepGate) == 0:
            return

    tile = tl.program_id(0)
    pid1 = tl.program_id(1)
    if SAMPLE:
        row = pid1
        col = STEP
        out_idx = pid1
    else:
        row = pid1 // WIDTH
        col = pid1 % WIDTH
        out_idx = pid1

    partial_words: tl.constexpr = 6 if HAS_CONFIDENCE else 5
    pbase = out_idx.to(tl.int64) * partial_words * BLOCKS + tile

    live_cnt = tl.load(LiveRows)
    row_active = (live_cnt >= 0) & (live_cnt <= BATCH) & (row < live_cnt)
    if HAS_LIMITS:
        lim = tl.load(TokenLimits + row)
        if SAMPLE:
            row_active = row_active & (col < lim - 1)
        else:
            row_active = row_active & (col < lim)

    phys = pid1.to(tl.int64)
    if HAS_INDICES:
        s_lim = tl.load(SampleLimits + row)
        row_active = row_active & (col < s_lim)
        raw_phys = tl.load(SampleIndices + pid1).to(tl.int64)
        phys_ok = raw_phys >= 0
        if PACKED_ROWS > 0:
            phys_ok = phys_ok & (raw_phys < PACKED_ROWS)
        row_active = row_active & phys_ok
        phys = tl.where(row_active, raw_phys, 0)

    if not row_active:
        tl.store(Partials + pbase + 0 * BLOCKS, -float("inf"))
        tl.store(Partials + pbase + 1 * BLOCKS, 0.0)
        tl.store(Partials + pbase + 2 * BLOCKS, -float("inf"))
        tl.store(Partials + pbase + 3 * BLOCKS, 0.0)
        tl.store(Partials + pbase + 4 * BLOCKS, 0.0)
        if HAS_CONFIDENCE:
            tl.store(Partials + pbase + 5 * BLOCKS, 0.0)
        if HAS_RAW_LSE and not (FUSE_SUMMARY and BLOCKS == 1):
            rbase = out_idx.to(tl.int64) * 2 * BLOCKS + tile
            tl.store(RawPartials + rbase + 0 * BLOCKS, -float("inf"))
            tl.store(RawPartials + rbase + 1 * BLOCKS, 0.0)
        if FUSE_SUMMARY:
            if BLOCKS == 1:
                if DIRECT_TP1_FINALIZE:
                    _write_tp1_direct_scalar(
                        Offset, NormStats, Valid, Tokens, Confidence,
                        Params, TopK, Slots, Generations, LiveRows, Generation, Status, TokenLimits,
                        row, col, tl.full((), -float("inf"), tl.float32), tl.full((), 0.0, tl.float32),
                        tl.full((), 0.0, tl.float32), tl.full((), 0.0, tl.float32), tl.full((), 0.0, tl.float32),
                        LOCAL=LOCAL, VOCAB=VOCAB, WIDTH=WIDTH, CAPACITY=CAPACITY, BATCH=BATCH,
                        RUNNING_STATE=RUNNING, SAMPLE=SAMPLE, HAS_LIMITS=HAS_LIMITS,
                        HAS_CONFIDENCE=HAS_CONFIDENCE, PARAMETERS=PARAMETERS, REJECT_FILTERS=REJECT_FILTERS,
                    )
                else:
                    sbase = out_idx.to(tl.int64) * 32
                    tl.store(Summary + sbase + 0, -float("inf"))
                    tl.store(Summary + sbase + 1, 0.0)
                    tl.store(Summary + sbase + 2, -float("inf"))
                    tl.store(Summary + sbase + 3, 0.0)
                    tl.store(Summary + sbase + 4, 0.0)
                    if HAS_CONFIDENCE:
                        tl.store(Summary + sbase + 5, 0.0)
                    if HAS_RAW_LSE:
                        tl.store(Summary + sbase + 6, -float("inf"))
                        tl.store(Summary + sbase + 7, 0.0)
            else:
                if EMIT_GPU_FENCE:
                    tl.debug_barrier()
                    arrived = tl.atomic_add(ArrivalCounts + out_idx, 1, sem="acq_rel", scope="gpu") + 1
                else:
                    arrived = tl.atomic_add(ArrivalCounts + out_idx, 1) + 1
                if arrived == BLOCKS:
                    if DIRECT_TP1_FINALIZE:
                        _write_tp1_direct_scalar(
                            Offset, NormStats, Valid, Tokens, Confidence,
                            Params, TopK, Slots, Generations, LiveRows, Generation, Status, TokenLimits,
                            row, col, tl.full((), -float("inf"), tl.float32), tl.full((), 0.0, tl.float32),
                            tl.full((), 0.0, tl.float32), tl.full((), 0.0, tl.float32), tl.full((), 0.0, tl.float32),
                            LOCAL=LOCAL, VOCAB=VOCAB, WIDTH=WIDTH, CAPACITY=CAPACITY, BATCH=BATCH,
                            RUNNING_STATE=RUNNING, SAMPLE=SAMPLE, HAS_LIMITS=HAS_LIMITS,
                            HAS_CONFIDENCE=HAS_CONFIDENCE, PARAMETERS=PARAMETERS, REJECT_FILTERS=REJECT_FILTERS,
                        )
                    else:
                        _reduce_softmax_partials_to_summary(
                            Partials, Summary, out_idx,
                            BLOCKS=BLOCKS, PAD=SUMMARY_PAD, HAS_CONFIDENCE=HAS_CONFIDENCE, COHERENT=EMIT_GPU_FENCE,
                        )
                        if HAS_RAW_LSE:
                            sbase = out_idx.to(tl.int64) * 32
                            tl.store(Summary + sbase + 6, -float("inf"))
                            tl.store(Summary + sbase + 7, 0.0)
                    if EMIT_GPU_FENCE:
                        tl.debug_barrier()
                        tl.atomic_xchg(ArrivalCounts + out_idx, 0, sem="release", scope="gpu")
                    else:
                        tl.store(ArrivalCounts + out_idx, 0)
        return

    vocab_offset = tl.load(Offset).to(tl.int32)
    local_col = tile * BLOCK + tl.arange(0, BLOCK)
    global_tok = vocab_offset + local_col
    in_local = local_col < LOCAL
    in_vocab = in_local & (global_tok < VOCAB)

    if HAS_INDICES:
        logit_ptr = Logits + phys * logit_row_stride + local_col
        score_ptr = Scores + phys * LOCAL + local_col
    else:
        logit_ptr = Logits + row.to(tl.int64) * logit_row_stride + col * logit_step_stride + local_col
        score_ptr = Scores + (row.to(tl.int64) * WIDTH + col) * LOCAL + local_col

    if MARKOV:
        raw_x = tl.load(logit_ptr, mask=in_vocab, other=-float("inf"), eviction_policy="evict_first").to(tl.float32)
    else:
        raw_x = tl.load(logit_ptr, mask=in_vocab, other=-float("inf")).to(tl.float32)

    slot = tl.load(Slots + row).to(tl.int64)
    safe = tl.minimum(tl.maximum(slot, 0), CAPACITY - 1)

    want_raw = tl.full((), 0, tl.int1)
    raw_max_out = tl.full((), -float("inf"), tl.float32)
    raw_sum_out = tl.full((), 0.0, tl.float32)
    if HAS_RAW_LSE:
        want_raw = tl.full((), 1, tl.int1)
        if LogprobRequested is not None:
            want_raw = tl.load(LogprobRequested + safe) != 0
        rbase = out_idx.to(tl.int64) * 2 * BLOCKS + tile
        if want_raw:
            raw_clean = tl.where(in_vocab & (raw_x == raw_x), raw_x, -float("inf"))
            raw_max = tl.max(raw_clean, axis=0)
            raw_safe = tl.where((raw_max > -float("inf")) & (raw_max < float("inf")), raw_max, 0.0)
            raw_w = tl.where(
                raw_max < float("inf"),
                tl.where(in_vocab & (raw_clean > -float("inf")), tl.exp(raw_clean - raw_safe), 0.0),
                0.0,
            )
            raw_max_out = raw_max
            raw_sum_out = tl.sum(raw_w, axis=0)
            if not (FUSE_SUMMARY and BLOCKS == 1):
                tl.store(RawPartials + rbase + 0 * BLOCKS, raw_max_out)
                tl.store(RawPartials + rbase + 1 * BLOCKS, raw_sum_out)
        elif not (FUSE_SUMMARY and BLOCKS == 1):
            tl.store(RawPartials + rbase + 0 * BLOCKS, -float("inf"))
            tl.store(RawPartials + rbase + 1 * BLOCKS, 0.0)

    score = raw_x
    prev_bad = tl.full((), 0, tl.int1)
    if MARKOV:
        if STAGED:
            if (STEP == 0) and (Pending is not None):
                prev_tok = tl.load(Pending + row).to(tl.int64)
                prev_bad = (prev_tok < 0) | (prev_tok >= VOCAB)
            emb_row = row.to(tl.int64)
        else:
            if STEP == 0:
                prev_tok = tl.load(Pending + row).to(tl.int64)
            else:
                prev_tok = tl.load(Drafts + row.to(tl.int64) * DRAFTS + (STEP - 1)).to(tl.int64)
            prev_bad = (prev_tok < 0) | (prev_tok >= VOCAB)
            emb_row = tl.minimum(tl.maximum(prev_tok, 0), VOCAB - 1)
        acc = tl.zeros((BLOCK,), dtype=tl.float32)
        for k0 in tl.static_range(0, RANK, MARKOV_CHUNK):
            k = k0 + tl.arange(0, MARKOV_CHUNK)
            in_k = k < RANK
            e_vec = tl.load(Embedding + emb_row * RANK + k, mask=in_k, other=0.0).to(tl.float32)
            w_tile = tl.load(
                Head + local_col[:, None].to(tl.int64) * RANK + k[None, :],
                mask=in_vocab[:, None] & in_k[None, :],
                other=0.0,
                eviction_policy="evict_last",
            ).to(tl.float32)
            acc += tl.sum(w_tile * e_vec[None, :], axis=1)
        if FP8:
            row_scale = tl.load(Scale + local_col, mask=in_vocab, other=0.0).to(tl.float32)
            acc = acc * row_scale
        score = tl.where(in_vocab, raw_x + acc, -float("inf"))

    temp = tl.load(Params + safe * PARAMETERS + 0)
    rep = tl.load(Params + safe * PARAMETERS + 3)
    pres = tl.load(Params + safe * PARAMETERS + 4)
    freq = tl.load(Params + safe * PARAMETERS + 5)

    if Histogram is not None:
        neutral_pen = (
            (rep == 1.0)
            & (pres.to(tl.int32, bitcast=True) == 0)
            & (freq.to(tl.int32, bitcast=True) == 0)
        )
        if not neutral_pen:
            count = tl.load(Histogram + safe * hist_stride + global_tok, mask=in_vocab, other=0)
            if (Drafts is not None) and (DRAFTS > 0) and (PREFIX > 0):
                for idx in range(0, PREFIX):
                    if idx < col:
                        cand = tl.load(Drafts + row.to(tl.int64) * DRAFTS + idx)
                        count += ((global_tok == cand) & (cand >= 0) & (cand < VOCAB)).to(tl.int32)
            inv_rep = tl.math.div_rn(1.0, tl.where(rep != 0.0, rep, 1.0))
            adj = tl.where(score > 0.0, score * inv_rep, score * rep)
            score = tl.where(count > 0, adj, score)
            score = score - (count > 0).to(tl.float32) * pres - count.to(tl.float32) * freq

    if temp > 0.0:
        score = tl.math.div_rn(score, temp)

    if HAS_ASYNC_GRAMMAR:
        row_base = (
            tl.load(RowOffsets + row).to(tl.int64)
            if HAS_ROW_OFFSETS
            else row.to(tl.int64) * WIDTH
        )
        packed_row = row_base + col
        in_packed = (packed_row >= 0) & (packed_row < MAX_PACKED_ROWS)
        mask_idx = tl.load(RowMaskIndex + packed_row, mask=in_packed, other=-1)
        if mask_idx >= 0:
            in_mask = in_vocab & (mask_idx < MAX_MASK_ROWS)
            word = tl.load(
                CompactMasks + mask_idx.to(tl.int64) * ASYNC_MASK_WORDS + global_tok // 32,
                mask=in_mask,
                other=0,
            ).to(tl.uint32)
            allowed = ((word >> (global_tok % 32).to(tl.uint32)) & 1) != 0
            score = tl.where(allowed, score, -float("inf"))
        elif GrammarMask is not None:
            if tl.load(GrammarEnabled + safe) != 0:
                word = tl.load(
                    GrammarMask + safe * grammar_stride + global_tok // 32,
                    mask=in_vocab,
                    other=0,
                ).to(tl.uint32)
                allowed = ((word >> (global_tok % 32).to(tl.uint32)) & 1) != 0
                score = tl.where(allowed, score, -float("inf"))
    elif GrammarMask is not None:
        if tl.load(GrammarEnabled + safe) != 0:
            word = tl.load(
                GrammarMask + safe * grammar_stride + global_tok // 32,
                mask=in_vocab,
                other=0,
            ).to(tl.uint32)
            allowed = ((word >> (global_tok % 32).to(tl.uint32)) & 1) != 0
            score = tl.where(allowed, score, -float("inf"))

    score = tl.where(in_vocab, score, -float("inf"))
    if MARKOV:
        tl.store(score_ptr, score, mask=in_local, eviction_policy="evict_first")
    else:
        tl.store(score_ptr, score, mask=in_local)

    has_nan = prev_bad | (tl.max((in_vocab & (score != score)).to(tl.int32), axis=0) != 0)
    clean_score = tl.where(in_vocab & (score == score), score, -float("inf"))
    tile_max, arg_idx = tl.max(clean_score, axis=0, return_indices=True, return_indices_tie_break_left=True)
    finite_max = (tile_max > -float("inf")) & (tile_max < float("inf"))
    safe_origin = tl.where(finite_max, tile_max, 0.0)
    weights = tl.where(
        in_vocab & (clean_score > -float("inf")),
        tl.exp(clean_score - safe_origin),
        0.0,
    )
    weights = tl.where(tile_max < float("inf"), weights, 0.0)
    tile_sum = tl.sum(weights, axis=0)
    tile_sum2 = tl.sum(weights * weights, axis=0) if HAS_CONFIDENCE else tl.full((), 0.0, tl.float32)

    if SAMPLE and (Seeds is not None) and (Offsets is not None):
        if temp > 0.0:
            seed = tl.load(Seeds + row).to(tl.int64)
            draw = tl.load(Offsets + row).to(tl.uint64) + (4 * STEP)
            lo = draw.to(tl.uint32)
            hi = (draw >> 32).to(tl.uint32)
            gumbel = _philox_gumbel_f32(
                seed,
                global_tok.to(tl.uint32),
                lo,
                hi,
                tl.full((), _GUMBEL_COUNTER_DOMAIN, tl.uint32),
            )
            key = tl.where(in_vocab & (clean_score > -float("inf")), clean_score + gumbel, -float("inf"))
            best_key, best_idx = tl.max(key, axis=0, return_indices=True, return_indices_tie_break_left=True)
            best_tok = tl.where(best_key > -float("inf"), (vocab_offset + tile * BLOCK + best_idx).to(tl.float32), 0.0)
        else:
            best_key = tile_max
            best_tok = tl.where(tile_max > -float("inf"), (vocab_offset + tile * BLOCK + arg_idx).to(tl.float32), 0.0)
    else:
        best_key = tile_max
        best_tok = tl.where(tile_max > -float("inf"), (vocab_offset + tile * BLOCK + arg_idx).to(tl.float32), 0.0)

    bad_f = tl.where(has_nan, 1.0, 0.0)
    if FUSE_SUMMARY and BLOCKS == 1:
        if DIRECT_TP1_FINALIZE:
            _write_tp1_direct_scalar(
                Offset, NormStats, Valid, Tokens, Confidence,
                Params, TopK, Slots, Generations, LiveRows, Generation, Status, TokenLimits,
                row, col, tile_max, tile_sum, tile_sum2, best_tok, bad_f,
                LOCAL=LOCAL, VOCAB=VOCAB, WIDTH=WIDTH, CAPACITY=CAPACITY, BATCH=BATCH,
                RUNNING_STATE=RUNNING, SAMPLE=SAMPLE, HAS_LIMITS=HAS_LIMITS,
                HAS_CONFIDENCE=HAS_CONFIDENCE, PARAMETERS=PARAMETERS, REJECT_FILTERS=REJECT_FILTERS,
            )
        else:
            sbase = out_idx.to(tl.int64) * 32
            tl.store(Summary + sbase + 0, tile_max)
            tl.store(Summary + sbase + 1, tile_sum)
            tl.store(Summary + sbase + 2, best_key)
            tl.store(Summary + sbase + 3, best_tok)
            tl.store(Summary + sbase + 4, bad_f)
            if HAS_CONFIDENCE:
                tl.store(Summary + sbase + 5, tile_sum2)
            if HAS_RAW_LSE:
                tl.store(Summary + sbase + 6, raw_max_out)
                tl.store(Summary + sbase + 7, raw_sum_out)
        return

    tl.store(Partials + pbase + 0 * BLOCKS, tile_max)
    tl.store(Partials + pbase + 1 * BLOCKS, tile_sum)
    tl.store(Partials + pbase + 2 * BLOCKS, best_key)
    tl.store(Partials + pbase + 3 * BLOCKS, best_tok)
    tl.store(Partials + pbase + 4 * BLOCKS, bad_f)
    if HAS_CONFIDENCE:
        tl.store(Partials + pbase + 5 * BLOCKS, tile_sum2)

    if FUSE_SUMMARY:
        if EMIT_GPU_FENCE:
            tl.debug_barrier()
            arrived = tl.atomic_add(ArrivalCounts + out_idx, 1, sem="acq_rel", scope="gpu") + 1
        else:
            arrived = tl.atomic_add(ArrivalCounts + out_idx, 1) + 1
        if arrived == BLOCKS:
            if DIRECT_TP1_FINALIZE:
                CHUNK: tl.constexpr = 512 if SUMMARY_PAD > 512 else SUMMARY_PAD
                c_off = tl.arange(0, CHUNK)
                rbase_p = out_idx.to(tl.int64) * partial_words * BLOCKS
                if BLOCKS <= CHUNK:
                    in_t = c_off < BLOCKS
                    tm = tl.load(Partials + rbase_p + c_off, mask=in_t, other=-float("inf"), cache_modifier=".cg")
                    ts = tl.load(Partials + rbase_p + BLOCKS + c_off, mask=in_t, other=0.0, cache_modifier=".cg")
                    tk = tl.load(Partials + rbase_p + 2 * BLOCKS + c_off, mask=in_t, other=-float("inf"), cache_modifier=".cg")
                    tt = tl.load(Partials + rbase_p + 3 * BLOCKS + c_off, mask=in_t, other=0.0, cache_modifier=".cg")
                    tb = tl.load(Partials + rbase_p + 4 * BLOCKS + c_off, mask=in_t, other=0.0, cache_modifier=".cg")
                    rm = tl.max(tm, axis=0)
                    rm_s = tl.where((rm > -float("inf")) & (rm < float("inf")), rm, 0.0)
                    sc = tl.where(rm < float("inf"), tl.where(in_t & (tm > -float("inf")), tl.exp(tm - rm_s), 0.0), 0.0)
                    rs = tl.sum(ts * sc, axis=0)
                    rs2 = tl.full((), 0.0, tl.float32)
                    if HAS_CONFIDENCE:
                        ts2 = tl.load(Partials + rbase_p + 5 * BLOCKS + c_off, mask=in_t, other=0.0, cache_modifier=".cg")
                        rs2 = tl.sum(ts2 * sc * sc, axis=0)
                    rk, ki = tl.max(tk, axis=0, return_indices=True, return_indices_tie_break_left=True)
                    rt = tl.where((rk == rk) & (rk > -float("inf")), tl.sum(tl.where(c_off == ki, tt, 0.0), axis=0), 0.0)
                    rb = tl.where(tl.sum(tl.where(in_t & (tb != 0.0), 1.0, 0.0), axis=0) != 0.0, 1.0, 0.0)
                else:
                    rm = tl.full((), -float("inf"), tl.float32)
                    rs = tl.full((), 0.0, tl.float32)
                    rs2 = tl.full((), 0.0, tl.float32)
                    rk = tl.full((), -float("inf"), tl.float32)
                    rt = tl.full((), 0.0, tl.float32)
                    rb = tl.full((), 0.0, tl.float32)
                    for t0 in range(0, BLOCKS, CHUNK):
                        t = t0 + c_off
                        in_t = t < BLOCKS
                        tm = tl.load(Partials + rbase_p + t, mask=in_t, other=-float("inf"), cache_modifier=".cg")
                        ts = tl.load(Partials + rbase_p + BLOCKS + t, mask=in_t, other=0.0, cache_modifier=".cg")
                        tk = tl.load(Partials + rbase_p + 2 * BLOCKS + t, mask=in_t, other=-float("inf"), cache_modifier=".cg")
                        tt = tl.load(Partials + rbase_p + 3 * BLOCKS + t, mask=in_t, other=0.0, cache_modifier=".cg")
                        tb = tl.load(Partials + rbase_p + 4 * BLOCKS + t, mask=in_t, other=0.0, cache_modifier=".cg")
                        cm = tl.max(tm, axis=0)
                        cm_s = tl.where((cm > -float("inf")) & (cm < float("inf")), cm, 0.0)
                        sc = tl.where(cm < float("inf"), tl.where(in_t & (tm > -float("inf")), tl.exp(tm - cm_s), 0.0), 0.0)
                        cs = tl.sum(ts * sc, axis=0)
                        mn = tl.maximum(rm, cm)
                        mn_s = tl.where((mn > -float("inf")) & (mn < float("inf")), mn, 0.0)
                        ap = tl.where((rm > -float("inf")) & (mn < float("inf")), tl.exp(rm - mn_s), 0.0)
                        ac = tl.where((cm > -float("inf")) & (mn < float("inf")), tl.exp(cm - mn_s), 0.0)
                        rs = rs * ap + cs * ac
                        if HAS_CONFIDENCE:
                            ts2 = tl.load(Partials + rbase_p + 5 * BLOCKS + t, mask=in_t, other=0.0, cache_modifier=".cg")
                            rs2 = rs2 * (ap * ap) + tl.sum(ts2 * sc * sc, axis=0) * (ac * ac)
                        rm = mn
                        ck, ki = tl.max(tk, axis=0, return_indices=True, return_indices_tie_break_left=True)
                        ct = tl.sum(tl.where(c_off == ki, tt, 0.0), axis=0)
                        take = ck > rk
                        rt = tl.where(take, ct, rt)
                        rk = tl.where(take, ck, rk)
                        rb = tl.where(tl.sum(tl.where(in_t & (tb != 0.0), 1.0, 0.0), axis=0) != 0.0, 1.0, rb)
                    rt = tl.where((rk == rk) & (rk > -float("inf")), rt, 0.0)
                _write_tp1_direct_scalar(
                    Offset, NormStats, Valid, Tokens, Confidence,
                    Params, TopK, Slots, Generations, LiveRows, Generation, Status, TokenLimits,
                    row, col, rm, rs, rs2, rt, rb,
                    LOCAL=LOCAL, VOCAB=VOCAB, WIDTH=WIDTH, CAPACITY=CAPACITY, BATCH=BATCH,
                    RUNNING_STATE=RUNNING, SAMPLE=SAMPLE, HAS_LIMITS=HAS_LIMITS,
                    HAS_CONFIDENCE=HAS_CONFIDENCE, PARAMETERS=PARAMETERS, REJECT_FILTERS=REJECT_FILTERS,
                )
            else:
                _reduce_softmax_partials_to_summary(
                    Partials, Summary, out_idx,
                    BLOCKS=BLOCKS, PAD=SUMMARY_PAD, HAS_CONFIDENCE=HAS_CONFIDENCE, COHERENT=EMIT_GPU_FENCE,
                )
                if HAS_RAW_LSE:
                    _reduce_raw_lse_partials_to_summary(
                        RawPartials, Summary, out_idx, want_raw,
                        BLOCKS=BLOCKS, PAD=SUMMARY_PAD, COHERENT=EMIT_GPU_FENCE,
                    )
            if EMIT_GPU_FENCE:
                tl.debug_barrier()
                tl.atomic_xchg(ArrivalCounts + out_idx, 0, sem="release", scope="gpu")
            else:
                tl.store(ArrivalCounts + out_idx, 0)


# ---------------------------------------------------------------------------
# SM120 Tensor-Core Batched/Tiled Markov Scorer (Runtime step, 5-Plane Partials,
# 2-Stage Parallel Atomic Tree, Direct TP1 1-Launch Fast Path, Zero Spills)
# ---------------------------------------------------------------------------


@triton.jit
def _write_tc_summary_or_tp1(
    Offset,
    Summary,
    NormStats,
    Valid,
    Tokens,
    Confidence,
    Params,
    Slots,
    Generations,
    LiveRows,
    Generation,
    Status,
    TokenLimits,
    r_rows,
    r_in,
    m_cur,
    s_cur,
    s2_cur,
    k_cur,
    t_cur,
    b_cur,
    step,
    LOCAL: tl.constexpr,
    VOCAB: tl.constexpr,
    WIDTH: tl.constexpr,
    CAPACITY: tl.constexpr,
    BATCH: tl.constexpr,
    BATCH_PAD: tl.constexpr,
    RUNNING_STATE: tl.constexpr,
    PARAMETERS: tl.constexpr,
    HAS_LIMITS: tl.constexpr,
    HAS_CONFIDENCE: tl.constexpr,
    DIRECT_TP1_FINALIZE: tl.constexpr,
):
    """Write reduced 5/6-plane summaries or finalize TP1 deferred outputs directly."""
    if DIRECT_TP1_FINALIZE:
        vocab_offset = tl.load(Offset).to(tl.int32)
        local_end = tl.minimum(VOCAB, vocab_offset + LOCAL)
        r_live, r_safe = _batch_liveness_vec(
            Slots, Generations, LiveRows, Generation, Status, r_rows, r_in, CAPACITY, BATCH, BATCH_PAD, RUNNING_STATE
        )
        r_active = r_live
        if HAS_LIMITS:
            r_active = r_active & (step < tl.load(TokenLimits + r_rows, mask=r_in, other=0) - 1)
        r_temp = tl.load(Params + r_safe * PARAMETERS + 0, mask=r_in, other=1.0)
        top_p = tl.load(Params + r_safe * PARAMETERS + 1, mask=r_in, other=1.0)
        min_p = tl.load(Params + r_safe * PARAMETERS + 2, mask=r_in, other=0.0)
        policy_ok = (
            (top_p >= 0.0) & (top_p <= 1.0) & (min_p >= 0.0) & (min_p <= 1.0)
            & (r_temp == r_temp) & (tl.abs(r_temp) < float("inf"))
        )
        finite_m = (m_cur == m_cur) & (tl.abs(m_cur) < float("inf"))
        is_valid = (
            r_active & policy_ok & (b_cur == 0.0) & finite_m
            & (s_cur > 0.0) & (s_cur == s_cur) & (s_cur < float("inf"))
        )
        is_greedy = r_temp <= 0.0
        out_pos = r_rows.to(tl.int64) * WIDTH + step
        tok_i32 = t_cur.to(tl.int32)
        in_shard = (tok_i32 >= vocab_offset) & (tok_i32 < local_end)
        dummy_mass = tl.where(vocab_offset == 0, 1.0, 0.0)
        tl.store(Valid + out_pos, is_valid, mask=r_in)
        tl.store(Tokens + out_pos, tl.where(is_valid, tok_i32.to(tl.int64), 0), mask=r_in)
        if HAS_CONFIDENCE:
            tl.store(
                Confidence + out_pos,
                tl.where(is_valid & (s_cur > 0.0), tl.math.div_rn(s2_cur, s_cur * s_cur), 0.0),
                mask=r_in,
            )
        ns_base = out_pos * 4
        tl.store(NormStats + ns_base + 0, tl.where(is_valid, m_cur, 0.0), mask=r_in)
        tl.store(NormStats + ns_base + 1, tl.where(is_valid, s_cur, 1.0), mask=r_in)
        tl.store(
            NormStats + ns_base + 2,
            tl.where(is_valid, tl.where(is_greedy, tl.where(in_shard, 1.0, 0.0), 1.0), dummy_mass),
            mask=r_in,
        )
        tl.store(
            NormStats + ns_base + 3,
            tl.where(is_valid, tl.where(is_greedy, t_cur, -1.0), 0.0),
            mask=r_in,
        )
    else:
        s_base = r_rows.to(tl.int64) * 32
        tl.store(Summary + s_base + 0, m_cur, mask=r_in)
        tl.store(Summary + s_base + 1, s_cur, mask=r_in)
        tl.store(Summary + s_base + 2, k_cur, mask=r_in)
        tl.store(Summary + s_base + 3, t_cur, mask=r_in)
        tl.store(Summary + s_base + 4, b_cur, mask=r_in)
        if HAS_CONFIDENCE:
            tl.store(Summary + s_base + 5, s2_cur, mask=r_in)


@triton.jit(do_not_specialize=("step",))
def _vocab_score_tiles_markov_tc(
    Offset,
    Logits,
    Scores,
    Partials,
    GroupPartials,
    Summary,
    Counter,
    GroupCounter,
    Embedding,
    Head,
    Scale,
    Pending,
    Drafts,
    Histogram,
    Slots,
    Generations,
    LiveRows,
    Generation,
    Status,
    Params,
    GrammarMask,
    GrammarEnabled,
    Seeds,
    Offsets,
    TokenLimits,
    StepGate,
    NormStats,
    Valid,
    Tokens,
    Confidence,
    logit_row_stride,
    logit_step_stride,
    draft_stride,
    hist_stride,
    grammar_stride,
    step,
    LOCAL: tl.constexpr,
    VOCAB: tl.constexpr,
    WIDTH: tl.constexpr,
    CAPACITY: tl.constexpr,
    BATCH: tl.constexpr,
    BATCH_PAD: tl.constexpr,
    RUNNING_STATE: tl.constexpr,
    PARAMETERS: tl.constexpr,
    BLOCKS: tl.constexpr,
    BM: tl.constexpr,
    RED_BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    RANK: tl.constexpr,
    PARTIAL_WORDS: tl.constexpr,
    RED_CHUNK: tl.constexpr,
    GRP_SIZE: tl.constexpr,
    NUM_GRPS: tl.constexpr,
    FINAL_CHUNK: tl.constexpr,
    FP8: tl.constexpr,
    EMBED_BF16: tl.constexpr,
    STAGED: tl.constexpr,
    HAS_LIMITS: tl.constexpr,
    HAS_GATE: tl.constexpr,
    HAS_CONFIDENCE: tl.constexpr,
    FUSE_SUMMARY: tl.constexpr,
    FUSE_TREE: tl.constexpr,
    DIRECT_TP1_FINALIZE: tl.constexpr,
    EMIT_GPU_FENCE: tl.constexpr = True,
):
    """SM120 Tensor-Core batched/tiled Markov scorer with runtime step, L2-pinned Head, and 5-plane partials."""
    if HAS_GATE:
        if tl.load(StepGate) == 0:
            return

    v_tile = tl.program_id(0)
    b_block = tl.program_id(1)
    rows = b_block * BM + tl.arange(0, BM)
    in_b = rows < BATCH

    live, safe = _batch_liveness_fast(
        Slots, Generations, LiveRows, Generation, Status, rows, in_b, CAPACITY, BATCH, RUNNING_STATE
    )
    active = live
    if HAS_LIMITS:
        lim = tl.load(TokenLimits + rows, mask=in_b, other=0)
        active = active & (step < lim - 1)

    if STAGED:
        if Pending is not None:
            prev_raw = tl.load(Pending + rows, mask=in_b & (step == 0), other=0)
            prev_ok = in_b & ((step != 0) | ((prev_raw >= 0) & (prev_raw < VOCAB)))
        else:
            prev_ok = in_b
        prev_safe = tl.where(in_b, rows.to(tl.int64), 0)
        row_ready = active & prev_ok
    else:
        prefix_ok = in_b
        for idx in range(0, step):
            cand = tl.load(Drafts + rows.to(tl.int64) * draft_stride + idx, mask=in_b, other=0)
            prefix_ok = prefix_ok & (cand >= 0) & (cand < VOCAB)
        if step == 0:
            prev_raw = tl.load(Pending + rows, mask=in_b, other=0)
        else:
            prev_raw = tl.load(Drafts + rows.to(tl.int64) * draft_stride + (step - 1), mask=in_b, other=0)
        prev_ok = (prev_raw >= 0) & (prev_raw < VOCAB)
        row_ready = active & prefix_ok & prev_ok
        prev_safe = tl.minimum(tl.maximum(prev_raw, 0), VOCAB - 1)

    vocab_offset = tl.load(Offset)
    local_col = v_tile * BN + tl.arange(0, BN)
    global_tok = vocab_offset + local_col
    in_local = local_col < LOCAL
    in_vocab = in_local & (global_tok < VOCAB)

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in tl.static_range(0, RANK, BK):
        k_col = k0 + tl.arange(0, BK)
        if RANK % BK == 0:
            w_bf16 = tl.load(
                Head + local_col[:, None].to(tl.int64) * RANK + k_col[None, :],
                mask=in_vocab[:, None],
                other=0.0,
                eviction_policy="evict_last",
            ).to(tl.bfloat16)
            e_bf16 = tl.load(
                Embedding + prev_safe[:, None] * RANK + k_col[None, :],
                mask=row_ready[:, None],
                other=0.0,
            )
            if not EMBED_BF16:
                e_bf16 = e_bf16.to(tl.bfloat16)
        else:
            in_k = k_col < RANK
            w_bf16 = tl.load(
                Head + local_col[:, None].to(tl.int64) * RANK + k_col[None, :],
                mask=in_vocab[:, None] & in_k[None, :],
                other=0.0,
                eviction_policy="evict_last",
            ).to(tl.bfloat16)
            e_bf16 = tl.load(
                Embedding + prev_safe[:, None] * RANK + k_col[None, :],
                mask=row_ready[:, None] & in_k[None, :],
                other=0.0,
            )
            if not EMBED_BF16:
                e_bf16 = e_bf16.to(tl.bfloat16)
        acc = tl.dot(e_bf16, tl.trans(w_bf16), acc=acc, out_dtype=tl.float32)

    if FP8:
        h_scale = tl.load(Scale + local_col, mask=in_vocab, other=0.0).to(tl.float32)
        acc = acc * h_scale[None, :]

    step_i64 = tl.full((), step, tl.int64)
    base = tl.load(
        Logits + rows[:, None].to(tl.int64) * logit_row_stride + step_i64 * logit_step_stride + local_col[None, :],
        mask=row_ready[:, None] & in_vocab[None, :],
        other=-float("inf"),
        eviction_policy="evict_first",
    ).to(tl.float32)
    x = tl.where(row_ready[:, None] & in_vocab[None, :], base + acc, -float("inf"))

    temp = tl.load(Params + safe * PARAMETERS + 0, mask=in_b, other=1.0)
    rep = tl.load(Params + safe * PARAMETERS + 3, mask=in_b, other=1.0)
    pres = tl.load(Params + safe * PARAMETERS + 4, mask=in_b, other=0.0)
    freq = tl.load(Params + safe * PARAMETERS + 5, mask=in_b, other=0.0)
    need_pen = row_ready & (
        (rep != 1.0)
        | (pres.to(tl.int32, bitcast=True) != 0)
        | (freq.to(tl.int32, bitcast=True) != 0)
    )
    if tl.max(need_pen.to(tl.int32), axis=0) != 0:
        count = tl.load(
            Histogram + safe[:, None] * hist_stride + global_tok[None, :].to(tl.int64),
            mask=need_pen[:, None] & in_vocab[None, :],
            other=0,
        )
        for idx in range(0, step):
            cand = tl.load(Drafts + rows.to(tl.int64) * draft_stride + idx, mask=need_pen, other=-1)
            count += (need_pen[:, None] & in_vocab[None, :] & (global_tok[None, :] == cand[:, None])).to(tl.int32)
        has_cnt = need_pen[:, None] & (count > 0)
        inv_rep = tl.math.div_rn(1.0, tl.where(rep != 0.0, rep, 1.0))
        x = tl.where(
            has_cnt,
            tl.where(x > 0.0, x * inv_rep[:, None], x * rep[:, None])
            - pres[:, None]
            - count.to(tl.float32) * freq[:, None],
            x,
        )

    is_stoch = temp > 0.0
    inv_temp = tl.where(is_stoch, tl.math.div_rn(1.0, tl.where(is_stoch, temp, 1.0)), 1.0)
    x = tl.where(is_stoch[:, None], x * inv_temp[:, None], x)

    need_gram = row_ready & (tl.load(GrammarEnabled + safe, mask=in_b, other=0) != 0)
    if tl.max(need_gram.to(tl.int32), axis=0) != 0:
        gword = tl.load(
            GrammarMask + safe[:, None] * grammar_stride + (global_tok[None, :] // 32),
            mask=need_gram[:, None] & in_vocab[None, :],
            other=-1,
        ).to(tl.uint32)
        x = tl.where(
            (~need_gram[:, None]) | (((gword >> (global_tok[None, :] % 32).to(tl.uint32)) & 1) != 0),
            x,
            -float("inf"),
        )

    s = tl.where(row_ready[:, None] & in_vocab[None, :], x, -float("inf"))
    tl.store(
        Scores + (rows[:, None].to(tl.int64) * WIDTH + step) * LOCAL + local_col[None, :],
        s,
        mask=row_ready[:, None] & in_local[None, :],
        eviction_policy="evict_first",
    )

    has_nan = tl.max((row_ready[:, None] & in_vocab[None, :] & (s != s)).to(tl.int32), axis=1) != 0
    s_clean = tl.where(s != s, -float("inf"), s)
    m_tile, arg_idx = tl.max(s_clean, axis=1, return_indices=True, return_indices_tie_break_left=True)
    arg_tile = tl.where(row_ready, vocab_offset + v_tile * BN + arg_idx, 0)
    m_safe = tl.where((m_tile == -float("inf")) | (m_tile == float("inf")), 0.0, m_tile)
    w = tl.where(
        row_ready[:, None] & in_vocab[None, :] & (s_clean > -float("inf")) & (m_tile[:, None] < float("inf")),
        tl.exp(s_clean - m_safe[:, None]),
        0.0,
    )
    sum_tile = tl.sum(w, axis=1)
    sum2_tile = tl.sum(w * w, axis=1) if HAS_CONFIDENCE else tl.zeros((BM,), dtype=tl.float32)
    bad_tile = tl.where(row_ready & (~has_nan), 0.0, 1.0)

    seeds = tl.load(Seeds + rows, mask=in_b, other=0).to(tl.int64)
    draws = tl.load(Offsets + rows, mask=in_b, other=0).to(tl.uint64) + tl.full((), step, tl.uint64) * 4
    g = _philox_gumbel_f32(
        seeds[:, None],
        global_tok[None, :].to(tl.uint32),
        draws[:, None].to(tl.uint32),
        (draws[:, None] >> 32).to(tl.uint32),
        tl.full((), _GUMBEL_COUNTER_DOMAIN, tl.uint32),
    )
    g_score = tl.where(row_ready[:, None] & in_vocab[None, :] & (s_clean > -float("inf")), s_clean + g, -float("inf"))
    g_m, g_i = tl.max(g_score, axis=1, return_indices=True, return_indices_tie_break_left=True)
    g_t = tl.where(row_ready, vocab_offset + v_tile * BN + g_i, 0)
    key_tile = tl.where(is_stoch, g_m, m_tile)
    tok_tile = tl.where(row_ready & (key_tile > -float("inf")), tl.where(is_stoch, g_t, arg_tile).to(tl.float32), 0.0)

    if FUSE_SUMMARY and BLOCKS == 1:
        _write_tc_summary_or_tp1(
            Offset, Summary, NormStats, Valid, Tokens, Confidence,
            Params, Slots, Generations, LiveRows, Generation, Status, TokenLimits,
            rows, in_b, m_tile, sum_tile, sum2_tile, key_tile, tok_tile, bad_tile, step,
            LOCAL=LOCAL, VOCAB=VOCAB, WIDTH=WIDTH, CAPACITY=CAPACITY, BATCH=BATCH,
            BATCH_PAD=BATCH_PAD, RUNNING_STATE=RUNNING_STATE, PARAMETERS=PARAMETERS,
            HAS_LIMITS=HAS_LIMITS, HAS_CONFIDENCE=HAS_CONFIDENCE, DIRECT_TP1_FINALIZE=DIRECT_TP1_FINALIZE,
        )
        return

    base_p = rows.to(tl.int64) * PARTIAL_WORDS * BLOCKS + v_tile
    tl.store(Partials + base_p + 0 * BLOCKS, m_tile, mask=in_b)
    tl.store(Partials + base_p + 1 * BLOCKS, sum_tile, mask=in_b)
    tl.store(Partials + base_p + 2 * BLOCKS, key_tile, mask=in_b)
    tl.store(Partials + base_p + 3 * BLOCKS, tok_tile, mask=in_b)
    tl.store(Partials + base_p + 4 * BLOCKS, bad_tile, mask=in_b)
    if HAS_CONFIDENCE:
        tl.store(Partials + base_p + 5 * BLOCKS, sum2_tile, mask=in_b)

    if FUSE_SUMMARY:
        if EMIT_GPU_FENCE:
            tl.debug_barrier()
        if FUSE_TREE:
            grp = v_tile // GRP_SIZE
            grp_start = grp * GRP_SIZE
            grp_cnt = tl.minimum(GRP_SIZE, BLOCKS - grp_start)
            g_ctr_idx = b_block * NUM_GRPS + grp
            if EMIT_GPU_FENCE:
                prev_g = tl.atomic_add(GroupCounter + g_ctr_idx, 1, sem="acq_rel", scope="gpu")
            else:
                prev_g = tl.atomic_add(GroupCounter + g_ctr_idx, 1)
            if prev_g == grp_cnt - 1:
                r_rows = b_block * BM + tl.arange(0, RED_BM)
                r_in = r_rows < BATCH
                row_p_base = r_rows.to(tl.int64) * PARTIAL_WORDS * BLOCKS
                c_off = tl.arange(0, GRP_SIZE)
                t = grp_start + c_off
                tm = r_in[:, None] & (t[None, :] < BLOCKS)
                g_stride = NUM_GRPS * BATCH
                g_base = grp.to(tl.int64) * BATCH + r_rows

                if RED_BM < 16:
                    m_c = tl.load(Partials + row_p_base[:, None] + t[None, :], mask=tm, other=-float("inf"), cache_modifier=".cg")
                    s_c = tl.load(Partials + row_p_base[:, None] + BLOCKS + t[None, :], mask=tm, other=0.0, cache_modifier=".cg")
                    k_c = tl.load(Partials + row_p_base[:, None] + 2 * BLOCKS + t[None, :], mask=tm, other=-float("inf"), cache_modifier=".cg")
                    t_c = tl.load(Partials + row_p_base[:, None] + 3 * BLOCKS + t[None, :], mask=tm, other=0.0, cache_modifier=".cg")
                    b_c = tl.load(Partials + row_p_base[:, None] + 4 * BLOCKS + t[None, :], mask=tm, other=0.0, cache_modifier=".cg")
                    m_g = tl.max(m_c, axis=1)
                    m_g_s = tl.where((m_g > -float("inf")) & (m_g < float("inf")), m_g, 0.0)
                    sc = tl.where(tm & (m_c > -float("inf")) & (m_g[:, None] < float("inf")), tl.exp(m_c - m_g_s[:, None]), 0.0)
                    s_g = tl.sum(s_c * sc, axis=1)
                    if HAS_CONFIDENCE:
                        s2_c = tl.load(Partials + row_p_base[:, None] + 5 * BLOCKS + t[None, :], mask=tm, other=0.0, cache_modifier=".cg")
                        tl.store(GroupPartials + 5 * g_stride + g_base, tl.sum(s2_c * sc * sc, axis=1), mask=r_in)
                    k_g, ki_g = tl.max(k_c, axis=1, return_indices=True, return_indices_tie_break_left=True)
                    t_g = tl.where(k_g > -float("inf"), tl.sum(tl.where(c_off[None, :] == ki_g[:, None], t_c, 0.0), axis=1), 0.0)
                    b_g = tl.where(tl.sum(b_c, axis=1) > 0.0, 1.0, 0.0)
                    tl.store(GroupPartials + 0 * g_stride + g_base, m_g, mask=r_in)
                    tl.store(GroupPartials + 1 * g_stride + g_base, s_g, mask=r_in)
                    tl.store(GroupPartials + 2 * g_stride + g_base, k_g, mask=r_in)
                    tl.store(GroupPartials + 3 * g_stride + g_base, t_g, mask=r_in)
                    tl.store(GroupPartials + 4 * g_stride + g_base, b_g, mask=r_in)
                else:
                    m_c = tl.load(Partials + row_p_base[:, None] + t[None, :], mask=tm, other=-float("inf"), cache_modifier=".cg")
                    m_g = tl.max(m_c, axis=1)
                    tl.store(GroupPartials + 0 * g_stride + g_base, m_g, mask=r_in)
                    m_g_s = tl.where((m_g > -float("inf")) & (m_g < float("inf")), m_g, 0.0)
                    sc = tl.where(tm & (m_c > -float("inf")) & (m_g[:, None] < float("inf")), tl.exp(m_c - m_g_s[:, None]), 0.0)
                    s_c = tl.load(Partials + row_p_base[:, None] + BLOCKS + t[None, :], mask=tm, other=0.0, cache_modifier=".cg")
                    tl.store(GroupPartials + 1 * g_stride + g_base, tl.sum(s_c * sc, axis=1), mask=r_in)
                    if HAS_CONFIDENCE:
                        s2_c = tl.load(Partials + row_p_base[:, None] + 5 * BLOCKS + t[None, :], mask=tm, other=0.0, cache_modifier=".cg")
                        tl.store(GroupPartials + 5 * g_stride + g_base, tl.sum(s2_c * sc * sc, axis=1), mask=r_in)
                    k_c = tl.load(Partials + row_p_base[:, None] + 2 * BLOCKS + t[None, :], mask=tm, other=-float("inf"), cache_modifier=".cg")
                    k_g, ki_g = tl.max(k_c, axis=1, return_indices=True, return_indices_tie_break_left=True)
                    tl.store(GroupPartials + 2 * g_stride + g_base, k_g, mask=r_in)
                    t_c = tl.load(Partials + row_p_base[:, None] + 3 * BLOCKS + t[None, :], mask=tm, other=0.0, cache_modifier=".cg")
                    t_g = tl.where(k_g > -float("inf"), tl.sum(tl.where(c_off[None, :] == ki_g[:, None], t_c, 0.0), axis=1), 0.0)
                    tl.store(GroupPartials + 3 * g_stride + g_base, t_g, mask=r_in)
                    b_c = tl.load(Partials + row_p_base[:, None] + 4 * BLOCKS + t[None, :], mask=tm, other=0.0, cache_modifier=".cg")
                    tl.store(GroupPartials + 4 * g_stride + g_base, tl.where(tl.sum(b_c, axis=1) > 0.0, 1.0, 0.0), mask=r_in)

                if EMIT_GPU_FENCE:
                    tl.debug_barrier()
                    tl.atomic_xchg(GroupCounter + g_ctr_idx, 0, sem="release", scope="gpu")
                    prev_f = tl.atomic_add(Counter + b_block, 1, sem="acq_rel", scope="gpu")
                else:
                    tl.store(GroupCounter + g_ctr_idx, 0)
                    prev_f = tl.atomic_add(Counter + b_block, 1)
                if prev_f == NUM_GRPS - 1:
                    g_off = tl.arange(0, FINAL_CHUNK)
                    if NUM_GRPS <= FINAL_CHUNK:
                        gm = (g_off[:, None] < NUM_GRPS) & r_in[None, :]
                        gi2d = g_off[:, None].to(tl.int64) * BATCH + r_rows[None, :]
                        if RED_BM < 16:
                            mf = tl.load(GroupPartials + 0 * g_stride + gi2d, mask=gm, other=-float("inf"), cache_modifier=".cg")
                            sf = tl.load(GroupPartials + 1 * g_stride + gi2d, mask=gm, other=0.0, cache_modifier=".cg")
                            kf = tl.load(GroupPartials + 2 * g_stride + gi2d, mask=gm, other=-float("inf"), cache_modifier=".cg")
                            tf = tl.load(GroupPartials + 3 * g_stride + gi2d, mask=gm, other=0.0, cache_modifier=".cg")
                            bf = tl.load(GroupPartials + 4 * g_stride + gi2d, mask=gm, other=0.0, cache_modifier=".cg")
                            m_cur = tl.max(mf, axis=0)
                            m_s = tl.where((m_cur > -float("inf")) & (m_cur < float("inf")), m_cur, 0.0)
                            scf = tl.where(gm & (mf > -float("inf")) & (m_cur[None, :] < float("inf")), tl.exp(mf - m_s[None, :]), 0.0)
                            s_cur = tl.sum(sf * scf, axis=0)
                            s2_cur = tl.zeros((RED_BM,), dtype=tl.float32)
                            if HAS_CONFIDENCE:
                                s2f = tl.load(GroupPartials + 5 * g_stride + gi2d, mask=gm, other=0.0, cache_modifier=".cg")
                                s2_cur = tl.sum(s2f * scf * scf, axis=0)
                            k_cur, ki_f = tl.max(kf, axis=0, return_indices=True, return_indices_tie_break_left=True)
                            t_cur = tl.where(k_cur > -float("inf"), tl.sum(tl.where(g_off[:, None] == ki_f[None, :], tf, 0.0), axis=0), 0.0)
                            b_cur = tl.where(tl.sum(bf, axis=0) > 0.0, 1.0, 0.0)
                        else:
                            mf = tl.load(GroupPartials + 0 * g_stride + gi2d, mask=gm, other=-float("inf"), cache_modifier=".cg")
                            m_cur = tl.max(mf, axis=0)
                            m_s = tl.where((m_cur > -float("inf")) & (m_cur < float("inf")), m_cur, 0.0)
                            scf = tl.where(gm & (mf > -float("inf")) & (m_cur[None, :] < float("inf")), tl.exp(mf - m_s[None, :]), 0.0)
                            sf = tl.load(GroupPartials + 1 * g_stride + gi2d, mask=gm, other=0.0, cache_modifier=".cg")
                            s_cur = tl.sum(sf * scf, axis=0)
                            s2_cur = tl.zeros((RED_BM,), dtype=tl.float32)
                            if HAS_CONFIDENCE:
                                s2f = tl.load(GroupPartials + 5 * g_stride + gi2d, mask=gm, other=0.0, cache_modifier=".cg")
                                s2_cur = tl.sum(s2f * scf * scf, axis=0)
                            kf = tl.load(GroupPartials + 2 * g_stride + gi2d, mask=gm, other=-float("inf"), cache_modifier=".cg")
                            k_cur, ki_f = tl.max(kf, axis=0, return_indices=True, return_indices_tie_break_left=True)
                            tf = tl.load(GroupPartials + 3 * g_stride + gi2d, mask=gm, other=0.0, cache_modifier=".cg")
                            t_cur = tl.where(k_cur > -float("inf"), tl.sum(tl.where(g_off[:, None] == ki_f[None, :], tf, 0.0), axis=0), 0.0)
                            bf = tl.load(GroupPartials + 4 * g_stride + gi2d, mask=gm, other=0.0, cache_modifier=".cg")
                            b_cur = tl.where(tl.sum(bf, axis=0) > 0.0, 1.0, 0.0)
                    else:
                        m_cur = tl.full((RED_BM,), -float("inf"), tl.float32)
                        s_cur = tl.zeros((RED_BM,), dtype=tl.float32)
                        s2_cur = tl.zeros((RED_BM,), dtype=tl.float32)
                        k_cur = tl.full((RED_BM,), -float("inf"), tl.float32)
                        t_cur = tl.zeros((RED_BM,), dtype=tl.float32)
                        b_cur = tl.zeros((RED_BM,), dtype=tl.float32)
                        for g0 in range(0, NUM_GRPS, FINAL_CHUNK):
                            gi = g0 + g_off
                            gm = (gi[:, None] < NUM_GRPS) & r_in[None, :]
                            gi2d = gi[:, None].to(tl.int64) * BATCH + r_rows[None, :]
                            mf = tl.load(GroupPartials + 0 * g_stride + gi2d, mask=gm, other=-float("inf"), cache_modifier=".cg")
                            m_cm = tl.max(mf, axis=0)
                            m_s = tl.where((m_cm > -float("inf")) & (m_cm < float("inf")), m_cm, 0.0)
                            scf = tl.where(gm & (mf > -float("inf")) & (m_cm[None, :] < float("inf")), tl.exp(mf - m_s[None, :]), 0.0)
                            sf = tl.load(GroupPartials + 1 * g_stride + gi2d, mask=gm, other=0.0, cache_modifier=".cg")
                            s_cm = tl.sum(sf * scf, axis=0)
                            m_new = tl.maximum(m_cur, m_cm)
                            m_ns = tl.where((m_new > -float("inf")) & (m_new < float("inf")), m_new, 0.0)
                            ap = tl.where((m_cur > -float("inf")) & (m_new < float("inf")), tl.exp(m_cur - m_ns), 0.0)
                            ac = tl.where((m_cm > -float("inf")) & (m_new < float("inf")), tl.exp(m_cm - m_ns), 0.0)
                            s_cur = s_cur * ap + s_cm * ac
                            if HAS_CONFIDENCE:
                                s2f = tl.load(GroupPartials + 5 * g_stride + gi2d, mask=gm, other=0.0, cache_modifier=".cg")
                                s2_cur = s2_cur * (ap * ap) + tl.sum(s2f * scf * scf, axis=0) * (ac * ac)
                            m_cur = m_new
                            kf = tl.load(GroupPartials + 2 * g_stride + gi2d, mask=gm, other=-float("inf"), cache_modifier=".cg")
                            k_cm, ki_f = tl.max(kf, axis=0, return_indices=True, return_indices_tie_break_left=True)
                            tf = tl.load(GroupPartials + 3 * g_stride + gi2d, mask=gm, other=0.0, cache_modifier=".cg")
                            t_cm = tl.sum(tl.where(g_off[:, None] == ki_f[None, :], tf, 0.0), axis=0)
                            take = k_cm > k_cur
                            t_cur = tl.where(take, t_cm, t_cur)
                            k_cur = tl.where(take, k_cm, k_cur)
                            bf = tl.load(GroupPartials + 4 * g_stride + gi2d, mask=gm, other=0.0, cache_modifier=".cg")
                            b_cur = tl.where(tl.sum(bf, axis=0) > 0.0, 1.0, b_cur)
                        t_cur = tl.where(k_cur > -float("inf"), t_cur, 0.0)

                    _write_tc_summary_or_tp1(
                        Offset, Summary, NormStats, Valid, Tokens, Confidence,
                        Params, Slots, Generations, LiveRows, Generation, Status, TokenLimits,
                        r_rows, r_in, m_cur, s_cur, s2_cur, k_cur, t_cur, b_cur, step,
                        LOCAL=LOCAL, VOCAB=VOCAB, WIDTH=WIDTH, CAPACITY=CAPACITY, BATCH=BATCH,
                        BATCH_PAD=BATCH_PAD, RUNNING_STATE=RUNNING_STATE, PARAMETERS=PARAMETERS,
                        HAS_LIMITS=HAS_LIMITS, HAS_CONFIDENCE=HAS_CONFIDENCE, DIRECT_TP1_FINALIZE=DIRECT_TP1_FINALIZE,
                    )
                    if EMIT_GPU_FENCE:
                        tl.debug_barrier()
                        tl.atomic_xchg(Counter + b_block, 0, sem="release", scope="gpu")
                    else:
                        tl.store(Counter + b_block, 0)
        else:
            if EMIT_GPU_FENCE:
                prev = tl.atomic_add(Counter + b_block, 1, sem="acq_rel", scope="gpu")
            else:
                prev = tl.atomic_add(Counter + b_block, 1)
            if prev == BLOCKS - 1:
                r_rows = b_block * BM + tl.arange(0, RED_BM)
                r_in = r_rows < BATCH
                m_cur = tl.full((RED_BM,), -float("inf"), tl.float32)
                s_cur = tl.zeros((RED_BM,), dtype=tl.float32)
                s2_cur = tl.zeros((RED_BM,), dtype=tl.float32)
                k_cur = tl.full((RED_BM,), -float("inf"), tl.float32)
                t_cur = tl.zeros((RED_BM,), dtype=tl.float32)
                b_cur = tl.zeros((RED_BM,), dtype=tl.float32)
                row_p_base = r_rows.to(tl.int64) * PARTIAL_WORDS * BLOCKS
                c_off = tl.arange(0, RED_CHUNK)
                for t0 in range(0, BLOCKS, RED_CHUNK):
                    t = t0 + c_off
                    tm = r_in[:, None] & (t[None, :] < BLOCKS)
                    m_c = tl.load(Partials + row_p_base[:, None] + t[None, :], mask=tm, other=-float("inf"), cache_modifier=".cg")
                    s_c = tl.load(Partials + row_p_base[:, None] + BLOCKS + t[None, :], mask=tm, other=0.0, cache_modifier=".cg")
                    k_c = tl.load(Partials + row_p_base[:, None] + 2 * BLOCKS + t[None, :], mask=tm, other=-float("inf"), cache_modifier=".cg")
                    t_c = tl.load(Partials + row_p_base[:, None] + 3 * BLOCKS + t[None, :], mask=tm, other=0.0, cache_modifier=".cg")
                    b_c = tl.load(Partials + row_p_base[:, None] + 4 * BLOCKS + t[None, :], mask=tm, other=0.0, cache_modifier=".cg")
                    m_cm = tl.max(m_c, axis=1)
                    m_s = tl.where((m_cm > -float("inf")) & (m_cm < float("inf")), m_cm, 0.0)
                    sc = tl.where(tm & (m_c > -float("inf")) & (m_cm[:, None] < float("inf")), tl.exp(m_c - m_s[:, None]), 0.0)
                    s_cm = tl.sum(s_c * sc, axis=1)
                    m_new = tl.maximum(m_cur, m_cm)
                    m_ns = tl.where((m_new > -float("inf")) & (m_new < float("inf")), m_new, 0.0)
                    ap = tl.where((m_cur > -float("inf")) & (m_new < float("inf")), tl.exp(m_cur - m_ns), 0.0)
                    ac = tl.where((m_cm > -float("inf")) & (m_new < float("inf")), tl.exp(m_cm - m_ns), 0.0)
                    s_cur = s_cur * ap + s_cm * ac
                    if HAS_CONFIDENCE:
                        s2_c = tl.load(Partials + row_p_base[:, None] + 5 * BLOCKS + t[None, :], mask=tm, other=0.0, cache_modifier=".cg")
                        s2_cur = s2_cur * (ap * ap) + tl.sum(s2_c * sc * sc, axis=1) * (ac * ac)
                    m_cur = m_new
                    k_cm, ki = tl.max(k_c, axis=1, return_indices=True, return_indices_tie_break_left=True)
                    t_cm = tl.sum(tl.where(c_off[None, :] == ki[:, None], t_c, 0.0), axis=1)
                    take = k_cm > k_cur
                    t_cur = tl.where(take, t_cm, t_cur)
                    k_cur = tl.where(take, k_cm, k_cur)
                    b_cur = tl.where(tl.sum(b_c, axis=1) > 0.0, 1.0, b_cur)
                t_cur = tl.where(k_cur > -float("inf"), t_cur, 0.0)
                _write_tc_summary_or_tp1(
                    Offset, Summary, NormStats, Valid, Tokens, Confidence,
                    Params, Slots, Generations, LiveRows, Generation, Status, TokenLimits,
                    r_rows, r_in, m_cur, s_cur, s2_cur, k_cur, t_cur, b_cur, step,
                    LOCAL=LOCAL, VOCAB=VOCAB, WIDTH=WIDTH, CAPACITY=CAPACITY, BATCH=BATCH,
                    BATCH_PAD=BATCH_PAD, RUNNING_STATE=RUNNING_STATE, PARAMETERS=PARAMETERS,
                    HAS_LIMITS=HAS_LIMITS, HAS_CONFIDENCE=HAS_CONFIDENCE, DIRECT_TP1_FINALIZE=DIRECT_TP1_FINALIZE,
                )
                if EMIT_GPU_FENCE:
                    tl.debug_barrier()
                    tl.atomic_xchg(Counter + b_block, 0, sem="release", scope="gpu")
                else:
                    tl.store(Counter + b_block, 0)


# ---------------------------------------------------------------------------
# Compatibility Batched Markov Kernels (for direct-kernel white-box tests)
# ---------------------------------------------------------------------------


@triton.jit
def _score_tiles_markov_batched_impl(
    Offset,
    Logits,
    Scores,
    Partials,
    Embedding,
    Head,
    Scale,
    Pending,
    Drafts,
    Histogram,
    Slots,
    Generations,
    LiveRows,
    Generation,
    Status,
    Params,
    TopK,
    GrammarMask,
    GrammarEnabled,
    Seeds,
    Offsets,
    TokenLimits,
    StepGate,
    Summary,
    ArrivalCounts,
    logit_row_stride,
    logit_step_stride,
    hist_stride,
    grammar_stride,
    LOCAL: tl.constexpr,
    VOCAB: tl.constexpr,
    WIDTH: tl.constexpr,
    DRAFTS: tl.constexpr,
    PREFIX: tl.constexpr,
    BLOCKS: tl.constexpr,
    CAPACITY: tl.constexpr,
    BATCH: tl.constexpr,
    RUNNING: tl.constexpr,
    MARKOV: tl.constexpr,
    RANK: tl.constexpr,
    FP8: tl.constexpr,
    SAMPLE: tl.constexpr,
    STEP: tl.constexpr,
    BLOCK: tl.constexpr,
    ROWS_PER_CTA: tl.constexpr,
    FUSE_SUMMARY: tl.constexpr,
    SUMMARY_PAD: tl.constexpr,
    HAS_CONFIDENCE: tl.constexpr,
    HAS_LIMITS: tl.constexpr,
    STAGED: tl.constexpr,
    PARAMETERS: tl.constexpr,
    HAS_GATE: tl.constexpr,
    MARKOV_CHUNK: tl.constexpr,
    EMIT_GPU_FENCE: tl.constexpr,
):
    """Compatibility batched Markov tile scorer (fixed constexpr globals, fences, and .cg loads)."""
    if HAS_GATE:
        if tl.load(StepGate) == 0:
            return

    tile = tl.program_id(0)
    row_group = tl.program_id(1)
    row_base = row_group * ROWS_PER_CTA

    vocab_offset = tl.load(Offset).to(tl.int32)
    local_col = tile * BLOCK + tl.arange(0, BLOCK)
    global_tok = vocab_offset + local_col
    in_local = local_col < LOCAL
    in_vocab = in_local & (global_tok < VOCAB)
    partial_words: tl.constexpr = 6 if HAS_CONFIDENCE else 5

    row_scale = tl.full((BLOCK,), 1.0, tl.float32)
    if MARKOV and FP8:
        row_scale = tl.load(Scale + local_col, mask=in_vocab, other=0.0).to(tl.float32)

    for r_off in tl.static_range(ROWS_PER_CTA):
        row = row_base + r_off
        if row < BATCH:
            pbase = row.to(tl.int64) * partial_words * BLOCKS + tile
            row_active = tl.full((), 1, tl.int1)
            if HAS_LIMITS:
                row_active = STEP < (tl.load(TokenLimits + row) - 1)
            if not row_active:
                tl.store(Partials + pbase + 0 * BLOCKS, -float("inf"))
                tl.store(Partials + pbase + 1 * BLOCKS, 0.0)
                tl.store(Partials + pbase + 2 * BLOCKS, -float("inf"))
                tl.store(Partials + pbase + 3 * BLOCKS, 0.0)
                tl.store(Partials + pbase + 4 * BLOCKS, 0.0)
                if HAS_CONFIDENCE:
                    tl.store(Partials + pbase + 5 * BLOCKS, 0.0)
            else:
                logit_ptr = Logits + row.to(tl.int64) * logit_row_stride + STEP * logit_step_stride + local_col
                score_ptr = Scores + (row.to(tl.int64) * WIDTH + STEP) * LOCAL + local_col
                raw_x = tl.load(logit_ptr, mask=in_vocab, other=-float("inf"), eviction_policy="evict_first").to(tl.float32)
                score = raw_x
                prev_bad = tl.full((), 0, tl.int1)
                if MARKOV:
                    if STAGED:
                        if (STEP == 0) and (Pending is not None):
                            prev_tok = tl.load(Pending + row).to(tl.int64)
                            prev_bad = (prev_tok < 0) | (prev_tok >= VOCAB)
                        emb_row = row.to(tl.int64)
                    else:
                        if STEP == 0:
                            prev_tok = tl.load(Pending + row).to(tl.int64)
                        else:
                            prev_tok = tl.load(Drafts + row.to(tl.int64) * DRAFTS + (STEP - 1)).to(tl.int64)
                        prev_bad = (prev_tok < 0) | (prev_tok >= VOCAB)
                        emb_row = tl.minimum(tl.maximum(prev_tok, 0), VOCAB - 1)
                    acc = tl.zeros((BLOCK,), dtype=tl.float32)
                    for k0 in tl.static_range(0, RANK, MARKOV_CHUNK):
                        k = k0 + tl.arange(0, MARKOV_CHUNK)
                        in_k = k < RANK
                        e_vec = tl.load(Embedding + emb_row * RANK + k, mask=in_k, other=0.0).to(tl.float32)
                        w_tile = tl.load(
                            Head + local_col[:, None].to(tl.int64) * RANK + k[None, :],
                            mask=in_vocab[:, None] & in_k[None, :],
                            other=0.0,
                            eviction_policy="evict_last",
                        ).to(tl.float32)
                        acc += tl.sum(w_tile * e_vec[None, :], axis=1)
                    if FP8:
                        acc = acc * row_scale
                    score = tl.where(in_vocab, raw_x + acc, -float("inf"))

                slot = tl.load(Slots + row).to(tl.int64)
                safe = tl.minimum(tl.maximum(slot, 0), CAPACITY - 1)
                temp = tl.load(Params + safe * PARAMETERS + 0)
                rep = tl.load(Params + safe * PARAMETERS + 3)
                pres = tl.load(Params + safe * PARAMETERS + 4)
                freq = tl.load(Params + safe * PARAMETERS + 5)

                if Histogram is not None:
                    neutral_pen = (
                        (rep == 1.0)
                        & (pres.to(tl.int32, bitcast=True) == 0)
                        & (freq.to(tl.int32, bitcast=True) == 0)
                    )
                    if not neutral_pen:
                        count = tl.load(Histogram + safe * hist_stride + global_tok, mask=in_vocab, other=0)
                        if (Drafts is not None) and (DRAFTS > 0) and (PREFIX > 0):
                            for idx in range(0, PREFIX):
                                if idx < STEP:
                                    cand = tl.load(Drafts + row.to(tl.int64) * DRAFTS + idx)
                                    count += ((global_tok == cand) & (cand >= 0) & (cand < VOCAB)).to(tl.int32)
                        inv_rep = tl.math.div_rn(1.0, tl.where(rep != 0.0, rep, 1.0))
                        adj = tl.where(score > 0.0, score * inv_rep, score * rep)
                        score = tl.where(count > 0, adj, score)
                        score = score - (count > 0).to(tl.float32) * pres - count.to(tl.float32) * freq

                if temp > 0.0:
                    score = tl.math.div_rn(score, temp)
                if GrammarMask is not None:
                    if tl.load(GrammarEnabled + safe) != 0:
                        word = tl.load(
                            GrammarMask + safe * grammar_stride + global_tok // 32,
                            mask=in_vocab,
                            other=0,
                        ).to(tl.uint32)
                        allowed = ((word >> (global_tok % 32).to(tl.uint32)) & 1) != 0
                        score = tl.where(allowed, score, -float("inf"))

                score = tl.where(in_vocab, score, -float("inf"))
                tl.store(score_ptr, score, mask=in_local, eviction_policy="evict_first")

                has_nan = prev_bad | (tl.max((in_vocab & (score != score)).to(tl.int32), axis=0) != 0)
                clean_score = tl.where(in_vocab & (score == score), score, -float("inf"))
                tile_max, arg_idx = tl.max(clean_score, axis=0, return_indices=True, return_indices_tie_break_left=True)
                safe_origin = tl.where((tile_max > -float("inf")) & (tile_max < float("inf")), tile_max, 0.0)
                weights = tl.where(
                    in_vocab & (clean_score > -float("inf")),
                    tl.exp(clean_score - safe_origin),
                    0.0,
                )
                weights = tl.where(tile_max < float("inf"), weights, 0.0)
                tile_sum = tl.sum(weights, axis=0)

                if SAMPLE and (Seeds is not None) and (Offsets is not None):
                    if temp > 0.0:
                        seed = tl.load(Seeds + row).to(tl.int64)
                        draw = tl.load(Offsets + row).to(tl.uint64) + (4 * STEP)
                        lo = draw.to(tl.uint32)
                        hi = (draw >> 32).to(tl.uint32)
                        gumbel = _philox_gumbel_f32(
                            seed,
                            global_tok.to(tl.uint32),
                            lo,
                            hi,
                            tl.full((), _GUMBEL_COUNTER_DOMAIN, tl.uint32),
                        )
                        key = tl.where(in_vocab & (clean_score > -float("inf")), clean_score + gumbel, -float("inf"))
                        best_key, best_idx = tl.max(key, axis=0, return_indices=True, return_indices_tie_break_left=True)
                        best_tok = tl.where(
                            best_key > -float("inf"), (vocab_offset + tile * BLOCK + best_idx).to(tl.float32), 0.0
                        )
                    else:
                        best_key = tile_max
                        best_tok = tl.where(
                            tile_max > -float("inf"), (vocab_offset + tile * BLOCK + arg_idx).to(tl.float32), 0.0
                        )
                else:
                    best_key = tile_max
                    best_tok = tl.where(
                        tile_max > -float("inf"), (vocab_offset + tile * BLOCK + arg_idx).to(tl.float32), 0.0
                    )

                tl.store(Partials + pbase + 0 * BLOCKS, tile_max)
                tl.store(Partials + pbase + 1 * BLOCKS, tile_sum)
                tl.store(Partials + pbase + 2 * BLOCKS, best_key)
                tl.store(Partials + pbase + 3 * BLOCKS, best_tok)
                tl.store(Partials + pbase + 4 * BLOCKS, tl.where(has_nan, 1.0, 0.0))
                if HAS_CONFIDENCE:
                    tl.store(Partials + pbase + 5 * BLOCKS, tl.sum(weights * weights, axis=0))

            if FUSE_SUMMARY:
                if EMIT_GPU_FENCE:
                    tl.debug_barrier()
                    arrived = tl.atomic_add(ArrivalCounts + row, 1, sem="acq_rel", scope="gpu") + 1
                else:
                    arrived = tl.atomic_add(ArrivalCounts + row, 1) + 1
                if arrived == BLOCKS:
                    _reduce_softmax_partials_to_summary(
                        Partials, Summary, row,
                        BLOCKS=BLOCKS, PAD=SUMMARY_PAD, HAS_CONFIDENCE=HAS_CONFIDENCE, COHERENT=EMIT_GPU_FENCE,
                    )
                    if EMIT_GPU_FENCE:
                        tl.debug_barrier()
                        tl.atomic_xchg(ArrivalCounts + row, 0, sem="release", scope="gpu")
                    else:
                        tl.store(ArrivalCounts + row, 0)


@triton.jit
def _score_tiles_markov_batched(
    Offset,
    Logits,
    Scores,
    Partials,
    Embedding,
    Head,
    Scale,
    Pending,
    Drafts,
    Histogram,
    Slots,
    Generations,
    LiveRows,
    Generation,
    Status,
    Params,
    TopK,
    GrammarMask,
    GrammarEnabled,
    Seeds,
    Offsets,
    TokenLimits,
    StepGate,
    Summary,
    ArrivalCounts,
    logit_row_stride,
    logit_step_stride,
    hist_stride,
    grammar_stride,
    LOCAL: tl.constexpr = 256,
    VOCAB: tl.constexpr = 256,
    WIDTH: tl.constexpr = 1,
    DRAFTS: tl.constexpr = 0,
    PREFIX: tl.constexpr = 0,
    BLOCKS: tl.constexpr = 1,
    CAPACITY: tl.constexpr = 1,
    BATCH: tl.constexpr = 1,
    RUNNING: tl.constexpr = 1,
    MARKOV: tl.constexpr = True,
    RANK: tl.constexpr = 64,
    FP8: tl.constexpr = False,
    SAMPLE: tl.constexpr = True,
    STEP: tl.constexpr = 0,
    BLOCK: tl.constexpr = 128,
    ROWS_PER_CTA: tl.constexpr = 4,
    FUSE_SUMMARY: tl.constexpr = False,
    SUMMARY_PAD: tl.constexpr = 1,
    HAS_CONFIDENCE: tl.constexpr = False,
    HAS_LIMITS: tl.constexpr = False,
    STAGED: tl.constexpr = False,
    PARAMETERS: tl.constexpr = 6,
    HAS_GATE: tl.constexpr = False,
    MARKOV_CHUNK: tl.constexpr = 32,
    EMIT_GPU_FENCE: tl.constexpr = True,
):
    """Batched Markov vocabulary tile scorer."""
    _score_tiles_markov_batched_impl(
        Offset, Logits, Scores, Partials,
        Embedding, Head, Scale, Pending, Drafts, Histogram,
        Slots, Generations, LiveRows, Generation, Status,
        Params, TopK, GrammarMask, GrammarEnabled,
        Seeds, Offsets, TokenLimits, StepGate, Summary, ArrivalCounts,
        logit_row_stride, logit_step_stride, hist_stride, grammar_stride,
        LOCAL=LOCAL, VOCAB=VOCAB, WIDTH=WIDTH, DRAFTS=DRAFTS, PREFIX=PREFIX,
        BLOCKS=BLOCKS, CAPACITY=CAPACITY, BATCH=BATCH, RUNNING=RUNNING,
        MARKOV=MARKOV, RANK=RANK, FP8=FP8, SAMPLE=SAMPLE, STEP=STEP,
        BLOCK=BLOCK, ROWS_PER_CTA=ROWS_PER_CTA, FUSE_SUMMARY=FUSE_SUMMARY,
        SUMMARY_PAD=SUMMARY_PAD, HAS_CONFIDENCE=HAS_CONFIDENCE,
        HAS_LIMITS=HAS_LIMITS, STAGED=STAGED, PARAMETERS=PARAMETERS,
        HAS_GATE=HAS_GATE, MARKOV_CHUNK=MARKOV_CHUNK,
        EMIT_GPU_FENCE=EMIT_GPU_FENCE,
    )


@triton.jit
def _score_tiles_markov_batched_t(
    Offset,
    Logits,
    Scores,
    Partials,
    Embedding,
    Head,
    Scale,
    Pending,
    Drafts,
    Histogram,
    Slots,
    Generations,
    LiveRows,
    Generation,
    Status,
    Params,
    TopK,
    GrammarMask,
    GrammarEnabled,
    Seeds,
    Offsets,
    TokenLimits,
    StepGate,
    Summary,
    ArrivalCounts,
    logit_row_stride,
    logit_step_stride,
    hist_stride,
    grammar_stride,
    LOCAL: tl.constexpr = 256,
    VOCAB: tl.constexpr = 256,
    WIDTH: tl.constexpr = 1,
    DRAFTS: tl.constexpr = 0,
    PREFIX: tl.constexpr = 0,
    BLOCKS: tl.constexpr = 1,
    CAPACITY: tl.constexpr = 1,
    BATCH: tl.constexpr = 1,
    RUNNING: tl.constexpr = 1,
    MARKOV: tl.constexpr = True,
    RANK: tl.constexpr = 64,
    FP8: tl.constexpr = False,
    SAMPLE: tl.constexpr = True,
    STEP: tl.constexpr = 0,
    BLOCK: tl.constexpr = 128,
    ROWS_PER_CTA: tl.constexpr = 4,
    FUSE_SUMMARY: tl.constexpr = False,
    SUMMARY_PAD: tl.constexpr = 1,
    HAS_CONFIDENCE: tl.constexpr = False,
    HAS_LIMITS: tl.constexpr = False,
    STAGED: tl.constexpr = False,
    PARAMETERS: tl.constexpr = 6,
    HAS_GATE: tl.constexpr = False,
    MARKOV_CHUNK: tl.constexpr = 64,
    EMIT_GPU_FENCE: tl.constexpr = True,
):
    """Transposed-schedule batched Markov vocabulary tile scorer."""
    _score_tiles_markov_batched_impl(
        Offset, Logits, Scores, Partials,
        Embedding, Head, Scale, Pending, Drafts, Histogram,
        Slots, Generations, LiveRows, Generation, Status,
        Params, TopK, GrammarMask, GrammarEnabled,
        Seeds, Offsets, TokenLimits, StepGate, Summary, ArrivalCounts,
        logit_row_stride, logit_step_stride, hist_stride, grammar_stride,
        LOCAL=LOCAL, VOCAB=VOCAB, WIDTH=WIDTH, DRAFTS=DRAFTS, PREFIX=PREFIX,
        BLOCKS=BLOCKS, CAPACITY=CAPACITY, BATCH=BATCH, RUNNING=RUNNING,
        MARKOV=MARKOV, RANK=RANK, FP8=FP8, SAMPLE=SAMPLE, STEP=STEP,
        BLOCK=BLOCK, ROWS_PER_CTA=ROWS_PER_CTA, FUSE_SUMMARY=FUSE_SUMMARY,
        SUMMARY_PAD=SUMMARY_PAD, HAS_CONFIDENCE=HAS_CONFIDENCE,
        HAS_LIMITS=HAS_LIMITS, STAGED=STAGED, PARAMETERS=PARAMETERS,
        HAS_GATE=HAS_GATE, MARKOV_CHUNK=MARKOV_CHUNK,
        EMIT_GPU_FENCE=EMIT_GPU_FENCE,
    )


@triton.jit
def _softmax_records(
    Partials,
    Summary,
    StepGate,
    RawPartials,
    LogprobRequested,
    Slots,
    LiveRows,
    BLOCKS: tl.constexpr,
    PAD: tl.constexpr,
    HAS_GATE: tl.constexpr = False,
    HAS_CONFIDENCE: tl.constexpr = False,
    HAS_RAW_LSE: tl.constexpr = False,
    WIDTH: tl.constexpr = 1,
    CAPACITY: tl.constexpr = 1,
):
    """Reduce per-tile softmax partials into per-rank 32-word summary rows (single-pass up to 512 blocks)."""
    if HAS_GATE:
        if tl.load(StepGate) == 0:
            return
    out_idx = tl.program_id(0)
    _reduce_softmax_partials_to_summary(
        Partials, Summary, out_idx,
        BLOCKS=BLOCKS, PAD=PAD, HAS_CONFIDENCE=HAS_CONFIDENCE, COHERENT=False,
    )
    if HAS_RAW_LSE:
        want_raw = tl.full((), 1, tl.int1)
        if (LogprobRequested is not None) and (Slots is not None):
            r_row = out_idx // WIDTH
            r_slot = tl.load(Slots + r_row).to(tl.int64)
            r_safe = tl.minimum(tl.maximum(r_slot, 0), CAPACITY - 1)
            want_raw = tl.load(LogprobRequested + r_safe) != 0
            if LiveRows is not None:
                want_raw = want_raw & (r_row < tl.load(LiveRows))
        _reduce_raw_lse_partials_to_summary(
            RawPartials, Summary, out_idx, want_raw,
            BLOCKS=BLOCKS, PAD=PAD, COHERENT=False,
        )


@triton.jit
def _finish_distribution(
    Offset,
    Scores,
    Records,
    Valid,
    Tokens,
    TileMasses,
    Confidence,
    RawLse,
    Slots,
    Generations,
    LiveRows,
    Generation,
    Status,
    Params,
    TopK,
    TokenLimits,
    StepGate,
    SampleIndices,
    SampleLimits,
    LOCAL: tl.constexpr = 256,
    VOCAB: tl.constexpr = 256,
    WIDTH: tl.constexpr = 1,
    STEP: tl.constexpr = 0,
    WORLD: tl.constexpr = 1,
    CAPACITY: tl.constexpr = 1,
    BATCH: tl.constexpr = 1,
    RUNNING: tl.constexpr = 1,
    SAMPLE: tl.constexpr = False,
    BLOCK: tl.constexpr = 256,
    BLOCKS: tl.constexpr = 1,
    RANK_PAD: tl.constexpr = 1,
    HAS_MASSES: tl.constexpr = False,
    HAS_CONFIDENCE: tl.constexpr = False,
    HAS_RAW_LSE: tl.constexpr = False,
    HAS_LIMITS: tl.constexpr = False,
    HAS_GATE: tl.constexpr = False,
    HAS_INDICES: tl.constexpr = False,
    PARAMETERS: tl.constexpr = 6,
    REJECT_FILTERS: tl.constexpr = False,
    PACKED_ROWS: tl.constexpr = 0,
):
    """Normalize local vocabulary scores into probabilities and optional tile masses."""
    if HAS_GATE:
        if tl.load(StepGate) == 0:
            return

    tile = tl.program_id(0)
    pid1 = tl.program_id(1)
    if SAMPLE:
        row = pid1
        col = STEP
        out_idx = pid1
    else:
        row = pid1 // WIDTH
        col = pid1 % WIDTH
        out_idx = pid1

    logical_idx = row.to(tl.int64) * WIDTH + col
    is_live, safe = _row_live_state(
        Slots, Generations, LiveRows, Generation, Status, row,
        CAPACITY=CAPACITY, BATCH=BATCH, RUNNING_STATE=RUNNING,
    )
    in_limit = tl.full((), 1, tl.int1)
    if HAS_LIMITS:
        lim = tl.load(TokenLimits + row)
        if SAMPLE:
            in_limit = col < (lim - 1)
        else:
            in_limit = col < lim

    phys = logical_idx
    phys_ok = tl.full((), 1, tl.int1)
    if HAS_INDICES:
        s_lim = tl.load(SampleLimits + row)
        raw_phys = tl.load(SampleIndices + logical_idx).to(tl.int64)
        phys_ok = (col < s_lim) & (raw_phys >= 0)
        if PACKED_ROWS > 0:
            phys_ok = phys_ok & (raw_phys < PACKED_ROWS)
        phys = tl.where(phys_ok, raw_phys, 0)

    g_max, g_sum, g_sum2, g_tok, any_bad, raw_lse = _reduce_gathered_softmax_record(
        Records, out_idx, WORLD=WORLD, RANK_PAD=RANK_PAD,
        HAS_CONFIDENCE=HAS_CONFIDENCE, HAS_RAW_LSE=HAS_RAW_LSE,
    )
    filter_ok = _check_filter_policy(
        Params, TopK, safe, VOCAB=VOCAB, PARAMETERS=PARAMETERS,
        REJECT_FILTERS=REJECT_FILTERS,
    )
    temp = tl.load(Params + safe * PARAMETERS + 0)
    temp_ok = (temp == temp) & (tl.abs(temp) < float("inf"))
    finite = (
        (g_max == g_max) & (tl.abs(g_max) < float("inf"))
        & (g_sum == g_sum) & (g_sum > 0.0) & (g_sum < float("inf"))
    )
    row_valid = is_live & in_limit & phys_ok & filter_ok & temp_ok & (~any_bad) & finite

    vocab_offset = tl.load(Offset).to(tl.int32)
    local_col = tile * BLOCK + tl.arange(0, BLOCK)
    global_tok = vocab_offset + local_col
    in_local = local_col < LOCAL
    in_vocab = in_local & (global_tok < VOCAB)

    if (not HAS_INDICES) | phys_ok:
        score_ptr = Scores + phys * LOCAL + local_col
        if row_valid:
            if temp <= 0.0:
                best_i32 = g_tok.to(tl.int32)
                probs = tl.where(in_vocab & (global_tok == best_i32), 1.0, 0.0)
            else:
                score = tl.load(score_ptr, mask=in_vocab, other=-float("inf")).to(tl.float32)
                inv_g_sum = tl.math.div_rn(1.0, g_sum)
                probs = tl.where(
                    in_vocab & (score > -float("inf")) & (score == score),
                    tl.exp(score - g_max) * inv_g_sum,
                    0.0,
                )
        else:
            probs = tl.where(in_vocab & (global_tok == 0), 1.0, 0.0)
        tl.store(score_ptr, probs, mask=in_local)
        if HAS_MASSES:
            tl.store(TileMasses + logical_idx * BLOCKS + tile, tl.sum(probs, axis=0))
    elif HAS_MASSES:
        tl.store(TileMasses + logical_idx * BLOCKS + tile, 0.0)

    if tile == 0:
        tl.store(Valid + logical_idx, row_valid)
        if SAMPLE and (Tokens is not None):
            tl.store(Tokens + logical_idx, tl.where(row_valid, g_tok.to(tl.int64), 0))
        if HAS_CONFIDENCE and (Confidence is not None):
            conf_val = tl.where(row_valid, tl.math.div_rn(g_sum2, g_sum * g_sum), 0.0)
            tl.store(Confidence + logical_idx, conf_val)
        if HAS_RAW_LSE and (RawLse is not None):
            tl.store(RawLse + logical_idx, tl.where(row_valid, raw_lse, 0.0))


@triton.jit
def _finalize_distribution_stats(
    Offset,
    Records,
    NormStats,
    Valid,
    Tokens,
    Confidence,
    RawLse,
    Slots,
    Generations,
    LiveRows,
    Generation,
    Status,
    Params,
    TopK,
    TokenLimits,
    StepGate,
    SampleLimits,
    LOCAL: tl.constexpr = 256,
    VOCAB: tl.constexpr = 256,
    WIDTH: tl.constexpr = 1,
    STEP: tl.constexpr = 0,
    WORLD: tl.constexpr = 1,
    CAPACITY: tl.constexpr = 1,
    BATCH: tl.constexpr = 1,
    RUNNING: tl.constexpr = 1,
    SAMPLE: tl.constexpr = False,
    RANK_PAD: tl.constexpr = 1,
    HAS_CONFIDENCE: tl.constexpr = False,
    HAS_RAW_LSE: tl.constexpr = False,
    HAS_LIMITS: tl.constexpr = False,
    HAS_GATE: tl.constexpr = False,
    HAS_INDICES: tl.constexpr = False,
    PARAMETERS: tl.constexpr = 6,
    REJECT_FILTERS: tl.constexpr = False,
):
    """Persist deferred normalization statistics without rewriting local score slabs."""
    if HAS_GATE:
        if tl.load(StepGate) == 0:
            return

    pid0 = tl.program_id(0)
    if SAMPLE:
        row = pid0
        col = STEP
        out_idx = pid0
    else:
        row = pid0 // WIDTH
        col = pid0 % WIDTH
        out_idx = pid0

    logical_idx = row.to(tl.int64) * WIDTH + col
    is_live, safe = _row_live_state(
        Slots, Generations, LiveRows, Generation, Status, row,
        CAPACITY=CAPACITY, BATCH=BATCH, RUNNING_STATE=RUNNING,
    )
    in_limit = tl.full((), 1, tl.int1)
    if HAS_LIMITS:
        lim = tl.load(TokenLimits + row)
        if SAMPLE:
            in_limit = col < (lim - 1)
        else:
            in_limit = col < lim
    if HAS_INDICES:
        in_limit = in_limit & (col < tl.load(SampleLimits + row))

    g_max, g_sum, g_sum2, g_tok, any_bad, raw_lse = _reduce_gathered_softmax_record(
        Records, out_idx, WORLD=WORLD, RANK_PAD=RANK_PAD,
        HAS_CONFIDENCE=HAS_CONFIDENCE, HAS_RAW_LSE=HAS_RAW_LSE,
    )
    filter_ok = _check_filter_policy(
        Params, TopK, safe, VOCAB=VOCAB, PARAMETERS=PARAMETERS,
        REJECT_FILTERS=REJECT_FILTERS,
    )
    temp = tl.load(Params + safe * PARAMETERS + 0)
    temp_ok = (temp == temp) & (tl.abs(temp) < float("inf"))
    finite = (
        (g_max == g_max) & (tl.abs(g_max) < float("inf"))
        & (g_sum == g_sum) & (g_sum > 0.0) & (g_sum < float("inf"))
    )
    row_valid = is_live & in_limit & filter_ok & temp_ok & (~any_bad) & finite

    vocab_offset = tl.load(Offset).to(tl.int32)
    rank_id = vocab_offset // LOCAL
    local_end = tl.minimum(VOCAB, vocab_offset + LOCAL)
    lbase = (out_idx.to(tl.int64) * WORLD + rank_id) * 32
    l_max = tl.load(Records + lbase + 0)
    l_sum = tl.load(Records + lbase + 1)

    if row_valid:
        if temp <= 0.0:
            best_i32 = g_tok.to(tl.int32)
            local_mass = tl.where((best_i32 >= vocab_offset) & (best_i32 < local_end), 1.0, 0.0)
            ns3 = g_tok
        else:
            local_mass = tl.where(
                (l_max > -float("inf")) & (l_max == l_max),
                tl.math.div_rn(l_sum * tl.exp(l_max - g_max), g_sum),
                0.0,
            )
            ns3 = tl.full((), -1.0, tl.float32)
        ns0 = g_max
        ns1 = g_sum
        ns2 = local_mass
    else:
        ns0 = tl.full((), 0.0, tl.float32)
        ns1 = tl.full((), 1.0, tl.float32)
        ns2 = tl.where(vocab_offset == 0, 1.0, 0.0)
        ns3 = tl.full((), 0.0, tl.float32)

    nbase = logical_idx * 4
    tl.store(NormStats + nbase + 0, ns0)
    tl.store(NormStats + nbase + 1, ns1)
    tl.store(NormStats + nbase + 2, ns2)
    tl.store(NormStats + nbase + 3, ns3)

    tl.store(Valid + logical_idx, row_valid)
    if SAMPLE and (Tokens is not None):
        tl.store(Tokens + logical_idx, tl.where(row_valid, g_tok.to(tl.int64), 0))
    if HAS_CONFIDENCE and (Confidence is not None):
        tl.store(Confidence + logical_idx, tl.where(row_valid, tl.math.div_rn(g_sum2, g_sum * g_sum), 0.0))
    if HAS_RAW_LSE and (RawLse is not None):
        tl.store(RawLse + logical_idx, tl.where(row_valid, raw_lse, 0.0))


@triton.jit
def _stage_pending_markov(
    Pending,
    Embedding,
    Staged,
    Slots,
    Generations,
    LiveRows,
    Generation,
    Status,
    VOCAB: tl.constexpr = 256,
    CAPACITY: tl.constexpr = 1,
    BATCH: tl.constexpr = 1,
    RUNNING: tl.constexpr = 1,
    RANK: tl.constexpr = 64,
    EMBED_PAD: tl.constexpr = 64,
):
    """Stage step-0 predecessor Markov embeddings from Pending into Staged[0]."""
    row = tl.program_id(0)
    is_live, _ = _row_live_state(
        Slots, Generations, LiveRows, Generation, Status, row,
        CAPACITY=CAPACITY, BATCH=BATCH, RUNNING_STATE=RUNNING,
    )
    tok = tl.where(is_live, tl.load(Pending + row).to(tl.int64), 0)
    safe_tok = tl.minimum(tl.maximum(tok, 0), VOCAB - 1)
    k = tl.arange(0, EMBED_PAD)
    in_k = k < RANK
    emb = tl.load(Embedding + safe_tok * RANK + k, mask=in_k, other=0.0)
    tl.store(Staged + row.to(tl.int64) * RANK + k, emb, mask=in_k)


@triton.jit
def _extract_and_stage_markov(
    Records,
    Valid,
    Tokens,
    NextTokens,
    Drafts,
    Embedding,
    Slots,
    Generations,
    LiveRows,
    Generation,
    Status,
    Staged,
    Offset,
    NormStats,
    Confidence,
    Params,
    TokenLimits=None,
    StepGate=None,
    TopK=None,
    VOCAB: tl.constexpr = 256,
    WIDTH: tl.constexpr = 1,
    STEP: tl.constexpr = 0,
    WORLD: tl.constexpr = 1,
    CAPACITY: tl.constexpr = 1,
    BATCH: tl.constexpr = 1,
    RUNNING: tl.constexpr = 1,
    RANK_PAD: tl.constexpr = 1,
    STAGE_NEXT: tl.constexpr = False,
    RANK: tl.constexpr = 1,
    EMBED_PAD: tl.constexpr = 1,
    LOCAL: tl.constexpr = 1,
    WRITE_NORM_STATS: tl.constexpr = False,
    HAS_CONFIDENCE: tl.constexpr = False,
    HAS_LIMITS: tl.constexpr = False,
    HAS_GATE: tl.constexpr = False,
    PARAMETERS: tl.constexpr = 6,
    REJECT_FILTERS: tl.constexpr = False,
):
    """Extract sampled draft tokens, optional deferred stats, and stage next Markov embedding."""
    if HAS_GATE:
        if tl.load(StepGate) == 0:
            return

    row = tl.program_id(0)
    logical_idx = row.to(tl.int64) * WIDTH + STEP
    is_live, safe = _row_live_state(
        Slots, Generations, LiveRows, Generation, Status, row,
        CAPACITY=CAPACITY, BATCH=BATCH, RUNNING_STATE=RUNNING,
    )
    in_limit = tl.full((), 1, tl.int1)
    if HAS_LIMITS:
        in_limit = STEP < (tl.load(TokenLimits + row) - 1)

    g_max, g_sum, g_sum2, g_tok, any_bad, _ = _reduce_gathered_softmax_record(
        Records, row, WORLD=WORLD, RANK_PAD=RANK_PAD,
        HAS_CONFIDENCE=HAS_CONFIDENCE, HAS_RAW_LSE=False,
    )
    filter_ok = tl.full((), 1, tl.int1)
    temp_ok = tl.full((), 1, tl.int1)
    temp = tl.full((), 1.0, tl.float32)
    if Params is not None:
        filter_ok = _check_filter_policy(
            Params, TopK, safe, VOCAB=VOCAB, PARAMETERS=PARAMETERS,
            REJECT_FILTERS=REJECT_FILTERS,
        )
        temp = tl.load(Params + safe * PARAMETERS + 0)
        temp_ok = (temp == temp) & (tl.abs(temp) < float("inf"))
    finite = (
        (g_max == g_max) & (tl.abs(g_max) < float("inf"))
        & (g_sum == g_sum) & (g_sum > 0.0) & (g_sum < float("inf"))
    )
    row_valid = is_live & in_limit & filter_ok & temp_ok & (~any_bad) & finite
    tok_i64 = tl.where(row_valid, g_tok.to(tl.int64), 0)

    tl.store(Valid + logical_idx, row_valid)
    tl.store(Tokens + logical_idx, tok_i64)
    if HAS_CONFIDENCE and (Confidence is not None):
        tl.store(Confidence + logical_idx, tl.where(row_valid, tl.math.div_rn(g_sum2, g_sum * g_sum), 0.0))

    if WRITE_NORM_STATS:
        vocab_offset = tl.load(Offset).to(tl.int32)
        rank_id = vocab_offset // LOCAL
        local_end = tl.minimum(VOCAB, vocab_offset + LOCAL)
        lbase = (row.to(tl.int64) * WORLD + rank_id) * 32
        l_max = tl.load(Records + lbase + 0)
        l_sum = tl.load(Records + lbase + 1)
        if row_valid:
            if temp <= 0.0:
                best_i32 = g_tok.to(tl.int32)
                local_mass = tl.where((best_i32 >= vocab_offset) & (best_i32 < local_end), 1.0, 0.0)
                ns3 = g_tok
            else:
                local_mass = tl.where(
                    (l_max > -float("inf")) & (l_max == l_max),
                    tl.math.div_rn(l_sum * tl.exp(l_max - g_max), g_sum),
                    0.0,
                )
                ns3 = tl.full((), -1.0, tl.float32)
            ns0, ns1, ns2 = g_max, g_sum, local_mass
        else:
            ns0 = tl.full((), 0.0, tl.float32)
            ns1 = tl.full((), 1.0, tl.float32)
            ns2 = tl.where(vocab_offset == 0, 1.0, 0.0)
            ns3 = tl.full((), 0.0, tl.float32)
        nbase = logical_idx * 4
        tl.store(NormStats + nbase + 0, ns0)
        tl.store(NormStats + nbase + 1, ns1)
        tl.store(NormStats + nbase + 2, ns2)
        tl.store(NormStats + nbase + 3, ns3)

    if STAGE_NEXT:
        k = tl.arange(0, EMBED_PAD)
        in_k = k < RANK
        safe_tok = tl.minimum(tl.maximum(tok_i64, 0), VOCAB - 1)
        emb = tl.load(Embedding + safe_tok * RANK + k, mask=in_k, other=0.0)
        tl.store(Staged + ((STEP + 1) * BATCH + row).to(tl.int64) * RANK + k, emb, mask=in_k)


@triton.jit
def _finish_distribution_batched(
    Offset,
    Scores,
    GatheredSteps,
    Valid,
    Tokens,
    TileMasses,
    Confidence,
    RawLse,
    Slots,
    Generations,
    LiveRows,
    Generation,
    Status,
    Params,
    TokenLimits,
    active_steps,
    StepGates=None,
    TopK=None,
    LOCAL: tl.constexpr = 256,
    WIDTH: tl.constexpr = 1,
    WORLD: tl.constexpr = 1,
    CAPACITY: tl.constexpr = 1,
    BATCH: tl.constexpr = 1,
    RUNNING: tl.constexpr = 1,
    BLOCK: tl.constexpr = 256,
    BLOCKS: tl.constexpr = 1,
    RANK_PAD: tl.constexpr = 1,
    HAS_MASSES: tl.constexpr = False,
    HAS_CONFIDENCE: tl.constexpr = False,
    HAS_LIMITS: tl.constexpr = False,
    PARAMETERS: tl.constexpr = 6,
    VOCAB: tl.constexpr = 0,
    HAS_GATE: tl.constexpr = False,
    REJECT_FILTERS: tl.constexpr = False,
):
    """Normalize all proposal steps in one batched pass from per-step gathered records."""
    tile = tl.program_id(0)
    pid1 = tl.program_id(1)
    step = pid1 // BATCH
    row = pid1 % BATCH
    if HAS_GATE:
        if tl.load(StepGates + step * 4) == 0:
            return
    logical_idx = row.to(tl.int64) * WIDTH + step

    is_live, safe = _row_live_state(
        Slots, Generations, LiveRows, Generation, Status, row,
        CAPACITY=CAPACITY, BATCH=BATCH, RUNNING_STATE=RUNNING,
    )
    in_limit = tl.full((), 1, tl.int1)
    if HAS_LIMITS:
        in_limit = step < (tl.load(TokenLimits + row) - 1)
    if active_steps > 0:
        in_limit = in_limit & (step < active_steps)

    rec_idx = step.to(tl.int64) * BATCH + row
    g_max, g_sum, g_sum2, g_tok, any_bad, _ = _reduce_gathered_softmax_record(
        GatheredSteps, rec_idx, WORLD=WORLD, RANK_PAD=RANK_PAD,
        HAS_CONFIDENCE=HAS_CONFIDENCE, HAS_RAW_LSE=False,
    )
    filter_ok = _check_filter_policy(
        Params, TopK, safe, VOCAB=VOCAB, PARAMETERS=PARAMETERS,
        REJECT_FILTERS=REJECT_FILTERS,
    )
    temp = tl.load(Params + safe * PARAMETERS + 0)
    temp_ok = (temp == temp) & (tl.abs(temp) < float("inf"))
    finite = (
        (g_max == g_max) & (tl.abs(g_max) < float("inf"))
        & (g_sum == g_sum) & (g_sum > 0.0) & (g_sum < float("inf"))
    )
    row_valid = is_live & in_limit & filter_ok & temp_ok & (~any_bad) & finite

    vocab_offset = tl.load(Offset).to(tl.int32)
    local_col = tile * BLOCK + tl.arange(0, BLOCK)
    global_tok = vocab_offset + local_col
    in_local = local_col < LOCAL
    in_vocab = in_local if VOCAB <= 0 else (in_local & (global_tok < VOCAB))

    score_ptr = Scores + logical_idx * LOCAL + local_col
    if row_valid:
        if temp <= 0.0:
            best_i32 = g_tok.to(tl.int32)
            probs = tl.where(in_vocab & (global_tok == best_i32), 1.0, 0.0)
        else:
            score = tl.load(score_ptr, mask=in_vocab, other=-float("inf")).to(tl.float32)
            inv_g_sum = tl.math.div_rn(1.0, g_sum)
            probs = tl.where(
                in_vocab & (score > -float("inf")) & (score == score),
                tl.exp(score - g_max) * inv_g_sum,
                0.0,
            )
    else:
        probs = tl.where(in_vocab & (global_tok == 0), 1.0, 0.0)
    tl.store(score_ptr, probs, mask=in_local)
    if HAS_MASSES:
        tl.store(TileMasses + logical_idx * BLOCKS + tile, tl.sum(probs, axis=0))

    if tile == 0:
        tl.store(Valid + logical_idx, row_valid)
        if Tokens is not None:
            tl.store(Tokens + logical_idx, tl.where(row_valid, g_tok.to(tl.int64), 0))
        if HAS_CONFIDENCE and (Confidence is not None):
            tl.store(Confidence + logical_idx, tl.where(row_valid, tl.math.div_rn(g_sum2, g_sum * g_sum), 0.0))


# ---------------------------------------------------------------------------
# Block Verification Kernels: Compatibility Direct-Call Kernels (Fixed for CUDA)
# + SM120 Roofline Single-Channel (B, summary_words) Fast Pipeline
# ---------------------------------------------------------------------------


@triton.jit
def _distribution_masses(
    TargetProbs,
    DraftProbs,
    Partials,
    TokenLimits,
    SampleIndices=None,
    SampleLimits=None,
    LOCAL: tl.constexpr = 256,
    WIDTH: tl.constexpr = 1,
    BLOCKS: tl.constexpr = 1,
    BLOCK: tl.constexpr = 256,
    HAS_LIMITS: tl.constexpr = False,
    HAS_INDICES: tl.constexpr = False,
    POINT_MASS_PROPOSAL: tl.constexpr = False,
    PACKED_ROWS: tl.constexpr = 0,
):
    """Accumulate per-tile probability masses for target and draft shards."""
    tile = tl.program_id(0)
    pid1 = tl.program_id(1)
    row = pid1 // WIDTH
    pos = pid1 % WIDTH

    local_col = tile * BLOCK + tl.arange(0, BLOCK)
    in_local = local_col < LOCAL

    p_active = tl.full((), 1, tl.int1)
    q_active = pos < (WIDTH - 1)
    if HAS_LIMITS:
        lim = tl.load(TokenLimits + row)
        p_active = p_active & (pos < lim)
        q_active = q_active & (pos < lim - 1)

    phys = pid1.to(tl.int64)
    if HAS_INDICES:
        s_lim = tl.load(SampleLimits + row)
        raw_phys = tl.load(SampleIndices + pid1).to(tl.int64)
        p_ok = (pos < s_lim) & (raw_phys >= 0)
        if PACKED_ROWS > 0:
            p_ok = p_ok & (raw_phys < PACKED_ROWS)
        p_active = p_active & p_ok
        q_active = q_active & (pos < s_lim - 1)
        phys = tl.where(p_active, raw_phys, 0)

    p_mass = tl.full((), 0.0, tl.float32)
    if p_active:
        pv = tl.load(TargetProbs + phys * LOCAL + local_col, mask=in_local, other=0.0).to(tl.float32)
        p_mass = tl.sum(pv, axis=0)

    q_mass = tl.full((), 0.0, tl.float32)
    if (not POINT_MASS_PROPOSAL) and (WIDTH > 1):
        if q_active:
            q_idx = row.to(tl.int64) * (WIDTH - 1) + pos
            qv = tl.load(DraftProbs + q_idx * LOCAL + local_col, mask=in_local, other=0.0).to(tl.float32)
            q_mass = tl.sum(qv, axis=0)

    base = pid1.to(tl.int64) * 3 * BLOCKS + tile
    tl.store(Partials + base + 0 * BLOCKS, p_mass)
    tl.store(Partials + base + 1 * BLOCKS, q_mass)
    tl.store(Partials + base + 2 * BLOCKS, 0.0)


@triton.jit
def _selected_records(
    Offset,
    TargetProbs,
    DraftProbs,
    Drafts,
    Partials,
    TargetTileMasses,
    DraftTileMasses,
    Selected,
    TokenLimits,
    SampleIndices,
    SampleLimits,
    LOCAL: tl.constexpr,
    WIDTH: tl.constexpr,
    BLOCKS: tl.constexpr,
    PAD: tl.constexpr,
    WORDS: tl.constexpr,
    PRECOMPUTED_MASSES: tl.constexpr = False,
    HAS_LIMITS: tl.constexpr = False,
    HAS_INDICES: tl.constexpr = False,
    POINT_MASS_PROPOSAL: tl.constexpr = False,
    VOCAB: tl.constexpr = 0,
):
    """Compatibility Stage-1 kernel: pack selected draft probabilities and local shard masses."""
    row = tl.program_id(0)
    plane: tl.constexpr = WORDS // 4
    vocab_offset = tl.load(Offset).to(tl.int32)
    local_end = vocab_offset + LOCAL if VOCAB <= 0 else tl.minimum(VOCAB, vocab_offset + LOCAL)

    lim = tl.full((), WIDTH, tl.int32)
    if HAS_LIMITS:
        lim = tl.minimum(tl.maximum(tl.load(TokenLimits + row), 0), WIDTH)
    if HAS_INDICES:
        lim = tl.minimum(lim, tl.maximum(tl.load(SampleLimits + row), 0))

    sbase = row.to(tl.int64) * WORDS
    z = tl.arange(0, WORDS)
    tl.store(Selected + sbase + z, tl.zeros((WORDS,), dtype=tl.float32))

    CHUNK: tl.constexpr = 128 if PAD > 128 else PAD
    c_off = tl.arange(0, CHUNK)

    for pos in tl.static_range(WIDTH):
        p_active = pos < lim
        q_active = (pos < WIDTH - 1) & (pos < lim - 1)
        logical_idx = row.to(tl.int64) * WIDTH + pos
        phys = logical_idx
        if HAS_INDICES:
            raw_phys = tl.load(SampleIndices + logical_idx).to(tl.int64)
            p_active = p_active & (raw_phys >= 0)
            phys = tl.where(p_active, raw_phys, 0)

        p_mass = tl.full((), 0.0, tl.float32)
        if p_active:
            for tb in range(0, BLOCKS, CHUNK):
                t = tb + c_off
                in_t = t < BLOCKS
                if PRECOMPUTED_MASSES:
                    p_mass += tl.sum(tl.load(TargetTileMasses + logical_idx * BLOCKS + t, mask=in_t, other=0.0), axis=0)
                else:
                    p_mass += tl.sum(tl.load(Partials + logical_idx * 3 * BLOCKS + t, mask=in_t, other=0.0), axis=0)
        tl.store(Selected + sbase + 2 * plane + pos, p_mass)

        if pos < WIDTH - 1:
            p_sel = tl.full((), 0.0, tl.float32)
            q_sel = tl.full((), 0.0, tl.float32)
            q_mass = tl.full((), 0.0, tl.float32)
            if q_active:
                draft_tok = tl.load(Drafts + row.to(tl.int64) * (WIDTH - 1) + pos).to(tl.int32)
                in_shard = (draft_tok >= vocab_offset) & (draft_tok < local_end)
                local_tok = tl.where(in_shard, draft_tok - vocab_offset, 0)
                if in_shard & p_active:
                    p_sel = tl.load(TargetProbs + phys * LOCAL + local_tok).to(tl.float32)
                if POINT_MASS_PROPOSAL:
                    q_sel = tl.where(in_shard, 1.0, 0.0)
                    q_mass = tl.where(in_shard, 1.0, 0.0)
                else:
                    q_idx = row.to(tl.int64) * (WIDTH - 1) + pos
                    if in_shard:
                        q_sel = tl.load(DraftProbs + q_idx * LOCAL + local_tok).to(tl.float32)
                    for tb in range(0, BLOCKS, CHUNK):
                        t = tb + c_off
                        in_t = t < BLOCKS
                        if PRECOMPUTED_MASSES:
                            q_mass += tl.sum(tl.load(DraftTileMasses + q_idx * BLOCKS + t, mask=in_t, other=0.0), axis=0)
                        else:
                            q_mass += tl.sum(
                                tl.load(Partials + (logical_idx * 3 + 1) * BLOCKS + t, mask=in_t, other=0.0), axis=0
                            )
            tl.store(Selected + sbase + 0 * plane + pos, p_sel)
            tl.store(Selected + sbase + 1 * plane + pos, q_sel)
            tl.store(Selected + sbase + 3 * plane + pos, q_mass)


@triton.jit
def _selected_records_deferred(
    Offset,
    TargetScores,
    DraftScores,
    Drafts,
    TargetNormStats,
    DraftNormStats,
    TargetValid,
    DraftValid,
    Params,
    Slots,
    Selected,
    TokenLimits,
    SampleIndices,
    SampleLimits,
    CAPACITY: tl.constexpr,
    LOCAL: tl.constexpr,
    WIDTH: tl.constexpr,
    WORDS: tl.constexpr,
    PARAMETERS: tl.constexpr = 6,
    HAS_LIMITS: tl.constexpr = False,
    HAS_INDICES: tl.constexpr = False,
    POINT_MASS_PROPOSAL: tl.constexpr = False,
    VOCAB: tl.constexpr = 0,
):
    """Compatibility deferred Stage-1 kernel."""
    row = tl.program_id(0)
    plane: tl.constexpr = WORDS // 4
    vocab_offset = tl.load(Offset).to(tl.int32)
    local_end = vocab_offset + LOCAL if VOCAB <= 0 else tl.minimum(VOCAB, vocab_offset + LOCAL)

    slot = tl.load(Slots + row).to(tl.int64)
    safe = tl.minimum(tl.maximum(slot, 0), CAPACITY - 1)
    temp = tl.load(Params + safe * PARAMETERS + 0)
    greedy = temp <= 0.0

    lim = tl.full((), WIDTH, tl.int32)
    if HAS_LIMITS:
        lim = tl.minimum(tl.maximum(tl.load(TokenLimits + row), 0), WIDTH)
    if HAS_INDICES:
        lim = tl.minimum(lim, tl.maximum(tl.load(SampleLimits + row), 0))

    sbase = row.to(tl.int64) * WORDS
    z = tl.arange(0, WORDS)
    tl.store(Selected + sbase + z, tl.zeros((WORDS,), dtype=tl.float32))

    for pos in tl.static_range(WIDTH):
        p_active = pos < lim
        q_active = (pos < WIDTH - 1) & (pos < lim - 1)
        logical_idx = row.to(tl.int64) * WIDTH + pos
        phys = logical_idx
        if HAS_INDICES:
            raw_phys = tl.load(SampleIndices + logical_idx).to(tl.int64)
            p_active = p_active & (raw_phys >= 0)
            phys = tl.where(p_active, raw_phys, 0)

        p_valid = tl.load(TargetValid + logical_idx) != 0
        p_nbase = logical_idx * 4
        p_origin = tl.load(TargetNormStats + p_nbase + 0)
        p_sum = tl.load(TargetNormStats + p_nbase + 1)
        p_mass_val = tl.load(TargetNormStats + p_nbase + 2)
        p_arg_f = tl.load(TargetNormStats + p_nbase + 3)
        p_greedy = greedy | (p_arg_f >= 0.0)
        p_winner = p_arg_f.to(tl.int32)

        tl.store(Selected + sbase + 2 * plane + pos, tl.where(p_active, p_mass_val, 0.0))

        if pos < WIDTH - 1:
            p_sel = tl.full((), 0.0, tl.float32)
            q_sel = tl.full((), 0.0, tl.float32)
            q_mass = tl.full((), 0.0, tl.float32)
            if q_active:
                draft_tok = tl.load(Drafts + row.to(tl.int64) * (WIDTH - 1) + pos).to(tl.int32)
                in_shard = (draft_tok >= vocab_offset) & (draft_tok < local_end)
                local_tok = tl.where(in_shard, draft_tok - vocab_offset, 0)
                if in_shard & p_active:
                    if not p_valid:
                        p_sel = tl.where(draft_tok == 0, 1.0, 0.0)
                    elif p_greedy:
                        p_sel = tl.where(draft_tok == p_winner, 1.0, 0.0)
                    else:
                        ps = tl.load(TargetScores + phys * LOCAL + local_tok).to(tl.float32)
                        p_sel = tl.where(
                            (ps > -float("inf")) & (ps == ps),
                            tl.math.div_rn(tl.exp(ps - p_origin), p_sum),
                            0.0,
                        )

                if POINT_MASS_PROPOSAL:
                    q_sel = tl.where(in_shard, 1.0, 0.0)
                    q_mass = tl.where(in_shard, 1.0, 0.0)
                else:
                    q_idx = row.to(tl.int64) * (WIDTH - 1) + pos
                    q_valid = tl.load(DraftValid + q_idx) != 0
                    q_nbase = q_idx * 4
                    q_origin = tl.load(DraftNormStats + q_nbase + 0)
                    q_sum = tl.load(DraftNormStats + q_nbase + 1)
                    q_mass = tl.load(DraftNormStats + q_nbase + 2)
                    q_arg_f = tl.load(DraftNormStats + q_nbase + 3)
                    q_greedy = greedy | (q_arg_f >= 0.0)
                    q_winner = q_arg_f.to(tl.int32)
                    if in_shard:
                        if not q_valid:
                            q_sel = tl.where(draft_tok == 0, 1.0, 0.0)
                        elif q_greedy:
                            q_sel = tl.where(draft_tok == q_winner, 1.0, 0.0)
                        else:
                            qs = tl.load(DraftScores + q_idx * LOCAL + local_tok).to(tl.float32)
                            q_sel = tl.where(
                                (qs > -float("inf")) & (qs == qs),
                                tl.math.div_rn(tl.exp(qs - q_origin), q_sum),
                                0.0,
                            )

            tl.store(Selected + sbase + 0 * plane + pos, p_sel)
            tl.store(Selected + sbase + 1 * plane + pos, q_sel)
            tl.store(Selected + sbase + 3 * plane + pos, q_mass)


@triton.jit
def _compute_prefix_ratio(
    Selected,
    row,
    target_pos,
    WORLD: tl.constexpr,
    RANK_PAD: tl.constexpr,
    WORDS: tl.constexpr,
    MAX_POS: tl.constexpr,
):
    """Compute Sun et al. sticky log-domain clamped prefix ratio at target_pos."""
    plane: tl.constexpr = WORDS // 4
    ranks = tl.arange(0, RANK_PAD)
    in_r = ranks < WORLD
    log_prefix = tl.full((), 0.0, tl.float32)
    for s in tl.static_range(MAX_POS):
        if s < target_pos:
            rbase = (row.to(tl.int64) * WORLD + ranks) * WORDS
            p_s = tl.sum(tl.load(Selected + rbase + 0 * plane + s, mask=in_r, other=0.0), axis=0)
            q_s = tl.sum(tl.load(Selected + rbase + 1 * plane + s, mask=in_r, other=0.0), axis=0)
            stay_neg_inf = (log_prefix == -float("inf")) | (p_s <= 0.0) | (p_s != p_s) | (q_s != q_s)
            safe_p = tl.where(p_s > 0.0, p_s, 1.0)
            safe_q = tl.where(q_s > 0.0, q_s, 1.0)
            next_log = tl.minimum(log_prefix + tl.log(safe_p) - tl.log(safe_q), 0.0)
            log_prefix = tl.where(stay_neg_inf, -float("inf"), tl.where(q_s <= 0.0, 0.0, next_log))
    return tl.where(log_prefix > -float("inf"), tl.exp(log_prefix), 0.0)


@triton.jit
def _correction_tiles(
    Offset,
    TargetProbs,
    DraftProbs,
    Selected,
    Partials,
    TokenLimits,
    Seeds,
    RngGeneration,
    RngOffset,
    Slots,
    Generations,
    SampleIndices,
    SampleLimits,
    Drafts=None,
    CAPACITY: tl.constexpr = 1,
    LOCAL: tl.constexpr = 256,
    VOCAB: tl.constexpr = 256,
    WIDTH: tl.constexpr = 1,
    POS_PAD: tl.constexpr = 1,
    WORLD: tl.constexpr = 1,
    RANK_PAD: tl.constexpr = 1,
    BLOCKS: tl.constexpr = 1,
    BLOCK: tl.constexpr = 256,
    HAS_LIMITS: tl.constexpr = False,
    HAS_INDICES: tl.constexpr = False,
    WORDS: tl.constexpr = 32,
    POINT_MASS_PROPOSAL: tl.constexpr = False,
):
    """Compatibility Stage-2 eager residual correction kernel."""
    tile = tl.program_id(0)
    row = tl.program_id(1)
    pos_group = tl.program_id(2)

    vocab_offset = tl.load(Offset).to(tl.int32)
    local_col = tile * BLOCK + tl.arange(0, BLOCK)
    global_tok = vocab_offset + local_col
    in_local = local_col < LOCAL
    in_vocab = in_local & (global_tok < VOCAB)

    lim = tl.full((), WIDTH, tl.int32)
    if HAS_LIMITS:
        lim = tl.minimum(tl.maximum(tl.load(TokenLimits + row), 0), WIDTH)
    if HAS_INDICES:
        lim = tl.minimum(lim, tl.maximum(tl.load(SampleLimits + row), 0))

    slot = tl.load(Slots + row).to(tl.int64)
    safe = tl.minimum(tl.maximum(slot, 0), CAPACITY - 1)
    seed = tl.load(Seeds + safe).to(tl.int64) ^ tl.full((), _TARGET_DOMAIN, tl.int64)
    same_gen = tl.load(RngGeneration + safe) == tl.load(Generations + row)
    base_off = tl.where(same_gen, tl.load(RngOffset + safe).to(tl.uint64), tl.full((), 0, tl.uint64))

    for dp in tl.static_range(POS_PAD):
        pos = pos_group * POS_PAD + dp
        if pos < WIDTH:
            logical_idx = row.to(tl.int64) * WIDTH + pos
            pbase = logical_idx * 3 * BLOCKS + tile
            active = pos < lim
            phys = logical_idx
            if HAS_INDICES:
                raw_phys = tl.load(SampleIndices + logical_idx).to(tl.int64)
                active = active & (raw_phys >= 0)
                phys = tl.where(active, raw_phys, 0)

            if not active:
                tl.store(Partials + pbase + 0 * BLOCKS, 0.0)
                tl.store(Partials + pbase + 1 * BLOCKS, -float("inf"))
                tl.store(Partials + pbase + 2 * BLOCKS, 0.0)
            else:
                p_val = tl.load(TargetProbs + phys * LOCAL + local_col, mask=in_vocab, other=0.0).to(tl.float32)
                if pos == lim - 1:
                    corr = tl.where(in_vocab & (p_val > 0.0), p_val, 0.0)
                else:
                    prefix = _compute_prefix_ratio(
                        Selected, row, pos,
                        WORLD=WORLD, RANK_PAD=RANK_PAD, WORDS=WORDS, MAX_POS=WIDTH - 1,
                    )
                    if POINT_MASS_PROPOSAL:
                        d_tok = tl.load(Drafts + row.to(tl.int64) * (WIDTH - 1) + pos).to(tl.int32)
                        q_val = tl.where(in_vocab & (global_tok == d_tok), 1.0, 0.0)
                    else:
                        q_idx = row.to(tl.int64) * (WIDTH - 1) + pos
                        q_val = tl.load(DraftProbs + q_idx * LOCAL + local_col, mask=in_vocab, other=0.0).to(tl.float32)
                    corr = tl.maximum(prefix * p_val - q_val, 0.0)
                    corr = tl.where(in_vocab, corr, 0.0)

                tile_mass = tl.sum(corr, axis=0)
                pos_mask = in_vocab & (corr > 0.0)
                if tile_mass > 0.0:
                    draw = base_off + pos
                    gumbel = _philox_gumbel_f32(
                        seed, draw.to(tl.uint32), (draw >> 32).to(tl.uint32),
                        global_tok.to(tl.uint32), tl.full((), 1, tl.uint32),
                    )
                    key = tl.where(pos_mask, tl.log(tl.where(pos_mask, corr, 1.0)) + gumbel, -float("inf"))
                    best_key, best_idx = tl.max(key, axis=0, return_indices=True, return_indices_tie_break_left=True)
                    best_tok = tl.where(best_key > -float("inf"), (vocab_offset + tile * BLOCK + best_idx).to(tl.float32), 0.0)
                else:
                    best_key = tl.full((), -float("inf"), tl.float32)
                    best_tok = tl.full((), 0.0, tl.float32)

                tl.store(Partials + pbase + 0 * BLOCKS, tile_mass)
                tl.store(Partials + pbase + 1 * BLOCKS, best_key)
                tl.store(Partials + pbase + 2 * BLOCKS, best_tok)


@triton.jit
def _correction_tiles_deferred(
    Offset,
    TargetScores,
    DraftScores,
    TargetNormStats,
    DraftNormStats,
    TargetValid,
    DraftValid,
    Params,
    Selected,
    Partials,
    TokenLimits,
    Seeds,
    RngGeneration,
    RngOffset,
    Slots,
    Generations,
    SampleIndices,
    SampleLimits,
    LiveRows,
    Drafts=None,
    CAPACITY: tl.constexpr = 1,
    LOCAL: tl.constexpr = 256,
    VOCAB: tl.constexpr = 256,
    WIDTH: tl.constexpr = 1,
    POS_PAD: tl.constexpr = 1,
    WORLD: tl.constexpr = 1,
    RANK_PAD: tl.constexpr = 1,
    BLOCKS: tl.constexpr = 1,
    BLOCK: tl.constexpr = 256,
    HAS_LIMITS: tl.constexpr = False,
    HAS_INDICES: tl.constexpr = False,
    WORDS: tl.constexpr = 32,
    PARAMETERS: tl.constexpr = 6,
    BATCH: tl.constexpr = 1,
    HAS_LIVE_ROWS: tl.constexpr = False,
    POINT_MASS_PROPOSAL: tl.constexpr = False,
):
    """Compatibility Stage-2 deferred residual correction kernel."""
    tile = tl.program_id(0)
    row = tl.program_id(1)
    pos_group = tl.program_id(2)

    vocab_offset = tl.load(Offset).to(tl.int32)
    local_col = tile * BLOCK + tl.arange(0, BLOCK)
    global_tok = vocab_offset + local_col
    in_local = local_col < LOCAL
    in_vocab = in_local & (global_tok < VOCAB)

    row_live = tl.full((), 1, tl.int1)
    if HAS_LIVE_ROWS:
        live_cnt = tl.load(LiveRows)
        row_live = (live_cnt >= 0) & (live_cnt <= BATCH) & (row < live_cnt)

    lim = tl.full((), WIDTH, tl.int32)
    if HAS_LIMITS:
        lim = tl.minimum(tl.maximum(tl.load(TokenLimits + row), 0), WIDTH)
    if HAS_INDICES:
        lim = tl.minimum(lim, tl.maximum(tl.load(SampleLimits + row), 0))

    slot = tl.load(Slots + row).to(tl.int64)
    safe = tl.minimum(tl.maximum(slot, 0), CAPACITY - 1)
    temp = tl.load(Params + safe * PARAMETERS + 0)
    greedy = temp <= 0.0

    seed = tl.load(Seeds + safe).to(tl.int64) ^ tl.full((), _TARGET_DOMAIN, tl.int64)
    same_gen = tl.load(RngGeneration + safe) == tl.load(Generations + row)
    base_off = tl.where(same_gen, tl.load(RngOffset + safe).to(tl.uint64), tl.full((), 0, tl.uint64))

    for dp in tl.static_range(POS_PAD):
        pos = pos_group * POS_PAD + dp
        if pos < WIDTH:
            logical_idx = row.to(tl.int64) * WIDTH + pos
            pbase = logical_idx * 3 * BLOCKS + tile
            active = row_live & (pos < lim)
            phys = logical_idx
            if HAS_INDICES:
                raw_phys = tl.load(SampleIndices + logical_idx).to(tl.int64)
                active = active & (raw_phys >= 0)
                phys = tl.where(active, raw_phys, 0)

            if not active:
                tl.store(Partials + pbase + 0 * BLOCKS, 0.0)
                tl.store(Partials + pbase + 1 * BLOCKS, -float("inf"))
                tl.store(Partials + pbase + 2 * BLOCKS, 0.0)
            else:
                p_valid = tl.load(TargetValid + logical_idx) != 0
                p_nbase = logical_idx * 4
                p_origin = tl.load(TargetNormStats + p_nbase + 0)
                p_sum = tl.load(TargetNormStats + p_nbase + 1)
                p_arg_f = tl.load(TargetNormStats + p_nbase + 3)
                p_greedy = greedy | (p_arg_f >= 0.0)
                p_winner = p_arg_f.to(tl.int32)

                if not p_valid:
                    p_val = tl.where(in_vocab & (global_tok == 0), 1.0, 0.0)
                elif p_greedy:
                    p_val = tl.where(in_vocab & (global_tok == p_winner), 1.0, 0.0)
                else:
                    ps = tl.load(TargetScores + phys * LOCAL + local_col, mask=in_vocab, other=-float("inf")).to(tl.float32)
                    p_val = tl.where(
                        in_vocab & (ps > -float("inf")) & (ps == ps),
                        tl.math.div_rn(tl.exp(ps - p_origin), p_sum),
                        0.0,
                    )

                if pos == lim - 1:
                    corr = tl.where(in_vocab & (p_val > 0.0), p_val, 0.0)
                else:
                    prefix = _compute_prefix_ratio(
                        Selected, row, pos,
                        WORLD=WORLD, RANK_PAD=RANK_PAD, WORDS=WORDS, MAX_POS=WIDTH - 1,
                    )
                    if POINT_MASS_PROPOSAL:
                        d_tok = tl.load(Drafts + row.to(tl.int64) * (WIDTH - 1) + pos).to(tl.int32)
                        q_val = tl.where(in_vocab & (global_tok == d_tok), 1.0, 0.0)
                    else:
                        q_idx = row.to(tl.int64) * (WIDTH - 1) + pos
                        q_valid = tl.load(DraftValid + q_idx) != 0
                        q_nbase = q_idx * 4
                        q_origin = tl.load(DraftNormStats + q_nbase + 0)
                        q_sum = tl.load(DraftNormStats + q_nbase + 1)
                        q_arg_f = tl.load(DraftNormStats + q_nbase + 3)
                        q_greedy = greedy | (q_arg_f >= 0.0)
                        q_winner = q_arg_f.to(tl.int32)
                        if not q_valid:
                            q_val = tl.where(in_vocab & (global_tok == 0), 1.0, 0.0)
                        elif q_greedy:
                            q_val = tl.where(in_vocab & (global_tok == q_winner), 1.0, 0.0)
                        else:
                            qs = tl.load(DraftScores + q_idx * LOCAL + local_col, mask=in_vocab, other=-float("inf")).to(tl.float32)
                            q_val = tl.where(
                                in_vocab & (qs > -float("inf")) & (qs == qs),
                                tl.math.div_rn(tl.exp(qs - q_origin), q_sum),
                                0.0,
                            )
                    corr = tl.maximum(prefix * p_val - q_val, 0.0)
                    corr = tl.where(in_vocab, corr, 0.0)

                tile_mass = tl.sum(corr, axis=0)
                pos_mask = in_vocab & (corr > 0.0)
                if tile_mass > 0.0:
                    if p_greedy:
                        best_key = tl.full((), 0.0, tl.float32)
                        best_tok_i32 = tl.min(tl.where(pos_mask, global_tok, VOCAB), axis=0)
                        best_tok = best_tok_i32.to(tl.float32)
                    else:
                        draw = base_off + pos
                        gumbel = _philox_gumbel_f32(
                            seed, draw.to(tl.uint32), (draw >> 32).to(tl.uint32),
                            global_tok.to(tl.uint32), tl.full((), 1, tl.uint32),
                        )
                        key = tl.where(pos_mask, tl.log(tl.where(pos_mask, corr, 1.0)) + gumbel, -float("inf"))
                        best_key, best_idx = tl.max(key, axis=0, return_indices=True, return_indices_tie_break_left=True)
                        best_tok = tl.where(best_key > -float("inf"), (vocab_offset + tile * BLOCK + best_idx).to(tl.float32), 0.0)
                else:
                    best_key = tl.full((), -float("inf"), tl.float32)
                    best_tok = tl.full((), 0.0, tl.float32)

                tl.store(Partials + pbase + 0 * BLOCKS, tile_mass)
                tl.store(Partials + pbase + 1 * BLOCKS, best_key)
                tl.store(Partials + pbase + 2 * BLOCKS, best_tok)


@triton.jit
def _correction_records(
    Partials,
    Summary,
    BLOCKS: tl.constexpr,
    PAD: tl.constexpr,
    WORDS: tl.constexpr = 32,
):
    """Compatibility Stage-2 reduction kernel."""
    idx = tl.program_id(0)
    CHUNK: tl.constexpr = 512 if PAD > 512 else PAD
    c_off = tl.arange(0, CHUNK)
    pbase = idx.to(tl.int64) * 3 * BLOCKS
    if BLOCKS <= CHUNK:
        in_t = c_off < BLOCKS
        t_mass = tl.load(Partials + pbase + 0 * BLOCKS + c_off, mask=in_t, other=0.0)
        t_key = tl.load(Partials + pbase + 1 * BLOCKS + c_off, mask=in_t, other=-float("inf"))
        t_tok = tl.load(Partials + pbase + 2 * BLOCKS + c_off, mask=in_t, other=0.0)
        r_mass = tl.sum(t_mass, axis=0)
        r_key, ki = tl.max(t_key, axis=0, return_indices=True, return_indices_tie_break_left=True)
        r_tok = tl.where((r_key == r_key) & (r_key > -float("inf")), tl.sum(tl.where(c_off == ki, t_tok, 0.0), axis=0), 0.0)
    else:
        r_mass = tl.full((), 0.0, tl.float32)
        r_key = tl.full((), -float("inf"), tl.float32)
        r_tok = tl.full((), 0.0, tl.float32)
        for t0 in range(0, BLOCKS, CHUNK):
            t = t0 + c_off
            in_t = t < BLOCKS
            t_mass = tl.load(Partials + pbase + 0 * BLOCKS + t, mask=in_t, other=0.0)
            t_key = tl.load(Partials + pbase + 1 * BLOCKS + t, mask=in_t, other=-float("inf"))
            t_tok = tl.load(Partials + pbase + 2 * BLOCKS + t, mask=in_t, other=0.0)
            r_mass += tl.sum(t_mass, axis=0)
            ck, ki = tl.max(t_key, axis=0, return_indices=True, return_indices_tie_break_left=True)
            ct = tl.sum(tl.where(c_off == ki, t_tok, 0.0), axis=0)
            take = ck > r_key
            r_tok = tl.where(take, ct, r_tok)
            r_key = tl.where(take, ck, r_key)
        r_tok = tl.where((r_key == r_key) & (r_key > -float("inf")), r_tok, 0.0)

    sbase = idx.to(tl.int64) * WORDS
    tl.store(Summary + sbase + 0, r_mass)
    tl.store(Summary + sbase + 1, r_key)
    tl.store(Summary + sbase + 2, r_tok)


@triton.jit
def _complete_block(
    Selected,
    Residual,
    Drafts,
    DraftValid,
    TargetValid,
    TokenLimits,
    Slots,
    Generations,
    LiveRows,
    Generation,
    Status,
    Seeds,
    RngGeneration,
    RngOffset,
    OutTokenIds,
    OutProposed,
    OutAccepted,
    OutOffered,
    OutValid,
    OutRngInc,
    OutSurvival,
    SampleLimits=None,
    WIDTH: tl.constexpr = 1,
    WORLD: tl.constexpr = 1,
    RANK_PAD: tl.constexpr = 1,
    CAPACITY: tl.constexpr = 1,
    BATCH: tl.constexpr = 1,
    VOCAB: tl.constexpr = 256,
    RUNNING: tl.constexpr = 1,
    RESERVATION: tl.constexpr = 4,
    HAS_LIMITS: tl.constexpr = False,
    WORDS: tl.constexpr = 32,
    SURVIVAL: tl.constexpr = 0,
    POSITIONS: tl.constexpr = 1,
    POINT_MASS_PROPOSAL: tl.constexpr = False,
    HAS_INDICES: tl.constexpr = False,
):
    """Compatibility Stage-3 Sun et al. (2024) block verification (fixed constexpr loop bug for CUDA)."""
    row = tl.program_id(0)
    plane: tl.constexpr = WORDS // 4
    ranks = tl.arange(0, RANK_PAD)
    in_r = ranks < WORLD

    is_live, safe = _row_live_state(
        Slots, Generations, LiveRows, Generation, Status, row,
        CAPACITY=CAPACITY, BATCH=BATCH, RUNNING_STATE=RUNNING,
    )

    lim = tl.full((), WIDTH, tl.int32)
    if HAS_LIMITS:
        lim = tl.load(TokenLimits + row)

    lim_valid = (lim >= 1) & (lim <= WIDTH)
    if HAS_INDICES:
        lim_valid = lim_valid & (tl.load(SampleLimits + row) >= lim)
    safe_lim = tl.where(lim_valid, lim, 0)
    offered = tl.maximum(safe_lim - 1, 0)

    dist_ok = is_live & lim_valid
    sel_rbase = (row.to(tl.int64) * WORLD + ranks) * WORDS

    for pos in tl.static_range(WIDTH):
        if pos < safe_lim:
            p_mass = tl.sum(tl.load(Selected + sel_rbase + 2 * plane + pos, mask=in_r, other=0.0), axis=0)
            t_ok = tl.load(TargetValid + row.to(tl.int64) * WIDTH + pos) != 0
            pm_ok = (p_mass == p_mass) & (tl.abs(p_mass - 1.0) <= 1e-3)
            dist_ok = dist_ok & t_ok & pm_ok
        if pos < WIDTH - 1:
            if pos < offered:
                d_tok = tl.load(Drafts + row.to(tl.int64) * (WIDTH - 1) + pos)
                d_ok = (tl.load(DraftValid + row.to(tl.int64) * (WIDTH - 1) + pos) != 0) & (d_tok >= 0) & (d_tok < VOCAB)
                q_mass = tl.sum(tl.load(Selected + sel_rbase + 3 * plane + pos, mask=in_r, other=0.0), axis=0)
                qm_ok = (q_mass == q_mass) & (tl.abs(q_mass - 1.0) <= 1e-3)
                dist_ok = dist_ok & d_ok & qm_ok

    if not dist_ok:
        tl.store(OutValid + row, tl.full((), 0, tl.int1))
        tl.store(OutProposed + row, 0)
        tl.store(OutAccepted + row, 0)
        tl.store(OutOffered + row, 0)
        tl.store(OutRngInc + row, 0)
        for pos in tl.static_range(WIDTH):
            tl.store(OutTokenIds + row.to(tl.int64) * WIDTH + pos, -1)
        if SURVIVAL > 0:
            for s_clr in tl.static_range(SURVIVAL):
                tl.store(OutSurvival + row.to(tl.int64) * SURVIVAL + s_clr, -1.0)
        return

    seed = tl.load(Seeds + safe).to(tl.int64) ^ tl.full((), _TARGET_DOMAIN, tl.int64)
    same_gen = tl.load(RngGeneration + safe) == tl.load(Generations + row)
    base_off = tl.where(same_gen, tl.load(RngOffset + safe).to(tl.uint64), tl.full((), 0, tl.uint64))

    pos_idx = tl.arange(0, POSITIONS)
    prefix_vec = tl.zeros((POSITIONS,), dtype=tl.float32)
    log_prefix = tl.full((), 0.0, tl.float32)
    for s_fwd in tl.static_range(WIDTH - 1):
        if s_fwd < offered:
            p_s = tl.sum(tl.load(Selected + sel_rbase + 0 * plane + s_fwd, mask=in_r, other=0.0), axis=0)
            q_s = tl.sum(tl.load(Selected + sel_rbase + 1 * plane + s_fwd, mask=in_r, other=0.0), axis=0)
            stay_neg_inf = (log_prefix == -float("inf")) | (p_s <= 0.0) | (p_s != p_s) | (q_s != q_s)
            safe_p = tl.where(p_s > 0.0, p_s, 1.0)
            safe_q = tl.where(q_s > 0.0, q_s, 1.0)
            next_log = tl.minimum(log_prefix + tl.log(safe_p) - tl.log(safe_q), 0.0)
            log_prefix = tl.where(stay_neg_inf, -float("inf"), tl.where(q_s <= 0.0, 0.0, next_log))
            pref_s = tl.where(log_prefix > -float("inf"), tl.exp(log_prefix), 0.0)
            prefix_vec = tl.where(pos_idx == s_fwd, pref_s, prefix_vec)

    accepted = tl.full((), 0, tl.int32)
    suffix_survival = tl.full((), 0.0, tl.float32)
    if SURVIVAL > 0:
        for s_init in tl.static_range(SURVIVAL):
            if s_init >= offered:
                tl.store(OutSurvival + row.to(tl.int64) * SURVIVAL + s_init, -1.0)

    for rev in tl.static_range(WIDTH - 1):
        s_rev = (WIDTH - 2) - rev
        if s_rev < offered:
            pref_s = tl.sum(tl.where(pos_idx == s_rev, prefix_vec, 0.0), axis=0)
            if s_rev < offered - 1:
                res_next_base = ((row.to(tl.int64) * WIDTH + (s_rev + 1)) * WORLD + ranks) * WORDS
                weight = tl.sum(tl.load(Residual + res_next_base + 0, mask=in_r, other=0.0), axis=0)
                denom = weight + 1.0 - pref_s
                h_s = tl.where(denom > 0.0, tl.math.div_rn(weight, denom), 1.0)
            else:
                h_s = pref_s
            h_s = tl.minimum(tl.maximum(h_s, 0.0), 1.0)
            suffix_survival = suffix_survival + h_s * (1.0 - suffix_survival)
            if SURVIVAL > 0:
                if s_rev < SURVIVAL:
                    tl.store(OutSurvival + row.to(tl.int64) * SURVIVAL + s_rev, suffix_survival)
            draw = base_off + s_rev
            u_s = _philox_uniform_f32(
                seed, draw.to(tl.uint32), (draw >> 32).to(tl.uint32),
                tl.full((), 0, tl.uint32), tl.full((), 0, tl.uint32),
            )
            if (accepted == 0) & (u_s <= h_s):
                accepted = s_rev + 1

    res_acc_base = ((row.to(tl.int64) * WIDTH + accepted) * WORLD + ranks) * WORDS
    r_keys = tl.load(Residual + res_acc_base + 1, mask=in_r, other=-float("inf"))
    r_toks = tl.load(Residual + res_acc_base + 2, mask=in_r, other=0.0)
    best_key = tl.max(r_keys, axis=0)
    has_res = (best_key == best_key) & (best_key > -float("inf"))
    tie_tok = tl.where(in_r & (r_keys == best_key), r_toks, float("inf"))
    res_tok = tl.where(has_res, tl.min(tie_tok, axis=0).to(tl.int64), 0)

    if not has_res:
        tl.store(OutValid + row, tl.full((), 0, tl.int1))
        tl.store(OutProposed + row, 0)
        tl.store(OutAccepted + row, 0)
        tl.store(OutOffered + row, 0)
        tl.store(OutRngInc + row, 0)
        for pos in tl.static_range(WIDTH):
            tl.store(OutTokenIds + row.to(tl.int64) * WIDTH + pos, -1)
        if SURVIVAL > 0:
            for s_fail in tl.static_range(SURVIVAL):
                tl.store(OutSurvival + row.to(tl.int64) * SURVIVAL + s_fail, -1.0)
        return

    for pos in tl.static_range(WIDTH):
        if pos < accepted:
            tok = tl.load(Drafts + row.to(tl.int64) * (WIDTH - 1) + pos)
        elif pos == accepted:
            tok = res_tok
        else:
            tok = tl.full((), -1, tl.int64)
        tl.store(OutTokenIds + row.to(tl.int64) * WIDTH + pos, tok)

    tl.store(OutValid + row, tl.full((), 1, tl.int1))
    tl.store(OutProposed + row, accepted + 1)
    tl.store(OutAccepted + row, accepted)
    tl.store(OutOffered + row, offered)
    tl.store(OutRngInc + row, RESERVATION)


# ---------------------------------------------------------------------------
# SM120 Roofline Single-Channel (B, summary_words) Block Verification Kernels
# ---------------------------------------------------------------------------


@triton.jit
def _verify_stage1_selected_kernel(
    Offset,
    TargetProbs,
    DraftProbs,
    Drafts,
    TargetTileMasses,
    DraftTileMasses,
    TargetNormStats,
    DraftNormStats,
    TargetValid,
    DraftValid,
    MassPartials,
    Params,
    Slots,
    SelectedSummary,
    TokenLimits,
    SampleIndices,
    SampleLimits,
    LOCAL: tl.constexpr,
    VOCAB: tl.constexpr,
    WIDTH: tl.constexpr,
    CAPACITY: tl.constexpr,
    PARAMETERS: tl.constexpr,
    WORDS: tl.constexpr,
    PLANE: tl.constexpr,
    MASS_BLOCKS: tl.constexpr,
    MASS_CHUNK: tl.constexpr,
    HAS_LIMITS: tl.constexpr,
    HAS_INDICES: tl.constexpr,
    TARGET_DEFERRED: tl.constexpr,
    DRAFT_DEFERRED: tl.constexpr,
    TARGET_PRECOMPUTED: tl.constexpr,
    DRAFT_PRECOMPUTED: tl.constexpr,
    POINT_MASS: tl.constexpr,
    PACKED_ROWS: tl.constexpr = 0,
):
    """Stage 1: Build (B, words) 4-plane summary [p_sel, q_sel, M_p, M_q] parallelized across (row, pos)."""
    pid1 = tl.program_id(0)
    row = pid1 // WIDTH
    pos = pid1 % WIDTH
    vocab_offset = tl.load(Offset).to(tl.int32)
    shard_end = tl.minimum(VOCAB, vocab_offset + LOCAL)

    lim = tl.load(TokenLimits + row) if HAS_LIMITS else WIDTH
    eff_L = tl.minimum(tl.maximum(lim, 0), WIDTH)
    if HAS_INDICES:
        s_lim = tl.load(SampleLimits + row)
        eff_L = tl.minimum(eff_L, tl.maximum(s_lim, 0))
    eff_K = tl.maximum(eff_L - 1, 0)

    out_base = row.to(tl.int64) * WORDS
    c_off = tl.arange(0, MASS_CHUNK)

    p_sel = tl.full((), 0.0, tl.float32)
    q_sel = tl.full((), 0.0, tl.float32)
    m_p = tl.full((), 0.0, tl.float32)
    m_q = tl.full((), 0.0, tl.float32)

    if pos < eff_L:
        logical_p = pid1.to(tl.int64)
        phys_ok = tl.full((), 1, tl.int1)
        phys_row = logical_p
        if HAS_INDICES:
            raw_phys = tl.load(SampleIndices + logical_p).to(tl.int64)
            phys_ok = raw_phys >= 0
            if PACKED_ROWS > 0:
                phys_ok = phys_ok & (raw_phys < PACKED_ROWS)
            phys_row = tl.where(phys_ok, raw_phys, 0)

        if phys_ok:
            if TARGET_DEFERRED:
                m_p = tl.load(TargetNormStats + logical_p * 4 + 2)
            elif TARGET_PRECOMPUTED:
                for tb in range(0, MASS_BLOCKS, MASS_CHUNK):
                    t = tb + c_off
                    m_p += tl.sum(tl.load(TargetTileMasses + logical_p * MASS_BLOCKS + t, mask=t < MASS_BLOCKS, other=0.0), axis=0)
            else:
                for tb in range(0, MASS_BLOCKS, MASS_CHUNK):
                    t = tb + c_off
                    m_p += tl.sum(tl.load(MassPartials + logical_p * 3 * MASS_BLOCKS + t, mask=t < MASS_BLOCKS, other=0.0), axis=0)

        if WIDTH > 1:
            if pos < eff_K:
                draft_pos = row.to(tl.int64) * (WIDTH - 1) + pos
                d_tok = tl.load(Drafts + draft_pos).to(tl.int32)
                d_in_shard = (d_tok >= 0) & (d_tok < VOCAB) & (d_tok >= vocab_offset) & (d_tok < shard_end)
                d_local = tl.where(d_in_shard, d_tok - vocab_offset, 0)

                if phys_ok & d_in_shard:
                    if TARGET_DEFERRED:
                        tv = tl.load(TargetValid + logical_p) != 0
                        if tv:
                            p_m = tl.load(TargetNormStats + logical_p * 4 + 0)
                            p_Z = tl.load(TargetNormStats + logical_p * 4 + 1)
                            p_arg = tl.load(TargetNormStats + logical_p * 4 + 3)
                            if p_arg >= 0.0:
                                p_sel = tl.where(d_tok == p_arg.to(tl.int32), 1.0, 0.0)
                            else:
                                sc = tl.load(TargetProbs + phys_row * LOCAL + d_local)
                                p_sel = tl.where(
                                    (sc > -float("inf")) & (sc == sc) & (p_Z > 0.0),
                                    tl.math.div_rn(tl.exp(sc - p_m), tl.where(p_Z > 0.0, p_Z, 1.0)),
                                    0.0,
                                )
                    else:
                        p_sel = tl.load(TargetProbs + phys_row * LOCAL + d_local)

                if POINT_MASS:
                    q_sel = tl.where(d_in_shard, 1.0, 0.0)
                    m_q = tl.where(d_in_shard, 1.0, 0.0)
                elif DRAFT_DEFERRED:
                    m_q = tl.load(DraftNormStats + draft_pos * 4 + 2)
                    if d_in_shard:
                        dv = tl.load(DraftValid + draft_pos) != 0
                        if dv:
                            q_m = tl.load(DraftNormStats + draft_pos * 4 + 0)
                            q_Z = tl.load(DraftNormStats + draft_pos * 4 + 1)
                            q_arg = tl.load(DraftNormStats + draft_pos * 4 + 3)
                            if q_arg >= 0.0:
                                q_sel = tl.where(d_tok == q_arg.to(tl.int32), 1.0, 0.0)
                            else:
                                sc_q = tl.load(DraftProbs + draft_pos * LOCAL + d_local)
                                q_sel = tl.where(
                                    (sc_q > -float("inf")) & (sc_q == sc_q) & (q_Z > 0.0),
                                    tl.math.div_rn(tl.exp(sc_q - q_m), tl.where(q_Z > 0.0, q_Z, 1.0)),
                                    0.0,
                                )
                else:
                    if d_in_shard:
                        q_sel = tl.load(DraftProbs + draft_pos * LOCAL + d_local)
                    if DRAFT_PRECOMPUTED:
                        for tb in range(0, MASS_BLOCKS, MASS_CHUNK):
                            t = tb + c_off
                            m_q += tl.sum(tl.load(DraftTileMasses + draft_pos * MASS_BLOCKS + t, mask=t < MASS_BLOCKS, other=0.0), axis=0)
                    else:
                        for tb in range(0, MASS_BLOCKS, MASS_CHUNK):
                            t = tb + c_off
                            m_q += tl.sum(tl.load(MassPartials + (logical_p * 3 + 1) * MASS_BLOCKS + t, mask=t < MASS_BLOCKS, other=0.0), axis=0)

    tl.store(SelectedSummary + out_base + 0 * PLANE + pos, p_sel)
    tl.store(SelectedSummary + out_base + 1 * PLANE + pos, q_sel)
    tl.store(SelectedSummary + out_base + 2 * PLANE + pos, m_p)
    tl.store(SelectedSummary + out_base + 3 * PLANE + pos, m_q)

    if pos == 0 and WIDTH < PLANE:
        tail = tl.arange(0, PLANE)
        t_mask = (tail >= WIDTH) & (tail < PLANE)
        tl.store(SelectedSummary + out_base + 0 * PLANE + tail, 0.0, mask=t_mask)
        tl.store(SelectedSummary + out_base + 1 * PLANE + tail, 0.0, mask=t_mask)
        tl.store(SelectedSummary + out_base + 2 * PLANE + tail, 0.0, mask=t_mask)
        tl.store(SelectedSummary + out_base + 3 * PLANE + tail, 0.0, mask=t_mask)


@triton.jit
def _verify_stage2_prefix_ratios_kernel(
    SelectedGathered,
    RowRho,
    LiveRows,
    BATCH: tl.constexpr,
    WIDTH: tl.constexpr,
    WORLD: tl.constexpr,
    RANK_PAD: tl.constexpr,
    WORDS: tl.constexpr,
    PLANE: tl.constexpr,
):
    """Precompute sticky log-domain clamped prefix ratios rho[row, pos] once per row after Exchange #1."""
    row = tl.program_id(0)
    live_rows = tl.load(LiveRows)
    row_live = (live_rows >= 0) & (live_rows <= BATCH) & (row < live_rows)
    out_base = row.to(tl.int64) * WIDTH
    if not row_live:
        return
    tl.store(RowRho + out_base + 0, 1.0)
    log_rho = tl.full((), 0.0, tl.float32)
    for k in tl.static_range(WIDTH - 1):
        if WORLD == 1:
            sel_base = row.to(tl.int64) * WORDS
            p_k = tl.load(SelectedGathered + sel_base + k)
            q_k = tl.load(SelectedGathered + sel_base + PLANE + k)
        else:
            ranks = tl.arange(0, RANK_PAD)
            in_w = ranks < WORLD
            sel_base = (row.to(tl.int64) * WORLD + ranks) * WORDS
            p_k = tl.sum(tl.load(SelectedGathered + sel_base + k, mask=in_w, other=0.0), axis=0)
            q_k = tl.sum(tl.load(SelectedGathered + sel_base + PLANE + k, mask=in_w, other=0.0), axis=0)
        stay_neg_inf = (log_rho == -float("inf")) | (p_k <= 0.0) | (p_k != p_k) | (q_k != q_k)
        safe_p = tl.where(p_k > 0.0, p_k, 1.0)
        safe_q = tl.where(q_k > 0.0, q_k, 1.0)
        next_log = tl.minimum(log_rho + tl.log(safe_p) - tl.log(safe_q), 0.0)
        log_rho = tl.where(stay_neg_inf, -float("inf"), tl.where(q_k <= 0.0, 0.0, next_log))
        rho = tl.where(log_rho == -float("inf"), 0.0, tl.exp(log_rho))
        tl.store(RowRho + out_base + (k + 1), rho)


@triton.jit
def _store_verify_stage2_summary(
    ResidualSummary,
    row,
    pos,
    m_sum,
    z_best,
    tok_best,
    bad_any,
    WIDTH: tl.constexpr,
    WORDS: tl.constexpr,
    PLANE: tl.constexpr,
):
    """Store one (row, pos) 4-plane residual summary entry and clear unused tail slots."""
    s_base = row.to(tl.int64) * WORDS
    tl.store(ResidualSummary + s_base + 0 * PLANE + pos, m_sum)
    tl.store(ResidualSummary + s_base + 1 * PLANE + pos, z_best)
    tl.store(ResidualSummary + s_base + 2 * PLANE + pos, tok_best.to(tl.float32, bitcast=True))
    tl.store(ResidualSummary + s_base + 3 * PLANE + pos, bad_any)

    if WIDTH < PLANE:
        if pos == 0:
            tail = tl.arange(0, PLANE)
            t_mask = (tail >= WIDTH) & (tail < PLANE)
            tl.store(ResidualSummary + s_base + 0 * PLANE + tail, 0.0, mask=t_mask)
            tl.store(ResidualSummary + s_base + 1 * PLANE + tail, -float("inf"), mask=t_mask)
            tl.store(ResidualSummary + s_base + 2 * PLANE + tail, 0.0, mask=t_mask)
            tl.store(ResidualSummary + s_base + 3 * PLANE + tail, 0.0, mask=t_mask)


@triton.jit
def _reduce_verify_stage2_partials(
    ResPartials,
    ResidualSummary,
    pid1,
    WIDTH: tl.constexpr,
    WORDS: tl.constexpr,
    PLANE: tl.constexpr,
    BLOCKS: tl.constexpr,
    RED_CHUNK: tl.constexpr,
    COHERENT: tl.constexpr = False,
):
    """Reduce Stage-2 tile partials into compact (B, words) 4-plane summary [m_res, z_max, c_tok, bad_pq]."""
    row = pid1 // WIDTH
    pos = pid1 % WIDTH
    p_base = pid1.to(tl.int64) * 4 * BLOCKS

    m_sum = tl.full((), 0.0, tl.float32)
    z_best = tl.full((), -float("inf"), tl.float32)
    tok_best = tl.full((), 0, tl.int32)
    bad_any = tl.full((), 0.0, tl.float32)

    c_off = tl.arange(0, RED_CHUNK)
    for t_base in range(0, BLOCKS, RED_CHUNK):
        t = t_base + c_off
        tm = t < BLOCKS
        if COHERENT:
            m_c = tl.load(ResPartials + p_base + 0 * BLOCKS + t, mask=tm, other=0.0, cache_modifier=".cg")
            z_c = tl.load(ResPartials + p_base + 1 * BLOCKS + t, mask=tm, other=-float("inf"), cache_modifier=".cg")
            tk_c = tl.load(ResPartials + p_base + 2 * BLOCKS + t, mask=tm, other=0.0, cache_modifier=".cg").to(
                tl.int32, bitcast=True
            )
            b_c = tl.load(ResPartials + p_base + 3 * BLOCKS + t, mask=tm, other=0.0, cache_modifier=".cg")
        else:
            m_c = tl.load(ResPartials + p_base + 0 * BLOCKS + t, mask=tm, other=0.0)
            z_c = tl.load(ResPartials + p_base + 1 * BLOCKS + t, mask=tm, other=-float("inf"))
            tk_c = tl.load(ResPartials + p_base + 2 * BLOCKS + t, mask=tm, other=0.0).to(tl.int32, bitcast=True)
            b_c = tl.load(ResPartials + p_base + 3 * BLOCKS + t, mask=tm, other=0.0)
        m_sum += tl.sum(m_c, axis=0)
        bad_any = tl.where(tl.sum(b_c, axis=0) > 0.0, 1.0, bad_any)
        z_cm, z_idx = tl.max(z_c, axis=0, return_indices=True, return_indices_tie_break_left=True)
        tk_cm = tl.sum(tl.where(c_off == z_idx, tk_c, 0), axis=0)
        take = z_cm > z_best
        tok_best = tl.where(take, tk_cm, tok_best)
        z_best = tl.where(take, z_cm, z_best)

    tok_best = tl.where(z_best > -float("inf"), tok_best, 0)
    _store_verify_stage2_summary(
        ResidualSummary,
        row,
        pos,
        m_sum,
        z_best,
        tok_best,
        bad_any,
        WIDTH=WIDTH,
        WORDS=WORDS,
        PLANE=PLANE,
    )


@triton.jit
def _verify_stage2_residual_tiles_kernel(
    Offset,
    TargetProbs,
    DraftProbs,
    Drafts,
    TargetNormStats,
    DraftNormStats,
    SelectedGathered,
    RowRho,
    ResPartials,
    Seeds,
    RngGen,
    RngOff,
    Slots,
    Generations,
    LiveRows,
    TokenLimits,
    SampleIndices,
    SampleLimits,
    ResidualSummary=None,
    ArrivalCounts=None,
    LOCAL: tl.constexpr = 256,
    VOCAB: tl.constexpr = 256,
    BATCH: tl.constexpr = 1,
    WIDTH: tl.constexpr = 1,
    WORLD: tl.constexpr = 1,
    RANK_PAD: tl.constexpr = 1,
    CAPACITY: tl.constexpr = 1,
    WORDS: tl.constexpr = 32,
    PLANE: tl.constexpr = 8,
    BLOCKS: tl.constexpr = 1,
    BLOCK: tl.constexpr = 256,
    HAS_LIMITS: tl.constexpr = False,
    HAS_INDICES: tl.constexpr = False,
    TARGET_DEFERRED: tl.constexpr = False,
    DRAFT_DEFERRED: tl.constexpr = False,
    POINT_MASS: tl.constexpr = False,
    USE_PRE_RHO: tl.constexpr = False,
    PACKED_ROWS: tl.constexpr = 0,
    FUSE_SUMMARY: tl.constexpr = False,
    RED_CHUNK: tl.constexpr = 128,
    EMIT_GPU_FENCE: tl.constexpr = True,
):
    """Stage 2: 1D residual sweep with O(1) greedy fast path, Philox Gumbel-Max, and optional fused summary reduction."""
    tile = tl.program_id(0)
    pid1 = tl.program_id(1)
    row = pid1 // WIDTH
    pos = pid1 % WIDTH

    out_base = pid1.to(tl.int64) * 4 * BLOCKS + tile
    live_rows = tl.load(LiveRows)
    if (live_rows < 0) | (live_rows > BATCH) | (row >= live_rows):
        if FUSE_SUMMARY:
            if tile == 0:
                _store_verify_stage2_summary(
                    ResidualSummary,
                    row,
                    pos,
                    tl.full((), 0.0, tl.float32),
                    tl.full((), -float("inf"), tl.float32),
                    tl.full((), 0, tl.int32),
                    tl.full((), 0.0, tl.float32),
                    WIDTH=WIDTH,
                    WORDS=WORDS,
                    PLANE=PLANE,
                )
            return
        tl.store(ResPartials + out_base + 0 * BLOCKS, 0.0)
        tl.store(ResPartials + out_base + 1 * BLOCKS, -float("inf"))
        tl.store(ResPartials + out_base + 2 * BLOCKS, tl.full((), 0, tl.int32).to(tl.float32, bitcast=True))
        tl.store(ResPartials + out_base + 3 * BLOCKS, 0.0)
        return

    lim = tl.load(TokenLimits + row) if HAS_LIMITS else WIDTH
    eff_L = tl.minimum(tl.maximum(lim, 0), WIDTH)
    if HAS_INDICES:
        s_lim = tl.load(SampleLimits + row)
        eff_L = tl.minimum(eff_L, tl.maximum(s_lim, 0))
    eff_K = tl.maximum(eff_L - 1, 0)

    if pos >= eff_L:
        if FUSE_SUMMARY:
            if tile == 0:
                _store_verify_stage2_summary(
                    ResidualSummary,
                    row,
                    pos,
                    tl.full((), 0.0, tl.float32),
                    tl.full((), -float("inf"), tl.float32),
                    tl.full((), 0, tl.int32),
                    tl.full((), 0.0, tl.float32),
                    WIDTH=WIDTH,
                    WORDS=WORDS,
                    PLANE=PLANE,
                )
            return
        tl.store(ResPartials + out_base + 0 * BLOCKS, 0.0)
        tl.store(ResPartials + out_base + 1 * BLOCKS, -float("inf"))
        tl.store(ResPartials + out_base + 2 * BLOCKS, tl.full((), 0, tl.int32).to(tl.float32, bitcast=True))
        tl.store(ResPartials + out_base + 3 * BLOCKS, 0.0)
        return

    phys_row = pid1.to(tl.int64)
    if HAS_INDICES:
        raw_phys = tl.load(SampleIndices + pid1).to(tl.int64)
        bad_phys = raw_phys < 0
        if PACKED_ROWS > 0:
            bad_phys = bad_phys | (raw_phys >= PACKED_ROWS)
        if bad_phys:
            if FUSE_SUMMARY:
                if tile == 0:
                    _store_verify_stage2_summary(
                        ResidualSummary,
                        row,
                        pos,
                        tl.full((), 0.0, tl.float32),
                        tl.full((), -float("inf"), tl.float32),
                        tl.full((), 0, tl.int32),
                        tl.full((), 1.0, tl.float32),
                        WIDTH=WIDTH,
                        WORDS=WORDS,
                        PLANE=PLANE,
                    )
                return
            tl.store(ResPartials + out_base + 0 * BLOCKS, 0.0)
            tl.store(ResPartials + out_base + 1 * BLOCKS, -float("inf"))
            tl.store(ResPartials + out_base + 2 * BLOCKS, tl.full((), 0, tl.int32).to(tl.float32, bitcast=True))
            tl.store(ResPartials + out_base + 3 * BLOCKS, 1.0)
            return
        phys_row = raw_phys

    is_draft_pos = (WIDTH > 1) & (pos < eff_K)
    rho = tl.full((), 1.0, tl.float32)
    if WIDTH > 1:
        if pos < eff_K:
            if USE_PRE_RHO:
                rho = tl.load(RowRho + pid1)
            else:
                log_rho = tl.full((), 0.0, tl.float32)
                for k in tl.static_range(WIDTH - 1):
                    if k < pos:
                        if WORLD == 1:
                            sel_base = row.to(tl.int64) * WORDS
                            p_k = tl.load(SelectedGathered + sel_base + k)
                            q_k = tl.load(SelectedGathered + sel_base + PLANE + k)
                        else:
                            ranks = tl.arange(0, RANK_PAD)
                            in_w = ranks < WORLD
                            sel_base = (row.to(tl.int64) * WORLD + ranks) * WORDS
                            p_k = tl.sum(tl.load(SelectedGathered + sel_base + k, mask=in_w, other=0.0), axis=0)
                            q_k = tl.sum(tl.load(SelectedGathered + sel_base + PLANE + k, mask=in_w, other=0.0), axis=0)
                        stay_neg_inf = (log_rho == -float("inf")) | (p_k <= 0.0) | (p_k != p_k) | (q_k != q_k)
                        safe_p = tl.where(p_k > 0.0, p_k, 1.0)
                        safe_q = tl.where(q_k > 0.0, q_k, 1.0)
                        next_log = tl.minimum(log_rho + tl.log(safe_p) - tl.log(safe_q), 0.0)
                        log_rho = tl.where(stay_neg_inf, -float("inf"), tl.where(q_k <= 0.0, 0.0, next_log))
                rho = tl.where(log_rho == -float("inf"), 0.0, tl.exp(log_rho))

    vocab_offset = tl.load(Offset).to(tl.int32)

    p_m = tl.full((), 0.0, tl.float32)
    p_Z = tl.full((), 1.0, tl.float32)
    p_arg = tl.full((), -1.0, tl.float32)
    q_m = tl.full((), 0.0, tl.float32)
    q_Z = tl.full((), 1.0, tl.float32)
    q_arg = tl.full((), -1.0, tl.float32)
    d_tok = tl.full((), 0, tl.int32)
    if TARGET_DEFERRED:
        ns_p_base = pid1.to(tl.int64) * 4
        p_m = tl.load(TargetNormStats + ns_p_base + 0)
        p_Z = tl.load(TargetNormStats + ns_p_base + 1)
        p_arg = tl.load(TargetNormStats + ns_p_base + 3)
    if WIDTH > 1:
        if pos < eff_K:
            draft_pos = row.to(tl.int64) * (WIDTH - 1) + pos
            if POINT_MASS:
                d_tok = tl.load(Drafts + draft_pos).to(tl.int32)
            elif DRAFT_DEFERRED:
                ns_q_base = draft_pos * 4
                q_m = tl.load(DraftNormStats + ns_q_base + 0)
                q_Z = tl.load(DraftNormStats + ns_q_base + 1)
                q_arg = tl.load(DraftNormStats + ns_q_base + 3)

    if TARGET_DEFERRED:
        if POINT_MASS:
            q_is_scalar = tl.full((), 1, tl.int1)
        elif DRAFT_DEFERRED:
            q_is_scalar = q_arg >= 0.0
        else:
            q_is_scalar = tl.full((), 0, tl.int1)
        use_greedy_fastpath = (p_arg >= 0.0) & ((~is_draft_pos) | q_is_scalar)
    else:
        use_greedy_fastpath = tl.full((), 0, tl.int1)

    m_tile = tl.full((), 0.0, tl.float32)
    z_tile = tl.full((), -float("inf"), tl.float32)
    tok_tile = tl.full((), 0, tl.int32)
    bad_tile = tl.full((), 0, tl.int1)

    if use_greedy_fastpath:
        p_tok = p_arg.to(tl.int32)
        bad_p_scalar = p_m != p_m
        if WIDTH > 1:
            if pos < eff_K:
                if POINT_MASS:
                    q_tok_fast = d_tok
                    bad_q_scalar = tl.full((), 0, tl.int1)
                else:
                    q_tok_fast = q_arg.to(tl.int32)
                    bad_q_scalar = q_m != q_m
                res_scalar = tl.maximum(rho - tl.where(p_tok == q_tok_fast, 1.0, 0.0), 0.0)
                bad_tile = bad_p_scalar | bad_q_scalar
            else:
                res_scalar = tl.full((), 1.0, tl.float32)
                bad_tile = bad_p_scalar
        else:
            res_scalar = tl.full((), 1.0, tl.float32)
            bad_tile = bad_p_scalar

        tile_start = vocab_offset + tile * BLOCK
        tile_end = tl.minimum(vocab_offset + tl.minimum((tile + 1) * BLOCK, LOCAL), VOCAB)
        has_res = (p_tok >= tile_start) & (p_tok < tile_end) & (res_scalar > 0.0) & (res_scalar < float("inf"))
        if has_res:
            m_tile = res_scalar
            slot = tl.load(Slots + row).to(tl.int64)
            safe = tl.minimum(tl.maximum(slot, 0), CAPACITY - 1)
            seed = tl.load(Seeds + safe).to(tl.int64) ^ tl.full((), _TARGET_DOMAIN, tl.int64)
            base_off = tl.where(tl.load(RngGen + safe) == tl.load(Generations + row), tl.load(RngOff + safe), 0).to(
                tl.uint64
            )
            draw = base_off + pos
            g_scalar = _philox_gumbel_f32(
                seed,
                draw.to(tl.uint32),
                (draw >> 32).to(tl.uint32),
                p_tok.to(tl.uint32),
                tl.full((), 1, tl.uint32),
            )
            z_tile = tl.log(res_scalar) + g_scalar
            tok_tile = tl.where(z_tile > -float("inf"), p_tok, 0)
    else:
        local_id = tile * BLOCK + tl.arange(0, BLOCK)
        global_id = vocab_offset + local_id
        in_vocab = (local_id < LOCAL) & (global_id < VOCAB)

        log_p_Z = tl.full((), 0.0, tl.float32)
        sc_p = tl.zeros((BLOCK,), dtype=tl.float32)
        if TARGET_DEFERRED:
            if p_arg >= 0.0:
                p_v = tl.where(in_vocab & (global_id == p_arg.to(tl.int32)), 1.0, 0.0)
                bad_p_scalar = p_m != p_m
                bad_vec = tl.zeros((BLOCK,), dtype=tl.int32) != 0
            else:
                sc_p = tl.load(TargetProbs + phys_row * LOCAL + local_id, mask=in_vocab, other=-float("inf")).to(
                    tl.float32
                )
                p_Z_safe = tl.where(p_Z > 0.0, p_Z, 1.0)
                inv_p_Z = tl.math.div_rn(1.0, p_Z_safe)
                log_p_Z = tl.log(p_Z_safe)
                p_v = tl.where(in_vocab & (sc_p > -float("inf")), tl.exp(sc_p - p_m) * inv_p_Z, 0.0)
                bad_p_scalar = (
                    (p_m != p_m)
                    | (tl.abs(p_m) == float("inf"))
                    | (p_Z != p_Z)
                    | (p_Z <= 0.0)
                    | (p_Z == float("inf"))
                )
                bad_vec = in_vocab & ((sc_p != sc_p) | (p_v != p_v) | (p_v == float("inf")))
        else:
            p_v = tl.load(TargetProbs + phys_row * LOCAL + local_id, mask=in_vocab, other=0.0).to(tl.float32)
            bad_p_scalar = tl.full((), 0, tl.int1)
            bad_vec = in_vocab & ((p_v != p_v) | (p_v < 0.0) | (p_v == float("inf")))

        if WIDTH > 1:
            if pos < eff_K:
                draft_pos = row.to(tl.int64) * (WIDTH - 1) + pos
                if POINT_MASS:
                    q_v = tl.where(in_vocab & (global_id == d_tok), 1.0, 0.0)
                    bad_q_scalar = tl.full((), 0, tl.int1)
                elif DRAFT_DEFERRED:
                    if q_arg >= 0.0:
                        q_v = tl.where(in_vocab & (global_id == q_arg.to(tl.int32)), 1.0, 0.0)
                        bad_q_scalar = q_m != q_m
                    else:
                        sc_q = tl.load(
                            DraftProbs + draft_pos * LOCAL + local_id, mask=in_vocab, other=-float("inf")
                        ).to(tl.float32)
                        q_Z_safe = tl.where(q_Z > 0.0, q_Z, 1.0)
                        inv_q_Z = tl.math.div_rn(1.0, q_Z_safe)
                        q_v = tl.where(in_vocab & (sc_q > -float("inf")), tl.exp(sc_q - q_m) * inv_q_Z, 0.0)
                        bad_q_scalar = (
                            (q_m != q_m)
                            | (tl.abs(q_m) == float("inf"))
                            | (q_Z != q_Z)
                            | (q_Z <= 0.0)
                            | (q_Z == float("inf"))
                        )
                        bad_vec = bad_vec | (in_vocab & ((sc_q != sc_q) | (q_v != q_v) | (q_v == float("inf"))))
                else:
                    q_v = tl.load(DraftProbs + draft_pos * LOCAL + local_id, mask=in_vocab, other=0.0).to(tl.float32)
                    bad_q_scalar = tl.full((), 0, tl.int1)
                    bad_vec = bad_vec | (in_vocab & ((q_v != q_v) | (q_v < 0.0) | (q_v == float("inf"))))
                res_raw = tl.maximum(rho * p_v - q_v, 0.0)
                bad_tile = bad_p_scalar | bad_q_scalar | (tl.max(bad_vec.to(tl.int32), axis=0) != 0)
            else:
                res_raw = p_v
                bad_tile = bad_p_scalar | (tl.max(bad_vec.to(tl.int32), axis=0) != 0)
        else:
            res_raw = p_v
            bad_tile = bad_p_scalar | (tl.max(bad_vec.to(tl.int32), axis=0) != 0)

        res_w = tl.where(in_vocab & (res_raw > 0.0) & (res_raw < float("inf")), res_raw, 0.0)
        m_tile = tl.sum(res_w, axis=0)

        if m_tile > 0.0:
            slot = tl.load(Slots + row).to(tl.int64)
            safe = tl.minimum(tl.maximum(slot, 0), CAPACITY - 1)
            seed = tl.load(Seeds + safe).to(tl.int64) ^ tl.full((), _TARGET_DOMAIN, tl.int64)
            base_off = tl.where(tl.load(RngGen + safe) == tl.load(Generations + row), tl.load(RngOff + safe), 0).to(
                tl.uint64
            )
            draw = base_off + pos
            g = _philox_gumbel_f32(
                seed,
                draw.to(tl.uint32),
                (draw >> 32).to(tl.uint32),
                global_id.to(tl.uint32),
                tl.full((), 1, tl.uint32),
            )
            pos_mask = in_vocab & (res_w > 0.0)
            if TARGET_DEFERRED:
                if (not is_draft_pos) & (p_arg < 0.0):
                    log_res = (sc_p - p_m) - log_p_Z
                else:
                    log_res = tl.log(tl.where(pos_mask, res_w, 1.0))
            else:
                log_res = tl.log(tl.where(pos_mask, res_w, 1.0))
            z_vec = tl.where(pos_mask, log_res + g, -float("inf"))
            z_tile, z_idx = tl.max(z_vec, axis=0, return_indices=True, return_indices_tie_break_left=True)
            tok_tile = tl.where(z_tile > -float("inf"), vocab_offset + tile * BLOCK + z_idx, 0)

    bad_f = tl.where(bad_tile, 1.0, 0.0)
    if FUSE_SUMMARY and BLOCKS == 1:
        _store_verify_stage2_summary(
            ResidualSummary,
            row,
            pos,
            m_tile,
            z_tile,
            tl.where(z_tile > -float("inf"), tok_tile, 0),
            bad_f,
            WIDTH=WIDTH,
            WORDS=WORDS,
            PLANE=PLANE,
        )
        return

    tl.store(ResPartials + out_base + 0 * BLOCKS, m_tile)
    tl.store(ResPartials + out_base + 1 * BLOCKS, z_tile)
    tl.store(ResPartials + out_base + 2 * BLOCKS, tok_tile.to(tl.float32, bitcast=True))
    tl.store(ResPartials + out_base + 3 * BLOCKS, bad_f)

    if FUSE_SUMMARY:
        _gpu_release_fence(EMIT_GPU_FENCE)
        if EMIT_GPU_FENCE:
            arrived = tl.atomic_add(ArrivalCounts + pid1, 1, sem="acq_rel", scope="gpu") + 1
        else:
            arrived = tl.atomic_add(ArrivalCounts + pid1, 1) + 1
        if arrived == BLOCKS:
            _gpu_acquire_fence(EMIT_GPU_FENCE)
            _reduce_verify_stage2_partials(
                ResPartials,
                ResidualSummary,
                pid1,
                WIDTH=WIDTH,
                WORDS=WORDS,
                PLANE=PLANE,
                BLOCKS=BLOCKS,
                RED_CHUNK=RED_CHUNK,
                COHERENT=EMIT_GPU_FENCE,
            )
            if EMIT_GPU_FENCE:
                tl.debug_barrier()
                tl.atomic_xchg(ArrivalCounts + pid1, 0, sem="release", scope="gpu")
            else:
                tl.store(ArrivalCounts + pid1, 0)


@triton.jit
def _verify_stage2_reduce_kernel(
    ResPartials,
    ResidualSummary,
    WIDTH: tl.constexpr,
    WORDS: tl.constexpr,
    PLANE: tl.constexpr,
    BLOCKS: tl.constexpr,
    RED_CHUNK: tl.constexpr,
):
    """Reduce Stage-2 tile partials into compact (B, words) 4-plane summary [m_res, z_max, c_tok, bad_pq]."""
    pid1 = tl.program_id(0)
    _reduce_verify_stage2_partials(
        ResPartials,
        ResidualSummary,
        pid1,
        WIDTH=WIDTH,
        WORDS=WORDS,
        PLANE=PLANE,
        BLOCKS=BLOCKS,
        RED_CHUNK=RED_CHUNK,
        COHERENT=False,
    )


@triton.jit
def _verify_stage3_complete_kernel(
    SelectedGathered,
    ResidualGathered,
    Drafts,
    DraftValid,
    TargetValid,
    TokenLimits,
    SampleIndices,
    SampleLimits,
    Slots,
    Generations,
    LiveRows,
    Generation,
    Status,
    Seeds,
    RngGen,
    RngOff,
    OutTokens,
    OutProposed,
    OutAccepted,
    OutOffered,
    OutValid,
    OutRngInc,
    OutSurvival,
    WIDTH: tl.constexpr,
    POS_PAD: tl.constexpr,
    WORLD: tl.constexpr,
    RANK_PAD: tl.constexpr,
    CAPACITY: tl.constexpr,
    BATCH: tl.constexpr,
    VOCAB: tl.constexpr,
    RUNNING_STATE: tl.constexpr,
    WORDS: tl.constexpr,
    PLANE: tl.constexpr,
    RESERVATION: tl.constexpr,
    SURVIVAL: tl.constexpr,
    HAS_LIMITS: tl.constexpr,
    HAS_INDICES: tl.constexpr,
    PACKED_ROWS: tl.constexpr = 0,
):
    """Stage 3: Exact Sun et al. (2024) Algorithm 1 backward block acceptance from compact (B, W*words) exchanges."""
    row = tl.program_id(0)
    ranks = tl.arange(0, RANK_PAD)
    in_w = ranks < WORLD

    live, safe = _row_live_state(
        Slots, Generations, LiveRows, Generation, Status, row,
        CAPACITY=CAPACITY, BATCH=BATCH, RUNNING_STATE=RUNNING_STATE,
    )
    lim_raw = tl.load(TokenLimits + row) if HAS_LIMITS else WIDTH
    lim_ok = (lim_raw >= 1) & (lim_raw <= WIDTH)
    if HAS_INDICES:
        s_lim = tl.load(SampleLimits + row)
        lim_ok = lim_ok & (s_lim >= lim_raw)
    L = tl.where(lim_ok, lim_raw, 0)
    K = tl.maximum(L - 1, 0)

    sel_rbase = (row.to(tl.int64) * WORLD + ranks) * WORDS
    res_rbase = (row.to(tl.int64) * WORLD + ranks) * WORDS

    row_ok = live & lim_ok
    for pos in tl.static_range(WIDTH):
        if pos < L:
            logical_p = row.to(tl.int64) * WIDTH + pos
            if HAS_INDICES:
                rp = tl.load(SampleIndices + logical_p).to(tl.int64)
                p_ok = rp >= 0
                if PACKED_ROWS > 0:
                    p_ok = p_ok & (rp < PACKED_ROWS)
                row_ok = row_ok & p_ok
            tv = tl.load(TargetValid + logical_p) != 0
            mp = tl.sum(tl.load(SelectedGathered + sel_rbase + 2 * PLANE + pos, mask=in_w, other=0.0), axis=0)
            bad_pq = tl.sum(tl.load(ResidualGathered + res_rbase + 3 * PLANE + pos, mask=in_w, other=0.0), axis=0) > 0.0
            row_ok = row_ok & tv & (~bad_pq) & (mp == mp) & (tl.abs(mp - 1.0) <= 1e-3)
        if WIDTH > 1:
            if pos < K:
                d_idx = row.to(tl.int64) * (WIDTH - 1) + pos
                dv = tl.load(DraftValid + d_idx) != 0
                dt = tl.load(Drafts + d_idx)
                mq = tl.sum(tl.load(SelectedGathered + sel_rbase + 3 * PLANE + pos, mask=in_w, other=0.0), axis=0)
                row_ok = row_ok & dv & (dt >= 0) & (dt < VOCAB) & (mq == mq) & (tl.abs(mq - 1.0) <= 1e-3)

    if not row_ok:
        tl.store(OutValid + row, tl.full((), 0, tl.int1))
        tl.store(OutProposed + row, 0)
        tl.store(OutAccepted + row, 0)
        tl.store(OutOffered + row, 0)
        tl.store(OutRngInc + row, 0)
        for pos in tl.static_range(WIDTH):
            tl.store(OutTokens + row.to(tl.int64) * WIDTH + pos, -1)
        if SURVIVAL > 0:
            for s_clr in tl.static_range(SURVIVAL):
                tl.store(OutSurvival + row.to(tl.int64) * SURVIVAL + s_clr, -1.0)
        return

    seed = tl.load(Seeds + safe).to(tl.int64) ^ tl.full((), _TARGET_DOMAIN, tl.int64)
    same_gen = tl.load(RngGen + safe) == tl.load(Generations + row)
    base_off = tl.where(same_gen, tl.load(RngOff + safe).to(tl.uint64), tl.full((), 0, tl.uint64))

    pos_vec = tl.arange(0, POS_PAD)
    h_vec = tl.zeros((POS_PAD,), dtype=tl.float32)
    if WIDTH > 1:
        log_rho = tl.full((), 0.0, tl.float32)
        for s_fwd in tl.static_range(WIDTH - 1):
            if s_fwd < K:
                p_s = tl.sum(tl.load(SelectedGathered + sel_rbase + 0 * PLANE + s_fwd, mask=in_w, other=0.0), axis=0)
                q_s = tl.sum(tl.load(SelectedGathered + sel_rbase + 1 * PLANE + s_fwd, mask=in_w, other=0.0), axis=0)
                stay_neg_inf = (log_rho == -float("inf")) | (p_s <= 0.0) | (p_s != p_s) | (q_s != q_s)
                safe_p = tl.where(p_s > 0.0, p_s, 1.0)
                safe_q = tl.where(q_s > 0.0, q_s, 1.0)
                next_log = tl.minimum(log_rho + tl.log(safe_p) - tl.log(safe_q), 0.0)
                log_rho = tl.where(stay_neg_inf, -float("inf"), tl.where(q_s <= 0.0, 0.0, next_log))
                rho_next = tl.where(log_rho == -float("inf"), 0.0, tl.exp(log_rho))
                m_next = tl.sum(tl.load(ResidualGathered + res_rbase + 0 * PLANE + (s_fwd + 1), mask=in_w, other=0.0), axis=0)
                denom = m_next + 1.0 - rho_next
                h_mid = tl.where(denom > 0.0, tl.math.div_rn(m_next, tl.where(denom > 0.0, denom, 1.0)), 1.0)
                h_s = tl.where((s_fwd + 1) == K, rho_next, h_mid)
                h_s = tl.minimum(tl.maximum(h_s, 0.0), 1.0)
                h_vec = tl.where(pos_vec == s_fwd, h_s, h_vec)

    accepted = tl.full((), 0, tl.int32)
    suffix_survival = tl.full((), 0.0, tl.float32)
    if SURVIVAL > 0:
        for s_init in tl.static_range(SURVIVAL):
            if s_init >= K:
                tl.store(OutSurvival + row.to(tl.int64) * SURVIVAL + s_init, -1.0)

    if WIDTH > 1:
        for rev in tl.static_range(WIDTH - 1):
            s_rev = (WIDTH - 2) - rev
            if s_rev < K:
                h_s = tl.sum(tl.where(pos_vec == s_rev, h_vec, 0.0), axis=0)
                suffix_survival = suffix_survival + h_s * (1.0 - suffix_survival)
                if SURVIVAL > 0:
                    if s_rev < SURVIVAL:
                        tl.store(OutSurvival + row.to(tl.int64) * SURVIVAL + s_rev, suffix_survival)
                draw = base_off + s_rev
                u_s = _philox_uniform_f32(
                    seed, draw.to(tl.uint32), (draw >> 32).to(tl.uint32),
                    tl.full((), 0, tl.uint32), tl.full((), 0, tl.uint32),
                )
                if (accepted == 0) & (u_s <= h_s):
                    accepted = s_rev + 1

    z_r = tl.load(ResidualGathered + res_rbase + 1 * PLANE + accepted, mask=in_w, other=-float("inf"))
    tk_r = tl.load(ResidualGathered + res_rbase + 2 * PLANE + accepted, mask=in_w, other=0.0).to(tl.int32, bitcast=True)
    z_max, z_r_idx = tl.max(z_r, axis=0, return_indices=True, return_indices_tie_break_left=True)
    has_res = (z_max == z_max) & (z_max > -float("inf"))
    res_tok = tl.where(has_res, tl.sum(tl.where(ranks == z_r_idx, tk_r, 0), axis=0).to(tl.int64), 0)

    if not has_res:
        tl.store(OutValid + row, tl.full((), 0, tl.int1))
        tl.store(OutProposed + row, 0)
        tl.store(OutAccepted + row, 0)
        tl.store(OutOffered + row, 0)
        tl.store(OutRngInc + row, 0)
        for pos in tl.static_range(WIDTH):
            tl.store(OutTokens + row.to(tl.int64) * WIDTH + pos, -1)
        if SURVIVAL > 0:
            for s_fail in tl.static_range(SURVIVAL):
                tl.store(OutSurvival + row.to(tl.int64) * SURVIVAL + s_fail, -1.0)
        return

    for pos in tl.static_range(WIDTH):
        if pos < accepted:
            tok = tl.load(Drafts + row.to(tl.int64) * (WIDTH - 1) + pos)
        elif pos == accepted:
            tok = res_tok
        else:
            tok = tl.full((), -1, tl.int64)
        tl.store(OutTokens + row.to(tl.int64) * WIDTH + pos, tok)

    tl.store(OutValid + row, tl.full((), 1, tl.int1))
    tl.store(OutProposed + row, accepted + 1)
    tl.store(OutAccepted + row, accepted)
    tl.store(OutOffered + row, K)
    tl.store(OutRngInc + row, RESERVATION)


# ---------------------------------------------------------------------------
# Collective Exchange Helpers
# ---------------------------------------------------------------------------


def _make_exchange(source, gathered, *, runtime, session, coordinator, name, has_gate: bool = False):
    """Build a summary all-gather callable (or None when world_size == 1)."""
    if runtime is None:
        return None
    return PreparedAllGather(
        source,
        gathered,
        runtime=runtime,
        session=session,
        coordinator=coordinator,
        name=name,
        has_gate=has_gate,
    )


def _call_exchange(exchange, packet, output=None, *, gate=None):
    if exchange is None:
        if gate is not None and not packet.is_cuda:
            if not bool(gate[0].item()):
                return output if output is not None else packet
        if output is not None:
            if gate is not None:
                mask = gate[0] != 0
                output.copy_(torch.where(mask, packet, output))
            else:
                output.copy_(packet)
            return output
        return packet
    return exchange(packet, output=output, gate=gate)


# ---------------------------------------------------------------------------
# PreparedVocabularySoftmax
# ---------------------------------------------------------------------------


class PreparedVocabularySoftmax:
    """Vocabulary-parallel softmax, SM120 Tensor-Core Markov Gumbel-Max proposals, and exact filtering."""

    def __init__(
        self,
        logits: torch.Tensor,
        probabilities: torch.Tensor,
        valid: torch.Tensor,
        state,
        slots: torch.Tensor,
        generations: torch.Tensor,
        live_rows: torch.Tensor,
        candidates: torch.Tensor,
        *,
        start: int,
        runtime,
        session,
        coordinator,
        name: str,
        workspace=None,
        embedding: torch.Tensor | None = None,
        head=None,
        pending: torch.Tensor | None = None,
        seeds: torch.Tensor | None = None,
        offsets: torch.Tensor | None = None,
        tokens: torch.Tensor | None = None,
        apply_filters: bool = False,
        tile_masses: torch.Tensor | None = None,
        norm_stats: torch.Tensor | None = None,
        token_limits: torch.Tensor | None = None,
        confidence: torch.Tensor | None = None,
        active_steps: int | None = None,
        raw_lse: torch.Tensor | None = None,
        logprob_requested: torch.Tensor | None = None,
        row_offsets: torch.Tensor | None = None,
        sample_indices: torch.Tensor | None = None,
        sample_limits: torch.Tensor | None = None,
        stage_rows: bool = False,
        tile_rows: int | None = None,
        markov_batched_opt: int = DEFAULT_MARKOV_BATCHED_OPT,
        fused_summary: bool = False,
        grammar_delivery=None,
        score_block: int = DEFAULT_VERIFY_SCORE_BLOCK,
    ):
        if type(markov_batched_opt) is not int or markov_batched_opt not in ALLOWED_MARKOV_BATCHED_OPTS:
            raise ValueError(
                f"markov_batched_opt must be one of {ALLOWED_MARKOV_BATCHED_OPTS}, got {markov_batched_opt!r}"
            )
        if type(fused_summary) is not bool:
            raise TypeError(f"fused_summary must be a bool, got {type(fused_summary).__name__}")
        if type(score_block) is not int or score_block not in ALLOWED_VERIFY_SCORE_BLOCKS:
            raise ValueError(
                f"score_block must be one of {ALLOWED_VERIFY_SCORE_BLOCKS}, got {score_block!r}"
            )

        self.name = name
        self.state = state
        self.slots = slots
        self.generations = generations
        self.live_rows = live_rows
        self.candidates = candidates
        self.logits = logits
        self.probabilities = probabilities
        self.valid = valid
        self.pending = pending
        self.seeds = seeds
        self.offsets = offsets
        self.tokens = tokens
        self.tile_masses = tile_masses
        self.norm_stats = norm_stats
        self.token_limits = token_limits
        self.confidence = confidence
        self.raw_lse = raw_lse
        self.logprob_requested = logprob_requested
        self.sample_indices = sample_indices
        self.sample_limits = sample_limits

        self.start = int(start)
        self.world = 1 if runtime is None else int(runtime.world_size)
        self.runtime = runtime
        self.session = session
        self.coordinator = coordinator
        self.workspace = workspace

        self.has_indices = sample_indices is not None
        if self.has_indices:
            if sample_limits is None:
                raise ValueError("sample_limits is required when sample_indices is provided")
            self.batch, self.width = int(valid.shape[0]), int(valid.shape[1])
            self.local = int(logits.shape[-1])
            self.packed_rows = int(logits.shape[0])
        else:
            self.batch, self.width, self.local = map(int, logits.shape)
            self.packed_rows = self.batch * self.width

        self.vocab = int(state.vocab_size)
        self.capacity = int(state.capacity)
        self.parameters_cols = int(state.parameters.shape[1])
        self.is_proposal = seeds is not None and offsets is not None and tokens is not None
        if self.is_proposal:
            self.drafts_cols = int(tokens.shape[1]) if tokens.ndim == 2 else self.width
        else:
            self.drafts_cols = int(candidates.shape[1]) if candidates is not None and candidates.ndim == 2 else 0
        self.active_steps = self.width if active_steps is None else int(active_steps)
        if self.active_steps < 0 or self.active_steps > self.width:
            raise ValueError(f"active_steps must be in [0, {self.width}], got {self.active_steps}")

        self.apply_filters = bool(apply_filters)
        self.fused_summary = bool(fused_summary) and not self.apply_filters
        self.has_masses = tile_masses is not None
        self.deferred_norm = norm_stats is not None
        self.has_confidence = confidence is not None
        self.has_raw_lse = raw_lse is not None
        self.has_limits = token_limits is not None
        self.step_gated = bool(self.is_proposal and self.has_limits and self.width > 1)
        self.reject_filters = bool(not self.apply_filters and not self.is_proposal)

        if grammar_delivery is False:
            self.grammar_delivery = None
        elif grammar_delivery is not None:
            self.grammar_delivery = grammar_delivery
        elif self.is_proposal or tokens is not None:
            self.grammar_delivery = None
        else:
            self.grammar_delivery = getattr(state, "grammar_delivery", None)

        if self.grammar_delivery is not None and self.grammar_delivery.mask_words < (self.vocab + 31) // 32:
            raise ValueError("grammar_delivery.mask_words must cover vocabulary")
        self.row_offsets = row_offsets if self.grammar_delivery is not None else None
        self._has_row_offsets = self.row_offsets is not None
        self._grammar_wait = None
        if self.grammar_delivery is not None:
            from ignition.components.grammar_delivery import PreparedGrammarWait

            self._grammar_wait = PreparedGrammarWait(self.grammar_delivery)

        self.embedding = embedding
        if isinstance(head, RowScaledFP8MarkovWeight):
            self.head = head.values
            self.scale = head.scale
            self.fp8 = True
        else:
            self.head = head
            self.scale = None
            self.fp8 = False
        self.markov = embedding is not None and self.head is not None
        self.rank = int(embedding.shape[1]) if self.markov else 64

        self.markov_batched_opt = markov_batched_opt
        self.stage_rows = bool(stage_rows) and self.markov and self.is_proposal
        self.tile_rows = tile_rows

        can_batch_markov = bool(
            self.markov
            and self.is_proposal
            and self.batch > 1
            and not self.has_raw_lse
            and not self.has_indices
            and not self.apply_filters
            and self.grammar_delivery is None
        )
        self.use_tiled_markov = bool(can_batch_markov and self.stage_rows and self.batch >= 17)
        self.use_batched_markov = bool(can_batch_markov and not self.use_tiled_markov)
        # Tensor-Core tl.dot path covers batched (B=2..16 or stage_rows=False) and tiled (B>=17, stage_rows=True)
        # BF16/FP8 Markov weights when markov_batched_opt in (1, 2, 3) and rank >= 16; FP32/FP16 fall back to FP32 math.
        self._use_tc_markov = bool(
            can_batch_markov
            and self.markov_batched_opt in (1, 2, 3)
            and self.rank >= 16
            and self.embedding.dtype in (torch.bfloat16, torch.float8_e4m3fn)
            and (self.fp8 or self.head.dtype in (torch.bfloat16, torch.float8_e4m3fn))
        )
        self.batched_finish = bool((self.use_batched_markov or self.use_tiled_markov) and not self.deferred_norm)

        # Wave-matched SM120 tiling geometry:
        # - TC Markov (B>=2): BM=16 (B<=16) or BM=32 (B>16), BN=64, BK=min(64, pow2(rank)), 4w -> 0 spills.
        # - B=1 Markov: BLOCK=128, 8w, MARKOV_CHUNK=64 -> 253 blocks, single-pass 512-chunk reduce.
        # - Small Target (B*W<4, no filter): BLOCK=256, 4w -> REG=32, 7.5us at B=1.
        # - Mid Target / Spec Verify (4<=B*W<=16, no filter): BLOCK=min(score_block, 512) -> preserves >=128-256 CTAs on TP4/TP8.
        # - Large Target (B*W>16, no filter): BLOCK=min(score_block, 2048), 8w.
        # - Filtered Target: BLOCK=256 (required by vocabulary_filter.filter_scores).
        if self._use_tc_markov:
            if tile_rows is not None and tile_rows in (16, 32, 64):
                self._tc_bm = tile_rows
            elif self.batch <= 16:
                self._tc_bm = 16
            else:
                self._tc_bm = 32
            self.block = 64
        elif self.use_batched_markov or self.use_tiled_markov:
            self._tc_bm = 1
            self.block = _BATCHED_MARKOV_BLOCK
        elif self.markov:
            self._tc_bm = 1
            self.block = 128 if self.local >= 128 else 64
        elif not self.apply_filters and not self.is_proposal and self.batch * self.width > 16 and self.local >= 1024:
            self._tc_bm = 1
            self.block = min(score_block, 2048)
        elif not self.apply_filters and not self.is_proposal and self.batch * self.width >= 4 and self.local >= 512:
            self._tc_bm = 1
            self.block = min(score_block, 512)
        else:
            self._tc_bm = 1
            self.block = _DEFAULT_BLOCK

        self.blocks = triton.cdiv(self.local, self.block)
        self.finish_block = _DEFAULT_BLOCK
        self.finish_blocks = triton.cdiv(self.local, self.finish_block)
        self.partial_words = 6 if self.has_confidence else 5

        # Direct 1-launch TP1 deferred finalize when fused_summary=True, world==1, deferred_norm,
        # no filters/raw_lse/stage_rows/indices, and the selected scoring kernel implements
        # DIRECT_TP1_FINALIZE (TC Markov or _score_tiles; non-TC batched/tiled Markov kernels
        # reduce into Summary only).
        self._direct_tp1_deferred = bool(
            self.fused_summary
            and self.world == 1
            and self.deferred_norm
            and not self.apply_filters
            and not self.has_raw_lse
            and not self.stage_rows
            and not self.has_indices
            and (self._use_tc_markov or not (self.use_batched_markov or self.use_tiled_markov))
        )

        # 2-stage parallel atomic tree for TC Markov fused_summary=True when blocks > 32
        self._fuse_tree = bool(self.fused_summary and self._use_tc_markov and self.blocks > 32)
        if self._fuse_tree:
            self._grp_size = 32
            self._num_grps = triton.cdiv(self.blocks, self._grp_size)
        else:
            self._grp_size = 1
            self._num_grps = 1

        device = logits.device
        offset_src = torch.tensor([self.start], dtype=torch.int32, device=device)
        self.offset_tensor = persistent_copy(offset_src) if device.type == "cuda" else offset_src

        if self.step_gated:
            open_gates = torch.ones((max(self.width, 1), 4), dtype=torch.int32, device=device)
            self._always_open_gates = persistent_copy(open_gates) if device.type == "cuda" else open_gates
        else:
            self._always_open_gates = None

        rows = self.batch if self.is_proposal else self.batch * self.width
        scratch_spec = {
            "partials": ((rows, self.partial_words, self.blocks), torch.float32),
            "summary": ((rows, SUMMARY_WORDS), torch.float32),
            "gathered": ((rows, self.world * SUMMARY_WORDS), torch.float32),
        }
        if self._fuse_tree:
            scratch_spec["group_partials"] = ((self.partial_words, self._num_grps, self.batch), torch.float32)
        if self.has_raw_lse:
            scratch_spec["raw_partials"] = ((rows, 2, self.blocks), torch.float32)
        if self.batched_finish:
            scratch_spec["gathered_steps"] = ((self.width, self.batch, self.world * SUMMARY_WORDS), torch.float32)
        if self.stage_rows:
            scratch_spec["staged"] = ((max(self.active_steps, 1), self.batch, self.rank), self.embedding.dtype)
        if self.is_proposal and self.has_limits:
            scratch_spec["step_gates"] = ((max(self.width, 1), 4), torch.int32)
        self.scratch_spec = scratch_spec
        self.scratch = bind_scratch(scratch_spec, device=device, workspace=workspace)

        if self.fused_summary:
            ctr_len = triton.cdiv(self.batch, self._tc_bm) if self._use_tc_markov else rows
            if device.type == "cuda":
                self.arrival_counts = persistent_zeros((ctr_len,), torch.int32, device=device)
                if self._fuse_tree:
                    self._group_counter = persistent_zeros((ctr_len * self._num_grps,), torch.int32, device=device)
                else:
                    self._group_counter = None
            else:
                self.arrival_counts = torch.zeros((ctr_len,), dtype=torch.int32, device=device)
                if self._fuse_tree:
                    self._group_counter = torch.zeros((ctr_len * self._num_grps,), dtype=torch.int32, device=device)
                else:
                    self._group_counter = None
        else:
            self.arrival_counts = None
            self._group_counter = None

        self.gather = _make_exchange(
            self.scratch["summary"],
            self.scratch["gathered"],
            runtime=runtime,
            session=session,
            coordinator=coordinator,
            name=f"{name}.gather",
            has_gate=bool(self.step_gated or (self.apply_filters and not self.is_proposal)),
        )
        if self.gather is not None and getattr(self.gather, "gated", False):
            self._open_gate = (
                persistent_copy(torch.ones((1,), dtype=torch.int32, device=device))
                if device.type == "cuda"
                else torch.ones((1,), dtype=torch.int32, device=device)
            )
        else:
            self._open_gate = None
        self.steps = ()
        self._batched_finish_op = None
        self._extract_ops = ()
        self._gate_prep_op = None
        self._stage_pending_op = None
        self._prepared = False
        self._is_functional = False

    def _grammar_runtime_args(self, row_offsets):
        gd = self.grammar_delivery
        if gd is None:
            return self.slots, self.slots, self.state.grammar_mask, 1
        if self._has_row_offsets and row_offsets is None:
            raise ValueError("vocabulary softmax row_offsets must match the prepared contract")
        return (
            row_offsets if self._has_row_offsets else self.slots,
            gd.row_mask_index,
            gd.masks,
            int(gd.masks.stride(0)),
        )

    def _score_args(
        self,
        step: int,
        *,
        step_gate,
        logits,
        scores,
        candidates,
        pending,
        seeds,
        offsets,
        token_limits,
        sample_indices,
        sample_limits,
        row_offsets,
        partials,
        group_partials,
        raw_partials,
        summary,
        staged,
        norm_stats,
        valid,
        tokens,
        confidence,
        prepare_step: bool = False,
    ) -> tuple:
        emb_arg = staged[step] if (self.stage_rows and staged is not None) else self.embedding
        if self._use_tc_markov:
            step_arg = 3 if prepare_step else step
            return (
                self.offset_tensor,
                logits,
                scores,
                partials,
                group_partials,
                summary,
                self.arrival_counts,
                self._group_counter,
                emb_arg,
                self.head,
                self.scale,
                pending,
                candidates,
                self.state.histogram,
                self.slots,
                self.generations,
                self.live_rows,
                self.state.generation,
                self.state.status,
                self.state.parameters,
                self.state.grammar_mask,
                self.state.grammar_enabled,
                seeds,
                offsets,
                token_limits,
                step_gate,
                norm_stats,
                valid,
                tokens,
                confidence,
                logits.stride(0),
                logits.stride(1),
                candidates.stride(0),
                self.state.histogram.stride(0),
                self.state.grammar_mask.stride(0),
                step_arg,
            )
        if self.use_batched_markov or self.use_tiled_markov:
            return (
                self.offset_tensor, logits, scores, partials,
                emb_arg, self.head, self.scale, pending, candidates, self.state.histogram,
                self.slots, self.generations, self.live_rows, self.state.generation, self.state.status,
                self.state.parameters, self.state.top_k, self.state.grammar_mask, self.state.grammar_enabled,
                seeds, offsets, token_limits, step_gate, summary, self.arrival_counts,
                logits.stride(0), logits.stride(1), self.state.histogram.stride(0), self.state.grammar_mask.stride(0),
            )
        ro_arg, rmi_arg, cm_arg, cm_stride = self._grammar_runtime_args(row_offsets)
        logit_row_stride = logits.stride(0)
        logit_step_stride = 0 if self.has_indices else logits.stride(1)
        return (
            self.offset_tensor, logits, scores, partials,
            emb_arg, self.head, self.scale, pending, candidates, self.state.histogram,
            self.slots, self.generations, self.live_rows, self.state.generation, self.state.status,
            self.state.parameters, self.state.top_k, self.state.grammar_mask, self.state.grammar_enabled,
            seeds, offsets, token_limits, step_gate, sample_indices, sample_limits,
            logit_row_stride, logit_step_stride, self.state.histogram.stride(0), self.state.grammar_mask.stride(0),
            raw_partials, self.logprob_requested, summary, self.arrival_counts,
            ro_arg, rmi_arg, cm_arg, cm_stride,
            norm_stats, valid, tokens, confidence,
        )

    def _score_spec(self, step: int):
        if self._use_tc_markov:
            bm = self._tc_bm
            batch_pad = _pad_pow2(self.batch, 2)
            red_bm = min(bm, batch_pad)
            bn = self.block
            bk = 64 if (self.rank >= 64 and self.rank % 64 == 0) else (32 if (self.rank >= 32 and self.rank % 32 == 0) else 16)
            grid_b = triton.cdiv(self.batch, bm)
            red_chunk = min(64 if red_bm <= 4 else 32, _pad_pow2(self.blocks, 2))
            final_chunk = min(32, _pad_pow2(self._num_grps, 2))
            num_warps = 8 if bm == 64 else 4
            options = dict(
                LOCAL=self.local,
                VOCAB=self.vocab,
                WIDTH=self.width,
                CAPACITY=self.capacity,
                BATCH=self.batch,
                BATCH_PAD=batch_pad,
                RUNNING_STATE=RUNNING,
                PARAMETERS=self.parameters_cols,
                BLOCKS=self.blocks,
                BM=bm,
                RED_BM=red_bm,
                BN=bn,
                BK=bk,
                RANK=self.rank,
                PARTIAL_WORDS=self.partial_words,
                RED_CHUNK=red_chunk,
                GRP_SIZE=self._grp_size,
                NUM_GRPS=self._num_grps,
                FINAL_CHUNK=final_chunk,
                FP8=self.fp8,
                EMBED_BF16=(self.embedding.dtype == torch.bfloat16),
                STAGED=self.stage_rows,
                HAS_LIMITS=self.has_limits,
                HAS_GATE=self.step_gated,
                HAS_CONFIDENCE=self.has_confidence,
                FUSE_SUMMARY=self.fused_summary,
                FUSE_TREE=self._fuse_tree,
                DIRECT_TP1_FINALIZE=self._direct_tp1_deferred,
                EMIT_GPU_FENCE=True,
                num_warps=num_warps,
                enable_fp_fusion=False,
            )
            return _vocab_score_tiles_markov_tc, (self.blocks, grid_b, 1), options

        if self.use_batched_markov or self.use_tiled_markov:
            rows_per_cta = min(self.batch, self.tile_rows or 8)
            grid = (self.blocks, triton.cdiv(self.batch, rows_per_cta), 1)
            kernel = _score_tiles_markov_batched_t if self.markov_batched_opt in (2, 3) else _score_tiles_markov_batched
            chunk = 64 if self.markov_batched_opt in (1, 3) else 32
            options = dict(
                LOCAL=self.local, VOCAB=self.vocab, WIDTH=self.width, DRAFTS=self.drafts_cols,
                PREFIX=step, BLOCKS=self.blocks, CAPACITY=self.capacity, BATCH=self.batch,
                RUNNING=RUNNING, MARKOV=True, RANK=self.rank, FP8=self.fp8,
                SAMPLE=True, STEP=step, BLOCK=self.block, ROWS_PER_CTA=rows_per_cta,
                FUSE_SUMMARY=self.fused_summary, SUMMARY_PAD=triton.next_power_of_2(self.blocks),
                HAS_CONFIDENCE=self.has_confidence, HAS_LIMITS=self.has_limits,
                STAGED=self.stage_rows, PARAMETERS=self.parameters_cols,
                HAS_GATE=self.step_gated, MARKOV_CHUNK=chunk,
                num_warps=8, enable_fp_fusion=False,
            )
            return kernel, grid, options

        gd = self.grammar_delivery
        rows = self.batch if self.is_proposal else self.batch * self.width
        grid = (self.blocks, rows, 1)
        markov_chunk = 64 if (self.markov and self.rank >= 64) else 32
        num_warps = 8 if (self.markov or self.block >= 2048) else 4
        options = dict(
            LOCAL=self.local, VOCAB=self.vocab, WIDTH=self.width, DRAFTS=self.drafts_cols,
            PREFIX=step if self.is_proposal else self.drafts_cols,
            BLOCKS=self.blocks, CAPACITY=self.capacity, BATCH=self.batch,
            RUNNING=RUNNING, MARKOV=self.markov, RANK=self.rank, FP8=self.fp8,
            SAMPLE=self.is_proposal, STEP=step, BLOCK=self.block,
            HAS_LIMITS=self.has_limits, STAGED=self.stage_rows, PARAMETERS=self.parameters_cols,
            HAS_GATE=self.step_gated, MARKOV_CHUNK=markov_chunk,
            FUSE_SUMMARY=self.fused_summary, SUMMARY_PAD=triton.next_power_of_2(self.blocks),
            HAS_CONFIDENCE=self.has_confidence, HAS_INDICES=self.has_indices,
            HAS_RAW_LSE=self.has_raw_lse, HAS_ASYNC_GRAMMAR=gd is not None,
            HAS_ROW_OFFSETS=self._has_row_offsets,
            MAX_PACKED_ROWS=int(gd.max_packed_rows) if gd is not None else 1,
            ASYNC_MASK_WORDS=int(gd.masks.stride(0)) if gd is not None else 1,
            MAX_MASK_ROWS=int(gd.masks.shape[0]) if gd is not None else 1,
            EMIT_GPU_FENCE=True,
            DIRECT_TP1_FINALIZE=self._direct_tp1_deferred,
            REJECT_FILTERS=self.reject_filters,
            PACKED_ROWS=self.packed_rows if self.has_indices else 0,
            num_warps=num_warps, enable_fp_fusion=False,
        )
        return _score_tiles, grid, options

    def _summary_args(self, *, step_gate, partials, summary, raw_partials) -> tuple:
        return (partials, summary, step_gate, raw_partials, self.logprob_requested, self.slots, self.live_rows)

    def _summary_spec(self):
        rows = self.batch if self.is_proposal else self.batch * self.width
        pad = _pad_pow2(self.blocks, 2)
        num_warps = 2 if self.blocks <= 32 else 4
        options = dict(
            BLOCKS=self.blocks, PAD=pad,
            HAS_GATE=self.step_gated, HAS_CONFIDENCE=self.has_confidence,
            HAS_RAW_LSE=self.has_raw_lse,
            WIDTH=1 if self.is_proposal else self.width,
            CAPACITY=self.capacity,
            num_warps=num_warps, enable_fp_fusion=False,
        )
        return _softmax_records, (rows, 1, 1), options

    def _finish_args(
        self,
        *,
        step_gate,
        scores,
        gathered,
        valid,
        tokens,
        tile_masses,
        norm_stats,
        confidence,
        raw_lse,
        token_limits,
        sample_indices,
        sample_limits,
    ) -> tuple:
        if self.deferred_norm:
            return (
                self.offset_tensor, gathered, norm_stats, valid, tokens, confidence, raw_lse,
                self.slots, self.generations, self.live_rows, self.state.generation, self.state.status,
                self.state.parameters, self.state.top_k, token_limits, step_gate, sample_limits,
            )
        return (
            self.offset_tensor, scores, gathered, valid, tokens, tile_masses, confidence, raw_lse,
            self.slots, self.generations, self.live_rows, self.state.generation, self.state.status,
            self.state.parameters, self.state.top_k, token_limits, step_gate, sample_indices, sample_limits,
        )

    def _finish_spec(self, step: int):
        rows = self.batch if self.is_proposal else self.batch * self.width
        rank_pad = triton.next_power_of_2(self.world)
        if self.deferred_norm:
            options = dict(
                LOCAL=self.local, VOCAB=self.vocab, WIDTH=self.width, STEP=step,
                WORLD=self.world, CAPACITY=self.capacity, BATCH=self.batch,
                RUNNING=RUNNING, SAMPLE=self.is_proposal, RANK_PAD=rank_pad,
                HAS_CONFIDENCE=self.has_confidence, HAS_RAW_LSE=self.has_raw_lse,
                HAS_LIMITS=self.has_limits, HAS_GATE=self.step_gated,
                HAS_INDICES=self.has_indices, PARAMETERS=self.parameters_cols,
                REJECT_FILTERS=self.reject_filters, num_warps=1, enable_fp_fusion=False,
            )
            return _finalize_distribution_stats, (rows, 1, 1), options
        options = dict(
            LOCAL=self.local, VOCAB=self.vocab, WIDTH=self.width, STEP=step,
            WORLD=self.world, CAPACITY=self.capacity, BATCH=self.batch,
            RUNNING=RUNNING, SAMPLE=self.is_proposal, BLOCK=self.finish_block,
            BLOCKS=self.finish_blocks, RANK_PAD=rank_pad, HAS_MASSES=self.has_masses,
            HAS_CONFIDENCE=self.has_confidence, HAS_RAW_LSE=self.has_raw_lse,
            HAS_LIMITS=self.has_limits, HAS_GATE=self.step_gated,
            HAS_INDICES=self.has_indices, PARAMETERS=self.parameters_cols,
            REJECT_FILTERS=self.reject_filters,
            PACKED_ROWS=self.packed_rows if self.has_indices else 0,
            num_warps=4, enable_fp_fusion=False,
        )
        return _finish_distribution, (self.finish_blocks, rows, 1), options

    def _extract_args(
        self,
        *,
        records,
        valid,
        tokens,
        candidates,
        staged,
        norm_stats,
        confidence,
        token_limits,
        step_gate,
    ) -> tuple:
        return (
            records, valid, tokens, tokens, candidates, self.embedding,
            self.slots, self.generations, self.live_rows,
            self.state.generation, self.state.status, staged, self.offset_tensor,
            norm_stats, confidence, self.state.parameters,
            token_limits, step_gate, self.state.top_k,
        )

    def _batched_finish_args(
        self,
        *,
        scores,
        gathered_steps,
        valid,
        tokens,
        tile_masses,
        confidence,
        raw_lse,
        token_limits,
        step_gates,
    ) -> tuple:
        return (
            self.offset_tensor, scores, gathered_steps,
            valid, tokens, tile_masses, confidence, raw_lse,
            self.slots, self.generations, self.live_rows, self.state.generation, self.state.status,
            self.state.parameters, token_limits, len(self.steps),
            step_gates, self.state.top_k,
        )

    def prepare(self):
        """Warm up and cache all Triton kernels for the configured shape."""
        if self._prepared:
            return
        step_count = self.active_steps if self.is_proposal else 1
        gate_buf = self.scratch.get("step_gates")
        raw_partials = self.scratch.get("raw_partials")
        group_partials = self.scratch.get("group_partials")
        staged = self.scratch.get("staged")
        prepared_steps = []
        extract_ops = []
        need_extract = self.batched_finish or self.stage_rows

        if self.stage_rows and step_count > 0:
            self._stage_pending_op = prepare_triton(
                _stage_pending_markov,
                (
                    self.pending, self.embedding, staged,
                    self.slots, self.generations, self.live_rows,
                    self.state.generation, self.state.status,
                ),
                (self.batch, 1, 1),
                VOCAB=self.vocab, CAPACITY=self.capacity, BATCH=self.batch,
                RUNNING=RUNNING, RANK=self.rank, EMBED_PAD=triton.next_power_of_2(self.rank),
                num_warps=1, enable_fp_fusion=False,
            )

        summary_kernel, summary_grid, summary_opts = self._summary_spec()
        drafts_src = self.tokens if self.is_proposal else self.candidates

        # Compile TC Markov score kernel once across all steps (runtime int32 `step` -> 5x faster compile, 0 spills).
        shared_tc_score_op = None
        if self._use_tc_markov and step_count > 0:
            step_gate0 = gate_buf[0, :1] if self.step_gated else None
            sk, sg, so = self._score_spec(0)
            sa = self._score_args(
                0, step_gate=step_gate0, logits=self.logits, scores=self.probabilities,
                candidates=drafts_src, pending=self.pending, seeds=self.seeds, offsets=self.offsets,
                token_limits=self.token_limits, sample_indices=self.sample_indices,
                sample_limits=self.sample_limits, row_offsets=self.row_offsets,
                partials=self.scratch["partials"], group_partials=group_partials,
                raw_partials=raw_partials, summary=self.scratch["summary"], staged=staged,
                norm_stats=self.norm_stats, valid=self.valid, tokens=self.tokens,
                confidence=self.confidence, prepare_step=True,
            )
            shared_tc_score_op = prepare_triton(sk, sa, sg, **so)

        shared_summary_op = None
        if not self.fused_summary and step_count > 0:
            step_gate0 = gate_buf[0, :1] if self.step_gated else None
            ma = self._summary_args(
                step_gate=step_gate0, partials=self.scratch["partials"],
                summary=self.scratch["summary"], raw_partials=raw_partials,
            )
            shared_summary_op = prepare_triton(summary_kernel, ma, summary_grid, **summary_opts)

        for step in range(step_count):
            step_gate = gate_buf[step, :1] if self.step_gated else None
            if shared_tc_score_op is not None:
                score_op = shared_tc_score_op
            else:
                sk, sg, so = self._score_spec(step)
                sa = self._score_args(
                    step, step_gate=step_gate, logits=self.logits, scores=self.probabilities,
                    candidates=drafts_src, pending=self.pending, seeds=self.seeds, offsets=self.offsets,
                    token_limits=self.token_limits, sample_indices=self.sample_indices,
                    sample_limits=self.sample_limits, row_offsets=self.row_offsets,
                    partials=self.scratch["partials"], group_partials=group_partials,
                    raw_partials=raw_partials, summary=self.scratch["summary"], staged=staged,
                    norm_stats=self.norm_stats, valid=self.valid, tokens=self.tokens,
                    confidence=self.confidence, prepare_step=False,
                )
                score_op = prepare_triton(sk, sa, sg, **so)
            summary_op = shared_summary_op
            if self._direct_tp1_deferred:
                finish_op = None
            else:
                fk, fg, fo = self._finish_spec(step)
                fa = self._finish_args(
                    step_gate=step_gate, scores=self.probabilities,
                    gathered=self.scratch["gathered"], valid=self.valid, tokens=self.tokens,
                    tile_masses=self.tile_masses, norm_stats=self.norm_stats,
                    confidence=self.confidence, raw_lse=self.raw_lse,
                    token_limits=self.token_limits, sample_indices=self.sample_indices,
                    sample_limits=self.sample_limits,
                )
                finish_op = prepare_triton(fk, fa, fg, **fo)
            prepared_steps.append((score_op, summary_op, finish_op))

            if need_extract:
                stage_next = bool(self.stage_rows and step + 1 < step_count and staged is not None)
                ea = self._extract_args(
                    records=self.scratch["gathered"], valid=self.valid, tokens=self.tokens,
                    candidates=drafts_src, staged=staged, norm_stats=self.norm_stats,
                    confidence=self.confidence, token_limits=self.token_limits, step_gate=step_gate,
                )
                eo = dict(
                    VOCAB=self.vocab, WIDTH=self.width, STEP=step, WORLD=self.world,
                    CAPACITY=self.capacity, BATCH=self.batch, RUNNING=RUNNING,
                    RANK_PAD=triton.next_power_of_2(self.world), STAGE_NEXT=stage_next,
                    RANK=self.rank, EMBED_PAD=triton.next_power_of_2(self.rank),
                    LOCAL=self.local, WRITE_NORM_STATS=bool(self.deferred_norm and not self.has_raw_lse),
                    HAS_CONFIDENCE=self.has_confidence, HAS_LIMITS=self.has_limits,
                    HAS_GATE=self.step_gated, PARAMETERS=self.parameters_cols,
                    REJECT_FILTERS=self.reject_filters,
                    num_warps=1, enable_fp_fusion=False,
                )
                extract_ops.append(prepare_triton(_extract_and_stage_markov, ea, (self.batch, 1, 1), **eo))

        self.steps = tuple(prepared_steps)
        self._extract_ops = tuple(extract_ops)

        if self.batched_finish and step_count > 0:
            ba = self._batched_finish_args(
                scores=self.probabilities, gathered_steps=self.scratch["gathered_steps"],
                valid=self.valid, tokens=self.tokens, tile_masses=self.tile_masses,
                confidence=self.confidence, raw_lse=self.raw_lse,
                token_limits=self.token_limits, step_gates=gate_buf if self.step_gated else None,
            )
            bo = dict(
                LOCAL=self.local, WIDTH=self.width, WORLD=self.world, CAPACITY=self.capacity,
                BATCH=self.batch, RUNNING=RUNNING, BLOCK=self.finish_block, BLOCKS=self.finish_blocks,
                RANK_PAD=triton.next_power_of_2(self.world), HAS_MASSES=self.has_masses,
                HAS_CONFIDENCE=self.has_confidence, HAS_LIMITS=self.has_limits,
                PARAMETERS=self.parameters_cols, VOCAB=self.vocab,
                HAS_GATE=self.step_gated, REJECT_FILTERS=self.reject_filters,
                num_warps=4, enable_fp_fusion=False,
            )
            self._batched_finish_op = prepare_triton(
                _finish_distribution_batched, ba, (self.finish_blocks, step_count * self.batch, 1), **bo
            )

        if self.is_proposal and self.has_limits:
            ga = (
                self.token_limits, self.valid, self.tokens, self.confidence, gate_buf,
                self.slots, self.generations, self.live_rows, self.state.generation, self.state.status,
            )
            go = dict(
                BATCH=self.batch, WIDTH=self.width, ACTIVE_STEPS=self.active_steps,
                BATCH_PAD=triton.next_power_of_2(self.batch), STEP_PAD=triton.next_power_of_2(max(self.width, 1)),
                CAPACITY=self.capacity, RUNNING=RUNNING, HAS_CONFIDENCE=self.has_confidence,
                HAS_LIVENESS=True, num_warps=1, enable_fp_fusion=False,
            )
            self._gate_prep_op = prepare_triton(_prepare_proposal_step_gates, ga, (1, 1, 1), **go)

        self._prepared = True

    def functional(self, *, session=None):
        """Release bound tensor references and scratch storage for functional replay."""
        if not self._prepared:
            raise RuntimeError("vocabulary softmax requires preparation before functional conversion")
        if self.gather is not None:
            self.gather.functional(session=session)
        for score_op, summary_op, finish_op in self.steps:
            score_op.args = ()
            if summary_op is not None:
                summary_op.args = ()
            if finish_op is not None:
                finish_op.args = ()
        for ext_op in self._extract_ops:
            ext_op.args = ()
        if self._batched_finish_op is not None:
            self._batched_finish_op.args = ()
        if self._gate_prep_op is not None:
            self._gate_prep_op.args = ()
        if self._stage_pending_op is not None:
            self._stage_pending_op.args = ()
        self.scratch = None
        self.logits = None
        self.probabilities = None
        self.valid = None
        self.candidates = None
        self.pending = None
        self.seeds = None
        self.offsets = None
        self.tokens = None
        self.tile_masses = None
        self.norm_stats = None
        self.token_limits = None
        self.confidence = None
        self.raw_lse = None
        self.row_offsets = None
        self.sample_indices = None
        self.sample_limits = None
        self._is_functional = True
        return self

    def _allocate_scratch(self, device):
        return {
            k: torch.empty(shape, dtype=dtype, device=device)
            for k, (shape, dtype) in self.scratch_spec.items()
            if k != "step_gates"
        }

    def prepare_proposal_step_gates(self, token_limits, *, valid, tokens, confidence=None):
        """Prepare per-step proposal execution gates and zero inactive tail draft outputs."""
        if self._gate_prep_op is None:
            raise RuntimeError("prepare_proposal_step_gates requires prepared proposal with token_limits")
        if self.scratch is not None and "step_gates" in self.scratch:
            gates = self.scratch["step_gates"]
        else:
            gates = torch.empty((max(self.width, 1), 4), dtype=torch.int32, device=token_limits.device)
        if self.has_confidence and confidence is None:
            confidence = torch.empty((self.batch, self.width), dtype=torch.float32, device=token_limits.device)
        conf_arg = confidence if self.has_confidence else None
        args = (
            token_limits, valid, tokens, conf_arg, gates,
            self.slots, self.generations, self.live_rows, self.state.generation, self.state.status,
        )
        _launch_op(self._gate_prep_op, args)
        return gates

    def _execute_step(
        self,
        step: int,
        *,
        logits,
        scores,
        valid,
        candidates,
        pending,
        seeds,
        offsets,
        tokens,
        tile_masses,
        norm_stats,
        token_limits,
        confidence,
        raw_lse,
        row_offsets,
        sample_indices,
        sample_limits,
        step_gate,
        scratch,
        staged,
        gathered_steps=None,
    ):
        score_op, summary_op, finish_op = self.steps[step]
        partials = scratch["partials"]
        group_partials = scratch.get("group_partials")
        summary = scratch["summary"]
        gathered = scratch["gathered"]
        raw_partials = scratch.get("raw_partials")

        if step == 0 and self._stage_pending_op is not None and staged is not None and pending is not None:
            _launch_op(
                self._stage_pending_op,
                (
                    pending, self.embedding, staged,
                    self.slots, self.generations, self.live_rows,
                    self.state.generation, self.state.status,
                ),
            )

        drafts_src = tokens if (self.is_proposal and tokens is not None) else candidates
        sa = self._score_args(
            step, step_gate=step_gate, logits=logits, scores=scores,
            candidates=drafts_src, pending=pending, seeds=seeds, offsets=offsets,
            token_limits=token_limits, sample_indices=sample_indices,
            sample_limits=sample_limits, row_offsets=row_offsets,
            partials=partials, group_partials=group_partials,
            raw_partials=raw_partials, summary=summary, staged=staged,
            norm_stats=norm_stats, valid=valid, tokens=tokens, confidence=confidence,
            prepare_step=False,
        )
        _launch_op(score_op, sa)

        if self._direct_tp1_deferred:
            return

        if summary_op is not None:
            ma = self._summary_args(
                step_gate=step_gate, partials=partials, summary=summary, raw_partials=raw_partials,
            )
            _launch_op(summary_op, ma)

        # Write gathered directly into gathered_steps[step] when batched_finish is active (saves D2D copy per step!).
        gather_dst = gathered_steps[step] if gathered_steps is not None else gathered
        ex1_gate = step_gate if step_gate is not None else self._open_gate
        records = _call_exchange(self.gather, summary, output=gather_dst, gate=ex1_gate)

        if self.apply_filters and not self.is_proposal:
            def _gather_cb(packet, output=None, *, gate=None):
                return _call_exchange(
                    self.gather,
                    packet,
                    output=output,
                    gate=(gate if gate is not None else self._open_gate),
                )

            active_gate = filter_scores(
                scores,
                sample_indices if self.has_indices else None,
                partials,
                records,
                self.slots,
                self.state.parameters,
                self.state.top_k,
                _gather_cb,
                width=self.width,
                vocabulary=self.vocab,
                world=self.world,
                block=self.block,
            )
            ma = self._summary_args(
                step_gate=None, partials=partials, summary=summary, raw_partials=raw_partials,
            )
            _launch_op(summary_op, ma)
            records = _call_exchange(
                self.gather,
                summary,
                output=records,
                gate=(active_gate if active_gate is not None else self._open_gate),
            )

        if gathered_steps is not None:
            if records is not gather_dst:
                gathered_steps[step].copy_(records)
            if self._extract_ops:
                ext_op = self._extract_ops[step]
                ea = self._extract_args(
                    records=records, valid=valid, tokens=tokens, candidates=drafts_src,
                    staged=staged, norm_stats=norm_stats, confidence=confidence,
                    token_limits=token_limits, step_gate=step_gate,
                )
                _launch_op(ext_op, ea)
            return

        if self.stage_rows and self._extract_ops and self.deferred_norm and not self.has_raw_lse:
            ext_op = self._extract_ops[step]
            ea = self._extract_args(
                records=records, valid=valid, tokens=tokens, candidates=drafts_src,
                staged=staged, norm_stats=norm_stats, confidence=confidence,
                token_limits=token_limits, step_gate=step_gate,
            )
            _launch_op(ext_op, ea)
            return

        fa = self._finish_args(
            step_gate=step_gate, scores=scores, gathered=records, valid=valid,
            tokens=tokens, tile_masses=tile_masses, norm_stats=norm_stats,
            confidence=confidence, raw_lse=raw_lse, token_limits=token_limits,
            sample_indices=sample_indices, sample_limits=sample_limits,
        )
        _launch_op(finish_op, fa)

        if self.stage_rows and self._extract_ops and step + 1 < len(self.steps) and staged is not None:
            ext_op = self._extract_ops[step]
            ea = self._extract_args(
                records=records, valid=valid, tokens=tokens, candidates=drafts_src,
                staged=staged, norm_stats=norm_stats, confidence=confidence,
                token_limits=token_limits, step_gate=step_gate,
            )
            _launch_op(ext_op, ea)

    def __call__(self):
        if self._is_functional:
            raise RuntimeError("functional vocabulary softmax must be invoked through run() or run_step()")
        if self._grammar_wait is not None and self.logits.device.type == "cuda":
            self._grammar_wait(self.logits)
        step_gates = (
            self.prepare_proposal_step_gates(
                self.token_limits, valid=self.valid, tokens=self.tokens, confidence=self.confidence
            )
            if self.step_gated
            else None
        )
        gathered_steps = self.scratch.get("gathered_steps") if self.batched_finish else None
        staged = self.scratch.get("staged")
        for step in range(len(self.steps)):
            gate = step_gates[step, :1] if step_gates is not None else None
            self._execute_step(
                step, logits=self.logits, scores=self.probabilities, valid=self.valid,
                candidates=self.candidates, pending=self.pending, seeds=self.seeds,
                offsets=self.offsets, tokens=self.tokens, tile_masses=self.tile_masses,
                norm_stats=self.norm_stats, token_limits=self.token_limits,
                confidence=self.confidence, raw_lse=self.raw_lse, row_offsets=self.row_offsets,
                sample_indices=self.sample_indices, sample_limits=self.sample_limits,
                step_gate=gate, scratch=self.scratch, staged=staged,
                gathered_steps=gathered_steps,
            )
        if self.batched_finish and self._batched_finish_op is not None:
            ba = self._batched_finish_args(
                scores=self.probabilities, gathered_steps=gathered_steps,
                valid=self.valid, tokens=self.tokens, tile_masses=self.tile_masses,
                confidence=self.confidence, raw_lse=self.raw_lse,
                token_limits=self.token_limits, step_gates=step_gates,
            )
            _launch_op(self._batched_finish_op, ba)

    def run_step(
        self,
        step: int,
        logits: torch.Tensor,
        candidates: torch.Tensor,
        *,
        pending: torch.Tensor | None = None,
        seeds: torch.Tensor | None = None,
        offsets: torch.Tensor | None = None,
        tokens: torch.Tensor | None = None,
        probabilities: torch.Tensor | None = None,
        valid: torch.Tensor | None = None,
        tile_masses: torch.Tensor | None = None,
        norm_stats: torch.Tensor | None = None,
        token_limits: torch.Tensor | None = None,
        confidence: torch.Tensor | None = None,
        step_gates: torch.Tensor | None = None,
        staged: torch.Tensor | None = None,
    ):
        """Execute a single proposal step (bound fallback when not functional; fail-closed in functional mode)."""
        if self.has_indices:
            raise ValueError("vocabulary softmax run_step() does not support sample_indices")
        if self._has_row_offsets:
            raise ValueError("vocabulary softmax run_step() does not support row_offsets")
        if self.has_raw_lse:
            raise ValueError("vocabulary softmax run_step() does not support raw_lse")

        if not self._is_functional:
            if pending is None:
                pending = self.pending
            if seeds is None:
                seeds = self.seeds
            if offsets is None:
                offsets = self.offsets
            if tokens is None:
                tokens = self.tokens
            if probabilities is None:
                probabilities = self.probabilities
            if valid is None:
                valid = self.valid
            if tile_masses is None:
                tile_masses = self.tile_masses
            if norm_stats is None:
                norm_stats = self.norm_stats
            if token_limits is None:
                token_limits = self.token_limits
            if confidence is None:
                confidence = self.confidence

        if (token_limits is not None) != self.has_limits:
            raise ValueError("vocabulary softmax token_limits must match the prepared contract")
        if self.is_proposal:
            if seeds is None:
                raise ValueError("vocabulary softmax proposal run_step() requires seeds")
            if offsets is None:
                raise ValueError("vocabulary softmax proposal run_step() requires offsets")
            if tokens is None:
                raise ValueError("vocabulary softmax proposal run_step() requires tokens")
            if self.markov and pending is None:
                raise ValueError("vocabulary softmax Markov proposal run_step() requires pending")
            if self.stage_rows and self._is_functional and staged is None:
                raise ValueError("vocabulary softmax staged proposal run_step() requires staged")

        if self._grammar_wait is not None and logits.device.type == "cuda":
            self._grammar_wait(logits)
        scratch = self._allocate_scratch(logits.device) if self.scratch is None else self.scratch
        if probabilities is None:
            probabilities = torch.empty((self.batch, self.width, self.local), dtype=torch.float32, device=logits.device)
        if valid is None:
            valid = torch.empty((self.batch, self.width), dtype=torch.bool, device=logits.device)
        if tokens is None:
            tokens = candidates
        if self.has_masses and tile_masses is None:
            tile_masses = torch.empty(
                (self.batch, self.width, self.finish_blocks), dtype=torch.float32, device=logits.device
            )
        if self.deferred_norm and norm_stats is None:
            norm_stats = torch.empty(
                (self.batch, self.width, NORM_STATS_WORDS), dtype=torch.float32, device=logits.device
            )
        if self.has_confidence and confidence is None:
            confidence = torch.empty((self.batch, self.width), dtype=torch.float32, device=logits.device)
        if staged is None:
            staged = scratch.get("staged")
        if self.step_gated:
            gate = step_gates[step, :1] if step_gates is not None else self._always_open_gates[step, :1]
        else:
            gate = None
        self._execute_step(
            step, logits=logits, scores=probabilities, valid=valid, candidates=candidates,
            pending=pending, seeds=seeds, offsets=offsets, tokens=tokens,
            tile_masses=tile_masses, norm_stats=norm_stats, token_limits=token_limits,
            confidence=confidence, raw_lse=None, row_offsets=None,
            sample_indices=None, sample_limits=None, step_gate=gate,
            scratch=scratch, staged=staged, gathered_steps=None,
        )
        return probabilities, valid, tokens

    def run(
        self,
        logits: torch.Tensor,
        candidates: torch.Tensor,
        *,
        pending: torch.Tensor | None = None,
        seeds: torch.Tensor | None = None,
        offsets: torch.Tensor | None = None,
        tokens: torch.Tensor | None = None,
        probabilities: torch.Tensor | None = None,
        valid: torch.Tensor | None = None,
        tile_masses: torch.Tensor | None = None,
        norm_stats: torch.Tensor | None = None,
        token_limits: torch.Tensor | None = None,
        confidence: torch.Tensor | None = None,
        raw_lse: torch.Tensor | None = None,
        row_offsets: torch.Tensor | None = None,
        sample_indices: torch.Tensor | None = None,
        sample_limits: torch.Tensor | None = None,
        staged: torch.Tensor | None = None,
    ):
        """Execute all steps in functional (or bound) mode and return (probabilities, valid, tokens)."""
        if not self._is_functional:
            if row_offsets is None:
                row_offsets = self.row_offsets
            if sample_indices is None:
                sample_indices = self.sample_indices
            if sample_limits is None:
                sample_limits = self.sample_limits
            if pending is None:
                pending = self.pending
            if seeds is None:
                seeds = self.seeds
            if offsets is None:
                offsets = self.offsets
            if tokens is None:
                tokens = self.tokens
            if probabilities is None:
                probabilities = self.probabilities
            if valid is None:
                valid = self.valid
            if tile_masses is None:
                tile_masses = self.tile_masses
            if norm_stats is None:
                norm_stats = self.norm_stats
            if token_limits is None:
                token_limits = self.token_limits
            if confidence is None:
                confidence = self.confidence
            if raw_lse is None:
                raw_lse = self.raw_lse

        if (row_offsets is not None) != self._has_row_offsets:
            raise ValueError("vocabulary softmax row_offsets must match the prepared contract")
        if (sample_indices is not None) != self.has_indices:
            raise ValueError("vocabulary softmax sample_indices must match the prepared contract")
        if (sample_limits is not None) != self.has_indices:
            raise ValueError("vocabulary softmax sample_limits must match the prepared contract")
        if (token_limits is not None) != self.has_limits:
            raise ValueError("vocabulary softmax token_limits must match the prepared contract")
        if self.is_proposal:
            if seeds is None:
                raise ValueError("vocabulary softmax proposal run() requires seeds")
            if offsets is None:
                raise ValueError("vocabulary softmax proposal run() requires offsets")
            if self.markov and len(self.steps) > 0 and pending is None:
                raise ValueError("vocabulary softmax Markov proposal run() requires pending")

        device = logits.device
        if self._grammar_wait is not None and device.type == "cuda":
            self._grammar_wait(logits)
        scratch = self._allocate_scratch(device) if self.scratch is None else self.scratch
        if probabilities is None:
            out_shape = tuple(logits.shape) if self.has_indices else (self.batch, self.width, self.local)
            probabilities = torch.empty(out_shape, dtype=torch.float32, device=device)
        if valid is None:
            valid = torch.empty((self.batch, self.width), dtype=torch.bool, device=device)
        if self.is_proposal and tokens is None:
            tokens = torch.empty((self.batch, self.width), dtype=torch.int64, device=device)
        if self.has_masses and tile_masses is None:
            tile_masses = torch.empty((self.batch, self.width, self.finish_blocks), dtype=torch.float32, device=device)
        if self.deferred_norm and norm_stats is None:
            norm_stats = torch.empty((self.batch, self.width, NORM_STATS_WORDS), dtype=torch.float32, device=device)
        if self.has_confidence and confidence is None:
            confidence = torch.empty((self.batch, self.width), dtype=torch.float32, device=device)
        if self.has_raw_lse and raw_lse is None:
            raw_lse = torch.empty((self.batch, self.width), dtype=torch.float32, device=device)
        if staged is None:
            staged = scratch.get("staged")

        if self.step_gated:
            step_gates = (
                self.prepare_proposal_step_gates(
                    token_limits, valid=valid, tokens=tokens, confidence=confidence
                )
                if token_limits is not None
                else self._always_open_gates
            )
        else:
            step_gates = None
        gathered_steps = scratch.get("gathered_steps") if self.batched_finish else None
        for step in range(len(self.steps)):
            gate = step_gates[step, :1] if step_gates is not None else None
            self._execute_step(
                step, logits=logits, scores=probabilities, valid=valid, candidates=candidates,
                pending=pending, seeds=seeds, offsets=offsets, tokens=tokens,
                tile_masses=tile_masses, norm_stats=norm_stats, token_limits=token_limits,
                confidence=confidence, raw_lse=raw_lse, row_offsets=row_offsets,
                sample_indices=sample_indices, sample_limits=sample_limits,
                step_gate=gate, scratch=scratch, staged=staged,
                gathered_steps=gathered_steps,
            )
        if self.batched_finish and self._batched_finish_op is not None:
            ba = self._batched_finish_args(
                scores=probabilities, gathered_steps=gathered_steps,
                valid=valid, tokens=tokens, tile_masses=tile_masses,
                confidence=confidence, raw_lse=raw_lse,
                token_limits=token_limits, step_gates=step_gates,
            )
            _launch_op(self._batched_finish_op, ba)
        return probabilities, valid, tokens


# ---------------------------------------------------------------------------
# PreparedVocabularyBlockVerification (SM120 Single-Channel 2-Exchange Pipeline)
# ---------------------------------------------------------------------------


class PreparedVocabularyBlockVerification:
    """Vocabulary-parallel speculative block verification (Sun et al., 2024)."""

    def __init__(
        self,
        draft_probabilities: torch.Tensor | None,
        drafts: torch.Tensor,
        target_probabilities: torch.Tensor,
        state,
        slots: torch.Tensor,
        generations: torch.Tensor,
        live_rows: torch.Tensor,
        *,
        start: int,
        runtime,
        session,
        coordinator,
        name: str,
        rng,
        draft_valid: torch.Tensor,
        target_valid: torch.Tensor,
        token_limits: torch.Tensor | None = None,
        workspace=None,
        draft_tile_masses: torch.Tensor | None = None,
        target_tile_masses: torch.Tensor | None = None,
        draft_norm_stats: torch.Tensor | None = None,
        target_norm_stats: torch.Tensor | None = None,
        sample_indices: torch.Tensor | None = None,
        sample_limits: torch.Tensor | None = None,
        point_mass_proposal: bool = False,
        correction_block: int = DEFAULT_VERIFY_CORRECTION_BLOCK,
        fused_summary: bool = False,
    ):
        if type(correction_block) is not int or correction_block not in ALLOWED_VERIFY_CORRECTION_BLOCKS:
            raise ValueError(
                f"correction_block must be one of {ALLOWED_VERIFY_CORRECTION_BLOCKS}, got {correction_block!r}"
            )
        if type(fused_summary) is not bool:
            raise TypeError(f"fused_summary must be a bool, got {type(fused_summary).__name__}")

        self.name = name
        self.state = state
        self.slots = slots
        self.generations = generations
        self.live_rows = live_rows
        self.rng = rng
        self.draft_probabilities = draft_probabilities
        self.drafts = drafts
        self.target_probabilities = target_probabilities
        self.draft_valid = draft_valid
        self.target_valid = target_valid
        self.token_limits = token_limits
        self.draft_tile_masses = draft_tile_masses
        self.target_tile_masses = target_tile_masses
        self.draft_norm_stats = draft_norm_stats
        self.target_norm_stats = target_norm_stats
        self.sample_indices = sample_indices
        self.sample_limits = sample_limits
        self.point_mass_proposal = bool(point_mass_proposal)

        self.start = int(start)
        self.world = 1 if runtime is None else int(runtime.world_size)
        self.runtime = runtime
        self.session = session
        self.coordinator = coordinator
        self.workspace = workspace

        self.has_indices = sample_indices is not None
        if self.has_indices:
            if sample_limits is None:
                raise ValueError("sample_limits is required when sample_indices is provided")
            self.batch, self.width = int(target_valid.shape[0]), int(target_valid.shape[1])
            self.local = int(target_probabilities.shape[-1])
            self.packed_rows = int(target_probabilities.shape[0])
        else:
            self.batch, self.width, self.local = map(int, target_probabilities.shape)
            self.packed_rows = self.batch * self.width

        self.vocab = int(state.vocab_size)
        self.capacity = int(state.capacity)
        self.parameters_cols = int(state.parameters.shape[1])
        self.has_limits = token_limits is not None
        self.deferred_norm = target_norm_stats is not None
        self._has_draft_norm_stats = draft_norm_stats is not None
        self._draft_deferred = (
            (self.width > 1)
            and (not self.point_mass_proposal)
            and self._has_draft_norm_stats
        )
        self._target_precomputed = (not self.deferred_norm) and (target_tile_masses is not None)
        self._has_draft_tile_masses = (not self._has_draft_norm_stats) and (draft_tile_masses is not None)
        self._draft_precomputed = (
            (not self._draft_deferred)
            and (self.width > 1)
            and (not self.point_mass_proposal)
            and (draft_tile_masses is not None)
        )
        self.precomputed_masses = bool(
            self._target_precomputed
            and (self.width == 1 or self.point_mass_proposal or self._draft_precomputed)
        )
        self._need_mass_scan = (
            (not self.deferred_norm and not self._target_precomputed)
            or (self.width > 1 and not self.point_mass_proposal and not self._draft_deferred and not self._draft_precomputed)
        )

        self.block = _DEFAULT_BLOCK
        self.blocks = triton.cdiv(self.local, self.block)
        self.correction_block = correction_block
        self._stage2_block = min(correction_block, _pad_pow2(self.local, 64))
        self._corr_blocks = triton.cdiv(self.local, self._stage2_block)
        self._use_pre_rho = bool(self.width > 1 and self.batch >= 8)
        self.fused_summary = bool(fused_summary)

        self.summary_words = verification_summary_words(self.width)
        self._plane = self.summary_words // 4
        self.draw_reservation = _draw_reservation(self.width)

        device = target_probabilities.device
        offset_src = torch.tensor([self.start], dtype=torch.int32, device=device)
        self.offset_tensor = persistent_copy(offset_src) if device.type == "cuda" else offset_src
        if self.fused_summary:
            ctr_shape = (self.batch * self.width,)
            self.arrival_counts = (
                persistent_zeros(ctr_shape, torch.int32, device=device)
                if device.type == "cuda"
                else torch.zeros(ctr_shape, dtype=torch.int32, device=device)
            )
        else:
            self.arrival_counts = None

        self.output = SpeculativeAcceptance.allocate(self.batch, self.width, device)

        # Single (B, summary_words) collective channel reused across both Exchange #1 and Exchange #2
        # with TWO distinct gathered output buffers (`selected` and `residual`).
        scratch_spec = {
            "partials": ((self.batch, self.width, 3, self.blocks), torch.float32),
            "res_partials": ((self.batch * self.width, 4, self._corr_blocks), torch.float32),
            "selected_summary": ((self.batch, self.summary_words), torch.float32),
            "selected": ((self.batch, self.world * self.summary_words), torch.float32),
            "residual_summary": ((self.batch, self.summary_words), torch.float32),
            "residual": ((self.batch, self.world * self.summary_words), torch.float32),
        }
        if self._use_pre_rho:
            scratch_spec["row_rho"] = ((self.batch, self.width), torch.float32)
        self.scratch_spec = scratch_spec
        self.scratch = bind_scratch(scratch_spec, device=device, workspace=workspace)

        self.selected_exchange = _make_exchange(
            self.scratch["selected_summary"],
            self.scratch["selected"],
            runtime=runtime,
            session=session,
            coordinator=coordinator,
            name=f"{name}.selected.gather",
        )
        self.residual_exchange = self.selected_exchange

        self._mass_op = None
        self._selected_op = None
        self._pre_rho_op = None
        self._corr_op = None
        self._corr_rec_op = None
        self._complete_op = None
        self.kernels = ()
        self._prepared = False
        self._is_functional = False

    def prepare(self):
        """Warm up and cache all verification Triton kernels."""
        if self._prepared:
            return
        rank_pad = _pad_pow2(self.world, 1)
        mass_blocks = self.blocks
        mass_chunk = min(128, _pad_pow2(mass_blocks, 1))
        red_chunk = min(128, _pad_pow2(self._corr_blocks, 2))
        row_rho = self.scratch.get("row_rho")

        if self._need_mass_scan:
            self._mass_op = prepare_triton(
                _distribution_masses,
                (
                    self.target_probabilities,
                    self.draft_probabilities,
                    self.scratch["partials"],
                    self.token_limits,
                    self.sample_indices,
                    self.sample_limits,
                ),
                (self.blocks, self.batch * self.width, 1),
                LOCAL=self.local,
                WIDTH=self.width,
                BLOCKS=self.blocks,
                BLOCK=self.block,
                HAS_LIMITS=self.has_limits,
                HAS_INDICES=self.has_indices,
                POINT_MASS_PROPOSAL=self.point_mass_proposal,
                PACKED_ROWS=self.packed_rows if self.has_indices else 0,
                num_warps=4,
                enable_fp_fusion=False,
            )

        self._selected_op = prepare_triton(
            _verify_stage1_selected_kernel,
            (
                self.offset_tensor,
                self.target_probabilities,
                self.draft_probabilities,
                self.drafts,
                self.target_tile_masses,
                self.draft_tile_masses,
                self.target_norm_stats,
                self.draft_norm_stats,
                self.target_valid,
                self.draft_valid,
                self.scratch["partials"],
                self.state.parameters,
                self.slots,
                self.scratch["selected_summary"],
                self.token_limits,
                self.sample_indices,
                self.sample_limits,
            ),
            (self.batch * self.width, 1, 1),
            LOCAL=self.local,
            VOCAB=self.vocab,
            WIDTH=self.width,
            CAPACITY=self.capacity,
            PARAMETERS=self.parameters_cols,
            WORDS=self.summary_words,
            PLANE=self._plane,
            MASS_BLOCKS=mass_blocks,
            MASS_CHUNK=mass_chunk,
            HAS_LIMITS=self.has_limits,
            HAS_INDICES=self.has_indices,
            TARGET_DEFERRED=self.deferred_norm,
            DRAFT_DEFERRED=self._draft_deferred,
            TARGET_PRECOMPUTED=self._target_precomputed,
            DRAFT_PRECOMPUTED=self._draft_precomputed,
            POINT_MASS=self.point_mass_proposal,
            PACKED_ROWS=self.packed_rows if self.has_indices else 0,
            num_warps=4 if (self._target_precomputed or self._need_mass_scan) else 1,
            enable_fp_fusion=False,
        )

        if self._use_pre_rho:
            self._pre_rho_op = prepare_triton(
                _verify_stage2_prefix_ratios_kernel,
                (
                    self.scratch["selected"],
                    row_rho,
                    self.live_rows,
                ),
                (self.batch, 1, 1),
                BATCH=self.batch,
                WIDTH=self.width,
                WORLD=self.world,
                RANK_PAD=rank_pad,
                WORDS=self.summary_words,
                PLANE=self._plane,
                num_warps=1,
                enable_fp_fusion=False,
            )

        self._corr_op = prepare_triton(
            _verify_stage2_residual_tiles_kernel,
            (
                self.offset_tensor,
                self.target_probabilities,
                self.draft_probabilities,
                self.drafts,
                self.target_norm_stats,
                self.draft_norm_stats,
                self.scratch["selected"],
                row_rho,
                self.scratch["res_partials"],
                self.state.seed,
                self.rng.generation,
                self.rng.target_offset,
                self.slots,
                self.generations,
                self.live_rows,
                self.token_limits,
                self.sample_indices,
                self.sample_limits,
                self.scratch["residual_summary"],
                self.arrival_counts,
            ),
            (self._corr_blocks, self.batch * self.width, 1),
            LOCAL=self.local,
            VOCAB=self.vocab,
            BATCH=self.batch,
            WIDTH=self.width,
            WORLD=self.world,
            RANK_PAD=rank_pad,
            CAPACITY=self.capacity,
            WORDS=self.summary_words,
            PLANE=self._plane,
            BLOCKS=self._corr_blocks,
            BLOCK=self._stage2_block,
            HAS_LIMITS=self.has_limits,
            HAS_INDICES=self.has_indices,
            TARGET_DEFERRED=self.deferred_norm,
            DRAFT_DEFERRED=self._draft_deferred,
            POINT_MASS=self.point_mass_proposal,
            USE_PRE_RHO=self._use_pre_rho,
            PACKED_ROWS=self.packed_rows if self.has_indices else 0,
            FUSE_SUMMARY=self.fused_summary,
            RED_CHUNK=red_chunk,
            EMIT_GPU_FENCE=True,
            num_warps=8 if self._stage2_block >= 2048 else 4,
            enable_fp_fusion=False,
        )

        self._corr_rec_op = (
            None
            if self.fused_summary
            else prepare_triton(
                _verify_stage2_reduce_kernel,
                (self.scratch["res_partials"], self.scratch["residual_summary"]),
                (self.batch * self.width, 1, 1),
                WIDTH=self.width,
                WORDS=self.summary_words,
                PLANE=self._plane,
                BLOCKS=self._corr_blocks,
                RED_CHUNK=red_chunk,
                num_warps=1 if self._corr_blocks <= 32 else 4,
                enable_fp_fusion=False,
            )
        )

        survival_cols = int(self.output.survival.shape[1])
        pos_pad = _pad_pow2(max(self.width, survival_cols, 1), 2)
        self._complete_op = prepare_triton(
            _verify_stage3_complete_kernel,
            (
                self.scratch["selected"],
                self.scratch["residual"],
                self.drafts,
                self.draft_valid,
                self.target_valid,
                self.token_limits,
                self.sample_indices,
                self.sample_limits,
                self.slots,
                self.generations,
                self.live_rows,
                self.state.generation,
                self.state.status,
                self.state.seed,
                self.rng.generation,
                self.rng.target_offset,
                self.output.token_ids,
                self.output.proposed_count,
                self.output.accepted_drafts,
                self.output.offered_drafts,
                self.output.valid,
                self.output.rng_increment,
                self.output.survival,
            ),
            (self.batch, 1, 1),
            WIDTH=self.width,
            POS_PAD=pos_pad,
            WORLD=self.world,
            RANK_PAD=rank_pad,
            CAPACITY=self.capacity,
            BATCH=self.batch,
            VOCAB=self.vocab,
            RUNNING_STATE=RUNNING,
            WORDS=self.summary_words,
            PLANE=self._plane,
            RESERVATION=self.draw_reservation,
            SURVIVAL=survival_cols,
            HAS_LIMITS=self.has_limits,
            HAS_INDICES=self.has_indices,
            PACKED_ROWS=self.packed_rows if self.has_indices else 0,
            num_warps=4,
            enable_fp_fusion=False,
        )
        self.kernels = tuple(
            op
            for op in (self._mass_op, self._selected_op, self._corr_op, self._corr_rec_op, self._complete_op)
            if op is not None
        )
        self._prepared = True

    def functional(self, *, session=None):
        """Release bound tensor references and scratch storage for functional replay."""
        if not self._prepared:
            raise RuntimeError("vocabulary verification requires preparation before functional conversion")
        if self.selected_exchange is not None:
            self.selected_exchange.functional(session=session)
        for op in self.kernels:
            op.args = ()
        if self._pre_rho_op is not None:
            self._pre_rho_op.args = ()
        self.scratch = None
        self.draft_probabilities = None
        self.drafts = None
        self.target_probabilities = None
        self.draft_valid = None
        self.target_valid = None
        self.token_limits = None
        self.draft_tile_masses = None
        self.target_tile_masses = None
        self.draft_norm_stats = None
        self.target_norm_stats = None
        self.sample_indices = None
        self.sample_limits = None
        self.output = None
        self._is_functional = True
        return self

    def _execute(
        self,
        *,
        draft_probabilities,
        drafts,
        target_probabilities,
        draft_valid,
        target_valid,
        token_limits,
        draft_tile_masses,
        target_tile_masses,
        draft_norm_stats,
        target_norm_stats,
        sample_indices,
        sample_limits,
        scratch,
        output,
    ):
        partials = scratch["partials"]
        res_partials = scratch["res_partials"]
        selected_summary = scratch["selected_summary"]
        selected_buf = scratch["selected"]
        residual_summary = scratch["residual_summary"]
        residual_buf = scratch["residual"]
        row_rho = scratch.get("row_rho")

        if self._mass_op is not None:
            _launch_op(
                self._mass_op,
                (target_probabilities, draft_probabilities, partials, token_limits, sample_indices, sample_limits),
            )

        _launch_op(
            self._selected_op,
            (
                self.offset_tensor,
                target_probabilities,
                draft_probabilities,
                drafts,
                target_tile_masses,
                draft_tile_masses,
                target_norm_stats,
                draft_norm_stats,
                target_valid,
                draft_valid,
                partials,
                self.state.parameters,
                self.slots,
                selected_summary,
                token_limits,
                sample_indices,
                sample_limits,
            ),
        )

        selected = _call_exchange(self.selected_exchange, selected_summary, output=selected_buf)

        if self._pre_rho_op is not None:
            _launch_op(self._pre_rho_op, (selected, row_rho, self.live_rows))

        _launch_op(
            self._corr_op,
            (
                self.offset_tensor,
                target_probabilities,
                draft_probabilities,
                drafts,
                target_norm_stats,
                draft_norm_stats,
                selected,
                row_rho,
                res_partials,
                self.state.seed,
                self.rng.generation,
                self.rng.target_offset,
                self.slots,
                self.generations,
                self.live_rows,
                token_limits,
                sample_indices,
                sample_limits,
                residual_summary,
                self.arrival_counts,
            ),
        )

        if self._corr_rec_op is not None:
            _launch_op(self._corr_rec_op, (res_partials, residual_summary))

        residual = _call_exchange(self.selected_exchange, residual_summary, output=residual_buf)

        _launch_op(
            self._complete_op,
            (
                selected,
                residual,
                drafts,
                draft_valid,
                target_valid,
                token_limits,
                sample_indices,
                sample_limits,
                self.slots,
                self.generations,
                self.live_rows,
                self.state.generation,
                self.state.status,
                self.state.seed,
                self.rng.generation,
                self.rng.target_offset,
                output.token_ids,
                output.proposed_count,
                output.accepted_drafts,
                output.offered_drafts,
                output.valid,
                output.rng_increment,
                output.survival,
            ),
        )
        return output

    def __call__(self):
        if self._is_functional:
            raise RuntimeError("functional vocabulary verification must be invoked through run()")
        return self._execute(
            draft_probabilities=self.draft_probabilities,
            drafts=self.drafts,
            target_probabilities=self.target_probabilities,
            draft_valid=self.draft_valid,
            target_valid=self.target_valid,
            token_limits=self.token_limits,
            draft_tile_masses=self.draft_tile_masses,
            target_tile_masses=self.target_tile_masses,
            draft_norm_stats=self.draft_norm_stats,
            target_norm_stats=self.target_norm_stats,
            sample_indices=self.sample_indices,
            sample_limits=self.sample_limits,
            scratch=self.scratch,
            output=self.output,
        )

    def run(
        self,
        draft_probabilities: torch.Tensor | None,
        drafts: torch.Tensor,
        target_probabilities: torch.Tensor,
        draft_valid: torch.Tensor,
        target_valid: torch.Tensor,
        *,
        token_limits: torch.Tensor | None = None,
        draft_tile_masses: torch.Tensor | None = None,
        target_tile_masses: torch.Tensor | None = None,
        draft_norm_stats: torch.Tensor | None = None,
        target_norm_stats: torch.Tensor | None = None,
        sample_indices: torch.Tensor | None = None,
        sample_limits: torch.Tensor | None = None,
    ) -> SpeculativeAcceptance:
        """Execute functional block verification and return a fresh SpeculativeAcceptance."""
        if (sample_indices is not None) != self.has_indices:
            raise ValueError("vocabulary verification sample_indices must match the prepared contract")
        if (sample_limits is not None) != self.has_indices:
            raise ValueError("vocabulary verification sample_limits must match the prepared contract")
        if (token_limits is not None) != self.has_limits:
            raise ValueError("vocabulary verification token_limits must match the prepared contract")
        need_draft = (self.width > 1) and (not self.point_mass_proposal)
        if need_draft and draft_probabilities is None:
            raise ValueError("vocabulary verification requires draft_probabilities")
        if (target_norm_stats is not None) != self.deferred_norm:
            raise ValueError("vocabulary verification target_norm_stats must match the prepared contract")
        if need_draft:
            if (draft_norm_stats is not None) != self._draft_deferred:
                raise ValueError("vocabulary verification draft_norm_stats must match the prepared contract")
        elif (not self._has_draft_norm_stats) and (draft_norm_stats is not None):
            raise ValueError("vocabulary verification draft_norm_stats must match the prepared contract")
        if (target_tile_masses is not None) != self._target_precomputed:
            raise ValueError("vocabulary verification target_tile_masses must match the prepared contract")
        if need_draft:
            if (draft_tile_masses is not None) != self._draft_precomputed:
                raise ValueError("vocabulary verification draft_tile_masses must match the prepared contract")
        elif (not self._has_draft_tile_masses) and (draft_tile_masses is not None):
            raise ValueError("vocabulary verification draft_tile_masses must match the prepared contract")
        device = target_probabilities.device
        scratch = (
            {k: torch.empty(shape, dtype=dtype, device=device) for k, (shape, dtype) in self.scratch_spec.items()}
            if self.scratch is None
            else self.scratch
        )
        output = SpeculativeAcceptance.allocate_empty(self.batch, self.width, device)
        return self._execute(
            draft_probabilities=draft_probabilities,
            drafts=drafts,
            target_probabilities=target_probabilities,
            draft_valid=draft_valid,
            target_valid=target_valid,
            token_limits=token_limits,
            draft_tile_masses=draft_tile_masses,
            target_tile_masses=target_tile_masses,
            draft_norm_stats=draft_norm_stats,
            target_norm_stats=target_norm_stats,
            sample_indices=sample_indices,
            sample_limits=sample_limits,
            scratch=scratch,
            output=output,
        )


__all__ = [
    "ALLOWED_MARKOV_BATCHED_OPTS",
    "ALLOWED_VERIFY_CORRECTION_BLOCKS",
    "ALLOWED_VERIFY_SCORE_BLOCKS",
    "DEFAULT_MARKOV_BATCHED_OPT",
    "DEFAULT_VERIFY_CORRECTION_BLOCK",
    "DEFAULT_VERIFY_SCORE_BLOCK",
    "NORM_STATS_WORDS",
    "PreparedVocabularyBlockVerification",
    "PreparedVocabularySoftmax",
    "SUMMARY_WORDS",
    "sampling_policy_uses_filters",
    "verification_summary_words",
]
